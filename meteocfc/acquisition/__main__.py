"""Prepare fixed-crop six-hour HRRR windows with a VPN budget and resume journal."""

from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, RLock
from time import monotonic, sleep, time
from urllib.error import HTTPError
import argparse
import io
import json
import random
import subprocess

import numpy as np

from ..config import _read_yaml_mapping
from ..data import RETENTION_PATH, planned_cycles, protocol_for
from ..training import atomic_json
from ..windows import BASE_ORIGIN, MAX_TRAIN_ORIGIN, cycle_path, frame_minutes, window_minutes, window_origins
from .archive import CorruptBundle, Journal, decompress_return, read_bundle, save_bundle, validate_frames, write_manifest
from .launch import launch
from .remote import Remote, WebSocketException


GIGABYTE = 10**9
DASHBOARD = Path(__file__).with_name("dashboard.html")
TRANSIENT = (OSError, HTTPException, RuntimeError, ValueError, WebSocketException, subprocess.SubprocessError)


@dataclass(frozen=True)
class Settings:
    vpn_budget_gb: float
    vpn_reserve_gb: float
    compression_level: int
    dashboard_port: int
    sample_workers: int
    s3_streams: int
    return_workers: int
    cloud_sessions: int = 1

    def __post_init__(self):
        if type(self.cloud_sessions) is not int or not 1 <= self.cloud_sessions <= 16:
            raise ValueError("cloud_sessions must be between one and sixteen")


@dataclass
class Lane:
    index: int
    session: Path
    s3: int = 0
    phase: str = "idle"
    remote: dict | None = None
    transfers: int = 0
    completed: int = 0

    @property
    def s3_key(self):
        return "session_s3" if self.index == 0 else f"session_s3_{self.index + 1}"


class BudgetReached(RuntimeError):
    pass


def calibration_cycles(cycles):
    groups = defaultdict(list)
    for cycle, split in cycles.items():
        groups[(split, cycle[:6])].append(cycle)
    rng = random.Random(20261210)
    return [rng.choice(group) for group in groups.values()]


def partition_cycles(cycles, count):
    return tuple(cycles[index::count] for index in range(count))


def rate_limit_delay(error, now):
    if not isinstance(error, HTTPError) or error.code != 429:
        return 0.0
    value = error.headers.get("Retry-After", "").strip() if error.headers else ""
    if value.isdecimal():
        return float(value)
    if value:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - now)
        except (TypeError, ValueError, OverflowError):
            pass
    return 60.0


class Controller:
    def __init__(self, root, settings):
        self.settings = settings
        self.root = Path(root)
        self.work = self.root / ".pipeline"
        self.work.mkdir(parents=True, exist_ok=True)
        self.layout_path = self.work / "cloud_layout.json"
        self.plan_path = self.work / "run_plan.json"
        self.cooldown_path = self.work / "launch_cooldown.json"
        self.protocol = protocol_for("hrrr_6h")
        self.cycles = planned_cycles(self.protocol)
        self.ordered = list(self.cycles)
        random.Random(2027).shuffle(self.ordered)
        self.lock = RLock()
        self.launch_lock = Lock()
        self.journal = Journal(self.work / "bundles.sqlite3", self.lock)
        self.lanes = [self.make_lane(index) for index in range(settings.cloud_sessions)]
        plan = json.loads(self.plan_path.read_bytes()) if self.plan_path.is_file() else None
        self.calibration = [] if plan is not None else calibration_cycles(self.cycles)
        self.old_wire = int(plan["prior_vpn_bytes"]) if plan is not None else 0
        self.budget = round(settings.vpn_budget_gb * GIGABYTE)
        self.reserve = round(settings.vpn_reserve_gb * GIGABYTE)
        self.limit = self.budget - self.reserve - self.old_wire
        if self.limit < 1:
            raise ValueError("No VPN payload budget remains")
        self.wire = self.journal.counter("wire_received")
        self.charge = self.journal.counter("wire_reserved")
        self.s3 = self.journal.counter("s3")
        self.sessions = self.journal.counter("sessions")
        self.runtime = time()
        self.timeline = deque(maxlen=180)
        self.stage = "calibration"
        self.origin = MAX_TRAIN_ORIGIN
        if plan is not None:
            self.origin = int(plan["last_training_origin_minutes"])
            self.stage = "full"
        self.set_origin(self.origin)
        for cycle, (_, size, _, _) in list(self.journal.done.items()):
            path = self.local_path(cycle)
            if not path.is_file() or path.stat().st_size != size:
                self.journal.forget(cycle)

    def make_lane(self, index):
        path = self.work / ("session.json" if index == 0 else f"session-{index + 1}.json")
        lane = Lane(index, path)
        lane.s3 = self.journal.counter(lane.s3_key)
        return lane

    def set_origin(self, origin):
        self.origin = origin
        self.window_leads = {
            minute: frozenset(lead for axis in window_minutes(minute) for lead in axis)
            for minute in range(BASE_ORIGIN, origin + 1, 60)
        }
        self.origins = {cycle: window_origins(cycle, split, origin) for cycle, split in self.cycles.items()}
        self.leads = {cycle: frame_minutes(origins) for cycle, origins in self.origins.items()}
        self.totals = Counter()
        for cycle, split in self.cycles.items():
            self.totals[split] += len(self.origins[cycle])

    def local_path(self, cycle):
        return self.root / cycle_path(cycle, self.cycles[cycle])

    def complete(self, cycle):
        saved = self.journal.done.get(cycle)
        return saved is not None and set(self.leads[cycle]).issubset(saved[0])

    def requested(self, cycle):
        saved = self.journal.done.get(cycle)
        reused = set(saved[0]) if saved is not None else set()
        return tuple(value for value in self.leads[cycle] if value not in reused)

    def publish(self, phase, remote=None, transfers=0, detail="", lane=None):
        with self.lock:
            if lane is not None:
                lane.phase, lane.remote, lane.transfers = phase, remote, transfers
                if remote is not None:
                    total = int(remote["s3_bytes"])
                    self.s3 += max(0, total - lane.s3)
                    lane.s3 = total
                if any(item.phase == "running" for item in self.lanes):
                    phase = "running"
            return self.snapshot(phase, detail)

    def snapshot(self, phase, detail):
        wire = self.wire
        now = time()
        counts = Counter()
        bundles = 0
        for cycle, saved in self.journal.done.items():
            split = self.cycles[cycle]
            if self.complete(cycle):
                counts[split] += len(self.origins[cycle])
                bundles += 1
            else:
                minutes = set(saved[0])
                counts[split] += sum(self.window_leads[origin].issubset(minutes) for origin in self.origins[cycle])
        done = sum(counts.values())
        if not self.timeline or now - self.timeline[-1][0] >= 1:
            self.timeline.append((now, self.s3, wire, bundles))
        recent = next((point for point in self.timeline if now - point[0] <= 20), self.timeline[-1])
        short_time = now - recent[0]
        first = self.timeline[0]
        long_time = now - first[0]
        pace = (bundles - first[3]) / long_time if long_time >= 30 else 0
        stats = {
            "phase": phase, "stage": self.stage, "updated": now, "elapsed": now - self.runtime,
            "done": done, "total": sum(self.totals.values()), "bundles": bundles, "bundle_total": len(self.cycles),
            "splits": {split: {"done": counts[split], "total": self.totals[split]} for split in self.totals},
            "s3_bytes": self.s3, "vpn_bytes": wire, "prior_vpn_bytes": self.old_wire,
            "budget_bytes": self.budget, "budget_reserve_bytes": self.reserve, "charged_bytes": self.charge,
            "payload": sum(row[1] for row in self.journal.done.values()),
            "session_s3_mbps": (self.s3 - recent[1]) / short_time / 1e6 if short_time >= 3 else 0,
            "vpn_mbps": (wire - recent[2]) / short_time / 1e6 if short_time >= 3 else 0,
            "samples_per_minute": pace * 60, "eta": (len(self.cycles) - bundles) / pace if pace > 0 else None,
            "sessions": self.sessions,
            "cloud_workers": sum(lane.phase == "running" for lane in self.lanes),
            "cloud_target": len(self.lanes) if self.stage == "full" else 1,
            "active": sum(len(lane.remote["active"]) for lane in self.lanes if lane.remote is not None),
            "ready": sum(len(lane.remote["ready"]) for lane in self.lanes if lane.remote is not None),
            "transferring": sum(lane.transfers for lane in self.lanes),
            "cloud_stage_cpu_seconds": {
                stage: sum(lane.remote.get(f"{stage}_cpu_ns", 0) for lane in self.lanes
                           if lane.remote is not None) / GIGABYTE
                for stage in ("s3", "decode", "compress")
            },
            "reused_frames": 0, "failed": len(self.journal.errors),
            "last_training_origin_minutes": self.origin, "detail": detail,
        }
        atomic_json(self.work / "status.json", stats)
        return stats

    def persist_transfer_totals(self):
        with self.lock:
            values = {"s3": self.s3, "wire_received": self.wire,
                      **{lane.s3_key: lane.s3 for lane in self.lanes}}
            for name, value in values.items():
                difference = value - self.journal.counter(name)
                if difference:
                    self.journal.count(name, difference)

    def reserve_transfer(self, size):
        if type(size) is not int or not 0 < size < 3_500_000:
            raise ValueError("Invalid cloud payload size")
        with self.lock:
            if self.charge + size > self.limit:
                return False
            self.journal.count("wire_reserved", size)
            self.charge += size
            return True

    def launch_session(self, lane):
        with self.launch_lock:
            if self.cooldown_path.is_file():
                cooldown = json.loads(self.cooldown_path.read_bytes())
                remaining = cooldown["retry_at"] - time()
                if remaining > 0:
                    sleep(remaining)
            try:
                launch(lane.session)
            except HTTPError as error:
                delay = rate_limit_delay(error, time())
                if delay:
                    atomic_json(self.cooldown_path, {"retry_at": time() + delay})
                raise

    def receive(self, remote, record):
        cycle = record["cycle"]
        required = self.requested(cycle)
        if tuple(record["minutes"]) != required or not 0 < record["size"] < 3_500_000:
            raise ValueError(f"Unexpected cloud lead list or size for {cycle}")
        size = record["size"]
        content = bytearray()
        with remote.request(f"files/{remote.job}/{cycle}.npy.zst", timeout=40) as response:
            while len(content) < size:
                block = response.read(min(65_536, size - len(content)))
                if not block:
                    break
                with self.lock:
                    self.wire += len(block)
                content.extend(block)
        if len(content) != size:
            raise OSError(f"Incomplete VPN return for {cycle}")
        raw = decompress_return(content)
        if len(raw) != record["raw_size"] or sha256(raw).hexdigest() != record["sha256"]:
            raise OSError(f"Compressed array checksum mismatch for {cycle}")
        received = np.load(io.BytesIO(raw), allow_pickle=False)
        validate_frames(received, len(required))
        return self.merge_bundle(cycle, dict(zip(required, received, strict=True)), size)

    def merge_bundle(self, cycle, received, size):
        path = self.local_path(cycle)
        previous = self.journal.done.get(cycle)
        fields = {} if previous is None else read_bundle(cycle, path, previous)
        fields.update(received)
        minutes = self.leads[cycle]
        final = np.stack([fields[minute] for minute in minutes])
        validate_frames(final, len(minutes))
        local_size, checksum = save_bundle(path, final)
        return cycle, minutes, local_size, checksum, size + (previous[3] if previous is not None else 0)

    def choose_origin(self):
        populations = Counter(self.cycles.values())
        wire = defaultdict(list)
        for cycle in self.calibration:
            record = self.journal.done.get(cycle)
            if record is not None:
                wire[self.cycles[cycle]].append(record[3] / len(record[0]))
        if any(len(wire[key]) < 3 for key in populations):
            raise RuntimeError("Insufficient successful calibration cycles to set the transfer scale")
        rates = {key: float(np.mean(values)) for key, values in wire.items()}
        projections = {}
        for origin in range(MAX_TRAIN_ORIGIN, BASE_ORIGIN - 1, -60):
            self.set_origin(origin)
            estimate = round(sum(rates[split] * len(self.requested(cycle))
                                 for cycle, split in self.cycles.items()))
            projections[origin] = estimate
            if self.charge + estimate * 1.055 <= self.limit:
                atomic_json(self.plan_path, {
                    "last_training_origin_minutes": origin, "estimated_vpn_payload_bytes": estimate,
                    "projection_bytes": projections, "counts": dict(self.totals),
                    "cycle_count": len(self.cycles), "calibration_cycle_count": len(self.calibration),
                    "vpn_payload_limit": self.limit, "prior_vpn_bytes": self.old_wire,
                })
                self.stage = "full"
                self.timeline.clear()
                print(f"Locked origin +{origin} min, samples {sum(self.totals.values()):,}, "
                      f"estimated compressed VPN payload {estimate/GIGABYTE:.2f} GB.", flush=True)
                return
        raise BudgetReached("Measured transfer volume would exceed the VPN allowance even for base windows")

    def close(self, lane, remote):
        if remote is not None:
            remote.close()
        elif lane.session.is_file():
            try:
                Remote(lane.session).close()
            except TRANSIENT:
                lane.session.unlink(missing_ok=True)
        with self.lock:
            lane.s3, lane.phase, lane.remote, lane.transfers = 0, "idle", None, 0
            existing = self.journal.counter(lane.s3_key)
            if existing:
                self.journal.count(lane.s3_key, -existing)
            self.persist_transfer_totals()

    def set_cloud_layout(self):
        previous = 1
        if self.layout_path.is_file():
            previous = int(json.loads(self.layout_path.read_bytes())["cloud_sessions"])
        if previous != len(self.lanes):
            for index in range(previous):
                lane = self.lanes[index] if index < len(self.lanes) else self.make_lane(index)
                self.close(lane, None)
            self.timeline.clear()
        atomic_json(self.layout_path, {"cloud_sessions": len(self.lanes)})

    def collect(self, lane, remote, pending_cycles):
        allowed = set(pending_cycles)
        transfers = {}
        rejected = set()
        failures = Counter()
        stamp = None
        heartbeat = monotonic()
        last_ack = last_log = last_save = 0.0
        budget_hit = False
        workers = self.settings.return_workers
        if self.stage == "full":
            workers = max(1, workers // len(self.lanes))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vpn") as pool:
            while True:
                try:
                    status = remote.state()
                except HTTPError as error:
                    if error.code == 404 and stamp is None and monotonic() - heartbeat < 165:
                        self.publish("connecting", detail="云端正在安装解码器", lane=lane)
                        sleep(2)
                        continue
                    raise
                if status["updated"] != stamp:
                    stamp = status["updated"]
                    heartbeat = monotonic()
                if monotonic() - heartbeat > 55:
                    raise TimeoutError("Cloud worker stopped updating")
                for cycle, job in list(transfers.items()):
                    if not job.done():
                        continue
                    del transfers[cycle]
                    try:
                        self.journal.received(*job.result())
                        lane.completed += 1
                    except CorruptBundle as error:
                        self.journal.forget(cycle)
                        self.journal.failed(cycle, str(error))
                        rejected.add(cycle)
                    except TRANSIENT as error:
                        failures[cycle] += 1
                        if failures[cycle] >= 3:
                            rejected.add(cycle)
                            self.journal.failed(cycle, f"VPN: {error}")
                for cycle, message in status["errors"].items():
                    if cycle not in rejected and not self.complete(cycle):
                        rejected.add(cycle)
                        self.journal.failed(cycle, message)
                        print(f"Deferred {cycle}: {message}", flush=True)
                ack = []
                for ready in status["ready"]:
                    cycle = ready["cycle"]
                    if self.complete(cycle) or cycle in rejected or cycle not in allowed:
                        ack.append(cycle)
                    elif cycle not in transfers and len(transfers) < workers:
                        size = ready["size"]
                        if not self.reserve_transfer(size):
                            budget_hit = True
                            continue
                        transfers[cycle] = pool.submit(self.receive, remote, ready)
                now = monotonic()
                if ack or status["errors"] or now - last_ack > 10:
                    remote.acknowledge(ack, list(status["errors"]))
                    last_ack = now
                stats = self.publish("running", status, len(transfers), lane=lane)
                if now - last_save > 8:
                    self.persist_transfer_totals()
                    last_save = now
                if now - last_log > 60:
                    print(f"Cloud {lane.index + 1} | {stats['bundles']:,}/{stats['bundle_total']:,} cycles | "
                          f"{stats['done']:,} windows | S3 {stats['session_s3_mbps']:.2f} MB/s | "
                          f"VPN {stats['vpn_bytes']/GIGABYTE:.2f} GB", flush=True)
                    last_log = now
                if budget_hit and not transfers:
                    raise BudgetReached("Reserved VPN payload allowance reached")
                if status["phase"] == "complete" and not transfers:
                    return
                sleep(0.9)

    def run_pass(self, cycles, lane):
        outages = 0
        retries = 0
        previous = lane.completed
        while True:
            pending = [
                cycle for cycle in cycles if not self.complete(cycle)
                and self.journal.errors.get(cycle, (0, ""))[0] < 4
            ]
            if not pending:
                return
            for cycle in tuple(pending):
                if not self.requested(cycle):
                    try:
                        self.journal.received(*self.merge_bundle(cycle, {}, 0))
                    except CorruptBundle as error:
                        self.journal.forget(cycle)
                        self.journal.failed(cycle, str(error))
                    else:
                        pending.remove(cycle)
            if not pending:
                return
            remote = None
            try:
                if not lane.session.is_file():
                    self.publish("connecting", detail="启动临时云端", lane=lane)
                    self.launch_session(lane)
                    with self.lock:
                        self.journal.count("sessions", 1)
                        self.sessions += 1
                remote = Remote(lane.session)
                if remote.job is not None and remote.origin != self.origin:
                    remote.reset_job()
                    with self.lock:
                        lane.s3 = 0
                        self.persist_transfer_totals()
                if remote.job is None:
                    plan = [(cycle, self.requested(cycle)) for cycle in pending]
                    remote.start(plan, self.settings.sample_workers, self.settings.s3_streams,
                                 self.settings.compression_level, self.origin)
                self.collect(lane, remote, pending)
                self.close(lane, remote)
                outages = retries = 0
            except BudgetReached:
                self.close(lane, remote)
                raise
            except TRANSIENT as error:
                if lane.completed > previous:
                    previous = lane.completed
                    outages = retries = 0
                retries += 1
                message = str(error).split("?token=", 1)[0][:420]
                print(f"Cloud {lane.index + 1} connection: {type(error).__name__}: {message}", flush=True)
                if retries >= 3:
                    self.close(lane, remote)
                    outages += 1
                    retries = 0
                self.publish("recovering", detail=message, lane=lane)
                self.persist_transfer_totals()
                if outages >= 8:
                    raise RuntimeError("Repeated cloud connection failures") from error
                sleep(max(min(5 * (outages + retries + 1), 60), rate_limit_delay(error, time())))

    def run_full(self):
        parts = partition_cycles(self.ordered, len(self.lanes))
        if len(self.lanes) == 1:
            self.run_pass(parts[0], self.lanes[0])
            return
        with ThreadPoolExecutor(max_workers=len(self.lanes), thread_name_prefix="cloud") as executor:
            tasks = [executor.submit(self.run_pass, part, lane) for part, lane in zip(parts, self.lanes, strict=True)]
            for task in tasks:
                task.result()

    def run(self):
        try:
            if self.stage == "calibration":
                self.run_pass(self.calibration, self.lanes[0])
                self.choose_origin()
            self.set_cloud_layout()
            while True:
                self.run_full()
                self.publish("verifying", detail="全量核对样本范围和校验和")
                try:
                    manifest = write_manifest(
                        self.root, self.protocol, self.cycles, self.origin, self.journal, self.totals,
                    )
                    break
                except CorruptBundle as error:
                    self.journal.forget(error.cycle)
                    self.journal.failed(error.cycle, str(error))
            if manifest["missing"]:
                self.publish("partial", detail=f"{len(manifest['missing']):,} 轮仍待补齐")
                return 2
            self.publish("complete")
            return 0
        except BudgetReached as error:
            self.publish("blocked", detail=str(error))
            return 3
        except TRANSIENT as error:
            self.publish("blocked", detail=str(error).split("?token=", 1)[0][:420])
            return 1
        finally:
            self.persist_transfer_totals()


def serve_dashboard(work, port):
    class Dashboard(BaseHTTPRequestHandler):
        def do_GET(self):
            resource = self.path.split("?", 1)[0]
            endpoints = {"/": (DASHBOARD, "text/html; charset=utf-8"),
                         "/status.json": (work / "status.json", "application/json")}
            if resource not in endpoints or not endpoints[resource][0].is_file():
                self.send_error(404)
                return
            path, content_type = endpoints[resource]
            raw = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Dashboard)
    print(f"Dashboard http://127.0.0.1:{port}/", flush=True)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/hrrr_6h_physical_context.yaml"))
    parser.add_argument("--dashboard-only", action="store_true")
    args = parser.parse_args()
    config = _read_yaml_mapping(args.config)
    settings = Settings(**config["preparation"])
    root = Path(config["data_root"])
    work = root / ".pipeline"
    if args.dashboard_only:
        serve_dashboard(work, settings.dashboard_port).serve_forever()
        return 0
    work.mkdir(parents=True, exist_ok=True)
    with (work / "runner.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if (root / RETENTION_PATH).is_file():
            parser.error("This archive was compacted to the retained cohort. Use the physical experiment to verify it.")
        return Controller(root, settings).run()


if __name__ == "__main__":
    raise SystemExit(main())
