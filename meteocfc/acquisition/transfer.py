"""Shared cloud returns and receipts for preparing physical CfC histories."""

from collections import defaultdict
from hashlib import sha256
import io
import json
from subprocess import SubprocessError
from threading import Lock
from time import monotonic, sleep, time
from urllib.error import HTTPError

import numpy as np

from ..data import CROP
from ..training import atomic_json
from .archive import decompress_return
from .launch import launch
from .remote import Remote, WebSocketException


EXTRA_FIELDS = (
    ("SPFH", "2 m above ground"), ("UGRD", "80 m above ground"), ("VGRD", "80 m above ground"),
    ("REFC", "entire atmosphere"), ("VIL", "entire atmosphere"),
)
CORE_FIELDS = (
    ("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"), ("TMP", "2 m above ground"),
    ("PRES", "surface"), ("PRATE", "surface"),
)
HISTORY_LAYOUT = {300: EXTRA_FIELDS, 315: CORE_FIELDS, 330: CORE_FIELDS, 345: CORE_FIELDS, 360: EXTRA_FIELDS}
PROFILE_FIELDS = (
    ("UGRD", "850 mb"), ("VGRD", "850 mb"), ("UGRD", "700 mb"), ("VGRD", "700 mb"),
    ("SPFH", "850 mb"), ("CAPE", "0-3000 m above ground"),
)
PROFILE_LAYOUT = {360: PROFILE_FIELDS}
CLOUD_FIELDS = (("REFC", "entire atmosphere"), ("VIL", "entire atmosphere"))
CLOUD_HISTORY_LAYOUT = {315: CLOUD_FIELDS, 330: CLOUD_FIELDS, 345: CLOUD_FIELDS}
ASCENT_FIELDS = (("VVEL", "850 mb"), ("VVEL", "700 mb"), ("RH", "700 mb"))
ASCENT_LAYOUT = {360: ASCENT_FIELDS}
COUNT_FIELDS = sum(map(len, HISTORY_LAYOUT.values()))
ARRAY_SHAPE = (COUNT_FIELDS, CROP[3], CROP[2])
CONTROL_ALLOWANCE = 20_000_000
RETURN_ALLOWANCE = 12_000
REUSE_LAYOUTS = {
    "aux": (HISTORY_LAYOUT, "wrfsubhf"),
    "cloud": (CLOUD_HISTORY_LAYOUT, "wrfsubhf"),
    "profile": (PROFILE_LAYOUT, "wrfprsf"),
    "ascent": (ASCENT_LAYOUT, "wrfprsf"),
}


class BudgetReached(RuntimeError):
    pass


def previous_vpn_charge(base, site, status):
    charge = status["prior_vpn_bytes"] + status["charged_bytes"] + status["budget_reserve_bytes"]
    receipts = {path.parent.name: path for path in (base / ".pipeline/retired_sources").glob("*/ledger.json")}
    for sibling in base.parent.glob(f"{base.name}_*"):
        sibling_ledger = sibling / ".pipeline/ledger.json"
        if sibling_ledger.is_file():
            receipts[sibling.name] = sibling_ledger
    receipts.pop(site.name, None)
    for path in receipts.values():
        charge += json.loads(path.read_text())["charged"]
    return charge


def stratified(cycles, limit, rng):
    groups = defaultdict(list)
    for sample in cycles:
        groups[sample.cycle[:6]].append(sample)
    for values in groups.values():
        rng.shuffle(values)
    result = []
    while len(result) < limit and groups:
        for month in rng.permutation(sorted(groups)):
            result.append(groups[month].pop())
            if not groups[month]:
                del groups[month]
            if len(result) == limit:
                break
    return result


class ReturnLedger:
    def __init__(self, site, pipeline, allowance, existing, shape=ARRAY_SHAPE):
        self.site = site
        self.pipeline = pipeline
        self.path = pipeline / "ledger.json"
        self.lock = Lock()
        self.allowance = allowance
        self.existing = existing
        self.shape = shape
        self.max_bytes = int(np.prod(shape)) * 4 + 256
        self.state = json.loads(self.path.read_text()) if self.path.is_file() else {"charged": 0, "completed": {}}
        self.started = monotonic()
        self.initial_bytes = self.received
        self.published_bytes = self.initial_bytes
        self.last_publish = self.started - 4.0

    @property
    def received(self):
        return sum(record["wire_bytes"] for record in self.state["completed"].values())

    def charge(self, size):
        with self.lock:
            if self.state["charged"] + size > self.allowance:
                raise BudgetReached("The cumulative VPN allocation is exhausted")
            self.state["charged"] += size
            atomic_json(self.path, self.state)

    def validated(self, case):
        record = self.state["completed"].get(case["cycle"])
        path = self.site / case["split"] / (case["cycle"] + ".npy")
        return record is not None and path.is_file() and sha256(path.read_bytes()).hexdigest() == record["sha256"]

    def return_shape(self, case):
        return self.shape

    def stored_payload(self, case, payload, array):
        return payload

    def observe_remote(self, lane, job, state):
        pass

    def status_details(self):
        return {}

    def save(self, case, payload, metadata):
        cycle = case["cycle"]
        wire_checksum = sha256(payload).hexdigest()
        if wire_checksum != metadata["sha256"]:
            raise ValueError("Cloud crop checksum mismatch")
        array = np.load(io.BytesIO(payload), allow_pickle=False)
        if array.shape != self.return_shape(case) or array.dtype != np.dtype("<f4") or not np.isfinite(array).all():
            raise ValueError("Invalid auxiliary crop tensor")
        stored = self.stored_payload(case, payload, array)
        checksum = wire_checksum if stored is payload else sha256(stored).hexdigest()
        path = self.site / case["split"] / (cycle + ".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(stored)
        temporary.replace(path)
        entry = {"split": case["split"], "wire_bytes": metadata["size"], "sha256": checksum, "bytes": len(stored)}
        if substitutions := metadata.get("source_substitutions"):
            entry["source_substitutions"] = substitutions
        with self.lock:
            self.state["completed"][cycle] = entry
            atomic_json(self.path, self.state)

    def progress(self, planned, phase="running"):
        now = monotonic()
        with self.lock:
            if phase == "running" and now - self.last_publish < 4:
                return
            successful = len(self.state["completed"])
            payload_bytes = self.received
            speed = (payload_bytes - self.initial_bytes) / max(now - self.started, 1)
            recent_speed = (payload_bytes - self.published_bytes) / max(now - self.last_publish, 1)
            self.last_publish = now
            self.published_bytes = payload_bytes
            state = {"phase": phase, "complete": successful, "scheduled": planned, "payload_bytes": payload_bytes,
                     "average_payload_bytes_per_second": speed, "payload_bytes_per_second": recent_speed,
                     "charged_bytes": self.state["charged"],
                     "cumulative_charge_bytes": self.existing + self.state["charged"],
                     "remaining_bytes": self.allowance - self.state["charged"], **self.status_details()}
            atomic_json(self.pipeline / "status.json", state)
            width = 22
            filled = min(width, width * successful // max(planned, 1))
            bar = "█" * filled + "░" * (width - filled)
            print(f"{phase} {bar} {successful}/{planned} | {payload_bytes/1e6:.2f} MB received | "
                  f"{recent_speed/1e6:.2f} MB/s | cumulative {state['cumulative_charge_bytes']/1e9:.4f} GB", flush=True)


def receive(remote, ready, case, ledger):
    size = ready["size"]
    if type(size) is not int or not 0 < size <= ledger.max_bytes + 16384 or ready["raw_size"] > ledger.max_bytes:
        raise ValueError("Unexpected auxiliary payload size")
    ledger.charge(size + RETURN_ALLOWANCE)
    payload = remote.api(f"files/{remote.job}/{case['cycle']}.npy.zst", limit=size)
    if len(payload) != size:
        raise ValueError("Incorrect compressed payload length")
    raw = decompress_return(payload)
    if len(raw) != ready["raw_size"]:
        raise ValueError("Incorrect decompressed payload length")
    ledger.save(case, raw, ready)


def run_lane(index, cases, ledger, planned, layout, product, *, stop_at=None):
    connection = ledger.pipeline / f"session-{index}.json"
    transient = (OSError, RuntimeError, ValueError, WebSocketException, SubprocessError)
    for attempt in range(1, 5):
        if stop_at is not None and time() >= stop_at:
            return
        pending = {case["cycle"]: case for case in cases if not ledger.validated(case)}
        if not pending:
            return
        remote = None
        try:
            if not connection.is_file():
                launch(connection)
            remote = Remote(connection)
            if remote.job:
                remote.reset_job()
            plan = []
            for cycle, case in pending.items():
                selected = case.get("layout", layout)
                plan.append([cycle, list(selected), selected, product])
            remote.start(plan, parallel=6, streams=32, compression_level=14, origin=360)
            deadline = monotonic() + 180
            last_ack = 0.0
            with ThreadPoolExecutor(max_workers=2) as returns:
                while pending:
                    if stop_at is not None and time() >= stop_at:
                        return
                    try:
                        state = remote.state()
                    except HTTPError as error:
                        if error.code != 404 or monotonic() > deadline:
                            raise
                        sleep(2)
                        continue
                    if time() - state["updated"] > 75:
                        raise TimeoutError("Cloud crop status is stale")
                    ledger.observe_remote(index, remote.job, state)
                    launches = {ready["cycle"]: returns.submit(receive, remote, ready, pending[ready["cycle"]], ledger)
                                for ready in state["ready"] if ready["cycle"] in pending}
                    for cycle, transfer in launches.items():
                        transfer.result()
                        del pending[cycle]
                    errors = state["errors"]
                    if errors:
                        count = len(errors)
                        first = next(iter(errors.values()))
                        raise RuntimeError(f"Cloud skipped {count} auxiliary crops. {first}")
                    accepted = [ready["cycle"] for ready in state["ready"]]
                    if accepted or monotonic() - last_ack > 20:
                        remote.acknowledge(accepted, [])
                        last_ack = monotonic()
                    if launches:
                        deadline = monotonic() + 180
                    if monotonic() > deadline:
                        raise TimeoutError("Cloud crop progress stalled")
                    ledger.progress(planned)
                    if pending:
                        sleep(0.8)
            return
        except BudgetReached:
            raise
        except transient as error:
            # No connection credentials or complete request URLs are emitted.
            print(f"Auxiliary lane {index + 1} attempt {attempt}: {type(error).__name__}", flush=True)
            if isinstance(error, RuntimeError) and str(error).startswith("Cloud skipped"):
                print(str(error), flush=True)
            if attempt == 4:
                raise RuntimeError("Auxiliary lane exhausted four recovery attempts") from None
            pause = attempt * 2
            if isinstance(error, HTTPError) and error.code == 429:
                retry_after = error.headers.get("Retry-After", "")
                pause = max(30, int(retry_after)) if retry_after.isdecimal() else 30
            sleep(pause)
        finally:
            if remote is not None:
                remote.close()
