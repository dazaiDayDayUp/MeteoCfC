"""Complete quarter-hour history on the archived 2024 HRRR evaluation windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from time import time

import numpy as np

from ..data import CROP, protocol_for, read_archive
from ..training import atomic_json
from .transfer import (ARRAY_SHAPE, CONTROL_ALLOWANCE, CORE_FIELDS, HISTORY_LAYOUT, BudgetReached, ReturnLedger,
                        previous_vpn_charge, run_lane, stratified)


EXTENSION_BYTES = 1_200_000_000
SHARED_BUDGET_BYTES = 20_500_000_000
MINUTES = tuple(minute for minute in range(15, 360, 15) if minute % 60)
REUSABLE = (315, 330, 345)
SHAPE = (len(MINUTES) * len(CORE_FIELDS), CROP[3], CROP[2])
LAYOUT = {minute: CORE_FIELDS for minute in MINUTES}
REUSE_INDICES = tuple(index for index, (minute, _) in enumerate(
    (minute, field) for minute, fields in HISTORY_LAYOUT.items() for field in fields) if minute in REUSABLE)


def fixed_scope(archive):
    samples = archive.samples["val"]
    if len(samples) != 2926 or any(sample.origin != 360 or not sample.cycle.startswith("2024") for sample in samples):
        raise ValueError("The authorized cohort is the 2,926 origin +6h windows of 2024")
    return samples


def scan_reusable(source, archive, samples):
    source_plan = source / ".pipeline/plan.json"
    source_ledger = source / ".pipeline/ledger.json"
    if not source_plan.is_file() or not source_ledger.is_file():
        return {}
    plan = json.loads(source_plan.read_text())
    if plan["archive_sha256"] != archive.fingerprint or plan["layout"] != json.loads(json.dumps(HISTORY_LAYOUT)):
        raise ValueError("The candidate reuse archive does not match the dense-history cohort or field layout")
    records = json.loads(source_ledger.read_text())["completed"]
    reused = {}
    for sample in samples:
        record = records.get(sample.cycle)
        path = source / "val" / f"{sample.cycle}.npy"
        if record is None or record["split"] != "val" or not path.is_file():
            continue
        raw = path.read_bytes()
        if sha256(raw).hexdigest() == record["sha256"]:
            reused[sample.cycle] = record["sha256"]
    return reused


def get_plan(base, pipeline, reusable_root, archive):
    path = pipeline / "plan.json"
    samples = fixed_scope(archive)
    contract = {"archive_sha256": archive.fingerprint, "crop": list(CROP), "validation_year": 2024,
                "forecast_origin_minutes": 360, "dense_minutes": list(MINUTES), "reuse_minutes": list(REUSABLE),
                "approved_extension_bytes": EXTENSION_BYTES, "base": str(base)}
    if path.is_file():
        existing = json.loads(path.read_text())
        if (Path(existing["base"]).resolve() != base.resolve()
                or any(existing[key] != value for key, value in contract.items() if key != "base")):
            raise ValueError("The dense history plan differs from the saved acquisition contract")
        cycles = [case["cycle"] for case in existing["cases"]]
        if len(cycles) != len(samples) or set(cycles) != {sample.cycle for sample in samples}:
            raise ValueError("The saved plan contains a different set of validation cycles")
        return existing
    reused = scan_reusable(reusable_root, archive, samples)
    randomized = stratified(samples, len(samples), np.random.default_rng(2355))
    cases = [{"split": "val", "cycle": sample.cycle, "reuse_sha256": reused.get(sample.cycle)} for sample in randomized]
    plan = {**contract, "cases": cases, "reuse_count": len(reused)}
    atomic_json(path, plan)
    return plan


class DenseReturnLedger(ReturnLedger):
    def __init__(self, site, pipeline, allowance, existing, source):
        super().__init__(site, pipeline, allowance, existing, shape=SHAPE)
        self.source = source

    def return_shape(self, case):
        return (sum(len(fields) for fields in case["layout"].values()), *SHAPE[1:])

    def stored_payload(self, case, payload, array):
        digest = case["reuse_sha256"]
        if digest is None:
            return payload
        path = self.source / "val" / f"{case['cycle']}.npy"
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("The reused historical fields differ from their verified checksum")
        original = np.load(BytesIO(raw), allow_pickle=False)
        if original.shape != ARRAY_SHAPE or original.dtype != np.dtype("<f4"):
            raise ValueError("Unexpected shape or dtype for reused history fields")
        merged = np.concatenate((array, original[list(REUSE_INDICES)]))
        if merged.shape != SHAPE or not np.isfinite(merged).all():
            raise ValueError("The merged historical crop is invalid")
        target = BytesIO()
        np.save(target, merged, allow_pickle=False)
        return target.getvalue()


def acquire(base, sessions, stop_at):
    archive = read_archive(base, protocol=protocol_for("hrrr_6h"))
    source = base.with_name(f"{base.name}_aux")
    site = base.with_name(f"{base.name}_dense_validation")
    pipeline = site / ".pipeline"
    pipeline.mkdir(parents=True, exist_ok=True)
    original = base / ".pipeline"
    with (original / "runner.lock").open("a") as main_lock, (pipeline / "runner.lock").open("a") as lock:
        flock(main_lock, LOCK_EX | LOCK_NB)
        flock(lock, LOCK_EX | LOCK_NB)
        status = json.loads((original / "status.json").read_text())
        if status["phase"] != "complete" or status["budget_bytes"] != SHARED_BUDGET_BYTES:
            raise ValueError("The authorization applies to the completed 20.5 GB main acquisition")
        existing = previous_vpn_charge(base, site, status)
        cap = min(EXTENSION_BYTES, SHARED_BUDGET_BYTES + EXTENSION_BYTES - existing)
        plan = get_plan(base, pipeline, source, archive)
        ledger = DenseReturnLedger(site, pipeline, cap, existing, source)
        samples = plan["cases"]
        pending = []
        for case in samples:
            if not ledger.validated(case):
                old = source / "val" / f"{case['cycle']}.npy"
                reused = case["reuse_sha256"] if old.is_file() else None
                layout = {m: fields for m, fields in LAYOUT.items() if not reused or m not in REUSABLE}
                pending.append({**case, "reuse_sha256": reused, "layout": layout})
        print(f"2024 history: {len(samples):,} planned, {plan['reuse_count']:,} use verified frames."
              f" Missing in this run: {len(pending):,}.", flush=True)
        if not pending and (site / "manifest.json").is_file():
            return
        if pending and (stop_at is None or time() < stop_at):
            try:
                ledger.charge(CONTROL_ALLOWANCE)
                ledger.progress(len(samples), "running")
                with ThreadPoolExecutor(max_workers=sessions) as pool:
                    jobs = [pool.submit(run_lane, i, pending[i::sessions], ledger, len(samples), LAYOUT,
                                        "wrfsubhf", stop_at=stop_at) for i in range(sessions) if pending[i::sessions]]
                    for job in jobs:
                        job.result()
            except BudgetReached:
                ledger.progress(len(samples), "budget_reached")
                raise
            except Exception:
                ledger.progress(len(samples), "partial")
                raise
        remaining = sum(not ledger.validated(case) for case in samples)
        phase = "paused" if remaining else "complete"
        if phase == "complete":
            manifest = {"archive_sha256": archive.fingerprint, "validation_year": 2024, "origin_minutes": 360,
                        "additional_history_minutes": MINUTES, "shape": SHAPE, "count": len(samples),
                        "received_bytes": ledger.received, "charged_bytes": ledger.state["charged"],
                        "bundles": ledger.state["completed"]}
            atomic_json(site / "manifest.json", manifest)
        ledger.progress(len(samples), phase)


def show_progress(base, port, stop_at, *, site=None):
    work = (site or base.with_name(f"{base.name}_dense_validation")) / ".pipeline"
    resources = {"/": (Path(__file__).with_name("dense_dashboard.html"), "text/html; charset=utf-8"),
                 "/status.json": (work / "status.json", "application/json")}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            resource = resources.get(self.path.split("?", 1)[0])
            if resource is None or not resource[0].is_file():
                self.send_error(404)
                return
            path, mimetype = resource
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Progress http://127.0.0.1:{port}/", flush=True)
        if stop_at is None:
            server.serve_forever()
        else:
            server.timeout = 1
            while time() < stop_at:
                server.handle_request()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("datasets/hrrr_wrfsubhf_6h"))
    parser.add_argument("--sessions", type=int, default=4)
    parser.add_argument("--stop-at", type=datetime.fromisoformat)
    parser.add_argument("--progress-port", type=int)
    args = parser.parse_args()
    if not 1 <= args.sessions <= 8:
        parser.error("Choose one to eight cloud lanes")
    if args.stop_at is not None and args.stop_at.tzinfo is None:
        parser.error("--stop-at must include a time zone")
    deadline = args.stop_at.timestamp() if args.stop_at else None
    if args.progress_port is not None:
        show_progress(args.base, args.progress_port, deadline)
    else:
        acquire(args.base, args.sessions, deadline)


if __name__ == "__main__":
    main()
