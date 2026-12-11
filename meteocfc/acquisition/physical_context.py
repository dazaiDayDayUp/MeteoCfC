"""Acquire co-timed boundary-layer and storm-state histories on the fixed HRRR crop."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import disk_usage

import numpy as np

from ..context_fields import PHYSICAL_FIELDS, ordered_fields
from ..data import CROP, protocol_for, read_archive
from ..training import atomic_json
from .transfer import (REUSE_LAYOUTS, CONTROL_ALLOWANCE, BudgetReached, ReturnLedger,
                       previous_vpn_charge, run_lane, stratified)
from .dense_validation import LAYOUT as DENSE_LAYOUT, show_progress


APPROVED_BYTES = 10_000_000_000
CONTROL_RESERVE = 350_000_000
DISK_RESERVE = 8_000_000_000
PLAN_SEED = 2634
MAX_TRAIN = 16_384
DENSE_FIELDS = ordered_fields({"wrfsubhf": DENSE_LAYOUT})
FIELD_ROWS = (CROP[3], CROP[2])


def case_fields(split):
    return PHYSICAL_FIELDS + (DENSE_FIELDS if split == "train" else ())


def reuse_catalog(base, archive):
    reusable = defaultdict(list)
    for name, (layout, product) in REUSE_LAYOUTS.items():
        root = base.with_name(f"{base.name}_{name}")
        if not (root / ".pipeline/plan.json").is_file() or not (root / ".pipeline/ledger.json").is_file():
            continue
        plan = json.loads((root / ".pipeline/plan.json").read_text())
        if (plan["archive_sha256"] != archive.fingerprint or plan["origin_minutes"] != 360
                or plan["layout"] != json.loads(json.dumps(layout))):
            raise ValueError(f"Prior {name} fields have a different recorded provenance")
        records = json.loads((root / ".pipeline/ledger.json").read_text())["completed"]
        fields = ordered_fields({product: layout})
        for cycle, entry in records.items():
            path = root / entry["split"] / f"{cycle}.npy"
            if path.is_file() and path.stat().st_size == entry["bytes"]:
                reusable[cycle].append((path, entry["sha256"], fields))
    return reusable


def planned_training(archive, reusable):
    samples = archive.samples["train"]
    peaks = np.load("runs/hrrr_6h_research/train_rain_peaks.npy", allow_pickle=False)
    if peaks.shape != (len(samples),):
        raise ValueError("Training rain peaks differ from the audited window list")
    eligible = [(sample, peak) for sample, peak in zip(samples, peaks, strict=True) if sample.origin == 360]
    rng = np.random.default_rng(PLAN_SEED)
    reuse = stratified([s for s, _ in eligible if s.cycle in reusable], MAX_TRAIN, rng)
    wet = stratified([s for s, p in eligible if s.cycle not in reusable and p >= 10], MAX_TRAIN, rng)
    rest = stratified([s for s, p in eligible if s.cycle not in reusable and p < 10], MAX_TRAIN, rng)
    sources = tuple(iter(group) for group in (reuse, wet, rest))
    result = []
    while len(result) < MAX_TRAIN:
        pick = len(result)
        preferred = 0 if pick % 4 == 0 else 1 if pick % 17 == 1 else 2
        sample = next(sources[preferred], None)
        if sample is None and preferred != 2:
            sample = next(sources[2], None)
        if sample is None:
            raise ValueError("Not enough origin-matched training windows for the locked cohort")
        result.append(sample.cycle)
    return result


def get_plan(pipeline, archive, reusable, previous):
    path = pipeline / "plan.json"
    settings = {"schema": 1, "archive_sha256": archive.fingerprint, "crop": list(CROP), "origin_minutes": 360,
                "approved_extension_bytes": APPROVED_BYTES, "control_reserve_bytes": CONTROL_RESERVE,
                "physical_fields": list(map(list, PHYSICAL_FIELDS)), "extra_training_fields": list(map(list, DENSE_FIELDS)),
                "val": [s.cycle for s in archive.samples["val"]]}
    if path.is_file():
        plan = json.loads(path.read_text())
        if any(plan.get(key) != value for key, value in settings.items()):
            raise ValueError("The locked crop, validation cases or field layout has changed")
        if plan["starting_vpn_charge_bytes"] > previous:
            raise ValueError("The existing VPN receipts are smaller than the locked starting charge")
        return plan
    plan = {**settings, "starting_vpn_charge_bytes": previous, "train": planned_training(archive, reusable)}
    atomic_json(path, plan)
    return plan


def prepare_case(split, cycle, sources):
    fields = case_fields(split)
    desired = set(fields)
    reused = {}
    for path, digest, recorded in sources:
        for position, field in enumerate(recorded):
            if field in desired and field not in reused:
                reused[field] = (path, digest, position, len(recorded))
    missing = [field for field in fields if field not in reused]
    layout = {}
    for product, minute, name, level in missing:
        layout.setdefault(product, {}).setdefault(minute, []).append((name, level))
    layout = {product: dict(sorted(timestamps.items())) for product, timestamps in layout.items()}
    return {"split": split, "cycle": cycle, "layout": layout, "reused": reused,
            "wire_fields": ordered_fields(layout)}


class PhysicalLedger(ReturnLedger):
    def __init__(self, site, pipeline, previous, allowance):
        super().__init__(site, pipeline, allowance, previous,
                         shape=(len(case_fields("train")), *FIELD_ROWS))
        self.cloud = {}
        self.active_counts = {}

    def return_shape(self, case):
        return (len(case["wire_fields"]), *FIELD_ROWS)

    def stored_payload(self, case, payload, array):
        recovered = dict(zip(case["wire_fields"], array, strict=True))
        cached = {}
        for field, (path, digest, position, count) in case["reused"].items():
            if path not in cached:
                raw = path.read_bytes()
                if sha256(raw).hexdigest() != digest:
                    raise ValueError(f"Previously verified field source changed for {case['cycle']}")
                source = np.load(BytesIO(raw), allow_pickle=False)
                if source.shape != (count, *FIELD_ROWS) or source.dtype != np.dtype("<f4"):
                    raise ValueError("Unexpected shape of previously verified fields")
                cached[path] = source
            recovered[field] = cached[path][position]
        output = np.stack([recovered[field] for field in case_fields(case["split"])])
        if not np.isfinite(output).all():
            raise ValueError("Merged physical context contains invalid values")
        file = BytesIO()
        np.save(file, output, allow_pickle=False)
        return file.getvalue()

    def observe_remote(self, lane, job, state):
        with self.lock:
            self.cloud[lane, job] = {key: state.get(key, 0) for key in
                                     ("s3_bytes", "s3_wall_ns", "decode_wall_ns", "compress_wall_ns", "decoded")}
            self.active_counts[lane] = len(state["active"])

    def status_details(self):
        counts = Counter(item["split"] for item in self.state["completed"].values())
        cloud = {key: sum(value[key] for value in self.cloud.values()) for key in
                 ("s3_bytes", "s3_wall_ns", "decode_wall_ns", "compress_wall_ns", "decoded")}
        return {"title": "HRRR 同裁块物理历史", "train_complete": counts["train"], "val_complete": counts["val"],
                "active_cloud_cycles": sum(self.active_counts.values()), "cloud_since_restart": cloud,
                "approved_extension_bytes": APPROVED_BYTES, "control_reserve_bytes": CONTROL_RESERVE}


def staged_cases(plan, train_count):
    train = plan["train"][:train_count]
    val = np.random.default_rng(PLAN_SEED + 2).permutation(plan["val"]).tolist()
    scheduled = []
    for index, cycle in enumerate(train):
        scheduled.extend(("val", match) for match in val[index * len(val) // len(train):
                                                        (index + 1) * len(val) // len(train)])
        scheduled.append(("train", cycle))
    return scheduled


def acquire(base, site, sessions):
    pipeline = site / ".pipeline"
    pipeline.mkdir(parents=True, exist_ok=True)
    downloads = base / ".pipeline"
    with (downloads / "runner.lock").open("a") as main_lock, (pipeline / "runner.lock").open("a") as lock:
        flock(main_lock, LOCK_EX | LOCK_NB)
        flock(lock, LOCK_EX | LOCK_NB)
        archive = read_archive(base, protocol=protocol_for("hrrr_6h"))
        status = json.loads((downloads / "status.json").read_text())
        if status["phase"] != "complete" or len(archive.samples["val"]) != 2926:
            raise ValueError("A complete audited main crop is required")
        reusable = reuse_catalog(base, archive)
        previous = previous_vpn_charge(base, site, status)
        plan = get_plan(pipeline, archive, reusable, previous)
        spent_after_plan = previous - plan["starting_vpn_charge_bytes"]
        allowance = APPROVED_BYTES - CONTROL_RESERVE - spent_after_plan
        ledger = PhysicalLedger(site, pipeline, previous, allowance)
        planned = staged_cases(plan, 13_312)
        pending = [prepare_case(split, cycle, reusable.get(cycle, ())) for split, cycle in planned
                   if not ledger.validated({"split": split, "cycle": cycle})]
        need_disk = sum(len(case_fields(case["split"])) * np.prod(FIELD_ROWS) * 4 + 256 for case in pending)
        if disk_usage(site).free < need_disk + DISK_RESERVE:
            raise OSError(f"The selected stage requires {need_disk/1e9:.2f} GB plus the disk reserve")
        print(f"Physical context: {len(planned):,} planned; {len(pending):,} pending.",
              flush=True)
        if not pending and (site / "manifest.json").is_file():
            return
        if pending:
            try:
                ledger.charge(CONTROL_ALLOWANCE)
                ledger.progress(len(planned), "running")
                with ThreadPoolExecutor(max_workers=sessions) as pool:
                    jobs = [pool.submit(run_lane, i, pending[i::sessions], ledger, len(planned), None, None)
                            for i in range(sessions) if pending[i::sessions]]
                    for job in jobs:
                        job.result()
            except BudgetReached:
                ledger.progress(len(planned), "budget_reached")
                raise
            except Exception:
                ledger.progress(len(planned), "partial")
                raise
        acquired = ledger.state["completed"]
        atomic_json(site / "manifest.json", {"archive_sha256": archive.fingerprint, "plan_sha256":
                    sha256((pipeline / "plan.json").read_bytes()).hexdigest(), "origin_minutes": 360, "crop": CROP,
                    "physical_fields": PHYSICAL_FIELDS, "extra_training_fields": DENSE_FIELDS,
                    "train": [cycle for split, cycle in planned if split == "train"], "val": plan["val"],
                    "bundles": {cycle: acquired[cycle] for _, cycle in planned},
                    "charged_bytes": ledger.state["charged"], "payload_bytes": ledger.received})
        ledger.progress(len(planned), "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("datasets/hrrr_wrfsubhf_6h"))
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--progress-port", type=int)
    args = parser.parse_args()
    if not 1 <= args.sessions <= 8:
        parser.error("Choose one to eight cloud lanes")
    site = args.base.with_name(f"{args.base.name}_physical_context")
    if args.progress_port:
        show_progress(args.base, args.progress_port, None, site=site)
    else:
        try:
            acquire(args.base, site, args.sessions)
        except BudgetReached as error:
            parser.exit(78, f"{error}\n")


if __name__ == "__main__":
    main()
