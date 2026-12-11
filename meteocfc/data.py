"""Validate the HRRR archive and load normalized forecast pairs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from itertools import islice
from pathlib import Path
import io
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from .windows import (
    MAX_TRAIN_ORIGIN, SPLIT_END, cycle_path, frame_minutes,
    window_minutes, window_origins,
)


CHANNELS = ("UGRD_10m", "VGRD_10m", "TMP_2m", "PRES_surface", "PRATE_surface")
UNITS = ("m s-1", "m s-1", "K", "Pa", "kg m-2 s-1")
CROP = (800, 530, 64, 64)
SPLITS = {2021: "train", 2022: "train", 2023: "train", 2024: "val", 2025: "test"}
RETENTION_PATH = Path(".pipeline/retention.json")


@dataclass(frozen=True)
class HrrrProtocol:
    history_leads: tuple[int, ...]
    future_leads: tuple[int, ...]
    train_hours: tuple[int, ...]
    evaluation_hours: tuple[int, ...]
    keep_valid_times_in_split: bool = False

    @property
    def history_shape(self) -> tuple[int, ...]:
        return len(self.history_leads), len(CHANNELS), CROP[3], CROP[2]

    @property
    def future_shape(self) -> tuple[int, ...]:
        return len(self.future_leads), len(CHANNELS), CROP[3], CROP[2]

    def hours(self, split: str) -> tuple[int, ...]:
        return self.train_hours if split == "train" else self.evaluation_hours

    def cycle_fields(self) -> dict:
        if self.train_hours == self.evaluation_hours:
            return {"cycle_hours_utc": list(self.train_hours)}
        return {
            "cycle_hours_by_split_utc": {
                split: list(self.hours(split)) for split in ("train", "val", "test")
            },
            "keep_valid_times_in_split": self.keep_valid_times_in_split,
        }


DEFAULT_PROTOCOL = HrrrProtocol(
    tuple(range(0, 361, 60)), (375, 390, 405, 420),
    tuple(range(24)), tuple(range(0, 24, 3)), keep_valid_times_in_split=True,
)


def protocol_for(name: str) -> HrrrProtocol:
    if name != "hrrr_6h":
        raise ValueError(f"Unknown HRRR dataset protocol {name!r}")
    return DEFAULT_PROTOCOL


def planned_cycles(protocol: HrrrProtocol = DEFAULT_PROTOCOL) -> dict[str, str]:
    day = date(2021, 1, 1)
    cycles = {}
    max_lead = timedelta(minutes=protocol.future_leads[-1])
    while day < date(2026, 1, 1):
        split = SPLITS[day.year]
        for hour in protocol.hours(split):
            cycle = datetime.combine(day, time(hour))
            if protocol.keep_valid_times_in_split and cycle + max_lead >= SPLIT_END[split]:
                continue
            cycles[f"{cycle:%Y%m%d%H}"] = split
        day += timedelta(days=1)
    return cycles


@dataclass(frozen=True)
class Sample:
    cycle: str
    path: Path
    size: int
    sha256: str
    protocol: HrrrProtocol = DEFAULT_PROTOCOL
    origin: int | None = None
    minutes: tuple[int, ...] = ()


@dataclass(frozen=True)
class Archive:
    samples: dict[str, tuple[Sample, ...]]
    fingerprint: str
    missing: tuple[str, ...]
    protocol: HrrrProtocol = DEFAULT_PROTOCOL
    retained_cohort_sha256: str | None = None


@dataclass(frozen=True)
class ChannelStats:
    mean: tuple[float, ...]
    std: tuple[float, ...]
    values_per_channel: int


def read_archive(
    root: Path, *, allow_missing: bool = False, expected_cycles: dict[str, str] | None = None,
    protocol: HrrrProtocol = DEFAULT_PROTOCOL,
) -> Archive:
    path = root / "manifest.json"
    raw = path.read_bytes()
    manifest = json.loads(raw)
    fingerprint = sha256(raw).hexdigest()
    expected = planned_cycles(protocol) if expected_cycles is None else expected_cycles
    if manifest.get("storage") != "cycle_npy":
        raise ValueError("The six-hour archive requires cycle bundles")
    last = manifest["last_training_origin_minutes"]
    origins = {cycle: window_origins(cycle, split, last) for cycle, split in expected.items()}
    required = {
        "source": "s3://noaa-hrrr-bdp-pds", "domain": "conus", "product": "wrfsubhf",
        "crop_x_y_width_height": list(CROP), **protocol.cycle_fields(),
        "history_minutes_from_cycle": list(protocol.history_leads),
        "future_minutes_from_cycle": list(protocol.future_leads),
        "channels": list(CHANNELS), "units": list(UNITS), "wind_components": "grid_relative",
        "dimension_order": ["lead", "channel", "y", "x"], "dtype": "float32",
        "years_by_split": {str(year): split for year, split in SPLITS.items()},
        "expected_count": sum(map(len, origins.values())), "expected_cycle_count": len(expected),
    }
    for field, value in required.items():
        if manifest.get(field) != value:
            raise ValueError(f"Manifest field {field!r} does not match the experiment")

    rows = manifest["samples"]
    groups: dict[str, list[Sample]] = {name: [] for name in ("train", "val", "test")}
    seen = set()
    paths = set()
    for item in rows:
        cycle = item["cycle_utc"]
        if cycle not in expected or cycle in seen:
            raise ValueError(f"Unexpected or duplicate cycle {cycle!r}")
        seen.add(cycle)
        split = expected[cycle]
        relative = cycle_path(cycle, split)
        if item["path"] != relative.as_posix():
            raise ValueError(f"Sample path does not match its split or cycle: {item['path']!r}")
        path = root / relative
        paths.add(path)
        minutes = tuple(item["frame_minutes"])
        allowed = frame_minutes(window_origins(cycle, split, MAX_TRAIN_ORIGIN))
        if (tuple(item["origins"]) != origins[cycle] or minutes != tuple(sorted(set(minutes)))
                or not set(frame_minutes(origins[cycle])).issubset(minutes)
                or not set(minutes).issubset(allowed)):
            raise ValueError(f"Invalid frame or window schedule: {cycle}")
        groups[split].extend(
            Sample(cycle, path, item["bytes"], item["sha256"], protocol, origin, minutes)
            for origin in origins[cycle]
        )
    missing = tuple(sorted(expected.keys() - seen))
    if set(missing) != {item["cycle_utc"] for item in manifest["missing"]}:
        raise ValueError("Manifest does not account for all missing cycles")
    if missing and not allow_missing:
        raise ValueError(f"Archive is incomplete: {len(missing)} cycles are missing")
    if manifest["actual_count"] != sum(map(len, groups.values())) or manifest["sample_counts"] != {
        split: len(samples) for split, samples in groups.items()
    }:
        raise ValueError("Manifest sample counts do not match its records")
    if manifest["actual_cycle_count"] != len(rows):
        raise ValueError("Manifest cycle count does not match its records")
    if any(not samples for samples in groups.values()):
        raise ValueError("Each split must contain data")
    disk_paths = {file for split in groups for file in (root / split).glob("*/*.npy")}
    retention_path = root / RETENTION_PATH
    retained_cohort = None
    required_paths = paths
    if retention_path.is_file():
        retention = json.loads(retention_path.read_text())
        removed = set(retention["removed_training_cycles"])
        retained_cohort = retention["cohort_sha256"]
        if (retention.get("archive_sha256") != fingerprint or not retained_cohort
                or not removed <= {sample.cycle for sample in groups["train"]}):
            raise ValueError("The training archive retention record does not match the original manifest")
        retired_paths = {sample.path for sample in groups["train"] if sample.cycle in removed}
        required_paths = paths - retired_paths
        groups["train"] = [sample for sample in groups["train"] if sample.cycle not in removed]
        if not groups["train"]:
            raise ValueError("The retained archive must contain training windows")
    if required_paths - disk_paths or disk_paths - paths:
        raise ValueError("Samples on disk do not match the manifest")
    return Archive(
        {split: tuple(sorted(samples, key=lambda sample: sample.cycle)) for split, samples in groups.items()},
        fingerprint,
        missing,
        protocol,
        retained_cohort,
    )


def load_sample(sample: Sample, *, verify: bool = False) -> tuple[np.ndarray, np.ndarray]:
    values = load_bundle(sample, verify=verify)
    history, future = window_minutes(sample.origin)
    return (values[[sample.minutes.index(lead) for lead in history]],
            values[[sample.minutes.index(lead) for lead in future]])


def load_bundle(sample: Sample, *, verify: bool) -> np.ndarray:
    if verify:
        raw = sample.path.read_bytes()
        if len(raw) != sample.size or sha256(raw).hexdigest() != sample.sha256:
            raise ValueError(f"Sample checksum mismatch: {sample.path}")
        values = np.load(io.BytesIO(raw), allow_pickle=False)
        if values.shape != (len(sample.minutes), len(CHANNELS), CROP[3], CROP[2]):
            raise ValueError(f"Unexpected cycle bundle shape: {sample.path}")
        if values.dtype != np.dtype("<f4") or not np.isfinite(values).all():
            raise ValueError(f"Unexpected cycle bundle values: {sample.path}")
        return values
    return np.load(sample.path, mmap_mode="r", allow_pickle=False)


def _bounded_map(pool: ThreadPoolExecutor, function, samples: tuple[Sample, ...], batch_size: int = 32):
    pending = iter(samples)
    while batch := tuple(islice(pending, batch_size)):
        yield from pool.map(function, batch)


def audit_archive(archive: Archive, workers: int) -> ChannelStats:
    """Check every sample before training and compute moments from training only."""
    if archive.retained_cohort_sha256:
        raise ValueError("Use the original audited training normalization for the retained cohort")
    totals = np.zeros(len(CHANNELS), dtype=np.float64)
    squares = np.zeros_like(totals)
    count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, samples in archive.samples.items():
            bundles = {}
            used = {}
            for sample in samples:
                bundles[sample.path] = sample
                used.setdefault(sample.path, set()).update(
                    minute for axis in window_minutes(sample.origin) for minute in axis
                )
            records = tuple(bundles.values())
            results = _bounded_map(pool, lambda item: load_bundle(item, verify=True), records)
            for sample, frames in zip(records, results, strict=True):
                if split == "train":
                    indices = [i for i, lead in enumerate(sample.minutes) if lead in used[sample.path]]
                    values = frames[indices].transpose(1, 0, 2, 3)
                    values = values.reshape(len(CHANNELS), -1).astype(np.float64)
                    totals += values.sum(axis=1)
                    squares += np.einsum("ij,ij->i", values, values)
                    count += values.shape[1]
    mean = totals / count
    variance = np.maximum(squares / count - mean**2, 0)
    std = np.maximum(np.sqrt(variance), 1e-6)
    return ChannelStats(tuple(mean.tolist()), tuple(std.tolist()), count)


class HRRRDataset(Dataset):
    """Read and normalize six-hour windows from cycle bundles."""

    def __init__(self, samples: tuple[Sample, ...], stats: ChannelStats) -> None:
        self.samples = samples
        self.mean = np.asarray(stats.mean, dtype=np.float32).reshape(1, -1, 1, 1)
        self.std = np.asarray(stats.std, dtype=np.float32).reshape(1, -1, 1, 1)

    def _normalize(self, field: np.ndarray) -> np.ndarray:
        return (field - self.mean) / self.std

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        history, future = load_sample(self.samples[index])
        return torch.from_numpy(self._normalize(history)), torch.from_numpy(self._normalize(future))
