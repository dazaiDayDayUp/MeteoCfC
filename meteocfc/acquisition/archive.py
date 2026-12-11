"""Local cycle bundles and the durable download journal."""

from hashlib import file_digest, sha256
from pathlib import Path
from threading import RLock
import io
import json
import os
import sqlite3
import subprocess

import numpy as np

from ..data import CHANNELS, CROP, UNITS, SPLITS
from ..training import atomic_json
from ..windows import cycle_path, frame_minutes, window_origins


FRAME_SHAPE = (len(CHANNELS), CROP[3], CROP[2])


class CorruptBundle(ValueError):
    def __init__(self, cycle: str, path: Path):
        super().__init__(f"Final checksum mismatch: {path}")
        self.cycle = cycle


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def decompress_return(content: bytes) -> bytes:
    return subprocess.run(["zstd", "-qdc"], input=content, capture_output=True, check=True, timeout=30).stdout


def validate_frames(values: np.ndarray, width: int) -> None:
    if values.shape != (width, *FRAME_SHAPE) or values.dtype != np.dtype("<f4"):
        raise ValueError(f"Invalid cycle array {values.shape} {values.dtype}")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite cycle array")


def read_bundle(cycle: str, path: Path, record) -> dict[int, np.ndarray]:
    minutes, size, checksum, _ = record
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise CorruptBundle(cycle, path) from error
    if len(raw) != size or sha256(raw).hexdigest() != checksum:
        raise CorruptBundle(cycle, path)
    fields = np.load(io.BytesIO(raw), allow_pickle=False)
    validate_frames(fields, len(minutes))
    return dict(zip(minutes, fields, strict=True))


class Journal:
    def __init__(self, path: Path, lock=None):
        self.lock = lock if lock is not None else RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS bundles(
                cycle TEXT PRIMARY KEY, minutes TEXT NOT NULL, size INTEGER NOT NULL, digest TEXT NOT NULL,
                wire INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS attempts(
                cycle TEXT PRIMARY KEY, count INTEGER NOT NULL, error TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER NOT NULL);
        """)
        self.done = {row[0]: (tuple(json.loads(row[1])), *row[2:]) for row in self.db.execute(
            "SELECT cycle, minutes, size, digest, wire FROM bundles"
        )}
        self.errors = {row[0]: row[1:] for row in self.db.execute("SELECT cycle, count, error FROM attempts")}

    def counter(self, name: str) -> int:
        with self.lock:
            row = self.db.execute("SELECT value FROM counters WHERE name=?", (name,)).fetchone()
        return row[0] if row is not None else 0

    def count(self, name: str, size: int) -> None:
        with self.lock:
            self.db.execute(
                "INSERT INTO counters VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET value=value+excluded.value",
                (name, size),
            )
            self.db.commit()

    def received(self, cycle: str, minutes: tuple[int, ...], size: int, checksum: str, wire: int) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO bundles VALUES (?, ?, ?, ?, ?)",
                            (cycle, json.dumps(minutes), size, checksum, wire))
            self.db.execute("DELETE FROM attempts WHERE cycle=?", (cycle,))
            self.db.commit()
            self.done[cycle] = minutes, size, checksum, wire
            self.errors.pop(cycle, None)

    def forget(self, cycle: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM bundles WHERE cycle=?", (cycle,))
            self.db.commit()
            self.done.pop(cycle, None)

    def failed(self, cycle: str, message: str) -> None:
        with self.lock:
            count = self.errors.get(cycle, (0, ""))[0] + 1
            self.db.execute("INSERT OR REPLACE INTO attempts VALUES (?, ?, ?)", (cycle, count, message[:450]))
            self.db.commit()
            self.errors[cycle] = count, message[:450]


def save_bundle(path: Path, frames: np.ndarray) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as stream:
        np.save(stream, frames, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    size, checksum = temporary.stat().st_size, digest(temporary)
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return size, checksum


def write_manifest(root, protocol, cycles, last_origin, journal, counts):
    rows = []
    missing = []
    for cycle, split in cycles.items():
        origins = window_origins(cycle, split, last_origin)
        required = frame_minutes(origins)
        if cycle not in journal.done or not set(required).issubset(journal.done[cycle][0]):
            missing.append({"cycle_utc": cycle, "error": journal.errors.get(cycle, (0, ""))[1]})
            continue
        minutes, size, checksum, _ = journal.done[cycle]
        relative = cycle_path(cycle, split)
        path = root / relative
        if not path.is_file() or path.stat().st_size != size or digest(path) != checksum:
            raise CorruptBundle(cycle, path)
        rows.append({
            "cycle_utc": cycle, "path": relative.as_posix(), "bytes": size, "sha256": checksum,
            "frame_minutes": list(minutes), "origins": list(origins),
        })
    manifest = {
        "storage": "cycle_npy", "source": "s3://noaa-hrrr-bdp-pds", "domain": "conus", "product": "wrfsubhf",
        "crop_x_y_width_height": CROP, "grid_spacing_km": 3,
        **protocol.cycle_fields(), "years_by_split": SPLITS, "channels": CHANNELS, "units": UNITS,
        "wind_components": "grid_relative", "dimension_order": ["lead", "channel", "y", "x"], "dtype": "float32",
        "history_minutes_from_cycle": protocol.history_leads, "future_minutes_from_cycle": protocol.future_leads,
        "last_training_origin_minutes": last_origin,
        "expected_count": sum(counts.values()), "expected_cycle_count": len(cycles),
        "actual_count": sum(len(row["origins"]) for row in rows), "actual_cycle_count": len(rows),
        "sample_counts": {split: sum(len(row["origins"]) for row in rows if cycles[row["cycle_utc"]] == split)
                          for split in counts},
        "samples": rows, "missing": missing,
    }
    atomic_json(root / (".pipeline/partial_manifest.json" if missing else "manifest.json"), manifest)
    return manifest
