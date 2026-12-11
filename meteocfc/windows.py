"""Time-window layout and file names for the fixed-crop HRRR archive."""

from datetime import datetime, timedelta
from pathlib import Path


BASE_ORIGIN = 360
MAX_TRAIN_ORIGIN = 720
FORECAST_LEADS = (15, 30, 45, 60)
SPLIT_END = {
    "train": datetime(2024, 1, 1),
    "val": datetime(2025, 1, 1),
    "test": datetime(2026, 1, 1),
}


def window_origins(cycle: str, split: str, last_train_origin: int) -> tuple[int, ...]:
    if not BASE_ORIGIN <= last_train_origin <= MAX_TRAIN_ORIGIN or last_train_origin % 60:
        raise ValueError("The last training origin must be an hour from +6 through +12")
    init = datetime.strptime(cycle, "%Y%m%d%H")
    end = last_train_origin if split == "train" else BASE_ORIGIN
    return tuple(
        origin for origin in range(BASE_ORIGIN, end + 1, 60)
        if init + timedelta(minutes=origin + FORECAST_LEADS[-1]) < SPLIT_END[split]
    )


def window_minutes(origin: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return tuple(range(origin - 360, origin + 1, 60)), tuple(origin + lead for lead in FORECAST_LEADS)


def frame_minutes(origins: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted({minute for origin in origins for axis in window_minutes(origin) for minute in axis}))


def cycle_path(cycle: str, split: str, extension: str = ".npy") -> Path:
    return Path(split) / cycle[:4] / f"{cycle[:8]}T{cycle[8:]}Z{extension}"
