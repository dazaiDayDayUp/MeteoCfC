"""Known-time solar geometry for the fixed HRRR grid."""

from calendar import isleap
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .data import CHANNELS, CROP


def hrrr_coordinates(x_index: float, y_index: float) -> tuple[float, float]:
    """Invert NCEP's spherical tangent Lambert projection for fractional indices."""
    standard, central = np.radians((38.5, -97.5))
    first_lat, first_lon = np.radians((21.138, -122.72))
    exponent = np.sin(standard)
    constant = 6371229 * np.cos(standard) * np.tan(np.pi / 4 + standard / 2)**exponent / exponent
    first_radius = constant / np.tan(np.pi / 4 + first_lat / 2)**exponent
    first_angle = exponent * (first_lon - central)
    x = first_radius * np.sin(first_angle) + x_index * 3000
    y = -first_radius * np.cos(first_angle) + y_index * 3000
    latitude = 2 * np.arctan((constant / np.hypot(x, y))**(1 / exponent)) - np.pi / 2
    longitude = central + np.arctan2(x, -y) / exponent
    return float(np.degrees(latitude)), float(np.degrees(longitude))


def zenith_cosine(timestamp: datetime, latitude: float, longitude: float) -> float:
    """Apply NOAA's fractional-year solar approximation at a UTC timestamp."""
    hour = timestamp.hour + timestamp.minute / 60
    days = 366 if isleap(timestamp.year) else 365
    year_fraction = 2 * np.pi * (timestamp.timetuple().tm_yday - 1 + (hour - 12) / 24) / days
    angle = year_fraction * np.arange(1, 4)
    cos, sin = np.cos(angle), np.sin(angle)
    equation = 229.18 * (0.000075 + cos[:2] @ [0.001868, -0.014615] + sin[:2] @ [-0.032077, -0.040849])
    declination = 0.006918 + cos @ [-0.399912, -0.006758, -0.002697] + sin @ [0.070257, 0.000907, 0.00148]
    solar_angle = np.radians(15 * hour + equation / 4 + longitude - 180)
    lat = np.radians(latitude)
    return float(np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(solar_angle))


def crop_center() -> tuple[float, float]:
    x, y, width, height = CROP
    return hrrr_coordinates(x + (width - 1) / 2, y + (height - 1) / 2)


@lru_cache(maxsize=65536)
def solar_exposure(timestamp: datetime, location: tuple[float, float]) -> tuple[float, float, float]:
    now = zenith_cosine(timestamp, *location)
    later = zenith_cosine(timestamp + timedelta(hours=1), *location)
    return now, max(now, 0), later - now


class SolarHistoryDataset(Dataset):
    """Add three time-known scalars at each input timestamp of a research window."""

    def __init__(self, weather, history_offsets) -> None:
        self.weather = weather
        self.samples = weather.samples
        center = crop_center()
        features = []
        for sample in self.samples:
            origin = datetime.strptime(sample.cycle, "%Y%m%d%H") + timedelta(minutes=sample.origin)
            features.append([solar_exposure(origin + timedelta(minutes=minute), center) for minute in history_offsets])
        self.geometry = torch.tensor(features, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.weather)

    def __getitem__(self, index: int):
        history, target = self.weather[index]
        forcing = self.geometry[index, :, :, None, None].expand(-1, -1, *history.shape[-2:])
        return torch.cat((history, forcing), dim=1), target


class SolarForecaster(nn.Module):
    """Unpack solar geometry for a model called by the paired-field training loop."""

    def __init__(self, network) -> None:
        super().__init__()
        self.network = network

    def forward(self, inputs, **kwargs):
        fields = inputs[:, :, :len(CHANNELS)]
        forcing = inputs[:, :, len(CHANNELS):, 0, 0]
        return self.network(fields, solar_forcing=forcing, **kwargs)
