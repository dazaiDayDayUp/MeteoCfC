"""History fields shared in valid time by two HRRR initializations."""

from datetime import datetime, timedelta

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .data import CHANNELS, load_bundle


class OverlappingHistoryDataset(Dataset):
    """Attach a later run's fields at the primary run's two latest hourly history times."""

    def __init__(self, weather, same_split, stats) -> None:
        self.weather = weather
        self.samples = weather.samples
        self.mean = np.asarray(stats.mean, dtype=np.float32)[None, :, None, None]
        self.std = np.asarray(stats.std, dtype=np.float32)[None, :, None, None]
        by_cycle = {sample.cycle: sample for sample in same_split if sample.origin == 360}
        self.overlap = []
        for sample in self.samples:
            issue = datetime.strptime(sample.cycle, "%Y%m%d%H")
            later = by_cycle.get((issue + timedelta(hours=3)).strftime("%Y%m%d%H"))
            minutes = (sample.origin - 240, sample.origin - 180)
            if later is None or not all(minute in later.minutes for minute in minutes):
                self.overlap.append(None)
            else:
                self.overlap.append((later, tuple(later.minutes.index(minute) for minute in minutes)))

    def __len__(self) -> int:
        return len(self.weather)

    def __getitem__(self, index: int):
        history, target = self.weather[index]
        n_fields = len(CHANNELS) * 2
        extension = history.new_zeros((history.shape[0], n_fields + 1, *history.shape[-2:]))
        source = self.overlap[index]
        if source is not None:
            sample, positions = source
            past = load_bundle(sample, verify=False)[list(positions)]
            normalized = (past - self.mean) / self.std
            extension[-1, :n_fields] = torch.from_numpy(normalized).flatten(0, 1)
            extension[-1, n_fields] = 1.
        return torch.cat((history, extension), dim=1), target


class OverlappingHistoryForecaster(nn.Module):
    """Unpack historical run differences without requiring a comparator at year boundaries."""

    def __init__(self, network) -> None:
        super().__init__()
        self.network = network

    def forward(self, inputs, **kwargs):
        n_fields = len(CHANNELS) * 2
        fields = inputs[:, :, :-(n_fields + 1)]
        paired = inputs[:, -1, -(n_fields + 1):-1].unflatten(1, (2, len(CHANNELS)))
        present = inputs[:, -1, -1, 0, 0]
        return self.network(fields, overlap_history=paired, overlap_present=present, **kwargs)
