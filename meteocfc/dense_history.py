"""Verified quarter-hour histories paired to the fixed HRRR archive."""

import numpy as np
import torch

from .acquisition.dense_validation import MINUTES, SHAPE
from .data import HRRRDataset, load_bundle
from .windows import window_minutes


class DenseValidationDataset(HRRRDataset):
    """Insert only newly verified historical time slots and use original future fields."""

    def __init__(self, samples, stats, site):
        super().__init__(samples, stats)
        self.site = site

    def __getitem__(self, index):
        sample = self.samples[index]
        history, leads = window_minutes(sample.origin)
        bundle = load_bundle(sample, verify=False)
        raw = np.load(self.site / "val" / f"{sample.cycle}.npy", mmap_mode="r", allow_pickle=False)
        if sample.origin != 360 or raw.shape != SHAPE or raw.dtype != np.dtype("<f4"):
            raise ValueError(f"Invalid dense validation history for {sample.cycle}")
        positions = {minute: i for i, minute in enumerate(sample.minutes)}
        results = np.empty((25, *bundle.shape[1:]), dtype=np.float32)
        results[np.asarray(history) // 15] = bundle[[positions[minute] for minute in history]]
        results[np.asarray(MINUTES) // 15] = raw.reshape(len(MINUTES), *bundle.shape[1:])
        target = bundle[[positions[minute] for minute in leads]]
        return torch.from_numpy(self._normalize(results)), torch.from_numpy(self._normalize(target))
