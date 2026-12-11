"""Evaluate forecasts in standardized and native meteorological units."""

import numpy as np
import torch
from torch import Tensor

from .data import CHANNELS, UNITS, ChannelStats
from .windows import FORECAST_LEADS as LEADS


RAIN_MM_PER_HOUR = 0.1


def normalized_rain_threshold(stats: ChannelStats) -> float:
    return (RAIN_MM_PER_HOUR / 3600 - stats.mean[-1]) / stats.std[-1]


class ForecastMetrics:
    def __init__(self, stats: ChannelStats) -> None:
        self.std = np.asarray(stats.std, dtype=np.float64)
        self.rain_floor = -stats.mean[-1] / stats.std[-1]
        self.rain_threshold = normalized_rain_threshold(stats)
        self.sse = np.zeros((len(LEADS), len(CHANNELS)), dtype=np.float64)
        self.sae = np.zeros_like(self.sse)
        self.rain_events = np.zeros((3, len(LEADS)), dtype=np.int64)
        self.count = 0

    def update(self, prediction: Tensor, target: Tensor) -> None:
        if target.ndim != 5 or target.shape[1:3] != (len(LEADS), len(CHANNELS)):
            raise ValueError("Expected target axes (batch, lead, weather channel, y, x)")
        if prediction.shape != target.shape:
            raise ValueError("Prediction shape does not match target")
        prediction = prediction.float()
        target = target.float()
        predicted_rain = prediction[:, :, -1].clamp_min(self.rain_floor)
        error = prediction - target
        error[:, :, -1] = predicted_rain - target[:, :, -1]
        dims = (0, 3, 4)
        reduced = torch.stack((error.square().sum(dim=dims), error.abs().sum(dim=dims)))
        sse, sae = reduced.double().cpu().numpy()
        self.sse += sse
        self.sae += sae
        event = target[:, :, -1] >= self.rain_threshold
        forecast_event = predicted_rain >= self.rain_threshold
        rain = torch.stack((event & forecast_event, event & ~forecast_event, ~event & forecast_event))
        self.rain_events += rain.sum(dim=(1, 3, 4)).cpu().numpy()
        self.count += target.shape[0] * target.shape[-2] * target.shape[-1]

    def result(self) -> dict:
        if self.count == 0:
            raise ValueError("No predictions evaluated")
        mse = self.sse / self.count
        mae = self.sae / self.count
        if not np.isfinite(mse).all() or not np.isfinite(mae).all():
            raise ValueError("Non-finite forecast metrics")
        csi = []
        for matches, misses, alarms in self.rain_events.T:
            denominator = matches + misses + alarms
            csi.append(float(matches / denominator) if denominator else None)
        return {
            "standardized_rmse": float(np.sqrt(mse.mean())),
            "standardized_rmse_by_lead": np.sqrt(mse.mean(axis=1)).tolist(),
            "lead_minutes": list(LEADS),
            "channels": {
                channel: {
                    "unit": unit,
                    "rmse": float(np.sqrt(mse[:, index].mean()) * self.std[index]),
                    "mae": float(mae[:, index].mean() * self.std[index]),
                    "rmse_by_lead": (np.sqrt(mse[:, index]) * self.std[index]).tolist(),
                    "mae_by_lead": (mae[:, index] * self.std[index]).tolist(),
                }
                for index, (channel, unit) in enumerate(zip(CHANNELS, UNITS))
            },
            "rain_csi": {
                "threshold_mm_per_hour": RAIN_MM_PER_HOUR,
                "by_lead": csi,
                "hits": self.rain_events[0].tolist(),
                "misses": self.rain_events[1].tolist(),
                "false_alarms": self.rain_events[2].tolist(),
            },
        }
