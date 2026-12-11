"""Spatial and event verification for the six-hour research experiments."""

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .data import CHANNELS, ChannelStats
from .metrics import ForecastMetrics, LEADS


RAIN_THRESHOLDS = (0.1, 1.0, 5.0, 10.0, 20.0, 50.0)
FSS_WINDOW = 5


def fractions(field: Tensor) -> Tensor:
    """Five-by-five neighborhood fractions, excluding cells outside the crop."""
    shape = field.shape
    return F.avg_pool2d(field.flatten(0, -3).unsqueeze(1), FSS_WINDOW, stride=1,
                        padding=FSS_WINDOW // 2, count_include_pad=False).reshape(shape)


def ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


class ResearchMetrics(ForecastMetrics):
    def __init__(self, stats: ChannelStats) -> None:
        super().__init__(stats)
        self.thresholds = (np.asarray(RAIN_THRESHOLDS) / 3600 - stats.mean[-1]) / stats.std[-1]
        shape = (len(RAIN_THRESHOLDS), len(LEADS))
        self.events = np.zeros((3, *shape), dtype=np.int64)
        self.fractions = np.zeros((2, *shape), dtype=np.float64)
        self.bias = np.zeros((len(LEADS), len(CHANNELS)), dtype=np.float64)
        self.truth_total = np.zeros_like(self.bias)
        self.rain_mass_error = np.zeros(len(LEADS), dtype=np.float64)
        self.truth_offset = np.asarray(stats.mean) / self.std

    def update(self, prediction: Tensor, target: Tensor) -> None:
        super().update(prediction, target)
        prediction, target = prediction.float(), target.float()
        predicted_rain = prediction[:, :, -1:].clamp_min(self.rain_floor)
        prediction = torch.cat((prediction[:, :, :-1], predicted_rain), dim=2)
        bias = (prediction - target).sum(dim=(0, 3, 4))
        offset = target.new_tensor(self.truth_offset).reshape(1, 1, -1, 1, 1)
        abs_truth = (target + offset).abs().sum(dim=(0, 3, 4))
        added_bias, truth_total = torch.stack((bias, abs_truth)).double().cpu().numpy()
        self.bias += added_bias
        self.truth_total += truth_total
        rain_mass = (predicted_rain - target[:, :, -1:]).sum(dim=(2, 3, 4))
        self.rain_mass_error += rain_mass.abs().sum(dim=0).double().cpu().numpy()
        threshold = prediction.new_tensor(self.thresholds).reshape(1, -1, 1, 1, 1)
        predicted = predicted_rain.transpose(1, 2) >= threshold
        actual = target[:, :, -1:].transpose(1, 2) >= threshold
        hits = (predicted & actual).sum(dim=(0, 3, 4))
        observations = actual.sum(dim=(0, 3, 4))
        forecasts = predicted.sum(dim=(0, 3, 4))
        self.events += torch.stack((hits, observations, forecasts)).cpu().numpy()
        observed_fraction = fractions(actual.float())
        forecast_fraction = fractions(predicted.float())
        difference = (observed_fraction - forecast_fraction).square().sum(dim=(0, 3, 4))
        squared = (observed_fraction.square() + forecast_fraction.square()).sum(dim=(0, 3, 4))
        self.fractions += torch.stack((difference, squared)).double().cpu().numpy()

    def result(self) -> dict:
        result = super().result()
        for index, channel in enumerate(CHANNELS):
            bias = self.bias[:, index] * self.std[index] / self.count
            result["channels"][channel]["bias_by_lead"] = bias.tolist()
            result["channels"][channel]["mean_absolute_truth"] = float(self.truth_total[:, index].sum() *
                                                                        self.std[index] / (self.count * len(LEADS)))
            result["channels"][channel]["wape_percent"] = ratio(100 * self.sae[:, index].sum(),
                                                                  self.truth_total[:, index].sum())
            result["channels"][channel]["wape_percent_by_lead"] = [ratio(100 * error, truth) for error, truth in
                                                                     zip(self.sae[:, index], self.truth_total[:, index])]
        by_threshold = {}
        for index, threshold in enumerate(RAIN_THRESHOLDS):
            hits, observations, forecasts = self.events[:, index]
            difference, squared = self.fractions[:, index]
            by_threshold[str(threshold)] = [
                {"hits": int(h), "observed": int(o), "forecast": int(f), "csi": ratio(h, o + f - h),
                 "recall": ratio(h, o), "false_alarm_ratio": ratio(f - h, f),
                 "frequency_bias": ratio(f, o), "fss": ratio(s - d, s)}
                for h, o, f, d, s in zip(hits, observations, forecasts, difference, squared, strict=True)
            ]
        result["rain_thresholds"] = by_threshold
        result["fss_window_grids"] = FSS_WINDOW
        rain_truth = self.truth_total[:, -1]
        result["rain_domain_mass_wape_percent"] = ratio(100 * self.rain_mass_error.sum(), rain_truth.sum())
        result["rain_domain_mass_wape_percent_by_lead"] = [ratio(100 * error, truth) for error, truth in
                                                          zip(self.rain_mass_error, rain_truth, strict=True)]
        return result
