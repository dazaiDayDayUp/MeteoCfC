"""The retained training loss and checkpoint selection criteria."""

import json
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .data import CHANNELS, ChannelStats
from .verification import fractions


class BalancedFieldLoss(nn.Module):
    """Combine native residual scales with an intensity and neighborhood objective."""

    def __init__(self, stats: ChannelStats, channel_weights, tail_weight: float, spatial_weight: float,
                 light_weight: float, absolute_weights, rain_pool_weight: float) -> None:
        super().__init__()
        weights = tuple(channel_weights)
        absolute = tuple(absolute_weights)
        if any(len(values) != len(CHANNELS) or any(not isfinite(value) or value < 0 for value in values)
               for values in (weights, absolute)):
            raise ValueError("Provide a finite nonnegative loss weight for each weather field")
        if any(not isfinite(value) or value < 0 for value in (tail_weight, spatial_weight, light_weight, rain_pool_weight)):
            raise ValueError("The rain loss weights must be finite and nonnegative")
        self.register_buffer("weights", torch.tensor(weights).reshape(1, 1, 5, 1, 1))
        self.register_buffer("rain_mean", torch.tensor(stats.mean[-1] * 3600))
        self.register_buffer("rain_scale", torch.tensor(stats.std[-1] * 3600))
        self.register_buffer("thresholds", torch.tensor((5., 10., 20.)).reshape(1, 3, 1, 1, 1))
        self.register_buffer("absolute_weights", torch.tensor(absolute).reshape(1, 1, 5, 1, 1))
        self.tail_weight = tail_weight
        self.spatial_weight = spatial_weight
        self.light_weight = light_weight
        self.rain_pool_weight = rain_pool_weight

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        error = prediction.float() - target.float()
        base = (self.weights * error.square()).mean()
        unphysical_rain = (prediction[:, :, -1:].float() + self.rain_mean / self.rain_scale).clamp_max(0)
        rain_error = error[:, :, -1:] - 0.95 * unphysical_rain
        mae_error = torch.cat((error[:, :, :-1], rain_error), dim=2)
        base = base + (self.absolute_weights * mae_error.abs()).mean()
        detected = (prediction[:, :, -1:].float() * self.rain_scale + self.rain_mean).transpose(1, 2)
        observed = (target[:, :, -1:].float() * self.rain_scale + self.rain_mean).transpose(1, 2)
        if self.light_weight:
            wet = (observed >= 0.1).float()
            wet_logits = (detected - 0.1) / (0.05 * self.rain_scale)
            occurrence = torch.nn.functional.binary_cross_entropy_with_logits(wet_logits, wet)
            base = base + self.light_weight * occurrence
        if self.rain_pool_weight:
            # Compare precipitation amounts over coarser areas as well as individual cells.
            rain_error = (detected.clamp_min(0) - observed) / self.rain_scale
            pooled = torch.nn.functional.avg_pool2d(rain_error.flatten(0, 2).unsqueeze(1), 8, stride=8)
            base = base + self.rain_pool_weight * pooled.abs().mean()
        # Positive targets at higher intensities receive larger regression gradients.
        intensity = (observed / 10).clamp(0, 4).sqrt()
        rain_error = error[:, :, -1:].transpose(1, 2)
        tail = (intensity * rain_error.square()).mean()
        if not self.spatial_weight:
            return base + self.tail_weight * tail
        sharpness = self.thresholds * 0.2
        floor = (-self.thresholds / sharpness).sigmoid()
        probability = (((detected - self.thresholds) / sharpness).sigmoid() - floor).clamp_min(0) / (1 - floor)
        actual = (observed >= self.thresholds).float()
        obs_frac, fcst_frac = fractions(actual), fractions(probability)
        dims = (0, 2, 3, 4)
        numerator = (obs_frac - fcst_frac).square().sum(dims)
        denominator = (obs_frac.square() + fcst_frac.square()).sum(dims)
        valid = actual.sum(dims) > 0
        neighborhood = ((numerator / denominator.clamp_min(1e-6)) * valid).sum() / valid.sum().clamp_min(1)
        return base + self.tail_weight * tail + self.spatial_weight * neighborhood


def gains(result, references):
    reference = references["old_cfc"]
    channel_ratio = [result["channels"][channel]["rmse"] / min(
        reference["channels"][channel]["rmse"], references["ridge"]["channels"][channel]["rmse"])
        for channel in CHANNELS]
    score_ratio = result["standardized_rmse"] / reference["standardized_rmse"]
    heavy = [result["rain_thresholds"][threshold][-1] for threshold in ("10.0", "20.0")]
    baseline_heavy = [max(references[name]["rain_thresholds"][threshold][-1]["csi"] or 0
                          for name in references) for threshold in ("10.0", "20.0")]
    csi = [row["csi"] or 0 for row in heavy]
    score = float(0.5 * np.mean(channel_ratio) + 0.3 * score_ratio + 0.2 * max(channel_ratio)
                  - 0.6 * np.mean(csi))
    return {"channel_ratios": channel_ratio, "rmse_ratio": score_ratio, "heavy_csi": csi,
            "reference_heavy_csi": baseline_heavy, "selection_score": score}


def validation_gate(candidate, references, limits):
    comparison = gains(candidate, references)
    heavy_rows = [candidate["rain_thresholds"][threshold][-1] for threshold in ("10.0", "20.0")]
    former_light = references["old_cfc"]["rain_thresholds"]["0.1"]
    candidate_light = candidate["rain_thresholds"]["0.1"]
    light_min = min((current["csi"] or 0) / previous["csi"]
                    for current, previous in zip(candidate_light, former_light, strict=True))
    criteria = {
        "all_channels": max(comparison["channel_ratios"]) <= limits["max_channel_rmse_ratio"],
        "overall_rmse": comparison["rmse_ratio"] <= limits["max_standardized_rmse_ratio"],
        "light_rain": light_min >= limits["min_light_rain_csi_ratio"],
        "heavy_csi": all((row["csi"] or 0) >= value for row, value in
                         zip(heavy_rows, limits["min_heavy_csi_60min"], strict=True)),
        "heavy_fss": all((row["fss"] or 0) >= value for row, value in
                         zip(heavy_rows, limits["min_heavy_fss_60min"], strict=True)),
    }
    requested_wape = limits.get("max_wape_percent", {})
    target_wape = {}
    if requested_wape:
        target_wape = {name: candidate["channels"][name].get("wape_percent") for name in requested_wape}
        criteria["relative_absolute_error"] = all(target_wape[name] is not None and target_wape[name] <= limit
                                                 for name, limit in requested_wape.items())
        reference_wape = [references["old_cfc"]["channels"][name].get("wape_percent") for name in requested_wape]
        if all(value for value in reference_wape) and all(value is not None for value in target_wape.values()):
            ratios = [value / base for value, base in zip(target_wape.values(), reference_wape, strict=True)]
            comparison["selection_score"] = float(.6 * np.mean(ratios) + .25 * max(ratios)
                                                    + .15 * comparison["selection_score"])
    return {"passed": all(criteria.values()), "criteria": criteria, "light_rain_minimum_ratio": light_min,
            "heavy_fss": [row["fss"] for row in heavy_rows], "wape_percent": target_wape, **comparison}


def read_validation_references(path: Path, baseline: Path, archive_fingerprint: str) -> dict:
    references = json.loads(path.read_text())
    if references["archive_sha256"] != archive_fingerprint:
        raise ValueError("Validation references do not match the archive")
    original_wape = baseline / "truth_relative_error.json"
    if original_wape.is_file():
        normalized = json.loads(original_wape.read_text())
        if normalized["archive_sha256"] != archive_fingerprint:
            raise ValueError("Truth denominators do not match the archive")
        original = normalized["validation"]["wape_percent"]["old_cfc_final"]
        for channel, wape in zip(CHANNELS, original, strict=True):
            references["metrics"]["old_cfc"]["channels"][channel].setdefault("wape_percent", wape)
    return references["metrics"]
