"""Translate observed HRRR column and boundary-layer state into CfC modulation."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cfc import SpatialCfCCell
from .context_fields import BOUNDARY, CLOUD_LAYER, LAST_HOUR, PHYSICAL_FIELDS, QUARTER


def split_fields(context: Tensor):
    counts = (len(LAST_HOUR) * len(QUARTER), 2 * len(BOUNDARY), 2 * len(CLOUD_LAYER))
    quarter, boundary, cloud = context.float().split(counts, dim=1)
    return (quarter.unflatten(1, (len(LAST_HOUR), len(QUARTER))), boundary.unflatten(1, (2, len(BOUNDARY))),
            cloud.unflatten(1, (2, len(CLOUD_LAYER))))


def virtual_potential_temperature(pressure, temperature, moisture):
    return temperature * (100000 / pressure.clamp_min(50000)).pow(.286) * (1 + .61 * moisture.clamp(0, .05))


def boundary_features(boundary, near_wind, upper_wind):
    depth, sensible, shear_stress_velocity, skin = boundary[:, :, :4].unbind(2)
    lower, higher = boundary[:, :, 4:].unflatten(2, (2, 4)).unbind(2)
    lower_pressure, lower_temperature, lower_moisture, lower_turbulence = lower.unbind(2)
    upper_pressure, upper_temperature, upper_moisture, upper_turbulence = higher.unbind(2)
    stability = (virtual_potential_temperature(upper_pressure, upper_temperature, upper_moisture)
                 - virtual_potential_temperature(lower_pressure, lower_temperature, lower_moisture))
    diagnostics = torch.stack(((depth.clamp_min(0) / 100).log1p(), sensible / 100, shear_stress_velocity,
                               (skin - lower_temperature) / 5, stability / 3,
                               lower_turbulence.clamp_min(0).sqrt(), upper_turbulence.clamp_min(0).sqrt()), dim=2)
    return torch.cat((diagnostics, (upper_wind - near_wind) / 10), dim=2)


def cloud_features(cloud):
    lower, upper = cloud.unflatten(2, (2, len(CLOUD_LAYER) // 2)).unbind(2)

    def layer_features(layer):
        wind_u, wind_v, q, omega, liquid, ice, rain = layer.unbind(2)
        lifted_moisture = q.clamp(0, .04) * (-omega).clamp_min(0)
        condensate = torch.stack((liquid, ice, rain), dim=2).clamp_min(0) * 1.e4
        transport = torch.stack((wind_u / 10, wind_v / 10, 100 * q, -omega, 100 * lifted_moisture), dim=2)
        return torch.cat((transport, condensate.log1p()), dim=2)

    return torch.cat((layer_features(lower), layer_features(upper)), dim=2)


class QuarterHourContext(nn.Module):
    """Use quarter-hour states between two observed hourly column snapshots."""

    def __init__(self, quarter_channels, hourly_channels, width):
        super().__init__()
        self.quarter = nn.Conv2d(quarter_channels, width, 3, padding=1)
        self.column = nn.Conv2d(hourly_channels, width, 3, padding=1, bias=False)
        self.cell = SpatialCfCCell(width, width, spatial_kernel_size=3)

    def forward(self, quarter, hour, encoded_size):
        steps = self.quarter_features(quarter, encoded_size)
        first, last = self.column_features(hour, encoded_size).unbind(1)
        initial, state = self.assimilate(steps[:-1], first)
        final = self.cell(F.silu(steps[-1] + last), state, state.new_tensor([.25]))[:, 0]
        return torch.stack((initial, final), dim=1)

    def quarter_features(self, quarter, encoded_size):
        step_features = F.adaptive_avg_pool2d(quarter.flatten(0, 1).asinh(), encoded_size)
        return self.quarter(step_features).unflatten(0, quarter.shape[:2]).unbind(1)

    def column_features(self, hour, encoded_size):
        measured_column = F.adaptive_avg_pool2d(hour.flatten(0, 1).asinh(), encoded_size)
        return self.column(measured_column).unflatten(0, hour.shape[:2])

    def assimilate(self, steps, first):
        state = torch.zeros_like(steps[0])
        zero, quarter_hour = state.new_tensor([0.]), state.new_tensor([.25])
        initial = self.cell(F.silu(steps[0] + first), state, zero)[:, 0]
        state = initial
        for value in steps[1:]:
            state = self.cell(F.silu(value), state, quarter_hour)[:, 0]
        return initial, state


class BoundaryStormConditioning(nn.Module):
    """Separate turbulence and condensation memories modulate the shared CfC gates."""

    def __init__(self, width, hidden_channels, stats):
        super().__init__()
        self.register_buffer("wind_mean", torch.tensor(stats.mean[:2]), persistent=False)
        self.register_buffer("wind_std", torch.tensor(stats.std[:2]), persistent=False)
        self.wind = QuarterHourContext(7, 9, width)
        self.storm = QuarterHourContext(8, 16, width)
        self.readout = nn.Conv2d(2 * width, 3 * hidden_channels, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def diagnostics(self, recent, context):
        batch, steps, _, height, width = recent.shape
        if steps != len(LAST_HOUR) or context.shape != (batch, len(PHYSICAL_FIELDS), height, width):
            raise ValueError("Expected five recent surface and production-aligned auxiliary snapshots")
        dense, boundary, cloud = split_fields(context)
        near_wind = (recent[:, :, :2].float() * self.wind_std[None, None, :, None, None]
                     + self.wind_mean[None, None, :, None, None])
        wind_quarter = (dense[:, :, :2] - near_wind) / 5
        moisture, echo, liquid = dense[:, :, 2:].unbind(2)
        rain_quarter = torch.stack((100 * moisture, echo.clamp_min(0) / 40, liquid.clamp_min(0).log1p()), dim=2)
        wind_hourly = boundary_features(boundary, near_wind[:, (0, -1)], dense[:, (0, -1), :2])
        rain_hourly = cloud_features(cloud)
        return ((torch.cat((recent, wind_quarter), dim=2), wind_hourly),
                (torch.cat((recent, rain_quarter), dim=2), rain_hourly))

    def forward(self, recent, context, encoded_size):
        wind_inputs, rain_inputs = self.diagnostics(recent, context)
        wind = self.wind(*wind_inputs, encoded_size)
        rain = self.storm(*rain_inputs, encoded_size)
        return self.readout(torch.cat((wind, rain), dim=2).flatten(0, 1)).unflatten(0, (recent.shape[0], 2))
