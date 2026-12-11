"""Embed finite-difference diagnostics from the native near-surface HRRR grid."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import CROP, ChannelStats


GRID_SPACING_METRES = 3_000.0
SECONDS_PER_HOUR = 3_600.0


def backtrace_grid(velocity: Tensor, hours: Tensor) -> Tensor:
    """Convert velocity in grid cells per hour to normalized upstream sampling coordinates."""
    height, width = velocity.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height, device=velocity.device, dtype=torch.float32),
                          torch.arange(width, device=velocity.device, dtype=torch.float32), indexing="ij")
    coordinates = torch.stack((x, y), dim=-1)
    vectors = velocity.permute(0, 1, 3, 4, 2)
    upstream = coordinates - vectors * hours.reshape(1, -1, 1, 1, 1)
    scales = upstream.new_tensor((2 / width, 2 / height))
    return ((upstream + 0.5) * scales - 1).flatten(0, 1)


class TransportDiagnostics(nn.Module):
    """Features derived from winds, field gradients, and resolved hourly tendencies."""

    channels = 13

    def __init__(self, stats: ChannelStats) -> None:
        super().__init__()
        self.register_buffer("wind_mean", torch.tensor(stats.mean[:2], dtype=torch.float32), persistent=False)
        self.register_buffer("wind_std", torch.tensor(stats.std[:2], dtype=torch.float32), persistent=False)
        # mm/hour in the same affine coordinates as the five output fields.
        self.register_buffer("rain_floor", torch.tensor(-stats.mean[4] / stats.std[4]), persistent=False)

    def wind(self, fields: Tensor) -> Tensor:
        return fields[..., :2, :, :].float() * self.wind_std[:, None, None] + self.wind_mean[:, None, None]

    def forward(self, history: Tensor, elapsed_hours: Tensor) -> Tensor:
        source = history.float()
        wind = self.wind(source) * (SECONDS_PER_HOUR / GRID_SPACING_METRES)
        u, v = wind.split(1, dim=2)
        tendency = source.diff(dim=1) / elapsed_hours[1:].reshape(1, -1, 1, 1, 1)
        tendency = torch.cat((torch.zeros_like(source[:, :1]), tendency), dim=1)
        gy, gx = torch.gradient(source, dim=(-2, -1))
        transport = -(u * gx + v * gy)
        transport = torch.cat((transport[:, :, :3], transport[:, :, 4:]), dim=2)
        wy, wx = torch.gradient(wind, dim=(-2, -1))
        convergence = -(wx[:, :, :1] + wy[:, :, 1:2])
        vorticity = wx[:, :, 1:2] - wy[:, :, :1]
        # The gradient of the pressure tendency removes stationary terrain structure.
        pressure_y, pressure_x = torch.gradient(tendency[:, :, 3:4], dim=(-2, -1))
        return torch.cat((tendency, transport, convergence, vorticity, pressure_x, pressure_y), dim=2)

    def advect(self, fields: Tensor, hours: Tensor, velocity_offset: Tensor | None = None) -> Tensor:
        """One backward parcel step, with a fixed terrain pressure and zero incoming rain."""
        batch = fields.shape[0]
        velocity = self.wind(fields).unsqueeze(1)
        if velocity_offset is not None:
            velocity = velocity + velocity_offset.float()
        grid = backtrace_grid(velocity * (SECONDS_PER_HOUR / GRID_SPACING_METRES), hours)
        repeated = fields[:, None].expand(-1, hours.numel(), -1, -1, -1).flatten(0, 1).float()
        fields_advected = F.grid_sample(repeated[:, :3], grid, padding_mode="border", align_corners=False)
        rain_field = repeated[:, 4:] - self.rain_floor
        rain = F.grid_sample(rain_field, grid, align_corners=False)
        return torch.cat((fields_advected, repeated[:, 3:4], rain + self.rain_floor), dim=1).unflatten(0, (batch, hours.numel()))

    def tracked(self, history: Tensor, gap: Tensor, hours: Tensor) -> Tensor:
        """Use prior-frame pattern translations as an alternative to the local wind vector."""
        last = history[:, -1]
        winds = history[:, -2:, :2].float().flatten(0, 1)
        anomalies = winds - F.avg_pool2d(winds, 9, stride=1, padding=4, count_include_pad=False)
        first_wind, last_wind = anomalies.unflatten(0, (last.shape[0], 2)).unbind(dim=1)
        wind_speed = pattern_displacement(first_wind, last_wind, 17)[:, :, None, None].float()
        recent_rain = (history[:, -2:, 4:].float() - self.rain_floor).clamp_min(0).log1p()
        rain_speed = pattern_displacement(recent_rain[:, 0], recent_rain[:, 1], 24)
        rain_speed = rain_speed[:, :, None, None].float()
        scale = GRID_SPACING_METRES / (SECONDS_PER_HOUR * gap)
        local = self.wind(last)[:, None]
        wind_offset = wind_speed[:, None] * scale - local
        rain_offset = rain_speed[:, None] * scale - local
        tracked_wind = self.advect(last, hours, velocity_offset=wind_offset)
        tracked_rain = self.advect(last, hours, velocity_offset=rain_offset)
        return torch.cat((tracked_wind[:, :, :4], tracked_rain[:, :, 4:]), dim=2)


def pattern_displacement(previous: Tensor, latest: Tensor, maximum: int) -> Tensor:
    """Estimate x/y translation in grid cells from two history fields."""
    height, width = previous.shape[-2:]
    device = previous.device
    window = (torch.hann_window(height, periodic=False, device=device)[:, None] *
              torch.hann_window(width, periodic=False, device=device)[None, :])
    size = (height * 2, width * 2)
    first = torch.fft.rfft2(previous.float() * window, s=size)
    second = torch.fft.rfft2(latest.float() * window, s=size)
    cross = second * first.conj()
    cross = cross / cross.abs().clamp_min(1e-3).pow(.35)
    correlation = torch.fft.fftshift(torch.fft.irfft2(cross.sum(dim=1), s=size), dim=(-2, -1))
    limit_y, limit_x = min(height - 1, maximum), min(width - 1, maximum)
    patch = correlation[:, height-limit_y:height+limit_y+1, width-limit_x:width+limit_x+1]
    flat_index = patch.flatten(1).argmax(dim=1)
    stride = 2 * limit_x + 1
    offsets = torch.stack((flat_index % stride - limit_x, flat_index // stride - limit_y), dim=1)
    norm = (previous.square().sum((1, 2, 3)) * latest.square().sum((1, 2, 3))).sqrt()
    return offsets * (norm[:, None] > 1e-3)


class TransportConditioning(nn.Module):
    """Project multivariate diagnostics onto the two candidate states and CfC time slope."""

    def __init__(self, embedding_channels: int, hidden_channels: int,
                 input_channels: int = TransportDiagnostics.channels) -> None:
        super().__init__()
        self.embedding = nn.Sequential(nn.Conv2d(input_channels, embedding_channels, 3, padding=1),
                                       nn.SiLU())
        self.readout = nn.Conv2d(embedding_channels, 3 * hidden_channels, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, diagnostics: Tensor, size: tuple[int, int]) -> Tensor:
        batch, steps = diagnostics.shape[:2]
        pools = F.adaptive_avg_pool2d(diagnostics.asinh().flatten(0, 1), size)
        return self.readout(self.embedding(pools)).unflatten(0, (batch, steps))


class SubhourlyConditioning(nn.Module):
    """Feed four observed substep diagnostics into each existing hourly state update."""

    def __init__(self, embedding_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.conditioning = TransportConditioning(embedding_channels, hidden_channels,
                                                  input_channels=4 * TransportDiagnostics.channels)

    def forward(self, diagnostics: Tensor, size: tuple[int, int]) -> Tensor:
        batch, frames, channels, height, width = diagnostics.shape
        quarters = diagnostics[:, 1:].reshape(batch, (frames - 1) // 4, 4, channels, height, width)
        # Hourly tendencies are already present in the parent CfC. Keep their within-hour deviations here.
        rates = quarters[:, :, :, :5]
        intra_hour = torch.cat((rates - rates.mean(dim=2, keepdim=True), quarters[:, :, :, 5:]), dim=3)
        return self.conditioning(intra_hour.flatten(2, 3), size)


def surface_momentum_forces(u: Tensor, v: Tensor, temperature: Tensor, pressure: Tensor,
                            reference_pa: Tensor) -> tuple[Tensor, Tensor]:
    """Pressure-gradient and Coriolis contributions in metres per second per hour."""
    pressure_y, pressure_x = torch.gradient(pressure - reference_pa, spacing=(GRID_SPACING_METRES,) * 2,
                                            dim=(-2, -1))
    inverse_density = 287.05 * temperature / pressure.clamp_min(40_000)
    coriolis = 9.25e-5
    force_x = (-inverse_density * pressure_x + coriolis * v) * SECONDS_PER_HOUR
    force_y = (-inverse_density * pressure_y - coriolis * u) * SECONDS_PER_HOUR
    return force_x, force_y


class TerrainPressureConditioning(nn.Module):
    """Use pressure departures from a training reference and pressure-derived terrain slopes."""

    def __init__(self, stats: ChannelStats, embedding_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(stats.mean[:4]), persistent=False)
        self.register_buffer("std", torch.tensor(stats.std[:4]), persistent=False)
        self.register_buffer("reference_pa", torch.full((CROP[3], CROP[2]), 100_000.))
        self.conditioning = TransportConditioning(embedding_channels, hidden_channels, input_channels=3)

    def diagnostics(self, history: Tensor) -> Tensor:
        if history.shape[-2:] != self.reference_pa.shape:
            raise ValueError("Terrain-pressure conditioning requires the fixed reference crop")
        shape = (1, 1, 4, 1, 1)
        u, v, temperature, pressure = (history[:, :, :4].float() * self.std.reshape(shape) +
                                       self.mean.reshape(shape)).unbind(dim=2)
        force_x, force_y = surface_momentum_forces(u, v, temperature, pressure, self.reference_pa)
        terrain = -8400 * (self.reference_pa / 100_000).log()
        slope_y, slope_x = torch.gradient(terrain, spacing=(GRID_SPACING_METRES,) * 2, dim=(-2, -1))
        upslope = 10 * (u * slope_x + v * slope_y)
        return torch.stack((force_x, force_y, upslope), dim=2)

    def forward(self, history: Tensor, size: tuple[int, int]) -> Tensor:
        return self.conditioning(self.diagnostics(history), size)
