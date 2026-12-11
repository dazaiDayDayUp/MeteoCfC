"""The retained spatial CfC with boundary-layer and precipitation-column conditioning."""

import torch
from torch import Tensor, nn

from .cfc import SpatialCfCCell
from .config import FORECAST_MINUTES, HISTORY_MINUTES, ModelConfig
from .context_fields import PHYSICAL_FIELDS
from .data import CHANNELS, CROP, ChannelStats
from .dynamics import DenseDynamicsCorrection
from .physical_context import BoundaryStormConditioning
from .physics import SubhourlyConditioning, TerrainPressureConditioning, TransportConditioning, TransportDiagnostics
from .refinement import FieldRefiner, RegionalDynamics


class MeteoCfC(nn.Module):
    """Predict four lead times from 25 quarter-hour frames on the native crop."""

    def __init__(self, config: ModelConfig, normalization: ChannelStats) -> None:
        super().__init__()
        self.config = config
        channels = len(CHANNELS)
        features, hidden = config.feature_channels, config.hidden_channels
        self.encoder = nn.Sequential(nn.Conv2d(channels, features, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(features, features, 3, stride=2, padding=1), nn.SiLU())
        self.temporal = SpatialCfCCell(features, hidden, backbone_channels=config.backbone_channels,
                                      backbone_layers=config.backbone_layers,
                                      spatial_kernel_size=config.spatial_kernel_size)
        conv = nn.Conv2d(hidden, features, 3, padding=1)
        projection = nn.Conv2d(features, 4 * channels, 1)
        with torch.no_grad():
            projection.weight.copy_(projection.weight[::4].repeat_interleave(4, dim=0))
            projection.bias.copy_(projection.bias[::4].repeat_interleave(4))
        self.decoder = nn.Sequential(conv, nn.SiLU(), projection, nn.PixelShuffle(2))

        solar_projection = nn.Linear(24, 3 * hidden, bias=False)
        nn.init.zeros_(solar_projection.weight)
        self.solar_conditioning = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), solar_projection)
        self.overlap_conditioning = TransportConditioning(config.overlap_embedding_channels, hidden, input_channels=10)
        self.regional_context = RegionalDynamics(config.regional_context_channels)
        self.transport = TransportDiagnostics(normalization)
        self.terrain_pressure = TerrainPressureConditioning(normalization, config.terrain_pressure_channels, hidden)
        self.subhourly_conditioning = SubhourlyConditioning(config.subhourly_conditioning_channels, hidden)
        self.boundary_storm = BoundaryStormConditioning(config.physical_context_width, hidden, normalization)
        self.dense_dynamics = DenseDynamicsCorrection(hidden, config.dense_dynamics_channels,
                                                       rain_tile_size=config.dense_rain_tile_cells)
        self.physics = TransportConditioning(config.physics_embedding_channels, hidden)
        self.refiner = FieldRefiner(config.refinement_channels)

    def forward(self, history: Tensor, *, solar_forcing: Tensor, overlap_history: Tensor,
                overlap_present: Tensor, physical_context: Tensor) -> Tensor:
        if history.ndim != 5 or history.shape[1:] != (len(HISTORY_MINUTES), len(CHANNELS), CROP[3], CROP[2]):
            raise ValueError("Provide 25 historical frames with five fields on the fixed 64 × 64 crop")
        batch = history.shape[0]
        if solar_forcing.shape != (batch, len(HISTORY_MINUTES), 3):
            raise ValueError("Provide three solar features at every historical timestamp")
        if overlap_history.shape != (batch, 2, len(CHANNELS), CROP[3], CROP[2]) or overlap_present.shape != (batch,):
            raise ValueError("Provide two co-timed overlap frames and their availability for each case")
        if physical_context.shape != (batch, len(PHYSICAL_FIELDS), CROP[3], CROP[2]):
            raise ValueError("The physical context must use the recorded field ordering on the fixed crop")

        hourly = history[:, ::4]
        encoded = self.encoder(hourly.flatten(0, 1)).unflatten(0, hourly.shape[:2])
        size = encoded.shape[-2:]
        state = encoded.new_zeros((batch, self.config.hidden_channels, *size))
        hours = hourly.new_tensor((0., 1., 1., 1., 1., 1., 1.), dtype=torch.float32)
        diagnostics = self.transport(hourly, hours)
        solar = self.solar_conditioning(solar_forcing[:, ::4]).unsqueeze(-1).unsqueeze(-1)
        dynamics = list((self.physics(diagnostics, size) + solar + self.terrain_pressure(hourly, size)).unbind(1))

        quarter_hours = history.new_full((len(HISTORY_MINUTES),), .25, dtype=torch.float32)
        quarter_hours[0] = 0
        fine_diagnostics = self.transport(history, quarter_hours)
        subhourly = self.subhourly_conditioning(fine_diagnostics, size)
        for index, field in enumerate(subhourly.unbind(1), start=1):
            dynamics[index] = dynamics[index] + field

        column = self.boundary_storm(history[:, -5:], physical_context, size)
        for index, field in zip((-2, -1), column.unbind(1), strict=True):
            dynamics[index] = dynamics[index] + field

        spread = overlap_history - hourly[:, -2:]
        tendency = torch.cat((torch.zeros_like(spread[:, :1]), spread.diff(dim=1)), dim=1)
        overlap = self.overlap_conditioning(torch.cat((spread, tendency), dim=2), size)
        mask = overlap_present.to(overlap.dtype).reshape(-1, 1, 1, 1)
        for index, field in zip((-2, -1), overlap.unbind(1), strict=True):
            dynamics[index] = dynamics[index] + mask * field

        for features, gap, condition in zip(encoded.unbind(1), hours.to(encoded.dtype).split(1), dynamics, strict=True):
            state = self.temporal(features, state, gap, dynamics=condition).squeeze(1)

        leads = hourly.new_tensor(FORECAST_MINUTES, dtype=torch.float32) / 60
        states = self.temporal(encoded[:, -1], state, leads.to(encoded.dtype), dynamics=dynamics[-1])
        residual = self.decoder(states.flatten(0, 1)).unflatten(0, (batch, len(FORECAST_MINUTES)))
        prediction = hourly[:, -1:] + residual
        prediction = prediction + self.regional_context(hourly, diagnostics, hours, leads)
        transported = self.transport.advect(hourly[:, -1], leads)
        tracked = self.transport.tracked(hourly, hours[-1], leads)
        forecast = prediction + self.refiner(hourly, prediction, leads, transported, diagnostics[:, -1], tracked)
        return self.dense_dynamics(history, fine_diagnostics, states, forecast, leads, self.transport)
