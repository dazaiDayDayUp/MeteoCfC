"""Multiscale corrections to the direct CfC lead forecasts."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cfc import SpatialCfCCell
from .physics import TransportConditioning, TransportDiagnostics


class FieldRefiner(nn.Module):
    """Refine each CfC forecast using fine-grid history and two transport priors."""

    def __init__(self, width: int) -> None:
        super().__init__()
        inputs = 21 + TransportDiagnostics.channels
        self.local = nn.Sequential(nn.Conv2d(4 * inputs, width, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.down = nn.Sequential(nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.SiLU(),
                                  nn.Conv2d(2 * width, 2 * width, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(2 * width, 3 * width, 3, stride=2, padding=1), nn.SiLU(),
                                      nn.Conv2d(3 * width, 3 * width, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(3 * width, 2 * width, 3, padding=1), nn.SiLU())
        self.fuse = nn.Sequential(nn.Conv2d(3 * width, width, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.output = nn.Conv2d(width, 20, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.tracked_projection = nn.Conv2d(20, width, 3, padding=1, bias=False)
        nn.init.zeros_(self.tracked_projection.weight)

    def forward(self, history: Tensor, baseline: Tensor, hours: Tensor, transported: Tensor,
                diagnostics: Tensor, tracked: Tensor) -> Tensor:
        batch, steps, _, height, width = baseline.shape
        latest = history[:, -1]
        change = latest - history[:, -2]
        local = torch.cat((latest, change), dim=1)[:, None].expand(-1, steps, -1, -1, -1)
        times = hours.reshape(1, steps, 1, 1, 1).expand(batch, -1, -1, height, width)
        recent_diagnostics = diagnostics[:, None].expand(-1, steps, -1, -1, -1).asinh()
        inputs = torch.cat((local, baseline - latest[:, None], times,
                            transported - latest[:, None], recent_diagnostics), dim=2).flatten(0, 1)
        inputs = F.pad(inputs, (0, width % 2, 0, height % 2), mode="replicate")
        local = self.local(F.pixel_unshuffle(inputs, 2))
        difference = (tracked - transported).asinh().flatten(0, 1)
        difference = F.pad(difference, (0, width % 2, 0, height % 2), mode="replicate")
        local = local + self.tracked_projection(F.pixel_unshuffle(difference, 2))
        down = self.down(local)
        context = self.context(down)
        merged = down + F.interpolate(context, size=down.shape[-2:], mode="bilinear", align_corners=False)
        merged = F.interpolate(merged, size=local.shape[-2:], mode="bilinear", align_corners=False)
        context = self.fuse(torch.cat((local, merged), dim=1))
        correction = F.pixel_shuffle(self.output(context), 2)[..., :height, :width]
        return correction.unflatten(0, (batch, steps))


class RegionalDynamics(nn.Module):
    """Fuse a wider spatial view of the history through a second physical CfC."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.embedding = nn.Sequential(nn.Conv2d(5, width, 3, padding=1), nn.SiLU(),
                                       nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.SiLU())
        self.cell = SpatialCfCCell(width, width, backbone_channels=2 * width, backbone_layers=2, spatial_kernel_size=5)
        self.conditioning = TransportConditioning(max(8, width // 2), width)
        self.readout = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(width, 5, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, history: Tensor, diagnostics: Tensor, gaps: Tensor, leads: Tensor) -> Tensor:
        batch, steps, _, height, width = history.shape
        regional_size = (max(1, height // 4), max(1, width // 4))
        pooled = F.adaptive_avg_pool2d(history.flatten(0, 1), regional_size)
        encoded = self.embedding(pooled).unflatten(0, (batch, steps))
        adjustments = self.conditioning(diagnostics, regional_size)
        state = torch.zeros_like(encoded[:, 0])
        for encoded_frame, adjustment, gap in zip(encoded.unbind(1), adjustments.unbind(1), gaps.split(1), strict=True):
            state = self.cell(encoded_frame, state, gap, dynamics=adjustment).squeeze(1)
        next_states = self.cell(encoded[:, -1], state, leads, dynamics=adjustments[:, -1])
        offsets = self.readout(next_states.flatten(0, 1))
        offsets = F.interpolate(offsets, size=(height, width), mode="bilinear", align_corners=False)
        return offsets.unflatten(0, (batch, leads.numel()))
