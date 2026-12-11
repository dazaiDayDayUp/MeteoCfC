"""Shared spatial implementation of the gated CfC update."""

import torch
from torch import Tensor, nn


class SpatialCfCCell(nn.Module):
    """Apply the default gated CfC update to an encoded grid.

    The pointwise convolutions share weights across space. The gate follows
    the authors' default implementation: sigmoid(time_scale * elapsed_hours
    + time_bias). Optional depthwise convolution adds neighboring context
    before the shared readout.
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        *,
        backbone_channels: int | None = None,
        backbone_layers: int = 1,
        spatial_kernel_size: int = 1,
    ) -> None:
        super().__init__()
        if backbone_layers < 1:
            raise ValueError("backbone_layers must be at least one")
        if (type(spatial_kernel_size) is not int or spatial_kernel_size < 1
                or spatial_kernel_size % 2 == 0):
            raise ValueError("spatial_kernel_size must be a positive odd integer")
        width = hidden_channels if backbone_channels is None else backbone_channels
        backbone: list[nn.Module] = [
            nn.Conv2d(input_channels + hidden_channels, width, kernel_size=1),
            nn.SiLU(),
        ]
        for _ in range(1, backbone_layers):
            backbone.extend((nn.Conv2d(width, width, kernel_size=1), nn.SiLU()))
        self.backbone = nn.Sequential(*backbone)
        self.readout = nn.Conv2d(width, 4 * hidden_channels, kernel_size=1)
        self.spatial = None
        if spatial_kernel_size > 1:
            self.spatial = nn.Conv2d(width, width, kernel_size=spatial_kernel_size,
                                     padding=spatial_kernel_size // 2, groups=width, bias=False)
            nn.init.zeros_(self.spatial.weight)

    def forward(
        self, features: Tensor, state: Tensor, elapsed_hours: Tensor, *, dynamics: Tensor | None = None,
    ) -> Tensor:
        """Return forecast states in `(batch, lead, hidden_channel, y, x)` order."""
        context = self.backbone(torch.cat((features, state), dim=1))
        if self.spatial is not None:
            context = context + self.spatial(context)
        first, second, time_scale, time_bias = self.readout(context).chunk(4, dim=1)
        if dynamics is not None:
            first_delta, second_delta, scale_delta = dynamics.chunk(3, dim=1)
            first = first + first_delta
            second = second + second_delta
            time_scale = time_scale + scale_delta
        elapsed = elapsed_hours.reshape(1, -1, 1, 1, 1)
        gate = torch.sigmoid(time_scale.unsqueeze(1) * elapsed + time_bias.unsqueeze(1))
        return first.tanh().unsqueeze(1) * (1 - gate) + second.tanh().unsqueeze(1) * gate
