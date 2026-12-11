"""Forecast wind forcing and rain amount using dense near-surface histories."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .physics import backtrace_grid


RAIN_TILE = 8


def rain_budget_correction(rain: Tensor, shape: Tensor, budget: Tensor, hours: Tensor, floor: Tensor,
                           *, tile_size: int = RAIN_TILE) -> Tensor:
    """Give each tile separate controls for rain amount and within-tile distribution."""
    existing = (rain.float() - floor).clamp_min(0)
    weights = (2 * shape.float().tanh()).exp()

    def tile_mean(values):
        return F.avg_pool2d(values, tile_size, stride=tile_size)

    def expand(values):
        return values.repeat_interleave(tile_size, dim=-2).repeat_interleave(tile_size, dim=-1)

    gain, initiation = budget.float().split(1, dim=1)
    weighted = existing * weights
    weighted_mean = tile_mean(weighted)
    valid = weighted_mean > 0
    denominator = torch.where(valid, weighted_mean, 1.)
    retained = tile_mean(existing) * (1.5 * gain.tanh() * hours).exp()
    birth = .4 * hours * (F.softplus(initiation - 2) - F.softplus(initiation.new_tensor(-2.))).clamp_min(0)
    distributed = weighted * expand(retained / denominator)
    distributed = distributed + weights * expand(birth / tile_mean(weights))
    return rain.float() + (distributed - existing)


def redistribute_rain(amount: Tensor, displacement: Tensor) -> Tensor:
    """Distribute each source to four destination cells, accounting for flux out of the crop."""
    height, width = amount.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height, device=amount.device), torch.arange(width, device=amount.device),
                          indexing="ij")
    final_x, final_y = (displacement + torch.stack((x, y))).unbind(dim=1)
    floor_x, floor_y = final_x.floor(), final_y.floor()
    fraction_x, fraction_y = final_x - floor_x, final_y - floor_y
    source = amount.flatten(1)
    output = torch.zeros_like(source)
    for dy, weight_y in enumerate((1 - fraction_y, fraction_y)):
        for dx, weight_x in enumerate((1 - fraction_x, fraction_x)):
            row, column = floor_y.long() + dy, floor_x.long() + dx
            inside = (row >= 0) & (row < height) & (column >= 0) & (column < width)
            index = row.clamp(0, height - 1) * width + column.clamp(0, width - 1)
            output = output.scatter_add(1, index.flatten(1), source * (inside * weight_y * weight_x).flatten(1))
    return output.reshape_as(amount)


class DenseDynamicsCorrection(nn.Module):
    """Use historical material tendencies to adjust CfC's native wind and rain outputs."""

    def __init__(self, state_channels: int, width: int, *, rain_tile_size: int = RAIN_TILE) -> None:
        super().__init__()
        self.rain_tile_size = rain_tile_size
        # Four subhourly intervals supply wind/rain transfer residuals and two velocity gradients.
        inputs = 4 * 5 + 5 + 5 + 1
        self.history = nn.Conv2d(4 * inputs, width, 3, padding=1)
        self.state = nn.Conv2d(state_channels, width, 1)
        self.mix = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.wind = nn.Conv2d(width, 8, 1)
        self.rain_shape = nn.Conv2d(width, 4, 1)
        self.rain_amount = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, 2, 1))
        for projection in (self.wind, self.rain_shape, self.rain_amount[-1]):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.flow = nn.Conv2d(width, 16, 1)
        nn.init.zeros_(self.flow.weight)
        nn.init.zeros_(self.flow.bias)

    def forward(self, history, diagnostics, states, forecast, leads, transport):
        batch, count, _, height, width = forecast.shape
        if height % self.rain_tile_size or width % self.rain_tile_size:
            raise ValueError("Dense physical correction needs complete rain tiles")

        recent = history[:, -5:].float()
        previous = recent[:, :-1].flatten(0, 1)
        advected = transport.advect(previous, leads.new_full((1,), .25))[:, 0]
        advected = advected.unflatten(0, (batch, 4))
        material = 4 * (recent[:, 1:] - advected)
        material = torch.cat((material[:, :, :2], material[:, :, 4:], diagnostics[:, -4:, 9:11]), dim=2)
        history_features = torch.cat((material.flatten(1, 2), recent[:, -1]), dim=1).asinh()
        history_features = history_features[:, None].expand(-1, count, -1, -1, -1)
        hours = leads[None, :].expand(batch, -1).reshape(batch * count, 1, 1, 1)
        time_field = hours.reshape(batch, count, 1, 1, 1).expand(-1, -1, -1, height, width)
        delta = (forecast - recent[:, -1:]).asinh()
        features = torch.cat((history_features, delta, time_field), dim=2).flatten(0, 1)
        spatial = self.history(F.pixel_unshuffle(features, 2))
        state = self.state(states.flatten(0, 1))
        state = F.interpolate(state, size=spatial.shape[-2:], mode="bilinear", align_corners=False)
        context = self.mix(spatial + state)

        fields = forecast.flatten(0, 1).float()
        wind_shift, rain_shift = (4 * hours * F.pixel_shuffle(self.flow(context), 2).float().tanh()).split(2, dim=1)
        grid = backtrace_grid(wind_shift[:, None], leads.new_ones(1))
        wind = F.grid_sample(fields[:, :2], grid, align_corners=False, padding_mode="border")
        rain_amount = (fields[:, 4:] - transport.rain_floor).clamp_min(0)
        moved_rain = redistribute_rain(rain_amount, rain_shift)
        underflow = (fields[:, 4:] - transport.rain_floor).clamp_max(0)
        rain = transport.rain_floor + moved_rain + torch.where(moved_rain > 0, 0., underflow)
        fields = torch.cat((wind, fields[:, 2:4], rain), dim=1)
        parallel, rotation = F.pixel_shuffle(self.wind(context), 2).float().split(1, dim=1)
        vector = transport.wind(fields)
        angle = .8 * hours * rotation.tanh()
        rotated = torch.cat((-vector[:, 1:], vector[:, :1]), dim=1)
        turned = vector * angle.cos() + rotated * angle.sin()
        speed = torch.linalg.vector_norm(turned, dim=1, keepdim=True)
        direction = turned / speed.clamp_min(.15)
        impulse = (3 * hours * parallel.tanh()).maximum(-speed)
        wind_delta = (turned - vector + impulse * direction) / transport.wind_std[:, None, None]

        shape = F.pixel_shuffle(self.rain_shape(context), 2)
        tile = self.rain_tile_size // 2
        coarse = F.avg_pool2d(context, tile, stride=tile)
        budget = self.rain_amount(coarse)
        rain = rain_budget_correction(fields[:, 4:], shape, budget, hours, transport.rain_floor,
                                      tile_size=self.rain_tile_size)
        corrected = torch.cat((fields[:, :2] + wind_delta, fields[:, 2:4], rain), dim=1)
        return corrected.unflatten(0, (batch, count))
