"""Configuration for the retained physical CfC."""

from dataclasses import fields, dataclass
from math import isfinite
from pathlib import Path

import yaml

from .windows import FORECAST_LEADS


HISTORY_MINUTES = tuple(range(0, 361, 15))
FORECAST_MINUTES = FORECAST_LEADS


def _read_yaml_mapping(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


@dataclass(frozen=True)
class ModelConfig:
    feature_channels: int = 128
    hidden_channels: int = 256
    backbone_channels: int = 320
    backbone_layers: int = 3
    spatial_kernel_size: int = 3
    physics_embedding_channels: int = 32
    refinement_channels: int = 40
    regional_context_channels: int = 72
    overlap_embedding_channels: int = 32
    terrain_pressure_channels: int = 24
    subhourly_conditioning_channels: int = 40
    dense_dynamics_channels: int = 48
    dense_rain_tile_cells: int = 8
    physical_context_width: int = 40

    def __post_init__(self):
        if any(type(value := getattr(self, field.name)) is not int or value < 1 for field in fields(self)):
            raise ValueError("The physical CfC model sizes must be positive integers")
        if self.spatial_kernel_size % 2 == 0:
            raise ValueError("The CfC spatial kernel must be odd")
        if self.dense_rain_tile_cells % 2 or 64 % self.dense_rain_tile_cells:
            raise ValueError("An even rain tile size must divide the 64-cell crop")

    @classmethod
    def from_checkpoint(cls, settings):
        """Read the retained model's original configuration without changing checkpoint bytes."""
        parameters = dict(settings)
        fixed = {
            "channels": 5,
            "history_minutes": HISTORY_MINUTES,
            "forecast_minutes": FORECAST_MINUTES,
            "decoder_mode": "subpixel",
            "physics_mode": "transport",
            "observed_motion_prior": True,
            "solar_conditioning": True,
            "dense_flow_correction": True,
            "variable_interaction": "none",
            "variable_interaction_width": 20,
        }
        disabled = (
            "learned_transport", "rain_support_head", "wind_potential_head", "auxiliary_embedding_channels",
            "auxiliary_motion_prior", "profile_embedding_channels", "cloud_history_prior", "latent_advection",
            "local_motion_prior", "vertical_profile", "latent_rollout", "split_rain_transport",
            "regional_attention_channels", "rain_evolution_head", "regional_wind_channels", "spectral_wind_modes",
            "subhourly_refinement", "subhourly_state_relaxation", "variable_recurrence",
        )
        for name, expected in fixed.items():
            value = parameters.pop(name, expected)
            if isinstance(expected, tuple):
                value = tuple(value)
            if value != expected:
                raise ValueError(f"Checkpoint setting {name} does not match the retained physical CfC")
        for name in disabled:
            if parameters.pop(name, False):
                raise ValueError(f"Checkpoint enables an unsupported branch: {name}")
        return cls(**parameters)


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 2637
    batch_size: int = 16
    epochs: int = 14
    patience: int = 6
    learning_rate: float = .000065
    min_learning_rate: float = .000008
    weight_decay: float = .0001
    gradient_clip: float = 1.
    cpu_threads: int = 4
    loader_workers: int = 4
    device: str = "auto"
    amp: bool = True

    def __post_init__(self):
        if min(self.batch_size, self.epochs, self.patience, self.cpu_threads) < 1:
            raise ValueError("Batch size, epochs, patience, and CPU threads must be positive")
        if type(self.loader_workers) is not int or self.loader_workers < 0:
            raise ValueError("loader_workers must be a nonnegative integer")
        numeric = (self.learning_rate, self.min_learning_rate, self.weight_decay, self.gradient_clip)
        if not all(isfinite(value) for value in numeric) or not 0 < self.min_learning_rate <= self.learning_rate:
            raise ValueError("Training parameters must be finite with 0 < minimum <= learning rate")
        if min(self.weight_decay, self.gradient_clip) < 0:
            raise ValueError("Weight decay and gradient clipping must be nonnegative")
