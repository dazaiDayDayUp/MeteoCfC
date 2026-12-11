from dataclasses import asdict
from pathlib import Path
import unittest

from meteocfc.config import ModelConfig, TrainingConfig, _read_yaml_mapping


class ConfigTest(unittest.TestCase):
    def test_retained_yaml_is_complete(self):
        config = _read_yaml_mapping(Path("configs/hrrr_6h_physical_context.yaml"))
        self.assertEqual(ModelConfig(**config["model"]).physical_context_width, 40)
        self.assertEqual(TrainingConfig(**config["training"]).epochs, 14)

    def test_legacy_checkpoint_config_loads_only_retained_architecture(self):
        base = asdict(ModelConfig())
        self.assertEqual(ModelConfig.from_checkpoint({**base, "decoder_mode": "subpixel", "physical_context_width": 40}),
                         ModelConfig())
        with self.assertRaises(ValueError):
            ModelConfig.from_checkpoint({**base, "variable_interaction": "gnn"})

    def test_rejects_invalid_forecaster_and_training_sizes(self):
        with self.assertRaises(ValueError):
            ModelConfig(dense_rain_tile_cells=6)
        with self.assertRaises(ValueError):
            TrainingConfig(loader_workers=-1)
