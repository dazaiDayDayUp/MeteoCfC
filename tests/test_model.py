from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from meteocfc import MeteoCfC, ModelConfig
from meteocfc.context_fields import PHYSICAL_FIELDS
from meteocfc.data import ChannelStats
from meteocfc.objective import BalancedFieldLoss
from meteocfc.training import load_forecaster


STATS = ChannelStats((2., -1., 280., 100_000., 0.), (2., 4., 10., 1_000., 1 / 3600), 1)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(9)
        self.config = replace(ModelConfig(), feature_channels=8, hidden_channels=8, backbone_channels=12,
                              physics_embedding_channels=4, refinement_channels=4, regional_context_channels=8,
                              overlap_embedding_channels=4, terrain_pressure_channels=4,
                              subhourly_conditioning_channels=4, dense_dynamics_channels=4, physical_context_width=6)
        self.history = torch.randn(1, 25, 5, 64, 64)
        self.features = {
            "solar_forcing": torch.randn(1, 25, 3),
            "overlap_history": torch.randn(1, 2, 5, 64, 64),
            "overlap_present": torch.ones(1),
            "physical_context": torch.randn(1, len(PHYSICAL_FIELDS), 64, 64),
        }

    def test_model_uses_real_time_gaps_and_round_trips_checkpoint(self):
        model = MeteoCfC(self.config, STATS).eval()
        times = []
        capture = model.temporal.register_forward_pre_hook(lambda _, args: times.append(args[2].tolist()))
        with torch.inference_mode():
            original = model(self.history, **self.features)
        capture.remove()
        self.assertEqual(times, [[0.0], *[[1.0]] * 6, [0.25, 0.5, 0.75, 1.0]])
        self.assertEqual(original.shape, (1, 4, 5, 64, 64))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            torch.save({"model": asdict(self.config), "state_dict": model.state_dict(), "stats": asdict(STATS)}, path)
            restored = load_forecaster(path, torch.device("cpu"))
            with torch.inference_mode():
                torch.testing.assert_close(restored(self.history, **self.features), original, atol=1e-6, rtol=1e-6)

    def test_physical_gates_and_native_output_receive_training_gradients(self):
        model = MeteoCfC(self.config, STATS)
        loss = BalancedFieldLoss(STATS, [.6, .8, 4., 12., .24], .07, .11, .13,
                                 [.85, 1.05, .95, 1.25, 2.5], .15)
        prediction = model(self.history, **self.features)
        target = prediction.detach() + torch.randn_like(prediction)
        loss(prediction, target).backward()
        self.assertGreater(model.boundary_storm.readout.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.dense_dynamics.wind.weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(prediction).all().item())

    def test_model_rejects_mismatched_context_and_history(self):
        model = MeteoCfC(self.config, STATS)
        with self.assertRaisesRegex(ValueError, "25 historical frames"):
            model(self.history[:, ::4], **self.features)
        with self.assertRaisesRegex(ValueError, "physical context"):
            model(self.history, **{**self.features, "physical_context": self.features["physical_context"][:, :-1]})

    def test_missing_overlapping_run_does_not_affect_the_forecast(self):
        model = MeteoCfC(self.config, STATS)
        with torch.no_grad():
            model.overlap_conditioning.readout.weight.normal_(0., .1)
            absent = {**self.features, "overlap_present": torch.zeros(1)}
            forecast = model(self.history, **absent)
            perturbed = model(self.history, **{**absent, "overlap_history": self.features["overlap_history"] + 2})
        torch.testing.assert_close(forecast, perturbed, rtol=0, atol=0)
