from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np
import torch

from meteocfc.data import ChannelStats, Sample
from meteocfc.dynamics import rain_budget_correction, redistribute_rain
from meteocfc.overlap import OverlappingHistoryDataset
from meteocfc.physics import TransportDiagnostics
from meteocfc.verification import ResearchMetrics


STATS = ChannelStats((0., 0., 280., 100_000., 0.), (1., 1., 10., 1_000., 1 / 3600), 1)


class PhysicalComponentsTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_rain_shape_preserves_each_tiles_total_and_birth_can_start_in_a_dry_tile(self):
        baseline = torch.arange(128.).reshape(1, 1, 8, 16) / 128
        baseline[..., 8:] = 0
        shape = torch.linspace(-1., 1., 128).reshape_as(baseline)
        budget = torch.zeros(1, 2, 1, 2)
        hours = torch.ones(1, 1, 1, 1)
        floor = torch.tensor(0.)
        redistributed = rain_budget_correction(baseline, shape, budget, hours, floor)
        self.assertFalse(torch.equal(redistributed[..., :8], baseline[..., :8]))
        torch.testing.assert_close(redistributed[..., :8].sum(), baseline[..., :8].sum())
        torch.testing.assert_close(redistributed[..., 8:], baseline[..., 8:])
        budget[:, 1, :, 1] = 2
        initialized = rain_budget_correction(baseline, shape, budget, hours, floor)
        self.assertGreater(float(initialized[..., 8:].sum()), 0.)
        torch.testing.assert_close(initialized[..., :8], redistributed[..., :8])

    def test_forward_rain_transport_counts_boundary_flux_and_backpropagates(self):
        field = torch.zeros(1, 1, 8, 8)
        field[0, 0, 2, 3] = 3
        field[0, 0, 2, -1] = 2
        flow = torch.zeros(1, 2, 8, 8)
        torch.testing.assert_close(redistribute_rain(field, flow), field)
        flow[:, 0] = .5
        flow.requires_grad_()
        shifted = redistribute_rain(field, flow)
        torch.testing.assert_close(shifted[0, 0, 2, 3:5], torch.tensor([1.5, 1.5]))
        torch.testing.assert_close(shifted.sum(), torch.tensor(4.))
        shifted[0, 0, 2, 4].backward()
        torch.testing.assert_close(flow.grad[0, 0, 2, 3], torch.tensor(3.))

    def test_transport_uses_grid_wind_and_leaves_terrain_pressure_fixed(self):
        history = torch.zeros(1, 2, 5, 8, 8)
        history[:, :, 0] = 3_000 / 3_600
        history[:, :, 3] = torch.arange(8).float() / 10
        history[:, :, 4, 3, 3] = 6
        physics = TransportDiagnostics(STATS)
        advected = physics.advect(history[:, -1], torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(advected[:, 0], history[:, -1])
        torch.testing.assert_close(advected[:, 1, 3], history[:, -1, 3])
        self.assertEqual(float(advected[0, 1, 4, 3, 4]), 6)
        self.assertEqual(float(advected[0, 1, 4, 3, 3]), 0)
        self.assertEqual(physics(history, torch.tensor([0., 1.])).shape, (1, 2, 13, 8, 8))

    def test_event_metrics_penalize_false_alarms_and_displacement(self):
        target = torch.zeros(1, 4, 5, 12, 12)
        target[:, :, 4, 6, 6] = 20
        forecast = torch.roll(target, shifts=1, dims=-1)
        metrics = ResearchMetrics(STATS)
        metrics.update(forecast, target)
        result = metrics.result()["rain_thresholds"]["10.0"][-1]
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["false_alarm_ratio"], 1)
        self.assertAlmostEqual(result["fss"], .8, places=6)

    def test_overlapping_history_reads_only_matched_pre_target_frames_and_masks_missing_runs(self):
        first = Sample("2024010100", Path("first"), 0, "", origin=360)
        later = Sample("2024010103", Path("later"), 0, "", origin=360, minutes=(120, 180, 195))
        boundary = Sample("2024123121", Path("boundary"), 0, "", origin=360)
        history = torch.randn(3, 5, 16, 16)

        class WeatherPairs:
            samples = (first, boundary)

            def __len__(self):
                return len(self.samples)

            def __getitem__(self, index):
                return history, torch.zeros(4, 5, 16, 16)

        dataset = OverlappingHistoryDataset(WeatherPairs(), (first, later, boundary), STATS)
        native = np.broadcast_to(np.asarray(STATS.mean, dtype=np.float32)[None, :, None, None], (3, 5, 16, 16)).copy()
        native[:, 0] = np.array((2., 3., 100.), dtype=np.float32)[:, None, None]
        with patch("meteocfc.overlap.load_bundle", return_value=native) as loader:
            matched, _ = dataset[0]
            missing, _ = dataset[1]
        loader.assert_called_once_with(later, verify=False)
        torch.testing.assert_close(matched[-1, [5, 10, 15], 0, 0], torch.tensor((2., 3., 1.)))
        self.assertEqual(float(missing[:, 5:].abs().sum()), 0.)
