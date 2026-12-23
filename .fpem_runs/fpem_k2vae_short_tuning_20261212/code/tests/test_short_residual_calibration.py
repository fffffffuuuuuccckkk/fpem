import unittest

import torch

from tools.evaluate_fpem_probabilistic import probts_quantile_crps
from tools.fpem_short_residual_calibration import ResidualCalibration, ResidualScaleSearch


class ShortResidualCalibrationTests(unittest.TestCase):
    def test_streamed_candidate_scores_reproduce_benchmark(self):
        rng = torch.Generator().manual_seed(37)
        draws = torch.randn((5, 100, 3, 2), generator=rng)
        truth = torch.rand((5, 3, 2), generator=rng)
        mean = torch.tensor([1.0, 0.4])
        std = torch.tensor([2.0, 0.7])
        search = ResidualScaleSearch(scales=(0.5, 1.2), allow_nonnegative=True)
        search.update(draws[:2], truth[:2], (mean, std))
        search.update(draws[2:], truth[2:], (mean, std))

        report = search.report()
        self.assertEqual(report["validation_windows"], 5)
        for row in report["candidates"]:
            calibration = ResidualCalibration(row["scale"], row["nonnegative"])
            forecast = calibration.apply(draws, (mean, std))
            expected = probts_quantile_crps(forecast * std + mean, truth * std + mean)
            self.assertAlmostEqual(row["VAL_ProbTS_CRPS"], expected.mean().item(), delta=1e-7)
            if row["nonnegative"]:
                self.assertTrue((forecast * std + mean >= -1e-7).all())
            else:
                torch.testing.assert_close(forecast.mean(dim=1), draws.mean(dim=1))

    def test_spread_grid_prefers_identity_on_ties_and_selects_informative_calibration(self):
        search = ResidualScaleSearch(scales=(0.5, 2))
        decoder = torch.zeros(1), torch.ones(1)
        constant = torch.ones(1, 100, 1, 1)
        search.update(constant, constant[:, 0], decoder)
        self.assertEqual(search.select(), ResidualCalibration())
        self.assertIs(search.select().apply(constant, decoder), constant)

        search = ResidualScaleSearch(scales=(0.5, 2))
        draws = torch.linspace(1, 3, 100).reshape(1, 100, 1, 1)
        search.update(draws, draws.mean(dim=1), decoder)
        self.assertEqual(search.select(), ResidualCalibration(scale=0.5))
        with self.assertRaisesRegex(ValueError, "100 trajectories"):
            search.select().apply(draws[:, :99], decoder)

    def test_structural_zero_mask_is_optional_and_matches_benchmark(self):
        draws = torch.full((2, 100, 2, 2), 0.5)
        mask = torch.tensor([[[True, False], [False, False]],
                             [[False, True], [True, False]]])
        mean = torch.tensor([2., 4.])
        std = torch.tensor([1., 4.])
        truth = torch.where(mask, -mean / std, draws[:, 0])
        search = ResidualScaleSearch(scales=(), allow_nonnegative=True, allow_zero_mask=True)
        with self.assertRaisesRegex(ValueError, "zero mask is required"):
            search.update(draws, truth, (mean, std))
        search.update(draws, truth, (mean, std), zero_mask=mask)
        self.assertEqual(search.select(), ResidualCalibration(zero_mask=True))
        self.assertEqual(search.report()["validation_masked_positions"], 3)
        with self.assertRaisesRegex(ValueError, "zero mask is required"):
            search.select().apply(draws, (mean, std))
        result = search.select().apply(draws, (mean, std), zero_mask=mask)
        torch.testing.assert_close(result, truth[:, None].expand_as(draws))
        raw_truth = truth * std + mean
        for row in search.report()["candidates"]:
            calibration = ResidualCalibration(row["scale"], row["nonnegative"], row["zero_mask"])
            forecast = calibration.apply(draws, (mean, std), zero_mask=mask)
            expected = probts_quantile_crps(forecast * std + mean, raw_truth).mean().item()
            self.assertAlmostEqual(row["VAL_ProbTS_CRPS"], expected, delta=1e-7)
