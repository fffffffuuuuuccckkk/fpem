"""CPU contract tests for the shared environment mixture residual Flow."""

import io
import unittest
from unittest.mock import patch

import torch
from torch import nn

from models.predictive_env.environment_mixture_flow import (
    EnvironmentMixtureResidualFlow, decompose_mixture_moments,
    evaluate_sampled_forecast,
)
from utils.fpem_weighted_probabilistic import weighted_empirical_crps


class EnvironmentCodeVelocity(nn.Module):
    """Expose the selected embedding as an exactly testable velocity."""

    def forward(self, residual, time, condition, patch_len):
        return condition[..., 0].repeat_interleave(patch_len, dim=2)[
            ..., :residual.shape[-1]][:, None]


class IdentityVelocity(nn.Module):
    def forward(self, residual, time, condition, patch_len):
        return residual


class EnvironmentMixtureFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(71)
        self.b, self.t, self.c, self.d, self.k, self.p = 2, 5, 2, 4, 2, 3
        self.head = EnvironmentMixtureResidualFlow(
            self.d, self.t, self.c, self.p, self.k, channel_rank=2)
        self.condition = torch.randn(self.b, self.c, 2, self.d)
        self.point = torch.randn(self.b, self.t, self.c)
        self.truth = self.point + 0.3 * torch.randn_like(self.point)
        self.scale = torch.ones(self.b, 1, self.c)
        self.q = torch.tensor([[1.0, 0.0], [0.25, 0.75]])

    def test_shapes_seeded_samples_and_sample_level_environment(self):
        first = self.head.sample(
            self.condition, self.point, self.scale, self.q, 13,
            torch.Generator().manual_seed(29), chunk_size=4, steps=2)
        second = self.head.sample(
            self.condition, self.point, self.scale, self.q, 13,
            torch.Generator().manual_seed(29), chunk_size=4, steps=2)
        self.assertTrue(torch.equal(first["y_samples"], second["y_samples"]))
        self.assertEqual(first["y_samples"].shape, (self.b, 26, self.t, self.c))
        self.assertEqual(first["residual_samples"].shape,
                         (self.b, 26, self.c, self.t))
        self.assertEqual(first["residual_samples_full"].shape,
                         (self.b, 26, self.t, self.c))
        self.assertTrue(torch.allclose(first["residual_samples_full"],
                                       first["y_samples"] - self.point[:, None]))
        self.assertEqual(first["environment_indices"].shape, (self.b, 26))
        self.assertTrue(torch.equal(first["environment_indices"][0],
                                    torch.tensor([0] * 13 + [1] * 13)))
        self.assertTrue(torch.equal(first["environment_indices"][1],
                                    first["environment_indices"][0]))
        self.assertTrue(torch.allclose(first["sample_weights"].sum(1),
                                       torch.ones(self.b)))
        self.assertTrue(torch.equal(first["sample_weights"][0, 13:],
                                    torch.zeros(13)))
        self.assertEqual(first["samples_per_environment"], 13)
        self.assertEqual(first["environment_entropy"].shape, (self.b,))
        self.assertEqual(first["residual_uncertainty"].shape, (self.b,))
        self.assertEqual(first["per_environment_residual_uncertainty"].shape,
                         (self.b, self.k))
        self.assertEqual(first["between_uncertainty"].shape, (self.b,))
        self.assertEqual(first["total_uncertainty"].shape, (self.b,))
        self.assertTrue(torch.equal(first["q"], self.q))
        self.assertTrue(torch.isfinite(first["y_samples"]).all())
        self.assertTrue((first["lower_95"] <= first["upper_95"]).all())

    def test_diffuse_q_draws_both_environments_and_shared_code_all_channels(self):
        head = self.head
        head.flow.velocity = EnvironmentCodeVelocity()
        with torch.no_grad():
            head.environment_embedding.weight.zero_()
            head.environment_embedding.weight[0, 0] = 1.0
            head.environment_embedding.weight[1, 0] = 3.0
        condition = torch.zeros_like(self.condition)
        point = torch.zeros_like(self.point)
        q = torch.full((self.b, self.k), 0.5)
        generator = torch.Generator().manual_seed(42)
        with patch("torch.multinomial", side_effect=AssertionError("categorical draw forbidden")):
            result = head.sample(condition, point, self.scale, q, 4, generator,
                                 chunk_size=4, steps=1)
        expected_generator = torch.Generator().manual_seed(42)
        initial = torch.randn((self.b, 4, self.c, self.t),
                              generator=expected_generator)
        expected_indices = torch.tensor([[0] * 4 + [1] * 4] * self.b)
        self.assertTrue(torch.equal(result["environment_indices"], expected_indices))
        self.assertTrue(torch.equal(result["sample_weights"],
                                    torch.full((self.b, 8), .125)))
        self.assertTrue(torch.allclose(result["residual_samples"][:, :4] - initial,
                                       torch.ones_like(initial), atol=1e-6))
        self.assertTrue(torch.allclose(result["residual_samples"][:, 4:] - initial,
                                       3 * torch.ones_like(initial), atol=1e-6))
        self.assertTrue(torch.equal(result["residual_samples_full"],
                                    result["residual_samples"].permute(0, 1, 3, 2)))
        self.assertTrue(torch.equal(result["environment_entropy"],
                                    torch.ones(self.b)))

    def test_full_train_mass_weighting_and_frozen_upstream_inputs(self):
        head = self.head
        head.flow.velocity = EnvironmentCodeVelocity()
        with torch.no_grad():
            head.environment_embedding.weight.zero_()
            head.environment_embedding.weight[1, 0] = 2.0
        condition = torch.zeros_like(self.condition).requires_grad_()
        point = self.point.clone().requires_grad_()
        scale = self.scale.clone().requires_grad_()
        q = torch.eye(2).requires_grad_()
        torch.manual_seed(113)
        loss, diagnostics = head.training_loss(
            condition, point, self.truth, scale, q,
            train_env_mass=[8.0, 2.0], train_size=10)
        torch.manual_seed(113)
        target = ((self.truth - self.point) / self.scale).transpose(1, 2)
        initial = torch.randn_like(target)
        expected = (torch.stack((
            (target[0] - initial[0]).square().mean(),
            (2 - target[1] + initial[1]).square().mean())) *
            torch.tensor([10 / (2 * 8), 10 / (2 * 2)])).mean()
        self.assertTrue(torch.allclose(loss, expected, atol=1e-6))
        self.assertTrue(torch.equal(diagnostics["train_environment_mass"],
                                    torch.tensor([8.0, 2.0])))
        loss.backward()
        for value in (condition, point, scale, q):
            self.assertIsNone(value.grad)
        self.assertGreater(float(head.environment_embedding.weight.grad.abs().sum()), 0)
        with self.assertRaisesRegex(ValueError, "full-TRAIN"):
            head.training_loss(condition, point, self.truth, scale, q,
                               train_env_mass=[1.0, 1.0], train_size=10)

    def test_real_flow_loss_backward_and_learnable_channel_mixer(self):
        loss, _ = self.head.training_loss(
            self.condition, self.point, self.truth, self.scale, self.q,
            train_env_mass=[60.0, 40.0], train_size=100)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(self.head.flow.velocity.output.weight.grad.abs().sum()), 0)
        self.assertGreater(float(self.head.channel_mixer[1].weight.grad.abs().sum()), 0)

    def test_zero_full_train_mass_is_reported_without_nan_or_hard_routing(self):
        q=torch.tensor([[1.,0.],[1.,0.]])
        loss,info=self.head.training_loss(self.condition,self.point,self.truth,self.scale,q,
            train_env_mass=[2.,0.],train_size=2)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.equal(info["zero_support_environments"],torch.tensor([False,True])))
        loss.backward()
        self.assertTrue(torch.isfinite(self.head.environment_embedding.weight.grad).all())
        with self.assertRaisesRegex(ValueError,"absent from full TRAIN"):
            self.head.training_loss(self.condition,self.point,self.truth,self.scale,self.q,
                train_env_mass=[2.,0.],train_size=2)

    def test_joint_velocity_can_couple_channels(self):
        self.head.flow.velocity = IdentityVelocity()
        with torch.no_grad():
            self.head.channel_mixer[0].weight.copy_(torch.eye(2))
            self.head.channel_mixer[1].weight.zero_()
            self.head.channel_mixer[1].weight[1, 0] = 1.0
        residual = torch.zeros(1, 1, 2, self.t)
        residual[:, :, 0] = 2.0
        condition = torch.zeros(1, self.c, 2, self.d)
        velocity = self.head._velocity(residual, 0.5, condition)
        self.assertTrue(torch.equal(velocity[:, :, 1],
                                    torch.full((1, 1, self.t), 2.0)))

    def test_analytic_within_between_for_peaked_and_diffuse_q(self):
        mean = torch.tensor([0.0, 4.0]).view(1, 2, 1, 1)
        variance = torch.tensor([1.0, 9.0]).view(1, 2, 1, 1)
        peaked = decompose_mixture_moments(
            torch.tensor([[1.0, 0.0]]), mean, variance)
        diffuse = decompose_mixture_moments(
            torch.tensor([[0.5, 0.5]]), mean, variance)
        self.assertEqual(float(peaked["within_variance"]), 1.0)
        self.assertEqual(float(peaked["between_variance"]), 0.0)
        self.assertEqual(float(diffuse["predictive_mean"]), 2.0)
        self.assertEqual(float(diffuse["within_variance"]), 5.0)
        self.assertEqual(float(diffuse["between_variance"]), 4.0)
        self.assertEqual(float(diffuse["total_variance"]), 9.0)

    def test_monte_carlo_variance_diagnostic_and_shared_evaluator(self):
        result = self.head.variance_decomposition(
            self.condition, self.point, self.scale, self.q, 4,
            torch.Generator().manual_seed(17), chunk_size=2, steps=2)
        self.assertEqual(result["conditional_mean"].shape,
                         (self.b, self.k, self.t, self.c))
        self.assertTrue(torch.allclose(result["total_variance"],
                                        result["within_variance"] +
                                        result["between_variance"]))
        self.assertTrue(torch.equal(result["between_variance"][0],
                                    torch.zeros(self.t, self.c)))
        samples = self.head.sample(
            self.condition, self.point, self.scale, self.q, 7,
            torch.Generator().manual_seed(18), chunk_size=4, steps=2)
        scores = evaluate_sampled_forecast(samples, self.truth)
        crps = weighted_empirical_crps(
            samples["y_samples"], self.truth, samples["sample_weights"]).mean()
        self.assertAlmostEqual(scores["crps"],
                               float(crps), places=6)
        self.assertTrue(0 <= scores["picp_95"] <= 1)
        self.assertGreaterEqual(scores["mpiw_95"], 0)

    def test_known_weighted_quantiles_and_uncertainty_from_same_draws(self):
        self.head.flow.velocity = EnvironmentCodeVelocity()
        with torch.no_grad():
            self.head.environment_embedding.weight.zero_()
            self.head.environment_embedding.weight[0, 0] = 1.0
            self.head.environment_embedding.weight[1, 0] = 3.0
        point = torch.zeros_like(self.point)
        condition = torch.zeros_like(self.condition)
        q = torch.tensor([[1.0, 0.0], [0.25, 0.75]])
        with patch("torch.randn", return_value=torch.zeros(self.b, 3, self.c, self.t)):
            result = self.head.sample(
                condition, point, self.scale, q, 3,
                torch.Generator().manual_seed(19), chunk_size=3, steps=1)
        self.assertTrue(torch.equal(result["y_samples"][0, :3],
                                    torch.ones(3, self.t, self.c)))
        self.assertTrue(torch.equal(result["y_samples"][0, 3:],
                                    3 * torch.ones(3, self.t, self.c)))
        self.assertTrue(torch.equal(result["sample_weights"][0, 3:],
                                    torch.zeros(3)))
        self.assertTrue(torch.allclose(result["y_mean"][0],
                                       torch.ones(self.t, self.c)))
        self.assertTrue(torch.allclose(result["y_mean"][1],
                                       torch.full((self.t, self.c), 2.5)))
        self.assertTrue(torch.equal(result["y_median"][1],
                                    3 * torch.ones(self.t, self.c)))
        self.assertTrue(torch.equal(result["lower_95"][1],
                                    torch.ones(self.t, self.c)))
        self.assertTrue(torch.equal(result["upper_95"][1],
                                    3 * torch.ones(self.t, self.c)))
        self.assertTrue(torch.equal(result["between_uncertainty"],
                                    torch.tensor([0.0, 0.75])))
        self.assertTrue(torch.equal(result["residual_uncertainty"],
                                    torch.zeros(2)))
        self.assertTrue(torch.equal(result["total_uncertainty"],
                                    torch.tensor([0.0, 0.75])))
        self.assertTrue(torch.allclose(result["conditional_residual_mean"],
                                    result["conditional_mean"] - point[:, None],atol=1e-6))

    def test_low_q_environment_is_generated_but_has_small_weight(self):
        self.head.flow.velocity = EnvironmentCodeVelocity()
        with torch.no_grad():
            self.head.environment_embedding.weight.zero_()
            self.head.environment_embedding.weight[0, 0] = 1.0
            self.head.environment_embedding.weight[1, 0] = 3.0
        q = torch.tensor([[1e-4, 1 - 1e-4], [0.0, 1.0]])
        with patch("torch.randn", return_value=torch.zeros(self.b, 2, self.c, self.t)):
            result = self.head.sample(
                torch.zeros_like(self.condition), torch.zeros_like(self.point),
                self.scale, q, 2, torch.Generator().manual_seed(21),
                chunk_size=2, steps=1)
        self.assertTrue(torch.equal(result["environment_indices"][0],
                                    torch.tensor([0, 0, 1, 1])))
        self.assertGreater(float(result["sample_weights"][0, 0]), 0)
        self.assertTrue(torch.equal(result["sample_weights"][1, :2],
                                    torch.zeros(2)))
        self.assertTrue(torch.equal(result["lower_95"],
                                    3 * torch.ones_like(self.point)))
        self.assertTrue(torch.allclose(result["y_mean"][0],
                                       torch.full((self.t, self.c), 2.9998),
                                       atol=1e-6))
        self.assertTrue(torch.equal(result["environment_entropy"][1:],
                                    torch.zeros(1)))

    def test_full_residual_is_decoded_in_prediction_units(self):
        scale = torch.full_like(self.scale, 2.0)
        result = self.head.sample(
            self.condition, self.point, scale, self.q, 2,
            torch.Generator().manual_seed(22), chunk_size=2, steps=1)
        expected = result["residual_samples"].permute(0, 1, 3, 2) * scale[:, None]
        self.assertTrue(torch.equal(result["residual_samples_full"], expected))
        self.assertTrue(torch.allclose(result["residual_samples_full"],
                                       result["y_samples"] - self.point[:, None],
                                       atol=1e-6))

    def test_single_environment_entropy_and_checkpoint_weight_compatibility(self):
        single = EnvironmentMixtureResidualFlow(
            self.d, self.t, self.c, self.p, environments=1, channel_rank=2)
        result = single.sample(
            self.condition, self.point, self.scale,
            torch.ones(self.b, 1), 2, torch.Generator().manual_seed(23),
            chunk_size=2, steps=1)
        self.assertTrue(torch.equal(result["environment_entropy"],
                                    torch.zeros(self.b)))
        stream = io.BytesIO()
        torch.save({"config": self.head.config(),
                    "state_dict": self.head.state_dict()}, stream)
        stream.seek(0)
        payload = torch.load(stream, map_location="cpu")
        restored = EnvironmentMixtureResidualFlow(**payload["config"])
        restored.load_state_dict(payload["state_dict"], strict=True)
        first = self.head.sample(
            self.condition, self.point, self.scale, self.q, 2,
            torch.Generator().manual_seed(31), chunk_size=2, steps=1)
        second = restored.sample(
            self.condition, self.point, self.scale, self.q, 2,
            torch.Generator().manual_seed(31), chunk_size=2, steps=1)
        self.assertTrue(torch.equal(first["y_samples"], second["y_samples"]))

    def test_weighted_evaluation_transforms_draws_before_scoring(self):
        class AffineDataset:
            scale = True

            def inverse_transform(self, array):
                return array * 10 + 5

        self.head.flow.velocity = EnvironmentCodeVelocity()
        with torch.no_grad():
            self.head.environment_embedding.weight.zero_()
            self.head.environment_embedding.weight[0, 0] = 1.0
            self.head.environment_embedding.weight[1, 0] = 3.0
        point = torch.zeros_like(self.point)
        condition = torch.zeros_like(self.condition)
        q = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
        with patch("torch.randn", return_value=torch.zeros(self.b, 2, self.c, self.t)):
            result = self.head.sample(
                condition, point, self.scale, q, 2,
                torch.Generator().manual_seed(20), chunk_size=2, steps=1)
        truth = torch.ones_like(point)
        raw = evaluate_sampled_forecast(result, truth)
        physical = evaluate_sampled_forecast(result, truth, AffineDataset(), inverse=True)
        self.assertAlmostEqual(physical["crps"], 10 * raw["crps"], places=5)
        self.assertAlmostEqual(physical["mpiw_95"], 10 * raw["mpiw_95"], places=5)
        self.assertAlmostEqual(physical["mse"], 100 * raw["mse"], delta=1e-3)

    def test_common_noise_does_not_invent_between_environment_variance(self):
        with torch.no_grad():
            self.head.environment_embedding.weight.zero_()
        q = torch.full((self.b, self.k), 0.5)
        result = self.head.variance_decomposition(
            self.condition, self.point, self.scale, q, 5,
            torch.Generator().manual_seed(24), chunk_size=2, steps=2)
        self.assertTrue(torch.equal(result["conditional_mean"][:, 0],
                                    result["conditional_mean"][:, 1]))
        self.assertTrue(torch.equal(result["between_variance"],
                                    torch.zeros_like(result["between_variance"])))


if __name__ == "__main__":
    unittest.main()
