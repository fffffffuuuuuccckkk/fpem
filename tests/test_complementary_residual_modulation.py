"""Small CPU contract tests for complementary residual modulation."""
import unittest

import torch

from models.predictive_env.complementary_residual_modulation import (
    ComplementaryResidualFlow,
)
from models.predictive_env.probability_heads import FlowResidualHead, ProbabilityHeadBank
from models.predictive_env.residual_difference.condition import ResidualDifferenceCondition


class ComplementaryResidualModulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(31)
        self.b, self.c, self.t, self.k, self.dim = 2, 2, 5, 3, 4
        self.condition = torch.randn(self.b, self.c, 2, self.dim)
        self.scale = torch.tensor([[[1.5, 2.0]], [[0.7, 1.2]]])
        self.q = torch.tensor([[[0.2, 0.3, 0.1], [0.4, 0.1, 0.0]],
                               [[0.1, 0.0, 0.2], [0.0, 0.2, 0.4]]])
        self.expert = torch.randn(self.b, self.c, self.k, self.t)
        self.reliability = torch.tensor([
            [1.0, 0.5, 1.0, 0.0, 0.6],
            [0.8, 1.0, 0.3, 0.4, 1.0],
            [0.0, 0.5, 0.8, 1.0, 0.7],
        ])
        self.invariant = torch.randn(self.b, self.t, self.c)
        self.weights = self.q[..., None] * self.reliability[None, None]
        self.point = self.invariant + (self.weights * self.expert).sum(2).transpose(1, 2)
        self.truth = self.point + 0.4 * torch.randn_like(self.point)
        self.context = dict(q=self.q, invariant_prediction=self.invariant,
                            expert_corrections=self.expert,
                            reliability=self.reliability)

    def head(self, mode="complementary", **kwargs):
        return ComplementaryResidualFlow(self.dim, self.t, 3, self.k,
                                         mode=mode, **kwargs)

    def test_full_null_energy_identity_and_normalized_u(self):
        details = self.head().modulation_details(self.point, self.scale, **self.context)
        energy = (self.weights * self.expert.square()).sum(2).transpose(1, 2)
        self.assertTrue(torch.allclose(energy, details["delta"].square()
                                       + details["u_full"], atol=1e-6))
        self.assertTrue(torch.allclose(energy, details["total_energy"], atol=1e-6))
        self.assertTrue(torch.allclose(details["null_mass"],
                                       1 - self.weights.sum(2).transpose(1, 2)))
        self.assertTrue(torch.allclose(details["disagreement"],
                                       details["u_full"].transpose(1, 2)))
        self.assertTrue(torch.allclose(
            details["normalized_disagreement"],
            details["disagreement"] / self.scale.transpose(1, 2).square()))
        self.assertTrue((details["u_full"] >= 0).all())
        self.assertTrue((details["modulation"] >= (1 - .75) ** .5).all())
        self.assertTrue((details["modulation"] <= 1).all())
        sampled = self.head().sample(self.condition, self.point, self.scale, 2,
                         torch.Generator().manual_seed(13), steps=1, **self.context)
        reconstructed = (self.point[:, None] + details["effective_scale"][:, None]
                         * sampled["residual_samples"].permute(0, 1, 3, 2))
        self.assertTrue(torch.allclose(sampled["y_samples"], reconstructed,
                                       atol=1e-6))

    def test_modulation_decreases_with_visible_energy_at_fixed_u(self):
        head = self.head(modulation_lambda=.8)
        q = torch.tensor([[[1., 0., 0.]]])
        invariant = torch.zeros(1, self.t, 1)
        low = torch.zeros(1, 1, 3, self.t)
        high = low.clone()
        low[:, :, 0] = .1
        high[:, :, 0] = 2.
        scale = torch.ones(1, 1, 1)
        first = head.modulation_details(invariant + .1, scale, q=q,
                    invariant_prediction=invariant, expert_corrections=low)
        second = head.modulation_details(invariant + 2., scale, q=q,
                    invariant_prediction=invariant, expert_corrections=high)
        self.assertTrue(torch.equal(first["u_full"], second["u_full"]))
        self.assertTrue((second["modulation"] < first["modulation"]).all())
        self.assertTrue(torch.allclose(second["effective_scale"],
                                       scale * second["modulation"]))

    def test_zero_energy_and_zero_lambda_leave_scale_unchanged(self):
        zero = dict(self.context, expert_corrections=torch.zeros_like(self.expert),
                    invariant_prediction=self.invariant)
        details = self.head().modulation_details(self.invariant, self.scale, **zero)
        self.assertTrue(torch.equal(details["modulation"],
                                    torch.ones_like(self.invariant)))
        self.assertTrue(torch.equal(details["effective_scale"],
                                    self.scale.expand_as(self.invariant)))
        no_effect = self.head(modulation_lambda=0).modulation_details(
            self.point, self.scale, **self.context)
        self.assertTrue(torch.equal(no_effect["modulation"],
                                    torch.ones_like(self.point)))

    def test_baseline_and_lambda_zero_match_legacy_flow(self):
        flow = FlowResidualHead(self.dim, self.t, 3)
        baseline = self.head(mode="baseline", flow=flow)
        self.assertEqual({id(p) for p in baseline.parameters()},
                         {id(p) for p in flow.parameters()})
        torch.manual_seed(7)
        actual, _ = baseline.training_loss(self.condition, self.point,
                                           self.truth, self.scale)
        torch.manual_seed(7)
        expected, _ = flow.training_loss(self.condition, self.point,
                                         self.truth, self.scale)
        self.assertTrue(torch.equal(actual, expected))
        zero = self.head(modulation_lambda=0, flow=flow)
        torch.manual_seed(7)
        same, _ = zero.training_loss(self.condition, self.point,
                                     self.truth, self.scale, **self.context)
        self.assertTrue(torch.equal(same, expected))
        seed = 19
        actual_paths = baseline.sample(self.condition, self.point, self.scale, 3,
                    torch.Generator().manual_seed(seed), chunk_size=2, steps=1)["y_samples"]
        expected_paths = flow.sample(self.condition, self.point, self.scale, 3,
                    torch.Generator().manual_seed(seed), chunk_size=2, steps=1)["y_samples"]
        self.assertTrue(torch.equal(actual_paths, expected_paths))
        zero_paths = zero.sample(self.condition, self.point, self.scale, 3,
                    torch.Generator().manual_seed(seed), chunk_size=2, steps=1,
                    **self.context)["y_samples"]
        self.assertTrue(torch.equal(zero_paths, expected_paths))

    def test_context_and_truth_are_detached_but_flow_trains(self):
        head = self.head()
        condition = self.condition.clone().requires_grad_()
        point = self.point.clone().requires_grad_()
        truth = self.truth.clone().requires_grad_()
        scale = self.scale.clone().requires_grad_()
        context = {key: value.clone().requires_grad_()
                   for key, value in self.context.items()}
        loss, diagnostics = head.training_loss(condition, point, truth, scale,
                                               **context)
        loss.backward()
        for value in (condition, point, truth, scale, *context.values()):
            self.assertIsNone(value.grad)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in head.flow.parameters()))
        self.assertEqual({id(p) for p in head.parameters()},
                         {id(p) for p in head.flow.parameters()})
        self.assertTrue(all(not value.requires_grad for value in diagnostics.values()))

    def test_existing_u_adapter_is_registered_and_uses_normalized_u(self):
        adapter = ResidualDifferenceCondition(1, self.dim, 3)
        head = self.head(mode="complementary_u", u_condition_adapter=adapter)
        details = head.modulation_details(self.point, self.scale, **self.context)
        u_features = details["normalized_disagreement"][..., None]
        signal = head.condition(self.condition, self.point, self.scale,
                                u_features=u_features)
        self.assertEqual(signal.shape, self.condition.shape)
        self.assertTrue(torch.equal(signal, self.condition))  # zero-init FiLM
        self.assertTrue(any(key.startswith("u_condition_adapter.")
                            for key in head.state_dict()))
        u_only = self.head(mode="u_condition", u_condition_adapter=adapter)
        u_only.modulation_details(self.point + 1, self.scale, **self.context)
        loss, _ = u_only.training_loss(self.condition, self.point, self.truth,
                                       self.scale, u_features=u_features)
        self.assertTrue(torch.isfinite(loss))

    def test_shuffled_mode_requires_and_applies_external_assignment(self):
        head = self.head(mode="shuffled_modulation")
        with self.assertRaises(ValueError):
            head.modulation_details(self.point, self.scale, **self.context)
        original = self.head().modulation_details(self.point, self.scale,
                                                   **self.context)["modulation"]
        shuffled = head.modulation_details(self.point, self.scale,
                         shuffle_index=torch.tensor([1, 0]), **self.context)
        self.assertTrue(torch.equal(shuffled["modulation"], original[[1, 0]]))
        precomputed = head.modulation_details(self.point, self.scale,
                         shuffled_modulation=original[[1, 0]])
        self.assertTrue(torch.equal(shuffled["effective_scale"],
                                    precomputed["effective_scale"]))
        with self.assertRaises(ValueError):
            head.modulation_details(self.point, self.scale,
                 shuffle_index=torch.tensor([0, 0]), **self.context)

    def test_strict_identity_and_invalid_weights_are_rejected(self):
        head = self.head()
        with self.assertRaises(ValueError):
            head.modulation_details(self.point + .1, self.scale, **self.context)
        head_allow = self.head(allow_no_identity=True)
        head_allow.modulation_details(self.point + .1, self.scale, **self.context)
        for bad in (torch.full_like(self.q, -.01),
                    torch.full_like(self.q, .5),
                    torch.full_like(self.q, float("nan"))):
            with self.subTest(q=bad):
                with self.assertRaises(ValueError):
                    head.modulation_details(self.point, self.scale,
                                            **dict(self.context, q=bad))
        for bad in (-.1, 1.1, float("inf")):
            with self.subTest(reliability=bad):
                with self.assertRaises(ValueError):
                    head.modulation_details(self.point, self.scale,
                        **dict(self.context,
                               reliability=torch.full_like(self.reliability, bad)))
        for bad_lambda in (-.1, 1., float("nan")):
            with self.assertRaises(ValueError):
                self.head(modulation_lambda=bad_lambda)

    def test_probability_bank_opt_in_does_not_change_defaults(self):
        self.assertNotIn("residual_flow_complementary",
                         ProbabilityHeadBank(self.dim, self.t, 3).heads)
        bank = ProbabilityHeadBank(
            self.dim, self.t, 3, heads=("residual_flow_complementary",),
            softenv_environments=self.k, complementary_mode="complementary")
        name = "residual_flow_complementary"
        self.assertEqual(bank.heads[name].mode, "complementary")
        losses = bank.training_losses(
            self.condition, None, self.point, self.truth, self.scale,
            environment_context=self.context)
        self.assertTrue(torch.isfinite(losses[name][0]))
        sampled = bank.sample_head(
            name, self.condition, None, self.point, self.scale, 2,
            torch.Generator().manual_seed(4), steps=1,
            environment_context=self.context)
        self.assertEqual(sampled["y_samples"].shape,
                         (self.b, 2, self.t, self.c))


if __name__ == "__main__":
    unittest.main()
