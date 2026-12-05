"""CPU contract tests for the explicitly opt-in soft-environment Flow.

Run without pytest: python -m unittest discover -s tests
    -p test_soft_environment_flow.py -v
"""

import io
import unittest

import torch
from torch import nn

from models.predictive_env.probability_heads import (
    HEAD_NAMES, FlowResidualHead, ProbabilityHeadBank,
)
from models.predictive_env.soft_environment_flow import (
    MODES, SoftEnvironmentResidualFlow,
)


class SoftEnvironmentFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(71)
        self.dim, self.horizon, self.patch_len, self.environments = 4, 5, 3, 3
        self.head = self.make_head()
        self.condition, self.point, self.truth, self.scale, self.context = self.inputs()

    def make_head(self, mode="full", **kwargs):
        return SoftEnvironmentResidualFlow(
            self.dim, self.horizon, self.patch_len,
            environments=self.environments, mode=mode, **kwargs)

    def inputs(self, batch=1, channels=1):
        condition = torch.randn(batch, channels, 2, self.dim)
        point = torch.randn(batch, self.horizon, channels)
        truth = point + 0.4 * torch.randn_like(point)
        scale = torch.full((batch, 1, channels), 1.7)
        context = {
            "q": torch.tensor([0.2, 0.3, 0.1]).expand(batch, channels, -1).clone(),
            "invariant_prediction": point - 0.2,
            "expert_corrections": torch.randn(
                batch, channels, self.environments, self.horizon),
            "reliability": torch.full((self.environments, self.horizon), 0.8),
            "support": torch.tensor([0.0, 5.0, 15.0]),
        }
        return condition, point, truth, scale, context

    def assert_tensor_close(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.allclose(actual, expected, rtol=1e-6, atol=1e-7),
                        "\nactual: {}\nexpected: {}".format(actual, expected))

    def sample(self, head=None, seed=107, **kwargs):
        return (self.head if head is None else head).sample(
            self.condition, self.point, self.scale,
            num_samples=5, generator=torch.Generator().manual_seed(seed),
            chunk_size=2, steps=2, **dict(self.context, **kwargs))

    def assert_legacy_equivalent(self, head, legacy):
        torch.manual_seed(112)
        actual, diagnostics = head.training_loss(
            self.condition, self.point, self.truth, self.scale, **self.context)
        torch.manual_seed(112)
        expected, legacy_diagnostics = legacy.training_loss(
            self.condition, self.point, self.truth, self.scale)
        self.assertTrue(torch.equal(actual, expected))
        for name, value in legacy_diagnostics.items():
            self.assertTrue(torch.equal(diagnostics[name], value))
        actual_samples = self.sample(head)["y_samples"]
        expected_samples = legacy.sample(
            self.condition, self.point, self.scale, 5,
            torch.Generator().manual_seed(107), chunk_size=2, steps=2)["y_samples"]
        self.assertTrue(torch.equal(actual_samples, expected_samples))

    def test_zero_initialization_preserves_legacy_loss_and_samples_exactly(self):
        conditioned = self.head.condition(
            self.condition, self.point, self.scale, **self.context)
        self.assertTrue(torch.equal(conditioned, self.condition))
        self.assert_legacy_equivalent(self.head, self.head.flow)

    def test_baseline_bypasses_even_a_nonzero_adapter(self):
        head = self.make_head(mode="baseline")
        with torch.no_grad():
            for parameter in head.condition_adapter.parameters():
                parameter.fill_(0.37)
        legacy = FlowResidualHead(self.dim, self.horizon, self.patch_len)
        legacy.load_state_dict(head.flow.state_dict())
        self.assert_legacy_equivalent(head, legacy)
        features = head.build_features(self.point, self.scale, **self.context)
        self.assertTrue(torch.equal(features, torch.zeros_like(features)))

    def test_feature_values_and_units(self):
        point = torch.full_like(self.point, 6.0)
        scale = torch.full_like(self.scale, 2.0)
        context = {
            "q": torch.tensor([[0.25, 0.25, 0.0]]),
            "invariant_prediction": torch.full_like(point, 2.0),
            "expert_corrections": torch.tensor([2.0, 6.0, 99.0]).view(
                1, 1, 3, 1).expand(1, 1, 3, self.horizon),
        }
        features = self.head.build_features(point, scale, **context)
        expected = torch.tensor([
            0.25, 0.25, 0.0,  # Router probabilities.
            torch.log(torch.tensor(2.0)) / torch.log(torch.tensor(3.0)),
            0.5, 0.5, 0.5,  # NULL, supported, reliable masses.
            2.0, 2.0, 1.0, 0.5 ** 0.5,
        ]).view(1, 1, 1, -1).expand(1, 1, self.horizon, -1)
        self.assertEqual(features.shape, (1, 1, self.horizon, self.environments + 8))
        self.assert_tensor_close(features, expected)
        self.assertFalse(features.requires_grad)

    def test_feature_broadcasting_matches_explicit_batch_channel_context(self):
        _, point, _, scale, context = self.inputs(batch=2, channels=2)
        shared_q = context["q"][:, 0]
        broadcast = self.head.build_features(point, scale, **dict(context, q=shared_q))
        explicit = dict(context)
        explicit["reliability"] = context["reliability"][None, None].expand(2, 2, -1, -1)
        explicit["support"] = context["support"][None, None].expand(2, 2, -1)
        full = self.head.build_features(point, scale, **explicit)
        self.assertTrue(torch.equal(broadcast, full))

    def test_environment_and_variation_modes_select_disjoint_features(self):
        full = self.head.build_features(self.point, self.scale, **self.context)
        split = self.environments + 4
        environment = self.make_head("environment").build_features(
            self.point, self.scale, **self.context)
        variation = self.make_head("variation").build_features(
            self.point, self.scale, **self.context)
        self.assertTrue(torch.equal(environment[..., :split], full[..., :split]))
        self.assertTrue(torch.equal(environment[..., split:], torch.zeros_like(full[..., split:])))
        self.assertTrue(torch.equal(variation[..., :split], torch.zeros_like(full[..., :split])))
        self.assertTrue(torch.equal(variation[..., split:], full[..., split:]))
        self.assertTrue(torch.equal(environment + variation, full))

    def test_null_router_is_finite_and_has_no_expert_contribution(self):
        context = dict(self.context, q=torch.zeros_like(self.context["q"]))
        features = self.head.build_features(self.point, self.scale, **context)
        self.assertTrue(torch.isfinite(features).all())
        self.assertTrue(torch.equal(features[..., self.environments + 1],
                                    torch.ones(1, 1, self.horizon)))
        for index in (self.environments, self.environments + 2,
                      self.environments + 3, self.environments + 6,
                      self.environments + 7):
            self.assertTrue(torch.equal(features[..., index], torch.zeros(1, 1, self.horizon)))
        loss, _ = self.head.training_loss(
            self.condition, self.point, self.truth, self.scale, **context)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(self.sample(q=context["q"])["y_samples"]).all())

    def test_zero_support_ignores_unsupported_expert_values(self):
        original = self.head.build_features(self.point, self.scale, **self.context)
        modified_experts = self.context["expert_corrections"].clone()
        modified_experts[:, :, 0] = 10000.0
        modified = self.head.build_features(
            self.point, self.scale,
            **dict(self.context, expert_corrections=modified_experts))
        self.assertTrue(torch.equal(original, modified))
        unsupported = self.head.build_features(
            self.point, self.scale,
            **dict(self.context, support=torch.zeros(self.environments)))
        for index in (self.environments + 2, self.environments + 3,
                      self.environments + 6, self.environments + 7):
            self.assertTrue(torch.equal(unsupported[..., index], torch.zeros(1, 1, self.horizon)))

    def test_half_precision_null_and_unsupported_features_remain_finite(self):
        for dtype in (torch.float16, torch.bfloat16):
            for zero_field in ("q", "support"):
                with self.subTest(dtype=dtype, zero_field=zero_field):
                    context = {name: value.to(dtype) for name, value in self.context.items()}
                    context[zero_field] = torch.zeros_like(context[zero_field])
                    features = self.head.build_features(
                        self.point.to(dtype), self.scale.to(dtype), **context)
                    self.assertEqual(features.dtype, torch.float32)
                    self.assertEqual(features.shape, (1, 1, self.horizon, self.environments + 8))
                    self.assertTrue(torch.isfinite(features).all())
                    self.assertTrue(torch.equal(features[..., -2:],
                                                torch.zeros(1, 1, self.horizon, 2)))

    def test_zero_reliability_ignores_experts_at_that_horizon(self):
        reliability = self.context["reliability"].clone()
        reliability[:, -1] = 0
        features = self.head.build_features(
            self.point, self.scale, **dict(self.context, reliability=reliability))
        for index in (self.environments + 3, self.environments + 6,
                      self.environments + 7):
            self.assertEqual(features[0, 0, -1, index].item(), 0.0)

    def test_gradients_reach_flow_and_adapter_but_no_upstream_inputs(self):
        upstream = {
            "condition": self.condition.clone().requires_grad_(),
            "point": self.point.clone().requires_grad_(),
            "truth": self.truth.clone().requires_grad_(),
            "scale": self.scale.clone().requires_grad_(),
        }
        context = {name: value.clone().requires_grad_()
                   for name, value in self.context.items()}
        loss, diagnostics = self.head.training_loss(
            upstream["condition"], upstream["point"], upstream["truth"],
            upstream["scale"], **context)
        loss.backward()
        for name, value in dict(upstream, **context).items():
            with self.subTest(upstream=name):
                self.assertIsNone(value.grad)
        for name, module in (("flow", self.head.flow),
                             ("adapter", self.head.condition_adapter)):
            gradients = [parameter.grad for parameter in module.parameters()
                         if parameter.grad is not None]
            with self.subTest(trainable=name):
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
                self.assertGreater(sum(gradient.abs().sum().item() for gradient in gradients), 0.0)
        self.assertTrue(all(not value.requires_grad for value in diagnostics.values()))

    def test_two_optimizer_steps_activate_feature_conditioning(self):
        optimizer = torch.optim.Adam(self.head.parameters(), lr=0.02)
        initial = self.head.condition(self.condition, self.point, self.scale, **self.context)
        for _ in range(2):
            optimizer.zero_grad()
            loss, _ = self.head.training_loss(
                self.condition, self.point, self.truth, self.scale, **self.context)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            optimizer.step()
        internal_gradient = self.head.condition_adapter.net[1].weight.grad
        self.assertIsNotNone(internal_gradient)
        self.assertGreater(internal_gradient.abs().sum().item(), 0.0)
        trained = self.head.condition(self.condition, self.point, self.scale, **self.context)
        changed = self.head.condition(
            self.condition, self.point, self.scale,
            **dict(self.context, q=torch.tensor([[[0.0, 0.0, 1.0]]]),
                   invariant_prediction=self.point + 3.0))
        self.assertFalse(torch.equal(initial, trained))
        self.assertFalse(torch.equal(trained, changed))

    def test_optimizer_does_not_change_point_model_parameters_or_prediction(self):
        point_model = nn.Linear(3, self.horizon)
        history = torch.randn(1, 3)
        original_parameters = [parameter.detach().clone() for parameter in point_model.parameters()]
        original_prediction = point_model(history).detach().unsqueeze(-1)
        optimizer = torch.optim.Adam(
            list(self.head.parameters()) + list(point_model.parameters()), lr=0.01)
        for _ in range(2):
            optimizer.zero_grad()
            point = point_model(history).unsqueeze(-1)
            loss, _ = self.head.training_loss(
                self.condition, point, self.truth, self.scale, **self.context)
            loss.backward()
            self.assertTrue(all(parameter.grad is None for parameter in point_model.parameters()))
            optimizer.step()
        for actual, expected in zip(point_model.parameters(), original_parameters):
            self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(point_model(history).detach().unsqueeze(-1), original_prediction))

    def test_seeded_samples_and_intervals_preserve_nondivisible_horizon(self):
        first = self.sample()
        second = self.sample()
        different = self.sample(seed=108)
        self.assertEqual(first["y_samples"].shape, (1, 5, self.horizon, 1))
        self.assertEqual(first["residual_samples"].shape, (1, 5, 1, self.horizon))
        self.assertTrue(torch.equal(first["y_samples"], second["y_samples"]))
        self.assertFalse(torch.equal(first["y_samples"], different["y_samples"]))
        self.assertFalse(torch.equal(first["y_samples"][:, 0], first["y_samples"][:, 1]))
        self.assertTrue(torch.equal(first["point_prediction"], self.point))
        for key in ("point_prediction", "y_mean", "y_median", "lower_95", "upper_95"):
            self.assertEqual(first[key].shape, self.point.shape)
            self.assertTrue(torch.isfinite(first[key]).all())
            self.assertFalse(first[key].requires_grad)
        self.assertTrue(torch.equal(first["lower_95"], torch.quantile(first["y_samples"], .025, dim=1)))
        self.assertTrue(torch.equal(first["upper_95"], torch.quantile(first["y_samples"], .975, dim=1)))
        self.assertTrue((first["lower_95"] <= first["upper_95"]).all())

    def test_single_sample_and_multiple_channels_are_supported(self):
        condition, point, _, scale, context = self.inputs(batch=2, channels=2)
        result = self.head.sample(condition, point, scale, 1,
                                  torch.Generator().manual_seed(9),
                                  chunk_size=1, steps=1, **context)
        self.assertEqual(result["y_samples"].shape, (2, 1, self.horizon, 2))
        self.assertTrue(torch.equal(result["lower_95"], result["y_samples"][:, 0]))
        self.assertTrue(torch.equal(result["upper_95"], result["y_samples"][:, 0]))

    def test_global_units_rescale_preserves_flow_and_restores_data_space_metrics(self):
        factor = 4.0
        scaled_context = dict(
            self.context,
            invariant_prediction=self.context["invariant_prediction"] * factor,
            expert_corrections=self.context["expert_corrections"] * factor)
        with torch.no_grad():
            self.head.condition_adapter.net[-1].weight.normal_(std=0.05)
        original_features = self.head.build_features(self.point, self.scale, **self.context)
        scaled_features = self.head.build_features(
            self.point * factor, self.scale * factor, **scaled_context)
        self.assertTrue(torch.equal(original_features, scaled_features))
        torch.manual_seed(114)
        original_loss, original_diagnostics = self.head.training_loss(
            self.condition, self.point, self.truth, self.scale, **self.context)
        torch.manual_seed(114)
        scaled_loss, scaled_diagnostics = self.head.training_loss(
            self.condition, self.point * factor, self.truth * factor,
            self.scale * factor, **scaled_context)
        self.assertTrue(torch.equal(original_loss, scaled_loss))
        mse = (self.point - self.truth).square().mean()
        mae = (self.point - self.truth).abs().mean()
        self.assertTrue(torch.equal(original_diagnostics["point_MSE_data_space"], mse))
        self.assertTrue(torch.equal(original_diagnostics["point_MAE_data_space"], mae))
        self.assertTrue(torch.equal(scaled_diagnostics["point_MSE_data_space"], mse * factor ** 2))
        self.assertTrue(torch.equal(scaled_diagnostics["point_MAE_data_space"], mae * factor))
        original = self.sample()
        scaled = self.head.sample(
            self.condition, self.point * factor, self.scale * factor, 5,
            torch.Generator().manual_seed(107), chunk_size=2, steps=2,
            **scaled_context)
        self.assertTrue(torch.equal(original["residual_samples"], scaled["residual_samples"]))
        for key in ("y_samples", "point_prediction", "lower_95", "upper_95"):
            with self.subTest(output=key):
                self.assertTrue(torch.equal(original[key] * factor, scaled[key]))

    def test_checkpoint_roundtrip_preserves_mode_config_and_outputs(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                head = self.make_head(mode, support_prior=7.25)
                head.set_theta_scale(torch.tensor([2.0, 3.0]))
                with torch.no_grad():
                    head.condition_adapter.net[-1].weight.normal_(std=0.05)
                stream = io.BytesIO()
                torch.save({"config": head.config(), "state_dict": head.state_dict()}, stream)
                stream.seek(0)
                saved = torch.load(stream, map_location="cpu")
                restored = SoftEnvironmentResidualFlow(**saved["config"])
                restored.load_state_dict(saved["state_dict"])
                self.assertEqual(restored.config(), head.config())
                self.assertEqual(restored.mode, mode)
                self.assertEqual(restored.support_prior, 7.25)
                self.assertTrue(torch.equal(restored.flow.theta_scale, head.flow.theta_scale))
                self.assertTrue(torch.equal(self.sample(restored)["y_samples"],
                                            self.sample(head)["y_samples"]))

    def test_invalid_context_shapes_and_probabilities_are_rejected(self):
        malformed = [
            ("q", torch.zeros(1, 1, 2)),
            ("q", torch.tensor([[[-0.1, 0.2, 0.3]]])),
            ("q", torch.tensor([[[0.8, 0.3, 0.1]]])),
            ("q", torch.tensor([[[1.1, 0.0, 0.0]]])),
            ("q", torch.tensor([[[float("nan"), 0.0, 0.0]]])),
            ("q", torch.tensor([[[float("inf"), 0.0, 0.0]]])),
            ("invariant_prediction", torch.zeros(1, self.horizon - 1, 1)),
            ("invariant_prediction", torch.full_like(self.point, float("nan"))),
            ("expert_corrections", torch.zeros(1, 1, 2, self.horizon)),
            ("expert_corrections", torch.full_like(self.context["expert_corrections"], float("inf"))),
            ("reliability", torch.zeros(2, self.horizon)),
            ("reliability", torch.full((3, self.horizon), -0.1)),
            ("reliability", torch.full((3, self.horizon), 1.1)),
            ("reliability", torch.full((3, self.horizon), float("nan"))),
            ("support", torch.zeros(2)),
            ("support", torch.tensor([1.0, -1.0, 0.0])),
            ("support", torch.tensor([1.0, float("inf"), 0.0])),
        ]
        for name, value in malformed:
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError):
                    self.head.build_features(self.point, self.scale,
                                             **dict(self.context, **{name: value}))

    def test_invalid_point_scale_condition_and_truth_are_rejected(self):
        for scale in (torch.zeros_like(self.scale), -self.scale,
                      torch.full_like(self.scale, float("nan")),
                      torch.full_like(self.scale, float("inf")),
                      torch.ones(1, self.horizon, 1)):
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError):
                    self.head.build_features(self.point, scale, **self.context)
        for point in (self.point[:, :-1], torch.zeros(1, self.horizon, 1, dtype=torch.long),
                      torch.full_like(self.point, float("nan"))):
            with self.subTest(point=point):
                with self.assertRaises(ValueError):
                    self.head.build_features(point, self.scale, **self.context)
        for condition in (self.condition[:, :, :1],
                          torch.full_like(self.condition, float("inf"))):
            with self.subTest(condition=condition):
                with self.assertRaises(ValueError):
                    self.head.condition(condition, self.point, self.scale, **self.context)
        for truth in (self.truth[:, :-1], torch.full_like(self.truth, float("nan"))):
            with self.subTest(truth=truth):
                with self.assertRaises(ValueError):
                    self.head.training_loss(self.condition, self.point, truth,
                                             self.scale, **self.context)

    def test_invalid_configuration_and_sampling_counts_are_rejected(self):
        config = dict(dim=self.dim, pred_len=self.horizon,
                      patch_len=self.patch_len, environments=self.environments)
        for name, value in (("dim", 0), ("pred_len", 0), ("patch_len", 0),
                            ("environments", 0), ("mode", "unknown"),
                            ("support_prior", 0.0), ("support_prior", -1.0),
                            ("support_prior", float("inf")),
                            ("support_prior", float("nan"))):
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError):
                    SoftEnvironmentResidualFlow(**dict(config, **{name: value}))
        for name in ("num_samples", "chunk_size", "steps"):
            for value in (0, -1):
                with self.subTest(name=name, value=value):
                    kwargs = dict(num_samples=2, chunk_size=2, steps=2)
                    kwargs[name] = value
                    with self.assertRaises(ValueError):
                        self.head.sample(self.condition, self.point, self.scale,
                                         generator=torch.Generator().manual_seed(3),
                                         **kwargs, **self.context)

    def test_probability_bank_keeps_historical_defaults_and_accepts_opt_in(self):
        historical_names = (
            "affine_deterministic", "affine_gaussian", "affine_mdn", "affine_flow",
            "residual_gaussian", "residual_lowrank", "residual_flow", "legacy_full",
        )
        self.assertEqual(HEAD_NAMES, historical_names)
        default_bank = ProbabilityHeadBank(self.dim, self.horizon, self.patch_len)
        self.assertEqual(tuple(default_bank.heads), historical_names)
        bank = ProbabilityHeadBank(
            self.dim, self.horizon, self.patch_len,
            heads=("residual_flow", "residual_flow_softenv"),
            softenv_environments=self.environments, softenv_mode="variation")
        optional = bank.heads["residual_flow_softenv"]
        self.assertIsInstance(optional, SoftEnvironmentResidualFlow)
        self.assertEqual(optional.mode, "variation")
        condition = bank.condition(self.condition, self.point, self.scale)
        losses = bank.training_losses(condition, self.condition, self.point,
                                      self.truth, self.scale,
                                      environment_context=self.context)
        self.assertEqual(set(losses), {"residual_flow", "residual_flow_softenv"})
        for loss, diagnostics in losses.values():
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(diagnostics)
        result = bank.sample_head(
            "residual_flow_softenv", condition, self.condition, self.point,
            self.scale, 3, torch.Generator().manual_seed(5),
            chunk_size=2, steps=1, environment_context=self.context)
        self.assertEqual(result["y_samples"].shape, (1, 3, self.horizon, 1))
        self.assertTrue(torch.equal(result["point_prediction"], self.point))
        self.assertTrue(torch.equal(result["y_inv"], self.point))
        self.assertEqual(result["lower_95"].shape, self.point.shape)

    def test_probability_bank_requires_context_only_for_optional_head(self):
        bank = ProbabilityHeadBank(self.dim, self.horizon, self.patch_len,
                                   heads=("residual_flow_softenv",))
        with self.assertRaises(ValueError):
            bank.training_losses(self.condition, self.condition, self.point,
                                 self.truth, self.scale)
        with self.assertRaises(ValueError):
            bank.sample_head("residual_flow_softenv", self.condition, self.condition,
                             self.point, self.scale, 2, torch.Generator().manual_seed(4))
        legacy_bank = ProbabilityHeadBank(self.dim, self.horizon, self.patch_len,
                                          heads=("residual_flow",))
        losses = legacy_bank.training_losses(self.condition, self.condition,
                                             self.point, self.truth, self.scale)
        self.assertTrue(torch.isfinite(losses["residual_flow"][0]))
        result = legacy_bank.sample_head(
            "residual_flow", self.condition, self.condition, self.point, self.scale,
            2, torch.Generator().manual_seed(4), steps=1)
        self.assertEqual(result["y_samples"].shape, (1, 2, self.horizon, 1))

    def test_probability_bank_trains_encoder_without_upstream_gradients(self):
        bank = ProbabilityHeadBank(self.dim, self.horizon, self.patch_len,
                                   heads=("residual_flow_softenv",))
        future = self.condition.clone().requires_grad_()
        point = self.point.clone().requires_grad_()
        scale = self.scale.clone().requires_grad_()
        truth = self.truth.clone().requires_grad_()
        condition = bank.condition(future, point, scale)
        condition.retain_grad()
        loss, _ = bank.training_losses(
            condition, future, point, truth, scale,
            environment_context=self.context)["residual_flow_softenv"]
        loss.backward()
        for name, value in (("future", future), ("condition", condition),
                            ("point", point), ("scale", scale), ("truth", truth)):
            with self.subTest(upstream=name):
                self.assertIsNone(value.grad)
        encoder_gradients = [parameter.grad for parameter in bank.condition_encoder.parameters()
                             if parameter.grad is not None]
        self.assertTrue(encoder_gradients)
        self.assertTrue(all(torch.isfinite(value).all() for value in encoder_gradients))
        self.assertGreater(sum(value.abs().sum().item() for value in encoder_gradients), 0.0)

    def test_probability_bank_precomputed_condition_is_detached(self):
        bank = ProbabilityHeadBank(self.dim, self.horizon, self.patch_len,
                                   heads=("residual_flow_softenv",))
        future = self.condition.clone().requires_grad_()
        condition = bank.condition(future, self.point, self.scale)
        condition.retain_grad()
        loss, _ = bank.training_losses(
            condition, None, self.point, self.truth, self.scale,
            environment_context=self.context)["residual_flow_softenv"]
        loss.backward()
        self.assertIsNone(condition.grad)
        self.assertIsNone(future.grad)
        self.assertTrue(all(parameter.grad is None
                            for parameter in bank.condition_encoder.parameters()))
        self.assertTrue(any(parameter.grad is not None
                            for parameter in bank.heads["residual_flow_softenv"].parameters()))
        sampled = bank.sample_head(
            "residual_flow_softenv", condition, None, self.point, self.scale,
            2, torch.Generator().manual_seed(4), steps=1,
            environment_context=self.context)
        self.assertEqual(sampled["y_samples"].shape, (1, 2, self.horizon, 1))


if __name__ == "__main__":
    unittest.main()
