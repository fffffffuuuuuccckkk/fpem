"""Focused contract tests for self-contained downstream ablation stages."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from models.predictive_env.eiil3_linear_correction import EnvironmentLinearCorrection
from models.predictive_env.eiil3_linear_correction import correction_design
from tools.fpem_ablation_stages import (
    BundlePredictor,
    bundle_from_result,
    predict_from_bundle,
    run_stages,
)


class AblationStageTest(unittest.TestCase):
    def test_a0_only_needs_no_head_teacher_design_key_or_train(self):
        val = {"a0": np.array([[1., 2.]], dtype=np.float32),
               "y": np.array([[2., 2.]], dtype=np.float32)}
        test = {"a0": np.array([[3., 4.]], dtype=np.float32),
                "y": np.array([[3., 5.]], dtype=np.float32)}
        with tempfile.TemporaryDirectory() as folder:
            result = run_stages(
                SimpleNamespace(output=Path(folder), full_train=False,
                                epochs=0, pilot_search=True),
                {"val": val, "test": test},
                {"A0_sha256": "frozen-a0-hash"}, None, None, ("A0",))
            self.assertEqual(tuple(result), ("A0",))
            self.assertEqual(result["A0"]["scores"]["val"]["mse"], .5)
            bundle = bundle_from_result("A0", result["A0"])
            np.testing.assert_allclose(
                predict_from_bundle(bundle, test, a0_sha256="frozen-a0-hash"),
                test["a0"])
            with self.assertRaisesRegex(ValueError, "A0 checkpoint SHA"):
                BundlePredictor(bundle, a0_sha256="wrong")

    def test_bundle_r3_then_head_reuses_loaded_components(self):
        a0 = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
        record = {"a0": a0, "design": a0.copy(),
                  "ratio": np.ones((2, 1), dtype=np.float32),
                  "key": np.zeros((2, 64), dtype=np.float32)}
        router = torch.nn.Sequential(
            torch.nn.Linear(64, 32), torch.nn.Tanh(), torch.nn.Linear(32, 3))
        features = correction_design(a0, record["key"])
        r3 = EnvironmentLinearCorrection(features.shape[1], 2)
        bundle = {
            "schema": "fpem_ablation_stage_v1", "variant": "R3+F03",
            "A0_sha256": "frozen-a0-hash",
            "components": {
                "router": router.state_dict(),
                "frozen_r3": r3.state_dict(),
                "head_after_r3": {"weight": torch.eye(2),
                                  "bias": torch.zeros(2)},
            },
        }
        predictor = BundlePredictor(bundle, a0_sha256="frozen-a0-hash")
        np.testing.assert_allclose(predictor.predict(record), a0, atol=1e-6)
        self.assertIsNotNone(predictor.correction_model)
        first_model = predictor.correction_model
        np.testing.assert_allclose(predictor.predict(record), a0, atol=1e-6)
        self.assertIs(first_model, predictor.correction_model)

    @patch.dict("os.environ", {"FPEM_ALLOW_LEGACY_EIIL":"1"})
    def test_shuffle_uses_pure_r3_then_frozen_reverse_head(self):
        a0 = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
        record = {"a0": a0, "y": a0 + 1., "design": a0.copy(),
                  "ratio": np.ones((2, 1), dtype=np.float32),
                  "key": np.zeros((2, 64), dtype=np.float32),
                  "start": np.array([0, 1])}
        data = {space: record for space in ("A", "val", "test")}
        q = {space: np.full((2, 3), 1 / 3, dtype=np.float32)
             for space in ("A", "B1", "B2", "C", "val", "test")}
        correction = {space: np.full_like(a0, .25)
                      for space in ("A", "val", "test")}
        head = {"weight": torch.eye(2), "bias": torch.zeros(2)}
        r3_info = {"checkpoint": "unused-r3.pt", "checkpoint_sha256": "r3",
                   "selected": {"lr": .001}}
        head_info = {"checkpoint": "unused-head.pt", "checkpoint_sha256": "head",
                     "selected": {"alpha": .5}}
        with tempfile.TemporaryDirectory() as folder:
            with patch("tools.fpem_ablation_stages._router", return_value=(
                q, {"checkpoint": "unused-router.pt", "router_sha256": "router",
                    "supervision_sha256": "shuffle"})) as router, patch(
                "tools.fpem_ablation_stages._fit_r3", return_value=(
                    {space: a0 + correction[space] for space in correction},
                    correction, r3_info)) as r3, patch(
                "tools.fpem_ablation_stages._fit_safe_head", return_value=(
                    {space: a0 + correction[space] for space in correction},
                    head, head_info)) as reverse:
                result = run_stages(
                    SimpleNamespace(output=Path(folder)), data,
                    {"A0_sha256": "frozen-a0-hash"}, head,
                    {"A": q["A"]}, ("shuffle",))
            self.assertEqual(tuple(result), ("shuffle",))
            self.assertEqual(router.call_args.args[4], "shuffled")
            np.testing.assert_allclose(r3.call_args.args[3]["A"], a0)
            self.assertIs(reverse.call_args.kwargs["fixed_correction"], correction)
            self.assertEqual(result["shuffle"]["provenance"]["architecture"],
                             "frozen_pure_R3_then_F03_same_as_main")


if __name__ == "__main__":
    unittest.main()
