"""Tiny offline checks for the full-A0 F03 point training/replay protocol."""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from models.predictive_env.eiil3_linear_correction import (
    EnvironmentLinearCorrection, correction_design,
)
from models.predictive_env.identity_tensor_eiil import (
    SampleHistoryRouter, load_history_router, route_history_router, router_checkpoint,
)
from tools.fpem_tslib_data import (
    A0Forecast, config_args, datasets_and_loaders, load_trusted_checkpoint,
)
from tools.run_fpem import main, parse_args, point_wrapper
from tools.run_fpem_dppm_g1_r3_full import history_key
from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry


class FullModelF03IntegrationTest(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.previous_threads)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        import pandas as pd
        t = np.arange(288)
        pd.DataFrame({"date": pd.date_range("2020-01-01", periods=len(t), freq="10min"),
                      "c1": np.sin(t / 9) + .002 * t,
                      "OT": np.cos(t / 7) + 2}).to_csv(self.root / "weather.csv", index=False)

    def settings(self, backbone="patchtst", exog=False):
        base = ["--backbone", backbone, "--dataset", "Weather", "--pred-len", "8",
                "--gpu", "-1", "--exog", "on" if exog else "off", "--env-num", "2",
                "--root-path", str(self.root), "--registry", str(self.root / "registry")]
        cli = parse_args(base + ["--run-id", "config_check"])
        key = ArtifactKey(backbone, "Weather", 8, exog, 2021)
        cfg = dict(backbone=backbone, dataset_name="Weather", pred_len=8, seq_len=24,
                   data_class="custom", root_path=str(self.root), data_path="weather.csv",
                   target="OT", freq="10min", seed=2021, enc_in=2, batch_size=8,
                   d_model=8, d_ff=16, n_heads=2, e_layers=1, dropout=0.,
                   modern_tcn_large_size=7, modern_tcn_small_size=3)
        return base, cli, key, cfg, config_args(cfg, key, cli)

    def test_formal_full_training_registry_reuse_and_exact_replay(self):
        base, cli, key, cfg, args = self.settings()
        self.assertEqual(cli.f03_scope, "full")
        self.assertEqual(cli.r3_weighting, "collision")
        self.assertEqual(parse_args(base + ["--run-id", "head_check", "--f03-scope", "head"]).f03_scope,
                         "head")
        torch.manual_seed(2021)
        a0_model = A0Forecast(args).eval().requires_grad_(False)
        a0_state = {k: v.clone() for k, v in a0_model.state_dict().items()}
        registry = ArtifactRegistry(self.root / "registry")
        a0 = registry.publish_a0(key, "a0_source", lambda path: torch.save(
            {"format": "fpem_tslib_a0_v1", "arm": "baseline", "model_config": cfg,
             "state_dict": a0_model.core.state_dict()}, path), make_preferred=True)
        a0_sha = hashlib.sha256(a0.checkpoint.read_bytes()).hexdigest()
        self.assertEqual(a0.sha256, a0_sha)
        settings = ["--epochs", "1", "--head-lrs", "0.0001", "--lambda-values", "0.01",
                    "--variation-lrs", "0.0001", "--router-epochs", "1", "--eiil-steps", "1",
                    "--train-stride", "4", "--val-stride", "3", "--feature-storage", "memory"]
        variants = ["--variants", "F03", "F03+R3", "R3"]
        main(base + ["--run-id", "full_source"] + variants + settings)
        names = ("F03", "F03+R3", "R3")
        directories = [registry.variant_dir(key, "full_source", name) for name in names]
        f03, pair, pure_r3 = [load_trusted_checkpoint(folder / "checkpoint.pt") for folder in directories]
        self.assertTrue(all(b["A0_sha256"] == a0_sha for b in (f03, pair, pure_r3)))
        self.assertEqual(hashlib.sha256(a0.checkpoint.read_bytes()).hexdigest(), a0_sha)
        saved_source = load_trusted_checkpoint(a0.checkpoint)["state_dict"]
        for k, old in a0_model.core.state_dict().items():
            torch.testing.assert_close(saved_source[k], old, rtol=0., atol=0.)
        self.assertIn("full_model", f03["components"])
        self.assertIn("full_model", pair["components"])
        self.assertNotIn("full_model", pure_r3["components"])
        self.assertNotIn("head", f03["components"])
        model_state = f03["components"]["full_model"]
        self.assertEqual(set(model_state), set(a0_state))
        self.assertTrue(any("head_linear" in name for name in model_state))
        self.assertTrue(any("encoder" in name for name in model_state))
        pair_state = pair["components"]["full_model"]
        for name in model_state:
            # F03 and F03+R3 use the same selected full model; R3 never modifies it.
            torch.testing.assert_close(model_state[name], pair_state[name], rtol=0., atol=0.)
        self.assertEqual(pair["provenance"]["R3_training_anchor"], "F03")
        self.assertEqual(pair["provenance"]["R3_inference_anchor"], "F03")
        self.assertEqual(pure_r3["provenance"]["R3_training_anchor"], "A0")

        first = json.loads((registry.experiment_dir(key, "full_source") / "metadata" /
                            "teacher_q.json").read_text(encoding="utf-8"))
        with patch("tools.fpem_identity_entropy_stages.teacher_from_record",
                   side_effect=AssertionError("full/head must share teacher")), \
             patch("models.predictive_env.identity_tensor_eiil.fit_history_router",
                   side_effect=AssertionError("full/head must share Router")):
            main(base + ["--run-id", "head_source", "--f03-scope", "head", "--variants", "F03"] + settings)
        second = json.loads((registry.experiment_dir(key, "head_source") / "metadata" /
                             "teacher_q.json").read_text(encoding="utf-8"))
        self.assertTrue(second["reused"])
        self.assertEqual(first["q_sha256"], second["q_sha256"])
        self.assertEqual(first["router_sha256"], second["router_sha256"])
        self.assertEqual(len(list((self.root / "registry" / "environments").rglob("router.pt"))), 1)
        head = load_trusted_checkpoint(registry.variant_dir(key, "head_source", "F03") / "checkpoint.pt")
        self.assertIn("head", head["components"])
        self.assertNotIn("full_model", head["components"])

        main(base + ["--run-id", "full_replay", "--mode", "test", "--source-run", "full_source"] + variants)
        whole_test, _, _ = datasets_and_loaders(args, "test")
        for name, source in zip(names, directories):
            replay = registry.variant_dir(key, "full_replay", name)
            np.testing.assert_allclose(np.load(source / "test" / "pred.npy"),
                                       np.load(replay / "test" / "pred.npy"), atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(np.load(source / "test" / "metrics.npy"),
                                       np.load(replay / "test" / "metrics.npy"), atol=1e-7, rtol=1e-6)
            self.assertEqual(len(np.load(source / "test" / "pred.npy")), len(whole_test))

    def test_whole_encoder_replay_and_r3_anchor_all_backbones(self):
        """Distinct synthetic full parameters isolate replay from VAL alpha=0."""
        for backbone in ("patchtst", "itransformer", "moderntcn"):
            for exog in (False, True):
                with self.subTest(backbone=backbone, exog=exog):
                    _, _, _, _, args = self.settings(backbone, exog)
                    torch.manual_seed(123)
                    model = A0Forecast(args).eval().requires_grad_(False)
                    full = copy.deepcopy(model)
                    with torch.no_grad():
                        # Change the encoder but NOT the linear forecast head.
                        for name, param in full.named_parameters():
                            if "head_linear" not in name and param.is_floating_point():
                                param.add_(.02 * torch.randn_like(param))
                    _, _, loader = datasets_and_loaders(args, "test")
                    x, _, mark, _ = next(iter(loader))
                    x, mark = x.float(), mark.float()
                    router_payload = router_checkpoint(SampleHistoryRouter(env_num=2))
                    expert = EnvironmentLinearCorrection(8 + 75, 8, 2).eval()
                    with torch.no_grad():
                        for layer in expert.experts:
                            layer.weight.normal_(0., .1)
                            layer.bias.normal_(0., .1)
                    f03 = dict(schema="fpem_identity_entropy_v1", variant="F03", channels=2,
                               env_num=2, A0_sha256="fixed", f03_scope="full", r3_weighting="collision",
                               components={"full_model": full.state_dict(), "router": router_payload})
                    combo = dict(f03, variant="F03+R3", components={**f03["components"], "r3": expert.state_dict()})
                    with torch.no_grad():
                        pure = model(x, mark)
                        invariant = full(x, mark)
                        self.assertGreater(float((invariant - pure).abs().max()), 1e-6)
                        b = len(x); c = 2
                        _, mean, _ = model.core.encode(x, exog=mark if model.exog_enabled else None)
                        # Recreate the actual expert input in the A0-centered coordinate system.
                        anchor = (invariant - mean).transpose(1, 2).reshape(b * c, 8)
                        key = history_key(x, 64).reshape(b * c, 64)
                        q = torch.from_numpy(route_history_router(load_history_router(router_payload),
                                                                 key.reshape(b, c, 64).numpy()))
                        features = torch.from_numpy(correction_design(anchor.numpy(), key.numpy()))
                        _, delta, _ = expert(features, q.square().repeat_interleave(c, dim=0))
                        expected_combo = invariant + delta.reshape(b, c, 8).transpose(1, 2)
                        y_inv = point_wrapper(model, f03, "fixed", x.device)(x, mark)
                        y_combo = point_wrapper(model, combo, "fixed", x.device)(x, mark)
                        torch.testing.assert_close(y_inv, invariant, atol=1e-5, rtol=1e-4)
                        torch.testing.assert_close(y_combo, expected_combo, atol=1e-5, rtol=1e-4)
                        torch.testing.assert_close(model(x, mark), pure, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
