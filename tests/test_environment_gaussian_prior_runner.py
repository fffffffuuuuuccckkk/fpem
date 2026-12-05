"""External OOF runner contract for the TRAIN-fitted Gaussian-prior family."""

import gc
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tools import run_fpem_soft_environment_flow as runner


def valid_export(root):
    """Reuse the already strict OOF manifest fixture without test inheritance."""
    path = Path(__file__).with_name("test_environment_mixture_runner.py")
    spec = importlib.util.spec_from_file_location("mixture_manifest_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.EnvironmentMixtureRunnerTests().make_export(root)


def set_split_q(root, split, q):
    path = root / split / "q.npy"
    np.save(path, np.asarray(q, dtype=np.float32))
    manifest_path = root / split / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["file_sha256"]["q.npy"] = runner.sha256_file(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def new_args(output, *, input_dir=None, checkpoint=None, extra=()):
    source = (["--input-dir", str(input_dir)] if input_dir is not None
              else ["--smoke-test"])
    args = source + ["--output-dir", str(output), "--family",
                     "environment_gaussian_prior", "--modes", "gaussian_prior",
                     "--samples", "100", "--val-samples", "4",
                     "--epochs", "1", "--lrs", "0.001", "--batch-size", "2",
                     "--chunk-size", "4", "--steps", "1", "--threads", "1"]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    return args + list(extra)


class EnvironmentGaussianPriorRunnerTests(unittest.TestCase):
    def test_synthetic_test_has_100_equal_draws_and_no_interval_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "smoke"
            with patch("torch.quantile", side_effect=AssertionError("no quantile")), \
                 patch("numpy.quantile", side_effect=AssertionError("no quantile")), \
                 patch.object(runner, "distribution_scores",
                              side_effect=AssertionError("no interval evaluator")):
                runner.main(new_args(output, extra=("--save-samples",)))
            report = json.loads((output / "gaussian_prior" / "metrics.json").read_text())
            config = json.loads((output / "config.json").read_text())
            draws = np.load(output / "gaussian_prior" / "test_samples.npy", mmap_mode="r")
            self.assertEqual(draws.shape, (8, 100, 8, 2))
            self.assertEqual(report["test"]["num_samples"], 100)
            self.assertEqual(report["val"]["num_samples"], 4)
            self.assertEqual(config["test_samples"], 100)
            self.assertFalse(report["scientific_result"])
            for scope in (report, report["val"], report["test"], config):
                self.assertFalse(any(name in scope for name in
                    ("PICP_95", "MPIW_95", "WIS", "lower_95", "upper_95",
                     "interval_note", "coverage_per_horizon", "width_per_horizon")))
            del draws

    def test_validated_oof_low_zero_q_prior_and_report_only_no_refit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            valid_export(root)
            # A zero contribution for one row and a tiny positive contribution
            # for another are preserved; both environments have TRAIN support.
            set_split_q(root, "train", [[1., 0.], [1e-6, 1 - 1e-6]])
            set_split_q(root, "val", [[0., 1.], [0.001, 0.999]])
            set_split_q(root, "test", [[0., 1.], [1e-6, 1 - 1e-6]])
            output = root / "fit"
            with patch.object(runner, "fit_environment_gaussian_prior",
                              wraps=runner.fit_environment_gaussian_prior) as fit_once:
                runner.main(new_args(output, input_dir=root,
                                     extra=("--lrs", "0.001", "0.0005")))
            self.assertEqual(fit_once.call_count, 1)
            fit_once = None  # Mock call_args otherwise keeps Windows memmaps open.
            gc.collect()
            metadata = json.loads((output / "prior_metadata.json").read_text())
            report = json.loads((output / "gaussian_prior" / "metrics.json").read_text())
            self.assertEqual(metadata["fit_split"], "train")
            self.assertEqual(metadata["fit_passes"], 2)
            self.assertEqual(metadata["source_array_sha256"]["q.npy"],
                             runner.sha256_file(root / "train" / "q.npy"))
            self.assertAlmostEqual(metadata["train_environment_mass"][0],
                                   1.000001, places=5)
            self.assertEqual(report["test"]["num_samples"], 100)
            self.assertNotIn("PICP_95", report["test"])
            checkpoint = output / "gaussian_prior" / "best.pt"
            saved = runner.load_checkpoint(checkpoint)
            self.assertEqual(saved["prior_metadata"]["prior_buffer_sha256"],
                             runner.prior_buffer_sha256(saved["state_dict"]))
            tampered = dict(saved)
            tampered["state_dict"] = dict(saved["state_dict"])
            tampered["state_dict"]["prior_mean"] = (
                saved["state_dict"]["prior_mean"].clone() + 1)
            tampered_path = root / "tampered.pt"
            torch.save(tampered, tampered_path)
            with self.assertRaisesRegex(ValueError, "buffer hash mismatch"):
                runner.main(new_args(root / "tampered_report", input_dir=root,
                                     checkpoint=tampered_path))
            reported = root / "reported"
            with patch.object(runner, "fit_environment_gaussian_prior",
                              side_effect=AssertionError("report-only must not refit")):
                runner.main(new_args(reported, input_dir=root, checkpoint=checkpoint))
            self.assertEqual(json.loads((reported / "metrics.json").read_text())
                             ["test"]["num_samples"], 100)
            # Source changes are rejected before any report-only output is made.
            set_split_q(root, "train", [[0.9, 0.1], [0.1, 0.9]])
            with self.assertRaisesRegex(ValueError, "source|fingerprint"):
                runner.main(new_args(root / "mismatch", input_dir=root,
                                     checkpoint=checkpoint))

    def test_invalid_test_draw_count_and_zero_train_environment_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "exactly 100"):
                runner.main(new_args(root / "wrong_count", extra=("--samples", "99")))
            valid_export(root)
            set_split_q(root, "train", [[1., 0.], [1., 0.]])
            with self.assertRaisesRegex(ValueError, "zero-support TRAIN"):
                runner.main(new_args(root / "zero_support", input_dir=root))


if __name__ == "__main__":
    unittest.main()
