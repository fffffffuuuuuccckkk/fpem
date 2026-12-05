"""Strict export and one-bank checks for the mixture Flow runner."""

import gc
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import run_fpem_soft_environment_flow as runner


class EnvironmentMixtureRunnerTests(unittest.TestCase):
    @staticmethod
    def close_splits(splits):
        for split in splits.values():
            for array in split.arrays.values():
                if isinstance(array, np.memmap):
                    array._mmap.close()
        gc.collect()

    def make_export(self, root, q_kind="sample"):
        dimensions = dict(pred_len=2, channels=2, dim=4,
                          environments=2, patch_len=2)
        model_id = runner.POINT_MODEL_IDS["environment_mixture"]
        schema = dict(model_id=model_id, prediction_units="dataset_standardized",
                      dimensions=dimensions,
                      expert_semantics="additive_correction_in_prediction_units",
                      scale_semantics="positive_history_scale_in_prediction_units")
        schema_path = root / "schema.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")

        def components(name, cutoff):
            values = {}
            for component in runner.COMPONENTS:
                path = root / "upstream" / (name + "_" + component + ".bin")
                path.parent.mkdir(exist_ok=True)
                path.write_bytes((name + component).encode())
                values[component] = dict(
                    artifact=str(path.relative_to(root)).replace("\\", "/"),
                    sha256=runner.sha256_file(path), fit_end=cutoff,
                    selection_end=cutoff, selection_data="train_prefix")
            return values

        train_components = components("train", 5)
        frozen_components = components("frozen", 15)
        top = dict(format_version=1, prediction_units="dataset_standardized",
                   training_protocol="whole_point_system_forward_oof",
                   q_source="history_router", condition_source="history_only",
                   scale_source="history_only", oof_scope=list(runner.COMPONENTS),
                   optional_arrays=[], point_system=dict(
                       model_id=model_id, schema_path="schema.json",
                       schema_sha256=runner.sha256_file(schema_path),
                       frozen_system_sha256=runner.system_digest(frozen_components)))
        (root / "manifest.json").write_text(json.dumps(top), encoding="utf-8")
        base_q = np.array([[0.8, 0.2], [0.3, 0.7]], dtype=np.float32)
        for name, start, cutoff, fold_id, components in (
                ("train", 10, 5, 0, train_components),
                ("val", 20, 15, 1, frozen_components),
                ("test", 30, 15, 1, frozen_components)):
            folder = root / name
            folder.mkdir()
            q = base_q.copy()
            if q_kind in ("broadcast", "different"):
                q = np.repeat(q[:, None], 2, axis=1)
                if q_kind == "different":
                    q[0, 1] = [0.1, 0.9]
            elif q_kind == "null":
                q[0] = [0.4, 0.4]
            arrays = dict(
                condition=np.zeros((2, 2, 1, 4), np.float32),
                point=np.zeros((2, 2, 2), np.float32),
                invariant=np.zeros((2, 2, 2), np.float32),
                truth=np.ones((2, 2, 2), np.float32),
                scale=np.ones((2, 1, 2), np.float32), q=q,
                experts=np.zeros((2, 2, 2, 2), np.float32),
                sample_start=np.array([start, start + 2], np.int64),
                sample_end=np.array([start + 2, start + 4], np.int64),
                source_training_end=np.full(2, cutoff, np.int64),
                fold_id=np.full(2, fold_id, np.int64))
            hashes = {}
            for key, array in arrays.items():
                path = folder / (key + ".npy")
                np.save(path, array)
                hashes[path.name] = runner.sha256_file(path)
            manifest = dict(split=name, model_id=model_id,
                            schema_sha256=top["point_system"]["schema_sha256"],
                            prediction_units="dataset_standardized",
                            q_source="history_router",
                            file_sha256=hashes,
                            bounds=dict(start=start, end=start + 4),
                            folds=[dict(id=fold_id, components=components,
                                        system_sha256=runner.system_digest(components))])
            (folder / "manifest.json").write_text(json.dumps(manifest),
                                                     encoding="utf-8")

    def test_new_model_id_sample_q_and_single_residual_bank(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_export(root)
            splits, dims, provenance = runner.load_exports(
                root, family="environment_mixture")
            self.assertEqual(dims["channels"], 2)
            stats = runner.mixture_train_statistics(splits["train"])
            self.assertEqual(stats["train_size"], 2)
            self.assertTrue(np.allclose(stats["train_environment_mass"], [1.1, 0.9]))
            output = root / "output"
            output.mkdir()
            reference = runner.write_mixture_residual_bank(
                splits["train"], output, provenance, stats)
            bank = Path(reference["path"])
            self.assertEqual(set(path.name for path in bank.iterdir()),
                             {"residual.npy", "q.npy", "sample_id.npy", "manifest.json"})
            self.assertTrue(np.array_equal(np.load(bank / "residual.npy"),
                                           np.ones((2, 2, 2))))
            self.assertTrue(np.array_equal(np.load(bank / "sample_id.npy"), [10, 12]))
            self.assertTrue(np.array_equal(np.load(bank / "q.npy"),
                                           splits["train"].arrays["q"]))
            with self.assertRaisesRegex(ValueError, "model_id"):
                runner.load_exports(root, family="softenv")
            self.close_splits(splits)

    def test_exact_broadcast_is_accepted_but_channel_difference_and_null_rejected(self):
        for kind in ("broadcast", "different", "null"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.make_export(root, kind)
                if kind == "broadcast":
                    splits, _, _ = runner.load_exports(root, family="environment_mixture")
                    q = runner.sample_level_q(splits["train"].arrays["q"])
                    self.assertEqual(q.shape, (2, 2))
                    del q
                    self.close_splits(splits)
                else:
                    with self.assertRaises(ValueError):
                        runner.load_exports(root, family="environment_mixture")
                    gc.collect()

    def test_full_runner_on_validated_fixture_writes_one_bank_and_diagnostic(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_export(root)
            output = root / "run"
            runner.main(["--input-dir", str(root), "--output-dir", str(output),
                         "--family", "environment_mixture", "--modes", "mixture",
                         "--epochs", "1", "--lrs", "0.001", "--batch-size", "2",
                         "--samples", "4", "--chunk-size", "2", "--steps", "1",
                         "--threads", "1", "--mixture-diagnostic-rows", "2",
                         "--mixture-diagnostic-samples", "2"])
            config = json.loads((output / "config.json").read_text(encoding="utf-8"))
            report = json.loads((output / "mixture" / "metrics.json").read_text(
                encoding="utf-8"))
            bank = json.loads((output / "train_residual_bank" / "manifest.json").read_text(
                encoding="utf-8"))
            self.assertEqual(config["residual_scale"], "identity_in_prediction_units")
            self.assertEqual(config["train_statistics"]["train_size"], 2)
            self.assertEqual(report["test_variance_diagnostic"]["rows"], 2)
            self.assertEqual(report["test"]["num_samples"], 8)
            self.assertEqual(report["test"]["samples_per_environment"], 4)
            self.assertEqual(report["test"]["CRPS_definition"], "weighted_empirical_distribution")
            self.assertAlmostEqual(report["test"]["uncertainty"]["total_variance_mean"],
                report["test"]["uncertainty"]["U_res_mean"]+report["test"]["uncertainty"]["between_variance_mean"],places=5)
            import csv
            with (output/"mixture"/"test_uncertainty.csv").open(newline="",encoding="utf-8") as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual([int(row["sample_id"]) for row in rows],[30,32])
            self.assertTrue(all(0<=float(row["U_env"])<=1 for row in rows))
            self.assertTrue(all(float(row["U_res"])>=0 for row in rows))
            self.assertTrue(report["checkpoint_reload"]["seeded_sample_reload_equal"])
            self.assertEqual(bank["residual_definition"], "truth_minus_frozen_point")
            self.assertEqual(bank["condition_copies"], 0)


if __name__ == "__main__":
    unittest.main()
