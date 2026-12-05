"""Focused tests for registry paths, legacy lookup, and immutable publishing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ArtifactRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "artifact_registry"
        self.registry = ArtifactRegistry(self.root)
        self.key = ArtifactKey("iTransformer", "etth1", 96, True)

    def test_canonical_paths_match_existing_registry_hierarchy(self) -> None:
        self.assertEqual(self.key.backbone, "itransformer")
        self.assertEqual(self.key.dataset, "ETTh1")
        self.assertEqual(self.key.exog, "exog_on")
        self.assertEqual(ArtifactKey("PatchTST", "illness", 24, False).dataset, "ILI")
        self.assertEqual(
            self.registry.a0_dir(self.key, "run_1").relative_to(self.root).as_posix(),
            "A0/ETTh1/pred_96/exog_on/itransformer/seed_2021/run_1",
        )
        self.assertEqual(
            self.registry.variant_dir(self.key, "run_1", "f03+r3_forward").relative_to(self.root).as_posix(),
            "experiments/ETTh1/pred_96/exog_on/itransformer/seed_2021/run_1/F03+R3_forward",
        )
        with self.assertRaises(ValueError):
            self.registry.a0_dir(self.key, "../escape")
        with self.assertRaises(ValueError):
            ArtifactKey("unknown", "ETTh1", 96, False)

    def test_legacy_linux_absolute_index_resolves_against_local_root(self) -> None:
        checkpoint = self.registry.a0_dir(self.key, "old_run") / "checkpoint.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"old-a0")
        sha = digest(b"old-a0")
        linux = (
            "/data/OuXiaoyu/Time-Series-Library-FPEM/results/artifact_registry/"
            "A0/ETTh1/pred_96/exog_on/itransformer/seed_2021/old_run/checkpoint.pt"
        )
        record = {
            "kind": "A0", "backbone": "itransformer", "dataset": "ETTh1", "horizon": 96,
            "exog": "exog_on", "seed": 2021, "run": "old_run", "checkpoint": linux,
            "sha256": sha,
        }
        (checkpoint.parent / "provenance.json").write_text(json.dumps(record), encoding="utf-8")
        (self.root / "index.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
        (self.root / "by_sha256.json").write_text(json.dumps({sha: linux}), encoding="utf-8")
        self.assertEqual(self.registry.resolve_a0(self.key, sha256=sha).checkpoint, checkpoint)
        self.assertEqual(self.registry.localize(linux), checkpoint)
        self.assertEqual(self.registry.find_by_sha256(sha).checkpoint, checkpoint)
        checkpoint.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.registry.resolve_a0(self.key, run_id="old_run", sha256=sha)

    def test_publish_a0_and_variant_hash_dependencies_and_do_not_overwrite(self) -> None:
        a0 = self.registry.publish_a0(
            self.key, "new_a0", lambda path: path.write_bytes(b"new-a0"),
            metadata={"protocol": "TRAIN only"}, make_preferred=True,
        )
        self.assertEqual(a0.sha256, digest(b"new-a0"))
        self.assertEqual(self.registry.resolve_a0(self.key).sha256, a0.sha256)
        self.assertEqual(self.registry.resolve_a0(self.key, sha256=a0.sha256).checkpoint, a0.checkpoint)
        self.assertEqual(json.loads((self.root / "by_sha256.json").read_text())[a0.sha256], str(a0.checkpoint))
        with self.assertRaises(FileExistsError):
            self.registry.publish_a0(self.key, "new_a0", lambda path: path.write_bytes(b"overwrite"))
        self.assertEqual(a0.checkpoint.read_bytes(), b"new-a0")

        router = self.root / "router.pt"
        router.write_bytes(b"router")
        with self.assertRaises(ValueError):
            self.registry.publish_variant(
                self.key, "new_experiment", "F03", lambda path: path.write_bytes(b"bad"),
                a0_checkpoint=a0.checkpoint, a0_sha256=digest(b"wrong"),
            )
        variant = self.registry.publish_variant(
            self.key, "new_experiment", "F03", lambda path: path.write_bytes(b"f03-head"),
            a0_checkpoint=a0.checkpoint, a0_sha256=a0.sha256,
            dependencies={"router": router}, inference_ready=True,
            extra={"selection_split": "val", "scores": {"val": {"mse": 0.4}}},
        )
        self.assertEqual(variant.provenance["dependency_sha256"]["router"], digest(b"router"))
        self.assertEqual((variant.checkpoint.parent / "dependencies" / "A0.pt").read_bytes(), b"new-a0")
        self.assertEqual((variant.checkpoint.parent / "dependencies" / "router.pt").read_bytes(), b"router")
        self.assertEqual(
            self.registry.resolve_variant(self.key, "new_experiment", "f03", require_ready=True).sha256,
            digest(b"f03-head"),
        )
        router.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.registry.resolve_variant(self.key, "new_experiment", "F03", require_ready=True)


if __name__ == "__main__":
    unittest.main()
