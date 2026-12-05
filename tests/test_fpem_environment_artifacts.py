"""No real training: shared EIIL environments are immutable and configuration-bound."""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from models.predictive_env.identity_tensor_eiil import (
    IDENTITY_TENSOR_EIIL_PROTOCOL, IDENTITY_TENSOR_GRADIENT_TYPE,
    SampleHistoryRouter, router_checkpoint,
)
from utils.fpem_artifacts import ArtifactKey
from utils.fpem_environment_artifacts import (
    get_or_fit_environment, Q_FILENAME, ROUTER_FILENAME, META_FILENAME,
)


class EnvironmentArtifactsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "artifact_registry"
        self.key = ArtifactKey("PatchTST", "ETTm1", 12, False, 2021)
        self.ids = np.array([0, 4, 8], np.int64)
        self.signature = {"a0_sha256":"1"*64, "data_sha256":"2"*64,
            "dataset":"ETTm1", "seq_len":24, "pred_len":12, "channels":2, "env_num":3,
            "algorithm":IDENTITY_TENSOR_EIIL_PROTOCOL, "steps":5, "lr":.1,
            "balance_weight":1., "seed":2021,
            "router":{"epochs":3,"lr":.01,"batch_size":4,"hidden_dim":8,"seed":2021},
            "normalization":{"type":"TRAIN prefix", "scaler_sha256":"3"*64}}
        self.q = np.array([[.8,.1,.1],[.3,.3,.4],[.1,.8,.1]], dtype=np.float32)
        self.calls = 0

    def fit(self, cfg=None, ids=None):
        cfg = self.signature if cfg is None else cfg
        ids = self.ids if ids is None else ids
        self.calls += 1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg["router"]["seed"])
            router = SampleHistoryRouter(hidden_dim=cfg["router"]["hidden_dim"],
                                         env_num=cfg["env_num"])
        q = self.q[:len(ids)].copy()
        return q, router_checkpoint(router, cfg["router"]), {"fit_split":"train", "mass":q.mean(0)}

    def get(self, cfg=None, ids=None):
        cfg = self.signature if cfg is None else cfg
        ids = self.ids if ids is None else ids
        return get_or_fit_environment(self.root, self.key, cfg, ids,
                                      lambda: self.fit(cfg, ids))

    def test_exact_reuse_and_payload(self):
        q, router, info = self.get()
        self.assertFalse(info["reused"])
        folder = Path(info["artifact_dir"])
        self.assertEqual(folder.parent.relative_to(self.root).as_posix(),
                         "environments/ETTm1/pred_12/exog_off/patchtst/seed_2021")
        self.assertEqual(folder.name, info["config_sha256"])
        self.assertEqual({p.name for p in folder.iterdir()}, {Q_FILENAME, ROUTER_FILENAME, META_FILENAME})
        with np.load(folder / Q_FILENAME, allow_pickle=False) as saved:
            self.assertEqual(set(saved.files), {"sample_id", "q"})
            np.testing.assert_array_equal(saved["sample_id"], self.ids)
            np.testing.assert_array_equal(saved["q"], self.q)
        meta = json.loads((folder / META_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(meta["identity"]["signature"]["source_split"], "train")
        self.assertEqual(meta["identity"]["signature"]["gradient_type"], IDENTITY_TENSOR_GRADIENT_TYPE)
        self.assertEqual(info["q_sha256"], hashlib.sha256((folder / Q_FILENAME).read_bytes()).hexdigest())
        identical = dict(reversed(list(self.signature.items())))
        q2, router2, info2 = self.get(identical, self.ids.astype(np.int32))
        self.assertEqual(self.calls, 1)
        self.assertTrue(info2["reused"])
        np.testing.assert_array_equal(q, q2)
        for name, weight in router["state_dict"].items():
            self.assertTrue(torch.equal(weight, router2["state_dict"][name]))
        self.assertEqual(info2["router_sha256"], info["router_sha256"])

    def test_every_changed_identity_refits(self):
        _, _, initial = self.get()
        changed = []
        for name, value in (("a0_sha256","4"*64), ("data_sha256","5"*64), ("seq_len",32),
                            ("balance_weight",0.), ("lr",.2), ("steps",8), ("seed",1)):
            config = copy.deepcopy(self.signature)
            config[name] = value
            changed.append(self.get(config)[2])
        config = copy.deepcopy(self.signature)
        config["router"]["seed"] = 88
        _, router_new, info = self.get(config)
        changed.append(info)
        _, router_same, _ = self.get(config)
        for name, weight in router_new["state_dict"].items():
            self.assertTrue(torch.equal(weight, router_same["state_dict"][name]))
        changed.append(self.get(ids=np.array([0, 5, 9]))[2])
        paths = {a["artifact_dir"] for a in [initial,*changed]}
        self.assertEqual(len(paths), len(changed)+1)
        self.assertEqual(self.calls, len(changed)+1)
        self.assertTrue(all(Path(p).is_dir() for p in paths))

    def test_corrupted_files_and_ids_are_not_silently_refit(self):
        _, _, info = self.get()
        folder = Path(info["artifact_dir"])
        with (folder / ROUTER_FILENAME).open("ab") as out:
            out.write(b"changed")
        with self.assertRaisesRegex(ValueError,"checksum"):
            self.get()
        self.assertEqual(self.calls,1)
        cfg = copy.deepcopy(self.signature)
        cfg["steps"] = 42
        _, _, info = self.get(cfg)
        folder = Path(info["artifact_dir"])
        # Even a self-consistent file checksum cannot disguise wrong row alignment.
        np.savez_compressed(folder / Q_FILENAME, sample_id=self.ids+1, q=self.q)
        meta = json.loads((folder / META_FILENAME).read_text(encoding="utf-8"))
        meta["file_sha256"][Q_FILENAME] = hashlib.sha256((folder / Q_FILENAME).read_bytes()).hexdigest()
        (folder / META_FILENAME).write_text(json.dumps(meta),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"sample IDs"):
            self.get(cfg)
        self.assertEqual(self.calls,2)

    def test_nontrain_invalid_configuration_and_probabilities_rejected(self):
        cfg = copy.deepcopy(self.signature)
        cfg["source_split"] = "test"
        with self.assertRaisesRegex(ValueError,"TRAIN only"):
            self.get(cfg)
        with self.assertRaisesRegex(ValueError,"unique and ordered"):
            self.get(ids=np.array([1,1,2]))
        bad_q = self.q.copy(); bad_q[0] *= 3
        with self.assertRaisesRegex(ValueError,"normalized soft"):
            get_or_fit_environment(self.root, self.key, self.signature,self.ids,
                lambda:(bad_q,self.fit()[1],{}))
        self.assertEqual(list(self.root.rglob(META_FILENAME)), [])
        self.assertFalse(self.get()[2]["reused"])


if __name__ == "__main__":
    unittest.main()
