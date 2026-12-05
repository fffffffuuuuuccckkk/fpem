"""Tests that historical scale/bias EIIL cannot run as formal FPEM discovery."""
import unittest
from unittest.mock import patch

import torch

from models.predictive_env.eiil_environment import PredictiveConflictEnvironment


class LegacyEIILIsolationTest(unittest.TestCase):
    def test_old_discovery_requires_explicit_opt_in(self):
        with patch.dict("os.environ", {"FPEM_ALLOW_LEGACY_EIIL":"0"}):
            with self.assertRaisesRegex(RuntimeError, "identity_entropy"):
                PredictiveConflictEnvironment(4, 3)
            manager = PredictiveConflictEnvironment(4, 3, allow_legacy=True)
            self.assertEqual(manager._probe_gradients(torch.ones(4, 2, 3),
                                                       torch.zeros(4, 2, 3)).shape,
                             (4, 2))
        with patch.dict("os.environ", {"FPEM_ALLOW_LEGACY_EIIL":"1"}):
            self.assertEqual(PredictiveConflictEnvironment(4, 3).q.shape,(4, 3))

    def test_legacy_teacher_cache_loader_is_also_guarded(self):
        from tools.fpem_tslib_data import teacher_from_train
        with patch.dict("os.environ", {"FPEM_ALLOW_LEGACY_EIIL":"0"}):
            # Fail before attempting to read the old teacher cache.
            with self.assertRaisesRegex(RuntimeError, "identity_entropy"):
                teacher_from_train(None,None,None,None,source_q="unused.npz")


if __name__=="__main__":
    unittest.main()
