"""CPU checks for the opt-in TRAIN Gaussian starting distribution."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from models.predictive_env.environment_gaussian_prior_flow import (
    EnvironmentGaussianPriorFlow, fit_environment_gaussian_prior,
)


class EnvironmentGaussianPriorFlowTest(unittest.TestCase):
    def setUp(self):
        self.point = np.array([[[1.,2.],[3.,4.]], [[2.,1.],[4.,3.]],
                               [[0.,1.],[2.,3.]], [[3.,2.],[1.,0.]]])
        self.residual = np.array([[[0.,1.],[2.,3.]], [[1.,0.],[3.,2.]],
                                  [[-1.,2.],[1.,4.]], [[2.,-1.],[0.,1.]]])
        self.truth = self.point+self.residual
        self.q = np.array([[.8,.2],[.6,.4],[.25,.75],[.1,.9]])

    def prior(self, **kwargs):
        return fit_environment_gaussian_prior(
            self.point,self.truth,self.q,chunk_size=2,variance_floor=1e-5,**kwargs)

    def test_two_pass_stats_memmap_chunks_and_exact_broadcast(self):
        expected_mass = self.q.sum(0)
        expected_mean = np.stack([
            np.einsum("n,ntc->tc",self.q[:,e],self.residual)/(expected_mass[e]+1e-8)
            for e in range(2)])
        expected_var = np.stack([
            np.einsum("n,ntc->tc",self.q[:,e],(self.residual-expected_mean[e])**2)
            /(expected_mass[e]+1e-8) for e in range(2)]).clip(min=1e-5)
        fit = self.prior()
        np.testing.assert_allclose(fit["mass"],expected_mass,atol=1e-12)
        np.testing.assert_allclose(fit["mean"],expected_mean,atol=1e-12)
        np.testing.assert_allclose(fit["variance"],expected_var,atol=1e-12)
        self.assertEqual(fit["source_split"],"train")
        self.assertEqual(fit["train_size"],4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for name,value in (("point",self.point),("truth",self.truth),
                               ("q",np.repeat(self.q[:,None],2,axis=1))):
                np.save(path/(name+".npy"),value)
            arrays = {name:np.load(path/(name+".npy"),mmap_mode="r")
                      for name in ("point","truth","q")}
            try:
                streaming = fit_environment_gaussian_prior(
                    arrays,chunk_size=100,max_chunk_elements=4,
                    variance_floor=1e-5,prediction_units="physical")
            finally:
                for value in arrays.values():
                    value._mmap.close()
        self.assertEqual(streaming["chunk_size_effective"],1)
        self.assertEqual(streaming["prediction_units"],"physical")
        np.testing.assert_allclose(streaming["mean"],fit["mean"],atol=1e-12)
        np.testing.assert_allclose(streaming["variance"],fit["variance"],atol=1e-12)
        synthetic = self.prior(prediction_units="synthetic_arbitrary_units")
        synthetic_model = EnvironmentGaussianPriorFlow(
            4,2,2,patch_len=1,environments=2,
            prediction_units="synthetic_arbitrary_units")
        synthetic_model.set_prior(synthetic)
        self.assertEqual(synthetic_model.prior_metadata()["prediction_units"],
                         "synthetic_arbitrary_units")

    def test_train_guard_q_validation_and_zero_support_fail_closed(self):
        with self.assertRaisesRegex(ValueError,"TRAIN-only"):
            self.prior(source_split="val")
        with self.assertRaisesRegex(ValueError,"non-TRAIN"):
            fit_environment_gaussian_prior({"point":self.point,"truth":self.truth,
                                            "q":self.q,"split":"test"})
        with self.assertRaisesRegex(ValueError,"zero-support"):
            fit_environment_gaussian_prior(self.point,self.truth,
                                           np.tile([1.,0.],(4,1)))
        broken = np.repeat(self.q[:,None],2,axis=1)
        broken[1,1] = [.5,.5]
        with self.assertRaisesRegex(ValueError,"channel-broadcast"):
            fit_environment_gaussian_prior(self.point,self.truth,broken)
        with self.assertRaisesRegex(ValueError,"sum to one"):
            fit_environment_gaussian_prior(self.point,self.truth,self.q*2)

    def test_persistent_prior_strict_checkpoint_and_validation(self):
        prior = self.prior(prediction_units="physical")
        model = EnvironmentGaussianPriorFlow(
            4,2,2,patch_len=1,environments=2,prediction_units="physical")
        model.set_prior(prior)
        self.assertFalse(any(name.startswith("prior_") for name,_ in model.named_parameters()))
        self.assertTrue(all(name in model.state_dict() for name in (
            "prior_mean","prior_variance","prior_mass","prior_fitted","prior_eps")))
        self.assertEqual(model.prior_metadata()["prediction_units"],"physical")
        restored = EnvironmentGaussianPriorFlow(
            4,2,2,patch_len=1,environments=2,prediction_units="physical")
        restored.load_state_dict(model.state_dict(),strict=True)
        self.assertEqual(restored.prior_metadata(),model.prior_metadata())
        np.testing.assert_array_equal(restored.prior_mean.numpy(),model.prior_mean.numpy())
        wrong_units = EnvironmentGaussianPriorFlow(4,2,2,patch_len=1,environments=2)
        with self.assertRaisesRegex(ValueError,"prediction_units"):
            wrong_units.set_prior(prior)
        with self.assertRaisesRegex(ValueError,"prediction_units"):
            wrong_units.load_state_dict(model.state_dict(),strict=True)
        partial = dict(model.state_dict())
        del partial["prior_mean"]
        with self.assertRaises(RuntimeError):
            restored.load_state_dict(partial,strict=True)
        bad = copy.deepcopy(prior)
        bad["mean"] = bad["mean"][:1]
        with self.assertRaisesRegex(ValueError,"dimensions"):
            restored.set_prior(bad)
        bad = copy.deepcopy(prior)
        bad["prediction_units"] = "window_normalized"
        with self.assertRaisesRegex(ValueError,"prediction_units"):
            restored.set_prior(bad)

    def test_training_detaches_upstream_and_preserves_soft_balancing(self):
        model = EnvironmentGaussianPriorFlow(4,2,2,patch_len=1,environments=2)
        condition = torch.randn(2,2,2,4,requires_grad=True)
        point = torch.tensor(self.point[:2],dtype=torch.float32,requires_grad=True)
        truth = torch.tensor(self.truth[:2],dtype=torch.float32,requires_grad=True)
        q = torch.tensor(self.q[:2],dtype=torch.float32,requires_grad=True)
        scale = torch.ones(2,1,2,requires_grad=True)
        with self.assertRaisesRegex(RuntimeError,"must be fitted"):
            model.training_loss(condition,point,truth,scale,q,
                                train_env_mass=torch.tensor(self.q.sum(0)),train_size=4)
        prior = self.prior()
        model.set_prior(prior)
        loss,diagnostics = model.training_loss(
            condition,point,truth,scale,q,
            train_env_mass=torch.tensor(prior["mass"],dtype=torch.float32),
            train_size=4)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(bool(diagnostics["prior_fitted"]))
        loss.backward()
        self.assertTrue(any(parameter.grad is not None
                            for parameter in model.flow.parameters()))
        for upstream in (condition,point,truth,q,scale):
            self.assertIsNone(upstream.grad)
        for name,buffer in model.named_buffers():
            if name.startswith("prior_"):
                self.assertFalse(buffer.requires_grad)
        with self.assertRaisesRegex(ValueError,"exactly one"):
            model.training_loss(condition,point,truth,scale*2,q,
                                train_env_mass=torch.tensor(prior["mass"]),train_size=4)

    def test_total_categorical_samples_chunk_invariance_and_zero_velocity(self):
        model = EnvironmentGaussianPriorFlow(4,2,2,patch_len=1,environments=2)
        model.set_prior(self.prior())
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        condition = torch.zeros(2,2,2,4)
        point = torch.tensor(self.point[:2],dtype=torch.float32)
        q = torch.tensor([[.5,.5],[0.,1.]],dtype=torch.float32)
        scale = torch.ones(2,1,2)
        def draw(chunk):
            return model.sample(condition,point,scale,q,40,
                                torch.Generator().manual_seed(11),
                                chunk_size=chunk,steps=2)
        first,second = draw(1),draw(13)
        self.assertEqual(tuple(first["y_samples"].shape),(2,40,2,2))
        self.assertEqual(tuple(first["environment_indices"].shape),(2,40))
        self.assertEqual(tuple(first["residual_samples_full"].shape),(2,40,2,2))
        self.assertTrue(torch.equal(first["y_samples"],second["y_samples"]))
        self.assertTrue(torch.equal(first["environment_indices"],second["environment_indices"]))
        self.assertTrue(torch.all(first["environment_indices"][1] == 1))
        self.assertEqual(set(first["environment_indices"][0].tolist()),{0,1})
        self.assertFalse(any(name in first for name in
                             ("sample_weights","lower_95","upper_95","y_median","PICP_95")))
        rng = torch.Generator().manual_seed(11)
        indices = torch.multinomial(q,40,replacement=True,generator=rng)
        noise = torch.randn((2,40,2,2),generator=rng)
        mean,std = model._prior_parameters(point.dtype)
        expected_residual = mean[indices]+std[indices]*noise
        expected = point[:,None]+expected_residual.permute(0,1,3,2)
        torch.testing.assert_close(first["y_samples"],expected)
        with self.assertRaisesRegex(ValueError,"exactly one"):
            model.sample(condition,point,scale*1.1,q,1,
                         torch.Generator().manual_seed(2))


if __name__ == "__main__":
    unittest.main()
