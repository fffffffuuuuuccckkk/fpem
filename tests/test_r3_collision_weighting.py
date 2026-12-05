"""Targeted algebra and bundle replay checks; no model fitting."""
from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.predictive_env.eiil3_linear_correction import EnvironmentLinearCorrection
from models.predictive_env.entropy_weighted_r3 import (
    collision_r3_loss, effective_correction_weights,
)
from models.predictive_env.identity_tensor_eiil import (
    SampleHistoryRouter, router_checkpoint,
)
from tools.fpem_identity_entropy_stages import IdentityEntropyPredictor


class CollisionR3Test(unittest.TestCase):
    def test_unnormalized_q_squared_fusion_and_plain_mse_gradient(self):
        q = torch.tensor([[.7,.2,.1],[1/3,1/3,1/3]],dtype=torch.float32,
                         requires_grad=True)
        candidates = torch.tensor([[[1.,2.],[3.,4.],[5.,6.]],
                                   [[2.,4.],[6.,8.],[10.,12.]]],dtype=torch.float32)
        weights = effective_correction_weights(q,"collision")
        torch.testing.assert_close(weights,q.detach().float().square())
        self.assertAlmostEqual(float(weights[0].sum()),.54,places=6)
        self.assertAlmostEqual(float(weights[1].sum()),1/3,places=6)
        fused = (weights.to(candidates.dtype)[...,None]*candidates).sum(1)
        correction = fused[:, :, None].detach().requires_grad_()
        anchor = torch.ones_like(correction).requires_grad_()
        truth = torch.zeros_like(correction).requires_grad_()
        loss,info = collision_r3_loss(correction,anchor,truth,q)
        expected = (anchor.detach()+correction.detach()-truth.detach()).square().mean()
        torch.testing.assert_close(loss,expected)
        self.assertNotIn("environment_entropy",info)
        self.assertAlmostEqual(float(info["collision_probability"]),
                               float(q.detach().square().sum(1).mean()),places=6)
        loss.backward()
        self.assertIsNone(anchor.grad)
        self.assertIsNone(truth.grad)
        self.assertIsNone(q.grad)
        torch.testing.assert_close(correction.grad,
                                   2*(anchor.detach()+correction.detach()-truth.detach())
                                   /correction.numel())
        with self.assertRaisesRegex(ValueError,"r3_weighting"):
            effective_correction_weights(q,"softmax_squared")

    def test_collision_bundle_replay_and_legacy_entropy_default(self):
        c,t,n = 2,3,4
        probability = torch.tensor([.7,.2,.1],dtype=torch.float32)
        router = SampleHistoryRouter(64,8,3)
        with torch.no_grad():
            for parameter in router.parameters():
                parameter.zero_()
            router.network[-1].bias.copy_(probability.log())
        r3 = EnvironmentLinearCorrection(t+75,t,3)
        with torch.no_grad():
            for e,expert in enumerate(r3.experts):
                expert.bias.fill_(e+1.)
            r3.g.fill_(1.)
        rng=np.random.RandomState(4)
        record={"a0":rng.randn(n*c,t).astype(np.float32),
                "key":rng.randn(n*c,64).astype(np.float32),
                "channel":np.tile(np.arange(c),n),
                "start":np.repeat(np.arange(n),c)}
        bundle={"schema":"fpem_identity_entropy_v1","variant":"R3",
                "channels":c,"A0_sha256":"fixed","r3_weighting":"collision",
                "components":{"router":router_checkpoint(router),"r3":r3.state_dict()},
                "provenance":{"r3_weighting":"collision"}}
        predictor=IdentityEntropyPredictor(bundle,a0_sha256="fixed")
        # Shannon entropy is a detached diagnostic only; collision fusion is q².
        out=predictor.details(record,experts=True)
        np.testing.assert_allclose(out["q"],
                                   np.broadcast_to(probability.numpy(),(n,3)),atol=1e-6)
        np.testing.assert_allclose(out["correction_weights"],out["q"]**2,atol=1e-7)
        expected=(np.repeat(out["correction_weights"],c,axis=0)[...,None]
                  *out["experts"]).sum(1)
        np.testing.assert_allclose(out["correction"],expected,atol=1e-7)
        np.testing.assert_allclose(out["point"],out["invariant"]+expected,atol=1e-7)
        np.testing.assert_allclose(out["collision_probability"],
                                   (out["q"]**2).sum(1),atol=1e-7)
        expected_entropy=-(out["q"]*np.log(out["q"])).sum(1)/np.log(out["q"].shape[1])
        np.testing.assert_allclose(out["environment_entropy"],expected_entropy,atol=1e-7)
        np.testing.assert_allclose(out["environment_confidence"],1.-expected_entropy,atol=1e-7)
        np.testing.assert_allclose(predictor.predict(record),out["point"],atol=1e-7)
        old_bundle=copy.deepcopy(bundle)
        del old_bundle["r3_weighting"]
        old_bundle["provenance"]={}
        legacy=IdentityEntropyPredictor(old_bundle,a0_sha256="fixed")
        old=legacy.details(record,experts=True)
        self.assertEqual(legacy.r3_weighting,"entropy")
        np.testing.assert_allclose(old["correction_weights"],old["q"],atol=1e-7)
        np.testing.assert_allclose(old["correction"],
            (np.repeat(old["q"],c,axis=0)[...,None]*old["experts"]).sum(1),atol=1e-7)
        self.assertIsNotNone(old["environment_entropy"])


if __name__ == "__main__":
    unittest.main()
