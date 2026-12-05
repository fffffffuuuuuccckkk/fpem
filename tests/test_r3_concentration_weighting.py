"""Concentration fusion is parameter-free, preserves original q and has zero uniform correction."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.predictive_env.entropy_weighted_r3 import (effective_correction_weights,
    normalized_square_concentration,collision_r3_loss)
from models.predictive_env.eiil3_linear_correction import EnvironmentLinearCorrection
from models.predictive_env.identity_tensor_eiil import SampleHistoryRouter,router_checkpoint
from tools.fpem_identity_entropy_stages import IdentityEntropyPredictor,SCHEMA
from tools.run_fpem import parse_args
from tools.run_fpem_colab_short_probability import parse_args as short_args,flow_arrays_identity


class ConcentrationR3Test(unittest.TestCase):
    def test_formula_extremes_and_gradient(self):
        for k in (2,3,5,8):
            q=torch.full((2,k),1./k); q[1].zero_(); q[1,0]=1.
            c=normalized_square_concentration(q)
            self.assertEqual(c.tolist(),[0.,1.])
            weights=effective_correction_weights(q,"concentration")
            self.assertTrue(torch.equal(weights[0],torch.zeros_like(weights[0])))
            self.assertTrue(torch.equal(weights[1],q[1]))
        q=torch.tensor([[.6,.3,.1],[1/3,1/3,1/3]],requires_grad=True)
        weights=effective_correction_weights(q,"concentration")
        expected=(3*q.detach().square().sum(-1)-1)/2
        torch.testing.assert_close(weights.sum(1), expected,atol=1e-7,rtol=1e-6)
        delta=torch.randn(2,3,3,2,requires_grad=True)
        fused=(weights[:,:,None,None]*delta).sum(1)
        with patch("models.predictive_env.entropy_weighted_r3.normalized_environment_entropy",side_effect=AssertionError("Shannon is not the loss")):
            loss,_=collision_r3_loss(fused,torch.zeros_like(fused),torch.ones_like(fused),q)
        loss.backward()
        self.assertIsNone(q.grad)
        self.assertTrue(torch.equal(delta.grad[1],torch.zeros_like(delta.grad[1])))

    def test_replay_and_flow_anchor(self):
        probability=torch.tensor([.6,.3,.1]); n,c,t=2,2,3
        router=SampleHistoryRouter(); model=EnvironmentLinearCorrection(t+64+11,t,3)
        with torch.no_grad():
            for p in router.parameters(): p.zero_()
            router.network[-1].bias.copy_(probability.log())
            for j,expert in enumerate(model.experts): expert.bias.fill_(j+1.)
        bundle={"schema":SCHEMA,"variant":"R3","A0_sha256":"test","channels":c,
                "r3_weighting":"concentration","components":{"router":router_checkpoint(router),"r3":model.state_dict()}}
        record={"a0":np.ones((n*c,t),np.float32),"key":np.zeros((n*c,64),np.float32),
                "y":np.zeros((n*c,t),np.float32),"shift":np.zeros((n*c,1),np.float32),
                "start":np.repeat(np.arange(n),c),"channel":np.tile(np.arange(c),n)}
        details=IdentityEntropyPredictor(bundle,a0_sha256="test").details(record,experts=True)
        expected=(3*float(probability.square().sum())-1.)/2
        np.testing.assert_allclose(details["correction_weights"],details["q"]*expected,atol=1e-6)
        np.testing.assert_allclose(details["normalized_square_concentration"],expected,atol=1e-6)
        unit={"mean":np.zeros(c,np.float32),"scale":np.ones(c,np.float32)}
        arrays,_=flow_arrays_identity(record,bundle,"test",unit,unit,c,2,"cpu")
        np.testing.assert_allclose(arrays["q"].sum(1),1.,atol=1e-6)
        np.testing.assert_allclose(arrays["correction_weights"].sum(1),expected,atol=1e-6)
        # Exactly uniform history probabilities -> identically zero correction.
        with torch.no_grad(): router.network[-1].bias.zero_()
        bundle["components"]["router"]=router_checkpoint(router)
        np.testing.assert_array_equal(IdentityEntropyPredictor(bundle,a0_sha256="test").predict(record),record["a0"])

    def test_cli_default_and_option(self):
        base=["--backbone","PatchTST","--dataset","ETTh1","--pred-len","96","--run-id","test"]
        self.assertEqual(parse_args(base).r3_weighting,"collision")
        self.assertEqual(parse_args(base+["--r3-weighting","concentration"]).r3_weighting,"concentration")
        self.assertEqual(short_args(["--output-dir","unused","--r3-weighting","concentration"]).r3_weighting,"concentration")


if __name__=="__main__":
    unittest.main()
