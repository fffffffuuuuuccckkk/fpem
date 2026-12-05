"""No fitting: test collision point replay and the unchanged Flow probability path."""
import unittest

import numpy as np
import torch

from models.predictive_env.eiil3_linear_correction import EnvironmentLinearCorrection
from models.predictive_env.identity_tensor_eiil import SampleHistoryRouter, router_checkpoint
from tools.fpem_identity_entropy_stages import IdentityEntropyPredictor, SCHEMA
from tools.run_fpem import parse_args
from tools.run_fpem_colab_short_probability import flow_arrays_identity, parse_args as short_args


class CollisionFlowIntegrationTest(unittest.TestCase):
    def test_cli_opt_in(self):
        base = ["--backbone", "iTransformer", "--dataset", "ETTm1", "--pred-len", "96",
                "--run-id", "collision_test"]
        self.assertEqual(parse_args(base).r3_weighting, "collision")
        self.assertEqual(parse_args(base).f03_scope, "full")
        self.assertEqual(parse_args(base + ["--point-protocol", "identity_entropy",
                                            "--r3-weighting", "collision"]).r3_weighting, "collision")
        short = short_args(["--output-dir", "unused", "--point-protocol", "identity_entropy",
                            "--r3-weighting", "collision"])
        self.assertEqual(short.r3_weighting, "collision")
        self.assertEqual(short.f03_scope,"full")
        self.assertEqual(short.flow_modes, ["gaussian_prior"])
        self.assertEqual(short.flow_test_samples, 100)
        short_concentration=short_args(["--output-dir","unused","--r3-weighting","concentration"])
        self.assertEqual(short_concentration.r3_weighting,"concentration")

    def test_flow_uses_original_q_and_collision_anchor(self):
        n, c, t = 2, 2, 3
        # Actual frozen router and linear correction: deliberately different experts.
        probability = torch.tensor([.6, .3, .1])
        router = SampleHistoryRouter()
        correction = EnvironmentLinearCorrection(t + 64 + 11, t, 3)
        with torch.no_grad():
            for p in router.parameters():
                p.zero_()
            router.network[-1].bias.copy_(probability.log())
            for k, expert in enumerate(correction.experts):
                expert.bias.fill_(k + 1.)
        bundle = {"schema": SCHEMA, "variant":"F03+R3", "A0_sha256":"test",
                  "channels":c, "r3_weighting":"collision", "components":{
                    "router":router_checkpoint(router), "r3":correction.state_dict(),
                    "head":{"weight":torch.eye(t), "bias":torch.zeros(t)}}}
        record = {"a0":np.ones((n*c,t),np.float32), "key":np.zeros((n*c,64),np.float32),
                  "design":np.ones((n*c,t),np.float32), "ratio":np.ones((n*c,1),np.float32),
                  "y":np.full((n*c,t),2.,np.float32), "shift":np.ones((n*c,1),np.float32),
                  "channel":np.tile(np.arange(c),n), "start":np.repeat(np.arange(n),c)}
        prefix = {"mean":np.array([1.,2.],np.float32),"scale":np.array([2.,3.],np.float32)}
        full = {"mean":np.array([3.,4.],np.float32),"scale":np.array([4.,1.],np.float32)}
        detail = IdentityEntropyPredictor(bundle,a0_sha256="test").details(record,experts=True)
        expected = (probability.square()*torch.arange(1.,4.)*correction.g.detach().tanh()).sum().item()
        np.testing.assert_allclose(detail["correction"], expected, atol=1e-6)
        arrays, info = flow_arrays_identity(record,bundle,"test",prefix,full,c,2,"cpu")
        np.testing.assert_allclose(arrays["q"],np.tile(probability.numpy(),(n,1)),atol=1e-6)
        np.testing.assert_allclose(arrays["correction_weights"],arrays["q"]**2,atol=1e-6)
        np.testing.assert_allclose(arrays["point"]-arrays["invariant"],
                                   np.broadcast_to(expected*prefix["scale"]/full["scale"],(n,t,c)),atol=1e-6)
        self.assertEqual(info["r3_weighting"],"collision")
        self.assertEqual(arrays["point"].shape,(n,t,c))

        concentrated={**bundle,"r3_weighting":"concentration"}
        arrays,info=flow_arrays_identity(record,concentrated,"test",prefix,full,c,2,"cpu")
        coef=(probability.square().sum()*3-1)/2
        np.testing.assert_allclose(arrays["q"],np.tile(probability.numpy(),(n,1)),atol=1e-6)
        np.testing.assert_allclose(arrays["correction_weights"],arrays["q"]*coef.item(),atol=1e-6)
        expected=(probability*coef*torch.arange(1.,4.)*correction.g.detach().tanh()).sum().item()
        np.testing.assert_allclose(arrays["point"]-arrays["invariant"],
                                   np.broadcast_to(expected*prefix["scale"]/full["scale"],(n,t,c)),atol=1e-6)
        self.assertEqual(info["r3_weighting"],"concentration")
        with torch.no_grad():
            router.network[-1].bias.zero_()
        uniform={**concentrated,"components":{**concentrated["components"],"router":router_checkpoint(router)}}
        arrays,info=flow_arrays_identity(record,uniform,"test",prefix,full,c,2,"cpu")
        np.testing.assert_allclose(arrays["q"],1/3,atol=1e-6)
        np.testing.assert_allclose(arrays["point"],arrays["invariant"],atol=1e-6)

    def test_flow_only_and_invariant_only_keep_router_without_r3(self):
        n,c,t=2,2,3
        router=SampleHistoryRouter()
        with torch.no_grad():
            for p in router.parameters(): p.zero_()
            router.network[-1].bias.copy_(torch.tensor([.6,.3,.1]).log())
        record={"a0":np.ones((n*c,t),np.float32),"key":np.zeros((n*c,64),np.float32),
                "f03":np.full((n*c,t),2.,np.float32),"shift":np.zeros((n*c,1),np.float32),
                "y":np.full((n*c,t),3.,np.float32),"start":np.repeat(np.arange(n),c),
                "channel":np.tile(np.arange(c),n)}
        scaler={"mean":np.zeros(c,np.float32),"scale":np.ones(c,np.float32)}
        for anchor in ("A0","F03"):
            components={"router":router_checkpoint(router)}
            if anchor=="F03": components["full_model"]={"unused_for_attached_record":torch.zeros(1)}
            bundle={"schema":SCHEMA,"variant":anchor,"A0_sha256":"test","channels":c,
                    "env_num":3,"r3_weighting":"collision","components":components}
            arrays,info=flow_arrays_identity(record,bundle,"test",scaler,scaler,c,2,"cpu")
            np.testing.assert_allclose(arrays["q"],np.tile([.6,.3,.1],(n,1)),atol=1e-6)
            np.testing.assert_array_equal(arrays["experts"],0.)
            np.testing.assert_allclose(arrays["point"],arrays["invariant"],atol=1e-6)
            np.testing.assert_allclose(arrays["point"],1. if anchor=="A0" else 2.)
            self.assertEqual(info["point_anchor"],anchor)


if __name__ == "__main__":
    unittest.main()
