"""CPU contracts for convex environment-guided Flow; no model fitting."""
import unittest

import numpy as np
import torch

from models.predictive_env.environment_guided import EnvironmentGuidedResidualFlow
from tools.fpem_guided_r3 import confidence_design_windows
from tools.fpem_identity_entropy_stages import SCHEMA
from tools.fpem_identity_probability import guided_flow_arrays


class ConvexGuidedFlowTest(unittest.TestCase):
    def test_temporal_prior_matches_sampling_and_is_not_trained(self):
        head = EnvironmentGuidedResidualFlow(4, 3, patch_len=2, time_correlation=.7)
        white_basis = torch.eye(3)
        colored_basis = head.initial_noise(white_basis)
        lags = torch.arange(3)
        torch.testing.assert_close(colored_basis.T @ colored_basis, .7 ** (lags - lags[:, None]).abs())
        self.assertNotIn("temporal_noise_factor", head.state_dict())
        self.assertEqual(head.config()["time_correlation"], .7)
        head.integrate = lambda residual, condition, steps: residual
        generator = torch.Generator().manual_seed(17)
        samples = head.sample(torch.zeros(1, 1, 2, 4), torch.zeros(1, 3, 1),
                              torch.ones(1, 1, 1), 10, generator)
        white = torch.randn(1, 10, 1, 3, generator=generator.manual_seed(17))
        torch.testing.assert_close(samples["residual_samples"], head.initial_noise(white))
        standard = EnvironmentGuidedResidualFlow(4, 3, patch_len=2)
        self.assertIs(standard.initial_noise(white), white)

    def test_convex_endpoints_and_mmd(self):
        flow = EnvironmentGuidedResidualFlow(4, 3, patch_len=2)
        generator = torch.Generator().manual_seed(13)
        condition = torch.randn(4, 2, 2, 4, generator=generator, requires_grad=True)
        point = torch.randn(4, 3, 2, generator=generator, requires_grad=True)
        truth = torch.randn(4, 3, 2, generator=generator, requires_grad=True)
        scale = torch.ones(4, 1, 2, requires_grad=True)
        q = torch.tensor([[.9,.1], [.75,.25], [.8,.2], [.1,.9]], requires_grad=True)
        config = dict(train_env_mass=q.detach().sum(0), train_size=4, mmd=.4, mmd_steps=1)
        torch.manual_seed(99)
        additive, additive_terms = flow.training_loss(condition,point,truth,scale,q,balance=.6,**config)
        torch.testing.assert_close(additive, additive_terms["cfm"]+.6*additive_terms["environment_balanced_cfm"]
                                   +.4*additive_terms["environment_mmd"])
        for lam in (0.,.6,1.):
            torch.manual_seed(99)
            value, terms = flow.training_loss(condition,point,truth,scale,q,
                                             balance=lam,objective="convex",**config)
            for name, term in terms.items():
                torch.testing.assert_close(term,additive_terms[name])
            expected=(1-lam)*terms["cfm"]+lam*terms["environment_balanced_cfm"]+.4*terms["environment_mmd"]
            torch.testing.assert_close(value,expected)
        value.backward()
        self.assertTrue(any(p.grad is not None for p in flow.parameters()))
        self.assertTrue(all(t.grad is None for t in (condition, point, truth, scale, q)))
        for options in ({"balance":-1.}, {"balance":1.01}, {"balance":float("nan")}, {"distill":.1}):
            with self.assertRaisesRegex(ValueError,"convex CFM"):
                flow.training_loss(condition,point,truth,scale,q,objective="convex",**config,**options)

    def test_confidence_conditions_use_history_only(self):
        n,c,t=2,2,3
        bundle={"schema":SCHEMA,"variant":"A0","A0_sha256":"dummy","channels":c,
                "components":{},"provenance":{"r3_training":"environment_confidence"}}
        record={"a0":np.ones((n*c,t),np.float32),"key":np.zeros((n*c,64),np.float32),
                "shift":np.zeros((n*c,1),np.float32),"ratio":np.ones((n*c,1),np.float32),
                "y":np.full((n*c,t),2.,np.float32),
                "channel":np.tile(np.arange(c),n),"start":np.repeat(np.arange(n),c),
                "factor_history":np.arange(n*3,dtype=np.float32).reshape(n,3),
                "history_exog":np.arange(n*2,dtype=np.float32).reshape(n,2)}
        standard={"mean":np.zeros(c,np.float32),"scale":np.ones(c,np.float32)}
        arrays,_=guided_flow_arrays(record,bundle,"dummy",standard,standard,c,2,"cpu")
        self.assertEqual(arrays["condition"].shape,(n,c,2,18))
        _, expected = confidence_design_windows(record, np.arange(n), c, 2)
        np.testing.assert_array_equal(arrays["condition"],
                                      np.broadcast_to(expected.reshape(n,c,1,-1),(n,c,2,18)))
        counterfactual=dict(record,y=record["y"]+99,q=np.full((n,2),.5),factors=np.ones((n,5)))
        altered,_=guided_flow_arrays(counterfactual,bundle,"dummy",standard,standard,c,2,"cpu")
        np.testing.assert_array_equal(arrays["condition"],altered["condition"])
        np.testing.assert_array_equal(arrays["point"],altered["point"])
        self.assertFalse({"q","factors"} & arrays.keys())


if __name__ == "__main__":
    unittest.main()
