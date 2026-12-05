"""CPU mathematical and history-only router contracts for full-output EIIL."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from models.predictive_env.identity_tensor_eiil import (
    DEFAULT_ENV_NUM,
    IDENTITY_TENSOR_EIIL_PROTOCOL,
    IDENTITY_TENSOR_GRADIENT_TYPE,
    IDENTITY_TENSOR_MASS_EPSILON,
    IdentityTensorEIIL,
    broadcast_sample_q,
    fit_history_router,
    fit_identity_tensor_teacher,
    identity_tensor_calibration,
    identity_tensor_gradient,
    identity_tensor_objective_and_logit_grad,
    load_history_router,
    reshape_flat_history_keys,
    route_history_router,
    router_checkpoint,
    soft_label_cross_entropy,
)


class IdentityTensorEIILTest(unittest.TestCase):
    def test_identity_calibration_and_complete_sample_gradient(self):
        p = torch.tensor([[[1., 3.], [2., -1.], [-2., 4.]],
                          [[2., -5.], [-1., 2.], [1., -3.]]], dtype=torch.float64,
                         requires_grad=True)
        y = torch.tensor([[[0., -2.], [-1., 4.], [3., 0.]],
                          [[1., 2.], [1., 0.], [5., -1.]]], dtype=torch.float64)
        B = identity_tensor_calibration(3, 2)
        self.assertEqual(tuple(B.shape), (3,2))
        torch.testing.assert_close(B, torch.ones_like(B), rtol=0., atol=0.)
        self.assertFalse(B.requires_grad)
        expected = torch.stack([
            torch.autograd.grad(((b*p_i.detach()-y_i).square()).mean(), b)[0]
            for p_i,y_i in zip(p,y)
            for b in (B.clone().requires_grad_(True),)])
        full = identity_tensor_gradient(p,y)
        self.assertEqual(tuple(full.shape), (2,3,2))
        self.assertFalse(full.requires_grad)
        torch.testing.assert_close(full,expected,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(full,2*(p.detach()-y)*p.detach()/6,rtol=0.,atol=0.)

    def test_soft_cross_entropy_has_kl_gradient(self):
        logits = torch.tensor([[.3, -.5, 1.2], [-.2, .4, .1]],
                              dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[.2, .3, .5], [.6, .1, .3]], dtype=torch.float64)
        ce = soft_label_cross_entropy(logits, target)
        kl = F.kl_div(F.log_softmax(logits, dim=-1), target,
                      reduction="batchmean")
        self.assertAlmostEqual(float(ce - kl),
                               float(-(target * target.log()).sum(-1).mean()), places=12)
        np.testing.assert_allclose(
            torch.autograd.grad(ce, logits, retain_graph=True)[0].numpy(),
            torch.autograd.grad(kl, logits)[0].numpy(), atol=1e-12)

    def test_exact_full_tensor_objective_and_analytic_gradient(self):
        rng = np.random.RandomState(7)
        p = torch.tensor(rng.normal(size=(5, 3, 2)), dtype=torch.float64)
        y = torch.tensor(rng.normal(size=(5, 3, 2)), dtype=torch.float64)
        logits = torch.tensor(rng.normal(size=(5, 3)), dtype=torch.float64,
                              requires_grad=True)
        q = logits.softmax(1)
        g = 2 * (p - y) * p / (3 * 2)
        means = torch.einsum("nk,ntc->ktc", q, g) / (q.sum(0)+IDENTITY_TENSOR_MASS_EPSILON)[:,None,None]
        balance = (q.mean(0) - 1 / 3).square().sum()
        objective = means.square().sum() - .7 * balance
        objective.backward()
        exact, gradient, info = identity_tensor_objective_and_logit_grad(
            p, y, logits.detach(), balance_weight=.7,
            chunk_size=2, max_chunk_elements=12)
        self.assertAlmostEqual(exact, float(objective.detach()), places=11)
        np.testing.assert_allclose(gradient.numpy(), logits.grad.numpy(),
                                   rtol=1e-10, atol=1e-11)
        self.assertEqual(info["chunk_size_effective"], 2)
        np.testing.assert_allclose(info["mean_gradient_norm_squared"],means.square().sum((1,2)).detach().numpy())

    def test_exact_gradient_even_when_environment_mass_is_tiny(self):
        rng = np.random.RandomState(19)
        p = torch.tensor(rng.normal(size=(5,3,2)),dtype=torch.float64)
        y = torch.tensor(rng.normal(size=(5,3,2)),dtype=torch.float64)
        logits = torch.tensor(rng.normal(size=(5,3)),dtype=torch.float64)
        logits[:,2] -= 31
        logits.requires_grad_()
        q = logits.softmax(1)
        self.assertLess(float(q[:,2].sum()), IDENTITY_TENSOR_MASS_EPSILON)
        g = identity_tensor_gradient(p,y)
        means = torch.einsum("nk,ntc->ktc",q,g)/(q.sum(0)+IDENTITY_TENSOR_MASS_EPSILON)[:,None,None]
        objective = means.square().sum()-.7*(q.mean(0)-1/3).square().sum()
        grad = torch.autograd.grad(objective,logits)[0]
        value, exact, _ = identity_tensor_objective_and_logit_grad(p,y,logits,balance_weight=.7,chunk_size=2)
        self.assertAlmostEqual(value,float(objective.detach()),places=11)
        torch.testing.assert_close(exact,grad,rtol=1e-10,atol=1e-11)

    def test_one_element_gradient_formula_and_chunk_invariance(self):
        p = np.array([[[2.]], [[-1.]], [[3.]]], dtype=np.float32)
        y = np.array([[[1.]], [[2.]], [[2.]]], dtype=np.float32)
        logits = np.array([[.3,-.1],[-.2,.4],[.1,.2]], dtype=np.float64)
        q = torch.softmax(torch.tensor(logits), 1).numpy()
        g = (2 * (p - y) * p).reshape(3,1)
        expected_means = (q.T @ g) / (q.sum(0)+IDENTITY_TENSOR_MASS_EPSILON)[:,None]
        expected_conflict = float((expected_means ** 2).sum())
        result1 = identity_tensor_objective_and_logit_grad(
            p,y,logits,balance_weight=0,chunk_size=1,max_chunk_elements=1)
        result2 = identity_tensor_objective_and_logit_grad(
            p,y,logits,balance_weight=0,chunk_size=3,max_chunk_elements=100)
        self.assertAlmostEqual(result1[2]["conflict"], expected_conflict, places=12)
        self.assertAlmostEqual(result1[0], result2[0], places=12)
        np.testing.assert_allclose(result1[1].numpy(), result2[1].numpy(), atol=1e-12)

    def test_teacher_deterministic_sample_q_and_train_only(self):
        n = 40
        p = np.ones((n,2,1), np.float32)
        y = np.concatenate((np.full((n//2,2,1), .5, np.float32),
                            np.full((n//2,2,1), 1.5, np.float32)))
        q1, info1 = fit_identity_tensor_teacher(
            p,y,env_num=2,steps=80,lr=.1,balance_weight=.1,seed=31,
            chunk_size=7,max_chunk_elements=8)
        q2, info2 = fit_identity_tensor_teacher(
            p,y,env_num=2,steps=80,lr=.1,balance_weight=.1,seed=31,
            chunk_size=7,max_chunk_elements=8)
        np.testing.assert_array_equal(q1,q2)
        self.assertEqual(q1.shape,(n,2))
        np.testing.assert_allclose(q1.sum(1),1.,atol=1e-6)
        self.assertGreater(info1["final_conflict"], .1)
        self.assertAlmostEqual(info1["final_objective"],info2["final_objective"])
        self.assertEqual(info1["gradient_shape"],[n,2,1])
        self.assertEqual(info1["calibration_shape"],[2,1])
        self.assertEqual(info1["calibration_initialization"],"all_ones_fixed")
        self.assertEqual(info1["protocol"],IDENTITY_TENSOR_EIIL_PROTOCOL)
        self.assertEqual(info1["gradient_type"],IDENTITY_TENSOR_GRADIENT_TYPE)
        with self.assertRaisesRegex(ValueError,"TRAIN-only"):
            IdentityTensorEIIL().fit(p,y,source_split="val")
        with self.assertRaisesRegex(ValueError,"strictly increasing"):
            IdentityTensorEIIL().fit(p,y,sample_id=np.zeros(n,dtype=np.int64))

    def test_distinct_direction_groups_with_identical_reduced_gradients(self):
        """Mean/norm-only or time/channel averaging could not solve these groups."""
        n = 20
        g = np.array([[1.,-1.],[-1.,1.]],np.float32)
        gradients = np.concatenate((np.broadcast_to(g,(n//2,2,2)),
                                     np.broadcast_to(-g,(n//2,2,2)))).copy()
        p = np.ones_like(gradients)
        y = p-2*gradients  # 2*(p-y)*p/(T*C) == gradients
        full = identity_tensor_gradient(p,y).numpy()
        np.testing.assert_array_equal(full,gradients)
        np.testing.assert_array_equal(full.mean(1),np.zeros((n,2)))
        np.testing.assert_array_equal(full.mean(2),np.zeros((n,2)))
        self.assertTrue(np.all(np.linalg.norm(full.reshape(n,-1),axis=1)==2))
        for seed in (7,43):
            q, info = fit_identity_tensor_teacher(p,y,env_num=2,steps=80,
                                                 lr=.1,balance_weight=.4,seed=seed)
            repeat,_ = fit_identity_tensor_teacher(p,y,env_num=2,steps=80,
                                                  lr=.1,balance_weight=.4,seed=seed)
            np.testing.assert_array_equal(q,repeat)
            np.testing.assert_allclose(q.sum(1),1.,atol=1e-6)
            self.assertTrue(np.all(q>0.))
            self.assertGreater(abs(q[:n//2,0].mean()-q[n//2:,0].mean()),.9)
            np.testing.assert_allclose(info["environment_mass_fraction"],[.5,.5],atol=.02)
            self.assertGreater(info["final_conflict"],7.) # optimal value 8 for opposite means
            self.assertGreater(info["final_objective"],info["trace"][0]["objective_before_update"])

    def test_forecast_graph_and_reference_model_unchanged(self):
        # Intentionally supply graph-backed predictions: even this cannot train A0.
        a0 = torch.nn.Linear(3,4,dtype=torch.float64).eval()
        before = {name:p.detach().clone() for name,p in a0.named_parameters()}
        prediction = a0(torch.ones((6,3),dtype=torch.float64)).reshape(6,2,2)
        truth = torch.zeros_like(prediction,requires_grad=True)
        q,_ = fit_identity_tensor_teacher(prediction,truth,steps=2,seed=5)
        self.assertEqual(q.shape,(6,DEFAULT_ENV_NUM))
        for name,p in a0.named_parameters():
            torch.testing.assert_close(p.detach(),before[name],rtol=0.,atol=0.)
            self.assertIsNone(p.grad)
        self.assertIsNone(truth.grad)

    def test_history_router_broadcast_and_checkpoint_reconstruction(self):
        rng = np.random.RandomState(13)
        keys = rng.normal(size=(36,4,64)).astype(np.float32)
        raw = keys.mean((1,2))
        teacher = np.stack((1 / (1 + np.exp(-raw)),
                            1 - 1 / (1 + np.exp(-raw))),axis=-1).astype(np.float32)
        router1, info1 = fit_history_router(keys,teacher,seed=5,epochs=3,
                                            batch_size=9,hidden_dim=16,
                                            max_batch_elements=700)
        router2, _ = fit_history_router(keys,teacher,seed=5,epochs=3,
                                        batch_size=9,hidden_dim=16,
                                        max_batch_elements=700)
        self.assertEqual(info1["effective_batch_size"], 2)
        self.assertTrue(np.isfinite(info1["train_soft_cross_entropy"]))
        self.assertTrue(all(not p.requires_grad for p in router1.parameters()))
        routed = route_history_router(router1,keys,batch_size=7,
                                      max_batch_elements=700)
        np.testing.assert_array_equal(
            routed, route_history_router(router2,keys,batch_size=7,
                                          max_batch_elements=700))
        np.testing.assert_allclose(routed.sum(1),1.,atol=1e-6)
        checkpoint = router_checkpoint(router1,info1)
        self.assertEqual(checkpoint["config"]["key_dim"],64)
        self.assertEqual(checkpoint["config"]["env_num"],2)
        restored = load_history_router(checkpoint)
        self.assertTrue(all(not p.requires_grad for p in restored.parameters()))
        np.testing.assert_array_equal(
            routed,route_history_router(restored,keys,batch_size=7,
                                         max_batch_elements=700))
        flat = keys.reshape(-1,64)
        np.testing.assert_array_equal(reshape_flat_history_keys(flat,4),keys)
        flat_q = broadcast_sample_q(routed,4)
        self.assertEqual(flat_q.shape,(len(keys)*4,2))
        np.testing.assert_array_equal(flat_q[:4],np.repeat(routed[:1],4,axis=0))
        np.testing.assert_array_equal(broadcast_sample_q(routed,4,flatten=False).reshape(-1,2),flat_q)

    def test_router_really_uses_soft_not_argmax_labels(self):
        data = np.zeros((8,1,64),np.float32)
        weak = np.tile([.51,.49],(8,1)).astype(np.float32)
        strong = np.tile([.99,.01],(8,1)).astype(np.float32)
        opts = dict(seed=2,epochs=12,hidden_dim=8,lr=.03,batch_size=4)
        router_weak,_ = fit_history_router(data,weak,**opts)
        router_strong,_ = fit_history_router(data,strong,**opts)
        self.assertGreater(route_history_router(router_strong,data)[0,0]-route_history_router(router_weak,data)[0,0],.3)
        with self.assertRaisesRegex(ValueError,"TRAIN-only"):
            fit_history_router(data,weak,source_split="test",**opts)


if __name__ == "__main__":
    unittest.main()
