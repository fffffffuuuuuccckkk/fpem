"""Numerical checks against direct weighted finite-distribution formulas."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from utils.fpem_weighted_probabilistic import (
    weighted_empirical_crps, weighted_energy_score, weighted_mean,
    weighted_mean_variance, weighted_probabilistic_metrics, weighted_quantile,
)


def brute_crps(samples, truth, weights):
    b, s, t, c = samples.shape
    result = np.empty((b, t, c))
    for i in range(b):
        for h in range(t):
            for ch in range(c):
                x, y, w = samples[i, :, h, ch], truth[i, h, ch], weights[i]
                first = sum(w[j] * abs(x[j]-y) for j in range(s))
                second = .5 * sum(w[j]*w[k]*abs(x[j]-x[k])
                                  for j in range(s) for k in range(s))
                result[i,h,ch] = first-second
    return result


def brute_energy(samples, truth, weights):
    b, s = samples.shape[:2]
    result = []
    for i in range(b):
        first = sum(weights[i,j]*np.linalg.norm((samples[i,j]-truth[i]).ravel())
                    for j in range(s))
        second = .5*sum(weights[i,j]*weights[i,k]*np.linalg.norm(
            (samples[i,j]-samples[i,k]).ravel()) for j in range(s) for k in range(s))
        result.append(first-second)
    return np.asarray(result)


def brute_quantile(values, weights, level):
    order = np.argsort(values)
    x, w = values[order], weights[order]
    positive = np.flatnonzero(w > 0)
    if level == 0:
        return x[positive[0]]
    return x[min(np.searchsorted(np.cumsum(w), level, side="left"), len(x)-1)]


class WeightedProbabilisticTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(23)
        self.x = rng.normal(size=(2, 5, 3, 2))
        self.y = rng.normal(size=(2, 3, 2))
        self.point = rng.normal(size=(2, 3, 2))
        self.w = np.asarray([[.05, .30, 0, .50, .15],
                             [.50, 0, .25, .25, 0]], dtype=np.float64)
        self.tx = torch.tensor(self.x, dtype=torch.float64)
        self.ty = torch.tensor(self.y, dtype=torch.float64)
        self.tp = torch.tensor(self.point, dtype=torch.float64)
        self.tw = torch.tensor(self.w, dtype=torch.float64)

    def test_weighted_mean_variance_and_vector_quantiles(self):
        mean = (self.x * self.w[:, :, None, None]).sum(1)
        variance = (self.w[:, :, None, None] * (self.x-mean[:, None])**2).sum(1)
        np.testing.assert_allclose(weighted_mean(self.tx,self.tw).numpy(), mean,
                                   atol=1e-12)
        actual_mean, actual_var = weighted_mean_variance(self.tx,self.tw)
        np.testing.assert_allclose(actual_mean.numpy(),mean,atol=1e-12)
        np.testing.assert_allclose(actual_var.numpy(),variance,atol=1e-12)
        levels = [0., .025, .5, .95, 1.]
        result = weighted_quantile(self.tx,self.tw,levels)
        self.assertEqual(tuple(result.shape),(len(levels),2,3,2))
        for q,level in enumerate(levels):
            expected = np.empty((2,3,2))
            for b in range(2):
                for t in range(3):
                    for c in range(2):
                        expected[b,t,c] = brute_quantile(self.x[b,:,t,c],self.w[b],level)
            np.testing.assert_allclose(result[q].numpy(),expected,atol=1e-12)
        np.testing.assert_array_equal(weighted_quantile(self.tx,self.tw,.5).numpy(),
                                      result[2].numpy())

    def test_exact_crps_and_energy_all_pairs(self):
        expected_crps = brute_crps(self.x,self.y,self.w)
        expected_energy = brute_energy(self.x,self.y,self.w)
        np.testing.assert_allclose(weighted_empirical_crps(
            self.tx,self.ty,self.tw).numpy(),expected_crps,atol=1e-12)
        for chunk in (1,2,5,9):
            np.testing.assert_allclose(weighted_energy_score(
                self.tx,self.ty,self.tw,trajectory_chunk_size=chunk).numpy(),
                expected_energy,rtol=1e-12,atol=1e-12)

    def test_full_metric_keys_values_and_zero_weight_invariance(self):
        report = weighted_probabilistic_metrics(
            self.tx,self.ty,self.tp,self.tw,trajectory_chunk_size=2)
        required = ("CRPS","CRPS_empirical","WIS","PICP_95","MPIW_95",
                    "EnergyScore","mean_MSE","mean_MAE","inv_MSE","inv_MAE",
                    "ProbTS_CRPS","sample_std_mean","sample_diversity",
                    "coverage_per_horizon","width_per_horizon",
                    "coverage_per_sample","width_per_sample","crps_per_sample")
        self.assertTrue(all(key in report for key in required))
        self.assertAlmostEqual(float(report["CRPS"]),
                               float(brute_crps(self.x,self.y,self.w).mean()),places=12)
        self.assertAlmostEqual(float(report["EnergyScore"]),
                               float(brute_energy(self.x,self.y,self.w).mean()),places=12)
        weighted_mean_np = (self.x*self.w[:,:,None,None]).sum(1)
        self.assertAlmostEqual(float(report["mean_MSE"]),
                               float(((weighted_mean_np-self.y)**2).mean()),places=12)
        self.assertAlmostEqual(float(report["inv_MSE"]),
                               float(((self.point-self.y)**2).mean()),places=12)
        lower = weighted_quantile(self.tx,self.tw,.025).numpy()
        upper = weighted_quantile(self.tx,self.tw,.975).numpy()
        coverage = ((self.y>=lower)&(self.y<=upper)).mean()
        self.assertAlmostEqual(float(report["PICP_95"]),float(coverage),places=12)
        self.assertAlmostEqual(float(report["MPIW_95"]),
                               float((upper-lower).mean()),places=12)
        def grid_quantile(level):
            return np.asarray([[[brute_quantile(
                self.x[b,:,t,c],self.w[b],level) for c in range(2)]
                for t in range(3)] for b in range(2)])
        wis = .5*np.abs(grid_quantile(.5)-self.y)
        for alpha in (.5,.2,.05):
            lo, hi = grid_quantile(alpha/2), grid_quantile(1-alpha/2)
            interval = (hi-lo)+(2/alpha)*(
                np.maximum(lo-self.y,0)+np.maximum(self.y-hi,0))
            wis += (alpha/2)*interval
        self.assertAlmostEqual(float(report["WIS"]),float((wis/3.5).mean()),places=12)
        probts = []
        for b in range(2):
            score = 0.
            for level in np.arange(1,20)/20:
                forecast = grid_quantile(level)[b]
                error = self.y[b]-forecast
                score += 2*np.maximum(level*error,(level-1)*error).sum() / max(
                    np.abs(self.y[b]).sum(),1e-8)
            probts.append(score/19)
        np.testing.assert_allclose(report["ProbTS_CRPS_per_sample"].numpy(),
                                   probts,atol=1e-12)
        self.assertEqual(tuple(report["coverage_per_horizon"].shape),(3,))
        # Moving a zero-mass path cannot change distributional scores.
        moved = self.tx.clone()
        moved[0,2] = 1e6
        moved[1,1] = -1e6
        moved[1,4] = 1e6
        changed = weighted_probabilistic_metrics(moved,self.ty,self.tp,self.tw)
        for key in ("CRPS","EnergyScore","WIS","PICP_95","MPIW_95",
                    "mean_MSE","sample_std_mean","sample_diversity"):
            self.assertAlmostEqual(float(report[key]),float(changed[key]),places=8)

    def test_nonuniform_is_not_equal_weight_fallback(self):
        x = torch.tensor([[[[0.]],[[10.]]]],dtype=torch.float64)
        y = torch.tensor([[[1.]]],dtype=torch.float64)
        w = torch.tensor([[.9,.1]],dtype=torch.float64)
        self.assertAlmostEqual(float(weighted_empirical_crps(x,y,w)),.9,places=12)
        self.assertAlmostEqual(float(weighted_quantile(x,w,.5)),0.,places=12)
        self.assertAlmostEqual(float(weighted_mean(x,w)),1.,places=12)
        self.assertAlmostEqual(float(weighted_probabilistic_metrics(x,y,y,w)["CRPS"]),
                               .9,places=12)

    def test_crps_and_energy_translation_stability_at_large_level(self):
        x = torch.tensor([[[[0.], [2.]], [[1.], [0.]], [[4.], [3.]],
                           [[2.], [5.]]]],dtype=torch.float64)
        y = torch.tensor([[[.5], [1.5]]],dtype=torch.float64)
        w = torch.tensor([[.1,.4,.2,.3]],dtype=torch.float64)
        base_crps = weighted_empirical_crps(x,y,w)
        base_energy = weighted_energy_score(x,y,w,trajectory_chunk_size=1)
        offset = 1e12
        shifted_crps = weighted_empirical_crps(x+offset,y+offset,w)
        shifted_energy = weighted_energy_score(
            x+offset,y+offset,w,trajectory_chunk_size=3)
        np.testing.assert_allclose(shifted_crps.numpy(),base_crps.numpy(),
                                   rtol=0,atol=1e-12)
        np.testing.assert_allclose(shifted_energy.numpy(),base_energy.numpy(),
                                   rtol=0,atol=1e-12)

    def test_invalid_weights_and_shapes(self):
        for bad in (torch.zeros_like(self.tw), self.tw*2,
                    self.tw.index_fill(1,torch.tensor([0]),-1),
                    self.tw.index_fill(1,torch.tensor([0]),float("nan"))):
            with self.assertRaises(ValueError):
                weighted_mean(self.tx,bad)
        with self.assertRaises(ValueError):
            weighted_quantile(self.tx,self.tw,[.2,1.1])
        with self.assertRaises(ValueError):
            weighted_empirical_crps(self.tx,self.ty[:1],self.tw)
        with self.assertRaises(ValueError):
            weighted_energy_score(self.tx,self.ty,self.tw,trajectory_chunk_size=0)


if __name__ == "__main__":
    unittest.main()
