"""Environment-mixture residual Flow with a frozen TRAIN Gaussian starting law.

The shared velocity network, environment embedding, cross-channel mixer and
Euler integrator come from EnvironmentMixtureResidualFlow. The only change is
the starting distribution: environment e starts at a diagonal Gaussian fitted
from purged TRAIN residuals, with one e drawn for each whole [T,C] trajectory.
The entire protocol uses the point forecast's declared prediction units and
requires history_scale == 1 in both training and sampling.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .environment_mixture_flow import EnvironmentMixtureResidualFlow


_UNIT_CODES = {"dataset_standardized":0, "physical":1,
               "TSLib_full_TRAIN_standardized":2,
               "synthetic_arbitrary_units":3}


def _numpy_view(value, name):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if not np.issubdtype(result.dtype, np.number):
        raise ValueError(name + " must be numeric")
    return result


def fit_environment_gaussian_prior(point_or_arrays, truth=None, q=None, *,
                                   chunk_size=4096, max_chunk_elements=2_000_000,
                                   variance_floor=1e-6, source_split="train",
                                   prediction_units="dataset_standardized"):
    """Fit weighted diagonal [K,T,C] Gaussian statistics using two TRAIN passes.

    Pass ``{'point','truth','q'}`` arrays or the three arrays separately. NumPy
    memmaps are read only in chunks. The divisor is N_e+1e-8 in both passes,
    as in the balanced flow objective; every positive q contributes and an
    exactly unsupported environment raises instead of being silently dropped.
    ``variance_floor`` is a lower bound on the fitted variance. Sampling adds
    a separate persistent 1e-8 epsilon under the square root.
    """
    if str(source_split).lower() != "train":
        raise ValueError("Gaussian prior fitting is TRAIN-only")
    if prediction_units not in _UNIT_CODES:
        raise ValueError("prediction_units must declare a supported data scale")
    if (not isinstance(chunk_size, int) or chunk_size < 1
            or not isinstance(max_chunk_elements, int) or max_chunk_elements < 1
            or not math.isfinite(variance_floor) or variance_floor < 0):
        raise ValueError("chunk controls must be positive and variance_floor nonnegative")
    if isinstance(point_or_arrays, dict):
        if truth is not None or q is not None:
            raise ValueError("pass either an arrays dict or point/truth/q arrays")
        arrays = point_or_arrays
        if not all(name in arrays for name in ("point", "truth", "q")):
            raise ValueError("TRAIN arrays require point, truth, q")
        declared = arrays.get("source_split", arrays.get("split"))
        if declared is not None and str(declared).lower() not in (
                "train", "later_train_flow_fit", "purged_later_train"):
            raise ValueError("Gaussian prior input declares a non-TRAIN split")
        point, truth, q = arrays["point"], arrays["truth"], arrays["q"]
    else:
        point = point_or_arrays
        if truth is None or q is None:
            raise ValueError("explicit point, truth and q are all required")
    point = _numpy_view(point, "point")
    truth = _numpy_view(truth, "truth")
    q = _numpy_view(q, "q")
    if (point.ndim != 3 or point.shape != truth.shape
            or min(point.shape) < 1):
        raise ValueError("point and truth must be nonempty aligned [N,T,C]")
    n, horizon, channels = point.shape
    if q.ndim == 3:
        if q.shape[:2] != (n, channels) or q.shape[2] < 2:
            raise ValueError("broadcast q must be [N,C,K]")
        k = q.shape[2]
    elif q.ndim == 2 and q.shape[0] == n and q.shape[1] >= 2:
        k = q.shape[1]
    else:
        raise ValueError("q must be [N,K] or exactly channel-broadcast [N,C,K]")
    effective_chunk = max(1, min(chunk_size, max_chunk_elements // (horizon*channels)))
    mass = np.zeros(k, dtype=np.float64)
    weighted_sum = np.zeros((k,horizon,channels), dtype=np.float64)

    def chunks():
        for start in range(0,n,effective_chunk):
            stop = min(n,start+effective_chunk)
            prediction = np.asarray(point[start:stop], dtype=np.float64)
            actual = np.asarray(truth[start:stop], dtype=np.float64)
            weights = np.asarray(q[start:stop], dtype=np.float64)
            if weights.ndim == 3:
                if not np.all(weights == weights[:, :1, :]):
                    raise ValueError("channel-broadcast q differs across channels")
                weights = weights[:,0,:]
            if (not np.isfinite(prediction).all() or not np.isfinite(actual).all()
                    or not np.isfinite(weights).all() or (weights < 0).any()):
                raise ValueError("TRAIN point, truth, and q must be finite; q nonnegative")
            row_mass = weights.sum(1, keepdims=True)
            if (row_mass <= 0).any() or not np.allclose(
                    row_mass,1,rtol=1e-5,atol=1e-5):
                raise ValueError("each TRAIN q row must sum to one")
            weights = weights / row_mass
            yield actual-prediction, weights

    for residual, weights in chunks():
        mass += weights.sum(0)
        for environment in range(k):
            weighted_sum[environment] += np.einsum(
                "n,ntc->tc",weights[:,environment],residual,optimize=True)
    unsupported = np.flatnonzero(mass == 0)
    if len(unsupported):
        raise ValueError("zero-support TRAIN environment(s) " +
                         ",".join(map(str,unsupported.tolist())) +
                         "; Gaussian prior cannot be fitted")
    denominator = mass[:,None,None] + 1e-8
    mean = weighted_sum / denominator
    weighted_square = np.zeros_like(mean)
    for residual, weights in chunks():
        for environment in range(k):
            difference = residual-mean[environment]
            weighted_square[environment] += np.einsum(
                "n,ntc->tc",weights[:,environment],np.square(difference),
                optimize=True)
    variance = (weighted_square / denominator).clip(min=variance_floor)
    if not np.isfinite(mean).all() or not np.isfinite(variance).all():
        raise FloatingPointError("nonfinite fitted environment Gaussian prior")
    return {"mean":mean, "variance":variance, "mass":mass,
            "train_size":int(n), "variance_floor":float(variance_floor),
            "source_split":"train", "prediction_units":prediction_units,
            "estimator":"two_pass_weighted_population_Ne_plus_1e-8",
            "zero_support_policy":"fail_closed", "chunk_size_effective":effective_chunk}


class EnvironmentGaussianPriorFlow(EnvironmentMixtureResidualFlow):
    """EnvironmentMixtureResidualFlow with a fitted Gaussian z0 per environment.

    ``sample`` draws exactly ``num_samples`` categorical whole trajectories,
    unlike the base class's K times num_samples stratified weighted protocol.
    No interval or quantile claim is made by this sampler.
    """
    def __init__(self, dim, pred_len, channels, patch_len=16,
                 environments=3, channel_rank=8, prior_eps=1e-8,
                 prediction_units="dataset_standardized"):
        super().__init__(dim,pred_len,channels,patch_len,environments,channel_rank)
        if not math.isfinite(prior_eps) or prior_eps <= 0:
            raise ValueError("prior_eps must be positive")
        if prediction_units not in _UNIT_CODES:
            raise ValueError("prediction_units must declare a supported data scale")
        self._configured_prediction_units = prediction_units
        self.register_buffer("prior_mean",torch.zeros(environments,pred_len,channels))
        self.register_buffer("prior_variance",torch.ones(environments,pred_len,channels))
        self.register_buffer("prior_mass",torch.zeros(environments,dtype=torch.float64))
        self.register_buffer("prior_fitted",torch.tensor(False))
        self.register_buffer("prior_eps",torch.tensor(float(prior_eps)))
        self.register_buffer("prior_train_size",torch.tensor(0,dtype=torch.int64))
        self.register_buffer("prior_units_code",torch.tensor(_UNIT_CODES[prediction_units],dtype=torch.int64))
        self.register_buffer("prior_variance_floor",torch.tensor(0.))

    def config(self):
        return {**super().config(), "prior_eps":float(self.prior_eps),
                "prediction_units":self._configured_prediction_units}

    def load_state_dict(self, state_dict, strict=True):
        code = state_dict.get("prior_units_code")
        if (code is not None and int(code) !=
                _UNIT_CODES[self._configured_prediction_units]):
            raise ValueError("checkpoint prior prediction_units differ from model configuration")
        return super().load_state_dict(state_dict,strict=strict)

    @torch.no_grad()
    def set_prior(self, prior):
        """Validate and freeze a TRAIN prior in persistent state_dict buffers."""
        if not isinstance(prior,dict) or prior.get("source_split") != "train":
            raise ValueError("set_prior requires an explicitly TRAIN-fitted prior")
        units = prior.get("prediction_units")
        if units not in _UNIT_CODES:
            raise ValueError("prior must declare supported prediction_units")
        if units != self._configured_prediction_units:
            raise ValueError("prior prediction_units differ from model configuration")
        mean = np.asarray(prior.get("mean"),dtype=np.float64)
        variance = np.asarray(prior.get("variance"),dtype=np.float64)
        mass = np.asarray(prior.get("mass"),dtype=np.float64)
        expected = (self.environments,self.pred_len,self.channels)
        if (mean.shape != expected or variance.shape != expected
                or mass.shape != (self.environments,)):
            raise ValueError("prior mean/variance/mass dimensions differ from model")
        if (not np.isfinite(mean).all() or not np.isfinite(variance).all()
                or not np.isfinite(mass).all() or (variance < 0).any()
                or (mass <= 0).any()):
            raise ValueError("prior requires finite means, nonnegative variance and positive mass")
        n = prior.get("train_size")
        floor = float(prior.get("variance_floor",0.))
        if (type(n) is not int or n < 1 or not np.isclose(mass.sum(),n,rtol=1e-5,atol=1e-5)
                or not math.isfinite(floor) or floor < 0
                or (variance < floor-1e-12).any()):
            raise ValueError("prior TRAIN mass or variance floor is inconsistent")
        self.prior_mean.copy_(torch.as_tensor(mean,device=self.prior_mean.device,
                                              dtype=self.prior_mean.dtype))
        self.prior_variance.copy_(torch.as_tensor(variance,device=self.prior_variance.device,
                                                  dtype=self.prior_variance.dtype))
        self.prior_mass.copy_(torch.as_tensor(mass,device=self.prior_mass.device,
                                              dtype=self.prior_mass.dtype))
        self.prior_train_size.fill_(n)
        self.prior_units_code.fill_(_UNIT_CODES[units])
        self.prior_variance_floor.fill_(floor)
        self.prior_fitted.fill_(True)
        return self

    def fit_environment_gaussian_prior(self, point_or_arrays, truth=None, q=None, **kwargs):
        prior = fit_environment_gaussian_prior(point_or_arrays,truth,q,**kwargs)
        self.set_prior(prior)
        return prior

    def prior_metadata(self):
        code = int(self.prior_units_code)
        units = next(name for name,value in _UNIT_CODES.items() if value == code)
        return {"fitted":bool(self.prior_fitted),
                "source_split":"train" if bool(self.prior_fitted) else None,
                "prediction_units":units,
                "train_size":int(self.prior_train_size),
                "mass":self.prior_mass.detach().cpu().tolist(),
                "variance_floor":float(self.prior_variance_floor),
                "prior_eps":float(self.prior_eps),
                "zero_support_policy":"fail_closed"}

    def _check_prior_and_scale(self, scale):
        if not bool(self.prior_fitted):
            raise RuntimeError("environment Gaussian prior must be fitted from TRAIN")
        if not bool(torch.all(scale == 1)):
            raise ValueError("Gaussian prior Flow requires history_scale exactly one in prediction units")

    def _prior_parameters(self, dtype):
        mean = self.prior_mean.to(dtype=dtype).permute(0,2,1)
        std = (self.prior_variance.to(dtype=dtype)
               + self.prior_eps.to(dtype=dtype)).sqrt().permute(0,2,1)
        return mean,std

    def training_loss(self, condition, point_prediction, y_true,
                      history_scale, q, *, train_env_mass, train_size):
        condition,point,scale,q,truth = self._inputs(
            condition,point_prediction,history_scale,q,y_true)
        self._check_prior_and_scale(scale)
        if type(train_size) is not int or train_size != int(self.prior_train_size):
            raise ValueError("train_size differs from fitted prior TRAIN")
        mass = torch.as_tensor(train_env_mass,device=point.device,dtype=point.dtype).detach()
        fitted_mass = self.prior_mass.to(device=point.device,dtype=point.dtype)
        if (mass.shape != (self.environments,) or not torch.isfinite(mass).all()
                or not torch.allclose(mass,fitted_mass,rtol=1e-4,atol=1e-3)):
            raise ValueError("train_env_mass differs from fitted prior TRAIN")
        b,k = q.shape
        target = self.flow.residual_target(point,truth,scale).detach()
        mean,std = self._prior_parameters(point.dtype)
        initial = (mean[None] + std[None] * torch.randn(
            (b,k,self.channels,self.pred_len),device=point.device,dtype=point.dtype)).detach()
        tau = torch.rand((b,1,1,1),device=point.device,dtype=point.dtype)
        mixed = (1-tau)*initial + tau*target[:,None]
        all_indices = torch.arange(k,device=point.device)[None].expand(b,k)
        env_condition = self._condition_for_indices(condition,all_indices)
        velocity = self._velocity(
            mixed.reshape(b*k,1,self.channels,self.pred_len),
            tau.expand(b,k,1,1).reshape(b*k,1,1)[:,None,None],
            env_condition).reshape(b,k,self.channels,self.pred_len)
        per_sample_env = (velocity-(target[:,None]-initial)).square().mean((-1,-2))
        full_train_weights = ((q/(mass[None]+1e-8))*(train_size/k)).detach()
        loss = (per_sample_env*full_train_weights).sum(-1).mean()
        return loss, {"environment_flow_matching":loss.detach(),
                      "per_environment_batch_mse":(
                          (q*per_sample_env).sum(0)/q.sum(0).clamp_min(1e-12)).detach(),
                      "batch_environment_mass":q.sum(0).detach(),
                      "train_environment_mass":mass,
                      "point_MSE_data_space":(point-truth).square().mean().detach(),
                      "prior_fitted":self.prior_fitted.detach().clone()}

    @torch.no_grad()
    def sample(self, condition, point_prediction, history_scale, q,
               num_samples, generator, *, chunk_size=10, steps=12):
        """Draw exactly M=q-categorical whole paths; no argmax or intervals."""
        if any(type(value) is not int or value < 1 for value in
               (num_samples,chunk_size,steps)):
            raise ValueError("num_samples, chunk_size and steps must be positive integers")
        condition,point,scale,q,_ = self._inputs(
            condition,point_prediction,history_scale,q)
        self._check_prior_and_scale(scale)
        b = len(point)
        indices = torch.multinomial(q,num_samples,replacement=True,generator=generator)
        # Generate the entire RNG stream once, so integration chunk size does
        # not change sampled environments or initial Gaussian trajectories.
        noise = torch.randn((b,num_samples,self.channels,self.pred_len),
                            device=point.device,dtype=point.dtype,generator=generator)
        mean,std = self._prior_parameters(point.dtype)
        residual = torch.empty((b,num_samples,self.channels,self.pred_len),
                               device=point.device,dtype=point.dtype)
        for start in range(0,num_samples,chunk_size):
            stop = min(num_samples,start+chunk_size)
            chosen = indices[:,start:stop]
            initial = mean[chosen] + std[chosen]*noise[:,start:stop]
            residual[:,start:stop] = self._integrate(
                condition,initial,chosen,steps)
        samples = self.flow.decode_residual(residual,point,scale)
        return {"y_samples":samples, "environment_indices":indices,
                "y_mean":samples.mean(1), "point_prediction":point,
                "y_inv":point, "q":q, "residual_samples":residual,
                "residual_samples_full":residual.permute(0,1,3,2)}
