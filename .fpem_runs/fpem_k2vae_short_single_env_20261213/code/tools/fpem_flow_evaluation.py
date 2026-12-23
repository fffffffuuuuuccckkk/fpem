"""Shared evaluation of the soft environment Flow output, without resampling.

Point scores are still computed by the TSLib evaluator. Only the distributional
scores use the explicit probability masses of the stratified trajectories.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from tools.evaluate_fpem_probabilistic import probabilistic_metrics
from utils.fpem_weighted_probabilistic import weighted_probabilistic_metrics


SOFT_MIXTURE_SAMPLING = "all_environments_equal_draws_weighted_inverse_cdf_v2"
GAUSSIAN_PRIOR_SAMPLING = "soft_environment_gaussian_prior_categorical_100_total_v1"
GAUSSIAN_PRIOR_TEST_DRAWS = 100
ENVIRONMENT_FREE_SAMPLING = "environment_free_standard_gaussian_100_total_v1"
FACTOR_PRIOR_SAMPLING = "factor_conditioned_low_rank_gaussian_100_total_v1"


@torch.no_grad()
def evaluate_crps_batches(model, split, device, batch_size, samples,
                                    chunk_size, steps, seed, *, test=False,
                                    sample_path=None, sampling_protocol=GAUSSIAN_PRIOR_SAMPLING,
                                    benchmark_decoder=None, use_residual_scale=False,
                                    draw_transform=None):
    """Stream equal-weight trajectories and TSLib CRPS."""
    from utils.fpem_evaluation import ForecastMetricAccumulator
    if test and samples != GAUSSIAN_PRIOR_TEST_DRAWS:
        raise ValueError("CRPS-only TEST requires exactly 100 total trajectories per window")
    if samples < 2 or batch_size < 1 or split.size < 1:
        raise ValueError("invalid probability evaluation size")
    if sampling_protocol not in (GAUSSIAN_PRIOR_SAMPLING, ENVIRONMENT_FREE_SAMPLING, FACTOR_PRIOR_SAMPLING):
        raise ValueError("unsupported equal-weight probability sampling protocol")
    if sample_path is not None and not test:
        raise ValueError("trajectory export is reserved for final TEST")
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    point_scores, mean_scores = ForecastMetricAccumulator(), ForecastMetricAccumulator()
    total, invariant_sse, value_count = 0, 0., 0
    benchmark_crps = 0.
    sample_map, temporary = None, None
    if sample_path is not None:
        sample_path = Path(sample_path)
        sample_path.parent.mkdir(parents=True,exist_ok=True)
        temporary = sample_path.with_name(sample_path.name+".tmp.npy")
    for batch in split.batches(batch_size,device):
        sampling_args = ()
        scale = batch["scale"] if use_residual_scale else torch.ones_like(batch["scale"])
        if sampling_protocol == GAUSSIAN_PRIOR_SAMPLING:
            q=batch["q"]
            if q.ndim==3:
                if not torch.equal(q,q[:,:1].expand_as(q)):
                    raise ValueError("expected exactly identical sample-level q across channels")
                q=q[:,0]
            sampling_args = (q,)
        elif sampling_protocol == FACTOR_PRIOR_SAMPLING:
            sampling_args = (batch["factors"],)
            scale = batch["scale"]
        result=model.sample(batch["condition"],batch["point"],scale,
            *sampling_args,samples,generator,chunk_size=chunk_size,steps=steps)
        draws=result["y_samples"]
        if draw_transform is not None:
            draws = draw_transform(draws, batch)
        n,t,c=batch["point"].shape
        if draws.shape!=(n,samples,t,c) or "sample_weights" in result:
            raise ValueError("expected exactly S equal-mass [B,S,H,C] predictive draws")
        if any(key in result for key in ("lower_95","upper_95","y_median")):
            raise ValueError("CRPS-only sampler should provide raw trajectories")
        if not torch.isfinite(draws).all():
            raise FloatingPointError("nonfinite probability samples")
        draws=draws.detach().cpu().numpy()
        # Same TSLib accumulator as the original 100-sample empirical CRPS.
        point=batch["point"].detach().cpu().numpy()
        truth=batch["truth"].detach().cpu().numpy()
        if benchmark_decoder is not None:
            from tools.evaluate_fpem_probabilistic import probts_quantile_crps
            mean, std = benchmark_decoder
            decoded = torch.from_numpy(draws) * std + mean
            actual = torch.from_numpy(truth) * std + mean
            benchmark_crps += float(probts_quantile_crps(decoded, actual).sum())
        point_scores.update(point,truth,draws.transpose(1,0,2,3))
        mean_scores.update(draws.mean(axis=1),truth)
        invariant_sse+=float((batch["invariant"]-batch["truth"]).square().sum())
        value_count+=batch["truth"].numel()
        if temporary is not None:
            if sample_map is None:
                sample_map=np.lib.format.open_memmap(temporary,mode="w+",dtype=draws.dtype,
                     shape=(split.size,samples,t,c))
            sample_map[total:total+n]=draws
        total+=n
    if total!=split.size:
        raise ValueError("probability evaluator did not visit every requested window")
    fixed=point_scores.result(); predictive=mean_scores.result()
    report={"CRPS":fixed["crps"],"point_MSE":fixed["mse"],"point_MAE":fixed["mae"],
            "mean_MSE":predictive["mse"],"mean_MAE":predictive["mae"],
            "invariant_MSE":invariant_sse/value_count,"rows":total,"samples":samples,
            "num_samples":samples,"steps":steps,"sampling_protocol":sampling_protocol,
            "CRPS_definition":"original_TSLib_equal_weight_empirical_CRPS",
            "sample_shape":[total,samples,t,c]}
    if benchmark_decoder is not None:
        report["ProbTS_CRPS"] = benchmark_crps / total
        report["ProbTS_CRPS_definition"] = "original units, 19 quantiles, mean per-window normalized pinball"
    if sampling_protocol in (ENVIRONMENT_FREE_SAMPLING, FACTOR_PRIOR_SAMPLING):
        report["prediction_units"]=("point_fit_TRAIN_standardized" if benchmark_decoder is not None
                                    else "TSLib_full_TRAIN_standardized")
    time_correlation = getattr(model, "time_correlation", 0.)
    if sampling_protocol == ENVIRONMENT_FREE_SAMPLING and time_correlation:
        report["sampling_protocol"] = "environment_free_temporal_gaussian_100_total_v1"
        report["time_correlation"] = time_correlation
    if hasattr(model,"prior_metadata"):
        report["prediction_units"]=model.prior_metadata()["prediction_units"]
    if not all(np.isfinite(report[key]) for key in ("CRPS","point_MSE","point_MAE","mean_MSE","mean_MAE")):
        raise FloatingPointError("nonfinite probability metric")
    if sample_map is not None:
        sample_map.flush(); del sample_map
        temporary.replace(sample_path)
        report["samples_path"]=str(sample_path)
    return report


# Existing external Gaussian-prior callers use this public entry point.
evaluate_gaussian_prior_batches = evaluate_crps_batches


def distribution_scores(result, truth, point, *, weighted=False):
    """Fail closed if the mixture is accidentally evaluated without weights."""
    if weighted:
        if "sample_weights" not in result:
            raise ValueError("soft environment Flow must provide trajectory probability weights")
        return weighted_probabilistic_metrics(result["y_samples"], truth, point,
                                              result["sample_weights"])
    if "sample_weights" in result:
        raise ValueError("weighted trajectories must never use the uniform metric path")
    return probabilistic_metrics(result["y_samples"], truth, point)


class MixtureUncertaintyRecorder:
    """Compute summaries and optionally save every TEST window's diagnostics.

    All quantities are returned by the same conditional samples that determine
    the predictive intervals. No labels, new noise, or model forward is used.
    """
    def __init__(self, arrays, output_path=None):
        self.arrays = arrays
        self.output_path = Path(output_path) if output_path is not None else None
        self.count = 0
        self.sums = np.zeros(6, np.float64)
        self.env_sums = None
        self.records = []
        self.draws = None

    @staticmethod
    def _numpy(tensor):
        return tensor.detach().double().cpu().numpy()

    def add(self, result):
        q = self._numpy(result["q"])
        n,k = q.shape
        env = self._numpy(result["environment_entropy"])
        res = self._numpy(result["residual_uncertainty"])
        per_env = self._numpy(result["per_environment_residual_uncertainty"])
        between = self._numpy(result["between_uncertainty"])
        total = self._numpy(result["total_uncertainty"])
        width = self._numpy((result["upper_95"]-result["lower_95"]).mean((1,2)))
        if per_env.shape != q.shape or any(x.shape != (n,) for x in (env,res,between,total,width)):
            raise ValueError("invalid per-window uncertainty shape")
        if not np.allclose(res, (q*per_env).sum(1), rtol=1e-5, atol=1e-6) or not np.allclose(total,res+between,rtol=1e-5,atol=1e-6):
            raise ValueError("inconsistent mixture uncertainty decomposition")
        rows = np.stack((env,res,between,total,width,q.max(1)),axis=1)
        if not np.isfinite(rows).all() or not np.isfinite(per_env).all():
            raise ValueError("nonfinite mixture uncertainty")
        self.sums += rows.sum(0)
        self.env_sums = per_env.sum(0) if self.env_sums is None else self.env_sums+per_env.sum(0)
        draws = int(result["samples_per_environment"])
        if self.draws is not None and self.draws != draws:
            raise ValueError("number of conditional draws changed during evaluation")
        self.draws = draws
        if self.output_path is not None:
            identifiers = self.arrays.get("sample_start",self.arrays.get("sample_id"))
            ids = (np.asarray(identifiers[self.count:self.count+n]) if identifiers is not None
                   else np.arange(self.count,self.count+n))
            for i in range(n):
                self.records.append({"sample_id":int(ids[i]),"U_env":float(env[i]),"U_res":float(res[i]),
                    "between_uncertainty":float(between[i]),"total_uncertainty":float(total[i]),
                    "interval_width_95":float(width[i]),
                    **{f"q_{e}":float(q[i,e]) for e in range(k)},
                    **{f"U_res_env_{e}":float(per_env[i,e]) for e in range(k)}})
        self.count += n

    def finish(self):
        if not self.count:
            raise ValueError("no mixture predictions recorded")
        env,res,between,total,width,max_q = (self.sums/self.count).tolist()
        summary = dict(rows=self.count,samples_per_environment=self.draws,
            total_weighted_trajectories=self.draws*len(self.env_sums),
            U_env_mean=env,U_res_mean=res,within_variance_mean=res,
            between_variance_mean=between,total_variance_mean=total,
            interval_width_mean=width,max_q_mean=max_q,normalized_q_entropy=env,
            per_environment_residual_uncertainty_mean=(self.env_sums/self.count).tolist(),
            between_fraction=between/max(total,1e-12),
            sampling_protocol=SOFT_MIXTURE_SAMPLING,
            source="same conditional samples used for weighted predictive intervals; no target or extra sampling")
        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True,exist_ok=True)
            temporary = self.output_path.with_name(self.output_path.name+".tmp")
            with temporary.open("w",newline="",encoding="utf-8") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(self.records[0]))
                writer.writeheader(); writer.writerows(self.records)
            temporary.replace(self.output_path)
            summary["per_window_csv"]=str(self.output_path)
        return summary
