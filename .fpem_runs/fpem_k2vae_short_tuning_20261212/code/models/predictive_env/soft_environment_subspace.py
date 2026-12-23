"""History-only environment matching from frozen EIIL soft assignments."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class SubspaceConfig:
    pca_dim: int = 32
    explained_variance: float = .99
    fisher_dim: int | None = None
    fisher_ridge: float = 1e-3
    covariance_shrinkage: float = .1
    covariance_floor: float = 1e-8
    temperature: float = 1.
    support_knots: int = 512
    min_calibration_effective: float = 16.

    def __post_init__(self):
        values = (self.explained_variance, self.fisher_ridge, self.covariance_shrinkage,
                  self.covariance_floor, self.temperature, self.min_calibration_effective)
        if not all(map(math.isfinite, values)):
            raise ValueError("subspace settings must be finite")
        if (self.pca_dim < 1 or (self.fisher_dim is not None and self.fisher_dim < 1)
                or not 0 < self.explained_variance <= 1 or not 0 <= self.covariance_shrinkage <= 1
                or min(self.fisher_ridge, self.covariance_floor, self.temperature) <= 0
                or self.support_knots < 2 or self.min_calibration_effective < 1):
            raise ValueError("invalid PCA, Fisher, covariance, or calibration settings")


@torch.no_grad()
def history_features(backbone, history, historical_exog):
    """Pool endogenous [B,C,P,D] tokens and summarize aligned calendar input [B,L,E]."""
    if history.ndim != 3 or not hasattr(backbone.core, "encode"):
        raise ValueError("matching requires a backbone with an encoder and history [B,L,C]")
    hidden, _, _ = backbone.core.encode(history)
    if hidden.ndim != 4 or hidden.shape[:2] != (len(history), history.shape[-1]):
        raise ValueError("backbone must expose aligned [B,C,P,D] history tokens")
    endo = torch.cat((hidden.mean((1, 2)), hidden.std((1, 2), unbiased=False)), dim=-1)
    if (historical_exog.ndim != 3 or historical_exog.shape[:2] != history.shape[:2]
            or historical_exog.shape[-1] < 1 or history.shape[1] < 2):
        raise ValueError("historical exogenous values must be aligned [B,L,E] with L >= 2")
    time = torch.linspace(-1, 1, history.shape[1], device=history.device, dtype=history.dtype)
    trend = (historical_exog * time[None, :, None]).sum(1) / time.square().sum()
    exo = torch.cat((historical_exog.mean(1), historical_exog.std(1, unbiased=False), trend,
                     historical_exog.diff(dim=1).abs().mean(1), historical_exog[:, -1]), dim=-1)
    if not torch.isfinite(endo).all() or not torch.isfinite(exo).all():
        raise ValueError("nonfinite endogenous or exogenous history feature")
    return {"endogenous": endo, "exogenous": exo}


def _matrix(value, device):
    matrix = torch.as_tensor(value, device=device, dtype=torch.float64)
    if matrix.ndim != 2 or not matrix.numel() or not torch.isfinite(matrix).all():
        raise ValueError("expected a finite, nonempty feature matrix")
    return matrix


def _probabilities(q, rows, device):
    q = _matrix(q, device)
    if len(q) != rows or (q < 0).any() or not torch.allclose(q.sum(-1), q.new_ones(rows), atol=1e-6, rtol=1e-6):
        raise ValueError("soft assignments must align with feature rows and sum to one")
    return q / q.sum(-1, keepdim=True)


def _ordered_eigen(matrix):
    eigenvalues, eigenvectors = torch.linalg.eigh((matrix + matrix.T) * .5)
    eigenvalues, eigenvectors = eigenvalues.flip(0), eigenvectors.flip(1)
    pivots = eigenvectors.abs().argmax(dim=0, keepdim=True)
    signs = eigenvectors.gather(0, pivots).sign().clamp(max=1).squeeze(0)
    return eigenvalues, eigenvectors * signs


def _triangular_solve(matrix, values, *, upper=False):
    solve = getattr(torch.linalg, "solve_triangular", None)
    if solve is not None:
        return solve(matrix, values, upper=upper)
    return torch.triangular_solve(values, matrix, upper=upper).solution


class SoftEnvironmentSubspace:
    """PCA/Fisher fit, soft Gaussian moments, and optional held-out tail tables."""

    def __init__(self, state, device="cpu"):
        self.state = state
        self.device = torch.device(device)
        self.blocks = tuple(state["scalers"])
        self.scalers = {name: tuple(t.to(device) for t in state["scalers"][name]) for name in self.blocks}
        self.center = state["center"].to(device)
        self.pca = state["pca"].to(device)
        self.fisher = state["fisher"].to(device)
        self.mean = state["mean"].to(device)
        self.covariance = state["covariance"].to(device)
        self.temper = state["temperature"]
        self.rank = self.mean.shape[1]
        if (state["schema"] != "soft_environment_subspace_v1" or self.mean.ndim != 2
                or self.center.shape != (self.pca.shape[0],)
                or self.fisher.shape != (self.pca.shape[1], self.rank)
                or self.covariance.shape != (len(self.mean), self.rank, self.rank)):
            raise ValueError("incompatible environment matching checkpoint")
        if self.rank:
            self.cholesky = torch.linalg.cholesky(self.covariance)
            self.logdet = 2 * self.cholesky.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        self.tables = [(edge.to(device), survival.to(device)) for edge, survival in state.get("support_tables", [])]

    @classmethod
    @torch.no_grad()
    def fit(cls, features, q, config=SubspaceConfig(), *, projection="fisher", device="cpu"):
        if projection not in ("pca", "fisher") or not features:
            raise ValueError("select one or more feature blocks and PCA or Fisher")
        scalers, standardized = {}, []
        for name, value in features.items():
            x = _matrix(value, device)
            if len(x) < 2 or (standardized and len(x) != len(standardized[0])):
                raise ValueError("feature blocks must have the same length and at least two fit windows")
            mean, scale = x.mean(0), x.std(0, unbiased=False)
            scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
            scalers[name] = (mean.cpu(), scale.cpu())
            standardized.append((x-mean)/scale)
        x = torch.cat(standardized, dim=1)
        center = x.mean(0)
        x = x-center
        probabilities = _probabilities(q, len(x), device)
        mass = probabilities.sum(0)
        if (mass < 1e-8).any():
            raise ValueError("a fitted environment has no soft support in the fit block")
        eigen, basis = _ordered_eigen(x.T @ x / len(x))
        positive = eigen[eigen > eigen[0].clamp_min(1.)*1e-10]
        cutoff = int(torch.searchsorted(positive.cumsum(0), positive.sum()*config.explained_variance).item())+1 if len(positive) else 0
        pca_rank = min(config.pca_dim, len(positive), cutoff)
        pca = basis[:, :pca_rank]
        low = x @ pca
        fisher = torch.eye(pca_rank, dtype=x.dtype, device=device)
        fisher_values = eigen.new_empty(0)
        whitening_error = residual_error = 0.
        if projection == "fisher":
            fisher = fisher[:, :0]
            if pca_rank and len(mass) > 1:
                centers = probabilities.T @ low / mass[:, None]
                offsets = centers-low.mean(0)
                between = offsets.T @ (mass[:, None]*offsets)
                within = low.T @ low - between
                metric = (within+within.T)*.5 + config.fisher_ridge*torch.eye(pca_rank, dtype=x.dtype, device=device)
                chol = torch.linalg.cholesky(metric)
                left = _triangular_solve(chol, between)
                fisher_values, whitened = _ordered_eigen(_triangular_solve(chol, left.T).T)
                rank = int((fisher_values > fisher_values[0].clamp_min(1.)*1e-10).sum())
                rank = min(rank, len(mass)-1, config.fisher_dim or len(mass)-1)
                fisher = _triangular_solve(chol.T, whitened[:, :rank], upper=True)
                if rank:
                    eye = torch.eye(rank, dtype=x.dtype, device=device)
                    whitening_error = float((fisher.T @ metric @ fisher-eye).abs().max())
                    lhs = between @ fisher
                    rhs = (metric @ fisher)*fisher_values[:rank]
                    residual_error = float((lhs-rhs).norm()/lhs.norm().clamp_min(1e-12))
                    if max(whitening_error, residual_error) > 1e-5:
                        raise FloatingPointError("unstable Fisher generalized eigensystem")
        projected = low @ fisher
        means = probabilities.T @ projected / mass[:, None]
        deviations = projected[None]-means[:, None]
        weighted = deviations * probabilities.T[:, :, None].sqrt()
        cov = (weighted.transpose(1, 2) @ weighted) / mass[:, None, None]
        rank = projected.shape[1]
        if rank:
            eye = torch.eye(rank, dtype=x.dtype, device=device)
            average = cov.diagonal(dim1=-2, dim2=-1).mean(-1)
            cov = ((1-config.covariance_shrinkage)*cov
                   +(config.covariance_shrinkage*average[:, None, None]+config.covariance_floor)*eye)
        state = {"schema": "soft_environment_subspace_v1", "projection": projection,
                 "scalers": scalers, "center": center.cpu(), "pca": pca.cpu(), "fisher": fisher.cpu(),
                 "mean": means.cpu(), "covariance": cov.cpu(), "temperature": config.temperature,
                 "fit_rows": len(x), "fit_soft_mass": mass.cpu().tolist(), "pca_rank": pca_rank,
                 "rank": rank, "pca_retained_variance": float(positive[:pca_rank].sum()/positive.sum()) if len(positive) else 0.,
                 "fisher_eigenvalues": fisher_values[:rank].cpu().tolist(),
                 "fisher_whitening_max_error": whitening_error, "fisher_relative_residual": residual_error}
        return cls(state, device)

    @torch.no_grad()
    def project(self, features):
        parts = []
        for name in self.blocks:
            x = _matrix(features[name], self.device)
            mean, scale = self.scalers[name]
            if x.shape[1] != len(mean) or (parts and len(x) != len(parts[0])):
                raise ValueError(f"unexpected feature dimension or row count for {name}")
            parts.append((x-mean)/scale)
        pca = (torch.cat(parts, dim=1)-self.center) @ self.pca
        return pca, pca @ self.fisher

    @torch.no_grad()
    def distance(self, projected):
        if not self.rank:
            return projected.new_zeros((len(projected), len(self.mean)))
        delta = (projected[:, None]-self.mean).permute(1, 2, 0)
        white = _triangular_solve(self.cholesky, delta)
        return white.square().sum(1).T

    @torch.no_grad()
    def calibrate(self, features, q, config):
        projected = self.project(features)[1]
        weights = _probabilities(q, len(projected), self.device)
        squared = self.distance(projected)
        tables, info = [], []
        for d, w in zip(squared.T, weights.T):
            total = w.sum()
            effective = float(total.square()/w.square().sum().clamp_min(1e-12))
            if self.rank and effective >= config.min_calibration_effective:
                order = torch.argsort(d[w>0]); values, w = d[w>0][order], w[w>0][order]
                cdf = w.cumsum(0) / total
                unique, counts = torch.unique_consecutive(values, return_counts=True)
                starts = counts.cumsum(0)-counts
                survival = 1 - torch.cat((cdf.new_zeros(1), cdf[:-1]))[starts]
                if len(unique) > config.support_knots:
                    quantiles = torch.linspace(0, 1, config.support_knots, device=self.device, dtype=cdf.dtype)
                    knots = torch.searchsorted(cdf, quantiles).clamp(max=len(cdf)-1)
                    pick = torch.searchsorted(unique, values[knots]).unique()
                    unique, survival = unique[pick], survival[pick]
            else:
                unique = survival = d.new_empty(0)
            tables.append((unique.cpu(), survival.clamp(0, 1).cpu()))
            info.append({"effective_rows": effective, "knots": len(unique), "available": bool(len(unique))})
        self.state["support_tables"] = tables
        self.state["calibration"] = info
        self.tables = [(edge.to(self.device), survival.to(self.device)) for edge, survival in tables]

    @torch.no_grad()
    def match(self, features, *, use_support=False):
        pca, projected = self.project(features)
        distance = self.distance(projected)
        if self.rank:
            nll = .5*(distance+self.logdet+self.rank*math.log(2*math.pi))
        else:
            nll = distance
        relative = torch.softmax(-nll/self.temper, dim=-1)
        support = torch.ones_like(relative)
        if use_support:
            for env, (edge, survival) in enumerate(self.tables):
                if len(edge):
                    index = torch.searchsorted(edge, distance[:, env].contiguous())
                    support[:, env] = torch.cat((survival, survival.new_zeros(1)))[index]
        weight = relative * support
        return {"pca": pca, "projection": projected, "distance": distance, "nll": nll,
                "relative": relative, "support": support, "weight": weight,
                "remaining_quality": (1-weight.sum(-1)).clamp(0, 1)}


def fuse_routes(router, memory, memory_fraction):
    if router.shape != memory.shape or not 0 <= memory_fraction <= 1:
        raise ValueError("compatible route arrays and a fusion fraction in [0,1] are required")
    return (1-memory_fraction)*router + memory_fraction*memory


def r3_route_weights(route, weighting):
    """Preserve the original R3 weighting conditional on accepted environment mass."""
    from models.predictive_env.entropy_weighted_r3 import effective_correction_weights
    mass = route.sum(-1, keepdim=True)
    if (not torch.isfinite(route).all() or (route < 0).any() or (mass > 1.+1e-6).any()):
        raise ValueError("expected finite nonnegative route weights with mass at most one")
    conditional = torch.where(mass > 0, route/mass.clamp_min(1e-20), torch.full_like(route, 1./route.shape[-1]))
    return mass * effective_correction_weights(conditional, weighting)
