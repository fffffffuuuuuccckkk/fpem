"""Historical two-coordinate scale/bias EIIL (not the formal FPEM protocol).

The formal implementation is ``identity_tensor_eiil.py``. This module is kept
for explicit reproducibility of historical ablations and diagnostics only.
"""
from __future__ import annotations
import math
import os
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def require_legacy_eiil(*, explicit=False):
    """Fail before using old environment discovery or old cached supervision."""
    if not explicit and os.environ.get("FPEM_ALLOW_LEGACY_EIIL") != "1":
        raise RuntimeError(
            "Historical scale/bias EIIL is disabled for formal FPEM training. "
            "Use tools/run_fpem.py --point-protocol identity_entropy (complete T x C gradient EIIL). "
            "Set FPEM_ALLOW_LEGACY_EIIL=1 only to reproduce explicitly historical experiments."
        )


def _corr(left, right):
    if left.std() < 1e-12 or right.std() < 1e-12: return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _contingency(labels_left, labels_right):
    labels_left = np.asarray(labels_left, dtype=np.int64)
    labels_right = np.asarray(labels_right, dtype=np.int64)
    left_values, left_inverse = np.unique(labels_left, return_inverse=True)
    right_values, right_inverse = np.unique(labels_right, return_inverse=True)
    table = np.zeros((len(left_values), len(right_values)), dtype=np.int64)
    np.add.at(table, (left_inverse, right_inverse), 1)
    return table


def _adjusted_rand_index(labels_left, labels_right):
    table = _contingency(labels_left, labels_right).astype(np.float64)
    sample_count = table.sum()
    if sample_count < 2:
        return float("nan")
    choose2 = lambda value: value * (value - 1.0) / 2.0
    joint = choose2(table).sum()
    left = choose2(table.sum(1)).sum()
    right = choose2(table.sum(0)).sum()
    total = choose2(sample_count)
    expected = left * right / max(total, 1.0)
    maximum = 0.5 * (left + right)
    denominator = maximum - expected
    if abs(denominator) < 1e-12:
        return 1.0 if np.array_equal(labels_left, labels_right) else 0.0
    return float((joint - expected) / denominator)


def _normalized_mutual_info(labels_left, labels_right):
    table = _contingency(labels_left, labels_right).astype(np.float64)
    sample_count = table.sum()
    if sample_count <= 0:
        return float("nan")
    joint = table / sample_count
    left = joint.sum(1)
    right = joint.sum(0)
    expected = left[:, None] * right[None, :]
    mask = joint > 0
    mutual_information = np.sum(joint[mask] * np.log(joint[mask] / expected[mask]))
    left_entropy = -np.sum(left[left > 0] * np.log(left[left > 0]))
    right_entropy = -np.sum(right[right > 0] * np.log(right[right > 0]))
    denominator = left_entropy + right_entropy
    if denominator < 1e-12:
        return 1.0 if np.array_equal(labels_left, labels_right) else 0.0
    return float(2.0 * mutual_information / denominator)


class PredictiveConflictEnvironment:
    """Deprecated two-coordinate gradient discovery, explicit legacy opt-in only."""

    def __init__(self, sample_count, env_num=6, steps=50, lr=.1, balance_weight=10.0,
                 entropy_weight=.1, seed=2021, diagnostic_samples=1024,
                 matching="overlap", matching_q_weight=1.0,
                 matching_gradient_weight=1.0, quality_diagnostics=False,
                 random_partition_repeats=100, *, allow_legacy=False):
        require_legacy_eiil(explicit=allow_legacy)
        self.sample_count, self.env_num = int(sample_count), int(env_num)
        self.steps, self.lr = int(steps), float(lr)
        self.balance_weight, self.entropy_weight = float(balance_weight), float(entropy_weight)
        generator = torch.Generator().manual_seed(seed)
        self.logits = .01 * torch.randn(sample_count, env_num, generator=generator)
        self.q = self.logits.softmax(-1)
        self.diagnostic_samples = int(diagnostic_samples)
        if matching not in ("overlap", "gradient_aware"):
            raise ValueError("matching must be overlap or gradient_aware")
        self.matching = matching
        self.matching_q_weight = float(matching_q_weight)
        self.matching_gradient_weight = float(matching_gradient_weight)
        self.previous_probe_gradients = None
        self.quality_diagnostics = bool(quality_diagnostics)
        self.random_partition_repeats = int(random_partition_repeats)
        if self.random_partition_repeats <= 0:
            raise ValueError("random_partition_repeats must be positive")
        self.last_quality_payload = None
        self.update_index = 0

    def _align_to_previous(self, previous, current, current_gradients):
        """Hungarian-match new environment columns to the previous identities."""
        overlap = previous.t() @ current
        before = torch.diagonal(overlap).sum() / self.sample_count
        matching_used = self.matching
        if self.matching == "gradient_aware" and self.previous_probe_gradients is not None:
            old_mass = previous.sum(0)
            new_mass = current.sum(0)
            normalized_overlap = overlap / torch.sqrt(
                old_mass[:, None] * new_mass[None, :]
            ).clamp_min(1e-8)
            gradient_distance = torch.cdist(
                self.previous_probe_gradients, current_gradients
            )
            cost = (
                self.matching_q_weight * (1.0 - normalized_overlap)
                + self.matching_gradient_weight * gradient_distance
            )
        else:
            # First gradient-aware update has no old gradients, so it safely
            # falls back to the required overlap-only matching.
            cost = -overlap
            if self.matching == "gradient_aware":
                matching_used = "overlap_first_update"
        old_index, new_index = linear_sum_assignment(cost.detach().cpu().numpy())
        permutation = torch.empty(self.env_num, dtype=torch.long)
        permutation[torch.as_tensor(old_index)] = torch.as_tensor(new_index)
        after = overlap[torch.arange(self.env_num), permutation].sum() / self.sample_count
        return (
            current[:, permutation],
            current_gradients[permutation],
            permutation,
            float(before),
            float(after),
            matching_used,
        )

    @staticmethod
    def _environment_gradients(q, probe_per_sample):
        mass = q.sum(0).clamp_min(1e-6)
        return torch.einsum("ne,ng->eg", q, probe_per_sample) / mass[:, None]

    @staticmethod
    def _gradient_conflict(q, probe_per_sample):
        gradients = PredictiveConflictEnvironment._environment_gradients(
            q, probe_per_sample
        )
        if gradients.shape[0] < 2:
            return gradients.new_zeros(())
        return torch.pdist(gradients).square().mean()

    def _gradient_distance_diagnostics(self, q, probe_per_sample):
        """Soft within/between sample-gradient distances on a bounded subset."""
        count = min(self.sample_count, self.diagnostic_samples)
        selected = torch.linspace(0, self.sample_count - 1, count).long()
        q_selected = q[selected]
        gradient_selected = probe_per_sample[selected]
        distance = torch.cdist(gradient_selected, gradient_selected)
        same_environment = q_selected @ q_selected.t()
        mask = ~torch.eye(count, dtype=torch.bool)
        distance = distance[mask]
        same_environment = same_environment[mask]
        different_environment = 1.0 - same_environment
        within = (same_environment * distance).sum() / same_environment.sum().clamp_min(1e-8)
        between = (different_environment * distance).sum() / different_environment.sum().clamp_min(1e-8)
        separation = between / within.clamp_min(1e-8)
        return float(within), float(between), float(separation)

    def _random_partition_diagnostics(self, q, probe_per_sample, repeats):
        """Permutation null preserving K, exact masses, and assignment softness."""
        generator = torch.Generator().manual_seed(7919 + self.update_index)
        values = []
        for _ in range(repeats):
            permutation = torch.randperm(self.sample_count, generator=generator)
            values.append(
                self._gradient_conflict(q[permutation], probe_per_sample)
            )
        values = torch.stack(values)
        ours = self._gradient_conflict(q, probe_per_sample)
        mean = values.mean()
        std = values.std(unbiased=False)
        z_score = (ours - mean) / std.clamp_min(1e-12)
        p_value = (1.0 + (values >= ours).sum()) / (float(repeats) + 1.0)
        return (
            float(ours),
            float(mean),
            float(std),
            float(z_score),
            float(p_value),
            values.numpy(),
        )

    def _probe_gradients(self, prediction, target):
        error = prediction - target
        dims = tuple(range(1, prediction.ndim))
        grad_scale = 2.0 * (error * prediction).mean(dims)
        grad_bias = 2.0 * error.mean(dims)
        return torch.stack([grad_scale, grad_bias], -1)

    def update(self, prediction, target, sample_id, source_split="train"):
        if source_split.lower() != "train": raise ValueError("EIIL environment inference is TRAIN-only")
        sample_id = torch.as_tensor(sample_id).long()
        if not torch.equal(sample_id, torch.arange(len(sample_id))):
            raise ValueError("EIIL requires chronological complete TRAIN sample IDs")
        pred, true = torch.as_tensor(prediction).float(), torch.as_tensor(target).float()
        probe_per_sample = self._probe_gradients(pred, true)
        sample_loss = (pred - true).square().flatten(1).mean(1)
        sample_mae = (pred - true).abs().flatten(1).mean(1)
        logits = self.logits.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([logits], lr=self.lr)
        for _ in range(self.steps):
            q = logits.softmax(-1); mass = q.sum(0).clamp_min(1e-6)
            gradients = self._environment_gradients(q, probe_per_sample)
            conflict = gradients.var(0, unbiased=False).sum()
            balance = (q.mean(0) - 1.0 / self.env_num).square().sum()
            negative_entropy = (q * q.clamp_min(1e-8).log()).sum(1).mean()
            objective = -conflict + self.balance_weight * balance + self.entropy_weight * negative_entropy
            optimizer.zero_grad(); objective.backward(); optimizer.step()
        previous = self.q
        unaligned_logits = logits.detach().cpu()
        unaligned_q = unaligned_logits.softmax(-1)
        unaligned_gradients = self._environment_gradients(
            unaligned_q, probe_per_sample
        )
        (
            self.q,
            aligned_gradients,
            permutation,
            overlap_before,
            overlap_after,
            matching_used,
        ) = self._align_to_previous(previous, unaligned_q, unaligned_gradients)
        self.logits = unaligned_logits[:, permutation]
        mass = self.q.mean(0)
        gradients = self._environment_gradients(self.q, probe_per_sample)
        if not torch.allclose(gradients, aligned_gradients, atol=1e-6, rtol=1e-5):
            raise RuntimeError("Hungarian environment alignment corrupted gradients")
        risks = torch.einsum("ne,n->e", self.q, sample_loss) / self.q.sum(0).clamp_min(1e-6)
        maes = torch.einsum("ne,n->e", self.q, sample_mae) / self.q.sum(0).clamp_min(1e-6)
        disagreement = torch.pdist(gradients).square().mean() if self.env_num > 1 else torch.tensor(0.)
        change = (self.q - previous).norm(dim=1).mean()
        n = min(self.sample_count, self.diagnostic_samples)
        ids = torch.linspace(0, self.sample_count - 1, n).long()
        mask = ~torch.eye(n, dtype=torch.bool)
        old_sim = (previous[ids] @ previous[ids].t())[mask].numpy()
        new_sim = (self.q[ids] @ self.q[ids].t())[mask].numpy()
        within, between, separation = self._gradient_distance_diagnostics(
            self.q, probe_per_sample
        )
        (
            conflict,
            random_mean,
            random_std,
            random_z,
            random_p,
            random_conflicts,
        ) = self._random_partition_diagnostics(
            self.q,
            probe_per_sample,
            repeats=self.random_partition_repeats,
        )
        similarity_correlation = _corr(old_sim, new_sim)
        normalized_entropy = -(
            self.q * self.q.clamp_min(1e-12).log()
        ).sum(1).mean() / max(math.log(self.env_num), 1e-12)
        max_q = self.q.max(1).values
        previous_hard = previous.argmax(1).numpy()
        current_hard = self.q.argmax(1).numpy()
        if self.update_index == 0:
            stage_ari = float("nan")
            stage_nmi = float("nan")
        else:
            stage_ari = _adjusted_rand_index(previous_hard, current_hard)
            stage_nmi = _normalized_mutual_info(previous_hard, current_hard)
        separation_gain = (between - within) / max(within, 1e-8)
        record = {
            "update": self.update_index, "source_split": "TRAIN only",
            "mean_q_change": float(change), "environment_mass": mass.tolist(),
            "min_environment_mass": float(mass.min()),
            "environment_risk": risks.tolist(), "probe_gradients": gradients.tolist(),
            "gradient_disagreement": float(disagreement),
            "D_within_grad": within,
            "D_between_grad": between,
            "gradient_separation": separation,
            "random_partition_repeats": self.random_partition_repeats,
            "conflict_ours": conflict,
            "random_partition_conflict_mean": random_mean,
            "random_partition_conflict_std": random_std,
            "random_partition_z_score": random_z,
            "environment_similarity_correlation": similarity_correlation,
            "hungarian_permutation": permutation.tolist(),
            "alignment_overlap_before": overlap_before,
            "alignment_overlap_after": overlap_after,
            "environment_matching_requested": self.matching,
            "environment_matching_used": matching_used,
        }
        if self.quality_diagnostics:
            record.update({
                "gradient_separation_gain": float(separation_gain),
                "random_partition_p_value": random_p,
                "normalized_assignment_entropy": float(normalized_entropy),
                "max_q_mean": float(max_q.mean()),
                "max_q_p10": float(torch.quantile(max_q, 0.1)),
                "max_q_p50": float(torch.quantile(max_q, 0.5)),
                "max_q_p90": float(torch.quantile(max_q, 0.9)),
                "stage_ARI_to_previous": stage_ari,
                "stage_NMI_to_previous": stage_nmi,
                "per_env_MSE": risks.tolist(),
                "per_env_MAE": maes.tolist(),
                "per_env_mean_sample_loss": risks.tolist(),
                "env_gradient_scale": gradients[:, 0].tolist(),
                "env_gradient_bias": gradients[:, 1].tolist(),
            })
            self.last_quality_payload = {
                "sample_id": sample_id.numpy(),
                "g_scale": probe_per_sample[:, 0].numpy(),
                "g_bias": probe_per_sample[:, 1].numpy(),
                "q": self.q.numpy(),
                "hard_env": current_hard,
                "sample_mse": sample_loss.numpy(),
                "sample_mae": sample_mae.numpy(),
                "environment_centroids": gradients.numpy(),
                "random_partition_conflicts": random_conflicts,
                "conflict_ours": np.asarray(conflict),
            }
        self.previous_probe_gradients = gradients.detach().clone()
        self.update_index += 1
        return self.q.numpy(), record
