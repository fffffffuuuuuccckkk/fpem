"""Full-model F03: soft-IRM across every parameter on the forecast path.

Unlike the linear-head implementation, the penalty needs a second backward
through the *actual* forecasting network.  A0 is never optimized: each search
trial starts from an independent copy of its exact state.  The selected model
is frozen before the downstream point/residual stages consume its predictions.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class _IndexedWindows(Dataset):
    """A position indexes TRAIN q; its value indexes the original dataset."""
    def __init__(self, dataset, ids):
        self.dataset = dataset
        values = np.asarray(ids)
        if (values.ndim != 1 or not len(values) or values.dtype.kind not in "iu"
                or np.any(values < 0) or np.any(values >= len(dataset))
                or np.any(values[1:] <= values[:-1])):
            raise ValueError("F03 expects nonempty, ordered, unique window IDs")
        self.ids = values.astype(np.int64, copy=False)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, position):
        x, y, x_mark, y_mark = self.dataset[int(self.ids[position])]
        return x, y, x_mark, y_mark, position


def _batch_prediction(model, batch, device, pred_len):
    x, target, x_mark, _, position = batch
    x = x.to(device=device, dtype=torch.float32)
    x_mark = x_mark.to(device=device, dtype=x.dtype)
    target = target[:, -pred_len:, :].to(device=device, dtype=x.dtype).detach()
    # A0Forecast already restores the input scale/shift and takes only history
    # (and observed history-calendar marks); no independent F03 normalization.
    prediction = model(x, x_mark)
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[1] != pred_len:
        raise ValueError(f"F03 forecast/target mismatch: {prediction.shape} vs {target.shape}")
    return prediction, target, position


def _environment_risks(prediction, target, q):
    if prediction.ndim != 3 or target.shape != prediction.shape:
        raise ValueError("F03 expects prediction and target [N,T,C]")
    q = q.detach().to(device=prediction.device, dtype=prediction.dtype)
    if q.ndim != 2 or q.shape[0] != len(prediction) or q.shape[1] < 2:
        raise ValueError("F03 environment weights must be [N,K], K>=2")
    individual = (prediction - target.detach()).square().mean(dim=(1, 2))
    mass = q.sum(dim=0).clamp_min(1e-8)
    return individual.mean(), (individual[:, None] * q).sum(dim=0) / mass


def full_model_f03_objective(prediction, target, q, parameters, lambda_inv):
    """Exact global MSE + lambda * mean_k ||grad_theta R_k||^2.

    ``theta`` includes every parameter of the forecast model.  Historical A0
    wrappers also contain dormant decomposition/auxiliary modules.  Their
    None gradients contribute zero (rather than trying to fit unused heads).
    No stop-gradient is applied to the inner parameter gradients: optimizing
    the squared norm takes the full second-order derivative.
    """
    params = tuple(parameters)
    if not params or not all(p.requires_grad for p in params):
        raise ValueError("full F03 objective requires a trainable model clone")
    lam = float(lambda_inv)
    if not math.isfinite(lam) or lam < 0:
        raise ValueError("lambda_inv must be finite and nonnegative")
    mse, risks = _environment_risks(prediction, target, q)
    if lam == 0:
        return mse, mse, mse.new_zeros(())
    norms = []
    for risk in risks.unbind():
        gradients = torch.autograd.grad(risk, params, create_graph=True,
                                        retain_graph=True, allow_unused=True)
        norm = risk.new_zeros(())
        for gradient in gradients:
            if gradient is not None:
                norm = norm + gradient.square().sum()
        norms.append(norm)
    penalty = torch.stack(norms).mean()
    return mse + lam * penalty, mse, penalty


@contextmanager
def _math_attention():
    """Use unfused SDPA kernels whose derivatives support double backward."""
    # PyTorch 1.x has no SDPA and already uses math attention; 2.x may choose
    # Flash/Efficient attention with an unsupported second derivative.
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
    except ImportError:
        kernel = getattr(torch.backends.cuda, "sdp_kernel", None)
        if kernel is None:
            yield
        else:
            with kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
                yield
    else:
        with sdpa_kernel(SDPBackend.MATH):
            yield


def _cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def _interpolate_state(original, trained, alpha):
    if original.keys() != trained.keys():
        raise ValueError("F03 and A0 state_dict keys disagree")
    if alpha == 0.0:
        return {k:v.clone() for k,v in original.items()}
    if alpha == 1.0:
        return {k:v.clone() for k,v in trained.items()}
    # Integer/bool counters (e.g., BatchNorm num_batches_tracked) are not
    # interpolation coordinates.  Keep A0's until the full endpoint.
    return {k:torch.lerp(v, trained[k], alpha) if v.is_floating_point()
            else v.clone() for k,v in original.items()}


def load_full_f03(a0_model, state):
    """Independent, frozen full forecast model on the same device as A0."""
    result = copy.deepcopy(a0_model)
    result.load_state_dict(state, strict=True)
    return result.eval().requires_grad_(False)


def _loader(dataset, ids, batch_size, num_workers=0, *, shuffle=False, seed=0):
    return DataLoader(_IndexedWindows(dataset, ids), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers, drop_last=False,
                      generator=torch.Generator().manual_seed(int(seed)))


def iter_full_f03_predictions(model,dataset,ids,device,pred_len,batch_size,num_workers=0):
    """Stream actual native forecasts; no full hidden or forecast tensor retained."""
    model.eval()
    for x, _, x_mark, _, _ in _loader(dataset, ids, batch_size, num_workers):
        # Dataset keeps its usual TSLib tuple but the prediction path consumes
        # only historical values/marks, not even the future-target shape.
        x = x.to(device=device, dtype=torch.float32)
        x_mark = x_mark.to(device=device, dtype=x.dtype)
        with torch.no_grad():
            prediction = model(x,x_mark)
            if prediction.ndim != 3 or prediction.shape[1] != pred_len or prediction.shape[0] != len(x):
                raise ValueError("F03 prediction shape must be [B,T,C]")
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("nonfinite full-model F03 prediction")
            batch=prediction.detach().cpu().numpy().astype(np.float32,copy=False)
        yield batch


def predict_full_f03(model, dataset, ids, device, pred_len, batch_size, num_workers=0):
    """Return native forecasts [N,T,C] in order, without a second concatenate copy."""
    output=None; cursor=0
    for batch in iter_full_f03_predictions(model,dataset,ids,device,pred_len,batch_size,num_workers):
        if output is None:
            output=np.empty((len(ids),*batch.shape[1:]),np.float32)
        output[cursor:cursor+len(batch)]=batch
        cursor+=len(batch)
    if cursor!=len(ids) or output is None:
        raise AssertionError("full-model F03 dropped a prediction window")
    return output


@torch.no_grad()
def _selection_mse(model, loader, device, pred_len):
    model.eval()
    total, count = 0., 0
    for batch in loader:
        prediction, truth, _ = _batch_prediction(model, batch, device, pred_len)
        diff = prediction.double() - truth.double()
        total += float(diff.square().sum().item())
        count += diff.numel()
    score = total / count
    if not math.isfinite(score):
        raise FloatingPointError("nonfinite full-model F03 selection MSE")
    return score


def _grid(value, name, *, nonnegative=False):
    items = (value.split(",") if isinstance(value, str) else value)
    result = list(dict.fromkeys(float(v) for v in items))
    if not result or any(not math.isfinite(v) or (v < 0 if nonnegative else v <= 0) for v in result):
        raise ValueError(f"invalid {name} search grid")
    return result


def fit_full_model_f03(cli, a0_model, datasets, sample_ids, q, device, output,
                       *, pred_len, selection_split=None):
    """Search full-model F03 on TRAIN only; protect A0 using real-forward scoring.

    datasets and sample_ids are keyed by A/val/test; only A and the explicitly
    configured selection split are opened.  q is frozen TRAIN soft-environment
    supervision, one probability vector per A window (not repeated by channel).
    Callers may supply the EIIL teacher directly without fitting a history router.
    Returns the selected full A0Forecast CPU state_dict and selection metrics.
    Candidate model states are kept only in memory; no extra giant checkpoint.
    """
    if a0_model.training or any(p.requires_grad for p in a0_model.parameters()):
        raise ValueError("reference A0 must already be an eval, frozen model")
    selection_split = selection_split or cli.selection_split
    if selection_split not in ("val", "test"):
        raise ValueError("full-model F03 selection split must be val or test")
    if not all(k in datasets and k in sample_ids for k in ("A", selection_split)):
        raise ValueError("full-model F03 is missing its TRAIN/selection dataset or IDs")
    q_train = torch.as_tensor(q["A"], dtype=torch.float32, device="cpu").detach().clone()
    if (q_train.ndim != 2 or len(q_train) != len(sample_ids["A"]) or q_train.shape[1] < 2
            or not torch.isfinite(q_train).all() or (q_train < 0).any()
            or not torch.allclose(q_train.sum(1), torch.ones(len(q_train)), rtol=1e-5, atol=1e-5)):
        raise ValueError("TRAIN soft-environment probabilities must be finite [N,K] rows summing to 1")

    batch_size = int(getattr(cli, "f03_full_batch_size", None) or min(int(cli.batch_size),8))
    workers = int(getattr(cli, "num_workers", 0))
    if batch_size < 1 or int(cli.epochs) < 1:
        raise ValueError("full-model F03 batch size and epochs must be positive")
    lrs = _grid(cli.head_lrs, "F03 LR")
    lambdas = [x for x in _grid(cli.lambda_values, "F03 lambda", nonnegative=True) if x > 0]
    if getattr(cli,"f03_allow_mse_only",False):
        lambdas = [0.] + lambdas
    if not lambdas:
        raise ValueError("full F03 needs a positive invariance lambda (unless explicitly enabling the MSE-only control)")
    alpha_grid = _grid(getattr(cli, "f03_full_alphas", "0,0.1,0.25,0.5,1"), "F03 alpha", nonnegative=True)
    if any(v > 1 for v in alpha_grid):
        raise ValueError("full-model F03 alpha grid must lie in [0,1]")
    alphas = sorted(set(alpha_grid + [0., 1.]))

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    select_loader = _loader(datasets[selection_split],sample_ids[selection_split],batch_size,workers)
    # The original model is never moved, assigned, or put into train mode.
    original = _cpu_state(a0_model)
    # Keep one trainable model on GPU; each trial starts with precisely A0.
    model = copy.deepcopy(a0_model).to(device)
    model.requires_grad_(True)
    baseline = _selection_mse(model, select_loader, device, pred_len)
    best_score, best_state, selected = baseline, original, None
    trials = []
    names, params = zip(*model.named_parameters())
    possible = sum(p.numel() for p in params)
    for lam in lambdas:
        for lr in lrs:
            # Identical initialization, dropout seed and window order across
            # hyperparameter trials; A0 and Router retain their frozen states.
            torch.manual_seed(int(cli.seed))
            if torch.cuda.is_available() and torch.device(device).type == "cuda":
                torch.cuda.manual_seed_all(int(cli.seed))
            model.load_state_dict(original, strict=True)
            optimizer = torch.optim.Adam(params, lr=lr)
            train_loader = _loader(datasets["A"],sample_ids["A"],batch_size,workers,
                                   shuffle=True,seed=cli.seed)
            connected = set()
            # Find the best *trained* state independently of the original A0.
            # Even if its alpha=1 endpoint is worse, a small interpolation can
            # help; alpha=0 provides the separate exact A0 safety candidate.
            trial_score, trial_epoch, trial_state = float("inf"), None, None
            trace = [{"epoch":0,"selection_mse":baseline}]
            for epoch in range(1, int(cli.epochs)+1):
                model.train()
                total_mse, total_penalty, count = 0., 0., 0
                for batch in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    with _math_attention():
                        prediction, truth, position = _batch_prediction(model,batch,device,pred_len)
                        weights = q_train[position].to(device)
                        loss,mse,penalty = full_model_f03_objective(prediction,truth,weights,params,lam)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("nonfinite full-model F03 loss")
                        loss.backward()
                    for name,param in zip(names,params):
                        if param.grad is not None:
                            connected.add(name)
                            if not torch.isfinite(param.grad).all():
                                raise FloatingPointError(f"nonfinite F03 gradient: {name}")
                    optimizer.step()
                    n = len(prediction)
                    total_mse += n * float(mse.detach().item())
                    total_penalty += n * float(penalty.detach().item())
                    count += n
                    # Release second-order graphs before the next batch.
                    del prediction, truth, weights, loss, mse, penalty
                score = _selection_mse(model, select_loader, device, pred_len)
                trace.append({"epoch":epoch,"selection_mse":score,
                              "train_mse":total_mse/count,"train_penalty":total_penalty/count})
                if score < trial_score:
                    trial_score, trial_epoch, trial_state = score, epoch, _cpu_state(model)

            # Safe interpolation for a nonlinear model is measured, not the
            # analytic linear-head formula.  Floating parameters and buffers
            # interpolate together; alpha=0 exactly restores A0.
            alpha_trace = []
            chosen_alpha, chosen_score = 0., baseline
            chosen_state = original
            for alpha in alphas:
                if alpha == 0.:
                    score, candidate = baseline, original
                else:
                    candidate = _interpolate_state(original,trial_state,alpha)
                    model.load_state_dict(candidate, strict=True)
                    score = _selection_mse(model,select_loader,device,pred_len)
                alpha_trace.append({"alpha":alpha,"selection_mse":score})
                if score < chosen_score - 1e-12:
                    chosen_alpha,chosen_score,chosen_state = alpha, score, candidate
            info = {"mode":"mse_only" if lam == 0. else "mse_first_full_model_irm",
                    "f03_scope":"full_model", "lambda_inv":lam, "lr":lr,
                    "epoch":trial_epoch if chosen_alpha>0 else 0, "training_candidate_epoch":trial_epoch,
                    "alpha":chosen_alpha, "selection_mse":chosen_score,
                    "selection_split":selection_split,"anchor_selection_mse":baseline,
                    "uninterpolated_selection_mse":trial_score,"trace":trace,
                    "alpha_search":alpha_trace,"train_batch_size":batch_size,
                    "forecast_connected_parameter_count":sum(p.numel() for n,p in zip(names,params) if n in connected),
                    "model_parameter_count":possible,
                    "unused_legacy_parameters":[n for n in names if n not in connected]}
            trials.append(info)
            if selected is None or chosen_score < best_score - 1e-12:
                best_score,best_state,selected = chosen_score,chosen_state,info
            (output/"search.json").write_text(json.dumps({"label":"F03_full_model", "trials":trials,
                   "selected":selected},indent=2,allow_nan=False)+"\n",encoding="utf-8")
            del optimizer,trial_state,chosen_state,candidate
    if best_score > baseline + 1e-10:
        raise AssertionError("F03 full model violated its A0 alpha=0 protection")
    return best_state, {"selected":selected, "trials":len(trials),
                        "anchor_selection_mse":baseline}
