"""Stream a linear correction on frozen FOIL using confidence or plain MSE."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool1d

from models.predictive_env.environment_confidence import LinearVariationCorrection, confidence_variation_loss
from models.predictive_env.environment_guided import history_exog_summary
from tools.run_fpem_factor_point import batches, file_sha256, open_case, read_json, write_json
from tools.run_fpem_guided_point import matches_baseline, train_batches


METHOD = "F03+ConfidenceR3"
FORMAT = "fpem_confidence_point_v1"
MSE_METHOD = "F03+LinearMSE"
MSE_FORMAT = "fpem_linear_mse_point_v1"


@torch.no_grad()
def confidence_design(a0_model, x, marks):
    """Streaming torch equivalent of confidence_design_windows: [B,C,D]."""
    from tools.run_fpem_dppm_g1_r3_full import history_key

    if a0_model.backbone == "dlinear":
        shift = x.mean(1, keepdim=True)
        ratio = x.var(1, keepdim=True, unbiased=False).add(1e-5).sqrt()
        parts = a0_model.core.decompsition(x)
        pooled = [adaptive_avg_pool1d(v.transpose(1,2),8) for v in parts]
        summary = torch.cat([v for part in pooled for v in (part.mean(1),part.std(1,unbiased=False))], dim=1)
    else:
        hidden, shift, ratio = a0_model.core.encode(x,exog=marks if a0_model.exog_enabled else None)
        pooled = torch.stack((hidden.mean((1,2)),hidden.std((1,2),unbiased=False)),dim=1)
        summary = adaptive_avg_pool1d(pooled,16).flatten(1)

    key = history_key(x,64)
    channels = x.shape[2]
    recent = key[..., -16:]
    fields = [summary[:,None,:].expand(-1,channels,-1),key[..., -8:],
              recent.mean(-1,keepdim=True),recent.std(-1,unbiased=False,keepdim=True),
              (recent[..., -1:] - recent[..., :1])/15.,shift.transpose(1,2),ratio.transpose(1,2)]
    if a0_model.exog_enabled:
        fields.append(history_exog_summary(marks)[:,None,:].expand(-1,channels,-1))
    return torch.cat(fields,dim=-1).float()


def confidence_forecast(a0_model, f03, correction, x, marks):
    """Deployable point path: input history only, without q, entropy or gating."""
    point = f03(x,marks)
    delta = correction(confidence_design(a0_model,x,marks)).transpose(1,2)
    return point, point + delta


@torch.no_grad()
def train_centers(a0_model, f03, train, train_ids, q, args, device):
    """One pass; exact full-TRAIN soft averages for the affine center term.

    For an affine layer, E[Wz+b | e] = W E[z | e]+b. Only the
    [K,C,D] input and [K,C,T] residual means survive the pass, never an
    all-window residual or feature tensor. Compute forecasts/features in
    FP32 and accumulate products in FP64.
    """
    if q.ndim!=2 or len(q)!=len(train_ids) or q.shape[1]<2:
        raise ValueError("TRAIN EIIL and sampled window counts differ")
    q = q.detach().to(device="cpu",dtype=torch.float64)
    mass = q.sum(0)
    if ((mass<=0).any() or not torch.isfinite(q).all() or (q<0).any()
            or not torch.allclose(q.sum(1),torch.ones(len(q),dtype=q.dtype),atol=1e-5)):
        raise ValueError("TRAIN EIIL needs nonnegative normalized probabilities and positive mass")
    cursor = 0
    design_sums = residual_sums = None
    for x, marks, y in batches(train,train_ids,args,device):
        z = confidence_design(a0_model,x,marks)
        residual = (y-f03(x,marks)).transpose(1,2)
        end = cursor + len(y)
        weight = q[cursor:end].T.to(device)
        if design_sums is None:
            c, width = z.shape[1:]
            exog_dim = 2*marks.shape[-1] if a0_model.exog_enabled else 0
            design_sums = torch.zeros((q.shape[1],c*width),device=device,dtype=torch.float64)
            residual_sums = torch.zeros((q.shape[1],c*args.pred_len),device=device,dtype=torch.float64)
        design_sums.addmm_(weight,z.flatten(1).double())
        residual_sums.addmm_(weight,residual.flatten(1).double())
        cursor = end
    if cursor!=len(train_ids) or design_sums is None:
        raise ValueError("TRAIN center pass lost windows")
    divisor = mass.to(device)[:,None]
    mean_z = (design_sums/divisor).reshape(-1,c,width).float()
    mean_residual = (residual_sums/divisor).reshape(-1,c,args.pred_len).float()
    if not torch.isfinite(mean_z).all() or not torch.isfinite(mean_residual).all():
        raise FloatingPointError("nonfinite full-TRAIN environment centers")
    return mean_z, mean_residual, mass, exog_dim


@torch.no_grad()
def validation(a0_model, f03, correction, dataset, ids, args, device):
    errors = torch.zeros(2,device=device,dtype=torch.float64)
    count = rows = 0
    for x, marks, y in batches(dataset,ids,args,device):
        anchor, point = confidence_forecast(a0_model,f03,correction,x,marks)
        errors[0] += (anchor-y).square().sum(dtype=torch.float64)
        errors[1] += (point-y).square().sum(dtype=torch.float64)
        count += y.numel()
        rows += len(y)
    if rows!=len(ids) or not count:
        raise ValueError("VAL loader lost windows")
    result = (errors/count).tolist()
    if not all(math.isfinite(value) for value in result):
        raise FloatingPointError("nonfinite VAL forecast")
    return result


@torch.no_grad()
def evaluate(a0_model, f03, correction, dataset, ids, args, device, *, method=METHOD):
    from utils.fpem_evaluation import ForecastMetricAccumulator, prepare_forecast_batch

    scores = {name:ForecastMetricAccumulator() for name in ("F03",method)}
    rows = 0
    for x, marks, y in batches(dataset,ids,args,device):
        forecasts = confidence_forecast(a0_model,f03,correction,x,marks)
        truth = y.cpu().numpy()
        for accumulator, point in zip(scores.values(),forecasts):
            pred, target, _ = prepare_forecast_batch(point.cpu().numpy(),truth,dataset,
                    pred_len=args.pred_len,features=args.features,inverse=False)
            accumulator.update(pred,target)
        rows += len(y)
    if rows!=len(ids) or not rows:
        raise ValueError("evaluation did not cover all TSLib windows")
    return {name:{"mse":float(value["mse"]),"mae":float(value["mae"]),"rows":rows}
            for name,accumulator in scores.items() for value in [accumulator.result()]}


def train_confidence(cli,a0_model,f03,train,train_ids,q,val,val_ids,args,device):
    if any(model.training or any(p.requires_grad for p in model.parameters()) for model in (a0_model,f03)):
        raise ValueError("A0 history encoder and FOIL forecast must both be frozen")
    mse_only = getattr(cli,"objective","confidence") == "mse_only"
    if mse_only:
        x, marks, _ = next(batches(train,train_ids[:1],args,device))
        input_dim = confidence_design(a0_model,x,marks).shape[-1]
        exog_dim = 2*marks.shape[-1] if a0_model.exog_enabled else 0
        mass = None
    else:
        print(f"Computing shared affine-loss TRAIN centers once: {len(train_ids)} windows, {q.shape[1]} environments",flush=True)
        mean_z, mean_residual, mass, exog_dim = train_centers(a0_model,f03,train,train_ids,q,args,device)
        input_dim = mean_z.shape[-1]
        weights = q.detach().to(device="cpu",dtype=torch.float32)
        mass_device = mass.to(device=device,dtype=torch.float32)
    correction = LinearVariationCorrection(input_dim,args.pred_len,exog_dim).to(device)
    optimizer = torch.optim.Adam(correction.parameters(),lr=cli.lr,weight_decay=1e-4)
    best, best_epoch, trace = math.inf, 0, []
    for epoch in range(cli.epochs+1):
        correction.eval()
        anchor, score = validation(a0_model,f03,correction,val,val_ids,args,device)
        trace.append({"epoch":epoch,"f03_val_mse":anchor,"val_mse":score})
        method = MSE_METHOD if mse_only else METHOD
        print(f"{method} epoch={epoch} VAL MSE={score:.8g} (F03={anchor:.8g})",flush=True)
        if score < best-1e-10:
            best, best_epoch = score, epoch
            state = {name:weight.detach().cpu().clone() for name,weight in correction.state_dict().items()}
        if epoch==cli.epochs or epoch-best_epoch>=cli.patience:
            break
        correction.train()
        train_count = 0
        loss_stats = None
        for x,marks,y,index in train_batches(train,train_ids,args,device,cli.seed+epoch):
            with torch.no_grad():
                target = y-f03(x,marks)
                design = confidence_design(a0_model,x,marks)
            delta = correction(design).transpose(1,2)
            if mse_only:
                loss = (delta-target).square().mean()
                info = {"residual_mse":loss.detach()}
            else:
                alignment = ((mean_residual-correction(mean_z)).square().mean()
                             if cli.env_center else delta.new_zeros(()))
                loss, info = confidence_variation_loss(delta,target,weights[index].to(device),mass_device,len(weights),
                        balance=cli.env_balance,center=cli.env_center,shrinkage=cli.conf_shrinkage,
                        center_loss=alignment)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite linear correction loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            diagnostics = torch.stack(tuple(info.values())).double()*len(y)
            loss_stats = diagnostics if loss_stats is None else loss_stats+diagnostics
            train_count += len(y)
        if train_count!=len(train_ids):
            raise ValueError("TRAIN fitting loader lost windows")
        mean_losses = (loss_stats/train_count).tolist()
        if not all(math.isfinite(value) for value in mean_losses):
            raise FloatingPointError("nonfinite linear correction diagnostics")
        trace[-1]["next_epoch_train"] = dict(zip(info,mean_losses))
    correction.load_state_dict(state,strict=True)
    return correction.eval().requires_grad_(False), best_epoch, trace, (mass.tolist() if mass is not None else None)


def run_binding(cli):
    binding = {"method":FORMAT,"job":cli.job_id,"f03_sha256":cli.f03_sha256,"a0_sha256":cli.a0_sha256,
               "seed":cli.seed,"epochs":cli.epochs,"patience":cli.patience,"lr":cli.lr,
               "batch_size":cli.extract_batch_size}
    if getattr(cli,"objective","confidence") == "mse_only":
        return {**binding,"method":MSE_FORMAT,"objective":"mse_only"}
    return {**binding,"env_balance":cli.env_balance,"env_center":cli.env_center,
                      "conf_shrinkage":cli.conf_shrinkage}


def main(cli):
    from tools.fpem_tslib_data import datasets_and_loaders

    output = Path(cli.output)
    model_file, metrics_file, marker_file = (output/name for name in ("checkpoint.pt","metrics.json","complete.json"))
    binding = run_binding(cli)
    mse_only = getattr(cli,"objective","confidence") == "mse_only"
    method = MSE_METHOD if mse_only else METHOD
    if marker_file.is_file():
        marker = read_json(marker_file)
        if (marker.get("binding")==binding and model_file.is_file() and metrics_file.is_file()
                and marker.get("metrics_sha256")==file_sha256(metrics_file)
                and marker.get("checkpoint_sha256")==file_sha256(model_file)):
            print(f"{method} already complete: {output}",flush=True)
            return
        raise ValueError(f"existing marked output differs from requested experiment: {output}")
    device = torch.device("cpu" if cli.gpu<0 else f"cuda:{cli.gpu}")
    if device.type=="cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(cli.seed)
    a0, source, history, f03, args, train_ids, q = open_case(cli,device,load_environment=not mse_only)
    train_base, train, _ = datasets_and_loaders(args,"train")
    val_base, val, _ = datasets_and_loaders(args,"val")
    val_ids = np.arange(len(val_base),dtype=np.int64)
    if mse_only:
        train_ids = np.arange(len(train_base),dtype=np.int64)
    if not np.array_equal(train_ids,np.arange(len(train_base))) or min(len(train_ids),len(val_ids))<1:
        raise ValueError("archived TRAIN EIIL must align with the full TRAIN loader; VAL must be nonempty")
    head, epoch, trace, mass = train_confidence(cli,history,f03,train,train_ids,q,val,val_ids,args,device)
    del q

    archived = read_json(source.checkpoint.parent/"metrics.json")
    val_scores = evaluate(history,f03,head,val,val_ids,args,device,method=method)
    matches_baseline(archived["val"],val_scores["F03"],"VAL")
    test_base, test, _ = datasets_and_loaders(args,"test")
    test_scores = evaluate(history,f03,head,test,np.arange(len(test_base),dtype=np.int64),args,device,method=method)
    matches_baseline(archived["test"],test_scores["F03"],"TEST")
    output.mkdir(parents=True,exist_ok=True)
    temporary = output/f".checkpoint.{os.getpid()}.pt"
    checkpoint = {"format":binding["method"],"head_config":head.config,"head_state_dict":head.cpu().state_dict(),
                  "uses_test_environment":False,"history_design":"frozen_a0_repr_observed_context_v1",
                  "a0_checkpoint":str(a0.checkpoint),"a0_sha256":a0.sha256,
                  "f03_checkpoint":str(source.checkpoint),"f03_sha256":source.sha256}
    if mse_only:
        checkpoint["objective"] = "mse_only"
    torch.save(checkpoint,temporary)
    temporary.replace(model_file)
    metrics = {"job":cli.job_id,"backbone":cli.backbone,"dataset":cli.dataset,"pred_len":cli.pred_len,
               "exog":cli.exog,"seed":cli.seed,"frozen_f03_run":cli.f03_run,"f03_sha256":source.sha256,
               "a0_sha256":a0.sha256,"r3_training":"mse_only" if mse_only else "environment_confidence",
               "uses_test_environment":False,
               "selection":"VAL_ONLY_TEST_REPORT_ONLY","metric_space":"dataset_standardized","test_stride":1,
               "train_rows":len(train_ids),"selected_epoch":epoch,"fallback_to_f03":epoch==0,
               "lr":cli.lr,"epoch_budget":cli.epochs,
               "trace":trace,"val":val_scores,"test":test_scores,
               "peak_cuda_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None}
    if mse_only:
        metrics["objective"] = "mse_only"
    else:
        metrics.update(environment_artifact=source.provenance["environment_artifact"],
                       teacher_sha256=source.provenance["teacher_sha256"],train_environment_soft_mass=mass,
                       env_balance=cli.env_balance,env_center=cli.env_center,conf_shrinkage=cli.conf_shrinkage,
                       center_protocol="single_streamed_full_TRAIN_pass_FP64")
    write_json(metrics_file,metrics)
    write_json(marker_file,{"job":cli.job_id,"f03_sha256":source.sha256,"binding":binding,
                           "checkpoint_sha256":file_sha256(model_file),"metrics_sha256":file_sha256(metrics_file)})
    print(f"{method} complete: {output}; TEST MSE {test_scores['F03']['mse']:.6f} -> "
          f"{test_scores[method]['mse']:.6f}",flush=True)


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("registry","dataset-root","dataset","backbone","exog","a0-run","a0-sha256",
                 "f03-run","f03-sha256","output","job-id"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--pred-len",required=True,type=int)
    parser.add_argument("--seed",default=2021,type=int)
    parser.add_argument("--gpu",default=0,type=int)
    parser.add_argument("--batch-size",dest="extract_batch_size",default=8,type=int)
    parser.add_argument("--num-workers",default=0,type=int)
    parser.add_argument("--root-path")
    parser.add_argument("--epochs",default=6,type=int)
    parser.add_argument("--patience",default=3,type=int)
    parser.add_argument("--lr",default=.001,type=float)
    parser.add_argument("--env-balance",default=.1,type=float)
    parser.add_argument("--env-center",default=.05,type=float)
    parser.add_argument("--conf-shrinkage",default=1.,type=float)
    parser.add_argument("--objective",choices=("confidence","mse_only"),default="confidence")
    parser.set_defaults(data_path=None,a0_config=None,a0_epochs=None,a0_lr=None,
                        inverse=False,lradj="type1",periodic_mode="dataset")
    args=parser.parse_args(argv)
    floats=(args.lr,args.env_balance,args.env_center,args.conf_shrinkage)
    if (min(args.epochs,args.patience,args.extract_batch_size,args.pred_len)<=0 or args.num_workers<0
            or not all(map(math.isfinite,floats)) or args.lr<=0 or min(floats[1:])<0):
        parser.error("invalid confidence optimization settings")
    return args


if __name__=="__main__":
    main(parse_args())
