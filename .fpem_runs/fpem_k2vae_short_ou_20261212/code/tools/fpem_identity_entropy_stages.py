"""Original binary EIIL -> frozen safe F03 -> probability-weighted R3.

The existing F03 objective/selection implementation is reused verbatim. All
training uses the caller's TRAIN record; `val` is the only default selector.
For probability fitting the caller must supply a purged earlier TRAIN prefix.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from models.predictive_env.eiil3_linear_correction import EnvironmentLinearCorrection, correction_design
from models.predictive_env.original_eiil import (
    ORIGINAL_EIIL_ENV_NUM, ORIGINAL_EIIL_PROTOCOL, ORIGINAL_EIIL_GRADIENT_TYPE,
    ORIGINAL_EIIL_LR, ORIGINAL_EIIL_STEPS, ORIGINAL_EIIL_SOURCE, fit_original_eiil,
)
from models.predictive_env.entropy_weighted_r3 import (
    collision_r3_loss, effective_correction_weights, entropy_weighted_r3_loss,
    normalized_environment_entropy, normalized_square_concentration, validate_environment_probabilities,R3_WEIGHTINGS,
)
from tools.fpem_ablation_stages import (_stage_cli, _head_state, _validated_data, _fit_safe_head,
                                        _device, forecast, mse_mae, dump)


SCHEMA = "fpem_identity_entropy_v1"
VARIANTS = ("A0", "F03", "R3", "F03+R3", "R3trick", "shuffle")
SPACES = ("A", "val", "test")


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _grid(text, positive=False):
    values = [float(x) for x in str(text).split(",")]
    if not values or any(not np.isfinite(x) or x < 0 or (positive and x == 0) for x in values):
        raise ValueError("invalid search grid")
    return tuple(dict.fromkeys(values))


def window_keys(record, channels):
    key = np.asarray(record["key"], np.float32)
    if key.ndim != 2 or key.shape[1] != 64 or len(key) % channels:
        raise ValueError("record must be consecutive [window,channel,64] keys")
    if "channel" in record and not np.array_equal(record["channel"], np.tile(np.arange(channels), len(key)//channels)):
        raise ValueError("record channel ordering is inconsistent")
    if "start" in record:
        rows = np.asarray(record["start"]).reshape(-1, channels)
        if not (rows == rows[:, :1]).all() or not (np.diff(rows[:, 0]) > 0).all():
            raise ValueError("record sample starts must be ordered whole windows")
    return key.reshape(-1, channels, 64)


class _ShiftedForecast:
    """Chunked native forecasts when the record only retains centered rows."""
    def __init__(self, values, shift, windows, channels):
        self.values=np.asarray(values,np.float32).reshape(windows,channels,-1)
        self.shift=np.asarray(shift,np.float32)
        if self.shift.ndim:
            self.shift=self.shift.reshape(windows,channels,1)
        self.shape=(windows,self.values.shape[-1],channels)

    def __getitem__(self, index):
        shift=self.shift[index] if self.shift.ndim else self.shift
        return (self.values[index]+shift).transpose(0,2,1)


def teacher_from_record(record, channels, cli, *, source_split="train"):
    """Author scalar probe uses the actual dataset-scale A0, not shift-free output."""
    window_keys(record, channels)
    n = len(record["a0"]) // channels
    shift = record.get("shift", 0.)
    def seq(native, centered):
        if native in record:
            return np.asarray(record[native],np.float32).reshape(n,channels,-1).transpose(0,2,1)
        return _ShiftedForecast(record[centered],shift,n,channels)
    return fit_original_eiil(seq("a0_native", "a0"), seq("truth_native", "y"),
        env_num=getattr(cli,"env_num",ORIGINAL_EIIL_ENV_NUM),steps=getattr(cli,"eiil_steps",ORIGINAL_EIIL_STEPS),
        lr=getattr(cli,"eiil_lr",ORIGINAL_EIIL_LR),balance_weight=getattr(cli,"eiil_balance",0.),seed=cli.seed,
        sample_id=np.asarray(record["start"])[::channels],source_split=source_split,device=_device(cli))


def _router_settings(cli):
    return {"epochs":cli.router_epochs, "lr":cli.router_lr, "seed":cli.seed,
            "batch_size":256, "hidden_dim":64, "weight_decay":1e-4,
            "max_batch_elements":2_000_000}


def environment_signature(cli, key, args, *, a0_sha256, data_sha256,
                          normalization, train_scope):
    """Bind one TRAIN-only Q + history router to all inputs that affect fitting."""
    return {"a0_sha256":a0_sha256, "data_sha256":data_sha256,
            "dataset":key.dataset, "seq_len":int(args.seq_len),
            "pred_len":int(args.pred_len), "channels":int(args.enc_in),
            "env_num":int(getattr(cli,"env_num",ORIGINAL_EIIL_ENV_NUM)),
            "algorithm":ORIGINAL_EIIL_PROTOCOL,
            "gradient_type":ORIGINAL_EIIL_GRADIENT_TYPE,
            "reference_source":ORIGINAL_EIIL_SOURCE,
            "probe":"scalar_one", "assignment_parameterization":"single_logit_sigmoid_complement",
            "gradient_normalization":"all_train_windows", "optimizer":"Adam_autograd", "dtype":"float32",
            "steps":int(getattr(cli,"eiil_steps",ORIGINAL_EIIL_STEPS)), "lr":float(getattr(cli,"eiil_lr",ORIGINAL_EIIL_LR)),
            "balance_weight":float(getattr(cli,"eiil_balance",0.)), "entropy_weight":0., "seed":int(cli.seed),
            "router":{**_router_settings(cli), "key_dim":64},
            "history_feature_protocol":"history_key_mean_var_eps1e-5_linear64_v1",
            "normalization":normalization, "train_scope":train_scope,
            "data_preprocessing":{name:getattr(args,name,None) for name in
                    ("data","features","target","freq","label_len","periodic_mode","exog_enabled")}}


def prepare_environment(registry_root, key, train_record, args, cli, *,
                        a0_sha256, data_sha256, normalization, train_scope,
                        source_split="train"):
    """The only formal discovery entry: reuse or fit full EIIL and router together."""
    if source_split != "train":
        raise ValueError("environment discovery and router fitting require TRAIN")
    from utils.fpem_environment_artifacts import get_or_fit_environment
    from models.predictive_env.identity_tensor_eiil import fit_history_router, router_checkpoint
    c = int(args.enc_in)
    keys = window_keys(train_record,c)
    ids = np.asarray(train_record["start"])[::c]
    if train_record["a0"].shape != (len(ids)*c,int(args.pred_len)):
        raise ValueError("TRAIN A0 must have aligned full future outputs")
    signature = environment_signature(cli,key,args,a0_sha256=a0_sha256,
                data_sha256=data_sha256,normalization=normalization,train_scope=train_scope)
    if getattr(cli,"r3_training","routed")=="predictive_factors":
        from utils.fpem_environment_artifacts import get_or_fit_teacher
        return get_or_fit_teacher(registry_root,key,signature,ids,
                                  lambda:teacher_from_record(train_record,c,cli,source_split="train"))
    def fit():
        teacher, info = teacher_from_record(train_record,c,cli,source_split="train")
        router, router_info = fit_history_router(keys,teacher,source_split="train",**_router_settings(cli))
        return teacher, router_checkpoint(router,router_info), {"teacher":info,"router":router_info}
    return get_or_fit_environment(registry_root,key,signature,ids,fit)


def _route(router, record, channels):
    from models.predictive_env.identity_tensor_eiil import route_history_router
    return np.asarray(route_history_router(router, window_keys(record, channels)), np.float32)


def _fit_router(cli, records, teacher, channels, path, *, checkpoint=None, spaces=SPACES):
    from models.predictive_env.identity_tensor_eiil import fit_history_router, router_checkpoint, load_history_router
    if checkpoint is None:
        router, info = fit_history_router(window_keys(records["A"], channels), teacher,
                source_split="train", **_router_settings(cli))
        checkpoint = router_checkpoint(router, info)
    else:
        router = load_history_router(checkpoint)
        if router.env_num != teacher.shape[1]:
            raise ValueError("frozen Router K differs from TRAIN teacher")
        info = {**(checkpoint.get("fit_info") or {}), "frozen_shared_router":True}
    router.eval().requires_grad_(False)
    q = {space: _route(router, records[space], channels) for space in spaces}
    path.mkdir(parents=True, exist_ok=False)
    dump(path / "router.json", info)
    return q, checkpoint, info


def _as_sequence(flat, c):
    return flat.reshape(-1, c, flat.shape[-1]).transpose(0, 2, 1)


def _correction(model, record, anchor, q, indices, channels, device,
                weighting="entropy"):
    rows = (np.asarray(indices)[:, None]*channels + np.arange(channels)[None]).reshape(-1)
    x = torch.from_numpy(correction_design(anchor[rows], record["key"][rows])).to(device)
    weights = torch.from_numpy(q[indices]).to(device)
    effective = effective_correction_weights(weights, weighting)
    candidates, delta, _ = model(x, effective.repeat_interleave(channels, dim=0))
    return rows, delta, candidates, weights


@torch.no_grad()
def correction_predictions(model, record, anchor, q, channels, device, *,
                           experts=False, window_batch=64, weighting="entropy"):
    correction, candidates = [], []
    model.eval()
    window_batch = min(window_batch, max(1, 1024//channels))
    for ids in np.array_split(np.arange(len(q)), max(1, (len(q)+window_batch-1)//window_batch)):
        _, delta, cand, _ = _correction(model, record, anchor, q, ids, channels,
                                      device, weighting=weighting)
        correction.append(delta.cpu().numpy())
        if experts:
            candidates.append(cand.cpu().numpy())
    return np.concatenate(correction), (np.concatenate(candidates) if experts else None)


def _fit_entropy_r3(cli, records, q, anchor, channels, path, *, fit_anchor=None):
    """Keep existing linear/tanh experts; exact sample loss on complete windows."""
    weighting = getattr(cli, "r3_weighting", "entropy")
    if weighting not in R3_WEIGHTINGS:
        raise ValueError(f"r3_weighting must be one of {R3_WEIGHTINGS}")
    device = _device(cli)
    train = records["A"]
    fit_anchor = anchor["A"] if fit_anchor is None else fit_anchor
    selection = cli.selection_split
    selected = records[selection]
    path.mkdir(parents=True, exist_ok=False)
    window_batch = max(1, cli.batch_size // channels)
    best, trials = None, []
    lambdas = (_grid(getattr(cli, "r3_entropy_lambdas", "0.1,1"))
               if weighting == "entropy" else (0.,))
    for lam in lambdas:
        for lr in _grid(cli.variation_lrs, positive=True):
            torch.manual_seed(cli.seed)
            input_dim = correction_design(anchor["A"][:1], train["key"][:1]).shape[1]
            model = EnvironmentLinearCorrection(input_dim, train["y"].shape[1], q["A"].shape[1]).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
            trace = []
            for epoch in range(cli.epochs + 1):
                delta, _ = correction_predictions(model, selected, anchor[selection],
                    q[selection], channels, device, weighting=weighting)
                score = mse_mae(anchor[selection] + delta, selected["y"])["mse"]
                info = dict(lr=lr, lambda_r=lam, r3_weighting=weighting,
                            epoch=epoch, selection_mse=score,
                            selection_split=selection, tanh_gate=model.g.detach().tanh().cpu().tolist())
                trace.append(info)
                if best is None or score < best[0] - 1e-10:
                    best = (score, _cpu_state(model), dict(info))
                if epoch == cli.epochs:
                    break
                model.train()
                total, count = {}, 0
                order = np.random.RandomState(cli.seed + epoch).permutation(len(q["A"]))
                for offset in range(0, len(order), window_batch):
                    ids = order[offset:offset+window_batch]
                    rows, delta, _, weights = _correction(
                        model, train, anchor["A"], q["A"], ids, channels,
                        device, weighting=weighting)
                    base = torch.from_numpy(fit_anchor[rows]).to(device)
                    target = torch.from_numpy(train["y"][rows]).to(device)
                    def seq(tensor):
                        return tensor.reshape(len(ids), channels, -1).transpose(1, 2)
                    if weighting != "entropy":
                        loss, diagnostics = collision_r3_loss(
                            seq(delta),seq(base),seq(target),weights)
                    else:
                        loss, diagnostics = entropy_weighted_r3_loss(
                            seq(delta),seq(base),seq(target),weights,lam)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("nonfinite R3 loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    for name, value in diagnostics.items():
                        total[name] = total.get(name, 0.) + float(value)*len(ids)
                    count += len(ids)
                info["train_diagnostics"] = {k:v/count for k,v in total.items()}
            trials.append({"lr": lr, "lambda_r": lam,
                           "r3_weighting":weighting, "trace": trace})
            dump(path / "search.json", {"trials": trials, "selected": best[2]})
    state, info = best[1], best[2]
    info["objective"] = {"collision":"sample_mean(MSE(invariant + sum(q^2*experts), truth))",
        "concentration":"sample_mean(MSE(invariant + C(q)*sum(q*experts), truth))",
        "entropy":"sample_mean((1-U_env)*MSE + lambda_r*U_env*correction_energy)"}[weighting]
    info["epoch_zero_recovers_anchor"] = True
    return state, info


def _full_records(cli, data, channels, context):
    """Validate raw-dataset/sample-ID alignment without retaining giant A0 H designs."""
    from tools.fpem_full_model_f03 import predict_full_f03
    if context is None:
        raise ValueError("full-model F03 needs the original frozen A0, datasets and ordered sample IDs")
    model=context["a0_model"]
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("reference A0 must remain frozen")
    records={}
    for space in SPACES:
        record=dict(data[space]); keys=window_keys(record,channels)
        ids=np.asarray(context["sample_ids"][space],np.int64)
        if not np.array_equal(ids,np.asarray(record["start"])[::channels]) or len(ids)!=len(keys):
            raise ValueError(f"{space}: raw dataset IDs differ from cached A0 rows")
        for name in ("a0","y","shift"):
            record[name]=np.asarray(record[name],np.float32)
        if (record["a0"].ndim!=2 or record["a0"].shape!=record["y"].shape
                or record["a0"].shape[0]!=len(ids)*channels or record["shift"].shape!=(len(ids)*channels,1)):
            raise ValueError(f"{space}: malformed full-window A0 record")
        if not all(np.isfinite(record[field]).all() for field in ("a0","y","shift","key")):
            raise ValueError(f"{space}: nonfinite full-window record")
        records[space]=record
    # Check the genuine raw-dataset model path agrees with the A0 cache.
    head=records["A"]
    count=min(4,getattr(cli,"f03_full_batch_size",None) or 8,len(context["sample_ids"]["A"]))
    native=predict_full_f03(model,context["datasets"]["A"],context["sample_ids"]["A"][:count],
        _device(cli),head["a0"].shape[1],max(1,count),num_workers=0)
    reference=(head["a0"][:count*channels]+head["shift"][:count*channels])
    gap=float(np.max(np.abs(native.transpose(0,2,1).reshape(reference.shape)-reference)))
    if gap>1e-3:
        raise ValueError(f"raw A0 forecast does not match its frozen cache ({gap})")
    return records,gap


def attach_full_f03_prediction(record,bundle,a0_model,dataset,ids,device,*,pred_len,batch_size,num_workers=0,model=None,output_path=None):
    """Add selected F03 forecast in the original A0-centered coordinates for frozen R3/Flow."""
    components=bundle.get("components",{})
    if "full_model" not in components:
        return record
    from tools.fpem_full_model_f03 import load_full_f03,iter_full_f03_predictions
    if model is None:
        model=load_full_f03(a0_model,components["full_model"])
    c=int(bundle["channels"])
    if not np.array_equal(np.asarray(ids),np.asarray(record["start"])[::c]):
        raise ValueError("full F03 prediction sample IDs differ from point record")
    shape=(len(ids)*c,pred_len)
    if output_path is not None:
        import shutil
        output_path=Path(output_path)
        if shutil.disk_usage(output_path.parent).free < int(np.prod(shape))*4+16*2**20:
            raise OSError("insufficient temporary storage for streamed full F03 predictions; set --scratch-dir or train/val stride")
        centered=np.lib.format.open_memmap(output_path,mode="w+",dtype=np.float32,shape=shape)
    else:
        centered=np.empty(shape,np.float32)
    cursor=0
    for native in iter_full_f03_predictions(model,dataset,ids,device,pred_len,batch_size,num_workers):
        if native.shape[1:]!=(pred_len,c):
            raise ValueError("full F03 forecast must be [N,T,C]")
        end=cursor+len(native)*c
        centered[cursor:end]=native.transpose(0,2,1).reshape(-1,pred_len)-record["shift"][cursor:end]
        cursor=end
    if cursor!=shape[0]:
        raise AssertionError("full F03 prediction rows do not match cached windows")
    return {**record,"f03":centered}


def run_identity_entropy_stages(cli, data, meta, head, teacher, channels, variants, *, router_payload=None,full_context=None):
    """Return self-contained selected bundles; never fit on VAL/TEST labels."""
    requested = tuple(dict.fromkeys(variants))
    if not requested or any(name not in VARIANTS for name in requested):
        raise ValueError(f"identity entropy variants must be drawn from {VARIANTS}")
    root = Path(cli.output)/"identity_entropy_stages"
    root.mkdir(parents=True, exist_ok=False)
    settings = _stage_cli(cli, root)
    scope=getattr(settings,"f03_scope","head")  # direct historical API compatibility
    if scope not in ("head","full"):
        raise ValueError("f03_scope must be head or full")
    c=int(channels)
    original = _head_state(head) if scope=="head" else None
    records,init_error=(_validated_data(data,original) if scope=="head" else _full_records(settings,data,c,full_context))
    weighting = getattr(settings, "r3_weighting", "entropy")
    training = getattr(settings, "r3_training", "routed")
    factor_mode = training == "predictive_factors"
    confidence_mode = training == "environment_confidence"
    guided_r3 = training != "routed"
    environment_free = guided_r3 or getattr(settings, "flow_family", None) == "environment_guided"
    if environment_free and not guided_r3 and set(requested) & {"R3","F03+R3","R3trick","shuffle"}:
        raise ValueError("environment-free point evaluation requires a shared R3")
    if weighting not in R3_WEIGHTINGS:
        raise ValueError(f"r3_weighting must be one of {R3_WEIGHTINGS}")
    for space in SPACES:
        window_keys(records[space], c)
    teacher = np.asarray(teacher, np.float32)
    env_num = int(getattr(settings,"env_num",ORIGINAL_EIIL_ENV_NUM))
    if env_num!=ORIGINAL_EIIL_ENV_NUM:
        raise ValueError("new EIIL stages require the two author-style environments")
    if teacher.shape != (len(records["A"]["a0"])//c, env_num):
        raise ValueError("teacher must be [N,K], not variable-level q")
    validate_environment_probabilities(torch.from_numpy(teacher))
    if meta.get("environment_artifact") and router_payload is None and not factor_mode:
        raise ValueError("a shared environment artifact requires its frozen Router payload")
    provenance = {"A0_sha256": meta["A0_sha256"], "point_protocol": "identity_entropy",
                  "teacher_sha256": meta.get("q_sha256"), "A0_init_max_error": init_error,
                  "environment_artifact":meta.get("environment_artifact"),
                  "router_sha256":meta.get("router_sha256"),
                  "environment_protocol":ORIGINAL_EIIL_PROTOCOL,
                  "env_num":env_num, "r3_training":training,
                  "f03_scope":scope,
                  "f03_objective":getattr(settings,"f03_objective","soft_irm") if scope=="full" else "soft_irm_head",
                  "selection_protocol": "TEST_SELECTED_EXPLORATORY_NOT_INDEPENDENT" if settings.selection_split == "test" else "VAL_SELECTED_TEST_REPORT_ONLY",
                  "router_semantics": ("TRAIN EIIL teacher directly" if factor_mode else
                                       "only F03 TRAIN optimization" if environment_free else
                                       "one history-only q per multivariate window"),
                  "training_order": "F03_then_R3_frozen_F03",
                  "r3_weighting":weighting,
                  "r3_inference": ("linear correction from frozen history features" if confidence_mode else
                                   "signed predictive factors times shared correction basis" if factor_mode else
                                   "shared history-only correction" if guided_r3 else {
                                   "collision":"sum(q^2*delta), no normalization or entropy gate",
                                   "concentration":"C(q)*sum(q*delta), C(q)=(K*sum(q^2)-1)/(K-1), no entropy loss",
                                   "entropy":"sum(q*delta), no extra gate"}[weighting])}
    outputs = {}
    factor_checkpoint = factor_info = activation = None
    if factor_mode:
        from tools.fpem_predictive_factors import fit_factor_projector, predict_factors
        factor_checkpoint,factor_info=fit_factor_projector(settings,records["A"],records["val"],
                                                          teacher,c,root/"predictive_factors")
        activation={space:predict_factors(factor_checkpoint,records[space],c,_device(settings))
                    for space in ("A","val")}

    def pack(name, components, selected, extra=None):
        if factor_mode:
            components={**components,"predictive_factors":factor_checkpoint}
            extra={**(extra or {}),"predictive_factor_selection":factor_info}
        bundle = {"schema":SCHEMA, "variant":name, "A0_sha256":meta["A0_sha256"],
                "channels":c, "env_num":env_num, "r3_weighting":weighting,"f03_scope":scope,
                "components":components, "selection":selected,
                "provenance":{**provenance, **(extra or {})}}
        outputs[name] = bundle
        return bundle
    a0 = {space: records[space]["a0"] for space in SPACES}
    main_variants = set(requested) - {"A0", "shuffle"}
    main_f03=None; shuffled_f03=None
    def fit_r3(q, supervision, anchor, path, fit_anchor=None):
        if factor_mode:
            from tools.fpem_predictive_factors import fit_factor_correction
            state,info=fit_factor_correction(settings,records,supervision,anchor,activation,c,path,fit_anchor=fit_anchor)
            return {"factor_correction":state},info
        if guided_r3:
            from tools.fpem_guided_r3 import fit_guided_r3
            state, info = fit_guided_r3(settings, records, supervision, anchor, c, path, fit_anchor=fit_anchor)
            return {"shared_r3":state}, info
        state, info = _fit_entropy_r3(settings, records, q, anchor, c, path, fit_anchor=fit_anchor)
        return {"r3":state}, info

    def learn_f03(q,path):
        if scope=="head":
            q_flat={space:np.repeat(value,c,axis=0) for space,value in q.items()}
            q_flat.update({s:q_flat["A"] for s in ("B1","B2","C")})
            forecasts,state,info=_fit_safe_head(settings,records,q_flat,original,path)
            return forecasts,{"head":state},info
        from tools.fpem_full_model_f03 import fit_full_model_f03,load_full_f03
        state,info=fit_full_model_f03(settings,full_context["a0_model"],full_context["datasets"],
                    full_context["sample_ids"],q,_device(settings),path,pred_len=records["A"]["a0"].shape[1])
        spec={"components":{"full_model":state},"channels":c}
        model=load_full_f03(full_context["a0_model"],state)
        scratch=full_context.get("scratch")
        forecasts={space:attach_full_f03_prediction(records[space],spec,full_context["a0_model"],
                    full_context["datasets"][space],full_context["sample_ids"][space],_device(settings),
                    pred_len=records[space]["a0"].shape[1],batch_size=getattr(settings,"f03_full_batch_size",None) or min(settings.batch_size,8),
                    num_workers=getattr(settings,"num_workers",0),model=model,
                    output_path=(Path(scratch)/f"f03_{path.parent.name}_{space}.npy" if scratch else None))["f03"] for space in SPACES}
        return forecasts,{"full_model":state},info
    if main_variants or ("A0" in requested and router_payload is not None):
        need_f03 = bool(main_variants & {"F03", "F03+R3", "R3trick"})
        q, router_parts, router_info = None, {}, {}
        if factor_mode:
            q={"A":teacher}
        elif not environment_free or need_f03:
            q, router, router_info = _fit_router(settings, records, teacher, c, root/"router",
                         checkpoint=router_payload, spaces=("A",) if environment_free else SPACES)
            if not environment_free:
                router_parts = {"router":router}
        if "A0" in requested:
            pack("A0",router_parts,{})
        f03 = f03_components = f03_info = None
        if need_f03:
            f03,f03_components,f03_info=learn_f03(q,root/"F03")
            main_f03=f03
        if "F03" in main_variants:
            pack("F03", {**f03_components, **router_parts}, f03_info["selected"])
        for name, anchor in (("R3", a0), ("F03+R3", f03), ("R3trick", a0)):
            if name not in main_variants:
                continue
            r3, selected = fit_r3(q, teacher, anchor,
                    root/name, fit_anchor=f03["A"] if name == "R3trick" else None)
            components = {**router_parts, **r3}
            if name == "F03+R3":
                components.update(f03_components)
                selected = {"F03":f03_info["selected"], "R3":selected}
            elif name == "R3trick":
                components.update({"fit_"+k:v for k,v in f03_components.items()})
            pack(name, components, selected, {"router_training":router_info,
                "R3_training_anchor":"F03" if name in ("F03+R3", "R3trick") else "A0",
                "R3_inference_anchor":"F03" if name == "F03+R3" else "A0"})
    elif "A0" in requested:
        pack("A0",{}, {})
    if "shuffle" in requested:
        # Preserve contiguous blocks of teacher labels and total class mass.
        block = max(1, records["A"]["y"].shape[1])
        blocks = [np.arange(i, min(i+block, len(teacher))) for i in range(0, len(teacher), block)]
        if len(blocks)<2:
            raise ValueError("shuffle needs at least two history blocks")
        shuffled = teacher[np.concatenate([blocks[i] for i in np.random.RandomState(settings.seed+91).permutation(len(blocks))])]
        path = root/"shuffle"; path.mkdir()
        if factor_mode:
            q={"A":shuffled}
        else:
            q, router, router_info = _fit_router(settings, records, shuffled, c, path/"router",
                                                 spaces=("A",) if environment_free else SPACES)
        f03, f03_components, info = learn_f03(q,path/"F03")
        shuffled_f03=f03
        r3, r3_info = fit_r3(q, shuffled, f03, path/"R3")
        pack("shuffle", {**({} if environment_free else {"router":router}), **r3, **f03_components},
             {"F03":info["selected"], "R3":r3_info}, {"control":(
                 "TRAIN_block_shuffled_F03_and_correction_weights_shared_factors" if factor_mode else
                 "TRAIN_block_shuffled_teacher")})
    for name, bundle in outputs.items():
        prediction = IdentityEntropyPredictor(bundle, a0_sha256=meta["A0_sha256"], device=_device(settings))
        def eval_record(space):
            if "full_model" not in bundle["components"]:
                return records[space]
            selected=shuffled_f03 if name=="shuffle" else main_f03
            return {**records[space],"f03":selected[space]}
        dump(root/(name.replace("+","_plus_")+"_metrics.json"),
             {space:mse_mae(prediction.predict(eval_record(space)), records[space]["y"]) for space in ("val", "test")})
    return outputs


class IdentityEntropyPredictor:
    """Frozen point replay and residual-bank export. Never reads future labels."""
    def __init__(self, bundle, *, a0_sha256, device="cpu"):
        from models.predictive_env.identity_tensor_eiil import load_history_router
        if bundle.get("schema") != SCHEMA or bundle["A0_sha256"] != a0_sha256:
            raise ValueError("wrong bundle schema or immutable A0 SHA")
        self.variant, self.channels, self.device = bundle["variant"], bundle["channels"], torch.device(device)
        self.r3_weighting = bundle.get("r3_weighting",bundle.get(
            "provenance",{}).get("r3_weighting","entropy"))
        if self.r3_weighting not in R3_WEIGHTINGS:
            raise ValueError("unsupported R3 correction weighting in bundle")
        self.components = bundle["components"]
        self.router = load_history_router(self.components["router"]) if "router" in self.components else None
        self.r3 = None
        self.shared_r3 = None
        self.shared_uses_history_repr = False
        self.factor_checkpoint = self.components.get("predictive_factors")
        self.factor_correction = None
        if self.factor_checkpoint is not None:
            from tools.fpem_predictive_factors import load_factor_projector
            self.factor_projector=load_factor_projector(self.factor_checkpoint,self.device)
            if "factor_correction" in self.components:
                from models.predictive_env.predictive_factors import FactorCorrection
                state=self.components["factor_correction"]
                m,t,c=state["basis"].shape
                self.factor_correction=FactorCorrection(m,t,c).to(self.device)
                self.factor_correction.load_state_dict(state,strict=True)
                self.factor_correction.eval().requires_grad_(False)
        if "shared_r3" in self.components:
            from models.predictive_env.environment_guided import SharedVariationCorrection
            state = self.components["shared_r3"]
            if self.router is not None or "r3" in self.components:
                raise ValueError("a shared correction can be replayed without routed components")
            self.shared_uses_history_repr = state.get("head_type") == "environment_confidence"
            if self.shared_uses_history_repr:
                from models.predictive_env.environment_confidence import LinearVariationCorrection
                head = LinearVariationCorrection
            else:
                head = SharedVariationCorrection
            self.shared_r3 = head(**state["config"]).to(self.device)
            self.shared_r3.load_state_dict(state["state_dict"], strict=True)
            self.shared_r3.eval().requires_grad_(False)
        if "r3" in self.components:
            state = self.components["r3"]
            t, d = state["experts.0.weight"].shape
            environments = int(bundle.get("env_num", len(state["g"])))
            if len(state["g"]) != environments or self.router is None or self.router.env_num != environments:
                raise ValueError("R3, Router and bundle environment counts differ")
            self.r3 = EnvironmentLinearCorrection(d, t, environments).to(self.device)
            self.r3.load_state_dict(state); self.r3.eval().requires_grad_(False)

    def details(self, record, *, experts=False, factors=False):
        if "full_model" in self.components:
            if "f03" not in record:
                raise ValueError("full-model F03 replay requires its selected raw-input forecast")
            anchor=np.asarray(record["f03"],np.float32)
            if anchor.ndim!=2 or len(anchor)!=len(record["key"]) or ("a0" in record and anchor.shape!=np.asarray(record["a0"]).shape):
                raise ValueError("full F03 and A0 forecast shape mismatch")
        else:
            anchor = forecast(record, self.components["head"]) if "head" in self.components else np.asarray(record["a0"], np.float32)
        q = _route(self.router, record, self.channels) if self.router is not None else None
        activation=None
        if self.factor_correction is not None or factors:
            from tools.fpem_predictive_factors import predict_factors
            if self.factor_checkpoint is None:
                raise ValueError("the requested factor forecast has no saved projector")
            activation=predict_factors(self.factor_checkpoint,record,self.channels,self.device,
                                       projector=self.factor_projector)
        if self.factor_correction is not None:
            with torch.no_grad():
                correction=self.factor_correction(torch.from_numpy(activation).to(self.device))
                delta=correction.transpose(1,2).cpu().numpy().reshape(anchor.shape)
            candidates=None
        elif self.shared_r3 is not None:
            from tools.fpem_guided_r3 import predict_shared_r3
            delta, candidates = predict_shared_r3(self.shared_r3, record, anchor, self.channels, self.device), None
        else:
            delta, candidates = (correction_predictions(self.r3, record, anchor, q, self.channels,
            self.device, experts=experts, weighting=self.r3_weighting)
                             if self.r3 is not None else (np.zeros_like(anchor), None))
        effective = (effective_correction_weights(
            torch.from_numpy(q),self.r3_weighting).numpy() if q is not None else None)
        collision = ((q*q).sum(1) if q is not None else None)
        concentration=normalized_square_concentration(torch.from_numpy(q)).numpy() if q is not None else None
        # Pure diagnostic: even collision R3 reports normalized Shannon entropy;
        # it does not enter the collision loss or correction.
        entropy = normalized_environment_entropy(torch.from_numpy(q)).numpy() if q is not None else None
        return {"point":anchor+delta, "invariant":anchor, "correction":delta, "q":q, "factors":activation,
                "correction_weights":effective, "experts":candidates,
                "collision_probability":collision, "environment_entropy":entropy,
                "normalized_square_concentration":concentration,
                "environment_confidence":None if entropy is None else 1.-entropy}

    def predict(self, record):
        return self.details(record)["point"]
