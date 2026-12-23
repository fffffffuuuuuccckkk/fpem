"""One resumable four-GPU queue: existing A0 -> EIIL artifacts -> full F03.

DLinear is a separate A0-only matrix. No PatchTST/iTransformer A0 training.
Planning never uses evaluation scores to choose among archived A0 runs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone

from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry, _digest

ROOT=Path(__file__).resolve().parents[1]
HORIZONS=(96,192,336,720)
DATASETS={
    "ETTh1":("all_datasets/ETT-small","ETTh1.csv","h",7,32),
    "ETTh2":("all_datasets/ETT-small","ETTh2.csv","h",7,32),
    "ETTm1":("all_datasets/ETT-small","ETTm1.csv","15min",7,32),
    "ETTm2":("all_datasets/ETT-small","ETTm2.csv","15min",7,32),
    "ExchangeRate":("all_datasets/exchange_rate","exchange_rate.csv","d",8,32),
    "Weather":("all_datasets/weather","weather.csv","10min",21,16),
    "Electricity":("all_datasets/electricity","electricity.csv","h",321,4),
    "Traffic":("all_datasets/traffic","traffic.csv","h",862,2),
    "Solar":("solar","solar_AL.csv","10min",137,16),
}


def now(): return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=str)+"\n",encoding="utf-8")
    os.replace(temporary,path)


def get_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def tensor_digest(state):
    import torch
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        if not torch.is_tensor(tensor): raise ValueError(f"non-tensor in A0 state: {name}")
        value=tensor.detach().cpu().contiguous()
        h.update(json.dumps([name,str(value.dtype),list(value.shape)],separators=(",",":")).encode()+b"\0")
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def case_id(key): return f"{key.dataset}_{key.horizon}_{key.exog}_{key.backbone}_seed{key.seed}"


def inventory_a0(registry):
    from tools.fpem_tslib_data import config_args, load_trusted_checkpoint
    from tools.run_fpem import parse_args
    candidates=[]; errors=[]; aliases=[]
    for path in (registry.root/"A0").glob("*/*/*/*/*/*/checkpoint.pt"):
        dataset,horizon,exog,backbone,seed,run=path.relative_to(registry.root/"A0").parts[:-1]
        if backbone not in ("patchtst","itransformer"): continue
        if not (path.parent/"provenance.json").is_file(): continue
        try:
            key=ArtifactKey(backbone,dataset,int(horizon.split("_",1)[1]),exog,int(seed.split("_",1)[1]))
            rec=registry.resolve_a0(key,run_id=run)
            candidates.append((key,run,rec))
        except Exception as exc:
            errors.append({"checkpoint":str(path),"error":repr(exc)})
    # Prefer immutable non-audit records carrying their original architecture settings.
    candidates.sort(key=lambda item:(item[0].dataset,item[0].horizon,item[0].exog,item[0].backbone,
          item[0].seed,item[1]=="preferred",item[1].endswith("__audit"),item[1]))
    states={}; byte_seen={}; exact_seen={}; jobs=[]; recipe_seeds={}
    for key,run,rec in candidates:
        base=(key.dataset,key.horizon,key.exog,key.backbone)
        if (base,rec.sha256) in byte_seen:
            aliases.append({"checkpoint":str(rec.checkpoint),"kept":byte_seen[base,rec.sha256],"reason":"identical archive SHA"}); continue
        try:
            if rec.sha256 not in states:
                payload=load_trusted_checkpoint(rec.checkpoint)
                if not isinstance(payload,dict) or not isinstance(payload.get("state_dict"),dict):
                    raise ValueError("missing A0 state_dict")
                states[rec.sha256]=(tensor_digest(payload["state_dict"]),payload.get("model_config"))
            weight_sha,source=states[rec.sha256]
            if not isinstance(source,dict):
                source=next((get_json(rec.checkpoint.parent/name) for name in ("base_run_config.json","a0_original_config.json")
                             if (rec.checkpoint.parent/name).is_file()),None)
            if not isinstance(source,dict): raise ValueError("missing archived model configuration")
            cli=parse_args(["--backbone",key.backbone,"--dataset",key.dataset,"--pred-len",str(key.horizon),
                "--exog",key.exog.removeprefix("exog_"),"--seed",str(key.seed),"--run-id","inventory","--gpu","-1"])
            protocol=rec.provenance.get("metadata",{}).get("protocol",rec.provenance.get("protocol",{}))
            args=config_args(source,key,cli,protocol)
            architecture=tuple((name,str(getattr(args,name,None))) for name in
                ("seq_len","enc_in","target","data_path","features","freq","periodic_mode","d_model","d_ff","n_heads","e_layers",
                 "dropout","patch_len","stride","factor","activation","exog_enabled"))
            exact=(base,architecture,weight_sha)
            if exact in exact_seen:
                keep=exact_seen[exact]; byte_seen[base,rec.sha256]=keep
                aliases.append({"checkpoint":str(rec.checkpoint),"kept":keep,"reason":"identical model tensors and configuration"}); continue
            recipe=(base,architecture,tuple((name,str(getattr(args,name,None))) for name in
                ("warmup_epochs","lr","batch_size","train_epochs","learning_rate","patience","lradj")),
                # keep distinct training families; do not merge a legacy reference with a token architecture
                run.removesuffix("__audit"))
            if recipe in recipe_seeds and recipe_seeds[recipe][0]!=key.seed:
                keep=recipe_seeds[recipe][1]; byte_seen[base,rec.sha256]=keep
                aliases.append({"checkpoint":str(rec.checkpoint),"kept":keep,"reason":"same recipe, different seed"}); continue
            c=int(args.enc_in)
            # Conservative on 8-GiB devices, especially channel-independent PatchTST.
            batch=min(int(args.batch_size),32 if c<=32 else (2 if key.backbone=="patchtst" else 4))
            # A singleton would cancel q in every environment's normalized risk.
            full_batch=max(2,min(batch,8 if c<=32 else 2))
            run_id=f"fpem_original_eiil_full_f03_20261207_{rec.sha256[:16]}"
            ident=f"{case_id(key)}_{rec.sha256[:12]}"
            job={"id":ident,"dataset":key.dataset,"horizon":key.horizon,"exog":key.exog,
                "backbone":key.backbone,"seed":key.seed,"a0_run":run,"a0_sha256":rec.sha256,
                "a0_checkpoint":str(rec.checkpoint),"state_sha256":weight_sha,"run_id":run_id,
                "extract_batch":batch,"full_batch":full_batch,"channels":c}
            jobs.append(job); exact_seen[exact]=ident; byte_seen[base,rec.sha256]=ident
            recipe_seeds.setdefault(recipe,(key.seed,ident))
        except Exception as exc:
            errors.append({"checkpoint":str(rec.checkpoint),"error":repr(exc)})
    return jobs,aliases,errors,len(candidates)


def baseline_archive(registry,dataset,horizon,source):
    parent=registry.root/"baselines"/dataset/f"pred_{horizon}"/"DLinear"/"DLinear"/"seed_2021"
    for files in sorted(parent.glob("*/files")):
        if not (files/"run_complete").is_file() or not (files.parent/"provenance.json").is_file(): continue
        try:
            protocol=dict(line.split("=",1) for line in (files/"protocol.txt").read_text().splitlines() if "=" in line)
            metrics=get_json(files/"metrics.json"); mse=float(metrics["MSE"])
            argv=shlex.split((files/"exact_command.sh").read_text()); opts={k[2:]:argv[i+1] for i,k in enumerate(argv[:-1]) if k.startswith("--") and not argv[i+1].startswith("--")}
            required={"model":"DLinear","task_name":"long_term_forecast","features":"M","target":"OT","seq_len":"96","label_len":"48","pred_len":str(horizon),
                "enc_in":str(source["enc_in"]),"data_path":source["data_path"],"freq":source["freq"]}
            if (not math.isfinite(mse) or protocol.get("seed")!="2021" or any(opts.get(k)!=v for k,v in required.items())
                    or float(opts.get("learning_rate","nan"))!=.0001 or opts.get("train_epochs")!="10"
                    or opts.get("patience")!="3" or opts.get("moving_avg","25")!="25"
                    or "--individual" in argv or "--inverse" in argv): continue
            weights=sorted((files/"checkpoints").glob("**/checkpoint.pth"))
            if len(weights)!=1: continue
            # Confirm raw archived DLinear tensor shapes, not just the filename.
            from tools.fpem_tslib_data import load_trusted_checkpoint
            state=load_trusted_checkpoint(weights[0])
            expected={f"Linear_{part}.{kind}":shape for part in ("Seasonal","Trend") for kind,shape in
                      (("weight",(horizon,96)),("bias",(horizon,)))}
            if set(state)!=set(expected) or any(tuple(state[k].shape)!=s for k,s in expected.items()): continue
            return {"checkpoint":str(weights[0]),"sha256":_digest(weights[0]),"mse":mse,
                    "batch_size":int(opts["batch_size"]),"protocol":str(files/"protocol.txt")}
        except (OSError,ValueError,TypeError,KeyError,AttributeError): continue
    return None


def dlinear_matrix(registry):
    result=[]
    for dataset,(folder,filename,freq,c,batch) in DATASETS.items():
        for h in HORIZONS:
            key=ArtifactKey("dlinear",dataset,h,"off",2021)
            config={"backbone":"dlinear","dataset_name":dataset,"seed":2021,"seq_len":96,"label_len":48,
                "pred_len":h,"enc_in":c,"features":"M","target":"OT","freq":freq,"batch_size":batch,
                "warmup_epochs":10,"lr":.0001,"moving_avg":25,"individual":False,
                "root_path":str(ROOT/"dataset"/folder),"data_path":filename}
            archive=baseline_archive(registry,dataset,h,config)
            if archive: config["batch_size"]=archive["batch_size"]
            result.append({"id":case_id(key),"dataset":dataset,"horizon":h,"seed":2021,"run_id":"fpem_dlinear_a0_20261207",
                           "config":config,"archive":archive})
    return result


def plan(registry_path,manifest):
    if manifest.exists(): raise FileExistsError("manifest already exists; resume rather than replace it")
    registry=ArtifactRegistry(registry_path)
    jobs,aliases,errors,raw=inventory_a0(registry)
    if not jobs: raise RuntimeError("No valid PatchTST/iTransformer A0s found")
    dlinear=dlinear_matrix(registry)
    report={"created_at":now(),"registry":str(registry.root),"point_protocol":"original_eiil K=2, full-model F03 VAL selection",
            "raw_a0_records":raw,"point_jobs":jobs,"duplicates":aliases,"invalid_a0s":errors,"dlinear_a0":dlinear}
    atomic_json(manifest,report)
    print(json.dumps({"point_jobs":len(jobs),"patchtst":sum(j["backbone"]=="patchtst" for j in jobs),
        "itransformer":sum(j["backbone"]=="itransformer" for j in jobs),"duplicates":len(aliases),
        "invalid_a0s":len(errors),"dlinear":len(dlinear),"dlinear_reusable":sum(bool(j["archive"]) for j in dlinear)},ensure_ascii=False),flush=True)


def plan_foil(previous,manifest):
    """Reuse every verified environment from the completed old discovery phase."""
    from models.predictive_env.foil_risk_variance import FOIL_OBJECTIVE,foil_weight_schedule
    if manifest.exists(): raise FileExistsError("new FOIL manifest already exists")
    old=get_json(previous); root=previous.parent
    jobs=[]; statuses=[]
    for source in old["point_jobs"]:
        status_path=root/"status/environment"/(source["id"]+".json")
        status=get_json(status_path)
        if status.get("status")!="complete": raise ValueError(f"environment not ready: {source['id']}")
        folder=Path(status["artifact"]); meta=get_json(folder/"environment_meta.json")
        if meta["identity"]["signature"]["a0_sha256"]!=source["a0_sha256"]:
            raise ValueError(f"environment A0 identity mismatch: {folder}")
        for name in ("assignments_train.npz","router.pt"):
            if _digest(folder/name)!=meta["file_sha256"][name]: raise ValueError(f"environment checksum mismatch: {folder/name}")
        schedule=foil_weight_schedule(source["dataset"],source["horizon"])
        # First-order training can use the previous safe inference batch.
        job={**source,"run_id":f"fpem_original_eiil_full_f03_foil_20261207_{source['a0_sha256'][:16]}",
             "f03_objective":FOIL_OBJECTIVE,"foil_schedule":schedule,"f03_full_epochs":schedule["max_epochs"],
             "f03_early_stop_patience":schedule["patience"],"full_batch":max(2,min(32,source["extract_batch"]))}
        jobs.append(job); statuses.append((job["id"],{**status,"reused_from":str(status_path),"reused_existing_environment":True}))
    if not jobs: raise ValueError("empty source point matrix")
    for ident,status in statuses: atomic_json(manifest.parent/"status/environment"/(ident+".json"),status)
    report={"created_at":now(),"registry":old["registry"],"point_protocol":"original_eiil K=2, full F03 FOIL soft risk variance, VAL selection",
            "source_manifest":str(previous),"reuse_environment_only":True,"f03_objective":FOIL_OBJECTIVE,
            "head_lrs":"0.00002,0.0001,0.0003,0.001","point_jobs":jobs,"dlinear_a0":[],"reused_environments":len(jobs),
            "source_dlinear_completed":sum(get_json(f).get("status")=="complete" for f in (root/"status/dlinear_a0").glob("*.json"))}
    atomic_json(manifest,report)
    print(json.dumps({"point_jobs":len(jobs),"patchtst":sum(j["backbone"]=="patchtst" for j in jobs),
        "itransformer":sum(j["backbone"]=="itransformer" for j in jobs),"reused_environments":len(jobs),
        "weights_profiles":sorted(set(j["foil_schedule"]["source_profile"] for j in jobs)),"dlinear_retrain":0}),flush=True)


def _point_command(job,stage,registry,extract,full,micro,run_id):
    cmd=[sys.executable,"-u","-m","tools.run_fpem","--registry",registry,"--backbone",job["backbone"],
        "--dataset",job["dataset"],"--pred-len",str(job["horizon"]),"--exog",job["exog"].removeprefix("exog_"),
        "--seed",str(job["seed"]),"--a0-run",job["a0_run"],"--a0-sha256",job["a0_sha256"],"--run-id",run_id,
        "--gpu","0","--num-workers","0","--extract-batch-size",str(extract),"--metrics-only","--variants","F03",
        "--f03-scope","full","--f03-full-batch-size",str(full),"--f03-full-microbatch-size",str(micro),"--selection-split","val"]
    # Old manifests must still mean the old gradient penalty if explicitly resumed.
    cmd+= ["--f03-objective",job.get("f03_objective","soft_irm")]
    if "f03_full_epochs" in job: cmd+=["--f03-full-epochs",str(job["f03_full_epochs"])]
    if "f03_early_stop_patience" in job: cmd+=["--f03-early-stop-patience",str(job["f03_early_stop_patience"])]
    return cmd+(["--mode","environment"] if stage=="environment" else ["--streamed-f03"])


def run_job(stage,job,gpu,manifest,registry):
    root=manifest.parent; ident=job["id"]; status=root/"status"/stage/(ident+".json")
    if status.is_file() and get_json(status).get("status")=="complete":
        print(f"SKIP {stage} {ident}",flush=True); return True
    logs=root/"logs"/stage; logs.mkdir(parents=True,exist_ok=True)
    env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4",
         "OPENBLAS_NUM_THREADS":"4","PYTHONUNBUFFERED":"1"}
    extract=job.get("extract_batch",job.get("config",{}).get("batch_size",1)); full=job.get("full_batch",1); micro=full
    previous=get_json(status) if status.is_file() else {}; offset=int(previous.get("attempt",0))
    for retry in range(4):
        attempt=offset+retry+1; logfile=logs/f"{ident}.attempt{attempt}.gpu{gpu}.log"; run_id=job["run_id"]
        if stage=="dlinear_a0":
            cmd=[sys.executable,"-u","-m","tools.run_fpem_dlinear_a0","--manifest",str(manifest),"--entry",ident,
                 "--batch-override",str(extract)]
        else:
            if stage=="f03":
                key=ArtifactKey(job["backbone"],job["dataset"],job["horizon"],job["exog"],job["seed"])
                ar=ArtifactRegistry(registry)
                for candidate in [run_id]+[f"{run_id}_retry{i}" for i in range(1,attempt+1)]:
                    dest=ar.experiment_dir(key,candidate)
                    if (dest/"complete").is_file():
                        ar.resolve_variant(key,candidate,"F03",a0_sha256=job["a0_sha256"],require_ready=True)
                        atomic_json(status,{"status":"complete","artifact":str(dest),"run_id":candidate,"attempt":attempt,"time":now()})
                        return True
                    if not dest.exists(): run_id=candidate; break
            cmd=_point_command(job,stage,registry,extract,full,micro,run_id)
        record={"stage":stage,"id":ident,"gpu":gpu,"attempt":attempt,"run_id":run_id,"command":cmd,
                "log":str(logfile),"time":now(),"status":"running","extract_batch":extract,"full_batch":full,"microbatch":micro}
        atomic_json(status,record)
        print(f"START GPU{gpu} {stage} {ident} [attempt {attempt}; batch={extract}/{full}]",flush=True)
        with logfile.open("w",encoding="utf-8") as log:
            process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            record["pid"]=process.pid; atomic_json(status,record); rc=process.wait()
        record.update(returncode=rc,time=now())
        if rc==0:
            if stage=="environment":
                lines=logfile.read_text(encoding="utf-8",errors="replace").splitlines()
                paths=[line.split(": ",1)[1] for line in lines if line.startswith("Environment artifact: ")]
                if not paths or not all((Path(paths[-1])/name).is_file() for name in ("environment_meta.json","assignments_train.npz","router.pt")):
                    rc=-1
                else: record["artifact"]=paths[-1]
            else:
                ar=ArtifactRegistry(registry)
                key=ArtifactKey(job.get("backbone","dlinear"),job["dataset"],job["horizon"],job.get("exog","off"),job["seed"])
                if stage=="f03":
                    dest=ar.experiment_dir(key,run_id); ready=(dest/"complete").is_file()
                else:
                    dest=ar.a0_dir(key,run_id); ready=(dest/"complete.json").is_file()
                if ready: record["artifact"]=str(dest)
                else: rc=-1
            if rc==0:
                record["status"]="complete"; atomic_json(status,record)
                print(f"DONE GPU{gpu} {stage} {ident}",flush=True); return True
        with logfile.open("rb") as log:
            log.seek(max(0,logfile.stat().st_size-65536)); tail=log.read().decode("utf-8",errors="replace").lower()
        oom=("out of memory" in tail or "cudaerrormemoryallocation" in tail or "cublas_status_alloc_failed" in tail)
        if oom and (extract>1 or (stage=="f03" and micro>1)) and retry<3:
            extract=max(1,extract//2)
            if stage=="f03":
                if full>2: full=max(2,full//2); micro=full
                else: micro=1
            record["status"]="retry_oom"; atomic_json(status,record); continue
        record["status"]="failed"; record["returncode"]=rc; atomic_json(status,record)
        print(f"FAIL GPU{gpu} {stage} {ident}: {logfile}",flush=True); return False
    return False


def run(manifest,gpus):
    import fcntl
    root=manifest.parent; registry=get_json(manifest)["registry"]; m=get_json(manifest)
    with (root/"queue.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(f"QUEUE {now()} GPUs {gpus}; environment={len(m['point_jobs'])}, DLinear A0={len(m['dlinear_a0'])}",flush=True)
        def phase(items):
            from queue import Queue,Empty
            q=Queue(); [q.put(item) for item in items]
            def worker(gpu):
                while True:
                    try: stage,job=q.get_nowait()
                    except Empty: return
                    try: run_job(stage,job,gpu,manifest,registry)
                    except Exception as error:
                        print(f"FAIL GPU{gpu} {stage} {job['id']}: {error!r}",flush=True)
                        path=root/"status"/stage/(job["id"]+".json")
                        prior=get_json(path) if path.is_file() else {}
                        atomic_json(path,{**prior,"status":"failed","error":repr(error),"time":now()})
                    finally: q.task_done()
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
                results=[pool.submit(worker,gpu) for gpu in gpus]
                for future in results: future.result()
        points=sorted(m["point_jobs"],key=lambda j:(-j["channels"],-j["horizon"],j["id"]))
        # Start a missing DLinear immediately and interleave A0 work with discovery;
        # the full F03 phase may only use a verified, already finished environment.
        dlinear=sorted(m["dlinear_a0"],key=lambda j:(bool(j["archive"]),j["id"]))
        first=[]
        for i,job in enumerate(points):
            if i%3==0 and dlinear: first.append(("dlinear_a0",dlinear.pop(0)))
            first.append(("environment",job))
        first.extend(("dlinear_a0",job) for job in dlinear)
        def done(stage,job):
            p=root/"status"/stage/(job["id"]+".json")
            return p.is_file() and get_json(p).get("status")=="complete"
        if m.get("reuse_environment_only"):
            if not all(done("environment",job) for job in points):
                raise ValueError("FOIL queue requires all previously completed EIIL environments")
            # Mix large cases with smaller cases so early results are not delayed
            # by four of the slowest high-channel data sets starting together.
            ordered=sorted(points,key=lambda j:(j["channels"],j["horizon"],j["id"]))
            points=[]
            while ordered: points.append(ordered.pop(-1 if len(points)%4==3 else 0))
            print(f"REUSE {len(points)} completed environments; no A0 or EIIL reruns",flush=True)
        else:
            phase(first)
        ready=[job for job in points if done("environment",job)]
        print(f"PHASE2 F03: {len(ready)}/{len(points)} environments completed",flush=True)
        phase([("f03",job) for job in ready])
        report={stage:{"complete":sum(done(stage,j) for j in jobs),"total":len(jobs)} for stage,jobs in
            (("environment",points),("f03",points),("dlinear_a0",m["dlinear_a0"]))}
        atomic_json(root/"rollup.json",report); print(f"QUEUE_END {json.dumps(report)}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("action",choices=("plan","plan-foil","run"))
    p.add_argument("--manifest",type=Path,required=True); p.add_argument("--registry",type=Path,default=ROOT/"results"/"artifact_registry")
    p.add_argument("--previous-manifest",type=Path,help="fully prepared EIIL source for plan-foil")
    p.add_argument("--gpus",default="0,1,2,3"); a=p.parse_args(); manifest=a.manifest.resolve()
    if a.action=="plan": plan(a.registry,manifest)
    elif a.action=="plan-foil":
        if not a.previous_manifest: p.error("plan-foil needs --previous-manifest")
        plan_foil(a.previous_manifest.resolve(),manifest)
    else:
        gpus=tuple(int(x) for x in a.gpus.split(","))
        if not gpus or min(gpus)<0 or len(set(gpus))!=len(gpus): raise ValueError("invalid GPU list")
        run(manifest,gpus)


if __name__=="__main__": main()
