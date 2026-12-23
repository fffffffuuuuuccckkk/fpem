#!/usr/bin/env bash
# Run one resumable short-benchmark queue in the GPU's own screen.
set -euo pipefail

project="$1"
code="$2"
cache="$3"
gpu="$4"
manifest="$5"
queue_root="$6"
python="${FPEM_PYTHON:-/data/OuXiaoyu/miniconda3/envs/basicts/bin/python}"

mkdir -p "$queue_root"
exec 9>"$queue_root/gpu_${gpu}.lock"
flock -n 9 || exit 3
cd "$code"
export CUDA_VISIBLE_DEVICES="$gpu"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1

while IFS=, read -r dataset backbone exog seed horizon lr; do
    [[ "$dataset" == dataset || -z "$dataset" ]] && continue
    tag="${dataset}_${horizon}_${backbone}_${exog}_s${seed}"
    log="$queue_root/$tag.log"
    result="$project/results/artifact_registry/experiments/$dataset/pred_$horizon/exog_$exog/$backbone/seed_$seed/fpem_k2vae_short_20261211"
    if [[ -s "$result/metrics.json" && -f "$result/complete" ]]; then
        printf '%s REUSE %s\n' "$(date -Is)" "$tag"
        continue
    fi
    printf '%s START GPU=%s %s\n' "$(date -Is)" "$gpu" "$tag"
    if "$python" -u "$code/tools/run_fpem_k2vae_short.py" \
        --repo-root "$project" --registry "$project/results/artifact_registry" \
        --cache-root "$cache" --dataset "$dataset" --backbone "$backbone" \
        --exog "$exog" --seed "$seed" --gpu 0 --a0-lr "$lr" >>"$log" 2>&1; then
        printf '%s DONE %s\n' "$(date -Is)" "$tag"
    else
        rc=$?
        printf '%s FAILED rc=%s %s %s\n' "$(date -Is)" "$rc" "$tag" "$log"
    fi
done <"$manifest"
printf '%s QUEUE_END GPU=%s\n' "$(date -Is)" "$gpu"
