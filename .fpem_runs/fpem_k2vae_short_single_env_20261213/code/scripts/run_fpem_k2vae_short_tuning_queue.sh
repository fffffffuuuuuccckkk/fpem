#!/usr/bin/env bash
# Run separately from the point benchmark and use local frozen stage artifacts.
set -euo pipefail

project="$1"
code="$2"
cache="$3"
gpu="$4"
manifest="$5"
output="$6"
run_id="${7:-fpem_k2vae_short_tuning_20261212}"
python="${FPEM_PYTHON:-/data/OuXiaoyu/miniconda3/envs/basicts/bin/python}"
mkdir -p "$output"
exec 9>"$output/tuning_gpu_${gpu}.lock"
flock -n 9 || exit 3
cd "$code"
export CUDA_VISIBLE_DEVICES="$gpu"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1

while IFS=, read -r dataset backbone exog seed profiles; do
    [[ "$dataset" == dataset || -z "$dataset" ]] && continue
    tag="${dataset}_${backbone}_${exog}_s${seed}"
    read -r -a chosen <<< "$profiles"
    printf '%s START GPU=%s %s\n' "$(date -Is)" "$gpu" "$tag"
    if "$python" -u "$code/tools/run_fpem_k2vae_short_tuning.py" \
        --repo-root "$project" --cache-root "$cache" \
        --registry "$project/results/artifact_registry" --dataset "$dataset" \
        --backbone "$backbone" --exog "$exog" --seed "$seed" --gpu 0 \
        --run-id "$run_id" --profiles "${chosen[@]}" >>"$output/$tag.log" 2>&1; then
        printf '%s DONE %s\n' "$(date -Is)" "$tag"
    else
        printf '%s FAILED rc=%s %s\n' "$(date -Is)" "$?" "$tag"
    fi
done <"$manifest"
