#!/usr/bin/env bash
set -euo pipefail

project="$1"
code="$2"
cache="$3"
gpu="$4"
manifest="$5"
output="$6"
python="${FPEM_PYTHON:-/data/OuXiaoyu/miniconda3/envs/basicts/bin/python}"
source_id=fpem_k2vae_short_20261211
single_id=fpem_k2vae_short_single_env_20261213
tuned_id=fpem_k2vae_short_single_env_tuned_20261213
temporal_id=fpem_k2vae_short_single_env_ou_20261213
mkdir -p "$output"
exec 9>"$output/gpu_${gpu}.lock"
flock -n 9 || exit 3
cd "$code"
export CUDA_VISIBLE_DEVICES="$gpu"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1

wait_memory() {
    local free_memory
    while true; do
        free_memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if (( free_memory >= 2600 )); then
            return
        fi
        printf '%s WAIT GPU=%s free=%sMiB\n' "$(date -Is)" "$gpu" "$free_memory"
        sleep 60
    done
}

run_tuning() {
    local target="$1"
    shift
    wait_memory
    printf '%s START %s %s\n' "$(date -Is)" "$target" "$tag"
    if "$python" -u tools/run_fpem_k2vae_short_tuning.py "${common[@]}" \
        --source-id "$single_id" --run-id "$target" --profiles "$@" \
        >>"$output/${tag}_${target}.log" 2>&1; then
        printf '%s DONE %s %s\n' "$(date -Is)" "$target" "$tag"
    else
        printf '%s FAILED rc=%s %s %s\n' "$(date -Is)" "$?" "$target" "$tag"
    fi
}

while IFS=, read -r dataset backbone exog seed horizon lr recipe; do
    [[ "$dataset" == dataset || -z "$dataset" ]] && continue
    tag="${dataset}_${horizon}_${backbone}_${exog}_s${seed}"
    common=(--repo-root "$project" --registry "$project/results/artifact_registry"
            --cache-root "$cache" --dataset "$dataset" --backbone "$backbone"
            --exog "$exog" --seed "$seed" --gpu 0)
    wait_memory
    printf '%s START GPU=%s SingleEnv and A0 %s\n' "$(date -Is)" "$gpu" "$tag"
    if "$python" -u tools/run_fpem_k2vae_short.py "${common[@]}" --run-id "$single_id" \
        --single-environment-from "$source_id" --a0-lr "$lr" >>"$output/$tag.log" 2>&1; then
        printf '%s DONE SingleEnv and A0 %s\n' "$(date -Is)" "$tag"
    else
        printf '%s FAILED rc=%s SingleEnv and A0 %s\n' "$(date -Is)" "$?" "$tag"
        continue
    fi
    if [[ "$recipe" == tuned || "$recipe" == tuned_ou ]]; then
        run_tuning "$tuned_id" original context scaled
    fi
    if [[ "$recipe" == tuned_ou ]]; then
        run_tuning "$temporal_id" context_ou
    fi
done <"$manifest"
printf '%s QUEUE_END GPU=%s\n' "$(date -Is)" "$gpu"
