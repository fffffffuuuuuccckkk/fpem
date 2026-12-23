#!/usr/bin/env bash
# Run one disjoint manifest when its assigned GPU is free.
set -euo pipefail

project="$1"
code="$2"
gpu="$3"
manifest="$4"
output="$5"
python="${FPEM_PYTHON:-/data/OuXiaoyu/miniconda3/envs/basicts/bin/python}"
mkdir -p "$output/queues"
exec 9>"$output/queues/gpu_${gpu}.lock"
flock -n 9 || exit 3
source "$code/scripts/fpem_final/common.sh"
source "$code/scripts/fpem_probabilistic/user_gpu_slot.sh"
configure_user_gpu_slot "$project" "$gpu"
cd "$code"
export CUDA_VISIBLE_DEVICES="$gpu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1

run_baseline() {
    local method="$1" batch="$2" minimum=1 next rc
    local case_dir="$output/$backbone/$dataset/pred_$horizon/$method"
    if [[ -s "$case_dir/metrics.json" && -f "$case_dir/run_complete" ]]; then
        printf '%s REUSE %s %s\n' "$(date -Is)" "$tag" "$method"
        return
    fi
    if [[ "$method" == foil ]]; then
        minimum=3
    fi
    while true; do
        wait_for_user_gpu_slot "$gpu" "$tag $method"
        local log="$output/queues/${tag}_${method}_batch${batch}.log"
        printf '%s START GPU=%s %s %s batch=%s\n' "$(date -Is)" "$gpu" "$tag" "$method" "$batch"
        if "$python" -u tools/run_foil_shifts_baseline.py \
            --method "$method" --backbone "$backbone" --dataset "$dataset" --pred-len "$horizon" \
            --data-root "$root" --data-class "$loader" --data-path "$filename" --freq "$frequency" \
            --seq-len 96 --epochs 10 --warmup-epochs 3 --env-epochs 2 --env-num 3 \
            --batch-size "$batch" --lr 0.0001 --seed 2021 --gpu 0 \
            --reference-root "$project/results" --output "$case_dir" >>"$log" 2>&1; then
            release_user_gpu_slot
            printf '%s DONE %s %s\n' "$(date -Is)" "$tag" "$method"
            return
        else
            rc=$?
            release_user_gpu_slot
        fi
        if (( batch > minimum )) && grep -qiE 'CUDA out of memory|CUDA error: out of memory' "$log"; then
            next=$((batch / 2))
            batch=$((next < minimum ? minimum : next))
            printf '%s RETRY_OOM %s %s batch=%s\n' "$(date -Is)" "$tag" "$method" "$batch"
        else
            printf '%s FAILED rc=%s %s %s %s\n' "$(date -Is)" "$rc" "$tag" "$method" "$log"
            return
        fi
    done
}

while IFS=, read -r backbone dataset horizon methods; do
    [[ "$backbone" == backbone || -z "$backbone" ]] && continue
    tag="${backbone}_${dataset}_${horizon}"
    if [[ "$dataset" == Solar ]]; then
        root="$project/dataset/solar"
        loader=custom filename=solar_AL.csv frequency=10min batch=16
    else
        read -r root loader filename frequency batch _ <<<"$(dataset_config "$dataset")"
        root="$project/${root#./}"
        if [[ "$dataset" == Traffic ]]; then
            batch=4
        fi
    fi
    for method in $methods; do
        run_baseline "$method" "$batch"
    done
done <"$manifest"
printf '%s QUEUE_END GPU=%s\n' "$(date -Is)" "$gpu"
