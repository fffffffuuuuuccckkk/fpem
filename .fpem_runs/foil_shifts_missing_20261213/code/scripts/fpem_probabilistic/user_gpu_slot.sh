#!/usr/bin/env bash
# All workers on this host use the same per-GPU lock.

configure_user_gpu_slot() {
    local project="$1" device="$2"
    mkdir -p "$project/results/.fpem_user_gpu_slots"
    exec 8>"$project/results/.fpem_user_gpu_slots/gpu_${device}.lock"
}

wait_for_user_gpu_slot() {
    local device="$1" job="$2" pids pid uid busy attempts=0
    while true; do
        flock -x 8
        busy=0
        if pids=$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader,nounits); then
            for pid in $pids; do
                [[ "$pid" =~ ^[0-9]+$ ]] || continue
                uid=$(ps -p "$pid" -o uid= || true)
                if [[ "$uid" =~ ^[[:space:]]*$EUID[[:space:]]*$ ]]; then
                    busy=1
                    break
                fi
            done
        else
            busy=1
        fi
        if (( busy == 0 )); then
            return
        fi
        flock -u 8
        if (( attempts % 10 == 0 )); then
            printf '%s WAIT GPU=%s job=%s own_process_or_query_unavailable\n' "$(date -Is)" "$device" "$job"
        fi
        attempts=$((attempts + 1))
        sleep 30
    done
}

release_user_gpu_slot() {
    flock -u 8
}
