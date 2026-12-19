#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo_dir="$PWD"
run_dir="${RUN_DIR:-$repo_dir/runs/v2_chunk_queue}"
python_bin="${PYTHON_BIN:-python}"
poll_seconds="${POLL_SECONDS:-30}"
target_gpu="${TARGET_GPU:-}"
min_free_mib="${MIN_FREE_MIB:-13000}"
allow_busy_gpu="${ALLOW_BUSY_GPU:-0}"
gpu_args=(--min-initial-gpu-free-mib "$min_free_mib")
if [[ "$allow_busy_gpu" == 1 ]]; then
  gpu_args+=(--allow-busy-gpu)
fi
v2_weights="/bigdat2/user/sunxc/ESMDynamic/esmdynamic_model_weights_V2.pt"
data_dir="/bigdat2/user/sunxc/mdcath_test_data"
epoch97_weights="${EPOCH97_WEIGHTS:-$run_dir/checkpoint_epoch97.pt}"
archived_epoch97="/data/user/sunxc/local_esmdynamic_training/02_mdcath_finetune_from_rcsb_best/checkpoint_best.pt"
epoch97_sha="9533d9d9383318d07e1bc925134eb245f8562701a2b11425b92a84beb7537d39"

mkdir -p "$run_dir"
exec 9>"$run_dir/queue.lock"
flock -n 9 || { echo "Queue already running: $run_dir" >&2; exit 1; }
exec >>"$run_dir/queue.log" 2>&1
export TZ=Asia/Shanghai CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*"
}

wait_for_gpu() {
  local required_gpu="${1:-}" snapshot candidate
  while true; do
    if snapshot=$(nvidia-smi --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits); then
      candidate=$(awk -F ', *' -v required="$required_gpu" -v minimum="$min_free_mib" -v shared="$allow_busy_gpu" \
        '(required == "" || $1 == required) && $4 >= minimum && (shared == 1 || ($3 <= 512 && $5 == 0)) {print $1, $2; exit}' <<< "$snapshot")
      if [[ -n "$candidate" ]]; then
        read -r gpu gpu_uuid <<< "$candidate"
        return
      fi
    fi
    log "Waiting for GPU capacity${required_gpu:+ (GPU $required_gpu)}, minimum free ${min_free_mib} MiB."
    sleep "$poll_seconds"
  done
}

run_round() {
  local label="$1" chunk="$2" weights="$3" round_log="$run_dir/$1.log"
  while true; do
    wait_for_gpu "$gpu"
    log "Starting $label on GPU $gpu ($gpu_uuid), chunk_size=$chunk."
    if CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u reproduction/evaluate_mdcath_table1.py \
      --physical-gpu "$gpu" "${gpu_args[@]}" --data-dir "$data_dir" \
      --test-csv reproduction/mdcath_release/test.csv --weights "$weights" \
      --chunk-size "$chunk" --num-recycles 3 --output-dir "$run_dir/$label" >"$round_log" 2>&1; then
      log "Completed $label."
      return
    fi
    if [[ ! -d "$run_dir/$label" ]] && rg -q 'is not exclusive|MiB free \(requires' "$round_log"; then
      log "GPU $gpu no longer meets the startup conditions. Retrying."
      sleep "$poll_seconds"
    else
      log "Failed $label. See $round_log."
      return 1
    fi
  done
}

log "Queue started on $(hostname). Order: 128, 64, 64, 128, epoch 97 at 128."
[[ -r "$v2_weights" && -d "$data_dir" ]]
"$python_bin" reproduction/evaluate_mdcath_table1.py --help >/dev/null
if [[ -s "$run_dir/gpu_selection" ]]; then
  read -r gpu expected_gpu_uuid <"$run_dir/gpu_selection"
  if [[ -n "$target_gpu" && "$gpu" != "$target_gpu" ]]; then
    log "Existing comparison uses GPU $gpu. Use a different RUN_DIR for GPU $target_gpu."
    exit 1
  fi
  wait_for_gpu "$gpu"
  if [[ "$gpu_uuid" != "$expected_gpu_uuid" ]]; then
    log "GPU $gpu UUID changed. Start a new comparison in a different RUN_DIR."
    exit 1
  fi
else
  wait_for_gpu "$target_gpu"
  printf '%s %s\n' "$gpu" "$gpu_uuid" >"$run_dir/gpu_selection"
fi
log "Selected GPU $gpu ($gpu_uuid)."

for round in v2_a_128 v2_a_64 v2_b_64 v2_b_128; do
  if [[ -s "$run_dir/$round/summary.json" && -s "$run_dir/$round/run_metadata.json" ]]; then
    log "Using completed $round."
  else
    run_round "$round" "${round##*_}" "$v2_weights"
  fi
done

if [[ "${RUN_EPOCH97:-0}" != 1 ]]; then
  log "V2 rounds complete. Epoch 97 deferred."
  exit 0
fi

while [[ ! -s "$run_dir/epoch97_128/run_metadata.json" ]]; do
  for checkpoint in "$epoch97_weights" "$archived_epoch97"; do
    if [[ -r "$checkpoint" ]] && printf '%s  %s\n' "$epoch97_sha" "$checkpoint" | sha256sum -c - >/dev/null; then
      run_round epoch97_128 128 "$checkpoint"
      break 2
    fi
  done
  log "Waiting for the verified epoch-97 checkpoint at $epoch97_weights."
  sleep 120
done

log "All runs complete."
