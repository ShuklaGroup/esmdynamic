#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
base="$PWD/runs/v2_chunk_queue"
out="$PWD/runs/extended_gpu7"
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9
exec >>"$out/queue.log" 2>&1
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES=7 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON_BIN:-python}"
log() { printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*"; }

for round in v2_a_128 v2_a_64 v2_b_64 v2_b_128; do
  log "Waiting for $round."
  until [[ -s "$base/$round/run_metadata.json" ]]; do
    sleep 30
  done
done

for experiment in atlas temperatures esmfold; do
  [[ ! -s "$out/$experiment/summary.json" ]] || continue
  minimum=13000
  if [[ "$experiment" == atlas ]]; then minimum=16384; fi
  log "Waiting to run $experiment with at least $minimum MiB free on GPU 7."
  while true; do
    free=$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free >= minimum )); then
      if [[ -s "$base/epoch97_128/run_metadata.json" ]] ||
         [[ ! -e "$base/checkpoint_epoch97.pt" && ! -d "$base/epoch97_128" &&
           ! -e /data/user/sunxc/local_esmdynamic_training/02_mdcath_finetune_from_rcsb_best/checkpoint_best.pt ]]; then
        break
      fi
    fi
    sleep 30
  done
  log "Starting $experiment."
  if "$python_bin" -u reproduction/evaluate_extended_tables.py "$experiment" --gpu 7 \
    --weights /bigdat2/user/sunxc/ESMDynamic/esmdynamic_model_weights_V2.pt \
    --atlas-archive /bigdat2/user/sunxc/ESMDynamic/atlas_test.zip \
    --data-dir /bigdat2/user/sunxc/mdcath_test_data --test-csv reproduction/mdcath_release/test.csv \
    --output "$out/$experiment" >"$out/$experiment.log" 2>&1; then
    log "Completed $experiment."
  else
    log "Failed $experiment. See $out/$experiment.log."
  fi
done
