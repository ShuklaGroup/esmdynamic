#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out=runs/gpu7_monitor
mkdir -p "$out"
exec 9>"$out/monitor.lock"
flock -n 9
export TZ=Asia/Shanghai
csv="$out/process_counts.csv"
if [[ ! -s "$csv" ]]; then
  printf 'timestamp,gpu,compute_processes,experiment_processes,other_processes,pids,experiment_pids\n' >"$csv"
fi

while true; do
  timestamp=$(date '+%FT%T.%3N%:z')
  if snapshot=$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader,nounits 2>>"$out/errors.log"); then
    pids=()
    experiment_pids=()
    while read -r pid; do
      [[ "$pid" =~ ^[0-9]+$ ]] || continue
      pids+=("$pid")
      command_line=$(ps -p "$pid" -o args= || true)
      case "$command_line" in
        *reproduction/evaluate_mdcath_table1.py*--physical-gpu\ 7*|*reproduction/evaluate_extended_tables.py*--gpu\ 7*)
          experiment_pids+=("$pid")
          ;;
      esac
    done < <(sort -u <<< "$snapshot")
    printf '%s,7,%s,%s,%s,%s,%s\n' "$timestamp" "${#pids[@]}" "${#experiment_pids[@]}" \
      "$((${#pids[@]} - ${#experiment_pids[@]}))" "${pids[*]}" "${experiment_pids[*]}" >>"$csv"
  else
    printf '%s,7,,,,,\n' "$timestamp" >>"$csv"
  fi
  sleep 2
done
