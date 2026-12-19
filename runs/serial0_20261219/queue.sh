set -euo pipefail
out=runs/serial0_20261219
exec 9>"$out/lock"
flock -n 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD:$PWD/reproduction" OMP_NUM_THREADS=4
py=/data1/user/sunxc/miniconda3/envs/esmdynamic/bin/python
data=/bigdat2/user/sunxc/mdcath_test_data
v2=/bigdat2/user/sunxc/ESMDynamic/esmdynamic_model_weights_V2.pt
local97=../../esmdynamic/local_esmdynamic_training/02_mdcath_finetune_from_rcsb_best/checkpoint_best.pt
nvidia-smi -i 0 --query-gpu=timestamp,index,uuid,name,driver_version --format=csv >> "$out/device.csv"
for task in v2 epoch97 validation; do
  [[ ! -s "$out/$task/summary.json" ]] || continue
  date -Is
  echo "$task"
  if [[ "$task" == validation ]]; then
    "$py" -u reproduction/evaluate_extended_tables.py temperatures --gpu 0 --weights "$v2" --data-dir "$data" --test-csv reproduction/mdcath_release/val.csv --atlas-archive /bigdat2/user/sunxc/ESMDynamic/atlas_test.zip --output "$out/$task" >>"$out/$task.log" 2>&1
  else
    weights="$v2"
    if [[ "$task" == epoch97 ]]; then weights="$local97"; fi
    "$py" -u reproduction/evaluate_mdcath_table1.py --physical-gpu 0 --weights "$weights" --data-dir "$data" --test-csv reproduction/mdcath_release/test.csv --chunk-size 128 --num-recycles 3 --output-dir "$out/$task" >>"$out/$task.log" 2>&1
  fi
done
date -Is
