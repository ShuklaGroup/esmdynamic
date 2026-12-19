set -euo pipefail
out=runs/serial0_20261219
exec 9>"$out/lock1"
flock -n 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD:$PWD/reproduction" OMP_NUM_THREADS=4
py=/data1/user/sunxc/miniconda3/envs/esmdynamic/bin/python
v2=/bigdat2/user/sunxc/ESMDynamic/esmdynamic_model_weights_V2.pt
nvidia-smi -i 1 --query-gpu=timestamp,index,uuid,name,driver_version --format=csv >> "$out/device1.csv"
date -Is
if [[ ! -s "$out/validation/summary.json" ]]; then
  "$py" -u reproduction/evaluate_extended_tables.py temperatures --gpu 1 --weights "$v2" --data-dir /bigdat2/user/sunxc/mdcath_test_data --test-csv reproduction/mdcath_release/val.csv --atlas-archive /bigdat2/user/sunxc/ESMDynamic/atlas_test.zip --output "$out/validation" >>"$out/validation.log" 2>&1
fi
date -Is
"$py" -u "$out/pilot.py" "$v2" >>"$out/pilot.log" 2>&1
date -Is
