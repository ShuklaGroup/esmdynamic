set -eu
d=runs/perf_20261219
export CUDA_VISIBLE_DEVICES="$1" CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 PYTHONPATH="$PWD:$PWD/reproduction"
exec 9>"$d/lock$1"
flock -n 9
case "$1" in
  0) tasks='v2_a_128 v2_a_64 v2_b_64 v2_b_128';;
  1) tasks='v2_ref_128 low_ref_128 fold_ref_128';;
  *) exit 1;;
esac
for name in $tasks; do
  if test -f "$d/$name/meta.json"; then continue; fi
  until nvidia-smi -i "$1" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, 'NF==2 && $1+0<=512 && $2+0==0 {ok=1} END{exit !ok}'; do sleep 10; done
  date -Is
  echo "$name"
  /data1/user/sunxc/miniconda3/envs/esmdynamic/bin/python -u "$d/bench.py" "$name" >>"$d/$name.log" 2>&1
done
date -Is
