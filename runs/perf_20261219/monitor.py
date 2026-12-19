import subprocess,time,csv
from pathlib import Path
d=Path(__file__).resolve().parent
with (d/'monitor.csv').open('a') as f:
    w=csv.writer(f)
    while not all((d/label/'meta.json').exists() for label in ['v2_b_128','fold_ref_128']):
        for i in range(2):
            ts=time.time()
            info=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm,power.draw','--format=csv,noheader,nounits'],text=True).strip()
            processes=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-compute-apps=pid','--format=csv,noheader'],text=True).split()
            w.writerow([ts,i,*info.split(', '),len(processes)])
        f.flush()
        time.sleep(10)
