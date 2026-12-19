from pathlib import Path
import csv,json,statistics as st,math
from itertools import product
root=Path(__file__).resolve().parent
labels='v2_a_128 v2_a_64 v2_b_64 v2_b_128 v2_ref_128 low_ref_128 fold_ref_128'.split()
ids=Path('reproduction/mdcath_release/test.csv').read_text().split()
def write(file,rows):
    with (root/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def p95(xs):
    return st.quantiles(xs,n=100,method='inclusive')[94]
groups={'all':lambda x:True,'1-128':lambda x:x<=128,'129-256':lambda x:128<x<=256,'257+':lambda x:x>256,'omit_first':lambda x:True}
data={}
stats=[]
meta={}
tasks='balanced_accuracy precision recall f1 auroc rmse'.split()
for label in labels:
    if not (root/label/'meta.json').exists():continue
    m=meta[label]=json.loads((root/label/'meta.json').read_text())
    rows=data[label]=list(csv.DictReader((root/label/'samples.csv').open()))
    assert [r['id'] for r in rows]==ids and len(ids)==270
    assert m['initial']['memory_used_mib']<=512 and m['initial']['utilization_percent']==0
    assert m['initial']['index']==int('ref' in label)
    for row in rows:
        for k in row.keys()-{'id'}:
            row[k]=float(row[k])
            assert math.isfinite(row[k])
    for group,select in groups.items():
        subset=[r for r in rows[int(group=='omit_first'):] if select(r['length'])]
        ts=[r['seconds'] for r in subset]
        stats.append(dict(label=label,group=group,n=len(ts),median=st.median(ts),p95=p95(ts),peak=max(r['peak'] for r in subset),inference_s=sum(ts),samples_per_s=len(ts)/sum(ts),loop_s=m['loop_s'] if group=='all' else '',loop_throughput=270/m['loop_s'] if group=='all' else '',load_s=m['load_s'] if group=='all' else '',warmup_s=m['warmup_s'] if group=='all' else ''))
if stats:write('timing.csv',stats)
pairs=[]
quality=[]
for a,b in [('v2_a_128','v2_a_64'),('v2_b_128','v2_b_64'),('v2_ref_128','low_ref_128'),('v2_ref_128','fold_ref_128')]:
    if a not in data or b not in data:continue
    assert meta[a]['uuid']==meta[b]['uuid']
    for x,y in zip(data[a],data[b]):
        assert x['length']==y['length']
        pairs.append(dict(base=a,other=b,id=x['id'],length=int(x['length']),seconds_delta=y['seconds']-x['seconds'],peak_delta=y['peak']-x['peak'],**{k+'_delta':y[k]-x[k] if k in y else '' for k in tasks}))
    if b.startswith('fold'):continue
    for k in tasks:
        diff=[y[k]-x[k] for x,y in zip(data[a],data[b])]
        quality.append(dict(base=a,other=b,metric=k,base_mean=st.mean(x[k] for x in data[a]),other_mean=st.mean(y[k] for y in data[b]),mean_difference=st.mean(diff),max_absolute_difference=max(map(abs,diff))))
if pairs:write('paired.csv',pairs)
if quality:write('quality.csv',quality)
for s in stats:
    if s['group']=='all':print(s['label'],*(round(s[k],4) for k in ['median','p95','peak','inference_s','loop_s']))
