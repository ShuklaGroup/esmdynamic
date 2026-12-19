import csv,json,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
ids=Path('reproduction/mdcath_release/test.csv').read_text().split()
def read(name):
    rows=list(csv.DictReader((root/name/'per_protein_metrics.csv').open()))
    assert [r['protein_id'] for r in rows]==ids and len(set(ids))==270
    return rows
a,b=read('v2'),read('epoch97')
metrics=['balanced_accuracy','precision','recall','f1','auroc','rmse']
pairs=[]
for x,y in zip(a,b):
    assert x['length']==y['length']
    row={'protein_id':x['protein_id'],'length':x['length']}
    for m in metrics:
        u,v=float(x[m+'_upper']),float(y[m+'_upper'])
        row.update({m+'_v2':u,m+'_epoch97':v,m+'_delta':v-u})
    pairs.append(row)
with (root/'paired.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=pairs[0]);w.writeheader();w.writerows(pairs)
out={}
for m in metrics:
    dif=[r[m+'_delta'] for r in pairs]
    out[m]={k:statistics.mean(r[m+'_'+k] for r in pairs) for k in ('v2','epoch97','delta')}
    out[m].update(median_delta=statistics.median(dif),increased=sum(d>0 for d in dif))
(root/'paired.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(out)
