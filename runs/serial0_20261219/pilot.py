import csv,json,sys,time
from pathlib import Path
import numpy as np
import torch
from evaluate_mdcath_table1 import ESMDynamic,classification_metrics,predict_320k,gpu_snapshot
dest=Path(__file__).resolve().parent/'pilot'
meta=dict(gpu=gpu_snapshot(1),weights=sys.argv[1],chunk=128,recycles=3,temperature=320)
assert meta['gpu']['memory_free_mib']>13000
start=time.perf_counter()
torch.manual_seed(0)
torch.cuda.set_device(0)
model=ESMDynamic(heads_to_load=['dynamic','frequency'])
state=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
missing,extra=model.load_state_dict(state.get('model_state_dict',state),strict=False)
assert all(k.startswith('esmfold.') or k=='dummy_buffer' for k in missing)
assert all(k.startswith('heads.kinetic.') for k in extra)
model.set_chunk_size(128)
model.eval().cuda()
torch.cuda.synchronize()
meta['load_seconds']=time.perf_counter()-start
rows=[]
for record in json.loads((dest/'manifest.json').read_text()):
    k=record['id']
    seq=record['sequence']
    group=record['group']
    archive=np.load(dest/f'{k}.npz')
    truth,region,example=[archive[name] for name in ('truth','region','example')]
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    prob,_=predict_320k(model,seq,3)
    torch.cuda.synchronize()
    duration=time.perf_counter()-t
    peak=torch.cuda.max_memory_allocated()/2**20
    upper=prob[np.triu_indices(len(seq),k=1)][archive['keep']]
    assert upper.shape==truth.shape and np.isfinite(upper).all()
    np.save(dest/f'{k}_prob.npy',upper)
    scopes={'all':np.ones_like(truth)}
    if group=='crypticpocket': scopes['pocket']=region
    if group=='localunfolding': scopes={'unfolding_native':truth}
    for scope,mask in scopes.items():
        for label,pred in [('ESMDynamic_V2',upper>0.5),('example_5_frames',example)]:
            score=classification_metrics(truth[mask],pred[mask])
            if group=='localunfolding':
                score={m:(v if m=='recall' else '') for m,v in score.items()}
            rows.append(dict(group=group,id=k,length=len(seq),scope=scope,source=label,pairs=int(mask.sum()),positives=int(truth[mask].sum()),**score,seconds=duration if label=='ESMDynamic_V2' else '',peak_mib=peak if label=='ESMDynamic_V2' else ''))
    print(group,k,duration,peak,flush=True)
with (dest/'scores.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
meta['wall_seconds']=time.perf_counter()-start
meta['groups']={}
for key in sorted(set((r['group'],r['scope'],r['source']) for r in rows)):
    group=[r for r in rows if (r['group'],r['scope'],r['source'])==key]
    metrics={'n':len(group)}
    for m in ('balanced_accuracy','precision','recall','f1'):
        vals=[r[m] for r in group if r[m]!='']
        if vals: metrics[m]=dict(mean=float(np.mean(vals)),sd=float(np.std(vals,ddof=1)) if len(vals)>1 else None)
    meta['groups']['/'.join(key)]=metrics
(dest/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
