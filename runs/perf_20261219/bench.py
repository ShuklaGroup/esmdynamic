import os,time,json,csv,sys,subprocess
from pathlib import Path
import evaluate_mdcath_table1 as ev
import torch,numpy as np
root=Path(__file__).resolve().parent
label=sys.argv[1]
gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
mode=label.split('_')[0]
chunk=int(label.split('_')[-1])
out=root/label
data=Path('/bigdat2/user/sunxc/mdcath_test_data')
weights=Path('/bigdat2/user/sunxc/ESMDynamic/esmdynamic_model_weights_V2.pt')
ids=ev.read_ids(Path('reproduction/mdcath_release/test.csv'))
assert len(ids)==len(set(ids))==270
initial=ev.gpu_snapshot(gpu)
assert initial['memory_used_mib']<=512 and initial['utilization_percent']==0
out.mkdir()
meta=dict(initial=initial,uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip(),chunk=chunk,mode=mode,torch=torch.__version__,weights=str(weights) if mode!='fold' else None,recycles=3,batch=1,start=time.time())
torch.manual_seed(0)
torch.cuda.set_device(0)
model=ev.ESMDynamic(heads_to_load=[] if mode=='fold' else ['dynamic','frequency'])
if mode!='fold':
    state=torch.load(weights,map_location='cpu',weights_only=False)
    missing,extra=model.load_state_dict(state.get('model_state_dict',state),strict=False)
    assert all(k.startswith('esmfold.') or k=='dummy_buffer' for k in missing)
    assert all(k.startswith('heads.kinetic.') for k in extra)
    del state
model.set_chunk_size(chunk)
model.eval().cuda()
torch.cuda.synchronize()
meta['load_s']=time.time()-meta['start']
@torch.inference_mode()
def run(seq):
    if mode=='fold':
        aa,mask,idx,_,_=ev.batch_encode_sequences([seq])
        result=model.esmfold(aa.cuda(),mask.cuda(),idx.cuda(),None,3)
        return result['positions'][-1].float().cpu().numpy()
    if mode=='low':
        r=model.predict_from_seqs([seq],num_recycles=3,low_memory=True)
        return r['dynamic_prob'][0,0].float().cpu().numpy(),r['frequency_pred'][0,0].float().cpu().numpy()
    assert mode=='v2'
    return ev.predict_320k(model,seq,3)
seq0=ev.load_sequence(data/ids[0]/'consensus.fasta')
t=time.perf_counter()
run(seq0)
torch.cuda.synchronize()
meta['warmup_s']=time.perf_counter()-t
print(meta,flush=True)
start=time.perf_counter()
with (out/'samples.csv').open('w') as f:
    for n,k in enumerate(ids,1):
        seq=ev.load_sequence(data/k/'consensus.fasta')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        result=run(seq)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        row=dict(id=k,length=len(seq),seconds=elapsed,peak=torch.cuda.max_memory_allocated()/2**20)
        if mode!='fold':
            truth,occ=[torch.load(data/k/file,map_location='cpu',weights_only=True)[0].numpy() for file in ('dynamic_contacts.pt','frequency.pt')]
            row.update(ev.metrics(truth,result[0],occ,result[1],True))
        else:
            assert result.shape[1]==len(seq) and np.isfinite(result).all()
        del result
        if n==1:
            writer=csv.DictWriter(f,fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        print(n,k,elapsed,row['peak'],flush=True)
meta.update(loop_s=time.perf_counter()-start,end=time.time())
(out/'meta.json').write_text(json.dumps(meta,indent=2))
