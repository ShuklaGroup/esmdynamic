"""Prepare a small exact-match subset from microsoft/bioemu-benchmarks 63edbfa2ee5f489d66a4bece96f242a1d28e567d."""
import csv,json,sys
from pathlib import Path
import mdtraj as md
import numpy as np
src=Path(sys.argv[1])
dest=Path(__file__).resolve().parent/'pilot'
dest.mkdir(exist_ok=True)
manifest=[]
groups=dict(ood60=['Q31PX7','P67701'],domainmotion=['P69441','P0205'],crypticpocket=['P79345','P26281'],localunfolding=['trp-cage-cage','P01112'])
def distances(t,seq):
    assert t.top.to_fasta()==[seq],(k,t.top.to_fasta(),seq)
    ix=t.top.select('name CA')
    assert len(ix)==len(seq)
    pairs=np.stack(np.triu_indices(len(seq),k=1),axis=-1)
    return md.compute_distances(t,ix[pairs],periodic=False)*10
for group,targets in groups.items():
    d=src/'bioemu_benchmarks/assets/multiconf_benchmark_0.1'/group
    s=next((src/'tests/test_data/samples_example').glob('*_'+group))
    for k in targets:
        seq,=[r['sequence'] for r in csv.DictReader((d/'testcases.csv').open()) if r['test_case']==k]
        xtc,=s.glob(k+'_*.xtc')
        traj=md.load(str(xtc),top=str(xtc.with_suffix('.pdb')))
        ds=distances(traj,seq)
        refs=sorted((d/'reference'/k).glob('*.pdb'))
        ts=[md.load(str(f)) for f in refs]
        first=2 if k=='P67701' else 1
        for t in ts:
            assert [r.resSeq for r in t.top.residues if r.resSeq>=first]==list(range(first,len(seq)+1))
        dr=np.vstack([distances(t.atom_slice([a.index for a in t.top.atoms if a.residue.resSeq>=first]),seq[first-1:]) for t in ts])
        ranges=[]
        region=np.zeros(len(seq),bool)
        if group in ('crypticpocket','localunfolding'):
            ranges=json.loads((d/'local_residinfo'/f'{k}.json').read_text())['metric_resid_ranges']
            for a,b in ranges:
                assert 1<=a<=b<=len(seq)
                region[a-1:b]=True
        i,j=np.triu_indices(len(seq),k=1)
        keep=i>=first-1
        mask=(region[i]|region[j])[keep]
        if group=='localunfolding':
            assert len(dr)==1
            truth=(dr[0]<8)&mask
        else:
            assert len(dr)==2
            truth=(dr.min(0)<7.5)&(dr.max(0)>8.5)
        sample=((ds.min(0)<7.5)&(ds.max(0)>8.5))[keep]
        print(group,k,len(seq),len(ds),truth.sum(),(truth&mask).sum(),sample.sum(),flush=True)
        assert truth.any() and (group!='crypticpocket' or (truth&mask).any())
        np.savez_compressed(dest/f'{k}.npz',truth=truth,example=sample,region=mask,keep=keep)
        manifest.append(dict(group=group,id=k,sequence=seq,references=[f.name for f in refs],ranges=ranges,example=str(xtc.relative_to(src)),frames=len(ds)))
(dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
