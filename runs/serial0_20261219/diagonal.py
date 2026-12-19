import csv,statistics
from pathlib import Path
import torch
root=Path(__file__).resolve().parent/'validation'
rows=list(csv.DictReader((root/'per_protein_metrics.csv').open()))
bounds=[]
for r in rows:
    if r['condition']!='450': continue
    y=torch.load(Path('/bigdat2/user/sunxc/mdcath_test_data')/r['protein_id']/'dynamic_contacts.pt',map_location='cpu',weights_only=True)[4]>.5
    assert torch.equal(y,y.T) and not y.diag().any()
    n=len(y)
    neg=int((~y).sum())-n
    ba=float(r['balanced_accuracy_upper'])
    recall=float(r['recall_upper'])
    tn=neg*(2*ba-recall)
    bounds.append((.5*(recall+tn/(neg+n)),.5*(recall+(tn+n)/(neg+n))))
assert len(bounds)==270
print('450 K: bounds on full matrix mean balanced accuracy for any diagonal predictions',*[statistics.mean(v) for v in zip(*bounds)])
