from pathlib import Path
import json,csv,statistics,math,zipfile
root=Path(__file__).resolve().parent/'validation'
with zipfile.ZipFile('/bigdat2/user/sunxc/ESMDynamic/mdcath.zip') as z:
    ids=z.read('val.csv').decode().split()
    assert len(ids)==len(set(ids))==270 and not set(ids).intersection(z.read('test.csv').decode().split())
    assert ids==Path('reproduction/mdcath_release/val.csv').read_text().split()
rows=list(csv.DictReader((root/'per_protein_metrics.csv').open()))
temps=['320','348','379','413','450']
assert [(r['protein_id'],r['condition']) for r in rows]==[(i,t) for i in ids for t in temps]
result=json.loads((root/'summary.json').read_text())
assert result['gpu']['index']==1 and result['n_samples']==270
paper={'balanced_accuracy':[.812,.793,.739,.667,.557],'precision':[.498,.513,.553,.622,.784],
       'recall':[.792,.841,.860,.928,.996],'f1':[.574,.599,.630,.707,.848],
       'auroc':[.900,.886,.853,.810,.735],'rmse':[.071,.070,.068,.065,.055]}
with (root/'paper_comparison.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['K','metric','n','mean','sem','paper_mean','difference'])
    for i,t in enumerate(temps):
        for m,reference in paper.items():
            values=[float(r[m+'_upper']) for r in rows if r['condition']==t]
            summary=result['results'][t][m]
            assert summary['n']==len(values)==270
            assert math.isclose(statistics.mean(values),summary['mean'])
            assert math.isclose(statistics.stdev(values)/math.sqrt(len(values)),summary['sem'])
            w.writerow([t,m,270,summary['mean'],summary['sem'],reference[i],summary['mean']-reference[i]])
        print(t,*(round(result['results'][t][k]['mean'],5) for k in paper))
