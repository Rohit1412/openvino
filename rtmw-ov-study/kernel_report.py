"""Summarize paired changes without pooling samples from different sessions."""
import csv
from pathlib import Path
from statistics import median
import sys

for path in sys.argv[1:]:
    with Path(path).open(newline='') as f:
        rows=list(csv.DictReader(f))
    pairs_per_case=6 if 'jit_auto' in path else 4
    assert len(rows)==8*pairs_per_case
    for model in ('rtmw_l','rtmw_m'):
        for mode,metric in [('LATENCY','median_ms'),('THROUGHPUT','fps')]:
            selected=[r for r in rows if r['model']==model and r['mode']==mode]
            assert len(selected)==2*pairs_per_case
            pairs=[]
            for i in range(1,pairs_per_case+1):
                a,b=sorted([r for r in selected if int(r['pair'])==i],key=lambda x:x['case']!='default')
                assert a['case']=='default' and b['case']!='default'
                for field in ['requests','threads','streams']:
                    assert a[field]==b[field]
                pairs.append((float(a[metric]),float(b[metric])))
            delta=[100*(b/a-1) for a,b in pairs]
            print(path,model,mode,'baseline/candidate',*[round(median(col),3) for col in zip(*pairs)],
                  'paired %',round(median(delta),2),'all',[round(d,1) for d in delta],
                  'wins',sum((d<0 if mode=='LATENCY' else d>0) for d in delta),
                  'max err',max(float(r['max_error']) for r in selected),
                  'changed peaks',max(int(r['changed_peaks']) for r in selected))
