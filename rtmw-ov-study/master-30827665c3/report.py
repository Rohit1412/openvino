"""Read the measurements in the current folder. Each row compares paired measurements."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def report(path):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    groups=defaultdict(list)
    if not rows:
        print(path, 'no timed comparisons. See the corresponding log.')
        return
    if 'change_pct' in rows[0]:
        for r in rows:
            shape=tuple(map(int,[r[c] for c in ('ic','h','w','oc','kernel')]))
            groups[shape+(r['threads'],'latency')].append((float(r['default_ms']),float(r['trial_ms'])))
    else:
        pairs=defaultdict(dict)
        for r in rows:
            key=(r['model'],r['mode'],r['pair'])
            assert r['case'] not in pairs[key]
            pairs[key][r['case']]=r
        for (name,mode,i),pair in pairs.items():
            a,b=(pair[k] for k in (('default','jit') if 'default' in pair else ('base','trial')))
            assert all(a.get(k)==b.get(k) for k in ('requests','threads','streams'))
            for col in (['median_ms','p95_ms'] if mode=='LATENCY' else ['fps']):
                if col in a:
                    groups[(name,col)].append((float(a[col]),float(b[col])))
    print(path.name, 'baseline, trial, median paired delta %, wins, all deltas %')
    for key,values in groups.items():
        delta=[100*(b/a-1) for a,b in values]
        wins=sum((v>0 if key[-1]=='fps' else v<0) for v in delta)
        print(*key,*[round(median(v),3) for v in zip(*values)],round(median(delta),2),
              f'{wins}/{len(delta)}', [round(v,1) for v in delta])


if __name__=='__main__':
    for path in sys.argv[1:] or ['jit_auto.csv','shapes.csv','heads_1t.csv','controls.csv']:
        report(Path(path))
