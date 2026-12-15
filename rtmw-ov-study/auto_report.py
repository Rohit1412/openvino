"""Summarize paired automatic scheduler trials and score a held-out selection rule."""
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import median

source=Path(sys.argv[1] if len(sys.argv)>1 else 'auto_ht.csv')
with source.open(newline='') as f:
    rows=list(csv.DictReader(f))
expected={'rtmw_l','rtmw_m','mobilenetv2-7','resnet18-v1-7','squeezenet1.1-7'}
if {r['model'] for r in rows} != expected or len(rows)!=60:
    raise ValueError('Expected two settings and six complete pairs for all five models.')
results=[]
lines=['# Automatic CPU throughput trial','','Positive changes mean more completed requests per second. All inputs have batch one. Absolute rates are medians within each configuration. Changes are medians of per-pair percentages.','','| Model | Auto threads / streams | HT off threads / streams | Auto req/s | HT off req/s | Change | Wins | Auto CPU | HT off CPU |','| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for name in sorted(expected):
    r=[x for x in rows if x['model']==name]
    def group(label):
        subset=sorted([x for x in r if x['setting']==label],key=lambda x:int(x['trial']))
        assert [int(x['trial']) for x in subset]==list(range(1,7))
        assert Counter(x['position'] for x in subset)=={'1':3,'2':3}
        assert all(x['requests']==x['NUM_STREAMS'] for x in subset)
        return subset
    def topology(g):
        pair,={(x['INFERENCE_NUM_THREADS'],x['NUM_STREAMS']) for x in g}
        return ' / '.join(pair)
    def med(g,k):
        return median(float(x[k]) for x in g)
    a,b=group('auto'),group('ht_off')
    assert all(x['position']!=y['position'] for x,y in zip(a,b))
    assert all(x['ENABLE_HYPER_THREADING']=='True' for x in a)
    assert all(x['ENABLE_HYPER_THREADING']=='False' for x in b)
    gains=[100*(float(y['fps'])/float(x['fps'])-1) for x,y in zip(a,b)]
    wins=sum(v>0 for v in gains)
    passed=(median(gains)>=5 and wins>=5) if name.startswith('rtmw') else median(gains)>=-3
    # Secondary exploration only. Use the first three pairs for selection, never the final three.
    same_depth=a[0]['NUM_STREAMS']==b[0]['NUM_STREAMS']
    choose=same_depth and median(gains[:3])>=5
    results.append((name,passed,choose,gains))
    lines.append(f"| {name} | {topology(a)} | {topology(b)} | {med(a,'fps'):.2f} | {med(b,'fps'):.2f} | {median(gains):+.2f}% | {wins}/6 | {med(a,'process_cpu_pct'):.1f}% | {med(b,'process_cpu_pct'):.1f}% |")
lines += ['', '## Robustness across passes','',
          'The last three pairs reverse the corresponding order from the first three. The secondary rule disables HT only if stream count stays fixed and the first pass gains at least 5% at the median. The last column evaluates this choice on the second pass. Keeping the baseline has zero change by definition. This is an exploratory replay, with no calibration overhead included.',
          '', '| Model | First pass | Second pass | Selected | Held-out change |',
          '| --- | ---: | ---: | --- | ---: |']
for name,passed,choice,g in results:
    lines.append(f"| {name} | {median(g[:3]):+.2f}% | {median(g[3:]):+.2f}% | {'HT off' if choice else 'Auto'} | {median(g[3:]) if choice else 0:+.2f}% |")
lines += ['', '## Decision checks','',
          'The exploratory performance threshold requires at least 5% median improvement and five wins out of six for each RTMW model, with no control losing more than 3% at the median.',
          '', 'Models missing the threshold — '+(', '.join(name for name,passed,_,_ in results if not passed) or 'none')+'.',
          '', 'Maximum absolute difference across checked outputs — %.6g. Maximum changed peak indices per model and pass — %d. All comparisons within tolerance — %s.'%(max(float(x['max_error']) for x in rows),max(int(x['changed_peaks']) for x in rows),all(x['allclose']=='True' for x in rows)),
          '', '## Paired changes in chronological order','']
for name,_,_,g in results:
    lines.append('- '+name+' — '+', '.join(f'{v:+.2f}%' for v in g))
print('\n'.join(lines))
source.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
