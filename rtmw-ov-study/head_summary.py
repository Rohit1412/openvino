"""Summarize per-trial block medians in matched input order."""
import csv
from statistics import median

with open('head_blocks.csv', newline='') as f:
    rows = list(csv.DictReader(f))
if len(rows) != 36:
    raise ValueError('Expected 36 trials. Finish head_blocks.py first.')
print('| Model | Block | 6 threads ms | 12 threads ms | HT change (wins) | Padded ms | Padding change (wins) |')
print('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
for model in ['rtmw_l','rtmw_m']:
    for layer in ['final_layer','final_layer2']:
        def times(variant):
            group = [r for r in rows if (r['model'],r['layer'],r['variant']) == (model,layer,variant)]
            assert [r['trial'] for r in group] == ['1','2','3']
            return [float(r['median_ms']) for r in group]
        a,b,c = map(times,['base','ht','padded'])
        def change(test):
            delta = [100*(y/x-1) for x,y in zip(a,test)]
            return f'{median(delta):+.1f}% ({sum(d < 0 for d in delta)}/3)'
        print(f'| {model} | {layer} | {median(a):.2f} | {median(b):.2f} | {change(b)} | {median(c):.2f} | {change(c)} |')
print('Largest absolute error', max(float(r['max_abs_error']) for r in rows))
print('Kernel labels', sorted(set(r['kernel'] for r in rows)))

from pathlib import Path
if Path('head_full.csv').exists():
    with open('head_full.csv', newline='') as f:
        full = list(csv.DictReader(f))
    for model in ['rtmw_l','rtmw_m']:
        def series(label):
            selected = [r for r in full if r['model']==model and r['variant']==label]
            assert [r['trial'] for r in selected] == ['1','2','3','4']
            return [float(r['median_ms']) for r in selected]
        a,b=series('base'),series('padded')
        changes=[100*(y/x-1) for x,y in zip(a,b)]
        print(model, 'full model base/padded medians %.3f / %.3f ms, paired change %+.2f%%, wins %d/4' %
              (median(a),median(b),median(changes),sum(d<0 for d in changes)))
