import csv
from pathlib import Path
from statistics import median


def load(name):
    with open(name + '.csv', newline='') as file:
        return list(csv.DictReader(file))


def select(rows, **filters):
    return [row for row in rows if all(row[k] == v for k,v in filters.items())]


def compare(base, test, metric, count):
    assert [r['trial'] for r in base] == [r['trial'] for r in test] == list(map(str, range(1,count+1)))
    a,b = [[float(r[metric]) for r in group] for group in (base,test)]
    changes = [(y/x-1)*100 for x,y in zip(a,b)]
    wins = sum(d<0 if metric=='median_ms' else d>0 for d in changes)
    return f'{median(a):.2f} | {median(b):.2f} | {median(changes):+.1f}% | {wins}/{count}'


profile, sweep, confirm, batch = map(load,['operators','sweep','confirm','batch'])
assert (len(sweep),len(confirm),len(batch)) == (20,32,18)
models = ['rtmw_l','rtmw_m']
lines = ['# RTMW CPU experiments','',
         'Intel Core i5-11400H, Windows 11, OpenVINO 2026.5.1, native FP32 IR, synthetic 256 by 192 inputs. Each comparison uses its own baseline. Timing excludes compilation, image processing and decoding.',
         '', '## Operator profile', '',
         'Shares of summed operator counters after 60 synchronous inferences per configuration. The last column combines the two final 7 by 7 convolutions. These counters exclude some overhead and do not measure end-to-end latency.',
         '', '| Model | Threads | Convolution | Two final layers |','| --- | ---: | ---: | ---: |']
for m in models:
    for t in ['6','12']:
        rows=select(profile,model=m,threads=t)
        total=sum(int(r['us']) for r in rows)
        conv=sum(int(r['us']) for r in rows if r['operation']=='Convolution')
        heads=sum(int(r['us']) for r in rows if r['node'].startswith('/head/final_layer') and r['operation']=='Convolution')
        lines.append(f'| {m} | {t} | {conv/total:.1%} | {heads/total:.1%} |')
lines += ['', '## Scheduling', '',
          'The screen tested 4, 6, 8 and 12 threads for latency and six stream configurations for throughput. Labels show requested threads x streams. Both 12x3 runs used nine threads. The best nondefault in each category was retested on a fresh seed in four alternating pairs. Each trial used ten warmup submissions and four timed seconds. The throughput queue used automatic depth. The change column is the median of paired percentage changes, which can differ from comparing the two medians. Lower latency and higher throughput count as wins.',
          '', '| Model | Metric | Candidate | Default median | Candidate median | Paired change | Wins |',
          '| --- | --- | --- | ---: | ---: | ---: | ---: |']
for m in models:
    for mode,metric,label in [('lat','median_ms','Latency (ms)'),('rate','fps','Crops/s')]:
        rows=select(confirm,model=m,mode=mode)
        base=select(rows,setting='default')
        test=[r for r in rows if r['setting']!='default']
        lines.append(f"| {m} | {label} | {test[0]['setting']} | {compare(base,test,metric,4)} |")
lines += ['', '## Multiple crops per request','',
          'Three four-second trials per batch size with rotating order. All used the throughput hint. The two hard-coded reshape patterns in the pose head were changed in memory only for batches 2 and 4. This test assumes crops are available together. Waiting to fill a batch can add delay for live video.',
          '', '| Model | Batch | Batch 1 crops/s | Batched crops/s | Paired change | Wins |',
          '| --- | ---: | ---: | ---: | ---: | ---: |']
for m in models:
    for size in ['2','4']:
        base=select(batch,model=m,batch='1')
        test=select(batch,model=m,batch=size)
        lines.append(f"| {m} | {size} | {compare(base,test,'crops_s',3)} |")
checks=sweep+confirm+batch
error=max(float(r['max_error']) for r in checks)
peaks=max(int(r['changed_peaks']) for r in checks)
lines += ['', '## Numerical checks','',
          f'All checked SimCC outputs passed NumPy allclose with absolute and relative tolerance 1e-5. Maximum absolute difference was {error:.3g}. Maximum changed peak indices per check was {peaks}. The scheduling checks used 12 distinct inputs per model and configuration. The batch checks used 24 distinct crops per model, comparing each slice with the original single-crop model. This does not establish accuracy on labeled images.',
          '', '## Reproduction','',
          'From this folder, use the local virtual environment and run the following commands sequentially. They overwrite the corresponding CSV files. Model source and environment details are in README.md.',
          '', '```powershell']
lines.extend('.\\.venv\\Scripts\\python.exe '+cmd for cmd in ['operators.py','sweep.py','sweep.py --confirm','batch.py','experiment_report.py'])
lines.append('```')
Path('experiments.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(r for r in lines if r.startswith('| rtmw') or r.startswith('All checked')))
