from pathlib import Path
import csv
from statistics import median

with open('native.csv',newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==24
lines = [
    '# Native OpenVINO CPU reproduction',
    '',
    'Run `.\\.venv\\Scripts\\python.exe native.py` followed by `.\\.venv\\Scripts\\python.exe native_report.py` in this folder. These commands regenerate the IR files, native.csv and this report.',
    '',
    'OpenVINO 2026.5.1 on an i5-11400H. Both original ONNX models were saved with ov.save_model and compress_to_fp16=False. Each XML was read back with Core.read_model. The default calls Core.compile_model(model, "CPU") without additional settings. The next two configurations request 12 threads, first alone and then with Hyper-Threading explicitly enabled. Throughput uses the throughput hint with automatic queue depth. Each row shows medians over three seeded input tensors, ten warmup submissions and three seconds per tensor. Trials were sequential and short. CPU is process time normalized over 12 logical processors.',
    '',
    '| Model | Configuration | Threads | Streams | Requests | Process CPU | Median sync ms | Requests/s |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
]
for m,c in dict.fromkeys((r['model'],r['config']) for r in rows):
    group = [r for r in rows if (r['model'],r['config'])==(m,c)]
    assert len(group)==3
    def med(k):
        return median(float(r[k]) for r in group)
    def unique(k):
        v,={r[k] for r in group}
        return v
    t=med('median_ms') if group[0]['median_ms'] else '-'
    lines.append(f"| {m[:6].upper()} | {c} | {unique('INFERENCE_NUM_THREADS')} | {unique('NUM_STREAMS')} | {unique('requests')} | {med('process_cpu_pct')}% | {t} | {med('fps')} |")
lines += ['', 'The output comparison used synchronous calls on each compiled model before timing. All input changes from the first input changed the raw outputs. The largest absolute output difference against default scheduling on the same input was %.3g. This is a numerical check on synthetic data, not a pose accuracy evaluation.' % max(float(r['max_delta_from_default']) for r in rows)]
Path('native-results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[7:]))
