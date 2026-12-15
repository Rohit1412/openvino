"""Reproduce CPU scheduling directly on native OpenVINO IR."""
import csv
from pathlib import Path
import numpy as np
import openvino as ov
from compare import measure

core = ov.Core()
print(ov.__version__, core.get_property('CPU', 'FULL_DEVICE_NAME'), flush=True)
configs = [
    ('default', {}),
    ('threads_only', {'INFERENCE_NUM_THREADS': 12}),
    ('threads_and_ht', {'INFERENCE_NUM_THREADS': 12, 'ENABLE_HYPER_THREADING': True}),
    ('throughput', {'PERFORMANCE_HINT': 'THROUGHPUT'}),
]
keys = ['PERFORMANCE_HINT', 'INFERENCE_NUM_THREADS', 'ENABLE_HYPER_THREADING',
        'NUM_STREAMS', 'OPTIMAL_NUMBER_OF_INFER_REQUESTS', 'INFERENCE_PRECISION_HINT']
writer = None
with open('native.csv', 'w', newline='') as out:
    for path in sorted(Path('.').glob('rtmw_*.onnx')):
        xml = path.with_suffix('.xml')
        ov.save_model(core.read_model(str(path)), str(xml), compress_to_fp16=False)
        model = core.read_model(str(xml))
        rng = np.random.default_rng(42)
        inputs = [{0:rng.standard_normal(list(model.input().shape), dtype=np.float32)} for _ in range(3)]
        refs = None
        for name, config in configs:
            cm = core.compile_model(model, 'CPU', config) if config else core.compile_model(model, 'CPU')
            properties = {k:str(cm.get_property(k)) for k in keys}
            print(xml.name, name, properties, flush=True)
            outputs = [[a.copy() for a in cm(x).values()] for x in inputs]
            if refs is None:
                refs = outputs
            for i, x in enumerate(inputs):
                arrays = outputs[i]
                delta = max(float(np.max(np.abs(a-b))) for a,b in zip(arrays, refs[i]))
                diff = max(float(np.max(np.abs(a-b))) for a,b in zip(arrays, outputs[0]))
                assert np.isfinite(delta) and np.isfinite(diff)
                assert not i or diff > 0
                row = dict(model=xml.stem, config=name, input_id=i, **properties,
                           max_delta_from_default=delta, max_delta_from_input_0=diff,
                           **measure(cm, x, 3, name == 'throughput'))
                if writer is None:
                    writer = csv.DictWriter(out,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
                print(i, row['fps'],row['process_cpu_pct'],row['median_ms'],flush=True)
            del cm
