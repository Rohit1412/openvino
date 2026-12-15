"""Compare OpenVINO CPU scheduling on single-input NCHW pose models."""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import openvino as ov


def measure(compiled, inputs, seconds, async_mode):
    queue = ov.AsyncInferQueue(compiled) if async_mode else None
    request = compiled.create_infer_request()
    for _ in range(10):
        if async_mode:
            queue.start_async(inputs, share_inputs=True)
        else:
            request.infer(inputs, share_inputs=True)
    if async_mode:
        queue.wait_all()
    times = []
    cpu = time.process_time()
    start = time.perf_counter()
    count = 0
    while time.perf_counter() - start < seconds:
        if async_mode:
            queue.start_async(inputs, share_inputs=True)
        else:
            tick = time.perf_counter()
            request.infer(inputs, share_inputs=True)
            times.append(1000 * (time.perf_counter() - tick))
        count += 1
    if async_mode:
        queue.wait_all()
    elapsed = time.perf_counter() - start
    usage = 100 * (time.process_time() - cpu) / elapsed / os.cpu_count()
    return dict(requests=len(queue) if async_mode else 1, count=count,
                fps=round(count / elapsed, 2), process_cpu_pct=round(usage, 1),
                median_ms=round(np.median(times), 2) if times else '',
                p95_ms=round(np.percentile(times, 95), 2) if times else '')


def run(args, output):
    core = ov.Core()
    print(ov.__version__, core.get_property('CPU', 'FULL_DEVICE_NAME'), flush=True)
    writer = None
    for path in args.models:
        model = core.read_model(path)
        print(path, model.inputs, model.outputs, flush=True)
        if model.input().partial_shape.is_dynamic:
            model.reshape([1, 3, args.height, args.width])
        shape = list(model.input().shape)
        assert shape[:2] == [1, 3], shape
        inputs = {0: np.random.default_rng(42).standard_normal(shape, dtype=np.float32)}
        reference = None
        for mode in ('LATENCY', 'THROUGHPUT'):
            for trial in range(args.repeats):
                options = ['default', 'YES', 'NO']
                for ht in options[trial % 3:] + options[:trial % 3]:
                    config = {'PERFORMANCE_HINT': mode, 'INFERENCE_PRECISION_HINT': 'f32'}
                    if ht != 'default':
                        config['ENABLE_HYPER_THREADING'] = ht
                    compiled = core.compile_model(model, 'CPU', config)
                    result = list(compiled(inputs).values())
                    if reference is None:
                        reference = result
                    error = max(float(np.max(np.abs(a-b))) for a,b in zip(reference, result))
                    assert np.isfinite(error)
                    changed = sum(np.count_nonzero(a.argmax(-1) != b.argmax(-1))
                                  for a,b in zip(reference, result))
                    row = dict(model=Path(path).stem, trial=trial+1, mode=mode, ht=ht,
                               threads=compiled.get_property('INFERENCE_NUM_THREADS'),
                               streams=compiled.get_property('NUM_STREAMS'),
                               max_abs_error=error, changed_argmax=changed,
                               **measure(compiled, inputs, args.seconds, mode == 'THROUGHPUT'))
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    output.flush()
                    print(row, flush=True)
                    del compiled


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('models', nargs='+')
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=192)
    parser.add_argument('--seconds', type=float, default=5)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', default='results.csv')
    args = parser.parse_args()
    with open(args.output, 'w', newline='') as output:
        run(args, output)
