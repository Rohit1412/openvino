"""Isolate submission concurrency on the same compiled RTMW-L model."""
from compare import Path, csv, measure, np, ov

path = next(Path('.').glob('rtmw_l_*.onnx'))
compiled = ov.Core().compile_model(str(path), 'CPU', {
    'PERFORMANCE_HINT': 'THROUGHPUT', 'INFERENCE_PRECISION_HINT': 'f32'})
inputs = {0: np.random.default_rng(42).standard_normal(list(compiled.input().shape), dtype=np.float32)}
print({key: compiled.get_property(key) for key in (
    'INFERENCE_NUM_THREADS', 'NUM_STREAMS', 'OPTIMAL_NUMBER_OF_INFER_REQUESTS')})
with open('concurrency.csv', 'w', newline='') as out:
    for index, concurrent in enumerate([False, True, True, False, False, True]):
        row = dict(trial=index//2+1, concurrent=concurrent,
                   **measure(compiled, inputs, 4, concurrent))
        if index == 0:
            writer = csv.DictWriter(out, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
        print(row, flush=True)
