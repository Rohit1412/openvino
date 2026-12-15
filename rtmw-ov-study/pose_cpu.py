"""Run preprocessed RTMW crops in order on the tested six-core CPU."""
from pathlib import Path
import numpy as np
import openvino as ov


def compile_pose(path, *, concurrent=False):
    options = {'PERFORMANCE_HINT': 'LATENCY'}
    if concurrent:
        options = {'PERFORMANCE_HINT': 'THROUGHPUT', 'INFERENCE_NUM_THREADS': 6,
                   'NUM_STREAMS': 6, 'ENABLE_HYPER_THREADING': False}
    return ov.Core().compile_model(str(path), 'CPU', options)


def infer_crops(compiled, crops):
    """Return ordered SimCC pairs for a finite collection of float32 CHW crops."""
    queue = ov.AsyncInferQueue(compiled)
    results = [None] * len(crops)

    def collect(request, index):
        results[index] = tuple(request.get_output_tensor(k).data.copy() for k in range(2))

    queue.set_callback(collect)
    try:
        for index, crop in enumerate(crops):
            if crop.dtype != np.float32 or crop.shape != tuple(compiled.input().shape[1:]):
                raise ValueError('Expected preprocessed float32 CHW input matching the model')
            queue.start_async({0:crop[None]},userdata=index,share_inputs=False)
    finally:
        queue.wait_all()
    if any(pair is None for pair in results):
        raise RuntimeError('Missing inference output')
    return results


if __name__ == '__main__':
    for path in sorted(Path(__file__).parent.glob('rtmw_*.xml')):
        live = compile_pose(path)
        multi = compile_pose(path,concurrent=True)
        crops = np.random.default_rng(109).standard_normal((17,3,256,192),dtype=np.float32)
        assert infer_crops(multi,[]) == []
        try:
            infer_crops(multi,[crops[0],crops[1,:2]])
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid input shape accepted')
        predictions = infer_crops(multi,crops)
        assert len(predictions)==len(crops)
        for x,pair in zip(crops,predictions):
            expected=live({0:x[None]})
            for k,y in enumerate(pair):
                np.testing.assert_allclose(y,expected[k],rtol=1e-5,atol=1e-5,equal_nan=False)
                np.testing.assert_array_equal(y.argmax(-1),expected[k].argmax(-1))
        print(path.name, 'passed',len(predictions), 'ordered crops')
