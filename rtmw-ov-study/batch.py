"""Validate and benchmark fixed batches on the two studied FP32 RTMW IRs."""
import csv
from pathlib import Path
import numpy as np
import openvino as ov
from compare import measure
from sweep import check


def set_batch(model, size):
    if size == 1:
        return model
    if size < 1 or list(model.input().shape) != [1,3,256,192]:
        raise ValueError('Expected a positive batch size and the 256x192 export')
    nodes = {n.friendly_name:n for n in model.get_ordered_ops()}
    for name,spatial in [('/head/Reshape',48),('/head/Reshape_1',192)]:
        n = nodes[name]
        if (n.get_type_name() != 'Reshape' or not n.get_attributes()['special_zero']
                or list(n.output(0).shape) != [1,133,spatial]
                or list(n.input_value(1).get_node().get_data()) != [1,133,-1]):
            raise ValueError(f'Unsupported reshape at {name}')
        # With special_zero, 0 copies the corresponding input dimension.
        shape = ov.opset13.constant([0,133,-1], dtype=np.int64)
        n.input(1).replace_source_output(shape.output(0))
    model.reshape([size,3,256,192])
    assert sorted(list(o.shape) for o in model.outputs)==[[size,133,384],[size,133,512]]
    return model


def test(path,writer):
    core = ov.Core()
    data = np.random.default_rng(107).standard_normal((24,3,256,192),dtype=np.float32)
    cm = core.compile_model(str(path),'CPU')
    refs = [[v.copy() for v in cm({0:x[None]}).values()] for x in data]
    del cm
    cases = {}
    for size in [1,2,4]:
        m = set_batch(core.read_model(str(path)),size)
        cm = core.compile_model(m,'CPU',{'PERFORMANCE_HINT':'THROUGHPUT'})
        batches = [{0:data[i:i+size]} for i in range(0,len(data),size)]
        expected = [[np.concatenate(parts) for parts in zip(*refs[i:i+size])] for i in range(0,len(data),size)]
        delta, peaks = check(cm,batches,expected)
        cases[size]=(cm,batches,delta,peaks)
        print(path.stem[:6],size,cm.get_property('NUM_STREAMS'),delta,peaks,flush=True)
    for i,order in enumerate([[1,2,4],[2,4,1],[4,1,2]]):
        for size in order:
            cm,batches,delta,peaks=cases[size]
            metrics = measure(cm,batches[i],4,True)
            row = [path.stem[:6],size,i+1,cm.get_property('INFERENCE_NUM_THREADS'),cm.get_property('NUM_STREAMS'),
                   metrics['requests'],metrics['process_cpu_pct'],metrics['fps'],round(metrics['fps']*size,2),delta,peaks]
            writer.writerow(row)
            print(row,flush=True)


if __name__ == '__main__':
    with open('batch.csv','w',newline='',buffering=1) as out:
        writer=csv.writer(out)
        writer.writerow(['model','batch','trial','threads','streams','requests','cpu','batches_s','crops_s','max_error','changed_peaks'])
        for p in sorted(Path().glob('rtmw_*.xml')):
            test(p,writer)
