"""Isolate both RTMW 7x7 head blocks and compare thread count and channel padding."""
import csv
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops

from compare import measure


def capture(core, model, nodes):
    taps = []
    for layer in ('final_layer', 'final_layer2'):
        prefix = '/head/' + layer
        conv = nodes[prefix + '/conv/Conv/WithoutBiases']
        taps.extend([conv.input_value(0), nodes[prefix + '/activate/Relu'].output(0)])
    probe = ov.Model(taps, model.get_parameters())
    compiled = core.compile_model(probe, 'CPU')
    rng = np.random.default_rng(2026)
    samples = []
    for _ in range(3):
        x = rng.standard_normal(list(model.input().shape), dtype=np.float32)
        results = compiled({0:x})
        samples.append([results[i].copy() for i in range(4)])
    return samples


def make_block(nodes, layer, extra):
    prefix = '/head/' + layer + '/conv/Conv'
    conv = nodes[prefix + '/WithoutBiases']
    weights = conv.input_value(1).get_node().get_data()
    bias = nodes[prefix].input_value(1).get_node().input_value(0).get_node().get_data()
    assert weights.shape[0] == bias.size == 133 and weights.shape[2:] == (7,7)
    param = ops.parameter(list(conv.input_value(0).shape), np.float32)
    w = np.pad(weights, [(0,extra),(0,0),(0,0),(0,0)])
    b = np.pad(bias, (0,extra)).reshape(1,-1,1,1)
    y = ops.convolution(param,ops.constant(w),[1,1],[3,3],[3,3],[1,1])
    y = ops.relu(ops.add(y,ops.constant(b)))
    if extra:
        y = ops.slice(y, [0], [133], [1], [1])
    return ov.Model([y], [param])


def run_layer(core, model_id, layer, nodes, pairs, writer):
    variants = {}
    for label,threads,extra in [('base',6,0),('ht',12,0),('padded',6,11)]:
        block = make_block(nodes,layer,extra)
        cfg = {'PERFORMANCE_HINT':'LATENCY','INFERENCE_NUM_THREADS':threads,
               'ENABLE_HYPER_THREADING':threads==12}
        probe = core.compile_model(block,'CPU',dict(cfg,PERF_COUNT=True))
        req = probe.create_infer_request()
        req.infer({0:pairs[0][0]})
        kernel = ','.join(p.exec_type for p in req.get_profiling_info() if p.node_type=='Convolution')
        assert kernel
        del req,probe
        cm = core.compile_model(block,'CPU',cfg)
        assert cm.get_property('INFERENCE_NUM_THREADS') == threads
        assert cm.get_property('NUM_STREAMS') == 1
        errors = []
        for x,expected in pairs:
            y = cm({0:x})[0]
            assert y.shape == expected.shape and np.isfinite(y).all()
            np.testing.assert_allclose(y,expected,atol=1e-4,rtol=1e-4,equal_nan=False)
            errors.append(float(np.max(np.abs(y-expected))))
        variants[label] = (cm,threads,kernel,max(errors))
    for i,(x,_) in enumerate(pairs):
        names = list(variants)
        for label in names[i:] + names[:i]:
            cm,threads,kernel,error = variants[label]
            result = measure(cm,{0:x},1.5,False)
            row = [model_id,layer,'x'.join(map(str,x.shape)),label,threads,kernel,i+1,error,
                   result['median_ms'],result['p95_ms'],result['count']]
            writer.writerow(row)
            print(row,flush=True)


if __name__ == '__main__':
    core = ov.Core()
    print(ov.__version__,core.get_property('CPU','FULL_DEVICE_NAME'),flush=True)
    paths = sorted(Path('.').glob('rtmw_?_simcc_cocktail14_256x192.xml'))
    assert len(paths)==2
    with open('head_blocks.csv','w',newline='',buffering=1) as out:
        writer = csv.writer(out)
        writer.writerow(['model','layer','input','variant','threads','kernel','trial',
                         'max_abs_error','median_ms','p95_ms','count'])
        for path in paths:
            m = core.read_model(str(path))
            nodes = {n.friendly_name:n for n in m.get_ordered_ops()}
            samples = capture(core,m,nodes)
            for i,layer in enumerate(['final_layer','final_layer2']):
                run_layer(core,path.stem[:6],layer,nodes,[s[i*2:i*2+2] for s in samples],writer)
