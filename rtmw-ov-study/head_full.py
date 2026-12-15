"""Test the padding hypothesis in the complete in-memory RTMW graph."""
import csv
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops

from compare import measure


def pad_heads(m):
    nodes = {n.friendly_name:n for n in m.get_ordered_ops()}
    for layer in ('final_layer','final_layer2'):
        prefix = '/head/' + layer
        conv = nodes[prefix + '/conv/Conv/WithoutBiases']
        add = nodes[prefix + '/conv/Conv']
        relu = nodes[prefix + '/activate/Relu']
        assert relu.get_type_name() == 'Relu'
        w = conv.input_value(1).get_node().get_data()
        b = add.input_value(1).get_node().input_value(0).get_node().get_data()
        assert w.shape[0] == b.size == 133 and w.shape[2:] == (7,7)
        wp = np.pad(w,[(0,11),(0,0),(0,0),(0,0)])
        bp = np.pad(b,(0,11)).reshape(1,144,1,1)
        y = ops.convolution(conv.input_value(0),ops.constant(wp),[1,1],[3,3],[3,3],[1,1])
        z = ops.slice(ops.relu(ops.add(y,ops.constant(bp))),[0],[133],[1],[1])
        relu.output(0).replace(z.output(0))
    m.validate_nodes_and_infer_types()
    return m


def test(p,writer):
    core = ov.Core()
    base = core.compile_model(str(p),'CPU')
    candidate = core.compile_model(pad_heads(core.read_model(str(p))),'CPU')
    rng = np.random.default_rng(301)
    xs = [{0:rng.standard_normal((1,3,256,192),dtype=np.float32)} for _ in range(12)]
    error = 0
    peaks = 0
    for x in xs:
        a,b = base(x),candidate(x)
        for i in range(2):
            np.testing.assert_allclose(a[i],b[i],atol=1e-5,rtol=1e-5,equal_nan=False)
            error = max(error,float(np.max(np.abs(a[i]-b[i]))))
            peaks += int(np.count_nonzero(a[i].argmax(-1)!=b[i].argmax(-1)))
    cases = [('base',base),('padded',candidate)]
    for trial in range(4):
        for name,cm in cases[::1 if trial%2==0 else -1]:
            assert cm.get_property('INFERENCE_NUM_THREADS') == 6
            result = measure(cm,xs[trial],3,False)
            row = [p.stem[:6],trial+1,name,result['median_ms'],result['p95_ms'],result['count'],error,peaks]
            writer.writerow(row)
            print(row,flush=True)


if __name__ == '__main__':
    with open('head_full.csv','w',newline='',buffering=1) as out:
        writer = csv.writer(out)
        writer.writerow(['model','trial','variant','median_ms','p95_ms','count','max_error','changed_peaks'])
        for path in sorted(Path().glob('rtmw_?_simcc_cocktail14_256x192.xml')):
            test(path,writer)
