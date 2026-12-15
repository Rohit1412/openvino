"""Compare two FP32 CPU convolution implementations on synthetic data, without RTMW weights."""
import argparse
import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
import openvino as ov
from openvino import opset13 as ops

# (input channels, height, width, output channels, kernel)
HEADS = [(1024, 8, 6, 133, 7), (768, 16, 12, 133, 7),
         (768, 8, 6, 133, 7), (576, 16, 12, 133, 7)]
NEIGHBORS = [(768, 16, 12, out, 7) for out in (64, 128, 144, 256)] + [
    (768, 16, 12, 133, 3), (768, 16, 12, 133, 5), (768, 32, 24, 133, 7),
    (256, 16, 12, 133, 7), (64, 16, 12, 133, 7), (64, 56, 56, 64, 3),
    (128, 28, 28, 128, 3), (256, 14, 14, 256, 3), (512, 7, 7, 512, 3)]


def build(shape, folder, rng):
    c, h, w, oc, k = shape
    p = ops.parameter([1, c, h, w], np.float32)
    weights = rng.standard_normal((oc, c, k, k), dtype=np.float32) / np.float32(np.sqrt(c*k*k))
    bias = rng.standard_normal((1, oc, 1, 1), dtype=np.float32)
    # A matching 1x1 projection supplies a channels-last producer as in the full graph.
    projection = ops.convolution(p, ops.constant(np.eye(c,dtype=np.float32)[:,:,None,None]),
                                 [1,1], [0,0], [0,0], [1,1], name='projection')
    conv = ops.convolution(projection, ops.constant(weights), [1, 1], [k//2]*2, [k//2]*2, [1, 1], name='probe')
    y = ops.relu(ops.add(conv, ops.constant(bias), name='bias'), name='activation')
    model = ov.Model([y], [p])
    # Use NHWC buffers at the graph boundary to match the head's internal CPU layout.
    pp = ov.preprocess.PrePostProcessor(model)
    pp.input().model().set_layout(ov.Layout('NCHW'))
    pp.input().tensor().set_layout(ov.Layout('NHWC'))
    pp.output().model().set_layout(ov.Layout('NCHW'))
    pp.output().tensor().set_layout(ov.Layout('NHWC'))
    ov.serialize(pp.build(), str(folder/'base.xml'), str(folder/'weights.bin'))
    tree = ET.parse(folder/'base.xml')
    layer, = tree.findall("./layers/layer[@name='probe']")
    layer.find('data').set('PrimitivesPriority', 'cpu:jit_avx512')
    tree.write(folder/'trial.xml', encoding='utf-8')
    return {0:rng.standard_normal((1,h,w,c), dtype=np.float32)}


def compile_pair(core, folder, threads):
    cases = {}
    for key in ('base', 'trial'):
        model = core.read_model(str(folder/f'{key}.xml'), str(folder/'weights.bin'))
        cm = core.compile_model(model,'CPU', {'INFERENCE_PRECISION_HINT':'f32', 'NUM_STREAMS':1,
                                'INFERENCE_NUM_THREADS':threads, 'ENABLE_HYPER_THREADING':False})
        assert cm.get_property('INFERENCE_NUM_THREADS') == threads and cm.get_property('NUM_STREAMS') == 1
        nodes = [n.get_rt_info() for n in cm.get_runtime_model().get_ordered_ops()]
        op, = [n for n in nodes if n['layerType'].value == 'Convolution' and 'probe' in n['originalLayersNames'].value]
        kernel = op['primitiveType'].value
        layout = op['outputLayouts'].value
        fused = op['originalLayersNames'].value
        reorder = sum(n['layerType'].value == 'Reorder' for n in nodes)
        cases[key] = (cm.create_infer_request(), kernel, layout, fused, reorder)
    return cases


def measure(req, x, seconds):
    for _ in range(3):
        req.infer(x, share_inputs=True, share_outputs=True)
    samples = []
    start = perf_counter()
    while len(samples)<8 or perf_counter()-start < seconds:
        t = perf_counter()
        req.infer(x, share_inputs=True, share_outputs=True)
        samples.append((perf_counter()-t)*1000)
    return median(samples)


def probe(core, shape, args, writer):
    rng = np.random.default_rng(1909)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        x = build(shape,folder,rng)
        cases = compile_pair(core,folder,args.threads)
        a,b = cases.values()
        print(shape, a[1:], b[1:], flush=True)
        if a[1] != 'brgconv_avx512_f32' or b[1] != 'jit_avx512_f32':
            print('Skipping. Requested kernel comparison unavailable.', flush=True)
            return
        assert a[2:] == b[2:], 'Layout, fusion or reorder count changed'
        err = 0
        for _ in range(3):
            x[0][:] = rng.standard_normal(x[0].shape,dtype=np.float32)
            y,z = [req.infer(x,share_inputs=True)[0] for req,*_ in cases.values()]
            assert np.isfinite(y).all() and np.isfinite(z).all()
            np.testing.assert_allclose(y,z,atol=1e-4,rtol=1e-4)
            err = max(err, float(np.max(np.abs(y-z))))
        changes = []
        for i in range(args.pairs):
            order = list(cases)[::1 if i%2==0 else -1]
            ms = {key: measure(cases[key][0], x, args.seconds) for key in order}
            change = 100*(ms['trial']/ms['base']-1)
            changes.append(change)
            writer.writerow([*shape,args.threads,a[2],a[3],a[4],i+1,order[0],ms['base'],ms['trial'],change,err])
        print('paired latency change %', round(median(changes),1),'wins',sum(v<0 for v in changes),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--pairs',type=int,default=4)
    parser.add_argument('--seconds',type=float,default=0.20)
    parser.add_argument('--suite',choices=['one','heads','all'],default='one')
    parser.add_argument('--output',default='probe.csv')
    args=parser.parse_args()
    core=ov.Core()
    print(ov.__version__,core.get_property('CPU','FULL_DEVICE_NAME'),vars(args),flush=True)
    shapes={'one':HEADS[1:2], 'heads':HEADS, 'all':HEADS+NEIGHBORS}[args.suite]
    with open(args.output,'x',newline='',buffering=1) as out:
        writer=csv.writer(out)
        writer.writerow('ic h w oc kernel threads layout fused reorders pair first default_ms trial_ms change_pct max_error'.split())
        for shape in shapes:
            probe(core,shape,args,writer)


if __name__ == '__main__':
    main()
