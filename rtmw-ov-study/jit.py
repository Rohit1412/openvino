"""Test an alternative implementation only for the two final 7x7 convolutions."""
import argparse
import csv
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import openvino as ov

from auto_ht import predict
from compare import measure

ROOT = Path(__file__).resolve().parent
LAYERS = ['/head/' + s + '/conv/Conv/WithoutBiases' for s in ('final_layer','final_layer2')]


def load(core,path,impl):
    if not impl:
        return core.read_model(str(path))
    tree = ET.parse(path)
    for name in LAYERS:
        node = tree.find(f'./layers/layer[@name="{name}"]')
        assert node.attrib['type']=='Convolution'
        node.find('data').set('PrimitivesPriority','cpu:'+impl)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)/'probe.xml'
        tree.write(tmp, encoding='utf-8')
        return core.read_model(str(tmp), str(path.with_suffix('.bin')))


def describe(cm):
    meta = {n.friendly_name: n.get_rt_info() for n in cm.get_runtime_model().get_ordered_ops()}
    return [(meta[k]['primitiveType'].value,meta[k]['originalLayersNames'].value,
             meta[k]['outputLayouts'].value) for k in LAYERS]


def test(path, writer, auto):
    core=ov.Core()
    print(ov.__version__,core.get_property('CPU','FULL_DEVICE_NAME'),flush=True)
    rng=np.random.default_rng(142)
    xs=[{0:rng.standard_normal((1,3,256,192),dtype=np.float32)} for _ in range(12)]
    for mode, streams in [('LATENCY',1),('THROUGHPUT',6)]:
        config=dict(PERFORMANCE_HINT=mode, INFERENCE_PRECISION_HINT='f32', ENABLE_HYPER_THREADING=False,
                    INFERENCE_NUM_THREADS=6, NUM_STREAMS=streams)
        if auto:
            config = dict(PERFORMANCE_HINT=mode, INFERENCE_PRECISION_HINT='f32')
        cases={}
        for key,impl in [('default',None),('jit','jit_avx512')]:
            cm=core.compile_model(load(core,path,impl),'CPU',config)
            heads=describe(cm)
            print(path.name,mode,key,heads,flush=True)
            settings=(cm.get_property('INFERENCE_NUM_THREADS'),cm.get_property('NUM_STREAMS'))
            if key == 'default' and auto:
                threads,streams=settings
            elif not auto:
                threads=6
            assert settings==(threads,streams)
            print('settings',settings,cm.get_property('ENABLE_HYPER_THREADING'),flush=True)
            expected='brgconv_avx512' if not impl else impl
            if not all(expected in head[0] for head in heads):
                print('Kernel unavailable, skip',flush=True)
                return
            cases[key]=cm
        if mode=='LATENCY':
            def check(cm):
                return list(zip(*(list(cm(x).values()) for x in xs)))
        else:
            def check(cm):
                return predict(cm,xs)
        a,b=[check(cm) for cm in cases.values()]
        assert len(a)==len(b)==2
        err,peaks=0,0
        for x,y in zip(a,b):
            x,y=np.asarray(x),np.asarray(y)
            assert np.isfinite(x).all() and np.isfinite(y).all()
            np.testing.assert_allclose(x,y,rtol=1e-5,atol=1e-5)
            err=max(err,float(np.max(abs(x-y))))
            peaks+=int(np.count_nonzero(x.argmax(-1)!=y.argmax(-1)))
        for i in range(6 if auto else 4):
            for key in list(cases)[::1 if i%2==int(auto) else -1]:
                cm=cases[key]
                row=dict(model=path.stem[:6],mode=mode,pair=i+1,case=key,kernel=describe(cm)[0][0],
                         threads=threads,streams=streams,max_error=err,changed_peaks=peaks,
                         **measure(cm,xs[i],2.5,mode=='THROUGHPUT'))
                if writer.fieldnames is None:
                    writer.fieldnames=list(row)
                    writer.writeheader()
                writer.writerow(row)
                print(row,flush=True)
        del cases,cm


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--auto',action='store_true')
    auto=parser.parse_args().auto
    with open('jit_auto.csv' if auto else 'jit.csv','x',newline='',buffering=1) as out:
        writer=csv.DictWriter(out,fieldnames=None)
        for p in sorted(ROOT.glob('rtmw_?_simcc_cocktail14_256x192.xml')):
            test(p,writer,auto)
