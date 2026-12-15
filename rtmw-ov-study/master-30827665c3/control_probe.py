"""Check which control layers match the RTMW geometry and test an overbroad priority override."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import openvino as ov
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from compare import measure

def run(path,writer):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(path.with_suffix('.json').read_text())['sha256']
    model=core.read_model(str(path))
    shape=model.input().partial_shape
    if shape.is_dynamic:
        shape[0]=1
        model.reshape(shape)
    rng=np.random.default_rng(115)
    xs=[{0:rng.standard_normal(list(model.input().shape),dtype=np.float32)} for _ in range(4)]
    layers=[n for n in model.get_ordered_ops() if n.get_type_name()=='Convolution']
    broad=[]
    for n in layers:
        attrs=n.get_attributes()
        k=tuple(n.input_value(1).shape[-2:])
        if tuple(attrs['strides'])==(1,1) and k in [(3,3),(5,5),(7,7)]:
            broad.append(n)
    narrow=[n for n in broad if n.input_value(1).shape[-1]==7]
    print(path.name,'dense',len(layers),'stride 1 7x7',len(narrow),'stride 1 3/5/7',len(broad),flush=True)
    if not broad:
        return
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        ov.serialize(model,str(d/'base.xml'),str(d/'weights.bin'))
        tree=ET.parse(d/'base.xml')
        names={n.friendly_name for n in broad}
        targets=[layer for layer in tree.findall("./layers/layer[@type='Convolution']") if layer.get('name') in names]
        assert len(targets)==len(broad)
        for layer in targets:
            layer.find('data').set('PrimitivesPriority','cpu:jit_avx512')
        tree.write(d/'trial.xml',encoding='utf-8')
        # Batch-normalization folding renames the ResNet convolutions. Follow the fused consumer.
        aliases={name:name for name in names}
        for n in broad:
            for port in n.output(0).get_target_inputs():
                consumer=port.get_node()
                if consumer.get_type_name()=='BatchNormInference':
                    aliases[consumer.friendly_name]=n.friendly_name
        for mode in ['LATENCY','THROUGHPUT']:
            cases={}
            metadata={}
            for key in ['base','trial']:
                m=core.read_model(str(d/f'{key}.xml'),str(d/'weights.bin'))
                cm=core.compile_model(m,'CPU',{'PERFORMANCE_HINT':mode,'INFERENCE_PRECISION_HINT':'f32'})
                cases[key]=cm
                kernels={}
                for node in cm.get_runtime_model().get_ordered_ops():
                    info=node.get_rt_info()
                    if info['layerType'].value=='Convolution':
                        for name in info['originalLayersNames'].value.split(','):
                            if name in aliases:
                                kernels[aliases[name]]=(info['primitiveType'].value,info['outputLayouts'].value)
                metadata[key]=kernels
                print(mode,key,cm.get_property('INFERENCE_NUM_THREADS'),cm.get_property('NUM_STREAMS'),
                      len(kernels),set(kernels.values()),flush=True)
            a,b=cases.values()
            assert all(a.get_property(prop)==b.get_property(prop) for prop in ('INFERENCE_NUM_THREADS','NUM_STREAMS'))
            assert set(metadata['base'])==set(metadata['trial'])==names
            changed=sum(metadata['base'][n]!=metadata['trial'][n] for n in names)
            print('changed',changed,flush=True)
            if not changed:
                continue
            err=0
            for x in xs:
                y,z=a(x)[0],b(x)[0]
                np.testing.assert_allclose(y,z,atol=1e-4,rtol=1e-4,equal_nan=False)
                err=max(err,float(abs(y-z).max()))
            for i,x in enumerate(xs):
                for key in list(cases)[::1 if i%2==0 else -1]:
                    r=measure(cases[key],x,1.2,mode=='THROUGHPUT')
                    writer.writerow([path.stem,mode,i+1,key,changed,err,r['median_ms'],r['fps'],r['requests']])
            del cases,a,b,cm

core=ov.Core()
print(ov.__version__,core.get_property('CPU','FULL_DEVICE_NAME'),flush=True)
with open('controls.csv','x',newline='',buffering=1) as f:
    writer=csv.writer(f)
    writer.writerow('model mode pair case changed max_error median_ms fps requests'.split())
    for path in sorted((ROOT/'controls').glob('*.onnx')):
        run(path,writer)
