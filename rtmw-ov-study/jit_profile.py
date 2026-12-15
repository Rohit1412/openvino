"""Check the two head timings with alternating runs of profiled full models."""
import csv
from statistics import median
from time import perf_counter

import numpy as np
import openvino as ov
from jit import ROOT, LAYERS, describe, load

core=ov.Core()
rng=np.random.default_rng(142)
xs=[{0:rng.standard_normal((1,3,256,192),dtype=np.float32)} for _ in range(10)]
with open('jit_profile.csv','x',newline='',buffering=1) as out:
    writer=csv.writer(out)
    writer.writerow(['model','case','kernel','head1_us','head2_us','total_heads_us','median_ms','count'])
    for path in sorted(ROOT.glob('rtmw_?_simcc_cocktail14_256x192.xml')):
        cfg=dict(PERFORMANCE_HINT='LATENCY',INFERENCE_PRECISION_HINT='f32',PERF_COUNT=True,
                 ENABLE_HYPER_THREADING=False,INFERENCE_NUM_THREADS=6,NUM_STREAMS=1)
        cases={}
        for name,impl in [('default',None), ('jit','jit_avx512')]:
            cm=core.compile_model(load(core,path,impl),'CPU',cfg)
            assert cm.get_property('INFERENCE_NUM_THREADS')==6 and cm.get_property('NUM_STREAMS')==1
            kernel=describe(cm)[0][0]
            assert kernel==('jit_avx512_f32' if impl else 'brgconv_avx512_f32')
            for x in xs:
                cm(x)
            cases[name]=(cm.create_infer_request(),kernel,[])
        for i in range(100):
            for name in list(cases)[::1 if i%2==0 else -1]:
                req,kernel,times=cases[name]
                t=perf_counter()
                req.infer(xs[i%len(xs)],share_inputs=True)
                times.append(1000*(perf_counter()-t))
        for name,(req,kernel,times) in cases.items():
            profile={p.node_name:p for p in req.get_profiling_info()}
            assert all(profile[k].exec_type == kernel for k in LAYERS)
            us=[round(profile[k].real_time.total_seconds()*1e6) for k in LAYERS]
            row=[path.stem[:6],name,kernel,*us,sum(us),round(median(times),3),len(times)]
            writer.writerow(row)
            print(row,flush=True)
        del req,cm,cases
