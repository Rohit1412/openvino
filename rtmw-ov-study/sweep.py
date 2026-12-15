from pathlib import Path
import csv
import sys
import numpy as np
import openvino as ov
from compare import measure

core = ov.Core()
configs = {'lat': [(0,0),(4,1),(8,1),(12,1)], 'rate': [(0,0),(6,2),(6,3),(6,6),(12,3),(12,12)]}


def build(model,mode,t,s):
    cfg = {'PERFORMANCE_HINT':'LATENCY' if mode=='lat' else 'THROUGHPUT'}
    if t:
        cfg.update(INFERENCE_NUM_THREADS=t, NUM_STREAMS=s, ENABLE_HYPER_THREADING=t>6)
    return core.compile_model(model,'CPU',cfg)


def check(cm,inputs,refs):
    q = ov.AsyncInferQueue(cm)
    outputs = {}
    def capture(req,i):
        outputs[i] = [o.copy() for o in req.results.values()]
    q.set_callback(capture)
    for i,x in enumerate(inputs):
        q.start_async(x,userdata=i,share_inputs=True)
    q.wait_all()
    assert len(outputs)==len(inputs)
    errors = []
    peaks = 0
    for i,ref in enumerate(refs):
        assert len(ref)==len(outputs[i])==2
        for a,b in zip(ref,outputs[i]):
            np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-5,equal_nan=False)
            errors.append(np.max(np.abs(a-b)))
            peaks+=int(np.count_nonzero(a.argmax(-1)!=b.argmax(-1)))
    return max(errors), peaks


def run(confirm):
    writer = None
    with open('confirm.csv' if confirm else 'sweep.csv','w',newline='') as f:
        for p in sorted(Path().glob('rtmw_*.xml')):
            model = core.read_model(str(p))
            rng = np.random.default_rng(77 if confirm else 42)
            inputs = [{0:rng.standard_normal(list(model.input().shape),dtype=np.float32)} for _ in range(12)]
            baseline = build(model,'lat',0,0)
            refs = [[v.copy() for v in baseline(x).values()] for x in inputs]
            del baseline
            for mode,options in configs.items():
                if confirm:
                    with open('sweep.csv') as data:
                        candidates=[r for r in csv.DictReader(data) if r['model']==p.stem[:6] and r['mode']==mode and r['setting']!='default']
                    best = min(candidates,key=lambda r:float(r['median_ms']) if mode=='lat' else -float(r['fps']))
                    options=[(0,0),tuple(map(int,best['setting'].split('x')))]
                models = {}
                for t,s in options:
                    name = f'{t}x{s}' if t else 'default'
                    cm = build(model,mode,t,s)
                    error,peaks=check(cm,inputs,refs)
                    props = dict(model=p.stem[:6],mode=mode,setting=name,threads=cm.get_property('INFERENCE_NUM_THREADS'),
                                 streams=cm.get_property('NUM_STREAMS'),max_error=error,changed_peaks=peaks)
                    if confirm:
                        models[name]=(cm,props)
                    else:
                        result = dict(**props,trial=1,**measure(cm,inputs[0],3,mode=='rate'))
                        if writer is None:
                            writer=csv.DictWriter(f,fieldnames=result)
                            writer.writeheader()
                        writer.writerow(result)
                        f.flush()
                        print(result,flush=True)
                    del cm
                if confirm:
                    for i in range(4):
                        for name in list(models)[::1 if i%2==0 else -1]:
                            cm,props=models[name]
                            result=dict(**props,trial=i+1,**measure(cm,inputs[i],4,mode=='rate'))
                            if writer is None:
                                writer=csv.DictWriter(f,fieldnames=result)
                                writer.writeheader()
                            writer.writerow(result)
                            f.flush()
                            print(result,flush=True)
                            del cm
                    models.clear()


if __name__=='__main__':
    run('--confirm' in sys.argv)
