"""Paired throughput benchmark for the i5-11400H. Run from the study directory."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import openvino as ov
from compare import measure

# Exploratory screen, fixed before collecting results.
# Require >=5% paired gain and >=5/6 wins on each RTMW, and no control below -3%.
SEED = 1207
N = 6
SECONDS = 4


def predict(cm, xs):
    q = ov.AsyncInferQueue(cm)
    got = {}
    def done(req, i):
        got[i] = [req.get_output_tensor(j).data.copy() for j in range(len(cm.outputs))]
    q.set_callback(done)
    for i, x in enumerate(xs):
        q.start_async(x, userdata=i, share_inputs=True)
    q.wait_all()
    assert len(got) == len(xs)
    return [np.stack([got[i][j] for i in range(len(xs))]) for j in range(len(cm.outputs))]


def prepare(core, path):
    if path.suffix == '.onnx':
        meta = json.loads(path.with_suffix('.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha256']
    model = core.read_model(str(path))
    shape = model.input().partial_shape
    if shape.is_dynamic:
        shape[0] = 1
        model.reshape(shape)
    shape = list(model.input().shape)
    assert shape[0] == 1
    rng = np.random.default_rng(SEED)
    xs = [{0:rng.standard_normal(shape,dtype=np.float32)} for _ in range(12)]
    cases = {}
    for label in ['auto','ht_off']:
        config = {'PERFORMANCE_HINT':'THROUGHPUT'}
        if label == 'ht_off':
            config['ENABLE_HYPER_THREADING'] = False
        cm = core.compile_model(model,'CPU',config)
        props = {k: str(cm.get_property(k)) for k in ('INFERENCE_NUM_THREADS','NUM_STREAMS',
                 'ENABLE_HYPER_THREADING','INFERENCE_PRECISION_HINT')}
        print(path.stem,shape,label,props,flush=True)
        cases[label]=(cm,props)
    a,b = [predict(cm,xs) for cm,_ in cases.values()]
    assert len(a)==len(b)
    error,peaks,close = 0,0,True
    for x,y in zip(a,b):
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        error = max(error,float(np.max(np.abs(x-y))))
        peaks += int(np.count_nonzero(x.argmax(-1)!=y.argmax(-1)))
        close &= np.allclose(x,y,atol=1e-5,rtol=1e-5)
    return cases,xs,dict(max_error=error,changed_peaks=peaks,allclose=close)


def main():
    core=ov.Core()
    paths=[Path(p) for p in sys.argv[1:]] or sorted(Path.cwd().glob('rtmw_?_*.xml')) + sorted(Path('controls').glob('*.onnx'))
    print(ov.__version__,core.get_property('CPU','FULL_DEVICE_NAME'),flush=True)
    rng=random.Random(SEED)
    # Two passes separated by other models. Reverse the order in each matched pair on the second pass.
    rng.shuffle(paths)
    orders={p:rng.sample([1,-1,1],3) for p in paths}
    writer=None
    with open('auto_ht.csv','w',newline='',buffering=1) as out:
        for block in range(2):
            for path in paths:
                cases,xs,checks=prepare(core,path)
                for i,direction in enumerate(orders[path]):
                    trial=block*3+i+1
                    for rank,label in enumerate(list(cases)[::direction*(-1)**block]):
                        cm,props=cases[label]
                        metrics=measure(cm,xs[trial-1],SECONDS,True)
                        row=dict(model=path.stem.split('_simcc')[0],trial=trial,position=rank+1,
                                 setting=label,**props,**checks,**metrics)
                        if writer is None:
                            writer=csv.DictWriter(out,fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                        print(row['model'],trial,label,metrics['fps'],flush=True)
                        del cm
                del cases,xs


if __name__ == '__main__':
    main()
