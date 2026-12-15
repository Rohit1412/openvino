"""Experimental local RTMW CPU compiler for the two study IRs. Leaves both IRs intact."""
from pathlib import Path

import numpy as np
import openvino as ov

from jit import ROOT, describe, load
from pose_cpu import infer_crops


def compile_trial(path, *, concurrent=False):
    """Select the tested FP32 kernel only for two 7x7 layers. Fail if selection differs."""
    path = Path(path)
    if path.name not in {f'rtmw_{size}_simcc_cocktail14_256x192.xml' for size in ('l','m')}:
        raise ValueError('Use the RTMW-L or RTMW-M 256x192 study IR')
    core = ov.Core()
    model = load(core, path, 'jit_avx512')
    config = {'INFERENCE_PRECISION_HINT': 'f32',
              'PERFORMANCE_HINT': 'THROUGHPUT' if concurrent else 'LATENCY'}
    cm = core.compile_model(model, 'CPU', config)
    if not all(h[0] == 'jit_avx512_f32' for h in describe(cm)):
        raise RuntimeError('Compiled graph did not select both tested kernels. Use the original model.')
    return cm


if __name__ == '__main__':
    rng = np.random.default_rng(1909)
    crops = rng.standard_normal((17,3,256,192),dtype=np.float32)
    for size in ('l','m'):
        path=ROOT/f'rtmw_{size}_simcc_cocktail14_256x192.xml'
        baseline=ov.Core().compile_model(str(path),'CPU',{'PERFORMANCE_HINT':'LATENCY'})
        expected=[tuple(baseline({0:crop[None]}).values()) for crop in crops]
        for concurrent in (False,True):
            cm=compile_trial(path,concurrent=concurrent)
            if concurrent:
                actual=infer_crops(cm,crops)
            else:
                actual=[tuple(cm({0:crop[None]}).values()) for crop in crops]
            assert len(actual)==len(expected)
            err=0
            peaks=0
            for a,b in zip(expected,actual):
                assert len(a)==len(b)==2
                for x,y in zip(a,b):
                    assert np.isfinite(x).all() and np.isfinite(y).all()
                    np.testing.assert_allclose(x,y,atol=1e-5,rtol=1e-5)
                    peaks+=int(np.count_nonzero(x.argmax(-1)!=y.argmax(-1)))
                    err=max(err,float(np.max(abs(x-y))))
            print(path.name, 'concurrent',concurrent,'crops',len(crops),'max error',err,'changed peaks',peaks,flush=True)
            del cm
        del baseline
