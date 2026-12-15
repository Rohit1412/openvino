"""Compare actual CPU kernels using separate processes and identical stream settings."""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SECONDS = 2.5
PAIRS = 4


def reply(data):
    print(json.dumps(data), flush=True)


def worker(path, destination):
    import openvino as ov
    from compare import measure
    from auto_ht import predict

    core = ov.Core()
    model = core.read_model(path)
    rng = np.random.default_rng(142)
    xs = [{0: rng.standard_normal(list(model.input().shape), dtype=np.float32)} for _ in range(12)]
    reply(dict(version=ov.__version__, cpu=core.get_property('CPU', 'FULL_DEVICE_NAME')))
    for line in sys.stdin:
        command = line.strip()
        if command in ('LATENCY', 'THROUGHPUT'):
            mode = command
            config = dict(PERFORMANCE_HINT=mode, INFERENCE_PRECISION_HINT='f32',
                          ENABLE_HYPER_THREADING=False, INFERENCE_NUM_THREADS=6,
                          NUM_STREAMS=1 if mode == 'LATENCY' else 6)
            cm = core.compile_model(model, 'CPU', config)
            heads = []
            for n in cm.get_runtime_model().get_ordered_ops():
                info = n.get_rt_info()
                if '/head/final_layer' in n.friendly_name and info['layerType'].value == 'Convolution':
                    heads.append([info[k].value for k in ('primitiveType','originalLayersNames','outputLayouts')])
            assert len(heads) == 2
            if mode == 'THROUGHPUT':
                outputs = predict(cm, xs)
            else:
                ys = [list(cm(x).values()) for x in xs]
                outputs = [np.stack(y) for y in zip(*ys)]
            np.savez(destination, *outputs)
            reply(dict(heads=heads, threads=cm.get_property('INFERENCE_NUM_THREADS'),
                       streams=cm.get_property('NUM_STREAMS')))
        elif command == 'release':
            del cm
            reply('released')
        elif command == 'profile':
            from collections import Counter
            cfg = dict(config, PERF_COUNT=True)
            prof = core.compile_model(model,'CPU',cfg)
            req = prof.create_infer_request()
            for _ in range(25):
                req.infer(xs[0], share_inputs=True)
            summary = Counter()
            for p in req.get_profiling_info():
                us = round(p.real_time.total_seconds()*1e6)
                if us:
                    summary[p.node_type] += us
                    if '/head/final_layer' in p.node_name:
                        summary[p.node_name] += us
            reply(dict(summary))
            del req, prof
        else:
            reply(measure(cm, xs[int(command)], SECONDS, mode == 'THROUGHPUT'))


def talk(p, command=None):
    if command is not None:
        print(command, file=p.stdin, flush=True)
    msg = p.stdout.readline()
    if not msg:
        raise RuntimeError(f'Worker exited with {p.poll()}')
    return json.loads(msg)


def run(path, folder, output, writer):
    procs = {}
    try:
        for name in ('default','avx2'):
            env = os.environ.copy()
            for k in ('ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA'):
                env.pop(k, None)
            if name == 'avx2':
                env['ONEDNN_MAX_CPU_ISA'] = 'AVX2'
            procs[name] = subprocess.Popen([sys.executable, __file__, str(path), str(folder/f'{name}.npz')],
                                           env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            print(name,talk(procs[name]),flush=True)
        for mode in ('LATENCY','THROUGHPUT'):
            meta = {name:talk(p, mode) for name,p in procs.items()}
            print(path.name,mode,meta,flush=True)
            for name,isa in [('default','avx512'), ('avx2','avx2')]:
                assert all(isa in head[0] for head in meta[name]['heads'])
                assert meta[name]['threads']==6 and meta[name]['streams']==(1 if mode=='LATENCY' else 6)
            with np.load(folder/'default.npz') as a, np.load(folder/'avx2.npz') as b:
                assert a.files == b.files and len(a.files)==2
                errors, peaks = [], 0
                for k in a.files:
                    x, y = a[k], b[k]
                    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
                    errors.append(float(np.max(abs(x-y))))
                    peaks += int(np.count_nonzero(x.argmax(-1)!=y.argmax(-1)))
                    np.testing.assert_allclose(x, y, atol=1e-5,rtol=1e-5)
            for i in range(PAIRS):
                for name in list(procs)[::1 if i%2==0 else -1]:
                    row=dict(model=path.stem[:6], mode=mode, pair=i+1, case=name,
                             kernel=meta[name]['heads'][0][0], threads=meta[name]['threads'],
                             streams=meta[name]['streams'], max_error=max(errors), changed_peaks=peaks,
                             **talk(procs[name], str(i)))
                    if writer is None:
                        writer = csv.DictWriter(output,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    output.flush()
                    print(row,flush=True)
            for name,p in procs.items():
                if mode == 'LATENCY':
                    print('Separate profile (us)',path.name,name,talk(p, 'profile'),flush=True)
                talk(p, 'release')
    finally:
        for p in procs.values():
            p.stdin.close()
            p.wait()
    return writer


if __name__=='__main__':
    if len(sys.argv) == 3:
        worker(*sys.argv[1:])
    else:
        paths = sorted(ROOT.glob('rtmw_?_simcc_cocktail14_256x192.xml'))
        assert len(paths)==2
        with tempfile.TemporaryDirectory() as folder, open('isa.csv','x', newline='') as out:
            writer = None
            for path in paths:
                writer = run(path,Path(folder),out,writer)
