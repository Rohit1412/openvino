import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
lab=Path(__file__).parent
def run(model, args, expected):
    result=subprocess.run([sys.executable,str(lab/'local_benchmark.py'),'-m',str(model),'-d','CPU','-niter','4',*args],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(result.stdout+result.stderr)
    actual=dict(re.findall(r'\[ INFO \]\s+([A-Z_]+): (\S+)',result.stdout))
    print(model.name,args,{k:actual.get(k) for k in expected},flush=True)
    assert all(actual.get(k)==v for k,v in expected.items())
models = sorted(lab.glob('rtmw_?_simcc_cocktail14_256x192.xml'))
if len(models) != 2:
    raise RuntimeError('Run prepare_models.py --controls first')
for m in models:
    for args in [['-hint','none','-nthreads','2'],['--perf_hint','none','--number_threads','2'],['--perf_hint=none','--number_threads=2']]:
        run(m,args,{'INFERENCE_NUM_THREADS':'2'})
m=lab/'controls/squeezenet1.1-7.onnx'
with tempfile.TemporaryDirectory() as folder:
    config=Path(folder)/'config.json'
    config.write_text(json.dumps({'CPU':{'INFERENCE_NUM_THREADS':'3','PERF_COUNT':'YES','PERFORMANCE_HINT':'LATENCY'}}))
    run(m,['-load_config',str(config)],{'INFERENCE_NUM_THREADS':'3','PERF_COUNT':'YES','PERFORMANCE_HINT':'LATENCY'})
    run(m,['-load_config',str(config),'--perf_counts=false','--perf_hint=none','--number_threads=2'],{'INFERENCE_NUM_THREADS':'2','PERF_COUNT':'NO'})
run(m,['--perf_hint=latency','-api','async','--number_infer_requests=2','--load_from_file'],{'PERFORMANCE_HINT':'LATENCY','PERFORMANCE_HINT_NUM_REQUESTS':'2'})
run(m,['--perf_counts_sort','sort'],{'PERF_COUNT':'YES'})
