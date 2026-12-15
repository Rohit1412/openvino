import csv
from collections import Counter
from pathlib import Path
import numpy as np
import openvino as ov

core = ov.Core()
with open('operators.csv','w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['model','threads','operation','kernel','us','node'])
    for p in sorted(Path().glob('rtmw_*.xml')):
        model = core.read_model(str(p))
        x = np.random.default_rng(42).standard_normal(list(model.input().shape),dtype=np.float32)
        for ht in (False, True):
            cm = core.compile_model(model,'CPU',{'PERF_COUNT':True,'ENABLE_HYPER_THREADING':ht})
            t = cm.get_property('INFERENCE_NUM_THREADS')
            req = cm.create_infer_request()
            for _ in range(60):
                req.infer({0:x},share_inputs=True)
            groups = Counter()
            nodes = []
            for info in req.get_profiling_info():
                us = round(info.real_time.total_seconds()*1e6)
                if us:
                    groups[info.node_type] += us
                    nodes.append((us,info.node_name,info.exec_type))
                    writer.writerow([p.stem[:6],t,info.node_type,info.exec_type,us,info.node_name])
            f.flush()
            print(p.stem[:6],t,sum(groups.values()),groups.most_common(7),sorted(nodes,reverse=True)[:4],flush=True)
            del req,cm
