"""Save one portable CPU experiment in a fresh directory under runs/."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import openvino as ov


ROOT = Path(__file__).resolve().parent
PROBES = ROOT / 'master-30827665c3'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['one', 'heads', 'all', 'rtmw'], default='one')
    parser.add_argument('--threads', type=int, help='Physical threads for synthetic probes only (default 6)')
    args = parser.parse_args()
    if args.threads is not None and (args.threads < 1 or args.suite == 'rtmw'):
        parser.error('Use a positive thread count for synthetic probes. RTMW uses automatic scheduling.')
    if sys.flags.optimize:
        parser.error('Run without -O so all checks execute.')
    if args.suite == 'rtmw':
        for size in ('l', 'm'):
            for ext in ('xml', 'bin'):
                if not (ROOT / f'rtmw_{size}_simcc_cocktail14_256x192.{ext}').is_file():
                    parser.error('Run prepare_models.py first.')
    now = datetime.now(timezone.utc)
    out = ROOT / 'runs' / now.strftime('%Y%m%d-%H%M%S-%fZ')
    out.mkdir(parents=True)
    core = ov.Core()
    metadata = dict(utc=now.isoformat(), cpu=core.get_property('CPU', 'FULL_DEVICE_NAME'),
                    os=platform.system(), os_release=platform.release(), os_build=platform.version(), python=platform.python_version(),
                    openvino=ov.__version__, numpy=np.__version__, suite=args.suite,
                    threads='auto' if args.suite == 'rtmw' else args.threads or 6)
    print('Results', out, flush=True)
    print(metadata, flush=True)
    (out / 'environment.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    if args.suite == 'rtmw':
        csv = 'jit_auto.csv'
        command = [ROOT / 'jit.py', '--auto']
        expected = 48
    else:
        csv = 'probe.csv'
        pairs = 8 if args.suite == 'one' else 4
        command = [PROBES / 'conv_probe.py', '--suite', args.suite, '--threads', str(metadata['threads']),
                   '--pairs', str(pairs), '--seconds', '0.5' if args.suite == 'one' else '0.2', '--output', csv]
        expected = pairs * {'one': 1, 'heads': 4, 'all': 17}[args.suite]
    with (out / 'runtime.log').open('w', encoding='utf-8') as log:
        result = subprocess.run([sys.executable, *command], cwd=out, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f'Benchmark failed. See {out / "runtime.log"}')
    rows = len((out / csv).read_text(encoding='utf-8').splitlines()) - 1
    if rows != expected:
        print(f'Only {rows}/{expected} rows. Check runtime.log for missing kernels or unsupported shapes.')
        if rows == 0 or args.suite == 'rtmw':
            raise SystemExit('Incomplete comparison. No overall speedup can be reported.')
    summary = subprocess.check_output([sys.executable, PROBES / 'report.py', csv], cwd=out, text=True)
    (out / 'summary.txt').write_text(summary, encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()
