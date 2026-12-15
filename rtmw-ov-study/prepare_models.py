"""Download the pinned public models and create FP32 OpenVINO IR files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import openvino as ov


ROOT = Path(__file__).resolve().parent


def verify(path, expected):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != expected:
        raise ValueError(f'SHA-256 mismatch for {path.name}: {digest}')


def obtain(path, url, expected):
    if path.exists():
        verify(path, expected)
    else:
        print('Downloading', path.name, flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / path.name
            with urlopen(url, timeout=180) as response, tmp.open('wb') as out:
                shutil.copyfileobj(response, out)
            verify(tmp, expected)
            tmp.replace(path)
    print('Verified', path.name, flush=True)


def prepare(core, onnx):
    xml = onnx.with_suffix('.xml')
    weights = xml.with_suffix('.bin')
    if xml.exists() != weights.exists():
        raise FileExistsError(f'Incomplete IR pair for {xml.stem}. Move the remaining file before retrying.')
    if not xml.exists():
        with tempfile.TemporaryDirectory(dir=onnx.parent) as folder:
            tmp = Path(folder) / xml.name
            ov.save_model(core.read_model(str(onnx)), str(tmp), compress_to_fp16=False)
            tmp.with_suffix('.bin').replace(weights)
            tmp.replace(xml)
    model = core.read_model(str(xml))
    shapes = [list(out.shape) for out in model.outputs]
    if list(model.input().shape) != [1, 3, 256, 192] or shapes != [[1, 133, 384], [1, 133, 512]]:
        raise ValueError(f'Unexpected model shapes for {xml.name}')
    print('Ready', xml.name, shapes, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls', action='store_true', help='Also download the three control networks')
    args = parser.parse_args()
    print('OpenVINO', ov.__version__)
    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    core = ov.Core()
    for entry in manifest['siblings']:
        name = entry['rfilename']
        url = f"https://huggingface.co/{manifest['modelId']}/resolve/{manifest['sha']}/{name}"
        obtain(ROOT / name, url, entry['lfs']['sha256'])
        prepare(core, ROOT / name)
    if args.controls:
        for record in sorted((ROOT / 'controls').glob('*.json')):
            metadata = json.loads(record.read_text(encoding='utf-8'))
            obtain(record.with_suffix('.onnx'), metadata['url'], metadata['sha256'])


if __name__ == '__main__':
    main()
