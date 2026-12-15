# Reproduce the RTMW CPU performance investigation

**Status on 16 December 2026** — The two head convolutions ran faster with a different AVX-512 implementation on one Core i5-11400H. The result reproduced on OpenVINO 2026.5.1 and the [upstream Windows build at 30827665c3](https://github.com/openvinotoolkit/openvino/actions/runs/49608885587). Independent CPU measurements and labeled-image evaluation are still open. No C++ runtime change is included. This branch holds the experiments and evidence.

| Model on upstream build | Median paired latency change | Median paired throughput change |
|---|---:|---:|
| RTMW-L | −10.0% (5/6 wins) | +13.0% (6/6 wins) |
| RTMW-M | −10.0% (5/6 wins) | +6.7% (4/6 wins) |

Each pair compares the default with a request for `cpu:jit_avx512` only on the two final 7×7 convolutions. Both keep FP32, batch one and the same CPU schedule. Twelve synthetic inputs per model and mode had unchanged peak positions. The smaller model lost two throughput pairs. Two other 3×3 shapes slowed by about 12%. A blanket override would risk regressions.

## On a second machine

Use a fresh directory. Git's sparse checkout avoids downloading the rest of OpenVINO. If you already have this branch, start in its `rtmw-ov-study` subdirectory. The first experiment needs no model download. Use a CPU exposing AVX-512 for this particular comparison. Use at most the physical cores available on that machine.

```sh
git clone --filter=blob:none --no-checkout --depth 1 --single-branch --branch study/rtmw-cpu https://github.com/Rohit1412/openvino.git ov-study
cd ov-study
git sparse-checkout set --no-cone /rtmw-ov-study/
git checkout study/rtmw-cpu
cd rtmw-ov-study
```

Use Python 3.11. The following PowerShell commands reproduce the release environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install openvino==2026.5.1 numpy==2.4.6
.\.venv\Scripts\python.exe run_study.py --threads 6
```

On Linux use the same checkout and run the following commands.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install openvino==2026.5.1 numpy==2.4.6
.venv/bin/python run_study.py --threads 6
```

For the commands below, use the Python executable inside that virtual environment. You can also use an environment containing the exact upstream build. Section 11 of the [field guide](RTMW_CONTRIBUTOR_GUIDE.md) records the artifact, commit and Windows wheel checksum. The public release and the CI artifact are separate builds. Record the actual version in each comparison. The commands in the older guide use the original machine's folder layout. Substitute this checkout's study folder for `$HOME\rtmw-ov-study`.

## Choose an experiment

| Command with the environment's Python | What it measures |
|---|---|
| `python run_study.py --threads 6` | Eight pairs at 768 input channels, 16×12 spatial size and 133 output channels. Approximately ten seconds on the original laptop. |
| `python run_study.py --suite heads --threads 1` | All four RTMW-style head shapes with one worker. |
| `python run_study.py --suite all --threads 6` | Four head shapes and 13 controls. Look for cases where the alternative loses. |
| `python prepare_models.py` | Downloads about 358 MB of [pinned ONNX weights](manifest.json), verifies SHA-256 and writes the FP32 IR pairs if absent. Allow at least 1 GB free. Add `--controls` for the three other networks. |
| `python run_study.py --suite rtmw` | Full RTMW-L and RTMW-M runs after model preparation, with automatic scheduling, six pairs each for synchronous latency and asynchronous throughput. Allow several minutes. |

Close heavy applications, use a fixed power mode and keep CPU temperature as stable as possible. Run one test at a time. The runner saves each session to `runs/<UTC timestamp>/`. Keep `environment.json`, `runtime.log`, the CSV and `summary.txt`. Note power mode and cooling conditions separately. Check the log before sharing it, especially if a command failed. The historical scripts may write CSVs in the current directory. Prefer the runner to preserve the reference results.

**Interpretation** — Confirm `brgconv_avx512_f32` and `jit_avx512_f32` are both present with the same layout and fusion. Missing or skipped kernels make that case inconclusive. Negative latency changes and positive throughput changes favor the alternative. Check both execution orders. The synthetic test includes a 1×1 identity projection to match the input layout. Only the full-model test measures RTMW inference. It excludes detection, cropping, decoding and rendering.

## Evidence and open questions

- [Study guide and reviewer questions](RTMW_CONTRIBUTOR_GUIDE.md) · [upstream full-model data](master-30827665c3/jit_auto.csv) · [shape sweep](master-30827665c3/shapes.csv) · [control networks](master-30827665c3/controls.csv)
- [Release runs](jit_auto.csv) · [profiling](jit_profile.csv) · [scheduling](scheduling.md) · [threading controls](auto_ht.md) · [earlier experiments](experiments.md) · [native IR](native-results.md)
- The priority attribute is an internal experimental mechanism. Verify the same finding on another AVX-512 CPU and identify the selection boundary before proposing a policy change. A model name or channel count alone would be a poor selection rule.
- The [separate CLI fix](https://github.com/Rohit1412/openvino/tree/fix/benchmark-python-option-aliases) addresses ignored long options. Section 9 explains how to reproduce it with a checkout of that branch. Its device configuration bug does not explain the direct runtime measurements.
- AI assisted with scripts, experiments and notes. Personally inspect and reproduce any observations you submit. Follow the [OpenVINO AI usage policy](../AI_USAGE_POLICY.md) and [contribution instructions](../CONTRIBUTING_PR.md).
