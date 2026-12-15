# RTMW CPU scheduling study

This is a local investigation for a potential OpenVINO contribution. The measurements cover inference only. They exclude model compilation, person detection, decoding, cropping, rendering and video I/O.

## Reproduce on Windows

Run from this folder in PowerShell. Follow [the setup instructions](README.md) and prepare the models first. To recreate the environment, use Python 3.11 with OpenVINO 2026.5.1 and NumPy 2.4.6. The commands overwrite the corresponding CSV files.

```powershell
.\.venv\Scripts\python.exe compare.py rtmw_l_simcc_cocktail14_256x192.onnx rtmw_m_simcc_cocktail14_256x192.onnx --seconds 3
.\.venv\Scripts\python.exe concurrency.py
.\.venv\Scripts\python.exe summarize.py
```

The model source is [michele-xilo/rtmpose-onnx](https://huggingface.co/michele-xilo/rtmpose-onnx/tree/45e294d0608924decde18281199629dc61f4bf53). The SHA-256 values for the two ONNX files matched the LFS metadata saved in manifest.json. The original application, model export and settings have not been supplied.

## Test conditions

- Intel Core i5-11400H, six physical cores and twelve logical processors, Windows 11 Home 10.0.26300, Python 3.11.9. The installed OpenVINO wheel reports 2026.5.1-23908-ab249a03430-releases/2026/5.1. The source checkout examined separately was e81014dc52.
- CPU device, FP32 precision hint, static batch one, one seeded synthetic input of shape [1,3,256,192]. The input buffer is shared read-only. Each setting gets ten warmup submissions and three short trials. Hyper-Threading settings rotate across trials. Default means that ENABLE_HYPER_THREADING is omitted.
- LATENCY uses one synchronous request. THROUGHPUT uses AsyncInferQueue at its automatic depth. Timing includes submission and final queue drain. CPU percentage measures process CPU time divided by elapsed time and logical processor count. It cannot establish which cores were active.
- The separate concurrency test keeps THROUGHPUT and the same RTMW-L compiled model throughout. Each trial lasts at least four seconds.
- The output comparison uses one synchronous inference per configuration against the first default latency result for each model. It checks the maximum absolute SimCC difference and the number of changed peak indices. It does not validate every queued output or measure accuracy on annotated images.
- These short trials on a shared laptop are exploratory. Recheck with longer runs, controlled power and thermal conditions, the actual export and representative inputs before making performance claims.

## Where to contribute

The CPU plugin calculates the stream configuration in src/plugins/intel_cpu/src/plugin.cpp. The generate_stream_info function in cpu_streams_calculation.cpp calls apply_hyper_threading in cpu_map_scheduling.cpp. The corresponding tests include tests/unit/streams_info/enable_ht_test.cpp and streams_e2e_test.cpp under src/plugins/intel_cpu.

The optional local documentation draft is excluded from this branch.

For a runtime PR, first reproduce any remaining slowdown on a build of current master. Check the application for serialized requests, preprocessing or postprocessing overhead, and thread limits. If the standalone model is slow, profile individual operations and isolate a reproducible case before changing shared CPU behavior. Record comparable before and after measurements, evaluate pose accuracy on labeled inputs, and run the relevant unit and functional tests.

OpenVINO asks contributors to use a fork and a focused branch, check for duplicate work, disclose AI assistance, personally validate the change and keep the PR in draft during validation. Run the repository code-review skill in a fresh context before marking it ready. No PR has been submitted.

## Results and recommendation

Medians of three trials per setting. See summary.txt for all settings.

| Model | Default latency | Latency with HT enabled | Default async throughput | Async throughput with HT disabled |
| --- | ---: | ---: | ---: | ---: |
| RTMW-L | 43.24 ms | 54.04 ms | 23.52 requests/s | 23.84 requests/s |
| RTMW-M | 38.03 ms | 35.71 ms | 32.55 requests/s | 34.77 requests/s |

In a separate RTMW-L throughput run, one synchronous request at a time delivered 11.62 requests/s at 16.5% process CPU, while six asynchronous requests delivered 17.24 requests/s at 79.7% process CPU. This is a 48% gain within the paired experiment. The six-request result differed substantially between runs, so avoid comparing across sessions. Peak indices were unchanged in the scheduling experiment. Maximum absolute difference was 3.58e-7.

Keep latency mode as the baseline for one live request. For independent crops or frames, compare an asynchronous queue sized by OpenVINO with the current application. Check queue delay and preserve frame IDs. The data does not justify forcing Hyper-Threading across variants. A focused first PR could clarify the CPU guide under the title "[DOCS] Explain CPU utilization and concurrent requests with performance hints".

## Follow-up experiments

Read [experiments.md](experiments.md) for the paired scheduling trials, operator profile, batching comparison and reproduction commands. The initial screen in sweep.csv favored the automatic throughput configuration over six threads with six streams on both models (27.10 vs 26.78 crops/s on L, 43.23 vs 33.38 on M). The repeated comparisons in confirm.csv favored six threads with six streams in all eight pairs. Absolute rates changed between rounds. Treat the gains as specific to this run. The original IR files were unchanged.

For the tested laptop, use pose_cpu.py with preprocessed float32 CHW crops. Compile once and reuse the compiled model. Run the script directly for its local correctness tests. The performance measurements in the report use the benchmark harness, which shares input buffers and excludes copying results. The helper copies inputs and outputs for safe ownership.

```python
from pose_cpu import compile_pose, infer_crops

live = compile_pose("rtmw_l_simcc_cocktail14_256x192.xml")
single = live({0: crops[0][None]})

multi = compile_pose("rtmw_l_simcc_cocktail14_256x192.xml", concurrent=True)
ordered_simcc_pairs = infer_crops(multi, crops)
```

This is a local experiment. The two fixed reshapes belong to the public exports. No runtime patch or claim of a general CPU scheduling defect follows from these results.
