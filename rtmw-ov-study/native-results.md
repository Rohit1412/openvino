# Native OpenVINO CPU reproduction

Run `.\.venv\Scripts\python.exe native.py` followed by `.\.venv\Scripts\python.exe native_report.py` in this folder. These commands regenerate the IR files, native.csv and this report.

OpenVINO 2026.5.1 on an i5-11400H. Both original ONNX models were saved with ov.save_model and compress_to_fp16=False. Each XML was read back with Core.read_model. The default calls Core.compile_model(model, "CPU") without additional settings. The next two configurations request 12 threads, first alone and then with Hyper-Threading explicitly enabled. Throughput uses the throughput hint with automatic queue depth. Each row shows medians over three seeded input tensors, ten warmup submissions and three seconds per tensor. Trials were sequential and short. CPU is process time normalized over 12 logical processors.

| Model | Configuration | Threads | Streams | Requests | Process CPU | Median sync ms | Requests/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTMW_L | default | 6 | 1 | 1 | 49.7% | 35.72 | 27.5 |
| RTMW_L | threads_only | 6 | 1 | 1 | 48.7% | 37.03 | 25.54 |
| RTMW_L | threads_and_ht | 12 | 1 | 1 | 86.8% | 40.75 | 23.18 |
| RTMW_L | throughput | 12 | 6 | 6 | 83.0% | - | 28.87 |
| RTMW_M | default | 6 | 1 | 1 | 49.2% | 22.17 | 44.06 |
| RTMW_M | threads_only | 6 | 1 | 1 | 49.6% | 22.13 | 44.62 |
| RTMW_M | threads_and_ht | 12 | 1 | 1 | 95.1% | 22.44 | 43.59 |
| RTMW_M | throughput | 12 | 6 | 6 | 88.3% | - | 51.33 |

The output comparison used synchronous calls on each compiled model before timing. All input changes from the first input changed the raw outputs. The largest absolute output difference against default scheduling on the same input was 4.17e-07. This is a numerical check on synthetic data, not a pose accuracy evaluation.
