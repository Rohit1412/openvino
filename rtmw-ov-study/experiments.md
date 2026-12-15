# RTMW CPU experiments

Intel Core i5-11400H, Windows 11, OpenVINO 2026.5.1, native FP32 IR, synthetic 256 by 192 inputs. Each comparison uses its own baseline. Timing excludes compilation, image processing and decoding.

## Operator profile

Shares of summed operator counters after 60 synchronous inferences per configuration. The last column combines the two final 7 by 7 convolutions. These counters exclude some overhead and do not measure end-to-end latency.

| Model | Threads | Convolution | Two final layers |
| --- | ---: | ---: | ---: |
| rtmw_l | 6 | 94.0% | 26.0% |
| rtmw_l | 12 | 92.9% | 21.5% |
| rtmw_m | 6 | 91.9% | 28.8% |
| rtmw_m | 12 | 90.6% | 26.3% |

## Scheduling

The screen tested 4, 6, 8 and 12 threads for latency and six stream configurations for throughput. Labels show requested threads x streams. Both 12x3 runs used nine threads. The best nondefault in each category was retested on a fresh seed in four alternating pairs. Each trial used ten warmup submissions and four timed seconds. The throughput queue used automatic depth. The change column is the median of paired percentage changes, which can differ from comparing the two medians. Lower latency and higher throughput count as wins.

| Model | Metric | Candidate | Default median | Candidate median | Paired change | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| rtmw_l | Latency (ms) | 12x1 | 61.88 | 72.06 | +15.8% | 0/4 |
| rtmw_l | Crops/s | 6x6 | 17.44 | 19.62 | +11.5% | 4/4 |
| rtmw_m | Latency (ms) | 12x1 | 31.92 | 37.45 | +12.8% | 0/4 |
| rtmw_m | Crops/s | 6x6 | 31.07 | 35.79 | +11.9% | 4/4 |

## Multiple crops per request

Three four-second trials per batch size with rotating order. All used the throughput hint. The two hard-coded reshape patterns in the pose head were changed in memory only for batches 2 and 4. This test assumes crops are available together. Waiting to fill a batch can add delay for live video.

| Model | Batch | Batch 1 crops/s | Batched crops/s | Paired change | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| rtmw_l | 2 | 18.62 | 17.86 | -3.2% | 1/3 |
| rtmw_l | 4 | 18.62 | 17.80 | -2.3% | 0/3 |
| rtmw_m | 2 | 33.10 | 34.62 | +5.4% | 3/3 |
| rtmw_m | 4 | 33.10 | 31.96 | -1.6% | 0/3 |

## Numerical checks

All checked SimCC outputs passed NumPy allclose with absolute and relative tolerance 1e-5. Maximum absolute difference was 4.17e-07. Maximum changed peak indices per check was 0. The scheduling checks used 12 distinct inputs per model and configuration. The batch checks used 24 distinct crops per model, comparing each slice with the original single-crop model. This does not establish accuracy on labeled images.

## Reproduction

From this folder, use the local virtual environment and run the following commands sequentially. They overwrite the corresponding CSV files. Model source and environment details are in README.md.

```powershell
.\.venv\Scripts\python.exe operators.py
.\.venv\Scripts\python.exe sweep.py
.\.venv\Scripts\python.exe sweep.py --confirm
.\.venv\Scripts\python.exe batch.py
.\.venv\Scripts\python.exe experiment_report.py
```
