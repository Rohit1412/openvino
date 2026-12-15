# RTMW on OpenVINO CPU | Contributor field guide

Start with the [setup and status page](README.md). The commands below assume a copy in `$HOME\rtmw-ov-study` with a virtual environment and verified models. Use the current setup page for fresh clones. Sections 1 to 10 cover the release environment. Section 11 covers the upstream build.

**Question** — On a six-core laptop, can RTMW return one pose sooner or finish more independent crops per second?

**Earlier scheduling study** — Keep the default latency hint for a single live request. For concurrent RTMW-L crops on this laptop, try the throughput hint with Hyper-Threading disabled. Let OpenVINO choose the streams. RTMW-M was inconsistent, so keep its default until you can measure a repeatable improvement. The evidence does not justify changing OpenVINO's global scheduler.

**Start with section 11.** The CPU performance result reproduced on the official upstream build. Run the standalone experiment and check the slower counterexamples. Section 10 covers the release wheel. Section 9 covers the separate benchmark CLI patch and duplicate search.

**Reading order** — Start with sections 1 and 2 for the concepts and quick demo. Jump to [the latest five-model comparison](auto_ht.md) for the results, then read section 8 for the scheduler investigation. Sections 6 and 7 cover reviewer questions and the contribution checklist. Sections 3 to 5 document earlier experiments.

## 1. Understand the workload

A detector or tracker typically supplies a crop for each person. This study starts with a **preprocessed** float32 tensor shaped `[1,3,256,192]` in batch, channel, height, width order. The two outputs are horizontal and vertical SimCC scores shaped `[1,133,384]` and `[1,133,512]`. Each of the 133 landmarks has two score distributions. Comparing the peak index along the last dimension checks whether the predicted bins changed.

We measured inference on synthetic crops. We excluded loading, compilation, video decoding, detection, cropping, keypoint decoding, tracking and rendering. **Crops/s is not video FPS.** A frame with four people can require four pose inferences.

| Term | Meaning in this experiment |
|---|---|
| Latency | Milliseconds for one synchronous call. Lower is better. The median describes a typical call. p95 is the time at or below which 95% of calls finished. |
| Throughput | Completed crops divided by total elapsed seconds, including the final queue drain. Higher is better. |
| Thread | A software worker. Two logical processors on one physical core share computing resources. |
| Stream | An execution path that can process an inference request. Six streams can work on different crops. |
| Request | One submitted inference. A loop that waits for every result before submitting another can leave streams idle. |
| Batch | The number of crops in one request. Six requests with one crop each differ from one request with six crops. |

## 2. Reproduce the study on this laptop

The study folder is separate from the OpenVINO checkout. Windows 11, Intel Core i5-11400H, 6 physical cores, 12 logical processors, Python 3.11.9, NumPy 2.4.6, OpenVINO wheel `2026.5.1-23908-ab249a03430-releases/2026/5.1`. The inspected source revision was `e81014dc52`. The benchmark did **not** run a build of that checkout.

The [pinned ONNX exports](https://huggingface.co/michele-xilo/rtmpose-onnx/tree/45e294d0608924decde18281199629dc61f4bf53) were checked against [manifest.json](manifest.json). [native.py](native.py) converts them to OpenVINO IR using `compress_to_fp16=False`. Keep each XML beside its BIN. These are public exports, so the conclusions apply to these files and conditions.

### Quick check

Run in PowerShell. The helper compares 17 ordered outputs per model with synchronous inference and tests empty and invalid input. It does not overwrite benchmark data.

```powershell
Set-Location "$HOME\rtmw-ov-study"
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -c "import openvino as ov; print(ov.__version__, ov.Core().get_property('CPU','FULL_DEVICE_NAME'))"
& $py .\pose_cpu.py
& $py .\head_summary.py
```

Expect two lines ending in `passed 17 ordered crops` and a table from the saved block measurements. If the environment is missing, create it in this folder with `uv venv --python 3.11` and `uv pip install openvino==2026.5.1 numpy==2.4.6` before resolving `$py`.

### Run fresh measurements without losing the originals

Keep the laptop plugged in and the power mode fixed. Close other CPU-heavy workloads. Let the laptop cool between comparison sessions. Record the power mode, background load and temperature when available. Use the same shell as above. The timestamped directory holds new CSVs. Copying both IR pairs needs about 360 MB of free space.

```powershell
$study = (Get-Location).Path
$run = Join-Path $study (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory -Path $run | Out-Null
Copy-Item -Path .\rtmw_*.xml, .\rtmw_*.bin -Destination $run
Push-Location $run
try {
    foreach ($step in 'operators','sweep','confirm','batch','experiment_report','head_blocks','head_full','head_summary') {
        if ($step -eq 'confirm') { & $py "$study\sweep.py" --confirm }
        else { & $py "$study\$step.py" }
        if ($LASTEXITCODE -ne 0) { throw "Failed at $step" }
    }
} finally { Pop-Location }
Get-ChildItem -Path $run
```

The scripts above read the models and write results in the working directory. To rerun just the convolution investigation, keep `head_blocks`, `head_full` and `head_summary` in the list. [native.py](native.py) is a separate setup experiment that rewrites the IR files.

## 3. Trace the CPU scheduling decision

1. [Plugin::calculate_streams](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/src/plugin.cpp#L293) derives the scheduling configuration during compilation.
2. [generate_stream_info](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/src/cpu_streams_calculation.cpp#L1417) applies core selection and Hyper-Threading policy before distributing threads.
3. [apply_hyper_threading](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/src/cpu_map_scheduling.cpp#L52) excludes sibling logical processors in default latency mode. An explicit override can allow them.
4. [The explicit latency thread calculation](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/src/cpu_streams_calculation.cpp#L598) limits the request to the eligible processors. Asking for 12 alone still yielded 6. [The stream adjustment loop](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/src/cpu_streams_calculation.cpp#L543) also explains why requesting 12 threads and 3 streams gave 9 effective threads in our screen.

Inspect what the runtime actually selected. Run this Python from the study folder.

```python
from pose_cpu import compile_pose

path = "rtmw_l_simcc_cocktail14_256x192.xml"
for concurrent in (False, True):
    model = compile_pose(path, concurrent=concurrent)
    for key in ("PERFORMANCE_HINT", "INFERENCE_NUM_THREADS", "NUM_STREAMS",
                "ENABLE_HYPER_THREADING", "OPTIMAL_NUMBER_OF_INFER_REQUESTS"):
        print(key, model.get_property(key))
```

[pose_cpu.py](pose_cpu.py) contains the local six-stream example. Compile once. Pass a finite collection of float32 CHW crops to `infer_crops`. The callback uses the submission index to restore order and copies outputs before OpenVINO reuses request buffers. The timing harness uses shared read-only inputs and excludes application-level output copying. Benchmark your complete pipeline separately.

## 4. Read the evidence

| Experiment | Evidence | Result |
|---|---|---|
| [Default behavior](native.csv) | Three input tensors per setting | Both models used six latency threads with about 49% process CPU. Explicitly asking for 12 threads alone still selected six. |
| [Initial screen](sweep.csv) | 20 model/configuration combinations | Default throughput beat six threads and six streams on L (27.10 vs 26.78 crops/s) and M (43.23 vs 33.38). |
| [Alternating confirmation](confirm.csv) | Four pairs per model and metric on fresh inputs | Twelve threads increased typical single-request latency by 15.8% on L and 12.8% on M. Six threads with six streams improved throughput by 11.5% on L and 11.9% on M across the paired comparisons. |
| [Batch experiment](batch.csv) | Batch sizes 1, 2 and 4 in rotating order | Batch two improved M by 5.4% and reduced L by 3.2%. Batch four lost on both. Two fixed reshapes were adapted in memory for these exports. |
| [Operator profile](operators.csv) | 60 synchronous calls per configuration | At six threads, convolutions accounted for 94.0% of summed operator time on L and 91.9% on M. The two final convolutions alone accounted for 26.0% and 28.8% respectively. |

**How to verify 11.5%.** In [confirm.csv](confirm.csv), select `rtmw_l` and `rate`. For each trial compute `100 × (candidate / default − 1)`. The first pair gives `100 × (19.46 / 17.91 − 1) = 8.65%`. The four changes are approximately 8.65%, 16.63%, 10.45% and 12.55%. The median averages the two middle values after sorting. Dividing the two overall medians answers a different question. For latency, a negative change is favorable.

The screen used one short trial per configuration. Confirmation alternated the order of the default and strongest nondefault candidate, with ten warmups and four timed seconds per trial. Sustained load, scheduling noise and clock changes are possible explanations for the disagreement. We did not establish its cause. Four pairs on one machine do not establish a general improvement.

## 5. Test the 7×7 convolution hypothesis

**Why try padding?** The last two pose-head convolutions produce 133 channels. An AVX-512 vector holds 16 float32 values. The next multiple of 16 is 144. We tested whether avoiding a partially filled group could outweigh the work of adding 11 zero filters and biases, then slicing back to 133. A kernel may already handle the last group efficiently. This is a hypothesis about possible overhead, not proof of the kernel's internal layout.

[head_blocks.py](head_blocks.py) captures the tensors entering each convolution and the outputs after bias and ReLU from three seeded synthetic model inputs. It builds independent blocks using the original weights, stride one and spatial padding three. Each trial has ten warmups and 1.5 timed seconds. Configuration order rotates. Profiling uses a separate compilation. All profiled block variants reported `brgconv_avx512_f32`. The isolated block includes input and output handling and may use different memory layouts from the full model.

| Model | Block | Input channels × height × width | 12 threads vs 6 | Padded vs original, 6 threads |
|---|---|---|---:|---:|
| L | final_layer | 1024 × 8 × 6 | +3.8% | −4.9% |
| L | final_layer2 | 768 × 16 × 12 | −12.2% | −3.3% |
| M | final_layer | 768 × 8 × 6 | 0.0% | 0.0% |
| M | final_layer2 | 576 × 16 × 12 | −3.8% | −5.6% |

These are **median paired latency changes** from [36 block trials](head_blocks.csv). Negative is faster. All checked block results matched the captured outputs exactly. A faster block can have little impact on total latency. For example, reducing the time of layers accounting for 26% of execution by 5% saves only about 1.3% overall if everything else stays equal.

[head_full.py](head_full.py) then changed both blocks together in memory, preserving the original XML and BIN files. It checked both SimCC outputs on 12 new inputs per model and rotated the order between baseline and candidate over four pairs, three timed seconds per measurement. The measured maximum absolute difference was zero, with zero changed peak indices. See [full-model measurements](head_full.csv) and [the calculation](head_summary.py).

| Model | Original median | Padded median | Paired latency change | Padded wins |
|---|---:|---:|---:|---:|
| RTMW-L | 56.940 ms | 56.340 ms | −1.16% | 2/4 |
| RTMW-M | 34.330 ms | 35.115 ms | +2.48% | 1/4 |

**Decision** — Drop explicit padding. It lost five of eight full-model comparisons and added graph complexity. The isolated results also do not justify changing the thread count of the whole graph.

## 6. Questions to practice before talking to maintainers

**Why did a six-core CPU show about 50% usage?**
The process CPU estimate divides process CPU seconds by elapsed seconds and by 12 logical processors. Six busy workers can therefore report about half utilization. We measured configured thread counts and aggregate CPU time. Confirming exactly which cores ran would require a scheduling trace.

**Why could disabling Hyper-Threading help?**
Sibling threads share physical resources. Additional workers may compete for resources or add synchronization costs. Our observations support trying the setting. We did not measure cache misses, memory bandwidth or synchronization stalls, so the cause is unresolved.

**What changed in the throughput experiment?**
Automatic throughput selected 12 threads, six streams and six requests. The alternative requested six threads, six streams and disabled Hyper-Threading. The queue still held six requests. This compares two configurations. It cannot separate the effect of each property.

**How was correctness checked?**
The scheduling and batch scripts compare both score arrays with NumPy `assert_allclose` using absolute and relative tolerances of `1e-5`. The maximum observed difference was `4.17e-7` with unchanged peaks. The block test allowed `1e-4` and the full-model padding test allowed `1e-5`. Both observed zero difference. For an accuracy claim, run the actual preprocessing and decoder on labeled whole-body images and compare the same pose metric, such as whole-body AP, for baseline and candidate.

**Why do some tables show different FPS for the same model?**
Tests ran in different sessions and used different request patterns. Compare candidates with the baseline from the same experiment. Report both the conflicting screen and the repeated results. Never combine the fastest measurements across sessions.

**Is the batch failure an OpenVINO bug?**
The tested exports contain two `[1,133,-1]` reshapes. With batch two, the first flattened dimension became 96 instead of 48, causing a matrix multiplication mismatch. [batch.py](batch.py) replaces the leading one with zero only when `special_zero` is enabled, so the batch dimension is copied. That is an export-specific workaround. A dynamic-batch export from the source model would be preferable for production.

**Is the bottleneck in OpenVINO or oneDNN?**
Profiling identifies expensive operations and a kernel label. It does not assign blame. For a kernel issue, reproduce the same convolution descriptors, data type, layout, post-operations and threading directly in the backend. If only the integrated graph regresses, investigate the plugin's graph transformations, data reorders and scheduling.

**What is the contribution so far?**
A reproducible investigation, a tested application example, and a draft clarification of CPU scheduling (local only). No upstream runtime change has been validated. The code uses existing OpenVINO public APIs. A documentation PR should describe the default, the override and how to measure them without recommending six streams universally.

## 7. Prepare a focused contribution

- [ ] Reproduce the observation yourself. Explain a row from each CSV and the difference between a request, a stream and a batch.
- [ ] Check current upstream master, search for overlapping issues and PRs, and discuss a broad scheduling change with maintainers first. Work from a fork on a focused branch.
- [ ] For a docs PR, inspect the local draft patch, recheck the wording against current source and build the affected documentation. The local patch passed apply and fragment syntax checks. A full docs build remains outstanding.
- [ ] For a performance PR, first reproduce on a current source build, then compare the same build with one change. Use longer randomized comparisons, a fixed power mode, several CPUs, unrelated models and real labeled inputs. Include commands, revisions, hardware, build flags, raw timing and accuracy data. Set a practical improvement threshold before collecting results.
- [ ] For scheduling changes, inspect [UseHTTests](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/tests/unit/streams_info/enable_ht_test.cpp) and [StreamGenerationTests](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/tests/unit/streams_info/streams_e2e_test.cpp). Add coverage for the specific case and run affected unit and functional tests. These C++ tests have not been run in this study.
- [ ] Follow [CONTRIBUTING.md](https://github.com/openvinotoolkit/openvino/blob/master/CONTRIBUTING.md), [PR guidance](https://github.com/openvinotoolkit/openvino/blob/master/CONTRIBUTING_PR.md), [AI policy](https://github.com/openvinotoolkit/openvino/blob/master/AI_USAGE_POLICY.md) and [the PR template](https://github.com/openvinotoolkit/openvino/blob/master/.github/pull_request_template.md). Keep incomplete work in draft. Disclose the AI assistance used for scripts, analysis and preparation. Run the repository code-review skill in a fresh context before marking a PR ready. Only check items actually completed.
- [ ] Use these questions to practice. Write issues and review replies yourself from observations you personally verified. Be explicit about remaining uncertainties.

## 8. Does the automatic throughput rule need to change?

Read the [five-model results](auto_ht.md) and [all 60 timed measurements](auto_ht.csv) alongside this section. This experiment changes just one public property. Both configurations use `PERFORMANCE_HINT=THROUGHPUT`. The candidate also sets `ENABLE_HYPER_THREADING=False`. Neither requests a thread count, stream count or queue depth. OpenVINO chooses them. This is a black-box test of a possible policy on the installed wheel. It does not run modified C++.

### Result and decision

The table compares automatic throughput with the same hint plus `ENABLE_HYPER_THREADING=False`. Positive means more crops or images processed per second. Each change is the median of six paired percentage changes. Each pass contains three pairs.

| Model | First pass | Reversed-order pass | All pairs | Wins with HT off |
|---|---:|---:|---:|---:|
| RTMW-L | +5.69% | +10.23% | +9.90% | 5/6 |
| RTMW-M | +16.74% | −2.80% | +11.20% | 4/6 |
| MobileNetV2 | +2.87% | +4.66% | +3.76% | 4/6 |
| ResNet-18 | +3.34% | −2.61% | −2.32% | 2/6 |
| SqueezeNet | +16.93% | +9.04% | +11.19% | 5/6 |

**Why stop short of a runtime PR?** We set a local target of at least 5% median improvement and five wins in six pairs for both RTMW variants, with no control losing over 3%. RTMW-M only won four pairs and its second pass regressed. A first-pass tuning rule would have selected HT off for M and lost 2.80% on the second pass. ResNet-18 also lost throughput overall. The same policy did not work reliably across models.

**Why this differs from section 4.** The earlier benchmark fixed threads and streams. This round only changed the HT hint. Both RTMW models still received six streams. MobileNetV2 went from four streams to two, so its comparison also changes concurrency. The measured results depend on the workload and run conditions.

**What to try locally.** For RTMW-L throughput on this laptop, the following snippet reproduces the candidate settings. Feed the queue independent preprocessed crops. For a latency-sensitive live request, use the latency path in section 3. The snippet compiles the model and displays its settings without running a benchmark.

```python
import openvino as ov

core = ov.Core()
model = core.compile_model(
    "rtmw_l_simcc_cocktail14_256x192.xml",
    "CPU",
    {"PERFORMANCE_HINT": "THROUGHPUT", "ENABLE_HYPER_THREADING": False},
)
queue = ov.AsyncInferQueue(model)
print(model.get_property("INFERENCE_NUM_THREADS"), model.get_property("NUM_STREAMS"), len(queue))
```

The output on the original machine was `6 6 6` for threads, streams and queue depth. The largest absolute difference between the two configurations was zero on the tested synthetic inputs. Accuracy on labeled images remains unmeasured. The CPU scheduling documentation proposal is separate.

### Follow the decision in the source

1. [The topology filter](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/src/cpu_streams_calculation.cpp#L1417) applies the Hyper-Threading hint before computing preferred threads. On this machine, disabling it makes six logical processors eligible instead of twelve.
2. [The memory-pressure estimator](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/inference/src/dev/performance_heuristics.cpp#L83) treats conventional convolutions with both kernel dimensions at least three as compute operations. That includes the two 7×7 pose heads. Other layers still affect the network estimate. This calculation uses graph shapes and cache assumptions. It does not time the graph on the host.
3. [The x86 throughput rule](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/src/cpu_streams_calculation.cpp#L1299) can turn a preference for one worker per stream into two when no E-cores are present and the counts of main and sibling threads match. Compiled properties reveal the resulting counts. They do not expose every intermediate branch.
4. [The stream calculation](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/src/cpu_streams_calculation.cpp#L779) distributes workers. Removing the one-to-two adjustment alone can leave twelve workers eligible and generate twelve streams. That differs from making six workers eligible. In the original [screen](sweep.csv), forcing twelve one-thread streams gave 24.46 vs 27.10 crops/s on L and 25.09 vs 43.23 on M. A one-line deletion would test a different idea.

### How to interpret this experiment

The five models ran in a seeded order, then again in the same order with the A/B order reversed for each corresponding pair. Each configuration ran first three times and second three times per model. Each timed trial used ten warmup submissions, four seconds of continuous asynchronous submissions, then a queue drain. Each pair used the same synthetic input. Every model was recompiled on each pass. For correctness, each configuration also processed twelve distinct seeded inputs per pass. The second pass reused that validation set. We compared output values with absolute and relative tolerances of 1e-5, and counted changed last-axis peaks. For classifiers this tests the top prediction. For RTMW it tests the two sets of coordinate peaks.

The initial threshold was set before timing and is local to this study. It is not an OpenVINO acceptance criterion. The first-pass selection rule in the report was added during the experiment and evaluated against the second pass. This is an exploratory check for stability. It would cost compilation time and measurement time to use such a rule in production.

### Reproduce without overwriting the first run

The three control models come from a [pinned ONNX Model Zoo revision](https://github.com/onnx/models/tree/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification). Use `python prepare_models.py --controls` to populate `controls`. Their individual JSON records contain source URLs and SHA-256 digests taken from the Git LFS pointers. The benchmark verifies those digests. See [prepare_models.py](prepare_models.py) for the checksum and conversion steps.

```powershell
Set-Location "$HOME\rtmw-ov-study"
$study = (Get-Location).Path
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$run = Join-Path $study (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory -Path $run | Out-Null
Push-Location $run
try {
    $models = @(Get-ChildItem -Path "$study\rtmw_*.xml" -File | Sort-Object Name)
    $models += @(Get-ChildItem -Path "$study\controls\*.onnx" -File | Sort-Object Name)
    $paths = @($models.FullName)
    if ($paths.Count -ne 5) { throw "Expected exactly five models" }
    & $py "$study\auto_ht.py" @paths
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed" }
    & $py "$study\auto_report.py"
    if ($LASTEXITCODE -ne 0) { throw "Report failed" }
} finally { Pop-Location }
Get-Content "$run\auto_ht.md"
```

### If a reviewer asks about the proposed scope

**Could this be made automatic for all CPUs?** The data covers one non-hybrid processor and five FP32 vision models. A general scheduling change needs independent measurements on other CPU topologies, precisions and workloads. Preserve explicit user choices, measure latency separately and test startup and steady-state behavior.

**Which regression tests would cover a policy change?** Start with [model_prefer_threads.cpp](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/tests/unit/streams_info/model_prefer_threads.cpp), [enable_ht_test.cpp](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/tests/unit/streams_info/enable_ht_test.cpp) and [streams_e2e_test.cpp](https://github.com/openvinotoolkit/openvino/blob/e81014dc52/src/plugins/intel_cpu/tests/unit/streams_info/streams_e2e_test.cpp). Check automatic vs explicit HT, user-set thread and stream limits, hybrid and non-hybrid tables, multiple NUMA nodes and the latency path. Keep timing assertions out of deterministic topology unit tests.

## 9. Code contribution — Python benchmark_app ignores long option names

**Suggested title** — [Python][benchmark_app] Honor long options when configuring inference devices

**Local branch** — `fix/benchmark-python-option-aliases`, based on `30827665c3`. The fix and its regression tests are in [commit 3ac6700443](https://github.com/Rohit1412/openvino/commit/3ac6700443). Use a separate checkout of that branch for the CLI tests.

### Reproduction

Open a PowerShell terminal in the OpenVINO repository root. [local_benchmark.py](local_benchmark.py) loads the benchmark package from this checkout, verifies its path and uses the installed OpenVINO wheel for inference. An ordinary `benchmark_app` command may still use the installed Python package.

```powershell
$lab = "$HOME\rtmw-ov-study"
$python = "$lab\.venv\Scripts\python.exe"
$model = "$lab\controls\squeezenet1.1-7.onnx"
foreach ($option in '-nthreads', '--number_threads') {
    & $python "$lab\local_benchmark.py" -m $model -d CPU -hint none $option 2 -niter 4 |
        Select-String 'INFERENCE_NUM_THREADS'
}
& $python "$lab\local_benchmark.py" test
if ($LASTEXITCODE -ne 0) { throw "Unit tests failed" }
& $python "$lab\check_aliases.py"
if ($LASTEXITCODE -ne 0) { throw "CLI checks failed" }
git diff --check
git status --short
```

Before the fix, SqueezeNet reported two threads for `-nthreads 2` and six for `--number_threads 2`. Both commands succeeded. After the fix both reported two. The exact fallback count depends on the machine. On RTMW-L and RTMW-M the patched checkout reported two threads for short, long and equals syntax. See [the local checks](check_aliases.py) and [recorded results](alias_checks.log).

### Explain the change

1. In `tools/benchmark_tool/openvino/tools/benchmark/parameters.py`, argparse assigns both names to the same field, for example `args.number_threads`.
2. In `tools/benchmark_tool/openvino/tools/benchmark/main.py`, a second check scanned raw arguments for `nthreads`. It discarded a valid parsed value when the user typed `--number_threads`. Other options had the same problem. The fix uses the parsed fields for configuration and keeps raw tokens for reporting.
3. `--perf_counts` needs three states. An omitted option allows the configuration file or graph dump to enable profiling. Explicit false must disable it. Explicit true must enable it. The parser now uses `None` for omission. `--load_from_file` already uses `argparse.SUPPRESS`, so checking attribute presence preserves flag-only use.
4. `tools/benchmark_tool/unit_tests/test_device_options.py` inspects the configuration passed to a mocked compiler. This avoids a hardware-specific assertion in CI. Four new cases failed on the original implementation. All ten local unit tests passed after the fix. The separate integration checks exercise the real CPU plugin.

### Questions reviewers may ask

**Does this explain the earlier RTMW measurements?** No. Those scripts called the Python runtime directly. This bug occurs in the Python benchmark CLI. The earlier six-thread latency default can still apply when a user requests twelve.

**Why fix multiple options together?** One redundant check caused all of these failures. Using the parsed values covers the registered aliases and equals syntax while preserving raw strings for statistics.

**What did you measure?** The compiled properties are the acceptance criteria. Four inference iterations are sufficient for the CLI smoke test. They do not establish a speedup.

**What remains before review?** Personally reproduce the failure and fix, inspect the new tests, refresh the upstream search below, and follow section 7. Testing so far used Windows CPU and the Python benchmark tool. GPU, virtual devices and upstream CI have not been validated. No change to C++ scheduling is proposed. Keep the local model files, logs, harness and guide out of this PR.

### Has someone already fixed this?

I checked the public repository on 16 December 2026. **No equivalent patch surfaced.** Both Git and the GitHub API reported [30827665c3](https://github.com/openvinotoolkit/openvino/blob/30827665c3/tools/benchmark_tool/openvino/tools/benchmark/main.py) as the tip of master. That revision still checks raw short names after argparse has recognized the long names.

I searched open and closed issues and PRs using `number_threads`, `nthreads`, `is_flag_set_in_command_line`, `get_command_line_arguments`, `infer_threads_pinning`, `perf_counts_sort` and terms for aliases and long options. I checked the changed filenames of 56 public open PRs across the GitHub API and CLI searches for `benchmark_app` in titles and bodies. None changed the Python benchmark's `main.py` or `parameters.py`. The [local file list](upstream_files.txt) also includes four older PRs.

| Related work | Difference from section 9 |
|---|---|
| [#38197](https://github.com/openvinotoolkit/openvino/pull/38197) and [#38335](https://github.com/openvinotoolkit/openvino/pull/38335) | Handle empty arguments and extra equals signs when collecting raw arguments. Section 9 makes device configuration use the parsed fields. |
| [#40931](https://github.com/openvinotoolkit/openvino/pull/40931) and [#40998](https://github.com/openvinotoolkit/openvino/pull/40998) | Preserve virtual-device values in `parse_value_for_virtual_device`. The alias failure reproduces on plain CPU. |
| [#32401](https://github.com/openvinotoolkit/openvino/pull/32401) and [#12935](https://github.com/openvinotoolkit/openvino/pull/12935) | Address performance hint precedence and stream handling. The current master still tests for the short option spelling. |
| [#14781](https://github.com/openvinotoolkit/openvino/issues/14781) | Reports CPU utilization on a multi-socket system and uses the short option. It does not compare the two spellings. |

Searches can miss work described in different terms, private drafts and later changes. Repeat the check before opening the PR. Compare against the current upstream source and rerun both spellings if master moved.

```powershell
git ls-remote https://github.com/openvinotoolkit/openvino.git refs/heads/master
gh search prs --repo openvinotoolkit/openvino --state open --limit 100 --match title,body benchmark_app
gh search issues --repo openvinotoolkit/openvino --match title,body,comments number_threads
gh search prs --repo openvinotoolkit/openvino --match title,body,comments is_flag_set_in_command_line
```

## 10. Can a different convolution implementation speed up RTMW?

**What we changed.** The two 7x7 convolution layers near the end of the graph are expensive. Both produce 133 channels. OpenVINO already combines each convolution, its bias and ReLU into one operation. Both keep the same `acdb` output layout. The following reorders together took about 0.07 ms on L and 0.10 ms on M in the first default profile. That leaves very little to gain from eliminating those copies.

**Test 1 — AVX2 for the whole model.** [isa.py](isa.py) launched separate processes and set `ONEDNN_MAX_CPU_ISA=AVX2` only for the candidate. Both head kernels changed from `brgconv_avx512_f32` to `brgconv_avx2_f32`. The baseline and candidate each used six threads with HT off, one stream for latency or six for throughput. AVX2 lost all 16 matched pairs. The median paired latency increased by 51.3% on L and 30.1% on M. Throughput fell by 24.2% and 21.4% respectively. Keep AVX-512 on this laptop. See [data](isa.csv) and [compiled layers and counters](isa.log).

**Test 2 — keep AVX-512 and change only the two head kernels.** [jit.py](jit.py) reads the original weights and changes the implementation priority in a temporary copy of the XML. It checks that both layers switch from `brgconv_avx512_f32` to `jit_avx512_f32`. The first kernel uses batch-reduced matrix multiplication. The second is a different AVX-512 convolution implementation. Neither changes the requested precision. The temporary file is removed after model loading.

| Fixed six threads, four pairs | Median paired latency change | Median paired throughput change |
|---|---:|---:|
| RTMW-L | −7.8% (3/4 wins) | +13.4% (4/4 wins) |
| RTMW-M | −12.6% (3/4 wins) | +15.0% (3/4 wins) |

[Raw pairs](jit.csv) and [kernel checks](jit.log). Lower latency and higher throughput are better. The comparison was made within each session because laptop speed varied substantially between sessions.

**Where did it help?** [jit_profile.py](jit_profile.py) interleaved 100 measured synchronous calls per configuration after warm-up. It profiled the complete graph. These numbers are the sum of two average operator counters only. Timing in the main comparison used profiling off.

| Model | Default head 1 + head 2 | Alternative head 1 + head 2 | Reduction across heads |
|---|---:|---:|---:|
| RTMW-L | 4.632 + 9.202 ms | 2.857 + 5.269 ms | 41.3% |
| RTMW-M | 3.320 + 6.053 ms | 1.659 + 3.683 ms | 43.0% |

[Profile data](jit_profile.csv). This is evidence that implementation choice matters for these shapes. It cannot tell us precisely why the kernels differ. Windows listed hardware counters through `wpr -pmcsources`. No hardware trace was collected, so cache pressure, memory bandwidth, and execution-unit utilization remain unverified.

### Confirmation with automatic CPU scheduling

Only the two head priorities changed. Both variants requested FP32 and the same performance hint. OpenVINO chose six threads and one stream for latency and twelve threads and six streams for throughput. I reversed the starting order from the earlier run and alternated the order within each pair.

| Model | Latency in ms, default → trial | Paired change | Throughput in crops/s, default → trial | Paired change |
|---|---:|---:|---:|---:|
| RTMW-L | 60.70 → 56.86 | −7.6% (5/6 wins) | 17.02 → 18.77 | +11.2% (6/6 wins) |
| RTMW-M | 32.50 → 30.98 | −5.1% (6/6 wins) | 27.71 → 34.07 | +23.1% (5/6 wins) |

Each run warmed up with ten requests, then measured for 2.5 seconds plus any queue drain. The table reports the median of six run medians for latency and six run rates for throughput. Percentages are the median of the six within-pair changes, calculated as `100 × (trial / default − 1)`. This is why dividing the displayed medians can give a different percentage. [Raw results](jit_auto.csv), [compiled properties](jit_auto.log) and [report code](kernel_report.py).

**Limits.** Each model's p95 improved in only three latency pairs. The paired p95 changes were −0.3% on L and +0.2% on M. The throughput differences on M ranged from −1.4% to +39.2%. These short runs on one laptop support a local experiment. There is no reliable tail latency improvement or universal speedup established here.

**Output checks.** Both outputs were compared on 12 seeded FP32 inputs per model per mode with absolute and relative tolerance of 1e-5. Another [helper test](trial.log) used 17 fresh crops per model, tested synchronous and ordered asynchronous predictions, and saw a maximum absolute difference of 1.39e-6. No checked SimCC peak moved. Real images and labeled pose accuracy remain untested.


### Try the candidate locally

Use the two study IR files only. The [trial helper](rtmw_jit_trial.py) loads a temporary XML through [jit.py](jit.py) and checks which kernels the CPU actually chose. The priority is an internal implementation detail that can change between OpenVINO versions. Leave the original model as your default until you have measured your own inputs.

```powershell
Set-Location "$HOME\rtmw-ov-study"
& .\.venv\Scripts\python.exe .\rtmw_jit_trial.py
```

Inside a Python script in the study directory, use the following example with a preprocessed float32 CHW crop. Replace the zero tensor with your own crop.

```python
import numpy as np
from rtmw_jit_trial import ROOT, compile_trial

path = ROOT / "rtmw_l_simcc_cocktail14_256x192.xml"
live = compile_trial(path)
crop = np.zeros((3, 256, 192), dtype=np.float32)
scores = live({0: crop[None]})
print(scores[0].shape, scores[1].shape)
```

For independent people, use `multi = compile_trial(path, concurrent=True)` with `infer_crops(multi, crops)` from [pose_cpu.py](pose_cpu.py). Keep compiled models alive across calls. To return to the baseline, use `ov.Core().compile_model(str(path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})` after importing `openvino as ov`.

### Reproduce the measurements

Use the same PC and virtual environment. New outputs go to a timestamped folder. Models stay in the study directory. Run one experiment at a time.

```powershell
$study = "$HOME\rtmw-ov-study"
$py = "$study\.venv\Scripts\python.exe"
$run = Join-Path $study ("kernels-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
Push-Location $run
try {
    & $py "$study\isa.py" > isa.log
    if ($LASTEXITCODE) { throw "ISA comparison failed" }
    & $py "$study\jit.py" > jit.log
    if ($LASTEXITCODE) { throw "Fixed comparison failed" }
    & $py "$study\jit_profile.py"
    if ($LASTEXITCODE) { throw "Profiling failed" }
    & $py "$study\jit.py" --auto > jit_auto.log
    if ($LASTEXITCODE) { throw "Automatic comparison failed" }
    & $py "$study\kernel_report.py" isa.csv jit.csv jit_auto.csv
    if ($LASTEXITCODE) { throw "Report failed" }
} finally { Pop-Location }
```

### What would justify a CPU plugin PR?

**Where does this happen in source?** The [IR reader](https://github.com/openvinotoolkit/openvino/blob/30827665c3/src/core/xml_util/src/xml_deserialize_util.cpp#L1332) reads `PrimitivesPriority`. The [CPU node](https://github.com/openvinotoolkit/openvino/blob/30827665c3/src/plugins/intel_cpu/src/node.cpp#L141) puts a custom implementation ahead of the defaults. [Convolution implementation priorities](https://github.com/openvinotoolkit/openvino/blob/30827665c3/src/plugins/intel_cpu/src/nodes/conv.cpp#L286) list the AVX-512 BRG convolution before the other AVX-512 JIT convolution. Read the actual compiled graph to confirm selection because availability and layout matter too.

**Would you reorder that list globally?** No. The evidence covers four shapes on one Core i5-11400H. Keep the section 9 CLI patch separate. Reproduce on current master first. The release wheel corresponds to OpenVINO `ab249a03430` with oneDNN submodule `12bc410b70`. Master `30827665c3` points to oneDNN `4389bf0b96`. A speedup on the installed release may already be addressed by a newer backend.

**How should a fix generalize?** Build a standalone convolution reproducer for these shapes with the same layout, padding, bias, ReLU and thread counts. Vary channels, kernel size and spatial dimensions around the four cases. Test other CPUs and common vision models. If the difference persists, identify whether oneDNN or the OpenVINO CPU plugin should select the faster kernel. Any rule should depend on measured properties of the operation and hardware. Avoid model-name checks and preserve explicit user priorities. Add deterministic tests for selection and correctness. Keep noisy timing checks in a separate benchmark.

## 11. Does it still happen on upstream master?

Yes, on this i5-11400H. I tested the official [Windows release build from GitHub Actions](https://github.com/openvinotoolkit/openvino/actions/runs/49608885587) for [commit 30827665c3](https://github.com/openvinotoolkit/openvino/commit/30827665c3acd266cf624306eddeeffddda9789d), the upstream tip checked on 16 December 2026. The installed version printed `2027.0.0-75600-30827665c3a`. The CPU backend uses [oneDNN 4389bf0b96](https://github.com/openvinotoolkit/oneDNN/tree/4389bf0b96fc23b75ddaa72592ca0faa9a089331). I used the prebuilt wheel with Python 3.11 and NumPy 2.4.6. Your existing release environment and original models are unchanged.

### Try this first

See the [portable test instructions](master-30827665c3/README.md). Start with one shape. It takes generated input and weights, so the only Python dependencies are NumPy and OpenVINO. The script lives in [master-30827665c3/conv_probe.py](master-30827665c3/conv_probe.py). It writes a new CSV in the current folder. No local OpenVINO build is required.

```powershell
Set-Location "$HOME\rtmw-ov-study\master-30827665c3"
$py = "..\.venv\Scripts\python.exe"
$file = "my-test-$(Get-Date -Format yyyyMMdd-HHmmss).csv"
& $py .\conv_probe.py --suite one --threads 6 --pairs 8 --seconds 0.5 --output $file
if ($LASTEXITCODE) { throw "Probe failed" }
& $py .\report.py $file
```

1. Check that the output shows `brgconv_avx512_f32` and `jit_avx512_f32`, both with `acdb`, fused bias and activation, and equal reorder counts. A skipped comparison means the required pair of kernels was unavailable.
2. The shape means 768 input channels, height 16, width 12, 133 output channels and a 7×7 kernel. The batch size is one, stride one, dilation one and padding three.
3. Read the paired change column. A negative value means lower latency. Count wins across the eight pairs, then check whether the result holds when the trial runs first. A single fast measurement is weak evidence.
4. The most useful independent test is to run the same command on another AVX-512 CPU with six or more physical cores. Copy just `conv_probe.py` and `report.py`, use that machine's Python with NumPy and OpenVINO installed, and record the version, CPU, selected kernels and raw CSV. The Windows wheel here is specific to CPython 3.11 on Windows x64.

**Why a 1×1 convolution appears in the reproducer.** A bare convolution picked a different layout and a GEMM implementation in an initial smoke test. The small identity projection supplies a channels-last producer. Both cases include it. Measurements cover that entire little graph including the projection and any reorders. They do not time the 7×7 kernel in isolation. The probe compares three random outputs per shape at absolute and relative tolerance 1e-4.

### Full RTMW comparison on master

Each row compares the same original model with a temporary XML containing two implementation-priority attributes. I used the existing [benchmark](jit.py), FP32 batch one, identical seeded crops, six pairs with alternating order, ten warm-up requests and 2.5 seconds per measurement plus queue drain. The compiled models used six threads with one stream for synchronous inference, and twelve threads with six streams for asynchronous inference. Both implementations had the same schedule.

| Model | Median latency, default → trial | Paired latency change | Crops/s, default → trial | Paired rate change |
|---|---:|---:|---:|---:|
| RTMW-L | 64.77 → 59.80 ms | −10.0% (5/6) | 15.93 → 17.72 | +13.0% (6/6) |
| RTMW-M | 35.17 → 32.01 ms | −10.0% (5/6) | 29.98 → 31.12 | +6.7% (4/6) |

The percentages are medians of within-pair percentage changes. The before and after values are medians of the six run summaries. RTMW-M lost two throughput pairs. RTMW-L p95 improved only three times in six comparisons. The 12 synthetic checks per model and mode showed no changes to the SimCC peaks and a maximum absolute score difference below 1e-6. Labeled accuracy, video pipeline performance and other CPUs remain untested. See the [raw data](master-30827665c3/jit_auto.csv) and [runtime metadata](master-30827665c3/jit_auto.log).

### Which shapes benefit?

The [six-thread sweep](master-30827665c3/shapes.csv) covered 17 shapes. I timed four alternating pairs per shape with at least eight calls and 0.2 seconds per measurement. I checked the [compiled kernels](master-30827665c3/shapes.log) before interpreting the timings.

| Input channels × height × width | Output channels | Kernel | Median change in graph latency | Trial wins |
|---|---:|---:|---:|---:|
| 1024 × 8 × 6 | 133 | 7×7 | −36.1% | 4/4 |
| 768 × 16 × 12 | 133 | 7×7 | −39.1% | 4/4 |
| 768 × 8 × 6 | 133 | 7×7 | −49.0% | 4/4 |
| 576 × 16 × 12 | 133 | 7×7 | −35.5% | 4/4 |
| 64 × 16 × 12 | 133 | 7×7 | −1.1% | 2/4 |
| 64 × 56 × 56 | 64 | 3×3 | +12.1% | 0/4 |
| 256 × 14 × 14 | 256 | 3×3 | +11.8% | 0/4 |

Holding the 768 × 16 × 12 input and 7×7 kernel fixed, changing the output channels to 64, 128, 144 or 256 still favored JIT in every pair. A special case for exactly 133 channels would miss those wins. The 64-input-channel example also shows why a 7×7 check alone is insufficient. These are observations from one CPU, with no proposed threshold.

A [one-thread check](master-30827665c3/heads_1t.csv) also favored the alternative in all 16 pairs for the four head shapes, reducing median paired latency by 12.3–26.9%. This makes the effect worth investigating separately from CPU thread scheduling. The longer [eight-pair confirmation](master-30827665c3/confirm_one.csv) of the 768 × 16 × 12 case at six threads favored JIT eight times with a median paired reduction of 38.8%. Those figures cover the synthetic graphs. Use the full-model table for application expectations.

### Other vision models

[control_probe.py](master-30827665c3/control_probe.py) found **zero** dense stride-one 7×7 convolutions on all three controls. These networks cannot tell us whether another model with RTMW-like layers would benefit. To test the risk of a broader policy, I deliberately requested the same alternative for dense stride-one 3×3, 5×5 and 7×7 layers. The eligible controls only had 3×3 targets. I verified the actual kernels and layouts after compilation. For ResNet, batch normalization folding changes node names, so the check follows the fused batch normalization layer.

| Control | Layers switched | Paired latency change | Paired throughput change |
|---|---:|---:|---:|
| ResNet-18 | 13 | +3.7% | −4.1% |
| SqueezeNet 1.1 | 8 | +1.5% | −2.3% |
| MobileNetV2 | 0 | No eligible layers | No timing comparison |

These are four short pairs per timed case. Throughput split two wins each on both controls. The results are noisy and fail to support a blanket override. [Control data](master-30827665c3/controls.csv) and [compiled kernels](master-30827665c3/controls.log).

**Contribution recommendation.** Start with a reproducible performance issue covering FP32, batch one, channels-last, 7×7 stride-one convolutions on small feature maps with many input channels. Attach the synthetic reproducer after personally reviewing it and reproducing the result. Include at least one slower counterexample and the full-model data. Ask maintainers where they want the selection policy investigated. A change that hard-codes model names, 133 channels or a global AVX-512 preference would be hard to justify from this evidence.

### Walk through the selection code

1. [Convolution::getDefaultImplPriority](https://github.com/openvinotoolkit/openvino/blob/30827665c3/src/plugins/intel_cpu/src/nodes/conv.cpp#L288) starts its list with `unknown`. [Node::getImplPriority](https://github.com/openvinotoolkit/openvino/blob/30827665c3/src/plugins/intel_cpu/src/node.cpp#L1347) returns the custom list if present.
2. In [selectPrimitiveDescWithMultipleAttributes](https://github.com/openvinotoolkit/openvino/blob/30827665c3/src/plugins/intel_cpu/src/nodes/executors/dnnl/dnnl_convolution_primitive.cpp#L315), `unknown` in the first position sets `first_match`. The [implementation iterator](https://github.com/openvinotoolkit/openvino/blob/30827665c3/src/plugins/intel_cpu/src/dnnl_extension_utils.h#L100) can then stop at the first acceptable descriptor for each attribute set.
3. The pinned [oneDNN FP32 forward list](https://github.com/openvinotoolkit/oneDNN/blob/4389bf0b96fc23b75ddaa72592ca0faa9a089331/src/cpu/cpu_convolution_list.cpp#L133-L146) places AVX-512 BRG convolution ahead of the general AVX-512 JIT convolution. Implementations can decline shapes. The runtime labels confirm which one ran in these tests.
4. Setting `PrimitivesPriority` to `cpu:jit_avx512` changes the front of the list. The selector can then examine additional candidates. Merely swapping two entries after `unknown` can leave the default first match unchanged. This matters when deciding whether a future change belongs in oneDNN's candidate selection or in OpenVINO.

### Reproduce the longer tests

Run these one at a time from the study directory. Let the machine cool between sessions. The separate output directory keeps the original data intact.

```powershell
$lab = "$HOME\rtmw-ov-study"
$source = "$lab\master-30827665c3"
$py = "$lab\.venv\Scripts\python.exe"
$out = Join-Path $lab ("rerun-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
Push-Location $out
try {
    & $py "$lab\jit.py" --auto > jit_auto.log
    if ($LASTEXITCODE) { throw "RTMW test failed" }
    & $py "$source\conv_probe.py" --suite all --output shapes.csv > shapes.log
    if ($LASTEXITCODE) { throw "Shape test failed" }
    & $py "$source\control_probe.py" > controls.log
    if ($LASTEXITCODE) { throw "Control test failed" }
    & $py "$source\conv_probe.py" --suite heads --threads 1 --output heads_1t.csv > heads_1t.log
    if ($LASTEXITCODE) { throw "One-thread test failed" }
    & $py "$source\report.py"
    if ($LASTEXITCODE) { throw "Report failed" }
} finally { Pop-Location }
```

The original wheel was downloaded separately from the linked Actions run. Its SHA-256 is `5010ed2cf52fad8adbe6ae058ae03920260884d7a9d87e5160a58aa95b647c2e`. The original GitHub Actions artifact is called `openvino_wheels` and may expire. This work is independent of section 9. Keep the models, experimental wheels, logs and virtual environments out of the benchmark CLI patch.
