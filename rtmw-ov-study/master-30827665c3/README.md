# OpenVINO CPU convolution experiment

Compare default selection with a request for `cpu:jit_avx512` on synthetic FP32 convolutions. The experiment uses a temporary XML with the same weights in both cases. Only the target convolution receives the implementation priority.

Use an x86-64 CPU exposing AVX-512 with at least six physical cores for the six-thread run. Use Python 3.11 with NumPy and OpenVINO installed. The reference build was OpenVINO 2027.0.0-75600-30827665c3a, NumPy 2.4.6, Windows, Core i5-11400H. Other versions may select different kernels. Avoid running Python with `-O` because the experiment uses assertions. No model downloads or administrator privileges are needed.

## Run

Open a terminal in the unzipped directory. Each output name must be new.

```sh
python conv_probe.py --suite one --threads 6 --pairs 8 --seconds 0.5 --output six.csv
python report.py six.csv
python conv_probe.py --suite heads --threads 1 --pairs 4 --seconds 0.2 --output single.csv
python report.py single.csv
python conv_probe.py --suite all --threads 6 --pairs 4 --seconds 0.2 --output sweep.csv
python report.py sweep.csv
```

## Interpret

- `one` uses a 768-channel 16×12 input, 133 output channels, a 7×7 kernel, stride one and padding three. `heads` covers the four shapes from RTMW-L and RTMW-M. `all` includes nearby shapes.
- Check for two distinct kernels, `brgconv_avx512_f32` and `jit_avx512_f32`. Both should use `acdb` with bias and ReLU. Check the reorder counts. Unsupported comparisons are skipped. Record the printed metadata along with the CSV.
- Timing includes a 1×1 identity projection, the target convolution, output handling and any reorders. The projection supplies a channels-last producer. The probe checks three synthetic inputs per shape using absolute and relative tolerance 1e-4. Warm-up calls are excluded.
- Each pair runs both variants, alternating which goes first. Columns `default_ms` and `trial_ms` hold median synchronous latencies in milliseconds. The report summarizes 100 × (trial / default − 1) within each pair. Negative values mean faster trial latency. A consistent result across different run orders and CPUs is more informative than one fast sample.
- The implementation priority is an internal experimental knob. Keep the results separate from any claim about model accuracy, end-to-end application speed or all CPUs.
