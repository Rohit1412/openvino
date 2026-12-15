# Automatic CPU throughput trial

Positive changes mean more completed requests per second. All inputs have batch one. Absolute rates are medians within each configuration. Changes are medians of per-pair percentages.

| Model | Auto threads / streams | HT off threads / streams | Auto req/s | HT off req/s | Change | Wins | Auto CPU | HT off CPU |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mobilenetv2-7 | 12 / 4 | 6 / 2 | 300.68 | 299.15 | +3.76% | 4/6 | 75.8% | 46.8% |
| resnet18-v1-7 | 12 / 6 | 6 / 6 | 109.91 | 108.58 | -2.32% | 2/6 | 81.4% | 46.5% |
| rtmw_l | 12 / 6 | 6 / 6 | 17.24 | 19.66 | +9.90% | 5/6 | 75.8% | 46.2% |
| rtmw_m | 12 / 6 | 6 / 6 | 32.49 | 39.62 | +11.20% | 4/6 | 68.9% | 46.5% |
| squeezenet1.1-7 | 12 / 6 | 6 / 6 | 333.54 | 359.86 | +11.19% | 5/6 | 65.3% | 44.2% |

## Robustness across passes

The last three pairs reverse the corresponding order from the first three. The secondary rule disables HT only if stream count stays fixed and the first pass gains at least 5% at the median. The last column evaluates this choice on the second pass. Keeping the baseline has zero change by definition. This is an exploratory replay, with no calibration overhead included.

| Model | First pass | Second pass | Selected | Held-out change |
| --- | ---: | ---: | --- | ---: |
| mobilenetv2-7 | +2.87% | +4.66% | Auto | +0.00% |
| resnet18-v1-7 | +3.34% | -2.61% | Auto | +0.00% |
| rtmw_l | +5.69% | +10.23% | HT off | +10.23% |
| rtmw_m | +16.74% | -2.80% | HT off | -2.80% |
| squeezenet1.1-7 | +16.93% | +9.04% | HT off | +9.04% |

## Decision checks

The exploratory performance threshold requires at least 5% median improvement and five wins out of six for each RTMW model, with no control losing more than 3% at the median.

Models missing the threshold — rtmw_m.

Maximum absolute difference across checked outputs — 0. Maximum changed peak indices per model and pass — 0. All comparisons within tolerance — True.

## Paired changes in chronological order

- mobilenetv2-7 — -1.27%, +12.29%, +2.87%, +14.31%, +4.66%, -4.71%
- resnet18-v1-7 — -11.73%, +15.23%, +3.34%, -2.61%, -4.97%, -2.03%
- rtmw_l — +25.71%, -6.71%, +5.69%, +9.58%, +16.71%, +10.23%
- rtmw_m — +5.66%, +16.74%, +43.59%, +40.74%, -8.46%, -2.80%
- squeezenet1.1-7 — +3.30%, +23.00%, +16.93%, +13.34%, -9.24%, +9.04%
