# PeMS temporal/spatial embedding ablation

## Protocol

- Data source: Zenodo record 7816008, files `PEMS04.npz/.csv` and `PEMS07.npz/.csv`.
- Raw flow uses the first channel. Timestamps are reconstructed at five-minute intervals using the benchmark start dates, then data are split chronologically at 6:2:2 before sliding-window construction.
- Each quick ablation uses the same 256 training windows, 128 validation windows, and 128 test windows, seed and model settings. The model uses `L=1`, `K=4`, `d=4`, batch size 32, and two epochs. These are screening results, not final benchmark numbers.
- `sin_relu_add` is the upstream implementation. `sigmoid` keeps the final sigmoid and removes sine. `no_sin` removes sine while retaining the sigmoid path in the current code path. `no_sigmoid` removes the final sigmoid. `raw_spatial_add` replaces `His + ReLU(SE)` with `His + SE`.

## Test metrics

| Dataset | Variant | MAE | RMSE | MAPE |
|---|---|---:|---:|---:|
| PeMS04 | sin + ReLU spatial add | 150.71 | 176.79 | 53.63% |
| PeMS04 | sigmoid | 113.56 | 153.82 | 42.91% |
| PeMS04 | no sin | 128.92 | 171.80 | 47.21% |
| PeMS04 | no sigmoid | 134.32 | 176.00 | 52.86% |
| PeMS04 | raw spatial add | 140.08 | 180.31 | 55.09% |
| PeMS07 | sin + ReLU spatial add | 105.39 | 133.50 | 51.33% |
| PeMS07 | sigmoid | 97.70 | 124.15 | 52.78% |
| PeMS07 | no sin | 99.52 | 127.06 | 33.92% |
| PeMS07 | no sigmoid | 121.82 | 152.99 | 45.96% |
| PeMS07 | raw spatial add | 117.35 | 151.40 | 67.58% |

## Interpretation

Under this short, fixed-budget screening, adding sine after sigmoid is not supported as a generally beneficial choice. Sigmoid-only is best on both datasets for MAE and RMSE. The raw spatial addition is worse than ReLU-gated addition on both datasets, especially MAPE on PeMS07. The PeMS07 MAPE ordering differs from MAE/RMSE, so conclusions should use all three metrics.

The result does not establish the best setting for fully trained models. The quick runs use a small subset and two epochs. A final paper claim requires full-data multi-seed training with the same early stopping and reporting protocol.
