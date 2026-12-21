# Kaggle DDP 多随机种子消融实验报告

## 实验设置

- 平台为 Kaggle 双 T4，使用 `torchrun --nproc_per_node=2`。
- 数据集为 PeMS04 和 PeMS07。
- 配置为 5 个嵌入消融，每个配置 3 个随机种子。
- 指标为测试集 MAE、RMSE 和 MAPE。
- 均值使用有效运行计算，标准差为样本标准差。

## 结果汇总

| 数据集 | 配置 | MAE | RMSE | MAPE |
|---|---|---:|---:|---:|
| PEMS04 | no_sigmoid | 21.72 ± 0.45 | 33.38 ± 0.44 | 18.08% ± 1.33 |
| PEMS04 | no_sin | 23.10 ± 0.43 | 35.31 ± 0.74 | 17.45% ± 2.28 |
| PEMS04 | raw_spatial_add | 22.59 ± 0.97 | 34.17 ± 0.81 | 20.22% ± 5.44 |
| PEMS04 | sigmoid | 22.83 ± 0.42 | 34.57 ± 0.84 | 19.30% ± 3.91 |
| PEMS04 | sin_relu_add | 22.82 ± 0.53 | 34.89 ± 0.93 | 17.83% ± 2.01 |
| PEMS07 | no_sigmoid | 25.81 ± 1.12 | 38.66 ± 1.23 | 12.99% ± 0.40 |
| PEMS07 | no_sin | 25.64 ± 0.66 | 39.01 ± 0.88 | 13.65% ± 0.74 |
| PEMS07 | raw_spatial_add | 26.92 ± 1.68 | 38.98 ± 1.47 | 17.99% ± 1.27 |
| PEMS07 | sigmoid | 27.41 ± 0.31 | 40.02 ± 0.79 | 17.04% ± 3.81 |
| PEMS07 | sin_relu_add | 25.70 ± 0.95 | 38.62 ± 0.30 | 13.93% ± 3.12 |

## 论文可用结论

PeMS04 上 `no_sigmoid` 获得最低 MAE、RMSE 和 MAPE，分别为 21.72、33.38 和 18.08%。相较 `sin_relu_add`，MAE 降低 1.10，RMSE 降低 1.51。该结果说明末端 sigmoid 在当前实现和训练设置下可能限制了时间嵌入的表达范围。

PeMS07 上 `no_sigmoid` 获得最低 RMSE 和 MAPE，分别为 38.66 和 12.99%。最低 MAE 为 `no_sin` 的 25.64，`sin_relu_add` 为 25.70，二者差异很小。空间嵌入直接相加的 `raw_spatial_add` 在两个数据集上均未取得最佳结果。

## 数据完整性说明

PeMS04 的 15 个运行全部成功。PeMS07 有 2 个运行失败，分别为 `sin_relu_add seed=1` 和 `no_sin seed=3`。PeMS07 汇总只使用每个配置的 2 或 3 个有效运行，不能表述为完整三种子结果。失败日志没有随下载的 notebook 一并提供，因此本报告保留失败状态，没有补造指标。

## 可追溯文件

- `artifacts/kaggle_multiseed/raw_results_from_kaggle.csv`
- `artifacts/kaggle_multiseed/summary_mean_std_from_kaggle.csv`
- `docs/kaggle_multiseed_ablation_report.md`
## 补跑复查记录

对 `PEMS07/sin_relu_add/seed=1` 和 `PEMS07/no_sin/seed=3` 进行了补跑尝试。两次 `torchrun` 均返回码 1，未解析到测试指标。随后汇总单元因 Kaggle 内核重启后缺少 `artifacts/kaggle_multiseed/raw_results.csv` 中断。当前仓库中的 PeMS07 结果仍然是有效运行的统计，不能视为完整三种子统计。

因此本次提交不填入推测值，也不把失败种子纳入均值和标准差。待 Kaggle 重新执行两个目标种子并导出日志后，再更新为完整三种子表格。

## 后续复查

已恢复 Kaggle 内核中的 `raw_results.csv` 重建逻辑和预处理逻辑，并确认重新生成了 `PEMS07/samples_12_12_5.npz`。两个目标运行随后再次启动，`sin_relu_add seed=1` 在 Kaggle 会话中以 `SIGTERM` 结束，未产生测试指标，另一个目标种子也未形成可核验的完整输出。日志显示这次终止发生在会话运行窗口内，不能归因于显存溢出。

本报告仍保留有效运行统计，不把此次失败重试当作实验结果。完整三种子表格需要在新的 Kaggle 会话中单独运行两个目标种子，并保存对应的 `train_retry.log`。
