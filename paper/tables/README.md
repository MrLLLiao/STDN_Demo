# 论文表格

每张表使用单独的 `.tex` 文件，由 `sections/evaluation.tex` 通过 `\input{tables/文件名}` 引用。正式实验从 `artifacts/runs/<run_id>/metrics.json` 取值，记录数据版本、运行编号、随机种子、指标聚合方式与有效样本范围。保留预览和正式实验的区别。

`metrics.*.rmse` 为全局 RMSE，`metrics.*.mean_horizon_rmse` 为逐步 RMSE 的均值。`mape_pct` 已乘 100，缺少非零真值时为 `null`。
