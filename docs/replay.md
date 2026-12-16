# 离线回放接口 v1

界面只读取 `artifacts/demo/<run_id>/replay.json`。同目录 `manifest.json` 可供列表视图读取运行摘要。`stdn_demo.replay.load_replay(replay_path(run_id))` 负责校验并返回字典，`replay_path()` 默认选最近写完的回放。构建器把数据放入 `#payload`，`mountReplay(bundle)` 接收解析后的对象。

## 顶层字段

| 字段 | 约定 |
| --- | --- |
| `manifest` | `schema_version = 1`，包含 `run_id`、`dataset`、`preview`、`device`、`upstream_commit`、`best_epoch`、各划分窗口数与 `metrics` |
| `node_ids` | 与数组列顺序一致的连续编号，从 0 开始 |
| `positions` | `[node_count, 2]`，仅供绘图的平面布局，无经纬度含义 |
| `edges` | `[边数, 2]`，来自 CSV 的静态连接，绘制时合并双向边并移除自环 |
| `windows` | 按测试集索引排序的抽样窗口，数量与 `manifest.test_windows` 分开显示 |

## 窗口字段

设 `H = manifest.history`、`Q = manifest.horizon`、`N = manifest.node_count`、`Δ = manifest.minutes`。窗口内所有流量矩阵按时间在前、节点在后排列。

| 字段 | 形状与含义 |
| --- | --- |
| `index` | 原始测试窗口的零基索引，和下拉框位置分开处理 |
| `times` | `H + Q` 个数据时钟字符串或 `null`。时区未确认，缺失时使用相对分钟 |
| `history` | `[H, N]`，最后一行是起报时刻的观测 |
| `stdn` | `[Q, N]`，反标准化后的 STDN 预测 |
| `actual` | `[Q, N]`，事后真值，仅供回放和评估 |
| `persistence` | `[Q, N]`，每行等于 `history[H-1]` |

例如 `sample.stdn[5][222]` 表示第 222 号节点在第 6 步的预测，五分钟间隔下对应起报后 30 分钟。时间标签取 `sample.times[H+5]`。误差下降为 `abs(persistence - actual) - abs(stdn - actual)`，正值表示该位置的 STDN 绝对误差较小。

## 评估与扩展

`manifest.metrics.STDN` 与 `manifest.metrics.Persistence` 均包含 `mae`、`rmse`、`mape_pct`、`mean_horizon_rmse` 和 `by_horizon`。全局 RMSE 在全部测试误差上汇总后开根。MAPE 仅统计非零真值，缺少有效标签时为 `null`。逐步指标按预测步从近到远排列。回放流量按三位小数导出，论文表格应取对应实验的 `metrics.json`。

新视图可复用同一对象。只改界面时无需训练。若增加动态关系、分解表示或实时推理，需明确数据来源、张量轴和模式，并保留 v1 回放的读取路径。破坏现有字段语义的变更应升级版本并同步调整导出和校验逻辑。
