# STDN Demo · JiNan 交通流预测回放

本项目调用 Cao 等人的官方 STDN，使用济南交通流数据生成离线回放。训练、模型推理、浏览器界面和论文可以分别开发。仓库保留上游 Git 子模块，模型实现和论文出处见 `third_party/STDN/` 与 `paper/references.bib`。

## 从界面开始

已有 `artifacts/demo/<run_id>/replay.json` 时，在仓库根目录执行以下命令。页面构建仅用 Python 标准库，无需 GPU 或模型权重。

```powershell
python -B demo/app.py --open
```

默认选择最近写完的回放，加 `--run <run_id>` 可固定版本。修改 `demo/index.template.html`、`demo/static/style.css` 或 `demo/static/replay.js` 后重新执行 `python -B demo/app.py` 并刷新页面。构建结果位于对应回放目录的 `index.html`，可以直接离线打开。开发新界面时直接读取 [回放数据接口](docs/replay.md)。

## 生成新回放

在 Windows 上使用已经配好 CUDA PyTorch 的 `llm313`，环境和数据校验值见 [项目协作指南](AGENTS.md)。先将授权的 `JiNan.npz` 和 `JiNan.csv` 放到 `artifacts/data/JiNan/`，然后从根目录执行。

```powershell
git submodule update --init --recursive
conda activate llm313
.\scripts\setup-env.ps1
python -B third_party/STDN/prepareData.py --config configs/JiNan_prepare.conf
python -B scripts/smoke_stdn.py
python -B scripts/export_demo.py --preview
python -B demo/app.py --open
```

已有 `samples_12_12_5.npz` 且数据与配置一致时可以跳过预处理。`smoke_stdn.py` 使用各划分前两个窗口验证官方单卡训练入口。`export_demo.py` 复用官方 `make_model`、`get_adj_from_csv` 和 `cal_lape`，训练与评估由父仓库独立组织。

| 导出参数 | 行为 |
| --- | --- |
| `--preview` | 上限为 512 个训练窗口、128 个验证窗口和 3 轮。省略时按配置使用完整划分训练 |
| `--windows 15` | 均匀选取测试回放窗口，允许 1 到 96。所有模式均在整个测试集计算指标 |
| `--device cuda:0` | 默认使用第一张 GPU。可选 `--device cpu` |
| `--config configs/JiNan_train.conf` | 当前支持 JiNan 单通道、等长输入与输出。配置内相对数据路径按仓库根目录解析 |

`artifacts/runs/<run_id>/` 保存 `config.conf`、`run.json`、`train.log`、`best.pt`、`metrics.json`。`run.json` 记录运行开始时的配置摘要、代码与数据哈希、环境及命令。首次 Git 提交前 `project_commit` 为 `null`。`metrics.json` 补充验证集选择、权重校验值及测试结果。回放只在 `replay.json` 完整写出后才供界面选用。预览指标不可用作论文复现成绩。

## 开发边界

| 位置 | 职责 |
| --- | --- |
| `third_party/STDN/` | 官方基线。使用父仓库记录的子模块版本，脚本式导入由适配层兼容 |
| `configs/` | 预处理与训练的独立 INI 配置 |
| `scripts/` | 环境、冒烟、导出、注意力分析的命令入口 |
| `stdn_demo/data.py` | 配置校验、按划分加载窗口、训练统计量与时间核验 |
| `stdn_demo/upstream.py` | 上游导入、图编码、设备隔离和 `Forecaster` 推理 |
| `stdn_demo/training.py`、`stdn_demo/evaluation.py` | 验证集早停与权重保存、测试集评估和持平基线 |
| `stdn_demo/experiment.py` | 协调运行、记录来源、重载最佳权重并调用评估 |
| `stdn_demo/export.py`、`stdn_demo/replay.py` | 回放序列化与静态拓扑布局、标准库读取与校验 |
| `demo/` | HTML 打包和浏览器交互。页面不导入模型代码 |
| `paper/` | 独立的 XeLaTeX 稿件、分章正文、图表与文献 |

## 复用模型

在仓库根目录运行以下 Python 代码可对最近一次完成评估的实验做单窗口推理。输入为原量纲历史流量 `[B, 12, 406, 1]` 和可预知的日历特征 `[B, 24, 2]`。输出为相同流量单位的 `[B, 12, 406, 1]`。预测不接收未来流量。

```python
from stdn_demo import ROOT, RUNS, run_file
from stdn_demo.data import load_split, read_config
from stdn_demo.upstream import Forecaster

run = run_file(RUNS, "metrics.json").parent
config = read_config(run / "config.conf")
test = load_split(ROOT / config["Data"]["graph_signal_matrix_filename"], config, "test")
history, _, calendar = test[:1]
model = Forecaster.from_run(run, device="cpu")
prediction = model.predict(history, calendar)
```

新权重内含训练集均值、标准差和拉普拉斯位置编码。旧权重缺少编码时按运行配置读取原始 CSV。分析解码器时可运行 `python -B scripts/lesson_attention.py --window 143 --node 0`，支持 `--run`，依赖 Matplotlib。结果写入该实验的 `lesson/`，再次分析会替换该目录内的同名产物。

参考向量的功能分化见 [第四课](docs/lesson-reference-clusters.md)：用三个槽位的消融响应聚类 406 个节点，并对照逐头注意力。入口为 `python -B scripts/lesson_reference_clusters.py --run <run_id>`，产物写入该运行的 `lesson/clusters/`。

核对回放时应使用同一份权重、运行配置、设备、批大小与批次顺序。当前保留 PyTorch 默认计算精度，CPU、CUDA 以及不同批大小的输出可能略有差别。固定随机种子也不保证多次 GPU 训练逐位一致。正式实验应记录精度设置，并分别报告各次运行。

## 编译论文

```powershell
Push-Location paper
try { latexmk } finally { Pop-Location }
```

`paper/main.tex` 组织章节，`paper/preamble.tex` 管理排版。`sections/`、`figures/`、`tables/` 分别维护正文、图和表，参考文献使用 `references.bib`。产物在 `paper/build/main.pdf`，不依赖训练环境。当前采用中文工作稿，会议模板、署名、新贡献与正式结果待研究团队确认。

所有数据、权重、日志与回放默认保留在本地。HTML 内嵌观测值、预测值和路网信息，对外展示前需检查授权和敏感信息。
