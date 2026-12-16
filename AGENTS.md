# STDN_Demo 科研协作指南

本指南适用于本仓库。协作沟通、工作记录和代码说明默认使用中文。命令、代码标识符和引文题名沿用原文，投稿正文语言遵循目标会议要求。

## 项目目标与依据

以曹凌霄等人的时空感知趋势与季节性分解网络（STDN，AAAI 2025）为交通流预测基线，建立可复现的实验流程，并据此开发可交互的科研演示和演示论文。以导师提供的 [STDN 论文](third_party/STDN/STDN.pdf) 为研究依据，读取代码和实际日志确认实现行为。投稿会场、论文模板及新贡献由研究团队确认。

- 原始 STDN 通过动态交通关系图和时空嵌入学习交通流表示，分离趋势与季节性，最后经编码器和解码器预测。论文与演示须注明原方法、复现实验及本项目贡献的各自出处。
- 论文比较 JiNan、PeMS04 和 PeMS07。在原论文协议下，以五分钟为间隔，用过去 12 步预测未来 12 步，按时间顺序以 6:2:2 划分，报告 MAE、RMSE 和 MAPE。
- 本仓库的入口和结果以实测为准。正式复现前对照论文、配置与实现，记录注意力头数、早停、批大小、归一化和指标聚合口径的差异。

## 仓库导航

| 路径 | 职责 |
| --- | --- |
| `third_party/STDN/` | 上游 Git 子模块。`STDN.pdf` 为原论文，`prepareData.py` 构造滑窗和时间特征，`train.py` 训练和评估，`model.py` 包含动态关系图和趋势、季节性支路，`utils.py` 与 `metrics.py` 负责图预处理和评估。 |
| `configs/JiNan_prepare.conf` | 从仓库根目录生成 JiNan 时间划分样本的配置。 |
| `scripts/setup-env.ps1`、`scripts/smoke_stdn.py` | Windows 项目环境配置和单卡冒烟测试。 |
| `paper/main.tex`、`paper/references.bib`、`paper/latexmkrc` | 论文编译样例、已核验的书目和编译配置。PDF、中间文件及缓存写入 `paper/build/`。 |
| `artifacts/data/`、`artifacts/smoke/` | 本地数据、预处理产物和冒烟日志，已由 Git 忽略。 |

## 环境配置与验证

- Windows 直接使用已可运行 CUDA 的 Conda 环境 `llm313`（Python 3.13）。项目环境添加 PyTorch Geometric 2.8.1 和 `fastdtw` 0.3.4。`train.py` 通过 `graph_utils.py` 在导入时需要 `fastdtw`。
- 现有本机环境验证使用 Python 3.13.18 和 PyTorch 2.14.0+cu132。它与上游 README 的历史环境不同。其他机器需根据硬件和驱动配置可用的 PyTorch 构建，正式实验留存解析后的依赖版本。更新环境依赖后重新验证。
- 仓库根目录执行以下命令。激活 `llm313` 后直接用 `python`；也可用 `-Python` 指定该环境的解释器。

```powershell
conda activate llm313
.\scripts\setup-env.ps1
python -B third_party/STDN/train.py --help
```

- 上游 `prepareData.py` 默认读取 JiNan 的样本构造配置，`train.py` 的默认参数实际指向 PeMS04。JiNan 预处理生成 `samples_12_12_5.npz`，上游 JiNan 训练配置填写的是 `new_samples_12_12_5.npz`。运行前显式提供配置。RTX 单卡使用 `gpu=1`、`ctx=0`，并检查日志中的实际设备。上游部分张量按模块级 CUDA 设备创建，切换 CPU 或多卡前须验证设备一致性。
- 上游训练脚本在当前工作目录下写入 `experiments/SSTBAN/`，当前实现将验证集最优权重保存在内存。正式导出演示权重时显式记录保存路径、模型配置、预处理统计与文件哈希，并验证重载推理。

## JiNan 数据与冒烟测试

- 从作者在上游 README 提供的 [JiNan 数据目录](https://drive.google.com/drive/folders/1oo-eO41kbQS8aDyFWER66DdPT2k3k8_m?usp=sharing) 获取 `JiNan.npz` 与 `JiNan.csv`，文件放在 `artifacts/data/JiNan/`。PeMS 数据的上游入口见 [SSTBAN](https://github.com/guoshnBJTU/SSTBAN)。核对来源、使用条款和文件校验值后再纳入正式实验。
- 本地已核验的原始 JiNan 数组为 `(8928, 406, 2)`，包含流量和时间戳列。按预处理脚本解析，时间戳范围为 2016-08-01 00:00 到 2016-08-31 23:55。路网 CSV 有 324 条边。预处理后训练、验证、测试分别有 5333、1762、1764 个窗口。模型输入与目标的形状为 `[B, 12, 406, 1]`，时间特征为 `[B, 24, 2]`，保存前核对所有节点索引与列含义。

| 原始文件 | SHA-256 |
| --- | --- |
| `JiNan.npz` | `79656cff73ad8edb99c94e553030e6b32ff9a2411b6f61b1e40aae76f25d65e6` |
| `JiNan.csv` | `08de46dc0c7230f5c5d47d034d98134f5adbfa2da7c238d510d87301c8d61fbb` |

```powershell
python -B third_party/STDN/prepareData.py --config configs/JiNan_prepare.conf
python -B scripts/smoke_stdn.py
```

冒烟脚本使用每个划分的前两个窗口运行一轮训练、验证和测试，输出日志到 `artifacts/smoke/` 的独立目录。正式训练使用完整划分和已记录的实验配置。

## 科研与数据规范

- 保持时间顺序，先切分再构造滑窗。仅使用训练集拟合标准化参数，使用验证集选择超参数、早停和权重，最后用测试集报告性能。未来日历信息须是预测时刻可知的，未来流量只用于回放对照和评估。
- 对照实验保持数据版本、节点顺序、观测窗口、预测步长及指标定义一致。报告反归一化方式、零流量的 MAPE 掩码和逐预测步聚合方法。多随机种子的结果保留均值、标准差和失败案例。
- 每次正式运行保存独立运行编号、父仓库和子模块提交、未提交改动状态、配置、随机种子、依赖、设备、数据与权重哈希、命令和原始日志。论文图表与演示指标应能追溯到运行编号或原始文献。
- 区分计划、冒烟测试和正式结果。禁止补造实验、文献、显著性和指标，保留负结果。引用原始 STDN 论文及所用数据集、基线和软件，遵守院校对作者署名、生成式工具披露与数据管理的要求。
- 数据、模型权重和长日志默认留在本地。公开演示使用授权数据，保护未公开材料、凭据与可定位的传感器信息。发布、投稿、推送或对外共享须经用户授权。

## 演示与论文

- 演示优先支持按节点、历史窗口和步长查看观测流量与预测。展示动态关系图或分解分支时标明其张量含义与来源，预测与真实未来值的回放模式须清晰可辨。缓存回放和实时推理分别标注，延迟报告注明测量条件。
- 编译使用 TeX Live 的 `latexmk`、XeLaTeX、BibTeX 和 Fandol 字体。根目录执行 `Push-Location paper`，在 `paper/` 运行 `latexmk`，然后用 `Pop-Location` 返回。核对 `paper/build/main.pdf` 的字体、参考文献和交叉引用。以会议正式模板迁移编译样例，并按其要求检查匿名、版式和页数。

## 变更与交付

- 本机 Git 仓库统一放在 `F:\GitRepo`。优先在父仓库新增配置和运行脚本，保留第三方基线及其 Git 子模块引用。改代码前先检查 Git 状态，启用 GraphFlow 时先按实际绝对路径调用 `gf_read`，变更后定向复查。
- 验证本次变更覆盖的入口。数据处理检查划分和形状，模型修改检查前向、反向和有限值，论文修改实际编译并检查最终页。交付时说明命令、结果与未验证范围，检查 `git diff --check`。保留已有工作树变更，提交和推送须有用户授权。
