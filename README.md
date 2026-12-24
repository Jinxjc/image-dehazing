# 真实雾图去雾：自适应统一恢复架构 AURA

本组主方法叫 **AURA**（Adaptive Unified Restoration Architecture，自适应统一恢复架构）。它先得到 DehazeFormer、IPC-Dehaze、HazeFlow 的复现结果，再生成 IPC 与 HazeFlow 的组内增强结果，最后用专家偏好校准的二阶评分函数为该图保留一张。17 张正式输出为：`IPC-T4` 10 张、`IPC-TTA` 3 张，`HazeFlow-T1`、`DehazeFormer`、`IPC-Original`、`HazeFlow-T2` 各 1 张。

**FR-DCP** 是本组优化后的机器学习方法。它在暗通道先验上融合大气光，并回拉亮度、限制饱和度、处理浓白雾。案例图对照 FR-DCP 和 AURA。定量图再比较 AURA、FR-DCP，以及 DehazeFormer、IPC-Dehaze、HazeFlow 的复现原版。

新增 **CAP** 作为轻量监督学习对照：它从合成雾图的 HSV 亮度与饱和度学习光学深度线性模型，并同时保留 FR-DCP→CAP 级联消融。CAP 的雾密度下降更明显，但会显著压暗并提高饱和度；完整分析见 `results/metrics/cap_comparison.json` 与报告实验部分。

报告标题：**真实雾图去雾：自适应统一恢复架构 AURA**

## 先看这些材料

| 要找什么 | 位置 |
| --- | --- |
| 17 张测试图像 | `data/input/` |
| 本地批量结果：CLAHE、MSR、DCP、FR-DCP、CAP、FR-DCP+CAP、AOD-Net | `results/batch/<方法>/` |
| AURA 的 17 张最终结果 | `results/batch/dl_select/` |
| AURA 的二阶评分参数 | `src/methods/aura_preference_model.json` |
| 三种深度学习复现原版 | `results/candidates/<图像名>/DehazeFormer.png`、`IPC-Original.png`、`HazeFlow.png` |
| AURA 的 11 路候选，以及 FR-DCP、CAP、FR-DCP+CAP 按图归档 | `results/candidates/<图像名>/` |
| 统一尺寸指标 | `results/metrics/all_methods.csv`、`all_methods.json` |
| CAP 训练与级联统计 | `results/metrics/cap_training.json`、`cap_comparison.csv`、`cap_comparison.json` |
| 报告图 | `report/figures/` |
| 报告源文件 | `report/main.tex` |
| 已编译报告 | 本地运行 XeLaTeX 后得到 `report/main.pdf` |
| 论文与仓库的逐项对应 | `report/main.tex` 第 6.1 节及“论文方法与代码仓库入口”表 |

指定样例是 `foggy_bench.jpg`。全部 17 张图像均进入各方法、AURA 候选池和统一统计。

## 环境与复现

```bash
pip install -r requirements.txt
python batch_dehaze.py --input data/input --output results/batch --method dl_select
python batch_dehaze.py --input data/input --output results/batch --method fr_dcp
python batch_dehaze.py --input data/input --output results/batch --method compare_core
python scripts/compare_demo.py --image data/input/foggy_bench.jpg
python scripts/build_dl_select.py --reuse
python scripts/build_dl_select.py --force
python scripts/measure_results.py
python scripts/make_report_figures.py
```

`build_dl_select.py --reuse` 直接读取 `results/candidates/` 中的原生分辨率输出图；`--force` 会由仓库内推理代码重新运行 DehazeFormer-MCT、IPC-Dehaze 与 HazeFlow，再生成各增强和最终评分。脚本不再读取或拆分对比拼图。`compare_core` 会依次跑 CLAHE、MSR、DCP、FR-DCP、CAP、FR-DCP+CAP、AURA 和 AOD-Net。AOD-Net、DehazeFormer、IPC-Dehaze、HazeFlow 的权重都在 `weights/`，CAP 参数是 `src/methods/cap_model.json`。AURA 的入口方法名仍是 `dl_select`，结果写到 `results/batch/dl_select/`。

仓库已包含训练好的 CAP 参数，可直接推理与复现实验。若要重新训练 CAP，需要准备清晰图像目录并运行 `python scripts/train_cap.py --input <清晰图目录>`；当前分支未随附该训练图像目录。

编译报告：

```bash
cd report
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

## 方法怎么定位

| 名称 | 角色 | 代码或结果 |
| --- | --- | --- |
| CLAHE、MSR 等 | 作业 baseline，传统增强对照 | `src/methods/baseline.py` |
| DCP | 原始暗通道先验 | `src/methods/dcp.py` |
| **FR-DCP** | **优化后的机器学习方法** | `src/methods/fr_dcp.py`，结果在 `results/batch/fr_dcp/` |
| **CAP** | **合成雾监督的轻量机器学习方法** | `src/methods/cap.py`、`src/methods/cap_model.json`，结果在 `results/batch/cap/` |
| **FR-DCP+CAP** | **先验方法与 CAP 的级联消融** | 批量入口 `--method fr_dcp_cap`，结果在 `results/batch/fr_dcp_cap/` |
| AOD-Net | 可在本地 CPU 复现的轻量网络 | `src/methods/aodnet.py` |
| DehazeFormer、IPC-Dehaze、HazeFlow | 三种可直接推理的深度学习复现原版 | `src/methods/dehazeformer.py`、`ipc_dehaze.py`、`hazeflow.py`，权重在 `weights/` |
| **AURA** | **本组主方法，深度学习** | `src/methods/dl_select.py`，中间结果在 `results/candidates/`，输出在 `results/batch/dl_select/` |

## 写报告时注意
- 暗通道雾密度会随图像变亮而升高，不能单独当成去雾强弱。报告里的平均数都在宽 480 下重新计算，见 `results/metrics/all_methods.json`。
- 透射率雾密度 `1-t_bar` 和暗通道雾密度不是同一个量。
- 案例图对照原图、FR-DCP 和 AURA。定量图比较原图、FR-DCP、三种复现原版和 AURA。失败案例图只列出 AURA 输出。
- 17 张图像的均值中，AURA 平均亮度 126.2，饱和度 60.3，透射率雾密度 0.263，平均锐度 1503。FR-DCP 平均亮度 103.5，饱和度 56.8。DCP 平均亮度 81.5，饱和度 88.5。
- CAP 的平均暗通道雾密度为 0.174、亮度 82.6、饱和度 92.2；FR-DCP+CAP 进一步降到 0.057 / 0.060，但亮度仅 52.7、饱和度 123.4。两者属于强去雾但过暗、过艳的路线，详见报告 CAP 分析。
- 新公式的自适应饱和度目标为 $S^*=\min(180,60+1.15S_0)$。`pikachu` 原图饱和度约 93，因此目标约为 167，`HazeFlow-T2` 约 162 的饱和度属于可接受范围；它现在以 +10.526 分成为该图正式输出。
- DehazeFormer、IPC-Dehaze、HazeFlow 和 AOD-Net 的逐图输出均保持输入原图宽高；AURA 评分时会检查候选与原图尺寸一致，不再单设尺寸检查脚本。

## 目录

```text
batch_dehaze.py                 批量去雾入口
scripts/compare_demo.py         单张图本地对比
src/                            可复用算法源码包
src/methods/dl_select.py        本组主方法 AURA
src/methods/aura_preference_model.json  AURA 专家偏好校准评分参数
src/methods/dehazeformer.py     DehazeFormer-MCT 推理
src/methods/ipc_dehaze.py       IPC-Dehaze predictor/critic 推理
src/methods/hazeflow.py         HazeFlow 单步权重推理
src/methods/aura_tricks.py      AURA 推理增强
src/methods/fr_dcp.py           优化后的机器学习方法
src/methods/cap.py              颜色衰减先验 CAP
src/methods/cap_model.json      CAP 预训练参数
src/methods/dcp.py              原始暗通道
src/methods/baseline.py         传统增强
src/methods/aodnet.py           AOD-Net
scripts/build_dl_select.py      直接推理、生成增强并评分 AURA
scripts/measure_results.py      统一测量全部方法与 CAP 专题
scripts/train_cap.py            CAP 合成雾训练入口
scripts/make_report_figures.py  报告图
src/third_party/                DehazeFormer、IPC-Dehaze、HazeFlow 上游推理源码
data/input/                     17 张测试图像
results/batch/                  本地批量输出和 AURA 结果
results/candidates/             AURA 的 11 路候选及 CAP 两张归档结果
results/metrics/                统一尺寸指标
report/                         论文、图和参考文献
docs/                           方法说明、图表对应、作业对照
weights/                        AOD-Net、DehazeFormer、IPC、HazeFlow 完整推理权重
```
