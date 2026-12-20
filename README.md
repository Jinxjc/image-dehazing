# 真实雾图去雾：自适应统一恢复架构 AURA

本组主方法叫 **AURA**（Adaptive Unified Restoration Architecture，自适应统一恢复架构）。它是面向真实雾图的深度学习方法：先得到 DehazeFormer、IPC-Dehaze、HazeFlow 的复现结果，再生成 IPC 与 HazeFlow 的组内增强结果，最后按背景残雾、前景外观和伪影为该图保留一张。16 张正式输出中，15 张是 `IPC-T4`，`fishers` 是 `HazeFlow-T2`。

**FR-DCP** 是本组优化后的机器学习方法。它在暗通道先验上融合大气光，并回拉亮度、限制饱和度、处理浓白雾。案例图对照 FR-DCP 和 AURA。定量图再比较 AURA、FR-DCP，以及 DehazeFormer、IPC-Dehaze、HazeFlow 的复现原版。

报告标题：**真实雾图去雾：自适应统一恢复架构 AURA**

没参加前期实验的同学，按下面顺序就能找到图、表和代码。方法细节见 [`docs/methods.md`](docs/methods.md)，图表对应见 [`docs/writing_guide.md`](docs/writing_guide.md)，作业对照见 [`docs/assignment_checklist.md`](docs/assignment_checklist.md)。

## 先看这些材料

| 要找什么 | 位置 |
| --- | --- |
| 16 张有雾原图 | `data/input/` |
| 本地批量结果：CLAHE、MSR、DCP、FR-DCP、AOD-Net | `results/batch/<方法>/` |
| AURA 的 16 张最终结果 | `results/batch/dl_select/` |
| 三种深度学习复现原版 | `results/cases/<图像名>/dehazeformer.png`、`ipc_dehaze.png`、`hazeflow.png` |
| AURA 的 11 路中间结果 | `results/candidates/<图像名>/` |
| 统一尺寸指标 | `results/metrics/all_methods.csv`、`all_methods.json` |
| 报告图 | `report/figures/` |
| 报告源文件 | `report/main.tex` |
| 已编译报告 | 本地运行 XeLaTeX 后得到 `report/main.pdf` |

指定样例是 `foggy_bench.jpg`。`pikachu.png` 不是雾图，不在测试集中。

## 环境与复现

```bash
pip install -r requirements.txt
python batch_dehaze.py --input data/input --output results/batch --method dl_select
python batch_dehaze.py --input data/input --output results/batch --method fr_dcp
python batch_dehaze.py --input data/input --output results/batch --method compare_core
python compare_demo.py --image data/input/foggy_bench.jpg
python scripts/build_dl_select.py --reuse
python scripts/measure_results.py
python scripts/make_report_figures.py
```

`compare_core` 会依次跑 CLAHE、MSR、DCP、FR-DCP、AURA 和 AOD-Net。AOD-Net 权重是 `weights/dehazer.pth`。AURA 的入口方法名仍是 `dl_select`，结果写到 `results/batch/dl_select/`。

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
| CLAHE、MSR 等 | 作业 baseline，传统增强对照 | `methods/baseline.py` |
| DCP | 原始暗通道先验 | `methods/dcp.py` |
| **FR-DCP** | **优化后的机器学习方法** | `methods/fr_dcp.py`，结果在 `results/batch/fr_dcp/` |
| AOD-Net | 可在本地 CPU 复现的轻量网络 | `methods/aodnet.py` |
| DehazeFormer、IPC-Dehaze、HazeFlow | 三种深度学习复现原版，用于定量对照，也是 AURA 的恢复来源 | `results/cases/<图像名>/` |
| **AURA** | **本组主方法，深度学习** | `methods/dl_select.py`，中间结果在 `results/candidates/`，输出在 `results/batch/dl_select/` |

## 写报告时注意

- 正文已经写成完整段落。标题下已写徐榆航，其余三名成员姓名留空。邮箱是 yuhangxu22@m.fudan.edu.cn。分工表中徐榆航负责完成深度学习方法、结果以及报告撰写，其余成员留空。
- 暗通道雾密度会随图像变亮而升高，不能单独当成去雾强弱。报告里的平均数都在宽 480 下重新计算，见 `results/metrics/all_methods.json`。
- 透射率雾密度 `1-t_bar` 和暗通道雾密度不是同一个量。
- 案例图对照原图、FR-DCP 和 AURA。定量图比较原图、FR-DCP、三种复现原版和 AURA。失败案例图只列出 AURA 输出。
- AURA 平均亮度 122.0，饱和度 49.3，透射率雾密度 0.275。FR-DCP 平均亮度 97.1，饱和度 53.1。DCP 平均亮度 75.1，饱和度 82.7。

## 目录

```text
batch_dehaze.py                 批量去雾入口
compare_demo.py                 单张图本地对比
methods/dl_select.py            本组主方法 AURA
methods/fr_dcp.py               优化后的机器学习方法
methods/dcp.py                  原始暗通道
methods/baseline.py             传统增强
methods/aodnet.py               AOD-Net
scripts/build_dl_select.py      整理 AURA 结果
scripts/measure_results.py      统一尺寸指标
scripts/make_report_figures.py  报告图
data/input/                     16 张有雾图
results/batch/                  本地批量输出和 AURA 结果
results/candidates/             AURA 的 11 路中间结果
results/cases/                  三种深度学习复现原版
results/metrics/                统一尺寸指标
report/                         论文、图和参考文献
docs/                           方法说明、图表对应、作业对照
weights/dehazer.pth             AOD-Net 权重
```
