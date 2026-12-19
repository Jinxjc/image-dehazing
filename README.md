# 作业十三：图像去雾

用 Python 对有雾图像做去雾。仓库只保留报告要用的机器学习方法和深度学习方法。

- 机器学习主方法：暗通道先验 **DCP**，以及优化后的 **DCP-Opt**
- 传统对照：作业 baseline，包括 CLAHE、MSR 等
- 深度学习：AOD-Net、DehazeFormer、IPC-Dehaze、HazeFlow
- 测试图：`data/input/` 中 16 张有雾图

方法细节见 [`docs/methods.md`](docs/methods.md)。作业要求对照见 [`docs/assignment_checklist.md`](docs/assignment_checklist.md)。报告模板见 [`report/main.tex`](report/main.tex)。

## 环境

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
python download_assets.py
python compare_demo.py --image data/input/foggy_bench.jpg
python batch_dehaze.py --input data/input --output data/output --method compare_core
python batch_dehaze.py --input data/input --output data/output --method dcp_opt
python experiments/compare_dcp_opt.py
```

## 方法一览

| 方法 | 类型 | 代码或结果 | 作用 |
| --- | --- | --- | --- |
| hist / laplacian / log / gamma / CLAHE / SSR / MSR | 传统增强 | `methods/baseline.py` | 作业 baseline 对照 |
| DCP | 机器学习先验 | `methods/dcp.py` | 暗通道先验去雾 |
| DCP-Opt | 机器学习先验 | `methods/dcp_opt.py` | 修正 DCP 的偏暗、过饱和和大气光不稳 |
| AOD-Net | 深度学习 | `methods/aodnet.py` | 轻量网络，CPU 可推理 |
| DehazeFormer | 深度学习 | `docs/pj_dehazeformer/` | Transformer 去雾对照 |
| IPC-Dehaze | 深度学习 | `docs/pj_ipc/` | CVPR 2025 真实雾图结果 |
| HazeFlow | 深度学习 | `docs/pj_hazeflow/` | ICCV 2025 真实雾图结果 |

## 目录

```text
methods/                 可直接运行的 baseline、DCP、DCP-Opt、AOD-Net
data/input/              16 张有雾测试图
data/output/             本地批量结果和 DCP / DCP-Opt 对比图
docs/methods.md          方法说明
docs/assignment_checklist.md
docs/pj_dehazeformer/    DehazeFormer 对比图
docs/pj_ipc/             IPC-Dehaze 对比图与指标
docs/pj_hazeflow/        HazeFlow 对比图与指标
experiments/             DCP-Opt 对比脚本，以及 IPC / HazeFlow 推理脚本
report/                  课程报告模板
weights/dehazer.pth      AOD-Net 权重
```

IPC-Dehaze 与 HazeFlow 的大权重不进入仓库。对应结果图和指标已经放在 `docs/` 中，供报告使用。

## 作业对应关系

| 评分点 | 本仓库 |
| --- | --- |
| Python 实现 | 全部代码 |
| 批量去雾 | `batch_dehaze.py` |
| 去雾效果 | DCP-Opt 为主，DCP 与 baseline 对照 |
| 机器学习与深度学习对比 | DCP-Opt 对 AOD-Net、DehazeFormer、IPC-Dehaze、HazeFlow |
| 技术报告 | `report/main.tex` |
