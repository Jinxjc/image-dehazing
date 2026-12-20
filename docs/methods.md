# 方法说明

本组主方法是 **AURA**（Adaptive Unified Restoration Architecture，自适应统一恢复架构）。它是面向真实雾图的深度学习方法。

**FR-DCP** 是优化后的机器学习方法，用来和原始 DCP 对照，也用于和 AURA 做案例对照。

## 1. AURA

代码：`methods/dl_select.py`  
入口：`python batch_dehaze.py --input data/input --output results/batch --method dl_select`

AURA 的实现顺序见图 `report/figures/fig_pipeline.png`：

1. 对每张雾图读取 DehazeFormer、IPC-Dehaze、HazeFlow 的复现原版。
2. 在 IPC 与 HazeFlow 的输出上生成组内增强结果。
3. 原版和增强版一共 11 路，按场景一致性评估：背景残雾、前景外观、伪影抑制。
4. 正式输出按同图视觉比较确定。15 张保留 `IPC-T4`，`fishers` 保留 `HazeFlow-T2`。

中间结果在 `results/candidates/<图像名>/`。最终结果在 `results/batch/dl_select/`。

### 11 路结果

| 结果 | 来源 | 做法 |
| --- | --- | --- |
| DehazeFormer | 复现原版 | 公开 MCT 权重直接推理 |
| IPC-Original | 复现原版 | 官方训练无关推理，迭代 8 次 |
| IPC-TTA | IPC 增强 | 多尺度和水平翻转后取中值 |
| IPC-T3 | IPC 增强 | 导向滤波回注细节，并按透射率融合暗通道恢复 |
| IPC-T4 | IPC 增强 | 温和白平衡和亮度增强后再混合回原恢复图 |
| IPC-Comb | IPC 增强 | TTA、T3、T4 接到同一条 IPC 流程 |
| HazeFlow | 复现原版 | 官方单步权重推理 |
| HazeFlow-T1 | HazeFlow 增强 | 多尺度和水平翻转后取平均 |
| HazeFlow-T2 | HazeFlow 增强 | 按暗通道透射率融合暗通道恢复和 HazeFlow |
| HazeFlow-T4 | HazeFlow 增强 | 回拉亮度，并保护高亮低饱和天空 |
| HazeFlow-Final | HazeFlow 增强 | T1、T2、T4 顺序连接 |

DehazeFormer 在 16 张图上只保留复现原版。增强步骤不重新训练网络。

统一缩放到宽 480 后的平均数：

| 方法 | 暗通道雾密度 | 1-t_bar | 亮度 | 饱和度 |
| --- | ---: | ---: | ---: | ---: |
| 原图 | 0.371 | 0.414 | 128.0 | 41.7 |
| DCP | 0.131 | 0.146 | 75.1 | 82.7 |
| FR-DCP | 0.229 | 0.231 | 97.1 | 53.1 |
| DehazeFormer | 0.276 | 0.313 | 107.8 | 55.7 |
| IPC-Dehaze | 0.310 | 0.303 | 126.0 | 54.8 |
| HazeFlow | 0.180 | 0.195 | 89.4 | 95.3 |
| AURA | 0.279 | 0.275 | 122.0 | 49.3 |

表中的 DehazeFormer、IPC-Dehaze、HazeFlow 是复现原版。暗通道雾密度会随亮度升高。HazeFlow 的透射率雾密度更低，但饱和度和偏色也更重。

## 2. FR-DCP：优化后的机器学习方法

代码：`methods/fr_dcp.py`  
入口：`python batch_dehaze.py --input data/input --output results/batch --method fr_dcp`  
结果：`results/batch/fr_dcp/`

FR-DCP 不训练网络。它先按暗通道先验估计透射率，再按大气散射模型恢复图像：

```text
I(x) = J(x) t(x) + A (1 - t(x))
```

相对原始 DCP，它组合了四步修正：

1. 融合四叉树大气光和原始 DCP 大气光，并把大气光下限设为 0.55。
2. 去雾后若整体变暗，在 Lab 亮度通道回拉。
3. 饱和度过高时按比例压回，再平滑色度。
4. 浓白雾时提高透射率下限，并做轻度降噪。

它比 DCP 更亮、颜色更稳，但指定样例上仍留下比 AURA 更多的背景雾。

## 3. 原始 DCP

代码：`methods/dcp.py`  
结果：`results/batch/dcp/`

步骤是 15×15 暗通道、取暗通道最亮 0.1% 像素估计大气光、导向滤波，再按散射模型恢复。它是 FR-DCP 的直接前身。

## 4. 作业 baseline

代码：`methods/baseline.py`

直方图均衡、拉普拉斯锐化、对数变换、伽马变换、CLAHE、SSR、MSR。它们改变对比度或颜色，不估计雾的浓度。报告里至少放 CLAHE 和 MSR。

## 5. 三种深度学习复现

| 方法 | 本地能否重跑 | 结果位置 |
| --- | --- | --- |
| AOD-Net | 能，CPU 即可 | `results/batch/aodnet/` |
| DehazeFormer MCT | 权重不在仓库 | `results/cases/<图名>/dehazeformer.png` |
| IPC-Dehaze | 权重不在仓库 | `results/cases/<图名>/ipc_dehaze.png` |
| HazeFlow | 权重不在仓库 | `results/cases/<图名>/hazeflow.png` |

这三组是对应论文方法的复现原版，用于定量对照，也是 AURA 的恢复来源。AURA 的增强结果在 `results/candidates/`。报告案例图对照本组机器学习方法 FR-DCP 和主方法 AURA。失败案例图只列出 AURA 自己的输出。

## 6. 指标文件

| 文件 | 内容 |
| --- | --- |
| `results/metrics/all_methods.csv` | 每张图、每个方法的统一尺寸指标 |
| `results/metrics/all_methods.json` | 平均数和报告用的逐图摘要 |
| `results/metrics/dl_select_selection.csv` | 每张图的 AURA 正式输出来源 |
| `results/metrics/candidates.csv` | 11 路中间结果的逐图指标 |

重新统计运行 `python scripts/measure_results.py`。重新出图运行 `python scripts/make_report_figures.py`。
