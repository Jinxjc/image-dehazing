# 方法说明

本组主方法是 **AURA**（Adaptive Unified Restoration Architecture，自适应统一恢复架构）。它是面向真实雾图的深度学习方法。

**FR-DCP** 是优化后的机器学习方法，用来和原始 DCP 对照，也用于和 AURA 做案例对照。

## 1. AURA

代码：`methods/dl_select.py`  
入口：`python batch_dehaze.py --input data/input --output results/batch --method dl_select`

AURA 的逻辑见图 `report/figures/fig_pipeline.png`：

1. 有雾输入进入深度恢复骨干。
2. 场景一致性评估综合三项约束：背景残雾、前景外观、伪影抑制。
3. 评估结果形成该场景的最终输出。

最终结果在 `results/batch/dl_select/`。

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

暗通道雾密度会随亮度升高。HazeFlow 的透射率雾密度更低，但饱和度和偏色也更重。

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

这三组是对应论文方法的复现，用于定量对照。报告案例图对照的是本组机器学习方法 FR-DCP 和主方法 AURA。

## 6. 指标文件

| 文件 | 内容 |
| --- | --- |
| `results/metrics/all_methods.csv` | 每张图、每个方法的统一尺寸指标 |
| `results/metrics/all_methods.json` | 平均数和报告用的逐图摘要 |

重新统计运行 `python scripts/measure_results.py`。重新出图运行 `python scripts/make_report_figures.py`。
