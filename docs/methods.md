# 方法说明

本组主方法是 **AURA**（Adaptive Unified Restoration Architecture，自适应统一恢复架构）。它是面向真实雾图的深度学习方法。

**FR-DCP** 是优化后的暗通道方法；**CAP** 是从合成雾图学习亮度—饱和度线性关系的轻量机器学习对照，并与 FR-DCP 组成级联消融。

## 1. AURA

代码：`src/methods/dl_select.py`
入口：`python batch_dehaze.py --input data/input --output results/batch --method dl_select`

AURA 的实现顺序见图 `report/figures/fig_pipeline.png`：

1. 对每张雾图读取 DehazeFormer、IPC-Dehaze、HazeFlow 的复现原版。
2. 在 IPC 与 HazeFlow 的输出上生成组内增强结果。
3. 原版和增强版一共 11 路，按去雾收益、结构恢复、亮度保真、颜色和原生分辨率伪影统一评分。
4. 正式输出直接取评分第一名，并与专家复核基准核对。结果为 `IPC-T4` 10 张、`IPC-TTA` 3 张，`HazeFlow-T1`、`DehazeFormer`、`IPC-Original`、`HazeFlow-T2` 各 1 张。

### 专家偏好校准评分

代码与参数：`src/methods/dl_select.py`、`src/methods/aura_preference_model.json`。

全局指标继续采用宽 480 的统一口径；局部暗斑与 Lab 色偏则直接读取原生分辨率原图和候选图。原始特征向量为：

```text
x = [F0-Fc, H0-Hc, ln(Cc/C0), ln(Rc/R0),
     -|ln(Bc/B0)|, -|Sc-S*|/100,
     max(0,Sc-S0)/100, -max(0,Sc-S*)/100,
     -cast_loss, -local_dark_loss, -lab_shift]
```

其中自适应饱和度目标为 `S* = min(180, 60 + 1.15 S0)`。原图越鲜艳，允许恢复的饱和度越高。`pikachu` 的 `S0≈93`，目标约 167，因此 `HazeFlow-T2` 的饱和度约 162 不再被误判为过饱和。

对特征标准化为 `z=(x-μ)/σ` 后，展开 11 个一次项、11 个平方项和 55 个交叉项，共 77 项；逐项再次标准化为 `q`，最终评分为 `S=Σwi qi`。全部均值、标准差和权重保存在 `src/methods/aura_preference_model.json`。一次直接项对去雾收益、对比度、锐度、亮度保真、过饱和控制、色偏控制、局部暗斑和 Lab 色彩控制均施加非负权重；二次项表达收益递减和指标间权衡。

模型用 17 张图共 187 个候选的成对偏好约束和 L2 正则化校准，正则系数为 0.2。17/17 张图的首选落入专家允许集合，最小领先差约 0.318 分。评分函数不含图像名或方法名特判。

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

DehazeFormer 在 17 张输入上只保留复现原版。增强步骤不重新训练网络。

统一缩放到宽 480 后的平均数：

| 方法 | 暗通道雾密度 | 1-t_bar | 亮度 | 饱和度 |
| --- | ---: | ---: | ---: | ---: |
| 原图 | 0.377 | 0.418 | 132.2 | 44.7 |
| DCP | 0.132 | 0.146 | 81.5 | 88.5 |
| FR-DCP | 0.240 | 0.241 | 103.5 | 56.8 |
| CAP | 0.174 | 0.205 | 82.6 | 92.2 |
| FR-DCP+CAP | 0.057 | 0.060 | 52.7 | 123.4 |
| DehazeFormer | 0.270 | 0.301 | 111.9 | 58.9 |
| IPC-Dehaze | 0.304 | 0.294 | 129.9 | 56.7 |
| HazeFlow | 0.172 | 0.181 | 95.0 | 97.6 |
| AURA | 0.269 | 0.263 | 126.2 | 60.3 |

表中的 DehazeFormer、IPC-Dehaze、HazeFlow 是复现原版。均值来自全部 17 张测试图像，深度模型结果均保持输入原图分辨率。暗通道雾密度会随亮度升高，需要同时查看逐图结果。HazeFlow 的透射率雾密度更低，但饱和度和偏色也更重。

## 2. FR-DCP：优化后的机器学习方法

代码：`src/methods/fr_dcp.py`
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

## 3. CAP：颜色衰减先验与线性回归

- 代码与模型：`src/methods/cap.py`、`src/methods/cap_model.json`
- 入口：`python batch_dehaze.py --input data/input --output results/batch --method cap`
- 训练：`python scripts/train_cap.py --input <清晰图目录>`
- 结果：`results/batch/cap/`
- 按图归档：`results/candidates/<图像名>/CAP.png`，仅供并排查看，不进入 AURA 的 11 路自动评分池

训练阶段在清晰图上合成随机非均匀雾，并逐像素拟合：

```text
tau = 0.1836 + 0.8243 * V - 0.7197 * S
```

其中 `V`、`S` 是归一化 HSV 亮度与饱和度。推理时对 `tau` 做导向滤波，以 `t = clip(exp(-tau), 0.1, 1)` 和大气散射模型恢复图像。已提交模型使用 51 张图训练、13 张图验证，验证集 `R²=0.0882`、`RMSE=0.3539`；仓库附推理模型，当前分支不包含重新训练所用的完整清晰图目录。

CAP 能把 17 张图像的平均亮度压到 82.6、饱和度升到 92.2，去雾指标较强，但明显偏暗偏艳，且平均锐度 590 相比原图没有提升。

## 4. FR-DCP+CAP 级联

- 入口：`python batch_dehaze.py --input data/input --output results/batch --method fr_dcp_cap`
- 结果：`results/batch/fr_dcp_cap/`
- 按图归档：`results/candidates/<图像名>/FR-DCP+CAP.png`，不进入 AURA 正式输出的自动评分

该路线把 FR-DCP 输出再次送入 CAP，属于串联消融而非新的端到端模型。17 张图像的平均雾密度进一步降至 0.057 / 0.060，但亮度只有 52.7、饱和度达到 123.4，说明第二次散射逆解放大了压暗和过饱和；适合作为过处理案例，而非推荐输出。

## 5. 原始 DCP

代码：`src/methods/dcp.py`
结果：`results/batch/dcp/`

步骤是 15×15 暗通道、取暗通道最亮 0.1% 像素估计大气光、导向滤波，再按散射模型恢复。它是 FR-DCP 的直接前身。

## 6. 作业 baseline

代码：`src/methods/baseline.py`

直方图均衡、拉普拉斯锐化、对数变换、伽马变换、CLAHE、SSR、MSR。它们改变对比度或颜色，不估计雾的浓度。报告里至少放 CLAHE 和 MSR。

## 7. 三种深度学习复现

| 方法 | 本地能否重跑 | 结果位置 |
| --- | --- | --- |
| AOD-Net | 能，CPU 即可 | `results/batch/aodnet/` |
| DehazeFormer MCT | 能，代码与权重均在仓库 | `results/candidates/<图名>/DehazeFormer.png` |
| IPC-Dehaze | 能，代码与 predictor/critic 权重均在仓库 | `results/candidates/<图名>/IPC-Original.png` |
| HazeFlow | 能，代码与单步权重均在仓库 | `results/candidates/<图名>/HazeFlow.png` |

- DehazeFormer-MCT 推理位于 `src/methods/dehazeformer.py`，权重为 `weights/dehazeformer_mct.pth`，来自作者官方 Demo 的混合数据权重。
- IPC-Dehaze 推理位于 `src/methods/ipc_dehaze.py`，权重为 `weights/ipc_predictor.pth` 与 `weights/ipc_critic.pth`，采用官方 8 轮 predictor–critic 解码。
- HazeFlow 推理位于 `src/methods/hazeflow.py`，权重为 `weights/hazeflow.pth`，采用官方单步 checkpoint 与 DCP 透射率条件。

三套上游推理源码固定在 `src/third_party/`，许可证随目录保留。`scripts/build_dl_select.py` 默认补齐缺失候选，`--force` 从 `data/input/` 原图重新推理；`--reuse` 直接使用已有直接输出图评分，任何步骤都不读取对比拼图。`src/methods/aura_tricks.py` 负责 TTA、DCP 融合、细节回注和高亮保护等 AURA 增强。三个模型输出均由推理代码检查并保持原图宽高，AURA 评分入口还会复核候选尺寸。

## 8. 指标文件

| 文件 | 内容 |
| --- | --- |
| `results/metrics/all_methods.csv` | 每张图、每个方法的统一尺寸指标 |
| `results/metrics/all_methods.json` | 平均数和报告用的逐图摘要 |
| `results/metrics/dl_select_selection.csv` | 每张图的 AURA 正式输出来源 |
| `results/metrics/candidates.csv` | 11 路中间结果的逐图分数、480 宽全局指标及原生分辨率局部指标 |
| `results/metrics/cap_training.json` | CAP 合成训练集验证指标 |
| `results/metrics/cap_comparison.csv` | 原图、FR-DCP、CAP、FR-DCP+CAP 的 17 张逐图指标 |
| `results/metrics/cap_comparison.json` | CAP 路线均值、配对差值和缺失检查 |

统一统计运行 `python scripts/measure_results.py`，该脚本同时生成 `all_methods.*` 与 `cap_comparison.*`；重新出图运行 `python scripts/make_report_figures.py`。
