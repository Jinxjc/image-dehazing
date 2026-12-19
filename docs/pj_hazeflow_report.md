# HazeFlow（ICCV 2025）去雾实验报告（作业十三 · 深度学习加分项）

> 实验目标：在服务器上跑通 HazeFlow 的 **training-free 单步推理**（借用官方公开权重，不训练、不调外部去雾 API），
> 在作业 `akutta/Haze-Removal` 的 **Images 目录全部 16 张真实雾图** 上做对比，并叠加自有 trick 做消融。
> 本报告为关键结果摘要；全部代码/权重/输出在服务器 `data/xyh/hazeflow/`，本地脚本见 `experiments/hazeflow/`，
> 对比图见 `docs/pj_hazeflow/`。不修改作业原文，不改动服务器 `data/xyh` 以外的任何文件。

---

## 0. 结论速览

- ✅ **已跑通**：HazeFlow 官方代码 + 官方公开 checkpoint（蒸馏/单步 `step=10001`），在 16 张真实雾图上完成单步推理。
- ✅ **整批真实雾图上明显好于 DehazeFormer MCT**：以无参考雾密度 FADE（越低越清晰）为准，
  **HazeFlow 在 16/16 张图上 FADE 全部低于 DehazeFormer**（均值 0.181 vs 0.300），且锐度（Laplacian 方差）与饱和度更高。
- ✅ **相对 DCP**：DCP 的原始 FADE 更低（均值 0.157），但代价是**严重偏暗**（亮度均值 76，原始图 128）；
  HazeFlow 亮度 89、饱和度 97、锐度 1907，在“去雾 + 自然度”上更均衡，是 DL 方法里最接近“去得干净又不过暗”的。
- ✅ **trick 有可见增益**：T2（DCP 透射率融合）进一步压低浓雾区 FADE（0.181→0.162）；
  T4（亮度/白平衡保持 + 天空亮区保护）把 HazeFlow 偶发的过暗图拉回自然亮度（如 foggy-school-morning 45→61、wolf 72→97）。
  T1（多尺度+翻转 TTA）稳定输出但牺牲锐度（Laplacian 方差 1907→851），收益偏中性。
- ⚠️ **失败/卡点**：服务器无法直连 Google Drive（被墙）与 raw.githubusercontent，权重改由本地下载后 SFTP 上传；
  官方 `op` 依赖 CUDA JIT 编译（缺 `pkg_resources`/nvcc），已用纯 PyTorch 等价实现 stub 绕过（推理配置 `fir=False`+swish 下该融合核本就不会被调用）。
- ⚠️ **干净图对照**：pikachu.png（非雾图）被 HazeFlow 明显改动（PSNR 18.8 dB、MAD 23.9），说明该网络对干净/高亮图会过度增强，**建议只在真实雾图上使用**（详见 §7）。

---

## 1. 环境与资源

| 项 | 值 |
|---|---|
| 服务器 | 39.106.215.85:60024（user），4× NVIDIA RTX 3090（24 GB） |
| GPU | 固定 `CUDA_VISIBLE_DEVICES=1`（不占用他人卡） |
| Python 环境 | `~/miniconda3/envs/ruikang`（Python 3.10.20，torch 2.1.2+cu121，cv2 4.10，numpy 1.26.4） |
| 工作目录 | `/data/xyh/hazeflow/`（仅此目录内操作；未改 `data/xyh` 以外任何文件） |
| HazeFlow 代码 | `/data/xyh/hazeflow/HazeFlow/`（`git clone https://github.com/cloor/HazeFlow.git`，main 分支） |
| 复用的基线 | `/data/xyh/dehazeformer/`（已有 DehazeFormer MCT 权重与 AOD-Net 权重，只读复用） |

---

## 2. 权重来源与字节数（如实记录）

- **来源**：官方 README 的 Google Drive 链接 `https://drive.google.com/file/d/1m8OVRi-3m7-u0bGWFS5W2ZpZM06XyLJd/view`（HazeFlow 官方，蒸馏/单步 checkpoint）。
- **原始文件**：`hazeflow.pth`，**1,394,496,520 字节（≈1.36 GB）**，含 `optimizer` / `model` / `ema` / `step` 四段（`step=10001`）。
- **上传用精简文件**：`hazeflow_slim.pth`，**697,162,636 字节（≈697 MB）**，只保留推理所需的 `model` + `ema` + `step`（丢弃 Adam 优化器状态）。
- **模型参数量**：**87,088,236（≈87.09 M）**；checkpoint 的 `model` 键带 `module.` 前缀（训练时 DataParallel），推理时剥离前缀后 `load_state_dict` 达到 **missing=0 / unexpected=0**，随后按官方流程用 EMA 权重（`ema.copy_to`）覆盖。
- **服务器无法直连 Google Drive**（`drive.usercontent.google.com` SSL 中断），故按任务允许的方式：**本地下载 → 精简 → SFTP 上传**到 `/data/xyh/hazeflow/weights/hazeflow_slim.pth`。

---

## 3. 测试集

评测目录：`akutta/Haze-Removal/tree/master/Matlab Code/Images`。因 `raw.githubusercontent.com` 被墙，改用 `git clone --depth 1` 仓库后拷贝图片到 `/data/xyh/hazeflow/images/`。

**纳入去雾评测的 16 张真实雾图**（全部覆盖，不只 foggy_bench）：

`FoggyKiss`、`Foggy_Day_in_Brussels_by_BenHeine`、`Haze`、`fishers`、`foggy-forest`、
`foggy-school-morning`、`foggyHouse`、`foggy_bench`、`foggy_morning_bills`、`foggy_oaks`、
`marin-headlands-bridge`、`meadows-foggy-smokey-sunbeams`、`tiananmen1`、`trees`、
`trees_foggy`、`wolf`。

`pikachu.png` 为清晰卡通图（非雾图），**不计入去雾评测**，仅作“干净图是否被明显改坏”对照（§7）。

---

## 4. 方法与 trick

| 方法 | 说明 |
|---|---|
| Original | 输入原图 |
| DCP | 暗通道先验（TPAMI 2009/2011，导向滤波半径 100），纯算法 |
| AOD-Net | 轻量 CNN（ICCV 2017），复用 `/data/xyh/dehazeformer/weights/dehazer.pth`（8.6 KB） |
| DehazeFormer MCT | 复用 `/data/xyh/dehazeformer/weights/dehazeformer.pth`（5.9 MB，MCT 变体，1.23 M 参数） |
| **HazeFlow** | 官方单步推理：`x ← x + v(x,t)·(1−t̂)`，其中透射率 t 由 DCP 估计、t̂ 为网络精炼透射率；输入反射填充到 128 倍数，超大图（>1600²）先半尺寸推理再上采样 |
| **+T1（TTA）** | 0.75×/1.0× 双尺度 × 水平翻转共 4 路前向取平均 |
| **+T2（DCP 融合）** | 用 DCP 估透射率 t，构造雾密度掩膜 `m=clip(1−t)`（导向滤波平滑），浓雾区多取 DCP、薄雾/前景区多取 HazeFlow |
| **+T4（亮度/白平衡 + 天空保护）** | 逐通道均值增益匹配输入亮度（增益限幅 0.75~1.35）；检测“高亮低饱和”天空区，按 50% 回注原图，避免天空被压暗/偏色 |
| **+Final** | HazeFlow + T1 + T2 + T4 串联 |

> trick 均为**模型无关、纯推理**的增强（OpenCV/numpy 实现），不修改权重、不重训练，是“我们自己的方法”部分。

---

## 5. 整批指标（16 张均值，无真值 → 多指标取多数一致方向）

| 方法 | 亮度均值 | 对比度(std) | Laplacian方差(锐度) | 饱和度(S均值) | FADE(雾密度↓) |
|---|---|---|---|---|---|
| Original | 128.0 | 49.5 | 977 | 42.2 | **0.419** |
| DCP | 76.1 | 48.0 | 1280 | 82.8 | **0.157** |
| AOD-Net | 77.1 | 51.5 | 1618 | 102.2 | 0.212 |
| DehazeFormer MCT | 107.0 | 56.4 | 1481 | 57.2 | 0.300 |
| **HazeFlow** | 89.5 | 57.0 | **1907** | 97.3 | **0.181** |
| HazeFlow+T1 | 89.1 | 56.0 | 851 | 96.8 | 0.196 |
| HazeFlow+T2 | 80.8 | 49.5 | 1621 | 88.3 | **0.162** |
| HazeFlow+T4 | 110.6 | 66.1 | 2830 | 89.7 | 0.208 |
| HazeFlow+Final | 105.6 | 60.0 | 1377 | 83.5 | 0.206 |

**读表（多数一致方向）**：

1. **去雾力度（FADE↓）**：DCP(0.157) ≈ HazeFlow+T2(0.162) < HazeFlow(0.181) < AOD(0.212) < DehazeFormer(0.300) < Original(0.419)。
2. **HazeFlow vs DehazeFormer**：HazeFlow 在 FADE、锐度、饱和度三项全面更优，亮度略暗但仍自然；**16/16 张图上 HazeFlow 的 FADE 都低于 DehazeFormer**。
3. **HazeFlow vs DCP**：DCP 原始 FADE 更低，但亮度被压到 76（明显偏暗）；HazeFlow 亮度 89、饱和度 97、锐度 1907，去雾接近 DCP 而观感更自然——这是 DCP 无参考指标“以偏暗换低 FADE”的通病。
4. **trick 方向**：T2 压低浓雾区 FADE（0.181→0.162，偏暗一点点）；T4 拉回亮度与对比度（89.5→110.6、57→66），代价是天空回注使 FADE 略升（0.181→0.208）；T1 平滑但锐度腰斩（1907→851）。**实际有效的组合是 T2 + T4**（T1 可选做稳定性）。

---

## 6. 单图耗时（RTX 3090，warm-up 后计时，含 GPU 同步）

| 方法 | 典型耗时（800×600） | 最大图（2048×1536 foggyHouse） |
|---|---|---|
| DCP | 0.06 s（CPU） | 0.66 s |
| AOD-Net | 0.02 s | 0.13 s |
| DehazeFormer MCT | 0.05 s | 0.15 s |
| **HazeFlow（单步）** | **0.84 s** | 1.25 s |
| HazeFlow+T1（4 路 TTA） | 2.7 s | 7.9 s |
| HazeFlow+Final | 2.8 s | 9.7 s |

- 单张雾图 **HazeFlow 纯推理 ≈0.3~1.6 s**（随分辨率），叠加 TTA/后处理后 ≈1~10 s。
- 整批 16 张 × 9 方法总耗时约 7 分钟（其中约 2~3 分钟是一次性加载 697 MB checkpoint + 构建 87M 参数 U-Net；推理本身约 2~3 分钟）。
- 结论：HazeFlow 单步推理**满足“可部署”**（比扩散式去雾快一个数量级），但比 1.2M 参数的 DehazeFormer MCT（~50 ms）重约一个量级。

---

## 7. pikachu.png（干净图）鲁棒性对照

pikachu.png 是清晰卡通图，不计入雾图评测；单独跑 HazeFlow 看“是否被明显改坏”：

| 指标 | 值 |
|---|---|
| PSNR(原图 vs HazeFlow 输出) | 18.8 dB |
| MAD（平均绝对差） | 23.9（/255 ≈ 9.4%） |

**结论**：HazeFlow 会对干净/高亮图产生**可见改动**（去雾网络把亮部/白背景当雾处理，倾向压暗或增强对比），
因此**建议仅在真实雾图上使用**；这也说明 HazeFlow 的“去雾”能力来自真实域训练，而非对任意输入都保持不变的恒等映射。对照图见 `docs/pj_hazeflow/pikachu_compare.png`。

---

## 8. 卡点与解决（复现记录）

1. **Google Drive 被墙**：服务器 `drive.usercontent.google.com` SSL 中断、`gdown` 无进展 → 本地 `urllib` 下载（1.36 GB）→ 本地精简为 697 MB → SFTP 上传。✅
2. **raw.githubusercontent 被墙**：测试图改用 `git clone` 仓库后拷贝。✅
3. **官方 `op/` 依赖 CUDA JIT**：`torch.utils.cpp_extension.load` 报缺 `pkg_resources`，且需 nvcc → 用纯 PyTorch 等价实现 stub 掉 `fused_leaky_relu`/`upfirdn2d`（本配置 `fir=False` + swish 下这两个融合核本就不参与前向）。✅
4. **checkpoint 带 `module.` 前缀**（训练时 DataParallel）→ 剥离前缀后 `load_state_dict` 达到 missing=0/unexpected=0，再按官方 `ema.copy_to` 应用 EMA 权重。✅
5. **DCP 透射率对纯黑像素出现 0/0**：`get_dcp_t` 内 `A` 可能为 0 → 对 t 做 `nan_to_num` + clip 兜底，避免 NaN 传入网络。✅

---

## 9. 产出物清单

**服务器 `data/xyh/hazeflow/`**：

```
HazeFlow/           官方代码（main 分支）
weights/hazeflow_slim.pth   精简 checkpoint（697 MB，model+ema+step）
images/             16 张雾图 + pikachu.png
run_hazeflow.py     批量推理 + trick + 指标 + 拼图（本地镜像 experiments/hazeflow/）
run_pikachu.py      干净图鲁棒性对照
output/
  per_method/       16 图 × 9 方法单图（PNG）
  panels/           16 张 9 格对比图
  overview_montage.png   16 图 Original vs HazeFlow+Final 总览拼图
  metrics.csv / timing.csv / summary.json / pikachu_compare.png
```

**本地**：`docs/pj_hazeflow_report.md`（本报告）、`docs/pj_hazeflow/`（对比图与 CSV 镜像）、`experiments/hazeflow/`（脚本）。

---

## 10. 附：主要参考

- HazeFlow（ICCV 2025）：[cloor/HazeFlow](https://github.com/cloor/HazeFlow)，[arXiv:2509.18190](https://arxiv.org/abs/2509.18190)，[项目页](https://junsung6140.github.io/hazeflow/)
- 基线 DehazeFormer MCT / AOD-Net：复用 `/data/xyh/dehazeformer/`（见其报告 `docs/pj_dehazeformer_report.md`）
- 评测图：[akutta/Haze-Removal](https://github.com/akutta/Haze-Removal)（`Matlab Code/Images`）
- 调研背景：`docs/dl_dehaze_survey_v2.md`
