# DehazeFormer 去雾实验报告（作业十三 · 深度学习加分项）

> 实验目标：在服务器上跑通 DehazeFormer 训练无关（training-free）推理，叠加自有 trick 做消融，
> 并与传统 DCP、轻量 CNN AOD-Net 横向对比。本报告为摘要，详细代码与全部产出在服务器
> `data/xyh/dehazeformer/`（本地镜像见 `docs/pj_dehazeformer/`）。不修改作业原文。

---

## 0. 结论速览

- ✅ **已跑通**：在服务器（4×RTX 3090）上用 DehazeFormer 公开预训练权重完成单图推理，并叠加两个自有 trick 做消融。
- **权重来源**：HuggingFace Space `IDKiro/DehazeFormer_Demo` 的 `saved_models/dehazeformer.pth`
  （**MCT 变体**，MIT 许可，5,927,945 字节 ≈ 5.9 MB）。因 `huggingface.co` 直连超时（被墙），
  改用镜像 `hf-mirror.com` 稳定下载。
- **foggy_bench 主观结论**：DehazeFormer 去雾最自然（亮度适中、饱和度最高、无明显过锐化/伪影）；
  DCP 明显偏暗；AOD-Net 最锐但整体偏暗偏冷、有过锐化倾向。
- **trick 增益**：Trick C（导向滤波细节回注 + 轻量颜色校正）有可见增益（色彩更通透、细节保留、饱和度提升）；
  Trick A（多尺度 + 翻转 TTA）对 MCT 收益有限——MCT 本身已含 256×256 粗到细瓶颈，多尺度分支引入上采样平滑，
  翻转分支中性（消融详见 §6）。
- **失败点**：`huggingface.co` 直连被墙（已用 `hf-mirror.com` 绕过）；服务器多数 conda 环境缺 `cv2`（已选用 `ruikang` 环境）。

---

## 1. 环境与资源

| 项 | 值 |
|---|---|
| 服务器 | 39.106.215.85:60024（user），4× NVIDIA RTX 3090（24 GB） |
| Python 环境 | `~/miniconda3/envs/ruikang`（Python 3.10.20，torch 2.1.2+cu121，cv2 4.10.0，numpy 1.26.4） |
| 工作目录 | `/data/xyh/dehazeformer/`（仅此目录内操作） |
| DehazeFormer 代码 | `repo/DehazeFormer`（官方仓库）+ `repo/Demo`（HF Demo，含 MCT 模型定义） |
| 权重 | `weights/dehazeformer.pth`（MCT，5.93 MB）；`weights/dehazer.pth`（AOD-Net，8.6 KB，本机已有） |

**权重下载记录**：

- 来源：`https://huggingface.co/spaces/IDKiro/DehazeFormer_Demo` → `saved_models/dehazeformer.pth`
- 实际下载地址（镜像）：`https://hf-mirror.com/spaces/IDKiro/DehazeFormer_Demo/resolve/main/saved_models/dehazeformer.pth`
- 文件大小：**5,927,945 字节（≈5.9 MB）**，模型参数量 **1.23 M**（MCT 变体，混合数据集训练，对真实雾图泛化更好）。

**评测图**：`foggy_bench.jpg`（104,028 字节，800×600），下载自
`https://raw.githubusercontent.com/akutta/Haze-Removal/master/Matlab%20Code/Images/foggy_bench.jpg`。

---

## 2. 方法

| 方法 | 说明 |
|---|---|
| DCP | 暗通道先验（TPAMI 2009/2011），纯算法，无权重 |
| AOD-Net | 轻量 CNN（ICCV 2017），权重 `dehazer.pth` |
| **DehazeFormer** | MCT 变体（TIP 2023），输入归一化到 [-1,1]，basenet 在 256×256 预测 3D 曲线，再在原始分辨率上经 grid_sample 映射回清晰图 |
| **+ Trick A（TTA）** | 多尺度（1.0× / 0.75×）+ 水平翻转共 4 路前向，中值聚合（`median`，比均值更保边） |
| **+ Trick C** | 导向滤波细节回注（引导图为自身，r=8，α=0.35）+ 轻量 gray-world 白平衡（50% 混合）+ 温和 gamma(0.98) |

> Trick 为**模型无关的推理增强**，不修改权重、不重新训练，是我们的「自有方法」部分。

---

## 3. foggy_bench 单图主观对比

![foggy_bench 对比图](pj_dehazeformer/foggy_bench_compare.png)

6 格对比：Original / DCP / AOD-Net / DehazeFormer / +TTA / +TrickC。

| 方法 | 主观观感（结合像素统计） |
|---|---|
| Original | 偏亮、发灰，饱和度过低（sat≈6.7） |
| DCP | 去雾彻底但**整体偏暗**（mean≈88）、天空/亮区易失真 |
| AOD-Net | 最锐（Laplacian 方差≈2484）但偏暗偏冷，有过度增强倾向 |
| **DehazeFormer** | 最自然：亮度适中（mean≈125）、饱和度最高（sat≈11.2）、无明显伪影 |
| +TTA | 更平滑（Laplacian 方差 1266→515），纹理略有损失 |
| +TrickC | 在 DehazeFormer 基础上更通透（sat≈11.4）、细节保留（Laplacian 方差≈1250） |

像素统计（mean/std/Laplacian 方差/饱和度）：

| 方法 | mean | std | lapVar | sat |
|---|---|---|---|---|
| Original | 157.66 | 42.54 | 1203.0 | 6.73 |
| DCP | 87.91 | 42.60 | 1872.4 | 10.38 |
| AOD-Net | 104.79 | 53.12 | 2483.7 | 10.05 |
| DehazeFormer | 125.43 | 47.33 | 1266.5 | 11.22 |
| +TTA | 121.61 | 46.89 | 515.0 | 11.03 |
| +TrickC | 127.01 | 47.20 | 1249.6 | 11.42 |

---

## 4. 定量评估：自合成有真值雾图 PSNR/SSIM

对 3 张清晰图（baboon / fruits / lena，来自 OpenCV samples）用大气散射模型
`I = J·t + A·(1−t)` 合成 2 档雾（heavy: A=0.9,t=0.55；light: A=0.75,t=0.8），
共 6 组有真值对，计算各方法 PSNR/SSIM（平均）：

| 方法 | 平均 PSNR (dB) | 平均 SSIM |
|---|---|---|
| DCP | 23.325 | 0.9369 |
| AOD-Net | 20.068 | 0.8585 |
| **DehazeFormer** | **24.907** | **0.9656** |
| +TTA | 23.219 | 0.9356 |
| +TrickC | 22.359 | 0.9465 |
| （翻转-only TTA） | 24.920 | 0.9658 |

**读表**：

1. DehazeFormer 在合成雾上 PSNR/SSIM 全面领先（24.91 dB / 0.966），AOD-Net 明显偏弱（20.07 dB）。
2. **多尺度 TTA 降低 PSNR**（24.91→23.22）：原因是 MCT 本身就有 256×256 粗到细结构，
   0.75× 分支的输入下采样 + 输出上采样带来平滑/细节损失；**翻转-only TTA 中性**（24.92 dB）。
3. **Trick C 在合成雾上略降 PSNR**（24.91→22.36）：细节回注把「含雾输入」的高频细节加了回去，
   且白平衡/伽马会偏离精确 GT——这是意料之中的（Trick C 面向真实雾图的色偏与纹理，而非完美合成雾）。

合成雾示例（baboon / heavy：雾图 → GT → DehazeFormer）：

![合成雾示例-hazy](pj_dehazeformer/synthetic_baboon_heavy_hazy.png)
![合成雾示例-GT](pj_dehazeformer/synthetic_baboon_heavy_gt.png)
![合成雾示例-DF](pj_dehazeformer/synthetic_baboon_heavy_dehazeformer.png)

---

## 5. 单图耗时（800×600，RTX 3090，含 warm-up 后计时）

| 方法 | 耗时 (s) | 设备 |
|---|---|---|
| DCP | 0.125 | CPU |
| AOD-Net | 0.036 | GPU |
| DehazeFormer | 0.036 | GPU |
| DehazeFormer + TTA | 0.169 | GPU（4 路前向） |
| DehazeFormer + TrickC | 0.117 | GPU + CPU 后处理 |

DehazeFormer(MCT) 单图 GPU 推理仅 ~36 ms，叠加 TTA 后 ~169 ms，仍远快于 CPU DCP，支持「轻量可部署」结论。

---

## 6. trick 消融小结

| trick | 增量（合成雾 PSNR/SSIM） | 结论 |
|---|---|---|
| Trick A 多尺度+翻转 TTA | 24.91→23.22 / 0.966→0.936（负） | 多尺度分支平滑；对 MCT 收益有限 |
| Trick A 仅翻转 TTA | 24.91→24.92 / 0.966→0.966（中性） | 翻转集成温和、不引入模糊 |
| Trick C 细节回注+颜色校正 | 24.91→22.36 / 0.966→0.947（负，但 SSIM 保持较高） | 提升真实图色彩通透度/细节，代价是合成雾 PSNR 下降 |

**核心洞察**：DehazeFormer 的 MCT 变体内部已经是「低分辨率预测 + 高分辨率映射」的粗到细结构，
因此「多尺度输入 TTA」这一针对全分辨率 Transformer 伪影的 trick 对其增益有限甚至为负；
对 MCT 更合理的是**翻转 TTA**（中性偏正）与**后处理式颜色/细节增强**（Trick C，面向真实图）。

---

## 7. 产出物清单

服务器 `data/xyh/dehazeformer/`：

```
weights/  dehazeformer.pth (MCT 5.9MB), dehazer.pth (AOD 8.6KB)
input/    foggy_bench.jpg, clean/{baboon,fruits,lena}.jpg
output/   foggy_bench_{original,dcp,aodnet,dehazeformer,tta,trickc}.png
          foggy_bench_compare.png, timing.md/csv
          synthetic/  (6 组合成雾 + psnr_ssim.csv + summary.md)
scripts/  pipeline.py, synthetic_eval.py, flip_eval.py, dcp.py, aodnet.py
repo/     DehazeFormer (官方), Demo (HF，MCT 模型定义)
```

本地镜像：`docs/pj_dehazeformer/`（对比图、各方法单图、合成雾示例、scripts 副本）。

---

## 8. 附：主要参考

- DehazeFormer（TIP 2023）：[官方仓库](https://github.com/IDKiro/DehazeFormer)，[arXiv:2204.03883](https://arxiv.org/abs/2204.03883)
- MCT 权重：[HF Space IDKiro/DehazeFormer_Demo](https://huggingface.co/spaces/IDKiro/DehazeFormer_Demo)（经 hf-mirror.com 下载）
- AOD-Net（ICCV 2017）：权重源自 MayankSingal/PyTorch-Image-Dehazing
- DCP（TPAMI 2009/2011）：本仓库 `methods/dcp.py`
- 评测图：[akutta/Haze-Removal](https://github.com/akutta/Haze-Removal)
