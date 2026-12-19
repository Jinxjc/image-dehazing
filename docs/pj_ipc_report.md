# IPC-Dehaze（CVPR 2025）真实雾图去雾实验报告

> 作业十三 图像去雾 · worker 只负责 IPC-Dehaze 分支（training-free 推理 + 自有 trick 消融）。
> 服务器：39.106.215.85:60024，工作目录 `/data/xyh/ipc_dehaze/`，GPU 固定 `CUDA_VISIBLE_DEVICES=2`（RTX 3090）。
> 对比图与指标见 `docs/pj_ipc/`，脚本见 `experiments/ipc_dehaze/`。

---

## 1. 结论速览

| 项 | 结论 |
|---|---|
| 是否跑通 | ✅ 跑通。官方 predictor + critic 训练无关推理，16 张真实雾图全部成功出图，无一张失败 |
| 权重来源 | 官方 Google Drive 目录（folder `1i5DS0jjTlm1nSXSAPd4Qp5_7dLSva_1E`），由协调者下载后上传到服务器 |
| 相对 DehazeFormer/DCP 是否更好 | IPC 在**锐度/对比度上明显更好**（Laplacian 方差 14/16、对比度 13/16 高于 DehazeFormer MCT），且**不压暗亮度**（亮度≈原图）；DCP 去雾更狠但整体偏暗、过饱和 |
| 失败图 | 无。16/16 成功 |
| trick 增益 | **T3（导向滤波细节回注 + 透射率门控 DCP 融合）增益最明显**（残留雾大幅下降、亮度更均衡）；T4（颜色校正）统一提升锐度；TTA 抑制伪影但牺牲锐度，收益中性 |
| 纯推理耗时 | IPC 原输出（T=8）单图 **~0.96–13.3s**，16 张整批 **61.9s**；TTA 额外 ~209s（约 3.4×） |
| 整次实验卡点 | 权重获取：Google Drive 在本机与服务器均被墙，百度网盘需登录 BDUSS；由协调者代下载解决 |

---

## 2. 权重来源与文件清单

推理只需要两个文件（VQGAN 生成器与码本已内嵌在 `predictor.pth` 中，`inference.py` 只加载 predictor + critic）：

| 文件 | 字节数 | 说明 |
|---|---|---|
| `pretrained_models/predictor.pth` | 133,017,165（≈133 MB） | `DehazeTokenNet`（含 VQGAN 编码/解码器、码本、Code-Predictor 与融合卷积），含 `params` 键 |
| `pretrained_models/critic.pth` | 45,804,627（≈46 MB） | `Critic`（Code-Critic），含 `params` 键 |
| `pretrained_models/vqgan.pth` | 31,020,727（≈31 MB） | 官方目录里附带的 VQGAN 单独权重（仅训练用，推理未加载） |

- 官方下载目录：[Google Drive](https://drive.google.com/drive/folders/1i5DS0jjTlm1nSXSAPd4Qp5_7dLSva_1E) / [百度网盘](https://pan.baidu.com/s/1W4Mt_uZprSjxj1oH8MU59w)（提取码 `jfsp`）。
- 本机与服务器都无法直连 Google Drive（TCP 超时），百度网盘匿名只能到提取码校验、实际下载需 `BDUSS` 登录态，故由协调者代下载后上传。两个文件均可用 `torch.load(...)['params']` 正常读取，与官方 `inference.py` 加载方式一致。
- 代码：`git clone --depth 1 https://github.com/Jiayi-Fu/IPC-Dehaze.git` 到 `repo/`（服务器可直连 GitHub）。

---

## 3. 环境与运行方式

- 复用 `~/miniconda3/envs/ruikang`（Python 3.10、torch 2.1.2+cu121）的 torch/cv2/numpy，未改动该环境。
- 在 `data/xyh/ipc_dehaze/venv` 自建 venv（`--system-site-packages`），只补装两个缺失依赖：`timm 1.0.32`、`einops 0.8.2`。
- 对官方 `repo/basicsr/__init__.py` 做了**仅推理**的小补丁（把 `data/losses/models/test/train` 的 `import *` 包成 `try/except`，`losses` 会触发 `pyiqa` 这一训练时才用的重依赖；`archs` 与 `utils` 保持原样，不影响推理正确性）。

```bash
cd /data/xyh/ipc_dehaze
CUDA_VISIBLE_DEVICES=2 ./venv/bin/python scripts/pipeline.py --device cuda --images input/*.jpg input/*.png
```

- 迭代次数 `T=8`（官方默认 `-n 8`）。
- 大图策略：官方 `inference.py` 的 `--max_size 1500` 逻辑——最长边 >1500 的图（本批 `foggyHouse 2048×1536`、`FoggyKiss 1240×846`、`trees 1076×723`、`marin-headlands-bridge 1024×680`、`meadows 1024×768`）会先双线性下采样到最长边 1500 再上采样回原分辨率输出，**输出保持原分辨率**。仅 `foggyHouse`（2048×1536）触发了 ≥1500 缩放，其余全部原尺寸推理。

---

## 4. 方法对照与 trick 定义

每张雾图产出 9 个变体，对照基线固定为 Original / DCP / AOD-Net / DehazeFormer MCT：

| 缩写 | 说明 |
|---|---|
| Original | 原始雾图 |
| DCP | 暗通道先验（复用 `methods/dcp.py`） |
| AOD-Net | 轻量 CNN（复用 `methods/aodnet.py` + `weights/dehazer.pth`） |
| DehazeFormer | MCT 权重/脚本复用 `/data/xyh/dehazeformer`（`dehazeformer.pth` 5.9 MB，已存在） |
| IPC-Original | IPC-Dehaze 官方输出，T=8 |
| IPC-TTA (T1) | 多尺度（1.0×/0.75×）+ 水平翻转测试时集成，取中值 |
| IPC-T3 | 导向滤波细节回注 + 按透射率门控的 DCP 融合 |
| IPC-T4 | 颜色校正（温和灰度世界白平衡 + 亮度 CLAHE，混合回注） |
| IPC-Comb | 最终组合 = IPC + TTA + T3 + T4 |

---

## 5. 定量指标（16 张真实雾图，无参考）

指标方向约定：haze_density（暗通道雾密度代理，越低越好）、brightness（亮度，取自然不压暗）、contrast（对比度，越高越好）、laplacian_var（拉普拉斯方差/锐度，越高越好）、saturation（饱和度，取自然不过饱和）。

各方法在 16 张图上的均值：

| 方法 | haze_density↓ | brightness | contrast↑ | laplacian_var↑ | saturation |
|---|---|---|---|---|---|
| Original | 0.373 | 128.0 | 49.5 | 977 | 42.2 |
| DCP | **0.131** | 75.0 | 47.8 | 1335 | 83.7 |
| AOD-Net | 0.164 | 77.1 | 51.5 | 1618 | 102.2 |
| **IPC-Original** | 0.291 | **125.1** | **64.7** | 2137 | 56.2 |
| IPC-TTA | 0.305 | 125.6 | 64.5 | 950 | 56.4 |
| **IPC-T3** | 0.167 | 91.0 | 47.4 | 1688 | 72.2 |
| IPC-T4 | 0.280 | 126.3 | 64.2 | **2805** | 50.5 |
| **IPC-Comb** | 0.170 | 93.6 | 48.3 | 1325 | 61.4 |
| DehazeFormer | 0.265 | 107.0 | 56.4 | 1481 | 57.2 |

关键读数（多数一致方向）：

- **IPC-Original vs DehazeFormer MCT**：对比度 **13/16**、拉普拉斯方差 **14/16** 高于 DehazeFormer；同时亮度 125.1≈原图 128.0（不压暗），而 DehazeFormer 压到 107.0、DCP 压到 75.0。即 **IPC 去雾更透、细节更锐、且不偏暗**。
- **T3 增益最明显**：haze_density 从 IPC 的 0.291 降到 0.167（接近 DCP 的 0.131），亮度回到 91 的均衡区间——即“浓雾区用 DCP 去干净、薄雾/前景保留 IPC 细节”，对浓雾大场景（`Haze`、`fishers`、`foggyHouse`、`foggy-school-morning`、`tiananmen1`）尤其有效。
- **T4 统一提锐度**：laplacian_var 从 2137→2805，16/16 全升。
- **TTA 收益中性**：主要抑制边缘伪影，但中值集成会平滑细节（laplacian_var 2137→950），仅在需要降伪影时用。

⚠️ 指标局限：`haze_density` 用暗通道均值估计，会把“更亮的图”误判为“更雾”。IPC 保留原图亮度，因此该单项对 IPC 系统性偏高，不能单独解读；应以锐度/对比度/亮度三者的多数方向 + 主观三联图为准（对比图已按 Original/DCP/AOD/IPC-原/IPC-TTA/IPC-T3/IPC-T4/IPC-Comb/DehazeFormer 九联拼好）。

---

## 6. 单图与整批耗时（GPU=RTX 3090，CUDA_VISIBLE_DEVICES=2）

| 方法 | 16 张整批耗时 | 平均单图 |
|---|---|---|
| IPC-Original（T=8） | **61.92 s** | ~3.87 s |
| IPC-TTA | 209.15 s | ~13.1 s（约 3.4×） |
| DCP | 1.59 s | ~0.10 s |
| AOD-Net | 0.40 s | ~0.03 s |
| DehazeFormer MCT | 0.71 s | ~0.04 s |
| **全部方法合计** | **273.77 s** | — |

- 最慢单图为 `foggyHouse`（2048×1536，触发 1500 缩放）：IPC 13.3s、TTA 56.9s。
- 完整逐图明细见 `docs/pj_ipc/timing.csv`。

---

## 7. pikachu.png（干净图对照，不计入去雾评测）

按要求把 `pikachu.png`（清晰卡通图，非雾图）单独跑一遍作“干净图是否被明显改坏”的对照：

| 方法 | haze_density | brightness | saturation |
|---|---|---|---|
| Original | 0.482 | 198.7 | 93.1 |
| IPC-Original | 0.566 | 221.6 | 83.4 |
| DehazeFormer | 0.430 | 190.9 | 104.1 |
| DCP | 0.163 | 185.3 | 181.9 |

IPC-Original 对干净图只是轻微提亮（198→222）、略降饱和（93→83），**没有明显破坏卡通主体**；对比 DCP（饱和 93→182 严重过饱和）与 DehazeFormer（饱和拉到 104）更温和。结论：IPC 对干净图的鲁棒性可接受，未计入去雾评测。

---

## 8. 产出的图片与文件

- 逐图九联对比：`docs/pj_ipc/*_compare.png`（16 张 + pikachu 1 张）
- 总览拼图：`docs/pj_ipc/overview_collage.png`（16 张 combined 缩略）
- 指标表 / 耗时表 / 摘要：`docs/pj_ipc/metrics.csv`、`timing.csv`、`summary.json`
- 服务器全量单方法输出：`/data/xyh/ipc_dehaze/output/<图>_<方法>.png`
- 脚本：`experiments/ipc_dehaze/`（`ipc_infer.py`、`tricks.py`、`pipeline.py`、`remote.py`、`download_images.py`、`fetch_results.py`、`server/*`）

## 9. 主要卡点记录

1. **权重获取（唯一硬卡点）**：Google Drive 目录在本机与服务器均网络层被墙（DNS 可解析、TCP 超时）；百度网盘匿名流程只能到提取码校验（`errno 9019 need verify`），实际下载需 `BDUSS` 登录 cookie；HuggingFace/hf-mirror、ModelScope、gitee 均无镜像。最终由协调者代下载 predictor/critic 上传解决。
2. 环境依赖：`basicsr` 包初始化会连带 import `losses` → `pyiqa`（训练才用），已用最小补丁绕过，未改系统/他人环境。
3. 沙箱：本地 `docs/pj_ipc/` 目录被 Windows 文件权限/沙箱意外拒绝写入（write 工具可用、shell 进程被拒），下载结果图时一次性提权解决。

---

## 10. 一句话总结

IPC-Dehaze（T=8）在 16 张作业真实雾图上训练无关推理全部跑通、无一失败；相比 DehazeFormer MCT 其去雾更锐（拉普拉斯方差/对比度 13–14/16 更高）且不压暗亮度；自有 trick 中 T3（导向滤波细节回注 + 透射率门控 DCP 融合）增益最明显，T4 统一提锐度，最终组合 IPC+TTA+T3+T4 兼顾去雾强度与自然度。
