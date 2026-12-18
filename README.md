# 作业十三：图像去雾

用 Python 实现图像去雾的初步完整方案，包含：

- **传统 / 机器学习向**：作业 baseline 增强方法 + **暗通道先验（DCP）**
- **深度学习**：**AOD-Net** 预训练推理（CPU 可跑）
- **批量处理**与多方法对比可视化

评测样例使用 [foggy_bench.jpg](https://github.com/akutta/Haze-Removal/blob/master/Matlab%20Code/Images/foggy_bench.jpg)。

---

## 环境

- Python 3.10+（已在 3.13 验证）
- 依赖见 `requirements.txt`

```bash
pip install -r requirements.txt
```

若 PyTorch / OpenCV 下载较慢，可用国内镜像，例如：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 快速开始

```bash
# 1. 下载评测图与 AOD-Net 权重（若仓库里已有可跳过）
python download_assets.py

# 2. 生成核心方法对比图（CLAHE / MSR / DCP / AOD-Net）
python compare_demo.py --image data/input/foggy_bench.jpg

# 3. 批量去雾
python batch_dehaze.py --input data/input --output data/output --method compare_core
```

对比图默认输出：`data/output/compare_core.png`  
各方法单独结果：`data/output/<method>/`

---

## 方法说明

| 方法 | 类型 | 说明 | 命令参数 |
|------|------|------|----------|
| hist / laplacian / log / gamma | 传统增强 | 作业 baseline | `--method hist` 等 |
| CLAHE | 传统增强 | 局部自适应直方图均衡 | `clahe` |
| SSR / MSR | Retinex | 单尺度 / 多尺度 Retinex | `ssr` / `msr` |
| **DCP** | 物理模型（ML 向主推） | 暗通道先验 + 导向滤波 | `dcp` |
| **AOD-Net** | 深度学习 | 轻量端到端去雾网络 | `aodnet` |

### 推荐用法

- **交作业主线**：以 **DCP** 为主，CLAHE / MSR 作 baseline 对照  
- **加分项**：AOD-Net 与 DCP 同图对比，写入技术报告  

### 批量参数示例

```bash
# 只跑 DCP
python batch_dehaze.py --input data/input --output data/output --method dcp

# 核心对比四方法
python batch_dehaze.py --input data/input --output data/output --method compare_core

# 全部方法（含作业 baseline）
python batch_dehaze.py --input data/input --output data/output --method all

# 单张图
python batch_dehaze.py --input data/input/foggy_bench.jpg --method aodnet
```

`--input` 可以是单张图片或目录（会递归收集常见图片后缀）。

---

## 目录结构

```text
.
├── methods/
│   ├── baseline.py      # 作业 baseline：hist / lap / log / gamma / CLAHE / SSR / MSR
│   ├── dcp.py           # 暗通道先验去雾
│   └── aodnet.py        # AOD-Net 定义与推理
├── batch_dehaze.py      # 批量去雾入口
├── compare_demo.py      # 多方法对比可视化
├── download_assets.py   # 下载评测图与预训练权重
├── requirements.txt
├── weights/
│   └── dehazer.pth      # AOD-Net 公开预训练权重（约 8KB）
├── data/
│   ├── input/           # 有雾原图
│   └── output/          # 去雾结果与对比图
└── 作业十三_图像去雾_项目总结.md   # 作业要求原文整理
```

---

## 初步结果（foggy_bench）

在官方样例上的主观观感（以 `compare_demo.py` 为准）：

| 方法 | 观感 |
|------|------|
| CLAHE | 对比度提升，背景雾仍较明显 |
| MSR | 易偏色，不宜单独作为主推 |
| DCP | 背景雾减弱明显，整体可能略暗 |
| AOD-Net | 雾明显减弱，色调相对更自然；当前 CPU 可推理 |

示例对比图见：`data/output/compare_core.png`。

---

## 作业要求对应关系

| 评分点 | 本仓库对应 |
|--------|------------|
| Python 实现 | 全部代码为 Python |
| 批量去雾 | `batch_dehaze.py` |
| 去雾效果 | 主推 DCP，对照 baseline |
| 加分：ML vs DL | DCP vs AOD-Net + `compare_demo.py` |
| 评测图背景雾 | `foggy_bench.jpg` 已纳入 `data/input/` |

作业原文见：`作业十三_图像去雾_项目总结.md`。

---

## 说明与后续

- AOD-Net 结构参考公开实现，权重来自 [MayankSingal/PyTorch-Image-Dehazing](https://github.com/MayankSingal/PyTorch-Image-Dehazing) 的 `snapshots/dehazer.pth`。  
- 本仓库为**初步完整实现**，后续可补充：自采雾图、定量指标（PSNR/SSIM 等，需有真值）、技术报告中的系统对比。  
- `plt` 显示时请使用 RGB；OpenCV 读写为 BGR，脚本内已处理。

---

## License

仅供课程作业学习使用。第三方权重与评测图像版权归原作者所有。
