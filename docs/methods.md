# 方法说明

本仓库只保留作业要写进报告的方法。全部实现使用 Python。输入是一张或一批有雾图像，输出是去雾后的图像。

## 1. 作业 baseline：传统增强

代码：`methods/baseline.py`  
入口：`python batch_dehaze.py --input data/input --output data/output --method clahe`

这些方法来自助教给出的参考代码，作用是提高对比度或做颜色/亮度变换。它们可以减弱“发灰”的观感，但没有显式估计雾的浓度，因此通常去不掉背景雾。报告里把它们作为对照，而不是主方法。

| 方法 | 命令参数 | 做法 | 报告中的定位 |
| --- | --- | --- | --- |
| 直方图均衡 | `hist` | 对 B、G、R 三个通道分别做全局直方图均衡 | 传统增强对照 |
| 拉普拉斯锐化 | `laplacian` | 用拉普拉斯核增强边缘 | 传统增强对照 |
| 对数变换 | `log` | 压缩高亮、拉伸暗部后归一化 | 传统增强对照 |
| 伽马变换 | `gamma` | 按 `gamma=2` 做幂次变换 | 传统增强对照 |
| CLAHE | `clahe` | 分块自适应直方图均衡，限制对比度 | 传统增强对照 |
| SSR | `ssr` | 单尺度 Retinex | 传统增强对照 |
| MSR | `msr` | 多尺度 Retinex，尺度为 15、101、301 | 传统增强对照 |

## 2. 机器学习方法：暗通道先验 DCP

代码：`methods/dcp.py`  
入口：`python batch_dehaze.py --input data/input --output data/output --method dcp`

DCP 是本作业的机器学习主方法。它不训练网络，而是利用雾天图像的统计先验和大气散射模型恢复清晰图像。

大气散射模型为：

```text
I(x) = J(x) t(x) + A (1 - t(x))
```

其中 `I` 是有雾图像，`J` 是要恢复的清晰图像，`A` 是大气光，`t` 是透射率。透射率越小，该位置的雾越浓。

实现步骤：

1. 计算暗通道。对每个像素取 RGB 最小值，再在 15×15 窗口内做最小值滤波。无雾图像的暗通道通常接近 0，有雾时暗通道升高。
2. 估计大气光 `A`。取暗通道最亮的 0.1% 像素，再在原图对应位置求平均颜色。
3. 估计透射率。`t(x) = 1 - 0.95 * dark(I / A)`。系数 0.95 保留少量雾，避免画面过于生硬。
4. 用导向滤波细化透射率，使边缘处的透射率跟着原图结构变化。
5. 按散射模型反解 `J`，并把透射率下限设为 0.1，防止除以过小的数后噪声被放大。

DCP 的优点是去雾明显，`foggy_bench.jpg` 上背景雾会大幅下降。局限是结果常常偏暗，天空和白色物体容易被过度处理，颜色也可能过饱和。

## 3. 优化后的机器学习方法：DCP-Opt

代码：`methods/dcp_opt.py`  
入口：`python batch_dehaze.py --input data/input --output data/output --method dcp_opt`  
对比脚本：`python experiments/compare_dcp_opt.py`

DCP-Opt 仍然使用暗通道和大气散射模型，因此属于同一类机器学习先验方法。它针对原始 DCP 在本组真实雾图上的失败点做了修正：

1. **大气光更稳。** 同时计算四叉树搜索得到的大气光和原始 DCP 大气光，取二者平均，并限制大气光不能过暗。四叉树按“暗通道均值减去一半标准差”选择区域，减少把近处白色物体误当成大气光。
2. **大图加速。** 导向滤波在最长边超过 900 像素时先缩小图像估计系数，再放大回原尺寸。`foggyHouse.jpg` 这类大图可以在约 1 秒内完成。
3. **亮度回拉。** 去雾后如果整体比原图暗，就在 Lab 亮度通道补回一部分亮度；原图很亮、去雾后掉得很多的区域再局部补一点。这样可以减轻 DCP 的整体压暗。
4. **颜色约束。** 如果去雾后平均饱和度超过原图的 1.25 倍，就把饱和度按比例压回。色度通道再做轻微平滑，减少色块。
5. **浓白雾降噪。** 当图像很亮且暗通道很高时，提高透射率下限，并对结果做轻度彩色降噪，减轻 `fishers.jpg` 这类图的噪声放大。

16 张有雾图上的平均结果：

| 方法 | 平均暗通道雾浓度 | 平均亮度 | 平均饱和度 |
| --- | ---: | ---: | ---: |
| 原图 | 0.373 | 128.0 | — |
| 原始 DCP | 0.131 | 75.1 | 83.8 |
| DCP-Opt | 0.228 | 97.2 | 53.5 |

暗通道均值会随亮度升高而变大，所以它适合观察“是否仍发白发雾”，但不能单独代表去雾强弱。报告应以对比图为主，指标为辅。原始 DCP 去雾更狠，DCP-Opt 更亮、颜色更稳。浓雾图上 DCP-Opt 仍可能留下比原始 DCP 更多的雾。

详细对比图在 `data/output/dcp_opt_compare/strips/`。

## 4. 深度学习方法

加分项要求把深度学习方法和机器学习方法对比。本仓库保留四条已经跑通、并且有真实雾图结果的深度学习路线。

### 4.1 AOD-Net

代码：`methods/aodnet.py`  
权重：`weights/dehazer.pth`  
入口：`python batch_dehaze.py --input data/input --output data/output --method aodnet`

AOD-Net 是轻量卷积神经网络。它不分别估计透射率和大气光，而是直接学习一个中间量 `K`，再由

```text
J(x) = K(x) I(x) - K(x) + 1
```

得到去雾结果。本仓库加载公开预训练权重，可在 CPU 上推理。它是最早接入、也最容易复现的深度学习对照。

### 4.2 DehazeFormer

结果与说明：`docs/pj_dehazeformer_report.md`、`docs/pj_dehazeformer/`  
脚本备份：`docs/pj_dehazeformer/scripts/`

DehazeFormer 是基于 Transformer 的去雾网络。实验使用公开的 MCT 预训练权重，在真实雾图上做 training-free 推理，也就是直接使用作者已经训练好的权重，我们自己不再训练。它在 `foggy_bench.jpg` 上通常比 DCP 更自然，亮度更稳。报告把它作为中期深度学习对照。

### 4.3 IPC-Dehaze

结果与说明：`docs/pj_ipc_report.md`、`docs/pj_ipc/`  
相关脚本：`experiments/ipc_dehaze/`

IPC-Dehaze 是 CVPR 2025 方法。实验加载官方 `predictor.pth` 和 `critic.pth`，在 16 张真实雾图上完成推理。它的颜色和锐度通常较好，亮度接近原图；在部分浓雾图上去雾不够彻底。仓库保留对比图和指标，权重体积较大，不放入 GitHub。

### 4.4 HazeFlow

结果与说明：`docs/pj_hazeflow_report.md`、`docs/pj_hazeflow/`  
相关脚本：`experiments/hazeflow/run_hazeflow.py`

HazeFlow 是 ICCV 2025 方法。实验使用官方单步推理权重，在 16 张真实雾图上完成推理。它的去雾力度通常强于 DehazeFormer，但部分图像会偏暗或偏色。仓库同样只保留结果图、指标和运行脚本，不上传大权重。

## 5. 报告里怎样比较

建议按同一批 16 张有雾图比较：

1. 原图
2. 传统增强，至少放 CLAHE 或 MSR
3. 机器学习：DCP 与 DCP-Opt
4. 深度学习：AOD-Net、DehazeFormer、IPC-Dehaze、HazeFlow

比较时同时看三件事：背景雾是否去掉，前景颜色和亮度是否自然，天空或白色区域有没有被拉坏。机器学习方法的优点是不用训练、过程可解释；深度学习方法在自然度和细节上通常更好，但依赖预训练权重和计算环境。

## 6. 复现命令

```bash
pip install -r requirements.txt
python download_assets.py
python compare_demo.py --image data/input/foggy_bench.jpg
python batch_dehaze.py --input data/input --output data/output --method compare_core
python batch_dehaze.py --input data/input --output data/output --method dcp_opt
python experiments/compare_dcp_opt.py
```

`data/input/` 已放入 16 张有雾测试图。`pikachu.png` 不是雾图，不作为去雾评测样本。
