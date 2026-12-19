# 优化暗通道去雾（机器学习先验方法）

## 方法说明

原暗通道先验（DCP）能明显去掉雾气，但在这 16 张有雾图上经常出现三类问题：整体偏暗、天空被拉脏、颜色过饱和。`DCP-Opt` 仍属于无训练的机器学习先验方法，核心仍是大气散射模型和暗通道，同时做了四处修正：

1. 用四叉树搜索和原 DCP 大气光融合，降低近处亮物体干扰大气光估计。
2. 大图导向滤波先降采样再放大，避免高分辨率图过慢。
3. 去雾后按 Lab 亮度做温和回拉，减少 DCP 的整体压暗。
4. 限制饱和度增益，并平滑色度通道，减轻色偏和噪声。

## 实验设置

- 输入：`experiments/ipc_dehaze/images/` 中 16 张有雾图，跳过无雾的 `pikachu.png`
- 对比：原图、原始 DCP、优化 DCP
- 输出：`data/output/dcp_opt_compare/`
- 指标：平均亮度、暗通道雾浓度、饱和度、拉普拉斯清晰度

暗通道均值会随整体变亮而升高，因此它适合看“是否还发白发雾”，但不能单独当作去雾强弱。最终判断以 16 张对比图为准。

## 16 张图平均结果

| 方法 | 平均雾浓度 | 平均亮度 | 平均饱和度 |
| --- | ---: | ---: | ---: |
| 原图 | 0.373 | 128.0 | - |
| 原始 DCP | 0.131 | 75.1 | 83.8 |
| DCP-Opt | 0.228 | 97.2 | 53.5 |

原始 DCP 去雾更狠，但平均亮度从 128 掉到 75，多张图明显发暗、发艳。DCP-Opt 的雾浓度从 0.373 降到 0.228，同时亮度保持在 97 左右，饱和度也明显低于原始 DCP。

## 代表性观察

- `foggy_bench.jpg`：远景雾气被去掉，颜色比原始 DCP 更接近真实草地和树干。
- `Haze.jpg`、`foggyHouse.jpg`：楼体更清楚，同时避免原始 DCP 那种整体发暗。
- `marin-headlands-bridge.jpg`、`foggy_oaks.jpg`：天空和大面积亮区更稳定，没有被拉成脏蓝色。
- `foggy_morning_bills.jpg`、`trees.png`：原始 DCP 的色偏被压住。
- `Foggy_Day_in_Brussels_by_BenHeine.jpg`：原始 DCP 几乎压成黑夜，优化结果仍能看清人物和街道。
- `fishers.jpg`：浓白雾里噪声比原始 DCP 少，但残留雾气也更多。

## 仍然存在的限制

- 浓雾、大面积天空或逆光时，去雾强度仍弱于原始 DCP。
- 它改进的是先验估计和后处理，没有使用训练数据。
- `pikachu.png` 本身不是有雾图，未纳入测试。

## 运行方式

```bash
python batch_dehaze.py --input experiments/ipc_dehaze/images --output data/output --method dcp_opt
python experiments/compare_dcp_opt.py
```
