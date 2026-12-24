# 上游推理源码

本目录仅保存权重可公开下载的官方推理代码，许可证随各子目录保留。

| 目录 | 上游项目 | 用途 |
| --- | --- | --- |
| `dehazeformer/` | `IDKiro/DehazeFormer_Demo`（`IDKiro/DehazeFormer` 的 MCT 官方 Demo） | DehazeFormer-MCT 网络 |
| `ipc_dehaze/` | `Jiayi-Fu/IPC-Dehaze` | predictor/critic 与 VQGAN 解码 |
| `hazeflow/` | `cloor/HazeFlow` | HazeFlow 网络、配置与 EMA |

仓库内 `src/methods/dehazeformer.py`、`src/methods/ipc_dehaze.py` 和 `src/methods/hazeflow.py`
负责设备兼容、权重加载、原图预处理与原生分辨率输出。
