# 推理权重

下列权重用于仓库内三个深度模型的原生分辨率推理，来源均为论文作者公开发布：

| 文件 | 用途 | 来源 | SHA-256 |
| --- | --- | --- | --- |
| `dehazeformer_mct.pth` | DehazeFormer-MCT 混合数据模型 | 作者官方 Demo：`IDKiro/DehazeFormer_Demo` | `225ce2d00d1cd8f0a7aabf5dc09f020ee34636cc942aa8b1a87496506224e304` |
| `ipc_predictor.pth` | IPC-Dehaze predictor（含 VQGAN/codebook） | `Jiayi-Fu/IPC-Dehaze` 官方 Google Drive | `eb6019e01f28c6de2c0c1bc5ece283d9aa730c839cf274091d4d45d376717c53` |
| `ipc_critic.pth` | IPC-Dehaze critic | `Jiayi-Fu/IPC-Dehaze` 官方 Google Drive | `321e98ad60fe1e7ced27904ba81d1cfe4dbe31a334d22b678dfae6f3be0c96d6` |
| `hazeflow.pth` | HazeFlow 官方单步模型 | `cloor/HazeFlow` README 中的官方 Google Drive | `c9cbc3cf5bff8a2fbcfcb04cc4a2e26c0f412d34b3c9161b51ff7bf711e5ca68` |

`dehazer.pth` 是 AOD-Net 权重。Checkpoint 的加载结构和设备兼容处理分别位于
`src/methods/dehazeformer.py`、`src/methods/ipc_dehaze.py` 与 `src/methods/hazeflow.py`。
