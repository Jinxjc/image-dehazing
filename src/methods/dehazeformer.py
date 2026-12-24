"""DehazeFormer-MCT 原生分辨率推理。

实现来自作者公开的 Hugging Face Demo，参数使用官方混合数据 MCT 权重。
MCT 先预测曲线参数，再对整张输入执行逐像素曲线映射，因此输出保持原图宽高。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = ROOT / "src" / "third_party" / "dehazeformer" / "dehazeformer.py"
DEFAULT_WEIGHT_PATH = ROOT / "weights" / "dehazeformer_mct.pth"


def _load_mct_class():
    spec = importlib.util.spec_from_file_location("aura_dehazeformer_mct", MODEL_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 DehazeFormer 源码: {MODEL_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MCT


def load_dehazeformer(
    weight_path: str | Path = DEFAULT_WEIGHT_PATH,
    device: str | None = None,
):
    """加载 DehazeFormer-MCT，返回 ``(model, device)``。"""
    path = Path(weight_path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 DehazeFormer 权重: {path}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mct_class = _load_mct_class()

    def _get_coord(self, image: torch.Tensor):
        batch, _, height, width = image.size()
        axis_h = torch.linspace(-1.0, 1.0, height, device=image.device)
        axis_w = torch.linspace(-1.0, 1.0, width, device=image.device)
        coord_h, coord_w = torch.meshgrid(axis_h, axis_w, indexing="ij")
        coord_h = coord_h.reshape(1, 1, height, width).repeat(batch, 1, 1, 1)
        coord_w = coord_w.reshape(1, 1, height, width).repeat(batch, 1, 1, 1)
        return coord_w.detach(), coord_h.detach()

    # 官方 Demo 的坐标网格创建在 CPU 上；这里显式跟随输入设备以支持 CUDA。
    mct_class.get_coord = _get_coord
    model = mct_class().to(device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, torch.device(device)


def dehazeformer_dehaze(
    image_bgr: np.ndarray,
    weight_path: str | Path = DEFAULT_WEIGHT_PATH,
    model=None,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """对 uint8 BGR 图像执行 DehazeFormer-MCT，返回同尺寸 uint8 BGR。"""
    if model is None:
        model, device = load_dehazeformer(weight_path, device)
    else:
        device = torch.device(device or next(model.parameters()).device)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
    with torch.no_grad():
        output = model(tensor).clamp(-1.0, 1.0).squeeze(0).cpu().permute(1, 2, 0).numpy()
    output = np.clip(output * 0.5 + 0.5, 0.0, 1.0)
    return cv2.cvtColor((output * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
