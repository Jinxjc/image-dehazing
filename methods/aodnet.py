"""AOD-Net 深度学习去雾（轻量，CPU 可推理）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False
    torch = None  # type: ignore
    nn = None  # type: ignore


if TORCH_AVAILABLE:

    class AODnet(nn.Module):
        """AOD-Net: All-in-One Dehazing Network (ICCV 2017)。"""

        def __init__(self) -> None:
            super().__init__()
            self.relu = nn.ReLU(inplace=True)
            self.e_conv1 = nn.Conv2d(3, 3, 1, 1, 0, bias=True)
            self.e_conv2 = nn.Conv2d(3, 3, 3, 1, 1, bias=True)
            self.e_conv3 = nn.Conv2d(6, 3, 5, 1, 2, bias=True)
            self.e_conv4 = nn.Conv2d(6, 3, 7, 1, 3, bias=True)
            self.e_conv5 = nn.Conv2d(12, 3, 3, 1, 1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.relu(self.e_conv1(x))
            x2 = self.relu(self.e_conv2(x1))
            x3 = self.relu(self.e_conv3(torch.cat((x1, x2), 1)))
            x4 = self.relu(self.e_conv4(torch.cat((x2, x3), 1)))
            x5 = self.relu(self.e_conv5(torch.cat((x1, x2, x3, x4), 1)))
            return self.relu((x5 * x) - x5 + 1)


DEFAULT_WEIGHT_URL = (
    "https://raw.githubusercontent.com/MayankSingal/PyTorch-Image-Dehazing/"
    "master/snapshots/dehazer.pth"
)


def ensure_weights(weight_path: Path) -> Path:
    """若本地无权重则下载公开预训练模型（约 8KB）。"""
    weight_path = Path(weight_path)
    if weight_path.is_file():
        return weight_path
    weight_path.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request

    print(f"Downloading AOD-Net weights -> {weight_path}")
    urllib.request.urlretrieve(DEFAULT_WEIGHT_URL, weight_path)
    return weight_path


def load_aodnet(weight_path: str | Path, device: str | None = None):
    if not TORCH_AVAILABLE:
        raise ImportError("未安装 torch，无法运行深度学习去雾。请: pip install torch")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AODnet().to(device)
    path = ensure_weights(Path(weight_path))
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # 兼容 DataParallel 前缀
    if isinstance(state, dict):
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
    else:
        model = state
        if hasattr(model, "to"):
            model = model.to(device)
    model.eval()
    return model, device


def aodnet_dehaze(
    image_bgr: np.ndarray,
    weight_path: str | Path = "weights/dehazer.pth",
    model=None,
    device: str | None = None,
) -> np.ndarray:
    """
    AOD-Net 去雾。
    image_bgr: uint8 BGR
    返回: uint8 BGR
    """
    if not TORCH_AVAILABLE:
        raise ImportError("未安装 torch，无法运行深度学习去雾。请: pip install torch")

    if model is None:
        model, device = load_aodnet(weight_path, device)
    else:
        device = device or next(model.parameters()).device

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor).clamp(0.0, 1.0).squeeze(0).cpu().permute(1, 2, 0).numpy()
    out_bgr = cv2.cvtColor((out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return out_bgr
