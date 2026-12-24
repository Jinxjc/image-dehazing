"""HazeFlow 官方单步权重的真实雾图推理封装。"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "src" / "third_party" / "hazeflow"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))
DEFAULT_WEIGHT_PATH = ROOT / "weights" / "hazeflow.pth"


def _install_op_stub() -> None:
    """HazeFlow 推理不启用 fused FIR CUDA 算子；为纯 PyTorch 路径提供导入桩。"""
    if "op" in sys.modules:
        return
    stub = types.ModuleType("op")

    def fused_leaky_relu(input_tensor, bias, negative_slope=0.2, scale=2**0.5):
        shape = [1] * (input_tensor.ndim - bias.ndim - 1)
        return F.leaky_relu(input_tensor + bias.view(1, bias.shape[0], *shape), negative_slope) * scale

    class FusedLeakyReLU(torch.nn.Module):
        def __init__(self, channel, negative_slope=0.2, scale=2**0.5):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(channel))
            self.negative_slope = negative_slope
            self.scale = scale

        def forward(self, input_tensor):
            return fused_leaky_relu(input_tensor, self.bias, self.negative_slope, self.scale)

    def upfirdn2d(input_tensor, kernel, up=1, down=1, pad=(0, 0)):
        output = input_tensor
        if len(pad) == 2:
            pad = (pad[0], pad[1], pad[0], pad[1])
        if up > 1:
            output = output.reshape(output.shape[0], output.shape[1], output.shape[2], 1, output.shape[3], 1)
            output = F.pad(output, [0, up - 1, 0, 0, 0, up - 1])
            output = output.reshape(output.shape[0], output.shape[1], output.shape[2] * up, output.shape[3] * up)
        output = F.pad(output, [pad[0], pad[1], pad[2], pad[3]])
        kernel = kernel.to(input_tensor.dtype)
        if kernel.ndim == 1:
            kernel = torch.outer(kernel, kernel)
        output = F.conv2d(
            output,
            kernel[None, None].expand(output.shape[1], -1, -1, -1),
            groups=output.shape[1],
        )
        return output[:, :, ::down, ::down] if down > 1 else output

    stub.fused_leaky_relu = fused_leaky_relu
    stub.FusedLeakyReLU = FusedLeakyReLU
    stub.upfirdn2d = upfirdn2d
    sys.modules["op"] = stub


def _guided_filter(guide: np.ndarray, source: np.ndarray, radius: int, eps: float) -> np.ndarray:
    ksize = (radius, radius)
    mean_i = cv2.boxFilter(guide, cv2.CV_64F, ksize)
    mean_p = cv2.boxFilter(source, cv2.CV_64F, ksize)
    mean_ip = cv2.boxFilter(guide * source, cv2.CV_64F, ksize)
    cov = mean_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_64F, ksize)
    var = mean_ii - mean_i * mean_i
    a = cov / (var + eps)
    b = mean_p - a * mean_i
    return cv2.boxFilter(a, cv2.CV_64F, ksize) * guide + cv2.boxFilter(b, cv2.CV_64F, ksize)


def _dcp_transmission_rgb(image_rgb: np.ndarray) -> np.ndarray:
    """作者官方实现中的 DCP 透射率估计，输入为 [0,1] RGB。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark = cv2.erode(image_rgb.min(axis=2), kernel)
    count = max(math.floor(image_rgb.shape[0] * image_rgb.shape[1] / 1000), 1)
    indices = dark.reshape(-1).argsort()[dark.size - count :]
    atmosphere = image_rgb.reshape(-1, 3)[indices].mean(axis=0)[None, :]
    transmission = 1.0 - 0.95 * cv2.erode((image_rgb / atmosphere).min(axis=2), kernel)
    if image_rgb.max() > 100:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        gray = np.float64(gray) / 255.0
    else:
        gray = cv2.cvtColor((image_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gray = np.float64(gray) / 255.0
    return _guided_filter(gray, transmission, 100, 0.0001)


def load_hazeflow(weight_path: str | Path = DEFAULT_WEIGHT_PATH, device: str | None = None):
    """加载官方 HazeFlow checkpoint，返回 ``(model, device)``。"""
    path = Path(weight_path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 HazeFlow 权重: {path}")
    _install_op_stub()
    from configs.rectified_flow.cifar10_rf_gaussian import get_config
    from models.ema import ExponentialMovingAverage
    from models.hazeflow import HazeFlow

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config = get_config()
    config.device = device
    config.world_size = 1
    model = HazeFlow(config).to(device)
    ema = ExponentialMovingAverage(model.parameters(), decay=config.model.ema_rate)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = {key.replace("module.", ""): value for key, value in checkpoint["model"].items()}
    model.load_state_dict(state, strict=True)
    ema.load_state_dict(checkpoint["ema"])
    ema.copy_to(model.parameters())
    model.eval()
    return model, device


def hazeflow_dehaze(
    image_bgr: np.ndarray,
    weight_path: str | Path = DEFAULT_WEIGHT_PATH,
    model=None,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """对 uint8 BGR 图像执行 HazeFlow 单步去雾，返回原图宽高。"""
    if model is None:
        model, device = load_hazeflow(weight_path, device)
    else:
        device = torch.device(device or next(model.parameters()).device)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    height, width = tensor.shape[2:]
    padded_h = ((height + 127) // 128) * 128
    padded_w = ((width + 127) // 128) * 128
    tensor = F.pad(tensor, (0, padded_w - width, 0, padded_h - height), "reflect")
    large = padded_h * padded_w > 1600 * 1600
    if large:
        tensor = F.interpolate(tensor, (padded_h // 2, padded_w // 2), mode="bilinear", align_corners=False)
    transmission = _dcp_transmission_rgb(tensor.squeeze(0).permute(1, 2, 0).cpu().numpy())
    transmission = np.nan_to_num(transmission, nan=0.5, posinf=1.0, neginf=0.0).clip(0.0, 1.0)
    transmission = torch.from_numpy(transmission)[None, None].float().to(device)
    with torch.no_grad():
        prediction, predicted_t = model(x=tensor, time_cond=transmission * 999.0, use_refine=True)
    output = (tensor + prediction * (1.0 - predicted_t)).clamp(0.0, 1.0)
    if large:
        output = F.interpolate(output, (padded_h, padded_w), mode="bilinear", align_corners=False)
    output = output[:, :, :height, :width].squeeze(0).permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(np.clip(output * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
