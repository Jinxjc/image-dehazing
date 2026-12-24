"""AURA 推理增强所需的模型无关图像处理。

这些函数只处理 uint8 BGR 图像，不加载模型，供 IPC-Dehaze、HazeFlow
和 ``scripts/build_dl_select.py`` 共用。
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def guided_filter(
    guide: np.ndarray,
    source: np.ndarray,
    radius: int = 8,
    eps: float = 1e-4,
) -> np.ndarray:
    """灰度导向滤波。"""
    guide = guide.astype(np.float32)
    source = source.astype(np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_g = cv2.boxFilter(guide, -1, ksize)
    mean_p = cv2.boxFilter(source, -1, ksize)
    mean_gg = cv2.boxFilter(guide * guide, -1, ksize)
    mean_gp = cv2.boxFilter(guide * source, -1, ksize)
    var_g = mean_gg - mean_g * mean_g
    cov_gp = mean_gp - mean_g * mean_p
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    return cv2.boxFilter(a, -1, ksize) * guide + cv2.boxFilter(b, -1, ksize)


def dcp_transmission(
    image_bgr: np.ndarray,
    patch_size: int = 15,
    omega: float = 0.95,
    radius: int = 40,
    eps: float = 1e-3,
) -> np.ndarray:
    """估计导向滤波细化后的 DCP 透射率，返回 [0, 1]。"""
    image = image_bgr.astype(np.float32) / 255.0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(np.min(image, axis=2), kernel)
    count = max(int(dark.size * 0.001), 1)
    indices = np.argpartition(dark.reshape(-1), -count)[-count:]
    atmosphere = image.reshape(-1, 3)[indices].mean(axis=0)
    atmosphere = np.clip(atmosphere, 1e-6, 1.0)
    dark_norm = cv2.erode(np.min(image / atmosphere, axis=2), kernel)
    transmission = 1.0 - omega * dark_norm
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return np.clip(guided_filter(gray, transmission, radius, eps), 0.1, 1.0)


def tta_dehaze(
    dehaze: Callable[[np.ndarray], np.ndarray],
    image_bgr: np.ndarray,
    scales: tuple[float, ...] = (1.0, 0.75),
    flips: tuple[bool, ...] = (False, True),
    aggregate: str = "median",
) -> np.ndarray:
    """多尺度与水平翻转测试时集成，输出保持输入原尺寸。"""
    height, width = image_bgr.shape[:2]
    outputs = []
    for scale in scales:
        image = (
            image_bgr
            if abs(scale - 1.0) < 1e-6
            else cv2.resize(
                image_bgr,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        )
        for flip in flips:
            augmented = cv2.flip(image, 1) if flip else image
            output = dehaze(augmented)
            if flip:
                output = cv2.flip(output, 1)
            if output.shape[:2] != (height, width):
                output = cv2.resize(output, (width, height), interpolation=cv2.INTER_CUBIC)
            outputs.append(output.astype(np.float32))
    stacked = np.stack(outputs, axis=0)
    result = np.median(stacked, axis=0) if aggregate == "median" else np.mean(stacked, axis=0)
    return np.clip(result, 0, 255).astype(np.uint8)


def ipc_t3(
    original_bgr: np.ndarray,
    ipc_bgr: np.ndarray,
    dcp_bgr: np.ndarray,
    alpha: float = 0.30,
    radius: int = 8,
    eps: float = 1e-4,
) -> np.ndarray:
    """导向滤波细节回注，并按 DCP 透射率在浓雾区融合 DCP。"""
    source = original_bgr.astype(np.float32)
    output = ipc_bgr.astype(np.float32)
    for channel in range(3):
        guide = source[..., channel] / 255.0
        detail = guide - guided_filter(guide, guide, radius, eps)
        output[..., channel] += alpha * detail * 255.0
    transmission = dcp_transmission(original_bgr)
    gate = np.clip((0.75 - transmission) / 0.30, 0.0, 1.0)[..., None]
    output = (1.0 - gate) * output + gate * dcp_bgr.astype(np.float32)
    return np.clip(output, 0, 255).astype(np.uint8)


def ipc_t4(
    ipc_bgr: np.ndarray,
    wb_blend: float = 0.35,
    clahe_clip: float = 1.5,
    clahe_blend: float = 0.35,
) -> np.ndarray:
    """温和灰度世界白平衡与 Lab 亮度 CLAHE。"""
    image = ipc_bgr.astype(np.float32) / 255.0
    means = image.reshape(-1, 3).mean(axis=0)
    target = float(means.mean())
    balanced = image * (target / (means + 1e-6))
    image = np.clip((1.0 - wb_blend) * image + wb_blend * balanced, 0.0, 1.0)
    image8 = (image * 255.0).astype(np.uint8)
    light, channel_a, channel_b = cv2.split(cv2.cvtColor(image8, cv2.COLOR_BGR2LAB))
    enhanced = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(light)
    enhanced_bgr = cv2.cvtColor(cv2.merge([enhanced, channel_a, channel_b]), cv2.COLOR_LAB2BGR)
    output = (1.0 - clahe_blend) * image8.astype(np.float32) + clahe_blend * enhanced_bgr
    return np.clip(output, 0, 255).astype(np.uint8)


def hazeflow_t2(
    hazeflow_bgr: np.ndarray,
    original_bgr: np.ndarray,
    dcp_bgr: np.ndarray,
) -> np.ndarray:
    """按细化的 DCP 雾密度在 HazeFlow 与 DCP 恢复之间逐像素融合。"""
    transmission = dcp_transmission(original_bgr)
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    haze = np.clip(guided_filter(gray, 1.0 - transmission, 40, 1e-3), 0.0, 1.0)[..., None]
    output = haze * dcp_bgr.astype(np.float32) + (1.0 - haze) * hazeflow_bgr.astype(np.float32)
    return np.clip(output, 0, 255).astype(np.uint8)


def hazeflow_t4(
    hazeflow_bgr: np.ndarray,
    original_bgr: np.ndarray,
    gain_clip: tuple[float, float] = (0.75, 1.35),
    sky_keep: float = 0.5,
) -> np.ndarray:
    """回拉各通道均值，并在高亮低饱和区域保留输入亮度。"""
    output = hazeflow_bgr.astype(np.float32) / 255.0
    source = original_bgr.astype(np.float32) / 255.0
    source_mean = source.reshape(-1, 3).mean(axis=0)
    output_mean = output.reshape(-1, 3).mean(axis=0)
    gain = np.clip(source_mean / (output_mean + 1e-6), gain_clip[0], gain_clip[1])
    output *= gain[None, None, :]
    hsv = cv2.cvtColor((output * 255.0).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    sky = ((hsv[..., 2] > 183.6) & (hsv[..., 1] < 102.0)).astype(np.float32)
    sky = cv2.GaussianBlur(sky, (0, 0), 15.0)[..., None]
    output = output * (1.0 - sky * sky_keep) + source * (sky * sky_keep)
    return np.clip(output * 255.0, 0, 255).astype(np.uint8)
