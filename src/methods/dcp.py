"""暗通道先验 Dark Channel Prior（经典物理模型 / 传统机器学习向去雾）。"""

from __future__ import annotations

import cv2
import numpy as np


def _dark_channel(image: np.ndarray, size: int = 15) -> np.ndarray:
    min_rgb = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    return cv2.erode(min_rgb, kernel)


def _estimate_atmosphere(image: np.ndarray, dark: np.ndarray, top_percent: float = 0.001) -> np.ndarray:
    h, w = dark.shape
    n_pixels = h * w
    n_search = max(int(n_pixels * top_percent), 1)
    flat_dark = dark.reshape(n_pixels)
    indices = np.argpartition(flat_dark, -n_search)[-n_search:]
    flat_img = image.reshape(n_pixels, 3)
    brightest = flat_img[indices]
    return brightest.mean(axis=0)


def _guided_filter(i: np.ndarray, p: np.ndarray, radius: int = 40, eps: float = 1e-3) -> np.ndarray:
    """灰度导向滤波，细化透射率。"""
    i = i.astype(np.float32)
    p = p.astype(np.float32)
    ksize = (radius * 2 + 1, radius * 2 + 1)
    mean_i = cv2.boxFilter(i, -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)
    mean_ii = cv2.boxFilter(i * i, -1, ksize)
    mean_ip = cv2.boxFilter(i * p, -1, ksize)
    var_i = mean_ii - mean_i * mean_i
    cov_ip = mean_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    return mean_a * i + mean_b


def dark_channel_prior(
    image_bgr: np.ndarray,
    patch_size: int = 15,
    omega: float = 0.95,
    t0: float = 0.1,
    radius: int = 40,
    eps: float = 1e-3,
) -> np.ndarray:
    """
    暗通道先验去雾。
    image_bgr: uint8 BGR
    返回: uint8 BGR 去雾结果
    """
    img = image_bgr.astype(np.float32) / 255.0
    dark = _dark_channel(img, patch_size)
    atmosphere = _estimate_atmosphere(img, dark)
    atmosphere = np.clip(atmosphere, 1e-6, 1.0)

    norm = img / atmosphere
    transmission = 1.0 - omega * _dark_channel(norm, patch_size)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    transmission = _guided_filter(gray, transmission, radius=radius, eps=eps)
    transmission = np.clip(transmission, t0, 1.0)

    result = np.empty_like(img)
    for c in range(3):
        result[:, :, c] = (img[:, :, c] - atmosphere[c]) / transmission + atmosphere[c]
    result = np.clip(result * 255.0, 0, 255).astype(np.uint8)
    return result
