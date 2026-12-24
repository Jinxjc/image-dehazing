"""FR-DCP：优化后的机器学习去雾方法。

在暗通道先验和大气散射模型上，组合四类修正：
融合大气光、亮度回拉、饱和度约束，以及浓白雾降噪。
本组主方法是深度学习架构 AURA。
"""

from __future__ import annotations

import cv2
import numpy as np

from .dcp import _dark_channel, _estimate_atmosphere

METHOD_NAME = "FR-DCP"
METHOD_FULL_NAME = "融合回稳暗通道去雾"


def _box(img: np.ndarray, radius: int) -> np.ndarray:
    ksize = (radius * 2 + 1, radius * 2 + 1)
    return cv2.boxFilter(img, -1, ksize)


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 40, eps: float = 1e-3) -> np.ndarray:
    """灰度导向滤波。大图先降采样估计系数，再放大。"""
    guide = guide.astype(np.float32)
    src = src.astype(np.float32)
    h, w = guide.shape
    scale = 1.0
    max_side = max(h, w)
    if max_side > 900:
        scale = 900.0 / max_side
        small_size = (max(int(w * scale), 1), max(int(h * scale), 1))
        guide_s = cv2.resize(guide, small_size, interpolation=cv2.INTER_AREA)
        src_s = cv2.resize(src, small_size, interpolation=cv2.INTER_AREA)
        radius_s = max(int(round(radius * scale)), 2)
    else:
        guide_s, src_s, radius_s = guide, src, radius

    mean_i = _box(guide_s, radius_s)
    mean_p = _box(src_s, radius_s)
    mean_ii = _box(guide_s * guide_s, radius_s)
    mean_ip = _box(guide_s * src_s, radius_s)
    var_i = mean_ii - mean_i * mean_i
    cov_ip = mean_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = _box(a, radius_s)
    mean_b = _box(b, radius_s)

    if scale < 1.0:
        mean_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
    return mean_a * guide + mean_b


def _quadtree_atmosphere(image: np.ndarray, dark: np.ndarray, min_size: int = 32) -> np.ndarray:
    """四叉树搜索大气光，减少把近处白色物体误判为大气光。"""
    h, w = dark.shape
    y0, x0, y1, x1 = 0, 0, h, w
    while (y1 - y0) > min_size and (x1 - x0) > min_size:
        ym, xm = (y0 + y1) // 2, (x0 + x1) // 2
        blocks = (
            (y0, x0, ym, xm),
            (y0, xm, ym, x1),
            (ym, x0, y1, xm),
            (ym, xm, y1, x1),
        )
        best = None
        best_score = -1.0
        for by0, bx0, by1, bx1 in blocks:
            patch = dark[by0:by1, bx0:bx1]
            score = float(patch.mean() - 0.5 * patch.std())
            if score > best_score:
                best_score = score
                best = (by0, bx0, by1, bx1)
        y0, x0, y1, x1 = best
    region = image[y0:y1, x0:x1].reshape(-1, 3)
    region_dark = dark[y0:y1, x0:x1].reshape(-1)
    n_search = max(int(region_dark.size * 0.02), 1)
    indices = np.argpartition(region_dark, -n_search)[-n_search:]
    return region[indices].mean(axis=0)


def _estimate_airlight(image: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """四叉树结果与原 DCP 大气光融合，避免大气光估计过暗。"""
    quad = _quadtree_atmosphere(image, dark)
    classic = _estimate_atmosphere(image, dark)
    mixed = 0.5 * (quad + classic)
    return np.clip(np.maximum(mixed, 0.55), 1e-3, 1.0)


def _restore_brightness(dehazed: np.ndarray, original: np.ndarray) -> np.ndarray:
    """温和回拉亮度，避免 DCP 整体发暗，同时保住去雾后的对比度。"""
    src = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
    dst = cv2.cvtColor(dehazed, cv2.COLOR_BGR2LAB).astype(np.float32)
    src_l, dst_l = src[:, :, 0], dst[:, :, 0]
    src_mean, dst_mean = float(src_l.mean()), float(dst_l.mean())
    if dst_mean + 1.0 < src_mean:
        dst_l = dst_l + 0.32 * (src_mean - dst_mean)
    drop = np.clip((src_l - dst_l) / 55.0, 0.0, 1.0)
    bright = np.clip((src_l - 170.0) / 50.0, 0.0, 1.0)
    dst_l = dst_l + 0.18 * drop * bright * np.maximum(src_l - dst_l, 0.0)
    dst[:, :, 0] = np.clip(dst_l, 0, 255)
    return cv2.cvtColor(dst.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _limit_saturation(dehazed: np.ndarray, original: np.ndarray, max_gain: float = 1.25) -> np.ndarray:
    src = cv2.cvtColor(original, cv2.COLOR_BGR2HSV).astype(np.float32)
    dst = cv2.cvtColor(dehazed, cv2.COLOR_BGR2HSV).astype(np.float32)
    src_s = float(src[:, :, 1].mean() + 1e-6)
    dst_s = float(dst[:, :, 1].mean() + 1e-6)
    if dst_s > src_s * max_gain:
        dst[:, :, 1] *= (src_s * max_gain) / dst_s
    dst[:, :, 1] = np.clip(dst[:, :, 1], 0, 255)
    return cv2.cvtColor(dst.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _smooth_chroma(image_bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 1] = cv2.GaussianBlur(ycrcb[:, :, 1], (0, 0), 0.8)
    ycrcb[:, :, 2] = cv2.GaussianBlur(ycrcb[:, :, 2], (0, 0), 0.8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def fr_dcp(image_bgr: np.ndarray) -> np.ndarray:
    """融合回稳暗通道。保留暗通道去雾，同时回稳亮度、颜色和浓雾噪声。"""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("空图像")

    img = image_bgr.astype(np.float32) / 255.0
    dark = _dark_channel(img, 15)
    atmosphere = _estimate_airlight(img, dark)

    mean_gray = float(img.mean())
    haze = float(dark.mean())
    omega = 0.95
    dense_white = mean_gray > 0.70 and haze > 0.55
    t0 = 0.16 if dense_white else 0.10

    norm = img / atmosphere
    transmission = 1.0 - omega * _dark_channel(norm, 15)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    transmission = _guided_filter(gray, transmission, radius=40, eps=1e-3)
    transmission = np.clip(transmission, t0, 1.0)

    recovered = np.empty_like(img)
    for c in range(3):
        recovered[:, :, c] = (img[:, :, c] - atmosphere[c]) / transmission + atmosphere[c]
    recovered = np.clip(recovered * 255.0, 0, 255).astype(np.uint8)
    if dense_white:
        recovered = cv2.fastNlMeansDenoisingColored(recovered, None, 5, 5, 7, 21)

    restored = _restore_brightness(recovered, image_bgr)
    limited = _limit_saturation(restored, image_bgr)
    return _smooth_chroma(limited)
