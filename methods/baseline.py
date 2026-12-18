"""作业 baseline：传统图像增强 / Retinex（非深度学习）。"""

from __future__ import annotations

import cv2
import numpy as np


def hist(image: np.ndarray) -> np.ndarray:
    """直方图均衡增强（按通道）。"""
    channels = cv2.split(image)
    eq = [cv2.equalizeHist(c) for c in channels]
    return cv2.merge(eq)


def laplacian(image: np.ndarray) -> np.ndarray:
    """拉普拉斯锐化。"""
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def log_transform(image: np.ndarray) -> np.ndarray:
    """对数变换。"""
    img = image.astype(np.float32)
    image_log = np.log1p(img)
    cv2.normalize(image_log, image_log, 0, 255, cv2.NORM_MINMAX)
    return cv2.convertScaleAbs(image_log)


def gamma(image: np.ndarray, fgamma: float = 2.0) -> np.ndarray:
    """伽马变换。"""
    image_gamma = np.power(image.astype(np.float32) / 255.0, fgamma) * 255.0
    image_gamma = np.clip(image_gamma, 0, 255).astype(np.uint8)
    return image_gamma


def clahe(image: np.ndarray, clip_limit: float = 2.0, tile: tuple[int, int] = (8, 8)) -> np.ndarray:
    """限制对比度自适应直方图均衡化 CLAHE。"""
    clahe_op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    channels = cv2.split(image)
    return cv2.merge([clahe_op.apply(c) for c in channels])


def _replace_zeroes(data: np.ndarray) -> np.ndarray:
    data = data.astype(np.float32).copy()
    nonzero = data[data != 0]
    if nonzero.size == 0:
        return data
    min_nonzero = float(nonzero.min())
    data[data == 0] = min_nonzero
    return data


def SSR(src_img: np.ndarray, size: int = 3) -> np.ndarray:
    """单尺度 Retinex（单通道）。"""
    if size % 2 == 0:
        size += 1
    img = _replace_zeroes(src_img)
    l_blur = _replace_zeroes(cv2.GaussianBlur(img, (size, size), 0))
    dst_img = np.log(img / 255.0 + 1e-6)
    dst_lblur = np.log(l_blur / 255.0 + 1e-6)
    log_r = dst_img - dst_lblur
    dst_r = cv2.normalize(log_r, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.convertScaleAbs(dst_r)


def SSR_image(image: np.ndarray, size: int = 3) -> np.ndarray:
    b, g, r = cv2.split(image)
    return cv2.merge([SSR(b, size), SSR(g, size), SSR(r, size)])


def MSR(img: np.ndarray, scales: list[int] | None = None) -> np.ndarray:
    """多尺度 Retinex（单通道）。"""
    if scales is None:
        scales = [15, 101, 301]
    weight = 1.0 / len(scales)
    img = _replace_zeroes(img)
    h, w = img.shape[:2]
    log_r = np.zeros((h, w), dtype=np.float32)
    for s in scales:
        k = s if s % 2 == 1 else s + 1
        l_blur = _replace_zeroes(cv2.GaussianBlur(img, (k, k), 0))
        dst_img = np.log(img / 255.0 + 1e-6)
        dst_lblur = np.log(l_blur / 255.0 + 1e-6)
        log_r += weight * (dst_img - dst_lblur)
    dst_r = cv2.normalize(log_r, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.convertScaleAbs(dst_r)


def MSR_image(image: np.ndarray, scales: list[int] | None = None) -> np.ndarray:
    b, g, r = cv2.split(image)
    return cv2.merge([MSR(b, scales), MSR(g, scales), MSR(r, scales)])
