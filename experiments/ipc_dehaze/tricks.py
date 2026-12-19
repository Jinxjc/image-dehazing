"""Model-agnostic post-processing tricks and no-reference metrics for IPC-Dehaze.

All functions operate on numpy uint8 BGR images (OpenCV convention), matching the
existing `methods/dcp.py` / `methods/aodnet.py` style. A "dehaze" callable has the
signature:  dehaze(bgr_uint8) -> bgr_uint8  (single-image, full pipeline).

Tricks (per the survey report `docs/dl_dehaze_survey_v2.md`, IPC-Dehaze section):
  T1  TTA -- multi-scale + horizontal-flip test-time ensemble.
  T3  guided-filter detail re-injection + transmission-gated DCP fusion.
  T4  mild white-balance / CLAHE color correction.
  COMB  IPC + (effective tricks among the above).

Metrics (no-reference): haze density (dark-channel FADE proxy), mean brightness,
contrast (std), Laplacian variance, saturation.
"""
from __future__ import annotations

import cv2
import numpy as np


# --------------------------------------------------------------------------
# guided filter (grayscale float32, box-filter implementation)
# --------------------------------------------------------------------------
def guided_filter(i: np.ndarray, p: np.ndarray, radius: int = 8,
                  eps: float = 1e-4) -> np.ndarray:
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


# --------------------------------------------------------------------------
# DCP transmission (reused for the gating mask)
# --------------------------------------------------------------------------
def dcp_transmission(image_bgr: np.ndarray, patch_size: int = 15,
                     omega: float = 0.95, radius: int = 40,
                     eps: float = 1e-3) -> np.ndarray:
    """Estimate the DCP transmission map t in [0,1] (guided-filter refined)."""
    img = image_bgr.astype(np.float32) / 255.0
    min_rgb = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_rgb, kernel)
    # estimate atmosphere as brightest pixels among the dark-channel top 0.1%
    h, w = dark.shape
    n = h * w
    idx = np.argpartition(dark.reshape(n), -max(int(n * 0.001), 1))[-max(int(n * 0.001), 1):]
    flat = img.reshape(n, 3)
    A = flat[idx].mean(axis=0)
    A = np.clip(A, 1e-6, 1.0)
    norm = img / A
    dark_norm = cv2.erode(np.min(norm, axis=2), kernel)
    t = 1.0 - omega * dark_norm
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    t = guided_filter(gray, t, radius=radius, eps=eps)
    return np.clip(t, 0.1, 1.0)


# --------------------------------------------------------------------------
# T1: TTA
# --------------------------------------------------------------------------
def tta_dehaze(dehaze, image_bgr: np.ndarray, scales=(1.0, 0.75),
               flips=(False, True), aggregate="median") -> np.ndarray:
    """Multi-scale + horizontal-flip test-time ensemble around `dehaze`."""
    h, w = image_bgr.shape[:2]
    outs = []
    for s in scales:
        if s != 1.0:
            img = cv2.resize(image_bgr, (max(1, int(w * s)), max(1, int(h * s))),
                             interpolation=cv2.INTER_AREA)
        else:
            img = image_bgr
        for do_flip in flips:
            x = cv2.flip(img, 1) if do_flip else img
            out = dehaze(x)
            if do_flip:
                out = cv2.flip(out, 1)
            if out.shape[:2] != (h, w):
                out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
            outs.append(out.astype(np.float32))
    stack = np.stack(outs, axis=0)
    if aggregate == "median":
        res = np.median(stack, axis=0)
    else:
        res = np.mean(stack, axis=0)
    return np.clip(res, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# T3: guided-filter detail re-injection + transmission-gated DCP fusion
# --------------------------------------------------------------------------
def trick_t3(orig_bgr: np.ndarray, dl_bgr: np.ndarray, dcp_bgr: np.ndarray,
             alpha: float = 0.30, radius: int = 8, eps: float = 1e-4,
             t_lo: float = 0.45, t_hi: float = 0.75) -> np.ndarray:
    """Detail re-injection from the input high-frequencies + DCP fusion gated by t.

    - detail: guided-filter base/detail split of the input; add `alpha * detail`
      back to the DL output to restore foreground edges that code decoding smooths.
    - fusion: dense-haze regions (low transmission t -> high haze mask m=1-t) take
      more of the DCP result; clear/thin regions keep the DL output.
    """
    I = orig_bgr.astype(np.float32)
    J = dl_bgr.astype(np.float32)
    # 1) detail re-injection per channel
    for c in range(3):
        guide = I[..., c] / 255.0
        base = guided_filter(guide, guide, radius=radius, eps=eps)
        detail = guide - base
        J[..., c] = J[..., c] + alpha * (detail * 255.0)
    # 2) transmission-gated DCP fusion
    t = dcp_transmission(orig_bgr)
    m = np.clip(1.0 - t, 0.0, 1.0)  # haze density mask
    # smooth the gate to avoid hard seams
    gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    m = guided_filter(gray, m, radius=max(radius * 4, 16), eps=1e-2)
    # gate: 0 where t > t_hi (clear), 1 where t < t_lo (dense haze)
    g = np.clip((t_hi - t) / (t_hi - t_lo), 0.0, 1.0)
    g = g[..., None]
    D = dcp_bgr.astype(np.float32)
    J = (1.0 - g) * J + g * D
    return np.clip(J, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# T4: color correction (mild gray-world AWB + luminance CLAHE)
# --------------------------------------------------------------------------
def trick_t4(image_bgr: np.ndarray, wb_blend: float = 0.35,
             clahe_clip: float = 1.5, clahe_blend: float = 0.35) -> np.ndarray:
    """Mild white-balance (gray-world) + luminance-only CLAHE, blended to stay subtle."""
    J = image_bgr.astype(np.float32) / 255.0
    # gray-world white balance
    means = J.reshape(-1, 3).mean(axis=0)
    g = float(means.mean())
    Jw = J * (g / (means + 1e-6))
    J = (1.0 - wb_blend) * J + wb_blend * Jw
    J = np.clip(J, 0.0, 1.0)
    j8 = (J * 255.0).astype(np.uint8)
    # luminance CLAHE, blend back
    lab = cv2.cvtColor(j8, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    j_clahe = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    out = (1.0 - clahe_blend) * j8.astype(np.float32) + clahe_blend * j_clahe.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# No-reference metrics
# --------------------------------------------------------------------------
def _dark_channel_map(img: np.ndarray, size: int = 15) -> np.ndarray:
    min_rgb = np.min(img.astype(np.float32) / 255.0, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    return cv2.erode(min_rgb, kernel)


def haze_density(image_bgr: np.ndarray) -> float:
    """Dark-channel haze-density proxy (FADE-like): lower = less haze = better."""
    return float(_dark_channel_map(image_bgr).mean())


def brightness_mean(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def contrast_std(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.std())


def laplacian_var(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def saturation_mean(image_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    return float(hsv[..., 1].mean())


def all_metrics(image_bgr: np.ndarray) -> dict:
    return {
        "haze_density": haze_density(image_bgr),
        "brightness": brightness_mean(image_bgr),
        "contrast": contrast_std(image_bgr),
        "laplacian_var": laplacian_var(image_bgr),
        "saturation": saturation_mean(image_bgr),
    }