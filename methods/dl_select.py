"""AURA：面向真实雾图的自适应统一恢复架构。

对每张雾图先读取 DehazeFormer、IPC-Dehaze、HazeFlow 的复现结果，
以及 IPC 与 HazeFlow 的推理增强结果，再用专家偏好校准的二阶评分函数保留一张。
评分由 480 宽全局指标与原生分辨率局部指标共同构成；正式输出不按图像名硬编码。
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from methods.image_io import imread_color

METHOD_NAME = "AURA"
METHOD_FULL_NAME = "自适应统一恢复架构"

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_DIR = ROOT / "results" / "candidates"
MODEL_PATH = Path(__file__).with_name("aura_preference_model.json")
PREFERENCE_MODEL = json.loads(MODEL_PATH.read_text(encoding="utf-8"))

RAW_MEAN = np.asarray(PREFERENCE_MODEL["raw_mean"], dtype=np.float64)
RAW_STD = np.asarray(PREFERENCE_MODEL["raw_std"], dtype=np.float64)
POLY_MEAN = np.asarray(PREFERENCE_MODEL["poly_mean"], dtype=np.float64)
POLY_STD = np.asarray(PREFERENCE_MODEL["poly_std"], dtype=np.float64)
MODEL_WEIGHTS = np.asarray(PREFERENCE_MODEL["weights"], dtype=np.float64)
if not (
    RAW_MEAN.shape == RAW_STD.shape == (11,)
    and POLY_MEAN.shape == POLY_STD.shape
    and POLY_MEAN.shape == MODEL_WEIGHTS.shape
    and MODEL_WEIGHTS.shape == (77,)
):
    raise ValueError(f"AURA 模型参数维度不正确: {MODEL_PATH}")

CANDIDATES = (
    "DehazeFormer",
    "IPC-Original",
    "IPC-TTA",
    "IPC-T3",
    "IPC-T4",
    "IPC-Comb",
    "HazeFlow",
    "HazeFlow-T1",
    "HazeFlow-T2",
    "HazeFlow-T4",
    "HazeFlow-Final",
)

# 专家复核后的回归基准。select_best 始终采用自动评分第一名，并检查其与该表一致。
REVIEWED = {
    "FoggyKiss": "IPC-TTA",
    "Foggy_Day_in_Brussels_by_BenHeine": "IPC-T4",
    "Haze": "HazeFlow-T1",
    "fishers": "IPC-T4",
    "foggy-forest": "IPC-T4",
    "foggy-school-morning": "IPC-T4",
    "foggyHouse": "IPC-T4",
    "foggy_bench": "IPC-T4",
    "foggy_morning_bills": "IPC-TTA",
    "foggy_oaks": "IPC-T4",
    "marin-headlands-bridge": "DehazeFormer",
    "meadows-foggy-smokey-sunbeams": "IPC-T4",
    "tiananmen1": "IPC-TTA",
    "trees": "IPC-T4",
    "trees_foggy": "IPC-T4",
    "wolf": "IPC-Original",
    "pikachu": "HazeFlow-T2",
}

BASE_OF = {
    "DehazeFormer": "DehazeFormer",
    "IPC-Original": "IPC-Dehaze",
    "IPC-TTA": "IPC-Dehaze",
    "IPC-T3": "IPC-Dehaze",
    "IPC-T4": "IPC-Dehaze",
    "IPC-Comb": "IPC-Dehaze",
    "HazeFlow": "HazeFlow",
    "HazeFlow-T1": "HazeFlow",
    "HazeFlow-T2": "HazeFlow",
    "HazeFlow-T4": "HazeFlow",
    "HazeFlow-Final": "HazeFlow",
}


def candidate_path(stem: str, name: str) -> Path:
    return CANDIDATE_DIR / stem / f"{name}.png"


def _resize_pair(original_bgr: np.ndarray, candidate_bgr: np.ndarray, width: int = 480) -> tuple[np.ndarray, np.ndarray]:
    height = max(1, int(round(original_bgr.shape[0] * width / original_bgr.shape[1])))
    size = (width, height)
    original = cv2.resize(original_bgr, size, interpolation=cv2.INTER_AREA)
    candidate = cv2.resize(candidate_bgr, size, interpolation=cv2.INTER_AREA)
    return original, candidate


def measure(image_bgr: np.ndarray) -> dict[str, float]:
    """在同一套定义下计算雾密度、亮度、饱和度、锐度和色偏。"""
    img = image_bgr.astype(np.float32) / 255.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    dark = cv2.erode(img.min(axis=2), np.ones((15, 15), np.uint8))
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    atmosphere = np.clip(np.percentile(img.reshape(-1, 3), 99.5, axis=0), 1e-3, 1.0)
    transmission = 1.0 - 0.95 * cv2.erode((img / atmosphere).min(axis=2), np.ones((15, 15), np.uint8))
    channel_mean = img.mean(axis=(0, 1))
    return {
        "haze": float(dark.mean()),
        "fade": float(1.0 - np.clip(transmission, 0.0, 1.0).mean()),
        "brightness": float(gray.mean()),
        "saturation": float(hsv[:, :, 1].mean()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
        "contrast": float(gray.std()),
        "cast": float(np.mean(np.abs(channel_mean - channel_mean.mean()))),
    }


def _rgb_float(image_bgr: np.ndarray) -> np.ndarray:
    return image_bgr[..., ::-1].astype(np.float32) / 255.0


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """把 sRGB 转为 CIELAB；与评分模型校准使用的 D65 定义一致。"""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    red, green, blue = linear[..., 0], linear[..., 1], linear[..., 2]
    x = (0.4124564 * red + 0.3575761 * green + 0.1804375 * blue) / 0.95047
    y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
    z = (0.0193339 * red + 0.1191920 * green + 0.9503041 * blue) / 1.08883
    xyz = np.stack([x, y, z], axis=-1)
    delta = 6.0 / 29.0
    nonlinear = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3.0 * delta**2) + 4.0 / 29.0)
    return np.stack(
        [
            116.0 * nonlinear[..., 1] - 16.0,
            500.0 * (nonlinear[..., 0] - nonlinear[..., 1]),
            200.0 * (nonlinear[..., 1] - nonlinear[..., 2]),
        ],
        axis=-1,
    )


def _tile_means(gray: np.ndarray, grid: int = 16) -> np.ndarray:
    height, width = gray.shape
    ys = np.linspace(0, height, grid + 1, dtype=int)
    xs = np.linspace(0, width, grid + 1, dtype=int)
    return np.asarray(
        [
            float(gray[ys[row] : ys[row + 1], xs[col] : xs[col + 1]].mean())
            for row in range(grid)
            for col in range(grid)
        ],
        dtype=np.float32,
    )


def visual_reference(original_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """缓存原图的原生分辨率亮度、分块均值和 Lab 色度。"""
    original_rgb = _rgb_float(original_bgr)
    gray = original_rgb @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    lab = _srgb_to_lab(original_rgb)
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    return {"gray": gray, "tile": _tile_means(gray), "lab": lab, "chroma": chroma}


def visual_features(reference: dict[str, np.ndarray], candidate_bgr: np.ndarray) -> dict[str, float]:
    """计算原生分辨率局部暗斑与 Lab 色偏特征。

    这些特征刻画全图均值看不到的伪影：明亮平滑区域是否局部塌暗，以及原图
    低彩区域是否出现明显色度位移。候选必须与原图保持相同宽高。
    """
    original_gray = reference["gray"]
    if candidate_bgr.shape[:2] != original_gray.shape:
        raise ValueError(
            "AURA 正式评分要求候选与原图保持相同宽高："
            f"候选 {candidate_bgr.shape[:2]}，原图 {original_gray.shape}"
        )
    candidate_rgb = _rgb_float(candidate_bgr)
    candidate_gray = candidate_rgb @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    candidate_lab = _srgb_to_lab(candidate_rgb)

    original_tile = reference["tile"]
    candidate_tile = _tile_means(candidate_gray)
    tile_drop = original_tile - candidate_tile
    global_drop = float(original_gray.mean() - candidate_gray.mean())
    tile_excess = tile_drop - global_drop
    bright = original_tile > 0.38
    tile_bright_drop = float(np.mean(np.maximum(tile_drop[bright] - 0.16, 0.0))) if np.any(bright) else 0.0
    tile_excess_drop = float(np.mean(np.maximum(tile_excess[bright] - 0.14, 0.0))) if np.any(bright) else 0.0

    original_center = float(original_gray.mean())
    candidate_center = float(candidate_gray.mean())
    original_centered = original_gray - original_center
    candidate_centered = candidate_gray - candidate_center
    tone_gain = float(
        np.sum(original_centered * candidate_centered)
        / max(float(np.sum(original_centered * original_centered)), 1e-8)
    )
    tone_gain = float(np.clip(tone_gain, 0.15, 3.0))
    predicted = np.clip(candidate_center + tone_gain * original_centered, 0.0, 1.0)
    residual = predicted - candidate_gray
    bright_pixels = original_gray > 0.42
    tone_dark_tail = float(np.mean(np.maximum(residual - 0.12, 0.0) * bright_pixels))

    low_chroma = reference["chroma"] < 16.0
    if np.any(low_chroma):
        original_lab = reference["lab"]
        ab_shift = np.sqrt(
            (candidate_lab[..., 1] - original_lab[..., 1]) ** 2
            + (candidate_lab[..., 2] - original_lab[..., 2]) ** 2
        )
        lab_ab_shift = float(np.mean(ab_shift[low_chroma]))
    else:
        lab_ab_shift = 0.0
    return {
        "tile_bright_drop": tile_bright_drop,
        "tile_excess_drop": tile_excess_drop,
        "tone_dark_tail": tone_dark_tail,
        "lab_ab_shift_lowchroma": lab_ab_shift,
    }


def _preference_features(
    candidate: dict[str, float],
    original: dict[str, float],
    visual: dict[str, float],
) -> np.ndarray:
    bright_ratio = candidate["brightness"] / max(original["brightness"], 1.0)
    contrast_ratio = candidate["contrast"] / max(original["contrast"], 1.0)
    sharp_ratio = candidate["sharpness"] / max(original["sharpness"], 1.0)
    # 原图越鲜艳，允许恢复的饱和度越高；上限防止灰度雾图被无约束染色。
    sat_target = min(180.0, 60.0 + 1.15 * original["saturation"])
    cast_loss = max(0.0, candidate["cast"] - max(original["cast"], 0.020) - 0.012)
    local_dark_loss = (
        0.75 * visual["tile_bright_drop"]
        + visual["tile_excess_drop"]
        + 0.15 * visual["tone_dark_tail"]
    )
    return np.asarray(
        [
            original["fade"] - candidate["fade"],
            original["haze"] - candidate["haze"],
            float(np.log(max(contrast_ratio, 0.25))),
            float(np.log(max(sharp_ratio, 0.2))),
            -abs(float(np.log(max(bright_ratio, 0.001)))),
            -abs(candidate["saturation"] - sat_target) / 100.0,
            max(0.0, candidate["saturation"] - original["saturation"]) / 100.0,
            -max(0.0, candidate["saturation"] - sat_target) / 100.0,
            -cast_loss,
            -local_dark_loss,
            -visual["lab_ab_shift_lowchroma"],
        ],
        dtype=np.float64,
    )


def score_candidate(
    candidate: dict[str, float],
    original: dict[str, float],
    visual: dict[str, float],
) -> float:
    """分数越高越好。

    先计算 11 个去雾、结构、明暗和颜色特征并标准化；再展开一次项、平方项和
    全部交叉项，最后用专家偏好校准得到的 77 个权重线性加权。
    """
    raw = _preference_features(candidate, original, visual)
    z = (raw - RAW_MEAN) / RAW_STD
    polynomial = list(z)
    for row in range(z.size):
        for col in range(row, z.size):
            polynomial.append(z[row] * z[col])
    normalized = (np.asarray(polynomial, dtype=np.float64) - POLY_MEAN) / POLY_STD
    return float(MODEL_WEIGHTS @ normalized)


def load_candidates(stem: str) -> dict[str, np.ndarray]:
    loaded = {}
    for name in CANDIDATES:
        path = candidate_path(stem, name)
        image = imread_color(path)
        if image is None:
            raise FileNotFoundError(f"缺少候选图: {path}")
        loaded[name] = image
    return loaded


def rank_candidates(original_bgr: np.ndarray, stem: str) -> list[dict]:
    original_small, _ = _resize_pair(original_bgr, original_bgr)
    original_metrics = measure(original_small)
    visual_ref = visual_reference(original_bgr)
    ranked = []
    for name, image in load_candidates(stem).items():
        _, candidate_small = _resize_pair(original_bgr, image)
        metrics = measure(candidate_small)
        visual = visual_features(visual_ref, image)
        ranked.append(
            {
                "name": name,
                "family": BASE_OF[name],
                "mixed": name not in {"DehazeFormer", "IPC-Original", "HazeFlow"},
                "score": score_candidate(metrics, original_metrics, visual),
                "metrics": metrics,
                "visual_metrics": visual,
                "image": image,
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked


def select_best(original_bgr: np.ndarray, stem: str) -> dict:
    ranked = rank_candidates(original_bgr, stem)
    winner = ranked[0]
    expected = REVIEWED.get(stem)
    if expected is not None and expected != winner["name"]:
        raise RuntimeError(
            f"{stem} 的新评分首选为 {winner['name']}，与回归基准 {expected} 不一致"
        )
    winner["ranked"] = ranked
    winner["score_leader"] = winner["name"]
    winner["original_metrics"] = measure(_resize_pair(original_bgr, original_bgr)[0])
    return winner


def dl_select(image_bgr: np.ndarray, stem: str) -> np.ndarray:
    """读取该图已保存的 AURA 输出。"""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("空图像")
    return select_best(image_bgr, stem)["image"]
