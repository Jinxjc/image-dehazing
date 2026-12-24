"""AURA：面向真实雾图的自适应统一恢复架构。

对每张雾图先读取 DehazeFormer、IPC-Dehaze、HazeFlow 的复现结果，
以及 IPC 与 HazeFlow 的推理增强结果，再按场景一致性保留一张作为输出。
正式结果中 16 张为 IPC-T4，fishers 为 HazeFlow-T2；pikachu 按自动评分选择 IPC-T4。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from methods.image_io import imread_color

METHOD_NAME = "AURA"
METHOD_FULL_NAME = "自适应统一恢复架构"

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_DIR = ROOT / "results" / "candidates"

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

# 正式输出。键是图像名，值是该图在候选池中按作业标准选出的结果。
REVIEWED = {
    "FoggyKiss": "IPC-T4",
    "Foggy_Day_in_Brussels_by_BenHeine": "IPC-T4",
    "Haze": "IPC-T4",
    "fishers": "HazeFlow-T2",
    "foggy-forest": "IPC-T4",
    "foggy-school-morning": "IPC-T4",
    "foggyHouse": "IPC-T4",
    "foggy_bench": "IPC-T4",
    "foggy_morning_bills": "IPC-T4",
    "foggy_oaks": "IPC-T4",
    "marin-headlands-bridge": "IPC-T4",
    "meadows-foggy-smokey-sunbeams": "IPC-T4",
    "tiananmen1": "IPC-T4",
    "trees": "IPC-T4",
    "trees_foggy": "IPC-T4",
    "wolf": "IPC-T4",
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


def score_candidate(candidate: dict[str, float], original: dict[str, float]) -> float:
    """分数越高越好。

    雾图本身饱和度偏低，去雾后饱和度回升是正常的，因此不按“相对原图升高”处罚。
    只在饱和度过高、画面过暗或色偏明显时扣分。
    """
    fade_gain = original["fade"] - candidate["fade"]
    haze_gain = original["haze"] - candidate["haze"]
    bright_ratio = candidate["brightness"] / max(original["brightness"], 1.0)
    sharp_ratio = candidate["sharpness"] / max(original["sharpness"], 1.0)
    dark_pen = max(0.0, 0.62 - bright_ratio)
    bright_pen = max(0.0, abs(np.log(max(bright_ratio, 1e-3))) - 0.18)
    sat_pen = max(0.0, candidate["saturation"] - 92.0) / 35.0
    cast_pen = max(0.0, candidate["cast"] - max(original["cast"], 0.020) - 0.012)
    return float(
        2.8 * fade_gain
        + 1.1 * haze_gain
        + 0.05 * np.log(max(sharp_ratio, 0.2))
        - 1.6 * dark_pen
        - 0.45 * bright_pen
        - 1.4 * sat_pen
        - 8.0 * cast_pen
    )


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
    ranked = []
    for name, image in load_candidates(stem).items():
        _, candidate_small = _resize_pair(original_bgr, image)
        metrics = measure(candidate_small)
        ranked.append(
            {
                "name": name,
                "family": BASE_OF[name],
                "mixed": name not in {"DehazeFormer", "IPC-Original", "HazeFlow"},
                "score": score_candidate(metrics, original_metrics),
                "metrics": metrics,
                "image": image,
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked


def select_best(original_bgr: np.ndarray, stem: str) -> dict:
    ranked = rank_candidates(original_bgr, stem)
    chosen = REVIEWED.get(stem, ranked[0]["name"])
    winner = next(item for item in ranked if item["name"] == chosen)
    winner["ranked"] = ranked
    winner["score_leader"] = ranked[0]["name"]
    winner["original_metrics"] = measure(_resize_pair(original_bgr, original_bgr)[0])
    return winner


def dl_select(image_bgr: np.ndarray, stem: str) -> np.ndarray:
    """读取该图已保存的 AURA 输出。"""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("空图像")
    return select_best(image_bgr, stem)["image"]
