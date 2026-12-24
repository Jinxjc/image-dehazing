"""在统一尺寸上统计本地方法、候选方法和 DL-Select。"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from methods.dl_select import CANDIDATES, REVIEWED, _resize_pair, measure
from methods.image_io import imread_color

INPUT = ROOT / "data" / "input"
METRIC = ROOT / "results" / "metrics"
BATCH = ROOT / "results" / "batch"
CASE = ROOT / "results" / "cases"
CAND = ROOT / "results" / "candidates"

# REVIEWED 现在是 17 张图的完整回归基准，不再额外追加 pikachu。
STEMS = list(REVIEWED)
LOCAL = {
    "CLAHE": BATCH / "clahe",
    "MSR": BATCH / "msr",
    "DCP": BATCH / "dcp",
    "FR-DCP": BATCH / "fr_dcp",
    "CAP": BATCH / "cap",
    "FR-DCP+CAP": BATCH / "fr_dcp_cap",
    "AOD-Net": BATCH / "aodnet",
    "DL-Select": BATCH / "dl_select",
}


def find_input(stem: str) -> Path:
    for path in INPUT.iterdir():
        if path.stem == stem:
            return path
    raise FileNotFoundError(stem)


def load_local(method: str, stem: str) -> np.ndarray:
    folder = LOCAL[method]
    suffix = method.lower().replace("-", "_")
    if method == "DL-Select":
        suffix = "dl_select"
    elif method == "FR-DCP":
        suffix = "fr_dcp"
    elif method == "AOD-Net":
        suffix = "aodnet"
    elif method == "DCP":
        suffix = "dcp"
    elif method == "CLAHE":
        suffix = "clahe"
    elif method == "MSR":
        suffix = "msr"
    elif method == "CAP":
        suffix = "cap"
    elif method == "FR-DCP+CAP":
        suffix = "fr_dcp_cap"
    path = folder / f"{stem}_{suffix}.png"
    image = imread_color(path)
    if image is None:
        raise FileNotFoundError(path)
    return image


def row_for(stem: str, method: str, original: np.ndarray, image: np.ndarray) -> dict:
    original_small, image_small = _resize_pair(original, image)
    metrics = measure(image_small)
    return {
        "image": stem,
        "method": method,
        **{key: round(value, 4) for key, value in metrics.items()},
    }


def main() -> None:
    rows = []
    for stem in STEMS:
        original = imread_color(find_input(stem))
        rows.append(row_for(stem, "Original", original, original))
        for method in LOCAL:
            rows.append(row_for(stem, method, original, load_local(method, stem)))
        for name in CANDIDATES:
            image = imread_color(CAND / stem / f"{name}.png")
            rows.append(row_for(stem, name, original, image))

    out_csv = METRIC / "all_methods.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    methods = ["Original", *LOCAL.keys(), *CANDIDATES]
    summary = {"n": len(STEMS), "width": 480, "means": {}, "per_image": {}}
    keys = ("haze", "fade", "brightness", "saturation", "sharpness", "contrast", "cast")
    for method in methods:
        chosen = [row for row in rows if row["method"] == method]
        summary["means"][method] = {
            key: round(sum(float(row[key]) for row in chosen) / len(chosen), 4) for key in keys
        }
    for stem in STEMS:
        summary["per_image"][stem] = {
            row["method"]: {key: row[key] for key in keys}
            for row in rows
            if row["image"] == stem and row["method"] in {"Original", "DCP", "FR-DCP", "CAP", "FR-DCP+CAP", "AOD-Net", "DehazeFormer", "IPC-Original", "IPC-T4", "HazeFlow", "DL-Select"}
        }
    (METRIC / "all_methods.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["means"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
