"""从既有对比拼图整理恢复分支，并生成 DL-Select 的最终结果。"""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from methods.dl_select import CANDIDATES, PREFERENCE_MODEL, REVIEWED, measure, select_best
from methods.image_io import imread_color, imwrite

SOURCE_COMMIT = "c8016f3d987e7eb0b3bae16c549be2375823f72b"
CANDIDATE_DIR = ROOT / "results" / "candidates"
OUTPUT_DIR = ROOT / "results" / "batch" / "dl_select"
METRIC_DIR = ROOT / "results" / "metrics"
CASE_DIR = ROOT / "results" / "cases"
INPUT_DIR = ROOT / "data" / "input"

STEMS = [
    "FoggyKiss",
    "Foggy_Day_in_Brussels_by_BenHeine",
    "Haze",
    "fishers",
    "foggy-forest",
    "foggy-school-morning",
    "foggyHouse",
    "foggy_bench",
    "foggy_morning_bills",
    "foggy_oaks",
    "marin-headlands-bridge",
    "meadows-foggy-smokey-sunbeams",
    "tiananmen1",
    "trees",
    "trees_foggy",
    "wolf",
    "pikachu",
]

IPC_LABELS = [
    "Original",
    "DCP",
    "AOD-Net",
    "IPC-Original",
    "IPC-TTA",
    "IPC-T3",
    "IPC-T4",
    "IPC-Comb",
    "DehazeFormer",
]
# 对比拼图裁出后，这三张仍带着原图相框或底部署名。坐标是拼图单元格去掉标题栏之后的内容区。
PANEL_CROP = {
    "FoggyKiss": (2, 0, 495, 330),
    "foggy_oaks": (9, 0, 511, 336),
    "marin-headlands-bridge": (1, 0, 491, 315),
}

# HazeFlow 拼图和 DehazeFormer 案例图的尺寸与 IPC 拼图不同，相框要按各自尺寸裁。
FRAME_CROP = {
    ("FoggyKiss", "dehazeformer"): (12, 12, 507, 343),
    ("foggy_oaks", "dehazeformer"): (9, 0, 511, 336),
    ("marin-headlands-bridge", "dehazeformer"): (14, 1, 503, 314),
    ("FoggyKiss", "hazeflow"): (2, 1, 424, 278),
    ("foggy_oaks", "hazeflow"): (2, 2, 423, 282),
    ("marin-headlands-bridge", "hazeflow"): (11, 0, 425, 271),
}

HF_LABELS = [
    "Original",
    "DCP",
    "AOD-Net",
    "DehazeFormer",
    "HazeFlow",
    "HazeFlow-T1",
    "HazeFlow-T2",
    "HazeFlow-T4",
    "HazeFlow-Final",
]


def find_input(stem: str) -> Path:
    for path in INPUT_DIR.iterdir():
        if path.stem == stem:
            return path
    raise FileNotFoundError(stem)


def git_image(spec: str) -> Image.Image:
    data = subprocess.check_output(["git", "show", spec], cwd=ROOT)
    return Image.open(io.BytesIO(data)).convert("RGB")


def split_panels(strip: Image.Image, labels: list[str]) -> dict[str, Image.Image]:
    arr = np.asarray(strip)
    height, width = arr.shape[:2]
    cell_h, cell_w = height // 3, width // 3
    panels = {}
    for index, label in enumerate(labels):
        row, col = divmod(index, 3)
        cell = arr[row * cell_h : (row + 1) * cell_h, col * cell_w : (col + 1) * cell_w]
        gray = cell.mean(axis=2)
        header = 0
        seen_bar = False
        for y in range(min(70, cell.shape[0] // 3)):
            mean = float(gray[y].mean())
            if mean < 70:
                seen_bar = True
                header = y + 1
            elif seen_bar and mean <= 100:
                header = y + 1
            elif seen_bar and mean > 100:
                break
        panels[label] = trim_border(Image.fromarray(cell[header:, :, :]))
    return panels


def trim_border(image: Image.Image) -> Image.Image:
    """去掉对比拼图里残留的黑边、白边和底部署名条。"""
    arr = np.asarray(image)
    gray = arr.mean(axis=2)
    height, width = gray.shape

    def is_border(line: np.ndarray) -> bool:
        mean = float(line.mean())
        return (mean < 28 or mean > 232) and float(line.std()) < 18

    top = 0
    while top < height // 8 and is_border(gray[top]):
        top += 1
    bottom = height
    while bottom > height * 7 // 8 and is_border(gray[bottom - 1]):
        bottom -= 1
    left = 0
    while left < width // 8 and is_border(gray[:, left]):
        left += 1
    right = width
    while right > width * 7 // 8 and is_border(gray[:, right - 1]):
        right -= 1
    if right - left < width * 0.7 or bottom - top < height * 0.7:
        return image
    return Image.fromarray(arr[top:bottom, left:right])


def crop_frame(stem: str, kind: str, image: Image.Image) -> Image.Image:
    box = FRAME_CROP.get((stem, kind))
    if box is None:
        return image
    x0, y0, x1, y1 = box
    if image.size == (x1 - x0, y1 - y0) or image.width < x1 or image.height < y1:
        return image
    return image.crop(box)


def crop_letterbox(stem: str, image: Image.Image, original: Image.Image | None = None) -> Image.Image:
    box = PANEL_CROP.get(stem)
    if box is None:
        return image
    x0, y0, x1, y1 = box
    if image.size == (x1 - x0, y1 - y0) or image.width < x1 or image.height < y1:
        return image
    return image.crop(box)


def recrop_saved() -> None:
    """候选图已经抽出时，只补做相框裁切，不再重新拆对比拼图。"""
    for stem in STEMS:
        original = Image.open(find_input(stem)).convert("RGB")
        dest = CANDIDATE_DIR / stem
        for name in CANDIDATES:
            path = dest / f"{name}.png"
            image = Image.open(path).convert("RGB")
            crop_letterbox(stem, image, original).save(path)
        for case_name, source in (("ipc_dehaze.png", "IPC-Original.png"), ("hazeflow.png", "HazeFlow.png")):
            image = Image.open(dest / source).convert("RGB")
            image.save(CASE_DIR / stem / case_name)
        print(f"recropped {stem}")


def extract_candidates() -> None:
    for stem in STEMS:
        dest = CANDIDATE_DIR / stem
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        ipc = split_panels(git_image(f"{SOURCE_COMMIT}:docs/pj_ipc/{stem}_compare.png"), IPC_LABELS)
        hazeflow = split_panels(git_image(f"{SOURCE_COMMIT}:docs/pj_hazeflow/{stem}_compare.png"), HF_LABELS)
        dehazeformer = crop_frame(
            stem, "dehazeformer", Image.open(CASE_DIR / stem / "dehazeformer.png").convert("RGB")
        )
        dehazeformer.save(CASE_DIR / stem / "dehazeformer.png")
        saved = {
            "DehazeFormer": dehazeformer,
            "IPC-Original": ipc["IPC-Original"],
            "IPC-TTA": ipc["IPC-TTA"],
            "IPC-T3": ipc["IPC-T3"],
            "IPC-T4": ipc["IPC-T4"],
            "IPC-Comb": ipc["IPC-Comb"],
            "HazeFlow": hazeflow["HazeFlow"],
            "HazeFlow-T1": hazeflow["HazeFlow-T1"],
            "HazeFlow-T2": hazeflow["HazeFlow-T2"],
            "HazeFlow-T4": hazeflow["HazeFlow-T4"],
            "HazeFlow-Final": hazeflow["HazeFlow-Final"],
        }
        for name, image in saved.items():
            if name != "DehazeFormer":
                image = crop_letterbox(stem, image)
            if name.startswith("HazeFlow"):
                image = crop_frame(stem, "hazeflow", image)
            image.save(dest / f"{name}.png")
        Image.open(dest / "IPC-Original.png").save(CASE_DIR / stem / "ipc_dehaze.png")
        Image.open(dest / "HazeFlow.png").save(CASE_DIR / stem / "hazeflow.png")
        print(f"extracted {stem}")


def write_results() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    candidate_rows = []
    selections = []
    for stem in STEMS:
        original = imread_color(find_input(stem))
        winner = select_best(original, stem)
        out_path = OUTPUT_DIR / f"{stem}_dl_select.png"
        imwrite(out_path, winner["image"])
        selections.append(
            {
                "image": stem,
                "selected": winner["name"],
                "family": winner["family"],
                "mixed": winner["mixed"],
                "reviewed": stem in REVIEWED,
                "score": round(winner["score"], 4),
                "score_leader": winner["score_leader"],
                "score_leader_score": round(winner["ranked"][0]["score"], 4),
                "scoring_model": "aura-expert-preference-quadratic-v1",
            }
        )
        original_metrics = winner["original_metrics"]
        rows.append({"image": stem, "method": "Original", **{k: round(v, 4) for k, v in original_metrics.items()}})
        for item in winner["ranked"]:
            record = {
                "image": stem,
                "method": item["name"],
                "family": item["family"],
                "mixed": item["mixed"],
                "score": round(item["score"], 4),
                **{k: round(v, 4) for k, v in item["metrics"].items()},
                **{k: round(v, 4) for k, v in item["visual_metrics"].items()},
            }
            candidate_rows.append(record)
        rows.append(
            {
                "image": stem,
                "method": "DL-Select",
                "selected": winner["name"],
                **{k: round(v, 4) for k, v in winner["metrics"].items()},
            }
        )
        print(f"{stem}: {winner['name']} ({winner['score']:.3f})")

    with (METRIC_DIR / "dl_select_selection.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selections[0].keys()))
        writer.writeheader()
        writer.writerows(selections)

    with (METRIC_DIR / "candidates.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(candidate_rows)

    summary = summarize(candidate_rows, selections)
    (METRIC_DIR / "dl_select.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def mean_of(rows: list[dict], method: str, key: str) -> float:
    values = [float(row[key]) for row in rows if row["method"] == method]
    return round(sum(values) / len(values), 4)


def summarize(candidate_rows: list[dict], selections: list[dict]) -> dict:
    methods = list(CANDIDATES)
    counts: dict[str, int] = {}
    for item in selections:
        counts[item["selected"]] = counts.get(item["selected"], 0) + 1
    mixed_wins = sum(1 for item in selections if item["mixed"])
    original_best = 0
    mixed_best = 0
    for stem in STEMS:
        rows = [row for row in candidate_rows if row["image"] == stem]
        best_original = max((row for row in rows if not row["mixed"]), key=lambda row: row["score"])
        best_mixed = max((row for row in rows if row["mixed"]), key=lambda row: row["score"])
        if best_mixed["score"] > best_original["score"]:
            mixed_best += 1
        else:
            original_best += 1
    return {
        "n": len(STEMS),
        "candidate_count": len(methods),
        "mixed_wins": mixed_wins,
        "scoring_model": {
            "name": "AURA expert-preference quadratic",
            "version": 1,
            "regularization": PREFERENCE_MODEL["regularization"],
            "feature_count": len(PREFERENCE_MODEL["feature_names"]),
            "coefficient_count": len(PREFERENCE_MODEL["weights"]),
        },
        "images_where_best_mixed_beats_best_original": mixed_best,
        "images_where_best_original_beats_best_mixed": original_best,
        "selection_counts": counts,
        "means": {
            method: {
                key: mean_of(candidate_rows, method, key)
                for key in ("score", "haze", "fade", "brightness", "saturation", "sharpness", "contrast", "cast")
            }
            for method in methods
        },
        "dl_select_mean": {
            key: round(
                sum(
                    float(row[key])
                    for item in selections
                    for row in candidate_rows
                    if row["image"] == item["image"] and row["method"] == item["selected"]
                )
                / len(selections),
                4,
            )
            for key in ("score", "haze", "fade", "brightness", "saturation", "sharpness", "contrast", "cast")
        },
        "selections": selections,
    }


def main() -> None:
    if "--reuse" not in sys.argv:
        extract_candidates()
    write_results()
    measure(np.zeros((32, 32, 3), np.uint8))


if __name__ == "__main__":
    main()
