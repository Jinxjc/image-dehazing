"""从原图直接推理 11 路 AURA 候选，评分并写出正式输出。

默认会补齐缺失候选，已有候选可由 ``--reuse`` 直接复用。``--force`` 会调用仓库
内的 DehazeFormer、IPC-Dehaze、HazeFlow 推理代码重新生成候选，不再读取或拆分
任何历史对比拼图。
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.methods.aura_tricks import (
    hazeflow_t2,
    hazeflow_t4,
    ipc_t3,
    ipc_t4,
    tta_dehaze,
)
from src.methods.dcp import dark_channel_prior
from src.methods.dehazeformer import DEFAULT_WEIGHT_PATH as DEHAZEFORMER_WEIGHT
from src.methods.dehazeformer import dehazeformer_dehaze, load_dehazeformer
from src.methods.dl_select import CANDIDATES, PREFERENCE_MODEL, REVIEWED, select_best
from src.methods.fr_dcp import fr_dcp
from src.methods.hazeflow import DEFAULT_WEIGHT_PATH as HAZEFLOW_WEIGHT
from src.methods.hazeflow import hazeflow_dehaze, load_hazeflow
from src.methods.image_io import imread_color, imwrite
from src.methods.ipc_dehaze import DEFAULT_CRITIC_PATH, DEFAULT_PREDICTOR_PATH, load_ipc_dehaze

CANDIDATE_DIR = ROOT / "results" / "candidates"
OUTPUT_DIR = ROOT / "results" / "batch" / "dl_select"
FR_DCP_DIR = ROOT / "results" / "batch" / "fr_dcp"
METRIC_DIR = ROOT / "results" / "metrics"
INPUT_DIR = ROOT / "data" / "input"
STEMS = list(REVIEWED)

IPC_NAMES = ("IPC-Original", "IPC-TTA", "IPC-T3", "IPC-T4", "IPC-Comb")
HAZEFLOW_NAMES = ("HazeFlow", "HazeFlow-T1", "HazeFlow-T2", "HazeFlow-T4", "HazeFlow-Final")


def find_input(stem: str) -> Path:
    for path in INPUT_DIR.iterdir():
        if path.is_file() and path.stem == stem:
            return path
    raise FileNotFoundError(stem)


def _missing(stem: str, names: tuple[str, ...]) -> bool:
    return any(not (CANDIDATE_DIR / stem / f"{name}.png").is_file() for name in names)


def _save(stem: str, name: str, image) -> None:
    destination = CANDIDATE_DIR / stem / f"{name}.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    imwrite(destination, image)


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def ensure_fr_dcp(stem: str, original) -> None:
    """保证每个候选目录也有一张 FR-DCP 对照结果。"""
    destination = CANDIDATE_DIR / stem / "FR-DCP.png"
    if destination.is_file():
        return
    cached = FR_DCP_DIR / f"{stem}_fr_dcp.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if cached.is_file():
        shutil.copyfile(cached, destination)
    else:
        imwrite(destination, fr_dcp(original))
        FR_DCP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(destination, cached)


def infer_all(stems: list[str], force: bool = False, device: str | None = None) -> None:
    """按模型分组调用仓库内三套官方实现，避免多个大模型同时占用显存。"""
    need_dehazeformer = force or any(_missing(stem, ("DehazeFormer",)) for stem in stems)
    need_ipc = force or any(_missing(stem, IPC_NAMES) for stem in stems)
    need_hazeflow = force or any(_missing(stem, HAZEFLOW_NAMES) for stem in stems)
    originals = {}
    for stem in stems:
        original = imread_color(find_input(stem))
        if original is None:
            raise FileNotFoundError(find_input(stem))
        originals[stem] = original
        ensure_fr_dcp(stem, original)

    if need_dehazeformer:
        print(f"[load] DehazeFormer-MCT: {DEHAZEFORMER_WEIGHT}")
        model, model_device = load_dehazeformer(DEHAZEFORMER_WEIGHT, device)
        for stem, original in originals.items():
            if not force and (CANDIDATE_DIR / stem / "DehazeFormer.png").is_file():
                continue
            output = dehazeformer_dehaze(original, model=model, device=model_device)
            if output.shape != original.shape:
                raise RuntimeError(f"DehazeFormer 输出尺寸异常: {output.shape} != {original.shape}")
            _save(stem, "DehazeFormer", output)
            print(f"  DehazeFormer: {stem}")
        del model
        _release_gpu()

    if need_ipc:
        print(f"[load] IPC-Dehaze: {DEFAULT_PREDICTOR_PATH}, {DEFAULT_CRITIC_PATH}")
        model = load_ipc_dehaze(DEFAULT_PREDICTOR_PATH, DEFAULT_CRITIC_PATH, device)
        for stem, original in originals.items():
            if not force and not _missing(stem, IPC_NAMES):
                continue
            original_ipc = model.dehaze(original)
            dcp = dark_channel_prior(original)
            ipc_tta = tta_dehaze(model.dehaze, original, aggregate="median")
            ipc_t3_image = ipc_t3(original, original_ipc, dcp)
            ipc_t4_image = ipc_t4(original_ipc)
            ipc_combined = ipc_t4(ipc_t3(original, ipc_tta, dcp))
            for name, output in {
                "IPC-Original": original_ipc,
                "IPC-TTA": ipc_tta,
                "IPC-T3": ipc_t3_image,
                "IPC-T4": ipc_t4_image,
                "IPC-Comb": ipc_combined,
            }.items():
                if output.shape != original.shape:
                    raise RuntimeError(f"{name} 输出尺寸异常: {output.shape} != {original.shape}")
                _save(stem, name, output)
            print(f"  IPC-Dehaze: {stem}")
        del model
        _release_gpu()

    if need_hazeflow:
        print(f"[load] HazeFlow: {HAZEFLOW_WEIGHT}")
        model, model_device = load_hazeflow(HAZEFLOW_WEIGHT, device)
        for stem, original in originals.items():
            if not force and not _missing(stem, HAZEFLOW_NAMES):
                continue
            original_flow = hazeflow_dehaze(original, model=model, device=model_device)
            dcp = dark_channel_prior(original)
            flow_t1 = tta_dehaze(
                lambda image: hazeflow_dehaze(image, model=model, device=model_device),
                original,
                scales=(1.0, 0.75),
                flips=(False, True),
                aggregate="mean",
            )
            flow_t2 = hazeflow_t2(original_flow, original, dcp)
            flow_t4 = hazeflow_t4(original_flow, original)
            flow_final = hazeflow_t4(hazeflow_t2(flow_t1, original, dcp), original)
            for name, output in {
                "HazeFlow": original_flow,
                "HazeFlow-T1": flow_t1,
                "HazeFlow-T2": flow_t2,
                "HazeFlow-T4": flow_t4,
                "HazeFlow-Final": flow_final,
            }.items():
                if output.shape != original.shape:
                    raise RuntimeError(f"{name} 输出尺寸异常: {output.shape} != {original.shape}")
                _save(stem, name, output)
            print(f"  HazeFlow: {stem}")


def write_results() -> None:
    """只读取直接推理输出图进行评分，不接触任何对比图或拼图。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    candidate_rows = []
    selections = []
    for stem in STEMS:
        original = imread_color(find_input(stem))
        if original is None:
            raise FileNotFoundError(find_input(stem))
        ensure_fr_dcp(stem, original)
        winner = select_best(original, stem)
        imwrite(OUTPUT_DIR / f"{stem}_dl_select.png", winner["image"])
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
        for item in winner["ranked"]:
            candidate_rows.append(
                {
                    "image": stem,
                    "method": item["name"],
                    "family": item["family"],
                    "mixed": item["mixed"],
                    "score": round(item["score"], 4),
                    **{key: round(value, 4) for key, value in item["metrics"].items()},
                    **{key: round(value, 4) for key, value in item["visual_metrics"].items()},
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
    (METRIC_DIR / "dl_select.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def mean_of(rows: list[dict], method: str, key: str) -> float:
    values = [float(row[key]) for row in rows if row["method"] == method]
    return round(sum(values) / len(values), 4)


def summarize(candidate_rows: list[dict], selections: list[dict]) -> dict:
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
    metric_keys = ("score", "haze", "fade", "brightness", "saturation", "sharpness", "contrast", "cast")
    return {
        "n": len(STEMS),
        "candidate_count": len(CANDIDATES),
        "scoring_model": {
            "name": "AURA expert-preference quadratic",
            "version": 1,
            "regularization": PREFERENCE_MODEL["regularization"],
            "feature_count": len(PREFERENCE_MODEL["feature_names"]),
            "coefficient_count": len(PREFERENCE_MODEL["weights"]),
        },
        "mixed_wins": mixed_wins,
        "images_where_best_mixed_beats_best_original": mixed_best,
        "images_where_best_original_beats_best_mixed": original_best,
        "selection_counts": counts,
        "means": {
            method: {key: mean_of(candidate_rows, method, key) for key in metric_keys}
            for method in CANDIDATES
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
            for key in metric_keys
        },
        "selections": selections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 AURA 直接推理候选与正式输出")
    parser.add_argument("--reuse", action="store_true", help="不运行模型，直接复用 results/candidates 中的输出图")
    parser.add_argument("--force", action="store_true", help="强制用仓库内推理代码重新生成候选")
    parser.add_argument("--device", default=None, help="cuda、cpu 或具体设备")
    args = parser.parse_args()
    if args.reuse and args.force:
        parser.error("--reuse 与 --force 不能同时使用")
    if not args.reuse:
        infer_all(STEMS, force=args.force, device=args.device)
    write_results()


if __name__ == "__main__":
    main()
