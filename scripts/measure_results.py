"""统一测量本地方法、AURA 候选和 CAP 专题数据。

一次运行同时生成：
- ``all_methods.csv/json``：全部方法在宽 480 统一口径下的指标；
- ``cap_comparison.csv/json``：原图、FR-DCP、CAP、FR-DCP+CAP 的配对比较。

所有输出图都来自 ``results/batch`` 或 ``results/candidates`` 的直接推理结果，
不读取任何对比拼图或 ``results/cases``。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.methods.dl_select import CANDIDATES, REVIEWED, _resize_pair, measure
from src.methods.image_io import imread_color

INPUT = ROOT / "data" / "input"
METRIC = ROOT / "results" / "metrics"
BATCH = ROOT / "results" / "batch"
CAND = ROOT / "results" / "candidates"
STEMS = list(REVIEWED)
METRIC_KEYS = ("haze", "fade", "brightness", "saturation", "sharpness", "contrast", "cast")

LOCAL = {
    "CLAHE": (BATCH / "clahe", "clahe"),
    "MSR": (BATCH / "msr", "msr"),
    "DCP": (BATCH / "dcp", "dcp"),
    "FR-DCP": (BATCH / "fr_dcp", "fr_dcp"),
    "CAP": (BATCH / "cap", "cap"),
    "FR-DCP+CAP": (BATCH / "fr_dcp_cap", "fr_dcp_cap"),
    "AOD-Net": (BATCH / "aodnet", "aodnet"),
    "DL-Select": (BATCH / "dl_select", "dl_select"),
}


def find_input(stem: str) -> Path:
    for path in INPUT.iterdir():
        if path.is_file() and path.stem == stem:
            return path
    raise FileNotFoundError(stem)


def load_local(method: str, stem: str):
    folder, suffix = LOCAL[method]
    path = folder / f"{stem}_{suffix}.png"
    image = imread_color(path)
    if image is None:
        raise FileNotFoundError(path)
    return image


def measure_row(stem: str, method: str, original, image) -> dict:
    _, image_small = _resize_pair(original, image)
    metrics = measure(image_small)
    return {
        "image": stem,
        "method": method,
        **{key: round(value, 4) for key, value in metrics.items()},
    }


def method_means(rows: list[dict], methods: tuple[str, ...] | list[str]) -> dict:
    result = {}
    for method in methods:
        chosen = [row for row in rows if row["method"] == method]
        if chosen:
            result[method] = {
                key: round(sum(float(row[key]) for row in chosen) / len(chosen), 4)
                for key in METRIC_KEYS
            }
    return result


def write_cap_comparison(rows: list[dict]) -> None:
    """从同一次测量结果写出 CAP 与 FR-DCP+CAP 配对统计。"""
    cap_methods = ("Original", "FR-DCP", "CAP", "FR-DCP+CAP")
    cap_rows = [row for row in rows if row["method"] in cap_methods]
    means = method_means(cap_rows, cap_methods)
    direct = {row["image"]: row for row in cap_rows if row["method"] == "CAP"}
    cascaded = {row["image"]: row for row in cap_rows if row["method"] == "FR-DCP+CAP"}
    paired_images = sorted(direct.keys() & cascaded.keys())
    if not paired_images:
        raise ValueError("没有同时包含 CAP 与 FR-DCP+CAP 的图像")
    paired_means = {
        method: {
            key: round(
                sum(float(source[image][key]) for image in paired_images) / len(paired_images),
                4,
            )
            for key in METRIC_KEYS
        }
        for method, source in (("CAP", direct), ("FR-DCP+CAP", cascaded))
    }
    paired = {
        "n": len(paired_images),
        "images": paired_images,
        "means": paired_means,
        "delta_fr_dcp_cap_minus_cap": {
            key: round(paired_means["FR-DCP+CAP"][key] - paired_means["CAP"][key], 4)
            for key in METRIC_KEYS
        },
    }
    csv_path = METRIC / "cap_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cap_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cap_rows)
    summary = {
        "n": len(STEMS),
        "width": 480,
        "metric_counts": {
            method: sum(row["method"] == method for row in cap_rows) for method in cap_methods
        },
        "means_by_method": means,
        "paired_comparison": paired,
        "missing_outputs": [],
        "rows": cap_rows,
    }
    (METRIC / "cap_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    rows = []
    for stem in STEMS:
        original = imread_color(find_input(stem))
        rows.append(measure_row(stem, "Original", original, original))
        for method in LOCAL:
            rows.append(measure_row(stem, method, original, load_local(method, stem)))
        for name in CANDIDATES:
            image = imread_color(CAND / stem / f"{name}.png")
            if image is None:
                raise FileNotFoundError(CAND / stem / f"{name}.png")
            rows.append(measure_row(stem, name, original, image))

    with (METRIC / "all_methods.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    methods = ["Original", *LOCAL, *CANDIDATES]
    summary = {
        "n": len(STEMS),
        "width": 480,
        "means": method_means(rows, methods),
        "per_image": {},
    }
    selected_methods = {
        "Original",
        "DCP",
        "FR-DCP",
        "CAP",
        "FR-DCP+CAP",
        "AOD-Net",
        "DehazeFormer",
        "IPC-Original",
        "IPC-T4",
        "HazeFlow",
        "DL-Select",
    }
    for stem in STEMS:
        summary["per_image"][stem] = {
            row["method"]: {key: row[key] for key in METRIC_KEYS}
            for row in rows
            if row["image"] == stem and row["method"] in selected_methods
        }
    (METRIC / "all_methods.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_cap_comparison(rows)
    print(json.dumps(summary["means"], ensure_ascii=False, indent=2))
    print("CAP comparison:", METRIC / "cap_comparison.csv")


if __name__ == "__main__":
    main()
