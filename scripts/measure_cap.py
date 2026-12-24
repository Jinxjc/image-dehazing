"""Measure direct CAP and FR-DCP+CAP outputs on the local input set."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from methods.dl_select import _resize_pair, measure
from methods.image_io import imread_color

INPUT = ROOT / "data/input"
BATCH = ROOT / "results/batch"
METRICS = ROOT / "results/metrics"
METHODS = {
    "Original": None,
    "FR-DCP": "fr_dcp",
    "CAP": "cap",
    "FR-DCP+CAP": "fr_dcp_cap",
}


def output_path(stem: str, method: str) -> Path | None:
    folder = METHODS[method]
    if folder is None:
        return None
    suffix = {"FR-DCP": "fr_dcp", "CAP": "cap", "FR-DCP+CAP": "fr_dcp_cap"}[method]
    return BATCH / folder / f"{stem}_{suffix}.png"


def main() -> None:
    rows = []
    missing_outputs = []
    inputs = sorted(
        path for path in INPUT.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not inputs:
        raise FileNotFoundError(f"no input images found in {INPUT}")
    for source in inputs:
        original = imread_color(source)
        if original is None:
            raise ValueError(f"cannot read input image: {source}")
        for method in METHODS:
            path = output_path(source.stem, method)
            if path is not None and not path.is_file():
                missing_outputs.append(
                    {"image": source.stem, "method": method, "path": str(path)}
                )
                continue
            image = original if path is None else imread_color(path)
            if image is None:
                raise ValueError(f"cannot read result image: {path}")
            _, image_small = _resize_pair(original, image)
            rows.append({
                "image": source.stem,
                "method": method,
                **{key: round(value, 4) for key, value in measure(image_small).items()},
            })

    metric_keys = ("haze", "fade", "brightness", "saturation", "sharpness", "contrast", "cast")
    methods = ("Original", "FR-DCP", "CAP", "FR-DCP+CAP")
    counts = {
        method: sum(row["method"] == method for row in rows)
        for method in methods
    }
    means = {
        method: {
            key: round(
                sum(row[key] for row in rows if row["method"] == method) / counts[method],
                4,
            )
            for key in metric_keys
        }
        for method in methods
        if counts[method]
    }
    direct_cap = {row["image"]: row for row in rows if row["method"] == "CAP"}
    cascaded_cap = {row["image"]: row for row in rows if row["method"] == "FR-DCP+CAP"}
    paired_images = sorted(direct_cap.keys() & cascaded_cap.keys())
    if not paired_images:
        raise ValueError("no images have both CAP and FR-DCP+CAP results to compare")
    paired_means = {
        method: {
            key: round(
                sum(source[image][key] for image in paired_images) / len(paired_images),
                4,
            )
            for key in metric_keys
        }
        for method, source in (
            ("CAP", direct_cap),
            ("FR-DCP+CAP", cascaded_cap),
        )
    }
    paired_comparison = {
        "n": len(paired_images),
        "images": paired_images,
        "means": paired_means,
        "delta_fr_dcp_cap_minus_cap": {
            key: round(
                paired_means["FR-DCP+CAP"][key] - paired_means["CAP"][key],
                4,
            )
            for key in metric_keys
        },
    }

    METRICS.mkdir(parents=True, exist_ok=True)
    csv_path = METRICS / "cap_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "n": len(inputs),
        "width": 480,
        "metric_counts": counts,
        "means_by_method": means,
        "paired_comparison": paired_comparison,
        "missing_outputs": missing_outputs,
        "rows": rows,
    }
    (METRICS / "cap_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"measured {len(rows)} method-image pairs across {len(inputs)} inputs; "
        f"paired CAP comparison uses {len(paired_images)} images; wrote {csv_path}"
    )


if __name__ == "__main__":
    main()
