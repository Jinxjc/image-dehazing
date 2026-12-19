"""批量对比原 DCP 与优化暗通道去雾。"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from methods.dcp import dark_channel_prior, _dark_channel
from methods.dcp_opt import optimized_dark_channel_prior

SRC = Path(r"E:\cv_pj\experiments\ipc_dehaze\images")
OUT = Path(r"E:\cv_pj\data\output\dcp_opt_compare")
SKIP = {"pikachu.png"}


def metrics(image_bgr: np.ndarray) -> dict[str, float]:
    img = image_bgr.astype(np.float32) / 255.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "saturation": float(hsv[:, :, 1].mean()),
        "haze": float(_dark_channel(img, 15).mean()),
    }


def make_strip(original: np.ndarray, dcp: np.ndarray, opt: np.ndarray, title: str) -> np.ndarray:
    h = 280
    panels = []
    for name, im in (("Original", original), ("DCP", dcp), ("DCP-Opt", opt)):
        scale = h / im.shape[0]
        resized = cv2.resize(im, (int(im.shape[1] * scale), h), interpolation=cv2.INTER_AREA)
        canvas = np.full((h + 36, resized.shape[1], 3), 255, dtype=np.uint8)
        canvas[36:] = resized
        cv2.putText(canvas, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        panels.append(canvas)
    strip = np.concatenate(panels, axis=1)
    header = np.full((34, strip.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(header, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return np.concatenate([header, strip], axis=0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dcp").mkdir(exist_ok=True)
    (OUT / "dcp_opt").mkdir(exist_ok=True)
    (OUT / "strips").mkdir(exist_ok=True)

    rows = []
    images = sorted(p for p in SRC.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.name not in SKIP)
    for path in images:
        original = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if original is None:
            print(f"[skip] {path.name}")
            continue
        dcp = dark_channel_prior(original)
        opt = optimized_dark_channel_prior(original)
        stem = path.stem
        cv2.imwrite(str(OUT / "dcp" / f"{stem}_dcp.png"), dcp)
        cv2.imwrite(str(OUT / "dcp_opt" / f"{stem}_dcp_opt.png"), opt)
        strip = make_strip(original, dcp, opt, path.name)
        cv2.imwrite(str(OUT / "strips" / f"{stem}_compare.png"), strip)
        row = {
            "image": path.name,
            "original": metrics(original),
            "dcp": metrics(dcp),
            "dcp_opt": metrics(opt),
        }
        rows.append(row)
        print(
            f"[OK] {path.name}  haze {row['original']['haze']:.3f} -> "
            f"dcp {row['dcp']['haze']:.3f} / opt {row['dcp_opt']['haze']:.3f}  "
            f"bright dcp {row['dcp']['brightness']:.1f} / opt {row['dcp_opt']['brightness']:.1f}"
        )

    summary = {
        "n": len(rows),
        "mean_haze_original": float(np.mean([r["original"]["haze"] for r in rows])),
        "mean_haze_dcp": float(np.mean([r["dcp"]["haze"] for r in rows])),
        "mean_haze_opt": float(np.mean([r["dcp_opt"]["haze"] for r in rows])),
        "mean_brightness_original": float(np.mean([r["original"]["brightness"] for r in rows])),
        "mean_brightness_dcp": float(np.mean([r["dcp"]["brightness"] for r in rows])),
        "mean_brightness_opt": float(np.mean([r["dcp_opt"]["brightness"] for r in rows])),
        "mean_sharpness_dcp": float(np.mean([r["dcp"]["sharpness"] for r in rows])),
        "mean_sharpness_opt": float(np.mean([r["dcp_opt"]["sharpness"] for r in rows])),
        "mean_saturation_dcp": float(np.mean([r["dcp"]["saturation"] for r in rows])),
        "mean_saturation_opt": float(np.mean([r["dcp_opt"]["saturation"] for r in rows])),
        "rows": rows,
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("summary", json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
