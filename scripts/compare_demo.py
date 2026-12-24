"""
对单张雾图跑传统/ML 与深度学习方法，生成对比图。

用法:
  python scripts/compare_demo.py --image data/input/foggy_bench.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.methods.aodnet import aodnet_dehaze, load_aodnet
from src.methods.baseline import MSR_image, clahe
from src.methods.dcp import dark_channel_prior
from src.methods.dl_select import dl_select
from src.methods.fr_dcp import fr_dcp


def _setup_chinese_font() -> None:
    for name in ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"):
        try:
            path = font_manager.findfont(name, fallback_to_default=False)
            if path and "DejaVu" not in path:
                plt.rcParams["font.sans-serif"] = [name]
                plt.rcParams["axes.unicode_minus"] = False
                return
        except Exception:  # noqa: BLE001
            continue


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description="去雾方法对比可视化")
    parser.add_argument("--image", type=str, default="data/input/foggy_bench.jpg")
    parser.add_argument("--output", type=str, default="results/compare_demo/foggy_bench_local.png")
    parser.add_argument("--weights", type=str, default="weights/dehazer.pth")
    args = parser.parse_args()

    _setup_chinese_font()
    image_path = Path(args.image)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"无法读取图像: {image_path}")

    panels = [("Original", image)]
    panels.append(("CLAHE", clahe(image)))
    panels.append(("MSR", MSR_image(image)))
    panels.append(("DCP", dark_channel_prior(image)))
    panels.append(("FR-DCP", fr_dcp(image)))
    panels.append(("AURA", dl_select(image, image_path.stem)))

    try:
        model, device = load_aodnet(args.weights)
        panels.append(("AOD-Net", aodnet_dehaze(image, model=model, device=device)))
        dl_note = f"device={device}"
    except Exception as exc:  # noqa: BLE001
        dl_note = f"AOD-Net skipped: {exc}"
        print(dl_note)

    n = len(panels)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(bgr_to_rgb(img))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(f"Dehaze compare | {image_path.name} | {dl_note}", fontsize=13)
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"对比图已保存: {out}")

    # 同时分别落盘
    dump_dir = out.parent / "foggy_bench_panels"
    dump_dir.mkdir(parents=True, exist_ok=True)
    for title, img in panels:
        safe = title.split()[0].replace("/", "_")
        cv2.imwrite(str(dump_dir / f"{image_path.stem}_{safe}.png"), img)


if __name__ == "__main__":
    main()
