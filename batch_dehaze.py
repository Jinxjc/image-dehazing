"""
批量去雾入口。

用法:
  python batch_dehaze.py --input data/input --output data/output --method dcp
  python batch_dehaze.py --input data/input --output data/output --method all
  python batch_dehaze.py --input data/input/foggy_bench.jpg --method aodnet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from methods.aodnet import aodnet_dehaze, load_aodnet
from methods.baseline import (
    MSR_image,
    SSR_image,
    clahe,
    gamma,
    hist,
    laplacian,
    log_transform,
)
from methods.dcp import dark_channel_prior
from methods.dcp_opt import optimized_dark_channel_prior

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

TRADITIONAL_METHODS = {
    "hist": hist,
    "laplacian": laplacian,
    "log": log_transform,
    "gamma": gamma,
    "clahe": clahe,
    "ssr": SSR_image,
    "msr": MSR_image,
    "dcp": dark_channel_prior,
    "dcp_opt": optimized_dark_channel_prior,
}


def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def run_one(image_bgr, method: str, aod_model=None, aod_device=None, weight_path: str = "weights/dehazer.pth"):
    if method == "aodnet":
        return aodnet_dehaze(image_bgr, weight_path=weight_path, model=aod_model, device=aod_device)
    if method not in TRADITIONAL_METHODS:
        raise ValueError(f"未知方法: {method}")
    return TRADITIONAL_METHODS[method](image_bgr)


def main() -> None:
    parser = argparse.ArgumentParser(description="图像去雾批量处理")
    parser.add_argument("--input", type=str, default="data/input", help="输入图片或目录")
    parser.add_argument("--output", type=str, default="data/output", help="输出目录")
    parser.add_argument(
        "--method",
        type=str,
        default="dcp",
        help="方法名: hist/laplacian/log/gamma/clahe/ssr/msr/dcp/dcp_opt/aodnet/all/compare_core",
    )
    parser.add_argument("--weights", type=str, default="weights/dehazer.pth", help="AOD-Net 权重路径")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    images = collect_images(in_path)
    if not images:
        raise SystemExit(f"未找到图片: {in_path}")

    if args.method == "all":
        methods = list(TRADITIONAL_METHODS.keys()) + ["aodnet"]
    elif args.method == "compare_core":
        methods = ["clahe", "msr", "dcp", "dcp_opt", "aodnet"]
    else:
        methods = [args.method]

    aod_model = aod_device = None
    if "aodnet" in methods:
        aod_model, aod_device = load_aodnet(args.weights)

    for img_path in images:
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[跳过] 无法读取: {img_path}")
            continue
        rel = img_path.name if in_path.is_file() else img_path.relative_to(in_path)
        stem = Path(rel).stem
        for method in methods:
            result = run_one(image, method, aod_model, aod_device, args.weights)
            save_dir = out_root / method
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{stem}_{method}.png"
            cv2.imwrite(str(save_path), result)
            print(f"[OK] {method}: {save_path}")


if __name__ == "__main__":
    main()
