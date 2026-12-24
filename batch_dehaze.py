"""
批量去雾入口。

用法:
  python batch_dehaze.py --input data/input --output results/batch --method dl_select
  python batch_dehaze.py --input data/input --output results/batch --method all
  python batch_dehaze.py --input data/input/foggy_bench.jpg --method aodnet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.methods.baseline import (
    MSR_image,
    SSR_image,
    clahe,
    gamma,
    hist,
    laplacian,
    log_transform,
)
from src.methods.cap import cap_dehaze, load_cap_model
from src.methods.dcp import dark_channel_prior
from src.methods.dl_select import dl_select
from src.methods.fr_dcp import fr_dcp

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
    "fr_dcp": fr_dcp,
}


def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def run_one(
    image_bgr,
    method: str,
    stem: str = "",
    aod_model=None,
    aod_device=None,
    cap_model=None,
    weight_path: str = "weights/dehazer.pth",
    deep_model=None,
    deep_device=None,
):
    if method == "aodnet":
        from src.methods.aodnet import aodnet_dehaze

        return aodnet_dehaze(image_bgr, weight_path=weight_path, model=aod_model, device=aod_device)
    if method == "dl_select":
        return dl_select(image_bgr, stem)
    if method == "dehazeformer":
        from src.methods.dehazeformer import dehazeformer_dehaze

        return dehazeformer_dehaze(image_bgr, model=deep_model, device=deep_device)
    if method == "ipc_dehaze":
        return deep_model.dehaze(image_bgr)
    if method == "hazeflow":
        from src.methods.hazeflow import hazeflow_dehaze

        return hazeflow_dehaze(image_bgr, model=deep_model, device=deep_device)
    if method == "cap":
        if cap_model is None:
            raise ValueError("CAP model missing; run scripts/train_cap.py first")
        return cap_dehaze(image_bgr, cap_model)
    if method == "fr_dcp_cap":
        if cap_model is None:
            raise ValueError("CAP model missing; run scripts/train_cap.py first")
        return cap_dehaze(fr_dcp(image_bgr), cap_model)
    if method not in TRADITIONAL_METHODS:
        raise ValueError(f"未知方法: {method}")
    return TRADITIONAL_METHODS[method](image_bgr)


def main() -> None:
    parser = argparse.ArgumentParser(description="图像去雾批量处理")
    parser.add_argument("--input", type=str, default="data/input", help="输入图片或目录")
    parser.add_argument("--output", type=str, default="results/batch", help="输出目录")
    parser.add_argument(
        "--method",
        type=str,
        default="dl_select",
        help="方法名: hist/laplacian/log/gamma/clahe/ssr/msr/dcp/fr_dcp/cap/fr_dcp_cap/dl_select/dehazeformer/ipc_dehaze/hazeflow/aodnet/all/compare_core",
    )
    parser.add_argument("--weights", type=str, default="weights/dehazer.pth", help="AOD-Net 权重路径")
    parser.add_argument("--cap-model", type=str, default="src/methods/cap_model.json", help="CAP 模型 JSON")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    images = collect_images(in_path)
    if not images:
        raise SystemExit(f"未找到图片: {in_path}")

    if args.method == "all":
        methods = list(TRADITIONAL_METHODS.keys()) + ["cap", "fr_dcp_cap", "dl_select", "aodnet"]
    elif args.method == "compare_core":
        methods = ["clahe", "msr", "dcp", "fr_dcp", "cap", "fr_dcp_cap", "dl_select", "aodnet"]
    else:
        methods = [args.method]

    aod_model = aod_device = None
    if "aodnet" in methods:
        from src.methods.aodnet import load_aodnet

        aod_model, aod_device = load_aodnet(args.weights)
    cap_model = (
        load_cap_model(Path(args.cap_model))
        if {"cap", "fr_dcp_cap"}.intersection(methods)
        else None
    )
    deep_model = deep_device = None
    if methods == ["dehazeformer"]:
        from src.methods.dehazeformer import load_dehazeformer

        deep_model, deep_device = load_dehazeformer()
    elif methods == ["ipc_dehaze"]:
        from src.methods.ipc_dehaze import load_ipc_dehaze

        deep_model = load_ipc_dehaze()
        deep_device = deep_model.device
    elif methods == ["hazeflow"]:
        from src.methods.hazeflow import load_hazeflow

        deep_model, deep_device = load_hazeflow()

    for img_path in images:
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[跳过] 无法读取: {img_path}")
            continue
        rel = img_path.name if in_path.is_file() else img_path.relative_to(in_path)
        stem = Path(rel).stem
        for method in methods:
            result = run_one(
                image,
                method,
                stem,
                aod_model,
                aod_device,
                cap_model,
                args.weights,
                deep_model,
                deep_device,
            )
            save_dir = out_root / method
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{stem}_{method}.png"
            cv2.imwrite(str(save_path), result)
            candidate_name = {
                "cap": "CAP.png",
                "fr_dcp_cap": "FR-DCP+CAP.png",
                "fr_dcp": "FR-DCP.png",
                "dehazeformer": "DehazeFormer.png",
                "ipc_dehaze": "IPC-Original.png",
                "hazeflow": "HazeFlow.png",
            }.get(method)
            if candidate_name:
                candidate_dir = out_root.parent / "candidates" / stem
                candidate_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(candidate_dir / candidate_name), result)
            print(f"[OK] {method}: {save_path}")


if __name__ == "__main__":
    main()
