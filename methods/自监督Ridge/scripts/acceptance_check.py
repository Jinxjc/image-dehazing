#!/usr/bin/env python3
"""End-to-end acceptance check for the adaptive multi-scale DCP baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dehaze_baseline import (
    DehazeConfig,
    box_filter,
    dark_channel,
    load_rgb_image,
    save_rgb_image,
)
from dehaze_baseline import dehaze_array


def entropy(gray: np.ndarray, bins: int = 256) -> float:
    """Return grayscale intensity entropy in bits."""

    histogram, _ = np.histogram(gray, bins=bins, range=(0.0, 1.0))
    probability = histogram.astype(np.float64) / max(histogram.sum(), 1)
    probability = probability[probability > 0]
    return float(-(probability * np.log2(probability)).sum())


def image_metrics(image: np.ndarray) -> dict[str, float]:
    """Compute basic no-reference diagnostics, not PSNR/SSIM."""

    gray = (
        0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    )
    # Local luminance variation is a better haze diagnostic than global
    # standard deviation: classic DCP can darken the whole image while making
    # local structures much clearer.
    local_mean = box_filter(gray, radius=30)
    local_contrast = float(np.sqrt(np.mean((gray - local_mean) ** 2)))
    saturation = image.max(axis=2) - image.min(axis=2)
    return {
        "mean_brightness": round(float(gray.mean()), 6),
        "rms_contrast": round(float(gray.std()), 6),
        "local_contrast": round(local_contrast, 6),
        "entropy_bits": round(entropy(gray), 6),
        "dark_channel_mean": round(float(dark_channel(image, 15).mean()), 6),
        "saturation_mean": round(float(saturation.mean()), 6),
        "black_clip_ratio": round(float(np.mean(image <= 1.0 / 255.0)), 6),
        "white_clip_ratio": round(float(np.mean(image >= 254.0 / 255.0)), 6),
    }


def to_pil(image: np.ndarray) -> Image.Image:
    array = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def add_label(panel: Image.Image, label: str) -> Image.Image:
    """Add a top label bar to a comparison panel."""

    bar_height = 34
    result = Image.new("RGB", (panel.width, panel.height + bar_height), "#171717")
    result.paste(panel, (0, bar_height))
    draw = ImageDraw.Draw(result)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    box = draw.textbbox((0, 0), label, font=font)
    text_width = box[2] - box[0]
    draw.text(
        ((panel.width - text_width) // 2, 6),
        label,
        fill="white",
        font=font,
    )
    return result


def transmission_visual(transmission: np.ndarray) -> Image.Image:
    """Create a blue-to-red false-color transmission visualization."""

    t = np.clip(transmission, 0.0, 1.0)
    # Smooth RGB gradient: low transmission is dark blue, high is warm yellow.
    red = np.clip(1.65 * t - 0.15, 0.0, 1.0)
    green = np.clip(1.55 * t - 0.10, 0.0, 1.0)
    blue = np.clip(0.25 + 0.80 * t, 0.0, 1.0)
    rgb = np.stack([red, green, blue], axis=2)
    return to_pil(rgb)


def make_comparison(
    original: np.ndarray,
    result,
    output_path: Path,
) -> None:
    panels = [
        add_label(to_pil(original), "Original (hazy)"),
        add_label(to_pil(result.physical_image), "Multi-scale DCP (pre-gamma)"),
        add_label(to_pil(result.image), "Adaptive gamma (final)"),
        add_label(transmission_visual(result.transmission), "Transmission map"),
    ]
    canvas = Image.new(
        "RGB", (sum(panel.width for panel in panels), panels[0].height), "black"
    )
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width
    canvas.save(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--expected-sha256",
        help="Optional SHA-256 digest the input image is expected to have",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_bytes = args.input.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    original = load_rgb_image(args.input)
    config = DehazeConfig()
    config.validate()

    started = time.perf_counter()
    result = dehaze_array(original, config)
    elapsed = time.perf_counter() - started

    output_image = args.output_dir / "foggy_bench_adaptive_dcp.png"
    comparison_image = args.output_dir / "comparison.png"
    save_rgb_image(result.image, output_image)
    make_comparison(original, result, comparison_image)

    before = image_metrics(original)
    physical = image_metrics(result.physical_image)
    after = image_metrics(result.image)
    changed = float(np.mean(np.abs(result.image - original)))
    checks = {
        "hash_matches": (
            digest.lower() == args.expected_sha256.lower()
            if args.expected_sha256
            else True
        ),
        "dimensions_match": result.image.shape == original.shape,
        "output_is_rgb": result.image.ndim == 3 and result.image.shape[2] == 3,
        "finite_values": bool(np.isfinite(result.image).all()),
        "range_is_valid": bool(
            result.image.min() >= 0.0 and result.image.max() <= 1.0
        ),
        "image_changed": changed > 0.01,
        "local_contrast_increased": (
            after["local_contrast"] > before["local_contrast"] * 1.15
        ),
        "dark_channel_reduced": (
            after["dark_channel_mean"] < before["dark_channel_mean"] * 0.80
        ),
        "transmission_in_range": bool(
            result.transmission.min() >= config.t_min - 1e-6
            and result.transmission.max() <= 1.0 + 1e-6
        ),
        "transmission_not_constant": float(result.transmission.std()) > 0.02,
        "clipping_is_limited": (
            after["black_clip_ratio"] + after["white_clip_ratio"] < 0.15
        ),
        "at_least_four_dark_channel_scales": (
            len(config.dark_channel_sizes) >= 4
            and len(result.scale_dark_channels) == len(config.dark_channel_sizes)
            and len(set(config.dark_channel_sizes)) >= 4
        ),
        "adaptive_gamma_was_solved": (
            config.gamma_min - 1e-6
            <= result.gamma
            <= config.gamma_max + 1e-6
        ),
        "adaptive_gamma_lifted_shadows": (
            after["mean_brightness"] > physical["mean_brightness"] * 1.10
        ),
        "brightness_remains_below_source": (
            after["mean_brightness"] <= before["mean_brightness"] + 1e-6
        ),
    }
    passed = all(checks.values())
    report = {
        "input": str(args.input.resolve()),
        "sha256": digest,
        "width": int(original.shape[1]),
        "height": int(original.shape[0]),
        "elapsed_seconds": round(elapsed, 6),
        "config": {
            "dark_channel_sizes": list(config.dark_channel_sizes),
            "dark_channel_weights": list(config.dark_channel_weights),
            "guided_radius": config.guided_radius,
            "guided_eps": config.guided_eps,
            "omega": config.omega,
            "t_min": config.t_min,
            "atmospheric_percentile": config.atmospheric_percentile,
            "refine_transmission": config.refine_transmission,
            "adaptive_gamma": config.adaptive_gamma,
            "gamma_strength": config.gamma_strength,
            "gamma_min": config.gamma_min,
            "gamma_max": config.gamma_max,
        },
        "adaptive_gamma": round(float(result.gamma), 6),
        "atmospheric_light_rgb": [
            round(float(value), 6) for value in result.atmospheric_light
        ],
        "transmission": {
            "min": round(float(result.transmission.min()), 6),
            "max": round(float(result.transmission.max()), 6),
            "mean": round(float(result.transmission.mean()), 6),
            "std": round(float(result.transmission.std()), 6),
        },
        "mean_absolute_change": round(changed, 6),
        "metrics_before": before,
        "metrics_physical_before_gamma": physical,
        "metrics_after": after,
        "checks": checks,
        "passed": passed,
        "outputs": {
            "dehazed": str(output_image.resolve()),
            "comparison": str(comparison_image.resolve()),
        },
        "note": "These are no-reference diagnostics; the provided image has no ground truth.",
    }
    report_path = args.output_dir / "acceptance_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Acceptance: {'PASS' if passed else 'FAIL'}")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"Image: {original.shape[1]}x{original.shape[0]}, elapsed: {elapsed:.3f}s")
    print(
        "Local contrast: "
        f"{before['local_contrast']:.4f} -> {after['local_contrast']:.4f}; "
        "dark channel mean: "
        f"{before['dark_channel_mean']:.4f} -> {after['dark_channel_mean']:.4f}"
    )
    print(
        "Brightness: "
        f"{before['mean_brightness']:.4f} -> "
        f"{physical['mean_brightness']:.4f} (pre-gamma) -> "
        f"{after['mean_brightness']:.4f} (final); gamma={result.gamma:.4f}"
    )
    print(f"Report: {report_path.resolve()}")
    print(f"Comparison: {comparison_image.resolve()}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
