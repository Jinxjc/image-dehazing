#!/usr/bin/env python3
"""Adaptive, multi-scale Dark Channel Prior (DCP) dehazing baseline.

The implementation starts from the classic DCP pipeline:

1. Estimate dark channels at several spatial scales.
2. Estimate atmospheric light from dark-channel outliers.
3. Estimate and refine the transmission map.
4. Recover the haze-free image with the atmospheric scattering model.
5. Adaptively lift the recovered luminance with a solved gamma value.

Only NumPy and Pillow are required.  The script accepts either one image or a
directory and writes PNG outputs plus a JSON processing manifest.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageOps


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class DehazeConfig:
    """Parameters for the adaptive, multi-scale DCP baseline."""

    dark_channel_sizes: tuple[int, ...] = (5, 11, 21, 41)
    dark_channel_weights: tuple[float, ...] = (0.40, 0.30, 0.20, 0.10)
    guided_radius: int = 60
    guided_eps: float = 1e-3
    omega: float = 0.95
    t_min: float = 0.10
    atmospheric_percentile: float = 0.1
    refine_transmission: bool = True
    adaptive_gamma: bool = True
    gamma_strength: float = 0.60
    gamma_min: float = 0.40
    gamma_max: float = 1.50

    def validate(self) -> None:
        if len(self.dark_channel_sizes) < 4:
            raise ValueError("at least four dark-channel scales are required")
        if len(set(self.dark_channel_sizes)) != len(self.dark_channel_sizes):
            raise ValueError("dark-channel scales must be distinct")
        if any(size < 1 or size % 2 == 0 for size in self.dark_channel_sizes):
            raise ValueError("all dark-channel scales must be positive odd integers")
        if len(self.dark_channel_weights) != len(self.dark_channel_sizes):
            raise ValueError("one weight is required for every dark-channel scale")
        if any(
            not math.isfinite(weight) or weight <= 0.0
            for weight in self.dark_channel_weights
        ):
            raise ValueError("dark-channel weights must be finite and positive")
        if self.guided_radius < 0:
            raise ValueError("guided_radius must be non-negative")
        if self.guided_eps <= 0:
            raise ValueError("guided_eps must be positive")
        if not 0.0 < self.omega <= 1.0:
            raise ValueError("omega must be in (0, 1]")
        if not 0.0 < self.t_min <= 1.0:
            raise ValueError("t_min must be in (0, 1]")
        if not 0.0 < self.atmospheric_percentile <= 100.0:
            raise ValueError("atmospheric_percentile must be in (0, 100]")
        if not 0.0 <= self.gamma_strength <= 1.0:
            raise ValueError("gamma_strength must be in [0, 1]")
        if not 0.0 < self.gamma_min <= 1.0:
            raise ValueError("gamma_min must be in (0, 1]")
        if self.gamma_max < 1.0:
            raise ValueError("gamma_max must be >= 1")


@dataclass
class DehazeResult:
    """Arrays produced for one image."""

    image: np.ndarray
    physical_image: np.ndarray
    transmission: np.ndarray
    dark_channel: np.ndarray
    scale_dark_channels: tuple[np.ndarray, ...]
    atmospheric_light: np.ndarray
    gamma: float
    config: DehazeConfig


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a NumPy array with shape (H, W, 3)")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image dimensions must be non-zero")
    if not np.issubdtype(image.dtype, np.floating):
        raise TypeError("image must use a floating-point dtype")


def minimum_filter_2d(array: np.ndarray, patch_size: int) -> np.ndarray:
    """Apply an odd-sized square local minimum filter with edge padding."""

    if array.ndim != 2:
        raise ValueError("minimum_filter_2d expects a 2-D array")
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer")
    if patch_size == 1:
        return array.copy()

    radius = patch_size // 2
    # A rectangular minimum is separable, so horizontal and then vertical
    # filtering is exact and avoids constructing H*W*patch_size^2 windows.
    padded = np.pad(array, ((0, 0), (radius, radius)), mode="edge")
    horizontal = sliding_window_view(padded, patch_size, axis=1).min(axis=-1)
    padded = np.pad(horizontal, ((radius, radius), (0, 0)), mode="edge")
    return sliding_window_view(padded, patch_size, axis=0).min(axis=-1)


def dark_channel(image: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """Compute the per-pixel dark channel of an RGB image in [0, 1]."""

    _validate_image(image)
    channel_minimum = image.min(axis=2)
    return minimum_filter_2d(channel_minimum, patch_size).astype(np.float32)


def multi_scale_dark_channel(
    image: np.ndarray,
    sizes: Sequence[int],
    weights: Sequence[float],
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Fuse dark channels from several windows into one prior.

    Fine windows retain object boundaries, while coarse windows capture haze
    that extends over larger regions.  The individual maps are returned for
    diagnostics and ablation work.
    """

    if len(sizes) < 4:
        raise ValueError("multi-scale dark channel requires at least four sizes")
    if len(weights) != len(sizes):
        raise ValueError("weights and dark-channel sizes must have equal length")
    weight_array = np.asarray(weights, dtype=np.float32)
    if not np.isfinite(weight_array).all() or np.any(weight_array <= 0.0):
        raise ValueError("dark-channel weights must be finite and positive")
    weight_array = weight_array / weight_array.sum()

    channels = tuple(dark_channel(image, int(size)) for size in sizes)
    fused = np.zeros(image.shape[:2], dtype=np.float32)
    for channel, weight in zip(channels, weight_array):
        fused += weight * channel
    return fused, channels


def estimate_atmospheric_light(
    image: np.ndarray,
    dark: np.ndarray | None = None,
    patch_size: int = 15,
    percentile: float = 0.1,
    minimum: float = 0.05,
) -> np.ndarray:
    """Estimate RGB atmospheric light from the brightest dark-channel pixels.

    The darkest ``percentile`` percent of positions in the dark channel are
    treated as haze candidates.  To make the estimate less sensitive to one
    exceptional pixel, the brightest 10% of those candidates are averaged.
    """

    _validate_image(image)
    if dark is None:
        dark = dark_channel(image, patch_size)
    if dark.shape != image.shape[:2]:
        raise ValueError("dark channel and image shapes do not match")
    if not 0.0 < percentile <= 100.0:
        raise ValueError("percentile must be in (0, 100]")

    flat_dark = dark.reshape(-1)
    count = max(1, int(math.ceil(flat_dark.size * percentile / 100.0)))
    # argpartition is linear in image size and avoids sorting the full image.
    candidate_indices = np.argpartition(flat_dark, flat_dark.size - count)[-count:]
    candidate_pixels = image.reshape(-1, 3)[candidate_indices]

    brightness = candidate_pixels.mean(axis=1)
    bright_cut = np.quantile(brightness, 0.90)
    brightest = candidate_pixels[brightness >= bright_cut]
    atmospheric = brightest.mean(axis=0).astype(np.float32)
    return np.clip(atmospheric, minimum, 1.0).astype(np.float32)


def box_filter(array: np.ndarray, radius: int) -> np.ndarray:
    """Mean filter over a square window using an integral image."""

    if array.ndim != 2:
        raise ValueError("box_filter expects a 2-D array")
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if radius == 0:
        return array.astype(np.float64, copy=True)

    padded = np.pad(array.astype(np.float64, copy=False), radius, mode="edge")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    size = 2 * radius + 1
    total = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )
    return total / float(size * size)


def guided_filter(
    guide: np.ndarray,
    source: np.ndarray,
    radius: int,
    eps: float,
) -> np.ndarray:
    """Refine ``source`` using the grayscale ``guide`` image."""

    if guide.ndim != 2 or source.ndim != 2 or guide.shape != source.shape:
        raise ValueError("guide and source must be matching 2-D arrays")
    if radius < 0 or eps <= 0:
        raise ValueError("guided filter requires radius >= 0 and eps > 0")

    mean_i = box_filter(guide, radius)
    mean_p = box_filter(source, radius)
    corr_i = box_filter(guide * guide, radius)
    corr_ip = box_filter(guide * source, radius)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = box_filter(a, radius)
    mean_b = box_filter(b, radius)
    return (mean_a * guide + mean_b).astype(np.float32)


def estimate_transmission(
    image: np.ndarray,
    atmospheric_light: np.ndarray,
    config: DehazeConfig,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Estimate transmission from the fused multi-scale dark channel."""

    normalized = image / np.maximum(atmospheric_light.reshape(1, 1, 3), 1e-6)
    normalized = np.clip(normalized, 0.0, 1.0)
    normalized_dark, scale_channels = multi_scale_dark_channel(
        normalized,
        config.dark_channel_sizes,
        config.dark_channel_weights,
    )
    transmission = 1.0 - config.omega * normalized_dark
    transmission = np.clip(transmission, config.t_min, 1.0).astype(np.float32)
    return transmission, normalized_dark, scale_channels


def recover_image(
    image: np.ndarray,
    atmospheric_light: np.ndarray,
    transmission: np.ndarray,
    t_min: float,
) -> np.ndarray:
    """Invert the atmospheric scattering model and clip to [0, 1]."""

    safe_transmission = np.maximum(transmission, t_min).reshape(
        transmission.shape[0], transmission.shape[1], 1
    )
    atmospheric = atmospheric_light.reshape(1, 1, 3)
    recovered = (image - atmospheric) / safe_transmission + atmospheric
    return np.clip(recovered, 0.0, 1.0).astype(np.float32)


def luminance(image: np.ndarray) -> np.ndarray:
    """Return Rec.709 luminance for RGB values in [0, 1]."""

    return (
        0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    ).astype(np.float32)


def solve_adaptive_gamma(
    luminance_channel: np.ndarray,
    target_mean: float,
    gamma_min: float = 0.40,
    gamma_max: float = 1.50,
) -> float:
    """Solve for gamma whose power transform reaches ``target_mean``.

    Mean luminance decreases monotonically as gamma increases, so a bracketed
    binary search is deterministic and normally converges in a few dozen
    iterations.
    """

    channel = np.clip(luminance_channel, 1e-6, 1.0).astype(np.float32)
    current_mean = float(channel.mean())
    if abs(target_mean - current_mean) <= 1e-6:
        return 1.0

    if target_mean > current_mean:
        low, high = gamma_min, 1.0
    else:
        low, high = 1.0, gamma_max

    for _ in range(40):
        middle = 0.5 * (low + high)
        candidate_mean = float(np.mean(np.power(channel, middle)))
        if target_mean > current_mean:
            # Smaller gamma is brighter: bisect the darker side when needed.
            if candidate_mean < target_mean:
                high = middle
            else:
                low = middle
        else:
            if candidate_mean > target_mean:
                low = middle
            else:
                high = middle
    return float(0.5 * (low + high))


def apply_adaptive_gamma(
    original: np.ndarray,
    physical: np.ndarray,
    config: DehazeConfig,
) -> tuple[np.ndarray, float]:
    """Lift physical recovery toward the source exposure with adaptive gamma."""

    if not config.adaptive_gamma or config.gamma_strength <= 0.0:
        return physical.copy(), 1.0

    physical_luma = luminance(physical)
    physical_mean = float(physical_luma.mean())
    original_mean = float(luminance(original).mean())
    target_mean = physical_mean + config.gamma_strength * (
        original_mean - physical_mean
    )

    # Respect the achievable range before spending time on bisection.
    dark_channel_levels = np.clip(physical_luma, 1e-6, 1.0)
    brightest = float(np.mean(np.power(dark_channel_levels, config.gamma_min)))
    darkest = float(np.mean(np.power(dark_channel_levels, config.gamma_max)))
    target_mean = float(np.clip(target_mean, darkest, brightest))

    gamma = solve_adaptive_gamma(
        physical_luma,
        target_mean=target_mean,
        gamma_min=config.gamma_min,
        gamma_max=config.gamma_max,
    )
    # Apply one gamma value directly to RGB.  Compared with luminance-only
    # scaling, channel-wise gamma mildly compresses false purple/blue chroma
    # in deeply underexposed regions while retaining the same solved exposure.
    adjusted = np.power(np.clip(physical, 0.0, 1.0), gamma).astype(np.float32)
    return adjusted, gamma


def dehaze_array(image: np.ndarray, config: DehazeConfig | None = None) -> DehazeResult:
    """Run adaptive multi-scale DCP on an RGB float image in [0, 1]."""

    config = config or DehazeConfig()
    config.validate()
    _validate_image(image)
    image = np.clip(image.astype(np.float32, copy=False), 0.0, 1.0)

    dark, _ = multi_scale_dark_channel(
        image,
        config.dark_channel_sizes,
        config.dark_channel_weights,
    )
    atmospheric_light = estimate_atmospheric_light(
        image,
        dark=dark,
        percentile=config.atmospheric_percentile,
    )
    transmission, normalized_dark, scale_dark_channels = estimate_transmission(
        image, atmospheric_light, config
    )

    if config.refine_transmission and config.guided_radius > 0:
        guide = (
            0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
        ).astype(np.float32)
        transmission = guided_filter(
            guide,
            transmission,
            radius=config.guided_radius,
            eps=config.guided_eps,
        )
        transmission = np.clip(transmission, config.t_min, 1.0).astype(np.float32)

    physical = recover_image(
        image,
        atmospheric_light=atmospheric_light,
        transmission=transmission,
        t_min=config.t_min,
    )
    recovered, gamma = apply_adaptive_gamma(image, physical, config)
    return DehazeResult(
        image=recovered,
        physical_image=physical,
        transmission=transmission,
        dark_channel=normalized_dark,
        scale_dark_channels=scale_dark_channels,
        atmospheric_light=atmospheric_light,
        gamma=gamma,
        config=config,
    )


def load_rgb_image(path: Path) -> np.ndarray:
    """Load an image with EXIF orientation applied and return float RGB."""

    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source)
        rgb = oriented.convert("RGB")
        return np.asarray(rgb, dtype=np.float32) / 255.0


def save_rgb_image(image: np.ndarray, path: Path) -> None:
    """Save a float RGB image in [0, 1] as an 8-bit PNG/JPEG."""

    _validate_image(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    uint8 = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(uint8, mode="RGB").save(path, quality=95)


def save_float_map(array: np.ndarray, path: Path) -> None:
    """Save a normalized scalar diagnostic map as a grayscale PNG."""

    if array.ndim != 2:
        raise ValueError("diagnostic map must be 2-D")
    path.parent.mkdir(parents=True, exist_ok=True)
    low = float(np.min(array))
    high = float(np.max(array))
    normalized = (array - low) / max(high - low, 1e-8)
    uint8 = np.rint(np.clip(normalized, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(uint8, mode="L").save(path)


def iter_input_images(input_path: Path) -> Iterable[Path]:
    """Yield supported image paths from a file or directory, recursively."""

    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"unsupported image extension: {input_path.suffix}")
        yield input_path
        return
    if input_path.is_dir():
        for path in sorted(p for p in input_path.rglob("*") if p.is_file()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path
        return
    raise FileNotFoundError(f"input does not exist: {input_path}")


def build_output_pairs(input_path: Path, output_path: Path) -> list[tuple[Path, Path]]:
    """Resolve output paths for single-file and directory batch modes."""

    inputs = list(iter_input_images(input_path))
    if not inputs:
        raise ValueError("no supported images were found")

    pairs: list[tuple[Path, Path]] = []
    if input_path.is_file():
        looks_like_image = output_path.suffix.lower() in IMAGE_EXTENSIONS
        if looks_like_image or output_path.exists() and output_path.is_file():
            pairs.append((input_path, output_path))
        else:
            pairs.append((input_path, output_path / f"{input_path.stem}_dehazed.png"))
        return pairs

    base = input_path.resolve()
    for source in inputs:
        relative = source.resolve().relative_to(base)
        destination = output_path / relative.with_suffix(".png")
        pairs.append((source, destination))
    return pairs


def process_pair(
    source: Path,
    destination: Path,
    config: DehazeConfig,
    save_maps: bool = False,
) -> dict:
    """Process one image and return a JSON-serializable manifest record."""

    started = time.perf_counter()
    image = load_rgb_image(source)
    result = dehaze_array(image, config)
    save_rgb_image(result.image, destination)

    record = {
        "source": str(source.resolve()),
        "output": str(destination.resolve()),
        "status": "ok",
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "atmospheric_light_rgb": [
            round(float(value), 6) for value in result.atmospheric_light
        ],
        "transmission_min": round(float(result.transmission.min()), 6),
        "transmission_max": round(float(result.transmission.max()), 6),
        "transmission_mean": round(float(result.transmission.mean()), 6),
        "adaptive_gamma": round(float(result.gamma), 6),
        "dark_channel_scales": list(config.dark_channel_sizes),
    }
    if save_maps:
        maps_dir = destination.parent / "maps"
        transmission_path = maps_dir / f"{destination.stem}_transmission.png"
        dark_path = maps_dir / f"{destination.stem}_dark_channel.png"
        save_float_map(result.transmission, transmission_path)
        save_float_map(result.dark_channel, dark_path)
        scale_paths: list[str] = []
        for size, channel in zip(
            config.dark_channel_sizes, result.scale_dark_channels
        ):
            scale_path = maps_dir / f"{destination.stem}_dark_channel_{size:02d}.png"
            save_float_map(channel, scale_path)
            scale_paths.append(str(scale_path.resolve()))
        record["transmission_map"] = str(transmission_path.resolve())
        record["dark_channel_map"] = str(dark_path.resolve())
        record["scale_dark_channel_maps"] = scale_paths
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Adaptive multi-scale Dark Channel Prior baseline (batch capable)."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input image or directory")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output image path, or output directory for batch mode",
    )
    parser.add_argument(
        "--dark-channel-scales",
        type=int,
        nargs="+",
        default=[5, 11, 21, 41],
        help="At least four odd dark-channel window sizes",
    )
    parser.add_argument(
        "--dark-channel-weights",
        type=float,
        nargs="+",
        default=[0.40, 0.30, 0.20, 0.10],
        help="One positive fusion weight per dark-channel scale",
    )
    parser.add_argument("--guided-radius", type=int, default=60)
    parser.add_argument("--guided-eps", type=float, default=1e-3)
    parser.add_argument("--omega", type=float, default=0.95)
    parser.add_argument("--t-min", type=float, default=0.10)
    parser.add_argument("--atmospheric-percentile", type=float, default=0.1)
    parser.add_argument(
        "--no-adaptive-gamma",
        action="store_true",
        help="Disable automatic luminance recovery",
    )
    parser.add_argument(
        "--gamma-strength",
        type=float,
        default=0.60,
        help="Fraction of the physical-to-source brightness gap to recover",
    )
    parser.add_argument("--gamma-min", type=float, default=0.40)
    parser.add_argument("--gamma-max", type=float, default=1.50)
    parser.add_argument(
        "--no-guided-filter",
        action="store_true",
        help="Disable guided-filter refinement of the transmission map",
    )
    parser.add_argument("--save-maps", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="JSON manifest path; defaults to <output>/manifest.json in batch mode",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = DehazeConfig(
        dark_channel_sizes=tuple(args.dark_channel_scales),
        dark_channel_weights=tuple(args.dark_channel_weights),
        guided_radius=args.guided_radius,
        guided_eps=args.guided_eps,
        omega=args.omega,
        t_min=args.t_min,
        atmospheric_percentile=args.atmospheric_percentile,
        refine_transmission=not args.no_guided_filter,
        adaptive_gamma=not args.no_adaptive_gamma,
        gamma_strength=args.gamma_strength,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max,
    )
    try:
        config.validate()
        pairs = build_output_pairs(args.input, args.output)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    records: list[dict] = []
    for source, destination in pairs:
        try:
            record = process_pair(source, destination, config, args.save_maps)
        except Exception as exc:  # Keep batch jobs running and report the failure.
            records.append(
                {
                    "source": str(source.resolve()),
                    "output": str(destination.resolve()),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        else:
            records.append(record)
            print(
                f"[OK] {source} -> {destination} "
                f"({record['width']}x{record['height']}, "
                f"{record['elapsed_seconds']:.3f}s)"
            )

    failures = sum(record["status"] != "ok" for record in records)
    for record in records:
        if record["status"] != "ok":
            print(f"[ERROR] {record['source']}: {record['error']}", file=sys.stderr)

    if args.manifest is not None:
        manifest_path = args.manifest
    elif args.input.is_dir():
        manifest_path = args.output / "manifest.json"
    else:
        manifest_path = None
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(config),
            "total": len(records),
            "succeeded": len(records) - failures,
            "failed": failures,
            "records": records,
        }
        manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
