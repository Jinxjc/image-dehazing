#!/usr/bin/env python3
"""Conservative traditional dehazing pipeline improved from DCP.

The baseline DCP implementation is intentionally kept unchanged for a fair
comparison.  This module improves it with traditional, interpretable steps:

* robust and less chroma-biased atmospheric-light estimation;
* two-scale transmission estimation plus guided-filter refinement;
* soft protection for bright sky, fog, and neutral highlights;
* luminance-only automatic exposure recovery and mild detail enhancement;
* constrained chroma balancing against the input image;
* optional mild denoising before amplification.

No trained model or deep-learning dependency is used.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from dehaze_baseline import (
    IMAGE_EXTENSIONS,
    box_filter,
    build_output_pairs,
    dark_channel,
    guided_filter,
    load_rgb_image,
    minimum_filter_2d,
    save_float_map,
    save_rgb_image,
)


LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


@dataclass(frozen=True)
class ImprovedConfig:
    """Parameters of the conservative traditional dehazing pipeline."""

    # DCP core
    patch_size: int = 15
    coarse_patch_size: int = 31
    coarse_weight: float = 0.10
    dark_percentile: float = 48.0
    omega: float = 0.90
    t_min: float = 0.12
    guided_radius: int = 10
    guided_eps: float = 1e-4
    use_color_guided_filter: bool = True

    # Robust atmospheric light
    atmospheric_percentile: float = 0.1
    atmospheric_channel_cap: float = 0.975
    atmospheric_luma_mix: float = 0.55

    # Bright sky / fog / highlight protection
    bright_threshold_quantile: float = 0.93
    bright_omega_reduction: float = 0.03
    bright_t_boost: float = 0.03
    bright_blend: float = 0.0

    # Luminance tone mapping and detail
    brightness_recovery: float = 0.50
    detail_gain: float = 0.05
    detail_radius: int = 2

    # Chroma stabilization and mild denoising
    color_balance_strength: float = 0.58
    enable_saturation_control: bool = True
    saturation_target: float = 1.00
    min_saturation_gain: float = 0.35
    denoise_strength: float = 0.20

    def validate(self) -> None:
        for name in ("patch_size", "coarse_patch_size"):
            value = getattr(self, name)
            if value < 1 or value % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer")
        if self.detail_radius < 0:
            raise ValueError("detail_radius must be non-negative")
        if self.coarse_patch_size < self.patch_size:
            raise ValueError("coarse_patch_size must be >= patch_size")
        if not 0.0 <= self.coarse_weight <= 1.0:
            raise ValueError("coarse_weight must be in [0, 1]")
        if not 0.0 <= self.dark_percentile < 50.0:
            raise ValueError("dark_percentile must be in [0, 50)")
        if not 0.0 < self.omega <= 1.0:
            raise ValueError("omega must be in (0, 1]")
        if not 0.0 < self.t_min <= 1.0:
            raise ValueError("t_min must be in (0, 1]")
        if self.guided_radius < 0 or self.guided_eps <= 0.0:
            raise ValueError("guided filter requires radius >= 0 and eps > 0")
        if not 0.0 < self.atmospheric_percentile <= 100.0:
            raise ValueError("atmospheric_percentile must be in (0, 100]")
        if not 0.5 <= self.atmospheric_channel_cap <= 1.0:
            raise ValueError("atmospheric_channel_cap must be in [0.5, 1]")
        bounded = (
            "atmospheric_luma_mix",
            "bright_omega_reduction",
            "bright_t_boost",
            "bright_blend",
            "brightness_recovery",
            "color_balance_strength",
            "denoise_strength",
        )
        for name in bounded:
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0.0 < self.bright_threshold_quantile < 1.0:
            raise ValueError("bright_threshold_quantile must be in (0, 1)")
        if self.detail_gain < 0.0:
            raise ValueError("detail_gain must be non-negative")
        if not 0.5 <= self.saturation_target <= 1.5:
            raise ValueError("saturation_target must be in [0.5, 1.5]")
        if not 0.2 <= self.min_saturation_gain <= 1.0:
            raise ValueError("min_saturation_gain must be in [0.2, 1.0]")


@dataclass
class ImprovedResult:
    """Intermediate and final arrays from the improved pipeline."""

    image: np.ndarray
    physical_image: np.ndarray
    transmission: np.ndarray
    dark_channel: np.ndarray
    atmospheric_light: np.ndarray
    bright_mask: np.ndarray
    gamma: float
    config: ImprovedConfig


def luminance(image: np.ndarray) -> np.ndarray:
    """Return Rec.709 luminance for an RGB image."""

    return np.tensordot(image, LUMA_WEIGHTS, axes=([-1], [0])).astype(np.float32)


def _smoothstep(low: float, high: float, value: np.ndarray) -> np.ndarray:
    if high - low < 1e-6:
        return (value >= high).astype(np.float32)
    scaled = np.clip((value - low) / (high - low), 0.0, 1.0)
    return (scaled * scaled * (3.0 - 2.0 * scaled)).astype(np.float32)


def estimate_robust_atmospheric_light(
    image: np.ndarray,
    dark: np.ndarray,
    config: ImprovedConfig,
) -> np.ndarray:
    """Estimate light with channel capping and reduced blue/purple bias."""

    flat_dark = dark.reshape(-1)
    count = max(1, int(math.ceil(flat_dark.size * config.atmospheric_percentile / 100.0)))
    indices = np.argpartition(flat_dark, flat_dark.size - count)[-count:]
    candidates = image.reshape(-1, 3)[indices]

    brightness = candidates.mean(axis=1)
    bright_cut = np.quantile(brightness, 0.90)
    per_channel = candidates[brightness >= bright_cut].mean(axis=0).astype(np.float32)
    per_channel = np.clip(per_channel, 0.05, config.atmospheric_channel_cap)

    scalar = float(per_channel.mean())
    robust = (
        (1.0 - config.atmospheric_luma_mix) * per_channel
        + config.atmospheric_luma_mix * scalar
    )
    return np.clip(robust, 0.05, 1.0).astype(np.float32)


def estimate_bright_region_mask(
    image: np.ndarray,
    config: ImprovedConfig,
) -> np.ndarray:
    """Build a soft mask for bright neutral sky, dense fog, and highlights.

    The mask is deliberately soft and based on both brightness and color
    neutrality.  Smoothing avoids hard region boundaries that would otherwise
    create visible seams after region-specific processing.
    """

    luma = luminance(image)
    chroma = image.max(axis=2) - image.min(axis=2)
    high_quantile = float(np.quantile(luma, config.bright_threshold_quantile))
    if high_quantile < 0.48:
        return np.zeros_like(luma, dtype=np.float32)

    low = float(np.clip(high_quantile - 0.12, 0.48, 0.82))
    high = float(min(0.94, max(low + 0.08, high_quantile)))
    bright = _smoothstep(low, high, luma)

    # Slightly colored sunsets/clouds are still protected; highly saturated
    # objects receive progressively less protection.
    neutral = 1.0 - 0.60 * np.clip((chroma - 0.08) / 0.30, 0.0, 1.0)
    mask = box_filter((bright * neutral).astype(np.float32), radius=8)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def low_percentile_filter_2d(
    array: np.ndarray,
    patch_size: int,
    percentile: float,
) -> np.ndarray:
    """Approximate a 2-D lower-percentile filter with separable 1-D passes.

    A strict minimum lets one narrow dark object raise the transmission of a
    complete surrounding patch, which becomes a white halo after recovery.
    A lower percentile ignores a minority of dark outliers.  Separable
    horizontal/vertical rank filtering is used for predictable memory use.
    """

    if array.ndim != 2:
        raise ValueError("low_percentile_filter_2d expects a 2-D array")
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer")
    if not 0.0 <= percentile < 50.0:
        raise ValueError("percentile must be in [0, 50)")
    if patch_size == 1 or percentile == 0.0:
        return minimum_filter_2d(array, patch_size).astype(np.float32)

    radius = patch_size // 2
    rank = int(round((patch_size - 1) * percentile / 100.0))
    padded = np.pad(array.astype(np.float32, copy=False), ((0, 0), (radius, radius)), mode="edge")
    horizontal_windows = sliding_window_view(padded, patch_size, axis=1)
    horizontal = np.partition(horizontal_windows, rank, axis=-1)[..., rank]
    padded = np.pad(horizontal, ((radius, radius), (0, 0)), mode="edge")
    vertical_windows = sliding_window_view(padded, patch_size, axis=0)
    return np.partition(vertical_windows, rank, axis=-1)[..., rank].astype(np.float32)


def robust_dark_channel(
    image: np.ndarray,
    patch_size: int,
    percentile: float,
) -> np.ndarray:
    """Dark channel using a lower local percentile instead of strict minimum."""

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    channel_minimum = image.min(axis=2).astype(np.float32)
    return low_percentile_filter_2d(channel_minimum, patch_size, percentile)


def estimate_adaptive_transmission(
    image: np.ndarray,
    atmospheric_light: np.ndarray,
    bright_mask: np.ndarray,
    config: ImprovedConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a two-scale, bright-region-aware transmission map."""

    normalized = np.clip(
        image / np.maximum(atmospheric_light.reshape(1, 1, 3), 1e-6), 0.0, 1.0
    )
    dark_fine = robust_dark_channel(
        normalized, config.patch_size, config.dark_percentile
    )
    dark_coarse = robust_dark_channel(
        normalized, config.coarse_patch_size, config.dark_percentile
    )
    effective_dark = (
        (1.0 - config.coarse_weight) * dark_fine
        + config.coarse_weight * dark_coarse
    )

    omega_map = config.omega * (
        1.0 - config.bright_omega_reduction * bright_mask
    )
    transmission = 1.0 - omega_map * effective_dark
    adaptive_t_min = config.t_min + config.bright_t_boost * bright_mask
    transmission = np.clip(transmission, adaptive_t_min, 1.0).astype(np.float32)

    if config.use_color_guided_filter:
        transmission = color_guided_filter(
            image,
            transmission,
            radius=config.guided_radius,
            eps=config.guided_eps,
        )
    else:
        guide = luminance(image)
        transmission = guided_filter(
            guide,
            transmission,
            radius=config.guided_radius,
            eps=config.guided_eps,
        )
    transmission = np.clip(transmission, adaptive_t_min, 1.0).astype(np.float32)
    return transmission, effective_dark


def recover_physical_image(
    image: np.ndarray,
    atmospheric_light: np.ndarray,
    transmission: np.ndarray,
    t_min: float,
) -> np.ndarray:
    """Invert the atmospheric scattering model."""

    safe_t = np.maximum(transmission, t_min).reshape(
        transmission.shape[0], transmission.shape[1], 1
    )
    atmospheric = atmospheric_light.reshape(1, 1, 3)
    recovered = (image - atmospheric) / safe_t + atmospheric
    return np.clip(recovered, 0.0, 1.0).astype(np.float32)


def color_guided_filter(
    guide: np.ndarray,
    source: np.ndarray,
    radius: int,
    eps: float,
) -> np.ndarray:
    """Refine a scalar map with the three-channel RGB image as guide.

    The local colour covariance keeps dark/bright and coloured object edges
    aligned in the transmission map.  This is the colour guided filter
    implemented with separable box filters and a closed-form symmetric 3x3
    inverse, so it does not need OpenCV or scikit-image.
    """

    if guide.ndim != 3 or guide.shape[2] != 3:
        raise ValueError("colour guide must have shape (H, W, 3)")
    if source.ndim != 2 or guide.shape[:2] != source.shape:
        raise ValueError("colour guide and source spatial shapes must match")
    if radius < 0 or eps <= 0:
        raise ValueError("guided filter requires radius >= 0 and eps > 0")

    r, g, b = [guide[..., channel].astype(np.float64) for channel in range(3)]
    p = source.astype(np.float64)
    mean_r = box_filter(r, radius)
    mean_g = box_filter(g, radius)
    mean_b = box_filter(b, radius)
    mean_p = box_filter(p, radius)

    var_r = box_filter(r * r, radius) - mean_r * mean_r + eps
    var_g = box_filter(g * g, radius) - mean_g * mean_g + eps
    var_b = box_filter(b * b, radius) - mean_b * mean_b + eps
    cov_rg = box_filter(r * g, radius) - mean_r * mean_g
    cov_rb = box_filter(r * b, radius) - mean_r * mean_b
    cov_gb = box_filter(g * b, radius) - mean_g * mean_b
    cov_rp = box_filter(r * p, radius) - mean_r * mean_p
    cov_gp = box_filter(g * p, radius) - mean_g * mean_p
    cov_bp = box_filter(b * p, radius) - mean_b * mean_p

    # Cofactors of a symmetric 3x3 covariance matrix.
    c00 = var_g * var_b - cov_gb * cov_gb
    c01 = cov_rb * cov_gb - cov_rg * var_b
    c02 = cov_rg * cov_gb - var_g * cov_rb
    c11 = var_r * var_b - cov_rb * cov_rb
    c12 = cov_rb * cov_rg - var_r * cov_gb
    c22 = var_r * var_g - cov_rg * cov_rg
    det = var_r * c00 + cov_rg * c01 + cov_rb * c02
    inv_det = 1.0 / np.maximum(det, 1e-12)

    a_r = (c00 * cov_rp + c01 * cov_gp + c02 * cov_bp) * inv_det
    a_g = (c01 * cov_rp + c11 * cov_gp + c12 * cov_bp) * inv_det
    a_b = (c02 * cov_rp + c12 * cov_gp + c22 * cov_bp) * inv_det
    b_coeff = mean_p - a_r * mean_r - a_g * mean_g - a_b * mean_b

    mean_a_r = box_filter(a_r, radius)
    mean_a_g = box_filter(a_g, radius)
    mean_a_b = box_filter(a_b, radius)
    mean_b = box_filter(b_coeff, radius)
    return (mean_a_r * r + mean_a_g * g + mean_a_b * b + mean_b).astype(np.float32)


def soften_chroma_noise(image: np.ndarray, strength: float) -> np.ndarray:
    """Apply a very mild channel low-pass blend to reduce amplified color noise."""

    if strength <= 0.0:
        return image.copy()
    smoothed = np.stack([box_filter(image[..., c], radius=1) for c in range(3)], axis=2)
    return ((1.0 - strength) * image + strength * smoothed).astype(np.float32)


def solve_gamma_for_target_mean(
    channel: np.ndarray,
    target_mean: float,
    low: float = 0.35,
    high: float = 1.25,
) -> float:
    """Find gamma whose transformed channel mean best matches target_mean."""

    current_mean = float(channel.mean())
    if target_mean <= current_mean + 1e-5 or current_mean <= 1e-6:
        return 1.0

    for _ in range(36):
        middle = 0.5 * (low + high)
        candidate = float(np.mean(np.power(channel, middle)))
        if candidate < target_mean:
            high = middle
        else:
            low = middle
    return float(0.5 * (low + high))


def recover_tone_and_detail(
    image: np.ndarray,
    config: ImprovedConfig,
) -> tuple[np.ndarray, float]:
    """Recover exposure on luminance and add restrained local detail."""

    y_channel = np.clip(luminance(image), 1e-5, 1.0)
    target_mean = float(y_channel.mean()) + config.brightness_recovery * (
        0.58 - float(y_channel.mean())
    )
    target_mean = float(np.clip(target_mean, float(y_channel.mean()), 0.58))
    gamma = solve_gamma_for_target_mean(y_channel, target_mean)
    lifted = np.power(y_channel, gamma)

    if config.detail_gain > 0.0:
        local_base = box_filter(lifted, radius=config.detail_radius)
        detail = lifted - local_base
        # Cap local overshoot explicitly.  Large positive ridges beside dark
        # objects are the white halo produced by unrestricted unsharp masking.
        limited_detail = np.clip(detail, -0.025, 0.025)
        enhanced = np.clip(lifted + config.detail_gain * limited_detail, 1e-5, 0.995)
    else:
        enhanced = lifted

    scale = enhanced / np.maximum(y_channel, 1e-5)
    toned = np.clip(image * scale[..., None], 0.0, 1.0).astype(np.float32)
    return toned.astype(np.float32), gamma


def stabilize_color(
    image: np.ndarray,
    original: np.ndarray,
    config: ImprovedConfig,
) -> np.ndarray:
    """Reduce channel bias and oversaturation with bounded original statistics."""

    result = image.astype(np.float32, copy=True)
    current_luma = luminance(result)
    original_luma = luminance(original)

    # Match normalized channel ratios only partially.  This corrects strong
    # cyan/blue/purple cast while preserving intentionally colored scenes.
    current_mean = result.reshape(-1, 3).mean(axis=0).astype(np.float64)
    original_mean = original.reshape(-1, 3).mean(axis=0).astype(np.float64)
    current_y = max(float(current_luma.mean()), 1e-6)
    current_ratio = current_mean / max(float(current_mean.mean()), 1e-6)
    original_ratio = original_mean / max(float(original_mean.mean()), 1e-6)
    raw_gain = np.power(
        np.maximum(original_ratio, 1e-5) / np.maximum(current_ratio, 1e-5),
        config.color_balance_strength,
    )
    gain = np.clip(raw_gain, 0.82, 1.22).astype(np.float32)
    result *= gain.reshape(1, 1, 3)

    # Restore mean luminance after channel balancing.
    balanced_luma = luminance(result)
    scale = float(current_mean.mean()) / max(float(balanced_luma.mean()), 1e-6)
    result = np.clip(result * scale, 0.0, 1.0)

    # Limit saturation relative to the original instead of globally boosting
    # color.  Colored objects remain colored, while false neon colors are tamed.
    def saturation_proxy(array: np.ndarray) -> float:
        return float(np.mean(array.max(axis=2) - array.min(axis=2)))

    if config.enable_saturation_control:
        current_sat = saturation_proxy(result)
        original_sat = saturation_proxy(original)
        if current_sat > 1e-6:
            saturation_gain = float(
                np.clip(
                    original_sat * config.saturation_target / current_sat,
                    config.min_saturation_gain,
                    1.08,
                )
            )
            y = luminance(result)[..., None]
            result = np.clip(y + saturation_gain * (result - y), 0.0, 1.0)
    return result.astype(np.float32)


def dehaze_improved(
    image: np.ndarray,
    config: ImprovedConfig | None = None,
) -> ImprovedResult:
    """Run the complete improved traditional pipeline."""

    config = config or ImprovedConfig()
    config.validate()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    original = np.clip(image.astype(np.float32, copy=False), 0.0, 1.0)

    initial_dark = dark_channel(original, config.patch_size)
    atmospheric_light = estimate_robust_atmospheric_light(
        original, initial_dark, config
    )
    bright_mask = estimate_bright_region_mask(original, config)
    transmission, effective_dark = estimate_adaptive_transmission(
        original, atmospheric_light, bright_mask, config
    )
    physical = recover_physical_image(
        original,
        atmospheric_light=atmospheric_light,
        transmission=transmission,
        t_min=config.t_min,
    )
    physical = soften_chroma_noise(physical, config.denoise_strength)
    toned, gamma = recover_tone_and_detail(physical, config)
    stabilized = stabilize_color(toned, original, config)

    # Retain a controlled amount of the source in bright neutral regions.  This
    # preserves natural sky gradients and prevents white objects turning gray.
    blend = (config.bright_blend * bright_mask)[..., None]
    final = (1.0 - blend) * stabilized + blend * original
    final = np.clip(final, 0.0, 1.0).astype(np.float32)

    return ImprovedResult(
        image=final,
        physical_image=physical,
        transmission=transmission,
        dark_channel=effective_dark,
        atmospheric_light=atmospheric_light,
        bright_mask=bright_mask,
        gamma=gamma,
        config=config,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Conservative traditional dehazing improvement over DCP."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--omega", type=float, default=0.90)
    parser.add_argument("--t-min", type=float, default=0.12)
    parser.add_argument("--coarse-weight", type=float, default=0.10)
    parser.add_argument("--dark-percentile", type=float, default=48.0)
    parser.add_argument("--atmospheric-channel-cap", type=float, default=0.975)
    parser.add_argument("--atmospheric-luma-mix", type=float, default=0.55)
    parser.add_argument("--bright-omega-reduction", type=float, default=0.03)
    parser.add_argument("--bright-t-boost", type=float, default=0.03)
    parser.add_argument("--brightness-recovery", type=float, default=0.50)
    parser.add_argument("--guided-radius", type=int, default=10)
    parser.add_argument("--guided-eps", type=float, default=1e-4)
    parser.add_argument(
        "--gray-guided-filter",
        action="store_true",
        help="Use the older grayscale guide instead of the RGB colour guide",
    )
    parser.add_argument("--detail-gain", type=float, default=0.05)
    parser.add_argument("--color-balance-strength", type=float, default=0.58)
    parser.add_argument("--saturation-target", type=float, default=1.00)
    parser.add_argument("--min-saturation-gain", type=float, default=0.35)
    parser.add_argument("--denoise-strength", type=float, default=0.20)
    parser.add_argument("--bright-blend", type=float, default=0.0)
    parser.add_argument(
        "--no-bright-protection",
        action="store_true",
        help="Disable region-aware transmission and source blending",
    )
    parser.add_argument(
        "--no-color-correction",
        action="store_true",
        help="Disable constrained chroma balancing",
    )
    parser.add_argument(
        "--no-exposure-recovery",
        action="store_true",
        help="Disable luminance tone mapping and detail enhancement",
    )
    parser.add_argument("--save-maps", action="store_true")
    parser.add_argument("--manifest", type=Path)
    return parser


def config_from_args(args: argparse.Namespace) -> ImprovedConfig:
    values = {
        "omega": args.omega,
        "t_min": args.t_min,
        "coarse_weight": args.coarse_weight,
        "dark_percentile": args.dark_percentile,
        "guided_radius": args.guided_radius,
        "guided_eps": args.guided_eps,
        "use_color_guided_filter": not args.gray_guided_filter,
        "atmospheric_channel_cap": args.atmospheric_channel_cap,
        "atmospheric_luma_mix": args.atmospheric_luma_mix,
        "brightness_recovery": 0.0 if args.no_exposure_recovery else args.brightness_recovery,
        "detail_gain": 0.0 if args.no_exposure_recovery else args.detail_gain,
        "color_balance_strength": (
            0.0 if args.no_color_correction else args.color_balance_strength
        ),
        "saturation_target": 1.0 if args.no_color_correction else args.saturation_target,
        "min_saturation_gain": args.min_saturation_gain,
        "enable_saturation_control": not args.no_color_correction,
        "denoise_strength": args.denoise_strength,
        "bright_blend": 0.0 if args.no_bright_protection else args.bright_blend,
        "bright_omega_reduction": (
            0.0 if args.no_bright_protection else args.bright_omega_reduction
        ),
        "bright_t_boost": 0.0 if args.no_bright_protection else args.bright_t_boost,
    }
    if args.no_bright_protection:
        values.update(
            bright_blend=0.0,
        )
    return ImprovedConfig(**values)


def process_pair(
    source: Path,
    destination: Path,
    config: ImprovedConfig,
    save_maps: bool = False,
) -> dict:
    started = time.perf_counter()
    image = load_rgb_image(source)
    result = dehaze_improved(image, config)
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
        "gamma": round(float(result.gamma), 6),
        "transmission_min": round(float(result.transmission.min()), 6),
        "transmission_max": round(float(result.transmission.max()), 6),
        "transmission_mean": round(float(result.transmission.mean()), 6),
        "bright_mask_mean": round(float(result.bright_mask.mean()), 6),
    }
    if save_maps:
        maps_dir = destination.parent / "maps"
        transmission_path = maps_dir / f"{destination.stem}_transmission.png"
        dark_path = maps_dir / f"{destination.stem}_dark_channel.png"
        mask_path = maps_dir / f"{destination.stem}_bright_mask.png"
        save_float_map(result.transmission, transmission_path)
        save_float_map(result.dark_channel, dark_path)
        save_float_map(result.bright_mask, mask_path)
        record["transmission_map"] = str(transmission_path.resolve())
        record["dark_channel_map"] = str(dark_path.resolve())
        record["bright_mask"] = str(mask_path.resolve())
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    try:
        config.validate()
        pairs = build_output_pairs(args.input, args.output)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    records: list[dict] = []
    for source, destination in pairs:
        try:
            record = process_pair(source, destination, config, args.save_maps)
        except Exception as exc:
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
                f"[OK] {source.name} -> {destination.name} "
                f"({record['width']}x{record['height']}, "
                f"gamma={record['gamma']:.3f}, "
                f"{record['elapsed_seconds']:.3f}s)"
            )

    failures = sum(record["status"] != "ok" for record in records)
    if args.manifest is not None:
        manifest_path = args.manifest
    elif args.input.is_dir():
        manifest_path = args.output / "manifest.json"
    else:
        manifest_path = None
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": "conservative_traditional_dcp_improved",
            "config": asdict(config),
            "total": len(records),
            "succeeded": len(records) - failures,
            "failed": failures,
            "records": records,
        }
        manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    for record in records:
        if record["status"] != "ok":
            print(f"[ERROR] {record['source']}: {record['error']}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
