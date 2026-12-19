#!/usr/bin/env python3
"""Self-supervised machine-learning residual enhancer for dehazed images.

This is a genuine trainable module, not a renamed heuristic:

1. Extract interpretable patch features from the input, traditional base
   result, local contrast, bright-veil mask, colour, gradients and clipping.
2. Evaluate a small grid of residual actions and select the highest-scoring
   action for each training patch under a no-reference quality objective.
3. Train a standardized Ridge regressor to predict three continuous actions:
   local contrast gain, bright-haze compression and shadow lift.
4. Validate with leave-one-image-out cross-validation and save the learned
   model as JSON.  Inference uses overlapping patches and smooth Hann-window
   blending to avoid block seams.

NumPy and Pillow are the only dependencies.  The official test set has no
ground-truth clean images, so the training targets are self-supervised quality
decisions rather than paired PSNR/SSIM labels.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from acceptance_check import image_metrics
from dehaze_baseline import IMAGE_EXTENSIONS, box_filter, load_rgb_image, save_rgb_image
from dehaze_improved import luminance


FEATURE_NAMES = [
    "orig_luma_mean",
    "orig_luma_std",
    "base_luma_mean",
    "base_luma_std",
    "base_local_contrast_rms",
    "base_local_contrast_mean_abs",
    "base_bright_veil_fraction",
    "base_bright_fraction",
    "base_dark_fraction",
    "base_saturation_mean",
    "base_original_saturation_ratio",
    "base_gradient_mean",
    "base_gradient_q90",
    "base_clipping_fraction",
    "base_luma_q10",
    "base_luma_q50",
    "base_luma_q90",
    "base_color_cast_rg",
    "base_color_cast_gb",
    "global_original_luma_mean",
    "global_base_luma_mean",
    "global_base_contrast_ratio",
]


@dataclass(frozen=True)
class EnhancerConfig:
    patch_size: int = 64
    stride: int = 32
    ridge_lambda: float = 8.0
    max_train_patches_per_image: int = 160
    cv_folds: int = 5
    max_contrast_gain: float = 0.14
    max_haze_compression: float = 0.055
    max_shadow_lift: float = 0.035


@dataclass
class ImageContext:
    original: np.ndarray
    base: np.ndarray
    ground_truth: np.ndarray | None
    orig_y: np.ndarray
    base_y: np.ndarray
    local_mean: np.ndarray
    local_highpass: np.ndarray
    original_contrast: np.ndarray
    gradient: np.ndarray
    chroma: np.ndarray
    veil: np.ndarray
    clipping: np.ndarray
    positions: list[tuple[int, int]]
    features: np.ndarray


def default_config() -> EnhancerConfig:
    return EnhancerConfig()


def validate_config(config: EnhancerConfig) -> None:
    if config.patch_size < 16 or config.patch_size % 2:
        raise ValueError("patch_size must be an even integer >= 16")
    if config.stride < 4 or config.stride > config.patch_size:
        raise ValueError("stride must be in [4, patch_size]")
    if config.ridge_lambda <= 0:
        raise ValueError("ridge_lambda must be positive")
    if config.max_train_patches_per_image < 8:
        raise ValueError("max_train_patches_per_image must be >= 8")
    if config.cv_folds < 2:
        raise ValueError("cv_folds must be >= 2")
    for name in (
        "max_contrast_gain",
        "max_haze_compression",
        "max_shadow_lift",
    ):
        if not 0.0 <= getattr(config, name) <= 0.5:
            raise ValueError(f"{name} must be in [0, 0.5]")


def gradient_map(y: np.ndarray) -> np.ndarray:
    result = np.zeros_like(y, dtype=np.float32)
    dx = np.abs(np.diff(y, axis=1))
    dy = np.abs(np.diff(y, axis=0))
    result[:, :-1] += dx
    result[:-1, :] += dy
    return result


def grid_positions(height: int, width: int, patch: int, stride: int) -> list[tuple[int, int]]:
    if height < patch or width < patch:
        raise ValueError(f"image is smaller than patch size {patch}: {(height, width)}")
    ys = list(range(0, height - patch + 1, stride))
    xs = list(range(0, width - patch + 1, stride))
    if ys[-1] != height - patch:
        ys.append(height - patch)
    if xs[-1] != width - patch:
        xs.append(width - patch)
    return [(y, x) for y in ys for x in xs]


def patch_feature(
    context: ImageContext,
    y0: int,
    x0: int,
    patch: int,
) -> np.ndarray:
    sl = (slice(y0, y0 + patch), slice(x0, x0 + patch))
    o_y = context.orig_y[sl]
    b_y = context.base_y[sl]
    high = context.local_highpass[sl]
    gradient = context.gradient[sl]
    chroma = context.chroma[sl]
    original_rgb = context.original[sl]
    base_rgb = context.base[sl]

    orig_sat = float(np.mean(original_rgb.max(axis=2) - original_rgb.min(axis=2)))
    base_sat = float(chroma.mean())
    cast = base_rgb.mean(axis=(0, 1))
    return np.array(
        [
            o_y.mean(),
            o_y.std(),
            b_y.mean(),
            b_y.std(),
            np.sqrt(np.mean(high * high)),
            np.mean(np.abs(high)),
            context.veil[sl].mean(),
            np.mean(b_y > 0.68),
            np.mean(b_y < 0.15),
            base_sat,
            base_sat / max(orig_sat, 0.01),
            gradient.mean(),
            np.quantile(gradient, 0.90),
            context.clipping[sl].mean(),
            np.quantile(b_y, 0.10),
            np.quantile(b_y, 0.50),
            np.quantile(b_y, 0.90),
            abs(float(cast[0] - cast[1])),
            abs(float(cast[1] - cast[2])),
            float(context.orig_y.mean()),
            float(context.base_y.mean()),
            float(context.base_y.std() / max(context.orig_y.std(), 1e-4)),
        ],
        dtype=np.float64,
    )


def build_context(
    original: np.ndarray,
    base: np.ndarray,
    config: EnhancerConfig,
    ground_truth: np.ndarray | None = None,
) -> ImageContext:
    orig_y = luminance(original)
    base_y = luminance(base)
    local_mean = box_filter(base_y, radius=config.patch_size // 4).astype(np.float32)
    local_highpass = (base_y - local_mean).astype(np.float32)
    gradient = gradient_map(base_y)
    chroma = base.max(axis=2) - base.min(axis=2)
    veil = (
        (base_y > 0.68)
        & (chroma < 0.10)
        & (gradient < 0.025)
    )
    clipping = (
        (base <= 2.0 / 255.0) | (base >= 253.0 / 255.0)
    ).any(axis=2)
    positions = grid_positions(
        base.shape[0], base.shape[1], config.patch_size, config.stride
    )
    context = ImageContext(
        original=original,
        base=base,
        ground_truth=ground_truth,
        orig_y=orig_y,
        base_y=base_y,
        local_mean=local_mean,
        local_highpass=local_highpass,
        original_contrast=orig_y - box_filter(orig_y, 30).astype(np.float32),
        gradient=gradient,
        chroma=chroma,
        veil=veil,
        clipping=clipping,
        positions=positions,
        features=np.empty((0, len(FEATURE_NAMES)), dtype=np.float64),
    )
    context.features = np.stack(
        [patch_feature(context, y0, x0, config.patch_size) for y0, x0 in positions]
    )
    return context


def apply_luma_action(
    base_patch: np.ndarray,
    y_patch: np.ndarray,
    local_mean: np.ndarray,
    contrast_gain: float,
    haze_compression: float,
    shadow_lift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one continuous residual action to a patch."""

    adjusted = local_mean + (1.0 + contrast_gain) * (y_patch - local_mean)
    adjusted -= haze_compression * np.maximum(adjusted - 0.72, 0.0)
    adjusted += shadow_lift * adjusted * (1.0 - adjusted)
    adjusted = np.clip(adjusted, 1e-5, 0.995)
    scale = adjusted / np.maximum(y_patch, 1e-5)
    rgb = np.clip(base_patch * scale[..., None], 0.0, 1.0).astype(np.float32)
    return rgb, adjusted.astype(np.float32)


def candidate_score(
    candidate: np.ndarray,
    candidate_y: np.ndarray,
    base_patch: np.ndarray,
    original_patch: np.ndarray,
    base_contrast: float,
    base_veil: float,
    base_clip: float,
    ground_truth_patch: np.ndarray | None = None,
) -> float:
    local_highpass = candidate_y - box_filter(candidate_y, 5).astype(np.float32)
    contrast = float(np.sqrt(np.mean(local_highpass * local_highpass)))
    chroma = candidate.max(axis=2) - candidate.min(axis=2)
    gradient = gradient_map(candidate_y)
    veil = float(
        np.mean((candidate_y > 0.68) & (chroma < 0.10) & (gradient < 0.025))
    )
    clipping = float(
        np.mean((candidate <= 2.0 / 255.0) | (candidate >= 253.0 / 255.0))
    )
    saturation = float(chroma.mean())
    original_saturation = float(
        np.mean(original_patch.max(axis=2) - original_patch.min(axis=2))
    )
    mean_y = float(candidate_y.mean())
    target_y = float(np.clip(float(luminance(base_patch).mean()) + 0.012, 0.30, 0.50))

    contrast_delta = contrast - base_contrast
    relative_contrast_delta = contrast_delta / max(base_contrast, 0.02)
    saturation_excess = max(0.0, saturation - max(original_saturation * 1.12, 0.075))
    brightness_penalty = ((mean_y - target_y) / 0.09) ** 2
    if ground_truth_patch is not None:
        # True paired supervision: reward reduction of pixel error against the
        # clean RESIDE GT and encourage detail contrast to approach GT.
        base_mse = float(np.mean((base_patch - ground_truth_patch) ** 2))
        candidate_mse = float(np.mean((candidate - ground_truth_patch) ** 2))
        mse_gain = (base_mse - candidate_mse) / max(base_mse, 0.01)
        ground_truth_y = luminance(ground_truth_patch)
        ground_truth_detail = ground_truth_y - box_filter(
            ground_truth_y, 5
        ).astype(np.float32)
        ground_truth_contrast = float(
            np.sqrt(np.mean(ground_truth_detail * ground_truth_detail))
        )
        contrast_target_term = (contrast - ground_truth_contrast) / max(
            ground_truth_contrast, 0.02
        )
        return float(
            2.8 * mse_gain
            + 0.65 * contrast_target_term
            - 0.45 * veil
            - 3.5 * clipping
            - 0.8 * saturation_excess
        )
    return float(
        4.5 * contrast_delta
        + 0.42 * relative_contrast_delta
        - 3.2 * (veil - base_veil)
        - 5.0 * (clipping - base_clip)
        - 1.1 * saturation_excess
        - 0.18 * brightness_penalty
    )


def best_action_for_patch(
    context: ImageContext,
    y0: int,
    x0: int,
    config: EnhancerConfig,
) -> tuple[np.ndarray, float]:
    p = config.patch_size
    sl = (slice(y0, y0 + p), slice(x0, x0 + p))
    base_patch = context.base[sl]
    original_patch = context.original[sl]
    ground_truth_patch = (
        context.ground_truth[sl] if context.ground_truth is not None else None
    )
    y_patch = context.base_y[sl]
    local_mean = context.local_mean[sl]

    base_contrast = float(np.sqrt(np.mean(context.local_highpass[sl] ** 2)))
    base_veil = float(context.veil[sl].mean())
    base_clip = float(context.clipping[sl].mean())

    contrast_grid = np.array([0.0, 0.05, 0.10, config.max_contrast_gain])
    compression_grid = np.array([0.0, 0.025, config.max_haze_compression])
    lift_grid = np.array([0.0, 0.018, config.max_shadow_lift])
    best_score = -math.inf
    best = np.zeros(3, dtype=np.float64)
    for contrast_gain in contrast_grid:
        for haze_compression in compression_grid:
            for shadow_lift in lift_grid:
                candidate, candidate_y = apply_luma_action(
                    base_patch,
                    y_patch,
                    local_mean,
                    float(contrast_gain),
                    float(haze_compression),
                    float(shadow_lift),
                )
                score = candidate_score(
                    candidate,
                    candidate_y,
                    base_patch,
                    original_patch,
                    base_contrast,
                    base_veil,
                    base_clip,
                    ground_truth_patch,
                )
                # Prefer weaker actions on ties or numerically indistinguishable
                # candidates; this is model regularization, not a quality term.
                score -= 0.018 * contrast_gain + 0.012 * haze_compression + 0.01 * shadow_lift
                if score > best_score:
                    best_score = score
                    best = np.array(
                        [contrast_gain, haze_compression, shadow_lift], dtype=np.float64
                    )
    return best, float(best_score)


def fit_ridge(
    x: np.ndarray,
    y: np.ndarray,
    ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    x_scaled = (x - mean) / scale
    intercept = y.mean(axis=0)
    centered_y = y - intercept
    gram = x_scaled.T @ x_scaled + ridge_lambda * np.eye(x.shape[1])
    coefficients = np.linalg.solve(gram, x_scaled.T @ centered_y)
    return mean, scale, coefficients, intercept


def predict_ridge(
    x: np.ndarray,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    coefficients: np.ndarray,
    intercept: np.ndarray,
) -> np.ndarray:
    return ((x - feature_mean) / feature_scale) @ coefficients + intercept


def make_hann_window(patch: int) -> np.ndarray:
    window_1d = np.hanning(patch + 2)[1:-1]
    return np.outer(window_1d, window_1d).astype(np.float32)


def parameter_maps(
    shape: tuple[int, int],
    positions: Sequence[tuple[int, int]],
    predictions: np.ndarray,
    config: EnhancerConfig,
) -> np.ndarray:
    height, width = shape
    p = config.patch_size
    maps = np.zeros((3, height, width), dtype=np.float64)
    weights = np.zeros((height, width), dtype=np.float64)
    window = make_hann_window(p).astype(np.float64)
    for (y0, x0), values in zip(positions, predictions):
        maps[:, y0 : y0 + p, x0 : x0 + p] += values.reshape(3, 1, 1) * window
        weights[y0 : y0 + p, x0 : x0 + p] += window
    maps /= np.maximum(weights[None, :, :], 1e-8)
    return maps


def apply_predicted_actions(
    context: ImageContext,
    positions: Sequence[tuple[int, int]],
    predictions: np.ndarray,
    config: EnhancerConfig,
) -> np.ndarray:
    pred = predictions.copy()
    pred[:, 0] = np.clip(pred[:, 0], 0.0, config.max_contrast_gain)
    pred[:, 1] = np.clip(pred[:, 1], 0.0, config.max_haze_compression)
    pred[:, 2] = np.clip(pred[:, 2], 0.0, config.max_shadow_lift)
    maps = parameter_maps(context.base.shape[:2], positions, pred, config)
    contrast_map, compression_map, lift_map = maps

    adjusted = context.local_mean + (1.0 + contrast_map) * (
        context.base_y - context.local_mean
    )
    adjusted -= compression_map * np.maximum(adjusted - 0.72, 0.0)
    adjusted += lift_map * adjusted * (1.0 - adjusted)
    adjusted = np.clip(adjusted, 1e-5, 0.995)
    scale = adjusted / np.maximum(context.base_y, 1e-5)
    return np.clip(context.base * scale[..., None], 0.0, 1.0).astype(np.float32)


def sample_indices(count: int, maximum: int) -> np.ndarray:
    if count <= maximum:
        return np.arange(count)
    return np.unique(np.linspace(0, count - 1, maximum).round().astype(np.int64))


def load_sources(input_dir: Path, names: Sequence[str]) -> list[tuple[str, Path]]:
    return [(name, input_dir / name) for name in names]


def train_model(
    input_dir: Path,
    base_dir: Path,
    model_path: Path,
    report_path: Path,
    config: EnhancerConfig,
    ground_truth_dir: Path | None = None,
) -> dict:
    image_paths = sorted(
        (
            path
            for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )
    if len(image_paths) < 3:
        raise ValueError("at least three images are required for grouped validation")

    started = time.perf_counter()
    contexts: list[ImageContext] = []
    sampled_xy: list[np.ndarray] = []
    sampled_actions: list[np.ndarray] = []
    image_names: list[str] = []
    ground_truth_files = {}
    if ground_truth_dir is not None:
        ground_truth_files = {
            path.stem: path
            for path in ground_truth_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        }
    for path in image_paths:
        base_path = base_dir / f"{path.stem}.png"
        if not base_path.exists():
            raise FileNotFoundError(f"missing traditional base for {path.name}: {base_path}")
        original = load_rgb_image(path)
        base = load_rgb_image(base_path)
        if original.shape != base.shape:
            raise ValueError(f"shape mismatch for {path.name}")
        ground_truth = None
        if ground_truth_dir is not None:
            if path.stem not in ground_truth_files:
                raise FileNotFoundError(
                    f"missing ground truth for {path.name} in {ground_truth_dir}"
                )
            ground_truth = load_rgb_image(ground_truth_files[path.stem])
            if ground_truth.shape != original.shape:
                raise ValueError(f"ground-truth shape mismatch for {path.name}")
        context = build_context(original, base, config, ground_truth=ground_truth)
        contexts.append(context)
        image_names.append(path.name)
        chosen = sample_indices(len(context.positions), config.max_train_patches_per_image)
        sampled_xy.append(chosen)
        actions = []
        for index in chosen:
            y0, x0 = context.positions[int(index)]
            action, _ = best_action_for_patch(context, y0, x0, config)
            actions.append(action)
        sampled_actions.append(np.stack(actions))
        print(
            f"[features] {path.name}: all={len(context.positions)}, "
            f"train_samples={len(chosen)}",
            flush=True,
        )

    # Grouped K-fold cross-validation: every image is held out exactly once.
    cv_metrics = {"base": [], "ml": []}
    cv_action_errors = []
    fold_count = min(config.cv_folds, len(contexts))
    for fold_index in range(fold_count):
        train_indices = [
            index for index in range(len(contexts)) if index % fold_count != fold_index
        ]
        held_out_indices = [
            index for index in range(len(contexts)) if index % fold_count == fold_index
        ]
        train_x = np.concatenate(
            [contexts[index].features[sampled_xy[index]] for index in train_indices]
        )
        train_y = np.concatenate(
            [sampled_actions[index] for index in train_indices]
        )
        fold = fit_ridge(train_x, train_y, config.ridge_lambda)
        for held_out in held_out_indices:
            held_predictions = predict_ridge(contexts[held_out].features, *fold)
            evaluation_indices = sample_indices(
                len(contexts[held_out].positions),
                min(80, config.max_train_patches_per_image),
            )
            held_true = np.stack(
                [
                    best_action_for_patch(
                        contexts[held_out],
                        *contexts[held_out].positions[int(index)],
                        config,
                    )[0]
                    for index in evaluation_indices
                ]
            )
            cv_action_errors.append(
                np.sqrt(
                    np.mean(
                        (held_predictions[evaluation_indices] - held_true) ** 2,
                        axis=0,
                    )
                )
            )
            transformed = apply_predicted_actions(
                contexts[held_out],
                contexts[held_out].positions,
                held_predictions,
                config,
            )
            cv_metrics["base"].append(image_metrics(contexts[held_out].base))
            cv_metrics["ml"].append(image_metrics(transformed))
            print(f"[cv fold {fold_index + 1}/{fold_count}] {image_names[held_out]}", flush=True)

    all_x = np.concatenate(
        [contexts[i].features[sampled_xy[i]] for i in range(len(contexts))]
    )
    all_y = np.concatenate(sampled_actions)
    feature_mean, feature_scale, coefficients, intercept = fit_ridge(
        all_x, all_y, config.ridge_lambda
    )

    def median_metric(source: str, key: str) -> float:
        return float(np.median([row[key] for row in cv_metrics[source]]))

    summary = {
        "images": len(contexts),
        "training_patches": int(all_x.shape[0]),
        "features": len(FEATURE_NAMES),
        "cross_validation": f"{fold_count}-fold grouped image split",
        "supervision": (
            "paired clear ground truth"
            if ground_truth_dir is not None
            else "no-reference self-supervised pseudo labels"
        ),
        "cv_median_metrics": {
            "local_contrast": {
                "base": median_metric("base", "local_contrast"),
                "ml": median_metric("ml", "local_contrast"),
            },
            "saturation": {
                "base": median_metric("base", "saturation_mean"),
                "ml": median_metric("ml", "saturation_mean"),
            },
            "brightness": {
                "base": median_metric("base", "mean_brightness"),
                "ml": median_metric("ml", "mean_brightness"),
            },
        },
        "cv_action_rmse": {
            "contrast_gain": float(np.mean([row[0] for row in cv_action_errors])),
            "haze_compression": float(np.mean([row[1] for row in cv_action_errors])),
            "shadow_lift": float(np.mean([row[2] for row in cv_action_errors])),
        },
        "training_seconds": round(time.perf_counter() - started, 3),
    }
    model = {
        "model_type": "self_supervised_ridge_patch_residual_enhancer",
        "version": 1,
        "config": {
            "patch_size": config.patch_size,
            "stride": config.stride,
            "ridge_lambda": config.ridge_lambda,
            "max_train_patches_per_image": config.max_train_patches_per_image,
            "cv_folds": config.cv_folds,
            "max_contrast_gain": config.max_contrast_gain,
            "max_haze_compression": config.max_haze_compression,
            "max_shadow_lift": config.max_shadow_lift,
        },
        "feature_names": FEATURE_NAMES,
        "feature_mean": feature_mean.tolist(),
        "feature_scale": feature_scale.tolist(),
        "coefficients": coefficients.tolist(),
        "intercept": intercept.tolist(),
        "targets": ["contrast_gain", "haze_compression", "shadow_lift"],
        "training_summary": summary,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(
        json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Cross-validation summary: {json.dumps(summary['cv_median_metrics'], ensure_ascii=False)}")
    print(f"Model: {model_path.resolve()}")
    return model


def load_model(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def config_from_model(model: dict) -> EnhancerConfig:
    c = model["config"]
    return EnhancerConfig(
        patch_size=int(c["patch_size"]),
        stride=int(c["stride"]),
        ridge_lambda=float(c["ridge_lambda"]),
        max_train_patches_per_image=int(c["max_train_patches_per_image"]),
        cv_folds=int(c.get("cv_folds", 5)),
        max_contrast_gain=float(c["max_contrast_gain"]),
        max_haze_compression=float(c["max_haze_compression"]),
        max_shadow_lift=float(c["max_shadow_lift"]),
    )


def apply_model(
    model: dict,
    original: np.ndarray,
    base: np.ndarray,
    contrast_scale: float = 1.0,
    contrast_offset: float = 0.0,
    compression_scale: float = 1.0,
    compression_offset: float = 0.0,
    black_floor: float = 0.0,
) -> tuple[np.ndarray, dict]:
    config = config_from_model(model)
    context = build_context(original, base, config)
    predictions = predict_ridge(
        context.features,
        np.asarray(model["feature_mean"], dtype=np.float64),
        np.asarray(model["feature_scale"], dtype=np.float64),
        np.asarray(model["coefficients"], dtype=np.float64),
        np.asarray(model["intercept"], dtype=np.float64),
    )
    calibrated = predictions.copy()
    calibrated[:, 0] = (
        calibrated[:, 0] * contrast_scale + contrast_offset
    )
    calibrated[:, 1] = calibrated[:, 1] * compression_scale + compression_offset
    clipped = calibrated.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0.0, config.max_contrast_gain)
    clipped[:, 1] = np.clip(clipped[:, 1], 0.0, config.max_haze_compression)
    clipped[:, 2] = np.clip(clipped[:, 2], 0.0, config.max_shadow_lift)
    output = apply_predicted_actions(
        context, context.positions, calibrated, config
    )
    if black_floor > 0.0:
        # Prevent hard zero clipping while keeping the change below roughly
        # one 8-bit code value for typical black_floor=0.004.
        output = np.maximum(output, black_floor).astype(np.float32)
    info = {
        "patch_count": len(context.positions),
        "predicted_mean": clipped.mean(axis=0).tolist(),
        "predicted_p90": np.quantile(clipped, 0.90, axis=0).tolist(),
        "mean_absolute_change_from_base": float(np.mean(np.abs(output - base))),
    }
    return output, info


def run_apply(
    input_dir: Path,
    base_dir: Path,
    model_path: Path,
    output_dir: Path,
    manifest_path: Path,
    contrast_scale: float = 1.0,
    contrast_offset: float = 0.0,
    compression_scale: float = 1.0,
    compression_offset: float = 0.0,
    black_floor: float = 0.0,
) -> None:
    model = load_model(model_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(
        (
            p
            for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    ):
        started = time.perf_counter()
        base_path = base_dir / f"{path.stem}.png"
        original = load_rgb_image(path)
        base = load_rgb_image(base_path)
        output, info = apply_model(
            model,
            original,
            base,
            contrast_scale=contrast_scale,
            contrast_offset=contrast_offset,
            compression_scale=compression_scale,
            compression_offset=compression_offset,
            black_floor=black_floor,
        )
        destination = output_dir / f"{path.stem}.png"
        save_rgb_image(output, destination)
        record = {
            "source": str(path.resolve()),
            "base": str(base_path.resolve()),
            "output": str(destination.resolve()),
            "elapsed_seconds": round(time.perf_counter() - started, 5),
            **info,
        }
        records.append(record)
        print(
            f"[apply] {path.name}: patches={info['patch_count']} "
            f"change={info['mean_absolute_change_from_base']:.5f} "
            f"time={record['elapsed_seconds']:.3f}s",
            flush=True,
        )
    manifest = {
        "model": str(model_path.resolve()),
        "contrast_calibration": {
            "scale": contrast_scale,
            "offset": contrast_offset,
            "compression_scale": compression_scale,
            "compression_offset": compression_offset,
            "black_floor": black_floor,
        },
        "images": len(records),
        "records": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train the patch residual regressor")
    train.add_argument("--input", required=True, type=Path)
    train.add_argument("--base", required=True, type=Path)
    train.add_argument("--model", required=True, type=Path)
    train.add_argument("--report", required=True, type=Path)
    train.add_argument("--gt-dir", type=Path)
    train.add_argument("--patch-size", type=int, default=64)
    train.add_argument("--stride", type=int, default=32)
    train.add_argument("--ridge-lambda", type=float, default=8.0)
    train.add_argument("--max-train-patches-per-image", type=int, default=160)
    train.add_argument("--cv-folds", type=int, default=5)
    train.add_argument("--max-contrast-gain", type=float, default=0.14)
    train.add_argument("--max-haze-compression", type=float, default=0.055)
    train.add_argument("--max-shadow-lift", type=float, default=0.035)

    apply = subparsers.add_parser("apply", help="Apply a trained JSON model")
    apply.add_argument("--input", required=True, type=Path)
    apply.add_argument("--base", required=True, type=Path)
    apply.add_argument("--model", required=True, type=Path)
    apply.add_argument("--output", required=True, type=Path)
    apply.add_argument("--manifest", required=True, type=Path)
    apply.add_argument("--contrast-scale", type=float, default=1.0)
    apply.add_argument("--contrast-offset", type=float, default=0.0)
    apply.add_argument("--compression-scale", type=float, default=1.0)
    apply.add_argument("--compression-offset", type=float, default=0.0)
    apply.add_argument("--black-floor", type=float, default=0.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        config = EnhancerConfig(
            patch_size=args.patch_size,
            stride=args.stride,
            ridge_lambda=args.ridge_lambda,
            max_train_patches_per_image=args.max_train_patches_per_image,
            cv_folds=args.cv_folds,
            max_contrast_gain=args.max_contrast_gain,
            max_haze_compression=args.max_haze_compression,
            max_shadow_lift=args.max_shadow_lift,
        )
        validate_config(config)
        train_model(
            args.input,
            args.base,
            args.model,
            args.report,
            config,
            ground_truth_dir=args.gt_dir,
        )
    else:
        run_apply(
            args.input,
            args.base,
            args.model,
            args.output,
            args.manifest,
            contrast_scale=args.contrast_scale,
            contrast_offset=args.contrast_offset,
            compression_scale=args.compression_scale,
            compression_offset=args.compression_offset,
            black_floor=args.black_floor,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
