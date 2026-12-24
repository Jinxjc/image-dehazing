"""Color Attenuation Prior: synthetic supervision and single-image dehazing."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from methods.image_io import imread_color

FEATURE_ORDER = ("value", "saturation")
BETA_RANGE = (0.8, 1.8)
ATMOSPHERE_RANGE = (0.8, 1.0)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def image_features(image_bgr: np.ndarray) -> np.ndarray:
    """Return normalized HSV value and saturation features in that order."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    return np.stack((hsv[:, :, 2] / 255.0, hsv[:, :, 1] / 255.0), axis=-1)


def _smooth_depth(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    grid_side = int(rng.integers(4, 11))
    grid = rng.uniform(0.0, 1.0, (grid_side, grid_side)).astype(np.float32)
    depth = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
    sigma = max(3.0, min(height, width) / 20.0)
    depth = cv2.GaussianBlur(depth, (0, 0), sigmaX=sigma, sigmaY=sigma)

    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    gradient = np.cos(angle) * xx / max(width - 1, 1)
    gradient += np.sin(angle) * yy / max(height - 1, 1)
    gradient = (gradient - gradient.min()) / max(float(np.ptp(gradient)), 1e-6)
    depth = 0.78 * depth + 0.22 * gradient
    low, high = np.percentile(depth, (2.0, 98.0))
    return np.clip((depth - low) / max(float(high - low), 1e-6), 0.0, 1.0)


def synthesize_haze(
    clear_bgr: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Create a hazy sample and its optical depth tau=beta*depth."""
    if clear_bgr is None or clear_bgr.ndim != 3 or clear_bgr.shape[2] != 3:
        raise ValueError("clear_bgr must be a non-empty three-channel BGR image")
    clear = clear_bgr.astype(np.float32) / 255.0
    height, width = clear.shape[:2]
    depth = _smooth_depth(height, width, rng)
    beta = float(rng.uniform(*BETA_RANGE))
    optical_depth = beta * depth
    transmission = np.exp(-optical_depth)
    atmosphere = rng.uniform(*ATMOSPHERE_RANGE, size=(1, 1, 3)).astype(np.float32)
    hazy = clear * transmission[:, :, None] + atmosphere * (1.0 - transmission[:, :, None])
    return np.clip(hazy * 255.0, 0, 255).astype(np.uint8), optical_depth.astype(np.float32)


def _sample_rows(
    paths: list[Path], variants: int, samples_per_variant: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    feature_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    for path in paths:
        clear = imread_color(path)
        if clear is None:
            raise ValueError(f"cannot read training image: {path}")
        height, width = clear.shape[:2]
        pixel_count = height * width
        sample_count = min(samples_per_variant, pixel_count)
        for _ in range(variants):
            hazy, tau = synthesize_haze(clear, rng)
            indices = rng.choice(pixel_count, size=sample_count, replace=False)
            feature_rows.append(image_features(hazy).reshape(-1, 2)[indices])
            target_rows.append(tau.reshape(-1)[indices])
    return np.concatenate(feature_rows), np.concatenate(target_rows)


def train_cap_model(
    clear_dir: Path,
    *,
    seed: int = 2026,
    validation_fraction: float = 0.2,
    haze_variants: int = 2,
    samples_per_variant: int = 1500,
) -> dict:
    """Fit an intercept plus V/S by least squares, splitting at source-image level."""
    if not clear_dir.is_dir():
        raise FileNotFoundError(f"training image directory not found: {clear_dir}")
    paths = sorted(
        path for path in clear_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(paths) < 5:
        raise ValueError(f"at least 5 clear images are required; found {len(paths)}")
    if not 0.0 < validation_fraction < 0.5 or haze_variants < 1 or samples_per_variant < 1:
        raise ValueError("invalid validation fraction or sample settings")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(paths))
    shuffled = [paths[int(index)] for index in order]
    validation_count = max(1, int(round(len(paths) * validation_fraction)))
    validation_paths = shuffled[:validation_count]
    training_paths = shuffled[validation_count:]

    train_x, train_y = _sample_rows(training_paths, haze_variants, samples_per_variant, rng)
    valid_x, valid_y = _sample_rows(validation_paths, haze_variants, samples_per_variant, rng)
    train_design = np.column_stack((np.ones(len(train_x)), train_x))
    theta, _, _, _ = np.linalg.lstsq(train_design, train_y.astype(np.float64), rcond=None)
    valid_design = np.column_stack((np.ones(len(valid_x)), valid_x))
    residual = valid_y - valid_design @ theta
    total = valid_y - valid_y.mean()
    ss_res = float(np.dot(residual, residual))
    ss_total = float(np.dot(total, total))

    validation = {
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "r2": 1.0 - ss_res / max(ss_total, 1e-12),
        "sample_count": int(len(valid_y)),
    }
    return {
        "model_type": "color_attenuation_prior_linear",
        "feature_order": list(FEATURE_ORDER),
        "target": "optical_depth_beta_times_depth",
        "theta": [float(value) for value in theta],
        "seed": seed,
        "beta_range": list(BETA_RANGE),
        "atmosphere_range": list(ATMOSPHERE_RANGE),
        "haze_variants_per_image": haze_variants,
        "samples_per_variant": samples_per_variant,
        "training_images": [path.name for path in training_paths],
        "validation_images": [path.name for path in validation_paths],
        "validation": validation,
    }


def load_cap_model(path: Path) -> dict:
    """Load and validate a trained CAP JSON model."""
    model = json.loads(path.read_text(encoding="utf-8"))
    if model.get("model_type") != "color_attenuation_prior_linear":
        raise ValueError(f"not a CAP model: {path}")
    if model.get("feature_order") != list(FEATURE_ORDER) or len(model.get("theta", [])) != 3:
        raise ValueError(f"invalid CAP model parameters: {path}")
    return model


def predict_optical_depth(image_bgr: np.ndarray, model: dict) -> np.ndarray:
    """Predict optical depth tau from normalized [V, S] features."""
    features = image_features(image_bgr)
    theta = np.asarray(model["theta"], dtype=np.float32)
    tau = theta[0] + theta[1] * features[:, :, 0] + theta[2] * features[:, :, 1]
    return np.clip(tau, 0.0, float(model["beta_range"][1])).astype(np.float32)


def _estimate_atmosphere(image: np.ndarray, tau: np.ndarray) -> np.ndarray:
    flat_tau = tau.reshape(-1)
    count = max(1, int(np.ceil(flat_tau.size * 0.001)))
    farthest = np.argpartition(flat_tau, -count)[-count:]
    return image.reshape(-1, 3)[farthest].mean(axis=0)


def cap_dehaze(
    image_bgr: np.ndarray,
    model: dict,
    *,
    radius: int = 40,
    epsilon: float = 1e-3,
    transmission_floor: float = 0.1,
) -> np.ndarray:
    """Apply CAP to a hazy image; it also accepts FR-DCP output for cascade tests."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("CAP input image is empty")
    from methods.dcp import _guided_filter

    image = image_bgr.astype(np.float32) / 255.0
    tau_raw = predict_optical_depth(image_bgr, model)
    guide = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    tau = _guided_filter(guide, tau_raw, radius=radius, eps=epsilon)
    tau = np.clip(tau, 0.0, float(model["beta_range"][1]))
    atmosphere = np.clip(_estimate_atmosphere(image, tau), 1e-4, 1.0)
    transmission = np.clip(np.exp(-tau), transmission_floor, 1.0)
    restored = (image - atmosphere[None, None, :]) / transmission[:, :, None] + atmosphere[None, None, :]
    return np.clip(restored * 255.0, 0, 255).astype(np.uint8)
