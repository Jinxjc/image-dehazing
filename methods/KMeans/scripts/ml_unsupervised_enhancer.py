#!/usr/bin/env python3
"""Training-free unsupervised K-Means residual enhancer.

No offline dataset, labels, learned weights, or training phase are used.
For every input image the algorithm:

1. Extracts the same interpretable patch features used by the residual
   controller (brightness, contrast, veil, colour, gradients, clipping).
2. Standardizes features within the image and runs deterministic K-Means++
   clustering with Lloyd updates.
3. Scores candidate residual actions on a small sample from each cluster under
   a local no-reference quality objective and chooses one action per cluster.
4. Applies the cluster action maps through overlapping Hann windows.

This is transductive unsupervised learning at inference time, not a trained
model.  The project test images are only inputs to clustering and evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from dehaze_baseline import IMAGE_EXTENSIONS, load_rgb_image, save_rgb_image
from ml_dehaze_enhancer import (
    EnhancerConfig,
    apply_luma_action,
    apply_predicted_actions,
    build_context,
    candidate_score,
    sample_indices,
    validate_config,
)


def deterministic_kmeans(
    features: np.ndarray,
    clusters: int,
    iterations: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic K-Means++/Lloyd clustering without external libraries."""

    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("features must be a non-empty 2-D matrix")
    if not 1 <= clusters <= features.shape[0]:
        raise ValueError("clusters must be in [1, number of patches]")
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    x = (features - mean) / scale

    # Deterministic farthest-first/K-Means++ seeding.
    centers = np.empty((clusters, x.shape[1]), dtype=np.float64)
    first = int(np.argmax(np.sum((x - x.mean(axis=0)) ** 2, axis=1)))
    centers[0] = x[first]
    closest_distance = np.sum((x - centers[0]) ** 2, axis=1)
    for center_index in range(1, clusters):
        next_index = int(np.argmax(closest_distance))
        centers[center_index] = x[next_index]
        distance = np.sum((x - centers[center_index]) ** 2, axis=1)
        closest_distance = np.minimum(closest_distance, distance)

    labels = np.full(x.shape[0], -1, dtype=np.int64)
    for _ in range(iterations):
        distances = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(distances, axis=1)
        new_centers = centers.copy()
        for cluster in range(clusters):
            members = x[new_labels == cluster]
            if len(members) == 0:
                farthest = int(np.argmax(np.min(distances, axis=1)))
                new_centers[cluster] = x[farthest]
            else:
                new_centers[cluster] = members.mean(axis=0)
        if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers):
            centers = new_centers
            labels = new_labels
            break
        centers = new_centers
        labels = new_labels
    distances = np.sum((x - centers[labels]) ** 2, axis=1)
    inertia = float(distances.mean())
    return labels.astype(np.int64), centers.astype(np.float32), inertia


def best_cluster_action(
    context,
    positions: Sequence[tuple[int, int]],
    member_indices: np.ndarray,
    config: EnhancerConfig,
    max_samples: int,
) -> tuple[np.ndarray, float]:
    """Choose one residual action for a cluster by local quality optimization."""

    chosen = member_indices[sample_indices(len(member_indices), max_samples)]
    contrast_grid = np.array([0.0, 0.05, 0.10, config.max_contrast_gain])
    compression_grid = np.array([0.0, 0.025, config.max_haze_compression])
    lift_grid = np.array([0.0, 0.018, config.max_shadow_lift])
    best_score = -math.inf
    best_action = np.zeros(3, dtype=np.float64)
    p = config.patch_size

    for contrast_gain in contrast_grid:
        for haze_compression in compression_grid:
            for shadow_lift in lift_grid:
                scores = []
                for index in chosen:
                    y0, x0 = positions[int(index)]
                    sl = (slice(y0, y0 + p), slice(x0, x0 + p))
                    base_patch = context.base[sl]
                    y_patch = context.base_y[sl]
                    local_mean = context.local_mean[sl]
                    candidate, candidate_y = apply_luma_action(
                        base_patch,
                        y_patch,
                        local_mean,
                        float(contrast_gain),
                        float(haze_compression),
                        float(shadow_lift),
                    )
                    base_contrast = float(
                        np.sqrt(np.mean(context.local_highpass[sl] ** 2))
                    )
                    scores.append(
                        candidate_score(
                            candidate,
                            candidate_y,
                            base_patch,
                            context.original[sl],
                            base_contrast,
                            float(context.veil[sl].mean()),
                            float(context.clipping[sl].mean()),
                        )
                    )
                score = float(np.mean(scores))
                score -= (
                    0.018 * contrast_gain
                    + 0.012 * haze_compression
                    + 0.01 * shadow_lift
                )
                if score > best_score:
                    best_score = score
                    best_action = np.array(
                        [contrast_gain, haze_compression, shadow_lift],
                        dtype=np.float64,
                    )
    return best_action, float(best_score)


def enhance_image(
    original: np.ndarray,
    base: np.ndarray,
    config: EnhancerConfig,
    clusters: int,
    max_patches_per_cluster: int,
) -> tuple[np.ndarray, dict]:
    context = build_context(original, base, config)
    labels, centers, inertia = deterministic_kmeans(context.features, clusters)
    cluster_actions = []
    cluster_scores = []
    cluster_sizes = []
    for cluster in range(clusters):
        members = np.flatnonzero(labels == cluster)
        cluster_sizes.append(int(len(members)))
        action, score = best_cluster_action(
            context,
            context.positions,
            members,
            config,
            max_samples=max_patches_per_cluster,
        )
        cluster_actions.append(action)
        cluster_scores.append(score)
    action_array = np.stack(cluster_actions)
    patch_predictions = action_array[labels]
    output = apply_predicted_actions(
        context, context.positions, patch_predictions, config
    )
    info = {
        "patches": len(context.positions),
        "clusters": clusters,
        "cluster_sizes": cluster_sizes,
        "cluster_actions": [
            {
                "contrast_gain": round(float(action[0]), 6),
                "haze_compression": round(float(action[1]), 6),
                "shadow_lift": round(float(action[2]), 6),
                "objective_score": round(float(score), 6),
            }
            for action, score in zip(cluster_actions, cluster_scores)
        ],
        "normalized_inertia": round(inertia, 6),
        "mean_absolute_change_from_base": float(np.mean(np.abs(output - base))),
    }
    return output, info


def run(args: argparse.Namespace) -> int:
    base_config = EnhancerConfig()
    config = EnhancerConfig(
        patch_size=args.patch_size,
        stride=args.stride,
        max_train_patches_per_image=args.max_patches_per_cluster,
        cv_folds=base_config.cv_folds,
        max_contrast_gain=args.max_contrast_gain,
        max_haze_compression=args.max_haze_compression,
        max_shadow_lift=args.max_shadow_lift,
    )
    validate_config(config)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    started_all = time.perf_counter()
    for source in sorted(
        (
            p
            for p in args.input.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    ):
        started = time.perf_counter()
        base_path = args.base / f"{source.stem}.png"
        original = load_rgb_image(source)
        base = load_rgb_image(base_path)
        output, info = enhance_image(
            original,
            base,
            config,
            clusters=args.clusters,
            max_patches_per_cluster=args.max_patches_per_cluster,
        )
        destination = args.output / f"{source.stem}.png"
        save_rgb_image(output, destination)
        record = {
            "source": str(source.resolve()),
            "base": str(base_path.resolve()),
            "output": str(destination.resolve()),
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            **info,
        }
        records.append(record)
        print(
            f"[unsupervised] {source.name}: patches={info['patches']} "
            f"change={info['mean_absolute_change_from_base']:.5f} "
            f"inertia={info['normalized_inertia']:.4f} "
            f"time={record['elapsed_seconds']:.2f}s",
            flush=True,
        )
    manifest = {
        "method": "training_free_deterministic_kmeans_residual_enhancer",
        "training_required": False,
        "labels_required": False,
        "offline_weights": False,
        "clusters": args.clusters,
        "total_seconds": round(time.perf_counter() - started_all, 3),
        "images": len(records),
        "records": records,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--max-patches-per-cluster", type=int, default=28)
    parser.add_argument("--max-contrast-gain", type=float, default=0.12)
    parser.add_argument("--max-haze-compression", type=float, default=0.05)
    parser.add_argument("--max-shadow-lift", type=float, default=0.03)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
