"""Validate that deep-learning outputs keep their input image resolution."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "input"
RESULTS = ROOT / "results"

CANDIDATES = (
    "DehazeFormer.png",
    "IPC-Original.png",
    "IPC-TTA.png",
    "IPC-T3.png",
    "IPC-T4.png",
    "IPC-Comb.png",
    "HazeFlow.png",
    "HazeFlow-T1.png",
    "HazeFlow-T2.png",
    "HazeFlow-T4.png",
    "HazeFlow-Final.png",
)
CASES = ("dehazeformer.png", "ipc_dehaze.png", "hazeflow.png", "aodnet.png")
BATCH = {
    "aodnet": "aodnet",
    "dl_select": "dl_select",
}


def size_of(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def main() -> int:
    inputs = sorted(
        path
        for path in INPUT.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    checked = 0
    mismatches: list[str] = []

    def check(path: Path, expected: tuple[int, int]) -> None:
        nonlocal checked
        if not path.is_file():
            mismatches.append(f"missing: {path.relative_to(ROOT)}")
            return
        checked += 1
        actual = size_of(path)
        if actual != expected:
            mismatches.append(
                f"{path.relative_to(ROOT)}: expected {expected[0]}x{expected[1]}, "
                f"got {actual[0]}x{actual[1]}"
            )

    for source in inputs:
        expected = size_of(source)
        for name in CANDIDATES:
            check(RESULTS / "candidates" / source.stem / name, expected)
        for name in CASES:
            check(RESULTS / "cases" / source.stem / name, expected)
        for method, suffix in BATCH.items():
            check(
                RESULTS / "batch" / method / f"{source.stem}_{suffix}.png",
                expected,
            )

    if mismatches:
        print("\n".join(mismatches))
        print(f"resolution check failed: {len(mismatches)} mismatches / {checked} checked")
        return 1
    print(f"resolution check passed: {checked} outputs across {len(inputs)} inputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
