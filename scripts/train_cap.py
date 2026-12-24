"""Train a linear CAP model from clear images using synthetic haze."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.methods.cap import train_cap_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the linear CAP model")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="directory of clear training images",
    )
    parser.add_argument("--model", type=Path, default=ROOT / "src" / "methods" / "cap_model.json")
    parser.add_argument("--report", type=Path, default=ROOT / "results/metrics/cap_training.json")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--haze-variants", type=int, default=2)
    parser.add_argument("--samples-per-variant", type=int, default=1500)
    args = parser.parse_args()

    model = train_cap_model(
        args.input,
        seed=args.seed,
        haze_variants=args.haze_variants,
        samples_per_variant=args.samples_per_variant,
    )
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.model.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(model["validation"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"theta": model["theta"], "validation": model["validation"]}, indent=2))


if __name__ == "__main__":
    main()
