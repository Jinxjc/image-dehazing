"""Download the Haze-Removal test set (real foggy images) for staging/upload.

Source: https://github.com/akutta/Haze-Removal/tree/master/Matlab%20Code/Images

The full list is the canonical 17 files. pikachu.png is a clean (non-hazy) image
and is used only as a robustness control, not counted in dehazing evaluation.
"""
from __future__ import annotations

import os
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/akutta/Haze-Removal/master/Matlab%20Code/Images"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")

# (filename, is_hazy)
IMAGES = [
    ("FoggyKiss.jpg", True),
    ("Foggy_Day_in_Brussels_by_BenHeine.jpg", True),
    ("Haze.jpg", True),
    ("fishers.jpg", True),
    ("foggy-forest.jpg", True),
    ("foggy-school-morning.jpg", True),
    ("foggyHouse.jpg", True),
    ("foggy_bench.jpg", True),
    ("foggy_morning_bills.jpg", True),
    ("foggy_oaks.jpg", True),
    ("marin-headlands-bridge.jpg", True),
    ("meadows-foggy-smokey-sunbeams.jpg", True),
    ("tiananmen1.png", True),
    ("trees.png", True),
    ("trees_foggy.jpg", True),
    ("wolf.jpg", True),
    ("pikachu.png", False),  # clean control, not counted
]


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, is_hazy in IMAGES:
        url = f"{BASE_URL}/{urllib.parse.quote(name)}"
        out = os.path.join(OUT_DIR, name)
        if os.path.isfile(out):
            print(f"skip (exists): {name}")
            continue
        print(f"downloading: {name}  ({'hazy' if is_hazy else 'clean-control'})")
        urllib.request.urlretrieve(url, out)
    print(f"done -> {OUT_DIR}")


if __name__ == "__main__":
    import urllib.parse  # noqa: E402
    main()