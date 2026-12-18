"""下载评测图与 AOD-Net 预训练权重。"""

from __future__ import annotations

import urllib.request
from pathlib import Path

FOGGY_BENCH_URL = (
    "https://raw.githubusercontent.com/akutta/Haze-Removal/"
    "master/Matlab%20Code/Images/foggy_bench.jpg"
)
WEIGHT_URL = (
    "https://raw.githubusercontent.com/MayankSingal/PyTorch-Image-Dehazing/"
    "master/snapshots/dehazer.pth"
)


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"已存在: {dest}")
        return
    print(f"下载: {url}\n  -> {dest}")
    urllib.request.urlretrieve(url, dest)
    print(f"完成: {dest} ({dest.stat().st_size} bytes)")


def main() -> None:
    root = Path(__file__).resolve().parent
    download(FOGGY_BENCH_URL, root / "data" / "input" / "foggy_bench.jpg")
    download(WEIGHT_URL, root / "weights" / "dehazer.pth")


if __name__ == "__main__":
    main()
