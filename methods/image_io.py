"""OpenCV image I/O that also works with Unicode paths on Windows."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread_color(path: str | Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path: str | Path, image: np.ndarray) -> bool:
    suffix = Path(path).suffix or ".png"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        return False
    encoded.tofile(str(path))
    return True
