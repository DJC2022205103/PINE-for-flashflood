from typing import Optional

import numpy as np
from PyQt5.QtGui import QColor

def _build_colormap_lut() -> np.ndarray:
    ratios = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)

    low = ratios < 0.33
    mid = (ratios >= 0.33) & (ratios < 0.66)
    high = ratios >= 0.66

    if np.any(low):
        local = (ratios[low] / 0.33)[:, None]
        start = np.array([34, 94, 168], dtype=np.float32)
        end = np.array([112, 193, 179], dtype=np.float32)
        lut[low] = (start + (end - start) * local).astype(np.uint8)

    if np.any(mid):
        local = ((ratios[mid] - 0.33) / 0.33)[:, None]
        start = np.array([112, 193, 179], dtype=np.float32)
        end = np.array([254, 224, 139], dtype=np.float32)
        lut[mid] = (start + (end - start) * local).astype(np.uint8)

    if np.any(high):
        local = ((ratios[high] - 0.66) / 0.34)[:, None]
        start = np.array([254, 224, 139], dtype=np.float32)
        end = np.array([215, 48, 39], dtype=np.float32)
        lut[high] = (start + (end - start) * local).astype(np.uint8)

    return lut


COLORMAP_LUT = _build_colormap_lut()
DEFAULT_ROBUST_COVERAGE_PERCENT = 96.0


def sample_colormap(ratio: float) -> QColor:
    idx = int(np.clip(round(ratio * 255.0), 0, 255))
    rgb = COLORMAP_LUT[idx]
    return QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _text_width(metrics, text: str) -> int:
    if hasattr(metrics, "horizontalAdvance"):
        return int(metrics.horizontalAdvance(text))
    return int(metrics.width(text))


def _multiline_text_width(metrics, text: str) -> int:
    lines = str(text).splitlines() or [""]
    return max(_text_width(metrics, line) for line in lines)


def robust_color_range(array: np.ndarray, coverage_percent: float = DEFAULT_ROBUST_COVERAGE_PERCENT) -> tuple[float, float]:
    arr = np.asarray(array, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0

    nonzero = arr[np.abs(arr) > 1e-12]
    sample = nonzero if nonzero.size >= 32 else arr
    coverage = float(np.clip(coverage_percent, 1.0, 100.0))
    margin = (100.0 - coverage) * 0.5
    lo, hi = np.percentile(sample, [margin, 100.0 - margin])
    lo = float(lo)
    hi = float(hi)

    if hi - lo < 1e-12:
        actual_min = float(arr.min())
        actual_max = float(arr.max())
        if actual_max - actual_min >= 1e-12:
            return actual_min, actual_max
        pad = max(abs(actual_max) * 0.05, 1e-6)
        return actual_max - pad, actual_max + pad
    return lo, hi


def colorize_array(array: np.ndarray, min_val: Optional[float] = None, max_val: Optional[float] = None) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if min_val is None:
        min_val = float(arr.min())
    if max_val is None:
        max_val = float(arr.max())
    if max_val - min_val < 1e-12:
        indices = np.zeros_like(arr, dtype=np.uint8)
    else:
        indices = (((arr - min_val) / (max_val - min_val)).clip(0.0, 1.0) * 255.0).astype(np.uint8)
    return COLORMAP_LUT[indices]
