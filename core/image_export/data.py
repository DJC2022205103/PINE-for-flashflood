"""Pure array-shaping helpers for prepared comparison-image data."""

import numpy as np


def _pad_or_trim_time(
    array: np.ndarray,
    steps: int,
    shape_hw: tuple[int, int],
) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != shape_hw:
        return np.zeros((steps, *shape_hw), dtype=np.float32)
    if arr.shape[0] >= steps:
        return arr[:steps].astype(np.float32, copy=False)
    out = np.zeros((steps, *shape_hw), dtype=np.float32)
    out[: arr.shape[0]] = arr
    return out


__all__ = ["_pad_or_trim_time"]
