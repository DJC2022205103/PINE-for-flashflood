from typing import Optional

import numpy as np

from settings import (
    CUM_RAIN_LOG1P_MAX_MM,
    RAINFALL_LOG1P_MAX_MM,
)


RAINFALL_LOG1P_DENOM = np.float32(np.log1p(RAINFALL_LOG1P_MAX_MM))
CUM_RAIN_LOG1P_DENOM = np.float32(np.log1p(CUM_RAIN_LOG1P_MAX_MM))



def denormalize_rainfall(rainfall: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(rainfall, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, None)
    return np.expm1(arr * RAINFALL_LOG1P_DENOM).astype(np.float32, copy=False)



def build_cumulative_rainfall_before(rainfall: np.ndarray, target_steps: Optional[int] = None) -> np.ndarray:
    """Build log1p-normalized cumulative rainfall before each forecast step."""
    rain = np.asarray(rainfall, dtype=np.float32)
    if rain.ndim != 3:
        raise ValueError(f"rainfall shape must be (T, H, W), got {rain.shape}.")
    if rain.shape[0] < 1:
        raise ValueError("rainfall must contain at least one frame.")

    steps = int(target_steps) if target_steps is not None else int(rain.shape[0])
    if steps < 1:
        raise ValueError("target_steps must be at least 1.")

    rain_mm = denormalize_rainfall(rain)
    if steps > rain_mm.shape[0]:
        padded = np.zeros((steps, rain_mm.shape[1], rain_mm.shape[2]), dtype=np.float32)
        padded[: rain_mm.shape[0]] = rain_mm
        rain_mm = padded
    else:
        rain_mm = rain_mm[:steps]

    cum_mm = np.cumsum(rain_mm, axis=0, dtype=np.float32)
    cum_before_mm = np.empty_like(cum_mm, dtype=np.float32)
    cum_before_mm[0] = 0.0
    if steps > 1:
        cum_before_mm[1:] = cum_mm[:-1]

    cum_norm = np.log1p(np.maximum(cum_before_mm, 0.0)) / CUM_RAIN_LOG1P_DENOM
    return np.ascontiguousarray(cum_norm.astype(np.float32, copy=False))


