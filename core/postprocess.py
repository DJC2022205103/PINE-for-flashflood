from typing import Any, Dict

import numpy as np

from settings import (
    OUTPUT_DEPTH_SCALE,
    OUTPUT_VELOCITY_SCALE,
)


def denormalize_forecast_output(forecast: np.ndarray) -> np.ndarray:
    arr = np.asarray(forecast, dtype=np.float32).copy()
    if arr.ndim < 3 or arr.shape[-3] < 3:
        raise ValueError(f"预测结果形状必须包含 h/u/v 三个通道，当前为 {arr.shape}。")
    arr[..., 0, :, :] *= np.float32(OUTPUT_DEPTH_SCALE)
    arr[..., 1, :, :] *= np.float32(OUTPUT_VELOCITY_SCALE)
    arr[..., 2, :, :] *= np.float32(OUTPUT_VELOCITY_SCALE)
    return np.ascontiguousarray(arr)



def summarize_output(output: Any) -> Dict[str, Any]:
    arr = np.asarray(output, dtype=np.float32)
    return {
        'output_min': round(float(arr.min()), 6),
        'output_max': round(float(arr.max()), 6),
        'output_mean': round(float(arr.mean()), 6),
    }



def summarize_forecast_sequence(forecast: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(forecast, dtype=np.float32)
    depth = arr[:, 0]
    vel_u = arr[:, 1]
    vel_v = arr[:, 2]
    velocity = np.sqrt(np.square(vel_u) + np.square(vel_v))
    return {
        'forecast_steps': int(arr.shape[0]),
        'depth_min': round(float(depth.min()), 6),
        'depth_max': round(float(depth.max()), 6),
        'depth_mean': round(float(depth.mean()), 6),
        'velocity_mean': round(float(velocity.mean()), 6),
        'velocity_max': round(float(velocity.max()), 6),
    }



def summarize_forecast_step(frame: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(frame, dtype=np.float32)
    depth = arr[0]
    vel_u = arr[1]
    vel_v = arr[2]
    velocity = np.sqrt(np.square(vel_u) + np.square(vel_v))
    return {
        'depth_min': round(float(depth.min()), 6),
        'depth_max': round(float(depth.max()), 6),
        'depth_mean': round(float(depth.mean()), 6),
        'velocity_min': round(float(velocity.min()), 6),
        'velocity_max': round(float(velocity.max()), 6),
        'velocity_mean': round(float(velocity.mean()), 6),
    }
