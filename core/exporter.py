from pathlib import Path
from typing import Any, Dict

import numpy as np
from core.geospatial import NO_GRID, has_spatial_grid


def export_npy(output: Any, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(output, dict):
        np.save(target, output, allow_pickle=True)
    else:
        np.save(target, np.asarray(output, dtype=np.float32))
    return target


def export_forecast_geotiffs(forecast: np.ndarray, metadata: Dict[str, Any], output_dir: Path) -> list[Path]:
    import rasterio
    from affine import Affine

    arr = np.asarray(forecast, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[1] < 3:
        raise ValueError(f"预测结果形状必须为 (T, 3, H, W)，当前为 {arr.shape}。")

    if not has_spatial_grid(metadata, arr.shape[-2:]):
        raise ValueError(NO_GRID)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = Affine(*[float(value) for value in metadata["transform"]])
    crs = metadata.get("projected_crs")
    height = int(arr.shape[2])
    width = int(arr.shape[3])
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": -9999.0,
        "compress": "lzw",
        "BIGTIFF": "IF_SAFER",
    }

    written: list[Path] = []
    for step_index in range(arr.shape[0]):
        frame = arr[step_index]
        depth = np.nan_to_num(frame[0], nan=-9999.0, posinf=-9999.0, neginf=-9999.0).astype(np.float32, copy=False)
        velocity = np.sqrt(np.square(frame[1]) + np.square(frame[2]))
        velocity = np.nan_to_num(velocity, nan=-9999.0, posinf=-9999.0, neginf=-9999.0).astype(np.float32, copy=False)

        depth_path = output_dir / f"step_{step_index + 1:03d}_depth_m.tif"
        velocity_path = output_dir / f"step_{step_index + 1:03d}_velocity_ms.tif"
        for path, data in ((depth_path, depth), (velocity_path, velocity)):
            with rasterio.open(path, "w", **profile) as dst:
                dst.write(data, 1)
            written.append(path)

    return written
