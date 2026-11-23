import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError

from settings import (
    DEFAULT_CENTER_LAT,
    DEFAULT_CENTER_LON,
    DEFAULT_GEOGRAPHIC_CRS,
    DEFAULT_HEIGHT,
    DEFAULT_PROJECTED_CRS,
    DEFAULT_WIDTH,
    GRID_CELL_SIZE_M,
    GRID_METADATA_FILENAME,
)


def _transform_tuple(west: float, north: float, cell_size: float) -> list[float]:
    return [float(cell_size), 0.0, float(west), 0.0, -float(cell_size), float(north)]


def default_grid_metadata() -> Dict[str, Any]:
    transformer = Transformer.from_crs(DEFAULT_GEOGRAPHIC_CRS, DEFAULT_PROJECTED_CRS, always_xy=True)
    center_x, center_y = transformer.transform(DEFAULT_CENTER_LON, DEFAULT_CENTER_LAT)
    width_m = DEFAULT_WIDTH * GRID_CELL_SIZE_M
    height_m = DEFAULT_HEIGHT * GRID_CELL_SIZE_M
    west = float(center_x - width_m / 2.0)
    north = float(center_y + height_m / 2.0)
    return build_grid_metadata(
        crs=DEFAULT_PROJECTED_CRS,
        transform=_transform_tuple(west, north, GRID_CELL_SIZE_M),
        width=DEFAULT_WIDTH,
        height=DEFAULT_HEIGHT,
        center_lon=DEFAULT_CENTER_LON,
        center_lat=DEFAULT_CENTER_LAT,
        source="default_from_app_config",
    )


def build_grid_metadata(
    crs: str,
    transform: list[float],
    width: int,
    height: int,
    center_lon: Optional[float] = None,
    center_lat: Optional[float] = None,
    source: str = "generated",
) -> Dict[str, Any]:
    a, b, c, d, e, f = [float(v) for v in transform]
    west = c
    north = f
    east = c + a * width + b * height
    south = f + d * width + e * height

    meta: Dict[str, Any] = {
        "schema": "flash_flood_grid_meta_v1",
        "source": source,
        "projected_crs": crs,
        "geographic_crs": DEFAULT_GEOGRAPHIC_CRS,
        "central_meridian": 111.0,
        "linear_unit": "m",
        "width": int(width),
        "height": int(height),
        "pixel_size_x": abs(a),
        "pixel_size_y": abs(e),
        "transform": [a, b, c, d, e, f],
        "transform_convention": "x = a*(col+0.5) + b*(row+0.5) + c; y = d*(col+0.5) + e*(row+0.5) + f",
        "bounds_projected": {
            "west": float(min(west, east)),
            "south": float(min(south, north)),
            "east": float(max(west, east)),
            "north": float(max(south, north)),
        },
    }
    if center_lon is not None and center_lat is not None:
        transformer = Transformer.from_crs(DEFAULT_GEOGRAPHIC_CRS, crs, always_xy=True)
        center_x, center_y = transformer.transform(float(center_lon), float(center_lat))
        meta["center"] = {
            "lon": float(center_lon),
            "lat": float(center_lat),
            "x": float(center_x),
            "y": float(center_y),
        }
    return meta


def metadata_from_raster_profile(profile: Dict[str, Any], source: str = "generated") -> Dict[str, Any]:
    transform = profile["transform"]
    transform_values = [
        float(transform.a),
        float(transform.b),
        float(transform.c),
        float(transform.d),
        float(transform.e),
        float(transform.f),
    ]
    return build_grid_metadata(
        crs=str(profile["crs"]),
        transform=transform_values,
        width=int(profile["width"]),
        height=int(profile["height"]),
        center_lon=profile.get("_center_lon"),
        center_lat=profile.get("_center_lat"),
        source=source,
    )


def grid_metadata_path(folder_path: Path) -> Path:
    return Path(folder_path) / GRID_METADATA_FILENAME


NO_GRID = "缺少有效的网格坐标信息，只能按像元查看。"


def has_spatial_grid(meta, shape_hw) -> bool:
    if not isinstance(meta, dict) or str(meta.get("source", "")).startswith("default_from_app_config"):
        return False
    try:
        transform = np.asarray(meta["transform"], dtype=np.float64)
        if transform.shape != (6,) or not np.isfinite(transform).all():
            return False
        a, b, _, d, e, _ = transform
        if a * e == b * d or (meta["height"], meta["width"]) != tuple(shape_hw):
            return False
        return (CRS.from_user_input(meta["projected_crs"]).is_projected
                and CRS.from_user_input(meta.get("geographic_crs", "EPSG:4326")).is_geographic)
    except (KeyError, TypeError, ValueError, CRSError):
        return False


def read_grid_metadata(folder_path: Path) -> Tuple[Dict[str, Any], Path, bool]:
    path = grid_metadata_path(folder_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), path, True
    return {}, path, False


def write_grid_metadata(path: Path, metadata: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def forecast_metadata_path(forecast_path: Path) -> Path:
    path = Path(forecast_path)
    return path.with_name(f"{path.stem}_meta.json")


def pixel_to_projected(metadata: Dict[str, Any], col: Any, row: Any) -> Tuple[Any, Any]:
    a, b, c, d, e, f = [float(v) for v in metadata["transform"]]
    col_arr = np.asarray(col, dtype=np.float64)
    row_arr = np.asarray(row, dtype=np.float64)
    x = a * (col_arr + 0.5) + b * (row_arr + 0.5) + c
    y = d * (col_arr + 0.5) + e * (row_arr + 0.5) + f
    if np.ndim(x) == 0:
        return float(x), float(y)
    return x, y


def pixel_to_lonlat(metadata: Dict[str, Any], col: Any, row: Any) -> Tuple[Any, Any]:
    x, y = pixel_to_projected(metadata, col, row)
    transformer = Transformer.from_crs(
        metadata["projected_crs"],
        metadata.get("geographic_crs", DEFAULT_GEOGRAPHIC_CRS),
        always_xy=True,
    )
    lon, lat = transformer.transform(x, y)
    if np.ndim(np.asarray(lon)) == 0:
        return float(lon), float(lat)
    return lon, lat


def lonlat_to_pixel(metadata: Dict[str, Any], lon: float, lat: float) -> Tuple[int, int]:
    transformer = Transformer.from_crs(
        metadata.get("geographic_crs", DEFAULT_GEOGRAPHIC_CRS),
        metadata["projected_crs"],
        always_xy=True,
    )
    x, y = transformer.transform(float(lon), float(lat))

    a, b, c, d, e, f = [float(v) for v in metadata["transform"]]
    matrix = np.array([[a, b], [d, e]], dtype=np.float64)
    rhs = np.array([float(x) - c, float(y) - f], dtype=np.float64)
    col_row_center = np.linalg.solve(matrix, rhs)
    col = int(round(float(col_row_center[0] - 0.5)))
    row = int(round(float(col_row_center[1] - 0.5)))

    width = int(metadata["width"])
    height = int(metadata["height"])
    if col < 0 or col >= width or row < 0 or row >= height:
        raise ValueError(
            f"经纬度 ({lon}, {lat}) 不在当前网格范围内；换算像元为 ({col}, {row})，"
            f"有效范围为 x=0..{width - 1}, y=0..{height - 1}。"
        )
    return col, row


def coordinate_vectors(metadata: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    cols = np.arange(int(metadata["width"]), dtype=np.float64)
    rows = np.arange(int(metadata["height"]), dtype=np.float64)
    x, _ = pixel_to_projected(metadata, cols, np.zeros_like(cols))
    _, y = pixel_to_projected(metadata, np.zeros_like(rows), rows)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
