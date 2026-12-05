from __future__ import annotations

import json
import tempfile
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.merge import merge as rio_merge
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds

from app_runtime.paths import EXAMPLES_DIR
from settings import (
    DEFAULT_GEOGRAPHIC_CRS,
    DEFAULT_HEIGHT,
    DEFAULT_PROJECTED_CRS,
    DEFAULT_WIDTH,
    GRID_CELL_SIZE_M,
    GRID_METADATA_FILENAME,
    STATIC_DATA_FILENAME,
)


STATIC_CHANNEL_NAMES = [
    "dem_norm",
    "lai_norm",
    "sand_norm",
    "clay_norm",
    "som_norm",
    "slope_rad_norm",
    "flow_acc_log_norm",
    "sin_aspect_norm",
    "cos_aspect_norm",
    "streams_mask",
    "hand_norm",
    "dist_to_stream_norm",
    "twi_norm",
]

COORDINATE_MODE_CENTER = "center"
COORDINATE_MODE_OUTLET = "outlet"
WINDOW_ALIGNMENT_CENTER = "center"
WINDOW_ALIGNMENT_VALUES = {
    "center",
    "top",
    "bottom",
    "left",
    "right",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
}
OUTLET_ANALYSIS_PIXEL_SIZE_M = 30.0
OUTLET_ANALYSIS_WINDOW_CELLS = (2001, 3003, 4005)
OUTLET_SNAP_RADIUS_M = 900.0
OUTLET_DISPLAY_MARGIN_M = 1800.0
MAX_BOUNDARY_SEGMENTS = 30000

_HGT_INDEX_CACHE: dict[str, str] | None = None


def sanitize_basin_name(name: str) -> str:
    value = str(name).strip()
    if not value:
        raise ValueError("请输入流域名称。")
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    value = value.strip(" .")
    if not value:
        raise ValueError("流域名称不能只包含非法路径字符。")
    return value


def resolve_output_dtype(precision: str) -> np.dtype:
    value = str(precision).strip().lower()
    if value == "fp16":
        return np.dtype(np.float16)
    if value == "fp32":
        return np.dtype(np.float32)
    raise ValueError("数据精度只支持 fp16 或 fp32。")


def normalize_coordinate_mode(mode: str | None) -> str:
    value = str(mode or "").strip().lower()
    if value in {"center", "中心", "经纬度作为中心点"}:
        return COORDINATE_MODE_CENTER
    if value in {"outlet", "出口", "经纬度作为流域出口"}:
        return COORDINATE_MODE_OUTLET
    raise ValueError("经纬度关系只能选择“经纬度作为中心点”或“经纬度作为流域出口”。")


def normalize_window_alignment(value: str | None) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "": WINDOW_ALIGNMENT_CENTER,
        "none": WINDOW_ALIGNMENT_CENTER,
        "default": WINDOW_ALIGNMENT_CENTER,
        "center": WINDOW_ALIGNMENT_CENTER,
        "居中": WINDOW_ALIGNMENT_CENTER,
        "top": "top",
        "上": "top",
        "靠上": "top",
        "bottom": "bottom",
        "下": "bottom",
        "靠下": "bottom",
        "left": "left",
        "左": "left",
        "靠左": "left",
        "right": "right",
        "右": "right",
        "靠右": "right",
        "top_left": "top_left",
        "left_top": "top_left",
        "左上": "top_left",
        "靠左上": "top_left",
        "top_right": "top_right",
        "right_top": "top_right",
        "右上": "top_right",
        "靠右上": "top_right",
        "bottom_left": "bottom_left",
        "left_bottom": "bottom_left",
        "左下": "bottom_left",
        "靠左下": "bottom_left",
        "bottom_right": "bottom_right",
        "right_bottom": "bottom_right",
        "右下": "bottom_right",
        "靠右下": "bottom_right",
    }
    aligned = mapping.get(text, text)
    if aligned not in WINDOW_ALIGNMENT_VALUES:
        raise ValueError("出口模式窗口位置只支持：居中、靠上、靠下、靠左、靠右、左上、左下、右上、右下。")
    return aligned


def read_existing_static_context(
    basin_name: str,
    *,
    output_root: Path | None = None,
    require_static: bool = True,
) -> Dict[str, Any]:
    """Read the reusable coordinate contract from an existing basin.

    The stored coordinate mode is part of the contract: the same numeric point
    means different things when it is a grid center versus a basin outlet.
    Automatic regeneration therefore refuses legacy metadata whose mode cannot
    be mapped safely to one of the two supported generation modes.
    """

    destination_root = EXAMPLES_DIR if output_root is None else Path(output_root)
    basin_dir = destination_root / sanitize_basin_name(basin_name)
    metadata_path = basin_dir / GRID_METADATA_FILENAME
    static_path = basin_dir / STATIC_DATA_FILENAME
    if not basin_dir.is_dir():
        raise FileNotFoundError(f"找不到已有流域目录：{basin_dir}")
    if require_static and not static_path.is_file():
        raise FileNotFoundError(f"找不到该流域的静态数据：{static_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"找不到该流域的网格元数据：{metadata_path}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"已有流域网格元数据无法读取：{metadata_path}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"已有流域网格元数据必须是 JSON 对象：{metadata_path}")

    lon = metadata.get("input_lon")
    lat = metadata.get("input_lat")
    inferred_role = None
    if lon is None or lat is None:
        input_point = metadata.get("input_point")
        if isinstance(input_point, dict):
            lon = input_point.get("lon")
            lat = input_point.get("lat")
            inferred_role = input_point.get("role")
    if lon is None or lat is None:
        for role in (COORDINATE_MODE_OUTLET, COORDINATE_MODE_CENTER):
            point = metadata.get(role)
            if isinstance(point, dict) and point.get("lon") is not None and point.get("lat") is not None:
                lon = point["lon"]
                lat = point["lat"]
                inferred_role = role
                break
    if lon is None or lat is None:
        raise ValueError(f"已有流域元数据中缺少经纬度信息：{metadata_path}")

    try:
        longitude = float(lon)
        latitude = float(lat)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"已有流域元数据中的经纬度格式不正确：{metadata_path}") from exc
    if not np.isfinite(longitude) or not np.isfinite(latitude):
        raise ValueError(f"已有流域元数据中的经纬度不是有限数值：{metadata_path}")
    if not -180.0 <= longitude <= 180.0 or not -90.0 <= latitude <= 90.0:
        raise ValueError(f"已有流域元数据中的经纬度超出有效范围：{metadata_path}")

    if inferred_role is None:
        input_point = metadata.get("input_point")
        if isinstance(input_point, dict):
            inferred_role = input_point.get("role")
    if inferred_role is None:
        if isinstance(metadata.get(COORDINATE_MODE_OUTLET), dict):
            inferred_role = COORDINATE_MODE_OUTLET
        elif isinstance(metadata.get(COORDINATE_MODE_CENTER), dict):
            inferred_role = COORDINATE_MODE_CENTER

    raw_mode = metadata.get("coordinate_mode") or inferred_role
    try:
        coordinate_mode = normalize_coordinate_mode(raw_mode)
    except ValueError as exc:
        raise ValueError(
            f"已有流域的坐标含义无法安全复用，请重新填写经纬度和坐标类型：{metadata_path}"
        ) from exc

    if coordinate_mode == COORDINATE_MODE_CENTER:
        window_alignment = WINDOW_ALIGNMENT_CENTER
    else:
        raw_alignment = metadata.get("window_alignment")
        outlet = metadata.get("outlet")
        if not raw_alignment and isinstance(outlet, dict):
            raw_alignment = outlet.get("window_alignment")
        window_alignment = normalize_window_alignment(raw_alignment)

    dtype_text = str(metadata.get("static_data_dtype") or "").strip().lower()
    precision = "fp16" if dtype_text in {"float16", "fp16"} else "fp32"
    return {
        "basin_name": basin_dir.name,
        "basin_dir": str(basin_dir),
        "metadata_path": str(metadata_path),
        "static_path": str(static_path),
        "lon": longitude,
        "lat": latitude,
        "coordinate_mode": coordinate_mode,
        "window_alignment": window_alignment,
        "precision": precision,
        "metadata": metadata,
    }


def _project_lonlat(lon: float, lat: float, crs: str = DEFAULT_PROJECTED_CRS) -> tuple[float, float]:
    transformer = Transformer.from_crs(DEFAULT_GEOGRAPHIC_CRS, crs, always_xy=True)
    x, y = transformer.transform(float(lon), float(lat))
    return float(x), float(y)


def _unproject_xy(x: float, y: float, crs: str = DEFAULT_PROJECTED_CRS) -> tuple[float, float]:
    transformer = Transformer.from_crs(crs, DEFAULT_GEOGRAPHIC_CRS, always_xy=True)
    lon, lat = transformer.transform(float(x), float(y))
    return float(lon), float(lat)


def _build_target_profile_from_projected(
    center_x: float,
    center_y: float,
    width: int,
    height: int,
    pixel_size: float,
    crs: str = DEFAULT_PROJECTED_CRS,
) -> dict:
    width_m = width * pixel_size
    height_m = height * pixel_size
    west = float(center_x - width_m / 2.0)
    north = float(center_y + height_m / 2.0)
    center_lon, center_lat = _unproject_xy(center_x, center_y, crs)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "width": int(width),
        "height": int(height),
        "crs": crs,
        "transform": from_origin(west, north, pixel_size, pixel_size),
        "nodata": np.nan,
    }
    profile["_center_lon"] = center_lon
    profile["_center_lat"] = center_lat
    profile["_center_x"] = float(center_x)
    profile["_center_y"] = float(center_y)
    profile["_west"] = west
    profile["_east"] = float(west + width_m)
    profile["_north"] = north
    profile["_south"] = float(north - height_m)
    return profile


def _pixel_from_projected(profile: dict, x: float, y: float, *, clamp: bool = True) -> tuple[int, int]:
    col_f, row_f = ~profile["transform"] * (float(x), float(y))
    col = int(round(col_f - 0.5))
    row = int(round(row_f - 0.5))
    width = int(profile["width"])
    height = int(profile["height"])
    if clamp:
        col = int(np.clip(col, 0, width - 1))
        row = int(np.clip(row, 0, height - 1))
    elif col < 0 or col >= width or row < 0 or row >= height:
        raise ValueError(f"点位不在当前网格内：col={col}, row={row}")
    return col, row


def _projected_from_pixel(profile: dict, col: float, row: float) -> tuple[float, float]:
    x, y = profile["transform"] * (float(col) + 0.5, float(row) + 0.5)
    return float(x), float(y)


def _cached_hgt_index(gs) -> dict[str, str]:
    global _HGT_INDEX_CACHE
    if _HGT_INDEX_CACHE is None:
        _HGT_INDEX_CACHE = gs._build_hgt_index(gs.DEM_ALL_DIR)
    return _HGT_INDEX_CACHE


def _read_dem_from_hgt_tiles_dynamic(gs, target_profile: dict) -> np.ndarray:
    west = float(target_profile["_west"])
    east = float(target_profile["_east"])
    south = float(target_profile["_south"])
    north = float(target_profile["_north"])
    minx_wgs84, miny_wgs84, maxx_wgs84, maxy_wgs84 = transform_bounds(
        str(target_profile["crs"]),
        DEFAULT_GEOGRAPHIC_CRS,
        west,
        south,
        east,
        north,
        densify_pts=21,
    )

    hgt_index = _cached_hgt_index(gs)
    tiles = gs._find_needed_hgt_tiles(minx_wgs84, miny_wgs84, maxx_wgs84, maxy_wgs84)
    found = [hgt_index[t.lower()] for t in tiles if t.lower() in hgt_index]
    missing = [t for t in tiles if t.lower() not in hgt_index]
    if missing:
        raise RuntimeError(f"输出范围内缺少 HGT 瓦片: {missing}")
    if not found:
        raise RuntimeError("没有找到任何可用 HGT 瓦片")

    datasets = [gs._open_hgt_as_dataset(path) for path in found]
    try:
        mosaic, mosaic_transform = rio_merge(datasets, nodata=-32768)
    finally:
        for ds in datasets:
            ds.close()

    dem = np.full((int(target_profile["height"]), int(target_profile["width"])), np.nan, dtype=np.float32)
    reproject(
        source=mosaic[0].astype(np.float32),
        destination=dem,
        src_transform=mosaic_transform,
        src_crs=DEFAULT_GEOGRAPHIC_CRS,
        src_nodata=-32768,
        dst_transform=target_profile["transform"],
        dst_crs=str(target_profile["crs"]),
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
        num_threads=2,
    )
    return dem.astype(np.float32)


def _write_analysis_raster(path: Path, array: np.ndarray, profile: dict, *, dtype: str, nodata: float | int) -> None:
    arr = np.asarray(array)
    prof = profile.copy()
    prof.update(
        driver="GTiff",
        dtype=dtype,
        count=1,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        nodata=nodata,
        BIGTIFF="IF_SAFER",
    )
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(dtype), 1)


def _snap_outlet_to_flow_accumulation(flow_acc: np.ndarray, row: int, col: int, radius_cells: int) -> tuple[int, int]:
    height, width = flow_acc.shape
    radius = max(0, int(radius_cells))
    r0 = max(0, int(row) - radius)
    r1 = min(height, int(row) + radius + 1)
    c0 = max(0, int(col) - radius)
    c1 = min(width, int(col) + radius + 1)
    window = np.asarray(flow_acc[r0:r1, c0:c1], dtype=np.float64)
    if window.size == 0 or not np.isfinite(window).any():
        return int(row), int(col)
    local_index = int(np.nanargmax(np.nan_to_num(window, nan=-np.inf)))
    dr, dc = np.unravel_index(local_index, window.shape)
    return int(r0 + dr), int(c0 + dc)


def _delineate_watershed_for_profile(gs, profile: dict, dem: np.ndarray, outlet_x: float, outlet_y: float) -> dict:
    outlet_col, outlet_row = _pixel_from_projected(profile, outlet_x, outlet_y, clamp=True)
    with tempfile.TemporaryDirectory(prefix="flashflood_basin_", dir=str(Path(gs.PROJECT_DIR))) as tmp:
        tmp_dir = Path(tmp)
        dem_tif = tmp_dir / "dem.tif"
        filled_tif = tmp_dir / "filled.tif"
        acc_tif = tmp_dir / "acc.tif"
        pointer_tif = tmp_dir / "pointer.tif"
        pour_tif = tmp_dir / "pour.tif"
        watershed_tif = tmp_dir / "watershed.tif"

        _write_analysis_raster(dem_tif, np.nan_to_num(dem, nan=-9999.0), profile, dtype="float32", nodata=-9999.0)
        wbt = gs.build_wbt(str(tmp_dir))

        try:
            gs._run_wbt_step(wbt.fill_depressions, str(filled_tif), "流域分析填洼", str(dem_tif), str(filled_tif), tries=8)
        except Exception:
            filled0_tif = tmp_dir / "filled0.tif"
            gs.myfill(str(dem_tif), str(filled0_tif))
            gs._run_wbt_step(wbt.fill_depressions, str(filled_tif), "流域分析填洼", str(filled0_tif), str(filled_tif), tries=8)

        gs._run_wbt_step(
            wbt.d8_flow_accumulation,
            str(acc_tif),
            "流域分析汇流累积",
            str(filled_tif),
            str(acc_tif),
            "cells",
            tries=8,
        )
        with rasterio.open(acc_tif) as src:
            flow_acc = src.read(1).astype(np.float32)

        snap_radius_cells = int(round(OUTLET_SNAP_RADIUS_M / float(abs(profile["transform"].a))))
        snapped_row, snapped_col = _snap_outlet_to_flow_accumulation(flow_acc, outlet_row, outlet_col, snap_radius_cells)
        pour = np.zeros((int(profile["height"]), int(profile["width"])), dtype=np.int16)
        pour[snapped_row, snapped_col] = 1
        _write_analysis_raster(pour_tif, pour, profile, dtype="int16", nodata=0)

        gs._run_wbt_step(wbt.d8_pointer, str(pointer_tif), "流域分析流向", str(filled_tif), str(pointer_tif), tries=8)
        gs._run_wbt_step(
            wbt.watershed,
            str(watershed_tif),
            "流域范围提取",
            str(pointer_tif),
            str(pour_tif),
            str(watershed_tif),
            tries=8,
        )
        with rasterio.open(watershed_tif) as src:
            watershed = src.read(1)

    mask = np.asarray(watershed > 0, dtype=bool)
    if not mask.any():
        raise RuntimeError("未能从指定出口点提取到有效流域范围。")
    rows, cols = np.where(mask)
    min_col = int(cols.min())
    max_col = int(cols.max())
    min_row = int(rows.min())
    max_row = int(rows.max())
    center_col = (min_col + max_col) / 2.0
    center_row = (min_row + max_row) / 2.0
    center_x, center_y = _projected_from_pixel(profile, center_col, center_row)
    snapped_x, snapped_y = _projected_from_pixel(profile, snapped_col, snapped_row)
    return {
        "mask": mask,
        "profile": profile,
        "center_x": center_x,
        "center_y": center_y,
        "snap_col": int(snapped_col),
        "snap_row": int(snapped_row),
        "snap_x": snapped_x,
        "snap_y": snapped_y,
        "source_col": int(outlet_col),
        "source_row": int(outlet_row),
        "cell_count": int(mask.sum()),
        "bbox_pixels": {
            "min_col": min_col,
            "max_col": max_col,
            "min_row": min_row,
            "max_row": max_row,
        },
        "touches_edge": bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()),
    }


def _reproject_basin_mask_to_profile(mask: np.ndarray, source_profile: dict, target_profile: dict) -> np.ndarray:
    destination = np.zeros((int(target_profile["height"]), int(target_profile["width"])), dtype=np.uint8)
    reproject(
        source=mask.astype(np.uint8),
        destination=destination,
        src_transform=source_profile["transform"],
        src_crs=str(source_profile["crs"]),
        src_nodata=0,
        dst_transform=target_profile["transform"],
        dst_crs=str(target_profile["crs"]),
        dst_nodata=0,
        resampling=Resampling.nearest,
        num_threads=2,
    )
    return destination.astype(bool)


def _boundary_segments_from_mask(mask: np.ndarray, max_segments: int = MAX_BOUNDARY_SEGMENTS) -> List[List[List[float]]]:
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    segments: List[List[List[float]]] = []
    rows, cols = np.where(mask)
    for row, col in zip(rows.tolist(), cols.tolist()):
        top_open = row == 0 or not mask[row - 1, col]
        bottom_open = row == height - 1 or not mask[row + 1, col]
        left_open = col == 0 or not mask[row, col - 1]
        right_open = col == width - 1 or not mask[row, col + 1]
        if top_open:
            segments.append([[float(col), float(row)], [float(col + 1), float(row)]])
        if bottom_open:
            segments.append([[float(col), float(row + 1)], [float(col + 1), float(row + 1)]])
        if left_open:
            segments.append([[float(col), float(row)], [float(col), float(row + 1)]])
        if right_open:
            segments.append([[float(col + 1), float(row)], [float(col + 1), float(row + 1)]])
    if len(segments) > max_segments:
        stride = int(np.ceil(len(segments) / max_segments))
        segments = segments[::stride]
    return segments


def _basin_bbox_projected(result: dict) -> tuple[float, float, float, float]:
    profile = result["profile"]
    bbox = result["bbox_pixels"]
    pixel_size = float(abs(profile["transform"].a))
    west = float(profile["_west"]) + int(bbox["min_col"]) * pixel_size
    east = float(profile["_west"]) + (int(bbox["max_col"]) + 1) * pixel_size
    north = float(profile["_north"]) - int(bbox["min_row"]) * pixel_size
    south = float(profile["_north"]) - (int(bbox["max_row"]) + 1) * pixel_size
    return west, south, east, north


def _choose_aligned_window_center(result: dict, alignment: str, outlet_x: float, outlet_y: float) -> tuple[float, float]:
    half_window_m = DEFAULT_WIDTH * GRID_CELL_SIZE_M / 2.0
    margin_m = min(OUTLET_DISPLAY_MARGIN_M, half_window_m * 0.45)
    west, south, east, north = _basin_bbox_projected(result)
    west = min(west, float(outlet_x), float(result["snap_x"]))
    east = max(east, float(outlet_x), float(result["snap_x"]))
    south = min(south, float(outlet_y), float(result["snap_y"]))
    north = max(north, float(outlet_y), float(result["snap_y"]))

    center_x = (west + east) / 2.0
    center_y = (south + north) / 2.0
    if "left" in alignment:
        center_x = west - margin_m + half_window_m
    elif "right" in alignment:
        center_x = east + margin_m - half_window_m
    if "top" in alignment:
        center_y = north + margin_m - half_window_m
    elif "bottom" in alignment:
        center_y = south - margin_m + half_window_m

    min_center_x = east + margin_m - half_window_m
    max_center_x = west - margin_m + half_window_m
    min_center_y = north + margin_m - half_window_m
    max_center_y = south - margin_m + half_window_m
    if min_center_x <= max_center_x:
        center_x = float(np.clip(center_x, min_center_x, max_center_x))
    else:
        center_x = (west + east) / 2.0
    if min_center_y <= max_center_y:
        center_y = float(np.clip(center_y, min_center_y, max_center_y))
    else:
        center_y = (south + north) / 2.0
    return float(center_x), float(center_y)


def _build_outlet_target_profile_and_overlay(gs, lon, lat, window_alignment, crs, dem_source, report):
    from services.pine_online import read_dem
    outlet_x, outlet_y = _project_lonlat(lon, lat, crs)
    alignment = normalize_window_alignment(window_alignment)
    last_result: dict | None = None
    for index, cells in enumerate(OUTLET_ANALYSIS_WINDOW_CELLS):
        analysis_profile = _build_target_profile_from_projected(
            outlet_x,
            outlet_y,
            int(cells),
            int(cells),
            OUTLET_ANALYSIS_PIXEL_SIZE_M,
            crs,
        )
        start, stop = (1, 19, 29)[index], (17, 27, 36)[index]
        report(start, "出口分析 DEM")
        dem = read_dem(analysis_profile, dem_source, lambda f: report(start + f*(stop-start), "出口分析 DEM"))
        report(stop + 1, "划分流域")
        result = _delineate_watershed_for_profile(gs, analysis_profile, dem, outlet_x, outlet_y)
        last_result = result
        if not result["touches_edge"]:
            break
    if last_result is None:
        raise RuntimeError("未能完成出口模式的流域范围提取。")

    center_x, center_y = _choose_aligned_window_center(last_result, alignment, outlet_x, outlet_y)
    target_profile = _build_target_profile_from_projected(
        center_x,
        center_y,
        DEFAULT_WIDTH,
        DEFAULT_HEIGHT,
        GRID_CELL_SIZE_M,
        crs,
    )

    final_mask = _reproject_basin_mask_to_profile(last_result["mask"], last_result["profile"], target_profile)
    outlet_col, outlet_row = _pixel_from_projected(target_profile, outlet_x, outlet_y, clamp=False)
    snapped_col, snapped_row = _pixel_from_projected(
        target_profile,
        float(last_result["snap_x"]),
        float(last_result["snap_y"]),
        clamp=True,
    )
    snap_lon, snap_lat = _unproject_xy(float(last_result["snap_x"]), float(last_result["snap_y"]), crs)
    overlay = {
        "coordinate_mode": COORDINATE_MODE_OUTLET,
        "outlet": {
            "lon": float(lon),
            "lat": float(lat),
            "x": float(outlet_x),
            "y": float(outlet_y),
            "pixel": {"x": int(outlet_col), "y": int(outlet_row)},
        },
        "snapped_outlet": {
            "lon": float(snap_lon),
            "lat": float(snap_lat),
            "x": float(last_result["snap_x"]),
            "y": float(last_result["snap_y"]),
            "pixel": {"x": int(snapped_col), "y": int(snapped_row)},
        },
        "basin": {
            "window_alignment": alignment,
            "analysis_pixel_size_m": float(OUTLET_ANALYSIS_PIXEL_SIZE_M),
            "analysis_width": int(last_result["profile"]["width"]),
            "analysis_height": int(last_result["profile"]["height"]),
            "cell_count": int(last_result["cell_count"]),
            "touches_analysis_edge": bool(last_result["touches_edge"]),
            "final_visible_cell_count": int(final_mask.sum()),
            "boundary_segments": _boundary_segments_from_mask(final_mask),
        },
    }
    return target_profile, overlay


def build_centered_profile(lon, lat):
    from services.pine_online import local_crs

    crs = local_crs(lon, lat)
    x, y = _project_lonlat(lon, lat, crs)
    return _build_target_profile_from_projected(x, y, DEFAULT_WIDTH, DEFAULT_HEIGHT, GRID_CELL_SIZE_M, crs)


def _build_target_profile_for_mode(gs, lon, lat, coordinate_mode, window_alignment, dem_source, report):
    from services.pine_online import local_crs

    if coordinate_mode == COORDINATE_MODE_CENTER:
        profile = build_centered_profile(lon, lat)
        return profile, {
            "coordinate_mode": COORDINATE_MODE_CENTER,
            "input_point": {
                "role": "center",
                "lon": float(lon),
                "lat": float(lat),
                "x": float(profile["_center_x"]),
                "y": float(profile["_center_y"]),
            },
        }
    return _build_outlet_target_profile_and_overlay(gs, lon, lat, window_alignment, local_crs(lon, lat), dem_source, report)


def build_static_dataset_for_lonlat(
    basin_name: str,
    lon: float,
    lat: float,
    precision: str = "fp32",
    coordinate_mode: str = COORDINATE_MODE_CENTER,
    window_alignment: str = WINDOW_ALIGNMENT_CENTER,
    *,
    output_root: Path | None = None,
    dem_source: str = "cop30",
    progress=None,
    use_custom_fill: bool = True,
    use_whitebox_fill: bool = True,
) -> Dict[str, Any]:
    """
    Generate static_data.npy and grid_meta.json using the same processing chain
    as services/static_generation.py.
    """
    from services import static_generation as gs

    if not (use_custom_fill and use_whitebox_fill):
        raise ValueError("PINE requires both depression-filling steps.")

    mode = normalize_coordinate_mode(coordinate_mode)
    alignment = normalize_window_alignment(window_alignment)
    destination_root = EXAMPLES_DIR if output_root is None else Path(output_root)
    output_dir = destination_root / sanitize_basin_name(basin_name)
    from app_runtime.logging import get_app_logger
    from threading import Lock
    lock, logger = Lock(), get_app_logger()
    last = (-1, "")
    def report(value, stage):
        nonlocal last
        with lock:
            pct = max(last[0], min(100, int(value)))
            if (pct, stage) != last:
                logger.info("%s | %d%% | %s", basin_name, pct, stage)
                if progress:
                    progress(pct, stage)
                last = (pct, stage)
    report(0, "准备流域")

    from services.pine_online import read_dem, land_layers
    from services.dem_sources import SOURCES
    if dem_source not in SOURCES:
        raise ValueError("Unsupported 30 m DEM source")
    target_profile, mode_metadata = _build_target_profile_for_mode(gs, float(lon), float(lat), mode, alignment, dem_source, report)
    start = 38 if mode != COORDINATE_MODE_CENTER else 1
    report(start, "模型窗口 DEM")
    dem = read_dem(target_profile, dem_source, lambda f: report(start+(53-start)*f, "模型窗口 DEM"))
    report(53, "植被与土壤")
    lai, sand, clay, som = land_layers(target_profile, lambda f: report(53+f*30, "植被与土壤"))
    report(83, "计算地形")
    terrain = gs.compute_terrain_features(
        dem,
        target_profile,
        use_custom_fill=bool(use_custom_fill),
        use_whitebox_fill=bool(use_whitebox_fill),
        on_fraction=lambda f: report(83+13*f, "计算地形"),
    )

    report(97, "写入静态数据")
    output_dir.mkdir(parents=True, exist_ok=True)
    static_data_raw = np.stack(
        [
            terrain["model_dem_m"],
            lai,
            sand,
            clay,
            som,
            terrain["slope_rad_norm"],
            terrain["flow_acc_log_norm"],
            terrain["sin_aspect_norm"],
            terrain["cos_aspect_norm"],
            terrain["streams_mask"],
            terrain["hand_norm"],
            terrain["dist_to_stream_norm"],
            terrain["twi_norm"],
        ],
        axis=0,
    ).astype(np.float32)
    output_dtype = resolve_output_dtype(precision)
    static_data = gs.normalize_static_data(gs.clean_array(static_data_raw)).astype(output_dtype, copy=False)

    static_path = output_dir / STATIC_DATA_FILENAME
    np.save(static_path, static_data)

    grid_meta = gs.build_grid_meta_from_profile(target_profile)
    from core.dem_contract import dem_metadata
    grid_meta["model_dem"] = dem_metadata(static_data)
    grid_meta.update(
        {
            "source": f"{SOURCES[dem_source]}; MOD15A2H 2022 northern July/southern January; OpenLandMap surface v0.2",
            "dem_source": dem_source,
            "central_meridian": -45.0 if lat >= 84 else 0.0 if lat < -80 else (int(target_profile["crs"].split(":")[1]) % 100)*6-183,
            "basin_name": output_dir.name,
            "static_data_npy": STATIC_DATA_FILENAME,
            "static_data_dtype": str(static_data.dtype),
            "static_channel_names": STATIC_CHANNEL_NAMES,
            "flow_threshold_cells": int(terrain["flow_threshold_cells"]),
            "dem_depression_filling": terrain["depression_filling"],
            "lai_processing": target_profile.get("_lai_policy", {}),
            "soil_processing": target_profile.get("_soil_policy", {}),
            "coordinate_mode": mode,
            "window_alignment": alignment,
            "input_lon": float(lon),
            "input_lat": float(lat),
        }
    )
    grid_meta.update(mode_metadata)
    grid_meta_path = output_dir / GRID_METADATA_FILENAME
    grid_meta_path.write_text(json.dumps(grid_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    report(100, "下垫面已完成")

    return {
        "basin_name": output_dir.name,
        "output_dir": str(output_dir),
        "static_path": str(static_path),
        "grid_meta_path": str(grid_meta_path),
        "shape": list(static_data.shape),
        "dtype": str(static_data.dtype),
        "coordinate_mode": mode,
        "center_lon": float(target_profile["_center_lon"]),
        "center_lat": float(target_profile["_center_lat"]),
        "input_lon": float(lon),
        "input_lat": float(lat),
        "dem_depression_filling": terrain["depression_filling"],
    }
