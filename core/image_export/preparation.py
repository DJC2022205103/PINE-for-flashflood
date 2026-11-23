"""Prepare all arrays needed by the six-panel comparison renderer."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np

from settings import STATIC_DENORM_FACTORS
from core.geospatial import NO_GRID, has_spatial_grid, coordinate_vectors, lonlat_to_pixel, pixel_to_projected
from core.hydrology import denormalize_rainfall
from core.image_export.options import PlotOptions
from core.result_repository import NO_RAIN, ForecastResultRepository


ResultLoader = Callable[[Path], Mapping[str, Any]]


def _validate_matching_grids(
    physical_meta: Mapping[str, Any],
    model_meta: Mapping[str, Any],
) -> None:
    physical_crs = str(physical_meta.get("projected_crs", physical_meta.get("crs", "")))
    model_crs = str(model_meta.get("projected_crs", model_meta.get("crs", "")))
    if physical_crs != model_crs:
        raise ValueError(
            f"Comparison result CRS values differ: {physical_crs!r} vs {model_crs!r}"
        )
    try:
        physical_transform = np.asarray(physical_meta["transform"], dtype=np.float64)
        model_transform = np.asarray(model_meta["transform"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Both comparison results must contain valid grid transforms") from exc
    if (
        physical_transform.shape != (6,)
        or model_transform.shape != (6,)
        or not np.allclose(physical_transform, model_transform, rtol=0.0, atol=1e-7)
    ):
        raise ValueError("Comparison result grid transforms differ")


def prepare_comparison_plot_data(
    physical_result: Path | str,
    model_result: Path | str,
    section_path: Path | str,
    start_time: Optional[datetime] = None,
    *,
    strict_inputs: bool = False,
    result_loader: Optional[ResultLoader] = None,
) -> dict[str, Any]:
    """Load two result datasets and prepare every renderer input.

    ``result_loader`` is an injection seam for alternate repositories and
    tests. It must return the same mapping as
    :meth:`core.controller.AppController.load_result_dataset`.

    A shared rain panel requires matching hourly inputs from both runs.
    The strict_inputs keyword is retained for existing callers.
    """

    if result_loader is None:
        repository = ForecastResultRepository()
        result_loader = lambda path: repository.load(path).as_dict()
    physical = result_loader(Path(physical_result))
    model = result_loader(Path(model_result))
    physical_forecast = np.asarray(physical["forecast"], dtype=np.float32)
    model_forecast = np.asarray(model["forecast"], dtype=np.float32)
    if physical_forecast.shape[2:] != model_forecast.shape[2:]:
        raise ValueError(
            f"结果尺寸不一致：{physical_forecast.shape[2:]} vs {model_forecast.shape[2:]}"
        )
    if not all(has_spatial_grid(item["grid_meta"], physical_forecast.shape[2:]) for item in (model, physical)):
        raise ValueError(NO_GRID)
    _validate_matching_grids(physical["grid_meta"], model["grid_meta"])
    steps = min(int(physical_forecast.shape[0]), int(model_forecast.shape[0]))
    if steps < 1:
        raise ValueError("结果没有有效时段")

    shape_hw = tuple(int(value) for value in physical_forecast.shape[2:])
    physical_forecast = physical_forecast[:steps]
    model_forecast = model_forecast[:steps]
    physical_static = physical.get("static")
    model_static = model.get("static")
    physical_rainfall = physical.get("rainfall")
    model_rainfall = model.get("rainfall")
    if model_static is None:
        from core.dem_contract import REBUILD
        raise ValueError(REBUILD)
    static = model_static
    for rain_input in (physical_rainfall, model_rainfall):
        if rain_input is None or rain_input.ndim != 3 or rain_input.shape[1:] != shape_hw or len(rain_input) < steps:
            raise ValueError(NO_RAIN)
    if any(not np.array_equal(a, b) for a, b in zip(physical_rainfall[:steps], model_rainfall[:steps])):
        raise ValueError("两份结果的降雨输入不同，不能绘制共用雨量的对比图。")
    input_availability = {
        "static": static is not None,
        "rainfall": True,
        "static_source": "model",
        "rainfall_source": "both",
        "physical": {
            "static": physical_static is not None,
            "rainfall": physical_rainfall is not None,
        },
        "model": {
            "static": model_static is not None,
            "rainfall": model_rainfall is not None,
        },
    }
    rain = denormalize_rainfall(model_rainfall[:steps])
    cumulative_rain = np.cumsum(rain, axis=0, dtype=np.float32)

    dem = np.asarray(static[0], dtype=np.float32) * np.float32(STATIC_DENORM_FACTORS["dem"])

    meta = dict(physical["grid_meta"])
    x_coords, y_coords = coordinate_vectors(meta)
    section = _build_section(Path(section_path), meta, x_coords, y_coords, shape_hw)
    physical_h = np.maximum(physical_forecast[:, 0], 0.0)
    model_h = np.maximum(model_forecast[:, 0], 0.0)
    physical_flow = _compute_section_flow(
        physical_h,
        physical_forecast[:, 1],
        physical_forecast[:, 2],
        section,
        x_coords,
        y_coords,
    )
    model_flow = _compute_section_flow(
        model_h,
        model_forecast[:, 1],
        model_forecast[:, 2],
        section,
        x_coords,
        y_coords,
    )
    origin = start_time or datetime(1970, 1, 1)
    time_axis = [origin + timedelta(hours=index) for index in range(steps)]
    return {
        "steps": steps,
        "physical_h": physical_h,
        "model_h": model_h,
        "rain": rain,
        "cumulative_rain": cumulative_rain,
        "dem": dem,
        "section": section,
        "physical_flow": physical_flow,
        "model_flow": model_flow,
        "physical_section_max": np.nanmax(
            physical_h[:, section["ys"], section["xs"]], axis=1
        ).astype(np.float32),
        "model_section_max": np.nanmax(
            model_h[:, section["ys"], section["xs"]], axis=1
        ).astype(np.float32),
        "rain_mean": np.nanmean(rain, axis=(1, 2)),
        "time_axis": time_axis,
        "x_coords": x_coords,
        "y_coords": y_coords,
        "crs": str(meta["projected_crs"]),
        "input_availability": input_availability,
        "warnings": [],
    }


def resolve_single_frame_index(data: Mapping[str, Any], options: PlotOptions) -> int:
    mode = options.single_frame_mode
    if mode == "max_rain":
        series = np.asarray(data.get("rain_mean"), dtype=np.float32)
    elif mode == "max_depth":
        series = np.asarray(data.get("physical_section_max"), dtype=np.float32)
    elif mode == "manual":
        series = None
    else:
        raise ValueError(f"Unsupported single-frame mode: {mode!r}")
    if series is not None and np.isfinite(series).any():
        return int(np.nanargmax(series))
    target = options.single_frame_time
    if target is None:
        return 0
    time_axis = list(data.get("time_axis", []))
    if not time_axis:
        return 0
    return int(np.argmin([abs((timestamp - target).total_seconds()) for timestamp in time_axis]))


def resolve_preview_frame_index(data: Mapping[str, Any]) -> int:
    physical_h = np.asarray(data["physical_h"], dtype=np.float32)
    if physical_h.ndim != 3 or physical_h.shape[0] < 1:
        raise ValueError("physical_h must have shape (T, H, W) with at least one frame")
    per_frame_max = np.nanmax(physical_h, axis=(1, 2))
    if not np.isfinite(per_frame_max).any():
        return 0
    return int(np.nanargmax(per_frame_max))


def _build_section(
    section_path: Path,
    meta: dict[str, Any],
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    shape_hw: tuple[int, int],
) -> dict[str, Any]:
    payload = json.loads(Path(section_path).read_text(encoding="utf-8"))
    p1_raw, p2_raw = _section_points_from_payload(payload)
    p1 = _resolve_point_to_pixel(p1_raw, meta, x_coords, y_coords, shape_hw)
    p2 = _resolve_point_to_pixel(p2_raw, meta, x_coords, y_coords, shape_hw)
    xs, ys = _build_line_pixels(p1[0], p1[1], p2[0], p2[1], shape_hw[1], shape_hw[0])
    xp, yp = pixel_to_projected(meta, xs, ys)
    dist = np.zeros(xs.size, dtype=np.float64)
    if xs.size > 1:
        dist[1:] = np.cumsum(
            np.hypot(
                np.diff(np.asarray(xp, dtype=float)),
                np.diff(np.asarray(yp, dtype=float)),
            )
        )
    return {"xs": xs, "ys": ys, "dist": dist, "p1": p1, "p2": p2}


def _section_points_from_payload(
    payload: dict[str, Any],
) -> tuple[tuple[float, float], tuple[float, float]]:
    if "start" in payload and "end" in payload:
        return _payload_point(payload["start"]), _payload_point(payload["end"])
    points = payload.get("points")
    if isinstance(points, list) and len(points) >= 2:
        return _payload_point(points[0]), _payload_point(points[1])
    raise ValueError("截面文件格式错误，请提供 start/end 或 points[0:2]")


def _payload_point(value: Any) -> tuple[float, float]:
    if isinstance(value, dict):
        if "lon" in value and "lat" in value:
            return float(value["lon"]), float(value["lat"])
        if "x" in value and "y" in value:
            return float(value["x"]), float(value["y"])
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return float(value[0]), float(value[1])
    raise ValueError("截面坐标格式无效")


def _resolve_point_to_pixel(
    point: tuple[float, float],
    meta: dict[str, Any],
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    shape_hw: tuple[int, int],
) -> tuple[int, int]:
    a, b = float(point[0]), float(point[1])
    height, width = shape_hw
    if 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0:
        return int(round(a * (width - 1))), int(round(b * (height - 1)))
    if a.is_integer() and b.is_integer() and 0 <= int(a) < width and 0 <= int(b) < height:
        return int(a), int(b)
    if -180.0 <= a <= 180.0 and -90.0 <= b <= 90.0:
        return lonlat_to_pixel(meta, a, b)
    return int(np.argmin(np.abs(x_coords - a))), int(np.argmin(np.abs(y_coords - b)))


def _build_line_pixels(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    count = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.rint(np.linspace(x0, x1, count)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, count)).astype(np.int32)
    coords = np.stack(
        [np.clip(xs, 0, width - 1), np.clip(ys, 0, height - 1)], axis=1
    )
    keep = [coords[0]]
    for item in coords[1:]:
        if not np.array_equal(item, keep[-1]):
            keep.append(item)
    arr = np.asarray(keep, dtype=np.int32)
    return arr[:, 0], arr[:, 1]


def _compute_section_flow(
    depth: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    section: dict[str, Any],
    x_coords: np.ndarray,
    y_coords: np.ndarray,
) -> np.ndarray:
    xs = section["xs"]
    ys = section["ys"]
    dist = np.asarray(section["dist"], dtype=float)
    widths = np.empty(xs.size, dtype=float)
    if xs.size <= 1:
        widths.fill(30.0)
    else:
        seg = np.diff(dist)
        widths[0] = seg[0] * 0.5
        widths[-1] = seg[-1] * 0.5
        if xs.size > 2:
            widths[1:-1] = (seg[:-1] + seg[1:]) * 0.5
    dx = float(x_coords[int(xs[-1])] - x_coords[int(xs[0])])
    dy = float(y_coords[int(ys[-1])] - y_coords[int(ys[0])])
    length = max(math.hypot(dx, dy), 1e-6)
    normal_x = -dy / length
    normal_y = dx / length
    h_line = np.maximum(depth[:, ys, xs].astype(float), 0.0)
    u_line = u[:, ys, xs].astype(float)
    v_line = v[:, ys, xs].astype(float)
    normal_velocity = np.abs(u_line * normal_x + v_line * normal_y)
    return np.asarray(
        np.nansum(h_line * normal_velocity * widths[None, :], axis=1),
        dtype=np.float32,
    )


__all__ = [
    "prepare_comparison_plot_data",
    "resolve_preview_frame_index",
    "resolve_single_frame_index",
]
