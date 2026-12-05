import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional

import numpy as np

from app_runtime.paths import EXAMPLES_DIR
from core.artifacts import publish as _publish
from settings import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    RAINFALL_FILENAME,
    RAINFALL_LOG1P_MAX_MM,
)
from core.static_prepare import resolve_output_dtype, sanitize_basin_name


RAINFALL_MM_FILENAME = "rainfall_mm.npy"


def normalize_rainfall(rainfall_mm: np.ndarray) -> np.ndarray:
    arr = np.asarray(rainfall_mm, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)
    arr = np.log1p(arr) / np.log1p(np.float32(RAINFALL_LOG1P_MAX_MM))
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def parse_rainfall_values(text: str) -> np.ndarray:
    values = [v for v in re.split(r"[\s,;，；]+", text.strip()) if v]
    rainfall = np.asarray([float(v) for v in values], dtype=np.float32)
    if rainfall.size < 1:
        raise ValueError("时段降雨量至少需要 1 个数。")
    if not np.all(np.isfinite(rainfall)):
        raise ValueError("时段降雨量不能包含 NaN 或无穷值。")
    if np.any(rainfall < 0.0):
        raise ValueError("时段降雨量不能为负数。")
    return rainfall


def _output_dir(basin_name: str, output_root: Optional[Path] = None) -> Path:
    root = EXAMPLES_DIR if output_root is None else Path(output_root)
    path = root / sanitize_basin_name(basin_name)
    path.mkdir(parents=True, exist_ok=True)
    return path


class _RainProgress:
    def __init__(self, hours, online, callback):
        self.hours = hours
        self.steps = hours * (2 if online else 1) + 1
        self.received = 0
        self.written = 0
        self.callback = callback
        self._update("已获取小时" if online else "已写入小时", 0)

    def _update(self, label, count):
        if self.callback:
            self.callback((self.received+self.written)*100//self.steps, f"{label} {count}/{self.hours}")

    def download(self, count):
        self.received = count
        self._update("已获取小时", count)

    def write(self, count):
        self.written = count
        self._update("已写入小时", count)

    def finish(self):
        if self.callback:
            self.callback(100, "降雨已保存")


def _write_rainfall_outputs(
    output_dir: Path,
    hourly_mm: np.ndarray,
    report_name: str,
    report: Dict[str, Any],
    precision: str,
    progress: _RainProgress,
) -> Dict[str, Any]:
    output_dtype = resolve_output_dtype(precision)
    series = normalize_rainfall(hourly_mm).astype(output_dtype, copy=False)
    shape = (len(series), DEFAULT_HEIGHT, DEFAULT_WIDTH)
    rain_path = output_dir / RAINFALL_FILENAME
    rain_mm_path = output_dir / RAINFALL_MM_FILENAME
    report_path = output_dir / report_name
    report.update(
        {
            "output_rainfall_norm": str(rain_path),
            "output_rainfall_mm": str(rain_mm_path),
            "shape": list(shape),
            "dtype": str(series.dtype),
            "data_precision": str(precision).strip().lower(),
            "normalization": f"log1p(rainfall_mm) / log1p({RAINFALL_LOG1P_MAX_MM})",
            "rainfall_mm_min": float(hourly_mm.min()),
            "rainfall_mm_max": float(hourly_mm.max()),
            "rainfall_mm_mean": float(hourly_mm.mean(dtype=np.float64)),
            "rainfall_norm_min": float(series.min()),
            "rainfall_norm_max": float(series.max()),
            "rainfall_norm_mean": float(series.mean(dtype=np.float64)),
        }
    )
    with TemporaryDirectory(prefix=".rain-",dir=output_dir) as tmp:
        stage = Path(tmp)
        mm = np.lib.format.open_memmap(stage/rain_mm_path.name, mode="w+", dtype="float32", shape=shape)
        try:
            norm = np.lib.format.open_memmap(stage/rain_path.name, mode="w+", dtype=output_dtype, shape=shape)
            try:
                for i in range(len(series)):
                    mm[i].fill(hourly_mm[i])
                    norm[i].fill(series[i])
                    progress.write(i+1)
            finally:
                del norm
        finally:
            del mm
        (stage/report_name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        _publish(stage, output_dir, (rain_mm_path.name,rain_path.name,report_name))
    progress.finish()
    return {
        "output_dir": str(output_dir),
        "rainfall_path": str(rain_path),
        "rainfall_mm_path": str(rain_mm_path),
        "report_path": str(report_path),
        "shape": list(shape),
    }


def prepare_rainfall_from_list(
    basin_name: str,
    rainfall_text: str,
    precision: str = "fp32",
    output_root: Optional[Path] = None,
    progress=None,
) -> Dict[str, Any]:
    output_dir = _output_dir(basin_name, output_root)
    rain_values_mm = parse_rainfall_values(rainfall_text)
    return _write_rainfall_outputs(
        output_dir,
        rain_values_mm,
        "rainfall_list_report.json",
        {
            "source": "manual hourly rainfall list",
            "rainfall_values_mm": rain_values_mm.astype(float).tolist(),
            "frames": int(rain_values_mm.size),
            "spatial_fill": "uniform full-grid fill for each frame",
        },
        precision=precision,
        progress=_RainProgress(len(rain_values_mm), False, progress),
    )


def _online_rain_grid(dest, lon, lat, coordinate_mode):
    from affine import Affine
    from core.geospatial import has_spatial_grid, read_grid_metadata
    from core.static_prepare import build_centered_profile
    from settings import STATIC_DATA_FILENAME

    meta, path, exists = read_grid_metadata(dest)
    if not exists:
        if coordinate_mode != "center" or (dest / STATIC_DATA_FILENAME).exists():
            raise ValueError("请先生成该流域的静态数据，以确定格点降雨的网格范围。")
        return build_centered_profile(lon, lat), "centered_window"

    if not isinstance(meta, dict):
        raise ValueError(f"无效的流域网格：{path}")
    shape = (meta.get("height"), meta.get("width"))
    if not all(type(v) is int and v > 0 for v in shape) or not has_spatial_grid(meta, shape):
        raise ValueError(f"无效的流域网格：{path}")
    static = dest / STATIC_DATA_FILENAME
    if static.is_file() and np.load(static, mmap_mode="r").shape[-2:] != shape:
        raise ValueError("静态数组尺寸与流域网格不一致。")
    if "input_lon" in meta and "input_lat" in meta and not np.allclose(
        [lon, lat], [meta["input_lon"], meta["input_lat"]], rtol=0, atol=1e-5
    ):
        raise ValueError("经纬度与已有流域不符。要使用已有网格，请仅填写流域名称。")
    return dict(height=shape[0], width=shape[1], crs=meta["projected_crs"],
                transform=Affine(*meta["transform"])), "saved_grid"


def online_rainfall(basin_name, lon, lat, start, end, precision, output_root=None, progress=None,
                    *, coordinate_mode="center"):
    from services.pine_weather import HOUR, _utc_hour, FIRST_HOUR
    from services.gridded_rain import hourly_fields

    start, end = _utc_hour(start), _utc_hour(end)
    count = (end - start) // HOUR
    if start < FIRST_HOUR or not 1 <= count <= 500:
        raise ValueError("请选择自 1940 年起、长度为 1 至 500 小时的时段。")
    dest = _output_dir(basin_name, output_root)
    profile, grid_source = _online_rain_grid(dest, lon, lat, coordinate_mode)
    height, width = profile["height"], profile["width"]
    shape = (count, height, width)
    dtype = np.dtype(resolve_output_dtype(precision))
    tracker = _RainProgress(count, True, progress)
    frames, report = hourly_fields(profile, start, end, received=tracker.download)
    names = [RAINFALL_MM_FILENAME, RAINFALL_FILENAME, "rainfall_online_report.json"]
    report.update(
        position=[float(lon), float(lat)], shape=list(shape), frames=count,
        data_precision=precision, dtype=dtype.name, start_utc=start.isoformat(),
        end_exclusive_utc=end.isoformat(), hour_start_utc=[(start + i * HOUR).isoformat() for i in range(count)],
        target_grid=dict(source=grid_source, projected_crs=str(profile["crs"]), height=height, width=width,
                         transform=list(profile["transform"])[:6]),
        output_rainfall_mm=str(dest / names[0]), output_rainfall_norm=str(dest / names[1]),
        normalization=f"log1p(rainfall_mm) / log1p({RAINFALL_LOG1P_MAX_MM})",
        hourly_window_min_mm=[], hourly_window_mean_mm=[], hourly_window_max_mm=[],
    )
    with TemporaryDirectory(prefix=".rain-", dir=dest) as tmp:
        stage = Path(tmp)
        mm = np.lib.format.open_memmap(stage / names[0], mode="w+", dtype="float32", shape=shape)
        try:
            norm = np.lib.format.open_memmap(stage / names[1], mode="w+", dtype=dtype, shape=shape)
            try:
                for i, field in enumerate(frames):
                    field = np.asarray(field, dtype=np.float32)
                    if (i >= count or field.shape != (height, width) or not np.isfinite(field).all()
                            or field.min() < 0):
                        raise ValueError("在线降雨数据的帧数、空间覆盖或数值不完整。")
                    mm[i] = field
                    norm[i] = normalize_rainfall(field)
                    report["hourly_window_min_mm"].append(float(field.min()))
                    report["hourly_window_mean_mm"].append(float(field.mean(dtype=np.float64)))
                    report["hourly_window_max_mm"].append(float(field.max()))
                    tracker.write(i + 1)
            finally:
                del norm
        finally:
            del mm
        if len(report["hourly_window_mean_mm"]) != count:
            raise ValueError("缺少逐小时格点降雨，原数据已保留。")
        report["rainfall_mm_min"] = min(report["hourly_window_min_mm"])
        report["rainfall_mm_mean"] = float(np.mean(report["hourly_window_mean_mm"]))
        report["rainfall_mm_max"] = max(report["hourly_window_max_mm"])
        (stage / names[2]).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
        _publish(stage, dest, names)
    tracker.finish()
    return dict(output_dir=str(dest), rainfall_path=str(dest / names[1]),
                rainfall_mm_path=str(dest / names[0]), report_path=str(dest / names[2]), shape=list(shape))


def stage4_rainfall(basin_name, lon, lat, start, end, precision, output_root=None, progress=None):
    from affine import Affine
    from services.stage4 import frames, interval, HOUR
    hours = interval(start, end)
    tracker = _RainProgress(len(hours), True, progress)
    root = EXAMPLES_DIR if output_root is None else Path(output_root)
    dest = root / sanitize_basin_name(basin_name)
    grid = dest / "grid_meta.json"
    if not grid.is_file():
        raise ValueError("NOAA Stage IV: generate static data for this basin first.")
    meta = json.loads(grid.read_text(encoding="utf8"))
    if ("input_lon" in meta and "input_lat" in meta
            and not np.allclose([lon, lat], [meta["input_lon"], meta["input_lat"]], rtol=0, atol=1e-5)):
        raise ValueError("NOAA Stage IV: coordinates differ from the saved basin. Use its name without coordinates.")
    profile = dict(crs=meta["projected_crs"], transform=Affine(*meta["transform"]),
                   height=meta["height"], width=meta["width"])
    shape = (len(hours), profile["height"], profile["width"])
    dtype = resolve_output_dtype(precision)
    names = [RAINFALL_MM_FILENAME, RAINFALL_FILENAME, "rainfall_online_report.json"]
    report = dict(source="NOAA/NCEP Stage IV via Iowa Environmental Mesonet",
                  variable="hourly precipitation (mm)", native_resolution="approx. 4 km",
                  spatial_fill="gridded nearest-neighbour on saved static grid",
                  shape=shape, dtype=str(np.dtype(dtype)), data_precision=precision,
                  start_utc=start.isoformat(), end_exclusive_utc=end.isoformat(),
                  hour_start_utc=[], hourly_window_mean_mm=[], hourly_window_max_mm=[], files=[])
    with TemporaryDirectory(prefix=".stage4-", dir=dest) as tmp:
        stage = Path(tmp)
        mm = np.lib.format.open_memmap(stage/names[0], mode="w+", dtype="float32", shape=shape)
        try:
            norm = np.lib.format.open_memmap(stage/names[1], mode="w+", dtype=dtype, shape=shape)
            try:
                for i, (stamp, frame, url) in enumerate(frames(hours, profile, received=tracker.download)):
                    mm[i], norm[i] = frame, normalize_rainfall(frame)
                    report["hour_start_utc"].append((stamp-HOUR).isoformat())
                    report["hourly_window_mean_mm"].append(float(frame.mean(dtype="float64")))
                    report["hourly_window_max_mm"].append(float(frame.max()))
                    report["files"].append(url)
                    tracker.write(i+1)
            finally:
                del norm
        finally:
            del mm
        if len(report["files"]) != len(hours):
            raise ValueError("Incomplete Stage IV time series")
        (stage/names[2]).write_text(json.dumps(report, indent=2), encoding="utf8")
        _publish(stage, dest, names)
    tracker.finish()
    return dict(output_dir=str(dest), rainfall_path=str(dest/names[1]), rainfall_mm_path=str(dest/names[0]),
                report_path=str(dest/names[2]), shape=list(shape))




