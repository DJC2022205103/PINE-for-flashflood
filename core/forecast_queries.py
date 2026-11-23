"""Read-only queries over the forecast currently held by a session."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from settings import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    GRID_CELL_SIZE_M,
    STATIC_DENORM_FACTORS,
)
from core.forecast_session import ForecastSession
from core.geospatial import NO_GRID, lonlat_to_pixel, pixel_to_lonlat, pixel_to_projected
from core.result_repository import NO_RAIN
from core.hydrology import denormalize_rainfall
from core.postprocess import summarize_forecast_step


class ForecastQueryMixin:
    """Expose the controller's historical result-query API over one session.

    The concrete controller only needs to provide ``session``. Keeping these
    methods on a mixin preserves every public ``AppController`` call site while
    separating read-only array/geospatial work from forecast orchestration.
    """

    session: ForecastSession

    def _require_forecast(self) -> np.ndarray:
        """Load the current forecast once through the session boundary."""

        try:
            return np.asarray(self.session.require_forecast())
        except RuntimeError as exc:
            raise RuntimeError("当前还没有预测结果，请先执行预测。") from exc

    def get_result_center_marker(self) -> Optional[Dict[str, Any]]:
        metadata = self.session.grid_meta or {}
        if not metadata:
            return None

        point_meta: Dict[str, Any]
        if metadata.get("coordinate_mode") == "outlet" and isinstance(
            metadata.get("outlet"), dict
        ):
            point_meta = metadata["outlet"]
        elif isinstance(metadata.get("center"), dict):
            point_meta = metadata["center"]
        else:
            point_meta = {}

        lon = point_meta.get("lon", metadata.get("center_lon"))
        lat = point_meta.get("lat", metadata.get("center_lat"))
        pixel = point_meta.get("pixel") if isinstance(point_meta.get("pixel"), dict) else {}
        if pixel:
            x = pixel.get("x")
            y = pixel.get("y")
        else:
            x = None
            y = None
        if x is None or y is None:
            if lon is None or lat is None:
                return None
            try:
                x, y = lonlat_to_pixel(metadata, float(lon), float(lat))
            except Exception:
                return None

        width = int(metadata.get("width", DEFAULT_WIDTH))
        height = int(metadata.get("height", DEFAULT_HEIGHT))
        if int(x) < 0 or int(x) >= width or int(y) < 0 or int(y) >= height:
            return None

        label = str(metadata.get("basin_name", "")).strip()
        if not label:
            input_path = str(metadata.get("input_path", "")).strip()
            if input_path:
                label = Path(input_path).name
        if not label and self.session.input_path is not None:
            label = self.session.input_path.name
        if not label and self.session.forecast_path is not None:
            label = self.session.forecast_path.parent.name
        if not label:
            label = "中心点"

        return {
            "point": (int(x), int(y)),
            "label": label,
            "lon": float(lon) if lon is not None else None,
            "lat": float(lat) if lat is not None else None,
        }

    def get_basin_boundary_segments(self) -> list:
        metadata = self.session.grid_meta or {}
        if metadata.get("coordinate_mode") != "outlet":
            return []
        basin = metadata.get("basin")
        if not isinstance(basin, dict):
            return []
        segments = basin.get("boundary_segments")
        if not isinstance(segments, list):
            return []
        return segments

    def get_forecast_frame(self, step_index: int) -> Dict[str, Any]:
        forecast = self._require_forecast()
        total_steps = int(forecast.shape[0])
        if step_index < 1 or step_index > total_steps:
            raise ValueError(f"时刻编号必须在 1 到 {total_steps} 之间。")
        frame = forecast[step_index - 1]
        stats = summarize_forecast_step(frame)
        stats["step_index"] = step_index
        stats["total_steps"] = total_steps
        stats["frame"] = frame
        return stats

    def get_forecast_global_ranges(self, coverage_percent: float = 96.0) -> Dict[str, float]:
        forecast = self._require_forecast()
        depth = forecast[:, 0]
        velocity = np.hypot(forecast[:, 1], forecast[:, 2])
        depth_render_min, depth_render_max = self._robust_range(depth, coverage_percent)
        velocity_render_min, velocity_render_max = self._robust_range(
            velocity, coverage_percent
        )
        return {
            "depth_min": float(depth.min()),
            "depth_max": float(depth.max()),
            "velocity_min": float(velocity.min()),
            "velocity_max": float(velocity.max()),
            "depth_render_min": depth_render_min,
            "depth_render_max": depth_render_max,
            "velocity_render_min": velocity_render_min,
            "velocity_render_max": velocity_render_max,
        }

    def get_point_values(self, step_index: int, x: int, y: int) -> Dict[str, Any]:
        frame = self.get_forecast_frame(step_index)["frame"]
        height, width = int(frame.shape[1]), int(frame.shape[2])
        if x < 0 or x >= width or y < 0 or y >= height:
            raise ValueError(
                f"点位像元超出范围：({x}, {y})；"
                f"有效范围为 x=0..{width - 1}, y=0..{height - 1}。"
            )
        depth = float(frame[0, y, x])
        u_val = float(frame[1, y, x])
        v_val = float(frame[2, y, x])
        velocity = float(np.hypot(u_val, v_val))
        values = {
            "x": x,
            "y": y,
            "depth": depth,
            "u": u_val,
            "v": v_val,
            "velocity": velocity,
            "dem": float(self._get_dem()[y, x]) if self.session.static is not None else None,
        }
        if self.session.grid_meta is not None:
            projected_x, projected_y = pixel_to_projected(self.session.grid_meta, x, y)
            lon, lat = pixel_to_lonlat(self.session.grid_meta, x, y)
            values.update(
                {
                    "projected_x": float(projected_x),
                    "projected_y": float(projected_y),
                    "lon": float(lon),
                    "lat": float(lat),
                    "projected_crs": str(self.session.grid_meta.get("projected_crs", "")),
                    "geographic_crs": str(self.session.grid_meta.get("geographic_crs", "")),
                }
            )
        return values

    def get_point_values_by_lonlat(
        self,
        step_index: int,
        lon: float,
        lat: float,
    ) -> Dict[str, Any]:
        if self.session.grid_meta is None:
            raise RuntimeError("当前没有网格坐标信息，请先执行一次预测。")
        x, y = lonlat_to_pixel(self.session.grid_meta, lon, lat)
        return self.get_point_values(step_index, x, y)

    def get_point_hydrograph(self, x: int, y: int) -> Dict[str, Any]:
        forecast = np.asarray(self._require_forecast(), dtype=np.float32)
        total_steps = int(forecast.shape[0])
        if x < 0 or x >= forecast.shape[3] or y < 0 or y >= forecast.shape[2]:
            raise ValueError(f"点位像元超出范围：({x}, {y})")

        depth = np.maximum(forecast[:, 0, y, x].astype(float), 0.0)
        water_level = depth.copy()
        dem_value = None
        if self.session.static is not None:
            dem_value = float(self._get_dem()[y, x])
            water_level = water_level + dem_value

        result = {
            "x": int(x),
            "y": int(y),
            "time_index": np.arange(1, total_steps + 1, dtype=int),
            "depth": depth,
            "water_level": water_level,
            "rain_mean": self._rain_mean_series(total_steps),
            "dem": dem_value,
        }
        if self.session.grid_meta is not None:
            lon, lat = pixel_to_lonlat(self.session.grid_meta, x, y)
            result["lon"] = float(lon)
            result["lat"] = float(lat)
        return result

    def get_section_flow_hydrograph(
        self,
        start_point: tuple[int, int],
        end_point: tuple[int, int],
    ) -> Dict[str, Any]:
        forecast = np.asarray(self._require_forecast(), dtype=np.float32)
        _, _, height, width = forecast.shape
        x0, y0 = start_point
        x1, y1 = end_point
        for label, x, y in (("起点", x0, y0), ("终点", x1, y1)):
            if x < 0 or x >= width or y < 0 or y >= height:
                raise ValueError(
                    f"断面{label}像元超出范围：({x}, {y})；"
                    f"有效范围为 x=0..{width - 1}, y=0..{height - 1}。"
                )
        count = max(abs(x1 - x0), abs(y1 - y0)) + 1
        if count < 2:
            raise ValueError("断面起点和终点不能相同。")

        xs = np.rint(np.linspace(x0, x1, count)).astype(np.int32)
        ys = np.rint(np.linspace(y0, y1, count)).astype(np.int32)
        xs = np.clip(xs, 0, width - 1)
        ys = np.clip(ys, 0, height - 1)

        if self.session.grid_meta is not None:
            projected_x, projected_y = pixel_to_projected(self.session.grid_meta, xs, ys)
            start_x, start_y = float(projected_x[0]), float(projected_y[0])
            end_x, end_y = float(projected_x[-1]), float(projected_y[-1])
        else:
            raise ValueError(NO_GRID)

        segment_distance = np.hypot(
            np.diff(np.asarray(projected_x, dtype=float)),
            np.diff(np.asarray(projected_y, dtype=float)),
        )
        if segment_distance.size == 0:
            widths = np.array([float(GRID_CELL_SIZE_M)], dtype=float)
        else:
            widths = np.empty(xs.size, dtype=float)
            widths[0] = segment_distance[0] * 0.5
            widths[-1] = segment_distance[-1] * 0.5
            if xs.size > 2:
                widths[1:-1] = (segment_distance[:-1] + segment_distance[1:]) * 0.5

        dx = end_x - start_x
        dy = end_y - start_y
        length = max(float(np.hypot(dx, dy)), 1e-6)
        normal_x = -dy / length
        normal_y = dx / length

        depth = np.maximum(forecast[:, 0, ys, xs].astype(float), 0.0)
        u_line = forecast[:, 1, ys, xs].astype(float)
        v_line = forecast[:, 2, ys, xs].astype(float)
        normal_velocity = np.abs(u_line * normal_x + v_line * normal_y)
        flow = np.sum(depth * normal_velocity * widths[None, :], axis=1)

        result = {
            "start": (int(xs[0]), int(ys[0])),
            "end": (int(xs[-1]), int(ys[-1])),
            "time_index": np.arange(1, int(forecast.shape[0]) + 1, dtype=int),
            "flow": flow,
            "rain_mean": self._rain_mean_series(int(forecast.shape[0])),
            "section_length": float(np.sum(segment_distance)) if segment_distance.size else 0.0,
            "cell_size_m": float(GRID_CELL_SIZE_M),
        }
        if self.session.grid_meta is not None:
            start_lon, start_lat = pixel_to_lonlat(
                self.session.grid_meta, int(xs[0]), int(ys[0])
            )
            end_lon, end_lat = pixel_to_lonlat(
                self.session.grid_meta, int(xs[-1]), int(ys[-1])
            )
            result["start_lonlat"] = (float(start_lon), float(start_lat))
            result["end_lonlat"] = (float(end_lon), float(end_lat))
        return result

    def _rain_mean_series(self, total_steps: int) -> np.ndarray:
        rainfall = self.session.rainfall
        if rainfall is None or len(rainfall) != total_steps:
            raise ValueError(NO_RAIN)
        return np.nanmean(denormalize_rainfall(rainfall), axis=(1, 2)).astype(float)

    def get_pixel_coordinates(self, x: int, y: int) -> Dict[str, Any]:
        if self.session.grid_meta is None:
            return {"x": int(x), "y": int(y)}
        projected_x, projected_y = pixel_to_projected(self.session.grid_meta, x, y)
        lon, lat = pixel_to_lonlat(self.session.grid_meta, x, y)
        return {
            "x": int(x),
            "y": int(y),
            "projected_x": float(projected_x),
            "projected_y": float(projected_y),
            "lon": float(lon),
            "lat": float(lat),
            "projected_crs": str(self.session.grid_meta.get("projected_crs", "")),
            "geographic_crs": str(self.session.grid_meta.get("geographic_crs", "")),
        }

    def build_section_profile(
        self,
        step_index: int,
        start_point: tuple[int, int],
        end_point: tuple[int, int],
    ) -> Dict[str, Any]:
        frame = self.get_forecast_frame(step_index)["frame"]
        dem = self._get_dem()
        x0, y0 = start_point
        x1, y1 = end_point
        height, width = int(dem.shape[0]), int(dem.shape[1])
        for label, x, y in (("起点", x0, y0), ("终点", x1, y1)):
            if x < 0 or x >= width or y < 0 or y >= height:
                raise ValueError(
                    f"断面{label}像元超出范围：({x}, {y})；"
                    f"有效范围为 x=0..{width - 1}, y=0..{height - 1}。"
                )
        count = max(abs(x1 - x0), abs(y1 - y0)) + 1
        xs = np.rint(np.linspace(x0, x1, count)).astype(np.int32)
        ys = np.rint(np.linspace(y0, y1, count)).astype(np.int32)
        xs = np.clip(xs, 0, dem.shape[1] - 1)
        ys = np.clip(ys, 0, dem.shape[0] - 1)

        dem_line = dem[ys, xs].astype(float)
        depth_line = frame[0, ys, xs].astype(float)
        u_line = frame[1, ys, xs].astype(float)
        v_line = frame[2, ys, xs].astype(float)
        velocity_line = np.hypot(u_line, v_line)
        water_surface = dem_line + np.maximum(depth_line, 0.0)

        distance = np.hypot(xs - xs[0], ys - ys[0]).astype(float)
        distance = distance * float(GRID_CELL_SIZE_M)
        profile = {
            "distance": distance,
            "dem": dem_line,
            "water_surface": water_surface,
            "velocity": velocity_line,
            "start": (int(xs[0]), int(ys[0])),
            "end": (int(xs[-1]), int(ys[-1])),
        }
        if self.session.grid_meta is not None:
            projected_x, projected_y = pixel_to_projected(self.session.grid_meta, xs, ys)
            lon, lat = pixel_to_lonlat(self.session.grid_meta, xs, ys)
            profile.update(
                {
                    "projected_x": projected_x,
                    "projected_y": projected_y,
                    "lon": lon,
                    "lat": lat,
                    "projected_crs": str(self.session.grid_meta.get("projected_crs", "")),
                    "geographic_crs": str(self.session.grid_meta.get("geographic_crs", "")),
                }
            )
        return profile

    def build_section_profile_by_lonlat(
        self,
        step_index: int,
        start_lon: float,
        start_lat: float,
        end_lon: float,
        end_lat: float,
    ) -> Dict[str, Any]:
        if self.session.grid_meta is None:
            raise RuntimeError("当前没有网格坐标信息，请先执行一次预测。")
        start_point = lonlat_to_pixel(self.session.grid_meta, start_lon, start_lat)
        end_point = lonlat_to_pixel(self.session.grid_meta, end_lon, end_lat)
        profile = self.build_section_profile(step_index, start_point, end_point)
        profile["start_lonlat"] = (float(start_lon), float(start_lat))
        profile["end_lonlat"] = (float(end_lon), float(end_lat))
        return profile

    def _get_dem(self) -> np.ndarray:
        if self.session.static is None:
            raise RuntimeError("此结果缺少匹配的双填洼地形。请重新生成静态数据并预测后查看断面。")
        return self.session.static[0] * np.float32(STATIC_DENORM_FACTORS["dem"])

    @staticmethod
    def _robust_range(
        array: np.ndarray,
        coverage_percent: float = 96.0,
    ) -> tuple[float, float]:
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
