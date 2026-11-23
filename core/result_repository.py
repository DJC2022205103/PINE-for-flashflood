"""Persistence boundary for loading forecast result datasets."""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional

import numpy as np
from core.dem_contract import matches_dem

from app_runtime.paths import EXAMPLES_DIR
from settings import (
    DEFAULT_FORECAST_FILENAME,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    STATIC_DATA_FILENAME,
)
from core.artifacts import publish
from core.geospatial import has_spatial_grid, forecast_metadata_path, write_grid_metadata
from core.postprocess import summarize_forecast_sequence


NO_RAIN = "缺少可验证的本次预测降雨快照，无法绘制雨量。"


def _digest(array):
    a = np.ascontiguousarray(array, dtype="<f4")
    h = hashlib.sha256(str(a.shape).encode("ascii"))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _rain_path(path):
    return path.with_name(path.stem + "_rainfall.npy")


def save_run(path, forecast, rainfall, metadata):
    """Freeze the normalized hourly inputs used by inference, including its dry tail."""
    steps = len(forecast)
    rain = np.asarray(rainfall[:steps], dtype="<f4")
    if len(rain) < steps:
        padded = np.zeros((steps, *rain.shape[1:]), dtype="<f4")
        padded[:len(rain)] = rain
        rain = padded
    meta = dict(metadata, run_inputs={"version": 1, "forecast_sha256": _digest(forecast),
                                      "rainfall_sha256": _digest(rain)})
    sidecar = forecast_metadata_path(path)
    rain_path = _rain_path(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp)
        np.save(stage / path.name, forecast, allow_pickle=False)
        np.save(stage / rain_path.name, rain, allow_pickle=False)
        write_grid_metadata(stage / sidecar.name, meta)
        # Replace the manifest first: an interrupted overwrite cannot pair new
        # predictions with a legacy manifest that lacks a forecast digest.
        publish(stage, path.parent, (sidecar.name, rain_path.name, path.name))
    return meta, rain


@dataclass(frozen=True)
class LoadedForecastDataset:
    forecast: np.ndarray
    grid_meta: Optional[Dict[str, Any]]
    static: Optional[np.ndarray]
    rainfall: Optional[np.ndarray]
    summary: Dict[str, Any]
    output_path: Path

    def as_dict(self) -> Dict[str, Any]:
        return {
            "forecast": self.forecast,
            "grid_meta": self.grid_meta,
            "static": self.static,
            "rainfall": self.rainfall,
            "summary": self.summary,
            "output_path": str(self.output_path),
            "output_dir": str(self.output_path.parent),
        }


class ForecastResultRepository:
    """Load a result and its optional grid/input sidecars from disk."""

    def __init__(self, examples_dir: Path = EXAMPLES_DIR) -> None:
        self.examples_dir = Path(examples_dir)

    def load(self, result_path: Path, *, strict_default_grid: bool = False) -> LoadedForecastDataset:
        output_path = self._resolve_output_path(result_path)
        forecast = np.load(output_path).astype(np.float32, copy=False)
        self._validate_forecast(forecast, output_path, strict_default_grid)
        forecast = np.ascontiguousarray(forecast[:, :3])

        metadata_path = forecast_metadata_path(output_path)
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        record = meta.get("run_inputs")
        rainfall = None
        if "run_inputs" in meta:
            if not isinstance(record, dict) or record.get("version") != 1 or record.get("forecast_sha256") != _digest(forecast):
                meta = {}
            else:
                rainfall = self._read_rain_snapshot(output_path, record, (len(forecast), *forecast.shape[2:]))
        grid_meta = dict(meta, output_path=str(output_path)) if has_spatial_grid(meta, forecast.shape[2:]) else None
        static = (self._load_matching_static(grid_meta, (13, *forecast.shape[2:]))
                  if grid_meta is not None else None)
        summary = self._build_summary(forecast, grid_meta or {}, output_path, metadata_path)
        summary.update(has_spatial_grid=grid_meta is not None, has_verified_rainfall=rainfall is not None)
        return LoadedForecastDataset(
            forecast=forecast,
            grid_meta=grid_meta,
            static=static,
            rainfall=rainfall,
            summary=summary,
            output_path=output_path,
        )

    @staticmethod
    def _read_rain_snapshot(output_path, record, shape):
        try:
            rain = np.load(_rain_path(output_path), allow_pickle=False)
            if (isinstance(rain, np.ndarray) and rain.shape == shape and rain.dtype == np.dtype("<f4")
                    and _digest(rain) == record.get("rainfall_sha256")):
                return rain
        except (OSError, ValueError, EOFError):
            pass
        return None

    @staticmethod
    def _resolve_output_path(result_path: Path) -> Path:
        path = Path(result_path)
        output_path = path / DEFAULT_FORECAST_FILENAME if path.is_dir() else path
        if not output_path.exists():
            raise FileNotFoundError(f"Forecast result file was not found: {output_path}")
        return output_path

    @staticmethod
    def _validate_forecast(forecast: np.ndarray, output_path: Path, strict_default_grid: bool) -> None:
        if forecast.ndim != 4 or forecast.shape[1] < 3:
            raise ValueError(
                f"{output_path.name} must have shape (T, >=3, H, W); got {forecast.shape}."
            )
        if strict_default_grid and (
            forecast.shape[1] != 3 or forecast.shape[2:] != (DEFAULT_HEIGHT, DEFAULT_WIDTH)
        ):
            raise ValueError(
                f"{output_path.name} must have shape "
                f"(T, 3, {DEFAULT_HEIGHT}, {DEFAULT_WIDTH}); got {forecast.shape}."
            )

    def _load_matching_static(
        self,
        metadata: Dict[str, Any],
        expected_shape: tuple[int, ...],
    ) -> Optional[np.ndarray]:
        candidate_folders = []
        input_path_text = str(metadata.get("input_path", "")).strip()
        if input_path_text:
            candidate_folders.append(Path(input_path_text))

        output_path_text = str(metadata.get("output_path", "")).strip()
        if output_path_text:
            candidate_folders.append(self.examples_dir / Path(output_path_text).parent.name)

        for folder in dict.fromkeys(candidate_folders):
            try:
                array = np.load(folder / STATIC_DATA_FILENAME, mmap_mode="r", allow_pickle=False)
                if isinstance(array, np.ndarray) and array.shape == expected_shape and matches_dem(array, metadata):
                    return np.array(array, dtype=np.float32, copy=True, order="C")
            except (OSError, ValueError, EOFError):
                continue
        return None

    @staticmethod
    def _build_summary(
        forecast: np.ndarray,
        grid_meta: Dict[str, Any],
        output_path: Path,
        metadata_path: Path,
    ) -> Dict[str, Any]:
        summary = dict(summarize_forecast_sequence(forecast))
        summary.update(
            {
                "input_path": str(grid_meta.get("input_path", "")),
                "output_dir": str(output_path.parent),
                "output_path": str(output_path),
                "output_grid_metadata_path": str(metadata_path) if metadata_path.exists() else "",
                "projected_crs": grid_meta.get("projected_crs", ""),
                "forecast_steps": int(forecast.shape[0]),
                "model_name": "imported_result",
                "execution_mode": "imported",
                "input_rainfall_frames": "",
                "zero_padded_steps": "",
            }
        )
        return summary
