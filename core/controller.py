from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from app_info import APP_NAME
from app_runtime.paths import (
    EXAMPLES_DIR,
    LOG_FILE,
    MODEL_META_PATH,
    NORMALIZATION_PATH,
    OUTPUT_DIR,
    TEMP_DIR,
)
from settings import (
    DEFAULT_FORECAST_FILENAME,
    DEFAULT_FORECAST_STEPS,
)
from app_runtime.logging import get_app_logger
from core.exporter import export_forecast_geotiffs
from core.forecast_queries import ForecastQueryMixin
from core.forecast_session import ForecastSession
from core.geospatial import forecast_metadata_path
from core.hydrology import (
    build_cumulative_rainfall_before,
)
from core.infer_onnx import OnnxInferenceEngine
from core.model_store import list_model_names, resolve_model_file
from core.result_repository import ForecastResultRepository, save_run
from core.postprocess import (
    denormalize_forecast_output,
    summarize_forecast_sequence,
    summarize_output,
)
from core.preprocess import is_valid_input_folder, parse_input_folder, prepare_feed
from core.rainfall_prepare import prepare_rainfall_from_list
from core.static_prepare import build_static_dataset_for_lonlat


class AppController(ForecastQueryMixin):
    def __init__(self) -> None:
        self._logger = self._build_logger()
        self.engine = OnnxInferenceEngine(logger=self._logger)
        self.session = ForecastSession()
        self.result_repository = ForecastResultRepository()

    @staticmethod
    def _build_logger():
        return get_app_logger(APP_NAME, LOG_FILE)

    # Compatibility properties: callers can migrate to ``controller.session``
    # incrementally without breaking the existing UI or external scripts.
    @property
    def last_input_path(self) -> Optional[Path]:
        return self.session.input_path

    @last_input_path.setter
    def last_input_path(self, value: Optional[Path]) -> None:
        self.session.input_path = value

    @property
    def last_forecast_path(self) -> Optional[Path]:
        return self.session.forecast_path

    @last_forecast_path.setter
    def last_forecast_path(self, value: Optional[Path]) -> None:
        self.session.forecast_path = value

    @property
    def last_forecast(self) -> Optional[Any]:
        return self.session.forecast

    @last_forecast.setter
    def last_forecast(self, value: Optional[Any]) -> None:
        self.session.forecast = value

    @property
    def last_static(self) -> Optional[Any]:
        return self.session.static

    @last_static.setter
    def last_static(self, value: Optional[Any]) -> None:
        self.session.static = value

    @property
    def last_rainfall(self) -> Optional[Any]:
        return self.session.rainfall

    @last_rainfall.setter
    def last_rainfall(self, value: Optional[Any]) -> None:
        self.session.rainfall = value

    @property
    def last_grid_meta(self) -> Optional[Dict[str, Any]]:
        return self.session.grid_meta

    @last_grid_meta.setter
    def last_grid_meta(self, value: Optional[Dict[str, Any]]) -> None:
        self.session.grid_meta = value

    def list_models(self) -> list[str]:
        return list_model_names()

    def list_example_inputs(self) -> list[Path]:
        return sorted(path for path in EXAMPLES_DIR.iterdir() if is_valid_input_folder(path))

    def prepare_static_dataset(
        self,
        basin_name: str,
        lon: float,
        lat: float,
        precision: str = "fp32",
        coordinate_mode: str = "center",
        window_alignment: str = "center",
        *,
        dem_source: str = "cop30",
        progress=None,
        use_custom_fill: bool = True,
        use_whitebox_fill: bool = True,
    ) -> Dict[str, Any]:
        result = build_static_dataset_for_lonlat(
            basin_name,
            lon,
            lat,
            precision,
            coordinate_mode,
            window_alignment,
            dem_source=dem_source,
            progress=progress,
            use_custom_fill=use_custom_fill,
            use_whitebox_fill=use_whitebox_fill,
        )
        self._logger.info("静态数据生成完成：%s", result["static_path"])
        return result

    def prepare_rainfall_from_list(self, basin_name: str, rainfall_text: str, precision: str = "fp32", progress=None) -> Dict[str, Any]:
        result = prepare_rainfall_from_list(basin_name, rainfall_text, precision, progress=progress)
        self._logger.info("降雨数据生成完成：%s", result["rainfall_path"])
        return result

    def set_model_by_name(self, model_name: str) -> Path:
        model_path = resolve_model_file(model_name)
        if not model_path.exists() and model_name not in list_model_names():
            raise FileNotFoundError(f"模型文件不存在：{model_path}")
        self.engine.set_model_path(model_path)
        return model_path

    def inspect_model(self, model_name: Optional[str] = None, execution_mode: str = "auto") -> str:
        if model_name:
            self.set_model_by_name(model_name)
        self.engine.set_execution_mode(execution_mode)
        details = self.engine.describe_model()
        self._logger.info("模型检查完成。")
        return details

    def run_benchmark(self, warmup: int, benchmark: int) -> Dict[str, Any]:
        feed = prepare_feed(self.engine.build_random_feed())
        stats = self.engine.warmup_and_benchmark(feed=feed, warmup=warmup, benchmark=benchmark)
        summary = summarize_output(stats["output"])
        stats.update(summary)
        stats.pop("output", None)
        self._logger.info("基准测试完成。")
        return stats

    def run_forecast(
        self,
        input_path: Path,
        forecast_steps: int = DEFAULT_FORECAST_STEPS,
        model_name: Optional[str] = None,
        execution_mode: str = "auto",
        progress_callback: Optional[Callable[[int, int], None]] = None,
        overwrite_output: bool = True,
    ) -> Dict[str, Any]:
        if model_name:
            self.set_model_by_name(model_name)
        parsed = parse_input_folder(Path(input_path))
        self.engine.set_execution_mode(execution_mode)
        static = parsed["static"]
        if self.engine.get_input_channel_count("const") != static.shape[1]:
            raise ValueError("final.onnx requires the full 13-channel static tensor")
        cumulative = build_cumulative_rainfall_before(parsed["rainfall"], target_steps=forecast_steps)
        result = self.engine.forecast_sequence(state=parsed["state"], static=static, rainfall=parsed["rainfall"],
            cum_rainfall=cumulative, forecast_steps=forecast_steps, progress_callback=progress_callback)
        forecast = denormalize_forecast_output(result.pop("forecast"))
        output_dir = self._build_run_output_dir(Path(input_path), overwrite=overwrite_output)
        output_path = output_dir / DEFAULT_FORECAST_FILENAME
        summary = summarize_forecast_sequence(forecast)
        result.update(hydrology_model="ONNX", model_static_channels_1based="1,2,3,4,5,6,7,8,9,10,11,12,13",
                      output_units="depth=m, u/v=m/s", model_name="final.onnx", execution_mode=execution_mode,
                      cum_rainfall_frames=len(cumulative))
        result.update(summary)
        output_grid_meta = dict(parsed["grid_meta"])
        output_grid_meta["input_path"] = str(input_path)
        output_grid_meta["output_path"] = str(output_path)
        output_grid_meta["forecast_shape"] = list(forecast.shape)
        output_grid_meta, run_rainfall = save_run(output_path, forecast, parsed["rainfall"], output_grid_meta)
        output_grid_meta_path = forecast_metadata_path(output_path)
        result["input_path"] = str(input_path)
        result["output_dir"] = str(output_dir)
        result["output_path"] = str(output_path)
        result["input_grid_metadata_path"] = str(parsed["grid_meta_path"])
        result["input_has_grid_metadata"] = bool(parsed["has_grid_meta"])
        result["output_grid_metadata_path"] = str(output_grid_meta_path)
        result["projected_crs"] = output_grid_meta["projected_crs"]
        result["input_rainfall_frames"] = int(parsed["rainfall_frames"])
        result["input_layers"] = int(parsed["input_layers"])
        result["input_format"] = parsed["format"]
        result["initial_state_source"] = parsed["initial_state_source"]
        self.session.replace(
            input_path=Path(input_path),
            forecast_path=output_path,
            forecast=forecast,
            static=parsed["static"][0],
            rainfall=run_rainfall,
            grid_meta=output_grid_meta,
        )
        self._logger.info("预测完成：%s", output_path)
        return result

    def load_forecast_result(self, result_path: Path) -> Dict[str, Any]:
        dataset = self.result_repository.load(Path(result_path), strict_default_grid=True)
        summary = dict(dataset.summary)
        input_path_text = str(summary["input_path"]).strip()
        self.session.replace(
            input_path=Path(input_path_text) if input_path_text else None,
            forecast_path=dataset.output_path,
            forecast=dataset.forecast,
            static=dataset.static,
            rainfall=dataset.rainfall,
            grid_meta=dataset.grid_meta,
        )
        self._logger.info("Imported forecast result: %s", dataset.output_path)
        return summary

    def load_result_dataset(self, result_path: Path) -> Dict[str, Any]:
        return self.result_repository.load(Path(result_path)).as_dict()

    @staticmethod
    def _build_run_output_dir(input_path: Path, overwrite: bool = True) -> Path:
        base_name = Path(input_path).name.strip() or "output"
        candidate = OUTPUT_DIR / base_name
        if overwrite:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            pass

        for index in range(1, 1000):
            candidate = OUTPUT_DIR / f"{base_name}({index})"
            try:
                candidate.mkdir(parents=True, exist_ok=False)
                return candidate
            except FileExistsError:
                continue

        raise RuntimeError(f"Cannot create a unique output folder for {base_name!r} under {OUTPUT_DIR}")

    def export_last_forecast_geotiffs(self, output_dir: Path) -> Dict[str, Any]:
        try:
            forecast = np.asarray(self.session.require_forecast(), dtype=np.float32)
        except RuntimeError as exc:
            raise RuntimeError("当前还没有预测结果，请先执行预测或导入已有结果。") from exc
        if self.last_grid_meta is None:
            raise RuntimeError("当前预测结果缺少网格坐标信息，无法导出 GeoTIFF。")

        target_dir = Path(output_dir)
        written = export_forecast_geotiffs(forecast, self.last_grid_meta, target_dir)
        self._logger.info("GeoTIFF 结果导出完成：%s", target_dir)
        return {
            "output_dir": str(target_dir),
            "files": [str(path) for path in written],
            "file_count": len(written),
            "forecast_steps": int(forecast.shape[0]),
        }

    def _adapt_static_channels(self, static: np.ndarray) -> np.ndarray:
        expected = self.engine.get_input_channel_count("const")
        if expected is None:
            return static
        current = static.shape[1]
        if current == expected:
            return static
        if current > expected:
            self._logger.warning("静态数据通道数为 %s，模型需要 %s，已自动截取前 %s 个通道。", current, expected, expected)
            return np.ascontiguousarray(static[:, :expected, :, :])
        raise ValueError(f"静态数据通道数不足：当前 {current}，模型需要 {expected}。")
