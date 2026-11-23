import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from app_runtime.paths import (
    BASE_DIR,
    MODEL_PATH,
    TEMP_DIR,
)
from settings import (
    DEFAULT_BATCH,
    DEFAULT_BENCHMARK_STEPS,
    DEFAULT_FORECAST_STEPS,
    DEFAULT_HEIGHT,
    DEFAULT_OUTPUT_NAME,
    DEFAULT_WIDTH,
)


ProviderSpec = Union[str, Tuple[str, Dict[str, object]]]


class OnnxInferenceEngine:
    def __init__(self, model_path: Optional[Path] = None, logger=None) -> None:
        self.model_path = Path(model_path or MODEL_PATH)
        self.logger = logger
        self.ort = None
        self.sess = None
        self.providers: List[str] = []
        self.execution_mode = "auto"
        self.input_dtypes: Dict[str, np.dtype] = {}
        self._dll_directory_handles = []
        self._dll_directory_paths = set()

    def set_model_path(self, model_path: Path) -> None:
        model_path = Path(model_path)
        if self.model_path == model_path and self.sess is not None:
            return
        self.model_path = model_path
        self.sess = None
        self.providers = []
        self.input_dtypes = {}

    def set_execution_mode(self, execution_mode: str) -> None:
        execution_mode = execution_mode.lower().strip()
        if execution_mode not in {"auto", "cpu", "gpu", "trt"}:
            raise ValueError(f"不支持的执行模式：{execution_mode}")
        if self.execution_mode != execution_mode:
            self.execution_mode = execution_mode
            self.sess = None
            self.providers = []
            self.input_dtypes = {}

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)

    def _candidate_cuda_runtime_dirs(self) -> List[Path]:
        bundle_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])).resolve()
        candidates = [
            bundle_dir / "cuda_runtime",
            bundle_dir / "tensorrt_libs",
            bundle_dir / "onnxruntime" / "capi",
            BASE_DIR / "_internal" / "cuda_runtime",
            BASE_DIR / "_internal" / "tensorrt_libs",
            BASE_DIR / "_internal" / "onnxruntime" / "capi",
            BASE_DIR / "_internal" / "torch" / "lib",
            Path(sys.executable).resolve().parent / "_internal" / "cuda_runtime",
            Path(sys.executable).resolve().parent / "_internal" / "tensorrt_libs",
            Path(sys.executable).resolve().parent / "_internal" / "onnxruntime" / "capi",
            Path(sys.prefix).resolve() / "Lib" / "site-packages" / "tensorrt_libs",
        ]

        try:
            import importlib.util

            torch_spec = importlib.util.find_spec("torch")
            if torch_spec is not None and torch_spec.origin:
                candidates.append(Path(torch_spec.origin).resolve().parent / "lib")
        except Exception:
            pass

        return candidates

    def _add_cuda_dll_directories(self) -> None:
        if sys.platform != "win32":
            return

        for dll_dir in self._candidate_cuda_runtime_dirs():
            if not dll_dir.exists():
                continue
            resolved = str(dll_dir)
            if resolved in self._dll_directory_paths:
                continue

            current_path = os.environ.get("PATH", "")
            path_entries = [entry for entry in current_path.split(os.pathsep) if entry]
            if resolved.lower() not in {entry.lower() for entry in path_entries}:
                os.environ["PATH"] = resolved + os.pathsep + current_path

            if hasattr(os, "add_dll_directory"):
                try:
                    handle = os.add_dll_directory(resolved)
                except OSError as exc:
                    self._log(f"Failed to add CUDA DLL search directory {resolved}: {exc}")
                    continue
                self._dll_directory_handles.append(handle)

            self._dll_directory_paths.add(resolved)
            self._log(f"Added CUDA DLL search directory: {resolved}")

    def _prepare_runtime(self) -> None:
        if self.ort is not None:
            return
        self._add_cuda_dll_directories()
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise RuntimeError(f"无法导入 onnxruntime：{exc}") from exc
        self.ort = ort

    def _preload_cuda_runtime(self) -> None:
        if sys.platform != "win32":
            return
        available = self.ort.get_available_providers()
        if not any(name in available for name in ("TensorrtExecutionProvider", "CUDAExecutionProvider")):
            return
        try:
            import torch  # noqa: F401
        except Exception as exc:
            self._log(f"CUDA runtime preload skipped: failed to import torch ({exc})")
            return
        self._log("CUDA runtime preloaded through torch.")

    @staticmethod
    def _cuda_provider() -> ProviderSpec:
        return (
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "arena_extend_strategy": "kNextPowerOfTwo",
                "gpu_mem_limit": 0,
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "do_copy_in_default_stream": True,
            },
        )

    def _tensorrt_provider(self) -> ProviderSpec:
        cache_dir = TEMP_DIR / "trt_engine_cache"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._log(f"TensorRT cache directory unavailable ({cache_dir}): {exc}")
        return (
            "TensorrtExecutionProvider",
            {
                "device_id": 0,
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache_dir),
                "trt_engine_cache_prefix": self.model_path.stem,
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": str(cache_dir),
                "trt_max_workspace_size": 2 * 1024 * 1024 * 1024,
            },
        )

    @staticmethod
    def _provider_names(providers: List[ProviderSpec]) -> List[str]:
        names: List[str] = []
        for provider in providers:
            names.append(provider[0] if isinstance(provider, tuple) else provider)
        return names

    def _session_options(self):
        so = self.ort.SessionOptions()
        so.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        return so

    def _resolve_providers(self) -> List[ProviderSpec]:
        self._prepare_runtime()
        self._preload_cuda_runtime()
        available = self.ort.get_available_providers()
        has_tensorrt = "TensorrtExecutionProvider" in available
        has_gpu = "CUDAExecutionProvider" in available

        if self.execution_mode == "cpu":
            return ["CPUExecutionProvider"]

        if self.execution_mode == "gpu":
            if not has_gpu:
                raise RuntimeError("当前电脑不可用 GPU 推理。请检查显卡驱动、CUDA 运行环境，或切换为自动/CPU 模式。")
            return [self._cuda_provider(), "CPUExecutionProvider"]

        if self.execution_mode == "trt":
            if not has_tensorrt:
                raise RuntimeError("当前电脑不可用 TensorRT 推理。请检查 TensorRT/CUDA 运行库，或切换为自动/GPU 模式。")
            providers: List[ProviderSpec] = [self._tensorrt_provider()]
            if has_gpu:
                providers.append(self._cuda_provider())
            providers.append("CPUExecutionProvider")
            return providers

        if has_gpu:
            return [self._cuda_provider(), "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _get_session(self):
        if self.sess is not None:
            return self.sess
        if not self.model_path.exists():
            raise FileNotFoundError(f"未找到模型文件：{self.model_path}")
        requested_providers = self._resolve_providers()
        requested_provider_names = self._provider_names(requested_providers)
        self.providers = requested_provider_names
        model_source = str(self.model_path)
        try:
            self.sess = self.ort.InferenceSession(
                model_source,
                sess_options=self._session_options(),
                providers=requested_providers,
            )
        except Exception:
            if self.execution_mode != "auto" or not any(
                name in requested_provider_names
                for name in ("TensorrtExecutionProvider", "CUDAExecutionProvider")
            ):
                raise
            self.providers = ["CPUExecutionProvider"]
            self.sess = self.ort.InferenceSession(
                model_source,
                sess_options=self._session_options(),
                providers=self.providers,
            )
            self._log("Accelerated provider session creation failed; fell back to CPUExecutionProvider.")
        actual_providers = self.sess.get_providers()
        if self.execution_mode == "gpu" and "CUDAExecutionProvider" not in actual_providers:
            raise RuntimeError(
                "Requested GPU inference, but ONNX Runtime created a CPU session. "
                "Check CUDA/cuDNN runtime DLLs and PATH."
            )
        if self.execution_mode == "trt" and "TensorrtExecutionProvider" not in actual_providers:
            raise RuntimeError(
                "Requested TensorRT inference, but ONNX Runtime did not create a TensorRT session. "
                "Check TensorRT/CUDA/cuDNN runtime DLLs and PATH."
            )
        for provider_name in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
            if provider_name in requested_provider_names and provider_name not in actual_providers:
                self._log(f"{provider_name} unavailable at session runtime; actual providers: {actual_providers}")
        self.providers = actual_providers
        self.input_dtypes = {
            item.name: self._numpy_dtype_for_ort_type(item.type)
            for item in self.sess.get_inputs()
        }
        self._log(f"已创建推理会话，执行器：{self.providers}")
        return self.sess

    @staticmethod
    def _numpy_dtype_for_ort_type(ort_type: str) -> np.dtype:
        type_map = {
            "tensor(float)": np.dtype(np.float32),
            "tensor(float16)": np.dtype(np.float16),
            "tensor(double)": np.dtype(np.float64),
            "tensor(int64)": np.dtype(np.int64),
            "tensor(int32)": np.dtype(np.int32),
            "tensor(int16)": np.dtype(np.int16),
            "tensor(int8)": np.dtype(np.int8),
            "tensor(uint64)": np.dtype(np.uint64),
            "tensor(uint32)": np.dtype(np.uint32),
            "tensor(uint16)": np.dtype(np.uint16),
            "tensor(uint8)": np.dtype(np.uint8),
            "tensor(bool)": np.dtype(np.bool_),
        }
        return type_map.get(ort_type, np.dtype(np.float32))

    def _prepare_feed_for_session(self, feed: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        self._get_session()
        prepared: Dict[str, np.ndarray] = {}
        for name, array in feed.items():
            expected_dtype = self.input_dtypes.get(name)
            if expected_dtype is not None and array.dtype != expected_dtype:
                array = array.astype(expected_dtype, copy=False)
            prepared[name] = np.ascontiguousarray(array)
        return prepared

    def describe_model(self) -> str:
        sess = self._get_session()
        available_providers = self.ort.get_available_providers()
        lines = [
            f"onnxruntime TensorRT available: {'TensorrtExecutionProvider' in available_providers}",
            f"onnxruntime 是否可用 CUDA：{'CUDAExecutionProvider' in available_providers}",
            f"当前可用执行器：{available_providers}",
            f"当前选择模式：{self.execution_mode}",
            f"会话执行器：{sess.get_providers()}",
            f"模型路径：{self.model_path}",
            "输入信息：",
        ]
        for item in sess.get_inputs():
            lines.append(f"  - {item.name}: 形状={item.shape}, 类型={item.type}")
        lines.append("输出信息：")
        for item in sess.get_outputs():
            lines.append(f"  - {item.name}: 形状={item.shape}, 类型={item.type}")
        return "\n".join(lines)

    def _resolve_dim(self, input_name: str, axis: int, dim) -> int:
        if isinstance(dim, int) and dim > 0:
            return dim
        const_channels = 13
        known = {
            "huv_prev": [DEFAULT_BATCH, 3, DEFAULT_HEIGHT, DEFAULT_WIDTH],
            "rainfall_t": [DEFAULT_BATCH, 1, DEFAULT_HEIGHT, DEFAULT_WIDTH],
            "cum_rain_before_t": [DEFAULT_BATCH, 1, DEFAULT_HEIGHT, DEFAULT_WIDTH],
            "const": [DEFAULT_BATCH, const_channels, DEFAULT_HEIGHT, DEFAULT_WIDTH],
        }
        shape_hint = known.get(input_name)
        if shape_hint and axis < len(shape_hint):
            return shape_hint[axis]
        if axis == 0:
            return DEFAULT_BATCH
        if axis == 1:
            return 1
        return DEFAULT_HEIGHT if axis == 2 else DEFAULT_WIDTH

    def build_random_feed(self) -> Dict[str, np.ndarray]:
        sess = self._get_session()
        feed: Dict[str, np.ndarray] = {}
        for item in sess.get_inputs():
            shape = [self._resolve_dim(item.name, axis, dim) for axis, dim in enumerate(item.shape)]
            dtype = self.input_dtypes.get(item.name, np.dtype(np.float32))
            if np.issubdtype(dtype, np.floating):
                feed[item.name] = np.random.rand(*shape).astype(dtype)
            elif np.issubdtype(dtype, np.integer):
                feed[item.name] = np.random.randint(0, 2, size=shape).astype(dtype)
            else:
                feed[item.name] = np.zeros(shape, dtype=dtype)
        return feed

    def _pick_output_names(self) -> List[str]:
        sess = self._get_session()
        names = [item.name for item in sess.get_outputs()]
        if DEFAULT_OUTPUT_NAME in names:
            return [DEFAULT_OUTPUT_NAME]
        return [names[0]]

    def get_input_channel_count(self, input_name: str) -> Optional[int]:
        sess = self._get_session()
        for item in sess.get_inputs():
            if item.name == input_name and len(item.shape) >= 2:
                dim = item.shape[1]
                if isinstance(dim, int):
                    return dim
        return None

    def run_once(self, feed: Dict[str, np.ndarray]) -> np.ndarray:
        sess = self._get_session()
        output_names = self._pick_output_names()
        return sess.run(output_names, self._prepare_feed_for_session(feed))[0]

    def warmup_and_benchmark(
        self,
        feed: Dict[str, np.ndarray],
        warmup: int = 5,
        benchmark: int = DEFAULT_BENCHMARK_STEPS,
    ) -> Dict[str, object]:
        sess = self._get_session()
        output_names = self._pick_output_names()
        feed = self._prepare_feed_for_session(feed)
        for _ in range(warmup):
            sess.run(output_names, feed)[0]

        times = []
        output = None
        for _ in range(benchmark):
            t0 = time.perf_counter()
            output = sess.run(output_names, feed)[0]
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)

        arr = np.asarray(times, dtype=np.float64)
        return {
            "output": output,
            "output_shape": tuple(output.shape) if output is not None else (),
            "mean_latency_ms": round(float(arr.mean()), 2),
            "median_latency_ms": round(float(np.median(arr)), 2),
            "min_latency_ms": round(float(arr.min()), 2),
            "max_latency_ms": round(float(arr.max()), 2),
            "estimate_24_steps_s": round(float(arr.mean() * 24 / 1000.0), 2),
            "iterations": benchmark,
            "warmup": warmup,
            "providers": ", ".join(sess.get_providers()),
        }

    def forecast_sequence(
        self,
        state: np.ndarray,
        static: np.ndarray,
        rainfall: np.ndarray,
        cum_rainfall: Optional[np.ndarray] = None,
        forecast_steps: int = DEFAULT_FORECAST_STEPS,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, object]:
        if forecast_steps < 1:
            raise ValueError("预测步数至少为 1。")

        sess = self._get_session()
        output_names = self._pick_output_names()
        current_state = np.ascontiguousarray(state.astype(np.float32, copy=False))
        static = np.ascontiguousarray(static.astype(np.float32, copy=False))
        rainfall = np.ascontiguousarray(rainfall.astype(np.float32, copy=False))
        if cum_rainfall is None:
            raise ValueError("final.onnx requires cumulative rainfall.")
        cum_rainfall = np.ascontiguousarray(cum_rainfall.astype(np.float32, copy=False))
        if cum_rainfall.ndim != 3 or cum_rainfall.shape[1:] != rainfall.shape[1:]:
            raise ValueError(
                f"cum_rainfall shape must be (T, {rainfall.shape[1]}, {rainfall.shape[2]}), "
                f"got {cum_rainfall.shape}."
            )

        frames = []
        timings = []
        rainfall_source_frames = int(rainfall.shape[0])
        zero_rain = np.zeros((1, 1, DEFAULT_HEIGHT, DEFAULT_WIDTH), dtype=np.float32)
        zero_cum_rain = np.zeros((1, 1, DEFAULT_HEIGHT, DEFAULT_WIDTH), dtype=np.float32)

        if progress_callback is not None:
            progress_callback(0, forecast_steps)

        for step_idx in range(forecast_steps):
            rainfall_frame = rainfall[step_idx][None, None, ...] if step_idx < rainfall_source_frames else zero_rain
            if cum_rainfall is not None and step_idx < cum_rainfall.shape[0]:
                cum_rainfall_frame = cum_rainfall[step_idx][None, None, ...]
            elif cum_rainfall is not None and cum_rainfall.shape[0] > 0:
                cum_rainfall_frame = cum_rainfall[-1][None, None, ...]
            else:
                cum_rainfall_frame = zero_cum_rain
            feed = {
                "huv_prev": current_state,
                "rainfall_t": rainfall_frame.astype(np.float32, copy=False),
                "cum_rain_before_t": cum_rainfall_frame.astype(np.float32, copy=False),
                "const": static,
            }
            feed = self._prepare_feed_for_session(feed)
            t0 = time.perf_counter()
            next_state = sess.run(output_names, feed)[0].astype(np.float32, copy=False)
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000.0)
            frames.append(next_state[0])
            current_state = np.ascontiguousarray(next_state)
            if progress_callback is not None:
                progress_callback(step_idx + 1, forecast_steps)

        arr = np.asarray(timings, dtype=np.float64)
        forecast = np.stack(frames, axis=0).astype(np.float32)
        return {
            "forecast": forecast,
            "forecast_steps": forecast_steps,
            "rainfall_frames": rainfall_source_frames,
            "zero_padded_steps": max(0, forecast_steps - rainfall_source_frames),
            "mean_latency_ms": round(float(arr.mean()), 2),
            "median_latency_ms": round(float(np.median(arr)), 2),
            "min_latency_ms": round(float(arr.min()), 2),
            "max_latency_ms": round(float(arr.max()), 2),
            "providers": ", ".join(sess.get_providers()),
        }
