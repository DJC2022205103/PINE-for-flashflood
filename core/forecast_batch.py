"""Headless orchestration for one or more forecast input folders.

The numerical forecast remains owned by :class:`core.controller.AppController`.
This module only coordinates independent controller instances, zero-rainfall
skips, progress reporting, and deterministic aggregation of per-case results.
It deliberately has no Qt dependency so it can be reused by a Python API or a
command-line entry point.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

import numpy as np

from settings import RAINFALL_FILENAME


ProgressCallback = Callable[[dict[str, Any]], None]
ControllerFactory = Callable[[], Any]

_EXECUTION_MODES = {"auto", "cpu", "gpu", "trt"}
_RUN_MODES = {"serial", "parallel"}
_ACCELERATOR_MODES = {"auto", "gpu", "trt"}


def _default_controller_factory():
    # Keep the controller import lazy: importing this orchestration module must
    # not initialize logging, an ONNX runtime, or any desktop-only component.
    from core.controller import AppController

    return AppController()


def _normalize_input_paths(input_paths: Iterable[Path | str]) -> tuple[Path, ...]:
    if isinstance(input_paths, (str, bytes, Path)):
        raise TypeError("input_paths must be an iterable of folders, not one path")
    paths = tuple(Path(path).expanduser().resolve() for path in input_paths)
    if not paths:
        raise ValueError("input_paths must contain at least one folder")
    names: dict[str, list[Path]] = {}
    for path in paths:
        names.setdefault(path.name.casefold(), []).append(path)
    collisions = [items for items in names.values() if len(items) > 1]
    if collisions:
        details = "; ".join(", ".join(str(path) for path in items) for items in collisions)
        raise ValueError(
            "Batch input folder names must be unique because forecast output folders "
            f"are named from them. Collisions: {details}"
        )
    return paths


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        normalized = int(value)
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if not np.isfinite(numeric) or numeric != float(normalized) or normalized < 1:
        raise ValueError(f"{name} must be a positive integer")
    return normalized


def _validate_parallel_acceleration(
    *,
    run_mode: str,
    max_workers: int,
    execution_mode: str,
) -> None:
    if run_mode != "parallel" or max_workers <= 1:
        return
    if execution_mode in _ACCELERATOR_MODES:
        raise ValueError(
            "Parallel forecast workers require execution_mode='cpu'; each worker creates an independent "
            "session, so auto/GPU/TensorRT concurrency can exhaust or corrupt "
            "accelerator runtime resources."
        )


def _rainfall_is_all_zero(input_path: Path) -> bool:
    """Match the desktop skip rule without loading the whole cube into memory."""

    rainfall_path = Path(input_path) / RAINFALL_FILENAME
    if not rainfall_path.exists():
        return False
    rainfall = np.load(rainfall_path, mmap_mode="r")
    if rainfall.size == 0:
        return False

    saw_non_nan = False
    for index in range(int(rainfall.shape[0])):
        frame = np.asarray(rainfall[index])
        if np.issubdtype(frame.dtype, np.floating):
            valid = ~np.isnan(frame)
            if not np.any(valid):
                continue
            saw_non_nan = True
            if np.any(frame[valid] != 0):
                return False
        else:
            saw_non_nan = True
            if np.any(frame != 0):
                return False
    return saw_non_nan


class _ProgressReporter:
    """Serialize progress events emitted by independent forecast workers."""

    def __init__(
        self,
        callback: Optional[ProgressCallback],
        *,
        total_cases: int,
        forecast_steps: int,
    ) -> None:
        self._callback = callback
        self._total_cases = int(total_cases)
        self._forecast_steps = int(forecast_steps)
        self._lock = threading.Lock()
        self._succeeded = 0
        self._skipped = 0
        self._failed = 0

    def emit(
        self,
        phase: str,
        *,
        case_index: Optional[int] = None,
        input_path: Optional[Path] = None,
        current_step: int = 0,
        total_steps: Optional[int] = None,
        terminal_status: Optional[str] = None,
        **details: Any,
    ) -> None:
        with self._lock:
            if terminal_status == "succeeded":
                self._succeeded += 1
            elif terminal_status == "skipped":
                self._skipped += 1
            elif terminal_status == "failed":
                self._failed += 1

            event = {
                "phase": str(phase),
                "case_index": case_index,
                "total_cases": self._total_cases,
                "input_path": "" if input_path is None else str(input_path),
                "current_step": int(current_step),
                "total_steps": int(
                    self._forecast_steps if total_steps is None else total_steps
                ),
                "completed_count": self._succeeded + self._skipped + self._failed,
                "success_count": self._succeeded,
                "skipped_count": self._skipped,
                "failure_count": self._failed,
            }
            event.update(details)
            if self._callback is not None:
                self._callback(event)


class _WorkerControllerProvider:
    """Lazily create and configure exactly one controller per worker thread."""

    def __init__(
        self,
        factory: ControllerFactory,
        *,
        model_name: Optional[str],
        execution_mode: str,
    ) -> None:
        self._factory = factory
        self._model_name = model_name
        self._execution_mode = execution_mode
        self._local = threading.local()

    def get(self):
        controller = getattr(self._local, "controller", None)
        if controller is not None:
            return controller

        controller = self._factory()
        if self._model_name is not None:
            controller.set_model_by_name(self._model_name)
        engine = getattr(controller, "engine", None)
        if engine is not None and hasattr(engine, "set_execution_mode"):
            engine.set_execution_mode(self._execution_mode)
        self._local.controller = controller
        return controller


def _success(index: int, input_path: Path, result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "index": int(index),
        "input_path": str(input_path),
        "status": "succeeded",
        "result": dict(result),
    }


def _skipped(index: int, input_path: Path, reason: str) -> dict[str, Any]:
    return {
        "index": int(index),
        "input_path": str(input_path),
        "status": "skipped",
        "reason": str(reason),
    }


def _failure(index: int, input_path: Path, exc: Exception, phase: str) -> dict[str, Any]:
    return {
        "index": int(index),
        "input_path": str(input_path),
        "status": "failed",
        "phase": str(phase),
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _execute_case(
    *,
    index: int,
    input_path: Path,
    provider: _WorkerControllerProvider,
    forecast_steps: int,
    execution_mode: str,
    overwrite_output: bool,
    skip_zero_rainfall: bool,
    reporter: _ProgressReporter,
) -> dict[str, Any]:
    reporter.emit("case_started", case_index=index, input_path=input_path)

    if skip_zero_rainfall:
        try:
            all_zero = _rainfall_is_all_zero(input_path)
        except Exception as exc:
            outcome = _failure(index, input_path, exc, "rainfall_check")
            reporter.emit(
                "case_failed",
                case_index=index,
                input_path=input_path,
                terminal_status="failed",
                error_type=outcome["error_type"],
                error=outcome["error"],
            )
            return outcome
        if all_zero:
            outcome = _skipped(index, input_path, "zero_rainfall")
            reporter.emit(
                "case_skipped",
                case_index=index,
                input_path=input_path,
                current_step=forecast_steps,
                terminal_status="skipped",
                reason=outcome["reason"],
            )
            return outcome

    try:
        controller = provider.get()
    except Exception as exc:
        outcome = _failure(index, input_path, exc, "controller_setup")
        reporter.emit(
            "case_failed",
            case_index=index,
            input_path=input_path,
            terminal_status="failed",
            error_type=outcome["error_type"],
            error=outcome["error"],
        )
        return outcome

    def case_progress(current: int, total: int) -> None:
        reporter.emit(
            "case_progress",
            case_index=index,
            input_path=input_path,
            current_step=current,
            total_steps=total,
        )

    try:
        result = controller.run_forecast(
            input_path=input_path,
            forecast_steps=forecast_steps,
            model_name=None,
            execution_mode=execution_mode,
            progress_callback=case_progress,
            overwrite_output=overwrite_output,
        )
        if not isinstance(result, Mapping):
            raise TypeError("controller.run_forecast must return a mapping")
    except Exception as exc:
        outcome = _failure(index, input_path, exc, "forecast")
        reporter.emit(
            "case_failed",
            case_index=index,
            input_path=input_path,
            current_step=forecast_steps,
            terminal_status="failed",
            error_type=outcome["error_type"],
            error=outcome["error"],
        )
        return outcome

    outcome = _success(index, input_path, result)
    reporter.emit(
        "case_succeeded",
        case_index=index,
        input_path=input_path,
        current_step=forecast_steps,
        terminal_status="succeeded",
        output_path=str(result.get("output_path", "")),
    )
    return outcome


def _execute_serial(
    indexed_paths: tuple[tuple[int, Path], ...],
    *,
    provider: _WorkerControllerProvider,
    execute_case: Callable[[int, Path], dict[str, Any]],
    continue_on_error: bool,
    reporter: _ProgressReporter,
) -> list[dict[str, Any]]:
    del provider  # Provider ownership is captured by execute_case.
    outcomes: list[dict[str, Any]] = []
    for offset, (index, input_path) in enumerate(indexed_paths):
        outcome = execute_case(index, input_path)
        outcomes.append(outcome)
        if outcome["status"] == "failed" and not continue_on_error:
            for remaining_index, remaining_path in indexed_paths[offset + 1 :]:
                stopped = _skipped(
                    remaining_index,
                    remaining_path,
                    "stopped_after_failure",
                )
                outcomes.append(stopped)
                reporter.emit(
                    "case_skipped",
                    case_index=remaining_index,
                    input_path=remaining_path,
                    terminal_status="skipped",
                    reason=stopped["reason"],
                )
            break
    return outcomes


def _execute_parallel(
    indexed_paths: tuple[tuple[int, Path], ...],
    *,
    execute_case: Callable[[int, Path], dict[str, Any]],
    max_workers: int,
    continue_on_error: bool,
    reporter: _ProgressReporter,
) -> list[dict[str, Any]]:
    outcomes_by_index: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="flashflood-forecast",
    ) as executor:
        # Submit deterministic chunks. If continue_on_error is false, every
        # member of the active chunk is allowed to finish and later chunks are
        # skipped. This avoids completion-order-dependent scheduling.
        for chunk_start in range(0, len(indexed_paths), max_workers):
            chunk = indexed_paths[chunk_start : chunk_start + max_workers]
            future_to_case = {
                executor.submit(execute_case, index, path): (index, path)
                for index, path in chunk
            }
            for future in as_completed(future_to_case):
                index, input_path = future_to_case[future]
                try:
                    outcome = future.result()
                except Exception as exc:
                    outcome = _failure(index, input_path, exc, "orchestration")
                    reporter.emit(
                        "case_failed",
                        case_index=index,
                        input_path=input_path,
                        terminal_status="failed",
                        error_type=outcome["error_type"],
                        error=outcome["error"],
                    )
                outcomes_by_index[index] = outcome

            chunk_failed = any(
                outcomes_by_index[index]["status"] == "failed"
                for index, _path in chunk
            )
            if chunk_failed and not continue_on_error:
                for remaining_index, remaining_path in indexed_paths[
                    chunk_start + len(chunk) :
                ]:
                    stopped = _skipped(
                        remaining_index,
                        remaining_path,
                        "stopped_after_failure",
                    )
                    outcomes_by_index[remaining_index] = stopped
                    reporter.emit(
                        "case_skipped",
                        case_index=remaining_index,
                        input_path=remaining_path,
                        terminal_status="skipped",
                        reason=stopped["reason"],
                    )
                break

    return [outcomes_by_index[index] for index, _path in indexed_paths]


def run_forecast_batch(
    input_paths: Iterable[Path | str],
    *,
    forecast_steps: int = 24,
    model_name: Optional[str] = None,
    execution_mode: str = "auto",
    overwrite_output: bool = True,
    run_mode: str = "serial",
    max_workers: int = 1,
    skip_zero_rainfall: bool = True,
    continue_on_error: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
    controller_factory: Optional[ControllerFactory] = None,
) -> dict[str, Any]:
    """Run prepared forecast folders without importing or accessing Qt.

    ``results``, ``failures``, ``skipped``, and ``items`` are always returned
    in the caller's input order, including parallel runs. Progress callbacks
    receive structured dictionaries and are serialized across workers.
    """

    paths = _normalize_input_paths(input_paths)
    steps = _positive_integer(forecast_steps, "forecast_steps")
    workers = _positive_integer(max_workers, "max_workers")
    normalized_run_mode = str(run_mode).strip().lower()
    normalized_execution_mode = str(execution_mode).strip().lower()
    if normalized_run_mode not in _RUN_MODES:
        raise ValueError("run_mode must be 'serial' or 'parallel'")
    if normalized_execution_mode not in _EXECUTION_MODES:
        raise ValueError("execution_mode must be auto, cpu, gpu, or trt")
    if normalized_run_mode == "parallel" and workers > len(paths):
        raise ValueError("max_workers cannot exceed the number of input paths")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None")
    if controller_factory is not None and not callable(controller_factory):
        raise TypeError("controller_factory must be callable or None")

    selected_model = None if model_name is None else str(model_name).strip()
    if selected_model == "":
        selected_model = None
    _validate_parallel_acceleration(
        run_mode=normalized_run_mode,
        max_workers=workers,
        execution_mode=normalized_execution_mode,
    )

    effective_workers = workers if normalized_run_mode == "parallel" else 1
    factory = controller_factory or _default_controller_factory
    provider = _WorkerControllerProvider(
        factory,
        model_name=selected_model,
        execution_mode=normalized_execution_mode,
    )
    reporter = _ProgressReporter(
        progress_callback,
        total_cases=len(paths),
        forecast_steps=steps,
    )
    reporter.emit("batch_started", total_steps=steps)
    indexed_paths = tuple(enumerate(paths, start=1))

    def execute_case(index: int, input_path: Path) -> dict[str, Any]:
        return _execute_case(
            index=index,
            input_path=input_path,
            provider=provider,
            forecast_steps=steps,
            execution_mode=normalized_execution_mode,
            overwrite_output=bool(overwrite_output),
            skip_zero_rainfall=bool(skip_zero_rainfall),
            reporter=reporter,
        )

    if normalized_run_mode == "parallel":
        items = _execute_parallel(
            indexed_paths,
            execute_case=execute_case,
            max_workers=effective_workers,
            continue_on_error=bool(continue_on_error),
            reporter=reporter,
        )
    else:
        items = _execute_serial(
            indexed_paths,
            provider=provider,
            execute_case=execute_case,
            continue_on_error=bool(continue_on_error),
            reporter=reporter,
        )

    items.sort(key=lambda item: int(item["index"]))
    results = [item for item in items if item["status"] == "succeeded"]
    failures = [item for item in items if item["status"] == "failed"]
    skipped = [item for item in items if item["status"] == "skipped"]
    stopped = any(item.get("reason") == "stopped_after_failure" for item in skipped)
    if stopped:
        status = "stopped_on_failure"
    elif failures and results:
        status = "completed_with_failures"
    elif failures:
        status = "failed"
    else:
        status = "completed"

    counts = {
        "total": len(paths),
        "processed": len(items),
        "succeeded": len(results),
        "skipped": len(skipped),
        "failed": len(failures),
    }
    reporter.emit("batch_completed", status=status, counts=dict(counts))
    return {
        "schema": "flash_flood_forecast_batch_v1",
        "status": status,
        "run_mode": normalized_run_mode,
        "max_workers": effective_workers,
        "forecast_steps": steps,
        "model_name": selected_model,
        "execution_mode": normalized_execution_mode,
        "overwrite_output": bool(overwrite_output),
        "skip_zero_rainfall": bool(skip_zero_rainfall),
        "continue_on_error": bool(continue_on_error),
        "counts": counts,
        "results": results,
        "failures": failures,
        "skipped": skipped,
        "items": items,
        "last_result": results[-1]["result"] if results else None,
    }


__all__ = ["run_forecast_batch"]
