"""Forecast selection, worker coordination, and batch execution mixin."""

import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Lock, local
from typing import Callable, Optional

import numpy as np
from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import QApplication, QAbstractItemView, QListView, QTreeView

from app_runtime.paths import EXAMPLES_DIR
from settings import (
    RAINFALL_FILENAME,
    STATIC_DATA_FILENAME,
    STATIC_DENORM_FACTORS,
)
from core.controller import AppController
from core.forecast_request import ForecastBatchRequest
from core.hydrology import denormalize_rainfall
from ui.components import DataPreviewDialog
from ui.i18n import FileDialog as QFileDialog, MessageBox as QMessageBox
from ui.task_runner import ForecastWorker


def _new_app_controller():
    """Construct through the historical module seam used by tests and extensions."""
    module = sys.modules.get("ui.main_window")
    controller_type = getattr(module, "AppController", AppController) if module else AppController
    return controller_type()


class ForecastExecutionMixin:
    """Behavior-only mixin; state remains owned by MainWindow."""

    @staticmethod
    def _parse_input_paths(text: str) -> list[Path]:
        return [Path(part.strip().strip('"')) for part in text.split(";") if part.strip()]

    def _current_input_count(self) -> int:
        return len(self._parse_input_paths(self.input_path_edit.text().strip()))

    def _select_existing_directories(self, title: str, start_dir: str) -> list[Path]:
        dialog = QFileDialog(self, title, start_dir)
        dialog.setFileMode(QFileDialog.Directory)
        dialog.setOption(QFileDialog.ShowDirsOnly, True)
        dialog.setOption(QFileDialog.DontUseNativeDialog, True)
        for view in dialog.findChildren((QListView, QTreeView)):
            view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        if dialog.exec_() != QFileDialog.Accepted:
            return []
        return [Path(path) for path in dialog.selectedFiles()]

    def browse_input(self) -> None:
        current_text = self.input_path_edit.text().strip()
        first_path = self._parse_input_paths(current_text)[0] if current_text and self._parse_input_paths(current_text) else None
        current_parent = str(first_path.parent) if first_path else str(EXAMPLES_DIR)
        paths = self._select_existing_directories("选择输入数据文件夹", current_parent)
        if paths:
            self.input_path_edit.setText("; ".join(str(path) for path in paths))
            self.log_view.append_line(f"已选择 {len(paths)} 个输入文件夹。")
        else:
            self.log_view.append_line("已取消选择输入文件夹。")

    def select_all_input_folders(self) -> None:
        paths = self.controller.list_example_inputs()
        if not paths:
            QMessageBox.information(self, "选择所有文件夹", f"没有找到可预测的流域文件夹：\n{EXAMPLES_DIR}")
            return
        self.input_path_edit.setText("; ".join(str(path) for path in paths))
        self.log_view.append_line(f"已选择全部 {len(paths)} 个可预测流域文件夹。")

    def show_input_data_preview(self) -> None:
        input_paths = self._parse_input_paths(self.input_path_edit.text().strip())
        if not input_paths:
            QMessageBox.critical(self, "展示数据失败", "请先选择输入数据文件夹。")
            return
        input_path = input_paths[0]
        try:
            static_layers, rainfall_frames = self._load_preview_layers(input_path, self.forecast_steps_spin.value())
        except Exception as exc:
            QMessageBox.critical(self, "展示数据失败", str(exc))
            self.log_view.append_line(f"[ERROR] {exc}")
            return

        dialog = DataPreviewDialog(
            f"输入数据预览：{input_path.name}",
            static_layers,
            rainfall_frames,
            self,
        )
        dialog.exec_()

    def _load_preview_layers(self, input_path: Path, forecast_steps: int) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
        folder = Path(input_path)
        static_path = folder / STATIC_DATA_FILENAME
        rainfall_path = folder / RAINFALL_FILENAME
        if not folder.is_dir():
            raise ValueError(f"输入路径必须是文件夹：{folder}")
        if not static_path.exists():
            raise FileNotFoundError(f"找不到静态数据文件：{static_path}")
        if not rainfall_path.exists():
            raise FileNotFoundError(f"找不到降雨数据文件：{rainfall_path}")

        static = np.load(static_path).astype(np.float32, copy=False)
        rainfall = np.load(rainfall_path).astype(np.float32, copy=False)
        if static.ndim != 3 or static.shape[0] < 13:
            raise ValueError(f"{STATIC_DATA_FILENAME} 形状必须至少为 (13, H, W)，当前为 {static.shape}")
        if rainfall.ndim != 3:
            raise ValueError(f"{RAINFALL_FILENAME} 形状必须为 (T, H, W)，当前为 {rainfall.shape}")

        static_denorm = static.copy()
        static_denorm[0] *= np.float32(STATIC_DENORM_FACTORS["dem"])
        static_denorm[1] *= np.float32(STATIC_DENORM_FACTORS["lai"])
        static_denorm[2] *= np.float32(STATIC_DENORM_FACTORS["sand"])
        static_denorm[3] *= np.float32(STATIC_DENORM_FACTORS["clay"])
        static_denorm[4] *= np.float32(STATIC_DENORM_FACTORS["som"])
        static_denorm[12] *= np.float32(STATIC_DENORM_FACTORS["twi"])

        static_names = [
            "1 DEM (m)",
            "2 LAI",
            "3 sand (%)",
            "4 clay (%)",
            "5 SOM (%)",
            "6 slope_rad_norm",
            "7 flow_acc_log_norm",
            "8 sin_aspect_norm",
            "9 cos_aspect_norm",
            "10 streams_mask",
            "11 hand_norm",
            "12 dist_to_stream_norm",
            "13 TWI",
        ]
        static_layers = [(static_names[index], static_denorm[index]) for index in range(13)]
        forecast_steps = max(1, int(forecast_steps))
        if rainfall.shape[0] >= forecast_steps:
            rainfall_for_preview = rainfall[:forecast_steps]
        else:
            rainfall_for_preview = np.zeros((forecast_steps, rainfall.shape[1], rainfall.shape[2]), dtype=np.float32)
            rainfall_for_preview[: rainfall.shape[0]] = rainfall
        rainfall_mm = denormalize_rainfall(rainfall_for_preview)
        rainfall_frames = [(f"第 {index + 1} 帧", rainfall_mm[index]) for index in range(rainfall_mm.shape[0])]
        return static_layers, rainfall_frames

    def _snapshot_forecast_request(self, input_paths: list[Path]) -> ForecastBatchRequest:
        """Capture every user-selected forecast option while still on the GUI thread."""

        total_cases = len(input_paths)
        execution_mode = str(self.execution_combo.currentData() or "auto")
        run_mode = (
            "parallel"
            if total_cases > 1 and self.task_execution_combo.currentData() == "parallel"
            else "serial"
        )
        max_workers = (
            min(int(self.max_workers_spin.value()), total_cases)
            if run_mode == "parallel"
            else 1
        )
        return ForecastBatchRequest(
            input_paths=tuple(Path(path) for path in input_paths),
            forecast_steps=int(self.forecast_steps_spin.value()),
            model_name=self.model_combo.currentText(),
            execution_mode=execution_mode,
            overwrite_output=bool(self.overwrite_result_check.isChecked()),
            run_mode=run_mode,
            max_workers=max_workers,
        )

    def run_forecast(self) -> None:
        input_text = self.input_path_edit.text().strip()
        if not input_text:
            QMessageBox.critical(self, "预测失败", "请先选择输入数据文件或文件夹")
            self.log_view.append_line("[ERROR] \u8bf7\u5148\u9009\u62e9\u8f93\u5165\u6570\u636e\u6587\u4ef6\u6216\u6587\u4ef6\u5939")
            return
        input_paths = self._parse_input_paths(input_text)
        if not input_paths:
            QMessageBox.critical(self, "\u9884\u6d4b\u5931\u8d25", "\u8bf7\u5148\u9009\u62e9\u6709\u6548\u7684\u8f93\u5165\u6570\u636e\u6587\u4ef6/\u6587\u4ef6\u5939")
            return

        request = self._snapshot_forecast_request(input_paths)
        self._set_busy(True, "\u9884\u6d4b\u8fdb\u5ea6\uff1a0 / 0")
        self._reset_interaction_tools()
        self._forecast_total_cases = len(request.input_paths)

        if request.run_mode == "parallel":
            runner = MainWindow._run_parallel_forecasts

            def task(
                _batch_progress_callback,
                parallel_progress_callback,
            ) -> tuple[Optional[dict], list[tuple[Path, Exception]], list[str]]:
                return runner(request, progress_callback=parallel_progress_callback)
        else:
            runner = MainWindow._run_serial_forecasts
            controller = self.controller

            def task(
                batch_progress_callback,
                _parallel_progress_callback,
            ) -> tuple[Optional[dict], list[tuple[Path, Exception]], list[str]]:
                return runner(
                    request,
                    controller,
                    progress_callback=batch_progress_callback,
                )

        # The closure deliberately captures only immutable request data, a pure-Python
        # controller, and a runner function. It never captures MainWindow or Qt widgets.
        self._run_forecast_task(task)

    @staticmethod
    def _rainfall_is_all_zero(input_path: Path) -> bool:
        rainfall_path = Path(input_path) / RAINFALL_FILENAME
        if not rainfall_path.exists():
            return False
        rainfall = np.load(rainfall_path, mmap_mode="r")
        return bool(np.nanmax(np.abs(rainfall)) <= 0.0)

    def _run_forecast_task(self, task: Callable[..., tuple[Optional[dict], list[tuple[Path, Exception]], list[str]]]) -> None:
        if self._forecast_thread is not None and self._forecast_thread.isRunning():
            QMessageBox.warning(self, "\u9884\u6d4b\u65e0\u6cd5\u542f\u52a8", "\u6b63\u5728\u8fd0\u884c\u4ea7\u751f\u9884\u6d4b\u4efb\u52a1\uff0c\u8bf7\u7a0d\u540e\u7ee7\u7eed")
            return

        thread = QThread(self)
        worker = ForecastWorker(task)
        worker.moveToThread(thread)
        self._forecast_thread = thread
        self._forecast_worker = worker

        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(self._on_forecast_finished)
        worker.failed.connect(self._on_forecast_failed)
        worker.log_line.connect(self._append_forecast_log)
        worker.batch_progress.connect(self._on_forecast_batch_progress)
        worker.parallel_progress.connect(self._on_forecast_parallel_progress)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_forecast_worker)

        self._set_busy(True, "预测进度：0 / 0", indeterminate=False)
        thread.start()

    def _append_forecast_log(self, text: str) -> None:
        self.log_view.append_line(text)

    def _on_forecast_batch_progress(self, case_index: int, total_cases: int, case_name: str, current_step: int, total_steps: int) -> None:
        self._update_batch_progress(case_index, total_cases, case_name, current_step, total_steps)

    def _on_forecast_parallel_progress(self, completed_cases: int, total_cases: int, progress_by_path: dict[str, tuple[int, int]]) -> None:
        self._update_parallel_batch_progress(completed_cases, total_cases, progress_by_path, None)

    def _on_forecast_finished(self, result: tuple[Optional[dict], list[tuple[Path, Exception]], list[str]]) -> None:
        last_result, failures, logs = result
        for line in logs:
            self.log_view.append_line(line)

        if last_result is not None:
            try:
                self.controller.load_forecast_result(Path(last_result["output_path"]))
            except Exception as exc:
                self._set_busy(False, "\u9884\u6d4b\u8fdb\u5ea6\uff1a\u52a0\u8f7d\u7ed3\u679c\u5931\u8d25")
                self.log_view.append_line(f"[ERROR] \u52a0\u8f7d\u9884\u6d4b\u7ed3\u679c\u5931\u8d25: {exc}")
                QMessageBox.critical(self, "\u9884\u6d4b\u901a\u77e5", f"\u52a0\u8f7d\u9884\u6d4b\u7ed3\u679c\u5931\u8d25: {exc}")
                return

        self._finish_batch_forecast(last_result, failures, self._forecast_total_cases)

    def _on_forecast_failed(self, exc: object) -> None:
        self._set_busy(False, "预测进度：失败")
        self.log_view.append_line(f"[ERROR] {exc}")
        QMessageBox.critical(self, "\u9884\u6d4b\u5931\u8d25", str(exc))

    def _clear_forecast_worker(self) -> None:
        self._forecast_thread = None
        self._forecast_worker = None

    @staticmethod
    def _run_serial_forecasts(
        request: ForecastBatchRequest,
        controller: AppController,
        progress_callback: Optional[Callable[[int, int, str, int, int], None]] = None,
    ) -> tuple[Optional[dict], list[tuple[Path, Exception]], list[str]]:
        input_paths = request.input_paths
        forecast_steps = request.forecast_steps
        last_result = None
        failures: list[tuple[Path, Exception]] = []
        logs: list[str] = []
        total_cases = len(input_paths)

        for case_index, input_path in enumerate(input_paths, start=1):
            logs.append(f"\u5f00\u59cb\u9884\u6d4b ({case_index}/{total_cases})\uff1a{input_path}")
            if progress_callback is not None:
                progress_callback(case_index, total_cases, input_path.name, 0, max(forecast_steps, 1))
            try:
                if MainWindow._rainfall_is_all_zero(input_path):
                    logs.append(f"跳过预测 ({case_index}/{total_cases})：{input_path} 的降雨数据全为 0。")
                    if progress_callback is not None:
                        progress_callback(case_index, total_cases, input_path.name, forecast_steps, forecast_steps)
                    continue
            except Exception as exc:
                failures.append((input_path, exc))
                logs.append(f"[ERROR] {input_path}: 检查降雨是否全 0 失败：{exc}")
                if progress_callback is not None:
                    progress_callback(case_index, total_cases, input_path.name, forecast_steps, forecast_steps)
                continue

            def case_progress(current: int, total: int) -> None:
                if progress_callback is not None:
                    progress_callback(case_index, total_cases, input_path.name, current, total)

            try:
                result = controller.run_forecast(
                    input_path=input_path,
                    forecast_steps=forecast_steps,
                    model_name=request.model_name,
                    execution_mode=request.execution_mode,
                    progress_callback=case_progress,
                    overwrite_output=request.overwrite_output,
                )
            except Exception as exc:
                failures.append((input_path, exc))
                logs.append(f"[ERROR] {input_path}: {exc}")
                if progress_callback is not None:
                    progress_callback(case_index, total_cases, input_path.name, forecast_steps, forecast_steps)
                continue
            last_result = result
            logs.append(f"\u9884\u6d4b\u5b8c\u6210 ({case_index}/{total_cases})\uff0c\u7ed3\u679c\u5df2\u4fdd\u5b58\uff1a{result['output_path']}")
            if progress_callback is not None:
                progress_callback(case_index, total_cases, input_path.name, forecast_steps, forecast_steps)

        return last_result, failures, logs

    @staticmethod
    def _run_parallel_forecasts(
        request: ForecastBatchRequest,
        progress_callback: Optional[Callable[[int, int, dict[str, tuple[int, int]]], None]] = None,
    ) -> tuple[Optional[dict], list[tuple[Path, Exception]], list[str]]:
        input_paths = request.input_paths
        forecast_steps = request.forecast_steps
        total_cases = len(input_paths)
        progress_lock = Lock()
        worker_state = local()
        progress_by_path = {str(path): (0, forecast_steps) for path in input_paths}
        last_result = None
        failures: list[tuple[Path, Exception]] = []
        completed_cases = 0
        logs: list[str] = []

        logs.append(
            f"\u5e76\u884c\u9884\u6d4b\u542f\u52a8\uff1a\u4efb\u52a1 {total_cases} "
            f"\u4e2a\uff0c\u6700\u5927\u5e76\u53d1 {request.max_workers}。"
        )
        if progress_callback is not None:
            with progress_lock:
                progress_callback(0, total_cases, dict(progress_by_path))
        runnable_input_paths = []
        for input_path in input_paths:
            if MainWindow._rainfall_is_all_zero(input_path):
                progress_by_path[str(input_path)] = (forecast_steps, forecast_steps)
                logs.append(f"跳过预测：{input_path} 的降雨数据全为 0。")
            else:
                runnable_input_paths.append(input_path)
        if not runnable_input_paths:
            if progress_callback is not None:
                with progress_lock:
                    progress_callback(total_cases, total_cases, dict(progress_by_path))
            return last_result, failures, logs

        def run_one(input_path: Path) -> dict:
            controller = getattr(worker_state, "controller", None)
            if controller is None:
                controller = _new_app_controller()
                controller.set_model_by_name(request.model_name)
                controller.engine.set_execution_mode(request.execution_mode)
                worker_state.controller = controller

            def case_progress(current: int, total: int) -> None:
                with progress_lock:
                    progress_by_path[str(input_path)] = (current, total)

            return controller.run_forecast(
                input_path=input_path,
                forecast_steps=forecast_steps,
                model_name=None,
                execution_mode=request.execution_mode,
                progress_callback=case_progress,
                overwrite_output=request.overwrite_output,
            )

        with ThreadPoolExecutor(max_workers=request.max_workers) as executor:
            future_to_path = {}
            for case_index, input_path in enumerate(runnable_input_paths, start=1):
                logs.append(f"\u63d0\u4ea4\u9884\u6d4b\u4efb\u52a1 ({case_index}/{total_cases})\uff1a{input_path}")
                future_to_path[executor.submit(run_one, input_path)] = input_path

            pending = set(future_to_path)
            while pending:
                done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                if progress_callback is not None:
                    with progress_lock:
                        progress_callback(completed_cases, total_cases, dict(progress_by_path))
                for future in done:
                    input_path = future_to_path[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        failures.append((input_path, exc))
                        logs.append(f"[ERROR] {input_path}: {exc}")
                    else:
                        last_result = result
                        with progress_lock:
                            progress_by_path[str(input_path)] = (forecast_steps, forecast_steps)
                        logs.append(f"\u9884\u6d4b\u5b8c\u6210\uff1a{input_path}\uff0c\u7ed3\u679c\u5df2\u4fdd\u5b58\uff1a{result['output_path']}")
                    completed_cases += 1
                    if progress_callback is not None:
                        with progress_lock:
                            progress_callback(completed_cases, total_cases, dict(progress_by_path))

        if progress_callback is not None:
            with progress_lock:
                progress_callback(total_cases, total_cases, dict(progress_by_path))

        return last_result, failures, logs

    def _finish_batch_forecast(self, last_result: Optional[dict], failures: list[tuple[Path, Exception]], total_cases: int) -> None:
        if last_result is None:
            if not failures:
                QMessageBox.information(self, "预测已跳过", "所有输入流域的降雨数据均为 0，已跳过计算。")
                self._set_busy(False, "预测进度：已跳过")
                return
            detail = ""
            if failures:
                first_path, first_exc = failures[0]
                detail = f"\n\n首个失败目录：{first_path}\n失败原因：{first_exc}"
            QMessageBox.critical(self, "预测失败", f"所有输入文件夹均预测失败。{detail}")
            self._set_busy(False, "预测进度：失败")
            return

        self._suppress_step_auto_display = True
        self.display_step_spin.setRange(1, last_result["forecast_steps"])
        self.display_step_spin.setValue(1)
        self._suppress_step_auto_display = False
        self._update_global_ranges()
        self.show_selected_step()
        self._auto_export_geotiffs_if_requested()
        if failures:
            QMessageBox.warning(self, "部分预测失败", f"成功 {total_cases - len(failures)} 个，失败 {len(failures)} 个。详情见日志。")
            self._set_busy(False, "预测进度：部分完成")
        else:
            self._set_busy(False, "预测进度：已完成")

    def _set_progress_determinate(self) -> None:
        if self.progress_bar.minimum() != 0 or self.progress_bar.maximum() != 100:
            self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(True)

    def _update_progress(self, current_step: int, total_steps: int) -> None:
        self._set_progress_determinate()
        total = max(total_steps, 1)
        current = min(max(current_step, 0), total)
        percent = int(current * 100 / total)
        self.progress_bar.setValue(percent)
        self.progress_label.setText(f"预测进度：{current} / {total_steps}（{percent}%）")
        QApplication.processEvents()

    def _update_batch_progress(self, case_index: int, total_cases: int, case_name: str, current_step: int, total_steps: int) -> None:
        self._set_progress_determinate()
        total = max(total_steps, 1)
        current = min(max(current_step, 0), total)
        overall_total = max(total_cases, 1) * total
        overall_current = (max(case_index, 1) - 1) * total + current
        percent = int(overall_current * 100 / max(overall_total, 1))
        self.progress_bar.setValue(percent)
        if total_cases <= 1:
            self.progress_label.setText(f"预测进度：{current}/{total_steps}（{percent}%）")
        else:
            self.progress_label.setText(
                f"预测进度：任务 {case_index}/{total_cases}（{case_name}），当前 {current}/{total_steps}，总体 {overall_current}/{overall_total}（{percent}%）"
            )
        QApplication.processEvents()

    def _update_parallel_batch_progress(
        self,
        completed_cases: int,
        total_cases: int,
        progress_by_path: dict[str, tuple[int, int]],
        progress_lock: Optional[Lock] = None,
    ) -> None:
        if progress_lock is not None:
            with progress_lock:
                progress_items = list(progress_by_path.items())
        else:
            progress_items = list(progress_by_path.items())
        total_steps = sum(max(total, 1) for _, (_, total) in progress_items)
        current_steps = sum(min(current, max(total, 1)) for _, (current, total) in progress_items)
        percent = int(current_steps * 100 / max(total_steps, 1))
        running = max(total_cases - completed_cases, 0)
        self._set_progress_determinate()
        self.progress_bar.setValue(percent)
        self.progress_label.setText(
            f"预测进度：并行任务 {completed_cases}/{total_cases} 完成，运行中 {running}，总体 {current_steps}/{total_steps}（{percent}%）"
        )
        QApplication.processEvents()


# The mechanically moved method bodies historically referenced MainWindow.
# Keep that internal name without importing the concrete window and creating a cycle.
MainWindow = ForecastExecutionMixin

__all__ = ["ForecastExecutionMixin"]
