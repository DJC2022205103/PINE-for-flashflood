"""Data-preparation actions mixed into :class:`ui.main_window.MainWindow`."""

from datetime import timezone

from PyQt5.QtCore import QThread

from app_runtime.paths import EXAMPLES_DIR
from core.static_prepare import read_existing_static_context
from ui.dialogs import StaticDataManagerDialog
from ui.i18n import MessageBox as QMessageBox, tr
from ui.task_runner import DataPrepareWorker


class DataPreparationMixin:
    """Behavior-only mixin; state remains owned by MainWindow."""

    def _update_rain_prepare_mode(self, *args) -> None:
        mode = self.prepare_rain_method_combo.currentData()
        self.rain_params_stack.setCurrentIndex(0 if mode == "list" else 1)
        self.prepare_rain_list_edit.setEnabled(mode == "list")
        if mode in ("online", "stage4"):
            self._sync_rain_window()

    def _selected_coordinate_mode(self) -> str:
        return str(self.prepare_coordinate_mode_combo.currentData() or "outlet")

    def _update_coordinate_mode_labels(self, *args) -> None:
        if self._selected_coordinate_mode() == "center":
            self.prepare_lon_label.setText("流域中心经度")
            self.prepare_lat_label.setText("流域中心纬度")
            self.prepare_window_alignment_combo.setEnabled(False)
        else:
            self.prepare_lon_label.setText("流域出口经度")
            self.prepare_lat_label.setText("流域出口纬度")
            self.prepare_window_alignment_combo.setEnabled(True)

    @staticmethod
    def _parse_dms(degrees_text: str, minutes_text: str, seconds_text: str, label: str) -> float:
        degrees_text = degrees_text.strip()
        minutes_text = minutes_text.strip()
        seconds_text = seconds_text.strip()
        if not degrees_text:
            raise ValueError(f"请输入{label}度。")

        try:
            degrees = float(degrees_text)
            minutes = float(minutes_text) if minutes_text else 0.0
            seconds = float(seconds_text) if seconds_text else 0.0
        except ValueError as exc:
            raise ValueError(f"{label}经纬度格式不正确。") from exc

        sign = -1.0 if degrees < 0 else 1.0
        value = abs(degrees) + abs(minutes) / 60.0 + abs(seconds) / 3600.0
        return sign * value

    def _read_prepare_lonlat(self) -> tuple[str, float, float]:
        basin_name = self.prepare_basin_name_edit.text().strip()
        lon = self._parse_dms(
            self.prepare_lon_deg_edit.text(),
            self.prepare_lon_min_edit.text(),
            self.prepare_lon_sec_edit.text(),
            "经度",
        )
        lat = self._parse_dms(
            self.prepare_lat_deg_edit.text(),
            self.prepare_lat_min_edit.text(),
            self.prepare_lat_sec_edit.text(),
            "纬度",
        )
        if not (-180.0 <= lon <= 180.0):
            raise ValueError("经度必须在 -180 到 180 之间。")
        if not (-90.0 <= lat <= 90.0):
            raise ValueError("纬度必须在 -90 到 90 之间。")
        return basin_name, lon, lat

    def _selected_prepare_precision(self) -> str:
        return str(self.prepare_precision_combo.currentData() or "fp32")

    def _run_prepare_task(self, progress_text: str, task, success_handler, completed_text: str) -> None:
        if self._prepare_thread is not None and self._prepare_thread.isRunning():
            QMessageBox.warning(self, "数据准备中", "当前已有数据生成任务正在运行。")
            return

        self._prepare_success_handler = success_handler
        thread = QThread(self)
        worker = DataPrepareWorker(task, report_progress=True)
        self._prepare_completed_text = completed_text
        worker.progress.connect(self._on_prepare_progress)
        worker.moveToThread(thread)
        self._prepare_thread = thread
        self._prepare_worker = worker

        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(self._on_prepare_finished)
        worker.failed.connect(self._on_prepare_failed)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_prepare_worker)

        self._set_busy(True, progress_text)
        thread.start()

    def _on_prepare_progress(self, percent, stage):
        self.progress_bar.setFormat("%p%  " + tr(stage))
        self.progress_bar.setValue(percent)

    def _on_prepare_finished(self, result: object) -> None:
        success_handler = self._prepare_success_handler
        self._prepare_success_handler = None
        self.progress_bar.setFormat("%p%")
        self._set_busy(False, self._prepare_completed_text)
        if success_handler is not None:
            success_handler(result)

    def _on_prepare_failed(self, exc: object) -> None:
        from app_runtime.logging import get_app_logger
        get_app_logger().error("Data preparation failed: %s", exc)
        self.progress_bar.setFormat("%p%")
        self._prepare_success_handler = None
        self._set_busy(False, "数据准备失败")
        QMessageBox.critical(self, "数据准备失败", str(exc))
        self.log_view.append_line(f"[ERROR] {exc}")

    def _clear_prepare_worker(self) -> None:
        self._prepare_thread = None
        self._prepare_worker = None

    def _prepare_lonlat_fields_are_empty(self) -> bool:
        edits = (
            self.prepare_lon_deg_edit,
            self.prepare_lon_min_edit,
            self.prepare_lon_sec_edit,
            self.prepare_lat_deg_edit,
            self.prepare_lat_min_edit,
            self.prepare_lat_sec_edit,
        )
        return all(not edit.text().strip() for edit in edits)

    def _read_prepare_basin_name(self) -> str:
        basin_name = self.prepare_basin_name_edit.text().strip()
        if not basin_name:
            raise ValueError("请输入流域名称。")
        return basin_name

    def _read_existing_basin_context(
        self,
        basin_name: str,
        *,
        require_static: bool = True,
    ) -> dict:
        return read_existing_static_context(
            basin_name,
            output_root=EXAMPLES_DIR,
            require_static=require_static,
        )

    def _read_existing_basin_lonlat(self, basin_name: str) -> tuple[float, float]:
        context = self._read_existing_basin_context(basin_name)
        return float(context["lon"]), float(context["lat"])

    def prepare_static_dataset(self) -> None:
        try:
            reuse_existing = self._prepare_lonlat_fields_are_empty()
            if reuse_existing:
                basin_name = self._read_prepare_basin_name()
                existing = self._read_existing_basin_context(
                    basin_name,
                    require_static=False,
                )
                lon = float(existing["lon"])
                lat = float(existing["lat"])
                coordinate_mode = str(existing["coordinate_mode"])
                window_alignment = str(existing["window_alignment"])
            else:
                basin_name, lon, lat = self._read_prepare_lonlat()
                coordinate_mode = self._selected_coordinate_mode()
                window_alignment = str(self.prepare_window_alignment_combo.currentData() or "center")
        except Exception as exc:
            QMessageBox.critical(self, "数据准备失败", str(exc))
            return

        precision = self._selected_prepare_precision()
        dem_source = self.static_source.currentData()
        controller = self.controller

        def run_task(progress) -> dict:
            return controller.prepare_static_dataset(
                basin_name,
                lon,
                lat,
                precision,
                coordinate_mode,
                window_alignment,
                dem_source=dem_source,
                progress=progress,
            )

        def on_success(result: dict) -> None:
            if reuse_existing:
                self.log_view.append_line(
                    f"已复用流域原有经纬度：lon={lon:.6f}, lat={lat:.6f}，"
                    f"坐标类型={coordinate_mode}，窗口位置={window_alignment}"
                )
            self.log_view.append_line(f"已生成静态数据：{result['static_path']}")
            self.input_path_edit.setText(str(result["output_dir"]))
            QMessageBox.information(self, "数据准备完成", f"已生成静态数据：\n{result['static_path']}")

        self._run_prepare_task("正在生成静态数据...", run_task, on_success, "下垫面已完成")

    def open_static_data_manager(self) -> None:
        dialog = StaticDataManagerDialog(self)
        dialog.exec_()

    def prepare_rainfall_dataset(self) -> None:
        try:
            update_existing_basin = self._prepare_lonlat_fields_are_empty()
            if update_existing_basin:
                basin_name = self._read_prepare_basin_name()
                lon, lat = self._read_existing_basin_lonlat(basin_name)
            else:
                basin_name, lon, lat = self._read_prepare_lonlat()
            mode = self.prepare_rain_method_combo.currentData()
            precision = self._selected_prepare_precision()
            rainfall_text = self.prepare_rain_list_edit.text()
            coordinate_mode = self._selected_coordinate_mode()
            if mode in ("online", "stage4"):
                start = self.rain_start.dateTime().toUTC().toPyDateTime().replace(tzinfo=timezone.utc)
                end = self.rain_end.dateTime().toUTC().toPyDateTime().replace(tzinfo=timezone.utc)
        except Exception as exc:
            QMessageBox.critical(self, "数据准备失败", str(exc))
            return

        def run_task(progress) -> dict:
            if mode == "stage4":
                from core.rainfall_prepare import stage4_rainfall
                return stage4_rainfall(basin_name, lon, lat, start, end, precision, progress=progress)
            if mode == "list":
                return self.controller.prepare_rainfall_from_list(
                    basin_name,
                    rainfall_text,
                    precision,
                    progress=progress,
                )
            from core.rainfall_prepare import online_rainfall
            return online_rainfall(basin_name, lon, lat, start, end, precision, progress=progress,
                                  coordinate_mode=coordinate_mode)

        def on_success(result: dict) -> None:
            self.log_view.append_line(f"已生成降雨数据：{result['rainfall_path']}")
            self.input_path_edit.setText(str(result["output_dir"]))
            QMessageBox.information(self, "数据准备完成", f"已生成降雨数据：\n{result['rainfall_path']}")

        self._run_prepare_task("正在生成降雨数据...", run_task, on_success, "降雨数据已完成")

__all__ = ["DataPreparationMixin"]
