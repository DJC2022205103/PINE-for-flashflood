"""Forecast-result display, point queries, and section-analysis mixin."""

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt

from app_runtime.paths import (
    CROSS_SECTIONS_DIR,
    OUTPUT_DIR,
    POINTS_DIR,
)
from ui.components import PointHydrographDialog, SectionDialog, SectionFlowProcessDialog
from ui.i18n import (
    FileDialog as QFileDialog,
    InputDialog as QInputDialog,
    MessageBox as QMessageBox,
    tr,
)
from core.geospatial import NO_GRID
from core.result_repository import NO_RAIN
from ui.image_export_dialog import ImageExportDialog


class ResultInteractionMixin:
    """Behavior-only mixin; state remains owned by MainWindow."""

    def _auto_export_geotiffs_if_requested(self) -> None:
        if not self.auto_export_geotiff_check.isChecked():
            return
        if self.controller.last_forecast_path is None or self.controller.last_grid_meta is None:
            return
        output_dir = Path(self.controller.last_forecast_path).parent / "geotif"
        try:
            if self.overwrite_result_check.isChecked() and output_dir.exists():
                shutil.rmtree(output_dir)
            result = self.controller.export_last_forecast_geotiffs(output_dir)
        except Exception as exc:
            QMessageBox.warning(self, "GeoTIFF 保存失败", str(exc))
            self.log_view.append_line(f"[ERROR] {exc}")
        else:
            self.log_view.append_line(f"已保存 GeoTIFF 结果：{result['output_dir']}，共 {result['file_count']} 张")
            QMessageBox.information(
                self,
                "GeoTIFF 保存完成",
                f"已保存 {result['file_count']} 张 GeoTIFF：\n{result['output_dir']}",
            )

    def import_forecast_result(self) -> None:
        result_file, _ = QFileDialog.getOpenFileName(
            self,
            "导入已有预测结果",
            str(OUTPUT_DIR),
            "预测结果 (*.npy);;所有文件 (*)",
        )
        if not result_file:
            return

        self._set_busy(True, "正在导入已有结果...")
        self._reset_interaction_tools()
        try:
            result = self.controller.load_forecast_result(Path(result_file))
        except Exception as exc:
            QMessageBox.critical(self, "导入结果失败", str(exc))
            self.log_view.append_line(f"[ERROR] {exc}")
            self._set_busy(False, "预测进度：导入失败")
            return

        self._suppress_step_auto_display = True
        self.display_step_spin.setRange(1, result["forecast_steps"])
        self.display_step_spin.setValue(1)
        self._suppress_step_auto_display = False
        self._update_global_ranges()
        self.log_view.append_line(f"已导入预测结果：{result['output_path']}")
        if self.controller.last_static is None:
            self.log_view.append_line("此结果缺少匹配的双填洼地形。请重新生成静态数据并预测后查看断面。")
        self.show_selected_step()
        self._set_busy(False, "预测进度：已导入")
        warnings = []
        if not result["has_spatial_grid"]:
            warnings.append(tr(NO_GRID))
            for edit in (self.point_lon_edit, self.point_lat_edit, self.section_start_lon_edit,
                         self.section_start_lat_edit, self.section_end_lon_edit, self.section_end_lat_edit):
                edit.clear()
        if not result["has_verified_rainfall"]:
            warnings.append(tr(NO_RAIN))
        if warnings:
            QMessageBox.information(self, "结果数据提示", "\n".join(warnings))

    def open_image_export_dialog(self) -> None:
        dialog = ImageExportDialog(self.controller, self)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self._image_export_dialog = dialog

    def show_selected_step(self) -> None:
        try:
            self._current_step_index = self.display_step_spin.value()
            result = self.controller.get_forecast_frame(self._current_step_index)
        except Exception as exc:
            QMessageBox.critical(self, "显示失败", str(exc))
            self.log_view.append_line(f"[ERROR] {exc}")
            return

        frame = result.pop("frame")
        self._current_frame = frame
        velocity = (frame[1] ** 2 + frame[2] ** 2) ** 0.5
        self._render_frame(frame[0], velocity)
        self._apply_result_overlays()
        self.max_depth_label.setText(f"最大水深：{result['depth_max']:.4f} m")
        self.max_velocity_label.setText(f"最大流速：{result['velocity_max']:.4f} m/s")
        self.log_view.append_line(f"已显示第 {result['step_index']} 帧结果。")

    def _apply_result_overlays(self) -> None:
        boundary_segments = self.controller.get_basin_boundary_segments()
        self.depth_viewer.set_basin_boundary_segments(boundary_segments)
        self.velocity_viewer.set_basin_boundary_segments(boundary_segments)

        marker = self.controller.get_result_center_marker()
        if marker is None:
            self.depth_viewer.set_result_center_marker(None)
            self.velocity_viewer.set_result_center_marker(None)
            return
        point = marker["point"]
        label = marker["label"]
        self.depth_viewer.set_result_center_marker(point, label)
        self.velocity_viewer.set_result_center_marker(point, label)

    def toggle_point_query_mode(self) -> None:
        if self.point_query_btn.isChecked():
            self.section_btn.setChecked(False)
            self._tool_mode = "point"
            self._section_points = []
            self.pick_info_label.setText("点击模式：点值查询")
            if self._selected_point is None:
                self.depth_viewer.clear_overlays()
                self.velocity_viewer.clear_overlays()
        else:
            self._tool_mode = "none"
            self.pick_info_label.setText("鼠标位置：-")

    def toggle_section_mode(self) -> None:
        if self.section_btn.isChecked():
            self.point_query_btn.setChecked(False)
            self._tool_mode = "section"
            self._section_points = []
            self.pick_info_label.setText("点击模式：断面绘制，请依次点击两个点")
            self.depth_viewer.clear_overlays()
            self.velocity_viewer.clear_overlays()
        else:
            self._tool_mode = "none"
            self._section_points = []
            self.pick_info_label.setText("鼠标位置：-")
            self.depth_viewer.clear_overlays()
            self.velocity_viewer.clear_overlays()

    def _read_point_lonlat_inputs(self) -> tuple[float, float]:
        try:
            lon = float(self.point_lon_edit.text().strip())
            lat = float(self.point_lat_edit.text().strip())
        except ValueError as exc:
            raise ValueError("请输入有效的点位经纬度。") from exc
        return lon, lat

    def _fill_point_lonlat_inputs(self, values: dict) -> None:
        if "lon" not in values or "lat" not in values:
            return
        self.point_lon_edit.setText(f"{float(values['lon']):.8f}")
        self.point_lat_edit.setText(f"{float(values['lat']):.8f}")

    def _set_selected_point(self, x: int, y: int, values=None) -> dict:
        if values is None:
            values = self.controller.get_point_values(self._current_step_index, x, y)
        self._selected_point = (int(x), int(y))
        self.depth_viewer.set_point_marker(self._selected_point)
        self.velocity_viewer.set_point_marker(self._selected_point)
        self._fill_point_lonlat_inputs(values)
        return values

    def query_point_from_lonlat(self) -> None:
        if self._current_frame is None:
            QMessageBox.warning(self, "查询点值失败", "当前没有可用预测结果，请先执行预测。")
            return
        try:
            lon, lat = self._read_point_lonlat_inputs()
            values = self.controller.get_point_values_by_lonlat(self._current_step_index, lon, lat)
        except Exception as exc:
            QMessageBox.critical(self, "查询点值失败", str(exc))
            self.log_view.append_line(f"[ERROR] {exc}")
            return
        self._set_selected_point(values["x"], values["y"], values)
        self._append_point_query_result(values)

    def _append_point_query_result(self, values: dict) -> None:
        x = int(values["x"])
        y = int(values["y"])
        dem_text = "" if values["dem"] is None else f"，DEM={values['dem']:.4f}"
        self.log_view.append_line(
            f"点位 ({x}, {y})：水深={values['depth']:.4f} m，流速={values['velocity']:.4f} m/s，u={values['u']:.4f}，v={values['v']:.4f}{dem_text}"
        )
        lonlat_text = ""
        if "lon" in values and "lat" in values:
            lonlat_text = f"，经纬度=({values['lon']:.6f}, {values['lat']:.6f})"
            self.log_view.append_line(f"点位坐标：像元=({x}, {y})，经纬度=({values['lon']:.6f}, {values['lat']:.6f})")
        self.pick_info_label.setText(
            f"点位查询：水深 {values['depth']:.4f} m，流速 {values['velocity']:.4f} m/s{lonlat_text}"
        )

    def show_point_hydrograph(self) -> None:
        if self._selected_point is None:
            QMessageBox.warning(self, "绘制过程线失败", "请先查询或选择一个点位。")
            return
        try:
            profile = self.controller.get_point_hydrograph(*self._selected_point)
        except Exception as exc:
            QMessageBox.critical(self, "绘制过程线失败", str(exc))
            self.log_view.append_line(f"[ERROR] {exc}")
            return
        dialog = PointHydrographDialog(self)
        dialog.set_profile(profile)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self._point_dialog = dialog

    def save_point_definition(self) -> None:
        try:
            lon, lat = self._read_point_lonlat_inputs()
        except Exception as exc:
            QMessageBox.critical(self, "保存点位失败", str(exc))
            return

        POINTS_DIR.mkdir(parents=True, exist_ok=True)
        default_name = f"point_{datetime.now():%Y%m%d_%H%M%S}.json"
        point_name, ok = QInputDialog.getText(
            self,
            "保存点位",
            "请输入点位名称：",
            text=Path(default_name).stem,
        )
        if not ok:
            return
        point_name = point_name.strip()
        if not point_name:
            QMessageBox.warning(self, "保存点位失败", "点位名称不能为空。")
            return
        for char in '<>:"/\\|?*':
            point_name = point_name.replace(char, "_")
        target_path = POINTS_DIR / point_name
        if target_path.suffix.lower() != ".json":
            target_path = target_path.with_suffix(".json")
        if target_path.exists():
            reply = QMessageBox.question(
                self,
                "覆盖点位",
                f"点位“{target_path.stem}”已存在，是否覆盖？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        payload = {
            "schema": "flash_flood_point_v1",
            "point": {"lon": lon, "lat": lat},
        }
        if self._selected_point is not None:
            payload["pixel"] = {"x": int(self._selected_point[0]), "y": int(self._selected_point[1])}
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.log_view.append_line(f"已保存点位：{target_path}")

    def open_point_definition(self) -> None:
        POINTS_DIR.mkdir(parents=True, exist_ok=True)
        source, _ = QFileDialog.getOpenFileName(
            self,
            "导入点位",
            str(POINTS_DIR),
            "JSON 文件 (*.json)",
        )
        if not source:
            return
        try:
            payload = json.loads(Path(source).read_text(encoding="utf-8"))
            point = payload["point"]
            lon = float(point["lon"])
            lat = float(point["lat"])
        except Exception as exc:
            QMessageBox.critical(self, "导入点位失败", f"点位文件格式不正确：{exc}")
            return

        self.point_lon_edit.setText(f"{lon:.8f}")
        self.point_lat_edit.setText(f"{lat:.8f}")
        self.log_view.append_line(f"已导入点位：{source}")
        if self._current_frame is not None:
            self.query_point_from_lonlat()

    def _read_section_lonlat_inputs(self) -> tuple[float, float, float, float]:
        try:
            start_lon = float(self.section_start_lon_edit.text().strip())
            start_lat = float(self.section_start_lat_edit.text().strip())
            end_lon = float(self.section_end_lon_edit.text().strip())
            end_lat = float(self.section_end_lat_edit.text().strip())
        except ValueError as exc:
            raise ValueError("请输入有效的断面起点和终点经纬度。") from exc
        return start_lon, start_lat, end_lon, end_lat

    def draw_section_from_lonlat(self) -> None:
        if self._current_frame is None:
            QMessageBox.warning(self, "绘制断面失败", "当前没有可用预测结果，请先执行预测。")
            return
        try:
            start_lon, start_lat, end_lon, end_lat = self._read_section_lonlat_inputs()
            profile = self.controller.build_section_profile_by_lonlat(
                self._current_step_index,
                start_lon,
                start_lat,
                end_lon,
                end_lat,
            )
        except Exception as exc:
            QMessageBox.critical(self, "绘制断面失败", str(exc))
            self.log_view.append_line(f"[ERROR] {exc}")
            return

        start_point = tuple(profile["start"])
        end_point = tuple(profile["end"])
        self._current_section_points = (start_point, end_point)
        self.depth_viewer.set_line_marker(start_point, end_point)
        self.velocity_viewer.set_line_marker(start_point, end_point)
        self._show_section_dialog(profile)
        self._fill_section_lonlat_inputs(profile)
        self.pick_info_label.setText(f"断面绘制：起点 {start_point}，终点 {end_point}")
        self.log_view.append_line(
            f"经纬度断面：({start_lon:.6f}, {start_lat:.6f}) -> ({end_lon:.6f}, {end_lat:.6f})"
        )

    def save_section_definition(self) -> None:
        try:
            start_lon, start_lat, end_lon, end_lat = self._read_section_lonlat_inputs()
        except Exception as exc:
            QMessageBox.critical(self, "保存断面失败", str(exc))
            return

        CROSS_SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
        default_name = f"section_{datetime.now():%Y%m%d_%H%M%S}.json"
        section_name, ok = QInputDialog.getText(
            self,
            "保存断面",
            "请输入断面名称：",
            text=Path(default_name).stem,
        )
        if not ok:
            return
        section_name = section_name.strip()
        if not section_name:
            QMessageBox.warning(self, "保存断面失败", "断面名称不能为空。")
            return

        for char in '<>:"/\\|?*':
            section_name = section_name.replace(char, "_")
        target_path = CROSS_SECTIONS_DIR / section_name
        if target_path.suffix.lower() != ".json":
            target_path = target_path.with_suffix(".json")
        if target_path.exists():
            reply = QMessageBox.question(
                self,
                "覆盖断面",
                f"断面“{target_path.stem}”已存在，是否覆盖？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        payload = {
            "schema": "flash_flood_cross_section_v1",
            "start": {"lon": start_lon, "lat": start_lat},
            "end": {"lon": end_lon, "lat": end_lat},
        }
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.log_view.append_line(f"已保存断面：{target_path}")

    def show_section_flow_process(self) -> None:
        if self._current_section_points is None:
            try:
                start_lon, start_lat, end_lon, end_lat = self._read_section_lonlat_inputs()
                profile = self.controller.build_section_profile_by_lonlat(
                    self._current_step_index,
                    start_lon,
                    start_lat,
                    end_lon,
                    end_lat,
                )
                self._current_section_points = (tuple(profile["start"]), tuple(profile["end"]))
            except Exception:
                QMessageBox.warning(self, "绘制断面流量过程失败", "请先绘制、按经纬度绘制或导入一个断面。")
                return

        try:
            start_point, end_point = self._current_section_points
            profile = self.controller.get_section_flow_hydrograph(start_point, end_point)
        except Exception as exc:
            QMessageBox.critical(self, "绘制断面流量过程失败", str(exc))
            self.log_view.append_line(f"[ERROR] {exc}")
            return

        dialog = SectionFlowProcessDialog(self)
        dialog.set_profile(profile)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self._section_flow_dialog = dialog

    def open_section_definition(self) -> None:
        CROSS_SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
        source, _ = QFileDialog.getOpenFileName(
            self,
            "打开断面",
            str(CROSS_SECTIONS_DIR),
            "JSON 文件 (*.json)",
        )
        if not source:
            return
        try:
            payload = json.loads(Path(source).read_text(encoding="utf-8"))
            start = payload["start"]
            end = payload["end"]
            start_lon = float(start["lon"])
            start_lat = float(start["lat"])
            end_lon = float(end["lon"])
            end_lat = float(end["lat"])
        except Exception as exc:
            QMessageBox.critical(self, "打开断面失败", f"断面文件格式不正确：{exc}")
            return

        self.section_start_lon_edit.setText(f"{start_lon:.8f}")
        self.section_start_lat_edit.setText(f"{start_lat:.8f}")
        self.section_end_lon_edit.setText(f"{end_lon:.8f}")
        self.section_end_lat_edit.setText(f"{end_lat:.8f}")
        self.log_view.append_line(f"已打开断面：{source}")
        if self._current_frame is not None:
            self.draw_section_from_lonlat()

    def handle_image_click(self, x: int, y: int) -> None:
        if self._current_frame is None:
            self.log_view.append_line("当前没有可展示的预测结果。")
            return

        if self._tool_mode == "point":
            values = self.controller.get_point_values(self._current_step_index, x, y)
            self._set_selected_point(x, y, values)
            self._append_point_query_result(values)
            return

        if self._tool_mode == "section":
            self._section_points.append((x, y))
            if len(self._section_points) == 1:
                self.depth_viewer.set_line_marker(self._section_points[0], None)
                self.velocity_viewer.set_line_marker(self._section_points[0], None)
                self.log_view.append_line(f"断面起点：{self._format_point_log_text(x, y)}")
                self.pick_info_label.setText(f"断面绘制：已选第一个点 {self._section_points[0]}，请点击第二个点")
                return

            start_point, end_point = self._section_points[0], self._section_points[1]
            self._current_section_points = (start_point, end_point)
            self.depth_viewer.set_line_marker(start_point, end_point)
            self.velocity_viewer.set_line_marker(start_point, end_point)
            profile = self.controller.build_section_profile(self._current_step_index, start_point, end_point)
            self._show_section_dialog(profile)
            self._fill_section_lonlat_inputs(profile)
            self.log_view.append_line(f"断面终点：{self._format_point_log_text(end_point[0], end_point[1])}")
            self.pick_info_label.setText(f"断面绘制：起点 {start_point}，终点 {end_point}")
            self._section_points = []
            self.section_btn.setChecked(False)
            self._tool_mode = "none"
            return

    def handle_image_hover(self, x, y) -> None:
        if self._current_frame is None:
            return
        if x is None or y is None:
            if self._tool_mode == "point":
                self.pick_info_label.setText("点击模式：点值查询")
            elif self._tool_mode == "section":
                self.pick_info_label.setText("点击模式：断面绘制，请依次点击两个点")
            else:
                self.pick_info_label.setText("鼠标位置：-")
            return
        coord_text = self._format_pixel_coordinate_text(x, y)
        if coord_text:
            self.pick_info_label.setText(f"鼠标位置：{coord_text}")

    def _format_pixel_coordinate_text(self, x: int, y: int) -> str:
        values = self.controller.get_pixel_coordinates(x, y)
        if "lon" not in values or "lat" not in values:
            return f"x={x}, y={y}"
        return (
            f"经纬度=({values['lon']:.6f}, {values['lat']:.6f})"
        )

    def _format_point_log_text(self, x: int, y: int) -> str:
        values = self.controller.get_pixel_coordinates(x, y)
        if "lon" not in values or "lat" not in values:
            return f"像元=({x}, {y})"
        return (
            f"像元=({x}, {y})，经纬度=({values['lon']:.6f}, {values['lat']:.6f})，"
            f"投影坐标=({values['projected_x']:.2f}, {values['projected_y']:.2f})，"
            f"坐标系={values['projected_crs']}"
        )

    def _show_section_dialog(self, profile: dict) -> None:
        dialog = SectionDialog(
            self,
            initial_mode=self._section_display_mode,
            mode_changed_callback=self._set_section_display_mode,
        )
        dialog.set_profile(profile)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self._section_dialog = dialog
        self.log_view.append_line(
            f"已生成断面：起点 {profile['start']}，终点 {profile['end']}，采样点数 {len(profile['distance'])}"
        )

    def _set_section_display_mode(self, mode: str) -> None:
        self._section_display_mode = "true" if mode == "true" else "balanced"

    def _apply_section_display_mode(self, mode: str) -> None:
        self._set_section_display_mode(mode)
        if self._section_dialog is not None:
            self._section_dialog.set_display_mode(self._section_display_mode)

    def _handle_section_display_shortcut(self, key: int) -> bool:
        if key not in (Qt.Key_T, Qt.Key_S):
            return False
        now = time.monotonic()
        if self._last_section_shortcut_key == key and now - self._last_section_shortcut_time <= 0.8:
            self._last_section_shortcut_key = None
            self._last_section_shortcut_time = 0.0
            self._apply_section_display_mode("true" if key == Qt.Key_T else "balanced")
            return True
        self._last_section_shortcut_key = key
        self._last_section_shortcut_time = now
        return True

    def _fill_section_lonlat_inputs(self, profile: dict) -> None:
        if "start_lonlat" in profile and "end_lonlat" in profile:
            start_lon, start_lat = profile["start_lonlat"]
            end_lon, end_lat = profile["end_lonlat"]
        elif "lon" in profile and "lat" in profile:
            start_lon = float(profile["lon"][0])
            start_lat = float(profile["lat"][0])
            end_lon = float(profile["lon"][-1])
            end_lat = float(profile["lat"][-1])
        else:
            return

        self.section_start_lon_edit.setText(f"{float(start_lon):.8f}")
        self.section_start_lat_edit.setText(f"{float(start_lat):.8f}")
        self.section_end_lon_edit.setText(f"{float(end_lon):.8f}")
        self.section_end_lat_edit.setText(f"{float(end_lat):.8f}")

    def _refresh_current_frame_view(self) -> None:
        if self._current_frame is None:
            return
        velocity = (self._current_frame[1] ** 2 + self._current_frame[2] ** 2) ** 0.5
        self._render_frame(self._current_frame[0], velocity)

    def _render_frame(self, depth, velocity) -> None:
        mode = self.color_mode_combo.currentData()
        coverage_percent = self._color_coverage_percent()
        self.depth_viewer.set_robust_coverage_percent(coverage_percent)
        self.velocity_viewer.set_robust_coverage_percent(coverage_percent)
        if mode == "global" and self._global_ranges is not None:
            if self._global_ranges_coverage_percent != coverage_percent:
                self._update_global_ranges()
            self.depth_viewer.set_array(
                depth,
                "m",
                self._global_ranges["depth_render_min"],
                self._global_ranges["depth_render_max"],
            )
            self.velocity_viewer.set_array(
                velocity,
                "m/s",
                self._global_ranges["velocity_render_min"],
                self._global_ranges["velocity_render_max"],
            )
        else:
            self.depth_viewer.set_array(depth, "m")
            self.velocity_viewer.set_array(velocity, "m/s")

    def _color_coverage_percent(self) -> float:
        return float(self.color_coverage_spin.value())

    def _update_global_ranges(self) -> None:
        coverage_percent = self._color_coverage_percent()
        self._global_ranges = self.controller.get_forecast_global_ranges(coverage_percent)
        self._global_ranges_coverage_percent = coverage_percent

    def _on_color_coverage_changed(self, value: float) -> None:
        if self.depth_viewer.is_manual_scale_enabled() or self.velocity_viewer.is_manual_scale_enabled():
            return
        if self._current_frame is None:
            return
        if self.color_mode_combo.currentData() == "global":
            self._update_global_ranges()
        self._refresh_current_frame_view()

    def _on_manual_scale_changed(self, checked: bool) -> None:
        manual_enabled = self.depth_viewer.is_manual_scale_enabled() or self.velocity_viewer.is_manual_scale_enabled()
        self.color_coverage_spin.setEnabled(not manual_enabled)
        if self._current_frame is not None:
            self._refresh_current_frame_view()

    def _sync_heatmap_zoom(self, zoom_factor: float) -> None:
        self.depth_viewer.set_zoom_factor(zoom_factor)
        self.velocity_viewer.set_zoom_factor(zoom_factor)

    def _sync_heatmap_pan(self, x: int, y: int) -> None:
        self.depth_viewer.set_pan_offset(x, y)
        self.velocity_viewer.set_pan_offset(x, y)

    def _reset_interaction_tools(self) -> None:
        self._tool_mode = "none"
        self._selected_point = None
        self._current_section_points = None
        self._section_points = []
        self.point_query_btn.setChecked(False)
        self.section_btn.setChecked(False)
        self.point_lon_edit.clear()
        self.point_lat_edit.clear()
        self.pick_info_label.setText("鼠标位置：-")
        self.depth_viewer.clear_overlays()
        self.velocity_viewer.clear_overlays()

    def _on_display_step_changed(self, value: int) -> None:
        if self._suppress_step_auto_display or self._current_frame is None:
            return
        self.show_selected_step()

    def _change_display_step(self, delta: int) -> None:
        current = self.display_step_spin.value()
        next_value = max(self.display_step_spin.minimum(), min(self.display_step_spin.maximum(), current + delta))
        if next_value == current:
            return
        self.display_step_spin.setValue(next_value)


__all__ = ["ResultInteractionMixin"]
