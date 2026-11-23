from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image
from PyQt5.QtCore import QDate, QDateTime, Qt, QTime
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDateTimeEdit,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app_runtime.paths import (
    CROSS_SECTIONS_DIR,
    OUTPUT_DIR,
)
from core.image_export import (
    DEFAULT_AI_MODEL_NAME,
    DEFAULT_PHYSICAL_MODEL_NAME,
    GIF_FRAME_SECONDS_DEFAULT,
    LEGEND_LOCS,
    MatplotlibImageRenderer,
    PlotOptions,
    SINGLE_FRAME_MODES,
    export_prepared_comparison_gif,
    export_prepared_comparison_image,
    prepare_comparison_plot_data,
    resolve_preview_frame_index,
    resolve_single_frame_index,
)
from core.image_export import plotting as _image_export_plotting
from core.image_export.data import _pad_or_trim_time
from core.image_export.options import (
    AX13_FLOW_HEIGHT_RATIO,
    AX13_RAIN_HEIGHT_RATIO,
    AX13_YLABEL_PAD,
    AX13R_YLABEL_PAD,
    AX23_YLABEL_PAD,
    CB12_LABEL,
    CB22_LABEL,
    CBAR_GAP,
    CBAR_LABEL_OFFSET,
    CBAR_WIDTH,
    COLOR_MEASURED_LINE,
    COLOR_MODEL_LINE,
    COLOR_PHYSICAL_LINE,
    COLOR_RAIN_BAR,
    GAP_COL12,
    GAP_COL23,
    GRID_LABEL_FONTSIZE,
    GRID_TICK_COUNT,
    LEFT_MARGIN,
    MEASURED_LINE_WIDTH,
    MEASURED_TEXT_OFFSET,
    MODEL_AI_LABEL,
    MODEL_PHYSICAL_LABEL,
)
from core.image_export.plotting import (
    _add_lonlat_grid,
    _create_fixed_axes,
    _draw_section_marker,
    _nice_ticks,
    _plot_font_prop,
    _sample_line,
    _set_time_axis,
)
from core.image_export.preparation import (
    _build_line_pixels,
    _build_section,
    _compute_section_flow,
    _payload_point,
    _resolve_point_to_pixel,
    _section_points_from_payload,
)
from ui.i18n import (
    Dialog as QDialog,
    FileDialog as QFileDialog,
    Label as QLabel,
    MessageBox as QMessageBox,
    bind_translatable_line_edit,
    current_language,
    tr,
    translate_for,
)


PLOT_FONT_PROP = _image_export_plotting.PLOT_FONT_PROP


def _configure_matplotlib_font() -> None:
    """Compatibility wrapper around the extracted Matplotlib setup."""
    global PLOT_FONT_PROP
    _image_export_plotting._configure_matplotlib_font()
    PLOT_FONT_PROP = _image_export_plotting.PLOT_FONT_PROP


def _safe_filename(value: str) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value).strip())
    text = text.strip(" .")
    return text or tr("图片导出")


def _save_preview_thumbnail(image: Image.Image, *, max_size: tuple[int, int] = (1180, 760)) -> Path:
    from app_runtime.paths import TEMP_DIR
    import time

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    preview_path = TEMP_DIR / f"image_export_preview_{int(time.time() * 1000)}.png"
    thumb = image.convert("RGB")
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:
        resample = Image.LANCZOS
    thumb.thumbnail(max_size, resample)
    thumb.save(preview_path)
    return preview_path



class ImageExportDialog(QDialog):
    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent)
        _configure_matplotlib_font()
        self._renderer = MatplotlibImageRenderer()
        self.controller = controller
        self._preview_dialog = None
        self.setWindowTitle("图片导出")
        self.resize(1100, 790)
        self._build_ui()
        self._populate_defaults()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        container = QWidget()
        form = QGridLayout(container)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(8)

        self.section_combo = QComboBox()
        self.section_combo.setEditable(False)
        self.event_name_edit = bind_translatable_line_edit(QLineEdit("xx灾害"), "xx灾害")
        self.start_time_edit = QDateTimeEdit(QDateTime(QDate(2026, 7, 15), QTime(13, 0)))
        self.start_time_edit.setDisplayFormat("yyyy-M-d HH:mm")
        self.start_time_edit.setCalendarPopup(True)

        self.physical_result_combo = self._make_path_combo()
        self.model_result_combo = self._make_path_combo()
        self.physical_browse_btn = QPushButton("选择")
        self.model_browse_btn = QPushButton("选择")
        self.physical_browse_btn.clicked.connect(lambda: self._browse_result(self.physical_result_combo))
        self.model_browse_btn.clicked.connect(lambda: self._browse_result(self.model_result_combo))
        self.physical_model_name_edit = bind_translatable_line_edit(
            QLineEdit(DEFAULT_PHYSICAL_MODEL_NAME), DEFAULT_PHYSICAL_MODEL_NAME
        )
        self.ai_model_name_edit = bind_translatable_line_edit(
            QLineEdit(DEFAULT_AI_MODEL_NAME), DEFAULT_AI_MODEL_NAME
        )

        defaults = [
            "输入雨量",
            "累计降雨量",
            "面平均雨量 - 断面流量过程",
            "淹没水深 - 参考结果",
            "淹没水深 - 水文水动力代理模型",
            "断面流量过程",
        ]
        self.title_edits = [bind_translatable_line_edit(QLineEdit(text), text) for text in defaults]
        self.legend_combos = [self._make_legend_combo() for _ in range(6)]
        self.legend_combos[5].setCurrentIndex(1)

        self.flood_peak_flow_edit = QLineEdit()
        self.flood_peak_flow_edit.setPlaceholderText("可为空")
        self.surveyed_max_depth_edit = QLineEdit()
        self.surveyed_max_depth_edit.setPlaceholderText("可为空")
        self.gif_frame_interval_spin = QDoubleSpinBox()
        self.gif_frame_interval_spin.setMinimum(0.1)
        self.gif_frame_interval_spin.setMaximum(60.0)
        self.gif_frame_interval_spin.setSingleStep(0.1)
        self.gif_frame_interval_spin.setDecimals(2)
        self.gif_frame_interval_spin.setSuffix(" 秒/帧")
        self.gif_frame_interval_spin.setValue(GIF_FRAME_SECONDS_DEFAULT)
        self.single_frame_mode_combo = QComboBox()
        for label, mode in SINGLE_FRAME_MODES:
            self.single_frame_mode_combo.addItem(label, mode)
        self.single_frame_time_edit = QDateTimeEdit(QDateTime.currentDateTime())
        self.single_frame_time_edit.setDisplayFormat("yyyy-M-d HH:mm")
        self.single_frame_time_edit.setCalendarPopup(True)
        self.single_frame_time_edit.setDateTime(self.start_time_edit.dateTime())
        self.single_frame_time_edit.setMinimumWidth(220)
        self.single_frame_mode_combo.currentIndexChanged.connect(self._on_single_frame_mode_changed)

        row = 0
        form.addWidget(QLabel("选择流域"), row, 0)
        form.addWidget(self.section_combo, row, 1, 1, 4)
        row += 1
        form.addWidget(QLabel("事件名称"), row, 0)
        form.addWidget(self.event_name_edit, row, 1, 1, 2)
        form.addWidget(QLabel("起始时刻"), row, 3)
        form.addWidget(self.start_time_edit, row, 4)
        row += 1
        form.addWidget(QLabel("参考结果文件"), row, 0)
        form.addWidget(self.physical_result_combo, row, 1, 1, 3)
        form.addWidget(self.physical_browse_btn, row, 4)
        row += 1
        form.addWidget(QLabel("参考结果名称"), row, 0)
        form.addWidget(self.physical_model_name_edit, row, 1, 1, 4)
        row += 1
        form.addWidget(QLabel("代理模型结果"), row, 0)
        form.addWidget(self.model_result_combo, row, 1, 1, 3)
        form.addWidget(self.model_browse_btn, row, 4)
        row += 1
        form.addWidget(QLabel("代理模型名称"), row, 0)
        form.addWidget(self.ai_model_name_edit, row, 1, 1, 4)
        row += 1
        form.addWidget(QLabel("洪调洪峰流量"), row, 0)
        form.addWidget(self.flood_peak_flow_edit, row, 1)
        form.addWidget(QLabel("调查最大水深"), row, 3)
        form.addWidget(self.surveyed_max_depth_edit, row, 4)
        row += 1
        form.addWidget(QLabel("序号"), row, 0)
        form.addWidget(QLabel("图名"), row, 1, 1, 3)
        form.addWidget(QLabel("Legend"), row, 4)
        row += 1
        for index, edit in enumerate(self.title_edits, start=1):
            form.addWidget(QLabel(f"图{index}"), row, 0)
            form.addWidget(edit, row, 1, 1, 3)
            form.addWidget(self.legend_combos[index - 1], row, 4)
            row += 1
        form.addWidget(QLabel("GIF帧播放间隔"), row, 0)
        form.addWidget(self.gif_frame_interval_spin, row, 1, 1, 2)
        row += 1
        form.addWidget(QLabel("单张图片时刻模式"), row, 0)
        form.addWidget(self.single_frame_mode_combo, row, 1, 1, 2)
        row += 1
        form.addWidget(QLabel("手动时刻"), row, 0)
        form.addWidget(self.single_frame_time_edit, row, 1, 1, 2)
        row += 1

        scroll.setWidget(container)
        root.addWidget(scroll, 1)

        actions = QHBoxLayout()
        self.status_label = QLabel("")
        self.preview_btn = QPushButton("预览")
        self.export_btn = QPushButton("导出 GIF")
        self.single_export_btn = QPushButton("导出单张图片")
        self.preview_btn.clicked.connect(self.preview_image)
        self.export_btn.clicked.connect(self.export_gif)
        self.single_export_btn.clicked.connect(self.export_single_image)
        actions.addWidget(self.status_label, 1)
        actions.addWidget(self.preview_btn)
        actions.addWidget(self.export_btn)
        actions.addWidget(self.single_export_btn)
        root.addLayout(actions)
        self._on_single_frame_mode_changed()

    def _populate_defaults(self) -> None:
        CROSS_SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
        self.section_combo.clear()
        for path in sorted(CROSS_SECTIONS_DIR.glob("*.json"), key=lambda p: p.name):
            self.section_combo.addItem(path.stem, str(path))
        self._refresh_result_combos()

    def _refresh_result_combos(self) -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        dirs = [path for path in OUTPUT_DIR.iterdir() if path.is_dir()]
        dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for combo in (self.physical_result_combo, self.model_result_combo):
            current = combo.currentText().strip()
            combo.clear()
            for path in dirs:
                combo.addItem(str(path), str(path))
            if current:
                combo.setEditText(current)

    def _make_path_combo(self) -> QComboBox:
        combo = QComboBox()
        combo.setEditable(True)
        return combo

    def _make_legend_combo(self) -> QComboBox:
        combo = QComboBox()
        for label, loc in LEGEND_LOCS:
            combo.addItem(label, loc)
        return combo

    def _browse_result(self, combo: QComboBox) -> None:
        start = combo.currentText().strip() or str(OUTPUT_DIR)
        if not Path(start).exists():
            start = str(OUTPUT_DIR)
        path = QFileDialog.getExistingDirectory(self, "选择结果目录", start)
        if path:
            combo.setEditText(path)

    def _read_optional_float(self, edit: QLineEdit) -> Optional[float]:
        text = edit.text().strip()
        if not text:
            return None
        return float(text)

    def _collect_options(self) -> PlotOptions:
        section_data = self.section_combo.currentData()
        if not section_data:
            raise ValueError("请先在 data/cross_sections 下选择一个断面")
        physical_text = self.physical_result_combo.currentText().strip().strip("\"")
        model_text = self.model_result_combo.currentText().strip().strip("\"")
        if not physical_text:
            raise ValueError("请选择参考结果文件目录")
        if not model_text:
            raise ValueError("请选择代理模型结果目录")
        physical = Path(physical_text)
        model = Path(model_text)
        language = current_language()
        return PlotOptions(
            section_path=Path(section_data),
            event_name=self.event_name_edit.text().strip() or translate_for(language, "xx灾害"),
            start_time=self.start_time_edit.dateTime().toPyDateTime(),
            physical_result=physical,
            model_result=model,
            titles=[edit.text().strip() or f"{translate_for(language, '图')} {idx}" for idx, edit in enumerate(self.title_edits, start=1)],
            legend_locs=[str(combo.currentData()) for combo in self.legend_combos],
            flood_peak_flow=self._read_optional_float(self.flood_peak_flow_edit),
            surveyed_max_depth=self._read_optional_float(self.surveyed_max_depth_edit),
            single_frame_mode=self.single_frame_mode_combo.currentData() or "manual",
            single_frame_time=self.single_frame_time_edit.dateTime().toPyDateTime(),
            physical_model_name=self.physical_model_name_edit.text().strip() or translate_for(language, DEFAULT_PHYSICAL_MODEL_NAME),
            ai_model_name=self.ai_model_name_edit.text().strip() or translate_for(language, DEFAULT_AI_MODEL_NAME),
            language=language,
        )

    def _on_single_frame_mode_changed(self) -> None:
        mode = self.single_frame_mode_combo.currentData() or "manual"
        self.single_frame_time_edit.setEnabled(mode == "manual")

    def _resolve_single_frame_index(self, data: dict[str, Any], options: PlotOptions) -> int:
        return resolve_single_frame_index(data, options)

    def preview_image(self) -> None:
        try:
            import os

            options = self._collect_options()
            data = self._prepare_plot_data(options)
            t = resolve_preview_frame_index(data)
            image = self._render_frame(data, options, t)
            try:
                preview_path = _save_preview_thumbnail(image)
            finally:
                image.close()
        except Exception as exc:
            QMessageBox.critical(self, "预览失败", str(exc))
            return

        try:
            os.startfile(str(preview_path))
        except Exception as exc:
            QMessageBox.warning(
                self,
                "预览提示",
                f"预览图已保存，但无法自动打开：\n{preview_path}\n\n{exc}",
            )
        self.status_label.setText(
            f"预览第 {t + 1} 帧：{data['time_axis'][t].strftime('%Y-%m-%d %H:%M')} | {preview_path}"
        )

    def export_gif(self) -> None:
        try:
            options = self._collect_options()
            data = self._prepare_plot_data(options)
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return

        default_path = options.physical_result / f"{_safe_filename(options.event_name)}{translate_for(options.language, '_导出结果.gif')}"
        output_path, _ = QFileDialog.getSaveFileName(self, "导出 GIF", str(default_path), "GIF 图片 (*.gif)")
        if not output_path:
            return

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)

            def on_progress(current: int, total: int) -> None:
                self.status_label.setText(f"正在渲染 GIF：{current}/{total}")
                QApplication.processEvents()

            export_prepared_comparison_gif(
                data,
                options,
                output_path,
                frame_interval_seconds=self.gif_frame_interval_spin.value(),
                progress_callback=on_progress,
                renderer=self._renderer,
            )
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.status_label.setText(f"GIF 已保存到：{output_path}")
        QMessageBox.information(self, "导出完成", f"GIF 已保存到：\n{output_path}")

    def export_single_image(self) -> None:
        try:
            options = self._collect_options()
            data = self._prepare_plot_data(options)
            t = self._resolve_single_frame_index(data, options)
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return

        time_label = data["time_axis"][t].strftime("%Y%m%d_%H%M")
        default_path = options.physical_result / f"{_safe_filename(options.event_name)}{translate_for(options.language, '_单张图片_')}{time_label}.png"
        output_path, _ = QFileDialog.getSaveFileName(self, "导出单张图片", str(default_path), "PNG 图片 (*.png)")
        if not output_path:
            return

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            export_prepared_comparison_image(
                data,
                options,
                output_path,
                frame_index=t,
                dpi=600,
                renderer=self._renderer,
            )
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.status_label.setText(f"单张图片已保存到：{output_path}")
        QMessageBox.information(self, "导出完成", f"单张图片已保存到：\n{output_path}")

    def _prepare_plot_data(self, options: PlotOptions) -> dict[str, Any]:
        return prepare_comparison_plot_data(
            options.physical_result,
            options.model_result,
            options.section_path,
            options.start_time,
            result_loader=self.controller.load_result_dataset,
        )

    def _build_section(self, section_path: Path, meta: dict[str, Any], x_coords: np.ndarray, y_coords: np.ndarray, shape_hw: tuple[int, int]) -> dict[str, Any]:
        return _build_section(section_path, meta, x_coords, y_coords, shape_hw)

    def _section_points_from_payload(self, payload: dict[str, Any]) -> tuple[tuple[float, float], tuple[float, float]]:
        return _section_points_from_payload(payload)

    def _payload_point(self, value: Any) -> tuple[float, float]:
        return _payload_point(value)

    def _resolve_point_to_pixel(
        self,
        point: tuple[float, float],
        meta: dict[str, Any],
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        shape_hw: tuple[int, int],
    ) -> tuple[int, int]:
        return _resolve_point_to_pixel(point, meta, x_coords, y_coords, shape_hw)

    def _build_line_pixels(self, x0: int, y0: int, x1: int, y1: int, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        return _build_line_pixels(x0, y0, x1, y1, width, height)

    def _compute_section_flow(
        self,
        depth: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        section: dict[str, Any],
        x_coords: np.ndarray,
        y_coords: np.ndarray,
    ) -> np.ndarray:
        return _compute_section_flow(depth, u, v, section, x_coords, y_coords)

    def _render_frame(
        self,
        data: dict[str, Any],
        options: PlotOptions,
        t: int,
        dpi: int = 300,
    ) -> Image.Image:
        """Compatibility delegate for callers that used the dialog renderer."""
        return self._renderer.render_frame(data, options, t, dpi=dpi)


__all__ = [
    "AX13_FLOW_HEIGHT_RATIO",
    "AX13_RAIN_HEIGHT_RATIO",
    "AX13_YLABEL_PAD",
    "AX13R_YLABEL_PAD",
    "AX23_YLABEL_PAD",
    "CB12_LABEL",
    "CB22_LABEL",
    "CBAR_GAP",
    "CBAR_LABEL_OFFSET",
    "CBAR_WIDTH",
    "COLOR_MEASURED_LINE",
    "COLOR_MODEL_LINE",
    "COLOR_PHYSICAL_LINE",
    "COLOR_RAIN_BAR",
    "DEFAULT_AI_MODEL_NAME",
    "DEFAULT_PHYSICAL_MODEL_NAME",
    "GAP_COL12",
    "GAP_COL23",
    "GIF_FRAME_SECONDS_DEFAULT",
    "GRID_LABEL_FONTSIZE",
    "GRID_TICK_COUNT",
    "ImageExportDialog",
    "LEFT_MARGIN",
    "LEGEND_LOCS",
    "MEASURED_LINE_WIDTH",
    "MEASURED_TEXT_OFFSET",
    "MODEL_AI_LABEL",
    "MODEL_PHYSICAL_LABEL",
    "MatplotlibImageRenderer",
    "PLOT_FONT_PROP",
    "PlotOptions",
    "SINGLE_FRAME_MODES",
    "_add_lonlat_grid",
    "_configure_matplotlib_font",
    "_create_fixed_axes",
    "_draw_section_marker",
    "_nice_ticks",
    "_pad_or_trim_time",
    "_plot_font_prop",
    "_safe_filename",
    "_sample_line",
    "_save_preview_thumbnail",
    "_set_time_axis",
]
