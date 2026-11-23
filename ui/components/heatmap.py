from typing import Callable, Optional

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QCheckBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QVBoxLayout

from ui.components.array_image import ArrayImageLabel
from ui.components.colors import DEFAULT_ROBUST_COVERAGE_PERCENT, robust_color_range, sample_colormap
from ui.i18n import Label as QLabel

class HeatmapViewer(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("HeatmapViewer")
        self._title = QLabel(title)
        self._title.setObjectName("HeatmapTitle")
        self._image = ArrayImageLabel(title)
        self._last_array: Optional[np.ndarray] = None
        self._last_unit_text = ""
        self._last_robust = True
        self._robust_coverage_percent = DEFAULT_ROBUST_COVERAGE_PERCENT
        self._updating_scale_controls = False
        self._manual_scale_callback: Optional[Callable[[bool], None]] = None
        self._colorbar = QLabel()
        self._colorbar.setFixedWidth(28)
        self._colorbar.setAlignment(Qt.AlignCenter)
        self._min_label = QLabel("最小值：-")
        self._max_label = QLabel("最大值：-")

        self._manual_scale_check = QCheckBox("手动色标")
        self._manual_scale_check.toggled.connect(self._on_scale_controls_changed)
        self._scale_min_spin = QDoubleSpinBox()
        self._scale_max_spin = QDoubleSpinBox()
        for spin in (self._scale_min_spin, self._scale_max_spin):
            spin.setDecimals(4)
            spin.setRange(-1.0e9, 1.0e9)
            spin.setSingleStep(0.1)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self._on_scale_controls_changed)
        self._scale_min_spin.setEnabled(False)
        self._scale_max_spin.setEnabled(False)

        color_layout = QVBoxLayout()
        color_layout.addWidget(self._max_label)
        color_layout.addWidget(self._colorbar, 1, Qt.AlignHCenter)
        color_layout.addWidget(self._min_label)

        body_layout = QHBoxLayout()
        body_layout.addWidget(self._image, 1)
        body_layout.addLayout(color_layout)

        layout = QVBoxLayout(self)
        layout.addWidget(self._title)
        layout.addLayout(body_layout)
        scale_layout = QGridLayout()
        scale_layout.setHorizontalSpacing(6)
        scale_layout.addWidget(self._manual_scale_check, 0, 0)
        scale_layout.addWidget(QLabel("下限"), 0, 1)
        scale_layout.addWidget(self._scale_min_spin, 0, 2)
        scale_layout.addWidget(QLabel("上限"), 0, 3)
        scale_layout.addWidget(self._scale_max_spin, 0, 4)
        layout.addLayout(scale_layout)

    def set_array(
        self,
        array: np.ndarray,
        unit_text: str = "",
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        robust: bool = True,
    ) -> None:
        arr = np.asarray(array, dtype=np.float32)
        self._last_array = arr
        self._last_unit_text = unit_text
        self._last_robust = robust
        local_min = float(np.min(arr))
        local_max = float(np.max(arr))
        if self._manual_scale_check.isChecked():
            render_min = float(self._scale_min_spin.value())
            render_max = float(self._scale_max_spin.value())
        elif min_val is None or max_val is None:
            render_min, render_max = (
                robust_color_range(arr, self._robust_coverage_percent) if robust else (local_min, local_max)
            )
        else:
            render_min = float(min_val)
            render_max = float(max_val)
        if render_max <= render_min:
            render_max = render_min + 1e-6
        self._sync_scale_controls(render_min, render_max)
        self._image.set_array(arr, render_min, render_max)
        suffix = f" {unit_text}" if unit_text else ""
        self._min_label.setText(f"色标下限：{render_min:.4f}{suffix}")
        self._max_label.setText(f"色标上限：{render_max:.4f}{suffix}")
        self._colorbar.setPixmap(self._build_colorbar())

    def set_click_callback(self, callback: Optional[Callable[[int, int], None]]) -> None:
        self._image.set_click_callback(callback)

    def set_hover_callback(self, callback: Optional[Callable[[Optional[int], Optional[int]], None]]) -> None:
        self._image.set_hover_callback(callback)

    def set_manual_scale_callback(self, callback: Optional[Callable[[bool], None]]) -> None:
        self._manual_scale_callback = callback

    def is_manual_scale_enabled(self) -> bool:
        return self._manual_scale_check.isChecked()

    def set_robust_coverage_percent(self, coverage_percent: float) -> None:
        self._robust_coverage_percent = float(np.clip(coverage_percent, 1.0, 100.0))

    def set_zoom_callback(self, callback: Optional[Callable[[float], None]]) -> None:
        self._image.set_zoom_callback(callback)

    def set_pan_callback(self, callback: Optional[Callable[[int, int], None]]) -> None:
        self._image.set_pan_callback(callback)

    def set_zoom_factor(self, zoom_factor: float) -> None:
        self._image.set_zoom_factor(zoom_factor)

    def set_pan_offset(self, x: int, y: int) -> None:
        self._image.set_pan_offset(x, y)

    def set_point_marker(self, point: Optional[tuple[int, int]]) -> None:
        self._image.set_point_marker(point)

    def set_result_center_marker(self, point: Optional[tuple[int, int]], label: str = "") -> None:
        self._image.set_result_center_marker(point, label)

    def set_basin_boundary_segments(self, segments) -> None:
        self._image.set_basin_boundary_segments(segments)

    def set_line_marker(self, start_point: Optional[tuple[int, int]], end_point: Optional[tuple[int, int]]) -> None:
        self._image.set_line_marker(start_point, end_point)

    def clear_overlays(self) -> None:
        self._image.clear_overlays()

    def _build_colorbar(self) -> QPixmap:
        width = 22
        height = max(80, self._colorbar.height())
        image = QImage(width, height, QImage.Format_RGB32)
        painter = QPainter(image)
        for y in range(height):
            ratio = 1.0 - y / max(height - 1, 1)
            color = sample_colormap(ratio)
            painter.setPen(QPen(color))
            painter.drawLine(0, y, width - 1, y)
        painter.end()
        return QPixmap.fromImage(image)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._colorbar.setPixmap(self._build_colorbar())

    def _sync_scale_controls(self, render_min: float, render_max: float) -> None:
        if self._manual_scale_check.isChecked():
            return
        self._updating_scale_controls = True
        self._scale_min_spin.setValue(float(render_min))
        self._scale_max_spin.setValue(float(render_max))
        self._updating_scale_controls = False

    def _on_scale_controls_changed(self, *args) -> None:
        self._scale_min_spin.setEnabled(self._manual_scale_check.isChecked())
        self._scale_max_spin.setEnabled(self._manual_scale_check.isChecked())
        if self._updating_scale_controls:
            return
        if self._last_array is None:
            if self._manual_scale_callback is not None:
                self._manual_scale_callback(self._manual_scale_check.isChecked())
            return
        self.set_array(self._last_array, self._last_unit_text, robust=self._last_robust)
        if self._manual_scale_callback is not None:
            self._manual_scale_callback(self._manual_scale_check.isChecked())
