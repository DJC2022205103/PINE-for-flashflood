import time
from typing import Callable, Optional

import numpy as np
from PyQt5.QtCore import QPoint, QRect, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap

from ui.components.colors import _text_width, colorize_array
from ui.i18n import Label as QLabel

class ArrayImageLabel(QLabel):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(300, 300)
        self.setObjectName("ArrayImageLabel")
        self._title = title
        self._last_pixmap = None
        self._array_shape: Optional[tuple[int, int]] = None
        self._click_callback: Optional[Callable[[int, int], None]] = None
        self._hover_callback: Optional[Callable[[Optional[int], Optional[int]], None]] = None
        self._zoom_callback: Optional[Callable[[float], None]] = None
        self._pan_callback: Optional[Callable[[int, int], None]] = None
        self._zoom_factor = 1.0
        self._pan_offset = QPoint(0, 0)
        self._middle_dragging = False
        self._last_drag_pos: Optional[QPoint] = None
        self._point_marker: Optional[tuple[int, int]] = None
        self._result_center_marker: Optional[tuple[tuple[int, int], str]] = None
        self._basin_boundary_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self._line_start: Optional[tuple[int, int]] = None
        self._line_end: Optional[tuple[int, int]] = None
        self.setMouseTracking(True)
        self.setText(f"{title}\n（暂无数据）")

    def set_array(self, array: np.ndarray, min_val: Optional[float] = None, max_val: Optional[float] = None) -> None:
        arr = np.asarray(array, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        self._array_shape = (arr.shape[0], arr.shape[1])
        actual_min = float(arr.min())
        actual_max = float(arr.max())
        render_min = actual_min if min_val is None else float(min_val)
        render_max = actual_max if max_val is None else float(max_val)
        rgb = colorize_array(arr, render_min, render_max)
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        self._last_pixmap = QPixmap.fromImage(image)
        self._apply_scaled_pixmap()
        self.setToolTip("")

    def set_click_callback(self, callback: Optional[Callable[[int, int], None]]) -> None:
        self._click_callback = callback

    def set_hover_callback(self, callback: Optional[Callable[[Optional[int], Optional[int]], None]]) -> None:
        self._hover_callback = callback

    def set_zoom_callback(self, callback: Optional[Callable[[float], None]]) -> None:
        self._zoom_callback = callback

    def set_pan_callback(self, callback: Optional[Callable[[int, int], None]]) -> None:
        self._pan_callback = callback

    def set_zoom_factor(self, zoom_factor: float, anchor_pos: Optional[QPoint] = None) -> None:
        old_rect = self._pixmap_rect()
        new_zoom = float(np.clip(zoom_factor, 1.0, 12.0))
        if anchor_pos is not None and old_rect is not None and old_rect.width() > 0 and old_rect.height() > 0:
            rel_x = float(np.clip((anchor_pos.x() - old_rect.left()) / max(old_rect.width(), 1), 0.0, 1.0))
            rel_y = float(np.clip((anchor_pos.y() - old_rect.top()) / max(old_rect.height(), 1), 0.0, 1.0))
            self._zoom_factor = new_zoom
            new_size = self._scaled_pixmap_size()
            if new_size is not None:
                scaled_width, scaled_height = new_size
                base_x = (self.width() - scaled_width) // 2
                base_y = (self.height() - scaled_height) // 2
                pan_x = int(round(anchor_pos.x() - base_x - rel_x * scaled_width))
                pan_y = int(round(anchor_pos.y() - base_y - rel_y * scaled_height))
                self._pan_offset = self._clamp_pan_offset(QPoint(pan_x, pan_y))
            else:
                self._pan_offset = QPoint(0, 0)
        else:
            self._zoom_factor = new_zoom
            self._pan_offset = self._clamp_pan_offset(self._pan_offset)
        self._apply_scaled_pixmap()

    def set_pan_offset(self, x: int, y: int) -> None:
        self._pan_offset = self._clamp_pan_offset(QPoint(int(x), int(y)))
        self.update()

    def set_point_marker(self, point: Optional[tuple[int, int]]) -> None:
        self._point_marker = point
        self.update()

    def set_result_center_marker(self, point: Optional[tuple[int, int]], label: str = "") -> None:
        if point is None:
            self._result_center_marker = None
        else:
            self._result_center_marker = ((int(point[0]), int(point[1])), str(label).strip())
        self.update()

    def set_basin_boundary_segments(self, segments) -> None:
        parsed: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for segment in segments or []:
            try:
                start, end = segment
                parsed.append(((float(start[0]), float(start[1])), (float(end[0]), float(end[1]))))
            except Exception:
                continue
        self._basin_boundary_segments = parsed
        self.update()

    def set_line_marker(self, start_point: Optional[tuple[int, int]], end_point: Optional[tuple[int, int]]) -> None:
        self._line_start = start_point
        self._line_end = end_point
        self.update()

    def clear_overlays(self) -> None:
        self._point_marker = None
        self._line_start = None
        self._line_end = None
        self.update()

    def _apply_scaled_pixmap(self) -> None:
        if self._last_pixmap is None:
            return
        self.update()

    def resizeEvent(self, event) -> None:
        self._apply_scaled_pixmap()
        super().resizeEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton and self._last_pixmap is not None and self._zoom_factor > 1.0:
            self._middle_dragging = True
            self._last_drag_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._click_callback is not None:
            point = self._widget_to_data(event.pos())
            if point is not None:
                self._click_callback(*point)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton and self._middle_dragging:
            self._middle_dragging = False
            self._last_drag_pos = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._middle_dragging and self._last_drag_pos is not None:
            delta = event.pos() - self._last_drag_pos
            self._last_drag_pos = event.pos()
            self._pan_offset = self._clamp_pan_offset(self._pan_offset + delta)
            self.update()
            if self._pan_callback is not None:
                self._pan_callback(self._pan_offset.x(), self._pan_offset.y())
            event.accept()
            return
        if self._hover_callback is not None:
            point = self._widget_to_data(event.pos())
            if point is None:
                self._hover_callback(None, None)
            else:
                self._hover_callback(point[0], point[1])
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_callback is not None:
            self._hover_callback(None, None)
        if self._middle_dragging:
            self._middle_dragging = False
            self._last_drag_pos = None
            self.unsetCursor()
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:
        if self._last_pixmap is None:
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        step = 1.2 if delta > 0 else 1.0 / 1.2
        self.set_zoom_factor(self._zoom_factor * step, event.pos())
        if self._zoom_callback is not None:
            self._zoom_callback(self._zoom_factor)
        if self._pan_callback is not None:
            self._pan_callback(self._pan_offset.x(), self._pan_offset.y())
        if self._hover_callback is not None:
            point = self._widget_to_data(event.pos())
            if point is None:
                self._hover_callback(None, None)
            else:
                self._hover_callback(point[0], point[1])
        event.accept()

    def paintEvent(self, event) -> None:
        if self._last_pixmap is None:
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        rect = self._pixmap_rect()
        if rect is not None:
            painter.drawPixmap(rect, self._last_pixmap)

        if self._basin_boundary_segments:
            widget_segments = []
            for start_data, end_data in self._basin_boundary_segments:
                start = self._data_to_widget(start_data)
                end = self._data_to_widget(end_data)
                if start is not None and end is not None:
                    widget_segments.append((start, end))
            if widget_segments:
                painter.setPen(QPen(QColor("#1b1b1b"), 4))
                for start, end in widget_segments:
                    painter.drawLine(start, end)
                painter.setPen(QPen(QColor("#ffd166"), 2))
                for start, end in widget_segments:
                    painter.drawLine(start, end)

        if self._point_marker is not None:
            center = self._data_to_widget(self._point_marker)
            if center is not None:
                painter.setPen(QPen(QColor("#ffffff"), 2))
                painter.drawEllipse(center, 6, 6)
                painter.setPen(QPen(QColor("#d62828"), 2))
                painter.drawLine(center.x() - 10, center.y(), center.x() + 10, center.y())
                painter.drawLine(center.x(), center.y() - 10, center.x(), center.y() + 10)

        if self._line_start is not None:
            start = self._data_to_widget(self._line_start)
            if start is not None:
                painter.setPen(QPen(QColor("#ffffff"), 2))
                painter.drawEllipse(start, 5, 5)
        if self._line_start is not None and self._line_end is not None:
            start = self._data_to_widget(self._line_start)
            end = self._data_to_widget(self._line_end)
            if start is not None and end is not None:
                painter.setPen(QPen(QColor("#ff8c00"), 3))
                painter.drawLine(start, end)
                painter.setPen(QPen(QColor("#ffffff"), 2))
                painter.drawEllipse(start, 5, 5)
                painter.drawEllipse(end, 5, 5)
        if self._result_center_marker is not None:
            point, label = self._result_center_marker
            center = self._data_to_visible_widget(point)
            if center is not None:
                painter.setPen(QPen(QColor("#ffffff"), 3))
                painter.setBrush(QColor("#d62828"))
                painter.drawEllipse(center, 5, 5)
                painter.setBrush(Qt.NoBrush)

                if label:
                    metrics = painter.fontMetrics()
                    max_text_width = max(80, min(220, self.width() - 16))
                    display_text = metrics.elidedText(label, Qt.ElideRight, max_text_width)
                    text_width = _text_width(metrics, display_text)
                    label_width = text_width + 14
                    label_height = metrics.height() + 8
                    label_left = int(np.clip(center.x() - label_width // 2, 4, max(4, self.width() - label_width - 4)))
                    label_top = center.y() - label_height - 14
                    if label_top < 4:
                        label_top = center.y() + 14
                    if label_top + label_height > self.height() - 4:
                        label_top = max(4, self.height() - label_height - 4)
                    label_rect = QRect(label_left, label_top, label_width, label_height)
                    painter.setPen(QPen(QColor("#2b2f33"), 1))
                    painter.setBrush(QColor(255, 255, 255, 226))
                    painter.drawRoundedRect(label_rect, 4, 4)
                    painter.setPen(QPen(QColor("#102033"), 1))
                    painter.drawText(label_rect, Qt.AlignCenter, display_text)
                    painter.setBrush(Qt.NoBrush)
        painter.end()

    def _pixmap_rect(self) -> Optional[QRect]:
        size = self._scaled_pixmap_size()
        if size is None:
            return None
        scaled_width, scaled_height = size
        x = (self.width() - scaled_width) // 2
        y = (self.height() - scaled_height) // 2
        pan = self._clamp_pan_offset(self._pan_offset)
        if pan != self._pan_offset:
            self._pan_offset = pan
        x += self._pan_offset.x()
        y += self._pan_offset.y()
        return QRect(x, y, scaled_width, scaled_height)

    def _scaled_pixmap_size(self) -> Optional[tuple[int, int]]:
        pixmap = self._last_pixmap
        if pixmap is None:
            return None
        if pixmap.width() <= 0 or pixmap.height() <= 0 or self.width() <= 0 or self.height() <= 0:
            return None
        fit_scale = min(self.width() / pixmap.width(), self.height() / pixmap.height())
        scaled_width = max(1, int(round(pixmap.width() * fit_scale * self._zoom_factor)))
        scaled_height = max(1, int(round(pixmap.height() * fit_scale * self._zoom_factor)))
        return scaled_width, scaled_height

    def _clamp_pan_offset(self, offset: QPoint) -> QPoint:
        size = self._scaled_pixmap_size()
        if size is None or self._zoom_factor <= 1.0:
            return QPoint(0, 0)
        scaled_width, scaled_height = size
        max_x = max(0, (scaled_width - self.width()) // 2)
        max_y = max(0, (scaled_height - self.height()) // 2)
        x = int(np.clip(offset.x(), -max_x, max_x))
        y = int(np.clip(offset.y(), -max_y, max_y))
        return QPoint(x, y)

    def _widget_to_data(self, point: QPoint) -> Optional[tuple[int, int]]:
        rect = self._pixmap_rect()
        if rect is None or self._array_shape is None or not rect.contains(point):
            return None
        height, width = self._array_shape
        rel_x = (point.x() - rect.left()) / max(rect.width() - 1, 1)
        rel_y = (point.y() - rect.top()) / max(rect.height() - 1, 1)
        x = int(np.clip(round(rel_x * (width - 1)), 0, width - 1))
        y = int(np.clip(round(rel_y * (height - 1)), 0, height - 1))
        return x, y

    def _data_to_widget(self, point: tuple[float, float]) -> Optional[QPoint]:
        rect = self._pixmap_rect()
        if rect is None or self._array_shape is None:
            return None
        height, width = self._array_shape
        x, y = point
        widget_x = rect.left() + int(x * max(rect.width() - 1, 1) / max(width - 1, 1))
        widget_y = rect.top() + int(y * max(rect.height() - 1, 1) / max(height - 1, 1))
        return QPoint(widget_x, widget_y)

    def _data_to_visible_widget(self, point: tuple[int, int]) -> Optional[QPoint]:
        widget_point = self._data_to_widget(point)
        if widget_point is None or not self.rect().contains(widget_point):
            return None
        return widget_point
