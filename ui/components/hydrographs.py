import numpy as np
from PyQt5.QtCore import QPointF, QRect, Qt
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import QVBoxLayout, QWidget

from ui.components.colors import _multiline_text_width, _text_width
from ui.components.sections import SectionPlotWidget
from ui.i18n import Dialog as QDialog, Label as QLabel, tr

class PointHydrographWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(900, 560)
        self.time_index = np.array([], dtype=int)
        self.water_level = np.array([], dtype=float)
        self.rain_mean = np.array([], dtype=float)
        self.dem = None

    def set_series(self, profile: dict) -> None:
        self.time_index = np.asarray(profile["time_index"], dtype=int)
        self.water_level = np.asarray(profile["water_level"], dtype=float)
        self.rain_mean = np.asarray(profile["rain_mean"], dtype=float)
        self.dem = profile.get("dem")
        self.update()

    @staticmethod
    def _nice_ticks(v_min: float, v_max: float, count: int = 5) -> np.ndarray:
        return SectionPlotWidget._nice_ticks(v_min, v_max, count)

    @staticmethod
    def _format_tick(value: float) -> str:
        return SectionPlotWidget._format_tick(value)

    @staticmethod
    def _format_tick_with_step(value: float, step: float) -> str:
        return SectionPlotWidget._format_tick_with_step(value, step)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setRenderHint(QPainter.Antialiasing)

        if self.time_index.size < 2:
            painter.setPen(QPen(QColor("#102033"), 1))
            painter.drawText(self.rect(), Qt.AlignCenter, tr("暂无点位过程线数据"))
            painter.end()
            return

        top = 28
        bottom = 58
        usable_h = max(200, self.height() - top - bottom)
        rain_h = int(usable_h * 0.25)
        gap = int(usable_h * 0.05)
        line_h = usable_h - rain_h - gap

        x_values = self.time_index.astype(float)
        x_min = float(x_values[0])
        x_max = float(x_values[-1])
        x_span = max(x_max - x_min, 1.0)

        rain_max = max(float(np.nanmax(self.rain_mean)), 1e-6)
        level_min = float(np.nanmin(self.water_level))
        level_max = float(np.nanmax(self.water_level))
        if self.dem is not None:
            level_min = min(level_min, float(self.dem))
            level_max = max(level_max, float(self.dem))
        pad = max((level_max - level_min) * 0.08, 0.05)
        level_min -= pad
        level_max += pad

        rain_axis_max = float(self._nice_ticks(0.0, rain_max, 6)[-1])
        rain_axis_max = max(rain_axis_max, rain_max, 1e-6)
        rain_ticks = self._nice_ticks(0.0, rain_axis_max, 6)
        y_ticks = self._nice_ticks(level_min, level_max, 6)
        level_tick_step = y_ticks[1] - y_ticks[0] if y_ticks.size > 1 else 0.0
        depth_offset = float(self.dem) if self.dem is not None else 0.0
        y_label = tr("水位\n(m)") if self.dem is not None else tr("水深\n(m)")

        metrics = painter.fontMetrics()
        tick_label_h = max(18, metrics.height() + 2)
        rain_tick_labels = [self._format_tick(float(value)) for value in rain_ticks if value > 0]
        level_tick_labels = [self._format_tick_with_step(float(value), level_tick_step) for value in y_ticks]
        depth_tick_labels = [
            self._format_tick_with_step(max(float(value) - depth_offset, 0.0), level_tick_step)
            for value in y_ticks
        ]
        left_axis_gap = 6
        left_label_gap = 4
        left_label_w = max(46, max(_multiline_text_width(metrics, text) for text in (tr("面雨量\n(mm)"), y_label)) + 8)
        left_tick_w = max(42, max((_text_width(metrics, text) for text in rain_tick_labels + level_tick_labels), default=0) + 8)
        left = max(104, 4 + left_label_w + left_label_gap + left_tick_w + left_axis_gap)
        left_tick_x = left - left_axis_gap - left_tick_w
        left_label_x = max(4, left_tick_x - left_label_gap - left_label_w)

        right_axis_gap = 6
        right_label_gap = 4
        right_label_w = max(30, _multiline_text_width(metrics, tr("水深\n(m)")) + 8)
        right_tick_w = max(42, max((_text_width(metrics, text) for text in depth_tick_labels), default=0) + 8)
        right = right_axis_gap + right_tick_w + right_label_gap + right_label_w + 10

        plot_w = max(240, self.width() - left - right)
        rain_rect = QRect(left, top, plot_w, rain_h)
        line_rect = QRect(left, top + rain_h + gap, plot_w, line_h)

        def map_x(value: float) -> float:
            return line_rect.left() + (value - x_min) / x_span * line_rect.width()

        def map_level(value: float) -> float:
            ratio = (value - level_min) / max(level_max - level_min, 1e-12)
            return line_rect.bottom() - ratio * line_rect.height()

        painter.setPen(QPen(QColor("#8fa5b8"), 1))
        painter.drawRect(rain_rect)
        painter.drawRect(line_rect)

        painter.setPen(QPen(QColor("#d8e0e7"), 1))
        for value in rain_ticks:
            y = rain_rect.top() + int((float(value) / rain_axis_max) * max(rain_rect.height() - 1, 1))
            painter.drawLine(rain_rect.left(), y, rain_rect.right(), y)
            if value > 0:
                painter.setPen(QPen(QColor("#102033"), 1))
                painter.drawLine(rain_rect.left() - 5, y, rain_rect.left(), y)
                label_top = int(np.clip(y - tick_label_h // 2, rain_rect.top(), rain_rect.bottom() - tick_label_h))
                painter.drawText(
                    left_tick_x,
                    label_top,
                    left_tick_w,
                    tick_label_h,
                    Qt.AlignRight | Qt.AlignVCenter,
                    self._format_tick(float(value)),
                )
                painter.setPen(QPen(QColor("#d8e0e7"), 1))

        bar_width = max(2, int(line_rect.width() / max(self.time_index.size, 1) * 0.7))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#4c78a8"))
        for t, rain in zip(x_values, self.rain_mean):
            x = int(map_x(float(t)) - bar_width / 2)
            h = int((float(rain) / rain_axis_max) * max(rain_rect.height() - 2, 1))
            painter.drawRect(x, rain_rect.top() + 1, bar_width, h)

        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#102033"), 1))
        painter.drawText(left_label_x, rain_rect.top(), left_label_w, rain_rect.height(), Qt.AlignRight | Qt.AlignVCenter, tr("面雨量\n(mm)"))
        painter.drawText(left_label_x, line_rect.top(), left_label_w, line_rect.height(), Qt.AlignRight | Qt.AlignVCenter, y_label)

        painter.setPen(QPen(QColor("#d8e0e7"), 1))
        for value in y_ticks:
            y = int(map_level(float(value)))
            if y < line_rect.top() or y > line_rect.bottom():
                continue
            painter.drawLine(line_rect.left(), y, line_rect.right(), y)

        painter.setPen(QPen(QColor("#102033"), 1))
        for value in y_ticks:
            y = int(map_level(float(value)))
            if y < line_rect.top() or y > line_rect.bottom():
                continue
            painter.drawLine(line_rect.left() - 5, y, line_rect.left(), y)
            label_top = int(np.clip(y - tick_label_h // 2, line_rect.top(), line_rect.bottom() - tick_label_h))
            painter.drawText(
                left_tick_x,
                label_top,
                left_tick_w,
                tick_label_h,
                Qt.AlignRight | Qt.AlignVCenter,
                self._format_tick_with_step(float(value), level_tick_step),
            )

        painter.setPen(QPen(QColor("#102033"), 1))
        for value in y_ticks:
            y = int(map_level(float(value)))
            if y < line_rect.top() or y > line_rect.bottom():
                continue
            depth_value = max(float(value) - depth_offset, 0.0)
            painter.drawLine(line_rect.right(), y, line_rect.right() + 5, y)
            label_top = int(np.clip(y - tick_label_h // 2, line_rect.top(), line_rect.bottom() - tick_label_h))
            painter.drawText(
                line_rect.right() + right_axis_gap,
                label_top,
                right_tick_w,
                tick_label_h,
                Qt.AlignLeft | Qt.AlignVCenter,
                self._format_tick_with_step(depth_value, level_tick_step),
            )
        painter.drawText(
            line_rect.right() + right_axis_gap + right_tick_w + right_label_gap,
            line_rect.top(),
            right_label_w,
            line_rect.height(),
            Qt.AlignCenter,
            tr("水深\n(m)"),
        )

        x_tick_count = min(8, self.time_index.size)
        x_ticks = np.linspace(x_min, x_max, x_tick_count)
        for value in x_ticks:
            x = int(map_x(float(value)))
            painter.drawLine(x, line_rect.bottom(), x, line_rect.bottom() + 5)
            painter.drawText(x - 28, line_rect.bottom() + 8, 56, 18, Qt.AlignCenter, f"{int(round(value))}")

        points = [QPointF(map_x(float(t)), map_level(float(v))) for t, v in zip(x_values, self.water_level)]
        painter.setPen(QPen(QColor("#0b5cab"), 2))
        for idx in range(len(points) - 1):
            painter.drawLine(points[idx], points[idx + 1])
        painter.setBrush(QColor("#0b5cab"))
        for point in points:
            painter.drawEllipse(point, 3.0, 3.0)

        if self.dem is not None and level_min <= float(self.dem) <= level_max:
            y = int(map_level(float(self.dem)))
            painter.setPen(QPen(QColor("#7a7a7a"), 1, Qt.DashLine))
            painter.drawLine(line_rect.left(), y, line_rect.right(), y)
            painter.drawText(line_rect.right() - 90, y - 18, 86, 18, Qt.AlignRight, "DEM")

        painter.setPen(QPen(QColor("#102033"), 1))
        painter.drawText(line_rect.center().x() - 60, self.height() - 20, 120, 18, Qt.AlignCenter, tr("时间 (h)"))
        painter.end()


class PointHydrographDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("点位水位过程线")
        self.resize(1120, 720)
        layout = QVBoxLayout(self)
        self.info_label = QLabel("点位信息")
        self.plot_widget = PointHydrographWidget()
        layout.addWidget(self.info_label)
        layout.addWidget(self.plot_widget, 1)

    def set_profile(self, profile: dict) -> None:
        text = f"像元：({profile['x']}, {profile['y']})"
        if "lon" in profile and "lat" in profile:
            text += f"    经纬度：({profile['lon']:.6f}, {profile['lat']:.6f})"
        if profile.get("dem") is not None:
            text += f"    DEM：{profile['dem']:.3f} m"
        self.info_label.setText(text)
        self.plot_widget.set_series(profile)


class SectionFlowProcessWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(900, 560)
        self.time_index = np.array([], dtype=int)
        self.flow = np.array([], dtype=float)
        self.rain_mean = np.array([], dtype=float)

    def set_series(self, profile: dict) -> None:
        self.time_index = np.asarray(profile["time_index"], dtype=int)
        self.flow = np.asarray(profile["flow"], dtype=float)
        self.rain_mean = np.asarray(profile["rain_mean"], dtype=float)
        self.update()

    @staticmethod
    def _nice_ticks(v_min: float, v_max: float, count: int = 5) -> np.ndarray:
        return SectionPlotWidget._nice_ticks(v_min, v_max, count)

    @staticmethod
    def _format_tick(value: float) -> str:
        return SectionPlotWidget._format_tick(value)

    @staticmethod
    def _format_tick_with_step(value: float, step: float) -> str:
        return SectionPlotWidget._format_tick_with_step(value, step)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setRenderHint(QPainter.Antialiasing)

        if self.time_index.size < 2:
            painter.setPen(QPen(QColor("#102033"), 1))
            painter.drawText(self.rect(), Qt.AlignCenter, tr("暂无断面流量过程数据"))
            painter.end()
            return

        top = 28
        bottom = 58
        usable_h = max(200, self.height() - top - bottom)
        rain_h = int(usable_h * 0.25)
        gap = int(usable_h * 0.05)
        line_h = usable_h - rain_h - gap

        x_values = self.time_index.astype(float)
        x_min = float(x_values[0])
        x_max = float(x_values[-1])
        x_span = max(x_max - x_min, 1.0)

        rain_max = max(float(np.nanmax(self.rain_mean)), 1e-6)
        flow_min = 0.0
        raw_flow_max = max(float(np.nanmax(self.flow)), 1e-6)
        flow_max = float(self._nice_ticks(0.0, raw_flow_max, 6)[-1])
        flow_max = max(flow_max, raw_flow_max, 1e-6)

        rain_axis_max = float(self._nice_ticks(0.0, rain_max, 6)[-1])
        rain_axis_max = max(rain_axis_max, rain_max, 1e-6)
        rain_ticks = self._nice_ticks(0.0, rain_axis_max, 6)
        flow_ticks = self._nice_ticks(flow_min, flow_max, 6)
        flow_tick_step = flow_ticks[1] - flow_ticks[0] if flow_ticks.size > 1 else 0.0

        metrics = painter.fontMetrics()
        tick_label_h = max(18, metrics.height() + 2)
        rain_tick_labels = [self._format_tick(float(value)) for value in rain_ticks if value > 0]
        flow_tick_labels = [self._format_tick_with_step(float(value), flow_tick_step) for value in flow_ticks]
        left_axis_gap = 6
        left_label_gap = 4
        left_label_w = max(
            52,
            max(_multiline_text_width(metrics, text) for text in (tr("面雨量\n(mm)"), tr("流量\n(m3/s)"))) + 8,
        )
        left_tick_w = max(42, max((_text_width(metrics, text) for text in rain_tick_labels + flow_tick_labels), default=0) + 8)
        left = max(104, 4 + left_label_w + left_label_gap + left_tick_w + left_axis_gap)
        left_tick_x = left - left_axis_gap - left_tick_w
        left_label_x = max(4, left_tick_x - left_label_gap - left_label_w)
        right = 36

        plot_w = max(240, self.width() - left - right)
        rain_rect = QRect(left, top, plot_w, rain_h)
        line_rect = QRect(left, top + rain_h + gap, plot_w, line_h)

        def map_x(value: float) -> float:
            return line_rect.left() + (value - x_min) / x_span * line_rect.width()

        def map_flow(value: float) -> float:
            ratio = (value - flow_min) / max(flow_max - flow_min, 1e-12)
            return line_rect.bottom() - ratio * line_rect.height()

        painter.setPen(QPen(QColor("#8fa5b8"), 1))
        painter.drawRect(rain_rect)
        painter.drawRect(line_rect)

        painter.setPen(QPen(QColor("#d8e0e7"), 1))
        for value in rain_ticks:
            y = rain_rect.top() + int((float(value) / rain_axis_max) * max(rain_rect.height() - 1, 1))
            painter.drawLine(rain_rect.left(), y, rain_rect.right(), y)
            if value > 0:
                painter.setPen(QPen(QColor("#102033"), 1))
                painter.drawLine(rain_rect.left() - 5, y, rain_rect.left(), y)
                label_top = int(np.clip(y - tick_label_h // 2, rain_rect.top(), rain_rect.bottom() - tick_label_h))
                painter.drawText(
                    left_tick_x,
                    label_top,
                    left_tick_w,
                    tick_label_h,
                    Qt.AlignRight | Qt.AlignVCenter,
                    self._format_tick(float(value)),
                )
                painter.setPen(QPen(QColor("#d8e0e7"), 1))

        bar_width = max(2, int(line_rect.width() / max(self.time_index.size, 1) * 0.7))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#4c78a8"))
        for t, rain in zip(x_values, self.rain_mean):
            x = int(map_x(float(t)) - bar_width / 2)
            h = int((float(rain) / rain_axis_max) * max(rain_rect.height() - 2, 1))
            painter.drawRect(x, rain_rect.top() + 1, bar_width, h)

        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#102033"), 1))
        painter.drawText(left_label_x, rain_rect.top(), left_label_w, rain_rect.height(), Qt.AlignRight | Qt.AlignVCenter, tr("面雨量\n(mm)"))
        painter.drawText(left_label_x, line_rect.top(), left_label_w, line_rect.height(), Qt.AlignRight | Qt.AlignVCenter, tr("流量\n(m3/s)"))

        painter.setPen(QPen(QColor("#d8e0e7"), 1))
        for value in flow_ticks:
            y = int(map_flow(float(value)))
            if y < line_rect.top() or y > line_rect.bottom():
                continue
            painter.drawLine(line_rect.left(), y, line_rect.right(), y)

        painter.setPen(QPen(QColor("#102033"), 1))
        for value in flow_ticks:
            y = int(map_flow(float(value)))
            if y < line_rect.top() or y > line_rect.bottom():
                continue
            painter.drawLine(line_rect.left() - 5, y, line_rect.left(), y)
            label_top = int(np.clip(y - tick_label_h // 2, line_rect.top(), line_rect.bottom() - tick_label_h))
            painter.drawText(
                left_tick_x,
                label_top,
                left_tick_w,
                tick_label_h,
                Qt.AlignRight | Qt.AlignVCenter,
                self._format_tick_with_step(float(value), flow_tick_step),
            )

        x_tick_count = min(8, self.time_index.size)
        x_ticks = np.linspace(x_min, x_max, x_tick_count)
        for value in x_ticks:
            x = int(map_x(float(value)))
            painter.drawLine(x, line_rect.bottom(), x, line_rect.bottom() + 5)
            painter.drawText(x - 28, line_rect.bottom() + 8, 56, 18, Qt.AlignCenter, f"{int(round(value))}")

        points = [QPointF(map_x(float(t)), map_flow(float(v))) for t, v in zip(x_values, self.flow)]
        painter.setPen(QPen(QColor("#0b5cab"), 2))
        for idx in range(len(points) - 1):
            painter.drawLine(points[idx], points[idx + 1])
        painter.setBrush(QColor("#0b5cab"))
        for point in points:
            painter.drawEllipse(point, 3.0, 3.0)

        painter.setPen(QPen(QColor("#102033"), 1))
        painter.drawText(line_rect.center().x() - 60, self.height() - 20, 120, 18, Qt.AlignCenter, tr("时间 (h)"))
        painter.end()


class SectionFlowProcessDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("断面流量过程")
        self.resize(1120, 720)
        layout = QVBoxLayout(self)
        self.info_label = QLabel("断面信息")
        self.plot_widget = SectionFlowProcessWidget()
        layout.addWidget(self.info_label)
        layout.addWidget(self.plot_widget, 1)

    def set_profile(self, profile: dict) -> None:
        text = (
            f"起点：{profile['start']}    终点：{profile['end']}    "
            f"断面长度：{profile['section_length']:.1f} m    网格分辨率：{profile['cell_size_m']:.0f} m"
        )
        if "start_lonlat" in profile and "end_lonlat" in profile:
            start_lon, start_lat = profile["start_lonlat"]
            end_lon, end_lat = profile["end_lonlat"]
            text += f"    经纬度：({start_lon:.6f}, {start_lat:.6f}) -> ({end_lon:.6f}, {end_lat:.6f})"
        self.info_label.setText(text)
        self.plot_widget.set_series(profile)
