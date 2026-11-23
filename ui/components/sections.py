import time
from typing import Callable, Optional

import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRect, Qt
from PyQt5.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QVBoxLayout, QWidget

from ui.components.colors import sample_colormap
from ui.i18n import Dialog as QDialog, Label as QLabel, tr

class SectionPlotWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(900, 520)
        self.distance = np.array([], dtype=float)
        self.dem = np.array([], dtype=float)
        self.water_surface = np.array([], dtype=float)
        self.velocity = np.array([], dtype=float)
        self.display_mode = "balanced"
        self._balanced_regions = []

    def set_profile(self, distance, dem, water_surface, velocity) -> None:
        self.distance = np.asarray(distance, dtype=float)
        self.dem = np.asarray(dem, dtype=float)
        self.water_surface = np.asarray(water_surface, dtype=float)
        self.velocity = np.asarray(velocity, dtype=float)
        self._balanced_regions = self._build_balanced_regions()
        self.update()

    def set_display_mode(self, mode: str) -> None:
        self.display_mode = "true" if mode == "true" else "balanced"
        self.update()

    @staticmethod
    def _positive_trapezoid_area(x: np.ndarray, depth: np.ndarray) -> float:
        if x.size < 2:
            return 0.0
        clean_depth = np.maximum(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        dx = np.maximum(np.diff(x), 0.0)
        return float(np.sum((clean_depth[:-1] + clean_depth[1:]) * 0.5 * dx))

    @staticmethod
    def _area_under_level(x: np.ndarray, terrain: np.ndarray, level: float) -> float:
        if x.size < 2:
            return 0.0
        area = 0.0
        for idx in range(x.size - 1):
            dx = max(float(x[idx + 1] - x[idx]), 0.0)
            if dx <= 0.0:
                continue
            d0 = float(level - terrain[idx])
            d1 = float(level - terrain[idx + 1])
            if d0 <= 0.0 and d1 <= 0.0:
                continue
            if d0 >= 0.0 and d1 >= 0.0:
                area += 0.5 * (d0 + d1) * dx
            elif d0 > 0.0:
                wet_dx = dx * d0 / max(d0 - d1, 1e-12)
                area += 0.5 * d0 * wet_dx
            else:
                wet_dx = dx * d1 / max(d1 - d0, 1e-12)
                area += 0.5 * d1 * wet_dx
        return float(area)

    @classmethod
    def _solve_level_for_area(cls, x: np.ndarray, terrain: np.ndarray, target_area: float) -> Optional[float]:
        if x.size < 2 or target_area <= 1e-9:
            return None
        length = max(float(x[-1] - x[0]), 1e-9)
        lo = float(np.nanmin(terrain))
        hi = float(np.nanmax(terrain)) + target_area / length + 1.0
        while cls._area_under_level(x, terrain, hi) < target_area:
            hi += max(abs(hi - lo), 1.0)
            if hi > 1e9:
                break
        for _ in range(56):
            mid = (lo + hi) * 0.5
            if cls._area_under_level(x, terrain, mid) < target_area:
                lo = mid
            else:
                hi = mid
        return float(hi)

    @staticmethod
    def _smooth_line(values: np.ndarray) -> np.ndarray:
        n = int(values.size)
        if n < 5:
            return values.astype(float, copy=True)
        window = int(np.clip(n // 80, 1, 5)) * 2 + 1
        if window <= 1:
            return values.astype(float, copy=True)
        pad = window // 2
        padded = np.pad(values.astype(float), pad, mode="edge")
        kernel = np.ones(window, dtype=float) / float(window)
        return np.convolve(padded, kernel, mode="valid")

    @classmethod
    def _find_peak_boundaries(cls, terrain: np.ndarray) -> list[int]:
        n = int(terrain.size)
        if n < 4:
            return [0, max(n - 1, 0)]
        terrain_clean = np.nan_to_num(terrain, nan=float(np.nanmean(terrain)))
        smooth = cls._smooth_line(terrain_clean)
        z_range = float(np.nanmax(terrain_clean) - np.nanmin(terrain_clean))
        if z_range <= 1e-9:
            return [0, n - 1]
        threshold = max(z_range * 0.025, 0.1)
        min_separation = max(2, n // 80)
        scan_radius = max(4, n // 30)
        candidates = []
        for idx in range(1, n - 1):
            raw_peak = terrain_clean[idx] >= terrain_clean[idx - 1] and terrain_clean[idx] > terrain_clean[idx + 1]
            smooth_peak = smooth[idx] >= smooth[idx - 1] and smooth[idx] > smooth[idx + 1]
            if not (raw_peak or smooth_peak):
                continue
            left = max(0, idx - scan_radius)
            right = min(n, idx + scan_radius + 1)
            left_min = float(np.nanmin(terrain_clean[left : idx + 1]))
            right_min = float(np.nanmin(terrain_clean[idx:right]))
            prominence = min(float(terrain_clean[idx] - left_min), float(terrain_clean[idx] - right_min))
            if prominence >= threshold:
                candidates.append((idx, prominence))

        selected = []
        for idx, _ in sorted(candidates, key=lambda item: item[1], reverse=True):
            if all(abs(idx - existing) >= min_separation for existing in selected):
                selected.append(idx)
        selected = sorted(i for i in selected if 0 < i < n - 1)
        boundaries = [0] + selected + [n - 1]
        compact = [boundaries[0]]
        for value in boundaries[1:]:
            if value - compact[-1] >= 2 or value == n - 1:
                compact.append(value)
        return compact

    def _build_balanced_regions(self) -> list[tuple[int, int, float]]:
        n = min(self.distance.size, self.dem.size, self.water_surface.size)
        if n < 2:
            return []
        distance = self.distance[:n]
        dem = self.dem[:n]
        depth = self.water_surface[:n] - dem
        boundaries = self._find_peak_boundaries(dem)

        def make_pool(start: int, end: int, target_area: float) -> dict:
            level = self._solve_level_for_area(
                distance[start : end + 1],
                dem[start : end + 1],
                target_area,
            )
            return {
                "start": int(start),
                "end": int(end),
                "area": float(target_area),
                "level": level,
            }

        pools = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if end <= start:
                continue
            target_area = self._positive_trapezoid_area(distance[start : end + 1], depth[start : end + 1])
            pools.append(make_pool(int(start), int(end), target_area))

        def connected_merge(left: dict, right: dict) -> Optional[dict]:
            boundary = int(left["end"])
            spill_level = float(dem[boundary])
            left_level = left["level"]
            right_level = right["level"]
            eps = max(abs(spill_level) * 1e-9, 1e-6)
            both_sides_overtop = (
                (left_level is not None and float(left_level) > spill_level + eps)
                and (right_level is not None and float(right_level) > spill_level + eps)
            )
            candidate = merge_pools(left, right)
            merged_level = candidate["level"]
            merged_overtops = merged_level is not None and float(merged_level) > spill_level + eps
            if both_sides_overtop or merged_overtops:
                return candidate
            return None

        def merge_pools(left: dict, right: dict) -> dict:
            return make_pool(
                int(left["start"]),
                int(right["end"]),
                float(left["area"]) + float(right["area"]),
            )

        changed = True
        while changed and len(pools) > 1:
            changed = False
            merged = []
            index = 0
            while index < len(pools):
                current = pools[index]
                while index + 1 < len(pools):
                    candidate = connected_merge(current, pools[index + 1])
                    if candidate is None:
                        break
                    current = candidate
                    index += 1
                    changed = True
                merged.append(current)
                index += 1
            pools = merged

        regions = []
        for pool in pools:
            if pool["level"] is not None and float(pool["area"]) > 1e-9:
                regions.append((int(pool["start"]), int(pool["end"]), float(pool["level"])))
        return regions

    @staticmethod
    def _find_submerged_segments(x: np.ndarray, terrain: np.ndarray, level: float) -> list[tuple[float, float]]:
        if x.size < 2:
            return []
        segments = []
        start = None
        eps = 1e-9
        for idx in range(x.size - 1):
            x0 = float(x[idx])
            x1 = float(x[idx + 1])
            z0 = float(terrain[idx])
            z1 = float(terrain[idx + 1])
            below0 = z0 <= level + eps
            below1 = z1 <= level + eps
            crossing = None
            d0 = z0 - level
            d1 = z1 - level
            if d0 * d1 < 0.0:
                ratio = (level - z0) / (z1 - z0)
                crossing = x0 + ratio * (x1 - x0)
            if below0 and start is None:
                start = x0
            if below0 and not below1:
                end = crossing if crossing is not None else x0
                if start is not None and end - start > eps:
                    segments.append((float(start), float(end)))
                start = None
            elif not below0 and below1:
                start = crossing if crossing is not None else x1
        if start is not None and float(terrain[-1]) <= level + eps:
            end = float(x[-1])
            if end - start > eps:
                segments.append((float(start), end))
        return segments

    @staticmethod
    def _nice_ticks(v_min: float, v_max: float, count: int = 5) -> np.ndarray:
        if not np.isfinite(v_min) or not np.isfinite(v_max):
            return np.array([], dtype=float)
        if abs(v_max - v_min) < 1e-12:
            pad = max(abs(v_max) * 0.05, 1.0)
            v_min -= pad
            v_max += pad
        raw_step = (v_max - v_min) / max(count - 1, 1)
        magnitude = 10.0 ** np.floor(np.log10(raw_step))
        residual = raw_step / magnitude
        if residual <= 1.0:
            nice_step = magnitude
        elif residual <= 2.0:
            nice_step = 2.0 * magnitude
        elif residual <= 5.0:
            nice_step = 5.0 * magnitude
        else:
            nice_step = 10.0 * magnitude
        start = np.floor(v_min / nice_step) * nice_step
        end = np.ceil(v_max / nice_step) * nice_step
        return np.arange(start, end + nice_step * 0.5, nice_step, dtype=float)

    @staticmethod
    def _format_tick(value: float) -> str:
        if abs(value) >= 1000:
            return f"{value:.0f}"
        if abs(value) >= 10:
            return f"{value:.1f}".rstrip("0").rstrip(".")
        return f"{value:.2f}".rstrip("0").rstrip(".")

    @staticmethod
    def _format_tick_with_step(value: float, step: float) -> str:
        step = abs(float(step))
        if not np.isfinite(step) or step <= 0:
            return SectionPlotWidget._format_tick(value)
        if step >= 10:
            decimals = 0
        elif step >= 1:
            decimals = 1
        elif step >= 0.1:
            decimals = 2
        elif step >= 0.01:
            decimals = 3
        else:
            decimals = 4
        text = f"{value:.{decimals}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return "0" if text == "-0" else text

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setRenderHint(QPainter.Antialiasing)

        if self.distance.size < 2:
            painter.setPen(QPen(QColor("#102033"), 1))
            painter.drawText(self.rect(), Qt.AlignCenter, tr("暂无断面数据"))
            painter.end()
            return

        metrics = painter.fontMetrics()
        x_tick_len = 5
        x_tick_gap = 4
        x_tick_label_h = max(18, metrics.height() + 2)
        x_axis_label_gap = 8
        x_axis_label_h = max(18, metrics.height() + 2)
        bottom_margin = x_tick_len + x_tick_gap + x_tick_label_h + x_axis_label_gap + x_axis_label_h + 12
        plot_rect = QRect(70, 30, self.width() - 170, max(120, self.height() - 30 - bottom_margin))
        bar_rect = QRect(self.width() - 70, 50, 24, self.height() - 150)

        if self.display_mode == "balanced" and self._balanced_regions:
            level_values = np.asarray([region[2] for region in self._balanced_regions], dtype=float)
            z_min = float(np.nanmin(self.dem))
            z_max = float(max(np.nanmax(self.dem), np.nanmax(level_values)))
        else:
            z_min = float(min(np.nanmin(self.dem), np.nanmin(self.water_surface)))
            z_max = float(max(np.nanmax(self.dem), np.nanmax(self.water_surface)))
        v_min = float(np.nanmin(self.velocity))
        v_max = float(np.nanmax(self.velocity))
        d_max = float(self.distance.max()) if self.distance.max() > 0 else 1.0

        def map_x(value: float) -> float:
            return plot_rect.left() + value / d_max * plot_rect.width()

        def map_y(value: float) -> float:
            if z_max - z_min < 1e-12:
                return plot_rect.bottom()
            ratio = (value - z_min) / (z_max - z_min)
            return plot_rect.bottom() - ratio * plot_rect.height()

        painter.setPen(QPen(QColor("#8fa5b8"), 1))
        painter.drawRect(plot_rect)

        x_ticks = self._nice_ticks(0.0, d_max, 6)
        y_ticks = self._nice_ticks(z_min, z_max, 6)
        painter.setPen(QPen(QColor("#d8e0e7"), 1))
        for value in x_ticks:
            if 0.0 <= value <= d_max:
                x = int(map_x(value))
                painter.drawLine(x, plot_rect.top(), x, plot_rect.bottom())
        for value in y_ticks:
            if z_min <= value <= z_max:
                y = int(map_y(value))
                painter.drawLine(plot_rect.left(), y, plot_rect.right(), y)

        painter.setPen(QPen(QColor("#102033"), 1))
        x_tick_label_top = plot_rect.bottom() + x_tick_len + x_tick_gap
        for value in x_ticks:
            if 0.0 <= value <= d_max:
                x = int(map_x(value))
                painter.drawLine(x, plot_rect.bottom(), x, plot_rect.bottom() + x_tick_len)
                label = self._format_tick(value)
                painter.drawText(x - 24, x_tick_label_top, 48, x_tick_label_h, Qt.AlignCenter, label)
        for value in y_ticks:
            if z_min <= value <= z_max:
                y = int(map_y(value))
                painter.drawLine(plot_rect.left() - 5, y, plot_rect.left(), y)
                label = self._format_tick_with_step(value, y_ticks[1] - y_ticks[0] if y_ticks.size > 1 else 0.0)
                painter.drawText(4, y - 9, plot_rect.left() - 12, 18, Qt.AlignRight | Qt.AlignVCenter, label)

        painter.setPen(QPen(QColor("#8fa5b8"), 1))
        painter.drawRect(plot_rect)

        def segment_color(idx: int) -> QColor:
            velocity_value = float((self.velocity[idx] + self.velocity[idx + 1]) * 0.5)
            if v_max - v_min < 1e-12:
                ratio = 0.0
            else:
                ratio = (velocity_value - v_min) / (v_max - v_min)
            return sample_colormap(ratio)

        def fill_true_segment(idx: int) -> None:
            x0 = map_x(self.distance[idx])
            x1 = map_x(self.distance[idx + 1])
            dem0 = map_y(self.dem[idx])
            dem1 = map_y(self.dem[idx + 1])
            water0 = map_y(self.water_surface[idx])
            water1 = map_y(self.water_surface[idx + 1])
            path = QPainterPath()
            path.moveTo(x0, dem0)
            path.lineTo(x0, water0)
            path.lineTo(x1, water1)
            path.lineTo(x1, dem1)
            path.closeSubpath()
            painter.fillPath(path, segment_color(idx))

        def fill_balanced_segment(idx: int, level: float) -> None:
            x0 = float(self.distance[idx])
            x1 = float(self.distance[idx + 1])
            z0 = float(self.dem[idx])
            z1 = float(self.dem[idx + 1])
            d0 = level - z0
            d1 = level - z1
            if d0 <= 1e-9 and d1 <= 1e-9:
                return
            if d0 > 0.0 and d1 > 0.0:
                wet_x0 = x0
                wet_z0 = z0
                wet_x1 = x1
                wet_z1 = z1
            elif d0 > 0.0:
                ratio = d0 / max(d0 - d1, 1e-12)
                wet_x0 = x0
                wet_z0 = z0
                wet_x1 = x0 + ratio * (x1 - x0)
                wet_z1 = level
            else:
                ratio = (-d0) / max(d1 - d0, 1e-12)
                wet_x0 = x0 + ratio * (x1 - x0)
                wet_z0 = level
                wet_x1 = x1
                wet_z1 = z1
            if wet_x1 - wet_x0 <= 1e-9:
                return
            path = QPainterPath()
            path.moveTo(map_x(wet_x0), map_y(wet_z0))
            path.lineTo(map_x(wet_x0), map_y(level))
            path.lineTo(map_x(wet_x1), map_y(level))
            path.lineTo(map_x(wet_x1), map_y(wet_z1))
            path.closeSubpath()
            painter.fillPath(path, segment_color(idx))

        if self.display_mode == "balanced" and self._balanced_regions:
            for start, end, level in self._balanced_regions:
                for idx in range(start, end):
                    fill_balanced_segment(idx, level)
        else:
            for idx in range(self.distance.size - 1):
                fill_true_segment(idx)

        dem_points = [QPoint(int(map_x(d)), int(map_y(z))) for d, z in zip(self.distance, self.dem)]

        painter.setPen(QPen(QColor("#3b3b3b"), 2))
        for i in range(len(dem_points) - 1):
            painter.drawLine(dem_points[i], dem_points[i + 1])

        painter.setPen(QPen(QColor("#0b5cab"), 2))
        if self.display_mode == "balanced" and self._balanced_regions:
            for start, end, level in self._balanced_regions:
                x = self.distance[start : end + 1]
                terrain = self.dem[start : end + 1]
                for x_left, x_right in self._find_submerged_segments(x, terrain, level):
                    painter.drawLine(
                        QPointF(map_x(x_left), map_y(level)),
                        QPointF(map_x(x_right), map_y(level)),
                    )
        else:
            water_points = [QPoint(int(map_x(d)), int(map_y(z))) for d, z in zip(self.distance, self.water_surface)]
            for i in range(len(water_points) - 1):
                painter.drawLine(water_points[i], water_points[i + 1])

        painter.setPen(QPen(QColor("#102033"), 1))
        painter.drawText(18, 24, tr("高程（m）"))
        x_axis_label_top = x_tick_label_top + x_tick_label_h + x_axis_label_gap
        painter.drawText(plot_rect.left(), x_axis_label_top, plot_rect.width(), x_axis_label_h, Qt.AlignCenter, tr("起点距（m）"))

        for y in range(bar_rect.top(), bar_rect.bottom() + 1):
            ratio = 1.0 - (y - bar_rect.top()) / max(bar_rect.height(), 1)
            painter.setPen(QPen(sample_colormap(ratio)))
            painter.drawLine(bar_rect.left(), y, bar_rect.right(), y)
        painter.setPen(QPen(QColor("#102033"), 1))
        painter.drawRect(bar_rect)
        painter.drawText(bar_rect.left() - 8, bar_rect.top() - 6, f"{v_max:.2f}")
        painter.drawText(bar_rect.left() - 8, bar_rect.bottom() + 18, f"{v_min:.2f}")
        painter.drawText(bar_rect.left() - 24, bar_rect.bottom() + 36, tr("流速（m/s）"))
        painter.end()


class SectionDialog(QDialog):
    def __init__(self, parent=None, initial_mode: str = "balanced", mode_changed_callback: Optional[Callable[[str], None]] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("断面剖面图")
        self.resize(980, 620)
        self.setFocusPolicy(Qt.StrongFocus)
        self._profile = None
        self._display_mode = "true" if initial_mode == "true" else "balanced"
        self._mode_changed_callback = mode_changed_callback
        self._last_shortcut_key = None
        self._last_shortcut_time = 0.0
        layout = QVBoxLayout(self)
        self.info_label = QLabel("断面信息")
        self.plot_widget = SectionPlotWidget()
        self.plot_widget.setFocusPolicy(Qt.StrongFocus)
        layout.addWidget(self.info_label)
        layout.addWidget(self.plot_widget, 1)

    def set_profile(self, profile: dict) -> None:
        self._profile = profile
        self._update_info_label()
        self.plot_widget.set_profile(
            profile["distance"],
            profile["dem"],
            profile["water_surface"],
            profile["velocity"],
        )
        self.plot_widget.set_display_mode(self._display_mode)
        self.setFocus()

    def _update_info_label(self) -> None:
        profile = self._profile
        if profile is None:
            self.info_label.setText("断面信息")
            return
        text = f"起点：{profile['start']}    终点：{profile['end']}    采样点数：{len(profile['distance'])}"
        if "start_lonlat" in profile and "end_lonlat" in profile:
            start_lon, start_lat = profile["start_lonlat"]
            end_lon, end_lat = profile["end_lonlat"]
            text += (
                f"    经纬度：({start_lon:.6f}, {start_lat:.6f})"
                f" -> ({end_lon:.6f}, {end_lat:.6f})"
            )
        self.info_label.setText(text)

    def _set_display_mode(self, mode: str) -> None:
        next_mode = "true" if mode == "true" else "balanced"
        if self._display_mode == next_mode:
            return
        self._display_mode = next_mode
        self.plot_widget.set_display_mode(next_mode)
        if self._mode_changed_callback is not None:
            self._mode_changed_callback(next_mode)

    def set_display_mode(self, mode: str) -> None:
        self._set_display_mode(mode)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key_T, Qt.Key_S):
            now = time.monotonic()
            if self._last_shortcut_key == key and now - self._last_shortcut_time <= 0.8:
                self._last_shortcut_key = None
                self._last_shortcut_time = 0.0
                self._set_display_mode("true" if key == Qt.Key_T else "balanced")
                event.accept()
                return
            self._last_shortcut_key = key
            self._last_shortcut_time = now
            event.accept()
            return
        super().keyPressEvent(event)
