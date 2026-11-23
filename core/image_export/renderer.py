"""Headless Matplotlib renderer for fully prepared comparison data."""

from __future__ import annotations

import io
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import core.image_export.plotting as _plotting
from core.image_export.options import (
    AX13_FLOW_HEIGHT_RATIO,
    AX13_RAIN_HEIGHT_RATIO,
    AX13_YLABEL_PAD,
    AX13R_YLABEL_PAD,
    AX23_YLABEL_PAD,
    CB12_LABEL,
    CB22_LABEL,
    CBAR_LABEL_OFFSET,
    COLOR_MEASURED_LINE,
    COLOR_MODEL_LINE,
    COLOR_PHYSICAL_LINE,
    COLOR_RAIN_BAR,
    MEASURED_LINE_WIDTH,
    MEASURED_TEXT_OFFSET,
    PlotOptions,
)
from core.image_export.translations import translate_image_text


class MatplotlibImageRenderer:
    """Render one prepared time step without importing Qt or UI modules."""

    def render_frame(
        self,
        data: dict[str, Any],
        options: PlotOptions,
        t: int,
        dpi: int = 300,
    ) -> Image.Image:
        steps = int(data.get("steps", len(data.get("time_axis", ()))))
        if t < 0 or t >= steps:
            raise IndexError(f"frame index {t} is outside 0..{max(steps - 1, 0)}")
        if dpi < 1:
            raise ValueError("dpi must be at least 1")
        if len(options.titles) != 6 or len(options.legend_locs) != 6:
            raise ValueError("titles and legend_locs must each contain exactly 6 values")

        if _plotting.PLOT_FONT_PROP is None:
            _plotting._configure_matplotlib_font()
        font_prop = _plotting._plot_font_prop()
        t_text = lambda text: translate_image_text(options.language, text)

        time_axis = data["time_axis"]
        section = data["section"]
        p1 = section["p1"]
        p2 = section["p2"]
        rain_t = data["rain"][t]
        cumulative_t = data["cumulative_rain"][t]
        physical_t = data["physical_h"][t]
        model_t = data["model_h"][t]
        x_coords = data.get("x_coords")
        y_coords = data.get("y_coords")
        crs_str = str(data.get("crs", "EPSG:4326"))

        hydro_vmax = max(
            float(np.nanpercentile(rain_t, 99.5)) if np.isfinite(rain_t).any() else 0.0,
            float(np.nanpercentile(cumulative_t, 99.5)) if np.isfinite(cumulative_t).any() else 0.0,
            1e-6,
        )
        h_vmax = max(
            float(np.nanpercentile(physical_t, 99.5)) if np.isfinite(physical_t).any() else 0.0,
            float(np.nanpercentile(model_t, 99.5)) if np.isfinite(model_t).any() else 0.0,
            1e-6,
        )

        fig = plt.figure(figsize=(18, 10), dpi=dpi)
        try:
            axes = _plotting._create_fixed_axes(fig)
            ax11 = axes["ax11"]
            axes["cax11"].set_visible(False)
            ax12 = axes["ax12"]
            cax12 = axes["cax12"]
            ax13 = axes["ax13"]
            ax21 = axes["ax21"]
            axes["cax21"].set_visible(False)
            ax22 = axes["ax22"]
            cax22 = axes["cax22"]
            ax23 = axes["ax23"]

            hydro_ticks = np.linspace(0.0, hydro_vmax, 6)
            depth_ticks = np.linspace(0.0, h_vmax, 6)

            ax11.imshow(rain_t, vmin=0, vmax=hydro_vmax, cmap="viridis")
            ax11.set_title(options.titles[0], fontsize=13, fontproperties=font_prop)
            self._set_map_axes(ax11, x_coords, y_coords, crs_str, font_prop)

            im2 = ax12.imshow(cumulative_t, vmin=0, vmax=hydro_vmax, cmap="viridis")
            ax12.set_title(options.titles[1], fontsize=13, fontproperties=font_prop)
            self._set_map_axes(ax12, x_coords, y_coords, crs_str, font_prop)
            cb12 = fig.colorbar(im2, cax=cax12, ticks=hydro_ticks)
            cb12.ax.set_yticklabels(
                [f"{value:.1f}" for value in hydro_ticks],
                fontproperties=font_prop,
                fontsize=10,
            )
            cb12.set_label(
                t_text(CB12_LABEL),
                fontsize=11,
                fontproperties=font_prop,
                rotation=90,
            )
            cb12.ax.yaxis.set_label_position("right")
            cb12.ax.yaxis.set_label_coords(CBAR_LABEL_OFFSET, 0.5)

            tt = mdates.date2num(time_axis)
            t_now = tt[t]
            bar_width = 1.0 / 24.0 * 0.8
            depth_max = max(
                self._finite_max(data["physical_section_max"]),
                self._finite_max(data["model_section_max"]),
                float(options.surveyed_max_depth or 0.0),
                1e-6,
            )
            depth_ymax = depth_max / max(float(AX13_FLOW_HEIGHT_RATIO), 1e-6)
            ax13.plot(
                tt,
                data["physical_section_max"],
                label=options.physical_model_name,
                linewidth=2.0,
                color=COLOR_PHYSICAL_LINE,
            )
            ax13.plot(
                tt,
                data["model_section_max"],
                label=options.ai_model_name,
                linewidth=2.0,
                linestyle="--",
                color=COLOR_MODEL_LINE,
            )
            if options.surveyed_max_depth is not None:
                surveyed = float(options.surveyed_max_depth)
                ax13.axhline(
                    surveyed,
                    color=COLOR_MEASURED_LINE,
                    linewidth=MEASURED_LINE_WIDTH,
                    label=t_text("调查最大水深"),
                )
                ax13.text(
                    self._middle_time(tt),
                    surveyed + depth_ymax * MEASURED_TEXT_OFFSET,
                    f"{t_text('调查最大水深')} {surveyed:.2f} m",
                    color=COLOR_MEASURED_LINE,
                    fontsize=10,
                    fontproperties=font_prop,
                    ha="center",
                    va="bottom",
                    zorder=14,
                )
            ax13.axvline(t_now, color="red", linestyle=":", linewidth=1.5)
            ax13.scatter([t_now], [data["physical_section_max"][t]], s=26)
            ax13.scatter([t_now], [data["model_section_max"][t]], s=26)
            ax13.set_title(options.titles[2], fontsize=13, fontproperties=font_prop)
            ax13.set_xlabel(t_text("时间"), fontsize=11, fontproperties=font_prop)
            ax13.set_ylabel(
                t_text("淹没深度（m）"),
                fontsize=11,
                fontproperties=font_prop,
                labelpad=AX13_YLABEL_PAD,
            )
            _plotting._set_time_axis(ax13, tt, font_prop)
            ax13.set_ylim(0, depth_ymax)
            self._style_time_series_axis(ax13, font_prop)

            ax13r = ax13.twinx()
            ax13r.bar(
                tt,
                data["rain_mean"],
                width=bar_width,
                label=t_text("降雨"),
                alpha=0.55,
                color=COLOR_RAIN_BAR,
                align="center",
            )
            right_ymax = max(self._finite_max(data["rain_mean"]), 1e-6) / max(
                float(AX13_RAIN_HEIGHT_RATIO), 1e-6
            )
            ax13r.set_ylim(right_ymax, 0)
            ax13r.set_ylabel(
                t_text("降雨（mm）"),
                fontsize=11,
                fontproperties=font_prop,
                labelpad=AX13R_YLABEL_PAD,
            )
            ax13r.tick_params(labelsize=10)
            for label in ax13r.get_yticklabels():
                label.set_fontproperties(font_prop)
            line_handles, line_labels = ax13.get_legend_handles_labels()
            bar_handles, bar_labels = ax13r.get_legend_handles_labels()
            ax13.legend(
                bar_handles + line_handles,
                bar_labels + line_labels,
                fontsize=10,
                loc=options.legend_locs[2],
                prop=font_prop,
            )

            ax21.imshow(physical_t, vmin=0, vmax=h_vmax, cmap="viridis")
            _plotting._draw_section_marker(ax21, p1, p2, color="white", lw=1.5)
            ax21.set_title(options.titles[3], fontsize=13, fontproperties=font_prop)
            self._set_map_axes(ax21, x_coords, y_coords, crs_str, font_prop)

            im5 = ax22.imshow(model_t, vmin=0, vmax=h_vmax, cmap="viridis")
            _plotting._draw_section_marker(ax22, p1, p2, color="white", lw=1.5)
            ax22.set_title(options.titles[4], fontsize=13, fontproperties=font_prop)
            self._set_map_axes(ax22, x_coords, y_coords, crs_str, font_prop)
            cb22 = fig.colorbar(im5, cax=cax22, ticks=depth_ticks)
            cb22.ax.set_yticklabels(
                [f"{value:.2f}" for value in depth_ticks],
                fontproperties=font_prop,
                fontsize=10,
            )
            cb22.set_label(
                t_text(CB22_LABEL),
                fontsize=11,
                fontproperties=font_prop,
                rotation=90,
            )
            cb22.ax.yaxis.set_label_position("right")
            cb22.ax.yaxis.set_label_coords(CBAR_LABEL_OFFSET, 0.5)

            flow_ymax = max(
                self._finite_max(data["physical_flow"]),
                self._finite_max(data["model_flow"]),
                float(options.flood_peak_flow or 0.0),
                1e-6,
            ) / max(float(AX13_FLOW_HEIGHT_RATIO), 1e-6)
            ax23.plot(
                tt,
                data["physical_flow"],
                label=options.physical_model_name,
                linewidth=2.0,
                color=COLOR_PHYSICAL_LINE,
            )
            ax23.plot(
                tt,
                data["model_flow"],
                label=options.ai_model_name,
                linewidth=2.0,
                linestyle="--",
                color=COLOR_MODEL_LINE,
            )
            if options.flood_peak_flow is not None:
                peak = float(options.flood_peak_flow)
                ax23.axhline(
                    peak,
                    color=COLOR_MEASURED_LINE,
                    linewidth=MEASURED_LINE_WIDTH,
                    label=t_text("洪调洪峰流量"),
                )
                ax23.text(
                    self._middle_time(tt),
                    peak + flow_ymax * MEASURED_TEXT_OFFSET,
                    f"{t_text('洪调洪峰流量')} {peak:.0f} m³/s",
                    color=COLOR_MEASURED_LINE,
                    fontsize=10,
                    fontproperties=font_prop,
                    ha="center",
                    va="bottom",
                    zorder=14,
                )
            ax23.axvline(t_now, color="red", linestyle=":", linewidth=1.5)
            ax23.scatter([t_now], [data["physical_flow"][t]], s=26)
            ax23.scatter([t_now], [data["model_flow"][t]], s=26)
            ax23.set_title(options.titles[5], fontsize=13, fontproperties=font_prop)
            ax23.set_xlabel(t_text("时间"), fontsize=11, fontproperties=font_prop)
            ax23.set_ylabel(
                t_text("流量（m3/s）"),
                fontsize=11,
                fontproperties=font_prop,
                labelpad=AX23_YLABEL_PAD,
            )
            _plotting._set_time_axis(ax23, tt, font_prop)
            ax23.set_ylim(0, flow_ymax)
            self._style_time_series_axis(ax23, font_prop)
            ax23.legend(
                loc=options.legend_locs[5],
                fontsize=10,
                prop=font_prop,
            )

            fig.text(
                0.5,
                0.94,
                f"{options.event_name} - {time_axis[t].strftime('%Y-%m-%d %H:%M')}",
                ha="center",
                va="center",
                fontsize=16,
                fontproperties=font_prop,
            )

            buffer = io.BytesIO()
            try:
                fig.savefig(buffer, format="png", dpi=dpi)
                buffer.seek(0)
                image = Image.open(buffer).convert("RGB")
                try:
                    return image.copy()
                finally:
                    image.close()
            finally:
                buffer.close()
        finally:
            plt.close(fig)

    @staticmethod
    def _finite_max(values: Any) -> float:
        array = np.asarray(values)
        return float(np.nanmax(array)) if np.isfinite(array).any() else 0.0

    @staticmethod
    def _middle_time(values: np.ndarray) -> float:
        if len(values) <= 1:
            return float(values[0])
        return float(values[0] + (values[-1] - values[0]) * 0.5)

    @staticmethod
    def _set_map_axes(ax, x_coords, y_coords, crs_str: str, font_prop) -> None:
        if x_coords is None or y_coords is None:
            ax.set_xticks([])
            ax.set_yticks([])
            return
        _plotting._add_lonlat_grid(
            ax,
            x_coords,
            y_coords,
            crs_str,
            font_prop,
            show_grid=False,
        )

    @staticmethod
    def _style_time_series_axis(ax, font_prop) -> None:
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=10)
        for label in ax.get_yticklabels():
            label.set_fontproperties(font_prop)


__all__ = ["MatplotlibImageRenderer"]
