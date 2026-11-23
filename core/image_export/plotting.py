"""Qt-free Matplotlib setup, fixed layout, and plotting primitives."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from core.image_export.options import (
    CBAR_GAP,
    CBAR_WIDTH,
    GAP_COL12,
    GAP_COL23,
    GRID_LABEL_FONTSIZE,
    GRID_TICK_COUNT,
    LEFT_MARGIN,
)


PLOT_FONT_PROP = None


def _configure_matplotlib_font() -> None:
    global PLOT_FONT_PROP
    for font_path in (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ):
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            PLOT_FONT_PROP = font_manager.FontProperties(fname=str(font_path))
            font_name = PLOT_FONT_PROP.get_name()
            plt.rcParams["font.family"] = [font_name]
            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["font.serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False
            return
    PLOT_FONT_PROP = font_manager.FontProperties()
    plt.rcParams["axes.unicode_minus"] = False


def _plot_font_prop() -> font_manager.FontProperties:
    if PLOT_FONT_PROP is not None:
        return PLOT_FONT_PROP
    return font_manager.FontProperties()


def _sample_line(arr2d: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return np.asarray(arr2d)[ys, xs]


def _create_fixed_axes(fig):
    x1 = LEFT_MARGIN
    w1 = 0.208
    x2 = x1 + w1 + GAP_COL12
    w2 = 0.208
    cax11_x = x1 + w1 + CBAR_GAP
    cax12_x = x2 + w2 + CBAR_GAP
    x3 = cax12_x + CBAR_WIDTH + GAP_COL23
    w3 = 0.345
    y_top, h_top = 0.56, 0.30
    y_bot, h_bot = 0.11, 0.30
    return {
        "ax11": fig.add_axes([x1, y_top, w1, h_top]),
        "cax11": fig.add_axes([cax11_x, y_top, CBAR_WIDTH, h_top]),
        "ax12": fig.add_axes([x2, y_top, w2, h_top]),
        "cax12": fig.add_axes([cax12_x, y_top, CBAR_WIDTH, h_top]),
        "ax13": fig.add_axes([x3, y_top, w3, h_top]),
        "ax21": fig.add_axes([x1, y_bot, w1, h_bot]),
        "cax21": fig.add_axes([cax11_x, y_bot, CBAR_WIDTH, h_bot]),
        "ax22": fig.add_axes([x2, y_bot, w2, h_bot]),
        "cax22": fig.add_axes([cax12_x, y_bot, CBAR_WIDTH, h_bot]),
        "ax23": fig.add_axes([x3, y_bot, w3, h_bot]),
    }


def _nice_ticks(vmin: float, vmax: float, n: int) -> np.ndarray:
    if n <= 1 or not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-12:
        return np.array([vmin], dtype=np.float64)
    return np.linspace(vmin, vmax, n)


def _add_lonlat_grid(
    ax,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    crs_str: str,
    font_prop,
    show_grid: bool = True,
) -> None:
    try:
        from pyproj import Transformer

        transformer = Transformer.from_crs(crs_str, "EPSG:4326", always_xy=True)
        x_min, x_max = float(np.min(x_coords)), float(np.max(x_coords))
        y_min, y_max = float(np.min(y_coords)), float(np.max(y_coords))
        corners = (
            transformer.transform(x_min, y_min),
            transformer.transform(x_max, y_min),
            transformer.transform(x_min, y_max),
            transformer.transform(x_max, y_max),
        )
        lon_ticks = _nice_ticks(min(item[0] for item in corners), max(item[0] for item in corners), GRID_TICK_COUNT)
        lat_ticks = _nice_ticks(max(item[1] for item in corners), min(item[1] for item in corners), GRID_TICK_COUNT)
        ax.set_xticks(np.linspace(0, len(x_coords) - 1, len(lon_ticks)))
        ax.set_yticks(np.linspace(0, len(y_coords) - 1, len(lat_ticks)))
        ax.set_xticklabels(
            [f"{value:.3f}°E" for value in lon_ticks],
            fontproperties=font_prop,
            fontsize=GRID_LABEL_FONTSIZE,
        )
        ax.set_yticklabels(
            [f"{value:.3f}°N" for value in lat_ticks],
            fontproperties=font_prop,
            fontsize=GRID_LABEL_FONTSIZE,
        )
        ax.tick_params(axis="x", bottom=True, top=False, labelbottom=True, length=3, pad=4)
        ax.tick_params(axis="y", left=True, right=False, labelleft=True, length=3, pad=4)
        if show_grid:
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, color="white")
    except Exception:
        ax.set_xticks([])
        ax.set_yticks([])


def _draw_section_marker(
    ax,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: str = "white",
    lw: float = 1.5,
) -> None:
    ax.plot(
        [float(p1[0]), float(p2[0])],
        [float(p1[1]), float(p2[1])],
        color=color,
        linewidth=lw,
        zorder=19,
    )


def _set_time_axis(ax, tt: np.ndarray, font_prop) -> None:
    if len(tt) <= 1:
        ax.set_xlim(float(tt[0]) - 1.0 / 24.0, float(tt[0]) + 1.0 / 24.0)
    else:
        ax.set_xlim(float(tt[0]), float(tt[-1]))
    ax.margins(x=0)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")
        label.set_fontproperties(font_prop)


__all__ = [
    "PLOT_FONT_PROP",
    "_add_lonlat_grid",
    "_configure_matplotlib_font",
    "_create_fixed_axes",
    "_draw_section_marker",
    "_nice_ticks",
    "_plot_font_prop",
    "_sample_line",
    "_set_time_axis",
]
