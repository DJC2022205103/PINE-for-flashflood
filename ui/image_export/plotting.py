"""Compatibility exports for Qt-free Matplotlib helpers."""

from core.image_export import plotting as _core_plotting
from core.image_export.plotting import (
    _add_lonlat_grid,
    _create_fixed_axes,
    _draw_section_marker,
    _nice_ticks,
    _plot_font_prop,
    _sample_line,
    _set_time_axis,
)


PLOT_FONT_PROP = _core_plotting.PLOT_FONT_PROP


def _configure_matplotlib_font() -> None:
    global PLOT_FONT_PROP
    _core_plotting._configure_matplotlib_font()
    PLOT_FONT_PROP = _core_plotting.PLOT_FONT_PROP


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
