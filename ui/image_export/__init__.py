"""Compatibility facade for the Qt-free :mod:`core.image_export` package."""

from core.image_export import (
    DEFAULT_AI_MODEL_NAME,
    DEFAULT_PHYSICAL_MODEL_NAME,
    GIF_FRAME_SECONDS_DEFAULT,
    LEGEND_LOCS,
    MatplotlibImageRenderer,
    PlotOptions,
    SINGLE_FRAME_MODES,
    _configure_matplotlib_font,
    _pad_or_trim_time,
    build_plot_options,
    export_comparison_gif,
    export_comparison_image,
    export_prepared_comparison_gif,
    export_prepared_comparison_image,
    prepare_comparison_plot_data,
    render_comparison_frame,
    render_prepared_comparison_frame,
)


__all__ = [
    "DEFAULT_AI_MODEL_NAME",
    "DEFAULT_PHYSICAL_MODEL_NAME",
    "GIF_FRAME_SECONDS_DEFAULT",
    "LEGEND_LOCS",
    "MatplotlibImageRenderer",
    "PlotOptions",
    "SINGLE_FRAME_MODES",
    "_configure_matplotlib_font",
    "_pad_or_trim_time",
    "build_plot_options",
    "export_comparison_gif",
    "export_comparison_image",
    "export_prepared_comparison_gif",
    "export_prepared_comparison_image",
    "prepare_comparison_plot_data",
    "render_comparison_frame",
    "render_prepared_comparison_frame",
]
