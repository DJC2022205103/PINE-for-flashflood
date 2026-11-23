"""Qt-free comparison-image preparation, rendering, and file export API."""

from core.image_export.api import (
    DEFAULT_LEGEND_LOCS,
    DEFAULT_TITLES,
    build_plot_options,
    export_comparison_gif,
    export_comparison_image,
    export_prepared_comparison_gif,
    export_prepared_comparison_image,
    prepare_comparison_plot_data,
    render_comparison_frame,
    render_prepared_comparison_frame,
    resolve_comparison_preview_frame,
)
from core.image_export.data import _pad_or_trim_time
from core.image_export.options import (
    DEFAULT_AI_MODEL_NAME,
    DEFAULT_PHYSICAL_MODEL_NAME,
    GIF_FRAME_SECONDS_DEFAULT,
    LEGEND_LOCS,
    PlotOptions,
    SINGLE_FRAME_MODES,
)
from core.image_export.plotting import _configure_matplotlib_font
from core.image_export.preparation import (
    resolve_preview_frame_index,
    resolve_single_frame_index,
)
from core.image_export.renderer import MatplotlibImageRenderer


__all__ = [
    "DEFAULT_AI_MODEL_NAME",
    "DEFAULT_LEGEND_LOCS",
    "DEFAULT_PHYSICAL_MODEL_NAME",
    "DEFAULT_TITLES",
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
    "resolve_comparison_preview_frame",
    "resolve_preview_frame_index",
    "resolve_single_frame_index",
]
