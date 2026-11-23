"""Compatibility facade for the focused UI component modules.

New code should import from :mod:`ui.components`.  Existing imports remain
valid during the staged refactor and can be migrated incrementally.
"""

from ui.components.array_image import ArrayImageLabel
from ui.components.colors import colorize_array, robust_color_range, sample_colormap
from ui.components.common import DataPreviewDialog, LogTextEdit, SectionFrame
from ui.components.heatmap import HeatmapViewer
from ui.components.hydrographs import (
    PointHydrographDialog,
    PointHydrographWidget,
    SectionFlowProcessDialog,
    SectionFlowProcessWidget,
)
from ui.components.sections import SectionDialog, SectionPlotWidget

__all__ = [
    "ArrayImageLabel",
    "DataPreviewDialog",
    "HeatmapViewer",
    "LogTextEdit",
    "PointHydrographDialog",
    "PointHydrographWidget",
    "SectionDialog",
    "SectionFlowProcessDialog",
    "SectionFlowProcessWidget",
    "SectionFrame",
    "SectionPlotWidget",
    "colorize_array",
    "robust_color_range",
    "sample_colormap",
]
