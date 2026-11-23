"""Immutable options and constants for comparison-image exports.

This module deliberately has no dependency on Qt or :mod:`ui`, so it is safe
to import from scripts, services, and deployment integrations.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


LEGEND_LOCS = [
    ("右上", "upper right"),
    ("左上", "upper left"),
    ("右下", "lower right"),
    ("左下", "lower left"),
    ("上中", "upper center"),
    ("下中", "lower center"),
    ("居中", "best"),
]

SINGLE_FRAME_MODES = [
    ("手动选择时刻", "manual"),
    ("最大降雨时刻", "max_rain"),
    ("最高水位时刻", "max_depth"),
]

GRID_TICK_COUNT = 5
GRID_LABEL_FONTSIZE = 10
CB12_LABEL = "降雨 / 累计降雨量（mm）"
CB22_LABEL = "淹没深度（m）"
LEFT_MARGIN = 0.07
GAP_COL12 = 0.012
GAP_COL23 = 0.070
CBAR_GAP = -0.008
CBAR_WIDTH = 0.006
CBAR_LABEL_OFFSET = 5.0
AX13_YLABEL_PAD = 4
AX13R_YLABEL_PAD = 10
AX23_YLABEL_PAD = 4
AX13_FLOW_HEIGHT_RATIO = 0.65
AX13_RAIN_HEIGHT_RATIO = 0.25
COLOR_PHYSICAL_LINE = "#1f77b4"
COLOR_MODEL_LINE = "#ff7f0e"
COLOR_RAIN_BAR = "#4c78a8"
COLOR_MEASURED_LINE = "red"
MEASURED_LINE_WIDTH = 2.6
MEASURED_TEXT_OFFSET = 0.01
DEFAULT_PHYSICAL_MODEL_NAME = "参考结果"
DEFAULT_AI_MODEL_NAME = "水文水动力代理模型"
MODEL_PHYSICAL_LABEL = DEFAULT_PHYSICAL_MODEL_NAME
MODEL_AI_LABEL = DEFAULT_AI_MODEL_NAME
GIF_FRAME_SECONDS_DEFAULT = 1.0


@dataclass
class PlotOptions:
    section_path: Path
    event_name: str
    start_time: datetime
    physical_result: Path
    model_result: Path
    titles: list[str]
    legend_locs: list[str]
    flood_peak_flow: Optional[float]
    surveyed_max_depth: Optional[float]
    single_frame_mode: str
    single_frame_time: Optional[datetime]
    physical_model_name: str
    ai_model_name: str
    language: str


__all__ = [
    "AX13_FLOW_HEIGHT_RATIO",
    "AX13_RAIN_HEIGHT_RATIO",
    "AX13_YLABEL_PAD",
    "AX13R_YLABEL_PAD",
    "AX23_YLABEL_PAD",
    "CB12_LABEL",
    "CB22_LABEL",
    "CBAR_GAP",
    "CBAR_LABEL_OFFSET",
    "CBAR_WIDTH",
    "COLOR_MEASURED_LINE",
    "COLOR_MODEL_LINE",
    "COLOR_PHYSICAL_LINE",
    "COLOR_RAIN_BAR",
    "DEFAULT_AI_MODEL_NAME",
    "DEFAULT_PHYSICAL_MODEL_NAME",
    "GAP_COL12",
    "GAP_COL23",
    "GIF_FRAME_SECONDS_DEFAULT",
    "GRID_LABEL_FONTSIZE",
    "GRID_TICK_COUNT",
    "LEFT_MARGIN",
    "LEGEND_LOCS",
    "MEASURED_LINE_WIDTH",
    "MEASURED_TEXT_OFFSET",
    "MODEL_AI_LABEL",
    "MODEL_PHYSICAL_LABEL",
    "PlotOptions",
    "SINGLE_FRAME_MODES",
]
