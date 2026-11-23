"""Centralized project and frozen-runtime path resolution."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from settings import (
    DEFAULT_FORECAST_FILENAME,
    MODEL_FILE_GLOB,
)


IS_FROZEN = bool(getattr(sys, "frozen", False))
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])).resolve()
RUNTIME_ROOT_ENV = "PINE_RUNTIME_ROOT"
_runtime_root_text = os.environ.get(RUNTIME_ROOT_ENV, "").strip()
BASE_DIR = (
    Path(_runtime_root_text).expanduser().resolve()
    if _runtime_root_text
    else Path(sys.executable).resolve().parent
    if IS_FROZEN
    else Path(__file__).resolve().parents[1]
)
UI_DIR = BUNDLE_DIR / "ui"
CORE_DIR = BUNDLE_DIR / "core"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
LOCAL_DATASET_DIR = BASE_DIR / "local_dataset"
TEMP_DIR = BASE_DIR / "temp"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
EXAMPLES_DIR = DATA_DIR / "examples"
CROSS_SECTIONS_DIR = DATA_DIR / "cross_sections"
POINTS_DIR = DATA_DIR / "points"
LOG_DIR = BASE_DIR / "logs"
BUILD_DIR = BASE_DIR / "build"
RESOURCES_DIR = UI_DIR / "resources"
ICON_PATH = RESOURCES_DIR / "icon.png"
MODEL_PATH = MODELS_DIR / "final.onnx"
MODEL_META_PATH = MODELS_DIR / "model_meta.json"
NORMALIZATION_PATH = MODELS_DIR / "normalization.json"
STYLE_PATH = RESOURCES_DIR / "style.qss"
LOG_FILE = LOG_DIR / "app.log"
SAMPLE_INPUT_PATH = EXAMPLES_DIR / "sample_case"
DEFAULT_FORECAST_PATH = OUTPUT_DIR / DEFAULT_FORECAST_FILENAME
VENV_PYTHON = BASE_DIR / "venv" / "Scripts" / "python.exe"


def ensure_project_dirs() -> None:
    """Create only directories needed while the application is running."""
    for path in (
        INPUT_DIR,
        OUTPUT_DIR,
        EXAMPLES_DIR,
        CROSS_SECTIONS_DIR,
        POINTS_DIR,
        LOG_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
    LOG_FILE.touch(exist_ok=True)


__all__ = [name for name in globals() if name.isupper()] + ["ensure_project_dirs"]
