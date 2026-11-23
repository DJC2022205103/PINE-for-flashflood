"""Backward-compatible configuration facade.

New code should import identity from :mod:`app_info`, domain constants from
:mod:`settings`, and runtime paths/bootstrap helpers from :mod:`app_runtime`.
This module preserves the existing public API for legacy scripts.
"""

from app_info import APP_ID, APP_NAME, APP_VERSION, WINDOW_TITLE
from app_runtime.environment import (
    configure_geospatial_runtime_environment,
    validate_project_runtime_location,
)
from app_runtime.paths import *  # noqa: F401,F403
from settings import *  # noqa: F401,F403

__all__ = [name for name in globals() if name.isupper()] + [
    "configure_geospatial_runtime_environment",
    "validate_project_runtime_location",
    "ensure_project_dirs",
]
