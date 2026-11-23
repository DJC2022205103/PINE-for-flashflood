"""Application logging configuration."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app_info import APP_ID
from app_runtime.paths import LOG_FILE


def get_app_logger(name: str = APP_ID, log_file: Path = LOG_FILE) -> logging.Logger:
    """Return one configured rotating logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if any(getattr(handler, "_flashflood_handler", False) for handler in logger.handlers):
        return logger

    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler._flashflood_handler = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger
