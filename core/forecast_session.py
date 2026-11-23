"""In-memory state for the forecast currently displayed by the application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class ForecastSession:
    """Own the mutable result state that used to be scattered on the controller."""

    input_path: Optional[Path] = None
    forecast_path: Optional[Path] = None
    forecast: Optional[np.ndarray] = None
    static: Optional[np.ndarray] = None
    rainfall: Optional[np.ndarray] = None
    grid_meta: Optional[Dict[str, Any]] = None

    def replace(
        self,
        *,
        input_path: Optional[Path],
        forecast_path: Path,
        forecast: np.ndarray,
        static: Optional[np.ndarray],
        rainfall: Optional[np.ndarray],
        grid_meta: Optional[Dict[str, Any]],
    ) -> None:
        """Replace the current result atomically from the caller's perspective."""

        self.input_path = Path(input_path) if input_path is not None else None
        self.forecast_path = Path(forecast_path)
        self.forecast = np.asarray(forecast)
        self.static = None if static is None else np.asarray(static)
        self.rainfall = None if rainfall is None else np.asarray(rainfall)
        self.grid_meta = None if grid_meta is None else dict(grid_meta)

    def require_forecast(self) -> np.ndarray:
        """Return the current forecast, loading the persisted array on demand."""

        if self.forecast is None:
            if self.forecast_path is None or not self.forecast_path.exists():
                raise RuntimeError("No forecast result is currently available.")
            self.forecast = np.load(self.forecast_path).astype(np.float32, copy=False)
        return self.forecast
