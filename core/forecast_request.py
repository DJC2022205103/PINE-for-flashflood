from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


ForecastRunMode = Literal["serial", "parallel"]


@dataclass(frozen=True)
class ForecastBatchRequest:
    """Complete, immutable snapshot of one UI forecast submission."""

    input_paths: tuple[Path, ...]
    forecast_steps: int
    model_name: str
    execution_mode: str
    overwrite_output: bool
    run_mode: ForecastRunMode
    max_workers: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "input_paths", tuple(Path(path) for path in self.input_paths)
        )
        if not self.input_paths:
            raise ValueError("ForecastBatchRequest requires at least one input path.")
        if self.forecast_steps < 1:
            raise ValueError("forecast_steps must be at least 1.")
        if self.run_mode not in ("serial", "parallel"):
            raise ValueError(f"Unsupported forecast run mode: {self.run_mode!r}")
        if self.max_workers < 1:
            raise ValueError("max_workers must be at least 1.")
        if self.run_mode == "parallel" and self.max_workers > len(self.input_paths):
            raise ValueError("max_workers cannot exceed the number of input paths.")
