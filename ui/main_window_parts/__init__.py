"""Stateless behavior mixins composed by :class:`ui.main_window.MainWindow`."""

from ui.main_window_parts.data_preparation import DataPreparationMixin
from ui.main_window_parts.forecast_execution import ForecastExecutionMixin
from ui.main_window_parts.result_interaction import ResultInteractionMixin

__all__ = [
    "DataPreparationMixin",
    "ForecastExecutionMixin",
    "ResultInteractionMixin",
]
