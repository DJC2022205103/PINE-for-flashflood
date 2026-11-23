"""Runtime capability detection for rain-gauge table formats.

CSV is the release baseline and uses only the Python standard library. Excel
support is optional because pandas and its workbook engines are intentionally
not part of the validated desktop runtime.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Callable, Optional


ModuleFinder = Callable[[str], Optional[object]]
SUPPORTED_RAIN_TABLE_SUFFIXES = (".csv", ".xlsx", ".xls")
_EXCEL_REQUIREMENTS = {
    ".xlsx": ("pandas", "openpyxl"),
    ".xls": ("pandas", "xlrd"),
}


@dataclass(frozen=True)
class RainTableCapabilities:
    """Installed readers that can be used without changing the environment."""

    pandas_available: bool
    openpyxl_available: bool
    xlrd_available: bool

    @property
    def supported_suffixes(self) -> tuple[str, ...]:
        suffixes = [".csv"]
        if self.pandas_available and self.openpyxl_available:
            suffixes.append(".xlsx")
        if self.pandas_available and self.xlrd_available:
            suffixes.append(".xls")
        return tuple(suffixes)

    @property
    def excel_available(self) -> bool:
        return len(self.supported_suffixes) > 1

    def missing_dependencies(self, suffix: str) -> tuple[str, ...]:
        normalized = suffix.lower()
        requirements = _EXCEL_REQUIREMENTS.get(normalized, ())
        availability = {
            "pandas": self.pandas_available,
            "openpyxl": self.openpyxl_available,
            "xlrd": self.xlrd_available,
        }
        return tuple(name for name in requirements if not availability[name])


def _module_available(module_name: str, finder: ModuleFinder) -> bool:
    try:
        return finder(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def detect_rain_table_capabilities(
    finder: ModuleFinder = importlib.util.find_spec,
) -> RainTableCapabilities:
    """Inspect optional table readers without importing their heavy modules."""

    return RainTableCapabilities(
        pandas_available=_module_available("pandas", finder),
        openpyxl_available=_module_available("openpyxl", finder),
        xlrd_available=_module_available("xlrd", finder),
    )


def rain_table_file_filter(capabilities: Optional[RainTableCapabilities] = None) -> str:
    """Return a Qt file filter advertising only formats that can be opened."""

    installed = capabilities or detect_rain_table_capabilities()
    patterns = " ".join(f"*{suffix}" for suffix in installed.supported_suffixes)
    label = "Rain table" if installed.excel_available else "Rain table - CSV only"
    return f"{label} ({patterns});;All files (*.*)"


def excel_support_error(suffix: str, capabilities: RainTableCapabilities) -> str:
    """Build a precise, actionable error for an unavailable Excel reader."""

    normalized = suffix.lower()
    if normalized not in _EXCEL_REQUIREMENTS:
        raise ValueError(f"Not an Excel rain-table suffix: {suffix}")
    missing = capabilities.missing_dependencies(normalized)
    missing_text = ", ".join(missing) if missing else "the required Excel reader"
    return (
        f"Reading {normalized} rain tables is unavailable because {missing_text} "
        "is not installed. Save the workbook as CSV, which is supported by the "
        "release runtime."
    )
