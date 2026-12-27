"""Coruscant Atmospheric Model — modular climate modeling and diagnostics package."""

from coruscant_atmos.constants import (
    DAY_SECONDS,
    DIAGNOSTIC_NAMES,
    DIAGNOSTIC_UNITS,
    YEAR_DAYS,
    DiagnosticIndex,
    StateIndex,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "DAY_SECONDS",
    "YEAR_DAYS",
    "StateIndex",
    "DiagnosticIndex",
    "DIAGNOSTIC_NAMES",
    "DIAGNOSTIC_UNITS",
]
