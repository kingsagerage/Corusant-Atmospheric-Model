"""Coruscant Atmospheric Model — modular climate modeling and diagnostics package."""

from coruscant_atmos.constants import (
    DAY_SECONDS,
    DIAGNOSTIC_NAMES,
    DIAGNOSTIC_UNITS,
    YEAR_DAYS,
    DiagnosticIndex,
    FluxIndex,
    StateIndex,
)

__version__ = "2.0.0"

__all__ = [
    "DAY_SECONDS",
    "DIAGNOSTIC_NAMES",
    "DIAGNOSTIC_UNITS",
    "YEAR_DAYS",
    "DiagnosticIndex",
    "FluxIndex",
    "StateIndex",
    "__version__",
]
