"""Physical constants, calendar definitions, and prognostic/diagnostic indices."""

from __future__ import annotations

from enum import IntEnum

# Calendar constants (idealized 360-day circular orbit)
DAY_SECONDS: int = 86_400
YEAR_DAYS: int = 360
MONTH_DAYS: int = 30
YEAR_SECONDS: int = YEAR_DAYS * DAY_SECONDS
MONTH_SECONDS: int = MONTH_DAYS * DAY_SECONDS

# Thermodynamic & radiative constants (SI units)
FREEZING_TEMP_K: float = 273.15
STEFAN_BOLTZMANN: float = 5.670374419e-8  # W m^-2 K^-4
LATENT_HEAT_FUSION: float = 334_000.0  # J kg^-1
LATENT_HEAT_VAPORIZATION: float = 2_500_000.0  # J kg^-1
SPECIFIC_HEAT_ICE: float = 2_100.0  # J kg^-1 K^-1
SPECIFIC_HEAT_LIQUID: float = 4_180.0  # J kg^-1 K^-1
SPECIFIC_HEAT_VAPOR: float = 1_850.0  # J kg^-1 K^-1
SPECIFIC_HEAT_DRY_AIR: float = 1_004.0  # J kg^-1 K^-1
GAS_CONSTANT_VAPOR: float = 461.5  # J kg^-1 K^-1
TRIPLE_POINT_VAPOR_PRESSURE_PA: float = 611.2  # Pa


class StateIndex(IntEnum):
    """Indices along axis 0 of the 10-field Physics V2 prognostic state tensor."""

    SURFACE_ENTHALPY = 0  # HS: surface thermal + water phase enthalpy (J m^-2)
    MIDDLE_ENTHALPY = 1  # HM: middle urban layer enthalpy (J m^-2)
    DEEP_ENTHALPY = 2  # HD: deep urban layer enthalpy (J m^-2)
    LOWER_AIR_ENERGY = 3  # UL: lower atmosphere sensible + vapor + cloud enthalpy (J m^-2)
    UPPER_AIR_ENERGY = 4  # UU: upper atmosphere sensible enthalpy (J m^-2)
    SURFACE_WATER = 5  # W: total accessible surface water (liquid + ice, kg m^-2)
    COLUMN_VAPOR = 6  # V: atmospheric column water vapor (kg m^-2)
    EXTERNAL_ENERGY = 7  # EXT: time-integrated external heating (ASR - OLR + waste, J m^-2)
    CLOUD_CONDENSATE = 8  # CLOUD: prognostic atmospheric cloud condensate (kg m^-2)
    SNOW_WATER = 9  # SNOW: optical snow subset of surface ice (kg m^-2)


N_STATE: int = len(StateIndex)

ENERGY_STATE_INDICES: tuple[StateIndex, ...] = (
    StateIndex.SURFACE_ENTHALPY,
    StateIndex.MIDDLE_ENTHALPY,
    StateIndex.DEEP_ENTHALPY,
    StateIndex.LOWER_AIR_ENERGY,
    StateIndex.UPPER_AIR_ENERGY,
)


class FluxIndex(IntEnum):
    """Indices along axis 0 of the 5-field radiative flux tensor (W m^-2)."""

    SURFACE_NET = 0  # rs: net downward SW + LW flux at surface
    LOWER_AIR_NET = 1  # rl: net radiative convergence in lower atmospheric layer
    UPPER_AIR_NET = 2  # ru: net radiative convergence in upper atmospheric layer
    OUTGOING_LONGWAVE = 3  # olr: net upward LW flux at TOA
    ABSORBED_SOLAR = 4  # asr: net downward SW flux at TOA


N_FLUX: int = len(FluxIndex)


class DiagnosticIndex(IntEnum):
    """Indices along axis 0 of the 17-field Physics V2 diagnostic tensor."""

    SURFACE_TEMPERATURE = 0
    MIDDLE_TEMPERATURE = 1
    DEEP_TEMPERATURE = 2
    LOWER_AIR_TEMPERATURE = 3
    UPPER_AIR_TEMPERATURE = 4
    SURFACE_WATER = 5
    SURFACE_ICE = 6
    COLUMN_VAPOR = 7
    EVAPORATION = 8
    PRECIPITATION = 9
    CLOUD_FRACTION = 10
    ABSORBED_SOLAR = 11
    OUTGOING_LONGWAVE = 12
    NET_EXTERNAL_ENERGY = 13
    CLOUD_CONDENSATE = 14
    SNOW_WATER = 15
    SURFACE_ALBEDO = 16


DIAGNOSTIC_NAMES: tuple[str, ...] = (
    "surface_temperature",
    "middle_temperature",
    "deep_temperature",
    "lower_air_temperature",
    "upper_air_temperature",
    "surface_water",
    "surface_ice",
    "column_vapor",
    "evaporation",
    "precipitation",
    "cloud_fraction",
    "absorbed_solar",
    "outgoing_longwave",
    "net_external_energy",
    "cloud_condensate",
    "snow_water",
    "surface_albedo",
)

DIAGNOSTIC_UNITS: tuple[str, ...] = (
    "K",
    "K",
    "K",
    "K",
    "K",
    "kg m-2",
    "kg m-2",
    "kg m-2",
    "kg m-2 s-1",
    "kg m-2 s-1",
    "1",
    "W m-2",
    "W m-2",
    "W m-2",
    "kg m-2",
    "kg m-2",
    "1",
)
