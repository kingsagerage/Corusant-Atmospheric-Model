"""Unit tests for Physics V2 configuration, urban canyon optics, and validation."""

from __future__ import annotations

import pytest

from coruscant_atmos.physics_v2.config import (
    SURFACES,
    VARIANTS,
    default_config,
    expand_members,
    production_config,
    refinement_configs,
    validate_config,
)


def test_default_and_production_configs_validate() -> None:
    cfg = validate_config(default_config())
    assert len(expand_members(cfg)) == len(SURFACES) * len(VARIANTS) * 2 == 78

    prod = validate_config(production_config())
    assert prod["nlat"] == 144
    assert prod["dt"] == 450
    assert prod["radiation_levels"] == 48


def test_urban_canyon_effective_albedos_are_darker_than_material() -> None:
    for surf in SURFACES.values():
        assert 0.0 < surf.sky_view_factor < 1.0
        assert 0.0 < surf.effective_canyon_albedo < surf.albedo
    assert SURFACES["high_density_residential"].effective_canyon_albedo == pytest.approx(
        0.1211, abs=1e-3
    )
    assert SURFACES["commercial"].effective_canyon_albedo == pytest.approx(0.1647, abs=1e-3)
    assert SURFACES["low_density_residential"].effective_canyon_albedo == pytest.approx(
        0.1566, abs=1e-3
    )


def test_expand_members_alternates_control_and_heated() -> None:
    members = expand_members(default_config())
    for i in range(0, len(members), 2):
        ctrl, heat = members[i], members[i + 1]
        assert not ctrl.heated and heat.heated
        assert ctrl.waste == 0.0
        assert heat.waste == SURFACES[heat.surface].waste
        assert ctrl.surface == heat.surface and ctrl.variant == heat.variant


def test_validate_rejects_v1_grey_keys() -> None:
    cfg = default_config()
    cfg["dry_optical_depth"] = 0.85
    with pytest.raises(ValueError, match="V1 grey-radiation"):
        validate_config(cfg)


def test_validate_enforces_cfl_stability_bound() -> None:
    cfg = default_config(nlat=288, dt=900)
    with pytest.raises(ValueError, match="CFL"):
        validate_config(cfg)


def test_validate_rejects_bad_albedo_ordering_and_missing_central() -> None:
    cfg = default_config()
    cfg["snow_albedo_cold"] = 0.2
    with pytest.raises(ValueError, match="albedo"):
        validate_config(cfg)

    cfg2 = default_config(variants=["water_low"])
    with pytest.raises(ValueError, match="central"):
        validate_config(cfg2)


def test_refinement_configs_generate_five_valid_experiments() -> None:
    refs = dict(refinement_configs(production_config()))
    assert set(refs) == {
        "reference",
        "double_radiation_levels",
        "half_dt",
        "double_latitude",
        "half_radiation_interval",
    }
    assert refs["double_radiation_levels"]["radiation_levels"] == 96
    assert refs["half_dt"]["dt"] == 225
    assert refs["double_latitude"]["nlat"] == 288
    assert refs["half_radiation_interval"]["radiation_seconds"] == 5400
