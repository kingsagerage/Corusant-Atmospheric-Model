"""Shared pytest fixtures for the Coruscant Atmospheric Model test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from coruscant_atmos.physics_v2.config import PhysicsV2Config, default_config


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def fast_v2_config() -> PhysicsV2Config:
    """Return a small, fast Physics V2 config suitable for unit & conservation tests."""
    return default_config(
        years=1,
        nlat=12,
        dt=900,
        radiation_levels=24,
        surfaces=["high_density_residential"],
        variants=["central", "water_low"],
    )
