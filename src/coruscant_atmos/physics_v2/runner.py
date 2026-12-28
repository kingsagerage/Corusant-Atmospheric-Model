"""Campaign runner, wall-time budget tracking, and numerical refinement qualification."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coruscant_atmos.constants import (
    DAY_SECONDS,
    DIAGNOSTIC_NAMES,
    MONTH_SECONDS,
    YEAR_DAYS,
    DiagnosticIndex,
)
from coruscant_atmos.io_utils import (
    atomic_write_bytes,
    atomic_write_json,
    json_digest,
    npz_bytes,
    sealed_read,
    sealed_save,
    utc_now_iso,
)
from coruscant_atmos.physics_v2.archive import PhysicsArchive, case_path, physics_source_digest
from coruscant_atmos.physics_v2.config import (
    PhysicsV2Config,
    expand_members,
    refinement_configs,
    validate_config,
)
from coruscant_atmos.physics_v2.solver import (
    initial_state,
    integrate_days,
    inventories,
    verify_chunk,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class RefinementMetrics:
    """Two-year numerical refinement comparison metrics against acceptance thresholds."""

    max_monthly_global_temperature_difference_k: float
    zonal_temperature_rms_difference_k: float
    mean_surface_water_difference_kg_m2: float
    max_monthly_global_asr_difference_w_m2: float
    max_monthly_global_olr_difference_w_m2: float
    max_monthly_global_cloud_difference_kg_m2: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to plain dictionary."""
        return asdict(self)


def qualification_key(config: Mapping[str, Any]) -> str:
    """Return the unique qualification cache key for *config* and the current source."""
    return json_digest(
        {
            "source": physics_source_digest(),
            "config": dict(config),
            "protocol": "two_year_ssprk2_dt_grid_v1",
        }
    )


def saved_qualification(root: Path | str, config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Load an existing verified passing qualification report if present."""
    key = qualification_key(config)
    path = Path(root) / "qualification" / f"{key}.json"
    try:
        report = sealed_read(path)
    except (OSError, ValueError):
        return None
    if report.get("key") == key and report.get("passed") is True:
        return report
    return None


def campaign_status(root: Path | str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Inspect current completion percentage and qualification status for a campaign."""
    archive = PhysicsArchive(case_path(root, "century", config), config)
    saved = archive.load()
    step = int(saved[0]["step"]) if saved else 0
    return {
        "case": str(archive.root),
        "model_days": step * config["dt"] / DAY_SECONDS,
        "target_days": config["years"] * YEAR_DAYS,
        "percent": 100.0 * step / archive.final_step,
        "complete": step == archive.final_step,
        "qualification_saved": saved_qualification(root, config) is not None,
    }


def comparison_metrics(reference: FloatArray, candidate: FloatArray) -> RefinementMetrics:
    """Compare final-year monthly diagnostics between a reference and refined integration."""
    if candidate.shape[-1] == 2 * reference.shape[-1]:
        candidate = candidate.reshape(*candidate.shape[:-1], reference.shape[-1], 2).mean(axis=-1)
    if reference.shape != candidate.shape:
        raise ValueError(f"Refinement data shapes differ: {reference.shape} vs {candidate.shape}")

    ref = reference[-12:]
    cand = candidate[-12:]
    temp_diff = (
        cand[:, DiagnosticIndex.SURFACE_TEMPERATURE] - ref[:, DiagnosticIndex.SURFACE_TEMPERATURE]
    )
    max_t = float(np.max(np.abs(temp_diff.mean(axis=-1))))
    rms_t = float(np.sqrt(np.mean(temp_diff**2)))
    water_diff = float(
        np.mean(
            np.abs(cand[:, DiagnosticIndex.SURFACE_WATER] - ref[:, DiagnosticIndex.SURFACE_WATER])
        )
    )
    asr_diff = float(
        np.max(
            np.abs(
                (
                    cand[:, DiagnosticIndex.ABSORBED_SOLAR] - ref[:, DiagnosticIndex.ABSORBED_SOLAR]
                ).mean(axis=-1)
            )
        )
    )
    olr_diff = float(
        np.max(
            np.abs(
                (
                    cand[:, DiagnosticIndex.OUTGOING_LONGWAVE]
                    - ref[:, DiagnosticIndex.OUTGOING_LONGWAVE]
                ).mean(axis=-1)
            )
        )
    )
    cloud_diff = float(
        np.max(
            np.abs(
                (
                    cand[:, DiagnosticIndex.CLOUD_CONDENSATE]
                    - ref[:, DiagnosticIndex.CLOUD_CONDENSATE]
                ).mean(axis=-1)
            )
        )
    )
    passed = bool(
        asr_diff <= 2.0
        and olr_diff <= 2.0
        and cloud_diff <= 0.05
        and max_t <= 0.5
        and rms_t <= 1.0
        and water_diff <= 5.0
    )
    return RefinementMetrics(
        max_monthly_global_temperature_difference_k=max_t,
        zonal_temperature_rms_difference_k=rms_t,
        mean_surface_water_difference_kg_m2=water_diff,
        max_monthly_global_asr_difference_w_m2=asr_diff,
        max_monthly_global_olr_difference_w_m2=olr_diff,
        max_monthly_global_cloud_difference_kg_m2=cloud_diff,
        passed=passed,
    )


class ComputeBudget:
    """Tracks cumulative active wall-clock seconds across resumed sessions."""

    def __init__(
        self,
        root: Path | str,
        *,
        days: float | None = 30.0,
        safety_factor: float = 1.5,
    ) -> None:
        if days is not None and not 0.0 < days <= 30.0:
            raise ValueError("Budget days must be in (0, 30] or None to disable cap")
        if safety_factor < 1.0:
            raise ValueError("safety_factor must be >= 1.0")
        self.root = Path(root)
        self.days = days
        self.safety = safety_factor
        self.started = time.monotonic()
        self.session = uuid.uuid4().hex
        self.path = self.root / "runtime" / f"{self.session}.json"
        self.previous = 0.0
        if self.path.parent.exists():
            for existing in self.path.parent.glob("*.json"):
                self.previous += float(sealed_read(existing)["elapsed_seconds"])
        self.update()

    @property
    def used_seconds(self) -> float:
        """Total recorded active compute seconds across all sessions."""
        return self.previous + (time.monotonic() - self.started)

    def update(self) -> None:
        """Persist current session elapsed wall time atomically."""
        sealed_save(
            self.path,
            {
                "elapsed_seconds": time.monotonic() - self.started,
                "updated_utc": utc_now_iso(),
            },
        )

    def check(
        self,
        remaining_steps: int | None = None,
        seconds_per_step: float | None = None,
    ) -> float | None:
        """Update elapsed time and enforce the wall-time cap if enabled."""
        self.update()
        forecast: float | None = None
        if remaining_steps is not None and seconds_per_step is not None:
            forecast = self.safety * remaining_steps * seconds_per_step
        if self.days is None:
            return forecast
        remaining = self.days * DAY_SECONDS - self.used_seconds
        if remaining <= 0.0 or (forecast is not None and forecast > remaining):
            estimate = (
                "unknown"
                if forecast is None
                else f"{forecast / DAY_SECONDS:.2f} days including the safety factor"
            )
            raise RuntimeError(
                f"Compute-budget gate: {remaining / DAY_SECONDS:.2f} recorded days remain; "
                f"forecast is {estimate}. Accepted checkpoints are preserved."
            )
        return forecast


def run_local_experiment(
    root: Path | str,
    label: str,
    config: Mapping[str, Any],
    radiation: Callable[[FloatArray, float], FloatArray],
    *,
    max_days: int | None = None,
    allow_fixtures: bool = False,
    budget: ComputeBudget | None = None,
) -> PhysicsArchive:
    """Run or resume a verified pure-NumPy experiment with atomic daily checkpoints."""
    validated = validate_config(config)
    archive = PhysicsArchive(
        case_path(root, label, validated), validated, allow_fixtures=allow_fixtures
    )
    saved = archive.load()
    if saved is not None:
        record, arrays = saved
        step = int(record["step"])
        state = arrays["state"]
        pending = arrays["pending"]
        baseline = {k: arrays[f"baseline_{k}"] for k in ("energy", "water", "external")}
    else:
        state = initial_state(validated)
        baseline = inventories(state)
        step = 0
        pending = np.zeros(
            (len(DIAGNOSTIC_NAMES), len(expand_members(validated)), validated["nlat"]),
            dtype=np.float64,
        )
        archive.commit(0, state, pending, baseline)

    dt = int(validated["dt"])
    steps_per_day = DAY_SECONDS // dt
    target_step = archive.final_step
    if max_days is not None:
        target_step = min(target_step, step + max_days * steps_per_day)

    while step < target_step:
        day_start = time.monotonic()
        after, integral, bad, low, high, min_water = integrate_days(
            state, step, validated, radiation, days=1
        )
        new_step = step + steps_per_day
        try:
            audit = verify_chunk(state, after, bad, validated, baseline, new_step * dt, DAY_SECONDS)
        except RuntimeError as err:
            failed = archive.root / "rejected" / f"{new_step:012d}_{uuid.uuid4().hex[:10]}"
            atomic_write_bytes(
                failed.with_suffix(".npz"),
                npz_bytes(
                    state=after,
                    bad_stage_count=bad,
                    minimum_temperature=low,
                    maximum_temperature=high,
                    minimum_water=min_water,
                ),
            )
            atomic_write_json(
                failed.with_suffix(".json"),
                {
                    "reason": str(err),
                    "step": new_step,
                    "members": [m.to_dict() for m in expand_members(validated)],
                    "accepted": False,
                    "time": utc_now_iso(),
                },
            )
            raise

        pending = pending + integral
        monthly: FloatArray | None = None
        if (new_step * dt) % MONTH_SECONDS == 0:
            monthly = pending / MONTH_SECONDS
            pending = np.zeros_like(pending)
        archive.commit(
            new_step, after, pending, baseline, month_mean=monthly, checks=audit.to_dict()
        )
        step = new_step
        state = after
        if budget is not None:
            elapsed_day = time.monotonic() - day_start
            budget.check(
                remaining_steps=target_step - step,
                seconds_per_step=elapsed_day / steps_per_day,
            )

    return archive


def qualify_numerics(
    root: Path | str,
    config: Mapping[str, Any],
    runner: Callable[[Path | str, str, PhysicsV2Config], PhysicsArchive],
) -> dict[str, Any]:
    """Execute the five 2-year numerical refinement gates using *runner*."""
    cached = saved_qualification(root, config)
    if cached is not None:
        return cached

    cases: dict[str, PhysicsArchive] = {}
    data: dict[str, FloatArray] = {}
    results: dict[str, dict[str, Any]] = {}
    pairs = (
        ("radiation_grid_comparison", "reference", "double_radiation_levels"),
        ("timestep_comparison", "reference", "half_dt"),
        ("latitude_comparison", "half_dt", "double_latitude"),
        ("radiation_interval_comparison", "reference", "half_radiation_interval"),
    )
    key = qualification_key(config)
    path = Path(root) / "qualification" / f"{key}.json"
    report: dict[str, Any] = {}

    for name, settings in refinement_configs(config):
        cases[name] = runner(root, f"numerical_{name}", settings)
        data[name] = cases[name].load_monthly_means()
        for label, left, right in pairs:
            if label in results or left not in data or right not in data:
                continue
            metrics = comparison_metrics(data[left], data[right])
            results[label] = metrics.to_dict()
            report = {
                "key": key,
                "passed": len(results) == len(pairs) and all(r["passed"] for r in results.values()),
                "source": physics_source_digest(),
                "time": utc_now_iso(),
                **results,
                "case_paths": {n: str(a.root) for n, a in cases.items()},
                "interpretation": (
                    "Two-year central-case numerical comparisons; "
                    "not physical validation or century stability."
                ),
            }
            sealed_save(path, report)
            if not metrics.passed:
                raise RuntimeError(
                    f"Numerical refinement gate failed: {label}. Report saved at {path}."
                )
    return report
