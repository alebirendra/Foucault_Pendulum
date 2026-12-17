"""Automated scientific validation benchmarks.

The validation suite compares the numerical engine with independent
references:

* closed-form linear solutions,
* the exact elliptic-integral period of a planar pendulum,
* energy and length-constraint conservation,
* the analytical precession law ``d(alpha)/dt = -Omega sin(latitude)``,
* convergence order and solver-to-solver agreement.

Every reported value is computed when the suite runs.  No measured number is
hard-coded.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import platform
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy

from .analysis import estimate_precession, period_from_velocity_zero_crossings
from .models import create_model
from .parameters import PendulumParameters, SimulationConfig
from .physics import planar_pendulum_exact_period
from .simulation import SimulationResult, run_simulation
from .utils import (
    EARTH_ROTATION_RATE_RAD_S,
    SIDEREAL_DAY_S,
    Timer,
    ensure_directory,
)

__version__ = "1.0.0"


@dataclass
class BenchmarkResult:
    """One validation benchmark with its measured value and pass/fail status."""

    name: str
    category: str
    passed: bool
    expected: str
    measured: str
    error: str
    tolerance: str
    notes: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        """Return a flat row for tables."""
        return {
            "name": self.name,
            "category": self.category,
            "status": "PASS" if self.passed else "FAIL",
            "expected": self.expected,
            "measured": self.measured,
            "error": self.error,
            "tolerance": self.tolerance,
            "notes": self.notes,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    """Collection of benchmark results and provenance metadata."""

    results: list[BenchmarkResult]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def failed(self) -> int:
        return len(self.results) - self.passed

    @property
    def all_passed(self) -> bool:
        return self.failed == 0

    @property
    def pass_rate(self) -> float:
        return 1.0 if not self.results else self.passed / len(self.results)

    def to_dataframe(self) -> pd.DataFrame:
        """Tabular view of all benchmarks."""
        return pd.DataFrame([result.to_row() for result in self.results])

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary including summary, metadata, and raw metrics."""
        return {
            "summary": {
                "total": len(self.results),
                "passed": self.passed,
                "failed": self.failed,
                "pass_rate": self.pass_rate,
                "all_passed": self.all_passed,
            },
            "metadata": self.metadata,
            "results": [result.to_dict() for result in self.results],
        }

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialise to JSON; optionally write it to ``path``."""
        text = json.dumps(self.to_dict(), indent=2, default=_json_default)
        if path is not None:
            destination = Path(path)
            ensure_directory(destination.parent)
            destination.write_text(text, encoding="utf-8")
        return text

    def to_markdown(self, *, title: str = "Validation report") -> str:
        """Render a human-readable Markdown report with a results table."""
        lines: list[str] = [f"# {title}", ""]
        lines.append(
            f"**Summary:** {self.passed} of {len(self.results)} benchmarks passed "
            f"({100.0 * self.pass_rate:.1f}%)."
        )
        if self.metadata:
            lines.extend(["", "## Provenance", ""])
            for key, value in self.metadata.items():
                lines.append(f"- **{key}:** {value}")
        lines.extend(["", "## Benchmark results", ""])
        lines.append("| # | Benchmark | Category | Expected | Measured | Error | Tolerance | Status |")
        lines.append("|---:|---|---|---|---|---|---|---|")
        for index, result in enumerate(self.results, start=1):
            cells = [
                result.name,
                result.category,
                result.expected,
                result.measured,
                result.error,
                result.tolerance,
            ]
            cells = [cell.replace("|", "\\|") for cell in cells]
            status = "PASS" if result.passed else "**FAIL**"
            lines.append(
                f"| {index} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | "
                f"{cells[4]} | {cells[5]} | {status} |"
            )
        notes = [result for result in self.results if result.notes]
        if notes:
            lines.extend(["", "## Notes", ""])
            for result in notes:
                lines.append(f"- **{result.name}:** {result.notes}")
        lines.append("")
        return "\n".join(lines)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable.")


def _relative_error(measured: float, reference: float) -> float:
    if reference == 0.0:
        return abs(measured)
    return abs(measured - reference) / abs(reference)


def _sci(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}e}"


def _generic_metadata(duration_s: float) -> dict[str, Any]:
    return {
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "duration_s": f"{duration_s:.2f}",
    }


# ----------------------------------------------------------------------
# Linear-model benchmarks
# ----------------------------------------------------------------------
def _benchmark_linear_analytic() -> tuple[BenchmarkResult, dict[str, Any]]:
    parameters = PendulumParameters()
    config = SimulationConfig(
        duration_s=1800.0,
        sample_dt_s=0.1,
        method="dop853",
        rtol=1e-12,
        atol=1e-14,
    )
    result = run_simulation(parameters, config, "linear")
    model = create_model("linear", parameters)
    reference = model.analytic_state(result.t)
    amplitude = parameters.initial_horizontal_displacement_m
    position_error = float(
        np.max(
            np.hypot(
                result.state[:, 0] - reference[:, 0],
                result.state[:, 1] - reference[:, 1],
            )
        )
    )
    relative_position = position_error / amplitude
    velocity_scale = amplitude * parameters.linear_mode_frequency_rad_s
    velocity_error = float(
        np.max(
            np.hypot(
                result.state[:, 2] - reference[:, 2],
                result.state[:, 3] - reference[:, 3],
            )
        )
    )
    relative_velocity = velocity_error / velocity_scale
    tolerance = 1e-9
    details = {
        "max_position_error_m": position_error,
        "max_relative_position_error": relative_position,
        "max_velocity_error_m_s": velocity_error,
        "max_relative_velocity_error": relative_velocity,
        "nfev": result.solver_nfev,
        "nsteps": result.solver_nsteps,
    }
    benchmark = BenchmarkResult(
        name="Linear model vs closed-form solution (30 min)",
        category="Analytical",
        passed=relative_position < tolerance and relative_velocity < tolerance,
        expected="0 (closed-form state)",
        measured=f"max rel. position {_sci(relative_position)}, rel. velocity {_sci(relative_velocity)}",
        error=f"{_sci(relative_position)} (position)",
        tolerance=f"< {_sci(tolerance)} relative",
        notes=(
            "DOP853, rtol=1e-12, atol=1e-14. The closed-form solution uses the "
            "exact linear eigenfrequency sqrt(omega_0^2 + Omega_z^2)."
        ),
        metrics=details,
    )
    return benchmark, details


def _benchmark_rk4_convergence() -> tuple[BenchmarkResult, dict[str, Any]]:
    parameters = PendulumParameters()
    model = create_model("linear", parameters)
    amplitude = parameters.initial_horizontal_displacement_m
    velocity_scale = amplitude * parameters.linear_mode_frequency_rad_s
    duration = 400.0
    steps = np.array([0.2, 0.1, 0.05, 0.025])
    errors: list[float] = []
    for step in steps:
        config = SimulationConfig(
            duration_s=duration,
            sample_dt_s=duration,
            method="rk4",
            fixed_step_s=float(step),
            project_constraints=False,
        )
        result = run_simulation(parameters, config, "linear")
        reference = model.analytic_state(result.t[-1:])[0]
        numerator = result.state[-1]
        position_error = math.hypot(
            numerator[0] - reference[0], numerator[1] - reference[1]
        ) / amplitude
        velocity_error = math.hypot(
            numerator[2] - reference[2], numerator[3] - reference[3]
        ) / velocity_scale
        errors.append(math.hypot(position_error, velocity_error))
    error_array = np.asarray(errors, dtype=float)
    slope, _ = np.polyfit(np.log(steps), np.log(error_array), 1)
    tolerance = 0.05
    details = {
        "step_s": steps.tolist(),
        "relative_errors": error_array.tolist(),
        "fitted_order": float(slope),
        "reference_order": 4.0,
    }
    benchmark = BenchmarkResult(
        name="RK4 global error convergence order",
        category="Numerical convergence",
        passed=abs(float(slope) - 4.0) < tolerance,
        expected="4.0",
        measured=f"{slope:.4f}",
        error=_sci(abs(float(slope) - 4.0)),
        tolerance=f"|order - 4| < {tolerance}",
        notes=(
            "Normalised full-state error (position and velocity, with velocity "
            "scaled by the linear mode frequency) versus the closed-form linear "
            f"solution at t={duration:.0f} s for h = {', '.join(f'{h:g}' for h in steps)} s. "
            "Using all four state components avoids accidental cancellation of the "
            "phase error in one coordinate. A log-log least-squares fit gives the order."
        ),
        metrics=details,
    )
    return benchmark, details


def _benchmark_linear_energy() -> tuple[BenchmarkResult, dict[str, Any]]:
    parameters = PendulumParameters()
    config = SimulationConfig(
        duration_s=600.0,
        sample_dt_s=0.1,
        method="rk4",
        fixed_step_s=0.02,
        project_constraints=False,
    )
    result = run_simulation(parameters, config, "linear")
    drift = result.relative_energy_drift
    tolerance = 1e-7
    details = {
        "relative_energy_drift": drift,
        "max_energy_drift_J": result.max_energy_drift_J,
        "initial_oscillation_energy_J": float(result.oscillation_energy_J[0]),
    }
    benchmark = BenchmarkResult(
        name="Energy conservation, linear model (RK4, h=0.02 s, 10 min)",
        category="Physical consistency",
        passed=drift < tolerance,
        expected="0",
        measured=f"{_sci(drift)} relative drift",
        error=_sci(drift),
        tolerance=f"< {_sci(tolerance)} relative to initial oscillation energy",
        notes="The Coriolis term does no work, so kinetic plus spring energy is conserved.",
        metrics=details,
    )
    return benchmark, details


# ----------------------------------------------------------------------
# Nonlinear-model benchmarks
# ----------------------------------------------------------------------
def _run_long_nonlinear(parameters: PendulumParameters | None = None) -> SimulationResult:
    params = parameters if parameters is not None else PendulumParameters()
    config = SimulationConfig(
        duration_s=3600.0,
        sample_dt_s=0.1,
        method="dop853",
        rtol=1e-10,
        atol=1e-12,
        project_constraints=True,
    )
    return run_simulation(params, config, "nonlinear")


def _benchmark_nonlinear_precession(
    result: SimulationResult,
) -> tuple[list[BenchmarkResult], dict[str, Any]]:
    params = result.parameters
    precession = estimate_precession(
        result.t,
        result.x,
        result.y,
        period_s=params.natural_period_s,
        window_periods=2.0,
        discard_fraction=0.1,
    )
    expected_rate = params.precession_rate_rad_s
    relative_error = _relative_error(precession.rate_rad_s, expected_rate)
    tolerance = 2e-3
    precession_benchmark = BenchmarkResult(
        name="Nonlinear precession rate vs -Omega sin(latitude) (1 h)",
        category="Analytical",
        passed=relative_error < tolerance and precession.r_squared > 0.999,
        expected=f"{expected_rate:.9e} rad s^-1 ({params.precession_rate_deg_per_hour:.5f} deg h^-1)",
        measured=f"{precession.rate_rad_s:.9e} rad s^-1 ({precession.rate_deg_per_hour:.5f} deg h^-1)",
        error=f"{_sci(relative_error)} relative",
        tolerance=f"< {_sci(tolerance)} relative; R^2 > 0.999",
        notes=(
            "Amplitude 1 deg, L=10 m, Paris latitude. The remaining offset is the "
            "physical finite-amplitude correction of the nonlinear spherical pendulum "
            "(order theta_0^2) plus a small fit-window effect."
        ),
        metrics={
            "expected_rate_rad_s": expected_rate,
            "measured_rate_rad_s": precession.rate_rad_s,
            "relative_error": relative_error,
            "r_squared": precession.r_squared,
            "quality": precession.quality,
            "direction": precession.direction,
            "window_s": precession.window_s,
        },
    )

    energy_drift = result.relative_energy_drift
    energy_tolerance = 1e-8
    energy_benchmark = BenchmarkResult(
        name="Energy conservation, nonlinear model (DOP853, 1 h)",
        category="Physical consistency",
        passed=energy_drift < energy_tolerance,
        expected="0",
        measured=f"{_sci(energy_drift)} relative drift",
        error=_sci(energy_drift),
        tolerance=f"< {_sci(energy_tolerance)} relative to initial oscillation energy",
        notes=(
            "Energy is kinetic plus gravitational potential. Coriolis and constraint "
            "forces do no work; the optional centrifugal tidal term is off."
        ),
        metrics={
            "relative_energy_drift": energy_drift,
            "max_energy_drift_J": result.max_energy_drift_J,
            "initial_oscillation_energy_J": float(result.oscillation_energy_J[0]),
        },
    )

    constraint_error = float(np.max(result.constraint_error_m)) if result.constraint_error_m is not None else math.inf
    constraint_tolerance = 1e-12
    constraint_benchmark = BenchmarkResult(
        name="Length constraint after projection (1 h)",
        category="Physical consistency",
        passed=constraint_error < constraint_tolerance,
        expected="0",
        measured=f"{_sci(constraint_error)} m",
        error=_sci(constraint_error),
        tolerance=f"< {_sci(constraint_tolerance)} m",
        notes=(
            "Saved nonlinear states are projected onto |r| = L and r.v = 0. "
            "The unprojected solver drift is measured separately."
        ),
        metrics={
            "max_constraint_error_m": constraint_error,
            "min_tension_N": float(np.min(result.tension_N)) if result.tension_N is not None else None,
        },
    )
    return [precession_benchmark, energy_benchmark, constraint_benchmark], {
        "precession": precession.summary(),
        "energy_drift_relative": energy_drift,
        "constraint_error_m": constraint_error,
    }


def _benchmark_raw_constraint() -> tuple[BenchmarkResult, dict[str, Any]]:
    parameters = PendulumParameters()
    config = SimulationConfig(
        duration_s=600.0,
        sample_dt_s=0.1,
        method="dop853",
        rtol=1e-11,
        atol=1e-13,
        project_constraints=False,
    )
    result = run_simulation(parameters, config, "nonlinear")
    assert result.constraint_error_m is not None
    max_error = float(np.max(np.abs(np.linalg.norm(result.state[:, :3], axis=1) - parameters.length_m)))
    tolerance = 1e-8
    # Cross-check against the stored diagnostic array.
    max_error = max(max_error, float(np.max(result.constraint_error_m)))
    details = {"max_constraint_error_m": max_error, "duration_s": 600.0}
    benchmark = BenchmarkResult(
        name="Length constraint without projection (DOP853, 10 min)",
        category="Physical consistency",
        passed=max_error < tolerance,
        expected="0",
        measured=f"{_sci(max_error)} m",
        error=_sci(max_error),
        tolerance=f"< {_sci(tolerance)} m",
        notes=(
            "The equations of motion are integrated directly; no projection is applied. "
            "This measures the intrinsic drift of the DOP853 solution on the constraint manifold."
        ),
        metrics=details,
    )
    return benchmark, details


def _benchmark_planar_period() -> tuple[BenchmarkResult, dict[str, Any]]:
    amplitude_deg = 20.0
    length_m = 1.0
    gravity = 9.80665
    parameters = PendulumParameters(
        latitude_deg=0.0,
        length_m=length_m,
        gravity_m_s2=gravity,
        earth_rotation_rate_rad_s=0.0,
        amplitude_deg=amplitude_deg,
        azimuth_deg=0.0,
    )
    config = SimulationConfig(
        duration_s=60.0,
        sample_dt_s=0.01,
        method="dop853",
        rtol=1e-12,
        atol=1e-14,
        project_constraints=False,
    )
    result = run_simulation(parameters, config, "nonlinear")
    measured = period_from_velocity_zero_crossings(result.t, result.vx)
    expected = planar_pendulum_exact_period(length_m, gravity, math.radians(amplitude_deg))
    relative_error = _relative_error(measured["period_s"], expected)
    tolerance = 1e-8
    details = {
        "expected_period_s": expected,
        "measured_period_s": measured["period_s"],
        "period_std_s": measured["period_std_s"],
        "n_periods": measured["n_periods"],
        "relative_error": relative_error,
        "amplitude_deg": amplitude_deg,
    }
    benchmark = BenchmarkResult(
        name="Nonlinear planar period vs elliptic integral (20 deg)",
        category="Analytical",
        passed=relative_error < tolerance,
        expected=f"{expected:.12f} s",
        measured=f"{measured['period_s']:.12f} s",
        error=f"{_sci(relative_error)} relative",
        tolerance=f"< {_sci(tolerance)} relative",
        notes=(
            "With Omega=0 and motion released from rest in a vertical plane, the "
            "spherical model reduces exactly to the planar pendulum. The reference "
            "period is 4 sqrt(L/g) K(sin^2(theta_0/2)), evaluated by SciPy's ellipk. "
            f"Mean of {measured['n_periods']} periods; spacing of period estimates {measured['period_std_s']:.2e} s."
        ),
        metrics=details,
    )
    return benchmark, details


def _benchmark_nonlinear_small_angle_limit(
    nonlinear_result: SimulationResult,
) -> tuple[BenchmarkResult, dict[str, Any]]:
    parameters = nonlinear_result.parameters
    linear_model = create_model("linear", parameters)
    linear_state = linear_model.analytic_state(nonlinear_result.t)
    amplitude = parameters.initial_horizontal_displacement_m
    mask = nonlinear_result.t <= 600.0
    difference = np.hypot(
        nonlinear_result.x[mask] - linear_state[mask, 0],
        nonlinear_result.y[mask] - linear_state[mask, 1],
    )
    max_relative = float(np.max(difference) / amplitude)
    tolerance = 0.02
    details = {
        "duration_s": 600.0,
        "max_horizontal_difference_m": float(np.max(difference)),
        "max_relative_difference": max_relative,
        "amplitude_deg": parameters.amplitude_deg,
    }
    benchmark = BenchmarkResult(
        name="Nonlinear model approaches linear model at 1 deg (10 min)",
        category="Model consistency",
        passed=max_relative < tolerance,
        expected="0 as amplitude -> 0",
        measured=f"{_sci(max_relative)} relative to release displacement",
        error=_sci(max_relative),
        tolerance=f"< {tolerance} (2%)",
        notes=(
            "The 1 deg nonlinear trajectory is compared with the closed-form linear "
            "trajectory at the same saved times. The difference is dominated by the "
            "physical amplitude-dependent frequency shift -theta_0^2/16 and precession correction."
        ),
        metrics=details,
    )
    return benchmark, details


def _benchmark_equator_and_sweep() -> tuple[list[BenchmarkResult], dict[str, Any]]:
    base = PendulumParameters()
    results: list[BenchmarkResult] = []

    # Equator: exactly zero vertical rotation component.
    equator_params = PendulumParameters(latitude_deg=0.0)
    equator_config = SimulationConfig(
        duration_s=1800.0,
        sample_dt_s=0.1,
        method="dop853",
        rtol=1e-10,
        atol=1e-12,
    )
    equator_result = run_simulation(equator_params, equator_config, "linear")
    equator_fit = estimate_precession(
        equator_result.t,
        equator_result.x,
        equator_result.y,
        period_s=equator_params.natural_period_s,
    )
    equator_rate = abs(equator_fit.rate_rad_s)
    equator_tolerance = 1e-10
    equator_benchmark = BenchmarkResult(
        name="Zero precession at the equator (linear, 30 min)",
        category="Symmetry",
        passed=equator_rate < equator_tolerance,
        expected="0 rad s^-1",
        measured=f"{equator_rate:.3e} rad s^-1",
        error=f"{equator_rate:.3e} rad s^-1 (absolute)",
        tolerance=f"< {equator_tolerance:.0e} rad s^-1",
        notes="At latitude 0, Omega_z = Omega sin(0) = 0 and the linear horizontal equations decouple.",
        metrics={"absolute_rate_rad_s": equator_rate, "r_squared": equator_fit.r_squared},
    )
    results.append(equator_benchmark)

    latitudes = [-90.0, -60.0, -30.0, 30.0, 60.0, 90.0]
    sweep_rows: list[dict[str, float]] = []
    relative_errors: list[float] = []
    for latitude in latitudes:
        params = PendulumParameters(latitude_deg=latitude)
        config = SimulationConfig(
            duration_s=1800.0,
            sample_dt_s=0.2,
            method="dop853",
            rtol=1e-10,
            atol=1e-12,
        )
        result = run_simulation(params, config, "linear")
        fit = estimate_precession(
            result.t,
            result.x,
            result.y,
            period_s=params.natural_period_s,
        )
        expected = params.precession_rate_rad_s
        rel = _relative_error(fit.rate_rad_s, expected)
        relative_errors.append(rel)
        sweep_rows.append(
            {
                "latitude_deg": latitude,
                "expected_rate_rad_s": expected,
                "measured_rate_rad_s": fit.rate_rad_s,
                "relative_error": rel,
                "r_squared": fit.r_squared,
            }
        )
    max_relative = max(relative_errors)
    sweep_tolerance = 1e-3
    sweep_benchmark = BenchmarkResult(
        name="Precession-rate latitude sweep (linear, 6 latitudes)",
        category="Symmetry",
        passed=max_relative < sweep_tolerance,
        expected="-Omega sin(latitude) at every latitude",
        measured=f"maximum relative error {_sci(max_relative)}",
        error=f"{_sci(max_relative)} (maximum over sweep)",
        tolerance=f"< {_sci(sweep_tolerance)} relative",
        notes=(
            "DOP853 at 30 min per latitude, 0.2 s samples. The fit returns the sign "
            "automatically: clockwise in the north, counter-clockwise in the south."
        ),
        metrics={"latitudes": sweep_rows, "max_relative_error": max_relative},
    )
    results.append(sweep_benchmark)
    return results, {"equator_absolute_rate_rad_s": equator_rate, "latitude_sweep": sweep_rows}


def _benchmark_solver_agreement() -> tuple[BenchmarkResult, dict[str, Any]]:
    parameters = PendulumParameters()
    duration = 300.0
    sample_dt = 0.05
    reference_config = SimulationConfig(
        duration_s=duration,
        sample_dt_s=sample_dt,
        method="dop853",
        rtol=1e-11,
        atol=1e-13,
        project_constraints=True,
    )
    rk4_config = SimulationConfig(
        duration_s=duration,
        sample_dt_s=sample_dt,
        method="rk4",
        fixed_step_s=0.005,
        project_constraints=True,
    )
    reference = run_simulation(parameters, reference_config, "nonlinear")
    rk4 = run_simulation(parameters, rk4_config, "nonlinear")
    amplitude = parameters.initial_horizontal_displacement_m
    difference = np.hypot(rk4.x - reference.x, rk4.y - reference.y)
    max_relative = float(np.max(difference) / amplitude)
    tolerance = 1e-5
    details = {
        "duration_s": duration,
        "rk4_step_s": 0.005,
        "max_horizontal_difference_m": float(np.max(difference)),
        "max_relative_difference": max_relative,
        "rk4_nfev": rk4.solver_nfev,
        "dop853_nfev": reference.solver_nfev,
    }
    benchmark = BenchmarkResult(
        name="Nonlinear RK4 vs DOP853 trajectory agreement (5 min)",
        category="Solver comparison",
        passed=max_relative < tolerance,
        expected="0 as h -> 0 (DOP853 is the independent reference)",
        measured=f"{_sci(max_relative)} relative to release displacement",
        error=_sci(max_relative),
        tolerance=f"< {_sci(tolerance)} relative",
        notes=(
            "RK4 with h=0.005 s and projection after every substep is compared with "
            "DOP853 at rtol=1e-11. The two solvers use unrelated error estimators."
        ),
        metrics=details,
    )
    return benchmark, details


def _benchmark_pole_period() -> tuple[BenchmarkResult, dict[str, Any]]:
    pole = PendulumParameters(latitude_deg=90.0)
    measured = pole.precession_period_s
    relative_error = _relative_error(measured, SIDEREAL_DAY_S)
    tolerance = 1e-12
    details = {
        "measured_period_s": measured,
        "sidereal_day_s": SIDEREAL_DAY_S,
        "relative_error": relative_error,
        "rotation_rate_rad_s": EARTH_ROTATION_RATE_RAD_S,
    }
    benchmark = BenchmarkResult(
        name="Precession period at the pole equals one sidereal day",
        category="Formula / units",
        passed=relative_error < tolerance,
        expected=f"{SIDEREAL_DAY_S:.4f} s (sidereal day)",
        measured=f"{measured:.4f} s",
        error=_sci(relative_error),
        tolerance=f"< {_sci(tolerance)} relative",
        notes=(
            "Exact consistency check of the parameter layer: at phi=90 deg, "
            "2*pi/(Omega sin phi) = 2*pi/Omega = sidereal day 86164.0905 s. "
            "The solar day (86400 s) is not the rotation period used here."
        ),
        metrics=details,
    )
    return benchmark, details


# ----------------------------------------------------------------------
# Suite runner
# ----------------------------------------------------------------------
def run_validation_suite() -> ValidationReport:
    """Run every validation benchmark and return a structured report.

    The complete suite takes roughly 10-20 seconds on a modern laptop.  It
    runs real simulations with fixed seeds (there is no randomness).
    """
    results: list[BenchmarkResult] = []
    with Timer() as total_timer:
        analytic_benchmark, _ = _benchmark_linear_analytic()
        results.append(analytic_benchmark)

        convergence_benchmark, _ = _benchmark_rk4_convergence()
        results.append(convergence_benchmark)

        energy_benchmark, _ = _benchmark_linear_energy()
        results.append(energy_benchmark)

        nonlinear_long = _run_long_nonlinear()
        nonlinear_benchmarks, _ = _benchmark_nonlinear_precession(nonlinear_long)
        results.extend(nonlinear_benchmarks)

        small_angle_benchmark, _ = _benchmark_nonlinear_small_angle_limit(nonlinear_long)
        results.append(small_angle_benchmark)

        raw_constraint_benchmark, _ = _benchmark_raw_constraint()
        results.append(raw_constraint_benchmark)

        planar_benchmark, _ = _benchmark_planar_period()
        results.append(planar_benchmark)

        equator_sweep_benchmarks, _ = _benchmark_equator_and_sweep()
        results.extend(equator_sweep_benchmarks)

        agreement_benchmark, _ = _benchmark_solver_agreement()
        results.append(agreement_benchmark)

        pole_benchmark, _ = _benchmark_pole_period()
        results.append(pole_benchmark)

    metadata = _generic_metadata(total_timer.elapsed_s)
    metadata["model_defaults"] = {
        "latitude_deg": 48.8566,
        "length_m": 10.0,
        "gravity_m_s2": 9.80665,
        "earth_rotation_rate_rad_s": EARTH_ROTATION_RATE_RAD_S,
        "amplitude_deg": 1.0,
    }
    return ValidationReport(results=results, metadata=metadata)


def save_validation_artifacts(report: ValidationReport, output_dir: str | Path) -> dict[str, Path]:
    """Write JSON, Markdown, and CSV validation artifacts; return their paths."""
    directory = ensure_directory(output_dir)
    paths = {
        "json": directory / "validation_results.json",
        "markdown": directory / "validation_report.md",
        "csv": directory / "validation_results.csv",
    }
    report.to_json(paths["json"])
    paths["markdown"].write_text(report.to_markdown(), encoding="utf-8")
    report.to_dataframe().to_csv(paths["csv"], index=False)
    return paths
