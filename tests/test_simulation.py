"""Tests for the simulation engine and result container."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from foucault_pendulum.analysis import estimate_precession
from foucault_pendulum.parameters import PendulumParameters, SimulationConfig
from foucault_pendulum.simulation import SimulationEngine, run_simulation
from foucault_pendulum.utils import LargeAngleWarning, ParameterValidationError


def test_linear_simulation_shapes_and_metadata(linear_600s) -> None:
    result = linear_600s
    assert result.model_name == "linear"
    assert result.method == "dop853"
    assert result.state.shape == (6001, 4)
    assert result.t.shape == (6001,)
    assert result.t[0] == 0.0
    assert result.t[-1] == pytest.approx(600.0)
    assert result.x.shape == result.y.shape == result.vx.shape == result.vy.shape == (6001,)
    assert result.z is None
    assert result.vz is None
    assert result.tension_N is None
    assert result.constraint_error_m is None
    assert result.min_tension_N is None
    assert result.max_constraint_error_m is None
    assert result.is_nonlinear is False
    assert result.solver_nfev > 0
    assert result.solver_nsteps > 0
    assert result.wall_time_s >= 0.0
    assert result.warnings == ()


def test_nonlinear_simulation_diagnostics(nonlinear_600s) -> None:
    result = nonlinear_600s
    parameters = result.parameters
    assert result.model_name == "nonlinear"
    assert result.state.shape == (6001, 6)
    assert result.z is not None and result.vz is not None
    assert result.is_nonlinear
    assert result.tension_N is not None and result.tension_N.shape == (6001,)
    assert result.constraint_error_m is not None and result.constraint_error_m.shape == (6001,)
    assert np.all(np.isfinite(result.state))
    assert np.all(np.isfinite(result.energy_J))
    assert result.max_constraint_error_m is not None and result.max_constraint_error_m < 1e-12
    assert result.min_tension_N is not None and result.min_tension_N > 0.0
    assert result.relative_energy_drift < 1e-8
    assert result.max_energy_drift_J >= 0.0
    # Small oscillation: mean tension is close to m*g, with a positive ripple.
    mg = parameters.mass_kg * parameters.gravity_m_s2
    assert np.mean(result.tension_N) == pytest.approx(mg, rel=1e-3)
    assert np.min(result.tension_N) < np.mean(result.tension_N) < np.max(result.tension_N)
    assert result.energy_J[0] < 0.0  # potential zero is at the suspension point
    assert result.oscillation_energy_J[0] > 0.0


def test_engine_rejects_bad_configuration() -> None:
    parameters = PendulumParameters()
    with pytest.raises(ParameterValidationError):
        SimulationEngine(parameters, SimulationConfig(method="rk4"), model="relativistic")
    with pytest.raises(ParameterValidationError):
        SimulationEngine(
            parameters,
            SimulationConfig(method="analytic", duration_s=10.0, sample_dt_s=1.0),
            model="nonlinear",
        )
    with pytest.raises(TypeError):
        SimulationEngine("not parameters", SimulationConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SimulationEngine(parameters, "not config")  # type: ignore[arg-type]


def test_precession_direction_in_both_hemispheres() -> None:
    config = SimulationConfig(
        duration_s=1200.0,
        sample_dt_s=0.1,
        method="dop853",
        rtol=1e-10,
        atol=1e-12,
    )
    for latitude, expected_sign in ((48.8566, -1.0), (-33.8688, 1.0)):
        parameters = PendulumParameters(latitude_deg=latitude)
        result = run_simulation(parameters, config, "linear")
        fit = estimate_precession(
            result.t, result.x, result.y, period_s=parameters.natural_period_s
        )
        assert fit.rate_rad_s * expected_sign > 0.0
        assert fit.rate_rad_s == pytest.approx(parameters.precession_rate_rad_s, rel=2e-4)
        assert fit.direction == ("clockwise" if expected_sign < 0 else "counterclockwise")
        assert fit.r_squared > 0.999
        assert fit.quality > 0.99
        assert fit.angle_deg[-1] * expected_sign > 0.0


def test_equator_has_no_linear_precession() -> None:
    parameters = PendulumParameters(latitude_deg=0.0)
    config = SimulationConfig(
        duration_s=1200.0,
        sample_dt_s=0.1,
        method="dop853",
        rtol=1e-10,
        atol=1e-12,
    )
    result = run_simulation(parameters, config, "linear")
    fit = estimate_precession(result.t, result.x, result.y, period_s=parameters.natural_period_s)
    assert abs(fit.rate_rad_s) < 1e-10
    assert abs(fit.rate_deg_per_hour) < 1e-6
    assert fit.direction == "stationary"
    assert math.isinf(fit.period_s)
    assert abs(result.y[-1]) < 1e-12 * parameters.initial_horizontal_displacement_m


def test_analytic_method_matches_adaptive_solver(linear_600s) -> None:
    parameters = linear_600s.parameters
    analytic = run_simulation(
        parameters,
        SimulationConfig(duration_s=600.0, sample_dt_s=0.1, method="analytic"),
        "linear",
    )
    assert analytic.state.shape == linear_600s.state.shape
    difference = np.linalg.norm(analytic.state - linear_600s.state, axis=1)
    amplitude = parameters.initial_horizontal_displacement_m
    assert np.max(difference[:2] / amplitude) < 1e-8
    assert np.array_equal(analytic.t, linear_600s.t)
    assert analytic.solver_nfev == 0


def test_nonlinear_small_angle_matches_linear_trajectory() -> None:
    parameters = PendulumParameters(latitude_deg=48.8566, amplitude_deg=1.0)
    config = SimulationConfig(
        duration_s=300.0,
        sample_dt_s=0.05,
        method="dop853",
        rtol=1e-11,
        atol=1e-13,
    )
    linear = run_simulation(parameters, config, "linear")
    nonlinear = run_simulation(parameters, config, "nonlinear")
    amplitude = parameters.initial_horizontal_displacement_m
    difference = np.hypot(linear.x - nonlinear.x, linear.y - nonlinear.y)
    assert np.max(difference) / amplitude < 0.01  # < 1% over five minutes at 1 degree
    # Vertical motion is second order in the small angle.
    excursion = np.max(np.abs(nonlinear.z + parameters.length_m * math.cos(parameters.amplitude_rad)))
    assert 0.0 < excursion < parameters.length_m * parameters.amplitude_rad**2


def test_nonlinear_with_centrifugal_tidal_term_conserves_energy() -> None:
    parameters = PendulumParameters(
        latitude_deg=45.0, amplitude_deg=5.0, include_centrifugal=True
    )
    config = SimulationConfig(
        duration_s=300.0,
        sample_dt_s=0.05,
        method="dop853",
        rtol=1e-11,
        atol=1e-13,
    )
    result = run_simulation(parameters, config, "nonlinear")
    assert result.relative_energy_drift < 1e-8
    assert result.max_constraint_error_m is not None and result.max_constraint_error_m < 1e-12
    assert result.min_tension_N is not None and result.min_tension_N > 0.0


def test_large_angle_linear_model_warns() -> None:
    parameters = PendulumParameters(amplitude_deg=10.0)
    config = SimulationConfig(duration_s=60.0, sample_dt_s=0.1, method="analytic")
    with pytest.warns(LargeAngleWarning, match="small-angle"):
        result = run_simulation(parameters, config, "linear")
    assert len(result.warnings) == 1
    assert "Linear model used at amplitude" in result.warnings[0]


def test_small_angle_linear_model_does_not_warn(linear_600s) -> None:
    assert linear_600s.warnings == ()


def test_summary_dataframe_and_exports(tmp_path, nonlinear_600s) -> None:
    result = nonlinear_600s
    summary = result.summary()
    assert summary["model"] == "nonlinear"
    assert summary["n_samples"] == 6001
    assert summary["max_constraint_error_m"] < 1e-12
    assert summary["min_tension_N"] > 0.0
    json.dumps(summary)  # must be JSON-serialisable

    frame = result.to_dataframe()
    assert isinstance(frame, pd.DataFrame)
    assert len(frame) == result.t.size
    for column in (
        "t_s", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s",
        "speed_m_s", "energy_J", "oscillation_energy_J", "tension_N", "constraint_error_m",
    ):
        assert column in frame.columns
    assert np.allclose(frame["speed_m_s"], np.hypot(frame["vx_m_s"], frame["vy_m_s"]), rtol=1e-14)

    csv_path = result.save_csv(tmp_path / "nested" / "trajectory.csv")
    assert csv_path.exists()
    loaded = pd.read_csv(csv_path)
    assert len(loaded) == result.t.size
    assert loaded["x_m"].iloc[-1] == pytest.approx(float(result.x[-1]), rel=1e-13)

    json_path = result.save_summary_json(tmp_path / "summary.json")
    assert json.loads(json_path.read_text(encoding="utf-8"))["method"] == "dop853"


def test_linear_dataframe_omits_vertical_columns(linear_600s) -> None:
    frame = linear_600s.to_dataframe()
    assert "z_m" not in frame.columns
    assert "vz_m_s" not in frame.columns
    assert "tension_N" not in frame.columns
    assert "constraint_error_m" not in frame.columns
    summary = linear_600s.summary()
    assert "min_tension_N" not in summary
    placeholder = PendulumParameters(latitude_deg=0.0)
    equator_summary = run_simulation(
        placeholder,
        SimulationConfig(duration_s=10.0, sample_dt_s=1.0, method="analytic"),
        "linear",
    ).summary()
    assert equator_summary["analytic_precession_period_hours"] is None


def test_simulation_is_reproducible(paris_parameters) -> None:
    config = SimulationConfig(
        duration_s=120.0, sample_dt_s=0.05, method="dop853", rtol=1e-10, atol=1e-12
    )
    first = run_simulation(paris_parameters, config, "nonlinear")
    second = run_simulation(paris_parameters, config, "nonlinear")
    assert np.array_equal(first.state, second.state)
    assert np.array_equal(first.energy_J, second.energy_J)
    assert np.array_equal(first.tension_N, second.tension_N)
    assert first.solver_nfev == second.solver_nfev
    assert first.solver_nsteps == second.solver_nsteps
    assert first.warnings == second.warnings
