"""Tests for precession, frequency, and parameter-sweep analysis."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from foucault_pendulum.analysis import (
    STATIONARY_RATE_TOLERANCE_RAD_S,
    analyze_simulation,
    estimate_angular_frequency,
    estimate_precession,
    format_precession_seconds,
    infer_latitude_from_series,
    parameter_sweep,
    period_from_velocity_zero_crossings,
    plane_orientation,
    sweep_parameters,
    unwrap_orientation,
)
from foucault_pendulum.parameters import PendulumParameters, SimulationConfig
from foucault_pendulum.physics import infer_latitude_from_precession
from foucault_pendulum.simulation import run_simulation
from foucault_pendulum.utils import AnalysisError, ParameterValidationError


def _rotating_plane(t: np.ndarray, beta: float, omega: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    radial = np.cos(omega * t)
    return radial * np.cos(beta * t), radial * np.sin(beta * t)


def test_stokes_orientation_tracks_clockwise_rotation() -> None:
    t = np.arange(0.0, 600.0, 0.05)
    beta = -0.004
    x, y = _rotating_plane(t, beta)
    period = 2.0 * math.pi / 2.0
    estimate = estimate_precession(t, x, y, period_s=period, window_periods=2.0, discard_fraction=0.1)
    assert estimate.rate_rad_s == pytest.approx(beta, rel=1e-3)
    assert estimate.direction == "clockwise"
    assert estimate.rate_deg_per_hour == pytest.approx(math.degrees(beta) * 3600.0, rel=1e-3)
    assert estimate.period_s == pytest.approx(2.0 * math.pi / abs(beta), rel=1e-3)
    assert estimate.r_squared == pytest.approx(1.0, abs=1e-5)
    assert estimate.quality > 0.99
    assert estimate.fit_angle_deg[-1] == pytest.approx(
        math.degrees(beta * estimate.fit_time_s[-1]), abs=0.02
    )
    # The moving-average window trims the ends of the usable fit region.
    assert estimate.fit_time_s[0] > estimate.window_s / 2.0
    assert estimate.fit_time_s[-1] < t[-1] - estimate.window_s / 2.0
    assert estimate.fit_time_s.shape == estimate.fit_angle_deg.shape
    summary = estimate.summary()
    assert "angle_deg" not in summary
    assert summary["direction"] == "clockwise"


def test_stokes_orientation_tracks_counterclockwise_rotation() -> None:
    t = np.arange(0.0, 300.0, 0.05)
    beta = 0.006
    x, y = _rotating_plane(t, beta, omega=2.5)
    estimate = estimate_precession(t, x, y, period_s=2.0 * math.pi / 2.5)
    assert estimate.rate_rad_s == pytest.approx(beta, rel=1e-3)
    assert estimate.direction == "counterclockwise"
    assert estimate.rate_rad_s > 0.0


def test_plane_orientation_quality_for_line_and_circle() -> None:
    t = np.arange(0.0, 60.0, 0.05)
    omega = 2.0
    x = np.cos(omega * t)
    y = np.zeros_like(t)
    angle, quality, window = plane_orientation(t, x, y, window_s=2.0 * math.pi / omega)
    assert np.max(np.abs(angle)) < 1e-12
    assert np.all(quality > 0.999)
    assert window == pytest.approx(2.0 * math.pi / omega, rel=0.02)

    circular_x = np.cos(omega * t)
    circular_y = np.sin(omega * t)
    _, circular_quality, _ = plane_orientation(t, circular_x, circular_y, window_s=2.0 * math.pi / omega)
    # The major axis is undefined for a circle; edge reflection is excluded
    # because the analysis trims half a window at each end.
    interior_quality = circular_quality[60:-60]
    assert np.max(interior_quality) < 0.02
    assert np.min(circular_quality) < 0.02


def test_plane_orientation_uses_moving_average_at_60_degrees() -> None:
    t = np.arange(0.0, 120.0, 0.05)
    omega = 1.7
    azimuth = math.radians(60.0)
    radial = np.cos(omega * t)
    x = radial * math.cos(azimuth)
    y = radial * math.sin(azimuth)
    angle, quality, _ = plane_orientation(t, x, y, window_s=2.0 * 2.0 * math.pi / omega)
    interior = slice(100, -100)
    assert np.allclose(angle[interior], azimuth, atol=2e-3)
    assert np.all(quality > 0.99)


def test_unwrap_orientation_handles_pi_periodicity() -> None:
    wrapped = np.array([1.50, 1.56, -1.56, -1.50, -1.44])
    unwrapped = unwrap_orientation(wrapped)
    assert np.all(np.diff(unwrapped) > 0.0)
    span = unwrapped[-1] - unwrapped[0]
    # -1.44 rad is equivalent to -1.44 + pi = 1.7016 rad as a line orientation.
    assert span == pytest.approx((-1.44 + math.pi) - 1.50, abs=1e-12)
    # Adding pi to every orientation does not change the physical line.
    shifted = unwrap_orientation(wrapped + math.pi)
    assert np.allclose(shifted - shifted[0], unwrapped - unwrapped[0], atol=1e-12)


def test_estimate_angular_frequency_on_synthetic_oscillation() -> None:
    t = np.arange(0.0, 200.0, 0.05)
    omega = 2.3
    signal = 3.0 * np.cos(omega * t + 0.4) + 0.2 + 0.01 * t
    estimate = estimate_angular_frequency(t, signal)
    assert estimate == pytest.approx(omega, rel=1e-5)
    with pytest.raises(AnalysisError):
        estimate_angular_frequency(t, np.ones_like(t))


def test_period_from_velocity_zero_crossings_exact_harmonic() -> None:
    t = np.arange(0.0, 50.0, 0.02)
    omega = 2.1
    velocity = -omega * np.sin(omega * t)  # x = cos(omega t), maxima at vx: + -> -
    result = period_from_velocity_zero_crossings(t, velocity)
    assert result["period_s"] == pytest.approx(2.0 * math.pi / omega, rel=1e-8)
    assert result["n_periods"] >= 15
    assert result["period_std_s"] < 1e-9
    with pytest.raises(AnalysisError):
        period_from_velocity_zero_crossings(t, np.ones_like(t))


def test_analysis_rejects_nonuniform_or_bad_data() -> None:
    t = np.array([0.0, 0.1, 0.25, 0.3, 0.5])
    x = np.cos(t)
    y = np.sin(t)
    with pytest.raises(AnalysisError):
        plane_orientation(t, x, y, window_s=0.2)
    with pytest.raises(AnalysisError):
        estimate_precession(t, x, y, period_s=1.0)
    uniform_t = np.linspace(0.0, 5.0, 51)
    with pytest.raises(AnalysisError):
        estimate_precession(uniform_t, np.ones(50), np.zeros(51), period_s=1.0)
    with pytest.raises(AnalysisError):
        estimate_precession(uniform_t, np.ones(51), np.zeros(51), period_s=1.0, window_periods=0.0)
    with pytest.raises(AnalysisError):
        estimate_precession(uniform_t, np.ones(51), np.zeros(51), period_s=1.0, discard_fraction=1.0)
    with pytest.raises(AnalysisError):
        plane_orientation(uniform_t, np.full(51, np.nan), np.zeros(51), window_s=1.0)
    short_t = np.linspace(0.0, 1.5, 16)
    with pytest.raises(AnalysisError):
        estimate_precession(short_t, np.ones(16), np.zeros(16), period_s=1.0)


def test_precession_falls_back_to_y_when_x_is_absent() -> None:
    t = np.arange(0.0, 300.0, 0.05)
    omega = 2.0
    # Pure north-south oscillation: x has zero variance, so the period must
    # be estimated from y.
    x = np.zeros_like(t)
    y = np.cos(omega * t)
    estimate = estimate_precession(t, x, y)  # period_s omitted: must use y
    assert abs(estimate.rate_rad_s) < 1e-12
    assert estimate.direction == "stationary"
    assert estimate.window_s == pytest.approx(2.0 * 2.0 * math.pi / omega, rel=0.02)


def test_analyze_simulation_consistency(linear_600s) -> None:
    analysis = analyze_simulation(linear_600s)
    parameters = linear_600s.parameters
    assert analysis.precession.rate_rad_s == pytest.approx(parameters.precession_rate_rad_s, rel=2e-4)
    assert analysis.precession.direction == "clockwise"
    assert analysis.oscillation_frequency_rad_s == pytest.approx(
        parameters.linear_mode_frequency_rad_s, rel=1e-4
    )
    assert analysis.oscillation_period_s == pytest.approx(
        2.0 * math.pi / parameters.linear_mode_frequency_rad_s, rel=1e-4
    )
    assert analysis.energy_drift_absolute_J < 1e-10
    assert analysis.energy_drift_relative < 1e-8
    assert analysis.constraint_error_max_m is None
    assert analysis.tension_min_N is None
    summary = analysis.summary()
    assert summary["precession"]["direction"] == "clockwise"


def test_analyze_nonlinear_simulation(nonlinear_600s) -> None:
    analysis = analyze_simulation(nonlinear_600s)
    parameters = nonlinear_600s.parameters
    assert analysis.precession.rate_rad_s == pytest.approx(parameters.precession_rate_rad_s, rel=1e-3)
    assert analysis.oscillation_frequency_rad_s == pytest.approx(
        parameters.linear_mode_frequency_rad_s * (1.0 - parameters.amplitude_rad**2 / 16.0),
        rel=2e-3,
    )
    assert analysis.constraint_error_max_m is not None and analysis.constraint_error_max_m < 1e-12
    assert analysis.tension_min_N is not None and analysis.tension_min_N > 0.0
    assert analysis.tension_max_N is not None and analysis.tension_max_N > analysis.tension_min_N


def test_infer_latitude_from_series_round_trip(linear_600s) -> None:
    inferred = infer_latitude_from_series(linear_600s)
    true_latitude = linear_600s.parameters.latitude_deg
    assert inferred["inferred_latitude_deg"] == pytest.approx(true_latitude, abs=0.01)
    assert inferred["true_latitude_deg"] == true_latitude
    assert inferred["precession_rate_rad_s"] == pytest.approx(
        linear_600s.parameters.precession_rate_rad_s, rel=2e-4
    )
    assert inferred["inferred_latitude_deg"] == pytest.approx(
        infer_latitude_from_precession(inferred["precession_rate_rad_s"]), abs=1e-12
    )


def test_parameter_sweep_over_latitude() -> None:
    parameters = PendulumParameters()
    config = SimulationConfig(duration_s=1800.0, sample_dt_s=0.1, method="analytic")
    frame = sweep_parameters(
        "latitude_deg",
        [-60.0, 0.0, 60.0],
        base_parameters=parameters,
        config=config,
        model="linear",
    )
    assert isinstance(frame, pd.DataFrame)
    assert list(frame["latitude_deg"]) == [-60.0, 0.0, 60.0]
    expected_columns = {
        "analytic_precession_rate_rad_s",
        "measured_precession_rate_rad_s",
        "precession_rate_deg_per_hour",
        "oscillation_frequency_rad_s",
        "relative_energy_drift",
        "wall_time_s",
    }
    assert expected_columns.issubset(frame.columns)
    north = frame.loc[frame["latitude_deg"] == 60.0].iloc[0]
    equator = frame.loc[frame["latitude_deg"] == 0.0].iloc[0]
    south = frame.loc[frame["latitude_deg"] == -60.0].iloc[0]
    assert north["measured_precession_rate_rad_s"] < 0.0
    assert south["measured_precession_rate_rad_s"] > 0.0
    assert south["measured_precession_rate_rad_s"] == pytest.approx(
        -north["measured_precession_rate_rad_s"], rel=1e-6
    )
    assert abs(equator["measured_precession_rate_rad_s"]) < 1e-10
    assert north["measured_precession_rate_rad_s"] == pytest.approx(
        north["analytic_precession_rate_rad_s"], rel=5e-4
    )
    assert np.all(np.isfinite(frame["oscillation_frequency_rad_s"]))
    assert np.all(frame["precession_r_squared"] > 0.99)
    alias = parameter_sweep(
        "latitude_deg", [-60.0, 0.0, 60.0], base_parameters=parameters, config=config, model="linear"
    )
    pd.testing.assert_frame_equal(frame.drop(columns=["wall_time_s"]), alias.drop(columns=["wall_time_s"]))


def test_parameter_sweep_validation_and_length_scaling() -> None:
    with pytest.raises(ParameterValidationError):
        sweep_parameters("gravity_m_s2", [9.8], base_parameters=PendulumParameters())
    with pytest.raises(ParameterValidationError):
        sweep_parameters("latitude_deg", [])
    with pytest.raises(ParameterValidationError):
        sweep_parameters("latitude_deg", [0.0, math.nan])
    frame = sweep_parameters(
        "length_m",
        [5.0, 20.0],
        base_parameters=PendulumParameters(),
        config=SimulationConfig(duration_s=900.0, sample_dt_s=0.1, method="analytic"),
        model="linear",
    )
    # In the linear model, precession is independent of length and frequency scales as L^-1/2.
    assert frame["measured_precession_rate_rad_s"].iloc[0] == pytest.approx(
        frame["measured_precession_rate_rad_s"].iloc[1], rel=1e-6
    )
    ratio = frame["oscillation_frequency_rad_s"].iloc[1] / frame["oscillation_frequency_rad_s"].iloc[0]
    assert ratio == pytest.approx(math.sqrt(5.0 / 20.0), rel=1e-4)


def test_stationary_tolerance_and_formatting() -> None:
    assert STATIONARY_RATE_TOLERANCE_RAD_S > 0.0
    assert format_precession_seconds(math.inf) == "never"
    assert "86,164.1 s" == format_precession_seconds(86000.0 + 164.09)
