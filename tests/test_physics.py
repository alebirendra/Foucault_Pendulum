"""Tests for analytical physics formulas and reference solutions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from foucault_pendulum.parameters import PendulumParameters
from foucault_pendulum.physics import (
    analytical_precession_period_s,
    analytical_precession_rate,
    centrifugal_acceleration,
    coriolis_acceleration,
    infer_latitude_from_precession,
    linear_analytic_solution_from_state,
    linear_analytic_state,
    planar_pendulum_amplitude_series,
    planar_pendulum_exact_frequency,
    planar_pendulum_exact_period,
    precession_rate_sensitivity,
    precession_rate_uncertainty,
    relative_error_percent,
)
from foucault_pendulum.utils import (
    EARTH_ROTATION_RATE_RAD_S,
    SIDEREAL_DAY_S,
    AnalysisError,
    ParameterValidationError,
)


def test_analytical_precession_rate_values() -> None:
    assert analytical_precession_rate(90.0) == pytest.approx(-EARTH_ROTATION_RATE_RAD_S, rel=1e-15)
    assert analytical_precession_rate(-90.0) == pytest.approx(EARTH_ROTATION_RATE_RAD_S, rel=1e-15)
    assert analytical_precession_rate(30.0) == pytest.approx(-0.5 * EARTH_ROTATION_RATE_RAD_S, rel=1e-15)
    assert analytical_precession_rate(0.0) == 0.0
    assert analytical_precession_period_s(90.0) == pytest.approx(SIDEREAL_DAY_S, rel=1e-14)
    assert math.isinf(analytical_precession_period_s(0.0))


@pytest.mark.parametrize("kwargs", [{"latitude_deg": 91.0}, {"latitude_deg": math.nan}, {"latitude_deg": 0.0, "earth_rotation_rate_rad_s": -1.0}, {"latitude_deg": 0.0, "earth_rotation_rate_rad_s": math.inf}])
def test_analytical_precession_rejects_invalid_inputs(kwargs: dict[str, float]) -> None:
    with pytest.raises(ParameterValidationError):
        analytical_precession_rate(**kwargs)


@pytest.mark.parametrize("latitude", [-85.0, -45.0, 0.0, 30.0, 48.8566, 89.5])
def test_infer_latitude_round_trip(latitude: float) -> None:
    rate = analytical_precession_rate(latitude)
    assert infer_latitude_from_precession(rate) == pytest.approx(latitude, abs=1e-12)
    assert abs(infer_latitude_from_precession(rate)) <= 90.0


def test_infer_latitude_rejects_impossible_rate() -> None:
    with pytest.raises(ParameterValidationError):
        infer_latitude_from_precession(2.0 * EARTH_ROTATION_RATE_RAD_S)
    with pytest.raises(ParameterValidationError):
        infer_latitude_from_precession(-2.0 * EARTH_ROTATION_RATE_RAD_S)
    with pytest.raises(ParameterValidationError):
        infer_latitude_from_precession(1e-5, earth_rotation_rate_rad_s=0.0)
    with pytest.raises(ParameterValidationError):
        infer_latitude_from_precession(math.nan)
    # Toleration of tiny roundoff beyond +/-Omega.
    assert infer_latitude_from_precession(-EARTH_ROTATION_RATE_RAD_S * (1.0 + 1e-13)) == pytest.approx(90.0)


def test_planar_pendulum_exact_period_small_amplitude_limit() -> None:
    length = 1.0
    gravity = 9.80665
    small_angle_period = 2.0 * math.pi * math.sqrt(length / gravity)
    theta = 1e-4
    exact = planar_pendulum_exact_period(length, gravity, theta)
    expected_relative_shift = theta**2 / 16.0
    assert exact / small_angle_period - 1.0 == pytest.approx(expected_relative_shift, rel=1e-6)
    assert planar_pendulum_exact_frequency(length, gravity, theta) == pytest.approx(
        2.0 * math.pi / exact, rel=1e-15
    )


def test_planar_pendulum_exact_period_at_twenty_degrees() -> None:
    theta = math.radians(20.0)
    t0 = 2.0 * math.pi * math.sqrt(1.0 / 9.80665)
    exact = planar_pendulum_exact_period(1.0, 9.80665, theta)
    ratio = exact / t0
    series = 1.0 + theta**2 / 16.0 + 11.0 * theta**4 / 3072.0
    assert ratio > 1.0
    assert ratio == pytest.approx(series, rel=2e-4)
    coefficients = planar_pendulum_amplitude_series(theta)
    assert coefficients["quadratic_coefficient"] == 1.0 / 16.0
    assert coefficients["quartic_coefficient"] == 11.0 / 3072.0


@pytest.mark.parametrize(
    "args",
    [(0.0, 9.81, 0.1), (1.0, 0.0, 0.1), (1.0, 9.81, -0.1), (1.0, 9.81, math.pi), (math.nan, 9.81, 0.1)],
)
def test_planar_pendulum_rejects_invalid_inputs(args: tuple[float, float, float]) -> None:
    with pytest.raises(ParameterValidationError):
        planar_pendulum_exact_period(*args)


def test_coriolis_and_centrifugal_vectors() -> None:
    omega = np.array([0.0, 0.0, 2.0])
    velocity = np.array([1.0, 0.0, 0.0])
    coriolis = coriolis_acceleration(velocity, omega)
    assert coriolis == pytest.approx(np.array([0.0, -4.0, 0.0]))
    # Coriolis force is always perpendicular to velocity.
    assert float(np.dot(coriolis, velocity)) == pytest.approx(0.0)
    # Vectorised call with several velocities.
    batch = coriolis_acceleration(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), omega)
    assert batch.shape == (2, 3)
    assert batch[1] == pytest.approx(np.array([4.0, 0.0, 0.0]))
    position = np.array([1.5, 0.0, 0.0])
    centrifugal = centrifugal_acceleration(position, omega)
    assert centrifugal == pytest.approx(omega[2] ** 2 * position)  # outward
    assert centrifugal_acceleration(position, np.zeros(3)).tolist() == [0.0, 0.0, 0.0]


def test_vector_helpers_reject_bad_shapes() -> None:
    with pytest.raises(ValueError):
        coriolis_acceleration(np.zeros((2, 2)), np.zeros(3))
    with pytest.raises(ValueError):
        centrifugal_acceleration(np.zeros(3), np.zeros(2))


def test_linear_analytic_solution_at_initial_time_and_derivative() -> None:
    z0 = 0.2 - 0.1j
    v0 = 0.03 + 0.04j
    omega0 = 0.9
    omega_z = 1.2e-3
    initial = linear_analytic_solution_from_state(np.array([0.0]), z0, v0, omega0, omega_z)
    assert initial[0, :2] == pytest.approx([z0.real, z0.imag], rel=1e-15)
    assert initial[0, 2:] == pytest.approx([v0.real, v0.imag], rel=1e-14)

    # Central finite difference of position at t=0 must equal the analytic velocity.
    h = 1e-5
    times = np.array([-h, 0.0, h])
    states = linear_analytic_solution_from_state(times, z0, v0, omega0, omega_z)
    numerical_velocity = (states[2, :2] - states[0, :2]) / (2.0 * h)
    assert numerical_velocity == pytest.approx([v0.real, v0.imag], abs=2e-8)

    # Central finite difference of velocity at t=0 must satisfy the complex ODE.
    numerical_acceleration = (states[2, 2:] - states[0, 2:]) / (2.0 * h)
    complex_velocity = complex(*states[1, 2:])
    complex_position = complex(*states[1, :2])
    expected_acceleration = -2j * omega_z * complex_velocity - omega0**2 * complex_position
    assert complex(*numerical_acceleration) == pytest.approx(expected_acceleration, abs=2e-7)


def test_linear_analytic_solution_without_rotation_is_harmonic() -> None:
    amplitude = 0.3
    omega0 = 1.1
    times = np.linspace(0.0, 20.0, 401)
    states = linear_analytic_state(
        PendulumParameters(length_m=9.80665 / omega0**2, amplitude_deg=math.degrees(amplitude)),
        times,
    )
    # Default azimuth is 0, so x oscillates and y stays zero when Omega_z = 0.
    no_rotation = linear_analytic_solution_from_state(times, amplitude, 0.0j, omega0, 0.0)
    assert no_rotation[:, 0] == pytest.approx(amplitude * np.cos(omega0 * times), abs=1e-14)
    assert no_rotation[:, 1] == pytest.approx(np.zeros_like(times), abs=1e-15)
    assert no_rotation[:, 2] == pytest.approx(-amplitude * omega0 * np.sin(omega0 * times), abs=1e-14)
    assert states.shape == (401, 4)  # default model still has Earth rotation


def test_linear_analytic_state_initial_conditions_and_energy() -> None:
    parameters = PendulumParameters(latitude_deg=37.0, amplitude_deg=2.0, azimuth_deg=25.0)
    times = np.linspace(0.0, 100.0, 1001)
    states = linear_analytic_state(parameters, times)
    amplitude = parameters.initial_horizontal_displacement_m
    assert states[0, 0] == pytest.approx(amplitude * math.cos(math.radians(25.0)), rel=1e-14)
    assert states[0, 1] == pytest.approx(amplitude * math.sin(math.radians(25.0)), rel=1e-14)
    assert states[0, 2:] == pytest.approx([0.0, 0.0], abs=1e-15)
    energy = 0.5 * parameters.mass_kg * (
        states[:, 2] ** 2
        + states[:, 3] ** 2
        + parameters.natural_frequency_rad_s**2 * (states[:, 0] ** 2 + states[:, 1] ** 2)
    )
    assert np.allclose(energy, energy[0], rtol=1e-12, atol=1e-15)


def test_analytic_solution_rejects_invalid_parameters() -> None:
    with pytest.raises(ParameterValidationError):
        linear_analytic_solution_from_state(np.array([0.0]), 1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ParameterValidationError):
        linear_analytic_solution_from_state(np.array([0.0]), 1.0, 0.0, 1.0, math.nan)
    with pytest.raises(ValueError):
        linear_analytic_solution_from_state(np.zeros((2, 2)), 1.0, 0.0, 1.0, 0.0)


def test_sensitivity_and_uncertainty_propagation() -> None:
    parameters = PendulumParameters(latitude_deg=42.0)
    sensitivity = precession_rate_sensitivity(parameters)
    expected_latitude = -parameters.earth_rotation_rate_rad_s * math.cos(math.radians(42.0))
    expected_omega = -math.sin(math.radians(42.0))
    assert sensitivity["d_rate_d_latitude_rad_s_per_rad"] == pytest.approx(expected_latitude, rel=1e-14)
    assert sensitivity["d_rate_d_omega_dimensionless"] == pytest.approx(expected_omega, rel=1e-14)

    # Finite-difference check of the latitude derivative.
    delta_deg = 1e-4
    delta_rad = math.radians(delta_deg)
    plus = PendulumParameters(latitude_deg=42.0 + delta_deg).precession_rate_rad_s
    minus = PendulumParameters(latitude_deg=42.0 - delta_deg).precession_rate_rad_s
    assert (plus - minus) / (2.0 * delta_rad) == pytest.approx(expected_latitude, rel=1e-6)

    latitude_sigma_deg = 0.2
    omega_relative_sigma = 1e-5
    uncertainty = precession_rate_uncertainty(
        parameters, latitude_sigma_deg=latitude_sigma_deg, rotation_rate_relative_sigma=omega_relative_sigma
    )
    sigma_phi = math.radians(latitude_sigma_deg)
    sigma_omega = parameters.earth_rotation_rate_rad_s * omega_relative_sigma
    expected_latitude_component = abs(expected_latitude * sigma_phi)
    expected_rotation_component = abs(expected_omega * sigma_omega)
    assert uncertainty["latitude_contribution_rad_s"] == pytest.approx(expected_latitude_component, rel=1e-14)
    assert uncertainty["rotation_contribution_rad_s"] == pytest.approx(expected_rotation_component, rel=1e-14)
    assert uncertainty["combined_rad_s"] == pytest.approx(
        math.hypot(expected_latitude_component, expected_rotation_component), rel=1e-14
    )
    assert uncertainty["combined_rad_s"] > 0.0
    zero = precession_rate_uncertainty(parameters)
    assert zero["combined_rad_s"] == 0.0
    with pytest.raises(ParameterValidationError):
        precession_rate_uncertainty(parameters, latitude_sigma_deg=-0.1)
    with pytest.raises(ParameterValidationError):
        precession_rate_uncertainty(parameters, rotation_rate_relative_sigma=math.nan)


def test_relative_error_percent() -> None:
    assert relative_error_percent(10.5, 10.0) == pytest.approx(5.0)
    assert relative_error_percent(9.0, 10.0) == pytest.approx(-10.0)
    assert relative_error_percent(0.0, 0.0) == 0.0
    assert math.isinf(relative_error_percent(1.0, 0.0))


def test_analytic_state_helper_validates_time_grid() -> None:
    parameters = PendulumParameters()
    with pytest.raises(ValueError):
        linear_analytic_state(parameters, np.zeros((2, 2)))
