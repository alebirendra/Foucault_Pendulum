"""Tests for physical parameters and simulation configuration."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from foucault_pendulum.parameters import PendulumParameters, SimulationConfig
from foucault_pendulum.utils import (
    EARTH_ROTATION_RATE_RAD_S,
    SIDEREAL_DAY_S,
    ParameterValidationError,
)


def test_default_earth_rate_is_sidereal() -> None:
    parameters = PendulumParameters()
    assert parameters.earth_rotation_rate_rad_s == pytest.approx(EARTH_ROTATION_RATE_RAD_S, rel=1e-15)
    assert parameters.earth_rotation_rate_rad_s == pytest.approx(2.0 * math.pi / SIDEREAL_DAY_S, rel=1e-15)
    assert parameters.gravity_m_s2 == pytest.approx(9.80665)
    assert parameters.latitude_deg == pytest.approx(48.8566)


def test_precession_period_and_rate_at_thirty_degrees() -> None:
    parameters = PendulumParameters(latitude_deg=30.0)
    assert parameters.precession_period_s == pytest.approx(2.0 * SIDEREAL_DAY_S, rel=1e-12)
    assert parameters.precession_period_hours == pytest.approx(2.0 * SIDEREAL_DAY_S / 3600.0, rel=1e-12)
    assert parameters.precession_rate_rad_s == pytest.approx(-0.5 * EARTH_ROTATION_RATE_RAD_S, rel=1e-14)
    assert parameters.precession_rate_rad_s < 0.0
    assert parameters.precession_rate_deg_per_hour < 0.0


def test_southern_hemisphere_sign_is_opposite() -> None:
    north = PendulumParameters(latitude_deg=35.0)
    south = PendulumParameters(latitude_deg=-35.0)
    assert north.precession_rate_rad_s == pytest.approx(-south.precession_rate_rad_s, rel=1e-14)
    assert south.precession_rate_rad_s > 0.0


def test_poles_and_equator_limits() -> None:
    north_pole = PendulumParameters(latitude_deg=90.0)
    south_pole = PendulumParameters(latitude_deg=-90.0)
    equator = PendulumParameters(latitude_deg=0.0)
    assert north_pole.precession_period_s == pytest.approx(SIDEREAL_DAY_S, rel=1e-13)
    assert south_pole.precession_period_s == pytest.approx(SIDEREAL_DAY_S, rel=1e-13)
    assert north_pole.precession_period_hours == pytest.approx(23.9344696, rel=1e-6)
    assert north_pole.precession_rate_rad_s == pytest.approx(-EARTH_ROTATION_RATE_RAD_S, rel=1e-14)
    assert south_pole.precession_rate_rad_s == pytest.approx(EARTH_ROTATION_RATE_RAD_S, rel=1e-14)
    assert equator.omega_vertical_rad_s == 0.0
    assert equator.precession_rate_rad_s == 0.0
    assert math.isinf(equator.precession_period_s)
    assert math.isinf(equator.precession_period_hours)


def test_frequency_relations_and_residual_rotation_tilt() -> None:
    parameters = PendulumParameters(latitude_deg=60.0, length_m=4.0, gravity_m_s2=9.81)
    omega0 = math.sqrt(9.81 / 4.0)
    assert parameters.natural_frequency_rad_s == pytest.approx(omega0, rel=1e-15)
    assert parameters.natural_period_s == pytest.approx(2.0 * math.pi / omega0, rel=1e-15)
    expected_mode = math.hypot(omega0, parameters.omega_vertical_rad_s)
    assert parameters.linear_mode_frequency_rad_s == pytest.approx(expected_mode, rel=1e-15)
    assert parameters.linear_mode_frequency_rad_s > omega0
    equator = PendulumParameters(latitude_deg=0.0, length_m=4.0, gravity_m_s2=9.81)
    assert equator.linear_mode_frequency_rad_s == pytest.approx(omega0, rel=1e-15)


def test_omega_vector_and_initial_geometry() -> None:
    parameters = PendulumParameters(latitude_deg=90.0, azimuth_deg=90.0, amplitude_deg=30.0)
    omega = parameters.omega_vector_enu
    assert omega.shape == (3,)
    assert omega[0] == 0.0
    assert omega[1] == pytest.approx(0.0, abs=1e-18)
    assert omega[2] == pytest.approx(EARTH_ROTATION_RATE_RAD_S, rel=1e-14)
    assert parameters.initial_horizontal_displacement_m == pytest.approx(
        parameters.length_m * math.sin(math.radians(30.0)), rel=1e-15
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"latitude_deg": 90.001},
        {"latitude_deg": -90.001},
        {"latitude_deg": math.nan},
        {"latitude_deg": math.inf},
        {"latitude_deg": "48"},
        {"latitude_deg": True},
        {"length_m": 0.0},
        {"length_m": -2.0},
        {"length_m": math.inf},
        {"gravity_m_s2": 0.0},
        {"gravity_m_s2": -9.81},
        {"earth_rotation_rate_rad_s": -1e-5},
        {"earth_rotation_rate_rad_s": math.nan},
        {"amplitude_deg": 0.0},
        {"amplitude_deg": -1.0},
        {"amplitude_deg": 90.001},
        {"amplitude_deg": 180.0},
        {"amplitude_deg": False},
        {"azimuth_deg": math.nan},
        {"mass_kg": 0.0},
        {"mass_kg": -1.0},
        {"include_centrifugal": 1},
    ],
)
def test_invalid_parameters_raise_informative_error(kwargs: dict[str, object]) -> None:
    with pytest.raises(ParameterValidationError) as excinfo:
        PendulumParameters(**kwargs)  # type: ignore[arg-type]
    message = str(excinfo.value)
    key = next(iter(kwargs))
    assert key in message
    assert "must" in message


def test_boundary_values_are_valid() -> None:
    assert PendulumParameters(latitude_deg=90.0).latitude_deg == 90.0
    assert PendulumParameters(latitude_deg=-90.0).latitude_deg == -90.0
    assert PendulumParameters(amplitude_deg=90.0).amplitude_deg == 90.0
    assert PendulumParameters(earth_rotation_rate_rad_s=0.0).earth_rotation_rate_rad_s == 0.0
    assert PendulumParameters(azimuth_deg=-720.0).azimuth_deg == -720.0


def test_parameters_are_immutable() -> None:
    parameters = PendulumParameters()
    with pytest.raises(FrozenInstanceError):
        parameters.length_m = 5.0  # type: ignore[misc]


def test_parameter_serialisation_round_trip() -> None:
    parameters = PendulumParameters(latitude_deg=-33.8688, length_m=12.5, include_centrifugal=True)
    data = parameters.to_dict()
    restored = PendulumParameters.from_dict(data)
    assert restored == parameters
    assert PendulumParameters.from_dict({**data, "unknown_field": 123}) == parameters
    assert PendulumParameters.from_dict({}) == PendulumParameters()


def test_simulation_config_validation_and_normalisation() -> None:
    config = SimulationConfig(method="DOP853")
    assert config.method == "dop853"
    with pytest.raises(ParameterValidationError):
        SimulationConfig(method="euler")  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        SimulationConfig(method=123)  # type: ignore[arg-type]
    with pytest.raises(ParameterValidationError):
        SimulationConfig(project_constraints=1)  # type: ignore[arg-type]
    for kwargs in (
        {"duration_s": 0.0},
        {"duration_s": -1.0},
        {"duration_s": math.nan},
        {"sample_dt_s": 0.0},
        {"fixed_step_s": -0.1},
        {"rtol": 0.0},
        {"atol": -1e-3},
        {"max_step_s": 0.0},
        {"max_step_s": math.inf},
    ):
        with pytest.raises(ParameterValidationError):
            SimulationConfig(**kwargs)  # type: ignore[arg-type]


def test_time_grid_snaps_final_sample() -> None:
    config = SimulationConfig(duration_s=10.0, sample_dt_s=3.0)
    assert config.n_intervals == 4
    assert config.n_samples == 5
    assert config.output_dt_s == pytest.approx(2.5)
    grid = config.time_grid()
    assert grid.shape == (5,)
    assert grid[0] == 0.0
    assert grid[-1] == pytest.approx(10.0, abs=0.0)
    assert np.all(np.diff(grid) <= config.sample_dt_s + 1e-12)


def test_time_grid_when_sample_exceeds_duration() -> None:
    config = SimulationConfig(duration_s=0.5, sample_dt_s=2.0)
    assert config.n_intervals == 1
    assert config.time_grid().tolist() == [0.0, 0.5]


def test_time_grid_exact_multiple() -> None:
    config = SimulationConfig(duration_s=1.0, sample_dt_s=0.1)
    grid = config.time_grid()
    assert grid.size == 11
    assert grid[-1] == 1.0
    assert np.allclose(np.diff(grid), 0.1, rtol=1e-12, atol=1e-15)
