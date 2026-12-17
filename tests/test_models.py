"""Tests for the linear and nonlinear equations of motion."""

from __future__ import annotations

import math

import numpy as np
import pytest

from foucault_pendulum.models import (
    LinearFoucaultModel,
    NonlinearSphericalPendulumModel,
    create_model,
    model_metadata,
)
from foucault_pendulum.parameters import PendulumParameters
from foucault_pendulum.physics import coriolis_acceleration, centrifugal_acceleration
from foucault_pendulum.utils import ParameterValidationError


def test_linear_initial_state_and_labels() -> None:
    parameters = PendulumParameters(latitude_deg=20.0, amplitude_deg=2.0, azimuth_deg=30.0)
    model = create_model("linear", parameters)
    assert isinstance(model, LinearFoucaultModel)
    state = model.initial_state()
    amplitude = parameters.initial_horizontal_displacement_m
    assert state == pytest.approx(
        [amplitude * math.cos(math.radians(30.0)), amplitude * math.sin(math.radians(30.0)), 0.0, 0.0],
        rel=1e-14,
    )
    assert model.state_dim == 4
    assert model.state_labels == ("x_m", "y_m", "vx_m_s", "vy_m_s")
    metadata = model_metadata(model)
    assert metadata["model_name"] == "linear"
    assert metadata["state_dim"] == 4


def test_linear_rhs_terms() -> None:
    parameters = PendulumParameters(latitude_deg=30.0, length_m=2.5, gravity_m_s2=9.81)
    model = create_model("linear", parameters)
    omega_z = parameters.omega_vertical_rad_s
    omega0_sq = 9.81 / 2.5
    # Pure eastward velocity: Coriolis acceleration points south.
    state = np.array([0.0, 0.0, 1.0, 0.0])
    derivative = model.rhs(0.0, state)
    assert derivative == pytest.approx([1.0, 0.0, 0.0, -2.0 * omega_z])
    # Displacement only: restoring acceleration is opposite to displacement.
    state = np.array([0.2, -0.1, 0.0, 0.0])
    derivative = model.rhs(0.0, state)
    assert derivative == pytest.approx([0.0, 0.0, -omega0_sq * 0.2, omega0_sq * 0.1])
    # Northward velocity: Coriolis acceleration points east.
    state = np.array([0.0, 0.0, 0.0, 1.0])
    derivative = model.rhs(0.0, state)
    assert derivative == pytest.approx([0.0, 1.0, 2.0 * omega_z, 0.0])


def test_linear_energy_and_zero_work_property() -> None:
    parameters = PendulumParameters(latitude_deg=-25.0, length_m=3.0, mass_kg=2.5)
    model = create_model("linear", parameters)
    rng = np.random.default_rng(42)
    for _ in range(10):
        state = rng.normal(scale=0.2, size=4)
        derivative = model.rhs(0.0, state)
        k = parameters.mass_kg * parameters.natural_frequency_rad_s**2
        gradient = np.array(
            [
                k * state[0],
                k * state[1],
                parameters.mass_kg * state[2],
                parameters.mass_kg * state[3],
            ]
        )
        # dE/dt = grad(E) . f must vanish for Coriolis + conservative spring.
        assert float(np.dot(gradient, derivative)) == pytest.approx(0.0, abs=1e-13)
        expected_energy = 0.5 * parameters.mass_kg * (
            state[2] ** 2
            + state[3] ** 2
            + parameters.natural_frequency_rad_s**2 * (state[0] ** 2 + state[1] ** 2)
        )
        assert float(model.energy_from_state(state)) == pytest.approx(expected_energy, rel=1e-14)
        assert float(model.oscillation_energy_from_state(state)) == pytest.approx(expected_energy, rel=1e-14)


def test_nonlinear_initial_state_and_labels() -> None:
    parameters = PendulumParameters(latitude_deg=48.0, length_m=10.0, amplitude_deg=20.0, azimuth_deg=35.0)
    model = create_model("nonlinear", parameters)
    assert isinstance(model, NonlinearSphericalPendulumModel)
    state = model.initial_state()
    position = state[:3]
    assert np.linalg.norm(position) == pytest.approx(parameters.length_m, rel=1e-15)
    assert position[2] == pytest.approx(-parameters.length_m * math.cos(math.radians(20.0)), rel=1e-15)
    azimuth = math.atan2(position[1], position[0])
    assert azimuth == pytest.approx(math.radians(35.0), rel=1e-14)
    assert state[3:] == pytest.approx([0.0, 0.0, 0.0])
    assert model.state_dim == 6


def test_nonlinear_rhs_matches_vector_cross_form() -> None:
    """The optimised scalar RHS must equal the direct vector formula."""
    rng = np.random.default_rng(7)
    for latitude, include_centrifugal in ((48.0, False), (-33.0, True), (90.0, True)):
        parameters = PendulumParameters(
            latitude_deg=latitude,
            length_m=2.0,
            include_centrifugal=include_centrifugal,
        )
        model = create_model("nonlinear", parameters)
        omega = parameters.omega_vector_enu
        for _ in range(5):
            position = rng.normal(size=3)
            position *= parameters.length_m / np.linalg.norm(position)
            velocity = rng.normal(size=3)
            velocity -= position * np.dot(position, velocity) / parameters.length_m**2
            state = np.concatenate((position, velocity))
            a0 = np.array([0.0, 0.0, -parameters.gravity_m_s2])
            a0 = a0 + coriolis_acceleration(velocity, omega)
            if include_centrifugal:
                a0 = a0 + centrifugal_acceleration(position, omega)
            multiplier = (np.dot(velocity, velocity) + np.dot(position, a0)) / parameters.length_m**2
            expected = np.concatenate((velocity, a0 - multiplier * position))
            assert model.rhs(0.0, state) == pytest.approx(expected, rel=1e-13, abs=1e-13)


def test_nonlinear_acceleration_is_tangent_to_constraint() -> None:
    rng = np.random.default_rng(3)
    parameters = PendulumParameters(latitude_deg=25.0, length_m=3.0, include_centrifugal=True)
    model = create_model("nonlinear", parameters)
    for _ in range(10):
        position = rng.normal(size=3)
        position *= parameters.length_m / np.linalg.norm(position)
        velocity = rng.normal(size=3)
        velocity -= position * np.dot(position, velocity) / parameters.length_m**2
        state = np.concatenate((position, velocity))
        derivative = model.rhs(0.0, state)
        acceleration = derivative[3:]
        # Differentiate r.v = 0 once more: v.v + r.a = 0.
        assert float(np.dot(position, acceleration)) == pytest.approx(
            -float(np.dot(velocity, velocity)), rel=1e-12, abs=1e-12
        )


def test_nonlinear_initial_tangential_acceleration_reduces_to_simple_pendulum() -> None:
    theta = math.radians(20.0)
    parameters = PendulumParameters(
        latitude_deg=0.0,
        earth_rotation_rate_rad_s=0.0,
        length_m=1.0,
        gravity_m_s2=9.80665,
        amplitude_deg=20.0,
    )
    model = create_model("nonlinear", parameters)
    state = model.initial_state()
    acceleration = model.rhs(0.0, state)[3:]
    tangent = np.array([math.cos(theta), 0.0, math.sin(theta)])
    expected = -parameters.gravity_m_s2 * math.sin(theta) * tangent
    assert acceleration == pytest.approx(expected, rel=1e-13, abs=1e-13)


@pytest.mark.parametrize("include_centrifugal", [False, True])
def test_nonlinear_energy_derivative_vanishes_along_flow(include_centrifugal: bool) -> None:
    rng = np.random.default_rng(11)
    parameters = PendulumParameters(
        latitude_deg=37.0,
        length_m=2.0,
        mass_kg=1.7,
        amplitude_deg=30.0,
        include_centrifugal=include_centrifugal,
    )
    model = create_model("nonlinear", parameters)
    for _ in range(5):
        position = rng.normal(size=3)
        position *= parameters.length_m / np.linalg.norm(position)
        velocity = rng.normal(size=3)
        velocity -= position * np.dot(position, velocity) / parameters.length_m**2
        state = np.concatenate((position, velocity))
        derivative = model.rhs(0.0, state)
        energy = float(model.energy_from_state(state))
        # Directional finite difference of E along the flow.
        step = 1e-6
        plus = float(model.energy_from_state(state + step * derivative))
        minus = float(model.energy_from_state(state - step * derivative))
        scale = max(abs(energy), parameters.mass_kg * parameters.gravity_m_s2 * parameters.length_m)
        assert abs(plus - minus) / (2.0 * step) == pytest.approx(0.0, abs=1e-7 * scale)
        # Analytic energy gradient: dE/dr = m g z_hat + m Omega x (Omega x r)
        # (for the centrifugal variant), dE/dv = m v.  Its contraction with
        # the flow must vanish: Coriolis and constraint forces do no work.
        omega = parameters.omega_vector_enu
        gradient_position = np.array([0.0, 0.0, parameters.mass_kg * parameters.gravity_m_s2])
        if include_centrifugal:
            gradient_position = gradient_position + parameters.mass_kg * np.cross(
                omega, np.cross(omega, position)
            )
        gradient_velocity = parameters.mass_kg * velocity
        energy_rate = float(
            np.dot(gradient_position, derivative[:3]) + np.dot(gradient_velocity, derivative[3:])
        )
        assert abs(energy_rate) <= 1e-11 * parameters.mass_kg * parameters.gravity_m_s2 * parameters.length_m


def test_nonlinear_equilibrium_tension_and_energy_offset() -> None:
    parameters = PendulumParameters(mass_kg=2.5, length_m=7.0, gravity_m_s2=9.81, amplitude_deg=0.5)
    model = create_model("nonlinear", parameters)
    equilibrium = np.array([0.0, 0.0, -parameters.length_m, 0.0, 0.0, 0.0])
    diagnostics = model.diagnostics_from_state(equilibrium)
    expected_tension = parameters.mass_kg * parameters.gravity_m_s2
    assert float(diagnostics["tension_N"][0]) == pytest.approx(expected_tension, rel=1e-14)
    assert float(diagnostics["constraint_error_m"][0]) == pytest.approx(0.0, abs=1e-15)
    assert float(model.oscillation_energy_from_state(equilibrium)) == pytest.approx(0.0, abs=1e-12)
    initial = model.initial_state()
    initial_diagnostics = model.diagnostics_from_state(initial)
    assert float(initial_diagnostics["oscillation_energy_J"][0]) > 0.0
    assert float(initial_diagnostics["tension_N"][0]) == pytest.approx(
        parameters.mass_kg * parameters.gravity_m_s2 * math.cos(parameters.amplitude_rad), rel=1e-12
    )
    assert float(initial_diagnostics["constraint_error_m"][0]) == pytest.approx(0.0, abs=1e-14)


def test_nonlinear_diagnostics_are_vectorised_and_shapes_match() -> None:
    parameters = PendulumParameters(include_centrifugal=True)
    model = create_model("nonlinear", parameters)
    states = np.vstack([model.initial_state(), model.initial_state()])
    diagnostics = model.diagnostics_from_state(states)
    for key in ("energy_J", "oscillation_energy_J", "tension_N", "constraint_error_m"):
        assert key in diagnostics
        assert diagnostics[key].shape == (2,)
    single = model.diagnostics_from_state(states[0])
    assert single["energy_J"].shape == (1,)


def test_projection_restores_constraint_and_tangency() -> None:
    parameters = PendulumParameters(length_m=2.0)
    model = create_model("nonlinear", parameters)
    position = np.array([0.7, -0.4, -1.8])
    velocity = np.array([0.2, 0.3, 0.1])
    projected = model.project_state(np.concatenate((position, velocity)))
    new_position, new_velocity = projected[:3], projected[3:]
    assert np.linalg.norm(new_position) == pytest.approx(parameters.length_m, rel=1e-15)
    assert float(np.dot(new_position, new_velocity)) == pytest.approx(0.0, abs=1e-15)
    # The projection points along the radius and preserves radial velocity removal.
    assert np.cross(new_position, velocity) == pytest.approx(np.cross(new_position, new_velocity), abs=1e-15)
    with pytest.raises(ValueError):
        model.project_state(np.zeros(6))


def test_create_model_rejects_unknown_or_bad_names() -> None:
    parameters = PendulumParameters()
    with pytest.raises(ParameterValidationError):
        create_model("relativistic", parameters)
    with pytest.raises(ParameterValidationError):
        create_model(3, parameters)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        create_model("linear", "not parameters")  # type: ignore[arg-type]
    assert isinstance(create_model(" LINEAR ", parameters), LinearFoucaultModel)
