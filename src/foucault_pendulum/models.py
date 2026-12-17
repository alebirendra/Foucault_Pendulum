"""Dynamical models of the Foucault pendulum.

Two models are provided:

``linear``
    The standard tangent-plane Foucault model with a linear restoring force
    and the horizontal Coriolis term.  State: ``[x, y, vx, vy]``.

``nonlinear``
    A three-dimensional spherical pendulum in the Earth-fixed frame with an
    exact length constraint, Coriolis force, and optional centrifugal tidal
    term.  State: ``[x, y, z, vx, vy, vz]``.

Both models use the ENU frame described in
:mod:`foucault_pendulum.parameters`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .parameters import PendulumParameters
from .physics import (
    centrifugal_acceleration,
    coriolis_acceleration,
    linear_analytic_state,
)
from .utils import ParameterValidationError

MODEL_NAMES: tuple[str, ...] = ("linear", "nonlinear")


class PendulumModel(ABC):
    """Abstract interface for a Foucault pendulum model.

    Subclasses implement the equations of motion independent of any solver,
    plotting, or user-interface code.
    """

    model_name: str = "abstract"
    state_dim: int = 0
    state_labels: tuple[str, ...] = ()

    def __init__(self, parameters: PendulumParameters) -> None:
        if not isinstance(parameters, PendulumParameters):
            raise TypeError("parameters must be a PendulumParameters instance.")
        self.parameters = parameters

    @abstractmethod
    def initial_state(self) -> np.ndarray:
        """Return the initial state vector from rest at the release point."""

    @abstractmethod
    def rhs(self, t: float, state: np.ndarray) -> np.ndarray:
        """Return the time derivative of the state vector."""

    @abstractmethod
    def energy_from_state(self, state: np.ndarray) -> np.ndarray:
        """Return total mechanical energy (J) for one state or an array of states."""

    @abstractmethod
    def oscillation_energy_from_state(self, state: np.ndarray) -> np.ndarray:
        """Return energy in excess of the hanging equilibrium (J)."""

    def project_state(self, state: np.ndarray) -> np.ndarray:
        """Project a state onto the model's constraints (identity by default)."""
        return np.array(state, dtype=float, copy=True)

    def diagnostics_from_state(self, states: np.ndarray) -> dict[str, np.ndarray]:
        """Return model-specific diagnostic arrays for saved states."""
        states = np.atleast_2d(np.asarray(states, dtype=float))
        return {"energy_J": self.energy_from_state(states)}

    def analytic_state(self, t: np.ndarray) -> np.ndarray:
        """Closed-form state for models that have one; otherwise raise."""
        raise NotImplementedError(f"The {self.model_name!r} model has no closed-form solution.")


class LinearFoucaultModel(PendulumModel):
    """Linear tangent-plane Foucault pendulum (small-angle model).

    The equations in the Earth-fixed ENU frame are

    .. math::

        \\ddot x = -\\omega_0^2 x + 2\\Omega_z \\dot y,
        \\qquad
        \\ddot y = -\\omega_0^2 y - 2\\Omega_z \\dot x,

    with :math:`\\omega_0=\\sqrt{g/L}` and :math:`\\Omega_z=\\Omega\\sin\\phi`.
    """

    model_name = "linear"
    state_dim = 4
    state_labels = ("x_m", "y_m", "vx_m_s", "vy_m_s")

    def initial_state(self) -> np.ndarray:
        params = self.parameters
        displacement = params.initial_horizontal_displacement_m
        return np.array(
            [
                displacement * math.cos(params.azimuth_rad),
                displacement * math.sin(params.azimuth_rad),
                0.0,
                0.0,
            ],
            dtype=float,
        )

    def rhs(self, t: float, state: np.ndarray) -> np.ndarray:
        params = self.parameters
        x, y, vx, vy = state
        omega0_sq = params.gravity_m_s2 / params.length_m
        omega_z = params.omega_vertical_rad_s
        return np.array(
            [
                vx,
                vy,
                2.0 * omega_z * vy - omega0_sq * x,
                -2.0 * omega_z * vx - omega0_sq * y,
            ],
            dtype=float,
        )

    def energy_from_state(self, state: np.ndarray) -> np.ndarray:
        states = np.asarray(state, dtype=float)
        params = self.parameters
        kinetic = 0.5 * params.mass_kg * (states[..., 2] ** 2 + states[..., 3] ** 2)
        potential = (
            0.5
            * params.mass_kg
            * (params.gravity_m_s2 / params.length_m)
            * (states[..., 0] ** 2 + states[..., 1] ** 2)
        )
        return kinetic + potential

    def oscillation_energy_from_state(self, state: np.ndarray) -> np.ndarray:
        # The linear potential is already zero at the origin.
        return self.energy_from_state(state)

    def diagnostics_from_state(self, states: np.ndarray) -> dict[str, np.ndarray]:
        states = np.atleast_2d(np.asarray(states, dtype=float))
        energy = self.energy_from_state(states)
        return {"energy_J": energy, "oscillation_energy_J": energy.copy()}

    def analytic_state(self, t: np.ndarray) -> np.ndarray:
        """Return the exact closed-form state; see :func:`linear_analytic_state`."""
        return linear_analytic_state(self.parameters, np.asarray(t, dtype=float))


class NonlinearSphericalPendulumModel(PendulumModel):
    """Three-dimensional constrained spherical pendulum in the rotating frame.

    The bob position :math:`\\mathbf r` relative to the pivot obeys

    .. math::

        \\ddot{\\mathbf r} =
        \\mathbf g_{\\mathrm{eff}}
        - 2\\boldsymbol\\Omega\\times\\dot{\\mathbf r}
        - \\boldsymbol\\Omega\\times(\\boldsymbol\\Omega\\times\\mathbf r)
        - \\lambda\\mathbf r,
        \\qquad |\\mathbf r| = L,

    where the last term is the constraint force per unit mass (tension
    pointing toward the pivot for :math:`\\lambda>0`).  The multiplier is
    obtained by differentiating the constraint twice:

    .. math::

        \\lambda = \\frac{v^2 + \\mathbf r\\cdot\\mathbf a_0}{L^2},
        \\qquad
        \\mathbf a_0 = \\mathbf g_{\\mathrm{eff}}
        -2\\boldsymbol\\Omega\\times\\mathbf v
        -\\boldsymbol\\Omega\\times(\\boldsymbol\\Omega\\times\\mathbf r).

    Here ``g_eff = (0, 0, -g)``, with ``g`` the local effective gravity that
    already includes the uniform centrifugal acceleration at the surface.
    The final centrifugal term in ``a_0`` is the small displacement-dependent
    tidal part and can be switched off with ``include_centrifugal=False``.
    """

    model_name = "nonlinear"
    state_dim = 6
    state_labels = ("x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s")

    def initial_state(self) -> np.ndarray:
        params = self.parameters
        theta = params.amplitude_rad
        azimuth = params.azimuth_rad
        radius = params.length_m
        return np.array(
            [
                radius * math.sin(theta) * math.cos(azimuth),
                radius * math.sin(theta) * math.sin(azimuth),
                -radius * math.cos(theta),
                0.0,
                0.0,
                0.0,
            ],
            dtype=float,
        )

    def _acceleration_without_constraint(self, state: np.ndarray) -> np.ndarray:
        """Return ``a0`` for states with shape ``(..., 6)``."""
        params = self.parameters
        states = np.asarray(state, dtype=float)
        position = states[..., :3]
        velocity = states[..., 3:]
        acceleration = np.zeros_like(position)
        acceleration[..., 2] = -params.gravity_m_s2
        omega = params.omega_vector_enu
        acceleration = acceleration + coriolis_acceleration(velocity, omega)
        if params.include_centrifugal:
            acceleration = acceleration + centrifugal_acceleration(position, omega)
        return acceleration

    def __init__(self, parameters: PendulumParameters) -> None:
        super().__init__(parameters)
        omega = parameters.omega_vector_enu
        self._omega_y = float(omega[1])
        self._omega_z = float(omega[2])
        self._omega_sq = float(np.dot(omega, omega))
        self._length_sq = parameters.length_m * parameters.length_m
        self._gravity = parameters.gravity_m_s2
        self._centrifugal = parameters.include_centrifugal

    def rhs(self, t: float, state: np.ndarray) -> np.ndarray:
        # Scalar arithmetic avoids per-step NumPy temporary arrays and is
        # roughly five times faster than the equivalent np.cross form.
        x, y, z, vx, vy, vz = state
        omega_y = self._omega_y
        omega_z = self._omega_z
        a0x = 2.0 * omega_z * vy - 2.0 * omega_y * vz
        a0y = -2.0 * omega_z * vx
        a0z = -self._gravity + 2.0 * omega_y * vx
        if self._centrifugal:
            omega_dot_r = omega_y * y + omega_z * z
            a0x += self._omega_sq * x
            a0y += self._omega_sq * y - omega_y * omega_dot_r
            a0z += self._omega_sq * z - omega_z * omega_dot_r
        multiplier = (
            vx * vx + vy * vy + vz * vz + x * a0x + y * a0y + z * a0z
        ) / self._length_sq
        return np.array(
            [
                vx,
                vy,
                vz,
                a0x - multiplier * x,
                a0y - multiplier * y,
                a0z - multiplier * z,
            ],
            dtype=float,
        )

    def project_state(self, state: np.ndarray) -> np.ndarray:
        """Project position to ``|r| = L`` and velocity to the tangent plane."""
        params = self.parameters
        vector = np.array(state, dtype=float, copy=True)
        position = vector[:3]
        velocity = vector[3:]
        norm = float(np.linalg.norm(position))
        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError("Cannot project a state with zero or non-finite position.")
        position_new = position * (params.length_m / norm)
        length_sq = params.length_m * params.length_m
        tangent = np.dot(position_new, velocity)
        velocity_new = velocity - tangent * position_new / length_sq
        vector[:3] = position_new
        vector[3:] = velocity_new
        return vector

    def energy_from_state(self, state: np.ndarray) -> np.ndarray:
        """Total energy ``T + m g z - (1/2) m |Omega x r|^2`` (J)."""
        states = np.asarray(state, dtype=float)
        params = self.parameters
        position = states[..., :3]
        velocity = states[..., 3:]
        kinetic = 0.5 * params.mass_kg * np.sum(velocity * velocity, axis=-1)
        potential = params.mass_kg * params.gravity_m_s2 * position[..., 2]
        if params.include_centrifugal:
            omega = params.omega_vector_enu
            cross = np.cross(omega, position)
            potential = potential - 0.5 * params.mass_kg * np.sum(cross * cross, axis=-1)
        return kinetic + potential

    def oscillation_energy_from_state(self, state: np.ndarray) -> np.ndarray:
        """Energy relative to the hanging equilibrium ``r = (0, 0, -L)`` (J)."""
        params = self.parameters
        position = np.asarray(state, dtype=float)[..., :3]
        reference = self.energy_from_state(
            np.array([0.0, 0.0, -params.length_m, 0.0, 0.0, 0.0])
        )
        return self.energy_from_state(state) - reference

    def _tension_from_state(self, states: np.ndarray) -> np.ndarray:
        params = self.parameters
        position = states[..., :3]
        velocity = states[..., 3:]
        a0 = self._acceleration_without_constraint(states)
        multiplier = np.sum(velocity * velocity, axis=-1) + np.sum(position * a0, axis=-1)
        multiplier = multiplier / (params.length_m * params.length_m)
        return params.mass_kg * multiplier * params.length_m

    def _constraint_error(self, states: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(states[..., :3], axis=-1)
        return np.abs(norms - self.parameters.length_m)

    def diagnostics_from_state(self, states: np.ndarray) -> dict[str, np.ndarray]:
        states = np.atleast_2d(np.asarray(states, dtype=float))
        return {
            "energy_J": self.energy_from_state(states),
            "oscillation_energy_J": self.oscillation_energy_from_state(states),
            "tension_N": self._tension_from_state(states),
            "constraint_error_m": self._constraint_error(states),
        }


def create_model(name: str, parameters: PendulumParameters) -> PendulumModel:
    """Create a model by name.

    Parameters
    ----------
    name:
        ``"linear"`` or ``"nonlinear"`` (case-insensitive).
    parameters:
        Validated physical parameters.
    """
    if not isinstance(name, str):
        raise ParameterValidationError(f"model name must be a string; got {name!r}.")
    key = name.strip().lower()
    if key == "linear":
        return LinearFoucaultModel(parameters)
    if key == "nonlinear":
        return NonlinearSphericalPendulumModel(parameters)
    raise ParameterValidationError(
        f"Unknown model {name!r}; choose one of {MODEL_NAMES}."
    )


def model_metadata(model: PendulumModel) -> dict[str, Any]:
    """Return lightweight metadata for reports and tables."""
    return {
        "model_name": model.model_name,
        "state_dim": model.state_dim,
        "state_labels": list(model.state_labels),
    }
