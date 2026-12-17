"""Analytical relations and exact reference solutions for a Foucault pendulum.

All formulas use SI units and the ENU convention described in
:mod:`foucault_pendulum.parameters`.  The functions in this module contain no
numerical time integration; they provide independent references for the
solvers in :mod:`foucault_pendulum.solvers`.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ellipk

from .parameters import PendulumParameters
from .utils import EARTH_ROTATION_RATE_RAD_S, AnalysisError, ParameterValidationError

TWO_PI = 2.0 * math.pi


def coriolis_acceleration(velocity: np.ndarray, omega_vector: np.ndarray) -> np.ndarray:
    """Coriolis acceleration ``-2 Omega x v`` (m s^-2).

    Parameters
    ----------
    velocity:
        Velocity vector(s) with a final axis of length 3 (m s^-1).
    omega_vector:
        Earth angular velocity vector in ENU coordinates (rad s^-1).
    """
    v = np.asarray(velocity, dtype=float)
    omega = np.asarray(omega_vector, dtype=float)
    if v.shape[-1] != 3 or omega.shape != (3,):
        raise ValueError("velocity must have final dimension 3 and omega_vector shape (3,).")
    return -2.0 * np.cross(omega, v)


def centrifugal_acceleration(position: np.ndarray, omega_vector: np.ndarray) -> np.ndarray:
    """Centrifugal acceleration ``-Omega x (Omega x r)`` (m s^-2).

    This is the acceleration associated with the Earth-fixed frame at the
    point ``r`` relative to the suspension point.  At the surface the
    spatially uniform part is absorbed into the local effective gravity.
    """
    r = np.asarray(position, dtype=float)
    omega = np.asarray(omega_vector, dtype=float)
    if r.shape[-1] != 3 or omega.shape != (3,):
        raise ValueError("position must have final dimension 3 and omega_vector shape (3,).")
    return -np.cross(omega, np.cross(omega, r))


def analytical_precession_rate(
    latitude_deg: float,
    earth_rotation_rate_rad_s: float = EARTH_ROTATION_RATE_RAD_S,
) -> float:
    """Linear-model precession rate ``-Omega sin(latitude)`` (rad s^-1)."""
    latitude = float(latitude_deg)
    omega = float(earth_rotation_rate_rad_s)
    if not math.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
        raise ParameterValidationError("latitude_deg must lie in [-90, 90].")
    if not math.isfinite(omega) or omega < 0.0:
        raise ParameterValidationError("earth_rotation_rate_rad_s must be finite and non-negative.")
    return -omega * math.sin(math.radians(latitude))


def analytical_precession_period_s(
    latitude_deg: float,
    earth_rotation_rate_rad_s: float = EARTH_ROTATION_RATE_RAD_S,
) -> float:
    """Precession period ``2*pi / |Omega sin(latitude)|`` (s); ``inf`` at equator."""
    rate = abs(analytical_precession_rate(latitude_deg, earth_rotation_rate_rad_s))
    return math.inf if rate == 0.0 else TWO_PI / rate


def infer_latitude_from_precession(
    precession_rate_rad_s: float,
    earth_rotation_rate_rad_s: float = EARTH_ROTATION_RATE_RAD_S,
) -> float:
    """Infer latitude (degrees, north positive) from a measured precession rate.

    The linear relation is ``rate = -Omega sin(phi)``.  A positive rate
    (counter-clockwise from above) therefore implies a southern latitude.
    """
    rate = float(precession_rate_rad_s)
    omega = float(earth_rotation_rate_rad_s)
    if not math.isfinite(rate):
        raise ParameterValidationError("precession_rate_rad_s must be finite.")
    if not math.isfinite(omega) or omega <= 0.0:
        raise ParameterValidationError(
            "earth_rotation_rate_rad_s must be finite and positive to infer latitude."
        )
    sine = -rate / omega
    if abs(sine) > 1.0 + 1e-12:
        raise ParameterValidationError(
            "|precession_rate| exceeds Earth's rotation rate; "
            "the linear Foucault relation cannot represent this value."
        )
    sine = float(np.clip(sine, -1.0, 1.0))
    return math.degrees(math.asin(sine))


def infer_precession_rate_from_latitude(
    latitude_deg: float,
    earth_rotation_rate_rad_s: float = EARTH_ROTATION_RATE_RAD_S,
) -> float:
    """Alias of :func:`analytical_precession_rate` with an explicit name."""
    return analytical_precession_rate(latitude_deg, earth_rotation_rate_rad_s)


def planar_pendulum_exact_period(length_m: float, gravity_m_s2: float, amplitude_rad: float) -> float:
    """Exact period of a planar simple pendulum released from rest (s).

    The period is

    .. math::

        T = 4 \\sqrt{\\frac{L}{g}}\\,
            K\\!\\left(\\sin^2\\frac{\\theta_0}{2}\\right),

    where ``K`` is the complete elliptic integral of the first kind.  This is
    the independent reference for the nonlinear model with ``Omega = 0`` and
    motion confined to a vertical plane.
    """
    length = float(length_m)
    gravity = float(gravity_m_s2)
    amplitude = float(amplitude_rad)
    if not (math.isfinite(length) and length > 0.0):
        raise ParameterValidationError("length_m must be finite and positive.")
    if not (math.isfinite(gravity) and gravity > 0.0):
        raise ParameterValidationError("gravity_m_s2 must be finite and positive.")
    if not (math.isfinite(amplitude) and 0.0 <= amplitude < math.pi):
        raise ParameterValidationError("amplitude_rad must lie in [0, pi).")
    parameter = math.sin(amplitude / 2.0) ** 2
    return 4.0 * math.sqrt(length / gravity) * float(ellipk(parameter))


def planar_pendulum_exact_frequency(length_m: float, gravity_m_s2: float, amplitude_rad: float) -> float:
    """Exact angular frequency ``2*pi / T`` of a planar pendulum (rad s^-1)."""
    return TWO_PI / planar_pendulum_exact_period(length_m, gravity_m_s2, amplitude_rad)


def planar_pendulum_amplitude_series(amplitude_rad: float) -> dict[str, float]:
    """Small-amplitude period expansion for a planar pendulum.

    Returns the small-angle period ``T0`` and the series
    ``T = T0 * (1 + theta0^2/16 + 11 theta0^4/3072 + ...)``.  This is a
    reference for the small-amplitude behaviour, not for large angles.
    """
    theta = float(amplitude_rad)
    if not (math.isfinite(theta) and 0.0 <= theta < math.pi):
        raise ParameterValidationError("amplitude_rad must lie in [0, pi).")
    theta2 = theta * theta
    return {
        "quadratic_coefficient": 1.0 / 16.0,
        "quartic_coefficient": 11.0 / 3072.0,
        "theta0_squared": theta2,
    }


def linear_analytic_solution_from_state(
    t: np.ndarray,
    z0: complex,
    v0: complex,
    omega_0: float,
    omega_z: float,
) -> np.ndarray:
    """Closed-form solution of the linear Coriolis equations.

    The complex horizontal coordinate ``z = x + i y`` obeys

    .. math:: \\ddot z + 2 i \\Omega_z \\dot z + \\omega_0^2 z = 0.

    The eigenfrequency is ``omega_1 = sqrt(omega_0^2 + Omega_z^2)``.  With
    ``z(0) = z0`` and ``zdot(0) = v0`` the solution is

    .. math::

        z(t) = e^{-i\\Omega_z t}
        \\left[C e^{i\\omega_1 t} + D e^{-i\\omega_1 t}\\right],

    where

    .. math::

        C = \\frac{1}{2}\\left(z_0 + \\frac{\\Omega_z z_0 - i v_0}{\\omega_1}\\right),
        \\quad
        D = \\frac{1}{2}\\left(z_0 - \\frac{\\Omega_z z_0 - i v_0}{\\omega_1}\\right).
    """
    times = np.asarray(t, dtype=float)
    if times.ndim != 1:
        raise ValueError("t must be a one-dimensional array.")
    if not (math.isfinite(omega_0) and omega_0 > 0.0):
        raise ParameterValidationError("omega_0 must be finite and positive.")
    if not math.isfinite(omega_z):
        raise ParameterValidationError("omega_z must be finite.")
    omega_1 = math.hypot(omega_0, omega_z)
    z0 = complex(z0)
    v0 = complex(v0)
    alpha = (omega_z * z0 - 1j * v0) / omega_1
    c_plus = 0.5 * (z0 + alpha)
    c_minus = 0.5 * (z0 - alpha)
    envelope = np.exp(-1j * omega_z * times)
    forward = np.exp(1j * omega_1 * times)
    backward = np.exp(-1j * omega_1 * times)
    z = envelope * (c_plus * forward + c_minus * backward)
    z_dot = envelope * (
        1j * (omega_1 - omega_z) * c_plus * forward
        - 1j * (omega_1 + omega_z) * c_minus * backward
    )
    return np.column_stack((z.real, z.imag, z_dot.real, z_dot.imag))


def linear_analytic_state(parameters: PendulumParameters, t: np.ndarray) -> np.ndarray:
    """Closed-form state of the linear model from rest at the release point.

    Returns an array of shape ``(len(t), 4)`` with columns
    ``[x, y, vx, vy]`` in SI units.
    """
    displacement = parameters.initial_horizontal_displacement_m
    z0 = displacement * complex(math.cos(parameters.azimuth_rad), math.sin(parameters.azimuth_rad))
    return linear_analytic_solution_from_state(
        t=t,
        z0=z0,
        v0=0.0j,
        omega_0=parameters.natural_frequency_rad_s,
        omega_z=parameters.omega_vertical_rad_s,
    )


def precession_rate_sensitivity(
    parameters: PendulumParameters,
) -> dict[str, float]:
    """First derivatives of the linear precession rate.

    Returns
    -------
    dict
        ``d_rate_d_latitude`` in rad s^-1 per radian, and
        ``d_rate_d_omega`` equal to ``-sin(latitude)`` (dimensionless).
        The precession rate does not depend on length, mass, gravity, or
        amplitude in the linear model.
    """
    phi = parameters.latitude_rad
    omega = parameters.earth_rotation_rate_rad_s
    return {
        "d_rate_d_latitude_rad_s_per_rad": -omega * math.cos(phi),
        "d_rate_d_omega_dimensionless": -math.sin(phi),
    }


def precession_rate_uncertainty(
    parameters: PendulumParameters,
    latitude_sigma_deg: float = 0.0,
    rotation_rate_relative_sigma: float = 0.0,
) -> dict[str, float]:
    """Propagate latitude and Earth-rate uncertainties to the precession rate.

    Both inputs are treated as independent, symmetric 1-sigma uncertainties.
    The result is in rad s^-1.  The linear model gives

    .. math::

        \\sigma_{\\omega_p}^2 =
        (\\Omega\\cos\\phi)^2 \\sigma_\\phi^2 +
        (\\sin\\phi)^2 \\sigma_\\Omega^2.
    """
    if not math.isfinite(latitude_sigma_deg) or latitude_sigma_deg < 0.0:
        raise ParameterValidationError("latitude_sigma_deg must be finite and non-negative.")
    if not math.isfinite(rotation_rate_relative_sigma) or rotation_rate_relative_sigma < 0.0:
        raise ParameterValidationError(
            "rotation_rate_relative_sigma must be finite and non-negative."
        )
    sensitivity = precession_rate_sensitivity(parameters)
    sigma_phi = math.radians(float(latitude_sigma_deg))
    sigma_omega = parameters.earth_rotation_rate_rad_s * float(rotation_rate_relative_sigma)
    latitude_component = sensitivity["d_rate_d_latitude_rad_s_per_rad"] * sigma_phi
    rotation_component = sensitivity["d_rate_d_omega_dimensionless"] * sigma_omega
    combined = math.hypot(latitude_component, rotation_component)
    return {
        "combined_rad_s": combined,
        "latitude_contribution_rad_s": abs(latitude_component),
        "rotation_contribution_rad_s": abs(rotation_component),
        "combined_deg_per_hour": math.degrees(combined) * 3600.0,
    }


def relative_error_percent(measured: float, reference: float) -> float:
    """Return ``100 * (measured - reference) / |reference|``; ``inf`` if reference is 0."""
    ref = float(reference)
    if ref == 0.0:
        return math.inf if measured != 0.0 else 0.0
    return 100.0 * (float(measured) - ref) / abs(ref)


def check_finite_signal(values: np.ndarray, name: str = "signal") -> np.ndarray:
    """Validate a finite one-dimensional signal and return it as float array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise AnalysisError(f"{name} must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(arr)):
        raise AnalysisError(f"{name} contains non-finite values.")
    return arr
