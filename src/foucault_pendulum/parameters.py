"""Validated physical parameters and simulation settings.

Coordinate convention
---------------------
The Earth-fixed local frame is east-north-up (ENU):

* ``x`` points east,
* ``y`` points north,
* ``z`` points up.

Latitude ``phi`` is positive north.  The Earth's angular velocity vector is

.. math:: \\boldsymbol{\\Omega} = \\Omega (0, \\cos\\phi, \\sin\\phi),

so its local vertical component is :math:`\\Omega_z = \\Omega\\sin\\phi`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from .utils import (
    EARTH_ROTATION_RATE_RAD_S,
    STANDARD_GRAVITY,
    ParameterValidationError,
    finite_float,
    positive_float,
)

MethodName = Literal["analytic", "rk4", "dop853", "rk45"]
VALID_METHODS: tuple[str, ...] = ("analytic", "rk4", "dop853", "rk45")


@dataclass(frozen=True)
class PendulumParameters:
    """Physical parameters of a Foucault pendulum at a fixed latitude.

    Parameters
    ----------
    latitude_deg:
        Geographic latitude in degrees, in ``[-90, 90]``; positive north.
    length_m:
        Pendulum length from suspension point to bob centre (m), positive.
    gravity_m_s2:
        Local effective gravitational acceleration (m s^-2), positive.
    earth_rotation_rate_rad_s:
        Sidereal rotation rate of the Earth (rad s^-1), non-negative.
        The default is ``2*pi / 86164.0905 s``.
    amplitude_deg:
        Initial angular amplitude from the downward vertical (degrees),
        in ``(0, 90]``.  The bob is released from rest.
    azimuth_deg:
        Initial horizontal direction of the bob from east toward north
        (degrees).  The initial swing plane contains this direction.
    mass_kg:
        Bob mass (kg), positive.  Mass cancels from the small-angle motion
        but sets energy and tension.
    include_centrifugal:
        If ``True``, the nonlinear model keeps the centrifugal term
        :math:`-\\boldsymbol{\\Omega}\\times(\\boldsymbol{\\Omega}\\times\\mathbf r)`
        caused by displacement from the suspension point.  It is a tiny
        tidal correction (order ``Omega^2 L / g``) and is off by default.
        The linear model never includes it; see the documentation.
    """

    latitude_deg: float = 48.8566
    length_m: float = 10.0
    gravity_m_s2: float = STANDARD_GRAVITY
    earth_rotation_rate_rad_s: float = EARTH_ROTATION_RATE_RAD_S
    amplitude_deg: float = 1.0
    azimuth_deg: float = 0.0
    mass_kg: float = 1.0
    include_centrifugal: bool = False

    def __post_init__(self) -> None:
        latitude = finite_float("latitude_deg", self.latitude_deg)
        if not -90.0 <= latitude <= 90.0:
            raise ParameterValidationError(
                f"latitude_deg must lie in [-90, 90]; got {self.latitude_deg!r}."
            )
        length = positive_float("length_m", self.length_m)
        gravity = positive_float("gravity_m_s2", self.gravity_m_s2)
        omega = positive_float(
            "earth_rotation_rate_rad_s", self.earth_rotation_rate_rad_s, allow_zero=True
        )
        amplitude = finite_float("amplitude_deg", self.amplitude_deg)
        if not 0.0 < amplitude <= 90.0:
            raise ParameterValidationError(
                "amplitude_deg must lie in (0, 90] for a bob released from rest "
                f"on a taut string; got {self.amplitude_deg!r}."
            )
        azimuth = finite_float("azimuth_deg", self.azimuth_deg)
        mass = positive_float("mass_kg", self.mass_kg)
        if not isinstance(self.include_centrifugal, bool):
            raise ParameterValidationError(
                "include_centrifugal must be a boolean; "
                f"got {self.include_centrifugal!r}."
            )
        object.__setattr__(self, "latitude_deg", latitude)
        object.__setattr__(self, "length_m", length)
        object.__setattr__(self, "gravity_m_s2", gravity)
        object.__setattr__(self, "earth_rotation_rate_rad_s", omega)
        object.__setattr__(self, "amplitude_deg", amplitude)
        object.__setattr__(self, "azimuth_deg", azimuth)
        object.__setattr__(self, "mass_kg", mass)

    # ------------------------------------------------------------------
    # Geometry and kinematics
    # ------------------------------------------------------------------
    @property
    def latitude_rad(self) -> float:
        """Latitude in radians."""
        return math.radians(self.latitude_deg)

    @property
    def amplitude_rad(self) -> float:
        """Initial angular amplitude in radians."""
        return math.radians(self.amplitude_deg)

    @property
    def azimuth_rad(self) -> float:
        """Initial azimuth in radians, measured counter-clockwise from east."""
        return math.radians(self.azimuth_deg)

    @property
    def omega_vector_enu(self) -> np.ndarray:
        """Earth angular velocity vector in local ENU coordinates (rad s^-1)."""
        phi = self.latitude_rad
        return self.earth_rotation_rate_rad_s * np.array(
            [0.0, math.cos(phi), math.sin(phi)], dtype=float
        )

    @property
    def omega_vertical_rad_s(self) -> float:
        """Local vertical component ``Omega * sin(latitude)`` (rad s^-1)."""
        return self.earth_rotation_rate_rad_s * math.sin(self.latitude_rad)

    @property
    def initial_horizontal_displacement_m(self) -> float:
        """Horizontal distance of the release point from the vertical (m)."""
        return self.length_m * math.sin(self.amplitude_rad)

    # ------------------------------------------------------------------
    # Frequencies and precession
    # ------------------------------------------------------------------
    @property
    def natural_frequency_rad_s(self) -> float:
        """Small-angle pendulum frequency ``sqrt(g / L)`` (rad s^-1)."""
        return math.sqrt(self.gravity_m_s2 / self.length_m)

    @property
    def natural_period_s(self) -> float:
        """Small-angle pendulum period ``2*pi*sqrt(L / g)`` (s)."""
        return 2.0 * math.pi / self.natural_frequency_rad_s

    @property
    def linear_mode_frequency_rad_s(self) -> float:
        """Exact eigenfrequency of the linear Coriolis model (rad s^-1).

        It is ``sqrt(omega_0^2 + Omega_z^2)``, not simply ``omega_0``.
        """
        return math.hypot(self.natural_frequency_rad_s, self.omega_vertical_rad_s)

    @property
    def precession_rate_rad_s(self) -> float:
        """Precession rate of the swing plane in the linear model (rad s^-1).

        Positive means counter-clockwise when viewed from above.  In the
        northern hemisphere the value is negative (clockwise).
        """
        return -self.omega_vertical_rad_s

    @property
    def precession_rate_deg_per_hour(self) -> float:
        """Precession rate in degrees per hour (positive = counter-clockwise)."""
        return math.degrees(self.precession_rate_rad_s) * 3600.0

    @property
    def precession_period_s(self) -> float:
        """Precession period ``2*pi / |Omega sin(phi)|`` (s), ``inf`` at equator."""
        rate = abs(self.omega_vertical_rad_s)
        if rate == 0.0:
            return math.inf
        return 2.0 * math.pi / rate

    @property
    def precession_period_hours(self) -> float:
        """Precession period in hours (``inf`` at the equator)."""
        return self.precession_period_s / 3600.0

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary of the parameters."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "PendulumParameters":
        """Build parameters from a mapping, ignoring unknown keys."""
        allowed = {field_name for field_name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in values.items() if key in allowed})


@dataclass(frozen=True)
class SimulationConfig:
    """Numerical and sampling settings for a simulation.

    Attributes
    ----------
    duration_s:
        Total simulated physical time (s), positive.
    sample_dt_s:
        Desired spacing of saved output samples (s).  The final sample is
        always exactly at ``duration_s``; the actual spacing is at most this
        value.
    method:
        One of ``"analytic"``, ``"rk4"``, ``"dop853"``, ``"rk45"``.
        ``"analytic"`` is available for the linear model only.
    fixed_step_s:
        Maximum substep for the fixed-step classical RK4 solver (s).
        Ignored by the other methods.
    rtol, atol:
        Relative and absolute tolerances for adaptive solvers.
    max_step_s:
        Optional largest internal step for adaptive solvers (s).  ``None``
        lets the solver choose.  A finite value can resolve fast forcing.
    project_constraints:
        For the nonlinear model, project position and velocity onto the
        length constraint.  RK4 projects after every substep; adaptive
        solvers project saved samples.  Projection removes constraint drift
        to machine precision without changing the physical order of accuracy.
    """

    duration_s: float = 3600.0
    sample_dt_s: float = 0.1
    method: MethodName = "dop853"
    fixed_step_s: float = 0.02
    rtol: float = 1e-10
    atol: float = 1e-12
    max_step_s: float | None = None
    project_constraints: bool = True

    def __post_init__(self) -> None:
        duration = positive_float("duration_s", self.duration_s)
        sample_dt = positive_float("sample_dt_s", self.sample_dt_s)
        fixed_step = positive_float("fixed_step_s", self.fixed_step_s)
        rtol = positive_float("rtol", self.rtol)
        atol = positive_float("atol", self.atol)
        if self.max_step_s is not None:
            max_step = positive_float("max_step_s", self.max_step_s)
            object.__setattr__(self, "max_step_s", max_step)
        if not isinstance(self.method, str) or self.method.lower() not in VALID_METHODS:
            raise ParameterValidationError(
                f"method must be one of {VALID_METHODS}; got {self.method!r}."
            )
        if not isinstance(self.project_constraints, bool):
            raise ParameterValidationError(
                "project_constraints must be a boolean; "
                f"got {self.project_constraints!r}."
            )
        object.__setattr__(self, "duration_s", duration)
        object.__setattr__(self, "sample_dt_s", sample_dt)
        object.__setattr__(self, "fixed_step_s", fixed_step)
        object.__setattr__(self, "rtol", rtol)
        object.__setattr__(self, "atol", atol)
        object.__setattr__(self, "method", self.method.lower())

    @property
    def n_intervals(self) -> int:
        """Number of equal output intervals covering ``duration_s``."""
        raw = self.duration_s / self.sample_dt_s
        return max(1, int(math.ceil(raw - 1e-12)))

    @property
    def n_samples(self) -> int:
        """Number of saved samples, including both endpoints."""
        return self.n_intervals + 1

    @property
    def output_dt_s(self) -> float:
        """Actual output spacing after snapping the final sample to ``duration_s``."""
        return self.duration_s / self.n_intervals

    def time_grid(self) -> np.ndarray:
        """Return the uniform output time grid in seconds."""
        return np.linspace(0.0, self.duration_s, self.n_samples)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary of the configuration."""
        return asdict(self)
