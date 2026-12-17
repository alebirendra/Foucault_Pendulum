"""Foucault pendulum: a validated numerical laboratory for Earth's rotation.

Quick start
-----------
>>> from foucault_pendulum import PendulumParameters, SimulationConfig, run_simulation
>>> params = PendulumParameters(latitude_deg=48.8566, length_m=10.0, amplitude_deg=1.0)
>>> config = SimulationConfig(duration_s=3600.0, sample_dt_s=0.1, method="dop853")
>>> result = run_simulation(params, config, model="nonlinear")
>>> round(result.parameters.precession_rate_deg_per_hour, 4)
-11.3269
"""

from __future__ import annotations

from .analysis import (
    PrecessionEstimate,
    TrajectoryAnalysis,
    analyze_simulation,
    estimate_angular_frequency,
    estimate_precession,
    infer_latitude_from_series,
    period_from_velocity_zero_crossings,
    plane_orientation,
    sweep_parameters,
)
from .models import (
    LinearFoucaultModel,
    NonlinearSphericalPendulumModel,
    PendulumModel,
    create_model,
)
from .parameters import PendulumParameters, SimulationConfig
from .physics import (
    analytical_precession_period_s,
    analytical_precession_rate,
    infer_latitude_from_precession,
    linear_analytic_state,
    planar_pendulum_exact_period,
    precession_rate_uncertainty,
)
from .simulation import SimulationEngine, SimulationResult, run_simulation
from .utils import (
    EARTH_ROTATION_RATE_RAD_S,
    SIDEREAL_DAY_S,
    STANDARD_GRAVITY,
    AnalysisError,
    FoucaultPendulumError,
    LargeAngleWarning,
    ParameterValidationError,
    SlackStringWarning,
    SolverError,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "PendulumParameters",
    "SimulationConfig",
    "SimulationEngine",
    "SimulationResult",
    "run_simulation",
    "PendulumModel",
    "LinearFoucaultModel",
    "NonlinearSphericalPendulumModel",
    "create_model",
    "PrecessionEstimate",
    "TrajectoryAnalysis",
    "analyze_simulation",
    "estimate_precession",
    "estimate_angular_frequency",
    "plane_orientation",
    "period_from_velocity_zero_crossings",
    "infer_latitude_from_series",
    "sweep_parameters",
    "analytical_precession_rate",
    "analytical_precession_period_s",
    "infer_latitude_from_precession",
    "linear_analytic_state",
    "planar_pendulum_exact_period",
    "precession_rate_uncertainty",
    "EARTH_ROTATION_RATE_RAD_S",
    "SIDEREAL_DAY_S",
    "STANDARD_GRAVITY",
    "FoucaultPendulumError",
    "ParameterValidationError",
    "SolverError",
    "AnalysisError",
    "LargeAngleWarning",
    "SlackStringWarning",
]
