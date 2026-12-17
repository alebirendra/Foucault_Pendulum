"""Simulation engine: connect parameters, models, solvers, and diagnostics.

This module is independent of Matplotlib, Plotly, and Streamlit.  A
simulation is described by :class:`PendulumParameters` and
:class:`SimulationConfig`, and returns a :class:`SimulationResult` with the
state history and physical diagnostics.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import MODEL_NAMES, PendulumModel, create_model
from .parameters import PendulumParameters, SimulationConfig
from .solvers import solve_model
from .utils import (
    LargeAngleWarning,
    ParameterValidationError,
    SlackStringWarning,
    ensure_directory,
)

#: Recommended upper limit (degrees) for using the linear model quantitatively.
LINEAR_MODEL_RECOMMENDED_MAX_AMPLITUDE_DEG: float = 5.0


@dataclass
class SimulationResult:
    """A complete Foucault pendulum simulation.

    Attributes
    ----------
    t:
        Sample times (s), shape ``(N,)``.
    state:
        State history, shape ``(N, 4)`` for the linear model
        (``x, y, vx, vy``) or ``(N, 6)`` for the nonlinear model
        (``x, y, z, vx, vy, vz``).  Units are m and m s^-1.
    parameters, config:
        The inputs that produced the result.
    model_name, method:
        Model and solver names.
    energy_J:
        Total mechanical energy at each sample (J).
    oscillation_energy_J:
        Energy above the hanging equilibrium at each sample (J).
    tension_N:
        String tension at each sample (N), nonlinear model only.
    constraint_error_m:
        ``| |r| - L |`` at each sample (m), nonlinear model only.
    wall_time_s, solver_nfev, solver_nsteps:
        Solver performance statistics.
    warnings:
        Informative warnings issued while running or diagnosing the result.
    """

    t: np.ndarray
    state: np.ndarray
    parameters: PendulumParameters
    config: SimulationConfig
    model_name: str
    method: str
    energy_J: np.ndarray
    oscillation_energy_J: np.ndarray
    tension_N: np.ndarray | None = None
    constraint_error_m: np.ndarray | None = None
    wall_time_s: float = 0.0
    solver_nfev: int = 0
    solver_nsteps: int = 0
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def x(self) -> np.ndarray:
        """Eastward coordinate of the bob (m)."""
        return self.state[:, 0]

    @property
    def y(self) -> np.ndarray:
        """Northward coordinate of the bob (m)."""
        return self.state[:, 1]

    @property
    def z(self) -> np.ndarray | None:
        """Upward coordinate (m), or ``None`` for the linear model."""
        return self.state[:, 2] if self.state.shape[1] == 6 else None

    @property
    def vx(self) -> np.ndarray:
        """Eastward velocity (m s^-1)."""
        offset = 2 if self.state.shape[1] == 4 else 3
        return self.state[:, offset]

    @property
    def vy(self) -> np.ndarray:
        """Northward velocity (m s^-1)."""
        offset = 2 if self.state.shape[1] == 4 else 3
        return self.state[:, offset + 1]

    @property
    def vz(self) -> np.ndarray | None:
        """Upward velocity (m s^-1), or ``None`` for the linear model."""
        return self.state[:, 5] if self.state.shape[1] == 6 else None

    @property
    def is_nonlinear(self) -> bool:
        """True when the result contains a 3-D nonlinear trajectory."""
        return self.model_name == "nonlinear"

    @property
    def speed(self) -> np.ndarray:
        """Speed of the bob (m s^-1)."""
        return np.hypot(self.vx, self.vy)

    @property
    def max_energy_drift_J(self) -> float:
        """Largest absolute deviation of total energy from its initial value (J)."""
        return float(np.max(np.abs(self.energy_J - self.energy_J[0])))

    @property
    def relative_energy_drift(self) -> float:
        """Largest energy deviation divided by the initial oscillation energy."""
        initial_excess = float(self.oscillation_energy_J[0])
        scale = abs(initial_excess)
        if scale < 1e-300:
            scale = max(abs(float(self.parameters.mass_kg * self.parameters.gravity_m_s2 * self.parameters.length_m)), 1.0)
        return self.max_energy_drift_J / scale

    @property
    def min_tension_N(self) -> float | None:
        """Minimum tension (N), or ``None`` for the linear model."""
        return None if self.tension_N is None else float(np.min(self.tension_N))

    @property
    def max_constraint_error_m(self) -> float | None:
        """Largest length-constraint error (m), or ``None`` for the linear model."""
        if self.constraint_error_m is None:
            return None
        return float(np.max(self.constraint_error_m))

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy DataFrame of times, states, and diagnostics."""
        data: dict[str, np.ndarray] = {"t_s": self.t.copy(), "x_m": self.x.copy(), "y_m": self.y.copy()}
        if self.z is not None:
            data["z_m"] = self.z.copy()
        data["vx_m_s"] = self.vx.copy()
        data["vy_m_s"] = self.vy.copy()
        if self.vz is not None:
            data["vz_m_s"] = self.vz.copy()
        data["speed_m_s"] = self.speed.copy()
        data["energy_J"] = self.energy_J.copy()
        data["oscillation_energy_J"] = self.oscillation_energy_J.copy()
        if self.tension_N is not None:
            data["tension_N"] = self.tension_N.copy()
        if self.constraint_error_m is not None:
            data["constraint_error_m"] = self.constraint_error_m.copy()
        return pd.DataFrame(data)

    def save_csv(self, path: str | Path) -> Path:
        """Write the sample history to a CSV file and return its path."""
        destination = Path(path)
        ensure_directory(destination.parent)
        self.to_dataframe().to_csv(destination, index=False)
        return destination

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of inputs and diagnostics."""
        params = self.parameters
        summary: dict[str, Any] = {
            "model": self.model_name,
            "method": self.method,
            "latitude_deg": params.latitude_deg,
            "length_m": params.length_m,
            "gravity_m_s2": params.gravity_m_s2,
            "earth_rotation_rate_rad_s": params.earth_rotation_rate_rad_s,
            "amplitude_deg": params.amplitude_deg,
            "azimuth_deg": params.azimuth_deg,
            "mass_kg": params.mass_kg,
            "include_centrifugal": params.include_centrifugal,
            "duration_s": self.config.duration_s,
            "n_samples": int(self.t.size),
            "natural_frequency_rad_s": params.natural_frequency_rad_s,
            "linear_mode_frequency_rad_s": params.linear_mode_frequency_rad_s,
            "analytic_precession_rate_rad_s": params.precession_rate_rad_s,
            "analytic_precession_rate_deg_per_hour": params.precession_rate_deg_per_hour,
            "analytic_precession_period_hours": (
                None if math.isinf(params.precession_period_hours) else params.precession_period_hours
            ),
            "max_energy_drift_J": self.max_energy_drift_J,
            "relative_energy_drift": self.relative_energy_drift,
            "wall_time_s": self.wall_time_s,
            "solver_nfev": self.solver_nfev,
            "solver_nsteps": self.solver_nsteps,
            "warnings": list(self.warnings),
        }
        if self.tension_N is not None:
            summary["min_tension_N"] = float(np.min(self.tension_N))
            summary["max_tension_N"] = float(np.max(self.tension_N))
            summary["mean_tension_N"] = float(np.mean(self.tension_N))
        if self.constraint_error_m is not None:
            summary["max_constraint_error_m"] = float(np.max(self.constraint_error_m))
        return summary

    def save_summary_json(self, path: str | Path) -> Path:
        """Write :meth:`summary` to a JSON file and return its path."""
        destination = Path(path)
        ensure_directory(destination.parent)
        destination.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")
        return destination


class SimulationEngine:
    """Run one simulation from validated parameters and configuration."""

    def __init__(
        self,
        parameters: PendulumParameters | None = None,
        config: SimulationConfig | None = None,
        model: str = "nonlinear",
    ) -> None:
        self.parameters = parameters if parameters is not None else PendulumParameters()
        self.config = config if config is not None else SimulationConfig()
        if not isinstance(self.parameters, PendulumParameters):
            raise TypeError("parameters must be a PendulumParameters instance.")
        if not isinstance(self.config, SimulationConfig):
            raise TypeError("config must be a SimulationConfig instance.")
        if not isinstance(model, str) or model.strip().lower() not in MODEL_NAMES:
            raise ParameterValidationError(
                f"model must be one of {MODEL_NAMES}; got {model!r}."
            )
        self.model_name = model.strip().lower()
        if self.config.method == "analytic" and self.model_name != "linear":
            raise ParameterValidationError(
                "The analytic solver is available for the linear model only. "
                "Use method='dop853' or 'rk4' for the nonlinear model."
            )
        self.model: PendulumModel = create_model(self.model_name, self.parameters)

    def run(self) -> SimulationResult:
        """Integrate the model and attach physical diagnostics."""
        warnings_issued: list[str] = []
        if self.model_name == "linear" and (
            self.parameters.amplitude_deg > LINEAR_MODEL_RECOMMENDED_MAX_AMPLITUDE_DEG
        ):
            message = (
                "Linear model used at amplitude "
                f"{self.parameters.amplitude_deg:.3g} deg, above the recommended "
                f"{LINEAR_MODEL_RECOMMENDED_MAX_AMPLITUDE_DEG:.3g} deg small-angle range. "
                "Quantitative amplitude-dependent effects require the nonlinear model."
            )
            warnings.warn(message, LargeAngleWarning, stacklevel=2)
            warnings_issued.append(message)

        t_eval = self.config.time_grid()
        initial = self.model.initial_state()
        solved = solve_model(self.model, initial, t_eval, self.config)
        diagnostics = self.model.diagnostics_from_state(solved.y)

        tension = diagnostics.get("tension_N")
        constraint_error = diagnostics.get("constraint_error_m")
        if tension is not None and float(np.min(tension)) <= 0.0:
            message = (
                "The constraint tension became non-positive "
                f"(minimum {float(np.min(tension)):.3e} N). A string would go slack; "
                "the trajectory is that of a rigid massless rod."
            )
            warnings.warn(message, SlackStringWarning, stacklevel=2)
            warnings_issued.append(message)

        return SimulationResult(
            t=solved.t,
            state=solved.y,
            parameters=self.parameters,
            config=self.config,
            model_name=self.model_name,
            method=self.config.method,
            energy_J=np.asarray(diagnostics["energy_J"], dtype=float),
            oscillation_energy_J=np.asarray(diagnostics["oscillation_energy_J"], dtype=float),
            tension_N=None if tension is None else np.asarray(tension, dtype=float),
            constraint_error_m=None
            if constraint_error is None
            else np.asarray(constraint_error, dtype=float),
            wall_time_s=solved.wall_time_s,
            solver_nfev=solved.nfev,
            solver_nsteps=solved.nsteps,
            warnings=tuple(warnings_issued),
        )


def run_simulation(
    parameters: PendulumParameters | None = None,
    config: SimulationConfig | None = None,
    model: str = "nonlinear",
) -> SimulationResult:
    """Convenience wrapper around :class:`SimulationEngine`."""
    return SimulationEngine(parameters=parameters, config=config, model=model).run()
