"""Time-integration algorithms for Foucault pendulum models.

The module provides three independent ways to obtain a trajectory:

* a closed-form solution for the linear model (reference, no time stepping),
* classical fourth-order Runge-Kutta (fixed step),
* adaptive explicit Runge-Kutta methods from SciPy (DOP853 by default).

All solvers share the :class:`SolverResult` return type and the
:func:`solve_model` dispatcher.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .models import LinearFoucaultModel, PendulumModel
from .parameters import SimulationConfig
from .utils import SolverError, Timer


@dataclass
class SolverResult:
    """Output of a time-integration run.

    Attributes
    ----------
    t:
        Times of saved states, shape ``(N,)``, in seconds.
    y:
        Saved states, shape ``(N, state_dim)``, in SI units.
    nfev:
        Number of right-hand-side evaluations.
    nsteps:
        Number of accepted integration steps (substeps for RK4).
    wall_time_s:
        Wall-clock integration time in seconds.
    """

    t: np.ndarray
    y: np.ndarray
    nfev: int
    nsteps: int
    wall_time_s: float


def _validate_time_grid(t_eval: np.ndarray) -> np.ndarray:
    t = np.asarray(t_eval, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise SolverError("t_eval must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(t)):
        raise SolverError("t_eval contains non-finite values.")
    if t.size > 1 and np.any(np.diff(t) <= 0.0):
        raise SolverError("t_eval must be strictly increasing.")
    return t


def rk4_solve(
    model: PendulumModel,
    y0: np.ndarray,
    t_eval: np.ndarray,
    *,
    max_step_s: float,
    project: bool = True,
) -> SolverResult:
    """Integrate an ODE with classical fourth-order Runge-Kutta.

    The solver steps from one requested output time to the next using
    ``ceil(delta_t / max_step_s)`` equal substeps, so every requested time is
    hit exactly.  When ``project`` is true, ``model.project_state`` is called
    after each substep; for the nonlinear model this removes constraint drift.

    Global error of RK4 is ``O(h^4)`` in the step size for smooth problems.
    Each substep costs four right-hand-side evaluations.
    """
    if not (math.isfinite(max_step_s) and max_step_s > 0.0):
        raise SolverError("max_step_s must be finite and positive.")
    t = _validate_time_grid(t_eval)
    y = np.asarray(y0, dtype=float).copy()
    if y.ndim != 1 or y.size != model.state_dim:
        raise SolverError(
            f"Initial state has shape {y.shape}; expected ({model.state_dim},)."
        )
    if not np.all(np.isfinite(y)):
        raise SolverError("Initial state contains non-finite values.")

    states = np.empty((t.size, model.state_dim), dtype=float)
    states[0] = y
    if t.size == 1:
        return SolverResult(t=t.copy(), y=states, nfev=0, nsteps=0, wall_time_s=0.0)

    rhs = model.rhs
    nfev = 0
    nsteps = 0
    with Timer() as timer:
        for index in range(1, t.size):
            start = float(t[index - 1])
            interval = float(t[index] - start)
            n_sub = max(1, int(math.ceil(interval / max_step_s - 1e-12)))
            h = interval / n_sub
            y = states[index - 1].copy()
            for substep in range(n_sub):
                step_start = start + substep * h
                k1 = rhs(step_start, y)
                k2 = rhs(step_start + 0.5 * h, y + 0.5 * h * k1)
                k3 = rhs(step_start + 0.5 * h, y + 0.5 * h * k2)
                k4 = rhs(step_start + h, y + h * k3)
                y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                if project:
                    y = model.project_state(y)
                nfev += 4
                nsteps += 1
            states[index] = y

    return SolverResult(
        t=t.copy(), y=states, nfev=nfev, nsteps=nsteps, wall_time_s=timer.elapsed_s
    )


def adaptive_solve(
    model: PendulumModel,
    y0: np.ndarray,
    t_eval: np.ndarray,
    *,
    method: str = "dop853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_step_s: float | None = None,
    project: bool = False,
) -> SolverResult:
    """Integrate an ODE with an adaptive explicit Runge-Kutta method.

    Uses :func:`scipy.integrate.solve_ivp` with ``"DOP853"`` (eighth order)
    or ``"RK45"`` (fifth order).  Dense output evaluates the solution at the
    requested times without forcing the steps to land on them.  If
    ``project`` is true, saved samples are projected onto the model
    constraints after integration.
    """
    key = method.strip().lower()
    if key == "dop853":
        scipy_method = "DOP853"
    elif key == "rk45":
        scipy_method = "RK45"
    else:
        raise SolverError(f"Unsupported adaptive method {method!r}.")

    t = _validate_time_grid(t_eval)
    y = np.asarray(y0, dtype=float).copy()
    if y.ndim != 1 or y.size != model.state_dim:
        raise SolverError(
            f"Initial state has shape {y.shape}; expected ({model.state_dim},)."
        )
    if not np.all(np.isfinite(y)):
        raise SolverError("Initial state contains non-finite values.")
    if t.size == 1:
        return SolverResult(
            t=t.copy(),
            y=y.reshape(1, -1).copy(),
            nfev=0,
            nsteps=0,
            wall_time_s=0.0,
        )

    step_cap = np.inf if max_step_s is None else float(max_step_s)
    if not step_cap > 0.0:
        raise SolverError("max_step_s must be positive when given.")

    with Timer() as timer:
        solution = solve_ivp(
            model.rhs,
            (float(t[0]), float(t[-1])),
            y,
            method=scipy_method,
            dense_output=True,
            rtol=rtol,
            atol=atol,
            max_step=step_cap,
        )
    if not solution.success:
        raise SolverError(
            f"Adaptive solver {scipy_method} failed: {solution.message}"
        )
    states = np.asarray(solution.sol(t), dtype=float).T
    if states.shape[0] != t.size:
        raise SolverError(
            "Adaptive solver returned an unexpected number of samples: "
            f"{states.shape[0]} instead of {t.size}."
        )
    if project:
        for index in range(states.shape[0]):
            states[index] = model.project_state(states[index])
    nsteps = max(0, int(solution.t.size) - 1)
    return SolverResult(
        t=t.copy(),
        y=states,
        nfev=int(solution.nfev),
        nsteps=nsteps,
        wall_time_s=timer.elapsed_s,
    )


def analytic_solve(model: PendulumModel, t_eval: np.ndarray) -> SolverResult:
    """Evaluate the closed-form linear solution at ``t_eval``."""
    if not isinstance(model, LinearFoucaultModel):
        raise SolverError("The analytic solver is available for the linear model only.")
    t = _validate_time_grid(t_eval)
    with Timer() as timer:
        states = model.analytic_state(t)
    return SolverResult(
        t=t.copy(),
        y=np.asarray(states, dtype=float),
        nfev=0,
        nsteps=0,
        wall_time_s=timer.elapsed_s,
    )


def solve_model(
    model: PendulumModel,
    y0: np.ndarray,
    t_eval: np.ndarray,
    config: SimulationConfig,
) -> SolverResult:
    """Dispatch to the solver selected by ``config.method``."""
    method = config.method
    if method == "analytic":
        return analytic_solve(model, t_eval)
    if method == "rk4":
        return rk4_solve(
            model,
            y0,
            t_eval,
            max_step_s=config.fixed_step_s,
            project=config.project_constraints,
        )
    if method in ("dop853", "rk45"):
        return adaptive_solve(
            model,
            y0,
            t_eval,
            method=method,
            rtol=config.rtol,
            atol=config.atol,
            max_step_s=config.max_step_s,
            project=config.project_constraints,
        )
    raise SolverError(f"Unknown solver method {method!r}.")
