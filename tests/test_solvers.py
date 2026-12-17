"""Tests for the numerical integrators."""

from __future__ import annotations

import math

import numpy as np
import pytest

from foucault_pendulum.models import create_model
from foucault_pendulum.parameters import PendulumParameters, SimulationConfig
from foucault_pendulum.solvers import (
    adaptive_solve,
    analytic_solve,
    rk4_solve,
    solve_model,
)
from foucault_pendulum.utils import SolverError


def test_rk4_accuracy_and_fourth_order_convergence() -> None:
    parameters = PendulumParameters(latitude_deg=0.0, length_m=2.0, amplitude_deg=1.0)
    model = create_model("linear", parameters)
    y0 = model.initial_state()
    duration = 20.0
    steps = np.array([0.2, 0.1, 0.05, 0.025])
    errors: list[float] = []
    for step in steps:
        result = rk4_solve(
            model,
            y0,
            np.array([0.0, duration]),
            max_step_s=float(step),
            project=False,
        )
        reference = model.analytic_state(np.array([duration]))[0]
        errors.append(float(np.linalg.norm(result.y[-1] - reference)))
    slope = float(np.polyfit(np.log(steps), np.log(errors), 1)[0])
    assert 3.95 < slope < 4.05
    assert errors[-1] < 1e-6


def test_rk4_hits_requested_times_exactly_and_counts_evaluations() -> None:
    parameters = PendulumParameters(latitude_deg=45.0)
    model = create_model("linear", parameters)
    y0 = model.initial_state()
    t_eval = np.array([0.0, 0.3, 1.0, 1.7])
    result = rk4_solve(model, y0, t_eval, max_step_s=0.1, project=False)
    assert result.t == pytest.approx(t_eval, abs=0.0)
    assert result.y.shape == (4, 4)
    # Intervals 0.3, 0.7, 0.7 need 3, 7, 7 substeps of at most 0.1.
    assert result.nsteps == 17
    assert result.nfev == 4 * 17
    assert result.wall_time_s >= 0.0

    config = SimulationConfig(duration_s=10.0, sample_dt_s=0.5, method="rk4", fixed_step_s=0.01)
    result = solve_model(model, y0, config.time_grid(), config)
    assert result.nsteps == 1000
    assert result.nfev == 4000


def test_rk4_single_sample_and_validation() -> None:
    parameters = PendulumParameters()
    model = create_model("linear", parameters)
    y0 = model.initial_state()
    single = rk4_solve(model, y0, np.array([0.0]), max_step_s=0.1)
    assert single.y.shape == (1, 4)
    assert single.nfev == 0
    with pytest.raises(SolverError):
        rk4_solve(model, y0, np.array([0.0, 1.0]), max_step_s=0.0)
    with pytest.raises(SolverError):
        rk4_solve(model, y0, np.array([0.0, 1.0]), max_step_s=math.nan)
    with pytest.raises(SolverError):
        rk4_solve(model, y0[:2], np.array([0.0, 1.0]), max_step_s=0.1)
    with pytest.raises(SolverError):
        rk4_solve(model, y0, np.array([0.0, 0.0, 1.0]), max_step_s=0.1)
    with pytest.raises(SolverError):
        rk4_solve(model, y0, np.array([0.0, 1.0, 0.5]), max_step_s=0.1)
    with pytest.raises(SolverError):
        rk4_solve(model, y0, np.array([]), max_step_s=0.1)
    nan_initial = y0.copy()
    nan_initial[0] = math.nan
    with pytest.raises(SolverError):
        rk4_solve(model, nan_initial, np.array([0.0, 1.0]), max_step_s=0.1)


def test_adaptive_solver_accuracy_against_closed_form() -> None:
    parameters = PendulumParameters(latitude_deg=48.8566, length_m=10.0, amplitude_deg=1.0)
    model = create_model("linear", parameters)
    y0 = model.initial_state()
    t_eval = np.linspace(0.0, 600.0, 6001)
    result = adaptive_solve(
        model,
        y0,
        t_eval,
        method="dop853",
        rtol=1e-11,
        atol=1e-13,
    )
    reference = model.analytic_state(t_eval)
    amplitude = parameters.initial_horizontal_displacement_m
    position_error = np.max(np.hypot(result.y[:, 0] - reference[:, 0], result.y[:, 1] - reference[:, 1])) / amplitude
    assert position_error < 1e-8
    assert result.y.shape == (6001, 4)
    assert result.nfev > 0
    assert result.nsteps > 0
    assert result.nsteps < 6000  # adaptive steps are not tied to output samples


def test_adaptive_rk45_also_works() -> None:
    parameters = PendulumParameters(latitude_deg=10.0)
    model = create_model("linear", parameters)
    t_eval = np.linspace(0.0, 60.0, 601)
    result = adaptive_solve(model, model.initial_state(), t_eval, method="rk45", rtol=1e-9, atol=1e-11)
    reference = model.analytic_state(t_eval)
    assert np.max(np.abs(result.y[:, :2] - reference[:, :2])) < 1e-6


def test_adaptive_validation_and_unknown_method() -> None:
    parameters = PendulumParameters()
    model = create_model("linear", parameters)
    y0 = model.initial_state()
    t_eval = np.array([0.0, 1.0])
    with pytest.raises(SolverError):
        adaptive_solve(model, y0, t_eval, method="euler")
    with pytest.raises(SolverError):
        adaptive_solve(model, y0, t_eval, method="dop853", max_step_s=-1.0)
    with pytest.raises(SolverError):
        adaptive_solve(model, y0[:2], t_eval, method="dop853")
    single = adaptive_solve(model, y0, np.array([0.0]), method="dop853")
    assert single.y.shape == (1, 4)
    assert single.nfev == 0


def test_analytic_solver_requires_linear_model() -> None:
    parameters = PendulumParameters()
    linear = create_model("linear", parameters)
    nonlinear = create_model("nonlinear", parameters)
    t_eval = np.linspace(0.0, 10.0, 11)
    result = analytic_solve(linear, t_eval)
    assert result.y.shape == (11, 4)
    assert result.nfev == 0
    assert result.nsteps == 0
    with pytest.raises(SolverError):
        analytic_solve(nonlinear, t_eval)
    config = SimulationConfig(duration_s=1.0, sample_dt_s=0.1, method="analytic")
    with pytest.raises(SolverError):
        solve_model(nonlinear, nonlinear.initial_state(), config.time_grid(), config)


def test_rk4_projection_keeps_nonlinear_constraint() -> None:
    parameters = PendulumParameters(latitude_deg=48.0, length_m=2.0, amplitude_deg=5.0)
    model = create_model("nonlinear", parameters)
    y0 = model.initial_state()
    t_eval = np.linspace(0.0, 20.0, 201)
    projected = rk4_solve(model, y0, t_eval, max_step_s=0.02, project=True)
    norms = np.linalg.norm(projected.y[:, :3], axis=1)
    assert np.max(np.abs(norms - parameters.length_m)) < 1e-13
    tangency = np.sum(projected.y[:, :3] * projected.y[:, 3:], axis=1) / parameters.length_m
    assert np.max(np.abs(tangency)) < 1e-13
    # Projection removes the small secular drift of the unprojected step.
    unprojected = rk4_solve(model, y0, t_eval, max_step_s=0.02, project=False)
    unprojected_error = np.max(np.abs(np.linalg.norm(unprojected.y[:, :3], axis=1) - parameters.length_m))
    assert unprojected_error >= 0.0
    assert np.max(np.abs(norms - parameters.length_m)) < unprojected_error + 1e-13


def test_adaptive_projection_flag_keeps_constraint() -> None:
    parameters = PendulumParameters(latitude_deg=30.0, length_m=2.0, amplitude_deg=5.0)
    model = create_model("nonlinear", parameters)
    t_eval = np.linspace(0.0, 10.0, 101)
    result = adaptive_solve(
        model,
        model.initial_state(),
        t_eval,
        method="dop853",
        rtol=1e-10,
        atol=1e-12,
        project=True,
    )
    norms = np.linalg.norm(result.y[:, :3], axis=1)
    assert np.max(np.abs(norms - parameters.length_m)) < 1e-13
    assert np.linalg.norm(result.y[0, :3]) == pytest.approx(parameters.length_m, rel=1e-15)


def test_solver_results_are_reproducible() -> None:
    parameters = PendulumParameters(latitude_deg=48.0, length_m=2.0, amplitude_deg=2.0)
    model = create_model("nonlinear", parameters)
    t_eval = np.linspace(0.0, 5.0, 101)
    first = adaptive_solve(model, model.initial_state(), t_eval, method="dop853", rtol=1e-10, atol=1e-12)
    second = adaptive_solve(model, model.initial_state(), t_eval, method="dop853", rtol=1e-10, atol=1e-12)
    assert np.array_equal(first.y, second.y)
    assert first.nfev == second.nfev
    assert first.nsteps == second.nsteps


def test_solve_model_method_dispatch_matches_direct_solvers() -> None:
    parameters = PendulumParameters(latitude_deg=48.0, length_m=2.0, amplitude_deg=2.0)
    model = create_model("linear", parameters)
    y0 = model.initial_state()
    t_eval = np.linspace(0.0, 20.0, 201)
    rk4_cfg = SimulationConfig(duration_s=20.0, sample_dt_s=0.1, method="rk4", fixed_step_s=0.02)
    adaptive_cfg = SimulationConfig(duration_s=20.0, sample_dt_s=0.1, method="dop853", rtol=1e-10, atol=1e-12)
    direct_rk4 = rk4_solve(model, y0, t_eval, max_step_s=0.02, project=True)
    direct_adaptive = adaptive_solve(model, y0, t_eval, method="dop853", rtol=1e-10, atol=1e-12, project=True)
    assert np.array_equal(solve_model(model, y0, t_eval, rk4_cfg).y, direct_rk4.y)
    assert np.array_equal(solve_model(model, y0, t_eval, adaptive_cfg).y, direct_adaptive.y)
