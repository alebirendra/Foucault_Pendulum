"""Tests for scientific visualisation functions (headless Matplotlib/Plotly)."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from foucault_pendulum import visualization as vis
from foucault_pendulum.parameters import PendulumParameters, SimulationConfig
from foucault_pendulum.simulation import run_simulation


def _assert_saved(fig: plt.Figure, path) -> None:
    vis.save_figure(fig, path, dpi=80)
    assert path.exists()
    assert path.stat().st_size > 10_000


def test_matplotlib_figures_for_nonlinear_result(tmp_path, nonlinear_600s) -> None:
    result = nonlinear_600s
    figure = vis.plot_trajectory(result)
    assert figure.axes[0].get_xlabel().endswith("(m)")
    assert figure.axes[0].get_ylabel().endswith("(m)")
    assert len(figure.axes[0].collections) >= 1
    _assert_saved(figure, tmp_path / "trajectory.png")

    _assert_saved(vis.plot_3d_trajectory(result), tmp_path / "trajectory3d.png")
    time_figure = vis.plot_time_series(result, components=("x", "y", "z"))
    assert len(time_figure.axes[0].lines) == 3
    _assert_saved(time_figure, tmp_path / "time_series.png")

    precession_figure = vis.plot_precession(result)
    # Two data axes plus the speed colorbar.
    assert len(precession_figure.axes) == 3
    assert "Horizontal trajectory" == precession_figure.axes[0].get_title()
    assert "Precession" in precession_figure.axes[1].get_title()
    assert "deg" in precession_figure.axes[1].get_ylabel()
    _assert_saved(precession_figure, tmp_path / "precession.png")

    diagnostics_figure = vis.plot_diagnostics(result)
    assert len(diagnostics_figure.axes) == 3
    assert "Energy" in diagnostics_figure.axes[0].get_title()
    assert "tension" in diagnostics_figure.axes[1].get_title().lower()
    assert "Length-constraint" in diagnostics_figure.axes[2].get_title()
    _assert_saved(diagnostics_figure, tmp_path / "diagnostics.png")

    _assert_saved(vis.plot_phase_portrait(result), tmp_path / "phase.png")


def test_matplotlib_figures_for_linear_result(tmp_path, linear_600s) -> None:
    result = linear_600s
    figure = vis.plot_trajectory(result, show_precession=False, max_points=500)
    assert figure.axes[0].get_legend() is not None
    _assert_saved(figure, tmp_path / "linear_trajectory.png")

    time_figure = vis.plot_time_series(result)
    assert len(time_figure.axes[0].lines) == 2
    _assert_saved(time_figure, tmp_path / "linear_time_series.png")

    diagnostics_figure = vis.plot_diagnostics(result)
    assert len(diagnostics_figure.axes) == 1
    assert "Energy" in diagnostics_figure.axes[0].get_title()
    _assert_saved(diagnostics_figure, tmp_path / "linear_diagnostics.png")

    with pytest.raises(ValueError):
        vis.plot_3d_trajectory(result)
    with pytest.raises(ValueError):
        vis.plot_time_series(result, components=("x", "z"))
    with pytest.raises(ValueError):
        vis.plot_time_series(result, components=("q",))


def test_latitude_curve_and_measured_overlay(tmp_path) -> None:
    measured = pd.DataFrame(
        {
            "latitude_deg": [-45.0, 0.0, 45.0],
            "measured_precession_rate_rad_s": [
                PendulumParameters(latitude_deg=-45.0).precession_rate_rad_s,
                0.0,
                PendulumParameters(latitude_deg=45.0).precession_rate_rad_s,
            ],
        }
    )
    figure = vis.plot_latitude_dependence(PendulumParameters(), measured=measured)
    ax = figure.axes[0]
    assert "Latitude" in ax.get_xlabel()
    assert "Precession rate" in ax.get_ylabel()
    assert len(ax.collections) >= 1  # measured scatter
    assert len(ax.lines) >= 2
    _assert_saved(figure, tmp_path / "latitude.png")
    with pytest.raises(ValueError):
        vis.plot_latitude_dependence(measured=pd.DataFrame({"latitude_deg": [0.0], "other": [1.0]}))


def test_convergence_plot_slope_and_validation(tmp_path) -> None:
    steps = np.array([0.2, 0.1, 0.05, 0.025])
    errors = 2.5e-2 * steps**4
    figure = vis.plot_convergence(
        steps, errors, label="RK4", ylabel="Relative state error"
    )
    ax = figure.axes[0]
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"
    legend_text = " ".join(text.get_text() for text in ax.get_legend().get_texts())
    assert "4.000" in legend_text
    _assert_saved(figure, tmp_path / "convergence.png")
    with pytest.raises(ValueError):
        vis.plot_convergence([0.1], [1e-4])
    with pytest.raises(ValueError):
        vis.plot_convergence([0.1, 0.2], [1e-4, -1.0])


def test_method_comparison_plot(tmp_path, nonlinear_600s) -> None:
    parameters = nonlinear_600s.parameters
    rk4_result = run_simulation(
        parameters,
        SimulationConfig(
            duration_s=600.0, sample_dt_s=0.1, method="rk4", fixed_step_s=0.02
        ),
        "nonlinear",
    )
    figure = vis.plot_method_comparison(
        [nonlinear_600s, rk4_result], ["DOP853", "RK4"], max_points=2000
    )
    assert len(figure.axes) == 2
    assert len(figure.axes[0].lines) == 2
    _assert_saved(figure, tmp_path / "comparison.png")
    with pytest.raises(ValueError):
        vis.plot_method_comparison([])
    with pytest.raises(ValueError):
        vis.plot_method_comparison([nonlinear_600s], ["a", "b"])
    with pytest.raises(ValueError):
        vis.plot_method_comparison([nonlinear_600s], component="z")


def test_amplitude_frequency_plot(tmp_path) -> None:
    amplitudes = np.array([2.0, 5.0, 10.0, 20.0, 30.0])
    length = 1.0
    gravity = 9.80665
    from foucault_pendulum.physics import planar_pendulum_exact_frequency

    measured = np.array(
        [planar_pendulum_exact_frequency(length, gravity, math.radians(a)) for a in amplitudes]
    )
    figure = vis.plot_amplitude_frequency(
        amplitudes, measured, length_m=length, gravity_m_s2=gravity
    )
    assert "amplitude" in figure.axes[0].get_xlabel().lower()
    _assert_saved(figure, tmp_path / "amplitude_frequency.png")
    with pytest.raises(ValueError):
        vis.plot_amplitude_frequency([1.0, 2.0], [1.0], length_m=1.0, gravity_m_s2=9.81)


def test_plotly_figures_and_html_export(tmp_path, nonlinear_600s, linear_600s) -> None:
    figure_3d = vis.plotly_trajectory(nonlinear_600s, max_points=1000)
    assert isinstance(figure_3d, go.Figure)
    names = [trace.name for trace in figure_3d.data]
    assert "Trajectory" in names
    assert "Initial plane" in names
    assert "Final plane (fitted)" in names
    assert figure_3d.data[0].type == "scatter3d"
    scene = figure_3d.layout.scene
    assert scene.xaxis.title.text == "East x (m)"
    assert scene.zaxis.title.text == "Up z (m)"
    html_path = vis.save_plotly_html(figure_3d, tmp_path / "trajectory3d.html")
    assert html_path.exists() and html_path.stat().st_size > 100_000
    text = html_path.read_text(encoding="utf-8", errors="ignore")
    assert "plotly" in text.lower()

    figure_2d = vis.plotly_trajectory(linear_600s, max_points=1000)
    names_2d = [trace.name for trace in figure_2d.data]
    assert "Trajectory" in names_2d
    assert "Trajectory guide" in names_2d
    assert figure_2d.data[0].type == "scattergl"
    assert figure_2d.layout.xaxis.title.text == "East displacement x (m)"
    assert figure_2d.layout.yaxis.scaleanchor == "x"
    html_2d = vis.save_plotly_html(figure_2d, tmp_path / "trajectory2d.html")
    assert html_2d.exists() and html_2d.stat().st_size > 100_000

    angle_figure = vis.plotly_precession_angle(nonlinear_600s, max_points=1000)
    assert len(angle_figure.data) == 2
    assert "precession" in angle_figure.layout.title.text.lower()
    assert "deg" in angle_figure.layout.yaxis.title.text
    assert angle_figure.data[1].type == "scattergl"


def test_plotly_helpers_hide_orientation_when_not_requested(linear_600s) -> None:
    figure = vis.plotly_trajectory(linear_600s, show_precession=False, max_points=500)
    names = [trace.name for trace in figure.data]
    assert "Initial plane" not in names
    assert "Final plane (fitted)" not in names


def test_decimation_helper() -> None:
    assert vis._decimate_indices(10, 20).tolist() == list(range(10))
    indices = vis._decimate_indices(1000, 11)
    assert indices[0] == 0 and indices[-1] == 999
    assert len(indices) <= 11
    assert np.all(np.diff(indices) > 0)
    with pytest.raises(ValueError):
        vis._decimate_indices(10, 1)
    # Do not leak figures if an assertion fails.
    plt.close("all")
