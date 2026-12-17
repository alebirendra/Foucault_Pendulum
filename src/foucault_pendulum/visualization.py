"""Scientific visualisation for Foucault pendulum simulations.

Every plotting function takes computed :class:`SimulationResult` objects (or
arrays derived from them) and returns a Matplotlib figure or Plotly figure.
No function invents data.  Figures use SI units on all axes and state the
ENU sign convention where an angle is shown.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from .analysis import PrecessionEstimate, estimate_precession
from .simulation import SimulationResult
from .utils import AnalysisError, ensure_directory

# Colour-blind-friendly palette
COLOURS = {
    "x": "#0072B2",
    "y": "#D55E00",
    "z": "#009E73",
    "fit": "#CC79A7",
    "initial": "#4D4D4D",
    "final": "#D55E00",
    "start": "#009E73",
    "end": "#CC79A7",
}


def _decimate_indices(n: int, max_points: int) -> np.ndarray:
    """Return increasing indices covering ``[0, n-1]`` with at most ``max_points``."""
    if n <= 0:
        return np.array([], dtype=int)
    if max_points < 2:
        raise ValueError("max_points must be at least 2.")
    if n <= max_points:
        return np.arange(n, dtype=int)
    indices = np.unique(np.linspace(0, n - 1, max_points).round().astype(int))
    return indices


def _time_axis(t: np.ndarray) -> tuple[np.ndarray, str]:
    """Choose a readable time unit for plotting and return scaled values + label."""
    span = float(t[-1] - t[0]) if t.size else 0.0
    if span <= 1800.0:
        return t, "Time (s)"
    if span <= 10_800.0:
        return t / 60.0, "Time (min)"
    return t / 3600.0, "Time (h)"


def _final_fitted_orientation(
    result: SimulationResult, precession: PrecessionEstimate | None = None
) -> tuple[float, PrecessionEstimate]:
    """Return the fitted major-axis orientation extrapolated to the final sample."""
    estimate = precession
    if estimate is None:
        estimate = estimate_precession(
            result.t,
            result.x,
            result.y,
            period_s=result.parameters.natural_period_s,
        )
    alpha_end = math.radians(float(estimate.fit_angle_deg[-1])) + estimate.rate_rad_s * (
        float(result.t[-1]) - float(estimate.fit_time_s[-1])
    )
    return alpha_end, estimate


def _plot_orientation_lines(
    ax: plt.Axes,
    result: SimulationResult,
    *,
    extent: float,
    precession: PrecessionEstimate | None = None,
) -> None:
    """Draw initial and fitted-final swing-plane lines through the pivot."""
    alpha_initial = result.parameters.azimuth_rad
    initial = np.array([math.cos(alpha_initial), math.sin(alpha_initial)]) * extent
    ax.plot(
        [-initial[0], initial[0]],
        [-initial[1], initial[1]],
        linestyle="--",
        color=COLOURS["initial"],
        linewidth=1.4,
        label=r"Initial plane ($\alpha_0$)",
        zorder=5,
    )
    try:
        alpha_final, _ = _final_fitted_orientation(result, precession)
    except AnalysisError:
        return
    final = np.array([math.cos(alpha_final), math.sin(alpha_final)]) * extent
    ax.plot(
        [-final[0], final[0]],
        [-final[1], final[1]],
        linestyle="-",
        color=COLOURS["final"],
        linewidth=2.0,
        label="Final plane (fitted)",
        zorder=6,
    )


def plot_trajectory(
    result: SimulationResult,
    *,
    ax: plt.Axes | None = None,
    max_points: int = 12000,
    show_precession: bool = True,
    cmap: str = "viridis",
    title: str | None = None,
    figsize: tuple[float, float] = (7.2, 6.2),
) -> plt.Figure:
    """Plot the horizontal trajectory, coloured by bob speed.

    The initial swing plane and the fitted final swing plane are drawn as
    diameter lines through the pivot.  Coordinates are east and north in
    metres with equal axis scaling, so angles and shapes are not distorted.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure

    indices = _decimate_indices(result.t.size, max_points)
    x = result.x[indices]
    y = result.y[indices]
    speed = result.speed[indices]
    points = np.column_stack((x, y)).reshape(-1, 1, 2)
    if points.shape[0] >= 2:
        segments = np.concatenate((points[:-1], points[1:]), axis=1)
        vmin = float(np.min(speed)) if speed.size else 0.0
        vmax = float(np.max(speed)) if speed.size else 1.0
        if vmax <= vmin:
            vmax = vmin + 1e-12
        collection = LineCollection(
            segments,
            cmap=cmap,
            norm=Normalize(vmin=vmin, vmax=vmax),
            linewidth=0.9,
            alpha=0.85,
            zorder=2,
        )
        collection.set_array(speed[:-1])
        ax.add_collection(collection)
        fig.colorbar(collection, ax=ax, label=r"Bob speed (m s$^{-1}$)", pad=0.02)
    ax.scatter(
        [x[0]], [y[0]], s=48, marker="o", color=COLOURS["start"], edgecolor="white",
        linewidth=0.8, label="Release point", zorder=7,
    )
    ax.scatter(
        [x[-1]], [y[-1]], s=48, marker="s", color=COLOURS["end"], edgecolor="white",
        linewidth=0.8, label="Final point", zorder=7,
    )
    radius = float(np.max(np.hypot(x, y))) if x.size else 1.0
    radius = max(radius, 1e-9)
    extent = 1.08 * radius
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0.0, color="0.85", linewidth=0.6, zorder=0)
    ax.axvline(0.0, color="0.85", linewidth=0.6, zorder=0)
    if show_precession:
        _plot_orientation_lines(ax, result, extent=extent)
    ax.set_xlabel("East displacement $x$ (m)")
    ax.set_ylabel("North displacement $y$ (m)")
    ax.grid(True, alpha=0.25)
    if title is None:
        title = (
            f"Foucault pendulum trajectory: {result.parameters.latitude_deg:.2f}° latitude, "
            f"{result.parameters.amplitude_deg:.2g}° amplitude"
        )
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    return fig


def plot_3d_trajectory(
    result: SimulationResult,
    *,
    max_points: int = 12000,
    title: str | None = None,
    figsize: tuple[float, float] = (7.5, 6.4),
) -> plt.Figure:
    """Plot the three-dimensional bob trajectory for the nonlinear model."""
    if result.z is None:
        raise ValueError("A three-dimensional trajectory requires the nonlinear model.")
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    indices = _decimate_indices(result.t.size, max_points)
    x = result.x[indices]
    y = result.y[indices]
    z = result.z[indices]
    time_values, _ = _time_axis(result.t[indices])
    scatter = ax.scatter(
        x, y, z, c=time_values, cmap="plasma", s=3, alpha=0.7,
        label="Bob trajectory",
    )
    ax.scatter([x[0]], [y[0]], [z[0]], color=COLOURS["start"], s=55, marker="o", label="Release point")
    ax.scatter([x[-1]], [y[-1]], [z[-1]], color=COLOURS["end"], s=55, marker="s", label="Final point")
    ax.scatter([0.0], [0.0], [0.0], color="black", s=45, marker="^", label="Suspension point")
    fig.colorbar(scatter, ax=ax, shrink=0.65, pad=0.08, label="Time (s)")
    ranges = np.array(
        [max(np.ptp(x), 1e-12), max(np.ptp(y), 1e-12), max(np.ptp(z), 1e-12)], dtype=float
    )
    # Proportional box aspect prevents visual exaggeration of tiny vertical motion.
    ax.set_box_aspect(tuple(ranges / np.max(ranges)))
    ax.set_xlabel("East $x$ (m)")
    ax.set_ylabel("North $y$ (m)")
    ax.set_zlabel("Up $z$ (m)")
    if title is None:
        title = (
            "Nonlinear 3-D trajectory "
            f"(latitude {result.parameters.latitude_deg:.2f}°, "
            f"amplitude {result.parameters.amplitude_deg:.2g}°)"
        )
    aspect_note = "box aspect follows physical coordinate ranges"
    if ranges[2] < 0.02 * np.max(ranges):
        aspect_note += "; vertical motion is tiny at this amplitude"
    ax.set_title(title + "\n" + aspect_note)
    ax.legend(loc="upper left", fontsize=8)
    return fig


def plot_time_series(
    result: SimulationResult,
    *,
    components: Sequence[str] = ("x", "y"),
    max_points: int = 12000,
    figsize: tuple[float, float] = (8.5, 4.8),
) -> plt.Figure:
    """Plot horizontal (and optionally vertical) displacement versus time."""
    allowed = {"x", "y", "z"}
    chosen = [component.lower() for component in components]
    for component in chosen:
        if component not in allowed:
            raise ValueError(f"Unknown component {component!r}; choose from {sorted(allowed)}.")
    if "z" in chosen and result.z is None:
        raise ValueError("z(t) is available only for the nonlinear model.")
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    indices = _decimate_indices(result.t.size, max_points)
    time_values, time_label = _time_axis(result.t[indices])
    labels = {
        "x": "East $x$ (m)",
        "y": "North $y$ (m)",
        "z": "Up $z$ (m)",
    }
    for component in dict.fromkeys(chosen):  # preserve order, drop duplicates
        values = getattr(result, component)
        ax.plot(
            time_values,
            values[indices],
            linewidth=1.0,
            color=COLOURS[component],
            label=labels[component],
        )
    ax.set_xlabel(time_label)
    ax.set_ylabel("Displacement (m)")
    ax.set_title(
        f"Bob coordinates, {result.model_name} model "
        f"({result.parameters.amplitude_deg:.2g}° amplitude)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    return fig


def plot_precession(
    result: SimulationResult,
    *,
    max_points: int = 12000,
    figsize: tuple[float, float] = (12.0, 5.2),
) -> plt.Figure:
    """Two-panel figure: trajectory with plane lines, and unwrapped plane angle."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    precession = estimate_precession(
        result.t,
        result.x,
        result.y,
        period_s=result.parameters.natural_period_s,
    )
    plot_trajectory(
        result,
        ax=axes[0],
        max_points=max_points,
        show_precession=True,
        title="Horizontal trajectory",
    )
    time_values, time_label = _time_axis(result.t)
    axes[1].plot(
        time_values,
        precession.angle_deg,
        color="0.65",
        linewidth=0.8,
        label="Unwrapped orientation",
    )
    fit_time_values, _ = _time_axis(precession.fit_time_s)
    axes[1].plot(
        fit_time_values,
        precession.fit_angle_deg,
        color=COLOURS["fit"],
        linewidth=2.4,
        label=(
            f"Linear fit: {precession.rate_deg_per_hour:+.4f}° h$^{{-1}}$\n"
            f"$R^2={precession.r_squared:.6f}$"
        ),
    )
    axes[1].set_xlabel(time_label)
    axes[1].set_ylabel("Swing-plane angle (deg, CCW from east)")
    axes[1].set_title("Precession of the swing plane")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle(
        f"Foucault precession at latitude {result.parameters.latitude_deg:.2f}° "
        f"({result.model_name} model, {result.method} solver)"
    )
    return fig


def plot_diagnostics(
    result: SimulationResult,
    *,
    max_points: int = 12000,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Plot energy drift, string tension, and length-constraint error.

    Energy drift is shown as ``(E(t) - E(0)) / E_excess(0)`` in percent,
    where ``E_excess`` is the energy above the hanging equilibrium.
    """
    n_rows = 3 if result.is_nonlinear else 1
    if figsize is None:
        figsize = (8.5, 8.8) if result.is_nonlinear else (8.5, 3.8)
    fig, axes = plt.subplots(n_rows, 1, figsize=figsize, sharex=True, constrained_layout=True)
    axes_array = np.atleast_1d(axes)
    indices = _decimate_indices(result.t.size, max_points)
    time_values, time_label = _time_axis(result.t[indices])

    initial_excess = float(result.oscillation_energy_J[0])
    drift_percent = (
        100.0 * (result.energy_J[indices] - result.energy_J[0]) / initial_excess
    )
    energy_ax = axes_array[0]
    energy_ax.plot(time_values, drift_percent, color=COLOURS["x"], linewidth=1.2)
    energy_ax.set_ylabel(r"Energy drift $\Delta E / E_{\rm excess}(0)$ (%)")
    energy_ax.set_title("Energy conservation")
    energy_ax.grid(True, alpha=0.3)
    energy_ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    if result.is_nonlinear and result.tension_N is not None and result.constraint_error_m is not None:
        tension_ax = axes_array[1]
        tension_ax.plot(
            time_values, result.tension_N[indices], color=COLOURS["z"], linewidth=1.2
        )
        equilibrium_tension = (
            result.parameters.mass_kg * result.parameters.gravity_m_s2
        )
        tension_ax.axhline(
            equilibrium_tension,
            color="0.45",
            linestyle="--",
            linewidth=1.0,
            label=r"$m g$ at rest",
        )
        tension_ax.set_ylabel("Tension $T$ (N)")
        tension_ax.set_title("String tension")
        tension_ax.grid(True, alpha=0.3)
        tension_ax.legend(loc="best", fontsize=8)

        constraint_ax = axes_array[2]
        constraint_values = result.constraint_error_m[indices]
        constraint_ax.plot(
            time_values,
            constraint_values,
            color=COLOURS["y"],
            linewidth=1.2,
        )
        constraint_ax.set_ylabel(r"$|\;|\mathbf{r}| - L\;|$ (m)")
        constraint_ax.set_xlabel(time_label)
        constraint_ax.set_title(
            "Length-constraint error "
            f"(maximum {float(np.max(result.constraint_error_m)):.3e} m)"
        )
        constraint_ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        constraint_ax.set_ylim(bottom=0.0)
        constraint_ax.grid(True, alpha=0.3)
    else:
        axes_array[0].set_xlabel(time_label)
    return fig


def plot_phase_portrait(
    result: SimulationResult,
    *,
    max_points: int = 12000,
    figsize: tuple[float, float] = (10.0, 4.6),
) -> plt.Figure:
    """Plot phase-space projections ``(x, vx)`` and ``(y, vy)``."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    indices = _decimate_indices(result.t.size, max_points)
    for ax, position, velocity, pos_name, vel_name in (
        (axes[0], result.x, result.vx, "x", "vx"),
        (axes[1], result.y, result.vy, "y", "vy"),
    ):
        points = np.column_stack((position[indices], velocity[indices]))
        # Colour by sample index to show the slow precession of the phase orbit.
        ax.scatter(
            points[:, 0], points[:, 1], c=np.linspace(0.0, 1.0, points.shape[0]),
            cmap="viridis", s=2, alpha=0.6,
        )
        ax.set_xlabel(f"{pos_name} (m)")
        ax.set_ylabel(rf"${vel_name}$ (m s$^{{-1}}$)")
        ax.set_title(f"Phase projection ({pos_name}, {vel_name})")
        ax.grid(True, alpha=0.3)
        ax.axhline(0.0, color="0.8", linewidth=0.6)
        ax.axvline(0.0, color="0.8", linewidth=0.6)
    fig.suptitle("Phase-space projections coloured by time")
    return fig


def plot_latitude_dependence(
    parameters: Any | None = None,
    *,
    measured: Any | None = None,
    n_points: int = 721,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (8.0, 4.8),
) -> plt.Figure:
    """Plot the linear precession rate versus latitude.

    Parameters
    ----------
    parameters:
        Optional :class:`PendulumParameters` supplying Earth's rotation rate.
        When omitted, the standard sidereal rate is used.
    measured:
        Optional DataFrame with columns ``latitude_deg`` and
        ``measured_precession_rate_rad_s`` (or ``precession_rate_deg_per_hour``).
        These are overlaid as markers.
    """
    from .utils import EARTH_ROTATION_RATE_RAD_S

    omega = (
        parameters.earth_rotation_rate_rad_s
        if parameters is not None
        else EARTH_ROTATION_RATE_RAD_S
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure
    latitudes = np.linspace(-90.0, 90.0, n_points)
    rate_deg_per_hour = -np.degrees(omega * np.sin(np.radians(latitudes))) * 3600.0
    ax.plot(
        latitudes,
        rate_deg_per_hour,
        color=COLOURS["x"],
        linewidth=2.0,
        label=r"Linear theory: $-3600\,\Omega\sin\phi$ in deg h$^{-1}$",
    )
    ax.axhline(0.0, color="0.6", linewidth=0.8)
    ax.axvline(0.0, color="0.6", linewidth=0.8)
    for latitude_marker, label in ((-90, "South pole"), (90, "North pole")):
        marker_rate = -np.degrees(omega * np.sin(np.radians(latitude_marker))) * 3600.0
        ax.scatter([latitude_marker], [marker_rate], color="0.25", s=22, zorder=4)
        offset = -5 if latitude_marker < 0 else 5
        ax.annotate(
            label,
            xy=(latitude_marker, marker_rate),
            xytext=(offset, 0),
            textcoords="offset points",
            fontsize=8,
            ha="left" if latitude_marker > 0 else "right",
            va="center",
        )
    if measured is not None:
        frame = measured
        if "measured_precession_rate_rad_s" in frame:
            measured_rate = np.degrees(frame["measured_precession_rate_rad_s"]) * 3600.0
        elif "precession_rate_deg_per_hour" in frame:
            measured_rate = frame["precession_rate_deg_per_hour"]
        else:
            raise ValueError(
                "measured must contain 'measured_precession_rate_rad_s' or "
                "'precession_rate_deg_per_hour'."
            )
        ax.scatter(
            frame["latitude_deg"], measured_rate, s=38, facecolor="white",
            edgecolor=COLOURS["y"], linewidth=1.6, zorder=5,
            label="Numerical fit (simulation)",
        )
    ax.set_xlabel("Latitude $\\phi$ (deg, north positive)")
    ax.set_ylabel(r"Precession rate $\dot\alpha$ (deg h$^{-1}$)")
    ax.set_title("Foucault precession rate versus latitude")
    ax.set_xlim(-100.0, 100.0)
    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    return fig


def plot_convergence(
    steps: Sequence[float] | np.ndarray,
    errors: Sequence[float] | np.ndarray,
    *,
    label: str = "RK4 global error",
    reference_slope: float = 4.0,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (7.2, 4.8),
    title: str = "Time-step convergence",
    ylabel: str = "Final-state error (m)",
) -> plt.Figure:
    """Log-log convergence plot with a fitted slope and a reference slope."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure
    steps_array = np.asarray(steps, dtype=float)
    errors_array = np.asarray(errors, dtype=float)
    if steps_array.ndim != 1 or errors_array.ndim != 1 or steps_array.size != errors_array.size:
        raise ValueError("steps and errors must be one-dimensional arrays of equal length.")
    if steps_array.size < 2 or np.any(steps_array <= 0.0) or np.any(errors_array <= 0.0):
        raise ValueError("steps and errors must contain at least two positive values.")
    order = np.argsort(steps_array)
    steps_array = steps_array[order]
    errors_array = errors_array[order]
    slope, intercept = np.polyfit(np.log(steps_array), np.log(errors_array), 1)
    ax.loglog(
        steps_array, errors_array, "o-", color=COLOURS["x"], linewidth=1.6,
        markersize=6, label=f"{label} (fitted slope {slope:.3f})",
    )
    reference = math.exp(intercept) * steps_array ** reference_slope
    # Scale the reference line to pass through the geometric mean of the data.
    target = float(np.exp(np.mean(np.log(errors_array))))
    reference_at_mean = float(np.exp(np.mean(np.log(steps_array)))) ** reference_slope
    reference *= target / (math.exp(intercept) * reference_at_mean)
    ax.loglog(
        steps_array, reference, "--", color="0.35", linewidth=1.2,
        label=f"Reference slope {reference_slope:.1f}",
    )
    ax.set_xlabel("Step size $h$ (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    return fig


def plot_method_comparison(
    results: Sequence[SimulationResult],
    labels: Sequence[str] | None = None,
    *,
    component: str = "x",
    max_time_s: float | None = None,
    max_points: int = 12000,
    figsize: tuple[float, float] = (9.5, 5.2),
) -> plt.Figure:
    """Overlay one coordinate from several runs and show differences from the first."""
    if not results:
        raise ValueError("results must contain at least one SimulationResult.")
    if component not in {"x", "y"}:
        raise ValueError("component must be 'x' or 'y'.")
    if labels is None:
        labels = [f"run {index + 1}" for index in range(len(results))]
    if len(labels) != len(results):
        raise ValueError("labels must have the same length as results.")
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, constrained_layout=True)
    reference_result = results[0]
    reference_values = getattr(reference_result, component)
    reference_time = reference_result.t
    for result, label in zip(results, labels):
        values = getattr(result, component)
        indices = _decimate_indices(result.t.size, max_points)
        if max_time_s is not None:
            mask = result.t <= max_time_s
            indices = indices[mask[indices]]
        time_values, time_label = _time_axis(result.t[indices])
        axes[0].plot(time_values, values[indices], linewidth=1.0, label=label)
        if result is reference_result:
            continue
        common_t = np.intersect1d(reference_time, result.t)
        if max_time_s is not None:
            common_t = common_t[common_t <= max_time_s]
        if common_t.size >= 2:
            reference_interp = np.interp(common_t, reference_time, reference_values)
            result_interp = np.interp(common_t, result.t, values)
            scaled_t, _ = _time_axis(common_t)
            difference = np.abs(result_interp - reference_interp)
            difference = np.maximum(difference, np.finfo(float).tiny)
            axes[1].semilogy(scaled_t, difference, linewidth=1.0, label=f"|{label} - {labels[0]}|")
    scaled_full, time_label = _time_axis(reference_time)
    axes[0].set_ylabel(f"{component} (m)")
    axes[0].set_title(f"Coordinate {component}(t) for different solvers or models")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].set_xlabel(time_label)
    axes[1].set_ylabel(f"Absolute difference in {component} (m)")
    axes[1].set_title(f"Difference from {labels[0]}")
    axes[1].grid(True, which="both", alpha=0.3)
    if len(results) > 1:
        axes[1].legend(loc="upper right", fontsize=8)
    return fig


def plot_amplitude_frequency(
    amplitudes_deg: Sequence[float] | np.ndarray,
    measured_frequencies: Sequence[float] | np.ndarray,
    *,
    length_m: float,
    gravity_m_s2: float,
    n_points: int = 200,
    figsize: tuple[float, float] = (7.2, 4.8),
) -> plt.Figure:
    """Compare measured pendulum frequency with the exact elliptic-integral curve."""
    from .physics import planar_pendulum_exact_frequency

    amplitudes = np.asarray(amplitudes_deg, dtype=float)
    frequencies = np.asarray(measured_frequencies, dtype=float)
    if amplitudes.shape != frequencies.shape or amplitudes.ndim != 1:
        raise ValueError("amplitudes_deg and measured_frequencies must be 1-D arrays of equal length.")
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    grid = np.linspace(0.1, float(max(amplitudes)) * 1.05 if amplitudes.size else 30.0, n_points)
    exact = [
        planar_pendulum_exact_frequency(length_m, gravity_m_s2, math.radians(value))
        for value in grid
    ]
    ax.plot(grid, exact, color=COLOURS["x"], linewidth=2.0, label="Exact: elliptic integral $K$")
    ax.scatter(
        amplitudes, frequencies, s=44, facecolor="white", edgecolor=COLOURS["y"],
        linewidth=1.6, zorder=5, label="Numerical crossing / spectral fit",
    )
    omega0 = math.sqrt(gravity_m_s2 / length_m)
    ax.axhline(omega0, color="0.5", linestyle="--", linewidth=1.0, label=r"Small-angle limit $\sqrt{g/L}$")
    ax.set_xlabel("Angular amplitude $\\theta_0$ (deg)")
    ax.set_ylabel(r"Angular frequency $\omega$ (rad s$^{-1}$)")
    ax.set_title("Amplitude dependence of the pendulum frequency")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    return fig


def plotly_trajectory(
    result: SimulationResult,
    *,
    max_points: int = 12000,
    show_precession: bool = True,
) -> go.Figure:
    """Build an interactive Plotly trajectory (2-D, or 3-D for the nonlinear model).

    The line is coloured by bob speed.  Initial and fitted-final swing-plane
    lines are included.  The returned figure can be rotated, zoomed, and
    exported to HTML with :func:`save_plotly_html`.
    """
    indices = _decimate_indices(result.t.size, max_points)
    x = result.x[indices]
    y = result.y[indices]
    speed = result.speed[indices]
    time_values = result.t[indices]
    is_3d = result.z is not None
    fig = go.Figure()

    colorbar = dict(title=dict(text="Speed (m/s)"), thickness=14)
    line_style = dict(
        color=speed,
        colorscale="Viridis",
        width=4 if is_3d else 3,
        colorbar=colorbar,
    )
    if is_3d:
        z = result.z[indices]
        fig.add_trace(
            go.Scatter3d(
                x=x, y=y, z=z, mode="lines", line=line_style, name="Trajectory",
                hovertemplate="x=%{x:.5g} m<br>y=%{y:.5g} m<br>z=%{z:.5g} m<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[x[0]], y=[y[0]], z=[z[0]], mode="markers", name="Release point",
                marker=dict(size=5, color=COLOURS["start"], line=dict(color="white", width=1)),
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[x[-1]], y=[y[-1]], z=[z[-1]], mode="markers", name="Final point",
                marker=dict(size=5, color=COLOURS["end"], symbol="square", line=dict(color="white", width=1)),
            )
        )
    else:
        # Plotly's 2-D Scattergl line accepts one colour only.  A faint guide
        # line plus speed-coloured markers preserves the speed colour scale.
        fig.add_trace(
            go.Scattergl(
                x=x, y=y, mode="lines", name="Trajectory guide",
                line=dict(color="#9ECAE1", width=1.5),
                opacity=0.55, hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scattergl(
                x=x, y=y, mode="markers", name="Trajectory",
                marker=dict(
                    size=3.5, color=speed, colorscale="Viridis",
                    colorbar=colorbar, showscale=True,
                ),
                hovertemplate="x=%{x:.5g} m<br>y=%{y:.5g} m<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scattergl(
                x=[x[0]], y=[y[0]], mode="markers", name="Release point",
                marker=dict(size=10, color=COLOURS["start"], line=dict(color="white", width=1)),
            )
        )
        fig.add_trace(
            go.Scattergl(
                x=[x[-1]], y=[y[-1]], mode="markers", name="Final point",
                marker=dict(size=10, color=COLOURS["end"], symbol="square", line=dict(color="white", width=1)),
            )
        )

    radius = float(np.max(np.hypot(x, y))) if x.size else 1.0
    radius = max(radius, 1e-9)
    extent = 1.08 * radius
    if show_precession:
        alpha_initial = result.parameters.azimuth_rad
        initial = np.array([math.cos(alpha_initial), math.sin(alpha_initial)]) * extent
        fig.add_trace(
            go.Scatter(
                x=[-initial[0], initial[0]], y=[-initial[1], initial[1]],
                mode="lines", name="Initial plane",
                line=dict(color=COLOURS["initial"], width=2, dash="dash"),
                hoverinfo="skip",
            )
        )
        try:
            alpha_final, _ = _final_fitted_orientation(result)
        except AnalysisError:
            alpha_final = None
        if alpha_final is not None:
            final = np.array([math.cos(alpha_final), math.sin(alpha_final)]) * extent
            fig.add_trace(
                go.Scatter(
                    x=[-final[0], final[0]], y=[-final[1], final[1]],
                    mode="lines", name="Final plane (fitted)",
                    line=dict(color=COLOURS["final"], width=3),
                    hoverinfo="skip",
                )
            )

    title = (
        f"Foucault pendulum, {result.parameters.latitude_deg:.2f}° latitude, "
        f"{result.parameters.amplitude_deg:.2g}° amplitude ({result.model_name} model)"
    )
    if is_3d:
        fig.update_layout(
            title=title,
            template="plotly_white",
            scene=dict(
                xaxis_title="East x (m)",
                yaxis_title="North y (m)",
                zaxis_title="Up z (m)",
                aspectmode="data",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
            margin=dict(l=0, r=0, t=70, b=0),
            height=620,
        )
    else:
        fig.update_layout(
            title=title,
            template="plotly_white",
            xaxis_title="East displacement x (m)",
            yaxis_title="North displacement y (m)",
            yaxis=dict(scaleanchor="x", scaleratio=1.0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
            margin=dict(l=60, r=30, t=70, b=55),
            height=620,
        )
    return fig


def plotly_precession_angle(
    result: SimulationResult,
    *,
    max_points: int = 12000,
) -> go.Figure:
    """Interactive plot of the unwrapped swing-plane angle and its linear fit."""
    precession = estimate_precession(
        result.t,
        result.x,
        result.y,
        period_s=result.parameters.natural_period_s,
    )
    indices = _decimate_indices(result.t.size, max_points)
    time_values, time_label = _time_axis(result.t[indices])
    fit_time_values, _ = _time_axis(precession.fit_time_s)
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=time_values, y=precession.angle_deg[indices], mode="lines", name="Unwrapped orientation",
            line=dict(color="#8C8C8C", width=1.2),
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=fit_time_values, y=precession.fit_angle_deg, mode="lines",
            name=f"Linear fit ({precession.rate_deg_per_hour:+.4f} deg/h, R²={precession.r_squared:.6f})",
            line=dict(color=COLOURS["fit"], width=3),
        )
    )
    fig.update_layout(
        title="Swing-plane precession angle (positive = counter-clockwise from east)",
        template="plotly_white",
        xaxis_title=time_label,
        yaxis_title="Swing-plane angle (deg)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=60, r=30, t=80, b=55),
        height=460,
    )
    return fig


def save_figure(fig: plt.Figure, path: str | Path, *, dpi: int = 200) -> Path:
    """Save a Matplotlib figure to ``path`` and close it."""
    destination = Path(path)
    ensure_directory(destination.parent)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return destination


def save_plotly_html(fig: go.Figure, path: str | Path, *, include_plotlyjs: str | bool = True) -> Path:
    """Write a Plotly figure to a self-contained interactive HTML file.

    By default the plotly.js library is embedded so the file opens offline.
    Pass ``include_plotlyjs="cdn"`` to produce a smaller file that loads the
    library from the internet.
    """
    destination = Path(path)
    ensure_directory(destination.parent)
    fig.write_html(str(destination), include_plotlyjs=include_plotlyjs)
    return destination
