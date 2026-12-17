"""Analysis tools for Foucault pendulum trajectories.

The central quantity is the orientation of the swing plane.  For a linear
oscillation along a line at angle :math:`\\alpha`, the Stokes parameters of
the horizontal motion are

.. math::

    Q = \\langle x^2 - y^2 \\rangle, \\qquad
    U = 2\\langle x y \\rangle, \\qquad
    \\alpha = \\frac{1}{2}\\operatorname{atan2}(U, Q).

A moving average over several pendulum periods removes the fast oscillation
and leaves the slowly rotating major axis.  The slope of the unwrapped
orientation is the precession rate.  This estimator also works for elliptical
orbits, as long as the ellipse is not close to circular.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.fft import next_fast_len, rfft, rfftfreq
from scipy.ndimage import uniform_filter1d
from scipy.optimize import brentq

from .parameters import PendulumParameters, SimulationConfig
from .physics import infer_latitude_from_precession
from .simulation import SimulationResult, run_simulation
from .utils import (
    EARTH_ROTATION_RATE_RAD_S,
    AnalysisError,
    ParameterValidationError,
    uniform_grid,
)

TWO_PI = 2.0 * math.pi

#: Rates with magnitude below this value (rad s^-1) are reported as stationary.
STATIONARY_RATE_TOLERANCE_RAD_S: float = 1e-14


@dataclass
class PrecessionEstimate:
    """Result of a precession-rate fit to a horizontal trajectory.

    Attributes
    ----------
    rate_rad_s:
        Fitted angular rate of the major axis (rad s^-1).
    rate_deg_per_hour:
        The same rate in degrees per hour.
    period_s, period_hours:
        Precession period ``2*pi / |rate|`` (``inf`` for a stationary plane).
    direction:
        ``"clockwise"`` for negative rates, ``"counterclockwise"`` for
        positive rates, or ``"stationary"``.
    r_squared:
        Coefficient of determination of the linear orientation fit.
    window_periods:
        Moving-average width in pendulum periods.
    window_s:
        Moving-average width in seconds.
    discard_fraction:
        Fraction of the record discarded at the start of the fit.
    quality:
        Median Stokes quality ``sqrt(Q^2+U^2)/I`` over the fit region.
        Values near 1 indicate a well-defined line; near 0 means nearly
        circular motion with an ill-defined major axis.
    angle_deg:
        Unwrapped plane orientation at every sample (degrees).
    fit_time_s, fit_angle_deg:
        Samples and fitted line used in the regression.
    """

    rate_rad_s: float
    rate_deg_per_hour: float
    period_s: float
    period_hours: float
    direction: str
    r_squared: float
    window_periods: float
    window_s: float
    discard_fraction: float
    quality: float
    angle_deg: np.ndarray
    fit_time_s: np.ndarray
    fit_angle_deg: np.ndarray

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary without the full arrays."""
        data = asdict(self)
        for key in ("angle_deg", "fit_time_s", "fit_angle_deg"):
            data.pop(key)
        data["period_s"] = None if math.isinf(self.period_s) else self.period_s
        data["period_hours"] = None if math.isinf(self.period_hours) else self.period_hours
        return data


@dataclass
class TrajectoryAnalysis:
    """Combined physical analysis of a :class:`SimulationResult`."""

    precession: PrecessionEstimate
    oscillation_frequency_rad_s: float
    oscillation_period_s: float
    energy_drift_absolute_J: float
    energy_drift_relative: float
    constraint_error_max_m: float | None
    tension_min_N: float | None
    tension_max_N: float | None
    tension_mean_N: float | None

    def summary(self) -> dict[str, Any]:
        """Return a nested, JSON-serialisable summary."""
        return {
            "precession": self.precession.summary(),
            "oscillation_frequency_rad_s": self.oscillation_frequency_rad_s,
            "oscillation_period_s": self.oscillation_period_s,
            "energy_drift_absolute_J": self.energy_drift_absolute_J,
            "energy_drift_relative": self.energy_drift_relative,
            "constraint_error_max_m": self.constraint_error_max_m,
            "tension_min_N": self.tension_min_N,
            "tension_max_N": self.tension_max_N,
            "tension_mean_N": self.tension_mean_N,
        }


def plane_orientation(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    window_s: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the slowly varying orientation of the swing ellipse.

    Parameters
    ----------
    t, x, y:
        Uniformly sampled time (s) and horizontal coordinates (m).
    window_s:
        Moving-average width in seconds.  Two pendulum periods are a good
        choice: they average the fast ``2*omega`` Stokes terms to zero and
        still follow slow precession.

    Returns
    -------
    angle_rad:
        Plane orientation in radians, wrapped to ``(-pi/2, pi/2]``.
    quality:
        Stokes quality ``sqrt(Q^2+U^2) / I`` at each sample.
    used_window_s:
        Actual moving-average width after snapping to a whole number of samples.
    """
    time, dt = uniform_grid(t)
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != time.shape or y_arr.shape != time.shape:
        raise AnalysisError("t, x and y must have the same shape.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise AnalysisError("x and y contain non-finite values.")
    if not (math.isfinite(window_s) and window_s > 0.0):
        raise AnalysisError("window_s must be finite and positive.")

    n = time.size
    n_window = int(round(window_s / dt))
    n_window = max(3, min(n_window, n))
    if n_window % 2 == 0 and n_window < n:
        n_window += 1
    if n_window % 2 == 0:  # n is even and the full record was selected
        n_window -= 1
    n_window = max(3, min(n_window, n if n % 2 == 1 else n - 1))
    used_window_s = n_window * dt

    s1 = x_arr * x_arr - y_arr * y_arr
    s2 = 2.0 * x_arr * y_arr
    intensity = x_arr * x_arr + y_arr * y_arr
    s1_mean = uniform_filter1d(s1, size=n_window, mode="reflect")
    s2_mean = uniform_filter1d(s2, size=n_window, mode="reflect")
    intensity_mean = uniform_filter1d(intensity, size=n_window, mode="reflect")

    angle = 0.5 * np.arctan2(s2_mean, s1_mean)
    peak = np.hypot(s1_mean, s2_mean)
    floor = np.finfo(float).eps * max(float(np.max(intensity_mean)), 1.0)
    quality = peak / np.maximum(intensity_mean, floor)
    return angle, quality, used_window_s


def unwrap_orientation(angle_rad: np.ndarray) -> np.ndarray:
    """Unwrap an orientation that is defined modulo ``pi``."""
    angle = np.asarray(angle_rad, dtype=float)
    if angle.ndim != 1:
        raise AnalysisError("angle_rad must be one-dimensional.")
    return 0.5 * np.unwrap(2.0 * angle)


def estimate_angular_frequency(t: np.ndarray, signal: np.ndarray) -> float:
    """Estimate the dominant angular frequency of a sampled oscillation (rad s^-1).

    A Hann window suppresses leakage.  The FFT is zero-padded, and a
    parabolic fit to the log-magnitude of the peak bins refines the bin
    frequency.  For a clean oscillation this is accurate to roughly
    ``1 / (record duration * SNR)``.
    """
    time, dt = uniform_grid(t)
    values = np.asarray(signal, dtype=float)
    if values.shape != time.shape:
        raise AnalysisError("t and signal must have the same shape.")
    if not np.all(np.isfinite(values)):
        raise AnalysisError("signal contains non-finite values.")
    n = time.size
    if n < 16:
        raise AnalysisError("At least 16 samples are required for frequency estimation.")

    centered = values - np.mean(values)
    time_centered = time - np.mean(time)
    slope = float(np.dot(time_centered, centered) / np.dot(time_centered, time_centered))
    detrended = centered - slope * time_centered
    if float(np.std(detrended)) <= 1e-14 * max(float(np.max(np.abs(values))), 1.0):
        raise AnalysisError("Signal has negligible variance; cannot estimate a frequency.")

    window = np.hanning(n)
    n_fft = next_fast_len(max(8 * n, 1024))
    spectrum = np.abs(rfft(detrended * window, n=n_fft))
    frequencies = 2.0 * np.pi * rfftfreq(n_fft, d=dt)
    spectrum[0] = 0.0
    # Ignore the Nyquist bin when looking for a smooth peak with two neighbours.
    upper = max(2, spectrum.size - 2)
    peak_index = int(np.argmax(spectrum[:upper]))
    if peak_index == 0 or spectrum[peak_index] <= 0.0:
        raise AnalysisError("No oscillatory peak found in the spectrum.")
    left, middle, right = spectrum[peak_index - 1], spectrum[peak_index], spectrum[peak_index + 1]
    if left > 0.0 and middle > 0.0 and right > 0.0:
        log_left, log_mid, log_right = math.log(left), math.log(middle), math.log(right)
        denominator = log_left - 2.0 * log_mid + log_right
        if abs(denominator) > 1e-15:
            delta = 0.5 * (log_left - log_right) / denominator
            delta = float(np.clip(delta, -0.5, 0.5))
        else:
            delta = 0.0
    else:
        delta = 0.0
    return float(frequencies[peak_index] + delta * (frequencies[1] - frequencies[0]))


def period_from_velocity_zero_crossings(
    t: np.ndarray,
    velocity: np.ndarray,
) -> dict[str, Any]:
    """Measure the mean period between positive-to-negative velocity zeros.

    For one coordinate of an oscillating pendulum, a positive-to-negative
    zero of velocity marks a positive maximum of position.  Each crossing is
    located by local cubic interpolation of four velocity samples, so the
    discretisation error is much smaller than the sample spacing.

    Returns
    -------
    dict
        ``period_s`` (mean), ``period_std_s``, ``n_periods``, and
        ``crossing_times_s``.
    """
    time, _ = uniform_grid(t)
    values = np.asarray(velocity, dtype=float)
    if values.shape != time.shape:
        raise AnalysisError("t and velocity must have the same shape.")
    if not np.all(np.isfinite(values)):
        raise AnalysisError("velocity contains non-finite values.")

    crossing_times: list[float] = []
    for index in range(time.size - 1):
        left_value = values[index]
        right_value = values[index + 1]
        if left_value > 0.0 and right_value <= 0.0:
            if index < 1 or index + 2 >= time.size:
                continue
            local_indices = np.arange(index - 1, index + 3)
            local_t = time[local_indices] - time[index]
            local_v = values[local_indices]
            coefficients = np.polyfit(local_t, local_v, 3)
            polynomial = np.poly1d(coefficients)
            bracket_left = 0.0
            bracket_right = float(time[index + 1] - time[index])
            f_left = float(polynomial(bracket_left))
            f_right = float(polynomial(bracket_right))
            if f_left == 0.0:
                root = 0.0
            elif f_left * f_right > 0.0:
                continue
            else:
                root = float(brentq(polynomial, bracket_left, bracket_right, xtol=1e-14))
            crossing_times.append(float(time[index] + root))

    if len(crossing_times) < 2:
        raise AnalysisError(
            "At least two positive-to-negative velocity zero crossings are needed "
            "to measure a period."
        )
    crossings = np.asarray(crossing_times, dtype=float)
    periods = np.diff(crossings)
    return {
        "period_s": float(np.mean(periods)),
        "period_std_s": float(np.std(periods, ddof=1)) if periods.size > 1 else 0.0,
        "n_periods": int(periods.size),
        "crossing_times_s": crossings,
    }


def estimate_precession(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    period_s: float | None = None,
    window_periods: float = 2.0,
    discard_fraction: float = 0.1,
) -> PrecessionEstimate:
    """Estimate the precession rate of the swing plane from ``x(t), y(t)``.

    Parameters
    ----------
    t, x, y:
        Uniformly sampled time (s) and horizontal bob coordinates (m).
    period_s:
        Pendulum period used to set the averaging window.  If omitted, the
        period is estimated from the dominant spectral peak of ``x``.
    window_periods:
        Moving-average width in pendulum periods.  Two is the default and
        averages a full fast-oscillation cycle of the Stokes parameters.
    discard_fraction:
        Fraction of the total duration discarded at the start of the usable
        record.  This suppresses start-up transients in the moving average.

    Notes
    -----
    The orientation is a line direction, defined modulo ``pi``.  It is
    unwrapped before the linear fit.  The returned sign follows the ENU
    convention: a negative rate is clockwise viewed from above.
    """
    time, dt = uniform_grid(t)
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != time.shape or y_arr.shape != time.shape:
        raise AnalysisError("t, x and y must have the same shape.")
    if not (math.isfinite(window_periods) and window_periods > 0.0):
        raise AnalysisError("window_periods must be finite and positive.")
    if not (math.isfinite(discard_fraction) and 0.0 <= discard_fraction < 1.0):
        raise AnalysisError("discard_fraction must lie in [0, 1).")
    duration = float(time[-1] - time[0])

    if period_s is None:
        try:
            omega = estimate_angular_frequency(time, x_arr)
            period_s = TWO_PI / omega
        except AnalysisError:
            omega = estimate_angular_frequency(time, y_arr)
            period_s = TWO_PI / omega
    if not (math.isfinite(period_s) and period_s > 0.0):
        raise AnalysisError("period_s must be finite and positive.")

    desired_window = window_periods * period_s
    window_s = min(desired_window, 0.5 * duration)
    if window_s <= 2.0 * dt:
        raise AnalysisError("Record is too short for the requested averaging window.")

    angle_wrapped, quality, used_window_s = plane_orientation(time, x_arr, y_arr, window_s=window_s)
    angle_unwrapped = unwrap_orientation(angle_wrapped)

    usable_start = float(time[0]) + used_window_s / 2.0 + discard_fraction * duration
    usable_end = float(time[-1]) - used_window_s / 2.0
    mask = (time >= usable_start) & (time <= usable_end)
    if int(np.count_nonzero(mask)) < 20:
        raise AnalysisError(
            "Not enough samples remain for a precession fit after trimming the "
            "moving-average edges. Increase duration or reduce window_periods."
        )

    fit_t = time[mask]
    fit_angle = angle_unwrapped[mask]
    design = np.column_stack((fit_t, np.ones_like(fit_t)))
    (slope, intercept), *_ = np.linalg.lstsq(design, fit_angle, rcond=None)
    fitted = slope * fit_t + intercept
    residual = fit_angle - fitted
    ss_res = float(np.dot(residual, residual))
    ss_tot = float(np.dot(fit_angle - np.mean(fit_angle), fit_angle - np.mean(fit_angle)))
    if ss_tot > 0.0:
        r_squared = 1.0 - ss_res / ss_tot
    else:
        r_squared = 1.0 if ss_res <= 1e-24 else 0.0

    rate = float(slope)
    if abs(rate) <= STATIONARY_RATE_TOLERANCE_RAD_S:
        direction = "stationary"
        period_out = math.inf
    else:
        direction = "clockwise" if rate < 0.0 else "counterclockwise"
        period_out = TWO_PI / abs(rate)

    return PrecessionEstimate(
        rate_rad_s=rate,
        rate_deg_per_hour=math.degrees(rate) * 3600.0,
        period_s=period_out,
        period_hours=period_out / 3600.0,
        direction=direction,
        r_squared=float(r_squared),
        window_periods=float(window_periods),
        window_s=float(used_window_s),
        discard_fraction=float(discard_fraction),
        quality=float(np.median(quality[mask])),
        angle_deg=np.degrees(angle_unwrapped),
        fit_time_s=fit_t.copy(),
        fit_angle_deg=np.degrees(fitted),
    )


def analyze_simulation(
    result: SimulationResult,
    *,
    window_periods: float = 2.0,
    discard_fraction: float = 0.1,
) -> TrajectoryAnalysis:
    """Compute precession, oscillation frequency, and conservation diagnostics."""
    if not isinstance(result, SimulationResult):
        raise TypeError("result must be a SimulationResult.")
    time = result.t
    x = result.x
    y = result.y

    if float(np.var(x)) >= float(np.var(y)):
        major_signal = x
    else:
        major_signal = y
    try:
        frequency = estimate_angular_frequency(time, major_signal)
        oscillation_period = TWO_PI / frequency
    except AnalysisError:
        frequency = float("nan")
        oscillation_period = float("nan")

    try:
        precession = estimate_precession(
            time,
            x,
            y,
            period_s=result.parameters.natural_period_s,
            window_periods=window_periods,
            discard_fraction=discard_fraction,
        )
    except AnalysisError:
        # Records shorter than a couple of periods can still have a frequency.
        raise

    initial_energy = float(result.oscillation_energy_J[0])
    energy_abs = result.max_energy_drift_J
    relative = result.relative_energy_drift
    constraint = result.max_constraint_error_m
    tension = result.tension_N
    return TrajectoryAnalysis(
        precession=precession,
        oscillation_frequency_rad_s=float(frequency),
        oscillation_period_s=float(oscillation_period),
        energy_drift_absolute_J=float(energy_abs),
        energy_drift_relative=float(relative),
        constraint_error_max_m=None if constraint is None else float(constraint),
        tension_min_N=None if tension is None else float(np.min(tension)),
        tension_max_N=None if tension is None else float(np.max(tension)),
        tension_mean_N=None if tension is None else float(np.mean(tension)),
    )


def infer_latitude_from_series(
    result: SimulationResult,
    *,
    window_periods: float = 2.0,
    discard_fraction: float = 0.1,
) -> dict[str, float]:
    """Estimate latitude from a simulated trajectory's precession rate."""
    analysis = analyze_simulation(
        result, window_periods=window_periods, discard_fraction=discard_fraction
    )
    rate = analysis.precession.rate_rad_s
    latitude = infer_latitude_from_precession(
        rate, result.parameters.earth_rotation_rate_rad_s
    )
    return {
        "precession_rate_rad_s": rate,
        "inferred_latitude_deg": latitude,
        "true_latitude_deg": result.parameters.latitude_deg,
    }


def sweep_parameters(
    parameter_name: str,
    values: list[float] | np.ndarray,
    *,
    base_parameters: PendulumParameters | None = None,
    config: SimulationConfig | None = None,
    model: str = "linear",
    window_periods: float = 2.0,
    discard_fraction: float = 0.1,
) -> pd.DataFrame:
    """Run a one-dimensional parameter sweep and analyse every trajectory.

    Parameters
    ----------
    parameter_name:
        One of ``latitude_deg``, ``length_m``, ``amplitude_deg``,
        ``azimuth_deg``, ``mass_kg``.
    values:
        Parameter values to simulate.
    base_parameters, config, model:
        Passed to :func:`run_simulation` after replacing the swept field.
    window_periods, discard_fraction:
        Passed to :func:`analyze_simulation`.

    Returns
    -------
    pandas.DataFrame
        One row per parameter value with the parameter value, analytic and
        measured precession rates, periods, oscillation frequency, energy
        drift, solver statistics, and wall time.
    """
    allowed = {"latitude_deg", "length_m", "amplitude_deg", "azimuth_deg", "mass_kg"}
    if parameter_name not in allowed:
        raise ParameterValidationError(
            f"parameter_name must be one of {sorted(allowed)}; got {parameter_name!r}."
        )
    base = base_parameters if base_parameters is not None else PendulumParameters()
    cfg = config if config is not None else SimulationConfig()
    value_array = np.asarray(values, dtype=float)
    if value_array.ndim != 1 or value_array.size == 0:
        raise ParameterValidationError("values must be a non-empty one-dimensional sequence.")
    if not np.all(np.isfinite(value_array)):
        raise ParameterValidationError("values must all be finite.")

    rows: list[dict[str, Any]] = []
    for value in value_array:
        parameters = replace(base, **{parameter_name: float(value)})
        result = run_simulation(parameters=parameters, config=cfg, model=model)
        analysis = analyze_simulation(
            result, window_periods=window_periods, discard_fraction=discard_fraction
        )
        precession = analysis.precession
        rows.append(
            {
                parameter_name: float(value),
                "model": result.model_name,
                "method": result.method,
                "analytic_precession_rate_rad_s": parameters.precession_rate_rad_s,
                "measured_precession_rate_rad_s": precession.rate_rad_s,
                "precession_rate_deg_per_hour": precession.rate_deg_per_hour,
                "precession_period_hours": (
                    None if math.isinf(precession.period_hours) else precession.period_hours
                ),
                "precession_r_squared": precession.r_squared,
                "precession_quality": precession.quality,
                "oscillation_frequency_rad_s": analysis.oscillation_frequency_rad_s,
                "analytic_linear_mode_frequency_rad_s": parameters.linear_mode_frequency_rad_s,
                "relative_energy_drift": analysis.energy_drift_relative,
                "max_constraint_error_m": analysis.constraint_error_max_m,
                "min_tension_N": analysis.tension_min_N,
                "wall_time_s": result.wall_time_s,
                "solver_nfev": result.solver_nfev,
                "solver_nsteps": result.solver_nsteps,
            }
        )
    return pd.DataFrame(rows)


def parameter_sweep(
    parameter_name: str,
    values: list[float] | np.ndarray,
    **kwargs: Any,
) -> pd.DataFrame:
    """Alias of :func:`sweep_parameters`."""
    return sweep_parameters(parameter_name, values, **kwargs)


def default_latitude_sweep(
    latitudes_deg: list[float] | np.ndarray | None = None,
    *,
    base_parameters: PendulumParameters | None = None,
) -> pd.DataFrame:
    """Sweep latitude with a one-hour, 0.2 s sampled linear simulation."""
    if latitudes_deg is None:
        latitudes_deg = np.linspace(-90.0, 90.0, 19)
    config = SimulationConfig(
        duration_s=3600.0,
        sample_dt_s=0.2,
        method="dop853",
        rtol=1e-10,
        atol=1e-12,
    )
    return sweep_parameters(
        "latitude_deg",
        latitudes_deg,
        base_parameters=base_parameters,
        config=config,
        model="linear",
    )


def format_precession_seconds(period_s: float) -> str:
    """Format a precession period for display; ``inf`` becomes ``'never'``."""
    if not math.isfinite(period_s):
        return "never"
    return f"{period_s:,.1f} s"
