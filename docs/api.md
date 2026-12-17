# API Reference

This reference covers the public modules, classes, functions, inputs, outputs,
and exceptions. All quantities use SI units unless a name ends in `_deg` or
`_hours`. The source docstrings are the authoritative reference for edge cases.

```python
import foucault_pendulum as fp
```

The top-level package exports the core classes and functions listed below.
Visualisation and validation are imported from their modules:

```python
from foucault_pendulum import visualization as vis
from foucault_pendulum.validation import run_validation_suite
```

---

## 1. `foucault_pendulum.parameters`

### `PendulumParameters`

Frozen dataclass of validated physical parameters.

```python
PendulumParameters(
    latitude_deg=48.8566,
    length_m=10.0,
    gravity_m_s2=9.80665,
    earth_rotation_rate_rad_s=7.2921158579e-5,
    amplitude_deg=1.0,
    azimuth_deg=0.0,
    mass_kg=1.0,
    include_centrifugal=False,
)
```

| Field | Type | Default | Constraint | Meaning |
|---|---|---:|---|---|
| `latitude_deg` | float | 48.8566 | \([-90,90]\) | Geographic latitude, north positive |
| `length_m` | float | 10.0 | \(>0\) | Pendulum length (m) |
| `gravity_m_s2` | float | 9.80665 | \(>0\) | Local effective gravity (m s\(^{-2}\)) |
| `earth_rotation_rate_rad_s` | float | sidereal | \(\ge0\) | Earth rotation rate (rad s\(^{-1}\)) |
| `amplitude_deg` | float | 1.0 | \((0,90]\) | Initial angle from downward vertical |
| `azimuth_deg` | float | 0.0 | finite | Initial horizontal direction, east toward north |
| `mass_kg` | float | 1.0 | \(>0\) | Bob mass (kg) |
| `include_centrifugal` | bool | False | bool | Nonlinear centrifugal tidal term |

Invalid inputs raise `ParameterValidationError` with a message naming the field.

**Properties**

| Property | Unit | Meaning |
|---|---|---|
| `latitude_rad`, `amplitude_rad`, `azimuth_rad` | rad | Angle conversions |
| `omega_vector_enu` | rad s\(^{-1}\) | \(\Omega(0,\cos\phi,\sin\phi)\), shape `(3,)` |
| `omega_vertical_rad_s` | rad s\(^{-1}\) | \(\Omega\sin\phi\) |
| `initial_horizontal_displacement_m` | m | \(L\sin\theta_0\) |
| `natural_frequency_rad_s` | rad s\(^{-1}\) | \(\sqrt{g/L}\) |
| `natural_period_s` | s | \(2\pi\sqrt{L/g}\) |
| `linear_mode_frequency_rad_s` | rad s\(^{-1}\) | \(\sqrt{\omega_0^2+\Omega_z^2}\) |
| `precession_rate_rad_s` | rad s\(^{-1}\) | \(-\Omega\sin\phi\); negative = clockwise |
| `precession_rate_deg_per_hour` | deg h\(^{-1}\) | Same rate in degrees per hour |
| `precession_period_s` | s | \(2\pi/|\Omega\sin\phi|\); `inf` at equator |
| `precession_period_hours` | h | Period in hours; `inf` at equator |

**Methods:** `to_dict() -> dict`, `from_dict(mapping) -> PendulumParameters`
(unknown keys ignored).

### `SimulationConfig`

Frozen dataclass of numerical and sampling settings.

```python
SimulationConfig(
    duration_s=3600.0,
    sample_dt_s=0.1,
    method="dop853",
    fixed_step_s=0.02,
    rtol=1e-10,
    atol=1e-12,
    max_step_s=None,
    project_constraints=True,
)
```

| Field | Type | Default | Meaning |
|---|---|---:|---|
| `duration_s` | float | 3600.0 | Simulated time (s), \(>0\) |
| `sample_dt_s` | float | 0.1 | Desired output spacing (s), \(>0\) |
| `method` | str | `"dop853"` | `"analytic"`, `"rk4"`, `"dop853"`, `"rk45"` |
| `fixed_step_s` | float | 0.02 | Maximum RK4 substep (s) |
| `rtol`, `atol` | float | \(10^{-10}\), \(10^{-12}\) | Adaptive solver tolerances |
| `max_step_s` | float or None | None | Optional adaptive step cap (s) |
| `project_constraints` | bool | True | Project nonlinear states onto the constraint |

**Properties:** `n_intervals`, `n_samples`, `output_dt_s`; **method**
`time_grid() -> np.ndarray` returns the uniform output grid with the last sample
exactly at `duration_s`.

---

## 2. `foucault_pendulum.physics`

Pure analytical functions; no time integration.

| Function | Returns | Notes |
|---|---|---|
| `coriolis_acceleration(velocity, omega_vector)` | array | \(-2\boldsymbol{\Omega}\times\mathbf v\); final axis 3 |
| `centrifugal_acceleration(position, omega_vector)` | array | \(-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)\) |
| `analytical_precession_rate(latitude_deg, earth_rotation_rate_rad_s=...)` | float (rad s\(^{-1}\)) | \(-\Omega\sin\phi\) |
| `analytical_precession_period_s(latitude_deg, earth_rotation_rate_rad_s=...)` | float (s) | `inf` at equator |
| `infer_latitude_from_precession(precession_rate_rad_s, earth_rotation_rate_rad_s=...)` | float (deg) | Inverse of the linear law; raises if impossible |
| `infer_precession_rate_from_latitude(...)` | float | Alias of `analytical_precession_rate` |
| `planar_pendulum_exact_period(length_m, gravity_m_s2, amplitude_rad)` | float (s) | \(4\sqrt{L/g}\,K(\sin^2(\theta_0/2))\) |
| `planar_pendulum_exact_frequency(length_m, gravity_m_s2, amplitude_rad)` | float (rad s\(^{-1}\)) | \(2\pi/T\) |
| `planar_pendulum_amplitude_series(amplitude_rad)` | dict | Coefficients \(1/16\), \(11/3072\) |
| `linear_analytic_solution_from_state(t, z0, v0, omega_0, omega_z)` | array `(N,4)` | Complex closed-form solution |
| `linear_analytic_state(parameters, t)` | array `(N,4)` | Closed form from rest at the release point |
| `precession_rate_sensitivity(parameters)` | dict | Derivatives with respect to latitude and \(\Omega\) |
| `precession_rate_uncertainty(parameters, latitude_sigma_deg=0.0, rotation_rate_relative_sigma=0.0)` | dict | Propagated 1-sigma uncertainty (rad s\(^{-1}\) and deg h\(^{-1}\)) |
| `relative_error_percent(measured, reference)` | float | \(100(\text{measured}-\text{reference})/|\text{reference}|\) |
| `check_finite_signal(values, name="signal")` | array | Validation helper |

---

## 3. `foucault_pendulum.models`

### `PendulumModel`

Abstract base class. Subclasses implement:

- `initial_state() -> np.ndarray`
- `rhs(t, state) -> np.ndarray`
- `energy_from_state(state) -> np.ndarray` (accepts one state or a batch)
- `oscillation_energy_from_state(state) -> np.ndarray`
- `project_state(state) -> np.ndarray` (identity by default)
- `diagnostics_from_state(states) -> dict[str, np.ndarray]`
- `analytic_state(t) -> np.ndarray` (linear model only)

Attributes: `parameters`, `model_name`, `state_dim`, `state_labels`.

### `LinearFoucaultModel`

State `[x, y, vx, vy]`; labels `("x_m", "y_m", "vx_m_s", "vy_m_s")`.
Implements the linear equations, energy, and closed-form state.

### `NonlinearSphericalPendulumModel`

State `[x, y, z, vx, vy, vz]`; labels
`("x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s")`.
Implements the constrained spherical pendulum, Lagrange multiplier, tension,
constraint error, energy, and projection.

`diagnostics_from_state` returns:

- `energy_J`
- `oscillation_energy_J`
- `tension_N`
- `constraint_error_m`

### `create_model(name, parameters)`

Returns a model for `"linear"` or `"nonlinear"` (case-insensitive). Raises
`ParameterValidationError` for unknown names and `TypeError` for invalid
parameters.

### `model_metadata(model)`

Returns `{"model_name", "state_dim", "state_labels"}`.

---

## 4. `foucault_pendulum.solvers`

### `SolverResult`

Dataclass with fields `t`, `y`, `nfev`, `nsteps`, `wall_time_s`.

### Functions

| Function | Description |
|---|---|
| `rk4_solve(model, y0, t_eval, *, max_step_s, project=True)` | Fixed-step RK4; hits every `t_eval` exactly; optional projection after each substep |
| `adaptive_solve(model, y0, t_eval, *, method="dop853", rtol=1e-10, atol=1e-12, max_step_s=None, project=False)` | SciPy DOP853 or RK45 with dense output; optional projection of saved samples |
| `analytic_solve(model, t_eval)` | Closed-form linear solution; raises `SolverError` for nonlinear models |
| `solve_model(model, y0, t_eval, config)` | Dispatch using `config.method` |

All solvers validate the time grid and initial state and raise `SolverError` on
failure.

---

## 5. `foucault_pendulum.simulation`

### `SimulationResult`

Dataclass fields:

| Field | Shape / type | Meaning |
|---|---|---|
| `t` | `(N,)` | Sample times (s) |
| `state` | `(N,4)` or `(N,6)` | State history (m, m s\(^{-1}\)) |
| `parameters`, `config` | dataclasses | Inputs |
| `model_name`, `method` | str | Model and solver names |
| `energy_J` | `(N,)` | Total mechanical energy (J) |
| `oscillation_energy_J` | `(N,)` | Energy above hanging equilibrium (J) |
| `tension_N` | `(N,)` or None | String tension (nonlinear only) |
| `constraint_error_m` | `(N,)` or None | \(\lvert|\mathbf r|-L\rvert\) (nonlinear only) |
| `wall_time_s`, `solver_nfev`, `solver_nsteps` | float/int | Solver statistics |
| `warnings` | tuple[str, ...] | Informative warnings issued during the run |

**Properties:** `x`, `y`, `z` (None for linear), `vx`, `vy`, `vz` (None for
linear), `speed`, `is_nonlinear`, `max_energy_drift_J`,
`relative_energy_drift`, `min_tension_N`, `max_constraint_error_m`.

**Methods:**

- `to_dataframe() -> pandas.DataFrame` with columns `t_s`, `x_m`, `y_m`,
  optional `z_m`, `vx_m_s`, `vy_m_s`, optional `vz_m_s`, `speed_m_s`,
  `energy_J`, `oscillation_energy_J`, optional `tension_N`,
  optional `constraint_error_m`.
- `save_csv(path) -> Path`
- `summary() -> dict` (JSON-serialisable)
- `save_summary_json(path) -> Path`

### `SimulationEngine(parameters=None, config=None, model="nonlinear")`

Validates inputs, creates the model, and exposes `run() -> SimulationResult`.
Raises `ParameterValidationError` for unknown models or analytic + nonlinear.

### `run_simulation(parameters=None, config=None, model="nonlinear")`

Convenience wrapper around `SimulationEngine(...).run()`.

Warnings:

- `LargeAngleWarning` when the linear model is used above \(5^\circ\).
- `SlackStringWarning` when the nonlinear tension becomes non-positive.

---

## 6. `foucault_pendulum.analysis`

### `PrecessionEstimate`

Dataclass fields: `rate_rad_s`, `rate_deg_per_hour`, `period_s`,
`period_hours`, `direction` (`"clockwise"`, `"counterclockwise"`,
`"stationary"`), `r_squared`, `window_periods`, `window_s`,
`discard_fraction`, `quality`, `angle_deg`, `fit_time_s`, `fit_angle_deg`.
`summary()` returns a JSON-serialisable dictionary without the arrays.

### `TrajectoryAnalysis`

Dataclass fields: `precession`, `oscillation_frequency_rad_s`,
`oscillation_period_s`, `energy_drift_absolute_J`, `energy_drift_relative`,
`constraint_error_max_m`, `tension_min_N`, `tension_max_N`, `tension_mean_N`.
`summary()` returns a nested dictionary.

### Functions

| Function | Description |
|---|---|
| `plane_orientation(t, x, y, *, window_s)` | Returns `(angle_rad, quality, used_window_s)` using moving-average Stokes parameters |
| `unwrap_orientation(angle_rad)` | Unwrap an orientation defined modulo \(\pi\) |
| `estimate_angular_frequency(t, signal)` | Hann-windowed, zero-padded FFT peak with parabolic log-magnitude interpolation (rad s\(^{-1}\)) |
| `period_from_velocity_zero_crossings(t, velocity)` | Cubic-interpolated positive-to-negative zero crossings; returns mean period, std, count, times |
| `estimate_precession(t, x, y, *, period_s=None, window_periods=2.0, discard_fraction=0.1)` | Full precession fit; returns `PrecessionEstimate` |
| `analyze_simulation(result, *, window_periods=2.0, discard_fraction=0.1)` | Combined precession, frequency, and conservation analysis |
| `infer_latitude_from_series(result, *, window_periods=2.0, discard_fraction=0.1)` | Estimate latitude from a simulated trajectory |
| `sweep_parameters(parameter_name, values, *, base_parameters=None, config=None, model="linear", window_periods=2.0, discard_fraction=0.1)` | One-dimensional sweep; returns a DataFrame |
| `parameter_sweep(...)` | Alias of `sweep_parameters` |
| `default_latitude_sweep(latitudes_deg=None, *, base_parameters=None)` | 19-latitude, one-hour linear sweep |
| `format_precession_seconds(period_s)` | Display helper; `inf` becomes `"never"` |

Analysis functions raise `AnalysisError` for non-uniform grids, non-finite data,
insufficient samples, or invalid window settings.

---

## 7. `foucault_pendulum.visualization`

Matplotlib functions return `matplotlib.figure.Figure`; Plotly functions return
`plotly.graph_objects.Figure`.

| Function | Returns | Description |
|---|---|---|
| `plot_trajectory(result, *, ax=None, max_points=12000, show_precession=True, cmap="viridis", title=None, figsize=(7.2,6.2))` | Figure | Horizontal trajectory coloured by speed, equal aspect, initial/final plane lines |
| `plot_3d_trajectory(result, *, max_points=12000, title=None, figsize=(7.5,6.4))` | Figure | 3-D nonlinear trajectory; proportional box aspect |
| `plot_time_series(result, *, components=("x","y"), max_points=12000, figsize=(8.5,4.8))` | Figure | Displacement components versus time |
| `plot_precession(result, *, max_points=12000, figsize=(12.0,5.2))` | Figure | Trajectory plus unwrapped orientation and fit |
| `plot_diagnostics(result, *, max_points=12000, figsize=None)` | Figure | Energy drift; tension and constraint error for nonlinear |
| `plot_phase_portrait(result, *, max_points=12000, figsize=(10.0,4.6))` | Figure | \((x,v_x)\) and \((y,v_y)\) projections coloured by time |
| `plot_latitude_dependence(parameters=None, *, measured=None, n_points=721, ax=None, figsize=(8.0,4.8))` | Figure | Linear precession curve with optional measured overlay |
| `plot_convergence(steps, errors, *, label="RK4 global error", reference_slope=4.0, ax=None, figsize=(7.2,4.8), title="Time-step convergence", ylabel="Final-state error (m)")` | Figure | Log-log convergence with fitted and reference slopes |
| `plot_method_comparison(results, labels=None, *, component="x", max_time_s=None, max_points=12000, figsize=(9.5,5.2))` | Figure | Overlay coordinate traces and absolute differences |
| `plot_amplitude_frequency(amplitudes_deg, measured_frequencies, *, length_m, gravity_m_s2, n_points=200, figsize=(7.2,4.8))` | Figure | Measured frequency vs exact elliptic-integral curve |
| `plotly_trajectory(result, *, max_points=12000, show_precession=True)` | Plotly Figure | Interactive 2-D or 3-D trajectory coloured by speed |
| `plotly_precession_angle(result, *, max_points=12000)` | Plotly Figure | Interactive unwrapped orientation and fit |
| `save_figure(fig, path, *, dpi=200)` | Path | Save and close a Matplotlib figure |
| `save_plotly_html(fig, path, *, include_plotlyjs=True)` | Path | Write interactive HTML; embeds plotly.js by default, or pass `"cdn"` |

---

## 8. `foucault_pendulum.validation`

### `BenchmarkResult`

Dataclass fields: `name`, `category`, `passed`, `expected`, `measured`, `error`,
`tolerance`, `notes`, `metrics`. Methods: `to_row()`, `to_dict()`.

### `ValidationReport`

Dataclass fields: `results`, `metadata`. Properties: `passed`, `failed`,
`all_passed`, `pass_rate`. Methods:

- `to_dataframe() -> pandas.DataFrame`
- `to_dict() -> dict`
- `to_json(path=None) -> str`
- `to_markdown(title="Validation report") -> str`

### Functions

- `run_validation_suite() -> ValidationReport` — runs all 13 benchmarks.
- `save_validation_artifacts(report, output_dir) -> dict[str, Path]` — writes
  `validation_results.json`, `validation_report.md`, and
  `validation_results.csv`.

---

## 9. `foucault_pendulum.utils`

Constants:

- `STANDARD_GRAVITY = 9.80665` m s\(^{-2}\)
- `SIDEREAL_DAY_S = 86164.0905` s
- `EARTH_ROTATION_RATE_RAD_S = 2*pi / SIDEREAL_DAY_S`

Exceptions and warnings:

- `FoucaultPendulumError` (base)
- `ParameterValidationError` (also `ValueError`)
- `SolverError` (also `RuntimeError`)
- `AnalysisError` (also `ValueError`)
- `LargeAngleWarning` (`UserWarning`)
- `SlackStringWarning` (`UserWarning`)

Helpers: `finite_float`, `positive_float`, `uniform_grid`, `ensure_directory`,
`Timer`.

---

## 10. Command-line interface

Installed entry point: `foucault-pendulum`.

### `foucault-pendulum run`

Run one simulation and save outputs.

| Option | Default | Meaning |
|---|---|---|
| `--model {linear,nonlinear}` | `nonlinear` | Physical model |
| `--method {analytic,rk4,dop853,rk45}` | `dop853` | Solver |
| `--latitude` | 48.8566 | Latitude (deg) |
| `--length` | 10.0 | Length (m) |
| `--amplitude` | 1.0 | Amplitude (deg) |
| `--azimuth` | 0.0 | Azimuth (deg) |
| `--mass` | 1.0 | Mass (kg) |
| `--gravity` | 9.80665 | Gravity (m s\(^{-2}\)) |
| `--rotation-rate` | sidereal | Rotation rate (rad s\(^{-1}\)) |
| `--duration-hours` | 1.0 | Duration (h) |
| `--sample-dt` | 0.1 | Output interval (s) |
| `--fixed-step` | 0.02 | RK4 substep (s) |
| `--rtol`, `--atol` | \(10^{-10}\), \(10^{-12}\) | Adaptive tolerances |
| `--centrifugal` | off | Include nonlinear centrifugal term |
| `--no-projection` | off | Disable constraint projection |
| `--output-dir` | `results/run` | Output directory |
| `--prefix` | `foucault` | Filename prefix |
| `--no-html` | off | Skip interactive HTML |

Outputs: trajectory CSV, summary JSON, analysis JSON, precession PNG, and
interactive HTML.

### `foucault-pendulum validate [--output-dir results/validation]`

Runs the full validation suite, writes JSON/Markdown/CSV artifacts, prints the
table, and returns exit code 0 only if all benchmarks pass.

### `foucault-pendulum sweep`

| Option | Default | Meaning |
|---|---|---|
| `--model {linear,nonlinear}` | `linear` | Model |
| `--method {analytic,rk4,dop853,rk45}` | `dop853` | Solver |
| `--n-latitudes` | 13 | Evenly spaced latitudes from \(-90^\circ\) to \(90^\circ\) |
| `--duration-hours` | 1.0 | Duration per latitude |
| `--sample-dt` | 0.2 | Output interval |
| `--rtol`, `--atol` | \(10^{-9}\), \(10^{-11}\) | Adaptive tolerances |
| `--output-dir` | `results/sweep` | Output directory |

Outputs: `latitude_sweep.csv` and `latitude_precession.png`.

---

## 11. Minimal examples

### Linear analytic run

```python
from foucault_pendulum import PendulumParameters, SimulationConfig, run_simulation

params = PendulumParameters(latitude_deg=48.8566)
config = SimulationConfig(duration_s=3600.0, sample_dt_s=0.1, method="analytic")
result = run_simulation(params, config, model="linear")
print(result.x[-1], result.y[-1])
```

### Nonlinear run with diagnostics

```python
from foucault_pendulum import analyze_simulation, run_simulation

config = SimulationConfig(duration_s=3600.0, sample_dt_s=0.1, method="dop853")
result = run_simulation(params, config, model="nonlinear")
analysis = analyze_simulation(result)
print(analysis.precession.rate_deg_per_hour)
print(analysis.energy_drift_relative, analysis.constraint_error_max_m)
```

### Parameter sweep

```python
from foucault_pendulum import PendulumParameters, SimulationConfig, sweep_parameters

frame = sweep_parameters(
    "latitude_deg",
    [-60.0, 0.0, 60.0],
    base_parameters=PendulumParameters(),
    config=SimulationConfig(duration_s=1800.0, sample_dt_s=0.1, method="analytic"),
    model="linear",
)
print(frame[["latitude_deg", "precession_rate_deg_per_hour"]])
```

### Validation

```python
from foucault_pendulum.validation import run_validation_suite, save_validation_artifacts

report = run_validation_suite()
print(report.passed, len(report.results), report.all_passed)
save_validation_artifacts(report, "results/validation")
```
