"""Build and optionally execute the five example notebooks.

Usage::

    python scripts/build_notebooks.py            # write notebooks only
    python scripts/build_notebooks.py --execute  # write and execute them

The notebooks are written as real ``.ipynb`` files with code, Markdown
explanations, and stored outputs after execution.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def markdown(text: str) -> nbformat.NotebookNode:
    return new_markdown_cell(text.strip("\n"))


def code(text: str) -> nbformat.NotebookNode:
    return new_code_cell(text.strip("\n"))


SETUP = r"""
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from foucault_pendulum import *
from foucault_pendulum import visualization as vis
from foucault_pendulum.analysis import period_from_velocity_zero_crossings
from foucault_pendulum.models import create_model
from foucault_pendulum.physics import planar_pendulum_exact_frequency

pd.set_option("display.precision", 6)
RESULTS = ROOT / "results" / "notebooks"
RESULTS.mkdir(parents=True, exist_ok=True)
print("Project root:", ROOT)
"""


def notebook_01() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
# 01 — Introduction: Earth's rotation seen in a pendulum

A Foucault pendulum appears to turn its swing plane slowly relative to the ground.
The ground turns with the Earth, so the pendulum's swing plane stays nearly fixed
in inertial space while the Earth rotates underneath it.

This notebook introduces the physical idea, the analytical precession law, and the
coordinate conventions used throughout the package.

**Learning goals**

1. Relate latitude, Earth's sidereal rotation rate, and the precession rate.
2. Derive the characteristic equation of the linear Coriolis model with SymPy.
3. Measure the precession rate from a simulated trajectory and compare it with theory.
"""
        ),
        code(
            r"""
# Make plots appear inline and load the package from the project source tree.
%matplotlib inline
"""
            + "\n"
            + SETUP
        ),
        markdown(
            r"""
## 1. The precession law

In the Earth-fixed local frame, use $x$ east, $y$ north, and $z$ up.
The Earth's angular velocity is

$$\boldsymbol{\Omega}=\Omega(0,\cos\phi,\sin\phi),$$

so the horizontal Coriolis coupling is controlled by $\Omega_z=\Omega\sin\phi$.
For small displacements the swing plane turns at

$$\dot\alpha=-\Omega\sin\phi, \qquad
T_{\mathrm{prec}}=\frac{2\pi}{\Omega|\sin\phi|}.$$

The sign convention is: positive $\alpha$ is counter-clockwise when viewed from above
(east toward north). Thus northern-hemisphere precession is clockwise and negative.
The package uses the **sidereal** rotation rate
$\Omega=2\pi/86164.0905\ \mathrm{s}=7.2921150\times10^{-5}\ \mathrm{rad\,s^{-1}}$,
not the 24-hour solar day.
"""
        ),
        code(
            r"""
latitudes = [-90.0, -60.0, -30.0, 0.0, 30.0, 48.8566, 60.0, 90.0]
rows = []
for latitude in latitudes:
    p = PendulumParameters(latitude_deg=latitude)
    rows.append({
        "latitude_deg": latitude,
        "precession_deg_per_hour": p.precession_rate_deg_per_hour,
        "precession_period_h": p.precession_period_hours if math.isfinite(p.precession_period_hours) else np.inf,
        "omega0_rad_s": p.natural_frequency_rad_s,
        "linear_mode_rad_s": p.linear_mode_frequency_rad_s,
    })
pd.DataFrame(rows)
"""
        ),
        markdown(
            r"""
At the pole the precession period is one sidereal day (about 23.9345 h).
At Paris latitude ($48.8566^\circ$ N) the period is about 31.78 h, and the rate is
about $-11.33^\circ$ per hour. At the equator it is zero. The linear eigenfrequency
$\omega_1=\sqrt{\omega_0^2+\Omega_z^2}$ differs from $\sqrt{g/L}$ by only a tiny
Coriolis correction, but keeping it makes the reference solution exact.
"""
        ),
        markdown(
            r"""
## 2. Characteristic equation with SymPy

Write the complex horizontal coordinate $z=x+iy$. The two linear equations combine to

$$\ddot z + 2i\Omega_z\dot z + \omega_0^2 z=0.$$

Trying $z\propto e^{rt}$ gives a quadratic characteristic equation.
"""
        ),
        code(
            r"""
import sympy as sp
from IPython.display import display

r, omega0, Omega_z = sp.symbols("r omega_0 Omega_z")
characteristic = sp.Eq(r**2 + 2 * sp.I * Omega_z * r + omega0**2, 0)
roots = sp.solve(characteristic, r)
print("Characteristic equation:", characteristic)
print("Roots:")
display(roots)
omega1 = sp.sqrt(omega0**2 + Omega_z**2)
print("The real oscillation frequency is sqrt(omega0^2 + Omega_z^2):")
display(sp.simplify(omega1))
"""
        ),
        markdown(
            r"""
The roots are $r = -i\Omega_z \pm i\omega_1$. The common factor $e^{-i\Omega_z t}$
multiplies both modes and rotates the whole ellipse clockwise at the rate $\Omega_z$.
The second factor oscillates at the shifted eigenfrequency $\omega_1$.
"""
        ),
        markdown(
            r"""
## 3. A one-hour simulation and precession fit

The closed-form linear solution is evaluated for a 10 m pendulum at Paris latitude,
released from rest at $1^\circ$. The Stokes-orientation estimator averages over two
fast pendulum periods and fits the slowly rotating major axis.
"""
        ),
        code(
            r"""
params = PendulumParameters(latitude_deg=48.8566, length_m=10.0, amplitude_deg=1.0)
config = SimulationConfig(duration_s=3600.0, sample_dt_s=0.1, method="analytic")
result = run_simulation(params, config, model="linear")
analysis = analyze_simulation(result)
fit = analysis.precession

print(f"Measured precession rate : {fit.rate_deg_per_hour:+.6f} deg/h ({fit.direction})")
print(f"Linear theory            : {params.precession_rate_deg_per_hour:+.6f} deg/h")
print(f"Relative difference      : {abs(fit.rate_rad_s - params.precession_rate_rad_s) / abs(params.precession_rate_rad_s):.3e}")
print(f"Fit R^2                  : {fit.r_squared:.8f}")
print(f"Oscillation frequency    : {analysis.oscillation_frequency_rad_s:.9f} rad/s")
print(f"Linear eigenfrequency    : {params.linear_mode_frequency_rad_s:.9f} rad/s")
"""
        ),
        code(
            r"""
figure = vis.plot_trajectory(
    result,
    title="One hour of Foucault precession at Paris (linear model)",
)
plt.show()

figure = vis.plot_time_series(result, components=("x", "y"))
plt.show()
"""
        ),
        markdown(
            r"""
The trajectory is a narrow rotating wedge: the bob swings many times while the
swing plane turns about $11.3^\circ$ in one hour. The trajectory plot uses equal axis
scaling so the rotation angle is shown without distortion.

## Takeaways

- Local precession is the projection of Earth's rotation onto the local vertical:
  $\dot\alpha=-\Omega\sin\phi$.
- The effect is largest at the poles and vanishes at the equator.
- The linear model has an exact closed-form solution, which is the reference for the
  numerical solvers used in the next notebooks.
- Quantitative precession measurements need a long time span compared with the
  pendulum period; the next notebooks show how the numerical engine is validated.
"""
        ),
    ]
    return new_notebook(cells=cells, metadata=_metadata("01 — Introduction"))


def notebook_02() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
# 02 — Physics models: linear and nonlinear

The package contains two models:

| Model | State | Geometry | Typical use |
|---|---|---|---|
| Linear Coriolis | $x,y,\dot x,\dot y$ | tangent plane, small angles | theory, quick experiments |
| Nonlinear spherical | $\mathbf r,\dot{\mathbf r}$ | exact length constraint $|\mathbf r|=L$ | finite amplitude, tension, 3-D motion |

Both use the local east-north-up frame and the same physical parameters.
"""
        ),
        code("%matplotlib inline\n" + SETUP),
        markdown(
            r"""
## 1. Equations

**Linear model**

$$\ddot x=-\omega_0^2 x+2\Omega_z\dot y,\qquad
\ddot y=-\omega_0^2 y-2\Omega_z\dot x,\qquad \omega_0^2=\frac{g}{L}.$$

**Nonlinear spherical model**

With $\mathbf r$ measured from the suspension point and $\mathbf g_{\mathrm{eff}}=(0,0,-g)$,

$$\ddot{\mathbf r}=\mathbf g_{\mathrm{eff}}
-2\boldsymbol{\Omega}\times\dot{\mathbf r}
-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)
-\lambda\mathbf r,\qquad |\mathbf r|=L.$$

Differentiating the constraint twice gives

$$\lambda=\frac{|\dot{\mathbf r}|^2+\mathbf r\cdot\mathbf a_0}{L^2},
\qquad
\mathbf a_0=\mathbf g_{\mathrm{eff}}
-2\boldsymbol{\Omega}\times\dot{\mathbf r}
-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r).$$

The string tension is $T=m|\lambda|L$ for $\lambda>0$. The centrifugal term
$-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)$ is a tiny
displacement-dependent tidal correction and is optional.
"""
        ),
        markdown(
            r"""
## 2. Small-angle limit and finite-amplitude effects

At $1^\circ$ the nonlinear trajectory should be close to the linear one. At $15^\circ$
the nonlinear frequency drops by about $\theta_0^2/16\approx 0.43\%$, and the finite
amplitude also changes the precession rate slightly. The next cell measures several
observables for both models.
"""
        ),
        code(
            r"""
rows = []
simulations = {}
for model, amplitude in [("linear", 1.0), ("nonlinear", 1.0), ("nonlinear", 15.0)]:
    params = PendulumParameters(
        latitude_deg=48.8566, length_m=10.0, amplitude_deg=amplitude
    )
    config = SimulationConfig(
        duration_s=600.0, sample_dt_s=0.05, method="dop853",
        rtol=1e-10, atol=1e-12,
    )
    result = run_simulation(params, config, model=model)
    analysis = analyze_simulation(result)
    simulations[(model, amplitude)] = result
    rows.append({
        "model": model,
        "amplitude_deg": amplitude,
        "precession_deg_per_hour": analysis.precession.rate_deg_per_hour,
        "precession_R2": analysis.precession.r_squared,
        "frequency_rad_s": analysis.oscillation_frequency_rad_s,
        "frequency_shift_percent": 100.0 * (analysis.oscillation_frequency_rad_s / params.linear_mode_frequency_rad_s - 1.0),
        "energy_drift_relative": analysis.energy_drift_relative,
        "constraint_error_m": analysis.constraint_error_max_m,
        "min_tension_N": analysis.tension_min_N,
    })
pd.DataFrame(rows)
"""
        ),
        markdown(
            r"""
The nonlinear frequency at $15^\circ$ is lower than the linear eigenfrequency, as
expected for a simple pendulum. The linear model has no tension or constraint error
because it has no geometric constraint. For the nonlinear model the maximum length
error is at machine precision after projection.
"""
        ),
        code(
            r"""
# Compare the first 30 seconds of the 1-degree trajectories.
fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
for (model, amplitude), result in simulations.items():
    if amplitude != 1.0:
        continue
    mask = result.t <= 30.0
    ax.plot(result.t[mask], result.x[mask] * 1000.0, linewidth=1.3, label=f"{model} model, 1 deg")
ax.set_xlabel("Time (s)")
ax.set_ylabel("East displacement x (mm)")
ax.set_title("Linear and nonlinear trajectories at 1 degree")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()
"""
        ),
        code(
            r"""
# Conservation diagnostics for the 15-degree nonlinear pendulum.
figure = vis.plot_diagnostics(simulations[("nonlinear", 15.0)])
plt.show()
"""
        ),
        markdown(
            r"""
## 3. Amplitude dependence of the frequency

With $\Omega=0$ and release from rest in a vertical plane, the nonlinear spherical
model reduces exactly to the planar simple pendulum. Its period is

$$T=4\sqrt{\frac{L}{g}}\,K\!\left(\sin^2\frac{\theta_0}{2}\right),$$

where $K$ is the complete elliptic integral of the first kind. The next cells compare
the simulated period (from interpolated velocity zero crossings) with this exact
reference for several amplitudes.
"""
        ),
        code(
            r"""
length, gravity = 1.0, 9.80665
rows = []
for amplitude_deg in [2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]:
    params = PendulumParameters(
        latitude_deg=0.0, length_m=length, gravity_m_s2=gravity,
        earth_rotation_rate_rad_s=0.0, amplitude_deg=amplitude_deg, azimuth_deg=0.0,
    )
    natural_period = params.natural_period_s
    config = SimulationConfig(
        duration_s=12.0 * natural_period,
        sample_dt_s=natural_period / 200.0,
        method="dop853", rtol=1e-12, atol=1e-14, project_constraints=False,
    )
    result = run_simulation(params, config, model="nonlinear")
    measured_period = period_from_velocity_zero_crossings(result.t, result.vx)["period_s"]
    measured_frequency = 2.0 * math.pi / measured_period
    exact_frequency = planar_pendulum_exact_frequency(length, gravity, math.radians(amplitude_deg))
    rows.append({
        "amplitude_deg": amplitude_deg,
        "measured_frequency_rad_s": measured_frequency,
        "exact_frequency_rad_s": exact_frequency,
        "relative_error": abs(measured_frequency - exact_frequency) / exact_frequency,
    })
frequency_frame = pd.DataFrame(rows)
display(frequency_frame)
print("Maximum relative frequency error:", frequency_frame["relative_error"].max())
"""
        ),
        code(
            r"""
figure = vis.plot_amplitude_frequency(
    frequency_frame["amplitude_deg"].to_numpy(),
    frequency_frame["measured_frequency_rad_s"].to_numpy(),
    length_m=length,
    gravity_m_s2=gravity,
)
plt.show()
"""
        ),
        markdown(
            r"""
The numerical points lie on the exact elliptic-integral curve to about $10^{-11}$
relative frequency error. The small-angle limit $\sqrt{g/L}$ is the dashed horizontal
line; the frequency decreases with amplitude.

## Model selection guide

- Use the **linear model** when $\theta_0\lesssim 5^\circ$ and you want exact closed-form
  checks or rapid parameter sweeps. It is also the model behind the standard precession law.
- Use the **nonlinear model** for larger amplitudes, finite-amplitude frequency shifts,
  string tension, 3-D geometry, and the optional centrifugal tidal term.
- Neither model includes friction, so oscillations persist indefinitely. Real pendulums
  need a small driving mechanism to maintain the amplitude.
"""
        ),
    ]
    return new_notebook(cells=cells, metadata=_metadata("02 — Physics models"))


def notebook_03() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
# 03 — Numerical simulation and solver verification

The computational engine supports three independent routes to a trajectory:

1. **Analytic** — closed-form solution of the linear model (no time stepping).
2. **RK4** — classical fixed-step fourth-order Runge–Kutta.
3. **DOP853 / RK45** — adaptive explicit Runge–Kutta methods from SciPy with dense output.

This notebook compares accuracy, cost, convergence order, and solver agreement for
both linear and nonlinear models.
"""
        ),
        code("%matplotlib inline\n" + SETUP),
        markdown(
            r"""
## 1. Linear model: analytic vs numerical solvers

All runs cover 20 minutes at Paris latitude, 10 m length, $1^\circ$ amplitude, sampled
every 0.1 s. Errors are measured against the closed-form solution at every saved sample.
"""
        ),
        code(
            r"""
params = PendulumParameters(latitude_deg=48.8566, length_m=10.0, amplitude_deg=1.0)
reference_model = create_model("linear", params)
duration = 1200.0

configs = {
    "analytic": SimulationConfig(duration_s=duration, sample_dt_s=0.1, method="analytic"),
    "dop853": SimulationConfig(duration_s=duration, sample_dt_s=0.1, method="dop853", rtol=1e-11, atol=1e-13),
    "rk45": SimulationConfig(duration_s=duration, sample_dt_s=0.1, method="rk45", rtol=1e-9, atol=1e-11),
    "rk4": SimulationConfig(duration_s=duration, sample_dt_s=0.1, method="rk4", fixed_step_s=0.02),
}

results = {}
rows = []
amplitude = params.initial_horizontal_displacement_m
for name, config in configs.items():
    result = run_simulation(params, config, model="linear")
    results[name] = result
    exact = reference_model.analytic_state(result.t)
    position_error = np.max(np.hypot(result.x - exact[:, 0], result.y - exact[:, 1])) / amplitude
    analysis = analyze_simulation(result)
    rows.append({
        "solver": name,
        "max_relative_position_error": position_error,
        "precession_deg_per_hour": analysis.precession.rate_deg_per_hour,
        "precession_R2": analysis.precession.r_squared,
        "energy_drift_relative": result.relative_energy_drift,
        "rhs_evaluations": result.solver_nfev,
        "steps": result.solver_nsteps,
        "wall_time_s": result.wall_time_s,
    })
solver_frame = pd.DataFrame(rows)
display(solver_frame)
"""
        ),
        code(
            r"""
# Trajectory overlay over a short window: 30 s is about five pendulum periods.
fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
mask = results["analytic"].t <= 30.0
for name, result in results.items():
    ax.plot(result.t[mask], result.x[mask] * 1000.0, linewidth=1.1, label=name)
ax.set_xlabel("Time (s)")
ax.set_ylabel("East displacement x (mm)")
ax.set_title("Linear model: four solvers on the same trajectory")
ax.grid(True, alpha=0.3)
ax.legend(ncol=4, fontsize=8)
plt.show()
"""
        ),
        markdown(
            r"""
DOP853 reaches about $10^{-10}$ relative position error with far fewer right-hand-side
evaluations than fixed-step RK4 at $h=0.02$ s. RK4 still gives a useful trajectory,
but its global error is a few times $10^{-7}$ at this step size (see the diagnostics
table and the convergence study below).
"""
        ),
        markdown(
            r"""
## 2. RK4 global convergence order

For a smooth ODE, classical RK4 has global error $O(h^4)$. We measure the normalised
full-state error at $t=400$ s for four step sizes. Using all four state components
avoids accidental cancellation of the phase error in one coordinate.
"""
        ),
        code(
            r"""
velocity_scale = amplitude * params.linear_mode_frequency_rad_s
steps = np.array([0.2, 0.1, 0.05, 0.025])
errors = []
for step in steps:
    config = SimulationConfig(
        duration_s=400.0, sample_dt_s=400.0, method="rk4",
        fixed_step_s=float(step), project_constraints=False,
    )
    result = run_simulation(params, config, model="linear")
    exact = reference_model.analytic_state(result.t[-1:])[0]
    position_error = math.hypot(result.x[-1] - exact[0], result.y[-1] - exact[1]) / amplitude
    velocity_error = math.hypot(result.vx[-1] - exact[2], result.vy[-1] - exact[3]) / velocity_scale
    errors.append(math.hypot(position_error, velocity_error))
errors = np.asarray(errors)
fitted_order = np.polyfit(np.log(steps), np.log(errors), 1)[0]
display(pd.DataFrame({"step_s": steps, "normalised_state_error": errors}))
print(f"Fitted convergence order: {fitted_order:.5f} (theory: 4)")

figure = vis.plot_convergence(
    steps, errors, label="RK4 global error", ylabel="Normalised full-state error"
)
plt.show()
"""
        ),
        markdown(
            r"""
## 3. Nonlinear model: independent solvers agree

RK4 with a small substep and projection after each substep is compared with adaptive
DOP853 on the nonlinear spherical model. The two solvers have unrelated error
estimators, so agreement is a meaningful cross-check.
"""
        ),
        code(
            r"""
nonlinear_params = PendulumParameters(latitude_deg=48.8566, length_m=10.0, amplitude_deg=5.0)
dop_config = SimulationConfig(
    duration_s=300.0, sample_dt_s=0.05, method="dop853", rtol=1e-11, atol=1e-13,
)
rk4_config = SimulationConfig(
    duration_s=300.0, sample_dt_s=0.05, method="rk4", fixed_step_s=0.005,
)
dop_result = run_simulation(nonlinear_params, dop_config, model="nonlinear")
rk4_result = run_simulation(nonlinear_params, rk4_config, model="nonlinear")
difference = np.hypot(dop_result.x - rk4_result.x, dop_result.y - rk4_result.y)
release = nonlinear_params.initial_horizontal_displacement_m
print(f"Maximum horizontal difference: {difference.max():.3e} m")
print(f"Relative to release displacement: {difference.max() / release:.3e}")
print(f"DOP853 RHS calls: {dop_result.solver_nfev:,}; RK4 RHS calls: {rk4_result.solver_nfev:,}")
print(f"DOP853 max constraint error: {dop_result.max_constraint_error_m:.3e} m")
print(f"RK4    max constraint error: {rk4_result.max_constraint_error_m:.3e} m")
"""
        ),
        code(
            r"""
figure = vis.plot_method_comparison(
    [dop_result, rk4_result], ["DOP853", "RK4"], max_time_s=60.0
)
plt.show()
"""
        ),
        markdown(
            r"""
The maximum difference is about $10^{-9}$ of the release displacement, many orders of
magnitude below any physically relevant amplitude. Both solvers keep the constraint
error at machine precision when projection is enabled.

## Summary

- Use **analytic** for the linear model when exact values and speed matter.
- Use **DOP853** as the default adaptive solver for nonlinear runs; it is accurate and
  needs far fewer evaluations than RK4 at tolerances $10^{-10}$–$10^{-12}$.
- Use **RK4** when a fixed-step method is required or for convergence demonstrations.
- Projection removes length-constraint drift without changing the fourth-order
  convergence of RK4 or the high accuracy of DOP853.
"""
        ),
    ]
    return new_notebook(cells=cells, metadata=_metadata("03 — Numerical simulation"))


def notebook_04() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
# 04 — Scientific visualisation

This notebook demonstrates the plotting layer for a nonlinear trajectory at $15^\circ$
amplitude. At that amplitude the 3-D vertical excursion, string tension variation, and
finite-angle precession are visible. The computational engine is unchanged; every
figure takes its arrays from a :class:`SimulationResult`.

The package offers:

- Matplotlib figures for trajectory, 3-D orbit, time series, precession fit, diagnostics,
  phase portraits, latitude curves, convergence, and solver comparisons;
- Plotly figures for interactive zoom/rotation, speed-coloured trajectories, and
  self-contained HTML export.
"""
        ),
        code("%matplotlib inline\n" + SETUP),
        code(
            r"""
params = PendulumParameters(latitude_deg=48.8566, length_m=10.0, amplitude_deg=15.0)
config = SimulationConfig(
    duration_s=1800.0, sample_dt_s=0.05, method="dop853", rtol=1e-10, atol=1e-12,
)
result = run_simulation(params, config, model="nonlinear")
analysis = analyze_simulation(result)
fit = analysis.precession

print(f"Precession: {fit.rate_deg_per_hour:+.5f} deg/h ({fit.direction})")
print(f"Linear-theory value: {params.precession_rate_deg_per_hour:+.5f} deg/h")
print(f"Fit R^2: {fit.r_squared:.7f}")
print(f"Oscillation frequency: {analysis.oscillation_frequency_rad_s:.7f} rad/s")
print(f"Relative energy drift: {analysis.energy_drift_relative:.3e}")
print(f"Minimum tension: {analysis.tension_min_N:.5f} N")
"""
        ),
        markdown(
            r"""
## 1. Static trajectory and precession fit

Trajectory colours encode bob speed. The dashed line is the initial swing plane; the
solid line is the fitted final plane. The right panel shows the unwrapped Stokes
orientation and its linear fit. Axis scaling is equal for the horizontal plane.
"""
        ),
        code(
            r"""
figure = vis.plot_precession(result)
plt.show()
"""
        ),
        markdown(
            r"""
## 2. Three-dimensional orbit and diagnostics

The 3-D box aspect follows the physical coordinate ranges. At $15^\circ$ the vertical
excursion is about 0.34 m, small compared with the 5.2 m horizontal span but clearly
visible. The diagnostics show energy drift at the $10^{-9}$ level, nearly constant
tension near $mg$, and machine-precision length-constraint errors.
"""
        ),
        code(
            r"""
figure = vis.plot_3d_trajectory(result)
plt.show()

figure = vis.plot_time_series(result, components=("x", "y", "z"))
plt.show()
"""
        ),
        code(
            r"""
figure = vis.plot_diagnostics(result)
plt.show()

figure = vis.plot_phase_portrait(result)
plt.show()
"""
        ),
        markdown(
            r"""
## 3. Interactive Plotly trajectory

The next cell displays the trajectory with Plotly (2-D for the linear model, 3-D for
the nonlinear model). Hover, zoom, and rotate are enabled. In this executed notebook
the renderer loads plotly.js from a CDN; the export helper below embeds the library
for offline use when requested.
"""
        ),
        code(
            r"""
import plotly.io as pio
pio.renderers.default = "notebook_connected"

interactive = vis.plotly_trajectory(result)
html_path = vis.save_plotly_html(
    interactive, RESULTS / "foucault_trajectory_15deg.html", include_plotlyjs="cdn"
)
print("Saved interactive HTML:", html_path, f"({html_path.stat().st_size / 1024:.1f} kB)")
interactive.show()
"""
        ),
        markdown(
            r"""
## 4. Latitude dependence

A quick analytic-model sweep (30 min per latitude) is overlaid on the theoretical
curve. The sign changes at the equator because the local vertical component of Earth's
rotation changes sign between hemispheres.
"""
        ),
        code(
            r"""
sweep_config = SimulationConfig(
    duration_s=1800.0, sample_dt_s=0.2, method="analytic"
)
latitudes = np.array([-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0])
sweep_base = PendulumParameters(latitude_deg=48.8566, length_m=10.0, amplitude_deg=1.0)
sweep_frame = sweep_parameters(
    "latitude_deg", latitudes, base_parameters=sweep_base, config=sweep_config, model="linear"
)
sweep_frame[["latitude_deg", "precession_rate_deg_per_hour", "precession_r_squared"]]
"""
        ),
        code(
            r"""
figure = vis.plot_latitude_dependence(sweep_base, measured=sweep_frame)
plt.show()

sweep_frame.to_csv(RESULTS / "latitude_sweep_notebook.csv", index=False)
print("Saved sweep table:", RESULTS / "latitude_sweep_notebook.csv")
"""
        ),
        markdown(
            r"""
## Visualisation checklist

- Every axis has a physical quantity and SI unit.
- Precession angles state the sign convention: positive = counter-clockwise from above.
- Trajectory plots use equal horizontal scaling.
- 3-D axes use a box aspect proportional to physical coordinate ranges; no vertical
  exaggeration is applied.
- Interactive and static figures are generated from the same computed arrays.
- The HTML export can embed plotly.js for offline viewing.
"""
        ),
    ]
    return new_notebook(cells=cells, metadata=_metadata("04 — Visualisation"))


def notebook_05() -> nbformat.NotebookNode:
    cells = [
        markdown(
            r"""
# 05 — Validation

The validation suite runs independent benchmarks every time it is called. No measured
value is stored as a constant. The suite covers:

- closed-form linear solutions,
- convergence order of RK4,
- the exact planar pendulum period from an elliptic integral,
- precession against $-\Omega\sin\phi$ at Paris latitude and across a latitude sweep,
- zero precession at the equator and the sidereal-day pole period,
- energy conservation in linear and nonlinear models,
- length-constraint preservation with and without projection,
- consistency between linear and nonlinear models at small amplitude,
- agreement between independent nonlinear solvers.

The full suite takes roughly 20–30 seconds.
"""
        ),
        code("%matplotlib inline\n" + SETUP),
        code(
            r"""
from foucault_pendulum.validation import run_validation_suite, save_validation_artifacts

report = run_validation_suite()
summary = report.to_dataframe()
display(summary)
print(f"{report.passed}/{len(report.results)} benchmarks passed ({100 * report.pass_rate:.1f}%)")
assert report.all_passed
"""
        ),
        markdown(
            r"""
## Detailed measurements

The next cells unpack raw metrics from selected benchmarks: RK4 errors, the latitude
sweep, and the exact planar period.
"""
        ),
        code(
            r"""
convergence = next(r for r in report.results if "convergence order" in r.name)
display(pd.DataFrame({
    "step_s": convergence.metrics["step_s"],
    "normalised_state_error": convergence.metrics["relative_errors"],
}))
print("Fitted order:", convergence.metrics["fitted_order"], "(reference: 4)")
"""
        ),
        code(
            r"""
sweep_result = next(r for r in report.results if "latitude sweep" in r.name)
sweep_metrics = pd.DataFrame(sweep_result.metrics["latitudes"])
display(sweep_metrics)
print(f"Maximum relative precession error: {sweep_result.metrics['max_relative_error']:.3e}")
"""
        ),
        code(
            r"""
planar = next(r for r in report.results if "planar period" in r.name)
print(f"Exact period (20 deg, L=1 m): {planar.metrics['expected_period_s']:.12f} s")
print(f"Measured period:              {planar.metrics['measured_period_s']:.12f} s")
print(f"Relative error:               {planar.metrics['relative_error']:.3e}")
print(f"Periods averaged:             {planar.metrics['n_periods']}")
"""
        ),
        code(
            r"""
# Save the validation artifacts (JSON, Markdown, CSV) for the documentation.
paths = save_validation_artifacts(report, ROOT / "results" / "validation")
for key, path in paths.items():
    print(f"{key:8s}: {path}")
"""
        ),
        markdown(
            r"""
## Provenance

The JSON artifact records the generation time, Python/NumPy/SciPy/Pandas versions,
platform, total validation time, and default model parameters. Because every value is
recomputed, re-running this notebook on another machine gives the same physical
conclusions and reveals platform differences in timings and roundoff.

## Interpretation and limits

- Benchmarks test the implementation against mathematical identities and independent
  references, not against experimental pendulum data.
- The nonlinear precession rate differs from $-\Omega\sin\phi$ by about $10^{-4}$ at
  $1^\circ$ amplitude. This is a physical finite-amplitude correction, much larger than
  the numerical error of the solver.
- The planar period benchmark is an exact reduction of the nonlinear model with
  $\Omega=0$; it validates both the spherical geometry and the time integrator.
- Energy drift and constraint error depend on solver tolerances and step size; the
  reported values correspond to the settings in the notes column. See
  `docs/validation.md` for the full discussion.
"""
        ),
    ]
    return new_notebook(cells=cells, metadata=_metadata("05 — Validation"))


def _metadata(title: str) -> dict:
    return {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        "title": title,
    }


NOTEBOOK_BUILDERS = {
    "01_introduction.ipynb": notebook_01,
    "02_physics_model.ipynb": notebook_02,
    "03_numerical_simulation.ipynb": notebook_03,
    "04_visualization.ipynb": notebook_04,
    "05_validation.ipynb": notebook_05,
}


def build_all() -> dict[str, nbformat.NotebookNode]:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    notebooks: dict[str, nbformat.NotebookNode] = {}
    for filename, builder in NOTEBOOK_BUILDERS.items():
        notebook = builder()
        notebook["nbformat"] = 4
        notebook["nbformat_minor"] = 5
        path = NOTEBOOK_DIR / filename
        nbformat.write(notebook, path)
        notebooks[filename] = notebook
        print("Wrote", path)
    return notebooks


def execute_all(notebooks: dict[str, nbformat.NotebookNode]) -> None:
    for filename, notebook in notebooks.items():
        print("Executing", filename, "...", flush=True)
        client = NotebookClient(
            notebook,
            timeout=600,
            kernel_name="python3",
            resources={"metadata": {"path": str(ROOT)}},
        )
        client.execute()
        path = NOTEBOOK_DIR / filename
        nbformat.write(notebook, path)
        print("Executed and saved", path, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Execute notebooks after building.")
    args = parser.parse_args()
    notebooks = build_all()
    if args.execute:
        execute_all(notebooks)


if __name__ == "__main__":
    main()
