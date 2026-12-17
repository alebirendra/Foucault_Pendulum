# Foucault Pendulum

A validated numerical laboratory for the Foucault pendulum: two physical models,
three independent time-integration routes, precession analysis, scientific
visualisation, an interactive Streamlit interface, executable notebooks, and an
automated validation suite.

The project demonstrates how Earth's rotation produces the slow precession of a
pendulum's swing plane, and it checks every computational result against
independent analytical or physical references.

---

## Highlights

- **Two models**
  - Linear tangent-plane Foucault model with exact closed-form solution.
  - Nonlinear three-dimensional spherical pendulum with exact length constraint,
    Coriolis force, string tension, and optional centrifugal tidal term.
- **Three solver routes**
  - Closed-form analytic solution (linear model).
  - Fixed-step classical RK4 with constraint projection.
  - Adaptive DOP853 and RK45 from SciPy with dense output.
- **Precession analysis**
  - Stokes-parameter moving-average orientation estimator.
  - Unwrapped linear fit with rate, period, direction, \(R^2\), and quality metrics.
  - Spectral frequency estimator and cubic-interpolated period measurement.
- **Validation**
  - 13 automated benchmarks, all passing: closed-form comparison, RK4 order 4,
    exact elliptic-integral period, energy conservation, constraint preservation,
    latitude sweep, equator symmetry, hemisphere signs, solver agreement, and
    sidereal-day pole period.
- **Visualisation**
  - Matplotlib: trajectory, 3-D orbit, time series, precession fit, conservation
    diagnostics, phase portraits, latitude curve, convergence, solver comparison.
  - Plotly: interactive speed-coloured 2-D/3-D trajectories and precession angle,
    with self-contained HTML export.
- **Interfaces**
  - Streamlit app with parameter controls, live metrics, downloads, and theory notes.
  - Command-line interface (`foucault-pendulum run|validate|sweep`).
  - Five executed Jupyter notebooks.
- **Software quality**
  - 130 automated pytest tests.
  - Typed, documented, modular source code with no UI dependencies in the engine.
  - Reproducible outputs and analytical reference cases.

---

## Installation

Python 3.10 or newer is required. The project was tested with Python 3.12.3,
NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0, Matplotlib 3.11.2, Pandas 3.1.2,
Plotly 7.2.0, and Streamlit 1.68.0.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev,interactive,notebooks]"
```

Alternatively:

```bash
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

Runtime dependencies are listed in `requirements.txt`; development, notebook,
and interactive dependencies are in `requirements-dev.txt` and
`pyproject.toml`.

---

## Quick start

### Python API

```python
from foucault_pendulum import (
    PendulumParameters,
    SimulationConfig,
    analyze_simulation,
    run_simulation,
)

params = PendulumParameters(
    latitude_deg=48.8566,   # Paris, north positive
    length_m=10.0,
    amplitude_deg=1.0,
)
config = SimulationConfig(
    duration_s=3600.0,
    sample_dt_s=0.1,
    method="dop853",
    rtol=1e-10,
    atol=1e-12,
)
result = run_simulation(params, config, model="nonlinear")
analysis = analyze_simulation(result)

print(f"Analytic precession: {params.precession_rate_deg_per_hour:+.6f} deg/h")
print(f"Measured precession: {analysis.precession.rate_deg_per_hour:+.6f} deg/h")
print(f"Fit R^2:             {analysis.precession.r_squared:.8f}")
print(f"Energy drift:        {analysis.energy_drift_relative:.3e}")
```

Typical output for this case:

```text
Analytic precession: -11.326906 deg/h
Measured precession: -11.325614 deg/h
Fit R^2:             0.99999985
Energy drift:        1.220e-09
```

The small difference between the nonlinear measured rate and the linear law is
the physical finite-amplitude correction of the spherical pendulum, not solver
error.

### Command line

```bash
# One-hour nonlinear simulation with CSV, JSON, PNG, and interactive HTML
foucault-pendulum run --model nonlinear --duration-hours 1 --output-dir results/cli_run

# Full validation suite (13 benchmarks)
foucault-pendulum validate --output-dir results/validation

# Latitude sweep and precession curve
foucault-pendulum sweep --n-latitudes 13 --duration-hours 1 --output-dir results/sweep
```

### Interactive Streamlit app

```bash
streamlit run app.py
```

The app provides model and solver selection, latitude/length/amplitude/duration
controls, numerical settings, live precession and conservation metrics,
interactive Plotly figures, Matplotlib diagnostics, CSV/JSON/HTML downloads, and
a theory tab. The app calls the same engine as the scripts and notebooks.

### Notebooks

The five notebooks in `notebooks/` are stored with executed outputs:

1. `01_introduction.ipynb` — physical idea, SymPy characteristic equation, first fit.
2. `02_physics_model.ipynb` — linear vs nonlinear models, tension, amplitude–frequency curve.
3. `03_numerical_simulation.ipynb` — solver comparison, RK4 convergence, nonlinear agreement.
4. `04_visualization.ipynb` — static and interactive figures, latitude sweep.
5. `05_validation.ipynb` — full validation suite and detailed metrics.

Regenerate and execute them with:

```bash
python scripts/build_notebooks.py --execute
```

---

## Example results

Default case: Paris latitude \(48.8566^\circ\) N, \(L=10\) m, \(\theta_0=1^\circ\),
sidereal Earth rotation rate \(\Omega=7.2921150\times10^{-5}\) rad/s.

| Quantity | Value |
|---|---:|
| Linear precession rate | \(-11.326906^\circ\)/h |
| Linear precession period | \(31.7827\) h |
| Small-angle frequency \(\sqrt{g/L}\) | \(0.990285312\) rad/s |
| Linear eigenfrequency \(\sqrt{\omega_0^2+\Omega_z^2}\) | \(0.990285314\) rad/s |
| Nonlinear measured precession (1 h, DOP853) | \(-11.325614^\circ\)/h |
| Nonlinear relative difference from linear law | \(1.14\times10^{-4}\) |
| Nonlinear oscillation frequency | \(0.990266444\) rad/s |
| Relative energy drift (1 h) | \(1.22\times10^{-9}\) |
| Maximum constraint error after projection | \(3.55\times10^{-15}\) m |
| Minimum string tension | \(9.805156\) N |

At the pole the precession period is one sidereal day, 86164.0905 s
(23.9345 h). At the equator it is infinite in the linear model.

The validation suite result is 13/13 passed. See
[`docs/validation.md`](docs/validation.md) and
[`results/validation/validation_report.md`](results/validation/validation_report.md).

---

## Project structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── app.py                         # Streamlit interface
├── docs/
│   ├── physics_theory.md
│   ├── numerical_methods.md
│   ├── validation.md
│   ├── limitations.md
│   └── api.md
├── src/foucault_pendulum/
│   ├── __init__.py
│   ├── parameters.py              # validated parameters and simulation config
│   ├── physics.py                 # analytical formulas and closed-form solution
│   ├── models.py                  # linear and nonlinear equations of motion
│   ├── solvers.py                 # analytic, RK4, DOP853, RK45
│   ├── simulation.py              # engine, result container, diagnostics
│   ├── analysis.py                # precession, frequency, sweeps, uncertainty
│   ├── visualization.py           # Matplotlib and Plotly figures
│   ├── validation.py              # automated benchmark suite
│   ├── cli.py                     # command-line interface
│   └── utils.py                   # constants, exceptions, helpers
├── notebooks/                     # five executed notebooks
├── tests/                         # 130 pytest tests
├── examples/
│   ├── basic_example.py
│   └── advanced_example.py
├── scripts/
│   ├── build_notebooks.py
│   ├── generate_reference_cases.py
│   └── benchmark_performance.py
├── data/
│   ├── README.md
│   └── reference_cases.json       # analytical reference values
└── results/                       # generated figures, CSV/JSON/HTML, validation
```

---

## Physics in one page

Local frame: \(x\) east, \(y\) north, \(z\) up; latitude \(\phi\) positive north.
Earth's angular velocity is \(\boldsymbol{\Omega}=\Omega(0,\cos\phi,\sin\phi)\).

**Linear model**

\[
\ddot x=-\frac{g}{L}x+2\Omega\sin\phi\,\dot y,\qquad
\ddot y=-\frac{g}{L}y-2\Omega\sin\phi\,\dot x.
\]

With \(z_c=x+iy\),

\[
\ddot z_c+2i\Omega_z\dot z_c+\omega_0^2 z_c=0,\qquad
\omega_0=\sqrt{\frac{g}{L}},\quad \Omega_z=\Omega\sin\phi.
\]

The eigenfrequency is \(\omega_1=\sqrt{\omega_0^2+\Omega_z^2}\), and the swing
plane precesses at

\[
\dot\alpha=-\Omega\sin\phi,\qquad
T_{\rm prec}=\frac{2\pi}{\Omega|\sin\phi|}.
\]

Positive \(\alpha\) is counter-clockwise viewed from above; northern-hemisphere
precession is therefore clockwise and negative.

**Nonlinear spherical model**

\[
\ddot{\mathbf r}=\mathbf g_{\rm eff}
-2\boldsymbol{\Omega}\times\dot{\mathbf r}
-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)
-\lambda\mathbf r,\qquad |\mathbf r|=L,
\]

\[
\lambda=\frac{|\dot{\mathbf r}|^2+\mathbf r\cdot\mathbf a_0}{L^2},
\qquad \mathbf T=-m\lambda\mathbf r.
\]

The optional centrifugal term is a displacement-dependent tidal correction of
order \(\Omega^2L/g\approx5\times10^{-9}\) for \(L=10\) m. The full derivation,
energy proof, exact planar reduction, and references are in
[`docs/physics_theory.md`](docs/physics_theory.md).

---

## Validation summary

The suite is run by `foucault-pendulum validate` and by
`tests/test_validation.py`. Latest measured results (Python 3.12.3, NumPy 2.5.5,
SciPy 1.18.1, 18.49 s total):

| Benchmark | Measured | Tolerance | Status |
|---|---:|---:|---|
| Linear model vs closed-form solution (30 min) | \(1.806\times10^{-10}\) relative | \(<10^{-9}\) | PASS |
| RK4 global convergence order | 3.9996 | \(4\pm0.05\) | PASS |
| Linear energy drift (RK4, \(h=0.02\) s, 10 min) | \(1.889\times10^{-8}\) | \(<10^{-7}\) | PASS |
| Nonlinear precession vs \(-\Omega\sin\phi\) (1 h) | \(1.141\times10^{-4}\) relative | \(<2\times10^{-3}\) | PASS |
| Nonlinear energy drift (DOP853, 1 h) | \(1.220\times10^{-9}\) | \(<10^{-8}\) | PASS |
| Constraint error after projection (1 h) | \(3.553\times10^{-15}\) m | \(<10^{-12}\) m | PASS |
| Nonlinear vs linear at \(1^\circ\) (10 min) | \(1.127\times10^{-2}\) relative | \(<2\times10^{-2}\) | PASS |
| Constraint error without projection (10 min) | \(1.814\times10^{-12}\) m | \(<10^{-8}\) m | PASS |
| Planar period vs elliptic integral (\(20^\circ\)) | \(7.776\times10^{-14}\) relative | \(<10^{-8}\) | PASS |
| Zero precession at equator (30 min) | \(0.0\) rad/s | \(<10^{-10}\) rad/s | PASS |
| Latitude sweep, 6 latitudes | \(6.029\times10^{-7}\) max relative | \(<10^{-3}\) | PASS |
| Nonlinear RK4 vs DOP853 (5 min) | \(1.232\times10^{-9}\) relative | \(<10^{-5}\) | PASS |
| Pole precession period = sidereal day | 86164.0905 s | \(<10^{-12}\) relative | PASS |

The complete table with notes and provenance is in
[`docs/validation.md`](docs/validation.md).

---

## Testing

```bash
MPLBACKEND=Agg pytest -q
```

Latest run: **130 passed** in about 36 s, including the full validation suite.
The tests cover parameter validation, analytical identities, model equations,
energy identities, solver accuracy and convergence, constraint projection,
simulation diagnostics, precession/frequency analysis, parameter sweeps,
visualisation, exports, and validation artifacts.

---

## Reproducibility

```bash
# Reinstall in a clean environment
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,interactive,notebooks]"

# Regenerate analytical reference cases and performance table
python scripts/generate_reference_cases.py
python scripts/benchmark_performance.py

# Run examples
python examples/basic_example.py
python examples/advanced_example.py

# Regenerate validation artifacts, sweep, and demo run
foucault-pendulum validate --output-dir results/validation
foucault-pendulum sweep --n-latitudes 13 --duration-hours 1 --output-dir results/sweep
foucault-pendulum run --model nonlinear --duration-hours 1 --output-dir results/cli_run --prefix demo

# Rebuild and execute notebooks
python scripts/build_notebooks.py --execute

# Run tests
MPLBACKEND=Agg pytest -q
```

All computations are deterministic for fixed parameters and solver settings;
there is no random sampling in the engine or validation suite. Wall-clock timings
and platform metadata naturally vary between machines.

---

## Documentation

- [`docs/physics_theory.md`](docs/physics_theory.md) — physical background, derivations, assumptions, references.
- [`docs/numerical_methods.md`](docs/numerical_methods.md) — algorithms, stability, convergence, performance.
- [`docs/validation.md`](docs/validation.md) — benchmarks, measured results, and validation classification.
- [`docs/limitations.md`](docs/limitations.md) — model and numerical limitations, future work.
- [`docs/api.md`](docs/api.md) — public API reference.
- [`results/validation/validation_report.md`](results/validation/validation_report.md) — generated validation report.

---

## Limitations

This is a classical, deterministic, frictionless model. It does not include air
drag, driving mechanisms, suspension compliance, Earth oblateness, tides, or
experimental calibration. The linear model is quantitative only for small angles
(\(\lesssim5^\circ\)); the nonlinear model is valid for amplitudes up to
\(90^\circ\) for a taut string released from rest. If tension becomes
non-positive, the code warns and continues as a rigid rod. The precession
estimator needs a non-circular horizontal orbit and a record spanning many
pendulum periods. See [`docs/limitations.md`](docs/limitations.md) for details.

---

## License

MIT License. See [`LICENSE`](LICENSE).
