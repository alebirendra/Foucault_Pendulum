# Validation Report

This document reports the scientific validation of the Foucault pendulum
package. Every value below was produced by running the code; no measured value
is hard-coded. The suite is implemented in `foucault_pendulum.validation` and
is executed by `foucault-pendulum validate`, by
`notebooks/05_validation.ipynb`, and by `tests/test_validation.py`.

---

## 1. Summary

**Result: 13 of 13 benchmarks passed (100%).**

Latest run provenance:

- Generated (UTC): 2026-12-16T15:04:36+00:00
- Package version: 1.0.0
- Python: 3.12.3
- NumPy: 2.5.5
- SciPy: 1.18.1
- Pandas: 3.1.2
- Platform: Linux-4.19.0-gvisor-x86_64-with-glibc2.39
- Total validation time: 18.49 s
- Default model: latitude 48.8566°, \(L=10\) m, \(g=9.80665\) m s\(^{-2}\),
  \(\Omega=7.2921158579\times10^{-5}\) rad s\(^{-1}\), amplitude 1°

Raw artifacts:

- `results/validation/validation_results.json` — full metrics and provenance
- `results/validation/validation_results.csv` — flat table
- `results/validation/validation_report.md` — generated report

---

## 2. Benchmark results

| # | Benchmark | Category | Expected | Measured | Error | Tolerance | Status |
|---:|---|---|---|---|---|---|---|
| 1 | Linear model vs closed-form solution (30 min) | Analytical | 0 (closed-form state) | max rel. position \(1.806\times10^{-10}\), rel. velocity \(1.806\times10^{-10}\) | \(1.806\times10^{-10}\) (position) | \(<10^{-9}\) relative | PASS |
| 2 | RK4 global error convergence order | Numerical convergence | 4.0 | 3.9996 | \(3.590\times10^{-4}\) | \(\lvert\text{order}-4\rvert<0.05\) | PASS |
| 3 | Energy conservation, linear model (RK4, \(h=0.02\) s, 10 min) | Physical consistency | 0 | \(1.889\times10^{-8}\) relative drift | \(1.889\times10^{-8}\) | \(<10^{-7}\) relative to initial oscillation energy | PASS |
| 4 | Nonlinear precession rate vs \(-\Omega\sin\phi\) (1 h) | Analytical | \(-5.491438922\times10^{-5}\) rad s\(^{-1}\) (\(-11.32691^\circ\)/h) | \(-5.490812419\times10^{-5}\) rad s\(^{-1}\) (\(-11.32561^\circ\)/h) | \(1.141\times10^{-4}\) relative | \(<2\times10^{-3}\) relative; \(R^2>0.999\) | PASS |
| 5 | Energy conservation, nonlinear model (DOP853, 1 h) | Physical consistency | 0 | \(1.220\times10^{-9}\) relative drift | \(1.220\times10^{-9}\) | \(<10^{-8}\) relative to initial oscillation energy | PASS |
| 6 | Length constraint after projection (1 h) | Physical consistency | 0 | \(3.553\times10^{-15}\) m | \(3.553\times10^{-15}\) | \(<10^{-12}\) m | PASS |
| 7 | Nonlinear model approaches linear model at \(1^\circ\) (10 min) | Model consistency | 0 as amplitude \(\to0\) | \(1.127\times10^{-2}\) relative to release displacement | \(1.127\times10^{-2}\) | \(<0.02\) (2%) | PASS |
| 8 | Length constraint without projection (DOP853, 10 min) | Physical consistency | 0 | \(1.814\times10^{-12}\) m | \(1.814\times10^{-12}\) | \(<10^{-8}\) m | PASS |
| 9 | Nonlinear planar period vs elliptic integral (\(20^\circ\)) | Analytical | 2.021796497202 s | 2.021796497202 s | \(7.776\times10^{-14}\) relative | \(<10^{-8}\) relative | PASS |
| 10 | Zero precession at the equator (linear, 30 min) | Symmetry | 0 rad s\(^{-1}\) | \(0.000\times10^{0}\) rad s\(^{-1}\) | \(0.000\times10^{0}\) rad s\(^{-1}\) (absolute) | \(<10^{-10}\) rad s\(^{-1}\) | PASS |
| 11 | Precession-rate latitude sweep (linear, 6 latitudes) | Symmetry | \(-\Omega\sin\phi\) at every latitude | maximum relative error \(6.029\times10^{-7}\) | \(6.029\times10^{-7}\) (maximum over sweep) | \(<10^{-3}\) relative | PASS |
| 12 | Nonlinear RK4 vs DOP853 trajectory agreement (5 min) | Solver comparison | 0 as \(h\to0\) (DOP853 is the independent reference) | \(1.232\times10^{-9}\) relative to release displacement | \(1.232\times10^{-9}\) | \(<10^{-5}\) relative | PASS |
| 13 | Precession period at the pole equals one sidereal day | Formula / units | 86164.0905 s (sidereal day) | 86164.0905 s | \(0.000\times10^{0}\) | \(<10^{-12}\) relative | PASS |

---

## 3. Detailed analysis

### 3.1 Analytical benchmarks

**Linear model vs closed-form solution.** DOP853 at `rtol=1e-12`,
`atol=1e-14` is compared with the exact complex solution over 30 minutes at
0.1 s sampling. The maximum relative position error is
\(1.806\times10^{-10}\) and the maximum relative velocity error is also
\(1.806\times10^{-10}\). The closed-form solution uses the exact eigenfrequency
\(\omega_1=\sqrt{\omega_0^2+\Omega_z^2}\), not the approximation \(\omega_0\).
Using \(\omega_0\) would introduce a phase error of order
\(\Omega_z^2t/(2\omega_0)\sim3\times10^{-6}\) rad over 30 minutes, far larger
than the observed error.

**RK4 convergence order.** The normalised full-state error at \(t=400\) s is:

| \(h\) (s) | Normalised state error |
|---:|---:|
| 0.2 | \(5.0752\times10^{-3}\) |
| 0.1 | \(3.1742\times10^{-4}\) |
| 0.05 | \(1.9840\times10^{-5}\) |
| 0.025 | \(1.2400\times10^{-6}\) |

The log-log fit gives 3.9996, within 0.0004 of the theoretical fourth order.
The error ratios are approximately 16 between successive halvings, as expected
for \(O(h^4)\).

**Nonlinear planar period.** With \(\Omega=0\), latitude 0, \(L=1\) m,
\(g=9.80665\) m s\(^{-2}\), amplitude \(20^\circ\), and release from rest in the
\(x\)-\(z\) plane, the spherical model reduces exactly to the planar pendulum.
The exact period is

\[
T=4\sqrt{\frac{L}{g}}K\!\left(\sin^2\frac{\theta_0}{2}\right)
=2.021796497202\ {\rm s}.
\]

The simulated period, from cubic-interpolated positive-to-negative zero
crossings of \(\dot x\), is 2.021796497202 s. The relative error is
\(7.776\times10^{-14}\). The mean is over 28 periods; the standard deviation
between individual period estimates is \(7.83\times10^{-11}\) s. This benchmark
validates the nonlinear geometry, the Lagrange-multiplier constraint force, and
the time integrator together.

**Nonlinear precession.** At Paris latitude, \(L=10\) m, amplitude \(1^\circ\),
one hour of DOP853 integration gives a fitted precession rate of
\(-5.490812419\times10^{-5}\) rad s\(^{-1}\)
(\(-11.32561^\circ\)/h), compared with the linear law
\(-5.491438922\times10^{-5}\) rad s\(^{-1}\)
(\(-11.32691^\circ\)/h). The relative difference is
\(1.141\times10^{-4}\), with \(R^2=0.99999985\) and Stokes quality
0.99999991.

This difference is **not** numerical error. It is the physical
finite-amplitude correction of the nonlinear spherical pendulum, of order
\(\theta_0^2\approx3.05\times10^{-4}\) (the observed ratio is about 0.37 for
this configuration), plus a small fit-window effect. The tolerance of
\(2\times10^{-3}\) is deliberately
loose enough to accept this physical correction while still rejecting a wrong
sign, a wrong latitude factor, or a large numerical error. The linear model
benchmarks (rows 1, 10, 11) verify the precession law to \(10^{-6}\) or better.

### 3.2 Physical consistency

**Energy, linear model.** RK4 at \(h=0.02\) s over 10 minutes gives a maximum
relative energy drift of \(1.889\times10^{-8}\) relative to the initial
oscillation energy. The Coriolis terms cancel exactly in the energy rate, so
the only drift is numerical dissipation of RK4.

**Energy, nonlinear model.** DOP853 at `rtol=1e-10`, `atol=1e-12` over one hour
gives \(1.220\times10^{-9}\) relative drift, corresponding to
\(1.82\times10^{-11}\) J on an initial oscillation energy of
\(1.4936\times10^{-2}\) J. Gravity, Coriolis, and constraint forces are all
included; the optional centrifugal tidal term is off. A separate test verifies
energy conservation with the centrifugal term enabled.

**Length constraint.** With projection enabled, the maximum deviation of
\(|\mathbf r|\) from \(L\) over one hour is \(3.553\times10^{-15}\) m, which is
floating-point roundoff for \(L=10\) m. Without projection, DOP853 at
`rtol=1e-11`, `atol=1e-13` over 10 minutes drifts by
\(1.814\times10^{-12}\) m. Projection therefore improves the constraint by about
three orders of magnitude while leaving the physical trajectory unchanged at
the \(10^{-12}\) m level.

**Tension.** For the one-hour nonlinear run, the minimum tension is
9.805156 N, the mean is 9.807397 N, and the maximum is 9.809654 N. The
equilibrium value is \(mg=9.80665\) N. Tension stays positive, so the taut-string
assumption is consistent.

### 3.3 Symmetry and latitude dependence

**Equator.** At \(\phi=0\), \(\Omega_z=0\) and the linear horizontal equations
decouple into two independent harmonic oscillators. The fitted precession rate
over 30 minutes is exactly 0.0 rad s\(^{-1}\) in double precision, well below
the \(10^{-10}\) rad s\(^{-1}\) tolerance.

**Latitude sweep.** Six latitudes (\(-90^\circ,-60^\circ,-30^\circ,30^\circ,60^\circ,90^\circ\))
are simulated for 30 minutes each with DOP853 at `rtol=1e-10`, `atol=1e-12`.
The maximum relative error against \(-\Omega\sin\phi\) is
\(6.029\times10^{-7}\). The sign is returned automatically by the orientation
fit: clockwise in the north, counter-clockwise in the south. The detailed rows
are in `results/validation/validation_results.json` under the metrics of
benchmark 11.

### 3.4 Model consistency

At \(1^\circ\) amplitude, the nonlinear trajectory is compared with the
closed-form linear trajectory over the first 10 minutes. The maximum horizontal
difference is \(1.127\times10^{-2}\) of the release displacement (1.13%). This
is dominated by the physical frequency shift
\(-\theta_0^2/16=-1.91\times10^{-5}\) relative: over 10 minutes the phase
difference is about \(0.011\) rad, giving a position difference of about 1.1%
of the amplitude. The tolerance of 2% accepts this physical difference while
rejecting a wrong nonlinear frequency or geometry.

### 3.5 Solver comparison

RK4 with \(h=0.005\) s and projection after every substep is compared with
DOP853 at `rtol=1e-11`, `atol=1e-13` on the nonlinear model at Paris latitude,
\(1^\circ\) amplitude, over 5 minutes. The maximum horizontal difference is
\(1.232\times10^{-9}\) of the release displacement. The two methods use
unrelated error estimators and step-size logic, so this agreement is a strong
independent check. RK4 used 249,984 RHS evaluations; DOP853 used 25,643.

### 3.6 Formula and units

At the pole, \(\sin\phi=1\), so the precession period is
\(2\pi/\Omega=86164.0905\) s, exactly the sidereal day used to define
\(\Omega\). The relative error is 0.0 in double precision. This checks the
parameter layer and unit conversions, including the distinction between the
sidereal day and the 86400 s solar day.

---

## 4. Validation classification

| Status | Benchmarks / results |
|---|---|
| **Verified against independent analytical reference** | Linear closed-form comparison; RK4 order 4; planar elliptic-integral period; pole sidereal-day period; linear precession law at six latitudes; equator zero precession |
| **Verified physical consistency** | Linear and nonlinear energy conservation; length constraint with and without projection; positive tension; nonlinear RK4 vs DOP853 agreement |
| **Approximate / tolerance-based** | Nonlinear precession vs linear law at \(1^\circ\) (difference is a physical finite-amplitude correction); nonlinear vs linear trajectory at \(1^\circ\) (difference is the physical frequency shift) |
| **Illustrative** | Streamlit screenshots, example figures, and notebook plots; these visualise computed data but are not pass/fail benchmarks |
| **Not independently validated** | Absolute agreement with a specific laboratory apparatus; damping, driving, support compliance, Earth oblateness, tides, and seismic noise are outside the model; finite-amplitude precession is not compared with a higher-order analytic series |

---

## 5. Automated tests

The pytest suite contains 130 tests. The latest run completed with
**130 passed** in about 36 s, including the full validation suite. Tests check:

- parameter validation and unit consistency;
- analytical identities and the closed-form solution;
- model equations, energy rates, constraint tangency, tension, and projection;
- RK4 accuracy and convergence, adaptive solver accuracy, and solver dispatch;
- simulation diagnostics, warnings, exports, and reproducibility;
- precession and frequency estimators on synthetic and simulated data;
- parameter sweeps and uncertainty propagation;
- Matplotlib and Plotly figure generation and HTML export;
- validation suite pass/fail logic and artifact export.

Run them with:

```bash
MPLBACKEND=Agg pytest -q
```

---

## 6. How to reproduce

```bash
# Full validation suite and artifacts
foucault-pendulum validate --output-dir results/validation

# Or execute the validation notebook
python scripts/build_notebooks.py --execute

# Focused pytest validation tests
MPLBACKEND=Agg pytest -q tests/test_validation.py
```

The validation suite is deterministic. The only values that change between
runs are wall-clock timings, the generation timestamp, and platform metadata.

---

## 7. What this validation does and does not establish

**Established:**

- The linear equations and their closed-form solution are implemented
  consistently.
- The nonlinear constrained equations conserve energy and length to the
  expected numerical accuracy.
- The precession law, sign, latitude dependence, and sidereal-day pole period
  are reproduced by the numerical trajectories.
- RK4 converges at fourth order; DOP853 and RK4 agree on the nonlinear model.
- The nonlinear planar limit matches the exact elliptic-integral period.
- The precession estimator recovers known rates from synthetic and simulated
  data.

**Not established:**

- Agreement with a particular real Foucault pendulum, which would require
  measured data and a model of damping, driving, and support imperfections.
- The accuracy of the nonlinear finite-amplitude precession correction beyond
  the order-of-magnitude comparison with the linear law.
- Behaviour for amplitudes above \(90^\circ\) or for slack strings.
- Long-time (multi-day) stability of the adaptive solvers under all possible
  tolerance choices; users should check energy drift for their own settings.
