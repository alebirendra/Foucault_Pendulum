# Numerical Methods

This document describes the numerical formulation, algorithms, stability,
convergence, accuracy, complexity, and measured performance of the package.
The physical equations are in `docs/physics_theory.md`.

---

## 1. State representation

| Model | State vector | Dimension | Units |
|---|---|---:|---|
| Linear | \([x,\ y,\ \dot x,\ \dot y]\) | 4 | m, m s\(^{-1}\) |
| Nonlinear | \([x,\ y,\ z,\ \dot x,\ \dot y,\ \dot z]\) | 6 | m, m s\(^{-1}\) |

The right-hand side is autonomous: it has no explicit time dependence.
The nonlinear right-hand side is evaluated with scalar arithmetic (no temporary
NumPy arrays per call), which is about five times faster than a direct
`np.cross` implementation for this small system.

The simulation engine samples the state on a uniform output grid

\[
t_k = k\,\Delta t_{\rm out},\qquad
k=0,\dots,N,\qquad
N=\left\lceil\frac{T}{\Delta t_{\rm sample}}\right\rceil,
\]

with the last sample exactly at \(T\). The actual spacing is
\(\Delta t_{\rm out}=T/N\le\Delta t_{\rm sample}\).

---

## 2. Closed-form linear solver

For the linear model, the complex coordinate \(z_c=x+iy\) satisfies

\[
\ddot z_c+2i\Omega_z\dot z_c+\omega_0^2z_c=0.
\]

With \(\omega_1=\sqrt{\omega_0^2+\Omega_z^2}\),

\[
z_c(t)=e^{-i\Omega_z t}
\left[C e^{i\omega_1 t}+D e^{-i\omega_1 t}\right],
\]

\[
C=\frac{1}{2}\left(z_0+\frac{\Omega_z z_0-iv_0}{\omega_1}\right),
\qquad
D=\frac{1}{2}\left(z_0-\frac{\Omega_z z_0-iv_0}{\omega_1}\right).
\]

The velocity follows by differentiating:

\[
\dot z_c(t)=e^{-i\Omega_z t}
\left[i(\omega_1-\Omega_z)C e^{i\omega_1 t}
-i(\omega_1+\Omega_z)D e^{-i\omega_1 t}\right].
\]

**Algorithm:** evaluate the exponentials at all requested times with NumPy
vectorised operations; return \([x,y,\dot x,\dot y]\).

- **Advantages:** exact to floating-point roundoff, \(O(N)\) time, no step-size
  or stability restrictions, instantaneous for parameter sweeps.
- **Limitations:** linear model only.
- **Complexity:** \(O(N)\) time and \(O(N)\) memory for the saved trajectory.
- **Accuracy:** relative error at the \(10^{-15}\) level from floating-point
  arithmetic; the validation suite measures energy drift of
  \(7\times10^{-16}\) over one hour.

---

## 3. Classical fourth-order Runge–Kutta (RK4)

### 3.1 Algorithm

For \(\dot{\mathbf y}=\mathbf f(t,\mathbf y)\), one step of size \(h\) is

\[
\begin{aligned}
\mathbf k_1&=\mathbf f(t,\mathbf y),\\
\mathbf k_2&=\mathbf f(t+h/2,\mathbf y+h\mathbf k_1/2),\\
\mathbf k_3&=\mathbf f(t+h/2,\mathbf y+h\mathbf k_2/2),\\
\mathbf k_4&=\mathbf f(t+h,\mathbf y+h\mathbf k_3),\\
\mathbf y(t+h)&=\mathbf y+\frac{h}{6}
\left(\mathbf k_1+2\mathbf k_2+2\mathbf k_3+\mathbf k_4\right).
\end{aligned}
\]

The solver steps from one requested output time to the next using

\[
n_{\rm sub}=\left\lceil\frac{t_{k+1}-t_k}{h_{\max}}\right\rceil,
\qquad
h=\frac{t_{k+1}-t_k}{n_{\rm sub}},
\]

so every requested output time is hit exactly. The cost is four right-hand-side
evaluations per substep.

For the nonlinear model, `project_state` is applied after every substep when
projection is enabled (the default). This keeps the numerical trajectory on the
constraint manifold without changing the formal fourth-order convergence of the
underlying RK4 step.

### 3.2 Accuracy and convergence

For a smooth problem, the local truncation error is \(O(h^5)\) and the global
error is \(O(h^4)\). The validation suite measures the normalised full-state
error at \(t=400\) s for \(h=0.2,0.1,0.05,0.025\) s:

| \(h\) (s) | Normalised state error |
|---:|---:|
| 0.2 | \(5.0752\times10^{-3}\) |
| 0.1 | \(3.1742\times10^{-4}\) |
| 0.05 | \(1.9840\times10^{-5}\) |
| 0.025 | \(1.2400\times10^{-6}\) |

Log-log fit: **3.9996** (theory 4.0). The error is normalised by the release
displacement for position and by \(A\omega_1\) for velocity, then combined in
quadrature. Using all four state components avoids accidental cancellation of
the phase error in a single coordinate.

### 3.3 Stability

For the test equation \(\dot y=i\omega y\), RK4 is stable when
\(|i\omega h|\) lies in the stability region along the imaginary axis:

\[
|\omega h|\le 2\sqrt{2}\approx2.828.
\]

For a 10 m pendulum, \(\omega_1\approx0.99\) rad/s, so \(h=0.02\) s gives
\(\omega_1h\approx0.02\), far inside the stable interval. RK4 has a small
numerical dissipation along the imaginary axis; this appears as a slow energy
drift. Measured relative energy drift for the linear model at \(h=0.02\) s over
10 minutes is \(1.889\times10^{-8}\); over one hour it is
\(1.18\times10^{-7}\).

A practical rule for oscillatory problems is \(h\le T_{\rm pend}/20\), where
\(T_{\rm pend}\) is the shortest relevant period. For the default 10 m pendulum
this gives \(h\lesssim0.3\) s; the default \(h=0.02\) s is much finer for
accuracy, not just stability.

### 3.4 Complexity

- Time: \(O(N_{\rm steps})\), four RHS evaluations per step.
- Memory: \(O(N_{\rm samples}\times d)\) for saved states.
- No matrix factorisation or linear solve is needed.

---

## 4. Adaptive Runge–Kutta: DOP853 and RK45

### 4.1 DOP853

DOP853 is an explicit eighth-order Runge–Kutta method with an embedded
error estimator and dense output (Hairer, Nørsett, and Wanner). SciPy's
`solve_ivp` implementation uses 12 stages per step and adjusts the step size to
keep a weighted norm of the local error below the requested tolerances.

The package calls `solve_ivp` with `dense_output=True` and evaluates the dense
interpolant at the requested output times. This has two advantages:

1. output times do not constrain the adaptive step sequence;
2. the solver reports its true internal step count and RHS evaluation count.

The default tolerances are `rtol=1e-10`, `atol=1e-12`. For high-accuracy
reference runs the validation suite uses `rtol=1e-12`, `atol=1e-14`.

- **Advantages:** high order, excellent accuracy per RHS evaluation at tight
  tolerances, automatic step control, dense output.
- **Limitations:** explicit method (not suitable for stiff problems); not
  symplectic, so very long integrations show a small secular energy drift;
  adaptive step sequence depends on tolerances.
- **Complexity:** \(O(N_{\rm steps})\) with a larger constant than RK4 per step
  (12 stages plus error estimation and dense-output coefficients).
- **Stability:** explicit stability region is much larger than RK4's for the
  same accuracy; for the non-stiff pendulum the step size is limited by accuracy
  rather than stability.

### 4.2 RK45

RK45 is the Dormand–Prince embedded 5th-order method. It is included as an
alternative adaptive solver. At the tolerances tested here it needs more steps
and more RHS evaluations than DOP853 for the same accuracy, so DOP853 is the
recommended default.

### 4.3 Tolerances and error control

The adaptive solvers control a weighted RMS error with components

\[
{\rm err}_i \le {\rm atol}_i + {\rm rtol}\,|y_i|.
\]

Because position and velocity have different magnitudes, both `rtol` and `atol`
matter. For a 10 m pendulum at \(1^\circ\), positions are \(O(0.17)\) m and
velocities are \(O(0.17)\) m s\(^{-1}\); `atol=1e-12` is safely below the
physical scales. For much smaller amplitudes, reduce `atol` proportionally or
use the analytic solver for the linear model.

---

## 5. Constraint handling for the nonlinear model

The nonlinear equations are an index-1 differential-algebraic system. The code
eliminates the algebraic variable analytically:

\[
\lambda=\frac{|\dot{\mathbf r}|^2+\mathbf r\cdot\mathbf a_0}{L^2},
\qquad
\ddot{\mathbf r}=\mathbf a_0-\lambda\mathbf r.
\]

This produces a smooth ODE for the six state components. Numerical drift off the
manifold is controlled by projection.

### 5.1 Projection formula

Given a state \((\mathbf r,\mathbf v)\), the projection is

\[
\mathbf r' = L\frac{\mathbf r}{|\mathbf r|},
\qquad
\mathbf v' = \mathbf v
-\frac{\mathbf r'\cdot\mathbf v}{L^2}\mathbf r'.
\]

Then \(|\mathbf r'|=L\) and \(\mathbf r'\cdot\mathbf v'=0\) to floating-point
precision. The projection changes the state by the accumulated drift, which is
much smaller than the integration error.

### 5.2 Where projection is applied

- **RK4:** after every substep. This is a standard practical way to keep a
  fixed-step constrained integration on the manifold. The local projection error
  is \(O(h^5)\) or smaller for a smooth constraint, so fourth-order convergence
  is retained.
- **Adaptive solvers:** saved output samples are projected after dense-output
  evaluation. The adaptive error controller still integrates the unprojected
  ODE, so the reported raw solver drift is meaningful; projection only cleans
  the saved states.
- **Disabling projection:** set `project_constraints=False` in
  `SimulationConfig`. The validation suite uses this to measure intrinsic
  drift: \(1.814\times10^{-12}\) m over 10 minutes with DOP853 at
  `rtol=1e-11`, `atol=1e-13`.

Projection does not enforce a positive tension. Tension is diagnosed from the
Lagrange multiplier; a non-positive value triggers a warning.

---

## 6. Precession estimator

### 6.1 Stokes moving average

For saved horizontal positions \(x_k,y_k\) on a uniform grid, compute

\[
s_1=x^2-y^2,\qquad s_2=2xy,\qquad I=x^2+y^2.
\]

Each is smoothed with a centred uniform moving average of odd width
\(n_w\approx 2T_{\rm pend}/\Delta t_{\rm out}\), where \(T_{\rm pend}\) is the
small-angle period. The smoothed orientation is

\[
\alpha_k=\frac{1}{2}\operatorname{atan2}(\bar s_{2,k},\bar s_{1,k}),
\]

wrapped to \((-\pi/2,\pi/2]\). It is unwrapped modulo \(\pi\):

\[
\alpha^{\rm un}_k=\frac{1}{2}\operatorname{unwrap}(2\alpha_k).
\]

The quality is

\[
q_k=\frac{\sqrt{\bar s_{1,k}^2+\bar s_{2,k}^2}}{\bar I_k}.
\]

For a pure line \(q=1\); for a circle \(q=0\).

### 6.2 Fit region and regression

The moving average uses reflective boundaries. Because reflection reverses the
sense of rotation at the ends, those edge samples are not used in the fit. The
fit region is

\[
t\in\left[t_0+\frac{\Delta t_w}{2}+f_d T,\quad t_1-\frac{\Delta t_w}{2}\right],
\]

where \(\Delta t_w\) is the actual window width and \(f_d\) is
`discard_fraction` (default 0.1). At least 20 samples must remain; otherwise an
`AnalysisError` is raised.

A linear least-squares fit \(\alpha^{\rm un}(t)=a+bt\) gives the precession rate
\(b\). The coefficient of determination is

\[
R^2=1-\frac{\sum_k(\alpha^{\rm un}_k-\hat\alpha_k)^2}
{\sum_k(\alpha^{\rm un}_k-\bar\alpha)^2}.
\]

The precession period is \(2\pi/|b|\), reported as infinite when
\(|b|\le10^{-14}\) rad s\(^{-1}\).

### 6.3 Accuracy and failure modes

- **Window choice:** two pendulum periods suppress the fast \(2\omega\) Stokes
  terms while following slow precession. Shorter windows leak fast oscillations
  into the orientation; longer windows reduce the usable fit span.
- **Non-circular orbit:** the major axis is well defined only when \(q\) is not
  close to zero. A nearly circular orbit gives noisy orientation and low \(R^2\);
  the analysis reports the quality so the user can detect this.
- **Short records:** the record must span many periods and leave at least 20
  samples after trimming. For very short records, reduce `window_periods` or
  simulate longer.
- **Finite-amplitude nonlinearity:** the estimator measures the actual major-axis
  rotation of the nonlinear orbit. At \(1^\circ\) this differs from the linear
  law by about \(1.1\times10^{-4}\) relative, which is physical, not numerical.
- **Sign convention:** negative rate = clockwise viewed from above. The fit
  returns the sign automatically.

### 6.4 Measured accuracy

- Linear model, 30 min, DOP853: precession-rate relative error
  \(6.0\times10^{-7}\) across a six-latitude sweep; \(R^2>0.999999\).
- Synthetic rotating plane: rate recovered to better than \(10^{-3}\) relative
  for a 600 s record.
- Nonlinear model, 1 h at Paris, \(1^\circ\): measured
  \(-11.32561^\circ\)/h versus linear law \(-11.32691^\circ\)/h
  (\(1.141\times10^{-4}\) relative), \(R^2=0.99999985\).

---

## 7. Frequency and period estimators

### 7.1 Spectral estimator

`estimate_angular_frequency` removes the mean and a linear trend, applies a
Hann window, zero-pads to a fast FFT length (at least \(8N\)), and locates the
largest positive-frequency peak. A parabolic fit to the log-magnitude of the
peak and its two neighbours refines the frequency:

\[
\omega=\omega_k+\delta\,\Delta\omega,\qquad
\delta=\frac{1}{2}\frac{\ln M_{k-1}-\ln M_{k+1}}
{\ln M_{k-1}-2\ln M_k+\ln M_{k+1}}.
\]

For a clean oscillation this is accurate to roughly
\(1/(T_{\rm record}\cdot{\rm SNR})\). It is used for reporting the oscillation
frequency and for choosing the precession window when no period is supplied.

### 7.2 Cubic zero-crossing period

For the exact planar-period benchmark, the period is measured from
positive-to-negative zero crossings of \(\dot x(t)\), which mark maxima of
\(x(t)\). Each crossing is bracketed by two samples and located by a cubic
polynomial fitted to four neighbouring velocity samples, then solved with
Brent's method. The mean spacing between crossings is the period.

For the 20° planar benchmark over 60 s, the mean of 28 periods agrees with the
elliptic-integral period to \(7.8\times10^{-14}\) relative, with a standard
deviation between period estimates of \(7.8\times10^{-11}\) s.

---

## 8. Parameter sweeps and uncertainty

`sweep_parameters` replaces one field of a frozen `PendulumParameters` object,
runs a simulation, analyses it, and collects a row with analytic and measured
precession rates, period, oscillation frequency, energy drift, constraint error,
tension, solver statistics, and wall time. Supported fields are `latitude_deg`,
`length_m`, `amplitude_deg`, `azimuth_deg`, and `mass_kg`.

For the linear precession rate
\(\omega_p=-\Omega\sin\phi\), first-order uncertainty propagation gives

\[
\sigma_{\omega_p}^2
=\left(\Omega\cos\phi\right)^2\sigma_\phi^2
+\left(\sin\phi\right)^2\sigma_\Omega^2,
\]

where \(\sigma_\phi\) is in radians and \(\sigma_\Omega\) is the absolute
uncertainty of Earth's rotation rate. `precession_rate_uncertainty` returns the
combined standard uncertainty and its two contributions. For example, at Paris
with \(\sigma_\phi=0.01^\circ\) and
\(\sigma_\Omega/\Omega=10^{-7}\), the combined uncertainty is
\(1.727\times10^{-3}\) degrees per hour, dominated by the latitude term.

---

## 9. Measured performance

Measured on the project VM (Linux gVisor, Python 3.12.3, NumPy 2.5.5,
SciPy 1.18.1) with `scripts/benchmark_performance.py`. Timings include the
simulation call and diagnostic arrays; they vary with hardware and load.

| Model | Method | Duration | Samples | RHS calls | Steps | Wall time | Relative energy drift |
|---|---|---:|---:|---:|---:|---:|---:|
| Linear | Analytic | 1 h | 36,001 | 0 | 0 | 0.016 s | \(6.97\times10^{-16}\) |
| Linear | DOP853, rtol \(10^{-10}\) | 1 h | 36,001 | 160,892 | 10,726 | 3.43 s | \(8.63\times10^{-9}\) |
| Linear | RK45, rtol \(10^{-9}\) | 1 h | 36,001 | 383,768 | 63,961 | 7.46 s | \(1.25\times10^{-6}\) |
| Linear | RK4, \(h=0.02\) s | 1 h | 36,001 | 772,352 | 193,088 | 5.46 s | \(1.18\times10^{-7}\) |
| Nonlinear | DOP853, rtol \(10^{-10}\) | 1 h | 36,001 | 235,382 | 13,700 | 4.66 s | \(1.22\times10^{-9}\) |
| Nonlinear | RK45, rtol \(10^{-9}\) | 10 min | 12,001 | 62,408 | 10,401 | 1.55 s | \(2.35\times10^{-7}\) |
| Nonlinear | RK4, \(h=0.005\) s | 10 min | 12,001 | 506,368 | 126,592 | 5.57 s | \(2.09\times10^{-11}\) |

Observations:

- The analytic linear solver is effectively instantaneous and is used for
  parameter sweeps; it is also available in the Streamlit app when the linear
  model is selected.
- DOP853 is the most efficient adaptive method at tight tolerances. RK45 needs
  more than twice the RHS evaluations at the tolerances tested.
- Fixed-step RK4 with a small step is accurate but expensive for long runs. It
  is valuable for convergence studies and for users who require a fixed-step
  method.
- The nonlinear RHS is more expensive per call than the linear RHS, but DOP853
  still completes a one-hour run in a few seconds.
- Energy drift is not monotonic in cost: RK4 at \(h=0.005\) s has a very small
  drift over 10 minutes, while DOP853 at \(10^{-10}\) tolerance has a slightly
  larger drift over one hour. Both are far below the physical energy scale.

No GPU acceleration or parallel processing is used. The problem is small and
sequential in time; vectorising across independent parameter-sweep points would
be the natural parallel extension, but it is not needed for the current
workloads.

---

## 10. Reproducibility and floating point

- All algorithms are deterministic; no random numbers are used.
- The same inputs and library versions produce bit-identical trajectories on
  the same platform.
- Double precision (IEEE 754 binary64) is used throughout.
- Constraint projection and energy diagnostics are computed in double precision;
  the reported \(10^{-15}\) m constraint error is at the roundoff level for
  \(L=10\) m.
- Timings and platform metadata are recorded in validation artifacts but do not
  affect pass/fail decisions.

---

## 11. References

1. E. Hairer, S. P. Nørsett, and G. Wanner, *Solving Ordinary Differential
   Equations I: Nonstiff Problems*, 2nd ed., Springer, 1993.
2. J. R. Dormand and P. J. Prince, "A family of embedded Runge–Kutta formulae,"
   *Journal of Computational and Applied Mathematics* **6**, 19–26 (1980).
3. SciPy documentation, `scipy.integrate.solve_ivp`,
   <https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html>.
4. SciPy documentation, `scipy.special.ellipk`,
   <https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.ellipk.html>.
5. W. H. Press et al., *Numerical Recipes*, 3rd ed., Cambridge University Press,
   2007 (FFT peak interpolation, root finding, moving averages).
