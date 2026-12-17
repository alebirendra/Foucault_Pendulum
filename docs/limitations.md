# Limitations and Future Improvements

This document lists the known physical, numerical, validation, and software
limitations of the project. It is intended to prevent over-interpretation of
the results and to guide future work.

---

## 1. Physical model limitations

### 1.1 Idealised pendulum

- **No damping or driving.** Air drag, pivot friction, internal wire losses, and
  eddy-current damping are absent. Real Foucault pendulums need a drive (for
  example an electromagnet) to maintain amplitude, and the drive can perturb
  precession. Simulated oscillations persist forever.
- **Rigid, massless support.** The suspension point is fixed in the Earth-fixed
  frame. Real supports can tilt, translate, or flex; support motion can excite
  parametric resonance and contaminate precession measurements.
- **Point mass and massless string.** Bob rotation, finite bob size, string
  stretching, and torsional modes are not modelled.
- **Taut string only.** The constraint is \(|\mathbf r|=L\). If the computed
  tension becomes non-positive, the code warns and continues with a rigid-rod
  constraint, which is not physically valid for a string. The parameter class
  restricts the release amplitude to \((0,90^\circ]\), but with Earth rotation
  the tension near the \(90^\circ\) boundary can be marginally negative for some
  azimuths; users should check the warning and tension diagnostics.
- **Uniform gravity.** True gravity is treated as constant over the pendulum
  length. The gravity gradient is a tidal term of relative order
  \(L/R_\oplus\sim10^{-6}\) for \(L=10\) m and is neglected.
- **No Earth oblateness or geodetic detail.** The local vertical and the
  components of \(\boldsymbol{\Omega}\) are computed for a spherical Earth using
  the supplied latitude. Real geodetic latitude, deflection of the vertical,
  and altitude corrections are not modelled. The difference is small for
  demonstration purposes but matters for precision latitude measurement.
- **Constant Earth rotation vector.** Nutation, precession of the equinoxes,
  polar motion, and length-of-day variations are absent. The rotation rate is
  the mean sidereal value.
- **No tides or seismic noise.** Lunar/solar tidal forces and ground motion are
  absent.
- **No relativistic effects.** They are negligible for a laboratory pendulum.

### 1.2 Linear model

- Valid only for small angles. The code warns above \(5^\circ\); quantitative
  use at larger angles requires the nonlinear model.
- Neglects vertical motion, tension variation, and the displacement-dependent
  centrifugal term.
- Precession rate is independent of length, mass, gravity, and amplitude. This
  is a property of the model, not of a real finite-amplitude pendulum.
- The linear eigenfrequency is \(\sqrt{\omega_0^2+\Omega_z^2}\), not exactly
  \(\sqrt{g/L}\); the package keeps the exact linear value.

### 1.3 Nonlinear model

- The optional centrifugal displacement term is off by default. It is a
  \(5\times10^{-9}g\) effect for \(L=10\) m; enabling it is mostly of academic
  interest.
- The model does not include the spatial variation of true gravity, Earth
  oblateness, or support motion.
- The finite-amplitude precession correction is computed by the nonlinear
  equations but is not validated against a higher-order analytic series; it is
  only compared with the linear law at \(1^\circ\).
- The model does not simulate string slack dynamics. When tension becomes
  non-positive, the warning tells the user that the trajectory is no longer a
  string trajectory, but the integration continues as a rigid rod.

---

## 2. Numerical limitations

- **Finite precision.** Double precision gives about 15–16 significant digits.
  Constraint errors at the \(10^{-15}\) m level are roundoff, not physical
  accuracy. Long integrations accumulate phase error.
- **Tolerance-dependent energy drift.** Adaptive solvers are not symplectic.
  Energy drift depends on `rtol`, `atol`, and duration. The validation suite
  reports drift for specific settings; users should check drift for their own
  settings, especially for multi-day runs.
- **Projection changes saved states.** For the nonlinear model, saved states are
  projected onto the constraint manifold. This removes constraint drift but
  slightly modifies the solver output. The raw solver drift is measured
  separately in validation.
- **Fixed-step RK4 cost.** RK4 at small step sizes is accurate but expensive for
  long runs. The default `fixed_step_s=0.02` is chosen for accuracy; users who
  need speed should use DOP853.
- **Adaptive step sequence.** DOP853 and RK45 choose steps based on tolerances
  and error estimates. Results can differ slightly between SciPy versions or
  platforms, although physical conclusions are stable.
- **Precession estimator assumptions.**
  - Requires a uniformly sampled time grid.
  - Requires a non-circular horizontal orbit; for a circle the major axis is
    undefined and the quality metric drops.
  - Uses a moving average over two pendulum periods; records shorter than a few
    periods cannot be analysed reliably.
  - Trims half a window at each end and discards an additional fraction at the
    start; very short records may leave fewer than 20 fit samples and raise
    `AnalysisError`.
  - The orientation is defined modulo \(\pi\); unwrapping assumes the
    precession per sample is much smaller than \(\pi/2\). This is true for
    Earth-rate precession and normal sampling, but not for artificially huge
    rotation rates or very coarse sampling.
- **Frequency estimator.** FFT peak interpolation is accurate for clean
  oscillations but has finite resolution and can be biased by strong amplitude
  modulation, multiple close frequencies, or very short records. The cubic
  zero-crossing period estimator is intended for single-coordinate planar
  oscillations.
- **No parallel or GPU acceleration.** The engine is sequential in time. The
  workloads are small enough that CPU execution is adequate; parameter sweeps
  are currently sequential.
- **No automatic stiffness detection.** The explicit solvers are appropriate
  for the pendulum parameters in this project. Extremely short lengths, huge
  gravity, or artificially huge rotation rates could require smaller steps or
  different methods.

---

## 3. Validation limitations

- **No experimental dataset.** Validation is against analytical solutions,
  conservation laws, symmetry, and solver agreement. It does not compare with a
  particular laboratory Foucault pendulum.
- **Finite-amplitude precession.** The nonlinear precession rate at \(1^\circ\)
  differs from the linear law by \(1.14\times10^{-4}\) relative. This is
  consistent with a physical finite-amplitude effect, but the package does not
  derive or validate the next-order analytic coefficient.
- **Nonlinear convergence order.** The suite verifies RK4 order 4 on the linear
  model and RK4–DOP853 agreement on the nonlinear model. It does not measure a
  separate convergence order for the projected nonlinear RK4 scheme.
- **Tension at extreme amplitudes.** The taut-string condition is checked by a
  warning, not by an event-driven stop or slack-string model. The \(90^\circ\)
  boundary with rotation is not exhaustively validated.
- **Long-time behaviour.** Validation runs are at most one hour. Multi-day
  integrations are possible but not benchmarked.
- **Platform dependence.** Numerical values are deterministic for fixed library
  versions, but last-bit differences can occur across BLAS/LAPACK, SciPy, or
  platform versions. Tolerances are chosen to be far above such differences.

---

## 4. Software and interface limitations

- **Streamlit app** is a single-page tool; it does not save projects or compare
  multiple runs side by side. Downloads are generated in memory and are limited
  by browser memory for very large trajectories.
- **Plotly 2-D trajectory** uses speed-coloured markers over a guide line
  because the installed Plotly version does not accept an array of colours for a
  2-D `Scattergl` line. The 3-D trajectory uses a true colour-array line.
- **3-D plots at small amplitude.** The box aspect follows physical coordinate
  ranges, so a \(1^\circ\) trajectory looks nearly flat. This is honest but not
  visually dramatic; use a larger amplitude (for example \(15^\circ\)) for 3-D
  demonstrations.
- **Notebooks** are executed with the package source on `sys.path`; they do not
  require installation, but they do require the dependencies in
  `requirements-dev.txt`.
- **No packaging for conda or standalone binaries.** Installation is via pip
  from the project directory.
- **No Sphinx/MkDocs site.** API documentation is provided as Markdown in
  `docs/api.md` plus docstrings in the source.

---

## 5. Possible future improvements

### Physics

1. Add linear and nonlinear damping, plus a simple parametric or magnetic drive.
2. Add a slack-string event and a transition to free-fall/projectile motion.
3. Model support tilt/compliance and parametric resonance.
4. Include Earth oblateness, geodetic latitude, and altitude dependence of
   gravity and rotation.
5. Add a multiple-scales derivation and validation of the finite-amplitude
   precession correction.
6. Add an inertial-frame formulation with a moving pivot to cross-check the
   rotating-frame approximation directly.
7. Add uncertainty from environmental perturbations and a Monte Carlo
   sensitivity study.

### Numerical

1. Implement a symplectic or variational constrained integrator (for example
   RATTLE) for very long energy-conserving runs.
2. Add a convergence study for the projected nonlinear RK4 scheme.
3. Add adaptive event detection for tension zero, turning points, and plane
   crossings.
4. Parallelise parameter sweeps across CPU cores.
5. Add optional single-precision or extended-precision experiments to quantify
   roundoff.

### Validation and software

1. Compare with an experimental Foucault pendulum dataset, including amplitude
   decay and drive effects.
2. Add property-based tests for parameter domains and invariants.
3. Add continuous integration configuration for multiple Python versions.
4. Add a multi-run comparison view and project save/load to the Streamlit app.
5. Add an animation export (GIF/MP4) showing stroboscopic swing-plane
   precession.
6. Add a documentation site generated from the Markdown and docstrings.

---

## 6. Responsible use

The package is suitable for teaching, method development, and quantitative
exploration of the idealised Foucault pendulum. For metrological claims about
Earth's rotation or latitude, the user must add the relevant environmental,
support, and Earth-model corrections and validate against experimental data.
