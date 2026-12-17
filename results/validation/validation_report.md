# Validation report

**Summary:** 13 of 13 benchmarks passed (100.0%).

## Provenance

- **generated_utc:** 2026-12-16T15:04:36+00:00
- **package_version:** 1.0.0
- **python:** 3.12.3
- **platform:** Linux-4.19.0-gvisor-x86_64-with-glibc2.39
- **numpy:** 2.5.5
- **scipy:** 1.18.1
- **pandas:** 3.1.2
- **duration_s:** 18.49
- **model_defaults:** {'latitude_deg': 48.8566, 'length_m': 10.0, 'gravity_m_s2': 9.80665, 'earth_rotation_rate_rad_s': 7.292115857915991e-05, 'amplitude_deg': 1.0}

## Benchmark results

| # | Benchmark | Category | Expected | Measured | Error | Tolerance | Status |
|---:|---|---|---|---|---|---|---|
| 1 | Linear model vs closed-form solution (30 min) | Analytical | 0 (closed-form state) | max rel. position 1.806e-10, rel. velocity 1.806e-10 | 1.806e-10 (position) | < 1.000e-09 relative | PASS |
| 2 | RK4 global error convergence order | Numerical convergence | 4.0 | 3.9996 | 3.590e-04 | \|order - 4\| < 0.05 | PASS |
| 3 | Energy conservation, linear model (RK4, h=0.02 s, 10 min) | Physical consistency | 0 | 1.889e-08 relative drift | 1.889e-08 | < 1.000e-07 relative to initial oscillation energy | PASS |
| 4 | Nonlinear precession rate vs -Omega sin(latitude) (1 h) | Analytical | -5.491438922e-05 rad s^-1 (-11.32691 deg h^-1) | -5.490812419e-05 rad s^-1 (-11.32561 deg h^-1) | 1.141e-04 relative | < 2.000e-03 relative; R^2 > 0.999 | PASS |
| 5 | Energy conservation, nonlinear model (DOP853, 1 h) | Physical consistency | 0 | 1.220e-09 relative drift | 1.220e-09 | < 1.000e-08 relative to initial oscillation energy | PASS |
| 6 | Length constraint after projection (1 h) | Physical consistency | 0 | 3.553e-15 m | 3.553e-15 | < 1.000e-12 m | PASS |
| 7 | Nonlinear model approaches linear model at 1 deg (10 min) | Model consistency | 0 as amplitude -> 0 | 1.127e-02 relative to release displacement | 1.127e-02 | < 0.02 (2%) | PASS |
| 8 | Length constraint without projection (DOP853, 10 min) | Physical consistency | 0 | 1.814e-12 m | 1.814e-12 | < 1.000e-08 m | PASS |
| 9 | Nonlinear planar period vs elliptic integral (20 deg) | Analytical | 2.021796497202 s | 2.021796497202 s | 7.776e-14 relative | < 1.000e-08 relative | PASS |
| 10 | Zero precession at the equator (linear, 30 min) | Symmetry | 0 rad s^-1 | 0.000e+00 rad s^-1 | 0.000e+00 rad s^-1 (absolute) | < 1e-10 rad s^-1 | PASS |
| 11 | Precession-rate latitude sweep (linear, 6 latitudes) | Symmetry | -Omega sin(latitude) at every latitude | maximum relative error 6.029e-07 | 6.029e-07 (maximum over sweep) | < 1.000e-03 relative | PASS |
| 12 | Nonlinear RK4 vs DOP853 trajectory agreement (5 min) | Solver comparison | 0 as h -> 0 (DOP853 is the independent reference) | 1.232e-09 relative to release displacement | 1.232e-09 | < 1.000e-05 relative | PASS |
| 13 | Precession period at the pole equals one sidereal day | Formula / units | 86164.0905 s (sidereal day) | 86164.0905 s | 0.000e+00 | < 1.000e-12 relative | PASS |

## Notes

- **Linear model vs closed-form solution (30 min):** DOP853, rtol=1e-12, atol=1e-14. The closed-form solution uses the exact linear eigenfrequency sqrt(omega_0^2 + Omega_z^2).
- **RK4 global error convergence order:** Normalised full-state error (position and velocity, with velocity scaled by the linear mode frequency) versus the closed-form linear solution at t=400 s for h = 0.2, 0.1, 0.05, 0.025 s. Using all four state components avoids accidental cancellation of the phase error in one coordinate. A log-log least-squares fit gives the order.
- **Energy conservation, linear model (RK4, h=0.02 s, 10 min):** The Coriolis term does no work, so kinetic plus spring energy is conserved.
- **Nonlinear precession rate vs -Omega sin(latitude) (1 h):** Amplitude 1 deg, L=10 m, Paris latitude. The remaining offset is the physical finite-amplitude correction of the nonlinear spherical pendulum (order theta_0^2) plus a small fit-window effect.
- **Energy conservation, nonlinear model (DOP853, 1 h):** Energy is kinetic plus gravitational potential. Coriolis and constraint forces do no work; the optional centrifugal tidal term is off.
- **Length constraint after projection (1 h):** Saved nonlinear states are projected onto |r| = L and r.v = 0. The unprojected solver drift is measured separately.
- **Nonlinear model approaches linear model at 1 deg (10 min):** The 1 deg nonlinear trajectory is compared with the closed-form linear trajectory at the same saved times. The difference is dominated by the physical amplitude-dependent frequency shift -theta_0^2/16 and precession correction.
- **Length constraint without projection (DOP853, 10 min):** The equations of motion are integrated directly; no projection is applied. This measures the intrinsic drift of the DOP853 solution on the constraint manifold.
- **Nonlinear planar period vs elliptic integral (20 deg):** With Omega=0 and motion released from rest in a vertical plane, the spherical model reduces exactly to the planar pendulum. The reference period is 4 sqrt(L/g) K(sin^2(theta_0/2)), evaluated by SciPy's ellipk. Mean of 28 periods; spacing of period estimates 7.83e-11 s.
- **Zero precession at the equator (linear, 30 min):** At latitude 0, Omega_z = Omega sin(0) = 0 and the linear horizontal equations decouple.
- **Precession-rate latitude sweep (linear, 6 latitudes):** DOP853 at 30 min per latitude, 0.2 s samples. The fit returns the sign automatically: clockwise in the north, counter-clockwise in the south.
- **Nonlinear RK4 vs DOP853 trajectory agreement (5 min):** RK4 with h=0.005 s and projection after every substep is compared with DOP853 at rtol=1e-11. The two solvers use unrelated error estimators.
- **Precession period at the pole equals one sidereal day:** Exact consistency check of the parameter layer: at phi=90 deg, 2*pi/(Omega sin phi) = 2*pi/Omega = sidereal day 86164.0905 s. The solar day (86400 s) is not the rotation period used here.
