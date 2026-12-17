# Physics of the Foucault Pendulum

This document states the physical model, derives the governing equations,
defines every variable and unit, lists assumptions and limitations, and gives
the references used for the implementation and validation.

---

## 1. Phenomenon and importance

A Foucault pendulum is a long pendulum whose suspension point is fixed to the
Earth. In an inertial frame the swing plane tends to remain fixed in space. The
Earth rotates beneath it, so an observer on the ground sees the swing plane turn
slowly. The effect is a direct laboratory demonstration of Earth's rotation and
was first shown publicly by Léon Foucault in 1851.

The local precession rate is largest at the poles and vanishes at the equator.
It is proportional to the local vertical component of Earth's angular velocity.
The effect is small: at Paris latitude the plane turns about \(11.3^\circ\) per
hour, so a full turn takes about 31.8 hours. At the pole the period is one
sidereal day, 23 h 56 min 4.1 s.

The phenomenon is important for:

- demonstrating non-inertial frames and the Coriolis force;
- measuring latitude or Earth's rotation from a mechanical experiment;
- testing numerical integrators on a stiff-scale-separated problem (fast swing,
  slow precession);
- teaching the difference between sidereal and solar rotation periods.

---

## 2. Coordinates, units, and Earth's rotation vector

The Earth-fixed local frame is east-north-up (ENU):

| Symbol | Direction | Unit |
|---|---|---|
| \(x\) | east | m |
| \(y\) | north | m |
| \(z\) | up (local vertical) | m |

The origin is the suspension point. The bob position relative to the pivot is
\(\mathbf r=(x,y,z)\). The geographic latitude \(\phi\) is positive north and
lies in \([-90^\circ,90^\circ]\).

Earth rotates with angular speed \(\Omega\) about its axis. In the local ENU
frame the angular velocity vector is

\[
\boldsymbol{\Omega}
=\Omega\,(0,\ \cos\phi,\ \sin\phi).
\]

Its local vertical component is

\[
\Omega_z=\boldsymbol{\Omega}\cdot\hat{\mathbf z}=\Omega\sin\phi.
\]

The default rotation rate is the sidereal rate

\[
\Omega=\frac{2\pi}{T_{\rm sid}},\qquad
T_{\rm sid}=86164.0905\ {\rm s},\qquad
\Omega=7.2921158579\times10^{-5}\ {\rm rad\,s^{-1}}.
\]

The solar day (86400 s) is not the rotation period relative to the stars and is
not used. The difference is about 0.27%.

Other symbols:

| Symbol | Meaning | SI unit |
|---|---|---|
| \(L\) | pendulum length, pivot to bob centre | m |
| \(m\) | bob mass | kg |
| \(g\) | local effective gravitational acceleration | m s\(^{-2}\) |
| \(\theta_0\) | initial angular amplitude from downward vertical | rad (input in deg) |
| \(\alpha_0\) | initial azimuth from east toward north | rad (input in deg) |
| \(\omega_0=\sqrt{g/L}\) | small-angle pendulum frequency | rad s\(^{-1}\) |
| \(\omega_1=\sqrt{\omega_0^2+\Omega_z^2}\) | linear eigenfrequency | rad s\(^{-1}\) |
| \(\alpha(t)\) | swing-plane orientation, CCW from east | rad |
| \(\lambda\) | Lagrange multiplier (constraint force per unit mass per length) | s\(^{-2}\) |
| \(\mathbf T\) | string tension force on the bob | N |
| \(T=|\mathbf T|\) | tension magnitude | N |
| \(E\) | total mechanical energy | J |

Sign convention for precession: \(\alpha\) is measured counter-clockwise from
east toward north when viewed from above. Therefore

\[
\dot\alpha=-\Omega\sin\phi.
\]

Northern-hemisphere precession is clockwise and negative; southern-hemisphere
precession is counter-clockwise and positive.

---

## 3. Rotating-frame equation of motion

Let \(\mathbf R_0(t)\) be the inertial position of the suspension point and
\(\mathbf r(t)\) the bob position relative to the pivot. The inertial bob
position is

\[
\mathbf R_I(t)=\mathbf R_0(t)+\mathbf r(t).
\]

For a vector expressed in a frame rotating with constant angular velocity
\(\boldsymbol{\Omega}\),

\[
\left(\frac{d\mathbf A}{dt}\right)_I
=\left(\frac{d\mathbf A}{dt}\right)_{\rm rot}
+\boldsymbol{\Omega}\times\mathbf A.
\]

Applying this twice gives

\[
\ddot{\mathbf R}_I
=\ddot{\mathbf R}_0
+\ddot{\mathbf r}
+2\boldsymbol{\Omega}\times\dot{\mathbf r}
+\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r).
\]

The suspension point is fixed in the rotating frame, so its inertial
acceleration is the centripetal acceleration of the surface point:

\[
\ddot{\mathbf R}_0
=\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf R_0).
\]

Newton's second law in the inertial frame is

\[
m\ddot{\mathbf R}_I
=m\mathbf g_{\rm true}(\mathbf R_I)+\mathbf T.
\]

Substituting and rearranging:

\[
\ddot{\mathbf r}
=\mathbf g_{\rm true}(\mathbf R_0+\mathbf r)
+\frac{\mathbf T}{m}
-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf R_0)
-2\boldsymbol{\Omega}\times\dot{\mathbf r}
-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r).
\]

Define the local effective gravity at the suspension point:

\[
\mathbf g_{\rm eff}
=\mathbf g_{\rm true}(\mathbf R_0)
-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf R_0).
\]

It points along the local plumb line (downward), with magnitude \(g\). The
spatial variation of true gravity across the small pendulum length is a tidal
term of relative order \(L/R_\oplus\sim10^{-6}\) for \(L=10\) m and is
neglected. Then

\[
\boxed{
\ddot{\mathbf r}
=\mathbf g_{\rm eff}
-2\boldsymbol{\Omega}\times\dot{\mathbf r}
-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)
+\frac{\mathbf T}{m}
}
\]

with \(\mathbf g_{\rm eff}=(0,0,-g)\) in ENU coordinates.

The three terms on the right are:

1. **Effective gravity** \(m\mathbf g_{\rm eff}\): true gravity plus the uniform
   centrifugal acceleration at the surface, already absorbed into \(g\).
2. **Coriolis force** \(-2m\boldsymbol{\Omega}\times\dot{\mathbf r}\): acts
   perpendicular to the velocity; it does no work.
3. **Centrifugal displacement term**
   \(-m\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)\): the
   small change in centrifugal acceleration across the pendulum length. It is
   optional in the nonlinear model and omitted in the linear model.

### 3.1 Assumptions in this derivation

- Earth rotates at constant angular velocity; precession and nutation of the
  rotation axis are neglected.
- The suspension point is fixed to the rotating Earth; the support is rigid.
- The Earth is treated as locally spherical for the direction of the vertical
  and for \(\boldsymbol{\Omega}\) in the ENU frame. Real geodetic latitude and
  deflection of the vertical change the effective angle by a small amount; the
  model uses the supplied latitude as the angle between the local vertical and
  the equatorial plane.
- The gravitational field is uniform over the pendulum length.
- The bob is a point mass and the suspension is massless.
- No air drag, pivot friction, driving, or suspension compliance.
- The string is taut; see Section 5 for the tension condition.

---

## 4. Linear tangent-plane model

### 4.1 Small-angle reduction

For small horizontal displacement, write the bob position as

\[
\mathbf r=(x,\ y,\ z),\qquad
z=-L+\delta z,\qquad
\delta z\simeq\frac{x^2+y^2}{2L}.
\]

To leading order the vertical coordinate is constant, \(z\simeq-L\). The
constraint force is along the string. Its horizontal component is

\[
\frac{\mathbf T_{\rm horiz}}{m}
\simeq-\frac{T}{mL}(x,y)
\simeq-\frac{g}{L}(x,y)
=-\omega_0^2(x,y),
\]

where \(T\simeq mg\) at leading order. The horizontal components of the
Coriolis acceleration are

\[
\left[-2\boldsymbol{\Omega}\times\dot{\mathbf r}\right]_{\rm horiz}
=
\begin{pmatrix}
2\Omega_z\dot y\\
-2\Omega_z\dot x
\end{pmatrix}
+O(\Omega\cos\phi\,\dot z).
\]

The vertical velocity is \(O(\theta\dot\theta)\), so the term involving
\(\Omega\cos\phi\,\dot z\) is higher order in the small angle. The horizontal
centrifugal displacement term is \(O(\Omega^2L)\), smaller than the Coriolis
term by \(\Omega/\omega_0\sim7\times10^{-5}\), and is omitted in the linear
model.

The resulting equations are

\[
\boxed{
\ddot x=-\omega_0^2 x+2\Omega_z\dot y,\qquad
\ddot y=-\omega_0^2 y-2\Omega_z\dot x
}
\]

with \(\omega_0^2=g/L\) and \(\Omega_z=\Omega\sin\phi\).

### 4.2 Complex form and exact solution

Let \(z_c=x+iy\). Multiplying the second equation by \(i\) and adding gives

\[
\ddot z_c+2i\Omega_z\dot z_c+\omega_0^2 z_c=0.
\]

Substituting \(z_c\propto e^{rt}\) gives the characteristic equation

\[
r^2+2i\Omega_z r+\omega_0^2=0,
\]

with roots

\[
r_\pm=-i\Omega_z\pm i\omega_1,\qquad
\omega_1=\sqrt{\omega_0^2+\Omega_z^2}.
\]

The general solution is

\[
z_c(t)=e^{-i\Omega_z t}
\left[C e^{i\omega_1 t}+D e^{-i\omega_1 t}\right].
\]

For initial conditions \(z_c(0)=z_0\), \(\dot z_c(0)=v_0\),

\[
C=\frac{1}{2}\left(z_0+\frac{\Omega_z z_0-i v_0}{\omega_1}\right),
\qquad
D=\frac{1}{2}\left(z_0-\frac{\Omega_z z_0-i v_0}{\omega_1}\right).
\]

The package uses this closed form in
`foucault_pendulum.physics.linear_analytic_solution_from_state` and
`linear_analytic_state`.

For release from rest, \(v_0=0\) and
\(z_0=L\sin\theta_0\,e^{i\alpha_0}\). The bracket in the solution is a
superposition of two counter-rotating oscillations; its major axis is fixed in
the rotating factor's frame, while the common factor \(e^{-i\Omega_z t}\)
rotates the whole pattern clockwise at the rate \(\Omega_z\). The small
\(O(\Omega_z/\omega_1)\) ellipticity produces a tiny periodic wobble of the
instantaneous orientation but does not change the mean precession rate.

### 4.3 Precession law

\[
\boxed{
\dot\alpha=-\Omega\sin\phi,\qquad
T_{\rm prec}=\frac{2\pi}{\Omega|\sin\phi|}
}
\]

Consequences:

- North pole (\(\phi=+90^\circ\)): \(\dot\alpha=-\Omega\), clockwise, period one
  sidereal day.
- South pole (\(\phi=-90^\circ\)): \(\dot\alpha=+\Omega\), counter-clockwise,
  period one sidereal day.
- Equator (\(\phi=0\)): \(\dot\alpha=0\), no precession in the linear model.
- The linear precession rate is independent of \(L\), \(m\), \(g\), and
  \(\theta_0\).
- The linear eigenfrequency is \(\omega_1=\sqrt{\omega_0^2+\Omega_z^2}\), not
  exactly \(\omega_0\). The relative shift is
  \(\Omega_z^2/(2\omega_0^2)\sim3\times10^{-9}\) for a 10 m pendulum.

### 4.4 Energy of the linear model

\[
E_{\rm lin}
=\frac{1}{2}m\left(\dot x^2+\dot y^2\right)
+\frac{1}{2}m\omega_0^2\left(x^2+y^2\right).
\]

Differentiating along the equations of motion:

\[
\dot E_{\rm lin}
=m\omega_0^2(x\dot x+y\dot y)
+m\left(\dot x\ddot x+\dot y\ddot y\right)=0,
\]

because the Coriolis terms cancel in pairs:
\(\dot x(2\Omega_z\dot y)+\dot y(-2\Omega_z\dot x)=0\). Energy is exactly
conserved in the linear model.

### 4.5 Initial and boundary conditions

- Initial position: \(x(0)=L\sin\theta_0\cos\alpha_0\),
  \(y(0)=L\sin\theta_0\sin\alpha_0\).
- Initial velocity: \(\dot x(0)=\dot y(0)=0\) (released from rest).
- No spatial boundary conditions: the model is a finite-dimensional initial
  value problem on the tangent plane.
- The linear model has no geometric constraint and no tension variable.

### 4.6 Validity

The linear model is quantitative for \(\theta_0\lesssim5^\circ\). At larger
angles it misses:

- the amplitude-dependent frequency shift
  \(\omega/\omega_0=1-\theta_0^2/16+O(\theta_0^4)\);
- finite-angle corrections to the precession rate;
- vertical motion and tension variation;
- the exact spherical geometry.

The code emits a `LargeAngleWarning` when the linear model is used above
\(5^\circ\).

---

## 5. Nonlinear spherical pendulum model

### 5.1 Constraint and Lagrange multiplier

The bob is constrained to a sphere of radius \(L\):

\[
|\mathbf r|^2=L^2.
\]

The constraint force is written as

\[
\frac{\mathbf T}{m}=-\lambda\mathbf r.
\]

For \(\lambda>0\) this force points toward the pivot and has magnitude
\(T=m\lambda L\), which is the string tension. The equation of motion is

\[
\ddot{\mathbf r}=\mathbf a_0-\lambda\mathbf r,
\]

where

\[
\mathbf a_0
=\mathbf g_{\rm eff}
-2\boldsymbol{\Omega}\times\dot{\mathbf r}
-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)
\]

contains all forces except the constraint. Differentiating \(|\mathbf r|^2=L^2\)
twice gives

\[
\mathbf r\cdot\dot{\mathbf r}=0,\qquad
\dot{\mathbf r}\cdot\dot{\mathbf r}
+\mathbf r\cdot\ddot{\mathbf r}=0.
\]

Substituting \(\ddot{\mathbf r}=\mathbf a_0-\lambda\mathbf r\):

\[
|\dot{\mathbf r}|^2+\mathbf r\cdot\mathbf a_0-\lambda L^2=0,
\]

so

\[
\boxed{
\lambda=\frac{|\dot{\mathbf r}|^2+\mathbf r\cdot\mathbf a_0}{L^2},
\qquad
\mathbf T=-m\lambda\mathbf r,\qquad
T=m\lambda L
}
\]

This is an index-1 differential-algebraic system reduced to an ordinary
differential equation on the tangent bundle of the sphere. The initial state
must satisfy \(|\mathbf r(0)|=L\) and \(\mathbf r(0)\cdot\dot{\mathbf r}(0)=0\).

### 5.2 Initial conditions

For release from rest at amplitude \(\theta_0\) and azimuth \(\alpha_0\):

\[
\mathbf r(0)=L
\begin{pmatrix}
\sin\theta_0\cos\alpha_0\\
\sin\theta_0\sin\alpha_0\\
-\cos\theta_0
\end{pmatrix},
\qquad
\dot{\mathbf r}(0)=\mathbf 0.
\]

The bob hangs below the pivot, so \(z<0\) near equilibrium.

### 5.3 Tension and taut-string condition

At the hanging equilibrium \(\mathbf r=(0,0,-L)\), \(\dot{\mathbf r}=0\),
\(\mathbf a_0=(0,0,-g)\), so

\[
\lambda=\frac{\mathbf r\cdot\mathbf a_0}{L^2}=\frac{g}{L},
\qquad
T=m\lambda L=mg.
\]

For small oscillations the tension oscillates about \(mg\). For \(\Omega=0\)
and release from rest at \(\theta_0\le90^\circ\), the tension is non-negative
along the ideal motion; it reaches zero at release only for
\(\theta_0=90^\circ\). With Earth rotation, small Coriolis and centrifugal
corrections can make the tension marginally negative near release at the
\(90^\circ\) boundary for some azimuths. The parameter class restricts
\(\theta_0\) to \((0,90^\circ]\) for a taut string.

If numerical or parameter choices produce \(T\le0\), the code issues a
`SlackStringWarning`. The trajectory then corresponds to a rigid massless rod
that can support compression, not a real string.

### 5.4 Energy and conservation

With the centrifugal displacement term included, define

\[
E=\frac{1}{2}m|\dot{\mathbf r}|^2
+m g z
-\frac{1}{2}m\left|\boldsymbol{\Omega}\times\mathbf r\right|^2.
\]

The last term is the centrifugal potential. Its negative gradient is
\(-m\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)\), the
centrifugal acceleration. If the centrifugal term is disabled, the last term is
omitted.

Differentiating along the equations of motion:

\[
\dot E
=m\dot{\mathbf r}\cdot\ddot{\mathbf r}
+m g\dot z
-m\dot{\mathbf r}\cdot
\left[\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)\right].
\]

Using \(\ddot{\mathbf r}=\mathbf a_0-\lambda\mathbf r\) and
\(\mathbf r\cdot\dot{\mathbf r}=0\):

- gravity and centrifugal terms cancel the potential derivatives;
- the Coriolis term vanishes because
  \(\dot{\mathbf r}\cdot(\boldsymbol{\Omega}\times\dot{\mathbf r})=0\);
- the constraint term vanishes because
  \(\dot{\mathbf r}\cdot\mathbf r=0\).

Therefore

\[
\boxed{\dot E=0}
\]

for the ideal nonlinear model. This is checked numerically in the validation
suite.

The code reports energy in excess of the hanging equilibrium:

\[
E_{\rm excess}=E-E_{\rm ref},
\qquad
E_{\rm ref}=E\big|_{\mathbf r=(0,0,-L),\,\dot{\mathbf r}=0}.
\]

Relative energy drift is defined as

\[
\delta_E=\frac{\max_t|E(t)-E(0)|}{|E_{\rm excess}(0)|}.
\]

### 5.5 Optional centrifugal tidal term

The displacement-dependent centrifugal acceleration is

\[
-\boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf r)
=\Omega^2\mathbf r-\boldsymbol{\Omega}(\boldsymbol{\Omega}\cdot\mathbf r).
\]

For \(L=10\) m its magnitude is at most
\(\Omega^2L\approx5.3\times10^{-8}\) m s\(^{-2}\), about \(5\times10^{-9}g\).
It is included only when `include_centrifugal=True`; the default is `False`.
The linear model never includes it.

### 5.6 Exact planar reduction and elliptic-integral period

Set \(\boldsymbol{\Omega}=0\), release from rest in the vertical plane
\(y=0\), and let \(\theta\) be the angle from the downward vertical. Then
\(x=L\sin\theta\), \(z=-L\cos\theta\), and the nonlinear model reduces to

\[
\ddot\theta+\frac{g}{L}\sin\theta=0,
\qquad
E=\frac{1}{2}mL^2\dot\theta^2+mgL(1-\cos\theta).
\]

The exact period for amplitude \(\theta_0\) is

\[
\boxed{
T=4\sqrt{\frac{L}{g}}\,
K\!\left(\sin^2\frac{\theta_0}{2}\right)
}
\]

where \(K(m)=\int_0^{\pi/2}(1-m\sin^2 u)^{-1/2}\,du\) is the complete elliptic
integral of the first kind. The package evaluates it with
`scipy.special.ellipk`. The small-angle expansion is

\[
T=T_0\left(1+\frac{\theta_0^2}{16}
+\frac{11\theta_0^4}{3072}+O(\theta_0^6)\right),
\qquad T_0=2\pi\sqrt{\frac{L}{g}}.
\]

This exact reduction is the reference for the nonlinear period benchmark.

---

## 6. Measuring precession from a trajectory

For horizontal motion \(x(t),y(t)\), define instantaneous Stokes-like
quadratic averages over a moving window of width \(\Delta t\):

\[
Q(t)=\langle x^2-y^2\rangle_{\Delta t},\qquad
U(t)=2\langle xy\rangle_{\Delta t},\qquad
I(t)=\langle x^2+y^2\rangle_{\Delta t}.
\]

For a linear oscillation along a line at angle \(\alpha\),

\[
x=A\cos(\omega t)\cos\alpha,\qquad
y=A\cos(\omega t)\sin\alpha,
\]

so \(Q=\frac{A^2}{2}\cos2\alpha\),
\(U=\frac{A^2}{2}\sin2\alpha\), and

\[
\alpha(t)=\frac{1}{2}\operatorname{atan2}(U,Q)
\]

is the line orientation, defined modulo \(\pi\). A moving average over two
pendulum periods suppresses the fast \(2\omega\) terms. The orientation is
unwrapped modulo \(\pi\), and a linear least-squares fit gives the precession
rate. The fit quality is reported as \(R^2\), and

\[
q(t)=\frac{\sqrt{Q^2+U^2}}{I}
\]

measures how line-like the orbit is. For a circular orbit \(Q=U=0\) and the
major-axis orientation is undefined; the estimator then reports low quality.

The analysis trims half a moving-average window at each end and discards an
additional fraction (default 10%) at the start of the usable record to avoid
start-up transients. Details are in `docs/numerical_methods.md`.

---

## 7. Comparison of models and approaches

| Approach | Equations | Strengths | Limitations | When appropriate |
|---|---|---|---|---|
| Closed-form linear | 2-D complex ODE | Exact, instantaneous, analytic precession law | Small angle, no tension/3-D | Theory, quick sweeps, reference solutions |
| Linear numerical | 2-D ODE | Tests integrators, fast | Same physical limits as closed form | Solver verification, teaching |
| Nonlinear spherical (this package) | 3-D constrained ODE | Exact geometry, tension, finite amplitude, 3-D orbit | No damping/driving, point mass, rigid support | Quantitative finite-amplitude work, diagnostics |
| Averaged / multiple-scales | Slow-envelope equations | Explains finite-amplitude precession corrections analytically | More derivation, restricted to small \(\Omega/\omega_0\) | Perturbation theory, long-time scaling |
| Full Earth-system model | Inertial N-body + elastic Earth | Tides, ellipticity, seismic noise, real support | Far beyond a pendulum demonstration; many unknown parameters | Metrology, geophysics |

The package implements the first three rows: closed-form linear, linear
numerical, and nonlinear spherical. It does not implement an averaged
finite-amplitude precession formula or a full Earth-system model.

---

## 8. Reference solutions and benchmarks

The implementation is validated against:

1. **Closed-form linear solution** for arbitrary initial position and velocity
   (Section 4.2).
2. **Exact planar pendulum period** from the complete elliptic integral
   (Section 5.6).
3. **Analytical precession law** \(\dot\alpha=-\Omega\sin\phi\) and period
   \(2\pi/(\Omega|\sin\phi|)\).
4. **Sidereal-day pole period** \(T_{\rm prec}(90^\circ)=86164.0905\) s.
5. **Energy conservation** for linear and nonlinear models.
6. **Length constraint** \(|\mathbf r|=L\) and tangency
   \(\mathbf r\cdot\dot{\mathbf r}=0\).
7. **Equator symmetry**: zero linear precession at \(\phi=0\).
8. **Hemisphere symmetry**: equal and opposite precession at \(\pm\phi\).
9. **RK4 convergence order 4** and agreement between RK4 and DOP853.
10. **Small-angle limit**: nonlinear trajectory approaches the linear one as
    \(\theta_0\to0\).

Measured results and tolerances are in `docs/validation.md`. No experimental
dataset is bundled; the validation is against mathematics and conservation
laws, not against a specific laboratory apparatus.

---

## 9. Assumptions and limitations summary

| Assumption | Consequence if violated |
|---|---|
| Rigid, massless support; fixed pivot in Earth frame | Support motion, tilt, and compliance can dominate long-time precession |
| Point mass; no rotational inertia | Finite bob size and torsion modes are absent |
| Uniform effective gravity over \(L\) | Gravity gradient is negligible for ordinary pendulums |
| Constant Earth rotation vector | Nutation, precession of the equinoxes, and length-of-day changes are absent |
| No air drag or friction | Real amplitude decays; a drive is needed for long demonstrations |
| Taut string | If tension becomes non-positive, the string goes slack and the rigid-constraint model is invalid |
| Small angle in linear model | Linear model is not quantitative above about \(5^\circ\) |
| Local flat tangent plane in linear model | Curvature and vertical motion are absent |
| Spherical Earth for ENU \(\boldsymbol{\Omega}\) | Geodetic/ellipsoidal corrections are not modelled |
| No tides or seismic noise | Environmental perturbations are absent |
| Classical mechanics | Relativistic corrections are negligible for this system |

---

## 10. References

1. L. Foucault, "Démonstration expérimentale du mouvement de la Terre par le
   pendule," *Comptes Rendus de l'Académie des Sciences* **32**, 135–138 (1851).
2. R. Fitzpatrick, *Classical Mechanics: An Introductory Course*, online notes,
   "Foucault Pendulum,"
   <https://farside.ph.utexas.edu/teaching/336k/Newtonhtml/node59.html>.
3. University of Warwick, "A Description of the Motion of a Foucault Pendulum,"
   derivation notes,
   <https://warwick.ac.uk/fac/sci/physics/intranet/pendulum/derivation/fouc-pend.pdf>.
4. J. Wolfe, "The Foucault pendulum — the physics (and maths) involved,"
   University of New South Wales,
   <https://newt.phys.unsw.edu.au/~jw/pendulumdetails.html>.
5. Encyclopaedia Britannica, "Foucault pendulum,"
   <https://www.britannica.com/science/Foucault-pendulum>.
6. L. D. Landau and E. M. Lifshitz, *Mechanics*, 3rd ed., Pergamon, 1976
   (non-inertial frames and the Coriolis force).
7. J. B. Marion and S. T. Thornton, *Classical Dynamics of Particles and
   Systems*, 5th ed., Brooks/Cole, 2004 (rotating frames and small oscillations).
8. D. Morin, *Introduction to Classical Mechanics*, Cambridge University Press,
   2008 (rotating frames, pendulum dynamics).
9. E. Hairer, S. P. Nørsett, and G. Wanner, *Solving Ordinary Differential
   Equations I: Nonstiff Problems*, 2nd ed., Springer, 1993 (Runge–Kutta methods,
   DOP853).
10. J. R. Dormand and P. J. Prince, "A family of embedded Runge–Kutta formulae,"
    *Journal of Computational and Applied Mathematics* **6**, 19–26 (1980).
11. NIST Digital Library of Mathematical Functions, §19.2, "Definitions and
    Basic Properties" (complete elliptic integrals),
    <https://dlmf.nist.gov/19.2>.
12. International Earth Rotation and Reference Systems Service (IERS),
    *IERS Conventions*, for Earth rotation and reference-frame definitions,
    <https://www.iers.org/IERS/EN/Publications/TechnicalNotes/technicalNotes.html>.
