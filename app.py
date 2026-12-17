"""Interactive Streamlit interface for the Foucault pendulum laboratory.

Run from the project root with::

    streamlit run app.py

The interface only collects parameters, calls the independent engine in
``foucault_pendulum``, and presents computed results.  It contains no physics
or numerical code of its own.
"""

from __future__ import annotations

import json
import math
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

from foucault_pendulum import (
    AnalysisError,
    FoucaultPendulumError,
    PendulumParameters,
    SimulationConfig,
    TrajectoryAnalysis,
    analyze_simulation,
    run_simulation,
)
from foucault_pendulum import visualization as vis
from foucault_pendulum.simulation import SimulationResult

st.set_page_config(
    page_title="Foucault Pendulum Laboratory",
    page_icon=":material/public:",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_LABELS = {
    "Nonlinear spherical (3D)": "nonlinear",
    "Linear Coriolis (2D)": "linear",
}
METHOD_LABELS = {
    "DOP853 (adaptive, 8th order)": "dop853",
    "RK4 (fixed step)": "rk4",
    "RK45 (adaptive, 5th order)": "rk45",
    "Analytic (linear model only)": "analytic",
}
TOLERANCE_LABELS = {
    "Standard (rtol = 1e-8)": (1e-8, 1e-10),
    "High (rtol = 1e-10)": (1e-10, 1e-12),
    "Very high (rtol = 1e-12)": (1e-12, 1e-14),
}


@st.cache_data(show_spinner=False, max_entries=8)
def cached_simulation(payload: dict[str, Any]) -> tuple[SimulationResult, TrajectoryAnalysis | str]:
    """Run the engine and analysis for one immutable parameter payload."""
    parameters = PendulumParameters(**payload["parameters"])
    config = SimulationConfig(**payload["config"])
    result = run_simulation(parameters=parameters, config=config, model=payload["model"])
    try:
        analysis: TrajectoryAnalysis | str = analyze_simulation(result)
    except AnalysisError as error:
        analysis = str(error)
    return result, analysis


def default_payload() -> dict[str, Any]:
    return {
        "model": "nonlinear",
        "parameters": {
            "latitude_deg": 48.8566,
            "length_m": 10.0,
            "amplitude_deg": 1.0,
            "azimuth_deg": 0.0,
            "mass_kg": 1.0,
            "gravity_m_s2": 9.80665,
            "include_centrifugal": False,
        },
        "config": {
            "duration_s": 3600.0,
            "sample_dt_s": 0.1,
            "method": "dop853",
            "fixed_step_s": 0.02,
            "rtol": 1e-10,
            "atol": 1e-12,
            "project_constraints": True,
        },
    }


def sidebar_controls() -> dict[str, Any] | None:
    """Render the parameter form; return a new payload when submitted."""
    with st.sidebar:
        st.markdown("## Simulation controls")
        st.caption("Coordinates: x east, y north, z up. Latitude is positive north.")
        with st.form("simulation_form"):
            model_label = st.selectbox("Dynamical model", list(MODEL_LABELS), index=0)
            method_label = st.selectbox("Time integrator", list(METHOD_LABELS), index=0)

            st.markdown("**Geometry and location**")
            latitude_deg = st.number_input(
                "Latitude (deg, north positive)",
                min_value=-90.0,
                max_value=90.0,
                value=48.8566,
                step=0.0001,
                format="%.4f",
            )
            length_m = st.number_input(
                "Pendulum length L (m)", min_value=0.5, max_value=200.0, value=10.0, step=0.5
            )
            amplitude_deg = st.number_input(
                "Initial amplitude (deg)",
                min_value=0.1,
                max_value=45.0,
                value=1.0,
                step=0.1,
                help="The bob is released from rest. The linear model is accurate only below about 5 degrees.",
            )
            azimuth_deg = st.slider(
                "Initial azimuth (deg, from east toward north)",
                min_value=0.0,
                max_value=180.0,
                value=0.0,
                step=5.0,
            )

            st.markdown("**Time span and sampling**")
            duration_hours = st.slider(
                "Duration (hours)", min_value=0.1, max_value=6.0, value=1.0, step=0.1
            )
            sample_dt_s = st.selectbox(
                "Saved output interval (s)",
                options=[0.05, 0.1, 0.2, 0.5],
                index=1,
                help="Smaller intervals give smoother plots and larger downloads.",
            )

            with st.expander("Numerical settings"):
                tolerance_label = st.selectbox(
                    "Adaptive tolerance", list(TOLERANCE_LABELS), index=1
                )
                fixed_step_s = st.selectbox(
                    "RK4 substep (s)", options=[0.005, 0.01, 0.02, 0.05], index=2
                )
                project_constraints = st.checkbox(
                    "Project onto length constraint",
                    value=True,
                    help="Keeps |r| = L and r.v = 0 at machine precision for the nonlinear model.",
                )
                include_centrifugal = st.checkbox(
                    "Include centrifugal tidal term (nonlinear)",
                    value=False,
                    help="Displacement-dependent correction of order Omega^2 L / g, about 1e-9.",
                )

            submitted = st.form_submit_button("Run simulation", type="primary")

        st.caption(
            "Default Earth rotation rate: sidereal, 7.2921150e-5 rad/s "
            "(one turn per 23 h 56 min 4.1 s)."
        )

    if not submitted:
        return None

    rtol, atol = TOLERANCE_LABELS[tolerance_label]
    return {
        "model": MODEL_LABELS[model_label],
        "parameters": {
            "latitude_deg": float(latitude_deg),
            "length_m": float(length_m),
            "amplitude_deg": float(amplitude_deg),
            "azimuth_deg": float(azimuth_deg),
            "mass_kg": 1.0,
            "gravity_m_s2": 9.80665,
            "include_centrifugal": bool(include_centrifugal),
        },
        "config": {
            "duration_s": float(duration_hours * 3600.0),
            "sample_dt_s": float(sample_dt_s),
            "method": METHOD_LABELS[method_label],
            "fixed_step_s": float(fixed_step_s),
            "rtol": float(rtol),
            "atol": float(atol),
            "project_constraints": bool(project_constraints),
        },
    }


def render_theory(payload: dict[str, Any], parameters: PendulumParameters) -> None:
    """Show the governing equations, assumptions, and current predictions."""
    st.markdown(
        """
### What is modelled

A bob hangs from a fixed support in the Earth-fixed local frame (east, north, up).
The Earth rotates relative to the stars with angular velocity
$\\boldsymbol{\\Omega}=\\Omega(0,\\cos\\phi,\\sin\\phi)$. In the local frame the
horizontal pendulum equations contain the Coriolis force, whose horizontal part
is set by the vertical component $\\Omega_z=\\Omega\\sin\\phi$.
"""
    )
    st.markdown("**Linear tangent-plane model**")
    st.latex(
        r"\ddot x = -\frac{g}{L}x + 2\Omega\sin\phi\,\dot y, \qquad "
        r"\ddot y = -\frac{g}{L}y - 2\Omega\sin\phi\,\dot x"
    )
    st.latex(
        r"\alpha(t)=\alpha_0-\Omega\sin\phi\;t, \qquad "
        r"T_{\rm prec}=\frac{2\pi}{\Omega|\sin\phi|}, \qquad "
        r"\omega_1=\sqrt{\frac{g}{L}+\Omega^2\sin^2\phi}"
    )
    st.caption(
        "The swing plane turns clockwise in the northern hemisphere and counter-clockwise "
        "in the southern hemisphere, viewed from above. The eigenfrequency is shifted from "
        "sqrt(g/L) by the Coriolis term. The analytical formula is independent of length, "
        "mass, and amplitude in this model."
    )
    st.markdown("**Nonlinear spherical model**")
    st.latex(
        r"\ddot{\mathbf r}=\mathbf g_{\rm eff}"
        r"-2\boldsymbol{\Omega}\times\dot{\mathbf r}"
        r"-\lambda\mathbf r, \qquad |\mathbf r|=L"
    )
    st.latex(
        r"\lambda=\frac{|\dot{\mathbf r}|^2+\mathbf r\cdot\mathbf a_0}{L^2}, "
        r"\qquad \mathbf T=-m\lambda\mathbf r"
    )
    st.caption(
        "This model keeps the exact geometry, amplitude-dependent frequency, and finite-angle "
        "precession corrections. The optional centrifugal tidal term "
        "-Omega x (Omega x r) is off by default."
    )
    st.markdown("**Assumptions and limits**")
    st.markdown(
        """
- Rigid, massless suspension of fixed length; bob treated as a point mass.
- Local effective gravity includes the uniform centrifugal acceleration at the surface.
- No air drag, pivot friction, suspension compliance, or tidal forces from the Moon and Sun.
- The Earth is treated as rotating uniformly; the nonlinear model neglects the tiny
  displacement-dependent centrifugal term unless it is enabled.
- The linear model assumes small angles and is quantitative only for amplitudes below
  about 5 degrees. The nonlinear model is used for larger amplitudes.
- The string is assumed taut. A warning is issued if the computed tension becomes non-positive.
"""
    )
    st.markdown("**Current linear-theory predictions**")
    period_text = (
        "never (equator)"
        if math.isinf(parameters.precession_period_hours)
        else f"{parameters.precession_period_hours:.3f} h"
    )
    st.markdown(
        f"""
- Precession rate: **{parameters.precession_rate_deg_per_hour:+.5f} deg/h**
  (positive = counter-clockwise viewed from above)
- Precession period: **{period_text}**
- Small-angle frequency: **{parameters.natural_frequency_rad_s:.8f} rad/s**
- Linear eigenfrequency: **{parameters.linear_mode_frequency_rad_s:.8f} rad/s**
- Requested duration: **{payload['config']['duration_s'] / 3600.0:.2f} h**
"""
    )


def main() -> None:
    st.title("Foucault Pendulum Laboratory")
    st.caption(
        "A validated numerical study of swing-plane precession and Earth's rotation. "
        "All displayed numbers and figures are computed from the selected model."
    )

    new_payload = sidebar_controls()
    if "payload" not in st.session_state:
        st.session_state["payload"] = default_payload()
    if new_payload is not None:
        st.session_state["payload"] = new_payload
    payload = st.session_state["payload"]

    if payload["model"] == "nonlinear" and payload["config"]["method"] == "analytic":
        st.error(
            "The analytic solver is available for the linear model only. "
            "Choose DOP853, RK4, or RK45 for the nonlinear model."
        )
        return
    if payload["config"]["duration_s"] < 600.0:
        st.info("Short runs can still show the precession fit, but a longer span gives a cleaner slope.")

    with st.spinner("Integrating the equations of motion..."):
        try:
            result, analysis_or_error = cached_simulation(payload)
        except FoucaultPendulumError as error:
            st.error(str(error))
            return
    parameters = result.parameters

    for message in result.warnings:
        st.warning(message)

    if isinstance(analysis_or_error, str):
        st.error(f"Trajectory analysis failed: {analysis_or_error}")
        return
    analysis = analysis_or_error
    fit = analysis.precession

    st.subheader(
        f"{'Nonlinear' if result.is_nonlinear else 'Linear'} model · "
        f"latitude {parameters.latitude_deg:.2f}° · "
        f"L = {parameters.length_m:g} m · amplitude {parameters.amplitude_deg:g}° · "
        f"{result.config.duration_s / 3600.0:.2f} h"
    )

    measured_period = (
        "never" if math.isinf(fit.period_hours) else f"{fit.period_hours:.2f} h"
    )
    row1 = st.columns(3)
    row1[0].metric(
        "Measured precession",
        f"{fit.rate_deg_per_hour:+.3f} °/h",
        delta=f"{fit.rate_deg_per_hour - parameters.precession_rate_deg_per_hour:+.2e} vs linear law",
        delta_color="off",
        help="Slope of the unwrapped Stokes orientation; positive means counter-clockwise from above.",
    )
    row1[1].metric(
        "Linear-theory precession",
        f"{parameters.precession_rate_deg_per_hour:+.3f} °/h",
        help="Minus Omega sin(latitude), using the sidereal rotation rate.",
    )
    row1[2].metric(
        "Precession period",
        measured_period,
        delta=f"{fit.direction}",
        delta_color="off",
    )

    row2 = st.columns(3)
    row2[0].metric(
        "Orientation fit quality (R²)",
        f"{fit.r_squared:.6f}",
        delta=f"fit window {fit.window_s:.2f} s",
        delta_color="off",
    )
    row2[1].metric(
        "Oscillation frequency",
        f"{analysis.oscillation_frequency_rad_s:.6f}",
        delta=f"rad/s · period {analysis.oscillation_period_s:.4f} s",
        delta_color="off",
    )
    row2[2].metric(
        "Energy drift",
        f"{analysis.energy_drift_relative:.2e}",
        delta="of initial oscillation energy",
        delta_color="off",
    )

    row3 = st.columns(3)
    row3[0].metric(
        "Constraint error",
        "n/a (linear)" if analysis.constraint_error_max_m is None else f"{analysis.constraint_error_max_m:.2e} m",
        delta=(
            "rigid length constraint"
            if analysis.constraint_error_max_m is not None
            else "no geometric constraint in 2-D model"
        ),
        delta_color="off",
    )
    row3[1].metric(
        "Solver work",
        f"{result.solver_nfev:,}",
        delta=f"RHS calls · {result.wall_time_s:.2f} s · {result.t.size:,} samples",
        delta_color="off",
    )
    row3[2].metric(
        "Precession direction",
        fit.direction.capitalize(),
        delta=f"Stokes quality {fit.quality:.4f}",
        delta_color="off",
    )

    tab_trajectory, tab_precession, tab_diagnostics, tab_data, tab_theory = st.tabs(
        ["Interactive trajectory", "Precession analysis", "Conservation & diagnostics", "Data & export", "Theory & validity"]
    )

    with tab_trajectory:
        st.markdown(
            "Rotate, zoom, and hover over the trajectory. Colour shows bob speed. "
            "Dashed line: initial swing plane. Solid line: fitted final plane."
        )
        if result.is_nonlinear and parameters.amplitude_deg < 5.0:
            st.caption(
                "At this small amplitude the vertical excursion is very small. "
                "The 3-D box aspect follows the physical coordinate ranges, so the orbit looks nearly flat."
            )
        plotly_figure = vis.plotly_trajectory(result)
        st.plotly_chart(plotly_figure, width="stretch", key="plotly_trajectory")
        st.download_button(
            "Download interactive HTML",
            data=plotly_figure.to_html(include_plotlyjs=True, full_html=True),
            file_name="foucault_trajectory.html",
            mime="text/html",
            key="download_html",
        )

    with tab_precession:
        st.markdown(
            "The grey curve is the unwrapped major-axis orientation from a moving-average "
            "Stokes estimator. The coloured line is the linear fit whose slope gives the "
            "precession rate. Negative angles are clockwise from east."
        )
        st.plotly_chart(
            vis.plotly_precession_angle(result), width="stretch", key="plotly_precession"
        )
        if fit.quality < 0.2:
            st.warning(
                "The horizontal orbit is nearly circular, so its major-axis orientation is "
                "poorly defined. Use a more linear initial oscillation to measure precession."
            )
        st.markdown(
            f"""
- Fit window: **{fit.window_s:.2f} s** ({fit.window_periods:g} pendulum periods)
- Samples used in fit: **{fit.fit_time_s.size:,}**
- Measured rate: **{fit.rate_rad_s:+.9e} rad/s**
- Linear-theory rate: **{parameters.precession_rate_rad_s:+.9e} rad/s**
- Relative difference from linear law: **{(fit.rate_rad_s - parameters.precession_rate_rad_s) / parameters.precession_rate_rad_s * 100.0 if parameters.precession_rate_rad_s != 0 else float('nan'):+.4f}%**
"""
        )
        if parameters.latitude_deg == 0.0:
            st.caption("At the equator the vertical component of Earth's rotation is zero, so linear precession vanishes.")

    with tab_diagnostics:
        st.markdown(
            "Energy is kinetic plus potential. The Coriolis force and ideal constraint force do no work. "
            "For the nonlinear model, tension is computed from the Lagrange multiplier and the "
            "constraint error is measured after projection onto |r| = L."
        )
        diagnostics_figure = vis.plot_diagnostics(result)
        st.pyplot(diagnostics_figure, clear_figure=True, width="stretch")
        if result.is_nonlinear and analysis.tension_min_N is not None:
            cols = st.columns(3)
            cols[0].metric("Minimum tension", f"{analysis.tension_min_N:.5f} N")
            cols[1].metric(
                "Mean tension", f"{analysis.tension_mean_N:.5f} N" if analysis.tension_mean_N is not None else "n/a"
            )
            cols[2].metric(
                "Maximum tension", f"{analysis.tension_max_N:.5f} N" if analysis.tension_max_N is not None else "n/a"
            )
        with st.expander("Phase-space projections"):
            st.pyplot(vis.plot_phase_portrait(result), clear_figure=True, width="stretch")

    with tab_data:
        frame = result.to_dataframe()
        st.markdown(f"Full trajectory contains **{len(frame):,} rows** and **{len(frame.columns)} columns** (SI units).")
        st.dataframe(frame.head(2000), width="stretch", height=360)
        if len(frame) > 2000:
            st.caption("Preview shows the first 2,000 rows. The download contains every sample.")
        summary = {**result.summary(), "analysis": analysis.summary()}
        columns = st.columns(3)
        columns[0].download_button(
            "Download trajectory CSV",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name="foucault_trajectory.csv",
            mime="text/csv",
            key="download_csv",
            width="stretch",
        )
        columns[1].download_button(
            "Download summary + analysis JSON",
            data=json.dumps(summary, indent=2).encode("utf-8"),
            file_name="foucault_summary.json",
            mime="application/json",
            key="download_json",
            width="stretch",
        )
        columns[2].download_button(
            "Download analysis JSON",
            data=json.dumps(analysis.summary(), indent=2).encode("utf-8"),
            file_name="foucault_analysis.json",
            mime="application/json",
            key="download_analysis",
            width="stretch",
        )

    with tab_theory:
        render_theory(payload, parameters)

    st.divider()
    st.caption(
        "Foucault Pendulum Laboratory · results are reproducible for fixed parameters and solver settings · "
        "see docs/validation.md for benchmark evidence and docs/limitations.md for model assumptions."
    )
    plt.close("all")


if __name__ == "__main__":
    main()
