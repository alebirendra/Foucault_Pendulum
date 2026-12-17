"""Advanced example: convergence, latitude sweep, amplitude-frequency curve, uncertainty.

Run from the project root::

    python examples/advanced_example.py

Outputs are written to ``results/advanced/``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from foucault_pendulum import (  # noqa: E402
    PendulumParameters,
    SimulationConfig,
    analyze_simulation,
    precession_rate_uncertainty,
    run_simulation,
    sweep_parameters,
)
from foucault_pendulum import visualization as vis  # noqa: E402
from foucault_pendulum.analysis import period_from_velocity_zero_crossings  # noqa: E402
from foucault_pendulum.models import create_model  # noqa: E402
from foucault_pendulum.physics import planar_pendulum_exact_frequency  # noqa: E402
from foucault_pendulum.utils import ensure_directory  # noqa: E402


def convergence_study(output_dir: Path) -> dict[str, object]:
    """Measure the global error order of fixed-step RK4 against the closed form."""
    parameters = PendulumParameters(latitude_deg=48.8566, length_m=10.0, amplitude_deg=1.0)
    model = create_model("linear", parameters)
    amplitude = parameters.initial_horizontal_displacement_m
    velocity_scale = amplitude * parameters.linear_mode_frequency_rad_s
    duration = 400.0
    steps = np.array([0.2, 0.1, 0.05, 0.025])
    errors: list[float] = []
    for step in steps:
        config = SimulationConfig(
            duration_s=duration,
            sample_dt_s=duration,
            method="rk4",
            fixed_step_s=float(step),
            project_constraints=False,
        )
        result = run_simulation(parameters, config, "linear")
        reference = model.analytic_state(result.t[-1:])[0]
        position_error = math.hypot(
            result.x[-1] - reference[0], result.y[-1] - reference[1]
        ) / amplitude
        velocity_error = math.hypot(
            result.vx[-1] - reference[2], result.vy[-1] - reference[3]
        ) / velocity_scale
        errors.append(math.hypot(position_error, velocity_error))
    error_array = np.asarray(errors)
    slope = float(np.polyfit(np.log(steps), np.log(error_array), 1)[0])
    figure = vis.plot_convergence(
        steps,
        error_array,
        label="RK4 global error",
        ylabel="Normalised full-state error",
        title="RK4 convergence against closed-form linear solution",
    )
    vis.save_figure(figure, output_dir / "rk4_convergence.png", dpi=200)
    pd.DataFrame({"step_s": steps, "normalised_state_error": error_array}).to_csv(
        output_dir / "rk4_convergence.csv", index=False
    )
    print(f"RK4 fitted convergence order: {slope:.5f} (expected 4)")
    return {"step_s": steps.tolist(), "errors": errors, "fitted_order": slope}


def latitude_study(output_dir: Path) -> pd.DataFrame:
    """Numerically verify the -Omega sin(latitude) precession law."""
    latitudes = np.array([-90.0, -75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])
    config = SimulationConfig(
        duration_s=1800.0,
        sample_dt_s=0.2,
        method="dop853",
        rtol=1e-9,
        atol=1e-11,
    )
    frame = sweep_parameters(
        "latitude_deg",
        latitudes,
        base_parameters=PendulumParameters(),
        config=config,
        model="linear",
    )
    frame.to_csv(output_dir / "latitude_sweep.csv", index=False)
    figure = vis.plot_latitude_dependence(PendulumParameters(), measured=frame)
    vis.save_figure(figure, output_dir / "latitude_sweep.png", dpi=200)
    non_equatorial = frame[frame["latitude_deg"].abs() > 0.0]
    max_relative = float(
        np.max(
            np.abs(
                non_equatorial["measured_precession_rate_rad_s"]
                - non_equatorial["analytic_precession_rate_rad_s"]
            )
            / np.abs(non_equatorial["analytic_precession_rate_rad_s"])
        )
    )
    print(f"Latitude sweep maximum relative precession error: {max_relative:.3e}")
    return frame


def amplitude_frequency_study(output_dir: Path) -> pd.DataFrame:
    """Compare nonlinear pendulum frequency with the exact elliptic-integral curve."""
    length = 1.0
    gravity = 9.80665
    amplitudes_deg = np.array([2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    rows: list[dict[str, float]] = []
    for amplitude_deg in amplitudes_deg:
        parameters = PendulumParameters(
            latitude_deg=0.0,
            length_m=length,
            gravity_m_s2=gravity,
            earth_rotation_rate_rad_s=0.0,
            amplitude_deg=float(amplitude_deg),
            azimuth_deg=0.0,
        )
        natural_period = parameters.natural_period_s
        config = SimulationConfig(
            duration_s=12.0 * natural_period,
            sample_dt_s=natural_period / 200.0,
            method="dop853",
            rtol=1e-12,
            atol=1e-14,
            project_constraints=False,
        )
        result = run_simulation(parameters, config, "nonlinear")
        measured_period = period_from_velocity_zero_crossings(result.t, result.vx)["period_s"]
        measured_frequency = 2.0 * math.pi / measured_period
        exact_frequency = planar_pendulum_exact_frequency(
            length, gravity, math.radians(float(amplitude_deg))
        )
        rows.append(
            {
                "amplitude_deg": float(amplitude_deg),
                "measured_frequency_rad_s": measured_frequency,
                "exact_frequency_rad_s": exact_frequency,
                "relative_error": abs(measured_frequency - exact_frequency) / exact_frequency,
                "small_angle_frequency_rad_s": parameters.natural_frequency_rad_s,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "amplitude_frequency.csv", index=False)
    figure = vis.plot_amplitude_frequency(
        frame["amplitude_deg"].to_numpy(),
        frame["measured_frequency_rad_s"].to_numpy(),
        length_m=length,
        gravity_m_s2=gravity,
    )
    vis.save_figure(figure, output_dir / "amplitude_frequency.png", dpi=200)
    print(f"Planar amplitude-frequency maximum relative error: {frame['relative_error'].max():.3e}")
    return frame


def main() -> None:
    output_dir = ensure_directory(ROOT / "results" / "advanced")
    summary: dict[str, object] = {}

    summary["rk4_convergence"] = convergence_study(output_dir)
    latitude_frame = latitude_study(output_dir)
    summary["latitude_sweep"] = json.loads(latitude_frame.to_json(orient="records"))
    amplitude_frame = amplitude_frequency_study(output_dir)
    summary["amplitude_frequency"] = json.loads(amplitude_frame.to_json(orient="records"))

    # Measurement uncertainty example: 10-m pendulum at Paris.
    parameters = PendulumParameters(latitude_deg=48.8566, length_m=10.0)
    uncertainty = precession_rate_uncertainty(
        parameters,
        latitude_sigma_deg=0.01,
        rotation_rate_relative_sigma=1e-7,
    )
    summary["uncertainty_example"] = {
        "latitude_sigma_deg": 0.01,
        "rotation_rate_relative_sigma": 1e-7,
        **uncertainty,
    }
    print(
        "Precession-rate uncertainty for sigma_phi = 0.01 deg and "
        f"sigma_Omega/Omega = 1e-7: {uncertainty['combined_deg_per_hour']:.4e} deg/h"
    )

    # A long nonlinear energy-conservation showcase (20 minutes).
    showcase = run_simulation(
        parameters,
        SimulationConfig(
            duration_s=1200.0, sample_dt_s=0.05, method="dop853", rtol=1e-10, atol=1e-12
        ),
        "nonlinear",
    )
    showcase_analysis = analyze_simulation(showcase)
    summary["nonlinear_showcase"] = showcase_analysis.summary()
    vis.save_figure(vis.plot_diagnostics(showcase), output_dir / "nonlinear_diagnostics.png", dpi=200)
    print(f"Nonlinear 20-min energy drift: {showcase_analysis.energy_drift_relative:.3e}")

    (output_dir / "advanced_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nOutputs written to {output_dir}")


if __name__ == "__main__":
    main()
