"""Basic example: one-hour nonlinear Foucault pendulum at Paris latitude.

Run from the project root::

    python examples/basic_example.py

Outputs are written to ``results/basic/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

from foucault_pendulum import (  # noqa: E402
    PendulumParameters,
    SimulationConfig,
    analyze_simulation,
    run_simulation,
)
from foucault_pendulum import visualization as vis  # noqa: E402
from foucault_pendulum.utils import ensure_directory  # noqa: E402


def main() -> None:
    output_dir = ensure_directory(ROOT / "results" / "basic")
    parameters = PendulumParameters(
        latitude_deg=48.8566,
        length_m=10.0,
        amplitude_deg=1.0,
        azimuth_deg=0.0,
    )
    config = SimulationConfig(
        duration_s=3600.0,
        sample_dt_s=0.1,
        method="dop853",
        rtol=1e-10,
        atol=1e-12,
    )
    result = run_simulation(parameters, config, model="nonlinear")
    analysis = analyze_simulation(result)
    fit = analysis.precession

    print("Foucault pendulum at Paris (48.8566 deg N), L = 10 m, amplitude = 1 deg")
    print(f"  samples:                     {result.t.size}")
    print(f"  solver:                      {result.method} ({result.solver_nfev} RHS evaluations)")
    print(f"  analytic precession rate:    {parameters.precession_rate_deg_per_hour:+.6f} deg/h")
    print(f"  measured precession rate:    {fit.rate_deg_per_hour:+.6f} deg/h ({fit.direction})")
    print(f"  relative difference:         {abs(fit.rate_rad_s - parameters.precession_rate_rad_s) / abs(parameters.precession_rate_rad_s):.3e}")
    print(f"  linear fit R^2:              {fit.r_squared:.8f}")
    print(f"  oscillation frequency:       {analysis.oscillation_frequency_rad_s:.9f} rad/s")
    print(f"  relative energy drift:       {analysis.energy_drift_relative:.3e}")
    print(f"  max length-constraint error: {analysis.constraint_error_max_m:.3e} m")
    print(f"  minimum string tension:      {analysis.tension_min_N:.6f} N")

    result.save_csv(output_dir / "paris_1h_trajectory.csv")
    result.save_summary_json(output_dir / "paris_1h_summary.json")
    (output_dir / "paris_1h_analysis.json").write_text(
        json.dumps(analysis.summary(), indent=2), encoding="utf-8"
    )

    vis.save_figure(vis.plot_precession(result), output_dir / "paris_1h_precession.png", dpi=200)
    vis.save_figure(vis.plot_diagnostics(result), output_dir / "paris_1h_diagnostics.png", dpi=200)
    vis.save_plotly_html(
        vis.plotly_trajectory(result), output_dir / "paris_1h_trajectory.html"
    )
    print(f"\nOutputs written to {output_dir}")


if __name__ == "__main__":
    main()
