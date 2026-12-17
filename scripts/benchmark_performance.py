"""Measure wall-clock performance for representative simulations.

Writes ``results/performance.json``.  Timings are machine-dependent; the
purpose is to compare solver cost and accuracy on the same workload.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from foucault_pendulum.parameters import PendulumParameters, SimulationConfig  # noqa: E402
from foucault_pendulum.simulation import run_simulation  # noqa: E402


def main() -> None:
    parameters = PendulumParameters(latitude_deg=48.8566, length_m=10.0, amplitude_deg=1.0)
    cases = [
        ("linear", "analytic", 3600.0, 0.1, {"method": "analytic"}),
        ("linear", "dop853", 3600.0, 0.1, {"method": "dop853", "rtol": 1e-10, "atol": 1e-12}),
        ("linear", "rk45", 3600.0, 0.1, {"method": "rk45", "rtol": 1e-9, "atol": 1e-11}),
        ("linear", "rk4", 3600.0, 0.1, {"method": "rk4", "fixed_step_s": 0.02}),
        ("nonlinear", "dop853", 3600.0, 0.1, {"method": "dop853", "rtol": 1e-10, "atol": 1e-12}),
        ("nonlinear", "rk45", 600.0, 0.05, {"method": "rk45", "rtol": 1e-9, "atol": 1e-11}),
        ("nonlinear", "rk4", 600.0, 0.05, {"method": "rk4", "fixed_step_s": 0.005}),
    ]
    rows = []
    for model, method, duration, sample_dt, config_kwargs in cases:
        config = SimulationConfig(duration_s=duration, sample_dt_s=sample_dt, **config_kwargs)
        start = time.perf_counter()
        result = run_simulation(parameters, config, model=model)
        total_wall = time.perf_counter() - start
        row = {
            "model": model,
            "method": method,
            "duration_s": duration,
            "sample_dt_s": sample_dt,
            "n_samples": int(result.t.size),
            "solver_nfev": result.solver_nfev,
            "solver_nsteps": result.solver_nsteps,
            "solver_wall_time_s": result.wall_time_s,
            "total_wall_time_s": total_wall,
            "relative_energy_drift": result.relative_energy_drift,
            "max_constraint_error_m": result.max_constraint_error_m,
        }
        rows.append(row)
        print(
            f"{model:9s} {method:8s} {duration:6.0f} s: "
            f"nfev={result.solver_nfev:8d}, steps={result.solver_nsteps:7d}, "
            f"wall={total_wall:6.3f} s, energy_drift={result.relative_energy_drift:.2e}"
        )
    output = ROOT / "results" / "performance.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({"cases": rows}, indent=2), encoding="utf-8")
    print("Wrote", output)


if __name__ == "__main__":
    main()
