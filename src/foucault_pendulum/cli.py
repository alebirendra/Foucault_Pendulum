"""Command-line interface for the Foucault pendulum package.

Examples
--------
Run a one-hour nonlinear simulation and save data/figures::

    foucault-pendulum run --model nonlinear --duration-hours 1 --output-dir results/run

Run all validation benchmarks::

    foucault-pendulum validate --output-dir results/validation

Sweep latitude and plot the precession curve::

    foucault-pendulum sweep --output-dir results/sweep
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .analysis import analyze_simulation, estimate_precession, sweep_parameters
from .parameters import PendulumParameters, SimulationConfig
from .simulation import run_simulation
from .utils import FoucaultPendulumError, ensure_directory
from .validation import run_validation_suite, save_validation_artifacts


def _add_run_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "run", help="Run one simulation, analyse it, and save data and figures."
    )
    parser.add_argument("--model", choices=("linear", "nonlinear"), default="nonlinear")
    parser.add_argument(
        "--method", choices=("analytic", "rk4", "dop853", "rk45"), default="dop853"
    )
    parser.add_argument("--latitude", type=float, default=48.8566, help="Latitude in degrees (north positive).")
    parser.add_argument("--length", type=float, default=10.0, help="Pendulum length in metres.")
    parser.add_argument("--amplitude", type=float, default=1.0, help="Initial amplitude in degrees.")
    parser.add_argument("--azimuth", type=float, default=0.0, help="Initial azimuth in degrees from east toward north.")
    parser.add_argument("--mass", type=float, default=1.0, help="Bob mass in kilograms.")
    parser.add_argument("--gravity", type=float, default=9.80665, help="Effective gravity in m/s^2.")
    parser.add_argument("--rotation-rate", type=float, default=None, help="Earth rotation rate in rad/s (default: sidereal).")
    parser.add_argument("--duration-hours", type=float, default=1.0, help="Simulation duration in hours.")
    parser.add_argument("--sample-dt", type=float, default=0.1, help="Output spacing in seconds.")
    parser.add_argument("--fixed-step", type=float, default=0.02, help="RK4 substep in seconds.")
    parser.add_argument("--rtol", type=float, default=1e-10, help="Adaptive relative tolerance.")
    parser.add_argument("--atol", type=float, default=1e-12, help="Adaptive absolute tolerance.")
    parser.add_argument("--centrifugal", action="store_true", help="Include the nonlinear centrifugal tidal term.")
    parser.add_argument("--no-projection", action="store_true", help="Disable nonlinear length-constraint projection.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/run"), help="Directory for outputs.")
    parser.add_argument("--prefix", default="foucault", help="Filename prefix.")
    parser.add_argument("--no-html", action="store_true", help="Skip the interactive HTML figure.")
    parser.set_defaults(func=_cmd_run)


def _add_validate_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("validate", help="Run the full validation suite.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/validation"))
    parser.set_defaults(func=_cmd_validate)


def _add_sweep_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("sweep", help="Sweep latitude and save the precession curve.")
    parser.add_argument("--model", choices=("linear", "nonlinear"), default="linear")
    parser.add_argument("--method", choices=("analytic", "rk4", "dop853", "rk45"), default="dop853")
    parser.add_argument("--n-latitudes", type=int, default=13, help="Number of evenly spaced latitudes from -90 to 90.")
    parser.add_argument("--duration-hours", type=float, default=1.0)
    parser.add_argument("--sample-dt", type=float, default=0.2)
    parser.add_argument("--rtol", type=float, default=1e-9)
    parser.add_argument("--atol", type=float, default=1e-11)
    parser.add_argument("--output-dir", type=Path, default=Path("results/sweep"))
    parser.set_defaults(func=_cmd_sweep)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="foucault-pendulum",
        description="Validated Foucault pendulum simulations, analysis, and visualisation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_run_parser(subparsers)
    _add_validate_parser(subparsers)
    _add_sweep_parser(subparsers)
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    output_dir = ensure_directory(args.output_dir)
    extra: dict[str, object] = {}
    if args.rotation_rate is not None:
        extra["earth_rotation_rate_rad_s"] = args.rotation_rate
    parameters = PendulumParameters(
        latitude_deg=args.latitude,
        length_m=args.length,
        gravity_m_s2=args.gravity,
        amplitude_deg=args.amplitude,
        azimuth_deg=args.azimuth,
        mass_kg=args.mass,
        include_centrifugal=bool(args.centrifugal),
        **extra,
    )
    config = SimulationConfig(
        duration_s=args.duration_hours * 3600.0,
        sample_dt_s=args.sample_dt,
        method=args.method,
        fixed_step_s=args.fixed_step,
        rtol=args.rtol,
        atol=args.atol,
        project_constraints=not args.no_projection,
    )
    result = run_simulation(parameters, config, args.model)

    csv_path = result.save_csv(output_dir / f"{args.prefix}_trajectory.csv")
    summary_path = result.save_summary_json(output_dir / f"{args.prefix}_summary.json")

    # Figures and precession analysis are imported lazily so that CLI validation
    # and sweep commands do not require Matplotlib unless needed.
    from . import visualization

    trajectory_png = output_dir / f"{args.prefix}_trajectory.png"
    visualization.save_figure(visualization.plot_precession(result), trajectory_png, dpi=180)
    html_path: Path | None = None
    if not args.no_html:
        html_path = output_dir / f"{args.prefix}_trajectory.html"
        visualization.save_plotly_html(visualization.plotly_trajectory(result), html_path)

    print(f"Model: {result.model_name}; solver: {result.method}; samples: {result.t.size}")
    print(f"Analytic precession rate: {parameters.precession_rate_deg_per_hour:+.6f} deg/h")
    print(f"Max relative energy drift: {result.relative_energy_drift:.3e}")
    if result.min_tension_N is not None:
        print(f"Minimum string tension: {result.min_tension_N:.6f} N")
    if result.max_constraint_error_m is not None:
        print(f"Maximum length-constraint error: {result.max_constraint_error_m:.3e} m")
    try:
        analysis = analyze_simulation(result)
    except FoucaultPendulumError as error:
        print(f"Precession analysis skipped: {error}")
    else:
        fit = analysis.precession
        print(
            f"Measured precession: {fit.rate_deg_per_hour:+.6f} deg/h "
            f"({fit.direction}), R^2 = {fit.r_squared:.8f}"
        )
        print(
            f"Relative precession error vs linear law: "
            f"{abs(fit.rate_rad_s - parameters.precession_rate_rad_s) / max(abs(parameters.precession_rate_rad_s), 1e-300):.3e}"
        )
        print(f"Oscillation frequency: {analysis.oscillation_frequency_rad_s:.9f} rad/s")
        analysis_path = output_dir / f"{args.prefix}_analysis.json"
        analysis_path.write_text(json.dumps(analysis.summary(), indent=2), encoding="utf-8")
        print(f"Analysis JSON: {analysis_path}")
    print(f"Trajectory CSV: {csv_path}")
    print(f"Summary JSON: {summary_path}")
    print(f"Figure PNG: {trajectory_png}")
    if html_path is not None:
        print(f"Interactive HTML: {html_path}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = run_validation_suite()
    paths = save_validation_artifacts(report, args.output_dir)
    print(report.to_dataframe().to_string(index=False))
    print()
    print(
        f"{report.passed}/{len(report.results)} benchmarks passed "
        f"({100.0 * report.pass_rate:.1f}%)."
    )
    print(f"JSON: {paths['json']}")
    print(f"Markdown: {paths['markdown']}")
    print(f"CSV: {paths['csv']}")
    return 0 if report.all_passed else 1


def _cmd_sweep(args: argparse.Namespace) -> int:
    if args.n_latitudes < 3:
        raise FoucaultPendulumError("n-latitudes must be at least 3.")
    output_dir = ensure_directory(args.output_dir)
    latitudes = np.linspace(-90.0, 90.0, args.n_latitudes)
    config = SimulationConfig(
        duration_s=args.duration_hours * 3600.0,
        sample_dt_s=args.sample_dt,
        method=args.method,
        rtol=args.rtol,
        atol=args.atol,
    )
    frame = sweep_parameters(
        "latitude_deg",
        latitudes,
        base_parameters=PendulumParameters(),
        config=config,
        model=args.model,
    )
    csv_path = output_dir / "latitude_sweep.csv"
    frame.to_csv(csv_path, index=False)

    from . import visualization

    figure = visualization.plot_latitude_dependence(
        PendulumParameters(), measured=frame
    )
    png_path = output_dir / "latitude_precession.png"
    visualization.save_figure(figure, png_path, dpi=180)
    print(frame[["latitude_deg", "precession_rate_deg_per_hour", "precession_r_squared"]].to_string(index=False))
    print(f"\nCSV: {csv_path}")
    print(f"Figure PNG: {png_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``foucault-pendulum``; returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FoucaultPendulumError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (ValueError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
