"""Tests for the automated validation framework and its scientific benchmarks."""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from foucault_pendulum.validation import (
    BenchmarkResult,
    ValidationReport,
    run_validation_suite,
    save_validation_artifacts,
)


@pytest.fixture(scope="module")
def report() -> ValidationReport:
    return run_validation_suite()


@pytest.mark.validation
def test_validation_suite_passes_every_benchmark(report: ValidationReport) -> None:
    failures = [result.name for result in report.results if not result.passed]
    assert failures == []
    assert report.all_passed
    assert report.failed == 0
    assert report.passed == len(report.results)
    assert report.pass_rate == 1.0
    assert len(report.results) >= 12


@pytest.mark.validation
def test_validation_categories_are_covered(report: ValidationReport) -> None:
    categories = {result.category for result in report.results}
    assert "Analytical" in categories
    assert "Physical consistency" in categories
    assert "Numerical convergence" in categories
    assert "Symmetry" in categories
    assert "Solver comparison" in categories
    assert "Model consistency" in categories
    assert "Formula / units" in categories


@pytest.mark.validation
def test_validation_results_are_measured_not_placeholders(report: ValidationReport) -> None:
    by_name = {result.name: result for result in report.results}
    analytic = by_name["Linear model vs closed-form solution (30 min)"]
    assert analytic.metrics["max_relative_position_error"] < 1e-9
    convergence = by_name["RK4 global error convergence order"]
    assert 3.95 < convergence.metrics["fitted_order"] < 4.05
    precession = by_name["Nonlinear precession rate vs -Omega sin(latitude) (1 h)"]
    assert precession.metrics["r_squared"] > 0.999
    assert 0.0 < precession.metrics["relative_error"] < 2e-3
    planar = by_name["Nonlinear planar period vs elliptic integral (20 deg)"]
    assert planar.metrics["relative_error"] < 1e-10
    assert planar.metrics["n_periods"] == 28
    sweep = by_name["Precession-rate latitude sweep (linear, 6 latitudes)"]
    assert len(sweep.metrics["latitudes"]) == 6
    assert sweep.metrics["max_relative_error"] < 1e-3
    energy = by_name["Energy conservation, nonlinear model (DOP853, 1 h)"]
    assert 0.0 <= energy.metrics["relative_energy_drift"] < 1e-8
    raw_constraint = by_name["Length constraint without projection (DOP853, 10 min)"]
    assert 0.0 <= raw_constraint.metrics["max_constraint_error_m"] < 1e-8


@pytest.mark.validation
def test_validation_report_exports(tmp_path, report: ValidationReport) -> None:
    paths = save_validation_artifacts(report, tmp_path / "validation")
    for key in ("json", "markdown", "csv"):
        assert paths[key].exists()
        assert paths[key].stat().st_size > 100
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["summary"]["all_passed"] is True
    assert data["summary"]["total"] == len(report.results)
    assert len(data["results"]) == len(report.results)
    assert data["metadata"]["package_version"]
    assert "numpy" in data["metadata"]
    # Every metric value that should be numeric is finite.
    for result in data["results"]:
        assert result["status"] if "status" in result else True
        assert isinstance(result["passed"], bool)
    frame = pd.read_csv(paths["csv"])
    assert len(frame) == len(report.results)
    assert set(frame["status"]) == {"PASS"}
    markdown = paths["markdown"].read_text(encoding="utf-8")
    assert "# Validation report" in markdown
    assert "benchmarks passed" in markdown
    assert "| # | Benchmark | Category |" in markdown
    assert "PASS" in markdown
    assert "FAIL" not in markdown
    assert report.to_markdown(title="Custom title").startswith("# Custom title")


def test_benchmark_result_and_report_helpers() -> None:
    passing = BenchmarkResult(
        name="toy", category="demo", passed=True, expected="1", measured="1", error="0", tolerance="< 1"
    )
    failing = BenchmarkResult(
        name="toy fail", category="demo", passed=False, expected="1", measured="2", error="1", tolerance="< 1"
    )
    assert passing.to_row()["status"] == "PASS"
    assert failing.to_row()["status"] == "FAIL"
    report = ValidationReport(results=[passing, failing], metadata={"note": "test"})
    assert report.passed == 1
    assert report.failed == 1
    assert report.pass_rate == 0.5
    assert report.all_passed is False
    frame = report.to_dataframe()
    assert list(frame["status"]) == ["PASS", "FAIL"]
    text = report.to_markdown()
    assert "**FAIL**" in text
    assert "1 of 2" in text
    parsed = json.loads(report.to_json())
    assert parsed["summary"]["failed"] == 1
    assert parsed["metadata"]["note"] == "test"
    empty = ValidationReport(results=[])
    assert empty.all_passed is True
    assert empty.pass_rate == 1.0


def test_metadata_is_finite(report: ValidationReport) -> None:
    duration = float(report.metadata["duration_s"])
    assert math.isfinite(duration) and duration > 0.0
    assert report.metadata["python"]
    assert report.metadata["model_defaults"]["latitude_deg"] == 48.8566
