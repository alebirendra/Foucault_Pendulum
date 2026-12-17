"""Shared pytest fixtures."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")

import pytest

from foucault_pendulum.parameters import PendulumParameters, SimulationConfig
from foucault_pendulum.simulation import SimulationResult, run_simulation


@pytest.fixture
def paris_parameters() -> PendulumParameters:
    """A 10 m pendulum released from 1 degree at Paris latitude."""
    return PendulumParameters(
        latitude_deg=48.8566,
        length_m=10.0,
        amplitude_deg=1.0,
    )


@pytest.fixture
def linear_600s(paris_parameters: PendulumParameters) -> SimulationResult:
    """A 10-minute linear simulation using adaptive DOP853."""
    config = SimulationConfig(
        duration_s=600.0,
        sample_dt_s=0.1,
        method="dop853",
        rtol=1e-10,
        atol=1e-12,
    )
    return run_simulation(paris_parameters, config, "linear")


@pytest.fixture(scope="session")
def nonlinear_600s() -> SimulationResult:
    """A 10-minute nonlinear simulation at Paris latitude."""
    parameters = PendulumParameters(
        latitude_deg=48.8566,
        length_m=10.0,
        amplitude_deg=1.0,
    )
    config = SimulationConfig(
        duration_s=600.0,
        sample_dt_s=0.1,
        method="dop853",
        rtol=1e-10,
        atol=1e-12,
    )
    return run_simulation(parameters, config, "nonlinear")
