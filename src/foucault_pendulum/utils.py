"""Shared constants, exceptions, and small validation helpers."""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

#: Standard gravitational acceleration (m s^-2), exact by SI definition.
STANDARD_GRAVITY: float = 9.80665

#: Sidereal day (s): one full rotation of the Earth relative to the stars.
SIDEREAL_DAY_S: float = 86164.0905

#: Earth's sidereal angular velocity (rad s^-1) = 2*pi / SIDEREAL_DAY_S.
EARTH_ROTATION_RATE_RAD_S: float = 2.0 * math.pi / SIDEREAL_DAY_S


class FoucaultPendulumError(Exception):
    """Base class for all errors raised by this package."""


class ParameterValidationError(FoucaultPendulumError, ValueError):
    """A physical or numerical parameter is outside its valid domain."""


class SolverError(FoucaultPendulumError, RuntimeError):
    """A numerical solver failed to produce a valid trajectory."""


class AnalysisError(FoucaultPendulumError, ValueError):
    """A time series cannot be analysed reliably."""


class LargeAngleWarning(UserWarning):
    """The linear small-angle model is used beyond its recommended range."""


class SlackStringWarning(UserWarning):
    """The constraint tension became non-positive (the string would go slack)."""


def finite_float(name: str, value: Any) -> float:
    """Return ``value`` as a finite float or raise ``ParameterValidationError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ParameterValidationError(f"{name} must be a real number; got {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ParameterValidationError(f"{name} must be finite; got {value!r}.")
    return result


def positive_float(name: str, value: Any, *, allow_zero: bool = False) -> float:
    """Return a finite float that is positive (or non-negative when allowed)."""
    result = finite_float(name, value)
    if allow_zero:
        if result < 0.0:
            raise ParameterValidationError(f"{name} must be non-negative; got {value!r}.")
    elif result <= 0.0:
        raise ParameterValidationError(f"{name} must be positive; got {value!r}.")
    return result


def uniform_grid(t: np.ndarray, *, name: str = "time") -> tuple[np.ndarray, float]:
    """Validate a 1-D, uniformly spaced, increasing time grid.

    Returns the array as a float array and its spacing.  A relative tolerance
    of ``1e-6`` on the spacing accepts floating-point roundoff from
    ``numpy.linspace`` while rejecting genuinely non-uniform data.
    """
    arr = np.asarray(t, dtype=float)
    if arr.ndim != 1 or arr.size < 2:
        raise AnalysisError(f"{name} must be a one-dimensional array with at least two samples.")
    if not np.all(np.isfinite(arr)):
        raise AnalysisError(f"{name} contains non-finite values.")
    diffs = np.diff(arr)
    if np.any(diffs <= 0.0):
        raise AnalysisError(f"{name} must be strictly increasing.")
    dt = float(np.median(diffs))
    if not np.allclose(diffs, dt, rtol=1e-6, atol=0.0):
        raise AnalysisError(f"{name} must be uniformly spaced for this analysis.")
    return arr, dt


def ensure_directory(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it as a ``Path``."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class Timer:
    """Context manager that records elapsed wall-clock time in seconds."""

    def __init__(self) -> None:
        self.elapsed_s: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.elapsed_s = perf_counter() - self._start
