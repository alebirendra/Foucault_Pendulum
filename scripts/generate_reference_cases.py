"""Generate analytical reference cases in ``data/reference_cases.json``.

Every value is evaluated from the closed-form formulas in
:mod:`foucault_pendulum.physics`; nothing is copied from a simulation.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from foucault_pendulum.parameters import PendulumParameters  # noqa: E402
from foucault_pendulum.physics import planar_pendulum_exact_period  # noqa: E402
from foucault_pendulum.utils import (  # noqa: E402
    EARTH_ROTATION_RATE_RAD_S,
    SIDEREAL_DAY_S,
    STANDARD_GRAVITY,
)


def main() -> None:
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)

    precession_cases = []
    for latitude in [-90.0, -60.0, -30.0, 0.0, 30.0, 48.8566, 60.0, 90.0]:
        parameters = PendulumParameters(latitude_deg=latitude)
        precession_cases.append(
            {
                "latitude_deg": latitude,
                "precession_rate_rad_s": parameters.precession_rate_rad_s,
                "precession_rate_deg_per_hour": parameters.precession_rate_deg_per_hour,
                "precession_period_s": None
                if math.isinf(parameters.precession_period_s)
                else parameters.precession_period_s,
                "precession_period_hours": None
                if math.isinf(parameters.precession_period_hours)
                else parameters.precession_period_hours,
                "linear_mode_frequency_rad_s": parameters.linear_mode_frequency_rad_s,
            }
        )

    planar_cases = []
    length_m = 1.0
    for amplitude_deg in [1.0, 5.0, 10.0, 20.0, 30.0, 45.0]:
        amplitude_rad = math.radians(amplitude_deg)
        period = planar_pendulum_exact_period(length_m, STANDARD_GRAVITY, amplitude_rad)
        small_angle_period = 2.0 * math.pi * math.sqrt(length_m / STANDARD_GRAVITY)
        planar_cases.append(
            {
                "length_m": length_m,
                "gravity_m_s2": STANDARD_GRAVITY,
                "amplitude_deg": amplitude_deg,
                "exact_period_s": period,
                "small_angle_period_s": small_angle_period,
                "period_ratio_to_small_angle": period / small_angle_period,
                "exact_frequency_rad_s": 2.0 * math.pi / period,
            }
        )

    default = PendulumParameters()
    reference = {
        "description": "Analytical reference cases for the Foucault pendulum package. All values are evaluated from closed-form formulas.",
        "constants": {
            "sidereal_day_s": SIDEREAL_DAY_S,
            "earth_rotation_rate_rad_s": EARTH_ROTATION_RATE_RAD_S,
            "standard_gravity_m_s2": STANDARD_GRAVITY,
        },
        "default_paris_case": {
            "latitude_deg": default.latitude_deg,
            "length_m": default.length_m,
            "amplitude_deg": default.amplitude_deg,
            "natural_frequency_rad_s": default.natural_frequency_rad_s,
            "natural_period_s": default.natural_period_s,
            "linear_mode_frequency_rad_s": default.linear_mode_frequency_rad_s,
            "precession_rate_rad_s": default.precession_rate_rad_s,
            "precession_rate_deg_per_hour": default.precession_rate_deg_per_hour,
            "precession_period_hours": default.precession_period_hours,
        },
        "precession_cases": precession_cases,
        "planar_pendulum_cases": planar_cases,
    }
    path = data_dir / "reference_cases.json"
    path.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    main()
