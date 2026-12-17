# Data directory

`reference_cases.json` contains analytical reference cases evaluated from the
closed-form formulas in `foucault_pendulum.physics`:

- physical constants (sidereal day, Earth rotation rate, standard gravity),
- the default Paris pendulum case,
- precession rate and period at selected latitudes,
- exact planar pendulum periods from the complete elliptic integral for several
  amplitudes.

These are reference values, not measurements. Regenerate the file with:

```bash
python scripts/generate_reference_cases.py
```

Measured validation results are written to `results/validation/` by
`foucault-pendulum validate` or by executing `notebooks/05_validation.ipynb`.
