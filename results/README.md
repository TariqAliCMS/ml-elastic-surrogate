# Results

| folder | content |
|---|---|
| [2d/](2d/) | all 2D cases: solver and network outputs, side-by-side comparisons, metrics, field errors, logs |
| [3d/](3d/) | all 3D cases, organised the same way |
| [speed/](speed/) | timings of the full runs, extrapolation runs, and speed-up vs grid size |
| [VALIDATION_REPORT.md](VALIDATION_REPORT.md) | every number in the main README, recomputed from the raw output (55 of 55 agree) |
| `summary.json` | machine-readable summary of all six cases |

Everything here is made by `scripts/build_results.py` (images, metrics, case pages) and
`scripts/check_claims.py` (validation report), from the raw simulation output.
