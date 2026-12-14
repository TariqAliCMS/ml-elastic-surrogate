# Check of every number in the README

Every number quoted in the main README is recomputed here from the raw simulation output (`scripts/check_claims.py`). Stated = value in the README, recomputed = value from the data.

**55 of 55 checks pass.**

| check | stated | recomputed | result |
|---|---|---|---|
| 2D held-out: final R solver | 44.21 | 44.2143 | OK |
| 2D held-out: final R network | 44.19 | 44.1871 | OK |
| 2D held-out: final shape solver | -0.0667 | -0.0666745 | OK |
| 2D held-out: final shape network | -0.0675 | -0.0675096 | OK |
| 2D held-out: cells differing at the end | 113 | 113 | OK |
| 3D held-out: final R solver | 42.15 | 42.1469 | OK |
| 3D held-out: final R network | 42.12 | 42.1215 | OK |
| 3D held-out: final shape solver | 0.9538 | 0.953836 | OK |
| 3D held-out: final shape network | 0.9538 | 0.953836 | OK |
| 3D held-out: cells differing at the end | 1144 | 1144 | OK |
| 2D held-out: cells inside the precipitate at the end | 6161 | 6161 | OK |
| 3D held-out: cells inside the precipitate at the end | 311063 | 311063 | OK |
| 2D: solver iterations per step | 11 | 11.0177 | OK |
| 2D: solver elastic ms per step | 18.4 | 18.406 | OK |
| 2D: network elastic ms per step | 7.5 | 7.46834 | OK |
| 2D: elastic speed-up | 2.5 | 2.46454 | OK |
| 2D: whole-run speed-up | 2.3 | 2.25293 | OK |
| 2D: elastic time x steps fits inside the measured run time (solver) | 393.88 | 368.121 | OK |
| 3D: solver iterations per step | 16.8 | 16.7931 | OK |
| 3D: solver elastic ms per step | 416 | 416.082 | OK |
| 3D: network elastic ms per step | 34 | 33.9938 | OK |
| 3D: elastic speed-up | 12.2 | 12.2399 | OK |
| 3D: whole-run speed-up | 9 | 9.01474 | OK |
| 3D: elastic time x steps fits inside the measured run time (solver) | 1290.01 | 1248.25 | OK |
| 2D field: mean displacement error (%) | 0.054 | 0.054475 | OK |
| 2D field: mean strain error (%) | 0.98 | 0.9818 | OK |
| 2D field: max local strain error at interface (%) | 8.1 | 8.081 | OK |
| 2D field: max local strain error in bulk (%) | 3.3 | 3.281 | OK |
| 3D field: mean displacement error (%) | 0.11 | 0.105467 | OK |
| 3D field: mean strain error (%) | 0.96 | 0.960933 | OK |
| 3D field: max local strain error at interface (%) | 3.7 | 3.714 | OK |
| 3D field: max local strain error in bulk (%) | 4.3 | 4.259 | OK |
| 2D c0=0.45: final R solver | 66.7 | 66.6974 | OK |
| 2D c0=0.45: final R network | 57.4 | 57.3499 | OK |
| 3D c0=0.25: final R solver | 29.47 | 29.4749 | OK |
| 3D c0=0.25: final R network | 29.45 | 29.4496 | OK |
| 3D c0=0.25: whole-run speed-up | 7.9 | 7.89469 | OK |
| 3D c0=0.45: final shape solver | 1.0022 | 1.00217 | OK |
| 3D c0=0.45: final shape network | 0.9665 | 0.966474 | OK |
| 2D c0=0.25: precipitate dissolved in both runs (cells inside) | 0 | 0 | OK |
| 2d 256: speed-up vs grid size | 4.2 | 4.19 | OK |
| 2d 512: speed-up vs grid size | 2.7 | 2.74 | OK |
| 2d 1024: speed-up vs grid size | 2.9 | 2.93 | OK |
| 2d 2048: speed-up vs grid size | 3.1 | 3.12 | OK |
| 3d 64: speed-up vs grid size | 11 | 10.99 | OK |
| 3d 96: speed-up vs grid size | 11.7 | 11.75 | OK |
| 3d 128: speed-up vs grid size | 12.1 | 12.08 | OK |
| 3d 160: speed-up vs grid size | 13.1 | 13.07 | OK |
| 3d 192: speed-up vs grid size | 12.8 | 12.75 | OK |
| 2D extrapolation_c025: solute conserved (mean c drift, both runs) | 0 | 1.66533e-16 | OK |
| 2D extrapolation_c045: solute conserved (mean c drift, both runs) | 0 | 9.99201e-16 | OK |
| 2D held_out_c035: solute conserved (mean c drift, both runs) | 0 | 9.4369e-16 | OK |
| 3D extrapolation_c025: solute conserved (mean c drift, both runs) | 0 | 2.22045e-16 | OK |
| 3D extrapolation_c045: solute conserved (mean c drift, both runs) | 0 | 2.44249e-15 | OK |
| 3D held_out_c035: solute conserved (mean c drift, both runs) | 0 | 2.38698e-15 | OK |

Not recomputable from saved files (measured once, on the GPU):
- CUDA network vs PyTorch network: relative difference 8e-7 (2D) and 7e-7 (3D), `tests/`.
- Whole-run times come from wall-clock timers around each run; the elastic times come from CUDA events logged at every step (`elastic_log.txt`).
