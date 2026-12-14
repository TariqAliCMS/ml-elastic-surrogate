# 3D results: solver vs network

Every case was run twice with identical input: once with the iterative elastic solver,
once with the network in its place. Grid 128³. Shape measure: r₁₁₁/r₁₀₀ (1 sphere, √3 cube).

| case | final R, solver / network | final shape, solver / network | cells differing at the end | elastic speed-up | whole-run speed-up | folder |
|---|---|---|---|---|---|---|
| c0 = 0.35 (held-out) | 42.15 / 42.12 | 0.9538 / 0.9538 | 1144 of 311063 | 12.2× | 9.0× | [held_out_c035/](held_out_c035/) |
| c0 = 0.25 (extrapolation) | 29.47 / 29.45 | 0.9955 / 0.9955 | 333 of 105303 | 10.7× | 7.9× | [extrapolation_c025/](extrapolation_c025/) |
| c0 = 0.45 (extrapolation) | 53.86 / 52.74 | 1.0022 / 0.9665 | 43509 of 651439 | 12.9× | 9.5× | [extrapolation_c045/](extrapolation_c045/) |

The c₀ = 0.25 case in 2D is the one place where the network is slower. The initial
precipitate dissolves, and with no precipitate the solver needs only about 2 iterations.

## Case folders

Each case folder contains:

| item | content |
|---|---|
| `solver/` | composition snapshots from the solver run |
| `network/` | the same snapshots from the network run |
| `comparison/` | side-by-side images (solver, network, difference) for every snapshot, and size and shape over time |
| `metrics.csv` | radius, shape, cells inside, cells differing, max differences in φ and c, mean composition, for every snapshot |
| `README.md` | the case on one page: table, plots and all side-by-side images |

## Other folders and files

| item | content |
|---|---|
| [field_validation/](field_validation/) | displacement and strain errors at every snapshot of the held-out run, and a strain-field map |
| [logs/](logs/) | iterations and elastic time at every step of both held-out runs; training log |
| `extrapolation_radius.csv`, `extrapolation_summary.txt` | radius over time and shape tables for the c₀ = 0.25 and 0.45 runs |
| `held_out_c035_summary.txt` | the held-out comparison as printed by `ml/compare3d.py` |
