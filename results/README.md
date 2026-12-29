# Results data

All runs: 128³ KKS phase field with coherent elasticity, one NVIDIA RTX 3090. Each case
was run with the iterative elastic solver and with the network, from the same initial state.

- `detailed_method_and_results.pdf`: the full equations (phase-field elasticity, solver,
  network, training) and every result in tables.

- `metrics.csv`: one row per case at the final step: parameters, radius (solver / network),
  cells differing, largest composition difference, solver iterations and elastic time per
  step, network elastic time per step, run times, speed-up.
- `field_accuracy.csv`: strain and displacement error of the network vs the converged
  solver, on 200 unseen random microstructures and on snapshots of growing precipitates
  with each of the 10 test materials.
- `field_tests/eshelby_sphere.csv`: spherical inclusion (A 1, R 16 cells, misfit 0.003):
  radial displacement at the interface from theory, solver and network, and the relative
  error of each between r = 0.25R and 2R, for Ep/Em 0.5, 2, 5 and 10.
- `field_tests/cube_ref_stress_error.txt`: stress difference between network and solver
  for the base-case microstructure at step 3000.
- `training_loss.csv`: training loss every 2000 updates.
- `cases/<case>/parameters.txt`: every input parameter of the case.
- `cases/<case>/metrics_vs_step.csv`: radius, cells differing and largest composition
  difference at every saved step.
- `cases/<case>/comparison.png`: composition on the mid-plane z = 64 at four times
  (blue matrix to red precipitate), solver and network, and their difference on a log scale. The title lists the parameters of the case.

Cases in `cases/` (each changes one parameter of the base case):

- `base`: base case: c₀ 0.35, Ep/Em 5 (Ep 10400, Em 2080), A 3.3, ν 0.3, misfit 0.003,
  one precipitate of initial radius 16 cells, 3000 steps;
- `c0_0.25`, `c0_0.45`: c₀ 0.25 and 0.45;
- `long6000`: 6000 steps;
- `eps0.002`, `eps0.005`: misfit 0.002 and 0.005;
- `mup400`, `mup8000`: Ep/Em 0.5 and 10;
- `A2.0`, `A0.5`: A 2 and 0.5, in both matrix and precipitate.

Strong-elasticity cases in `strong_elasticity/` ("Limitations" in the main README; the network
is outside its reliable range here): all c₀ 0.40, misfit 0.007, ν 0.3, one precipitate of
initial radius 16 cells, 3000 steps. Same files per case as in `cases/`, plus
`metrics.csv` with the radius and shape r⟨111⟩/r⟨100⟩ of both runs.

- `m_A1`, `m_A2`, `m_A3.3`: A 1, 2 and 3.3 at Ep/Em 5;
- `m_mu2`, `m_mu10`: Ep/Em 2 and 10 at A 3.3 (Ep/Em 5 is `m_A3.3`).

2D solver ("Second solver" in the main README) in `2d_precipitate_shapes/`: the eight elastic
cases of the anisotropic-precipitate-shapes repository plus six new cases, rerun with the 2D
network; see its README.
