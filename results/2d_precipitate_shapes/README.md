# 2D solver vs network: anisotropic precipitate shapes

The eight elastic cases of [anisotropic-precipitate-shapes](https://github.com/TariqAliCMS/anisotropic-precipitate-shapes)
plus six new cases, run with the elastic solver and with the 2D network (same inputs, same
smooth seed).

- `ml_vs_solver_14_cases.csv`: final step of all 14 cases, symmetric network: radius, shape
  factor A4, arm/face, % of cells that differ.
- `shape_vs_step_2d.csv`: the same quantities at every saved step.
- `field_accuracy_2d.csv`: one elastic solve by solver and network on the same
  microstructure, 4 snapshots per case: displacement, strain, stress and σxx error.
- `circle_inclusion.csv`: isotropic circle (A = 1, R = 20, 40, 80 cells, 512²): displacement
  at the interface from theory, solver and network. The analytical column is the
  infinite-body value; the README figure adds the periodic-box term −f ε_in r.
- `ml_vs_solver.csv`: the eight original cases, plain network (`network`) and symmetric
  network (`network_sym`, averaged over the 8 rotations and mirrors of the square).
- `outlines_symmetric_network_v2.png`, `outlines_plain_network_v2.png`: final outlines of the
  eight original cases, solver vs network.
- `network_figures/`: the figures and the animation of the 2D repository, remade from the
  `network_sym` runs (elastic cases only).

New cases: A = 0.7, 1.5 and 6 (512², c₀ 0.30, 36000 steps); A = 3 at c₀ 0.40, A = 0.6 and
A = 5.5 at c₀ 0.45 (1024², 5000 steps). A = 6 and 5.5 are above the training range.

Networks: 4 Fourier layers, 32 channels, 20 Fourier modes kept inside a circle
(kx² + ky² < 20²), inputs h(φ) and A. All training runs start from the same smooth seed as
the test cases.

- 512² cases: trained at 128² on A = 0.2, 0.5, 1, 2.5, 4.5 (c₀ 0.30).
- 1024² star cases: trained at 256² on A = 0.5, 0.75, 1, 1.25, 1.5, 2.5, 3.5, 4.5 at
  c₀ 0.30, 0.40 and 0.45 (not every A at every c₀).
- The test values A = 0.3, 0.7, 1.5, 3.3, 6 (512²) and 0.6, 2, 3, 4, 5.5 (1024²) are not in the
  training set. A = 1 at c₀ 0.45, the isotropic test case, was left out of the 1024² set.
