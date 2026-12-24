# 2D solver vs network: anisotropic precipitate shapes

The eight elastic cases of [anisotropic-precipitate-shapes](https://github.com/TariqAliCMS/anisotropic-precipitate-shapes),
rerun with the 2D network in place of the elastic solver (same inputs, same smooth seed).

- `ml_vs_solver.csv`: final step of every case: radius, shape factor A4, arm/face, % of cells
  that differ, total solute. `network` = plain network, `network_sym` = network averaged over
  the 8 rotations and mirrors of the square.
- `outlines_symmetric_network_v2.png`, `outlines_plain_network_v2.png`: final outlines, solver vs network.
- `network_figures/`: the figures and the animation of the 2D repository, remade from the
  `network_sym` runs (elastic cases only).

Networks: 4 Fourier layers, 32 channels, 20 Fourier modes kept inside a circle
(kx² + ky² < 20²), inputs h(φ) and A. All training runs start from the same smooth seed as
the test cases.

- 512² cases: trained at 128² on A = 0.2, 0.5, 1, 2.5, 4.5 (c₀ 0.30).
- 1024² star cases: trained at 256² on A = 0.5, 0.75, 1, 1.25, 1.5, 2.5, 3.5, 4.5 at
  c₀ 0.30, 0.40 and 0.45 (not every A at every c₀).
- The test values A = 0.3, 3.3, 2, 3, 4 are not in the training set. A = 1 at c₀ 0.45, the
  isotropic test case, was left out of the 1024² set.
