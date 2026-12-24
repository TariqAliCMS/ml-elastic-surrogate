# 2D solver vs network: anisotropic precipitate shapes

The eight elastic cases of [anisotropic-precipitate-shapes](https://github.com/TariqAliCMS/anisotropic-precipitate-shapes),
rerun with the 2D network in place of the elastic solver (same inputs, same smooth seed).

- `ml_vs_solver.csv`: final step of every case: radius, shape factor A4, arm/face, % of cells
  that differ, total solute. `network` = plain network, `network_sym` = network averaged over
  the 8 rotations and mirrors of the square.
- `outlines_symmetric_network.png`, `outlines_plain_network.png`: final outlines, solver vs network.
- `network_figures/`: every figure and the animation of the 2D repository, remade from the
  `network_sym` runs. The "no elasticity" case has no elastic solve, so it is the solver run.

Networks: 4 Fourier layers, 32 channels, 16 modes, inputs h(φ) and A. 512² cases: trained at
128² on A = 0.2, 0.5, 1, 2.5, 4.5 (c₀ 0.30). 1024² star cases: trained at 256² on
A = 0.75, 1.5, 2.5, 3.5, 4.5 at c₀ 0.30 and 0.40. None of the test values of A (0.3, 3.3, 2, 3, 4)
is in the training set; A = 1 is in the 512² set only.
