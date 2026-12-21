# General 3D network (v2): full runs vs the solver

128³ grid, 3000 steps (long run 6000). For each case: final step, solver vs old network (m16) vs v2.

- `metrics_v2.csv`: per case: solver/m16/v2 radius, % cells in a different phase, max |Δc|,
  inversion-symmetry violations (cells), run times, speed-up.
- `two_ppt_volumes.txt`: volume of each precipitate in the two-precipitate case.
- Figures: `../../../figures/fig6_v2_generalisation.png`, `../../../figures/fig7_v2_outlines.png`.

The m16 column is the plain old network. With exact misfit scaling the old network gave
0.57 % (misfit 0.002) and 7.65 % (misfit 0.005).
