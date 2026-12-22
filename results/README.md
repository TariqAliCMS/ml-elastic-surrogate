# Results data

All runs: 128³ KKS phase field with coherent elasticity, one NVIDIA RTX 3090. Each case
was run with the iterative elastic solver and with the network, from the same initial state.

- `metrics.csv`: one row per case at the final step: parameters, radius (solver / network),
  cells differing, largest composition difference, solver iterations and elastic time per
  step, network elastic time per step, run times, speed-up.
- `field_accuracy.csv`: strain and displacement error of the network vs the converged
  solver, on 200 unseen random microstructures and on snapshots of growing precipitates
  with each of the 11 test materials.
- `two_precipitates_volumes.txt`: volume of each particle in the two-precipitate run,
  solver and network, every 25 steps around the time the two particles join.
- `training_loss.csv`: training loss every 2000 updates.
- `cases/<case>/parameters.txt`: every input parameter of the case.
- `cases/<case>/metrics_vs_step.csv`: radius, cells differing and largest composition
  difference at every saved step.
- `cases/<case>/comparison.png`: composition on the mid-plane z = 64 at four times
  (blue matrix to red precipitate), solver and network, and their difference on a log scale. The title lists the parameters of the case.

Cases (each changes one parameter of the reference case):

- `base`: reference case: c₀ 0.35, μp/μm 5 (μp 4000, μm 800), Az 3.3, ν 0.3, misfit 0.003,
  one precipitate of initial radius 16 cells, 3000 steps;
- `c0_0.25`, `c0_0.45`: c₀ 0.25 and 0.45;
- `long6000`: 6000 steps;
- `eps0.002`, `eps0.005`: misfit 0.002 and 0.005;
- `mup1600`, `mup8000`: μp/μm 2 and 10;
- `Az2.0`, `Az1.0`: Az 2 and 1 (isotropic), in both matrix and precipitate;
- `two_ppt`: two precipitates of initial radius 16 cells, 57 cells apart along [110].
