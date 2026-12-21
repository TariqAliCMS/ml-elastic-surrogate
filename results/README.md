# Results data

All runs: 128³ KKS phase field with coherent elasticity, one NVIDIA RTX 3090. Each case
was run with the iterative elastic solver and with the network, from the same initial state.

| file | content |
|---|---|
| `metrics.csv` | one row per case at the final step: parameters, radius (solver / network), cells differing, largest composition difference, solver iterations and elastic time per step, network elastic time per step, run times, speed-up |
| `field_accuracy.csv` | strain and displacement error of the network vs the converged solver, on 200 unseen random microstructures and on snapshots of the 11 test runs |
| `two_precipitates_volumes.txt` | volume of each particle in the two-precipitate run, solver and network |
| `training_loss.csv` | training loss every 2000 updates |
| `cases/<case>/metrics_vs_step.csv` | radius, cells differing and largest composition difference at every saved step |
| `cases/<case>/comparison.png` | composition on the mid-plane z = 64 at four times: solver, network, difference |

Cases: `base` (reference: c₀ 0.35, μp/μm 5, Az 3.3, ν 0.3, misfit 0.003), `c0_0.25`, `c0_0.45`,
`long6000`, `eps0.002`, `eps0.005`, `mup1600` (μp/μm 2), `mup8000` (μp/μm 10), `Az2.0`, `Az1.0`, `two_ppt`.
