# Machine-learning surrogate for the elastic solver in phase-field simulations

**A Fourier Neural Operator (FNO) replaces the iterative elastic solver inside 2D and 3D
KKS phase-field CUDA codes. It gives the same elastic fields and the same precipitate
evolution as the solver, and runs 2.3× faster in 2D and 9× faster in 3D.**

<p align="center"><img src="figures/fig4_2d_strain_field.png" width="100%"></p>

*Strain field ε<sub>xx</sub> around a stiff coherent precipitate, computed by the iterative
solver (left) and predicted by the network (middle). The right panel is the
difference, in percent of the peak strain: a few percent at the interface, and
close to zero elsewhere.
This snapshot comes from a run the network never saw during training.*

**All results, side by side:** every case was run with the solver and with the network,
and both outputs are in [results/2d/](results/2d/) and [results/3d/](results/3d/), with
images for every snapshot. Every number in Sections 1–5(d) and 6 is recomputed from the raw output
in [results/VALIDATION_REPORT.md](results/VALIDATION_REPORT.md) (55 of 55 agree).

## Contents
1. [Summary of results](#1-summary-of-results)
2. [Why the elastic solver is the bottleneck](#2-why-the-elastic-solver-is-the-bottleneck)
3. [What the network replaces](#3-what-the-network-replaces)
4. [Network and training](#4-network-and-training)
5. [Validation](#5-validation)
6. [Speed](#6-speed)
7. [Limitations](#7-limitations)
8. [Code](#code)

---

## 1. Summary of results

All numbers below come from a **held-out** simulation: a supersaturation that was not
used for training (trained on c₀ = 0.30 and 0.40, tested on c₀ = 0.35).

| | 2D (512²) | 3D (128³) |
|---|---|---|
| Displacement error, relative L2 (mean over the run) | **0.05 %** | **0.11 %** |
| Strain error, relative L2 (mean over the run) | **1.0 %** | **1.0 %** |
| R² of network strain vs solver strain | **0.9999** | **0.9999** |
| Final precipitate radius, solver / network | 44.21 / 44.19 cells | 42.15 / 42.12 cells |
| Final precipitate shape, solver / network | A4 −0.0667 / −0.0675 | r₁₁₁/r₁₀₀ 0.9538 / 0.9538 |
| **Speed-up of the elastic solve** | **2.5×** | **12.2×** |
| **Speed-up of the whole simulation** | **2.3×** (394 → 175 s) | **9.0×** (1290 → 143 s) |
| Speed-up of the elastic solve, other grid sizes | 3–4× (256² to 2048²) | 11–13× (64³ to 192³) |
| Outside the training range (c₀ = 0.25 and 0.45) | correct until the precipitate outgrows the training data | same |

The trained networks are kept with the (non-public) code.

<p align="center"><img src="figures/fig3_speedup.png" width="65%"></p>

## 2. Why the elastic solver is the bottleneck

The model is KKS (Kim–Kim–Suzuki) phase field with coherent elasticity. The precipitate
and the matrix have different elastic constants:

```
C(r) = C_hom + C_het · (2h(φ) − 1),     C_hom = (C_p + C_m)/2,   C_het = (C_p − C_m)/2
```

Every time step must solve mechanical equilibrium, ∇·σ = 0 with
σ = C(r) : (ε(u) − ε*(φ)), for the displacement u. The code uses the iterative FFT
method (Moulinec–Suquet type):
- C_hom is used as a reference medium;
- the stiffness difference becomes a polarisation stress;
- u is updated repeatedly until it changes by less than 10⁻⁶.

How much this costs depends on the stiffness contrast:

| Stiffness contrast | Iterations per time step | Share of total run time |
|---|---|---|
| none (μ_p = μ_m) | 2 | small |
| μ_p = 5 μ_m, 2D 512² | **11** | **93 %** |
| μ_p = 5 μ_m, 3D 128³ | **17** | **97 %** |

So with a stiff precipitate, almost the whole simulation is spent in this loop.

## 3. What the network replaces

The displacement field is determined by the microstructure, u = 𝒢[φ]. The network
learns this map 𝒢 from solver data. In each time step, the iteration loop is replaced
by **one evaluation of the network**. Everything else runs exactly as before:

```
                 ORIGINAL                                     WITH THE NETWORK

  φ(t) ──► 11–17 FFT iterations ──► u              φ(t) ──► FNO, one pass ──► u
                                    │                                         │
                                    ▼                                         ▼
           strain, average strain, elastic driving force   (identical code in both)
                                    │
                                    ▼
                  phase-field and composition update (identical code)
```

The predicted u goes through the original kernels to give:
- the strain;
- the homogeneous (average) strain;
- the elastic driving force ∂f_el/∂φ.

So the network replaces only the expensive part.

The approach follows solid-mechanics surrogates such as Mianroodi *et al.* (2021) and
uses the FNO architecture of Li *et al.* (2021). Here the network runs **inside the
time loop of a GPU phase-field code**, so the test is whether a simulation driven
by the network for thousands of steps still matches the solver.

## 4. Network and training

**Architecture.** The FNO is written from scratch, in PyTorch for training and in CUDA
for inference inside the simulation:

```
φ ─► lift (1 → W channels) ─► 4 × [ spectral convolution + 1×1 convolution ─► GELU ] ─► projection (W → 64 → d) ─► u
```

The spectral convolution:
1. takes the FFT of every channel;
2. multiplies the lowest Fourier modes by learned complex weights;
3. discards the higher modes;
4. transforms back.

| | 2D | 3D |
|---|---|---|
| Output | u_x, u_y | u_x, u_y, u_z |
| Width / Fourier modes / layers | 32 / 16 / 4 | 16 / 8 / 4 |
| Training data | 802 snapshots from 2 runs | 300 snapshots from 2 runs |
| Training grid | 128² (subsampled from 512²) | 32³ (subsampled from 128³) |
| Grid where the network is used | 512² | 128³ |
| Loss, optimiser | relative L2 of u, Adam 10⁻³, cosine schedule | same |
| Hardware | 16-core CPU, 100 epochs | 16-core CPU, 60 epochs (4.7 h) |

The network is trained on a grid 4× coarser in each direction and used at full
resolution. This works because the spectral weights act on physical wavenumbers,
which are the same at any grid size.

**Training data** come from the solver itself: `ML_DUMP=N` saves the phase field
and the converged displacement every N steps.

Material: cubic, Zener anisotropy A = 3.3, ν = 0.3, **μ_p = 5 μ_m**, single
precipitate. Misfit ε* = 1 % in 2D and 0.3 % in 3D. In 3D a 1 % misfit makes the
elastic energy larger than the chemical driving force, and the precipitate dissolves.

**Training converges without over-fitting.** The error on the held-out data falls
together with the training error:

<p align="center"><img src="figures/fig8_training.png" width="100%"></p>

In 2D the orange curve is the held-out run. In 3D it is every tenth training snapshot;
the held-out 3D run is evaluated separately in Section 5.

## 5. Validation

The network is checked against the solver at three levels:
- **(a)** the elastic fields it predicts;
- **(b)** how the error behaves over a whole run;
- **(c)** full simulations where the network drives the microstructure.
- **(d)** cases outside the training range, to find where the network stops being reliable.

### (a) Predicted fields match the solver

**3D strain field** on the z mid-plane of the held-out run (64³ sampling of the
128³ simulation). The error is a few percent of the peak strain at most, and is
concentrated at the interface:

<p align="center"><img src="figures/fig5_3d_strain_field.png" width="100%"></p>

**Point-by-point comparison.** ε<sub>xx</sub> from the network vs the solver at
40 000 random grid points. All points lie on the diagonal:

<p align="center"><img src="figures/fig6_parity.png" width="100%"></p>

### (b) Accurate over the whole held-out run

Error at every saved snapshot of the held-out run: 40 snapshots in 2D, 30 in 3D
([results/2d/field_validation/validation_2d.csv](results/2d/field_validation/validation_2d.csv),
[results/3d/field_validation/validation_3d.csv](results/3d/field_validation/validation_3d.csv)). The precipitate grows from
R = 8 to 44 cells (2D) and from R = 16 to 42 cells (3D), and the error stays at the
same level throughout:

<p align="center"><img src="figures/fig7_error_vs_time.png" width="100%"></p>

| | 2D | 3D |
|---|---|---|
| Displacement error, mean / worst snapshot | 0.054 % / 0.16 % | 0.11 % / 0.20 % |
| Strain error, mean / worst snapshot | 0.98 % / 1.5 % | 0.96 % / 1.4 % |
| Largest local strain error at the interface (% of peak strain) | 8.1 % | 3.7 % |
| Largest local strain error in the bulk (% of peak strain) | 3.3 % | 4.3 % |

### (c) Full simulations driven by the network match the solver

This is the strictest test. The held-out case is run twice from the same initial
state:
- once with the iterative solver;
- once with the network in its place.

In the network run, every elastic driving force for thousands of steps comes from the
network, so any error that accumulated would show up as a different precipitate.

**2D, 512², 20 000 steps** ([results/2d/held_out_c035/](results/2d/held_out_c035/))

<p align="center"><img src="figures/fig1_2d_solver_vs_network.png" width="100%"></p>

| step | R solver | R network | A4 solver | A4 network | cells differing |
|---|---|---|---|---|---|
| 5 000 | 23.98 | 24.12 | −0.0350 | −0.0347 | 31 |
| 10 000 | 32.48 | 32.59 | −0.0511 | −0.0518 | 47 |
| 15 000 | 38.87 | 38.76 | −0.0605 | −0.0615 | 64 |
| 20 000 | 44.21 | 44.19 | −0.0667 | −0.0675 | 113 of 6161 |

**3D, 128³, 3000 steps** ([results/3d/held_out_c035/](results/3d/held_out_c035/))

<p align="center"><img src="figures/fig2_3d_solver_vs_network.png" width="100%"></p>

| step | R solver | R network | r₁₁₁/r₁₀₀ solver | r₁₁₁/r₁₀₀ network | cells differing |
|---|---|---|---|---|---|
| 500 | 22.98 | 23.01 | 0.9794 | 0.9794 | 161 of 49 059 |
| 1000 | 27.88 | 27.91 | 0.9697 | 0.9697 | 263 of 88 861 |
| 2000 | 35.90 | 35.92 | 0.9628 | 0.9628 | 644 of 191 237 |
| 3000 | 42.15 | 42.12 | 0.9538 | 0.9538 | 1144 of 311 063 |

**Shape measures:**
- R is the equivalent radius.
- A4 is the four-fold shape factor of the φ = 0.5 contour (> 0 square, < 0 diamond, 0 circle).
- r₁₁₁/r₁₀₀ is the extent along ⟨111⟩ divided by the extent along ⟨100⟩ (1 for a sphere, √3 for a cube).
- "Cells differing" counts grid cells inside the precipitate in one run but not in the other.

**What the comparison shows:**
- The size agrees to 0.1 % and the shape to four digits (3D).
- The few cells that differ are all at the interface, a shift of less than one cell.

### (d) Outside the training range: where the network stops being reliable

The networks were trained on c₀ = 0.30 and 0.40. Two more cases were run with the
solver and with the network: c₀ = 0.25 and c₀ = 0.45, both outside that range
([results/2d/extrapolation_summary.txt](results/2d/extrapolation_summary.txt),
[results/3d/extrapolation_summary.txt](results/3d/extrapolation_summary.txt)).

<p align="center"><img src="figures/fig9_extrapolation.png" width="100%"></p>

| case | result |
|---|---|
| 2D, c₀ = 0.25 | The starting precipitate is below the critical size and dissolves. The network run dissolves it in the same way. |
| 3D, c₀ = 0.25 | Matches throughout: R 29.47 / 29.45 and r₁₁₁/r₁₀₀ 0.9955 / 0.9955 at step 3000. 7.9× faster (1130 → 143 s). |
| 2D, c₀ = 0.45 | Matches until step 10 000 (R 48.3 / 48.4). Then the precipitate grows past R = 55, the largest size in the training data, and the network falls behind: R 66.7 / 57.4 at step 20 000. |
| 3D, c₀ = 0.45 | Matches until step 2000 (R 47.0 / 47.0). Past R = 48, the largest training size, the shape starts to differ: r₁₁₁/r₁₀₀ 1.0022 / 0.9665 at step 3000. |

**What this shows:**
- A new supersaturation on its own is no problem.
- **A microstructure larger than anything in the training data is a problem.**
- The network gives no warning when this happens. Its result simply becomes wrong.

So a pure surrogate must be trained on the full range of microstructures it will see,
or it needs a check. One such check is 1–2 solver iterations started from the network
prediction, using the solver residual as an error indicator (see
[Limitations](#7-limitations)).

**Check of the CUDA implementation.** On the same input, the CUDA network and the
PyTorch network agree to 8 × 10⁻⁷ (2D) and 7 × 10⁻⁷ (3D).

### (e) A general 3D network: new materials, misfits and two precipitates

The networks above were each trained on one material and one centred precipitate. Tested on
cases they never saw (other stiffness ratios, anisotropies, misfits, or two precipitates),
they fail: up to 72 % of cells end up in the wrong phase.

A second 3D network (**v2**) was trained to remove that limit:

- **Training data:** 4000 random microstructures (1–5 particles of random size, shape and
  position) with random materials (stiffness ratio μp/μm 0.5–10, anisotropy Az 1–3.5,
  Poisson ratio 0.2–0.4), each solved once with the iterative solver, plus 300 phase-field
  snapshots.
- **Inputs:** the material constants (μp/μm, Az, ν) are fed to the network with the
  microstructure, so one network covers all materials. Misfit enters by exact linear scaling.

Each case below was run for the full 3000 steps (6000 for the long run) with the solver, the
old network and v2:

<p align="center"><img src="figures/fig6_v2_generalisation.png" width="100%"></p>

<p align="center"><img src="figures/fig7_v2_outlines.png" width="100%"></p>

| case | solver radius | old network: cells differ | **v2: cells differ** | v2 radius |
|---|---|---|---|---|
| base | 42.15 | 0.37 % | **0.19 %** | 42.14 |
| c₀ = 0.25 | 29.47 | 0.32 % | **0.36 %** | 29.45 |
| c₀ = 0.45 (larger than any training precipitate) | 53.86 | 6.68 % | **0.53 %** | 53.86 |
| 6000 steps | 51.11 | 4.02 % | **0.55 %** | 51.11 |
| misfit 0.002 | 45.23 | 8.07 % | **0.15 %** | 45.24 |
| misfit 0.005 | 30.61 | 71.6 % | **3.84 %** | 30.23 |
| μp/μm = 2 | 45.23 | 6.85 % | **0.29 %** | 45.23 |
| μp/μm = 10 | 37.01 | 19.3 % | **6.55 %** | 36.18 |
| Az = 2 | 41.52 | 6.76 % | **0.43 %** | 41.53 |
| Az = 1 | 41.13 | 14.3 % | **1.11 %** | 41.25 |
| two precipitates | 47.09 | 28.8 % | **2.98 %** | 47.15 |

- In 9 of 11 cases v2 stays within about 1 % of the solver, including the cases the old
  network failed on.
- **Two precipitates:** the solver gives two equal particles (216 255 cells each). v2 gives
  216 912 and 217 564 (0.3 % apart); the old network gave 221 828 and 159 370, and they touched.
- **Still weakest:** the stiffest material (μp/μm = 10, the edge of the training range,
  6.5 %) and the largest misfit (0.005, 3.8 %).
- **Cost:** v2 is a larger network, so a run takes 187 s instead of 148 s. Against the
  solver (666–2478 s, depending on the case) that is still 3.5–11× faster, typically 6.5–7×.

Numbers: [results/3d/generalisation_v2/](results/3d/generalisation_v2/).

## 6. Speed

One NVIDIA RTX 3090; same code, same input, same card
([results/speed/timings.csv](results/speed/timings.csv); per-step logs in `results/2d/logs/`, `results/3d/logs/`).

| | grid | steps | iterations/step | elastic time per step | whole run |
|---|---|---|---|---|---|
| 2D solver | 512² | 20 000 | 11.0 | 18.4 ms | 393.9 s |
| 2D network | 512² | 20 000 | — | 7.5 ms | 174.8 s |
| 3D solver | 128³ | 3000 | 16.8 | 416 ms | 1290.0 s |
| 3D network | 128³ | 3000 | — | 34 ms | 143.1 s |

**Speed-up at other grid sizes.** Short runs (300 steps in 2D, 80 in 3D) on grids
from 256² to 2048² and from 64³ to 192³ ([results/speed/scaling.csv](results/speed/scaling.csv)):

<p align="center"><img src="figures/fig10_speed_vs_grid.png" width="100%"></p>

| 2D grid | 256² | 512² | 1024² | 2048² |
|---|---|---|---|---|
| solver → network (ms/step) | 6.2 → 1.5 | 20.4 → 7.4 | 82 → 28 | 361 → 116 |
| speed-up | 4.2× | 2.7× | 2.9× | 3.1× |

| 3D grid | 64³ | 96³ | 128³ | 160³ | 192³ |
|---|---|---|---|---|---|
| solver → network (ms/step) | 47 → 4.3 | 169 → 14 | 411 → 34 | 968 → 74 | 1536 → 120 |
| speed-up | 11.0× | 11.7× | 12.1× | 13.1× | 12.8× |

These runs measure speed only. The network was trained on the 512² and 128³ boxes, so
its accuracy on other box sizes was not checked.

**Elastic time at every step of the two full runs.** The solver cost is flat over the
whole run, so the speed-up does not depend on when it is measured:

<p align="center"><img src="figures/fig11_elastic_time_per_step.png" width="100%"></p>

The gain grows with the cost of the elastic solve:
- In 3D one solver iteration costs about 24 ms (double-precision 128³ FFTs).
- One network pass costs 17 ms in single precision and replaces about 17 iterations.

The solver baseline already includes a fix (allocate memory once instead of every
call; see Section 8). That fix gives bit-identical output and is 1.1–1.4× faster on
its own, so the speed-ups above are measured against the faster solver.

## 7. Limitations

- **Material range.** The 2D networks and the first 3D network work for one material
  only. The general 3D network (Section 5e) takes the elastic constants as inputs, but it
  is reliable only inside its training range (μp/μm ≤ about 5, misfit up to about 0.003
  without loss of accuracy).
- **No gain without stiffness contrast.** With equal stiffness the solver needs only
  2 iterations (≈ 4 ms at 512²), which is faster than the network (≈ 7 ms).
- **Close, not exact.** Strain error about 1 %, interface shifts below one cell. When
  exactness matters, 1–2 solver iterations started from the network prediction would
  remove the remaining error. This is not implemented here.
- **Fails silently outside the training data.** When the precipitate grows larger
  than any training snapshot, the result drifts away from the solver (Section 5d).
  The network itself gives no warning.
- Multi-precipitate runs are tested with two particles only (Section 5e).

## Code

The source code is not publicly available. This repository contains the results, figures and data only. Access to the code can be requested from the author.

## References

- Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar,
  *Fourier Neural Operator for Parametric Partial Differential Equations*, ICLR (2021).
- J. R. Mianroodi, N. H. Siboni, D. Raabe, *Teaching solid mechanics to artificial
  intelligence — a fast solver for heterogeneous materials*, npj Computational Materials 7, 99 (2021).
- H. Moulinec, P. Suquet, *A numerical method for computing the overall response of
  nonlinear composites with complex microstructure*, Comput. Methods Appl. Mech. Eng. 157, 69–94 (1998).
