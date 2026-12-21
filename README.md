# Machine-learning surrogate for the elastic solver in 3D phase-field simulations

**A Fourier Neural Operator (FNO) replaces the iterative elastic solver inside a 3D KKS
phase-field CUDA code. One network covers a range of materials (stiffness ratio,
elastic anisotropy, Poisson ratio and misfit) and any number of precipitates. In full
3D simulations it reproduces the solver's microstructure, typically to within 1 % of the
cells, and runs 3.5–11× faster (typically about 7×).**

<p align="center"><img src="figures/fig1_two_precipitates.png" width="100%"></p>

*Two coherent precipitates after 3000 time steps (128³, composition on the mid-plane),
computed with the iterative elastic solver (left) and with the network in its place
(middle). The two runs differ only in a thin band at the interfaces (right). Neither this
geometry nor this run was used for training.*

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

Eleven full 3D simulations (128³) were run twice from the same initial state, once with
the iterative solver and once with the network. None of these runs was used for training.

| | |
|---|---|
| Cases within about 1 % of the solver (cells in the wrong phase at the final step) | **9 of 11** |
| Reference case: final radius, solver / network | 42.15 / 42.14 cells (0.19 % of cells differ) |
| Two precipitates: volumes, solver / network | 216 255 + 216 255 / 216 912 + 217 564 cells |
| Strain error on 200 unseen random microstructures (1–5 particles, random material) | **1.94 %** |
| Strain error on the microstructures of the 11 test runs | **0.35–2.8 %** |
| Elastic solve per time step, solver / network | 208–674 ms / **48.5 ms** |
| **Speed-up of the whole simulation** | **3.5–11×, typically 6.5–7×** |
| Weakest cases | stiffness ratio 10 (6.5 % of cells differ), misfit 0.005 (3.8 %) |

The trained network is kept with the (non-public) code.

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

In 3D one iteration costs about 25 ms at 128³ (double-precision FFTs), and the number of
iterations grows with the stiffness contrast:

| Stiffness ratio μp/μm | Iterations per time step | Elastic time per step |
|---|---|---|
| 2 | 8.0 | 208 ms |
| 5 | 16.8 | 417 ms |
| 10 | 27.6 | 674 ms |

With a stiff precipitate almost the whole simulation is spent in this loop.

## 3. What the network replaces

The displacement field is determined by the microstructure and the material,
u = 𝒢[φ; material]. The network learns this map 𝒢 from solver data. In each time step
the iteration loop is replaced by **one evaluation of the network**. Everything else runs
exactly as before:

```
                 SOLVER                                       NETWORK

  φ(t) ──► 8–28 FFT iterations ──► u        φ(t), material ──► FNO, one pass ──► u
                                   │                                             │
                                   ▼                                             ▼
           strain, average strain, elastic driving force   (identical code in both)
                                   │
                                   ▼
                 phase-field and composition update (identical code)
```

The predicted u goes through the original kernels to give the strain, the homogeneous
(average) strain and the elastic driving force ∂f_el/∂φ. So the network replaces only the
expensive part.

The approach follows solid-mechanics surrogates such as Mianroodi *et al.* (2021) and
uses the FNO architecture of Li *et al.* (2021). Here the network runs **inside the time
loop of a GPU phase-field code**, so the test is whether a simulation driven by the
network for thousands of steps still matches the solver.

## 4. Network and training

**Architecture.** The FNO is written from scratch, in PyTorch for training and in CUDA
for inference inside the simulation. It maps the input fields to the displacement in
four steps:

<p align="center"><img src="figures/fig0_fno_architecture.png" width="100%"></p>

The equations of each step:

*Step 1 — input.* At every grid point **x** the network gets the interpolated phase field
and the three material constants, which are the same at every point:

<p align="center"><img src="figures/equations/eq_1b76bb83.png" width="354"></p>

Each entry is shifted and scaled to zero mean and unit variance over the training data.

*Step 2 — lifting.* A 1 × 1 convolution (the same linear map at every point) raises the
4 inputs to d = 24 channels:

<p align="center"><img src="figures/equations/eq_eec4236c.png" width="300"></p>

*Step 3 — four Fourier layers* (ℓ = 0, 1, 2, 3). Each layer adds a global part, computed
in Fourier space, to a local part, computed point by point:

<p align="center"><img src="figures/equations/eq_157675bd.png" width="586"></p>

- 𝓕 is the 3D FFT of each channel; **k** = (k<sub>x</sub>, k<sub>y</sub>, k<sub>z</sub>) is the wavevector.
- W<sub>ℓ</sub> (24 × 24 real) and w<sub>ℓ</sub> are the weights and bias of the local 1 × 1 convolution.
- R<sub>ℓ</sub>(**k**) (24 × 24 complex) is a learned matrix for every kept wavevector.
- σ is the GELU activation; it is not applied after the last layer.

Only the lowest Fourier modes are kept; R<sub>ℓ</sub> is zero for all others
(k<sub>z</sub> ≥ 0 only, because the field is real and negative k<sub>z</sub> follow by symmetry):

<p align="center"><img src="figures/equations/eq_6cf7b1df.png" width="468"></p>

*Step 4 — projection* back to the three displacement components, again point by point:

<p align="center"><img src="figures/equations/eq_4584c504.png" width="540"></p>

**Misfit.** Elasticity is linear, so u is proportional to the misfit ε\*. The network is
trained at ε\*<sub>0</sub> = 0.003 and its output is scaled exactly for any other misfit
(u<sub>s</sub> is the scale of the displacement in the training data):

<p align="center"><img src="figures/equations/eq_33f4d126.png" width="157"></p>

So **one network covers all materials and misfits**. It has 31.9 million real
parameters, almost all of them in the R<sub>ℓ</sub> (4 layers × 24 × 24 × 24 × 24 × 12 complex
numbers).

**Training data.** Every sample is one converged solve of the real solver:

| | |
|---|---|
| Random microstructures | 4000: 1–5 particles, radius 8–60 cells, superellipsoids (from spheres to near-cubes), aligned, tilted or randomly rotated, centred or anywhere in the periodic box |
| Random materials | stiffness ratio μp/μm 0.5–10 (log-uniform), Zener anisotropy Az 1–3.5, Poisson ratio ν 0.2–0.4, misfit 0.003 |
| Phase-field snapshots | 300, from two growing precipitates (c₀ = 0.30 and 0.40, μp/μm = 5, Az = 3.3) |
| Grid | solved at 128³, stored and trained at 64³ (used at 128³ in the simulation) |
| Cost of the data | 2.4–2.6 s per sample on one RTX 3090 (11–14 solver iterations) |

**Training.** The loss compares the network (N) with the converged solver (S), for the
displacement and for the strain, each as a relative L2 error:

<p align="center"><img src="figures/equations/eq_c8a8c17b.png" width="529"></p>

The strain term matters because the elastic driving force depends on the strain, the
derivative of u, which a displacement-only loss does not constrain well. The gradient is
taken by periodic central differences. Each sample is given a random one of the 48 cubic symmetry operations
(mirrors and axis swaps) so that the network learns the symmetry of the problem. Adam with
a one-cycle schedule (peak 10⁻³), 20 000 updates, batch 4: **23 minutes on one RTX 3090**
([results/training_loss.csv](results/training_loss.csv)).

The network is trained on a grid 2× coarser in each direction and used at full
resolution. This works because the spectral weights act on physical wavenumbers, which
are the same at any grid size.

## 5. Validation

The network is checked against the solver at two levels:
- **(a)** the elastic field it predicts for a given microstructure;
- **(b)** full simulations where the network drives the microstructure for thousands of
  steps.

### (a) Predicted fields match the solver

Relative L2 error of the strain, network vs converged solver
([results/field_accuracy.csv](results/field_accuracy.csv)):
- **left:** 200 random microstructures and materials that were not used for training;
- **right:** snapshots of the 11 test runs below, each with its own material.

| microstructures | samples | strain error |
|---|---|---|
| **unseen random, all** | 200 | **1.94 %** (90 % of samples below 3.47 %) |
| unseen random, 1 precipitate | 62 | 1.61 % |
| unseen random, 2 precipitates | 56 | 1.82 % |
| unseen random, 3 precipitates | 41 | 2.29 % |
| unseen random, 4 precipitates | 21 | 1.93 % |
| unseen random, 5 precipitates | 20 | 2.56 % |
| test run: reference | 6 snapshots | 0.35 % |
| test run: c₀ = 0.25 / 0.45 | 6 + 6 | 0.37 % / 0.66 % |
| test run: 6000 steps | 12 | 0.56 % |
| test run: misfit 0.002 / 0.005 | 6 + 6 | 0.40 % / 0.59 % |
| test run: μp/μm = 2 / 10 | 6 + 6 | 0.71 % / 1.45 % |
| test run: Az = 2 / 1 | 6 + 6 | 0.85 % / 1.93 % |
| test run: two precipitates | 6 | 2.82 % |

- On unseen random microstructures the strain error is 1.94 % on average, and the
  displacement error 1.43 %.
- The error grows only slowly with the number of particles: 1.6 % for one, 2.6 % for five.
- On the microstructures of the test runs it is 0.35–1.9 % for one precipitate and 2.8 %
  for two.

### (b) Full simulations driven by the network match the solver

This is the strictest test. Each case is run twice from the same initial state, once with
the iterative solver and once with the network in its place. In the network run every
elastic driving force for 3000 steps (6000 for the long run) comes from the network, so
any error that accumulated would show up as a different precipitate.

The reference case is c₀ = 0.35, μp/μm = 5, Az = 3.3, ν = 0.3, misfit 0.003, one
precipitate of initial radius 16 cells. Each other case changes one thing:

| case | changed | solver R | network R | cells differ | run time solver → network | speed-up |
|---|---|---|---|---|---|---|
| reference | – | 42.15 | 42.14 | **0.19 %** | 1294 → 187 s | 6.9× |
| c₀ = 0.25 | supersaturation | 29.47 | 29.45 | **0.36 %** | 1134 → 187 s | 6.1× |
| c₀ = 0.45 | supersaturation | 53.86 | 53.86 | **0.53 %** | 1357 → 188 s | 7.2× |
| 6000 steps | run length | 51.11 | 51.11 | **0.55 %** | 2477 → 374 s | 6.6× |
| misfit 0.002 | misfit | 45.23 | 45.24 | **0.15 %** | 1240 → 188 s | 6.6× |
| misfit 0.005 | misfit | 30.61 | 30.23 | **3.84 %** | 1223 → 188 s | 6.5× |
| μp/μm = 2 | stiffness ratio | 45.23 | 45.23 | **0.29 %** | 666 → 188 s | 3.5× |
| μp/μm = 10 | stiffness ratio | 37.01 | 36.18 | **6.55 %** | 2064 → 188 s | 11.0× |
| Az = 2 | anisotropy | 41.52 | 41.53 | **0.43 %** | 1274 → 188 s | 6.8× |
| Az = 1 | anisotropy (isotropic) | 41.13 | 41.25 | **1.11 %** | 1263 → 188 s | 6.7× |
| two precipitates | geometry (two particles along [110]) | 47.09 | 47.15 | **2.98 %** | 1281 → 187 s | 6.8× |

- R is the equivalent radius in cells (for two precipitates, of the total volume).
- "Cells differ" counts grid cells inside the precipitate (φ > 0.5) in one run but not in
  the other, as a percentage of the precipitate volume in the solver run.

**Precipitate outlines at the final step** (mid-plane z = 64): solver black, network blue.

<p align="center"><img src="figures/fig2_outlines.png" width="100%"></p>

**Size over the whole run.** The network follows the solver from the first to the last
step; only the stiffest case (μp/μm = 10) drifts, by about 2 % in radius at step 3000:

<p align="center"><img src="figures/fig3_radius_vs_step.png" width="100%"></p>

**Two precipitates.** The solver gives two identical particles of 216 255 cells each. The
network gives 216 912 and 217 564 cells: both within 0.6 % of the solver, and within 0.3 %
of each other. The gap between them, where their elastic fields interact, is reproduced
(figure at the top).

**Every case in detail:** [results/cases/](results/cases/) has, for each run, the
composition on the mid-plane at four times for the solver and the network with their
difference, and a table of radius, cells differing and largest composition difference at
every saved step.

## 6. Speed

One NVIDIA RTX 3090; same code, same input, same card
([results/metrics.csv](results/metrics.csv)).

| | elastic time per step | whole run (3000 steps) |
|---|---|---|
| solver, μp/μm = 2 | 208 ms (8.0 iterations) | 666 s |
| solver, μp/μm = 5 | 394–439 ms (14.7–17.8 iterations) | 1134–1357 s |
| solver, μp/μm = 10 | 674 ms (27.6 iterations) | 2064 s |
| **network, any material** | **48.5 ms** | **187–188 s** |

The network costs the same for every material. The solver gets slower as the stiffness
contrast grows, so the gain grows with it: 3.5× at μp/μm = 2, about 7× at 5 and 11× at 10.

The solver baseline already allocates its work memory once per run instead of once per
call (bit-identical output), so the speed-ups are measured against the faster version of
the solver.

## 7. Limitations

- **Accuracy falls at the edge of the training range.** Stiffness ratio 10 (the largest
  in the training data) gives 6.5 % of cells differing, and misfit 0.005 gives 3.8 %.
  Inside the range (μp/μm up to about 5, misfit up to 0.003) the result stays within about
  1 %.
- **Close, not exact.** Strain error about 1–2 %, interface shifts below one cell. When
  exactness matters, a few solver iterations started from the network prediction would
  remove the remaining error. This is not implemented here.
- **No warning outside the training data.** The network gives no error estimate of its
  own; a check with the solver residual would be needed for production use.
- **Both phases share Az and ν.** The training materials differ in stiffness ratio only;
  a precipitate with its own anisotropy or Poisson ratio was not tested.
- **Tested at 128³ with up to two precipitates in full runs** (up to five in the field
  test of Section 5a).
- **Little gain without stiffness contrast.** At μp/μm = 2 the solver needs only 8
  iterations and the network is 3.5× faster; with equal stiffness the solver needs 2 and
  would be faster than the network.

## Code

The source code is not publicly available. This repository contains the results, figures and data only. Access to the code can be requested from the author.

## References

- Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar,
  *Fourier Neural Operator for Parametric Partial Differential Equations*, ICLR (2021).
- J. R. Mianroodi, N. H. Siboni, D. Raabe, *Teaching solid mechanics to artificial
  intelligence — a fast solver for heterogeneous materials*, npj Computational Materials 7, 99 (2021).
- H. Moulinec, P. Suquet, *A numerical method for computing the overall response of
  nonlinear composites with complex microstructure*, Comput. Methods Appl. Mech. Eng. 157, 69–94 (1998).
