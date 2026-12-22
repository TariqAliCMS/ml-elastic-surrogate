# Machine-learning surrogate for the elastic solver in 3D phase-field simulations

**A Fourier Neural Operator (FNO) replaces the iterative elastic solver inside a 3D KKS
phase-field CUDA code. One network covers a range of materials (stiffness ratio,
elastic anisotropy, Poisson ratio and misfit) and any number of precipitates. In full
3D simulations it reproduces the solver's microstructure, typically to within 1 % of the
cells, and runs 3.5–11.7× faster (typically about 7×).**

<p align="center"><img src="figures/fig1_two_ppt_rdbu.png" width="100%"></p>

*Two coherent precipitates after 3000 time steps (128³, mid-plane), computed with the
iterative elastic solver (left) and with the network in its place (middle). Colour: composition,
from blue (depleted matrix) to red (precipitate); the colour scale is stretched in the
matrix range 0.04–0.14 so that the diffusion field around the particles is visible. Right: the composition difference between the two runs, on a log scale. The particles grow towards each other; in the network run they have just
joined at the neck, in the solver run they join about 150 steps later. Elsewhere the
difference is large only in a thin band at the interfaces; in the matrix it is 0.001–0.01. Neither this geometry nor this
run was used for training.*

## Contents
1. [Summary of results](#1-summary-of-results)
2. [Method](#2-method)
3. [Validation](#3-validation)
4. [Speed](#4-speed)
5. [Limitations](#5-limitations)
6. [Code](#code)

---

## 1. Summary of results

The network was tested in 11 full 3D simulations that it never saw during training. Each
was run once with the solver and once with the network, starting from the same state.

- **Same microstructure.** In 8 of the 11 runs the precipitates match the solver to
  within 1 % of the cells, and in all 11 to within 3 %. The final radius agrees to
  within 1 % in every run.
- **Any material, any number of particles.** One network handles different stiffness,
  anisotropy and misfit, and two interacting precipitates.
- **About 7× faster** for the whole simulation (3.5× to 11.7×, depending on the material).
- **Least accurate** for the stiffest precipitate, at the edge of the training range, and
  for two precipitates, which join about 150 steps (5 % of the run) earlier with the
  network than with the solver.

The details are in [Validation](#3-validation) and [Speed](#4-speed). The trained network
is kept with the (non-public) code.

## 2. Method

### 2.1 Elasticity in the phase-field model

The model is KKS (Kim–Kim–Suzuki) phase field with coherent elasticity. The stiffness
changes smoothly from the matrix (C<sub>m</sub>) to the precipitate (C<sub>p</sub>) through the
interpolation function h(φ), and the precipitate carries an eigenstrain (misfit) ε\*:

<p align="center"><img src="figures/equations/eq_e1fbe54d.png" width="442"></p>

At every time step the displacement u must satisfy mechanical equilibrium:

<p align="center"><img src="figures/equations/eq_1c83bd4f.png" width="551"></p>

The strain from u gives the elastic driving force ∂f<sub>el</sub>/∂φ, which enters the
phase-field equation.

### 2.2 Why the solver is slow

The code solves the equilibrium equation with the iterative FFT method of Moulinec and
Suquet: the mean stiffness is a reference medium, the stiffness difference becomes a
polarisation stress, and u is updated until it changes by less than 10⁻⁶. One iteration
costs about 25 ms at 128³, and a stiffer precipitate needs more iterations:

- μp/μm = 2: 8 iterations, 207 ms per time step;
- μp/μm = 5: 17 iterations, 423 ms per time step;
- μp/μm = 10: 30 iterations, 722 ms per time step.

With a stiff precipitate, almost the whole simulation is spent in this loop.

### 2.3 Idea: learn the solver

The displacement depends only on the microstructure and the material:
u = 𝒢[h(φ); μp/μm, Az, ν, ε\*]. A Fourier Neural Operator (FNO; Li *et al.*, 2021) is
trained to approximate 𝒢. In the simulation the iteration loop is replaced by **one pass
of the network**; the strain, the driving force and the phase-field and composition
updates use the original code unchanged.

### 2.4 Network architecture

<p align="center"><img src="figures/fig0_network_diagram.png" width="100%"></p>

**Step 1 — input.** At every grid point the network gets the phase field and the three
material constants (each normalised to zero mean and unit variance):

<p align="center"><img src="figures/equations/eq_1b76bb83.png" width="354"></p>

**Step 2 — lifting** to 24 channels by a 1 × 1 convolution (the same linear map at every
point):

<p align="center"><img src="figures/equations/eq_eec4236c.png" width="300"></p>

**Step 3 — four Fourier layers** (ℓ = 0, 1, 2, 3). Each layer adds a global part, done in
Fourier space, to a local part, done point by point:

<p align="center"><img src="figures/equations/eq_157675bd.png" width="586"></p>

- 𝓕 is the 3D FFT of each channel and **k** the wavevector;
- R<sub>ℓ</sub>(**k**) is a learned complex 24 × 24 matrix for each kept wavevector;
- W<sub>ℓ</sub>, w<sub>ℓ</sub> are the weights and bias of the local 1 × 1 convolution;
- σ is the GELU activation (not applied after the last layer).

Only the lowest 12 Fourier modes per direction are kept; R<sub>ℓ</sub> is zero for all others:

<p align="center"><img src="figures/equations/eq_6cf7b1df.png" width="468"></p>

**Step 4 — projection** to the three displacement components:

<p align="center"><img src="figures/equations/eq_4584c504.png" width="540"></p>

**Step 5 — misfit.** u is linear in the misfit, so the output is scaled exactly from the
training misfit ε\*<sub>0</sub> = 0.003 to any other (u<sub>s</sub> is the displacement scale of the
training data):

<p align="center"><img src="figures/equations/eq_33f4d126.png" width="157"></p>

So one network covers all materials and misfits. It has 31.9 million parameters, almost
all in the R<sub>ℓ</sub>.

### 2.5 Training data

Every sample is one converged solve of the real solver at 128³, stored at 64³:

- **4000 random microstructures:** 1–5 particles of radius 8–60 cells, shapes from spheres
  to near-cubes, randomly oriented and placed.
- **Random materials:** μp/μm 0.5–10, Az 1–3.5, ν 0.2–0.4.
- **300 phase-field snapshots** of growing precipitates (c₀ = 0.30 and 0.40, μp/μm = 5).

### 2.6 Training

The loss is the relative L2 error of the displacement plus that of the strain, network (N)
vs solver (S):

<p align="center"><img src="figures/equations/eq_c8a8c17b.png" width="529"></p>

The strain term is needed because the driving force depends on the strain, not on u.
Each sample is given a random cubic symmetry operation (mirror or axis swap), so the
network learns the symmetry of the problem. Adam, one-cycle schedule (peak 10⁻³), 20 000
updates of batch 4: **23 minutes on one RTX 3090**
([results/training_loss.csv](results/training_loss.csv)). The network is trained at 64³
and used at 128³; this works because its weights act on physical wavenumbers, which are
the same on both grids.

## 3. Validation

The network is checked against the solver at two levels:
- **(a)** the elastic field it predicts for a given microstructure;
- **(b)** full simulations where the network drives the microstructure for thousands of
  steps.

### (a) Predicted fields match the solver

The network's displacement and strain were compared with the converged solver on
microstructures it never saw during training, using the relative L2 error
([results/field_accuracy.csv](results/field_accuracy.csv)):

- **200 random microstructures and materials:** strain error 1.94 % on average (90 % of
  the samples below 3.47 %), displacement error 1.43 %.
- **More particles, slightly larger error:** 1.61 % with one precipitate, 1.82 % with two,
  2.29 % with three, 1.93 % with four and 2.56 % with five.
- **Snapshots of growing precipitates with each of the 11 test materials:** 0.35 % for the
  reference case, 0.37–0.66 % for the other supersaturations, misfits and the long run,
  0.71–1.93 % for the other stiffness ratios and anisotropies, and 2.82 % for two
  precipitates.

### (b) Full simulations driven by the network match the solver

This is the strictest test. Each case is run twice from the same initial state, once with
the iterative solver and once with the network in its place. In the network run every
elastic driving force for 3000 steps (6000 for the long run) comes from the network, so
any error that accumulated would show up as a different precipitate.

**Parameters of every case.** The reference case is c₀ = 0.35, μp/μm = 5, Az = 3.3,
ν = 0.3, misfit 0.003, one precipitate of initial radius 16 cells, 3000 steps. Each other
case changes one parameter (bold); all the others keep their reference values. For
example, the Az = 1 case is the reference case with an isotropic matrix and precipitate:
c₀ = 0.35, μp/μm = 5 (μp = 4000, μm = 800), ν = 0.3, misfit 0.003, one precipitate,
3000 steps.

<p align="center"><img src="figures/fig2_parameters.png" width="95%"></p>

The full input of each case (also the free-energy and kinetic constants) is listed in
`results/cases/<case>/parameters.txt`.

**Results at the final step:**

<p align="center"><img src="figures/fig2_results.png" width="85%"></p>

- R is the equivalent radius in cells (for two precipitates, of the total volume).
- "Cells differ" counts grid cells inside the precipitate (φ > 0.5) in one run but not in
  the other, as a percentage of the precipitate volume in the solver run.

**Precipitate outlines at step 3000** (mid-plane z = 64): solver red, network black
dashed. Each row changes one parameter and keeps all the others fixed (listed on the
right of each row).

*Changing the supersaturation c₀:*

<p align="center"><img src="figures/fig2a_outlines_c0.png" width="100%"></p>

*Changing the misfit ε\*:*

<p align="center"><img src="figures/fig2b_outlines_misfit.png" width="100%"></p>

*Changing the stiffness ratio μp/μm:*

<p align="center"><img src="figures/fig2c_outlines_stiffness.png" width="100%"></p>

*Changing the elastic anisotropy Az:*

<p align="center"><img src="figures/fig2d_outlines_anisotropy.png" width="100%"></p>

*One or two precipitates:*

<p align="center"><img src="figures/fig2e_outlines_number.png" width="72%"></p>

With Az = 1 (isotropic elasticity) and isotropic interface energy the precipitate stays
nearly spherical; the slight flattening along ⟨100⟩ comes from the periodic box, and the
same shape appears in a control run with elasticity switched off. A larger Az makes the
precipitate more cuboidal with {100} faces.

**Size over the whole run.** The network follows the solver from the first to the last
step. The largest difference in radius at the final step is 0.8 %, for the stiffest case
(μp/μm = 10):

<p align="center"><img src="figures/fig3_radius_step3000.png" width="100%"></p>

**Two precipitates.** The two particles grow towards each other along [110] and finally
join. At step 2500 the solver gives two identical particles of 229 154 cells each; the
network gives 229 403 and 230 747 cells, both within 0.7 % of the solver. The narrow gap
between the particles, where their elastic fields interact most strongly, closes slightly
sooner with the network: its particles join between steps 2900 and 2925, the solver's
between 3050 and 3075. Step 3000 falls between the two, which is why this case has the
largest "cells differ" value (3 %). After joining, the volumes again agree to within 1 %
(network 522 470 cells at step 3000, solver 526 567 at step 3075). The particle volumes
every 25 steps around the joining are in
[results/two_precipitates_volumes.txt](results/two_precipitates_volumes.txt).

**Every case in detail:** [results/cases/](results/cases/) has, for each run, its full
parameter list, the composition on the mid-plane at four times for the solver and the
network with their difference, and a table of radius, cells differing and largest
composition difference at every saved step.

## 4. Speed

One NVIDIA RTX 3090; same code, same input, same card
([results/metrics.csv](results/metrics.csv)).

<p align="center"><img src="figures/fig4_speed_table.png" width="80%"></p>

The network costs the same for every material. The solver gets slower as the stiffness
contrast grows, so the gain grows with it: 3.5× at μp/μm = 2, about 7× at 5 and 11.7× at 10.

The solver baseline already allocates its work memory once per run instead of once per
call (bit-identical output), so the speed-ups are measured against the faster version of
the solver.

## 5. Limitations

- **Accuracy falls at the edge of the training range.** Stiffness ratio 10 (the largest
  in the training data) gives 2.6 % of cells differing, and misfit 0.005 gives 1.3 %.
  Inside the range (μp/μm up to about 5, misfit up to 0.003) the result stays within
  about 0.7 %.
- **Events that depend on a thin gap are shifted in time.** Two precipitates join about
  150 steps (5 % of the run) earlier with the network than with the solver.
- **Close, not exact.** Strain error about 1–2 %, interface shifts below one cell. When
  exactness matters, a few solver iterations started from the network prediction would
  remove the remaining error. This is not implemented here.
- **No warning outside the training data.** The network gives no error estimate of its
  own; a check with the solver residual would be needed for production use.
- **Both phases share Az and ν.** The training materials differ in stiffness ratio only;
  a precipitate with its own anisotropy or Poisson ratio was not tested.
- **Tested at 128³ with up to two precipitates in full runs** (up to five in the field
  test of Section 3a).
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
