# Machine-learning surrogate for the elastic solver in 3D phase-field simulations

**A Fourier Neural Operator (FNO) replaces the iterative elastic solver inside a 3D KKS
phase-field CUDA code. One network covers a range of materials (stiffness ratio,
elastic anisotropy, Poisson ratio and misfit). In full 3D simulations of a growing
precipitate it reproduces the solver's microstructure, typically to within 1 % of the
cells, and runs 3.5–11.7× faster (typically about 7×). When elasticity becomes much
stronger than in the training data the network loses accuracy; this limit is shown in
[Section 5](#5-limitations).**

<p align="center"><img src="figures/fig1_single_ppt_rdbu.png" width="100%"></p>

*A coherent precipitate after 3000 time steps (128³, mid-plane z = 64; c₀ = 0.35,
μp/μm = 5, Az = 3.3, ν = 0.3, misfit 0.003), computed with the iterative elastic solver
(left) and with the network in its place (middle). Colour: composition, from blue
(depleted matrix) to red (precipitate); the colour scale is stretched in the matrix range
so that the diffusion field around the particle is visible. Right: the composition
difference between the two runs, on a log scale. It is below 0.001 inside the particle and
in the matrix, and reaches at most 0.05 in a thin band at the interface (white line). This
run was not used for training.*

## Contents
1. [Summary of results](#1-summary-of-results)
2. [Method](#2-method)
3. [Validation](#3-validation)
4. [Speed](#4-speed)
5. [Limitations](#5-limitations)
6. [Code](#code)

---

## 1. Summary of results

- **Elastic field checked against theory.** For a spherical inclusion (Eshelby problem)
  the network's displacement agrees with the analytical solution as well as the solver
  does, to within a few per cent; network and solver differ by 1.4–3.8 %.
- **Stress field.** Around a growing cuboidal precipitate, the network's stress differs
  from the solver's by 1.3 % over the whole box.
- **Same microstructure in full simulations.** In 10 full 3D runs of a single growing
  precipitate (never seen in training), each run once with the solver and once with the
  network, the precipitate matches the solver to within 1 % of the cells in 8 runs and to
  within 2.7 % in all 10. The final radius agrees to within 1 % in every run.
- **One network for all materials.** Different stiffness, anisotropy and misfit need no
  retraining.
- **About 7× faster** for the whole simulation (3.5× to 11.7×, depending on the material).
- **Limit: strong elasticity.** At misfit 0.007 (more than twice the training misfit) the
  network still gets the precipitate shape right, but the precipitate grows too slowly:
  the radius is 1 % too small for μp/μm = 2, 3–4 % for μp/μm = 5 and 14 % for
  μp/μm = 10 ([Section 5](#5-limitations)).

The details are in [Validation](#3-validation), [Speed](#4-speed) and
[Limitations](#5-limitations). The trained network is kept with the (non-public) code.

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

<p align="center"><img src="figures/fig0_network_3d_bold.png" width="100%"></p>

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

The network is checked at four levels:
- **(a)** the elastic field it predicts for unseen microstructures, against the solver;
- **(b)** the displacement around a spherical inclusion, against the analytical
  (Eshelby) solution;
- **(c)** the stress field around a growing precipitate, against the solver;
- **(d)** full simulations where the network drives the microstructure for thousands of
  steps.

Section 5 shows a fifth test, at much stronger elasticity, where the network fails.

### (a) Predicted fields match the solver

The network's displacement and strain were compared with the converged solver on
microstructures it never saw during training, using the relative L2 error
([results/field_accuracy.csv](results/field_accuracy.csv)):

- **200 random microstructures and materials** (1–5 particles, random stiffness,
  anisotropy and Poisson ratio): strain error 1.94 % on average (90 % of the samples
  below 3.47 %), displacement error 1.43 %.
- **Snapshots of a growing precipitate with each of the 10 test materials of (d):** 0.35 %
  for the base case, 0.37–0.66 % for the other supersaturations, misfits and the long
  run, and 0.71–1.93 % for the other stiffness ratios and anisotropies.

### (b) Spherical inclusion: comparison with the analytical solution

A sphere of radius R = 16 cells with misfit 0.003 sits in the centre of the 128³ box.
Elasticity is isotropic (Az = 1, ν = 0.3), and the precipitate is softer (μp/μm = 0.5) or
stiffer (2, 5, 10) than the matrix. For an isotropic sphere in an infinite matrix the
displacement is radial (Eshelby):

- inside, u<sub>r</sub> = ε<sub>c</sub> r; outside, u<sub>r</sub> = ε<sub>c</sub> R³ / r²;
- ε<sub>c</sub> = 3K<sub>p</sub> ε\* / (3K<sub>p</sub> + 4μ<sub>m</sub>), with K<sub>p</sub> the bulk modulus
  of the precipitate.

<p align="center"><img src="figures/fig5_eshelby_sphere.png" width="100%"></p>

*Radial displacement along the radius, scaled by its analytical value at the interface:
analytical (grey), solver (red) and network (black dashed), for four stiffness ratios.*

- **Up to r = 2R** the solver agrees with the analytical solution to within 1.8–3.4 % and
  the network to within 3.8–5.1 %. Network and solver differ by 1.4–1.6 % for the stiffer
  precipitates and by 3.8 % for the softer one
  ([results/field_tests/eshelby_sphere.csv](results/field_tests/eshelby_sphere.csv)).
- **The peak is about 7 % below the analytical one** in both the solver and the network,
  because the interface is diffuse (a few cells wide) and not sharp.
- **Beyond about 2R** both fall below the analytical curve for the same reason: the box is
  periodic, so the displacement must return to zero half-way to the next image of the
  particle, while the analytical solution is for an infinite matrix.

So the network reproduces the physics of the solver, including the effects of the
diffuse interface and the periodic box.

### (c) Stress field around a growing precipitate

The microstructure of the base case at step 3000 (from the solver run) was given to both
the solver and the network, and the stress was computed from each displacement.

<p align="center"><img src="figures/fig6_stress_field_plasma.png" width="100%"></p>

*Normal stress σ<sub>xx</sub> on the mid-plane, in units of μ<sub>m</sub>ε\*, from the solver (left)
and the network (middle): strongly compressive inside the particle (about −11), weakly
compressive or tensile in the matrix. Right: the absolute difference on a log scale.
White lines: the interface (φ = 0.5).*

- σ<sub>xx</sub> differs by 1.26 % and the hydrostatic stress by 1.24 % (relative L2 over the
  whole 128³ box,
  [results/field_tests/cube_ref_stress_error.txt](results/field_tests/cube_ref_stress_error.txt)).
- The difference is largest in a thin band at the interface, where the stress changes
  fastest; inside the particle it shows weak ripples, because the network keeps only the
  lowest 12 Fourier modes per direction.

### (d) Full simulations driven by the network match the solver

This is the strictest test. Each case is run twice from the same initial state, once with
the iterative solver and once with the network in its place. In the network run every
elastic driving force for 3000 steps (6000 for the long run) comes from the network, so
any error that accumulated would show up as a different precipitate.

**Parameters of every case.** The base case is c₀ = 0.35, μp/μm = 5, Az = 3.3,
ν = 0.3, misfit 0.003, one precipitate of initial radius 16 cells, 3000 steps. Each other
case changes one parameter (bold); all the others keep their base values. For
example, the Az = 1 case is the base case with an isotropic matrix and precipitate:
c₀ = 0.35, μp/μm = 5 (μp = 4000, μm = 800), ν = 0.3, misfit 0.003, one precipitate,
3000 steps.

<p align="center"><img src="figures/fig2_parameters_10cases.png" width="95%"></p>

The full input of each case (also the free-energy and kinetic constants) is listed in
`results/cases/<case>/parameters.txt`.

**Results at the final step:**

<p align="center"><img src="figures/fig2_results_10cases.png" width="85%"></p>

- R is the equivalent radius in cells.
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

With Az = 1 (isotropic elasticity) and isotropic interface energy the precipitate stays
nearly spherical; the slight flattening along ⟨100⟩ comes from the periodic box, and the
same shape appears in a control run with elasticity switched off. A larger Az makes the
precipitate more cuboidal with {100} faces.

**Size over the whole run.** The network follows the solver from the first to the last
step. The largest difference in radius at the final step is 0.8 %, for the stiffest case
(μp/μm = 10):

<p align="center"><img src="figures/fig3_radius_10cases.png" width="100%"></p>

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

### 5.1 Strong elasticity: the network grows the precipitate too slowly

To find where the network stops being reliable, the misfit was raised to 0.007, more than
twice the training misfit of 0.003, so that elasticity has a much larger effect on growth.
The supersaturation was raised to c₀ = 0.40 so that the precipitate still grows against
the larger elastic energy. Two series of 3000 steps were run, each with the solver and
with the network:
- **anisotropy:** Az = 1, 2 and 3.3 at μp/μm = 5;
- **stiffness:** μp/μm = 2, 5 and 10 at Az = 3.3.

**Precipitate outlines at step 3000** (mid-plane z = 64): solver red, network black
dashed.

*Changing the anisotropy Az at misfit 0.007:*

<p align="center"><img src="figures/fig7a_limit_anisotropy.png" width="100%"></p>

*Changing the stiffness ratio μp/μm at misfit 0.007:*

<p align="center"><img src="figures/fig7b_limit_stiffness.png" width="100%"></p>

- **The shape is still right.** The ratio r⟨111⟩/r⟨100⟩, which measures how cuboidal the
  precipitate is, agrees to within 0.005 at step 3000 in every case. The network
  follows the change from a sphere (Az = 1) to a cuboid (Az = 3.3) correctly.
- **The size is not.** The network precipitate is smaller than the solver's:
  - μp/μm = 2: radius 0.9 % smaller, 2.8 % of cells differ;
  - μp/μm = 5: radius 3–4 % smaller, 10–13 % of cells differ;
  - μp/μm = 10: radius 14 % smaller (33.7 instead of 39.4 cells), 37 % of cells differ.
- **Why.** The elastic driving force grows with the square of the misfit, so at 0.007 it
  is about five times larger relative to the chemical driving force than in the training
  data. The network's small error in the elastic field (1–2 %, see Section 3) then turns
  into a noticeable error in the growth rate. The error is one-sided: the network
  slightly over-predicts the elastic energy that resists growth, so the precipitate always
  grows too slowly. It is largest for the stiffest precipitate, which is also the
  network's least accurate case at the training misfit (2.6 % in Section 3d).

<p align="center"><img src="figures/fig7c_limit_shape_vs_step.png" width="100%"></p>

*Shape r⟨111⟩/r⟨100⟩ against time step at misfit 0.007: solver (lines) and network (open
circles). The network follows the solver closely, except for μp/μm = 10, where it is
slightly too cuboidal between steps 500 and 2000.*

**Range where the network can be used** (within 3 % of cells): misfit up to 0.005
(tested at μp/μm = 5), stiffness ratio up to 10 (tested at misfit 0.003), and misfit 0.007
only for μp/μm ≤ 2. Outside this range (for example a stiff precipitate with a large
misfit) it still gives the right shape trend, but not the right size or growth rate. All numbers are in
[results/strong_elasticity/](results/strong_elasticity/).

### 5.2 Other limitations

- **Close, not exact.** Strain error about 1–2 %, interface shifts below one cell.
  Iterating the solver to full tolerance from the network prediction was tested: it gives
  the solver's result exactly, but is slower than the solver alone, because the solver
  already starts each step from the previous step's displacement. Only a fixed small
  number of solver iterations after the network could help, and this was not tested.
- **No warning outside the training data.** The network gives no error estimate of its
  own; a check with the solver residual would be needed for production use.
- **Both phases share Az and ν.** The training materials differ in stiffness ratio only;
  a precipitate with its own anisotropy or Poisson ratio was not tested.
- **Tested at 128³ with one precipitate in full runs.** Microstructures with up to five
  particles were tested only for the elastic field (Section 3a), not in full runs.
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
