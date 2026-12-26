# Machine-learning surrogate for the elastic solver in 3D phase-field simulations

**A Fourier Neural Operator (FNO) replaces the iterative elastic solver inside a 3D KKS
phase-field CUDA code. One network covers a range of materials. In full 3D simulations of
a growing precipitate it reproduces the solver's microstructure, typically to within 1 %
of the cells, and runs 3.5–11.7× faster. When elasticity is much stronger than in the
training data it loses accuracy ([Section 6](#6-limitations)). The same approach also
reproduces a 2D solver ([Section 5](#5-second-solver-2d-anisotropic-precipitate-shapes)).**

<p align="center"><img src="figures/fig1_single_ppt_rdbu.png" width="100%"></p>

*A precipitate after 3000 steps (128³, mid-plane), computed with the iterative solver
(left) and with the network (middle). Right: composition difference, below 0.001 except
in a thin band at the interface (white line). This run was not used for training.*

📄 **Full equations, training details and every number in tables:
[results/detailed_method_and_results.pdf](results/detailed_method_and_results.pdf)**

## Contents
1. [Summary](#1-summary)
2. [Method](#2-method)
3. [Validation](#3-validation)
4. [Speed](#4-speed)
5. [Second solver: 2D anisotropic precipitate shapes](#5-second-solver-2d-anisotropic-precipitate-shapes)
6. [Limitations](#6-limitations)

---

## 1. Summary

- **One network for all materials:** trained once on Ep/Em 0.5–10 and A 1–3.5; no
  retraining for a new stiffness, anisotropy or misfit.
- **Accurate elastic field:** strain error 1.9 % on unseen microstructures; around a
  spherical inclusion it agrees with the analytical (Eshelby) solution as well as the
  solver does; stress differs from the solver's by 1.3 %.
- **Same microstructure:** in 10 full 3D runs never seen in training, the precipitate
  matches the solver to within 1 % of the cells in 7 runs and 2.7 % in all 10.
- **About 7× faster** (3.5× to 11.7×), more for a stiffer precipitate.
- **Works for a second code:** a 2D version reproduces the precipitate shapes of a 2D
  solver in 13 of 14 runs (square, diamond, circle and stars); the one failure is above its
  training range.
- **Limit:** at misfit 0.007 the shape is still right but the precipitate grows too
  slowly.

## 2. Method

At every time step the code must find the displacement **u** that puts the crystal in
mechanical equilibrium:

<p align="center"><img src="figures/equations/eq_3cefb9f0.png" width="608"></p>

The iterative solver needs 8–30 iterations per step, more for a stiffer precipitate. The
network gives **u** in one pass instead. Everything else in the code stays the same.

<p align="center"><img src="figures/fig0_network_3d_e.png" width="100%"></p>

1. **Input:** at every grid point, the phase field and three material constants
   (the Young's modulus ratio Ep/Em, the Zener anisotropy ratio A = 2C₄₄/(C₁₁ − C₁₂), and ν;
   both phases have the same A and ν).
2. **Lifting:** a point-wise layer turns the 4 inputs into 24 channels.
3. **Four Fourier layers:** each adds a global part (FFT, learned weights on the 12
   lowest modes, inverse FFT) and a local part (1 × 1 convolution):

<p align="center"><img src="figures/equations/eq_fb12bd87.png" width="468"></p>

4. **Projection:** a small point-wise network gives the three displacement components.
5. **Misfit:** elasticity is linear in the misfit, so the output is scaled exactly to any
   misfit.

**Training:** 4300 solver solutions: 4000 random microstructures (1–5 particles, sphere
to near-cube) with random materials (Ep/Em 0.5–10, A 1–3.5, ν 0.2–0.4, misfit 0.003),
plus 300 snapshots of growing precipitates. Loss = error in displacement + error in
strain; 23 minutes on one RTX 3090. Trained at 64³, used at 128³.

## 3. Validation

The network is tested in four steps, from a single elastic solve to a full simulation.

### (a) Predicted fields

- On 200 unseen random microstructures and materials: strain error 1.9 %, displacement
  error 1.4 %.
- On snapshots of the growing precipitates of (d): strain error 0.4–1.3 % for the 8
  materials inside the training range, 2.6 % at Ep/Em = 0.5 (its edge) and 7.4 % at
  A = 0.5 (outside it).
- Data: [results/field_accuracy.csv](results/field_accuracy.csv).

### (b) Spherical inclusion vs analytical solution

Around a sphere (R = 16 cells) the radial displacement from the network and from the solver
differ by 1.4–3.8 %. Both sit slightly below the analytical solution, because the interface
is diffuse and the box is periodic; the network reproduces this
([results/field_tests/eshelby_sphere.csv](results/field_tests/eshelby_sphere.csv)).

### (c) Stress field

<p align="center"><img src="figures/fig6_stress_field_plasma_e.png" width="100%"></p>

*σxx on the mid-plane (units of Em ε\*): solver, network and their difference.*

- σxx differs by 1.26 %, hydrostatic stress by 1.24 %, mostly in a thin band at the
  interface.

### (d) Full simulations

Each case is run twice, once with the solver and once with the network, for 3000 steps
(one run 6000). The base case is c₀ = 0.35, Ep/Em = 5, A = 3.3, misfit 0.003; each other
case changes one of these. Ep/Em = 0.5 lies at the edge of the training range and A = 0.5
outside it. Outlines at the final step, solver red, network black dashed:

<p align="center"><img src="figures/fig2a_outlines_c0_e.png" width="100%"></p>
<p align="center"><img src="figures/fig2b_outlines_misfit_e.png" width="100%"></p>
<p align="center"><img src="figures/fig2c_outlines_stiffness_d.png" width="100%"></p>
<p align="center"><img src="figures/fig2d_outlines_anisotropy_d.png" width="100%"></p>

<p align="center"><img src="figures/fig3_radius_d.png" width="100%"></p>

- The final radius agrees to within 1 % in every case (largest 0.8 %, Ep/Em = 10).
- Cells that differ: 0.2–1.3 % in 8 cases; 2.2 % for A = 0.5 and 2.6 % for the stiffest
  precipitate (Ep/Em = 10).
- Per-case parameters and data: [results/cases/](results/cases/).

## 4. Speed

The network costs the same 49 ms per step for every material. The solver needs more
iterations for a stiffer precipitate (8 per step at Ep/Em = 0.5, 17 at 5, 30 at 10), so
the speed-up grows with the stiffness difference:

<p align="center"><img src="figures/fig4_speed_table_plain_d.png" width="90%"></p>

Times per step are for the elastic part only; the speed-up is for the whole run
([results/metrics.csv](results/metrics.csv)).

## 5. Second solver: 2D anisotropic precipitate shapes

The same idea was applied to a second code: the 2D KKS solver of
[anisotropic-precipitate-shapes](https://github.com/TariqAliCMS/anisotropic-precipitate-shapes),
where the elastic anisotropy A sets the precipitate shape (square, rotated square, circle,
or a four-armed star at high supersaturation). Both phases have the same stiffness there,
so A is the only material input. Misfit 1 %, ν = 0.3.

- **Networks:** two 2D networks, 4 Fourier layers, 32 channels, 20 Fourier modes kept
  inside a circle; inputs h(φ) and A. One for the 512² cases (trained at 128² on
  A = 0.2, 0.5, 1, 2.5, 4.5 at c₀ 0.30) and one for the 1024² star cases (trained at 256² on
  A 0.5–4.5 at c₀ 0.30–0.45; c₀ is called c∞ in that repository).
- **Training data:** runs with other values of A, all grown from the same smooth seed as
  the test cases.
- **Symmetry:** the network output is averaged over the 8 rotations and mirrors of the
  square, so the result keeps the 4-fold symmetry of the problem.

The tests follow the same steps as in 3D, from a single elastic solve to a full simulation.

### (a) Predicted fields

One elastic solve by the solver and one by the network on the same microstructure, at 4
times in each of the 14 runs of (d):

<p align="center"><img src="figures/fig12_2d_field_errors.png" width="70%"></p>

- Inside the training range: displacement error 0.06–0.8 %, strain 0.8–1.7 %, stress
  1.1–2.8 %.
- Outside it (\*): strain 3.1 % at A = 6 and 2.5 % at A = 5.5.

### (b) Circular inclusion vs analytical solution

Isotropic (A = 1) circle of radius 20, 40 and 80 cells in the 512² box:

<p align="center"><img src="figures/fig10_2d_circle_inclusion.png" width="100%"></p>

*Radial displacement along x through the centre, scaled by the analytical value at the
interface. The analytical (plane-strain Eshelby) solution includes the periodic-box term
−f ε<sub>in</sub> r, with f the area fraction of the circle.*

- Network vs solver: 0.3–1.1 %. Solver vs analytical: 0.3–1.0 %; network vs analytical:
  0.7–1.3 % (r between 0.25R and 2R).

### (c) Stress field

<p align="center"><img src="figures/fig11_2d_stress_maps.png" width="100%"></p>

*σxx (units of E ε\*) for the square (A = 3.3) and the star (A = 4, c₀ = 0.45) at the
final step: solver, network and their difference.*

- The difference is below 1 % of E ε\* away from the interface and largest in a thin band
  along it.

### (d) Full simulations

Every elastic case of the 2D repository, rerun with the network in place of the solver:

<p align="center"><img src="figures/fig8_2d_outlines_solver_vs_network_c0.png" width="100%"></p>

Six new cases: A values between the training values, a star with its arms along x and y
(A < 1), and two values above the training range (outside):

<p align="center"><img src="figures/fig9_2d_outlines_new_cases.png" width="100%"></p>

*Final outline: solver (red) and network (dashed black).*

- **13 of 14 cases match:** radius within 1.1 % of the solver; 0.8–4.0 % of the cells
  differ (largest for the A = 0.6 star).
- **Shape:** A4 0.105 vs 0.109 (square) and −0.102 vs −0.101 (diamond); the star arms are
  1.6–5.5 % longer than the solver's (A = 4: arm/face 2.56 vs 2.62).
- **A = 1 is a circle:** arm/face 0.99 (solver 1.00), 0.8 % of the cells differ. With A = 1
  the elastic force has no preferred direction, so this is the hardest test of grid bias.
  Two things are needed: training runs grown from a smooth seed (a staircase seed leaves a
  4-fold imprint in the data) and Fourier modes kept inside a circle rather than a square.
- **Above the training range:** A = 5.5 (star) still matches, 2.1 % of the cells. A = 6
  (square) keeps the right shape (A4 0.110 vs 0.112) but grows 4.9 % too small, and 9.7 %
  of the cells differ.

### (e) Shape during growth

<p align="center"><img src="figures/fig13_2d_shape_vs_step.png" width="100%"></p>

*Left: shape factor A4 of the 512² cases (positive = square, negative = diamond). Right:
arm/face ratio of the stars at c₀ = 0.45 (1 = circle; below 1 the arms point along x and
y). Solver solid, network dashed.*

- The network follows the solver over the whole run, not only at the final step.

### Speed

No speed gain here: precipitate and matrix have the same stiffness, so the solver needs only
2 iterations per step (1.9 ms at 512², 5.6 ms at 1024²). The network is slower than that,
and the 8-fold averaging multiplies its cost by 8. The gain of Section 4 needs a stiffness
difference between the phases. Without the averaging the radii are the same and 1.1–4.1 %
of the cells differ.

All numbers, per-step shapes and the figures of the 2D repository remade with the network:
[results/2d_precipitate_shapes/](results/2d_precipitate_shapes/).

## 6. Limitations

### 6.1 Strong elasticity

At misfit 0.007 (more than twice the training misfit, c₀ = 0.40):

<p align="center"><img src="figures/fig7a_limit_anisotropy_e.png" width="100%"></p>
<p align="center"><img src="figures/fig7b_limit_stiffness_e.png" width="100%"></p>
<p align="center"><img src="figures/fig7c_shape_vs_step_e.png" width="100%"></p>

- **Shape right:** r⟨111⟩/r⟨100⟩ agrees to within 0.005.
- **Size wrong:** the network precipitate is smaller, by 1 % at Ep/Em = 2, 3–4 % at 5 and
  14 % at 10. The elastic force is about five times stronger relative to the chemical
  force than in training, so the small field error becomes a growth-rate error.
- **Usable range** (within 3 % of cells): misfit ≤ 0.005; Ep/Em ≤ 10 at misfit 0.003;
  misfit 0.007 only for Ep/Em ≤ 2. Data: [results/strong_elasticity/](results/strong_elasticity/).

### 6.2 Other limitations

- Close, not exact: strain error 1–2 %, interface shifts below one cell.
- No error estimate of its own outside the training data.
- Both phases share A and ν.
- Above the training range it can fail: the 2D square at A = 6 grows 4.9 % too small.
- Full runs tested with one precipitate at 128³.
- Little gain without stiffness contrast: with equal stiffness the solver needs only 2
  iterations.

## Code

The source code is not publicly available. This repository contains the results, figures
and data only. Access to the code can be requested from the author.

## References

- Z. Li *et al.*, *Fourier Neural Operator for Parametric Partial Differential
  Equations*, ICLR (2021).
- J. R. Mianroodi, N. H. Siboni, D. Raabe, *Teaching solid mechanics to artificial
  intelligence — a fast solver for heterogeneous materials*, npj Comput. Mater. 7, 99 (2021).
- H. Moulinec, P. Suquet, Comput. Methods Appl. Mech. Eng. 157, 69–94 (1998).
