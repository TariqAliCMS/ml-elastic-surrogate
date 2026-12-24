# Machine-learning surrogate for the elastic solver in 3D phase-field simulations

**A Fourier Neural Operator (FNO) replaces the iterative elastic solver inside a 3D KKS
phase-field CUDA code. One network covers a range of materials. In full 3D simulations of
a growing precipitate it reproduces the solver's microstructure, typically to within 1 %
of the cells, and runs 3.5–11.7× faster. When elasticity is much stronger than in the
training data it loses accuracy ([Section 5](#5-limitations)).**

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
5. [Limitations](#5-limitations)

---

## 1. Summary

- **Elastic field matches theory:** around a spherical inclusion the network agrees with
  the analytical (Eshelby) solution as well as the solver does.
- **Stress field:** differs from the solver's by 1.3 %.
- **Same microstructure:** in 10 full 3D runs never seen in training, the precipitate
  matches the solver to within 1 % of the cells in 8 runs and 2.7 % in all 10.
- **One network for all materials:** no retraining for a new stiffness, anisotropy or
  misfit.
- **About 7× faster** (3.5× to 11.7×).
- **Limit:** at misfit 0.007 the shape is still right but the precipitate grows too
  slowly.

## 2. Method

At every time step the code must find the displacement **u** that puts the crystal in
mechanical equilibrium:

<p align="center"><img src="figures/equations/eq_3cefb9f0.png" width="608"></p>

The iterative solver needs 8–30 iterations per step, more for a stiffer precipitate. The
network gives **u** in one pass instead. Everything else in the code stays the same.

<p align="center"><img src="figures/fig0_network_3d_v2.png" width="100%"></p>

1. **Input:** at every grid point, the phase field and three material constants
   (μp/μm, the Zener anisotropy ratio A = 2C₄₄/(C₁₁ − C₁₂), and ν).
2. **Lifting:** a point-wise layer turns the 4 inputs into 24 channels.
3. **Four Fourier layers:** each adds a global part (FFT, learned weights on the 12
   lowest modes, inverse FFT) and a local part (1 × 1 convolution):

<p align="center"><img src="figures/equations/eq_fb12bd87.png" width="468"></p>

4. **Projection:** a small point-wise network gives the three displacement components.
5. **Misfit:** elasticity is linear in the misfit, so the output is scaled exactly to any
   misfit.

**Training:** 4300 solver solutions (random microstructures and materials, plus
snapshots of growing precipitates); loss = error in displacement + error in strain;
23 minutes on one RTX 3090. Trained at 64³, used at 128³.

## 3. Validation

### (a) Predicted fields

On 200 unseen random microstructures and materials the strain error is 1.9 % and the
displacement error 1.4 %; on snapshots of the test runs below, 0.35–1.9 %
([results/field_accuracy.csv](results/field_accuracy.csv)).

### (b) Spherical inclusion vs analytical solution

<p align="center"><img src="figures/fig5_eshelby_sphere.png" width="100%"></p>

*Radial displacement around a sphere (R = 16 cells): analytical (grey), solver (red),
network (black dashed).*

- Network and solver differ by 1.4–3.8 %.
- Both sit slightly below the analytical curve, because the interface is diffuse and the
  box is periodic. The network reproduces this.

### (c) Stress field

<p align="center"><img src="figures/fig6_stress_field_plasma.png" width="100%"></p>

*σxx on the mid-plane (units of μm ε\*): solver, network and their difference.*

- σxx differs by 1.26 %, hydrostatic stress by 1.24 %, mostly in a thin band at the
  interface.

### (d) Full simulations

Each case is run twice, once with the solver and once with the network, for 3000 steps
(one run 6000). The base case is c₀ = 0.35, μp/μm = 5, A = 3.3, misfit 0.003; each other
case changes one of these. Outlines at the final step, solver red, network black dashed:

<p align="center"><img src="figures/fig2a_outlines_c0_v2.png" width="100%"></p>
<p align="center"><img src="figures/fig2b_outlines_misfit_v2.png" width="100%"></p>
<p align="center"><img src="figures/fig2c_outlines_stiffness_v2.png" width="100%"></p>
<p align="center"><img src="figures/fig2d_outlines_anisotropy_v2.png" width="100%"></p>

<p align="center"><img src="figures/fig3_radius_v2.png" width="100%"></p>

- The final radius agrees to within 1 % in every case (largest 0.8 %, μp/μm = 10).
- Cells that differ: 0.2–1.3 % in 9 cases, 2.6 % for the stiffest precipitate.
- Per-case parameters and data: [results/cases/](results/cases/).

## 4. Speed

<p align="center"><img src="figures/fig4_speed_table_plain.png" width="90%"></p>

Times per step are for the elastic part only; the speed-up is for the whole run
([results/metrics.csv](results/metrics.csv)).

## 5. Limitations

### 5.1 Strong elasticity

At misfit 0.007 (more than twice the training misfit, c₀ = 0.40):

<p align="center"><img src="figures/fig7a_limit_anisotropy_v2.png" width="100%"></p>
<p align="center"><img src="figures/fig7b_limit_stiffness_v2.png" width="100%"></p>
<p align="center"><img src="figures/fig7c_shape_vs_step_v2.png" width="100%"></p>

- **Shape right:** r⟨111⟩/r⟨100⟩ agrees to within 0.005.
- **Size wrong:** the network precipitate is smaller, by 1 % at μp/μm = 2, 3–4 % at 5 and
  14 % at 10. The elastic force is about five times stronger relative to the chemical
  force than in training, so the small field error becomes a growth-rate error.
- **Usable range** (within 3 % of cells): misfit ≤ 0.005; μp/μm ≤ 10 at misfit 0.003;
  misfit 0.007 only for μp/μm ≤ 2. Data: [results/strong_elasticity/](results/strong_elasticity/).

### 5.2 Other limitations

- Close, not exact: strain error 1–2 %, interface shifts below one cell.
- No error estimate of its own outside the training data.
- Both phases share A and ν.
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
