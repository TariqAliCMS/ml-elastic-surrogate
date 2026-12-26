# Machine-learning surrogate for the elastic solver in 3D phase-field simulations

**A Fourier Neural Operator (FNO) replaces the iterative elastic solver of a 3D KKS
phase-field CUDA code. One network covers a range of elastic constants, reproduces the
solver's microstructure to within 1 % of the cells in most runs, and is 3.5–11.7× faster.**

<p align="center"><img src="figures/fig01_solver_vs_network_3d.png" width="100%"></p>

*Figure 1. Precipitate after 3000 steps (128³, mid-plane): solver, network and composition
difference. This run was not used for training.*

📄 **Theory, training details and all results in tables:
[results/detailed_method_and_results.pdf](results/detailed_method_and_results.pdf)**

## Key results

- **One network for all materials:** Ep/Em 0.5–10 and A 1–3.5, any misfit, no retraining.
- **Accurate:** strain error 1.9 %, stress error 1.3 %; 10 full 3D runs match the solver
  to within 2.7 % of the cells.
- **Fast:** 3.5–11.7× speed-up, larger for stiffer precipitates.
- **General:** a 2D version reproduces squares, diamonds, circles and stars in 13 of 14 runs.

## Method

At every time step the displacement **u** must satisfy mechanical equilibrium:

<p align="center"><img src="figures/equations/eq_3cefb9f0.png" width="608"></p>

The network learns this solution operator in place of the 8–30 solver iterations per step.
Since the problem is linear in the misfit ε\*, one network trained at ε\*₀ = 0.003 serves
every misfit:

<p align="center"><img src="figures/equations/eq_bdaab93f.png" width="261"></p>

<p align="center"><img src="figures/fig02_network_architecture.png" width="100%"></p>

*Figure 2. Network: lifting, four Fourier layers (12 modes, 24 channels), projection.
Trained on 4300 solver solutions at 64³, applied at 128³.*

## Validation in 3D

<p align="center"><img src="figures/fig03_stress_field_3d.png" width="100%"></p>

*Figure 3. σxx on the mid-plane (units of Em ε\*): solver, network and difference (1.3 %).*

<p align="center"><img src="figures/fig04a_outlines_supersaturation.png" width="100%"></p>
<p align="center"><img src="figures/fig04b_outlines_misfit.png" width="100%"></p>
<p align="center"><img src="figures/fig04c_outlines_stiffness.png" width="100%"></p>
<p align="center"><img src="figures/fig04d_outlines_anisotropy.png" width="100%"></p>

*Figure 4. Final outlines, solver (red) and network (black dashed). Rows: supersaturation,
misfit, stiffness ratio, anisotropy.*

<p align="center"><img src="figures/fig05_radius_3d.png" width="100%"></p>

*Figure 5. Precipitate radius during growth: within 1 % in every case.*

## Speed

<p align="center"><img src="figures/fig06_speed.png" width="90%"></p>

*Figure 6. The network costs 49 ms per step for every material; the solver cost grows with
the stiffness contrast.*

## Second solver: 2D precipitate shapes

The same approach applied to the 2D solver of
[anisotropic-precipitate-shapes](https://github.com/TariqAliCMS/anisotropic-precipitate-shapes),
where the anisotropy A selects a square, diamond, circle or star.

<p align="center"><img src="figures/fig07_2d_field_errors.png" width="70%"></p>

*Figure 7. Strain and stress error of the 2D network (\* above the training range).*

<p align="center"><img src="figures/fig08_2d_stress_maps.png" width="100%"></p>

*Figure 8. σxx for the square and the star: solver, network and difference.*

<p align="center"><img src="figures/fig09_2d_outlines_published.png" width="100%"></p>
<p align="center"><img src="figures/fig10_2d_outlines_new.png" width="100%"></p>

*Figures 9–10. Final outlines of the eight cases of the 2D repository and six new cases:
solver (red), network (black dashed).*

<p align="center"><img src="figures/fig11_2d_shape_vs_step.png" width="100%"></p>

*Figure 11. Shape during growth: A4 (left) and arm/face of the stars (right).*

## Limitations

<p align="center"><img src="figures/fig12a_limit_anisotropy.png" width="100%"></p>
<p align="center"><img src="figures/fig12b_limit_stiffness.png" width="100%"></p>
<p align="center"><img src="figures/fig12c_limit_shape_vs_step.png" width="100%"></p>

*Figure 12. Misfit 0.007, more than twice the training value: the shape stays right but the
precipitate grows too slowly.*

- Reliable up to misfit 0.005, and to 0.007 only for Ep/Em ≤ 2.
- Above the training range the size can be wrong (2D, A = 6: 4.9 % too small).
- Both phases must share A and ν; no gain without stiffness contrast.

## Code

The source code is not public. This repository contains results, figures and data only;
access to the code can be requested from the author.

## References

- Z. Li *et al.*, *Fourier Neural Operator for Parametric Partial Differential
  Equations*, ICLR (2021).
- J. R. Mianroodi, N. H. Siboni, D. Raabe, npj Comput. Mater. 7, 99 (2021).
- H. Moulinec, P. Suquet, Comput. Methods Appl. Mech. Eng. 157, 69–94 (1998).
