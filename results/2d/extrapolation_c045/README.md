# 2D extrapolation, c0 = 0.45

Supersaturation above the training range. The precipitate grows past R = 55, the largest size in the training data, after step 10 000; from there the network run falls behind the solver.

| step | R solver | R network | A4 solver | A4 network | cells inside (solver) | cells differing |
|---|---|---|---|---|---|---|
| 0 | 7.91 | 7.91 | 0.0113 | 0.0113 | 197 | 0 |
| 5000 | 35.44 | 35.64 | -0.0572 | -0.0576 | 3961 | 42 |
| 10000 | 48.29 | 48.41 | -0.0726 | -0.0728 | 7341 | 85 |
| 15000 | 58.21 | 56.08 | -0.0800 | -0.0788 | 10701 | 784 |
| 20000 | 66.70 | 57.35 | -0.0845 | -0.0806 | 14057 | 3688 |

Mean composition (solute conservation): solver drift 1.0e-15, network drift 5.0e-16.

Elastic solve: solver 13.0 iterations, 21.65 ms per step; network 7.45 ms per step (2.9× faster).
Whole run: solver 458 s, network 175 s (2.6× faster).

All numbers: [metrics.csv](metrics.csv).

## Size and shape over time

<img src="comparison/size_and_shape.png" width="100%">

## Side-by-side comparison

Composition c (blue = matrix, red = precipitate), black line = φ = 0.5. Right column: absolute difference between the two runs.

### Step 0

<img src="comparison/step0000000.png" width="100%">

### Step 5000

<img src="comparison/step0005000.png" width="100%">

### Step 10000

<img src="comparison/step0010000.png" width="100%">

### Step 15000

<img src="comparison/step0015000.png" width="100%">

### Step 20000

<img src="comparison/step0020000.png" width="100%">

## Individual snapshots

| step | solver | network |
|---|---|---|
| 0 | [solver/c_step0000000.png](solver/c_step0000000.png) | [network/c_step0000000.png](network/c_step0000000.png) |
| 5000 | [solver/c_step0005000.png](solver/c_step0005000.png) | [network/c_step0005000.png](network/c_step0005000.png) |
| 10000 | [solver/c_step0010000.png](solver/c_step0010000.png) | [network/c_step0010000.png](network/c_step0010000.png) |
| 15000 | [solver/c_step0015000.png](solver/c_step0015000.png) | [network/c_step0015000.png](network/c_step0015000.png) |
| 20000 | [solver/c_step0020000.png](solver/c_step0020000.png) | [network/c_step0020000.png](network/c_step0020000.png) |
