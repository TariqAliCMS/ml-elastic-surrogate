# 2D held-out run, c0 = 0.35

Supersaturation between the two training runs (c0 = 0.30 and 0.40). 512 x 512 grid, 20 000 steps, precipitate 5x stiffer than the matrix.

| step | R solver | R network | A4 solver | A4 network | cells inside (solver) | cells differing |
|---|---|---|---|---|---|---|
| 0 | 7.91 | 7.91 | 0.0113 | 0.0113 | 197 | 0 |
| 5000 | 23.98 | 24.12 | -0.0350 | -0.0347 | 1801 | 31 |
| 10000 | 32.48 | 32.59 | -0.0511 | -0.0518 | 3317 | 47 |
| 15000 | 38.87 | 38.76 | -0.0605 | -0.0615 | 4753 | 64 |
| 20000 | 44.21 | 44.19 | -0.0667 | -0.0675 | 6161 | 113 |

Mean composition (solute conservation): solver drift 3.9e-16, network drift 9.4e-16.

Elastic solve: solver 11.0 iterations, 18.41 ms per step; network 7.47 ms per step (2.5× faster).
Whole run: solver 394 s, network 175 s (2.3× faster).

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
