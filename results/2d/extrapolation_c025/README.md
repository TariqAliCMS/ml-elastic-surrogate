# 2D extrapolation, c0 = 0.25

Supersaturation below the training range. The initial precipitate (R = 8) is below the critical size and dissolves; the test is whether the network-driven run dissolves it in the same way. Without a precipitate the solver needs few iterations, so here the network is slower.

| step | R solver | R network | A4 solver | A4 network | cells inside (solver) | cells differing |
|---|---|---|---|---|---|---|
| 0 | 7.91 | 7.91 | 0.0113 | 0.0113 | 197 | 0 |
| 5000 | 0.00 | 0.00 | nan | nan | 0 | 0 |
| 10000 | 0.00 | 0.00 | nan | nan | 0 | 0 |
| 15000 | 0.00 | 0.00 | nan | nan | 0 | 0 |
| 20000 | 0.00 | 0.00 | nan | nan | 0 | 0 |

Mean composition (solute conservation): solver drift 1.7e-16, network drift 5.6e-17.

Elastic solve: solver 1.8 iterations, 3.82 ms per step; network 7.44 ms per step (0.5× faster).
Whole run: solver 102 s, network 174 s (0.6× faster).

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
