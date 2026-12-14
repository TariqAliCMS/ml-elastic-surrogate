# 3D extrapolation, c0 = 0.45

Supersaturation above the training range. The precipitate grows past R = 48, the largest size in the training data, after step 2000; from there the shape of the network run starts to differ.

| step | R solver | R network | r111/r100 solver | r111/r100 network | cells inside (solver) | cells differing |
|---|---|---|---|---|---|---|
| 0 | 15.98 | 15.98 | 0.9751 | 0.9751 | 17077 | 0 |
| 500 | 28.03 | 28.11 | 0.9697 | 0.9697 | 90157 | 819 |
| 1000 | 35.53 | 35.61 | 0.9628 | 0.9628 | 185417 | 1362 |
| 1500 | 41.79 | 41.85 | 0.9406 | 0.9406 | 302903 | 1484 |
| 2000 | 47.00 | 47.02 | 0.9507 | 0.9507 | 432041 | 1866 |
| 2500 | 51.02 | 50.68 | 0.9738 | 0.9682 | 553407 | 11958 |
| 3000 | 53.86 | 52.74 | 1.0022 | 0.9665 | 651439 | 43509 |

Mean composition (solute conservation): solver drift 2.4e-15, network drift 1.3e-15.

Elastic solve: solver 17.8 iterations, 436.82 ms per step; network 33.89 ms per step (12.9× faster).
Whole run: solver 1352 s, network 143 s (9.5× faster).

All numbers: [metrics.csv](metrics.csv).

## Size and shape over time

<img src="comparison/size_and_shape.png" width="100%">

## Side-by-side comparison

Composition c (blue = matrix, red = precipitate), black line = φ = 0.5. Right column: absolute difference between the two runs.

### Step 0

<img src="comparison/step0000000.png" width="100%">

### Step 500

<img src="comparison/step0000500.png" width="100%">

### Step 1000

<img src="comparison/step0001000.png" width="100%">

### Step 1500

<img src="comparison/step0001500.png" width="100%">

### Step 2000

<img src="comparison/step0002000.png" width="100%">

### Step 2500

<img src="comparison/step0002500.png" width="100%">

### Step 3000

<img src="comparison/step0003000.png" width="100%">

## Individual snapshots

| step | solver | network |
|---|---|---|
| 0 | [solver/c_step0000000.png](solver/c_step0000000.png) | [network/c_step0000000.png](network/c_step0000000.png) |
| 500 | [solver/c_step0000500.png](solver/c_step0000500.png) | [network/c_step0000500.png](network/c_step0000500.png) |
| 1000 | [solver/c_step0001000.png](solver/c_step0001000.png) | [network/c_step0001000.png](network/c_step0001000.png) |
| 1500 | [solver/c_step0001500.png](solver/c_step0001500.png) | [network/c_step0001500.png](network/c_step0001500.png) |
| 2000 | [solver/c_step0002000.png](solver/c_step0002000.png) | [network/c_step0002000.png](network/c_step0002000.png) |
| 2500 | [solver/c_step0002500.png](solver/c_step0002500.png) | [network/c_step0002500.png](network/c_step0002500.png) |
| 3000 | [solver/c_step0003000.png](solver/c_step0003000.png) | [network/c_step0003000.png](network/c_step0003000.png) |
