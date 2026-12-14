# 3D extrapolation, c0 = 0.25

Supersaturation below the training range. The precipitate stays inside the size range of the training data (R 16 to 29).

| step | R solver | R network | r111/r100 solver | r111/r100 network | cells inside (solver) | cells differing |
|---|---|---|---|---|---|---|
| 0 | 15.98 | 15.98 | 0.9751 | 0.9751 | 17077 | 0 |
| 500 | 18.74 | 18.74 | 0.9945 | 0.9945 | 26157 | 70 |
| 1000 | 21.18 | 21.17 | 0.9900 | 0.9900 | 38287 | 90 |
| 1500 | 23.44 | 23.43 | 0.9794 | 0.9794 | 52371 | 169 |
| 2000 | 25.58 | 25.56 | 0.9932 | 0.9932 | 68315 | 119 |
| 2500 | 27.59 | 27.57 | 0.9839 | 0.9839 | 86119 | 295 |
| 3000 | 29.47 | 29.45 | 0.9955 | 0.9955 | 105303 | 333 |

Mean composition (solute conservation): solver drift 5.6e-17, network drift 2.2e-16.

Elastic solve: solver 14.7 iterations, 362.76 ms per step; network 33.96 ms per step (10.7× faster).
Whole run: solver 1130 s, network 143 s (7.9× faster).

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
