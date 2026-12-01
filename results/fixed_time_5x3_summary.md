# Fixed-Time 5x3 Benchmark Summary (`split_4phase` vs `symmetric_4phase`)

- **Controller**: `FixedTimeController` (`obs_dim=40`, `min_green=15.0s`)
- **Simulation Horizon**: `3600s` per run
- **Seeds**: `[42, 101, 202, 303, 404]` (5 seeds per cell, 20 runs total)

## 4-Scenario Performance Table (Mean ± Std)

| Signal Mode | Scenario | Wait Time (s) | System Wait (s) | Delay / Time Loss (s) | Mean Queue (veh) | Mean Queue (PCU) | Throughput (veh/h) | Completion Rate (%) | Pending End | Collisions | Teleports |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `split_4phase` | `normal` | 245.13 ± 12.83 | 395.98 ± 29.67 | 308.34 ± 16.76 | 459.10 ± 19.12 | 227.05 ± 9.61 | 5924.20 ± 77.53 | 74.56 ± 1.14 | 1166.80 ± 107.30 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `split_4phase` | `peak` | 300.88 ± 1.57 | 854.05 ± 12.62 | 369.43 ± 3.61 | 713.85 ± 4.48 | 364.24 ± 2.76 | 7483.20 ± 70.79 | 50.65 ± 0.29 | 6224.60 ± 93.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `normal` | 118.80 ± 13.51 | 151.57 ± 18.83 | 153.79 ± 17.79 | 259.78 ± 31.60 | 132.30 ± 15.98 | 7121.00 ± 74.57 | 89.63 ± 1.03 | 243.40 ± 31.56 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `peak` | 264.87 ± 0.99 | 727.47 ± 11.09 | 342.10 ± 4.40 | 699.40 ± 6.09 | 358.48 ± 2.93 | 8450.00 ± 55.01 | 57.19 ± 0.63 | 5183.40 ± 130.53 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Per-Direction Average Wait Breakdown (Mean ± Std, s)

| Signal Mode | Scenario | Wait N (s) | Wait S (s) | Wait E (s) | Wait W (s) | Fairness (std, s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `split_4phase` | `normal` | 274.09 ± 23.70 | 268.90 ± 12.73 | 197.63 ± 7.03 | 196.08 ± 6.99 | 37.85 ± 6.08 |
| `split_4phase` | `peak` | 397.29 ± 7.92 | 396.48 ± 7.43 | 166.60 ± 4.63 | 161.93 ± 2.34 | 116.41 ± 3.18 |
| `symmetric_4phase` | `normal` | 117.88 ± 28.72 | 106.63 ± 32.57 | 126.03 ± 10.61 | 131.28 ± 12.55 | 18.70 ± 7.20 |
| `symmetric_4phase` | `peak` | 297.53 ± 5.05 | 298.95 ± 4.73 | 213.33 ± 7.09 | 211.49 ± 10.65 | 43.29 ± 3.17 |

## Mode Comparison (`symmetric_4phase` vs `split_4phase`)

- **`normal`**: `symmetric_4phase` minus `split_4phase` -> Wait `-126.33s`, System Wait `-244.41s`, Delay `-154.55s`, Mean Queue `-199.32 veh`, Throughput `+1196.80 veh/h`, Completion `+15.07%`, Pending End `-923.40`
- **`peak`**: `symmetric_4phase` minus `split_4phase` -> Wait `-36.01s`, System Wait `-126.58s`, Delay `-27.33s`, Mean Queue `-14.45 veh`, Throughput `+966.80 veh/h`, Completion `+6.54%`, Pending End `-1041.20`
