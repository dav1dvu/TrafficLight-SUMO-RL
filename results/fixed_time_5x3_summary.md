# Fixed-Time 5x3 Benchmark Summary (`split_4phase` vs `symmetric_4phase`)

- **Controller**: `FixedTimeController` (`obs_dim=40`, `min_green=15.0s`)
- **Simulation Horizon**: `3600s` per run
- **Seeds**: `[42, 101, 202, 303, 404]` (5 seeds per cell, 20 runs total)

## 4-Scenario Performance Table (Mean ± Std)

| Signal Mode | Scenario | Wait Time (s) | Delay / Time Loss (s) | Mean Queue (veh) | Mean Queue (PCU) | Throughput (veh/h) | Completion Rate (%) | Collisions | Teleports |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `split_4phase` | `normal` | 277.05 ± 9.97 | 349.75 ± 13.39 | 502.76 ± 12.68 | 250.50 ± 7.75 | 5687.00 ± 97.01 | 71.58 ± 1.12 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `split_4phase` | `peak` | 304.34 ± 2.67 | 379.12 ± 2.92 | 704.34 ± 8.63 | 359.63 ± 1.65 | 7331.40 ± 60.64 | 49.62 ± 0.45 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `normal` | 137.92 ± 16.18 | 182.11 ± 22.12 | 294.41 ± 35.33 | 149.91 ± 18.19 | 6913.80 ± 69.26 | 87.02 ± 1.21 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `peak` | 266.68 ± 2.96 | 345.99 ± 3.69 | 690.06 ± 6.71 | 354.56 ± 2.02 | 8227.00 ± 23.70 | 55.68 ± 0.54 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Mode Comparison (`symmetric_4phase` vs `split_4phase`)

- **`normal`**: `symmetric_4phase` minus `split_4phase` -> Wait `-139.13s`, Delay `-167.64s`, Mean Queue `-208.35 veh`, Throughput `+1226.80 veh/h`, Completion `+15.44%`
- **`peak`**: `symmetric_4phase` minus `split_4phase` -> Wait `-37.66s`, Delay `-33.13s`, Mean Queue `-14.28 veh`, Throughput `+895.60 veh/h`, Completion `+6.06%`
