# Fixed-Time 5x3 Benchmark Summary (`split_4phase` vs `symmetric_4phase`)

- **Controller**: `FixedTimeController` (`obs_dim=40`, `min_green=15.0s`)
- **Simulation Horizon**: `3600s` per run
- **Seeds**: `[42, 101, 202, 303, 404]` (5 seeds per cell, 20 runs total)

## Performance Summary Table (Mean ± Std)

| Signal Mode | Scenario | Wait Time (s) | System Wait (s) | Delay / Time Loss (s) | Mean Queue (veh) | Mean Queue (PCU) | Throughput (veh/h) | Completion Rate (%) | Pending End | Collisions | Teleports |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `split_4phase` | `normal` | 101.35 ± 4.74 | 194.79 ± 9.98 | 128.16 ± 5.71 | 207.89 ± 12.52 | 124.07 ± 5.94 | 6989.00 ± 95.86 | 87.96 ± 0.62 | 565.60 ± 42.45 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `split_4phase` | `peak` | 212.91 ± 1.69 | 551.98 ± 18.67 | 276.03 ± 1.82 | 652.67 ± 6.57 | 365.62 ± 4.20 | 9997.20 ± 106.19 | 67.67 ± 0.93 | 3680.00 ± 146.16 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `normal` | 59.60 ± 1.89 | 62.79 ± 2.30 | 81.42 ± 2.64 | 133.07 ± 4.42 | 72.77 ± 2.91 | 7627.40 ± 80.24 | 96.00 ± 0.62 | 14.60 ± 27.89 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `peak` | 217.41 ± 6.04 | 470.31 ± 13.11 | 291.84 ± 8.22 | 713.62 ± 14.74 | 386.57 ± 6.21 | 10469.80 ± 93.89 | 70.86 ± 0.83 | 3020.40 ± 164.90 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Per-Direction Average Wait Breakdown (Mean ± Std, s)

| Signal Mode | Scenario | Wait N (s) | Wait S (s) | Wait E (s) | Wait W (s) | Fairness (std, s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `split_4phase` | `normal` | 59.33 ± 11.36 | 55.07 ± 7.08 | 179.05 ± 10.46 | 184.84 ± 6.97 | 62.68 ± 5.30 |
| `split_4phase` | `peak` | 209.37 ± 5.84 | 209.26 ± 4.40 | 222.44 ± 11.88 | 219.61 ± 5.93 | 8.43 ± 1.66 |
| `symmetric_4phase` | `normal` | 56.21 ± 13.43 | 51.80 ± 11.33 | 71.36 ± 18.74 | 64.41 ± 24.34 | 16.47 ± 6.20 |
| `symmetric_4phase` | `peak` | 206.12 ± 3.91 | 202.28 ± 10.43 | 241.98 ± 14.94 | 247.70 ± 8.42 | 21.05 ± 4.66 |

## Mode Comparison (`symmetric_4phase` vs `split_4phase`)

- **`normal`**: `symmetric_4phase` minus `split_4phase` -> Wait `-41.75s`, System Wait `-132.00s`, Delay `-46.74s`, Mean Queue `-74.82 veh`, Throughput `+638.40 veh/h`, Completion `+8.04%`, Pending End `-551.00`
- **`peak`**: `symmetric_4phase` minus `split_4phase` -> Wait `+4.50s`, System Wait `-81.67s`, Delay `+15.81s`, Mean Queue `+60.95 veh`, Throughput `+472.60 veh/h`, Completion `+3.19%`, Pending End `-659.60`
