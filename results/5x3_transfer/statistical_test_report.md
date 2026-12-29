# BAO CAO KIEM DINH Y NGHIA THONG KE (5x3 RTOR TRANSFER STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **26/36** dat $p < 0.001$ va **31/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 6.70 | 4.8957e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 12.63 | 4.4522e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 35.56 | 2.4369e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 1.23 | 3.2526e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 1.24 | 3.2053e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 11.03 | 1.3384e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 13.66 | 2.2975e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 9.33 | 4.8916e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 8.66 | 8.4009e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 1.66 | 1.8357e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 5.68 | 1.3538e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 1.52 | 2.2077e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 4.07 | 8.1335e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 3.40 | 1.8406e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 81.68 | 2.8646e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 1.27 | 3.0995e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 314.42 | 4.7450e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 312.11 | 5.1761e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 7.65 | 2.0176e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 10.53 | 1.9288e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 54.60 | 2.5017e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 13.31 | 2.8640e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 12.85 | 3.8597e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 10.87 | 1.5034e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 11.09 | 1.2869e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 12.91 | 3.6990e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 13.15 | 3.1673e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 4.04 | 8.4069e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 8.39 | 1.0625e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 3.06 | 2.8039e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 12.19 | 5.9576e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 9.30 | 5.0054e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 655.55 | 7.8118e-25 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 14.47 | 1.3978e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 301.57 | 7.7621e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 291.57 | 1.1547e-20 | **PASSED (p < 0.001)** |

---

## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)

### Max-Pressure vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -3.1% | 3.07 | 3.7371e-02 | 0.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -3.2% | 3.06 | 3.7628e-02 | 0.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +13.5% | -8.94 | 8.6625e-04 | -2.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -6.6% | 5.04 | 7.2948e-03 | 0.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -0.5% | 0.43 | 6.8763e-01 | 0.05 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +1.1% | -1.10 | 3.3243e-01 | -0.09 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +1.6% | -1.51 | 2.0540e-01 | -0.12 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +6.0% | -0.87 | 4.3550e-01 | -0.35 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -25.9% | 7.66 | 1.5581e-03 | 1.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.1% | -1.55 | 1.9703e-01 | -0.13 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -2.2% | 5.23 | 6.4035e-03 | 0.33 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -2.2% | 5.15 | 6.7656e-03 | 0.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -484.6% | 10.93 | 3.9750e-04 | 7.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -94.4% | 4.14 | 1.4412e-02 | 1.68 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -41.7% | 100.43 | 5.8942e-08 | 63.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -4.5% | -89.04 | 9.5380e-08 | -56.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -10.6% | 11.33 | 3.4581e-04 | 0.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +18.6% | -5.73 | 4.5973e-03 | -3.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +32.3% | -32.43 | 5.3903e-06 | -13.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -80.7% | 18.59 | 4.9239e-05 | 3.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -83.3% | 11.58 | 3.1750e-04 | 2.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +14.9% | -4.47 | 1.1093e-02 | -2.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +22.1% | -5.94 | 4.0220e-03 | -3.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +22.1% | -5.48 | 5.4123e-03 | -3.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +22.0% | -5.42 | 5.6271e-03 | -3.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +23.5% | -2.89 | 4.4496e-02 | -1.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +8.3% | -2.08 | 1.0654e-01 | -1.47 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -1.6% | -5.62 | 4.9154e-03 | -0.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +13.5% | -5.64 | 4.8730e-03 | -2.51 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +9.7% | -4.38 | 1.1892e-02 | -1.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -507.8% | 21.25 | 2.9020e-05 | 12.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -242.9% | 20.78 | 3.1661e-05 | 5.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -52.0% | 60.81 | 4.3808e-07 | 38.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -4.5% | -67.10 | 2.9550e-07 | -42.44 | **Significant (p < 0.05)** |

### Q-Learning (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -17.1% | 5.03 | 7.3407e-03 | 2.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -17.8% | 5.03 | 7.3123e-03 | 2.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +15.5% | -7.57 | 1.6324e-03 | -2.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -24.5% | 7.52 | 1.6762e-03 | 2.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -13.1% | 3.85 | 1.8257e-02 | 1.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -11.3% | 3.14 | 3.4952e-02 | 1.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -10.7% | 2.96 | 4.1695e-02 | 0.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +21.9% | -2.51 | 6.6029e-02 | -1.18 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -12.3% | 2.15 | 9.7709e-02 | 0.96 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.5% | -2.31 | 8.1684e-02 | -0.48 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -6.9% | 7.07 | 2.1066e-03 | 1.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -6.9% | 7.10 | 2.0770e-03 | 0.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1471.5% | 17.12 | 6.8357e-05 | 10.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -47.0% | 1.37 | 2.4327e-01 | 0.87 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -35.4% | 43.11 | 1.7304e-06 | 27.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -3.9% | -45.04 | 1.4533e-06 | -28.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -9.1% | 2.77 | 5.0509e-02 | 0.88 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +17.5% | -4.82 | 8.4924e-03 | -2.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +26.2% | -16.25 | 8.3966e-05 | -13.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -70.4% | 33.65 | 4.6538e-06 | 4.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -75.2% | 13.09 | 1.9661e-04 | 2.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +13.6% | -3.74 | 2.0153e-02 | -1.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +21.8% | -6.14 | 3.5625e-03 | -3.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +21.9% | -5.95 | 4.0037e-03 | -2.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +21.9% | -5.96 | 3.9808e-03 | -2.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +29.8% | -3.08 | 3.6870e-02 | -2.36 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +20.5% | -9.21 | 7.7097e-04 | -5.73 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -1.1% | -1.95 | 1.2300e-01 | -0.63 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +12.3% | -5.52 | 5.2727e-03 | -2.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +9.0% | -3.93 | 1.7104e-02 | -1.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1305.7% | 11.32 | 3.4748e-04 | 7.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -123.0% | 5.28 | 6.1897e-03 | 3.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -39.8% | 27.14 | 1.0961e-05 | 17.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -3.4% | -27.23 | 1.0823e-05 | -17.22 | **Significant (p < 0.05)** |

### Q-Learning (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -82.2% | 3.07 | 3.7220e-02 | 1.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -67.6% | 5.32 | 6.0159e-03 | 2.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -32.1% | 12.34 | 2.4800e-04 | 3.86 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -3420000000.0% | 1.11 | 3.2935e-01 | 0.70 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -465.1% | 1.11 | 3.2748e-01 | 0.70 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -70.9% | 4.80 | 8.6634e-03 | 2.59 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -62.4% | 5.45 | 5.5195e-03 | 2.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -64.2% | 4.89 | 8.0965e-03 | 2.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -64.8% | 4.77 | 8.8221e-03 | 2.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -12.6% | 0.90 | 4.1917e-01 | 0.42 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -86.4% | 3.14 | 3.4980e-02 | 1.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -1.7% | -2.39 | 7.5279e-02 | -1.02 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -21.0% | 4.75 | 8.9462e-03 | 1.73 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -21.7% | 4.37 | 1.1973e-02 | 1.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1094.6% | 7.19 | 1.9813e-03 | 4.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -181.5% | 1.32 | 2.5830e-01 | 0.83 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | +9.2% | -3.74 | 2.0126e-02 | -2.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | +1.0% | 3.70 | 2.0814e-02 | 2.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -33.9% | 5.79 | 4.4233e-03 | 3.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +33.5% | -14.26 | 1.4031e-04 | -4.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +5.2% | -2.44 | 7.1384e-02 | -1.73 | Not significant |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -161.8% | 9.97 | 5.6928e-04 | 7.70 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -196.8% | 10.95 | 3.9448e-04 | 8.09 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +33.9% | -15.87 | 9.2053e-05 | -4.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +39.9% | -15.56 | 9.9604e-05 | -5.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +38.9% | -15.49 | 1.0144e-04 | -4.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +38.5% | -15.62 | 9.8037e-05 | -4.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +14.4% | -1.84 | 1.3995e-01 | -0.91 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +0.2% | -0.03 | 9.7385e-01 | -0.02 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -4.1% | -4.89 | 8.1161e-03 | -2.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +27.4% | -19.97 | 3.7117e-05 | -3.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +20.8% | -16.58 | 7.7529e-05 | -2.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1468.0% | 13.01 | 2.0121e-04 | 8.45 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -243.5% | 4.54 | 1.0530e-02 | 3.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -1.9% | 0.59 | 5.8944e-01 | 0.37 | Not significant |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.1% | -0.53 | 6.2247e-01 | -0.34 | Not significant |

### DQN (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -27.5% | 7.79 | 1.4655e-03 | 2.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -28.6% | 7.79 | 1.4667e-03 | 2.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -5.3% | 2.55 | 6.3062e-02 | 0.75 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -31.3% | 7.64 | 1.5749e-03 | 2.20 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -24.1% | 6.09 | 3.6834e-03 | 1.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -24.6% | 5.99 | 3.9018e-03 | 1.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -24.9% | 5.81 | 4.3727e-03 | 1.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +14.2% | -1.40 | 2.3275e-01 | -0.72 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -23.2% | 7.17 | 2.0078e-03 | 1.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.5% | -2.71 | 5.3740e-02 | -0.53 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -9.9% | 7.65 | 1.5681e-03 | 1.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -9.9% | 7.57 | 1.6364e-03 | 1.20 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -8868.8% | 20.72 | 3.2046e-05 | 12.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -14.7% | 0.54 | 6.1503e-01 | 0.26 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -37.0% | 38.84 | 2.6244e-06 | 24.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -4.0% | -38.53 | 2.7106e-06 | -24.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -27.1% | 4.30 | 1.2691e-02 | 2.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -1.2% | 0.11 | 9.2043e-01 | 0.08 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +12.0% | -4.08 | 1.5054e-02 | -2.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -96.7% | 4.51 | 1.0740e-02 | 2.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -95.3% | 3.91 | 1.7383e-02 | 1.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -4.2% | 0.36 | 7.3476e-01 | 0.29 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +3.6% | -0.30 | 7.7804e-01 | -0.23 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +3.7% | -0.32 | 7.6700e-01 | -0.26 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +3.5% | -0.31 | 7.7351e-01 | -0.25 | Not significant |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +7.5% | -0.57 | 5.9774e-01 | -0.44 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -2.9% | 0.33 | 7.5953e-01 | 0.24 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -2.9% | -3.92 | 1.7196e-02 | -1.18 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +2.5% | -0.32 | 7.6191e-01 | -0.28 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -2.5% | 0.36 | 7.3996e-01 | 0.31 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8912.7% | 35.36 | 3.8179e-06 | 22.47 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -63.4% | 1.23 | 2.8586e-01 | 0.84 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -28.6% | 31.62 | 5.9628e-06 | 20.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.4% | -32.71 | 5.2079e-06 | -20.69 | **Significant (p < 0.05)** |

### DQN (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +5.8% | -3.50 | 2.4860e-02 | -0.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +6.0% | -3.50 | 2.4891e-02 | -0.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +11.5% | -9.42 | 7.0902e-04 | -1.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +3.4% | -2.18 | 9.4573e-02 | -0.35 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +8.0% | -4.50 | 1.0783e-02 | -0.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +8.2% | -4.12 | 1.4579e-02 | -0.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +8.2% | -3.93 | 1.7050e-02 | -0.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +8.1% | -1.08 | 3.4169e-01 | -0.47 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -12.1% | 3.70 | 2.0921e-02 | 0.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +0.1% | 0.89 | 4.2305e-01 | 0.11 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +0.4% | -0.88 | 4.2879e-01 | -0.07 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +0.4% | -0.88 | 4.2685e-01 | -0.06 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -7335.8% | 7.84 | 1.4290e-03 | 4.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -79.1% | 4.16 | 1.4113e-02 | 1.45 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -28.8% | 28.74 | 8.7296e-06 | 18.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -3.1% | -29.25 | 8.1359e-06 | -18.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -17.6% | 9.39 | 7.1714e-04 | 1.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +20.9% | -4.73 | 9.1106e-03 | -3.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +27.9% | -14.59 | 1.2846e-04 | -7.12 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -103.2% | 67.23 | 2.9334e-07 | 5.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -112.9% | 19.65 | 3.9596e-05 | 4.13 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +16.9% | -3.52 | 2.4410e-02 | -2.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +27.5% | -6.96 | 2.2383e-03 | -4.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +27.8% | -6.58 | 2.7589e-03 | -3.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +27.9% | -6.59 | 2.7519e-03 | -3.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -0.5% | 0.17 | 8.7356e-01 | 0.04 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -19.3% | 4.88 | 8.1491e-03 | 2.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -3.2% | -5.68 | 4.7302e-03 | -1.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +17.0% | -5.66 | 4.7964e-03 | -3.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +12.3% | -4.08 | 1.5139e-02 | -2.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -9275.8% | 32.33 | 5.4539e-06 | 20.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -258.5% | 7.19 | 1.9866e-03 | 4.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -73.9% | 47.99 | 1.1282e-06 | 30.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -6.3% | -44.21 | 1.5651e-06 | -27.96 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

### DQN vs Q-Learning (Fine-Tuned)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +522.5% | 7.91 | 1.3825e-03 | 4.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -48.3% | -3.20 | 3.2812e-02 | -1.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -33.0% | -13.68 | 1.6558e-04 | -5.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -43.9% | -5.34 | 5.9220e-03 | -3.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +497.9% | 37.09 | 3.1544e-06 | 16.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -12.2% | -3.04 | 3.8442e-02 | -2.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -24.0% | -7.82 | 1.4417e-03 | -5.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +18.9% | 3.33 | 2.9099e-02 | 2.49 | **Significant (p < 0.05)** |

### DQN vs Q-Learning (Zero-Shot)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +470.7% | 18.16 | 5.4070e-05 | 10.59 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +8.9% | 1.54 | 1.9791e-01 | 0.83 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +24.6% | 5.94 | 4.0304e-03 | 3.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +9.2% | 1.54 | 1.9763e-01 | 0.84 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +541.1% | 50.45 | 9.2363e-07 | 17.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +16.5% | 2.55 | 6.3448e-02 | 1.58 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +19.2% | 5.12 | 6.8835e-03 | 2.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +22.6% | 1.93 | 1.2571e-01 | 1.35 | Not significant |
