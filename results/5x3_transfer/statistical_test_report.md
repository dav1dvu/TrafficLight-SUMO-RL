# BAO CAO KIEM DINH Y NGHIA THONG KE (5x3 RTOR TRANSFER STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **34/36** dat $p < 0.001$ va **36/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 9.69 | 3.6568e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 27.75 | 3.0745e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 43.23 | 3.1146e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 6.98 | 3.7471e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 4.39 | 5.6030e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 25.92 | 6.0729e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 30.46 | 1.2016e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 21.93 | 3.1028e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 20.45 | 6.0515e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 6.69 | 4.9518e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 13.89 | 1.9913e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 5.81 | 1.1862e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 10.39 | 2.1385e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 9.58 | 3.9877e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 124.42 | 2.3748e-16 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 13.97 | 1.8898e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 103.66 | 1.9227e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 101.58 | 2.4240e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 30.49 | 1.1905e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 276.53 | 2.1554e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 119.33 | 3.8383e-16 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 21.03 | 4.6376e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 11.44 | 9.9937e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 255.52 | 5.4602e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 338.33 | 1.9973e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 294.04 | 1.0458e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 268.98 | 2.9854e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 53.93 | 2.8617e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 101.77 | 2.3713e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 29.99 | 1.4066e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 103.43 | 1.9732e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 60.81 | 7.6818e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 362.10 | 8.9508e-22 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 62.45 | 5.7273e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 286.35 | 1.4289e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 296.21 | 9.5888e-21 | **PASSED (p < 0.001)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -583.0% | 8.02 | 1.3111e-03 | 4.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -94.4% | 4.14 | 1.4412e-02 | 1.68 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -41.7% | 100.43 | 5.8942e-08 | 63.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -4.5% | -89.04 | 9.5380e-08 | -56.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +12.4% | -12.64 | 2.2546e-04 | -4.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +36.6% | -135.77 | 1.7652e-08 | -32.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +30.1% | -44.78 | 1.4870e-06 | -23.88 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +6.0% | -14.33 | 1.3771e-04 | -1.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -3.5% | 2.15 | 9.7510e-02 | 0.65 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +34.2% | -54.81 | 6.6316e-07 | -36.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +37.3% | -198.92 | 3.8318e-09 | -17.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +37.0% | -94.48 | 7.5237e-08 | -50.12 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +36.9% | -88.01 | 9.9923e-08 | -41.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +18.2% | -6.44 | 2.9990e-03 | -4.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +5.3% | -3.00 | 3.9816e-02 | -2.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +5.7% | 17.03 | 6.9664e-05 | 4.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +22.9% | -50.33 | 9.3243e-07 | -12.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +23.9% | -37.34 | 3.0706e-06 | -8.18 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -604.7% | 22.49 | 2.3127e-05 | 14.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -121.9% | 14.53 | 1.3060e-04 | 10.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -50.5% | 75.89 | 1.8064e-07 | 48.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -4.3% | -76.01 | 1.7951e-07 | -48.08 | **Significant (p < 0.05)** |

### Q-Learning (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -14.7% | 3.31 | 2.9521e-02 | 1.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -15.2% | 3.32 | 2.9461e-02 | 1.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +12.4% | -3.56 | 2.3667e-02 | -2.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -19.7% | 4.37 | 1.1938e-02 | 2.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -11.9% | 2.50 | 6.6807e-02 | 1.55 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -9.9% | 1.97 | 1.2061e-01 | 0.98 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -9.2% | 1.81 | 1.4534e-01 | 0.84 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +22.6% | -2.03 | 1.1273e-01 | -1.41 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -16.9% | 2.28 | 8.5003e-02 | 1.45 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.2% | -1.42 | 2.2740e-01 | -0.15 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -5.8% | 3.98 | 1.6398e-02 | 1.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -5.8% | 4.05 | 1.5473e-02 | 0.88 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1239.0% | 15.58 | 9.9155e-05 | 9.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -32.4% | 0.79 | 4.7242e-01 | 0.61 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -32.4% | 37.46 | 3.0332e-06 | 23.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -3.5% | -35.84 | 3.6189e-06 | -22.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +6.1% | -2.29 | 8.4106e-02 | -1.06 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +13.6% | -6.13 | 3.5856e-03 | -4.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +2.5% | -1.85 | 1.3791e-01 | -1.31 | Not significant |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +9.3% | -2.63 | 5.7921e-02 | -1.20 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +2.1% | -0.62 | 5.7174e-01 | -0.23 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +13.0% | -6.44 | 2.9869e-03 | -3.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +11.9% | -8.28 | 1.1632e-03 | -5.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +11.4% | -8.67 | 9.7192e-04 | -4.09 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +11.2% | -8.50 | 1.0521e-03 | -3.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +39.4% | -14.41 | 1.3471e-04 | -8.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +22.0% | -17.71 | 5.9731e-05 | -8.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +2.7% | 3.33 | 2.8997e-02 | 1.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +6.5% | -8.63 | 9.9330e-04 | -2.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +8.4% | -5.90 | 4.1315e-03 | -1.64 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1165.9% | 27.43 | 1.0513e-05 | 16.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | +51.0% | -3.55 | 2.3783e-02 | -2.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | +2.5% | -2.95 | 4.1795e-02 | -1.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | +0.2% | 2.99 | 4.0495e-02 | 1.89 | **Significant (p < 0.05)** |

### Q-Learning (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -216.9% | 3.54 | 2.3965e-02 | 2.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -112.6% | 10.96 | 3.9403e-04 | 4.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -48.7% | 12.54 | 2.3261e-04 | 5.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -26260000000.0% | 2.66 | 5.6332e-02 | 1.68 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -2963.4% | 2.14 | 9.9429e-02 | 1.35 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -115.5% | 10.82 | 4.1367e-04 | 4.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -102.9% | 14.02 | 1.5004e-04 | 5.62 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -107.1% | 11.48 | 3.2877e-04 | 4.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -109.0% | 10.77 | 4.2116e-04 | 4.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -81.6% | 5.28 | 6.1590e-03 | 2.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -196.6% | 5.18 | 6.5854e-03 | 2.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -5.3% | -4.05 | 1.5477e-02 | -1.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -30.9% | 15.19 | 1.0962e-04 | 3.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -35.6% | 9.36 | 7.2700e-04 | 3.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1272.2% | 38.28 | 2.7802e-06 | 26.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -618.3% | 6.51 | 2.8793e-03 | 3.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | +10.3% | -6.31 | 3.2284e-03 | -3.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | +1.1% | 6.34 | 3.1761e-03 | 4.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +9.1% | -6.41 | 3.0510e-03 | -2.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +39.1% | -22.84 | 2.1756e-05 | -17.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +7.9% | -7.81 | 1.4533e-03 | -4.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +6.3% | -2.42 | 7.2550e-02 | -1.47 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -10.7% | 3.12 | 3.5495e-02 | 1.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +39.2% | -23.51 | 1.9391e-05 | -16.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +40.2% | -17.50 | 6.2586e-05 | -13.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +39.7% | -20.38 | 3.4218e-05 | -11.47 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +39.5% | -20.65 | 3.2516e-05 | -10.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +15.1% | -10.83 | 4.1264e-04 | -6.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +10.4% | -3.91 | 1.7431e-02 | -2.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +5.8% | 9.60 | 6.5697e-04 | 3.86 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +26.0% | -16.84 | 7.2885e-05 | -6.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +27.1% | -26.37 | 1.2298e-05 | -6.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1500.4% | 7.84 | 1.4318e-03 | 4.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -34.7% | 1.44 | 2.2367e-01 | 1.03 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -3.2% | 6.71 | 2.5703e-03 | 4.24 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.3% | -6.53 | 2.8404e-03 | -4.13 | **Significant (p < 0.05)** |

### DQN (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -67.8% | 4.29 | 1.2713e-02 | 2.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -62.0% | 5.48 | 5.3910e-03 | 2.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -7.7% | 2.02 | 1.1373e-01 | 0.73 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -820000000.0% | 1.57 | 1.9125e-01 | 0.99 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -213.2% | 1.21 | 2.9224e-01 | 0.77 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -65.2% | 5.28 | 6.1912e-03 | 2.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -59.2% | 5.11 | 6.9418e-03 | 2.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -60.8% | 4.89 | 8.1247e-03 | 2.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -61.4% | 4.88 | 8.1802e-03 | 2.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -23.0% | 0.86 | 4.4016e-01 | 0.45 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -53.5% | 3.00 | 3.9808e-02 | 1.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -1.4% | -4.67 | 9.5538e-03 | -1.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -20.1% | 5.33 | 5.9642e-03 | 1.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -20.2% | 5.25 | 6.3028e-03 | 1.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -8054.8% | 21.38 | 2.8296e-05 | 13.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -147.3% | 2.01 | 1.1462e-01 | 1.10 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -25.2% | 6.12 | 3.6187e-03 | 3.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -2.8% | -6.03 | 3.8036e-03 | -3.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -19.1% | 5.73 | 4.6013e-03 | 3.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -10.6% | 5.27 | 6.2021e-03 | 3.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +1.2% | -0.69 | 5.2712e-01 | -0.35 | Not significant |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -28.5% | 6.16 | 3.5187e-03 | 3.51 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -29.9% | 5.81 | 4.3733e-03 | 3.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -11.5% | 5.69 | 4.6992e-03 | 3.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -2.1% | 2.97 | 4.1311e-02 | 0.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -1.9% | 2.70 | 5.4357e-02 | 1.34 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -1.8% | 2.58 | 6.1174e-02 | 1.25 | Not significant |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -27.3% | 12.22 | 2.5725e-04 | 7.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -68.0% | 13.70 | 1.6442e-04 | 7.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -7.8% | -6.06 | 3.7360e-03 | -3.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -0.1% | 0.13 | 9.0004e-01 | 0.03 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -7.4% | 5.98 | 3.9413e-03 | 1.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8275.7% | 46.15 | 1.3186e-06 | 29.19 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -187.7% | 8.00 | 1.3226e-03 | 5.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -25.5% | 6.70 | 2.5798e-03 | 4.24 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.2% | -6.69 | 2.5929e-03 | -4.23 | **Significant (p < 0.05)** |

### DQN (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +5.9% | -4.61 | 9.9850e-03 | -0.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +6.1% | -4.60 | 1.0068e-02 | -0.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +13.2% | -16.09 | 8.7224e-05 | -2.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +3.1% | -2.09 | 1.0486e-01 | -0.34 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +7.2% | -6.03 | 3.8125e-03 | -0.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +7.6% | -7.52 | 1.6768e-03 | -0.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +7.7% | -7.57 | 1.6315e-03 | -0.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +16.8% | -2.59 | 6.0751e-02 | -0.96 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -9.8% | 2.83 | 4.7181e-02 | 0.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.1% | -2.42 | 7.2620e-02 | -0.14 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +0.6% | -1.44 | 2.2290e-01 | -0.09 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +0.6% | -1.44 | 2.2224e-01 | -0.08 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -8769.7% | 11.33 | 3.4583e-04 | 7.13 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -62.7% | 2.14 | 9.8677e-02 | 1.13 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -31.2% | 16.39 | 8.1082e-05 | 10.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -3.4% | -16.71 | 7.5224e-05 | -10.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +8.3% | -6.24 | 3.3590e-03 | -2.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +42.8% | -48.16 | 1.1122e-06 | -30.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +19.6% | -15.07 | 1.1285e-04 | -9.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -4.2% | 4.45 | 1.1256e-02 | 1.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -15.6% | 7.84 | 1.4315e-03 | 2.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +40.3% | -38.74 | 2.6516e-06 | -28.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +45.5% | -44.73 | 1.4943e-06 | -21.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +45.3% | -54.67 | 6.7018e-07 | -27.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +45.2% | -50.06 | 9.5295e-07 | -25.33 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -7.5% | 1.25 | 2.7919e-01 | 0.79 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -12.0% | 2.58 | 6.1389e-02 | 1.71 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +3.6% | 7.13 | 2.0459e-03 | 2.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +29.8% | -51.66 | 8.4031e-07 | -12.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +29.0% | -39.87 | 2.3642e-06 | -8.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -9060.8% | 20.01 | 3.6830e-05 | 12.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -220.6% | 17.34 | 6.4953e-05 | 12.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -84.8% | 27.39 | 1.0568e-05 | 17.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -7.3% | -28.68 | 8.8026e-06 | -18.14 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +509.0% | 16.72 | 7.5039e-05 | 11.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +46.3% | 3.04 | 3.8468e-02 | 1.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +22.9% | 3.15 | 3.4426e-02 | 2.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +40.6% | 3.59 | 2.2878e-02 | 2.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +561.6% | 33.42 | 4.7810e-06 | 24.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +26.7% | 10.03 | 5.5479e-04 | 3.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +1.4% | 0.64 | 5.5821e-01 | 0.38 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +28.1% | 9.80 | 6.0811e-04 | 5.42 | **Significant (p < 0.05)** |