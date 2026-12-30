# BAO CAO KIEM DINH Y NGHIA THONG KE (5x3 RTOR TRANSFER STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **30/36** dat $p < 0.001$ va **33/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 19.75 | 8.4065e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 19.81 | 8.1521e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 39.70 | 7.6883e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 1.00 | 4.3891e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 0.00 | 1.0000e+00 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 15.66 | 6.9828e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 23.02 | 1.9419e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 13.54 | 2.4743e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 12.01 | 6.7171e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 6.64 | 5.1878e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 6.70 | 4.9009e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 0.07 | 9.9587e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 3.40 | 1.8389e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 2.65 | 4.8080e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 61.82 | 6.4039e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 5.93 | 1.0515e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 261.29 | 4.1977e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 267.01 | 3.2552e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 19.52 | 9.3518e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 150.19 | 2.7032e-17 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 234.69 | 1.4817e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 12.25 | 5.7292e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 6.70 | 4.8993e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 134.80 | 9.4325e-17 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 121.35 | 3.1642e-16 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 99.50 | 3.0684e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 91.63 | 7.8183e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 10.86 | 1.5111e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 48.79 | 8.5033e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 12.87 | 3.8067e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 49.99 | 6.5332e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 36.30 | 1.9665e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 574.49 | 3.7549e-24 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 117.74 | 4.4767e-16 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 451.39 | 6.5803e-23 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 473.06 | 3.7732e-23 | **PASSED (p < 0.001)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -574.5% | 6.95 | 2.2524e-03 | 4.23 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -522.7% | 9.07 | 8.1958e-04 | 5.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -242.9% | 20.78 | 3.1661e-05 | 5.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -52.0% | 60.81 | 4.3808e-07 | 38.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -4.5% | -67.10 | 2.9550e-07 | -42.44 | **Significant (p < 0.05)** |

### Q-Learning (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -4.1% | 1.55 | 1.9589e-01 | 0.52 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -4.3% | 1.55 | 1.9560e-01 | 0.52 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +7.1% | -2.55 | 6.3198e-02 | -1.42 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -7.0% | 2.77 | 5.0472e-02 | 0.82 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -3.1% | 1.05 | 3.5457e-01 | 0.43 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -1.9% | 0.63 | 5.6053e-01 | 0.18 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -1.5% | 0.49 | 6.4803e-01 | 0.14 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +36.2% | -3.85 | 1.8266e-02 | -2.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -0.6% | 0.11 | 9.1942e-01 | 0.06 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.1% | -0.91 | 4.1291e-01 | -0.08 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -2.4% | 3.67 | 2.1392e-02 | 0.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -2.4% | 3.71 | 2.0632e-02 | 0.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1360.7% | 13.04 | 1.9972e-04 | 7.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +19.8% | -0.80 | 4.6700e-01 | -0.38 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -17.6% | 28.31 | 9.2700e-06 | 17.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -1.9% | -30.62 | 6.7739e-06 | -19.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -7.9% | 3.70 | 2.0890e-02 | 0.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +19.5% | -4.64 | 9.7577e-03 | -3.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +33.1% | -30.52 | 6.8689e-06 | -15.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -73.9% | 18.77 | 4.7465e-05 | 3.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -76.0% | 17.84 | 5.7995e-05 | 2.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +14.0% | -3.20 | 3.2951e-02 | -2.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +23.5% | -5.15 | 6.7306e-03 | -3.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +23.8% | -4.98 | 7.6215e-03 | -3.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +23.9% | -4.97 | 7.6262e-03 | -3.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +33.0% | -5.41 | 5.6405e-03 | -2.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +18.3% | -8.44 | 1.0805e-03 | -3.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -1.4% | -2.65 | 5.6770e-02 | -0.80 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +13.2% | -4.60 | 1.0012e-02 | -2.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +9.7% | -3.50 | 2.4855e-02 | -1.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1368.8% | 13.00 | 2.0179e-04 | 8.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -100.7% | 5.97 | 3.9429e-03 | 2.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -59.8% | 29.37 | 8.0011e-06 | 18.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -5.1% | -29.26 | 8.1251e-06 | -18.50 | **Significant (p < 0.05)** |

### Q-Learning (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +6.0% | -2.66 | 5.6615e-02 | -0.56 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +6.2% | -2.65 | 5.7088e-02 | -0.56 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +15.5% | -9.32 | 7.3773e-04 | -2.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +3.4% | -1.39 | 2.3715e-01 | -0.31 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +5.5% | -2.39 | 7.5364e-02 | -0.54 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +6.7% | -3.55 | 2.3854e-02 | -0.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +7.1% | -3.88 | 1.7782e-02 | -0.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +13.5% | -1.81 | 1.4390e-01 | -0.82 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -7.2% | 1.61 | 1.8165e-01 | 0.52 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.1% | -0.95 | 3.9699e-01 | -0.05 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +0.6% | -0.90 | 4.1967e-01 | -0.09 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +0.6% | -0.89 | 4.2505e-01 | -0.08 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1618.3% | 8.62 | 9.9369e-04 | 5.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +12.3% | -0.45 | 6.7462e-01 | -0.22 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -39.7% | 15.65 | 9.7301e-05 | 9.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -4.3% | -15.90 | 9.1362e-05 | -10.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -3.4% | 1.23 | 2.8450e-01 | 0.36 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +18.1% | -4.84 | 8.4063e-03 | -3.05 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +23.4% | -13.37 | 1.8073e-04 | -10.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -59.8% | 19.58 | 4.0120e-05 | 3.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -57.1% | 21.51 | 2.7651e-05 | 2.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +14.2% | -3.80 | 1.9095e-02 | -2.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +19.4% | -4.93 | 7.8550e-03 | -3.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +19.4% | -4.78 | 8.8068e-03 | -2.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +19.3% | -4.78 | 8.7638e-03 | -2.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +28.4% | -4.09 | 1.4996e-02 | -2.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +1.0% | -0.47 | 6.6037e-01 | -0.28 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -0.6% | -1.07 | 3.4545e-01 | -0.38 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +11.9% | -5.10 | 6.9848e-03 | -2.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +9.1% | -3.86 | 1.8073e-02 | -1.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1378.5% | 29.29 | 8.0941e-06 | 18.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -38.3% | 1.98 | 1.1866e-01 | 1.16 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -33.0% | 33.86 | 4.5385e-06 | 21.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.8% | -34.61 | 4.1583e-06 | -21.89 | **Significant (p < 0.05)** |

### DQN (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -46.3% | 21.95 | 2.5484e-05 | 4.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -48.2% | 21.97 | 2.5409e-05 | 4.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -33.5% | 47.86 | 1.1400e-06 | 5.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -43.7% | 18.72 | 4.7983e-05 | 4.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -46.7% | 25.12 | 1.4905e-05 | 5.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -46.2% | 18.77 | 4.7458e-05 | 3.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -46.1% | 18.25 | 5.3072e-05 | 3.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +23.6% | -3.00 | 3.9861e-02 | -1.47 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -40.6% | 38.20 | 2.8036e-06 | 3.36 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.3% | -1.59 | 1.8679e-01 | -0.29 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -13.7% | 16.11 | 8.6932e-05 | 2.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -13.7% | 15.87 | 9.2152e-05 | 1.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -7535.3% | 8.14 | 1.2412e-03 | 5.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -97.9% | 6.40 | 3.0670e-03 | 1.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | +2.7% | -4.00 | 1.6130e-02 | -2.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | +0.3% | 3.84 | 1.8452e-02 | 2.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -51.2% | 9.72 | 6.2755e-04 | 4.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -35.8% | 7.81 | 1.4514e-03 | 5.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -1.9% | 1.19 | 2.9850e-01 | 0.98 | Not significant |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -100.1% | 10.48 | 4.6780e-04 | 4.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -101.5% | 7.67 | 1.5518e-03 | 3.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -37.6% | 8.49 | 1.0536e-03 | 6.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -26.9% | 5.83 | 4.3053e-03 | 4.59 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -26.4% | 6.44 | 2.9856e-03 | 3.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -26.3% | 6.62 | 2.7055e-03 | 3.59 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +7.6% | -1.05 | 3.5491e-01 | -0.65 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -29.1% | 22.45 | 2.3330e-05 | 7.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -7.1% | -7.52 | 1.6781e-03 | -3.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -17.1% | 6.94 | 2.2640e-03 | 3.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -23.5% | 9.56 | 6.6988e-04 | 3.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -7894.1% | 29.30 | 8.0763e-06 | 18.62 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -421.4% | 16.49 | 7.9202e-05 | 10.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -6.5% | 6.76 | 2.4910e-03 | 4.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.6% | -6.77 | 2.4802e-03 | -4.28 | **Significant (p < 0.05)** |

### DQN (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +0.8% | -0.55 | 6.1421e-01 | -0.09 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +0.9% | -0.54 | 6.1923e-01 | -0.09 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -7.6% | 3.45 | 2.6011e-02 | 0.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -60000000.0% | 1.00 | 3.7390e-01 | 0.63 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +0.5% | -0.38 | 7.2380e-01 | -0.06 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +1.8% | -1.14 | 3.1751e-01 | -0.21 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +2.4% | -1.33 | 2.5555e-01 | -0.22 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +2.6% | -1.37 | 2.4204e-01 | -0.22 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +10.1% | -0.97 | 3.8664e-01 | -0.60 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -25.7% | 6.09 | 3.6860e-03 | 1.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +0.0% | 0.23 | 8.2689e-01 | 0.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -0.1% | 0.22 | 8.3380e-01 | 0.02 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -0.1% | 0.22 | 8.3403e-01 | 0.02 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -8927.7% | 12.50 | 2.3544e-04 | 7.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -42.4% | 1.86 | 1.3678e-01 | 0.78 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -9.2% | 8.70 | 9.5986e-04 | 5.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -1.0% | -8.76 | 9.3805e-04 | -5.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -8.6% | 4.62 | 9.9050e-03 | 0.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +20.2% | -4.50 | 1.0821e-02 | -3.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +14.2% | -8.61 | 1.0001e-03 | -7.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -80.4% | 16.61 | 7.6950e-05 | 4.02 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -80.3% | 9.87 | 5.9114e-04 | 2.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +17.7% | -3.89 | 1.7698e-02 | -2.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +23.1% | -5.03 | 7.3289e-03 | -3.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +22.5% | -4.67 | 9.4966e-03 | -3.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +22.1% | -4.58 | 1.0196e-02 | -2.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +18.3% | -2.81 | 4.8433e-02 | -1.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +0.8% | -0.24 | 8.2272e-01 | -0.16 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -1.1% | -3.39 | 2.7429e-02 | -0.64 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +14.4% | -4.74 | 9.0425e-03 | -2.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +10.7% | -3.61 | 2.2552e-02 | -1.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8090.2% | 33.79 | 4.5772e-06 | 21.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -262.1% | 9.85 | 5.9642e-04 | 7.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -28.4% | 32.27 | 5.4969e-06 | 20.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.4% | -35.29 | 3.8470e-06 | -22.32 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

### DQN vs Q-Learning (Fine-Tuned)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +425.4% | 12.00 | 2.7678e-04 | 6.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +5.4% | 1.58 | 1.8972e-01 | 0.49 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +27.4% | 14.70 | 1.2462e-04 | 2.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +5.7% | 1.58 | 1.9023e-01 | 0.49 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +453.9% | 30.04 | 7.3169e-06 | 17.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +5.1% | 2.56 | 6.2357e-02 | 0.69 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +11.9% | 13.21 | 1.8959e-04 | 4.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -2.5% | -1.20 | 2.9695e-01 | -0.74 | Not significant |

### DQN vs Q-Learning (Zero-Shot)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +422.7% | 7.28 | 1.8900e-03 | 4.13 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +40.5% | 10.70 | 4.3152e-04 | 5.09 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +43.7% | 18.20 | 5.3642e-05 | 9.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +42.1% | 10.70 | 4.3266e-04 | 5.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +444.3% | 25.06 | 1.5047e-05 | 14.36 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +40.1% | 8.37 | 1.1137e-03 | 4.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +52.4% | 19.90 | 3.7620e-05 | 16.19 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +68.6% | 38.69 | 2.6662e-06 | 20.58 | **Significant (p < 0.05)** |
