# BAO CAO KIEM DINH Y NGHIA THONG KE (5x3 RTOR TRANSFER STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **29/36** dat $p < 0.001$ va **31/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 12.59 | 4.5519e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 12.64 | 4.4114e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 73.25 | 9.7252e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 2.67 | 4.7056e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 0.00 | 1.0000e+00 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 8.64 | 8.5817e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 14.21 | 1.6346e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 8.31 | 1.1381e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 7.35 | 2.6573e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 8.35 | 1.0977e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 10.88 | 1.4971e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 0.31 | 9.0460e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 1.64 | 1.8663e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 1.29 | 3.0219e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 85.80 | 1.6460e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 21.18 | 4.3430e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 158.93 | 1.4024e-17 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 161.94 | 1.1280e-17 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 2.33 | 7.3445e-02 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 30.02 | 1.3905e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 281.30 | 1.7617e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 10.56 | 1.8944e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 6.94 | 3.8773e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 22.41 | 2.5227e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 30.89 | 1.0408e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 25.28 | 7.7909e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 24.30 | 1.1463e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 14.91 | 1.0758e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 29.83 | 1.4853e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 3.19 | 2.3934e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 13.57 | 2.4271e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 7.57 | 2.1839e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 974.78 | 6.9016e-27 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 42.98 | 3.3152e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 329.33 | 2.7457e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 339.57 | 1.9128e-21 | **PASSED (p < 0.001)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -592.8% | 9.06 | 8.2300e-04 | 6.18 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -586.6% | 9.41 | 7.1005e-04 | 5.87 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1229.7% | 10.88 | 4.0479e-04 | 6.47 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1464.6% | 23.23 | 2.0369e-05 | 14.78 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1251.4% | 18.15 | 5.4204e-05 | 10.75 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1425.2% | 20.99 | 3.0446e-05 | 12.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -38.3% | 1.98 | 1.1866e-01 | 1.16 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -33.0% | 33.86 | 4.5385e-06 | 21.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.8% | -34.61 | 4.1583e-06 | -21.89 | **Significant (p < 0.05)** |

### DQN (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -29.7% | 12.36 | 2.4633e-04 | 3.86 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -31.0% | 12.34 | 2.4794e-04 | 3.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -40.5% | 16.48 | 7.9442e-05 | 7.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -120000000.0% | 1.63 | 1.7781e-01 | 1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -26.0% | 11.38 | 3.4005e-04 | 3.33 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -29.5% | 14.24 | 1.4112e-04 | 3.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -28.5% | 14.02 | 1.5030e-04 | 2.62 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -28.2% | 13.75 | 1.6208e-04 | 2.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +10.4% | -1.87 | 1.3481e-01 | -0.57 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -35.2% | 10.63 | 4.4288e-04 | 3.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.5% | -2.57 | 6.2137e-02 | -0.51 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -8.2% | 13.97 | 1.5239e-04 | 1.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -8.2% | 14.10 | 1.4672e-04 | 1.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -7841.8% | 10.66 | 4.3825e-04 | 6.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -145.1% | 4.77 | 8.8500e-03 | 2.86 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -17.8% | 13.85 | 1.5768e-04 | 8.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -2.0% | -13.82 | 1.5904e-04 | -8.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -14.0% | 3.87 | 1.7948e-02 | 1.51 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -7.1% | 1.36 | 2.4544e-01 | 0.94 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -0.3% | 0.30 | 7.8228e-01 | 0.21 | Not significant |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -47.6% | 11.00 | 3.8881e-04 | 2.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -35.2% | 19.02 | 4.5006e-05 | 1.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -8.2% | 1.61 | 1.8339e-01 | 1.05 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -3.8% | 0.74 | 4.9866e-01 | 0.52 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -3.3% | 0.65 | 5.5040e-01 | 0.39 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -3.1% | 0.62 | 5.6644e-01 | 0.37 | Not significant |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -2.4% | 0.31 | 7.7241e-01 | 0.19 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -6.2% | 2.88 | 4.4913e-02 | 1.64 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -3.2% | -5.08 | 7.0612e-03 | -1.59 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -1.9% | 0.63 | 5.6082e-01 | 0.30 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -4.5% | 1.41 | 2.3194e-01 | 0.63 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -7682.3% | 47.77 | 1.1493e-06 | 30.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -161.0% | 8.60 | 1.0061e-03 | 4.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -16.0% | 10.39 | 4.8445e-04 | 6.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -1.4% | -10.59 | 4.4951e-04 | -6.70 | **Significant (p < 0.05)** |

### DQN (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +8.0% | -3.89 | 1.7622e-02 | -1.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +8.3% | -3.90 | 1.7604e-02 | -1.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +6.6% | -4.36 | 1.2104e-02 | -1.09 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +7.2% | -3.54 | 2.4004e-02 | -0.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +11.5% | -6.30 | 3.2350e-03 | -1.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +13.8% | -6.31 | 3.2191e-03 | -1.36 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +14.4% | -6.23 | 3.3817e-03 | -1.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +39.8% | -5.31 | 6.0427e-03 | -2.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | +7.9% | -1.97 | 1.2020e-01 | -0.83 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +0.3% | 2.32 | 8.1192e-02 | 0.24 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +2.3% | -3.58 | 2.3249e-02 | -0.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +2.3% | -3.58 | 2.3258e-02 | -0.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -8100.4% | 12.68 | 2.2256e-04 | 8.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +63.0% | -1.71 | 1.6291e-01 | -1.25 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -12.5% | 11.22 | 3.5937e-04 | 7.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -1.4% | -11.24 | 3.5712e-04 | -7.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +0.3% | -0.12 | 9.1056e-01 | -0.03 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +17.5% | -5.32 | 5.9916e-03 | -3.05 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +6.6% | -8.25 | 1.1768e-03 | -3.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -39.0% | 12.55 | 2.3206e-04 | 2.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -42.0% | 27.76 | 1.0022e-05 | 1.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +17.1% | -4.86 | 8.2721e-03 | -2.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +17.5% | -5.40 | 5.7049e-03 | -3.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +17.4% | -4.93 | 7.8795e-03 | -2.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +17.3% | -4.83 | 8.4386e-03 | -2.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +2.5% | -0.36 | 7.4011e-01 | -0.20 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -15.7% | 4.27 | 1.2916e-02 | 3.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +0.5% | 0.75 | 4.9409e-01 | 0.28 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +12.6% | -5.74 | 4.5697e-03 | -2.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +10.8% | -4.74 | 9.0405e-03 | -1.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8533.1% | 38.23 | 2.7956e-06 | 23.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -175.4% | 7.18 | 1.9915e-03 | 4.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -14.7% | 11.43 | 3.3418e-04 | 7.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -1.3% | -11.56 | 3.2023e-04 | -7.31 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

### DQN vs Q-Learning (Fine-Tuned)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +506.8% | 11.40 | 3.3817e-04 | 6.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -2.1% | -0.67 | 5.4244e-01 | -0.22 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +10.6% | 5.25 | 6.2862e-03 | 1.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -2.2% | -0.66 | 5.4331e-01 | -0.22 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +466.0% | 29.23 | 8.1533e-06 | 19.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -3.5% | -3.38 | 2.7876e-02 | -0.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +21.9% | 10.19 | 5.2222e-04 | 8.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +0.8% | 0.90 | 4.2011e-01 | 0.27 | Not significant |

### DQN vs Q-Learning (Zero-Shot)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +497.2% | 10.44 | 4.7587e-04 | 5.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +24.6% | 8.87 | 8.9403e-04 | 4.38 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +51.2% | 26.79 | 1.1538e-05 | 17.70 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +25.6% | 8.85 | 8.9930e-04 | 4.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +397.4% | 43.02 | 1.7447e-06 | 23.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +5.6% | 3.93 | 1.7083e-02 | 0.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +50.0% | 39.76 | 2.3918e-06 | 18.45 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +33.0% | 10.53 | 4.5992e-04 | 5.08 | **Significant (p < 0.05)** |
