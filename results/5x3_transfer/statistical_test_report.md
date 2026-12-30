# BAO CAO KIEM DINH Y NGHIA THONG KE (5x3 RTOR TRANSFER STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **30/36** dat $p < 0.001$ va **33/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 14.94 | 1.0572e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 14.97 | 1.0418e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 38.67 | 1.0138e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 0.88 | 5.0940e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 0.00 | 1.0000e+00 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 14.05 | 1.8038e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 14.07 | 1.7842e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 13.24 | 2.9983e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 12.41 | 5.1322e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 5.99 | 9.8881e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 10.73 | 1.6717e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 0.83 | 5.3903e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 6.84 | 4.2711e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 5.62 | 1.4465e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 242.40 | 1.0138e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 5.37 | 1.8803e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 94.96 | 5.2156e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 95.05 | 5.1604e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 9.62 | 3.8769e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 99.20 | 3.1749e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 222.76 | 2.7320e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 8.83 | 7.3500e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 3.91 | 9.8478e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 88.54 | 1.1538e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 96.32 | 4.4359e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 89.07 | 1.0773e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 85.62 | 1.6838e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 8.28 | 1.1657e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 19.85 | 7.9947e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 12.88 | 3.7698e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 47.63 | 1.1016e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 31.88 | 7.5327e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 767.70 | 1.1908e-25 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 93.60 | 6.1466e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 288.28 | 1.3204e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 294.62 | 1.0218e-20 | **PASSED (p < 0.001)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -499.6% | 9.93 | 5.7757e-04 | 7.03 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -636.2% | 11.98 | 2.7824e-04 | 7.55 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1142.7% | 7.25 | 1.9214e-03 | 4.33 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1384.4% | 25.25 | 1.4602e-05 | 17.32 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1290.3% | 13.82 | 1.5879e-04 | 9.43 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1493.0% | 12.71 | 2.2082e-04 | 7.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -38.3% | 1.98 | 1.1866e-01 | 1.16 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -33.0% | 33.86 | 4.5385e-06 | 21.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.8% | -34.61 | 4.1583e-06 | -21.89 | **Significant (p < 0.05)** |

### DQN (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -63.9% | 4.11 | 1.4714e-02 | 2.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -66.5% | 4.11 | 1.4709e-02 | 2.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -41.4% | 5.84 | 4.2928e-03 | 4.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -20000000.0% | 1.00 | 3.7390e-01 | 0.63 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -0.0% | N/A (const) | N/A | N/A | No diff (const) |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -62.3% | 4.23 | 1.3342e-02 | 2.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -66.9% | 3.84 | 1.8452e-02 | 2.62 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -66.6% | 3.98 | 1.6469e-02 | 2.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -66.8% | 3.98 | 1.6372e-02 | 2.62 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +4.6% | -0.37 | 7.2748e-01 | -0.27 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -67.2% | 4.42 | 1.1476e-02 | 3.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -1.0% | -3.39 | 2.7476e-02 | -1.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -19.4% | 4.36 | 1.2084e-02 | 2.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -19.4% | 4.42 | 1.1512e-02 | 2.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -7598.1% | 20.36 | 3.4344e-05 | 12.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -203.6% | 2.39 | 7.5565e-02 | 1.50 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -18.3% | 6.00 | 3.8825e-03 | 3.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -2.0% | -5.96 | 3.9676e-03 | -3.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -44.7% | 7.71 | 1.5204e-03 | 2.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -34.8% | 7.40 | 1.7814e-03 | 4.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +1.9% | -1.67 | 1.7033e-01 | -1.11 | Not significant |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -115.8% | 6.33 | 3.1906e-03 | 3.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -85.0% | 4.26 | 1.3099e-02 | 1.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -37.9% | 7.72 | 1.5151e-03 | 4.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -26.8% | 5.39 | 5.7143e-03 | 3.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -26.6% | 5.72 | 4.6341e-03 | 3.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -26.6% | 5.78 | 4.4509e-03 | 3.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +5.8% | -0.54 | 6.2097e-01 | -0.39 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -35.0% | 5.40 | 5.6812e-03 | 2.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -7.7% | -7.89 | 1.3927e-03 | -3.38 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -15.5% | 5.66 | 4.8073e-03 | 2.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -23.0% | 8.50 | 1.0511e-03 | 3.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8008.6% | 69.48 | 2.5709e-07 | 42.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -373.6% | 11.84 | 2.9102e-04 | 8.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -22.9% | 13.42 | 1.7849e-04 | 8.49 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.0% | -13.18 | 1.9145e-04 | -8.34 | **Significant (p < 0.05)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -7638.6% | 20.46 | 3.3701e-05 | 13.15 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8242.8% | 29.82 | 7.5311e-06 | 18.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -262.1% | 9.85 | 5.9642e-04 | 7.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -28.4% | 32.27 | 5.4969e-06 | 20.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.4% | -35.29 | 3.8470e-06 | -22.32 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

### DQN vs Q-Learning (Fine-Tuned)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +456.6% | 21.35 | 2.8460e-05 | 10.64 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +5.4% | 1.58 | 1.8972e-01 | 0.49 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +27.4% | 14.70 | 1.2462e-04 | 2.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +5.7% | 1.58 | 1.9023e-01 | 0.49 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +423.7% | 26.95 | 1.1266e-05 | 14.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +5.1% | 2.56 | 6.2357e-02 | 0.69 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +11.9% | 13.21 | 1.8959e-04 | 4.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -2.5% | -1.20 | 2.9695e-01 | -0.74 | Not significant |

### DQN vs Q-Learning (Zero-Shot)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +519.5% | 22.41 | 2.3460e-05 | 9.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +57.4% | 4.34 | 1.2219e-02 | 2.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +52.2% | 9.45 | 6.9841e-04 | 5.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +59.7% | 4.34 | 1.2222e-02 | 2.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +446.3% | 44.19 | 1.5678e-06 | 32.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +34.0% | 6.42 | 3.0200e-03 | 2.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +46.7% | 25.88 | 1.3251e-05 | 16.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +67.5% | 17.60 | 6.1178e-05 | 9.90 | **Significant (p < 0.05)** |
