# BAO CAO KIEM DINH Y NGHIA THONG KE (5x3 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 72 phep kiem dinh bien ngau nhien (72 tong so, bo qua 0 phep thu bien hang so), **46/72** dat $p < 0.001$ va **65/72** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Split 4-Phase | S1 Normal (8,000 veh/h) | System Avg Wait (s) | 10.06 | 2.7207e-03 | p < 0.05 |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | 49.28 | 1.6341e-06 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | 218.13 | 3.6803e-10 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Pending Vehicles at End | 8.02 | 6.1538e-03 | p < 0.05 |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | 3.34 | 7.0468e-02 | p >= 0.05 |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | 58.07 | 6.7474e-07 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (veh) | 43.33 | 3.2382e-06 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (m) | 42.08 | 3.7751e-06 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (PCU) | 39.08 | 5.5575e-06 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Max Waiting Time (s) | 3.77 | 5.3654e-02 | p >= 0.05 |
| Split 4-Phase | S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | 2.99 | 8.8232e-02 | p >= 0.05 |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Throughput (veh/h) | 3.58 | 6.0501e-02 | p >= 0.05 |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Total CO2 (kg) | 29.02 | 2.5293e-05 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | 38.68 | 5.8682e-06 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Inference Time (ms) | 5390.43 | 1.8891e-18 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Fairness Index (s) | 35.11 | 9.6619e-06 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Phase Switch Count | 630.22 | 7.0351e-13 | **PASSED (p < 0.001)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Effective Green Ratio | 627.31 | 7.2314e-13 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | System Avg Wait (s) | 8.52 | 4.9702e-03 | p < 0.05 |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | 20.89 | 1.2346e-04 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | 132.10 | 6.7245e-09 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Pending Vehicles at End | 9.71 | 3.1040e-03 | p < 0.05 |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | 5.42 | 2.1087e-02 | p < 0.05 |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | 8.46 | 5.0955e-03 | p < 0.05 |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (veh) | 5.76 | 1.7630e-02 | p < 0.05 |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (m) | 11.43 | 1.6616e-03 | p < 0.05 |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (PCU) | 13.98 | 7.3290e-04 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Max Waiting Time (s) | 26.74 | 3.7903e-05 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | 183.23 | 1.0163e-09 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Throughput (veh/h) | 15.52 | 4.6932e-04 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Total CO2 (kg) | 7.15 | 9.0105e-03 | p < 0.05 |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | 14.83 | 5.7105e-04 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Inference Time (ms) | 6615.64 | 5.5350e-19 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Fairness Index (s) | 207.54 | 4.9209e-10 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Phase Switch Count | 65.63 | 3.4546e-07 | **PASSED (p < 0.001)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Effective Green Ratio | 66.70 | 3.1597e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | System Avg Wait (s) | 15.68 | 4.4885e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | 12.02 | 1.3646e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | 4.22 | 4.0854e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Pending Vehicles at End | 4.23 | 4.0747e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | 9.45 | 3.4282e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | 18.42 | 2.1978e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (veh) | 10.77 | 2.1005e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (m) | 9.48 | 3.3941e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (PCU) | 9.13 | 3.8881e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Max Waiting Time (s) | 6.10 | 1.4855e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | 20.51 | 1.3448e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Throughput (veh/h) | 3.74 | 5.4806e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Total CO2 (kg) | 17.90 | 2.5056e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | 12.67 | 1.1030e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Inference Time (ms) | 4689.45 | 4.3535e-18 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Fairness Index (s) | 2.14 | 1.6083e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Phase Switch Count | 29.18 | 2.4601e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Effective Green Ratio | 29.16 | 2.4687e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | System Avg Wait (s) | 15.32 | 4.9682e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | 196.86 | 6.6943e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | 98.30 | 3.6237e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Pending Vehicles at End | 8.61 | 4.7888e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | 0.01 | 9.8932e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | 184.45 | 9.7779e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (veh) | 273.76 | 9.7316e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (m) | 366.16 | 1.7561e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (PCU) | 353.30 | 2.1684e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Max Waiting Time (s) | 56.05 | 8.1766e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | 47.64 | 1.9592e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Throughput (veh/h) | 26.40 | 4.0343e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Total CO2 (kg) | 454.05 | 4.9215e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | 265.26 | 1.1710e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Inference Time (ms) | 286.12 | 7.5083e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Fairness Index (s) | 183.01 | 1.0232e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Phase Switch Count | 398.27 | 1.0687e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Effective Green Ratio | 437.43 | 6.1368e-12 | **PASSED (p < 0.001)** |

---

## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)

### DQN vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |

### Max-Pressure vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Split 4-Phase | S1 Normal (8,000 veh/h) | System Avg Wait (s) | -21.6% | 6.97 | 2.2310e-03 | 2.45 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -27.4% | 11.25 | 3.5510e-04 | 5.51 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | +21.9% | -12.69 | 2.2240e-04 | -9.66 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Pending Vehicles at End | -19.3% | 3.07 | 3.7157e-02 | 2.26 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | -17.9% | 2.78 | 4.9981e-02 | 1.18 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -29.3% | 13.20 | 1.9005e-04 | 6.07 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (veh) | -27.5% | 10.11 | 5.3868e-04 | 5.24 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (m) | -26.1% | 11.29 | 3.5094e-04 | 5.04 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -25.3% | 11.37 | 3.4091e-04 | 4.83 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Max Waiting Time (s) | -12.7% | 3.77 | 1.9543e-02 | 1.58 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | +1.2% | -1.17 | 3.0798e-01 | -0.30 | Not significant |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Throughput (veh/h) | -2.2% | -4.23 | 1.3350e-02 | -1.68 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Total CO2 (kg) | -13.2% | 9.78 | 6.1247e-04 | 4.37 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -14.9% | 12.20 | 2.5876e-04 | 4.97 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Inference Time (ms) | -714.2% | 65.09 | 3.3369e-07 | 42.86 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Fairness Index (s) | +44.3% | -10.86 | 4.0823e-04 | -6.94 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Phase Switch Count | -58.5% | 43.48 | 1.6727e-06 | 27.50 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Effective Green Ratio | -5.0% | -45.91 | 1.3467e-06 | -29.03 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | System Avg Wait (s) | +5.9% | -19.49 | 4.0870e-05 | -1.88 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | +8.1% | -4.56 | 1.0321e-02 | -3.09 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | +23.6% | -13.51 | 1.7364e-04 | -9.34 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Pending Vehicles at End | +7.4% | -11.03 | 3.8451e-04 | -1.98 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | +5.9% | -6.20 | 3.4335e-03 | -1.33 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | +2.6% | -1.82 | 1.4237e-01 | -1.20 | Not significant |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (veh) | +5.1% | -2.44 | 7.1496e-02 | -1.76 | Not significant |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (m) | +7.5% | -4.45 | 1.1270e-02 | -2.57 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (PCU) | +8.5% | -5.33 | 5.9827e-03 | -2.86 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Max Waiting Time (s) | -57.7% | 7.97 | 1.3429e-03 | 6.11 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | -78.1% | 22.42 | 2.3417e-05 | 12.23 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Throughput (veh/h) | +1.6% | 3.69 | 2.0964e-02 | 1.35 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Total CO2 (kg) | +3.7% | -4.18 | 1.3906e-02 | -2.24 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | +6.0% | -6.45 | 2.9733e-03 | -2.75 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Inference Time (ms) | -691.7% | 87.80 | 1.0087e-07 | 54.13 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Fairness Index (s) | -1636.7% | 24.84 | 1.5589e-05 | 17.02 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Phase Switch Count | -52.8% | 9.39 | 7.1558e-04 | 5.94 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Effective Green Ratio | -3.9% | -9.46 | 6.9602e-04 | -5.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | System Avg Wait (s) | -8.3% | 1.76 | 1.5285e-01 | 1.25 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -11.1% | 2.83 | 4.7352e-02 | 1.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | +3.3% | -0.80 | 4.6737e-01 | -0.53 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Pending Vehicles at End | +78.1% | -0.86 | 4.3713e-01 | -0.56 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | +44.3% | -0.84 | 4.4676e-01 | -0.55 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -13.6% | 2.94 | 4.2304e-02 | 1.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (veh) | -11.4% | 2.82 | 4.7915e-02 | 1.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (m) | -10.8% | 2.41 | 7.3551e-02 | 1.55 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -10.6% | 2.25 | 8.7738e-02 | 1.46 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Max Waiting Time (s) | -38.1% | 2.57 | 6.1883e-02 | 1.61 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | -30.4% | 6.37 | 3.1183e-03 | 3.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Throughput (veh/h) | -0.5% | -1.80 | 1.4612e-01 | -0.40 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Total CO2 (kg) | -5.3% | 2.45 | 7.0453e-02 | 1.76 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -5.2% | 2.32 | 8.1522e-02 | 1.45 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Inference Time (ms) | -625.5% | 110.33 | 4.0473e-08 | 52.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Fairness Index (s) | +25.9% | -0.85 | 4.4076e-01 | -0.69 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Phase Switch Count | -25.2% | 24.01 | 1.7837e-05 | 15.19 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Effective Green Ratio | -2.8% | -24.42 | 1.6693e-05 | -15.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | System Avg Wait (s) | +9.9% | -11.07 | 3.7906e-04 | -3.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | +29.2% | -36.16 | 3.4922e-06 | -11.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | +17.5% | -18.88 | 4.6334e-05 | -12.49 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Pending Vehicles at End | +9.0% | -4.61 | 9.9523e-03 | -1.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | -0.3% | 0.25 | 8.1482e-01 | 0.07 | Not significant |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | +26.8% | -31.08 | 6.3843e-06 | -10.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (veh) | +29.2% | -45.38 | 1.4108e-06 | -13.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (m) | +28.5% | -49.40 | 1.0046e-06 | -16.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (PCU) | +28.1% | -46.59 | 1.2700e-06 | -16.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Max Waiting Time (s) | +30.3% | -21.16 | 2.9493e-05 | -5.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | +20.9% | -17.60 | 6.1154e-05 | -6.24 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Throughput (veh/h) | +5.4% | 18.57 | 4.9482e-05 | 4.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Total CO2 (kg) | +17.0% | -38.58 | 2.6963e-06 | -16.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | +18.9% | -29.15 | 8.2407e-06 | -12.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Inference Time (ms) | -692.1% | 30.73 | 6.6791e-06 | 18.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Fairness Index (s) | -388.9% | 27.09 | 1.1042e-05 | 10.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Phase Switch Count | -31.2% | 31.23 | 6.2639e-06 | 19.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Effective Green Ratio | -2.8% | -32.36 | 5.4339e-06 | -20.47 | **Significant (p < 0.05)** |

### Q-Learning vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Split 4-Phase | S1 Normal (8,000 veh/h) | System Avg Wait (s) | -14.4% | 9.43 | 7.0546e-04 | 2.86 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -9.8% | 4.96 | 7.7131e-03 | 2.48 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | +0.6% | -0.38 | 7.2573e-01 | -0.27 | Not significant |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Pending Vehicles at End | -17.3% | 5.83 | 4.3166e-03 | 2.22 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | -20.2% | 4.15 | 1.4267e-02 | 2.14 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -10.0% | 5.37 | 5.8105e-03 | 2.56 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (veh) | -8.4% | 3.41 | 2.7013e-02 | 1.68 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (m) | -7.9% | 3.18 | 3.3633e-02 | 1.85 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -7.7% | 3.08 | 3.6762e-02 | 1.90 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Max Waiting Time (s) | -10.2% | 1.70 | 1.6462e-01 | 1.42 | Not significant |
| Split 4-Phase | S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | -5.8% | 1.55 | 1.9538e-01 | 1.21 | Not significant |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Throughput (veh/h) | -1.3% | -5.99 | 3.9096e-03 | -0.99 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Total CO2 (kg) | -3.5% | 2.76 | 5.0772e-02 | 1.22 | Not significant |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -4.9% | 4.48 | 1.1019e-02 | 2.24 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Inference Time (ms) | -1219.3% | 128.54 | 2.1970e-08 | 77.86 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Fairness Index (s) | +3.2% | -0.34 | 7.5015e-01 | -0.28 | Not significant |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Phase Switch Count | -16.2% | 10.16 | 5.2931e-04 | 6.42 | **Significant (p < 0.05)** |
| Split 4-Phase | S1 Normal (8,000 veh/h) | Effective Green Ratio | -1.4% | -9.64 | 6.4865e-04 | -6.09 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | System Avg Wait (s) | -3.6% | 2.93 | 4.2623e-02 | 0.90 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | -1.7% | 2.09 | 1.0529e-01 | 0.92 | Not significant |
| Split 4-Phase | S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | +12.2% | -14.75 | 1.2288e-04 | -8.03 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Pending Vehicles at End | -5.6% | 4.66 | 9.5970e-03 | 1.08 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | -5.2% | 3.25 | 3.1451e-02 | 0.87 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | -3.1% | 3.11 | 3.5892e-02 | 1.87 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (veh) | -0.3% | 0.34 | 7.5064e-01 | 0.13 | Not significant |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (m) | +0.2% | -0.33 | 7.5709e-01 | -0.13 | Not significant |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (PCU) | +0.4% | -0.56 | 6.0540e-01 | -0.21 | Not significant |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Max Waiting Time (s) | -11.3% | 1.38 | 2.3837e-01 | 0.74 | Not significant |
| Split 4-Phase | S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | -14.3% | 4.34 | 1.2294e-02 | 2.49 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Throughput (veh/h) | -3.0% | -5.54 | 5.1914e-03 | -2.23 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Total CO2 (kg) | +1.1% | -2.26 | 8.6570e-02 | -1.01 | Not significant |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | -0.7% | 0.99 | 3.7753e-01 | 0.46 | Not significant |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Inference Time (ms) | -1344.2% | 116.74 | 3.2291e-08 | 71.89 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Fairness Index (s) | -294.9% | 3.28 | 3.0586e-02 | 2.17 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Phase Switch Count | -21.4% | 26.83 | 1.1465e-05 | 16.97 | **Significant (p < 0.05)** |
| Split 4-Phase | S2 Peak (14,800 veh/h) | Effective Green Ratio | -1.6% | -28.82 | 8.6259e-06 | -18.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | System Avg Wait (s) | -44.6% | 4.61 | 9.9251e-03 | 2.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -27.9% | 5.30 | 6.1049e-03 | 3.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | -12.8% | 2.65 | 5.7006e-02 | 1.18 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Pending Vehicles at End | -358.9% | 1.68 | 1.6827e-01 | 1.16 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | -363.8% | 2.59 | 6.0437e-02 | 1.83 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -32.3% | 7.27 | 1.9022e-03 | 4.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (veh) | -25.6% | 4.98 | 7.6086e-03 | 2.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (m) | -26.7% | 4.58 | 1.0185e-02 | 2.64 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -27.2% | 4.50 | 1.0805e-02 | 2.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Max Waiting Time (s) | -44.8% | 5.74 | 4.5677e-03 | 2.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | -42.5% | 8.77 | 9.3186e-04 | 4.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Throughput (veh/h) | -2.1% | -3.95 | 1.6881e-02 | -1.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Total CO2 (kg) | -13.4% | 7.16 | 2.0133e-03 | 3.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -14.2% | 6.25 | 3.3342e-03 | 3.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Inference Time (ms) | -1179.3% | 85.72 | 1.1105e-07 | 55.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Fairness Index (s) | -25.4% | 1.76 | 1.5286e-01 | 0.64 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Phase Switch Count | -8.6% | 2.17 | 9.5524e-02 | 1.37 | Not significant |
| Symmetric 4-Phase | S1 Normal (8,000 veh/h) | Effective Green Ratio | -0.9% | -2.13 | 9.9757e-02 | -1.35 | Not significant |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | System Avg Wait (s) | +8.6% | -7.45 | 1.7378e-03 | -3.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | +26.0% | -38.41 | 2.7446e-06 | -9.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | +0.3% | -0.26 | 8.1061e-01 | -0.13 | Not significant |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Pending Vehicles at End | +10.1% | -6.27 | 3.3100e-03 | -2.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | -0.4% | 0.22 | 8.3740e-01 | 0.10 | Not significant |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | +25.6% | -32.46 | 5.3693e-06 | -9.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (veh) | +26.3% | -32.12 | 5.6018e-06 | -12.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (m) | +25.9% | -44.12 | 1.5784e-06 | -14.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Mean Queue (PCU) | +25.7% | -44.88 | 1.4734e-06 | -13.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Max Waiting Time (s) | +24.4% | -14.17 | 1.4396e-04 | -6.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | +21.2% | -12.90 | 2.0855e-04 | -5.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Throughput (veh/h) | +4.8% | 9.08 | 8.1456e-04 | 3.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Total CO2 (kg) | +16.6% | -47.50 | 1.1755e-06 | -18.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | +18.7% | -55.07 | 6.5088e-07 | -11.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Inference Time (ms) | -1314.0% | 21.26 | 2.8940e-05 | 13.18 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Fairness Index (s) | -385.9% | 29.77 | 7.5804e-06 | 12.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Phase Switch Count | -7.5% | 7.55 | 1.6468e-03 | 4.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak (14,800 veh/h) | Effective Green Ratio | -0.7% | -8.12 | 1.2520e-03 | -5.13 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |