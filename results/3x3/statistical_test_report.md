# BAO CAO KIEM DINH Y NGHIA THONG KE (3x3 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **14/36** dat $p < 0.001$ va **19/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 1.76 | 1.9434e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 1.59 | 2.3099e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 2.99 | 6.1888e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 2.67 | 8.2892e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 2.07 | 1.4416e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 1.92 | 1.6735e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 1.34 | 2.9594e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 1.40 | 2.7918e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 1.43 | 2.7179e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 0.74 | 5.4352e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 2.39 | 1.0666e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 1.87 | 1.7488e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 1.29 | 3.1302e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 1.33 | 3.0042e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 49.46 | 2.5692e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 4.49 | 1.8098e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 141.82 | 9.7777e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 138.55 | 1.1698e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 1.46 | 2.6387e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 9.27 | 8.6740e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 31.74 | 5.7225e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 13.67 | 1.1129e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 5.99 | 6.1770e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 9.51 | 7.6445e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 36.95 | 2.0172e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 10.07 | 5.7409e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 7.84 | 1.9318e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 32.16 | 5.2297e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 21.01 | 8.5379e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 1.17 | 3.5271e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 6.89 | 3.4349e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 1.61 | 2.2624e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 61.74 | 5.1456e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 4.67 | 1.5778e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 27.10 | 1.6479e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 27.20 | 1.6078e-06 | **PASSED (p < 0.001)** |

---

## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)

### Max-Pressure vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +6.0% | -0.45 | 6.7821e-01 | -0.26 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +0.5% | -0.05 | 9.6540e-01 | -0.02 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -6.5% | 1.87 | 1.3518e-01 | 0.84 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +100.0% | -1.63 | 1.7781e-01 | -1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +70.7% | -1.44 | 2.2308e-01 | -0.91 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +1.4% | -0.12 | 9.0976e-01 | -0.06 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +1.2% | -0.11 | 9.1848e-01 | -0.05 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +5.4% | -0.45 | 6.7349e-01 | -0.22 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +6.7% | -0.55 | 6.0978e-01 | -0.27 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +4.5% | -0.23 | 8.3229e-01 | -0.16 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -7.5% | 0.44 | 6.8105e-01 | 0.29 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +1.0% | 2.02 | 1.1348e-01 | 0.79 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +1.0% | -0.22 | 8.3312e-01 | -0.09 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +1.6% | -0.33 | 7.5828e-01 | -0.14 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -542.8% | 11.44 | 3.3347e-04 | 6.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +52.0% | -1.53 | 2.0004e-01 | -1.09 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -20.9% | 27.64 | 1.0188e-05 | 17.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -2.5% | -26.44 | 1.2166e-05 | -16.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +12.3% | -3.90 | 1.7510e-02 | -1.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -20.5% | 7.32 | 1.8485e-03 | 3.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -6.5% | 3.58 | 2.3093e-02 | 2.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +38.7% | -11.54 | 3.2227e-04 | -5.51 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +46.0% | -11.33 | 3.4616e-04 | -2.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -19.5% | 9.61 | 6.5562e-04 | 4.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -27.5% | 13.86 | 1.5691e-04 | 7.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -22.5% | 9.44 | 7.0216e-04 | 3.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -20.8% | 8.49 | 1.0532e-03 | 3.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -50.1% | 11.26 | 3.5433e-04 | 7.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -60.6% | 8.69 | 9.6337e-04 | 6.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +1.9% | 2.95 | 4.1872e-02 | 1.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -13.9% | 11.25 | 3.5541e-04 | 2.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -8.7% | 6.06 | 3.7331e-03 | 1.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -398.6% | 17.26 | 6.6112e-05 | 9.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -78.0% | 6.90 | 2.3075e-03 | 3.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -21.4% | 10.23 | 5.1502e-04 | 6.47 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.0% | -9.88 | 5.8999e-04 | -6.25 | **Significant (p < 0.05)** |

### Q-Learning vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +18.2% | -1.63 | 1.7745e-01 | -0.91 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +13.8% | -1.72 | 1.6095e-01 | -0.81 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -14.9% | 5.02 | 7.4006e-03 | 2.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +100.0% | -1.63 | 1.7781e-01 | -1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +70.7% | -1.44 | 2.2308e-01 | -0.91 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +16.3% | -1.93 | 1.2533e-01 | -0.94 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +12.7% | -1.60 | 1.8569e-01 | -0.72 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +16.4% | -1.72 | 1.6008e-01 | -0.80 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +17.6% | -1.77 | 1.5161e-01 | -0.83 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +14.7% | -0.78 | 4.7776e-01 | -0.52 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | +9.0% | -0.65 | 5.5216e-01 | -0.42 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +1.6% | 3.58 | 2.3166e-02 | 1.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +7.0% | -1.92 | 1.2797e-01 | -0.77 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +7.5% | -1.89 | 1.3159e-01 | -0.80 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1303.6% | 6.35 | 3.1527e-03 | 3.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +69.9% | -2.09 | 1.0458e-01 | -1.47 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -3.0% | 2.60 | 6.0198e-02 | 1.64 | Not significant |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -0.3% | -2.62 | 5.8949e-02 | -1.66 | Not significant |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +6.0% | -1.45 | 2.2076e-01 | -0.48 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -10.2% | 4.99 | 7.5177e-03 | 2.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -19.2% | 13.44 | 1.7725e-04 | 5.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +30.7% | -6.32 | 3.1985e-03 | -2.62 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +23.9% | -3.07 | 3.7331e-02 | -1.13 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -8.0% | 4.96 | 7.7058e-03 | 1.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -14.8% | 11.06 | 3.8038e-04 | 4.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -10.7% | 7.12 | 2.0545e-03 | 2.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -9.3% | 6.00 | 3.8912e-03 | 1.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -42.8% | 6.15 | 3.5398e-03 | 4.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -36.1% | 5.95 | 4.0104e-03 | 4.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +1.4% | 1.50 | 2.0698e-01 | 0.64 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -5.9% | 11.05 | 3.8084e-04 | 1.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -2.1% | 2.25 | 8.8031e-02 | 0.37 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1374.8% | 22.24 | 2.4178e-05 | 13.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -126.6% | 3.38 | 2.7786e-02 | 1.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -7.9% | 11.31 | 3.4789e-04 | 7.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.7% | -11.35 | 3.4332e-04 | -7.18 | **Significant (p < 0.05)** |

### DQN vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +23.4% | -2.15 | 9.8440e-02 | -1.19 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +19.5% | -2.37 | 7.6925e-02 | -1.18 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -12.6% | 2.92 | 4.3308e-02 | 1.49 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +100.0% | -1.63 | 1.7781e-01 | -1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +70.7% | -1.44 | 2.2308e-01 | -0.91 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +21.4% | -2.51 | 6.5913e-02 | -1.26 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +19.4% | -2.33 | 8.0478e-02 | -1.11 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +23.2% | -2.42 | 7.2392e-02 | -1.13 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +24.4% | -2.45 | 7.0446e-02 | -1.14 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +20.2% | -0.77 | 4.8620e-01 | -0.66 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | +24.4% | -1.88 | 1.3258e-01 | -1.21 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +1.5% | 3.28 | 3.0494e-02 | 1.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +9.3% | -2.62 | 5.8707e-02 | -1.00 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +9.8% | -2.54 | 6.4160e-02 | -1.01 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -7553.6% | 7.83 | 1.4391e-03 | 4.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +71.7% | -2.01 | 1.1431e-01 | -1.48 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | +2.5% | -2.19 | 9.3957e-02 | -1.38 | Not significant |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | +0.3% | 2.12 | 1.0099e-01 | 1.34 | Not significant |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +14.7% | -5.60 | 5.0010e-03 | -1.18 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -12.7% | 5.08 | 7.0964e-03 | 2.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -15.5% | 7.77 | 1.4757e-03 | 4.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +40.4% | -8.43 | 1.0826e-03 | -3.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +43.5% | -12.21 | 2.5863e-04 | -2.20 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -12.4% | 5.53 | 5.2217e-03 | 2.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -17.6% | 8.52 | 1.0413e-03 | 4.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -13.1% | 6.02 | 3.8379e-03 | 2.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -11.6% | 5.26 | 6.2723e-03 | 1.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -62.1% | 8.78 | 9.2877e-04 | 5.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -44.5% | 5.54 | 5.2071e-03 | 3.64 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +2.3% | 3.12 | 3.5600e-02 | 1.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -9.5% | 9.92 | 5.7988e-04 | 1.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -4.3% | 3.25 | 3.1487e-02 | 0.68 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -7150.5% | 8.47 | 1.0665e-03 | 5.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -54.8% | 2.87 | 4.5425e-02 | 1.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -18.2% | 5.98 | 3.9247e-03 | 3.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -1.7% | -6.11 | 3.6390e-03 | -3.86 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

### DQN vs Q-Learning (Native)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +445.3% | 7.37 | 1.8048e-03 | 3.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -6.4% | -2.13 | 1.0071e-01 | -0.47 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -2.0% | -1.30 | 2.6456e-01 | -0.24 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -6.6% | -2.13 | 1.0073e-01 | -0.47 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +391.6% | 6.77 | 2.4885e-03 | 4.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -9.2% | -3.01 | 3.9728e-02 | -0.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -3.1% | -1.42 | 2.2906e-01 | -0.89 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +2.2% | 1.36 | 2.4641e-01 | 0.35 | Not significant |
