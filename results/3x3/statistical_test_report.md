# BAO CAO KIEM DINH Y NGHIA THONG KE (3x3 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **14/36** dat $p < 0.001$ va **19/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 0.89 | 4.6730e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 0.82 | 4.9988e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 6.06 | 5.8864e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 2.67 | 8.2892e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 2.07 | 1.4416e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 0.96 | 4.3734e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 0.67 | 5.8195e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 0.70 | 5.6380e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 0.72 | 5.5416e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 0.37 | 7.7670e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 0.63 | 6.0914e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 1.51 | 2.5042e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 0.64 | 6.0129e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 0.66 | 5.8767e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 80.04 | 7.5229e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 3.77 | 3.2065e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 85.89 | 4.4384e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 88.05 | 3.6805e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 1.83 | 1.8224e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 11.59 | 2.7551e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 29.69 | 8.9768e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 16.40 | 3.8864e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 8.79 | 1.1226e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 12.91 | 1.5305e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 34.12 | 3.4922e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 10.62 | 4.3565e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 8.46 | 1.3527e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 52.25 | 1.7317e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 30.18 | 8.0476e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 1.44 | 2.6749e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 7.53 | 2.3091e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 1.94 | 1.6400e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 126.67 | 2.3278e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 2.96 | 6.3749e-02 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 55.71 | 1.0891e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 54.90 | 1.2105e-08 | **PASSED (p < 0.001)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -485.0% | 16.53 | 7.8425e-05 | 9.49 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -516.7% | 20.39 | 3.4188e-05 | 13.37 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1296.4% | 8.96 | 8.5726e-04 | 5.36 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1343.9% | 37.09 | 3.1567e-06 | 22.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -126.6% | 3.38 | 2.7786e-02 | 1.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -7.9% | 11.31 | 3.4789e-04 | 7.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.7% | -11.35 | 3.4332e-04 | -7.18 | **Significant (p < 0.05)** |

### DQN vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +3.1% | -0.31 | 7.7477e-01 | -0.15 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -2.6% | 0.33 | 7.5496e-01 | 0.14 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -19.1% | 6.23 | 3.3743e-03 | 2.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +100.0% | -1.63 | 1.7781e-01 | -1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +70.7% | -1.44 | 2.2308e-01 | -0.91 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -0.2% | 0.03 | 9.7804e-01 | 0.01 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -3.5% | 0.47 | 6.6239e-01 | 0.18 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -0.8% | 0.09 | 9.3194e-01 | 0.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +0.1% | -0.01 | 9.8992e-01 | -0.01 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +1.9% | -0.10 | 9.2338e-01 | -0.06 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -6.4% | 0.45 | 6.7335e-01 | 0.28 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +0.9% | 2.07 | 1.0726e-01 | 0.64 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +0.4% | -0.10 | 9.2156e-01 | -0.04 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +0.9% | -0.25 | 8.1459e-01 | -0.09 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -8110.9% | 9.80 | 6.0836e-04 | 6.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +26.4% | -1.05 | 3.5285e-01 | -0.55 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -4.1% | 2.69 | 5.4723e-02 | 1.70 | Not significant |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -0.5% | -2.71 | 5.3450e-02 | -1.72 | Not significant |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +15.1% | -3.06 | 3.7639e-02 | -1.49 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -20.0% | 6.06 | 3.7534e-03 | 3.24 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -19.2% | 7.25 | 1.9174e-03 | 4.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +40.5% | -9.54 | 6.7333e-04 | -4.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +51.1% | -6.75 | 2.5106e-03 | -3.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -18.3% | 6.81 | 2.4287e-03 | 3.20 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -25.3% | 8.38 | 1.1072e-03 | 4.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -19.6% | 5.66 | 4.7949e-03 | 2.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -17.7% | 4.93 | 7.8564e-03 | 2.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -68.4% | 20.66 | 3.2426e-05 | 10.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -63.5% | 8.11 | 1.2570e-03 | 5.73 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +2.4% | 3.27 | 3.0844e-02 | 1.62 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -12.5% | 7.75 | 1.4965e-03 | 2.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -7.1% | 3.72 | 2.0398e-02 | 1.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -7408.8% | 12.13 | 2.6463e-04 | 7.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -101.2% | 2.43 | 7.2251e-02 | 1.37 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -23.0% | 11.69 | 3.0640e-04 | 7.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.1% | -12.05 | 2.7190e-04 | -7.62 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

### DQN vs Q-Learning (Native)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +488.0% | 9.13 | 7.9840e-04 | 5.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +18.4% | 4.04 | 1.5542e-02 | 1.13 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +3.7% | 1.92 | 1.2752e-01 | 0.54 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +19.0% | 4.04 | 1.5552e-02 | 1.13 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +420.1% | 9.43 | 7.0367e-04 | 6.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -9.7% | -2.85 | 4.6554e-02 | -0.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +0.1% | 0.03 | 9.8052e-01 | 0.02 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +8.8% | 2.67 | 5.5661e-02 | 1.34 | Not significant |
