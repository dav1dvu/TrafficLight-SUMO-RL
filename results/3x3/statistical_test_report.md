# BAO CAO KIEM DINH Y NGHIA THONG KE (3x3 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **15/36** dat $p < 0.001$ va **18/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 0.90 | 4.6126e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 0.83 | 4.9516e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 10.45 | 4.7535e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 2.67 | 8.2892e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 2.01 | 1.5253e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 1.00 | 4.1790e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 0.65 | 5.9445e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 0.69 | 5.6929e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 0.72 | 5.5588e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 0.41 | 7.5088e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 0.53 | 6.6513e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 1.38 | 2.8420e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 0.63 | 6.0840e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 0.65 | 5.9638e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 78.50 | 8.6968e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 3.17 | 5.2900e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 92.11 | 2.6230e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 92.59 | 2.5210e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 1.14 | 3.6266e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 11.66 | 2.6727e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 32.17 | 5.2240e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 7.75 | 2.0369e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 4.33 | 2.0425e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 11.94 | 2.3480e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 30.59 | 7.3435e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 12.40 | 1.9163e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 10.03 | 5.8497e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 25.75 | 2.3066e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 21.52 | 7.3233e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 1.00 | 4.1974e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 7.52 | 2.3241e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 1.82 | 1.8339e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 82.84 | 5.8204e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 2.84 | 7.1017e-02 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 55.49 | 1.1203e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 52.98 | 1.5659e-08 | **PASSED (p < 0.001)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -476.1% | 17.37 | 6.4486e-05 | 14.71 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -425.6% | 9.88 | 5.8799e-04 | 6.34 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1252.2% | 6.66 | 2.6340e-03 | 3.90 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1333.8% | 17.29 | 6.5655e-05 | 10.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -126.6% | 3.38 | 2.7786e-02 | 1.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -7.9% | 11.31 | 3.4789e-04 | 7.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.7% | -11.35 | 3.4332e-04 | -7.18 | **Significant (p < 0.05)** |

### DQN vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +3.2% | -0.25 | 8.1500e-01 | -0.15 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -2.3% | 0.23 | 8.2857e-01 | 0.13 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -25.8% | 6.76 | 2.5028e-03 | 4.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +100.0% | -1.63 | 1.7781e-01 | -1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +67.9% | -1.35 | 2.4736e-01 | -0.87 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -1.0% | 0.10 | 9.2877e-01 | 0.05 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -2.7% | 0.25 | 8.1799e-01 | 0.14 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -0.3% | 0.03 | 9.8089e-01 | 0.01 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +0.6% | -0.04 | 9.6639e-01 | -0.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +7.1% | -0.44 | 6.8458e-01 | -0.27 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -1.5% | 0.09 | 9.3068e-01 | 0.07 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +0.6% | 0.87 | 4.3491e-01 | 0.43 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +0.1% | -0.02 | 9.8547e-01 | -0.01 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +0.7% | -0.14 | 8.9286e-01 | -0.06 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -7068.5% | 9.74 | 6.2320e-04 | 6.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +39.0% | -1.28 | 2.6990e-01 | -0.76 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -2.5% | 1.70 | 1.6420e-01 | 1.08 | Not significant |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -0.3% | -1.70 | 1.6384e-01 | -1.08 | Not significant |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +13.0% | -3.75 | 1.9888e-02 | -0.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -12.2% | 6.58 | 2.7558e-03 | 2.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -11.3% | 12.11 | 2.6638e-04 | 4.49 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +30.5% | -3.88 | 1.7868e-02 | -1.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +38.8% | -6.54 | 2.8179e-03 | -1.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -11.8% | 6.49 | 2.9041e-03 | 2.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -17.2% | 5.67 | 4.7784e-03 | 3.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -12.6% | 4.43 | 1.1402e-02 | 2.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -11.1% | 3.94 | 1.6970e-02 | 2.33 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -45.6% | 10.39 | 4.8517e-04 | 4.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -36.3% | 4.85 | 8.3222e-03 | 3.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +2.3% | 2.56 | 6.2443e-02 | 1.05 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -8.0% | 4.99 | 7.5493e-03 | 1.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -4.1% | 3.62 | 2.2357e-02 | 0.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -7424.2% | 9.79 | 6.0908e-04 | 6.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -102.6% | 2.70 | 5.4108e-02 | 1.33 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -17.0% | 13.04 | 1.9966e-04 | 8.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -1.6% | -13.13 | 1.9454e-04 | -8.30 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

### DQN vs Q-Learning (Native)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +430.1% | 6.46 | 2.9546e-03 | 4.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +18.4% | 3.54 | 2.3993e-02 | 1.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +9.4% | 3.94 | 1.6910e-02 | 1.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +18.6% | 3.66 | 2.1672e-02 | 1.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +424.8% | 7.53 | 1.6693e-03 | 5.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -7.4% | -3.18 | 3.3436e-02 | -0.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -6.6% | -5.20 | 6.5223e-03 | -2.12 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +1.8% | 0.64 | 5.5897e-01 | 0.35 | Not significant |
