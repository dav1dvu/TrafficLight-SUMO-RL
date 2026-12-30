# BAO CAO KIEM DINH Y NGHIA THONG KE (3x3 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **13/36** dat $p < 0.001$ va **20/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 0.88 | 4.7174e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 0.66 | 5.8652e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 11.36 | 3.0713e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 2.67 | 8.2892e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 2.07 | 1.4416e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 0.92 | 4.5403e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 0.51 | 6.8214e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 0.59 | 6.2777e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 0.63 | 6.0593e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 0.36 | 7.8015e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 0.59 | 6.3126e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 1.71 | 2.0449e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 0.62 | 6.1152e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 0.67 | 5.8270e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 57.96 | 8.1595e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 3.90 | 2.8713e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 181.34 | 1.4631e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 178.14 | 1.6797e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 1.85 | 1.7944e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 8.67 | 1.1985e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 23.36 | 4.3476e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 16.05 | 4.4057e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 6.83 | 3.5679e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 10.83 | 3.9367e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 20.08 | 1.1316e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 7.97 | 1.7909e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 6.52 | 4.3435e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 27.85 | 1.3761e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 25.59 | 2.4030e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 1.95 | 1.6195e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 6.32 | 4.9509e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 1.92 | 1.6775e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 1254.25 | 3.4426e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 5.01 | 1.2280e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 28.14 | 1.2848e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 27.85 | 1.3771e-06 | **PASSED (p < 0.001)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -521.0% | 18.12 | 5.4530e-05 | 9.15 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -570.4% | 15.80 | 9.3842e-05 | 10.60 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1303.6% | 8.70 | 9.5935e-04 | 5.25 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1370.4% | 15.67 | 9.6956e-05 | 9.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -126.6% | 3.38 | 2.7786e-02 | 1.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -7.9% | 11.31 | 3.4789e-04 | 7.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.7% | -11.35 | 3.4332e-04 | -7.18 | **Significant (p < 0.05)** |

### DQN vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +11.4% | -1.07 | 3.4414e-01 | -0.56 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +6.4% | -0.83 | 4.5463e-01 | -0.37 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -25.7% | 9.35 | 7.2914e-04 | 4.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +100.0% | -1.63 | 1.7781e-01 | -1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +70.7% | -1.44 | 2.2308e-01 | -0.91 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +9.8% | -1.20 | 2.9769e-01 | -0.54 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +7.3% | -0.94 | 4.0144e-01 | -0.40 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +10.3% | -1.13 | 3.2134e-01 | -0.48 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +11.3% | -1.18 | 3.0248e-01 | -0.51 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +6.8% | -0.39 | 7.1486e-01 | -0.24 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | +3.6% | -0.29 | 7.8794e-01 | -0.17 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +1.3% | 3.15 | 3.4479e-02 | 0.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +4.6% | -1.34 | 2.5277e-01 | -0.47 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +5.1% | -1.36 | 2.4523e-01 | -0.51 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -5879.0% | 8.60 | 1.0027e-03 | 5.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +59.8% | -2.06 | 1.0901e-01 | -1.24 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | +12.3% | -8.17 | 1.2220e-03 | -5.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | +1.5% | 8.00 | 1.3218e-03 | 5.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +14.3% | -3.92 | 1.7312e-02 | -1.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -6.9% | 2.39 | 7.5016e-02 | 1.07 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -17.9% | 7.19 | 1.9811e-03 | 3.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +28.3% | -7.28 | 1.8915e-03 | -4.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +36.2% | -4.12 | 1.4622e-02 | -2.51 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -6.0% | 2.96 | 4.1494e-02 | 1.12 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -9.4% | 2.62 | 5.8558e-02 | 1.34 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -5.2% | 1.49 | 2.0981e-01 | 0.61 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -3.8% | 1.10 | 3.3471e-01 | 0.44 | Not significant |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -15.2% | 2.29 | 8.3880e-02 | 1.71 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -14.0% | 2.06 | 1.0842e-01 | 1.33 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +2.9% | 4.16 | 1.4193e-02 | 1.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -4.6% | 3.61 | 2.2554e-02 | 0.88 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -1.0% | 0.84 | 4.4589e-01 | 0.17 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8974.4% | 40.98 | 2.1200e-06 | 26.20 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -91.9% | 4.09 | 1.5035e-02 | 2.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -8.1% | 3.23 | 3.1938e-02 | 2.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.8% | -3.32 | 2.9325e-02 | -2.10 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

### DQN vs Q-Learning (Native)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +326.0% | 7.21 | 1.9650e-03 | 4.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +8.3% | 3.73 | 2.0232e-02 | 0.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +9.3% | 3.85 | 1.8363e-02 | 1.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +8.6% | 3.73 | 2.0226e-02 | 0.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +517.1% | 27.60 | 1.0257e-05 | 20.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -8.8% | -2.06 | 1.0816e-01 | -0.77 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -1.0% | -0.66 | 5.4395e-01 | -0.23 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -3.0% | -2.20 | 9.2934e-02 | -0.45 | Not significant |
