# BAO CAO KIEM DINH Y NGHIA THONG KE (3x3 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **16/36** dat $p < 0.001$ va **18/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 0.44 | 7.2938e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 0.40 | 7.5213e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 1.11 | 3.7466e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 1.34 | 2.9798e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 1.07 | 3.8894e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 0.50 | 6.8542e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 0.50 | 6.8595e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 0.45 | 7.2037e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 0.45 | 7.2307e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 0.47 | 7.0731e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 0.24 | 8.6885e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 2.38 | 1.0804e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 0.26 | 8.5622e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 0.28 | 8.4123e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 24.83 | 2.9304e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 2.69 | 8.1182e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 46.93 | 3.7410e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 44.90 | 5.1334e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 0.89 | 4.6614e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 19.42 | 1.3944e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 15.89 | 4.6860e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 15.06 | 6.4025e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 4.68 | 1.5701e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 19.94 | 1.1836e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 56.83 | 9.4153e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 18.15 | 2.1091e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 15.10 | 6.3091e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 24.93 | 2.8532e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 58.59 | 7.5459e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 1.35 | 2.9329e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 11.22 | 3.2698e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 2.72 | 7.8739e-02 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 227.78 | 2.4803e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 4.36 | 1.9988e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 57.63 | 8.5056e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 57.59 | 8.5498e-09 | **PASSED (p < 0.001)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -400.0% | 8.38 | 1.1092e-03 | 4.90 | **Significant (p < 0.05)** |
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
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -477.0% | 19.79 | 3.8489e-05 | 10.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -78.0% | 6.90 | 2.3075e-03 | 3.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -21.4% | 10.23 | 5.1502e-04 | 6.47 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.0% | -9.88 | 5.8999e-04 | -6.25 | **Significant (p < 0.05)** |

### Q-Learning vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -9.4% | 0.46 | 6.6766e-01 | 0.31 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -12.2% | 0.78 | 4.7658e-01 | 0.48 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -10.8% | 2.12 | 1.0160e-01 | 1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +33.5% | -0.32 | 7.6305e-01 | -0.24 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +21.4% | -0.27 | 8.0346e-01 | -0.20 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -13.8% | 0.83 | 4.5218e-01 | 0.53 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -13.3% | 0.85 | 4.4264e-01 | 0.50 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -10.6% | 0.60 | 5.8053e-01 | 0.36 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -10.0% | 0.54 | 6.1768e-01 | 0.33 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +15.1% | -0.64 | 5.5827e-01 | -0.49 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -12.7% | 0.58 | 5.9280e-01 | 0.42 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.9% | -0.80 | 4.6704e-01 | -0.57 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -4.0% | 0.60 | 5.8310e-01 | 0.36 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -3.7% | 0.52 | 6.3153e-01 | 0.33 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1357.3% | 17.60 | 6.1178e-05 | 10.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +56.6% | -1.93 | 1.2557e-01 | -1.18 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -4.5% | 2.08 | 1.0545e-01 | 1.32 | Not significant |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -0.5% | -2.08 | 1.0598e-01 | -1.32 | Not significant |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +2.3% | -0.81 | 4.6419e-01 | -0.17 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +1.4% | -0.87 | 4.3185e-01 | -0.35 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +5.4% | -4.33 | 1.2374e-02 | -2.24 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +3.9% | -0.71 | 5.1700e-01 | -0.34 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +3.5% | -0.75 | 4.9630e-01 | -0.15 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -1.5% | 1.30 | 2.6249e-01 | 0.40 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +0.8% | -0.85 | 4.4259e-01 | -0.29 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +2.7% | -2.65 | 5.6915e-02 | -0.59 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +3.4% | -3.21 | 3.2560e-02 | -0.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -4.8% | 0.70 | 5.2252e-01 | 0.39 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -2.2% | 0.63 | 5.6433e-01 | 0.46 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +0.2% | 0.33 | 7.6018e-01 | 0.13 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +0.7% | -3.16 | 3.4129e-02 | -0.18 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +1.1% | -1.82 | 1.4254e-01 | -0.21 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1428.2% | 28.97 | 8.4523e-06 | 17.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -151.6% | 3.71 | 2.0588e-02 | 2.62 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -17.8% | 9.76 | 6.1692e-04 | 6.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -1.7% | -9.95 | 5.7378e-04 | -6.29 | **Significant (p < 0.05)** |

### DQN vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +5.9% | -0.47 | 6.6272e-01 | -0.29 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +0.4% | -0.04 | 9.7036e-01 | -0.02 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -6.5% | 1.64 | 1.7592e-01 | 0.99 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +100.0% | -1.63 | 1.7781e-01 | -1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +70.7% | -1.44 | 2.2308e-01 | -0.91 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +0.2% | -0.02 | 9.8844e-01 | -0.01 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +2.5% | -0.25 | 8.1439e-01 | -0.14 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +5.0% | -0.46 | 6.7156e-01 | -0.24 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +5.9% | -0.52 | 6.3173e-01 | -0.27 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +14.2% | -0.76 | 4.9023e-01 | -0.51 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -2.5% | 0.15 | 8.8867e-01 | 0.11 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +0.9% | 1.50 | 2.0854e-01 | 0.63 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +0.6% | -0.13 | 9.0439e-01 | -0.06 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +1.1% | -0.24 | 8.2035e-01 | -0.11 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -5665.4% | 5.47 | 5.4425e-03 | 3.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +48.4% | -1.47 | 2.1530e-01 | -0.99 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -14.1% | 9.36 | 7.2628e-04 | 5.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -1.7% | -9.03 | 8.3217e-04 | -5.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +2.6% | -1.34 | 2.5185e-01 | -0.21 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -5.2% | 2.47 | 6.8652e-02 | 1.29 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +6.8% | -3.07 | 3.7340e-02 | -1.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +6.1% | -2.13 | 1.0015e-01 | -0.69 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +10.0% | -3.29 | 3.0300e-02 | -0.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -9.3% | 6.50 | 2.8973e-03 | 2.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -5.0% | 1.97 | 1.1991e-01 | 1.23 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -1.3% | 0.48 | 6.5896e-01 | 0.21 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -0.1% | 0.02 | 9.8555e-01 | 0.01 | Not significant |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -17.9% | 4.46 | 1.1156e-02 | 2.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -17.2% | 5.40 | 5.6789e-03 | 3.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -0.0% | -0.01 | 9.9389e-01 | -0.00 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -2.7% | 2.73 | 5.2378e-02 | 0.65 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -2.0% | 1.78 | 1.4934e-01 | 0.37 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8515.3% | 16.27 | 8.3604e-05 | 10.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -90.3% | 2.59 | 6.0809e-02 | 1.21 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -40.8% | 11.92 | 2.8345e-04 | 7.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -3.8% | -12.07 | 2.6995e-04 | -7.64 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

### DQN vs Q-Learning (Native)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +295.6% | 4.43 | 1.1439e-02 | 2.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -13.9% | -1.21 | 2.9264e-01 | -0.59 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -3.9% | -0.95 | 3.9769e-01 | -0.39 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -11.2% | -1.26 | 2.7629e-01 | -0.56 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +463.7% | 13.86 | 1.5689e-04 | 8.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -0.2% | -0.10 | 9.2724e-01 | -0.01 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -1.6% | -0.65 | 5.5113e-01 | -0.36 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +6.7% | 4.14 | 1.4376e-02 | 1.34 | **Significant (p < 0.05)** |
