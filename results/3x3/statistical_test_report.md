# BAO CAO KIEM DINH Y NGHIA THONG KE (3x3 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **20/36** dat $p < 0.001$ va **28/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 3.28 | 4.8372e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 3.06 | 5.8545e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 7.11 | 2.9844e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 3.52 | 3.9425e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 3.09 | 5.7087e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 3.30 | 4.7489e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 3.14 | 5.4341e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 2.61 | 8.7619e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 2.49 | 9.7109e-02 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 2.19 | 1.2876e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 4.44 | 1.8876e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 4.01 | 2.6455e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 1.60 | 2.2797e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 1.87 | 1.7600e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 69.78 | 2.0865e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 3.73 | 3.3067e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 13.52 | 1.1841e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 13.53 | 1.1783e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 14.13 | 9.2126e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 13.26 | 1.3218e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 117.80 | 4.0551e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 48.51 | 2.9527e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 21.74 | 6.8801e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 15.18 | 6.1076e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 52.04 | 1.7833e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 61.89 | 5.0550e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 53.58 | 1.4444e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 11.10 | 3.4600e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 35.32 | 2.7507e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 12.20 | 2.0854e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 52.48 | 1.6785e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 4.99 | 1.2444e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 161.31 | 3.6214e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 59.15 | 7.0364e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 729.42 | 2.5644e-17 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 708.84 | 3.2186e-17 | **PASSED (p < 0.001)** |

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
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -575.0% | 16.21 | 8.4799e-05 | 11.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +52.0% | -1.53 | 2.0004e-01 | -1.09 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -20.9% | 27.64 | 1.0188e-05 | 17.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -2.5% | -26.44 | 1.2166e-05 | -16.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -0.7% | 0.66 | 5.4680e-01 | 0.17 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -1.1% | 0.81 | 4.6451e-01 | 0.52 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +10.2% | -14.95 | 1.1668e-04 | -6.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -1.9% | 2.27 | 8.5375e-02 | 0.59 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -0.8% | 0.68 | 5.3360e-01 | 0.13 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -0.6% | 0.50 | 6.4631e-01 | 0.29 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +1.0% | -0.87 | 4.3360e-01 | -0.29 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +1.6% | -1.67 | 1.7098e-01 | -0.81 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +1.8% | -2.01 | 1.1433e-01 | -0.83 | Not significant |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +20.7% | -7.66 | 1.5579e-03 | -4.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +26.6% | -11.96 | 2.7978e-04 | -6.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -0.7% | -2.97 | 4.1181e-02 | -0.33 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +1.5% | -2.02 | 1.1301e-01 | -0.74 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +0.7% | -0.85 | 4.4269e-01 | -0.20 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -499.5% | 18.31 | 5.2319e-05 | 11.45 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -11.3% | 0.69 | 5.3087e-01 | 0.40 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -14.5% | 12.52 | 2.3419e-04 | 7.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -1.3% | -12.09 | 2.6835e-04 | -7.65 | **Significant (p < 0.05)** |

### Q-Learning vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -79.6% | 2.49 | 6.7628e-02 | 1.19 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -48.9% | 3.06 | 3.7521e-02 | 1.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -40.2% | 3.18 | 3.3461e-02 | 1.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -412.7% | 1.63 | 1.7766e-01 | 1.01 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -452.0% | 1.85 | 1.3823e-01 | 1.02 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -49.4% | 3.30 | 2.9987e-02 | 1.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -46.6% | 3.20 | 3.2875e-02 | 1.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -44.4% | 2.96 | 4.1374e-02 | 1.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -43.7% | 2.87 | 4.5483e-02 | 1.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -56.7% | 1.45 | 2.2108e-01 | 0.89 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -89.0% | 2.68 | 5.5151e-02 | 1.45 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -3.9% | -2.32 | 8.1072e-02 | -1.18 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -14.4% | 3.19 | 3.3283e-02 | 0.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -17.3% | 3.03 | 3.8858e-02 | 1.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1493.5% | 11.84 | 2.9109e-04 | 6.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -63.8% | 1.29 | 2.6786e-01 | 0.73 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | +1.9% | -0.26 | 8.0632e-01 | -0.17 | Not significant |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | +0.2% | 0.27 | 7.9755e-01 | 0.17 | Not significant |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -11.5% | 7.86 | 1.4178e-03 | 2.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +8.7% | -5.27 | 6.1990e-03 | -2.64 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -19.5% | 39.55 | 2.4411e-06 | 11.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -11.8% | 8.86 | 8.9469e-04 | 3.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -20.4% | 11.47 | 3.2975e-04 | 3.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +11.3% | -6.28 | 3.2811e-03 | -3.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +15.8% | -12.72 | 2.1988e-04 | -4.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +15.9% | -16.13 | 8.6419e-05 | -6.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +16.0% | -16.96 | 7.0841e-05 | -6.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -9.9% | 1.59 | 1.8644e-01 | 1.00 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +18.5% | -10.16 | 5.2837e-04 | -4.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -3.5% | -4.27 | 1.2932e-02 | -1.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +13.2% | -19.31 | 4.2424e-05 | -5.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +9.0% | -8.22 | 1.1955e-03 | -2.13 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1447.3% | 69.68 | 2.5411e-07 | 41.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -596.8% | 26.08 | 1.2850e-05 | 15.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | +8.5% | -12.68 | 2.2278e-04 | -8.02 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | +0.8% | 13.32 | 1.8349e-04 | 8.43 | **Significant (p < 0.05)** |

### DQN vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -10.5% | 0.76 | 4.8949e-01 | 0.48 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -14.9% | 1.42 | 2.2971e-01 | 0.83 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +5.7% | -2.48 | 6.8578e-02 | -0.74 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +90.5% | -1.38 | 2.4031e-01 | -0.92 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +42.7% | -0.66 | 5.4521e-01 | -0.48 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -22.7% | 1.90 | 1.3094e-01 | 1.19 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -12.2% | 1.25 | 2.7837e-01 | 0.65 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -9.6% | 0.90 | 4.1776e-01 | 0.44 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -8.8% | 0.80 | 4.6926e-01 | 0.38 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +10.8% | -0.58 | 5.9543e-01 | -0.36 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -2.7% | 0.19 | 8.5603e-01 | 0.12 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.2% | -0.23 | 8.3073e-01 | -0.13 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -7.4% | 1.62 | 1.8135e-01 | 0.73 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -6.9% | 1.39 | 2.3629e-01 | 0.65 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -7879.4% | 9.16 | 7.8783e-04 | 5.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +49.1% | -1.84 | 1.4021e-01 | -1.00 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -23.9% | 14.83 | 1.2051e-04 | 9.38 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -2.8% | -14.41 | 1.3491e-04 | -9.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -15.9% | 10.50 | 4.6563e-04 | 3.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +7.4% | -4.20 | 1.3689e-02 | -2.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +5.6% | -2.74 | 5.1947e-02 | -1.66 | Not significant |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -24.2% | 15.78 | 9.4311e-05 | 7.88 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -27.7% | 11.43 | 3.3392e-04 | 4.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +5.3% | -3.10 | 3.6274e-02 | -1.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +17.9% | -10.47 | 4.6988e-04 | -6.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +17.9% | -10.54 | 4.5805e-04 | -5.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +18.1% | -10.40 | 4.8276e-04 | -5.24 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -5.6% | 1.15 | 3.1483e-01 | 0.72 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +8.8% | -3.22 | 3.2314e-02 | -1.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -8.7% | -20.51 | 3.3372e-05 | -4.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +15.1% | -16.20 | 8.4848e-05 | -5.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +6.1% | -5.15 | 6.7482e-03 | -1.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -9233.8% | 13.56 | 1.7117e-04 | 8.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -365.9% | 5.03 | 7.3433e-03 | 3.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -48.1% | 37.72 | 2.9498e-06 | 23.86 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -4.4% | -37.38 | 3.0595e-06 | -23.64 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +400.8% | 7.84 | 1.4310e-03 | 4.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -38.5% | -1.85 | 1.3723e-01 | -1.06 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -32.8% | -4.25 | 1.3189e-02 | -1.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -22.8% | -1.93 | 1.2603e-01 | -0.94 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +503.2% | 11.34 | 3.4534e-04 | 7.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +4.0% | 1.58 | 1.8875e-01 | 0.84 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -21.0% | -14.84 | 1.2003e-04 | -7.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +1.4% | 0.70 | 5.2267e-01 | 0.34 | Not significant |