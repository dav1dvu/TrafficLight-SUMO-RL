# BAO CAO KIEM DINH Y NGHIA THONG KE (3x3 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **31/36** dat $p < 0.001$ va **33/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 36.09 | 2.3734e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 31.68 | 5.7943e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 169.05 | 2.5202e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 112.10 | 5.9173e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 36.03 | 2.4008e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 26.02 | 2.1576e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 29.37 | 9.6498e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 36.02 | 2.4036e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 37.32 | 1.8822e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 17.08 | 3.0511e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 27.48 | 1.5044e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 89.35 | 3.2975e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 17.79 | 2.3872e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 32.19 | 5.1998e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 1333.41 | 2.1144e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 2.00 | 1.5438e-01 | p >= 0.05 |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 293.48 | 3.4112e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 278.02 | 5.2149e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 43.84 | 6.0758e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 4.08 | 2.4843e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 212.31 | 4.2929e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 33.68 | 3.8175e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 46.15 | 4.2175e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 8.07 | 1.6833e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 17.33 | 2.7910e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 20.89 | 8.8560e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 21.89 | 6.5847e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 16.72 | 3.4606e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 33.40 | 4.0377e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 51.29 | 1.9808e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 29.89 | 8.5802e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 1.81 | 1.8565e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 395.27 | 3.2754e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 2.11 | 1.3910e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 750.95 | 2.0356e-17 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 777.65 | 1.5424e-17 | **PASSED (p < 0.001)** |

---

## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)

### Max-Pressure vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +2.9% | -2.27 | 8.5714e-02 | -0.52 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -4.2% | 1.79 | 1.4744e-01 | 0.65 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -27.1% | 9.75 | 6.2064e-04 | 7.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +99.5% | -3.09 | 3.6681e-02 | -1.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +84.3% | -5.97 | 3.9437e-03 | -3.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | +0.1% | -0.06 | 9.5474e-01 | -0.02 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -4.9% | 1.88 | 1.3261e-01 | 0.70 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +0.5% | -0.21 | 8.4293e-01 | -0.07 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +2.5% | -1.09 | 3.3623e-01 | -0.37 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -10.9% | 0.95 | 3.9431e-01 | 0.75 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -36.7% | 13.68 | 1.6536e-04 | 3.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | +1.4% | 3.04 | 3.8218e-02 | 2.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | +1.5% | -1.00 | 3.7562e-01 | -0.40 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | +2.8% | -2.12 | 1.0116e-01 | -0.80 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -508.0% | 17.01 | 7.0058e-05 | 10.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +40.4% | -1.48 | 2.1178e-01 | -0.95 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -2.5% | 2.19 | 9.3957e-02 | 1.38 | Not significant |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -0.3% | -2.08 | 1.0649e-01 | -1.31 | Not significant |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -2.7% | 3.54 | 2.3925e-02 | 1.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -5.8% | 6.67 | 2.6278e-03 | 5.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -0.5% | 0.80 | 4.7106e-01 | 0.46 | Not significant |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -3.1% | 4.09 | 1.4990e-02 | 0.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -2.1% | 2.41 | 7.3389e-02 | 0.55 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -4.1% | 5.52 | 5.2544e-03 | 3.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | -3.7% | 5.85 | 4.2597e-03 | 4.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | -2.8% | 7.50 | 1.6921e-03 | 3.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | -2.4% | 7.18 | 1.9898e-03 | 2.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +24.3% | -22.50 | 2.3089e-05 | -5.20 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +26.9% | -18.87 | 4.6458e-05 | -10.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -1.7% | -6.63 | 2.6856e-03 | -1.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | -0.3% | 1.29 | 2.6537e-01 | 0.32 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -1.5% | 3.56 | 2.3594e-02 | 2.12 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -512.9% | 16.08 | 8.7581e-05 | 10.86 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -40.8% | 1.05 | 3.5117e-01 | 0.89 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -3.8% | 5.17 | 6.6467e-03 | 3.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.4% | -5.44 | 5.5286e-03 | -3.44 | **Significant (p < 0.05)** |

### Q-Learning vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -123.0% | 6.96 | 2.2434e-03 | 4.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -67.6% | 10.10 | 5.4031e-04 | 4.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -76.2% | 17.05 | 6.9407e-05 | 10.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -729.4% | 9.12 | 8.0184e-04 | 6.45 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -810.7% | 5.32 | 6.0258e-03 | 3.59 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -54.7% | 9.11 | 8.0463e-04 | 4.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -54.5% | 12.68 | 2.2304e-04 | 4.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -53.9% | 12.15 | 2.6354e-04 | 4.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -53.8% | 11.61 | 3.1488e-04 | 4.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -56.6% | 5.51 | 5.2874e-03 | 4.19 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -83.0% | 12.48 | 2.3713e-04 | 5.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -12.9% | -11.15 | 3.6759e-04 | -6.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -20.2% | 9.18 | 7.8198e-04 | 3.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -32.7% | 8.33 | 1.1359e-03 | 4.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1409.9% | 29.81 | 7.5427e-06 | 17.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +35.3% | -1.05 | 3.5399e-01 | -0.79 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | +24.2% | -20.90 | 3.0971e-05 | -13.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | +2.9% | 20.72 | 3.2076e-05 | 13.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -15.9% | 12.01 | 2.7512e-04 | 7.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -5.1% | 1.96 | 1.2213e-01 | 1.27 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -18.7% | 12.98 | 2.0304e-04 | 7.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -16.4% | 26.55 | 1.1965e-05 | 4.59 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -22.7% | 21.59 | 2.7248e-05 | 7.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -2.1% | 0.94 | 3.9974e-01 | 0.61 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +2.2% | -0.94 | 4.0118e-01 | -0.66 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +2.8% | -1.29 | 2.6569e-01 | -0.93 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +3.1% | -1.48 | 2.1360e-01 | -1.07 | Not significant |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +22.7% | -8.45 | 1.0758e-03 | -4.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +31.3% | -24.40 | 1.6730e-05 | -15.47 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -6.5% | -27.86 | 9.8735e-06 | -5.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +6.6% | -4.75 | 8.9885e-03 | -3.70 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +0.1% | -0.05 | 9.6146e-01 | -0.04 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1333.8% | 32.97 | 5.0449e-06 | 19.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -76.4% | 1.97 | 1.2033e-01 | 1.34 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | +10.1% | -9.55 | 6.7063e-04 | -6.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | +0.9% | 9.71 | 6.2867e-04 | 6.14 | **Significant (p < 0.05)** |

### DQN vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -10.6% | 3.17 | 3.3801e-02 | 1.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -16.6% | 4.68 | 9.4136e-03 | 1.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -18.2% | 6.74 | 2.5197e-03 | 4.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | +52.1% | -2.92 | 4.3213e-02 | -0.88 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | +54.8% | -7.22 | 1.9511e-03 | -1.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -19.7% | 5.12 | 6.8759e-03 | 2.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -14.3% | 4.06 | 1.5390e-02 | 1.51 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -9.7% | 2.84 | 4.6782e-02 | 1.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -8.0% | 2.35 | 7.8740e-02 | 0.91 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -28.3% | 2.12 | 1.0087e-01 | 1.62 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -58.9% | 11.14 | 3.6954e-04 | 3.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -1.0% | -2.76 | 5.0605e-02 | -1.46 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -8.6% | 3.59 | 2.2959e-02 | 1.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -7.8% | 3.40 | 2.7390e-02 | 1.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -8612.7% | 39.97 | 2.3417e-06 | 25.59 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -12.7% | 0.35 | 7.4315e-01 | 0.26 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -26.7% | 14.80 | 1.2135e-04 | 9.36 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -3.2% | -14.46 | 1.3279e-04 | -9.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -9.2% | 14.09 | 1.4714e-04 | 3.88 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -2.1% | 2.43 | 7.1630e-02 | 1.94 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +15.8% | -14.74 | 1.2313e-04 | -10.45 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -14.8% | 23.59 | 1.9148e-05 | 4.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -14.2% | 15.84 | 9.2900e-05 | 3.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -7.7% | 10.82 | 4.1373e-04 | 7.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +7.8% | -7.10 | 2.0791e-03 | -4.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +8.4% | -10.36 | 4.8979e-04 | -5.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +8.7% | -12.58 | 2.2955e-04 | -5.51 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +3.7% | -0.61 | 5.7603e-01 | -0.44 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +9.3% | -1.80 | 1.4595e-01 | -1.23 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -6.8% | -49.31 | 1.0118e-06 | -6.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +4.1% | -10.80 | 4.1736e-04 | -4.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | -1.9% | 5.27 | 6.1986e-03 | 3.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8726.7% | 21.37 | 2.8356e-05 | 13.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -85.0% | 2.20 | 9.3018e-02 | 1.27 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -63.0% | 30.81 | 6.6084e-06 | 19.49 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -5.8% | -31.27 | 6.2306e-06 | -19.78 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +477.1% | 27.99 | 9.6930e-06 | 20.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -50.4% | -6.19 | 3.4580e-03 | -3.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -32.9% | -19.03 | 4.4917e-05 | -8.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -30.4% | -5.80 | 4.3843e-03 | -3.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +515.6% | 19.21 | 4.3248e-05 | 11.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -5.8% | -4.49 | 1.0901e-02 | -2.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -29.1% | -20.34 | 3.4525e-05 | -12.09 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -2.9% | -1.28 | 2.6904e-01 | -0.74 | Not significant |