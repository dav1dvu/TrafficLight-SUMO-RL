# BAO CAO KIEM DINH Y NGHIA THONG KE (3x3 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **27/36** dat $p < 0.001$ va **35/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 13.65 | 1.1218e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 6.21 | 5.3255e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 284.33 | 4.3731e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 14.12 | 9.2514e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 13.99 | 9.7573e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 15.26 | 5.9352e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 3.95 | 2.7579e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 4.80 | 1.4349e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 5.55 | 8.3449e-03 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 4.66 | 1.5894e-02 | p < 0.05 |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 11.21 | 3.2853e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 12.79 | 1.6125e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 11.78 | 2.5284e-04 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 19.38 | 1.4134e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 424.75 | 1.8566e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 45.55 | 4.6325e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 370.70 | 5.4319e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 363.66 | 6.3181e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 29.69 | 8.9844e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 6.59 | 4.1397e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 2300.78 | 2.7292e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 50.42 | 2.2379e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 49.70 | 2.4817e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 6.56 | 4.2343e-03 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 70.13 | 2.0119e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 82.77 | 5.8538e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 92.27 | 2.5891e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 27.85 | 1.3760e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 199.60 | 6.9427e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 93.81 | 2.2843e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 32.30 | 5.0765e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 5.22 | 1.0508e-02 | p < 0.05 |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 635.18 | 7.6863e-17 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 1.35 | 2.9429e-01 | p >= 0.05 |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 2457.98 | 1.6105e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 2527.15 | 1.2905e-21 | **PASSED (p < 0.001)** |

---

## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)

### Max-Pressure vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -1.1% | 0.33 | 7.5466e-01 | 0.12 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +1.1% | -0.29 | 7.8541e-01 | -0.15 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +42.5% | -29.18 | 8.2082e-06 | -19.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -0.4% | 0.02 | 9.8514e-01 | 0.01 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -21.3% | 1.29 | 2.6500e-01 | 0.38 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -12.8% | 3.03 | 3.8697e-02 | 1.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +5.7% | -1.51 | 2.0543e-01 | -0.81 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | +4.8% | -1.36 | 2.4488e-01 | -0.64 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | +4.4% | -1.24 | 2.8159e-01 | -0.56 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +17.7% | -2.58 | 6.1597e-02 | -1.60 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -11.1% | 1.72 | 1.6070e-01 | 1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.3% | -0.87 | 4.3453e-01 | -0.39 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -6.7% | 2.52 | 6.5013e-02 | 1.40 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -6.7% | 2.86 | 4.5907e-02 | 1.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -2446.0% | 18.77 | 4.7426e-05 | 12.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +60.1% | -4.07 | 1.5271e-02 | -2.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -85.2% | 118.59 | 3.0326e-08 | 75.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -6.7% | -133.45 | 1.8910e-08 | -84.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -13.8% | 10.16 | 5.2820e-04 | 7.18 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +6.8% | -5.01 | 7.4475e-03 | -2.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +56.9% | -106.85 | 4.6002e-08 | -57.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -24.1% | 44.82 | 1.4818e-06 | 9.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -24.9% | 13.99 | 1.5163e-04 | 9.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | -4.0% | 2.49 | 6.7343e-02 | 1.56 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +22.0% | -18.55 | 4.9756e-05 | -9.68 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +22.1% | -30.34 | 7.0283e-06 | -10.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +22.2% | -40.05 | 2.3232e-06 | -10.54 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +26.1% | -6.13 | 3.5874e-03 | -4.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +31.4% | -35.64 | 3.6974e-06 | -12.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -10.2% | -29.58 | 7.7762e-06 | -11.70 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +11.2% | -15.38 | 1.0430e-04 | -5.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +1.9% | -2.38 | 7.6112e-02 | -1.08 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -2219.9% | 20.46 | 3.3679e-05 | 12.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -25.4% | 0.66 | 5.4573e-01 | 0.58 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -113.6% | 141.42 | 1.4995e-08 | 89.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -9.0% | -167.22 | 7.6716e-09 | -105.76 | **Significant (p < 0.05)** |

### Q-Learning vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -43.0% | 5.46 | 5.4762e-03 | 3.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -12.5% | 3.38 | 2.7827e-02 | 1.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +41.5% | -19.10 | 4.4243e-05 | -9.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -199.3% | 11.68 | 3.0681e-04 | 3.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -361.2% | 6.93 | 2.2726e-03 | 3.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -27.8% | 6.83 | 2.4100e-03 | 3.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -4.7% | 1.29 | 2.6590e-01 | 0.72 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -10.2% | 2.48 | 6.8174e-02 | 1.46 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -12.3% | 2.87 | 4.5551e-02 | 1.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -2.1% | 0.31 | 7.7157e-01 | 0.17 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -20.4% | 2.89 | 4.4596e-02 | 2.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -3.7% | -4.37 | 1.1985e-02 | -3.45 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -14.4% | 6.13 | 3.5988e-03 | 3.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -18.9% | 6.99 | 2.1991e-03 | 3.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -2840.3% | 32.18 | 5.5572e-06 | 19.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +56.3% | -3.22 | 3.2329e-02 | -2.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -63.9% | 114.72 | 3.4626e-08 | 72.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -5.0% | -104.24 | 5.0790e-08 | -65.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -10.0% | 8.07 | 1.2827e-03 | 3.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +6.9% | -3.89 | 1.7697e-02 | -2.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +32.6% | -45.62 | 1.3807e-06 | -24.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -14.7% | 17.41 | 6.3879e-05 | 3.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -18.4% | 14.65 | 1.2628e-04 | 4.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +1.8% | -1.25 | 2.7838e-01 | -0.85 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +14.7% | -11.18 | 3.6448e-04 | -6.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +14.5% | -15.72 | 9.5562e-05 | -6.59 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +14.5% | -18.45 | 5.0809e-05 | -6.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +24.2% | -26.47 | 1.2105e-05 | -10.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +30.6% | -13.95 | 1.5322e-04 | -11.33 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -5.4% | -9.50 | 6.8494e-04 | -4.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +9.2% | -15.03 | 1.1411e-04 | -5.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +3.6% | -4.04 | 1.5595e-02 | -2.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -2639.8% | 23.69 | 1.8817e-05 | 14.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -21.2% | 0.73 | 5.0760e-01 | 0.49 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -53.9% | 193.51 | 4.2782e-09 | 122.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -4.2% | -178.09 | 5.9639e-09 | -112.63 | **Significant (p < 0.05)** |

### DQN vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -33.4% | 3.95 | 1.6799e-02 | 2.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -9.4% | 2.87 | 4.5562e-02 | 1.64 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -5.0% | 4.16 | 1.4176e-02 | 2.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -118.7% | 4.94 | 7.7989e-03 | 2.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -275.0% | 4.04 | 1.5597e-02 | 2.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -10.5% | 3.09 | 3.6476e-02 | 1.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -6.3% | 2.16 | 9.6553e-02 | 1.03 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -3.8% | 1.03 | 3.6183e-01 | 0.56 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -3.1% | 0.75 | 4.9273e-01 | 0.43 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -13.9% | 2.16 | 9.6553e-02 | 1.04 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -38.4% | 5.04 | 7.2769e-03 | 3.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -1.7% | -2.20 | 9.2875e-02 | -1.35 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -2.1% | 0.87 | 4.3323e-01 | 0.53 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -4.5% | 1.83 | 1.4108e-01 | 1.18 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -14678.7% | 23.62 | 1.9054e-05 | 15.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -152.2% | 7.34 | 1.8320e-03 | 3.51 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -33.0% | 8.78 | 9.2638e-04 | 5.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -2.6% | -8.69 | 9.6561e-04 | -5.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -5.9% | 8.62 | 9.9352e-04 | 2.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +3.8% | -4.06 | 1.5322e-02 | -1.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +1.2% | -3.82 | 1.8760e-02 | -0.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -9.4% | 36.42 | 3.3915e-06 | 3.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -10.9% | 15.97 | 8.9975e-05 | 3.73 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +3.4% | -3.15 | 3.4589e-02 | -1.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +8.4% | -11.39 | 3.3887e-04 | -3.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +8.8% | -17.30 | 6.5463e-05 | -3.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +9.0% | -20.49 | 3.3518e-05 | -4.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +19.9% | -8.91 | 8.7744e-04 | -5.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +27.1% | -22.73 | 2.2207e-05 | -9.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -2.4% | -10.27 | 5.0749e-04 | -2.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +7.5% | -19.85 | 3.8031e-05 | -3.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +4.0% | -8.69 | 9.6450e-04 | -2.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -14164.3% | 29.67 | 7.6802e-06 | 18.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -55.2% | 2.23 | 8.9973e-02 | 1.11 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -22.7% | 12.65 | 2.2492e-04 | 8.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -1.8% | -12.54 | 2.3264e-04 | -7.93 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +402.6% | 17.17 | 6.7558e-05 | 11.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -6.7% | -1.25 | 2.7934e-01 | -0.59 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +79.5% | 21.62 | 2.7071e-05 | 10.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -2.7% | -1.04 | 3.5515e-01 | -0.60 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +420.6% | 28.38 | 9.1685e-06 | 14.76 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -3.7% | -2.73 | 5.2688e-02 | -1.45 | Not significant |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +46.6% | 41.71 | 1.9749e-06 | 20.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +3.4% | 1.69 | 1.6589e-01 | 0.98 | Not significant |