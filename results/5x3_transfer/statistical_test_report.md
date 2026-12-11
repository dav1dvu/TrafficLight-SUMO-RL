# BAO CAO KIEM DINH Y NGHIA THONG KE (5x3 RTOR TRANSFER STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **36/36** dat $p < 0.001$ va **36/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 62.37 | 5.8087e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 51.08 | 5.1743e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 46.26 | 1.5083e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 194.84 | 1.3090e-18 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 56.88 | 1.6011e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 48.07 | 9.9764e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 35.07 | 2.8173e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 32.34 | 6.5107e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 31.47 | 8.5976e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 39.74 | 7.6059e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 58.50 | 1.1751e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 66.37 | 2.9187e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 20.84 | 5.0622e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 37.33 | 1.4686e-10 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 63.75 | 4.5604e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 118.78 | 4.0460e-16 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 284.55 | 1.5389e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 281.69 | 1.7333e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 18.53 | 1.5242e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 65.08 | 3.6245e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 61.01 | 7.4083e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 26.01 | 5.8723e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 28.78 | 2.1308e-09 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 46.77 | 1.3400e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 69.26 | 1.8171e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 81.01 | 3.1424e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 80.46 | 3.3957e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 18.95 | 1.2378e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 82.55 | 2.5427e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 21.67 | 3.4870e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 69.83 | 1.6570e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 58.21 | 1.2410e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 239.31 | 1.1790e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 109.46 | 1.0324e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 1216.51 | 4.8992e-28 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 1236.45 | 4.0342e-28 | **PASSED (p < 0.001)** |

---

## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)

### Max-Pressure vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -31.9% | 1.95 | 1.2231e-01 | 1.24 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -21.9% | 2.37 | 7.7145e-02 | 1.41 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +2.2% | -0.56 | 6.0646e-01 | -0.29 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -313.3% | 1.02 | 3.6542e-01 | 0.72 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -383.6% | 1.38 | 2.4023e-01 | 0.88 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -26.9% | 2.90 | 4.4194e-02 | 1.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -22.5% | 2.45 | 7.0237e-02 | 1.48 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -25.0% | 2.41 | 7.3355e-02 | 1.42 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -26.0% | 2.39 | 7.5098e-02 | 1.40 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -52.7% | 2.86 | 4.6129e-02 | 1.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -64.3% | 5.46 | 5.4565e-03 | 3.12 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -1.4% | -2.35 | 7.8765e-02 | -0.93 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -11.3% | 2.86 | 4.5823e-02 | 1.74 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -11.6% | 2.74 | 5.1653e-02 | 1.58 | Not significant |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -810.3% | 15.53 | 1.0039e-04 | 12.19 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -46.8% | 1.79 | 1.4737e-01 | 1.05 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -22.5% | 12.32 | 2.4921e-04 | 7.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -2.5% | -12.51 | 2.3487e-04 | -7.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +10.3% | -7.65 | 1.5717e-03 | -4.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +29.6% | -17.75 | 5.9128e-05 | -13.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +18.9% | -11.01 | 3.8717e-04 | -9.38 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +7.2% | -7.97 | 1.3448e-03 | -2.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -0.3% | 0.20 | 8.4927e-01 | 0.08 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +26.8% | -21.89 | 2.5771e-05 | -13.38 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +29.9% | -17.74 | 5.9276e-05 | -12.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +28.9% | -18.07 | 5.5097e-05 | -13.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +28.5% | -18.25 | 5.3058e-05 | -13.45 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +30.8% | -11.48 | 3.2865e-04 | -7.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +23.5% | -24.43 | 1.6647e-05 | -10.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +4.8% | 11.11 | 3.7381e-04 | 5.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +17.2% | -22.18 | 2.4449e-05 | -15.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +18.7% | -20.98 | 3.0483e-05 | -17.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -570.5% | 9.11 | 8.0685e-04 | 5.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -325.7% | 19.88 | 3.7744e-05 | 11.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -30.2% | 120.84 | 2.8125e-08 | 76.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.7% | -158.64 | 9.4713e-09 | -100.33 | **Significant (p < 0.05)** |

### Q-Learning (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -28.5% | 4.79 | 8.6980e-03 | 3.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -26.9% | 4.13 | 1.4540e-02 | 2.73 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +4.3% | -1.54 | 1.9761e-01 | -0.69 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -180.0% | 0.76 | 4.8938e-01 | 0.54 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -88.6% | 1.26 | 2.7620e-01 | 0.82 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -33.3% | 4.86 | 8.2932e-03 | 3.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -28.1% | 4.23 | 1.3400e-02 | 2.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -30.5% | 4.38 | 1.1889e-02 | 2.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -31.4% | 4.39 | 1.1739e-02 | 2.73 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -42.5% | 3.63 | 2.2178e-02 | 1.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -45.8% | 4.50 | 1.0827e-02 | 2.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -1.2% | -5.63 | 4.9065e-03 | -1.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -13.8% | 5.00 | 7.4792e-03 | 3.18 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -13.9% | 5.16 | 6.7067e-03 | 3.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1500.5% | 8.44 | 1.0802e-03 | 5.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -30.6% | 0.86 | 4.4004e-01 | 0.68 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -23.7% | 19.80 | 3.8391e-05 | 12.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -2.6% | -19.81 | 3.8291e-05 | -12.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +5.9% | -3.13 | 3.5089e-02 | -2.38 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +18.8% | -8.97 | 8.5618e-04 | -5.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +14.8% | -8.18 | 1.2155e-03 | -4.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +6.7% | -2.48 | 6.7852e-02 | -1.42 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -0.9% | 0.42 | 6.9819e-01 | 0.28 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +15.9% | -7.05 | 2.1331e-03 | -3.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +18.0% | -9.12 | 8.0211e-04 | -5.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +16.5% | -8.81 | 9.1473e-04 | -4.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +15.9% | -8.75 | 9.3827e-04 | -4.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +38.8% | -8.23 | 1.1908e-03 | -6.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +35.3% | -23.96 | 1.7982e-05 | -14.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +2.4% | 2.94 | 4.2357e-02 | 1.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +9.2% | -6.93 | 2.2701e-03 | -4.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +10.7% | -6.62 | 2.7054e-03 | -3.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1416.7% | 14.58 | 1.2886e-04 | 9.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | +0.2% | -0.01 | 9.9525e-01 | -0.01 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -10.4% | 10.52 | 4.6163e-04 | 6.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.9% | -10.55 | 4.5596e-04 | -6.67 | **Significant (p < 0.05)** |

### Q-Learning (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -276.1% | 11.25 | 3.5612e-04 | 7.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -75.1% | 22.01 | 2.5200e-05 | 11.48 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -46.6% | 11.79 | 2.9658e-04 | 6.83 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -11936.7% | 20.66 | 3.2447e-05 | 12.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -7610.1% | 9.56 | 6.6904e-04 | 6.05 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -70.9% | 20.33 | 3.4551e-05 | 12.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -60.1% | 21.98 | 2.5349e-05 | 10.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -69.7% | 28.85 | 8.5949e-06 | 12.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -73.8% | 31.73 | 5.8771e-06 | 12.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -185.3% | 11.40 | 3.3792e-04 | 7.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -200.1% | 16.87 | 7.2454e-05 | 9.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -10.2% | -21.23 | 2.9104e-05 | -7.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -20.4% | 21.29 | 2.8787e-05 | 11.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -32.4% | 20.74 | 3.1924e-05 | 10.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -1696.4% | 8.03 | 1.3064e-03 | 5.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -598.2% | 21.61 | 2.7149e-05 | 14.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | +5.2% | -8.44 | 1.0808e-03 | -5.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | +0.6% | 8.40 | 1.1002e-03 | 5.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +6.7% | -3.76 | 1.9856e-02 | -1.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +33.4% | -15.01 | 1.1492e-04 | -10.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +4.9% | -2.06 | 1.0873e-01 | -1.51 | Not significant |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +3.6% | -1.51 | 2.0492e-01 | -0.84 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -8.8% | 2.95 | 4.1882e-02 | 1.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +33.7% | -18.61 | 4.9024e-05 | -11.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +34.7% | -14.91 | 1.1797e-04 | -10.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +33.6% | -15.55 | 9.9925e-05 | -11.18 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +33.1% | -15.64 | 9.7586e-05 | -11.13 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +21.7% | -4.85 | 8.3344e-03 | -3.65 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +28.0% | -24.65 | 1.6062e-05 | -11.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +4.8% | 11.89 | 2.8650e-04 | 4.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +22.3% | -17.57 | 6.1661e-05 | -11.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +23.0% | -17.73 | 5.9469e-05 | -12.12 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -1473.3% | 25.35 | 1.4388e-05 | 15.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -163.5% | 4.32 | 1.2413e-02 | 2.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -2.0% | 1.41 | 2.3020e-01 | 0.89 | Not significant |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -0.2% | -1.53 | 2.0030e-01 | -0.97 | Not significant |

### DQN (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -289.5% | 10.24 | 5.1362e-04 | 6.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -117.5% | 17.41 | 6.3936e-05 | 8.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -68.5% | 13.02 | 2.0087e-04 | 5.19 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -14060.0% | 13.87 | 1.5663e-04 | 9.36 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -6894.6% | 8.18 | 1.2140e-03 | 5.20 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -106.6% | 20.37 | 3.4268e-05 | 10.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -88.1% | 22.01 | 2.5208e-05 | 8.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -99.5% | 16.11 | 8.6790e-05 | 7.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -104.6% | 14.80 | 1.2136e-04 | 7.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -363.1% | 9.55 | 6.7225e-04 | 6.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -339.8% | 11.59 | 3.1640e-04 | 6.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -13.6% | -14.42 | 1.3457e-04 | -8.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -30.4% | 18.55 | 4.9693e-05 | 10.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -46.1% | 15.91 | 9.1289e-05 | 8.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -9812.3% | 6.97 | 2.2249e-03 | 4.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -512.0% | 11.64 | 3.1170e-04 | 8.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -40.5% | 38.52 | 2.7135e-06 | 24.36 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -4.4% | -37.20 | 3.1194e-06 | -23.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -5.9% | 4.60 | 1.0065e-02 | 2.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +27.7% | -13.96 | 1.5276e-04 | -9.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +29.6% | -17.97 | 5.6377e-05 | -9.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -13.1% | 8.40 | 1.0969e-03 | 6.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -27.3% | 14.42 | 1.3436e-04 | 8.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +18.3% | -6.67 | 2.6224e-03 | -4.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +31.6% | -14.67 | 1.2565e-04 | -8.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +29.9% | -15.79 | 9.3904e-05 | -9.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +29.2% | -15.81 | 9.3538e-05 | -8.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -2.9% | 0.32 | 7.6632e-01 | 0.20 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +17.2% | -7.07 | 2.1165e-03 | -3.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -1.5% | -2.22 | 9.0809e-02 | -1.31 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +16.9% | -10.45 | 4.7417e-04 | -6.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +14.1% | -8.41 | 1.0959e-03 | -5.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8286.0% | 20.01 | 3.6787e-05 | 12.70 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -60.6% | 3.37 | 2.8112e-02 | 1.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -84.5% | 40.21 | 2.2855e-06 | 25.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -7.5% | -40.90 | 2.1351e-06 | -25.87 | **Significant (p < 0.05)** |

### DQN (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -26.0% | 7.48 | 1.7111e-03 | 3.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -22.6% | 6.12 | 3.6172e-03 | 2.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +4.2% | -0.72 | 5.1138e-01 | -0.44 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -253.3% | 1.52 | 2.0267e-01 | 1.15 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -151.0% | 1.66 | 1.7196e-01 | 1.08 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -31.6% | 7.71 | 1.5264e-03 | 4.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -21.7% | 5.65 | 4.8266e-03 | 2.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -25.6% | 6.20 | 3.4414e-03 | 2.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -27.3% | 6.19 | 3.4574e-03 | 2.86 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -89.8% | 3.82 | 1.8716e-02 | 2.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -91.5% | 7.89 | 1.3939e-03 | 6.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -1.8% | -3.87 | 1.7981e-02 | -1.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -12.9% | 7.59 | 1.6165e-03 | 3.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -13.2% | 7.41 | 1.7695e-03 | 3.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -10993.9% | 27.36 | 1.0615e-05 | 16.96 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -54.4% | 1.65 | 1.7491e-01 | 1.12 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -36.1% | 35.26 | 3.8627e-06 | 22.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -3.9% | -34.24 | 4.3382e-06 | -21.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +1.9% | -1.60 | 1.8563e-01 | -0.76 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +33.0% | -27.65 | 1.0171e-05 | -22.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +6.0% | -7.21 | 1.9581e-03 | -4.39 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -10.6% | 11.57 | 3.1908e-04 | 4.41 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -17.7% | 13.58 | 1.7020e-04 | 4.70 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +31.4% | -31.01 | 6.4470e-06 | -19.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +38.7% | -28.69 | 8.7842e-06 | -20.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +37.9% | -25.61 | 1.3816e-05 | -20.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +37.6% | -24.56 | 1.6313e-05 | -19.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | -1.1% | 0.34 | 7.5438e-01 | 0.27 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -7.0% | 3.52 | 2.4450e-02 | 1.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +0.9% | 1.31 | 2.6072e-01 | 0.94 | Not significant |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +24.5% | -40.34 | 2.2559e-06 | -31.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +22.4% | -29.77 | 7.5858e-06 | -22.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -8059.7% | 19.13 | 4.3973e-05 | 12.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -612.1% | 27.95 | 9.7529e-06 | 20.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -85.7% | 153.36 | 1.0843e-08 | 97.00 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -7.6% | -164.81 | 8.1301e-09 | -104.24 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +519.3% | 6.73 | 2.5389e-03 | 3.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +203.1% | 9.83 | 6.0036e-04 | 5.49 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +76.0% | 9.86 | 5.9296e-04 | 5.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +71.4% | 9.72 | 6.2728e-04 | 5.61 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +452.9% | 16.85 | 7.2734e-05 | 10.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +12.6% | 5.64 | 4.8780e-03 | 4.78 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | -17.4% | -6.39 | 3.0793e-03 | -3.72 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | -10.9% | -2.79 | 4.9308e-02 | -1.89 | **Significant (p < 0.05)** |