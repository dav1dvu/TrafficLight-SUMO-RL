# BAO CAO KIEM DINH Y NGHIA THONG KE (5x3 RTOR TRANSFER STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 36 phep kiem dinh bien ngau nhien (36 tong so, bo qua 0 phep thu bien hang so), **36/36** dat $p < 0.001$ va **36/36** dat $p < 0.05$.

| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | 18.20 | 1.7978e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | 21.36 | 3.9960e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | 72.16 | 1.1490e-13 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | 24.28 | 1.1570e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | 13.90 | 1.9815e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | 19.10 | 1.1503e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | 20.63 | 5.5675e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | 17.39 | 2.7246e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | 16.53 | 4.3222e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | 16.89 | 3.5495e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | 13.35 | 2.7956e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | 9.26 | 5.1677e-05 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | 16.51 | 4.3728e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | 16.11 | 5.4342e-07 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | 58.87 | 1.0964e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | 14.28 | 1.5646e-06 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | 300.33 | 8.1487e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | 289.32 | 1.2656e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | 46.55 | 1.4086e-11 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | 168.53 | 7.0969e-18 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | 328.63 | 2.8163e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | 52.40 | 3.9206e-12 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | 20.81 | 5.1314e-08 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | 199.78 | 9.7661e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | 134.21 | 9.9277e-17 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | 200.60 | 9.3079e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | 210.57 | 5.2790e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | 76.19 | 6.2577e-14 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | 125.15 | 2.2202e-16 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | 100.08 | 2.8716e-15 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | 250.33 | 6.9487e-20 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | 216.40 | 3.8348e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | 199.73 | 9.7951e-19 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | 329.32 | 2.7473e-21 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | 912.83 | 1.5108e-26 | **PASSED (p < 0.001)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | 921.58 | 1.3484e-26 | **PASSED (p < 0.001)** |

---

## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)

### Max-Pressure vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -10.6% | 1.61 | 1.8168e-01 | 0.70 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -4.1% | 1.49 | 2.0986e-01 | 0.43 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +39.7% | -21.19 | 2.9312e-05 | -11.64 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -1627.3% | 1.80 | 1.4596e-01 | 1.12 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -290.5% | 1.41 | 2.3012e-01 | 0.90 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -16.0% | 5.51 | 5.3088e-03 | 1.45 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -4.0% | 1.52 | 2.0325e-01 | 0.46 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -6.6% | 2.00 | 1.1649e-01 | 0.61 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -7.7% | 2.15 | 9.8198e-02 | 0.67 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +29.2% | -4.82 | 8.5074e-03 | -2.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -0.1% | 0.01 | 9.8968e-01 | 0.01 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -1.3% | -3.78 | 1.9425e-02 | -0.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -7.3% | 5.41 | 5.6397e-03 | 1.51 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -7.8% | 5.07 | 7.1066e-03 | 1.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -2609.6% | 7.44 | 1.7439e-03 | 4.70 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +24.8% | -1.74 | 1.5613e-01 | -0.80 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -66.5% | 59.19 | 4.8783e-07 | 37.44 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -5.7% | -57.91 | 5.3247e-07 | -36.62 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +23.0% | -16.10 | 8.6965e-05 | -12.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +40.6% | -65.04 | 3.3473e-07 | -24.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +55.6% | -40.26 | 2.2741e-06 | -27.67 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +24.5% | -18.32 | 5.2215e-05 | -9.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +16.8% | -6.75 | 2.5165e-03 | -4.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +32.1% | -73.50 | 2.0533e-07 | -25.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +38.7% | -46.74 | 1.2534e-06 | -19.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +39.0% | -60.15 | 4.5739e-07 | -29.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +39.2% | -67.54 | 2.8786e-07 | -32.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +42.2% | -10.66 | 4.3807e-04 | -7.57 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +16.6% | -7.30 | 1.8700e-03 | -4.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +12.6% | 21.08 | 2.9911e-05 | 11.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +19.7% | -39.33 | 2.4970e-06 | -25.31 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +26.3% | -72.06 | 2.2223e-07 | -26.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -2163.8% | 16.53 | 7.8417e-05 | 10.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -134.1% | 7.94 | 1.3603e-03 | 6.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -86.7% | 121.49 | 2.7527e-08 | 76.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -7.4% | -117.83 | 3.1116e-08 | -74.52 | **Significant (p < 0.05)** |

### Q-Learning (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -74.0% | 4.36 | 1.2071e-02 | 2.88 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -36.4% | 6.25 | 3.3351e-03 | 3.80 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +25.9% | -13.82 | 1.5894e-04 | -7.36 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -8236.4% | 4.97 | 7.6555e-03 | 3.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -1685.9% | 3.32 | 2.9430e-02 | 2.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -49.2% | 7.42 | 1.7581e-03 | 4.56 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -31.0% | 5.43 | 5.5941e-03 | 3.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -37.0% | 5.04 | 7.2818e-03 | 3.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -39.5% | 4.91 | 8.0091e-03 | 2.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +18.7% | -2.00 | 1.1614e-01 | -1.56 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -14.8% | 1.23 | 2.8498e-01 | 0.78 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -3.3% | -3.55 | 2.3735e-02 | -2.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -21.2% | 7.27 | 1.9056e-03 | 4.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -24.0% | 7.15 | 2.0229e-03 | 3.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -2810.0% | 8.69 | 9.6457e-04 | 5.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +26.4% | -1.27 | 2.7157e-01 | -0.92 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -45.3% | 23.67 | 1.8887e-05 | 14.97 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -3.9% | -23.70 | 1.8809e-05 | -14.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +6.4% | -2.72 | 5.3100e-02 | -1.68 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +25.2% | -36.26 | 3.4519e-06 | -10.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +45.3% | -48.07 | 1.1205e-06 | -19.10 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +4.4% | -2.04 | 1.1128e-01 | -1.09 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -2.5% | 0.62 | 5.7016e-01 | 0.37 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +17.6% | -19.02 | 4.5031e-05 | -8.30 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +26.0% | -23.90 | 1.8183e-05 | -8.81 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +24.2% | -26.08 | 1.2842e-05 | -11.12 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +23.6% | -26.52 | 1.2012e-05 | -11.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +48.7% | -8.68 | 9.7158e-04 | -6.95 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +37.1% | -42.51 | 1.8314e-06 | -27.09 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +3.7% | 4.30 | 1.2684e-02 | 2.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +11.6% | -11.96 | 2.8032e-04 | -7.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +13.0% | -19.81 | 3.8285e-05 | -7.16 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -2556.8% | 13.44 | 1.7745e-04 | 8.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | +42.3% | -2.64 | 5.7678e-02 | -2.06 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -43.4% | 70.66 | 2.4040e-07 | 44.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -3.7% | -74.00 | 1.9983e-07 | -46.80 | **Significant (p < 0.05)** |

### Q-Learning (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -22.8% | 2.71 | 5.3471e-02 | 1.25 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -12.5% | 3.06 | 3.7741e-02 | 1.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +28.7% | -7.27 | 1.9034e-03 | -5.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -1118.2% | 1.41 | 2.3050e-01 | 0.87 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -447.4% | 1.33 | 2.5451e-01 | 0.84 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -20.3% | 4.20 | 1.3741e-02 | 1.84 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -10.9% | 2.50 | 6.6856e-02 | 1.34 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -11.5% | 2.45 | 7.0520e-02 | 1.14 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -11.8% | 2.43 | 7.2270e-02 | 1.10 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | +38.5% | -10.87 | 4.0694e-04 | -4.37 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | +9.7% | -1.09 | 3.3581e-01 | -0.52 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -0.8% | -2.08 | 1.0586e-01 | -0.56 | Not significant |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -8.7% | 4.03 | 1.5720e-02 | 1.77 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -9.1% | 4.20 | 1.3667e-02 | 1.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -3027.8% | 8.58 | 1.0127e-03 | 5.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | +33.2% | -2.49 | 6.7758e-02 | -1.18 | Not significant |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -58.1% | 20.10 | 3.6142e-05 | 12.71 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -5.0% | -19.51 | 4.0687e-05 | -12.34 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +5.5% | -2.24 | 8.8544e-02 | -1.62 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +22.1% | -21.47 | 2.7827e-05 | -9.50 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +33.8% | -23.28 | 2.0172e-05 | -10.29 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +4.0% | -1.72 | 1.6052e-01 | -1.05 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -2.3% | 0.57 | 6.0054e-01 | 0.38 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +16.8% | -19.76 | 3.8681e-05 | -10.69 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +21.0% | -24.78 | 1.5729e-05 | -7.93 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +19.0% | -32.51 | 5.3350e-06 | -10.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +18.3% | -35.63 | 3.7023e-06 | -10.46 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +44.5% | -10.02 | 5.5680e-04 | -7.03 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | +31.7% | -18.25 | 5.2997e-05 | -11.36 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +3.1% | 3.12 | 3.5387e-02 | 2.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +10.6% | -12.32 | 2.4918e-04 | -8.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +11.8% | -18.07 | 5.5106e-05 | -10.88 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -2763.5% | 28.39 | 9.1637e-06 | 17.85 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | +20.2% | -2.19 | 9.4181e-02 | -0.91 | Not significant |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -32.2% | 25.32 | 1.4437e-05 | 16.02 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -2.7% | -24.85 | 1.5576e-05 | -15.71 | **Significant (p < 0.05)** |

### DQN (Zero-Shot) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -157.4% | 6.51 | 2.8764e-03 | 3.88 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | -54.9% | 10.31 | 4.9972e-04 | 3.47 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | -2.5% | 0.73 | 5.0359e-01 | 0.32 | Not significant |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -19272.7% | 5.76 | 4.5064e-03 | 3.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -4543.1% | 4.61 | 9.9486e-03 | 2.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -58.5% | 14.08 | 1.4770e-04 | 4.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | -45.2% | 10.20 | 5.2046e-04 | 3.38 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -51.5% | 15.20 | 1.0927e-04 | 3.92 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -54.6% | 17.54 | 6.2058e-05 | 4.17 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -24.6% | 3.03 | 3.8633e-02 | 1.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -85.4% | 7.20 | 1.9725e-03 | 2.53 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -6.1% | -5.85 | 4.2474e-03 | -2.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -21.2% | 15.04 | 1.1397e-04 | 4.02 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -28.1% | 17.49 | 6.2747e-05 | 4.40 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -14900.4% | 15.16 | 1.1035e-04 | 9.52 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -214.4% | 2.99 | 4.0487e-02 | 1.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -14.9% | 14.65 | 1.2644e-04 | 9.26 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -1.3% | -14.37 | 1.3643e-04 | -9.09 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | -10.5% | 3.94 | 1.7019e-02 | 2.32 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +6.5% | -3.37 | 2.8069e-02 | -1.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +5.3% | -6.20 | 3.4360e-03 | -2.23 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | -15.0% | 7.29 | 1.8789e-03 | 2.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | -21.8% | 5.93 | 4.0579e-03 | 3.43 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +4.6% | -2.34 | 7.9325e-02 | -1.30 | Not significant |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +14.0% | -10.40 | 4.8268e-04 | -4.25 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +13.7% | -9.87 | 5.9013e-04 | -5.02 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +13.5% | -9.84 | 5.9785e-04 | -5.15 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +27.4% | -6.70 | 2.5842e-03 | -4.14 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -1.0% | 0.50 | 6.4125e-01 | 0.28 | Not significant |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | -4.4% | -4.83 | 8.4621e-03 | -3.27 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +8.6% | -9.57 | 6.6618e-04 | -5.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +3.2% | -2.08 | 1.0564e-01 | -1.24 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -14714.8% | 13.62 | 1.6831e-04 | 8.58 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -129.1% | 6.51 | 2.8804e-03 | 4.06 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -15.8% | 14.30 | 1.3885e-04 | 9.04 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -1.3% | -15.02 | 1.1447e-04 | -9.50 | **Significant (p < 0.05)** |

### DQN (Fine-Tuned) vs Fixed-Time

| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | -71.4% | 11.88 | 2.8744e-04 | 6.11 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +3.0% | -0.84 | 4.4769e-01 | -0.41 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +46.6% | -19.57 | 4.0167e-05 | -10.82 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Pending Vehicles at End | -15636.4% | 14.21 | 1.4226e-04 | 9.07 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Depart Delay (s) | -3182.8% | 12.97 | 2.0398e-04 | 8.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Delay / Time Loss (s) | -13.3% | 3.65 | 2.1692e-02 | 1.66 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Mean Queue (veh) | +5.9% | -1.74 | 1.5688e-01 | -0.86 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (m) | -1.8% | 0.46 | 6.7052e-01 | 0.24 | Not significant |
| Symmetric 4-Phase | S1 Normal | Mean Queue (PCU) | -5.2% | 1.21 | 2.9175e-01 | 0.63 | Not significant |
| Symmetric 4-Phase | S1 Normal | Max Waiting Time (s) | -9.1% | 0.98 | 3.8134e-01 | 0.59 | Not significant |
| Symmetric 4-Phase | S1 Normal | P95 Waiting Time (s) | -26.7% | 2.68 | 5.5401e-02 | 1.53 | Not significant |
| Symmetric 4-Phase | S1 Normal | Throughput (veh/h) | -4.4% | -15.58 | 9.9039e-05 | -3.28 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Total CO2 (kg) | -4.3% | 2.51 | 6.6331e-02 | 1.28 | Not significant |
| Symmetric 4-Phase | S1 Normal | Avg CO2 (mg/veh) | -9.0% | 5.61 | 4.9707e-03 | 2.13 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | -16798.7% | 8.46 | 1.0681e-03 | 5.35 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Fairness Index (s) | -160.3% | 14.85 | 1.1981e-04 | 5.42 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Phase Switch Count | -77.9% | 37.96 | 2.8760e-06 | 24.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Effective Green Ratio | -6.7% | -37.31 | 3.0802e-06 | -23.60 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +18.2% | -11.20 | 3.6125e-04 | -9.63 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +47.5% | -35.93 | 3.5802e-06 | -16.21 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +6.0% | -3.91 | 1.7331e-02 | -1.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Pending Vehicles at End | +16.4% | -9.29 | 7.4795e-04 | -6.08 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Depart Delay (s) | +5.0% | -2.21 | 9.1150e-02 | -1.70 | Not significant |
| Symmetric 4-Phase | S2 Peak | Avg Delay / Time Loss (s) | +47.3% | -37.06 | 3.1641e-06 | -18.55 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (veh) | +45.1% | -33.53 | 4.7169e-06 | -13.79 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (m) | +45.7% | -31.80 | 5.8283e-06 | -15.22 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Mean Queue (PCU) | +45.8% | -29.73 | 7.6273e-06 | -14.94 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Max Waiting Time (s) | +2.8% | -0.64 | 5.5678e-01 | -0.46 | Not significant |
| Symmetric 4-Phase | S2 Peak | P95 Waiting Time (s) | -20.2% | 6.25 | 3.3455e-03 | 3.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Throughput (veh/h) | +11.1% | 15.97 | 8.9968e-05 | 10.91 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Total CO2 (kg) | +32.7% | -36.20 | 3.4755e-06 | -18.86 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg CO2 (mg/veh) | +36.5% | -28.10 | 9.5400e-06 | -19.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | -15547.2% | 34.92 | 4.0129e-06 | 22.01 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Fairness Index (s) | -516.6% | 26.81 | 1.1511e-05 | 20.87 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Phase Switch Count | -57.3% | 36.19 | 3.4815e-06 | 22.89 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Effective Green Ratio | -4.9% | -35.71 | 3.6705e-06 | -22.59 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Symmetric 4-Phase | S1 Normal | Inference Time (ms) | +415.5% | 16.79 | 7.3746e-05 | 7.33 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | System Avg Wait (s) | +48.0% | 2.30 | 8.2505e-02 | 1.77 | Not significant |
| Symmetric 4-Phase | S1 Normal | In-Network Avg Wait (s) | +38.3% | 5.96 | 3.9774e-03 | 3.90 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S1 Normal | Avg Waiting Time (s) | +13.6% | 1.98 | 1.1864e-01 | 1.17 | Not significant |
| Symmetric 4-Phase | S2 Peak | Inference Time (ms) | +457.6% | 13.36 | 1.8165e-04 | 6.98 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | System Avg Wait (s) | +18.1% | 4.57 | 1.0272e-02 | 2.99 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | In-Network Avg Wait (s) | +73.2% | 60.07 | 4.5992e-07 | 17.75 | **Significant (p < 0.05)** |
| Symmetric 4-Phase | S2 Peak | Avg Waiting Time (s) | +24.9% | 9.92 | 5.7988e-04 | 4.38 | **Significant (p < 0.05)** |