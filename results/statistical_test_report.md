# BAO CAO KIEM DINH Y NGHIA THONG KE (5x2 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404]), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 60 phep kiem dinh bien ngau nhien (60 tong so, bo qua 0 phep thu bien hang so), **57/60** dat $p < 0.001$ va **60/60** dat $p < 0.05$.

| Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | 26.33 | 1.9938e-06 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | 12.49 | 1.8372e-04 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | 31.87 | 5.5655e-07 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Mean Queue (veh) | 26.37 | 1.9745e-06 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Mean Queue (m) | 26.39 | 1.9644e-06 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Mean Queue (PCU) | 25.50 | 2.4608e-06 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Max Waiting Time (s) | 36.36 | 2.2528e-07 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | 6.09 | 5.7730e-03 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Throughput (veh/h) | 15.62 | 5.1830e-05 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Total CO2 (kg) | 47.95 | 3.2107e-08 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | 33.19 | 4.2199e-07 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | 4970.92 | 5.8091e-24 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Fairness Index (s) | 4.06 | 2.5339e-02 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Phase Switch Count | 137.63 | 1.2316e-11 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Effective Green Ratio | 137.85 | 1.2161e-11 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | 449.41 | 1.1888e-15 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | 18.53 | 1.8626e-05 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | 68.17 | 2.4815e-09 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Mean Queue (veh) | 120.39 | 3.4336e-11 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Mean Queue (m) | 496.26 | 5.4286e-16 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Mean Queue (PCU) | 199.50 | 6.9692e-13 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Max Waiting Time (s) | 697.98 | 3.6381e-17 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | 12.74 | 1.6496e-04 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Throughput (veh/h) | 84.99 | 4.8036e-10 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Total CO2 (kg) | 38.77 | 1.4426e-07 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | 11.28 | 3.1804e-04 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | 3687.49 | 6.3153e-23 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Fairness Index (s) | 792.84 | 1.3227e-17 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Phase Switch Count | 7496.33 | 2.1784e-25 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Effective Green Ratio | 7462.17 | 2.2594e-25 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | 113.21 | 5.4893e-11 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | In-Network Avg Wait (s) | 35.29 | 2.7712e-07 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Delay / Time Loss (s) | 649.68 | 6.4263e-17 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (veh) | 229.15 | 2.3671e-13 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (m) | 149.94 | 6.3690e-12 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (PCU) | 118.43 | 3.8926e-11 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Max Waiting Time (s) | 426.23 | 1.8064e-15 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | P95 Waiting Time (s) | 15.29 | 5.8680e-05 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Throughput (veh/h) | 104.55 | 1.0058e-10 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Total CO2 (kg) | 419.80 | 2.0364e-15 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg CO2 (mg/veh) | 480.56 | 6.9997e-16 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | 7628.85 | 1.8937e-25 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Fairness Index (s) | 34.97 | 2.9497e-07 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Phase Switch Count | 2615.77 | 9.8010e-22 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Effective Green Ratio | 2598.03 | 1.0348e-21 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | 40.25 | 1.1107e-07 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | In-Network Avg Wait (s) | 40.85 | 1.0007e-07 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Avg Delay / Time Loss (s) | 63.28 | 4.2948e-09 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (veh) | 15.97 | 4.5342e-05 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (m) | 15.70 | 5.0218e-05 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (PCU) | 14.35 | 8.4478e-05 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Max Waiting Time (s) | 1164.29 | 6.2269e-19 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | P95 Waiting Time (s) | 4.75 | 1.4851e-02 | p < 0.05 |
| S4 Dynamic Wave (4x900s) | Throughput (veh/h) | 56.80 | 9.4545e-09 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Total CO2 (kg) | 30.48 | 7.5184e-07 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Avg CO2 (mg/veh) | 27.76 | 1.4077e-06 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | 96.61 | 1.8291e-10 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Fairness Index (s) | 156.48 | 4.5820e-12 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Phase Switch Count | 900.52 | 4.8075e-18 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Effective Green Ratio | 902.12 | 4.7403e-18 | **PASSED (p < 0.001)** |

---

## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)

### DQN vs Fixed-Time

| Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -5.1% | 11.63 | 3.1223e-04 | 1.82 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | -5.7% | 15.16 | 1.1038e-04 | 4.53 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -4.5% | 9.87 | 5.9227e-04 | 1.56 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (veh) | -6.2% | 18.90 | 4.6111e-05 | 2.28 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (m) | -6.0% | 18.58 | 4.9427e-05 | 1.53 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -6.0% | 18.37 | 5.1710e-05 | 1.29 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Max Waiting Time (s) | -4.9% | 3.11 | 3.5840e-02 | 1.21 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | -5.9% | 6.73 | 2.5425e-03 | 2.78 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Throughput (veh/h) | -0.9% | -10.74 | 4.2633e-04 | -0.85 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Total CO2 (kg) | -1.8% | 6.93 | 2.2719e-03 | 0.85 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -2.6% | 10.13 | 5.3436e-04 | 1.19 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | -6608.7% | 347.33 | 4.1222e-10 | 211.40 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Fairness Index (s) | -7.2% | 20.67 | 3.2387e-05 | 1.56 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Phase Switch Count | +100.0% | N/A (const) | N/A | N/A | Deterministic diff |
| S1 Normal (8,000 veh/h) | Effective Green Ratio | +13.2% | N/A (const) | N/A | N/A | Deterministic diff |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | +2.5% | -26.46 | 1.2121e-05 | -1.90 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | -4.3% | 16.66 | 7.5971e-05 | 3.25 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | +2.8% | -34.18 | 4.3733e-06 | -3.15 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (veh) | -0.8% | 6.04 | 3.7880e-03 | 0.58 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (m) | -0.8% | 5.54 | 5.1962e-03 | 1.86 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (PCU) | -0.8% | 5.29 | 6.1365e-03 | 0.93 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Max Waiting Time (s) | -2.7% | 11.27 | 3.5347e-04 | 7.82 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | -3.7% | 8.23 | 1.1860e-03 | 0.97 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Throughput (veh/h) | +2.2% | 18.92 | 4.5967e-05 | 2.56 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Total CO2 (kg) | +0.1% | -1.00 | 3.7556e-01 | -0.17 | Not significant |
| S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | +1.9% | -27.05 | 1.1097e-05 | -2.79 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | -6664.7% | 156.18 | 1.0082e-08 | 98.28 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Fairness Index (s) | -14.8% | 14.80 | 1.2150e-04 | 3.77 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Phase Switch Count | +100.0% | N/A (const) | N/A | N/A | Deterministic diff |
| S2 Peak (14,800 veh/h) | Effective Green Ratio | +13.2% | N/A (const) | N/A | N/A | Deterministic diff |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | +0.7% | -0.72 | 5.1405e-01 | -0.23 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | In-Network Avg Wait (s) | -4.9% | 10.82 | 4.1449e-04 | 8.09 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Delay / Time Loss (s) | +0.9% | -0.99 | 3.7915e-01 | -0.30 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (veh) | -0.4% | 0.46 | 6.6984e-01 | 0.15 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (m) | -0.3% | 0.37 | 7.2877e-01 | 0.09 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (PCU) | -0.2% | 0.31 | 7.7092e-01 | 0.07 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Max Waiting Time (s) | -2.9% | 18.16 | 5.4048e-05 | 12.60 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | P95 Waiting Time (s) | -3.5% | 4.96 | 7.6802e-03 | 2.81 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Throughput (veh/h) | -0.3% | -5.84 | 4.2884e-03 | -0.18 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Total CO2 (kg) | +1.4% | -2.22 | 9.0562e-02 | -0.71 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Avg CO2 (mg/veh) | +0.7% | -1.17 | 3.0748e-01 | -0.31 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | -6581.5% | 118.92 | 2.9987e-08 | 75.33 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Fairness Index (s) | -6.1% | 5.65 | 4.8392e-03 | 1.73 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Phase Switch Count | +100.0% | N/A (const) | N/A | N/A | Deterministic diff |
| S3 Asym (12,000 veh/h, 55/45) | Effective Green Ratio | +13.2% | N/A (const) | N/A | N/A | Deterministic diff |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | +3.2% | -3.02 | 3.9176e-02 | -2.37 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | In-Network Avg Wait (s) | -5.2% | 10.20 | 5.2036e-04 | 4.67 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg Delay / Time Loss (s) | +3.9% | -4.14 | 1.4429e-02 | -3.05 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (veh) | +2.4% | -2.34 | 7.9204e-02 | -1.51 | Not significant |
| S4 Dynamic Wave (4x900s) | Mean Queue (m) | +2.4% | -2.85 | 4.6399e-02 | -1.56 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (PCU) | +2.3% | -3.13 | 3.5296e-02 | -1.43 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Max Waiting Time (s) | -2.7% | 31.85 | 5.7943e-06 | 11.55 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | P95 Waiting Time (s) | -4.9% | 2.34 | 7.9438e-02 | 1.48 | Not significant |
| S4 Dynamic Wave (4x900s) | Throughput (veh/h) | +1.8% | 1.60 | 1.8585e-01 | 1.33 | Not significant |
| S4 Dynamic Wave (4x900s) | Total CO2 (kg) | +2.8% | -7.54 | 1.6531e-03 | -2.81 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg CO2 (mg/veh) | +2.2% | -5.18 | 6.5922e-03 | -2.98 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | -7070.5% | 9.95 | 5.7311e-04 | 6.28 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Fairness Index (s) | -16.7% | 12.58 | 2.3014e-04 | 3.33 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Phase Switch Count | +100.0% | N/A (const) | N/A | N/A | Deterministic diff |
| S4 Dynamic Wave (4x900s) | Effective Green Ratio | +13.2% | N/A (const) | N/A | N/A | Deterministic diff |

### Max-Pressure vs Fixed-Time

| Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -20.0% | 17.16 | 6.7607e-05 | 7.94 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | +19.2% | -11.66 | 3.0969e-04 | -6.58 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -30.3% | 22.37 | 2.3625e-05 | 9.71 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (veh) | -21.0% | 19.08 | 4.4490e-05 | 7.45 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (m) | -20.6% | 17.24 | 6.6493e-05 | 5.29 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -20.4% | 16.56 | 7.7820e-05 | 4.57 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Max Waiting Time (s) | +2.1% | -0.66 | 5.4349e-01 | -0.34 | Not significant |
| S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | +4.8% | -8.91 | 8.7668e-04 | -1.78 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Throughput (veh/h) | -2.6% | -8.22 | 1.1914e-03 | -2.60 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Total CO2 (kg) | -17.1% | 23.99 | 1.7918e-05 | 7.23 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -16.8% | 21.25 | 2.8997e-05 | 7.39 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | -852.8% | 104.92 | 4.9486e-08 | 63.78 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Fairness Index (s) | +26.6% | -7.44 | 1.7473e-03 | -5.27 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Phase Switch Count | -39.6% | 108.65 | 4.3034e-08 | 68.72 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Effective Green Ratio | -5.2% | -108.87 | 4.2679e-08 | -68.86 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | +8.8% | -12.60 | 2.2815e-04 | -5.45 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | -5.9% | 1.65 | 1.7424e-01 | 1.05 | Not significant |
| S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | -6.7% | 14.50 | 1.3162e-04 | 6.38 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (veh) | +12.5% | -17.45 | 6.3347e-05 | -6.61 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (m) | +12.8% | -20.94 | 3.0748e-05 | -15.21 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (PCU) | +12.9% | -21.71 | 2.6626e-05 | -14.84 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Max Waiting Time (s) | -0.8% | 0.94 | 3.9883e-01 | 0.61 | Not significant |
| S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | -15.9% | 9.25 | 7.5967e-04 | 5.77 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Throughput (veh/h) | -5.4% | -12.80 | 2.1486e-04 | -5.88 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Total CO2 (kg) | +3.4% | -20.02 | 3.6719e-05 | -4.55 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | -1.6% | 5.10 | 6.9957e-03 | 2.00 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | -801.7% | 117.05 | 3.1946e-08 | 71.53 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Fairness Index (s) | -61.0% | 23.71 | 1.8750e-05 | 15.69 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Phase Switch Count | -34.0% | 30.98 | 6.4645e-06 | 19.60 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Effective Green Ratio | -4.5% | -31.00 | 6.4481e-06 | -19.61 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | -33.7% | 29.32 | 8.0521e-06 | 21.28 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | In-Network Avg Wait (s) | +6.9% | -4.75 | 8.9995e-03 | -2.92 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Delay / Time Loss (s) | -57.9% | 48.68 | 1.0657e-06 | 22.48 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (veh) | -29.0% | 24.74 | 1.5852e-05 | 16.77 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (m) | -27.6% | 25.63 | 1.3761e-05 | 11.44 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (PCU) | -27.3% | 25.58 | 1.3873e-05 | 9.77 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Max Waiting Time (s) | -2.2% | 2.76 | 5.1058e-02 | 1.79 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | P95 Waiting Time (s) | -20.1% | 53.38 | 7.3740e-07 | 11.59 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Throughput (veh/h) | -8.1% | -17.72 | 5.9626e-05 | -5.23 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Total CO2 (kg) | -27.6% | 38.96 | 2.5938e-06 | 16.07 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg CO2 (mg/veh) | -32.2% | 72.03 | 2.2258e-07 | 18.41 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | -900.0% | 57.01 | 5.6692e-07 | 36.02 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Fairness Index (s) | +13.5% | -7.43 | 1.7494e-03 | -4.50 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Phase Switch Count | -36.9% | 38.90 | 2.6102e-06 | 24.60 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Effective Green Ratio | -4.9% | -38.74 | 2.6515e-06 | -24.50 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | +6.7% | -9.53 | 6.7806e-04 | -4.85 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | In-Network Avg Wait (s) | -5.6% | 2.00 | 1.1547e-01 | 1.31 | Not significant |
| S4 Dynamic Wave (4x900s) | Avg Delay / Time Loss (s) | -8.5% | 14.95 | 1.1669e-04 | 6.66 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (veh) | +7.6% | -9.25 | 7.5995e-04 | -4.32 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (m) | +7.9% | -12.12 | 2.6609e-04 | -5.07 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (PCU) | +8.0% | -12.51 | 2.3506e-04 | -4.73 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Max Waiting Time (s) | -1.7% | 3.33 | 2.9183e-02 | 1.94 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | P95 Waiting Time (s) | -21.2% | 23.20 | 2.0453e-05 | 10.17 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Throughput (veh/h) | -5.2% | -13.31 | 1.8415e-04 | -8.91 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Total CO2 (kg) | +0.1% | -0.15 | 8.8935e-01 | -0.07 | Not significant |
| S4 Dynamic Wave (4x900s) | Avg CO2 (mg/veh) | -2.5% | 5.96 | 3.9909e-03 | 3.79 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | -878.8% | 99.13 | 6.2092e-08 | 57.02 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Fairness Index (s) | -38.0% | 41.87 | 1.9449e-06 | 6.99 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Phase Switch Count | -37.4% | 131.00 | 2.0366e-08 | 82.85 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Effective Green Ratio | -4.9% | -136.31 | 1.7372e-08 | -86.21 | **Significant (p < 0.05)** |

### Q-Learning vs Fixed-Time

| Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -19.9% | 4.34 | 1.2276e-02 | 3.35 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | -369.8% | 3.48 | 2.5360e-02 | 2.21 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -50.8% | 5.40 | 5.6792e-03 | 3.91 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (veh) | -34.2% | 5.63 | 4.8982e-03 | 3.76 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (m) | -32.9% | 5.56 | 5.1329e-03 | 3.93 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -32.5% | 5.54 | 5.1803e-03 | 3.98 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Max Waiting Time (s) | -25.1% | 9.20 | 7.7531e-04 | 6.37 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | +6.2% | -1.73 | 1.5900e-01 | -0.95 | Not significant |
| S1 Normal (8,000 veh/h) | Throughput (veh/h) | -8.3% | -4.98 | 7.6203e-03 | -2.95 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Total CO2 (kg) | -22.2% | 6.30 | 3.2352e-03 | 4.84 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -29.7% | 5.51 | 5.2871e-03 | 4.08 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | -7170.7% | 69.06 | 2.6348e-07 | 43.47 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Fairness Index (s) | -32.9% | 1.37 | 2.4237e-01 | 0.86 | Not significant |
| S1 Normal (8,000 veh/h) | Phase Switch Count | -6.4% | 0.63 | 5.6490e-01 | 0.40 | Not significant |
| S1 Normal (8,000 veh/h) | Effective Green Ratio | -0.8% | -0.62 | 5.6661e-01 | -0.39 | Not significant |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | +30.4% | -38.16 | 2.8177e-06 | -22.13 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | -830.5% | 4.33 | 1.2316e-02 | 2.73 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | -5.8% | 9.75 | 6.2009e-04 | 4.20 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (veh) | +15.7% | -21.76 | 2.6366e-05 | -10.38 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (m) | +15.0% | -31.21 | 6.2840e-06 | -16.89 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (PCU) | +14.7% | -19.81 | 3.8334e-05 | -8.84 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Max Waiting Time (s) | -25.4% | 157.58 | 9.7283e-09 | 119.54 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | -9.2% | 3.52 | 2.4453e-02 | 1.69 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Throughput (veh/h) | -6.5% | -9.06 | 8.2134e-04 | -5.83 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Total CO2 (kg) | +4.4% | -9.93 | 5.7698e-04 | -4.61 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | -1.8% | 3.03 | 3.8884e-02 | 1.29 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | -6899.1% | 60.62 | 4.4344e-07 | 38.33 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Fairness Index (s) | -185.2% | 30.19 | 7.1733e-06 | 20.66 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Phase Switch Count | -20.7% | 23.68 | 1.8862e-05 | 14.98 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Effective Green Ratio | -2.7% | -23.46 | 1.9563e-05 | -14.84 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | -16.9% | 5.75 | 4.5490e-03 | 4.16 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | In-Network Avg Wait (s) | -335.6% | 5.92 | 4.0790e-03 | 3.75 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Delay / Time Loss (s) | -65.9% | 25.47 | 1.4115e-05 | 21.73 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (veh) | -31.4% | 13.93 | 1.5393e-04 | 11.91 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (m) | -29.9% | 11.90 | 2.8547e-04 | 9.65 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (PCU) | -29.5% | 10.69 | 4.3431e-04 | 8.49 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Max Waiting Time (s) | -24.0% | 30.05 | 7.3043e-06 | 19.84 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | P95 Waiting Time (s) | -17.9% | 3.73 | 2.0296e-02 | 2.22 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Throughput (veh/h) | -14.2% | -15.72 | 9.5580e-05 | -9.76 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Total CO2 (kg) | -24.2% | 26.48 | 1.2095e-05 | 18.83 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg CO2 (mg/veh) | -38.3% | 23.25 | 2.0279e-05 | 19.05 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | -6253.0% | 113.37 | 3.6302e-08 | 72.19 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Fairness Index (s) | -56.6% | 5.42 | 5.6121e-03 | 3.52 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Phase Switch Count | -24.3% | 10.86 | 4.0788e-04 | 6.87 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Effective Green Ratio | -3.2% | -10.81 | 4.1533e-04 | -6.84 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | +19.2% | -10.76 | 4.2326e-04 | -4.69 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | In-Network Avg Wait (s) | -268.6% | 6.45 | 2.9817e-03 | 4.11 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg Delay / Time Loss (s) | -10.5% | 10.77 | 4.2137e-04 | 4.00 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (veh) | +13.8% | -7.10 | 2.0761e-03 | -2.90 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (m) | +14.1% | -6.22 | 3.4009e-03 | -2.85 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (PCU) | +14.3% | -5.84 | 4.2829e-03 | -2.75 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Max Waiting Time (s) | -22.5% | 68.64 | 2.6986e-07 | 45.18 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | P95 Waiting Time (s) | -2.5% | 0.29 | 7.8774e-01 | 0.18 | Not significant |
| S4 Dynamic Wave (4x900s) | Throughput (veh/h) | -10.1% | -10.18 | 5.2444e-04 | -5.32 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Total CO2 (kg) | +4.0% | -9.75 | 6.1868e-04 | -4.29 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg CO2 (mg/veh) | -5.0% | 5.91 | 4.1098e-03 | 2.82 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | -5731.9% | 134.80 | 1.8162e-08 | 85.69 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Fairness Index (s) | -117.5% | 14.80 | 1.2118e-04 | 9.52 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Phase Switch Count | -8.9% | 2.23 | 9.0115e-02 | 1.41 | Not significant |
| S4 Dynamic Wave (4x900s) | Effective Green Ratio | -1.2% | -2.22 | 9.0678e-02 | -1.40 | Not significant |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

| Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | +7.7% | -6.40 | 3.0585e-03 | -3.35 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | +12.3% | -3.43 | 2.6474e-02 | -2.55 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | +3.4% | -2.80 | 4.8999e-02 | -1.22 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | -40.1% | 36.82 | 3.2485e-06 | 21.59 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | -5.2% | 3.54 | 2.4001e-02 | 2.67 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | +15.0% | -4.97 | 7.6291e-03 | -3.83 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | -22.9% | 1.82 | 1.4348e-01 | 1.19 | Not significant |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | -19.7% | 5.86 | 4.2263e-03 | 4.04 | **Significant (p < 0.05)** |