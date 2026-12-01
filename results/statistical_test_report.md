# BAO CAO KIEM DINH Y NGHIA THONG KE (5x2 RTOR STATISTICAL REPORT)

> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404]), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).

---

## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)

> **Tong hop**: Tren 72 phep kiem dinh bien ngau nhien (72 tong so, bo qua 0 phep thu bien hang so), **53/72** dat $p < 0.001$ va **67/72** dat $p < 0.05$.

| Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |
| :--- | :--- | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | System Avg Wait (s) | 10.80 | 4.0065e-04 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | 3.01 | 6.1061e-02 | p >= 0.05 |
| S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | 89.35 | 3.2971e-10 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Pending Vehicles at End | 3.09 | 5.6782e-02 | p >= 0.05 |
| S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | 7.61 | 2.2135e-03 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | 5.41 | 9.2184e-03 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Mean Queue (veh) | 5.36 | 9.5155e-03 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Mean Queue (m) | 4.96 | 1.2726e-02 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Mean Queue (PCU) | 4.69 | 1.5564e-02 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Max Waiting Time (s) | 7.17 | 2.8818e-03 | p < 0.05 |
| S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | 11.87 | 2.4223e-04 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Throughput (veh/h) | 3.62 | 3.6151e-02 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Total CO2 (kg) | 5.28 | 1.0110e-02 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | 4.68 | 1.5716e-02 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | 5561.58 | 2.3683e-24 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Fairness Index (s) | 4.26 | 2.1715e-02 | p < 0.05 |
| S1 Normal (8,000 veh/h) | Phase Switch Count | 28.00 | 1.3294e-06 | **PASSED (p < 0.001)** |
| S1 Normal (8,000 veh/h) | Effective Green Ratio | 27.39 | 1.5364e-06 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | System Avg Wait (s) | 122.04 | 3.0955e-11 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | 62.29 | 4.8188e-09 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | 39.33 | 1.3051e-07 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Pending Vehicles at End | 36.19 | 2.3255e-07 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | 95.50 | 1.9957e-10 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | 21.36 | 7.6768e-06 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Mean Queue (veh) | 25.06 | 2.7563e-06 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Mean Queue (m) | 30.25 | 7.9157e-07 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Mean Queue (PCU) | 30.15 | 8.0900e-07 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Max Waiting Time (s) | 107.08 | 8.3902e-11 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | 89.29 | 3.3136e-10 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Throughput (veh/h) | 23.56 | 4.1160e-06 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Total CO2 (kg) | 12.01 | 2.2777e-04 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | 28.78 | 1.1045e-06 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | 11578.25 | 6.7407e-27 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Fairness Index (s) | 99.23 | 1.4946e-10 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Phase Switch Count | 33.56 | 3.9113e-07 | **PASSED (p < 0.001)** |
| S2 Peak (14,800 veh/h) | Effective Green Ratio | 33.60 | 3.8802e-07 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | System Avg Wait (s) | 4.58 | 1.6912e-02 | p < 0.05 |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | 21.52 | 7.3390e-06 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | In-Network Avg Wait (s) | 114.27 | 5.1136e-11 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Pending Vehicles at End | 3.43 | 4.2381e-02 | p < 0.05 |
| S3 Asym (12,000 veh/h, 55/45) | Mean Depart Delay (s) | 0.41 | 7.4709e-01 | p >= 0.05 |
| S3 Asym (12,000 veh/h, 55/45) | Avg Delay / Time Loss (s) | 40.23 | 1.1145e-07 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (veh) | 14.75 | 7.2102e-05 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (m) | 14.51 | 7.9254e-05 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (PCU) | 14.09 | 9.3789e-05 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Max Waiting Time (s) | 8.40 | 1.3948e-03 | p < 0.05 |
| S3 Asym (12,000 veh/h, 55/45) | P95 Waiting Time (s) | 48.37 | 3.0166e-08 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Throughput (veh/h) | 15.74 | 4.9508e-05 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Total CO2 (kg) | 26.26 | 2.0313e-06 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg CO2 (mg/veh) | 35.46 | 2.6776e-07 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | 16539.30 | 3.8924e-28 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Fairness Index (s) | 10.85 | 3.9000e-04 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Phase Switch Count | 53.44 | 1.4719e-08 | **PASSED (p < 0.001)** |
| S3 Asym (12,000 veh/h, 55/45) | Effective Green Ratio | 54.29 | 1.3131e-08 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | System Avg Wait (s) | 0.96 | 4.3637e-01 | p >= 0.05 |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | 20.11 | 1.1209e-05 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | In-Network Avg Wait (s) | 62.83 | 4.5261e-09 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Pending Vehicles at End | 2.83 | 7.1560e-02 | p >= 0.05 |
| S4 Dynamic Wave (4x900s) | Mean Depart Delay (s) | 9.54 | 7.5302e-04 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Avg Delay / Time Loss (s) | 11.14 | 3.4008e-04 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (veh) | 7.91 | 1.8546e-03 | p < 0.05 |
| S4 Dynamic Wave (4x900s) | Mean Queue (m) | 9.56 | 7.4364e-04 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (PCU) | 9.09 | 9.5755e-04 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Max Waiting Time (s) | 36.37 | 2.2504e-07 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | P95 Waiting Time (s) | 72.73 | 1.5363e-09 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Throughput (veh/h) | 17.59 | 2.5505e-05 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Total CO2 (kg) | 10.09 | 5.6880e-04 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Avg CO2 (mg/veh) | 13.49 | 1.2009e-04 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | 312.49 | 2.0835e-14 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Fairness Index (s) | 9.23 | 8.8878e-04 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Phase Switch Count | 60.69 | 5.8333e-09 | **PASSED (p < 0.001)** |
| S4 Dynamic Wave (4x900s) | Effective Green Ratio | 60.59 | 5.9053e-09 | **PASSED (p < 0.001)** |

---

## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)

### DQN vs Fixed-Time

| Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | System Avg Wait (s) | -20.2% | 6.13 | 3.5942e-03 | 2.50 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -12.7% | 4.37 | 1.1966e-02 | 2.74 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | -33.1% | 6.88 | 2.3376e-03 | 4.35 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Pending Vehicles at End | -10.3% | 0.69 | 5.2670e-01 | 0.31 | Not significant |
| S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | -47.5% | 3.31 | 2.9737e-02 | 1.07 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -10.8% | 4.15 | 1.4300e-02 | 2.75 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (veh) | -19.1% | 5.16 | 6.7138e-03 | 2.97 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (m) | -19.1% | 4.99 | 7.5609e-03 | 2.74 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -19.2% | 4.95 | 7.7793e-03 | 2.61 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Max Waiting Time (s) | -35.2% | 4.63 | 9.7970e-03 | 2.84 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | -23.9% | 2.93 | 4.2608e-02 | 1.82 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Throughput (veh/h) | -1.9% | -1.82 | 1.4237e-01 | -1.39 | Not significant |
| S1 Normal (8,000 veh/h) | Total CO2 (kg) | -7.1% | 3.83 | 1.8553e-02 | 2.45 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -7.7% | 5.20 | 6.4949e-03 | 3.28 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | -9690.0% | 83.73 | 1.2195e-07 | 52.52 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Fairness Index (s) | -7.7% | 0.39 | 7.1801e-01 | 0.23 | Not significant |
| S1 Normal (8,000 veh/h) | Phase Switch Count | -17.0% | 9.36 | 7.2712e-04 | 5.92 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Effective Green Ratio | -2.1% | -9.53 | 6.7727e-04 | -6.03 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | System Avg Wait (s) | +17.2% | -16.74 | 7.4707e-05 | -10.19 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | +25.0% | -14.38 | 1.3574e-04 | -8.88 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | -44.8% | 6.68 | 2.6177e-03 | 4.33 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Pending Vehicles at End | +17.8% | -9.78 | 6.1192e-04 | -6.20 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | +16.8% | -14.44 | 1.3356e-04 | -8.56 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | +22.6% | -5.59 | 5.0269e-03 | -3.53 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (veh) | +17.1% | -8.46 | 1.0708e-03 | -5.48 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (m) | +16.4% | -7.35 | 1.8251e-03 | -4.69 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (PCU) | +16.3% | -7.07 | 2.1175e-03 | -4.37 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Max Waiting Time (s) | -35.7% | 35.87 | 3.6058e-06 | 22.91 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | -64.2% | 15.85 | 9.2573e-05 | 6.85 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Throughput (veh/h) | +11.1% | 7.41 | 1.7678e-03 | 4.42 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Total CO2 (kg) | +9.8% | -4.00 | 1.6072e-02 | -2.64 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | +16.9% | -6.50 | 2.8886e-03 | -4.07 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | -8784.4% | 115.45 | 3.3757e-08 | 72.58 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Fairness Index (s) | -120.0% | 12.51 | 2.3462e-04 | 7.60 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Phase Switch Count | -5.8% | 1.88 | 1.3266e-01 | 1.19 | Not significant |
| S2 Peak (14,800 veh/h) | Effective Green Ratio | -0.7% | -1.91 | 1.2813e-01 | -1.21 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | System Avg Wait (s) | -5.9% | 5.36 | 5.8418e-03 | 1.77 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | -22.1% | 6.00 | 3.8764e-03 | 4.26 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | In-Network Avg Wait (s) | -44.8% | 26.83 | 1.1467e-05 | 16.24 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Pending Vehicles at End | -6.1% | 3.79 | 1.9336e-02 | 1.58 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Depart Delay (s) | -2.3% | 1.44 | 2.2308e-01 | 0.50 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Avg Delay / Time Loss (s) | -18.9% | 5.05 | 7.2437e-03 | 3.50 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (veh) | -21.6% | 5.67 | 4.7648e-03 | 3.88 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (m) | -19.6% | 5.87 | 4.2172e-03 | 3.50 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (PCU) | -19.0% | 5.91 | 4.1123e-03 | 3.29 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Max Waiting Time (s) | -34.1% | 11.58 | 3.1793e-04 | 7.74 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | P95 Waiting Time (s) | -61.1% | 9.87 | 5.9132e-04 | 6.81 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Throughput (veh/h) | -4.0% | -3.61 | 2.2604e-02 | -2.76 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Total CO2 (kg) | -9.2% | 4.21 | 1.3591e-02 | 2.55 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg CO2 (mg/veh) | -12.0% | 5.40 | 5.6975e-03 | 3.48 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | -8280.4% | 159.45 | 9.2807e-09 | 89.47 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Fairness Index (s) | -21.6% | 5.67 | 4.7613e-03 | 3.58 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Phase Switch Count | -5.5% | 1.75 | 1.5572e-01 | 1.10 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Effective Green Ratio | -0.7% | -1.79 | 1.4838e-01 | -1.13 | Not significant |
| S4 Dynamic Wave (4x900s) | System Avg Wait (s) | -1.9% | 3.24 | 3.1586e-02 | 1.09 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | +7.9% | -6.13 | 3.5967e-03 | -3.79 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | In-Network Avg Wait (s) | -50.0% | 10.99 | 3.8905e-04 | 7.14 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Pending Vehicles at End | -7.4% | 1.50 | 2.0708e-01 | 1.20 | Not significant |
| S4 Dynamic Wave (4x900s) | Mean Depart Delay (s) | -9.4% | 6.47 | 2.9440e-03 | 3.49 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg Delay / Time Loss (s) | +10.3% | -3.62 | 2.2339e-02 | -2.45 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (veh) | +4.7% | -2.33 | 8.0421e-02 | -1.54 | Not significant |
| S4 Dynamic Wave (4x900s) | Mean Queue (m) | +4.6% | -2.45 | 7.0532e-02 | -1.43 | Not significant |
| S4 Dynamic Wave (4x900s) | Mean Queue (PCU) | +4.5% | -2.43 | 7.2273e-02 | -1.33 | Not significant |
| S4 Dynamic Wave (4x900s) | Max Waiting Time (s) | -36.9% | 12.37 | 2.4537e-04 | 7.82 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | P95 Waiting Time (s) | -48.5% | 16.18 | 8.5310e-05 | 10.28 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Throughput (veh/h) | -4.1% | -7.30 | 1.8707e-03 | -3.51 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Total CO2 (kg) | +8.9% | -3.93 | 1.7108e-02 | -2.36 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg CO2 (mg/veh) | +7.4% | -4.90 | 8.0428e-03 | -2.86 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | -7037.4% | 18.81 | 4.7013e-05 | 11.95 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Fairness Index (s) | -34.8% | 2.38 | 7.5828e-02 | 1.52 | Not significant |
| S4 Dynamic Wave (4x900s) | Phase Switch Count | -10.6% | 3.33 | 2.8996e-02 | 2.11 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Effective Green Ratio | -1.3% | -3.35 | 2.8557e-02 | -2.12 | **Significant (p < 0.05)** |

### Max-Pressure vs Fixed-Time

| Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | System Avg Wait (s) | +3.1% | -3.05 | 3.8102e-02 | -0.53 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -8.2% | 8.84 | 9.0346e-04 | 4.10 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | +18.6% | -20.98 | 3.0502e-05 | -11.37 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Pending Vehicles at End | +35.3% | -8.16 | 1.2303e-03 | -2.18 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | +47.9% | -7.77 | 1.4825e-03 | -1.96 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -16.3% | 15.34 | 1.0524e-04 | 6.30 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (veh) | -9.2% | 8.71 | 9.5595e-04 | 4.06 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (m) | -9.1% | 9.63 | 6.4980e-04 | 2.68 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -9.0% | 9.69 | 6.3393e-04 | 2.24 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Max Waiting Time (s) | -4.8% | 0.43 | 6.8636e-01 | 0.24 | Not significant |
| S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | +11.1% | -4.03 | 1.5698e-02 | -2.27 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Throughput (veh/h) | -1.0% | -3.69 | 2.1024e-02 | -1.39 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Total CO2 (kg) | -11.4% | 17.52 | 6.2272e-05 | 5.56 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -9.3% | 18.80 | 4.7176e-05 | 4.86 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | -1013.1% | 121.25 | 2.7749e-08 | 80.62 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Fairness Index (s) | +38.3% | -10.15 | 5.3013e-04 | -7.54 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Phase Switch Count | -44.2% | 80.56 | 1.4230e-07 | 50.95 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Effective Green Ratio | -5.5% | -86.47 | 1.0724e-07 | -54.69 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | System Avg Wait (s) | +9.4% | -9.89 | 5.8642e-04 | -7.55 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | +20.6% | -15.48 | 1.0160e-04 | -9.80 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | -32.4% | 16.25 | 8.3886e-05 | 10.62 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Pending Vehicles at End | +10.4% | -17.54 | 6.2079e-05 | -3.59 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | +7.0% | -5.99 | 3.9115e-03 | -4.61 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | +11.3% | -11.15 | 3.6837e-04 | -6.01 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (veh) | +16.2% | -12.18 | 2.6109e-04 | -7.02 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (m) | +16.3% | -20.78 | 3.1691e-05 | -11.71 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (PCU) | +16.4% | -28.26 | 9.3291e-06 | -11.80 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Max Waiting Time (s) | -33.1% | 12.82 | 2.1367e-04 | 8.31 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | -77.0% | 31.50 | 6.0558e-06 | 12.14 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Throughput (veh/h) | +6.3% | 10.71 | 4.3135e-04 | 6.09 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Total CO2 (kg) | +6.0% | -18.00 | 5.6013e-05 | -8.89 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | +10.5% | -19.91 | 3.7514e-05 | -12.00 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | -889.1% | 134.12 | 1.8538e-08 | 83.49 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Fairness Index (s) | -143.5% | 32.27 | 5.4992e-06 | 17.40 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Phase Switch Count | -18.8% | 23.60 | 1.9106e-05 | 14.93 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Effective Green Ratio | -2.4% | -21.83 | 2.6041e-05 | -13.81 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | System Avg Wait (s) | -5.5% | 13.07 | 1.9811e-04 | 2.29 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | -25.3% | 16.30 | 8.2970e-05 | 8.31 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | In-Network Avg Wait (s) | +0.5% | -0.15 | 8.8717e-01 | -0.10 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Pending Vehicles at End | -3.9% | 4.99 | 7.5353e-03 | 1.31 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Depart Delay (s) | -0.6% | 2.21 | 9.1917e-02 | 0.21 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Avg Delay / Time Loss (s) | -36.9% | 44.45 | 1.5312e-06 | 19.66 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (veh) | -22.6% | 13.53 | 1.7268e-04 | 7.39 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (m) | -21.1% | 15.81 | 9.3605e-05 | 7.60 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (PCU) | -20.7% | 17.03 | 6.9797e-05 | 7.29 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Max Waiting Time (s) | -8.3% | 1.29 | 2.6586e-01 | 0.78 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | P95 Waiting Time (s) | -28.3% | 7.81 | 1.4503e-03 | 5.08 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Throughput (veh/h) | -4.6% | -9.29 | 7.4662e-04 | -3.63 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Total CO2 (kg) | -19.6% | 53.26 | 7.4382e-07 | 23.33 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg CO2 (mg/veh) | -21.5% | 37.63 | 2.9771e-06 | 14.05 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | -867.6% | 54.99 | 6.5490e-07 | 43.14 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Fairness Index (s) | +2.8% | -0.65 | 5.5346e-01 | -0.42 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Phase Switch Count | -39.4% | 40.03 | 2.3276e-06 | 25.32 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Effective Green Ratio | -4.9% | -43.54 | 1.6633e-06 | -27.54 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | System Avg Wait (s) | -2.2% | 2.89 | 4.4413e-02 | 1.14 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | +8.8% | -7.19 | 1.9801e-03 | -6.11 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | In-Network Avg Wait (s) | -14.5% | 4.27 | 1.2956e-02 | 2.78 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Pending Vehicles at End | -10.0% | 6.57 | 2.7790e-03 | 2.21 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Depart Delay (s) | -10.7% | 15.82 | 9.3175e-05 | 3.36 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg Delay / Time Loss (s) | +3.3% | -3.97 | 1.6603e-02 | -2.34 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (veh) | +8.2% | -5.01 | 7.4460e-03 | -4.14 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (m) | +9.2% | -6.02 | 3.8353e-03 | -4.53 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (PCU) | +9.5% | -6.10 | 3.6478e-03 | -4.17 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Max Waiting Time (s) | -24.8% | 8.21 | 1.1988e-03 | 7.10 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | P95 Waiting Time (s) | -38.4% | 14.37 | 1.3615e-04 | 9.09 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Throughput (veh/h) | -4.3% | -7.14 | 2.0324e-03 | -4.63 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Total CO2 (kg) | +6.3% | -7.47 | 1.7178e-03 | -4.02 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg CO2 (mg/veh) | +4.2% | -5.79 | 4.4279e-03 | -3.40 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | -821.2% | 82.54 | 1.2912e-07 | 61.59 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Fairness Index (s) | -45.0% | 8.48 | 1.0578e-03 | 6.74 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Phase Switch Count | -34.9% | 63.69 | 3.6412e-07 | 40.28 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Effective Green Ratio | -4.4% | -62.79 | 3.8539e-07 | -39.71 | **Significant (p < 0.05)** |

### Q-Learning vs Fixed-Time

| Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | System Avg Wait (s) | -15.2% | 6.46 | 2.9560e-03 | 1.89 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | -7.8% | 1.58 | 1.8856e-01 | 0.93 | Not significant |
| S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | -29.1% | 17.57 | 6.1678e-05 | 10.72 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Pending Vehicles at End | -10.5% | 1.04 | 3.5646e-01 | 0.47 | Not significant |
| S1 Normal (8,000 veh/h) | Mean Depart Delay (s) | -42.2% | 2.79 | 4.9269e-02 | 1.43 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Avg Delay / Time Loss (s) | -8.2% | 1.78 | 1.4992e-01 | 1.01 | Not significant |
| S1 Normal (8,000 veh/h) | Mean Queue (veh) | -4.2% | 0.77 | 4.8449e-01 | 0.45 | Not significant |
| S1 Normal (8,000 veh/h) | Mean Queue (m) | -3.1% | 0.59 | 5.8816e-01 | 0.33 | Not significant |
| S1 Normal (8,000 veh/h) | Mean Queue (PCU) | -2.8% | 0.53 | 6.2373e-01 | 0.28 | Not significant |
| S1 Normal (8,000 veh/h) | Max Waiting Time (s) | -40.7% | 5.92 | 4.0814e-03 | 3.86 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | P95 Waiting Time (s) | -14.7% | 8.19 | 1.2135e-03 | 5.59 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Throughput (veh/h) | -2.1% | -7.95 | 1.3561e-03 | -2.18 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Total CO2 (kg) | -4.9% | 1.53 | 2.0047e-01 | 0.86 | Not significant |
| S1 Normal (8,000 veh/h) | Avg CO2 (mg/veh) | -5.5% | 1.92 | 1.2732e-01 | 1.02 | Not significant |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | -827.1% | 22.59 | 2.2731e-05 | 14.64 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Fairness Index (s) | -32.6% | 1.68 | 1.6787e-01 | 1.08 | Not significant |
| S1 Normal (8,000 veh/h) | Phase Switch Count | -22.4% | 3.38 | 2.7742e-02 | 2.14 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | Effective Green Ratio | -2.8% | -3.35 | 2.8559e-02 | -2.12 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | System Avg Wait (s) | +14.1% | -24.10 | 1.7588e-05 | -13.30 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | +17.7% | -11.36 | 3.4184e-04 | -6.54 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | -51.4% | 21.30 | 2.8747e-05 | 12.70 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Pending Vehicles at End | +15.8% | -9.65 | 6.4514e-04 | -6.49 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Depart Delay (s) | +15.0% | -25.54 | 1.3958e-05 | -8.79 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg Delay / Time Loss (s) | +18.8% | -21.65 | 2.6904e-05 | -12.88 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (veh) | +12.2% | -7.49 | 1.6958e-03 | -3.70 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (m) | +12.7% | -8.20 | 1.2039e-03 | -5.10 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Mean Queue (PCU) | +13.0% | -8.47 | 1.0658e-03 | -5.53 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Max Waiting Time (s) | -38.1% | 17.46 | 6.3110e-05 | 11.10 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | P95 Waiting Time (s) | -75.9% | 19.50 | 4.0772e-05 | 12.48 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Throughput (veh/h) | +9.2% | 8.13 | 1.2435e-03 | 5.32 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Total CO2 (kg) | +7.3% | -41.97 | 1.9271e-06 | -10.68 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Avg CO2 (mg/veh) | +13.8% | -19.57 | 4.0243e-05 | -11.61 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | -692.2% | 128.29 | 2.2143e-08 | 72.76 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Fairness Index (s) | -137.0% | 19.48 | 4.0906e-05 | 11.17 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Phase Switch Count | +6.3% | -3.38 | 2.7671e-02 | -2.14 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | Effective Green Ratio | +0.8% | 3.37 | 2.7970e-02 | 2.13 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | System Avg Wait (s) | -3.8% | 7.64 | 1.5793e-03 | 2.11 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | -16.6% | 4.73 | 9.1270e-03 | 3.35 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | In-Network Avg Wait (s) | -30.5% | 15.44 | 1.0274e-04 | 9.13 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Pending Vehicles at End | +0.3% | -0.35 | 7.4065e-01 | -0.10 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Mean Depart Delay (s) | -0.2% | 0.13 | 9.0591e-01 | 0.08 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | Avg Delay / Time Loss (s) | -18.1% | 4.99 | 7.5543e-03 | 3.56 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (veh) | -18.3% | 4.51 | 1.0738e-02 | 3.04 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (m) | -17.8% | 4.67 | 9.5160e-03 | 3.27 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Mean Queue (PCU) | -17.7% | 4.76 | 8.9299e-03 | 3.37 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Max Waiting Time (s) | -16.8% | 2.43 | 7.1635e-02 | 1.48 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | P95 Waiting Time (s) | -31.1% | 7.62 | 1.5910e-03 | 5.58 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Throughput (veh/h) | -1.9% | -3.29 | 3.0092e-02 | -1.81 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Total CO2 (kg) | -12.1% | 5.36 | 5.8484e-03 | 3.51 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg CO2 (mg/veh) | -11.9% | 5.76 | 4.4976e-03 | 4.03 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | -710.4% | 108.89 | 4.2648e-08 | 33.33 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Fairness Index (s) | -20.7% | 3.13 | 3.5316e-02 | 2.26 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Phase Switch Count | -16.3% | 4.74 | 9.0281e-03 | 3.00 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Effective Green Ratio | -2.0% | -4.76 | 8.9146e-03 | -3.01 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | System Avg Wait (s) | -2.1% | 1.76 | 1.5285e-01 | 0.85 | Not significant |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | +7.0% | -4.89 | 8.1174e-03 | -3.97 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | In-Network Avg Wait (s) | -39.5% | 20.69 | 3.2261e-05 | 13.09 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Pending Vehicles at End | -5.3% | 4.76 | 8.9176e-03 | 1.40 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Depart Delay (s) | -8.8% | 5.91 | 4.0981e-03 | 2.37 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg Delay / Time Loss (s) | +8.1% | -5.14 | 6.8041e-03 | -4.53 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (veh) | +8.6% | -4.43 | 1.1441e-02 | -2.75 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (m) | +8.9% | -4.83 | 8.4650e-03 | -2.76 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Mean Queue (PCU) | +8.9% | -4.85 | 8.3354e-03 | -2.62 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Max Waiting Time (s) | -24.4% | 5.32 | 6.0001e-03 | 3.73 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | P95 Waiting Time (s) | -31.9% | 11.33 | 3.4611e-04 | 7.07 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Throughput (veh/h) | -2.1% | -11.42 | 3.3582e-04 | -1.85 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Total CO2 (kg) | +6.8% | -6.86 | 2.3618e-03 | -4.17 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Avg CO2 (mg/veh) | +5.7% | -5.51 | 5.2796e-03 | -4.55 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | -651.4% | 96.76 | 6.8411e-08 | 52.41 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Fairness Index (s) | -51.8% | 17.44 | 6.3444e-05 | 9.42 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Phase Switch Count | -10.6% | 5.28 | 6.1811e-03 | 3.34 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | Effective Green Ratio | -1.3% | -5.29 | 6.1331e-03 | -3.35 | **Significant (p < 0.05)** |

---

## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)

| Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1 Normal (8,000 veh/h) | Inference Time (ms) | +955.9% | 59.45 | 4.7953e-07 | 45.94 | **Significant (p < 0.05)** |
| S1 Normal (8,000 veh/h) | System Avg Wait (s) | +4.3% | 1.64 | 1.7659e-01 | 0.54 | Not significant |
| S1 Normal (8,000 veh/h) | In-Network Avg Wait (s) | +3.1% | 0.65 | 5.5364e-01 | 0.50 | Not significant |
| S1 Normal (8,000 veh/h) | Avg Waiting Time (s) | +4.5% | 0.65 | 5.5254e-01 | 0.52 | Not significant |
| S2 Peak (14,800 veh/h) | Inference Time (ms) | +1021.5% | 107.81 | 4.4389e-08 | 66.67 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | System Avg Wait (s) | -3.7% | -4.89 | 8.0988e-03 | -1.80 | **Significant (p < 0.05)** |
| S2 Peak (14,800 veh/h) | In-Network Avg Wait (s) | -4.4% | -0.87 | 4.3340e-01 | -0.60 | Not significant |
| S2 Peak (14,800 veh/h) | Avg Waiting Time (s) | -8.9% | -3.25 | 3.1491e-02 | -1.90 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Inference Time (ms) | +934.1% | 161.20 | 8.8828e-09 | 80.83 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | System Avg Wait (s) | +2.0% | 1.45 | 2.2063e-01 | 0.67 | Not significant |
| S3 Asym (12,000 veh/h, 55/45) | In-Network Avg Wait (s) | +11.0% | 6.00 | 3.8725e-03 | 3.32 | **Significant (p < 0.05)** |
| S3 Asym (12,000 veh/h, 55/45) | Avg Waiting Time (s) | +4.7% | 1.32 | 2.5616e-01 | 0.77 | Not significant |
| S4 Dynamic Wave (4x900s) | Inference Time (ms) | +850.0% | 17.00 | 7.0211e-05 | 10.85 | **Significant (p < 0.05)** |
| S4 Dynamic Wave (4x900s) | System Avg Wait (s) | -0.2% | -0.10 | 9.2249e-01 | -0.06 | Not significant |
| S4 Dynamic Wave (4x900s) | In-Network Avg Wait (s) | +7.5% | 1.90 | 1.3084e-01 | 1.40 | Not significant |
| S4 Dynamic Wave (4x900s) | Avg Waiting Time (s) | -1.0% | -0.57 | 5.9957e-01 | -0.37 | Not significant |