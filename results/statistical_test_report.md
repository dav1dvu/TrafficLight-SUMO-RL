# BÁO CÁO KIỂM ĐỊNH Ý NGHĨA THỐNG KÊ (STATISTICAL SIGNIFICANCE REPORT)

> **Tiêu chuẩn học thuật**: Paired Student's t-test (ghép cặp 5 random seeds [42, 101, 202, 303, 404]), One-Way ANOVA across 4 controllers, và 95% Confidence Intervals (Student-t distribution $df=4$).

---

## 1. Kết Quả One-Way ANOVA (F-Statistic & P-Value)

| Kịch Bản | Chỉ Số (Metric) | F-Statistic | P-Value | Ý Nghĩa Thống Kê ($p < 0.001$) |
| :--- | :--- | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | Waiting Time (s) | 852.61 | 7.4242e-18 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | Trip Delay (s) | 1323.29 | 2.2467e-19 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | Mean Queue (veh) | 890.35 | 5.2620e-18 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | Throughput (veh/h) | 4.30 | 2.1033e-02 | p >= 0.001 |
| S1: Low Flow (565 veh/h) | CO2 Emissions (g) | 1037.85 | 1.5548e-18 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Waiting Time (s) | 105.53 | 9.3702e-11 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Trip Delay (s) | 133.07 | 1.5949e-11 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Mean Queue (veh) | 98.53 | 1.5766e-10 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Throughput (veh/h) | 49.24 | 2.6526e-08 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | CO2 Emissions (g) | 197.28 | 7.6028e-13 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Waiting Time (s) | 415.88 | 2.1930e-15 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Trip Delay (s) | 331.68 | 1.3040e-14 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Mean Queue (veh) | 395.61 | 3.2528e-15 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Throughput (veh/h) | 64.34 | 3.7990e-09 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | CO2 Emissions (g) | 360.67 | 6.7424e-15 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Waiting Time (s) | 24.82 | 2.9369e-06 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Trip Delay (s) | 27.35 | 1.5507e-06 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Mean Queue (veh) | 23.04 | 4.7433e-06 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Throughput (veh/h) | 147.15 | 7.3585e-12 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | CO2 Emissions (g) | 37.81 | 1.7175e-07 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Waiting Time (s) | 559.04 | 2.1144e-16 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Trip Delay (s) | 288.98 | 3.8502e-14 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Mean Queue (veh) | 487.32 | 6.2674e-16 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Throughput (veh/h) | 38.65 | 1.4735e-07 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | CO2 Emissions (g) | 518.39 | 3.8435e-16 | **PASSED (p < 0.001)** |

---

## 2. Kết Quả Paired Student's t-test (Đối Chứng vs Fixed-Time Webster)

### A. DQN vs Fixed-Time

| Kịch Bản | Chỉ Số | Mean Diff (%) | t-Statistic | P-Value | Cohen's d | Ý Nghĩa ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | Waiting Time (s) | +84.6% | -194.83 | 4.1638e-09 | -90.97 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Trip Delay (s) | +82.0% | -113.08 | 3.6671e-08 | -88.15 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Mean Queue (veh) | +84.9% | -138.74 | 1.6186e-08 | -86.52 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Throughput (veh/h) | +44.6% | 8.46 | 1.0708e-03 | 2.85 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | CO2 Emissions (g) | +76.1% | -58.03 | 5.2817e-07 | -38.95 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Waiting Time (s) | +78.8% | -195.65 | 4.0943e-09 | -129.15 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Trip Delay (s) | +77.8% | -239.15 | 1.8341e-09 | -84.45 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Mean Queue (veh) | +78.2% | -254.25 | 1.4357e-09 | -135.99 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Throughput (veh/h) | +19.6% | 3.00 | 3.9840e-02 | 2.27 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | CO2 Emissions (g) | +71.6% | -156.14 | 1.0091e-08 | -130.12 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Waiting Time (s) | +61.5% | -60.03 | 4.6116e-07 | -38.83 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Trip Delay (s) | +60.4% | -51.04 | 8.8217e-07 | -36.13 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Mean Queue (veh) | +61.1% | -61.28 | 4.2472e-07 | -42.41 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Throughput (veh/h) | +16.7% | 3.02 | 3.9337e-02 | 2.26 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | CO2 Emissions (g) | +61.5% | -72.36 | 2.1861e-07 | -47.75 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Waiting Time (s) | +72.1% | -73.71 | 2.0301e-07 | -51.65 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Trip Delay (s) | +71.4% | -76.49 | 1.7512e-07 | -53.14 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Mean Queue (veh) | +71.9% | -82.53 | 1.2919e-07 | -59.61 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Throughput (veh/h) | +27.8% | 6.74 | 2.5252e-03 | 4.23 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | CO2 Emissions (g) | +68.7% | -133.40 | 1.8939e-08 | -70.62 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Waiting Time (s) | +63.3% | -65.34 | 3.2862e-07 | -51.64 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Trip Delay (s) | +62.1% | -54.12 | 6.9791e-07 | -37.23 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Mean Queue (veh) | +64.4% | -69.39 | 2.5845e-07 | -56.64 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Throughput (veh/h) | +32.9% | 4.83 | 8.4737e-03 | 3.64 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | CO2 Emissions (g) | +63.7% | -66.71 | 3.0242e-07 | -58.46 | **Significant (p < 0.05)** |

### B. Max-Pressure vs Fixed-Time

| Kịch Bản | Chỉ Số | Mean Diff (%) | t-Statistic | P-Value | Cohen's d | Ý Nghĩa ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | Waiting Time (s) | +68.4% | -32.34 | 5.4510e-06 | -22.35 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Trip Delay (s) | +61.9% | -41.45 | 2.0245e-06 | -27.98 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Mean Queue (veh) | +67.8% | -32.67 | 5.2354e-06 | -23.36 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Throughput (veh/h) | +12.0% | 1.62 | 1.8015e-01 | 0.88 | Not significant |
| S1: Low Flow (565 veh/h) | CO2 Emissions (g) | +59.5% | -55.42 | 6.3458e-07 | -35.05 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Waiting Time (s) | +55.1% | -85.95 | 1.0984e-07 | -52.88 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Trip Delay (s) | +49.6% | -56.13 | 6.0308e-07 | -41.11 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Mean Queue (veh) | +53.6% | -77.17 | 1.6895e-07 | -51.81 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Throughput (veh/h) | -41.9% | -10.85 | 4.1008e-04 | -3.50 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | CO2 Emissions (g) | +50.4% | -98.98 | 6.2468e-08 | -67.45 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Waiting Time (s) | +45.5% | -36.66 | 3.3072e-06 | -25.94 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Trip Delay (s) | +42.1% | -37.35 | 3.0674e-06 | -26.36 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Mean Queue (veh) | +44.1% | -37.11 | 3.1473e-06 | -24.93 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Throughput (veh/h) | -49.9% | -31.08 | 6.3864e-06 | -9.87 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | CO2 Emissions (g) | +42.5% | -53.94 | 7.0721e-07 | -33.74 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Waiting Time (s) | +55.5% | -54.68 | 6.6984e-07 | -30.71 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Trip Delay (s) | +50.9% | -67.33 | 2.9145e-07 | -32.06 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Mean Queue (veh) | +54.4% | -47.12 | 1.2139e-06 | -26.41 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Throughput (veh/h) | -47.1% | -32.66 | 5.2406e-06 | -6.43 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | CO2 Emissions (g) | +50.8% | -48.99 | 1.0384e-06 | -29.24 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Waiting Time (s) | +50.8% | -28.25 | 9.3414e-06 | -21.37 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Trip Delay (s) | +46.1% | -52.16 | 8.0841e-07 | -32.80 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Mean Queue (veh) | +49.8% | -26.87 | 1.1408e-05 | -20.07 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Throughput (veh/h) | -42.7% | -6.48 | 2.9315e-03 | -4.04 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | CO2 Emissions (g) | +47.1% | -23.63 | 1.9016e-05 | -18.70 | **Significant (p < 0.05)** |

---

## 3. Khoảng Tin Cậy 95% Confidence Intervals (CI 95%)

### A. Thời Gian Chờ Trung Bình (Average Waiting Time - s)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | 29.74 ± 0.35 | 9.40 ± 1.56 | 15.85 ± 1.28 | **4.57 ± 0.34** |
| S2: Medium Flow (1,394 veh/h) | 26.60 ± 0.03 | 11.95 ± 0.49 | 17.99 ± 4.79 | **5.65 ± 0.28** |
| S3: Peak Congested (2,450 veh/h) | 25.86 ± 0.36 | 14.11 ± 0.71 | 33.73 ± 2.79 | **9.96 ± 0.62** |
| S4: Asymmetric (80% N-S) | 27.13 ± 0.20 | 12.07 ± 0.84 | 26.21 ± 10.99 | **7.57 ± 0.64** |
| S5: Wave Burst (3,000 veh/h) | 29.14 ± 0.27 | 14.35 ± 1.18 | 27.05 ± 1.68 | **10.69 ± 0.57** |

### B. Tổng Lượng Phát Thải CO2 (Total CO2 Emissions - kg)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | 8.92 ± 0.13 | 3.61 ± 0.23 | 4.12 ± 0.33 | **2.13 ± 0.28** |
| S2: Medium Flow (1,394 veh/h) | 19.58 ± 0.15 | 9.71 ± 0.21 | 10.94 ± 2.31 | **5.56 ± 0.12** |
| S3: Peak Congested (2,450 veh/h) | 37.73 ± 0.26 | 21.71 ± 0.79 | 39.00 ± 3.33 | **14.52 ± 0.81** |
| S4: Asymmetric (80% N-S) | 32.60 ± 0.21 | 16.04 ± 0.97 | 24.84 ± 8.82 | **10.20 ± 0.52** |
| S5: Wave Burst (3,000 veh/h) | 22.64 ± 0.33 | 11.99 ± 0.95 | 16.49 ± 1.10 | **8.22 ± 0.28** |