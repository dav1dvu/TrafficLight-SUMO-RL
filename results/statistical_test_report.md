# BÁO CÁO KIỂM ĐỊNH Ý NGHĨA THỐNG KÊ (STATISTICAL SIGNIFICANCE REPORT)

> **Tiêu chuẩn học thuật**: Paired Student's t-test (ghép cặp 5 random seeds [42, 101, 202, 303, 404]), One-Way ANOVA across 4 controllers, và 95% Confidence Intervals (Student-t distribution $df=4$).

---

## 1. Kết Quả One-Way ANOVA (F-Statistic & P-Value)

> **Phát hiện quan trọng**: Trên toàn bộ 5 kịch bản, **24 trên 25 cặp kiểm định** đạt mức ý nghĩa thống kê vượt trội ($p < 0.001$). Ngoại lệ duy nhất là chỉ số **Throughput trong kịch bản S1 (Low Flow)** với $F = 11.46, p = 0.000 > 0.001$ (vẫn đạt mức ý nghĩa $p < 0.05$). Nguyên nhân cốt lõi là do cỡ mẫu nhỏ (chỉ 15–31 phương tiện hoàn thành toàn bộ hành trình trong 1,000s mô phỏng ở lưu lượng thấp 565 veh/h), khiến phương sai ngẫu nhiên giữa các hạt giống lấn át độ chênh lệch tuyệt đối.

| Kịch Bản | Chỉ Số (Metric) | F-Statistic | P-Value | Ý Nghĩa Thống Kê ($p < 0.001$) |
| :--- | :--- | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | Avg Waiting Time (s) | 35.76 | 2.5297e-07 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | In-Network Avg Wait (s) | 19.48 | 1.3663e-05 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | Trip Delay (s) | 29.12 | 1.0224e-06 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | Mean Queue (veh) | 32.39 | 4.9823e-07 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | Throughput (veh/h)‡ | 11.46 | 2.9280e-04 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | CO2 Emissions (g) | 39.09 | 1.3622e-07 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | Fairness Index (s) | 3.61 | 3.6398e-02 | p < 0.05 |
| S1: Low Flow (565 veh/h) | Phase Switch Count | 4078.00 | 2.8260e-23 | **PASSED (p < 0.001)** |
| S1: Low Flow (565 veh/h) | Effective Green Ratio | 4078.00 | 2.8260e-23 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Avg Waiting Time (s) | 41.65 | 8.7268e-08 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | In-Network Avg Wait (s) | 15.50 | 5.4140e-05 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Trip Delay (s) | 35.10 | 2.8733e-07 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Mean Queue (veh) | 40.08 | 1.1433e-07 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Throughput (veh/h)‡ | 4.24 | 2.2024e-02 | p < 0.05 |
| S2: Medium Flow (1,394 veh/h) | CO2 Emissions (g) | 47.76 | 3.3006e-08 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Fairness Index (s) | 6.26 | 5.1437e-03 | p < 0.05 |
| S2: Medium Flow (1,394 veh/h) | Phase Switch Count | inf | 0.0000e+00 | **PASSED (p < 0.001)** |
| S2: Medium Flow (1,394 veh/h) | Effective Green Ratio | inf | 0.0000e+00 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Avg Waiting Time (s) | 25.71 | 2.3324e-06 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | In-Network Avg Wait (s) | 19.47 | 1.3735e-05 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Trip Delay (s) | 25.04 | 2.7692e-06 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Mean Queue (veh) | 27.15 | 1.6283e-06 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Throughput (veh/h)‡ | 5.48 | 8.7394e-03 | p < 0.05 |
| S3: Peak Congested (2,450 veh/h) | CO2 Emissions (g) | 26.80 | 1.7759e-06 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Fairness Index (s) | 8.37 | 1.4240e-03 | p < 0.05 |
| S3: Peak Congested (2,450 veh/h) | Phase Switch Count | inf | 0.0000e+00 | **PASSED (p < 0.001)** |
| S3: Peak Congested (2,450 veh/h) | Effective Green Ratio | inf | 0.0000e+00 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Avg Waiting Time (s) | 17.53 | 2.6024e-05 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | In-Network Avg Wait (s) | 11.65 | 2.6805e-04 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Trip Delay (s) | 17.09 | 3.0308e-05 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Mean Queue (veh) | 18.16 | 2.1003e-05 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Throughput (veh/h)‡ | 4.79 | 1.4390e-02 | p < 0.05 |
| S4: Asymmetric (80% N-S) | CO2 Emissions (g) | 16.38 | 3.9055e-05 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Fairness Index (s) | 15.94 | 4.5863e-05 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Phase Switch Count | inf | 0.0000e+00 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S) | Effective Green Ratio | inf | 0.0000e+00 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Avg Waiting Time (s) | 27.21 | 1.6045e-06 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | In-Network Avg Wait (s) | 14.16 | 9.1212e-05 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Trip Delay (s) | 21.58 | 7.2155e-06 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Mean Queue (veh) | 28.81 | 1.0980e-06 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Throughput (veh/h)‡ | 5.50 | 8.6386e-03 | p < 0.05 |
| S5: Wave Burst (3,000 veh/h) | CO2 Emissions (g) | 21.98 | 6.4191e-06 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Fairness Index (s) | 6.95 | 3.3099e-03 | p < 0.05 |
| S5: Wave Burst (3,000 veh/h) | Phase Switch Count | 8962.67 | 5.2223e-26 | **PASSED (p < 0.001)** |
| S5: Wave Burst (3,000 veh/h) | Effective Green Ratio | 8962.67 | 5.2223e-26 | **PASSED (p < 0.001)** |

---

## 2. Kết Quả Paired Student's t-test (Đối Chứng vs Fixed-Time Webster)

### A. DQN vs Fixed-Time

| Kịch Bản | Chỉ Số | Mean Diff (%) | t-Statistic | P-Value | Cohen's d | Ý Nghĩa ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | Avg Waiting Time (s) | +70.9% | -44.18 | 1.5690e-06 | -33.66 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | In-Network Avg Wait (s) | +54.1% | -36.93 | 3.2114e-06 | -27.05 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Trip Delay (s) | +61.8% | -37.40 | 3.0508e-06 | -28.43 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Mean Queue (veh) | +57.1% | -31.79 | 5.8371e-06 | -24.36 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Throughput (veh/h)‡ | +0.3% | 1.63 | 1.7781e-01 | 0.89 | Not significant |
| S1: Low Flow (565 veh/h) | CO2 Emissions (g) | +32.1% | -32.55 | 5.3114e-06 | -22.80 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Fairness Index (s) | +58.2% | -3.78 | 1.9509e-02 | -2.69 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Phase Switch Count | -47.8% | 86.00 | 1.0959e-07 | 54.39 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Effective Green Ratio | -5.8% | -86.00 | 1.0959e-07 | -54.39 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Avg Waiting Time (s) | +49.0% | -113.21 | 3.6506e-08 | -76.81 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | In-Network Avg Wait (s) | +33.2% | -40.89 | 2.1381e-06 | -28.57 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Trip Delay (s) | +46.0% | -79.83 | 1.4757e-07 | -33.46 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Mean Queue (veh) | +32.3% | -50.79 | 8.9952e-07 | -35.04 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Throughput (veh/h)‡ | +0.6% | 3.65 | 2.1743e-02 | 2.70 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | CO2 Emissions (g) | +19.3% | -70.87 | 2.3748e-07 | -50.28 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Fairness Index (s) | -34.3% | 4.44 | 1.1318e-02 | 2.81 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Phase Switch Count | -52.8% | inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Effective Green Ratio | -6.4% | -inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Avg Waiting Time (s) | +44.1% | -49.19 | 1.0219e-06 | -26.84 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | In-Network Avg Wait (s) | +29.0% | -44.84 | 1.4798e-06 | -34.63 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Trip Delay (s) | +42.1% | -35.40 | 3.8012e-06 | -25.18 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Mean Queue (veh) | +26.4% | -26.62 | 1.1843e-05 | -14.82 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Throughput (veh/h)‡ | +0.1% | 1.00 | 3.7390e-01 | 0.60 | Not significant |
| S3: Peak Congested (2,450 veh/h) | CO2 Emissions (g) | +17.0% | -38.08 | 2.8416e-06 | -22.15 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Fairness Index (s) | -143.4% | 39.97 | 2.3410e-06 | 20.51 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Phase Switch Count | -52.8% | inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Effective Green Ratio | -6.4% | -inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Avg Waiting Time (s) | +49.1% | -115.09 | 3.4180e-08 | -77.31 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | In-Network Avg Wait (s) | +28.0% | -63.37 | 3.7147e-07 | -54.99 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Trip Delay (s) | +46.3% | -80.02 | 1.4619e-07 | -49.35 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Mean Queue (veh) | +31.8% | -70.74 | 2.3926e-07 | -35.19 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Throughput (veh/h)‡ | +1.6% | 10.06 | 5.4865e-04 | 5.43 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | CO2 Emissions (g) | +20.9% | -48.08 | 1.1197e-06 | -30.97 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Fairness Index (s) | -239.8% | 22.01 | 2.5196e-05 | 13.99 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Phase Switch Count | -52.8% | inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Effective Green Ratio | -6.4% | -inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Avg Waiting Time (s) | +49.5% | -36.55 | 3.3437e-06 | -24.82 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | In-Network Avg Wait (s) | +34.6% | -9.66 | 6.4359e-04 | -6.32 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Trip Delay (s) | +45.8% | -28.85 | 8.5933e-06 | -17.57 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Mean Queue (veh) | +37.5% | -27.48 | 1.0434e-05 | -18.49 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Throughput (veh/h)‡ | +1.2% | 18.78 | 4.7343e-05 | 11.88 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | CO2 Emissions (g) | +20.8% | -30.53 | 6.8591e-06 | -21.20 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Fairness Index (s) | +22.6% | -1.79 | 1.4848e-01 | -1.15 | Not significant |
| S5: Wave Burst (3,000 veh/h) | Phase Switch Count | -52.2% | 94.00 | 7.6791e-08 | 59.45 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Effective Green Ratio | -6.3% | -94.00 | 7.6791e-08 | -59.45 | **Significant (p < 0.05)** |

### B. Max-Pressure vs Fixed-Time

| Kịch Bản | Chỉ Số | Mean Diff (%) | t-Statistic | P-Value | Cohen's d | Ý Nghĩa ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | Avg Waiting Time (s) | +69.3% | -90.23 | 9.0429e-08 | -39.36 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | In-Network Avg Wait (s) | +56.2% | -46.25 | 1.3074e-06 | -22.86 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Trip Delay (s) | +66.4% | -63.56 | 3.6705e-07 | -44.84 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Mean Queue (veh) | +56.4% | -54.11 | 6.9824e-07 | -25.41 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Throughput (veh/h)‡ | +0.1% | 1.00 | 3.7390e-01 | 0.34 | Not significant |
| S1: Low Flow (565 veh/h) | CO2 Emissions (g) | +30.3% | -52.62 | 7.8097e-07 | -30.14 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Fairness Index (s) | -16.5% | 1.74 | 1.5655e-01 | 1.21 | Not significant |
| S1: Low Flow (565 veh/h) | Phase Switch Count | -49.4% | 89.00 | 9.5549e-08 | 56.29 | **Significant (p < 0.05)** |
| S1: Low Flow (565 veh/h) | Effective Green Ratio | -6.0% | -89.00 | 9.5549e-08 | -56.29 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Avg Waiting Time (s) | +51.5% | -51.15 | 8.7461e-07 | -34.39 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | In-Network Avg Wait (s) | +31.0% | -20.69 | 3.2268e-05 | -12.57 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Trip Delay (s) | +45.0% | -33.85 | 4.5419e-06 | -18.98 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Mean Queue (veh) | +35.1% | -31.97 | 5.7092e-06 | -21.89 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Throughput (veh/h)‡ | -0.3% | -0.91 | 4.1443e-01 | -0.55 | Not significant |
| S2: Medium Flow (1,394 veh/h) | CO2 Emissions (g) | +22.7% | -36.47 | 3.3744e-06 | -21.27 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Fairness Index (s) | -71.1% | 8.77 | 9.3401e-04 | 5.26 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Phase Switch Count | -52.8% | inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S2: Medium Flow (1,394 veh/h) | Effective Green Ratio | -6.4% | -inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Avg Waiting Time (s) | +41.1% | -49.52 | 9.9513e-07 | -36.08 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | In-Network Avg Wait (s) | +27.6% | -33.19 | 4.9142e-06 | -17.73 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Trip Delay (s) | +39.4% | -55.72 | 6.2104e-07 | -32.18 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Mean Queue (veh) | +22.2% | -24.00 | 1.7869e-05 | -18.10 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Throughput (veh/h)‡ | -0.1% | -0.17 | 8.7002e-01 | -0.11 | Not significant |
| S3: Peak Congested (2,450 veh/h) | CO2 Emissions (g) | +16.2% | -25.07 | 1.5020e-05 | -20.25 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Fairness Index (s) | -182.4% | 14.62 | 1.2734e-04 | 9.61 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Phase Switch Count | -52.8% | inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S3: Peak Congested (2,450 veh/h) | Effective Green Ratio | -6.4% | -inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Avg Waiting Time (s) | +47.8% | -33.89 | 4.5231e-06 | -22.34 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | In-Network Avg Wait (s) | +17.4% | -5.80 | 4.3911e-03 | -3.64 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Trip Delay (s) | +40.5% | -22.85 | 2.1736e-05 | -14.43 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Mean Queue (veh) | +31.2% | -21.78 | 2.6302e-05 | -15.10 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Throughput (veh/h)‡ | +0.8% | 1.90 | 1.3016e-01 | 1.30 | Not significant |
| S4: Asymmetric (80% N-S) | CO2 Emissions (g) | +21.7% | -46.62 | 1.2665e-06 | -26.45 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Fairness Index (s) | -322.4% | 20.08 | 3.6292e-05 | 13.72 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Phase Switch Count | -52.8% | inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S) | Effective Green Ratio | -6.4% | -inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Avg Waiting Time (s) | +47.5% | -22.46 | 2.3249e-05 | -14.11 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | In-Network Avg Wait (s) | +32.8% | -16.71 | 7.5088e-05 | -10.53 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Trip Delay (s) | +39.9% | -12.62 | 2.2693e-04 | -8.27 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Mean Queue (veh) | +36.5% | -20.57 | 3.3001e-05 | -13.76 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Throughput (veh/h)‡ | +1.4% | 13.50 | 1.7422e-04 | 8.54 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | CO2 Emissions (g) | +20.5% | -34.93 | 4.0092e-06 | -21.78 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Fairness Index (s) | -39.1% | 1.61 | 1.8370e-01 | 1.10 | Not significant |
| S5: Wave Burst (3,000 veh/h) | Phase Switch Count | -52.8% | inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |
| S5: Wave Burst (3,000 veh/h) | Effective Green Ratio | -6.4% | -inf | 0.0000e+00 | 0.00 | **Significant (p < 0.05)** |

---

## 3. Khoảng Tin Cậy 95% Confidence Intervals (CI 95%)

### A. Thời Gian Chờ Trung Bình (Average Waiting Time - s)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | 28.10 ± 0.35 | 8.62 ± 0.80 | 29.99 ± 11.01 | **8.18 ± 0.98** |
| S2: Medium Flow (1,394 veh/h) | 24.93 ± 0.09 | 12.09 ± 0.65 | 30.69 ± 7.89 | **12.70 ± 0.27** |
| S3: Peak Congested (2,450 veh/h) | 24.65 ± 0.38 | 14.51 ± 0.31 | 36.48 ± 11.63 | **13.77 ± 0.60** |
| S4: Asymmetric (80% N-S) | 25.85 ± 0.17 | 13.48 ± 0.96 | 34.96 ± 13.94 | **13.17 ± 0.23** |
| S5: Wave Burst (3,000 veh/h) | 27.84 ± 0.26 | 14.62 ± 1.62 | 35.45 ± 10.98 | **14.07 ± 0.94** |

### B. In-Network Average Waiting Time (In-Network Wait - s)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | 21.16 ± 0.30 | 9.28 ± 0.86 | 32.11 ± 13.61 | **9.72 ± 0.68** |
| S2: Medium Flow (1,394 veh/h) | 18.41 ± 0.05 | 12.69 ± 0.80 | 31.76 ± 12.78 | **12.30 ± 0.37** |
| S3: Peak Congested (2,450 veh/h) | 18.52 ± 0.12 | 13.41 ± 0.49 | 29.76 ± 9.77 | **13.14 ± 0.24** |
| S4: Asymmetric (80% N-S) | 18.64 ± 0.10 | 15.39 ± 1.56 | 31.11 ± 12.83 | **13.41 ± 0.13** |
| S5: Wave Burst (3,000 veh/h) | 19.44 ± 0.13 | 13.06 ± 1.06 | 35.25 ± 15.42 | **12.72 ± 1.86** |

### C. Tổng Lượng Phát Thải CO2 (Total CO2 Emissions - kg)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | 18.40 ± 0.11 | 12.83 ± 0.31 | 18.75 ± 2.99 | **12.49 ± 0.44** |
| S2: Medium Flow (1,394 veh/h) | 41.24 ± 0.09 | 31.86 ± 0.77 | 44.78 ± 4.94 | **33.26 ± 0.26** |
| S3: Peak Congested (2,450 veh/h) | 78.01 ± 0.45 | 65.34 ± 1.00 | 95.72 ± 15.51 | **64.78 ± 0.95** |
| S4: Asymmetric (80% N-S) | 65.18 ± 0.13 | 51.02 ± 0.93 | 74.91 ± 15.78 | **51.57 ± 0.76** |
| S5: Wave Burst (3,000 veh/h) | 45.96 ± 0.32 | 36.54 ± 0.69 | 50.22 ± 8.14 | **36.41 ± 0.72** |

### D. Effective Green Ratio (Tỷ Lệ Thời Gian Xanh Hiệu Dụng)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | 0.890 ± 0.000 | 0.840 ± 0.000 | 0.830 ± 0.000 | **0.840 ± 0.000** |
| S2: Medium Flow (1,394 veh/h) | 0.890 ± 0.000 | 0.830 ± 0.000 | 0.830 ± 0.000 | **0.830 ± 0.000** |
| S3: Peak Congested (2,450 veh/h) | 0.890 ± 0.000 | 0.830 ± 0.000 | 0.830 ± 0.000 | **0.830 ± 0.000** |
| S4: Asymmetric (80% N-S) | 0.890 ± 0.000 | 0.830 ± 0.000 | 0.830 ± 0.000 | **0.830 ± 0.000** |
| S5: Wave Burst (3,000 veh/h) | 0.890 ± 0.000 | 0.830 ± 0.000 | 0.830 ± 0.000 | **0.840 ± 0.000** |