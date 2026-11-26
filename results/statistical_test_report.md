# BÁO CÁO KIỂM ĐỊNH Ý NGHĨA THỐNG KÊ (STATISTICAL SIGNIFICANCE REPORT)

> **Tiêu chuẩn học thuật**: Paired Student's t-test (ghép cặp 5 random seeds [42, 101, 202, 303, 404] với luồng phương tiện Poisson độc lập từng seed), One-Way ANOVA across 4 controllers, và 95% Confidence Intervals (Student-t distribution $df=4$).

---

## 1. Kết Quả One-Way ANOVA (F-Statistic & P-Value)

> **Phát hiện quan trọng**: Trên toàn bộ 45 phép kiểm định biến ngẫu nhiên (45 tổng số, bỏ qua 0 phép thử biến hằng số có phương sai nội nhóm bằng 0), **34/45 phép kiểm định** đạt mức ý nghĩa $p < 0.001$ và **39/45** đạt $p < 0.05$. Đối với Throughput trong kịch bản S1 (Low Flow), $F = 0.51, p = 6.8420e-01$.

| Kịch Bản | Chỉ Số (Metric) | F-Statistic | P-Value | Ý Nghĩa Thống Kê ($p < 0.001$) |
| :--- | :--- | :---: | :---: | :---: |
| S1: Low Flow (~600 veh/h) | Avg Waiting Time (s) | 56.09 | 1.0360e-08 | **PASSED (p < 0.001)** |
| S1: Low Flow (~600 veh/h) | In-Network Avg Wait (s) | 8.13 | 1.6262e-03 | p < 0.05 |
| S1: Low Flow (~600 veh/h) | Trip Delay (s) | 44.33 | 5.6131e-08 | **PASSED (p < 0.001)** |
| S1: Low Flow (~600 veh/h) | Mean Queue (veh) | 33.10 | 4.2975e-07 | **PASSED (p < 0.001)** |
| S1: Low Flow (~600 veh/h) | Throughput (veh/h)‡ | 0.51 | 6.8420e-01 | p >= 0.05 |
| S1: Low Flow (~600 veh/h) | CO2 Emissions (g) | 46.07 | 4.2741e-08 | **PASSED (p < 0.001)** |
| S1: Low Flow (~600 veh/h) | Fairness Index (s) | 8.30 | 1.4752e-03 | p < 0.05 |
| S1: Low Flow (~600 veh/h) | Phase Switch Count | 101.35 | 1.2730e-10 | **PASSED (p < 0.001)** |
| S1: Low Flow (~600 veh/h) | Effective Green Ratio | 101.35 | 1.2730e-10 | **PASSED (p < 0.001)** |
| S2: Medium Flow (~1,400 veh/h) | Avg Waiting Time (s) | 103.12 | 1.1163e-10 | **PASSED (p < 0.001)** |
| S2: Medium Flow (~1,400 veh/h) | In-Network Avg Wait (s) | 19.68 | 1.2840e-05 | **PASSED (p < 0.001)** |
| S2: Medium Flow (~1,400 veh/h) | Trip Delay (s) | 123.75 | 2.7831e-11 | **PASSED (p < 0.001)** |
| S2: Medium Flow (~1,400 veh/h) | Mean Queue (veh) | 26.45 | 1.9342e-06 | **PASSED (p < 0.001)** |
| S2: Medium Flow (~1,400 veh/h) | Throughput (veh/h)‡ | 0.04 | 9.8974e-01 | p >= 0.05 |
| S2: Medium Flow (~1,400 veh/h) | CO2 Emissions (g) | 20.14 | 1.1130e-05 | **PASSED (p < 0.001)** |
| S2: Medium Flow (~1,400 veh/h) | Fairness Index (s) | 5.87 | 6.6795e-03 | p < 0.05 |
| S2: Medium Flow (~1,400 veh/h) | Phase Switch Count | 343.22 | 9.9629e-15 | **PASSED (p < 0.001)** |
| S2: Medium Flow (~1,400 veh/h) | Effective Green Ratio | 343.22 | 9.9629e-15 | **PASSED (p < 0.001)** |
| S3: Peak Congested (~2,400 veh/h) | Avg Waiting Time (s) | 138.83 | 1.1520e-11 | **PASSED (p < 0.001)** |
| S3: Peak Congested (~2,400 veh/h) | In-Network Avg Wait (s) | 72.79 | 1.5265e-09 | **PASSED (p < 0.001)** |
| S3: Peak Congested (~2,400 veh/h) | Trip Delay (s) | 170.92 | 2.3146e-12 | **PASSED (p < 0.001)** |
| S3: Peak Congested (~2,400 veh/h) | Mean Queue (veh) | 45.81 | 4.4469e-08 | **PASSED (p < 0.001)** |
| S3: Peak Congested (~2,400 veh/h) | Throughput (veh/h)‡ | 0.02 | 9.9715e-01 | p >= 0.05 |
| S3: Peak Congested (~2,400 veh/h) | CO2 Emissions (g) | 30.75 | 7.0950e-07 | **PASSED (p < 0.001)** |
| S3: Peak Congested (~2,400 veh/h) | Fairness Index (s) | 3.72 | 3.3438e-02 | p < 0.05 |
| S3: Peak Congested (~2,400 veh/h) | Phase Switch Count | 8787.67 | 6.1140e-26 | **PASSED (p < 0.001)** |
| S3: Peak Congested (~2,400 veh/h) | Effective Green Ratio | 8787.67 | 6.1140e-26 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Avg Waiting Time (s) | 233.66 | 2.0327e-13 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | In-Network Avg Wait (s) | 29.28 | 9.8557e-07 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Trip Delay (s) | 392.95 | 3.4305e-15 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Mean Queue (veh) | 56.96 | 9.2697e-09 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Throughput (veh/h)‡ | 0.09 | 9.6536e-01 | p >= 0.05 |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | CO2 Emissions (g) | 75.65 | 1.1462e-09 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Fairness Index (s) | 36.31 | 2.2749e-07 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Phase Switch Count | 5934.89 | 1.4091e-24 | **PASSED (p < 0.001)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Effective Green Ratio | 5934.89 | 1.4091e-24 | **PASSED (p < 0.001)** |
| S5: Wave Burst (800->3,000 veh/h) | Avg Waiting Time (s) | 102.39 | 1.1786e-10 | **PASSED (p < 0.001)** |
| S5: Wave Burst (800->3,000 veh/h) | In-Network Avg Wait (s) | 38.77 | 1.4412e-07 | **PASSED (p < 0.001)** |
| S5: Wave Burst (800->3,000 veh/h) | Trip Delay (s) | 152.91 | 5.4750e-12 | **PASSED (p < 0.001)** |
| S5: Wave Burst (800->3,000 veh/h) | Mean Queue (veh) | 20.48 | 1.0013e-05 | **PASSED (p < 0.001)** |
| S5: Wave Burst (800->3,000 veh/h) | Throughput (veh/h)‡ | 0.03 | 9.9403e-01 | p >= 0.05 |
| S5: Wave Burst (800->3,000 veh/h) | CO2 Emissions (g) | 8.35 | 1.4396e-03 | p < 0.05 |
| S5: Wave Burst (800->3,000 veh/h) | Fairness Index (s) | 2.61 | 8.7139e-02 | p >= 0.05 |
| S5: Wave Burst (800->3,000 veh/h) | Phase Switch Count | 194.97 | 8.3347e-13 | **PASSED (p < 0.001)** |
| S5: Wave Burst (800->3,000 veh/h) | Effective Green Ratio | 194.97 | 8.3347e-13 | **PASSED (p < 0.001)** |

---

## 2. Kết Quả Paired Student's t-test (Đối Chứng vs Fixed-Time Webster)

> **Quy ước dấu**: `Improvement vs FT (%)` mang dấu `+` khi thuật toán cải thiện so với Fixed-Time (giảm Waiting/Delay/Queue/CO2/Fairness/Switches hoặc tăng Throughput/Eff Green). Giá trị `t-Statistic` và `Cohen's d` giữ nguyên dấu đại số `(Competitor - Fixed-Time)` (giá trị âm ở các chỉ số độ trễ thể hiện mức giảm thực chất).

### A. DQN vs Fixed-Time

| Kịch Bản | Chỉ Số | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Ý Nghĩa ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1: Low Flow (~600 veh/h) | Avg Waiting Time (s) | +54.9% | -8.55 | 1.0253e-03 | -7.47 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | In-Network Avg Wait (s) | +37.9% | -4.84 | 8.4254e-03 | -3.42 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Trip Delay (s) | +46.0% | -7.96 | 1.3511e-03 | -6.89 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Mean Queue (veh) | +43.9% | -7.34 | 1.8335e-03 | -6.07 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Throughput (veh/h)‡ | +1.8% | 3.81 | 1.8935e-02 | 0.74 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | CO2 Emissions (g) | +23.5% | -8.24 | 1.1834e-03 | -6.60 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Fairness Index (s) | +50.3% | -2.08 | 1.0570e-01 | -1.77 | Not significant |
| S1: Low Flow (~600 veh/h) | Phase Switch Count | -48.9% | 34.52 | 4.2036e-06 | 21.83 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Effective Green Ratio | -5.9% | -34.52 | 4.2036e-06 | -21.83 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Avg Waiting Time (s) | +47.2% | -12.82 | 2.1358e-04 | -9.68 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | In-Network Avg Wait (s) | +38.8% | -15.42 | 1.0314e-04 | -9.68 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Trip Delay (s) | +43.0% | -13.63 | 1.6778e-04 | -10.05 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Mean Queue (veh) | +33.9% | -7.64 | 1.5765e-03 | -5.66 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Throughput (veh/h)‡ | +0.8% | 3.06 | 3.7841e-02 | 0.21 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | CO2 Emissions (g) | +20.8% | -9.83 | 6.0097e-04 | -5.15 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Fairness Index (s) | +6.4% | -0.30 | 7.7859e-01 | -0.18 | Not significant |
| S2: Medium Flow (~1,400 veh/h) | Phase Switch Count | -52.8% | N/A (const) | N/A | N/A | Deterministic diff |
| S2: Medium Flow (~1,400 veh/h) | Effective Green Ratio | -6.4% | N/A (const) | N/A | N/A | Deterministic diff |
| S3: Peak Congested (~2,400 veh/h) | Avg Waiting Time (s) | +39.7% | -19.41 | 4.1569e-05 | -9.36 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | In-Network Avg Wait (s) | +32.9% | -19.29 | 4.2587e-05 | -10.47 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Trip Delay (s) | +35.9% | -24.31 | 1.6996e-05 | -11.02 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Mean Queue (veh) | +26.7% | -12.36 | 2.4621e-04 | -7.39 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Throughput (veh/h)‡ | +0.6% | 1.53 | 1.9983e-01 | 0.12 | Not significant |
| S3: Peak Congested (~2,400 veh/h) | CO2 Emissions (g) | +17.6% | -13.80 | 1.5966e-04 | -5.32 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Fairness Index (s) | -61.1% | 2.09 | 1.0448e-01 | 1.64 | Not significant |
| S3: Peak Congested (~2,400 veh/h) | Phase Switch Count | -52.8% | N/A (const) | N/A | N/A | Deterministic diff |
| S3: Peak Congested (~2,400 veh/h) | Effective Green Ratio | -6.4% | N/A (const) | N/A | N/A | Deterministic diff |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Avg Waiting Time (s) | +48.7% | -37.43 | 3.0414e-06 | -18.65 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | In-Network Avg Wait (s) | +38.5% | -13.94 | 1.5350e-04 | -10.86 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Trip Delay (s) | +43.2% | -34.87 | 4.0339e-06 | -22.03 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Mean Queue (veh) | +33.3% | -26.21 | 1.2590e-05 | -7.64 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Throughput (veh/h)‡ | +0.1% | 0.14 | 8.9207e-01 | 0.04 | Not significant |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | CO2 Emissions (g) | +21.5% | -28.70 | 8.7773e-06 | -7.50 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Fairness Index (s) | -316.0% | 10.82 | 4.1436e-04 | 6.26 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Phase Switch Count | -52.8% | N/A (const) | N/A | N/A | Deterministic diff |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Effective Green Ratio | -6.4% | N/A (const) | N/A | N/A | Deterministic diff |
| S5: Wave Burst (800->3,000 veh/h) | Avg Waiting Time (s) | +46.8% | -14.45 | 1.3317e-04 | -10.68 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | In-Network Avg Wait (s) | +39.2% | -25.51 | 1.4021e-05 | -9.38 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Trip Delay (s) | +40.6% | -21.22 | 2.9162e-05 | -15.10 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Mean Queue (veh) | +36.7% | -13.12 | 1.9487e-04 | -4.04 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Throughput (veh/h)‡ | +1.1% | 11.22 | 3.5874e-04 | 0.15 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | CO2 Emissions (g) | +20.3% | -7.51 | 1.6856e-03 | -2.43 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Fairness Index (s) | -10.2% | 0.86 | 4.3748e-01 | 0.35 | Not significant |
| S5: Wave Burst (800->3,000 veh/h) | Phase Switch Count | -48.9% | 15.09 | 1.1235e-04 | 9.54 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Effective Green Ratio | -5.9% | -15.09 | 1.1235e-04 | -9.54 | **Significant (p < 0.05)** |

### B. Max-Pressure vs Fixed-Time

| Kịch Bản | Chỉ Số | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Ý Nghĩa ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1: Low Flow (~600 veh/h) | Avg Waiting Time (s) | +54.8% | -10.14 | 5.3208e-04 | -8.78 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | In-Network Avg Wait (s) | +43.8% | -5.60 | 5.0071e-03 | -4.24 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Trip Delay (s) | +46.7% | -10.05 | 5.5167e-04 | -8.60 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Mean Queue (veh) | +43.3% | -8.89 | 8.8590e-04 | -7.00 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Throughput (veh/h)‡ | +1.3% | 3.65 | 2.1743e-02 | 0.55 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | CO2 Emissions (g) | +23.7% | -10.32 | 4.9800e-04 | -7.50 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Fairness Index (s) | -78.8% | 6.52 | 2.8618e-03 | 3.56 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Phase Switch Count | -51.1% | 75.12 | 1.8822e-07 | 47.51 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Effective Green Ratio | -6.2% | -75.12 | 1.8822e-07 | -47.51 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Avg Waiting Time (s) | +43.6% | -13.30 | 1.8453e-04 | -8.93 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | In-Network Avg Wait (s) | +34.2% | -12.39 | 2.4415e-04 | -5.74 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Trip Delay (s) | +39.0% | -16.41 | 8.0806e-05 | -8.79 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Mean Queue (veh) | +29.1% | -9.82 | 6.0407e-04 | -4.35 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Throughput (veh/h)‡ | +0.6% | 1.62 | 1.8015e-01 | 0.15 | Not significant |
| S2: Medium Flow (~1,400 veh/h) | CO2 Emissions (g) | +19.2% | -12.25 | 2.5468e-04 | -3.72 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Fairness Index (s) | -35.0% | 2.36 | 7.7891e-02 | 0.85 | Not significant |
| S2: Medium Flow (~1,400 veh/h) | Phase Switch Count | -52.8% | N/A (const) | N/A | N/A | Deterministic diff |
| S2: Medium Flow (~1,400 veh/h) | Effective Green Ratio | -6.4% | N/A (const) | N/A | N/A | Deterministic diff |
| S3: Peak Congested (~2,400 veh/h) | Avg Waiting Time (s) | +41.3% | -17.10 | 6.8663e-05 | -9.66 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | In-Network Avg Wait (s) | +35.1% | -13.26 | 1.8712e-04 | -9.02 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Trip Delay (s) | +37.5% | -20.21 | 3.5358e-05 | -11.72 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Mean Queue (veh) | +27.2% | -9.91 | 5.8125e-04 | -6.61 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Throughput (veh/h)‡ | +0.6% | 1.80 | 1.4566e-01 | 0.11 | Not significant |
| S3: Peak Congested (~2,400 veh/h) | CO2 Emissions (g) | +18.3% | -16.29 | 8.3114e-05 | -5.38 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Fairness Index (s) | -67.3% | 1.90 | 1.3077e-01 | 1.36 | Not significant |
| S3: Peak Congested (~2,400 veh/h) | Phase Switch Count | -52.8% | N/A (const) | N/A | N/A | Deterministic diff |
| S3: Peak Congested (~2,400 veh/h) | Effective Green Ratio | -6.4% | N/A (const) | N/A | N/A | Deterministic diff |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Avg Waiting Time (s) | +50.4% | -35.20 | 3.8894e-06 | -18.93 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | In-Network Avg Wait (s) | +30.7% | -7.93 | 1.3675e-03 | -5.03 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Trip Delay (s) | +42.9% | -29.31 | 8.0621e-06 | -20.11 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Mean Queue (veh) | +35.0% | -21.86 | 2.5918e-05 | -7.47 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Throughput (veh/h)‡ | +0.7% | 2.88 | 4.4909e-02 | 0.38 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | CO2 Emissions (g) | +23.2% | -33.53 | 4.7189e-06 | -8.05 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Fairness Index (s) | -424.9% | 13.38 | 1.8044e-04 | 6.45 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Phase Switch Count | -52.8% | N/A (const) | N/A | N/A | Deterministic diff |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Effective Green Ratio | -6.4% | N/A (const) | N/A | N/A | Deterministic diff |
| S5: Wave Burst (800->3,000 veh/h) | Avg Waiting Time (s) | +47.3% | -23.55 | 1.9277e-05 | -12.55 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | In-Network Avg Wait (s) | +36.8% | -16.82 | 7.3226e-05 | -6.48 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Trip Delay (s) | +41.2% | -47.71 | 1.1546e-06 | -14.97 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Mean Queue (veh) | +36.7% | -12.06 | 2.7146e-04 | -4.17 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Throughput (veh/h)‡ | +1.1% | 7.20 | 1.9691e-03 | 0.15 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | CO2 Emissions (g) | +20.5% | -10.80 | 4.1625e-04 | -2.37 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Fairness Index (s) | -47.8% | 1.60 | 1.8559e-01 | 0.91 | Not significant |
| S5: Wave Burst (800->3,000 veh/h) | Phase Switch Count | -52.8% | N/A (const) | N/A | N/A | Deterministic diff |
| S5: Wave Burst (800->3,000 veh/h) | Effective Green Ratio | -6.4% | N/A (const) | N/A | N/A | Deterministic diff |

### C. Q-Learning vs Fixed-Time

| Kịch Bản | Chỉ Số | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Ý Nghĩa ($p < 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| S1: Low Flow (~600 veh/h) | Avg Waiting Time (s) | +33.6% | -5.25 | 6.2947e-03 | -3.91 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | In-Network Avg Wait (s) | -3.4% | 0.21 | 8.4241e-01 | 0.15 | Not significant |
| S1: Low Flow (~600 veh/h) | Trip Delay (s) | +28.8% | -4.98 | 7.5941e-03 | -3.46 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Mean Queue (veh) | +16.1% | -2.64 | 5.7840e-02 | -1.93 | Not significant |
| S1: Low Flow (~600 veh/h) | Throughput (veh/h)‡ | +0.4% | 0.34 | 7.4887e-01 | 0.15 | Not significant |
| S1: Low Flow (~600 veh/h) | CO2 Emissions (g) | +15.0% | -6.95 | 2.2488e-03 | -4.93 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Fairness Index (s) | -87.0% | 1.77 | 1.5096e-01 | 1.28 | Not significant |
| S1: Low Flow (~600 veh/h) | Phase Switch Count | -36.7% | 8.28 | 1.1600e-03 | 5.24 | **Significant (p < 0.05)** |
| S1: Low Flow (~600 veh/h) | Effective Green Ratio | -4.4% | -8.28 | 1.1600e-03 | -5.24 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Avg Waiting Time (s) | +39.0% | -16.61 | 7.6933e-05 | -9.09 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | In-Network Avg Wait (s) | +14.6% | -2.18 | 9.5017e-02 | -1.28 | Not significant |
| S2: Medium Flow (~1,400 veh/h) | Trip Delay (s) | +34.4% | -19.54 | 4.0423e-05 | -7.71 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Mean Queue (veh) | +21.6% | -6.49 | 2.9147e-03 | -3.12 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Throughput (veh/h)‡ | +0.7% | 1.38 | 2.4027e-01 | 0.17 | Not significant |
| S2: Medium Flow (~1,400 veh/h) | CO2 Emissions (g) | +17.5% | -14.40 | 1.3524e-04 | -3.57 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Fairness Index (s) | -78.5% | 2.58 | 6.1165e-02 | 1.85 | Not significant |
| S2: Medium Flow (~1,400 veh/h) | Phase Switch Count | -43.3% | 15.92 | 9.0962e-05 | 10.07 | **Significant (p < 0.05)** |
| S2: Medium Flow (~1,400 veh/h) | Effective Green Ratio | -5.2% | -15.92 | 9.0962e-05 | -10.07 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Avg Waiting Time (s) | +36.2% | -15.20 | 1.0924e-04 | -7.78 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | In-Network Avg Wait (s) | +19.2% | -6.95 | 2.2485e-03 | -5.02 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Trip Delay (s) | +33.2% | -18.26 | 5.2887e-05 | -9.32 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Mean Queue (veh) | +20.3% | -8.48 | 1.0616e-03 | -3.79 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Throughput (veh/h)‡ | +0.4% | 0.61 | 5.7339e-01 | 0.07 | Not significant |
| S3: Peak Congested (~2,400 veh/h) | CO2 Emissions (g) | +16.3% | -19.10 | 4.4246e-05 | -4.18 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Fairness Index (s) | -64.2% | 2.74 | 5.1757e-02 | 1.65 | Not significant |
| S3: Peak Congested (~2,400 veh/h) | Phase Switch Count | -50.6% | 91.00 | 8.7425e-08 | 57.55 | **Significant (p < 0.05)** |
| S3: Peak Congested (~2,400 veh/h) | Effective Green Ratio | -6.1% | -91.00 | 8.7425e-08 | -57.55 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Avg Waiting Time (s) | +42.8% | -16.29 | 8.3039e-05 | -11.17 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | In-Network Avg Wait (s) | +26.3% | -5.92 | 4.0855e-03 | -3.75 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Trip Delay (s) | +38.1% | -19.44 | 4.1273e-05 | -13.84 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Mean Queue (veh) | +23.8% | -7.98 | 1.3389e-03 | -4.89 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Throughput (veh/h)‡ | +0.3% | 0.35 | 7.4292e-01 | 0.12 | Not significant |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | CO2 Emissions (g) | +19.3% | -11.84 | 2.9137e-04 | -7.59 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Fairness Index (s) | -305.9% | 8.02 | 1.3138e-03 | 4.51 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Phase Switch Count | -51.7% | 75.93 | 1.8026e-07 | 48.02 | **Significant (p < 0.05)** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Effective Green Ratio | -6.3% | -75.93 | 1.8026e-07 | -48.02 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Avg Waiting Time (s) | +36.8% | -8.35 | 1.1271e-03 | -5.96 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | In-Network Avg Wait (s) | +17.1% | -3.70 | 2.0871e-02 | -2.35 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Trip Delay (s) | +32.9% | -9.45 | 7.0004e-04 | -7.72 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Mean Queue (veh) | +24.5% | -4.80 | 8.6271e-03 | -2.39 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Throughput (veh/h)‡ | +0.9% | 3.72 | 2.0476e-02 | 0.12 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | CO2 Emissions (g) | +16.2% | -5.50 | 5.3409e-03 | -1.82 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Fairness Index (s) | -68.1% | 3.39 | 2.7653e-02 | 1.73 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Phase Switch Count | -43.9% | 32.25 | 5.5102e-06 | 20.40 | **Significant (p < 0.05)** |
| S5: Wave Burst (800->3,000 veh/h) | Effective Green Ratio | -5.3% | -32.25 | 5.5102e-06 | -20.40 | **Significant (p < 0.05)** |

---

## 3. Khoảng Tin Cậy 95% Confidence Intervals (CI 95%)

### A. Thời Gian Chờ Trung Bình (Average Waiting Time - s)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (~600 veh/h) | 26.61 ± 2.27 | 12.03 ± 1.83 | 17.67 ± 3.31 | **12.00 ± 2.57** |
| S2: Medium Flow (~1,400 veh/h) | 27.74 ± 1.52 | 15.65 ± 1.83 | 16.92 ± 1.43 | **14.65 ± 1.82** |
| S3: Peak Congested (~2,400 veh/h) | 27.89 ± 1.90 | **16.38 ± 0.88** | 17.79 ± 1.26 | 16.82 ± 0.84 |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | 26.41 ± 0.67 | **13.10 ± 1.04** | 15.12 ± 1.64 | 13.55 ± 1.01 |
| S5: Wave Burst (800->3,000 veh/h) | 28.55 ± 1.69 | **15.05 ± 0.85** | 18.06 ± 2.59 | 15.18 ± 1.41 |

### B. In-Network Average Waiting Time (In-Network Wait - s)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (~600 veh/h) | 18.87 ± 0.94 | **10.61 ± 3.29** | 19.51 ± 7.62 | 11.71 ± 3.55 |
| S2: Medium Flow (~1,400 veh/h) | 19.07 ± 0.99 | 12.55 ± 1.73 | 16.28 ± 3.69 | **11.67 ± 0.91** |
| S3: Peak Congested (~2,400 veh/h) | 18.26 ± 0.44 | **11.86 ± 1.17** | 14.75 ± 1.14 | 12.25 ± 0.91 |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | 17.99 ± 0.43 | 12.46 ± 1.88 | 13.25 ± 2.17 | **11.06 ± 1.03** |
| S5: Wave Burst (800->3,000 veh/h) | 18.89 ± 0.91 | 11.93 ± 1.65 | 15.66 ± 2.23 | **11.48 ± 1.05** |

### C. Tổng Lượng Phát Thải CO2 (Total CO2 Emissions - kg)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (~600 veh/h) | 18.00 ± 0.50 | **13.74 ± 0.86** | 15.30 ± 0.82 | 13.78 ± 1.01 |
| S2: Medium Flow (~1,400 veh/h) | 43.34 ± 2.43 | 35.03 ± 3.08 | 35.77 ± 2.83 | **34.33 ± 1.88** |
| S3: Peak Congested (~2,400 veh/h) | 77.56 ± 3.46 | **63.40 ± 3.07** | 64.91 ± 4.04 | 63.90 ± 2.89 |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | 62.24 ± 2.13 | **47.79 ± 2.32** | 50.21 ± 1.79 | 48.87 ± 2.29 |
| S5: Wave Burst (800->3,000 veh/h) | 43.18 ± 5.62 | **34.32 ± 3.39** | 36.21 ± 3.67 | 34.43 ± 2.88 |

### D. Effective Green Ratio (Tỷ Lệ Thời Gian Xanh Hiệu Dụng)

| Kịch Bản | Fixed-Time (CI 95%) | Max-Pressure (CI 95%) | Q-Learning (CI 95%) | DQN (CI 95%) |
| :--- | :---: | :---: | :---: | :---: |
| S1: Low Flow (~600 veh/h) | **0.892 ± 0.000** | 0.837 ± 0.002 | 0.852 ± 0.013 | 0.839 ± 0.004 |
| S2: Medium Flow (~1,400 veh/h) | **0.892 ± 0.000** | 0.835 ± 0.000 | 0.845 ± 0.008 | 0.835 ± 0.000 |
| S3: Peak Congested (~2,400 veh/h) | **0.892 ± 0.000** | 0.835 ± 0.000 | 0.837 ± 0.002 | 0.835 ± 0.000 |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | **0.892 ± 0.000** | 0.835 ± 0.000 | 0.836 ± 0.002 | 0.835 ± 0.000 |
| S5: Wave Burst (800->3,000 veh/h) | **0.892 ± 0.000** | 0.835 ± 0.000 | 0.845 ± 0.004 | 0.839 ± 0.010 |