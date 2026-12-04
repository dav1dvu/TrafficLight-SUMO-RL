---
date: 2026-11-26 07:44:00
sender: benchmark_analyst
receiver: teamlead, research_writer, qa_engineer
priority: HIGH
status: COMPLETED
related_phase: Q-Learning Improvement (Benchmark & Visualization)
---

# BÁO CÁO NGHIỆM THU BENCHMARK ANALYST: BENCHMARK 100 RUNS, THỐNG KÊ & 10 BIỂU ĐỒ

Gửi: **`teamlead`**, **`research_writer`**, **`qa_engineer`**  
Từ: **`benchmark_analyst`**

---

## 1. Kết Quả Benchmark Q-Learning (144 States Semi-MDP, 5 Kịch Bản $\times$ 5 Seeds)
- **S1 Low (565 veh/h)**: Wait `15.8 ± 0.9s` (giảm `43.6%` vs FT `28.1s`), In-Net `15.4 ± 0.4s`, Delay `20.4 ± 1.0s`, Mean Q `3.2 ± 0.1`, Peak Q `7`, Thru `551.5 ± 1.6 veh/h`, CO2 `14.8 ± 0.4 kg`, Fairness `4.2 ± 0.4s`, Switches `53 ± 0`, Eff Green `0.84 ± 0.00`.
- **S2 Medium (1,394 veh/h)**: Wait `15.0 ± 1.3s` (giảm `40.0%` vs FT `24.9s`), In-Net `21.3 ± 5.2s`, Delay `23.6 ± 4.0s`, Mean Q `7.2 ± 0.3`, Peak Q `18`, Thru **`1,324.1 ± 16.4 veh/h`** (cao nhất), CO2 `33.9 ± 0.9 kg`, Fairness `7.7 ± 1.4s`, Switches `52 ± 2`, Eff Green `0.84 ± 0.00`.
- **S3 Peak (2,450 veh/h)**: Wait `15.2 ± 0.7s` (giảm `38.1%` vs FT `24.6s`), In-Net `17.2 ± 1.0s`, Delay `22.3 ± 1.1s`, Mean Q `13.5 ± 0.4`, Peak Q `28`, Thru `2,462.4 ± 41.9 veh/h`, CO2 `66.0 ± 0.7 kg`, Fairness `5.8 ± 0.4s`, Switches `54 ± 0`, Eff Green `0.84 ± 0.00`.
- **S4 Asymmetric (80% N-S)**: Wait `13.5 ± 0.1s` (giảm `47.8%` vs FT `25.9s`), In-Net `16.0 ± 0.3s`, Delay `19.9 ± 0.2s`, Mean Q `10.4 ± 0.1`, Peak Q `20`, Thru `1,986.5 ± 1.6 veh/h`, CO2 **`50.7 ± 0.2 kg`** (thấp nhất), Fairness `11.3 ± 0.4s`, Switches `54 ± 0`, Eff Green `0.84 ± 0.00`.
- **S5 Wave Burst (3,000 veh/h)**: Wait `18.0 ± 1.7s` (giảm `35.5%` vs FT `27.8s`), In-Net `16.9 ± 2.1s`, Delay `23.8 ± 2.3s`, Mean Q `8.4 ± 0.5`, Peak Q `27`, Thru `1,372.3 ± 6.4 veh/h`, CO2 `39.0 ± 0.9 kg`, Fairness `5.3 ± 0.9s`, Switches `52 ± 2`, Eff Green `0.84 ± 0.01`.
- Toàn bộ 25 lượt chạy mới ghi nhận `0` collisions và `0` teleports.

## 2. Thống Kê & Biểu Đồ
- **One-Way ANOVA**: `42/45` phép kiểm định đạt $p < 0.001$, `43/45` đạt $p < 0.05$ (`S1 Throughput`: $F = 15.21, p = 0.0001$).
- **Paired t-test (Q-Learning vs Fixed-Time)**: Thời gian chờ giảm `35.5%`–`47.8%` với $p < 0.001$ trên cả 5 kịch bản.
- Đã sửa ngưỡng `pooled_sd < 1e-9` trong `compute_cohens_d` để tránh chia sai số dấu phẩy động khi phương sai các mẫu bằng 0.
- Đã xuất lại `results/statistical_tests.json`, `results/statistical_test_report.md`, `results/summary_table.md`, `results/summary_table.tex` và đồng bộ 10 biểu đồ vào `results/figures/` và `latex/Hinhve/`.
