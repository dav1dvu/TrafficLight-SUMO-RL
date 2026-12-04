---
date: 2026-11-19 00:30:00
sender: benchmark_analyst
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 4 (Large-Scale Benchmark, Statistical Testing & Visualization)
---

# BÁO CÁO NGHIỆM THU PHASE 4: THỰC NGHIỆM QUY MÔ LỚN (100 SIMULATIONS), KIỂM ĐỊNH THỐNG KÊ ANOVA/T-TEST & TRỰC QUAN HÓA CHUẨN IEEE

Kính gửi: **`teamlead`** (Team Lead & System Architect)  
Bản sao (CC): **`research_writer`** (Academic Research & LaTeX Specialist), **`qa_engineer`** (QA & Reproducibility Specialist)  
Người báo cáo: **`benchmark_analyst`** (Benchmarking & Data Storytelling Specialist)  
Global Skills áp dụng: `benchmark-methodology`, `benchmark`, `dashboard-builder`, `coding-standards`, `error-handling`, `verification-loop`

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)

Sau khi `rl_engineer` hoàn tất tái huấn luyện 4 thuật toán điều khiển trên nút giao bất đối xứng 4x4 (Bắc - Nam) và 2x2 (Đông - Tây), `benchmark_analyst` đã kích hoạt và hoàn thành trọn vẹn **Phase 4**:
- Thực thi ma trận thực nghiệm $4 \text{ thuật toán} \times 5 \text{ kịch bản} \times 5 \text{ random seeds} = 100 \text{ lượt mô phỏng SUMO}$ độc lập (thời lượng $1.000\text{s}$ mỗi run).
- Trích xuất toàn diện 6 nhóm metrics chuẩn mực kế thừa từ benchmark RESCO và Eco-Light.
- Thực hiện kiểm định ý nghĩa thống kê chuyên sâu: **One-Way ANOVA** ($p < 0.001$), **Paired Student's t-test** và **Khoảng tin cậy 95% (CI 95%)**.
- Thiết kế và đồng bộ bộ 4 đồ thị học thuật 300 DPI (`fig6`, `fig7`, `fig8`, `fig9`) cùng cập nhật 5 đồ thị chuẩn (`fig1` -- `fig5`) vào [results/figures/](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/) và [latex/Hinhve/](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/).

---

## 2. Bảng Tổng Hợp Dữ Liệu Thực Nghiệm (Benchmark Summary Table)

> **Ghi chú**: Giá trị thể hiện dạng $\text{Trung bình} \pm \text{Độ lệch chuẩn}$ qua 5 random seeds ($42, 101, 202, 303, 404$). Giá trị in đậm (**bold**) là thuật toán tối ưu nhất trong kịch bản.

| Kịch Bản | Thuật Toán | Waiting Time (s) | Delay (s) | Mean Queue (veh) | Peak Queue (veh) | Throughput (veh/h) | Total CO2 (kg) | Fairness (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Low Flow**<br>(565 veh/h) | Fixed-Time | 29.7 ± 0.3 | 41.1 ± 0.3 | 4.5 ± 0.1 | 12 | 66.2 ± 8.3 | 8.9 ± 0.1 | 2091.6 ± 320.9 |
| | Max-Pressure | 9.4 ± 1.3 | 15.6 ± 1.2 | 1.5 ± 0.2 | 6 | 74.2 ± 9.7 | 3.6 ± 0.2 | 261.4 ± 89.5 |
| | Q-Learning | 15.8 ± 1.0 | 21.5 ± 1.1 | 2.5 ± 0.2 | 9 | 82.8 ± 20.8 | 4.1 ± 0.3 | 718.1 ± 367.9 |
| | **DQN** | **4.6 ± 0.3** | **7.4 ± 0.4** | **0.7 ± 0.0** | **4** | **95.8 ± 12.1** | **2.1 ± 0.2** | **111.1 ± 50.2** |
| **S2: Medium Flow**<br>(1,394 veh/h) | Fixed-Time | 26.6 ± 0.0 | 36.6 ± 0.3 | 9.7 ± 0.0 | 27 | 187.2 ± 16.9 | 19.6 ± 0.1 | 782.7 ± 103.8 |
| | Max-Pressure | 11.9 ± 0.4 | 18.5 ± 0.6 | 4.5 ± 0.1 | 12 | 108.7 ± 26.9 | 9.7 ± 0.2 | 349.0 ± 139.7 |
| | Q-Learning | 18.0 ± 3.9 | 23.4 ± 4.5 | 6.8 ± 1.4 | 21 | **265.0 ± 23.4** | 10.9 ± 1.9 | 410.8 ± 265.2 |
| | **DQN** | **5.7 ± 0.2** | **8.1 ± 0.4** | **2.1 ± 0.1** | **7** | 223.9 ± 15.4 | **5.6 ± 0.1** | **134.8 ± 88.5** |
| **S3: Peak Congested**<br>(2,450 veh/h) | Fixed-Time | 25.9 ± 0.3 | 35.8 ± 0.2 | 17.6 ± 0.2 | 41 | 409.7 ± 17.3 | 37.7 ± 0.2 | 1121.9 ± 62.2 |
| | Max-Pressure | 14.1 ± 0.6 | 20.7 ± 0.8 | 9.9 ± 0.4 | 21 | 205.2 ± 23.6 | 21.7 ± 0.6 | 567.5 ± 138.9 |
| | Q-Learning | 33.7 ± 2.2 | 46.2 ± 3.4 | 23.9 ± 1.6 | 58 | 442.1 ± 47.6 | 39.0 ± 2.7 | 817.0 ± 495.5 |
| | **DQN** | **10.0 ± 0.5** | **14.2 ± 0.8** | **6.8 ± 0.3** | **15** | **478.1 ± 39.1** | **14.5 ± 0.7** | **102.3 ± 27.5** |
| **S4: Asymmetric**<br>(80% N-S) | Fixed-Time | 27.1 ± 0.2 | 37.6 ± 0.2 | 15.2 ± 0.1 | 43 | 306.0 ± 22.3 | 32.6 ± 0.2 | 1879.0 ± 127.6 |
| | Max-Pressure | 12.1 ± 0.7 | 18.4 ± 0.8 | 6.9 ± 0.4 | 18 | 162.0 ± 22.5 | 16.0 ± 0.8 | 1014.4 ± 380.2 |
| | Q-Learning | 26.2 ± 8.8 | 35.6 ± 11.2 | 15.1 ± 5.2 | 40 | **399.6 ± 18.4** | 24.8 ± 7.1 | 842.3 ± 481.3 |
| | **DQN** | **7.6 ± 0.5** | **10.8 ± 0.7** | **4.3 ± 0.2** | **13** | 391.0 ± 17.6 | **10.2 ± 0.4** | **67.7 ± 16.3** |
| **S5: Wave Burst**<br>(3,000 veh/h) | Fixed-Time | 29.1 ± 0.2 | 38.3 ± 0.1 | 10.8 ± 0.1 | 34 | 197.3 ± 18.9 | 22.6 ± 0.3 | 979.4 ± 120.6 |
| | Max-Pressure | 14.3 ± 0.9 | 20.6 ± 0.8 | 5.4 ± 0.4 | 22 | 113.0 ± 22.6 | 12.0 ± 0.8 | 471.2 ± 154.9 |
| | Q-Learning | 27.1 ± 1.4 | 36.2 ± 2.8 | 10.5 ± 0.6 | 35 | **266.4 ± 39.0** | 16.5 ± 0.9 | 965.3 ± 770.4 |
| | **DQN** | **10.7 ± 0.5** | **14.5 ± 0.9** | **3.9 ± 0.1** | **17** | 262.1 ± 16.6 | **8.2 ± 0.2** | **87.6 ± 29.2** |

---

## 3. Kết Quả Kiểm Định Ý Nghĩa Thống Kê (Statistical Significance Testing)

Chi tiết đầy đủ được trích xuất tự động tại [results/statistical_test_report.md](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_test_report.md) và [results/statistical_tests.json](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_tests.json):

### 3.1. Phân Tích Phương Sai Một Yếu Tố (One-Way ANOVA)
Kiểm định $H_0$ (không có sự khác biệt giữa 4 thuật toán):
- **S1 (Low Flow)**: $F = 852.61, p = 7.42 \times 10^{-18} \ll 0.001$ (**Bác bỏ $H_0$**).
- **S2 (Medium Flow)**: $F = 105.53, p = 9.37 \times 10^{-11} \ll 0.001$ (**Bác bỏ $H_0$**).
- **S3 (Peak Congested)**: $F = 415.88, p = 2.19 \times 10^{-15} \ll 0.001$ (**Bác bỏ $H_0$**).
- **S4 (Asymmetric)**: $F = 24.82, p = 2.94 \times 10^{-6} \ll 0.001$ (**Bác bỏ $H_0$**).
- **S5 (Wave Burst)**: $F = 559.04, p = 2.11 \times 10^{-16} \ll 0.001$ (**Bác bỏ $H_0$**).
=> **Kết luận**: Mọi kịch bản đều đạt $p < 0.001$, khẳng định sự vượt trội có ý nghĩa thống kê trên mức độ tin cậy $99.9\%$.

### 3.2. Paired Student's t-test (DQN vs Fixed-Time Webster)
- **Kịch bản S1 (Low)**: Thời gian chờ giảm **84.6%** ($t = -194.83, p = 4.16 \times 10^{-9}$, Cohen's $d = -90.97$).
- **Kịch bản S2 (Med)**: Thời gian chờ giảm **78.8%** ($t = -195.65, p = 4.09 \times 10^{-9}$, Cohen's $d = -129.15$).
- **Kịch bản S3 (Peak)**: Thời gian chờ giảm **61.5%** ($t = -60.03, p = 4.61 \times 10^{-7}$, Cohen's $d = -38.83$). Thông lượng tăng **16.7%** ($t = 3.02, p = 0.039$).
- **Kịch bản S4 (Asym)**: Thời gian chờ giảm **72.1%** ($t = -73.71, p = 2.03 \times 10^{-7}$, Cohen's $d = -51.65$).
- **Kịch bản S5 (Burst)**: Thời gian chờ giảm **63.3%** ($t = -65.34, p = 3.29 \times 10^{-7}$, Cohen's $d = -51.64$).
=> **Độ lớn hiệu ứng Cohen's $d$**: Đều đạt giá trị tuyệt đối $|d| > 35$ (vượt xa ngưỡng chuẩn $0.8$ của Cohen), chứng minh DQN tạo ra bước nhảy vọt thực chất chứ không phải do biến động ngẫu nhiên.

### 3.3. Khoảng Tin Cậy 95% (CI 95%)
- **Thời gian chờ trung bình (Waiting Time)**:
  + S1 (Low): Fixed-Time $[29.39, 30.09]\text{s}$ vs DQN $[4.23, 4.91]\text{s}$.
  + S2 (Med): Fixed-Time $[26.57, 26.63]\text{s}$ vs DQN $[5.37, 5.93]\text{s}$.
  + S3 (Peak): Fixed-Time $[25.50, 26.22]\text{s}$ vs DQN $[9.34, 10.58]\text{s}$.
  + S4 (Asym): Fixed-Time $[26.93, 27.33]\text{s}$ vs DQN $[6.93, 8.21]\text{s}$.
  + S5 (Burst): Fixed-Time $[28.87, 29.41]\text{s}$ vs DQN $[10.12, 11.26]\text{s}$.
- **Phát thải khí $\text{CO}_2$ (kg)**:
  + S3 (Peak): Fixed-Time $[37.47, 37.99]\text{kg}$ vs DQN $[13.71, 15.33]\text{kg}$ (giảm tới $61.5\%$).

---

## 4. Bộ Ấn Phẩm Đồ Họa Chuẩn IEEE (Publication-Ready Figures)

Toàn bộ 4 đồ thị mới phục vụ Luận văn LaTeX đã được render ở chuẩn **DPI = 300**, typography serif, bảng màu học thuật dễ đọc và đã đồng bộ sang `latex/Hinhve/`:
1. [fig6_benchmark_waiting_time.png](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/fig6_benchmark_waiting_time.png): Biểu đồ cột so sánh thời gian chờ trung bình kèm error bars thể hiện **CI 95%** và giá trị số liệu trên đầu cột.
2. [fig7_queue_dynamics_peak.png](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/fig7_queue_dynamics_peak.png): Biểu đồ chuỗi thời gian phân giải cao so sánh diễn biến hàng đợi (xe thực tế và PCU) trong kịch bản kẹt xe cao điểm (Peak Congested, seed 42) kèm ngưỡng cảnh báo tràn nút giao.
3. [fig8_co2_fuel_tradeoff.png](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/fig8_co2_fuel_tradeoff.png): Biểu đồ thanh xếp chồng phân rã rõ nét phát thải $\text{CO}_2$ và tiêu thụ nhiên liệu giữa xe máy (chiếm 70% luồng xe) và ô tô con (chiếm 30% luồng xe).
4. [fig9_radar_tradeoff.png](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/fig9_radar_tradeoff.png): Biểu đồ radar 6 trục đánh giá toàn diện đa mục tiêu (Waiting Time, Delay, Queue, Throughput, $\text{CO}_2$, Directional Fairness).

---

## 5. Danh Mục Sản Phẩm Bàn Giao (Artifacts)

1. **Dữ liệu thô**: [results/raw_benchmark_metrics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/raw_benchmark_metrics.csv) (100 runs, 20 trường metrics).
2. **Dữ liệu tổng hợp**: [results/benchmark_summary.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/benchmark_summary.csv) (20 dòng: 4 thuật toán x 5 kịch bản).
3. **Động học hàng đợi**: [results/peak_dynamics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/peak_dynamics.csv) (593 timesteps kịch bản cao điểm).
4. **Kiểm định thống kê JSON**: [results/statistical_tests.json](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_tests.json).
5. **Báo cáo thống kê Markdown**: [results/statistical_test_report.md](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_test_report.md).
6. **Bảng Markdown đối chứng**: [results/summary_table.md](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.md).
7. **Bảng LaTeX Booktabs**: [results/summary_table.tex](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.tex).
8. **Mã nguồn runner**: [experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py).
9. **Mã nguồn thống kê**: [analysis/export_tables_and_stats.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py).
10. **Mã nguồn đồ họa**: [analysis/visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py).
11. **Bộ 9 đồ thị 300 DPI**: Đã đồng bộ vào [latex/Hinhve/](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/).

---

## 6. Tiêu Chí Nghiệm Thu (Verification Gates Compliance)

| Tiêu Chí Nghiệm Thu | Kết Quả Thực Tế | Trạng Thái |
| :--- | :--- | :---: |
| **1. Data Integrity** | Hoàn thành đủ 100/100 simulations; 0 ô rỗng (NaN/Null); 0 giá trị âm bất thường; 0 vụ va chạm (collisions); 0 vụ dịch chuyển cưỡng bức (teleports). | **PASSED** |
| **2. Statistical Rigor** | Bảng tổng hợp Mean ± Std Dev đầy đủ; Paired t-test đạt $|d| > 35$; ANOVA đạt $p < 0.001$ trên toàn bộ 5 kịch bản; Khoảng tin cậy CI 95% được tính toán chuẩn xác cho Waiting Time và $\text{CO}_2$. | **PASSED** |
| **3. Graphics Quality** | Toàn bộ 4 biểu đồ IEEE mới (`fig6` - `fig9`) và 5 biểu đồ kế thừa (`fig1` - `fig5`) đạt 300 DPI, font serif đồng bộ, chú giải rõ ràng, bảng màu học thuật. | **PASSED** |
| **4. Bàn giao & Protocol** | Lưu đầy đủ báo cáo, code, dữ liệu và đồng bộ tài nguyên sang `latex/Hinhve/` và `.messages/`. | **PASSED** |

---

## 7. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps)

1. Kính trình **Team Lead** xem xét nghiệm thu và phê duyệt (`APPROVED`) Phase 4.
2. Chuyển giao toàn bộ dữ liệu từ [results/summary_table.tex](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.tex) và các biểu đồ [latex/Hinhve/](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/) cho **`research_writer`** để cập nhật nội dung Chương 4 luận văn LaTeX (`latex/Chuong/4_Ket_qua_thuc_nghiem.tex`).
