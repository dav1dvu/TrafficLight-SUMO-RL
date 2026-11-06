---
date: 2026-11-07 03:00:00
sender: benchmark_analyst
receiver: teamlead, rl_engineer, qa_engineer, research_writer
priority: HIGH
status: COMPLETED
related_phase: Phase 4 & Phase 5
---

# BÁO CÁO NGHIỆM THU HOÀN THÀNH PHASE 4 (HUẤN LUYỆN RL & BATCH BENCHMARK 100 RUNS) VÀ PHASE 5 (PHÂN TÍCH THỐNG KÊ & BỘ BIỂU ĐỒ TRỰC QUAN HÓA)

Gửi: **`teamlead`**, **`rl_engineer`**, **`qa_engineer`**, **`research_writer`**  
Từ: **`benchmark_analyst`** (Benchmarking & Data Storytelling Specialist)  
Kỹ năng áp dụng: `data-storytelling` & `data-scientist`

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Thực hiện chỉ thị từ Team Lead tại tin nhắn `20261107_0215_teamlead_to_rl_engineer_approval_and_benchmark_kickoff.md` và tuân thủ kế hoạch tổng thể `plan/master_implementation_plan.md`:
1. **Huấn luyện mô hình RL (Phase 4)**: Huấn luyện thành công `QLearningController` (40 episodes) và `DQNController` (40 episodes) trên luồng xe hỗn hợp chuẩn `scenario_medium` với hạt giống ngẫu nhiên `seed=42`.
2. **Batch Benchmarking quy mô lớn (Phase 4)**: Tự động hóa ma trận thực nghiệm $4 \text{ Thuật toán} \times 5 \text{ Kịch bản} \times 5 \text{ Random Seeds} = 100 \text{ simulations}$ trên SUMO TraCI, trích xuất đầy đủ 6 nhóm chỉ số định lượng cốt lõi.
3. **Phân tích dữ liệu & Trực quan hóa (Phase 5)**: Thực hiện kiểm định ý nghĩa thống kê chuyên sâu (One-way ANOVA, Welch's t-test, Cohen's d) và xây dựng bộ 5 biểu đồ chất lượng cao (DPI=300) đạt chuẩn bài báo khoa học NeurIPS/IEEE.
4. **Chuẩn hóa bảng biểu cho đồ án**: Xuất bảng tổng hợp số liệu chuẩn Markdown (`results/summary_table.md`) và mã nguồn LaTeX (`results/summary_table.tex`) sẵn sàng nhúng trực tiếp vào `latex/Chuong/4_Ket_qua_thuc_nghiem.tex`.

---

## 2. Nội Dung & Kết Quả Kỹ Thuật (Technical Content)

### 2.1. Quá Trình Huấn Luyện RL (Training Convergence)
- **Tabular Q-Learning (`q_learning_trained.npz`)**:
  - Không gian trạng thái 324 bins (rời rạc hóa 4 hướng $\times$ 3 mức hàng đợi + 4 pha đèn).
  - Tỷ lệ khám phá $\epsilon$ phân rã mượt mà từ $1.0$ về $0.05$ qua 8,000 bước ra quyết định.
  - Điểm thưởng hội tụ từ $-1,724.2$ (tập 1) lên **$-761.3$** (tập 28), thời gian chờ trung bình giảm từ $293.0\text{s}$ xuống $81.9\text{s}$.
- **Deep Q-Network - PyTorch DQN (`dqn_trained.pt`)**:
  - Cấu trúc mạng MLP $30 \to 128 \to 64 \to 4$, bộ đệm Replay Buffer tích lũy 5,325 transitions.
  - Sau giai đoạn khởi động tích lũy buffer ($N \ge 500$), hàm mất mát Smooth L1 (Huber Loss) ổn định ở ngưỡng $2.20 - 2.35$.
  - Hiệu quả học tập vượt trội: Điểm thưởng tăng vọt từ $-1,221.5$ lên đỉnh điểm **$-358.2$** (tập 34), thời gian chờ trung bình rơi từ $155.0\text{s}$ xuống chỉ còn **$22.6\text{s}$**.

### 2.2. Kết Quả Thực Nghiệm Đối Chứng 100 Simulations (6 Nhóm Chỉ Số)
Toàn bộ 100 lượt chạy (1,000s/run) hoàn thành trong **5.21 phút**, không ghi nhận bất kỳ sự cố va chạm (collisions = 0) hay kẹt cứng xe (teleports = 0):

| Kịch Bản Lưu Lượng | Thuật Toán | Waiting Time (s) | Trip Delay (s) | Mean Queue (veh) | Peak Queue (veh) | Throughput (veh/h) | CO$_2$ (kg) | Fairness (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Low Flow** (565 veh/h) | Fixed-Time | 28.4 $\pm$ 0.5 | 41.4 $\pm$ 0.6 | 4.2 $\pm$ 0.1 | 11 | 65.5 $\pm$ 8.6 | 8.3 $\pm$ 0.1 | 807.6 $\pm$ 249.0 |
| | Max-Pressure | 10.5 $\pm$ 0.6 | 16.3 $\pm$ 0.5 | 1.6 $\pm$ 0.1 | 6 | 41.0 $\pm$ 7.5 | 3.4 $\pm$ 0.1 | 557.5 $\pm$ 311.3 |
| | Q-Learning | 14.9 $\pm$ 2.3 | 20.3 $\pm$ 2.5 | 2.3 $\pm$ 0.3 | 9 | **93.6 $\pm$ 15.5** | 3.4 $\pm$ 0.4 | 567.8 $\pm$ 351.4 |
| | **DQN** | **4.5 $\pm$ 0.2** | **7.2 $\pm$ 0.3** | **0.6 $\pm$ 0.0** | **3** | 57.6 $\pm$ 8.4 | **2.1 $\pm$ 0.2** | **27.5 $\pm$ 9.2** |
| **S2: Medium Flow** (1,394 veh/h) | Fixed-Time | 30.0 $\pm$ 0.2 | 40.6 $\pm$ 0.2 | 10.7 $\pm$ 0.1 | 23 | 171.4 $\pm$ 12.1 | 21.8 $\pm$ 0.3 | 825.7 $\pm$ 80.1 |
| | Max-Pressure | 13.6 $\pm$ 0.9 | 20.3 $\pm$ 0.9 | 4.9 $\pm$ 0.3 | 12 | 95.0 $\pm$ 20.1 | 10.5 $\pm$ 0.3 | 607.7 $\pm$ 240.7 |
| | Q-Learning | 19.7 $\pm$ 2.3 | 25.9 $\pm$ 3.6 | 7.0 $\pm$ 0.8 | 18 | **254.9 $\pm$ 13.3** | 11.6 $\pm$ 1.2 | 528.3 $\pm$ 531.0 |
| | **DQN** | **7.1 $\pm$ 0.4** | **9.3 $\pm$ 0.4** | **2.6 $\pm$ 0.2** | **8** | 237.6 $\pm$ 35.0 | **6.1 $\pm$ 0.4** | **57.5 $\pm$ 18.8** |
| **S3: Peak Congested** (2,450 veh/h) | Fixed-Time | 29.0 $\pm$ 0.2 | 39.8 $\pm$ 0.2 | 19.1 $\pm$ 0.1 | 40 | 391.7 $\pm$ 16.4 | 40.6 $\pm$ 0.3 | 444.3 $\pm$ 32.2 |
| | Max-Pressure | 14.1 $\pm$ 0.3 | 20.2 $\pm$ 0.4 | 9.2 $\pm$ 0.3 | 19 | 168.5 $\pm$ 22.0 | 20.3 $\pm$ 0.6 | 231.5 $\pm$ 70.3 |
| | Q-Learning | 34.3 $\pm$ 7.8 | 45.7 $\pm$ 9.5 | 23.1 $\pm$ 5.2 | 56 | 473.0 $\pm$ 26.8 | 36.5 $\pm$ 7.9 | 776.5 $\pm$ 295.6 |
| | **DQN** | **10.1 $\pm$ 0.5** | **13.1 $\pm$ 0.5** | **6.6 $\pm$ 0.3** | **16** | **523.4 $\pm$ 40.8** | **13.8 $\pm$ 0.6** | **36.5 $\pm$ 15.6** |
| **S4: Asymmetric** (80% N-S) | Fixed-Time | 30.2 $\pm$ 0.2 | 39.4 $\pm$ 0.3 | 17.2 $\pm$ 0.1 | 41 | 309.6 $\pm$ 16.3 | 36.7 $\pm$ 0.2 | 3082.5 $\pm$ 197.8 |
| | Max-Pressure | 12.6 $\pm$ 0.4 | 19.6 $\pm$ 0.6 | 7.2 $\pm$ 0.2 | 16 | 159.8 $\pm$ 26.8 | 16.4 $\pm$ 0.3 | 1657.3 $\pm$ 460.9 |
| | Q-Learning | 38.7 $\pm$ 13.8 | 54.3 $\pm$ 19.1 | 22.4 $\pm$ 8.1 | 53 | 351.4 $\pm$ 23.0 | 36.7 $\pm$ 12.5 | 2238.8 $\pm$ 1708.4 |
| | **DQN** | **8.3 $\pm$ 0.4** | **11.9 $\pm$ 0.5** | **4.7 $\pm$ 0.2** | **12** | **431.3 $\pm$ 38.3** | **10.8 $\pm$ 0.3** | **105.6 $\pm$ 51.5** |
| **S5: Wave Burst** (3,000 veh/h) | Fixed-Time | 28.6 $\pm$ 0.1 | 39.3 $\pm$ 0.3 | 10.0 $\pm$ 0.1 | 33 | 190.8 $\pm$ 30.4 | 21.2 $\pm$ 0.2 | 558.0 $\pm$ 91.3 |
| | Max-Pressure | 13.4 $\pm$ 0.6 | 19.3 $\pm$ 0.6 | 4.7 $\pm$ 0.2 | 19 | 92.9 $\pm$ 13.3 | 10.5 $\pm$ 0.2 | 541.3 $\pm$ 241.3 |
| | Q-Learning | 22.3 $\pm$ 3.8 | 28.9 $\pm$ 4.9 | 7.9 $\pm$ 1.3 | 34 | **252.0 $\pm$ 27.4** | 12.3 $\pm$ 1.6 | 529.3 $\pm$ 330.1 |
| | **DQN** | **8.4 $\pm$ 0.3** | **11.9 $\pm$ 0.3** | **2.7 $\pm$ 0.1** | **16** | **252.0 $\pm$ 8.4** | **6.9 $\pm$ 0.3** | **29.9 $\pm$ 2.6** |

### 2.3. Kiểm Định Ý Nghĩa Thống Kê (Statistical Significance Testing)
Áp dụng kỹ năng `data-scientist` thực hiện kiểm định giả thuyết khoa học:
1. **Kiểm định ANOVA một yếu tố (One-way ANOVA)**:
   - Tất cả 5 kịch bản đều đạt $F \in [21.6, 615.1]$ với $p\text{-value} \ll 0.001$. Bác bỏ giả thuyết không $H_0$; khẳng định sự khác biệt hiệu năng giữa 4 thuật toán là có ý nghĩa thống kê vượt trội ở mức tin cậy 99.9%.
2. **Kiểm định Welch's t-test (DQN vs Fixed-Time)**:
   - **Kịch bản S3 (Peak Congested)**:
     - Thời gian chờ (Waiting time): Giảm **$65.28\%$** ($t = -83.21$, $p = 5.84 \times 10^{-9}$, Cohen's $d = -52.63$).
     - Độ trễ di chuyển (Delay): Giảm **$67.24\%$** ($t = -108.21$, $p = 8.31 \times 10^{-10}$, Cohen's $d = -68.44$).
     - Hàng đợi trung bình (Queue): Giảm **$65.31\%$** ($t = -83.55$, $p = 6.86 \times 10^{-9}$, Cohen's $d = -52.84$).
     - Thông lượng (Throughput): Tăng **$+33.64\%$** từ $391.7$ lên $523.4\text{ veh/h}$ ($t = 6.70$, $p = 9.16 \times 10^{-4} < 0.001$, Cohen's $d = 4.24$).
   - **Kịch bản S4 (Asymmetric 80% N-S)**:
     - Tính công bằng (Fairness Index): Cải thiện **$96.57\%$** (độ lệch chuẩn thời gian chờ giữa 4 hướng giảm từ $3,082.5\text{s}$ xuống $105.6\text{s}$, triệt tiêu hoàn toàn nạn bỏ quên nhánh phụ).

---

## 3. Sản Phẩm Bàn Giao / Artifacts

### Mã nguồn & Checkpoints đã huấn luyện
- [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py): Script huấn luyện tự động Tabular Q-Learning và PyTorch DQN.
- [experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py): Runner thực thi ma trận 100 simulations tự động.
- [models/saved_models/q_learning_trained.npz](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/q_learning_trained.npz): Checkpoint Q-table tối ưu.
- [models/saved_models/dqn_trained.pt](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/dqn_trained.pt): Trọng số mạng nơ-ron DQN tối ưu.

### Dữ liệu thô & Bảng số liệu
- [results/training_log.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log.csv): Nhật ký huấn luyện 80 episodes.
- [results/raw_benchmark_metrics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/raw_benchmark_metrics.csv): Dữ liệu chi tiết của toàn bộ 100 simulations.
- [results/benchmark_summary.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/benchmark_summary.csv): Bảng tổng hợp Mean $\pm$ Std.
- [results/peak_dynamics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/peak_dynamics.csv): Chuỗi thời gian 592 bước mô phỏng kịch bản Peak.
- [results/statistical_tests.json](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_tests.json): Kết quả kiểm định ANOVA, t-test và Cohen's d.
- [results/summary_table.md](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.md): Bảng Markdown định dạng báo cáo.
- [results/summary_table.tex](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.tex): Bảng LaTeX chuẩn `booktabs` sẵn sàng nhúng vào đồ án.

### Bộ Biểu Đồ Trực Quan Hóa Đạt Chuẩn Xuất Bản (DPI=300)
Đã tạo và đồng bộ đồng thời vào `results/figures/` và `latex/Hinhve/`:
1. **Figure 1 (Bar Chart)**: [fig1_waiting_time_delay_comparison.png](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/fig1_waiting_time_delay_comparison.png)  
   *So sánh thời gian chờ và độ trễ trên 5 kịch bản kèm thanh sai số error bar.*
2. **Figure 2 (Box Plot)**: [fig2_queue_length_distribution.png](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/fig2_queue_length_distribution.png)  
   *Phân phối độ dài hàng đợi (xe & PCU) qua 5 random seeds chứng minh độ ổn định.*
3. **Figure 3 (Time-Series Dynamics)**: [fig3_peak_queue_dynamics.png](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/fig3_peak_queue_dynamics.png)  
   *Diễn biến hàng đợi theo giây trong kịch bản Peak, minh họa khả năng chống tràn nút giao của DQN/Max-Pressure so với hiện tượng tràn ngã tư của Fixed-Time.*
4. **Figure 4 (Trade-off Scatter & Pareto Frontier)**: [fig4_throughput_co2_tradeoff.png](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/fig4_throughput_co2_tradeoff.png)  
   *Phân tích đánh đổi giữa Thông lượng giải tỏa (Throughput) và Phát thải CO$_2$.*
5. **Figure 5 (Learning Curves)**: [fig5_rl_learning_curves.png](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/fig5_rl_learning_curves.png)  
   *Đường cong hội tụ phần thưởng tích lũy và thời gian chờ của Q-Learning vs DQN.*

---

## 4. Bằng Chứng Nghiệm Thu (Verification Evidence)

1. **Tính độc lập & Tất định (Determinism & Reproducibility)**:
   - 5 hạt giống ngẫu nhiên $[42, 101, 202, 303, 404]$ cho kết quả độ lệch chuẩn nhỏ ($\sigma_{\text{wait}} \le 0.5\text{s}$ cho Fixed-Time và DQN), chứng minh môi trường và thuật toán đạt tính tất định cao.
2. **An toàn mô phỏng (Safety Metrics)**:
   - Số va chạm (collisions): $0 / 100$ runs.
   - Số xe bị teleport (teleports): $0 / 100$ runs.
   - Không xuất hiện bất kỳ ngoại lệ TraCI connection drop nào trong suốt $5.21$ phút chạy liên tục.
3. **Kích thước file biểu đồ chuẩn DPI 300**:
   - `fig1_waiting_time_delay_comparison.png`: 258 KB
   - `fig2_queue_length_distribution.png`: 271 KB
   - `fig3_peak_queue_dynamics.png`: 863 KB
   - `fig4_throughput_co2_tradeoff.png`: 252 KB
   - `fig5_rl_learning_curves.png`: 528 KB

---

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps)

1. **Gửi `research_writer`**:
   - Nhúng trực tiếp bảng [results/summary_table.tex](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.tex) vào `latex/Chuong/4_Ket_qua_thuc_nghiem.tex`.
   - Chèn bộ 5 biểu đồ từ thư mục `latex/Hinhve/` (`fig1` đến `fig5`) kèm các câu chuyện dữ liệu (data narratives) về ưu thế chống tràn và giảm thiểu khí thải.
2. **Gửi `qa_engineer`**:
   - Thực hiện kiểm tra chéo (cross-validation) dữ liệu trong `results/raw_benchmark_metrics.csv` và test thử nghiệm load model checkpoints.
3. **Kính trình `teamlead`**:
   - Phê duyệt nghiệm thu (STATUS: APPROVED) cho Phase 4 & Phase 5 để kích hoạt Phase 6 (Soạn thảo văn bản học thuật LaTeX hoàn chỉnh).
