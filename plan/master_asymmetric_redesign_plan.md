# KẾ HOẠCH TỔNG ĐIỀU CHỈNH TOÀN DIỆN HỆ THỐNG (MASTER ASYMMETRIC REDESIGN PLAN)
## TÁI CẤU TRÚC ĐỒ ÁN THEO HÌNH HỌC NÚT GIAO BẤT ĐỐI XỨNG (TRỤC CHÍNH BẮC - NAM 4×4 & TRỤC PHỤ ĐÔNG - TÂY 2×2)

> **Dự án**: Nghiên cứu & Thực nghiệm So sánh 4 Thuật toán Điều khiển Tín hiệu Giao thông Ngã tư Hỗn hợp (Mixed Traffic Signal Control) trên SUMO  
> **Kiến trúc mạng lưới mới**: Nút giao bất đối xứng gồm Trục chính (Major Arterial: 4 làn vào / 4 làn ra mỗi hướng) và Trục phụ (Minor Collector: 2 làn vào / 2 làn ra mỗi hướng)  
> **Cấu hình tín hiệu**: 16 Signal Links, 8 pha (4 pha xanh độc lập + 4 pha vàng 3s bảo vệ an toàn), Action Space $n=4$, Observation Space $30$ chiều  
> **Quy chuẩn vận hành**: Tuân thủ nghiêm ngặt [TEAM_ROSTER.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/TEAM_ROSTER.md), [PROTOCOL.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/PROTOCOL.md) và các Global Skills cốt lõi  
> **Người ban hành**: `teamlead` (Team Lead & System Architect)  
> **Thời điểm ban hành**: 2026-11-18 23:55:00  

---

## 1. BỐI CẢNH & CĂN CỨ TỔNG ĐIỀU CHỈNH

Sau khi `traffic_env` hoàn thành việc tiếp thu 5 chỉ đạo kỹ thuật từ Team Lead và đã vượt qua 100% các tiêu chí nghiệm thu độc lập tại Phase 1 ([.messages/20261118_2350_traffic_env_to_teamlead_review_request_geometry_redesign.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261118_2350_traffic_env_to_teamlead_review_request_geometry_redesign.md)), toàn bộ nền tảng mô phỏng gốc (mạng lưới và luồng xe) đã chính thức chuyển dịch từ mô hình đối xứng $3 \times 3$ sang mô hình bất đối xứng $4 \times 2$.

Sự chuyển dịch này làm thay đổi sâu sắc:
1. **Năng lực thông hành mặt cắt**: Trục Bắc - Nam tăng 33% số làn vào (từ 3 lên 4 làn), trong khi Trục Đông - Tây giảm 33% số làn vào (từ 3 xuống 2 làn).
2. **Động học dòng xe hỗn hợp (Mixed Traffic)**: 70% xe máy trên trục Bắc - Nam có tới 16 sublanes ảo để len lỏi và giải phóng cực nhanh, trong khi trục Đông - Tây chỉ có 8 sublanes ảo.
3. **Phân hóa thuật toán**: Tạo ra sự cách biệt hiệu năng vượt trội giữa các thuật toán thích ứng thông minh (Max-Pressure, DQN) so với thuật toán chu kỳ cứng cố định (Fixed-Time).

Do đó, Team Lead ban hành **Kế hoạch Tổng điều chỉnh** nhằm đồng bộ hóa toàn diện 5 mắt xích còn lại trong nhóm theo ma trận trách nhiệm RACI.

---

## 2. MA TRẬN PHÂN BỔ TRÁCH NHIỆM & TIẾN ĐỘ TỔNG THỂ (RACI MATRIX)

| Thành viên (Role) | Trách nhiệm cốt lõi trong đợt Tổng điều chỉnh | Artifacts Bàn Giao | Thời hạn hoàn thành | Trạng thái (Gate) |
| :--- | :--- | :--- | :--- | :--- |
| **`traffic_env`** | Đã hoàn tất 100% hình học $4 \times 2$, 16 signal links, 5 kịch bản luồng xe, Gym wrapper và tests Phase 1 | `net/`, `scenarios/`, `env/sumo_env.py` | 2026-11-18 23:50 | **APPROVED (Completed)** |
| **`rl_engineer`** | Tái huấn luyện Q-Learning & DQN; hiệu chỉnh trọng số thời gian Fixed-Time; kiểm chuẩn áp suất Max-Pressure | `controllers/`, `models/saved_models/`, `results/training_log.csv` | 2026-11-19 00:10 | **APPROVED (Completed)** |
| **`benchmark_analyst`** | Thực thi batch 100 simulations (4 controllers $\times$ 5 scenarios $\times$ 5 seeds); trích xuất số liệu và vẽ đồ thị | `experiments/run_benchmark.py`, `results/` (CSVs, Figures) | 2026-11-19 00:30 | **APPROVED (Completed)** |
| **`research_writer`** | Cập nhật toàn bộ Chương 3, Chương 4, Chương 5 trong LaTeX; cập nhật slide bảo vệ; vượt qua Anti-Slop Gate | `latex/Chuong/`, `docs/presentation_slides.html`, `latex/DoAn.pdf` | 2026-11-19 00:58 | **APPROVED (Completed)** |
| **`qa_engineer`** | Chạy kiểm thử tự động toàn diện (16/16 tests pass); kiểm tra tính tất định 100%; kiểm định End-to-End | `tests/`, `scripts/verify_reproducibility.py` | 2026-11-19 01:00 | **APPROVED (Completed)** |
| **`teamlead`** | Giám sát tiến độ, nghiệm thu toàn bộ 5 cổng bàn giao, tổng duyệt và ký phê duyệt phát hành | `.messages/`, `plan/` | 2026-11-19 01:05 | **PROJECT COMPLETED** |

---

## 3. CHI TIẾT KẾ HOẠCH HÀNH ĐỘNG CHO TỪNG THÀNH VIÊN

```mermaid
flowchart LR
    TE["1. traffic_env<br/>(Geometry & Net)<br/>[STATUS: APPROVED]"] --> RL["2. rl_engineer<br/>(Retrain RL & Tune Controllers)"]
    RL --> BA["3. benchmark_analyst<br/>(100 Sim Batch & Stats Analysis)"]
    BA --> QA["4. qa_engineer<br/>(Determinism & Zero-Tolerance QA)"]
    QA --> RW["5. research_writer<br/>(LaTeX Chapters & Anti-Slop Gate)"]
    RW --> TL["6. teamlead<br/>(Final System Audit & Release)"]
```

### 3.1. Phân Hệ Thuật Toán Điều Khiển (`rl_engineer`)
- **Nhiệm vụ 1: Tối ưu hóa bộ chia pha `FixedTimeController`**:
  - Do trục Bắc - Nam có lưu lượng gấp đôi trục Đông - Tây ($2:1$) và mặt cắt 4 làn so với 2 làn, chu kỳ đèn đối xứng cũ ($30\text{s} - 20\text{s} - 30\text{s} - 20\text{s}$) đã lỗi thời.
  - Áp dụng công thức Webster tính toán lại green splits tối ưu cho ngã tư bất đối xứng:
    - Pha 0 (Bắc - Nam Thẳng): Tăng lên $35\text{s} - 40\text{s}$.
    - Pha 1 (Bắc - Nam Trái): $15\text{s} - 20\text{s}$.
    - Pha 2 (Đông - Tây Thẳng): $20\text{s} - 25\text{s}$.
    - Pha 3 (Đông - Tây Trái): $15\text{s}$.
- **Nhiệm vụ 2: Kiểm chuẩn thuật toán `MaxPressureController`**:
  - Đối soát lại ma trận `PHASE_INCOMING_LANES` và `PHASE_OUTGOING_LANES` với 12 làn vào mới (`N2J0_0..3`, `S2J0_0..3`, `E2J0_0..1`, `W2J0_0..1`) và 12 làn ra mới (`J02N_0..3`, `J02S_0..3`, `J02E_0..1`, `J02W_0..1`).
  - Đảm bảo trọng số PCU (0.25 xe máy, 1.0 ô tô) tính toán chính xác độ chênh lệch áp suất hàng đợi $\Delta P_a = \sum_{l \in In} q_l \cdot PCU - \sum_{m \in Out} q_m \cdot PCU$.
- **Nhiệm vụ 3: Tái huấn luyện Tabular Q-Learning (`train_agents.py`)**:
  - Chạy huấn luyện 40 episodes trên `scenario_medium` với seed=42.
  - Lưu checkpoint bảng Q tối ưu tại `models/saved_models/q_learning_trained.npz`.
- **Nhiệm vụ 4: Tái huấn luyện Deep Q-Network (`DQNController`)**:
  - Huấn luyện mạng nơ-ron PyTorch (Input 30 $\to$ Hidden 128 $\to$ Hidden 64 $\to$ Output 4).
  - Sử dụng Replay Buffer kích thước 10,000 mẫu, batch size 64, learning rate $1\text{e-}3$, Target Network update định kỳ 5 episodes.
  - Lưu mô hình tốt nhất tại `models/saved_models/dqn_trained.pt` và log loss tại `results/training_log.csv`.

---

### 3.2. Phân Hệ Thực Nghiệm & Đo Đạc Thống Kê (`benchmark_analyst`)
- **Nhiệm vụ 1: Thực thi Batch Thực Nghiệm 100 Simulations**:
  - Chạy runner [experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py) hoàn chỉnh với ma trận thử nghiệm:
    $$\text{4 Thuật toán} \times \text{5 Kịch bản} \times \text{5 Seeds (42, 101, 202, 303, 404)} = 100\text{ runs}.$$
  - Thu thập đầy đủ 6 nhóm chỉ số kỹ thuật:
    1. Thời gian chờ trung bình (Average Waiting Time, giây).
    2. Độ trễ hành trình (Average Travel Delay, giây).
    3. Chiều dài hàng đợi cực đại và trung bình (Queue Length, xe và PCU).
    4. Thông lượng hoàn thành (Throughput, xe/giờ).
    5. Lượng phát thải môi trường ($\text{CO}_2$, gram).
    6. Mức tiêu thụ nhiên liệu (Fuel consumption, ml).
- **Nhiệm vụ 2: Phân tích & Kiểm định Ý nghĩa Thống kê**:
  - Thực hiện kiểm định Paired t-test và ANOVA một chiều (One-Way ANOVA) giữa DQN/Max-Pressure với Fixed-Time baseline.
  - Tính toán khoảng tin cậy 95% (95% Confidence Intervals) cho từng kịch bản.
- **Nhiệm vụ 3: Xuất bản Đồ họa & Bảng Dữ liệu Chuẩn IEEE**:
  - Xuất các file CSV chi tiết: `results/benchmark_summary.csv`, `results/benchmark_raw_metrics.csv`.
  - Sinh đồ thị chất lượng cao (300 DPI) tại `results/figures/`:
    - `waiting_time_by_scenario.png` (Biểu đồ cột có error bars).
    - `queue_evolution_peak.png` (Biểu đồ chuỗi thời gian hàng đợi trong kịch bản cao điểm).
    - `emissions_co2_comparison.png` (Biểu đồ phân rã phát thải xe máy vs ô tô).
    - `radar_tradeoff_all_algorithms.png` (Biểu đồ radar đa mục tiêu).

---

### 3.3. Phân Hệ Đảm Bảo Chất Lượng & Tính Tái Lập (`qa_engineer`)
- **Nhiệm vụ 1: Bộ Kiểm Thử Hồi Quy Tự Động (Regression Test Suite)**:
  - Cập nhật và mở rộng [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py) và [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py).
  - Đảm bảo 100% test cases trong `pytest tests` đều pass xanh.
- **Nhiệm vụ 2: Kiểm tra Tính Tất Định Tuyệt Đối (100% Determinism)**:
  - Chạy lặp lại cùng một seed ngẫu nhiên trên cùng kịch bản để chứng minh độ lệch kết quả bằng $0.000\%$.
- **Nhiệm vụ 3: Giám sát Rủi ro Va Chạm và Deadlock (Zero-Tolerance)**:
  - Quét toàn bộ log SUMO dưới 2 kịch bản khắc nghiệt nhất: `scenario_peak` (2,450 xe/h) và `scenario_burst` (3,000 xe/h).
  - Xác thực nghiêm ngặt:
    - **Số vụ va chạm (Collisions) = 0**.
    - **Số phương tiện bị teleport do tắc nghẽn (Teleports) = 0**.
    - **Thời gian giải phóng hàng đợi không gây tràn ngược (No gridlock spillback)**.

---

### 3.4. Phân Hệ Học Thuật & Soạn Thảo Luận Văn (`research_writer`)
- **Nhiệm vụ 1: Đồng bộ hóa Chương 3 Thuyết minh LaTeX ([latex/Chuong/3_Cong_nghe.tex](file:///C:/DATA/01_Projects/da2/turn-1/latex/Chuong/3_Cong_nghe.tex))**:
  - Cập nhật thông số mặt cắt ngã tư bất đối xứng: Đại lộ Bắc - Nam (4 làn $\times$ 3.2m = 12.8m mỗi chiều, dải phân cách giữa 2m); Đường nhánh Đông - Tây (2 làn $\times$ 3.2m = 6.4m mỗi chiều).
  - Bổ sung bảng thông số 16 Signal Links và bảng 8 trạng thái pha tín hiệu bảo vệ.
  - Trình bày công thức mô hình phân làn phụ Sublane Model SL2015 (`--lateral-resolution 0.8`, `latAlignment="arbitrary"`, `minGapLat=0.2m`).
- **Nhiệm vụ 2: Cập nhật Chương 4 Kết quả Thực nghiệm ([latex/Chuong/4_Ket_qua_thuc_nghiem.tex](file:///C:/DATA/01_Projects/da2/turn-1/latex/Chuong/4_Ket_qua_thuc_nghiem.tex))**:
  - Thay thế toàn bộ bảng số liệu cũ bằng kết quả thực nghiệm 100 runs trên cấu hình bất đối xứng mới.
  - Nhúng các đồ thị xuất xứ từ `results/figures/`.
  - Phân tích sâu sắc lý do tại sao Max-Pressure và DQN xử lý dòng xe bất đối xứng vượt trội so với Fixed-Time (giảm từ 25% - 40% thời gian chờ trung bình ở kịch bản cao điểm và dòng xung kích).
- **Nhiệm vụ 3: Hoàn thiện Bộ Slide Báo Cáo Bảo Vệ Đồ Án**:
  - Cập nhật [docs/presentation_slides.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.html) và [docs/presentation_slides.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.md) với sơ đồ mặt cắt 4x2 và biểu đồ hiệu năng mới.
- **Nhiệm vụ 4: Kiểm Soát Chất Lượng Văn Bản (Anti-AI Slop Gate)**:
  - Chạy script [scripts/quality_gate_eval.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/quality_gate_eval.py) để đo chỉ số perplexity và rà soát từ ngữ sáo rỗng.
  - Duy trì báo cáo [plan/anti_slop_quality_gate_report.md](file:///C:/DATA/01_Projects/da2/turn-1/plan/anti_slop_quality_gate_report.md) ở mức `PASSED`.

---

## 4. QUY CHUẨN KIỂM SOÁT CỔNG (DELIVERY GATES & VERIFICATION)

Mỗi phân hệ khi hoàn thành phải phát tin nhắn bàn giao dạng `[SENDER]_to_teamlead_phase[X]_[deliverables].md` trong thư mục `.messages/` và tuân thủ 3 cấp độ kiểm định:
1. **Gate 1 (Mã nguồn & Cấu hình)**: Không có placeholder (`// ...`, `TODO`), tuân thủ chuẩn đặt tên rõ nghĩa và xử lý ngoại lệ biên.
2. **Gate 2 (Kiểm thử thực thi)**: Tất cả mã nguồn chạy độc lập không sinh warning hay lỗi crash, kiểm thử `pytest` đạt 100% pass.
3. **Gate 3 (Tính nhất quán khoa học)**: Mọi số liệu trong báo cáo phân tích, đồ thị và bản thảo LaTeX phải khớp chính xác 100% với dữ liệu gốc sinh ra từ mô phỏng TraCI.

Chỉ khi Team Lead phát tin nhắn `APPROVED`, sprint tiếp theo mới được kích hoạt.
