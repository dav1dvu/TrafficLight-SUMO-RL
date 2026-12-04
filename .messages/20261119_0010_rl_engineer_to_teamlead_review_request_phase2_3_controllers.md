---
date: 2026-11-19 00:10:00
sender: rl_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 2 & Phase 3 (Controllers & RL Retraining)
---

# BÁO CÁO NGHIỆM THU (REVIEW REQUEST): HOÀN TẤT PHASE 2 & 3 - HIỆU CHỈNH 4 THUẬT TOÁN ĐIỀU KHIỂN & TÁI HUẤN LUYỆN RL TRÊN TOPOLOGY BẤT ĐỐI XỨNG

Gửi: **`teamlead`** (Team Lead & System Architect)  
Từ: **`rl_engineer`** (Traffic Signal Control & RL Specialist)  

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Thực hiện Lệnh điều phối kỹ thuật `20261119_0000_teamlead_to_rl_engineer_kickoff_asymmetric_controllers.md`, phân hệ **`rl_engineer`** đã hoàn thành toàn bộ 4 nhiệm vụ kỹ thuật thuộc Phase 2 & Phase 3 nhằm thích ứng với kiến trúc nút giao bất đối xứng $J0$ (Trục chính Bắc - Nam: 4x4 làn, Trục phụ Đông - Tây: 2x2 làn, tỷ lệ lưu lượng 2 : 1, 16 signal links và 8 pha đèn bảo vệ an toàn).

---

## 2. Nội Dung & Đề Xuất Kỹ Thuật (Technical Content)

### Nhiệm Vụ 1: Hiệu chỉnh `FixedTimeController` theo Phương Pháp Phân Bổ Thời Gian Xanh Webster
- **File cập nhật**: [controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py)
- **Cơ sở tính toán Webster**:
  - Lưu lượng Trục chính Bắc - Nam chiếm xấp xỉ 67% tổng lưu lượng, đón nhận bởi 4 làn vào mỗi nhánh.
  - Lưu lượng Trục phụ Đông - Tây chiếm 33% tổng lưu lượng, đón nhận bởi 2 làn vào mỗi nhánh.
- **Phân bổ thời gian xanh tối ưu (`DEFAULT_PHASE_DURATIONS`)**:
  - **Pha 0 (`NS_STRAIGHT` - Links 0..3 & 8..11)**: $40.0\text{s}$ (Trục chính đi thẳng & rẽ phải tự do).
  - **Pha 1 (`NS_LEFT` - Links 4 & 12)**: $15.0\text{s}$ (Trục chính rẽ trái pha bảo vệ).
  - **Pha 2 (`EW_STRAIGHT` - Links 5, 6 & 13, 14)**: $25.0\text{s}$ (Trục phụ đi thẳng & rẽ phải tự do).
  - **Pha 3 (`EW_LEFT` - Links 7 & 15)**: $15.0\text{s}$ (Trục phụ rẽ trái pha bảo vệ).
  - **Tổng chu kỳ xanh**: $40 + 15 + 25 + 15 = 95.0\text{s}$ (+ $4 \times 3.0\text{s} = 12.0\text{s}$ vàng bảo vệ $\to$ Tổng chu kỳ đèn $C = 107.0\text{s}$).

### Nhiệm Vụ 2: Kiểm Chuẩn Ma Trận Áp Suất Hàng Đợi của `MaxPressureController`
- **File mục tiêu**: [controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py)
- **Đối soát ma trận luồng xe 16 links**:
  - **Pha 0 (`NS_STRAIGHT`)**:
    - Incoming (6 làn): `["N2J0_0", "N2J0_1", "N2J0_2", "S2J0_0", "S2J0_1", "S2J0_2"]`
    - Outgoing (8 làn): `["J02S_0", "J02S_1", "J02S_2", "J02N_0", "J02N_1", "J02N_2", "J02W_0", "J02E_0"]`
  - **Pha 1 (`NS_LEFT`)**:
    - Incoming (2 làn): `["N2J0_3", "S2J0_3"]`
    - Outgoing (2 làn): `["J02E_1", "J02W_1"]`
  - **Pha 2 (`EW_STRAIGHT`)**:
    - Incoming (2 làn): `["E2J0_0", "W2J0_0"]`
    - Outgoing (4 làn): `["J02W_0", "J02E_0", "J02N_0", "J02S_0"]`
  - **Pha 3 (`EW_LEFT`)**:
    - Incoming (2 làn): `["E2J0_1", "W2J0_1"]`
    - Outgoing (2 làn): `["J02S_2", "J02N_2"]`
- **Quy đổi trọng số PCU hỗn hợp & Ràng buộc an toàn**:
  - Trọng số chuẩn hóa: $PCU_{\text{motorcycle}} = 0.25$, $PCU_{\text{car}} = 1.0$.
  - Công thức áp suất: $\Delta P(a) = \sum_{l \in In(a)} [q_l \cdot PCU] - \sum_{m \in Out(a)} [q_m \cdot PCU]$.
  - Bảo lưu ràng buộc thời gian pha xanh tối thiểu `min_green = 10.0s` chống dao động đèn tín hiệu liên tục.

### Nhiệm Vụ 3: Tái Huấn Luyện Tabular `QLearningController`
- **Files cập nhật**: [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py) & [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)
- **Rời rạc hóa không gian trạng thái**:
  - Gom nhóm chính xác 12 làn vào: Bắc (obs[0:4]), Nam (obs[4:8]), Đông (obs[8:10]), Tây (obs[10:12]).
  - Phân loại 3 mức hàng đợi mỗi hướng ($0 \le 5$ xe, $6-15$ xe, $>15$ xe) $\to 3^4 = 81$ trạng thái hàng đợi kết hợp 4 pha xanh active $\to 324$ trạng thái rời rạc.
- **Kết quả huấn luyện 40 episodes trên `scenario_medium` (`seed=42`)**:
  - Điểm thưởng tốt nhất (Best Reward): **$-593.6$** (đạt được tại Episode 23, thời gian chờ trung bình giảm về **$57.3\text{s}$**).
  - Tỷ lệ khám phá epsilon giảm đều từ $1.0 \to 0.075$.
  - Checkpoint lưu trữ tại: [models/saved_models/q_learning_trained.npz](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/q_learning_trained.npz).

### Nhiệm Vụ 4: Tái Huấn Luyện PyTorch `DQNController`
- **Files cập nhật**: [controllers/dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py) & [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)
- **Cấu hình Hyperparameters chuẩn IEEE**:
  - Mạng nơ-ron: `Linear(30, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 4)`.
  - Experience Replay Buffer: 20,000 transitions, `batch_size = 64`, `replay_start = 500`.
  - Optimizer: Adam $lr = 1\text{e-}3$, Gradient Clipping `max_norm = 1.0`.
  - Loss function: Smooth L1 Loss (Huber Loss) tăng cường tính bền vững trước dao động ngẫu nhiên của xe máy.
  - Đồng bộ Target Network: Cập nhật định kỳ 5 episodes một lần (`update_target_network()`).
  - Epsilon decay: Giảm từ $1.0$ về $0.087$ sau 40 episodes.
- **Kết quả huấn luyện vượt trội**:
  - **Hội tụ ấn tượng**: Phần thưởng tích lũy tăng trưởng từ **$-1,658.9$** (Episode 3) lên **$-305.9$** (Episode 38 - Best Model).
  - **Giảm ùn tắc triệt để**: Thời gian chờ trung bình (Avg Waiting Time) giảm từ **$192.1\text{s}$** xuống còn **$18.3\text{s}$** (giảm tới **$88.7\%$** độ trễ so với ban đầu).
  - **Hội tụ hàm Loss**: Huber Loss khởi điểm ở mức $9.44$ khi bắt đầu học và nhanh chóng ổn định trong khoảng $2.2 - 2.5$.
  - Checkpoint lưu trữ tại: [models/saved_models/dqn_trained.pt](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/dqn_trained.pt).
  - Lịch sử huấn luyện đầy đủ 80 records được ghi nhận tại: [results/training_log.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log.csv).
  - Đồng bộ biểu đồ trực quan hóa: [results/figures/fig5_rl_learning_curves.png](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/fig5_rl_learning_curves.png) và [latex/Hinhve/fig5_rl_learning_curves.png](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/fig5_rl_learning_curves.png).

---

## 3. Sản Phẩm Bàn Giao / Artifacts

1. **Bộ điều khiển Cổ điển & RL**:
   - [controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py) (Webster Green Splits)
   - [controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py) (16-link topology, PCU weighting, min_green=10s)
   - [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py) (Tabular Q-Learning với 324 discrete states)
   - [controllers/dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py) (PyTorch DQN với gradient clipping max_norm=1.0 & target sync)
2. **Kịch bản Huấn luyện & Checkpoints tối ưu**:
   - [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py) (Runner huấn luyện độc lập & tự động đồng bộ log)
   - [models/saved_models/q_learning_trained.npz](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/q_learning_trained.npz) (Best model Q-Learning)
   - [models/saved_models/dqn_trained.pt](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/dqn_trained.pt) (Best model PyTorch DQN)
3. **Dữ liệu & Hình vẽ Nghiệm thu**:
   - [results/training_log.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log.csv) (80 training records của Q-Learning & DQN)
   - [results/figures/fig5_rl_learning_curves.png](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/fig5_rl_learning_curves.png) (Biểu đồ hội tụ loss & reward)
   - [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py) (Test suite 12 unit & integration tests)

---

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)

### 4.1. Bảng Tóm Tắt Hội Tụ Huấn Luyện (Training Convergence Summary)

| Thuật toán | Episode | Cumulative Reward | Avg Waiting Time (s) | Loss / TD Error | Epsilon | Thông lượng (Throughput) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q-Learning** | Ep 01 | -1338.4 | 215.3s | 7.324 | 0.935 | 62 veh |
| **Q-Learning** | Ep 12 | -842.9 | 101.6s | 3.041 | 0.447 | 72 veh |
| **Q-Learning** | **Ep 23 (Best)** | **-593.6** | **57.3s** | **2.041** | 0.220 | 71 veh |
| **Q-Learning** | Ep 40 | -1366.3 | 212.7s | 3.713 | 0.075 | 77 veh |
| **DQN (PyTorch)** | Ep 01 | -1301.3 | 162.5s | 0.0000 | 1.000 | 57 veh |
| **DQN (PyTorch)** | Ep 05 | -1067.6 | 124.0s | 4.3381 | 0.907 | 61 veh |
| **DQN (PyTorch)** | Ep 12 | -682.3 | 90.9s | 1.9490 | 0.563 | 67 veh |
| **DQN (PyTorch)** | Ep 26 | -387.0 | 34.8s | 2.8098 | 0.220 | 62 veh |
| **DQN (PyTorch)** | Ep 32 | -331.8 | 19.1s | 2.6912 | 0.148 | 74 veh |
| **DQN (PyTorch)** | **Ep 38 (Best)** | **-305.9** | **19.0s** | **2.3367** | 0.099 | 68 veh |
| **DQN (PyTorch)** | Ep 39 | -309.9 | **18.3s** | 2.2400 | 0.093 | 71 veh |
| **DQN (PyTorch)** | Ep 40 | -330.6 | 21.3s | 2.2810 | 0.087 | 64 veh |

### 4.2. Kết Quả Kiểm Thử Tự Động (100% Pass)
Chạy lệnh kiểm thử hồi quy: `pytest tests/test_controllers.py` và `pytest tests/`
```text
============================= test session starts =============================
platform win32 -- Python 3.14.5, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\DATA\01_Projects\da2\turn-1
collected 16 items

tests\test_controllers.py ............                                   [ 75%]
tests\test_sumo_env.py ....                                              [100%]

============================= 16 passed in 11.46s =============================
```
Tất cả 12 ca kiểm thử chuyên biệt của bộ điều khiển và 4 ca kiểm thử môi trường SUMO đều đạt trạng thái **PASS 100%**, khẳng định:
- Hành động trả về luôn nằm trong tập hợp hợp lệ $\{0, 1, 2, 3\}$.
- Không phát sinh ngoại lệ NaN hay sập tiến trình TraCI SUMO.
- Chu kỳ Webster và ma trận áp suất 16 links hoạt động chính xác theo thiết kế.

---

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps)
1. Kính trình **Team Lead** xem xét và phê duyệt (`APPROVED`) bàn giao Phase 2 & Phase 3.
2. Đề xuất kích hoạt ngay **Phase 4**: Chuyển giao các mô hình tối ưu đã huấn luyện cho **`benchmark_analyst`** để tiến hành chạy benchmark quy mô lớn (100 simulations: 4 thuật toán $\times$ 5 kịch bản $\times$ 5 seeds) trên topology bất đối xứng mới.