---
date: 2026-11-19 00:00:00
sender: teamlead
receiver: rl_engineer
priority: HIGH
status: IN_PROGRESS
related_phase: Phase 2 & Phase 3 (Controllers & RL Retraining)
---

# LỆNH ĐIỀU PHỐI KỸ THUẬT: CẬP NHẬT 4 THUẬT TOÁN ĐIỀU KHIỂN & TÁI HUẤN LUYỆN RL TRÊN HÌNH HỌC NÚT GIAO BẤT ĐỐI XỨNG (4x4 & 2x2)

Gửi: **`rl_engineer`** (Traffic Signal Control & RL Specialist)  
Từ: **`teamlead`** (Team Lead & System Architect)  

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)
`traffic_env` đã hoàn thành 100% việc tái thiết kế mạng lưới nút giao bất đối xứng $J0$ (Trục chính Bắc - Nam: 4x4 làn, Trục phụ Đông - Tây: 2x2 làn) và 5 kịch bản luồng xe với tỷ lệ lưu lượng Trục chính : Trục phụ = 2 : 1. Toàn bộ 16 signal links, 8 pha đèn bảo vệ và Gymnasium environment wrapper đã được nghiệm thu (APPROVED).

Nhiệm vụ trọng tâm tiếp theo thuộc về **`rl_engineer`**: Hiệu chỉnh chu kỳ điều khiển cố định, kiểm chuẩn thuật toán áp suất hàng đợi Max-Pressure, và tái huấn luyện 2 mô hình học máy tăng cường (Tabular Q-Learning và Deep Q-Network PyTorch) để thích ứng hoàn hảo với đặc tính dòng xe bất đối xứng mới.

---

## 2. Chi Tiết Nhiệm Vụ Kỹ Thuật (Technical Scope & Specifications)

### Nhiệm Vụ 1: Hiệu chỉnh Bộ Chia Pha `FixedTimeController` theo Phương Pháp Webster
- **File mục tiêu**: [controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py)
- **Vấn đề**: Chu kỳ đối xứng cũ ($30\text{s} - 20\text{s} - 30\text{s} - 20\text{s}$) không còn phù hợp khi Trục Bắc - Nam đón 67% lưu lượng (4 làn vào) còn Trục Đông - Tây đón 33% lưu lượng (2 làn vào).
- **Yêu cầu triển khai**:
  - Áp dụng phương pháp Webster tính toán lại green splits tối ưu cho chu kỳ tổng $\approx 90\text{s} - 100\text{s}$ (cộng 12s thời gian vàng):
    - **Pha 0 (`NS_STRAIGHT`)**: $40.0\text{s}$ (hoặc $35.0\text{s}$)
    - **Pha 1 (`NS_LEFT`)**: $15.0\text{s}$
    - **Pha 2 (`EW_STRAIGHT`)**: $25.0\text{s}$ (hoặc $20.0\text{s}$)
    - **Pha 3 (`EW_LEFT`)**: $15.0\text{s}$
  - Cập nhật từ điển `DEFAULT_PHASE_DURATIONS` và đảm bảo backward-compatible với interface của `BaseTrafficController`.

### Nhiệm Vụ 2: Kiểm Chuẩn Ma Trận Áp Suất Hàng Đợi của `MaxPressureController`
- **File mục tiêu**: [controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py)
- **Yêu cầu đối soát**:
  - Xác nhận chính xác tập làn vào/ra theo 16 signal links:
    - **Pha 0 (`NS_STRAIGHT`)**:
      - `incoming`: `["N2J0_0", "N2J0_1", "N2J0_2", "S2J0_0", "S2J0_1", "S2J0_2"]`
      - `outgoing`: `["J02S_0", "J02S_1", "J02S_2", "J02N_0", "J02N_1", "J02N_2", "J02W_0", "J02E_0"]`
    - **Pha 1 (`NS_LEFT`)**:
      - `incoming`: `["N2J0_3", "S2J0_3"]`
      - `outgoing`: `["J02E_1", "J02W_1"]`
    - **Pha 2 (`EW_STRAIGHT`)**:
      - `incoming`: `["E2J0_0", "W2J0_0"]`
      - `outgoing`: `["J02W_0", "J02E_0", "J02N_0", "J02S_0"]`
    - **Pha 3 (`EW_LEFT`)**:
      - `incoming`: `["E2J0_1", "W2J0_1"]`
      - `outgoing`: `["J02S_2", "J02N_2"]` (làn trong sát dải phân cách)
  - Xác thực công thức chênh lệch áp suất quy đổi PCU:
    $$\Delta P_a = \sum_{l \in In(a)} q_l \cdot PCU - \sum_{m \in Out(a)} q_m \cdot PCU$$
    với $PCU_{\text{motorcycle}} = 0.25$ và $PCU_{\text{car}} = 1.0$, duy trì thời gian pha xanh tối thiểu `min_green = 10.0s`.

### Nhiệm Vụ 3: Tái Huấn Luyện Tabular `QLearningController`
- **File mục tiêu**: [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py) & [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)
- **Yêu cầu triển khai**:
  - Đối soát hàm rời rạc hóa trạng thái `discretize_state(obs, info)`: Nhánh Bắc (indices 0..3), Nam (indices 4..7), Đông (indices 8..9), Tây (indices 10..11). Đảm bảo phân loại 3 mức hàng đợi ($0 \le 5$, $6-15$, $>15$ xe) trên $3^4 = 81$ trạng thái hàng đợi kết hợp 4 pha xanh active $\to 324$ trạng thái rời rạc.
  - Chạy hàm `train_q_learning(episodes=40, sim_max_time=1000, seed=42)`.
  - Lưu bảng Q tối ưu tại `models/saved_models/q_learning_trained.npz`.

### Nhiệm Vụ 4: Tái Huấn Luyện PyTorch `DQNController`
- **File mục tiêu**: [controllers/dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py) & [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)
- **Yêu cầu kiến trúc & Hyperparameters**:
  - Mạng nơ-ron: `Linear(30, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 4)`.
  - Replay Buffer: Dung lượng 20,000 transitions; `batch_size = 64`; `replay_start = 500`.
  - Learning rate: $1\text{e-}3$ (Adam Optimizer), Gradient Clipping `max_norm = 1.0`.
  - Loss function: Smooth L1 Loss (Huber Loss) tăng cường tính bền vững trước biến động đột ngột của hàng đợi.
  - Target Network update: Đồng bộ hard-update mỗi 5 episodes hoặc soft-update $\tau = 0.005$.
  - Epsilon decay: Giảm dần từ $1.0$ về $0.05$.
  - Chạy hàm `train_dqn(episodes=40, sim_max_time=1000, seed=42)`.
  - Lưu checkpoint mô hình PyTorch tại `models/saved_models/dqn_trained.pt` và ghi log chi tiết tại `results/training_log.csv`.

---

## 3. Tiêu Chí Nghiệm Thu (Verification Gate)
1. **Convergence**: Đường cong loss của DQN giảm dần và ổn định; phần thưởng tích lũy (cumulative reward) tăng trưởng qua 40 episodes.
2. **Action Validity**: Cả 4 controller trả về action hợp lệ trong tập $\{0, 1, 2, 3\}$.
3. **Unit Tests**: Chạy lệnh `pytest tests/test_controllers.py` đạt 100% pass.
4. **Reproducibility**: Thiết lập seed=42 để đảm bảo tính tái lập kết quả theo đúng chuẩn NeurIPS / IEEE.
