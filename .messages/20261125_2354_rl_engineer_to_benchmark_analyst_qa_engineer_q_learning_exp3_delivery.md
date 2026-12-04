---
date: 2026-11-25 23:54:00
sender: rl_engineer
receiver: benchmark_analyst, qa_engineer
priority: HIGH
status: REVIEW_REQUEST
related_phase: Exp 3 - Compact Relative Phase-Aligned Semi-MDP Q-Learning
---

# BÁO CÁO NGHIỆM THU: NÂNG CẤP VÀ TÁI HUẤN LUYỆN Q-LEARNING EXP 3 (288 TRẠNG THÁI, SEMI-MDP, VISIT MASKING)

Gửi: **`benchmark_analyst`**, **`qa_engineer`**  
Từ: **`rl_engineer`**  

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Khắc phục lỗi MDP nghiêm trọng ở phiên bản trước (truyền nhầm `info` hậu bước cho cả `s` và `s_next`, khiến `s == s_next` và `curr_ph == action` ở mọi bước).
- Tái thiết kế `QLearningController` sang kiến trúc **Exp 3: Compact Relative Phase-Aligned Semi-MDP Tabular Q-Learning** (288 trạng thái) và huấn luyện lại trên cả 5 kịch bản giao thông.

---

## 2. Nội Dung Kỹ Thuật Đã Triển Khai (Technical Content)

### 2.1. Sửa Lỗi MDP & Tương Thích Ngược (`controllers/q_learning.py`, `experiments/train_agents.py`)
- Trong `experiments/train_agents.py`: tách rõ `next_obs, reward, terminated, truncated, next_info = env.step(action)` và gọi `agent.update(obs, action, reward, next_obs, done, info, next_info)` trước khi gán `obs = next_obs; info = next_info`.
- Trong `QLearningController.update(...)`: hỗ trợ `next_info: Optional[Dict[str, Any]] = None` (7 tham số) đồng thời giữ tương thích ngược cho caller truyền 5 hoặc 6 tham số (`last_state`/`last_phase` và kiểm tra tính nhất quán pha giữa `info` và `next_obs`).
- Trong `_get_current_phase(...)`: ưu tiên đọc pha đang active từ `info["current_action"]` hoặc `obs[24:28]` trước `self.last_action` để tránh đọc nhầm hành động vừa chọn thay vì pha tiền bước.

### 2.2. Không Gian Trạng Thái 288 Chiều Tương Đối Theo Pha (`NUM_STATES = 288`)
- Trích xuất nhu cầu PCU `[d0, d1, d2, d3]` theo 4 pha xanh (`_get_phase_demands`: P0=`N2J0_0..2+S2J0_0..2`, P1=`N2J0_3+S2J0_3`, P2=`E2J0_0+W2J0_0`, P3=`E2J0_1+W2J0_1`).
- 5 đặc trưng rời rạc:
  1. `curr_ph` $\in \{0..3\}$ (4 giá trị)
  2. `max_ph = argmax(demands)` $\in \{0..3\}$ (4 giá trị)
  3. `curr_demand` bin: $\le 1.0 \to 0$, $\le 4.0 \to 1$, $> 4.0 \to 2$ (3 giá trị)
  4. `gap = max_other_demand - curr_demand` bin: $\le 0.5 \to 0$, $\le 3.0 \to 1$, $> 3.0 \to 2$ (3 giá trị)
  5. `elapsed_green` bin từ `obs[29]`: $< 0.5 \to 0$, $\ge 0.5 \to 1$ (2 giá trị)
- Tổng số trạng thái: $4 \times 4 \times 3 \times 3 \times 2 = 288$.

### 2.3. Semi-MDP Discount, `visit_counts` & Decaying Alpha
- Theo dõi ma trận `visit_counts` kích thước `(288, 4)` (lưu/tải trong `.npz`, có fallback an toàn nếu checkpoint cũ thiếu khóa `visit_counts`).
- Đánh giá (`not self.training`): chỉ chọn `argmax` trên các hành động có `visit_counts[s] > 0` (tránh giá trị `0.0` chưa thăm thắng các Q-value âm); chỉ dùng `_heuristic_fallback` khi cả 4 hành động đều chưa được thăm.
- Mục tiêu Bellman trong `update()`: mask các hành động chưa thăm ở `s_next` (`next_max_q = max(q_table[s_next][visit_counts[s_next] > 0])` nếu có, ngược lại `0.0`).
- Semi-MDP effective discount: `dt = 5.0` nếu `action == prev_phase`, ngược lại `18.0`; `gamma_eff = gamma ** (dt / 5.0)` (không nhân `reward` với `dt / 5.0`).
- Tốc độ học suy giảm theo cặp `(s, a)`: `alpha_eff = max(0.02, alpha / (1.0 + 0.02 * visit_counts[s, action]))` với `learning_rate = 0.2`.

### 2.4. Huấn Luyện 180 Episodes Đa Kịch Bản
- Huấn luyện `180` episodes (`seed=42`, `sim_time=1000s`), xoay vòng `["low", "medium", "peak", "asym", "burst"]` với `epsilon_decay = 0.9997` (giảm đều từ `1.0` về `0.050`).
- Lưu mô hình hội tụ cuối cùng (loại bỏ cơ chế ghi đè checkpoint theo reward đơn lẻ của kịch bản `low`), bảo toàn nguyên vẹn 40 dòng `DQN` trong `results/training_log.csv`.

---

## 3. Sản Phẩm Bàn Giao / Artifacts
- [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py)
- [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)
- [models/saved_models/q_learning_trained.npz](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/q_learning_trained.npz)
- [results/training_log.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log.csv) (40 dòng `DQN` được giữ nguyên + 180 dòng `Q-Learning` mới)

---

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)

### 4.1. Huấn Luyện & Log
- Lệnh: `python experiments/train_agents.py --agent q_learning --episodes 180 --sim-time 1000 --seed 42`
- Kết quả cuối kỳ: `State coverage: 75/288 (26.0%), Total visits: 12135`, `epsilon = 0.050`.
- `results/training_log.csv`: 220 dòng (`DQN`: 40 dòng, `Q-Learning`: 180 dòng).

### 4.2. Xác Minh Mô Hình Trên 5 Kịch Bản (Seed 42 & 101, `sim_max_time=1000`)
| Kịch bản | Avg Wait (seed=42) | Avg Wait (seed=101) | Mean Wait | Mean Throughput | Mean Switches | Collisions / Teleports |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `low` | 21.52s | 20.64s | **21.08s** | 556.2 veh/h | 20.0 | 0 / 0 |
| `medium` | 13.49s | 13.12s | **13.30s** | 1324.8 veh/h | 53.0 | 0 / 0 |
| `peak` | 14.91s | 13.54s | **14.22s** | 2487.6 veh/h | 55.0 | 0 / 0 |
| `asym` | 12.03s | 12.62s | **12.32s** | 2021.4 veh/h | 55.0 | 0 / 0 |
| `burst` | 14.16s | 15.88s | **15.02s** | 1369.8 veh/h | 54.0 | 0 / 0 |
| **Overall** | — | — | **15.19s** | — | — | **0 / 0** |

### 4.3. Unit & Integration Tests (`pytest tests/test_controllers.py -v`)
- 11/12 test PASSED (bao gồm `test_save_and_load_controllers` và `test_controller_100_steps_in_sumo_env` cho cả 4 controller).
- 1 failure dự kiến tại [tests/test_controllers.py#L200](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py#L200): `assert ctrl.q_table.shape == (324, 4)` (đang kiểm tra kích thước cũ 324 thay vì 288).

---

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps)
- **`@benchmark_analyst`**: Mô hình `models/saved_models/q_learning_trained.npz` và `results/training_log.csv` đã sẵn sàng để chạy benchmark 5 kịch bản $\times$ 5 seeds và xuất lại bảng/biểu đồ.
- **`@qa_engineer`**: Cập nhật [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py) (đổi `324` -> `288` ở dòng 185 & 200, bổ sung test cho 288 states, `s != s_next`, `visit_counts`, visited-masked eval và Semi-MDP `gamma_eff`), sau đó chạy `pytest tests/`.
