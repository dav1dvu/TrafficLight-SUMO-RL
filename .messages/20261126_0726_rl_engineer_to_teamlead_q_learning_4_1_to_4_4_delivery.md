---
date: 2026-11-26 07:26:00
sender: rl_engineer
receiver: teamlead, benchmark_analyst, qa_engineer
priority: HIGH
status: REVIEW_REQUEST
related_phase: Q-Learning Improvement (4.1 - 4.4)
---

# BÁO CÁO NGHIỆM THU RL ENGINEER: HOÀN THIỆN Q-LEARNING THEO MỤC 4.1 – 4.4

Gửi: **`teamlead`**, **`benchmark_analyst`**, **`qa_engineer`**  
Từ: **`rl_engineer`**

---

## 1. Mục Đích & Bối Cảnh
Triển khai đồng bộ 4 hạng mục cải tiến cho Tabular Q-Learning trên nút giao hỗn hợp SUMO (`controllers/q_learning.py`, `experiments/train_agents.py`) và tái huấn luyện mô hình trên 5 kịch bản giao thông.

## 2. Chi Tiết Triển Khai
1. **Mục 4.1 (Sửa MDP transition & phase extraction)**:
   - Tách rõ `info` (pre-step) và `next_info` (post-step) trong `experiments/train_agents.py`, truyền `agent.update(obs, action, reward, next_obs, done, info, next_info)` rồi mới cập nhật `obs = next_obs; info = next_info`.
   - Hỗ trợ `update(..., info=None, next_info=None)` tương thích ngược 5/6/7 tham số; `_get_current_phase()` ưu tiên `info["current_action"]` và one-hot `obs[24:28]` trước `self.last_action`.
2. **Mục 4.2 (Loại bỏ bẫy `Q = 0.0` bằng Visit-Count Masking)**:
   - Bổ sung ma trận `visit_counts` kích thước `(288, 4)` lưu/nạp cùng `.npz` (có fallback suy từ `q_table != 0` cho checkpoint cũ).
   - Khi `not self.training`, `act()` chỉ chọn `argmax` trên các hành động có `visit_counts > 0`, dùng `_heuristic_fallback` nếu chưa có hành động nào được thăm; `update()` cũng mask `next_max_q` theo `visit_counts[s_next] > 0`.
3. **Mục 4.3 (State Space 288 chiều đồng trục theo pha & Semi-MDP)**:
   - Thiết kế 5 đặc trưng `(curr_ph, max_ph, curr_bin, gap_bin, elapsed_bin)` với $4 \times 4 \times 3 \times 3 \times 2 = 288$ trạng thái từ nhu cầu PCU riêng của từng pha điều khiển (`NS_Straight`, `NS_Left`, `EW_Straight`, `EW_Left`).
   - Áp dụng chiết khấu Semi-MDP $\gamma_{\text{eff}} = \gamma^{\Delta t / 5.0}$ (`dt = 5.0s` khi giữ pha, `18.0s` khi đổi pha).
4. **Mục 4.4 (Lịch huấn luyện 180 episodes & decaying learning rate)**:
   - Huấn luyện `180` episodes xoay vòng 5 kịch bản (`seed=42`, `sim_time=1000s`) với `epsilon_decay = 0.9997` ($\epsilon$ giảm mượt từ `1.0` xuống `0.050`).
   - Learning rate suy giảm theo số lần thăm $\alpha_{\text{eff}} = \max(0.02, 0.2 / (1 + 0.02 \cdot N(s, a)))$.
   - Lưu mô hình hội tụ cuối cùng, bảo toàn nguyên vẹn 40 dòng `DQN` trong `results/training_log.csv`.

## 3. Sản Phẩm Bàn Giao & Bằng Chứng
- [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py)
- [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)
- [models/saved_models/q_learning_trained.npz](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/q_learning_trained.npz): shape `(288, 4)`, `78/288 (27.1%)` state coverage, `12,131` total visits, `epsilon = 0.050`.
- [results/training_log.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log.csv): 220 dòng (`DQN`: 40, `Q-Learning`: 180).
- `pytest tests/test_controllers.py -v`: `15 passed`.
