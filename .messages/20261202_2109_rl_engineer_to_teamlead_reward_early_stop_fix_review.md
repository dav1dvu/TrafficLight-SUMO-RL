---
date: 2026-12-02 21:09:45
sender: rl_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 2
---

# Review Request: Little's Law Semi-MDP Reward & EarlyStoppingMonitor / Schedule Fixes (`experiments/train_agents.py`)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Khắc phục 2 điểm kỹ thuật theo yêu cầu `#50` trong `experiments/train_agents.py` (không sửa `controllers/max_pressure.py`, `controllers/q_learning.py`, `env/sumo_env.py`, và chưa chạy Phase 2 training).

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **`_compute_eff_reward` (`experiments/train_agents.py`)**:
   - Loại bỏ hoàn toàn `wait_delta = prev_wait - next_wait` và `pending_backlog`.
   - Áp dụng Little's Law từ hàng đợi cục bộ quan sát được (`total_queue_pcu + 0.1 * total_queue`, lấy trung bình đầu–cuối bước), tích phân theo đúng thời lượng Semi-MDP `dt` với chiết khấu 1s `gamma_1s = gamma ** (1.0 / 5.0)`: `disc_integral = (1 - gamma_1s**dt) / (1 - gamma_1s)`.
   - Cộng phạt đèn vàng `0.5 * step_yellow_time_s` và `switch_penalty=5.0` (khi chuyển pha), nhân `reward_scale=0.01`, đảm bảo chặt chẽ `eff_reward <= 0.0` ở mọi trạng thái và `switch` (18s) chịu chi phí hàng đợi + đèn vàng tỷ lệ theo `dt` so với `stay` (5s).
2. **`EarlyStoppingMonitor` & Lịch trình Exploration/LR (`experiments/train_agents.py`)**:
   - `EarlyStoppingMonitor.step()`: Theo dõi `best_any_wait` / `best_any_regime_waits`; khi chưa vượt `FixedTime`, chỉ tăng `bad_streak` nếu agent KHÔNG còn cải thiện `>= min_delta` (`1.5s`) so với tốt nhất trước đó (không dừng sớm khi `Val Wait` vẫn đang giảm rõ rệt). Thêm dung sai 5% (`wait <= 1.05 * base_wait`, `thru >= 0.98 * base_thru`) cho nhánh `EARLY_STOP_BAD` trên `normal` mà không hạ chuẩn `best_wait` / `EARLY_STOP_CONVERGED`.
   - `train_q_learning()`: Làm chậm `epsilon_decay` từ `0.9998` xuống `0.9999` cho không gian 432 trạng thái (1,728 cặp `(s, a)`).
   - `train_dqn()`: Trì hoãn `lr` decay đến khi `cycle >= warmup_cycles and agent.epsilon <= 0.20`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check .`: **All checks passed!** (0 errors).
- Kiểm tra `_compute_eff_reward`: `stay=-1.1408`, `switch=-4.0661`, `zero=0.0000` (luôn `<= 0.0`, tỷ lệ theo `dt`).
- Kiểm tra `EarlyStoppingMonitor`: cải thiện `75 -> 70 -> 65` trả về `improving_below_baseline` (không tăng `bad_streak`), đi ngang `65 -> 65 -> 65` kích hoạt `EARLY_STOP_BAD` sau `patience_bad=2`.

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Lưu ý cho `qa_engineer`: `test_early_stopping_monitor_two_branches` trong `tests/test_controllers.py` (`60 -> 55 -> 52` kỳ vọng `EARLY_STOP_BAD`) cần cập nhật thành chuỗi không cải thiện (vd `60 -> 60 -> 60`) để khớp logic mới.
- Chờ duyệt trước khi chạy lại Phase 2 training.
