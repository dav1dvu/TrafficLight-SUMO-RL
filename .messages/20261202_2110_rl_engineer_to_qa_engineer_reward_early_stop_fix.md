---
date: 2026-12-02 21:10:00
sender: rl_engineer
receiver: qa_engineer
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 2
---

# Review Request: Semi-MDP Reward, EarlyStoppingMonitor & Schedules (`experiments/train_agents.py`)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Khắc phục nguyên nhân gây `EARLY_STOP_BAD` trên `Q-Learning/split` (`task-158`) và chuẩn bị cho Phase 2 training/benchmark theo đúng yêu cầu của Team Lead (không chạm vào các module ngoài phạm vi sở hữu, không chạy full Phase 2 training hay Phase 3 benchmark).

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **`_compute_eff_reward` (`experiments/train_agents.py:L572-610`, call sites `L739-748`, `L852-861`)**:
   - Loại bỏ hoàn toàn `wait_delta = prev_wait - next_wait` và không dùng `pending_backlog`.
   - Tính trung bình tốc độ hàng đợi quan sát cục bộ tại nút giao (`total_queue_pcu + 0.1 * total_queue` đầu/cuối bước), tích phân theo thời lượng Semi-MDP thực tế `eff_dt` bằng `disc_integral = (1.0 - (gamma_1s ** eff_dt)) / (1.0 - gamma_1s)` với `gamma_1s = float(gamma) ** (1.0 / 5.0)`.
   - Cộng phạt đèn vàng `0.5 * step_yellow_time_s` và `switch_penalty` (`5.0` khi `action != prev_phase`), nhân `reward_scale`, và đảm bảo `eff_reward <= 0.0` (`min(0.0, ...)`).
2. **`EarlyStoppingMonitor.step()` (`experiments/train_agents.py:L184-340`)**:
   - Theo dõi `best_any_wait` và `best_any_regime_waits` xuyên suốt cả warmup và post-warmup.
   - Chỉ tăng `bad_streak` khi agent đồng thời không đạt ngưỡng baseline và không còn cải thiện có ý nghĩa (`>= min_delta`) so với `best_any_wait` / `best_any_regime_waits`.
   - Cho phép dung sai nhỏ trên regime `normal` (`bad_wait_tol = 1.05`, `bad_thru_tol = 0.98`) riêng cho điều kiện `EARLY_STOP_BAD` khi `mean_wait` tổng và `peak` vượt baseline, giữ nguyên ngưỡng chuẩn chặt cho `best_wait` và `EARLY_STOP_CONVERGED`.
3. **Lịch Exploration & LR (`experiments/train_agents.py:L1048`, `L1375`)**:
   - `train_q_learning()`: `epsilon_decay=0.9999` (phù hợp không gian 432 states / 1,728 cells).
   - `train_dqn()`: chỉ giảm `lr` khi `cycle >= warmup_cycles and agent.epsilon <= 0.20`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check experiments/train_agents.py`: `All checks passed!`
- `python -m py_compile experiments/train_agents.py`: exit code 0.
- Smoke test `_compute_eff_reward`: `r_stay= -0.7812`, `r_sw= -2.8049` (`r_sw < r_stay <= 0.0`).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Đề nghị `@qa_engineer` viết/cập nhật unit tests cho `_compute_eff_reward`, `EarlyStoppingMonitor.step()`, và các tham số schedule trong `experiments/train_agents.py`, sau đó xác nhận kết quả kiểm thử.
