---
date: 2026-12-02 14:55:30
sender: rl_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1
---

# Phase 1 Gate 1 Review Request: MaxPressure (1A), Q-Learning (3B, 432 States), and RL Training Pipeline

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Hoàn thành các nâng cấp Phase 1 cho 3 file thuộc quyền sở hữu của `rl_engineer` trên nhánh `main` (giữ nguyên toàn bộ phạm vi bảo vệ `net/`, `scenarios/`, `env/sumo_env.py`, `controllers/fixed_time.py`, `latex/`), kèm kiểm thử `MaxPressureController` (1A) trên `VALIDATION_SEEDS=(9001, 9002)` (3,600s, `libsumo`, `OMP_NUM_THREADS=1`).

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **`controllers/max_pressure.py` (Method 1A — PressLight + Advanced-MP)**:
   - **Border-sink outflow fix**: Thêm `border_sink_exit: bool = True` (mặc định `True`); không trừ `outflow_lane_pcu` của các làn thoát tự do (border sink) ở nút giao đơn lẻ (`outflow = 0.0`).
   - **Advanced-MP (`ref/paper/AdvancedMP_ICML2022.md`)**: Pha đang GREEN dùng `lane_effective_pcu` (bảo vệ đoàn xe đang xả, tránh cắt pha sớm); các pha RED chỉ dùng `lane_queues_pcu` (`speed < 0.1 m/s`) để xe ở xa không kích hoạt đổi pha giả.
   - **Calibration & waiting_time_weight**: Thêm tùy chọn `waiting_time_weight: float = 0.0` (mặc định `0.0` = pure 1A). Kết quả thực nghiệm trên `(9001, 9002)` cho thấy `waiting_time_weight=0.02` làm tăng số lần đổi pha (137–171) và tăng thời gian chờ ở cả 4 chế độ, nên giữ nguyên pure 1A (`min_green=15.0, hysteresis=4.0, waiting_time_weight=0.0`).
2. **`controllers/q_learning.py` (Method 3B — Tabular 432 states)**:
   - Mở rộng rời rạc hóa thêm `dur_bin` (3 mức thời lượng xanh hiện tại từ `obs[39]`: `<=20s`, `<=40s`, `>40s`) thành `(curr_ph, max_ph, curr_bin, gap_bin, dur_bin)` => `4 * 4 * 3 * 3 * 3 = 432` trạng thái (`NUM_STATES = 432`).
   - Cập nhật docstring (`<=4.0, <=12.0` PCU và tài liệu hóa `dur_bin`).
   - Giữ nguyên save/load `q_table` `(432, 4)`, `visit_counts` `(432, 4)`, `signal_mode`, và đồng bộ `visit_counts` qua rollout workers trong `train_agents.py`.
3. **`experiments/train_agents.py`**:
   - **Redesign `eff_reward`** (`_compute_eff_reward`): Loại bỏ hoàn toàn `pending_backlog` / `step_discounted_reward`; tính thuần từ chỉ số quan sát được tại nút giao (`total_waiting_time` delta `prev_wait - next_wait`, `total_queue_pcu`, `step_yellow_time_s`, `switch_penalty=15.0`, `reward_scale=0.01`).
   - **Regime balancing**: Thêm `BalancedReplayBuffer` tách buffer theo `normal` và `peak` cho DQN để `peak` không lấn át `normal`; trì hoãn suy giảm `epsilon` (`cycle > 1` cho Q-Learning, `cycle > 2` với `cycle_eps_decay=0.78` cho DQN) và `lr` (`cycle >= warmup_cycles`). Giữ mặc định `--max-episodes 0`.
   - **2-regime `EarlyStoppingMonitor` & checkpoint selection**: Theo dõi riêng `normal` và `peak` cùng `mean` (`by_regime` trong `_score_validation` và `measure_fixed_time_baseline`); checkpoint tốt nhất và cả 2 nhánh `EARLY_STOP_BAD` / `EARLY_STOP_CONVERGED` đều kiểm tra ổn định trên cả 2 chế độ.
   - **Clean `update_training_log()`**: Lọc bỏ các dòng 36D cũ (`signal_mode == ""` hoặc `scenario` ngoài `normal`/`peak`) và chuẩn hóa `replace_keys` theo `signal_mode`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py)
- [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py)
- [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check controllers/max_pressure.py controllers/q_learning.py experiments/train_agents.py`: **All checks passed!**
- `QLearningController` 432-state unit check: `NUM_STATES == 432`, `q_table.shape == (432, 4)`, `visit_counts.shape == (432, 4)`, `dur_bin` mapping `(0, 1, 2)` PASSED.
- **MaxPressure (1A) Calibration trên `VALIDATION_SEEDS=(9001, 9002)` (3,600s, `libsumo`, 0 collisions, 0 teleports)**:

| Config | Mode | Scenario | Wait (s) | Thru (veh/h) | Switches |
|---|---|---|---:|---:|---:|
| FixedTime | split | normal | 199.62 | 6945.5 | 94.0 |
| FixedTime | split | peak | 534.54 | 10063.0 | 83.0 |
| FixedTime | symmetric | normal | 54.28 | 7652.5 | 118.0 |
| FixedTime | symmetric | peak | 439.10 | 10605.0 | 98.0 |
| MP_1A (`mg=15, h=4, w=0`) | split | normal | 245.94 | 6753.5 | 150.0 |
| MP_1A (`mg=15, h=4, w=0`) | split | peak | 517.70 | 10152.0 | 127.5 |
| MP_1A (`mg=15, h=4, w=0`) | symmetric | normal | 57.45 | 7636.5 | 147.5 |
| MP_1A (`mg=15, h=4, w=0`) | symmetric | peak | 411.44 | 11032.0 | 128.0 |
| MP_1A (`mg=15, h=8, w=0`) | split | normal | 237.18 | 6793.5 | 135.5 |
| MP_1A (`mg=15, h=8, w=0`) | split | peak | 514.88 | 10074.5 | 130.0 |
| MP_1A (`mg=15, h=8, w=0`) | symmetric | normal | 73.32 | 7518.0 | 136.0 |
| MP_1A (`mg=15, h=8, w=0`) | symmetric | peak | 403.91 | 11098.0 | 124.5 |
| MP_1A (`mg=20, h=8, w=0`) | split | normal | 238.93 | 6793.5 | 120.0 |
| MP_1A (`mg=20, h=8, w=0`) | split | peak | 509.86 | 10104.5 | 131.0 |
| MP_1A (`mg=20, h=8, w=0`) | symmetric | normal | 67.53 | 7534.0 | 127.5 |
| MP_1A (`mg=20, h=8, w=0`) | symmetric | peak | 410.68 | 11109.0 | 117.0 |
| MP_1A (`mg=15, h=8, w=0.02`) | split | normal | 246.18 | 6762.5 | 171.0 |
| MP_1A (`mg=15, h=8, w=0.02`) | split | peak | 531.40 | 9902.0 | 137.0 |
| MP_1A (`mg=15, h=8, w=0.02`) | symmetric | normal | 68.77 | 7533.0 | 160.0 |
| MP_1A (`mg=15, h=8, w=0.02`) | symmetric | peak | 419.48 | 10922.5 | 140.0 |

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Đề nghị `qa_engineer` cập nhật `tests/test_controllers.py` (đặc biệt `NUM_STATES == 432` và các assertion của `MaxPressureController` 1A) và review Gate 1 cùng `teamlead`.
- Chờ `APPROVED` cho Gate 1 trước khi bắt đầu Phase 2 full training cho 4 checkpoints (`q_learning_split`, `q_learning_symmetric`, `dqn_split`, `dqn_symmetric`).
