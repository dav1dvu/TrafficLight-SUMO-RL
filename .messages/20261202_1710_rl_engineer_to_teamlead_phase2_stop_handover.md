---
date: 2026-12-02 17:10:00
sender: rl_engineer
receiver: teamlead
priority: HIGH
status: COMPLETED
related_phase: Phase 2
---

# Phase 2 Stop & Handover Report (`rl_engineer`)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Báo cáo bàn giao trạng thái đầy đủ theo lệnh dừng sprint của người dùng (`#44`), bao gồm toàn bộ kết quả Phase 1 (đã được Gate 1 `APPROVED`), diễn biến Phase 2 (`task-158` `q_learning` `split` Cycle 01–20 và kích hoạt `EARLY_STOP_BAD`), kiểm kê checkpoint/log và khuyến nghị kỹ thuật để tiếp tục ở phiên sau.

## 2. Tổng Hợp Tiến Độ & Kết Quả Kỹ Thuật

### A. Phase 1 (Đã hoàn thành & được duyệt Gate 1)
1. **`controllers/max_pressure.py` (Method 1A — PressLight + Advanced-MP)**:
   - Sửa lỗi border-sink outflow (`border_sink_exit=True`, `outflow=0.0` cho làn thoát tự do).
   - Áp dụng Advanced-MP (`ref/paper/AdvancedMP_ICML2022.md`): pha GREEN dùng `lane_effective_pcu`, các pha RED chỉ dùng `lane_queues_pcu` (`speed < 0.1 m/s`).
   - Kiểm thử trên `VALIDATION_SEEDS=(9001, 9002)` (3,600s, `libsumo`, 0 collisions, 0 teleports):
     - Pure 1A (`mg=15, h=4, w=0`): `split/normal` Wait=245.94s (Thru=6753.5, Switches=150.0 vs FT 199.62s/6945.5/94.0); `split/peak` Wait=517.70s (Thru=10152.0, Switches=127.5 vs FT 534.54s/10063.0/83.0); `symmetric/normal` Wait=57.45s (Thru=7636.5, Switches=147.5 vs FT 54.28s/7652.5/118.0); `symmetric/peak` Wait=411.44s (Thru=11032.0, Switches=128.0 vs FT 439.10s/10605.0/98.0).
     - Thử nghiệm `waiting_time_weight=0.02` làm tăng số lần đổi pha (137–171) và xấu đi ở cả 4 chế độ nên không sử dụng.
2. **`controllers/q_learning.py` (Method 3B — Tabular 432 states)**:
   - Mở rộng không gian trạng thái lên `432` states (`(curr_ph, max_ph, curr_bin, gap_bin, dur_bin)` với `dur_bin` từ `obs[39]`), cập nhật docstring (`<=4.0, <=12.0`).
3. **`experiments/train_agents.py`**:
   - Thiết kế lại `_compute_eff_reward` thuần từ `info` tại nút giao (loại bỏ `pending_backlog` / `step_discounted_reward`).
   - Thêm `BalancedReplayBuffer` (tách `normal` / `peak`) + trì hoãn `epsilon` / `lr` decay; giữ `--max-episodes 0`.
   - Nâng cấp `EarlyStoppingMonitor` theo dõi riêng `normal`, `peak` và `mean` cho cả 2 nhánh (`EARLY_STOP_BAD` / `EARLY_STOP_CONVERGED`).
   - Sửa `update_training_log()` để lọc bỏ toàn bộ các dòng 36D cũ (`signal_mode == ""`, `asym`, `dynamic_wave`).

### B. Phase 2 (Đã chạy Job 1/4: `q_learning` `split`; 3 job còn lại chưa chạy)
- **`task-158`** (`$env:OMP_NUM_THREADS="1"; python -u experiments/train_agents.py --agent q_learning --signal-mode split --max-episodes 0 --workers 6`):
  - **Baseline FixedTime (`split`)**: `mean_wait=367.08s`, `mean_thru=8504.2 veh/h`.
  - **Diễn biến Cycle 01–20 (120 episodes, 3,600s/ep)**:
    - Cycle 01 (ep=6): `Eps=1.000`, `Cov=136/432 (31.5%)`, `TD=21.48`
    - Cycle 02 (ep=12): `Eps=0.750`, `Cov=155/432 (35.9%)`, `Val Wait=441.35s`, `Val Thru=7971 veh/h`, `ZeroStarve=False` (Best saved)
    - Cycle 04 (ep=24): `Eps=0.435`, `Cov=183/432 (42.4%)`, `Val Wait=456.6s`
    - Cycle 06 (ep=36): `Eps=0.257`, `Cov=193/432 (44.7%)`, `Val Wait=460.1s`
    - Cycle 08 (ep=48): `Eps=0.154`, `Cov=201/432 (46.5%)`, `Val Wait=444.68s`, `Val Thru=7910 veh/h`, `ZeroStarve=False` (Best saved)
    - Cycle 10 (ep=60): `Eps=0.093`, `Cov=207/432 (47.9%)`, `Val Wait=442.57s`, `Val Thru=7913 veh/h`, `ZeroStarve=False` (Best saved; `bad_streak=1/6`)
    - Cycle 12 (ep=72): `Eps=0.056`, `Cov=210/432 (48.6%)`, `Val Wait=464.3s` (`bad_streak=2/6`)
    - Cycle 14 (ep=84): `Eps=0.050`, `Cov=210/432 (48.6%)`, `Val Wait=449.2s` (`bad_streak=3/6`)
    - Cycle 16 (ep=96): `Eps=0.050`, `Cov=212/432 (49.1%)`, `Val Wait=436.15s`, `Val Thru=7927 veh/h`, `ZeroStarve=False` (Best saved; `bad_streak=4/6`)
    - Cycle 18 (ep=108): `Eps=0.050`, `Cov=212/432 (49.1%)`, `Val Wait=430.43s`, `Val Thru=7995 veh/h`, `ZeroStarve=False` (Best saved; `bad_streak=5/6`)
    - Cycle 20 (ep=120): `Eps=0.050`, `Cov=214/432 (49.5%)`, `TD=16.30`, `Val Wait=445.14s` vs base `367.08s`, `Val Thru=7929.2`, `ZeroStarve=False` -> **`EARLY_STOP_BAD`** (`normal`: `wait=316.83s, thru=6430.5, zero_starve=True`; `peak`: `wait=573.44s, thru=9428.0, zero_starve=False`).
  - **Các job Phase 2 chưa chạy**: `q_learning_symmetric`, `dqn_split`, `dqn_symmetric`.
  - **Background tasks**: Không còn task nền nào đang chạy (`task-158` đã thoát với code 1 lúc `17:06:30`, `task-265` đã được hủy sạch lúc `17:09:30`).

## 3. Sản Phẩm Bàn Giao / Artifacts
- Mã nguồn đã sửa (Phase 1):
  - [controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py)
  - [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py)
  - [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)
- Logs & Checkpoints:
  - [results/training_log.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log.csv): 228 dòng sạch (120 dòng `Q-Learning/split` từ `task-158` + 108 dòng `DQN/split` từ trước sprint; toàn bộ dòng 36D cũ đã được dọn).
  - [results/training_log_q_split.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log_q_split.csv): 120 dòng Cycle 01–20 của `task-158`.
  - [models/saved_models/q_learning_split.npz](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/q_learning_split.npz) (và `q_learning_trained.npz`): checkpoint Cycle 18 (`02/12/2026 16:53`, 432 states, chưa đạt baseline).
  - `models/saved_models/dqn_split.pt`, `dqn_trained.pt` (`12:20`) và `dqn_symmetric.pt` (`11:32`): checkpoint cũ trước sprint (chưa train lại).
  - Báo cáo `EARLY_STOP_BAD`: [.messages/20261202_1006_rl_engineer_to_teamlead_early_stop_bad_q_learning_split.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261202_1006_rl_engineer_to_teamlead_phase2_stop_handover.md).

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check controllers/max_pressure.py controllers/q_learning.py experiments/train_agents.py`: All checks passed.
- `task-158` log: `C:/Users/Admin/.gemini/antigravity-cli/brain/4e30dd6b-a411-4f5f-8949-4507500a01d0/.system_generated/tasks/task-158.log`.

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
**Chẩn đoán nguyên nhân `EARLY_STOP_BAD` trên `Q-Learning/split` trước khi resume Phase 2**:
1. **Bất đối xứng Semi-MDP trong `_compute_eff_reward`**: `dt_stay = 5s` nhưng `dt_switch = 18s`. Thành phần `-0.5 * next_q_pcu` hiện chỉ trừ 1 lần mỗi bước thay vì nhân theo `dt / 5.0`, khiến hành động đổi pha (`18s`) chịu phạt hàng đợi mỗi giây rẻ hơn `3.6x` so với giữ pha (`5s`) -> agent có xu hướng đổi pha liên tục (`ZeroStarve=False` ở `peak`). Cần nhân thành phần queue penalty theo `dt / 5.0` (hoặc dùng thuần `wait_delta = prev_wait - next_wait` trừ `switch_pen + yellow_pen`).
2. **Độ phủ trạng thái 432 states**: `epsilon_decay=0.9998` làm `Eps` giảm về `0.05` ngay tại Cycle 13 khi độ phủ mới đạt `48.6%` (`210/432`). Cần làm chậm `epsilon_decay` (ví dụ `0.99992` hoặc giữ `cycle > 3`) để khám phá đủ 432 states trước khi khai thác.
3. Sau khi chỉnh 2 điểm trên trong `experiments/train_agents.py`, chạy tuần tự lại cả 4 job Phase 2: `q_learning_split`, `q_learning_symmetric`, `dqn_split`, `dqn_symmetric`.
