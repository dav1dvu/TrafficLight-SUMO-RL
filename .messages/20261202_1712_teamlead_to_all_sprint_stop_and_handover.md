---
date: 2026-12-02 17:12:30
sender: teamlead
receiver: all
priority: HIGH
status: COMPLETED
related_phase: Phase 1 -> Phase 2 (Stopped at Job 1/4)
---

# Biên Bản Dừng Sprint, Cập Nhật Tiến Độ & Bàn Giao (5x3 40D Convergence & Benchmark Sprint)

## 1. Tóm Tắt Trạng Thái Dừng
- **Lý do dừng:** Theo chỉ thị dừng của người dùng kết hợp với việc tác vụ `q_learning` (`split_4phase`) chạm ngưỡng `EARLY_STOP_BAD` tại Cycle 20 (`ep=120`).
- **Tác vụ nền:** Không còn tiến trình nào đang chạy (`task-158` đã thoát ở Cycle 20; `task-265` đã hủy sạch).
- **Phạm vi bảo vệ:** `net/`, `scenarios/`, `env/sumo_env.py`, `controllers/fixed_time.py`, `latex/` được xác nhận nguyên vẹn (`git status --short`).

## 2. Tiến Độ Chi Tiết Theo Từng Pha

### Pha 1: Sửa Thuật Toán, Hậu Kỳ & Unit Tests — **HOÀN TẤT & ĐÃ DUYỆT GATE 1**
- **`rl_engineer`** ([`.messages/20261202_1455_rl_engineer_to_teamlead_phase1_gate1_review.md`](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261202_1455_rl_engineer_to_teamlead_phase1_gate1_review.md)):
  - [`controllers/max_pressure.py`](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py): Sửa điều kiện biên `border_sink_exit=True` (outflow=0), áp dụng Advanced-MP (`lane_effective_pcu` cho pha đang xanh, `lane_queues_pcu` cho pha đang đỏ). Hiệu chỉnh trên `VALIDATION_SEEDS=(9001, 9002)` với `min_green=15, hysteresis=4, wait_weight=0` giảm over-switching từ 180–190 xuống 127.5–150.0; peak wait: `split` 517.70s vs FT 534.54s, `symmetric` 411.44s vs FT 439.10s, `sym/normal` 57.45s vs FT 54.28s.
  - [`controllers/q_learning.py`](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py): Nâng cấp không gian trạng thái lên 432 states (`dur_bin` từ `obs[39]`), cập nhật docstring, xác minh shape `(432, 4)` cho `q_table` và `visit_counts`.
  - [`experiments/train_agents.py`](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py): Loại bỏ `pending_backlog` khỏi `eff_reward`, bổ sung `BalancedReplayBuffer` + lùi decay `epsilon`/`lr`, nâng cấp `EarlyStoppingMonitor` 2 nhánh theo `normal` & `peak`, làm sạch `update_training_log()` xóa các dòng 36D cũ.
- **`benchmark_analyst`**:
  - [`analysis/export_tables_and_stats.py`](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py): Vá thiếu cột `|` Cohen's d ở `_format_paired_row` (`L636`).
  - [`analysis/visualize.py`](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py): Lọc chặt `signal_mode` hợp lệ (`split_4phase`, `symmetric_4phase`) trong `plot_fig6_rl_learning_curves`.
- **`qa_engineer`**:
  - [`tests/test_controllers.py`](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py): Cập nhật đồng bộ theo MaxPressure 1A, Q-Learning 432 states và `EarlyStoppingMonitor` 2 nhánh.
- **Gate 1:** Đã phê duyệt tại [`.messages/20261202_1458_teamlead_to_all_gate1_approved_start_phase2.md`](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261202_1458_teamlead_to_all_gate1_approved_start_phase2.md).

### Pha 2: Tái Huấn Luyện 4 Checkpoint 40D/5x3 — **DỪNG TẠI JOB 1/4 (`EARLY_STOP_BAD`)**
- **Job 1/4 (`q_learning_split.npz`)**: Chạy đến Cycle 20 (`ep=120`), độ phủ `214/432 (49.5%)`.
  - Best checkpoint lưu tại Cycle 18 (`Val Wait=430.43s`, `Val Thru=7995 veh/h`, `ZeroStarve=False` so với Fixed-Time `367.08s` / `8504.2`).
  - Kích hoạt `EARLY_STOP_BAD` tại Cycle 20 (`Val Wait=445.14s`: `normal=316.83s, zero_starve=True`; `peak=573.44s, zero_starve=False`).
  - Chi tiết & khuyến nghị kỹ thuật của `rl_engineer` xem tại [`.messages/20261202_1710_rl_engineer_to_teamlead_phase2_stop_handover.md`](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261202_1710_rl_engineer_to_teamlead_phase2_stop_handover.md).
- **Jobs 2–4 (`q_learning_symmetric.npz`, `dqn_split.pt`, `dqn_symmetric.pt`)**: Chưa khởi chạy.

### Pha 3: Benchmark 80 Lượt, Bảng/Biểu Đồ & Nghiệm Thu Cuối — **CHƯA THỰC HIỆN**
- Đang chờ hoàn thành 4 checkpoint Pha 2.

## 3. Logs, Checkpoints & Kiểm Chứng Hiện Trạng
- **Training Logs:**
  - [`results/training_log.csv`](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log.csv): 228 dòng chuẩn 5x3 (đã xóa toàn bộ dòng 36D cũ).
  - [`results/training_log_q_split.csv`](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log_q_split.csv): 120 dòng log chi tiết `q_learning_split`.
- **Checkpoints:**
  - [`models/saved_models/q_learning_split.npz`](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/q_learning_split.npz) (Cycle 18 — chưa đạt baseline Fixed-Time).
- **Kiểm chứng QA sau khi dừng:**
  - `ruff check .`: 0 errors.
  - `pytest tests/test_controllers.py -v`: 33/33 passed (0 failed, 0 skipped).

## 4. Khuyến Nghị Khi Nối Lại
1. Xem xét đề xuất của `rl_engineer` trong [`.messages/20261202_1710_rl_engineer_to_teamlead_phase2_stop_handover.md`](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261202_1710_rl_engineer_to_teamlead_phase2_stop_handover.md) về việc scale `-0.5 * next_q_pcu` theo `dt / 5.0` trong `_compute_eff_reward` và làm chậm `epsilon_decay` cho không gian 432 states trước khi chạy lại Pha 2.
2. Sau khi 4 checkpoint đạt chuẩn, tiếp tục Pha 3 (`run_benchmark.py` 80 lượt -> `export_tables_and_stats.py` -> `visualize.py` -> `qa_engineer` Verification Gate).
