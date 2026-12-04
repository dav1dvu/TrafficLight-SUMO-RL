---
date: 2026-12-02 01:40:00
sender: qa_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1..3
---

# QA & Reproducibility Verification Report (5x3 Clockwise `split_4phase`, 2-Abreast SL2015, `normal`/`peak`-Only)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Cập nhật bộ kiểm thử tự động (`tests/*`) và script kiểm toán tái lập (`scripts/verify_reproducibility.py`) theo cấu hình mới trên nhánh `main`:
  1. `split_4phase` theo chiều kim đồng hồ (`0: NORTH_ALL`, `1: EAST_ALL`, `2: SOUTH_ALL`, `3: WEST_ALL`).
  2. Chỉ giữ 2 kịch bản chuẩn `normal` và `peak` (loại bỏ `asym`, `dynamic_wave`).
  3. Kiểm chứng mô hình sublane SL2015 cho xe máy chạy/xếp hàng 2 xe song song trên 1 làn 3.2m với `collisions == 0` và `teleports == 0`.
  4. Đồng bộ `PRESET_PHASE_DURATIONS` trong `tests/test_controllers.py` và ràng buộc dữ liệu `results/fixed_time_5x3_*` trong `tests/test_benchmark_metrics.py`.
- Chạy nghiệm thu toàn diện sau khi `traffic_env`, `rl_engineer`, và `benchmark_analyst` hoàn thành.

## 2. Nội Dung / Thay Đổi Kỹ Thuật (Technical Content)
1. [tests/test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_phase1.py):
   - Đặt `CANONICAL_SCENARIOS = ["normal", "peak"]`, giữ kiểm tra tỷ lệ trục `abs(ns_share - 0.60) <= 0.02` cho cả `normal` và `peak`, và thu gọn `test_phase1_300s_smoke_and_multi_scenario` chỉ kiểm tra `["peak"]` sau `normal`.
   - Cập nhật `test_network_topology_and_signal_links` kiểm tra đúng thứ tự clockwise mới của `split_4phase`: `split_p[0]=NORTH_ALL`, `split_p[2]=EAST_ALL` (`G` tại `5..7`, `s` tại `0,8,13`), `split_p[4]=SOUTH_ALL`, `split_p[6]=WEST_ALL` (`G` tại `13..15`, `s` tại `0,5,8`).
   - Bổ sung `test_motorcycles_two_abreast_in_single_lane`: chạy SUMO SL2015 (`--lateral-resolution 0.8`, `scenarios/scenario_normal.rou.xml`) kiểm chứng có ít nhất 2 xe máy đi/xếp hàng song song trong cùng 1 làn 3.2m (`abs(x1 - x2) < 1.5`, `abs(lat1 - lat2) > 0.2`, `len >= 2`) với `collisions == 0` và `teleports == 0`.
2. [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py):
   - Cập nhật `test_step_execution_and_phase_switching` kiểm tra `NORTH_ALL` -> `EAST_ALL` (action 1) -> `SOUTH_ALL` -> `WEST_ALL` (action 3).
   - Cập nhật `test_scenario_switching` chỉ parametrize `["peak"]`.
   - Cập nhật `Policy B` trong `test_semi_mdp_reward_integration_prevents_switch_bias` thành chu kỳ 4 pha `[0]*3 + [1] + [2]*2 + [3]` (phục vụ cả 4 hướng dưới lưu lượng 2-abreast).
3. [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py):
   - Đồng bộ `PRESET_PHASE_DURATIONS` trong `test_fixed_time_webster_default_durations` và `test_fixed_time_save_load_and_sumo_env_dual_mode`:
     - `split/normal`: `{0: 30.0, 1: 40.0, 2: 30.0, 3: 40.0}`
     - `split/peak`: `{0: 45.0, 1: 35.0, 2: 45.0, 3: 35.0}`
     - `symmetric/normal`: `{0: 25.0, 1: 20.0, 2: 15.0, 3: 50.0}`
     - `symmetric/peak`: `{0: 45.0, 1: 20.0, 2: 15.0, 3: 55.0}`
   - Giữ nguyên 3 intentional skips (`Pending 5x3/40D migration`) cho `MaxPressureController`, `QLearningController`, `DQNController`.
4. [tests/test_benchmark_metrics.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_benchmark_metrics.py) & [scripts/verify_reproducibility.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py):
   - Bổ sung kiểm tra `set(df_raw["scenario"]) == {"normal", "peak"}` và `set(df_raw["signal_mode"]) == {"split_4phase", "symmetric_4phase"}` trong `TestFixedTime5x3BenchmarkOutputs`.
   - Loại bỏ các tham chiếu `asym` và `dynamic_wave` trong `scripts/verify_reproducibility.py` (chỉ giữ `normal`, `peak`).

## 3. Sản Phẩm Bàn Giao / Artifacts
- [tests/test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_phase1.py)
- [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py)
- [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py)
- [tests/test_benchmark_metrics.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_benchmark_metrics.py)
- [scripts/verify_reproducibility.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
1. **`pytest -v`**:
   - Kết quả: **`60 passed, 3 skipped in 41.57s`** (`0 failed`).
   - 3 ca skip có chủ đích cho 36D legacy controllers (`MaxPressureController`, `QLearningController`, `DQNController`) trong `test_controller_100_steps_in_sumo_env`.
2. **`ruff check .`**:
   - Kết quả: **`All checks passed!`** (0 errors).
3. **`python scripts/run_gui.py --no-gui --signal-mode split`** (3,600s, seed=42):
   - Exit code `0`, hoàn thành `476 buoc (split) va giai phong TraCI an toan` (tới `Step 3602s`).
   - Thứ tự pha ghi nhận trên log: `Pha 0: Nhanh Bac Toan phan (NORTH_ALL)` -> `Pha 1: Nhanh Dong Toan phan (EAST_ALL)` -> `Pha 2: Nhanh Nam Toan phan (SOUTH_ALL)` -> `Pha 3: Nhanh Tay Toan phan (WEST_ALL)`.
4. **`python scripts/run_gui.py --no-gui --signal-mode symmetric`** (3,600s, seed=42):
   - Exit code `0`, hoàn thành `414 buoc (symmetric) va giai phong TraCI an toan` (tới `Step 3604s`).
   - Thứ tự pha ghi nhận trên log: `Pha 0: Bac-Nam Di thang (NS_STRAIGHT)` -> `Pha 1: Bac-Nam Re trai (NS_LEFT)` -> `Pha 2: Dong-Tay Di thang (EW_STRAIGHT)` -> `Pha 3: Dong-Tay Re trai (EW_LEFT)`.
5. **`git status --short` & `git diff --stat`**:
   - Xác nhận các file bị cấm chạm (`controllers/max_pressure.py`, `controllers/q_learning.py`, `controllers/dqn.py`, `experiments/train_agents.py`, `latex/`) hoàn toàn nguyên vẹn, không có thay đổi.

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Toàn bộ cổng kiểm thử, lint, mô phỏng headless 3,600s và kiểm tra phạm vi file đã đạt 100%. Sẵn sàng cho `teamlead` / `coordinator` duyệt `APPROVED` và đóng sprint.
