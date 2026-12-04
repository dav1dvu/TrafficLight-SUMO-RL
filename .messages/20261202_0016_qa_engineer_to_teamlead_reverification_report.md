---
date: 2026-12-02 00:16:30
sender: qa_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 4
---

# QA Re-Verification Report: SUMO 5x3 + FixedTimeController

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Hoàn tất bộ kiểm thử tự động (`pytest -v`) và kiểm tra tĩnh (`ruff check .`) cho đợt tái kiểm định SUMO 5x3 (`obs_dim=40`) và `FixedTimeController` trên nhánh `main` (bao gồm cả phần bổ sung cho Final Closure Sprint).
- Dọn dẹp file `.messages/REVIEW_REQUEST_qa_engineer.md` sai quy chuẩn đặt tên theo `.messages/PROTOCOL.md`.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py):
   - Cập nhật docstring đầu file phản ánh chính xác kiến trúc 5x3/40D cho `FixedTimeController` và 36D legacy cho 3 bộ điều khiển chưa migrate (`MaxPressureController`, `QLearningController`, `DQNController`).
   - Kiểm tra `obs_dim == 40` cho `FixedTimeController` (36 cho 3 controller legacy) và đồng bộ 4 preset `PRESET_PHASE_DURATIONS` (`split`/`symmetric` x `normal`/`peak`).
   - Bổ sung `test_fixed_time_act_excludes_yellow_time_from_green_duration`, `test_fixed_time_act_fallback_when_info_none_or_missing_step_time`, và `test_fixed_time_non_multiple_durations_in_sumo_env` (`{0: 18.0, 1: 22.0, 2: 18.0, 3: 22.0}` xác minh `env.current_phase_time >= configured_green_time`).
   - Khôi phục tích hợp 100 bước trên `SumoIntersectionEnv` cho `FixedTimeController` ở cả 2 chế độ `split` và `symmetric` (`next_obs.shape == (40,)`); đánh dấu `@pytest.mark.skip(reason="Pending 5x3/40D migration")` cho 3 controller legacy.
2. [tests/test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_phase1.py):
   - Khôi phục kiểm tra `lane_targets` cho toàn bộ 16 làn (`N2J0_4 -> J02E_2`, `S2J0_4 -> J02W_2`, `E2J0_1 -> J02W_1`, `W2J0_1 -> J02E_1`, v.v.).
   - Tách rõ kiểm tra tỷ lệ trục `60/40` cho `normal`/`peak` so với `55/45` cho `asym` và `~0.585` cho `dynamic_wave`.
   - Tham số hóa `test_rtor_proceeds_when_clear_and_yields_when_blocked` và `test_phase1_300s_smoke_and_multi_scenario` cho cả `split` và `symmetric`.
3. [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py):
   - Khôi phục `test_symmetric_signal_mode_phases` xác nhận `env.signal_mode == "symmetric"`, `env.program_id == "symmetric_4phase"`, và chuyển pha qua `("NS_STRAIGHT", "NS_LEFT", "EW_STRAIGHT", "EW_LEFT")`.
4. [tests/test_benchmark_metrics.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_benchmark_metrics.py):
   - Bổ sung `TestFixedTime5x3BenchmarkOutputs`: kiểm tra `experiments.run_benchmark.run_benchmark_matrix()` ném `RuntimeError` (`obs_dim=40`) và xác thực tính toàn vẹn của `results/fixed_time_5x3_raw.csv` (20 dòng, 0 NaN, 0 va chạm, 0 teleport), `results/fixed_time_5x3_summary.csv` (4 dòng), và `results/fixed_time_5x3_summary.md` (đầy đủ cột `System Wait (s)`, `Pending End`, `Wait N/S/E/W (s)`).

## 3. Sản Phẩm Bàn Giao / Artifacts
- [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py)
- [tests/test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_phase1.py)
- [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py)
- [tests/test_benchmark_metrics.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_benchmark_metrics.py)
- Đã xóa `.messages/REVIEW_REQUEST_qa_engineer.md`.

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check .`: `All checks passed!` (0 lỗi).
- `pytest -v`: `63 passed, 3 skipped in 48.02s` (0 failed).
  - 3 test bị skip có chủ đích: `test_controller_100_steps_in_sumo_env` cho `MaxPressureController`, `QLearningController`, `DQNController` (`Pending 5x3/40D migration`).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Đề nghị `@teamlead` duyệt `APPROVED` cho hạng mục kiểm thử QA của đợt tái kiểm định 5x3 + `FixedTimeController`.
