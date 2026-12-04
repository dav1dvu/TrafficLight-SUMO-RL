---
date: 2026-12-02 06:07:00
sender: qa_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1..3
---

# QA Patch Verification Report (Reproducibility Audit, Full-Horizon 2-Abreast Test, Benchmark Guard)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Hoàn thiện 3 hạng mục vá lỗi kiểm thử và kiểm toán tái lập theo yêu cầu trên nhánh `main`:
  1. Cập nhật `scripts/verify_reproducibility.py` sang chuẩn `5x3` (`40D` cho `FixedTimeController`, `normal`/`peak`-only, kiểm tra `results/fixed_time_5x3_*`, skip rõ ràng 3 controller còn ở `36D` để thoát `exit code 0`).
  2. Nâng cấp `tests/test_phase1.py::test_motorcycles_two_abreast_in_single_lane` chạy đủ `300s` (không break sớm), kiểm chứng 2 xe máy song song trong làn (`|lat| <= 1.25`, `0 <= long_j - long_i < 1.9`, `|lat_i - lat_j| >= 0.85`) xuất hiện trên cả **trục N-S** và **trục E-W**, và số xe máy trong lát cắt `< 1.9m` không vượt quá `2`.
  3. Cập nhật `tests/test_benchmark_metrics.py::TestBenchmarkDataIntegrity.benchmark_df` không còn phụ thuộc `"dynamic_wave"` mà phân biệt rõ legacy `5x2` (`80` dòng, 4 kịch bản) và `5x3` mới (`40` dòng, 2 kịch bản `["normal", "peak"]`).

## 2. Nội Dung / Thay Đổi Kỹ Thuật (Technical Content)
1. [scripts/verify_reproducibility.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py):
   - Stage 1: Cập nhật mô tả `5x3` (`70% Moto / 25% Car / 5% Bus`), 2 kịch bản `normal`/`peak`, thay `"fig5_dynamic_wave_and_peak_dynamics.png"` bằng `"fig5_peak_dynamics.png"` (đánh dấu các dataset/figure 4-thuật-toán cũ là tùy chọn chờ 40D migration), và bổ sung kiểm tra bắt buộc cho `results/fixed_time_5x3_raw.csv` (20 dòng, 0 NaN, `collisions=0`, `teleports=0`, `scenario={"normal","peak"}`, `signal_mode={"split_4phase","symmetric_4phase"}`), `results/fixed_time_5x3_summary.csv` (4 dòng), `results/fixed_time_5x3_summary.md`.
   - Stage 2: Chạy vòng lặp `40D` mặc định cho `FixedTimeController` trên cả 2 chế độ (`split`, `symmetric`) x 2 kịch bản (`normal`, `peak`) với `seed=42`, 0 va chạm, 0 teleport; đồng thời `[SKIP]` rõ ràng `Max-Pressure`, `Q-Learning`, `DQN` (đang ở `obs_dim=36`).
2. [tests/test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_phase1.py):
   - `test_motorcycles_two_abreast_in_single_lane`: Bỏ early `break`, chạy đủ `300` bước mô phỏng (`scenario_normal.rou.xml`, `--lateral-resolution 0.8`), kiểm tra `collisions == 0`, `teleports == 0`, xác nhận có cặp xe máy 2-abreast thực sự trong lòng làn (`|lat| <= 1.25`) trên cả trục N-S (`N2J0_1..3`, `S2J0_1..3`) và trục E-W (`E2J0_1..2`, `W2J0_1..2`), và `max_in_slice <= 2` trong lát cắt dọc `< 1.9m`.
3. [tests/test_benchmark_metrics.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_benchmark_metrics.py):
   - `TestBenchmarkDataIntegrity.benchmark_df`: Kiểm tra `len(df) == 80` với `{"normal", "peak", "asym", "dynamic_wave"}` hoặc `len(df) == 40` với `{"normal", "peak"}`, loại bỏ kiểm tra `"dynamic_wave" not in ...`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [scripts/verify_reproducibility.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py)
- [tests/test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_phase1.py)
- [tests/test_benchmark_metrics.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_benchmark_metrics.py)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
1. **`pytest -v`** (sau chỉnh sửa cuối):
   - Kết quả: **`60 passed, 3 skipped in 45.82s`** (`0 failed`; 3 ca skip có chủ đích cho `MaxPressureController`, `QLearningController`, `DQNController` trong `test_controller_100_steps_in_sumo_env`).
2. **`ruff check .`** (sau chỉnh sửa cuối):
   - Kết quả: **`All checks passed!`** (0 errors).
3. **`python scripts/verify_reproducibility.py`**:
   - Kết quả: **Exit code `0`** (`[STATUS: SUCCESS] ALL 5x3 REPRODUCIBILITY CRITERIA SATISFIED!`).
   - Stage 2 table: `Fixed-Time (split)` (`normal`: 35 steps, Col=0, Tel=0; `peak`: 37 steps, Col=0, Tel=0) và `Fixed-Time (symmetric)` (`normal`: 31 steps, Col=0, Tel=0; `peak`: 32 steps, Col=0, Tel=0) đều `PASS`.
4. **`git status --short` & `git diff --stat`**:
   - Xác nhận không chạm `controllers/*`, `experiments/*`, `latex/*`, `analysis/*`, `results/*`, `README.md`, và không sửa các unit test `36D` trong `tests/test_controllers.py`.

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Toàn bộ kiểm thử và kiểm toán tái lập đạt 100%, sẵn sàng cho `teamlead` / `coordinator` duyệt `APPROVED`.
