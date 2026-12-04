---
date: 2026-12-02 00:11:00
sender: teamlead
receiver: all
priority: HIGH
status: IN_PROGRESS
related_phase: Phase 6
---

# Final Closure Sprint Kickoff: SUMO 5x3 + FixedTimeController Re-verification

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Khởi động Final Closure Sprint trên nhánh `main` cho phạm vi **SUMO 5x3 + `FixedTimeController`**.
- Mục tiêu: hoàn tất các chỉnh sửa còn lại, chạy kiểm chứng đầy đủ (`run_gui.py --no-gui`, `pytest -v`, `ruff check .`), ghi nhận đầy đủ bằng chứng vào `.messages/`, ký duyệt Final Signoff và commit sạch toàn bộ thay đổi lên `main`.
- **Phạm vi nghiêm ngặt (Strict Scope)**: Chỉ xử lý đóng gói 5x3 + `FixedTimeController`, quản trị `.messages/`, kiểm thử/lint và commit trên `main`. Không chỉnh sửa `Max-Pressure`, `Q-Learning`, `DQN`, `experiments/train_agents.py`, và không gọi `research_writer`.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
Phân công nhiệm vụ cho từng vai trò trong Final Closure Sprint:
1. **`rl_engineer`**: Đã hoàn tất hiệu chỉnh `FixedTimeController` (40D observation, recalibrated phase durations) và ghi nhận tại [20261201_2330_rl_engineer_to_teamlead_fixed_time_recalibration.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261201_2330_rl_engineer_to_teamlead_fixed_time_recalibration.md).
2. **`traffic_env`**:
   - Cập nhật `scripts/run_gui.py` (`run_single_mode()`) truyền `use_libsumo=not use_gui` khi khởi tạo `SumoIntersectionEnv(...)` (giữ nguyên fallback và GUI mode).
   - Chạy đầy đủ 3,600s `python scripts/run_gui.py --no-gui` cho cả `split` và `symmetric` (exit 0), ghi nhận số step và thời gian chạy.
   - Gửi báo cáo `REVIEW_REQUEST` vào `.messages/[YYYYMMDD_HHMM]_traffic_env_to_teamlead_reverification_review_request.md` và chạy `ruff check scripts/run_gui.py`.
3. **`benchmark_analyst`**:
   - Dọn dẹp unreachable code sau `raise RuntimeError(...)` trong `run_benchmark_matrix()` tại `experiments/run_benchmark.py` (giữ nguyên `RuntimeError` guard khi không dùng `--fixed-time-5x3`). Không chạy lại 20-run benchmark.
   - Chạy `ruff check experiments/run_benchmark.py` và gửi báo cáo `REVIEW_REQUEST` vào `.messages/[YYYYMMDD_HHMM]_benchmark_analyst_to_teamlead_fixed_time_5x3_reverification.md`.
4. **`qa_engineer`**:
   - Khôi phục `test_symmetric_signal_mode_phases` (hoặc parameterization tương ứng) trong `tests/test_sumo_env.py`.
   - Cập nhật docstring và bổ sung test fallback `info=None`/missing `step_time` + integration test `phase_durations` không chia hết cho 5 trong `tests/test_controllers.py`.
   - Bổ sung test `RuntimeError` guard cho `run_benchmark_matrix()` và kiểm tra tính toàn vẹn của `results/fixed_time_5x3_*` trong `tests/test_benchmark_metrics.py`.
   - Sau khi `traffic_env` và `benchmark_analyst` xong, chạy full `pytest -v` và `ruff check .`, rồi gửi báo cáo `REVIEW_REQUEST` vào `.messages/[YYYYMMDD_HHMM]_qa_engineer_to_teamlead_reverification_report.md`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- `.messages/20261202_0011_teamlead_to_all_reverification_closure_kickoff.md` (file này)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- Đang chờ các `REVIEW_REQUEST` từ `traffic_env`, `benchmark_analyst`, `qa_engineer` cùng log `run_gui.py --no-gui`, `pytest -v`, và `ruff check .` (0 errors).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- `@traffic_env`, `@benchmark_analyst`, `@qa_engineer`: Thực hiện đúng nhiệm vụ được giao và post `[done]` lên board kèm tên file `.messages/` tương ứng.
- `teamlead` sẽ tổng hợp, kiểm tra `ruff check .`, `git status`, phát hành Final Signoff `APPROVED` / `COMPLETED`, và commit sạch lên `main`.
