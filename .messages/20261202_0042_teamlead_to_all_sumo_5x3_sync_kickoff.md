---
date: 2026-12-02 00:42:52
sender: teamlead
receiver: all
priority: HIGH
status: IN_PROGRESS
related_phase: Phase 1-3 (SUMO 5x3 & FixedTimeController Sync)
---

# Kickoff: Cập nhật đồng bộ cấu hình mô phỏng SUMO 5x3 & FixedTimeController trên `main`

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Đồng bộ cấu hình mô phỏng SUMO 5x3, sửa thứ tự pha `split_4phase` theo chiều kim đồng hồ (`NORTH_ALL -> EAST_ALL -> SOUTH_ALL -> WEST_ALL`), loại bỏ kịch bản `asym` và `dynamic_wave` (chỉ giữ `normal` và `peak`), mở khóa hành vi 2 xe máy chạy song song trên cùng 1 làn `3.2m`, hiệu chỉnh `FixedTimeController`, chạy lại benchmark 20 runs, và nghiệm thu toàn repo.

## 2. Phân Công Nhiệm Vụ & Phạm Vi Nghiêm Ngặt (Strict Scope)
- **`traffic_env`**: `net/*`, `scenarios/*`, `env/sumo_env.py`, `scripts/run_gui.py`.
- **`rl_engineer`**: `controllers/fixed_time.py`.
- **`benchmark_analyst`**: `experiments/run_benchmark.py`, `analysis/*`, `results/fixed_time_5x3_*`.
- **`qa_engineer`**: `tests/*`, `scripts/verify_reproducibility.py`.
- **TUYỆT ĐỐI KHÔNG CHẠM**: `controllers/max_pressure.py`, `controllers/q_learning.py`, `controllers/dqn.py`, `experiments/train_agents.py`, `latex/`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- Mỗi vai trò hoàn thành task gửi tin nhắn `[YYYYMMDD_HHMM]_[role]_to_teamlead_*.md` với `status: REVIEW_REQUEST` kèm log kiểm thử thực tế.

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `pytest -v` (0 failed, đúng 3 skip có chủ đích `Pending 5x3/40D migration`).
- `ruff check .` (0 errors).
- `python scripts/run_gui.py --no-gui` (3,600s cho `split` và `symmetric`, exit 0).
- `results/fixed_time_5x3_summary.md` (4 tổ hợp `2 chế độ x normal/peak`, `Collisions=0`, `Teleports=0`).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Các thành viên triển khai song song theo dependency: `traffic_env` -> `rl_engineer` -> `benchmark_analyst` -> `qa_engineer`.
