---
date: 2026-12-01 22:03:00
sender: teamlead
receiver: all
priority: HIGH
status: APPROVED
related_phase: Gate 2 -> Gate 3
---

# Gate 2 Approved (`rl_engineer`) & Gate 3 Kickoff (`benchmark_analyst`, `qa_engineer`)

## 1. Nghiệm Thu Gate 2
- Đã kiểm tra và merge commit `03a5c16` (`controllers/fixed_time.py`) vào `main` (`4f3264d`):
  - `obs_dim=40`, `min_green=15.0s`, hỗ trợ preset cho `split_4phase` (`normal`: `{0:20, 1:35, 2:20, 3:35}`, `peak`: `{0:25, 1:45, 2:25, 3:45}`) và `symmetric_4phase` (`normal`: `{0:25, 1:15, 2:15, 3:40}`, `peak`: `{0:30, 1:20, 2:15, 3:50}`).
  - Sanity rollouts 4 tổ hợp đều 0 collisions, 0 teleports.

## 2. Giao Nhiệm Vụ Gate 3 (Song song)
- **Gate 3a (`benchmark_analyst`, `workspace: share`)**: Cập nhật `experiments/run_benchmark.py` để chạy `FixedTimeController` qua 4 kịch bản (`split_4phase`/`symmetric_4phase` x `normal`/`peak`) x 5 seeds `[42, 101, 202, 303, 404]`, `3,600s` (20 simulations), xuất CSV riêng & bảng tổng hợp.
- **Gate 3b (`qa_engineer`, `workspace: share`)**: Cập nhật & chạy `pytest` (`test_phase1.py`, `test_sumo_env.py`, phần `FixedTimeController` trong `test_controllers.py`/`test_benchmark_metrics.py`), `ruff check`, và xác thực SUMO/libsumo (16 làn, RTOR `[0,5,8,13]`, `70/25/5`, `60/40`, `70/15/15`, `15/20/65`, 0 collisions, 0 teleports, determinism).
