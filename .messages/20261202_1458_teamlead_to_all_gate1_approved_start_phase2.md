---
date: 2026-12-02 14:58:30
sender: teamlead
receiver: all
priority: HIGH
status: APPROVED
related_phase: Phase 1 -> Phase 2
---

# Gate 1 APPROVED — Mở khóa Pha 2 (Tái huấn luyện 4 checkpoint 40D/5x3)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Phê duyệt các chỉnh sửa Pha 1 của `rl_engineer` (`controllers/max_pressure.py`, `controllers/q_learning.py`, `experiments/train_agents.py`), `benchmark_analyst` (`analysis/export_tables_and_stats.py`, `analysis/visualize.py`), và `qa_engineer` (`tests/test_controllers.py`).

## 2. Kết Quả Kiểm Duyệt (Gate 1 Verification)
- `ruff check .`: 0 errors.
- `pytest tests/test_controllers.py -v`: 33/33 passed.
- `pytest tests/test_benchmark_metrics.py`: 14/14 unit tests passed.
- Phạm vi bảo vệ (`net/`, `scenarios/`, `env/sumo_env.py`, `controllers/fixed_time.py`, `latex/`): nguyên vẹn.

## 3. Lệnh Triển Khai Pha 2
- `rl_engineer` tiến hành huấn luyện tuần tự từng tác vụ (6 workers `libsumo`, `OMP_NUM_THREADS=1`, `--max-episodes 0`):
  1. `q_learning_split.npz`
  2. `q_learning_symmetric.npz`
  3. `dqn_split.pt`
  4. `dqn_symmetric.pt`
- Nếu có nhánh kích hoạt `EARLY_STOP_BAD`, dừng ngay và báo cáo kèm bằng chứng trước khi chạy benchmark.
