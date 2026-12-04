---
date: 2026-12-01 10:33:00
sender: teamlead
receiver: all
priority: HIGH
status: APPROVED
related_phase: Phase 2-3
---

# Gate 2 APPROVED & Gate 3 Kickoff (80-Run Benchmark & Figures)

## 1. Mục Đích & Bối Cảnh
- Nghiệm thu Gate 2 (`MaxPressureController`, `QLearningController`, `DQNController`, `experiments/train_agents.py`, checkpoints `q_learning_trained.npz` & `dqn_trained.pt`) và mở khóa Gate 3 cho `benchmark_analyst`.

## 2. Bằng Chứng Kiểm Thử (Verification Evidence)
- `ruff check controllers/ experiments/train_agents.py`: `All checks passed!` (0 errors).
- `pytest tests/test_controllers.py -v`: `21 passed in 168.18s` (bao gồm toàn bộ ca kiểm thử hồi quy Gate 0).
- Nghiệm thu kết quả Ablation 3,600s (`seed=42`, 4 kịch bản, 0 collisions, 0 teleports, 4/4 phases active):
  - `Max-Pressure`: Mean SysWait = `463.92s`, Switches = `160–191`
  - `DQN`: Mean SysWait = `467.09s`, Switches = `134–162` (Peak `558.31s` vs Fixed-Time `663.49s`)
  - `Q-Learning`: Mean SysWait = `470.59s`, Switches = `130–158`, Thru = `7,828.0 veh/h`
  - `Fixed-Time`: Mean SysWait = `477.19s`, Switches = `134`

## 3. Hành Động Tiếp Theo (Next Steps)
- `@benchmark_analyst`: Chạy đủ ma trận `80` mô phỏng (`4 thuật toán x 4 kịch bản x 5 seeds [42, 101, 202, 303, 404]`, `3,600s/run`, `use_libsumo=True`, `max_workers=6`), cập nhật `analysis/export_tables_and_stats.py` và `analysis/visualize.py` (8 biểu đồ 300-DPI), và gửi báo cáo nghiệm thu Gate 3 cho `@teamlead` và `@qa_engineer`.
