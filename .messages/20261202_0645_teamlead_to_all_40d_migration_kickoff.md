---
date: 2026-12-02 06:45:20
sender: teamlead
receiver: all
priority: HIGH
status: IN_PROGRESS
related_phase: Phase 2-4
---

# Kickoff: 40D Controller Migration, Full 80-Run Benchmark & Acceptance Verification (5x3)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Khởi động đợt chuyển đổi toàn bộ 3 thuật toán đối chứng (`MaxPressureController`, `QLearningController`, `DQNController`) từ 36D sang **5x3 / 40D** trên cả hai chế độ pha (`split_4phase`, `symmetric_4phase`), huấn luyện đầy đủ với Early Stopping 2 nhánh, chạy benchmark 80 lượt, cập nhật kiểm thử/reproducibility, và hoàn thiện `README.md`.

## 2. Phân Công & Phạm Vi Sở Hữu (Ownership & Gate Criteria)
- **`rl_engineer`**: Chuyển đổi `base_controller.py`, `max_pressure.py`, `q_learning.py`, `dqn.py` sang `obs_dim=40` (`5x3`), thiết kế lại `experiments/train_agents.py` (3600s, parallel `libsumo`, zero test-seed leakage, 2-branch early stopping), huấn luyện và lưu checkpoint `split`/`symmetric` cho `Q-Learning` và `DQN`.
- **`benchmark_analyst`**: Cập nhật `experiments/run_benchmark.py`, `analysis/export_tables_and_stats.py`, `analysis/visualize.py`, `scripts/run_gui.py`. Chạy 80 lượt benchmark (4 algos x 2 signal modes x 2 scenarios x 5 seeds), kiểm chứng 0 collisions, 0 teleports, 0 NaNs, và cả 3 thuật toán vượt `Fixed-Time` (với `DQN` tốt nhất) trên cả hai chế độ pha.
- **`qa_engineer`**: Cập nhật `tests/test_controllers.py` (gỡ bỏ toàn bộ 3 skip 36D, test 40D `split` & `symmetric`, `ReplayBuffer`, 2-branch early stopping), `tests/test_benchmark_metrics.py`, và `scripts/verify_reproducibility.py` (gỡ `[SKIP]`, chạy Stage 1 + Stage 2 cho đủ 4 thuật toán).
- **`teamlead`**: Review Gatekeeper (`APPROVED` trong `.messages/`), cập nhật `README.md`, và nghiệm thu cuối cùng (`pytest -v`, `ruff check .`, `verify_reproducibility.py`, `run_gui.py --no-gui`, kiểm tra `git status` sạch khỏi chỉnh sửa `latex/*.tex`).

## 3. Ràng Buộc Tuyệt Đối
- Không chỉnh sửa `net/*`, `scenarios/*`, `env/sumo_env.py`, `controllers/fixed_time.py`, `results/fixed_time_5x3_*`, và tuyệt đối không sửa file `.tex` trong `latex/`.
- Không rò rỉ test seeds `[42, 101, 202, 303, 404]` vào quá trình train/validation.
