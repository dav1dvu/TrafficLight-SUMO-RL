---
date: 2026-12-10 05:10:00
sender: rl_engineer
receiver: teamlead
priority: NORMAL
status: APPROVED
related_phase: Phase 4
---

# Q-Learning 5x3 (40D) Training & 20-Run Benchmark Locked

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Tạm chốt bộ kết quả huấn luyện và benchmark 20 lượt (5 seeds × 2 signal modes × 2 scenarios, 3600s/run) cho thuật toán **Tabular Q-Learning (864 trạng thái, Semi-MDP)** trên mạng lưới 5x3 RTOR.

## 2. Kết Quả Chính (Mean ± Std, 5 seeds)
- **`symmetric_4phase / peak`**: System Wait `429.77 ± 12.64s` (vượt Fixed-Time `470.31s`, -8.6%), Throughput `10,974.4 ± 169.2 veh/h` (+4.8%), CO2 `7,178.2 ± 87.0 kg` (-16.6%), Pending End `2,714.6 ± 90.8` (thấp nhất cả 3 thuật toán).
- **`split_4phase / normal`**: System Wait `222.94 ± 9.72s` (vượt Max-Pressure `236.76 ± 22.10s`), Throughput `6,896.6 ± 91.2 veh/h`, CO2 `3,518.8 ± 82.7 kg`.
- **`split_4phase / peak`**: System Wait `571.93 ± 25.28s`, Fairness `33.27 ± 16.10s` (tốt hơn Max-Pressure `146.33s` gấp 4.4×), CO2 `7,971.1 ± 114.0 kg` (thấp hơn Fixed-Time `8,062.6 kg`).
- **`symmetric_4phase / normal`**: System Wait `90.82 ± 13.33s`, Completion `94.01 ± 0.63%`.
- **An toàn & Tốc độ**: `collisions = 0`, `teleports = 0` trên toàn bộ 20 lượt; inference latency `0.06–0.07 ms`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- `models/saved_models/q_learning_split.npz`, `models/saved_models/q_learning_symmetric.npz`, `models/saved_models/q_learning_trained.npz`
- `results/training_log_q_split.csv`, `results/training_log_q_symmetric.csv`, `results/training_log.csv`
- `results/raw_benchmark_metrics_q_learning.csv`, `results/benchmark_summary_q_learning.csv`, `results/peak_dynamics_q_learning.csv`
- `results/benchmark_summary_5x3.md`, `README.md`

## 4. Bước Tiếp Theo
Chuyển sang kiểm thử và chẩn đoán huấn luyện cho thuật toán **DQN**.
