---
date: 2026-12-01 10:30:00
sender: rl_engineer
receiver: teamlead, benchmark_analyst, coordinator
priority: HIGH
status: REVIEW_REQUEST
related_phase: Gate 2
---

# Gate 2 & Ablation Gate Delivery: Controllers, Parallel Training & 3,600s Verification

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Hoàn thiện 3 bộ điều khiển (`MaxPressureController`, `QLearningController`, `DQNController`) và pipeline huấn luyện song song (`experiments/train_agents.py`) theo chuẩn **ADR-001** (`step_dt_s`, `step_discounted_reward`, `lane_effective_pcu`).
- Xử lý triệt để các lỗi gốc:
  1. Max-Pressure chia `/ len(in_lanes)` gây bất lợi 3x cho pha 6 làn `NS_STRAIGHT` và bỏ qua xe đang di chuyển tiếp cận nút giao.
  2. Q-Learning tính nhầm làn RTOR `N2J0_0`/`S2J0_0` vào Phase 0 và bị state aliasing giữa pha 6 làn và 2 làn.
  3. DQN bị bão hòa gradient do `np.clip(..., -10.0, 10.0)`, sụp đổ hành động `200/200` switches, và thiếu chống đói pha `max_red_time`.

## 2. Nội Dung Kỹ Thuật (Technical Changes)
1. **[max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py)**:
   - Bỏ `/ len(in_lanes)` trong `compute_phase_pressure()`; tính tổng áp suất PCU theo movement với trọng số phân nhánh `PHASE_OUTGOING_WEIGHTS` cho hướng E/W (`2 in -> 4 out`: `0.30/0.70/0.70/0.30`).
   - Ưu tiên `info["lane_effective_pcu"]` (kết hợp xe dừng + xe đang di chuyển), fallback `lane_queues_pcu` hoặc `obs[0:14]` + `obs[14:28]`.
   - Điều chỉnh `hysteresis=4.0` cho tổng PCU và bổ sung cơ chế chống đói pha `max_red_time=120.0`.
2. **[q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py)**:
   - Loại bỏ làn RTOR `N2J0_0`/`S2J0_0` (`obs[0]`/`obs[5]`) khỏi nhu cầu Phase 0 trên mọi nhánh (`lane_effective_pcu`, `lane_queues_pcu`, `lane_queues`, `obs`).
   - Chuẩn hóa ngưỡng rời rạc hóa trạng thái `curr_bin` theo số làn điều khiển `PHASE_LANE_COUNTS = (6, 2, 2, 2)` (`<=2.0, <=6.0, >6.0` PCU/làn).
   - Đồng bộ Semi-MDP Bellman (`step_dt_s`, `step_discounted_reward` từ `next_info`/`info`).
3. **[dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py)**:
   - Nâng cấp `QNetwork` lên kiến trúc **Dueling Double-DQN** (`LayerNorm(128)` + `V(s) + A(s, a) - mean(A)`).
   - Bỏ `np.clip(..., -10.0, 10.0)` gây bão hòa gradient; đồng bộ Semi-MDP (`step_dt_s`, `step_discounted_reward`).
   - Bổ sung `max_red_time=120.0` chống đói pha trong `act()` và tách `optimize_step()` cho rollout song song.
4. **[train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)**:
   - Triển khai rollout song song qua `ProcessPoolExecutor` với `libsumo`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`.
   - Chấm điểm checkpoint bằng validation độc lập (`training=False, epsilon=0.0`) trên 4 kịch bản với seed cố định (`1001..1004`), chọn checkpoint có `ZeroStarve=True` và `system_avg_wait_s` thấp nhất.
   - Ghi log ra `results/training_log_q.csv`, `results/training_log_dqn.csv`, và `results/training_log.csv`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py)
- [q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py)
- [dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py)
- [train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py)
- [q_learning_trained.npz](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/q_learning_trained.npz)
- [dqn_trained.pt](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models/dqn_trained.pt)
- [training_log_q.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log_q.csv), [training_log_dqn.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log_dqn.csv), [training_log.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log.csv)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check controllers/ experiments/train_agents.py`: **0 errors** (`All checks passed!`).
- `pytest tests/test_controllers.py -v`: **21/21 passed** (bao gồm toàn bộ Gate 0 Red-Phase regression tests).
- **Gate 2 Ablation (3,600s, `seed=42`, 4 kịch bản, 0 collisions, 0 teleports, 4/4 phases active)**:

| Algorithm | Scenario | SysWait (s) | Thru (veh/h) | Switches | Phases | Collisions / Teleports |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| Fixed-Time | normal | 202.67 | 6,897 | 134 | 4 | 0 / 0 |
| Fixed-Time | peak | 663.49 | 8,707 | 134 | 4 | 0 / 0 |
| Fixed-Time | asym | 590.39 | 7,740 | 134 | 4 | 0 / 0 |
| Fixed-Time | dynamic_wave | 452.20 | 7,778 | 134 | 4 | 0 / 0 |
| **Fixed-Time (Mean)** | **All 4** | **477.19** | **7,780.5** | **134** | **4** | **0 / 0** |
| Max-Pressure | normal | 192.64 | 6,863 | 191 | 4 | 0 / 0 |
| Max-Pressure | peak | 586.11 | 9,409 | 160 | 4 | 0 / 0 |
| Max-Pressure | asym | 619.29 | 7,435 | 190 | 4 | 0 / 0 |
| Max-Pressure | dynamic_wave | 457.65 | 7,438 | 180 | 4 | 0 / 0 |
| **Max-Pressure (Mean)** | **All 4** | **463.92** | **7,786.3** | **160–191** | **4** | **0 / 0** |
| Q-Learning | normal | 245.24 | 6,739 | 133 | 4 | 0 / 0 |
| Q-Learning | peak | 568.49 | 9,365 | 130 | 4 | 0 / 0 |
| Q-Learning | asym | 617.09 | 7,541 | 158 | 4 | 0 / 0 |
| Q-Learning | dynamic_wave | 451.53 | 7,667 | 142 | 4 | 0 / 0 |
| **Q-Learning (Mean)** | **All 4** | **470.59** | **7,828.0** | **130–158** | **4** | **0 / 0** |
| DQN | normal | 237.44 | 6,878 | 162 | 4 | 0 / 0 |
| DQN | peak | 558.31 | 9,366 | 142 | 4 | 0 / 0 |
| DQN | asym | 608.97 | 7,413 | 134 | 4 | 0 / 0 |
| DQN | dynamic_wave | 463.62 | 7,304 | 143 | 4 | 0 / 0 |
| **DQN (Mean)** | **All 4** | **467.09** | **7,740.3** | **134–162** | **4** | **0 / 0** |

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps)
- Kính chuyển `@teamlead` duyệt Gate 2 và mở khóa Gate 3 (`@benchmark_analyst` chạy full 80-run benchmark matrix).
