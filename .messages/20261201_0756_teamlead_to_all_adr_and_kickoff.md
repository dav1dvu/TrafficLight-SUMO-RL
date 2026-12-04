---
date: 2026-12-01 07:56:00
sender: teamlead
receiver: all
priority: HIGH
status: APPROVED
related_phase: Phase 1-4
---

# Kickoff & ADR-001: Semi-MDP Reward Integration, Telemetry Contract & Gate Plan

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Khóa hợp đồng kiến trúc (ADR-001) giữa `SumoIntersectionEnv`, các bộ điều khiển (`MaxPressureController`, `QLearningController`, `DQNController`), bộ kiểm thử QA và pipeline benchmark.
- Tham chiếu: [ADR-001-semi-mdp-and-telemetry-contract.md](file:///C:/DATA/01_Projects/da2/turn-1/plan/ADR-001-semi-mdp-and-telemetry-contract.md).

## 2. Hợp Đồng Kỹ Thuật Đã Khóa (Locked Contracts)

### A. Semi-MDP Contract (`SumoIntersectionEnv` <-> `QLearningController` / `DQNController`)
- `SumoIntersectionEnv.step(action)` tích phân reward $r_k$ trên từng micro-step `1s` qua toàn bộ bước `5s` (`stay`) và `18s` (`switch` = `3s` vàng + `15s` xanh tối thiểu).
- `env.step()` trả về `reward = step_reward_mean` và cung cấp trong `info`:
  - `step_dt_s` (`int`: `5` hoặc `18`)
  - `step_reward_sum` (`float`: $\sum_{k=0}^{\Delta t - 1} r_k$)
  - `step_reward_mean` (`float`: $\frac{1}{\Delta t} \sum_{k=0}^{\Delta t - 1} r_k$)
  - `step_discounted_reward` (`float`: $\sum_{k=0}^{\Delta t - 1} \gamma_{1\text{s}}^k r_k$)
- `QLearningController.update()` và `DQNController.update()` đọc `info["step_dt_s"]` và `info["step_discounted_reward"]` khi có (fallback về tham số cũ nếu không có `info` để giữ tương thích unit test), đảm bảo bước `18s` không có lợi thế chiết khấu hoặc đếm phạt giả tạo so với bước `5s`.

### B. Telemetry Contract trong `info`
- Giữ nguyên 100% các key hiện có trong `SumoIntersectionEnv._compute_info()`.
- Bổ sung 3 dictionary theo 14 `INCOMING_LANES` cho xe đang di chuyển/tiếp cận:
  - `lane_effective_pcu`: `Dict[str, float]`
  - `lane_total_pcu`: `Dict[str, float]`
  - `lane_incoming_counts`: `Dict[str, int]`
- Giữ nguyên cơ chế out-of-network `_due_not_departed` (`pending_vehicles`, `pending_vehicles_end`, `mean_depart_delay_s`, `system_avg_wait_s`).

### C. Thông Số Vật Lý & Kịch Bản Cố Định
- Ngã tư bất đối xứng 5x2 dài `400m`, RTOR `'s'` tại link `[0, 5, 9, 14]`, đội xe `80/15/5` (`0.25/1.0/2.0 PCU`), rẽ `70/15/15`, `min_green=15s`, `yellow=3s`, `obs_dim=36`, `action_dim=4`, 4 kịch bản (`normal`, `peak`, `asym`, `dynamic_wave`).

## 3. Sản Phẩm Bàn Giao / Artifacts
- [ADR-001-semi-mdp-and-telemetry-contract.md](file:///C:/DATA/01_Projects/da2/turn-1/plan/ADR-001-semi-mdp-and-telemetry-contract.md)
- [20261201_0756_teamlead_to_all_adr_and_kickoff.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261201_0756_teamlead_to_all_adr_and_kickoff.md)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- Đã rà soát trực tiếp [sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/env/sumo_env.py), [max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py), [q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py), và [dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py).

## 5. Phân Công & Cổng Kiểm Duyệt (Gates 0..4)
- **Gate 0/1 (`@traffic_env`, `@qa_engineer`)**: Cập nhật `SumoIntersectionEnv` theo ADR-001 (`step_dt_s`, `step_discounted_reward`, `step_reward_sum`, `step_reward_mean`, `lane_effective_pcu`, `lane_total_pcu`, `lane_incoming_counts`), giữ nguyên 100% key cũ và `_due_not_departed`.
- **Gate 2 (`@rl_engineer`, `@qa_engineer`)**: Cập nhật `QLearningController` / `DQNController` dùng `step_dt_s` & `step_discounted_reward`, kiểm tra `MaxPressureController` và bộ unit test `pytest`.
- **Gate 3 & 4**: Chạy kiểm định toàn diện và nghiệm thu cuối cùng qua `teamlead`.
