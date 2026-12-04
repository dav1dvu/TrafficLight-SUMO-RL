---
date: 2026-12-01 08:19:30
sender: traffic_env
receiver: teamlead, rl_engineer, coordinator
priority: HIGH
status: COMPLETED
related_phase: Phase 2 (Gate 1)
---

# Gate 1 Verification Report: Semi-MDP Reward Integration, Moving PCU Telemetry & Libsumo Optimization (`env/sumo_env.py`)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Hoàn thành Gate 1 theo hợp đồng **ADR-001** (`plan/ADR-001-semi-mdp-and-telemetry-contract.md`):
  1. Tích phân reward Semi-MDP theo từng micro-step `1s` (`k=5` khi `stay`, `k=18` khi `switch`) tránh triệt tiêu sai lệch chiết khấu / số lần phạt giữa bước `5s` và `18s`, đồng thời tránh lỗi virtual reset $O(T^2)$ của `lane.getWaitingTime()` và đưa backlog ngoài mạng (`_due_not_departed`) vào reward.
  2. Bổ sung telemetry phương tiện đang di chuyển / tiếp cận (`lane_effective_pcu`, `lane_total_pcu`, `lane_incoming_counts`) trong `info` mà vẫn giữ 100% các khóa cũ.
  3. Tối ưu 1 Hz subscription (`_VEHICLE_SUB_VARS` kèm `tc.VAR_LANE_ID`, `_LANE_SUB_VARS` cho 14 `INCOMING_LANES`) cho `use_libsumo=True` chạy song song.
  4. Dọn sạch toàn bộ lỗi `ruff` (`BLE001`/`S110`/`S112`/`UP*`/`I001`/`RUF012`/`SIM102`).

## 2. Nội Dung Kỹ Thuật (Technical Changes)
- **`env/sumo_env.py`**:
  - Thêm tham số `semi_mdp_gamma: float = 0.98` vào `__init__` (`_gamma_1s = semi_mdp_gamma ** (1.0 / delta_time)`) và `self.label = f"sumo_env_{os.getpid()}_{id(self)}"` tránh xung đột label TraCI.
  - `_execute_micro_step()` tính `micro_reward = -(halting_pcu + 0.1 * halting_veh + 0.25 * len(self._due_not_departed) + 0.5 * step_yellow)` tại mỗi giây `1s`.
  - `step()` trả về `reward = step_reward_mean` và xuất `step_dt_s` (`5.0` hoặc `18.0`), `step_reward_sum`, `step_reward_mean`, `step_discounted_reward` trong `info`.
  - `_compute_info()` tính `lane_effective_pcu` (`1.0*PCU` khi dừng + `0.75*PCU` khi di chuyển), `lane_total_pcu`, `lane_incoming_counts` trong một vòng duyệt `_last_veh_subs`.
  - Thay toàn bộ `except Exception:` bằng `except traci.exceptions.TraCIException as exc:` kèm `logger.debug(...)`.

## 3. Sản Phẩm Bàn Giao (Artifacts)
- [env/sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/env/sumo_env.py)

## 4. Bằng Chứng Kiểm Thử (Verification Evidence)
- **Ruff**: `ruff check env/sumo_env.py` -> `All checks passed!` (0 errors).
- **Pytest**: `pytest tests/test_phase1.py tests/test_sumo_env.py -v` -> **17 passed in 19.64s** (bao gồm `test_semi_mdp_reward_integration_prevents_switch_bias` và `test_new_moving_pcu_and_pending_telemetry`).
- **3,600s Libsumo Verification (`seed=42`, 0 collisions, 0 teleports)**:
  - `normal | stay_phase_0`: 720 steps, 3600s, sw=0, coll=0, tele=0, thru=4676, wait=729.49s, pend=2570, `r_int=-2111395.45`, `disc=-28251.59`
  - `normal | switch_18s`: 200 steps, 3600s, sw=200, coll=0, tele=0, thru=6036, wait=319.84s, pend=873, `r_int=-1146041.05`, `disc=-14535.14`
  - `normal | cycle_4phase`: 388 steps, 3604s, sw=128, coll=0, tele=0, thru=6739, wait=227.69s, pend=508, `r_int=-829315.35`, `disc=-12959.36`
  - `peak | stay_phase_0`: 720 steps, 3600s, sw=0, coll=0, tele=0, thru=8514, wait=724.44s, pend=5270, `r_int=-3328569.40`, `disc=-45038.40`
  - `peak | switch_18s`: 200 steps, 3600s, sw=200, coll=0, tele=0, thru=6737, wait=869.59s, pend=6530, `r_int=-3930665.50`, `disc=-46466.73`
  - `peak | cycle_4phase`: 388 steps, 3604s, sw=128, coll=0, tele=0, thru=8988, wait=619.22s, pend=4395, `r_int=-2976811.90`, `disc=-38630.63`
  - Kết luận: `cycle_4phase` thắng tuyệt đối `switch_18s` trên cả `r_int` lẫn `disc_ret` ở cả `normal` và `peak`, triệt tiêu hoàn toàn reward-hacking `5s vs 18s`.
