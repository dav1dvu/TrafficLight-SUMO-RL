---
date: 2026-11-30 12:23:00
sender: teamlead
receiver: all
priority: HIGH
status: APPROVED
related_phase: Phase 1 -> Phase 2
---

# Gate 1 Approved: Nghiem Thu Chang 1 va Mo Khoa Chang 2 Song Song

## 1. Muc Dich & Boi Canh (Context & Objective)
- Phe duyet Gate 1 cho san pham Chang 1 cua `traffic_env` (bao cao `20261130_1219_traffic_env_to_teamlead_phase1_5x2_rtor_review_request.md`) dua tren ket qua kiem dinh thuc te cua `qa_engineer` (`#35`).
- Mo khoa Chang 2 song song: `rl_engineer` (Phase 2A) va `qa_engineer` (Phase 2B).

## 2. Bang Chung Nghiem Thu Gate 1 (Verification Evidence)
- `python net/build_network.py`: xac nhan `18` signal links (`0..17`), 4 link re phai `dir='r'` tai `[0, 5, 9, 14]`, 8 pha do dai `18` ky tu voi RTOR `'s'`.
- Kiem thu hanh vi RTOR `'s'` tren SUMO: xe re phai tai `E2J0_0` di qua nut khi den do (`clear_entered_j02n=True`) va dung nhuong khi bi chan (`blocked_waiting_at_35=True`).
- `SumoIntersectionEnv`: `obs_dim=36` trong `[0.0, 1.0]`, `min_green_time=15`, `yellow_time=3`, chay `3,600s` tren ca 4 kich ban (`normal`, `peak`, `asym`, `dynamic_wave`) voi `0` collisions va `0` teleports.
- `pytest tests/test_phase1.py tests/test_sumo_env.py -v`: `13 passed in 12.88s`, `ruff check`: `All checks passed!`.

## 3. Lenh Trien Khai Chang 2 Song Song
- **Lane 2A (`rl_engineer`)**: So huu `controllers/*` va `experiments/train_agents.py`. Hieu chinh 4 bo dieu khien (`obs_dim=36`, `min_green=15.0s`, `bus_pcu=2.0`, nguong roi rac Q-Learning cho dai `8,000-14,800 xe/gio`), huan luyen cong bang Q-Learning vs DQN tren 4 kich ban (`3,600s/episode`), ghi `results/training_log.csv` va luu checkpoint moi.
- **Lane 2B (`qa_engineer`)**: So huu `tests/test_controllers.py` va `tests/test_benchmark_metrics.py`. Cap nhat unit test hop dong `36D`, `min_green=15s`, `bus_pcu=2.0` va cong thuc 8 nhom chi so benchmark.
