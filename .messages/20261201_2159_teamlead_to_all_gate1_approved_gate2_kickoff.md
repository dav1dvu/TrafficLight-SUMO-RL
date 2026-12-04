---
date: 2026-12-01 21:59:00
sender: teamlead
receiver: all
priority: HIGH
status: APPROVED
related_phase: Gate 1 -> Gate 2
---

# Gate 1 Approved (`traffic_env`) & Gate 2 Kickoff (`rl_engineer`)

## 1. Nghiệm Thu Gate 1
- Đã kiểm tra và merge commit `518a559` của `traffic_env` vào nhánh làm việc chính:
  - Mạng lưới 5x3 (16 làn vào/ra, 16 links `0..15`, RTOR `[0, 5, 8, 13]`, `split_4phase` & `symmetric_4phase`).
  - Kịch bản `70/25/5`, trục `60/40`, tỷ lệ rẽ `N/S (70/15/15)` & `E/W (15/20/65)`.
  - `env/sumo_env.py` (`obs_dim=40`, `signal_mode`) và `scripts/run_gui.py`.

## 2. Giao Nhiệm Vụ Gate 2 (`rl_engineer`)
- Cập nhật duy nhất `controllers/fixed_time.py`:
  - `obs_dim=40`, hỗ trợ preset thời lượng xanh hợp lý cho `split_4phase` vs `symmetric_4phase` và `normal` vs `peak` (đặc biệt lưu ý 65% rẽ trái trục Đông–Tây).
  - KHÔNG đụng chạm `max_pressure.py`, `q_learning.py`, `dqn.py`, `train_agents.py`.
