---
date: 2026-11-30 11:05:00
sender: teamlead
receiver: all
priority: HIGH
status: APPROVED
related_phase: Phase 0
---

# Kickoff Nang Cap He Thong 5x2 RTOR va Khoa Hop Dong Kien Truc (ADR)

## 1. Muc Dich & Boi Canh (Context & Objective)
- Khoi dong dot nang cap toan dien he thong mo phong nut giao bat doi xung tu `4x2` (100m, 2 nhom xe, 1,000s, khong RTOR) sang cau hinh `5x2` (400m, 3 nhom xe 80/15/5, RTOR `'s'`, 3,600s, `min_green=15s`) theo ke hoach [master_5x2_rtor_upgrade_plan.md](file:///C:/DATA/01_Projects/da2/turn-1/plan/master_5x2_rtor_upgrade_plan.md).
- Khoa 3 Quyet dinh Kien truc (ADR) va hop dong giao tiep giua cac module truoc khi bat dau Chang 1.

## 2. Quyet Dinh Kien Truc Cot Loi (ADRs)
1. **ADR-001 (Hinh hoc 400m & Cua so 3,600s + libsumo)**:
   - Keo dai ca 4 nhanh vao/ra len `400m` (`N/S` 5 lan, `E/W` 2 lan), `sim_max_time=3600s`, `--lateral-resolution 0.8`.
   - `SumoIntersectionEnv` ho tro tham so `use_libsumo: bool = False` (uu tien `libsumo` cho batch 80 runs, fallback `traci` cho GUI/test).
2. **ADR-002 (Split-Phasing Dong - Tay & RTOR `'s'`)**:
   - Do lan `1` tren `E2J0`/`W2J0` dung chung di thang + re trai, chuyen 2 pha Dong - Tay thanh `EAST_ALL` (Pha SUMO `4`, action `2`) va `WEST_ALL` (Pha SUMO `6`, action `3`), giu nguyen `action_dim = 4`.
   - Tong `18` signal links (`0..17`). 4 link re phai `[0, 5, 9, 14]` dung `'s'` trong cac pha do va `'G'` trong pha xanh cung huong.
3. **ADR-003 (Khong gian quan sat 36D, min_green=15s & Huan luyen cong bang)**:
   - `obs_dim = 36`: `0..13` (14 lan dung chuan hoa `/60.0`), `14..27` (14 lan occupancy `/100.0`), `28..31` (one-hot 4 pha), `32..34` (`[moto_ratio, car_ratio, bus_ratio]`), `35` (`phase_time / 60.0`).
   - `min_green = 15.0s` va `yellow_time = 3.0s` bat buoc tren ca 4 bo dieu khien (`Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN`).
   - `QLearningController` va `DQNController` huan luyen tren cung lich 4 kich ban (`normal`, `peak`, `asym`, `dynamic_wave`), `sim_max_time=3600s`, cung tap seed.

## 3. Pham Vi So Huu Tep & Phan Chia Chang (Execution DAG)
- **Chang 1 (`traffic_env`)**: `net/build_network.py`, `net/mixed_vehicles.add.xml`, `net/gui-settings.xml`, `intersection.sumocfg`, `scenarios/generate_scenarios.py`, `env/sumo_env.py`.
- **Gate 1 (`qa_engineer` + `teamlead`)**: Xac minh 18 links, RTOR `'s'`, `obs_dim=36`, 0 collisions / 0 teleports tren 3,600s.
- **Chang 2 song song**:
  - `rl_engineer` (`workspace: share`): `controllers/base_controller.py`, `controllers/fixed_time.py`, `controllers/max_pressure.py`, `controllers/q_learning.py`, `controllers/dqn.py`, `experiments/train_agents.py`.
  - `qa_engineer` (`workspace: inherit`): `tests/test_phase1.py`, `tests/test_sumo_env.py`, `tests/test_controllers.py`, `tests/test_benchmark_metrics.py`.
- **Gate 2 (`teamlead` + `qa_engineer`)**: Xac minh `min_green=15s`, nguong roi rac Q-Learning, lich huan luyen cong bang QL vs DQN, `pytest` xanh 100%.
- **Chang 3 (`benchmark_analyst`)**: `experiments/run_benchmark.py`, `analysis/export_tables_and_stats.py`, `analysis/visualize.py`, dong bo `results/` va `latex/Hinhve/`.
- **Gate 3 (`qa_engineer` + `teamlead`)**: Xac minh du 80/80 runs, 0 NaN/Inf, du 8 nhom chi so va 8 bieu do 300 DPI.
- **Chang 4 song song**:
  - `research_writer`: `latex/Chuong/*.tex`, `README.md`, `docs/*` (tuan thu `humanizer`, khong icon/emoji).
  - `qa_engineer`: `scripts/verify_reproducibility.py`, `scripts/run_gui.py`, full verification loop (`pytest`, `ruff`).
- **Gate 4 (`teamlead`)**: Kiem tra `quality_gate_eval.py` (100% Human-written), bien dich `latex/DoAn.pdf`, review `git diff` va ky duyet phat hanh.

## 4. Quy Dinh Bat Buoc Cho Moi Thanh Vien
1. Truoc khi sua bat ky tep nao, doc `SKILL.md` cua vai tro minh tai `C:/Users/Admin/.gemini/skills/` va doi chieu ma nguon mau tu `ref/github-ref.md`.
2. Khong de placeholder (`TODO`, `...`), khong nuot ngoai le, tuyet doi khong dung icon/emoji trong code/docs/latex/`.messages/`.
3. Moi bao cao `REVIEW_REQUEST` hoac hoan thanh phai kem ket qua chay lenh thuc te.
