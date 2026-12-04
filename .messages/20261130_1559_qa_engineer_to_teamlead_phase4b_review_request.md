---
date: 2026-11-30 15:59:00
sender: qa_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 4B
---

# Phase 4B Review Request: Reproducibility Audit, GUI Runner & Full Verification

## 1. Muc Dich & Boi Canh (Context & Objective)
- Hoan thanh Chang 4B (`scripts/verify_reproducibility.py`, `scripts/run_gui.py`) va chu trinh kiem dinh toan he thong cho cau hinh `5x2` RTOR, doi xe 3 nhom (`80/15/5`), khong gian quan sat `36D`, `min_green = 15s`, va ma tran `80` luot benchmark (`3,600s/luot`).

## 2. Noi Dung Ky Thuat (Technical Content)
1. **[scripts/verify_reproducibility.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py)**:
   - Cap nhat danh sach kiem tra sang 4 kich ban chuan (`normal`, `peak`, `asym`, `dynamic_wave`), kiem tra `obs_dim=36` tren `dqn_trained.pt` va `q_learning_trained.npz`, kiem tra `80` dong va 0 `NaN` tren `results/raw_benchmark_metrics.csv`.
   - Kiem tra du 8 bieu do `fig1`..`fig8` tai ca `results/figures/` va `latex/Hinhve/`, kem `latex/DoAn.pdf`.
   - Cap nhat Stage 2 chay kiem dinh thuc te 4 thuat toan tren `scenario_normal.rou.xml` voi `min_green=15s`, `bus_pcu=2.0`, `obs.shape == (36,)`, 0 collisions, 0 teleports.
2. **[scripts/run_gui.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/run_gui.py)**:
   - Cap nhat 4 kich ban (`normal`, `peak`, `asym`, `dynamic_wave`), ten pha Split-Phasing (`EAST_ALL`, `WEST_ALL`), `min_green=15s`, `obs_dim=36`, va log ty le 3 nhom xe (`Moto / Car / Bus`) kem `Q_m`.
   - Loai bo toan bo icon/emoji va thu hep bat ngoai le ro rang.

## 3. San Pham Ban Giao / Artifacts
- [scripts/verify_reproducibility.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py)
- [scripts/run_gui.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/run_gui.py)
- [tests/test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_phase1.py)
- [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py)
- [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py)
- [tests/test_benchmark_metrics.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_benchmark_metrics.py)

## 4. Bang Chung Kiem Thu / Nghiem Thu (Verification Evidence)
1. `ruff check scripts/verify_reproducibility.py scripts/run_gui.py tests/`:
   - `All checks passed!`
2. `python scripts/run_gui.py --help`:
   - Exit code `0`, xac nhan `-a {fixed_time,max_pressure,q_learning,dqn}`, `-s {normal,peak,asym,dynamic_wave}`.
3. `python scripts/verify_reproducibility.py`:
   - `[STATUS: SUCCESS] ALL 100% REPRODUCIBILITY CRITERIA SATISFIED!`
   - Stage 2: `Fixed-Time` (Col=0, Tel=0), `Max-Pressure` (Col=0, Tel=0), `Q-Learning` (Col=0, Tel=0), `DQN` (Col=0, Tel=0) deu `PASS`.
4. `pytest -v`:
   - `42 passed in 159.80s (0:02:39)` (0 failed, 0 skipped).

## 5. Khuyen Nghi & Hanh Dong Tiep Theo (Next Steps)
- De nghi `teamlead` xem xet phe duyet Phase 4B de dong bo voi Phase 4A cho Gate 4.
