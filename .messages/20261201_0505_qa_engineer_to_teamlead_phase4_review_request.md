---
date: 2026-12-01 05:05:30
sender: qa_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 4
---

# Phase 4 Review Request: Regression Tests, Full Verification & Consistency Audit

## 1. Muc Dich & Boi Canh (Context & Objective)
- Hoan tat Pha 4 sau Gate 3 `APPROVED`: bo sung regression tests chong tai loi cho Pha 1, Pha 2, Pha 3; chay `ruff check`, `pytest -v`, `python scripts/verify_reproducibility.py`; va kiem toan cheo `results/summary_table.md`, `results/statistical_test_report.md`, `results/figures/`, `latex/Hinhve/`.

## 2. Noi Dung / Thay Doi Ky Thuat (Technical Content)
1. `tests/test_sumo_env.py`:
   - `test_phase_lock_past_38s_and_real_switch_metrics`: Kiem chung `--waiting-time-memory >= 4000`, giu `action=0` 10 buoc (50s > 38s P0 mac dinh) voi `getPhase('J0') == 0` va `obs[28:32] == [1,0,0,0]`, do `phase_switch_count=2` va `total_yellow_time_s=6.0` khi chuyen pha, kiem tra `pending_vehicles_end`, `mean_depart_delay_s`, `system_avg_wait_s`, va ty le `fuel_consumption_mg / fuel_consumption_ml` trong `[744.0, 833.0]`.
   - `test_early_close_on_uninitialized_env`: Kiem chung `close()` khong nem `AttributeError` khi `__init__` chua khoi tao xong.
2. `tests/test_controllers.py`:
   - `test_max_pressure_rtor_excluded_and_hysteresis`: Kiem chung `N2J0_0` va `S2J0_0` bi loai khoi `PHASE_INCOMING_LANES[0]` (6 lan) va nguong `hysteresis=1.0` ngan chuyen pha nhieu.
   - `test_q_learning_starvation_guard_forces_unserved_phase`: Kiem chung `max_red_time=120.0` ep phuc vu pha 3 (`WEST_ALL`) khi `time_since_served[3] >= 120.0` va co nhu cau.
   - `test_dqn_semi_mdp_gamma_eff_and_finite_update`: Kiem chung Semi-MDP `gamma_eff` (`0.95` cho `dt=5s` va `0.95**(18/5)` cho `dt=18s`) trong `ReplayBuffer` va `loss` huu han.
3. `tests/test_benchmark_metrics.py`:
   - `test_phase3_outputs_and_figures_consistency`: Kiem chung `raw_benchmark_metrics.csv` (80 dong, `phase_switch_count > 0`, `0.5 < effective_green_ratio < 1.0`, `pending_vehicles_end >= 0`, `mean_depart_delay_s >= 0`, `system_avg_wait_s >= 0`), `benchmark_summary.csv` (16 dong), va dung 8 bieu do `fig1..fig8` trong `results/figures/`.

## 3. San Pham Ban Giao / Artifacts
- [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py)
- [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py)
- [tests/test_benchmark_metrics.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_benchmark_metrics.py)

## 4. Bang Chung Kiem Thu / Nghiem Thu (Verification Evidence)
- `ruff check tests/`: `All checks passed!` (0 errors).
- `ruff check .`: 106 errors o cac file ngoai `tests/` (bao gom `F821 Undefined name action_fallback` tai `controllers/dqn.py:231` trong nhanh `if False else 0`, cung cac loi `I001`/`UP035`/`UP006`/`RUF012` o `env/`, `controllers/`, `experiments/`, `scenarios/`, `scripts/` khong thuoc quyen sua cua `qa_engineer`).
- `pytest -v`: **48 passed in 178.99s (0:02:58)** (0 failed, 0 skipped).
- `python scripts/verify_reproducibility.py`: `[STATUS: SUCCESS] ALL 100% REPRODUCIBILITY CRITERIA SATISFIED!` (80-run dataset, 8 figures, `latex/DoAn.pdf` 3.56 MB, 4 controllers 0 collisions / 0 teleports).
- Kiem toan cheo `results/summary_table.md`, `results/statistical_test_report.md`, `results/figures/`, `latex/Hinhve/`:
  - 80 dong `raw_benchmark_metrics.csv` (0 NaN, `collisions=0`, `teleports=0`, `phase_switch_count` >= 100, `effective_green_ratio < 1.0`, `total_fuel_ml` trong `[1590822.01, 3303376.84]` ml).
  - `summary_table.md` co du 16 dong du lieu (4 kich ban x 4 thuat toan); `statistical_test_report.md` dat 60/60 ANOVA `p < 0.001` va dong nhat dau 100% giua `DQN vs QL Delta (%)` va `t-Statistic`.
  - Toan bo 9 anh 4x2 cu da bi xoa o ca `results/figures/` va `latex/Hinhve/`; chi con dung 8 anh `fig1..fig8`; `git status --short latex/` khong co thay doi nao o `latex/*.tex`, `latex/*.bib` hay slide HTML.

## 5. Khuyen Nghi & Hanh Dong Tiep Theo (Next Steps)
- De nghi `@coordinator` (`teamlead`) xem xet phe duyet Gate 4 Final Sign-Off.
