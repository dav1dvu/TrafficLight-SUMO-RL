---
date: 2026-12-01 04:57:35
sender: benchmark_analyst
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 3
---

# Phase 3 Review Request: 80-Run Benchmark, Statistical Tables, and 8 Clean Figures

## 1. Muc Dich & Boi Canh (Context & Objective)
- Hoan tat Pha 3 sau khi nhan lenh mo khoa Gate 2 `APPROVED`.
- Chay lai toan bo ma tran thuc nghiem 80 luot (4 thuat toan x 4 kich ban x 5 seeds `42, 101, 202, 303, 404` x `3600s`) voi moi truong `env/sumo_env.py` va 4 bo dieu khien da sua o Pha 1 & Pha 2.
- Hieu chinh `analysis/export_tables_and_stats.py` va `analysis/visualize.py`, xuat lai bang thong ke, xoa 9 file PNG cu va ve/dong bo dung 8 bieu do `fig1`..`fig8`.

## 2. Noi Dung / Thay Doi Ky Thuat (Technical Content)
1. `experiments/run_benchmark.py`:
   - Bo override `phase_durations={0: 38.0, ...}` trong `FixedTimeController` de dung mac dinh Pha 2 (`40 / 15 / 20 / 20`).
   - Ghim `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` va `torch.set_num_threads(1)` + warm-up 5 buoc truoc khi do inference latency.
   - Ho tro `--use-libsumo` va `--workers` qua `argparse`, sua loi unpack 6-tuple trong `as_completed`.
   - Doc truc tiep `phase_switch_count`, `effective_green_ratio`, `pending_vehicles_end`, `mean_depart_delay_s`, `system_avg_wait_s` va nhien lieu chuan (`ml`) tu `env.step()` `info` vao `results/raw_benchmark_metrics.csv` va `results/benchmark_summary.csv`.
2. `analysis/export_tables_and_stats.py`:
   - Chan in dam `Eff Green` cho bo dieu khien thoai hoa (`phase_switch_count_mean <= 0`) trong ca Markdown va LaTeX.
   - Bo sung `delta_pct = (mean_a - mean_b) / |mean_b| * 100` trong `_paired_ttest_pair` va dung `delta_pct` cho bang `DQN vs Q-Learning` trong `results/statistical_test_report.md` de dong nhat dau giua `DQN vs QL Delta (%)` va `t-Statistic`.
3. `analysis/visualize.py`:
   - Bo sung `cleanup_stale_figures()` xoa sach 9 anh 4x2 cu trong `results/figures/` va `latex/Hinhve/`.
   - Sua `fig6` Y-axis thanh `Average Waiting Time (s)` va so episode dong theo `training_log.csv` (60 episodes).

## 3. San Pham Ban Giao / Artifacts
- `experiments/run_benchmark.py`
- `analysis/export_tables_and_stats.py`
- `analysis/visualize.py`
- `results/raw_benchmark_metrics.csv` (80 dong, 0 NaN)
- `results/benchmark_summary.csv` (16 nhom)
- `results/peak_dynamics.csv` (1,034 dong), `results/dynamic_wave_dynamics.csv` (1,018 dong)
- `results/statistical_tests.json`, `results/statistical_test_report.md`, `results/summary_table.md`, `results/summary_table.tex`
- 8 bieu do 300 DPI trong `results/figures/` va `latex/Hinhve/` (`fig1`..`fig8`). Khong sua bat ky file `latex/*.tex`, `latex/*.bib` hay slide HTML nao.

## 4. Bang Chung Kiem Thu / Nghiem Thu (Verification Evidence)
- `python -u experiments/run_benchmark.py --use-libsumo --workers 4`: `80/80 RUNS IN 69.57 MINUTES`, `collisions=0`, `teleports=0` tren toan bo 80 luot; `phase_switch_count` trong `[134, 200]`, `effective_green_ratio` trong `[0.8333, 0.8886]`.
- `python analysis/export_tables_and_stats.py`: `60/60` phep kiem dinh ANOVA bien ngau nhien dat `p < 0.001`; bang `DQN vs Q-Learning` dong nhat dau 100% giua `Delta (%)` va `t-Statistic`.
- `python analysis/visualize.py`: Da xoa 9 PNG cu o ca `results/figures/` va `latex/Hinhve/`, sinh va dong bo dung 8 bieu do `fig1`..`fig8`.

## 5. Khuyen Nghi & Hanh Dong Tiep Theo (Next Steps)
- De nghi `@qa_engineer` va `@coordinator` kiem tra Gate 3 / chuyen giao Pha 4 (bo sung test va kiem toan cheo `results/summary_table.md`).
