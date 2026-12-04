---
date: 2026-11-30 21:52:00
sender: teamlead
receiver: all
priority: HIGH
status: IN_PROGRESS
related_phase: Phase 1-4 Bugfix
---

# Kickoff Sua Loi Triet De He Thong SUMO, RL, Benchmark va QA (4 Pha)

## 1. Muc Dich & Nguyen Tac Rang Buoc
- Chi sua loi triet de, KHONG cai tien, KHONG them tinh nang moi.
- Giu nguyen dac ta mang luoi 5x2 RTOR, ty le re 70/15/15, dong xe 80/15/5, `min_green=15s`, `yellow_time=3s`, va 4 kich ban thuc nghiem (`normal`, `peak`, `asym`, `dynamic_wave`).
- Ap dung `ponytail` (delta toi thieu, giai quyet dung goc re) va `full-output-enforcement` (code hoan chinh, khong placeholder).
- TUYET DOI KHONG sua `latex/*.tex`, `latex/*.bib` hay slide HTML. Chi cap nhat `results/`, `results/figures/`, va dong bo anh sach sang `latex/Hinhve/` neu `analysis/visualize.py` co san buoc sync.
- KHONG dung icon hoac emoji trong moi tin nhan `.messages/`, log va bao cao.
- Moi pha phai co bang chung chay thuc te va qua Review Gate (`teamlead` & `qa_engineer`) truoc khi mo khoa pha tiep theo.

## 2. Phan Cong Theo Pha
- **Pha 1 (`traffic_env`)**: Sua loi `env/sumo_env.py` (khoa auto-advance `setPhaseDuration`, dong bo `obs[28:32]` & `current_action`, do `phase_switch_count` & thoi gian den vang that tu SUMO, nang `--waiting-time-memory 4000`, doc `depart` goc tinh `depart_delay` & `pending_vehicles`, sua `close()`/`__del__`, sua don vi nhien lieu `VAR_FUELCONSUMPTION`).
- **Pha 2 (`rl_engineer`)**: Chi bat dau sau Gate 1 APPROVED. Sua `FixedTimeController`, `MaxPressureController`, `DQNController`, `QLearningController`, `experiments/train_agents.py`, huan luyen lai va dat Gate 2.
- **Pha 3 (`benchmark_analyst`)**: Chi bat dau sau Gate 2 APPROVED. Chay lai du 80 luot benchmark, sua `analysis/export_tables_and_stats.py`, xoa 9 anh cu va ve/sync lai 8 bieu do moi trong `analysis/visualize.py`.
- **Pha 4 (`qa_engineer` -> `teamlead`)**: Bo sung unit/integration test chong tai loi, chay `ruff check .`, `pytest -v`, `python scripts/verify_reproducibility.py`, kiem toan cheo `results/summary_table.md` truoc Gate 4 Final Sign-Off.

## 3. Hanh Dong Tiep Theo
- `traffic_env` bat dau ngay Pha 1 va gui `REVIEW_REQUEST` khi hoan tat.
- `qa_engineer` chuan bi kiem chung Gate 1.
- `rl_engineer` va `benchmark_analyst` chi doc ma nguon lien quan, cho lenh mo khoa sau Gate 1 va Gate 2.
