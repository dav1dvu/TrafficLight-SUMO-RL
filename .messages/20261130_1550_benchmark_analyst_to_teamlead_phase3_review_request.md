---
date: 2026-11-30 15:50:00
sender: benchmark_analyst
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 3
---

# Gate 3 Review Request: Phase 3 80-Run Benchmark Matrix, Statistical Tests & 300 DPI Visualizations

## 1. Summary of Completed Work
In accordance with Section 4.4 of [master_5x2_rtor_upgrade_plan.md](file:///C:/DATA/01_Projects/da2/turn-1/plan/master_5x2_rtor_upgrade_plan.md) and team kickoff instructions:

1. [experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py):
   - Fully executed the 80-run benchmark matrix: 4 algorithms (`Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN`) x 4 scenarios (`normal`, `peak`, `asym`, `dynamic_wave`) x 5 seeds (`42, 101, 202, 303, 404`) at `sim_max_time=3600` (1 hour per simulation).
   - Removed arbitrary `FREE_FLOW_TRAVEL_TIME_SEC=16.0` constant; computed `avg_delay_s` directly from SUMO `time_loss` via `env.get_vehicle_records()`.
   - Recorded all 8 metric groups (35 columns) into [results/raw_benchmark_metrics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/raw_benchmark_metrics.csv) and aggregated mean/std into [results/benchmark_summary.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/benchmark_summary.csv).
   - Recorded step-by-step 3,600s dynamics for seed=42 into [results/peak_dynamics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/peak_dynamics.csv) (1,582 records) and [results/dynamic_wave_dynamics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/dynamic_wave_dynamics.csv) (1,637 records).
   - Entire 80-run matrix finished in **96.72 minutes** using deterministic multi-process batch execution (`ProcessPoolExecutor`, 6 workers).

2. [analysis/export_tables_and_stats.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py):
   - Comprehensive statistical analysis with One-Way ANOVA across 4 algorithms and Paired Student's t-test across 5 random seeds.
   - Evaluated 15 key metrics per scenario, including `mean_queue_m`, `mean_queue_pcu`, `max_waiting_time_s`, `p95_waiting_time_s`, `avg_co2_mg_per_veh`, and `inference_time_mean_ms`.
   - Added Paired t-test between DQN and Q-Learning for inference time and average waiting time.
   - Generated:
     - [results/statistical_tests.json](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_tests.json)
     - [results/statistical_test_report.md](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_test_report.md)
     - [results/summary_table.md](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.md)
     - [results/summary_table.tex](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.tex)

3. [analysis/visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py):
   - Generated all 8 publication-grade figures (300 DPI) matching design specifications:
     - `fig1_waiting_time_delay_comparison.png`: Waiting Time, In-Network Wait, and Delay with 95% CIs.
     - `fig2_queue_length_comparison.png`: Queue length distributions across veh, meters, and PCU.
     - `fig3_max_p95_waiting_time.png`: P95 and Max waiting time distributions.
     - `fig4_throughput_co2_comparison.png`: Throughput comparison and 3-class CO2 stacked emissions.
     - `fig5_dynamic_wave_and_peak_dynamics.png`: Time-series queue dynamics under peak and 4-phase wave (900s markers).
     - `fig6_rl_learning_curves_comparison.png`: Q-Learning vs DQN 20-episode learning curves with rolling means.
     - `fig7_rl_inference_time_comparison.png`: Inference latency profile (Mean, P95, and distribution).
     - `fig8_radar_and_switching_tradeoff.png`: 6-axis performance radar and phase switching vs effective green ratio tradeoff.
   - Automatically synced all 8 figures to both [results/figures/](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/) and [latex/Hinhve/](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/).

---

## 2. Verification Evidence & Command Outputs

### 2.1 Code Quality & Linter
```powershell
ruff check experiments/run_benchmark.py analysis/export_tables_and_stats.py analysis/visualize.py
# Output: All checks passed!
```

### 2.2 Test Suite Execution
```powershell
pytest tests/test_benchmark_metrics.py -v
# Output:
# ============================= 14 passed in 0.57s ==============================
# tests/test_benchmark_metrics.py::TestBenchmarkDataIntegrity::test_csv_structure_and_invariants PASSED [ 92%]
```

### 2.3 Benchmark Data Integrity
```powershell
python -c "
import pandas as pd
df = pd.read_csv('results/raw_benchmark_metrics.csv')
print(f'Rows: {len(df)}')
print(f'Columns: {len(df.columns)}')
print(f'NaN count: {df.isna().sum().sum()}')
print(f'Collisions: {df.collisions.sum()}')
print(f'Teleports: {df.teleports.sum()}')
print('Algorithms:', sorted(df.algorithm.unique()))
print('Scenarios:', sorted(df.scenario.unique()))
print('Seeds:', sorted(df.seed.unique()))
"
# Output:
# Rows: 80
# Columns: 35
# NaN count: 0
# Collisions: 0
# Teleports: 0
# Algorithms: ['DQN', 'Fixed-Time', 'Max-Pressure', 'Q-Learning']
# Scenarios: ['asym', 'dynamic_wave', 'normal', 'peak']
# Seeds: [42, 101, 202, 303, 404]
```

### 2.4 Statistical Highlights (One-Way ANOVA & Paired Tests)
- **ANOVA Overview**: On all 60 random-variable tests across 4 scenarios, **60/60** achieved $p < 0.05$ and **57/60** achieved $p < 0.001$.
- **DQN vs Q-Learning Inference Latency**:
  - DQN inference latency: $0.319 \pm 0.038$ ms.
  - Q-Learning inference latency: $0.308 \pm 0.024$ ms.
  - Paired t-test across 20 runs: $t = 1.057$, $p = 0.304$ (No statistically significant difference; both sub-millisecond and production-ready).
- **Safety & Robustness**: Exactly 0 collisions and 0 teleports across all 80 x 3,600s runs (288,000 simulation seconds).

### 2.5 Key Benchmark Results Table (Mean +/- Std across 5 seeds)

| Kịch Bản | Thuật Toán | Wait Time (s) | Delay (s) | Mean Queue (m) | Throughput (veh/h) | Total CO2 (kg) | Inf Time (ms) | Eff Green |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1 Normal** | Fixed-Time | **145.6 +/- 4.5** | **188.0 +/- 6.2** | **1044.8 +/- 44.3** | **6950.2 +/- 73.6** | **3876.8 +/- 91.9** | **0.0046** | 0.883 |
| (8,000 veh/h) | Max-Pressure | 174.7 +/- 2.6 | 245.0 +/- 5.5 | 1260.0 +/- 36.7 | 6772.0 +/- 63.3 | 4539.1 +/- 91.3 | 0.0436 | 0.837 |
| | Q-Learning | 174.5 +/- 11.3 | 283.4 +/- 34.0 | 1388.5 +/- 115.5 | 6370.2 +/- 267.7 | 4736.2 +/- 233.5 | 0.3330 | 0.876 |
| | DQN | 153.0 +/- 3.7 | 196.6 +/- 4.6 | 1108.1 +/- 38.0 | 6886.8 +/- 75.8 | 3946.7 +/- 70.9 | 0.3073 | **1.000** |
| **S2 Peak** | Fixed-Time | 258.1 +/- 3.5 | 367.5 +/- 3.1 | 2334.9 +/- 12.6 | 8370.0 +/- 72.6 | 7506.5 +/- 63.3 | **0.0046** | 0.883 |
| (14,800 veh/h) | Max-Pressure | 235.6 +/- 4.7 | 392.1 +/- 4.5 | 2036.4 +/- 24.7 | 7914.6 +/- 81.9 | 7249.5 +/- 48.6 | 0.0418 | 0.844 |
| | Q-Learning | **179.8 +/- 3.5** | 388.8 +/- 6.4 | **1985.3 +/- 26.4** | 7822.0 +/- 111.3 | **7178.3 +/- 78.4** | 0.3248 | 0.859 |
| | DQN | 251.8 +/- 3.1 | **357.1 +/- 3.5** | 2353.8 +/- 6.8 | **8552.2 +/- 69.6** | 7497.3 +/- 46.9 | 0.3139 | **1.000** |
| **S3 Asym** | Fixed-Time | 180.6 +/- 3.8 | 238.6 +/- 5.1 | 1465.8 +/- 46.0 | **7725.6 +/- 129.2** | 5044.3 +/- 84.3 | **0.0046** | 0.883 |
| (12,000 veh/h) | Max-Pressure | 241.5 +/- 1.3 | 376.8 +/- 7.0 | 1870.7 +/- 19.9 | 7101.6 +/- 108.6 | 6437.3 +/- 89.1 | 0.0464 | 0.840 |
| | Q-Learning | 211.0 +/- 9.6 | 395.8 +/- 8.8 | 1904.5 +/- 45.0 | 6632.0 +/- 91.9 | 6264.9 +/- 36.1 | 0.2948 | 0.855 |
| | DQN | **179.3 +/- 6.7** | **236.5 +/- 8.7** | 1470.4 +/- 57.7 | 7702.2 +/- 126.0 | **4973.9 +/- 112.0** | 0.3100 | **1.000** |
| **S4 Dynamic Wave**| Fixed-Time | 229.7 +/- 4.0 | 318.8 +/- 5.2 | 1842.1 +/- 36.6 | 7609.4 +/- 62.2 | 6054.1 +/- 69.0 | **0.0048** | 0.883 |
| (4x900s) | Max-Pressure | 214.3 +/- 2.1 | 346.0 +/- 2.4 | 1696.0 +/- 18.0 | 7212.8 +/- 9.5 | 6050.2 +/- 27.1 | 0.0472 | 0.840 |
| | Q-Learning | **185.7 +/- 12.7**| 352.2 +/- 10.6 | **1582.0 +/- 123.5**| 6842.6 +/- 194.0 | **5812.0 +/- 40.0** | 0.2811 | 0.873 |
| | DQN | 222.3 +/- 1.9 | **306.3 +/- 2.5** | 1798.7 +/- 14.7 | **7745.2 +/- 130.5**| 5883.5 +/- 51.0 | 0.3456 | **1.000** |

### 2.6 Figures Verification
All 8 figures generated at 300 DPI in `results/figures/` and synced to `latex/Hinhve/`:
- `fig1_waiting_time_delay_comparison.png` (283,870 bytes)
- `fig2_queue_length_comparison.png` (297,205 bytes)
- `fig3_max_p95_waiting_time.png` (240,736 bytes)
- `fig4_throughput_co2_comparison.png` (331,700 bytes)
- `fig5_dynamic_wave_and_peak_dynamics.png` (1,047,368 bytes)
- `fig6_rl_learning_curves_comparison.png` (644,718 bytes)
- `fig7_rl_inference_time_comparison.png` (208,018 bytes)
- `fig8_radar_and_switching_tradeoff.png` (615,706 bytes)

---

## 3. Handover Artifacts
1. Code:
   - [experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py)
   - [analysis/export_tables_and_stats.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py)
   - [analysis/visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py)
2. Benchmark Data & Reports:
   - [results/raw_benchmark_metrics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/raw_benchmark_metrics.csv)
   - [results/benchmark_summary.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/benchmark_summary.csv)
   - [results/peak_dynamics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/peak_dynamics.csv)
   - [results/dynamic_wave_dynamics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/dynamic_wave_dynamics.csv)
   - [results/statistical_tests.json](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_tests.json)
   - [results/statistical_test_report.md](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_test_report.md)
   - [results/summary_table.md](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.md)
   - [results/summary_table.tex](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.tex)
3. Visualizations:
   - [results/figures/](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/) (8 figures @ 300 DPI)
   - [latex/Hinhve/](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/) (synced)

---

## 4. Next Steps
Phase 3 is 100% complete. Requesting Team Lead / Coordinator sign-off on Gate 3 so `research_writer` and `qa_engineer` can proceed with Phase 4A/4B.
