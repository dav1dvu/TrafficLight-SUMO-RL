---
date: 2026-12-02 01:38:00
sender: benchmark_analyst
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 4
---

# Fixed-Time 5x3 Benchmark Execution & Scenario Alignment (`normal` / `peak`)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Cập nhật `experiments/run_benchmark.py`, `analysis/export_tables_and_stats.py` và `analysis/visualize.py` để loại bỏ hoàn toàn hai kịch bản cũ (`asym`, `dynamic_wave`), chỉ giữ lại `normal` (8,000 veh/h, 60/40) và `peak` (14,800 veh/h, 60/40).
- Chạy lại toàn bộ ma trận benchmark Fixed-Time 5x3 (20 lượt mô phỏng 3,600s) sau khi `traffic_env` hoàn tất sắp xếp pha `split_4phase` theo chiều kim đồng hồ, mở khóa luồng xe máy 2-abreast SL2015, và đồng bộ `PRESET_PHASE_DURATIONS` từ `rl_engineer`.

## 2. Nội Dung / Thay Đổi Kỹ Thuật (Technical Content)
- **`experiments/run_benchmark.py`**:
  - Cập nhật `SCENARIOS = ["normal", "peak"]`, loại bỏ `asym` và `dynamic_wave` khỏi `_execute_benchmark_matrix()`, `output_wave_dynamics_file`, `all_wave_dynamics`, và cập nhật tiêu đề bảng Markdown.
  - Giữ nguyên `RuntimeError` guard trong `run_benchmark_matrix()` khi không truyền `--fixed-time-5x3`.
- **`analysis/export_tables_and_stats.py` & `analysis/visualize.py`**:
  - Loại bỏ `asym` và `dynamic_wave` khỏi `SCENARIOS`, `SCENARIO_DISPLAY`, `SCENARIO_SHORT`, `sc_tex`, `SCENARIO_LABELS`, và nhánh vẽ `dynamic_wave` trong Figure 5 (`plot_fig5_peak_dynamics`).
- **Kết quả tổng hợp 20 lượt mô phỏng (`python experiments/run_benchmark.py --fixed-time-5x3`, 3,600s/lượt, 5 seeds `[42, 101, 202, 303, 404]`)**:

| Signal Mode | Scenario | Wait Time (s) | System Wait (s) | Delay / Time Loss (s) | Mean Queue (veh) | Mean Queue (PCU) | Throughput (veh/h) | Completion Rate (%) | Pending End | Collisions | Teleports |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `split_4phase` | `normal` | 101.35 ± 4.74 | 194.79 ± 9.98 | 128.16 ± 5.71 | 207.89 ± 12.52 | 124.07 ± 5.94 | 6989.00 ± 95.86 | 87.96 ± 0.62 | 565.60 ± 42.45 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `split_4phase` | `peak` | 212.91 ± 1.69 | 551.98 ± 18.67 | 276.03 ± 1.82 | 652.67 ± 6.57 | 365.62 ± 4.20 | 9997.20 ± 106.19 | 67.67 ± 0.93 | 3680.00 ± 146.16 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `normal` | 59.60 ± 1.89 | 62.79 ± 2.30 | 81.42 ± 2.64 | 133.07 ± 4.42 | 72.77 ± 2.91 | 7627.40 ± 80.24 | 96.00 ± 0.62 | 14.60 ± 27.89 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `peak` | 217.41 ± 6.04 | 470.31 ± 13.11 | 291.84 ± 8.22 | 713.62 ± 14.74 | 386.57 ± 6.21 | 10469.80 ± 93.89 | 70.86 ± 0.83 | 3020.40 ± 164.90 | 0.00 ± 0.00 | 0.00 ± 0.00 |

| Signal Mode | Scenario | Wait N (s) | Wait S (s) | Wait E (s) | Wait W (s) | Fairness (std, s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `split_4phase` | `normal` | 59.33 ± 11.36 | 55.07 ± 7.08 | 179.05 ± 10.46 | 184.84 ± 6.97 | 62.68 ± 5.30 |
| `split_4phase` | `peak` | 209.37 ± 5.84 | 209.26 ± 4.40 | 222.44 ± 11.88 | 219.61 ± 5.93 | 8.43 ± 1.66 |
| `symmetric_4phase` | `normal` | 56.21 ± 13.43 | 51.80 ± 11.33 | 71.36 ± 18.74 | 64.41 ± 24.34 | 16.47 ± 6.20 |
| `symmetric_4phase` | `peak` | 206.12 ± 3.91 | 202.28 ± 10.43 | 241.98 ± 14.94 | 247.70 ± 8.42 | 21.05 ± 4.66 |

## 3. Sản Phẩm Bàn Giao / Artifacts
- [experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py)
- [analysis/export_tables_and_stats.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py)
- [analysis/visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py)
- [results/fixed_time_5x3_raw.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/fixed_time_5x3_raw.csv)
- [results/fixed_time_5x3_summary.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/fixed_time_5x3_summary.csv)
- [results/fixed_time_5x3_summary.md](file:///C:/DATA/01_Projects/da2/turn-1/results/fixed_time_5x3_summary.md)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check experiments/run_benchmark.py analysis/export_tables_and_stats.py analysis/visualize.py`: `All checks passed!`
- `python experiments/run_benchmark.py --fixed-time-5x3`: Exit code `0`, hoàn thành 20/20 lượt trong `12.79` phút (`libsumo=True`, `workers=6`):
  - `results/fixed_time_5x3_raw.csv`: shape `(20, 43)`, `signal_mode` in `['split_4phase', 'symmetric_4phase']`, `scenario` in `['normal', 'peak']`, `seeds` = `[42, 101, 202, 303, 404]`, `max(collisions) = 0`, `max(teleports) = 0`.
  - `results/fixed_time_5x3_summary.csv`: shape `(4, 117)`.
  - `results/fixed_time_5x3_summary.md`: xuất đầy đủ các chỉ số (`Wait Time`, `System Wait`, `Pending End`, `Delay`, `Mean Queue veh/PCU`, `Throughput`, `Completion Rate`, `Wait N/S/E/W`, `Fairness`, `Collisions=0`, `Teleports=0`).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- `@qa_engineer`: Có thể chạy toàn bộ bộ kiểm thử (`pytest -v`, `ruff check .`, `verify_reproducibility.py`) trên dữ liệu `results/fixed_time_5x3_*` mới nhất.
- `@teamlead`: Đề nghị rà soát và phê duyệt (`APPROVED`).
