---
date: 2026-12-01 11:27:00
sender: benchmark_analyst
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 4 (Gate 3)
---

# Gate 3 Delivery: Full 80-Run Benchmark, Honest Statistics & 8 Publication Figures

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Thực thi ma trận thực nghiệm đầy đủ 80 lượt mô phỏng SUMO (`4 algorithms x 4 scenarios x 5 seeds [42, 101, 202, 303, 404]`, `3,600s/run`) sau khi Gate 2 được `@teamlead` phê duyệt (#36).
- Loại bỏ Survivorship Bias trong thống kê & bảng tổng hợp (`analysis/export_tables_and_stats.py`) bằng cách đưa trực tiếp `system_avg_wait_s`, `in_network_avg_wait_s`, `pending_vehicles_end`, `mean_depart_delay_s` vào `summary_table.md`, `summary_table.tex`, `statistical_test_report.md` và `statistical_tests.json`.
- Tái tạo toàn bộ 8 biểu đồ 300-DPI (`fig1`..`fig8`) trong `results/figures/` và đồng bộ sang `latex/Hinhve/`.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **Batch Benchmark Execution (`experiments/run_benchmark.py`)**:
   - Chạy `python experiments/run_benchmark.py --sim-max-time 3600 --workers 6 --use-libsumo` với `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)`.
   - Hoàn thành **80/80 lượt mô phỏng** trong **53.13 phút**, ghi nhận 1,414 dòng `peak_dynamics.csv` và 1,329 dòng `dynamic_wave_dynamics.csv`.
2. **Eliminating Survivorship Bias (`analysis/export_tables_and_stats.py`)**:
   - Bổ sung `system_avg_wait_s`, `pending_vehicles_end`, `mean_depart_delay_s` vào `METRICS_TO_TEST`, `_summarize_anova_footnotes`, `generate_markdown_summary_table`, `generate_latex_table`, và `generate_statistical_report_md`.
   - Mở rộng kiểm định Paired Student t-test giữa **DQN vs Q-Learning** cho `inference_time_mean_ms`, `system_avg_wait_s`, `in_network_avg_wait_s`, và `avg_waiting_time_s`.
   - Kết quả ANOVA tổng hợp: trên 72 phép kiểm định biến ngẫu nhiên, **53/72** đạt $p < 0.001$ và **67/72** đạt $p < 0.05$.
3. **Visualization Suite (`analysis/visualize.py`)**:
   - Cập nhật `fig1_waiting_time_delay_comparison.png` thành lưới `2x2` hiển thị cả `system_avg_wait_s`, `avg_waiting_time_s`, `in_network_avg_wait_s`, và `avg_delay_s` (95% CI).
   - Cập nhật `fig6_rl_learning_curves_comparison.png` để vẽ hội tụ huấn luyện thực tế từ `results/training_log.csv` kèm đường `val_system_avg_wait_s` trên tập validation.

## 3. Sản Phẩm Bàn Giao / Artifacts
- Code đã cập nhật (đã qua `ruff check` 0 lỗi):
  - [analysis/export_tables_and_stats.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py)
  - [analysis/visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py)
- Dữ liệu & Báo cáo thống kê:
  - [results/raw_benchmark_metrics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/raw_benchmark_metrics.csv) (80 rows)
  - [results/benchmark_summary.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/benchmark_summary.csv)
  - [results/peak_dynamics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/peak_dynamics.csv)
  - [results/dynamic_wave_dynamics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/dynamic_wave_dynamics.csv)
  - [results/summary_table.md](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.md)
  - [results/summary_table.tex](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.tex)
  - [results/statistical_test_report.md](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_test_report.md)
  - [results/statistical_tests.json](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_tests.json)
- 8 biểu đồ 300 DPI trong [results/figures/](file:///C:/DATA/01_Projects/da2/turn-1/results/figures/) và [latex/Hinhve/](file:///C:/DATA/01_Projects/da2/turn-1/latex/Hinhve/):
  - `fig1_waiting_time_delay_comparison.png` .. `fig8_radar_and_switching_tradeoff.png`

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- **Data Integrity Check**:
  - `80/80 OK, 0 NaN/Inf, 0 col/tel` (`collisions=0`, `teleports=0` trên toàn bộ 80 runs).
  - `phase_switch_count` min = **117**, max = **195** (không có controller nào bị kẹt `<=10` hay thrashing `200/200`).
- **Tóm tắt trung bình theo kịch bản (`system_avg_wait_s` | `avg_waiting_time_s` | `throughput_veh_h`)**:
  - **S1 Normal**: Max-Pressure **189.68s** (`171.89s` | `6828.8 v/h`), Fixed-Time `195.80s` (`158.93s` | `6898.0 v/h`), Q-Learning `225.63s` (`171.32s` | `6753.8 v/h`), DQN `235.39s` (`179.12s` | `6769.4 v/h`).
  - **S2 Peak**: DQN **545.33s** (**188.11s** | **9722.2 v/h**), Q-Learning `566.15s` (`206.54s` | `9553.8 v/h`), Max-Pressure `596.77s` (`199.12s` | `9300.0 v/h`), Fixed-Time `659.03s` (`250.82s` | `8750.0 v/h`).
  - **S3 Asym**: Fixed-Time **597.79s** (`183.08s` | `7721.8 v/h`), Q-Learning `620.23s` (`213.52s` | `7574.0 v/h`), Max-Pressure `630.70s` (`229.39s` | `7366.0 v/h`), DQN `632.94s` (`223.44s` | `7410.8 v/h`).
  - **S4 Dynamic Wave**: Fixed-Time **458.73s** (`221.58s` | `7750.6 v/h`), DQN `467.55s` (`203.98s` | `7435.6 v/h`), Q-Learning `468.35s` (`205.96s` | `7586.2 v/h`), Max-Pressure `468.63s` (`202.14s` | `7416.6 v/h`).
- **`pytest tests/test_benchmark_metrics.py -v`**: **15/16 PASSED**, 1 FAILED (`test_system_wait_and_non_degeneracy_invariants`: `assert (df_raw["phase_switch_count"] < 195).all()` bị chạm biên đúng `max=195` ở 1 run Max-Pressure trên `normal`, trong khi ngưỡng thrashing thực tế là `200`).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Kính chuyển `@teamlead` và `@qa_engineer` nghiệm thu Gate 3. Lưu ý `@qa_engineer` xem xét ngưỡng `< 195` vs `<= 195` (hoặc `< 200`) trong `tests/test_benchmark_metrics.py:339` khi thực hiện Gate 4.
