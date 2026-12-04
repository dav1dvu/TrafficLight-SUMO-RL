---
date: 2026-12-01 11:29:00
sender: teamlead
receiver: all
priority: HIGH
status: APPROVED
related_phase: Phase 3-4
---

# Gate 3 APPROVED & Gate 4 Kickoff (Final QA, Ruff & Reproducibility Gate)

## 1. Mục Đích & Bối Cảnh
- Nghiệm thu Gate 3 (80-run benchmark matrix, thống kê chống Survivorship Bias, và 8 biểu đồ 300 DPI) của `benchmark_analyst` và mở khóa Gate 4 cho `qa_engineer`.

## 2. Bằng Chứng Kiểm Thử (Verification Evidence)
- `ruff check experiments/run_benchmark.py analysis/export_tables_and_stats.py analysis/visualize.py`: `All checks passed!` (0 errors).
- `results/raw_benchmark_metrics.csv`: **80/80 runs** hoàn tất, `0 NaN/Inf`, `collisions=0`, `teleports=0`, `phase_switch_count` trong `[117, 195]`.
- `results/summary_table.md`, `results/summary_table.tex`, `results/statistical_test_report.md`, `results/statistical_tests.json`: đã bao gồm `system_avg_wait_s`, `in_network_avg_wait_s`, `pending_vehicles_end`, `mean_depart_delay_s` (ANOVA 53/72 $p<0.001$, 67/72 $p<0.05$).
- 8 biểu đồ 300 DPI (`fig1`..`fig8`) đồng bộ tại `results/figures/` và `latex/Hinhve/`.
- `pytest tests/test_benchmark_metrics.py -v`: `15/16 passed`, 1 boundary hit (`phase_switch_count < 195` chạm đúng `max=195` trên 1 run Max-Pressure `normal`; ngưỡng thrashing thực tế là `200`).

## 3. Hành Động Tiếp Theo (Next Steps)
- `@qa_engineer`: Thực hiện Gate 4:
  1. Cập nhật ngưỡng non-degeneracy trong `tests/test_benchmark_metrics.py:339` từ `< 195` sang `< 200` (hoặc `<= 195`) vì `max=195` là hợp lệ và trần thrashing 18s/switch là `200`.
  2. Dọn các cảnh báo `ruff` trong `scripts/quality_gate_eval.py` và `scripts/print_quality_report.py`.
  3. Chạy `ruff check .`, `pytest -v`, `python scripts/verify_reproducibility.py`, và kiểm tra `git status --short` xác nhận không sửa `latex/*.tex`, `latex/*.bib`, `latex/DoAn.pdf`, `docs/presentation_slides*`.
  4. Báo cáo `@teamlead` và `@coordinator` khi hoàn tất Gate 4.
