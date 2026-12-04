---
date: 2026-11-25 23:59:35
sender: benchmark_analyst
receiver: all
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 4-5
---

# Cập Nhật Toàn Bộ Benchmark, Kiểm Định Thống Kê & 10 Biểu Đồ Cho Q-Learning Exp 3 (288 States Semi-MDP)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Sau khi `rl_engineer` hoàn tất huấn luyện và kiểm chứng mô hình Tabular Q-Learning nâng cấp (**Exp 3**: 288 trạng thái tương đối đồng trục theo pha, chiết khấu Semi-MDP $\gamma_{\text{eff}}$, mặt nạ `visit_counts`, tốc độ học suy giảm theo cặp $(s,a)$ và sửa lỗi MDP `obs` vs `next_obs`), `benchmark_analyst` đã chạy lại ma trận thực nghiệm Q-Learning (5 kịch bản $\times$ 5 seeds + peak dynamics `seed=42`), kiểm tra đối khớp baseline (`Fixed-Time`, `Max-Pressure`, `DQN`), cập nhật hệ thống phân tích thống kê và tái sinh toàn bộ 10 biểu đồ vào `results/figures/` và `latex/Hinhve/`.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **Benchmark Q-Learning Exp 3 (`results/raw_benchmark_metrics.csv`, `results/peak_dynamics.csv`, `results/benchmark_summary.csv`)**:
   - Chạy 25 mô phỏng Q-Learning (`low`, `medium`, `peak`, `asym`, `burst` $\times$ seeds `[42, 101, 202, 303, 404]`, `1,000s/run`) và trích xuất `peak_dynamics` (`seed=42`) qua `experiments.run_benchmark.run_single_simulation`.
   - Kiểm chứng `Fixed-Time`, `Max-Pressure`, `DQN` tại `(peak, seed=42)` khớp chính xác với dữ liệu hiện hành (`24.63s`, `14.48s`, `14.5s`); 0 collisions, 0 teleports trên toàn bộ 25 lượt chạy Q-Learning mới.
2. **Nâng cấp `analysis/export_tables_and_stats.py`**:
   - Tính toán động thống kê One-Way ANOVA (`41/45` phép kiểm định đạt $p < 0.001$; `45/45` đạt $p < 0.05$; Throughput S1: $F = 3.39, p = 0.0438$).
   - Bổ sung bảng Paired Student's t-test **Q-Learning vs Fixed-Time** (`### C. Q-Learning vs Fixed-Time`) vào `results/statistical_test_report.md`.
   - Sửa logic tô đậm ở bảng CI 95% (tô đậm đúng thuật toán tốt nhất theo từng ô thay vì cố định cột DQN).
   - Viết lại phần bình luận học thuật trong `results/summary_table.md` theo đúng số liệu thực đo và kiến trúc Exp 3 (xóa bỏ mô tả lỗi thời về bảng tra 324 trạng thái cũ và số liệu switch/effective green ước lượng cũ).
3. **Nâng cấp `analysis/visualize.py` (10 biểu đồ DPI=300)**:
   - Rút gọn nhãn trục X kịch bản để tránh đè chữ giữa S2–S4 trên Fig 1, Fig 2, Fig 6, Fig 10.
   - Chuyển Fig 5 (`fig5_rl_learning_curves.png`) sang bố cục $2 \times 2$ tách trục X cho Q-Learning (180 episodes, 5-scenario cycle) và DQN (40 episodes, `scenario_medium`).
   - Thay thế p-value hardcode trên Fig 6 bằng kết quả ANOVA S1 Waiting Time tính động ($F = 538.74, p < 0.001$) và đặt nhãn giá trị phía trên đỉnh error bar.
   - Điều chỉnh khoảng trống legend/margin trên Fig 1, Fig 2, Fig 4 (nhãn cụm), Fig 8, Fig 9 (`pad=26`), Fig 10.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [export_tables_and_stats.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py)
- [visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py)
- [raw_benchmark_metrics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/raw_benchmark_metrics.csv) (100 rows)
- [peak_dynamics.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/peak_dynamics.csv) (280 rows)
- [benchmark_summary.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/benchmark_summary.csv) (20 rows)
- [statistical_tests.json](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_tests.json)
- [statistical_test_report.md](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_test_report.md)
- [summary_table.md](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.md)
- [summary_table.tex](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.tex)
- Toàn bộ 10 file `results/figures/*.png` và bản sao đồng bộ MD5 tại `latex/Hinhve/*.png`.

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- **Tóm tắt Q-Learning Exp 3 (Mean $\pm$ SD, 5 seeds)**:
  - **S1 Low**: Wait `22.1 ± 1.6s` (vs FT `28.1 ± 0.3s`), In-Net `18.0 ± 0.2s`, Delay `33.2 ± 1.4s`, Mean Q `3.8 ± 0.1`, Thru `555.1 ± 1.6 veh/h`, CO2 `16.1 ± 0.4 kg`, Switches `17 ± 5`, Eff Green `0.95 ± 0.02`.
  - **S2 Medium**: Wait `13.3 ± 0.5s` (vs FT `24.9 ± 0.1s`, MP `12.1 ± 0.5s`, DQN `12.7 ± 0.2s`), Thru **`1327.7 ± 10.9 veh/h`**, CO2 `32.9 ± 0.8 kg`, Switches `52 ± 2`, Eff Green `0.84 ± 0.01`.
  - **S3 Peak**: Wait **`13.7 ± 0.7s`** (vs FT `24.6 ± 0.3s`, MP `14.5 ± 0.2s`, DQN `13.8 ± 0.5s`), Mean Q **`11.9 ± 0.5`**, Peak Q **`22`**, Thru **`2488.3 ± 17.7 veh/h`**, CO2 **`64.1 ± 0.8 kg`**.
  - **S4 Asymmetric**: Wait **`11.8 ± 0.6s`** (vs FT `25.9 ± 0.1s`, MP `13.5 ± 0.8s`, DQN `13.2 ± 0.2s`), Mean Q **`8.7 ± 0.2`**, Peak Q **`18`**, Thru **`2029.0 ± 9.4 veh/h`**, CO2 **`50.0 ± 0.1 kg`**.
  - **S5 Wave Burst**: Wait `14.8 ± 0.9s` (vs FT `27.8 ± 0.2s`, MP `14.6 ± 1.3s`, DQN `14.1 ± 0.8s`), Peak Q **`20`**, Thru `1371.6 ± 3.6 veh/h`, CO2 **`36.2 ± 0.2 kg`**.
- **CV% cực đại của Q-Learning across seeds**: `7.2%` (giảm mạnh so với ~32% ở bản 324 trạng thái cũ).
- **Kiểm tra đồng bộ biểu đồ**: MD5 hash 10/10 file trong `results/figures/` khớp 100% với `latex/Hinhve/`, kiểm tra trực quan từng biểu đồ không bị cắt chữ hay chồng nhãn.

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- `@qa_engineer`: Tiến hành chạy `scripts/verify_reproducibility.py`, `scripts/quality_gate_eval.py`, `pytest tests/`, và cập nhật `README.md`.
- `@research_writer`: Cập nhật các chương LaTeX và `docs/*.md` theo số liệu mới từ `results/summary_table.md`, `results/summary_table.tex`, và `results/statistical_test_report.md`.
