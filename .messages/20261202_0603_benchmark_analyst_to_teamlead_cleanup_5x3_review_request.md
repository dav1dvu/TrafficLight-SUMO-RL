---
date: 2026-12-02 06:03:00
sender: benchmark_analyst
receiver: teamlead
priority: NORMAL
status: REVIEW_REQUEST
related_phase: Phase 4
---

# Cleanup Legacy 5x2 / `dynamic_wave` Artifacts & Strings in `analysis/` and `results/`

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Dọn dẹp các tệp và chuỗi văn bản cũ từ cấu hình `5x2` (80 lượt, 4 kịch bản, tỷ lệ xe 80%/15%/5%) trong `results/` và `analysis/` để đồng bộ hoàn toàn với cấu hình `5x3` hiện hành (40 lượt = `4 thuật toán x 2 kịch bản x 5 seeds`, tỷ lệ xe `70% xe máy / 25% ô tô / 5% xe buýt`).

## 2. Nội Dung / Thay Đổi Kỹ Thuật (Technical Content)
- **`results/dynamic_wave_dynamics.csv`**: Đã xóa khỏi nhánh `main`.
- **`analysis/visualize.py`**:
  - Thêm `"fig5_dynamic_wave_and_peak_dynamics.png"` vào `STALE_FIGURES` để `cleanup_stale_figures()` tự động dọn dẹp tệp cũ.
  - Cập nhật docstring từ `5x2 RTOR` sang `5x3 RTOR`.
  - Cập nhật nhãn chú thích Figure 4 từ `"Motorcycles (80%)"` / `"Passenger Cars (15%)"` sang `"Motorcycles (70%)"` / `"Passenger Cars (25%)"`.
- **`analysis/export_tables_and_stats.py`**:
  - Cập nhật các chuỗi docstring, tiêu đề Markdown, caption/header LaTeX từ `5x2`, `80 LUOT`, `4 kich ban`, `80% xe may / 15% o to / 5% xe buyt` sang `5x3`, `40 LUOT` (`4 thuật toán x 2 kịch bản x 5 seeds`), `2 kich ban`, `70% xe may / 25% o to / 5% xe buyt`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [analysis/visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py)
- [analysis/export_tables_and_stats.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py)
- Đã xóa: `results/dynamic_wave_dynamics.csv`

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check analysis/`: `All checks passed!` (0 lỗi).
- `git status -s`: chỉ thay đổi `analysis/export_tables_and_stats.py`, `analysis/visualize.py`, và xóa `results/dynamic_wave_dynamics.csv` (không đụng `controllers/*`, `experiments/train_agents.py`, `latex/`, `tests/*`, `README.md`).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- `@teamlead`: Đề nghị rà soát và phê duyệt (`APPROVED`).
