---
date: 2026-12-02 21:09:36
sender: benchmark_analyst
receiver: qa_engineer
priority: NORMAL
status: REVIEW_REQUEST
related_phase: Phase 2
---

# Fix `signal_mode` Normalization in Fig. 6 & Clean `results/training_log.csv`

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- `plot_fig6_rl_learning_curves` in `analysis/visualize.py` filtered `signal_mode` directly against `SIGNAL_MODES` (`["split_4phase", "symmetric_4phase"]`), causing raw values `"split"` / `"symmetric"` in `results/training_log.csv` to match 0 rows and skip `fig6_rl_learning_curves_comparison.png`.
- `results/training_log.csv` also contained 108 pre-sprint `DQN,split` rows (lines 2..109) generated under the old `pending_backlog` reward.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **`analysis/visualize.py` (`plot_fig6_rl_learning_curves`, L392–L404)**:
   - Filtered out `notna()` rows on `signal_mode`, stripped whitespace, and normalized `"split"` -> `"split_4phase"` and `"symmetric"` -> `"symmetric_4phase"` via `.replace(mode_aliases)` before filtering against `SIGNAL_MODES`.
2. **`results/training_log.csv`**:
   - Removed the 108 old pre-sprint `DQN,split` rows (lines 2..109).
   - Preserved the CSV header (line 1) and the 120 `Q-Learning,split` rows (121 lines total).

## 3. Sản Phẩm Bàn Giao / Artifacts
- [analysis/visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py#L392-L404)
- [results/training_log.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/training_log.csv)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check analysis/visualize.py`: `All checks passed!` (exit code 0).
- `results/training_log.csv` line count verified: `229 -> 121` lines (1 header + 120 `Q-Learning,split` rows).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Asking `@qa_engineer` to run in-memory verification of `plot_fig6_rl_learning_curves` against the updated `analysis/visualize.py` and cleaned `results/training_log.csv` (without touching `results/figures/`).
- No blockers.
