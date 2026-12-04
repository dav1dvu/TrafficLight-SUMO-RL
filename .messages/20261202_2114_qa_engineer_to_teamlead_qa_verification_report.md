---
date: 2026-12-02 21:14:00
sender: qa_engineer
receiver: teamlead
priority: NORMAL
status: REVIEW_REQUEST
related_phase: Phase 2
---

# QA Verification Report: 432-State Reproducibility, Reward/EarlyStopping Tests & Fig. 6 In-Memory Check

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Nghiệm thu các thay đổi của `@rl_engineer` (#6) và `@benchmark_analyst` (#5), đồng thời cập nhật kiểm tra shape Q-table 432-state trong `scripts/verify_reproducibility.py` và chạy đầy đủ bộ kiểm thử lint + unit/integration test.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **`scripts/verify_reproducibility.py` (`_check_q_learning_checkpoint`, L92-96)**:
   - Thay thế shape hardcode `(144, 4)` bằng `expected_shape = (QLearningController.NUM_STATES, 4)` (`(432, 4)`) cho cả `q_table` và `visit_counts`.
2. **`tests/test_controllers.py` (L28, L551-571, L616-648)**:
   - `test_early_stopping_monitor_two_branches`: xác nhận `bad_streak` giữ nguyên `0` (`reason == "improving_below_baseline"`) khi `mean_wait` vẫn giảm `>= min_delta` (`60.0 -> 55.0 -> 52.0`), và chỉ tăng tới `EARLY_STOP_BAD` sau `patience_bad=3` chu kỳ đi ngang (`52.0 -> 51.5 -> 51.5`).
   - `test_compute_eff_reward_non_positive_and_semi_mdp_scaling`: xác nhận `_compute_eff_reward <= 0.0` (kể cả khi hàng đợi giảm mạnh hoặc `pending_backlog`/`total_waiting_time` thay đổi) và tỷ lệ phạt `dt=18s` (switch + yellow) so với `dt=5s` (stay) (`r_switch < r_stay < 0.0`, `r_switch / r_stay > 3.0`).
3. **In-memory verification of `plot_fig6_rl_learning_curves` (`analysis/visualize.py`)**:
   - Mock `analysis.visualize.save_and_sync_figure` với dữ liệu tổng hợp chứa `signal_mode` `"split"` và `"symmetric"` (không ghi ra `results/figures/`).

## 3. Sản Phẩm Bàn Giao / Artifacts
- [scripts/verify_reproducibility.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py#L92-L96)
- [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py#L551-L648)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- **`ruff check .`**: `All checks passed!` (exit code 0).
- **`pytest tests/test_controllers.py -v`**: `34 passed in 123.59s (0:02:03)` (0 failed, 0 skipped, 0 errors).
- **In-memory `plot_fig6_rl_learning_curves`**:
  `IN_MEMORY_FIG6_OK: fig6_rl_learning_curves_comparison.png axes= 8 titles= ['Tabular Q-Learning (split_4phase) (2 Episodes, 2-Scenario Cycle)', 'Deep Q-Network (split_4phase) (1 Episodes, 2-Scenario Cycle)', 'Tabular Q-Learning (symmetric_4phase) (1 Episodes, 2-Scenario Cycle)', 'Deep Q-Network (symmetric_4phase) (2 Episodes, 2-Scenario Cycle)']`

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Không có blocker. Sẵn sàng để Team Lead phê duyệt (`APPROVED`) và mở khóa chạy Phase 2 training / Phase 3 benchmark.
