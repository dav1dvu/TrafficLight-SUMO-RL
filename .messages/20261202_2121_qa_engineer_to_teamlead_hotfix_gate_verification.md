---
date: 2026-12-02 21:21:00
sender: qa_engineer
receiver: teamlead
priority: NORMAL
status: REVIEW_REQUEST
related_phase: Phase 2
---

# Hotfix Gate Verification Report: EarlyStopping Tolerance Plateau & Fig. 6 1-Mode/2-Mode

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Nghiệm thu Hotfix Gate (#12 của `@rl_engineer` và #13 của `@benchmark_analyst`): xác nhận `EarlyStoppingMonitor.step()` không bị treo vô hạn trong vùng `normal` tolerance 5% và `plot_fig6_rl_learning_curves` xử lý đúng cả 1-mode lẫn 2-mode (bao gồm `.str.lower()`).

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **`tests/test_controllers.py` (`test_early_stopping_monitor_two_branches`, L615-649)**:
   - Bổ sung kịch bản trong vùng tolerance 5% của `normal` (`normal=61.5..63.0` vs baseline `60.0`, `peak=474..480 < 500.0`):
     - Khi `wait` vẫn giảm `>= min_delta`: trả về `("CONTINUE", "improving_within_normal_tolerance")` và `bad_streak == 0`.
     - Khi đi ngang đủ `patience_bad=2` chu kỳ: trả về `within_normal_tolerance_streak_1` -> `EARLY_STOP_BAD` (kèm thông báo `"normal-regime tolerance band"`).
2. **In-memory `plot_fig6_rl_learning_curves` check (mock `save_and_sync_figure`, không ghi `results/figures/`)**:
   - Kiểm tra cả DataFrame 2-mode (`"SPLIT"`, `"split"`, `"Symmetric"`, `"symmetric"`) và 1-mode thực tế từ `results/training_log_q_split.csv` (120 dòng).

## 3. Sản Phẩm Bàn Giao / Artifacts
- [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py#L615-L649)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- **In-memory Fig. 6 check**:
  `IN_MEMORY_BOTH_OK: 2-mode axes= 8 1-mode(training_log_q_split.csv rows= 120 ) axes= 4`
- **`ruff check .`**: `All checks passed!` (exit code 0).
- **`pytest tests/test_controllers.py -k "early_stopping or compute_eff_reward" -v`**:
  `2 passed, 32 deselected in 2.33s` (`test_early_stopping_monitor_two_branches` PASSED, `test_compute_eff_reward_non_positive_and_semi_mdp_scaling` PASSED).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Không có blocker. Hotfix Gate đạt 100%, sẵn sàng cho Phase 2.
