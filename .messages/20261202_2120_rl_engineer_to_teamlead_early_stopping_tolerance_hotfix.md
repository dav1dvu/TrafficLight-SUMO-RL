---
date: 2026-12-02 21:20:00
sender: rl_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 2
---

# Hotfix: Ngăn Bẫy Vòng Lặp Vô Hạn Trong `EarlyStoppingMonitor.step()` (`experiments/train_agents.py`)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Khắc phục bẫy treo vòng lặp khi chạy `--max-episodes 0` (10,000 cycles) trong `EarlyStoppingMonitor.step()` nếu agent rơi vào vùng dung sai `normal` (`acceptable_for_bad == True`, `beats_fixed_time == False`) và đi ngang mãi không vượt ngưỡng FixedTime chuẩn.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
- **`EarlyStoppingMonitor.step()` (`experiments/train_agents.py:L259-297`)**:
  - Hợp nhất nhánh `if not beats_fixed_time:` (bao gồm cả trường hợp `acceptable_for_bad == True` lẫn `False`) để không bao giờ trả về `("CONTINUE", ...)` vô điều kiện.
  - Theo dõi `mean_still_improving` / `regime_still_improving` so với `best_any_wait` / `best_any_regime_waits` (đồng thời cập nhật `best_any_*`).
  - Nếu còn cải thiện `>= min_delta`, reset `bad_streak = 0` và `CONTINUE` (`improving_within_normal_tolerance` hoặc `improving_below_baseline`).
  - Nếu đi ngang trong `patience_bad` lần validation liên tiếp mà vẫn chưa đạt `beats_fixed_time`, trả về `EARLY_STOP_BAD` kèm thông báo rõ ràng về plateau trong vùng dung sai `normal`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py#L259-L297)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check experiments/train_agents.py`: `All checks passed!`
- `python -m py_compile experiments/train_agents.py`: exit code 0.
- Smoke test `EarlyStoppingMonitor` (3 lần validation đi ngang trong vùng dung sai `normal` với `patience_bad=3`): `within_normal_tolerance_streak_1` -> `within_normal_tolerance_streak_2` -> `EARLY_STOP_BAD` (`plateau inside normal-regime tolerance band without beating strict FixedTime`).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Sẵn sàng để Team Lead nghiệm thu hotfix trước khi chạy Phase 2.
