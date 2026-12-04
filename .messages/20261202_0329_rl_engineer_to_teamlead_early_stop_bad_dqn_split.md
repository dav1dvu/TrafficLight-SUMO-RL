---
date: 2026-12-02 03:29:32
sender: rl_engineer
receiver: teamlead
priority: URGENT
status: BLOCKED
related_phase: Phase 4
---

# EARLY_STOP_BAD: DQN (split)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
DQN training for `split` triggered Branch 1 early stopping at cycle 14 (episode 84).

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
Post-warmup failure to beat FixedTime for 4 validations (wait=418.92s vs baseline=367.08s, thru=8124.5 vs baseline=8504.2, zero_starvation=True).

## 3. Sản Phẩm Bàn Giao / Artifacts
- `results/training_log_dqn_split.csv`
- `results/training_log.csv`

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
Last validation: {'zero_starvation': True, 'mean_wait': 418.92499999999995, 'mean_thru': 8124.5, 'collisions': 0, 'teleports': 0, 'has_nan': False} vs FixedTime baseline: 367.08s

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
Investigate reward scaling, network lr, or replay buffer before retrying.
