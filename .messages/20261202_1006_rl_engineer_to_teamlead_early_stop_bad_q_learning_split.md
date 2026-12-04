---
date: 2026-12-02 10:06:29
sender: rl_engineer
receiver: teamlead
priority: URGENT
status: BLOCKED
related_phase: Phase 4
---

# EARLY_STOP_BAD: Q-Learning (split)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Q-Learning training for `split` triggered Branch 1 early stopping at cycle 20 (episode 120).

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
Post-warmup failure to beat FixedTime for 6 validations (wait=445.14s vs baseline=367.08s, thru=7929.2 vs baseline=8504.2, zero_starvation=False, regimes=[normal(wait=316.83s, thru=6430.5, zero_starve=True); peak(wait=573.44s, thru=9428.0, zero_starve=False)]).

## 3. Sản Phẩm Bàn Giao / Artifacts
- `results/training_log_q_split.csv`
- `results/training_log.csv`

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
Last validation: {'zero_starvation': False, 'mean_wait': 445.1375, 'mean_thru': 7929.25, 'collisions': 0, 'teleports': 0, 'has_nan': False, 'by_regime': {'normal': {'mean_wait': 316.83, 'mean_thru': 6430.5, 'zero_starvation': True}, 'peak': {'mean_wait': 573.4449999999999, 'mean_thru': 9428.0, 'zero_starvation': False}}} vs FixedTime baseline: 367.08s

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
Investigate reward scaling, hyperparameters, or phase mapping before retrying.
