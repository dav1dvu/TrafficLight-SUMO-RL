---
date: 2026-12-09 04:29:30
sender: rl_engineer
receiver: teamlead
priority: URGENT
status: BLOCKED
related_phase: Phase 4
---

# EARLY_STOP_BAD: Q-Learning (split)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Q-Learning training for `split` triggered Branch 1 early stopping at cycle 26 (episode 156).

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
Post-warmup failure to beat FixedTime (and no improvement >= 1.50s) for 4 validations (wait=428.09s vs baseline=367.08s, thru=8172.8 vs baseline=8504.2, zero_starvation=True, regimes=[normal(wait=315.77s, thru=6457.0, zero_starve=True); peak(wait=540.40s, thru=9888.5, zero_starve=True)]).

## 3. Sản Phẩm Bàn Giao / Artifacts
- `results/training_log_q_split.csv`
- `results/training_log.csv`

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
Last validation: {'zero_starvation': True, 'mean_wait': 428.09, 'mean_thru': 8172.75, 'collisions': 0, 'teleports': 0, 'has_nan': False, 'by_regime': {'peak': {'mean_wait': 540.405, 'mean_thru': 9888.5, 'zero_starvation': True}, 'normal': {'mean_wait': 315.775, 'mean_thru': 6457.0, 'zero_starvation': True}}} vs FixedTime baseline: 367.08s

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
Investigate reward scaling, hyperparameters, or phase mapping before retrying.
