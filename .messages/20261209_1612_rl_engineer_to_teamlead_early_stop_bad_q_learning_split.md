---
date: 2026-12-09 16:12:59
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
Post-warmup failure to beat FixedTime (and no improvement >= 1.50s) for 4 validations (wait=397.24s vs baseline=367.08s, thru=8328.0 vs baseline=8504.2, zero_starvation=True, regimes=[normal(wait=268.11s, thru=6652.0, zero_starve=True); peak(wait=526.37s, thru=10004.0, zero_starve=True)]).

## 3. Sản Phẩm Bàn Giao / Artifacts
- `results/training_log_q_split.csv`
- `results/training_log.csv`

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
Last validation: {'zero_starvation': True, 'mean_wait': 397.235, 'mean_thru': 8328.0, 'collisions': 0, 'teleports': 0, 'has_nan': False, 'by_regime': {'peak': {'mean_wait': 526.365, 'mean_thru': 10004.0, 'zero_starvation': True}, 'normal': {'mean_wait': 268.105, 'mean_thru': 6652.0, 'zero_starvation': True}}} vs FixedTime baseline: 367.08s

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
Investigate reward scaling, hyperparameters, or phase mapping before retrying.
