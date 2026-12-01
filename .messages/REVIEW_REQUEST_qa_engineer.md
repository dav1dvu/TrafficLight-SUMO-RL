# REVIEW_REQUEST — qa_engineer (Gate 3b: Testing & SUMO Verification)

- **From**: `qa_engineer`
- **To**: `coordinator`
- **Branch**: `swarm-qa-engineer-998e1783`
- **Scope**: `tests/test_phase1.py`, `tests/test_sumo_env.py`, `FixedTimeController` tests in `tests/test_controllers.py` (untouched: `controllers/*`, `env/*`, `net/*`, `scenarios/*`, `experiments/*`, and `Max-Pressure`/`Q-Learning`/`DQN` tests).

## Summary of Changes
1. **`tests/test_phase1.py`**:
   - Updated `test_network_topology_and_signal_links` for 5x3 dedicated lanes (16 incoming, 16 outgoing, 16 links `0..15`, RTOR `'s'` `[0, 5, 8, 13]`, `split_4phase` and `symmetric_4phase` `tlLogic` programs).
   - Updated `test_scenario_fleet_and_turn_ratios` for `70/25/5` fleet, `60/40` (`N/S` vs `E/W`, `55/45` for `asym`) axis ratio, and `N/S (70/15/15)` vs `E/W (15/20/65)` turn ratios across all 4 canonical scenarios.
   - Updated `test_rtor_proceeds_when_clear_and_yields_when_blocked` for dedicated right-turn lane `E2J0_0`.
   - Parametrized `test_phase1_300s_smoke_and_multi_scenario` over `split` and `symmetric` modes (`obs_dim=40`, 16 lanes, 0 collisions/teleports).
2. **`tests/test_sumo_env.py`**:
   - Updated `obs_dim=40`, 16 incoming/outgoing lanes, phase slice `obs[32:36]`, fleet slice `obs[36:39]`, and `split` phase names.
   - Added `test_symmetric_signal_mode_phases` (`symmetric_4phase`) and `test_seed_determinism`.
3. **`tests/test_controllers.py`**:
   - Updated `FixedTimeController` tests (`test_fixed_time_presets_and_defaults`, `test_fixed_time_phase_progression_and_min_green`, `test_fixed_time_save_and_load`, `test_fixed_time_100_steps_in_sumo_env` for `split` & `symmetric`).

## Verification Evidence
- `pytest tests/test_phase1.py tests/test_sumo_env.py tests/test_benchmark_metrics.py -v`: **36 passed** in 45.36s.
- `pytest tests/test_controllers.py -k fixed_time -v`: **5 passed, 19 deselected** in 64.51s.
- `ruff check tests/`: **All checks passed!** (0 errors).
- `ruff check . --statistics`: **27 errors** (all pre-existing in untouched `net/build_network.py` and `scenarios/generate_scenarios.py`).
- Real SUMO/libsumo execution confirmed: 16 incoming/outgoing lanes, 16 links `0..15`, RTOR `[0, 5, 8, 13]`, 70/25/5 fleet, 60/40 axis (55/45 asym), N/S 70/15/15 & E/W 15/20/65 turns, 0 collisions, 0 teleports, and seed determinism.
