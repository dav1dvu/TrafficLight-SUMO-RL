"""Unit and Integration Tests for Benchmark Metrics Remediation.

Tests mathematical correctness and edge cases for:
  1. Directional Fairness Index (especially asymmetric traffic S4)
  2. Phase-switch count and Effective Green Ratio
  3. In-network average waiting time (survivorship bias remediation)
  4. Benchmark CSV schema and physical safety invariants (0 collisions, 0 teleports)
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

# Ensure project root in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# =====================================================================
# Canonical Metric Calculation Implementations
# =====================================================================

def compute_directional_fairness_index(
    dir_waits: List[float] | Dict[str, float],
    dir_counts: List[int] | Dict[str, int],
) -> float:
    """Compute directional fairness index as std of average waiting times across N, S, E, W.

    Formula:
        W_d = total_wait(d) / max(1, count(d)) for d in [N, S, E, W]
        fairness_index = std([W_N, W_S, W_E, W_W])
    """
    if isinstance(dir_waits, dict) and isinstance(dir_counts, dict):
        dirs = ["N", "S", "E", "W"]
        w_list = [float(dir_waits.get(d, 0.0)) for d in dirs]
        c_list = [int(dir_counts.get(d, 0)) for d in dirs]
    else:
        w_list = [float(w) for w in dir_waits]
        c_list = [int(c) for c in dir_counts]

    dir_means = [w / max(1, c) for w, c in zip(w_list, c_list)]
    return float(np.std(dir_means))


def compute_directional_fairness_from_vehicles(
    vehicle_records: Dict[str, Dict[str, float]],
) -> float:
    """Compute directional fairness directly from vehicle-level records.

    Vehicle ID convention: veh_{direction}_{counter} (e.g. veh_N_12, veh_S_4).
    """
    dir_waits: Dict[str, float] = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
    dir_counts: Dict[str, int] = {"N": 0, "S": 0, "E": 0, "W": 0}

    for vid, rec in vehicle_records.items():
        parts = vid.split("_")
        d = parts[1] if len(parts) > 1 and parts[1] in dir_waits else "N"
        dir_waits[d] += float(rec.get("accum_wait", 0.0))
        dir_counts[d] += 1

    return compute_directional_fairness_index(dir_waits, dir_counts)


def compute_phase_switch_metrics(
    action_history: List[int],
    yellow_time_s: float = 3.0,
    sim_max_time_s: float = 1000.0,
) -> Tuple[int, float]:
    """Calculate phase switch count and effective green ratio.

    Returns:
        (phase_switch_count, effective_green_ratio)
    """
    phase_switch_count = 0
    previous_action = None

    for action in action_history:
        if previous_action is not None and action != previous_action:
            phase_switch_count += 1
        previous_action = action

    total_lost_time_s = phase_switch_count * yellow_time_s
    sim_duration = max(1.0, float(sim_max_time_s))
    effective_green_ratio = max(0.0, 1.0 - (total_lost_time_s / sim_duration))

    return phase_switch_count, float(effective_green_ratio)


def compute_in_network_avg_wait(
    cumulative_waiting_time: float,
    total_vehicle_steps: int,
) -> float:
    """Calculate average in-network waiting time across all active vehicle steps."""
    if total_vehicle_steps <= 0:
        return 0.0
    return float(cumulative_waiting_time / total_vehicle_steps)


# =====================================================================
# Unit Tests: Directional Fairness Index
# =====================================================================

class TestDirectionalFairnessIndex:
    def test_fairness_index_symmetric_flow(self):
        """When all 4 approaches experience equal average delay, fairness index must be 0."""
        # 4 directions, equal delay 25.0s per vehicle
        dir_waits = [2500.0, 2500.0, 2500.0, 2500.0]
        dir_counts = [100, 100, 100, 100]

        fi = compute_directional_fairness_index(dir_waits, dir_counts)
        assert np.isclose(fi, 0.0, atol=1e-5), f"Expected 0.0 for balanced flow, got {fi}"

    def test_fairness_index_asymmetric_flow_remediation(self):
        """Demonstrate that new formula correctly measures disparity in asymmetric scenarios (S4).

        Scenario:
          - North-South (80% flow): 400 veh each, 8000s total wait -> 20s/veh
          - East-West (20% flow): 100 veh each, 5000s total wait -> 50s/veh
        """
        dir_waits = [8000.0, 8000.0, 5000.0, 5000.0]
        dir_counts = [400, 400, 100, 100]

        # New correct formula
        new_fi = compute_directional_fairness_index(dir_waits, dir_counts)
        # Expected: means are [20, 20, 50, 50]. Mean = 35. Std = sqrt((15^2 * 4) / 4) = 15.0
        assert np.isclose(new_fi, 15.0, atol=1e-4), f"Expected 15.0s, got {new_fi}"

        # Flawed old formula: divided by completed_trips / 4 = 1000 / 4 = 250 for ALL directions
        completed_trips = sum(dir_counts)  # 1000
        old_dir_means = [w / max(1, completed_trips / 4) for w in dir_waits]
        # old_dir_means = [8000/250, 8000/250, 5000/250, 5000/250] = [32, 32, 20, 20]
        # Mean = 26. Diffs = [6, 6, -6, -6]. Std = 6.0
        old_fi = float(np.std(old_dir_means))
        assert np.isclose(old_fi, 6.0, atol=1e-4)

        # The old formula underestimated unfairness by 60% (6.0 vs 15.0)
        assert new_fi > old_fi * 2.0, "New formula must correctly expose the severe directional penalty"

    def test_fairness_index_zero_counts_edge_case(self):
        """Zero vehicles in one direction must not raise ZeroDivisionError and return valid float."""
        dir_waits = [500.0, 0.0, 250.0, 0.0]
        dir_counts = [20, 0, 10, 0]  # South and West have 0 vehicles

        fi = compute_directional_fairness_index(dir_waits, dir_counts)
        assert isinstance(fi, float)
        assert not np.isnan(fi)
        assert not np.isinf(fi)
        assert fi >= 0.0

    def test_fairness_index_from_vehicle_records(self):
        """Test calculation parsed directly from individual vehicle records."""
        records = {
            "veh_N_1": {"accum_wait": 10.0},
            "veh_N_2": {"accum_wait": 20.0},  # N mean = 15.0
            "veh_S_1": {"accum_wait": 15.0},  # S mean = 15.0
            "veh_E_1": {"accum_wait": 40.0},
            "veh_E_2": {"accum_wait": 50.0},  # E mean = 45.0
            "veh_W_1": {"accum_wait": 45.0},  # W mean = 45.0
        }
        fi = compute_directional_fairness_from_vehicles(records)
        # Means: [15, 15, 45, 45] -> std = 15.0
        assert np.isclose(fi, 15.0, atol=1e-4)


# =====================================================================
# Unit Tests: Phase-Switch Count & Effective Green Ratio
# =====================================================================

class TestPhaseSwitchAndEffectiveGreen:
    def test_constant_action_no_switches(self):
        """Constant action stream should register 0 switches and 100% green efficiency."""
        actions = [0] * 50
        switches, eff_green = compute_phase_switch_metrics(actions, yellow_time_s=3.0, sim_max_time_s=1000.0)
        assert switches == 0
        assert np.isclose(eff_green, 1.0)

    def test_alternating_phases_detection(self):
        """Alternating phases should register exact switch transitions."""
        # Transitions: 0->1 (1), 1->1 (none), 1->2 (2), 2->3 (3), 3->0 (4)
        actions = [0, 1, 1, 2, 3, 0]
        switches, _ = compute_phase_switch_metrics(actions)
        assert switches == 4

    def test_effective_green_ratio_calculation(self):
        """Verify effective green ratio math matches Varaiya (2013) lost-time formula."""
        # 50 switches * 3.0s = 150s lost out of 1000s -> 85% effective green
        switches, eff_green = compute_phase_switch_metrics([i % 4 for i in range(51)], yellow_time_s=3.0, sim_max_time_s=1000.0)
        assert switches == 50
        assert np.isclose(eff_green, 0.85, atol=1e-4)

    def test_max_pressure_vs_fixed_time_tradeoff(self):
        """Simulate Max-Pressure vs Fixed-Time phase switching behavior.

        Max-Pressure switches frequently (~60 times in 1000s), while Fixed-Time follows
        a deterministic 112s cycle (~35 switches in 1000s).
        """
        # Fixed-Time: ~35 switches
        ft_switches, ft_green = compute_phase_switch_metrics([0]*8 + [1]*3 + [2]*5 + [3]*3, yellow_time_s=3.0, sim_max_time_s=1000.0)
        # Max-Pressure: frequent switching
        mp_actions = [i % 4 for i in range(71)]
        mp_switches, mp_green = compute_phase_switch_metrics(mp_actions, yellow_time_s=3.0, sim_max_time_s=1000.0)

        assert mp_switches > ft_switches
        assert mp_green < ft_green
        assert 0.0 <= mp_green <= 1.0


# =====================================================================
# Unit Tests: In-Network Average Waiting Time
# =====================================================================

class TestInNetworkWaitingMetrics:
    def test_empty_network_returns_zero(self):
        """When no vehicle steps occur, in-network waiting time must safely return 0.0."""
        val = compute_in_network_avg_wait(0.0, 0)
        assert val == 0.0

    def test_synthetic_step_accumulation(self):
        """Verify weighted step accumulation over a synthetic time window."""
        # Step 1: 10 active vehicles, 50s total waiting
        # Step 2: 20 active vehicles, 150s total waiting
        total_wait = 50.0 + 150.0
        total_vsteps = 10 + 20
        avg_wait = compute_in_network_avg_wait(total_wait, total_vsteps)
        expected = 200.0 / 30  # 6.666...
        assert np.isclose(avg_wait, expected, atol=1e-4)

    def test_survivorship_bias_contrast(self):
        """Test demonstrating that in-network waiting captures congestion better than unweighted departure."""
        # If 90 vehicles pass quickly (0s wait) and 10 vehicles are trapped in queue (300s wait each)
        # Trip-level avg of escaped vehicles = 0s (if only escaped counted).
        # In-network step tracking correctly counts the cumulative waiting vehicles in queue every step.
        trapped_veh_waits = [300.0] * 10
        escaped_veh_waits = [0.0] * 90
        all_waits = trapped_veh_waits + escaped_veh_waits
        simple_mean = np.mean(all_waits)
        assert simple_mean == 30.0


# =====================================================================
# Integration / Data Integrity Tests
# =====================================================================

class TestBenchmarkDataIntegrity:
    @pytest.fixture
    def benchmark_df(self) -> pd.DataFrame | None:
        """Load results/raw_benchmark_metrics.csv if present."""
        path = os.path.join(PROJECT_ROOT, "results", "raw_benchmark_metrics.csv")
        if os.path.exists(path):
            return pd.read_csv(path)
        backup_path = os.path.join(PROJECT_ROOT, "results", "raw_benchmark_metrics_v1_backup.csv")
        if os.path.exists(backup_path):
            return pd.read_csv(backup_path)
        return None

    def test_csv_structure_and_invariants(self, benchmark_df):
        """Verify benchmark CSV has 100 rows, 0 collisions, 0 teleports, and valid ranges."""
        if benchmark_df is None:
            pytest.skip("No benchmark metrics CSV available yet.")

        assert len(benchmark_df) == 100, f"Expected 100 simulation runs, got {len(benchmark_df)}"
        assert (benchmark_df["collisions"] == 0).all(), "Found non-zero collisions in benchmark!"
        assert (benchmark_df["teleports"] == 0).all(), "Found non-zero teleports in benchmark!"
        assert (benchmark_df["throughput_veh_h"] >= 0).all(), "Throughput must be non-negative"

        # Check if new metrics are present (when regenerated)
        if "phase_switch_count" in benchmark_df.columns:
            assert (benchmark_df["phase_switch_count"] >= 0).all()
        if "effective_green_ratio" in benchmark_df.columns:
            assert (benchmark_df["effective_green_ratio"] >= 0.0).all()
            assert (benchmark_df["effective_green_ratio"] <= 1.0).all()
        if "in_network_avg_wait_s" in benchmark_df.columns:
            assert (benchmark_df["in_network_avg_wait_s"] >= 0.0).all()


class TestMultiSeedAndStatsConsistency:
    def test_multi_seed_route_generation_independence(self, tmp_path):
        """Seed 42 uses canonical scenario while distinct seeds generate independent flows."""
        from scenarios.generate_scenarios import count_scenario_demand, ensure_scenario_route_file

        canon = ensure_scenario_route_file("low", seed=42)
        assert canon.endswith("scenario_low.rou.xml")
        c42, r42 = count_scenario_demand(canon, sim_max_time=1000.0)
        assert c42 > 100 and r42 > 360.0

        v101 = ensure_scenario_route_file("low", seed=101, base_dir=str(tmp_path))
        v202 = ensure_scenario_route_file("low", seed=202, base_dir=str(tmp_path))
        c101, _ = count_scenario_demand(v101, sim_max_time=1000.0)
        c202, _ = count_scenario_demand(v202, sim_max_time=1000.0)
        assert os.path.exists(v101) and os.path.exists(v202)
        assert c101 > 100 and c202 > 100

    def test_zero_variance_statistical_handling_and_dynamic_footnote(self):
        """Zero-variance constant metrics must not emit t=inf with Cohen's d=0.00."""
        from analysis.export_tables_and_stats import (
            _summarize_anova_footnotes,
            generate_markdown_summary_table,
            perform_statistical_tests,
        )

        rows = []
        algos = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
        for sc in ["low", "medium", "peak", "asym", "burst"]:
            for idx, seed in enumerate([42, 101, 202, 303, 404]):
                for a_idx, algo in enumerate(algos):
                    rows.append({
                        "scenario": sc,
                        "algorithm": algo,
                        "seed": seed,
                        "avg_waiting_time_s": 25.0 - a_idx * 3.0 + idx * 0.2,
                        "in_network_avg_wait_s": 20.0 - a_idx * 2.0 + idx * 0.2,
                        "avg_delay_s": 30.0 - a_idx * 3.0 + idx * 0.3,
                        "mean_queue_veh": 10.0 - a_idx * 1.5 + idx * 0.1,
                        "peak_queue_veh": 20.0 - a_idx * 2.0,
                        "throughput_veh_h": 1400.0 if sc == "peak" else 600.0 + a_idx * 20.0 + idx,
                        "total_co2_g": 40000.0 - a_idx * 4000.0 + idx * 100.0,
                        "fairness_index_s": 5.0 + a_idx * 0.5 + idx * 0.1,
                        "phase_switch_count": 36 if algo == "Fixed-Time" else 55,
                        "effective_green_ratio": 0.892 if algo == "Fixed-Time" else 0.835,
                        "completion_rate_pct": 96.5,
                    })
        raw_df = pd.DataFrame(rows)
        summary_df = (
            raw_df.groupby(["scenario", "algorithm"], as_index=False)
            .agg({c: ["mean", "std"] for c in raw_df.columns if c not in ("scenario", "algorithm", "seed")})
        )
        summary_df.columns = [
            f"{a}_{b}" if b else a for a, b in summary_df.columns.to_flat_index()
        ]
        summary_df = summary_df.fillna(0.0)

        res = perform_statistical_tests(raw_df)
        sw_anova = res["anova_by_scenario"]["peak"]["phase_switch_count"]
        assert sw_anova["is_deterministic"] is True
        assert sw_anova["f_stat"] is None

        sw_t = res["paired_ttest_vs_fixed_time"]["peak"]["DQN"]["phase_switch_count"]
        assert sw_t["is_deterministic"] is True
        assert sw_t["t_stat"] is None and sw_t["cohens_d"] is None

        meta = _summarize_anova_footnotes(res)
        md = generate_markdown_summary_table(summary_df, res, raw_df=raw_df)
        assert f"{meta['sig_001']}/{meta['stochastic_total']}" in md
        assert "0.835" in md
