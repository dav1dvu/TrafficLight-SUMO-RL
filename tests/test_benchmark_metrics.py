"""Unit and Integration Tests for Benchmark Metrics (3x3 & 5x3 RTOR, 8 Metric Groups).

Tests mathematical correctness and edge cases for:
  1. Directional Fairness Index
  2. Phase-switch count and Effective Green Ratio (3600s)
  3. In-network average waiting time
  4. Max & P95 waiting time, average delay (from time_loss), mean queue_m,
     CO2 mg/veh, and inference_time_mean_ms / p95 / max
  5. Benchmark CSV integrity & summary consistency check
  6. Multi-seed route generation independence for 3x3 & 5x3 scenarios
  7. Signal mode selection & shard merging helpers
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# =====================================================================
# Canonical Metric Calculation Helpers
# =====================================================================


def compute_directional_fairness_index(
    dir_waits: list[float] | dict[str, float],
    dir_counts: list[int] | dict[str, int],
) -> float:
    """Compute directional fairness index as std of average waiting times across N, S, E, W."""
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
    vehicle_records: dict[str, dict[str, float]],
) -> float:
    """Compute directional fairness directly from vehicle-level records."""
    dir_waits: dict[str, float] = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
    dir_counts: dict[str, int] = {"N": 0, "S": 0, "E": 0, "W": 0}

    for vid, rec in vehicle_records.items():
        parts = vid.split("_")
        d = parts[1] if len(parts) > 1 and parts[1] in dir_waits else "N"
        dir_waits[d] += float(rec.get("accum_wait", 0.0))
        dir_counts[d] += 1

    return compute_directional_fairness_index(dir_waits, dir_counts)


def compute_phase_switch_metrics(
    action_history: list[int],
    yellow_time_s: float = 3.0,
    sim_max_time_s: float = 3600.0,
) -> tuple[int, float]:
    """Calculate phase switch count and effective green ratio."""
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


def compute_wait_tail_stats(vehicle_records: dict[str, dict[str, float]]) -> tuple[float, float]:
    """Return (max_waiting_time_s, p95_waiting_time_s) from vehicle accum_wait distribution."""
    if not vehicle_records:
        return 0.0, 0.0
    waits = np.array([float(r.get("accum_wait", 0.0)) for r in vehicle_records.values()], dtype=np.float64)
    return float(np.max(waits)), float(np.percentile(waits, 95))


def compute_avg_delay_from_time_loss(vehicle_records: dict[str, dict[str, float]]) -> float:
    """Return average delay (seconds/vehicle) directly from SUMO time_loss records."""
    if not vehicle_records:
        return 0.0
    losses = [float(r.get("time_loss", 0.0)) for r in vehicle_records.values()]
    return float(np.mean(losses))


def compute_mean_queue_meters(step_queue_m_series: list[float]) -> float:
    """Return mean queue length in meters across simulation steps."""
    if not step_queue_m_series:
        return 0.0
    return float(np.mean(step_queue_m_series))


def compute_avg_co2_mg_per_veh(total_co2_mg: float, total_vehicles: int) -> float:
    """Return average CO2 emissions in mg per vehicle."""
    if total_vehicles <= 0:
        return 0.0
    return float(total_co2_mg / total_vehicles)


def compute_inference_time_stats(samples_ms: list[float]) -> tuple[float, float, float]:
    """Return (mean_ms, p95_ms, max_ms) for controller decision inference latency."""
    if not samples_ms:
        return 0.0, 0.0, 0.0
    arr = np.array(samples_ms, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 95)), float(np.max(arr))


# =====================================================================
# Unit Tests: Directional Fairness Index
# =====================================================================


class TestDirectionalFairnessIndex:
    def test_fairness_index_symmetric_flow(self):
        """When all 4 approaches experience equal average delay, fairness index must be 0."""
        fi = compute_directional_fairness_index([2500.0] * 4, [100] * 4)
        assert np.isclose(fi, 0.0, atol=1e-5)

    def test_fairness_index_asymmetric_flow_remediation(self):
        """Verify directional fairness captures N/S vs E/W disparity."""
        fi = compute_directional_fairness_index([8000.0, 8000.0, 5000.0, 5000.0], [400, 400, 100, 100])
        assert np.isclose(fi, 15.0, atol=1e-4)

    def test_fairness_index_zero_counts_edge_case(self):
        """Zero vehicles in one direction must not raise ZeroDivisionError."""
        fi = compute_directional_fairness_index([500.0, 0.0, 250.0, 0.0], [20, 0, 10, 0])
        assert isinstance(fi, float) and not np.isnan(fi) and not np.isinf(fi) and fi >= 0.0

    def test_fairness_index_from_vehicle_records(self):
        """Test calculation parsed directly from individual vehicle records."""
        records = {
            "veh_N_1": {"accum_wait": 10.0},
            "veh_N_2": {"accum_wait": 20.0},
            "veh_S_1": {"accum_wait": 15.0},
            "veh_E_1": {"accum_wait": 40.0},
            "veh_E_2": {"accum_wait": 50.0},
            "veh_W_1": {"accum_wait": 45.0},
        }
        assert np.isclose(compute_directional_fairness_from_vehicles(records), 15.0, atol=1e-4)


# =====================================================================
# Unit Tests: Phase-Switch Count & Effective Green Ratio
# =====================================================================


class TestPhaseSwitchAndEffectiveGreen:
    def test_constant_action_no_switches(self):
        """Constant action stream should register 0 switches and 100% green efficiency."""
        switches, eff_green = compute_phase_switch_metrics([0] * 50, yellow_time_s=3.0, sim_max_time_s=3600.0)
        assert switches == 0
        assert np.isclose(eff_green, 1.0)

    def test_alternating_phases_detection(self):
        """Alternating phases should register exact switch transitions."""
        switches, eff_green = compute_phase_switch_metrics([0, 1, 1, 2, 3, 0], yellow_time_s=3.0, sim_max_time_s=3600.0)
        assert switches == 4
        assert np.isclose(eff_green, 1.0 - (12.0 / 3600.0), atol=1e-6)


# =====================================================================
# Unit Tests: In-Network Wait & 8 New Benchmark Metric Formulas
# =====================================================================


class TestNewBenchmarkMetrics:
    def test_in_network_avg_wait(self):
        """Verify in-network waiting time handles empty and non-empty steps."""
        assert compute_in_network_avg_wait(0.0, 0) == 0.0
        assert np.isclose(compute_in_network_avg_wait(200.0, 30), 200.0 / 30, atol=1e-4)

    def test_max_and_p95_waiting_time(self):
        """Verify max_waiting_time_s and p95_waiting_time_s from vehicle records."""
        assert compute_wait_tail_stats({}) == (0.0, 0.0)
        records = {f"veh_N_{i}": {"accum_wait": float(i)} for i in range(1, 101)}
        max_w, p95_w = compute_wait_tail_stats(records)
        assert max_w == 100.0
        assert np.isclose(p95_w, 95.05, atol=1e-2)

    def test_avg_delay_from_time_loss(self):
        """Verify avg_delay_s computes mean of SUMO time_loss values."""
        assert compute_avg_delay_from_time_loss({}) == 0.0
        records = {
            "v1": {"time_loss": 12.5},
            "v2": {"time_loss": 27.5},
            "v3": {"time_loss": 20.0},
        }
        assert np.isclose(compute_avg_delay_from_time_loss(records), 20.0, atol=1e-5)

    def test_mean_queue_meters(self):
        """Verify mean_queue_m averages step-level queue lengths in meters."""
        assert compute_mean_queue_meters([]) == 0.0
        assert np.isclose(compute_mean_queue_meters([10.0, 20.0, 30.0]), 20.0, atol=1e-5)

    def test_avg_co2_mg_per_veh(self):
        """Verify avg_co2_mg_per_veh divides total mg by vehicle count safely."""
        assert compute_avg_co2_mg_per_veh(50000.0, 0) == 0.0
        assert np.isclose(compute_avg_co2_mg_per_veh(250000.0, 100), 2500.0, atol=1e-5)

    def test_inference_time_stats(self):
        """Verify inference_time_mean_ms, p95, and max calculations."""
        assert compute_inference_time_stats([]) == (0.0, 0.0, 0.0)
        samples = [0.2, 0.3, 0.4, 0.5, 1.6]
        mean_ms, p95_ms, max_ms = compute_inference_time_stats(samples)
        assert np.isclose(mean_ms, 0.6, atol=1e-5)
        assert np.isclose(p95_ms, np.percentile(samples, 95), atol=1e-5)
        assert max_ms == 1.6


# =====================================================================
# Integration / Data Integrity Tests
# =====================================================================


class TestBenchmarkDataIntegrity:
    @pytest.fixture(params=[
        ("3x3", 4, 40),
        ("5x3_transfer", 6, 60),
    ])
    def benchmark_bundle(self, request) -> tuple[str, int, int, pd.DataFrame]:
        """Load canonical 32D benchmark CSVs (results/3x3 and results/5x3_transfer)."""
        subdir, expected_algos, expected_rows = request.param
        path = os.path.join(PROJECT_ROOT, "results", subdir, "raw_benchmark_metrics.csv")
        assert os.path.exists(path), f"Missing {path}"
        return subdir, expected_algos, expected_rows, pd.read_csv(path)

    def test_csv_structure_and_invariants(self, benchmark_bundle):
        """Verify 3x3 and 5x3_transfer benchmark CSV invariants across all recorded configs."""
        subdir, expected_algos, expected_rows, benchmark_df = benchmark_bundle
        algos_present = set(benchmark_df["algorithm"].astype(str))
        assert {"Fixed-Time", "Max-Pressure"}.issubset(algos_present)
        assert len(algos_present) == expected_algos, (
            f"[{subdir}] Expected {expected_algos} algos/configs, got {sorted(algos_present)}"
        )
        assert len(benchmark_df) == expected_rows, (
            f"[{subdir}] Expected {expected_rows} rows, got {len(benchmark_df)}"
        )
        assert not benchmark_df.isna().any().any(), f"Found NaN values in results/{subdir}/raw_benchmark_metrics.csv!"
        assert (benchmark_df["collisions"] == 0).all(), f"[{subdir}] Found non-zero collisions!"
        assert (benchmark_df["teleports"] == 0).all(), f"[{subdir}] Found non-zero teleports!"
        assert (benchmark_df["throughput_veh_h"] >= 0).all(), "Throughput must be non-negative"
        assert set(benchmark_df["scenario"].astype(str)) == {"normal", "peak"}
        assert set(benchmark_df["signal_mode"].astype(str)) == {"symmetric_4phase"}

        required_cols = [
            "algorithm",
            "signal_mode",
            "scenario",
            "seed",
            "avg_waiting_time_s",
            "in_network_avg_wait_s",
            "avg_delay_s",
            "mean_queue_veh",
            "mean_queue_m",
            "mean_queue_pcu",
            "max_waiting_time_s",
            "p95_waiting_time_s",
            "total_co2_kg",
            "avg_co2_mg_per_veh",
            "inference_time_mean_ms",
            "phase_switch_count",
            "effective_green_ratio",
        ]
        for col in required_cols:
            assert col in benchmark_df.columns, f"[{subdir}] Missing required benchmark column: {col}"


class TestMultiSeedAndStatsConsistency:
    def test_multi_seed_route_generation_independence(self, tmp_path):
        """Seed 42 uses canonical scenario_normal while distinct seeds generate independent flows."""
        from scenarios.generate_scenarios import (
            count_scenario_demand,
            ensure_scenario_route_file,
        )

        canon = ensure_scenario_route_file("normal", seed=42)
        assert canon.endswith(os.path.join("5x3", "scenario_normal.rou.xml"))
        c42, r42 = count_scenario_demand(canon, sim_max_time=3600.0)
        assert c42 > 7000 and r42 > 7000.0

        v101 = ensure_scenario_route_file("normal", seed=101, base_dir=str(tmp_path))
        v202 = ensure_scenario_route_file("normal", seed=202, base_dir=str(tmp_path))
        c101, _ = count_scenario_demand(v101, sim_max_time=3600.0)
        c202, _ = count_scenario_demand(v202, sim_max_time=3600.0)
        assert os.path.exists(v101) and os.path.exists(v202)
        assert c101 > 7000 and c202 > 7000

    @pytest.mark.parametrize("subdir,train_log_rel", [
        ("3x3", os.path.join("3x3", "training_log.csv")),
        ("5x3_transfer", os.path.join("5x3_finetuned", "training_log.csv")),
    ])
    def test_phase3_outputs_and_figures_consistency(self, subdir: str, train_log_rel: str):
        """Regression: verify canonical benchmark metrics, summary, training_log, stats, and 8 clean figures."""
        import json

        res_dir = os.path.join(PROJECT_ROOT, "results", subdir)
        raw_path = os.path.join(res_dir, "raw_benchmark_metrics.csv")
        assert os.path.exists(raw_path), f"{raw_path} not found."
        df_raw = pd.read_csv(raw_path)
        n_algos = df_raw["algorithm"].nunique()
        assert len(df_raw) == n_algos * 10
        assert set(df_raw["signal_mode"].astype(str)) == {"symmetric_4phase"}
        assert set(df_raw["scenario"].astype(str)) == {"normal", "peak"}
        assert (df_raw["phase_switch_count"] > 0).all()
        assert ((df_raw["effective_green_ratio"] > 0.5) & (df_raw["effective_green_ratio"] < 1.0)).all()
        assert (df_raw["pending_vehicles_end"] >= 0).all()
        assert (df_raw["mean_depart_delay_s"] >= 0.0).all()
        assert (df_raw["system_avg_wait_s"] >= 0.0).all()

        summary_csv = pd.read_csv(os.path.join(res_dir, "benchmark_summary.csv"))
        assert len(summary_csv) == n_algos * 2
        assert "signal_mode" in summary_csv.columns

        train_log_path = os.path.join(PROJECT_ROOT, "results", train_log_rel)
        assert os.path.exists(train_log_path), f"results/{train_log_rel} not found."
        df_train = pd.read_csv(train_log_path)
        assert len(df_train) > 0, f"{train_log_rel} is empty"

        stats_path = os.path.join(res_dir, "statistical_tests.json")
        assert os.path.exists(stats_path), f"{stats_path} not found."
        with open(stats_path, "r", encoding="utf-8") as f:
            stats_data = json.load(f)
        assert isinstance(stats_data, dict) and len(stats_data) > 0

        fig_dir = os.path.join(res_dir, "figures")
        if os.path.isdir(fig_dir):
            pngs = sorted(f for f in os.listdir(fig_dir) if f.endswith(".png"))
            if pngs:
                assert len(pngs) == 5, f"[{subdir}] Expected 5 core figures, found {len(pngs)}: {pngs}"
                for idx in range(1, 6):
                    assert any(f.startswith(f"fig{idx}_") for f in pngs), f"[{subdir}] Missing fig{idx}_*.png"
            else:
                pytest.skip(f"[{subdir}] Awaiting regenerated 5 core figures from GitHub Actions benchmark.")
        else:
            pytest.skip(f"[{subdir}] Figures directory missing; awaiting GitHub Actions benchmark.")

    @pytest.mark.parametrize("subdir", ["3x3", "5x3_transfer"])
    def test_system_wait_and_non_degeneracy_invariants(self, subdir: str):
        """Verify system_avg_wait_s, in_network_avg_wait_s, pending_vehicles_end, and non-degeneracy."""
        raw_path = os.path.join(PROJECT_ROOT, "results", subdir, "raw_benchmark_metrics.csv")
        assert os.path.exists(raw_path), f"{raw_path} not found."
        df_raw = pd.read_csv(raw_path)
        for col in ("system_avg_wait_s", "in_network_avg_wait_s", "pending_vehicles_end"):
            assert col in df_raw.columns, f"[{subdir}] Missing required column: {col}"
            assert not df_raw[col].isna().any(), f"[{subdir}] NaN in {col}"
            assert (df_raw[col] >= 0.0).all(), f"[{subdir}] Negative values in {col}"

        # Non-degeneracy: no controller stuck at <=10 switches or thrashing at >=200 switches
        assert (df_raw["phase_switch_count"] > 10).all(), (
            f"[{subdir}] Degenerate low switch count detected: min={df_raw['phase_switch_count'].min()}"
        )
        assert (df_raw["phase_switch_count"] < 200).all(), (
            f"[{subdir}] Degenerate switch thrashing detected: max={df_raw['phase_switch_count'].max()}"
        )

        # If phase starvation telemetry is recorded, verify no phase is starved
        for col in [c for c in df_raw.columns if c.startswith(("max_red_time_", "starved_"))]:
            assert (df_raw[col] >= 0.0).all()


class TestSignalModeSelectionOutputs3x3:
    def test_fixed_time_mode_selection_files_integrity(self):
        """Verify results/3x3/fixed_time_mode_selection* and best_signal_mode.json invariants."""
        import json

        res_3x3 = os.path.join(PROJECT_ROOT, "results", "3x3")
        raw_path = os.path.join(res_3x3, "fixed_time_mode_selection.csv")
        summary_csv_path = os.path.join(res_3x3, "fixed_time_mode_selection_summary.csv")
        best_json_path = os.path.join(res_3x3, "best_signal_mode.json")
        report_md_path = os.path.join(res_3x3, "signal_mode_selection_report.md")

        for p in (raw_path, summary_csv_path, best_json_path, report_md_path):
            assert os.path.exists(p), f"Missing {p}"

        df_raw = pd.read_csv(raw_path)
        assert len(df_raw) == 20, f"Expected 20 rows, got {len(df_raw)}"
        assert not df_raw.isna().any().any(), "Found NaN values in fixed_time_mode_selection.csv"
        assert (df_raw["collisions"] == 0).all(), "Found non-zero collisions"
        assert (df_raw["teleports"] == 0).all(), "Found non-zero teleports"
        assert set(df_raw["scenario"]) == {"normal", "peak"}
        assert set(df_raw["signal_mode"]) == {"split_4phase", "symmetric_4phase"}

        df_summary = pd.read_csv(summary_csv_path)
        assert len(df_summary) == 4, f"Expected 4 summary rows, got {len(df_summary)}"

        with open(best_json_path, "r", encoding="utf-8") as f:
            best = json.load(f)
        assert best["best_signal_mode"] == "symmetric"
        assert best["best_program_id"] == "symmetric_4phase"
        assert best["num_paired_runs"] == 10


class TestSignalModeSelectionAndShardMerge:
    def test_select_best_signal_mode_picks_lower_wait(self):
        """Verify select_best_signal_mode picks mode with significantly lower system_avg_wait_s."""
        from analysis.select_best_signal_mode import select_best_signal_mode

        rows = []
        for sc in ("normal", "peak"):
            for seed in (42, 101, 202, 303, 404):
                rows.append({
                    "algorithm": "Fixed-Time",
                    "signal_mode": "split_4phase",
                    "scenario": sc,
                    "seed": seed,
                    "system_avg_wait_s": 85.0 + (seed % 7),
                    "avg_delay_s": 90.0,
                    "throughput_veh_h": 5500.0,
                    "completion_rate_pct": 92.0,
                })
                rows.append({
                    "algorithm": "Fixed-Time",
                    "signal_mode": "symmetric_4phase",
                    "scenario": sc,
                    "seed": seed,
                    "system_avg_wait_s": 42.0 + (seed % 5),
                    "avg_delay_s": 48.0,
                    "throughput_veh_h": 5950.0,
                    "completion_rate_pct": 98.5,
                })
        res = select_best_signal_mode(pd.DataFrame(rows))
        assert res["best_signal_mode"] == "symmetric"
        assert res["best_program_id"] == "symmetric_4phase"
        assert res["num_paired_runs"] == 10

    def test_merge_benchmark_shards(self, tmp_path):
        """Verify merge_benchmark_shards deduplicates and computes summary CSV."""
        from cloud.merge_benchmark_shards import merge_benchmark_shards
        from experiments.run_benchmark import SUMMARY_METRIC_COLS

        def _row(algo: str, seed: int, wait: float) -> dict:
            base = {c: 0.0 for c in SUMMARY_METRIC_COLS}
            base.update({
                "topology": "3x3",
                "transfer_mode": "native",
                "algorithm": algo,
                "signal_mode": "split_4phase",
                "scenario": "normal",
                "seed": seed,
                "system_avg_wait_s": wait,
            })
            return base

        s0 = tmp_path / "shard_0.csv"
        s1 = tmp_path / "shard_1.csv"
        pd.DataFrame([_row("Fixed-Time", 42, 50.0), _row("Fixed-Time", 101, 52.0)]).to_csv(s0, index=False)
        pd.DataFrame([_row("Max-Pressure", 42, 30.0), _row("Max-Pressure", 101, 32.0)]).to_csv(s1, index=False)
        # Sidecar files emitted by run_benchmark.py must be ignored even when matched by shard_*.csv
        pd.DataFrame([{"signal_mode": "split_4phase", "runs": 2}]).to_csv(tmp_path / "shard_0_summary.csv", index=False)
        pd.DataFrame([{"step_time": 60.0, "total_queue_veh": 10}]).to_csv(tmp_path / "shard_0_peak_dynamics.csv", index=False)

        out_raw = tmp_path / "merged_raw.csv"
        out_sum = tmp_path / "merged_summary.csv"
        merged = merge_benchmark_shards([str(tmp_path / "shard_*.csv")], str(out_raw), str(out_sum))
        assert len(merged) == 4
        assert out_sum.exists()
        sum_df = pd.read_csv(out_sum)
        assert len(sum_df) == 2

    def test_signal_timing_columns_registered_and_exported(self, tmp_path):
        """Verify 4 core metric groups (incl. signal timing) are wired in benchmark & stats exporter."""
        from analysis.export_tables_and_stats import (
            METRICS_TO_TEST,
            generate_latex_table,
            generate_markdown_summary_table,
            perform_statistical_tests,
        )
        from cloud.merge_benchmark_shards import SUMMARY_METRIC_COLS
        from experiments.run_benchmark import RAW_FIELDNAMES

        timing_cols = [
            "mean_green_p0_s",
            "mean_green_p1_s",
            "mean_green_p2_s",
            "mean_green_p3_s",
            "mean_cycle_s",
            "phase_switch_count",
            "effective_green_ratio",
        ]
        for col in timing_cols:
            assert col in RAW_FIELDNAMES
            assert col in SUMMARY_METRIC_COLS
            assert col in METRICS_TO_TEST

        rows = []
        for algo, base_wait in [("Fixed-Time", 45.0), ("Max-Pressure", 40.0), ("Q-Learning", 48.0), ("DQN", 42.0)]:
            for scen in ("normal", "peak"):
                for seed in (42, 101, 202):
                    rows.append({
                        "algorithm": algo,
                        "signal_mode": "symmetric_4phase",
                        "scenario": scen,
                        "seed": seed,
                        "system_avg_wait_s": base_wait + (seed % 5),
                        "avg_waiting_time_s": base_wait * 0.9 + (seed % 3),
                        "avg_delay_s": base_wait * 1.1 + (seed % 4),
                        "mean_queue_veh": 10.0 + (seed % 3),
                        "mean_queue_m": 45.0 + (seed % 5),
                        "mean_queue_pcu": 6.5 + (seed % 2),
                        "throughput_veh_h": 5800.0 + (seed % 7) * 10,
                        "completion_rate_pct": 95.0,
                        "mean_green_p0_s": 25.0 + (seed % 3),
                        "mean_green_p1_s": 18.0,
                        "mean_green_p2_s": 20.0,
                        "mean_green_p3_s": 16.0,
                        "mean_cycle_s": 91.0 + (seed % 3),
                        "phase_switch_count": 140.0 + (seed % 4),
                        "effective_green_ratio": 0.88,
                    })
        raw_df = pd.DataFrame(rows)
        stats_out = perform_statistical_tests(raw_df)
        assert "mean_cycle_s" in stats_out["anova_by_mode_scenario"]["symmetric_4phase"]["normal"]
        assert "wilcoxon_p_value" in stats_out["paired_ttest_vs_fixed_time"]["symmetric_4phase"]["normal"]["Max-Pressure"]["system_avg_wait_s"]

        from cloud.merge_benchmark_shards import _aggregate_summary_df
        sum_df = _aggregate_summary_df(raw_df, ["signal_mode", "scenario", "algorithm"], METRICS_TO_TEST, {})
        md_txt = generate_markdown_summary_table(sum_df, stats_out, raw_df=raw_df, topology="3x3")
        tex_txt = generate_latex_table(sum_df, stats_out, topology="3x3", total_runs=len(raw_df))
        assert "Bang 1: Hieu nang giao thong" in md_txt
        assert "Bang 2: Dac trung thoi gian tin hieu den thuc te" in md_txt
        assert "tab:perf_3x3" in tex_txt
        assert "tab:timing_3x3" in tex_txt


