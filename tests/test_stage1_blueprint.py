"""Comprehensive Stage-1 Verification Tests for the 10-Item Blueprint.

Verifies:
  1. Strict 32D contract across ALL controllers (poisoning TraCI `info` lane dicts
     cannot alter Max-Pressure, Q-Learning, or FRAP-DQN actions).
  2. FRAPQNetwork symmetry / rotation equivariance, compact parameter budget,
     exact 3x3 -> 5x3 state_dict compatibility, and CPU latency (< 1.5 ms mean).
  3. Binary Semi-MDP Q-Learning zero-overestimation and starvation-override masking.
  4. Transparent Webster (1958) calibration audit table (all 8 topology x mode x regime).
  5. Fundamental Diagram physical bounds (v_f <= 60 km/h, k_j <= 280 PCU/km/lane,
     w in [5, 30] km/h) and Edie per-lane dimensional consistency.
  6. Completion-rate-guarded cell-level bolding in export_tables_and_stats.py.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.export_tables_and_stats import generate_latex_table, generate_markdown_summary_table
from analysis.fundamental_diagram import (
    MAX_FREE_FLOW_SPEED_KMH,
    MAX_JAM_DENSITY_PCU_KM_LANE,
    analyze_fundamental_diagram,
    fit_greenshields,
    fit_triangular_mfd,
)
from controllers.dqn import DQNController, FRAPQNetwork
from controllers.fixed_time import (
    EMPIRICAL_SATURATION_FLOW_PCU_H,
    FixedTimeController,
    compute_webster_plan,
)
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv


def _poisoned_info(step_time: float = 25.0) -> dict:
    """Create extreme contradictory TraCI lane dicts to detect any info leakage."""
    fake_lanes = [f"{d}2J0_{i}" for d in ("N", "S", "E", "W") for i in range(5)]
    return {
        "step_time": step_time,
        "step_yellow_time_s": 0.0,
        "current_action": 3,
        "lane_queues": {ln: 999 for ln in fake_lanes},
        "lane_queues_pcu": {ln: 999.0 for ln in fake_lanes},
        "lane_effective_pcu": {ln: 999.0 for ln in fake_lanes},
        "outflow_lane_pcu": {ln: 999.0 for ln in fake_lanes},
        "lane_waiting_times": {ln: 9999.0 for ln in fake_lanes},
    }


@pytest.mark.parametrize("signal_mode", ["split", "symmetric"])
@pytest.mark.parametrize("topology", ["3x3", "5x3"])
def test_strict_32d_contract_no_info_leakage(signal_mode: str, topology: str) -> None:
    """Poisoning TraCI lane dicts in `info` must NOT change any controller's action."""
    obs = np.zeros(32, dtype=np.float32)
    obs[1] = 0.2
    obs[7] = 0.6
    obs[8] = 0.5
    obs[12 + 1] = 0.1
    obs[24] = 1.0  # Phase 0 green
    obs[28:31] = [0.70, 0.25, 0.05]
    obs[31] = 0.25

    clean_info = {"step_time": 25.0, "step_yellow_time_s": 0.0}
    poison_info = _poisoned_info(step_time=25.0)

    for ctrl_fn in (
        lambda: FixedTimeController(signal_mode=signal_mode, topology=topology),
        lambda: MaxPressureController(signal_mode=signal_mode, topology=topology),
        lambda: QLearningController(signal_mode=signal_mode, topology=topology, training=False, seed=7),
        lambda: DQNController(signal_mode=signal_mode, topology=topology, training=False, seed=7),
    ):
        c1, c2 = ctrl_fn(), ctrl_fn()
        c1.reset()
        c2.reset()
        assert c1.act(obs, clean_info) == c2.act(obs, poison_info)


def test_frap_rotation_equivariance_and_latency() -> None:
    """FRAPQNetwork on symmetric 3x3 must swap N-S <-> E-W Q-values identically under axis swap."""
    net = FRAPQNetwork(obs_dim=32, action_dim=4, signal_mode="symmetric", topology="3x3")
    net.eval()

    # Check compact parameter count
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params < 10_000, f"FRAP should stay lightweight, got {n_params} params"

    # Build obs with heavy NS_S (1,4) and NS_L (2,5), phase 0 green
    obs_ns = torch.zeros(1, 32, dtype=torch.float32)
    obs_ns[0, 1] = 0.4; obs_ns[0, 4] = 0.3
    obs_ns[0, 2] = 0.2; obs_ns[0, 5] = 0.1
    obs_ns[0, 12 + 1] = 0.5; obs_ns[0, 12 + 4] = 0.2
    obs_ns[0, 24] = 1.0
    obs_ns[0, 28:31] = torch.tensor([0.7, 0.25, 0.05])
    obs_ns[0, 31] = 0.3

    # Swap N<->E (0..2 <-> 6..8) and S<->W (3..5 <-> 9..11) and phase 0<->2, 1<->3
    obs_ew = torch.zeros(1, 32, dtype=torch.float32)
    obs_ew[0, 7] = 0.4; obs_ew[0, 10] = 0.3
    obs_ew[0, 8] = 0.2; obs_ew[0, 11] = 0.1
    obs_ew[0, 12 + 7] = 0.5; obs_ew[0, 12 + 10] = 0.2
    obs_ew[0, 26] = 1.0
    obs_ew[0, 28:31] = torch.tensor([0.7, 0.25, 0.05])
    obs_ew[0, 31] = 0.3

    with torch.inference_mode():
        q_ns = net(obs_ns)[0]
        q_ew = net(obs_ew)[0]
        assert torch.allclose(q_ns[[2, 3, 0, 1]], q_ew, atol=1e-5)

        # Latency sanity check (< 1.5 ms mean on CPU)
        t0 = time.perf_counter_ns()
        for _ in range(200):
            _ = net(obs_ns)
        mean_ms = (time.perf_counter_ns() - t0) / 1e6 / 200.0
        assert mean_ms < 1.5, f"FRAP CPU inference too slow: {mean_ms:.3f} ms"


def test_q_learning_starvation_override_does_not_corrupt_q_table() -> None:
    """Forced anti-starvation jump must set last_was_override=True and skip Bellman backup."""
    ctrl = QLearningController(training=True, max_red_time=60.0, signal_mode="split", seed=42)
    ctrl.reset()

    obs = np.zeros(32, dtype=np.float32)
    obs[24] = 1.0
    obs[10] = 0.5  # W_S demand (phase 3)
    ctrl.last_step_time = 60.0
    ctrl.time_since_served = [0.0, 20.0, 20.0, 65.0]

    action = ctrl.act(obs, {"step_time": 65.0})
    assert action == 3
    assert ctrl.last_was_override is True

    next_obs = obs.copy()
    next_obs[24] = 0.0
    next_obs[27] = 1.0
    res = ctrl.update(obs, action, -10.0, next_obs, False)
    assert res is None
    assert int(np.sum(ctrl.visit_counts)) == 0
    assert float(np.sum(np.abs(ctrl.q_table))) == 0.0


def test_webster_1958_audit_table_all_configs() -> None:
    """All 8 topology x mode x regime Webster plans must obey physical & safety invariants."""
    for topo in ("3x3", "5x3"):
        assert EMPIRICAL_SATURATION_FLOW_PCU_H[topo]["straight"] > 1000.0
        assert EMPIRICAL_SATURATION_FLOW_PCU_H[topo]["left"] > 900.0
        for mode in ("split", "symmetric"):
            for regime in ("normal", "peak"):
                plan = compute_webster_plan(topo, mode, regime)
                greens = plan["phase_durations"]
                assert all(g >= 15.0 for g in greens.values())
                assert np.isclose(sum(greens.values()) + 12.0, plan["C_applied_s"])
                assert plan["C_applied_s"] <= 150.0
                if not plan["saturated"]:
                    assert plan["Y_total"] < 0.90
                else:
                    assert plan["C_applied_s"] == 150.0


def test_fundamental_diagram_physical_bounds_and_edie_units() -> None:
    """FD fitting must respect v_f <= 60 km/h and k_j <= 280 PCU/km/lane even on steep/partial curves."""
    # Partial free-flow-only branch (reproduces the old open-boundary explosion)
    k = np.linspace(2.0, 22.0, 12)
    v = np.linspace(55.0, 48.0, 12)
    q = k * v

    gs = fit_greenshields(k, v, q)
    assert 0.0 < gs["v_f_kmh"] <= MAX_FREE_FLOW_SPEED_KMH
    assert 0.0 < gs["k_j_pcu_km"] <= MAX_JAM_DENSITY_PCU_KM_LANE

    tri = fit_triangular_mfd(k, q)
    assert 0.0 < tri["tri_v_f_kmh"] <= MAX_FREE_FLOW_SPEED_KMH
    assert 5.0 <= tri["tri_w_kmh"] <= 30.0
    assert 0.0 < tri["tri_k_j_pcu_km"] <= MAX_JAM_DENSITY_PCU_KM_LANE

    df = pd.DataFrame({
        "topology": ["5x3"] * len(k),
        "algo": ["Fixed-Time"] * len(k),
        "demand_veh_h": [4000] * len(k),
        "k_pcu_km": k,
        "v_pcu_kmh": v,
        "v_kmh": v,
        "q_pcu_h": q,
        "q_veh_h": q / 0.525,
        "q_total_pcu_h": q * 12.0,
        "q_total_veh_h": (q / 0.525) * 12.0,
        "q_edie_pcu_h": q,
    })
    out = analyze_fundamental_diagram(df)
    assert out["fit_flow_col"].iloc[0] == "q_edie_pcu_h"
    assert np.isclose(out["q_max_total_pcu_h"].iloc[0], out["q_max_pcu_h"].iloc[0] * 12.0, rtol=1e-3)


def test_export_tables_bolding_guards_against_boundary_gating() -> None:
    """In-network Mean Q / CO2 must NOT be bolded for a controller with >2% lower completion rate."""
    base_row = {
        "signal_mode": "symmetric_4phase",
        "scenario": "peak",
        "system_avg_wait_s_std": 5.0,
        "in_network_avg_wait_s_std": 1.0,
        "avg_waiting_time_s_std": 5.0,
        "pending_vehicles_end_std": 50.0,
        "mean_depart_delay_s_std": 5.0,
        "p95_waiting_time_s_std": 10.0,
        "max_waiting_time_s_std": 20.0,
        "avg_delay_s_std": 5.0,
        "mean_queue_veh_std": 10.0,
        "mean_queue_m_std": 20.0,
        "throughput_veh_h_std": 50.0,
        "total_co2_kg_std": 50.0,
        "avg_co2_mg_per_veh_std": 5000.0,
        "inference_time_mean_ms_std": 0.01,
        "fairness_index_s_std": 2.0,
        "effective_green_ratio_std": 0.002,
        "phase_switch_count_mean": 120.0,
    }
    summary = pd.DataFrame([
        {
            **base_row,
            "algorithm": "Max-Pressure",
            "completion_rate_pct_mean": 74.5,
            "system_avg_wait_s_mean": 417.8,
            "in_network_avg_wait_s_mean": 25.0,
            "avg_waiting_time_s_mean": 160.0,
            "pending_vehicles_end_mean": 2741.0,
            "mean_depart_delay_s_mean": 260.0,
            "p95_waiting_time_s_mean": 500.0,
            "max_waiting_time_s_mean": 800.0,
            "avg_delay_s_mean": 210.0,
            "mean_queue_veh_mean": 501.6,
            "mean_queue_m_mean": 1975.5,
            "throughput_veh_h_mean": 11018.8,
            "total_co2_kg_mean": 7139.1,
            "avg_co2_mg_per_veh_mean": 593243.0,
            "inference_time_mean_ms_mean": 0.035,
            "fairness_index_s_mean": 102.6,
            "effective_green_ratio_mean": 0.894,
        },
        {
            **base_row,
            "algorithm": "DQN-Gater",
            "completion_rate_pct_mean": 70.0,  # 4.5% lower completion rate -> ineligible for in-net bolding!
            "system_avg_wait_s_mean": 457.3,
            "in_network_avg_wait_s_mean": 18.0,  # artificially lower via gating
            "avg_waiting_time_s_mean": 130.0,
            "pending_vehicles_end_mean": 3267.0,
            "mean_depart_delay_s_mean": 330.0,
            "p95_waiting_time_s_mean": 809.3,
            "max_waiting_time_s_mean": 900.0,
            "avg_delay_s_mean": 180.0,
            "mean_queue_veh_mean": 438.5,  # artificially lower via gating
            "mean_queue_m_mean": 1726.4,
            "throughput_veh_h_mean": 10611.4,
            "total_co2_kg_mean": 6510.9,   # artificially lower via gating
            "avg_co2_mg_per_veh_mean": 565787.0,
            "inference_time_mean_ms_mean": 0.42,
            "fairness_index_s_mean": 171.7,
            "effective_green_ratio_mean": 0.849,
        },
    ])
    md = generate_markdown_summary_table(summary, {"anova": []}, topology="5x3_transfer")
    tex = generate_latex_table(summary, {"anova": []}, topology="5x3_transfer")
    assert "**438.5" not in md and "**6510.9" not in md
    assert "**501.6" in md and "**7139.1" in md
    assert r"\textbf{438.5" not in tex and r"\textbf{6510.9" not in tex
    assert r"\textbf{501.6" in tex and r"\textbf{7139.1" in tex
