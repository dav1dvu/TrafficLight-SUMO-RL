"""Tests for Fundamental Diagram (k - v - q) Telemetry and Model Fitting."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.fundamental_diagram import (
    analyze_fundamental_diagram,
    fit_greenshields,
    fit_triangular_mfd,
)
from controllers.fixed_time import FixedTimeController
from env.sumo_env import SumoIntersectionEnv


def test_fd_telemetry_edie_identity_in_sumo_env():
    """Verify SumoIntersectionEnv(collect_fd_series=True) records 60s windows satisfying q_edie == k * v."""
    env = SumoIntersectionEnv(
        topology="3x3",
        use_gui=False,
        use_libsumo=True,
        sim_max_time=180,
        seed=42,
        signal_mode="split",
        collect_fd_series=True,
        fd_window_s=60,
        fd_warmup_s=60,
    )
    ctrl = FixedTimeController(topology="3x3", signal_mode="split", traffic_regime="normal")
    try:
        obs, info = env.reset(seed=42)
        ctrl.reset()
        done = False
        while not done:
            action = ctrl.act(obs, info)
            obs, _r, term, trunc, info = env.step(action)
            done = term or trunc
        records = env.get_fd_records()
    finally:
        env.close()

    assert len(records) == 2  # [60..120], [120..180]
    for rec in records:
        assert rec["topology"] == "3x3"
        assert rec["k_veh_km"] > 0.0
        assert rec["k_pcu_km"] > 0.0
        assert rec["v_kmh"] > 0.0
        assert np.isclose(rec["q_edie_veh_h"], rec["k_veh_km"] * rec["v_kmh"], rtol=1e-2, atol=0.5)
        assert np.isclose(rec["q_edie_pcu_h"], rec["k_pcu_km"] * rec["v_pcu_kmh"], rtol=1e-2, atol=0.5)


def test_greenshields_and_triangular_mfd_fitting():
    """Verify Greenshields & Triangular MFD parameter recovery on synthetic traffic stream data."""
    k = np.linspace(5.0, 110.0, 10)
    vf_true, kj_true = 50.0, 120.0
    v = vf_true * (1.0 - k / kj_true)
    q = vf_true * k * (1.0 - k / kj_true)

    gs = fit_greenshields(k, v, q)
    assert np.isclose(gs["v_f_kmh"], vf_true, atol=0.5)
    assert np.isclose(gs["k_j_pcu_km"], kj_true, atol=1.0)
    assert np.isclose(gs["q_max_pcu_h"], 0.25 * vf_true * kj_true, atol=25.0)
    assert gs["r2_greenshields"] > 0.99

    tri = fit_triangular_mfd(k, q)
    assert tri["tri_q_max_pcu_h"] > 0.0
    assert tri["r2_triangular"] > 0.85

    df = pd.DataFrame({
        "topology": ["3x3"] * len(k) + ["5x3"] * len(k),
        "algo": ["Fixed-Time"] * (2 * len(k)),
        "demand_veh_h": list((k * 100).astype(int)) * 2,
        "k_pcu_km": np.concatenate([k, k * 1.1]),
        "v_kmh": np.concatenate([v, v * 0.95]),
        "q_pcu_h": np.concatenate([q, q * 1.3]),
        "q_veh_h": np.concatenate([q / 0.525, (q * 1.3) / 0.525]),
    })
    summary = analyze_fundamental_diagram(df)
    assert len(summary) == 2
    assert set(summary["topology"]) == {"3x3", "5x3"}
