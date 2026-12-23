"""Statistical Hypothesis Testing & Table Exporter for 5x3 RTOR SUMO Benchmark.

Applies rigorous statistical testing and academic table formatting:
  1. One-way ANOVA (F-statistic & p-value across all 4 controllers per scenario).
  2. Paired Student t-tests (matched by random seeds) vs Fixed-Time baseline.
  3. Paired Student t-tests comparing DQN vs Q-Learning on inference_time_mean_ms and avg_waiting_time_s.
  4. 95% Confidence Intervals (Student-t df=4) and Cohen's d effect sizes.
  5. Exports:
     - results/statistical_tests.json
     - results/statistical_test_report.md
     - results/summary_table.md
     - results/summary_table.tex
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

SCENARIOS = ["normal", "peak"]
SIGNAL_MODES = ["split_4phase", "symmetric_4phase"]
ALGOS = [
    "Fixed-Time",
    "Max-Pressure",
    "Q-Learning",
    "Q-Learning (Zero-Shot)",
    "Q-Learning (Fine-Tuned)",
    "DQN",
    "DQN (Zero-Shot)",
    "DQN (Fine-Tuned)",
]

SIGNAL_MODE_DISPLAY = {
    "split_4phase": "Split 4-Phase",
    "symmetric_4phase": "Symmetric 4-Phase",
}

SIGNAL_MODE_SHORT = {
    "split_4phase": "Split",
    "symmetric_4phase": "Symm",
}

SCENARIO_DISPLAY = {
    "normal": "S1 Normal",
    "peak": "S2 Peak",
}

SCENARIO_SHORT = {
    "normal": "S1",
    "peak": "S2",
}

METRICS_TO_TEST = [
    "system_avg_wait_s",
    "avg_waiting_time_s",
    "in_network_avg_wait_s",
    "pending_vehicles_end",
    "mean_depart_delay_s",
    "avg_delay_s",
    "mean_queue_veh",
    "mean_queue_m",
    "mean_queue_pcu",
    "max_waiting_time_s",
    "p95_waiting_time_s",
    "throughput_veh_h",
    "total_co2_kg",
    "avg_co2_mg_per_veh",
    "inference_time_mean_ms",
    "fairness_index_s",
    "phase_switch_count",
    "effective_green_ratio",
]

HIGHER_IS_BETTER = {"throughput_veh_h", "effective_green_ratio"}


def compute_cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Calculate Cohen's d effect size between two groups."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_sd = math.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_sd < 1e-9:
        return 0.0
    return (float(np.mean(group1)) - float(np.mean(group2))) / pooled_sd


def _paired_ttest_pair(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    higher_is_better: bool,
) -> dict[str, Any]:
    """Compute paired t-test, Cohen's d, and improvement percentage (vals_a vs vals_b baseline)."""
    diff_vals = vals_a - vals_b
    mean_a = float(np.mean(vals_a))
    mean_b = float(np.mean(vals_b))

    delta_pct = ((mean_a - mean_b) / max(abs(mean_b), 1e-6)) * 100.0
    if higher_is_better:
        pct_change = delta_pct
    else:
        pct_change = -delta_pct

    diff_std = float(np.std(diff_vals, ddof=1)) if len(diff_vals) > 1 else 0.0
    if diff_std < 1e-9:
        return {
            "t_stat": None,
            "p_value": None,
            "p_value_scientific": "N/A (const)",
            "cohens_d": None,
            "improvement_pct": round(float(pct_change), 2),
            "delta_pct": round(float(delta_pct), 2),
            "significant_005": False,
            "significant_001": False,
            "is_deterministic": True,
        }

    t_stat, p_val = stats.ttest_rel(vals_a, vals_b)
    d = compute_cohens_d(vals_a, vals_b)
    return {
        "t_stat": round(float(t_stat), 4),
        "p_value": float(p_val),
        "p_value_scientific": f"{p_val:.4e}",
        "cohens_d": round(float(d), 3),
        "improvement_pct": round(float(pct_change), 2),
        "delta_pct": round(float(delta_pct), 2),
        "significant_005": bool(p_val < 0.05),
        "significant_001": bool(p_val < 0.001),
        "is_deterministic": False,
    }


def _resolve_signal_modes(df: pd.DataFrame) -> list[str]:
    """Return ordered list of signal modes present in DataFrame without mixing modes."""
    if "signal_mode" not in df.columns:
        return ["default"]
    present = set(df["signal_mode"].astype(str))
    ordered = [m for m in SIGNAL_MODES if m in present]
    extras = sorted(m for m in present if m not in SIGNAL_MODES)
    return ordered + extras


def _filter_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Filter DataFrame to a single signal mode."""
    if "signal_mode" not in df.columns or mode == "default":
        return df
    return df[df["signal_mode"] == mode]


def _resolve_algos(df: pd.DataFrame) -> list[str]:
    """Return ordered list of algorithms present in DataFrame."""
    if "algorithm" not in df.columns:
        return ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    present = set(df["algorithm"].astype(str))
    ordered = [a for a in ALGOS if a in present]
    extras = sorted(a for a in present if a not in ALGOS)
    return ordered + extras


def perform_statistical_tests(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Execute ANOVA, Paired Student t-tests, and 95% CIs per (signal_mode, scenario)."""
    active_modes = _resolve_signal_modes(raw_df)
    active_algos = _resolve_algos(raw_df)
    test_results: dict[str, Any] = {
        "signal_modes": active_modes,
        "algorithms": active_algos,
        "anova_by_mode_scenario": {},
        "paired_ttest_vs_fixed_time": {},
        "paired_ttest_dqn_vs_q_learning": {},
        "confidence_intervals_95": {},
    }

    rl_compare_metrics = [
        "inference_time_mean_ms",
        "system_avg_wait_s",
        "in_network_avg_wait_s",
        "avg_waiting_time_s",
    ]

    for mode in active_modes:
        mode_df = _filter_mode(raw_df, mode)
        test_results["anova_by_mode_scenario"][mode] = {}
        test_results["paired_ttest_vs_fixed_time"][mode] = {}
        test_results["paired_ttest_dqn_vs_q_learning"][mode] = {}
        test_results["confidence_intervals_95"][mode] = {}

        # 1. One-way ANOVA per (signal_mode, scenario) across active algorithms
        for sc in SCENARIOS:
            sc_df = mode_df[mode_df["scenario"] == sc]
            test_results["anova_by_mode_scenario"][mode][sc] = {}

            for m in METRICS_TO_TEST:
                if m not in sc_df.columns:
                    continue
                groups = [sc_df[sc_df["algorithm"] == a][m].values for a in active_algos]
                groups = [g for g in groups if len(g) > 0]
                if len(groups) < 2:
                    continue
                is_deterministic = all(float(np.std(g)) < 1e-9 for g in groups)
                if is_deterministic:
                    test_results["anova_by_mode_scenario"][mode][sc][m] = {
                        "f_stat": None,
                        "p_value": None,
                        "p_value_scientific": "N/A (0 var)",
                        "significant_005": False,
                        "significant_001": False,
                        "is_deterministic": True,
                    }
                    continue

                f_stat, p_val = stats.f_oneway(*groups)
                test_results["anova_by_mode_scenario"][mode][sc][m] = {
                    "f_stat": round(float(f_stat), 4),
                    "p_value": float(p_val),
                    "p_value_scientific": f"{p_val:.4e}",
                    "significant_005": bool(p_val < 0.05),
                    "significant_001": bool(p_val < 0.001),
                    "is_deterministic": False,
                }

        # 2. Paired Student t-test vs Fixed-Time baseline (within same signal_mode & scenario)
        for sc in SCENARIOS:
            sc_df = mode_df[mode_df["scenario"] == sc]
            ft_data = sc_df[sc_df["algorithm"] == "Fixed-Time"].sort_values("seed")
            test_results["paired_ttest_vs_fixed_time"][mode][sc] = {}

            for competitor in [a for a in active_algos if a != "Fixed-Time"]:
                comp_data = sc_df[sc_df["algorithm"] == competitor].sort_values("seed")
                if ft_data.empty or comp_data.empty or len(ft_data) != len(comp_data):
                    continue
                test_results["paired_ttest_vs_fixed_time"][mode][sc][competitor] = {}

                for m in METRICS_TO_TEST:
                    if m not in ft_data.columns or m not in comp_data.columns:
                        continue
                    test_results["paired_ttest_vs_fixed_time"][mode][sc][competitor][m] = _paired_ttest_pair(
                        comp_data[m].values,
                        ft_data[m].values,
                        higher_is_better=(m in HIGHER_IS_BETTER),
                    )

        # 3. Paired Student t-test: DQN vs Q-Learning (when matching variants exist)
        rl_pairs = [
            ("Q-Learning", "DQN"),
            ("Q-Learning (Zero-Shot)", "DQN (Zero-Shot)"),
            ("Q-Learning (Fine-Tuned)", "DQN (Fine-Tuned)"),
        ]
        for sc in SCENARIOS:
            sc_df = mode_df[mode_df["scenario"] == sc]
            for ql_name, dqn_name in rl_pairs:
                ql_data = sc_df[sc_df["algorithm"] == ql_name].sort_values("seed")
                dqn_data = sc_df[sc_df["algorithm"] == dqn_name].sort_values("seed")
                if ql_data.empty or dqn_data.empty or len(ql_data) != len(dqn_data):
                    continue
                test_results["paired_ttest_dqn_vs_q_learning"][mode].setdefault(sc, {})
                for m in rl_compare_metrics:
                    if m not in ql_data.columns or m not in dqn_data.columns:
                        continue
                    test_results["paired_ttest_dqn_vs_q_learning"][mode][sc][m] = _paired_ttest_pair(
                        dqn_data[m].values,
                        ql_data[m].values,
                        higher_is_better=False,
                    )
                break

        # 4. 95% Confidence Intervals
        for sc in SCENARIOS:
            test_results["confidence_intervals_95"][mode][sc] = {}
            sc_df = mode_df[mode_df["scenario"] == sc]
            for algo in active_algos:
                test_results["confidence_intervals_95"][mode][sc][algo] = {}
                sub = sc_df[sc_df["algorithm"] == algo]
                for m in METRICS_TO_TEST:
                    if m not in sub.columns or sub.empty:
                        continue
                    vals = sub[m].values
                    n = len(vals)
                    mean = float(np.mean(vals))
                    std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
                    se = std / math.sqrt(n) if n > 1 else 0.0
                    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 1.96
                    ci_margin = t_crit * se
                    test_results["confidence_intervals_95"][mode][sc][algo][m] = {
                        "mean": round(mean, 4),
                        "std": round(std, 4),
                        "se": round(se, 4),
                        "ci_margin": round(ci_margin, 4),
                        "ci_95_lower": round(mean - ci_margin, 4),
                        "ci_95_upper": round(mean + ci_margin, 4),
                        "ci_display": f"[{mean - ci_margin:.4f}, {mean + ci_margin:.4f}]",
                    }

    return test_results


def _summarize_anova_footnotes(test_results: dict[str, Any]) -> dict[str, Any]:
    """Compute exact dynamic ANOVA summary counts and non-<0.001 exceptions."""
    metric_short = {
        "system_avg_wait_s": "Sys Wait",
        "avg_waiting_time_s": "Wait Time",
        "in_network_avg_wait_s": "In-Net Wait",
        "pending_vehicles_end": "Pending End",
        "mean_depart_delay_s": "Depart Delay",
        "avg_delay_s": "Delay",
        "mean_queue_veh": "Mean Q (veh)",
        "mean_queue_m": "Mean Q (m)",
        "mean_queue_pcu": "Mean Q (PCU)",
        "max_waiting_time_s": "Max Wait",
        "p95_waiting_time_s": "P95 Wait",
        "throughput_veh_h": "Throughput",
        "total_co2_kg": "CO2 (kg)",
        "avg_co2_mg_per_veh": "CO2 (mg/veh)",
        "inference_time_mean_ms": "Inf Time",
        "fairness_index_s": "Fairness",
        "phase_switch_count": "Switches",
        "effective_green_ratio": "Eff Green",
    }
    stochastic_total = 0
    total_all = 0
    sig_001 = 0
    sig_005 = 0
    det_count = 0
    non_001_notes: list[str] = []

    anova_root = test_results.get("anova_by_mode_scenario", {})
    for mode, mode_anova in anova_root.items():
        mode_lbl = SIGNAL_MODE_SHORT.get(mode, mode)
        for sc, sc_lbl in SCENARIO_SHORT.items():
            anova_sc = mode_anova.get(sc, {})
            for m, m_lbl in metric_short.items():
                if m not in anova_sc:
                    continue
                res = anova_sc[m]
                total_all += 1
                if res.get("is_deterministic", False):
                    det_count += 1
                    continue
                stochastic_total += 1
                if res.get("significant_001", False):
                    sig_001 += 1
                if res.get("significant_005", False):
                    sig_005 += 1
                if not res.get("significant_001", False):
                    f_val = res.get("f_stat", 0.0)
                    p_val = res.get("p_value", 1.0)
                    non_001_notes.append(f"{mode_lbl} {sc_lbl} {m_lbl} ($F={f_val:.2f}, p={p_val:.4f}$)")

    return {
        "total_all": total_all,
        "stochastic_total": stochastic_total,
        "det_count": det_count,
        "sig_001": sig_001,
        "sig_005": sig_005,
        "non_001_notes": non_001_notes,
    }


def generate_markdown_summary_table(
    summary_df: pd.DataFrame,
    test_results: dict[str, Any],
    raw_df: pd.DataFrame | None = None,
    topology: str = "5x3",
) -> str:
    """Produce comprehensive Markdown summary table grouped by (signal_mode, scenario) with cell-level bolding."""
    anova_meta = _summarize_anova_footnotes(test_results)
    exc_text = (
        "; cac ngoai le: " + ", ".join(anova_meta["non_001_notes"])
        if anova_meta["non_001_notes"]
        else "; toan bo deu dat $p < 0.001$"
    )
    det_clause = (
        f" (bo qua {anova_meta['det_count']} phep thu bien hang so co phuong sai noi nhom bang 0)"
        if anova_meta["det_count"] > 0
        else ""
    )

    comp_range_txt = "N/A"
    if raw_df is not None and "completion_rate_pct" in raw_df.columns:
        c_min = float(raw_df["completion_rate_pct"].min())
        c_max = float(raw_df["completion_rate_pct"].max())
        comp_range_txt = f"{c_min:.1f}% - {c_max:.1f}%"

    active_modes = _resolve_signal_modes(summary_df)
    n_algos = int(summary_df["algorithm"].nunique()) if "algorithm" in summary_df.columns else 4
    n_modes = max(1, len(active_modes))
    n_scens = int(summary_df["scenario"].nunique()) if "scenario" in summary_df.columns else 2
    total_runs = len(raw_df) if raw_df is not None else n_algos * n_modes * n_scens * 5
    n_seeds = max(1, total_runs // max(1, n_algos * n_modes * n_scens))
    topo_label = "3x3 RTOR" if topology == "3x3" else ("5x3 RTOR TRANSFER" if topology == "5x3_transfer" else "5x3 RTOR")
    topo_math = r"3\times 3" if topology == "3x3" else r"5\times 3"
    algo_unit = "cau hinh" if n_algos > 4 else "thuat toan"

    lines: list[str] = [
        f"# BANG TONG HOP KET QUA THUC NGHIEM {topo_label} MIXED TRAFFIC ({total_runs} LUOT MO PHONG)",
        "",
        "> **Ghi chu & Footnotes**:",
        f"> - Ma tran thuc nghiem: ${n_algos} \\text{{ {algo_unit}}} \\times {n_modes} \\text{{ che do pha}} \\times {n_scens} \\text{{ kich ban}} \\times {n_seeds} \\text{{ seeds }} (42, 101, 202, 303, 404) = {total_runs}$ luot mo phong SUMO ($3,600\\text{{s/luot}}$, nut giao ${topo_math}$ nhanh $400\\text{{m}}$, RTOR `'s'`, `min_green=15s`, doi xe $70\\%$ xe may / $25\\%$ o to / $5\\%$ xe buyt).",
        "> - **Quy tac in dam (Cell-level Bolding)**: In dam gia tri tot nhat theo tung o cua moi `(signal_mode, scenario)`. Doi voi cac chi so bi kiem duyet noi mang (`In-Net Wait`, `Wait Time`, `Delay`, `Mean Q`, `CO2`), chi xet in dam trong nhom thuat toan dat `completion_rate_pct` nam trong nguong 2.0% so voi muc cao nhat cua block (tranh vinh danh thuat toan chan xe ngoai bien).",
        f"> - **ANOVA tong hop**: Tren toan bo {anova_meta['stochastic_total']} phep kiem dinh ANOVA bien ngau nhien{det_clause}, **{anova_meta['sig_001']}/{anova_meta['stochastic_total']}** dat $p < 0.001$ va **{anova_meta['sig_005']}/{anova_meta['stochastic_total']}** dat $p < 0.05${exc_text}.",
        f"> - **Ty le hoan thanh chuyen (3,600s)**: Dat **{comp_range_txt}** so voi tong nhu cau sinh cua tung seed.",
        "",
        "| Signal Mode | Kich Ban | Thuat Toan | Sys Wait (s) | In-Net Wait (s) | Wait Time (s) | Pending End | Depart Delay (s) | P95 Wait (s) | Max Wait (s) | Delay (s) | Mean Q (veh) | Mean Q (m) | Throughput (veh/h) | CO2 (kg) | CO2 (mg/veh) | Inf Time (ms) | Fairness (s) | Eff Green |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    active_modes = _resolve_signal_modes(summary_df)
    for mode in active_modes:
        mode_sub = _filter_mode(summary_df, mode)
        mode_display = SIGNAL_MODE_DISPLAY.get(mode, mode)
        for sc_key, sc_display in SCENARIO_DISPLAY.items():
            sub = mode_sub[mode_sub["scenario"] == sc_key]
            if sub.empty:
                continue

            # Guard against right-censoring / boundary-gating Goodhart artifacts:
            # only consider algorithms within 2.0% of the block's max completion rate
            # when bolding censored in-network wait, delay, queue, and CO2 columns.
            if "completion_rate_pct_mean" in sub.columns:
                max_comp = float(sub["completion_rate_pct_mean"].max())
                eligible_in_net = sub[sub["completion_rate_pct_mean"] >= max_comp - 2.0]
                if eligible_in_net.empty:
                    eligible_in_net = sub
            else:
                eligible_in_net = sub

            best_sys_wait = sub["system_avg_wait_s_mean"].min()
            best_in_net = eligible_in_net["in_network_avg_wait_s_mean"].min()
            best_wait = eligible_in_net["avg_waiting_time_s_mean"].min()
            best_pending = sub["pending_vehicles_end_mean"].min()
            best_depart_delay = sub["mean_depart_delay_s_mean"].min()
            best_p95 = eligible_in_net["p95_waiting_time_s_mean"].min()
            best_max = eligible_in_net["max_waiting_time_s_mean"].min()
            best_delay = eligible_in_net["avg_delay_s_mean"].min()
            best_mq_v = eligible_in_net["mean_queue_veh_mean"].min()
            best_mq_m = eligible_in_net["mean_queue_m_mean"].min()
            best_thru = sub["throughput_veh_h_mean"].max()
            best_co2_kg = eligible_in_net["total_co2_kg_mean"].min()
            best_co2_mg = eligible_in_net["avg_co2_mg_per_veh_mean"].min()
            best_inf = sub["inference_time_mean_ms_mean"].min()
            best_fair = sub["fairness_index_s_mean"].min()
            non_deg = (
                sub[sub["phase_switch_count_mean"] > 0]
                if "phase_switch_count_mean" in sub.columns
                else sub
            )
            best_eg = non_deg["effective_green_ratio_mean"].max() if not non_deg.empty else None

            for _, row in sub.iterrows():
                algo = row["algorithm"]
                is_comp_eligible = (
                    "completion_rate_pct_mean" not in sub.columns
                    or float(row["completion_rate_pct_mean"]) >= float(sub["completion_rate_pct_mean"].max()) - 2.0
                )
                is_best_eg = (
                    best_eg is not None
                    and float(row.get("phase_switch_count_mean", 1.0)) > 0.0
                    and bool(np.isclose(row["effective_green_ratio_mean"], best_eg))
                )

                def fmt(val_mean: float, val_std: float, is_best: bool, precision: int = 1) -> str:
                    txt = f"{val_mean:.{precision}f} +/- {val_std:.{precision}f}"
                    return f"**{txt}**" if is_best else txt

                lines.append(
                    "| "
                    + " | ".join([
                        mode_display,
                        sc_display,
                        algo,
                        fmt(row["system_avg_wait_s_mean"], row["system_avg_wait_s_std"], np.isclose(row["system_avg_wait_s_mean"], best_sys_wait)),
                        fmt(row["in_network_avg_wait_s_mean"], row["in_network_avg_wait_s_std"], is_comp_eligible and np.isclose(row["in_network_avg_wait_s_mean"], best_in_net)),
                        fmt(row["avg_waiting_time_s_mean"], row["avg_waiting_time_s_std"], is_comp_eligible and np.isclose(row["avg_waiting_time_s_mean"], best_wait)),
                        fmt(row["pending_vehicles_end_mean"], row["pending_vehicles_end_std"], np.isclose(row["pending_vehicles_end_mean"], best_pending), precision=0),
                        fmt(row["mean_depart_delay_s_mean"], row["mean_depart_delay_s_std"], np.isclose(row["mean_depart_delay_s_mean"], best_depart_delay)),
                        fmt(row["p95_waiting_time_s_mean"], row["p95_waiting_time_s_std"], is_comp_eligible and np.isclose(row["p95_waiting_time_s_mean"], best_p95)),
                        fmt(row["max_waiting_time_s_mean"], row["max_waiting_time_s_std"], is_comp_eligible and np.isclose(row["max_waiting_time_s_mean"], best_max)),
                        fmt(row["avg_delay_s_mean"], row["avg_delay_s_std"], is_comp_eligible and np.isclose(row["avg_delay_s_mean"], best_delay)),
                        fmt(row["mean_queue_veh_mean"], row["mean_queue_veh_std"], is_comp_eligible and np.isclose(row["mean_queue_veh_mean"], best_mq_v)),
                        fmt(row["mean_queue_m_mean"], row["mean_queue_m_std"], is_comp_eligible and np.isclose(row["mean_queue_m_mean"], best_mq_m)),
                        fmt(row["throughput_veh_h_mean"], row["throughput_veh_h_std"], np.isclose(row["throughput_veh_h_mean"], best_thru)),
                        fmt(row["total_co2_kg_mean"], row["total_co2_kg_std"], is_comp_eligible and np.isclose(row["total_co2_kg_mean"], best_co2_kg), precision=1),
                        fmt(row["avg_co2_mg_per_veh_mean"], row["avg_co2_mg_per_veh_std"], is_comp_eligible and np.isclose(row["avg_co2_mg_per_veh_mean"], best_co2_mg), precision=0),
                        fmt(row["inference_time_mean_ms_mean"], row["inference_time_mean_ms_std"], np.isclose(row["inference_time_mean_ms_mean"], best_inf), precision=4),
                        fmt(row["fairness_index_s_mean"], row["fairness_index_s_std"], np.isclose(row["fairness_index_s_mean"], best_fair)),
                        fmt(row["effective_green_ratio_mean"], row["effective_green_ratio_std"], is_best_eg, precision=3),
                    ])
                    + " |"
                )

    return "\n".join(lines)


def generate_latex_table(
    summary_df: pd.DataFrame,
    test_results: dict[str, Any] | None = None,
    topology: str = "5x3",
    total_runs: int | None = None,
) -> str:
    """Generate publication-ready LaTeX booktabs table for Thesis Chapters 3 & 4."""
    active_modes = _resolve_signal_modes(summary_df)
    n_algos = int(summary_df["algorithm"].nunique()) if "algorithm" in summary_df.columns else 4
    n_modes = max(1, len(active_modes))
    n_scens = int(summary_df["scenario"].nunique()) if "scenario" in summary_df.columns else 2
    runs_count = total_runs if total_runs is not None else n_algos * n_modes * n_scens * 5
    n_seeds = max(1, runs_count // max(1, n_algos * n_modes * n_scens))
    topo_label = "3x3 RTOR" if topology == "3x3" else ("5x3 RTOR Transfer" if topology == "5x3_transfer" else "5x3 RTOR")
    algo_unit = "cau hinh" if n_algos > 4 else "thuat toan"
    lbl_name = "tab:benchmark_summary_3x3" if topology == "3x3" else ("tab:benchmark_summary_5x3_transfer" if topology == "5x3_transfer" else "tab:benchmark_summary")

    footnote_anova = rf"Kiem dinh ANOVA mot yeu to qua {n_algos} {algo_unit}."
    if test_results:
        anova_meta = _summarize_anova_footnotes(test_results)
        if anova_meta["non_001_notes"]:
            exc_tex = ", ".join(anova_meta["non_001_notes"])
            footnote_anova = (
                rf"ANOVA bien ngau nhien: {anova_meta['sig_001']}/{anova_meta['stochastic_total']} dat $p < 0.001$ "
                rf"({anova_meta['sig_005']}/{anova_meta['stochastic_total']} dat $p < 0.05$; ngoai le: {exc_tex})."
            )
        else:
            footnote_anova = (
                rf"Toan bo {anova_meta['sig_001']}/{anova_meta['stochastic_total']} kiem dinh ANOVA bien ngau nhien "
                rf"dat $p < 0.001$."
            )

    latex: list[str] = [
        r"% =============================================================================",
        rf"% BANG TONG HOP SO LIEU DOI CHUNG {n_algos} {algo_unit.upper()} TREN {n_modes} CHE DO PHA x {n_scens} KICH BAN (3,600s)",
        r"% =============================================================================",
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\small",
        rf"\caption{{Bang tong hop so sanh hieu nang {n_algos} {algo_unit} qua {runs_count} luot mo phong SUMO {topo_label} ({n_modes} che do pha $\times$ {n_scens} kich ban $\times$ {n_seeds} random seeds, Trung binh $\pm$ Do lech chuan)}}",
        rf"\label{{{lbl_name}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllccccccccccccccc}",
        r"\toprule",
        r"\textbf{Che do pha} & \textbf{Kich ban}$^{\dagger}$ & \textbf{Thuat toan} & \textbf{Sys Wait (s)} & \textbf{In-Net Wait (s)} & \textbf{Wait (s)} & \textbf{Pending} & \textbf{Depart Delay (s)} & \textbf{P95 Wait (s)} & \textbf{Max Wait (s)} & \textbf{Delay (s)} & \textbf{Mean Q (veh)} & \textbf{Mean Q (m)} & \textbf{Throughput (veh/h)} & \textbf{CO$_2$ (kg)} & \textbf{CO$_2$ (mg/xe)} & \textbf{Inf (ms)} & \textbf{Eff Green} \\",
        r"\midrule",
    ]

    sc_tex = {
        "normal": "S1 (Normal)",
        "peak": "S2 (Peak)",
    }
    mode_tex = {
        "split_4phase": "Split",
        "symmetric_4phase": "Symmetric",
    }

    active_modes = _resolve_signal_modes(summary_df)
    blocks = [(m, sc) for m in active_modes for sc in SCENARIOS]

    for block_idx, (mode, sc) in enumerate(blocks):
        mode_sub = _filter_mode(summary_df, mode)
        sub = mode_sub[mode_sub["scenario"] == sc]
        if sub.empty:
            continue

        if "completion_rate_pct_mean" in sub.columns:
            max_comp = float(sub["completion_rate_pct_mean"].max())
            eligible_in_net = sub[sub["completion_rate_pct_mean"] >= max_comp - 2.0]
            if eligible_in_net.empty:
                eligible_in_net = sub
        else:
            eligible_in_net = sub

        best_sys_wait = sub["system_avg_wait_s_mean"].min()
        best_in_net = eligible_in_net["in_network_avg_wait_s_mean"].min()
        best_wait = eligible_in_net["avg_waiting_time_s_mean"].min()
        best_pending = sub["pending_vehicles_end_mean"].min()
        best_depart_delay = sub["mean_depart_delay_s_mean"].min()
        best_p95 = eligible_in_net["p95_waiting_time_s_mean"].min()
        best_max = eligible_in_net["max_waiting_time_s_mean"].min()
        best_delay = eligible_in_net["avg_delay_s_mean"].min()
        best_mq_v = eligible_in_net["mean_queue_veh_mean"].min()
        best_mq_m = eligible_in_net["mean_queue_m_mean"].min()
        best_thru = sub["throughput_veh_h_mean"].max()
        best_co2_kg = eligible_in_net["total_co2_kg_mean"].min()
        best_co2_mg = eligible_in_net["avg_co2_mg_per_veh_mean"].min()
        best_inf = sub["inference_time_mean_ms_mean"].min()
        non_deg = (
            sub[sub["phase_switch_count_mean"] > 0]
            if "phase_switch_count_mean" in sub.columns
            else sub
        )
        best_eg = non_deg["effective_green_ratio_mean"].max() if not non_deg.empty else None

        first_in_block = True
        for _, row in sub.iterrows():
            algo = row["algorithm"]
            is_comp_eligible = (
                "completion_rate_pct_mean" not in sub.columns
                or float(row["completion_rate_pct_mean"]) >= float(sub["completion_rate_pct_mean"].max()) - 2.0
            )
            m_col = mode_tex.get(mode, mode) if first_in_block else ""
            sc_col = sc_tex[sc] if first_in_block else ""
            first_in_block = False
            is_best_eg = (
                best_eg is not None
                and float(row.get("phase_switch_count_mean", 1.0)) > 0.0
                and bool(np.isclose(row["effective_green_ratio_mean"], best_eg))
            )

            def fmt_tex(m_val: float, s_val: float, is_b: bool, precision: int = 1) -> str:
                val = f"{m_val:.{precision}f} $\\pm$ {s_val:.{precision}f}"
                return f"\\textbf{{{val}}}" if is_b else val

            row_cells = [
                m_col,
                sc_col,
                algo,
                fmt_tex(row["system_avg_wait_s_mean"], row["system_avg_wait_s_std"], np.isclose(row["system_avg_wait_s_mean"], best_sys_wait)),
                fmt_tex(row["in_network_avg_wait_s_mean"], row["in_network_avg_wait_s_std"], is_comp_eligible and np.isclose(row["in_network_avg_wait_s_mean"], best_in_net)),
                fmt_tex(row["avg_waiting_time_s_mean"], row["avg_waiting_time_s_std"], is_comp_eligible and np.isclose(row["avg_waiting_time_s_mean"], best_wait)),
                fmt_tex(row["pending_vehicles_end_mean"], row["pending_vehicles_end_std"], np.isclose(row["pending_vehicles_end_mean"], best_pending), precision=0),
                fmt_tex(row["mean_depart_delay_s_mean"], row["mean_depart_delay_s_std"], np.isclose(row["mean_depart_delay_s_mean"], best_depart_delay)),
                fmt_tex(row["p95_waiting_time_s_mean"], row["p95_waiting_time_s_std"], is_comp_eligible and np.isclose(row["p95_waiting_time_s_mean"], best_p95)),
                fmt_tex(row["max_waiting_time_s_mean"], row["max_waiting_time_s_std"], is_comp_eligible and np.isclose(row["max_waiting_time_s_mean"], best_max)),
                fmt_tex(row["avg_delay_s_mean"], row["avg_delay_s_std"], is_comp_eligible and np.isclose(row["avg_delay_s_mean"], best_delay)),
                fmt_tex(row["mean_queue_veh_mean"], row["mean_queue_veh_std"], is_comp_eligible and np.isclose(row["mean_queue_veh_mean"], best_mq_v)),
                fmt_tex(row["mean_queue_m_mean"], row["mean_queue_m_std"], is_comp_eligible and np.isclose(row["mean_queue_m_mean"], best_mq_m)),
                fmt_tex(row["throughput_veh_h_mean"], row["throughput_veh_h_std"], np.isclose(row["throughput_veh_h_mean"], best_thru)),
                fmt_tex(row["total_co2_kg_mean"], row["total_co2_kg_std"], is_comp_eligible and np.isclose(row["total_co2_kg_mean"], best_co2_kg), precision=1),
                fmt_tex(row["avg_co2_mg_per_veh_mean"], row["avg_co2_mg_per_veh_std"], is_comp_eligible and np.isclose(row["avg_co2_mg_per_veh_mean"], best_co2_mg), precision=0),
                fmt_tex(row["inference_time_mean_ms_mean"], row["inference_time_mean_ms_std"], np.isclose(row["inference_time_mean_ms_mean"], best_inf), precision=4),
                fmt_tex(row["effective_green_ratio_mean"], row["effective_green_ratio_std"], is_best_eg, precision=3),
            ]
            latex.append(" & ".join(row_cells) + r" \\")

        if block_idx < len(blocks) - 1:
            latex.append(r"\cmidrule{1-18}")

    latex.extend([
        r"\bottomrule",
        rf"\multicolumn{{18}}{{l}}{{\footnotesize $^{{\dagger}}$ {footnote_anova}}} \\",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])

    return "\n".join(latex)


def generate_statistical_report_md(test_results: dict[str, Any], topology: str = "5x3") -> str:
    """Produce detailed Markdown report on ANOVA, Paired t-tests (vs FT and DQN vs QL), and 95% CI."""
    anova_meta = _summarize_anova_footnotes(test_results)
    active_modes = test_results.get("signal_modes", SIGNAL_MODES)
    topo_label = "3x3 RTOR" if topology == "3x3" else ("5x3 RTOR TRANSFER" if topology == "5x3_transfer" else "5x3 RTOR")

    lines = [
        f"# BAO CAO KIEM DINH Y NGHIA THONG KE ({topo_label} STATISTICAL REPORT)",
        "",
        "> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404] trong cung `signal_mode` va `scenario`), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).",
        "",
        "---",
        "",
        "## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)",
        "",
        f"> **Tong hop**: Tren {anova_meta['stochastic_total']} phep kiem dinh bien ngau nhien ({anova_meta['total_all']} tong so, bo qua {anova_meta['det_count']} phep thu bien hang so), **{anova_meta['sig_001']}/{anova_meta['stochastic_total']}** dat $p < 0.001$ va **{anova_meta['sig_005']}/{anova_meta['stochastic_total']}** dat $p < 0.05$.",
        "",
        "| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]

    metrics_labels = {
        "system_avg_wait_s": "System Avg Wait (s)",
        "avg_waiting_time_s": "Avg Waiting Time (s)",
        "in_network_avg_wait_s": "In-Network Avg Wait (s)",
        "pending_vehicles_end": "Pending Vehicles at End",
        "mean_depart_delay_s": "Mean Depart Delay (s)",
        "avg_delay_s": "Avg Delay / Time Loss (s)",
        "mean_queue_veh": "Mean Queue (veh)",
        "mean_queue_m": "Mean Queue (m)",
        "mean_queue_pcu": "Mean Queue (PCU)",
        "max_waiting_time_s": "Max Waiting Time (s)",
        "p95_waiting_time_s": "P95 Waiting Time (s)",
        "throughput_veh_h": "Throughput (veh/h)",
        "total_co2_kg": "Total CO2 (kg)",
        "avg_co2_mg_per_veh": "Avg CO2 (mg/veh)",
        "inference_time_mean_ms": "Inference Time (ms)",
        "fairness_index_s": "Fairness Index (s)",
        "phase_switch_count": "Phase Switch Count",
        "effective_green_ratio": "Effective Green Ratio",
    }

    for mode in active_modes:
        mode_lbl = SIGNAL_MODE_DISPLAY.get(mode, mode)
        for sc in SCENARIOS:
            sc_name = SCENARIO_DISPLAY[sc]
            anova_sc = test_results.get("anova_by_mode_scenario", {}).get(mode, {}).get(sc, {})
            for m, m_lbl in metrics_labels.items():
                if m not in anova_sc:
                    continue
                res = anova_sc[m]
                if res.get("is_deterministic", False) or res.get("f_stat") is None:
                    lines.append(f"| {mode_lbl} | {sc_name} | {m_lbl} | N/A (0 var) | N/A | Deterministic (0 var) |")
                    continue
                f_stat = float(res["f_stat"])
                p_val_sci = res["p_value_scientific"]
                sig_lbl = "**PASSED (p < 0.001)**" if res["significant_001"] else ("p < 0.05" if res["significant_005"] else "p >= 0.05")
                lines.append(f"| {mode_lbl} | {sc_name} | {m_lbl} | {f_stat:.2f} | {p_val_sci} | {sig_lbl} |")

    def _format_paired_row(mode_lbl: str, sc_name: str, m_lbl: str, r: dict[str, Any], pct_key: str = "improvement_pct") -> str:
        pct = float(r.get(pct_key, 0.0))
        if r.get("is_deterministic", False) or r.get("t_stat") is None:
            sig_txt = "No diff (const)" if abs(pct) < 1e-6 else "Deterministic diff"
            return f"| {mode_lbl} | {sc_name} | {m_lbl} | {pct:+.1f}% | N/A (const) | N/A | N/A | {sig_txt} |"
        t_s = float(r["t_stat"])
        p_sci = r["p_value_scientific"]
        d = float(r["cohens_d"])
        sig = "**Significant (p < 0.05)**" if r["significant_005"] else "Not significant"
        return f"| {mode_lbl} | {sc_name} | {m_lbl} | {pct:+.1f}% | {t_s:.2f} | {p_sci} | {d:.2f} | {sig} |"

    lines.extend([
        "",
        "---",
        "",
        "## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)",
        "",
    ])

    for comp in [a for a in test_results.get("algorithms", ALGOS) if a != "Fixed-Time"]:
        lines.extend([
            f"### {comp} vs Fixed-Time",
            "",
            "| Signal Mode | Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mode in active_modes:
            mode_lbl = SIGNAL_MODE_DISPLAY.get(mode, mode)
            for sc in SCENARIOS:
                sc_name = SCENARIO_DISPLAY[sc]
                comp_res = test_results.get("paired_ttest_vs_fixed_time", {}).get(mode, {}).get(sc, {}).get(comp, {})
                for m, m_lbl in metrics_labels.items():
                    if m in comp_res:
                        lines.append(_format_paired_row(mode_lbl, sc_name, m_lbl, comp_res[m]))
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)",
        "",
        "| Signal Mode | Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    for mode in active_modes:
        mode_lbl = SIGNAL_MODE_DISPLAY.get(mode, mode)
        for sc in SCENARIOS:
            sc_name = SCENARIO_DISPLAY[sc]
            dqn_ql = test_results.get("paired_ttest_dqn_vs_q_learning", {}).get(mode, {}).get(sc, {})
            for m in ["inference_time_mean_ms", "system_avg_wait_s", "in_network_avg_wait_s", "avg_waiting_time_s"]:
                if m in dqn_ql:
                    lines.append(_format_paired_row(mode_lbl, sc_name, metrics_labels[m], dqn_ql[m], pct_key="delta_pct"))

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export statistical tests, Markdown, and LaTeX tables.")
    parser.add_argument(
        "--topology",
        choices=["3x3", "5x3", "5x3_transfer"],
        default="5x3",
        help="Target result set folder: 3x3, 5x3, or 5x3_transfer (default: 5x3).",
    )
    parser.add_argument("--input-raw", type=str, default=None, help="Override raw CSV path.")
    parser.add_argument("--input-summary", type=str, default=None, help="Override summary CSV path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    args = parser.parse_args()

    out_dir = args.output_dir or (
        RESULTS_DIR if args.topology == "5x3" else os.path.join(RESULTS_DIR, args.topology)
    )
    raw_path = args.input_raw or os.path.join(out_dir, "raw_benchmark_metrics.csv")
    summary_path = args.input_summary or os.path.join(out_dir, "benchmark_summary.csv")

    if not os.path.exists(raw_path) or not os.path.exists(summary_path):
        print(f"[Error] Required CSV files not found: {raw_path}, {summary_path}")
        return

    os.makedirs(out_dir, exist_ok=True)
    raw_df = pd.read_csv(raw_path)
    summary_df = pd.read_csv(summary_path)

    test_results = perform_statistical_tests(raw_df)
    json_path = os.path.join(out_dir, "statistical_tests.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)
    print(f"[Export] Saved statistical test results to {json_path}")

    stat_report = generate_statistical_report_md(test_results, topology=args.topology)
    report_path = os.path.join(out_dir, "statistical_test_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(stat_report)
    print(f"[Export] Saved statistical report to {report_path}")

    md_content = generate_markdown_summary_table(summary_df, test_results, raw_df=raw_df, topology=args.topology)
    md_path = os.path.join(out_dir, "summary_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"[Export] Saved markdown summary to {md_path}")

    tex_content = generate_latex_table(summary_df, test_results, topology=args.topology, total_runs=len(raw_df))
    tex_path = os.path.join(out_dir, "summary_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
    print(f"[Export] Saved LaTeX summary table to {tex_path}")


if __name__ == "__main__":
    main()
