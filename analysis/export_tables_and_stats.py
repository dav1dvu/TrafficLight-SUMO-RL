"""Statistical Hypothesis Testing & Table Exporter for 5x2 RTOR SUMO Benchmark.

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

import json
import math
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

SCENARIOS = ["normal", "peak", "asym", "dynamic_wave"]
ALGOS = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]

SCENARIO_DISPLAY = {
    "normal": "S1 Normal (8,000 veh/h)",
    "peak": "S2 Peak (14,800 veh/h)",
    "asym": "S3 Asym (12,000 veh/h, 55/45)",
    "dynamic_wave": "S4 Dynamic Wave (4x900s)",
}

SCENARIO_SHORT = {
    "normal": "S1",
    "peak": "S2",
    "asym": "S3",
    "dynamic_wave": "S4",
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


def perform_statistical_tests(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Execute ANOVA, Paired Student t-tests, and 95% Confidence Intervals."""
    test_results: dict[str, Any] = {
        "anova_by_scenario": {},
        "paired_ttest_vs_fixed_time": {},
        "paired_ttest_dqn_vs_q_learning": {},
        "confidence_intervals_95": {},
    }

    # 1. One-way ANOVA per scenario across 4 algorithms
    for sc in SCENARIOS:
        sc_df = raw_df[raw_df["scenario"] == sc]
        test_results["anova_by_scenario"][sc] = {}

        for m in METRICS_TO_TEST:
            if m not in sc_df.columns:
                continue
            groups = [sc_df[sc_df["algorithm"] == a][m].values for a in ALGOS]
            if any(len(g) == 0 for g in groups):
                continue
            is_deterministic = all(float(np.std(g)) < 1e-9 for g in groups)
            if is_deterministic:
                test_results["anova_by_scenario"][sc][m] = {
                    "f_stat": None,
                    "p_value": None,
                    "p_value_scientific": "N/A (0 var)",
                    "significant_005": False,
                    "significant_001": False,
                    "is_deterministic": True,
                }
                continue

            f_stat, p_val = stats.f_oneway(*groups)
            test_results["anova_by_scenario"][sc][m] = {
                "f_stat": round(float(f_stat), 4),
                "p_value": float(p_val),
                "p_value_scientific": f"{p_val:.4e}",
                "significant_005": bool(p_val < 0.05),
                "significant_001": bool(p_val < 0.001),
                "is_deterministic": False,
            }

    # 2. Paired Student t-test vs Fixed-Time baseline
    for sc in SCENARIOS:
        sc_df = raw_df[raw_df["scenario"] == sc]
        ft_data = sc_df[sc_df["algorithm"] == "Fixed-Time"].sort_values("seed")
        test_results["paired_ttest_vs_fixed_time"][sc] = {}

        for competitor in ["Max-Pressure", "Q-Learning", "DQN"]:
            comp_data = sc_df[sc_df["algorithm"] == competitor].sort_values("seed")
            test_results["paired_ttest_vs_fixed_time"][sc][competitor] = {}

            for m in METRICS_TO_TEST:
                if m not in ft_data.columns or m not in comp_data.columns:
                    continue
                test_results["paired_ttest_vs_fixed_time"][sc][competitor][m] = _paired_ttest_pair(
                    comp_data[m].values,
                    ft_data[m].values,
                    higher_is_better=(m in HIGHER_IS_BETTER),
                )

    # 3. Paired Student t-test: DQN vs Q-Learning (latency & waiting time metrics)
    rl_compare_metrics = [
        "inference_time_mean_ms",
        "system_avg_wait_s",
        "in_network_avg_wait_s",
        "avg_waiting_time_s",
    ]
    for sc in SCENARIOS:
        sc_df = raw_df[raw_df["scenario"] == sc]
        ql_data = sc_df[sc_df["algorithm"] == "Q-Learning"].sort_values("seed")
        dqn_data = sc_df[sc_df["algorithm"] == "DQN"].sort_values("seed")
        test_results["paired_ttest_dqn_vs_q_learning"][sc] = {}

        for m in rl_compare_metrics:
            if m not in ql_data.columns or m not in dqn_data.columns:
                continue
            test_results["paired_ttest_dqn_vs_q_learning"][sc][m] = _paired_ttest_pair(
                dqn_data[m].values,
                ql_data[m].values,
                higher_is_better=False,
            )

    # 4. 95% Confidence Intervals
    for sc in SCENARIOS:
        test_results["confidence_intervals_95"][sc] = {}
        sc_df = raw_df[raw_df["scenario"] == sc]
        for algo in ALGOS:
            test_results["confidence_intervals_95"][sc][algo] = {}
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
                test_results["confidence_intervals_95"][sc][algo][m] = {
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

    for sc, sc_lbl in SCENARIO_SHORT.items():
        anova_sc = test_results.get("anova_by_scenario", {}).get(sc, {})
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
                non_001_notes.append(f"{sc_lbl} {m_lbl} ($F={f_val:.2f}, p={p_val:.4f}$)")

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
) -> str:
    """Produce comprehensive Markdown summary table with cell-level bolding."""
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

    lines: list[str] = [
        "# BANG TONG HOP KET QUA THUC NGHIEM 5x2 RTOR MIXED TRAFFIC (80 LUOT MO PHONG)",
        "",
        "> **Ghi chu & Footnotes**:",
        "> - Ma tran thuc nghiem: $4 \\text{ thuat toan} \\times 4 \\text{ kich ban} \\times 5 \\text{ seeds } (42, 101, 202, 303, 404) = 80$ luot mo phong SUMO ($3,600\\text{s/luot}$, nut giao $5\\times 2$ nhanh $400\\text{m}$, RTOR `'s'`, `min_green=15s`, doi xe $80\\%$ xe may / $15\\%$ o to / $5\\%$ xe buyt).",
        "> - **Quy tac in dam (Cell-level Bolding)**: In dam gia tri tot nhat theo tung o cua moi kich ban.",
        f"> - **ANOVA tong hop**: Tren toan bo {anova_meta['stochastic_total']} phep kiem dinh ANOVA bien ngau nhien{det_clause}, **{anova_meta['sig_001']}/{anova_meta['stochastic_total']}** dat $p < 0.001$ va **{anova_meta['sig_005']}/{anova_meta['stochastic_total']}** dat $p < 0.05${exc_text}.",
        f"> - **Ty le hoan thanh chuyen (3,600s)**: Dat **{comp_range_txt}** so voi tong nhu cau sinh cua tung seed.",
        "",
        "| Kich Ban | Thuat Toan | Sys Wait (s) | In-Net Wait (s) | Wait Time (s) | Pending End | Depart Delay (s) | P95 Wait (s) | Max Wait (s) | Delay (s) | Mean Q (veh) | Mean Q (m) | Throughput (veh/h) | CO2 (kg) | CO2 (mg/veh) | Inf Time (ms) | Fairness (s) | Eff Green |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for sc_key, sc_display in SCENARIO_DISPLAY.items():
        sub = summary_df[summary_df["scenario"] == sc_key]
        if sub.empty:
            continue

        best_sys_wait = sub["system_avg_wait_s_mean"].min()
        best_in_net = sub["in_network_avg_wait_s_mean"].min()
        best_wait = sub["avg_waiting_time_s_mean"].min()
        best_pending = sub["pending_vehicles_end_mean"].min()
        best_depart_delay = sub["mean_depart_delay_s_mean"].min()
        best_p95 = sub["p95_waiting_time_s_mean"].min()
        best_max = sub["max_waiting_time_s_mean"].min()
        best_delay = sub["avg_delay_s_mean"].min()
        best_mq_v = sub["mean_queue_veh_mean"].min()
        best_mq_m = sub["mean_queue_m_mean"].min()
        best_thru = sub["throughput_veh_h_mean"].max()
        best_co2_kg = sub["total_co2_kg_mean"].min()
        best_co2_mg = sub["avg_co2_mg_per_veh_mean"].min()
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
                    sc_display,
                    algo,
                    fmt(row["system_avg_wait_s_mean"], row["system_avg_wait_s_std"], np.isclose(row["system_avg_wait_s_mean"], best_sys_wait)),
                    fmt(row["in_network_avg_wait_s_mean"], row["in_network_avg_wait_s_std"], np.isclose(row["in_network_avg_wait_s_mean"], best_in_net)),
                    fmt(row["avg_waiting_time_s_mean"], row["avg_waiting_time_s_std"], np.isclose(row["avg_waiting_time_s_mean"], best_wait)),
                    fmt(row["pending_vehicles_end_mean"], row["pending_vehicles_end_std"], np.isclose(row["pending_vehicles_end_mean"], best_pending), precision=0),
                    fmt(row["mean_depart_delay_s_mean"], row["mean_depart_delay_s_std"], np.isclose(row["mean_depart_delay_s_mean"], best_depart_delay)),
                    fmt(row["p95_waiting_time_s_mean"], row["p95_waiting_time_s_std"], np.isclose(row["p95_waiting_time_s_mean"], best_p95)),
                    fmt(row["max_waiting_time_s_mean"], row["max_waiting_time_s_std"], np.isclose(row["max_waiting_time_s_mean"], best_max)),
                    fmt(row["avg_delay_s_mean"], row["avg_delay_s_std"], np.isclose(row["avg_delay_s_mean"], best_delay)),
                    fmt(row["mean_queue_veh_mean"], row["mean_queue_veh_std"], np.isclose(row["mean_queue_veh_mean"], best_mq_v)),
                    fmt(row["mean_queue_m_mean"], row["mean_queue_m_std"], np.isclose(row["mean_queue_m_mean"], best_mq_m)),
                    fmt(row["throughput_veh_h_mean"], row["throughput_veh_h_std"], np.isclose(row["throughput_veh_h_mean"], best_thru)),
                    fmt(row["total_co2_kg_mean"], row["total_co2_kg_std"], np.isclose(row["total_co2_kg_mean"], best_co2_kg), precision=1),
                    fmt(row["avg_co2_mg_per_veh_mean"], row["avg_co2_mg_per_veh_std"], np.isclose(row["avg_co2_mg_per_veh_mean"], best_co2_mg), precision=0),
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
) -> str:
    """Generate publication-ready LaTeX booktabs table for Thesis Chapter 4."""
    footnote_anova = r"Kiem dinh ANOVA mot yeu to qua 4 thuat toan."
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
        r"% BANG TONG HOP SO LIEU DOI CHUNG 4 THUAT TOAN TREN 4 KICH BAN 5x2 RTOR (3,600s)",
        r"% =============================================================================",
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\small",
        r"\caption{Bang tong hop so sanh hieu nang 4 thuat toan qua 80 luot mo phong SUMO 5x2 RTOR (Trung binh $\pm$ Do lech chuan qua 5 random seeds)}",
        r"\label{tab:benchmark_summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccccccccccc}",
        r"\toprule",
        r"\textbf{Kich ban}$^{\dagger}$ & \textbf{Thuat toan} & \textbf{Sys Wait (s)} & \textbf{In-Net Wait (s)} & \textbf{Wait (s)} & \textbf{Pending} & \textbf{Depart Delay (s)} & \textbf{P95 Wait (s)} & \textbf{Max Wait (s)} & \textbf{Delay (s)} & \textbf{Mean Q (veh)} & \textbf{Mean Q (m)} & \textbf{Throughput (veh/h)} & \textbf{CO$_2$ (kg)} & \textbf{CO$_2$ (mg/xe)} & \textbf{Inf (ms)} & \textbf{Eff Green} \\",
        r"\midrule",
    ]

    sc_tex = {
        "normal": "S1 (Normal)",
        "peak": "S2 (Peak)",
        "asym": "S3 (Asym)",
        "dynamic_wave": "S4 (Wave)",
    }

    for sc_idx, sc in enumerate(SCENARIOS):
        sub = summary_df[summary_df["scenario"] == sc]
        if sub.empty:
            continue

        best_sys_wait = sub["system_avg_wait_s_mean"].min()
        best_in_net = sub["in_network_avg_wait_s_mean"].min()
        best_wait = sub["avg_waiting_time_s_mean"].min()
        best_pending = sub["pending_vehicles_end_mean"].min()
        best_depart_delay = sub["mean_depart_delay_s_mean"].min()
        best_p95 = sub["p95_waiting_time_s_mean"].min()
        best_max = sub["max_waiting_time_s_mean"].min()
        best_delay = sub["avg_delay_s_mean"].min()
        best_mq_v = sub["mean_queue_veh_mean"].min()
        best_mq_m = sub["mean_queue_m_mean"].min()
        best_thru = sub["throughput_veh_h_mean"].max()
        best_co2_kg = sub["total_co2_kg_mean"].min()
        best_co2_mg = sub["avg_co2_mg_per_veh_mean"].min()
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
            sc_col = sc_tex[sc] if first_in_block else ""
            first_in_block = False
            is_best_eg = (
                best_eg is not None
                and float(row.get("phase_switch_count_mean", 1.0)) > 0.0
                and bool(np.isclose(row["effective_green_ratio_mean"], best_eg))
            )

            def fmt_tex(m: float, s: float, is_b: bool, precision: int = 1) -> str:
                val = f"{m:.{precision}f} $\\pm$ {s:.{precision}f}"
                return f"\\textbf{{{val}}}" if is_b else val

            row_cells = [
                sc_col,
                algo,
                fmt_tex(row["system_avg_wait_s_mean"], row["system_avg_wait_s_std"], np.isclose(row["system_avg_wait_s_mean"], best_sys_wait)),
                fmt_tex(row["in_network_avg_wait_s_mean"], row["in_network_avg_wait_s_std"], np.isclose(row["in_network_avg_wait_s_mean"], best_in_net)),
                fmt_tex(row["avg_waiting_time_s_mean"], row["avg_waiting_time_s_std"], np.isclose(row["avg_waiting_time_s_mean"], best_wait)),
                fmt_tex(row["pending_vehicles_end_mean"], row["pending_vehicles_end_std"], np.isclose(row["pending_vehicles_end_mean"], best_pending), precision=0),
                fmt_tex(row["mean_depart_delay_s_mean"], row["mean_depart_delay_s_std"], np.isclose(row["mean_depart_delay_s_mean"], best_depart_delay)),
                fmt_tex(row["p95_waiting_time_s_mean"], row["p95_waiting_time_s_std"], np.isclose(row["p95_waiting_time_s_mean"], best_p95)),
                fmt_tex(row["max_waiting_time_s_mean"], row["max_waiting_time_s_std"], np.isclose(row["max_waiting_time_s_mean"], best_max)),
                fmt_tex(row["avg_delay_s_mean"], row["avg_delay_s_std"], np.isclose(row["avg_delay_s_mean"], best_delay)),
                fmt_tex(row["mean_queue_veh_mean"], row["mean_queue_veh_std"], np.isclose(row["mean_queue_veh_mean"], best_mq_v)),
                fmt_tex(row["mean_queue_m_mean"], row["mean_queue_m_std"], np.isclose(row["mean_queue_m_mean"], best_mq_m)),
                fmt_tex(row["throughput_veh_h_mean"], row["throughput_veh_h_std"], np.isclose(row["throughput_veh_h_mean"], best_thru)),
                fmt_tex(row["total_co2_kg_mean"], row["total_co2_kg_std"], np.isclose(row["total_co2_kg_mean"], best_co2_kg), precision=1),
                fmt_tex(row["avg_co2_mg_per_veh_mean"], row["avg_co2_mg_per_veh_std"], np.isclose(row["avg_co2_mg_per_veh_mean"], best_co2_mg), precision=0),
                fmt_tex(row["inference_time_mean_ms_mean"], row["inference_time_mean_ms_std"], np.isclose(row["inference_time_mean_ms_mean"], best_inf), precision=4),
                fmt_tex(row["effective_green_ratio_mean"], row["effective_green_ratio_std"], is_best_eg, precision=3),
            ]
            latex.append(" & ".join(row_cells) + r" \\")

        if sc_idx < len(SCENARIOS) - 1:
            latex.append(r"\cmidrule{1-17}")

    latex.extend([
        r"\bottomrule",
        rf"\multicolumn{{17}}{{l}}{{\footnotesize $^{{\dagger}}$ {footnote_anova}}} \\",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])

    return "\n".join(latex)


def generate_statistical_report_md(test_results: dict[str, Any]) -> str:
    """Produce detailed Markdown report on ANOVA, Paired t-tests (vs FT and DQN vs QL), and 95% CI."""
    anova_meta = _summarize_anova_footnotes(test_results)

    lines = [
        "# BAO CAO KIEM DINH Y NGHIA THONG KE (5x2 RTOR STATISTICAL REPORT)",
        "",
        "> **Tieu chuan kiem dinh**: Paired Student's t-test (ghep cap 5 random seeds [42, 101, 202, 303, 404]), One-Way ANOVA qua 4 thuat toan, va 95% Confidence Intervals ($df=4$).",
        "",
        "---",
        "",
        "## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)",
        "",
        f"> **Tong hop**: Tren {anova_meta['stochastic_total']} phep kiem dinh bien ngau nhien ({anova_meta['total_all']} tong so, bo qua {anova_meta['det_count']} phep thu bien hang so), **{anova_meta['sig_001']}/{anova_meta['stochastic_total']}** dat $p < 0.001$ va **{anova_meta['sig_005']}/{anova_meta['stochastic_total']}** dat $p < 0.05$.",
        "",
        "| Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |",
        "| :--- | :--- | :---: | :---: | :---: |",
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

    for sc in SCENARIOS:
        sc_name = SCENARIO_DISPLAY[sc]
        anova_sc = test_results.get("anova_by_scenario", {}).get(sc, {})
        for m, m_lbl in metrics_labels.items():
            if m not in anova_sc:
                continue
            res = anova_sc[m]
            if res.get("is_deterministic", False) or res.get("f_stat") is None:
                lines.append(f"| {sc_name} | {m_lbl} | N/A (0 var) | N/A | Deterministic (0 var) |")
                continue
            f_stat = float(res["f_stat"])
            p_val_sci = res["p_value_scientific"]
            sig_lbl = "**PASSED (p < 0.001)**" if res["significant_001"] else ("p < 0.05" if res["significant_005"] else "p >= 0.05")
            lines.append(f"| {sc_name} | {m_lbl} | {f_stat:.2f} | {p_val_sci} | {sig_lbl} |")

    def _format_paired_row(sc_name: str, m_lbl: str, r: dict[str, Any], pct_key: str = "improvement_pct") -> str:
        pct = float(r.get(pct_key, 0.0))
        if r.get("is_deterministic", False) or r.get("t_stat") is None:
            sig_txt = "No diff (const)" if abs(pct) < 1e-6 else "Deterministic diff"
            return f"| {sc_name} | {m_lbl} | {pct:+.1f}% | N/A (const) | N/A | N/A | {sig_txt} |"
        t_s = float(r["t_stat"])
        p_sci = r["p_value_scientific"]
        d = float(r["cohens_d"])
        sig = "**Significant (p < 0.05)**" if r["significant_005"] else "Not significant"
        return f"| {sc_name} | {m_lbl} | {pct:+.1f}% | {t_s:.2f} | {p_sci} | {d:.2f} | {sig} |"

    lines.extend([
        "",
        "---",
        "",
        "## 2. Paired Student's t-test (Competitors vs Fixed-Time Webster)",
        "",
    ])

    for comp in ["DQN", "Max-Pressure", "Q-Learning"]:
        lines.extend([
            f"### {comp} vs Fixed-Time",
            "",
            "| Kich Ban | Chi So | Improvement vs FT (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sc in SCENARIOS:
            sc_name = SCENARIO_DISPLAY[sc]
            comp_res = test_results.get("paired_ttest_vs_fixed_time", {}).get(sc, {}).get(comp, {})
            for m, m_lbl in metrics_labels.items():
                if m in comp_res:
                    lines.append(_format_paired_row(sc_name, m_lbl, comp_res[m]))
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. Paired Student's t-test: DQN vs Q-Learning (RL Comparison)",
        "",
        "| Kich Ban | Chi So | DQN vs QL Delta (%) | t-Statistic | P-Value | Cohen's d | Y Nghia ($p < 0.05$) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    for sc in SCENARIOS:
        sc_name = SCENARIO_DISPLAY[sc]
        dqn_ql = test_results.get("paired_ttest_dqn_vs_q_learning", {}).get(sc, {})
        for m in ["inference_time_mean_ms", "system_avg_wait_s", "in_network_avg_wait_s", "avg_waiting_time_s"]:
            if m in dqn_ql:
                lines.append(_format_paired_row(sc_name, metrics_labels[m], dqn_ql[m], pct_key="delta_pct"))

    return "\n".join(lines)


def main() -> None:
    raw_path = os.path.join(RESULTS_DIR, "raw_benchmark_metrics.csv")
    summary_path = os.path.join(RESULTS_DIR, "benchmark_summary.csv")

    if not os.path.exists(raw_path) or not os.path.exists(summary_path):
        print(f"[Error] Required CSV files not found in {RESULTS_DIR}")
        return

    raw_df = pd.read_csv(raw_path)
    summary_df = pd.read_csv(summary_path)

    test_results = perform_statistical_tests(raw_df)
    json_path = os.path.join(RESULTS_DIR, "statistical_tests.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)
    print(f"[Export] Saved statistical test results to {json_path}")

    stat_report = generate_statistical_report_md(test_results)
    report_path = os.path.join(RESULTS_DIR, "statistical_test_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(stat_report)
    print(f"[Export] Saved statistical report to {report_path}")

    md_content = generate_markdown_summary_table(summary_df, test_results, raw_df=raw_df)
    md_path = os.path.join(RESULTS_DIR, "summary_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"[Export] Saved markdown summary to {md_path}")

    tex_content = generate_latex_table(summary_df, test_results)
    tex_path = os.path.join(RESULTS_DIR, "summary_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
    print(f"[Export] Saved LaTeX summary table to {tex_path}")


if __name__ == "__main__":
    main()
