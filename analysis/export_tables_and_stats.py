"""Statistical Hypothesis Testing & Compact Table Exporter (4 Core Metric Groups).

Focuses statistical tests (One-Way ANOVA, Paired Student's t-test, Wilcoxon signed-rank,
Cohen's d, 95% CI) and clean two-table summaries on the 4 core metric groups:
  1. Waiting Time & Delay: system_avg_wait_s, avg_waiting_time_s, avg_delay_s
  2. Queue Length: mean_queue_veh, mean_queue_m, mean_queue_pcu
  3. Throughput: throughput_veh_h, completion_rate_pct
  4. Actual Signal Timing: mean_green_p0_s..mean_green_p3_s, mean_cycle_s,
     phase_switch_count, effective_green_ratio

Exports:
  - <out_dir>/statistical_tests.json
  - <out_dir>/statistical_test_report.md
  - <out_dir>/summary_table.md   (Table 1: Traffic Performance | Table 2: Signal Timing)
  - <out_dir>/summary_table.tex  (Table 1: Traffic Performance | Table 2: Signal Timing)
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
    # 1. Waiting time & delay
    "system_avg_wait_s",
    "avg_waiting_time_s",
    "avg_delay_s",
    # 2. Queue length
    "mean_queue_veh",
    "mean_queue_m",
    "mean_queue_pcu",
    # 3. Throughput
    "throughput_veh_h",
    "completion_rate_pct",
    # 4. Actual signal timing
    "mean_green_p0_s",
    "mean_green_p1_s",
    "mean_green_p2_s",
    "mean_green_p3_s",
    "mean_cycle_s",
    "phase_switch_count",
    "effective_green_ratio",
]

METRIC_LABELS = {
    "system_avg_wait_s": "System Avg Wait (s)",
    "avg_waiting_time_s": "Avg Waiting Time (s)",
    "avg_delay_s": "Avg Delay / Time Loss (s)",
    "mean_queue_veh": "Mean Queue (veh)",
    "mean_queue_m": "Mean Queue (m)",
    "mean_queue_pcu": "Mean Queue (PCU)",
    "throughput_veh_h": "Throughput (veh/h)",
    "completion_rate_pct": "Completion Rate (%)",
    "mean_green_p0_s": "Mean Green P0 (s)",
    "mean_green_p1_s": "Mean Green P1 (s)",
    "mean_green_p2_s": "Mean Green P2 (s)",
    "mean_green_p3_s": "Mean Green P3 (s)",
    "mean_cycle_s": "Mean Cycle (s)",
    "phase_switch_count": "Phase Switch Count",
    "effective_green_ratio": "Effective Green Ratio",
}

HIGHER_IS_BETTER = {"throughput_veh_h", "completion_rate_pct", "effective_green_ratio"}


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


def _paired_test_pair(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    higher_is_better: bool,
) -> dict[str, Any]:
    """Compute paired t-test, Wilcoxon signed-rank, Cohen's d, and % change."""
    diff_vals = vals_a - vals_b
    mean_a = float(np.mean(vals_a))
    mean_b = float(np.mean(vals_b))

    delta_pct = ((mean_a - mean_b) / max(abs(mean_b), 1e-6)) * 100.0
    pct_change = delta_pct if higher_is_better else -delta_pct

    diff_std = float(np.std(diff_vals, ddof=1)) if len(diff_vals) > 1 else 0.0
    if diff_std < 1e-9:
        return {
            "t_stat": None,
            "p_value": None,
            "p_value_scientific": "N/A (const)",
            "wilcoxon_stat": None,
            "wilcoxon_p_value": None,
            "cohens_d": None,
            "improvement_pct": round(float(pct_change), 2),
            "delta_pct": round(float(delta_pct), 2),
            "significant_005": False,
            "significant_001": False,
            "is_deterministic": True,
        }

    t_stat, p_val = stats.ttest_rel(vals_a, vals_b)
    w_stat: float | None = None
    w_pval: float | None = None
    try:
        non_zero = diff_vals[np.abs(diff_vals) > 1e-12]
        if len(non_zero) >= 1:
            w_res = stats.wilcoxon(non_zero)
            w_stat = round(float(w_res.statistic), 4)
            w_pval = float(w_res.pvalue)
    except ValueError:
        w_stat = None
        w_pval = None

    d = compute_cohens_d(vals_a, vals_b)
    return {
        "t_stat": round(float(t_stat), 4),
        "p_value": float(p_val),
        "p_value_scientific": f"{p_val:.4e}",
        "wilcoxon_stat": w_stat,
        "wilcoxon_p_value": w_pval,
        "cohens_d": round(float(d), 3),
        "improvement_pct": round(float(pct_change), 2),
        "delta_pct": round(float(delta_pct), 2),
        "significant_005": bool(p_val < 0.05),
        "significant_001": bool(p_val < 0.001),
        "is_deterministic": False,
    }


def _resolve_signal_modes(df: pd.DataFrame) -> list[str]:
    if "signal_mode" not in df.columns:
        return ["default"]
    present = set(df["signal_mode"].astype(str))
    ordered = [m for m in SIGNAL_MODES if m in present]
    extras = sorted(m for m in present if m not in SIGNAL_MODES)
    return ordered + extras


def _filter_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if "signal_mode" not in df.columns or mode == "default":
        return df
    return df[df["signal_mode"] == mode]


def _resolve_algos(df: pd.DataFrame) -> list[str]:
    if "algorithm" not in df.columns:
        return ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    present = set(df["algorithm"].astype(str))
    ordered = [a for a in ALGOS if a in present]
    extras = sorted(a for a in present if a not in ALGOS)
    return ordered + extras


def perform_statistical_tests(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Execute ANOVA, Paired t-test, Wilcoxon, Cohen's d, and 95% CIs per (signal_mode, scenario)."""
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
        "system_avg_wait_s",
        "avg_waiting_time_s",
        "avg_delay_s",
        "mean_queue_veh",
        "throughput_veh_h",
        "mean_cycle_s",
    ]

    for mode in active_modes:
        mode_df = _filter_mode(raw_df, mode)
        test_results["anova_by_mode_scenario"][mode] = {}
        test_results["paired_ttest_vs_fixed_time"][mode] = {}
        test_results["paired_ttest_dqn_vs_q_learning"][mode] = {}
        test_results["confidence_intervals_95"][mode] = {}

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
                if all(float(np.std(g)) < 1e-9 for g in groups):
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
                    test_results["paired_ttest_vs_fixed_time"][mode][sc][competitor][m] = _paired_test_pair(
                        comp_data[m].values,
                        ft_data[m].values,
                        higher_is_better=(m in HIGHER_IS_BETTER),
                    )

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
                    test_results["paired_ttest_dqn_vs_q_learning"][mode][sc][m] = _paired_test_pair(
                        dqn_data[m].values,
                        ql_data[m].values,
                        higher_is_better=(m in HIGHER_IS_BETTER),
                    )
                break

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
    stochastic_total = 0
    total_all = 0
    sig_001 = 0
    sig_005 = 0
    det_count = 0
    non_001_notes: list[str] = []

    for mode, mode_anova in test_results.get("anova_by_mode_scenario", {}).items():
        mode_lbl = SIGNAL_MODE_SHORT.get(mode, mode)
        for sc, sc_lbl in SCENARIO_SHORT.items():
            anova_sc = mode_anova.get(sc, {})
            for m, m_lbl in METRIC_LABELS.items():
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


def _get_col(row: pd.Series, mean_col: str, std_col: str) -> tuple[float, float]:
    return (
        float(row[mean_col]) if mean_col in row and pd.notna(row[mean_col]) else 0.0,
        float(row[std_col]) if std_col in row and pd.notna(row[std_col]) else 0.0,
    )


def generate_markdown_summary_table(
    summary_df: pd.DataFrame,
    test_results: dict[str, Any],
    raw_df: pd.DataFrame | None = None,
    topology: str = "5x3",
) -> str:
    """Produce two clean Markdown summary tables: (1) Traffic Performance, (2) Signal Timing."""
    anova_meta = _summarize_anova_footnotes(test_results)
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
        f"> - Ma tran thuc nghiem: ${n_algos} \\text{{ {algo_unit}}} \\times {n_modes} \\text{{ che do pha}} \\times {n_scens} \\text{{ kich ban}} \\times {n_seeds} \\text{{ seeds}} = {total_runs}$ luot mo phong SUMO ($3{{,}}600\\text{{s/luot}}$, nut giao ${topo_math}$, RTOR `'s'`, `min_green=15s`, `yellow=3s`, doi xe $70\\%$ xe may / $25\\%$ o to / $5\\%$ xe buyt).",
        f"> - **ANOVA tong hop**: **{anova_meta['sig_001']}/{anova_meta['stochastic_total']}** dat $p < 0.001$ va **{anova_meta['sig_005']}/{anova_meta['stochastic_total']}** dat $p < 0.05$ (bo qua {anova_meta['det_count']} bien hang so).",
        "",
        "## Bang 1: Hieu nang giao thong",
        "",
        "| Che do pha | Kich ban | Thuat toan | Sys Wait (s) | Wait qua nut (s) | Delay (s) | Mean Q (veh) | Mean Q (m) | Mean Q (PCU) | Throughput (veh/h) | Hoan thanh (%) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mode in active_modes:
        mode_sub = _filter_mode(summary_df, mode)
        mode_display = SIGNAL_MODE_DISPLAY.get(mode, mode)
        for sc_key, sc_display in SCENARIO_DISPLAY.items():
            sub = mode_sub[mode_sub["scenario"] == sc_key]
            if sub.empty:
                continue
            best_sys = sub["system_avg_wait_s_mean"].min() if "system_avg_wait_s_mean" in sub else None
            best_wait = sub["avg_waiting_time_s_mean"].min() if "avg_waiting_time_s_mean" in sub else None
            best_delay = sub["avg_delay_s_mean"].min() if "avg_delay_s_mean" in sub else None
            best_qv = sub["mean_queue_veh_mean"].min() if "mean_queue_veh_mean" in sub else None
            best_qm = sub["mean_queue_m_mean"].min() if "mean_queue_m_mean" in sub else None
            best_qp = sub["mean_queue_pcu_mean"].min() if "mean_queue_pcu_mean" in sub else None
            best_thru = sub["throughput_veh_h_mean"].max() if "throughput_veh_h_mean" in sub else None
            best_comp = sub["completion_rate_pct_mean"].max() if "completion_rate_pct_mean" in sub else None

            def fmt(val_m: float, val_s: float, best: float | None, prec: int = 1) -> str:
                txt = f"{val_m:.{prec}f} +/- {val_s:.{prec}f}"
                return f"**{txt}**" if (best is not None and np.isclose(val_m, best)) else txt

            for _, row in sub.iterrows():
                lines.append(
                    "| " + " | ".join([
                        mode_display,
                        sc_display,
                        str(row["algorithm"]),
                        fmt(*_get_col(row, "system_avg_wait_s_mean", "system_avg_wait_s_std"), best_sys),
                        fmt(*_get_col(row, "avg_waiting_time_s_mean", "avg_waiting_time_s_std"), best_wait),
                        fmt(*_get_col(row, "avg_delay_s_mean", "avg_delay_s_std"), best_delay),
                        fmt(*_get_col(row, "mean_queue_veh_mean", "mean_queue_veh_std"), best_qv),
                        fmt(*_get_col(row, "mean_queue_m_mean", "mean_queue_m_std"), best_qm),
                        fmt(*_get_col(row, "mean_queue_pcu_mean", "mean_queue_pcu_std"), best_qp),
                        fmt(*_get_col(row, "throughput_veh_h_mean", "throughput_veh_h_std"), best_thru),
                        fmt(*_get_col(row, "completion_rate_pct_mean", "completion_rate_pct_std"), best_comp),
                    ]) + " |"
                )

    lines.extend([
        "",
        "## Bang 2: Dac trung thoi gian tin hieu den thuc te",
        "",
        "| Che do pha | Kich ban | Thuat toan | Pha 0 (s) | Pha 1 (s) | Pha 2 (s) | Pha 3 (s) | Chu ky TB (s) | Chuyen pha | Ty le xanh hieu dung |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for mode in active_modes:
        mode_sub = _filter_mode(summary_df, mode)
        mode_display = SIGNAL_MODE_DISPLAY.get(mode, mode)
        for sc_key, sc_display in SCENARIO_DISPLAY.items():
            sub = mode_sub[mode_sub["scenario"] == sc_key]
            if sub.empty:
                continue
            for _, row in sub.iterrows():
                lines.append(
                    "| " + " | ".join([
                        mode_display,
                        sc_display,
                        str(row["algorithm"]),
                        f"{_get_col(row, 'mean_green_p0_s_mean', 'mean_green_p0_s_std')[0]:.1f} +/- {_get_col(row, 'mean_green_p0_s_mean', 'mean_green_p0_s_std')[1]:.1f}",
                        f"{_get_col(row, 'mean_green_p1_s_mean', 'mean_green_p1_s_std')[0]:.1f} +/- {_get_col(row, 'mean_green_p1_s_mean', 'mean_green_p1_s_std')[1]:.1f}",
                        f"{_get_col(row, 'mean_green_p2_s_mean', 'mean_green_p2_s_std')[0]:.1f} +/- {_get_col(row, 'mean_green_p2_s_mean', 'mean_green_p2_s_std')[1]:.1f}",
                        f"{_get_col(row, 'mean_green_p3_s_mean', 'mean_green_p3_s_std')[0]:.1f} +/- {_get_col(row, 'mean_green_p3_s_mean', 'mean_green_p3_s_std')[1]:.1f}",
                        f"{_get_col(row, 'mean_cycle_s_mean', 'mean_cycle_s_std')[0]:.1f} +/- {_get_col(row, 'mean_cycle_s_mean', 'mean_cycle_s_std')[1]:.1f}",
                        f"{_get_col(row, 'phase_switch_count_mean', 'phase_switch_count_std')[0]:.1f} +/- {_get_col(row, 'phase_switch_count_mean', 'phase_switch_count_std')[1]:.1f}",
                        f"{_get_col(row, 'effective_green_ratio_mean', 'effective_green_ratio_std')[0]:.4f} +/- {_get_col(row, 'effective_green_ratio_mean', 'effective_green_ratio_std')[1]:.4f}",
                    ]) + " |"
                )

    return "\n".join(lines)


def generate_latex_table(
    summary_df: pd.DataFrame,
    test_results: dict[str, Any] | None = None,
    topology: str = "5x3",
    total_runs: int | None = None,
) -> str:
    """Generate two clean publication-ready LaTeX booktabs tables."""
    active_modes = _resolve_signal_modes(summary_df)
    n_algos = int(summary_df["algorithm"].nunique()) if "algorithm" in summary_df.columns else 4
    n_modes = max(1, len(active_modes))
    n_scens = int(summary_df["scenario"].nunique()) if "scenario" in summary_df.columns else 2
    runs_count = total_runs if total_runs is not None else n_algos * n_modes * n_scens * 5
    n_seeds = max(1, runs_count // max(1, n_algos * n_modes * n_scens))
    topo_label = "3x3 RTOR" if topology == "3x3" else ("5x3 RTOR Transfer" if topology == "5x3_transfer" else "5x3 RTOR")
    lbl_base = "3x3" if topology == "3x3" else ("5x3_transfer" if topology == "5x3_transfer" else "5x3")
    sc_tex = {"normal": "S1 (Normal)", "peak": "S2 (Peak)"}
    mode_tex = {"split_4phase": "Split", "symmetric_4phase": "Symmetric"}
    blocks = [(m, sc) for m in active_modes for sc in SCENARIOS]

    footnote_anova = rf"Kiem dinh ANOVA mot yeu to qua {n_algos} cau hinh."
    if test_results:
        anova_meta = _summarize_anova_footnotes(test_results)
        footnote_anova = (
            rf"ANOVA bien ngau nhien: {anova_meta['sig_001']}/{anova_meta['stochastic_total']} dat $p < 0.001$ "
            rf"({anova_meta['sig_005']}/{anova_meta['stochastic_total']} dat $p < 0.05$)."
        )

    latex: list[str] = [
        r"% =============================================================================",
        rf"% BANG 1: HIEU NANG GIAO THONG ({topo_label}, {runs_count} luot mo phong)",
        r"% =============================================================================",
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\small",
        rf"\caption{{Bang hieu nang giao thong tren nut giao SUMO {topo_label} ({n_modes} che do pha $\times$ {n_scens} kich ban $\times$ {n_seeds} seeds, Trung binh $\pm$ Do lech chuan)}}",
        rf"\label{{tab:perf_{lbl_base}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllcccccccc}",
        r"\toprule",
        r"\textbf{Che do} & \textbf{Kich ban}$^{\dagger}$ & \textbf{Thuat toan} & \textbf{Sys Wait (s)} & \textbf{Wait (s)} & \textbf{Delay (s)} & \textbf{Mean Q (veh)} & \textbf{Mean Q (m)} & \textbf{Mean Q (PCU)} & \textbf{Throughput (veh/h)} & \textbf{Hoan thanh (\%)} \\",
        r"\midrule",
    ]

    for block_idx, (mode, sc) in enumerate(blocks):
        sub = _filter_mode(summary_df, mode)
        sub = sub[sub["scenario"] == sc]
        if sub.empty:
            continue
        best_sys = sub["system_avg_wait_s_mean"].min() if "system_avg_wait_s_mean" in sub else None
        best_wait = sub["avg_waiting_time_s_mean"].min() if "avg_waiting_time_s_mean" in sub else None
        best_delay = sub["avg_delay_s_mean"].min() if "avg_delay_s_mean" in sub else None
        best_qv = sub["mean_queue_veh_mean"].min() if "mean_queue_veh_mean" in sub else None
        best_qm = sub["mean_queue_m_mean"].min() if "mean_queue_m_mean" in sub else None
        best_qp = sub["mean_queue_pcu_mean"].min() if "mean_queue_pcu_mean" in sub else None
        best_thru = sub["throughput_veh_h_mean"].max() if "throughput_veh_h_mean" in sub else None
        best_comp = sub["completion_rate_pct_mean"].max() if "completion_rate_pct_mean" in sub else None

        first = True
        for _, row in sub.iterrows():
            m_col = mode_tex.get(mode, mode) if first else ""
            sc_col = sc_tex[sc] if first else ""
            first = False

            def fmt_tex(val_m: float, val_s: float, best: float | None, prec: int = 1) -> str:
                txt = f"{val_m:.{prec}f} $\\pm$ {val_s:.{prec}f}"
                return f"\\textbf{{{txt}}}" if (best is not None and np.isclose(val_m, best)) else txt

            latex.append(
                " & ".join([
                    m_col,
                    sc_col,
                    str(row["algorithm"]),
                    fmt_tex(*_get_col(row, "system_avg_wait_s_mean", "system_avg_wait_s_std"), best_sys),
                    fmt_tex(*_get_col(row, "avg_waiting_time_s_mean", "avg_waiting_time_s_std"), best_wait),
                    fmt_tex(*_get_col(row, "avg_delay_s_mean", "avg_delay_s_std"), best_delay),
                    fmt_tex(*_get_col(row, "mean_queue_veh_mean", "mean_queue_veh_std"), best_qv),
                    fmt_tex(*_get_col(row, "mean_queue_m_mean", "mean_queue_m_std"), best_qm),
                    fmt_tex(*_get_col(row, "mean_queue_pcu_mean", "mean_queue_pcu_std"), best_qp),
                    fmt_tex(*_get_col(row, "throughput_veh_h_mean", "throughput_veh_h_std"), best_thru),
                    fmt_tex(*_get_col(row, "completion_rate_pct_mean", "completion_rate_pct_std"), best_comp),
                ]) + r" \\"
            )
        if block_idx < len(blocks) - 1:
            latex.append(r"\cmidrule{1-11}")

    latex.extend([
        r"\bottomrule",
        rf"\multicolumn{{11}}{{l}}{{\footnotesize $^{{\dagger}}$ {footnote_anova}}} \\",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
        r"% =============================================================================",
        rf"% BANG 2: DAC TRUNG THOI GIAN TIN HIEU DEN THUC TE ({topo_label})",
        r"% =============================================================================",
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\small",
        rf"\caption{{Bang thoi gian tin hieu den thuc te theo tung pha tren nut giao SUMO {topo_label} (Trung binh $\pm$ Do lech chuan)}}",
        rf"\label{{tab:timing_{lbl_base}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllccccccc}",
        r"\toprule",
        r"\textbf{Che do} & \textbf{Kich ban} & \textbf{Thuat toan} & \textbf{Pha 0 (s)} & \textbf{Pha 1 (s)} & \textbf{Pha 2 (s)} & \textbf{Pha 3 (s)} & \textbf{Chu ky TB (s)} & \textbf{Chuyen pha} & \textbf{Ty le xanh hieu dung} \\",
        r"\midrule",
    ])

    for block_idx, (mode, sc) in enumerate(blocks):
        sub = _filter_mode(summary_df, mode)
        sub = sub[sub["scenario"] == sc]
        if sub.empty:
            continue
        first = True
        for _, row in sub.iterrows():
            m_col = mode_tex.get(mode, mode) if first else ""
            sc_col = sc_tex[sc] if first else ""
            first = False
            latex.append(
                " & ".join([
                    m_col,
                    sc_col,
                    str(row["algorithm"]),
                    f"{_get_col(row, 'mean_green_p0_s_mean', 'mean_green_p0_s_std')[0]:.1f} $\\pm$ {_get_col(row, 'mean_green_p0_s_mean', 'mean_green_p0_s_std')[1]:.1f}",
                    f"{_get_col(row, 'mean_green_p1_s_mean', 'mean_green_p1_s_std')[0]:.1f} $\\pm$ {_get_col(row, 'mean_green_p1_s_mean', 'mean_green_p1_s_std')[1]:.1f}",
                    f"{_get_col(row, 'mean_green_p2_s_mean', 'mean_green_p2_s_std')[0]:.1f} $\\pm$ {_get_col(row, 'mean_green_p2_s_mean', 'mean_green_p2_s_std')[1]:.1f}",
                    f"{_get_col(row, 'mean_green_p3_s_mean', 'mean_green_p3_s_std')[0]:.1f} $\\pm$ {_get_col(row, 'mean_green_p3_s_mean', 'mean_green_p3_s_std')[1]:.1f}",
                    f"{_get_col(row, 'mean_cycle_s_mean', 'mean_cycle_s_std')[0]:.1f} $\\pm$ {_get_col(row, 'mean_cycle_s_mean', 'mean_cycle_s_std')[1]:.1f}",
                    f"{_get_col(row, 'phase_switch_count_mean', 'phase_switch_count_std')[0]:.1f} $\\pm$ {_get_col(row, 'phase_switch_count_mean', 'phase_switch_count_std')[1]:.1f}",
                    f"{_get_col(row, 'effective_green_ratio_mean', 'effective_green_ratio_std')[0]:.4f} $\\pm$ {_get_col(row, 'effective_green_ratio_mean', 'effective_green_ratio_std')[1]:.4f}",
                ]) + r" \\"
            )
        if block_idx < len(blocks) - 1:
            latex.append(r"\cmidrule{1-10}")

    latex.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])

    return "\n".join(latex)


def generate_statistical_report_md(test_results: dict[str, Any], topology: str = "5x3") -> str:
    """Produce detailed Markdown report on ANOVA, Paired t-test, Wilcoxon, Cohen's d, and 95% CI."""
    anova_meta = _summarize_anova_footnotes(test_results)
    active_modes = test_results.get("signal_modes", SIGNAL_MODES)
    topo_label = "3x3 RTOR" if topology == "3x3" else ("5x3 RTOR TRANSFER" if topology == "5x3_transfer" else "5x3 RTOR")

    lines = [
        f"# BAO CAO KIEM DINH Y NGHIA THONG KE ({topo_label} STATISTICAL REPORT)",
        "",
        "> **Tieu chuan kiem dinh**: One-Way ANOVA, Paired Student's t-test, Wilcoxon signed-rank, Cohen's d, va 95% CI tren 4 nhom chi so chinh (Thoi gian cho & do tre, Chieu dai hang doi, Thong luong, Thoi gian tin hieu den thuc te).",
        "",
        "## 1. Ket Qua One-Way ANOVA (F-Statistic & P-Value)",
        "",
        f"> **Tong hop**: **{anova_meta['sig_001']}/{anova_meta['stochastic_total']}** dat $p < 0.001$, **{anova_meta['sig_005']}/{anova_meta['stochastic_total']}** dat $p < 0.05$ (bo qua {anova_meta['det_count']} bien hang so).",
        "",
        "| Signal Mode | Kich Ban | Chi So (Metric) | F-Statistic | P-Value | Y Nghia ($p < 0.001$) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]

    for mode in active_modes:
        mode_lbl = SIGNAL_MODE_DISPLAY.get(mode, mode)
        for sc in SCENARIOS:
            sc_name = SCENARIO_DISPLAY[sc]
            anova_sc = test_results.get("anova_by_mode_scenario", {}).get(mode, {}).get(sc, {})
            for m in METRICS_TO_TEST:
                if m not in anova_sc:
                    continue
                res = anova_sc[m]
                if res.get("is_deterministic", False) or res.get("f_stat") is None:
                    lines.append(f"| {mode_lbl} | {sc_name} | {METRIC_LABELS[m]} | N/A (0 var) | N/A | Deterministic |")
                    continue
                sig_lbl = "**p < 0.001**" if res["significant_001"] else ("p < 0.05" if res["significant_005"] else "p >= 0.05")
                lines.append(f"| {mode_lbl} | {sc_name} | {METRIC_LABELS[m]} | {float(res['f_stat']):.2f} | {res['p_value_scientific']} | {sig_lbl} |")

    lines.extend(["", "## 2. Paired Student's t-test & Wilcoxon (Competitors vs Fixed-Time)", ""])
    for comp in [a for a in test_results.get("algorithms", ALGOS) if a != "Fixed-Time"]:
        lines.extend([
            f"### {comp} vs Fixed-Time",
            "",
            "| Signal Mode | Kich Ban | Chi So | Delta (%) | t-Stat | P-Value | Wilcoxon p | Cohen's d | Ket luan |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mode in active_modes:
            mode_lbl = SIGNAL_MODE_DISPLAY.get(mode, mode)
            for sc in SCENARIOS:
                sc_name = SCENARIO_DISPLAY[sc]
                comp_res = test_results.get("paired_ttest_vs_fixed_time", {}).get(mode, {}).get(sc, {}).get(comp, {})
                for m in METRICS_TO_TEST:
                    if m not in comp_res:
                        continue
                    r = comp_res[m]
                    pct = float(r.get("improvement_pct", 0.0))
                    if r.get("is_deterministic", False) or r.get("t_stat") is None:
                        lines.append(f"| {mode_lbl} | {sc_name} | {METRIC_LABELS[m]} | {pct:+.1f}% | N/A | N/A | N/A | N/A | Const |")
                    else:
                        wp = f"{float(r['wilcoxon_p_value']):.4e}" if r.get("wilcoxon_p_value") is not None else "N/A"
                        sig = "**p < 0.05**" if r["significant_005"] else "NS"
                        lines.append(f"| {mode_lbl} | {sc_name} | {METRIC_LABELS[m]} | {pct:+.1f}% | {float(r['t_stat']):.2f} | {r['p_value_scientific']} | {wp} | {float(r['cohens_d']):.2f} | {sig} |")
        lines.append("")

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
    print(f"[Stats] Saved {json_path}")

    report_md = generate_statistical_report_md(test_results, topology=args.topology)
    report_path = os.path.join(out_dir, "statistical_test_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md + "\n")
    print(f"[Stats] Saved {report_path}")

    md_table = generate_markdown_summary_table(summary_df, test_results, raw_df=raw_df, topology=args.topology)
    md_path = os.path.join(out_dir, "summary_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_table + "\n")
    print(f"[Stats] Saved {md_path}")

    tex_table = generate_latex_table(summary_df, test_results=test_results, topology=args.topology, total_runs=len(raw_df))
    tex_path = os.path.join(out_dir, "summary_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_table + "\n")
    print(f"[Stats] Saved {tex_path}")


if __name__ == "__main__":
    main()
