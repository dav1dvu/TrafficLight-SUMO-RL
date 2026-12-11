"""Statistical Signal Mode Selector for Base 3x3 RTOR Intersection (Step 1).

Reads 20-run Fixed-Time benchmark results (`split_4phase` vs `symmetric_4phase`
across `normal` and `peak` scenarios × 5 seeds), runs paired Student t-test
and Wilcoxon signed-rank test, computes Cohen's d & 95% CI, and selects the
winning signal mode (`BEST_SIGNAL_MODE`) for downstream RL training & transfer.

Outputs:
  - results/3x3/best_signal_mode.json
  - results/3x3/signal_mode_selection_report.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

KEY_METRICS = [
    ("system_avg_wait_s", False, "System Avg Wait (s)"),
    ("avg_delay_s", False, "Avg Delay / Time Loss (s)"),
    ("throughput_veh_h", True, "Throughput (veh/h)"),
    ("completion_rate_pct", True, "Completion Rate (%)"),
]


def _cohens_d_paired(diff: np.ndarray) -> float:
    """Compute paired Cohen's d = mean(diff) / std(diff, ddof=1)."""
    if len(diff) < 2:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-9:
        return 0.0
    return float(np.mean(diff)) / sd


def _ci95(vals: np.ndarray) -> tuple[float, float]:
    n = len(vals)
    if n <= 1:
        m = float(np.mean(vals)) if n == 1 else 0.0
        return m, m
    m = float(np.mean(vals))
    se = float(np.std(vals, ddof=1)) / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return m - t_crit * se, m + t_crit * se


def select_best_signal_mode(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Compare split_4phase vs symmetric_4phase on Fixed-Time 3x3 runs and pick the winner."""
    required_modes = {"split_4phase", "symmetric_4phase"}
    present_modes = set(raw_df["signal_mode"].astype(str))
    if not required_modes.issubset(present_modes):
        raise ValueError(
            f"Expected both {sorted(required_modes)} in signal_mode column, got {sorted(present_modes)}"
        )

    ft_df = raw_df[raw_df["algorithm"] == "Fixed-Time"].copy() if "algorithm" in raw_df.columns else raw_df.copy()
    scenarios = sorted(set(ft_df["scenario"].astype(str)))

    by_scenario: dict[str, dict[str, Any]] = {}
    for sc in scenarios:
        sc_df = ft_df[ft_df["scenario"] == sc]
        sp = sc_df[sc_df["signal_mode"] == "split_4phase"].sort_values("seed")
        sy = sc_df[sc_df["signal_mode"] == "symmetric_4phase"].sort_values("seed")
        if len(sp) != len(sy) or len(sp) == 0:
            raise ValueError(f"Unpaired or empty data for scenario '{sc}': split={len(sp)}, sym={len(sy)}")

        sc_metrics: dict[str, Any] = {}
        for col, higher_is_better, _label in KEY_METRICS:
            v_sp = sp[col].to_numpy(dtype=np.float64)
            v_sy = sy[col].to_numpy(dtype=np.float64)
            diff = v_sy - v_sp  # symmetric - split
            sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
            if sd < 1e-9:
                t_stat, p_ttest, p_wilcoxon, d_val = None, None, None, 0.0
            else:
                t_val, p_val = stats.ttest_rel(v_sy, v_sp)
                t_stat = round(float(t_val), 4)
                p_ttest = float(p_val)
                try:
                    _, p_w = stats.wilcoxon(v_sy, v_sp)
                    p_wilcoxon = float(p_w)
                except ValueError:
                    p_wilcoxon = None
                d_val = round(_cohens_d_paired(diff), 3)

            m_sp, m_sy = float(np.mean(v_sp)), float(np.mean(v_sy))
            ci_sp = _ci95(v_sp)
            ci_sy = _ci95(v_sy)
            winner = (
                "symmetric"
                if ((m_sy > m_sp) if higher_is_better else (m_sy < m_sp))
                else "split"
            )
            sc_metrics[col] = {
                "split_mean": round(m_sp, 3),
                "split_std": round(float(np.std(v_sp, ddof=1)) if len(v_sp) > 1 else 0.0, 3),
                "split_ci95": [round(ci_sp[0], 3), round(ci_sp[1], 3)],
                "symmetric_mean": round(m_sy, 3),
                "symmetric_std": round(float(np.std(v_sy, ddof=1)) if len(v_sy) > 1 else 0.0, 3),
                "symmetric_ci95": [round(ci_sy[0], 3), round(ci_sy[1], 3)],
                "delta_sym_minus_split": round(m_sy - m_sp, 3),
                "t_stat": t_stat,
                "p_ttest": p_ttest,
                "p_wilcoxon": p_wilcoxon,
                "cohens_d": d_val,
                "winner": winner,
            }
        by_scenario[sc] = sc_metrics

    # Overall paired decision across all scenario-seed pairs (primary metric: lowest system_avg_wait_s)
    merged = pd.merge(
        ft_df[ft_df["signal_mode"] == "split_4phase"],
        ft_df[ft_df["signal_mode"] == "symmetric_4phase"],
        on=["scenario", "seed"],
        suffixes=("_split", "_sym"),
    )
    overall_split_wait = float(merged["system_avg_wait_s_split"].mean())
    overall_sym_wait = float(merged["system_avg_wait_s_sym"].mean())
    overall_split_delay = float(merged["avg_delay_s_split"].mean())
    overall_sym_delay = float(merged["avg_delay_s_sym"].mean())
    overall_split_thru = float(merged["throughput_veh_h_split"].mean())
    overall_sym_thru = float(merged["throughput_veh_h_sym"].mean())

    diff_wait_all = (merged["system_avg_wait_s_sym"] - merged["system_avg_wait_s_split"]).to_numpy(dtype=np.float64)
    if float(np.std(diff_wait_all, ddof=1)) > 1e-9:
        t_all, p_all = stats.ttest_rel(merged["system_avg_wait_s_sym"], merged["system_avg_wait_s_split"])
        try:
            _, pw_all = stats.wilcoxon(merged["system_avg_wait_s_sym"], merged["system_avg_wait_s_split"])
            pw_all_val: float | None = float(pw_all)
        except ValueError:
            pw_all_val = None
        t_all_val: float | None = round(float(t_all), 4)
        p_all_val: float | None = float(p_all)
    else:
        t_all_val, p_all_val, pw_all_val = None, None, None

    if abs(overall_sym_wait - overall_split_wait) > 1e-6:
        best_mode = "symmetric" if overall_sym_wait < overall_split_wait else "split"
    elif abs(overall_sym_delay - overall_split_delay) > 1e-6:
        best_mode = "symmetric" if overall_sym_delay < overall_split_delay else "split"
    else:
        best_mode = "symmetric" if overall_sym_thru >= overall_split_thru else "split"

    best_program = "symmetric_4phase" if best_mode == "symmetric" else "split_4phase"

    return {
        "best_signal_mode": best_mode,
        "best_program_id": best_program,
        "num_paired_runs": int(len(merged)),
        "overall": {
            "split_system_avg_wait_s": round(overall_split_wait, 3),
            "symmetric_system_avg_wait_s": round(overall_sym_wait, 3),
            "split_avg_delay_s": round(overall_split_delay, 3),
            "symmetric_avg_delay_s": round(overall_sym_delay, 3),
            "split_throughput_veh_h": round(overall_split_thru, 2),
            "symmetric_throughput_veh_h": round(overall_sym_thru, 2),
            "paired_t_stat_wait": t_all_val,
            "paired_p_ttest_wait": p_all_val,
            "paired_p_wilcoxon_wait": pw_all_val,
            "cohens_d_wait": round(_cohens_d_paired(diff_wait_all), 3),
        },
        "by_scenario": by_scenario,
    }


def format_selection_report(summary: dict[str, Any]) -> str:
    """Format statistical signal mode selection report in Markdown."""
    ov = summary["overall"]
    lines = [
        "# BAO CAO LUA CHON CHE DO PHA DEN TOT NHAT TREN NGA TU GOC 3x3 RTOR (BUOC 1)",
        "",
        f"- **Ket luan (`BEST_SIGNAL_MODE`)**: **`{summary['best_signal_mode']}`** (`{summary['best_program_id']}`)",
        f"- **So cap ghep doi (scenario x seed)**: `{summary['num_paired_runs']}` cap ({summary['num_paired_runs'] * 2} luot Fixed-Time 3x3)",
        f"- **System Avg Wait TB toan cuc**: `split={ov['split_system_avg_wait_s']:.2f}s` vs `symmetric={ov['symmetric_system_avg_wait_s']:.2f}s` "
        f"($t={ov['paired_t_stat_wait']}$, $p={ov['paired_p_ttest_wait']}$, Wilcoxon $p={ov['paired_p_wilcoxon_wait']}$, Cohen's $d={ov['cohens_d_wait']}$)",
        "",
        "## Chi Tiet Theo Kich Ban",
        "",
        "| Scenario | Metric | Split (Mean ± Std) | Symmetric (Mean ± Std) | Delta (Sym - Split) | Paired p (t-test) | Wilcoxon p | Cohen's d | Winner |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sc, sc_data in summary["by_scenario"].items():
        for col, _hib, label in KEY_METRICS:
            m = sc_data[col]
            p_t = f"{m['p_ttest']:.4e}" if m["p_ttest"] is not None else "N/A"
            p_w = f"{m['p_wilcoxon']:.4e}" if m["p_wilcoxon"] is not None else "N/A"
            lines.append(
                f"| `{sc}` | {label} | {m['split_mean']:.2f} ± {m['split_std']:.2f} | "
                f"{m['symmetric_mean']:.2f} ± {m['symmetric_std']:.2f} | {m['delta_sym_minus_split']:+.2f} | "
                f"{p_t} | {p_w} | {m['cohens_d']:.3f} | **{m['winner']}** |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Select best Fixed-Time signal mode on 3x3 RTOR.")
    parser.add_argument(
        "--input-csv",
        type=str,
        default="results/3x3/fixed_time_mode_selection.csv",
        help="Input raw CSV from Fixed-Time 3x3 benchmark.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="results/3x3/best_signal_mode.json",
        help="Output JSON decision file.",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default="results/3x3/signal_mode_selection_report.md",
        help="Output Markdown report.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input_csv):
        print(f"[Error] Input CSV not found: {args.input_csv}", file=sys.stderr)
        sys.exit(1)

    raw_df = pd.read_csv(args.input_csv)
    summary = select_best_signal_mode(raw_df)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_md)), exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.write(format_selection_report(summary))

    print(
        f"[SelectMode] BEST_SIGNAL_MODE={summary['best_signal_mode']} "
        f"({summary['best_program_id']}) | JSON -> {args.output_json}"
    )


if __name__ == "__main__":
    main()
