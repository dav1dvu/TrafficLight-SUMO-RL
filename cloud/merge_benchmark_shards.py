"""Merge Sharded Benchmark / Fundamental Diagram CSVs from GitHub Actions Matrix.

Supports merging:
  1. Benchmark raw shards (`--mode benchmark`): merges raw CSV shards, deduplicates,
     sorts deterministically, writes combined raw CSV and aggregated summary CSV.
  2. Peak dynamics shards (`--mode dynamics`): merges step-level peak_dynamics CSV shards.
  3. Fundamental Diagram shards (`--mode fd`): merges fd_raw_*.csv shards cleanly.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd
from typing import Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SUMMARY_METRIC_COLS = [
    "avg_waiting_time_s",
    "in_network_avg_wait_s",
    "avg_delay_s",
    "mean_queue_veh",
    "peak_queue_veh",
    "mean_queue_m",
    "peak_queue_m",
    "mean_queue_pcu",
    "peak_queue_pcu",
    "throughput_veh_h",
    "completed_trips",
    "completion_rate_pct",
    "max_waiting_time_s",
    "p95_waiting_time_s",
    "total_co2_kg",
    "avg_co2_mg_per_veh",
    "co2_motorcycle_g",
    "co2_car_g",
    "co2_bus_g",
    "total_fuel_ml",
    "fuel_motorcycle_ml",
    "fuel_car_ml",
    "fuel_bus_ml",
    "inference_time_mean_ms",
    "inference_time_p95_ms",
    "inference_time_max_ms",
    "fairness_index_s",
    "wait_n_s",
    "wait_s_s",
    "wait_e_s",
    "wait_w_s",
    "phase_switch_count",
    "effective_green_ratio",
    "pending_vehicles_end",
    "mean_depart_delay_s",
    "system_avg_wait_s",
    "system_total_delay_s",
    "system_mean_queue_veh",
    "collisions",
    "teleports",
]


def _aggregate_summary_df(
    raw_df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
    sort_orders: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Aggregate raw run metrics into mean, std, and display columns."""
    high_prec_cols = {
        "effective_green_ratio",
        "total_co2_kg",
        "inference_time_mean_ms",
        "inference_time_p95_ms",
        "inference_time_max_ms",
    }
    summary_rows: list[dict[str, Any]] = []
    for keys, group in raw_df.groupby(group_cols):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row: dict[str, Any] = dict(zip(group_cols, key_tuple))
        row["runs"] = len(group)
        for m in metric_cols:
            if m not in group.columns:
                continue
            mean_val = float(group[m].mean())
            std_val = float(group[m].std(ddof=1)) if len(group) > 1 else 0.0
            prec = 4 if m in high_prec_cols else 2
            row[f"{m}_mean"] = round(mean_val, prec)
            row[f"{m}_std"] = round(std_val, prec)
            row[f"{m}_display"] = f"{mean_val:.{prec}f} ± {std_val:.{prec}f}"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    rank_cols: list[str] = []
    for col, order_map in sort_orders.items():
        rank_col = f"__{col}_rank"
        summary_df[rank_col] = summary_df[col].map(order_map)
        rank_cols.append(rank_col)
    if rank_cols:
        summary_df = summary_df.sort_values(by=rank_cols).drop(columns=rank_cols)
    return summary_df


def _collect_files(pattern_or_paths: list[str]) -> list[str]:
    files: list[str] = []
    for item in pattern_or_paths:
        matched = sorted(glob.glob(item, recursive=True))
        if matched:
            files.extend(matched)
        elif os.path.isfile(item):
            files.append(item)
    return sorted(dict.fromkeys(files))


def merge_benchmark_shards(
    inputs: list[str],
    output_raw: str,
    output_summary: str | None = None,
) -> pd.DataFrame:
    """Merge raw benchmark CSV shards and optionally compute aggregated summary CSV."""
    files = [
        f
        for f in _collect_files(inputs)
        if not os.path.basename(f).endswith(("_summary.csv", "_peak_dynamics.csv"))
    ]
    if not files:
        raise FileNotFoundError(f"No raw benchmark CSV shard files matched: {inputs}")

    dfs = [pd.read_csv(f) for f in files if os.path.getsize(f) > 0]
    dfs = [d for d in dfs if not d.empty]
    if not dfs:
        raise ValueError("All matched benchmark shard CSVs were empty.")

    merged = pd.concat(dfs, ignore_index=True)
    dedup_cols = [c for c in ("topology", "transfer_mode", "signal_mode", "scenario", "algorithm", "seed") if c in merged.columns]
    if dedup_cols:
        merged = merged.drop_duplicates(subset=dedup_cols, keep="last")
        merged = merged.sort_values(dedup_cols).reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_raw)), exist_ok=True)
    merged.to_csv(output_raw, index=False)
    print(f"[Merge] Merged {len(files)} shard(s) ({len(merged)} rows) -> {output_raw}")

    if output_summary:
        group_cols = [c for c in ("signal_mode", "scenario", "algorithm") if c in merged.columns]
        avail_metrics = [c for c in SUMMARY_METRIC_COLS if c in merged.columns]
        summary_df = _aggregate_summary_df(
            raw_df=merged,
            group_cols=group_cols,
            metric_cols=avail_metrics,
            sort_orders={},
        )
        os.makedirs(os.path.dirname(os.path.abspath(output_summary)), exist_ok=True)
        summary_df.to_csv(output_summary, index=False)
        print(f"[Merge] Saved aggregated summary ({len(summary_df)} rows) -> {output_summary}")

    return merged


def merge_generic_shards(
    inputs: list[str],
    output_csv: str,
    sort_cols: list[str],
) -> pd.DataFrame:
    """Merge dynamics or Fundamental Diagram CSV shards."""
    files = _collect_files(inputs)
    if not files:
        print(f"[Merge] No files matched {inputs}; skipping {output_csv}.")
        return pd.DataFrame()

    dfs = [pd.read_csv(f) for f in files if os.path.getsize(f) > 0]
    dfs = [d for d in dfs if not d.empty]
    if not dfs:
        print(f"[Merge] Matched shard files were empty; skipping {output_csv}.")
        return pd.DataFrame()

    merged = pd.concat(dfs, ignore_index=True)
    valid_sort = [c for c in sort_cols if c in merged.columns]
    if valid_sort:
        merged = merged.drop_duplicates(subset=valid_sort, keep="last")
        merged = merged.sort_values(valid_sort).reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    merged.to_csv(output_csv, index=False)
    print(f"[Merge] Merged {len(files)} shard(s) ({len(merged)} rows) -> {output_csv}")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge sharded CSV outputs from GitHub Actions Matrix.")
    parser.add_argument("--mode", choices=["benchmark", "dynamics", "fd"], default="benchmark")
    parser.add_argument("--inputs", nargs="+", required=True, help="Glob patterns or file paths of shard CSVs.")
    parser.add_argument("--output-raw", required=True, help="Output merged CSV path.")
    parser.add_argument("--output-summary", default=None, help="Optional output summary CSV path (benchmark mode).")
    args = parser.parse_args()

    if args.mode == "benchmark":
        merge_benchmark_shards(args.inputs, args.output_raw, args.output_summary)
    elif args.mode == "dynamics":
        merge_generic_shards(args.inputs, args.output_raw, ["signal_mode", "algorithm", "scenario", "seed", "step_time"])
    else:
        merge_generic_shards(args.inputs, args.output_raw, ["topology", "algo", "signal_mode", "demand_veh_h", "seed", "window_t"])


if __name__ == "__main__":
    main()
