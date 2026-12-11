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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.run_benchmark import SUMMARY_METRIC_COLS, _aggregate_summary_df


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
    files = _collect_files(inputs)
    if not files:
        raise FileNotFoundError(f"No CSV shard files matched: {inputs}")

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
