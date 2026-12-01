"""Publication-Quality Traffic Signal Control Visualization Suite (5x2 RTOR).

Generates 8 core comparison figures at DPI=300 in results/figures/ and syncs
each file to latex/Hinhve/:
  1. fig1_waiting_time_delay_comparison.png
  2. fig2_queue_length_comparison.png
  3. fig3_max_p95_waiting_time.png
  4. fig4_throughput_co2_comparison.png
  5. fig5_dynamic_wave_and_peak_dynamics.png
  6. fig6_rl_learning_curves_comparison.png
  7. fig7_rl_inference_time_comparison.png
  8. fig8_radar_and_switching_tradeoff.png
"""

from __future__ import annotations

import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as scipy_stats

ALGO_COLORS = {
    "Fixed-Time": "#708090",
    "Max-Pressure": "#1f77b4",
    "Q-Learning": "#ff7f0e",
    "DQN": "#2ca02c",
}

ALGOS = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
SCENARIOS = ["normal", "peak", "asym", "dynamic_wave"]

SCENARIO_LABELS = {
    "normal": "S1: Normal\n(8,000 veh/h)",
    "peak": "S2: Peak\n(14,800 veh/h)",
    "asym": "S3: Asym\n(12,000, 55/45)",
    "dynamic_wave": "S4: Dynamic Wave\n(4x900s)",
}

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
LATEX_IMG_DIR = os.path.join(PROJECT_ROOT, "latex", "Hinhve")


STALE_FIGURES = [
    "fig2_queue_length_distribution.png",
    "fig3_peak_queue_dynamics.png",
    "fig4_throughput_co2_tradeoff.png",
    "fig5_rl_learning_curves.png",
    "fig6_benchmark_waiting_time.png",
    "fig7_queue_dynamics_peak.png",
    "fig8_co2_fuel_tradeoff.png",
    "fig9_radar_tradeoff.png",
    "fig10_switching_and_effective_green.png",
]


def cleanup_stale_figures() -> None:
    """Remove legacy stale 4x2 PNG files from results/figures/ and latex/Hinhve/."""
    for folder in (FIGURES_DIR, LATEX_IMG_DIR):
        for fname in STALE_FIGURES:
            fpath = os.path.join(folder, fname)
            if os.path.exists(fpath):
                os.remove(fpath)
                print(f"[Visualization] Removed stale figure: {fpath}")


def setup_plot_style() -> None:
    """Configure matplotlib global typography and layout styles."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "figure.titlesize": 13.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })


def save_and_sync_figure(fig: plt.Figure, filename: str) -> None:
    """Save figure to results/figures/ and sync to latex/Hinhve/."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(LATEX_IMG_DIR, exist_ok=True)

    dest_results = os.path.join(FIGURES_DIR, filename)
    dest_latex = os.path.join(LATEX_IMG_DIR, filename)

    fig.savefig(dest_results, dpi=300, bbox_inches="tight")
    shutil.copyfile(dest_results, dest_latex)
    plt.close(fig)
    print(f"[Visualization] Saved & Synced: {filename}")


def _ci95_margin(vals: np.ndarray) -> float:
    """Compute 95% CI half-width using Student-t distribution."""
    n = len(vals)
    if n <= 1:
        return 0.0
    se = float(np.std(vals, ddof=1)) / np.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    return t_crit * se


def _grouped_bar_with_ci(
    ax: plt.Axes,
    raw_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    legend_loc: str = "upper left",
) -> None:
    """Plot grouped bar chart across 4 scenarios and 4 algorithms with 95% CI error bars."""
    indices = np.arange(len(SCENARIOS))
    bar_width = 0.19

    for i, algo in enumerate(ALGOS):
        pos = indices + (i - (len(ALGOS) - 1) / 2) * bar_width
        means = []
        errs = []
        for sc in SCENARIOS:
            vals = raw_df[(raw_df["scenario"] == sc) & (raw_df["algorithm"] == algo)][metric].values
            means.append(float(np.mean(vals)) if len(vals) else 0.0)
            errs.append(_ci95_margin(vals))

        ax.bar(
            pos,
            means,
            yerr=errs,
            width=bar_width,
            label=algo,
            color=ALGO_COLORS[algo],
            edgecolor="black",
            linewidth=0.7,
            capsize=3,
            alpha=0.9,
            zorder=3,
        )

    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(indices)
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in SCENARIOS])
    ax.legend(loc=legend_loc, frameon=True, framealpha=0.9)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)


def plot_fig1_waiting_time_and_delay(raw_df: pd.DataFrame) -> None:
    """Figure 1: System Avg Wait, Departed Wait, In-Network Wait, and Time Loss Delay (95% CI)."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    _grouped_bar_with_ci(
        axes[0, 0], raw_df, "system_avg_wait_s",
        "System Avg Wait (s)", "(a) System-Wide Avg Wait (incl. Pending/Depart Delay, 95% CI)",
    )
    _grouped_bar_with_ci(
        axes[0, 1], raw_df, "avg_waiting_time_s",
        "Departed Vehicle Wait (s)", "(b) Departed Vehicle Waiting Time (95% CI)",
    )
    _grouped_bar_with_ci(
        axes[1, 0], raw_df, "in_network_avg_wait_s",
        "In-Network Avg Wait (s)", "(c) In-Network Waiting Time (1 Hz, 95% CI)",
    )
    _grouped_bar_with_ci(
        axes[1, 1], raw_df, "avg_delay_s",
        "Average Time Loss Delay (s)", "(d) SUMO Time Loss Delay (95% CI)",
    )
    fig.tight_layout()
    save_and_sync_figure(fig, "fig1_waiting_time_delay_comparison.png")


def plot_fig2_queue_length_comparison(raw_df: pd.DataFrame) -> None:
    """Figure 2: Queue Length Distributions in Vehicles, Meters, and PCU."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))
    palette = [ALGO_COLORS[a] for a in ALGOS]
    x_labels = [SCENARIO_LABELS[s] for s in SCENARIOS]

    panels = [
        (ax1, "mean_queue_veh", "Mean Queue Length (vehicles)", "(a) Mean Queue (Vehicles)"),
        (ax2, "mean_queue_m", "Mean Queue Length (meters)", "(b) Physical Queue Length (Meters)"),
        (ax3, "mean_queue_pcu", "Mean Queue Length (PCU)", "(c) PCU-Weighted Queue (0.25/1.0/2.0)"),
    ]
    for ax, col, ylabel, title in panels:
        sns.boxplot(
            data=raw_df,
            x="scenario",
            y=col,
            hue="algorithm",
            order=SCENARIOS,
            hue_order=ALGOS,
            palette=palette,
            ax=ax,
            boxprops={"alpha": 0.85},
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(SCENARIOS)))
        ax.set_xticklabels(x_labels)
        ax.legend(loc="upper left", frameon=True, framealpha=0.9)
        ax.set_ylim(bottom=0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig2_queue_length_comparison.png")


def plot_fig3_max_p95_waiting_time(raw_df: pd.DataFrame) -> None:
    """Figure 3: Tail Waiting Time Comparison (P95 and Max Waiting Time)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    _grouped_bar_with_ci(
        ax1, raw_df, "p95_waiting_time_s",
        "95th Percentile Waiting Time (s)", "(a) P95 Waiting Time Across Scenarios (95% CI)",
    )
    _grouped_bar_with_ci(
        ax2, raw_df, "max_waiting_time_s",
        "Maximum Waiting Time (s)", "(b) Maximum Waiting Time Across Scenarios (95% CI)",
    )
    fig.tight_layout()
    save_and_sync_figure(fig, "fig3_max_p95_waiting_time.png")


def plot_fig4_throughput_co2_comparison(raw_df: pd.DataFrame) -> None:
    """Figure 4: Intersection Throughput and 3-Class Decomposed CO2 Emissions."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    _grouped_bar_with_ci(
        ax1, raw_df, "throughput_veh_h",
        "Throughput (vehicles / hour)", "(a) Intersection Throughput (3,600s Window)",
        legend_loc="lower right",
    )

    mean_by_algo = raw_df.groupby("algorithm").mean(numeric_only=True).reindex(ALGOS)
    x = np.arange(len(ALGOS))
    bar_width = 0.42

    moto_kg = mean_by_algo["co2_motorcycle_g"] / 1000.0
    car_kg = mean_by_algo["co2_car_g"] / 1000.0
    bus_kg = mean_by_algo["co2_bus_g"] / 1000.0

    ax2.bar(x, moto_kg, bar_width, label="Motorcycles (80%)", color="#4682b4", edgecolor="black", linewidth=0.7)
    ax2.bar(x, car_kg, bar_width, bottom=moto_kg, label="Passenger Cars (15%)", color="#ff7f0e", edgecolor="black", linewidth=0.7)
    ax2.bar(x, bus_kg, bar_width, bottom=moto_kg + car_kg, label="Buses (5%)", color="#d62728", edgecolor="black", linewidth=0.7)

    for i in range(len(ALGOS)):
        tot_kg = float(moto_kg.iloc[i] + car_kg.iloc[i] + bus_kg.iloc[i])
        mg_per_veh = float(mean_by_algo["avg_co2_mg_per_veh"].iloc[i])
        ax2.annotate(
            f"{tot_kg:.1f} kg\n({mg_per_veh:,.0f} mg/veh)",
            xy=(x[i], tot_kg),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax2.set_ylabel("Mean Cumulative CO2 Emissions (kg / 3,600s)")
    ax2.set_title("(b) 3-Class CO2 Breakdown & Per-Vehicle Intensity", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ALGOS)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax2.set_ylim(0, float((moto_kg + car_kg + bus_kg).max()) * 1.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig4_throughput_co2_comparison.png")


def plot_fig5_dynamic_wave_and_peak_dynamics(
    peak_df: pd.DataFrame | None,
    wave_df: pd.DataFrame | None,
) -> None:
    """Figure 5: 3,600s Queue Evolution in S2 Peak and S4 Dynamic Wave."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    if peak_df is not None:
        for algo in ALGOS:
            sub = peak_df[peak_df["algorithm"] == algo].sort_values("step_time")
            if sub.empty:
                continue
            lw = 2.0 if algo in ("Max-Pressure", "DQN") else 1.4
            ax1.plot(sub["step_time"], sub["total_queue_m"], label=algo, color=ALGO_COLORS[algo], linewidth=lw, alpha=0.9)
    ax1.set_ylabel("Physical Queue Length (m)")
    ax1.set_title("(a) S2 Peak (14,800 veh/h) 3,600s Queue Evolution (seed=42)", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True)
    ax1.set_ylim(bottom=0)

    if wave_df is not None:
        for algo in ALGOS:
            sub = wave_df[wave_df["algorithm"] == algo].sort_values("step_time")
            if sub.empty:
                continue
            lw = 2.0 if algo in ("Max-Pressure", "DQN") else 1.4
            ax2.plot(sub["step_time"], sub["total_queue_m"], label=algo, color=ALGO_COLORS[algo], linewidth=lw, alpha=0.9)

    for boundary, label_txt in [(900, "900s: Peak\n(14.8k)"), (1800, "1800s: Asym\n(12.0k)"), (2700, "2700s: Recovery\n(6.4k)")]:
        ax2.axvline(x=boundary, color="#333333", linestyle=":", linewidth=1.3)
        ax2.text(
            boundary + 25,
            ax2.get_ylim()[1] * 0.88 if ax2.get_ylim()[1] > 0 else 50,
            label_txt,
            fontsize=8.5,
            color="#222222",
            verticalalignment="top",
        )

    ax2.set_xlabel("Simulation Time (seconds)")
    ax2.set_ylabel("Physical Queue Length (m)")
    ax2.set_title("(b) S4 Dynamic Wave (8k -> 14.8k -> 12k -> 6.4k veh/h) 15-Min Regime Transitions (seed=42)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True)
    ax2.set_ylim(bottom=0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig5_dynamic_wave_and_peak_dynamics.png")


def plot_fig6_rl_learning_curves(train_df: pd.DataFrame) -> None:
    """Figure 6: Fair RL Learning Curves Comparison (Q-Learning vs DQN)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5))

    configs = [
        ("Q-Learning", 0, "Tabular Q-Learning"),
        ("DQN", 1, "Deep Q-Network"),
    ]

    for algo, col_idx, algo_label in configs:
        sub = train_df[train_df["agent"] == algo].sort_values("episode")
        ax_rew = axes[0, col_idx]
        ax_wait = axes[1, col_idx]
        if sub.empty:
            continue

        subtitle = f"{algo_label} ({len(sub)} Episodes, 4-Scenario Cycle)"
        color = ALGO_COLORS[algo]
        episodes = sub["episode"]
        rewards = sub["cumulative_reward"]
        waits = sub["avg_waiting_time"]

        win = 4
        rolling_rew = rewards.rolling(window=win, min_periods=1).mean()
        rolling_wait = waits.rolling(window=win, min_periods=1).mean()

        ax_rew.plot(episodes, rewards, color=color, alpha=0.3, linestyle="--", linewidth=1.1, label="Episode Raw")
        ax_rew.plot(episodes, rolling_rew, color=color, linewidth=2.2, label=f"MA-{win} Trend")
        ax_rew.set_title(subtitle, fontweight="bold")
        ax_rew.set_ylabel("Cumulative Episode Reward")
        ax_rew.legend(loc="lower right", frameon=True)

        ax_wait.plot(episodes, waits, color=color, alpha=0.3, linestyle="--", linewidth=1.1, label="Episode Raw")
        ax_wait.plot(episodes, rolling_wait, color=color, linewidth=2.2, label=f"MA-{win} Trend")
        if "val_system_avg_wait_s" in sub.columns:
            val_sub = sub[sub["val_system_avg_wait_s"] > 0].drop_duplicates(subset=["val_system_avg_wait_s", "grad_steps"])
            if not val_sub.empty:
                ax_wait.plot(
                    val_sub["episode"],
                    val_sub["val_system_avg_wait_s"],
                    color="black",
                    marker="o",
                    markersize=5,
                    linewidth=1.4,
                    linestyle="-.",
                    label="Val System Wait (s)",
                )
        ax_wait.set_xlabel("Training Episode")
        ax_wait.set_ylabel("Waiting Time (s)")
        ax_wait.legend(loc="upper right", frameon=True)

    fig.suptitle("RL Training Convergence Comparison (Q-Learning vs Dueling Double-DQN, min_green=15s)", fontweight="bold", y=1.01)
    fig.tight_layout()
    save_and_sync_figure(fig, "fig6_rl_learning_curves_comparison.png")


def plot_fig7_rl_inference_time(raw_df: pd.DataFrame) -> None:
    """Figure 7: Decision Inference Time Comparison (Mean, P95, and Distribution)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    stats_by_algo = raw_df.groupby("algorithm").agg({
        "inference_time_mean_ms": ["mean", "std"],
        "inference_time_p95_ms": "mean",
        "inference_time_max_ms": "mean",
    }).reindex(ALGOS)

    x = np.arange(len(ALGOS))
    bar_w = 0.34
    mean_vals = stats_by_algo[("inference_time_mean_ms", "mean")].values
    mean_errs = stats_by_algo[("inference_time_mean_ms", "std")].values
    p95_vals = stats_by_algo[("inference_time_p95_ms", "mean")].values

    bars1 = ax1.bar(x - bar_w / 2, mean_vals, yerr=mean_errs, width=bar_w, label="Mean Latency (ms)", color="#1f77b4", edgecolor="black", capsize=3, alpha=0.9)
    bars2 = ax1.bar(x + bar_w / 2, p95_vals, width=bar_w, label="P95 Latency (ms)", color="#ff7f0e", edgecolor="black", alpha=0.9)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax1.annotate(
            f"{h:.3f}",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(ALGOS)
    ax1.set_ylabel("Inference Time per Decision (ms)")
    ax1.set_title("(a) Mean and P95 Decision Inference Latency", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True)
    ax1.set_ylim(0, max(float(np.max(p95_vals)), float(np.max(mean_vals))) * 1.25)

    palette = [ALGO_COLORS[a] for a in ALGOS]
    sns.boxplot(data=raw_df, x="algorithm", y="inference_time_mean_ms", order=ALGOS, palette=palette, hue="algorithm", legend=False, ax=ax2)
    ax2.set_yscale("log")
    ax2.set_xlabel("")
    ax2.set_ylabel("Mean Inference Time per Run (ms, log scale)")
    ax2.set_title("(b) Inference Time Distribution (O(1) Lookup vs. Neural MLP)", fontweight="bold")

    fig.tight_layout()
    save_and_sync_figure(fig, "fig7_rl_inference_time_comparison.png")


def plot_fig8_radar_and_switching_tradeoff(raw_df: pd.DataFrame) -> None:
    """Figure 8: 6-Axis Multi-Objective Radar and Effective Green Ratio Trade-Off."""
    fig = plt.figure(figsize=(15.5, 6.5))
    ax_rad = fig.add_subplot(1, 2, 1, polar=True)
    ax_eg = fig.add_subplot(1, 2, 2)

    categories = [
        "Waiting Time\nEfficiency",
        "Time Loss\nMinimization",
        "Queue Length\nPreservation",
        "Intersection\nThroughput",
        "CO2/Veh\nReduction",
        "Directional\nFairness",
    ]
    mean_df = raw_df.groupby("algorithm").mean(numeric_only=True).reindex(ALGOS)

    def norm_min(s: pd.Series) -> pd.Series:
        mn, mx = s.min(), s.max()
        return pd.Series(1.0, index=s.index) if mx == mn else 0.35 + 0.65 * (1.0 - (s - mn) / (mx - mn))

    def norm_max(s: pd.Series) -> pd.Series:
        mn, mx = s.min(), s.max()
        return pd.Series(1.0, index=s.index) if mx == mn else 0.35 + 0.65 * ((s - mn) / (mx - mn))

    scores = pd.DataFrame({
        categories[0]: norm_min(mean_df["avg_waiting_time_s"]),
        categories[1]: norm_min(mean_df["avg_delay_s"]),
        categories[2]: norm_min(mean_df["mean_queue_m"]),
        categories[3]: norm_max(mean_df["throughput_veh_h"]),
        categories[4]: norm_min(mean_df["avg_co2_mg_per_veh"]),
        categories[5]: norm_min(mean_df["fairness_index_s"]),
    })

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    for algo in ALGOS:
        vals = scores.loc[algo].tolist()
        vals += vals[:1]
        ax_rad.plot(angles, vals, label=algo, color=ALGO_COLORS[algo], linewidth=2.1)
        ax_rad.fill(angles, vals, color=ALGO_COLORS[algo], alpha=0.14)

    ax_rad.set_theta_offset(np.pi / 2)
    ax_rad.set_theta_direction(-1)
    ax_rad.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=9, fontweight="bold")
    ax_rad.set_ylim(0.2, 1.05)
    ax_rad.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_rad.set_yticklabels(["40%", "60%", "80%", "100%"], fontsize=8)
    ax_rad.set_title("(a) 6-Axis Multi-Objective Radar", y=1.1, fontweight="bold")
    ax_rad.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), frameon=True)

    _grouped_bar_with_ci(
        ax_eg, raw_df, "effective_green_ratio",
        "Effective Green Ratio (1 - total_yellow_time / sim_time)",
        "(b) Effective Green Ratio (min_green = 15s)",
        legend_loc="lower left",
    )
    eg_min = float(raw_df["effective_green_ratio"].min()) if not raw_df.empty else 0.75
    ax_eg.set_ylim(min(0.75, max(0.0, eg_min - 0.05)), 1.0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig8_radar_and_switching_tradeoff.png")


def main() -> None:
    setup_plot_style()
    cleanup_stale_figures()

    raw_path = os.path.join(PROJECT_ROOT, "results", "raw_benchmark_metrics.csv")
    peak_path = os.path.join(PROJECT_ROOT, "results", "peak_dynamics.csv")
    wave_path = os.path.join(PROJECT_ROOT, "results", "dynamic_wave_dynamics.csv")
    train_path = os.path.join(PROJECT_ROOT, "results", "training_log.csv")

    raw_df = pd.read_csv(raw_path) if os.path.exists(raw_path) else None
    peak_df = pd.read_csv(peak_path) if os.path.exists(peak_path) else None
    wave_df = pd.read_csv(wave_path) if os.path.exists(wave_path) else None
    train_df = pd.read_csv(train_path) if os.path.exists(train_path) else None

    if raw_df is not None:
        plot_fig1_waiting_time_and_delay(raw_df)
        plot_fig2_queue_length_comparison(raw_df)
        plot_fig3_max_p95_waiting_time(raw_df)
        plot_fig4_throughput_co2_comparison(raw_df)
        plot_fig7_rl_inference_time(raw_df)
        plot_fig8_radar_and_switching_tradeoff(raw_df)

    if peak_df is not None or wave_df is not None:
        plot_fig5_dynamic_wave_and_peak_dynamics(peak_df, wave_df)

    if train_df is not None:
        plot_fig6_rl_learning_curves(train_df)

    print("[Visualization] Successfully generated and synced all 8 figures (300 DPI)!")


if __name__ == "__main__":
    main()
