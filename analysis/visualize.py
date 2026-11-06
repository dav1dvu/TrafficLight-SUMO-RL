"""Publication-Quality Traffic Signal Control Visualization Suite.

Implements 5 core comparison figures conforming to academic publication standards:
  - Figure 1: Bar Chart of Average Waiting Time and Delay across 5 scenarios with error bars.
  - Figure 2: Box Plot of Queue Length distributions across seeds demonstrating stability.
  - Figure 3: Time-Series Dynamics in Congested Peak scenario (anti-spillover capabilities).
  - Figure 4: Trade-off Scatter Plot (Pareto Frontier) between Throughput and CO2 Emissions.
  - Figure 5: Reinforcement Learning Convergence Curves (Q-Learning vs DQN).

Saves all figures at DPI=300 in:
  - results/figures/
  - latex/Hinhve/
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns

# Color palette: distinct, accessible, and professional
ALGO_COLORS = {
    "Fixed-Time": "#708090",    # Slate Gray (rigid baseline)
    "Max-Pressure": "#1f77b4",  # Steel Blue (adaptive benchmark)
    "Q-Learning": "#ff7f0e",    # Orange (tabular RL)
    "DQN": "#2ca02c",           # Emerald Green (deep RL)
}

ALGO_MARKERS = {
    "Fixed-Time": "o",
    "Max-Pressure": "s",
    "Q-Learning": "^",
    "DQN": "D",
}

SCENARIO_LABELS = {
    "low": "S1: Low Flow\n(565 veh/h)",
    "medium": "S2: Medium Flow\n(1,394 veh/h)",
    "peak": "S3: Peak Congested\n(2,450 veh/h)",
    "asym": "S4: Asymmetric\n(80% N-S)",
    "burst": "S5: Wave Burst\n(3,000 veh/h)",
}

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
LATEX_IMG_DIR = os.path.join(PROJECT_ROOT, "latex", "Hinhve")


def setup_plot_style():
    """Configure matplotlib global typography and layout styles."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })


def save_and_sync_figure(fig: plt.Figure, filename: str):
    """Save figure to results/figures/ and sync to latex/Hinhve/."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(LATEX_IMG_DIR, exist_ok=True)

    dest_results = os.path.join(FIGURES_DIR, filename)
    dest_latex = os.path.join(LATEX_IMG_DIR, filename)

    fig.savefig(dest_results, dpi=300, bbox_inches="tight")
    shutil.copyfile(dest_results, dest_latex)
    plt.close(fig)
    print(f"[Visualization] Saved & Synced: {filename}")


# -----------------------------------------------------------------------------
# Figure 1: Grouped Bar Chart of Waiting Time & Delay
# -----------------------------------------------------------------------------
def plot_figure_1_waiting_time_and_delay(summary_df: pd.DataFrame):
    """Generate Figure 1: Dual-panel comparison of Waiting Time and Delay."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    scenarios = ["low", "medium", "peak", "asym", "burst"]
    algos = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    n_sc = len(scenarios)
    n_alg = len(algos)

    bar_width = 0.18
    indices = np.arange(n_sc)

    for i, algo in enumerate(algos):
        sub_df = summary_df[summary_df["algorithm"] == algo].set_index("scenario").reindex(scenarios)
        pos = indices + (i - (n_alg - 1) / 2) * bar_width

        # Panel 1: Waiting Time
        ax1.bar(
            pos,
            sub_df["avg_waiting_time_s_mean"],
            yerr=sub_df["avg_waiting_time_s_std"],
            width=bar_width,
            label=algo,
            color=ALGO_COLORS[algo],
            edgecolor="black",
            linewidth=0.7,
            capsize=3,
            alpha=0.9,
        )

        # Panel 2: Delay
        ax2.bar(
            pos,
            sub_df["avg_delay_s_mean"],
            yerr=sub_df["avg_delay_s_std"],
            width=bar_width,
            label=algo,
            color=ALGO_COLORS[algo],
            edgecolor="black",
            linewidth=0.7,
            capsize=3,
            alpha=0.9,
        )

    # Configure Panel 1
    ax1.set_ylabel("Average Waiting Time (seconds)")
    ax1.set_title("(a) Vehicle Waiting Time Comparison Across Scenarios")
    ax1.set_xticks(indices)
    ax1.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax1.set_ylim(bottom=0)

    # Configure Panel 2
    ax2.set_ylabel("Average Travel Delay (seconds)")
    ax2.set_title("(b) Trip Delay Comparison Across Scenarios")
    ax2.set_xticks(indices)
    ax2.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax2.set_ylim(bottom=0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig1_waiting_time_delay_comparison.png")


# -----------------------------------------------------------------------------
# Figure 2: Box Plot of Queue Length Distribution
# -----------------------------------------------------------------------------
def plot_figure_2_queue_distribution(raw_df: pd.DataFrame):
    """Generate Figure 2: Boxplot distribution of Queue Lengths."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    algos = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    palette = [ALGO_COLORS[a] for a in algos]

    # Panel 1: Mean Queue Length (veh)
    sns.boxplot(
        data=raw_df,
        x="scenario",
        y="mean_queue_veh",
        hue="algorithm",
        order=["low", "medium", "peak", "asym", "burst"],
        hue_order=algos,
        palette=palette,
        ax=ax1,
        boxprops=dict(alpha=0.85),
    )
    ax1.set_title("(a) Distribution of Mean Queue Length (veh)")
    ax1.set_xlabel("Traffic Scenario")
    ax1.set_ylabel("Mean Queue Length (vehicles)")
    ax1.set_xticklabels([SCENARIO_LABELS[s] for s in ["low", "medium", "peak", "asym", "burst"]])
    ax1.legend(loc="upper left")

    # Panel 2: Peak Queue Length (PCU)
    sns.boxplot(
        data=raw_df,
        x="scenario",
        y="peak_queue_pcu",
        hue="algorithm",
        order=["low", "medium", "peak", "asym", "burst"],
        hue_order=algos,
        palette=palette,
        ax=ax2,
        boxprops=dict(alpha=0.85),
    )
    ax2.set_title("(b) Distribution of Peak Queue Length (PCU)")
    ax2.set_xlabel("Traffic Scenario")
    ax2.set_ylabel("Peak Queue Length (Passenger Car Units)")
    ax2.set_xticklabels([SCENARIO_LABELS[s] for s in ["low", "medium", "peak", "asym", "burst"]])
    ax2.legend(loc="upper left")

    fig.tight_layout()
    save_and_sync_figure(fig, "fig2_queue_length_distribution.png")


# -----------------------------------------------------------------------------
# Figure 3: Time-Series Dynamics in Congested Peak Scenario
# -----------------------------------------------------------------------------
def plot_figure_3_peak_dynamics(dynamics_df: pd.DataFrame):
    """Generate Figure 3: Time-series queue evolution during Peak traffic."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    algos = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]

    for algo in algos:
        sub = dynamics_df[dynamics_df["algorithm"] == algo].sort_values("step_time")
        if sub.empty:
            continue

        color = ALGO_COLORS[algo]

        # Panel 1: Vehicles Queue
        ax1.plot(
            sub["step_time"],
            sub["total_queue_veh"],
            label=algo,
            color=color,
            linewidth=2.0 if algo in ["Max-Pressure", "DQN"] else 1.5,
            alpha=0.9,
        )

        # Panel 2: PCU Queue
        ax2.plot(
            sub["step_time"],
            sub["total_queue_pcu"],
            label=algo,
            color=color,
            linewidth=2.0 if algo in ["Max-Pressure", "DQN"] else 1.5,
            alpha=0.9,
        )

    # Highlight saturation threshold line
    ax1.axhline(y=20, color="red", linestyle=":", linewidth=1.2, label="Spillover Risk (20 veh)")
    ax2.axhline(y=15, color="red", linestyle=":", linewidth=1.2, label="Spillover Risk (15 PCU)")

    ax1.set_ylabel("Queue Length (vehicles)")
    ax1.set_title("Intersection Queue Dynamics in Congested Peak Scenario (seed=42)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.set_ylim(bottom=0)

    ax2.set_xlabel("Simulation Elapsed Time (seconds)")
    ax2.set_ylabel("Queue Length (PCU)")
    ax2.legend(loc="upper left", frameon=True)
    ax2.set_ylim(bottom=0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig3_peak_queue_dynamics.png")


# -----------------------------------------------------------------------------
# Figure 4: Trade-off Scatter & Pareto Frontier (Throughput vs CO2)
# -----------------------------------------------------------------------------
def plot_figure_4_throughput_co2_tradeoff(summary_df: pd.DataFrame):
    """Generate Figure 4: Throughput vs CO2 emission trade-off analysis."""
    fig, ax = plt.subplots(figsize=(10, 6.5))

    algos = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    scenarios = ["low", "medium", "peak", "asym", "burst"]

    # Plot points for each (algo, scenario)
    for algo in algos:
        sub = summary_df[summary_df["algorithm"] == algo]
        color = ALGO_COLORS[algo]
        marker = ALGO_MARKERS[algo]

        # Convert CO2 to kg for clean axis
        co2_kg = sub["total_co2_g_mean"] / 1000.0

        ax.scatter(
            sub["throughput_veh_h_mean"],
            co2_kg,
            label=algo,
            color=color,
            marker=marker,
            s=120,
            edgecolors="black",
            linewidth=1.0,
            alpha=0.9,
            zorder=4,
        )

        # Label points by scenario
        for _, row in sub.iterrows():
            sc = row["scenario"]
            x = row["throughput_veh_h_mean"]
            y = row["total_co2_g_mean"] / 1000.0
            ax.annotate(
                f"{sc.upper()}",
                (x, y),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                alpha=0.8,
            )

    # Highlight Pareto optimal region: High Throughput, Lower CO2 per veh
    ax.set_xlabel("Intersection Throughput (vehicles / hour)")
    ax.set_ylabel("Total Cumulative CO2 Emissions (kg)")
    ax.set_title("Environmental Efficiency: Throughput vs. CO2 Emission Trade-Off")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Directional arrow annotation
    ax.annotate(
        "Desirable Direction\n(High Throughput & Low Emission)",
        xy=(0.95, 0.05),
        xycoords="axes fraction",
        xytext=(0.60, 0.20),
        textcoords="axes fraction",
        arrowprops=dict(facecolor="#2ca02c", shrink=0.08, width=2, headwidth=8),
        fontsize=10,
        fontweight="bold",
        color="#2ca02c",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8f5e9", edgecolor="#2ca02c", alpha=0.9),
    )

    fig.tight_layout()
    save_and_sync_figure(fig, "fig4_throughput_co2_tradeoff.png")


# -----------------------------------------------------------------------------
# Figure 5: Reinforcement Learning Convergence Curves
# -----------------------------------------------------------------------------
def plot_figure_5_learning_curves(training_log_df: pd.DataFrame):
    """Generate Figure 5: Training progress and convergence of Q-Learning vs DQN."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    algos = ["Q-Learning", "DQN"]

    for algo in algos:
        sub = training_log_df[training_log_df["agent"] == algo].sort_values("episode")
        if sub.empty:
            continue

        color = ALGO_COLORS[algo]

        # Raw rewards and rolling average
        episodes = sub["episode"]
        rewards = sub["cumulative_reward"]
        waits = sub["avg_waiting_time"]

        rolling_rew = rewards.rolling(window=5, min_periods=1).mean()
        rolling_wait = waits.rolling(window=5, min_periods=1).mean()

        # Panel 1: Cumulative Reward
        ax1.plot(episodes, rewards, color=color, alpha=0.25, linestyle="--", linewidth=1.0)
        ax1.plot(episodes, rolling_rew, label=f"{algo} (MA-5)", color=color, linewidth=2.2)

        # Panel 2: Average Waiting Time
        ax2.plot(episodes, waits, color=color, alpha=0.25, linestyle="--", linewidth=1.0)
        ax2.plot(episodes, rolling_wait, label=f"{algo} (MA-5)", color=color, linewidth=2.2)

    ax1.set_ylabel("Cumulative Episode Reward")
    ax1.set_title("Reinforcement Learning Agent Convergence (scenario_medium, seed=42)")
    ax1.legend(loc="lower right", frameon=True)

    ax2.set_xlabel("Training Episode (40 total)")
    ax2.set_ylabel("Average Waiting Time (s)")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig5_rl_learning_curves.png")


def main():
    setup_plot_style()

    # Load datasets
    summary_path = os.path.join(PROJECT_ROOT, "results", "benchmark_summary.csv")
    raw_path = os.path.join(PROJECT_ROOT, "results", "raw_benchmark_metrics.csv")
    dynamics_path = os.path.join(PROJECT_ROOT, "results", "peak_dynamics.csv")
    train_log_path = os.path.join(PROJECT_ROOT, "results", "training_log.csv")

    if os.path.exists(summary_path):
        summary_df = pd.read_csv(summary_path)
        plot_figure_1_waiting_time_and_delay(summary_df)
        plot_figure_4_throughput_co2_tradeoff(summary_df)
    else:
        print(f"[Warning] {summary_path} not found. Skipping Fig 1 & Fig 4.")

    if os.path.exists(raw_path):
        raw_df = pd.read_csv(raw_path)
        plot_figure_2_queue_distribution(raw_df)
    else:
        print(f"[Warning] {raw_path} not found. Skipping Fig 2.")

    if os.path.exists(dynamics_path):
        dynamics_df = pd.read_csv(dynamics_path)
        plot_figure_3_peak_dynamics(dynamics_df)
    else:
        print(f"[Warning] {dynamics_path} not found. Skipping Fig 3.")

    if os.path.exists(train_log_path):
        train_df = pd.read_csv(train_log_path)
        plot_figure_5_learning_curves(train_df)
    else:
        print(f"[Warning] {train_log_path} not found. Skipping Fig 5.")


if __name__ == "__main__":
    main()
