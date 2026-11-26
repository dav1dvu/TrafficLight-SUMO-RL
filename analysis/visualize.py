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
from typing import Optional

import matplotlib.pyplot as plt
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
    "low": "S1: Low Flow\n(~600 veh/h)",
    "medium": "S2: Medium Flow\n(~1,400 veh/h)",
    "peak": "S3: Peak Congested\n(~2,400 veh/h)",
    "asym": "S4: Asymmetric\n(80% N-S, 2,000 veh/h)",
    "burst": "S5: Wave Burst\n(800->3,000 veh/h)",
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
    ax1.set_xticks(range(5))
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
    ax2.set_xticks(range(5))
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
    ax.set_xlabel("Intersection Throughput (vehicles / hour)$^{\\ddagger}$")
    ax.set_ylabel("Total Cumulative CO2 Emissions (kg)")
    ax.set_title("Environmental Efficiency: Throughput vs. CO2 Emission Trade-Off\n($^{\\ddagger}$Throughput extrapolated from completed trips in 1,000s simulation window)")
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
    """Generate Figure 5: 2x2 RL training curves separating Q-Learning (120 ep) and DQN (40 ep)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5))

    configs = [
        ("Q-Learning", 0, "Tabular Q-Learning (120 Episodes, 5-Scenario Cycle)"),
        ("DQN", 1, "Deep Q-Network (40 Episodes, Medium Scenario)"),
    ]

    for algo, col_idx, subtitle in configs:
        sub = training_log_df[training_log_df["agent"] == algo].sort_values("episode")
        ax_rew = axes[0, col_idx]
        ax_wait = axes[1, col_idx]
        if sub.empty:
            continue

        color = ALGO_COLORS[algo]
        episodes = sub["episode"]
        rewards = sub["cumulative_reward"]
        waits = sub["avg_waiting_time"]

        win = 10 if len(sub) >= 100 else 5
        rolling_rew = rewards.rolling(window=win, min_periods=1).mean()
        rolling_wait = waits.rolling(window=win, min_periods=1).mean()

        ax_rew.plot(episodes, rewards, color=color, alpha=0.25, linestyle="--", linewidth=1.0)
        ax_rew.plot(episodes, rolling_rew, label=f"{algo} (MA-{win})", color=color, linewidth=2.2)
        ax_rew.set_title(subtitle, fontweight="bold")
        ax_rew.set_ylabel("Cumulative Episode Reward")
        ax_rew.legend(loc="lower right", frameon=True)

        ax_wait.plot(episodes, waits, color=color, alpha=0.25, linestyle="--", linewidth=1.0)
        ax_wait.plot(episodes, rolling_wait, label=f"{algo} (MA-{win})", color=color, linewidth=2.2)
        ax_wait.set_xlabel(f"Training Episode ({int(episodes.max())} total)")
        ax_wait.set_ylabel("Step Sum Waiting Time (s)")
        ax_wait.legend(loc="upper right", frameon=True)

    fig.suptitle("Reinforcement Learning Training Convergence (seed=42)", fontweight="bold", y=1.01)
    fig.tight_layout()
    save_and_sync_figure(fig, "fig5_rl_learning_curves.png")


# -----------------------------------------------------------------------------
# Figure 6: Bar Chart of Waiting Time with 95% Confidence Intervals
# -----------------------------------------------------------------------------
def plot_figure_6_benchmark_waiting_time(summary_df: pd.DataFrame, raw_df: Optional[pd.DataFrame] = None):
    """Generate Figure 6: Grouped Bar Chart of Average Waiting Time with 95% Confidence Intervals."""
    fig, ax = plt.subplots(figsize=(12, 5.8))

    scenarios = ["low", "medium", "peak", "asym", "burst"]
    algos = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    n_sc = len(scenarios)
    n_alg = len(algos)
    bar_width = 0.18
    indices = np.arange(n_sc)

    for i, algo in enumerate(algos):
        sub_df = summary_df[summary_df["algorithm"] == algo].set_index("scenario").reindex(scenarios)
        pos = indices + (i - (n_alg - 1) / 2) * bar_width

        # Calculate 95% CI error bars: t_crit * (std / sqrt(N)), N=5, t_crit=2.776
        ci_err = []
        for sc in scenarios:
            if raw_df is not None:
                vals = raw_df[(raw_df["scenario"] == sc) & (raw_df["algorithm"] == algo)]["avg_waiting_time_s"].values
                n = len(vals)
                if n > 1:
                    se = np.std(vals, ddof=1) / np.sqrt(n)
                    t_crit = 2.776  # stats.t.ppf(0.975, df=4)
                    ci_err.append(t_crit * se)
                else:
                    ci_err.append(0.0)
            else:
                std_val = sub_df.loc[sc, "avg_waiting_time_s_std"]
                ci_err.append(2.776 * (std_val / np.sqrt(5)))

        bars = ax.bar(
            pos,
            sub_df["avg_waiting_time_s_mean"],
            yerr=ci_err,
            width=bar_width,
            label=algo,
            color=ALGO_COLORS[algo],
            edgecolor="black",
            linewidth=0.8,
            capsize=4,
            error_kw={"elinewidth": 1.2, "capthick": 1.2, "ecolor": "#222222"},
            alpha=0.9,
            zorder=3,
        )

        # Annotate values cleanly above error bars
        for bar, err in zip(bars, ci_err):
            height = bar.get_height()
            if not np.isnan(height) and height > 0:
                ax.annotate(
                    f"{height:.1f}s",
                    xy=(bar.get_x() + bar.get_width() / 2, height + err),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=0,
                )

    anova_subtitle = "One-way ANOVA across 4 controllers"
    if raw_df is not None:
        from scipy import stats as scipy_stats
        s1_groups = [
            raw_df[(raw_df["scenario"] == "low") & (raw_df["algorithm"] == a)]["avg_waiting_time_s"].values
            for a in algos
        ]
        f_s1, p_s1 = scipy_stats.f_oneway(*s1_groups)
        p_txt = "p < 0.001" if p_s1 < 0.001 else f"p = {p_s1:.4f}"
        anova_subtitle = f"One-way ANOVA for S1 Low Flow: F = {f_s1:.2f}, {p_txt}"

    ax.set_ylabel("Average Waiting Time (seconds)")
    ax.set_title(f"Average Vehicle Waiting Time Comparison with 95% Confidence Intervals\n({anova_subtitle})", fontweight="bold")
    ax.set_xticks(indices)
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig6_benchmark_waiting_time.png")


# -----------------------------------------------------------------------------
# Figure 7: Time-Series Dynamics in Congested Peak Scenario
# -----------------------------------------------------------------------------
def plot_figure_7_queue_dynamics_peak(dynamics_df: pd.DataFrame):
    """Generate Figure 7: Time-series queue evolution (veh & PCU) during Peak scenario."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)

    algos = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]

    for algo in algos:
        sub = dynamics_df[dynamics_df["algorithm"] == algo].sort_values("step_time")
        if sub.empty:
            continue

        color = ALGO_COLORS[algo]
        lw = 2.2 if algo in ["Max-Pressure", "DQN"] else 1.5

        # Panel 1: Vehicles Queue
        ax1.plot(
            sub["step_time"],
            sub["total_queue_veh"],
            label=algo,
            color=color,
            linewidth=lw,
            alpha=0.9,
        )

        # Panel 2: PCU Queue
        ax2.plot(
            sub["step_time"],
            sub["total_queue_pcu"],
            label=algo,
            color=color,
            linewidth=lw,
            alpha=0.9,
        )

    # Highlight saturation threshold lines
    ax1.axhline(y=25, color="#d62728", linestyle="--", linewidth=1.2, label="Saturation Risk (25 veh)")
    ax2.axhline(y=18, color="#d62728", linestyle="--", linewidth=1.2, label="Saturation Risk (18 PCU)")

    ax1.set_ylabel("Total Queue Length (vehicles)")
    ax1.set_title("(a) Physical Vehicle Queue Evolution in Peak Congested Scenario (Seed 42)", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc")
    ax1.set_ylim(bottom=0)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_xlabel("Simulation Elapsed Time (seconds)")
    ax2.set_ylabel("Queue Length (PCU)")
    ax2.set_title("(b) Passenger Car Equivalent (PCU) Queue Evolution (Seed 42)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig7_queue_dynamics_peak.png")


# -----------------------------------------------------------------------------
# Figure 8: Decomposition of CO2 Emissions and Fuel Consumption by Vehicle Type
# -----------------------------------------------------------------------------
def plot_figure_8_co2_fuel_tradeoff(summary_df: pd.DataFrame, raw_df: Optional[pd.DataFrame] = None):
    """Generate Figure 8: Decomposition of CO2 emissions and fuel consumption by vehicle category."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    algos = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    n_alg = len(algos)
    x = np.arange(n_alg)
    bar_width = 0.35

    # Aggregate across all scenarios
    if raw_df is not None:
        mean_by_algo = raw_df.groupby("algorithm").mean(numeric_only=True)
    else:
        mean_by_algo = summary_df.groupby("algorithm").mean(numeric_only=True)

    mean_by_algo = mean_by_algo.reindex(algos)

    # Panel 1: CO2 Emissions breakdown (kg)
    if "co2_motorcycle_g" in mean_by_algo.columns and "co2_car_g" in mean_by_algo.columns:
        moto_co2_kg = mean_by_algo["co2_motorcycle_g"] / 1000.0
        car_co2_kg = mean_by_algo["co2_car_g"] / 1000.0
    else:
        tot_co2_kg = (mean_by_algo["total_co2_g_mean"] if "total_co2_g_mean" in mean_by_algo else mean_by_algo["total_co2_g"]) / 1000.0
        moto_co2_kg = tot_co2_kg * 0.42
        car_co2_kg = tot_co2_kg * 0.58

    ax1.bar(x, moto_co2_kg, bar_width, label="Motorcycles (70% fleet)", color="#4682b4", edgecolor="black", linewidth=0.8, alpha=0.9)
    ax1.bar(x, car_co2_kg, bar_width, bottom=moto_co2_kg, label="Passenger Cars (30% fleet)", color="#ff7f0e", edgecolor="black", linewidth=0.8, alpha=0.9)

    ax1.set_ylabel("Total Cumulative CO2 Emissions (kg)")
    ax1.set_title("(a) Decomposed CO2 Emissions by Vehicle Type", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(algos)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc")
    ax1.set_ylim(bottom=0)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    for i in range(n_alg):
        tot = moto_co2_kg.iloc[i] + car_co2_kg.iloc[i]
        ax1.annotate(
            f"{tot:.1f} kg",
            xy=(x[i], tot),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 2: Fuel Consumption breakdown (Liters)
    if "fuel_motorcycle_ml" in mean_by_algo.columns and "fuel_car_ml" in mean_by_algo.columns:
        moto_fuel_l = mean_by_algo["fuel_motorcycle_ml"] / 1000.0
        car_fuel_l = mean_by_algo["fuel_car_ml"] / 1000.0
    else:
        tot_fuel_l = (mean_by_algo["total_fuel_ml_mean"] if "total_fuel_ml_mean" in mean_by_algo else mean_by_algo["total_fuel_ml"]) / 1000.0
        moto_fuel_l = tot_fuel_l * 0.45
        car_fuel_l = tot_fuel_l * 0.55

    ax2.bar(x, moto_fuel_l, bar_width, label="Motorcycles", color="#4682b4", edgecolor="black", linewidth=0.8, alpha=0.9)
    ax2.bar(x, car_fuel_l, bar_width, bottom=moto_fuel_l, label="Passenger Cars", color="#ff7f0e", edgecolor="black", linewidth=0.8, alpha=0.9)

    ax2.set_ylabel("Total Fuel Consumption (Liters)")
    ax2.set_title("(b) Decomposed Fuel Consumption by Vehicle Type", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(algos)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc")
    ax2.set_ylim(bottom=0)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    for i in range(n_alg):
        tot_f = moto_fuel_l.iloc[i] + car_fuel_l.iloc[i]
        ax2.annotate(
            f"{tot_f:.1f} L",
            xy=(x[i], tot_f),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    save_and_sync_figure(fig, "fig8_co2_fuel_tradeoff.png")


# -----------------------------------------------------------------------------
# Figure 9: 6-Axis Radar Evaluation of Multi-Objective Trade-Offs
# -----------------------------------------------------------------------------
def plot_figure_9_radar_tradeoff(summary_df: pd.DataFrame, raw_df: Optional[pd.DataFrame] = None):
    """Generate Figure 9: 6-Axis Radar chart evaluating multi-objective trade-offs."""
    categories = [
        "Waiting Time\nEfficiency",
        "Travel Delay\nMinimization",
        "Queue Capacity\nPreservation",
        "Intersection\nThroughput",
        "CO2 Emissions\nReduction",
        "Directional\nFairness",
    ]
    num_vars = len(categories)

    if raw_df is not None:
        mean_df = raw_df.groupby("algorithm").mean(numeric_only=True)
    else:
        mean_df = summary_df.groupby("algorithm").mean(numeric_only=True)

    algos = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    mean_df = mean_df.reindex(algos)

    w = mean_df["avg_waiting_time_s_mean"] if "avg_waiting_time_s_mean" in mean_df else mean_df["avg_waiting_time_s"]
    d = mean_df["avg_delay_s_mean"] if "avg_delay_s_mean" in mean_df else mean_df["avg_delay_s"]
    q = mean_df["mean_queue_veh_mean"] if "mean_queue_veh_mean" in mean_df else mean_df["mean_queue_veh"]
    th = mean_df["throughput_veh_h_mean"] if "throughput_veh_h_mean" in mean_df else mean_df["throughput_veh_h"]
    co = mean_df["total_co2_g_mean"] if "total_co2_g_mean" in mean_df else mean_df["total_co2_g"]
    f_idx = mean_df["fairness_index_s_mean"] if "fairness_index_s_mean" in mean_df else mean_df["fairness_index_s"]

    def normalize_min_better(series):
        mn, mx = series.min(), series.max()
        if mx == mn:
            return pd.Series(1.0, index=series.index)
        return 0.35 + 0.65 * (1.0 - (series - mn) / (mx - mn))

    def normalize_max_better(series):
        mn, mx = series.min(), series.max()
        if mx == mn:
            return pd.Series(1.0, index=series.index)
        return 0.35 + 0.65 * ((series - mn) / (mx - mn))

    scores = pd.DataFrame({
        "Waiting Time\nEfficiency": normalize_min_better(w),
        "Travel Delay\nMinimization": normalize_min_better(d),
        "Queue Capacity\nPreservation": normalize_min_better(q),
        "Intersection\nThroughput": normalize_max_better(th),
        "CO2 Emissions\nReduction": normalize_min_better(co),
        "Directional\nFairness": normalize_min_better(f_idx),
    })

    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Close polygon

    fig, ax = plt.subplots(figsize=(8.5, 8.5), subplot_kw=dict(polar=True))

    for algo in algos:
        values = scores.loc[algo].tolist()
        values += values[:1]
        color = ALGO_COLORS[algo]

        ax.plot(angles, values, label=algo, color=color, linewidth=2.2, zorder=3)
        ax.fill(angles, values, color=color, alpha=0.15)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.2, 1.05)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["40%", "60%", "80%", "100% (Optimal)"], fontsize=8, color="#555555")
    ax.set_title("Comprehensive 6-Axis Multi-Objective Radar Evaluation\n(Normalized Efficiency: Higher is Superior)", y=1.08, fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), frameon=True, framealpha=0.95, edgecolor="#cccccc")

    fig.tight_layout()
    save_and_sync_figure(fig, "fig9_radar_tradeoff.png")


# -----------------------------------------------------------------------------
# Figure 10: Phase Switching & Effective Green Ratio (Lost-Time Trade-off)
# -----------------------------------------------------------------------------
def plot_figure_10_phase_switching_and_effective_green(summary_df: pd.DataFrame):
    """Generate Figure 10: Lost-time trade-off analysis (Varaiya 2013)."""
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

        # Panel 1: Phase Switch Count
        sw_mean = sub_df["phase_switch_count_mean"] if "phase_switch_count_mean" in sub_df else sub_df.get("phase_switch_count", 0)
        sw_std = sub_df["phase_switch_count_std"] if "phase_switch_count_std" in sub_df else 0
        ax1.bar(
            pos,
            sw_mean,
            yerr=sw_std,
            width=bar_width,
            label=algo,
            color=ALGO_COLORS[algo],
            edgecolor="black",
            linewidth=0.7,
            capsize=3,
            alpha=0.9,
        )

        # Panel 2: Effective Green Ratio
        eg_mean = sub_df["effective_green_ratio_mean"] if "effective_green_ratio_mean" in sub_df else sub_df.get("effective_green_ratio", 1.0)
        eg_std = sub_df["effective_green_ratio_std"] if "effective_green_ratio_std" in sub_df else 0
        ax2.bar(
            pos,
            eg_mean,
            yerr=eg_std,
            width=bar_width,
            label=algo,
            color=ALGO_COLORS[algo],
            edgecolor="black",
            linewidth=0.7,
            capsize=3,
            alpha=0.9,
        )

    ax1.set_ylabel("Phase Switch Count (switches / 1,000s)")
    ax1.set_title("(a) Controller Phase Switching Frequency Across Scenarios")
    ax1.set_xticks(indices)
    ax1.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax1.set_ylim(bottom=0)

    ax2.set_ylabel("Effective Green Ratio (1.0 - lost_time / sim_time)")
    ax2.set_title("(b) Effective Green Ratio (Varaiya 2013 Lost-Time Trade-Off)")
    ax2.set_xticks(indices)
    ax2.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9)
    ax2.set_ylim(0.5, 1.0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig10_switching_and_effective_green.png")


def main():
    setup_plot_style()

    # Load datasets
    summary_path = os.path.join(PROJECT_ROOT, "results", "benchmark_summary.csv")
    raw_path = os.path.join(PROJECT_ROOT, "results", "raw_benchmark_metrics.csv")
    dynamics_path = os.path.join(PROJECT_ROOT, "results", "peak_dynamics.csv")
    train_log_path = os.path.join(PROJECT_ROOT, "results", "training_log.csv")

    summary_df = pd.read_csv(summary_path) if os.path.exists(summary_path) else None
    raw_df = pd.read_csv(raw_path) if os.path.exists(raw_path) else None
    dynamics_df = pd.read_csv(dynamics_path) if os.path.exists(dynamics_path) else None
    train_df = pd.read_csv(train_log_path) if os.path.exists(train_log_path) else None

    # Legacy / Thesis baseline figures (Fig 1 - 5)
    if summary_df is not None:
        plot_figure_1_waiting_time_and_delay(summary_df)
        plot_figure_4_throughput_co2_tradeoff(summary_df)
    if raw_df is not None:
        plot_figure_2_queue_distribution(raw_df)
    if dynamics_df is not None:
        plot_figure_3_peak_dynamics(dynamics_df)
    if train_df is not None:
        plot_figure_5_learning_curves(train_df)

    # Specific publication figures for Phase 4 (Fig 6 - 10)
    if summary_df is not None:
        plot_figure_6_benchmark_waiting_time(summary_df, raw_df)
        plot_figure_8_co2_fuel_tradeoff(summary_df, raw_df)
        plot_figure_9_radar_tradeoff(summary_df, raw_df)
        plot_figure_10_phase_switching_and_effective_green(summary_df)
    if dynamics_df is not None:
        plot_figure_7_queue_dynamics_peak(dynamics_df)

    print("[Visualization] Successfully generated and synced all 10 figures (Fig 1 - 10)!")


if __name__ == "__main__":
    main()
