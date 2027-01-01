"""Publication-Quality Traffic Signal Control Visualization Suite (5x3 RTOR).

Generates 8 core comparison figures at DPI=300 in results/figures/ and syncs
each file to latex/Hinhve/:
  1. fig1_waiting_time_delay_comparison.png
  2. fig2_queue_length_comparison.png
  3. fig3_max_p95_waiting_time.png
  4. fig4_throughput_co2_comparison.png
  5. fig5_peak_dynamics.png
  6. fig6_rl_learning_curves_comparison.png
  7. fig7_rl_inference_time_comparison.png
  8. fig8_radar_and_switching_tradeoff.png
"""

from __future__ import annotations

import argparse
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
    "Q-Learning (Zero-Shot)": "#f59e0b",
    "Q-Learning (Fine-Tuned)": "#d97706",
    "DQN": "#2ca02c",
    "DQN (Zero-Shot)": "#10b981",
    "DQN (Fine-Tuned)": "#047857",
}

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
SCENARIOS = ["normal", "peak"]
SIGNAL_MODES = ["split_4phase", "symmetric_4phase"]

SIGNAL_MODE_SHORT = {
    "split_4phase": "Tách pha",
    "symmetric_4phase": "Đối xứng",
}

SIGNAL_MODE_TITLE = {
    "split_4phase": "4 pha tách hướng (Split)",
    "symmetric_4phase": "4 pha đối xứng (Symmetric)",
}

SCENARIO_LABELS = {
    "normal": "KB1: Bình thường",
    "peak": "KB2: Cao điểm",
}

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
LATEX_IMG_DIR = os.path.join(PROJECT_ROOT, "latex", "Hinhve")
CURRENT_TOPOLOGY = "5x3"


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
    "fig5_dynamic_wave_and_peak_dynamics.png",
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
    """Save figure to results/<topo>/figures/ and sync to latex/Hinhve/."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(LATEX_IMG_DIR, exist_ok=True)

    dest_results = os.path.join(FIGURES_DIR, filename)
    dest_latex = os.path.join(LATEX_IMG_DIR, filename)

    fig.savefig(dest_results, dpi=300, bbox_inches="tight")
    if CURRENT_TOPOLOGY in ("3x3", "5x3_transfer"):
        shutil.copyfile(dest_results, os.path.join(LATEX_IMG_DIR, f"{CURRENT_TOPOLOGY}_{filename}"))
    else:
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


def _resolve_algos(df: pd.DataFrame) -> list[str]:
    """Return ordered algorithms present in df without fabricating missing ones."""
    if "algorithm" not in df.columns:
        return ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    present = set(df["algorithm"].astype(str))
    ordered = [a for a in ALGOS if a in present]
    extras = sorted(a for a in present if a not in ALGOS)
    return ordered + extras if (ordered or extras) else ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]


def _algo_color(algo: str) -> str:
    return ALGO_COLORS.get(algo, "#6b7280")


def _resolve_modes(df: pd.DataFrame) -> list[str]:
    """Return ordered signal modes present in df without mixing them."""
    if "signal_mode" not in df.columns:
        return ["default"]
    present = set(df["signal_mode"].astype(str))
    ordered = [m for m in SIGNAL_MODES if m in present]
    extras = sorted(m for m in present if m not in SIGNAL_MODES)
    return ordered + extras


def _grouped_bar_with_ci(
    ax: plt.Axes,
    raw_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    legend_loc: str = "upper left",
) -> None:
    """Plot grouped bar chart across (signal_mode, scenario) and 4 algorithms with 95% CI error bars."""
    modes = _resolve_modes(raw_df)
    algos = _resolve_algos(raw_df)
    groups = [(m, sc) for m in modes for sc in SCENARIOS]
    indices = np.arange(len(groups))
    bar_width = 0.76 / max(len(algos), 1)

    for i, algo in enumerate(algos):
        pos = indices + (i - (len(algos) - 1) / 2) * bar_width
        means = []
        errs = []
        for mode, sc in groups:
            mask = (raw_df["scenario"] == sc) & (raw_df["algorithm"] == algo)
            if mode != "default" and "signal_mode" in raw_df.columns:
                mask = mask & (raw_df["signal_mode"] == mode)
            vals = raw_df[mask][metric].values
            means.append(float(np.mean(vals)) if len(vals) else 0.0)
            errs.append(_ci95_margin(vals))

        ax.bar(
            pos,
            means,
            yerr=errs,
            width=bar_width,
            label=algo,
            color=_algo_color(algo),
            edgecolor="black",
            linewidth=0.7,
            capsize=3,
            alpha=0.9,
            zorder=3,
        )

    tick_labels = [
        f"{SCENARIO_LABELS[sc]}\n[{SIGNAL_MODE_SHORT.get(m, m)}]" if m != "default" else SCENARIO_LABELS[sc]
        for m, sc in groups
    ]
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(indices)
    ax.set_xticklabels(tick_labels)
    ax.legend(loc=legend_loc, frameon=True, framealpha=0.9)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)


def plot_fig1_waiting_time_and_delay(raw_df: pd.DataFrame) -> None:
    """Figure 1: System Avg Wait, Departed Wait, In-Network Wait, and Time Loss Delay (95% CI)."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    _grouped_bar_with_ci(
        axes[0, 0], raw_df, "system_avg_wait_s",
        "Thời gian chờ toàn hệ thống TB (s)", "(a) Thời gian chờ toàn hệ thống (gồm xe chờ phát sinh, KTC 95%)",
    )
    _grouped_bar_with_ci(
        axes[0, 1], raw_df, "avg_waiting_time_s",
        "Thời gian chờ xe đã qua nút TB (s)", "(b) Thời gian chờ trung bình của xe đã qua nút (KTC 95%)",
    )
    _grouped_bar_with_ci(
        axes[1, 0], raw_df, "in_network_avg_wait_s",
        "Thời gian chờ trong mạng lưới TB (s)", "(c) Thời gian chờ trong mạng lưới (1 Hz, KTC 95%)",
    )
    _grouped_bar_with_ci(
        axes[1, 1], raw_df, "avg_delay_s",
        "Độ trễ tổn thất thời gian TB (s)", "(d) Độ trễ tổng hợp SUMO Time Loss (KTC 95%)",
    )
    fig.tight_layout()
    save_and_sync_figure(fig, "fig1_waiting_time_delay_comparison.png")


def plot_fig2_queue_length_comparison(raw_df: pd.DataFrame) -> None:
    """Figure 2: Queue Length Distributions in Vehicles, Meters, and PCU (separated by signal_mode)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5.8))
    algos = _resolve_algos(raw_df)
    palette = [_algo_color(a) for a in algos]
    modes = _resolve_modes(raw_df)
    plot_df = raw_df.copy()
    if "signal_mode" in plot_df.columns and modes != ["default"]:
        plot_df["mode_scenario"] = plot_df.apply(
            lambda r: f"{r['signal_mode']}::{r['scenario']}", axis=1
        )
        order = [f"{m}::{sc}" for m in modes for sc in SCENARIOS]
        x_labels = [f"{SCENARIO_LABELS[sc]}\n[{SIGNAL_MODE_SHORT.get(m, m)}]" for m in modes for sc in SCENARIOS]
        x_col = "mode_scenario"
    else:
        order = SCENARIOS
        x_labels = [SCENARIO_LABELS[s] for s in SCENARIOS]
        x_col = "scenario"

    panels = [
        (ax1, "mean_queue_veh", "Độ dài hàng chờ trung bình (xe)", "(a) Độ dài hàng chờ trung bình (số xe)"),
        (ax2, "mean_queue_m", "Chiều dài hàng chờ vật lý (m)", "(b) Chiều dài hàng chờ vật lý (mét)"),
        (ax3, "mean_queue_pcu", "Độ dài hàng chờ quy đổi (PCU)", "(c) Hàng chờ quy đổi PCU (0,25 / 1,0 / 2,0)"),
    ]
    for ax, col, ylabel, title in panels:
        sns.boxplot(
            data=plot_df,
            x=x_col,
            y=col,
            hue="algorithm",
            order=order,
            hue_order=algos,
            palette=palette,
            ax=ax,
            boxprops={"alpha": 0.85},
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(x_labels)
        ax.legend(loc="upper left", frameon=True, framealpha=0.9)
        ax.set_ylim(bottom=0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig2_queue_length_comparison.png")


def plot_fig3_max_p95_waiting_time(raw_df: pd.DataFrame) -> None:
    """Figure 3: Tail Waiting Time Comparison (P95 and Max Waiting Time)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    _grouped_bar_with_ci(
        ax1, raw_df, "p95_waiting_time_s",
        "Thời gian chờ phân vị thứ 95 (s)", "(a) Thời gian chờ phân vị P95 theo chế độ & kịch bản (KTC 95%)",
    )
    _grouped_bar_with_ci(
        ax2, raw_df, "max_waiting_time_s",
        "Thời gian chờ cực đại (s)", "(b) Thời gian chờ cực đại theo chế độ & kịch bản (KTC 95%)",
    )
    fig.tight_layout()
    save_and_sync_figure(fig, "fig3_max_p95_waiting_time.png")


def _plot_co2_panel(ax: plt.Axes, df: pd.DataFrame, title: str) -> None:
    """Plot 3-class stacked CO2 breakdown for a single signal mode."""
    algos = _resolve_algos(df)
    mean_by_algo = df.groupby("algorithm").mean(numeric_only=True).reindex(algos)
    x = np.arange(len(algos))
    bar_width = 0.42

    moto_kg = mean_by_algo["co2_motorcycle_g"] / 1000.0
    car_kg = mean_by_algo["co2_car_g"] / 1000.0
    bus_kg = mean_by_algo["co2_bus_g"] / 1000.0

    ax.bar(x, moto_kg, bar_width, label="Xe máy (70%)", color="#4682b4", edgecolor="black", linewidth=0.7)
    ax.bar(x, car_kg, bar_width, bottom=moto_kg, label="Ô tô con (25%)", color="#ff7f0e", edgecolor="black", linewidth=0.7)
    ax.bar(x, bus_kg, bar_width, bottom=moto_kg + car_kg, label="Xe buýt (5%)", color="#d62728", edgecolor="black", linewidth=0.7)

    for i in range(len(algos)):
        tot_kg = float(moto_kg.iloc[i] + car_kg.iloc[i] + bus_kg.iloc[i])
        mg_per_veh = float(mean_by_algo["avg_co2_mg_per_veh"].iloc[i])
        ax.annotate(
            f"{tot_kg:.1f} kg\n({mg_per_veh:,.0f} mg/xe)",
            xy=(x[i], tot_kg),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax.set_ylabel("Tổng phát thải CO₂ tích lũy TB (kg / 3.600s)")
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(algos)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.set_ylim(0, float((moto_kg + car_kg + bus_kg).max()) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def plot_fig4_throughput_co2_comparison(raw_df: pd.DataFrame) -> None:
    """Figure 4: Intersection Throughput and 3-Class Decomposed CO2 Emissions (per signal mode)."""
    modes = _resolve_modes(raw_df)
    if len(modes) >= 2:
        fig, axes = plt.subplots(1, 3, figsize=(20, 5.8))
        _grouped_bar_with_ci(
            axes[0], raw_df, "throughput_veh_h",
            "Thông lượng (xe / giờ)", "(a) Thông lượng qua nút giao (cửa sổ 3.600s)",
            legend_loc="lower right",
        )
        _plot_co2_panel(
            axes[1],
            raw_df[raw_df["signal_mode"] == modes[0]],
            f"(b) Phân rã phát thải CO₂ ({SIGNAL_MODE_TITLE.get(modes[0], modes[0])})",
        )
        _plot_co2_panel(
            axes[2],
            raw_df[raw_df["signal_mode"] == modes[1]],
            f"(c) Phân rã phát thải CO₂ ({SIGNAL_MODE_TITLE.get(modes[1], modes[1])})",
        )
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
        _grouped_bar_with_ci(
            ax1, raw_df, "throughput_veh_h",
            "Thông lượng (xe / giờ)", "(a) Thông lượng qua nút giao (cửa sổ 3.600s)",
            legend_loc="lower right",
        )
        _plot_co2_panel(ax2, raw_df, "(b) Phân rã phát thải CO₂ theo loại xe")

    fig.tight_layout()
    save_and_sync_figure(fig, "fig4_throughput_co2_comparison.png")


def plot_fig5_peak_dynamics(
    peak_df: pd.DataFrame,
) -> None:
    """Figure 5: 3,600s Queue Evolution in S2 Peak (separated by signal_mode)."""
    modes = _resolve_modes(peak_df)
    algos = _resolve_algos(peak_df)
    if len(modes) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
        for idx, mode in enumerate(modes[:2]):
            ax = axes[idx]
            mode_df = peak_df[peak_df["signal_mode"] == mode]
            for algo in algos:
                sub = mode_df[mode_df["algorithm"] == algo].sort_values("step_time")
                if sub.empty:
                    continue
                lw = 2.0 if algo in ("Max-Pressure", "DQN") else 1.4
                ax.plot(sub["step_time"], sub["total_queue_m"], label=algo, color=_algo_color(algo), linewidth=lw, alpha=0.9)
            ax.set_xlabel("Thời gian mô phỏng (giây)")
            if idx == 0:
                ax.set_ylabel("Chiều dài hàng chờ vật lý (m)")
            panel_lbl = "a" if idx == 0 else "b"
            ax.set_title(
                f"({panel_lbl}) Diễn biến hàng chờ cao điểm — {SIGNAL_MODE_TITLE.get(mode, mode)} (seed=42)",
                fontweight="bold",
            )
            ax.legend(loc="upper left", frameon=True)
            ax.set_ylim(bottom=0)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(13, 5))
        for algo in algos:
            sub = peak_df[peak_df["algorithm"] == algo].sort_values("step_time")
            if sub.empty:
                continue
            lw = 2.0 if algo in ("Max-Pressure", "DQN") else 1.4
            ax1.plot(sub["step_time"], sub["total_queue_m"], label=algo, color=_algo_color(algo), linewidth=lw, alpha=0.9)
        ax1.set_xlabel("Thời gian mô phỏng (giây)")
        ax1.set_ylabel("Chiều dài hàng chờ vật lý (m)")
        ax1.set_title("Diễn biến hàng chờ kịch bản cao điểm 3.600s (seed=42)", fontweight="bold")
        ax1.legend(loc="upper left", frameon=True)
        ax1.set_ylim(bottom=0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig5_peak_dynamics.png")


def _extract_cycle_loss(sub: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one loss value per 6-episode training cycle (avoiding repeated staircase points)."""
    if "avg_loss" not in sub.columns:
        return pd.DataFrame()
    ordered = sub.sort_values("episode").reset_index(drop=True)
    if ordered.empty:
        return pd.DataFrame()
    cycles = ordered.groupby(ordered.index // 6, as_index=False).agg(
        episode=("episode", "last"),
        avg_loss=("avg_loss", "mean"),
    )
    return cycles.dropna(subset=["avg_loss"]).copy()


def _fmt_vi(val: float, decimals: int = 1) -> str:
    """Format a float with Vietnamese decimal comma."""
    return f"{val:.{decimals}f}".replace(".", ",")


def plot_fig6_rl_learning_curves(train_df: pd.DataFrame) -> None:
    """Figure 6: Convergence-focused RL learning / fine-tuning curves.

    Splits alternating S1 Normal and S2 Peak training episodes onto rows (a) and (b)
    (shared y-axis per row) and displays per-cycle training loss on row (c)
    (independent y-axis per agent because Tabular Q-Learning logs mean |TD error|
    while DQN logs Smooth L1 / Huber loss).
    """
    required_cols = [c for c in ("agent", "episode", "avg_waiting_time") if c in train_df.columns]
    valid_df = train_df.dropna(subset=required_cols).copy() if required_cols else train_df.copy()

    if "signal_mode" in valid_df.columns:
        mode_aliases = {
            "split": "split_4phase",
            "symmetric": "symmetric_4phase",
        }
        valid_df = valid_df[valid_df["signal_mode"].notna()].copy()
        valid_df["signal_mode"] = (
            valid_df["signal_mode"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace(mode_aliases)
        )
        valid_df = valid_df[valid_df["signal_mode"].isin(SIGNAL_MODES)].copy()
        if valid_df.empty:
            print("[Visualization] Warning: No valid signal_mode rows in training_log.csv; skipping fig6.")
            return
        modes = [m for m in SIGNAL_MODES if m in set(valid_df["signal_mode"].astype(str))]
        configs = [
            (algo, mode, f"{label} ({SIGNAL_MODE_SHORT.get(mode, mode)})")
            for mode in modes
            for algo, label in [("Q-Learning", "Q-Learning"), ("DQN", "DQN")]
            if not valid_df[(valid_df["agent"] == algo) & (valid_df["signal_mode"].astype(str) == mode)].empty
        ]
    else:
        if valid_df.empty:
            print("[Visualization] Warning: No valid rows in training_log.csv; skipping fig6.")
            return
        configs = [
            ("Q-Learning", None, "Tabular Q-Learning"),
            ("DQN", None, "Deep Q-Network"),
        ]

    has_scenarios = (
        "scenario" in valid_df.columns
        and set(["normal", "peak"]).issubset(set(valid_df["scenario"].astype(str).str.lower()))
    )
    if not has_scenarios:
        n_cols = len(configs)
        fig, axes = plt.subplots(2, n_cols, figsize=(6.5 * n_cols, 7.2), squeeze=False, sharey="row")
        for col_idx, (algo, mode, algo_label) in enumerate(configs):
            mask = valid_df["agent"] == algo
            if mode is not None:
                mask = mask & (valid_df["signal_mode"].astype(str) == mode)
            sub = valid_df[mask].sort_values("episode")
            if sub.empty:
                continue
            color = _algo_color(algo)
            win = max(5, min(15, round(len(sub) * 0.1)))
            axes[0, col_idx].plot(sub["episode"], sub["cumulative_reward"], color=color, alpha=0.22, linewidth=0.9)
            axes[0, col_idx].plot(sub["episode"], sub["cumulative_reward"].rolling(win, min_periods=1).mean(), color=color, linewidth=2.2, label=f"MA-{win}")
            axes[0, col_idx].set_title(f"{algo_label} — {len(sub)} tập", fontweight="bold")
            if col_idx == 0:
                axes[0, col_idx].set_ylabel("Phần thưởng tích lũy")
            axes[0, col_idx].legend(loc="lower right", frameon=True)
            axes[1, col_idx].plot(sub["episode"], sub["avg_waiting_time"], color=color, alpha=0.22, linewidth=0.9)
            axes[1, col_idx].plot(sub["episode"], sub["avg_waiting_time"].rolling(win, min_periods=1).mean(), color=color, linewidth=2.2, label=f"MA-{win}")
            axes[1, col_idx].set_xlabel("Tập huấn luyện (Episode)")
            if col_idx == 0:
                axes[1, col_idx].set_ylabel("Thời gian chờ TB (s)")
            axes[1, col_idx].legend(loc="upper right", frameon=True)
        fig.tight_layout()
        save_and_sync_figure(fig, "fig6_rl_learning_curves_comparison.png")
        return

    n_cols = len(configs)
    fig, axes = plt.subplots(
        3,
        n_cols,
        figsize=(6.8 * n_cols, 9.6),
        squeeze=False,
    )

    scenario_rows = [
        ("normal", "(a) Chờ TB S1 Normal (s)"),
        ("peak", "(b) Chờ TB S2 Peak (s)"),
    ]

    # Pre-compute shared y-limits across all columns for rows (a) and (b)
    row_max_all: dict[int, float] = {0: 0.0, 1: 0.0}
    for algo, mode, _ in configs:
        mask = valid_df["agent"] == algo
        if mode is not None:
            mask = mask & (valid_df["signal_mode"].astype(str) == mode)
        sub = valid_df[mask].sort_values("episode").copy()
        if not sub.empty:
            sc_col = sub["scenario"].astype(str).str.lower()
            for r_idx, (sc_key, _) in enumerate(scenario_rows):
                sc_vals = sub[sc_col == sc_key]["avg_waiting_time"]
                if not sc_vals.empty:
                    row_max_all[r_idx] = max(row_max_all[r_idx], float(sc_vals.max()))

    for col_idx, (algo, mode, algo_label) in enumerate(configs):
        mask = valid_df["agent"] == algo
        if mode is not None:
            mask = mask & (valid_df["signal_mode"].astype(str) == mode)
        sub = valid_df[mask].sort_values("episode").copy()
        if sub.empty:
            continue
        sub["scenario_norm"] = sub["scenario"].astype(str).str.lower()
        color = _algo_color(algo)
        total_eps = len(sub)

        eps_hit = None
        if "epsilon" in sub.columns:
            e_rows = sub[sub["epsilon"] <= 0.0501]
            if not e_rows.empty:
                eps_hit = int(e_rows["episode"].iloc[0])

        # Rows 0 & 1: training waiting time separated by scenario (shared scale per row)
        for r_idx, (sc_key, row_ylabel) in enumerate(scenario_rows):
            ax = axes[r_idx, col_idx]
            sc_sub = sub[sub["scenario_norm"] == sc_key].sort_values("episode")
            if sc_sub.empty:
                continue
            win = max(5, min(15, round(len(sc_sub) * 0.12)))
            ep_sc = sc_sub["episode"].to_numpy()
            w_sc = sc_sub["avg_waiting_time"]
            roll_mean = w_sc.rolling(window=win, min_periods=1).mean()
            roll_std = w_sc.rolling(window=win, min_periods=2).std().fillna(0.0)

            ax.plot(ep_sc, w_sc, color=color, alpha=0.22, linewidth=0.9, label="Từng tập")
            ax.fill_between(
                ep_sc,
                np.maximum(0.0, roll_mean - roll_std),
                roll_mean + roll_std,
                color=color,
                alpha=0.14,
                linewidth=0,
                label="±1 ĐLC trượt",
            )
            ax.plot(ep_sc, roll_mean, color=color, linewidth=2.3, label=f"TB trượt MA-{win}")
            if eps_hit is not None:
                ax.axvline(eps_hit, color="#6b7280", linestyle=":", linewidth=1.2, alpha=0.85, label=f"ε = 0,05 (tập {eps_hit})")

            if r_idx == 0:
                ax.set_title(f"{algo_label} — {total_eps} tập", fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(row_ylabel)
            ax.set_xlim(0, total_eps + max(3, int(total_eps * 0.02)))
            ax.set_ylim(0.0, max(row_max_all[r_idx] * 1.12, 10.0))
            ax.tick_params(labelleft=True)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.2, ncol=2)

        # Row 2: training loss per 6-episode cycle (independent scale per agent)
        ax_loss = axes[2, col_idx]
        lc = _extract_cycle_loss(sub)
        if not lc.empty:
            loss_win = max(3, min(7, round(len(lc) * 0.14)))
            loss_ma = lc["avg_loss"].rolling(window=loss_win, min_periods=1).mean()
            is_ql = "q-learning" in algo.lower()
            metric_lbl = "Sai số TD |δ| (chu kỳ 6 tập)" if is_ql else "Smooth L1 Loss (chu kỳ 6 tập)"
            y_lbl = "(c) Sai số TD TB |δ|" if is_ql else "(c) Smooth L1 (Huber) Loss"

            ax_loss.plot(
                lc["episode"],
                lc["avg_loss"],
                color=color,
                alpha=0.35,
                linewidth=1.1,
                marker="o",
                markersize=3.6,
                label=metric_lbl,
                zorder=3,
            )
            ax_loss.plot(
                lc["episode"],
                loss_ma,
                color=color,
                linewidth=2.4,
                label=f"TB trượt MA-{loss_win} chu kỳ",
                zorder=4,
            )
            if eps_hit is not None:
                ax_loss.axvline(eps_hit, color="#6b7280", linestyle=":", linewidth=1.2, alpha=0.85, label=f"ε = 0,05 (tập {eps_hit})")

            # Annotate start and end values cleanly for quick reading
            l_first = float(lc["avg_loss"].iloc[0])
            l_last = float(lc["avg_loss"].iloc[-1])
            y_min = float(lc["avg_loss"].min())
            y_max = float(lc["avg_loss"].max())
            span = max(y_max - y_min, y_max * 0.15, 1e-4)
            ax_loss.set_ylim(max(0.0, y_min - span * 0.22), y_max + span * 0.42)
            dec = 3 if is_ql else 4
            ax_loss.annotate(
                f"Đầu: {_fmt_vi(l_first, dec)} | Cuối: {_fmt_vi(l_last, dec)}",
                xy=(0.025, 0.06),
                xycoords="axes fraction",
                ha="left",
                va="bottom",
                fontsize=8.3,
                color="#1f2937",
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#9ca3af", "alpha": 0.9, "lw": 0.7},
            )
            ax_loss.set_ylabel(y_lbl)

        ax_loss.set_xlim(0, total_eps + max(3, int(total_eps * 0.02)))
        ax_loss.set_xlabel("Tập huấn luyện (Episode)")
        ax_loss.tick_params(labelleft=True)
        ax_loss.grid(True, linestyle="--", alpha=0.35)
        ax_loss.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.1)

    if CURRENT_TOPOLOGY == "3x3":
        title = "Cấu hình 3x3: Đường cong hội tụ huấn luyện gốc (S1 Normal, S2 Peak và Loss)"
    elif CURRENT_TOPOLOGY in ("5x3", "5x3_transfer"):
        title = "Cấu hình 5x3: Đường cong tinh chỉnh chuyển giao từ 3x3 (S1 Normal, S2 Peak và Loss)"
    else:
        title = "So sánh hội tụ huấn luyện RL (Q-Learning vs Dueling Double-DQN, min_green = 15s)"

    fig.suptitle(title, fontweight="bold", fontsize=13.0, y=1.005)
    fig.tight_layout()
    save_and_sync_figure(fig, "fig6_rl_learning_curves_comparison.png")


def plot_fig7_rl_inference_time(raw_df: pd.DataFrame) -> None:
    """Figure 7: Decision Inference Time Comparison (Mean, P95, and Distribution, separated by signal_mode)."""
    modes = _resolve_modes(raw_df)
    algos = _resolve_algos(raw_df)
    has_modes = len(modes) >= 2 and "signal_mode" in raw_df.columns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    if has_modes:
        groups = [(a, m) for a in algos for m in modes]
        x = np.arange(len(groups))
        bar_w = 0.34
        means, stds, p95s, labels = [], [], [], []
        for a, m in groups:
            sub = raw_df[(raw_df["algorithm"] == a) & (raw_df["signal_mode"] == m)]
            means.append(float(sub["inference_time_mean_ms"].mean()) if not sub.empty else 0.0)
            stds.append(float(sub["inference_time_mean_ms"].std(ddof=1)) if len(sub) > 1 else 0.0)
            p95s.append(float(sub["inference_time_p95_ms"].mean()) if not sub.empty else 0.0)
            labels.append(f"{a}\n[{SIGNAL_MODE_SHORT.get(m, m)}]")
        mean_vals = np.array(means)
        mean_errs = np.array(stds)
        p95_vals = np.array(p95s)
    else:
        stats_by_algo = raw_df.groupby("algorithm").agg({
            "inference_time_mean_ms": ["mean", "std"],
            "inference_time_p95_ms": "mean",
            "inference_time_max_ms": "mean",
        }).reindex(algos)
        x = np.arange(len(algos))
        bar_w = 0.34
        mean_vals = stats_by_algo[("inference_time_mean_ms", "mean")].values
        mean_errs = stats_by_algo[("inference_time_mean_ms", "std")].values
        p95_vals = stats_by_algo[("inference_time_p95_ms", "mean")].values
        labels = algos

    bars1 = ax1.bar(x - bar_w / 2, mean_vals, yerr=mean_errs, width=bar_w, label="Độ trễ trung bình (ms)", color="#1f77b4", edgecolor="black", capsize=3, alpha=0.9)
    bars2 = ax1.bar(x + bar_w / 2, p95_vals, width=bar_w, label="Độ trễ phân vị P95 (ms)", color="#ff7f0e", edgecolor="black", alpha=0.9)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax1.annotate(
            f"{h:.3f}",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Thời gian suy luận mỗi quyết định (ms)")
    ax1.set_title("(a) Độ trễ suy luận trung bình và phân vị P95", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True)
    ax1.set_ylim(0, max(float(np.max(p95_vals)), float(np.max(mean_vals))) * 1.25)

    if has_modes:
        plot_inf = raw_df.copy()
        plot_inf["signal_mode_vi"] = plot_inf["signal_mode"].map(SIGNAL_MODE_SHORT).fillna(plot_inf["signal_mode"])
        sns.boxplot(
            data=plot_inf,
            x="algorithm",
            y="inference_time_mean_ms",
            hue="signal_mode_vi",
            order=algos,
            hue_order=[SIGNAL_MODE_SHORT.get(m, m) for m in modes],
            ax=ax2,
        )
        ax2.legend(title="Chế độ pha", loc="upper left", frameon=True)
    else:
        palette = [_algo_color(a) for a in algos]
        sns.boxplot(data=raw_df, x="algorithm", y="inference_time_mean_ms", order=algos, palette=palette, hue="algorithm", legend=False, ax=ax2)

    ax2.set_yscale("log")
    ax2.set_xlabel("")
    ax2.set_ylabel("Thời gian suy luận TB mỗi lượt (ms, thang log)")
    ax2.set_title("(b) Phân phối thời gian suy luận (Tra bảng O(1) vs Mạng MLP)", fontweight="bold")

    fig.tight_layout()
    save_and_sync_figure(fig, "fig7_rl_inference_time_comparison.png")


def _plot_radar_panel(ax_rad: plt.Axes, df: pd.DataFrame, title: str) -> None:
    """Plot 6-axis multi-objective radar chart for a single signal mode."""
    categories = [
        "Hiệu quả\nthời gian chờ",
        "Giảm thiểu\nđộ trễ",
        "Kiểm soát\nhàng chờ",
        "Thông lượng\nnút giao",
        "Giảm phát thải\nCO₂ / xe",
        "Công bằng\ntheo hướng",
    ]
    algos = _resolve_algos(df)
    mean_df = df.groupby("algorithm").mean(numeric_only=True).reindex(algos)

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

    for algo in algos:
        vals = scores.loc[algo].tolist()
        vals += vals[:1]
        ax_rad.plot(angles, vals, label=algo, color=_algo_color(algo), linewidth=2.1)
        ax_rad.fill(angles, vals, color=_algo_color(algo), alpha=0.14)

    ax_rad.set_theta_offset(np.pi / 2)
    ax_rad.set_theta_direction(-1)
    ax_rad.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=8.5, fontweight="bold")
    ax_rad.set_ylim(0.2, 1.05)
    ax_rad.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_rad.set_yticklabels(["40%", "60%", "80%", "100%"], fontsize=8)
    ax_rad.set_title(title, y=1.12, fontweight="bold")
    ax_rad.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), frameon=True)


def plot_fig8_radar_and_switching_tradeoff(raw_df: pd.DataFrame) -> None:
    """Figure 8: 6-Axis Multi-Objective Radar (per signal mode) and Effective Green Ratio Trade-Off."""
    modes = _resolve_modes(raw_df)
    if len(modes) >= 2:
        fig = plt.figure(figsize=(21, 6.5))
        ax_rad1 = fig.add_subplot(1, 3, 1, polar=True)
        ax_rad2 = fig.add_subplot(1, 3, 2, polar=True)
        ax_eg = fig.add_subplot(1, 3, 3)

        _plot_radar_panel(
            ax_rad1,
            raw_df[raw_df["signal_mode"] == modes[0]],
            f"(a) Biểu đồ đa mục tiêu ({SIGNAL_MODE_TITLE.get(modes[0], modes[0])})",
        )
        _plot_radar_panel(
            ax_rad2,
            raw_df[raw_df["signal_mode"] == modes[1]],
            f"(b) Biểu đồ đa mục tiêu ({SIGNAL_MODE_TITLE.get(modes[1], modes[1])})",
        )
        eg_title = "(c) Tỷ lệ đèn xanh hiệu dụng (min_green = 15s)"
    else:
        fig = plt.figure(figsize=(15.5, 6.5))
        ax_rad = fig.add_subplot(1, 2, 1, polar=True)
        ax_eg = fig.add_subplot(1, 2, 2)
        _plot_radar_panel(ax_rad, raw_df, "(a) Biểu đồ đa mục tiêu 6 trục")
        eg_title = "(b) Tỷ lệ đèn xanh hiệu dụng (min_green = 15s)"

    _grouped_bar_with_ci(
        ax_eg, raw_df, "effective_green_ratio",
        "Tỷ lệ đèn xanh hiệu dụng (1 - tổng thời gian vàng / 3.600s)",
        eg_title,
        legend_loc="lower left",
    )
    eg_min = float(raw_df["effective_green_ratio"].min()) if not raw_df.empty else 0.75
    ax_eg.set_ylim(min(0.75, max(0.0, eg_min - 0.05)), 1.0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig8_radar_and_switching_tradeoff.png")


def main() -> None:
    global FIGURES_DIR, CURRENT_TOPOLOGY

    parser = argparse.ArgumentParser(description="Generate publication-quality figures for 3x3 / 5x3 benchmarks.")
    parser.add_argument(
        "--topology",
        choices=["3x3", "5x3", "5x3_transfer"],
        default="5x3",
        help="Result directory to plot (default: 5x3).",
    )
    args = parser.parse_args()
    CURRENT_TOPOLOGY = args.topology

    setup_plot_style()
    base_res = os.path.join(PROJECT_ROOT, "results") if args.topology == "5x3" else os.path.join(PROJECT_ROOT, "results", args.topology)
    FIGURES_DIR = os.path.join(base_res, "figures")
    if args.topology == "5x3":
        cleanup_stale_figures()

    raw_path = os.path.join(base_res, "raw_benchmark_metrics.csv")
    peak_path = os.path.join(base_res, "peak_dynamics.csv")
    train_path = os.path.join(base_res, "training_log.csv")
    if not os.path.exists(train_path) and args.topology == "5x3_transfer":
        finetune_log = os.path.join(PROJECT_ROOT, "results", "5x3_finetuned", "training_log.csv")
        if os.path.exists(finetune_log):
            train_path = finetune_log

    raw_df = pd.read_csv(raw_path) if os.path.exists(raw_path) else None
    peak_df = pd.read_csv(peak_path) if os.path.exists(peak_path) else None
    train_df = pd.read_csv(train_path) if os.path.exists(train_path) else None
    for extra_log in ("training_log_dqn_split.csv", "training_log_dqn_symmetric.csv"):
        extra_path = os.path.join(base_res, extra_log)
        if os.path.exists(extra_path):
            extra_df = pd.read_csv(extra_path)
            if train_df is None:
                train_df = extra_df
            else:
                has_dqn_mode = (
                    (train_df["agent"] == "DQN")
                    & (train_df["signal_mode"].astype(str) == str(extra_df["signal_mode"].iloc[0]))
                ).any()
                if not has_dqn_mode:
                    train_df = pd.concat([train_df, extra_df], ignore_index=True)

    if raw_df is not None:
        plot_fig1_waiting_time_and_delay(raw_df)
        plot_fig2_queue_length_comparison(raw_df)
        plot_fig3_max_p95_waiting_time(raw_df)
        plot_fig4_throughput_co2_comparison(raw_df)
        plot_fig7_rl_inference_time(raw_df)
        plot_fig8_radar_and_switching_tradeoff(raw_df)

    if peak_df is not None:
        plot_fig5_peak_dynamics(peak_df)

    if train_df is not None:
        plot_fig6_rl_learning_curves(train_df)

    print(f"[Visualization] Successfully generated and synced figures for {args.topology} (300 DPI)!")


if __name__ == "__main__":
    main()
