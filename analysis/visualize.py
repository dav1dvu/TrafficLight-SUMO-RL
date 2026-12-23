"""Core 5-Figure Visualization Suite for Traffic Signal Control Benchmarks (300 DPI).

Generates the 5 core figures for each configuration (`3x3` and `5x3_transfer`) and
syncs them to `latex/Hinhve/{topology}_fig*.png`, removing legacy `fig6..fig8` and
`fig_fd_*` images:
  1. fig1_waiting_time_delay.png
  2. fig2_queue_length.png
  3. fig3_throughput_and_peak_dynamics.png
  4. fig4_signal_timing_allocation.png
  5. fig5_rl_learning_curves.png
"""

from __future__ import annotations

import argparse
import glob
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

SCENARIO_LABELS = {
    "normal": "KB1: Bình thường",
    "peak": "KB2: Cao điểm",
}

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
LATEX_IMG_DIR = os.path.join(PROJECT_ROOT, "latex", "Hinhve")
CURRENT_TOPOLOGY = "5x3"

STALE_PATTERNS = [
    "fig1_waiting_time_delay_comparison.png",
    "fig2_queue_length_comparison.png",
    "fig3_max_p95_waiting_time.png",
    "fig4_throughput_co2_comparison.png",
    "fig5_peak_dynamics.png",
    "fig6_*.png",
    "fig7_*.png",
    "fig8_*.png",
    "fig9_*.png",
    "fig10_*.png",
    "fig_fd_*.png",
    "*_fig1_waiting_time_delay_comparison.png",
    "*_fig2_queue_length_comparison.png",
    "*_fig3_max_p95_waiting_time.png",
    "*_fig4_throughput_co2_comparison.png",
    "*_fig5_peak_dynamics.png",
    "*_fig6_*.png",
    "*_fig7_*.png",
    "*_fig8_*.png",
    "*_fig_fd_*.png",
]


def cleanup_stale_figures() -> None:
    """Remove legacy fig6..fig8, old fig1..fig5 names, and fig_fd_* images."""
    for folder in (FIGURES_DIR, LATEX_IMG_DIR):
        if not os.path.isdir(folder):
            continue
        for pat in STALE_PATTERNS:
            for fpath in glob.glob(os.path.join(folder, pat)):
                if os.path.isfile(fpath):
                    os.remove(fpath)
                    print(f"[Visualization] Removed stale figure: {fpath}")


def setup_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.titlesize": 13.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })


def save_and_sync_figure(fig: plt.Figure, filename: str) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(LATEX_IMG_DIR, exist_ok=True)
    dest_results = os.path.join(FIGURES_DIR, filename)
    fig.savefig(dest_results, dpi=300, bbox_inches="tight")
    if CURRENT_TOPOLOGY in ("3x3", "5x3_transfer"):
        shutil.copyfile(dest_results, os.path.join(LATEX_IMG_DIR, f"{CURRENT_TOPOLOGY}_{filename}"))
    else:
        shutil.copyfile(dest_results, os.path.join(LATEX_IMG_DIR, filename))
    plt.close(fig)
    print(f"[Visualization] Saved & Synced: {filename}")


def _ci95_margin(vals: np.ndarray) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    se = float(np.std(vals, ddof=1)) / np.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    return t_crit * se


def _resolve_algos(df: pd.DataFrame) -> list[str]:
    if "algorithm" not in df.columns:
        return ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
    present = set(df["algorithm"].astype(str))
    ordered = [a for a in ALGOS if a in present]
    extras = sorted(a for a in present if a not in ALGOS)
    return ordered + extras if (ordered or extras) else ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]


def _algo_color(algo: str) -> str:
    return ALGO_COLORS.get(algo, "#6b7280")


def _resolve_modes(df: pd.DataFrame) -> list[str]:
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
    if metric not in raw_df.columns:
        ax.set_title(f"{title} (N/A)", fontweight="bold")
        return
    modes = _resolve_modes(raw_df)
    algos = _resolve_algos(raw_df)
    groups = [(m, sc) for m in modes for sc in SCENARIOS]
    indices = np.arange(len(groups))
    bar_width = 0.76 / max(len(algos), 1)

    for i, algo in enumerate(algos):
        pos = indices + (i - (len(algos) - 1) / 2) * bar_width
        means, errs = [], []
        for mode, sc in groups:
            mask = (raw_df["scenario"] == sc) & (raw_df["algorithm"] == algo)
            if mode != "default" and "signal_mode" in raw_df.columns:
                mask = mask & (raw_df["signal_mode"] == mode)
            vals = raw_df[mask][metric].dropna().values
            means.append(float(np.mean(vals)) if len(vals) else 0.0)
            errs.append(_ci95_margin(vals))
        ax.bar(
            pos, means, yerr=errs, width=bar_width, label=algo,
            color=_algo_color(algo), edgecolor="black", linewidth=0.7,
            capsize=3, alpha=0.9, zorder=3,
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


def plot_fig1_waiting_time_delay(raw_df: pd.DataFrame) -> None:
    """Figure 1: Average waiting time and travel delay across normal & peak (95% CI)."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    _grouped_bar_with_ci(
        axes[0], raw_df, "system_avg_wait_s",
        "Thời gian chờ hệ thống TB (s)", "(a) Thời gian chờ toàn hệ thống (95% CI)",
    )
    _grouped_bar_with_ci(
        axes[1], raw_df, "avg_waiting_time_s",
        "Thời gian chờ qua nút TB (s)", "(b) Thời gian chờ xe qua nút (95% CI)",
    )
    _grouped_bar_with_ci(
        axes[2], raw_df, "avg_delay_s",
        "Độ trễ hành trình TB (s)", "(c) Độ trễ SUMO Time Loss (95% CI)",
    )
    fig.tight_layout()
    save_and_sync_figure(fig, "fig1_waiting_time_delay.png")


def plot_fig2_queue_length(raw_df: pd.DataFrame) -> None:
    """Figure 2: Mean queue length in vehicles, physical meters, and PCU."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    algos = _resolve_algos(raw_df)
    palette = [_algo_color(a) for a in algos]
    modes = _resolve_modes(raw_df)
    plot_df = raw_df.copy()
    if "signal_mode" in plot_df.columns and modes != ["default"]:
        plot_df["mode_scenario"] = plot_df["signal_mode"].astype(str) + "::" + plot_df["scenario"].astype(str)
        order = [f"{m}::{sc}" for m in modes for sc in SCENARIOS]
        x_labels = [f"{SCENARIO_LABELS[sc]}\n[{SIGNAL_MODE_SHORT.get(m, m)}]" for m in modes for sc in SCENARIOS]
        x_col = "mode_scenario"
    else:
        order = SCENARIOS
        x_labels = [SCENARIO_LABELS[s] for s in SCENARIOS]
        x_col = "scenario"

    panels = [
        (axes[0], "mean_queue_veh", "Hàng đợi TB (xe)", "(a) Chiều dài hàng đợi TB (xe)"),
        (axes[1], "mean_queue_m", "Hàng đợi TB (m)", "(b) Chiều dài hàng đợi vật lý (m)"),
        (axes[2], "mean_queue_pcu", "Hàng đợi TB (PCU)", "(c) Chiều dài hàng đợi quy đổi (PCU)"),
    ]
    for ax, col, ylabel, title in panels:
        if col not in plot_df.columns:
            ax.set_title(f"{title} (N/A)", fontweight="bold")
            continue
        sns.boxplot(
            data=plot_df, x=x_col, y=col, hue="algorithm",
            order=order, hue_order=algos, palette=palette,
            ax=ax, boxprops={"alpha": 0.85},
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(x_labels)
        ax.legend(loc="upper left", frameon=True, framealpha=0.9)
        ax.set_ylim(bottom=0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig2_queue_length.png")


def plot_fig3_throughput_and_peak_dynamics(raw_df: pd.DataFrame, peak_df: pd.DataFrame | None) -> None:
    """Figure 3: Throughput (veh/h), completion rate (%), and 3,600s peak queue evolution."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.8))
    _grouped_bar_with_ci(
        axes[0], raw_df, "throughput_veh_h",
        "Thông lượng (xe/giờ)", "(a) Thông lượng giải tỏa (95% CI)", legend_loc="lower right",
    )
    _grouped_bar_with_ci(
        axes[1], raw_df, "completion_rate_pct",
        "Tỷ lệ hoàn thành (%)", "(b) Tỷ lệ hoàn thành chuyến (%)", legend_loc="lower left",
    )
    if "completion_rate_pct" in raw_df.columns:
        axes[1].set_ylim(0, 105)

    ax_dyn = axes[2]
    if peak_df is not None and not peak_df.empty and "total_queue_m" in peak_df.columns:
        algos = _resolve_algos(peak_df)
        for algo in algos:
            sub = peak_df[peak_df["algorithm"] == algo].sort_values("step_time")
            if sub.empty:
                continue
            sub_mean = sub.groupby("step_time")["total_queue_m"].mean().reset_index()
            lw = 2.0 if algo in ("Max-Pressure", "DQN", "DQN (Fine-Tuned)") else 1.4
            ax_dyn.plot(
                sub_mean["step_time"], sub_mean["total_queue_m"],
                label=algo, color=_algo_color(algo), linewidth=lw, alpha=0.9,
            )
        ax_dyn.set_xlabel("Thời gian mô phỏng (giây)")
        ax_dyn.set_ylabel("Chiều dài hàng đợi (m)")
        ax_dyn.set_title("(c) Diễn biến hàng đợi KB2 Cao điểm (3.600s)", fontweight="bold")
        ax_dyn.legend(loc="upper left", frameon=True)
        ax_dyn.set_ylim(bottom=0)
    else:
        ax_dyn.set_title("(c) Diễn biến hàng đợi cao điểm (chưa có dữ liệu)", fontweight="bold")

    fig.tight_layout()
    save_and_sync_figure(fig, "fig3_throughput_and_peak_dynamics.png")


def plot_fig4_signal_timing_allocation(raw_df: pd.DataFrame) -> None:
    """Figure 4: Actual green phase allocation (P0..P3), mean cycle, switches, and eff. green."""
    phase_cols = ["mean_green_p0_s", "mean_green_p1_s", "mean_green_p2_s", "mean_green_p3_s"]
    phase_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    phase_labels = ["Pha 0", "Pha 1", "Pha 2", "Pha 3"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    algos = _resolve_algos(raw_df)

    # Panel (a): Stacked mean green duration per phase (P0..P3)
    ax0 = axes[0, 0]
    if all(c in raw_df.columns for c in phase_cols):
        grp = raw_df.groupby("algorithm")[phase_cols].mean().reindex(algos).fillna(0.0)
        x = np.arange(len(algos))
        bottom = np.zeros(len(algos))
        for col, color, label in zip(phase_cols, phase_colors, phase_labels):
            vals = grp[col].values
            ax0.bar(x, vals, width=0.58, bottom=bottom, label=label, color=color, edgecolor="black", linewidth=0.6)
            bottom += vals
        ax0.set_xticks(x)
        ax0.set_xticklabels(algos, rotation=15, ha="right")
        ax0.set_ylabel("Tổng thời lượng xanh TB / chu kỳ (s)")
        ax0.set_title("(a) Phân bổ thời lượng đèn xanh TB 4 pha (Pha 0..3)", fontweight="bold")
        ax0.legend(loc="upper right", frameon=True)
        ax0.set_ylim(bottom=0)
    else:
        ax0.set_title("(a) Phân bổ thời lượng đèn xanh 4 pha (N/A)", fontweight="bold")

    _grouped_bar_with_ci(
        axes[0, 1], raw_df, "mean_cycle_s",
        "Chu kỳ đèn TB (s)", "(b) Chu kỳ tín hiệu thực tế trung bình (95% CI)",
    )
    _grouped_bar_with_ci(
        axes[1, 0], raw_df, "phase_switch_count",
        "Số lần chuyển pha", "(c) Số lần chuyển pha trong 3.600s (95% CI)",
    )
    _grouped_bar_with_ci(
        axes[1, 1], raw_df, "effective_green_ratio",
        "Tỷ lệ xanh hiệu dụng", "(d) Tỷ lệ đèn xanh hiệu dụng (95% CI)", legend_loc="lower left",
    )
    if "effective_green_ratio" in raw_df.columns and not raw_df.empty:
        eg_min = float(raw_df["effective_green_ratio"].min())
        axes[1, 1].set_ylim(min(0.75, max(0.0, eg_min - 0.05)), 1.0)

    fig.tight_layout()
    save_and_sync_figure(fig, "fig4_signal_timing_allocation.png")


def plot_fig5_rl_learning_curves(train_df: pd.DataFrame) -> None:
    """Figure 5: RL training convergence curves (cumulative reward & validation wait)."""
    required_cols = [c for c in ("agent", "episode", "cumulative_reward", "avg_waiting_time") if c in train_df.columns]
    valid_df = train_df.dropna(subset=required_cols).copy() if required_cols else train_df.copy()
    if valid_df.empty:
        print("[Visualization] Warning: No valid rows in training_log.csv; skipping fig5.")
        return

    if "signal_mode" in valid_df.columns:
        valid_df["signal_mode"] = (
            valid_df["signal_mode"].astype(str).str.strip().str.lower().replace({
                "split": "split_4phase",
                "symmetric": "symmetric_4phase",
            })
        )
        modes = [m for m in SIGNAL_MODES if m in set(valid_df["signal_mode"].astype(str))]
        configs = [
            (algo, mode, f"{algo} ({SIGNAL_MODE_SHORT.get(mode, mode)})")
            for mode in modes
            for algo in ("Q-Learning", "DQN")
            if not valid_df[(valid_df["agent"] == algo) & (valid_df["signal_mode"].astype(str) == mode)].empty
        ]
    else:
        configs = [("Q-Learning", None, "Q-Learning"), ("DQN", None, "DQN")]

    if not configs:
        print("[Visualization] Warning: No matching RL curves found; skipping fig5.")
        return

    n_cols = len(configs)
    fig, axes = plt.subplots(2, n_cols, figsize=(6.5 * n_cols, 7.5), squeeze=False)
    for col_idx, (algo, mode, label) in enumerate(configs):
        mask = valid_df["agent"] == algo
        if mode is not None:
            mask = mask & (valid_df["signal_mode"].astype(str) == mode)
        sub = valid_df[mask].sort_values("episode")
        ax_rew, ax_wait = axes[0, col_idx], axes[1, col_idx]
        color = _algo_color(algo)
        episodes = sub["episode"]
        rewards = sub["cumulative_reward"]
        waits = sub["avg_waiting_time"]

        win = 4
        ax_rew.plot(episodes, rewards, color=color, alpha=0.3, linestyle="--", linewidth=1.1, label="Từng tập")
        ax_rew.plot(episodes, rewards.rolling(win, min_periods=1).mean(), color=color, linewidth=2.2, label=f"MA-{win}")
        ax_rew.set_title(f"{label} — {len(sub)} tập", fontweight="bold")
        if col_idx == 0:
            ax_rew.set_ylabel("Phần thưởng tích lũy")
        ax_rew.legend(loc="lower right", frameon=True)

        ax_wait.plot(episodes, waits, color=color, alpha=0.3, linestyle="--", linewidth=1.1, label="Từng tập")
        ax_wait.plot(episodes, waits.rolling(win, min_periods=1).mean(), color=color, linewidth=2.2, label=f"MA-{win}")
        if "val_system_avg_wait_s" in sub.columns:
            val_sub = sub[sub["val_system_avg_wait_s"] > 0].drop_duplicates(subset=["val_system_avg_wait_s", "grad_steps"])
            if not val_sub.empty:
                ax_wait.plot(
                    val_sub["episode"], val_sub["val_system_avg_wait_s"],
                    color="black", marker="o", markersize=4.5, linewidth=1.4, linestyle="-.",
                    label="Chờ kiểm định (s)",
                )
        ax_wait.set_xlabel("Tập huấn luyện (Episode)")
        if col_idx == 0:
            ax_wait.set_ylabel("Thời gian chờ (s)")
        ax_wait.legend(loc="upper right", frameon=True)

    fig.suptitle("Đường cong hội tụ huấn luyện RL (Q-Learning 648×4 vs MLP DQN 32→128→64→4)", fontweight="bold", y=1.01)
    fig.tight_layout()
    save_and_sync_figure(fig, "fig5_rl_learning_curves.png")


def main() -> None:
    global FIGURES_DIR, CURRENT_TOPOLOGY

    parser = argparse.ArgumentParser(description="Generate 5 core publication figures (300 DPI).")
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

    if raw_df is not None:
        plot_fig1_waiting_time_delay(raw_df)
        plot_fig2_queue_length(raw_df)
        plot_fig3_throughput_and_peak_dynamics(raw_df, peak_df)
        plot_fig4_signal_timing_allocation(raw_df)

    if train_df is not None:
        plot_fig5_rl_learning_curves(train_df)

    print(f"[Visualization] Successfully generated and synced 5 core figures for {args.topology} (300 DPI)!")


if __name__ == "__main__":
    main()
