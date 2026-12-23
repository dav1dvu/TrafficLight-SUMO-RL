"""Fundamental Diagram (k - v - q) Fitting & Visualization for 3x3 & 5x3 RTOR Intersections.

Uses Edie-consistent per-lane macroscopic variables (controlled lanes only, excluding RTOR _0):
  - Density: k_pcu_km (PCU / km / controlled lane)
  - Space-mean speed: v_pcu_kmh / v_kmh (km/h)
  - Flow: q_edie_pcu_h = k_pcu_km * v_pcu_kmh (PCU / h / controlled lane),
          and q_pcu_h (per-lane stop-line discharge, PCU / h / controlled lane).

Fits both:
  1. Greenshields (1935): v(k) = v_f (1 - k/k_j), q(k) = v_f k (1 - k/k_j)
  2. Triangular MFD (Daganzo / Newell): q(k) = min(v_f * k, w * (k_j - k))

Enforces physical road/fleet bounds:
  - v_f <= 60.0 km/h (road/vehicle design speed limit 16.6 m/s = 59.76 km/h)
  - k_j <= 280.0 PCU/km/lane (mixed SL2015 2-abreast motorcycles + cars + buses)
  - w in [5.0, 30.0] km/h (backward congestion wave speed)

Also exports intersection-total capacity estimates (`q_max_total_pcu_h`, `q_max_total_veh_h`).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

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

ALGO_ORDER = [
    "Fixed-Time",
    "Max-Pressure",
    "Q-Learning",
    "Q-Learning (Zero-Shot)",
    "Q-Learning (Fine-Tuned)",
    "DQN",
    "DQN (Zero-Shot)",
    "DQN (Fine-Tuned)",
]

CTRL_LANE_COUNTS: dict[str, int] = {
    "3x3": 8,
    "5x3": 12,
}

# Physical bounds matching net/mixed_vehicles.add.xml (maxSpeed = 16.6 m/s = 59.76 km/h)
MAX_FREE_FLOW_SPEED_KMH: float = 60.0
MAX_JAM_DENSITY_PCU_KM_LANE: float = 280.0
MIN_WAVE_SPEED_KMH: float = 5.0
MAX_WAVE_SPEED_KMH: float = 30.0

FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
LATEX_IMG_DIR = os.path.join(PROJECT_ROOT, "latex", "Hinhve")


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def fit_greenshields(k: np.ndarray, v: np.ndarray, q: np.ndarray) -> dict[str, float]:
    """Fit Greenshields model q(k) = v_f * k * (1 - k / k_j) with physical per-lane bounds."""
    mask = np.isfinite(k) & np.isfinite(v) & np.isfinite(q) & (k > 0)
    k_clean = k[mask]
    v_clean = v[mask]
    q_clean = q[mask]
    if len(k_clean) < 3:
        return {
            "v_f_kmh": 0.0,
            "k_j_pcu_km": 0.0,
            "k_c_pcu_km": 0.0,
            "q_max_pcu_h": 0.0,
            "r2_greenshields": 0.0,
        }

    k_max = float(np.max(k_clean))
    v_max = float(np.max(v_clean))
    try:
        slope, intercept = np.polyfit(k_clean, v_clean, 1)
    except np.linalg.LinAlgError:
        slope, intercept = -0.25, min(max(v_max, 25.0), MAX_FREE_FLOW_SPEED_KMH)

    vf_hi = MAX_FREE_FLOW_SPEED_KMH
    kj_lo = max(k_max * 1.02, 20.0)
    kj_hi = max(MAX_JAM_DENSITY_PCU_KM_LANE, kj_lo + 10.0)
    vf0 = float(np.clip(intercept, 15.0, vf_hi))
    kj0 = float(
        np.clip(
            -intercept / slope if slope < -1e-4 else k_max * 2.0,
            kj_lo,
            kj_hi,
        )
    )

    def _model_q(k_arr: np.ndarray, vf: float, kj: float) -> np.ndarray:
        return np.maximum(0.0, vf * k_arr * (1.0 - k_arr / kj))

    try:
        popt, _ = optimize.curve_fit(
            _model_q,
            k_clean,
            q_clean,
            p0=[vf0, kj0],
            bounds=([10.0, kj_lo], [vf_hi, kj_hi]),
            maxfev=6000,
        )
        v_f, k_j = float(popt[0]), float(popt[1])
    except RuntimeError:
        v_f, k_j = vf0, kj0

    q_pred = _model_q(k_clean, v_f, k_j)
    k_c = 0.5 * k_j
    q_max = 0.25 * v_f * k_j
    r2 = _r2_score(q_clean, q_pred)
    return {
        "v_f_kmh": round(v_f, 3),
        "k_j_pcu_km": round(k_j, 3),
        "k_c_pcu_km": round(k_c, 3),
        "q_max_pcu_h": round(q_max, 2),
        "r2_greenshields": round(r2, 4),
    }


def fit_triangular_mfd(k: np.ndarray, q: np.ndarray) -> dict[str, float]:
    """Fit Triangular MFD q(k) = min(v_f * k, w * (k_j - k)) with physical per-lane bounds."""
    mask = np.isfinite(k) & np.isfinite(q) & (k > 0)
    k_clean = k[mask]
    q_clean = q[mask]
    if len(k_clean) < 4:
        return {
            "tri_v_f_kmh": 0.0,
            "tri_w_kmh": 0.0,
            "tri_k_c_pcu_km": 0.0,
            "tri_q_max_pcu_h": 0.0,
            "tri_k_j_pcu_km": 0.0,
            "r2_triangular": 0.0,
        }

    k_max = float(np.max(k_clean))
    q_obs_max = float(np.max(q_clean))
    kc_hi = max(k_max * 1.1, 20.0)
    kc_init = float(np.clip(k_clean[int(np.argmax(q_clean))], 5.0, max(k_max * 0.9, 10.0)))
    vf_init = float(np.clip(q_obs_max / max(kc_init, 1.0), 10.0, MAX_FREE_FLOW_SPEED_KMH))

    def _tri_q(k_arr: np.ndarray, vf: float, kc: float, w: float) -> np.ndarray:
        q_cap = vf * kc
        return np.maximum(0.0, np.minimum(vf * k_arr, q_cap - w * (k_arr - kc)))

    try:
        popt, _ = optimize.curve_fit(
            _tri_q,
            k_clean,
            q_clean,
            p0=[vf_init, kc_init, 12.0],
            bounds=(
                [5.0, 3.0, MIN_WAVE_SPEED_KMH],
                [MAX_FREE_FLOW_SPEED_KMH, kc_hi, MAX_WAVE_SPEED_KMH],
            ),
            maxfev=6000,
        )
        vf, kc, w = float(popt[0]), float(popt[1]), float(popt[2])
    except RuntimeError:
        vf, kc, w = vf_init, kc_init, 12.0

    q_cap = vf * kc
    kj = min(MAX_JAM_DENSITY_PCU_KM_LANE, kc + (q_cap / max(w, 1e-6)))
    q_pred = _tri_q(k_clean, vf, kc, w)
    r2 = _r2_score(q_clean, q_pred)
    return {
        "tri_v_f_kmh": round(vf, 3),
        "tri_w_kmh": round(w, 3),
        "tri_k_c_pcu_km": round(kc, 3),
        "tri_q_max_pcu_h": round(q_cap, 2),
        "tri_k_j_pcu_km": round(kj, 3),
        "r2_triangular": round(r2, 4),
    }


def analyze_fundamental_diagram(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Fit Greenshields & Triangular MFD parameters per (topology, algo) on Edie-consistent 60s windows."""
    if raw_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    present_algos = [a for a in ALGO_ORDER if a in set(raw_df["algo"].astype(str))]
    extra_algos = sorted(a for a in set(raw_df["algo"].astype(str)) if a not in ALGO_ORDER)
    ordered_algos = present_algos + extra_algos

    has_edie = "q_edie_pcu_h" in raw_df.columns
    has_v_pcu = "v_pcu_kmh" in raw_df.columns
    has_q_total_pcu = "q_total_pcu_h" in raw_df.columns
    has_q_total_veh = "q_total_veh_h" in raw_df.columns

    for topo in sorted(set(raw_df["topology"].astype(str))):
        topo_df = raw_df[raw_df["topology"] == topo]
        n_ctrl = float(CTRL_LANE_COUNTS.get(topo, 8))
        for algo in ordered_algos:
            sub = topo_df[topo_df["algo"] == algo]
            if sub.empty:
                continue

            # Fit directly on 60s space-time windows (Edie-consistent per-lane units)
            k = sub["k_pcu_km"].to_numpy(dtype=np.float64)
            v = (sub["v_pcu_kmh"] if has_v_pcu else sub["v_kmh"]).to_numpy(dtype=np.float64)
            q_fit = (sub["q_edie_pcu_h"] if has_edie else sub["q_pcu_h"]).to_numpy(dtype=np.float64)
            q_pcu_lane = sub["q_pcu_h"].to_numpy(dtype=np.float64)
            q_veh_lane = sub["q_veh_h"].to_numpy(dtype=np.float64)

            gs = fit_greenshields(k, v, q_fit)
            tri = fit_triangular_mfd(k, q_fit)

            pcu_per_veh = (
                float(np.median(q_pcu_lane / np.maximum(q_veh_lane, 1e-6)))
                if len(q_veh_lane)
                else 0.525
            )
            q_max_veh_h = gs["q_max_pcu_h"] / max(pcu_per_veh, 1e-6)
            obs_total_pcu = (
                sub["q_total_pcu_h"].to_numpy(dtype=np.float64)
                if has_q_total_pcu
                else q_pcu_lane * n_ctrl
            )
            obs_total_veh = (
                sub["q_total_veh_h"].to_numpy(dtype=np.float64)
                if has_q_total_veh
                else q_veh_lane * n_ctrl
            )

            rows.append({
                "topology": topo,
                "algo": algo,
                **gs,
                "q_max_veh_h": round(q_max_veh_h, 2),
                "q_max_total_pcu_h": round(gs["q_max_pcu_h"] * n_ctrl, 2),
                "q_max_total_veh_h": round(q_max_veh_h * n_ctrl, 2),
                **tri,
                "max_observed_q_pcu_h": round(float(np.max(q_fit)), 2),
                "max_observed_q_veh_h": round(float(np.max(obs_total_veh)), 2),
                "max_observed_q_total_pcu_h": round(float(np.max(obs_total_pcu)), 2),
                "samples": int(len(sub)),
                "fit_flow_col": "q_edie_pcu_h" if has_edie else "q_pcu_h",
            })

    return pd.DataFrame(rows)


def _save_and_sync(fig: plt.Figure, filename: str, out_fig_dir: str) -> None:
    os.makedirs(out_fig_dir, exist_ok=True)
    os.makedirs(LATEX_IMG_DIR, exist_ok=True)
    dest_res = os.path.join(out_fig_dir, filename)
    dest_tex = os.path.join(LATEX_IMG_DIR, filename)
    fig.savefig(dest_res, dpi=300, bbox_inches="tight")
    shutil.copyfile(dest_res, dest_tex)
    plt.close(fig)
    print(f"[FD Visualization] Saved & Synced: {filename}")


def plot_fd_3panel(raw_df: pd.DataFrame, params_df: pd.DataFrame, topology: str, out_fig_dir: str) -> None:
    """Plot 3-panel Fundamental Diagram (q-k, v-k, v-q) in consistent per-lane Edie units."""
    sub_raw = raw_df[raw_df["topology"] == topology]
    sub_par = params_df[params_df["topology"] == topology]
    if sub_raw.empty:
        return

    algos = [a for a in ALGO_ORDER if a in set(sub_raw["algo"].astype(str))]
    extra = sorted(a for a in set(sub_raw["algo"].astype(str)) if a not in ALGO_ORDER)
    algos += extra

    q_col = "q_edie_pcu_h" if "q_edie_pcu_h" in sub_raw.columns else "q_pcu_h"
    v_col = "v_pcu_kmh" if "v_pcu_kmh" in sub_raw.columns else "v_kmh"

    fig, (ax_qk, ax_vk, ax_vq) = plt.subplots(1, 3, figsize=(19.5, 5.8))
    k_max_plot = max(float(sub_raw["k_pcu_km"].max()) * 1.05, 40.0)
    k_grid = np.linspace(0.0, k_max_plot, 250)

    for algo in algos:
        color = ALGO_COLORS.get(algo, "#374151")
        df_a = sub_raw[sub_raw["algo"] == algo]
        grp = df_a.groupby("demand_veh_h", as_index=False).mean(numeric_only=True).sort_values("k_pcu_km")

        ax_qk.scatter(df_a["k_pcu_km"], df_a[q_col], color=color, alpha=0.16, s=14)
        ax_qk.plot(grp["k_pcu_km"], grp[q_col], color=color, marker="o", markersize=4.5, linewidth=1.8, label=algo)

        ax_vk.scatter(df_a["k_pcu_km"], df_a[v_col], color=color, alpha=0.16, s=14)
        ax_vk.plot(grp["k_pcu_km"], grp[v_col], color=color, marker="o", markersize=4.5, linewidth=1.8, label=algo)

        ax_vq.scatter(df_a[q_col], df_a[v_col], color=color, alpha=0.16, s=14)
        ax_vq.plot(grp[q_col], grp[v_col], color=color, marker="o", markersize=4.5, linewidth=1.8, label=algo)

        par_row = sub_par[sub_par["algo"] == algo]
        if not par_row.empty:
            vf = float(par_row["v_f_kmh"].iloc[0])
            kj = float(par_row["k_j_pcu_km"].iloc[0])
            if vf > 0 and kj > 0:
                q_gs = np.maximum(0.0, vf * k_grid * (1.0 - k_grid / kj))
                v_gs = np.maximum(0.0, vf * (1.0 - k_grid / kj))
                ax_qk.plot(k_grid, q_gs, color=color, linestyle="--", linewidth=1.1, alpha=0.7)
                ax_vk.plot(k_grid, v_gs, color=color, linestyle="--", linewidth=1.1, alpha=0.7)
                ax_vq.plot(q_gs, v_gs, color=color, linestyle="--", linewidth=1.1, alpha=0.7)

    ax_qk.set_xlabel("Mật độ dòng xe k (PCU/km/làn)")
    ax_qk.set_ylabel("Lưu lượng Edie q (PCU/h/làn)")
    ax_qk.set_title(f"(a) Biểu đồ cơ bản q(k) — {topology}", fontweight="bold")
    ax_qk.set_xlim(left=0)
    ax_qk.set_ylim(bottom=0)
    ax_qk.grid(True, linestyle="--", alpha=0.35)
    ax_qk.legend(loc="best", frameon=True)

    ax_vk.set_xlabel("Mật độ dòng xe k (PCU/km/làn)")
    ax_vk.set_ylabel("Vận tốc không gian TB v (km/h)")
    ax_vk.set_title(f"(b) Quan hệ v(k) — {topology}", fontweight="bold")
    ax_vk.set_xlim(left=0)
    ax_vk.set_ylim(bottom=0, top=65)
    ax_vk.grid(True, linestyle="--", alpha=0.35)
    ax_vk.legend(loc="best", frameon=True)

    ax_vq.set_xlabel("Lưu lượng Edie q (PCU/h/làn)")
    ax_vq.set_ylabel("Vận tốc không gian TB v (km/h)")
    ax_vq.set_title(f"(c) Đường cong v(q) — {topology}", fontweight="bold")
    ax_vq.set_xlim(left=0)
    ax_vq.set_ylim(bottom=0, top=65)
    ax_vq.grid(True, linestyle="--", alpha=0.35)
    ax_vq.legend(loc="best", frameon=True)

    fig.suptitle(
        f"Fundamental Diagram Edie (k - v - q/làn) trên ngã tư {topology} RTOR (nét đứt = Greenshields fit)",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_and_sync(fig, f"fig_fd_{topology}_kvq.png", out_fig_dir)


def plot_capacity_shift(params_df: pd.DataFrame, out_fig_dir: str) -> None:
    """Plot q_max (PCU/h/lane) and critical density k_c (PCU/km/lane) shift between 3x3 and 5x3."""
    if params_df.empty or set(params_df["topology"]) < {"3x3", "5x3"}:
        return

    algos = [a for a in ALGO_ORDER if a in set(params_df["algo"].astype(str))]
    x = np.arange(len(algos))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))
    for ax, col, ylabel, title in [
        (ax1, "q_max_pcu_h", "Năng lực thông hành cực đại q_max (PCU/h/làn)", "(a) Dịch chuyển q_max theo làn (3x3 → 5x3)"),
        (ax2, "k_c_pcu_km", "Mật độ tới hạn k_c (PCU/km/làn)", "(b) Dịch chuyển ngưỡng mật độ tới hạn k_c (3x3 → 5x3)"),
    ]:
        v_3x3 = [
            float(params_df[(params_df["topology"] == "3x3") & (params_df["algo"] == a)][col].mean())
            if not params_df[(params_df["topology"] == "3x3") & (params_df["algo"] == a)].empty
            else 0.0
            for a in algos
        ]
        v_5x3 = [
            float(params_df[(params_df["topology"] == "5x3") & (params_df["algo"] == a)][col].mean())
            if not params_df[(params_df["topology"] == "5x3") & (params_df["algo"] == a)].empty
            else 0.0
            for a in algos
        ]
        ax.bar(x - w / 2, v_3x3, width=w, label="3x3 RTOR (Cơ sở)", color="#60a5fa", edgecolor="black", linewidth=0.7)
        ax.bar(x + w / 2, v_5x3, width=w, label="5x3 RTOR (Thực tế)", color="#1d4ed8", edgecolor="black", linewidth=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(algos, rotation=12, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="best", frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_ylim(bottom=0)

    fig.tight_layout()
    _save_and_sync(fig, "fig_fd_capacity_shift.png", out_fig_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Fundamental Diagram (k-v-q) CSVs and render 300 DPI plots.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="Input fd_raw_*.csv files (defaults to results/fd/fd_raw_3x3.csv & fd_raw_5x3.csv if present).",
    )
    parser.add_argument("--output-dir", type=str, default="results/fd")
    parser.add_argument("--fig-dir", type=str, default="results/figures")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })

    input_paths = args.inputs
    if not input_paths:
        candidates = [
            os.path.join(PROJECT_ROOT, "results", "fd", "fd_raw_3x3.csv"),
            os.path.join(PROJECT_ROOT, "results", "fd", "fd_raw_5x3.csv"),
        ]
        input_paths = [p for p in candidates if os.path.exists(p)]

    if not input_paths:
        print("[FD Analysis] No fd_raw_*.csv input files found; nothing to analyze.")
        return

    dfs = [pd.read_csv(p) for p in input_paths if os.path.exists(p)]
    raw_df = pd.concat(dfs, ignore_index=True)
    params_df = analyze_fundamental_diagram(raw_df)

    os.makedirs(args.output_dir, exist_ok=True)
    out_csv = os.path.join(args.output_dir, "fd_parameters_summary.csv")
    params_df.to_csv(out_csv, index=False)
    print(f"[FD Analysis] Saved parameters -> {out_csv}")

    for topo in sorted(set(raw_df["topology"].astype(str))):
        plot_fd_3panel(raw_df, params_df, topo, args.fig_dir)

    plot_capacity_shift(params_df, args.fig_dir)


if __name__ == "__main__":
    main()
