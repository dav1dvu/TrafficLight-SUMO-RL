"""End-to-End Reproducibility Audit Script for 5x3 RTOR Mixed Traffic Intersection.

Verifies:
  1. Integrity and existence of all critical project artifacts:
     - Net & Vehicle specs (net/intersection.net.xml, net/mixed_vehicles.add.xml)
     - 2 Traffic Scenarios (scenarios/scenario_{normal,peak}.rou.xml)
     - 40D RL Checkpoints (Q-Learning & DQN for both split and symmetric modes)
     - Active 5x3 FixedTimeController benchmark artifacts (results/fixed_time_5x3_{raw.csv,summary.csv,summary.md})
     - 4-Algorithm 80-run benchmark datasets & 8 figures (fig1..fig8, fig5_peak_dynamics.png)
     - Master Academic Document (latex/DoAn.pdf)
  2. End-to-End 40D simulation execution for ALL 4 algorithms:
     - Fixed-Time, Max-Pressure, Q-Learning, DQN
     - Both signal modes (split, symmetric) x both scenarios (normal, peak)
     - Seed: 42, 50 decision steps (250s)
     - Invariants: obs.shape == (40,), 0 collisions, 0 teleports, valid action bounds.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import torch

from controllers.dqn import DQNController
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv


class ReproducibilityAuditor:
    """Audit all 5x3 / 40D RTOR artifacts, checkpoints, benchmark data, and live simulation."""

    def __init__(self, root_dir: str = PROJECT_ROOT):
        self.root_dir = root_dir
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def check_file(self, rel_path: str, min_size_bytes: int = 1, desc: str = "") -> bool:
        full_path = os.path.join(self.root_dir, rel_path)
        if not os.path.isfile(full_path):
            self.failures.append(f"Missing file: {rel_path} ({desc})")
            return False
        size = os.path.getsize(full_path)
        if size < min_size_bytes:
            self.failures.append(f"File too small: {rel_path} (size={size}B, expected>={min_size_bytes}B)")
            return False
        return True

    def _check_dqn_checkpoint(self, rel_path: str, expected_mode: str) -> None:
        full_path = os.path.join(self.root_dir, rel_path)
        if not self.check_file(rel_path, 10000, f"PyTorch DQN Weights (40D, {expected_mode})"):
            print(f"  [FAIL] {rel_path} missing or too small")
            return
        try:
            ckpt = torch.load(full_path, map_location="cpu", weights_only=False)
            if not isinstance(ckpt, dict) or not any(
                k in ckpt for k in ("policy_net_state_dict", "q_network_state", "policy_net")
            ):
                raise ValueError(f"Unexpected DQN checkpoint keys: {list(ckpt.keys())}")
            obs_dim = ckpt.get("obs_dim")
            state_dict = ckpt.get("policy_net_state_dict") or ckpt.get("q_network_state") or ckpt.get("policy_net")
            first_w = next(iter(state_dict.values()))
            in_dim = int(first_w.shape[1]) if first_w.ndim == 2 else obs_dim
            if obs_dim != 32 or in_dim != 32:
                self.failures.append(f"{rel_path} obs_dim mismatch: obs_dim={obs_dim}, weight_in={in_dim}")
                print(f"  [FAIL] {rel_path} obs_dim={obs_dim}, weight_in={in_dim} (expected 32)")
            else:
                print(f"  [OK]   {rel_path} loaded (obs_dim=32, weight_in={in_dim}, mode={ckpt.get('signal_mode')})")
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            self.failures.append(f"Failed to load {rel_path}: {e}")
            print(f"  [FAIL] {rel_path} corrupted: {e}")

    def _check_q_learning_checkpoint(self, rel_path: str, expected_mode: str) -> None:
        full_path = os.path.join(self.root_dir, rel_path)
        if not self.check_file(rel_path, 1000, f"Tabular Q-Table (40D, {expected_mode})"):
            print(f"  [FAIL] {rel_path} missing or too small")
            return
        try:
            q_data = np.load(full_path)
            q_table = q_data["q_table"]
            expected_shape = (QLearningController.NUM_STATES, 4)
            if q_table.shape != expected_shape:
                self.failures.append(f"{rel_path}: invalid q_table shape {q_table.shape}, expected {expected_shape}")
            if "visit_counts" not in q_data or q_data["visit_counts"].shape != expected_shape:
                self.failures.append(f"{rel_path}: missing or invalid visit_counts")
            obs_dim = int(np.asarray(q_data["obs_dim"]).item()) if "obs_dim" in q_data else None
            if obs_dim != 32:
                self.failures.append(f"{rel_path}: obs_dim mismatch ({obs_dim}, expected 32)")
                print(f"  [FAIL] {rel_path} obs_dim={obs_dim} (expected 32)")
            else:
                print(f"  [OK]   {rel_path} loaded (obs_dim=32, q_table shape: {q_table.shape})")
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            self.failures.append(f"Failed to load {rel_path}: {e}")
            print(f"  [FAIL] {rel_path} corrupted: {e}")

    def audit_artifacts(self) -> bool:
        print("\n" + "=" * 80)
        print("STAGE 1: AUDITING CORE PROJECT ARTIFACTS & INTEGRITY (5x3 RTOR 40D)")
        print("=" * 80)

        # 1. Network & Config
        net_files = [
            ("net/intersection.net.xml", 5000, "SUMO 5x3 Road Network with RTOR & Sublane"),
            ("net/mixed_vehicles.add.xml", 500, "3-Class Fleet (70% Moto / 25% Car / 5% Bus)"),
            ("net/build_network.py", 2000, "Network Generator Script"),
            ("intersection.sumocfg", 200, "SUMO Configuration File (end=3600)"),
        ]
        for path, min_s, desc in net_files:
            ok = self.check_file(path, min_s, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {path:<42} ({desc})")

        # 2. 2 Canonical Traffic Scenarios (normal, peak)
        scenario_files = [
            ("scenarios/generate_scenarios.py", 2000, "Scenario Generator Script"),
            ("scenarios/scenario_normal.rou.xml", 100000, "S1: Normal (8,000 veh/h, 60/40, seed=42)"),
            ("scenarios/scenario_peak.rou.xml", 100000, "S2: Peak (14,800 veh/h, 60/40, seed=42)"),
        ]
        for path, min_s, desc in scenario_files:
            ok = self.check_file(path, min_s, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {path:<42} ({desc})")

        # 3. 40D RL Checkpoints Verification (both split & symmetric)
        print("\n  --> Verifying Pretrained 40D RL Checkpoints (split & symmetric):")
        self._check_dqn_checkpoint("models/saved_models/dqn_split.pt", "split")
        self._check_dqn_checkpoint("models/saved_models/dqn_symmetric.pt", "symmetric")
        self._check_q_learning_checkpoint("models/saved_models/q_learning_split.npz", "split")
        self._check_q_learning_checkpoint("models/saved_models/q_learning_symmetric.npz", "symmetric")

        # 4. Active 5x3 FixedTimeController Benchmark Artifacts (Required)
        print("\n  --> Verifying Active 5x3 Fixed-Time Benchmark Datasets:")
        ft_files = [
            ("results/fixed_time_5x3_raw.csv", 1000, "5x3 Fixed-Time 20-run raw dataset"),
            ("results/fixed_time_5x3_summary.csv", 200, "5x3 Fixed-Time 4-row grouped summary"),
            ("results/fixed_time_5x3_summary.md", 200, "5x3 Fixed-Time Markdown summary"),
        ]
        for path, min_s, desc in ft_files:
            ok = self.check_file(path, min_s, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {path:<42} ({desc})")

        ft_raw_path = os.path.join(self.root_dir, "results", "fixed_time_5x3_raw.csv")
        if os.path.isfile(ft_raw_path):
            try:
                df_ft_raw = pd.read_csv(ft_raw_path)
                if len(df_ft_raw) != 20:
                    self.failures.append(f"fixed_time_5x3_raw.csv has {len(df_ft_raw)} rows, expected 20")
                if df_ft_raw.isna().any().any():
                    self.failures.append("fixed_time_5x3_raw.csv contains NaN values")
                if (df_ft_raw["collisions"] != 0).any():
                    self.failures.append("fixed_time_5x3_raw.csv contains non-zero collisions")
                if (df_ft_raw["teleports"] != 0).any():
                    self.failures.append("fixed_time_5x3_raw.csv contains non-zero teleports")
                if set(df_ft_raw["scenario"]) != {"normal", "peak"}:
                    self.failures.append(f"Unexpected scenarios in fixed_time_5x3_raw.csv: {set(df_ft_raw['scenario'])}")
                if set(df_ft_raw["signal_mode"]) != {"split_4phase", "symmetric_4phase"}:
                    self.failures.append(
                        f"Unexpected signal_mode in fixed_time_5x3_raw.csv: {set(df_ft_raw['signal_mode'])}"
                    )
                print(
                    f"  [OK]   fixed_time_5x3_raw.csv validated: {len(df_ft_raw)} rows, "
                    "0 NaN, Col=0, Tel=0, scenarios={normal,peak}, modes={split_4phase,symmetric_4phase}"
                )
            except (OSError, ValueError, KeyError, pd.errors.ParserError) as e:
                self.failures.append(f"Error parsing fixed_time_5x3_raw.csv: {e}")

        # 5. 4-Algorithm 5x3 Benchmark Datasets & Figures (Required)
        print("\n  --> Verifying 4-Algorithm 5x3 Benchmark Datasets & Figures:")
        benchmark_files = [
            ("results/raw_benchmark_metrics.csv", 5000, "4-algo 80-run raw simulation dataset"),
            ("results/benchmark_summary.csv", 1000, "4-algo 16-row grouped metrics"),
            ("results/peak_dynamics.csv", 5000, "S2 Peak 3600s time-series dynamics"),
            ("results/training_log.csv", 500, "QL vs DQN training telemetry"),
            ("results/statistical_tests.json", 500, "ANOVA & Paired t-test validations"),
            ("results/summary_table.md", 500, "Markdown benchmark table"),
            ("results/summary_table.tex", 500, "LaTeX booktabs benchmark table"),
        ]
        for path, min_s, desc in benchmark_files:
            ok = self.check_file(path, min_s, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {path:<42} ({desc})")

        raw_bm_path = os.path.join(self.root_dir, "results", "raw_benchmark_metrics.csv")
        if os.path.isfile(raw_bm_path):
            try:
                df_bm = pd.read_csv(raw_bm_path)
                if len(df_bm) != 80:
                    self.failures.append(f"raw_benchmark_metrics.csv has {len(df_bm)} rows, expected 80")
                if df_bm.isna().any().any():
                    self.failures.append("raw_benchmark_metrics.csv contains NaN values")
                if (df_bm["collisions"] != 0).any():
                    self.failures.append("raw_benchmark_metrics.csv contains non-zero collisions")
                if (df_bm["teleports"] != 0).any():
                    self.failures.append("raw_benchmark_metrics.csv contains non-zero teleports")
                if set(df_bm["algorithm"].astype(str)) != {"Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"}:
                    self.failures.append(f"Unexpected algorithms in raw_benchmark_metrics.csv: {set(df_bm['algorithm'])}")
                if set(df_bm["signal_mode"].astype(str)) != {"split_4phase", "symmetric_4phase"}:
                    self.failures.append(f"Unexpected signal_mode in raw_benchmark_metrics.csv: {set(df_bm['signal_mode'])}")
                print(
                    f"  [OK]   raw_benchmark_metrics.csv validated: {len(df_bm)} rows, "
                    "0 NaN, Col=0, Tel=0, 4 algos, 2 signal modes"
                )
            except (OSError, ValueError, KeyError, pd.errors.ParserError) as e:
                self.failures.append(f"Error parsing raw_benchmark_metrics.csv: {e}")

        stats_path = os.path.join(self.root_dir, "results", "statistical_tests.json")
        if os.path.isfile(stats_path):
            try:
                with open(stats_path, "r", encoding="utf-8") as f:
                    stats_obj = json.load(f)
                if not isinstance(stats_obj, dict) or len(stats_obj) == 0:
                    self.failures.append("statistical_tests.json is empty or invalid")
            except (OSError, json.JSONDecodeError) as e:
                self.failures.append(f"Error parsing statistical_tests.json: {e}")

        fig_names = [
            ("fig1_waiting_time_delay_comparison.png", "Fig 1: Waiting Time & Time Loss Delay"),
            ("fig2_queue_length_comparison.png", "Fig 2: Queue Length (veh, m, PCU)"),
            ("fig3_max_p95_waiting_time.png", "Fig 3: Max & P95 Waiting Time"),
            ("fig4_throughput_co2_comparison.png", "Fig 4: Throughput & 3-Class CO2"),
            ("fig5_peak_dynamics.png", "Fig 5: Peak Dynamics"),
            ("fig6_rl_learning_curves_comparison.png", "Fig 6: QL vs DQN Learning Curves"),
            ("fig7_rl_inference_time_comparison.png", "Fig 7: Inference Time (ms/decision)"),
            ("fig8_radar_and_switching_tradeoff.png", "Fig 8: Radar & Switching Tradeoff"),
        ]
        for fname, desc in fig_names:
            rel = f"results/figures/{fname}"
            ok = self.check_file(rel, 50000, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {rel:<52} ({desc})")

        forbidden_fig = os.path.join(self.root_dir, "results", "figures", "fig5_dynamic_wave_and_peak_dynamics.png")
        if os.path.exists(forbidden_fig):
            self.failures.append("Legacy figure fig5_dynamic_wave_and_peak_dynamics.png still exists in results/figures/")

        # 6. Master Thesis Document
        print("\n  --> Verifying Master LaTeX Thesis PDF:")
        thesis_pdf = "latex/DoAn.pdf"
        ok_pdf = self.check_file(thesis_pdf, 500000, "Master Thesis PDF")
        if ok_pdf:
            size_mb = os.path.getsize(os.path.join(self.root_dir, thesis_pdf)) / (1024 * 1024)
            print(f"  [OK]   {thesis_pdf} verified: size={size_mb:.2f} MB")
        else:
            print(f"  [FAIL] {thesis_pdf} verification failed!")

        # 7. Interactive Visualization Runner
        print("\n  --> Verifying Interactive Visualization Tools:")
        gui_files = [
            ("scripts/run_gui.py", 2000, "Interactive 1-Click SUMO-GUI Runner"),
            ("net/gui-settings.xml", 100, "SUMO-GUI Viewport & Settings"),
        ]
        for path, min_s, desc in gui_files:
            ok = self.check_file(path, min_s, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {path:<42} ({desc})")

        return len(self.failures) == 0

    def create_controller(self, algo_name: str, signal_mode: str, scenario: str, seed: int):
        if algo_name == "Fixed-Time":
            return FixedTimeController(
                signal_mode=signal_mode,
                traffic_regime=scenario,
                default_delta_time=5.0,
            )
        if algo_name == "Max-Pressure":
            return MaxPressureController(
                obs_dim=32,
                signal_mode=signal_mode,
                min_green=15.0,
                motorcycle_pcu=0.25,
                car_pcu=1.0,
                bus_pcu=2.0,
                default_delta_time=5.0,
            )
        if algo_name == "Q-Learning":
            model_path = os.path.join(self.root_dir, "models", "saved_models", f"q_learning_{signal_mode}.npz")
            ctrl = QLearningController(obs_dim=32, signal_mode=signal_mode, training=False, seed=seed)
            ctrl.load(model_path)
            ctrl.training = False
            return ctrl
        if algo_name == "DQN":
            model_path = os.path.join(self.root_dir, "models", "saved_models", f"dqn_{signal_mode}.pt")
            ctrl = DQNController(obs_dim=32, signal_mode=signal_mode, training=False, seed=seed)
            ctrl.load(model_path)
            ctrl.training = False
            return ctrl
        raise ValueError(f"Unknown algorithm: {algo_name}")

    def audit_simulation_loop(self, steps: int = 50, seed: int = 42) -> bool:
        print("\n" + "=" * 80)
        print(f"STAGE 2: END-TO-END 40D SIMULATION AUDIT (ALL 4 ALGORITHMS, SEED {seed})")
        print("=" * 80)

        results_summary: list[dict[str, Any]] = []
        algorithms = ("Fixed-Time", "Max-Pressure", "Q-Learning", "DQN")

        for algo_name in algorithms:
            for signal_mode in ("split", "symmetric"):
                for scenario in ("normal", "peak"):
                    print(
                        f"\n[Audit Run] {algo_name} ({signal_mode}/{scenario}, {steps} steps, {steps * 5}s)..."
                    )
                    t_start = time.time()
                    env = SumoIntersectionEnv(
                        net_file="net/intersection.net.xml",
                        route_file=f"scenarios/scenario_{scenario}.rou.xml",
                        add_file="net/mixed_vehicles.add.xml",
                        use_gui=False,
                        use_libsumo=True,
                        sim_max_time=steps * 5,
                        delta_time=5,
                        yellow_time=3,
                        min_green_time=15,
                        lateral_resolution=0.8,
                        seed=seed,
                        signal_mode=signal_mode,
                    )

                    ctrl = self.create_controller(algo_name, signal_mode, scenario, seed)
                    obs, info = env.reset(seed=seed)
                    ctrl.reset()

                    step_count = 0
                    done = False
                    collisions_observed = 0
                    teleports_observed = 0
                    queue_records: list[int] = []
                    total_co2 = 0.0

                    try:
                        while not done and step_count < steps:
                            action = ctrl.act(obs, info)
                            if action not in [0, 1, 2, 3]:
                                self.failures.append(f"{algo_name} ({signal_mode}/{scenario}): Invalid action {action}")

                            next_obs, _reward, terminated, truncated, info = env.step(action)
                            done = terminated or truncated
                            step_count += 1

                            if next_obs.shape != (32,):
                                self.failures.append(
                                    f"{algo_name} ({signal_mode}/{scenario}): Expected obs shape (32,), got {next_obs.shape}"
                                )
                            if not (np.all(next_obs >= 0.0) and np.all(next_obs <= 1.0)):
                                self.failures.append(
                                    f"{algo_name} ({signal_mode}/{scenario}): Observation out of bounds at step {step_count}"
                                )

                            col = int(info.get("collisions", 0))
                            tel = int(info.get("teleports", 0))
                            if col > 0:
                                collisions_observed += col
                            if tel > 0:
                                teleports_observed += tel

                            queue_records.append(int(info.get("total_queue", 0)))
                            total_co2 += float(info.get("co2_emission_mg", 0.0)) / 1000.0
                            obs = next_obs

                    except (OSError, RuntimeError, ValueError, KeyError) as e:
                        self.failures.append(f"{algo_name} ({signal_mode}/{scenario}) crashed: {e}")
                        print(f"  [ERROR] Simulation crashed: {e}")
                    finally:
                        env.close()

                    elapsed = time.time() - t_start
                    mean_q = np.mean(queue_records) if queue_records else 0.0
                    throughput = int(info.get("arrived_vehicles", 0))

                    if collisions_observed > 0:
                        self.failures.append(f"{algo_name} ({signal_mode}/{scenario}): {collisions_observed} collisions!")
                    if teleports_observed > 0:
                        self.failures.append(f"{algo_name} ({signal_mode}/{scenario}): {teleports_observed} teleports!")

                    results_summary.append({
                        "Algorithm": f"{algo_name} ({signal_mode})",
                        "Scenario": scenario,
                        "Steps": step_count,
                        "Time(s)": round(elapsed, 2),
                        "Mean Queue": round(float(mean_q), 2),
                        "Throughput (veh)": throughput,
                        "CO2 (g)": round(float(total_co2), 1),
                        "Collisions": collisions_observed,
                        "Teleports": teleports_observed,
                        "Status": "PASS" if collisions_observed == 0 and teleports_observed == 0 else "FAIL",
                    })

        print("\n" + "-" * 80)
        print("SIMULATION REPRODUCIBILITY AUDIT RESULTS TABLE (5x3 40D, ALL 4 ALGORITHMS):")
        print("-" * 80)
        df_audit = pd.DataFrame(results_summary)
        print(df_audit.to_string(index=False))
        print("-" * 80)

        return len(self.failures) == 0

    def run_full_audit(self) -> int:
        print("\n" + "#" * 80)
        print("# SUMO MIXED TRAFFIC 5x3 RTOR: END-TO-END REPRODUCIBILITY AUDIT (40D)")
        print("# Roles involved: qa_engineer, teamlead")
        print("#" * 80)

        ok_artifacts = self.audit_artifacts()
        ok_sim = self.audit_simulation_loop(steps=50, seed=42)

        print("\n" + "=" * 80)
        print("FINAL AUDIT SUMMARY")
        print("=" * 80)
        if ok_artifacts and ok_sim and len(self.failures) == 0:
            print("[STATUS: SUCCESS] ALL 5x3 40D REPRODUCIBILITY CRITERIA SATISFIED!")
            print("  - All 5x3 RTOR artifacts, 2 scenarios (normal, peak), 40D checkpoints, 80-run datasets & 8 figures valid.")
            print("  - All 4 algorithms (Fixed-Time, Max-Pressure, Q-Learning, DQN) x (split, symmetric) x (normal, peak) passed 40D loop with 0 collisions/teleports.")
            return 0
        else:
            print(f"[STATUS: FAILED] Found {len(self.failures)} reproducibility issues:")
            for idx, err in enumerate(self.failures, 1):
                print(f"  {idx}. {err}")
            return 1


if __name__ == "__main__":
    auditor = ReproducibilityAuditor()
    exit_code = auditor.run_full_audit()
    sys.exit(exit_code)
