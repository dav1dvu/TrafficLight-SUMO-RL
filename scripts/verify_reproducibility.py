"""End-to-End Reproducibility Audit Script for 3x3 -> 5x3 RTOR Transfer (32D).

Verifies:
  1. Integrity and existence of all canonical project artifacts:
     - Networks & vehicle specs (net/3x3/, net/5x3/, net/mixed_vehicles.add.xml)
     - Scenarios (scenarios/3x3/, scenarios/5x3/scenario_{normal,peak}.rou.xml)
     - 32D RL Checkpoints (models/saved_models/3x3/ & models/saved_models/5x3_finetuned/)
     - Signal mode selection artifacts (results/3x3/fixed_time_mode_selection*, best_signal_mode.json)
     - Benchmark datasets & 8 figures each (results/3x3/ & results/5x3_transfer/)
     - Fine-tuning training log (results/5x3_finetuned/training_log.csv)
     - Master Academic Document (latex/DoAn.pdf) & interactive GUI runner
  2. End-to-End 32D simulation execution on both 3x3 and 5x3:
     - Fixed-Time, Max-Pressure, Q-Learning, DQN (symmetric_4phase) x (normal, peak)
     - Seed: 42, 50 decision steps (250s)
     - Invariants: obs.shape == (32,), bounds [0, 1], 0 collisions, 0 teleports, valid action bounds.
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
    """Audit all canonical 3x3 / 5x3 (32D) RTOR artifacts, checkpoints, benchmarks, and live simulation."""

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
        if not self.check_file(rel_path, 10000, f"PyTorch DQN Weights (32D, {expected_mode})"):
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
        if not self.check_file(rel_path, 1000, f"Tabular Q-Table (32D, {expected_mode})"):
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

    def _check_benchmark_dir(
        self,
        subdir: str,
        expected_rows: int,
        expected_algos: set[str],
        train_log_rel: str,
    ) -> None:
        print(f"\n  --> Verifying Benchmark Datasets & Figures ({subdir}):")
        base = f"results/{subdir}"
        required = [
            (f"{base}/raw_benchmark_metrics.csv", 5000, f"{expected_rows}-run raw simulation dataset"),
            (f"{base}/benchmark_summary.csv", 1000, "Grouped summary CSV"),
            (f"{base}/peak_dynamics.csv", 5000, "S2 Peak 3600s time-series dynamics"),
            (train_log_rel, 500, "QL vs DQN training telemetry"),
            (f"{base}/statistical_tests.json", 500, "ANOVA & Paired t-test validations"),
            (f"{base}/summary_table.md", 500, "Markdown benchmark table"),
            (f"{base}/summary_table.tex", 500, "LaTeX booktabs benchmark table"),
        ]
        for path, min_s, desc in required:
            ok = self.check_file(path, min_s, desc)
            print(f"  {'[OK]  ' if ok else '[FAIL]'} {path:<52} ({desc})")

        raw_bm_path = os.path.join(self.root_dir, base, "raw_benchmark_metrics.csv")
        if os.path.isfile(raw_bm_path):
            try:
                df_bm = pd.read_csv(raw_bm_path)
                if len(df_bm) != expected_rows:
                    self.failures.append(f"{base}/raw_benchmark_metrics.csv has {len(df_bm)} rows, expected {expected_rows}")
                if df_bm.isna().any().any():
                    self.failures.append(f"{base}/raw_benchmark_metrics.csv contains NaN values")
                if (df_bm["collisions"] != 0).any():
                    self.failures.append(f"{base}/raw_benchmark_metrics.csv contains non-zero collisions")
                if (df_bm["teleports"] != 0).any():
                    self.failures.append(f"{base}/raw_benchmark_metrics.csv contains non-zero teleports")
                if set(df_bm["algorithm"].astype(str)) != expected_algos:
                    self.failures.append(f"Unexpected algorithms in {base}/raw_benchmark_metrics.csv: {set(df_bm['algorithm'])}")
                if set(df_bm["signal_mode"].astype(str)) != {"symmetric_4phase"}:
                    self.failures.append(f"Unexpected signal_mode in {base}/raw_benchmark_metrics.csv: {set(df_bm['signal_mode'])}")
                print(f"  [OK]   {base}/raw_benchmark_metrics.csv validated: {len(df_bm)} rows, 0 NaN, Col=0, Tel=0")
            except (OSError, ValueError, KeyError, pd.errors.ParserError) as e:
                self.failures.append(f"Error parsing {base}/raw_benchmark_metrics.csv: {e}")

        stats_path = os.path.join(self.root_dir, base, "statistical_tests.json")
        if os.path.isfile(stats_path):
            try:
                with open(stats_path, "r", encoding="utf-8") as f:
                    stats_obj = json.load(f)
                if not isinstance(stats_obj, dict) or len(stats_obj) == 0:
                    self.failures.append(f"{base}/statistical_tests.json is empty or invalid")
            except (OSError, json.JSONDecodeError) as e:
                self.failures.append(f"Error parsing {base}/statistical_tests.json: {e}")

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
            rel = f"{base}/figures/{fname}"
            ok = self.check_file(rel, 50000, desc)
            print(f"  {'[OK]  ' if ok else '[FAIL]'} {rel:<58} ({desc})")

    def audit_artifacts(self) -> bool:
        print("\n" + "=" * 80)
        print("STAGE 1: AUDITING CANONICAL ARTIFACTS & INTEGRITY (3x3 -> 5x3 TRANSFER, 32D)")
        print("=" * 80)

        # 1. Networks & Config
        net_files = [
            ("net/3x3/intersection_3x3.net.xml", 5000, "SUMO 3x3 Road Network with RTOR & Sublane"),
            ("net/3x3/intersection_3x3.sumocfg", 200, "SUMO 3x3 Config"),
            ("net/5x3/intersection_5x3.net.xml", 5000, "SUMO 5x3 Road Network with RTOR & Sublane"),
            ("net/5x3/intersection_5x3.sumocfg", 200, "SUMO 5x3 Config"),
            ("net/mixed_vehicles.add.xml", 500, "3-Class Fleet (70% Moto / 25% Car / 5% Bus)"),
            ("net/build_network.py", 2000, "Network Generator Script"),
        ]
        for path, min_s, desc in net_files:
            ok = self.check_file(path, min_s, desc)
            print(f"  {'[OK]  ' if ok else '[FAIL]'} {path:<46} ({desc})")

        # 2. Traffic Scenarios
        scenario_files = [
            ("scenarios/generate_scenarios.py", 2000, "Scenario Generator Script"),
            ("scenarios/3x3/scenario_normal.rou.xml", 100000, "3x3 S1: Normal (6,000 veh/h, seed=42)"),
            ("scenarios/3x3/scenario_peak.rou.xml", 100000, "3x3 S2: Peak (11,100 veh/h, seed=42)"),
            ("scenarios/5x3/scenario_normal.rou.xml", 100000, "5x3 S1: Normal (8,000 veh/h, seed=42)"),
            ("scenarios/5x3/scenario_peak.rou.xml", 100000, "5x3 S2: Peak (14,800 veh/h, seed=42)"),
        ]
        for path, min_s, desc in scenario_files:
            ok = self.check_file(path, min_s, desc)
            print(f"  {'[OK]  ' if ok else '[FAIL]'} {path:<46} ({desc})")

        # 3. 32D RL Checkpoints Verification
        print("\n  --> Verifying 32D RL Checkpoints (3x3 & 5x3_finetuned, symmetric):")
        self._check_dqn_checkpoint("models/saved_models/3x3/dqn_symmetric.pt", "symmetric")
        self._check_q_learning_checkpoint("models/saved_models/3x3/q_learning_symmetric.npz", "symmetric")
        self._check_dqn_checkpoint("models/saved_models/5x3_finetuned/dqn_symmetric.pt", "symmetric")
        self._check_q_learning_checkpoint("models/saved_models/5x3_finetuned/q_learning_symmetric.npz", "symmetric")

        # 4. Signal Mode Selection Artifacts (3x3 Step 1)
        print("\n  --> Verifying 3x3 Signal Mode Selection Artifacts:")
        sel_files = [
            ("results/3x3/fixed_time_mode_selection.csv", 1000, "3x3 Fixed-Time 20-run mode selection"),
            ("results/3x3/fixed_time_mode_selection_summary.csv", 200, "3x3 mode selection summary CSV"),
            ("results/3x3/best_signal_mode.json", 100, "Selected best signal mode JSON"),
            ("results/3x3/signal_mode_selection_report.md", 200, "Mode selection Markdown report"),
        ]
        for path, min_s, desc in sel_files:
            ok = self.check_file(path, min_s, desc)
            print(f"  {'[OK]  ' if ok else '[FAIL]'} {path:<52} ({desc})")

        # 5. Benchmark Datasets & Figures (3x3 & 5x3_transfer)
        self._check_benchmark_dir(
            "3x3",
            expected_rows=40,
            expected_algos={"Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"},
            train_log_rel="results/3x3/training_log.csv",
        )
        self._check_benchmark_dir(
            "5x3_transfer",
            expected_rows=60,
            expected_algos={
                "Fixed-Time",
                "Max-Pressure",
                "Q-Learning (Zero-Shot)",
                "Q-Learning (Fine-Tuned)",
                "DQN (Zero-Shot)",
                "DQN (Fine-Tuned)",
            },
            train_log_rel="results/5x3_finetuned/training_log.csv",
        )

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
            print(f"  {'[OK]  ' if ok else '[FAIL]'} {path:<46} ({desc})")

        return len(self.failures) == 0

    def create_controller(self, algo_name: str, topology: str, signal_mode: str, scenario: str, seed: int):
        models_sub = "3x3" if topology == "3x3" else "5x3_finetuned"
        if algo_name == "Fixed-Time":
            return FixedTimeController(
                obs_dim=32,
                signal_mode=signal_mode,
                traffic_regime=scenario,
                default_delta_time=5.0,
                topology=topology,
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
                topology=topology,
            )
        if algo_name == "Q-Learning":
            model_path = os.path.join(self.root_dir, "models", "saved_models", models_sub, f"q_learning_{signal_mode}.npz")
            ctrl = QLearningController(obs_dim=32, signal_mode=signal_mode, training=False, seed=seed, topology=topology)
            ctrl.load(model_path, preserve_topology=True)
            ctrl.training = False
            return ctrl
        if algo_name == "DQN":
            model_path = os.path.join(self.root_dir, "models", "saved_models", models_sub, f"dqn_{signal_mode}.pt")
            ctrl = DQNController(obs_dim=32, signal_mode=signal_mode, training=False, seed=seed, topology=topology)
            ctrl.load(model_path, preserve_topology=True)
            ctrl.training = False
            return ctrl
        raise ValueError(f"Unknown algorithm: {algo_name}")

    def audit_simulation_loop(self, steps: int = 50, seed: int = 42) -> bool:
        print("\n" + "=" * 80)
        print(f"STAGE 2: END-TO-END 32D SIMULATION AUDIT (3x3 & 5x3, SEED {seed})")
        print("=" * 80)

        results_summary: list[dict[str, Any]] = []
        algorithms = ("Fixed-Time", "Max-Pressure", "Q-Learning", "DQN")
        signal_mode = "symmetric"

        for topology in ("3x3", "5x3"):
            net_file = f"net/{topology}/intersection_{topology}.net.xml"
            for algo_name in algorithms:
                for scenario in ("normal", "peak"):
                    route_file = f"scenarios/{topology}/scenario_{scenario}.rou.xml"
                    print(f"\n[Audit Run] {topology} | {algo_name} ({signal_mode}/{scenario}, {steps} steps)...")
                    t_start = time.time()
                    env = SumoIntersectionEnv(
                        net_file=net_file,
                        route_file=route_file,
                        add_file="net/mixed_vehicles.add.xml",
                        use_gui=False,
                        use_libsumo=True,
                        sim_max_time=steps * 5,
                        delta_time=5,
                        yellow_time=3,
                        min_green_time=15,
                        lateral_resolution=0.75,
                        seed=seed,
                        signal_mode=signal_mode,
                        topology=topology,
                    )

                    ctrl = self.create_controller(algo_name, topology, signal_mode, scenario, seed)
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
                                self.failures.append(f"{topology}/{algo_name} ({scenario}): Invalid action {action}")

                            next_obs, _reward, terminated, truncated, info = env.step(action)
                            done = terminated or truncated
                            step_count += 1

                            if next_obs.shape != (32,):
                                self.failures.append(
                                    f"{topology}/{algo_name} ({scenario}): Expected obs shape (32,), got {next_obs.shape}"
                                )
                            if not (np.all(next_obs >= 0.0) and np.all(next_obs <= 1.0)):
                                self.failures.append(
                                    f"{topology}/{algo_name} ({scenario}): Observation out of bounds at step {step_count}"
                                )

                            collisions_observed += max(0, int(info.get("collisions", 0)))
                            teleports_observed += max(0, int(info.get("teleports", 0)))
                            queue_records.append(int(info.get("total_queue", 0)))
                            total_co2 += float(info.get("co2_emission_mg", 0.0)) / 1000.0
                            obs = next_obs
                    except (OSError, RuntimeError, ValueError, KeyError) as e:
                        self.failures.append(f"{topology}/{algo_name} ({scenario}) crashed: {e}")
                        print(f"  [ERROR] Simulation crashed: {e}")
                    finally:
                        env.close()

                    elapsed = time.time() - t_start
                    mean_q = np.mean(queue_records) if queue_records else 0.0
                    throughput = int(info.get("arrived_vehicles", 0))

                    if collisions_observed > 0:
                        self.failures.append(f"{topology}/{algo_name} ({scenario}): {collisions_observed} collisions!")
                    if teleports_observed > 0:
                        self.failures.append(f"{topology}/{algo_name} ({scenario}): {teleports_observed} teleports!")

                    results_summary.append({
                        "Topology": topology,
                        "Algorithm": algo_name,
                        "Scenario": scenario,
                        "Steps": step_count,
                        "Time(s)": round(elapsed, 2),
                        "Mean Queue": round(float(mean_q), 2),
                        "Throughput": throughput,
                        "CO2 (g)": round(float(total_co2), 1),
                        "Col": collisions_observed,
                        "Tel": teleports_observed,
                        "Status": "PASS" if collisions_observed == 0 and teleports_observed == 0 else "FAIL",
                    })

        print("\n" + "-" * 80)
        print("SIMULATION REPRODUCIBILITY AUDIT RESULTS TABLE (3x3 & 5x3, 32D):")
        print("-" * 80)
        print(pd.DataFrame(results_summary).to_string(index=False))
        print("-" * 80)

        return len(self.failures) == 0

    def run_full_audit(self) -> int:
        print("\n" + "#" * 80)
        print("# SUMO MIXED TRAFFIC 3x3 -> 5x3 RTOR: END-TO-END REPRODUCIBILITY AUDIT (32D)")
        print("#" * 80)

        ok_artifacts = self.audit_artifacts()
        ok_sim = self.audit_simulation_loop(steps=50, seed=42)

        print("\n" + "=" * 80)
        print("FINAL AUDIT SUMMARY")
        print("=" * 80)
        if ok_artifacts and ok_sim and len(self.failures) == 0:
            print("[STATUS: SUCCESS] ALL 3x3 -> 5x3 (32D) REPRODUCIBILITY CRITERIA SATISFIED!")
            return 0
        print(f"[STATUS: FAILED] Found {len(self.failures)} reproducibility issues:")
        for idx, err in enumerate(self.failures, 1):
            print(f"  {idx}. {err}")
        return 1


if __name__ == "__main__":
    auditor = ReproducibilityAuditor()
    sys.exit(auditor.run_full_audit())
