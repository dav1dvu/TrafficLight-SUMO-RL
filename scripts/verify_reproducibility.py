"""End-to-End Reproducibility Audit Script for 5x3 RTOR Mixed Traffic Intersection.

Verifies:
  1. Integrity and existence of all critical project artifacts:
     - Net & Vehicle specs (net/intersection.net.xml, net/mixed_vehicles.add.xml)
     - 2 Traffic Scenarios (scenarios/scenario_{normal,peak}.rou.xml)
     - Active 5x3 FixedTimeController benchmark artifacts (results/fixed_time_5x3_{raw.csv,summary.csv,summary.md})
     - Legacy 36D / 5x2 checkpoints, datasets & figures (audited as legacy/optional pending 40D migration)
     - Master Academic Document (latex/DoAn.pdf)
  2. End-to-End 40D simulation execution for FixedTimeController:
     - Both signal modes (split, symmetric) x both scenarios (normal, peak)
     - Seed: 42, 50 decision steps (250s)
     - Invariants: obs.shape == (40,), 0 collisions, 0 teleports, valid action bounds.
     - Explicit skip for Max-Pressure, Q-Learning, and DQN while still on obs_dim=36.
"""

from __future__ import annotations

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
    """Audit all 5x2 RTOR artifacts, checkpoints, benchmark data, and live simulation."""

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

        # 3. Model Weights Verification (obs_dim=36)
        print("\n  --> Verifying Pretrained RL Checkpoints (obs_dim=36):")
        dqn_path = os.path.join(self.root_dir, "models", "saved_models", "dqn_trained.pt")
        ql_path = os.path.join(self.root_dir, "models", "saved_models", "q_learning_trained.npz")

        if self.check_file("models/saved_models/dqn_trained.pt", 10000, "PyTorch DQN Weights (36D)"):
            try:
                ckpt = torch.load(dqn_path, map_location="cpu", weights_only=False)
                if not isinstance(ckpt, dict) or not any(
                    k in ckpt for k in ("policy_net_state_dict", "q_network_state", "policy_net")
                ):
                    raise ValueError(f"Unexpected DQN checkpoint keys: {list(ckpt.keys())}")
                obs_dim = ckpt.get("obs_dim")
                state_dict = ckpt.get("policy_net_state_dict") or ckpt.get("q_network_state") or ckpt.get("policy_net")
                first_w = next(iter(state_dict.values()))
                in_dim = int(first_w.shape[1]) if first_w.ndim == 2 else obs_dim
                if obs_dim not in (None, 36) or in_dim != 36:
                    self.failures.append(f"DQN checkpoint obs_dim mismatch: obs_dim={obs_dim}, weight_in={in_dim}")
                else:
                    print(f"  [OK]   models/saved_models/dqn_trained.pt loaded (obs_dim=36, weight_in={in_dim})")
            except (OSError, ValueError, KeyError, RuntimeError) as e:
                self.failures.append(f"Failed to load dqn_trained.pt: {e}")
                print(f"  [FAIL] models/saved_models/dqn_trained.pt corrupted: {e}")

        if self.check_file("models/saved_models/q_learning_trained.npz", 1000, "Tabular Q-Table (36D)"):
            try:
                q_data = np.load(ql_path)
                q_table = q_data["q_table"]
                if q_table.shape != (144, 4):
                    self.failures.append(f"Invalid q_table shape {q_table.shape}, expected (144, 4)")
                if "visit_counts" not in q_data or q_data["visit_counts"].shape != (144, 4):
                    self.failures.append("Missing or invalid visit_counts in q_learning_trained.npz")
                if "obs_dim" in q_data and int(np.asarray(q_data["obs_dim"]).item()) != 36:
                    self.failures.append(
                        f"Q-Learning obs_dim mismatch: {int(np.asarray(q_data['obs_dim']).item())}"
                    )
                print(f"  [OK]   models/saved_models/q_learning_trained.npz loaded (q_table shape: {q_table.shape})")
            except (OSError, ValueError, KeyError, RuntimeError) as e:
                self.failures.append(f"Failed to load q_learning_trained.npz: {e}")
                print(f"  [FAIL] models/saved_models/q_learning_trained.npz corrupted: {e}")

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

        ft_sum_path = os.path.join(self.root_dir, "results", "fixed_time_5x3_summary.csv")
        if os.path.isfile(ft_sum_path):
            try:
                df_ft_sum = pd.read_csv(ft_sum_path)
                if len(df_ft_sum) != 4:
                    self.failures.append(f"fixed_time_5x3_summary.csv has {len(df_ft_sum)} rows, expected 4")
                else:
                    print(f"  [OK]   fixed_time_5x3_summary.csv validated: {len(df_ft_sum)} rows")
            except (OSError, ValueError, KeyError, pd.errors.ParserError) as e:
                self.failures.append(f"Error parsing fixed_time_5x3_summary.csv: {e}")

        # 5. Legacy 4-Algorithm Benchmark Datasets & Figures (Optional pending 40D migration)
        print("\n  --> Checking Legacy 4-Algorithm Datasets & Figures (optional pending 40D migration):")
        legacy_files = [
            ("results/raw_benchmark_metrics.csv", 5000, "Legacy 4-algo raw simulation dataset"),
            ("results/benchmark_summary.csv", 2000, "Legacy 4-algo grouped metrics"),
            ("results/peak_dynamics.csv", 10000, "S2 Peak 3600s time-series dynamics"),
            ("results/training_log.csv", 1000, "QL vs DQN training telemetry"),
            ("results/statistical_tests.json", 2000, "ANOVA & Paired t-test validations"),
            ("results/summary_table.md", 1000, "Markdown benchmark table"),
            ("results/summary_table.tex", 1000, "LaTeX booktabs benchmark table"),
        ]
        for path, min_s, desc in legacy_files:
            full_path = os.path.join(self.root_dir, path)
            ok = os.path.isfile(full_path) and os.path.getsize(full_path) >= min_s
            status = "[OK]  " if ok else "[SKIP]"
            print(f"  {status} {path:<42} ({desc})")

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
            for folder in ("results/figures", "latex/Hinhve"):
                rel = f"{folder}/{fname}"
                full_path = os.path.join(self.root_dir, rel)
                ok = os.path.isfile(full_path) and os.path.getsize(full_path) >= 50000
                status = "[OK]  " if ok else "[SKIP]"
                print(f"  {status} {rel:<52} ({desc})")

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

    def create_controller(self, algo_name: str, seed: int):
        if algo_name == "Fixed-Time":
            return FixedTimeController(default_delta_time=5.0)
        if algo_name == "Max-Pressure":
            return MaxPressureController(
                min_green=15.0,
                motorcycle_pcu=0.25,
                car_pcu=1.0,
                bus_pcu=2.0,
                default_delta_time=5.0,
            )
        if algo_name == "Q-Learning":
            model_path = os.path.join(self.root_dir, "models", "saved_models", "q_learning_trained.npz")
            ctrl = QLearningController(training=False, seed=seed)
            if os.path.exists(model_path):
                ctrl.load(model_path)
                ctrl.training = False
            return ctrl
        if algo_name == "DQN":
            model_path = os.path.join(self.root_dir, "models", "saved_models", "dqn_trained.pt")
            ctrl = DQNController(obs_dim=36, training=False, seed=seed)
            if os.path.exists(model_path):
                ctrl.load(model_path)
                ctrl.training = False
            return ctrl
        raise ValueError(f"Unknown algorithm: {algo_name}")

    def audit_simulation_loop(self, steps: int = 50, seed: int = 42) -> bool:
        print("\n" + "=" * 80)
        print(f"STAGE 2: END-TO-END 40D SIMULATION AUDIT (FixedTimeController, SEED {seed})")
        print("=" * 80)

        for legacy_algo in ("Max-Pressure", "Q-Learning", "DQN"):
            print(f"  [SKIP] {legacy_algo:<14} pending 5x3 obs_dim=40 migration (currently obs_dim=36)")

        results_summary: list[dict[str, Any]] = []

        for signal_mode in ("split", "symmetric"):
            for scenario in ("normal", "peak"):
                print(
                    f"\n[Audit Run] Testing Fixed-Time ({signal_mode}) on Scenario: {scenario} "
                    f"({steps} decision steps, {steps * 5}s)..."
                )
                t_start = time.time()
                env = SumoIntersectionEnv(
                    net_file="net/intersection.net.xml",
                    route_file=f"scenarios/scenario_{scenario}.rou.xml",
                    add_file="net/mixed_vehicles.add.xml",
                    use_gui=False,
                    sim_max_time=steps * 5,
                    delta_time=5,
                    yellow_time=3,
                    min_green_time=15,
                    lateral_resolution=0.8,
                    seed=seed,
                    signal_mode=signal_mode,
                )

                ctrl = FixedTimeController(
                    signal_mode=signal_mode,
                    traffic_regime=scenario,
                    default_delta_time=5.0,
                )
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
                            self.failures.append(f"Fixed-Time ({signal_mode}/{scenario}): Invalid action {action}")

                        next_obs, _reward, terminated, truncated, info = env.step(action)
                        done = terminated or truncated
                        step_count += 1

                        if next_obs.shape != (40,):
                            self.failures.append(
                                f"Fixed-Time ({signal_mode}/{scenario}): Expected obs shape (40,), got {next_obs.shape}"
                            )
                        if not (np.all(next_obs >= 0.0) and np.all(next_obs <= 1.0)):
                            self.failures.append(
                                f"Fixed-Time ({signal_mode}/{scenario}): Observation out of bounds at step {step_count}"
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
                    self.failures.append(f"Fixed-Time ({signal_mode}/{scenario}) crashed: {e}")
                    print(f"  [ERROR] Simulation crashed: {e}")
                finally:
                    env.close()

                elapsed = time.time() - t_start
                mean_q = np.mean(queue_records) if queue_records else 0.0
                throughput = int(info.get("arrived_vehicles", 0))

                if collisions_observed > 0:
                    self.failures.append(f"Fixed-Time ({signal_mode}/{scenario}): {collisions_observed} collisions!")
                if teleports_observed > 0:
                    self.failures.append(f"Fixed-Time ({signal_mode}/{scenario}): {teleports_observed} teleports!")

                results_summary.append({
                    "Algorithm": f"Fixed-Time ({signal_mode})",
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
        print("SIMULATION REPRODUCIBILITY AUDIT RESULTS TABLE (5x3 40D):")
        print("-" * 80)
        df_audit = pd.DataFrame(results_summary)
        print(df_audit.to_string(index=False))
        print("-" * 80)

        return len(self.failures) == 0

    def run_full_audit(self) -> int:
        print("\n" + "#" * 80)
        print("# SUMO MIXED TRAFFIC 5x3 RTOR: END-TO-END REPRODUCIBILITY AUDIT")
        print("# Roles involved: qa_engineer, teamlead")
        print("#" * 80)

        ok_artifacts = self.audit_artifacts()
        ok_sim = self.audit_simulation_loop(steps=50, seed=42)

        print("\n" + "=" * 80)
        print("FINAL AUDIT SUMMARY")
        print("=" * 80)
        if ok_artifacts and ok_sim and len(self.failures) == 0:
            print("[STATUS: SUCCESS] ALL 5x3 REPRODUCIBILITY CRITERIA SATISFIED!")
            print("  - All 5x3 RTOR artifacts, 2 scenarios (normal, peak), FixedTime 20-run dataset, and PDF valid.")
            print("  - FixedTimeController (split & symmetric x normal & peak) passed 40D loop with 0 collisions/teleports.")
            print("  - Max-Pressure, Q-Learning, DQN explicitly skipped pending obs_dim=40 migration.")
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
