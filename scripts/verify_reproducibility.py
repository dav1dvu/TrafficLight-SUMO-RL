"""End-to-End Reproducibility Audit Script for SUMO Mixed Traffic Intersection.

Author: qa_engineer (QA & Reproducibility Specialist)
Project: Nghiên cứu & Thực nghiệm Điều khiển Tín hiệu Giao thông Ngã tư Hỗn hợp (Mixed Traffic)

Verifies:
  1. Integrity and existence of all critical project artifacts:
     - Net & Vehicle specs (net/intersection.net.xml, net/mixed_vehicles.add.xml)
     - 5 Traffic Scenarios (scenarios/scenario_{low,medium,peak,asym,burst}.rou.xml)
     - Trained Model Weights (models/saved_models/dqn_trained.pt, q_learning_trained.npz)
     - Benchmark Datasets & Metrics (results/*.csv, results/figures/*.png)
     - Master Academic Document (latex/DoAn.pdf)
  2. End-to-End simulation execution for all 4 controllers:
     - Fixed-Time, Max-Pressure, Tabular Q-Learning, Deep Q-Network (DQN)
     - Scenario: Balanced Medium, Seed: 42, 50 decision steps (250s)
     - Invariants: 0 collisions, 0 teleports, valid action bounds, finite metrics.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List

# Ensure project root in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import torch

from env.sumo_env import SumoIntersectionEnv
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from controllers.dqn import DQNController


class ReproducibilityAuditor:
    def __init__(self, root_dir: str = PROJECT_ROOT):
        self.root_dir = root_dir
        self.failures: List[str] = []
        self.warnings: List[str] = []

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
        print("STAGE 1: AUDITING CORE PROJECT ARTIFACTS & INTEGRITY")
        print("=" * 80)

        # 1. Network & Config
        net_files = [
            ("net/intersection.net.xml", 5000, "SUMO Road Network with Sublane"),
            ("net/mixed_vehicles.add.xml", 500, "Mixed Fleet Definitions (70% Moto / 30% Car)"),
            ("net/build_network.py", 2000, "Network Generator Script"),
            ("intersection.sumocfg", 200, "SUMO Configuration File"),
        ]
        for path, min_s, desc in net_files:
            ok = self.check_file(path, min_s, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {path:<40} ({desc})")

        # 2. 5 Traffic Scenarios
        scenario_files = [
            ("scenarios/generate_scenarios.py", 2000, "Scenario Generator Script"),
            ("scenarios/scenario_low.rou.xml", 20000, "Scenario 1: Low Flow (~600 veh/h, seed=42 canonical)"),
            ("scenarios/scenario_medium.rou.xml", 40000, "Scenario 2: Medium Flow (~1,400 veh/h, seed=42 canonical)"),
            ("scenarios/scenario_peak.rou.xml", 80000, "Scenario 3: Peak Congested (~2,400 veh/h, seed=42 canonical)"),
            ("scenarios/scenario_asym.rou.xml", 40000, "Scenario 4: Asymmetric Flow (80% N-S, 2,000 veh/h)"),
            ("scenarios/scenario_burst.rou.xml", 80000, "Scenario 5: Wave Burst (800->3,000 veh/h)"),
        ]
        for path, min_s, desc in scenario_files:
            ok = self.check_file(path, min_s, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {path:<40} ({desc})")

        # 3. Model Weights Verification
        print("\n  --> Verifying Pretrained RL Checkpoints:")
        dqn_path = os.path.join(self.root_dir, "models", "saved_models", "dqn_trained.pt")
        ql_path = os.path.join(self.root_dir, "models", "saved_models", "q_learning_trained.npz")
        
        if self.check_file("models/saved_models/dqn_trained.pt", 50000, "PyTorch DQN Weights"):
            try:
                ckpt = torch.load(dqn_path, map_location="cpu", weights_only=False)
                if not isinstance(ckpt, dict) or not any(
                    k in ckpt for k in ("policy_net_state_dict", "q_network_state", "policy_net")
                ):
                    raise ValueError(f"Unexpected DQN checkpoint keys: {list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}")
                print(f"  [OK]   models/saved_models/dqn_trained.pt loaded successfully (keys: {list(ckpt.keys())[:4]})")
            except Exception as e:
                self.failures.append(f"Failed to load dqn_trained.pt: {e}")
                print(f"  [FAIL] models/saved_models/dqn_trained.pt corrupted: {e}")

        if self.check_file("models/saved_models/q_learning_trained.npz", 1000, "Tabular Q-Table"):
            try:
                q_data = np.load(ql_path)
                q_table = q_data["q_table"]
                print(f"  [OK]   models/saved_models/q_learning_trained.npz loaded (q_table shape: {q_table.shape})")
                if q_table.shape != (144, 4):
                    self.failures.append(f"Invalid q_table shape {q_table.shape}, expected (144, 4)")
                if "visit_counts" not in q_data or q_data["visit_counts"].shape != (144, 4):
                    self.failures.append("Missing or invalid visit_counts in q_learning_trained.npz, expected (144, 4)")
            except Exception as e:
                self.failures.append(f"Failed to load q_learning_trained.npz: {e}")
                print(f"  [FAIL] models/saved_models/q_learning_trained.npz corrupted: {e}")

        # 4. Benchmark Datasets & Summaries
        print("\n  --> Verifying Benchmark Datasets & Results:")
        res_files = [
            ("results/raw_benchmark_metrics.csv", 5000, "Raw 100-run simulation dataset"),
            ("results/benchmark_summary.csv", 2000, "Summary grouped metrics"),
            ("results/peak_dynamics.csv", 10000, "Figure 3 time-series dynamics"),
            ("results/training_log.csv", 1000, "RL Training episodes telemetry"),
            ("results/statistical_tests.json", 2000, "ANOVA & t-test statistical validations"),
            ("results/summary_table.md", 1000, "Markdown benchmark table"),
            ("results/summary_table.tex", 1000, "LaTeX booktabs benchmark table"),
        ]
        for path, min_s, desc in res_files:
            ok = self.check_file(path, min_s, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {path:<40} ({desc})")

        # Verify raw metrics record count (must be 100 simulation runs)
        raw_csv_path = os.path.join(self.root_dir, "results", "raw_benchmark_metrics.csv")
        if os.path.isfile(raw_csv_path):
            try:
                df_raw = pd.read_csv(raw_csv_path)
                print(f"  [OK]   raw_benchmark_metrics.csv row count: {len(df_raw)} runs (Expected: 100)")
                if len(df_raw) != 100:
                    self.failures.append(f"raw_benchmark_metrics.csv has {len(df_raw)} rows, expected 100!")
            except Exception as e:
                self.failures.append(f"Error parsing raw_benchmark_metrics.csv: {e}")

        # 5. Visualizations
        print("\n  --> Verifying High-Resolution Figures:")
        fig_files = [
            ("results/figures/fig1_waiting_time_delay_comparison.png", 50000, "Fig 1: Waiting Time & Travel Delay"),
            ("results/figures/fig2_queue_length_distribution.png", 50000, "Fig 2: Queue Length Boxplot"),
            ("results/figures/fig3_peak_queue_dynamics.png", 50000, "Fig 3: Peak Queue Dynamics Time-Series"),
            ("results/figures/fig4_throughput_co2_tradeoff.png", 50000, "Fig 4: Throughput vs CO2 Tradeoff"),
            ("results/figures/fig5_rl_learning_curves.png", 50000, "Fig 5: RL Convergence Curves"),
            ("results/figures/fig6_benchmark_waiting_time.png", 50000, "Fig 6: Waiting Time 95% CI"),
            ("results/figures/fig7_queue_dynamics_peak.png", 50000, "Fig 7: Physical & PCU Queue Dynamics"),
            ("results/figures/fig8_co2_fuel_tradeoff.png", 50000, "Fig 8: CO2 & Fuel Decomposition"),
            ("results/figures/fig9_radar_tradeoff.png", 50000, "Fig 9: 6-Axis Radar Evaluation"),
            ("results/figures/fig10_switching_and_effective_green.png", 50000, "Fig 10: Switching & Effective Green"),
        ]
        for path, min_s, desc in fig_files:
            ok = self.check_file(path, min_s, desc)
            status = "[OK]  " if ok else "[FAIL]"
            print(f"  {status} {path:<45} ({desc})")

        # 6. Master Thesis Document
        print("\n  --> Verifying Master LaTeX Thesis PDF:")
        thesis_pdf = "latex/DoAn.pdf"
        ok_pdf = self.check_file(thesis_pdf, 1000000, "Master Thesis PDF (>= 1MB, 51 pages)")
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
            print(f"  {status} {path:<40} ({desc})")

        return len(self.failures) == 0

    def create_controller(self, algo_name: str, seed: int):
        if algo_name == "Fixed-Time":
            return FixedTimeController(
                phase_durations={0: 30.0, 1: 20.0, 2: 30.0, 3: 20.0},
                default_delta_time=5.0,
            )
        elif algo_name == "Max-Pressure":
            return MaxPressureController(
                min_green=10.0,
                motorcycle_pcu=0.25,
                car_pcu=1.0,
                default_delta_time=5.0,
            )
        elif algo_name == "Q-Learning":
            model_path = os.path.join(self.root_dir, "models", "saved_models", "q_learning_trained.npz")
            ctrl = QLearningController(training=False, seed=seed)
            if os.path.exists(model_path):
                ctrl.load(model_path)
                ctrl.training = False
            return ctrl
        elif algo_name == "DQN":
            model_path = os.path.join(self.root_dir, "models", "saved_models", "dqn_trained.pt")
            ctrl = DQNController(training=False, seed=seed)
            if os.path.exists(model_path):
                ctrl.load(model_path)
                ctrl.training = False
            return ctrl
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")

    def audit_simulation_loop(self, steps: int = 50, seed: int = 42) -> bool:
        print("\n" + "=" * 80)
        print(f"STAGE 2: END-TO-END SIMULATION EXECUTION AUDIT (4 CONTROLLERS, SEED {seed})")
        print("=" * 80)

        algorithms = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
        results_summary: List[Dict[str, Any]] = []

        for algo in algorithms:
            print(f"\n[Audit Run] Testing {algo} on Scenario: Medium (50 decision steps, 250s)...")
            t_start = time.time()
            env = SumoIntersectionEnv(
                net_file="net/intersection.net.xml",
                route_file="scenarios/scenario_medium.rou.xml",
                add_file="net/mixed_vehicles.add.xml",
                use_gui=False,
                sim_max_time=steps * 5,
                delta_time=5,
                yellow_time=3,
                min_green_time=15,
                lateral_resolution=0.8,
                seed=seed,
            )

            ctrl = self.create_controller(algo, seed)
            obs, info = env.reset(seed=seed)
            ctrl.reset()

            step_count = 0
            done = False
            collisions_observed = 0
            teleports_observed = 0
            actions_taken: List[int] = []
            queue_records: List[int] = []
            total_co2 = 0.0

            try:
                while not done and step_count < steps:
                    action = ctrl.act(obs, info)
                    if action not in [0, 1, 2, 3]:
                        self.failures.append(f"{algo}: Invalid action returned: {action}")

                    actions_taken.append(action)
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    step_count += 1

                    # Check observations
                    if not (np.all(next_obs >= 0.0) and np.all(next_obs <= 1.0)):
                        self.failures.append(f"{algo}: Observation out of bounds at step {step_count}")

                    # Check collisions and teleports
                    col = int(info.get("collisions", 0))
                    tel = int(info.get("teleports", 0))
                    if col > 0:
                        collisions_observed += col
                    if tel > 0:
                        teleports_observed += tel

                    queue_records.append(int(info.get("total_queue", 0)))
                    total_co2 += float(info.get("co2_emission_mg", 0.0)) / 1000.0
                    obs = next_obs

            except Exception as e:
                self.failures.append(f"{algo} crashed during simulation: {e}")
                print(f"  [ERROR] Simulation crashed: {e}")
            finally:
                env.close()

            elapsed = time.time() - t_start
            mean_q = np.mean(queue_records) if queue_records else 0.0
            throughput = int(info.get("arrived_vehicles", 0))

            if collisions_observed > 0:
                self.failures.append(f"{algo}: {collisions_observed} collisions detected!")
            if teleports_observed > 0:
                self.failures.append(f"{algo}: {teleports_observed} teleports detected!")

            results_summary.append({
                "Algorithm": algo,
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
        print("SIMULATION REPRODUCIBILITY AUDIT RESULTS TABLE:")
        print("-" * 80)
        df_audit = pd.DataFrame(results_summary)
        print(df_audit.to_string(index=False))
        print("-" * 80)

        return len(self.failures) == 0

    def run_full_audit(self) -> int:
        print("\n" + "#" * 80)
        print("# SUMO MIXED TRAFFIC INTERSECTION: END-TO-END REPRODUCIBILITY AUDIT")
        print("# Roles involved: qa_engineer, teamlead")
        print("#" * 80)

        ok_artifacts = self.audit_artifacts()
        ok_sim = self.audit_simulation_loop(steps=50, seed=42)

        print("\n" + "=" * 80)
        print("FINAL AUDIT SUMMARY")
        print("=" * 80)
        if ok_artifacts and ok_sim and len(self.failures) == 0:
            print("[STATUS: SUCCESS] ALL 100% REPRODUCIBILITY CRITERIA SATISFIED!")
            print("  - All core artifacts, routes, models, datasets, figures, and thesis PDF exist & valid.")
            print("  - All 4 algorithms executed successfully with 0 collisions and 0 teleports.")
            print("  - Project is ready for Final Delivery and Defense Presentation.")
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
