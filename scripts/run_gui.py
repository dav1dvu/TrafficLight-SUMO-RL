"""Interactive 1-Click Graphical Simulation Runner (SUMO-GUI) for 5x3 RTOR Intersection.

Launches SUMO-GUI (or headless SUMO with --no-gui) with real-time controller interaction:
  - 4 Algorithms: Fixed-Time, Max-Pressure, Tabular Q-Learning, Deep Q-Network (DQN)
  - 2 Scenarios: normal, peak (3,600s, 3-class fleet 70/25/5)
  - 2 Signal Modes: split (split_4phase), symmetric (symmetric_4phase), or both
  - Automatic loading of pretrained 40D weights (dqn_trained.pt, q_learning_trained.npz)
  - Live console telemetry logging per decision cycle (Moto / Car / Bus & phase mode)
  - Clean exit and TraCI socket release on window close or Ctrl+C
"""

from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import traci

from controllers.dqn import DQNController
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv

PHASE_DISPLAY_NAMES_BY_MODE: dict[str, dict[int, str]] = {
    "split": {
        0: "Pha 0: Nhanh Bac Toan phan (NORTH_ALL)",
        1: "Pha 1: Nhanh Dong Toan phan (EAST_ALL)",
        2: "Pha 2: Nhanh Nam Toan phan (SOUTH_ALL)",
        3: "Pha 3: Nhanh Tay Toan phan (WEST_ALL)",
    },
    "symmetric": {
        0: "Pha 0: Bac-Nam Di thang (NS_STRAIGHT)",
        1: "Pha 1: Bac-Nam Re trai (NS_LEFT)",
        2: "Pha 2: Dong-Tay Di thang (EW_STRAIGHT)",
        3: "Pha 3: Dong-Tay Re trai (EW_LEFT)",
    },
}

ALGO_PRETTY_NAMES: dict[str, str] = {
    "fixed_time": "Fixed-Time",
    "max_pressure": "Max-Pressure",
    "q_learning": "Q-Learning",
    "dqn": "DQN",
}


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for the GUI simulation runner."""
    parser = argparse.ArgumentParser(
        description="Khoi chay mo phong nga tu 5x3 RTOR truc quan tren SUMO-GUI kem bo dieu khien.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-a",
        "--algorithm",
        type=str,
        default="fixed_time",
        choices=["fixed_time", "max_pressure", "q_learning", "dqn"],
        help="Thuat toan dieu khien: fixed_time, max_pressure, q_learning, dqn",
    )
    parser.add_argument(
        "-s",
        "--scenario",
        type=str,
        default="normal",
        choices=["normal", "peak"],
        help="Kich ban luu luong: normal, peak",
    )
    parser.add_argument(
        "-m",
        "--signal-mode",
        type=str,
        default="both",
        choices=["split", "symmetric", "split_4phase", "symmetric_4phase", "both"],
        help="Che do pha den tin hieu: split, symmetric, hoac both",
    )
    parser.add_argument(
        "-d",
        "--delay",
        type=int,
        default=50,
        help="Thoi gian tre giua cac buoc dien hoat (ms)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=720,
        help="So buoc quyet dinh toi da (moi buoc ~5s thoi gian mo phong)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Hat giong ngau nhien (random seed)",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Chay che do headless (khong mo cua so SUMO-GUI)",
    )
    parser.add_argument(
        "--topology",
        type=str,
        default="5x3",
        choices=["3x3", "5x3"],
        help="Hinh hoc nga tu: 3x3 hoac 5x3",
    )
    return parser.parse_args()


def load_controller(
    algo_key: str,
    seed: int,
    signal_mode: str,
    scenario_key: str = "normal",
    topology: str = "5x3",
):
    """Instantiate and configure the requested traffic signal controller (32D, min_green=15s)."""
    models_root = os.path.join(PROJECT_ROOT, "models", "saved_models")
    models_dir = os.path.join(models_root, "3x3") if topology == "3x3" else models_root
    canonical_mode = SumoIntersectionEnv.SIGNAL_MODE_ALIASES[signal_mode]

    if algo_key == "fixed_time":
        traffic_regime = "peak" if scenario_key == "peak" else "normal"
        return FixedTimeController(
            obs_dim=32,
            default_delta_time=5.0,
            signal_mode=canonical_mode,
            traffic_regime=traffic_regime,
            topology=topology,
        )
    if algo_key == "max_pressure":
        return MaxPressureController(
            obs_dim=32,
            min_green=15.0,
            motorcycle_pcu=0.25,
            car_pcu=1.0,
            bus_pcu=2.0,
            default_delta_time=5.0,
            signal_mode=canonical_mode,
            topology=topology,
        )
    if algo_key == "q_learning":
        mode_path = os.path.join(models_dir, f"q_learning_{canonical_mode}.npz")
        fallback_path = os.path.join(models_dir, "q_learning_trained.npz")
        weights_path = mode_path if (os.path.isfile(mode_path) or canonical_mode != "split") else fallback_path
        ctrl = QLearningController(
            obs_dim=32,
            signal_mode=canonical_mode,
            training=False,
            seed=seed,
            topology=topology,
        )
        if os.path.isfile(weights_path):
            ctrl.load(weights_path, preserve_topology=True)
            ctrl.training = False
            print(f"  [OK] Da nap bang Q-table (32D, {topology}/{canonical_mode}) tu: {weights_path}")
        else:
            print(f"  [CANH BAO] Khong tim thay {weights_path}, su dung Q-table ngau nhien.")
        return ctrl
    if algo_key == "dqn":
        mode_path = os.path.join(models_dir, f"dqn_{canonical_mode}.pt")
        fallback_path = os.path.join(models_dir, "dqn_trained.pt")
        weights_path = mode_path if (os.path.isfile(mode_path) or canonical_mode != "split") else fallback_path
        ctrl = DQNController(
            obs_dim=32,
            signal_mode=canonical_mode,
            training=False,
            seed=seed,
            topology=topology,
        )
        if os.path.isfile(weights_path):
            ctrl.load(weights_path, preserve_topology=True)
            ctrl.training = False
            print(f"  [OK] Da nap trong so mang DQN (32D, {topology}/{canonical_mode}) tu: {weights_path}")
        else:
            print(f"  [CANH BAO] Khong tim thay {weights_path}, su dung mo hinh chua huan luyen.")
        return ctrl
    raise ValueError(f"Thuat toan khong hop le: {algo_key}")


def run_single_mode(
    algo_key: str,
    scenario_key: str,
    signal_mode: str,
    delay: int,
    steps: int,
    seed: int,
    use_gui: bool,
    topology: str = "5x3",
) -> None:
    """Run a simulation for a single signal mode."""
    algo_name = ALGO_PRETTY_NAMES.get(algo_key, algo_key.upper())
    canonical_mode = SumoIntersectionEnv.SIGNAL_MODE_ALIASES[signal_mode]
    phase_display_names = PHASE_DISPLAY_NAMES_BY_MODE[canonical_mode]

    print("=" * 90)
    print(f"SUMO {topology} RTOR MIXED TRAFFIC SIMULATION RUNNER ({canonical_mode.upper()})")
    print("=" * 90)
    print(f"  Thuat toan lua chon : {algo_name}")
    print(f"  Che do tin hieu     : {canonical_mode} ({SumoIntersectionEnv.SIGNAL_MODE_PROGRAMS[canonical_mode]})")
    print(f"  Kich ban luu luong  : scenario_{scenario_key}.rou.xml")
    print(f"  Do tre dien hoat    : {delay} ms/buoc (GUI={use_gui})")
    print(f"  Gioi han so buoc    : {steps} buoc (~{steps * 5}s mo phong)")
    print(f"  Random Seed         : {seed}")
    print("=" * 90)

    controller = load_controller(algo_key, seed, canonical_mode, scenario_key=scenario_key, topology=topology)
    route_rel = f"scenarios/3x3/scenario_{scenario_key}.rou.xml" if topology == "3x3" else f"scenarios/scenario_{scenario_key}.rou.xml"

    env = SumoIntersectionEnv(
        route_file=route_rel,
        add_file="net/mixed_vehicles.add.xml",
        use_gui=use_gui,
        sim_max_time=steps * 5,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
        seed=seed,
        gui_delay=float(delay) if use_gui else None,
        signal_mode=canonical_mode,
        use_libsumo=not use_gui,
        topology=topology,
    )

    print(f"\n[SUMO] Dang khoi dong mo phong ({canonical_mode})...")
    step_count = 0

    try:
        obs, info = env.reset(seed=seed)
        controller.reset()

        while step_count < steps:
            action = controller.act(obs, info)
            obs, _reward, terminated, truncated, info = env.step(action)
            step_count += 1

            motos = int(info.get("active_motorcycles", 0))
            cars = int(info.get("active_cars", 0))
            buses = int(info.get("active_buses", 0))
            total_veh = motos + cars + buses
            if total_veh > 0:
                moto_pct = round(motos / total_veh * 100)
                car_pct = round(cars / total_veh * 100)
                bus_pct = max(0, 100 - moto_pct - car_pct)
            else:
                moto_pct, car_pct, bus_pct = 70, 25, 5

            current_action = info.get("current_action", action)
            phase_name = phase_display_names.get(current_action, f"Pha {current_action}")
            waiting_time = info.get("total_waiting_time", 0.0)
            queue_m = info.get("total_queue_m", 0.0)

            print(
                f"[Step {info['step_time']:>4}s] {algo_name:<12} | "
                f"{phase_name:<40} | "
                f"Veh: {total_veh:>3} (M:{motos}/{moto_pct}% C:{cars}/{car_pct}% B:{buses}/{bus_pct}%) | "
                f"Q_m: {queue_m:>6.1f}m | Wait: {waiting_time:>6.1f}s"
            )

            if terminated or truncated:
                print("\n[Mo phong] Da hoan thanh toan bo kich ban.")
                break

    except KeyboardInterrupt:
        print("\n[SUMO] Dung mo phong theo yeu cau nguoi dung (Ctrl+C).")
    except traci.exceptions.FatalTraCIError:
        print("\n[SUMO] Cua so do hoa SUMO-GUI da duoc dong.")
    except (OSError, RuntimeError, ValueError, traci.exceptions.TraCIException) as e:
        print(f"\n[SUMO] Thong bao ket thuc: {e}")
    finally:
        env.close()
        print(f"[Tong ket] Hoan thanh {step_count} buoc ({canonical_mode}) va giai phong TraCI an toan.")


def main() -> None:
    """Main execution loop for GUI/headless simulation."""
    args = parse_arguments()
    algo_key = args.algorithm.lower().replace("-", "_")
    scenario_key = args.scenario.lower()
    mode_arg = args.signal_mode.lower()
    modes = ["split", "symmetric"] if mode_arg == "both" else [mode_arg]

    for mode in modes:
        run_single_mode(
            algo_key=algo_key,
            scenario_key=scenario_key,
            signal_mode=mode,
            delay=args.delay,
            steps=args.steps,
            seed=args.seed,
            use_gui=not args.no_gui,
            topology=args.topology,
        )


if __name__ == "__main__":
    main()
