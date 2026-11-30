"""Interactive 1-Click Graphical Simulation Runner (SUMO-GUI) for 5x2 RTOR Intersection.

Launches SUMO-GUI with real-time controller interaction:
  - 4 Algorithms: Fixed-Time, Max-Pressure, Tabular Q-Learning, Deep Q-Network (DQN)
  - 4 Scenarios: normal, peak, asym, dynamic_wave (3,600s, 3-class fleet 80/15/5)
  - Automatic loading of pretrained 36D weights (dqn_trained.pt, q_learning_trained.npz)
  - Live console telemetry logging per decision cycle (Moto / Car / Bus & Split-Phasing)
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

PHASE_DISPLAY_NAMES: dict[int, str] = {
    0: "Pha 0: Bac-Nam Di thang (NS_STRAIGHT)",
    1: "Pha 1: Bac-Nam Re trai (NS_LEFT)",
    2: "Pha 2: Nhanh Dong Toan phan (EAST_ALL)",
    3: "Pha 3: Nhanh Tay Toan phan (WEST_ALL)",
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
        description="Khoi chay mo phong nga tu 5x2 RTOR truc quan tren SUMO-GUI kem bo dieu khien.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-a",
        "--algorithm",
        type=str,
        default="dqn",
        choices=["fixed_time", "max_pressure", "q_learning", "dqn"],
        help="Thuat toan dieu khien: fixed_time, max_pressure, q_learning, dqn",
    )
    parser.add_argument(
        "-s",
        "--scenario",
        type=str,
        default="normal",
        choices=["normal", "peak", "asym", "dynamic_wave"],
        help="Kich ban luu luong: normal, peak, asym, dynamic_wave",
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
    return parser.parse_args()


def load_controller(algo_key: str, seed: int):
    """Instantiate and configure the requested traffic signal controller (36D, min_green=15s)."""
    models_dir = os.path.join(PROJECT_ROOT, "models", "saved_models")

    if algo_key == "fixed_time":
        return FixedTimeController(default_delta_time=5.0)
    if algo_key == "max_pressure":
        return MaxPressureController(
            min_green=15.0,
            motorcycle_pcu=0.25,
            car_pcu=1.0,
            bus_pcu=2.0,
            default_delta_time=5.0,
        )
    if algo_key == "q_learning":
        weights_path = os.path.join(models_dir, "q_learning_trained.npz")
        ctrl = QLearningController(training=False, seed=seed)
        if os.path.isfile(weights_path):
            ctrl.load(weights_path)
            ctrl.training = False
            print(f"  [OK] Da nap bang Q-table tu: {weights_path}")
        else:
            print(f"  [CANH BAO] Khong tim thay {weights_path}, su dung Q-table ngau nhien.")
        return ctrl
    if algo_key == "dqn":
        weights_path = os.path.join(models_dir, "dqn_trained.pt")
        ctrl = DQNController(obs_dim=36, training=False, seed=seed)
        if os.path.isfile(weights_path):
            ctrl.load(weights_path)
            ctrl.training = False
            print(f"  [OK] Da nap trong so mang DQN (36D) tu: {weights_path}")
        else:
            print(f"  [CANH BAO] Khong tim thay {weights_path}, su dung mo hinh chua huan luyen.")
        return ctrl
    raise ValueError(f"Thuat toan khong hop le: {algo_key}")


def main() -> None:
    """Main execution loop for GUI simulation."""
    args = parse_arguments()
    algo_key = args.algorithm.lower().replace("-", "_")
    scenario_key = args.scenario.lower()
    algo_name = ALGO_PRETTY_NAMES.get(algo_key, algo_key.upper())

    print("=" * 90)
    print("SUMO-GUI 5x2 RTOR MIXED TRAFFIC SIMULATION RUNNER")
    print("=" * 90)
    print(f"  Thuat toan lua chon : {algo_name}")
    print(f"  Kich ban luu luong  : scenario_{scenario_key}.rou.xml")
    print(f"  Do tre dien hoat    : {args.delay} ms/buoc")
    print(f"  Gioi han so buoc    : {args.steps} buoc (~{args.steps * 5}s mo phong)")
    print(f"  Random Seed         : {args.seed}")
    print("=" * 90)

    controller = load_controller(algo_key, args.seed)

    env = SumoIntersectionEnv(
        net_file="net/intersection.net.xml",
        route_file=f"scenarios/scenario_{scenario_key}.rou.xml",
        add_file="net/mixed_vehicles.add.xml",
        use_gui=True,
        sim_max_time=args.steps * 5,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
        seed=args.seed,
        gui_delay=float(args.delay),
    )

    print("\n[SUMO-GUI] Dang khoi dong giao dien do hoa...")
    step_count = 0

    try:
        obs, info = env.reset(seed=args.seed)
        controller.reset()

        while step_count < args.steps:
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
                moto_pct, car_pct, bus_pct = 80, 15, 5

            current_action = info.get("current_action", action)
            phase_name = PHASE_DISPLAY_NAMES.get(current_action, f"Pha {current_action}")
            waiting_time = info.get("total_waiting_time", 0.0)
            queue_m = info.get("total_queue_m", 0.0)

            print(
                f"[Step {info['step_time']:>4}s] {algo_name:<12} | "
                f"{phase_name:<39} | "
                f"Veh: {total_veh:>3} (M:{motos}/{moto_pct}% C:{cars}/{car_pct}% B:{buses}/{bus_pct}%) | "
                f"Q_m: {queue_m:>6.1f}m | Wait: {waiting_time:>6.1f}s"
            )

            if terminated or truncated:
                print("\n[Mo phong] Da hoan thanh toan bo kich ban.")
                break

    except KeyboardInterrupt:
        print("\n[SUMO-GUI] Dung mo phong theo yeu cau nguoi dung (Ctrl+C).")
    except traci.exceptions.FatalTraCIError:
        print("\n[SUMO-GUI] Cua so do hoa SUMO-GUI da duoc dong.")
    except (OSError, RuntimeError, ValueError, traci.exceptions.TraCIException) as e:
        print(f"\n[SUMO-GUI] Thong bao ket thuc: {e}")
    finally:
        env.close()
        print(f"[Tong ket] Hoan thanh {step_count} buoc va giai phong TraCI an toan.")


if __name__ == "__main__":
    main()
