"""Interactive 1-Click Graphical Simulation Runner (SUMO-GUI).

Author: traffic_env (SUMO Mixed Traffic Simulation & TraCI Engineer)
Project: Nghiên cứu & Thực nghiệm Điều khiển Tín hiệu Giao thông Ngã tư Hỗn hợp (Mixed Traffic)

Launches SUMO-GUI with real-time controller interaction:
  - 4 Algorithms: Fixed-Time, Max-Pressure, Tabular Q-Learning, Deep Q-Network (DQN)
  - 5 Scenarios: Low, Medium, Peak, Asymmetric, Wave Burst
  - Automatic loading of pretrained weights (dqn_trained.pt, q_learning_trained.npz)
  - Live console telemetry logging per decision cycle
  - Clean exit and TraCI socket release on window close or Ctrl+C
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import traci

from env.sumo_env import SumoIntersectionEnv
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from controllers.dqn import DQNController


PHASE_DISPLAY_NAMES: Dict[int, str] = {
    0: "Pha 0 (Bắc-Nam Đi thẳng)",
    1: "Pha 1 (Bắc-Nam Rẽ trái)",
    2: "Pha 2 (Đông-Tây Đi thẳng)",
    3: "Pha 3 (Đông-Tây Rẽ trái)",
}

ALGO_PRETTY_NAMES: Dict[str, str] = {
    "fixed_time": "Fixed-Time",
    "max_pressure": "Max-Pressure",
    "q_learning": "Q-Learning",
    "dqn": "DQN",
}


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for the GUI simulation runner."""
    parser = argparse.ArgumentParser(
        description="Khởi chạy mô phỏng ngã tư hỗn hợp trực quan trên SUMO-GUI kèm bộ điều khiển đèn tín hiệu.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-a",
        "--algorithm",
        type=str,
        default="dqn",
        choices=["fixed_time", "max_pressure", "q_learning", "dqn"],
        help="Thuật toán điều khiển: fixed_time, max_pressure, q_learning, dqn",
    )
    parser.add_argument(
        "-s",
        "--scenario",
        type=str,
        default="peak",
        choices=["low", "medium", "peak", "asym", "burst"],
        help="Kịch bản lưu lượng: low, medium, peak, asym, burst",
    )
    parser.add_argument(
        "-d",
        "--delay",
        type=int,
        default=50,
        help="Thời gian trễ giữa các bước diễn hoạt (ms) giúp chuyển động mượt mà",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Số bước mô phỏng (mỗi bước = 5s thời gian mô phỏng)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Hạt giống ngẫu nhiên (random seed)",
    )
    return parser.parse_args()


def load_controller(algo_key: str, seed: int):
    """Instantiate and configure the requested traffic signal controller."""
    models_dir = os.path.join(PROJECT_ROOT, "models", "saved_models")

    if algo_key == "fixed_time":
        return FixedTimeController(
            phase_durations={0: 30.0, 1: 20.0, 2: 30.0, 3: 20.0},
            default_delta_time=5.0,
        )
    elif algo_key == "max_pressure":
        return MaxPressureController(
            min_green=10.0,
            motorcycle_pcu=0.25,
            car_pcu=1.0,
            default_delta_time=5.0,
        )
    elif algo_key == "q_learning":
        weights_path = os.path.join(models_dir, "q_learning_trained.npz")
        ctrl = QLearningController(training=False, seed=seed)
        if os.path.isfile(weights_path):
            ctrl.load(weights_path)
            ctrl.training = False
            print(f"  [OK] Đã nạp bảng Q-table tối ưu từ: {weights_path}")
        else:
            print(f"  [CẢNH BÁO] Không tìm thấy {weights_path}, sử dụng Q-table ngẫu nhiên.")
        return ctrl
    elif algo_key == "dqn":
        weights_path = os.path.join(models_dir, "dqn_trained.pt")
        ctrl = DQNController(training=False, seed=seed)
        if os.path.isfile(weights_path):
            ctrl.load(weights_path)
            ctrl.training = False
            print(f"  [OK] Đã nạp trọng số mạng nơ-ron DQN từ: {weights_path}")
        else:
            print(f"  [CẢNH BÁO] Không tìm thấy {weights_path}, sử dụng mô hình chưa huấn luyện.")
        return ctrl
    else:
        raise ValueError(f"Thuật toán không hợp lệ: {algo_key}")


def main() -> None:
    """Main execution loop for GUI simulation."""
    args = parse_arguments()
    algo_key = args.algorithm.lower().replace("-", "_")
    scenario_key = args.scenario.lower()
    algo_name = ALGO_PRETTY_NAMES.get(algo_key, algo_key.upper())

    print("=" * 85)
    print("🚦 SUMO-GUI MIXED TRAFFIC SIMULATION RUNNER")
    print("=" * 85)
    print(f"  Thuật toán lựa chọn : {algo_name}")
    print(f"  Kịch bản lưu lượng  : scenario_{scenario_key}.rou.xml")
    print(f"  Độ trễ diễn hoạt    : {args.delay} ms/bước")
    print(f"  Giới hạn số bước    : {args.steps} bước (~{args.steps * 5}s mô phỏng)")
    print(f"  Random Seed         : {args.seed}")
    print("=" * 85)

    # 1. Khởi tạo Controller
    controller = load_controller(algo_key, args.seed)

    # 2. Khởi tạo SumoIntersectionEnv với use_gui=True và gui_delay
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

    print("\n[SUMO-GUI] Đang khởi động giao diện đồ họa...")
    print("[Mẹo] Giữ chuột phải kéo để di chuyển (Pan), cuộn chuột giữa để phóng to (Zoom).")
    print("[Mẹo] Nhấn phím cách (Space) trong SUMO-GUI để Tạm dừng / Tiếp tục.\n")

    step_count = 0
    total_reward = 0.0

    try:
        obs, info = env.reset(seed=args.seed)
        controller.reset()

        while step_count < args.steps:
            # Thuật toán ra quyết định
            action = controller.act(obs, info)

            # Thực thi bước mô phỏng TraCI
            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1
            total_reward += reward

            # Trích xuất dữ liệu thống kê
            motos = info.get("active_motorcycles", 0)
            cars = info.get("active_cars", 0)
            total_veh = motos + cars
            moto_pct = int(round(motos / total_veh * 100)) if total_veh > 0 else 70
            current_action = info.get("current_action", action)
            phase_name_vn = PHASE_DISPLAY_NAMES.get(current_action, f"Pha {current_action}")
            waiting_time = info.get("total_waiting_time", 0.0)

            # In log thời gian thực chuẩn mực ra Terminal
            print(
                f"[Step {info['step_time']:>4}s] Thuật toán: {algo_name:<12} | "
                f"Pha hiện tại: {phase_name_vn:<26} | "
                f"Tổng số xe trên nút: {total_veh:>3} | "
                f"Xe máy: {motos:>2} ({moto_pct:>2}%) | "
                f"Thời gian chờ tích lũy: {waiting_time:>6.1f}s"
            )

            if terminated or truncated:
                print("\n[Mô phỏng] Đã hoàn thành toàn bộ kịch bản hoặc đạt thời gian tối đa.")
                break

    except KeyboardInterrupt:
        print("\n\n[SUMO-GUI] Nhận tín hiệu ngắt từ bàn phím (Ctrl+C). Đang dừng mô phỏng...")
    except traci.exceptions.FatalTraCIError:
        print("\n\n[SUMO-GUI] Cửa sổ đồ họa SUMO-GUI đã được đóng bởi người dùng.")
    except Exception as e:
        print(f"\n[SUMO-GUI] Thông báo kết thúc: {e}")
    finally:
        env.close()
        print("[SUMO-GUI] Đã giải phóng kết nối TraCI an toàn và dọn dẹp tiến trình.")
        print(f"[Tổng kết] Hoàn thành {step_count} bước. Cảm ơn bạn đã theo dõi demo!")


if __name__ == "__main__":
    main()
