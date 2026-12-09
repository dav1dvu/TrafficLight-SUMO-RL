# Nghiên Cứu & Thực Nghiệm Điều Khiển Tín Hiệu Giao Thông Ngã Tư Hỗn Hợp 5x3 Tích Hợp RTOR Trên SUMO

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.21.0+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-darkblue.svg)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/Tests-60%20Passed%20%7C%203%20Skipped-brightgreen.svg)](file:///C:/DATA/01_Projects/da2/turn-1/tests)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-5x3%20Verified-success.svg)](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py)

---

## Thông Tin Đồ Án

* **Đề tài**: Nghiên cứu và thực nghiệm điều khiển tín hiệu đèn giao thông tại ngã tư đô thị bất đối xứng 5x3 có dòng xe hỗn hợp 3 nhóm và rẽ phải khi đèn đỏ (RTOR) trên phần mềm mô phỏng SUMO.
* **Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt**
* **Mã số sinh viên (MSSV)**: **20237425**
* **Lớp**: Hệ thống thông tin quản lý K68
* **Đơn vị đào tạo**: Khoa Toán - Tin, Trường Đại học Bách khoa Hà Nội
* **Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**
* **Năm học**: 2025 - 2026

---

## Tóm Tắt Đề Tài

Ùn tắc giao thông tại các đô thị lớn ở Việt Nam mang tính đặc thù cao do dòng xe hỗn hợp (Mixed Traffic) gồm **70% xe máy**, **25% ô tô con** và **5% xe buýt**. Xe máy thường xuyên len lỏi và xếp hàng song song 2 xe trên cùng một làn đường 3,2m (hành vi phi làn), trong khi xe buýt thân dài 10,5m có gia tốc thấp và chiếm dụng mặt đường lớn.

Hệ thống hiện tại vận hành trên cấu hình mạng lưới **5x3 (`obs_dim=40`)** gồm 4 phần chính:

1. **Thiết kế mạng lưới nút giao bất đối xứng 5x3 tích hợp RTOR**:
   - **Hình học mạng lưới 5x3 (nhánh dài 400m)**: **16 làn vào / 16 làn ra** phân làn cứng:
     - Trục chính Bắc - Nam (5 làn/hướng): làn 0 chỉ rẽ phải, làn 1..3 chỉ đi thẳng, làn 4 chỉ rẽ trái.
     - Trục phụ Đông - Tây (3 làn/hướng): làn 0 chỉ rẽ phải, làn 1 chỉ đi thẳng, làn 2 chỉ rẽ trái.
   - **Mô hình Sublane SL2015**: Thiết lập `--lateral-resolution 0.8` kết hợp tham số xe máy `width=0.85m`, `minGapLat=0.60m` cho phép **2 xe máy chạy/xếp hàng song song trong cùng một làn 3,2m** (`2 * 0.85 + 0.60 = 2.30m <= 3.20m`) và chặn hoàn toàn tình trạng 3 xe song song (`3.75m > 3.20m`).
   - **16 Signal Links & 2 chế độ pha 4 pha + RTOR `'s'`**: 4 liên kết rẽ phải `[0, 5, 8, 13]` dùng trạng thái `'s'` (RTOR) trong các pha đỏ và `'G'` trong pha xanh cùng hướng (`min_green = 15s`, `yellow = 3s`):
     - **`split_4phase`** (theo chiều kim đồng hồ): `0=NORTH_ALL -> 1=EAST_ALL -> 2=SOUTH_ALL -> 3=WEST_ALL` (`normal`: `30/40/30/40s`, `peak`: `45/35/45/35s`).
     - **`symmetric_4phase`**: `0=NS_STRAIGHT -> 1=NS_LEFT -> 2=EW_STRAIGHT -> 3=EW_LEFT` (`normal`: `25/20/15/50s`, `peak`: `45/20/15/55s`).
   - **Đội xe 3 nhóm phương tiện & tỷ lệ rẽ**: **70% xe máy** (`0.25 PCU`), **25% ô tô con** (`1.0 PCU`), **5% xe buýt** (`2.0 PCU`, dài 10,5m, `HBEFA3/Bus`). Tỷ lệ rẽ: Bắc/Nam `70% thẳng / 15% phải / 15% trái`; Đông/Tây `15% thẳng / 20% phải / 65% trái`.
2. **Xây dựng đúng 2 kịch bản lưu lượng 3.600 giây (60% BN / 40% ĐT)**:
   - **S1 (`normal`)**: 8.000 xe/giờ.
   - **S2 (`peak`)**: 14.800 xe/giờ (185% giờ bình thường).
3. **Trạng thái các thuật toán điều khiển trên 5x3 / 40D (`min_green = 15s`, `yellow = 3s`)**:
   - **`FixedTimeController` (Đã chốt benchmark 5x3)**: Hiệu chỉnh 4 bộ thời lượng cho `split_4phase` và `symmetric_4phase` trên `normal` & `peak`.
   - **`MaxPressureController` (Đã chốt benchmark 5x3)**: Advanced-MP bảo vệ đoàn xe xanh (`lane_effective_pcu`), áp suất biên thoát tự do, loại trừ 4 làn RTOR `_0`.
   - **`QLearningController` (Đã chốt train & benchmark 5x3)**: Tabular Q-Learning Semi-MDP 864 trạng thái (`load_bin` tách tải `normal`/`peak`, giới hạn tập hành động ứng viên `{stay, target_phase}`, thưởng tích phân Semi-MDP kèm `pending_vehicles_end`).
   - **`DQNController` (Đã nâng cấp 40D, đang kiểm thử train & benchmark)**: Dueling Double-DQN 40D với `BalancedReplayBuffer`.
4. **Đánh giá Benchmark 5x3 (`2 chế độ pha x 2 kịch bản x 5 seeds = 20 lượt/thuật toán`)**:
   - Đo đạc thời gian chờ (`avg_waiting_time_s`, `system_avg_wait_s`, `wait_n/s/e/w_s`), độ trễ thực (`avg_delay_s`), hàng đợi (`veh`, `m`, `PCU`), thông lượng (`veh/h`), tỷ lệ hoàn thành (`%`), xe tồn đọng cuối kỳ (`pending_vehicles_end`), công bằng giữa các hướng (`fairness_index_s`), và an toàn (`collisions`, `teleports`).

---

## Kiến Trúc Hệ Thống

```mermaid
flowchart TD
    subgraph SUMO_Engine["Lõi Mô Phỏng Giao Thông (Eclipse SUMO 1.21+)"]
        Net["Ngã Tư Bất Đối Xứng 5x3, nhánh 400m<br/>(16 làn vào/ra, net/intersection.net.xml)"]
        Sublane["Mô Hình Sublane SL2015<br/>(--lateral-resolution 0.8, 2 xe máy song song/làn)"]
        VehFleet["Đội Xe 3 Nhóm<br/>(70% Xe Máy 0.25 | 25% Ô Tô 1.0 | 5% Xe Buýt 2.0 PCU)"]
        Scenarios["2 Kịch Bản 3,600s (60% BN / 40% ĐT)<br/>(normal: 8,000 | peak: 14,800 veh/h)"]
        TLS["16 Signal Links + RTOR 's'<br/>split_4phase (Bắc->Đông->Nam->Tây) | symmetric_4phase"]
    end

    subgraph Bridge["Gymnasium Wrapper (libsumo / TraCI)"]
        GymEnv["SumoIntersectionEnv<br/>(obs_dim=40, action_dim=4, min_green=15s, yellow=3s)"]
    end

    subgraph Controllers["Bộ Điều Khiển (controllers/)"]
        FT["FixedTime & Max-Pressure (40D - Benchmarked)"]
        RL["Q-Learning (40D/864 states - Benchmarked)<br/>DQN (40D Dueling Double-DQN - Next)"]
    end

    subgraph Metrics["Đo Đạc & Phân Tích (results/ & analysis/)"]
        M1["Wait Time, System Wait & N/S/E/W Fairness (s)"]
        M2["Time Loss Delay (s)"]
        M3["Queue (veh, m, PCU) & Throughput (veh/h)"]
        M4["Completion Rate (%) & Collisions/Teleports"]
    end

    SUMO_Engine <-->|libsumo / TraCI| Bridge
    Bridge -->|Observation 40D| FT
    FT -->|Action 0..3| Bridge
    Bridge -->|Telemetry| Metrics
```

---

## Yêu Cầu Môi Trường & Cài Đặt

1. **Eclipse SUMO 1.20.0+** (khuyến nghị 1.21.0+), thiết lập biến môi trường `SUMO_HOME`.
2. **Python 3.12+**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

---

## Hướng Dẫn Tái Lập Thực Nghiệm (5x3)

```powershell
# Bước 1: Dựng mạng lưới 5x3 (400m, 16 làn, 16 links, split_4phase clockwise + symmetric_4phase + RTOR 's')
python net/build_network.py

# Bước 2: Sinh 2 kịch bản lưu lượng 3.600s (normal, peak)
python scenarios/generate_scenarios.py

# Bước 3: Chạy bộ kiểm thử tự động (60 passed, 3 skipped cho 36D legacy)
pytest -v

# Bước 4: Chạy benchmark Fixed-Time 5x3 (20 lượt = 2 signal modes x 2 scenarios x 5 seeds)
python experiments/run_benchmark.py --fixed-time-5x3

# Bước 5: Kiểm định tính toàn vẹn và tái lập 5x3
python scripts/verify_reproducibility.py
```

---

## Xem Mô Phỏng Trực Quan (SUMO-GUI)

```powershell
# Demo Fixed-Time split_4phase (Bắc -> Đông -> Nam -> Tây) trên kịch bản bình thường (8.000 xe/giờ)
python scripts/run_gui.py --algorithm fixed_time --signal-mode split --scenario normal --delay 30 --steps 720

# Demo Fixed-Time symmetric_4phase trên kịch bản cao điểm (14.800 xe/giờ)
python scripts/run_gui.py --algorithm fixed_time --signal-mode symmetric --scenario peak --delay 30 --steps 720

# Chạy lần lượt cả 2 chế độ pha (split & symmetric) không bật GUI trong 3.600s
python scripts/run_gui.py --algorithm fixed_time --signal-mode both --scenario normal --no-gui --steps 720
```

---

## Tóm Tắt Kết Quả Thực Nghiệm `Fixed-Time 5x3` (20 Lượt Chạy 3.600s)

Toàn bộ 20 lượt chạy (`seeds = [42, 101, 202, 303, 404]`) trên `FixedTimeController` (`obs_dim=40`) hoàn thành với **0 va chạm (`collisions = 0`)** và **0 teleport (`teleports = 0`)**. Kết quả đối chứng 4 thuật toán trên 40D sẽ được cập nhật sau khi `MaxPressureController`, `QLearningController` và `DQNController` hoàn tất chuyển đổi từ 36D sang 40D.

| Chế độ pha | Kịch bản | Wait Time (s) | System Wait (s) | Delay (s) | Mean Q (PCU) | Throughput (veh/h) | Completion (%) | Pending End | Fairness (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `split_4phase` | `normal` | 101.35 ± 4.74 | 194.79 ± 9.98 | 128.16 ± 5.71 | 124.07 ± 5.94 | 6989.00 ± 95.86 | 87.96 ± 0.62 | 565.60 ± 42.45 | 62.68 ± 5.30 |
| `split_4phase` | `peak` | 212.91 ± 1.69 | 551.98 ± 18.67 | 276.03 ± 1.82 | 365.62 ± 4.20 | 9997.20 ± 106.19 | 67.67 ± 0.93 | 3680.00 ± 146.16 | **8.43 ± 1.66** |
| `symmetric_4phase` | `normal` | **59.60 ± 1.89** | **62.79 ± 2.30** | **81.42 ± 2.64** | **72.77 ± 2.91** | **7627.40 ± 80.24** | **96.00 ± 0.62** | **14.60 ± 27.89** | **16.47 ± 6.20** |
| `symmetric_4phase` | `peak` | 217.41 ± 6.04 | **470.31 ± 13.11** | 291.84 ± 8.22 | 386.57 ± 6.21 | **10469.80 ± 93.89** | **70.86 ± 0.83** | **3020.40 ± 164.90** | 21.05 ± 4.66 |

---

## Cấu Trúc Thư Mục

* `net/`: Mã nguồn dựng mạng lưới 5x3 (`build_network.py`, `intersection.tll.xml`, `intersection.net.xml`), tệp định nghĩa 3 nhóm xe với SL2015 2-abreast (`mixed_vehicles.add.xml`), cấu hình hiển thị (`gui-settings.xml`).
* `scenarios/`: Bộ sinh 2 kịch bản lưu lượng 3.600s (`generate_scenarios.py`, `scenario_normal.rou.xml`, `scenario_peak.rou.xml`, `seed_variants/`).
* `env/`: Môi trường Gymnasium `SumoIntersectionEnv` hỗ trợ `obs_dim=40`, 16 làn vào/ra, 16 signal links, `split_4phase` / `symmetric_4phase`, RTOR `'s'` và `libsumo`/`traci`.
* `controllers/`: `fixed_time.py` (đã chuyển đổi 5x3 / 40D); `max_pressure.py`, `q_learning.py`, `dqn.py` (đang giữ 36D chờ đợt chuyển đổi tiếp theo).
* `experiments/`: Chạy benchmark Fixed-Time 5x3 (`run_benchmark.py --fixed-time-5x3`) và huấn luyện RL (`train_agents.py`).
* `analysis/`: Xuất bảng thống kê (`export_tables_and_stats.py`) và vẽ biểu đồ (`visualize.py`).
* `results/`: Dữ liệu benchmark Fixed-Time 5x3 (`fixed_time_5x3_raw.csv`, `fixed_time_5x3_summary.csv`, `fixed_time_5x3_summary.md`) cùng các kết quả phân tích.
* `tests/`: Bộ kiểm thử đơn vị và tích hợp (`pytest`).
* `scripts/`: Công cụ kiểm định tái lập (`verify_reproducibility.py`), demo GUI (`run_gui.py`), đánh giá văn phong (`quality_gate_eval.py`).
* `latex/` & `docs/`: Báo cáo đồ án LaTeX (`DoAn.pdf`), slide bảo vệ (`presentation_slides.html`, `presentation_slides.md`), kịch bản thuyết trình và sổ tay phản biện.
