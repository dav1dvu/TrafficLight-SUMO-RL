# Nghiên Cứu & Thực Nghiệm Điều Khiển Tín Hiệu Giao Thông Ngã Tư Hỗn Hợp 5x2 Tích Hợp RTOR Trên SUMO

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.21.0+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-darkblue.svg)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/Tests-42%20Passed%20(100%25)-brightgreen.svg)](file:///C:/DATA/01_Projects/da2/turn-1/tests)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Audited%20%26%20Verified-success.svg)](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py)

---

## Thông Tin Đồ Án

* **Đề tài**: Nghiên cứu và thực nghiệm điều khiển tín hiệu đèn giao thông tại ngã tư đô thị bất đối xứng 5x2 có dòng xe hỗn hợp 3 nhóm và rẽ phải khi đèn đỏ (RTOR) trên phần mềm mô phỏng SUMO.
* **Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt**
* **Mã số sinh viên (MSSV)**: **20237425**
* **Lớp**: Hệ thống thông tin quản lý K68
* **Đơn vị đào tạo**: Khoa Toán - Tin, Trường Đại học Bách khoa Hà Nội
* **Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**
* **Năm học**: 2025 - 2026

---

## Tóm Tắt Đề Tài

Ùn tắc giao thông tại các đô thị lớn ở Việt Nam mang tính đặc thù cao do dòng xe hỗn hợp (Mixed Traffic) gồm 80% xe máy, 15% ô tô con và 5% xe buýt. Xe máy thường xuyên len lỏi và xếp hàng song song trong cùng một làn đường (hành vi phi làn), trong khi xe buýt thân dài 10,5m có gia tốc thấp và chiếm dụng mặt đường lớn. Các bộ điều khiển chu kỳ cố định (Fixed-Time) truyền thống dễ gây lãng phí thời gian xanh và tích tụ hàng đợi kéo dài khi lưu lượng tăng cao hoặc biến thiên theo khung giờ.

Đồ án giải quyết bài toán này qua 4 phần chính:

1. **Thiết kế mạng lưới nút giao bất đối xứng 5x2 tích hợp RTOR**:
   - **Hình học mạng lưới 5x2 (nhánh dài 400m)**: Trục chính Bắc - Nam gồm 5 làn vào / 5 làn ra mỗi hướng phân làn cứng (làn 0 chỉ rẽ phải, làn 1..3 chỉ đi thẳng, làn 4 chỉ rẽ trái); Trục phụ Đông - Tây gồm 2 làn vào / 2 làn ra mỗi hướng (làn 0 dùng chung đi thẳng + rẽ phải, làn 1 dùng chung đi thẳng + rẽ trái).
   - **Mô hình Sublane SL2015**: Thiết lập `--lateral-resolution 0.8` trong SUMO hình thành 20 sublane ảo trên trục Bắc - Nam và 8 sublane ảo trên trục Đông - Tây.
   - **18 Signal Links & 8 pha Split-Phasing + RTOR `'s'`**: Sử dụng Split-Phasing (`EAST_ALL` và `WEST_ALL`) cho trục Đông - Tây để tránh khóa chéo trên làn 1 dùng chung; 4 liên kết rẽ phải `[0, 5, 9, 14]` dùng trạng thái `'s'` (RTOR) trong các pha đỏ và `'G'` trong pha xanh cùng hướng.
   - **Đội xe 3 nhóm phương tiện**: 80% xe máy (`0.25 PCU`), 15% ô tô con (`1.0 PCU`), 5% xe buýt (`2.0 PCU`, dài 10,5m, `HBEFA3/Bus`); tỷ lệ rẽ đồng nhất 70% thẳng, 15% phải, 15% trái; PCU trung bình kỳ vọng `0.45 PCU/xe`.
2. **Xây dựng 4 kịch bản lưu lượng 3.600 giây (1 giờ thực tế)**:
   - **S1 (`normal`)**: 8.000 xe/giờ (70% BN / 30% ĐT).
   - **S2 (`peak`)**: 14.800 xe/giờ (185% giờ bình thường, 70% BN / 30% ĐT).
   - **S3 (`asym`)**: 12.000 xe/giờ (150% giờ bình thường, 55% BN / 45% ĐT).
   - **S4 (`dynamic_wave`)**: Sóng lưu lượng động 4 khung 15 phút (`8.000 -> 14.800 -> 12.000 -> 6.400` xe/giờ).
3. **Triển khai và đối chứng 4 thuật toán điều khiển (`min_green = 15s`, `yellow = 3s`)**:
   - **Fixed-Time**: Chu kỳ Webster `38/15/20/20s` ($C = 105\text{s}$).
   - **Max-Pressure**: Phản hồi áp lực PCU 3 nhóm xe trên 14 làn vào/ra (`0.25 / 1.0 / 2.0` PCU).
   - **Tabular Q-Learning**: Semi-MDP 144 trạng thái đồng trục theo pha, ngưỡng rời rạc hiệu chỉnh (`4/12` PCU và `2/6` PCU), mặt nạ lượt thăm `visit_counts`, chiết khấu $\gamma_{\text{eff}}$.
   - **Deep Q-Network (DQN)**: Mạng MLP `36 -> 128 -> 64 -> 4` nhận vector quan sát liên tục 36 chiều, Replay Buffer 20.000 mẫu, Target Network và Smooth L1 Loss.
4. **Đo đạc 8 nhóm chỉ số qua 80 lượt mô phỏng (`4 thuật toán x 4 kịch bản x 5 seeds`)**:
   - Thời gian chờ trung bình (`avg_waiting_time_s`, `in_network_avg_wait_s`), độ trễ thực (`timeLoss`), độ dài hàng đợi (`veh`, `m`, `PCU`), thông lượng (`veh/h`), P95 và Max waiting time, phát thải $\text{CO}_2$ (`kg` và `mg/xe` phân rã 3 nhóm xe), đường cong học và thời gian suy luận (`ms/quyết định`).

---

## Kiến Trúc Hệ Thống

```mermaid
flowchart TD
    subgraph SUMO_Engine["Lõi Mô Phỏng Giao Thông (Eclipse SUMO 1.21+)"]
        Net["Ngã Tư Bất Đối Xứng 5x2, nhánh 400m<br/>(net/intersection.net.xml)"]
        Sublane["Mô Hình Sublane SL2015<br/>(--lateral-resolution 0.8)"]
        VehFleet["Đội Xe 3 Nhóm<br/>(80% Xe Máy 0.25 | 15% Ô Tô 1.0 | 5% Xe Buýt 2.0 PCU)"]
        Scenarios["4 Kịch Bản 3,600s<br/>(scenarios/scenario_*.rou.xml)"]
        TLS["8 Pha Split-Phasing + RTOR 's'<br/>18 Signal Links, min_green=15s"]
    end

    subgraph Bridge["Gymnasium Wrapper (libsumo / TraCI)"]
        GymEnv["SumoIntersectionEnv<br/>(obs_dim=36, action_dim=4, 1 Hz telemetry)"]
    end

    subgraph Controllers["4 Thuật Toán Điều Khiển (controllers/)"]
        FT["Fixed-Time<br/>(Webster 38/15/20/20s, C=105s)"]
        MP["Max-Pressure<br/>(14 Lanes, 3-Class PCU)"]
        QL["Tabular Q-Learning<br/>(144 Semi-MDP States)"]
        DQN["Deep Q-Network<br/>(PyTorch MLP 36->128->64->4)"]
    end

    subgraph Metrics["Đo Đạc & Phân Tích (results/ & analysis/)"]
        M1["Wait Time, P95 & Max Wait (s)"]
        M2["Time Loss Delay (s)"]
        M3["Queue (veh, m, PCU) & Throughput (veh/h)"]
        M4["CO2 (kg & mg/veh) 3 Nhóm Xe"]
        M5["Learning Curve & Inference Time (ms)"]
    end

    SUMO_Engine <-->|libsumo / TraCI| Bridge
    Bridge -->|Observation 36D| Controllers
    Controllers -->|Action 0..3| Bridge
    Bridge -->|1 Hz Telemetry| Metrics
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

## Hướng Dẫn Tái Lập Thực Nghiệm

```powershell
# Bước 1: Dựng mạng lưới 5x2 (400m, 18 links, Split-Phasing + RTOR 's')
python net/build_network.py

# Bước 2: Sinh 4 kịch bản lưu lượng 3.600s (seed=42)
python scenarios/generate_scenarios.py

# Bước 3: Chạy bộ kiểm thử tự động (42/42 tests)
pytest -v

# Bước 4: Huấn luyện công bằng Q-Learning và DQN (20 tập x 3.600s)
python experiments/train_agents.py

# Bước 5: Chạy benchmark 80 lượt mô phỏng (4 algos x 4 scenarios x 5 seeds)
python experiments/run_benchmark.py

# Bước 6: Xuất bảng thống kê và vẽ 8 biểu đồ 300 DPI
python analysis/export_tables_and_stats.py
python analysis/visualize.py

# Bước 7: Kiểm định tính toàn vẹn và tái lập
python scripts/verify_reproducibility.py

# Bước 8: Kiểm tra chất lượng văn phong và biên dịch LaTeX
python scripts/quality_gate_eval.py
cd latex
pdflatex -interaction=nonstopmode DoAn.tex
biber DoAn
pdflatex -interaction=nonstopmode DoAn.tex
cd ..
```

---

## Xem Mô Phỏng Trực Quan (SUMO-GUI)

```powershell
# Demo DQN trên kịch bản cao điểm (14.800 xe/giờ)
python scripts/run_gui.py --algorithm dqn --scenario peak --delay 30 --steps 3600

# Demo Max-Pressure trên kịch bản sóng lưu lượng động (4 khung 15 phút)
python scripts/run_gui.py --algorithm max-pressure --scenario dynamic_wave --delay 30 --steps 3600

# Demo Q-Learning trên kịch bản lệch hướng (12.000 xe/giờ)
python scripts/run_gui.py --algorithm q-learning --scenario asym --delay 30 --steps 3600
```

---

## Tóm Tắt Kết Quả Thực Nghiệm (80 Lượt Chạy 3.600s)

Toàn bộ 80 lượt chạy hoàn thành với **0 va chạm**, **0 teleport** và **0 giá trị NaN/Inf**. Kiểm định ANOVA ghi nhận **57/60** phép thử đạt $p < 0,001$ và **60/60** đạt $p < 0,05$.

| Kịch bản | Thuật toán | Wait (s) | P95 Wait (s) | Max Wait (s) | Delay (s) | Mean Q (veh) | Mean Q (m) | Throughput (veh/h) | CO2 (kg) | CO2 (mg/xe) | Inf Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S1 Normal | Fixed-Time | **145.6** | 572.2 | 773.4 | **188.0** | **305.5** | **1044.8** | **6950.2** | **3876.8** | **506448** | **0.0046** |
| S1 Normal | Max-Pressure | 174.7 | 545.0 | **756.8** | 245.0 | 369.8 | 1260.0 | 6772.0 | 4539.1 | 591522 | 0.0436 |
| S1 Normal | Q-Learning | 174.5 | **536.9** | 967.6 | 283.4 | 410.1 | 1388.5 | 6370.2 | 4736.2 | 656837 | 0.3330 |
| S1 Normal | DQN | 153.0 | 606.0 | 811.2 | 196.6 | 324.6 | 1108.1 | 6886.8 | 3946.7 | 519726 | 0.3073 |
| S2 Peak | Fixed-Time | 258.1 | **640.2** | **796.0** | 367.5 | 690.2 | 2334.9 | 8370.0 | 7506.5 | 783332 | **0.0046** |
| S2 Peak | Max-Pressure | 235.6 | 742.0 | 802.8 | 392.1 | 603.9 | 2036.4 | 7914.6 | 7249.5 | 796117 | 0.0418 |
| S2 Peak | Q-Learning | **179.8** | 699.2 | 997.8 | 388.8 | **581.9** | **1985.3** | 7822.0 | **7178.3** | 797413 | 0.3248 |
| S2 Peak | DQN | 251.8 | 664.1 | 817.2 | **357.1** | 695.9 | 2353.8 | **8552.2** | 7497.3 | **768508** | 0.3139 |
| S3 Asym | Fixed-Time | 180.6 | **601.8** | **794.8** | 238.6 | **428.1** | **1465.8** | **7725.6** | 5044.3 | 589458 | **0.0046** |
| S3 Asym | Max-Pressure | 241.5 | 722.8 | 812.2 | 376.8 | 552.2 | 1870.7 | 7101.6 | 6437.3 | 779361 | 0.0464 |
| S3 Asym | Q-Learning | 211.0 | 709.4 | 985.8 | 395.8 | 562.4 | 1904.5 | 6632.0 | 6264.9 | 815416 | 0.2948 |
| S3 Asym | DQN | **179.3** | 623.0 | 818.2 | **236.5** | 429.9 | 1470.4 | 7702.2 | **4973.9** | **585445** | 0.3100 |
| S4 Wave | Fixed-Time | 229.7 | **601.5** | **794.8** | 318.8 | 546.3 | 1842.1 | 7609.4 | 6054.1 | 708749 | **0.0048** |
| S4 Wave | Max-Pressure | 214.3 | 729.0 | 808.0 | 346.0 | 504.7 | 1696.0 | 7212.8 | 6050.2 | 726588 | 0.0472 |
| S4 Wave | Q-Learning | **185.7** | 616.4 | 973.8 | 352.2 | **470.8** | **1582.0** | 6842.6 | **5812.0** | 744467 | 0.2811 |
| S4 Wave | DQN | 222.3 | 631.2 | 816.4 | **306.3** | 532.9 | 1798.7 | **7745.2** | 5883.5 | **693163** | 0.3456 |

---

## Cấu Trúc Thư Mục

* `net/`: Mã nguồn dựng mạng lưới 5x2 (`build_network.py`), tệp định nghĩa 3 nhóm xe (`mixed_vehicles.add.xml`), cấu hình hiển thị (`gui-settings.xml`).
* `scenarios/`: Bộ sinh 4 kịch bản lưu lượng 3.600s (`generate_scenarios.py`, `scenario_{normal,peak,asym,dynamic_wave}.rou.xml`).
* `env/`: Môi trường Gymnasium `SumoIntersectionEnv` hỗ trợ `obs_dim=36`, 14 làn, RTOR và `libsumo`/`traci`.
* `controllers/`: 4 bộ điều khiển (`fixed_time.py`, `max_pressure.py`, `q_learning.py`, `dqn.py`).
* `experiments/`: Huấn luyện RL công bằng (`train_agents.py`) và chạy benchmark 80 lượt (`run_benchmark.py`).
* `analysis/`: Xuất bảng thống kê (`export_tables_and_stats.py`) và vẽ 8 biểu đồ 300 DPI (`visualize.py`).
* `results/`: Dữ liệu thô (`raw_benchmark_metrics.csv`), tổng hợp (`benchmark_summary.csv`), kiểm định thống kê và biểu đồ (`figures/`).
* `tests/`: Bộ kiểm thử đơn vị và tích hợp (`pytest`).
* `scripts/`: Công cụ kiểm định tái lập (`verify_reproducibility.py`), demo GUI (`run_gui.py`), đánh giá văn phong (`quality_gate_eval.py`).
* `latex/` & `docs/`: Báo cáo đồ án LaTeX (`DoAn.pdf`), slide bảo vệ (`presentation_slides.html`, `presentation_slides.md`), kịch bản thuyết trình và sổ tay phản biện.
