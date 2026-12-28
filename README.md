# Nghiên Cứu & Thực Nghiệm Điều Khiển Tín Hiệu Giao Thông Hỗn Hợp Tích Hợp RTOR (`3x3` → `5x3`, 32D) Trên SUMO

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.21.0+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-darkblue.svg)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/Tests-pytest%20suite-brightgreen.svg)](tests/)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-3x3%20%E2%86%92%205x3%2032D-success.svg)](scripts/verify_reproducibility.py)

---

## Thông Tin Đồ Án

* **Đề tài**: Nghiên cứu và thực nghiệm điều khiển tín hiệu đèn giao thông tại ngã tư đô thị có dòng xe hỗn hợp 3 nhóm và rẽ phải khi đèn đỏ (RTOR) trên phần mềm mô phỏng SUMO, với không gian quan sát bất biến hình học `32D` chuyển giao từ mạng lưới gốc `3x3` sang mạng lưới thực tế bất đối xứng `5x3`.
* **Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt**
* **Mã số sinh viên (MSSV)**: **20237425**
* **Lớp**: Hệ thống thông tin quản lý K68
* **Đơn vị đào tạo**: Khoa Toán - Tin, Trường Đại học Bách khoa Hà Nội
* **Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**
* **Năm học**: 2025 - 2026

---

## Tóm Tắt Đề Tài

Ùn tắc giao thông đô thị tại Việt Nam mang đặc thù dòng xe hỗn hợp (Mixed Traffic) quanh mốc chuẩn **70% xe máy** (`0.25 PCU`), **25% ô tô con** (`1.0 PCU`) và **5% xe buýt** (`2.0 PCU`, dài 10,5m) với **sai số ±5 điểm phần trăm** theo từng kịch bản/seed (xe máy `65–75%`, ô tô `20–30%`, buýt `1–10%`, tổng = `100%`). Mô phỏng áp dụng mô hình **Sublane SL2015** (`--lateral-resolution 0.75`) với bề rộng làn **3,75m** (5 sublane/làn, nhánh dài 400m) cho phép tối đa **3 xe máy** hoặc **1 ô tô + 1 xe máy chạy/xếp hàng song song trong cùng một làn**.

Quy trình thực nghiệm gồm **2 giai đoạn liên thông** trên không gian quan sát thống nhất **`obs_dim = 32`** (mức hướng di chuyển cho 12 luồng `N/S/E/W × {R, S, L}`):

1. **Bài toán gốc đối xứng `3x3` (`net/3x3/`, 12 làn vào/ra, 12 signal links, RTOR `'s'` tại `[0, 3, 6, 9]`):**
   - Lưu lượng 50/50 BN–ĐT, 2 kịch bản 3.600s: **`normal` = 6.000 veh/h**, **`peak` = 11.100 veh/h**.
   - **Bước 1 (chọn chế độ pha đèn trên `Fixed-Time`, 20 lượt):** `symmetric_4phase` thắng có ý nghĩa thống kê trước `split_4phase` (`System Avg Wait` TB toàn cục `371.38s` vs `562.11s`, `t = -6.8802`, `p = 7.23e-5`, Cohen's `d = -2.176`).
   - **Bước 2 (benchmark 4 thuật toán trên `symmetric_4phase`, 40 lượt):** `Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN` (`5 seeds = [42, 101, 202, 303, 404]`).
2. **Bài toán chuyển giao bất đối xứng `5x3` (`net/5x3/`, 16 làn vào/ra, 16 signal links, RTOR `'s'` tại `[0, 5, 8, 13]`):**
   - Trục chính Bắc–Nam 5 làn/hướng (đi thẳng `60%`, rẽ phải `20%`, rẽ trái `20%`), trục phụ Đông–Tây 3 làn/hướng (đi thẳng `20%`, rẽ phải `20%`, rẽ trái `60%`); lưu lượng 60/40 BN–ĐT, 2 kịch bản 3.600s: **`normal` = 8.000 veh/h**, **`peak` = 14.800 veh/h**.
   - Đánh giá **6 cấu hình** (`Fixed-Time`, `Max-Pressure`, `Q-Learning Zero-Shot/Fine-Tuned`, `DQN Zero-Shot/Fine-Tuned`) trên `symmetric_4phase` × `2 kịch bản` × `5 seeds` = **60 lượt mô phỏng**.

### Không Gian Quan Sát Thống Nhất 32D (`Unified 32D Movement-Level Observation`)
* `obs[0:12]`: hàng đợi dừng trung bình/làn của 12 hướng di chuyển (`/ 60.0`).
* `obs[12:24]`: độ chiếm dụng (occupancy) trung bình/làn của 12 hướng di chuyển (`/ 100.0`).
* `obs[24:28]`: one-hot pha đèn hiện tại (4 pha).
* `obs[28:31]`: tỷ lệ 3 loại xe (`motorcycle`, `car`, `bus`).
* `obs[31]`: thời gian đã duy trì pha hiện tại (`/ 120.0`).

---

## Kiến Trúc Hệ Thống

```mermaid
flowchart TD
    subgraph SUMO_Engine["Lõi Mô Phỏng Giao Thông (Eclipse SUMO 1.21+)"]
        Net3["Mạng Gốc Đối Xứng 3x3 (12 làn)<br/>net/3x3/intersection_3x3.net.xml"]
        Net5["Mạng Chuyển Giao Bất Đối Xứng 5x3 (16 làn)<br/>net/5x3/intersection_5x3.net.xml"]
        Sublane["Sublane SL2015 (--lateral-resolution 0.75, làn 3.75m)<br/>70% Xe máy | 25% Ô tô | 5% Xe buýt (±5%, buýt >= 1%)"]
        Scenarios["Kịch bản 3,600s (normal & peak, 5 seeds)<br/>scenarios/3x3/ & scenarios/5x3/"]
    end

    subgraph Bridge["Gymnasium Wrapper (libsumo / TraCI)"]
        GymEnv["SumoIntersectionEnv<br/>obs_dim=32, action_dim=4, min_green=15s, yellow=3s"]
    end

    subgraph Controllers["Bộ Điều Khiển (controllers/)"]
        Base["Fixed-Time & Max-Pressure (32D)"]
        RL["Q-Learning (864 states) & Dueling Double-DQN (32D)<br/>Zero-Shot & Fine-Tuned Transfer (3x3 -> 5x3)"]
    end

    subgraph Outputs["Đo Đạc & Báo Cáo (results/, analysis/, latex/)"]
        Res["results/3x3/ (40 runs) & results/5x3_transfer/ (60 runs)<br/>ANOVA, t-test, 8 figures/topology"]
        Thesis["latex/DoAn.pdf"]
    end

    Net3 --> GymEnv
    Net5 --> GymEnv
    Sublane --> GymEnv
    Scenarios --> GymEnv
    GymEnv <-->|libsumo / TraCI| Base
    GymEnv <-->|libsumo / TraCI| RL
    Base --> Res
    RL --> Res
    Res --> Thesis
```

---

## Yêu Cầu Môi Trường & Cài Đặt

1. **Eclipse SUMO 1.20.0+** (khuyến nghị 1.21.0+), cấu hình biến môi trường `SUMO_HOME`.
2. **Python 3.12+**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

Hướng dẫn chạy huấn luyện và benchmark song song trên **GitHub Actions / Codespaces** xem tại [SETUP.md](SETUP.md).

---

## Hướng Dẫn Tái Lập & Kiểm Chứng

```powershell
# 1. Dựng mạng lưới 3x3 và 5x3 (xuất vào net/3x3/ và net/5x3/)
python net/build_network.py --topology all

# 2. Sinh kịch bản lưu lượng 3.600s (xuất vào scenarios/3x3/ và scenarios/5x3/)
python scenarios/generate_scenarios.py --topology all

# 3. Chạy bộ kiểm thử tự động
pytest -v

# 4. Kiểm định tái lập đầu-cuối (artifacts, checkpoint 32D, dữ liệu benchmark & mô phỏng thử)
python scripts/verify_reproducibility.py

# 5. Xuất bảng thống kê và biểu đồ (300 DPI, đồng bộ sang latex/Hinhve/)
python analysis/export_tables_and_stats.py --topology 3x3
python analysis/export_tables_and_stats.py --topology 5x3_transfer
python analysis/visualize.py --topology 3x3
python analysis/visualize.py --topology 5x3_transfer
```

---

## Xem Mô Phỏng Trực Quan (SUMO-GUI)

```powershell
# Demo DQN đã tinh chỉnh trên 5x3 (symmetric_4phase, kịch bản cao điểm 14.800 xe/giờ)
python scripts/run_gui.py --topology 5x3 --algorithm dqn --signal-mode symmetric --scenario peak --delay 30 --steps 720

# Demo Q-Learning trên 3x3 (symmetric_4phase, kịch bản bình thường 6.000 xe/giờ)
python scripts/run_gui.py --topology 3x3 --algorithm q_learning --signal-mode symmetric --scenario normal --delay 30 --steps 720

# Chạy không bật GUI
python scripts/run_gui.py --topology 5x3 --algorithm max_pressure --signal-mode symmetric --scenario normal --no-gui --steps 720
```

---

## Tóm Tắt Kết Quả Thực Nghiệm (`symmetric_4phase`, 5 Seeds, 3.600s)

Toàn bộ **40 lượt** trên `3x3` (`results/3x3/raw_benchmark_metrics.csv`) và **60 lượt** trên `5x3_transfer` (`results/5x3_transfer/raw_benchmark_metrics.csv`) hoàn tất với **`collisions = 0`**, **`teleports = 0`** và **`0` giá trị NaN**.

### 1. Mạng Gốc Đối Xứng `3x3` (`results/3x3/summary_table.md`)

| Kịch bản | Thuật toán | System Wait (s) | Avg Delay (s) | Mean Q (PCU) | Throughput (veh/h) | Completion (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `normal` | Fixed-Time | 131.03 ± 8.20 | 168.60 ± 12.29 | 115.56 | 5421.0 ± 22.83 | 90.94% |
| `normal` | **Max-Pressure** | **127.19 ± 6.32** | **168.40 ± 7.97** | **112.73** | **5497.6 ± 48.98** | **92.22%** |
| `normal` | Q-Learning | 292.22 ± 56.47 | 260.77 ± 29.56 | 177.72 | 4720.0 ± 154.05 | 79.17% |
| `normal` | DQN | 144.89 ± 13.71 | 201.78 ± 19.17 | 124.77 | 5368.0 ± 45.85 | 90.05% |
| `peak` | **Fixed-Time** | **611.74 ± 13.02** | **328.23 ± 3.70** | 287.47 | **7010.8 ± 63.70** | **63.18%** |
| `peak` | Max-Pressure | 628.41 ± 17.46 | 341.71 ± 3.50 | 294.26 | 6891.0 ± 59.18 | 62.10% |
| `peak` | Q-Learning | 709.10 ± 11.59 | 335.19 ± 15.80 | 278.60 | 6558.6 ± 93.13 | 59.10% |
| `peak` | DQN | 668.24 ± 15.97 | 353.37 ± 2.74 | **262.48** | 6537.8 ± 76.21 | 58.92% |

### 2. Mạng Chuyển Giao Bất Đối Xứng `5x3` (`results/5x3_transfer/summary_table.md`)

| Kịch bản | Cấu hình | System Wait (s) | Avg Delay (s) | Mean Q (PCU) | Throughput (veh/h) | Completion (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `normal` | **Fixed-Time** | **57.84 ± 3.61** | **74.96 ± 4.03** | **67.03** | **7660.8 ± 75.61** | **96.42%** |
| `normal` | Max-Pressure | 76.33 ± 20.85 | 95.13 ± 15.49 | 84.44 | 7550.0 ± 150.21 | 95.01% |
| `normal` | Q-Learning (Zero-Shot) | 74.32 ± 6.86 | 99.96 ± 9.08 | 88.08 | 7568.4 ± 75.54 | 95.25% |
| `normal` | Q-Learning (Fine-Tuned) | 217.58 ± 31.09 | 128.11 ± 4.30 | 116.48 | 6876.6 ± 135.21 | 86.54% |
| `normal` | DQN (Zero-Shot) | 225.29 ± 38.27 | 154.89 ± 10.10 | 137.11 | 6621.8 ± 165.97 | 83.33% |
| `normal` | DQN (Fine-Tuned) | 72.89 ± 5.06 | 98.67 ± 6.43 | 85.31 | 7519.8 ± 79.23 | 94.64% |
| `peak` | Fixed-Time | 466.04 ± 10.97 | 291.07 ± 2.50 | 386.83 | 10517.6 ± 84.86 | 71.19% |
| `peak` | **Max-Pressure** | **417.79 ± 12.64** | 212.95 ± 7.87 | 276.66 | 11018.8 ± 87.45 | 74.58% |
| `peak` | Q-Learning (Zero-Shot) | 438.44 ± 12.22 | 244.82 ± 16.29 | 325.37 | 10772.2 ± 196.14 | 72.91% |
| `peak` | Q-Learning (Fine-Tuned) | 434.85 ± 21.84 | **193.04 ± 11.76** | 258.81 | **11023.4 ± 115.88** | **74.61%** |
| `peak` | DQN (Zero-Shot) | 493.62 ± 10.84 | 237.74 ± 18.35 | 273.87 | 10357.8 ± 149.76 | 70.10% |
| `peak` | DQN (Fine-Tuned) | 457.34 ± 11.97 | 199.69 ± 6.02 | **241.53** | 10611.4 ± 112.75 | 71.82% |

---

## Cấu Trúc Thư Mục

```text
TrafficLight-SUMO-RL/
├── .agents/                        # Danh mục Global Skills (SKILLS_CATALOG.md)
├── .devcontainer/                  # Cấu hình GitHub Codespaces
├── .github/workflows/              # Workflows huấn luyện & benchmark song song
├── .messages/                      # TEAM_ROSTER.md, PROTOCOL.md & biên bản lịch sử
├── env/                            # SumoIntersectionEnv (sumo_env.py, obs_dim=32)
├── controllers/                    # base_controller, fixed_time, max_pressure, q_learning, dqn
├── net/
│   ├── build_network.py            # Script sinh mạng lưới (--topology 3x3|5x3|all)
│   ├── mixed_vehicles.add.xml      # Đội xe 3 nhóm dùng chung (SL2015)
│   ├── gui-settings.xml            # Hiển thị SUMO-GUI dùng chung
│   ├── 3x3/                        # intersection_3x3.{nod,edg,con,tll,net}.xml + .sumocfg
│   └── 5x3/                        # intersection_5x3.{nod,edg,con,tll,net}.xml + .sumocfg
├── scenarios/
│   ├── generate_scenarios.py       # Script sinh kịch bản (--topology 3x3|5x3|all)
│   ├── 3x3/                        # scenario_{normal,peak}.rou.xml
│   └── 5x3/                        # scenario_{normal,peak}.rou.xml + seed_variants/
├── models/saved_models/
│   ├── 3x3/                        # dqn_symmetric.pt, q_learning_symmetric.npz (32D)
│   └── 5x3_finetuned/              # dqn_symmetric.pt, q_learning_symmetric.npz (32D)
├── experiments/                    # train_agents.py, run_benchmark.py, run_fundamental_diagram.py
├── analysis/                       # select_best_signal_mode.py, export_tables_and_stats.py, visualize.py, fundamental_diagram.py
├── cloud/                          # merge_benchmark_shards.py
├── results/
│   ├── 3x3/                        # Dữ liệu, kiểm định thống kê & figures/ (8 ảnh)
│   ├── 5x3_finetuned/              # training_log.csv quá trình tinh chỉnh 5x3
│   ├── 5x3_transfer/               # Dữ liệu, kiểm định thống kê & figures/ (8 ảnh)
│   ├── fd/                         # Dữ liệu Fundamental Diagram (k-v-q)
│   └── figures/                    # Biểu đồ Fundamental Diagram (fig_fd_*.png)
├── scripts/                        # run_gui.py, verify_reproducibility.py, quality_gate_eval.py, print_quality_report.py
├── tests/                          # Bộ kiểm thử pytest
├── latex/                          # DoAn.tex, DoAn.pdf, Bia.tex, *.bib, Chuong/, Hinhve/
├── plan/                           # master_3x3_to_5x3_transfer_plan.md
├── ref/                            # Tài liệu tham khảo & mã nguồn GAMA gốc
├── conftest.py, requirements.txt, .gitignore, README.md, SETUP.md
```
