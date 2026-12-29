# Nghiên Cứu & Thực Nghiệm Điều Khiển Tín Hiệu Giao Thông Hỗn Hợp Tích Hợp RTOR (`3x3` → `5x3`, 36D) Trên SUMO

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.21.0+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-darkblue.svg)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/Tests-99%20passed-brightgreen.svg)](tests/)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-3x3%20%E2%86%92%205x3%2036D-success.svg)](scripts/verify_reproducibility.py)

---

## Thông Tin Đồ Án

* **Đề tài**: Nghiên cứu và thực nghiệm điều khiển tín hiệu đèn giao thông tại ngã tư đô thị có dòng xe hỗn hợp 3 nhóm và rẽ phải khi đèn đỏ (RTOR) trên phần mềm mô phỏng SUMO, với không gian quan sát bất biến hình học `36D` chuyển giao từ mạng lưới gốc `3x3` sang mạng lưới thực tế bất đối xứng `5x3`.
* **Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt**
* **Mã số sinh viên (MSSV)**: **20237425**
* **Lớp**: Hệ thống thông tin quản lý K68
* **Đơn vị đào tạo**: Khoa Toán - Tin, Trường Đại học Bách khoa Hà Nội
* **Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**
* **Năm học**: 2025 - 2026

---

## Tóm Tắt Đề Tài

Ùn tắc giao thông đô thị tại Việt Nam mang đặc thù dòng xe hỗn hợp (Mixed Traffic) quanh mốc chuẩn **70% xe máy** (`0.25 PCU`), **25% ô tô con** (`1.0 PCU`) và **5% xe buýt** (`2.0 PCU`, dài 10,5m) với **sai số ±5 điểm phần trăm** theo từng kịch bản/seed (xe máy `65–75%`, ô tô `20–30%`, buýt `1–10%`, tổng = `100%`). Mô phỏng áp dụng mô hình **Sublane SL2015** (`--lateral-resolution 0.75`) với bề rộng làn **3,75m** (5 sublane/làn, nhánh dài 400m) cho phép tối đa **3 xe máy** hoặc **1 ô tô + 1 xe máy chạy/xếp hàng song song trong cùng một làn**.

Quy trình thực nghiệm gồm **2 giai đoạn liên thông** trên không gian quan sát thống nhất **`obs_dim = 36`** (mức hướng di chuyển cho 12 luồng `N/S/E/W × {R, S, L}` + 4 chiều tồn đọng biên theo 4 nhánh):

1. **Bài toán gốc đối xứng `3x3` (`net/3x3/`, 12 làn vào/ra, 12 signal links, RTOR `'s'` tại `[0, 3, 6, 9]`):**
   - Lưu lượng 50/50 BN–ĐT, 2 kịch bản 3.600s: **`normal` = 6.000 veh/h**, **`peak` = 7.500 veh/h**.
   - **Bước 1 (chọn chế độ pha đèn trên `Fixed-Time`, 20 lượt):** `symmetric_4phase` thắng có ý nghĩa thống kê trước `split_4phase` (`System Avg Wait` TB toàn cục `169.62s` vs `403.57s`, `t = -24.8564`, `p = 1.33e-9`, Cohen's `d = -7.860`).
   - **Bước 2 (benchmark 4 thuật toán trên `symmetric_4phase`, 40 lượt):** `Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN` (`5 seeds = [42, 101, 202, 303, 404]`).
2. **Bài toán chuyển giao bất đối xứng `5x3` (`net/5x3/`, 16 làn vào/ra, 16 signal links, RTOR `'s'` tại `[0, 5, 8, 13]`):**
   - Trục chính Bắc–Nam 5 làn/hướng (đi thẳng `60%`, rẽ phải `20%`, rẽ trái `20%`), trục phụ Đông–Tây 3 làn/hướng (đi thẳng `20%`, rẽ phải `20%`, rẽ trái `60%`); lưu lượng 60/40 BN–ĐT, 2 kịch bản 3.600s: **`normal` = 8.000 veh/h**, **`peak` = 11.500 veh/h**.
   - Đánh giá **6 cấu hình** (`Fixed-Time`, `Max-Pressure`, `Q-Learning Zero-Shot/Fine-Tuned`, `DQN Zero-Shot/Fine-Tuned`) trên `symmetric_4phase` × `2 kịch bản` × `5 seeds` = **60 lượt mô phỏng**.

### Không Gian Quan Sát Thống Nhất 36D (`Unified 36D Movement-Level + Boundary-Pending Observation`)
* `obs[0:12]`: hàng đợi dừng trung bình/làn của 12 hướng di chuyển (`/ 60.0`).
* `obs[12:24]`: độ chiếm dụng (occupancy) trung bình/làn của 12 hướng di chuyển (`/ 100.0`).
* `obs[24:28]`: one-hot pha đèn hiện tại (4 pha).
* `obs[28:31]`: tỷ lệ 3 loại xe (`motorcycle`, `car`, `bus`).
* `obs[31]`: thời gian đã duy trì pha hiện tại (`/ 120.0`).
* `obs[32:36]`: lượng xe tồn đọng ngoài biên theo 4 nhánh `[pending_N, pending_S, pending_E, pending_W]` (`/ 200.0`).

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
        GymEnv["SumoIntersectionEnv<br/>obs_dim=36, action_dim=4, min_green=15s, yellow=3s"]
    end

    subgraph Controllers["Bộ Điều Khiển (controllers/)"]
        Base["Fixed-Time & Max-Pressure (36D)"]
        RL["Q-Learning (864 states) & Dueling Double-DQN (36D)<br/>Zero-Shot & Fine-Tuned Transfer (3x3 -> 5x3)"]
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

# 4. Kiểm định tái lập đầu-cuối (artifacts, checkpoint 36D, dữ liệu benchmark & mô phỏng thử)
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
# Demo DQN đã tinh chỉnh trên 5x3 (symmetric_4phase, kịch bản cao điểm 11.500 xe/giờ)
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
| `normal` | Fixed-Time | 64.23 ± 16.47 | 77.33 ± 16.55 | 55.98 | 5692.4 ± 92.10 | 95.49% |
| `normal` | **Max-Pressure** | **60.39 ± 13.02** | **76.29 ± 16.88** | **52.21** | **5750.4 ± 47.31** | **96.46%** |
| `normal` | Q-Learning | 70.26 ± 22.02 | 88.02 ± 23.40 | 61.55 | 5642.6 ± 81.51 | 94.66% |
| `normal` | DQN | 60.46 ± 7.76 | 77.20 ± 11.06 | 52.69 | 5741.2 ± 58.43 | 96.31% |
| `peak` | Fixed-Time | 275.02 ± 30.69 | **196.90 ± 6.47** | 171.04 | 6126.4 ± 71.55 | 81.72% |
| `peak` | **Max-Pressure** | **241.29 ± 27.25** | 235.31 ± 11.82 | 206.66 | **6243.2 ± 86.05** | **83.28%** |
| `peak` | Q-Learning | 268.58 ± 44.08 | 199.91 ± 8.63 | **165.30** | 6142.0 ± 154.10 | 81.92% |
| `peak` | DQN | 267.98 ± 37.21 | 215.29 ± 7.36 | 171.13 | 6126.2 ± 103.40 | 81.72% |

### 2. Mạng Chuyển Giao Bất Đối Xứng `5x3` (`results/5x3_transfer/summary_table.md`)

| Kịch bản | Cấu hình | System Wait (s) | Avg Delay (s) | Mean Q (PCU) | Throughput (veh/h) | Completion (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `normal` | Fixed-Time | 40.10 ± 3.77 | 49.14 ± 4.62 | 48.25 | 7730.2 ± 85.78 | 97.29% |
| `normal` | Max-Pressure | 41.33 ± 4.32 | 52.38 ± 5.56 | 47.46 | 7719.8 ± 76.66 | 97.16% |
| `normal` | Q-Learning (Zero-Shot) | 46.94 ± 2.80 | 61.17 ± 3.38 | 53.43 | 7693.4 ± 64.66 | 96.83% |
| `normal` | Q-Learning (Fine-Tuned) | 73.07 ± 25.75 | 83.96 ± 18.46 | 79.50 | 7597.2 ± 163.90 | 95.61% |
| `normal` | DQN (Zero-Shot) | 51.13 ± 6.53 | 64.51 ± 8.75 | 60.29 | 7691.4 ± 56.84 | 96.80% |
| `normal` | **DQN (Fine-Tuned)** | **37.78 ± 3.91** | **47.47 ± 4.90** | **44.31** | **7739.0 ± 72.45** | **97.40%** |
| `peak` | **Fixed-Time** | **218.71 ± 24.60** | 204.22 ± 17.17 | 288.11 | **9860.8 ± 190.02** | **85.81%** |
| `peak` | Max-Pressure | 241.88 ± 23.64 | 173.73 ± 4.45 | 224.80 | 9705.6 ± 164.85 | 84.46% |
| `peak` | Q-Learning (Zero-Shot) | 238.64 ± 20.70 | 176.48 ± 9.60 | 224.88 | 9751.6 ± 156.81 | 84.86% |
| `peak` | Q-Learning (Fine-Tuned) | 292.80 ± 13.42 | **134.99 ± 12.83** | **177.31** | 9454.0 ± 154.61 | 82.27% |
| `peak` | DQN (Zero-Shot) | 277.94 ± 28.35 | 212.78 ± 38.31 | 277.88 | 9576.6 ± 284.28 | 83.33% |
| `peak` | DQN (Fine-Tuned) | 257.14 ± 18.33 | 169.81 ± 8.71 | 207.72 | 9547.2 ± 164.58 | 83.07% |

---

## Cấu Trúc Thư Mục

```text
TrafficLight-SUMO-RL/
├── .agents/                        # Danh mục Global Skills (SKILLS_CATALOG.md)
├── .devcontainer/                  # Cấu hình GitHub Codespaces
├── .github/workflows/              # Workflows huấn luyện & benchmark song song
├── .messages/                      # TEAM_ROSTER.md, PROTOCOL.md & biên bản lịch sử
├── env/                            # SumoIntersectionEnv (sumo_env.py, obs_dim=36)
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
│   ├── 3x3/                        # dqn_symmetric.pt, q_learning_symmetric.npz (36D)
│   └── 5x3_finetuned/              # dqn_symmetric.pt, q_learning_symmetric.npz (36D)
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
