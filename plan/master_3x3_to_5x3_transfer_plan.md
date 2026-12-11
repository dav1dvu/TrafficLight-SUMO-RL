# MASTER PLAN: NGÃ TƯ GỐC 3x3 RTOR → CHUYỂN GIAO SANG 5x3 RTOR, FUNDAMENTAL DIAGRAM & HẠ TẦNG CLOUD (MODAL + GITHUB ACTIONS)

**Ngày lập:** 11/12/2026  
**Trạng thái:** Đã chốt yêu cầu với chủ dự án (4/4 quyết định kiến trúc) — Sẵn sàng thực thi ở lượt kế tiếp  
**Phân công theo `.messages/TEAM_ROSTER.md`:** `teamlead` (kiến trúc & ADR), `traffic_env` (3x3/5x3 network & env 32D), `rl_engineer` (transfer Q-Learning/DQN & Modal), `benchmark_analyst` (GitHub Actions Matrix, Fundamental Diagram, visualize), `qa_engineer` (pytest & determinism).

---

## 0. TÓM TẮT 4 QUYẾT ĐỊNH KIẾN TRÚC ĐÃ CHỐT

1. **Bài toán gốc 3x3 RTOR (Chương 3):**
   - Hình học đối xứng 3 làn mỗi hướng (`0: R (RTOR 's'), 1: S, 2: L`), 12 làn vào / 12 làn ra, 12 signal links, nhánh dài 400m, rộng 3,2m, Sublane SL2015 (`--lateral-resolution 0.8`), đội xe 70% xe máy / 25% ô tô / 5% xe buýt.
   - Lưu lượng & tỷ lệ rẽ: Đối xứng **50/50 BN-ĐT**, tỷ lệ rẽ **60% thẳng / 20% phải / 20% trái** cho cả 4 hướng.
   - Hai kịch bản 3.600s quy đổi tương đương tải/làn so với 5x3:
     - `normal`: **6.000 veh/h** (`N=1.500, S=1.500, E=1.500, W=1.500`).
     - `peak`: **11.100 veh/h** (`N=2.775, S=2.775, E=2.775, W=2.775`).
   - Quy trình 2 bước:
     - **Bước 1 (3x3):** Chạy `Fixed-Time` so sánh `split_4phase` vs `symmetric_4phase` (`2 modes × 2 scenarios × 5 seeds = 20 lượt`). Chọn chế độ đèn thắng cuộc (`BEST_SIGNAL_MODE`) bằng kiểm định thống kê & chỉ số cốt lõi.
     - **Bước 2 (3x3):** Chạy tiếp 3 thuật toán (`Max-Pressure`, `Q-Learning`, `DQN`) trên 3x3 **chỉ với `BEST_SIGNAL_MODE`**.
2. **Không gian quan sát bất biến hình học 32D (`Unified 32D Movement-Level Observation`):**
   - Chuẩn hóa vector quan sát về **32 chiều cố định** cho cả 3x3 và 5x3 theo **12 hướng di chuyển** (`N_R, N_S, N_L, S_R, S_S, S_L, E_R, E_S, E_L, W_R, W_S, W_L`):
     - `obs[0:12]`: hàng đợi dừng trung bình/làn của 12 hướng di chuyển (`/ 60.0`).
     - `obs[12:24]`: độ chiếm dụng (occupancy) trung bình/làn của 12 hướng di chuyển (`/ 100.0`).
     - `obs[24:28]`: one-hot pha đèn hiện tại (4 pha).
     - `obs[28:31]`: tỷ lệ 3 loại xe (`motorcycle, car, bus`).
     - `obs[31]`: thời gian đã duy trì pha hiện tại (`/ 120.0`).
   - Trên **3x3**: mỗi hướng là 1 làn duy nhất (`N2J0_0..2`, ...).
   - Trên **5x3**: hướng `N_S` lấy trung bình 3 làn `N2J0_1..3`, hướng `S_S` lấy trung bình 3 làn `S2J0_1..3`.
   - **Kết quả:** `QNetwork(obs_dim=32, action_dim=4)` và `QLearningController` (864 trạng thái, chuẩn hóa ngưỡng `load_bin` theo PCU/làn kiểm soát) **nạp trực tiếp 100% trọng số / Q-table từ 3x3 sang 5x3 không lệch kích thước**.
3. **Ngã tư 5x3 RTOR (Chương 4 — Kế thừa & Đánh giá đối chứng):**
   - Thừa hưởng `BEST_SIGNAL_MODE`, siêu tham số (`min_green=15s`, `yellow=3s`, `hysteresis`, `PCU weights`, kiến trúc mạng, `gamma`, `lr`...) và trọng số đã huấn luyện từ 3x3.
   - Đánh giá **cả 2 chế độ** trên 5x3 cho `Q-Learning` và `DQN`:
     - **Zero-Shot Transfer (`3x3 → 5x3`)**: nạp trực tiếp `q_table_3x3.npz` và `dqn_3x3.pt` chạy benchmark trên 5x3 (không train lại).
     - **Fine-Tuned Transfer (`3x3 → 5x3 Fine-Tuned`)**: khởi tạo từ trọng số 3x3 (`--init-from`), tinh chỉnh nhẹ trên 5x3 (`eps` thấp hơn, `lr` giảm) rồi benchmark đối chứng.
4. **Fundamental Diagram ($k - v - q$) & Hạ tầng Cloud:**
   - Vẽ **Fundamental Diagram** (3 đồ thị $q(k)$, $v(k)$, $v(q)$ + khớp mô hình lý thuyết tìm $v_f, k_c, q_{\max}, k_j$) trên **cả 3x3 và 5x3**, so sánh cả 4 thuật toán (`Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN`).
   - **Train:** trên **Modal.com** ($30/tháng credit miễn phí, container 8–16 physical cores + Volume lưu checkpoint).
   - **Benchmark & Fundamental Diagram sweep:** trên **GitHub Actions Matrix** (Repo Public = miễn phí không giới hạn, 20 jobs × 4 vCPUs = 80 vCPUs song song).
   - Toàn bộ hướng dẫn thao tác chi tiết đặt trong `SETUP.md`.

---

## 1. KIẾN TRÚC FILE & THAY ĐỔI DỰ KIẾN

```text
├── net/
│   ├── build_network.py              # [UPDATE] Tham số hóa --topology {3x3, 5x3}; xuất net/3x3/ & net/5x3/ (giữ tương thích net/intersection.net.xml cho 5x3)
│   ├── 3x3/                          # [NEW] intersection_3x3.{nod,edg,con,tll,net}.xml + intersection_3x3.sumocfg
│   └── 5x3/                          # [NEW] symlink/copy chuẩn hóa cho 5x3 (hoặc giữ net/intersection.net.xml làm mặc định 5x3)
├── scenarios/
│   ├── generate_scenarios.py         # [UPDATE] Hỗ trợ --topology {3x3, 5x3} + sinh dải lưu lượng cho Fundamental Diagram (--fd-sweep)
│   ├── 3x3/                          # [NEW] scenario_normal.rou.xml (6.000), scenario_peak.rou.xml (11.100)
│   └── 5x3/                          # [NEW/ALIAS] scenario_normal.rou.xml (8.000), scenario_peak.rou.xml (14.800)
├── env/
│   └── sumo_env.py                   # [UPDATE] Hỗ trợ topology="3x3"|"5x3", obs_dim=32 movement-level unified, bổ sung telemetry mật độ k (veh/km, PCU/km), vận tốc không gian v (km/h), lưu lượng q (veh/h, PCU/h) theo cửa sổ 60s
├── controllers/
│   ├── base_controller.py            # [UPDATE] Topology registry cho 3x3 & 5x3 (ORDERED_MOVEMENTS 12D, PHASE_TOPOLOGIES_BY_TOPO, PHASE_OBS_INDICES_32D)
│   ├── fixed_time.py                 # [UPDATE] Bổ sung preset Webster cho 3x3 (split & symmetric, normal & peak) + giữ preset 5x3
│   ├── max_pressure.py               # [UPDATE] Nhận tham số topology="3x3"|"5x3" để bind đúng incoming/outgoing lanes
│   ├── q_learning.py                 # [UPDATE] obs_dim=32, chuẩn hóa load_bin theo PCU/làn kiểm soát, hỗ trợ load_pretrained() cho transfer & fine-tune
│   └── dqn.py                        # [UPDATE] obs_dim=32 mặc định, hỗ trợ load_pretrained(path, reset_optimizer=True) cho transfer & fine-tune
├── experiments/
│   ├── train_agents.py               # [UPDATE] Thêm --topology {3x3,5x3}, --init-from <model_path>, --finetune (lr/eps thấp hơn), nới _build_balanced_cycle_schedule cho 8-16 workers
│   ├── run_benchmark.py              # [UPDATE] Thêm --topology {3x3,5x3}, --signal-mode {split,symmetric,both}, --stage {fixed_time_select,all_algos,transfer_compare}, --shard-index/--num-shards (hoặc --algo/--scenario/--seed) cho GitHub Actions Matrix + script merge CSV
│   └── run_fundamental_diagram.py    # [NEW] Chạy quét lưu lượng đa mức (10 mức tải cho 3x3 và 5x3 × 4 thuật toán) trích xuất chuỗi (k, v, q) theo cửa sổ 60s
├── analysis/
│   ├── select_best_signal_mode.py    # [NEW] Đọc kết quả Fixed-Time 3x3 (split vs symmetric), chạy t-test/Wilcoxon, xuất kết luận BEST_SIGNAL_MODE (JSON + Markdown)
│   ├── fundamental_diagram.py        # [NEW] Khớp đường cong Greenshields / Triangular MFD, tính v_f, k_c, q_max, k_j, vẽ bộ biểu đồ 3-panel (q-k, v-k, v-q) cho 3x3 & 5x3
│   ├── export_tables_and_stats.py    # [UPDATE] Xuất bảng tách biệt cho Chương 3 (3x3) và Chương 4 (5x3 Zero-Shot vs Fine-Tuned)
│   └── visualize.py                  # [UPDATE] Hỗ trợ vẽ biểu đồ tách theo topology 3x3 / 5x3 và biểu đồ so sánh Transfer
├── cloud/
│   ├── modal_train.py                # [NEW] Ứng dụng Modal.com chạy train 3x3 & fine-tune 5x3 trên 8–16 physical cores + Volume lưu model/log
│   └── merge_benchmark_shards.py     # [NEW] Gộp các file CSV shard từ GitHub Actions Matrix thành file benchmark chuẩn
├── .github/
│   └── workflows/
│       ├── benchmark_matrix.yml      # [NEW] Workflow chạy song song 20 jobs (80 vCPUs) cho Fixed-Time selection / Benchmark 3x3 / Benchmark 5x3
│       └── fundamental_diagram.yml   # [NEW] Workflow chạy song song quét Fundamental Diagram cho 3x3 & 5x3
├── tests/
│   ├── test_topology_3x3.py          # [NEW] Kiểm thử mạng 3x3 (12 làn, 12 links, RTOR 's', không collision/teleport)
│   ├── test_transfer_32d.py          # [NEW] Kiểm thử nạp trực tiếp trọng số DQN 32D & Q-table từ 3x3 sang 5x3 (Zero-Shot + Fine-Tune)
│   └── test_fundamental_diagram.py   # [NEW] Kiểm thử tính toán k, v, q và kiểm chứng hệ thức q = k * v
└── SETUP.md                          # [NEW] Tài liệu hướng dẫn chi tiết từng lệnh setup & thứ tự chạy từ đầu đến cuối
```

---

## 2. KẾ HOẠCH TRIỂN KHAI CHI TIẾT THEO 6 GIAI ĐOẠN (PHASES)

### Giai đoạn 1: Xây dựng Mạng lưới 3x3 RTOR & Kịch bản Lưu lượng (`traffic_env`)
1. **Mạng lưới 3x3 (`net/build_network.py`):**
   - Bổ sung tham số `--topology {3x3, 5x3, all}`.
   - Hình học 3x3: `N2J0, S2J0, E2J0, W2J0` và `J02N, J02S, J02E, J02W` đều `numLanes="3"`, `length=400m`, `speed="16.67"`, `width="3.2"`.
   - 12 connections (`0..11` theo chiều kim đồng hồ `N → E → S → W`):
     - `N2J0`: `0: R -> J02W_0`, `1: S -> J02S_1`, `2: L -> J02E_2`
     - `E2J0`: `3: R -> J02N_0`, `4: S -> J02W_1`, `5: L -> J02S_2`
     - `S2J0`: `6: R -> J02E_0`, `7: S -> J02N_1`, `8: L -> J02W_2`
     - `W2J0`: `9: R -> J02S_0`, `10: S -> J02E_1`, `11: L -> J02N_2`
   - 2 chương trình đèn 12 links với RTOR `'s'` tại các link rẽ phải `[0, 3, 6, 9]`:
     - `split_4phase`: `NORTH_ALL (G at 0..2)`, `EAST_ALL (G at 3..5)`, `SOUTH_ALL (G at 6..8)`, `WEST_ALL (G at 9..11)`.
     - `symmetric_4phase`: `NS_STRAIGHT (G at 0,1,6,7)`, `NS_LEFT (G at 2,8)`, `EW_STRAIGHT (G at 3,4,9,10)`, `EW_LEFT (G at 5,11)`.
   - Tạo `net/3x3/intersection_3x3.net.xml` và `intersection_3x3.sumocfg` (dùng chung `mixed_vehicles.add.xml` và `--lateral-resolution 0.8`).
2. **Kịch bản lưu lượng 3x3 (`scenarios/generate_scenarios.py`):**
   - Thêm cấu hình `TOPOLOGY_SCENARIOS["3x3"]`:
     - `normal`: 6.000 veh/h (`1.500/hướng`, 50/50 BN-ĐT).
     - `peak`: 11.100 veh/h (`2.775/hướng`, 50/50 BN-ĐT).
     - Tỷ lệ rẽ 3x3: `60% straight / 20% right / 20% left` đồng nhất 4 hướng.
   - Giữ nguyên `TOPOLOGY_SCENARIOS["5x3"]` (`8.000 / 14.800 veh/h`, 60/40 BN-ĐT, N/S `70/15/15`, E/W `15/20/65`).
   - Bổ sung hàm sinh kịch bản quét lưu lượng cho Fundamental Diagram (10 mức tải cho mỗi topology, từ 20% đến 135% tải peak).

### Giai đoạn 2: Không gian quan sát thống nhất 32D & Bộ điều khiển hỗ trợ Transfer (`traffic_env` + `rl_engineer`)
1. **Môi trường `env/sumo_env.py`:**
   - Nhận tham số `topology: str = "5x3"` (hỗ trợ `"3x3"` và `"5x3"`). Tự động nạp đúng `.sumocfg` / `.net.xml` và ánh xạ 12 nhóm hướng di chuyển (`MOVEMENT_LANE_GROUPS[topology]`).
   - Xuất vector quan sát **32D thống nhất**:
     - Với `3x3`: 12 hướng tương ứng 1-1 với 12 làn vào.
     - Với `5x3`: `N_S` = trung bình 3 làn `N2J0_1..3`, `S_S` = trung bình 3 làn `S2J0_1..3`; 10 hướng còn lại 1-1.
   - Thêm bộ thu thập **Fundamental Diagram Telemetry** (tùy chọn `collect_fd_series: bool = False`): mỗi cửa sổ 60s ghi nhận:
     - Mật độ $k_{\text{veh}}$ ($\text{veh/km}$) & $k_{\text{pcu}}$ ($\text{PCU/km}$) trên tổng chiều dài làn vào kiểm soát ($L_{\text{total}} = N_{\text{lanes}} \times 0.4\text{ km}$).
     - Vận tốc trung bình không gian $v$ ($\text{km/h}$): trung bình vận tốc tức thời của toàn bộ phương tiện đang hiện diện trên các làn vào.
     - Lưu lượng $q_{\text{veh}}$ ($\text{veh/h}$) & $q_{\text{pcu}}$ ($\text{PCU/h}$): số xe/PCU đi qua nút giao trong cửa sổ 60s quy đổi ra giờ, đồng thời đối chiếu với $k \cdot v$.
2. **Các bộ điều khiển (`controllers/`):**
   - `BaseTrafficController`: định nghĩa `TOPOLOGY_CONFIGS["3x3"]` và `TOPOLOGY_CONFIGS["5x3"]`, `PHASE_MOVEMENT_INDICES_32D`.
   - `FixedTimeController`: bổ sung preset Webster cho `3x3` (`split` và `symmetric`, `normal` và `peak`) với `min_green >= 15s`, `yellow = 3s`:
     - Với 3x3 đối xứng (60% thẳng / 20% phải RTOR / 20% trái):
       - `split`: 4 pha bằng nhau (`normal: 25/25/25/25s`, `peak: 35/35/35/35s` — cần tính Webster chính xác từ độ bão hòa làn hỗn hợp).
       - `symmetric`: pha thẳng dài gấp ~2–2.5 lần pha rẽ trái (`normal: 35/15/35/15s`, `peak: 45/20/45/20s`).
   - `MaxPressureController`: tự động bind `incoming/outgoing lanes` theo `topology` (`3x3` hoặc `5x3`), giữ nguyên toàn bộ siêu tham số (`hysteresis=4.0`, `min_green=15.0`, `max_red_time=120.0`, `border_sink_exit=True`).
   - `QLearningController`:
     - Chuyển `obs_dim=32`, tính `load_bin` theo **PCU trung bình/làn kiểm soát** (ngưỡng ~12.0 PCU/làn → bất biến giữa 8 làn kiểm soát của 3x3 và 12 làn kiểm soát của 5x3).
     - Thêm `load(path, reset_epsilon=...)` để hỗ trợ cả **Zero-Shot** (`training=False`) và **Fine-Tuning** (`training=True, epsilon=0.30`).
   - `DQNController`:
     - Chuyển `obs_dim=32` mặc định cho `QNetwork(32, 4)`.
     - Thêm `load(path, reset_optimizer=True, finetune_lr=...)` để nạp 100% trọng số từ `dqn_3x3_<mode>.pt` sang 5x3 cho cả **Zero-Shot** và **Fine-Tuning** (`lr=5e-5`, `epsilon_start=0.35`, `warmup_cycles=2`).

### Giai đoạn 3: Pipeline Huấn luyện, Chọn Pha Đèn & Benchmark Đa-Topology (`rl_engineer` + `benchmark_analyst`)
1. **Huấn luyện (`experiments/train_agents.py`):**
   - Thêm CLI flags: `--topology {3x3,5x3}`, `--init-from <path>`, `--finetune` (giảm `lr`, `epsilon_start`, `warmup_cycles`), `--output-dir`.
   - Nới `_build_balanced_cycle_schedule` để mở rộng mượt lên `8–16 workers` trên Modal (không bị kẹp ở `n_normal_workers = 2`).
   - Lưu model tách biệt rõ ràng:
     - Chương 3 (3x3): `models/saved_models/3x3/q_table_<mode>.npz`, `models/saved_models/3x3/dqn_<mode>.pt`.
     - Chương 4 (5x3 Fine-Tuned): `models/saved_models/5x3_finetuned/q_table_<mode>.npz`, `models/saved_models/5x3_finetuned/dqn_<mode>.pt`.
2. **Chọn chế độ đèn bước 1 (`analysis/select_best_signal_mode.py`):**
   - Đọc `results/3x3/fixed_time_mode_selection.csv` (20 lượt Fixed-Time 3x3: `split` vs `symmetric`).
   - Chạy kiểm định thống kê (paired t-test / Wilcoxon, Cohen's d, 95% CI) trên các chỉ số `system_avg_wait_s`, `avg_delay_s`, `throughput_veh_h`, `completion_rate_pct`.
   - Xuất file `results/3x3/best_signal_mode.json` (chứa `best_signal_mode: "split" | "symmetric"`) và báo cáo `results/3x3/signal_mode_selection_report.md`.
3. **Benchmark hỗ trợ sharding cho GitHub Actions Matrix (`experiments/run_benchmark.py`):**
   - Thêm CLI flags: `--topology {3x3,5x3}`, `--signal-mode {split,symmetric,both}`, `--algos ...`, `--scenarios ...`, `--seeds ...`, `--transfer-mode {native,zeroshot,finetuned}`, `--output-csv <path>`.
   - Điều này cho phép GitHub Actions Matrix tách **từng `(algo, scenario, seed)` hoặc `(mode, scenario, seed)`** thành job độc lập chạy đồng thời trên 20 runners (80 vCPUs), sau đó `cloud/merge_benchmark_shards.py` gộp lại thành 1 CSV hoàn chỉnh!

### Giai đoạn 4: Fundamental Diagram ($k - v - q$) (`benchmark_analyst`)
1. **Runner quét lưu lượng (`experiments/run_fundamental_diagram.py`):**
   - Quét 10 mức lưu lượng (từ thấp → quá tải) trên cả **3x3** (`1.500` → `13.500 veh/h`) và **5x3** (`2.000` → `18.000 veh/h`) với `BEST_SIGNAL_MODE` cho cả 4 thuật toán (`Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN`).
   - Ghi dữ liệu từng cửa sổ 60s (bỏ qua 300s warm-up đầu) vào `results/fd/fd_raw_<topology>.csv`: `(topology, algo, demand_veh_h, window_t, k_veh_km, k_pcu_km, v_kmh, q_veh_h, q_pcu_h, avg_wait_s)`.
   - Hỗ trợ `--algo` và `--demand-level` để chạy song song toàn bộ trên GitHub Actions Matrix.
2. **Phân tích & Vẽ biểu đồ (`analysis/fundamental_diagram.py`):**
   - Khớp đường cong Greenshields ($v = v_f(1 - k/k_j),\; q = v_f k(1 - k/k_j)$) và mô hình tam giác/MFD (piecewise free-flow + congested).
   - Trích xuất bảng thông số vật lý dòng giao thông cho từng thuật toán trên 3x3 và 5x3: **$v_f$ (km/h), $k_c$ (PCU/km), $q_{\max}$ (PCU/h & veh/h), $k_j$ (PCU/km), $R^2$**.
   - Xuất bộ hình chất lượng cao (300 DPI) cho Chương 3 & Chương 4:
     - `fig_fd_3x3_kvq.png` (3-panel: $q-k$, $v-k$, $v-q$ so sánh 4 thuật toán trên 3x3).
     - `fig_fd_5x3_kvq.png` (3-panel: $q-k$, $v-k$, $v-q$ so sánh 4 thuật toán trên 5x3).
     - `fig_fd_capacity_shift.png` (so sánh năng lực thông hành cực đại $q_{\max}$ & độ trễ ngưỡng tắc $k_c$ giữa 3x3 và 5x3).

### Giai đoạn 5: Hạ tầng Cloud (Modal.com + GitHub Actions Matrix) & `SETUP.md`
1. **Modal.com (`cloud/modal_train.py`):**
   - Định nghĩa `modal.Image.debian_slim(python_version="3.12").pip_install("eclipse-sumo>=1.21.0", "traci>=1.21.0", "sumolib>=1.21.0", "gymnasium>=0.29.0", "numpy>=1.24.0", "torch>=2.0.0", "pandas>=2.0.0", "scipy>=1.10.0")` và thiết lập `SUMO_HOME` tự động từ `sumo.SUMO_HOME`.
   - Dùng `modal.Volume.from_name("trafficlight-sumo-rl", create_if_missing=True)` để lưu bền vững `models/` và `results/` ngay cả khi bị ngắt mạng.
   - Cấu hình mặc định `cpu=8.0, memory=16384, timeout=14400` (tùy chỉnh được `--cpu 8|16`).
   - Cung cấp các entrypoint rõ ràng:
     - `modal run cloud/modal_train.py --task train-3x3 --signal-mode <BEST_MODE> --agent all --workers 8`
     - `modal run cloud/modal_train.py --task finetune-5x3 --signal-mode <BEST_MODE> --agent all --workers 8`
     - `modal volume get trafficlight-sumo-rl /models ./models` (tải model về repo để commit cho GitHub Actions benchmark).
2. **GitHub Actions Matrix (`.github/workflows/`):**
   - `benchmark_matrix.yml` (`workflow_dispatch`):
     - Input: `experiment` (`step1_3x3_fixed_time` | `step2_3x3_all_algos` | `step3_5x3_transfer_benchmark`), `signal_mode` (`split` | `symmetric`), `sim_time` (`3600`).
     - Matrix tối đa 20 jobs song song trên `ubuntu-latest` (4 vCPUs / 16 GB RAM × 20 = 80 vCPUs miễn phí 100%).
     - Job cuối `merge-and-analyze` gộp CSV, chạy `select_best_signal_mode.py` hoặc `export_tables_and_stats.py`, upload Artifact zip để người dùng tải về máy.
   - `fundamental_diagram.yml` (`workflow_dispatch`):
     - Input: `topology` (`3x3` | `5x3`), `signal_mode` (`split` | `symmetric`).
     - Matrix `4 algos × 5 demand-groups = 20 jobs` song song → chạy xong toàn bộ 40 lượt quét Fundamental Diagram trong **~5–8 phút**, tự vẽ biểu đồ `fig_fd_*.png` và đóng gói Artifact.
3. **Tài liệu `SETUP.md`:**
   - Viết cực kỳ rõ ràng theo dạng Checklist có lệnh copy-paste từng bước:
     - **Phần 1:** Yêu cầu & cài đặt 1 lần (GitHub Public Repo, tạo tài khoản Modal.com, `pip install modal`, `modal setup`, kiểm tra `modal profile current`).
     - **Phần 2:** Sơ đồ luồng thực thi & **Bảng thứ tự chạy chuẩn (Bước 1 → Bước 7)**:
       1. *Bước 1 (GitHub Actions):* Chạy `step1_3x3_fixed_time` → tải artifact & đọc `best_signal_mode.json` để chốt `split` hay `symmetric`.
       2. *Bước 2 (Modal.com):* Train `Q-Learning` & `DQN` trên `3x3` với `BEST_SIGNAL_MODE` → tải model `models/saved_models/3x3/*` về máy và `git push`.
       3. *Bước 3 (GitHub Actions):* Chạy `step2_3x3_all_algos` → hoàn tất toàn bộ số liệu Benchmark Chương 3 (`3x3 RTOR`).
       4. *Bước 4 (Modal.com):* Fine-tune `Q-Learning` & `DQN` trên `5x3` khởi tạo từ trọng số `3x3` → tải `models/saved_models/5x3_finetuned/*` về máy và `git push`.
       5. *Bước 5 (GitHub Actions):* Chạy `step3_5x3_transfer_benchmark` (so sánh `Fixed-Time`, `Max-Pressure`, `Q-Learning Zero-Shot`, `Q-Learning Fine-Tuned`, `DQN Zero-Shot`, `DQN Fine-Tuned`) → hoàn tất số liệu Chương 4 (`5x3 RTOR`).
       6. *Bước 6 (GitHub Actions):* Chạy `fundamental_diagram.yml` cho `3x3` và `5x3` → lấy toàn bộ CSV & biểu đồ $(k-v-q)$.
       7. *Bước 7 (Local):* Chạy `analysis/export_tables_and_stats.py` & `analysis/visualize.py` để tổng hợp bảng LaTeX và hình vẽ cuối cùng.
     - **Phần 3:** Hướng dẫn theo dõi chi phí Modal ($30/tháng), xử lý lỗi thường gặp (`SUMO_HOME`, `libsumo`, git LFS/dung lượng model, timeout).

### Giai đoạn 6: Kiểm thử tự động & Cổng chất lượng (`qa_engineer` + `teamlead`)
- Cập nhật các test hiện có (`tests/test_sumo_env.py`, `tests/test_controllers.py`, `tests/test_benchmark_metrics.py`) sang không gian `32D` thống nhất và thêm:
  - `tests/test_topology_3x3.py`: xác minh mạng 3x3 (12 làn, 12 links, RTOR `'s'`, 0 collision, 0 teleport).
  - `tests/test_transfer_32d.py`: xác minh nạp trọng số `3x3 -> 5x3` cho cả `QLearningController` và `DQNController`, xác minh tính tất định theo seed.
  - `tests/test_fundamental_diagram.py`: xác minh công thức tính $(k, v, q)$ và kiểm tra đồng bộ dữ liệu cửa sổ 60s.
- Chạy `pytest -v` và kiểm tra dry-run cục bộ (`--sim-time 300`) cho cả 3x3, 5x3 transfer và Fundamental Diagram trước khi bàn giao để đảm bảo khi đẩy lên Modal / GitHub Actions không lỗi cú pháp hay thiếu dependency.

---

## 3. LƯU Ý VỀ LATEX (CHƯƠNG 3 & CHƯƠNG 4)
- **Ở lượt thực thi kế tiếp (Code + Cloud + `SETUP.md`):** Chưa ghi số liệu giả vào `latex/Chuong/3_*.tex` và `latex/Chuong/4_*.tex`.
- **Sau khi bạn tự chạy xong Bước 1 → Bước 7 theo `SETUP.md`** và có đầy đủ số liệu thật trong `results/`, ta sẽ cập nhật `latex/Chuong/` theo đúng quy chuẩn `research_writer` (`humanizer` + `viet-ai-detector`) với 100% số liệu thực chứng.

---

## 4. TIÊU CHÍ HOÀN THÀNH (DEFINITION OF DONE CHO LƯỢT THỰC THI)
- [ ] `python net/build_network.py --topology all` tạo thành công cả `3x3` và `5x3`.
- [ ] `python scenarios/generate_scenarios.py --topology all` sinh đầy đủ kịch bản `normal` & `peak` cho cả `3x3` và `5x3`.
- [ ] `SumoIntersectionEnv(topology="3x3")` và `SumoIntersectionEnv(topology="5x3")` cùng trả về `obs.shape == (32,)`.
- [ ] `DQNController` và `QLearningController` train trên `3x3` lưu file và nạp trực tiếp không lỗi sang `5x3` (cả Zero-Shot và Fine-Tune).
- [ ] Dry-run cục bộ thành công cho `run_benchmark.py`, `train_agents.py`, `run_fundamental_diagram.py`, `select_best_signal_mode.py`, `fundamental_diagram.py`.
- [ ] `cloud/modal_train.py`, `.github/workflows/benchmark_matrix.yml`, `.github/workflows/fundamental_diagram.yml` hợp lệ cú pháp YAML/Python.
- [ ] `SETUP.md` đầy đủ, rõ ràng từng lệnh và thứ tự thực thi.
- [ ] Toàn bộ bộ test `pytest -v` PASS 100%.
