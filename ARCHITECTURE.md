# ARCHITECTURE.md — Bản Đồ Dự Án (`TrafficLight-SUMO-RL`)

> **Mục đích:** Bản đồ điều hướng ngắn gọn giúp agent nắm toàn bộ cấu trúc, luồng dữ liệu, ranh giới phân hệ và vị trí file cốt lõi ngay đầu phiên mà **không cần quét/đọc từng file**.
> **Nguyên tắc tin cậy:** File này là bản đồ chỉ đường (Map); khi có xung đột giữa tài liệu và mã nguồn/test, **luôn tin mã nguồn, test và kết quả thực thi thực tế**.
> **Global Skills:** Tra cứu kỹ năng toàn cục theo danh mục tại `.agents/SKILLS_CATALOG.md` (đường dẫn gốc thực tế trên máy: `C:/Users/Admin/.gemini/skills/<skill-name>/SKILL.md`).

---

## 1. Tổng Quan & Hai Phân Hệ Độc Lập

Kho mã nguồn (nhánh `turn-3`) gồm **2 phân hệ tách biệt hoàn toàn**:

1. **Đồ án chính — Điều khiển tín hiệu giao thông hỗn hợp RTOR (`3x3` → `5x3`, `36D`)**:
   - Mô phỏng ngã tư đô thị Việt Nam trên **Eclipse SUMO 1.21+** với độ rộng làn **`3.75 m`**, mô hình **Sublane `SL2015`** (`--lateral-resolution 0.75`, 5 dải/làn; cho phép tới 3 xe máy hoặc 1 ô tô + 1 xe máy song song), đội xe 3 nhóm chuẩn **70% xe máy** (`0.25 PCU`) / **25% ô tô** (`1.0 PCU`) / **5% xe buýt** (`2.0 PCU`) với **biến thiên ±5 điểm phần trăm** theo từng kịch bản/seed (`bus >= 1%`, tổng = `100%`), rẽ phải khi đèn đỏ (**RTOR** trạng thái `'s'`).
   - Pipeline 2 giai đoạn dùng chung **không gian quan sát bất biến hình học `36D`** (`32D` hướng chuyển động/pha/đội xe/thời gian + `4D` tồn đọng biên theo 4 nhánh `N/S/E/W`):
     - **Mạng gốc đối xứng `3x3`** (`12` làn vào/ra, 50/50 BN–ĐT, hướng đi `60/20/20`, `normal = 6.000` & `peak = 7.500 veh/h`): Bước 1 chọn chế độ pha đèn trên `Fixed-Time` → **`BEST_SIGNAL_MODE = symmetric` (`symmetric_4phase`)**; Bước 2 huấn luyện & benchmark 4 thuật toán (`Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN`).
     - **Mạng chuyển giao bất đối xứng `5x3`** (`16` làn vào/ra, 60/40 BN–ĐT, hướng đi N/S `60/20/20` & E/W `20/20/60`, `normal = 8.000` & `peak = 11.500 veh/h`): đánh giá 6 cấu hình (gồm **Zero-Shot** và **Fine-Tuned Transfer** nạp thẳng trọng số `36D` từ `3x3`), kèm phân tích **Fundamental Diagram (`k - v - q`)** và khóa luận LaTeX (`latex/DoAn.pdf`).
2. **Phần mở rộng cách ly — Mạng lưới 5 nút giao 4 tầng 3D quanh Ngã tư Vọng (`extension_ngatuvong/`)**:
   - Mô hình kỹ thuật 1:1 từ OpenStreetMap (`~2,6 × 3,4 km`) + ảnh vệ tinh Esri zoom 17 + **4 tầng cao độ** (`-6m` Hầm chui Kim Liên & Hầm chui Kim Đồng VĐ2.5, `0m` mặt đất & đường sắt Bắc–Nam `4,83 km`, `+6m` cầu vượt Ngã tư Vọng, `+14m` Vành đai 2 trên cao) kết nối **5 nút giao**: Ngã tư Vọng (tâm), Trường Chinh–Lê Trọng Tấn–Tôn Thất Tùng (Tây), Đại La–Trần Đại Nghĩa (Đông), Kim Liên (Bắc), Kim Đồng–Giải Phóng (Nam) + **trình xem WebGL 3D offline (Three.js)** tại `extension_ngatuvong/viewer3d/`.
   - **Quy tắc cách ly bắt buộc:** Mọi thay đổi của phần mở rộng chỉ nằm trong `extension_ngatuvong/`, **tuyệt đối không chạm** vào các thư mục của Đồ án chính.

---

## 2. Sơ Đồ Kiến Trúc & Luồng Dữ Liệu (Đồ Án Chính)

```text
net/build_network.py ──► net/{3x3,5x3}/*.net.xml + mixed_vehicles.add.xml
scenarios/generate_scenarios.py ──► scenarios/{3x3,5x3}/scenario_{normal,peak}.rou.xml (+ seed_variants/)
                                              │
                                              ▼
                                 env/sumo_env.py (SumoIntersectionEnv)
                          [TraCI / libsumo | SL2015 | obs_dim=36 | action_dim=4]
                                              │
                       ┌──────────────────────┴──────────────────────┐
                       ▼                                             ▼
            controllers/ (36D)                             experiments/
    base_controller.py (Topology Registry)         train_agents.py (RL train/finetune)
    fixed_time.py | max_pressure.py                run_benchmark.py (40 + 60 runs)
    q_learning.py | dqn.py                         run_fundamental_diagram.py (k-v-q)
                       │                                             │
                       ▼                                             ▼
          models/saved_models/                         cloud/merge_benchmark_shards.py
          ├── 3x3/                                                   │
          └── 5x3_finetuned/                                         ▼
                                                     results/{3x3, 5x3_transfer, fd}/
                                                                     │
                                                                     ▼
                                          analysis/ (stats, LaTeX tables, 8 figs/topo, FD)
                                                                     │
                                                                     ▼
                                             latex/Hinhve/ ──► latex/DoAn.tex ──► DoAn.pdf
```

---

## 3. Bản Đồ Thư Mục & Chức Năng Từng Bộ Phận

### A. Lõi Mô Phỏng, Điều Khiển & Thực Nghiệm (Đồ Án Chính)
| Đường dẫn | Vai trò & File cốt lõi |
| :--- | :--- |
| `env/` | `sumo_env.py` (`SumoIntersectionEnv`): Gymnasium wrapper qua TraCI/libsumo cho cả `3x3` & `5x3`, tạo vector `obs` 36D, áp `min_green=15s`, `yellow=3s`, thưởng Semi-MDP đồng bộ `avg_pending`, thu thập telemetry (waiting, delay, queue, PCU, CO2/fuel, FD `k-v-q`). |
| `controllers/` | `base_controller.py` (giao diện chuẩn + `TOPOLOGY_CONFIGS` & ánh xạ 12 hướng + 4 nhánh biên → 36D); `fixed_time.py` (preset Webster 3x3/5x3); `max_pressure.py` (áp suất theo topology); `q_learning.py` (864 trạng thái, hỗ trợ `load_pretrained`); `dqn.py` (`QNetwork(36,4)` Dueling/Double DQN `128×128 LayerNorm+SiLU`, `AdamW` + `ReplayBuffer` + `load_pretrained`). |
| `net/` | `build_network.py` (sinh mạng `--topology 3x3\|5x3\|all`); `mixed_vehicles.add.xml` (đội xe 3 nhóm); `gui-settings.xml`; `3x3/` & `5x3/` (tệp `.nod/.edg/.con/.tll/.net.xml` và `.sumocfg`). |
| `scenarios/` | `generate_scenarios.py` (sinh kịch bản 3.600s + quét lưu lượng FD); `3x3/` & `5x3/` (`scenario_normal/peak.rou.xml` + `5x3/seed_variants/` cho seeds `101, 202, 303, 404`). |
| `experiments/` | `train_agents.py` (huấn luyện song song `3x3` và fine-tune `5x3` bằng `--init-from`, `EarlyStoppingMonitor`, `BalancedReplayBuffer` 60.000 mẫu, cache baseline có kiểm tra SHA-256 fingerprint); `run_benchmark.py` (chạy đơn lẻ/sharded cho Step 1–3); `run_fundamental_diagram.py` (quét đa mức tải trích xuất `k-v-q`). |
| `models/saved_models/` | Trọng số đã khóa chuẩn `36D`: `3x3/{dqn_symmetric.pt, q_learning_symmetric.npz}` và `5x3_finetuned/{dqn_symmetric.pt, q_learning_symmetric.npz}`. |
| `analysis/` | `select_best_signal_mode.py` (chọn `BEST_SIGNAL_MODE` từ Step 1); `export_tables_and_stats.py` (ANOVA, t-test, Wilcoxon, Cohen's d, bảng `.md`/`.tex`); `visualize.py` (vẽ `fig1..fig8` 300 DPI & đồng bộ sang `latex/Hinhve/`); `fundamental_diagram.py` (khớp Greenshields & Triangular MFD, vẽ `fig_fd_*.png`). |
| `results/` | Dữ liệu & biểu đồ đầu ra: `3x3/` (40 lượt benchmark, `best_signal_mode.json`, `training_log*.csv`, `figures/`), `5x3_finetuned/` (log fine-tune), `5x3_transfer/` (60 lượt benchmark, `figures/`), `fd/` (`fd_raw_*.csv`, `fd_parameters_summary.csv`), `figures/` (3 ảnh FD). |
| `scripts/` | `run_gui.py` (chạy demo trực quan SUMO-GUI 1 chạm); `verify_reproducibility.py` (kiểm định đầu-cuối artifacts, checkpoint 36D & vòng lặp mô phỏng); `quality_gate_eval.py` & `print_quality_report.py` (đánh giá chất lượng văn bản các chương LaTeX). |
| `tests/` | 7 bộ `pytest` (99 tests): `test_phase1.py` (5x3), `test_topology_3x3.py` (3x3), `test_sumo_env.py` (Gym env & reward), `test_controllers.py` (4 thuật toán + 36D/cache regression), `test_transfer_32d.py` (zero-shot & fine-tune 36D), `test_benchmark_metrics.py` (metrics & CSV integrity), `test_fundamental_diagram.py` (Edie identity & MFD). |

### B. Hạ Tầng Cloud, Khóa Luận & Tham Khảo
| Đường dẫn | Vai trò |
| :--- | :--- |
| `.github/workflows/` | 3 workflow `workflow_dispatch` miễn phí trên GitHub Actions: `train_agents.yml` (train 3x3 / finetune 5x3), `benchmark_matrix.yml` (matrix 20 shards song song), `fundamental_diagram.yml` (quét FD). |
| `cloud/` | `merge_benchmark_shards.py` (gộp các file CSV shard từ GitHub Actions Matrix). |
| `.devcontainer/` | `devcontainer.json` (cấu hình GitHub Codespaces Python 3.12 + SUMO/libsumo). |
| `latex/` | Báo cáo khóa luận: `DoAn.tex` (tệp chính nạp qua `\subfile`), `DoAn.pdf`, `Bia.tex`, `Danh_sach_tai_lieu_tham_khao.bib`, `Chuong/` (`0_1..0_6`, `1_Gioi_thieu` → `6_Ket_luan`, `Phu_luc_A/B`), `Hinhve/` (19 ảnh PNG đồng bộ từ `results/`). |
| `plan/` | `master_3x3_to_5x3_transfer_plan.md` (bản thiết kế kiến trúc gốc 3x3 → 5x3). |
| `.agents/` | `SKILLS_CATALOG.md` (chỉ mục 340+ Global Skills phân theo 10 nhóm). |
| `.messages/` | `TEAM_ROSTER.md`, `PROTOCOL.md` và ~109 biên bản trao đổi lịch sử giữa các vai trò (chỉ đọc khi cần truy cứu lịch sử quyết định). |
| `ref/` | `github-ref.md` (danh sách repo chuẩn tham chiếu), `intersection.gaml` (mô hình GAMA cũ), `paper/` (~288 bài báo/tổng quan Markdown & PDF — **tránh quét toàn bộ thư mục này**). |
| File gốc | `README.md` (tổng quan & bảng kết quả chính), `SETUP.md` (hướng dẫn chạy 7 bước trên Cloud), `requirements.txt`, `conftest.py` (gắn root vào `sys.path`), `.gitignore`. |

### C. Phân Hệ Mở Rộng Độc Lập (`extension_ngatuvong/` — Mạng 5 Nút Giao 4 Tầng 3D)
| Thành phần | Chức năng |
| :--- | :--- |
| `build_ngatuvong_network.py` | Tải/lọc OSM 5 nút qua Overpass (`data/`), dựng cao độ 4 tầng (`-6m / 0m / +6m / +14m`), `4.774` tòa nhà & `101` trụ cầu (`net/ngatuvong_3d.net.xml`, `ngatuvong_landscape.poly.xml`). |
| `fetch_satellite_tiles.py` | Tải `130` mảnh ảnh vệ tinh Esri zoom 17 (`2,87 × 3,67 km`) vào `bg/` (sai số chiếu UTM 48N: `1.1 cm`). |
| `generate_traffic.py` | Sinh & kiểm định `52` luồng xe 4 tầng qua `duarouter` + tàu hỏa Bắc–Nam `4,83 km` + warm-start `t=100s` (`scenarios/`). |
| `run_ngatuvong_gui.py` | Sinh preset 2D/3D OSG (`gui_*.xml`), chạy SUMO-GUI hoặc kiểm định headless (`ngatuvong_3d.sumocfg`). |
| `export_viewer_data.py` & `run_viewer3d.py` | Xuất `viewer3d/data/{scene_static,traffic_replay}.json` và mở server cục bộ cho trình xem 3D Three.js (`viewer3d/`, phím `1–7` chuyển 5 nút giao, phím `X` xuyên hầm `-6m`). |
| `extension_ngatuvong/README.md` | Tài liệu đầy đủ 5 nút giao, thông số công khai, giả định kỹ thuật & kết quả kiểm định. |

---

## 4. Hợp Đồng Kỹ Thuật Cốt Lõi (Contracts & Invariants)

- **Không gian quan sát thống nhất `36D`** (định nghĩa chuẩn tại `controllers/base_controller.py` & thực thi tại `env/sumo_env.py`):
  - `obs[0:12]`: hàng đợi dừng quy đổi PCU TB/làn của 12 hướng (`N_R, N_S, N_L, S_R, S_S, S_L, E_R, E_S, E_L, W_R, W_S, W_L`), chuẩn hóa phi tuyến `q / (q + 20.0)`.
  - `obs[12:24]`: tổng mật độ PCU (dừng + chạy) TB/làn của 12 hướng, chuẩn hóa phi tuyến `d / (d + 30.0)`.
  - `obs[24:28]`: one-hot pha xanh hiện tại (`action_dim = 4`).
  - `obs[28:31]`: tỷ lệ 3 nhóm xe `[motorcycle, car, bus]`.
  - `obs[31]`: thời gian đã duy trì pha hiện tại `min(t / 120.0, 1.0)`.
  - `obs[32:36]`: lượng xe tồn đọng ngoài biên theo 4 nhánh `[pending_N, pending_S, pending_E, pending_W]`, chuẩn hóa phi tuyến `p / (p + 120.0)`.
- **Tham số điều khiển chuẩn:** `delta_time = 5s`, `min_green_time = 15s`, `yellow_time = 3s`, `sim_max_time = 3600s`.
- **Chế độ đèn & Seeds chuẩn:** `BEST_SIGNAL_MODE = "symmetric"` (`symmetric_4phase`); bộ 5 seeds benchmark = `[42, 101, 202, 303, 404]` (`train_agents.py` có hàm `assert_no_test_seed_leakage` chống rò rỉ seed kiểm thử).
- **Chỉ số an toàn bắt buộc (Đồ án chính):** `collisions == 0`, `teleports == 0`, không có `NaN` trong các file kết quả `results/`.

---

## 5. Bảng Tra Cứu Nhanh ("Cần Làm X → Mở Y")

| Nhu cầu | File / Thư mục cần mở | Kiểm chứng bằng |
| :--- | :--- | :--- |
| Đổi hình học làn, đèn tín hiệu hoặc RTOR | `net/build_network.py`, `controllers/base_controller.py` | `pytest tests/test_phase1.py tests/test_topology_3x3.py` |
| Đổi logic môi trường Gym, obs 36D, reward, telemetry | `env/sumo_env.py` | `pytest tests/test_sumo_env.py` |
| Sửa thuật toán Fixed-Time / Max-Pressure / Q-Learning / DQN | `controllers/{fixed_time,max_pressure,q_learning,dqn}.py` | `pytest tests/test_controllers.py tests/test_transfer_32d.py` |
| Huấn luyện / fine-tune RL hoặc chạy benchmark cục bộ | `experiments/train_agents.py`, `experiments/run_benchmark.py` | `pytest tests/test_benchmark_metrics.py` |
| Chạy thực nghiệm song song trên GitHub Actions / Codespaces | `SETUP.md`, `.github/workflows/*.yml`, `cloud/merge_benchmark_shards.py` | Artifact CSV + `merge_benchmark_shards.py` |
| Phân tích thống kê, xuất bảng LaTeX hoặc vẽ biểu đồ | `analysis/{export_tables_and_stats,visualize,fundamental_diagram}.py` | `scripts/verify_reproducibility.py` |
| Chỉnh sửa báo cáo khóa luận LaTeX | `latex/DoAn.tex`, `latex/Chuong/*.tex`, `latex/*.bib` | `scripts/quality_gate_eval.py` + biên dịch PDF |
| Xem mô phỏng trực quan ngã tư `3x3`/`5x3` | `scripts/run_gui.py` | Chạy với `--no-gui --steps 120` |
| Làm việc với Ngã tư Vọng 3D / WebGL viewer | `extension_ngatuvong/README.md` và các script trong `extension_ngatuvong/` | `python extension_ngatuvong/run_ngatuvong_gui.py --headless --end 300` |

---

## 6. Lệnh Hay Dùng (Chạy Từ Thư Mục Gốc)

```powershell
# Kiểm thử & kiểm định nhanh
pytest -v                                                    # Chạy toàn bộ 99 tests
python scripts/verify_reproducibility.py                     # Kiểm định đầu-cuối artifacts & checkpoint 36D

# Tái dựng mạng & kịch bản (khi sửa net/ hoặc scenarios/)
python net/build_network.py --topology all
python scenarios/generate_scenarios.py --topology all

# Xuất bảng thống kê & vẽ lại biểu đồ (tự đồng bộ sang latex/Hinhve/)
python analysis/export_tables_and_stats.py --topology 3x3
python analysis/export_tables_and_stats.py --topology 5x3_transfer
python analysis/visualize.py --topology 3x3
python analysis/visualize.py --topology 5x3_transfer

# Xem trực quan (Đồ án chính vs Ngã tư Vọng 3D)
python scripts/run_gui.py --topology 5x3 --algorithm dqn --signal-mode symmetric --scenario peak --steps 720
python extension_ngatuvong/run_viewer3d.py                   # Mở WebGL 3D Viewer (Three.js offline)
python extension_ngatuvong/run_ngatuvong_gui.py --mode 2d    # Mở SUMO-GUI 2D phủ ảnh vệ tinh
```

---

## 7. Lưu Ý Bẫy & Độ Lệch Tài Liệu (Known Drift / Quirks)

1. **Tên file test cũ `test_transfer_32d.py`**: Giữ tên tệp lịch sử `tests/test_transfer_32d.py` để tránh đứt liên kết CI, nhưng **mã chạy thực tế và mọi checkpoint hiện tại đều là `36D`** (`12` làn cho `3x3`, `16` làn cho `5x3`).
2. **`cloud/modal_train.py` không tồn tại**: `plan/master_3x3_to_5x3_transfer_plan.md` từng dự kiến dùng Modal.com, nhưng triển khai thực tế đã chuyển hẳn sang **GitHub Actions** (`.github/workflows/train_agents.yml`) và **GitHub Codespaces** (`.devcontainer/devcontainer.json`, xem `SETUP.md`).
3. **`README.md` gốc chưa liệt kê `extension_ngatuvong/`**: Phân hệ Ngã tư Vọng 3D được thêm ở commit `01babe1` và có tài liệu riêng tại `extension_ngatuvong/README.md`.
4. **Đường dẫn Global Skills trong `.messages/TEAM_ROSTER.md` bị cũ**: `TEAM_ROSTER.md` ghi `C:/Users/Admin/.agents/skills/...`, nhưng vị trí thực tế của Global Skills trên máy (khớp `.agents/SKILLS_CATALOG.md`) là `C:/Users/Admin/.gemini/skills/<skill-name>/SKILL.md`.
5. **Bản sao lưu metric cũ**: `latex/DoAn.tex` đang nạp cả `Chuong/Phu_luc_A` và `Chuong/Phu_luc_B`; `latex/backup_removed_metrics_chapter4.tex` là bản sao lưu metric đã lược bỏ, không được nạp vào `DoAn.tex`.
6. **Thư mục nặng không nên đọc hàng loạt**: `ref/paper/` (288 bài báo), `.messages/` (111 file log), `extension_ngatuvong/bg/` (130 ảnh vệ tinh), `extension_ngatuvong/viewer3d/data/traffic_replay.json` (~2.7 MB) — chỉ đọc đích danh khi tác vụ thực sự yêu cầu.

---

## 8. Quy Ước Duy Trì Bản Đồ

- Khi thêm/xóa thư mục, đổi hợp đồng `obs`/`action`, thay đổi pipeline thực nghiệm hoặc thêm workflow mới: **cập nhật `ARCHITECTURE.md` trong cùng lần sửa**.
- Giữ độ dài gọn (~150–220 dòng); không chép bảng số liệu chi tiết từ `README.md` hay hướng dẫn 7 bước từ `SETUP.md` sang đây — chỉ gắn liên kết tới nguồn chuẩn.
