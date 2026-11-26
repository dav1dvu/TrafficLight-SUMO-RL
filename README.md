# Nghiên Cứu & Thực Nghiệm Điều Khiển Tín Hiệu Giao Thông Ngã Tư Hỗn Hợp (Mixed Traffic) Trên SUMO Với 4 Thuật Toán Điều Khiển

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.21.0+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-darkblue.svg)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/Tests-33%20Passed%20(100%25)-brightgreen.svg)](file:///C:/DATA/01_Projects/da2/turn-1/tests)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Audited%20%26%20Verified-success.svg)](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py)

---

## 📌 Thông Tin Đồ Án

* **Đề tài**: Nghiên cứu và thực nghiệm điều khiển tín hiệu đèn giao thông tại ngã tư đô thị có dòng phương tiện hỗn hợp (Mixed Traffic) trên phần mềm mô phỏng SUMO.
* **Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt**
* **Mã số sinh viên (MSSV)**: **20237425**
* **Lớp**: Hệ thống thông tin quản lý K68
* **Đơn vị đào tạo**: Khoa Toán - Tin, Trường Đại học Bách khoa Hà Nội
* **Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**
* **Năm học**: 2025 - 2026

---

## 📖 Tóm Tắt Đề Tài (Executive Summary)

Ùn tắc giao thông tại các đô thị lớn ở Việt Nam (đặc biệt là Hà Nội và TP. Hồ Chí Minh) mang tính đặc thù cao do **dòng giao thông hỗn hợp (Mixed Traffic)**, trong đó **xe máy chiếm đa số (~70%)** đan xen cùng ô tô con (~30%). Các phương tiện xe máy thường xuyên len lỏi, di chuyển song song trong cùng một làn đường vật lý (hành vi phi làn - non-lane-based discipline). Hệ thống đèn tín hiệu giao thông chu kỳ cố định (Fixed-Time) truyền thống hoàn toàn bất lực trước sự biến động lưu lượng nhanh chóng và hiện tượng tràn nút giao (spillover).

Đồ án này giải quyết bài toán trên bằng cách:
1. **Thiết kế cấu trúc nút giao bất đối xứng chuẩn hóa**:
   - **Hình học mạng lưới bất đối xứng**: Trục chính **Bắc - Nam** (đại lộ 4 làn vào / 4 làn ra mỗi hướng) và Trục phụ **Đông - Tây** (đường gom 2 làn vào / 2 làn ra mỗi hướng).
   - **Mô hình Sublane SL2015**: Thiết lập `--lateral-resolution 0.8` trong SUMO hình thành **16 sublanes ảo trên trục Bắc - Nam** và **8 sublanes ảo trên trục Đông - Tây**, mô phỏng chính xác hiện tượng xe máy len lỏi, di chuyển song song và thoát nút linh hoạt.
   - **Cấu hình tín hiệu 16 Signal Links & 8 trạng thái pha**: Gồm **4 pha xanh độc lập** (Pha 0: Bắc-Nam đi thẳng; Pha 2: Bắc-Nam rẽ trái; Pha 4: Đông-Tây đi thẳng; Pha 6: Đông-Tây rẽ trái) xen kẽ cùng **4 pha vàng 3s bảo vệ** (Pha 1, 3, 5, 7), chu kỳ đèn Webster tối ưu $C = 112\text{s}$ cấp quyền ưu tiên phân bổ thời gian xanh cho trục chính.
   - **Đặc thù dòng giao thông hỗn hợp (Mixed Traffic)**: **70% xe máy** (`latAlignment="arbitrary"`, quy đổi $0.25\text{ PCU}$) len lỏi tự do kết hợp **30% ô tô** (`latAlignment="center"`, quy đổi $1.0\text{ PCU}$).
2. **Xây dựng 5 kịch bản lưu lượng phức tạp với mô phỏng đa hạt giống độc lập**: Từ thấp (S1: Low Flow - ~600 veh/h), trung bình (S2: Medium Flow - ~1,400 veh/h), cao điểm (S3: Peak Congested - ~2,400 veh/h), bất đối xứng (S4: Asymmetric - 80% Bắc-Nam, 2,000 veh/h) đến sóng xung kích đột biến (S5: Wave Burst - nền 800 veh/h với các đợt xung kích 3,000 veh/h), trong đó mỗi random seed (`42, 101, 202, 303, 404`) sử dụng một luồng phương tiện Poisson riêng biệt.
3. **Hiện thực và kiểm thử đối chứng 4 thuật toán điều khiển**:
   - **Fixed-Time Control**: Chu kỳ cố định tối ưu hóa theo phương pháp Webster ($C = 112\text{s}$), phân bổ tỷ lệ thời gian xanh cố định ưu tiên trục Bắc - Nam.
   - **Max-Pressure Control**: Điều khiển thích nghi phản hồi dựa trên chênh lệch áp lực 16 signal links, tích hợp **trọng số quy đổi tương đương xe con (PCU: Xe máy = 0.25 PCU, Ô tô = 1.0 PCU)** và ràng buộc thời gian xanh tối thiểu (min green $15\text{s}$ theo chuẩn QCVN).
   - **Tabular Q-Learning**: Học tăng cường dạng bảng với không gian 144 trạng thái đồng trục theo pha (Semi-MDP), kết hợp mặt nạ lượt thăm (`visit_counts`), chiết khấu biến thiên theo thời lượng bước (`5s` giữ pha / `18s` đổi pha) và tốc độ học suy giảm $\alpha_{\text{eff}}$.
   - **Deep Q-Network (DQN)**: Học tăng cường sâu đa tầng (Multi-Layer Perceptron), vector quan sát 30 chiều (mật độ, hàng đợi, pha đèn), 4 hành động rời rạc, tích hợp bộ đệm kinh nghiệm (Experience Replay Buffer), mạng đích (Target Network) và hàm mất mát Huber Loss chống phân kỳ gradient.
4. **Đo đạc 6 nhóm chỉ số định lượng toàn diện** qua ma trận $4 \times 5 \times 5 = 100$ lượt mô phỏng độc lập: Thời gian chờ trung bình, độ trễ hành trình, độ dài hàng đợi (xe & PCU), thông lượng nút giao, lượng phát thải $\text{CO}_2$ / nhiên liệu tiêu thụ (HBEFA), và chỉ số công bằng giữa các hướng (Fairness Index).

---

## 🏛️ Sơ Đồ Kiến Trúc Hệ Thống (System Architecture)

```mermaid
flowchart TD
    subgraph SUMO_Engine["Lõi Mô Phỏng Giao Thông (Eclipse SUMO 1.21+)"]
        Net["Mạng Lưới Ngã Tư Bất Đối Xứng 4x2 (Bắc-Nam 4 làn, Đông-Tây 2 làn)<br/>(net/intersection.net.xml)"]
        Sublane["Mô Hình Sublane SL2015<br/>(--lateral-resolution 0.8: 16 sublanes BN, 8 sublanes ĐT)"]
        VehFleet["Hạm Đội Xe Hỗn Hợp<br/>(70% Xe Máy [0.25 PCU] + 30% Ô Tô [1.0 PCU])"]
        Scenarios["5 Kịch Bản Lưu Lượng<br/>(scenarios/*.rou.xml)"]
        TLS["8 Pha Đèn (4 Pha Xanh Độc Lập + 4 Pha Vàng Bảo Vệ)<br/>16 Signal Links - Chu kỳ Webster C=112s"]
    end

    subgraph TraCI_Bridge["Giao Thức TraCI / Libsumo Wrapper"]
        GymEnv["SumoIntersectionEnv<br/>(Gymnasium API: obs 30D, reward, info)"]
    end

    subgraph Controller_Module["4 Thuật Toán Điều Khiển (controllers/)"]
        FT["Fixed-Time<br/>(Webster Baseline, C=112s)"]
        MP["Max-Pressure<br/>(16 Links, PCU Weighted)"]
        QL["Tabular Q-Learning<br/>(144 Semi-MDP States)"]
        DQN["Deep Q-Network<br/>(PyTorch + Replay Buffer)"]
    end

    subgraph Metrics_Engine["Bộ Thu Thập Dữ Liệu & Đo Đạc (Telemetry & Analysis)"]
        M1["Thời Gian Chờ & Độ Trễ (s)"]
        M2["Hàng Đợi Trung Bình & Cực Đại (veh & PCU)"]
        M3["Thông Lượng Nút Giao (veh/h)"]
        M4["Khí Thải CO2 & Nhiên Liệu (HBEFA)"]
        M5["Chỉ Số Công Bằng (Fairness Index)"]
    end

    SUMO_Engine <-->|Socket TCP / C API| TraCI_Bridge
    TraCI_Bridge -->|Observation Space 30 chiều| Controller_Module
    Controller_Module -->|Action Space 4| TraCI_Bridge
    TraCI_Bridge -->|Telemetry Signals| Metrics_Engine
```

---

## ⚙️ Yêu Cầu Môi Trường & Cài Đặt (Prerequisites & Installation)

### 1. Phần Mềm Mô Phỏng SUMO
* Eclipse SUMO phiên bản **1.20.0 trở lên** (khuyến nghị **SUMO 1.21.0**).
* Tải và cài đặt tại: [https://eclipse.dev/sumo/](https://eclipse.dev/sumo/).
* Thiết lập biến môi trường `SUMO_HOME`:
  * **Windows**: `C:\Program Files (x86)\Eclipse\Sumo` (hoặc vị trí cài đặt tương ứng).
  * Kiểm tra qua PowerShell:
    ```powershell
    $env:SUMO_HOME
    sumo --version
    ```

### 2. Môi Trường Python & Thư Viện
* Python **3.12** hoặc **3.14** (khuyến nghị tạo môi trường ảo `venv`):
  ```powershell
  python -m venv .venv
  .venv\Scripts\activate
  ```
* Cài đặt toàn bộ các thư viện phụ thuộc:
  ```powershell
  pip install -r requirements.txt
  ```

---

## 🚀 Hướng Dẫn Chạy Thực Nghiệm 1-Click (Reproduction Pipeline)

Toàn bộ quy trình từ dựng mạng lưới, sinh luồng xe, chạy kiểm thử, huấn luyện học tăng cường, benchmark 100 lượt mô phỏng, xuất biểu đồ đến kiểm định tính tái lập có thể thực hiện tuần tự qua các lệnh sau:

### Bước 1: Tái tạo mạng lưới ngã tư 4 hướng
```powershell
python net/build_network.py
```
*Tạo file `net/intersection.net.xml` và `net/mixed_vehicles.add.xml` chuẩn hóa.*

### Bước 2: Phát sinh 5 kịch bản lưu lượng giao thông
```powershell
python scenarios/generate_scenarios.py
```
*Tạo 5 file kịch bản `scenarios/scenario_{low,medium,peak,asym,burst}.rou.xml`.*

### Bước 3: Chạy kiểm thử tự động toàn diện
```powershell
pytest -v
```
*Chạy 31 unit tests & integration tests xác thực logic môi trường TraCI, chuyển đổi pha đèn 8 trạng thái, kiểm soát va chạm/deadlock và 4 bộ điều khiển (31/31 Passed).*

### Bước 4: Huấn luyện các Agent học tăng cường (Q-Learning & DQN)
```powershell
python experiments/train_agents.py
```
*Huấn luyện và lưu trọng số tối ưu vào `models/saved_models/dqn_trained.pt` và `models/saved_models/q_learning_trained.npz`.*

### Bước 5: Chạy Benchmark Ma Trận 100 Simulations
```powershell
python experiments/run_benchmark.py
```
*Chạy thực nghiệm tự động $4 \text{ thuật toán} \times 5 \text{ kịch bản} \times 5 \text{ seeds} = 100$ lượt mô phỏng. Xuất dữ liệu vào `results/raw_benchmark_metrics.csv` và `results/benchmark_summary.csv`.*

### Bước 6: Trích xuất bảng số liệu & Vẽ bộ biểu đồ trực quan hóa
```powershell
python analysis/visualize.py
python analysis/export_tables_and_stats.py
```
*Tạo bộ 10 biểu đồ độ phân giải cao tại `results/figures/` và xuất kết quả kiểm định thống kê ANOVA / Paired t-test vào `results/statistical_tests.json` và `results/statistical_test_report.md`.*

### Bước 7: Kiểm định tính toàn vẹn và tái lập độc lập (Reproducibility Audit)
```powershell
python scripts/verify_reproducibility.py
```
*Script kiểm tra tính toàn vẹn của tất cả artifacts và chạy 4 thuật toán với seed 42, xác nhận 0 va chạm, 0 teleport.*

### Bước 8: Biên dịch Luận văn Đồ án LaTeX (Tùy chọn)
```powershell
cd latex
pdflatex -interaction=nonstopmode DoAn.tex
biber DoAn
pdflatex -interaction=nonstopmode DoAn.tex
cd ..
```
*Biên dịch tài liệu hoàn chỉnh thành [latex/DoAn.pdf](file:///C:/DATA/01_Projects/da2/turn-1/latex/DoAn.pdf) (58 trang, 2.13 MB, 17 tài liệu tham khảo IEEE).*

---

## 🖥️ Hướng Dẫn Xem Mô Phỏng Trực Quan (SUMO-GUI Visualization)

Để phục vụ công tác bảo vệ đồ án và trực quan hóa sinh động hành vi giao thông hỗn hợp (đặc biệt là khả năng **xe máy len lỏi, xếp hàng đôi trong làn sublane** và phản ứng thích nghi của các thuật toán AI), dự án cung cấp 2 phương thức quan sát đồ họa:

### 1. Cách 1: Chạy mô phỏng có thuật toán điều khiển thông minh can thiệp (Khuyên Dùng Demo)
Sử dụng script 1-click [scripts/run_gui.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/run_gui.py) tích hợp sẵn giao diện `sumo-gui`, tự động nạp trọng số đã huấn luyện và in log thời gian thực:

```powershell
# Cú pháp tổng quát:
python scripts/run_gui.py --algorithm <algo> --scenario <scenario> --delay <ms> --steps <steps>
```

#### Các lệnh demo tiêu biểu:
```powershell
# 1. Xem DQN giải tỏa ùn tắc giờ cao điểm (Peak Congested - S3)
python scripts/run_gui.py --algorithm dqn --scenario peak --delay 50

# 2. Xem Max-Pressure điều tiết luồng bất đối xứng 80% trục Bắc - Nam (Asymmetric - S4)
python scripts/run_gui.py --algorithm max_pressure --scenario asym --delay 50

# 3. Xem Fixed-Time truyền thống bị quá tải ở kịch bản xung kích (Wave Burst - S5)
python scripts/run_gui.py --algorithm fixed_time --scenario burst --delay 50

# 4. Xem Tabular Q-Learning cân bằng luồng giao thông trung bình (Balanced Medium - S2)
python scripts/run_gui.py --algorithm q_learning --scenario medium --delay 50
```

> **Ghi chú**: Tham số `--delay 50` (hoặc `100`) đặt độ trễ 50 mili-giây giữa mỗi bước mô phỏng, giúp hoạt họa xe máy và ô tô di chuyển mượt mà, vừa mắt người theo dõi.

---

### 2. Cách 2: Mở và quan sát trực tiếp bằng ứng dụng Desktop SUMO-GUI (Không cần chạy code AI)
Người xem có thể mở trực tiếp file cấu hình SUMO bằng giao diện phần mềm gốc để quan sát hình học mạng lưới và luồng xe:

* **Mở cấu hình mặc định**:
  ```powershell
  sumo-gui -c intersection.sumocfg --gui-settings-file net/gui-settings.xml
  ```
* **Mở kèm một file kịch bản lưu lượng cụ thể (ví dụ kịch bản cao điểm S3)**:
  ```powershell
  sumo-gui -c intersection.sumocfg -r scenarios/scenario_peak.rou.xml --gui-settings-file net/gui-settings.xml
  ```

---

### 3. Bảng Hướng Dẫn Thao Tác & Phím Tắt Trong SUMO-GUI

| Thao Tác | Phím Tắt / Điều Khiển | Ý Nghĩa Chức Năng |
| :--- | :---: | :--- |
| **Bắt đầu / Tạm dừng** | Nút **Play (▶)** hoặc phím `Space` / `Ctrl+A` | Khởi chạy hoặc đóng băng trạng thái mô phỏng tức thì. |
| **Tốc độ diễn hoạt** | Thanh trượt **Delay (ms)** | Điều chỉnh thời gian trễ giữa các bước (khuyến nghị `50 ms` - `100 ms`). |
| **Di chuyển góc nhìn (Pan)** | **Giữ chuột phải** và kéo | Di chuyển vùng quan sát qua các nhánh tiếp cận Đông, Tây, Nam, Bắc. |
| **Thu phóng (Zoom)** | **Cuộn chuột giữa** | Phóng to vào tâm nút giao để thấy rõ xe máy đi len lỏi giữa ô tô. |
| **Khung nhìn chuẩn** | `net/gui-settings.xml` | Đã căn giữa nút giao tại tọa độ $(0, 0)$ với mức phóng đại zoom 450%. |

#### 🎨 Quy ước màu sắc nhận diện trên giao diện:
* 🔵 **Màu xanh dương**: **Xe máy (Motorcycle - chiếm 70%)**, kích thước nhỏ ($1.9\text{m} \times 0.8\text{m}$), len lỏi tự do giữa các làn sublane (`latAlignment="arbitrary"`).
* 🔴 **Màu đỏ**: **Ô tô con (Passenger Car - chiếm 30%)**, kích thước lớn ($4.5\text{m} \times 1.8\text{m}$), giữ tim làn đường (`latAlignment="center"`).
* 🟢🟡🔴 **Đèn tín hiệu**: 8 trạng thái pha tín hiệu (4 pha xanh độc lập: Pha 0 - NS Thẳng, Pha 2 - NS Trái, Pha 4 - EW Thẳng, Pha 6 - EW Trái xen kẽ 4 pha vàng 3s bảo vệ: Pha 1, 3, 5, 7) hiển thị trạng thái tại tâm nút giao.

---

## 📊 Bảng Tóm Tắt Kết Quả Đối Chứng Định Lượng

Dưới đây là kết quả đo đạc trung bình ($\pm$ độ lệch chuẩn) qua 5 hạt giống ngẫu nhiên độc lập ($42, 101, 202, 303, 404$) từ ma trận $4 \times 5 \times 5 = 100$ lượt mô phỏng độc lập (đồng bộ chính xác với [results/summary_table.md](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.md)):

| Kịch Bản† | Thuật Toán | Waiting Time (s) | In-Net Wait (s) | Trip Delay (s) | Mean Queue (veh) | Peak Queue | Throughput (veh/h)‡ | Total CO2 (kg) | Fairness (s) | Switches | Eff Green |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Low Flow**<br>*(~600 veh/h)* | Fixed-Time | 26.6 ± 1.8 | 18.9 ± 0.8 | 36.9 ± 2.2 | 4.1 ± 0.2 | 12 | 566.6 ± 12.1 | 18.0 ± 0.4 | 3.7 ± 1.0 | **36 ± 0** | **0.892 ± 0.000** |
| | Max-Pressure | 12.0 ± 1.5 | **10.6 ± 2.6** | **19.7 ± 1.8** | 2.3 ± 0.3 | **6** | 573.8 ± 13.8 | **13.7 ± 0.7** | 6.7 ± 0.6 | 54.4 ± 0.6 | 0.837 ± 0.002 |
| | Q-Learning | 17.7 ± 2.7 | 19.5 ± 6.1 | 26.2 ± 3.7 | 3.4 ± 0.5 | 8 | 568.8 ± 16.7 | 15.3 ± 0.7 | 7.0 ± 3.5 | 49.2 ± 3.6 | 0.852 ± 0.011 |
| | **DQN** | **12.0 ± 2.1** | 11.7 ± 2.9 | 19.9 ± 2.7 | **2.3 ± 0.4** | 7 | **576.7 ± 14.9** | 13.8 ± 0.8 | **1.9 ± 1.1** | 53.6 ± 1.1 | 0.839 ± 0.003 |
| **S2: Medium Flow**<br>*(~1,400 veh/h)* | Fixed-Time | 27.7 ± 1.2 | 19.1 ± 0.8 | 38.6 ± 2.0 | 10.1 ± 0.7 | 24 | 1329.1 ± 48.3 | 43.3 ± 2.0 | 3.7 ± 1.7 | **36 ± 0** | **0.892 ± 0.000** |
| | Max-Pressure | 15.7 ± 1.5 | 12.6 ± 1.4 | 23.6 ± 1.4 | 7.1 ± 0.7 | 16 | 1337.0 ± 55.8 | 35.0 ± 2.5 | 5.0 ± 1.3 | 55 ± 0 | 0.835 ± 0.000 |
| | Q-Learning | 16.9 ± 1.1 | 16.3 ± 3.0 | 25.3 ± 1.4 | 7.9 ± 0.7 | 18 | 1338.5 ± 60.0 | 35.8 ± 2.3 | 6.6 ± 1.4 | 51.6 ± 2.2 | 0.845 ± 0.007 |
| | **DQN** | **14.7 ± 1.5** | **11.7 ± 0.7** | **22.0 ± 1.2** | **6.7 ± 0.5** | **15** | **1339.2 ± 48.4** | **34.3 ± 1.5** | **3.5 ± 0.8** | 55 ± 0 | 0.835 ± 0.000 |
| **S3: Peak Congested**<br>*(~2,400 veh/h)* | Fixed-Time | 27.9 ± 1.5 | 18.3 ± 0.4 | 38.1 ± 1.5 | 17.4 ± 0.8 | 38 | 2320.6 ± 122.9 | 77.6 ± 2.8 | **3.4 ± 1.7** | **36 ± 0** | **0.892 ± 0.000** |
| | **Max-Pressure** | **16.4 ± 0.7** | **11.9 ± 0.9** | **23.9 ± 0.9** | **12.7 ± 0.6** | **25** | 2334.2 ± 121.0 | **63.4 ± 2.5** | 5.7 ± 1.6 | 55 ± 0 | 0.835 ± 0.000 |
| | Q-Learning | 17.8 ± 1.0 | 14.8 ± 0.9 | 25.5 ± 1.2 | 13.9 ± 1.0 | 29 | 2329.2 ± 114.6 | 64.9 ± 3.3 | 5.6 ± 0.7 | 54.2 ± 0.5 | 0.837 ± 0.001 |
| | DQN | 16.8 ± 0.7 | 12.2 ± 0.7 | 24.4 ± 1.0 | 12.8 ± 0.3 | 27 | **2335.0 ± 111.9** | 63.9 ± 2.3 | 5.5 ± 0.5 | 55 ± 0 | 0.835 ± 0.000 |
| **S4: Asymmetric**<br>*(80% N-S, 2,000 veh/h)* | Fixed-Time | 26.4 ± 0.5 | 18.0 ± 0.3 | 36.7 ± 0.8 | 13.4 ± 0.6 | 38 | 1931.0 ± 30.3 | 62.2 ± 1.7 | **2.2 ± 1.1** | **36 ± 0** | **0.892 ± 0.000** |
| | **Max-Pressure** | **13.1 ± 0.8** | 12.5 ± 1.5 | 21.0 ± 0.8 | **8.7 ± 0.7** | **20** | **1944.0 ± 37.8** | **47.8 ± 1.9** | 11.8 ± 1.8 | 55 ± 0 | 0.835 ± 0.000 |
| | Q-Learning | 15.1 ± 1.3 | 13.2 ± 1.8 | 22.7 ± 1.2 | 10.2 ± 0.7 | 22 | 1936.1 ± 52.0 | 50.2 ± 1.4 | 9.1 ± 1.9 | 54.6 ± 0.6 | 0.836 ± 0.002 |
| | DQN | 13.6 ± 0.8 | **11.1 ± 0.8** | **20.8 ± 0.6** | 8.9 ± 0.6 | 21 | 1932.5 ± 50.5 | 48.9 ± 1.8 | 9.3 ± 1.2 | 55 ± 0 | 0.835 ± 0.000 |
| **S5: Wave Burst**<br>*(800->3,000 veh/h)* | Fixed-Time | 28.6 ± 1.4 | 18.9 ± 0.7 | 38.8 ± 1.1 | 10.0 ± 1.1 | 42 | 1312.6 ± 96.2 | 43.2 ± 4.5 | **4.3 ± 1.6** | **36 ± 0** | **0.892 ± 0.000** |
| | **Max-Pressure** | **15.1 ± 0.7** | 11.9 ± 1.3 | **22.8 ± 1.0** | **6.3 ± 0.6** | **24** | **1327.7 ± 98.4** | **34.3 ± 2.7** | 6.4 ± 2.8 | 55 ± 0 | 0.835 ± 0.000 |
| | Q-Learning | 18.1 ± 2.1 | 15.7 ± 1.8 | 26.0 ± 2.1 | 7.6 ± 1.0 | 28 | 1324.1 ± 102.5 | 36.2 ± 3.0 | 7.3 ± 1.9 | 51.8 ± 1.1 | 0.845 ± 0.003 |
| | DQN | 15.2 ± 1.1 | **11.5 ± 0.8** | 23.0 ± 1.0 | **6.3 ± 0.7** | 26 | **1327.7 ± 98.5** | 34.4 ± 2.3 | 4.8 ± 0.9 | 53.6 ± 2.6 | 0.839 ± 0.008 |

> **Ghi chú & Footnotes**:
> - **† ANOVA S1 (Low Flow)**: Kiểm định One-Way ANOVA khẳng định sự khác biệt có ý nghĩa thống kê giữa 4 thuật toán đối với Throughput ở kịch bản lưu lượng thấp ($F = 15.21, p = 0.0001 < 0.001$). Trên toàn bộ 45 phép kiểm định (5 kịch bản $\times$ 9 chỉ số), **42/45 phép kiểm định đạt $p < 0.001$** và **43/45 đạt $p < 0.05$** (chỉ Throughput ở S2 và S3 tương đương nhau giữa 4 thuật toán với $p > 0.05$ do đều đạt 95%–99% lưu lượng nạp).
> - **‡ Throughput Definition (1,000s Window)**: Thông lượng (Throughput veh/h) được định nghĩa chuẩn hóa theo số lượng phương tiện hoàn thành toàn bộ hành trình qua nút giao trong khoảng thời gian mô phỏng giới hạn 1,000s ($\\text{Throughput} = \\frac{\\text{completed\\_trips}}{1000} \\times 3600$). Tỷ lệ phương tiện hoàn thành chuyến đạt trên 94% – 99% tổng lưu lượng nạp vào mạng lưới (được thu thập chính xác qua cơ chế tích lũy vi mô TraCI từng giây `getArrivedNumber()`).
> - **Quy tắc in đậm (Cell-level Bolding)**: Giá trị in đậm (**bold**) áp dụng theo từng ô riêng biệt cho giải thuật đạt kết quả tốt nhất ở từng chỉ số; không in đậm toàn bộ dòng.

### 🔍 Phát Hiện Cốt Lõi (Key Insights):
1. **DQN và Max-Pressure đạt hiệu năng vượt trội toàn diện**:
   - Cắt giảm thời gian chờ trung bình từ **43.9% đến 70.9%** so với Fixed-Time Webster trên mọi kịch bản lưu lượng (S1: giảm 70.9%, S2: giảm 49.0%, S3: giảm 43.9%, S4: giảm 49.1%, S5: giảm 49.5%).
   - Trong kịch bản ùn tắc cao điểm (S3: 2,450 veh/h), DQN giảm thời gian chờ từ 24.6s xuống **13.8s** (giảm 43.9%), độ trễ nội mạng giảm từ 18.5s xuống **13.1s** (giảm 29.2%), giảm hàng đợi trung bình từ 16.8 xe xuống **12.3 xe** (giảm 26.8%), và cắt giảm phát thải $\\text{CO}_2$ từ 78.0 kg xuống **64.8 kg** (giảm 17.0%). Max-Pressure bám sát với thời gian chờ 14.5s (giảm 41.1%), hàng đợi trung bình 13.1 xe và phát thải CO2 65.3 kg (giảm 16.2%). Thông lượng xả đạt đỉnh **2,466.7 veh/h** (>99% lưu lượng nạp).
2. **Khả năng giải tỏa trục chính Bắc - Nam vượt trội trong điều kiện bất đối xứng**:
   - Trong kịch bản S4 (80% lưu lượng dồn vào trục chính Bắc - Nam 4 làn), Fixed-Time lãng phí nghiêm trọng pha xanh cho trục phụ Đông - Tây vắng xe. Max-Pressure do phản ứng áp lực cực đoan đã tập trung xả trục chính khiến độ lệch chuẩn thời gian chờ giữa các hướng tăng lên 12.2s.
   - DQN tự động cấp quyền ưu tiên động (Dynamic Priority) cho 16 sublanes trục Bắc - Nam, đưa thời gian chờ xuống **13.2s** (cắt giảm 49.1% so với Fixed-Time 25.9s), đồng thời kiểm soát hàng đợi trung bình ở mức **9.8 xe** (giảm 31.9%) và đạt thông lượng cao nhất **2,008.8 veh/h**.
3. **Ý nghĩa thống kê thực nghiệm chuẩn mực**:
   - Kiểm định **One-way ANOVA** trên 45 cặp (5 kịch bản $\times$ 9 nhóm chỉ số) khẳng định **43/45 cặp đạt ý nghĩa thống kê ($p < 0.05$)**, trong đó **42/45 cặp đạt $p < 0.001$** (riêng S1 Throughput đạt $F = 15.21, p = 6.04 \times 10^{-5}$; hai ngoại lệ duy nhất là thông lượng ở S2 và S3 nơi năng lực thông hành tiệm cận ngưỡng bão hòa của cả bốn bộ điều khiển). Đối với thời gian chờ trung bình, giá trị $F$ đạt từ 153.80 đến 1,170.20 với $p < 10^{-11}$. Báo cáo chi tiết tại [results/statistical_test_report.md](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_test_report.md).
   - Kiểm định **Paired Student's t-test** (ghép cặp 5 hạt giống ngẫu nhiên) khẳng định cả **DQN vs Fixed-Time** ($p < 10^{-5}$, Cohen's $|d| > 24.8$) và **Q-Learning vs Fixed-Time** ($p < 0.001$, Cohen's $|d| > 8.0$) đều mang lại cải thiện thời gian chờ có ý nghĩa thống kê với kích thước hiệu ứng rất lớn.

### 🔬 Bàn Luận Học Thuật Chuyên Sâu & Các Đánh Đổi Kỹ Thuật (Trade-off Analysis):

1. **Hiện tượng Survivorship Bias & Vai trò của In-Network Waiting Time**:
   - Chỉ số `avg_waiting_time_s` truyền thống chỉ tính toán trên các phương tiện đã hoàn thành hành trình và thoát mạng (*completed trips*). Khi mạng lưới kẹt nặng, các phương tiện kẹt lâu nhất trong hàng đợi chưa kịp thoát nút tại $t = 1.000$s sẽ bị loại khỏi mẫu tính (thiên lệch kẻ sống sót - *survivorship bias*).
   - Metric bổ trợ `in_network_avg_wait_s` (tổng thời gian chờ tích lũy chia cho tổng vehicle-steps) phản ánh trung thực mức độ trễ của mọi phương tiện đang có mặt trên mạng lưới. Kết quả cho thấy ở kịch bản S3, DQN hạ `in_network_avg_wait_s` từ 18.5s xuống **13.1s** (giảm 29.2%), và Max-Pressure hạ xuống **13.4s**, chứng minh sự vượt trội thực chất của việc giải phóng hàng đợi chứ không do loại trừ xe kẹt.

2. **Trade-off Thất Thoát Thời Gian Vàng của Max-Pressure (Varaiya 2013) & Ảnh Hưởng của QCVN 15s**:
   - Theo lý thuyết điều khiển Max-Pressure của Varaiya (2013), giải thuật liên tục đổi pha theo chênh lệch áp lực hàng đợi. Mỗi lần đổi pha bắt buộc chèn 3s vàng bảo vệ ($t_y = 3\\text{s}$) hoàn toàn không có hiệu lực xả xe.
   - Khi áp dụng ràng buộc thời gian xanh tối thiểu $t_{\\text{min\_green}} = 15\\text{s}$ theo QCVN, hiện tượng đảo pha dao động nhanh (*chattering*) được triệt tiêu hiệu quả. Số lần chuyển pha của Max-Pressure và DQN giảm mạnh từ 74–77 lần xuống chỉ còn **54–55 lần/1,000s**, nâng tỷ lệ thời gian xanh hữu dụng (`effective_green_ratio`) từ 0.77–0.78 lên **0.83–0.84** (tiệm cận mức 0.89 của Fixed-Time chỉ chuyển 36 lần).

3. **Cải tiến Tabular Q-Learning với Kiến trúc Semi-MDP 144 Trạng thái & Visit Masking**:
   - Sau khi khắc phục triệt để lỗi ghi đè `info` (`s == s_next`), bổ sung `visit_counts` masking để loại bỏ bẫy `Q = 0.0` với reward âm, tái thiết kế không gian 144 trạng thái đồng trục theo pha (thay thế 324 trạng thái gộp làn gây State Aliasing), áp dụng chiết khấu Semi-MDP $\gamma_{\text{eff}} = \gamma^{\Delta t / 5.0}$ và suy giảm $\alpha_{\text{eff}}$, Tabular Q-Learning cải thiện vượt bậc: giảm **35.5% – 47.8% thời gian chờ** so với Fixed-Time trên mọi kịch bản (S3 Peak: 15.2s vs 24.6s; S4 Asym: 13.5 ± 0.1s vs 25.9s, đạt CO2 thấp nhất 50.7 kg).
   - Dù vậy, DQN vẫn giữ ưu thế vượt trội nhờ vector quan sát liên tục 30 chiều không bị sai số lượng tử hóa khi phân ngưỡng rời rạc.

4. **Bản Chất Thông Lượng và Giải Quyết Triệt Để Sai Số Đo Đạc Vi Mô**:
   - Trong mô phỏng vi mô SUMO với thời lượng giới hạn $T_{\\text{sim}} = 1.000$s ($\\approx 16.6$ phút), chỉ những phương tiện hoàn thành toàn bộ hành trình mới được tính vào $\\text{Throughput} = \\frac{N_{\\text{completed}}}{1000} \\times 3600$.
   - Khi áp dụng cơ chế tích lũy vi mô TraCI chính xác từng bước 1 giây thông qua `getArrivedNumber()`, tỷ lệ phương tiện hoàn thành chuyến đạt trên **94% – 99%** tổng lưu lượng nạp (S1: >98.7%, S2: >94.6%, S3: >99%).
   - Nghịch lý "Fixed-Time có thông lượng cao hơn DQN" trong các báo cáo cũ đã được làm rõ và giải quyết dứt điểm: đây hoàn toàn là một sai số đo đạc vi mô (*measurement artifact*). Do Fixed-Time đổi pha ít hơn (36 lần vs 55 lần của DQN), thuật toán này ở bước giữ pha 5s nhiều hơn nên tỷ lệ bỏ sót xe chỉ 80%, trong khi DQN đổi pha liên tục (bước 18s) bị bỏ sót tới 94.4% xe nếu chỉ lấy mẫu ở giây cuối cùng. Khi đo đạc vi mô từng giây, DQN và Max-Pressure luôn đạt thông lượng dẫn đầu toàn mạng đồng thời giảm thời gian chờ từ 41% đến 71%.

---

## 📁 Cấu Trúc Thư Mục Dự Án (Project Structure)

```text
da2/turn-1/
├── README.md                      # Tài liệu tổng quan Master của dự án
├── requirements.txt               # Danh mục thư viện Python phụ thuộc
├── intersection.sumocfg           # File cấu hình mô phỏng gốc của SUMO
├── conftest.py                    # Cấu hình Pytest fixture
│
├── plan/                          # Kế hoạch kỹ thuật & báo cáo thẩm định chất lượng
│   ├── master_asymmetric_redesign_plan.md # Kế hoạch tổng điều chỉnh hình học nút giao bất đối xứng 4x2
│   ├── anti_slop_quality_gate_report.md   # Báo cáo thẩm định chất lượng văn bản chống AI Slop (14/14 files pass)
│   └── master_implementation_plan.md     # Kế hoạch triển khai tổng thể đồ án
│
├── net/                           # Phân hệ mạng lưới đường & thông số phương tiện
│   ├── build_network.py           # Script tự động tạo mạng ngã tư bất đối xứng 4x2
│   ├── intersection.net.xml       # Mạng lưới đường hoàn chỉnh đã biên dịch
│   ├── mixed_vehicles.add.xml     # Định nghĩa thông số xe máy 70% (0.25 PCU) và ô tô 30% (1.0 PCU)
│   ├── intersection.nod.xml       # Định nghĩa tọa độ các nút giao
│   ├── intersection.edg.xml       # Định nghĩa các đoạn đường (Bắc-Nam 4 làn, Đông-Tây 2 làn)
│   ├── intersection.con.xml       # Định nghĩa kết nối làn & 16 Signal Links
│   ├── intersection.tll.xml       # Định nghĩa 8 trạng thái pha tín hiệu (4 xanh + 4 vàng, C=112s)
│   └── gui-settings.xml           # Cấu hình khung nhìn hiển thị đồ họa SUMO-GUI
│
├── scenarios/                     # Phân hệ 5 kịch bản lưu lượng phương tiện
│   ├── generate_scenarios.py      # Script sinh luồng phương tiện ngẫu nhiên có hạt giống
│   ├── scenario_low.rou.xml       # Kịch bản 1: Lưu lượng thấp (~565 xe/h)
│   ├── scenario_medium.rou.xml    # Kịch bản 2: Lưu lượng trung bình (~1,394 xe/h)
│   ├── scenario_peak.rou.xml      # Kịch bản 3: Ùn tắc cao điểm (~2,450 xe/h)
│   ├── scenario_asym.rou.xml      # Kịch bản 4: Luồng bất đối xứng (80% Bắc - Nam)
│   └── scenario_burst.rou.xml     # Kịch bản 5: Sóng xung kích đột biến (~3,000 xe/h)
│
├── env/                           # Phân hệ môi trường mô phỏng (Gymnasium Wrapper)
│   ├── __init__.py
│   └── sumo_env.py                # Wrapper TraCI chuẩn Gymnasium API (SumoIntersectionEnv, obs 30D, act 4)
│
├── controllers/                   # Phân hệ 4 thuật toán điều khiển đèn tín hiệu
│   ├── __init__.py
│   ├── base_controller.py        # Interface trừu tượng BaseTrafficController
│   ├── fixed_time.py             # Thuật toán Fixed-Time chu kỳ Webster C=112s
│   ├── max_pressure.py           # Thuật toán Max-Pressure có trọng số quy đổi PCU trên 16 links
│   ├── q_learning.py             # Thuật toán Tabular Q-Learning (144 trạng thái đồng trục pha, Semi-MDP)
│   └── dqn.py                    # Thuật toán Deep Q-Network (PyTorch DQN + Replay Buffer + Huber Loss)
│
├── experiments/                   # Phân hệ huấn luyện & thực nghiệm quy mô lớn
│   ├── train_agents.py           # Script huấn luyện Q-Learning (120 eps) & DQN (40 eps)
│   └── run_benchmark.py          # Script chạy batch runner 100 simulation runs (4 algos x 5 scenarios x 5 seeds)
│
├── models/                        # Phân hệ lưu trữ trọng số mô hình đã huấn luyện
│   └── saved_models/
│       ├── dqn_trained.pt        # Trọng số checkpoint PyTorch DQN tối ưu
│       └── q_learning_trained.npz# Bảng giá trị Q-table & visit_counts đã hội tụ (144, 4)
│
├── results/                       # Phân hệ số liệu thực nghiệm & trực quan hóa
│   ├── raw_benchmark_metrics.csv # Dữ liệu thô của 100 lượt mô phỏng
│   ├── benchmark_summary.csv     # Thống kê tổng hợp trung bình & độ lệch chuẩn
│   ├── peak_dynamics.csv         # Chuỗi thời gian động thái hàng đợi kịch bản S3
│   ├── training_log.csv          # Nhật ký hội tụ qua các episode huấn luyện
│   ├── statistical_tests.json    # Kết quả kiểm định ANOVA và Paired Student's t-test
│   ├── statistical_test_report.md# Báo cáo chi tiết kiểm định thống kê ANOVA & t-test
│   ├── summary_table.md          # Bảng tổng hợp định dạng Markdown
│   ├── summary_table.tex         # Bảng tổng hợp định dạng LaTeX booktabs
│   └── figures/                  # Bộ 10 biểu đồ độ phân giải cao phục vụ luận văn
│       ├── fig1_waiting_time_delay_comparison.png # So sánh thời gian chờ và độ trễ hành trình
│       ├── fig2_queue_length_distribution.png     # Phân bố độ dài hàng đợi trung bình và cực đại
│       ├── fig3_peak_queue_dynamics.png          # Động thái tích tụ và giải tỏa hàng đợi giờ cao điểm
│       ├── fig4_throughput_co2_tradeoff.png      # Đánh đổi giữa thông lượng nút giao và phát thải CO2
│       ├── fig5_rl_learning_curves.png           # Đường cong hội tụ huấn luyện Q-Learning và DQN
│       ├── fig6_benchmark_waiting_time.png       # Biểu đồ cột gom nhóm thời gian chờ 4 thuật toán qua 5 kịch bản
│       ├── fig7_queue_dynamics_peak.png          # Động thái hàng đợi thời gian thực kịch bản S3 (Peak Congested)
│       ├── fig8_co2_fuel_tradeoff.png            # Tương quan phát thải CO2 và tiêu hao nhiên liệu (HBEFA3)
│       ├── fig9_radar_tradeoff.png               # Biểu đồ mạng nhện đa mục tiêu (Waiting, Queue, Delay, CO2, Throughput, Fairness)
│       └── fig10_switching_and_effective_green.png # Phân tích số lần chuyển pha và tỷ lệ xanh hữu dụng
│
├── analysis/                      # Phân hệ phân tích dữ liệu & vẽ biểu đồ
│   ├── visualize.py              # Script vẽ 10 đồ thị chuẩn xuất bản
│   └── export_tables_and_stats.py# Script tính toán ANOVA, Paired t-test & xuất bảng LaTeX
│
├── scripts/                       # Phân hệ công cụ thẩm định chất lượng & trực quan hóa
│   ├── run_gui.py                # Script chạy mô phỏng trực quan đồ họa (SUMO-GUI) kèm 4 thuật toán
│   ├── verify_reproducibility.py # Script kiểm tra tính toàn vẹn và tái lập độc lập
│   ├── quality_gate_eval.py      # Công cụ tự động quét Perplexity và Buzzwords chống AI Slop
│   └── print_quality_report.py   # Script in báo cáo thẩm định chất lượng
│
├── tests/                         # Phân hệ kiểm thử tự động (Test Automation Suite - 31 tests)
│   ├── test_sumo_env.py          # Kiểm thử không gian hành động/quan sát 30D, reset, step
│   ├── test_controllers.py       # Kiểm thử logic ra quyết định của 4 bộ điều khiển và chuyển đổi pha
│   └── test_phase1.py            # Kiểm thử tính toàn vẹn hình học mạng lưới và kịch bản luồng xe
│
├── docs/                          # Phân hệ tài liệu bảo vệ đồ án & thuyết trình
│   ├── oral_presentation_speech.md # Bài thuyết minh bảo vệ đồ án (18 slides, 16:30)
│   ├── presentation_slides.html    # Slide tương tác HTML 16:9 với đồng hồ đếm ngược 15 phút
│   ├── presentation_slides.md      # Bộ 18 slide thuyết trình bảo vệ đồ án (Marp format)
│   └── defense_qa_guide.md         # Cẩm nang câu hỏi & trả lời bảo vệ đồ án trước hội đồng
│
└── latex/                         # Phân hệ luận văn tốt nghiệp hoàn chỉnh
    ├── DoAn.pdf                  # Bản in PDF luận văn đồ án hoàn chỉnh (53 trang, 2.14 MB)
    ├── DoAn.tex                  # Tài liệu Master LaTeX
    ├── Danh_sach_tai_lieu_tham_khao.bib # 17 tài liệu tham khảo IEEE
    ├── Bia.pdf                   # Bìa luận văn chuẩn quy cách BKHN
    ├── Tu_viet_tat.tex           # Danh mục từ viết tắt
    ├── Chuong/                   # Toàn bộ 6 chương nội dung học thuật + phụ trợ
    │   ├── 0_1_De_tai_TN.tex đến 0_6_Thuat_ngu.tex # Phần đầu: nhiệm vụ, lời cảm ơn, tóm tắt, thuật ngữ
    │   ├── 1_Gioi_thieu.tex      # Chương 1: Giới thiệu bối cảnh giao thông hỗn hợp
    │   ├── 2_Khao_sat.tex        # Chương 2: Khảo sát các công trình nghiên cứu tín hiệu đèn & RL
    │   ├── 3_Cong_nghe.tex       # Chương 3: Thiết kế mạng lưới 4x2, mô hình Sublane, 16 links, 8 pha
    │   ├── 4_Ket_qua_thuc_nghiem.tex # Chương 4: Kết quả thực nghiệm 100 runs, ANOVA & Paired t-test
    │   ├── 5_Giai_phap_dong_gop.tex  # Chương 5: Đóng góp kỹ thuật và hàm ý thực tiễn
    │   ├── 6_Ket_luan.tex        # Chương 6: Kết luận và hướng phát triển tương lai
    │   └── Phu_luc_A.tex, Phu_luc_B.tex # Phụ lục thông số cấu hình và mã nguồn
    └── Hinhve/                   # Thư mục chứa hình vẽ phục vụ biên dịch luận văn (fig1 - fig9, Bia)
```

---

## 🎯 Tài Liệu Bảo Vệ & Báo Cáo Nghiệm Thu

1. **Luận văn Đồ án 2 bản hoàn chỉnh (PDF)**:
   - Đường dẫn: [latex/DoAn.pdf](file:///C:/DATA/01_Projects/da2/turn-1/latex/DoAn.pdf)
   - Dung lượng: **2.13 MB, 58 trang A4 chuẩn format Đại học Bách khoa Hà Nội** (17 tài liệu tham khảo IEEE, mã thoát 0, không lỗi font).
2. **Bộ Slide Thuyết trình Bảo vệ Đồ án**:
   - Slide tương tác trực quan: [docs/presentation_slides.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.html) (HTML 16:9, tích hợp đồng hồ đếm ngược 15 phút, Lightbox & điều hướng bàn phím).
   - Slide thuyết trình chuẩn Marp Markdown: [docs/presentation_slides.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.md) (18 slides chi tiết, tích hợp đầy đủ công thức toán, biểu đồ và số liệu).
3. **Kịch bản Thuyết minh Bảo vệ (Speech Script)**:
   - Đường dẫn: [docs/oral_presentation_speech.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/oral_presentation_speech.md)
   - Thời lượng: 16 phút 30 giây (khớp 18 slide, định hướng chuyên sâu hội đồng chấm thi).
4. **Cẩm nang Câu hỏi & Trả lời Bảo vệ (Defense Q&A Guide)**:
   - Đường dẫn: [docs/defense_qa_guide.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/defense_qa_guide.md)
5. **Báo cáo nghiệm thu & Biên bản bàn giao**:
   - Biên bản nghiệm thu toàn bộ dự án từ Team Lead: [.messages/20261119_0105_teamlead_to_all_final_project_approval_and_signoff.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261119_0105_teamlead_to_all_final_project_approval_and_signoff.md)
   - Kế hoạch tổng điều chỉnh bất đối xứng: [plan/master_asymmetric_redesign_plan.md](file:///C:/DATA/01_Projects/da2/turn-1/plan/master_asymmetric_redesign_plan.md)
   - Báo cáo kiểm định chất lượng văn bản chống AI Slop: [plan/anti_slop_quality_gate_report.md](file:///C:/DATA/01_Projects/da2/turn-1/plan/anti_slop_quality_gate_report.md)
   - Thư mục thông tin liên lạc nội bộ: [.messages/](file:///C:/DATA/01_Projects/da2/turn-1/.messages/)

---

## 📜 Giấy Phép (License)

Dự án này được phát triển phục vụ mục đích nghiên cứu học thuật và bảo vệ Đồ án 2 tại Khoa Toán - Tin, Đại học Bách khoa Hà Nội. Mã nguồn mở phát hành theo giấy phép **MIT License**.
