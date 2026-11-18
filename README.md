# Nghiên Cứu & Thực Nghiệm Điều Khiển Tín Hiệu Giao Thông Ngã Tư Hỗn Hợp (Mixed Traffic) Trên SUMO Với 4 Thuật Toán Điều Khiển

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.21.0+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-darkblue.svg)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/Tests-16%20Passed%20(100%25)-brightgreen.svg)](file:///C:/DATA/01_Projects/da2/turn-1/tests)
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
2. **Xây dựng 5 kịch bản lưu lượng phức tạp**: Từ thấp (S1: Low Flow - 565 veh/h), trung bình (S2: Medium Flow - 1,394 veh/h), cao điểm (S3: Peak Congested - 2,450 veh/h), bất đối xứng (S4: Asymmetric - 80% Bắc-Nam) đến sóng xung kích đột biến (S5: Wave Burst - 3,000 veh/h).
3. **Hiện thực và kiểm thử đối chứng 4 thuật toán điều khiển**:
   - **Fixed-Time Control**: Chu kỳ cố định tối ưu hóa theo phương pháp Webster ($C = 112\text{s}$), phân bổ tỷ lệ thời gian xanh cố định ưu tiên trục Bắc - Nam.
   - **Max-Pressure Control**: Điều khiển thích nghi phản hồi dựa trên chênh lệch áp lực 16 signal links, tích hợp **trọng số quy đổi tương đương xe con (PCU: Xe máy = 0.25 PCU, Ô tô = 1.0 PCU)** và ràng buộc thời gian xanh tối thiểu (min green $10\text{s}$).
   - **Tabular Q-Learning**: Học tăng cường dạng bảng với không gian trạng thái rời rạc hóa kết hợp áp lực hàng đợi các nhánh và chỉ số pha đèn hiện tại.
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
        QL["Tabular Q-Learning<br/>(Discrete States)"]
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
*Chạy 16 unit tests & integration tests xác thực logic môi trường TraCI, chuyển đổi pha đèn 8 trạng thái, kiểm soát va chạm/deadlock và 4 bộ điều khiển (16/16 Passed trong ~12s).*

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
*Tạo bộ 9 biểu đồ độ phân giải cao tại `results/figures/` và xuất kết quả kiểm định thống kê ANOVA / Paired t-test vào `results/statistical_tests.json` và `results/statistical_test_report.md`.*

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
*Biên dịch tài liệu hoàn chỉnh thành [latex/DoAn.pdf](file:///C:/DATA/01_Projects/da2/turn-1/latex/DoAn.pdf) (53 trang, 2.14 MB, 17 tài liệu tham khảo IEEE).*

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

| Kịch Bản Lưu Lượng | Thuật Toán Điều Khiển | Thời Gian Chờ (s) | Độ Trễ Hành Trình (s) | Hàng Đợi TB (xe) | Hàng Đợi Max (xe) | Thông Lượng (xe/h) | Phát Thải $\text{CO}_2$ (kg) | Chỉ Số Công Bằng (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Low Flow**<br>*(~565 xe/h)* | Fixed-Time | 29.7 ± 0.3 | 41.1 ± 0.3 | 4.5 ± 0.1 | 12 | 66.2 ± 8.3 | 8.9 ± 0.1 | 2091.6 ± 320.9 |
| | Max-Pressure | 9.4 ± 1.3 | 15.6 ± 1.2 | 1.5 ± 0.2 | 6 | 74.2 ± 9.7 | 3.6 ± 0.2 | 261.4 ± 89.5 |
| | Q-Learning | 15.8 ± 1.0 | 21.5 ± 1.1 | 2.5 ± 0.2 | 9 | 82.8 ± 20.8 | 4.1 ± 0.3 | 718.1 ± 367.9 |
| | **DQN** | **4.6 ± 0.3** | **7.4 ± 0.4** | **0.7 ± 0.0** | **4** | **95.8 ± 12.1** | **2.1 ± 0.2** | **111.1 ± 50.2** |
| **S2: Balanced Med**<br>*(~1,394 xe/h)* | Fixed-Time | 26.6 ± 0.0 | 36.6 ± 0.3 | 9.7 ± 0.0 | 27 | 187.2 ± 16.9 | 19.6 ± 0.1 | 782.7 ± 103.8 |
| | Max-Pressure | 11.9 ± 0.4 | 18.5 ± 0.6 | 4.5 ± 0.1 | 12 | 108.7 ± 26.9 | 9.7 ± 0.2 | 349.0 ± 139.7 |
| | Q-Learning | 18.0 ± 3.9 | 23.4 ± 4.5 | 6.8 ± 1.4 | 21 | **265.0 ± 23.4** | 10.9 ± 1.9 | 410.8 ± 265.2 |
| | **DQN** | **5.7 ± 0.2** | **8.1 ± 0.4** | **2.1 ± 0.1** | **7** | 223.9 ± 15.4 | **5.6 ± 0.1** | **134.8 ± 88.5** |
| **S3: Congested Peak**<br>*(~2,450 xe/h)* | Fixed-Time | 25.9 ± 0.3 | 35.8 ± 0.2 | 17.6 ± 0.2 | 41 | 409.7 ± 17.3 | 37.7 ± 0.2 | 1121.9 ± 62.2 |
| | Max-Pressure | 14.1 ± 0.6 | 20.7 ± 0.8 | 9.9 ± 0.4 | 21 | 205.2 ± 23.6 | 21.7 ± 0.6 | 567.5 ± 138.9 |
| | Q-Learning | 33.7 ± 2.2 | 46.2 ± 3.4 | 23.9 ± 1.6 | 58 | 442.1 ± 47.6 | 39.0 ± 2.7 | 817.0 ± 495.5 |
| | **DQN** | **10.0 ± 0.5** | **14.2 ± 0.8** | **6.8 ± 0.3** | **15** | **478.1 ± 39.1** | **14.5 ± 0.7** | **102.3 ± 27.5** |
| **S4: Asymmetric**<br>*(80% Trục Bắc-Nam)* | Fixed-Time | 27.1 ± 0.2 | 37.6 ± 0.2 | 15.2 ± 0.1 | 43 | 306.0 ± 22.3 | 32.6 ± 0.2 | 1879.0 ± 127.6 |
| | Max-Pressure | 12.1 ± 0.7 | 18.4 ± 0.8 | 6.9 ± 0.4 | 18 | 162.0 ± 22.5 | 16.0 ± 0.8 | 1014.4 ± 380.2 |
| | Q-Learning | 26.2 ± 8.8 | 35.6 ± 11.2 | 15.1 ± 5.2 | 40 | **399.6 ± 18.4** | 24.8 ± 7.1 | 842.3 ± 481.3 |
| | **DQN** | **7.6 ± 0.5** | **10.8 ± 0.7** | **4.3 ± 0.2** | **13** | 391.0 ± 17.6 | **10.2 ± 0.4** | **67.7 ± 16.3** |
| **S5: Wave Burst**<br>*(Xung kích 3,000 xe/h)* | Fixed-Time | 29.1 ± 0.2 | 38.3 ± 0.1 | 10.8 ± 0.1 | 34 | 197.3 ± 18.9 | 22.6 ± 0.3 | 979.4 ± 120.6 |
| | Max-Pressure | 14.3 ± 0.9 | 20.6 ± 0.8 | 5.4 ± 0.4 | 22 | 113.0 ± 22.6 | 12.0 ± 0.8 | 471.2 ± 154.9 |
| | Q-Learning | 27.1 ± 1.4 | 36.2 ± 2.8 | 10.5 ± 0.6 | 35 | **266.4 ± 39.0** | 16.5 ± 0.9 | 965.3 ± 770.4 |
| | **DQN** | **10.7 ± 0.5** | **14.5 ± 0.9** | **3.9 ± 0.1** | **17** | 262.1 ± 16.6 | **8.2 ± 0.2** | **87.6 ± 29.2** |

### 🔍 Phát Hiện Cốt Lõi (Key Insights):
1. **DQN đạt hiệu năng vượt trội toàn diện**:
   - Cắt giảm thời gian chờ trung bình từ **61.5% đến 84.6%** so với Fixed-Time Webster trên mọi kịch bản lưu lượng.
   - Trong kịch bản ùn tắc cao điểm (S3: 2,450 veh/h), DQN giảm thời gian chờ từ 25.9s xuống **10.0s** (giảm 61.5%), giảm hàng đợi trung bình từ 17.6 xe xuống **6.8 xe** (giảm 61.1%), tăng thông lượng lên **478.1 xe/h** (+16.7%), và cắt giảm phát thải $\text{CO}_2$ từ 37.7 kg xuống **14.5 kg** (giảm 61.5%).
2. **Khả năng giải tỏa trục chính Bắc - Nam vượt trội trong điều kiện bất đối xứng**:
   - Trong kịch bản S4 (80% lưu lượng dồn vào trục chính Bắc - Nam 4 làn), Fixed-Time lãng phí nghiêm trọng pha xanh cho trục phụ Đông - Tây vắng xe. DQN và Max-Pressure tự động cấp quyền ưu tiên động (Dynamic Priority) cho 16 sublanes trục Bắc - Nam, đưa thời gian chờ xuống **7.6s** (DQN) và **12.1s** (Max-Pressure), cải thiện chỉ số công bằng (Fairness Index) tới **96.4%** (từ 1879.0s xuống 67.7s).
3. **Ý nghĩa thống kê thực nghiệm chuẩn mực**:
   - Kiểm định **One-way ANOVA** trên toàn bộ 5 kịch bản đều cho giá trị $F > 24.8, p < 0.001$, khẳng định sự khác biệt hiệu năng giữa 4 thuật toán là có ý nghĩa thống kê vượt trội, bác bỏ tuyệt đối giả thuyết vô hiệu ($H_0$). Báo cáo chi tiết tại [results/statistical_test_report.md](file:///C:/DATA/01_Projects/da2/turn-1/results/statistical_test_report.md).
   - Kiểm định **Paired Student's t-test** (ghép cặp 5 hạt giống ngẫu nhiên) giữa DQN và Fixed-Time đạt độ tin cậy tuyệt đối với **$p < 10^{-6}$** và kích thước hiệu ứng Cohen's $|d| > 35.0$ (hiệu quả can thiệp ở cấp độ rất lớn).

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
│   ├── q_learning.py             # Thuật toán Tabular Q-Learning (rời rạc hóa không gian áp lực)
│   └── dqn.py                    # Thuật toán Deep Q-Network (PyTorch DQN + Replay Buffer + Huber Loss)
│
├── experiments/                   # Phân hệ huấn luyện & thực nghiệm quy mô lớn
│   ├── train_agents.py           # Script huấn luyện Q-Learning & DQN
│   └── run_benchmark.py          # Script chạy batch runner 100 simulation runs (4 algos x 5 scenarios x 5 seeds)
│
├── models/                        # Phân hệ lưu trữ trọng số mô hình đã huấn luyện
│   └── saved_models/
│       ├── dqn_trained.pt        # Trọng số checkpoint PyTorch DQN tối ưu
│       └── q_learning_trained.npz# Bảng giá trị Q-table đã hội tụ (324, 4)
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
│   └── figures/                  # Bộ 9 biểu đồ độ phân giải cao phục vụ luận văn
│       ├── fig1_waiting_time_delay_comparison.png # So sánh thời gian chờ và độ trễ hành trình
│       ├── fig2_queue_length_distribution.png     # Phân bố độ dài hàng đợi trung bình và cực đại
│       ├── fig3_peak_queue_dynamics.png          # Động thái tích tụ và giải tỏa hàng đợi giờ cao điểm
│       ├── fig4_throughput_co2_tradeoff.png      # Đánh đổi giữa thông lượng nút giao và phát thải CO2
│       ├── fig5_rl_learning_curves.png           # Đường cong hội tụ huấn luyện Q-Learning và DQN
│       ├── fig6_benchmark_waiting_time.png       # Biểu đồ cột gom nhóm thời gian chờ 4 thuật toán qua 5 kịch bản
│       ├── fig7_queue_dynamics_peak.png          # Động thái hàng đợi thời gian thực kịch bản S3 (Peak Congested)
│       ├── fig8_co2_fuel_tradeoff.png            # Tương quan phát thải CO2 và tiêu hao nhiên liệu (HBEFA3)
│       └── fig9_radar_tradeoff.png               # Biểu đồ mạng nhện đa mục tiêu (Waiting, Queue, Delay, CO2, Throughput, Fairness)
│
├── analysis/                      # Phân hệ phân tích dữ liệu & vẽ biểu đồ
│   ├── visualize.py              # Script vẽ 9 đồ thị chuẩn xuất bản
│   └── export_tables_and_stats.py# Script tính toán ANOVA, Paired t-test & xuất bảng LaTeX
│
├── scripts/                       # Phân hệ công cụ thẩm định chất lượng & trực quan hóa
│   ├── run_gui.py                # Script chạy mô phỏng trực quan đồ họa (SUMO-GUI) kèm 4 thuật toán
│   ├── verify_reproducibility.py # Script kiểm tra tính toàn vẹn và tái lập độc lập
│   ├── quality_gate_eval.py      # Công cụ tự động quét Perplexity và Buzzwords chống AI Slop
│   └── print_quality_report.py   # Script in báo cáo thẩm định chất lượng
│
├── tests/                         # Phân hệ kiểm thử tự động (Test Automation Suite - 16 tests)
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
   - Dung lượng: **2.14 MB, 53 trang A4 chuẩn format Đại học Bách khoa Hà Nội** (17 tài liệu tham khảo IEEE, mã thoát 0, không lỗi font).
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
