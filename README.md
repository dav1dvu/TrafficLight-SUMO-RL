# Nghiên Cứu & Thực Nghiệm Điều Khiển Tín Hiệu Giao Thông Ngã Tư Hỗn Hợp (Mixed Traffic) Trên SUMO Với 4 Thuật Toán Điều Khiển

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.21.0+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29+-darkblue.svg)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/Tests-14%20Passed%20(100%25)-brightgreen.svg)](file:///C:/DATA/01_Projects/da2/turn-1/tests)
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
1. **Thiết kế 1 Profile ngã tư 4 hướng duy nhất** chuẩn hóa với mô hình **Sublane Model (SL2015)** trong SUMO (`--lateral-resolution 0.8`), cho phép mô phỏng chính xác hành vi len lỏi, vượt ngang của dòng xe máy.
2. **Xây dựng 5 kịch bản lưu lượng phức tạp**: Từ thấp (Off-Peak), trung bình (Balanced Medium), cao điểm (Congested Peak), bất đối xứng (Asymmetric Rush Hour) đến sóng xung kích (Wave Burst).
3. **Hiện thực và kiểm thử đối chứng 4 thuật toán điều khiển**:
   - **Fixed-Time Control**: Chu kỳ cố định tối ưu hóa theo phương pháp Webster kinh điển.
   - **Max-Pressure Control**: Điều khiển thích nghi dựa trên chênh lệch áp lực hàng đợi đến / đi, tích hợp **trọng số quy đổi tương đương xe con (PCU - Passenger Car Unit: Xe máy = 0.25 PCU, Ô tô = 1.0 PCU)**.
   - **Tabular Q-Learning**: Học tăng cường dạng bảng với 324 trạng thái rời rạc kết hợp pha đèn hiện tại.
   - **Deep Q-Network (DQN)**: Học tăng cường sâu đa tầng (Multi-Layer Perceptron), tích hợp bộ đệm kinh nghiệm (Experience Replay Buffer), mạng đích (Target Network) và hàm mất mát Huber Loss chống phân kỳ gradient.
4. **Đo đạc 6 nhóm chỉ số định lượng toàn diện** qua ma trận $4 \times 5 \times 5 = 100$ lượt mô phỏng độc lập: Thời gian chờ trung bình, độ trễ hành trình, độ dài hàng đợi (xe & PCU), thông lượng nút giao, lượng phát thải $\text{CO}_2$ / nhiên liệu tiêu thụ (HBEFA), và chỉ số công bằng giữa các hướng (Fairness Index).

---

## 🏛️ Sơ Đồ Kiến Trúc Hệ Thống (System Architecture)

```mermaid
flowchart TD
    subgraph SUMO_Engine["Lõi Mô Phỏng Giao Thông (Eclipse SUMO 1.21+)"]
        Net["Mạng Lưới Ngã Tư 4 Hướng<br/>(net/intersection.net.xml)"]
        Sublane["Mô Hình Sublane SL2015<br/>(--lateral-resolution 0.8)"]
        VehFleet["Hạm Đội Xe Hỗn Hợp<br/>(70% Xe Máy + 30% Ô Tô)"]
        Scenarios["5 Kịch Bản Lưu Lượng<br/>(scenarios/*.rou.xml)"]
    end

    subgraph TraCI_Bridge["Giao Thức TraCI / Libsumo Wrapper"]
        GymEnv["SumoIntersectionEnv<br/>(Gymnasium API: obs, reward, info)"]
    end

    subgraph Controller_Module["4 Thuật Toán Điều Khiển (controllers/)"]
        FT["Fixed-Time<br/>(Webster Baseline)"]
        MP["Max-Pressure<br/>(PCU Weighted)"]
        QL["Tabular Q-Learning<br/>(324 States)"]
        DQN["Deep Q-Network<br/>(PyTorch + Replay)"]
    end

    subgraph Metrics_Engine["Bộ Thu Thập Dữ Liệu & Đo Đạc (Telemetry & Analysis)"]
        M1["Thời Gian Chờ & Độ Trễ (s)"]
        M2["Hàng Đợi Trung Bình & Cực Đại"]
        M3["Thông Lượng Nút Giao (veh/h)"]
        M4["Khí Thải CO2 & Nhiên Liệu (HBEFA)"]
        M5["Chỉ Số Công Bằng (Fairness)"]
    end

    SUMO_Engine <-->|Socket TCP / C API| TraCI_Bridge
    TraCI_Bridge -->|State Vector 30D| Controller_Module
    Controller_Module -->|Discrete Action 0..3| TraCI_Bridge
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
*Chạy 14 unit tests & integration tests xác thực logic môi trường TraCI, chuyển đổi pha đèn và 4 bộ điều khiển (14/14 Passed).*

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
*Tạo bộ 5 biểu đồ độ phân giải cao tại `results/figures/` và xuất kết quả kiểm định thống kê ANOVA / Welch's t-test vào `results/statistical_tests.json`.*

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
*Biên dịch tài liệu hoàn chỉnh thành [latex/DoAn.pdf](file:///C:/DATA/01_Projects/da2/turn-1/latex/DoAn.pdf) (51 trang, 2.17 MB).*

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
* 🟢🟡🔴 **Đèn tín hiệu**: 4 pha đèn chính (Pha 0: NS Thẳng; Pha 1: NS Trái; Pha 2: EW Thẳng; Pha 3: EW Trái) hiển thị trạng thái tại tâm nút giao.

---

## 📊 Bảng Tóm Tắt Kết Quả Đối Chứng Định Lượng

Dưới đây là kết quả đo đạc trung bình ($\pm$ độ lệch chuẩn) qua 5 hạt giống ngẫu nhiên độc lập ($42, 101, 202, 303, 404$) từ ma trận 100 lượt mô phỏng:

| Kịch Bản Lưu Lượng | Thuật Toán Điều Khiển | Thời Gian Chờ (s) | Độ Trễ Hành Trình (s) | Hàng Đợi TB (xe) | Hàng Đợi Max (xe) | Thông Lượng (xe/h) | Phát Thải $\text{CO}_2$ (kg) | Chỉ Số Công Bằng (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Low Flow**<br>*(~565 xe/h)* | Fixed-Time | 28.4 ± 0.5 | 41.4 ± 0.6 | 4.2 ± 0.1 | 11 | 65.5 ± 8.6 | 8.3 ± 0.1 | 807.6 ± 249.0 |
| | Max-Pressure | 10.5 ± 0.6 | 16.3 ± 0.5 | 1.6 ± 0.1 | 6 | 41.0 ± 7.5 | 3.4 ± 0.1 | 557.5 ± 311.3 |
| | Q-Learning | 14.9 ± 2.3 | 20.3 ± 2.5 | 2.3 ± 0.3 | 9 | **93.6 ± 15.5** | 3.4 ± 0.4 | 567.8 ± 351.4 |
| | **DQN** | **4.5 ± 0.2** | **7.2 ± 0.3** | **0.6 ± 0.0** | **3** | 57.6 ± 8.4 | **2.1 ± 0.2** | **27.5 ± 9.2** |
| **S2: Balanced Med**<br>*(~1,394 xe/h)* | Fixed-Time | 30.0 ± 0.2 | 40.6 ± 0.2 | 10.7 ± 0.1 | 23 | 171.4 ± 12.1 | 21.8 ± 0.3 | 825.7 ± 80.1 |
| | Max-Pressure | 13.6 ± 0.9 | 20.3 ± 0.9 | 4.9 ± 0.3 | 12 | 95.0 ± 20.1 | 10.5 ± 0.3 | 607.7 ± 240.7 |
| | Q-Learning | 19.7 ± 2.3 | 25.9 ± 3.6 | 7.0 ± 0.8 | 18 | **254.9 ± 13.3** | 11.6 ± 1.2 | 528.3 ± 531.0 |
| | **DQN** | **7.1 ± 0.4** | **9.3 ± 0.4** | **2.6 ± 0.2** | **8** | 237.6 ± 35.0 | **6.1 ± 0.4** | **57.5 ± 18.8** |
| **S3: Congested Peak**<br>*(~2,450 xe/h)* | Fixed-Time | 29.0 ± 0.2 | 39.8 ± 0.2 | 19.1 ± 0.1 | 40 | 391.7 ± 16.4 | 40.6 ± 0.3 | 444.3 ± 32.2 |
| | Max-Pressure | 14.1 ± 0.3 | 20.2 ± 0.4 | 9.2 ± 0.3 | 19 | 168.5 ± 22.0 | 20.3 ± 0.6 | 231.5 ± 70.3 |
| | Q-Learning | 34.3 ± 7.8 | 45.7 ± 9.5 | 23.1 ± 5.2 | 56 | 473.0 ± 26.8 | 36.5 ± 7.9 | 776.5 ± 295.6 |
| | **DQN** | **10.1 ± 0.5** | **13.1 ± 0.5** | **6.6 ± 0.3** | **16** | **523.4 ± 40.8** | **13.8 ± 0.6** | **36.5 ± 15.6** |
| **S4: Asymmetric**<br>*(80% Trục Bắc-Nam)* | Fixed-Time | 30.2 ± 0.2 | 39.4 ± 0.3 | 17.2 ± 0.1 | 41 | 309.6 ± 16.3 | 36.7 ± 0.2 | 3082.5 ± 197.8 |
| | Max-Pressure | 12.6 ± 0.4 | 19.6 ± 0.6 | 7.2 ± 0.2 | 16 | 159.8 ± 26.8 | 16.4 ± 0.3 | 1657.3 ± 460.9 |
| | Q-Learning | 38.7 ± 13.8 | 54.3 ± 19.1 | 22.4 ± 8.1 | 53 | 351.4 ± 23.0 | 36.7 ± 12.5 | 2238.8 ± 1708.4 |
| | **DQN** | **8.3 ± 0.4** | **11.9 ± 0.5** | **4.7 ± 0.2** | **12** | **431.3 ± 38.3** | **10.8 ± 0.3** | **105.6 ± 51.5** |
| **S5: Wave Burst**<br>*(Xung kích 3,000 xe/h)* | Fixed-Time | 28.6 ± 0.1 | 39.3 ± 0.3 | 10.0 ± 0.1 | 33 | 190.8 ± 30.4 | 21.2 ± 0.2 | 558.0 ± 91.3 |
| | Max-Pressure | 13.4 ± 0.6 | 19.3 ± 0.6 | 4.7 ± 0.2 | 19 | 92.9 ± 13.3 | 10.5 ± 0.2 | 541.3 ± 241.3 |
| | Q-Learning | 22.3 ± 3.8 | 28.9 ± 4.9 | 7.9 ± 1.3 | 34 | **252.0 ± 27.4** | 12.3 ± 1.6 | 529.3 ± 330.1 |
| | **DQN** | **8.4 ± 0.3** | **11.9 ± 0.3** | **2.7 ± 0.1** | **16** | **252.0 ± 8.4** | **6.9 ± 0.3** | **29.9 ± 2.6** |

### 🔍 Phát Hiện Cốt Lõi (Key Insights):
1. **DQN đạt hiệu năng vượt trội toàn diện**:
   - Trong kịch bản ùn tắc cao điểm (S3), DQN cắt giảm **65.2% thời gian chờ** (từ 29.0s xuống 10.1s), tăng **33.6% thông lượng** (từ 391.7 lên 523.4 xe/h), và giảm **66.0% phát thải khí nhà kính $\text{CO}_2$** (từ 40.6 kg xuống 13.8 kg).
2. **Khả năng thích ứng bất đối xứng vượt trội**:
   - Khi trục Bắc - Nam chiếm 80% lưu lượng (S4), Fixed-Time lãng phí nghiêm trọng pha xanh cho trục phụ vắng xe. DQN và Max-Pressure tự động co giãn thời gian xanh linh hoạt, giúp chỉ số công bằng của DQN cải thiện **96.6%** (từ 3082.5s xuống 105.6s).
3. **Ý nghĩa thống kê khoa học**:
   - Kiểm định **One-way ANOVA** trên toàn bộ 5 kịch bản đều cho giá trị $p < 10^{-15}$, bác bỏ tuyệt đối giả thuyết vô hiệu ($H_0$).
   - Kiểm định **Welch's t-test** giữa DQN và Fixed-Time đạt độ tin cậy $p < 0.001$ với kích thước hiệu ứng Cohen's $d > 3.0$ (hiệu quả can thiệp ở mức rất lớn).

---

## 📁 Cấu Trúc Thư Mục Dự Án (Project Structure)

```text
da2/turn-1/
├── README.md                      # Tài liệu tổng quan Master của dự án
├── requirements.txt               # Danh mục thư viện Python phụ thuộc
├── intersection.sumocfg           # File cấu hình mô phỏng gốc của SUMO
├── conftest.py                    # Cấu hình Pytest fixture
│
├── net/                           # Phân hệ mạng lưới đường & thông số phương tiện
│   ├── build_network.py           # Script tự động tạo mạng ngã tư 4 hướng
│   ├── intersection.net.xml       # Mạng lưới đường hoàn chỉnh đã biên dịch
│   ├── mixed_vehicles.add.xml     # Định nghĩa thông số xe máy 70% và ô tô 30%
│   ├── intersection.nod.xml       # Định nghĩa tọa độ các nút giao
│   ├── intersection.edg.xml       # Định nghĩa các đoạn đường (edges) 3 làn vào, 2 làn ra
│   ├── intersection.con.xml       # Định nghĩa kết nối làn & quy tắc rẽ
│   └── intersection.tll.xml       # Định nghĩa 4 pha xanh và 4 pha vàng chuyển tiếp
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
│   └── sumo_env.py                # Wrapper TraCI chuẩn Gymnasium API (SumoIntersectionEnv)
│
├── controllers/                   # Phân hệ 4 thuật toán điều khiển đèn tín hiệu
│   ├── __init__.py
│   ├── base_controller.py        # Interface trừu tượng BaseTrafficController
│   ├── fixed_time.py             # Thuật toán Fixed-Time chu kỳ cố định (Webster)
│   ├── max_pressure.py           # Thuật toán Max-Pressure có trọng số quy đổi PCU
│   ├── q_learning.py             # Thuật toán Tabular Q-Learning (324 trạng thái)
│   └── dqn.py                    # Thuật toán Deep Q-Network (PyTorch DQN + Replay Buffer)
│
├── experiments/                   # Phân hệ huấn luyện & thực nghiệm quy mô lớn
│   ├── train_agents.py           # Script huấn luyện Q-Learning & DQN
│   └── run_benchmark.py          # Script chạy batch runner 100 simulation runs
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
│   ├── statistical_tests.json    # Kết quả kiểm định ANOVA và Welch's t-test
│   ├── summary_table.md          # Bảng tổng hợp định dạng Markdown
│   ├── summary_table.tex         # Bảng tổng hợp định dạng LaTeX booktabs
│   └── figures/                  # Bộ 5 biểu đồ độ phân giải cao phục vụ luận văn
│       ├── fig1_waiting_time_delay_comparison.png
│       ├── fig2_queue_length_distribution.png
│       ├── fig3_peak_queue_dynamics.png
│       ├── fig4_throughput_co2_tradeoff.png
│       └── fig5_rl_learning_curves.png
│
├── analysis/                      # Phân hệ phân tích dữ liệu & vẽ biểu đồ
│   ├── visualize.py              # Script vẽ 5 đồ thị chuẩn xuất bản
│   └── export_tables_and_stats.py# Script tính toán ANOVA, t-test & xuất bảng LaTeX
│
├── scripts/                       # Phân hệ công cụ thẩm định chất lượng & trực quan hóa
│   ├── run_gui.py                # Script chạy mô phỏng trực quan đồ họa (SUMO-GUI) kèm 4 thuật toán
│   └── verify_reproducibility.py # Script kiểm tra tính toàn vẹn và tái lập độc lập
│
├── tests/                         # Phân hệ kiểm thử tự động (Test Automation Suite)
│   ├── test_sumo_env.py          # Kiểm thử không gian hành động/quan sát, reset, step
│   └── test_controllers.py       # Kiểm thử logic ra quyết định của 4 bộ điều khiển
│
├── docs/                          # Phân hệ tài liệu thuyết trình bảo vệ
│   └── presentation_slides.md    # Bộ 18 slide thuyết trình bảo vệ đồ án (Marp format)
│
└── latex/                         # Phân hệ luận văn tốt nghiệp hoàn chỉnh
    ├── DoAn.pdf                  # Bản in PDF luận văn đồ án hoàn chỉnh (51 trang, 2.17 MB)
    ├── DoAn.tex                  # Tài liệu Master LaTeX
    ├── Danh_sach_tai_lieu_tham_khao.bib # 18 tài liệu tham khảo IEEE
    └── Chuong/                   # Toàn bộ 6 chương nội dung học thuật
        ├── 1_Gioi_thieu.tex
        ├── 2_Khao_sat.tex
        ├── 3_Cong_nghe.tex
        ├── 4_Ket_qua_thuc_nghiem.tex
        ├── 5_Giai_phap_dong_gop.tex
        └── 6_Ket_luan.tex
```

---

## 🎯 Tài Liệu Bảo Vệ & Báo Cáo Nghiệm Thu

1. **Luận văn Đồ án 2 bản hoàn chỉnh (PDF)**:
   - Đường dẫn: [latex/DoAn.pdf](file:///C:/DATA/01_Projects/da2/turn-1/latex/DoAn.pdf)
   - Dung lượng: 2.17 MB, 51 trang A4 chuẩn format Đại học Bách khoa Hà Nội.
2. **Slide Thuyết trình Bảo vệ Đồ án**:
   - Đường dẫn: [docs/presentation_slides.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.md)
   - Định dạng: Marp Presentation Markdown (18 slide chuẩn hóa, tích hợp đầy đủ công thức toán, biểu đồ và số liệu).
3. **Báo cáo nghiệm thu & Giao thức trao đổi nhóm**:
   - Thư mục giao tiếp nội bộ: [.messages/](file:///C:/DATA/01_Projects/da2/turn-1/.messages/)
   - Bản ghi nhớ nghiệm thu cuối cùng: [.messages/20261107_0500_qa_engineer_to_teamlead_final_delivery.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261107_0500_qa_engineer_to_teamlead_final_delivery.md)

---

## 📜 Giấy Phép (License)

Dự án này được phát triển phục vụ mục đích nghiên cứu học thuật và bảo vệ Đồ án 2 tại Khoa Toán - Tin, Đại học Bách khoa Hà Nội. Mã nguồn mở phát hành theo giấy phép **MIT License**.
