---
marp: true
theme: gaia
_class: lead
paginate: true
backgroundColor: #f8fafc
color: #1e293b
style: |
  section {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    font-size: 20px;
    padding: 35px 45px;
  }
  h1 {
    color: #0f172a;
    font-size: 30px;
    margin-bottom: 12px;
  }
  h2 {
    color: #1e40af;
    font-size: 24px;
    border-bottom: 2px solid #3b82f6;
    padding-bottom: 6px;
    margin-bottom: 14px;
  }
  h3 {
    color: #0369a1;
    font-size: 20px;
    margin-bottom: 8px;
  }
  p, li {
    font-size: 18px;
    line-height: 1.5;
  }
  table {
    font-size: 12px;
    border-collapse: collapse;
    width: 100%;
    margin-top: 8px;
  }
  th {
    background-color: #e2e8f0;
    color: #0f172a;
    padding: 5px 6px;
    border: 1px solid #cbd5e1;
    text-align: center;
  }
  td {
    padding: 4px 6px;
    border: 1px solid #e2e8f0;
    text-align: center;
  }
  .highlight {
    background-color: #fef08a;
    padding: 2px 5px;
    border-radius: 4px;
    font-weight: bold;
    color: #854d0e;
  }
  .box {
    background-color: #f1f5f9;
    border-left: 4px solid #3b82f6;
    padding: 10px 15px;
    border-radius: 0 8px 8px 0;
    margin-top: 10px;
    font-size: 17px;
  }
  footer {
    font-size: 12px;
    color: #64748b;
  }
---

<!-- Slide 1: Bìa Thuyết Trình -->
<div style="text-align: center; padding-top: 30px;">

### TRƯỜNG ĐẠI HỌC BÁCH KHOA HÀ NỘI
### KHOA TOÁN - TIN
***
# NGHIÊN CỨU & THỰC NGHIỆM ĐIỀU KHIỂN TÍN HIỆU GIAO THÔNG NGÃ TƯ HỖN HỢP (MIXED TRAFFIC) TRÊN SUMO VỚI 4 THUẬT TOÁN ĐIỀU KHIỂN

**BÁO CÁO BẢO VỆ ĐỒ ÁN 2**

<br/>

**Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt** — MSSV: **20237425**  
Lớp: Hệ thống thông tin quản lý K68  
**Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**  

*Hà Nội, Tháng 11/2026*
</div>

---

<!-- Slide 2: Đặt Vấn Đề & Thực Trạng Giao Thông Hỗn Hợp -->
## 1. Đặt Vấn Đề & Thực Trạng Giao Thông Hỗn Hợp

### Đặc thù giao thông tại các đô thị lớn ở Việt Nam (Hà Nội, TP.HCM):
* **Dòng phương tiện hỗn hợp cao (Mixed Traffic)**:
  * **Xe máy chiếm đa số (~70%)**, đan xen cùng ô tô con (~30%).
* **Hành vi phi làn (Non-lane-based Discipline)**:
  * Xe máy thường xuyên len lỏi, di chuyển song song trong cùng làn đường vật lý, tìm khe hở và tràn lên vạch dừng khi đèn đỏ.
* **Hậu quả của ùn tắc nút giao**:
  * Thời gian chờ đợi kéo dài, tốc độ lưu thông giảm sâu vào giờ cao điểm.
  * Thiệt hại kinh tế lớn và phát thải khí nhà kính ($\text{CO}_2$), bụi mịn gia tăng mạnh.

<div class="box">
👉 <b>Vấn đề then chốt</b>: Mô hình giao thông truyền thống giả định dòng xe đơn nhất (100% ô tô đi thẳng theo làn) hoàn toàn không phù hợp với thực tế ngã tư đô thị Việt Nam.
</div>

---

<!-- Slide 3: Hạn Chế Của Fixed-Time & Khoảng Trống Nghiên Cứu -->
## 2. Hạn Chế Fixed-Time & Khoảng Trống Nghiên Cứu

### Hạn chế cố hữu của điều khiển chu kỳ cố định (Fixed-Time):
* **Thiếu tính thích ứng thời gian thực**: Cài đặt thời gian xanh cố định định trước (theo Webster) dựa trên số liệu khảo sát tĩnh.
* **Lãng phí pha đèn xanh**: Khi lưu lượng thay đổi đột ngột hoặc dòng xe lệch trục (bất đối xứng), đèn xanh vẫn bật cho hướng vắng xe trong khi hướng đối diện kẹt cứng.
* **Hiện tượng tràn nút giao (Spillover)**: Khi hàng đợi vượt quá chiều dài làn tiếp cận, nút giao bị tắc nghẽn liên hoàn (deadlock).

### Khoảng trống nghiên cứu (Research Gap):
* Đa số nghiên cứu ứng dụng Học tăng cường (RL) trên thế giới sử dụng mạng lưới ô tô chuẩn (CityFlow, SUMO mặc định) **chưa kích hoạt mô hình làn phụ (Sublane Model)**.
* Chưa có nghiên cứu đối chứng quy mô lớn giữa **Fixed-Time, Adaptive (Max-Pressure), Tabular RL và Deep RL (DQN)** trên nút giao bất đối xứng trong điều kiện xe máy chiếm 70%.

---

<!-- Slide 4: Mục Tiêu & Đóng Góp Chính Của Đề Tài -->
## 3. Mục Tiêu & Đóng Góp Chính Của Đề Tài

### Mục tiêu đề tài:
1. **Mô hình hóa vi mô ngã tư bất đối xứng 4x2** phản ánh chân thực dòng xe máy len lỏi bằng mô hình **Sublane Model (SL2015)** trong SUMO.
2. **Hiện thực hóa 4 thuật toán điều khiển tín hiệu**: Fixed-Time, Max-Pressure (PCU), Tabular Q-Learning, Deep Q-Network (DQN).
3. **Thực hiện ma trận thực nghiệm 100 simulations** độc lập trên 5 kịch bản lưu lượng phức tạp và 5 random seeds.

### Đóng góp chính:
* **Đề xuất trọng số PCU trong Max-Pressure**: Quy đổi xe máy = 0.25 PCU, ô tô = 1.0 PCU giúp cân bằng áp lực chính xác trên 16 signal links.
* **Hàm thưởng tối ưu cho DQN**: Kết hợp độ dài hàng đợi và thời gian chờ tích lũy.
* **Kết quả thực nghiệm vượt trội**: DQN giảm **61.5% đến 84.6% thời gian chờ** (độ trễ rẽ giảm tới 88.7%), tăng **16.7% thông lượng**, giảm **61.5% phát thải $\text{CO}_2$** trong giờ cao điểm (ANOVA $p < 0.001$, Paired t-test $t = -60.03, p < 10^{-6}$, Cohen's $|d| = 38.83$).

---

<!-- Slide 5: Kiến Trúc Hệ Thống & Sublane Model -->
## 4. Kiến Trúc Hệ Thống & Mô Hình Sublane SL2015

```mermaid
flowchart LR
    SUMO["Eclipse SUMO 1.21+<br/>(--lateral-resolution 0.8m)"] <-->|TraCI API (dt=1s)| GymEnv["Gymnasium Env<br/>(SumoIntersectionEnv)"]
    GymEnv -->|State 30D| Agent["4 Controllers<br/>(FT, MP, QL, DQN)"]
    Agent -->|Action 0..3| GymEnv
    GymEnv --> Metrics["Metrics Engine<br/>(Waiting, Queue, Delay, CO2)"]
```

### Cấu hình vi mô Sublane Model SL2015:
* Kích hoạt cờ tham số: `--lateral-resolution 0.8` (cho phép chia làn đường vật lý 3.2m thành các dải phụ 0.8m).
* **Xe máy (70%)**: $1.9\text{m} \times 0.8\text{m}$, `latAlignment="arbitrary"`, khoảng cách ngang tối thiểu `minGapLat="0.2m"`, hệ số vượt dải `lcSublane="1.0"`.
* **Ô tô (30%)**: $4.5\text{m} \times 1.8\text{m}$, `latAlignment="center"`, `minGapLat="0.6m"`, `minGap=1.5m`.

---

<!-- Slide 6: Thiết Kế Ngã Tư & 5 Kịch Bản Lưu Lượng -->
## 5. Thiết Kế Ngã Tư Bất Đối Xứng & 5 Kịch Bản

* **Hình học nút giao bất đối xứng 4x2**:
  * **Trục chính Bắc - Nam (Đại lộ xuyên tâm)**: 4 làn vào / 4 làn ra mỗi hướng, bề rộng mặt cắt 12.8m, dải phân cách giữa 2.0m (Tỷ lệ rẽ: 55% thẳng, 30% phải, 15% trái).
  * **Trục phụ Đông - Tây (Đường gom)**: 2 làn vào / 2 làn ra mỗi hướng, bề rộng mặt cắt 6.4m (Tỷ lệ rẽ: 35% thẳng, 35% phải, 30% trái).
  * **Tỷ lệ phân bổ lưu lượng tổng**: Trục chính : Trục phụ = 2 : 1. Gồm **16 Signal Links** theo chiều kim đồng hồ (North: 5, East: 3, South: 5, West: 3).

### 5 Kịch bản lưu lượng giao thông:
1. **S1 - Low Flow (Thấp)**: ~565 xe/h, luồng xe thông thoáng.
2. **S2 - Balanced Medium (Trung bình)**: ~1,394 xe/h, trạng thái giao thông thường nhật.
3. **S3 - Congested Peak (Cao điểm)**: ~2,450 xe/h, tích tụ hàng đợi nhanh.
4. **S4 - Asymmetric (Bất đối xứng)**: 80% lưu lượng dồn vào trục Bắc - Nam (1,600 xe/h).
5. **S5 - Wave Burst (Sóng xung kích)**: Xung kích lưu lượng ~3,000 xe/h trong thời gian ngắn.

---

<!-- Slide 7: Thuật Toán 1: Fixed-Time Baseline -->
## 6. Thuật Toán 1: Fixed-Time Baseline (Webster)

* **Nguyên lý**: Luân chuyển tuần tự 4 pha đèn xanh độc lập xen kẽ 4 pha đèn vàng an toàn 3s (chuỗi state 16 ký tự điều khiển 16 signal links).
* **Thiết kế 8 trạng thái pha tín hiệu**:
  * Pha 0: Xanh đi thẳng Bắc - Nam (`GGGGrrrrGGGGrrrr`, $30\text{s}$) $\rightarrow$ Pha 1: Vàng ($3\text{s}$)
  * Pha 2: Xanh rẽ trái Bắc - Nam (`rrrrGrrrrrrrGrrr`, $20\text{s}$) $\rightarrow$ Pha 3: Vàng ($3\text{s}$)
  * Pha 4: Xanh đi thẳng Đông - Tây (`rrrrrGGrrrrrrGGr`, $30\text{s}$) $\rightarrow$ Pha 5: Vàng ($3\text{s}$)
  * Pha 6: Xanh rẽ trái Đông - Tây (`rrrrrrrGrrrrrrrG`, $20\text{s}$) $\rightarrow$ Pha 7: Vàng ($3\text{s}$)
* **Chu kỳ tổng**: $C = 30 + 3 + 20 + 3 + 30 + 3 + 20 + 3 = 112\text{s}$.
* **Hạn chế nghiêm trọng**: Tại kịch bản S4, phân bổ cứng nhắc khiến chỉ số bất công bằng (Fairness Index) vọt lên **1,879.0s**, xe trục chính bị giữ đỏ kéo dài.

---

<!-- Slide 8: Thuật Toán 2: Max-Pressure Cải Tiến PCU -->
## 7. Thuật Toán 2: Max-Pressure Cải Tiến Với Trọng Số PCU

* **Nguyên lý**: Điều khiển thích nghi phi tham số, chọn pha đèn có chênh lệch áp lực (Pressure) hàng đợi lớn nhất giữa làn vào và làn ra trên 16 links.
* **Công thức tính áp lực pha $m$**:
  $$P_m = \sum_{l \in In(m)} w_{\text{pcu}}(l) \cdot q(l) - \sum_{l' \in Out(m)} w_{\text{pcu}}(l') \cdot q(l')$$
* **Cải tiến trọng số PCU cho Mixed Traffic**:
  $$w_{\text{pcu}}(l) = 0.25 \times N_{\text{motorcycle}}(l) + 1.0 \times N_{\text{car}}(l)$$
  *(Xe máy chiếm $0.25$ diện tích quy đổi so với ô tô con tiêu chuẩn).*
* **Quy tắc chuyển pha**: $m^* = \arg\max_m P_m$.
  * Áp dụng thời gian xanh tối thiểu $t_{\text{min\_green}} = 10\text{s}$ để tránh đổi pha liên tục (flickering).
  * Kích hoạt pha vàng chuyển tiếp $3\text{s}$ bảo vệ an toàn.
  * Hiệu năng: Giảm 45.6% thời gian chờ ở S3 (14.1s vs 25.9s).

---

<!-- Slide 9: Thuật Toán 3: Tabular Q-Learning -->
## 8. Thuật Toán 3: Tabular Q-Learning (324 Trạng Thái)

* **Mô hình hóa MDP (Markov Decision Process)**:
  * **Trạng thái ($s$)**: Rời rạc hóa số lượng xe chờ trên 4 hướng vào thành 3 mức: Thấp ($0-5$), Trung bình ($6-15$), Cao ($>15$).
    $$\text{Không gian trạng thái} = 3^4 \text{ (hướng)} \times 4 \text{ (pha hiện tại)} = 324 \text{ trạng thái}.$$
  * **Hành động ($a$)**: Chọn 1 trong 4 pha đèn xanh $\{0, 1, 2, 3\}$.
* **Hàm phần thưởng (Reward)**:
  $$r_t = - \sum_{l \in \text{lanes}} \left( q_l + 0.1 \cdot w_l \right)$$
* **Quy tắc cập nhật Bellman**:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
  *(với $\alpha = 0.1$, $\gamma = 0.95$, $\epsilon$-greedy giảm dần từ $1.0$ xuống $0.05$).*
* **Hạn chế**: Bị bão hòa trạng thái khi tải cao do phân mức thô, không phân biệt được 16 xe hay 45 xe.

---

<!-- Slide 10: Thuật Toán 4: Deep Q-Network (DQN) -->
## 9. Thuật Toán 4: Deep Q-Network (PyTorch DQN)

* **Không gian trạng thái liên tục 30 chiều**:
  * 12 giá trị hàng đợi chuẩn hóa và 12 giá trị mật độ chiếm dụng (occupancy $[0, 1]$).
  * 4 giá trị one-hot biểu diễn pha đèn hiện tại.
  * 1 giá trị tỷ lệ xe máy tức thời $p_{\text{moto}} \in [0, 1]$ và 1 giá trị thời lượng pha ($t_{\text{elapsed}} / 60$).
* **Kiến trúc mạng Nơ-ron (MLP)**:
  $$\text{Input (30D)} \xrightarrow{\text{Linear}} \text{FC1 (128)} \xrightarrow{\text{ReLU}} \text{FC2 (64)} \xrightarrow{\text{ReLU}} \text{Output (4 Q-values)}$$
* **3 Kỹ thuật ổn định huấn luyện cốt lõi**:
  1. **Experience Replay Buffer**: Bộ nhớ $20,000$ bước, lấy mẫu mini-batch $64$.
  2. **Target Network ($\theta^-$)**: Cập nhật trọng số chậm sau mỗi $500$ steps.
  3. **Huber Loss (Smooth L1)**: Ngăn chặn bùng nổ gradient khi hàng đợi biến động lớn.

---

<!-- Slide 11: Thiết Kế Giao Thức Thực Nghiệm -->
## 10. Thiết Kế Giao Thức Thực Nghiệm (100 Simulations)

<div style="text-align: center;">

**MA TRẬN THỰC NGHIỆM ĐỐI CHỨNG TOÀN DIỆN**  
$4 \text{ Thuật toán} \times 5 \text{ Kịch bản lưu lượng} \times 5 \text{ Hạt giống ngẫu nhiên (Seeds)} = \mathbf{100 \text{ Lượt mô phỏng}}$  
*(Seeds độc lập: 42, 101, 202, 303, 404; Mỗi lượt chạy mô phỏng 1,000 giây SUMO; 0 va chạm, 0 teleport)*
</div>

### 6 Nhóm chỉ số đo đạc định lượng chuẩn hóa:
1. **Thời gian chờ trung bình (Average Waiting Time - s)**: Vận tốc $< 0.1\text{m/s}$.
2. **Độ trễ hành trình (Travel Delay - s)**: Chênh lệch thời gian thực tế so với vận tốc tự do.
3. **Độ dài hàng đợi (Queue Length - xe & PCU)**: Hàng đợi trung bình và đỉnh điểm.
4. **Thông lượng nút giao (Throughput - veh/h)**: Tổng số xe thoát qua ngã tư thành công.
5. **Môi trường & Năng lượng (Emissions & Fuel)**: Tổng phát thải $\text{CO}_2$ ($\text{kg}$) & nhiên liệu ($\text{L}$).
6. **Chỉ số công bằng (Directional Fairness Index - s)**: Độ lệch chuẩn thời gian chờ giữa 4 hướng.

---

<!-- Slide 12: Bảng Kết Quả So Sánh Tổng Hợp -->
## 11. Bảng So Sánh Kết Quả Tổng Hợp (Benchmark Summary)

| Kịch Bản | Thuật Toán | Waiting (s) | Delay (s) | Mean Q (xe) | Peak Q | Throughput | $\text{CO}_2$ (kg) | Fairness (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Low** | Fixed-Time | 29.7 ± 0.3 | 41.1 ± 0.3 | 4.5 ± 0.1 | 12 | 66.2 ± 8.3 | 8.9 ± 0.1 | 2091.6 ± 320.9 |
| | Max-Pressure | 9.4 ± 1.3 | 15.6 ± 1.2 | 1.5 ± 0.2 | 6 | 74.2 ± 9.7 | 3.6 ± 0.2 | 261.4 ± 89.5 |
| | Q-Learning | 15.8 ± 1.0 | 21.5 ± 1.1 | 2.5 ± 0.2 | 9 | 82.8 ± 20.8 | 4.1 ± 0.3 | 718.1 ± 367.9 |
| | **DQN** | <span class="highlight">4.6 ± 0.3</span> | <span class="highlight">7.4 ± 0.4</span> | <span class="highlight">0.7 ± 0.0</span> | <span class="highlight">4</span> | <span class="highlight">95.8 ± 12.1</span> | <span class="highlight">2.1 ± 0.2</span> | <span class="highlight">111.1 ± 50.2</span> |
| **S2: Med** | Fixed-Time | 26.6 ± 0.0 | 36.6 ± 0.3 | 9.7 ± 0.0 | 27 | 187.2 ± 16.9 | 19.6 ± 0.1 | 782.7 ± 103.8 |
| | Max-Pressure | 11.9 ± 0.4 | 18.5 ± 0.6 | 4.5 ± 0.1 | 12 | 108.7 ± 26.9 | 9.7 ± 0.2 | 349.0 ± 139.7 |
| | Q-Learning | 18.0 ± 3.9 | 23.4 ± 4.5 | 6.8 ± 1.4 | 21 | 265.0 ± 23.4 | 10.9 ± 1.9 | 410.8 ± 265.2 |
| | **DQN** | <span class="highlight">5.7 ± 0.2</span> | <span class="highlight">8.1 ± 0.4</span> | <span class="highlight">2.1 ± 0.1</span> | <span class="highlight">7</span> | 223.9 ± 15.4 | <span class="highlight">5.6 ± 0.1</span> | <span class="highlight">134.8 ± 88.5</span> |
| **S3: Peak**| Fixed-Time | 25.9 ± 0.3 | 35.8 ± 0.2 | 17.6 ± 0.2 | 41 | 409.7 ± 17.3 | 37.7 ± 0.2 | 1121.9 ± 62.2 |
| | Max-Pressure | 14.1 ± 0.6 | 20.7 ± 0.8 | 9.9 ± 0.4 | 21 | 205.2 ± 23.6 | 21.7 ± 0.6 | 567.5 ± 138.9 |
| | Q-Learning | 33.7 ± 2.2 | 46.2 ± 3.4 | 23.9 ± 1.6 | 58 | 442.1 ± 47.6 | 39.0 ± 2.7 | 817.0 ± 495.5 |
| | **DQN** | <span class="highlight">10.0 ± 0.5</span> | <span class="highlight">14.2 ± 0.8</span> | <span class="highlight">6.8 ± 0.3</span> | <span class="highlight">15</span> | <span class="highlight">478.1 ± 39.1</span> | <span class="highlight">14.5 ± 0.7</span> | <span class="highlight">102.3 ± 27.5</span> |
| **S4: Asym**| Fixed-Time | 27.1 ± 0.2 | 37.6 ± 0.2 | 15.2 ± 0.1 | 43 | 306.0 ± 22.3 | 32.6 ± 0.2 | 1879.0 ± 127.6 |
| | Max-Pressure | 12.1 ± 0.7 | 18.4 ± 0.8 | 6.9 ± 0.4 | 18 | 162.0 ± 22.5 | 16.0 ± 0.8 | 1014.4 ± 380.2 |
| | Q-Learning | 26.2 ± 8.8 | 35.6 ± 11.2 | 15.1 ± 5.2 | 40 | 399.6 ± 18.4 | 24.8 ± 7.1 | 842.3 ± 481.3 |
| | **DQN** | <span class="highlight">7.6 ± 0.5</span> | <span class="highlight">10.8 ± 0.7</span> | <span class="highlight">4.3 ± 0.2</span> | <span class="highlight">13</span> | 391.0 ± 17.6 | <span class="highlight">10.2 ± 0.4</span> | <span class="highlight">67.7 ± 16.3</span> |
| **S5: Burst**| Fixed-Time | 29.1 ± 0.2 | 38.3 ± 0.1 | 10.8 ± 0.1 | 34 | 197.3 ± 18.9 | 22.6 ± 0.3 | 979.4 ± 120.6 |
| | Max-Pressure | 14.3 ± 0.9 | 20.6 ± 0.8 | 5.4 ± 0.4 | 22 | 113.0 ± 22.6 | 12.0 ± 0.8 | 471.2 ± 154.9 |
| | Q-Learning | 27.1 ± 1.4 | 36.2 ± 2.8 | 10.5 ± 0.6 | 35 | 266.4 ± 39.0 | 16.5 ± 0.9 | 965.3 ± 770.4 |
| | **DQN** | <span class="highlight">10.7 ± 0.5</span> | <span class="highlight">14.5 ± 0.9</span> | <span class="highlight">3.9 ± 0.1</span> | <span class="highlight">17</span> | 262.1 ± 16.6 | <span class="highlight">8.2 ± 0.2</span> | <span class="highlight">87.6 ± 29.2</span> |

---

<!-- Slide 13: Đồ Thị Trực Quan Hóa 1 & 2 (Hình 6 & 7) -->
## 12. Trực Quan Hóa: Thời Gian Chờ & Động Thái Hàng Đợi (Hình 6 & 7)

### Hình 6: So sánh Thời gian chờ (CI 95%) | Hình 7: Động thái hàng đợi thời gian thực S3
* **Hình 6**: DQN giảm từ **61.5% đến 84.6% thời gian chờ** so với Fixed-Time trên mọi mức tải. Khoảng tin cậy 95% của DQN cực hẹp (tại S3 là $[9.34, 10.58]\text{s}$), chứng minh tính ổn định cao trước tính ngẫu nhiên của dòng xe.
* **Hình 7**: Trong kịch bản cao điểm S3 ($2,450\text{ xe/h}$), Fixed-Time để hàng đợi dồn ứ đạt đỉnh 41 xe tiệm cận tràn nút giao. Ngược lại, DQN giữ hàng đợi trung bình phẳng ở mức đáy ($6.8$ xe, đỉnh không quá 15 xe). Đường PCU luôn nằm dưới số xe nhờ hệ số $0.25$ của xe máy.

<div class="box">
📌 <i>Minh chứng thực nghiệm</i>: DQN giữ hàng đợi trung bình dưới 7 xe ngay cả trong giờ cao điểm S3, triệt tiêu nguy cơ tắc nghẽn dây chuyền.
</div>

---

<!-- Slide 14: Đồ Thị Trực Quan Hóa 3 & 4 (Hình 8 & 9) -->
## 13. Trực Quan Hóa: Phân Rã Khí Thải & Radar Đa Mục Tiêu (Hình 8 & 9)

### Hình 8: Phân rã phát thải $\text{CO}_2$ và tiêu thụ nhiên liệu (Xe máy vs Ô tô):
* Dù xe máy chiếm 70% số lượng, việc dừng - khởi động liên tục dưới chu kỳ Fixed-Time khiến xe máy thải ra $24.0\text{kg } \text{CO}_2$ tại S3.
* DQN giúp dòng xe máy lưu thông trôi chảy, cắt giảm phát thải xe máy xuống $9.3\text{kg}$ và ô tô xuống $5.2\text{kg}$, tổng nhiên liệu giảm từ $12.03\text{L}$ xuống $4.63\text{L}$ (tiết kiệm $61.7\%$).

### Hình 9: Biểu đồ radar 6 trục đánh giá toàn diện:
* Khi chuẩn hóa cả 6 trục kỹ thuật, đa giác của DQN co hẹp tối ưu về phía tâm ở các trục chi phí (thời gian chờ, độ trễ, hàng đợi, phát thải, bất công bằng) và mở rộng tối đa ở trục thông lượng.
* **Khẳng định vị thế tối ưu Pareto vượt trội** so với Fixed-Time, Max-Pressure và Q-Learning.

---

<!-- Slide 15: Kiểm Định Ý Nghĩa Thống Kê Khoa Học -->
## 14. Kiểm Định Ý Nghĩa Thống Kê Khoa Học

Để khẳng định tính tin cậy học thuật và bác bỏ yếu tố ngẫu nhiên, đề tài áp dụng 2 bài kiểm định thống kê chuẩn mực:

1. **Kiểm định Phân tích phương sai một yếu tố (One-Way ANOVA)**:
   * So sánh phương sai giữa 4 nhóm thuật toán trên từng kịch bản.
   * **Kết quả**: Giá trị $p < 0.001$ và $F > 24.82$ trên toàn bộ 5 kịch bản lưu lượng (S1: $F = 852.61, p = 7.42 \times 10^{-18}$; S5: $F = 559.04, p = 2.11 \times 10^{-16}$).
   * $\Rightarrow$ **Bác bỏ hoàn toàn giả thuyết vô hiệu $H_0$**; sự khác biệt về hiệu năng là có ý nghĩa thống kê thực chất.

2. **Kiểm định Paired Student's t-test (DQN vs Fixed-Time)**:
   * Ghép cặp qua 5 random seeds trong kịch bản cao điểm S3: $t = -60.03$, $p = 4.61 \times 10^{-7} < 10^{-6}$.
   * Kích thước hiệu ứng chuẩn hóa **Cohen's $|d| = 38.83 \gg 0.8$** (Mức độ tác động đặc biệt lớn - Huge effect size).

---

<!-- Slide 16: Đóng Góp Nổi Bật & Cơ Chế Kỹ Thuật Giao Thông -->
## 15. Đóng Góp Nổi Bật & Cơ Chế Kỹ Thuật Giao Thông

### 1. Cơ chế cấp quyền ưu tiên động (Dynamic Priority) cho trục chính:
* Trục chính Bắc - Nam nhận gấp đôi lưu lượng (4 làn vào / 4 làn ra). Khi hàng đợi dồn đến, Max-Pressure (hàm áp lực PCU) và DQN (vector 30D) tự động kéo dài pha xanh trục chính, không phân bổ cứng nhắc 50/50 như Fixed-Time.
* Tại kịch bản S4, DQN hạ **Fairness Index từ $1,879.0\text{s}$ xuống $67.7\text{s}$ (cải thiện $96.4\%$)**, vừa ưu tiên đại lộ vừa chèn pha xanh 10-15s xả sạch nhánh phụ.

### 2. Tận dụng 16 sublanes ảo giải phóng xe máy:
* Mặt cắt đại lộ 12.8m tạo 16 dải phụ 0.8m. Nhờ đặc tính len lỏi (`minGapLat=0.2m`), 8 đến 12 xe máy có thể dàn hàng ngang cùng lúc vượt qua vạch dừng khi bật đèn xanh, giải tỏa áp lực tức thời cực nhanh mà không gây nghẽn trục phụ.

---

<!-- Slide 17: Kết Luận & Hướng Phát Triển -->
## 16. Kết Luận & Hướng Phát Triển

### Kết luận:
1. Đã xây dựng thành công môi trường mô phỏng vi mô ngã tư bất đối xứng 4x2 hỗn hợp (70% xe máy) trên SUMO kết hợp Sublane Model SL2015.
2. Kiểm chứng định lượng toàn diện 4 thuật toán:
   * **Fixed-Time**: Chỉ phù hợp tải tĩnh; dễ sụp đổ khi tải cao hoặc lệch trục.
   * **Max-Pressure (PCU)**: Giải pháp thích nghi phi tham số hiệu quả cao, tính toán < 5ms, sẵn sàng triển khai thực địa.
   * **DQN**: Cho hiệu năng tối ưu toàn diện nhất về thời gian chờ, thông lượng, $\text{CO}_2$ và độ công bằng.

### Hướng phát triển trong tương lai:
* **Mở rộng Đa nút giao (MARL)**: Ứng dụng MAPPO/QMIX đồng bộ tín hiệu làn sóng xanh (Green Wave) cho hành lang nhiều ngã tư.
* **Tích hợp Camera AI thực tế (Sim-to-Real)**: Kết hợp YOLO nhận diện mật độ xe máy theo thời gian thực làm đầu vào cho mô hình ONNX DQN.
* **Ưu tiên giao thông công cộng**: Tích hợp Transit Signal Priority (TSP) cho xe buýt qua Action Masking.

---

<!-- Slide 18: Lời Cảm Ơn & Q&A -->
<div style="text-align: center; padding-top: 50px;">

# XIN TRÂN TRỌNG CẢM ƠN!

Em xin bày tỏ lòng biết ơn sâu sắc tới **TS. Đặng Hữu Tú** đã tận tình định hướng, chỉ bảo và đồng hành cùng em trong suốt quá trình nghiên cứu và hoàn thành đồ án.

Em xin chân thành cảm ơn các **Thầy/Cô trong Hội đồng Chấm Đồ án** đã dành thời gian theo dõi và đánh giá.

***

### PHIÊN HỎI ĐÁP & THẢO LUẬN (Q&A)
*Kính mời quý Thầy/Cô trong Hội đồng đặt câu hỏi và đóng góp ý kiến.*

<br/>

**Sinh viên**: Vũ Nguyễn Quốc Đạt — MSSV: 20237425  
Khoa Toán - Tin, Trường Đại học Bách khoa Hà Nội
</div>
