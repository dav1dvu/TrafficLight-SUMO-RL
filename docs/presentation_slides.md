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
* **Kết quả thực nghiệm vượt trội**: DQN giảm **44.1% đến 70.9% thời gian chờ** (duy trì thông lượng đỉnh **2,466.7 veh/h** và giảm **17.0% phát thải $\text{CO}_2$** ở cao điểm S3; ANOVA 42/45 phép kiểm định $p < 0.001$, Paired t-test S3 $t = -49.19$, Cohen's $|d| = 26.84$). Semi-MDP Q-Learning (144 trạng thái) cũng cắt giảm **35.5% đến 47.8%** thời gian chờ trên toàn bộ 5 kịch bản.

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
* **Hạn chế nghiêm trọng**: Tại kịch bản S4 (80% N-S), phân bổ cứng nhắc 50/50 khiến xe trục chính phải chờ tới **25.9s**, lãng phí pha xanh cho nhánh phụ vắng xe dù chỉ số công bằng danh nghĩa thấp ($2.9\text{s}$).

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
  * Áp dụng thời gian xanh tối thiểu $t_{\text{min\_green}} = 15\text{s}$ theo chuẩn QCVN để tránh đổi pha liên tục (flickering).
  * Kích hoạt pha vàng chuyển tiếp $3\text{s}$ bảo vệ an toàn.
  * Hiệu năng: Giảm 41.1% thời gian chờ ở S3 (14.5s vs 24.6s).

---

<!-- Slide 9: Thuật Toán 3: Tabular Q-Learning -->
## 8. Thuật Toán 3: Semi-MDP Tabular Q-Learning (144 Trạng Thái)

* **Mô hình hóa Semi-MDP đồng trục theo pha**:
  * **Trạng thái tương đối ($s$)**: Mã hóa pha hiện hành $p_{\text{curr}} \in \{0..3\}$, pha áp lực cao nhất $p_{\max} \in \{0..3\}$ (theo PCU), mức hàng đợi pha hiện hành (3 mức) và khoảng cách áp lực $\Delta q$ ($\le 0.5, \le 1.75, > 1.75$ PCU).
    $$\text{Không gian trạng thái} = 4 \times 4 \times 3 \times 3 = 144 \text{ trạng thái}.$$
  * **Hành động ($a$)**: Chọn 1 trong 4 pha đèn xanh $\{0, 1, 2, 3\}$.
* **Cập nhật Semi-MDP Bellman & mặt nạ lượt thăm**:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha_{\text{eff}}(s) \left[ r + \gamma^{\Delta t / 5} \max_{a': N(s', a')>0} Q(s', a') - Q(s, a) \right]$$
  *(với $\alpha_{\text{eff}}(s) = \max(0.02, \frac{0.2}{1+0.005 N(s)})$, $\gamma = 0.98$, mặt nạ lượt thăm khử bẫy $Q=0$)*.
* **Hiệu năng & Đánh đổi**: Giảm **35.5%–47.8%** thời gian chờ so với Fixed-Time (13.5s S4, 15.2s S3), song vẫn bị giới hạn bởi rời rạc hóa 3 mức khi so với DQN 30 chiều.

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
| **S1: Low** | Fixed-Time | 28.1 ± 0.3 | 35.5 ± 0.4 | 4.3 ± 0.1 | 12 | 557.3 ± 1.6 | 18.4 ± 0.1 | 5.3 ± 0.4 |
| | Max-Pressure | 8.6 ± 0.6 | <span class="highlight">11.9 ± 0.6</span> | 1.9 ± 0.1 | <span class="highlight">6</span> | 558.0 ± 2.5 | 12.8 ± 0.2 | 6.2 ± 0.9 |
| | Q-Learning | 15.8 ± 0.9 | 20.4 ± 1.0 | 3.2 ± 0.1 | 7 | 551.5 ± 1.6 | 14.8 ± 0.4 | 4.2 ± 0.4 |
| | **DQN** | <span class="highlight">8.2 ± 0.8</span> | 13.6 ± 1.0 | <span class="highlight">1.9 ± 0.1</span> | 6 | <span class="highlight">558.7 ± 1.6</span> | <span class="highlight">12.5 ± 0.4</span> | <span class="highlight">2.2 ± 1.6</span> |
| **S2: Med** | Fixed-Time | 24.9 ± 0.1 | 30.6 ± 0.2 | 9.5 ± 0.0 | 27 | 1311.8 ± 2.0 | 41.2 ± 0.1 | <span class="highlight">3.2 ± 0.1</span> |
| | Max-Pressure | <span class="highlight">12.1 ± 0.5</span> | 16.8 ± 1.0 | <span class="highlight">6.1 ± 0.2</span> | <span class="highlight">14</span> | 1307.5 ± 10.9 | <span class="highlight">31.9 ± 0.6</span> | 5.5 ± 0.6 |
| | Q-Learning | 15.0 ± 1.3 | 23.6 ± 4.0 | 7.2 ± 0.3 | 18 | <span class="highlight">1324.1 ± 16.4</span> | 33.9 ± 0.9 | 7.7 ± 1.4 |
| | **DQN** | 12.7 ± 0.2 | <span class="highlight">16.5 ± 0.6</span> | 6.4 ± 0.1 | 16 | 1319.0 ± 3.2 | 33.3 ± 0.2 | 4.3 ± 0.6 |
| **S3: Peak**| Fixed-Time | 24.6 ± 0.3 | 30.9 ± 0.4 | 16.8 ± 0.2 | 41 | 2465.3 ± 1.6 | 78.0 ± 0.4 | <span class="highlight">2.2 ± 0.1</span> |
| | Max-Pressure | 14.5 ± 0.2 | 18.8 ± 0.3 | 13.1 ± 0.2 | <span class="highlight">25</span> | 2463.8 ± 17.8 | 65.3 ± 0.8 | 6.3 ± 0.6 |
| | Q-Learning | 15.2 ± 0.7 | 22.3 ± 1.1 | 13.5 ± 0.4 | 28 | 2462.4 ± 41.9 | 66.0 ± 0.7 | 5.8 ± 0.4 |
| | **DQN** | <span class="highlight">13.8 ± 0.5</span> | <span class="highlight">17.9 ± 0.6</span> | <span class="highlight">12.3 ± 0.4</span> | 25 | <span class="highlight">2466.7 ± 3.0</span> | <span class="highlight">64.8 ± 0.8</span> | 5.5 ± 0.2 |
| **S4: Asym**| Fixed-Time | 25.9 ± 0.1 | 32.6 ± 0.1 | 14.4 ± 0.1 | 43 | 1976.4 ± 2.5 | 65.2 ± 0.1 | <span class="highlight">2.9 ± 0.2</span> |
| | Max-Pressure | 13.5 ± 0.8 | 19.4 ± 1.3 | 9.9 ± 0.4 | <span class="highlight">20</span> | 1992.2 ± 17.0 | 51.0 ± 0.8 | 12.2 ± 0.9 |
| | Q-Learning | 13.5 ± 0.1 | 19.9 ± 0.2 | 10.4 ± 0.1 | 20 | 1986.5 ± 1.6 | <span class="highlight">50.7 ± 0.2</span> | 11.3 ± 0.4 |
| | **DQN** | <span class="highlight">13.2 ± 0.2</span> | <span class="highlight">17.5 ± 0.4</span> | <span class="highlight">9.8 ± 0.2</span> | 22 | <span class="highlight">2008.8 ± 8.1</span> | 51.6 ± 0.6 | 9.8 ± 0.7 |
| **S5: Burst**| Fixed-Time | 27.8 ± 0.2 | 33.0 ± 0.1 | 10.7 ± 0.1 | 34 | 1360.8 ± 0.0 | 46.0 ± 0.3 | 3.2 ± 0.4 |
| | Max-Pressure | 14.6 ± 1.3 | 19.9 ± 2.2 | 6.8 ± 0.4 | 23 | <span class="highlight">1380.2 ± 3.2</span> | 36.5 ± 0.6 | 4.5 ± 1.6 |
| | Q-Learning | 18.0 ± 1.7 | 23.8 ± 2.3 | 8.4 ± 0.5 | 27 | 1372.3 ± 6.4 | 39.0 ± 0.9 | 5.3 ± 0.9 |
| | **DQN** | <span class="highlight">14.1 ± 0.8</span> | <span class="highlight">17.9 ± 1.2</span> | <span class="highlight">6.7 ± 0.3</span> | <span class="highlight">22</span> | 1377.4 ± 2.0 | <span class="highlight">36.4 ± 0.6</span> | <span class="highlight">2.5 ± 0.8</span> |

---

<!-- Slide 13: Đồ Thị Trực Quan Hóa 1 & 2 (Hình 6 & 7) -->
## 12. Trực Quan Hóa: Thời Gian Chờ & Động Thái Hàng Đợi (Hình 6 & 7)

### Hình 6: So sánh Thời gian chờ (CI 95%) | Hình 7: Động thái hàng đợi thời gian thực S3
* **Hình 6**: DQN giảm từ **44.1% đến 70.9% thời gian chờ** (Q-Learning giảm **35.5%–47.8%**) so với Fixed-Time trên mọi mức tải. Khoảng tin cậy 95% của DQN cực hẹp (tại S3 là $[13.17, 14.37]\text{s}$), chứng minh tính ổn định cao.
* **Hình 7**: Trong kịch bản cao điểm S3 ($2,450\text{ xe/h}$), Fixed-Time để hàng đợi đạt đỉnh 41 xe. Ngược lại, DQN (đỉnh 25 xe, TB $12.3$ xe), Max-Pressure (đỉnh 25 xe) và Q-Learning Semi-MDP (đỉnh 28 xe) giữ hàng đợi ổn định. Đường PCU luôn nằm dưới số xe nhờ hệ số $0.25$ của xe máy.

<div class="box">
📌 <i>Minh chứng thực nghiệm</i>: Ba thuật toán thích nghi giữ đỉnh hàng đợi dưới 28 xe (DQN đạt 12.3 xe trung bình) ngay cả trong giờ cao điểm S3.
</div>

---

<!-- Slide 14: Đồ Thị Trực Quan Hóa 3 & 4 (Hình 8 & 9) -->
## 13. Trực Quan Hóa: Phân Rã Khí Thải & Radar Đa Mục Tiêu (Hình 8 & 9)

### Hình 8: Phân rã phát thải $\text{CO}_2$ và tiêu thụ nhiên liệu (Xe máy vs Ô tô):
* Dù xe máy chiếm 70% số lượng, việc dừng - khởi động liên tục dưới chu kỳ Fixed-Time khiến tổng phát thải $\text{CO}_2$ lên tới $78.0\text{ kg}$ tại S3 ($65.2\text{ kg}$ tại S4).
* DQN hạ tổng phát thải xuống $64.8\text{ kg}$ ở S3 (tiết kiệm $17.0\%$), $12.5\text{ kg}$ ở S1 ($-32.1\%$), và Q-Learning đạt $50.7\text{ kg}$ ở S4 ($-22.2\%$).

### Hình 9: Biểu đồ radar 6 trục đánh giá toàn diện:
* Khi chuẩn hóa cả 6 trục kỹ thuật, đa giác của DQN co hẹp tối ưu về phía tâm ở các trục chi phí (thời gian chờ, độ trễ, hàng đợi, phát thải) và giữ thông lượng tối đa ở trục thông lượng.
* **Khẳng định vị thế tối ưu Pareto vượt trội** so với Fixed-Time, đồng thời vượt nhẹ Max-Pressure và Q-Learning.

---

<!-- Slide 15: Kiểm Định Ý Nghĩa Thống Kê Khoa Học -->
## 14. Kiểm Định Ý Nghĩa Thống Kê Khoa Học

Để khẳng định tính tin cậy học thuật và bác bỏ yếu tố ngẫu nhiên, đề tài áp dụng 2 bài kiểm định thống kê chuẩn mực:

1. **Kiểm định Phân tích phương sai một yếu tố (One-Way ANOVA)**:
   * So sánh phương sai giữa 4 nhóm thuật toán trên toàn bộ 45 cặp (5 kịch bản $\times$ 9 chỉ số).
   * **Kết quả**: **42/45 cặp đạt $p < 0.001$**; riêng chỉ số thời gian chờ đạt $F \in [153.80, 1170.20]$ với $p < 10^{-11}$ (S1: $F = 870.28$, S4: $F = 1170.20$, S5: $F = 153.80$).
   * $\Rightarrow$ **Bác bỏ giả thuyết vô hiệu $H_0$**; sự khác biệt về hiệu năng là có ý nghĩa thống kê thực chất.

2. **Kiểm định Paired Student's t-test (DQN & Q-Learning vs Fixed-Time)**:
   * Ghép cặp qua 5 random seeds ở kịch bản S3 (Wait Time): DQN đạt $t = -49.19, p = 1.02 \times 10^{-6}$, Cohen's $|d| = 26.84$; Q-Learning đạt $t = -47.49, p = 1.18 \times 10^{-6}$, $|d| = 18.50$ (và ở S4: $|d| = 89.49$).
   * Cả hai đều vượt xa ngưỡng hiệu ứng lớn $|d| > 0.8$.

---

<!-- Slide 16: Đóng Góp Nổi Bật & Cơ Chế Kỹ Thuật Giao Thông -->
## 15. Đóng Góp Nổi Bật & Cơ Chế Kỹ Thuật Giao Thông

### 1. Cơ chế cấp quyền ưu tiên động (Dynamic Priority) cho trục chính:
* Trục chính Bắc - Nam nhận gấp đôi lưu lượng (4 làn vào / 4 làn ra). Khi hàng đợi dồn đến, cả 3 thuật toán thích nghi (DQN, Max-Pressure và Semi-MDP Q-Learning) đều tự động kéo dài pha xanh trục chính thay vì chia cứng 50/50 như Fixed-Time ($25.9\text{s}$ chờ).
* Tại kịch bản S4, DQN hạ thời gian chờ xuống **$13.2\text{s}$** ($-49.1\%$) và giữ độ lệch chuẩn giữa các hướng thấp nhất trong nhóm thích nghi (**$9.8\text{s}$** vs $12.2\text{s}$ của Max-Pressure).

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
