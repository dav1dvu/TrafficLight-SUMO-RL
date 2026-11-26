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
* **Kết quả thực nghiệm**: DQN giảm **39.7% đến 54.9%** thời gian chờ (dẫn đầu S2 `14.7s` và S1 `12.0s`, giảm **17.6% phát thải $\text{CO}_2$** ở S3), Max-Pressure dẫn đầu S3 `16.4s` (-41.3%), S4 `13.1s` (-50.4%) và S5 `15.1s` (-47.3%); ANOVA **39/45** phép thử $p < 0.05$ (**34/45** $p < 0.001$), Paired t-test S3 DQN $t = -19.41$, $|d| = 9.36$. Semi-MDP Q-Learning (144 trạng thái) cũng cắt giảm **33.6% đến 42.8%** thời gian chờ trên 5 kịch bản đa seed.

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

### 5 Kịch bản lưu lượng giao thông (5 seeds luồng Poisson độc lập):
1. **S1 - Low Flow (Thấp)**: ~600 xe/h, luồng xe thông thoáng.
2. **S2 - Medium Flow (Trung bình)**: ~1,400 xe/h, trạng thái giao thông thường nhật.
3. **S3 - Peak Congested (Cao điểm)**: ~2,400 xe/h, tích tụ hàng đợi nhanh.
4. **S4 - Asymmetric (Bất đối xứng)**: 80% lưu lượng dồn vào trục Bắc - Nam (2,000 xe/h).
5. **S5 - Wave Burst (Sóng xung kích)**: Nền 800 xe/h xen kẽ hai đợt xung kích 3,000 xe/h.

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
* **Hạn chế nghiêm trọng**: Tại kịch bản S4 (80% N-S), phân bổ cứng nhắc 50/50 khiến xe trục chính phải chờ tới **26.4s**, lãng phí pha xanh cho nhánh phụ vắng xe dù chỉ số công bằng danh nghĩa thấp ($2.2\text{s}$).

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
  * Hiệu năng: Giảm **41.3%–54.8%** thời gian chờ (dẫn đầu S3 với 16.4s vs 27.9s, S4 13.1s, S5 15.1s).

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
* **Hiệu năng & Đánh đổi**: Giảm **33.6%–42.8%** thời gian chờ so với Fixed-Time (17.7s S1, 16.9s S2, 17.8s S3, 15.1s S4, 18.1s S5), song vẫn bị giới hạn bởi rời rạc hóa 3 mức khi so với DQN 30 chiều.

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
| **S1: Low** | Fixed-Time | 26.6 ± 1.8 | 36.9 ± 2.2 | 4.1 ± 0.2 | 12 | 566.6 ± 12.1 | 18.0 ± 0.4 | 3.7 ± 1.0 |
| | Max-Pressure | 12.0 ± 1.5 | <span class="highlight">19.7 ± 1.8</span> | 2.3 ± 0.3 | <span class="highlight">6</span> | 573.8 ± 13.8 | <span class="highlight">13.7 ± 0.7</span> | 6.7 ± 0.6 |
| | Q-Learning | 17.7 ± 2.7 | 26.2 ± 3.7 | 3.4 ± 0.5 | 8 | 568.8 ± 16.7 | 15.3 ± 0.7 | 7.0 ± 3.5 |
| | **DQN** | <span class="highlight">12.0 ± 2.1</span> | 19.9 ± 2.7 | <span class="highlight">2.3 ± 0.4</span> | 7 | <span class="highlight">576.7 ± 14.9</span> | 13.8 ± 0.8 | <span class="highlight">1.9 ± 1.1</span> |
| **S2: Med** | Fixed-Time | 27.7 ± 1.2 | 38.6 ± 2.0 | 10.1 ± 0.7 | 24 | 1329.1 ± 48.3 | 43.3 ± 2.0 | 3.7 ± 1.7 |
| | Max-Pressure | 15.7 ± 1.5 | 23.6 ± 1.4 | 7.1 ± 0.7 | 16 | 1337.0 ± 55.8 | 35.0 ± 2.5 | 5.0 ± 1.3 |
| | Q-Learning | 16.9 ± 1.1 | 25.3 ± 1.4 | 7.9 ± 0.7 | 18 | 1338.5 ± 60.0 | 35.8 ± 2.3 | 6.6 ± 1.4 |
| | **DQN** | <span class="highlight">14.7 ± 1.5</span> | <span class="highlight">22.0 ± 1.2</span> | <span class="highlight">6.7 ± 0.5</span> | <span class="highlight">15</span> | <span class="highlight">1339.2 ± 48.4</span> | <span class="highlight">34.3 ± 1.5</span> | <span class="highlight">3.5 ± 0.8</span> |
| **S3: Peak**| Fixed-Time | 27.9 ± 1.5 | 38.1 ± 1.5 | 17.4 ± 0.8 | 38 | 2320.6 ± 122.9 | 77.6 ± 2.8 | <span class="highlight">3.4 ± 1.7</span> |
| | **Max-Pressure** | <span class="highlight">16.4 ± 0.7</span> | <span class="highlight">23.9 ± 0.9</span> | <span class="highlight">12.7 ± 0.6</span> | <span class="highlight">25</span> | 2334.2 ± 121.0 | <span class="highlight">63.4 ± 2.5</span> | 5.7 ± 1.6 |
| | Q-Learning | 17.8 ± 1.0 | 25.5 ± 1.2 | 13.9 ± 1.0 | 29 | 2329.2 ± 114.6 | 64.9 ± 3.3 | 5.6 ± 0.7 |
| | DQN | 16.8 ± 0.7 | 24.4 ± 1.0 | 12.8 ± 0.3 | 27 | <span class="highlight">2335.0 ± 111.9</span> | 63.9 ± 2.3 | 5.5 ± 0.5 |
| **S4: Asym**| Fixed-Time | 26.4 ± 0.5 | 36.7 ± 0.8 | 13.4 ± 0.6 | 38 | 1931.0 ± 30.3 | 62.2 ± 1.7 | <span class="highlight">2.2 ± 1.1</span> |
| | **Max-Pressure** | <span class="highlight">13.1 ± 0.8</span> | 21.0 ± 0.8 | <span class="highlight">8.7 ± 0.7</span> | <span class="highlight">20</span> | <span class="highlight">1944.0 ± 37.8</span> | <span class="highlight">47.8 ± 1.9</span> | 11.8 ± 1.8 |
| | Q-Learning | 15.1 ± 1.3 | 22.7 ± 1.2 | 10.2 ± 0.7 | 22 | 1936.1 ± 52.0 | 50.2 ± 1.4 | 9.1 ± 1.9 |
| | DQN | 13.6 ± 0.8 | <span class="highlight">20.8 ± 0.6</span> | 8.9 ± 0.6 | 21 | 1932.5 ± 50.5 | 48.9 ± 1.8 | 9.3 ± 1.2 |
| **S5: Burst**| Fixed-Time | 28.6 ± 1.4 | 38.8 ± 1.1 | 10.0 ± 1.1 | 42 | 1312.6 ± 96.2 | 43.2 ± 4.5 | <span class="highlight">4.3 ± 1.6</span> |
| | **Max-Pressure** | <span class="highlight">15.1 ± 0.7</span> | <span class="highlight">22.8 ± 1.0</span> | <span class="highlight">6.3 ± 0.6</span> | <span class="highlight">24</span> | <span class="highlight">1327.7 ± 98.4</span> | <span class="highlight">34.3 ± 2.7</span> | 6.4 ± 2.8 |
| | Q-Learning | 18.1 ± 2.1 | 26.0 ± 2.1 | 7.6 ± 1.0 | 28 | 1324.1 ± 102.5 | 36.2 ± 3.0 | 7.3 ± 1.9 |
| | DQN | 15.2 ± 1.1 | 23.0 ± 1.0 | <span class="highlight">6.3 ± 0.7</span> | 26 | <span class="highlight">1327.7 ± 98.5</span> | 34.4 ± 2.3 | 4.8 ± 0.9 |

---

<!-- Slide 13: Đồ Thị Trực Quan Hóa 1 & 2 (Hình 6 & 7) -->
## 12. Trực Quan Hóa: Thời Gian Chờ & Động Thái Hàng Đợi (Hình 6 & 7)

### Hình 6: So sánh Thời gian chờ (CI 95%) | Hình 7: Động thái hàng đợi thời gian thực S3
* **Hình 6**: Max-Pressure giảm **41.3%–54.8%**, DQN giảm **39.7%–54.9%**, Q-Learning giảm **33.6%–42.8%** thời gian chờ so với Fixed-Time qua 5 luồng Poisson độc lập (CI 95% của DQN tại S3 là $16.82 \pm 0.84\text{s}$).
* **Hình 7**: Trong kịch bản cao điểm S3 ($\sim 2,400\text{ xe/h}$), Fixed-Time để hàng đợi đạt đỉnh 38 xe. Ngược lại, Max-Pressure (đỉnh 25 xe, TB $12.7$ xe), DQN (đỉnh 27 xe, TB $12.8$ xe) và Q-Learning Semi-MDP (đỉnh 29 xe) giữ hàng đợi ổn định. Đường PCU luôn nằm dưới số xe nhờ hệ số $0.25$ của xe máy.

<div class="box">
📌 <i>Minh chứng thực nghiệm</i>: Ba thuật toán thích nghi giữ đỉnh hàng đợi từ 25–29 xe (so với 38 xe của Fixed-Time) trong giờ cao điểm S3.
</div>

---

<!-- Slide 14: Đồ Thị Trực Quan Hóa 3 & 4 (Hình 8 & 9) -->
## 13. Trực Quan Hóa: Phân Rã Khí Thải & Radar Đa Mục Tiêu (Hình 8 & 9)

### Hình 8: Phân rã phát thải $\text{CO}_2$ và tiêu thụ nhiên liệu (Xe máy vs Ô tô):
* Việc dừng - khởi động liên tục dưới chu kỳ Fixed-Time khiến tổng phát thải $\text{CO}_2$ lên tới $77.6\text{ kg}$ tại S3 ($62.2\text{ kg}$ tại S4).
* Max-Pressure hạ xuống $63.4\text{ kg}$ ở S3 ($-18.3\%$), $47.8\text{ kg}$ ở S4 ($-23.2\%$); DQN đạt $63.9\text{ kg}$ ở S3 ($-17.6\%$), dẫn đầu S2 ($34.3\text{ kg}$, $-20.8\%$).

### Hình 9: Biểu đồ radar 6 trục đánh giá toàn diện:
* Khi chuẩn hóa cả 6 trục kỹ thuật, đa giác của DQN và Max-Pressure co hẹp tối ưu về phía tâm ở các trục chi phí (thời gian chờ, độ trễ, hàng đợi, phát thải) và giữ thông lượng tối đa ở trục thông lượng.
* **Khẳng định vị thế cân bằng đa mục tiêu** của DQN (đặc biệt tại S1, S2 và độ trễ nội mạng S4/S5) và Max-Pressure (tải cao S3/S4/S5).

---

<!-- Slide 15: Kiểm Định Ý Nghĩa Thống Kê Khoa Học -->
## 14. Kiểm Định Ý Nghĩa Thống Kê Khoa Học

Để khẳng định tính tin cậy học thuật và bác bỏ yếu tố ngẫu nhiên, đề tài áp dụng 2 bài kiểm định thống kê chuẩn mực:

1. **Kiểm định Phân tích phương sai một yếu tố (One-Way ANOVA)**:
   * So sánh phương sai giữa 4 nhóm thuật toán trên toàn bộ 45 cặp (5 kịch bản $\times$ 9 chỉ số).
   * **Kết quả**: **34/45 cặp đạt $p < 0.001$** và **39/45 đạt $p < 0.05$**; riêng chỉ số thời gian chờ đạt $F \in [56.09, 233.66]$ với $p \le 1.04 \times 10^{-8}$ (S1: $56.09$, S2: $103.12$, S3: $138.83$, S4: $233.66$, S5: $102.39$).
   * $\Rightarrow$ **Bác bỏ giả thuyết vô hiệu $H_0$**; sự khác biệt về hiệu năng là có ý nghĩa thống kê thực chất.

2. **Kiểm định Paired Student's t-test (DQN, MP & QL vs Fixed-Time)**:
   * Ghép cặp qua 5 random seeds ở kịch bản S3 (Wait Time): DQN đạt $t = -19.41, p = 4.16 \times 10^{-5}$, Cohen's $d = -9.36$; Max-Pressure đạt $t = -17.10, p = 6.87 \times 10^{-5}, d = -9.66$; Q-Learning đạt $t = -15.20, p = 1.09 \times 10^{-4}, d = -7.78$ (tất cả vượt xa ngưỡng hiệu ứng lớn $|d| > 0.8$).

---

<!-- Slide 16: Đóng Góp Nổi Bật & Cơ Chế Kỹ Thuật Giao Thông -->
## 15. Đóng Góp Nổi Bật & Cơ Chế Kỹ Thuật Giao Thông

### 1. Cơ chế cấp quyền ưu tiên động (Dynamic Priority) cho trục chính:
* Trục chính Bắc - Nam nhận gấp đôi lưu lượng (4 làn vào / 4 làn ra). Khi hàng đợi dồn đến, cả 3 thuật toán thích nghi (Max-Pressure, Semi-MDP Q-Learning và DQN) đều tự động kéo dài pha xanh trục chính thay vì chia cứng 50/50 như Fixed-Time ($26.4\text{s}$ chờ).
* Tại kịch bản S4, Max-Pressure hạ thời gian chờ xuống **$13.1\text{s}$** ($-50.4\%$) và DQN đạt **$13.6\text{s}$** ($-48.7\%$) cùng độ trễ nội mạng thấp nhất **$11.1\text{s}$** và độ lệch chuẩn công bằng **$9.3\text{s}$** (thấp hơn $11.8\text{s}$ của Max-Pressure).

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
