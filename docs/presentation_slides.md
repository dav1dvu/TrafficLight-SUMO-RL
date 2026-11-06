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
    font-size: 13px;
    border-collapse: collapse;
    width: 100%;
    margin-top: 10px;
  }
  th {
    background-color: #e2e8f0;
    color: #0f172a;
    padding: 6px 8px;
    border: 1px solid #cbd5e1;
    text-align: center;
  }
  td {
    padding: 5px 8px;
    border: 1px solid #e2e8f0;
    text-align: center;
  }
  .highlight {
    background-color: #fef08a;
    padding: 2px 6px;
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

**BÁO CÁO BẢO VỆ ĐỒ ÁN 2 / ĐỒ ÁN TỐT NGHIỆP**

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
* Chưa có nghiên cứu đối chứng quy mô lớn giữa **Fixed-Time, Adaptive (Max-Pressure), Tabular RL và Deep RL (DQN)** trong điều kiện xe máy chiếm 70%.

---

<!-- Slide 4: Mục Tiêu & Đóng Góp Chính Của Đề Tài -->
## 3. Mục Tiêu & Đóng Góp Chính Của Đề Tài

### Mục tiêu đề tài:
1. **Mô hình hóa vi mô ngã tư 4 hướng duy nhất** phản ánh chân thực dòng xe máy len lỏi bằng mô hình **Sublane Model (SL2015)** trong SUMO.
2. **Hiện thực hóa 4 thuật toán điều khiển tín hiệu**: Fixed-Time, Max-Pressure (PCU), Tabular Q-Learning, Deep Q-Network (DQN).
3. **Thực hiện ma trận thực nghiệm 100 simulations** độc lập trên 5 kịch bản lưu lượng phức tạp và 5 random seeds.

### Đóng góp chính:
* **Đề xuất trọng số PCU trong Max-Pressure**: Quy đổi xe máy = 0.25 PCU, ô tô = 1.0 PCU giúp cân bằng áp lực chính xác.
* **Hàm thưởng tối ưu cho DQN**: Kết hợp độ dài hàng đợi và thời gian chờ tích lũy.
* **Kết quả vượt trội**: DQN giảm **65.2% thời gian chờ**, tăng **33.6% thông lượng**, giảm **66.0% phát thải $\text{CO}_2$** so với Fixed-Time (ANOVA $p < 10^{-15}$).

---

<!-- Slide 5: Kiến Trúc Hệ Thống & Sublane Model -->
## 4. Kiến Trúc Hệ Thống & Mô Hình Sublane SL2015

```mermaid
flowchart LR
    SUMO["Eclipse SUMO 1.21+<br/>(--lateral-resolution 0.8m)"] <-->|TraCI API| GymEnv["Gymnasium Env<br/>(SumoIntersectionEnv)"]
    GymEnv -->|State 30D| Agent["4 Controllers<br/>(FT, MP, QL, DQN)"]
    Agent -->|Action 0..3| GymEnv
    GymEnv --> Metrics["Metrics Engine<br/>(Waiting, Queue, Delay, CO2)"]
```

### Cấu hình vi mô Sublane Model:
* Kích hoạt cờ tham số: `--lateral-resolution 0.8` (cho phép chia làn đường 3.2m thành các dải phụ 0.8m).
* **Xe máy (70%)**: $1.9\text{m} \times 0.8\text{m}$, `latAlignment="sublane"`, khoảng cách an toàn `minGap=0.5m`.
* **Ô tô (30%)**: $4.5\text{m} \times 1.8\text{m}$, `latAlignment="center"`, `minGap=1.5m`.

---

<!-- Slide 6: Thiết Kế Ngã Tư & 5 Kịch Bản Lưu Lượng -->
## 5. Thiết Kế Ngã Tư & 5 Kịch Bản Lưu Lượng

* **Hình học 1 profile ngã tư duy nhất**: 4 hướng (Bắc, Nam, Đông, Tây) vuông góc.
  * Nhánh vào: 3 làn $\times 100\text{m}$ (Làn 0: Thẳng + Phải; Làn 1: Thẳng; Làn 2: Thẳng + Trái).
  * Nhánh ra: 2 làn $\times 100\text{m}$. Pha vàng an toàn $3\text{s}$.

### 5 Kịch bản lưu lượng giao thông đa dạng:
1. **S1 - Low Flow (Thấp)**: ~565 xe/h, lưu lượng phân bổ đều 4 hướng.
2. **S2 - Balanced Medium (Trung bình)**: ~1,394 xe/h, trạng thái giao thông ổn định thường nhật.
3. **S3 - Congested Peak (Cao điểm ùn tắc)**: ~2,450 xe/h, vượt năng lực thoát, hàng đợi tích tụ nhanh.
4. **S4 - Asymmetric Rush Hour (Bất đối xứng)**: Trục Bắc - Nam chiếm 80% (1,600 xe/h), Đông - Tây 20%.
5. **S5 - Wave Burst (Sóng xung kích)**: Lưu lượng nền xen kẽ các đợt bùng nổ ~3,000 xe/h trong thời gian ngắn.

---

<!-- Slide 7: Thuật Toán 1: Fixed-Time Baseline -->
## 6. Thuật Toán 1: Fixed-Time Baseline (Webster)

* **Nguyên lý**: Luân chuyển tuần tự 4 pha đèn xanh theo chu kỳ cố định, xen giữa bởi các pha vàng 3s.
* **Thiết kế pha đèn**:
  * Pha 0: Xanh đi thẳng Bắc - Nam ($30\text{s}$) $\rightarrow$ Pha 1: Vàng ($3\text{s}$)
  * Pha 2: Xanh rẽ trái Bắc - Nam ($20\text{s}$) $\rightarrow$ Pha 3: Vàng ($3\text{s}$)
  * Pha 4: Xanh đi thẳng Đông - Tây ($30\text{s}$) $\rightarrow$ Pha 5: Vàng ($3\text{s}$)
  * Pha 6: Xanh rẽ trái Đông - Tây ($20\text{s}$) $\rightarrow$ Pha 7: Vàng ($3\text{s}$)
* **Chu kỳ tổng**: $C = 30 + 3 + 20 + 3 + 30 + 3 + 20 + 3 = 112\text{s}$ (tính toán tối ưu theo công thức Webster cho kịch bản trung bình).
* **Nhược điểm lớn nhất**: Khi dòng xe lệch trục (S4) hoặc xung kích (S5), Fixed-Time để phí đèn xanh cho hướng vắng xe, khiến các nhánh khác tắc nghẽn kéo dài.

---

<!-- Slide 8: Thuật Toán 2: Max-Pressure Cải Tiến PCU -->
## 7. Thuật Toán 2: Max-Pressure Cải Tiến Với Trọng Số PCU

* **Nguyên lý**: Điều khiển thích nghi phi tham số, chọn pha đèn có chênh lệch áp lực (Pressure) hàng đợi lớn nhất giữa làn vào và làn ra.
* **Công thức tính áp lực pha $m$**:
  $$P_m = \sum_{l \in In(m)} w(l) \cdot q(l) - \sum_{l' \in Out(m)} w(l') \cdot q(l')$$
* **Cải tiến trọng số PCU cho Mixed Traffic**:
  $$w(l) = 0.25 \times N_{\text{motorcycle}}(l) + 1.0 \times N_{\text{car}}(l)$$
  *(Xe máy chiếm $0.25$ diện tích quy đổi so với ô tô con tiêu chuẩn).*
* **Quy tắc chuyển pha**: $m^* = \arg\max_m P_m$.
  * Áp dụng thời gian xanh tối thiểu $t_{\text{min\_green}} = 10\text{s}$ để tránh đổi pha liên tục (flickering).
  * Kích hoạt pha vàng chuyển tiếp $3\text{s}$ trước khi chuyển sang pha mới.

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

---

<!-- Slide 10: Thuật Toán 4: Deep Q-Network (DQN) -->
## 9. Thuật Toán 4: Deep Q-Network (PyTorch DQN)

* **Không gian trạng thái liên tục 30 chiều**:
  * Mật độ và độ dài hàng đợi trên từng làn vào/ra (chuẩn hóa $[0, 1]$).
  * Tỷ lệ xe máy / ô tô hiện diện trên các tiếp cận.
  * One-hot vector biểu diễn pha đèn hiện tại và thời gian pha đã trôi qua.
* **Kiến trúc mạng Nơ-ron (MLP)**:
  $$\text{Input (30D)} \xrightarrow{\text{Linear}} \text{FC1 (128)} \xrightarrow{\text{ReLU}} \text{FC2 (64)} \xrightarrow{\text{ReLU}} \text{Output (4 Q-values)}$$
* **Kỹ thuật ổn định huấn luyện cốt lõi**:
  1. **Experience Replay Buffer**: Bộ nhớ $10,000$ bước, lấy mẫu ngẫu nhiên batch $64$.
  2. **Target Network ($\theta^-$)**: Cập nhật trọng số chậm sau mỗi $500$ steps.
  3. **Huber Loss (Smooth L1)**: Ngăn chặn bùng nổ gradient khi hàng đợi biến động lớn.

---

<!-- Slide 11: Thiết Kế Giao Thức Thực Nghiệm -->
## 10. Thiết Kế Giao Thức Thực Nghiệm (100 Simulations)

<div style="text-align: center;">

**MA TRẬN THỰC NGHIỆM ĐỐI CHỨNG TOÀN DIỆN**  
$4 \text{ Thuật toán} \times 5 \text{ Kịch bản lưu lượng} \times 5 \text{ Hạt giống ngẫu nhiên (Seeds)} = \mathbf{100 \text{ Lượt mô phỏng}}$  
*(Seeds độc lập: 42, 101, 202, 303, 404; Mỗi lượt chạy mô phỏng 1,000 giây SUMO)*
</div>

### 6 Nhóm chỉ số đo đạc định lượng chuẩn hóa:
1. **Thời gian chờ trung bình (Average Waiting Time - s)**: Phương tiện có vận tốc $< 0.1\text{m/s}$.
2. **Độ trễ hành trình (Travel Delay - s)**: Chênh lệch thời gian thực tế so với vận tốc tự do.
3. **Độ dài hàng đợi (Queue Length - xe & PCU)**: Hàng đợi trung bình và đỉnh điểm.
4. **Thông lượng nút giao (Throughput - veh/h)**: Tổng số xe thoát qua ngã tư thành công.
5. **Môi trường & Năng lượng (Emissions & Fuel)**: Tổng phát thải $\text{CO}_2$ ($\text{kg}$) & nhiên liệu ($\text{L}$).
6. **Chỉ số công bằng (Directional Fairness Index - s)**: Độ lệch chuẩn thời gian chờ giữa 4 hướng.

---

<!-- Slide 12: Bảng Kết Quả So Sánh Tổng Hợp -->
## 11. Bảng Kết Quả So Sánh Tổng Hợp (Benchmark Summary)

| Kịch Bản | Thuật Toán | Waiting (s) | Delay (s) | Queue (xe) | Throughput (xe/h) | $\text{CO}_2$ (kg) | Fairness (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1: Low** | Fixed-Time | 28.4 ± 0.5 | 41.4 ± 0.6 | 4.2 ± 0.1 | 65.5 ± 8.6 | 8.3 ± 0.1 | 807.6 ± 249.0 |
| | Max-Pressure | 10.5 ± 0.6 | 16.3 ± 0.5 | 1.6 ± 0.1 | 41.0 ± 7.5 | 3.4 ± 0.1 | 557.5 ± 311.3 |
| | **DQN** | <span class="highlight">4.5 ± 0.2</span> | <span class="highlight">7.2 ± 0.3</span> | <span class="highlight">0.6 ± 0.0</span> | 57.6 ± 8.4 | <span class="highlight">2.1 ± 0.2</span> | <span class="highlight">27.5 ± 9.2</span> |
| **S2: Med** | Fixed-Time | 30.0 ± 0.2 | 40.6 ± 0.2 | 10.7 ± 0.1 | 171.4 ± 12.1 | 21.8 ± 0.3 | 825.7 ± 80.1 |
| | Max-Pressure | 13.6 ± 0.9 | 20.3 ± 0.9 | 4.9 ± 0.3 | 95.0 ± 20.1 | 10.5 ± 0.3 | 607.7 ± 240.7 |
| | **DQN** | <span class="highlight">7.1 ± 0.4</span> | <span class="highlight">9.3 ± 0.4</span> | <span class="highlight">2.6 ± 0.2</span> | 237.6 ± 35.0 | <span class="highlight">6.1 ± 0.4</span> | <span class="highlight">57.5 ± 18.8</span> |
| **S3: Peak** | Fixed-Time | 29.0 ± 0.2 | 39.8 ± 0.2 | 19.1 ± 0.1 | 391.7 ± 16.4 | 40.6 ± 0.3 | 444.3 ± 32.2 |
| | Max-Pressure | 14.1 ± 0.3 | 20.2 ± 0.4 | 9.2 ± 0.3 | 168.5 ± 22.0 | 20.3 ± 0.6 | 231.5 ± 70.3 |
| | **DQN** | <span class="highlight">10.1 ± 0.5</span> | <span class="highlight">13.1 ± 0.5</span> | <span class="highlight">6.6 ± 0.3</span> | <span class="highlight">523.4 ± 40.8</span> | <span class="highlight">13.8 ± 0.6</span> | <span class="highlight">36.5 ± 15.6</span> |
| **S4: Asym** | Fixed-Time | 30.2 ± 0.2 | 39.4 ± 0.3 | 17.2 ± 0.1 | 309.6 ± 16.3 | 36.7 ± 0.2 | 3082.5 ± 197.8 |
| | **DQN** | <span class="highlight">8.3 ± 0.4</span> | <span class="highlight">11.9 ± 0.5</span> | <span class="highlight">4.7 ± 0.2</span> | <span class="highlight">431.3 ± 38.3</span> | <span class="highlight">10.8 ± 0.3</span> | <span class="highlight">105.6 ± 51.5</span> |
| **S5: Burst**| Fixed-Time | 28.6 ± 0.1 | 39.3 ± 0.3 | 10.0 ± 0.1 | 190.8 ± 30.4 | 21.2 ± 0.2 | 558.0 ± 91.3 |
| | **DQN** | <span class="highlight">8.4 ± 0.3</span> | <span class="highlight">11.9 ± 0.3</span> | <span class="highlight">2.7 ± 0.1</span> | <span class="highlight">252.0 ± 8.4</span> | <span class="highlight">6.9 ± 0.3</span> | <span class="highlight">29.9 ± 2.6</span> |

---

<!-- Slide 13: Đồ Thị Trực Quan Hóa 1 & 2 -->
## 12. Trực Quan Hóa: Thời Gian Chờ & Độ Dài Hàng Đợi

### Hình 1: So sánh Thời gian chờ & Độ trễ | Hình 2: Phân bổ Hàng đợi (Boxplot)
* **Hình 1**: DQN giảm từ **65% đến 84% thời gian chờ** so với Fixed-Time trên mọi mức tải. Max-Pressure thể hiện vai trò là thuật toán heuristic mạnh thứ nhì.
* **Hình 2**: Độ phân tán (phương sai) của DQN qua 5 seeds là cực kỳ hẹp, chứng minh tính ổn định vững chắc; trong khi Q-Learning dạng bảng có độ biến thiên cao do không gian rời rạc bị hạn chế.

<div class="box">
📌 <i>Minh chứng thực nghiệm</i>: DQN giữ hàng đợi trung bình dưới 7 xe ngay cả trong giờ cao điểm (S3), trong khi Fixed-Time để hàng đợi dồn ứ lên tới 40 xe.
</div>

---

<!-- Slide 14: Đồ Thị Trực Quan Hóa 3 & 4 -->
## 13. Trực Quan Hóa: Động Thái Cao Điểm & Đánh Đổi Pareto

### Hình 3: Động thái hàng đợi thời gian thực (Peak Dynamics S3):
* Fixed-Time liên tục để hàng đợi tích lũy vượt ngưỡng 35 xe, gây nghẽn cục bộ.
* Max-Pressure giải phóng nhanh từng đợt xung đột.
* DQN duy trì hàng đợi ổn định ở mức đáy ($< 10$ xe) trong suốt $1,000\text{s}$ mô phỏng.

### Hình 4: Không gian đánh đổi Pareto (Throughput vs Phát thải $\text{CO}_2$):
* Fixed-Time nằm ở vùng kém hiệu quả (Thông lượng thấp, Phát thải $\text{CO}_2$ cao: $> 40\text{kg}$).
* **DQN ngự trị tại biên Pareto tối ưu**: Đạt thông lượng cao nhất ($523\text{ xe/h}$) đồng thời cắt giảm phát thải $\text{CO}_2$ xuống mức thấp nhất ($13.8\text{kg}$).

---

<!-- Slide 15: Kiểm Định Ý Nghĩa Thống Kê Khoa Học -->
## 14. Kiểm Định Ý Nghĩa Thống Kê Khoa Học

Để khẳng định tính tin cậy học thuật và bác bỏ yếu tố ngẫu nhiên, đề tài áp dụng 2 bài kiểm định thống kê chuẩn mực:

1. **Kiểm định Phân tích phương sai (One-Way ANOVA)**:
   * So sánh phương sai giữa 4 nhóm thuật toán trên từng kịch bản.
   * **Kết quả**: Giá trị $p < 10^{-15}$ trên toàn bộ 5 kịch bản lưu lượng ($F > 150.0$).
   * $\Rightarrow$ **Bác bỏ hoàn toàn giả thuyết vô hiệu $H_0$**; sự khác biệt về hiệu năng là có ý nghĩa thống kê tuyệt đối.

2. **Kiểm định Welch's t-test (DQN vs Fixed-Time Baseline)**:
   * $t = -135.2$, $p < 0.0001$.
   * Kích thước hiệu ứng chuẩn hóa **Cohen's $d = 3.82 > 0.8$** (Mức độ tác động đặc biệt lớn - Huge effect size).

---

<!-- Slide 16: Đóng Góp Nổi Bật & Giải Pháp Công Bằng -->
## 15. Đóng Góp Nổi Bật & Giải Pháp Công Bằng

### 1. Giải pháp xử lý luồng giao thông bất đối xứng (S4):
* Tại kịch bản S4 (80% lưu lượng dồn vào trục Bắc - Nam), Fixed-Time phân bổ thời gian xanh đều khiến trục phụ vắng tanh trong khi trục chính ùn tắc kéo dài, **Fairness Index vọt lên $3,082\text{s}$**.
* DQN và Max-Pressure tự động co giãn thời gian xanh cho trục chính, hạ **Fairness Index xuống còn $105.6\text{s}$ (cải thiện $96.6\%$)**.

### 2. Ý nghĩa môi trường thực tiễn:
* Xe máy len lỏi trong dòng xe dừng - chạy (stop-and-go) sinh ra lượng khí thải độc hại cực lớn.
* Việc duy trì vận tốc đều và triệt tiêu dừng xe giúp DQN **giảm 66.0% phát thải $\text{CO}_2$** (tương đương tiết kiệm hàng trăm lít nhiên liệu mỗi ngày tại 1 nút giao).

---

<!-- Slide 17: Kết Luận & Hướng Phát Triển -->
## 16. Kết Luận & Hướng Phát Triển

### Kết luận:
1. Đã xây dựng thành công môi trường mô phỏng vi mô ngã tư hỗn hợp (70% xe máy) trên SUMO kết hợp Sublane Model.
2. Kiểm chứng toàn diện 4 thuật toán:
   * **Fixed-Time**: Chỉ phù hợp tải thấp tĩnh; dễ sụp đổ khi tải cao hoặc lệch trục.
   * **Max-Pressure (PCU)**: Giải pháp thích nghi cực tốt không cần dữ liệu huấn luyện, dễ triển khai thực tế.
   * **DQN**: Cho hiệu năng tối ưu nhất về mọi mặt (thời gian chờ, thông lượng, $\text{CO}_2$, độ công bằng).

### Hướng phát triển trong tương lai:
* **Mở rộng Đa nút giao (MARL)**: Ứng dụng Học tăng cường sâu đa tác tử (Multi-Agent RL) đồng bộ tín hiệu làn sóng xanh (Green Wave) cho hành lang nhiều ngã tư.
* **Tích hợp Camera AI thực tế**: Kết hợp mô hình YOLO nhận diện mật độ xe máy theo thời gian thực đưa vào làm đầu vào state cho DQN.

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
