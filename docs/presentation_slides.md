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
# NGHIÊN CỨU & THỰC NGHIỆM ĐIỀU KHIỂN TÍN HIỆU GIAO THÔNG NGÃ TƯ HỖN HỢP 5x2 TÍCH HỢP RTOR TRÊN SUMO

**BÁO CÁO BẢO VỆ ĐỒ ÁN 2**

<br/>

**Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt**, MSSV: **20237425**  
Lớp: Hệ thống thông tin quản lý K68  
**Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**  

*Hà Nội, Tháng 11/2026*
</div>

---

<!-- Slide 2: Đặt Vấn Đề & Thực Trạng Giao Thông Hỗn Hợp -->
## 1. Đặt Vấn Đề & Thực Trạng Giao Thông Hỗn Hợp

### Đặc thù giao thông tại các đô thị lớn ở Việt Nam:
* **Đội xe hỗn hợp 3 nhóm phương tiện**:
  * **80% xe máy** (len lỏi phi làn, xếp hàng song song trước vạch dừng).
  * **15% ô tô con** và **5% xe buýt** (thân dài 10,5m, gia tốc chậm, chiếm diện tích lớn).
* **Quy tắc rẽ phải khi đèn đỏ (RTOR)**:
  * Cho phép phương tiện rẽ phải giải phóng sớm khi làn đích thông thoáng, nhưng dễ bị xe đi thẳng chắn trên các làn dùng chung ở đường gom.

<div class="box">
<b>Vấn đề trọng tâm</b>: Các bộ benchmark chuẩn quốc tế (RESCO, CityFlow) giả định dòng xe thuần ô tô đi theo làn và chưa đánh giá đồng thời RTOR, xe buýt 5% cùng độ trễ suy luận RL trong cửa sổ 1 giờ thực tế (3.600s).
</div>

---

<!-- Slide 3: Hạn Chế Fixed-Time & Khoảng Trống Nghiên Cứu -->
## 2. Hạn Chế Fixed-Time & Khoảng Trống Nghiên Cứu

### Hạn chế của điều khiển chu kỳ cố định (Fixed-Time):
* **Thiếu thích ứng thời gian thực**: Chu kỳ Webster tĩnh (`38/15/20/20s`, `C = 105s`) tính cho giờ bình thường (8.000 xe/giờ) sẽ quá tải khi lưu lượng vọt lên 14.800 xe/giờ hoặc biến thiên mỗi 15 phút.
* **Lãng phí pha xanh**: Không điều chỉnh theo áp lực từng nhánh khi tỷ lệ trục chuyển dịch (55/45).

### Khoảng trống nghiên cứu:
* Thiếu mô hình nút giao bất đối xứng **5x2** (nhánh 400m) tích hợp đồng thời **Sublane SL2015 (0.8m)**, **RTOR `'s'`**, **xe buýt 5%** và **ràng buộc xanh tối thiểu 15s**.
* Cần đối chứng công bằng giữa **Q-Learning** và **DQN** trên cả hiệu năng giao thông, đường cong học và **tốc độ suy luận (ms/quyết định)**.

---

<!-- Slide 4: Mục Tiêu & Đóng Góp Chính -->
## 3. Mục Tiêu & Đóng Góp Chính Của Đề Tài

### Mục tiêu:
1. Xây dựng mạng lưới nút giao bất đối xứng **5x2** (nhánh 400m, 18 links, Split-Phasing Đông - Tây + RTOR `'s'`) và đội xe **80/15/5** trên SUMO.
2. Chuẩn hóa 4 bộ điều khiển (`Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN`) với `min_green = 15s` qua `SumoIntersectionEnv` (36 chiều).
3. Thực hiện **80 lượt mô phỏng** (3.600s/lượt) đo **8 nhóm chỉ số** và kiểm định thống kê.

### Đóng góp định lượng chính:
* **S2 Peak (14.800 xe/giờ)**: Q-Learning giảm **30,4%** thời gian chờ trung bình (`179.8s` vs `258.1s`) và hàng đợi (`581.9` vs `690.2` xe); DQN đạt thông lượng cao nhất (**8.552,2 xe/giờ**, +2,2%) và CO2/xe thấp nhất (`768.508 mg/xe`).
* **S3 Asym (12.000 xe/giờ)**: DQN dẫn đầu thời gian chờ (`179.3s`), độ trễ (`236.5s`) và tổng CO2 (`4.973,9 kg`).
* **Kiểm định**: **57/60** phép ANOVA đạt $p < 0,001$ (**60/60** $p < 0,05$); 0 va chạm, 0 teleport.

---

<!-- Slide 5: Kiến Trúc Hệ Thống & Sublane SL2015 -->
## 4. Kiến Trúc Hệ Thống & Đội Xe 3 Nhóm

* **Môi trường SUMO (`--lateral-resolution 0.8`)**: Chia làn 3,2m thành 4 dải phụ 0,8m (20 sublanes trục Bắc - Nam, 8 sublanes trục Đông - Tây), hỗ trợ cả `libsumo` (batch 80 runs) và `TraCI` (GUI/test).
* **Thông số đội xe 3 nhóm (`net/mixed_vehicles.add.xml`)**:
  * **Xe máy (80%, 0.25 PCU)**: $1.9\text{m} \times 0.8\text{m}$, `latAlignment="arbitrary"`, `lcSublane=1.0`, `HBEFA3/LDV_G_EU4`.
  * **Ô tô con (15%, 1.0 PCU)**: $4.5\text{m} \times 1.8\text{m}$, `latAlignment="center"`, `HBEFA3/PC_G_EU4`.
  * **Xe buýt (5%, 2.0 PCU)**: $10.5\text{m} \times 2.5\text{m}$, `maxSpeed=13.89m/s`, `minGap=2.0m`, `HBEFA3/Bus`.
* **PCU trung bình kỳ vọng**: $0,80 \times 0,25 + 0,15 \times 1,0 + 0,05 \times 2,0 = \mathbf{0,45\text{ PCU/xe}}$.

---

<!-- Slide 6: Hình Học 5x2, Split-Phasing & RTOR -->
## 5. Hình Học 5x2, Split-Phasing & 4 Kịch Bản 3.600s

* **Hình học 5x2 (nhánh 400m, 14 làn vào / 14 làn ra, tỷ lệ rẽ 70/15/15)**:
  * **Bắc - Nam (5 làn)**: Làn 0 rẽ phải riêng; Làn 1..3 đi thẳng; Làn 4 rẽ trái.
  * **Đông - Tây (2 làn)**: Làn 0 thẳng + phải; Làn 1 thẳng + trái.
* **18 Signal Links & 8 pha**: Dùng **Split-Phasing** (`EAST_ALL` pha 4, `WEST_ALL` pha 6) tránh khóa chéo làn 1; 4 link rẽ phải `[0, 5, 9, 14]` đặt trạng thái **RTOR `'s'`** khi đèn đỏ.
* **4 Kịch bản 3.600s (5 seeds: 42, 101, 202, 303, 404)**:
  1. `S1 normal`: 8.000 xe/giờ (70/30).
  2. `S2 peak`: 14.800 xe/giờ (70/30).
  3. `S3 asym`: 12.000 xe/giờ (55/45).
  4. `S4 dynamic_wave`: 4 khung 900s (`8.000 -> 14.800 -> 12.000 -> 6.400`).

---

<!-- Slide 7: 4 Thuật Toán Điều Khiển (min_green = 15s) -->
## 6. 4 Thuật Toán Điều Khiển (`min_green = 15s`)

1. **Fixed-Time (Webster)**: Chu kỳ $C = 105\text{s}$ (`38/15/20/20s` + vàng 3s/pha).
2. **Max-Pressure (3-Class PCU)**: Tính áp lực trên 14 làn vào/ra từ `lane_queues_pcu` và `outflow_lane_pcu` (0.25 / 1.0 / 2.0 PCU), `min_green = 15s`.
3. **Semi-MDP Q-Learning (144 trạng thái)**: Mã hóa $(p_{\text{curr}}, p_{\max}, q_{\text{curr}}, \Delta q)$ với ngưỡng hiệu chỉnh `4/12` PCU và `2/6` PCU; mặt nạ `visit_counts`; chiết khấu $\gamma_{\text{eff}} = \gamma^{\Delta t / 5}$.
4. **DQN (36D continuous)**: Mạng MLP `36 -> 128 -> 64 -> 4` (14 queue `/60.0`, 14 occupancy `/100.0`, 4 one-hot phase, 3 vehicle ratios, 1 phase time `/60.0`), Replay Buffer 20.000, Target Network, Smooth L1 Loss.

---

<!-- Slide 8: Bảng Tổng Hợp Kết Quả 80 Lượt Chạy -->
## 7. Bảng Tổng Hợp Kết Quả 80 Lượt Mô Phỏng (3.600s)

| Kịch bản | Thuật toán | Wait (s) | P95 (s) | Max (s) | Delay (s) | Mean Q (m) | Thru (veh/h) | CO2 (kg) | Inf (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S1 Normal | Fixed-Time | **145.6** | 572.2 | 773.4 | **188.0** | **1044.8** | **6950.2** | **3876.8** | **0.0046** |
| S1 Normal | Max-Pressure | 174.7 | 545.0 | **756.8** | 245.0 | 1260.0 | 6772.0 | 4539.1 | 0.0436 |
| S1 Normal | Q-Learning | 174.5 | **536.9** | 967.6 | 283.4 | 1388.5 | 6370.2 | 4736.2 | 0.3330 |
| S1 Normal | DQN | 153.0 | 606.0 | 811.2 | 196.6 | 1108.1 | 6886.8 | 3946.7 | 0.3073 |
| S2 Peak | Fixed-Time | 258.1 | **640.2** | **796.0** | 367.5 | 2334.9 | 8370.0 | 7506.5 | **0.0046** |
| S2 Peak | Max-Pressure | 235.6 | 742.0 | 802.8 | 392.1 | 2036.4 | 7914.6 | 7249.5 | 0.0418 |
| S2 Peak | Q-Learning | **179.8** | 699.2 | 997.8 | 388.8 | **1985.3** | 7822.0 | **7178.3** | 0.3248 |
| S2 Peak | DQN | 251.8 | 664.1 | 817.2 | **357.1** | 2353.8 | **8552.2** | 7497.3 | 0.3139 |
| S3 Asym | Fixed-Time | 180.6 | **601.8** | **794.8** | 238.6 | **1465.8** | **7725.6** | 5044.3 | **0.0046** |
| S3 Asym | DQN | **179.3** | 623.0 | 818.2 | **236.5** | 1470.4 | 7702.2 | **4973.9** | 0.3100 |
| S4 Wave | Q-Learning | **185.7** | 616.4 | 973.8 | 352.2 | **1582.0** | 6842.6 | **5812.0** | 0.2811 |
| S4 Wave | DQN | 222.3 | 631.2 | 816.4 | **306.3** | 1798.7 | **7745.2** | 5883.5 | 0.3456 |

---

<!-- Slide 9: Trực Quan Hóa Hiệu Năng Giao Thông (fig1 - fig4) -->
## 8. Phân Tích Thời Gian Chờ, Hàng Đợi, P95/Max & CO2

* **Waiting Time & Time Loss (`fig1`)**: Q-Learning giảm 30,4% chờ đợi ở S2 (`179.8s`), nhưng `in_network_avg_wait_s` cao (`184.8s`); DQN giữ `in_network_avg_wait_s` thấp (`20.7-24.1s`) và `timeLoss` tốt nhất ở S2, S3, S4.
* **Queue Length (`fig2`)**: Hàng đợi cực đại ở S2 Peak giữ trong `1.985-2.354 m` (dưới sức chứa `5.600 m` của 14 làn 400m), không tràn nút.
* **Max & P95 Wait (`fig3`)**: Fixed-Time giữ Max Wait `773-796s`; Q-Learning đẩy Max Wait lên `968-998s` do ưu tiên nhánh đông; DQN ổn định ở `811-818s`.
* **Throughput & CO2 (`fig4`)**: Xe buýt chiếm 5% số xe nhưng phát thải CO2 xấp xỉ 15% ô tô con; DQN đạt thông lượng đỉnh `8.552,2 veh/h` ở S2.

---

<!-- Slide 10: Động Lực 3.600s & So Sánh Học RL (fig5 - fig8) -->
## 9. Chuỗi Thời Gian 3.600s, Học RL & Tốc Độ Suy Luận

* **Sóng lưu lượng động (`fig5`)**: Tại các mốc `900s, 1800s, 2700s`, hàng đợi phản ứng theo 4 khung tải (`8k -> 14.8k -> 12k -> 6.4k`).
* **Đường cong học 20 tập (`fig6`)**: Q-Learning hội tụ nhanh (`-156.784,0`, thăm `79/144` trạng thái); DQN đạt `-192.878,3` trên 36 chiều liên tục.
* **Thời gian suy luận (`fig7`)**: Cả hai đạt `< 0.35 ms/quyết định` (dư sức đáp ứng chu kỳ `5.000 ms`). Bảng tra $O(1)$ của Q-Learning có Max latency `< 0.62 ms`, ổn định hơn DQN (`1.53 - 44.65 ms`).
* **Đánh đổi chuyển pha (`fig8`)**: DQN hội tụ về chiến lược giữ pha kết hợp RTOR `'s'` (`effective_green_ratio = 1.000`) để tối đa thông lượng.

---

<!-- Slide 11: Kết Luận & Hướng Phát Triển -->
## 10. Kết Luận & Hướng Phát Triển

### Kết luận:
1. Hoàn thiện mô hình nút giao **5x2 RTOR** (nhánh 400m, 18 links, đội xe 80/15/5) đạt **0 va chạm, 0 teleport** qua **80 lượt chạy 3.600s**.
2. Chứng minh hiệu quả và đánh đổi của **Q-Learning** (giảm chờ đợi ở quá tải S2/S4, suy luận ổn định `< 0.62 ms`) và **DQN** (tối ưu thông lượng `8.552,2 veh/h`, giảm `timeLoss` và CO2/xe).
3. Kiểm định ANOVA xác nhận **57/60** phép thử $p < 0,001$ và **60/60** $p < 0,05$.

### Hướng phát triển:
* Mở rộng đa nút giao (MARL: MAPPO, QMIX, CoLight).
* Tích hợp ưu tiên xe buýt (TSP) và người đi bộ.
* Kết nối camera AI biên (YOLO + TensorRT) ước lượng 36D thời gian thực.
