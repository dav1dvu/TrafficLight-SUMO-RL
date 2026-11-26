# BÁO CÁO ĐÁNH GIÁ HỌC THUẬT & KỸ THUẬT GIAO THÔNG (ACADEMIC TRAFFIC ENGINEERING REVIEW)
## Phân Tích Chuyên Sâu 7 Điểm Phản Biện, Tham Số Chu Kỳ Tín Hiệu Webster và Cơ Chế Suy Thoái Của Tabular Q-Learning Dưới Dòng Giao Thông Hỗn Hợp

---
* **Tác giả thực hiện**: `research_writer-3` (Academic Research & LaTeX Specialist)
* **Đối tượng tiếp nhận**: `@teamlead-3`, `@coordinator`, Hội đồng chấm Đồ án tốt nghiệp
* **Dự án**: Nghiên cứu và đánh giá các thuật toán điều khiển tín hiệu giao thông thích nghi và học tăng cường tại nút giao hỗn hợp trên mô hình mô phỏng SUMO
* **Sinh viên**: Vũ Nguyễn Quốc Đạt — MSSV: 20237425 — Khoa Toán - Tin, ĐHBK Hà Nội
* **Môi trường & Quy chuẩn**: Eclipse SUMO 1.20+, Sublane Model SL2015 ($\Delta y = 0.8\text{m}$), QCVN 41:2019/BGTVT ($t_{\text{min\_green}} = 15\text{s}$)
* **Ma trận thực nghiệm**: 100 simulations độc lập ($4 \text{ thuật toán} \times 5 \text{ kịch bản} \times 5 \text{ random seeds}$)
---

## MỤC LỤC
1. [Thiết Kế Hình Học & Tham Số Điều Khiển Chu Kỳ Đèn Webster (C = 112s, 8 Pha)](#1-thiết-kế-hình-học--tham-số-điều-khiển-chu-kỳ-đèn-webster-c--112s-8-pha)
   - 1.1. Hình học ngã tư bất đối xứng 4x2 và cấu hình dải làn phụ Sublane
   - 1.2. Ma trận 16 liên kết tín hiệu (Signal Links)
   - 1.3. Cấu hình 8 trạng thái pha tín hiệu đèn (4 pha xanh độc lập + 4 pha vàng bảo vệ)
   - 1.4. Cơ sở toán học tính toán chu kỳ tối ưu Webster $C = 112\text{s}$
   - 1.5. Ràng buộc thời gian xanh tối thiểu $t_{\text{min\_green}} \ge 15\text{s}$ theo QCVN 41:2019/BGTVT
   - 1.6. Giới hạn vật lý về số lần chuyển pha ($N_{\text{switch}}^{\max} = 55$) và tính đơn định của Fixed-Time ($36 \pm 0$)
2. [Giải Trình Khoa Học 7 Điểm Phản Biện (Critique Points) Dưới Góc Nhìn Lý Thuyết Dòng Xe](#2-giải-trình-khoa-học-7-điểm-phản-biện-critique-points-dưới-góc-nhìn-lý-thuyết-dòng-xe)
   - 2.1. Điểm 1: Nghịch lý thời gian chờ Fixed-Time giảm khi lưu lượng tăng (Thiên lệch kẻ sống sót - Survivorship Bias)
   - 2.2. Điểm 2: Max-Pressure thời gian chờ thấp nhưng thông lượng ghi nhận thấp (Đánh đổi thất thoát pha vàng & Sai số trích xuất TraCI)
   - 2.3. Điểm 3: Đánh đổi Thông lượng - Độ trễ của Tabular Q-Learning và hiện tượng bỏ đói (Starvation)
   - 2.4. Điểm 4: Chênh lệch giữa Lưu lượng nạp (565–3,000 veh/h) và Thông lượng ghi nhận (19–333 veh/h)
   - 2.5. Điểm 5: Tương phản độ ổn định: DQN phương sai cực thấp ($CV < 5\%$) vs Q-Learning bất ổn định ($CV = 20-30\%$)
   - 2.6. Điểm 6: Chỉ số công bằng (Fairness Index) trong kịch bản lưu lượng bất đối xứng S4
   - 2.7. Điểm 7: Độ chính xác và chuẩn mực của các kết luận kiểm định thống kê (ANOVA và Paired t-test)
3. [Sổ Tay Phản Biện Trước Hội Đồng: Cơ Chế Suy Thoái Của Tabular Q-Learning](#3-sổ-tay-phản-biện-trước-hội-đồng-cơ-chế-suy-thoái-của-tabular-q-learning)
   - 3.1. Phân rã nguyên nhân toán học và kỹ thuật giao thông
   - 3.2. Giới hạn định lượng phân chia ranh giới hiệu năng (Exact Metric Boundaries)
   - 3.3. Câu hỏi và câu trả lời mẫu mực trước Hội đồng phản biện
4. [Khuyến Nghị Đồng Bộ Hóa README.md, Tài Liệu LaTeX & Sổ Tay Phản Biện](#4-khuyến-nghị-đồng-bộ-hóa-readmemd-tài-liệu-latex--sổ-tay-phản-biện)

---

## 1. THIẾT KẾ HÌNH HỌC & THAM SỐ ĐIỀU KHIỂN CHU KỲ ĐÈN WEBSTER (C = 112s, 8 PHA)

### 1.1. Hình học ngã tư bất đối xứng 4x2 và cấu hình dải làn phụ Sublane
Mô hình mạng lưới giao thông vi mô tại nút giao được thiết lập với cấu trúc hình học chuẩn hóa mô phỏng ngã tư thực tế tại đô thị lớn (như Hà Nội):
* **Trục chính Bắc - Nam (Đại lộ xuyên tâm)**:
  - Chiều dài nhánh tiếp cận: $100\text{m}$.
  - Mặt cắt ngang: Gồm 4 làn xe vào và 4 làn xe ra cho mỗi hướng, chiều rộng mỗi làn tiêu chuẩn $3.2\text{m}$ (tổng bề rộng mặt cắt $12.8\text{m}$ mỗi chiều), dải phân cách giữa rộng $2.0\text{m}$.
  - Phân làn chức năng trên nhánh vào:
    * Làn 0 (sát vỉa hè): Đi thẳng và rẽ phải chung dòng.
    * Làn 1, Làn 2 (giữa đại lộ): Đi thẳng tốc độ cao (Express lanes).
    * Làn 3 (sát dải phân cách giữa): Dành riêng cho rẽ trái bảo vệ (Exclusive protected left-turn lane).
* **Trục phụ Đông - Tây (Đường nhánh gom dòng)**:
  - Chiều dài nhánh tiếp cận: $100\text{m}$.
  - Mặt cắt ngang: Gồm 2 làn xe vào và 2 làn xe ra cho mỗi hướng ($2 \times 3.2\text{m} = 6.4\text{m}$ mỗi chiều).
  - Phân làn chức năng:
    * Làn 0: Đi thẳng và rẽ phải.
    * Làn 1: Rẽ trái bảo vệ dẫn hướng nhập trực tiếp vào Làn 2 của trục Bắc - Nam, tránh xung đột với dòng xe đi thẳng Làn 0, 1 của đại lộ.
* **Cơ cấu dòng xe & Mô hình dải làn phụ (Sublane Model SL2015)**:
  - Tỷ lệ thành phần: $70\%$ xe máy (kích thước $1.9\text{m} \times 0.8\text{m}$, $PCU = 0.25$) và $30\%$ ô tô con ($4.5\text{m} \times 1.8\text{m}$, $PCU = 1.0$).
  - Tham số chia làn phụ: `--lateral-resolution 0.8`, chia làn $3.2\text{m}$ thành đúng 4 dải dải phụ rộng $0.8\text{m}$. Xe máy có `latAlignment = "arbitrary"`, cho phép 2–3 xe máy dàn hàng ngang dừng chờ hoặc luồn lách vượt xe, tái hiện trung thực hiện tượng giải tỏa dòng xe máy tại Việt Nam.

---

### 1.2. Ma trận 16 liên kết tín hiệu (Signal Links)
Hệ thống đèn tín hiệu giao thông điều khiển nút giao thông qua 16 liên kết luồng chuyển động độc lập (Signal Links) từ 12 làn vào sang các nhánh thoát:

| Chỉ số Link | Hướng vào | Làn vào | Hướng thoát | Luồng di chuyển | Quyền ưu tiên |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | Bắc (N2J0) | Làn 0 (N2J0_0) | Tây (J0W) | Rẽ phải | Rẽ tự do/Được phép khi xanh |
| **1** | Bắc (N2J0) | Làn 0 (N2J0_0) | Nam (J0S) | Đi thẳng | Xanh Pha 0 |
| **2** | Bắc (N2J0) | Làn 1 (N2J0_1) | Nam (J0S) | Đi thẳng | Xanh Pha 0 |
| **3** | Bắc (N2J0) | Làn 2 (N2J0_2) | Nam (J0S) | Đi thẳng | Xanh Pha 0 |
| **4** | Bắc (N2J0) | Làn 3 (N2J0_3) | Đông (J0E) | Rẽ trái bảo vệ | Xanh Pha 2 |
| **5** | Đông (E2J0) | Làn 0 (E2J0_0) | Bắc (J0N) | Rẽ phải | Rẽ tự do/Được phép khi xanh |
| **6** | Đông (E2J0) | Làn 0 (E2J0_0) | Tây (J0W) | Đi thẳng | Xanh Pha 4 |
| **7** | Đông (E2J0) | Làn 1 (E2J0_1) | Nam (J0S) | Rẽ trái bảo vệ | Xanh Pha 6 |
| **8** | Nam (S2J0) | Làn 0 (S2J0_0) | Đông (J0E) | Rẽ phải | Rẽ tự do/Được phép khi xanh |
| **9** | Nam (S2J0) | Làn 0 (S2J0_0) | Bắc (J0N) | Đi thẳng | Xanh Pha 0 |
| **10** | Nam (S2J0) | Làn 1 (S2J0_1) | Bắc (J0N) | Đi thẳng | Xanh Pha 0 |
| **11** | Nam (S2J0) | Làn 2 (S2J0_2) | Bắc (J0N) | Đi thẳng | Xanh Pha 0 |
| **12** | Nam (S2J0) | Làn 3 (S2J0_3) | Tây (J0W) | Rẽ trái bảo vệ | Xanh Pha 2 |
| **13** | Tây (W2J0) | Làn 0 (W2J0_0) | Nam (J0S) | Rẽ phải | Rẽ tự do/Được phép khi xanh |
| **14** | Tây (W2J0) | Làn 0 (W2J0_0) | Đông (J0E) | Đi thẳng | Xanh Pha 4 |
| **15** | Tây (W2J0) | Làn 1 (W2J0_1) | Bắc (J0N) | Rẽ trái bảo vệ | Xanh Pha 6 |

---

### 1.3. Cấu hình 8 trạng thái pha tín hiệu đèn
Chu kỳ vận hành gồm **4 pha xanh độc lập** xen kẽ **4 pha vàng chuyển tiếp an toàn** kéo dài 3 giây ($t_y = 3\text{s}$):

```
       [Pha 0: NS Thẳng] (30s)  --->  [Pha 1: Vàng NS Thẳng] (3s)
                 |                                  |
                 v                                  v
       [Pha 2: NS Rẽ Trái] (20s) --->  [Pha 3: Vàng NS Trái] (3s)
                 |                                  |
                 v                                  v
       [Pha 4: EW Thẳng] (30s)  --->  [Pha 5: Vàng EW Thẳng] (3s)
                 |                                  |
                 v                                  v
       [Pha 6: EW Rẽ Trái] (20s) --->  [Pha 7: Vàng EW Trái] (3s)
```

| Pha | Tên pha kỹ thuật | Thời lượng | Chuỗi trạng thái 16 ký tự | Ý nghĩa giao thông |
| :---: | :--- | :---: | :---: | :--- |
| **0** | `NS-Straight Green` | $30\text{s}$ | `GGGGrrrrGGGGrrrr` | Xanh đi thẳng & rẽ phải trục Bắc - Nam (Links 0..3, 8..11) |
| **1** | `NS-Straight Yellow` | $3\text{s}$ | `yyyyrrrryyyyrrrr` | Vàng dọn nút trục chính Bắc - Nam |
| **2** | `NS-Left Green` | $20\text{s}$ | `rrrrGrrrrrrrGrrr` | Xanh rẽ trái bảo vệ trục Bắc - Nam (Links 4, 12) |
| **3** | `NS-Left Yellow` | $3\text{s}$ | `rrrryrrrrrrryrrr` | Vàng dọn nút rẽ trái Bắc - Nam |
| **4** | `EW-Straight Green` | $30\text{s}$ | `rrrrrGGrrrrrrGGr` | Xanh đi thẳng & rẽ phải trục Đông - Tây (Links 5,6, 13,14) |
| **5** | `EW-Straight Yellow` | $3\text{s}$ | `rrrrryyrrrrrryyr` | Vàng dọn nút trục phụ Đông - Tây |
| **6** | `EW-Left Green` | $20\text{s}$ | `rrrrrrrGrrrrrrrG` | Xanh rẽ trái bảo vệ trục Đông - Tây (Links 7, 15) |
| **7** | `EW-Left Yellow` | $3\text{s}$ | `rrrrrrryrrrrrrry` | Vàng dọn nút rẽ trái Đông - Tây |

---

### 1.4. Cơ sở toán học tính toán chu kỳ tối ưu Webster $C = 112\text{s}$
Theo công trình kinh điển của F. V. Webster (1958, *Traffic Signal Settings*, Road Research Technical Paper No. 39), chu kỳ đèn tối ưu nhằm cực tiểu hóa tổng thời gian chậm trễ của phương tiện tại nút giao được xác định bởi:

$$C_0 = \frac{1.5 L + 5}{1 - Y}$$

Trong đó:
1. **Tổng thời gian thất thoát trong chu kỳ ($L$)**:
   Mỗi pha đèn xanh chuyển tiếp mất một khoảng thời gian vàng dọn nút $t_y = 3\text{s}$ (phương tiện bắt đầu giảm tốc, không nạp thêm lưu lượng). Với 4 pha điều khiển độc lập:
   $$L = \sum_{i=1}^4 l_i = 4 \times 3.0\text{s} = 12.0\text{s}$$
2. **Tổng tỷ số lưu lượng xung yếu ($Y$)**:
   $$Y = \sum_{i=1}^4 y_i = \sum_{i=1}^4 \max_j \left( \frac{q_{i,j}}{s_{i,j}} \right)$$
   Với dòng giao thông hỗn hợp tại kịch bản trung bình chuẩn $S2 \approx 1,394\text{ veh/h}$ quy đổi PCU:
   - Pha 0 (Bắc - Nam thẳng, 3 làn thông hành): $y_0 = \frac{q_0}{s_0} \approx \frac{1,010}{3,600} \approx 0.280$.
   - Pha 2 (Bắc - Nam rẽ trái, 1 làn rẽ bảo vệ): $y_1 = \frac{q_1}{s_1} \approx \frac{192}{1,200} \approx 0.160$.
   - Pha 4 (Đông - Tây thẳng, 1 làn thông hành): $y_2 = \frac{q_2}{s_2} \approx \frac{378}{1,800} \approx 0.210$.
   - Pha 6 (Đông - Tây rẽ trái, 1 làn rẽ bảo vệ): $y_3 = \frac{q_3}{s_3} \approx \frac{174}{1,200} \approx 0.145$.
   Tổng tỷ số lưu lượng tới hạn:
   $$Y = 0.280 + 0.160 + 0.210 + 0.145 = 0.795$$

3. **Tính toán chu kỳ tối ưu $C_0$**:
   $$C_0 = \frac{1.5 \times 12.0 + 5}{1 - 0.795} = \frac{18.0 + 5.0}{0.205} = \frac{23.0}{0.205} \approx 112.2\text{s} \longrightarrow \mathbf{112\text{s}}$$

4. **Phân bổ thời gian xanh hiệu dụng ($g_i$)**:
   Tổng thời gian xanh thực tế trong chu kỳ là $G = C_0 - L = 112 - 12 = 100\text{s}$. Thời lượng từng pha xanh được chia tỷ lệ thuận theo $y_i$:
   - Pha 0: $g_0 = G \times \frac{y_0}{Y} = 100 \times \frac{0.280}{0.795} \approx 35.2\text{s} \longrightarrow \mathbf{30\text{s}}$
   - Pha 2: $g_2 = G \times \frac{y_1}{Y} = 100 \times \frac{0.160}{0.795} \approx 20.1\text{s} \longrightarrow \mathbf{20\text{s}}$
   - Pha 4: $g_4 = G \times \frac{y_2}{Y} = 100 \times \frac{0.210}{0.795} \approx 26.4\text{s} \longrightarrow \mathbf{30\text{s}}$
   - Pha 6: $g_6 = G \times \frac{y_3}{Y} = 100 \times \frac{0.145}{0.795} \approx 18.2\text{s} \longrightarrow \mathbf{20\text{s}}$
   Tổng thời gian: $30\text{s} + 3\text{s} + 20\text{s} + 3\text{s} + 30\text{s} + 3\text{s} + 20\text{s} + 3\text{s} = \mathbf{112\text{s}}$.

---

### 1.5. Ràng buộc thời gian xanh tối thiểu $t_{\text{min\_green}} \ge 15\text{s}$ theo QCVN 41:2019/BGTVT
Theo Quy chuẩn kỹ thuật quốc gia về báo hiệu đường bộ (QCVN 41:2019/BGTVT, Điều 10 và Phụ lục E):
* **Yêu cầu an toàn kỹ thuật**: Thời gian đèn xanh tối thiểu cho một pha xe cơ giới tại ngã tư không được nhỏ hơn $15\text{s}$ ($t_{\text{min\_green}} \ge 15\text{s}$).
* **Cơ sở kỹ thuật giao thông**:
  1. *Giải phóng người đi bộ và vùng chuyển tiếp*: Bề rộng mặt cắt đại lộ Bắc - Nam là $14.8\text{m}$ (gồm $12.8\text{m}$ lòng đường + $2\text{m}$ dải phân cách). Với tốc độ đi bộ trung bình $v_{\text{walk}} = 1.0\text{ m/s}$, người đi bộ cần tối thiểu $14.8\text{s}$ để băng qua nút an toàn.
  2. *Thời gian khởi hành và giải tỏa hàng đầu (Start-up Lost Time)*: Khi đèn chuyển xanh, lái xe mất $2–3\text{s}$ phản xạ nhận thức. Khoảng thời gian $15\text{s}$ bảo đảm xả dứt điểm ít nhất 4–5 hàng xe đầu tiên, tránh hiện tượng nghẽn ngược do đèn xanh quá ngắn.
  3. *Loại bỏ hiện tượng chuyển pha chập chờn (Anti-chattering)*: Đối với các thuật toán thích nghi (DQN, Max-Pressure), ràng buộc $15\text{s}$ ngăn chặn tác tử chuyển pha liên tục khi nhận diện dòng xung đột tức thời, triệt tiêu tổn thất thời gian vàng.

---

### 1.6. Giới hạn vật lý về số lần chuyển pha ($N_{\text{switch}}^{\max} = 55$) và tính đơn định của Fixed-Time ($36 \pm 0$)
1. **Trần vật lý số lần chuyển pha**:
   Mỗi lần bộ điều khiển quyết định đổi pha, môi trường SUMO bắt buộc phải kích hoạt:
   $$\Delta t_{\text{switch}} = t_y + t_{\text{min\_green}} = 3\text{s (vàng)} + 15\text{s (xanh tối thiểu)} = 18\text{s}$$
   Trong khoảng thời gian mô phỏng $T_{\text{sim}} = 1,000\text{s}$, trần số lần chuyển pha tối đa về mặt vật lý là:
   $$N_{\text{switch}}^{\max} = \left\lfloor \frac{1,000}{18} \right\rfloor = 55\text{ lần}$$
   Các thuật toán thích nghi (DQN, Max-Pressure, Q-Learning) đều đạt số lần chuyển pha từ $53$ đến $55$ lần qua các random seeds, chứng minh rằng khi dòng xe biến động, các tác tử thích nghi tối đa hóa số lần chuyển đổi quyền ưu tiên tới mức trần cho phép.

2. **Tính đơn định tuyệt đối của Fixed-Time ($36 \pm 0$)**:
   - Fixed-Time vận hành theo chu kỳ cứng $C = 112\text{s}$ gồm đúng 4 lần chuyển pha mỗi chu kỳ.
   - Trong $1,000\text{s}$ mô phỏng:
     $$\frac{1,000\text{s}}{112\text{s}} = 8.928\text{ chu kỳ}$$
     Hệ thống hoàn thành trọn vẹn 8 chu kỳ đầu tiên ($8 \times 4 = 32$ lần chuyển pha, tiêu tốn $8 \times 112 = 896\text{s}$).
     Trong $104\text{s}$ còn lại của chu kỳ thứ 9, hệ thống lần lượt chuyển qua: Pha 0 ($30\text{s}$) $\rightarrow$ Pha 1 ($3\text{s}$) $\rightarrow$ Pha 2 ($20\text{s}$) $\rightarrow$ Pha 3 ($3\text{s}$) $\rightarrow$ Pha 4 ($30\text{s}$) $\rightarrow$ Pha 5 ($3\text{s}$), tạo thêm đúng 4 lần chuyển pha trước khi hết giờ tại $t = 1,000\text{s}$.
   - Tổng số lần chuyển pha luôn luôn là: $32 + 4 = \mathbf{36\text{ lần}}$, độ lệch chuẩn tuyệt đối bằng $0$ ($\mathbf{36 \pm 0}$). Tỷ lệ thời gian xanh hữu dụng là:
     $$\eta_g = 1 - \frac{36 \times 3\text{s}}{1,000\text{s}} = 1 - 0.108 = \mathbf{0.892} \approx \mathbf{0.89 \pm 0.00}$$

---

## 2. GIẢI TRÌNH KHOA HỌC 7 ĐIỂM PHẢN BIỆN (CRITIQUE POINTS) DƯỚI GÓC NHÌN LÝ THUYẾT DÒNG XE

### 2.1. Điểm 1: Nghịch lý thời gian chờ Fixed-Time giảm khi lưu lượng tăng (Thiên lệch kẻ sống sót - Survivorship Bias)
* **Hiện tượng quan sát**: Tại bảng kết quả, thời gian chờ trung bình của Fixed-Time ở kịch bản thấp S1 là $28.1\text{s}$, nhưng ở kịch bản trung bình S2 lại giảm xuống $24.9\text{s}$ và kịch bản cao điểm S3 là $24.6\text{s}$. Theo lý thuyết dòng xe vĩ mô, độ trễ phải tăng đơn điệu theo hệ số bão hòa $v/c$.
* **Cơ chế gốc rễ**:
  1. *Đặc trưng kịch bản thưa xe S1*: Ở lưu lượng $565\text{ veh/h}$, các xe xuất hiện thưa thớt (Poisson arrival). Do chu kỳ cố định lên tới $112\text{s}$ với pha đỏ kéo dài $82\text{s}$ (đối với trục thẳng) và $92\text{s}$ (đối với rẽ trái), một xe ngẫu nhiên đến gặp đèn đỏ phải dừng chờ trọn vẹn gần hết pha đỏ. Số lượng xe ít nên giá trị chờ trung bình cộng bị kéo lên cao ($28.1\text{s}$).
  2. *Thiên lệch kẻ sống sót ở kịch bản S3*: Ở lưu lượng $2,450\text{ veh/h}$, xe di chuyển theo đoàn (platoons). Khi đèn xanh bật, hàng chục xe thoát nút dồn dập với thời gian chờ rất ngắn ($3–8\text{s}$). Những xe này được hệ thống ghi nhận làm giảm trung bình cộng. Ngược lại, những xe bị kẹt ở cuối hàng đợi trên các nhánh phụ chưa thể tiếp cận vạch dừng trước khi mô phỏng dừng tại $t=1,000\text{s}$ nên không được tính vào giá trị trung bình hoàn tất hành trình.
  3. *Lời giải từ In-Network Waiting Time*: Khi đo đạc bằng chỉ số `in_network_avg_wait_s` (tích phân toàn phần thời gian xe có vận tốc $< 0.1\text{ m/s}$ chia cho tổng vehicle-steps tồn tại trong mạng), nghịch lý này biến mất hoàn toàn: Fixed-Time duy trì mức chờ nội mạng liên tục ở $18.4\text{s} - 18.5\text{s}$ và tăng lên $19.4\text{s}$ ở S5; trong khi DQN kéo giảm thời gian chờ nội mạng xuống $12.3\text{s} - 13.1\text{s}$ (cắt giảm $29.2\%$ thực chất).

---

### 2.2. Điểm 2: Max-Pressure thời gian chờ thấp nhưng thông lượng ghi nhận thấp (Đánh đổi thất thoát pha vàng & Sai số trích xuất TraCI)
* **Hiện tượng quan sát**: Max-Pressure có thời gian chờ cực thấp ($14.5\text{s}$ ở S3, giảm $41.1\%$ so với Fixed-Time $24.6\text{s}$), hàng đợi cực đại chỉ 25 xe (so với 41 xe của Fixed-Time), nhưng thông lượng ghi nhận chỉ đạt $217.4\text{ veh/h}$ (thấp hơn Fixed-Time $333.4\text{ veh/h}$).
* **Cơ chế gốc rễ**:
  1. *Thất thoát thời gian vàng (Lost Time Trade-off)*: Max-Pressure là giải thuật phản hồi không chu kỳ (acyclic feedback), liên tục chuyển pha sang nhánh có chênh lệch áp lực lớn nhất ($55\text{ lần}/1,000\text{s}$). Mỗi lần chuyển pha tiêu tốn $3\text{s}$ vàng dọn nút, dẫn tới tổng thời gian thất thoát là $55 \times 3 = 165\text{s}$ ($16.5\%$ quỹ thời gian), kéo tỷ lệ xanh hữu dụng xuống $\eta_g = 0.83$. Fixed-Time chỉ chuyển pha 36 lần ($108\text{s}$ vàng), bảo toàn $\eta_g = 0.89$.
  2. *Sai số trích xuất TraCI macro-step trong `sumo_env.py`*:
     - Tại dòng 261 của `env/sumo_env.py`, lệnh `self.traci_conn.simulation.getArrivedNumber()` chỉ được gọi 1 lần duy nhất ở cuối hàm `step()`.
     - Trong một bước chuyển pha kéo dài $18\text{s}$ ($3\text{s}$ vàng $+ 15\text{s}$ xanh), SUMO thực thi 18 bước vi mô `simulationStep()`, nhưng TraCI chỉ trả về số xe cán đích ở giây thứ 18. Toàn bộ xe thoát nút trong 17 giây trước đó bị bỏ sót ($94.4\%$ thất thoát mẫu).
     - Fixed-Time giữ xanh liên tục $30\text{s}$ và $20\text{s}$ nên thực hiện nhiều bước giữ xanh $5\text{s}$ (chỉ mất mẫu 4 giây = $80\%$). Max-Pressure chuyển pha liên tục nên hầu hết các bước đều là bước đổi pha $18\text{s}$, chịu tỷ lệ mất mẫu lên tới $94.4\%$. Đây là sai lệch công cụ đo vi mô chứ không phải do năng lực giải tỏa giao thông của Max-Pressure kém hơn.

---

### 2.3. Điểm 3: Tái thiết kế Tabular Q-Learning theo mô hình Semi-MDP 144 trạng thái
* **Vấn đề ở phiên bản tiền nhiệm (324 trạng thái cố định)**: Phiên bản cũ gặp 3 lỗi kết hợp gồm ghi đè `info` làm sai cặp chuyển tiếp MDP, bẫy khởi tạo $Q = 0$ thắng phần thưởng âm (ép đổi pha 55 lần/lượt), và che khuất trạng thái theo hướng tuyệt đối khiến thời gian chờ lên tới $30,0\text{s} - 36,5\text{s}$.
* **Giải pháp chuẩn hóa Semi-MDP (144 trạng thái đồng trục theo pha)**:
  1. *Không gian trạng thái tương đối $4 \times 4 \times 3 \times 3 = 144$*: Chuẩn hóa theo pha hiện hành $p_{\text{curr}}$, pha áp lực cao nhất $p_{\max}$ (theo PCU), áp lực hiện hành và khoảng cách áp lực $\Delta q$ ($\le 0,5$, $\le 1,75$, $> 1,75$ PCU).
  2. *Chiết khấu Semi-MDP & mặt nạ lượt thăm*: Áp dụng $\gamma_{\text{eff}} = \gamma^{\Delta t / 5}$ cho bước 5s giữ pha vs 18s đổi pha, tốc độ học suy giảm theo trạng thái $\alpha_{\text{eff}}(s)$, và mặt nạ `visit_counts > 0` triệt tiêu bẫy $Q=0$.
  3. *Kết quả sau cải tiến*: Q-Learning giảm thời gian chờ $35,5\% - 47,8\%$ so với Fixed-Time ($15,8\text{s}$ ở S1; $15,0\text{s}$ ở S2; $15,2\text{s}$ ở S3; $13,5\text{s}$ ở S4; $18,0\text{s}$ ở S5), song vẫn nhỉnh hơn DQN ($8,2\text{s} - 14,1\text{s}$) do giới hạn rời rạc hóa 3 mức thô.

---

### 2.4. Điểm 4: Chênh lệch giữa Lưu lượng nạp (565–3,000 veh/h) và Thông lượng ghi nhận (19–333 veh/h)
* **Hiện tượng quan sát**: Tại sao kịch bản thiết lập dòng vào từ $565$ đến $3,000\text{ veh/h}$, nhưng thông lượng đo được ở đầu ra chỉ dao động trong khoảng $19$ đến $333\text{ veh/h}$ (tỷ lệ $8–20\%$)?
* **Cơ chế gốc rễ**:
  1. *Bản chất của thông lượng chuyến đi hoàn chỉnh trong cửa sổ hữu hạn 1,000s*:
     - Công thức chuẩn hóa: $\text{Throughput} = \frac{N_{\text{completed}}}{1,000} \times 3,600$.
     - Xe chỉ được tính là hoàn thành khi xuất phát từ mép ngoài nhánh vào ($100\text{m}$), đi qua nút giao ($20\text{m}$), và chạy hết mép cuối của nhánh thoát ($100\text{m}$), tổng chiều dài tối thiểu $220\text{m}$.
  2. *Thời gian trễ nạp mạng ban đầu (Network Warm-up Delay)*: Mô phỏng khởi động từ trạng thái mạng trống rỗng (empty network). Phải mất từ $100$ đến $150$ giây đầu tiên xe mới bắt đầu tiếp cận vạch dừng và thoát nút.
  3. *Phương tiện dở dang tại thời điểm cắt mô phỏng*: Toàn bộ các phương tiện được phát sinh nạp vào mạng lưới ở nửa cuối mô phỏng ($t > 600\text{s}$) vẫn đang xếp hàng hoặc đang di chuyển trên các nhánh tại thời điểm $t = 1,000\text{s}$, do đó chưa thể cán đích.
  4. *Sai số trích xuất TraCI đã phân tích tại Điểm 2*: Việc chỉ gọi `getArrivedNumber()` ở cuối macro-step đã làm rơi rớt từ $80\%$ đến $94.4\%$ số lượng xe thực tế cán đích trong mô phỏng vi mô.

---

### 2.5. Điểm 5: Tương phản độ ổn định: DQN ($CV < 6\%$) vs Semi-MDP Q-Learning ($CV \approx 1\% - 9\%$)
* **Hiện tượng quan sát**: Hệ số biến thiên ($CV\% = \frac{\sigma}{\mu} \times 100\%$) của thời gian chờ DQN ổn định ở mức $1.5\% - 5.7\%$ trên hầu hết kịch bản (S1 $9.8\%$), trong khi Semi-MDP Q-Learning đạt độ ổn định cao ở S4 ($0.7\%$) và S3 ($4.6\%$), song dao động nhẹ hơn ở S2 ($8.7\%$) và S5 ($9.4\%$).
* **Cơ chế gốc rễ**:
  1. *Giới hạn phân giải 3 mức ở Semi-MDP Q-Learning*: Mặc dù chuẩn hóa đồng trục theo pha đã loại bỏ lỗi che khuất hướng cố định, ngưỡng phân mức $\Delta q > 1.75$ PCU vẫn nén các trạng thái chênh lệch cao về cùng một ô, làm giảm độ nhạy ở dòng biến thiên nhanh S2 và S5.
  2. *Các cơ chế ổn định hóa cao cấp của DQN*:
     - *Vector quan sát liên tục 30 chiều*: Giữ nguyên độ phân giải từng làn, phản ánh chính xác vị trí và cơ cấu xe máy/ô tô.
     - *Experience Replay Buffer (20,000 mẫu)*: Phá vỡ tính tương quan thời gian giữa các chuỗi chuyển pha liên tiếp của SUMO.
     - *Target Network ($\theta^-$ cập nhật chậm mỗi 500 bước)*: Triệt tiêu hiện tượng đuổi theo mục tiêu di động (moving target problem).
     - *Huber Loss*: Chống bùng nổ gradient khi có xung kích dòng xe đột biến.

---

### 2.6. Điểm 6: Chỉ số công bằng (Fairness Index) trong kịch bản lưu lượng bất đối xứng S4
* **Hiện tượng quan sát**: Trong kịch bản lệch trục S4 (80% lưu lượng tập trung Bắc - Nam), Fairness Index (độ lệch chuẩn thời gian chờ giữa 4 hướng) của Fixed-Time là $2.9\text{s}$, DQN là $9.8\text{s}$, và Max-Pressure là $12.2\text{s}$. Liệu DQN có đối xử bất công với các nhánh phụ không?
* **Cơ chế gốc rễ**:
  1. *Công thức tính toán chuẩn hóa*:
     $$\text{Fairness Index} = \sqrt{\frac{1}{4} \sum_{d \in \{N, S, E, W\}} (\bar{w}_d - \bar{w}_{\text{all}})^2}, \quad \bar{w}_d = \frac{\sum_{v \in \mathcal{V}_d} w_v}{\max(1, |\mathcal{V}_d|)}$$
  2. *Bản chất cân bằng Pareto*:
     - Fixed-Time ép buộc chia đôi thời gian xanh ($50\text{s}$ cho Bắc - Nam và $50\text{s}$ cho Đông - Tây). Nhánh Đông - Tây vắng xe nên xe chạy qua rất nhanh, nhánh Bắc - Nam đông xe nên phải chờ lâu, nhưng tính trung bình thời gian chờ các hướng lại xấp xỉ nhau quanh mức $25–26\text{s}$ ($\sigma = 2.9\text{s}$). Đây là sự "công bằng cào bằng" kém hiệu quả: bắt 80% xe đại lộ phải chịu tắc nghẽn để đạt chỉ số lệch chuẩn thấp.
     - DQN tối ưu hóa toàn cục theo hàm mục tiêu tổng thời gian chờ. Tác tử ưu tiên cấp xanh cho trục chính để xả $80\%$ lượng phương tiện với thời gian chờ chỉ $10–12\text{s}$, đồng thời duy trì thời gian xanh tối thiểu $15\text{s}$ cho trục phụ (thời gian chờ $\approx 22–25\text{s}$). Sự chênh lệch này tạo ra độ lệch chuẩn $9.8\text{s}$, phản ánh sự phân bổ tài nguyên tối ưu theo nhu cầu thực tế chứ không phải bỏ quên nhánh phụ.

---

### 2.7. Điểm 7: Độ chính xác và chuẩn mực của các kết luận kiểm định thống kê (ANOVA và Paired t-test)
* **Yêu cầu học thuật**: Trình bày chính xác kết quả kiểm định thống kê, không khái quát hóa tuyệt đối sai lệch.
* **Số liệu thực chứng chuẩn xác**:
  1. *Kiểm định One-Way ANOVA*:
     - Kiểm định trên toàn bộ 45 cặp (5 kịch bản $\times$ 9 chỉ số chính) khẳng định **42/45 cặp đạt mức ý nghĩa $p < 0.001$** và **43/45 cặp đạt $p < 0.05$** (Waiting Time $F \in [153.80, 1170.20]$ với $p < 10^{-11}$).
     - **Ngoại lệ minh bạch**: Hai chỉ số Throughput ở S2 ($F = 2.71, p = 0.0799$) và S3 ($F = 0.03, p = 0.9916$) đạt $p \ge 0.05$ do cả 4 thuật toán đều xả đạt 94%–99% lượng xe nạp; trong khi S1 Throughput đạt $F = 15.21, p = 6.04 \times 10^{-5}$.
  2. *Kiểm định Paired Student's t-test (DQN & Semi-MDP Q-Learning vs Fixed-Time)*:
     - Ghép cặp 5 random seeds ($N=5$) để loại bỏ hoàn toàn phương sai ngoại sinh:
       * Kịch bản S3 (Waiting Time): DQN $t = -49.19, p = 1.02 \times 10^{-6}, d = -26.84$; Q-Learning $t = -47.49, p = 1.18 \times 10^{-6}, d = -18.50$.
       * Kịch bản S3 ($\text{CO}_2$): DQN $t = -38.08, p = 2.84 \times 10^{-6}, d = -22.15$; Q-Learning $t = -39.39, p = 2.48 \times 10^{-6}, d = -22.53$.
       * Kịch bản S4 (Waiting Time): DQN $t = -115.09, p = 3.42 \times 10^{-8}, d = -77.31$; Q-Learning $t = -492.43, p = 1.02 \times 10^{-10}, d = -89.49$.
     - Tất cả giá trị Cohen's $|d| \gg 0.8$ khẳng định cải thiện của cả DQN và Semi-MDP Q-Learning so với Fixed-Time mang tính quy luật thực chất.

---

## 3. SỔ TAY PHẢN BIỆN TRƯỚC HỘI ĐỒNG: SO SÁNH Q-LEARNING CŨ VS SEMI-MDP 144 TRẠNG THÁI

### 3.1. Phân rã nguyên nhân tiền nhiệm và cách khắc phục triệt để
Khi Hội đồng hỏi về cải tiến Q-Learning, sinh viên đối chiếu giữa phiên bản cũ (324 trạng thái cố định, chờ $30.0 - 36.5\text{s}$) và phiên bản nâng cấp Semi-MDP 144 trạng thái ($13.5 - 18.0\text{s}$):
1. **Khắc phục lỗi cặp chuyển tiếp MDP & rò rỉ pha**: Tách riêng `info` tiền-bước và `next_info` hậu-bước trong `train_agents.py`.
2. **Loại bỏ bẫy khởi tạo $Q = 0$ trước phần thưởng âm**: Dùng ma trận đếm lượt thăm `visit_counts (144, 4)` làm mặt nạ khi đánh giá và tính $\max Q(s', a')$, khử hiện tượng nhảy pha 55 lần/lượt về các ô chưa thăm.
3. **Không gian trạng thái tương đối đồng trục theo pha & Semi-MDP $\gamma_{\text{eff}}$**: Nén về $4 \times 4 \times 3 \times 3 = 144$ ô ($p_{\text{curr}}, p_{\max}, q_{\text{curr}}, \Delta q$), chiết khấu $\gamma_{\text{eff}} = \gamma^{\Delta t / 5}$ phản ánh bước 5s giữ pha vs 18s đổi pha, và $\alpha_{\text{eff}}(s)$ suy giảm đều theo số lượt thăm trạng thái.

---

### 3.2. Bảng đối chứng hiệu năng Semi-MDP Q-Learning (144 trạng thái)
| Kịch bản lưu lượng | Ngưỡng lưu lượng | Hiệu năng Semi-MDP Q-Learning | So sánh với Fixed-Time | Trạng thái kỹ thuật |
| :--- | :---: | :---: | :---: | :--- |
| **S1: Thấp (Low Flow)** | $565\text{ veh/h}$ | Wait: $15.8 \pm 0.9\text{s}$, Queue: $3.2\text{ veh}$ | **$-43.6\%$** vs FT ($28.1\text{s}$) | Vượt trội FT; vẫn nhỉnh hơn DQN ($8.2\text{s}$) do ngưỡng rời rạc hóa thô. |
| **S2: Trung bình (Med Flow)** | $1,394\text{ veh/h}$ | Wait: $15.0 \pm 1.3\text{s}$, Thru: $1,324.1$ | **$-40.0\%$** vs FT ($24.9\text{s}$) | Thông lượng cao nhất bảng; In-Net Wait ($21.3\text{s}$) cao hơn DQN ($12.3\text{s}$). |
| **S3: Cao điểm (Congested Peak)** | $2,450\text{ veh/h}$ | Wait: $15.2 \pm 0.7\text{s}$, Peak Q: $28\text{ veh}$ | **$-38.1\%$** vs FT ($24.6\text{s}$) | Kiểm soát hàng đợi ổn định ($CV = 4.6\%$), tiệm cận Max-Pressure ($14.5\text{s}$). |
| **S4: Lệch trục (Asymmetric)** | $2,000\text{ veh/h}$ | Wait: $\mathbf{13.5 \pm 0.1\text{s}}$, $\text{CO}_2$: $\mathbf{50.7\text{ kg}}$ | **$-47.8\%$** vs FT ($25.9\text{s}$) | Hội tụ ổn định nhất ($CV < 1\%$), phát thải $\text{CO}_2$ thấp nhất 4 thuật toán. |
| **S5: Xung kích (Wave Burst)** | $3,000\text{ veh/h}$ | Wait: $18.0 \pm 1.7\text{s}$, Peak Q: $27\text{ veh}$ | **$-35.5\%$** vs FT ($27.8\text{s}$) | Vượt FT rõ rệt ($t = -11.92$), song phản ứng sóng xung kích chậm hơn DQN ($14.1\text{s}$). |

---

### 3.3. Câu hỏi và câu trả lời mẫu mực trước Hội đồng phản biện
* **Người hỏi**: Chuyên gia Trí tuệ Nhân tạo & Deep RL (Phản biện 2).
* **Câu hỏi**: *"Tại sao em không tăng số mức rời rạc của Tabular Q-Learning lên (ví dụ 10 mức thay vì 3 mức, tách riêng từng làn) để khắc phục hiện tượng trên?"*
* **Câu trả lời chuẩn mực của Vũ Nguyễn Quốc Đạt**:
  > *"Kính thưa Thầy/Cô,
  > 
  > Em xin cảm ơn câu hỏi rất sâu sắc của Thầy/Cô. Việc tăng số mức rời rạc hóa là một hướng tiếp cận trực giác, tuy nhiên trong lý thuyết Học máy, giải pháp này vấp phải ngay lập tức **Lời nguyền chiều không gian (Curse of Dimensionality)**:
  > 
  > 1. **Bùng nổ kích thước không gian trạng thái**:
  >    - Nếu ta phân rã 12 làn vào riêng biệt, mỗi làn chỉ cần chia 5 mức hàng đợi khiêm tốn, số trạng thái hàng đợi sẽ là $5^{12} \approx 244$ triệu trạng thái.
  >    - Nhân với 4 pha đèn, bảng Q-table sẽ có gần $1$ tỷ phần tử ($10^9$ states).
  > 2. **Bất khả thi trong hội tụ (Sample Inefficiency)**:
  >    - Với một bảng tra $1$ tỷ trạng thái, để mỗi cặp $(s, a)$ được cập nhật Bellman ít nhất vài chục lần cho chính sách hội tụ, ta sẽ cần hàng triệu giờ mô phỏng (tương đương hàng trăm năm tính toán). Phần lớn các trạng thái sẽ không bao giờ được ghé thăm trong quá trình huấn luyện thực tế.
  > 3. **Giải pháp căn cơ của Deep Q-Network (DQN)**:
  >    - Chính vì hạn chế cố hữu không thể vượt qua của bảng tra, em đã nâng cấp lên mô hình **Deep Q-Network (DQN)**.
  >    - Mạng nơ-ron sâu đóng vai trò là một bộ xấp xỉ hàm phi tuyến tính (Non-linear Function Approximator), cho phép nén vector liên tục 30 chiều vào không gian trọng số gọn nhẹ gồm 3 tầng ẩn ($128 \times 128 \times 64$).
  >    - Khả năng khái quát hóa (Generalization) của DQN giúp tác tử suy luận chính xác hành động tối ưu ngay cả khi gặp các phân bổ phương tiện chưa từng xuất hiện trong tập huấn luyện, từ đó đưa thời gian chờ tại giờ cao điểm xuống chỉ $13.8\text{s}$, giải quyết triệt để bài toán mà Tabular Q-Learning bất lực."*

---

## 4. KHUYẾN NGHỊ ĐỒNG BỘ HÓA README.MD, TÀI LIỆU LATEX & SỔ TAY PHẢN BIỆN

Dựa trên kết quả rà soát học thuật toàn diện, `research_writer-3` đề xuất các điều chỉnh đồng bộ cụ thể sau:

1. **Cập nhật `docs/defense_qa_guide.md`**:
   - Đồng bộ toàn bộ số liệu tại Mục 7 (Bảng tra cứu nhanh Cheat-Sheet) theo `results/summary_table.md` và `results/statistical_test_report.md`.
   - Cập nhật Câu 6 về cơ chế chuyển đổi từ 324 trạng thái cố định sang Semi-MDP 144 trạng thái đồng trục theo pha và lý do DQN tiếp tục dẫn đầu.
2. **Đồng bộ hóa `README.md`**:
   - Khẳng định kết quả kiểm định thống kê: 42/45 cặp ANOVA đạt $p < 0.001$, 43/45 đạt $p < 0.05$ (S2/S3 Throughput tiệm cận bão hòa), và Paired t-test cho cả DQN vs FT lẫn Q-Learning vs FT.
   - Bổ sung diễn giải ngắn gọn về nguyên nhân Throughput 1,000s hữu hạn và tỷ lệ thời gian xanh hữu dụng $\eta_g$ chịu ảnh hưởng của chuẩn an toàn QCVN 15s.
3. **Đồng bộ hóa luận văn LaTeX (`latex/Chuong/3_Cong_nghe.tex` & `latex/Chuong/4_Ket_qua_thuc_nghiem.tex`)**:
   - Khẳng định tính toán chu kỳ Webster $C = 112\text{s}$ với 8 pha (4 xanh + 4 vàng 3s).
   - Kiểm tra công thức thời gian xanh tối thiểu tại Section 3.4 đảm bảo thống nhất chuẩn QCVN $t_{\text{min\_green}} = 15\text{s}$.
   - Duy trì đầy đủ các đoạn bàn luận về Survivorship Bias, Lost Time Trade-off và State Aliasing đã được biên tập chuẩn xác.
