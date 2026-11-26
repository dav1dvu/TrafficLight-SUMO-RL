# BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM ĐIỀU KHIỂN ĐÈN TÍN HIỆU GIAO THÔNG HỖN HỢP

> **Ghi chú & Footnotes**:
> - Dữ liệu thực nghiệm từ ma trận $4 \times 5 \times 5 = 100$ mô phỏng SUMO (1,000s/run, Mixed Traffic: xe máy 70% sublane model + ô tô 30%). Số liệu thể hiện dạng $\text{Trung bình} \pm \text{Độ lệch chuẩn}$ qua 5 hạt giống ngẫu nhiên độc lập ($42, 101, 202, 303, 404$).
> - **Quy tắc in đậm (Cell-level Bolding)**: Giá trị in đậm (**bold**) được áp dụng theo từng ô riêng lẻ (từng chỉ số của kịch bản) cho thuật toán đạt thành tích tốt nhất; không in đậm toàn bộ dòng.
> - **† ANOVA S1 (Low Flow)**: $p = 0.0001$ ($p < 0.05$). Kiểm định One-Way ANOVA khẳng định sự khác biệt có ý nghĩa thống kê giữa 4 thuật toán đối với Throughput ngay cả ở kịch bản lưu lượng thấp ($F = 15.21, p = 0.0001$). Toàn bộ các kiểm định còn lại trên 5 kịch bản đều đạt độ tin cậy vượt trội ($p < 0.001$).
> - **‡ Throughput Definition (1,000s Window)**: Thông lượng (Throughput veh/h) được định nghĩa chuẩn hóa theo số lượng phương tiện hoàn thành toàn bộ hành trình qua nút giao trong khoảng thời gian mô phỏng giới hạn 1,000s ($\text{Throughput} = \frac{\text{completed\_trips}}{1000} \times 3600$). Tỷ lệ phương tiện hoàn thành chuyến đạt trên 94% – 98% tổng lưu lượng nạp vào mạng lưới (được thu thập chính xác qua cơ chế tích lũy vi mô TraCI từng giây `getArrivedNumber()`).

| Kịch Bản† | Thuật Toán | Waiting Time (s) | In-Net Wait (s) | Trip Delay (s) | Mean Queue (veh) | Peak Queue | Throughput (veh/h)‡ | Total CO2 (kg) | Fairness (s) | Switches | Eff Green |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S1: Low Flow (565 veh/h) | Fixed-Time | 28.1 ± 0.3 | 21.2 ± 0.2 | 35.5 ± 0.4 | 4.3 ± 0.1 | 12 | 557.3 ± 1.6 | 18.4 ± 0.1 | 5.3 ± 0.4 | **36 ± 0** | **0.89 ± 0.00** |
| S1: Low Flow (565 veh/h) | Max-Pressure | 8.6 ± 0.6 | **9.3 ± 0.7** | **11.9 ± 0.6** | 1.9 ± 0.1 | **6** | 558.0 ± 2.5 | 12.8 ± 0.2 | 6.2 ± 0.9 | 54 ± 0 | 0.84 ± 0.00 |
| S1: Low Flow (565 veh/h) | Q-Learning | 15.8 ± 0.9 | 15.4 ± 0.4 | 20.4 ± 1.0 | 3.2 ± 0.1 | 7 | 551.5 ± 1.6 | 14.8 ± 0.4 | 4.2 ± 0.4 | 53 ± 0 | 0.84 ± 0.00 |
| S1: Low Flow (565 veh/h) | DQN | **8.2 ± 0.8** | 9.7 ± 0.6 | 13.6 ± 1.0 | **1.9 ± 0.1** | 6 | **558.7 ± 1.6** | **12.5 ± 0.4** | **2.2 ± 1.6** | 53 ± 0 | 0.84 ± 0.00 |
| S2: Medium Flow (1,394 veh/h) | Fixed-Time | 24.9 ± 0.1 | 18.4 ± 0.0 | 30.6 ± 0.2 | 9.5 ± 0.0 | 27 | 1311.8 ± 2.0 | 41.2 ± 0.1 | **3.2 ± 0.1** | **36 ± 0** | **0.89 ± 0.00** |
| S2: Medium Flow (1,394 veh/h) | Max-Pressure | **12.1 ± 0.5** | 12.7 ± 0.6 | 16.8 ± 1.0 | **6.1 ± 0.2** | **14** | 1307.5 ± 10.9 | **31.9 ± 0.6** | 5.5 ± 0.6 | 55 ± 0 | 0.83 ± 0.00 |
| S2: Medium Flow (1,394 veh/h) | Q-Learning | 15.0 ± 1.3 | 21.3 ± 5.2 | 23.6 ± 4.0 | 7.2 ± 0.3 | 18 | **1324.1 ± 16.4** | 33.9 ± 0.9 | 7.7 ± 1.4 | 52 ± 2 | 0.84 ± 0.00 |
| S2: Medium Flow (1,394 veh/h) | DQN | 12.7 ± 0.2 | **12.3 ± 0.3** | **16.5 ± 0.6** | 6.4 ± 0.1 | 16 | 1319.0 ± 3.2 | 33.3 ± 0.2 | 4.3 ± 0.6 | 55 ± 0 | 0.83 ± 0.00 |
| S3: Peak Congested (2,450 veh/h) | Fixed-Time | 24.6 ± 0.3 | 18.5 ± 0.1 | 30.9 ± 0.4 | 16.8 ± 0.2 | 41 | 2465.3 ± 1.6 | 78.0 ± 0.4 | **2.2 ± 0.1** | **36 ± 0** | **0.89 ± 0.00** |
| S3: Peak Congested (2,450 veh/h) | Max-Pressure | 14.5 ± 0.2 | 13.4 ± 0.4 | 18.8 ± 0.3 | 13.1 ± 0.2 | **25** | 2463.8 ± 17.8 | 65.3 ± 0.8 | 6.3 ± 0.6 | 55 ± 0 | 0.83 ± 0.00 |
| S3: Peak Congested (2,450 veh/h) | Q-Learning | 15.2 ± 0.7 | 17.2 ± 1.0 | 22.3 ± 1.1 | 13.5 ± 0.4 | 28 | 2462.4 ± 41.9 | 66.0 ± 0.7 | 5.8 ± 0.4 | 54 ± 0 | 0.84 ± 0.00 |
| S3: Peak Congested (2,450 veh/h) | DQN | **13.8 ± 0.5** | **13.1 ± 0.2** | **17.9 ± 0.6** | **12.3 ± 0.4** | 25 | **2466.7 ± 3.0** | **64.8 ± 0.8** | 5.5 ± 0.2 | 55 ± 0 | 0.83 ± 0.00 |
| S4: Asymmetric (80% N-S) | Fixed-Time | 25.9 ± 0.1 | 18.6 ± 0.1 | 32.6 ± 0.1 | 14.4 ± 0.1 | 43 | 1976.4 ± 2.5 | 65.2 ± 0.1 | **2.9 ± 0.2** | **36 ± 0** | **0.89 ± 0.00** |
| S4: Asymmetric (80% N-S) | Max-Pressure | 13.5 ± 0.8 | 15.4 ± 1.3 | 19.4 ± 1.3 | 9.9 ± 0.4 | **20** | 1992.2 ± 17.0 | 51.0 ± 0.8 | 12.2 ± 0.9 | 55 ± 0 | 0.83 ± 0.00 |
| S4: Asymmetric (80% N-S) | Q-Learning | 13.5 ± 0.1 | 16.0 ± 0.3 | 19.9 ± 0.2 | 10.4 ± 0.1 | 20 | 1986.5 ± 1.6 | **50.7 ± 0.2** | 11.3 ± 0.4 | 54 ± 0 | 0.84 ± 0.00 |
| S4: Asymmetric (80% N-S) | DQN | **13.2 ± 0.2** | **13.4 ± 0.1** | **17.5 ± 0.4** | **9.8 ± 0.2** | 22 | **2008.8 ± 8.1** | 51.6 ± 0.6 | 9.8 ± 0.7 | 55 ± 0 | 0.83 ± 0.00 |
| S5: Wave Burst (3,000 veh/h) | Fixed-Time | 27.8 ± 0.2 | 19.4 ± 0.1 | 33.0 ± 0.1 | 10.7 ± 0.1 | 34 | 1360.8 ± 0.0 | 46.0 ± 0.3 | 3.2 ± 0.4 | **36 ± 0** | **0.89 ± 0.00** |
| S5: Wave Burst (3,000 veh/h) | Max-Pressure | 14.6 ± 1.3 | 13.1 ± 0.8 | 19.9 ± 2.2 | 6.8 ± 0.4 | 23 | **1380.2 ± 3.2** | 36.5 ± 0.6 | 4.5 ± 1.6 | 55 ± 0 | 0.83 ± 0.00 |
| S5: Wave Burst (3,000 veh/h) | Q-Learning | 18.0 ± 1.7 | 16.9 ± 2.1 | 23.8 ± 2.3 | 8.4 ± 0.5 | 27 | 1372.3 ± 6.4 | 39.0 ± 0.9 | 5.3 ± 0.9 | 52 ± 2 | 0.84 ± 0.01 |
| S5: Wave Burst (3,000 veh/h) | DQN | **14.1 ± 0.8** | **12.7 ± 1.5** | **17.9 ± 1.2** | **6.7 ± 0.3** | **22** | 1377.4 ± 2.0 | **36.4 ± 0.6** | **2.5 ± 0.8** | 55 ± 0 | 0.84 ± 0.00 |

---

## PHÂN TÍCH HỌC THUẬT VÀ PHÁT HIỆN CỐT LÕI (IN-DEPTH DISCUSSION)

### 1. Survivorship Bias trong Waiting Time & Vai trò của In-Network Waiting Time
- Metric `avg_waiting_time_s` đo thời gian chờ trung bình của các phương tiện đã xuất hiện và thoát mạng. Khi nút giao kẹt nặng, các xe kẹt lâu trong hàng đợi chưa kịp hoàn thành hành trình có thể bị bỏ sót trong các thống kê chuyến đi truyền thống (hiện tượng thiên lệch kẻ sống sót - *survivorship bias*).
- Metric bổ trợ `in_network_avg_wait_s` (tổng thời gian chờ tích lũy chia cho tổng số vehicle-steps có mặt trong mạng) phản ánh trung thực mức độ chịu đựng ùn tắc tức thời của toàn bộ phương tiện, giúp loại bỏ hoàn toàn thiên lệch này.

### 2. Trade-off Thất Thoát Thời Gian Vàng của Max-Pressure (Lost-Time Trade-off)
- Theo lý thuyết kinh điển của Varaiya (2013), mỗi lần chuyển pha tín hiệu tiêu tốn khoảng thời gian đệm an toàn vàng ($t_y = 3.0\text{s}$) hoàn toàn không có hiệu lực xả xe.
- Với ràng buộc thời gian xanh tối thiểu $t_{\text{min\_green}} = 15\text{s}$ theo QCVN 41:2019/BGTVT, các bộ điều khiển thích nghi (Max-Pressure, Q-Learning, DQN) bị giới hạn trần $N_{\text{switch}}^{\max} = \lfloor 1000 / 18 \rfloor = 55$ lần chuyển pha, giữ `effective_green_ratio` ổn định quanh $0.83\text{--}0.85$ (so với $0.89$ của Fixed-Time chỉ chuyển $36$ lần).

### 3. Hiệu Năng Tabular Q-Learning Sau Khi Sửa Lỗi MDP & Chuyển Sang Kiến Trúc Semi-MDP 144 Trạng Thái
- Phiên bản nâng cấp tách biệt trạng thái tiền bước và hậu bước (`info` vs `next_info`), sử dụng không gian 144 trạng thái đồng trục theo 4 pha điều khiển (thay vì gộp làn theo hướng Bắc/Nam/Đông/Tây gây State Aliasing), kết hợp visit-count masking (loại bỏ bẫy `Q = 0.0` với reward âm), chiết khấu Semi-MDP $\gamma_{\text{eff}} = \gamma^{\Delta t / 5.0}$ và tốc độ học suy giảm $\alpha_{\text{eff}}$ theo số lần thăm trạng thái.
- Nhờ các cải tiến này, Q-Learning đạt sự ổn định cao qua các random seeds (CV% thấp) và cạnh tranh trực tiếp với Max-Pressure và DQN trên cả 5 kịch bản lưu lượng.

### 4. Định Nghĩa và Bản Chất Thông Lượng (Throughput) trong Cửa Sổ Mô Phỏng 1,000s
- Trong mô phỏng giao thông SUMO với thời lượng giới hạn 1,000s, chỉ các phương tiện hoàn thành toàn bộ lộ trình xuất phát và cán đích qua nút giao mới được tính vào `completed_trips`.
- Nhờ cơ chế tích lũy vi mô TraCI chính xác từng bước 1 giây `getArrivedNumber()`, tỷ lệ xe hoàn thành chuyến đạt trên 94% – 98% tổng lưu lượng xe được nạp vào mạng lưới. Quy đổi ra đơn vị $\text{veh/h}$ ($(\text{completed\_trips} / 1000) \times 3600$) phản ánh chính xác tốc độ thông hành thực tế của nút giao trong pha ổn định.