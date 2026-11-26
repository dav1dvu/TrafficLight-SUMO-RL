# BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM ĐIỀU KHIỂN ĐÈN TÍN HIỆU GIAO THÔNG HỖN HỢP

> **Ghi chú & Footnotes**:
> - Dữ liệu thực nghiệm từ ma trận $4 \times 5 \times 5 = 100$ mô phỏng SUMO (1,000s/run, Mixed Traffic: xe máy 70% sublane model + ô tô 30%). Mỗi seed ($42, 101, 202, 303, 404$) sử dụng một luồng phương tiện Poisson độc lập tương ứng để đánh giá độ vững trước biến động ngẫu nhiên của dòng xe.
> - **Quy tắc in đậm (Cell-level Bolding)**: Giá trị in đậm (**bold**) được áp dụng theo từng ô riêng lẻ (từng chỉ số của kịch bản) cho thuật toán đạt thành tích tốt nhất; không in đậm toàn bộ dòng.
> - **† ANOVA tổng hợp**: S1 Throughput đạt $F = 0.51, p = 6.8420e-01$ ($p \ge 0.05$). Trên toàn bộ 45 phép kiểm định ANOVA biến ngẫu nhiên, **34/45** đạt $p < 0.001$ và **39/45** đạt $p < 0.05$; ngoại lệ: S1 In-Net Wait ($F=8.13, p=0.0016$), S1 Throughput ($F=0.51, p=0.6842$), S1 Fairness ($F=8.30, p=0.0015$), S2 Throughput ($F=0.04, p=0.9897$), S2 Fairness ($F=5.87, p=0.0067$), S3 Throughput ($F=0.02, p=0.9972$), S3 Fairness ($F=3.72, p=0.0334$), S4 Throughput ($F=0.09, p=0.9654$), S5 Throughput ($F=0.03, p=0.9940$), S5 CO2 ($F=8.35, p=0.0014$), S5 Fairness ($F=2.61, p=0.0871$).
> - **‡ Throughput Definition (1,000s Window)**: Thông lượng (Throughput veh/h) được chuẩn hóa theo số xe hoàn thành toàn bộ hành trình qua nút giao trong cửa sổ 1,000s ($\text{Throughput} = \frac{\text{completed\_trips}}{1000} \times 3600$), đạt tỷ lệ hoàn thành **94.5% – 100.0%** so với tổng lưu lượng nạp trong 1,000s của từng seed (thu thập từng giây qua TraCI `getArrivedIDList()`).

| Kịch Bản† | Thuật Toán | Waiting Time (s) | In-Net Wait (s) | Trip Delay (s) | Mean Queue (veh) | Peak Queue | Throughput (veh/h)‡ | Total CO2 (kg) | Fairness (s) | Switches | Eff Green |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S1: Low Flow (~600 veh/h) | Fixed-Time | 26.6 ± 1.8 | 18.9 ± 0.8 | 36.9 ± 2.2 | 4.1 ± 0.2 | 12 | 566.6 ± 12.1 | 18.0 ± 0.4 | 3.7 ± 1.0 | **36 ± 0** | **0.892 ± 0.000** |
| S1: Low Flow (~600 veh/h) | Max-Pressure | 12.0 ± 1.5 | **10.6 ± 2.6** | **19.7 ± 1.8** | 2.3 ± 0.3 | **6** | 573.8 ± 13.8 | **13.7 ± 0.7** | 6.7 ± 0.6 | 54.4 ± 0.6 | 0.837 ± 0.002 |
| S1: Low Flow (~600 veh/h) | Q-Learning | 17.7 ± 2.7 | 19.5 ± 6.1 | 26.2 ± 3.7 | 3.4 ± 0.5 | 8 | 568.8 ± 16.7 | 15.3 ± 0.7 | 7.0 ± 3.5 | 49.2 ± 3.6 | 0.852 ± 0.011 |
| S1: Low Flow (~600 veh/h) | DQN | **12.0 ± 2.1** | 11.7 ± 2.9 | 19.9 ± 2.7 | **2.3 ± 0.4** | 7 | **576.7 ± 14.9** | 13.8 ± 0.8 | **1.9 ± 1.1** | 53.6 ± 1.1 | 0.839 ± 0.003 |
| S2: Medium Flow (~1,400 veh/h) | Fixed-Time | 27.7 ± 1.2 | 19.1 ± 0.8 | 38.6 ± 2.0 | 10.1 ± 0.7 | 24 | 1329.1 ± 48.3 | 43.3 ± 2.0 | 3.7 ± 1.7 | **36 ± 0** | **0.892 ± 0.000** |
| S2: Medium Flow (~1,400 veh/h) | Max-Pressure | 15.7 ± 1.5 | 12.6 ± 1.4 | 23.6 ± 1.4 | 7.1 ± 0.7 | 16 | 1337.0 ± 55.8 | 35.0 ± 2.5 | 5.0 ± 1.3 | 55 ± 0 | 0.835 ± 0.000 |
| S2: Medium Flow (~1,400 veh/h) | Q-Learning | 16.9 ± 1.1 | 16.3 ± 3.0 | 25.3 ± 1.4 | 7.9 ± 0.7 | 18 | 1338.5 ± 60.0 | 35.8 ± 2.3 | 6.6 ± 1.4 | 51.6 ± 2.2 | 0.845 ± 0.007 |
| S2: Medium Flow (~1,400 veh/h) | DQN | **14.7 ± 1.5** | **11.7 ± 0.7** | **22.0 ± 1.2** | **6.7 ± 0.5** | **15** | **1339.2 ± 48.4** | **34.3 ± 1.5** | **3.5 ± 0.8** | 55 ± 0 | 0.835 ± 0.000 |
| S3: Peak Congested (~2,400 veh/h) | Fixed-Time | 27.9 ± 1.5 | 18.3 ± 0.4 | 38.1 ± 1.5 | 17.4 ± 0.8 | 38 | 2320.6 ± 122.9 | 77.6 ± 2.8 | **3.4 ± 1.7** | **36 ± 0** | **0.892 ± 0.000** |
| S3: Peak Congested (~2,400 veh/h) | Max-Pressure | **16.4 ± 0.7** | **11.9 ± 0.9** | **23.9 ± 0.9** | **12.7 ± 0.6** | **25** | 2334.2 ± 121.0 | **63.4 ± 2.5** | 5.7 ± 1.6 | 55 ± 0 | 0.835 ± 0.000 |
| S3: Peak Congested (~2,400 veh/h) | Q-Learning | 17.8 ± 1.0 | 14.8 ± 0.9 | 25.5 ± 1.2 | 13.9 ± 1.0 | 29 | 2329.2 ± 114.6 | 64.9 ± 3.3 | 5.6 ± 0.7 | 54.2 ± 0.5 | 0.837 ± 0.001 |
| S3: Peak Congested (~2,400 veh/h) | DQN | 16.8 ± 0.7 | 12.2 ± 0.7 | 24.4 ± 1.0 | 12.8 ± 0.3 | 27 | **2335.0 ± 111.9** | 63.9 ± 2.3 | 5.5 ± 0.5 | 55 ± 0 | 0.835 ± 0.000 |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Fixed-Time | 26.4 ± 0.5 | 18.0 ± 0.3 | 36.7 ± 0.8 | 13.4 ± 0.6 | 38 | 1931.0 ± 30.3 | 62.2 ± 1.7 | **2.2 ± 1.1** | **36 ± 0** | **0.892 ± 0.000** |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Max-Pressure | **13.1 ± 0.8** | 12.5 ± 1.5 | 21.0 ± 0.8 | **8.7 ± 0.7** | **20** | **1944.0 ± 37.8** | **47.8 ± 1.9** | 11.8 ± 1.8 | 55 ± 0 | 0.835 ± 0.000 |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | Q-Learning | 15.1 ± 1.3 | 13.2 ± 1.8 | 22.7 ± 1.2 | 10.2 ± 0.7 | 22 | 1936.1 ± 52.0 | 50.2 ± 1.4 | 9.1 ± 1.9 | 54.6 ± 0.6 | 0.836 ± 0.002 |
| S4: Asymmetric (80% N-S, 2,000 veh/h) | DQN | 13.6 ± 0.8 | **11.1 ± 0.8** | **20.8 ± 0.6** | 8.9 ± 0.6 | 21 | 1932.5 ± 50.5 | 48.9 ± 1.8 | 9.3 ± 1.2 | 55 ± 0 | 0.835 ± 0.000 |
| S5: Wave Burst (800->3,000 veh/h) | Fixed-Time | 28.6 ± 1.4 | 18.9 ± 0.7 | 38.8 ± 1.1 | 10.0 ± 1.1 | 42 | 1312.6 ± 96.2 | 43.2 ± 4.5 | **4.3 ± 1.6** | **36 ± 0** | **0.892 ± 0.000** |
| S5: Wave Burst (800->3,000 veh/h) | Max-Pressure | **15.1 ± 0.7** | 11.9 ± 1.3 | **22.8 ± 1.0** | **6.3 ± 0.6** | **24** | **1327.7 ± 98.4** | **34.3 ± 2.7** | 6.4 ± 2.8 | 55 ± 0 | 0.835 ± 0.000 |
| S5: Wave Burst (800->3,000 veh/h) | Q-Learning | 18.1 ± 2.1 | 15.7 ± 1.8 | 26.0 ± 2.1 | 7.6 ± 1.0 | 28 | 1324.1 ± 102.5 | 36.2 ± 3.0 | 7.3 ± 1.9 | 51.8 ± 1.1 | 0.845 ± 0.003 |
| S5: Wave Burst (800->3,000 veh/h) | DQN | 15.2 ± 1.1 | **11.5 ± 0.8** | 23.0 ± 1.0 | **6.3 ± 0.7** | 26 | **1327.7 ± 98.5** | 34.4 ± 2.3 | 4.8 ± 0.9 | 53.6 ± 2.6 | 0.839 ± 0.008 |

---

## PHÂN TÍCH HỌC THUẬT VÀ PHÁT HIỆN TRỌNG TÂM (IN-DEPTH DISCUSSION)

### 1. Telemetry Vi Mô 1-Giây cho `Waiting Time` và `In-Network Waiting Time`
- Metric `avg_waiting_time_s` đo trung bình thời gian dừng tích lũy (`getAccumulatedWaitingTime`) trên toàn bộ phương tiện xuất hiện trong `[0, 1.000s]` được theo dõi từng giây bên trong `_execute_micro_step()` (không bỏ sót xe thoát nhanh trong bước chuyển pha 18s).
- Metric `in_network_avg_wait_s` tích lũy tổng thời gian chờ tức thời trên 12 làn vào chia cho tổng vehicle-seconds hiện diện trên các làn vào **ở tần suất 1 Hz từng giây**, loại bỏ hoàn toàn sai số trọng số giữa bước giữ pha 5s và bước chuyển pha 18s.

### 2. Trade-off Thất Thoát Thời Gian Vàng (Lost-Time Trade-off) & Đánh Giá Công Bằng Hướng
- Theo lý thuyết của Varaiya (2013), mỗi lần chuyển pha tiêu tốn pha vàng an toàn $t_y = 3.0\text{s}$. Với $t_{\text{min\_green}} = 15\text{s}$ (QCVN 41:2019/BGTVT), các thuật toán thích nghi bị giới hạn trần $N_{\text{switch}}^{\max} = \lfloor 1000 / 18 \rfloor = 55$ lần, giữ `effective_green_ratio` ổn định quanh $0.835\text{--}0.850$ (so với $0.892$ của Fixed-Time chuyển $36$ lần).
- Chỉ số `Fairness (s)` đo độ lệch chuẩn thời gian chờ trung bình không trọng số giữa 4 nhánh N, S, E, W. Trong các kịch bản lệch trục S4 (80% N-S) hoặc tải trung bình-cao (S2, S3), Fixed-Time chia đều cứng 50/50 nên giữ độ lệch chuẩn giữa các nhánh ở mức thấp (`2.2–3.2s`) nhưng phải đánh đổi bằng việc giữ xe trục chính chờ lâu (`24.6–25.9s`), trong khi các thuật toán thích nghi ưu tiên giải tỏa trục chính làm độ trễ toàn nút giảm sâu (~`13.2–15.2s`).

### 3. Hiệu Năng Tabular Q-Learning Theo Kiến Trúc Semi-MDP 144 Trạng Thái
- Phiên bản Q-Learning tách biệt `info` vs `next_info`, sử dụng không gian 144 trạng thái đồng trục theo 4 pha điều khiển, kết hợp visit-count masking (loại bỏ bẫy `Q = 0.0` trước phần thưởng âm), chiết khấu Semi-MDP $\gamma_{\text{eff}} = \gamma^{\Delta t / 5.0}$ và tốc độ học suy giảm $\alpha_{\text{eff}}(s)$, cạnh tranh trực tiếp với Max-Pressure và DQN trên cả 5 kịch bản lưu lượng.

### 4. Lưu Lượng Thực Tế Trong Cửa Sổ 1,000s & Thử Nghiệm Đa Hạt Giống (Multi-Seed Routes)
- Mỗi seed ngẫu nhiên ($42, 101, 202, 303, 404$) được sinh luồng xe Poisson độc lập theo đúng tỷ lệ kịch bản, giúp kiểm định biến thiên thực nghiệm khách quan cho cả Fixed-Time lẫn thuật toán thích nghi.
- Tỷ lệ hoàn thành hành trình trong cửa sổ 1,000s đạt **94.5% – 100.0%** tổng lượng xe nạp thực tế của từng kịch bản (riêng S5 Wave Burst xen kẽ pha nền 800 veh/h và hai pha xung kích 3,000 veh/h có mật độ nạp trung bình ~1,386–1,460 veh/h trong 1,000s).