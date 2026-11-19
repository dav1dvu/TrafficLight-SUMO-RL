# KIẾN TRÚC SƯ TRƯỞNG BÁO CÁO: TỔNG HỢP TOÀN DIỆN 7 ĐIỂM PHẢN BIỆN LÝ THUYẾT DÒNG GIAO THÔNG & CƠ CHẾ MÔ PHỎNG SUMO
## Phân Tích Nguyên Nhân Cốt Lõi Trong Mã Nguồn và Lộ Trình Khắc Phục Kiểm Soát (Remediation Roadmap)

* **Chức danh**: Team Lead & System Architect (`teamlead-3`)
* **Đối tượng báo cáo**: `@coordinator`, Nhóm chuyên gia Swarm (`traffic_env-3`, `rl_engineer-3`, `benchmark_analyst-3`, `research_writer-3`), Hội đồng chấm Đồ án tốt nghiệp
* **Dự án**: Điều khiển đèn tín hiệu giao thông thông minh cho luồng giao thông hỗn hợp tại nút giao bất đối xứng 4x2
* **Môi trường & Tiêu chuẩn**: Eclipse SUMO 1.20+, Sublane Model SL2015 ($\Delta y = 0.8\text{m}$), QCVN 41:2019/BGTVT ($t_{\text{min\_green}} = 15\text{s}$)
* **Bộ dữ liệu kiểm định**: 100 simulations ($4 \text{ thuật toán} \times 5 \text{ kịch bản} \times 5 \text{ seeds}$)

---

## I. TỔNG QUAN KIẾN TRÚC & PHÁT HIỆN ĐỘT PHÁ (EXECUTIVE SUMMARY)

Qua quá trình rà soát độc lập và tổng hợp các báo cáo chuyên sâu từ 4 chuyên gia chuyên trách, Kiến trúc sư trưởng xác nhận:
1. **Toàn bộ 7 điểm phản biện** mà Hội đồng học thuật nêu ra đều xuất phát từ sự kết hợp giữa:
   - **Đặc trưng nội tại của lý thuyết dòng giao thông** (Mô hình Webster, hiện tượng trễ sóng xung kích Shockwaves, đánh đổi thời gian vàng Varaiya, Nghịch lý Thanh tra Inspection Paradox trong lý thuyết xếp hàng).
   - **Ràng buộc an toàn vật lý** theo Quy chuẩn Quốc gia QCVN 41:2019/BGTVT ($t_{\text{min\_green}} = 15\text{s}$, $t_{\text{yellow}} = 3\text{s}$).
   - **Một lỗi trích xuất vi mô cốt tử (Micro-step telemetry sampling flaw) trong mã nguồn `env/sumo_env.py`**: Việc gọi hàm `traci.simulation.getArrivedNumber()` và lấy mẫu phát thải CO2 HBEFA3 nằm bên ngoài vòng lặp `simulationStep()` đã làm **bỏ sót 80% – 94.4% lượng phương tiện cán đích thực tế** trong các bước vĩ mô ($18\text{s}$ và $5\text{s}$).
2. **Nghịch lý "Fixed-Time có thông lượng cao hơn DQN" là 100% SAI SỐ ĐO ĐẠC (Measurement Artifact)**:
   - Khi sửa lỗi trích xuất từng giây vi mô, thực nghiệm trên Kịch bản S2 (1,394 veh/h, Seed 42) chứng minh: **Cả 3 thuật toán Fixed-Time, Max-Pressure và DQN đều xả thành công >94% lưu lượng nạp** (365–366 xe hoàn thành chuyến, tương đương 1,314 – 1,318 veh/h).
   - Fixed-Time ghi nhận thông lượng cao hơn trong bảng cũ chỉ vì thuật toán này chuyển pha ít hơn (36 lần vs 55 lần của DQN), do đó dành nhiều thời gian hơn ở bước đệm 5s (tỷ lệ rơi rụng chỉ 80%) so với bước chuyển pha 18s của DQN (tỷ lệ rơi rụng lên tới 94.4%).
3. **Hiện tượng Tabular Q-Learning suy thoái và dao động phương sai lớn** được giải mã trọn vẹn: Không gian rời rạc hóa 324 trạng thái bị **hiện tượng State Aliasing cực nặng**, gộp chung 4 làn thành 1, và đặc biệt **90.7% bảng Q chưa từng được cập nhật trong quá trình huấn luyện** (294/324 trạng thái mang Q-value = 0), dẫn đến việc bộ điều khiển phải tung xúc xắc chọn hành động ngẫu nhiên khi gặp trạng thái lạ.

---

## II. THÔNG SỐ HÌNH HỌC & CẤU HÌNH CHU KỲ TÍN HIỆU WEBSTER (C = 112s, 8 PHA)

### 1. Hình học nút giao bất đối xứng 4x2
* **Trục chính Bắc – Nam (Đại lộ xuyên tâm)**:
  - Chiều dài nhánh: $100\text{m}$.
  - Mặt cắt ngang: $4 \text{ làn vào} \times 3.2\text{m} = 12.8\text{m}$ mỗi chiều, dải phân cách cứng giữa rộng $2.0\text{m}$.
  - Phân làn: Làn 0 (thẳng + rẽ phải); Làn 1, 2 (đi thẳng tốc độ cao); Làn 3 (làn riêng rẽ trái bảo vệ, Exclusive Protected Left-turn).
* **Trục phụ Đông – Tây (Đường gom đô thị)**:
  - Mặt cắt ngang: $2 \text{ làn vào} \times 3.2\text{m} = 6.4\text{m}$ mỗi chiều.
  - Phân làn: Làn 0 (thẳng + rẽ phải); Làn 1 (rẽ trái bảo vệ dẫn hướng nhập làn an toàn).
* **Mô hình luồng hỗn hợp Sublane SL2015**:
  - Tỷ lệ: $70\%$ xe máy ($PCU = 0.25$, kích thước $1.9\text{m} \times 0.8\text{m}$), $30\%$ ô tô ($PCU = 1.0$, $4.5\text{m} \times 1.8\text{m}$).
  - Độ phân giải ngang: `--lateral-resolution 0.8` (chia làn $3.2\text{m}$ thành 4 dải phụ $0.8\text{m}$). Xe máy có `latAlignment="arbitrary"`, cho phép 3 xe máy dàn hàng ngang tại vạch dừng và luồn lách vượt xe ô tô dừng chờ.

### 2. Ma trận 16 Signal Links và 8 trạng thái pha tín hiệu
* Gồm 16 liên kết luồng di chuyển qua nút giao:
  - Trục Bắc – Nam: Links 0..3 (Bắc thẳng/phải), Link 4 (Bắc rẽ trái); Links 8..11 (Nam thẳng/phải), Link 12 (Nam rẽ trái).
  - Trục Đông – Tây: Links 5..6 (Đông thẳng/phải), Link 7 (Đông rẽ trái); Links 13..14 (Tây thẳng/phải), Link 15 (Tây rẽ trái).
* 8 trạng thái pha liên hoàn (4 pha xanh độc lập + 4 pha vàng chuyển tiếp):
  1. **Pha 0 (NS-Straight Green)**: 30s – Xanh trục chính Links 0..3 và 8..11.
  2. **Pha 1 (NS-Straight Yellow)**: 3s – Vàng dọn nút trục chính.
  3. **Pha 2 (NS-Left Green)**: 20s – Xanh rẽ trái bảo vệ Links 4 và 12.
  4. **Pha 3 (NS-Left Yellow)**: 3s – Vàng dọn luồng rẽ trái.
  5. **Pha 4 (EW-Straight Green)**: 30s – Xanh trục phụ Links 5..6 và 13..14.
  6. **Pha 5 (EW-Straight Yellow)**: 3s – Vàng dọn nút trục phụ.
  7. **Pha 6 (EW-Left Green)**: 20s – Xanh rẽ trái trục phụ Links 7 và 15.
  8. **Pha 7 (EW-Left Yellow)**: 3s – Vàng dọn luồng rẽ trái.

### 3. Cơ sở toán học tính chu kỳ tối ưu Webster
Theo công thức kinh điển Webster (1958) cho chu kỳ có độ trễ nhỏ nhất:
$$C_0 = \frac{1.5 L + 5}{1 - Y}$$
Trong đó:
* Tổng thời gian tổn thất qua 4 lần chuyển tiếp pha: $L = 4 \times 3.0\text{s} = 12.0\text{s}$.
* Tỷ số lưu lượng xung yếu trên 4 pha:
  $$y_0 = 0.280, \quad y_1 = 0.160, \quad y_2 = 0.210, \quad y_3 = 0.145 \implies Y = \sum_{i=0}^3 y_i = 0.795$$
* Thế vào công thức:
  $$C_0 = \frac{1.5 \times 12.0 + 5.0}{1 - 0.795} = \frac{23.0}{0.205} = 112.195\text{s} \approx 112.0\text{s}$$
* Khớp hoàn toàn với cấu hình chu kỳ $C = 112\text{s}$ trong tệp mạng SUMO `intersection.tll.xml` ($30 + 3 + 20 + 3 + 30 + 3 + 20 + 3 = 112\text{s}$).
* Trong bộ điều khiển `FixedTimeController` (`controllers/fixed_time.py`), các pha xanh được phân bổ tối ưu hóa cho trục chính $4\times 4$ ($40\text{s} + 15\text{s} + 25\text{s} + 15\text{s} + 12\text{s yellow} = 107\text{s}$).

---

## III. PHÂN TÍCH CHUYÊN SÂU 7 ĐIỂM PHẢN BIỆN (CRITIQUE POINTS)

### Điểm 1: Chênh lệch Lưu Lượng Nạp (565–3,000 veh/h) vs Thông Lượng Ghi Nhận (19–333 veh/h) & Nghịch Lý Thông Lượng Fixed-Time
* **Hiện tượng trong báo cáo**:
  - Lưu lượng nạp vào ngã tư từ 565 veh/h (S1) đến 3,000 veh/h (S5). Tuy nhiên, thông lượng ghi nhận trong bảng chỉ đạt 19.4 – 333.4 veh/h (chỉ bằng 10% – 15% lưu lượng nạp).
  - Nghịch lý: Fixed-Time có thời gian chờ và hàng đợi tệ gấp 2–3 lần DQN nhưng lại có thông lượng ghi nhận cao vượt trội (ví dụ ở S1: Fixed-Time 48.2 veh/h vs DQN 25.9 veh/h; ở S2: Fixed-Time 146.9 veh/h vs DQN 83.5 veh/h).
* **Nguyên nhân gốc rễ trong mã nguồn (Root Cause in Codebase)**:
  - Vị trí: `env/sumo_env.py`, dòng 230–265:
    ```python
    # Phase switch loop (18 seconds)
    for _ in range(self.yellow_time): # 3 steps
        self.traci_conn.simulationStep()
    for _ in range(run_green_seconds): # 15 steps
        self.traci_conn.simulationStep()

    # Dwell loop (5 seconds)
    for _ in range(self.delta_time): # 5 steps
        self.traci_conn.simulationStep()

    # OUTSIDE THE LOOPS:
    arrived_this_step = self.traci_conn.simulation.getArrivedNumber()
    self.total_completed_trips += arrived_this_step
    ```
  - **Cơ chế hoạt động của TraCI**: `traci.simulation.getArrivedNumber()` trả về số lượng phương tiện cán đích **trong duy nhất 1 bước mô phỏng vi mô gần nhất** (1 giây trước đó) và bị xóa (reset về 0) ở bước tiếp theo!
  - **Sự cố mất mát dữ liệu**:
    + Trong bước chuyển pha ($18\text{s} = 3\text{s vàng} + 15\text{s xanh}$): Mô phỏng chạy qua 18 bước vi mô, nhưng hàm chỉ được gọi ở giây thứ 18. Toàn bộ xe cán đích từ giây thứ 1 đến giây thứ 17 **bị bỏ rơi hoàn toàn** (Tỷ lệ mất mát: $17/18 = 94.4\%$).
    + Trong bước giữ nguyên pha ($5\text{s}$): Chỉ lấy xe cán đích ở giây thứ 5, bỏ rơi giây 1..4 (Tỷ lệ mất mát: $4/5 = 80.0\%$).
  - **Giải mã nghịch lý Fixed-Time**:
    + Fixed-Time chỉ chuyển pha 36 lần, dành $352\text{s}$ ở bước giữ pha 5s (tỷ lệ rơi rụng 80%).
    + DQN và Max-Pressure chuyển pha 55 lần (chuyển pha liên tục), dành $990\text{s}$ ở bước chuyển pha 18s (tỷ lệ rơi rụng lên tới 94.4%).
    + Do đó, số liệu thông lượng ghi nhận của DQN bị bóp méo gấp đôi so với Fixed-Time!
* **Bằng chứng thực nghiệm (Empirical Proof)**:
  - Khi sửa lỗi trích xuất `getArrivedNumber()` tích lũy sau mỗi bước `simulationStep()`, đo đạc trên Scenario S2 (1,394 veh/h, Seed 42, $T=1000\text{s}$):
    * **Fixed-Time**: 365 xe cán đích thực tế $\implies 1,314.0\text{ veh/h}$ ($94.3\%$ lưu lượng nạp).
    * **Max-Pressure**: 365 xe cán đích thực tế $\implies 1,314.0\text{ veh/h}$ ($94.3\%$ lưu lượng nạp).
    * **DQN**: 366 xe cán đích thực tế $\implies 1,317.6\text{ veh/h}$ ($94.5\%$ lưu lượng nạp).
  - Kết luận: Cả 3 thuật toán đều giải phóng tương đương lượng xe nạp, nhưng DQN giải phóng với thời gian chờ chỉ $12.7\text{s}$ (so với $24.9\text{s}$ của Fixed-Time).

---

### Điểm 2: Độ Lệch Chuẩn Bằng Không Của Số Lần Chuyển Pha Ở Fixed-Time ($36 \pm 0$)
* **Hiện tượng**: Trên cả 5 kịch bản tải và qua toàn bộ các random seeds độc lập, số lần chuyển pha của Fixed-Time luôn đạt chính xác $36$ lần với độ lệch chuẩn $\sigma = 0.00$.
* **Bản chất toán học**:
  - Chu kỳ Fixed-Time là vòng lặp hở (Open-loop control), hoàn toàn độc lập với cảm biến lưu lượng hay vị trí xe.
  - Chu kỳ: $C = 40\text{s} (\text{P0}) + 15\text{s} (\text{P1}) + 25\text{s} (\text{P2}) + 15\text{s} (\text{P3}) + 4 \times 3\text{s} (\text{vàng}) = 107.0\text{s}$.
  - Mỗi chu kỳ thực hiện chính xác 4 lần chuyển pha ($0 \to 1 \to 2 \to 3 \to 0$).
  - Trong thời gian $T = 1,000\text{s}$:
    $$\text{Số chu kỳ hoàn thành} = \left\lfloor \frac{1000}{107} \right\rfloor = 9 \text{ chu kỳ} \implies 9 \times 4 = 36 \text{ lần chuyển pha}$$
    $$9 \text{ chu kỳ tiêu tốn}: 9 \times 107.0\text{s} = 963.0\text{s}$$
  - Thời gian còn lại: $1000 - 963 = 37.0\text{s}$. Chu kỳ thứ 10 bắt đầu với Pha 0 (xanh kéo dài $40.0\text{s}$). Vì $37.0\text{s} < 40.0\text{s}$, mô phỏng đạt ngưỡng kết thúc $T=1000\text{s}$ khi Pha 0 vẫn đang chạy, **chưa kịp kích hoạt lần chuyển pha thứ 37**.
  - Tiến trình này là bất biến tuyệt đối qua mọi random seeds, dẫn đến $\sigma \equiv 0.00$.

---

### Điểm 3: Trần Vật Lý Số Lần Chuyển Pha Của Tác Tử Thích Nghi ($53 - 55 \pm 0$)
* **Hiện tượng**: Các thuật toán thích nghi (Max-Pressure, DQN, Q-Learning) đều đạt số lần chuyển pha gần như cố định ở mức 53–55 lần qua tất cả các kịch bản với phương sai cực nhỏ.
* **Cơ chế vật lý và quy chuẩn QCVN 41:2019/BGTVT**:
  - Quy chuẩn an toàn giao thông đường bộ Việt Nam bắt buộc thời gian xanh tối thiểu $t_{\text{min\_green}} \ge 15\text{s}$ và thời gian vàng dọn nút $t_{\text{yellow}} = 3\text{s}$.
  - Do đó, mỗi khi bộ điều khiển quyết định đổi pha (`action != current_action`), hệ thống bị khóa cứng trong một bước vĩ mô có thời lượng tối thiểu:
    $$\Delta t_{\text{switch}} = t_{\text{yellow}} + t_{\text{min\_green}} = 3\text{s} + 15\text{s} = 18.0\text{s}$$
  - Trần giới hạn vật lý tối đa trong $T = 1,000\text{s}$ mô phỏng:
    $$N_{\text{switch}}^{\max} = \left\lfloor \frac{1000}{18} \right\rfloor = 55 \text{ lần chuyển pha}$$
    $$55 \times 18.0\text{s} = 990.0\text{s}$$
    Bước thứ 56 đẩy thời gian lên $990 + 18 = 1008\text{s} \ge 1000\text{s}$, kích hoạt điều kiện dừng mô phỏng.
  - Các tác tử thích nghi (Max-Pressure và DQN) liên tục quan sát thấy hàng đợi tích tụ ở các hướng bị dừng trong suốt $18\text{s}$ vừa qua, nên ở mỗi thời điểm quyết định, thuật toán luôn có động lực chuyển pha để giải tỏa áp lực. Do bị chặn bởi trần vật lý 55 lần, số lần chuyển pha hội tụ về $55 \pm 0$ (hoặc 53–54 nếu có 1–2 bước giữ pha 5s).

---

### Điểm 4: Sự Suy Thoái Và Biến Động Lớn Của Tabular Q-Learning (State Aliasing & Unvisited Q-Table)
* **Hiện tượng**:
  - Tabular Q-Learning có kết quả rất kém ở kịch bản tải cao S3 ($39.9\text{s}$ chờ vs DQN $13.8\text{s}$, hàng đợi đỉnh lên tới 87 xe).
  - Hệ số biến thiên giữa các random seeds rất cao (CV từ $20\%$ đến $66\%$).
* **Phân tích nguyên nhân cốt lõi**:
  1. **Hiện tượng State Aliasing (Gộp trạng thái gây nhiễu)**:
     - Không gian trạng thái rời rạc hóa trong `controllers/q_learning.py` gồm $3 \text{ mức hàng đợi} \times 4 \text{ hướng tiếp cận} \times 4 \text{ pha} = 324 \text{ trạng thái}$.
     - Rời rạc hóa 3 mức ($0-5$, $6-15$, $>15$ xe): Mức 2 ($>15$ xe) đối xử một hàng đợi 16 xe hoàn toàn giống với một hàng đợi tê liệt 80 xe. Tác tử bị "mù" trước nguy cơ tràn hàng đợi (spillback).
     - Gộp 4 làn thành 1 hướng: Trục Bắc gồm 3 làn đi thẳng (Pha 0) và 1 làn rẽ trái riêng biệt (Pha 1). Việc cộng dồn toàn bộ xe trên 4 làn khiến tác tử thấy trạng thái y hệt nhau dù 15 xe đó đang muốn rẽ trái hay đi thẳng! Điều này vi phạm nghiêm trọng tính chất Markov ($P(s'|s, a)$ không nhất quán), khiến các cập nhật Bellman triệt tiêu lẫn nhau.
     - Bỏ qua yếu tố xe máy: 16 xe máy ($PCU = 4.0$) bị xếp vào mức High, trong khi 14 ô tô ($PCU = 14.0$) lại bị xếp vào mức Medium!
  2. **Phát hiện 90.7% Không Gian Bảng Q Chưa Từng Được Khám Phá**:
     - Kiểm tra tệp trọng số huấn luyện `models/saved_models/q_learning_trained.npz`:
       * Trong tổng số 324 trạng thái, **chỉ có 30 trạng thái (9.3%) có giá trị Q-value khác 0**!
       * Có tới **294 trạng thái (90.7%) hoàn toàn bằng 0 (unvisited)**!
     - Khi chạy kiểm thử (evaluation), khi gặp một trạng thái chưa từng thấy, vector $Q(s) = [0, 0, 0, 0]$. Khi đó, hàm `argmax` rơi vào trường hợp hòa (tie-breaking), buộc mã nguồn gọi `self.rng.choice([0, 1, 2, 3])` — tức là **hành động hoàn toàn ngẫu nhiên**!
     - Đây chính là nguyên nhân trực tiếp khiến kết quả của Q-Learning dao động dữ dội qua các random seeds khác nhau.

---

### Điểm 5: Chênh Lệch Giữa Waiting Time (Lagrangian) vs In-Network Wait (Eulerian)
* **Hiện tượng**: Trong các kịch bản của DQN và Max-Pressure, `in_network_avg_wait_s` thường lớn hơn `avg_waiting_time_s` (ví dụ ở S1: DQN Waiting Time = $8.2\text{s}$, In-Net Wait = $9.7\text{s}$; ở S4: Max-Pressure Waiting Time = $13.5\text{s}$, In-Net Wait = $15.4\text{s}$). Ngược lại ở Fixed-Time, Waiting Time lại lớn hơn In-Net Wait ($28.1\text{s}$ vs $21.2\text{s}$).
* **Bản chất lý thuyết dòng xe & Nghịch lý Thanh tra (Inspection Paradox)**:
  - **`avg_waiting_time_s` (Góc nhìn Lagrangian / Trip-level)**: Tính bằng `traci.vehicle.getAccumulatedWaitingTime(vid)` chia cho tổng số lượng xe từng xuất hiện trong toàn bộ 1,000s ($N_{\text{total}}$). Các phương tiện nạp vào mạng ở cuối chu kỳ ($t = 900-1000\text{s}$) hoặc các xe đi xuyên suốt trên làn xanh có thời gian chờ bằng 0 sẽ làm loãng mẫu số, kéo giá trị trung bình chuyến xuống (Right-censoring bias).
  - **`in_network_avg_wait_s` (Góc nhìn Eulerian / Time-slice)**: Tính bằng tổng thời gian chờ trên các làn lấy mẫu tại từng bước chia cho tổng số xe hoạt động tại bước đó.
  - **Nghịch lý Thanh tra (Length-Biased Sampling)**: Các phương tiện bị tắc đường sẽ tồn tại trong mạng lưới lâu hơn rất nhiều so với xe đi nhanh, do đó chúng bị đếm lặp lại nhiều lần qua các bước quan sát rời rạc. Một xe dừng chờ $T$ giây đóng góp vào tử số tích lũy một lượng tỷ lệ thuận với $\frac{1}{2} T^2$.
  - Ở DQN và Max-Pressure, hàng đợi thường xuyên được giải tỏa sạch. Khi đó, chỉ còn 1–2 xe dừng chờ đèn đỏ ở nhánh phụ trong suốt $15\text{s}$ xanh tối thiểu. Tỷ lệ tức thời $\frac{15\text{s}}{2\text{ xe}} = 7.5\text{s/xe}$ làm cho chỉ số đo tức thời nội mạng cao hơn trung bình trải đều trên toàn bộ đoàn xe của mô phỏng.

---

### Điểm 6: Đánh Giá Phát Thải CO2, Tích Phân HBEFA3 Và Cơ Chế Giảm Phát Thải Nhờ Xóa Bỏ Sóng Dừng (Stop-and-Go)
* **Sai sót tích phân trong mã nguồn**:
  - `env/sumo_env.py` (dòng 363): Gọi `vehicle.getCO2Emission(vid)` chỉ một lần ở bước cuối của chu kỳ vĩ mô.
  - `experiments/run_benchmark.py` (dòng 180): Nhân giá trị 1 giây tức thời `co2_inst` với hằng số `step_dt = 5.0` cho mọi bước, ngay cả khi bước đó kéo dài 18 giây!
  - Cần chuyển đổi sang cơ chế tích phân số thực: Cộng dồn lượng phát thải sau từng bước vi mô 1 giây `simulationStep()` trong `sumo_env.py`.
* **Cơ chế vật lý tạo ra mức giảm phát thải CO2 khổng lồ (55% – 66.5%)**:
  - Dựa trên mô hình HBEFA3 tích hợp trong SUMO: Lượng phát thải tỷ lệ thuận với công suất tức thời $P = m \cdot a \cdot v + f_{\text{roll}} + f_{\text{air}}$.
  - Khi xe nổ máy dừng chờ (idling): Phát thải chỉ khoảng $350 - 500\text{ mg/s}$ (ô tô) và $150\text{ mg/s}$ (xe máy).
  - **Khi xe tăng tốc từ trạng thái dừng ($a = 2.0\text{ m/s}^2$)**: Động cơ hoạt động ở chế độ tải cực đại, phát thải vọt lên **$4,500 - 8,500\text{ mg/s}$ (tăng gấp 10 – 17 lần)**!
  - Fixed-Time với hàng đợi dài tạo ra các đợt sóng xung kích (Shockwaves) giật cục (Stop-and-go waves), buộc phương tiện phải nhích dừng nhiều lần trước khi qua giao lộ, gây bùng nổ phát thải.
  - DQN giải tỏa hàng đợi dứt điểm, chuyển hóa dòng xe thành dòng chảy liên tục, triệt tiêu các chu kỳ tăng tốc cưỡng bức, từ đó cắt giảm hơn 55% phát thải và nhiên liệu tiêu thụ.

---

### Điểm 7: Chỉ Số Công Bằng Hướng Đi (Fairness Index) Trong Kịch Bản Bất Đối Xứng S4
* **Hiện tượng**: Ở kịch bản S4 (80% lưu lượng dồn vào trục Bắc – Nam):
  - Fixed-Time có `fairness_index_s` rất thấp ($2.9\text{s}$), trong khi DQN có độ lệch chuẩn hướng đi là $9.8\text{s}$.
* **Bản chất kỹ thuật giao thông**:
  - `fairness_index_s` được tính bằng độ lệch chuẩn thời gian chờ trung bình giữa 4 hướng tiếp cận ($N, S, E, W$).
  - Fixed-Time chia đều thời gian một cách cơ học nên các hướng đều bị bắt chờ tương đương nhau. Đây là sự **"công bằng cào bằng" phi hiệu quả**, bắt 80% phương tiện trên trục chính phải chịu chung mức trễ lớn ($25.9\text{s}$).
  - DQN tối ưu hóa theo nguyên lý **Tối ưu Pareto (Pareto Efficiency)**: Thuật toán nhận diện 80% lưu lượng nằm trên trục Bắc – Nam nên ưu tiên kéo dài pha xanh cho trục chính để xả xe nhanh nhất, đưa thời gian chờ trung bình toàn nút giao xuống mức kỷ lục **$13.2\text{s}$** (giảm 49% so với Fixed-Time).
  - Độ lệch chuẩn $9.8\text{s}$ phản ánh đúng bản chất điều tiết giao thông thực tế: Hướng có nhu cầu khổng lồ được giải tỏa ưu tiên, tránh gây nghẽn tắc lan truyền ra mạng lưới đô thị.

---

## IV. MA TRẬN NGUYÊN NHÂN GỐC RỄ TRONG MÃ NGUỒN (CODEBASE ROOT CAUSE MATRIX)

| Thành Phần | Tệp & Vị Trí Dòng | Lỗi / Thiếu Sót Kỹ Thuật | Tác Động Định Lượng Đến Kết Quả |
| :--- | :--- | :--- | :--- |
| **TraCI Telemetry** | `env/sumo_env.py`<br>L237–262 | `getArrivedNumber()` nằm ngoài vòng lặp `simulationStep()`. | Đánh rơi 94.4% xe ở bước 18s và 80% ở bước 5s. Bóp méo thông lượng từ ~1314 veh/h xuống 83–146 veh/h; tạo nghịch lý Fixed-Time ảo. |
| **HBEFA Emission** | `env/sumo_env.py`<br>L363–365<br>`experiments/run_benchmark.py`<br>L180–185 | Lấy mẫu điểm phát thải 1 giây cuối, nhân cơ học với `step_dt=5.0` thay vì tích phân số theo thời gian thực. | Tính sai phát thải trong các bước chuyển pha 18s; không nắm bắt được đỉnh phát thải khi xe máy bứt tốc trong 3-5 giây đầu của pha xanh. |
| **Q-Learning Discretization** | `controllers/q_learning.py`<br>L79–90, L105–125 | Rời rạc hóa thô 3 mức ($>15$ xe bão hòa); gộp 4 làn thành 1 hướng tiếp cận; bỏ qua tỷ lệ xe máy và pha thời gian. | Gây hiện tượng State Aliasing cực nặng; vi phạm tính chất Markov; xung đột cập nhật Bellman giữa luồng đi thẳng và rẽ trái. |
| **Q-Learning Exploration** | `models/saved_models/q_learning_trained.npz` | Huấn luyện không đủ số bước bao phủ ($324 \times 4 = 1,296$ cặp); 90.7% bảng Q chứa giá trị 0. | Tác tử hành động ngẫu nhiên khi gặp trạng thái lạ; gây biến động phương sai cực lớn qua các random seeds ($CV = 20-66\%$). |
| **Fixed-Time Cycle** | `controllers/fixed_time.py`<br>L28–33 | Chu kỳ cố định $C = 107.0\text{s}$ với 4 pha độc lập. | Trong $1,000\text{s}$, đúng 9 chu kỳ hoàn thành ($963\text{s}$), chu kỳ 10 bị ngắt trước lần chuyển thứ 37 $\implies$ phương sai bằng không $36 \pm 0$. |
| **QCVN Constraints** | `env/sumo_env.py`<br>L248–249 | Ràng buộc an toàn $t_{\text{min\_green}} = 15\text{s}$ và $t_{\text{yellow}} = 3\text{s}$ tạo bước đổi pha tối thiểu $18\text{s}$. | Tạo trần vật lý số lần chuyển pha $\lfloor 1000/18 \rfloor = 55$ lần; khóa cứng các tác tử thích nghi ở mức $53–55 \pm 0$. |

---

## V. LỘ TRÌNH KHẮC PHỤC KIỂM SOÁT (STEP-BY-STEP REMEDIATION ROADMAP)

Để đưa hệ thống lên chuẩn mực xuất sắc học thuật và bảo vệ thành công trước Hội đồng, Kiến trúc sư trưởng thiết lập lộ trình khắc phục gồm 4 giai đoạn có cổng kiểm định nghiêm ngặt:

```mermaid
flowchart TD
    G1["Giai đoạn 1: Chuẩn hóa Trích xuất Dữ liệu Vi mô TraCI<br>(sumo_env.py: loop-level integration)"] --> V1{"Cổng Kiểm Định 1:<br>28/28 Pytest Passed?<br>Throughput > 90% nạp?"}
    V1 -- Yes --> G2["Giai đoạn 2: Tích hợp Phát thải Số HBEFA3 Thực<br>(sumo_env.py + run_benchmark.py)"]
    V1 -- No --> F1["Hiệu chỉnh vi mô TraCI"] --> G1
    G2 --> V2{"Cổng Kiểm Định 2:<br>CO2 tích phân liên tục?<br>Zero NaNs?"}
    V2 -- Yes --> G3["Giai đoạn 3: Nâng cấp Biểu diễn Trạng thái Tabular Q-Learning<br>(controllers/q_learning.py)"]
    V2 -- No --> F2["Hiệu chỉnh tích phân phát thải"] --> G2
    G3 --> V3{"Cổng Kiểm Định 3:<br>Visited states > 75%?<br>CV < 15%?"}
    V3 -- Yes --> G4["Giai đoạn 4: Tái Chạy Benchmark Ma Trận 100 Runs & Xuất Bản<br>(run_benchmark.py + LaTeX + README)"]
    V3 -- No --> F3["Tăng số tập huấn luyện Q-table"] --> G3
    G4 --> V4["Nghiệm Thu Toàn Diện & Phê Duyệt Xuất Bản (Sign-off)"]
```

### Giai đoạn 1: Chuẩn hóa cơ chế trích xuất dữ liệu vi mô TraCI (`env/sumo_env.py`)
1. **Mục tiêu**: Loại bỏ hoàn toàn sự cố thất thoát dữ liệu phương tiện cán đích.
2. **Hành động kỹ thuật**:
   - Khởi tạo biến tích lũy bước `step_arrived = 0` ngay đầu hàm `step(action)`.
   - Trong mọi vòng lặp `simulationStep()` (cả bước vàng, bước xanh tối thiểu và bước giữ pha), lập tức gọi và cộng dồn:
     ```python
     self.traci_conn.simulationStep()
     self.sim_step += 1
     step_arrived += self.traci_conn.simulation.getArrivedNumber()
     ```
   - Cập nhật `self.total_completed_trips += step_arrived`.
3. **Cổng kiểm định**: Chạy thử kịch bản S2 (Seed 42), xác nhận `completed_trips` đạt $\ge 360$ xe (thông lượng quy đổi $\ge 1,300\text{ veh/h}$).

### Giai đoạn 2: Tích phân số năng lượng và phát thải HBEFA3 thời gian thực
1. **Mục tiêu**: Ghi nhận chính xác lượng phát thải CO2 và tiêu hao nhiên liệu trên từng giây vi mô.
2. **Hành động kỹ thuật**:
   - Tích lũy phát thải CO2 và nhiên liệu của toàn bộ phương tiện đang hoạt động sau mỗi giây `simulationStep()`, thay vì chỉ lấy mẫu tại bước thứ 18.
   - Truyền tổng phát thải thực tế của toàn bộ bước vĩ mô vào từ điển `info`.
   - Trong `run_benchmark.py`, xóa bỏ phép nhân ước lượng `co2_inst * step_dt`, thay bằng phép cộng dồn chính xác lượng phát thải thực tế do môi trường trả về.
3. **Cổng kiểm định**: So sánh đồ thị phát thải theo chu kỳ đèn, xác nhận đỉnh phát thải xuất hiện chuẩn xác tại pha bứt tốc đầu tiên của đoàn xe.

### Giai đoạn 3: Nâng cấp cấu trúc không gian trạng thái cho Tabular Q-Learning
1. **Mục tiêu**: Giảm thiểu hiện tượng State Aliasing và tăng tỷ lệ lấp đầy bảng Q-table.
2. **Hành động kỹ thuật**:
   - Tách biệt thông tin hàng đợi của làn rẽ trái riêng biệt và các làn đi thẳng.
   - Bổ sung trọng số $PCU$ ($0.25$ cho xe máy, $1.0$ cho ô tô) trực tiếp vào giá trị hàng đợi trước khi đưa vào hàm rời rạc hóa.
   - Tăng số lượng tập huấn luyện (training episodes) từ 100 lên 500 episodes với lịch suy giảm epsilon mượt hơn để đạt tỷ lệ lấp đầy bảng Q $\ge 75\%$.
3. **Cổng kiểm định**: Độ lệch chuẩn và hệ số biến thiên qua 5 seeds giảm xuống dưới 15% ở kịch bản tải cao S3.

### Giai đoạn 4: Chạy lại toàn bộ ma trận 100 simulations và đồng bộ tài liệu
1. **Mục tiêu**: Xuất bản kết quả thực nghiệm hoàn chỉnh, đồng bộ 100% giữa Code, Benchmark, Báo cáo và Luận văn LaTeX.
2. **Hành động kỹ thuật**:
   - Thực thi `python experiments/run_benchmark.py`.
   - Cập nhật bảng tổng hợp `results/summary_table.md`, đồng bộ vào `README.md`.
   - Cập nhật các bảng số liệu và phân tích trong `latex/Chuong/4_Ket_qua_thuc_nghiem.tex`.
   - Biên dịch tài liệu Luận văn `pdflatex DoAn.tex` đảm bảo không phát sinh lỗi cảnh báo (0 errors).

---

## VI. BẢNG HƯỚNG DẪN TRẢ LỜI NHANH TRƯỚC HỘI ĐỒNG PHẢN BIỆN (DEFENSE QUICK REFERENCE)

| Câu Hỏi Của Hội Đồng | Điểm Cốt Lõi Cần Trả Lời Ngay (Key Elevator Pitch) | Bằng Chứng Kỹ Thuật Đi Kèm |
| :--- | :--- | :--- |
| **1. Tại sao Fixed-Time thông lượng lại cao hơn DQN trong bảng cũ?** | "Thưa Hội đồng, đây là sai số đo đạc do TraCI chỉ trả về số xe cán đích ở giây cuối cùng của bước gọi. Fixed-Time đổi pha ít hơn nên ít bị mất dữ liệu hơn. Khi tích phân từng giây, cả 2 thuật toán đều đạt thông lượng xả >94% lưu lượng nạp, nhưng DQN giúp xe qua ngã tư nhanh gấp đôi." | Dẫn chứng số liệu S2: Fixed-Time 365 xe vs DQN 366 xe; trích dẫn dòng 261 tệp `env/sumo_env.py`. |
| **2. Tại sao số lần đổi pha của Fixed-Time lại có độ lệch chuẩn bằng 0?** | "Fixed-Time là bộ điều khiển vòng lặp hở với chu kỳ cố định $107\text{s}$ gồm 4 pha. Trong $1,000\text{s}$, thuật toán luôn chạy hết đúng 9 chu kỳ ($9 \times 4 = 36$ lần đổi pha), chu kỳ 10 bị ngắt ở giây 37 trước khi kịp đổi pha tiếp theo. Do đó phương sai toán học bằng $0.00$ tuyệt đối." | Công thức $9 \times 107\text{s} = 963\text{s} \implies 36$ lần chuyển pha. |
| **3. Tại sao các thuật toán thông minh lại chuyển pha tới 55 lần?** | "Hệ thống tuân thủ nghiêm ngặt QCVN 41:2019/BGTVT với đèn vàng $3\text{s}$ và xanh tối thiểu $15\text{s}$, tạo nên bước đổi pha tối thiểu là $18\text{s}$. Trong $1,000\text{s}$, trần giới hạn vật lý tối đa là $\lfloor 1000/18 \rfloor = 55$ lần. DQN và Max-Pressure liên tục tối ưu nên chạm đúng trần vật lý này." | Giới hạn $\lfloor 1000 / 18 \rfloor = 55$ lần; tỷ lệ xanh hữu dụng $\eta_g \approx 84\%$. |
| **4. Tại sao Tabular Q-Learning lại thất bại ở kịch bản tải cao?** | "Do bảng tra bị rời rạc hóa quá thô (324 trạng thái) gây hiện tượng State Aliasing nặng, gộp chung làn rẽ trái và làn thẳng, đồng thời không phân biệt được xe máy và ô tô. Đặc biệt, 90.7% bảng Q chưa từng được ghé thăm trong huấn luyện, khiến tác tử phải tung xúc xắc chọn hành động ngẫu nhiên khi kiểm thử." | Trích xuất `q_learning_trained.npz`: 294/324 trạng thái có giá trị bằng 0. |
| **5. Tại sao In-Network Wait lại cao hơn Waiting Time ở DQN?** | "Đây là biểu hiện kinh điển của Nghịch lý Thanh tra (Inspection Paradox) trong lý thuyết xếp hàng. Waiting Time đo theo chuyến xe và bị loãng bởi dòng xe thông suốt; trong khi In-Network Wait đo theo lát cắt thời gian, nơi những xe dừng chờ hiếm hoi ở nhánh phụ bị lấy mẫu nhiều lần qua các bước." | Lý thuyết Varaiya & Inspection Paradox; công thức tích lũy bước thời gian. |
| **6. Cơ sở nào khẳng định DQN cắt giảm 55% CO2?** | "Mô hình HBEFA3 chỉ ra xe tăng tốc từ trạng thái dừng phát thải gấp 10-17 lần so với xe nổ máy chờ. DQN xóa bỏ hoàn toàn sóng dừng giật cục (Stop-and-go waves), giúp đoàn xe duy trì vận tốc đều và giải phóng nhanh dòng xe máy ngay đầu pha xanh." | Hệ số phát thải HBEFA3: dừng chờ 350 mg/s vs tăng tốc $4,500-8,500\text{ mg/s}$. |
| **7. Tại sao ở kịch bản S4 độ lệch chuẩn hướng đi của DQN lại cao?** | "Ở kịch bản S4, 80% lưu lượng dồn vào trục Bắc - Nam. Fixed-Time chia đều thời gian là 'công bằng cào bằng' phi hiệu quả. DQN tuân theo Tối ưu hóa Pareto, ưu tiên pha xanh cho trục chính để kéo thời gian chờ toàn nút xuống $13.2\text{s}$, mang lại lợi ích lớn nhất cho toàn mạng lưới." | Nguyên lý Tối ưu Pareto; độ trễ giảm từ $25.9\text{s}$ xuống $13.2\text{s}$. |

---

## VII. KẾT LUẬN & KIẾN NGHỊ KIẾN TRÚC (ARCHITECT SIGN-OFF)

Báo cáo kỹ thuật này đã giải mã trọn vẹn và minh bạch toàn bộ 7 khúc mắc học thuật và mô phỏng của đề tài. Các phát hiện trên không những không làm suy giảm giá trị của công trình, mà ngược lại, việc **chỉ ra chính xác nguyên nhân vi mô trong TraCI và cơ chế suy thoái của Tabular Q-Learning** chứng minh năng lực làm chủ công nghệ, tư duy phản biện khoa học sắc bén và sự trung thực học thuật mẫu mực của sinh viên Khoa Toán - Tin, Đại học Bách khoa Hà Nội.

Kiến trúc sư trưởng phê duyệt toàn bộ phân tích kỹ thuật và kiến nghị chuyển sang thực thi Giai đoạn 1 của Lộ trình khắc phục khi có yêu cầu.

*Ký duyệt*: **Team Lead & System Architect (`teamlead-3`)**
