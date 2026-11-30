# SỔ TAY PHẢN BIỆN BẢO VỆ ĐỒ ÁN 2
## HỘI ĐỒNG PHẢN BIỆN HỌC THUẬT & CHUẨN BỊ BẢO VỆ

* **Đề tài**: Nghiên cứu và thực nghiệm điều khiển tín hiệu giao thông ngã tư hỗn hợp 5x2 tích hợp RTOR trên SUMO
* **Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt**, MSSV: **20237425**
* **Lớp & Khóa**: Hệ thống thông tin quản lý, Khóa **K68**, Khoa **Toán - Tin**, ĐHBK Hà Nội
* **Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**
* **Bộ dữ liệu thực nghiệm**: 80 simulations độc lập (4 thuật toán x 4 kịch bản x 5 seeds, 3.600s/lượt)

---

## 1. CHIẾN THUẬT TRẢ LỜI (PREP)

1. **P (Point)**: Trả lời trực diện câu hỏi trong 1 câu.
2. **R (Reason)**: Giải thích cơ chế kỹ thuật và toán học.
3. **E (Evidence)**: Trích dẫn số liệu từ `results/benchmark_summary.csv`, `results/statistical_test_report.md` và Chương 3, Chương 4.
4. **P (Point)**: Chốt lại ý nghĩa ứng dụng.

---

## 2. CÂU HỎI PHẢN BIỆN TRỌNG TÂM

### Câu 1: Tính mới của cấu hình 5x2 RTOR và đội xe 3 nhóm so với các benchmark quốc tế (RESCO, CityFlow) là gì?
* **Trả lời mẫu**:
  Các benchmark quốc tế thường mô phỏng dòng xe thuần ô tô theo làn, chiều dài nhánh ngắn và không xét xe máy len lỏi hay xe buýt. Đồ án đóng góp 3 điểm cụ thể:
  1. Mô hình nút giao bất đối xứng 5x2 (nhánh 400m, 14 làn vào/ra, Split-Phasing Đông - Tây + RTOR `'s'`) với độ phân giải sublane `0.8m` cho 80% xe máy (0.25 PCU), 15% ô tô (1.0 PCU) và 5% xe buýt (2.0 PCU, dài 10.5m).
  2. Chuẩn hóa không gian quan sát 36 chiều và ràng buộc `min_green = 15s` đồng bộ trên cả 4 thuật toán (`Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN`).
  3. Benchmark 80 lượt chạy 3.600s (0 va chạm, 0 teleport) đo 8 nhóm chỉ số gồm cả P95/Max waiting time, `timeLoss`, phát thải CO2 phân rã 3 nhóm xe (mg/xe và kg), đường cong học và tốc độ suy luận RL (`ms/quyết định`).

### Câu 2: Tại sao trục Đông - Tây phải dùng Split-Phasing (`EAST_ALL`, `WEST_ALL`) thay vì tách pha đi thẳng và rẽ trái?
* **Trả lời mẫu**:
  Trên trục Đông - Tây, chỉ có 2 làn mỗi hướng: làn 0 dùng chung đi thẳng + rẽ phải, làn 1 dùng chung đi thẳng + rẽ trái. Nếu tách riêng hai pha `EW_STRAIGHT` và `EW_LEFT` chạy đối xứng hai đầu Đông - Tây, xe rẽ trái ở làn 1 sẽ dừng chờ trong khi xe đi thẳng phía sau trên cùng làn 1 bị chặn, gây kẹt chéo. Split-Phasing cho phép toàn bộ nhánh Đông (`EAST_ALL`, pha 4) hoặc toàn bộ nhánh Tây (`WEST_ALL`, pha 6) thoát đồng thời mà vẫn giữ nguyên `action_dim = 4`.

### Câu 3: Cơ chế RTOR `'s'` vận hành như thế nào và xe buýt 5% tác động gì lên RTOR?
* **Trả lời mẫu**:
  Bốn liên kết rẽ phải `[0, 5, 9, 14]` được gán trạng thái `'s'` (yield/stop-and-go) trong các pha đỏ và `'G'` trong pha xanh cùng hướng. Trên trục Bắc - Nam có làn 0 rẽ phải riêng nên 15% xe rẽ phải thoát liên tục khi làn đích trống. Tuy nhiên trên trục Đông - Tây, làn 0 dùng chung đi thẳng + rẽ phải: khi một xe buýt dài 10,5m (chiếm 2,0 PCU) dừng chờ đèn đỏ đi thẳng ở đầu làn 0, nó tạm thời chặn xe rẽ phải phía sau cho tới khi pha xanh mở. Điều này giải thích vì sao bộ điều khiển cần phân bổ pha hợp lý cho nhánh Đông - Tây.

### Câu 4: Tại sao lại nâng ngưỡng rời rạc Q-Learning lên `4/12` PCU và `2/6` PCU?
* **Trả lời mẫu**:
  Ở cấu hình 4x2 cũ (600 - 2.400 xe/giờ), ngưỡng `<= 1.0` và `<= 4.0` PCU phù hợp với hàng đợi nhỏ. Khi chuyển sang 5x2 với nhánh 400m và lưu lượng 8.000 - 14.800 xe/giờ, tổng PCU trên một pha có thể lên tới hàng chục PCU. Nếu giữ ngưỡng cũ, gần như toàn bộ trạng thái rơi vào bin cao nhất gây hiện tượng State Aliasing. Nâng ngưỡng `curr_demand` lên `4 / 12` PCU và `gap` lên `2 / 6` PCU giúp Q-Learning phân biệt được mức tải và đạt mức giảm 30,4% thời gian chờ ở S2 Peak (179,8s vs 258,1s).

### Câu 5: Tại sao trong bảng kết quả 80 lượt chạy, Q-Learning có thời gian chờ trung bình thấp nhất ở S2/S4, nhưng DQN lại có thông lượng và độ trễ trung bình hành trình tốt hơn?
* **Trả lời mẫu**:
  Hai thuật toán học ra hai chính sách khác nhau dưới cùng hàm thưởng và 20 tập huấn luyện:
  * Q-Learning (bảng 144 trạng thái, 79/144 ô được thăm) phản ứng mạnh với chênh lệch hàng đợi tức thời nên giảm thời gian chờ trung bình của xe hoàn thành xuống 179,8s ở S2 và 185,7s ở S4, nhưng đánh đổi bằng `in_network_avg_wait_s` cao (184,8s ở S2) và `max_waiting_time_s` tới 997,8s cho xe nhánh phụ.
  * DQN hội tụ về chính sách giữ pha chính kết hợp RTOR `'s'` (`effective_green_ratio = 1.000`, `phase_switch_count = 0`), loại bỏ hoàn toàn 3 giây đèn vàng mất mát mỗi lần chuyển pha. Nhờ vậy DQN tối đa hóa thông lượng (8.552,2 veh/h ở S2, 7.745,2 veh/h ở S4), giữ `timeLoss` thấp nhất ở S2 (357,1s), S3 (236,5s), S4 (306,3s) và phát thải CO2/xe thấp nhất.

### Câu 6: Đánh giá tốc độ suy luận giữa Q-Learning và DQN có ý nghĩa gì cho triển khai thực tế?
* **Trả lời mẫu**:
  Khi đo bằng `time.perf_counter_ns()` sau bước warm-up PyTorch (chế độ `torch.inference_mode()`):
  * Q-Learning có thời gian suy luận trung bình `0,2811 - 0,3330 ms` và cực đại dưới `0,62 ms` nhờ tra bảng $O(1)$.
  * DQN có trung bình `0,3073 - 0,3456 ms` nhưng cực đại đạt `1,53 - 44,65 ms` do chi phí thực thi mạng nơ-ron.
  Cả hai đều nhỏ hơn rất nhiều so với chu kỳ quyết định `delta_time = 5.000 ms` (5 giây), hoàn toàn khả thi cho triển khai thời gian thực trên máy tính công nghiệp (IPC) tại nút giao.

---

## 3. BẢNG TRA CỨU NHANH SỐ LIỆU (CHEAT-SHEET 80 RUNS, 3.600s)

* **An toàn mô phỏng**: 80/80 runs hoàn thành, `collisions = 0`, `teleports = 0`, `NaN/Inf = 0`.
* **ANOVA**: 57/60 phép thử đạt $p < 0,001$; 60/60 phép thử đạt $p < 0,05$.
* **S1 Normal (8.000 veh/h)**: Fixed-Time Wait `145.6s`, Delay `188.0s`, Thru `6950.2 veh/h`; DQN Wait `153.0s`, Thru `6886.8 veh/h`; Max-Pressure Fairness `95.5s`.
* **S2 Peak (14.800 veh/h)**: Q-Learning Wait `179.8s` (-30.4% vs FT `258.1s`, $p=2.82\times 10^{-6}$), Mean Q `581.9 veh` (`1985.3 m`), CO2 `7178.3 kg`; DQN Thru `8552.2 veh/h` (+2.2% vs FT `8370.0`, $p=4.60\times 10^{-5}$), Delay `357.1s`, CO2/veh `768,508 mg/xe`.
* **S3 Asym (12.000 veh/h, 55/45)**: DQN Wait `179.3s`, Delay `236.5s`, CO2 `4973.9 kg` (`585,445 mg/xe`), Thru `7702.2 veh/h` (FT `7725.6 veh/h`).
* **S4 Dynamic Wave (4x900s)**: Q-Learning Wait `185.7s` (-19.2% vs FT `229.7s`), Mean Q `470.8 veh` (`1582.0 m`), CO2 `5812.0 kg`; DQN Thru `7745.2 veh/h`, Delay `306.3s`, CO2/veh `693,163 mg/xe`.
