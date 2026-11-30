# KỊCH BẢN THUYẾT TRÌNH BẢO VỆ ĐỒ ÁN 2 (ORAL DEFENSE SCRIPT)
## THỜI LƯỢNG CHUẨN: 15 ĐẾN 18 PHÚT

* **Đề tài**: Nghiên cứu & Thực nghiệm Điều khiển Tín hiệu Giao thông Ngã tư Hỗn hợp 5x2 Tích hợp RTOR trên SUMO
* **Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt**, MSSV: **20237425**
* **Lớp & Khóa**: Hệ thống thông tin quản lý, Khóa **K68**
* **Khoa**: **Toán - Tin**, Trường Đại học Bách khoa Hà Nội
* **Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**
* **Tài liệu trình chiếu đi kèm**: [presentation_slides.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.html) & [presentation_slides.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.md)

---

## BẢNG PHÂN BỔ THỜI GIAN THUYẾT TRÌNH

| Giai đoạn | Nội dung trọng tâm | Slide | Thời gian | Tích lũy |
| :--- | :--- | :---: | :---: | :---: |
| **Phần I: Mở đầu** | Bìa báo cáo, Thực trạng đội xe 3 nhóm & RTOR, Khoảng trống nghiên cứu | 1 - 3 | 2 phút 30s | 00:00 - 02:30 |
| **Phần II: Mô hình & Thuật toán** | Kiến trúc 5x2 (400m), Split-Phasing, 18 links, 4 thuật toán (`min_green=15s`) | 4 - 6 | 5 phút 30s | 02:30 - 08:00 |
| **Phần III: Thực nghiệm & Đồ thị** | Ma trận 80 runs (3.600s), 8 nhóm chỉ số, 8 biểu đồ (`fig1..fig8`), ANOVA | 7 - 9 | 6 phút 30s | 08:00 - 14:30 |
| **Phần IV: Kết luận & Q&A** | Đóng góp chính, hạn chế và hướng phát triển | 10 | 2 phút 30s | 14:30 - 17:00 |

---

## CHI TIẾT KỊCH BẢN THUYẾT TRÌNH

### PHẦN I: MỞ ĐẦU (SLIDE 1 - 3)

> *"Kính thưa Quý Thầy/Cô trong Hội đồng chấm đồ án, em tên là **Vũ Nguyễn Quốc Đạt**, sinh viên lớp Hệ thống thông tin quản lý K68, Khoa Toán - Tin, Trường Đại học Bách khoa Hà Nội. Dưới sự hướng dẫn của **TS. Đặng Hữu Tú**, hôm nay em xin báo cáo Đồ án 2 với đề tài: Nghiên cứu và thực nghiệm điều khiển tín hiệu giao thông ngã tư hỗn hợp 5x2 tích hợp RTOR trên SUMO.*
>
> *Tại các đô thị lớn ở Việt Nam, dòng xe mang tính hỗn hợp cao với khoảng 80% xe máy len lỏi phi làn, 15% ô tô con và 5% xe buýt thân dài 10,5m có gia tốc chậm. Ngoài ra, quy tắc rẽ phải khi đèn đỏ (RTOR) giúp thoát dòng sớm nhưng chịu ảnh hưởng lớn khi làn đường gom dùng chung bị xe buýt hoặc xe đi thẳng chắn phía trước. Các benchmark chuẩn quốc tế như RESCO hay CityFlow thường giả định dòng xe thuần ô tô và chưa đánh giá đồng thời RTOR, xe buýt 5% cùng thời gian suy luận RL trong cửa sổ 1 giờ thực tế (3.600 giây)."*

---

### PHẦN II: MÔ HÌNH HÌNH HỌC 5x2 & 4 THUẬT TOÁN (SLIDE 4 - 6)

> *"Để phản ánh sát thực tế, em xây dựng nút giao bất đối xứng 5x2 trên SUMO với chiều dài mỗi nhánh 400m, độ phân giải sublane SL2015 là 0,8m và tỷ lệ rẽ 70% đi thẳng, 15% rẽ phải, 15% rẽ trái:*
> * *Trục chính Bắc - Nam có 5 làn vào và 5 làn ra phân làn cứng: làn 0 chỉ rẽ phải, làn 1 đến 3 đi thẳng, làn 4 rẽ trái.*
> * *Trục phụ Đông - Tây có 2 làn vào và 2 làn ra dùng chung: làn 0 thẳng + phải, làn 1 thẳng + trái.*
> * *Vì làn 1 trục Đông - Tây dùng chung đi thẳng và rẽ trái, em áp dụng Split-Phasing (`EAST_ALL` pha 4 và `WEST_ALL` pha 6) trên 18 liên kết tín hiệu, kết hợp trạng thái RTOR `'s'` cho 4 liên kết rẽ phải `[0, 5, 9, 14]` trong các pha đỏ.*
>
> *Cả 4 bộ điều khiển đều tuân thủ bắt buộc thời gian xanh tối thiểu 15 giây và vàng 3 giây thông qua môi trường Gymnasium `SumoIntersectionEnv` 36 chiều:*
> 1. *Fixed-Time Webster chu kỳ 105 giây (`38/15/20/20s`) cho giờ bình thường 8.000 xe/giờ.*
> 2. *Max-Pressure sử dụng trọng số PCU 3 nhóm xe (0,25 cho xe máy, 1,0 cho ô tô, 2,0 cho xe buýt) trên 14 làn vào/ra.*
> 3. *Semi-MDP Tabular Q-Learning với 144 trạng thái đồng trục theo pha, hiệu chỉnh ngưỡng rời rạc lên 4 và 12 PCU cho dải lưu lượng 8.000 đến 14.800 xe/giờ.*
> 4. *Deep Q-Network (MLP `36 -> 128 -> 64 -> 4`) huấn luyện công bằng 20 tập (3.600s/tập) cùng lịch 4 kịch bản với Q-Learning."*

---

### PHẦN III: KẾT QUẢ THỰC NGHIỆM 80 LƯỢT CHẠY (SLIDE 7 - 9)

> *"Ma trận thực nghiệm gồm 4 thuật toán nhân 4 kịch bản nhân 5 hạt giống ngẫu nhiên (42, 101, 202, 303, 404), tổng cộng 80 lượt chạy 3.600 giây. Toàn bộ 80 lượt ghi nhận 0 va chạm, 0 teleport và 0 dữ liệu khuyết thiếu.*
>
> *Kết quả chính theo từng kịch bản:*
> * *Ở S1 Normal (8.000 xe/giờ), Fixed-Time Webster khớp với tải thiết kế nên đạt thời gian chờ 145,6s; DQN bám sát ở mức 153,0s; Max-Pressure giữ công bằng hướng tốt nhất (95,5s).*
> * *Ở S2 Peak (14.800 xe/giờ), Q-Learning giảm 30,4% thời gian chờ trung bình xuống 179,8s (so với 258,1s của Fixed-Time) và giảm hàng đợi xuống 581,9 xe (1.985,3 m). Tuy nhiên, một số xe nhánh phụ bị giữ lâu khiến Max Wait của Q-Learning lên 997,8s. Trong khi đó, DQN đạt thông lượng cao nhất 8.552,2 xe/giờ (+2,2% so với Fixed-Time), độ trễ hành trình `timeLoss` thấp nhất (357,1s) và phát thải CO2/xe thấp nhất (768.508 mg/xe).*
> * *Ở S3 Asymmetric (12.000 xe/giờ, 55/45), DQN dẫn đầu thời gian chờ (179,3s), độ trễ (236,5s) và tổng CO2 (4.973,9 kg).*
> * *Ở S4 Dynamic Wave (4 khung 15 phút: 8k -> 14.8k -> 12k -> 6.4k), Q-Learning giữ thời gian chờ thấp nhất (185,7s, giảm 19,2%) còn DQN đạt thông lượng cao nhất (7.745,2 xe/giờ) và độ trễ thấp nhất (306,3s).*
>
> *Về tốc độ suy luận sau bước làm nóng PyTorch, cả Q-Learning (0,28 - 0,33 ms) và DQN (0,31 - 0,35 ms) đều nhanh hơn rất nhiều so với bước quyết định 5.000 ms. Bảng tra $O(1)$ của Q-Learning ổn định với độ trễ cực đại dưới 0,62 ms, còn DQN có đỉnh trễ 1,53 - 44,65 ms. Kiểm định ANOVA xác nhận 57/60 phép thử đạt p < 0,001 và 60/60 đạt p < 0,05."*

---

### PHẦN IV: KẾT LUẬN & HƯỚNG PHÁT TRIỂN (SLIDE 10)

> *"Tóm lại, đồ án đã xây dựng hoàn chỉnh môi trường mô phỏng 5x2 RTOR với đội xe 3 nhóm và đánh giá công bằng 4 thuật toán qua 80 lượt chạy 3.600 giây. Trong hướng phát triển tiếp theo, em đề xuất mở rộng sang điều phối đa nút giao (MARL), bổ sung tín hiệu ưu tiên xe buýt (TSP) và kết nối camera AI biên ước lượng trạng thái 36 chiều. Em xin cảm ơn Quý Thầy/Cô và kính mong nhận được các câu hỏi phản biện từ Hội đồng."*
