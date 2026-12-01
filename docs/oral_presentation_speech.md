# KỊCH BẢN THUYẾT TRÌNH BẢO VỆ ĐỒ ÁN 2 (TIẾNG VIỆT)

* **Thời lượng mục tiêu**: 12 - 13 phút (phù hợp khung 10 - 15 phút)
* **Tài liệu trình chiếu**: [presentation_slides.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.html) (song ngữ) | [presentation_slides_vi.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides_vi.html) (tiếng Việt)
* **Sinh viên thực hiện**: Vũ Nguyễn Quốc Đạt (MSSV: 20237425) - Lớp HTTTQL K68, Khoa Toán - Tin, Đại học Bách khoa Hà Nội
* **Giảng viên hướng dẫn**: TS. Đặng Hữu Tú

---

## BẢNG PHÂN BỔ THỜI GIAN (12 SLIDES - 12 PHÚT 30 GIÂY)

| Slide | Nội dung trọng tâm | Thời lượng | Mốc tích lũy |
| :---: | :--- | :---: | :---: |
| 1 | Mở đầu và giới thiệu đề tài | 0:30 | 00:30 |
| 2 | Đặt vấn đề và khoảng trống nghiên cứu | 1:00 | 01:30 |
| 3 | Mô hình nút giao 5x2, Sublane SL2015 và RTOR | 1:15 | 02:45 |
| 4 | 4 kịch bản lưu lượng và 4 thuật toán điều khiển | 1:15 | 04:00 |
| 5 | Tổng hợp ma trận 80 lượt mô phỏng | 1:00 | 05:00 |
| 6 | Thời gian chờ trung bình và độ trễ hành trình | 1:15 | 06:15 |
| 7 | Độ dài hàng đợi và thời gian chờ cực đại / P95 | 1:00 | 07:15 |
| 8 | Thông lượng giải tỏa và phát thải CO2 theo 3 nhóm xe | 1:15 | 08:30 |
| 9 | Chuỗi thời gian sóng lưu lượng và đường cong huấn luyện | 1:00 | 09:30 |
| 10 | Tốc độ suy luận thời gian thực và đánh đổi chuyển pha | 1:00 | 10:30 |
| 11 | Kiểm định thống kê ANOVA và Paired Student's t-test | 1:00 | 11:30 |
| 12 | Kết luận, hạn chế và hướng phát triển | 1:00 | 12:30 |

---

## NỘI DUNG THUYẾT TRÌNH CHI TIẾT

### Slide 1 - Mở đầu (00:00 - 00:30)
Kính thưa Quý Thầy/Cô trong Hội đồng chấm đồ án. Em tên là Vũ Nguyễn Quốc Đạt, sinh viên lớp Hệ thống thông tin quản lý K68, Khoa Toán - Tin, Trường Đại học Bách khoa Hà Nội. Dưới sự hướng dẫn của TS. Đặng Hữu Tú, hôm nay em xin trình bày Đồ án 2 với đề tài: "Nghiên cứu và thực nghiệm điều khiển tín hiệu giao thông ngã tư hỗn hợp 5x2 tích hợp RTOR trên SUMO".

### Slide 2 - Đặt vấn đề và khoảng trống nghiên cứu (00:30 - 01:30)
Giao thông tại các đô thị lớn ở Việt Nam mang đặc thù dòng xe hỗn hợp gồm khoảng 80% xe máy, 15% ô tô con và 5% xe buýt thân dài 10,5m. Khác với ô tô đi đúng tim làn, xe máy thường xuyên len lỏi và xếp hàng song song trước vạch dừng. Bên cạnh đó, quy tắc rẽ phải khi đèn đỏ (RTOR) giúp thoát dòng sớm nhưng dễ bị xe buýt hoặc xe đi thẳng chắn lối trên các làn dùng chung ở đường gom.

Trong khi đó, các bộ benchmark quốc tế phổ biến như RESCO hay CityFlow thường giả định dòng xe thuần ô tô và đi theo làn cứng. Vì vậy, nghiên cứu này tập trung xây dựng một môi trường mô phỏng bất đối xứng 5x2 tích hợp đồng thời mô hình phân làn phụ, RTOR, 5% xe buýt và ràng buộc thời gian xanh tối thiểu 15 giây, nhằm đánh giá công bằng giữa điều khiển cổ điển và học tăng cường trên cả hiệu năng giao thông, phát thải và độ trễ suy luận.

### Slide 3 - Mô hình nút giao 5x2, Sublane SL2015 và RTOR (01:30 - 02:45)
Trên nền tảng SUMO, em thiết kế nút giao bất đối xứng 5x2 với chiều dài mỗi nhánh 400m. Trục chính Bắc - Nam gồm 5 làn mỗi chiều được phân làn cứng: làn ngoài cùng bên phải chỉ rẽ phải, 3 làn giữa đi thẳng và làn trong cùng rẽ trái bảo vệ. Trục phụ Đông - Tây gồm 2 làn dùng chung cho cả đi thẳng với rẽ phải hoặc rẽ trái.

Để mô phỏng hành vi len lỏi của 80% xe máy, hệ thống kích hoạt mô hình Sublane SL2015 với độ phân giải ngang 0,8m, chia mỗi làn thành các dải phụ ảo. Hệ thống sử dụng 18 liên kết tín hiệu và 8 pha với cơ chế Split-Phasing cho trục Đông - Tây nhằm loại bỏ xung đột khóa chéo trên làn dùng chung. Bốn liên kết rẽ phải được gán trạng thái RTOR cho phép nhường đường và rẽ phải khi đèn đỏ. Tỷ lệ chuyển hướng đồng nhất là 70% đi thẳng, 15% rẽ phải và 15% rẽ trái, với hệ số quy đổi trung bình 0,45 PCU trên mỗi phương tiện.

### Slide 4 - 4 kịch bản lưu lượng và 4 thuật toán điều khiển (02:45 - 04:00)
Em thiết lập 4 kịch bản lưu lượng kéo dài 3.600 giây, tương đương một giờ vận hành thực tế: S1 bình thường (8.000 xe/giờ), S2 cao điểm (14.800 xe/giờ), S3 lệch hướng (12.000 xe/giờ với tỷ lệ trục chuyển sang 55/45) và S4 sóng lưu lượng động thay đổi theo 4 khung 15 phút từ 8.000 lên 14.800, qua 12.000 và hạ về 6.400 xe/giờ.

Bốn thuật toán được đối chứng công bằng qua cùng một giao diện môi trường 36 chiều với ràng buộc thời gian xanh tối thiểu 15 giây, vàng 3 giây và bước quyết định 5 giây:
1. Fixed-Time thiết kế theo phương pháp Webster với chu kỳ cố định 105 giây cho tải S1.
2. Max-Pressure tính áp lực hàng đợi dựa trên trọng số quy đổi PCU của cả 3 nhóm phương tiện trên 14 làn vào và làn ra.
3. Tabular Q-Learning mô hình hóa theo bài toán bán-Markov gồm 144 trạng thái rời rạc đồng trục theo pha, có mặt nạ lượt thăm để tránh kẹt tại các trạng thái chưa được khám phá.
4. Deep Q-Network sử dụng mạng nơ-ron đa tầng tiếp nhận trực tiếp vector quan sát liên tục 36 chiều kết hợp bộ nhớ lặp lại 20.000 mẫu và mạng mục tiêu.

### Slide 5 - Tổng hợp 80 lượt mô phỏng (04:00 - 05:00)
Ma trận thực nghiệm gồm 4 thuật toán nhân 4 kịch bản nhân 5 hạt giống ngẫu nhiên, tổng cộng 80 lượt mô phỏng độc lập. Toàn bộ 80 lượt chạy hoàn thành an toàn với 0 va chạm, 0 phương tiện bị dịch chuyển cưỡng bức và tỷ lệ hoàn thành chuyến từ 59,2% đến 87,5%.

Nhìn vào bảng tổng hợp, có sự phân hóa rõ rệt theo chế độ tải: Fixed-Time giữ lợi thế ở kịch bản bình thường S1 và lệch hướng S3 khi lưu lượng khớp với chu kỳ thiết kế, trong khi ở cao điểm quá tải S2, DQN dẫn đầu đồng thời về thời gian chờ, độ trễ, hàng đợi, thông lượng và phát thải.

### Slide 6 - Thời gian chờ trung bình và độ trễ hành trình (05:00 - 06:15)
Biểu đồ thứ nhất cho thấy rõ sự đối lập giữa tải bình thường và tải cao điểm. Tại S1 và S3, Fixed-Time duy trì thời gian chờ hoàn thành chuyến thấp nhất ở mức 158,9 giây và 183,1 giây. Tuy nhiên, khi lưu lượng tăng vọt lên 14.800 xe/giờ ở S2, Fixed-Time bị đẩy thời gian chờ lên 250,8 giây và thời gian chờ toàn hệ thống lên 659,0 giây. Tại đây, DQN cắt giảm 25,0% thời gian chờ hoàn thành chuyến xuống còn 188,1 giây và giảm 17,2% thời gian chờ toàn hệ thống xuống 545,3 giây. Ở kịch bản sóng lưu lượng động S4, Max-Pressure giữ thời gian chờ thấp nhất là 202,1 giây, còn DQN tiếp tục dẫn đầu về độ trễ hành trình thực tế với 266,9 giây.

### Slide 7 - Độ dài hàng đợi và thời gian chờ cực đại / P95 (06:15 - 07:15)
Hai biểu đồ tiếp theo minh họa độ dài hàng đợi và phần đuôi phân bố thời gian chờ. Nhờ mô hình Sublane cho phép xe máy xếp hàng song song, tổng chiều dài hàng đợi ở giờ cao điểm S2 dao động từ 1.931,5m ở DQN đến 2.310,9m ở Fixed-Time, nằm gọn trong sức chứa 5.600m của nút giao và không xảy ra tràn ngược.

Tuy nhiên, phân tích chỉ số đuôi cho thấy một đánh đổi quan trọng về tính công bằng: nhờ xoay vòng pha đều đặn, Fixed-Time khống chế thời gian chờ cực đại ở mức 939 đến 1.067 giây. Trong khi đó, các bộ điều khiển thích ứng ở tải cao điểm S2 có xu hướng ưu tiên trục chính, đẩy thời gian chờ cực đại của một số xe nhánh phụ lên khoảng 1.420 đến 1.474 giây.

### Slide 8 - Thông lượng và phát thải CO2 theo 3 nhóm xe (07:15 - 08:30)
Về năng lực giải tỏa và tác động môi trường, tại kịch bản cao điểm S2, DQN đạt thông lượng cao nhất với 9.722,2 xe/giờ, vượt 11,1% so với Fixed-Time, đồng thời đạt mức phát thải CO2 trên mỗi phương tiện thấp nhất là 627.586 mg/xe. Q-Learning đứng thứ hai với thông lượng 9.553,8 xe/giờ, tăng 9,2%.

Kết quả phân rã theo 3 nhóm phương tiện cũng cho thấy một thực tế đáng chú ý: dù xe buýt chỉ chiếm 5% tổng số xe, lượng phát thải CO2 của nhóm này trong kịch bản S2 lên tới 1.148,1 kg, gần tương đương với toàn bộ 15% ô tô con cộng lại là 1.228,2 kg. Điều này khẳng định vai trò thiết yếu của việc đưa xe buýt vào bài toán đánh giá phát thải đô thị.

### Slide 9 - Chuỗi thời gian sóng lưu lượng và đường cong huấn luyện (08:30 - 09:30)
Trên chuỗi thời gian 3.600 giây của kịch bản S4, cả 4 bộ điều khiển đều phản ứng rõ rệt tại mốc 900 giây khi lưu lượng tăng đột biến từ 8.000 lên 14.800 xe/giờ, duy trì ổn định ở giai đoạn lệch hướng và xả nhanh hàng đợi sau mốc 2.700 giây.

Về quá trình huấn luyện trên kịch bản luân phiên, Q-Learning được huấn luyện qua 32 tập và bao phủ 58 trên 144 trạng thái, trong khi DQN thực hiện 25.355 bước cập nhật gradient qua 20 tập. Cả hai tác tử đều vượt qua bài kiểm định không bỏ đói nhánh với tỷ lệ đạt 100%.

### Slide 10 - Tốc độ suy luận và đánh đổi chuyển pha (09:30 - 10:30)
Về tốc độ suy luận sau bước làm nóng, phép tra bảng của Q-Learning chỉ mất từ 0,036 đến 0,041 ms cho mỗi quyết định và độ trễ cực đại dưới 0,20 ms, nhanh hơn khoảng 10 lần so với DQN. Mạng nơ-ron DQN đạt trung bình từ 0,370 đến 0,433 ms và độ trễ cực đại tối đa 1,30 ms. Cả hai đều nhỏ hơn hàng nghìn lần so với chu kỳ điều khiển 5.000 ms ngoài thực tế.

Biểu đồ đánh đổi chuyển pha xác nhận cả Q-Learning và DQN đều chuyển pha chủ động từ 125 đến 164 lần mỗi giờ với tỷ lệ thời gian xanh hiệu dụng đạt 0,864 đến 0,895, không bị suy biến về chính sách giữ cố định một pha.

### Slide 11 - Kiểm định thống kê ANOVA và Paired Student's t-test (10:30 - 11:30)
Để bảo đảm tính chặt chẽ khoa học, toàn bộ dữ liệu 80 lượt chạy được kiểm định bằng phương pháp thống kê. Phân tích phương sai một yếu tố ANOVA trên 72 phép thử biến ngẫu nhiên cho thấy 53 trên 72 phép thử đạt mức ý nghĩa rất cao dưới 0,001 và 67 trên 72 phép thử đạt mức ý nghĩa dưới 0,05.

Khi đối chứng ghép cặp trực tiếp giữa DQN và Q-Learning qua 5 hạt giống, DQN giảm thời gian chờ trung bình tốt hơn 8,9% có ý nghĩa thống kê tại kịch bản cao điểm S2. Tại các kịch bản còn lại, sự khác biệt về thời gian chờ giữa hai mô hình RL không có ý nghĩa thống kê, trong khi Q-Learning nhanh hơn đáng kể về tốc độ suy luận trên cả 4 kịch bản.

### Slide 12 - Kết luận, hạn chế và hướng phát triển (11:30 - 12:30)
Tóm lại, đồ án đã xây dựng hoàn chỉnh môi trường mô phỏng nút giao 5x2 tích hợp RTOR cho dòng xe hỗn hợp 3 nhóm và hoàn thành bộ benchmark 80 lượt chạy an toàn tuyệt đối. Kết quả cho thấy DQN phát huy ưu thế rõ rệt khi hệ thống quá tải ở giờ cao điểm, còn Fixed-Time vẫn hiệu quả ở tải thiết kế ổn định.

Đề tài còn ba hạn chế chính: phạm vi mới dừng ở một nút giao đơn lập, vẫn tồn tại đánh đổi giữa thông lượng và thời gian chờ cực đại nhánh phụ ở tải cao điểm, và dữ liệu quan sát 36 chiều hiện lấy trực tiếp từ mô phỏng lý tưởng. Trong hướng phát triển tiếp theo, em đề xuất mở rộng sang điều phối đa nút giao bằng học tăng cường đa tác tử, bổ sung ưu tiên tín hiệu cho xe buýt và kết nối mô hình thị giác máy tính biên để ước lượng trạng thái từ camera thực tế.

Em xin trân trọng cảm ơn Quý Thầy/Cô đã lắng nghe và kính mong nhận được các câu hỏi góp ý từ Hội đồng.
