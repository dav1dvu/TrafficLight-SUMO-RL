# Kịch bản thuyết trình Đồ án 2 (Bản tiếng Việt)

**Đề tài:** Tối ưu đèn giao thông tại ngã tư sử dụng thuật toán học tăng cường  
**Sinh viên:** Vũ Nguyễn Quốc Đạt (MSSV: 20237425, Lớp Hệ thống thông tin quản lý K68)  
**GVHD:** TS. Đặng Hữu Tú  
**Tổng thời lượng dự kiến:** 17 đến 18 phút (chưa tính Q&A)

---

### [Slide 1 | 00:00 - 00:35] Trang bìa
Em xin chào thầy cô và các bạn. Em là Vũ Nguyễn Quốc Đạt, mã số 20237425, lớp Hệ thống thông tin quản lý K68. Dưới sự hướng dẫn của TS. Đặng Hữu Tú, hôm nay em báo cáo Đồ án 2 về tối ưu đèn giao thông bằng học tăng cường. Trọng tâm nằm ở dòng xe hỗn hợp có RTOR và việc chuyển mô hình 32 chiều từ ngã tư 3x3 sang 5x3.

### [Slide 2 | 00:35 - 01:05] Nội dung trình bày
Bài trình bày có năm phần, khoảng 17 đến 18 phút. Em nói nhanh phần đặt vấn đề rồi đi vào ba việc chính: dựng hai ngã tư 3x3 và 5x3 trên SUMO, thiết kế vector 32 chiều cùng hàm thưởng Semi-MDP, và chạy 120 lượt đánh giá có kiểm định thống kê. Phần cuối giới thiệu nguyên mẫu 3D quanh Ngã tư Vọng và các hạn chế còn lại.

---

### [Slide 3 | 01:05 - 02:15] Bối cảnh và ba đóng góp chính của đồ án
*(Chuyển qua trang mục 1)*

Ở Hà Nội và các đô thị lớn, giao thông tại ngã tư chủ yếu là dòng xe hỗn hợp. Xe máy, ô tô con và xe buýt dùng chung làn rộng 3,75 m. Khi đèn đỏ, xe máy len lên đầu hàng và đứng song song. Nhiều ngã tư còn cho rẽ phải khi đèn đỏ. Đèn Fixed-Time theo chu kỳ cố định hay bị lãng phí pha xanh lúc lưu lượng hai trục chênh nhau.

Đồ án này giữ các thuật toán quen thuộc và tập trung giải quyết ba phần kỹ thuật sát điều kiện đó. Một là dựng mô hình 3x3 đối xứng và 5x3 bất đối xứng trên SUMO với SL2015 ở mức 0,75 m, RTOR `'s'` và tỷ lệ đội xe dao động cộng trừ 5 điểm phần trăm. Hai là gom quan sát thành vector 32 chiều bất biến kèm hàm thưởng Semi-MDP tính thêm xe tồn đọng ngoài biên để chuyển thẳng từ 3x3 sang 5x3. Ba là chạy 120 lượt thử qua 5 seeds, kiểm định ANOVA, Paired t-test, Cohen's d, quét Fundamental Diagram và dựng thử 5 nút giao 3D.

### [Slide 4 | 02:15 - 03:15] Khoảng trống ở các bộ benchmark hiện có
Bảng này đặt cạnh nhau cách làm của các bộ benchmark phổ biến như RESCO hay sumo-rl với thiết kế của đồ án. Ở hầu hết bộ benchmark chuẩn, dòng xe giả định là 100% ô tô con chạy bám tâm làn. Cách thiết lập đó bỏ qua hành vi len lỏi của xe máy và vai trò của làn rẽ phải tự do.

Hơn nữa, nhiều nghiên cứu đưa trực tiếp số xe trên từng làn vật lý vào đầu vào của tác tử. Khi số làn thay đổi từ 12 lên 16, mô hình cũ không thể chạy lại mà phải đổi kiến trúc mạng và huấn luyện từ đầu. Đồ án khắc phục điểm này bằng biểu diễn 32 chiều theo 12 hướng di chuyển. Em giữ cố định bốn bộ điều khiển đại diện là Fixed-Time, Max-Pressure, Q-Learning và DQN để đánh giá rõ tác động của mô hình hóa và cách biểu diễn mới.

---

### [Slide 5 | 03:15 - 04:30] Hai cấu hình ngã tư: đối xứng 3x3 và bất đối xứng 5x3
*(Chuyển qua trang mục 2)*

Đóng góp đầu tiên là hai mạng lưới nút giao có nhánh dài 400 m trên Eclipse SUMO. Bên trái là bài toán gốc đối xứng 3x3 gồm 12 làn vào và 12 làn ra. Lưu lượng chia đều 50/50 giữa trục Bắc - Nam và Đông - Tây, với 60% đi thẳng, 20% rẽ phải và 20% rẽ trái. Kịch bản normal có 6.000 xe mỗi giờ và peak có 11.100 xe mỗi giờ.

Bên phải là bài toán chuyển giao bất đối xứng 5x3, gồm 16 làn vào và 16 làn ra. Trục chính Bắc - Nam có 5 làn mỗi chiều, còn trục phụ Đông - Tây có 3 làn mỗi chiều. Tỷ lệ lưu lượng là 60/40 nghiêng về trục chính, nhưng ở trục phụ tỷ lệ rẽ trái lên tới 60%. Kịch bản normal là 8.000 xe mỗi giờ và peak là 14.800 xe mỗi giờ. Cả hai cấu hình đều có làn rẽ phải riêng kích hoạt RTOR trạng thái `'s'` ở 4 làn ngoài cùng, xanh tối thiểu 15 giây, vàng 3 giây và bước giữ pha 5 giây.

### [Slide 6 | 04:30 - 05:30] Dòng xe hỗn hợp, phân làn phụ SL2015 và biến thiên đội xe
Trên bề rộng làn 3,75 m, mô hình phân làn phụ SL2015 chia mỗi làn thành 5 dải rộng 0,75 m. Nhờ đó, SUMO tái hiện được cảnh tối đa 3 xe máy đứng song song, hoặc 1 ô tô con đi cạnh 1 xe máy trong cùng một làn. Đây là khác biệt vật lý rất quan trọng khi tính năng lực thoát xe ở vạch dừng.

Về cơ cấu phương tiện, đồ án lấy mốc chuẩn 70% xe máy (0,25 PCU), 25% ô tô con (1,0 PCU) và 5% xe buýt dài 10,5 m (2,0 PCU). Thay vì cố định tỷ lệ này, mỗi cặp kịch bản và seed sẽ lấy mẫu lại trong biên độ cộng trừ 5 điểm phần trăm, với điều kiện tỷ lệ xe buýt luôn từ 1% trở lên và tổng bằng 100%. Mục đích là kiểm tra xem bộ điều khiển có ổn định khi thành phần dòng xe dao động nhẹ hay không. Toàn bộ 100 lượt benchmark chính kết thúc với 0 va chạm và 0 teleport.

---

### [Slide 7 | 05:30 - 06:45] Không gian quan sát 32D bất biến hình học
*(Chuyển qua trang mục 3)*

Đóng góp thứ hai giải quyết bài toán chuyển giao giữa hai ngã tư khác số làn. Thay vì đọc trạng thái từng làn vật lý, đồ án gom toàn bộ làn vào 12 hướng di chuyển chuẩn trên 4 nhánh (rẽ phải, đi thẳng, rẽ trái) và lấy giá trị trung bình trên mỗi làn.

Vector quan sát có đúng 32 chiều cho cả 3x3 lẫn 5x3. Mười hai chiều đầu là hàng đợi dừng trung bình mỗi làn chia cho 60. Mười hai chiều tiếp theo là độ chiếm dụng mặt đường trung bình mỗi làn chia cho 100. Bốn chiều từ 24 đến 27 biểu diễn one-hot pha xanh hiện tại. Ba chiều từ 28 đến 30 cung cấp tỷ lệ xe máy, ô tô và xe buýt đang chạy để hỗ trợ quy đổi PCU động. Chiều cuối cùng là thời gian đã giữ pha xanh hiện tại chia cho 120. Nhờ thiết kế này, mạng DQN và bảng Q-Learning huấn luyện trên 3x3 có thể nạp thẳng sang 5x3 mà không cần sửa lớp đầu vào.

### [Slide 8 | 06:45 - 07:45] Hàm thưởng Semi-MDP nhận thức tồn đọng và BalancedReplayBuffer
Khi huấn luyện tác tử ở tải cao điểm, em gặp hai vấn đề thực tế và xử lý trực tiếp trong môi trường. Thứ nhất, nếu hàm thưởng tính cả 4 làn rẽ phải tự do `_0` thì tác tử bị phạt bởi những xe mà đèn không hề điều khiển. Thứ hai, nếu hàm thưởng chỉ đếm xe bên trong mạng lưới thì tác tử có thể giữ xe chờ ngoài biên để làm nhỏ hàng đợi nội mạng. Vì vậy, hàm thưởng vi mô loại bỏ 4 làn RTOR và cộng thêm hệ số 0,25 lần số xe tồn đọng chưa nhập mạng.

Ngoài ra, giữ pha chỉ tốn 5 giây nhưng chuyển pha tốn 18 giây gồm 3 giây vàng và 15 giây xanh tối thiểu. Do đó, đồ án áp dụng chiết khấu hiệu dụng theo độ dài bước và quy đổi chi phí giữ hàng đợi theo công thức Semi-MDP trên slide. Ở phía DQN, em dùng BalancedReplayBuffer tách riêng bộ đệm cho tải normal và tải peak, rồi lấy mẫu 50/50 trong mỗi mini-batch. Cách làm này giúp mô hình không quên kịch bản nhẹ khi học kịch bản nặng.

### [Slide 9 | 07:45 - 08:30] Bốn bộ điều khiển và thiết kế cho chuyển giao
Em xin tóm tắt nhanh bốn bộ điều khiển, không đi sâu lại vào lý thuyết sách giáo khoa. Fixed-Time là phương án nền tính theo công thức Webster riêng cho từng mạng lưới. Max-Pressure tính độ chênh áp lực giữa làn vào và làn ra theo trọng số PCU trực tiếp trên vector 32 chiều nên áp dụng được ngay sang 5x3 mà không cần huấn luyện.

Q-Learning được nén xuống 864 trạng thái bất biến từ pha hiện tại, pha đông nhất, chênh lệch nhu cầu, thời lượng xanh và hai mức tải toàn mạng quanh ngưỡng 12 PCU mỗi làn. Còn DQN dùng kiến trúc Dueling Double-DQN gọn nhẹ, từ 32 lên 128 có LayerNorm, xuống 64 và tách hai nhánh Value và Advantage. Cả bốn bộ điều khiển dùng chung SumoIntersectionEnv, chung 5 seeds kiểm thử và có hàm chặn rò rỉ seed kiểm thử trong quá trình huấn luyện.

---

### [Slide 10 | 08:30 - 09:25] Quy trình thực nghiệm 120 lượt và độ an toàn
*(Chuyển qua trang mục 4)*

Đóng góp thứ ba là quy trình đánh giá ba bước gồm 120 lượt mô phỏng, mỗi lượt dài 3.600 giây. Bước 1 chạy 20 lượt Fixed-Time trên 3x3 để chọn chế độ pha đèn tốt hơn giữa split_4phase và symmetric_4phase. Bước 2 chạy 40 lượt đối chứng bốn thuật toán trên 3x3 với chế độ pha đã chọn. Bước 3 chuyển giao sang ngã tư 5x3 với 60 lượt, gồm cả hai chế độ Zero-Shot và Fine-Tuned cho Q-Learning và DQN.

Song song đó, đồ án quét thêm Fundamental Diagram qua 10 mức tải cho mỗi cấu hình, lên tới 13.500 xe mỗi giờ ở 3x3 và 18.000 xe mỗi giờ ở 5x3. Toàn bộ dữ liệu CSV đều đạt 0 va chạm, 0 teleport và 0 giá trị NaN. Các kết quả được đánh giá trên 6 chỉ số chính kèm kiểm định One-Way ANOVA, Paired Student's t-test, Wilcoxon và Cohen's d.

### [Slide 11 | 09:25 - 10:10] Bước 1: Sàng lọc chế độ pha đèn trên 3x3
Kết quả Bước 1 cho thấy chế độ symmetric_4phase vượt trội rõ rệt so với split_4phase trên cả hai mức tải. Ở tải bình thường, System Avg Wait giảm từ 319,57 giây xuống còn 64,23 giây. Ở tải cao điểm, con số này giảm từ 676,35 giây xuống 590,01 giây, và thông lượng tăng từ 6.744,4 lên 7.108,6 xe mỗi giờ.

Tính trung bình toàn cục trên 10 cặp ghép đôi, System Avg Wait giảm từ 497,96 xuống 327,12 giây, với p-value của t-test là 2,24 nhân 10 mũ trừ 4, Wilcoxon p bằng 1,95 nhân 10 mũ trừ 3 và độ lớn hiệu ứng Cohen's d bằng âm 1,871. Do đó, đồ án cố định symmetric_4phase cho toàn bộ 100 lượt đánh giá sau.

### [Slide 12 | 10:10 - 11:25] Bước 2: Kết quả bài toán gốc đối xứng 3x3
Chuyển sang kết quả trên ngã tư đối xứng 3x3 qua 40 lượt mô phỏng. Ở kịch bản normal 6.000 xe mỗi giờ, Max-Pressure dẫn đầu với System Avg Wait là 60,4 giây, Travel Delay 76,3 giây và Throughput đạt 5.750,4 xe mỗi giờ. DQN bám khá sát với 71,0 giây chờ hệ thống, còn Q-Learning đạt 115,4 giây.

Ở kịch bản peak 11.100 xe mỗi giờ, kết quả đảo chiều khi Fixed-Time lại giữ lợi thế về System Avg Wait ở mức 590,0 giây và thông lượng 7.108,6 xe mỗi giờ. Lý do là khi mạng lưới đối xứng 50/50 và rơi vào bão hòa ở cả bốn nhánh, chiến lược ít đổi pha của Fixed-Time (101 lần chuyển pha, tỷ lệ xanh hiệu dụng 91,6%) hạn chế tốt tổn thất do thời gian vàng. Trong khi đó, Q-Learning vẫn đạt Travel Delay thấp nhất (259,6 giây) và DQN giữ hàng đợi ngắn nhất (402,0 xe). Ở tải peak, ANOVA đạt p nhỏ hơn 0,001 trên 17 trên 18 chỉ số.

### [Slide 13 | 11:25 - 12:55] Bước 3: Kết quả chuyển giao bất đối xứng 5x3
Đây là phần kết quả quan trọng nhất của đồ án. Trên nút giao bất đối xứng 5x3, kiểm định ANOVA đạt p nhỏ hơn 0,001 trên 34/36 chỉ số và p nhỏ hơn 0,05 trên toàn bộ 36/36 chỉ số.

Ở tải normal 8.000 xe mỗi giờ, DQN sau tinh chỉnh đạt kết quả tốt nhất ở hầu hết chỉ số: System Avg Wait giảm xuống 37,7 giây, Travel Delay còn 47,6 giây, hàng đợi trung bình 80,5 xe và CO2 còn 311.488 mg mỗi xe. Fixed-Time bám sát với 40,1 giây chờ và thông lượng nhỉnh hơn một chút ở 7.730,2 xe mỗi giờ.

Ở giờ cao điểm 14.800 xe mỗi giờ, bức tranh thay đổi rõ. Cả ba thuật toán thích nghi đều vượt xa Fixed-Time ở mốc 453,4 giây chờ hệ thống và 10.635,8 xe mỗi giờ. Cụ thể, Max-Pressure đạt System Avg Wait thấp nhất ở 397,3 giây, giảm 12,4% so với Fixed-Time. Q-Learning sau tinh chỉnh đạt Throughput cao nhất với 11.249,2 xe mỗi giờ, tăng 5,8%. Còn DQN sau tinh chỉnh đạt Travel Delay thấp nhất ở 176,0 giây (giảm 40,3%), Mean Queue ngắn nhất 415,8 xe (giảm 45,5%) và phát thải CO2 thấp nhất ở 551.817 mg mỗi xe (giảm 29,0%). Điều này xác nhận giá trị của điều khiển thích nghi khi hình học và luồng rẽ bị mất cân đối.

### [Slide 14 | 12:55 - 14:05] So sánh Zero-Shot và Fine-Tuned: phát hiện hiện tượng quên
Biểu đồ này đặt trực tiếp bản Zero-Shot cạnh bản Fine-Tuned trên 5x3. Với DQN, việc tinh chỉnh từ trọng số 3x3 mang lại cải thiện đồng đều trên cả hai chế độ tải. Ở tải normal, System Avg Wait giảm 43,9% từ 67,3 xuống 37,7 giây. Ở tải peak, System Avg Wait giảm 23,0% từ 539,9 xuống 415,9 giây và Travel Delay giảm tới 46,4%. Nhờ có BalancedReplayBuffer, DQN giữ vững hiệu năng ở tải nhẹ khi thích nghi với tải nặng.

Ngược lại, đồ án phát hiện một hạn chế rõ ở Q-Learning dạng bảng. Khi tinh chỉnh trên 5x3, bảng Q cải thiện tốt ở tải peak và đạt thông lượng đỉnh, nhưng ở tải normal thời gian chờ lại tăng vọt 176,4% từ 46,0 lên 127,0 giây. Nguyên nhân là bảng Q chỉ chia tải toàn mạng thành hai mức quanh ngưỡng 12 PCU mỗi làn, nên quá trình cập nhật ở các tập cao điểm đã ghi đè lên hành vi của tải bình thường.

### [Slide 15 | 14:05 - 15:05] Thông lượng, phát thải CO2 và thời gian suy luận trên 5x3
Hai biểu đồ bên trên cho thấy thêm hai góc nhìn thực tiễn. Ở bên trái, trên kịch bản peak, nhóm thuật toán thích nghi thoát nhiều xe hơn và giảm mạnh CO2 mỗi xe so với Fixed-Time nhờ hạn chế dừng chờ kéo dài. Ở bên phải là thời gian suy luận trung bình cho mỗi quyết định. Max-Pressure tốn 0,036 ms, Q-Learning tốn 0,082 ms và DQN tốn 0,467 ms. Ngay cả mô hình nặng nhất là DQN cũng chỉ dùng dưới 0,01% ngân sách chu kỳ quyết định 5.000 ms, hoàn toàn đáp ứng thời gian thực.

Tuy vậy, đồ án cũng ghi nhận một sự đánh đổi cần nói thẳng: chỉ số Fairness, tức độ lệch chuẩn thời gian chờ giữa 4 nhánh, tăng mạnh ở giờ cao điểm 5x3. DQN tinh chỉnh có độ lệch 113,0 giây và Max-Pressure là 78,2 giây, so với 35,2 giây của Fixed-Time. Các thuật toán thích nghi đang ưu tiên giải tỏa trục chính Bắc - Nam đông xe hơn so với nhánh phụ Đông - Tây.

### [Slide 16 | 15:05 - 16:05] Biểu đồ cơ bản dòng giao thông
Để kiểm tra năng lực thoát xe cực đại, đồ án quét Fundamental Diagram trên 10 mức tải cho mỗi cấu hình. Trên 3x3 ở mức cầu 13.500 xe mỗi giờ, Q-Learning và Max-Pressure thoát được khoảng 4.450 PCU mỗi giờ, gần tương đương Fixed-Time ở 4.394,7 PCU mỗi giờ.

Khi sang 5x3 ở mức cầu 18.000 xe mỗi giờ, cả ba thuật toán thích nghi đều mở rộng năng lực thông hành rõ rệt. Q-Learning đạt 7.520,5 PCU mỗi giờ, cao hơn 15,3% so với Fixed-Time. Max-Pressure tăng 12,8% và DQN tăng 9,9%. Em xin lưu ý một điểm kỹ thuật: trên 5x3, các thuật toán thích nghi chưa bước vào nhánh suy giảm ở mức cầu 18.000 xe mỗi giờ nên đường khớp Greenshields bị chạm biên mật độ kẹt 600 PCU/km. Vì vậy, báo cáo dùng trực tiếp lưu lượng thoát thực quan sát cao nhất thay vì con số ngoại suy từ mô hình khớp.

---

### [Slide 17 | 16:05 - 17:00] Nguyên mẫu mở rộng: 5 nút giao 4 tầng 3D quanh Ngã tư Vọng
*(Chuyển qua trang mục 5)*

Ngoài bài toán đơn nút, em đặt riêng thư mục `extension_ngatuvong/` để thử dựng mạng thực tế tại Hà Nội bằng SUMO. Phần này tách biệt hoàn toàn nên 97 trên 97 bài test pytest của bài chính vẫn chạy sạch.

Bản đồ lấy tỷ lệ 1:1 từ OpenStreetMap trong khung 2,6 nhân 3,4 km quanh Ngã tư Vọng, phủ 130 mảnh ảnh Esri zoom 17 (sai số UTM 48N là 1,1 cm). Năm nút giao nằm trên bốn tầng cao độ: hai hầm chui Kim Liên và Kim Đồng ở mức -6 m, mặt đất kèm 4,83 km đường sắt Bắc - Nam ở 0 m, cầu vượt ở +6 m và Vành đai 2 trên cao ở +14 m. Toàn cảnh có 4.774 tòa nhà 3D, 99 trụ cầu, 15 cụm đèn và trình xem WebGL Three.js chạy ngoại tuyến. Thử nghiệm 1.800 giây ở tải +50% (54 luồng O-D, 6 đoàn tàu) cho thấy 6.900/6.948 xe vào mạng (99,3%), 0 va chạm, 0 phanh khẩn cấp và 26 teleport cục bộ.

### [Slide 18 | 17:00 - 17:55] Tổng kết đóng góp, hạn chế và hướng phát triển
Nhìn lại toàn bộ kết quả, đồ án dựng được hai mô hình 3x3 và 5x3 sát giao thông hỗn hợp ở Việt Nam, đưa ra vector 32 chiều cùng hàm thưởng Semi-MDP, và kiểm chứng qua 120 lượt chạy cho thấy thuật toán thích nghi thắng rõ trên nút giao 5x3 bất đối xứng. Nguyên mẫu 3D ở Ngã tư Vọng cũng đã sẵn sàng để mở rộng sang điều phối liên nút.

Ba hạn chế còn lại gồm: bảng Q 864 trạng thái bị quên tải nhẹ sau khi tinh chỉnh; độ lệch chờ giữa hai trục tăng lên ở giờ cao điểm; và RL mới điều khiển một nút đơn dùng trạng thái chính xác từ SUMO. Hướng đi sắp tới của em là thêm phạt công bằng nhánh phụ vào hàm thưởng, thử MARL (MAPPO, QMIX, CoLight) trên 5 nút Ngã tư Vọng, và đưa nhiễu cảm biến cùng ưu tiên xe buýt vào mô phỏng.

### [Slide 19-20 | 17:55 - 18:15] Tài liệu tham khảo và Cảm ơn
Đây là các tài liệu tham khảo chính dùng trong đồ án. Em cảm ơn thầy cô và các bạn đã theo dõi, rất mong nhận được câu hỏi từ hội đồng.
