# KỊCH BẢN THUYẾT TRÌNH BẢO VỆ ĐỒ ÁN TỐT NGHIỆP (ORAL DEFENSE SCRIPT)
## THỜI LƯỢNG CHUẨN: 15 – 18 PHÚT (18 SLIDES)

---
* **Đề tài**: Nghiên cứu & Thực nghiệm Điều khiển Tín hiệu Giao thông Ngã tư Hỗn hợp trên SUMO với 4 Thuật toán Điều khiển
* **Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt** — MSSV: **20237425**
* **Lớp & Khóa**: Hệ thống thông tin quản lý — Khóa **K68**
* **Khoa**: **Toán - Tin**, Trường Đại học Bách khoa Hà Nội
* **Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**
* **Tài liệu trình chiếu đi kèm**: [presentation_slides.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.html) & [presentation_slides.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.md)
---

## BẢNG PHÂN BỔ THỜI GIAN THUYẾT TRÌNH (PRESENTATION TIMELINE)

| Giai đoạn | Nội dung trọng tâm | Slide | Thời gian | Tích lũy |
| :--- | :--- | :---: | :---: | :---: |
| **Phần I: Mở đầu** | Bìa báo cáo, Thực trạng giao thông hỗn hợp, Khoảng trống nghiên cứu | 1 – 3 | 2 phút 30s | 00:00 – 02:30 |
| **Phần II: Công nghệ & Mô hình** | Mục tiêu, Kiến trúc Sublane 0.8m, Nút giao bất đối xứng 4x2, 4 Thuật toán điều khiển | 4 – 10 | 6 phút 30s | 02:30 – 09:00 |
| **Phần III: Thực nghiệm & Đồ thị** | Giao thức 100 runs, Bảng benchmark 20 dòng, 4 Đồ thị mới (fig6–fig9), Kiểm định ANOVA & t-test | 11 – 15 | 5 phút 30s | 09:00 – 14:30 |
| **Phần IV: Đóng góp & Kết luận** | Bài toán bất đối xứng S4, Giảm phát thải CO2, Hướng mở rộng, Q&A | 16 – 18 | 3 phút 00s | 14:30 – 17:30 |

---

## CHI TIẾT KỊCH BẢN TỪNG SLIDE (VERBATIM TRANSCRIPT)

### SLIDE 1: BÌA BÁO CÁO BẢO VỆ ĐỒ ÁN 2
* **Thời lượng dự kiến**: `00:00 – 00:35` (35 giây)
* **Thao tác**: Đứng thẳng, hai tay mở tự nhiên, ánh mắt quét bao quát toàn thể Hội đồng, mỉm cười lịch thiệp.

> *"Kính thưa Thầy/Cô Chủ tịch Hội đồng, thưa Quý Thầy/Cô trong Hội đồng chấm đồ án tốt nghiệp cùng toàn thể các bạn sinh viên có mặt trong phòng bảo vệ ngày hôm nay.*
>
> *Em tên là **Vũ Nguyễn Quốc Đạt**, sinh viên lớp Hệ thống thông tin quản lý Khóa 68, Khoa Toán - Tin, Trường Đại học Bách khoa Hà Nội. Dưới sự định hướng và hướng dẫn khoa học tận tình của **TS. Đặng Hữu Tú**, hôm nay em xin phép được báo cáo kết quả nghiên cứu Đồ án 2 với đề tài: **'Nghiên cứu & thực nghiệm điều khiển tín hiệu giao thông ngã tư hỗn hợp trên SUMO với 4 thuật toán điều khiển'**.*
>
> *Sau đây, em xin kính mời Quý Thầy/Cô cùng theo dõi nội dung báo cáo của em."*

---

### SLIDE 2: ĐẶT VẤN ĐỀ & THỰC TRẠNG GIAO THÔNG HỖN HỢP
* **Thời lượng dự kiến**: `00:35 – 01:35` (60 giây)
* **Thao tác**: Nhấn phím cách chuyển sang Slide 2. Trỏ tay hoặc dùng bút laser hướng vào số liệu **70% xe máy** và hình thái **Non-lane discipline**.

> *"Kính thưa Hội đồng, xuất phát điểm của đề tài bắt nguồn từ thực trạng giao thông đặc thù tại các đại đô thị Việt Nam như Hà Nội và Thành phố Hồ Chí Minh. Khác với các nước phát triển, dòng giao thông tại đô thị nước ta mang tính chất hỗn hợp rất cao (Mixed Traffic), trong đó **xe máy chiếm tỷ trọng chủ đạo khoảng 70%**, lưu thông đan xen cùng 30% ô tô.*
>
> *Đặc biệt, xe máy có hành vi di chuyển phi làn (Non-lane-based discipline). Thay vì xếp hàng nối đuôi theo làn phân định, người điều khiển xe máy thường xuyên len lỏi, tận dụng các khe hở ngang giữa các ô tô để vượt lên và tích tụ dày đặc tại vạch dừng khi gặp đèn đỏ.*
>
> *Hậu quả trực tiếp là vào giờ cao điểm, các đợt sóng dừng - chạy (stop-and-go) diễn ra liên tục, làm tiêu hao nhiên liệu và phát thải lượng lớn khí nhà kính CO₂.*
>
> *Vấn đề trọng tâm là: **Các mô hình điều khiển tín hiệu truyền thống được thiết kế dựa trên giả định dòng xe ô tô đơn nhất đi theo làn, do đó không tương thích và bộc lộ nhiều điểm nghẽn khi áp dụng vào ngã tư thực tế tại Việt Nam**."*

---

### SLIDE 3: HẠN CHẾ FIXED-TIME & KHOẢNG TRỐNG NGHIÊN CỨU
* **Thời lượng dự kiến**: `01:35 – 02:30` (55 giây)
* **Thao tác**: Chuyển Slide 3. Hướng laser vào hộp chu kỳ cố định 112s và ô Research Gap.

> *"Hiện nay, phần lớn các ngã tư tại Hà Nội vẫn đang vận hành theo cơ chế chu kỳ cố định (Fixed-Time Control), tính toán pha đèn tĩnh theo công thức Webster dựa trên số liệu đếm xe trong quá khứ.*
>
> *Phương pháp này bộc lộ 3 nhược điểm lớn: Thứ nhất là hoàn toàn thụ động, không thích ứng được với sự biến động tức thời của dòng xe. Thứ hai là gây lãng phí pha đèn xanh; ví dụ vào giờ cao điểm, khi dòng xe dồn ứ cục bộ 80% trên trục chính, đèn xanh vẫn bật đều cho nhánh phụ vắng xe. Thứ ba là nguy cơ tràn nút giao (Spillover), khi hàng đợi vượt quá chiều dài làn sẽ làm tê liệt mạng lưới lân cận.*
>
> *Khảo sát các công trình khoa học quốc tế, em nhận thấy một khoảng trống nghiên cứu rõ rệt: Các bộ benchmark lớn như RESCO tại NeurIPS 2021 hay CityFlow hầu hết đều tắt mô hình dải phân làn phụ, chưa mô phỏng được hành vi xe máy len lỏi. Hơn nữa, chưa có công trình nào đối chứng thực nghiệm quy mô lớn và kiểm định thống kê chuẩn mực giữa 4 họ thuật toán: Fixed-Time, Max-Pressure, Q-Learning và Deep Q-Network trên nút giao bất đối xứng thực tế với 70% xe máy."*

---

### SLIDE 4: MỤC TIÊU & ĐÓNG GÓP KỸ THUẬT CHÍNH
* **Thời lượng dự kiến**: `02:30 – 03:30` (60 giây)
* **Thao tác**: Chuyển Slide 4. Nhấn giọng vào 3 đóng góp khoa học chính và con số giảm độ trễ ấn tượng.

> *"Để giải quyết khoảng trống nghiên cứu nói trên, đề tài xác định 3 mục tiêu cụ thể:*
> * *Thứ nhất, xây dựng môi trường mô phỏng vi mô phản ánh chân thực dòng xe hỗn hợp với Sublane Model SL2015 trên nút giao bất đối xứng 4x2 trong Eclipse SUMO.*
> * *Thứ hai, hiện thực hóa và tối ưu 4 thuật toán điều khiển đèn tín hiệu từ cơ bản đến nâng cao.*
> * *Thứ ba, thiết lập ma trận thực nghiệm chuẩn hóa 100 lượt mô phỏng độc lập trên 5 kịch bản tải phức tạp.*
>
> *Từ 3 mục tiêu này, công trình đạt được 3 đóng góp kỹ thuật chính:*
> 1. *Đề xuất cải tiến thuật toán Max-Pressure bằng trọng số quy đổi tương đương xe con (PCU), gán xe máy = 0.25 PCU và ô tô = 1.0 PCU.*
> 2. *Thiết kế hàm phần thưởng đa mục tiêu cho mạng Deep Q-Network, kết hợp cân bằng giữa giảm độ dài hàng đợi và giảm thời gian chờ tích lũy.*
> 3. *Cung cấp bằng chứng định lượng thực nghiệm: DQN giảm từ 61.5% đến 84.6% thời gian chờ trung bình, giảm tới 88.7% độ trễ phương tiện cục bộ trên các luồng tiếp cận xung đột, tăng 16.7% thông lượng và cắt giảm 61.5% phát thải CO₂ so với Fixed-Time tại kịch bản cao điểm S3 với ý nghĩa thống kê p < 10⁻¹⁵."*

---

### SLIDE 5: KIẾN TRÚC HỆ THỐNG & MÔ HÌNH SUBLANE SL2015
* **Thời lượng dự kiến**: `03:30 – 04:30` (60 giây)
* **Thao tác**: Chuyển Slide 5. Trỏ laser vào sơ đồ luồng TraCI TCP API và thông số dải phụ 0.8m.

> *"Kính thưa Hội đồng, trên Slide 5 là kiến trúc hệ sinh thái mô phỏng vi mô mà em đã xây dựng.*
>
> *Hệ thống tích hợp giữa phần mềm Eclipse SUMO và môi trường Gymnasium thông qua giao thức TraCI TCP API với chu kỳ bước 1 giây. Tại mỗi bước mô phỏng, môi trường trích xuất vector trạng thái liên tục 30 chiều cung cấp cho tác tử điều khiển, nhận lại hành động lựa chọn pha đèn và chuyển cho Metrics Engine đo đạc.*
>
> *Điểm mấu chốt ở tầng vi mô là em đã kích hoạt cờ tham số `--lateral-resolution 0.8`. Chiều rộng làn đường tiêu chuẩn đô thị là 3.2m, do đó mỗi làn vật lý được chia thành đúng 4 dải làn phụ 0.8m. Phương tiện được tính toán tọa độ (x, y) liên tục.*
>
> *Xe máy có kích thước 1.9m × 0.8m, được cấu hình tham số `latAlignment="arbitrary"`, khoảng cách an toàn ngang `minGapLat=0.2m` và hệ số chuyển dải phụ `lcSublane=1.0`. Cấu hình này cho phép đúng 2 đến 3 xe máy dừng song song hoặc len lỏi qua khoảng trống cạnh ô tô con, tái hiện chính xác động học thực tế."*

---

### SLIDE 6: NÚT GIAO BẤT ĐỐI XỨNG 4x2 & 5 KỊCH BẢN LƯU LƯỢNG
* **Thời lượng dự kiến**: `04:30 – 05:30` (60 giây)
* **Thao tác**: Chuyển Slide 6. Giải thích hình học 4x2 bất đối xứng, 16 signal links và đặc tính 5 kịch bản.

> *"Về thiết kế mạng lưới, em xây dựng mô hình nút giao bất đối xứng J0 phản ánh đúng cấu trúc đại lộ và đường gom đô thị:*
> * *Trục chính Bắc - Nam: 4 làn vào và 4 làn ra mỗi hướng, bề rộng mặt cắt 12.8m, có dải phân cách giữa 2.0m.*
> * *Trục phụ Đông - Tây: 2 làn vào và 2 làn ra mỗi hướng, bề rộng mặt cắt 6.4m.*
> * *Tỷ lệ lưu lượng tổng giữa Trục chính và Trục phụ được phân bổ theo tỷ lệ 2 : 1.*
> * *Nút giao được quản lý bởi 16 liên kết tín hiệu đèn (Signal Links) theo chiều kim đồng hồ và chu kỳ 8 pha đèn tín hiệu độ dài 16 ký tự, gồm 4 pha xanh độc lập và 4 pha vàng 3s bảo vệ an toàn.*
>
> *Để đánh giá toàn diện năng lực của các thuật toán, em thiết lập 5 kịch bản lưu lượng mang tính thực tiễn cao:*
> * *S1 (Low Flow): 565 xe/h, dòng xe thưa thớt.*
> * *S2 (Medium Balanced): 1,394 xe/h, trạng thái giao thông ổn định thường nhật.*
> * *S3 (Congested Peak): 2,450 xe/h, trạng thái cao điểm dồn ứ, vượt năng lực thoát của chu kỳ cố định.*
> * *S4 (Asymmetric Rush Hour): Kịch bản bất đối xứng, trục Bắc - Nam chiếm 80% lưu lượng (1,600 xe/h), trục Đông - Tây chỉ chiếm 20%.*
> * *Và S5 (Wave Burst): Lưu lượng nền xen kẽ các xung đột biến bùng nổ lên tới 3,000 xe/h trong thời gian ngắn."*

---

### SLIDE 7: THUẬT TOÁN 1: FIXED-TIME BASELINE (WEBSTER)
* **Thời lượng dự kiến**: `05:30 – 06:15` (45 giây)
* **Thao tác**: Chuyển Slide 7. Giải thích chu kỳ 112s và phân tích nguyên nhân thất bại ở S4.

> *"Thuật toán đối chứng cơ bản đầu tiên là **Fixed-Time Baseline**. Em áp dụng công thức Webster để tính toán chu kỳ tối ưu cho lưu lượng trung bình, thu được tổng chu kỳ C = 112 giây, bao gồm 4 pha xanh độc lập xen kẽ các pha vàng 3 giây:*
> * *Pha 0: Đi thẳng & phải Bắc - Nam (30s) + Vàng (3s) `[GGGGrrrrGGGGrrrr]`*
> * *Pha 2: Rẽ trái bảo vệ Bắc - Nam (20s) + Vàng (3s) `[rrrrGrrrrrrrGrrr]`*
> * *Pha 4: Đi thẳng & phải Đông - Tây (30s) + Vàng (3s) `[rrrrrGGrrrrrrGGr]`*
> * *Pha 6: Rẽ trái bảo vệ Đông - Tây (20s) + Vàng (3s) `[rrrrrrrGrrrrrrrG]`*
>
> *Nhược điểm lớn của Fixed-Time bộc lộ rõ nhất ở kịch bản bất đối xứng S4: Dù trục chính Bắc - Nam đang ùn tắc lớn, hệ thống vẫn cứng nhắc bật đèn xanh cho trục Đông - Tây dù trục này hầu như không có xe, khiến chỉ số bất công bằng Fairness Index vọt lên tới 1,879.0 giây."*

---

### SLIDE 8: THUẬT TOÁN 2: MAX-PRESSURE CẢI TIẾN TRỌNG SỐ PCU
* **Thời lượng dự kiến**: `06:15 – 07:15` (60 giây)
* **Thao tác**: Chuyển Slide 8. Nhấn mạnh công thức trọng số PCU và cơ chế chống chập chờn (flickering).

> *"Thuật toán thứ hai là **Max-Pressure cải tiến với trọng số PCU**. Đây là giải thuật điều khiển thích nghi phi tham số, chọn pha đèn có chênh lệch áp lực phương tiện lớn nhất giữa các làn vào và làn thoát.*
>
> *Điểm cải tiến trọng tâm là đưa hệ số quy đổi tương đương xe con vào công thức tính áp lực:*
> $$w_{pcu}(l) = 0.25 \times N_{\text{motorcycle}}(l) + 1.0 \times N_{\text{car}}(l)$$
> *Nếu chỉ đếm đầu xe cơ học như Max-Pressure truyền thống, 4 chiếc xe máy len lỏi sẽ bị đánh đồng áp lực ngang với 4 chiếc ô tô. Trọng số 0.25 phản ánh chính xác diện tích chiếm dụng mặt đường và khoảng cách giãn cách thời gian xả dòng của xe máy.*
>
> *Để đảm bảo an toàn vận hành, em cài đặt ràng buộc thời gian xanh tối thiểu $t_{\text{min\_green}} = 10\text{s}$ nhằm triệt tiêu hiện tượng đổi pha liên tục (flickering), đồng thời luôn kích hoạt 3s đèn vàng chuyển tiếp. Thuật toán này có ưu điểm tính toán tức thời dưới 5 mili-giây, không cần dữ liệu huấn luyện, và đã giảm được 45.5% thời gian chờ tại kịch bản cao điểm S3."*

---

### SLIDE 9: THUẬT TOÁN 3: TABULAR Q-LEARNING (324 TRẠNG THÁI)
* **Thời lượng dự kiến**: `07:15 – 08:00` (45 giây)
* **Thao tác**: Chuyển Slide 9. Chỉ ra giới hạn của việc rời rạc hóa không gian trạng thái.

> *"Thuật toán thứ ba là **Tabular Q-Learning**. Để xây dựng bảng Q-table, em mô hình hóa bài toán theo Tiến trình quyết định Markov (MDP). Hàng đợi trên 4 hướng tiếp cận được rời rạc hóa thành 3 mức: Thấp (dưới 5 xe), Trung bình (6 đến 15 xe), và Cao (trên 15 xe). Kết hợp cùng 4 pha đèn xanh hiện tại, ta có không gian trạng thái gồm $3^4 \times 4 = 324$ trạng thái.*
>
> *Tác tử cập nhật giá trị Q theo phương trình Bellman với hệ số học $\alpha = 0.1$, hệ số chiết khấu $\gamma = 0.95$ và chiến lược khám phá $\epsilon$-greedy giảm dần từ 1.0 xuống 0.05.*
>
> *Tuy nhiên, thực nghiệm cho thấy Tabular Q-Learning gặp giới hạn: Do không gian trạng thái bị nén quá thô, mô hình không phân biệt được sự khác nhau giữa hàng đợi 16 xe và 40 xe ở kịch bản quá tải, dẫn đến hiện tượng bão hòa trạng thái và suy giảm hiệu năng khi lưu lượng tăng cao (hàng đợi vọt lên 58 xe ở kịch bản S3)."*

---

### SLIDE 10: THUẬT TOÁN 4: DEEP Q-NETWORK (PYTORCH DQN)
* **Thời lượng dự kiến**: `08:00 – 09:00` (60 giây)
* **Thao tác**: Chuyển Slide 10. Trỏ vào kiến trúc MLP 30D và 3 kỹ thuật ổn định huấn luyện.

> *"Để khắc phục triệt để hạn chế của phương pháp bảng, thuật toán thứ tư em triển khai là **Deep Q-Network (DQN)** xây dựng trên nền tảng PyTorch.*
>
> *Thay vì rời rạc hóa, DQN tiếp nhận vector trạng thái liên tục 30 chiều bao gồm: số xe dừng chờ và mật độ chiếm dụng chuẩn hóa trên 12 làn vào (4 làn Bắc, 4 làn Nam, 2 làn Đông, 2 làn Tây), 4 biến one-hot của pha hiện tại, tỷ lệ hiện diện xe máy và thời gian duy trì pha.*
>
> *Mạng nơ-ron xấp xỉ hàm giá trị là một mạng Perceptron đa tầng (MLP) gồm tầng đầu vào 30 chiều, hai tầng ẩn 128 và 64 nơ-ron sử dụng hàm kích hoạt ReLU, và tầng đầu ra dự đoán 4 giá trị Q-value tương ứng với 4 pha đèn.*
>
> *Quá trình huấn luyện hội tụ ổn định nhờ 3 kỹ thuật: Experience Replay Buffer 20,000 bước chuyển trạng thái giúp phá vỡ tương quan chuỗi thời gian; Target Network cập nhật chậm mỗi 500 bước nhằm ổn định mục tiêu; và hàm mất mát Smooth L1 Loss giúp kiểm soát độ dốc gradient trước các biến động đột ngột của hàng đợi."*

---

### SLIDE 11: THIẾT KẾ GIAO THỨC THỰC NGHIỆM (100 SIMULATIONS)
* **Thời lượng dự kiến**: `09:00 – 09:45` (45 giây)
* **Thao tác**: Chuyển Slide 11. Nhấn mạnh tính độc lập khách quan của 5 random seeds và 6 chỉ số đo đạc.

> *"Kính thưa Thầy/Cô, để đảm bảo tính khách quan và khả năng tái lập 100% của nghiên cứu, em đã thiết lập một ma trận thực nghiệm đối chứng toàn diện: **4 Thuật toán × 5 Kịch bản lưu lượng × 5 Random Seeds độc lập = Đúng 100 lượt chạy mô phỏng**.*
>
> *Mỗi lượt chạy kéo dài 1,000 giây mô phỏng SUMO. 5 hạt giống ngẫu nhiên độc lập (42, 101, 202, 303, 404) khởi tạo các luồng phương tiện khác biệt hoàn toàn về thời điểm xuất hiện và vị trí len lỏi của xe máy.*
>
> *Toàn bộ quá trình chạy đạt chuẩn tuyệt đối: 0 va chạm và 0 phương tiện bị dịch chuyển cưỡng bức (teleport). Hiệu năng được đo đạc đồng thời qua 6 nhóm chỉ số chuẩn hóa: Thời gian chờ trung bình, Độ trễ hành trình, Chiều dài hàng đợi (xe và PCU), Thông lượng thoát xe, Phát thải CO₂ và Chỉ số công bằng hướng Fairness Index."*

---

### SLIDE 12: BẢNG KẾT QUẢ SO SÁNH TỔNG HỢP (BENCHMARK SUMMARY)
* **Thời lượng dự kiến**: `09:45 – 10:45` (60 giây)
* **Thao tác**: Chuyển Slide 12. Hướng laser vào hàng kịch bản S3 (Peak) và S4 (Asym), đối chiếu các con số in vàng nổi bật.

> *"Trên Slide 12 là bảng số liệu tổng hợp của 100 lượt mô phỏng qua 5 seeds, hoàn toàn khớp với tệp `summary_table.tex`.*
>
> *Em xin phép hướng sự chú ý của Quý Thầy/Cô vào kịch bản cao điểm S3 (hàng màu hồng nổi bật):*
> * *Fixed-Time có thời gian chờ trung bình là **25.9 giây** và hàng đợi đỉnh điểm **41 xe**.*
> * *Max-Pressure giảm thời gian chờ xuống **14.1 giây** và hàng đợi đỉnh điểm còn **21 xe**.*
> * *Và **DQN đạt hiệu quả tối ưu nhất**, cắt giảm thời gian chờ xuống chỉ còn **10.0 giây** (giảm 61.5% so với Fixed-Time), đồng thời nâng thông lượng thoát qua nút từ 409.7 lên **478.1 xe/h** (tăng 16.7%), và cắt giảm phát thải CO₂ từ 37.7 kg xuống **14.5 kg**.*
>
> *Tại kịch bản bất đối xứng S4, DQN duy trì thời gian chờ chỉ 7.6 giây và đặc biệt là chỉ số công bằng Fairness Index đạt 67.7 giây, vượt trội hoàn toàn so với mức 1,879.0 giây của Fixed-Time và 1,014.4 giây của Max-Pressure."*

---

### SLIDE 13: TRỰC QUAN HÓA: THỜI GIAN CHỜ CI 95% & ĐỘNG THÁI CAO ĐIỂM (HÌNH 6 & 7)
* **Thời lượng dự kiến**: `10:45 – 11:45` (60 giây)
* **Thao tác**: Chuyển Slide 13. Phóng to Hình 6 phân tích khoảng tin cậy, sau đó chuyển sang Hình 7 phân tích diễn biến hàng đợi 1,000s.

> *"Để minh họa trực quan cho bảng số liệu, Slide 13 thể hiện hai biểu đồ chuẩn IEEE đầu tiên:*
>
> * **Hình 6 bên trái (So sánh Thời gian chờ kèm khoảng tin cậy 95%)**: Các cột của DQN luôn ở mức thấp nhất trên cả 5 kịch bản tải, giảm từ 61.5% đến 84.6% thời gian chờ so với Fixed-Time. Khoảng tin cậy 95% của DQN cực kỳ hẹp (tại S3 là [9.34, 10.58]s), chứng minh chính sách điều khiển hoạt động rất ổn định trước sự ngẫu nhiên của dòng xe.*
>
> * **Hình 7 bên phải (Chuỗi thời gian biến thiên hàng đợi xe và PCU trong kịch bản cao điểm S3)**: Đường màu đỏ của Fixed-Time liên tục leo dốc và dao động dữ dội, đỉnh hàng đợi vượt 41 xe, tiệm cận ngưỡng tràn nút giao. Ngược lại, đường màu xanh lục của DQN luôn duy trì phẳng lì ở đáy dưới 15 xe trong suốt 1,000 giây mô phỏng. Đường PCU luôn nằm dưới số xe thực tế nhờ hệ số 0.25 của 70% xe máy."*

---

### SLIDE 14: TRỰC QUAN HÓA: PHÂN RÃ CO2/NHIÊN LIỆU & RADAR ĐA MỤC TIÊU (HÌNH 8 & 9)
* **Thời lượng dự kiến**: `11:45 – 12:45` (60 giây)
* **Thao tác**: Chuyển Slide 14. Phóng to Hình 8 phân tích tỷ trọng xe máy vs ô tô, sau đó chuyển sang Hình 9 phân tích diện tích đa giác radar.

> *"Tiếp tục trên Slide 14 là hai biểu đồ đa chiều đánh giá môi trường và mục tiêu tổng thể:*
>
> * **Hình 8 (Phân rã phát thải CO₂ và tiêu thụ nhiên liệu giữa xe máy và ô tô con)**: Dù xe máy chiếm 70% số lượng, việc dừng - khởi động liên tục dưới chu kỳ Fixed-Time khiến động cơ xe máy sinh ra lượng khí thải rất lớn (24.0 kg CO₂ tại S3). DQN giúp xe máy lưu thông trôi chảy, cắt giảm phát thải xe máy xuống 9.3 kg và ô tô xuống 5.2 kg, tổng lượng nhiên liệu giảm từ 12.03 lít xuống 4.63 lít.*
>
> * **Hình 9 (Biểu đồ radar 6 trục đánh giá toàn diện)**: Khi chuẩn hóa cả 6 trục kỹ thuật, đa giác của DQN co hẹp tối ưu về phía tâm ở các trục chi phí (thời gian chờ, độ trễ, hàng đợi, phát thải, bất công bằng) và mở rộng tối đa ở trục thông lượng, khẳng định vị thế tối ưu Pareto đa mục tiêu."*

---

### SLIDE 15: KIỂM ĐỊNH Ý NGHĨA THỐNG KÊ KHOA HỌC
* **Thời lượng dự kiến**: `12:45 – 13:45` (60 giây)
* **Thao tác**: Chuyển Slide 15. Nhấn mạnh vào giá trị F-stat, p-value và kích thước hiệu ứng Cohen's d.

> *"Kính thưa Hội đồng, là một sinh viên Khoa Toán - Tin, em luôn đặt câu hỏi: Liệu sự vượt trội của DQN có phải do ngẫu nhiên may mắn trong mô phỏng hay không? Để trả lời câu hỏi này một cách chặt chẽ, em tiến hành 2 bài kiểm định thống kê chuẩn mực:*
>
> *1. **Kiểm định Phân tích phương sai một yếu tố (One-Way ANOVA)**: Kiểm tra giả thuyết vô hiệu $H_0$ là không có sự khác biệt giữa 4 thuật toán. Kết quả cho thấy giá trị kiểm định $F > 24.82$ và giá trị $p < 0.001$ trên toàn bộ 5 kịch bản lưu lượng (tại S1 đạt $F = 852.61, p = 7.42 \times 10^{-18}$; tại S5 đạt $F = 559.04, p = 2.11 \times 10^{-16}$). Ta hoàn toàn bác bỏ $H_0$, khẳng định sự khác biệt về hiệu năng giữa các thuật toán là có ý nghĩa thống kê thực chất.*
>
> *2. **Kiểm định Paired Student's t-test giữa DQN và Fixed-Time**: Ghép cặp qua 5 random seeds, tại kịch bản cao điểm S3 thu được $t = -60.03$ với $p = 4.61 \times 10^{-7}$. Kích thước hiệu ứng chuẩn hóa **Cohen's $|d| = 38.83$**, vượt xa ngưỡng hiệu ứng lớn 0.8, khẳng định mức độ tác động rất lớn và tính quy luật toán học của mô hình."*

---

### SLIDE 16: ĐÓNG GÓP NỔI BẬT & CƠ CHẾ KỸ THUẬT GIAO THÔNG
* **Thời lượng dự kiến**: `13:45 – 14:45` (60 giây)
* **Thao tác**: Chuyển Slide 16. Phân tích cơ chế quyền ưu tiên động và 16 sublanes ảo.

> *"Từ các kết quả phân tích trên, em xin giải thích cơ chế kỹ thuật giao thông đằng sau sự thành công của mô hình trên nút giao bất đối xứng 4x2:*
>
> * **Cơ chế cấp quyền ưu tiên động (Dynamic Priority) cho trục chính**: Trục chính Bắc - Nam tiếp nhận gấp đôi lưu lượng và có 4 làn tiếp cận. Khi hàng đợi dồn đến, Max-Pressure thông qua hàm áp lực tích lũy và DQN thông qua vector quan sát 30D tự động kéo dài pha xanh trục chính, không phân bổ cứng nhắc 50/50 như Fixed-Time.*
>
> * **Tận dụng 16 sublanes ảo để giải tỏa xe máy cực nhanh**: 4 làn đại lộ rộng 12.8m tạo ra 16 dải phụ 0.8m. Nhờ đặc tính len lỏi, 8 đến 12 xe máy có thể dàn hàng ngang cùng lúc vượt qua vạch dừng khi có đèn xanh, đẩy công suất xả tức thời lên mức tối đa mà không gây nghẽn trục phụ.*
>
> * **Độ công bằng hướng tuyệt vời**: DQN hạ Fairness Index từ 1,879.0 giây xuống chỉ còn **67.7 giây (cải thiện 96.4%)**, vừa ưu tiên trục chính, vừa chèn các pha xanh ngắn 10-15s xả sạch nhánh phụ, triệt tiêu hoàn toàn hiện tượng xe bị bỏ đói."*

---

### SLIDE 17: KẾT LUẬN & HƯỚNG PHÁT TRIỂN
* **Thời lượng dự kiến**: `14:45 – 15:45` (60 giây)
* **Thao tác**: Chuyển Slide 17. Trình bày dõng dạc 2 kết luận cốt lõi và 3 hướng mở rộng thực tế.

> *"Tóm lại, Đồ án 2 của em đã hoàn thành trọn vẹn các mục tiêu đề ra:*
> 1. *Xây dựng thành công môi trường vi mô mô phỏng dòng xe hỗn hợp 70% xe máy bằng Sublane Model SL2015 trên nút giao bất đối xứng 4x2 trong SUMO.*
> 2. *Kiểm chứng định lượng 4 thuật toán: Fixed-Time bộc lộ nhiều hạn chế; Max-Pressure cải tiến PCU là giải pháp thích nghi phi tham số hiệu quả cao, có thể triển khai thực địa ngay; và DQN là mô hình tối ưu toàn diện nhất.*
>
> *Về hướng phát triển trong tương lai, em đề xuất 3 hướng mở rộng:*
> * *Thứ nhất, mở rộng điều khiển mạng lưới đa nút giao bằng thuật toán Học tăng cường sâu đa tác tử (Multi-Agent RL như MAPPO hoặc QMIX) nhằm tạo làn sóng xanh (Green Wave) cho toàn bộ trục hành lang.*
> * *Thứ hai, thu hẹp khoảng cách Sim-to-Real: Tích hợp mô hình thị giác máy tính YOLO nhận diện mật độ phương tiện từ camera biên thời gian thực để cấp vector trạng thái cho mô hình ONNX DQN.*
> * *Thứ ba, tích hợp thêm người đi bộ qua đường và quyền ưu tiên cho xe buýt (Transit Signal Priority) thông qua cơ chế Action Masking."*

---

### SLIDE 18: LỜI CẢM ƠN & PHIÊN HỎI ĐÁP (Q&A)
* **Thời lượng dự kiến**: `15:45 – 16:30` (45 giây)
* **Thao tác**: Chuyển Slide 18. Cúi chào trang trọng, mắt nhìn thẳng Hội đồng với tâm thế tự tin sẵn sàng đối đáp.

> *"Kính thưa Quý Thầy/Cô,*
>
> *Để hoàn thành được đồ án này, em xin bày tỏ lòng biết ơn sâu sắc nhất tới **TS. Đặng Hữu Tú**, người Thầy đã luôn tận tâm định hướng tư duy khoa học, chỉ dẫn chi tiết và động viên em trong suốt quá trình nghiên cứu.*
>
> *Em cũng xin chân thành cảm ơn Quý Thầy/Cô trong Hội đồng Chấm Đồ án tốt nghiệp - Khoa Toán - Tin đã dành thời gian quý báu lắng nghe bài báo cáo của em.*
>
> *Em xin phép được kết thúc bài thuyết trình tại đây và rất mong nhận được những nhận xét, góp ý và câu hỏi phản biện từ Quý Thầy/Cô để công trình nghiên cứu của em được hoàn thiện hơn nữa.*
>
> *Em xin trân trọng cảm ơn Thầy/Cô!"*

---

## HƯỚNG DẪN TÁC PHONG & CHIẾN LƯỢC QUẢN TRỊ THỜI GIAN (TIME MANAGEMENT TIPS)

1. **Kiểm soát nhịp độ nói (Pacing)**: Tốc độ nói lý tưởng là **120 – 140 từ/phút**. Nhấn giọng rõ ràng tại các con số thực nghiệm then chốt (*"giảm 61.5% đến 84.6%"*, *"giảm tới 88.7% độ trễ"*, *"0.8 mét"*, *"PCU 0.25"*, *"p < 10⁻¹⁵"*).
2. **Quy tắc trỏ hình ảnh**: Khi nói về Hình 6 đến Hình 9, luôn hướng laser vào biểu đồ trước 1 giây rồi mới đọc số liệu, giúp Hội đồng dễ dàng theo dõi trục tung và trục hoành.
3. **Quản lý đồng hồ bấm giờ (Timer)**: Trong giao diện `presentation_slides.html`, nhấn chuột vào biểu tượng đồng hồ `⏱️ 00:00` ở thanh điều khiển dưới đáy để theo dõi mốc 15 phút. Nếu thấy đồng hồ chuyển màu cam (mốc 10 phút), cần đẩy nhanh các slide giới thiệu thuật toán để dành trọn vẹn 5 phút cho phần biểu đồ và kết quả thực nghiệm.
