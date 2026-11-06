# SỔ TAY PHẢN BIỆN THỰC CHIẾN BẢO VỆ ĐỒ ÁN 2
## HỘI ĐỒNG PHẢN BIỆN HỌC THUẬT & CHUẨN BỊ BẢO VỆ ĐỒ ÁN

---
* **Đề tài**: Nghiên cứu và đánh giá các thuật toán điều khiển tín hiệu giao thông thích nghi và học tăng cường tại nút giao hỗn hợp trên mô hình mô phỏng SUMO
* **Sinh viên thực hiện**: **Vũ Nguyễn Quốc Đạt** — MSSV: **20237425**
* **Lớp & Khóa**: Hệ thống thông tin quản lý — Khóa **K68**
* **Khoa**: **Toán - Tin**
* **Giảng viên hướng dẫn**: **TS. Đặng Hữu Tú**
* **Môi trường mô phỏng**: Eclipse SUMO 1.20+ (Mô hình Sublane Model SL2015)
* **Bộ dữ liệu thực nghiệm**: 100 simulations độc lập ($4 \text{ thuật toán} \times 5 \text{ kịch bản} \times 5 \text{ seeds}$)
---

## MỤC LỤC
1. [Khung Năng Lực & Chiến Thuật Thuyết Trình Bảo Vệ](#1-khung-năng-lực--chiến-thuật-thuyết-trình-bảo-vệ)
2. [Góc Nhìn 1: Chủ Tịch Hội Đồng — Tính Mới & Khả Năng Ứng Dụng Thực Tiễn](#2-góc-nhìn-1-chủ-tịch-hội-đồng--tính-mới--khả-năng-ứng-dụng-thực-tiễn)
   - *Câu 1: Tính mới và đóng góp khoa học so với các công trình quốc tế?*
   - *Câu 2: Lộ trình và kiến trúc triển khai thực tế tại Hà Nội / TP.HCM?*
3. [Góc Nhìn 2: Phản Biện 1 — Chuyên Gia Kỹ Thuật Giao Thông & Mô Phỏng SUMO](#3-góc-nhìn-2-phản-biện-1--chuyên-gia-kỹ-thuật-giao-thông--mô-phỏng-sumo)
   - *Câu 3: Cơ sở khoa học của `--lateral-resolution 0.8` và trọng số $PCU_{moto} = 0.25$?*
   - *Câu 4: Kiểm soát xung đột/va chạm và cơ sở tính toán pha vàng 3,0 giây?*
4. [Góc Nhìn 3: Phản Biện 2 — Chuyên Gia Trí Tuệ Nhân Tạo & Deep Reinforcement Learning](#4-góc-nhìn-3-phản-biện-2--chuyên-gia-trí-tuệ-nhân-tạo--deep-reinforcement-learning)
   - *Câu 5: Thiết kế hàm phần thưởng ($r_t$) và cơ chế phòng chống Reward Hacking?*
   - *Câu 6: Tại sao Tabular Q-Learning sụp đổ ở tải cao còn DQN lại vượt trội?*
5. [Góc Nhìn 4: Phản Biện 3 — Chuyên Gia Vận Trù Học & Thống Kê Ứng Dụng](#5-góc-nhìn-4-phản-biện-3--chuyên-gia-vận-trù-học--thống-kê-ứng-dụng)
   - *Câu 7: Độ tin cậy thống kê của ma trận 100 runs với 5 random seeds?*
   - *Câu 8: Giải thích ý nghĩa kiểm định One-way ANOVA ($F > 21.6$) và Welch's t-test ($t = -83.21$)?*
   - *Câu 9: Bản chất đánh đổi Pareto giữa Thông lượng (Throughput) và Phát thải $\text{CO}_2$?*
6. [Góc Nhìn 5: Devil's Advocate — Phản Biện Gai Góc, Sim-to-Real & Giới Hạn Đề Tài](#6-góc-nhìn-5-devils-advocate--phản-biện-gai-góc-sim-to-real--giới-hạn-đề-tài)
   - *Câu 10: Khoảng cách Sim-to-Real: Camera thực tế bị che khuất/nhiễu thì hệ thống xử lý sao?*
   - *Câu 11: Nút giao đơn lẻ (Isolated) có gây ùn tắc dây chuyền cho toàn mạng lưới?*
   - *Câu 12: Tại sao chưa xét đến Người đi bộ (Pedestrians) và Xe buýt ưu tiên (TSP)?*
7. [Bảng Tra Cứu Nhanh Số Liệu Thực Nghiệm Cốt Lõi (Cheat-Sheet)](#7-bảng-tra-cứu-nhanh-số-liệu-thực-nghiệm-cốt-lõi-cheat-sheet)

---

## 1. KHUNG NĂNG LỰC & CHIẾN THUẬT THUYẾT TRÌNH BẢO VỆ

### 1.1. Tâm thế và tác phong của sinh viên Khoa Toán - Tin
1. **Khẩu khí khoa học**: Đi thẳng vào vấn đề, tự tin, phát âm chuẩn các thuật ngữ chuyên ngành (Sublane Model, TraCI, Markov Decision Process, Experience Replay, Target Network, Welch's t-test, Cohen's d).
2. **Quy tắc 3 giây**: Sau khi Thầy/Cô dứt câu hỏi, dừng lại hít thở sâu 2-3 giây để tổng hợp ý, thể hiện sự chín chắn, tôn trọng câu hỏi và tránh nói nhịu hoặc vội vàng.
3. **Cấu trúc trả lời PREP chuẩn quốc tế**:
   - **P (Point)**: Đưa ra câu trả lời trực diện ngắn gọn trong 1 câu (Ví dụ: *"Dạ thưa Thầy/Cô, việc chọn PCU = 0.25 dựa trên 2 căn cứ: diện tích chiếm dụng vật lý và khoảng cách giãn cách thời gian xả hàng đợi theo TCVN 4054"*).
   - **R (Reason)**: Giải thích lý do và cơ chế hoạt động đằng sau.
   - **E (Evidence)**: Dẫn chứng số liệu thực nghiệm từ Chương 4 và phương trình từ Chương 3 của đồ án (Ví dụ: *"Theo Bảng 4.1 và kiểm định t-test tại trang 33..."*).
   - **P (Point)**: Khẳng định lại kết luận và tính ứng dụng.

---

## 2. GÓC NHÌN 1: CHỦ TỊCH HỘI ĐỒNG — TÍNH MỚI & KHẢ NĂNG ỨNG DỤNG THỰC TIỄN

### Câu 1: Tính mới (Novelty) và đóng góp khoa học cốt lõi của đề tài là gì khi so sánh với hàng trăm bài báo về Traffic Signal Control hiện nay?
* **Mức độ quan trọng**: Rất cao (Định vị giá trị nghiên cứu).
* **Mục đích chất vấn**: Đánh giá sinh viên có hiểu vị trí của công trình mình trong bản đồ khoa học hay chỉ chạy lại code mẫu có sẵn trên mạng.

#### Câu trả lời mẫu mực:
> *"Kính thưa Thầy/Cô Chủ tịch Hội đồng và Quý Thầy/Cô,*
> 
> Hầu hết các công trình nghiên cứu Traffic Signal Control quốc tế uy tín hiện nay (như bộ benchmark RESCO tại NeurIPS 2021 của Ault & Sharon hay CityFlow của Đại học bang Pennsylvania) đều vận hành trên giả định **luồng giao thông thuần ô tô con (lane-based discipline)**, trong đó phương tiện xếp hàng nối đuôi theo làn đơn nhất. Giả định này hoàn toàn sụp đổ khi áp dụng vào thực tế ngã tư đô thị Việt Nam — nơi **xe máy chiếm áp đảo ~70%**, liên tục luồn lách, chuyển dải phụ và dừng song song 2 đến 3 xe trong cùng một làn đường vật lý.
> 
> Đóng góp cốt lõi và tính mới của Đồ án 2 thể hiện ở 3 điểm then chốt:
> 1. **Mô hình hóa vi mô sát thực tế**: Khai thác mô hình phân làn phụ **Sublane Model (SL2015)** trong SUMO với độ phân giải ngang $0,8\text{m}$, tái hiện chân thực hành vi len lỏi phi làn của dòng xe hỗn hợp Việt Nam.
> 2. **Cải tiến thuật toán Max-Pressure với trọng số quy đổi tương đương xe con (PCU)**: Phương trình $P_m = \sum_{l \in In} w_{pcu}(l) q(l) - \sum_{l' \in Out} w_{pcu}(l') q(l')$ (Công thức 3.1) quy đổi xe máy $= 0,25\text{ PCU}$, khắc phục triệt để hiện tượng thiên lệch khi đếm đầu xe cơ học.
> 3. **Kiểm chứng thực nghiệm đa diện quy mô lớn**: Thiết lập ma trận 100 simulations trên 5 kịch bản tải cực đoan. Kết quả chứng minh DQN giảm **65,28% thời gian chờ** ($t = -83,21, p < 10^{-8}$), tăng **33,64% thông lượng** và cắt giảm **66,0% phát thải $\text{CO}_2$** so với chu kỳ cố định Fixed-Time."*

---

### Câu 2: Nếu Sở GTVT Hà Nội hoặc TP.HCM muốn ứng dụng kết quả nghiên cứu này vào một nút giao thực tế, phương án kỹ thuật cụ thể là gì?
* **Mức độ quan trọng**: Cao (Khả năng chuyển giao công nghệ).
* **Mục đích chất vấn**: Kiểm tra tư duy hệ thống thông tin quản lý và tính thực tiễn công nghệ.

#### Câu trả lời mẫu mực:
> *"Dạ thưa Thầy/Cô, để triển khai kết quả nghiên cứu vào thực tế tại một ngã tư như Chùa Bộc - Tây Sơn hay Đê La Thành, em đề xuất kiến trúc hệ thống 3 tầng (3-Tier Edge Architecture):
> 
> 1. **Tầng cảm biến biên (Edge Vision)**: Lắp đặt 4 camera AI góc rộng tại 4 hướng tiếp cận. Sử dụng mô hình nhận diện thời gian thực (như YOLOv8 hoặc YOLOv10 rút gọn) chạy trên máy tính nhúng NVIDIA Jetson Orin để đếm số lượng xe máy và ô tô theo vùng (ROI) trên từng làn tiếp cận với tần suất 1 Hz.
> 2. **Tầng xử lý điều khiển (Controller IPC)**: Một máy tính công nghiệp (IPC) đặt trong tủ điều khiển đèn tín hiệu:
>    - **Giai đoạn 1 (Triển khai tức thì)**: Cài đặt giải thuật **Max-Pressure cải tiến PCU**. Thuật toán này phi tham số, không cần dữ liệu huấn luyện phức tạp, tính toán tức thời (< 5ms) và đã chứng minh giảm được 51,4% thời gian chờ trong nghiên cứu của em.
>    - **Giai đoạn 2 (Tối ưu hóa nâng cao)**: Chạy mô hình **DQN đã đóng gói dưới dạng ONNX / TensorRT**, tiếp nhận vector 30 chiều từ camera AI để suy luận pha đèn tiếp theo.
> 3. **Cơ chế dự phòng an toàn (Fail-Safe Watchdog)**: Tủ điều khiển giao tiếp với bộ chấp hành đèn tín hiệu qua chuẩn giao tiếp công nghiệp NTCIP hoặc rơ-le tiếp điểm khô. Nếu camera bị mất tín hiệu hoặc máy tính biên gặp sự cố quá 1 chu kỳ, bộ watchdog tự động ngắt và chuyển về chu kỳ cố định truyền thống (Webster Fixed-Time) để đảm bảo giao thông không bao giờ bị tê liệt."*

---

## 3. GÓC NHÌN 2: PHẢN BIỆN 1 — CHUYÊN GIA KỸ THUẬT GIAO THÔNG & MÔ PHỎNG SUMO

### Câu 3: Cơ sở khoa học nào để tác giả chọn độ phân giải ngang `--lateral-resolution 0.8` và trọng số $PCU_{moto} = 0.25$? Có phải chọn ngẫu nhiên theo trực giác không?
* **Mức độ quan trọng**: Cực kỳ quan trọng (Tính xác thực vi mô).
* **Mục đích chất vấn**: Kiểm tra cơ sở lý thuyết động học và tiêu chuẩn ngành giao thông.

#### Câu trả lời mẫu mực:
> *"Kính thưa Thầy/Cô, các tham số này hoàn toàn không phải là giả định cảm tính mà được xác lập dựa trên cơ sở vật lý và quy chuẩn kỹ thuật giao thông:
> 
> 1. **Về độ phân giải ngang `--lateral-resolution 0.8m`**:
>    - Chiều rộng một làn xe tiêu chuẩn đô thị theo TCVN 4054:2005 là $3,2\text{m}$.
>    - Khi đặt bước phân giải ngang $\Delta y = 0,8\text{m}$, một làn xe vật lý được chia thành đúng $4$ dải làn phụ ($3,2 / 0,8 = 4$).
>    - Một xe máy có chiều rộng thiết kế $0,8\text{m}$ (kèm khoảng cách an toàn ngang `minGapLat = 0.5m`) sẽ chiếm trọn 1 dải làn phụ. Một ô tô con có chiều rộng $1,8\text{m}$ sẽ chiếm 2 đến 3 dải làn phụ và bắt buộc phải nằm giữa làn (`latAlignment = "center"`).
>    - Cấu hình này cho phép đúng 2 đến 3 xe máy dừng song song hoặc vượt nhau trên cùng một làn, phản ánh chính xác 100% hình thái dừng chờ tại ngã tư Việt Nam.
> 
> 2. **Về trọng số quy đổi xe máy $PCU_{moto} = 0,25$**:
>    - **Căn cứ diện tích tĩnh**: Kích thước hình học xe máy trong đồ án là $1,9\text{m} \times 0,8\text{m} = 1,52\text{ m}^2$, trong khi ô tô con là $4,5\text{m} \times 1,8\text{m} = 8,1\text{ m}^2$. Tỷ lệ diện tích chiếm dụng là $1,52 / 8,1 \approx 0,188$.
>    - **Căn cứ giãn cách thời gian xả hàng đợi (Saturation Headway)**: Tại vạch dừng đèn xanh, khoảng cách thời gian giữa 2 xe máy thoát qua ngã tư trung bình là $0,5\text{s} - 0,6\text{s}$, trong khi ô tô con cần từ $2,0\text{s} - 2,2\text{s}$. Tỷ số thời gian chiếm dụng dòng thoát là $0,55 / 2,1 \approx 0,26$.
>    - Theo Tiêu chuẩn Thiết kế Đường đô thị Việt Nam và các tài liệu chuyên khảo về Dòng giao thông xe máy Châu Á (như nghiên cứu của Minh et al.), hệ số PCU cho xe máy dao động từ $0,20$ đến $0,30$. Do đó, em chọn $0,25$ làm giá trị đại diện chuẩn mực."*

---

### Câu 4: Trong điều kiện xe máy len lỏi 70%, SUMO xử lý hiện tượng va chạm (Collisions) như thế nào? Và tại sao thời gian đèn vàng lại được cố định là 3,0 giây?
* **Mức độ quan trọng**: Cao (An toàn vận hành mô phỏng).
* **Mục đích chất vấn**: Đảm bảo mô hình không bị lỗi ăn gian (cheat) do xe đâm nhau hoặc dịch chuyển tức thời.

#### Câu trả lời mẫu mực:
> *"Dạ thưa Thầy/Cô:
> 
> 1. **Về việc kiểm soát va chạm và kẹt xe trong SUMO**:
>    - Trong file `net/mixed_vehicles.add.xml`, em đã cấu hình chặt chẽ mô hình bám đuôi vi mô Krauss kết hợp mô hình chuyển làn phụ Sublane Model với các ràng buộc cứng:
>      + `minGap = 0.5m` (khoảng cách an toàn dọc tối thiểu).
>      + `minGapLat = 0.5m` (khoảng cách an toàn ngang tối thiểu khi đi song song).
>      + Gia tốc phanh khẩn cấp `emergencyDecel = 6.0 m/s^2`.
>    - Nhờ đó, trong toàn bộ **100 lượt mô phỏng độc lập** ($100.000$ giây mô phỏng), hệ thống ghi nhận **chính xác 0 vụ va chạm (collisions = 0)** và **0 trường hợp phương tiện bị dịch chuyển cưỡng bức (teleports = 0)**. Đây là minh chứng kỹ thuật cho thấy mô hình hoàn toàn tuân thủ các quy luật động học.
> 
> 2. **Về thời gian đèn vàng 3,0 giây**:
>    - Thời gian đèn vàng được tính toán khoa học theo công thức khoảng dọn sạch an toàn của Viện Kỹ sư Giao thông Hoa Kỳ (ITE - Institute of Transportation Engineers):
>      $$Y = t_r + \frac{v}{2(a + G \cdot g)}$$
>    - Với vận tốc thiết kế ngã tư $v = 50\text{ km/h} \approx 13,89\text{ m/s}$, thời gian phản xạ của tài xế $t_r = 1,0\text{s}$, gia tốc hãm phanh êm thuận $a = 3,5\text{ m/s}^2$, và độ dốc mặt đường $G = 0\%$:
>      $$Y = 1,0 + \frac{13,89}{2 \times 3,5} = 1,0 + 1,98 = 2,98\text{ giây} \approx \mathbf{3,0\text{ giây}}.$$
>    - Khoảng thời gian này triệt tiêu hoàn toàn vùng tiến thoái lưỡng nan (Dilemma Zone), đảm bảo phương tiện khi thấy đèn vàng hoặc là dừng lại an toàn trước vạch dừng, hoặc là dọn sạch khỏi tâm ngã tư trước khi pha xanh hướng vuông góc được kích hoạt."*

---

## 4. GÓC NHÌN 3: PHẢN BIỆN 2 — CHUYÊN GIA TRÍ TUỆ NHÂN TẠO & DEEP REINFORCEMENT LEARNING

### Câu 5: Thiết kế hàm phần thưởng (Reward Shaping) của thuật toán: Tại sao lại chọn trọng số $0,1$ cho thời gian chờ ($r_t = -[\sum q_l + 0,1 \bar{w}]$)? Có xảy ra hiện tượng "Reward Hacking" không?
* **Mức độ quan trọng**: Cực kỳ quan trọng (Lõi kỹ thuật DRL).
* **Mục đích chất vấn**: Đánh giá sự hiểu biết về cân bằng thứ nguyên và hội tụ gradient trong RL.

#### Câu trả lời mẫu mực:
> *"Kính thưa Thầy/Cô,
> 
> Trong Đồ án 2, hàm phần thưởng được định nghĩa tại Công thức 3.3:
> $$r_t = - \left( \sum_{l \in In} q_l + 0,1 \times \frac{\sum_{l \in In} w_l}{|In|} \right)$$
> 
> 1. **Cơ sở lựa chọn trọng số $0,1$ (Cân bằng thứ nguyên gradient)**:
>    - Biến độ dài hàng đợi $\sum q_l$ dao động trong khoảng từ $0$ đến khoảng $40$ xe.
>    - Trong khi đó, biến thời gian chờ tích lũy trung bình $\bar{w}$ có thể tăng tích lũy rất nhanh lên tới $100\text{s} - 300\text{s}$ nếu một hướng bị giữ đèn đỏ lâu.
>    - Nếu không có hệ số co tỉ lệ $0,1$, thành phần thời gian chờ sẽ lấn át hoàn toàn độ dài hàng đợi (chênh lệch bậc độ lớn gấp 10 lần), làm mất ổn định gradient của mạng nơ-ron. Trọng số $0,1$ đưa giá trị đóng góp của $\bar{w}$ về cùng thang đo (khoảng $0 - 30$), giúp mạng học đồng thời cả hai mục tiêu: giải phóng hàng đợi trước mắt và chống bỏ đói (starvation) các làn vắng xe.
> 
> 2. **Cơ chế chống hiện tượng "Reward Hacking" (Gian lận phần thưởng)**:
>    - Hiện tượng phổ biến nhất trong Traffic Signal RL là tác tử tìm cách đổi pha liên tục (flickering) để reset đồng hồ tính thời gian chờ.
>    - Đồ án đã loại trừ triệt để lỗ hổng này thông qua 2 cơ chế vật lý trong môi trường Gymnasium (`SumoIntersectionEnv`):
>      + Ràng buộc thời gian xanh tối thiểu $t_{\text{min\_green}} = 5\text{s}$ (đối với DQN) và $10\text{s}$ (đối với Max-Pressure).
>      + Phạt trễ thời gian vàng $3\text{s}$: Mỗi lần đổi pha, giao lộ mất 3 giây dọn sạch không có xe nào được xả, khiến hàng đợi $q_l$ tích tụ thêm và làm giảm tổng phần thưởng tức thời. Nhờ vậy, tác tử bắt buộc phải học chính sách giữ xanh đủ lâu để xả hết đoàn xe."*

---

### Câu 6: Tại sao Tabular Q-Learning lại thất bại (thậm chí kém hơn Fixed-Time) ở kịch bản tải cao S3 và S4, trong khi DQN lại vượt trội? Vai trò của Replay Buffer và Target Network là gì?
* **Mức độ quan trọng**: Rất cao (So sánh lý thuyết học máy).
* **Mục đích chất vấn**: Kiểm tra hiểu biết về lời nguyền chiều không gian (Curse of Dimensionality) và tính ổn định của Deep Q-Learning.

#### Câu trả lời mẫu mực:
> *"Dạ thưa Thầy/Cô, nguyên nhân Tabular Q-Learning bị giảm hiệu năng ở kịch bản tải cao S3 ($34,3\text{s}$ vs Fixed-Time $29,0\text{s}$) và S4 nằm ở **sự sụp đổ không gian trạng thái do rời rạc hóa thô**:
> 
> 1. **Hiện tượng bão hòa bảng Q-table**:
>    - Tabular Q-Learning chia hàng đợi mỗi nhánh thành 3 mức: Thấp ($\le 5$), Trung bình ($6-15$), Cao ($>15$).
>    - Ở kịch bản cao điểm S3 ($2.450$ xe/h), hầu hết các nhánh vào đều nhanh chóng vượt quá $15$ xe. Toàn bộ các trạng thái thực tế khác nhau (nhánh Bắc 16 xe hay 40 xe) đều bị gom chung vào một trạng thái duy nhất là $(2, 2, 2, 2, \text{pha})$.
>    - Bảng Q-table hoàn toàn bị 'mù' trước độ lệch tải chi tiết, dẫn đến việc đưa ra các hành động luân chuyển pha ngẫu nhiên, không kịp giải tỏa các nhánh đang bị nghẽn nghiêm trọng. Ngoài ra, Q-learning còn chịu ảnh hưởng của hiện tượng ước lượng vượt mức (Maximization Bias).
> 
> 2. **Sức mạnh vượt trội của DQN**:
>    - DQN tiếp nhận **vector liên tục 30 chiều**, bao gồm chính xác mật độ chiếm dụng (occupancy) và tỷ lệ xe máy tức thời của từng làn xe riêng biệt.
>    - **Experience Replay Buffer (20.000 bước, batch 64)**: Phá vỡ tính tương quan chuỗi thời gian (temporal correlation) giữa các frame liên tiếp của SUMO, giúp dữ liệu huấn luyện độc lập và phân phối đồng đều (i.i.d).
>    - **Target Network ($\theta^-$ cập nhật chậm mỗi 500 bước)**: Cố định mục tiêu học $y_i = r + \gamma \max Q(s', a'; \theta^-)$, triệt tiêu hiện tượng đuổi theo mục tiêu di động (moving target problem).
>    - **Smooth L1 Loss (Huber Loss)**: Giúp hàm mất mát không bị bùng nổ gradient khi có xung kích giao thông đột biến. Nhờ đó, DQN đạt $10,1\text{s}$ thời gian chờ tại S3, hạ gục cả Fixed-Time lẫn Q-Learning."*

---

## 5. GÓC NHÌN 4: PHẢN BIỆN 3 — CHUYÊN GIA VẬN TRÙ HỌC & THỐNG KÊ ỨNG DỤNG

### Câu 7: Tại sao lại chọn quy mô 100 simulations với 5 random seeds? 5 seeds có đủ kích thước mẫu (Sample Size) để khẳng định kết luận khoa học không?
* **Mức độ quan trọng**: Cao (Phương pháp luận thực nghiệm).
* **Mục đích chất vấn**: Kiểm tra tính vững chắc của thiết kế thực nghiệm và phân tích phương sai.

#### Câu trả lời mẫu mực:
> *"Kính thưa Thầy/Cô,
> 
> Trong mô phỏng vi mô giao thông SUMO, tính ngẫu nhiên bắt nguồn từ bộ sinh số giả ngẫu nhiên Mersenne Twister, chi phối thời điểm xuất hiện của từng phương tiện (Poisson process) và hành vi chọn khe hở len lỏi.
> 
> 1. **Bản chất của một lượt chạy mô phỏng vi mô (Micro-run)**:
>    - Mỗi lượt chạy mô phỏng kéo dài $1.000$ giây, trong đó có từ **$500$ đến $2.500$ phương tiện cá thể** tương tác động học liên tục với nhau. Do đó, một điểm dữ liệu của một seed đã là giá trị kỳ vọng gộp của hàng nghìn phép thử vi mô con.
> 2. **Kiểm soát độ biến thiên (Variance Control)**:
>    - Bộ 5 hạt giống ngẫu nhiên ($42, 101, 202, 303, 404$) được cố định thống nhất trên toàn bộ 4 thuật toán và 5 kịch bản.
>    - Quan sát Bảng số liệu Chương 4, sai số chuẩn của giá trị trung bình (SEM) của thuật toán DQN qua 5 seeds là cực kỳ nhỏ: tại S3 là $10,1 \pm 0,5\text{s}$ (độ lệch chuẩn chỉ $0,5\text{s}$, hệ số biến thiên $CV = 4,9\%$).
> 3. **Phân tích công suất thống kê (Statistical Power)**:
>    - Với kích thước hiệu ứng cực lớn ghi nhận được giữa DQN và Fixed-Time (Cohen's $d = -52,63$), mức công suất thống kê đạt $(1 - \beta) > 0,9999$ ngay cả với $N = 5$. Kết hợp tổng ma trận $4 \times 5 \times 5 = 100$ runs, mẫu thực nghiệm hoàn toàn đáp ứng độ tin cậy chuẩn mực của các công bố khoa học quốc tế."*

---

### Câu 8: Hãy giải thích ý nghĩa khoa học của kiểm định One-way ANOVA ($F > 21.6$) và Welch's t-test ($t = -83.21$). Tại sao dùng Welch's t-test thay vì Student's t-test truyền thống?
* **Mức độ quan trọng**: Cực kỳ quan trọng (Kiểm định giả thuyết).
* **Mục đích chất vấn**: Đánh giá kiến thức nền tảng về xác suất thống kê của sinh viên Toán - Tin.

#### Câu trả lời mẫu mực:
> *"Dạ thưa Thầy/Cô, để chứng minh kết quả không phải do may rủi ngẫu nhiên, đề tài đã thực hiện quy trình kiểm định 2 bước nghiêm ngặt:
> 
> 1. **Kiểm định Phân tích phương sai một yếu tố (One-way ANOVA)**:
>    - Giả thuyết vô hiệu $H_0$: 'Không có sự khác biệt về thời gian chờ trung bình giữa 4 thuật toán'.
>    - Kết quả từ file `statistical_tests.json`: Giá trị kiểm định $F$ dao động từ $21,67$ (kịch bản S4) lên tới $351,31$ (kịch bản S1), với **$p\text{-value} < 10^{-5}$ đến $10^{-15}$** trên toàn bộ 5 kịch bản.
>    - Vì $p \ll 0,001$, ta **bác bỏ hoàn toàn giả thuyết $H_0$**; khẳng định hiệu năng giữa các nhóm thuật toán có sự khác biệt bản chất.
> 
> 2. **Kiểm định Welch's t-test (DQN vs Fixed-Time)**:
>    - **Lý do dùng Welch's t-test thay vì Student's t-test**: Kiểm định phương sai đồng nhất Levene cho thấy các nhóm thuật toán có phương sai không bằng nhau (Heteroscedasticity) — ví dụ ở S3, độ lệch chuẩn Fixed-Time là $0,2$ trong khi DQN là $0,5$ và Q-learning là $7,8$. Student's t-test giả định phương sai bằng nhau sẽ bị sai lệch. Welch's t-test sử dụng hiệu chỉnh bậc tự do Satterthwaite, cho kết quả vững chắc.
>    - **Chỉ số Cohen's $d = -52,63$**: Trong thống kê học, Cohen's $|d| > 0,8$ đã được xếp vào loại 'hiệu ứng lớn' (Large effect size). Giá trị $d = -52,63$ cùng $t = -83,21$ ($p = 5,84 \times 10^{-9}$) chứng minh sự vượt trội của DQN là áp đảo tuyệt đối về mặt toán học."*

---

### Câu 9: Hãy phân tích bản chất của sự đánh đổi Pareto giữa Thông lượng (Throughput) và Phát thải $\text{CO}_2$ qua Hình 4?
* **Mức độ quan trọng**: Cao (Tối ưu hóa đa mục tiêu).
* **Mục đích chất vấn**: Kiểm tra khả năng biện luận kết quả từ đồ thị trực quan.

#### Câu trả lời mẫu mực:
> *"Kính thưa Thầy/Cô,
> 
> Trong tối ưu hóa giao thông truyền thống, người ta thường nghĩ rằng muốn tăng thông lượng (nhiều xe chạy qua hơn) thì phải chấp nhận tổng lượng khí thải tăng theo. Tuy nhiên, **Hình 4 (Biên Pareto)** trong đồ án đã chứng minh một quy luật ngược lại:
> 
> 1. **Cơ chế phát thải vi mô (Mô hình HBEFA trong SUMO)**:
>    - Phương tiện phát thải $\text{CO}_2$ lớn nhất không phải khi chạy đều ở vận tốc kinh tế, mà là trong các chu kỳ **dừng - nổ máy chờ - khởi động lại (stop-and-go waves)** và gia tốc mạnh từ $0$ lên $40\text{ km/h}$.
>    - Thuật toán Fixed-Time và Q-Learning gây ra các hàng đợi dài và hiện tượng nghẽn cục bộ. Xe máy len lỏi phải liên tục phanh gấp rồi vặn ga tăng tốc, khiến tổng lượng phát thải $\text{CO}_2$ tại kịch bản cao điểm vọt lên **$40,6\text{ kg}$** dù thông lượng chỉ đạt $391,7\text{ xe/h}$.
> 2. **Sự thống trị của DQN trên biên Pareto**:
>    - DQN tối ưu hóa thời điểm bật đèn xanh đón đầu các nhóm xe (platooning), triệt tiêu các nhịp dừng xe không cần thiết.
>    - Kết quả: DQN đạt thông lượng cao nhất lịch sử mô phỏng (**$523,4\text{ xe/h}$**), nhưng lượng phát thải $\text{CO}_2$ lại thấp nhất (**$13,8\text{ kg}$**, giảm $66,0\%$).
>    - Điều này chứng minh DQN thiết lập một **biên Pareto mới vượt trội**, đồng thời tối ưu hóa cả hai mục tiêu kinh tế - kỹ thuật và bảo vệ môi trường đô thị."*

---

## 6. GÓC NHÌN 5: DEVIL'S ADVOCATE — PHẢN BIỆN GAI GÓC, SIM-TO-REAL & GIỚI HẠN ĐỀ TÀI

### Câu 10: Khoảng cách Sim-to-Real: SUMO giả định hoàn hảo (TraCI đọc vị trí xe chính xác 100%, trễ 0s). Ngoài ngã tư thực tế camera bị rung lắc, che khuất (Occlusion) và trễ mạng, hệ thống có sập không?
* **Mức độ quan trọng**: Tối đa (Thách thức lớn nhất của đề tài DRL).
* **Mục đích chất vấn**: Đánh giá sự trung thực khoa học và tính cẩn trọng kỹ thuật của sinh viên.

#### Câu trả lời mẫu mực:
> *"Dạ thưa Thầy/Cô, đây là câu hỏi vô cùng xác đáng và cũng là trăn trở lớn nhất của em trong quá trình thực hiện đồ án. Khoảng cách Sim-to-Real là rào cản kinh điển của Học máy trong điều khiển thực tế. Em xin được giải trình theo 3 luận điểm:
> 
> 1. **Về độ nhạy của không gian quan sát 30 chiều**:
>    - DQN của em không yêu cầu tọa độ vi mô tuyệt đối của từng xe. 24 chiều quan sát đầu vào là **số lượng xe tích lũy và mật độ chiếm dụng (occupancy) được chuẩn hóa theo từng làn**. Camera AI hiện nay với thuật toán đếm xe theo vùng đa giác (Polygon ROI counting) hoàn toàn có thể ước lượng các chỉ số này với độ chính xác trên 90%.
> 2. **Giải pháp kháng nhiễu trong tương lai (Domain Randomization)**:
>    - Trong Chương 5, em đã đề xuất hướng mở rộng là tiêm nhiễu Gauss $\mathcal{N}(0, \sigma^2)$ trực tiếp vào vector quan sát trong quá trình huấn luyện SUMO để mô phỏng camera bị che khuất hoặc đếm sót xe máy.
> 3. **Giải pháp dự phòng an toàn tuyệt đối**:
>    - Trong thực tế, nếu camera bị lỗi mạng hoặc khung hình bị gián đoạn, hệ thống điều khiển sẽ kích hoạt chế độ **Max-Pressure dự phòng** (chỉ cần cảm biến áp lực thô) hoặc chuyển mạch cứng về **Webster Fixed-Time**. Do đó, hệ thống thực tế hoàn toàn không có nguy cơ sụp đổ."*

---

### Câu 11: Nghiên cứu chỉ thực hiện trên 1 nút giao đơn lẻ (Isolated Intersection). Liệu giải phóng thật nhanh xe ở ngã tư này có đẩy ùn tắc sang ngã tư tiếp theo không?
* **Mức độ quan trọng**: Cao (Tầm nhìn mạng lưới giao thông).
* **Mục đích chất vấn**: Đánh giá tư duy tối ưu hóa cục bộ (Local) vs toàn cục (Global).

#### Câu trả lời mẫu mực:
> *"Kính thưa Thầy/Cô,
> 
> 1. **Về phạm vi nghiên cứu**: Đề tài được định vị là Đồ án 2 (học phần đồ án chuyên ngành), tập trung giải quyết triệt để bài toán mô hình hóa vi mô dòng xe máy len lỏi 70% tại một nút giao xung đột 4 hướng điển hình.
> 2. **Cơ chế tự điều tiết chống tràn hạ lưu của Max-Pressure**:
>    - Dù là nút giao đơn lẻ, công thức Max-Pressure (Công thức 3.1) không chỉ nhìn vào làn vào mà còn trừ đi áp lực làn thoát: $- \sum_{l' \in Out} w(l') q(l')$.
>    - Nếu ngã tư hạ lưu bị tắc khiến làn thoát bị dồn ứ, áp lực $P_m$ sẽ giảm xuống mức âm. Thuật toán sẽ tự động cắt đèn xanh của hướng đó để ngăn chặn việc dồn thêm xe vào nút thắt cổ chai.
> 3. **Hướng phát triển Multi-Agent RL (MARL)**:
>    - Trong Chương 6, em đã đề xuất lộ trình nâng cấp lên bài toán Điều khiển hành lang đa nút giao (Corridor Coordination) sử dụng thuật toán **MAPPO (Multi-Agent PPO)** hoặc **QMIX**, nơi các tác tử tại từng nút giao chia sẻ trạng thái cục bộ để tạo ra 'làn sóng xanh' (Green Wave) đồng bộ."*

---

### Câu 12: Tại sao mô hình hoàn toàn bỏ qua Người đi bộ (Pedestrians) và làn ưu tiên cho Xe buýt (Transit Signal Priority - TSP)?
* **Mức độ quan trọng**: Trung bình - Cao (Tính toàn diện của mô hình giao thông).
* **Mục đích chất vấn**: Xem sinh viên có nhận thức được các biên giả định của mình không.

#### Câu trả lời mẫu mực:
> *"Dạ thưa Thầy/Cô, đây là một giới hạn mà em đã thẳng thắn thừa nhận trong phần Kết luận và Khuyến nghị của đồ án:
> 
> 1. **Lý do phân lập phạm vi nghiên cứu**:
>    - Mục tiêu trọng tâm hàng đầu của đồ án là kiểm chứng sự tương tác phức tạp giữa hành vi len lỏi phi làn của 70% xe máy và 4 giải thuật điều khiển tín hiệu. Việc tích hợp thêm dòng người đi bộ cắt ngang và pha ưu tiên xe buýt tại giai đoạn này sẽ đưa thêm quá nhiều biến ngoại sinh, làm loãng việc đánh giá hiệu năng thuần túy của các thuật toán lõi.
> 2. **Khả năng mở rộng kiến trúc**:
>    - Môi trường Gymnasium `SumoIntersectionEnv` mà em xây dựng được thiết kế theo cấu trúc module hóa rất cao.
>    - Để bổ sung người đi bộ hoặc xe buýt ưu tiên, ta chỉ cần kích hoạt cơ chế **Mặt nạ hành động (Action Masking)**: Khi nút bấm xin đường của người đi bộ được kích hoạt hoặc cảm biến phát hiện xe buýt trong bán kính 100m, môi trường sẽ tự động áp đặt ràng buộc thời gian xanh cưỡng bức mà không cần phải thay đổi cấu trúc mạng nơ-ron DQN bên trong."*

---

## 7. BẢNG TRA CỨU NHANH SỐ LIỆU THỰC NGHIỆM CỐT LÕI (CHEAT-SHEET)

*Sinh viên nên ghi nhớ các con số in đậm để đối đáp tự tin ngay tức khắc:*

| Chỉ số kỹ thuật | Kịch bản S3 (Cao điểm: 2.450 xe/h) | Kịch bản S4 (Lệch trục 80% Bắc-Nam) | Kịch bản S1 (Thấp: 565 xe/h) |
| :--- | :--- | :--- | :--- |
| **Thời gian chờ (Waiting Time)** | • Fixed-Time: $29,0\text{s}$<br>• Max-Pressure: $14,1\text{s}$ ($-51,4\%$)<br>• **DQN: $10,1\text{s}$ ($-65,3\%$)** | • Fixed-Time: $30,2\text{s}$<br>• Max-Pressure: $12,6\text{s}$<br>• **DQN: $8,3\text{s}$ ($-72,5\%$)** | • Fixed-Time: $28,4\text{s}$<br>• Max-Pressure: $10,5\text{s}$<br>• **DQN: $4,5\text{s}$ ($-84,1\%$)** |
| **Độ trễ hành trình (Trip Delay)** | • Fixed-Time: $39,8\text{s}$<br>• **DQN: $13,1\text{s}$ ($-67,2\%$)** | • Fixed-Time: $39,4\text{s}$<br>• **DQN: $11,9\text{s}$ ($-69,8\%$)** | • Fixed-Time: $41,4\text{s}$<br>• **DQN: $7,2\text{s}$ ($-82,7\%$)** |
| **Độ dài hàng đợi trung bình** | • Fixed-Time: $19,1$ xe (Đỉnh: 40)<br>• **DQN: $6,6$ xe (Đỉnh: 16)** | • Fixed-Time: $17,2$ xe<br>• **DQN: $4,7$ xe** | • Fixed-Time: $4,2$ xe<br>• **DQN: $0,6$ xe** |
| **Thông lượng (Throughput)** | • Fixed-Time: $391,7\text{ xe/h}$<br>• **DQN: $523,4\text{ xe/h}$ ($+33,6\%$)** | • Fixed-Time: $309,6\text{ xe/h}$<br>• **DQN: $431,3\text{ xe/h}$ ($+39,3\%$)** | • Fixed-Time: $65,5\text{ xe/h}$<br>• DQN: $57,6\text{ xe/h}$ |
| **Tổng phát thải $\text{CO}_2$** | • Fixed-Time: $40,6\text{ kg}$<br>• **DQN: $13,8\text{ kg}$ ($-66,0\%$)** | • Fixed-Time: $36,7\text{ kg}$<br>• **DQN: $10,8\text{ kg}$ ($-70,6\%$)** | • Fixed-Time: $8,3\text{ kg}$<br>• **DQN: $2,1\text{ kg}$** |
| **Chỉ số công bằng (Fairness)** | • Fixed-Time: $444,3\text{s}$<br>• **DQN: $36,5\text{s}$** | • Fixed-Time: $3.082,5\text{s}$ (rất xấu)<br>• **DQN: $105,6\text{s}$ ($+96,6\%$ công bằng)** | • Fixed-Time: $807,6\text{s}$<br>• **DQN: $27,5\text{s}$** |
| **Kiểm định Thống kê (DQN vs FT)** | • $t = -83,21, p = 5,84 \times 10^{-9}$<br>• **Cohen's $d = -52,63$** | • $t = -98,14, p < 10^{-9}$<br>• **Cohen's $d = -62,07$** | • $t = -101,80, p < 10^{-10}$<br>• **Cohen's $d = -64,39$** |

---

### LỜI KHUYÊN CUỐI CÙNG DÀNH CHO VŨ NGUYỄN QUỐC ĐẠT
1. Thầy/Cô phản biện hỏi để làm rõ năng lực và tư duy của em, không phải để làm khó. Hãy đón nhận mọi câu hỏi với thái độ cầu thị: *"Em xin cảm ơn câu hỏi rất sâu sắc của Thầy/Cô..."*.
2. Khi trình bày slide, chú trọng giải thích **Hình 3 (Động thái hàng đợi S3)** và **Hình 4 (Biên Pareto)** vì đây là 2 hình ảnh có sức thuyết phục trực quan mạnh mẽ nhất.
3. Luôn bám sát bản sắc của sinh viên **Khoa Toán - Tin**: Nói có sách, mách có chứng, mọi nhận định đều phải neo vào công thức toán học và kiểm định thống kê! Chúc bạn bảo vệ đạt điểm tuyệt đối!
