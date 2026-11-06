---
date: 2026-11-07 06:00:00
sender: research_writer
receiver: teamlead
priority: NORMAL
status: COMPLETED
related_phase: Phase 6
---

# Báo Cáo Hoàn Tất: Sổ Tay Phản Biện Bảo Vệ Đồ Án 2 & Bộ Slide Trình Chiếu HTML Standalone

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Thực hiện yêu cầu của Team Lead và Hội đồng Chấm Đồ án nhằm chuẩn bị toàn diện cho sinh viên **Vũ Nguyễn Quốc Đạt** (MSSV: **20237425**, Khóa **K68**, Ngành **Hệ thống thông tin quản lý**, **Khoa Toán - Tin**, Trường Đại học Bách khoa Hà Nội; GVHD: **TS. Đặng Hữu Tú**) bước vào buổi bảo vệ **Đồ án 2** đạt kết quả xuất sắc nhất.
- Hoàn thiện 2 ấn phẩm cốt lõi:
  1. `docs/defense_qa_guide.md`: Sổ tay phản biện thực chiến mô phỏng 5 góc nhìn phản biện chuyên môn của Hội đồng với 12 câu hỏi kinh điển và lời giải mẫu mực neo trực tiếp vào số liệu thực nghiệm.
  2. `docs/presentation_slides.html`: Bộ slide trình chiếu HTML độc lập (standalone), hỗ trợ thuyết trình offline mượt mà không cần kết nối mạng.

---

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)

### 2.1. Sổ tay phản biện thực chiến (`docs/defense_qa_guide.md`)
Tài liệu được xây dựng theo tiêu chuẩn học thuật của `academic-paper-reviewer`, chia thành 5 góc nhìn phản biện không chồng chéo:
1. **Chủ tịch Hội đồng (Hội đồng trưởng)**:
   - *Câu 1*: Tính mới (Novelty) và đóng góp khoa học cốt lõi so với hàng trăm bài báo về Traffic Signal Control hiện nay (nhấn mạnh Sublane Model SL2015 và PCU-weighted Max-Pressure cho 70% xe máy).
   - *Câu 2*: Lộ trình và kiến trúc 3 tầng (Edge Camera AI $\to$ Controller IPC $\to$ NTCIP/PLC cabinet) để triển khai thực tế tại các nút giao ở Hà Nội / TP.HCM.
2. **Phản biện 1 (Chuyên gia Mô phỏng SUMO & Kỹ thuật Giao thông)**:
   - *Câu 3*: Cơ sở khoa học của `--lateral-resolution 0.8` (chia làn 3,2m thành 4 dải phụ) và trọng số $PCU_{moto} = 0,25$ (dựa trên diện tích chiếm dụng tĩnh $1,52\text{ m}^2$ vs $8,1\text{ m}^2$ và giãn cách xả dòng $0,55\text{s}$ vs $2,1\text{s}$ theo TCVN 4054).
   - *Câu 4*: Kiểm soát va chạm (collisions = 0, teleports = 0 qua 100 runs) và cơ sở toán học của pha vàng $3,0\text{s}$ theo công thức khoảng dọn sạch ITE.
3. **Phản biện 2 (Chuyên gia Trí tuệ Nhân tạo & Deep RL)**:
   - *Câu 5*: Thiết kế hàm phần thưởng $r_t = -[\sum q_l + 0,1 \bar{w}]$, cân bằng thứ nguyên gradient và cơ chế chống Reward Hacking bằng phạt trễ pha vàng.
   - *Câu 6*: Giải thích nguyên nhân Tabular Q-Learning sụp đổ ở tải cao do bão hòa không gian rời rạc $(2, 2, 2, 2, p)$, và vai trò của 30-D state, Replay Buffer ($20.000$), Target Network ($500$), Smooth L1 Loss trong DQN.
4. **Phản biện 3 (Chuyên gia Vận trù học & Thống kê Ứng dụng)**:
   - *Câu 7*: Cơ sở thống kê của ma trận 100 simulations với 5 seeds độc lập, phân tích công suất thống kê ($1 - \beta > 0,9999$).
   - *Câu 8*: Ý nghĩa kiểm định One-way ANOVA ($F > 21,6, p < 10^{-15}$) và Welch's t-test ($t = -83,21, p < 10^{-8}$, Cohen's $d = -52,63$), lý giải việc áp dụng Welch's t-test do phương sai không đồng nhất (Heteroscedasticity).
   - *Câu 9*: Bản chất đánh đổi Pareto giữa Thông lượng và Phát thải $\text{CO}_2$ dựa trên mô hình HBEFA vi mô.
5. **Devil's Advocate (Phản biện gai góc)**:
   - *Câu 10*: Khoảng cách Sim-to-Real khi camera AI thực tế bị rung lắc/che khuất và giải pháp Domain Randomization kèm bộ watchdog an toàn.
   - *Câu 11*: Giới hạn của nút giao đơn lẻ (Isolated Intersection) và cơ chế tự điều tiết chống tràn hạ lưu của Max-Pressure, định hướng mở rộng MARL.
   - *Câu 12*: Giới hạn khi chưa xét đến người đi bộ và xe buýt ưu tiên, giải pháp Action Masking trong module Gymnasium `SumoIntersectionEnv`.

### 2.2. Bộ slide trình chiếu HTML độc lập (`docs/presentation_slides.html`)
- **Kiến trúc standalone 100% offline**: Không tải bất kỳ tài nguyên từ internet (không phụ thuộc CDN cdnjs/jsdelivr/unpkg).
- **Giao diện hiện đại**: Tone màu Navy - Slate - Royal Blue đậm chất Bách khoa, font hệ thống mượt mà, layout thẻ card responsive.
- **Tính năng trình chiếu tương tác**:
  - Hỗ trợ phím mũi tên Trái / Phải, Phím Cách (Spacebar), PageUp/PageDown, Home/End.
  - Hỗ trợ cảm ứng vuốt (Swipe touch) trên máy tính bảng/màn hình cảm ứng.
  - Nút chuyển slide, thanh tiến trình (Progress bar) tự động tính %, menu thả chọn nhanh 18 slide, chế độ Toàn màn hình (Fullscreen toggle với phím `F`).
  - Tích hợp đường dẫn ảnh trực tiếp từ `latex/Hinhve/` và bảng số liệu chuẩn hóa.

---

## 3. Sản Phẩm Bàn Giao / Artifacts
- [docs/defense_qa_guide.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/defense_qa_guide.md): Sổ tay phản biện thực chiến 12 câu hỏi bảo vệ đồ án.
- [docs/presentation_slides.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.html): Bộ slide thuyết trình HTML offline độc lập 18 slide.
- [docs/presentation_slides.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.md): Bản Markdown gốc định dạng Marp.

---

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
1. **Kiểm tra tệp tin sinh ra**:
   - `docs/presentation_slides.html`: Kích thước 55.178 bytes, kiểm tra mã nguồn HTML đầy đủ 18 slide, cú pháp JS vanilla không lỗi.
   - `docs/defense_qa_guide.md`: Kích thước 35.004 bytes, gồm 7 chương mục, 12 câu hỏi và bảng Cheat-Sheet số liệu đối chứng.
2. **Kiểm tra thông tin định danh sinh viên và hội đồng**:
   - Sinh viên: **Vũ Nguyễn Quốc Đạt**
   - MSSV: **20237425**
   - Khóa & Lớp: **K68 — Hệ thống thông tin quản lý**
   - Khoa: **Toán - Tin** (chính xác, không thuộc Trường/Viện nào)
   - Giảng viên hướng dẫn: **TS. Đặng Hữu Tú**
   - Tên học phần: **Đồ án 2**
3. **Độ chính xác dữ liệu khoa học**:
   - Toàn bộ trích dẫn số liệu (ANOVA $F$, Welch's $t$, Cohen's $d$, Waiting Time, Delay, CO2, Throughput, Fairness) đều khớp 100% với `results/summary_table.md`, `results/statistical_tests.json` và luận văn 51 trang `latex/DoAn.pdf`.

Kính trình Team Lead nghiệm thu!
