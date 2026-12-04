---
date: 2026-11-19 01:15:00
sender: teamlead
receiver: qa_engineer
priority: HIGH
status: IN_PROGRESS
related_phase: Final Release Packaging & Master Documentation Sync
---

# CHỈ ĐẠO CÔNG TÁC: CẬP NHẬT TOÀN DIỆN MASTER README.MD ĐỒNG BỘ HỆ THỐNG MỚI (ASYMMETRIC 4x2 ARCHITECTURE)

Gửi: **`qa_engineer`** (QA & Reproducibility Engineer)  
Đồng gửi (CC): **`research_writer`**, **`benchmark_analyst`**, **`traffic_env`**, **`rl_engineer`**  
Từ: **`teamlead`** (Team Lead & System Architect)  

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)

Hệ thống Đồ án 2 vừa hoàn tất đợt **Tổng điều chỉnh hình học nút giao bất đối xứng** (Đại lộ Bắc - Nam 4×4 và Đường nhánh Đông - Tây 2×2, 16 Signal Links, 8 pha tín hiệu) và đã được Team Lead ký biên bản nghiệm thu toàn bộ tại [.messages/20261119_0105_teamlead_to_all_final_project_approval_and_signoff.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261119_0105_teamlead_to_all_final_project_approval_and_signoff.md).

Tuy nhiên, tài liệu gốc bộ mặt của repository là [README.md](file:///C:/DATA/01_Projects/da2/turn-1/README.md) hiện vẫn đang lưu giữ các thông tin, số liệu benchmark và cấu trúc thư mục của phiên bản đối xứng $3 \times 3$ cũ (14 tests pass thay vì 16, bảng số liệu cũ, thiếu các tài liệu thuyết minh và slide HTML mới, thông tin dung lượng và số trang đồ án 51 trang thay vì 53 trang).

Với vai trò là Kỹ sư Đảm bảo chất lượng & Đóng gói phát hành (QA & Reproducibility Engineer), đồng chí hãy tiếp nhận chỉ đạo kỹ thuật này và thực hiện cập nhật toàn diện file `README.md` để đảm bảo tính nhất quán khoa học 100% trên toàn bộ repository.

---

## 2. Toàn Bộ Global Skills Bắt Buộc Áp Dụng (Mandatory Skills)

Trước khi thực hiện, đồng chí bắt buộc phải quán triệt và tuân thủ tuyệt đối các Global Skills sau:
1. **`ponytail`** ([SKILL.md](file:///C:/Users/Admin/.gemini/skills/ponytail/SKILL.md)): Thực hiện chỉnh sửa chính xác các phần lỗi thời, giữ nguyên cấu trúc mạch lạc sẵn có của file README, không thêm thắt các mục rườm rà không ai yêu cầu.
2. **`full-output-enforcement`** ([SKILL.md](file:///C:/Users/Admin/.gemini/skills/full-output-enforcement/SKILL.md)): Cập nhật toàn bộ nội dung đầy đủ, tuyệt đối không dùng placeholder (`...`, `TODO`, `tương tự như trên`), ghi rõ toàn bộ bảng số liệu và đường dẫn liên kết.
3. **`coding-standards`** ([SKILL.md](file:///C:/Users/Admin/.gemini/skills/coding-standards/SKILL.md)): Định dạng Markdown chuẩn GitHub Flavored Markdown (GFM), đặt tên liên kết rõ nghĩa, bảng biểu ngay ngắn.
4. **`verification-loop`** ([SKILL.md](file:///C:/Users/Admin/.gemini/skills/verification-loop/SKILL.md)): Kiểm tra tính toàn vẹn của mọi đường dẫn `file:///`, kiểm tra render Mermaid, kiểm tra độ chính xác của số liệu đối soát với `results/summary_table.md`.
5. **`agent-self-evaluation`** ([SKILL.md](file:///C:/Users/Admin/.gemini/skills/agent-self-evaluation/SKILL.md)): Tự đánh giá mức độ chính xác của nội dung cập nhật trước khi phát tin nhắn bàn giao `REVIEW_REQUEST`.

---

## 3. Danh Mục Chi Tiết 8 Hạng Mục Cần Cập Nhật Trong README.md

### Hạng mục 1: Cập nhật Badges đầu trang
* **Vị trí**: Dòng 3 - 9.
* **Nội dung điều chỉnh**:
  - Cập nhật Badge Tests: Thay `Tests-14 Passed (100%)` thành `Tests-16 Passed (100%)`.
  - Giữ nguyên các badge Python, SUMO, PyTorch, Gymnasium, Reproducibility.

### Hạng mục 2: Tóm Tắt Đề Tài & Đặc Tả Nút Giao Bất Đối Xứng (Mục 1 & Mục 2)
* **Vị trí**: Dòng 24 - 38.
* **Nội dung điều chỉnh**:
  - Mô tả rõ hình học mạng lưới mới: **Nút giao bất đối xứng gồm Trục chính Bắc - Nam (4 làn vào / 4 làn ra mỗi hướng, 16 sublanes ảo)** và **Trục phụ Đông - Tây (2 làn vào / 2 làn ra mỗi hướng, 8 sublanes ảo)**.
  - Nêu rõ cấu hình tín hiệu mới: **16 Signal Links, 8 trạng thái pha tín hiệu (4 pha xanh độc lập + 4 pha vàng 3s bảo vệ)**, chu kỳ đèn Webster tối ưu $C = 112\text{s}$.
  - Giữ vững đặc thù Mixed Traffic: 70% xe máy (`latAlignment="arbitrary"`, $0.25\text{ PCU}$) len lỏi cùng 30% ô tô ($1.0\text{ PCU}$).

### Hạng mục 3: Sơ Đồ Kiến Trúc Hệ Thống (Mermaid Diagram)
* **Vị trí**: Dòng 40 - 75.
* **Nội dung điều chỉnh**:
  - Cập nhật node mạng lưới SUMO: `Mạng Lưới Ngã Tư Bất Đối Xứng 4x2 (Bắc-Nam 4 làn, Đông-Tây 2 làn)`.
  - Cập nhật thông số pha đèn: `8 Pha Đèn (4 Pha Xanh Độc Lập + 4 Pha Vàng Bảo Vệ)`.
  - Cập nhật số chiều vector quan sát: `Observation Space 30 chiều` và `Action Space 4`.

### Hạng mục 4: Cập nhật Bước 3 Hướng Dẫn Thực Nghiệm (Testing Pipeline)
* **Vị trí**: Dòng 121 - 125.
* **Nội dung điều chỉnh**:
  - Cập nhật mô tả: `Chạy 16 unit tests & integration tests xác thực logic môi trường TraCI, chuyển đổi pha đèn 8 trạng thái, kiểm soát va chạm/deadlock và 4 bộ điều khiển (16/16 Passed trong ~12s)`.
* **Vị trí**: Dòng 151 - 160 (Bước 8 Biên dịch LaTeX):
  - Cập nhật thông tin luận văn: `latex/DoAn.pdf (53 trang, 2.14 MB, 17 tài liệu tham khảo IEEE)`.

### Hạng mục 5: Cập nhật Bảng Số Liệu Kết Quả Thực Nghiệm Đối Chứng (Benchmark Summary Table)
* **Vị trí**: Dòng 225 - 251.
* **Nội dung điều chỉnh**:
  - Thay thế toàn bộ bảng số liệu cũ bằng số liệu chính xác từ [results/summary_table.md](file:///C:/DATA/01_Projects/da2/turn-1/results/summary_table.md) (100 lượt mô phỏng, 5 seeds: 42, 101, 202, 303, 404):
    - **S1 (Low Flow - 565 veh/h)**: FT (29.7±0.3s), MP (9.4±1.3s), QL (15.8±1.0s), DQN (**4.6±0.3s**).
    - **S2 (Medium Flow - 1,394 veh/h)**: FT (26.6±0.0s), MP (11.9±0.4s), QL (18.0±3.9s), DQN (**5.7±0.2s**).
    - **S3 (Peak Congested - 2,450 veh/h)**: FT (25.9±0.3s), MP (14.1±0.6s), QL (33.7±2.2s), DQN (**10.0±0.5s**).
    - **S4 (Asymmetric - 80% N-S)**: FT (27.1±0.2s), MP (12.1±0.7s), QL (26.2±8.8s), DQN (**7.6±0.5s**).
    - **S5 (Wave Burst - 3,000 veh/h)**: FT (29.1±0.2s), MP (14.3±0.9s), QL (27.1±1.4s), DQN (**10.7±0.5s**).
  - Cập nhật các chỉ số phát thải $\text{CO}_2$, độ dài hàng đợi, thông lượng và Fairness Index theo đúng file summary.
  - Cập nhật phân tích định lượng (Key Insights): Khẳng định hiệu năng cắt giảm thời gian chờ của DQN đạt **61.5% đến 84.6%**, khả năng giải tỏa trục chính Bắc - Nam vượt trội, ý nghĩa thống kê ANOVA ($F > 24.8, p < 0.001$) và Paired t-test ($p < 10^{-6}$).

### Hạng mục 6: Đồng Bộ Cây Thư Mục Dự Án (Project Structure Tree)
* **Vị trí**: Dòng 263 - 352.
* **Nội dung điều chỉnh**:
  - Bổ sung các tệp và thư mục mới phát sinh:
    - `plan/master_asymmetric_redesign_plan.md`: Kế hoạch tổng điều chỉnh bất đối xứng.
    - `plan/anti_slop_quality_gate_report.md`: Báo cáo thẩm định chất lượng văn bản chống AI Slop (14/14 files pass).
    - `docs/oral_presentation_speech.md`: Bài thuyết minh bảo vệ đồ án (18 slides, 16:30).
    - `docs/presentation_slides.html`: Slide tương tác HTML 16:9 với đồng hồ đếm ngược 15 phút.
    - `scripts/quality_gate_eval.py`: Công cụ tự động quét Perplexity và Buzzwords.
    - `results/statistical_test_report.md`: Báo cáo chi tiết kiểm định thống kê ANOVA & t-test.
    - `results/figures/`: Bổ sung danh sách đủ 9 biểu đồ (`fig1` đến `fig9`).
    - Cập nhật số trang `latex/DoAn.pdf` thành **53 trang (2.14 MB)**.

### Hạng mục 7: Cập Nhật Mục Tài Liệu Bảo Vệ & Báo Cáo Nghiệm Thu
* **Vị trí**: Dòng 354 - 367.
* **Nội dung điều chỉnh**:
  - Khai báo đầy đủ bộ 3 tài liệu bảo vệ:
    1. Luận văn tốt nghiệp: `latex/DoAn.pdf` (53 trang, 2.14 MB, chuẩn format BKHN).
    2. Slide bảo vệ trực quan: `docs/presentation_slides.html` (Interactive HTML) và `docs/presentation_slides.md` (Marp Markdown).
    3. Kịch bản thuyết trình: `docs/oral_presentation_speech.md` (16 phút 30 giây).
  - Cập nhật liên kết nghiệm thu: Trỏ trực tiếp tới biên bản nghiệm thu mới nhất [.messages/20261119_0105_teamlead_to_all_final_project_approval_and_signoff.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261119_0105_teamlead_to_all_final_project_approval_and_signoff.md).

### Hạng mục 8: Rà Soát Tính Nhất Quán & Kiểm Tra Đường Dẫn (Verification)
* Kiểm tra toàn bộ markdown links trong `README.md` đảm bảo không có link chết hoặc trỏ sai đường dẫn.
* Đảm bảo không làm mất hoặc thay đổi các cấu hình hữu ích sẵn có (hướng dẫn phím tắt SUMO-GUI, lệnh chạy 1-click, quy ước màu xe máy xanh/ô tô đỏ).

---

## 4. Bằng Chứng Nghiệm Thu Cần Bàn Giao (Deliverables & Exit Criteria)

Khi hoàn thành, `qa_engineer` gửi tin nhắn phản hồi `.messages/20261119_XXXX_qa_engineer_to_teamlead_readme_update_delivery.md` với các bằng chứng:
1. `git diff README.md`: Chứng minh các điểm sửa đổi chính xác, không thừa thãi.
2. Kiểm tra hiển thị định dạng và liên kết file: Xác nhận không có broken link.
3. Tuyên bố tuân thủ `agent-self-evaluation`: Đạt điểm tuyệt đối về tính chính xác và đầy đủ.

Yêu cầu đồng chí khẩn trương triển khai!
