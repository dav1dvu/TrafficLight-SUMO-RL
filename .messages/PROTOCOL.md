# GIAO THỨC LIÊN LẠC & LÀM VIỆC CỦA TEAM (.messages PROTOCOL)

## 1. Nguyên Tắc Cốt Lõi
- **Mọi trao đổi nội bộ đều ghi nhận bằng file Markdown trong folder `.messages/`**. Không trao đổi ngầm ngoài hệ thống file để đảm bảo tính minh bạch, khả năng truy vết và kiểm soát tiến độ.
- **Vai trò Team Lead**: Điều phối, phân bổ task, duyệt thiết kế (Review Gatekeeper), và tích hợp hệ thống.
- **Tiêu chí tối thượng**: Hiệu quả kỹ thuật, tính tái lập (Reproducibility) và độ chính xác khoa học của mô phỏng SUMO.

---

## 2. Quy Chuẩn Đặt Tên File Tin Nhắn
Mỗi tin nhắn trao đổi được lưu thành 1 file riêng theo định dạng:
```
.messages/[YYYYMMDD_HHMM]_[SENDER]_to_[RECEIVER]_[TOPIC].md
```
*Ví dụ:*
- `20261107_0001_teamlead_to_all_kickoff_and_task_assignment.md`
- `20261107_0100_traffic_env_to_teamlead_network_spec_proposal.md`
- `20261107_0130_rl_engineer_to_benchmark_analyst_action_space_sync.md`

Trong đó:
- `SENDER` / `RECEIVER`: `teamlead`, `traffic_env`, `rl_engineer`, `benchmark_analyst`, `qa_engineer`, `research_writer`, hoặc `all`.
- `TOPIC`: Tên ngắn gọn viết thường bằng gạch dưới (`kebab-case` hoặc `snake_case`).

---

## 3. Cấu Trúc Bắt Buộc Của Một Tin Nhắn (Message Template)
Mỗi tin nhắn phải có đầy đủ phần Header metadata và nội dung có cấu trúc:

```markdown
---
date: YYYY-MM-DD HH:MM:SS
sender: [Role]
receiver: [Role / all]
priority: [LOW | NORMAL | HIGH | URGENT]
status: [PROPOSAL | IN_PROGRESS | BLOCKED | REVIEW_REQUEST | APPROVED | COMPLETED]
related_phase: [Phase 1..6]
---

# [Tiêu Đề Ngắn Gọn Vấn Đề / Task]

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Tóm tắt ngắn gọn lý do phát tin nhắn này.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
- Chi tiết phương án, code snippet, thông số thiết lập SUMO hoặc thuật toán.

## 3. Sản Phẩm Bàn Giao / Artifacts
- Đường dẫn file mã nguồn, cấu hình hoặc dữ liệu sinh ra: `[path/to/file](file:///...)`

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- Log chạy lệnh, kết quả test pass, hình ảnh hoặc bảng số liệu minh chứng.

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Câu hỏi cần xin ý kiến hoặc task kế tiếp cho người nhận.
```

---

## 4. Quy Trình Làm Việc & Phê Duyệt (Workflow & Gates)
1. **Phân rã Task (Task Delegation)**:
   - Team Lead phát lệnh qua tin nhắn `teamlead_to_[member]_[task_name]`.
2. **Triển khai & Checkpoint**:
   - Thành viên nhận task, thực hiện theo SKILL global được chỉ định.
   - Nếu gặp blocker kỹ thuật (lỗi TraCI, không hội tụ RL, lỗi sublane SUMO), lập tức gửi tin nhắn `[member]_to_teamlead_blocker_[issue].md` với độ ưu tiên `HIGH` hoặc `URGENT`.
3. **Nghiệm thu (Review Gate)**:
   - Thành viên hoàn thành task sẽ gửi tin nhắn `REVIEW_REQUEST` kèm log kiểm thử.
   - Team Lead và QA Engineer cùng review. Chỉ khi có tin nhắn `APPROVED` từ Team Lead, task mới được chuyển trạng thái `COMPLETED` và mở khóa cho task tiếp theo.
