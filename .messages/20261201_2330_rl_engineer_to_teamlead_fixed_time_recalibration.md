---
date: 2026-12-01 23:30:00
sender: rl_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 2
---

# FixedTimeController Timing Fix & 5x3 PRESET_PHASE_DURATIONS Recalibration

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Sửa lỗi đếm thời gian pha xanh trong `FixedTimeController.act()` khi `SumoIntersectionEnv` thực thi 3s đèn vàng chuyển pha (`step_yellow_time_s = 3.0`), đồng thời xử lý an toàn trường hợp `info` hoặc `step_time` là `None`.
- Hiệu chỉnh lại `PRESET_PHASE_DURATIONS` cho cả 4 tổ hợp (`split` / `symmetric` x `normal` / `peak`) theo lưu lượng thực tế trên từng làn của mạng 5x3 (`EW_LEFT = 65%`, `N2J0_4` / `S2J0_4 = 15%`, `NS_STRAIGHT` 3 làn, `EW_STRAIGHT` 1 làn), giảm backlog cuối kỳ và system wait time.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
- **`controllers/fixed_time.py` (`act()`)**:
  - Trừ `step_yellow_time_s` (fallback `0.0` nếu `info` hoặc key là `None`) khỏi `dt` trước khi cộng vào `self.time_in_phase`.
  - Kiểm tra `info.get("step_time") is not None` để tránh `TypeError` khi `step_time` là `None`.
- **`PRESET_PHASE_DURATIONS` mới**:
  - `split` / `normal`: `{0: 25.0, 1: 35.0, 2: 25.0, 3: 35.0}`
  - `split` / `peak`: `{0: 30.0, 1: 50.0, 2: 30.0, 3: 50.0}`
  - `symmetric` / `normal`: `{0: 30.0, 1: 20.0, 2: 15.0, 3: 50.0}`
  - `symmetric` / `peak`: `{0: 35.0, 1: 20.0, 2: 15.0, 3: 55.0}`

## 3. Sản Phẩm Bàn Giao / Artifacts
- [controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check controllers/fixed_time.py`: `All checks passed!`
- Sanity test (`18s`, `22s`, `33s` non-multiples of 5 with `step_yellow_time_s=3.0` + `None` fallbacks): `SANITY_OK`.
- Kết quả mô phỏng 3,600s (`seed=42`, `use_libsumo=True`) so với baseline cũ:
  - `split + normal`: throughput `5926` (cũ `5635`), pending_end `1114` (cũ `1374`), system_avg_wait_s `384.82s` (cũ `452.81s`), collisions `0`, teleports `0`.
  - `split + peak`: throughput `7373` (cũ `7247`), pending_end `6173` (cũ `6332`), system_avg_wait_s `870.31s` (cũ `888.58s`), collisions `0`, teleports `0`.
  - `symmetric + normal`: throughput `7053` (cũ `6911`), pending_end `228` (cũ `326`), system_avg_wait_s `147.70s` (cũ `176.64s`), collisions `0`, teleports `0`.
  - `symmetric + peak`: throughput `8409` (cũ `8225`), pending_end `5082` (cũ `5219`), system_avg_wait_s `730.36s` (cũ `747.51s`), collisions `0`, teleports `0`.

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- `@traffic_env` đồng bộ `net/build_network.py` và `net/intersection.tll.xml` theo `PRESET_PHASE_DURATIONS` mới (`split_4phase`: `25/35/25/35`, `symmetric_4phase`: `30/20/15/50`).
- `@qa_engineer` đồng bộ assertion preset trong `tests/test_controllers.py` nếu cần.
