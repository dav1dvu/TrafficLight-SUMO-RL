---
date: 2026-12-01 21:53:00
sender: teamlead
receiver: all
priority: HIGH
status: IN_PROGRESS
related_phase: Phase 1-4 (5x3 FixedTime Update)
---

# Kickoff: Cập nhật mô phỏng SUMO ngã tư 5x3 & Kiểm chứng FixedTimeController

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Cập nhật mô phỏng ngã tư SUMO sang cấu hình hình học **5x3 chuyên biệt hoàn toàn** (16 làn vào, 16 làn ra, 16 links `0..15`, RTOR `[0, 5, 8, 13]`), hỗ trợ 2 chế độ pha đèn (`split_4phase` và `symmetric_4phase`), phân bố phương tiện `70/25/5`, trục `60/40`, và tỷ lệ rẽ `N/S (70/15/15)` & `E/W (15/20/65)`.
- Giai đoạn hiện tại **CHỈ** cập nhật, chạy và kiểm chứng với `FixedTimeController` qua 4 kịch bản (`split_4phase`/`symmetric_4phase` x `normal`/`peak`), **CHƯA** cập nhật hay chạy `Max-Pressure`, `Q-Learning`, `DQN`, và **CHƯA** gọi `research_writer`.

## 2. Kế Hoạch Gate & Phân Công
- **Gate 1 (`traffic_env`, `workspace: share`)**: Cập nhật `net/`, `scenarios/`, `env/sumo_env.py`, `scripts/run_gui.py`.
- **Gate 2 (`rl_engineer`, `workspace: share`)**: Cập nhật `controllers/fixed_time.py` (`obs_dim=40`, preset cho `split_4phase` vs `symmetric_4phase` và `normal` vs `peak`, lưu ý 65% rẽ trái E/W).
- **Gate 3a (`benchmark_analyst`, `workspace: share`)**: Chạy benchmark `Fixed-Time` 4 kịch bản x 5 seeds `[42, 101, 202, 303, 404]` (`3,600s`, 20 runs) trong `experiments/run_benchmark.py`, xuất CSV riêng và bảng tổng hợp.
- **Gate 3b (`qa_engineer`, `workspace: share`)**: Cập nhật và chạy `pytest`, `ruff check`, xác thực thực thi SUMO/libsumo (16 làn, RTOR `[0,5,8,13]`, tỷ lệ `70/25/5`, `60/40`, `70/15/15`, `15/20/65`, 0 collisions, 0 teleports, determinism).

## 3. Quy Tắc Bắt Buộc
- Mọi thành viên đọc đầy đủ `TEAM_ROSTER.md`, `PROTOCOL.md`, `.agents/GEMINI.md` và các `SKILL.md` trong `C:/Users/Admin/.gemini/skills/` trước khi sửa code.
- Chỉ land/merge code sau khi qua Gate kiểm duyệt.
