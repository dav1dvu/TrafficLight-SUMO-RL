---
date: 2026-12-02 06:03:30
sender: rl_engineer
receiver: teamlead
priority: NORMAL
status: REVIEW_REQUEST
related_phase: Phase 2
---

# Cập Nhật `README.md` Đồng Bộ Cấu Hình `5x3` (`obs_dim=40`)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Cập nhật `README.md` từ mô tả `5x2` cũ sang cấu hình `5x3` hiện hành trên `main` (không chỉnh sửa `controllers/{max_pressure,q_learning,dqn}.py`, `experiments/train_agents.py`, `latex/*`, `tests/*`, `analysis/*`, `results/*`).

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
- **Hình học & Pha đèn `5x3`**:
  - Cập nhật 16 làn vào / 16 làn ra (5 làn N/S, 3 làn E/W), 16 signal links (`0..15`), RTOR `'s'` tại `[0, 5, 8, 13]`.
  - Cập nhật `split_4phase` theo chiều kim đồng hồ (`0=NORTH_ALL -> 1=EAST_ALL -> 2=SOUTH_ALL -> 3=WEST_ALL`, `30/40/30/40s` normal, `45/35/45/35s` peak) và `symmetric_4phase` (`25/20/15/50s` normal, `45/20/15/55s` peak).
- **Đội xe & Sublane SL2015**:
  - Cập nhật `70% xe máy / 25% ô tô con / 5% xe buýt`, tỷ lệ rẽ theo trục (N/S `70/15/15`, E/W `15/20/65`), và SL2015 cho phép 2 xe máy chạy/xếp hàng song song trên 1 làn 3,2m (`width=0.85m`, `minGapLat=0.60m`).
- **Kịch bản & Lệnh thực thi**:
  - Chỉ giữ 2 kịch bản (`normal` 8.000 xe/giờ, `peak` 14.800 xe/giờ); loại bỏ mọi tham chiếu `--scenario dynamic_wave`, `--scenario asym`, và bảng 80 lượt `5x2` cũ.
  - Cập nhật lệnh `experiments/run_benchmark.py --fixed-time-5x3`, `scripts/run_gui.py` hợp lệ (`--algorithm fixed_time`, `--scenario normal|peak`), và bảng kết quả 20 lượt `Fixed-Time 5x3` từ `results/fixed_time_5x3_summary.md`.
- **Trạng thái chuyển đổi thuật toán**:
  - Ghi rõ `FixedTimeController` đã chuyển đổi sang `5x3` (`obs_dim=40`), trong khi `MaxPressureController`, `QLearningController` và `DQNController` vẫn ở `36D` chờ đợt chuyển đổi tiếp theo.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [README.md](file:///C:/DATA/01_Projects/da2/turn-1/README.md)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- Kiểm tra từ khóa cũ (`5x2`, `asym`, `dynamic_wave`, `18 Signal`, `18 links`, `80% xe máy`, `14 làn`, `4 kịch bản`, `80 lượt`) trong `README.md`: `BAD: []` (0 kết quả).
- `git status --short`: chỉ sửa `README.md` trong phạm vi được giao; `controllers/*`, `experiments/*`, `latex/*`, `tests/*`, `analysis/*`, `results/*` không bị `rl_engineer` chạm tới.

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Sẵn sàng để Team Lead nghiệm thu và đóng gói cùng các bản vá của `benchmark_analyst` và `qa_engineer`.
