---
date: 2026-12-02 00:11:00
sender: benchmark_analyst
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 5
---

# FixedTimeController 5x3 Benchmark Re-verification & `run_benchmark_matrix()` Guard Cleanup

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Hoàn tất đánh giá lại `FixedTimeController` trên mạng lưới 5x3 (`obs_dim=40`, `20` làn vào) sau khi `@rl_engineer` hiệu chỉnh `PRESET_PHASE_DURATIONS` / sửa lỗi trừ thời gian đèn vàng trong `act()` và `@traffic_env` đồng bộ `net/build_network.py`, `net/intersection.tll.xml`, `net/intersection.net.xml`, `scripts/run_gui.py`.
- Dọn sạch đoạn code không thể thực thi (unreachable code) sau `raise RuntimeError(...)` trong `run_benchmark_matrix()` tại `experiments/run_benchmark.py` theo chuẩn `coding-standards`.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
- **`run_benchmark_matrix()` Guard (`experiments/run_benchmark.py`)**:
  - Giữ nguyên guard `RuntimeError` khi gọi `run_benchmark_matrix()` (hoặc chạy `python experiments/run_benchmark.py` không có `--fixed-time-5x3`) để ngăn crash do lệch `obs_dim=40` với 3 thuật toán chưa migrate (`Max-Pressure`, `Q-Learning`, `DQN`).
  - Tách phần thân thực thi 80 runs sang helper nội bộ `_execute_benchmark_matrix()` để loại bỏ hoàn toàn unreachable code sau `raise RuntimeError(...)`.
- **Mở rộng báo cáo `results/fixed_time_5x3_summary.md`**:
  - Bổ sung `System Wait (s)` (`system_avg_wait_s`), `Pending End` (`pending_vehicles_end`), và bảng phân rã theo hướng `Wait N (s)`, `Wait S (s)`, `Wait E (s)`, `Wait W (s)`, `Fairness (std, s)` bên cạnh các chỉ số `Wait Time`, `Delay`, `Mean Queue veh/PCU`, `Throughput`, `Completion Rate`, `Collisions`, `Teleports`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- Runner script: [experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py)
- Raw 20-run CSV (20 rows, 0 NaN): [results/fixed_time_5x3_raw.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/fixed_time_5x3_raw.csv)
- Grouped Summary CSV (4 rows, 0 NaN): [results/fixed_time_5x3_summary.csv](file:///C:/DATA/01_Projects/da2/turn-1/results/fixed_time_5x3_summary.csv)
- Markdown Report: [results/fixed_time_5x3_summary.md](file:///C:/DATA/01_Projects/da2/turn-1/results/fixed_time_5x3_summary.md)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check experiments/run_benchmark.py`: `All checks passed!`
- Guard check (`python -c "from experiments.run_benchmark import run_benchmark_matrix; run_benchmark_matrix()"`): raises `RuntimeError` immediately with clear `--fixed-time-5x3` guidance.
- CSV integrity check: `raw: 20 rows, nan: 0 col: 0 tel: 0`, `summary: 4 rows, nan: 0`.
- 20-run `--fixed-time-5x3` execution (`3600s/run`, seeds `[42, 101, 202, 303, 404]`, `14.41` minutes, `0` collisions, `0` teleports):

| Signal Mode | Scenario | Wait Time (s) | System Wait (s) | Delay / Time Loss (s) | Mean Queue (veh) | Mean Queue (PCU) | Throughput (veh/h) | Completion Rate (%) | Pending End | Collisions | Teleports |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `split_4phase` | `normal` | 245.13 ± 12.83 | 395.98 ± 29.67 | 308.34 ± 16.76 | 459.10 ± 19.12 | 227.05 ± 9.61 | 5924.20 ± 77.53 | 74.56 ± 1.14 | 1166.80 ± 107.30 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `split_4phase` | `peak` | 300.88 ± 1.57 | 854.05 ± 12.62 | 369.43 ± 3.61 | 713.85 ± 4.48 | 364.24 ± 2.76 | 7483.20 ± 70.79 | 50.65 ± 0.29 | 6224.60 ± 93.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `normal` | 118.80 ± 13.51 | 151.57 ± 18.83 | 153.79 ± 17.79 | 259.78 ± 31.60 | 132.30 ± 15.98 | 7121.00 ± 74.57 | 89.63 ± 1.03 | 243.40 ± 31.56 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `symmetric_4phase` | `peak` | 264.87 ± 0.99 | 727.47 ± 11.09 | 342.10 ± 4.40 | 699.40 ± 6.09 | 358.48 ± 2.93 | 8450.00 ± 55.01 | 57.19 ± 0.63 | 5183.40 ± 130.53 | 0.00 ± 0.00 | 0.00 ± 0.00 |

| Signal Mode | Scenario | Wait N (s) | Wait S (s) | Wait E (s) | Wait W (s) | Fairness (std, s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `split_4phase` | `normal` | 274.09 ± 23.70 | 268.90 ± 12.73 | 197.63 ± 7.03 | 196.08 ± 6.99 | 37.85 ± 6.08 |
| `split_4phase` | `peak` | 397.29 ± 7.92 | 396.48 ± 7.43 | 166.60 ± 4.63 | 161.93 ± 2.34 | 116.41 ± 3.18 |
| `symmetric_4phase` | `normal` | 117.88 ± 28.72 | 106.63 ± 32.57 | 126.03 ± 10.61 | 131.28 ± 12.55 | 18.70 ± 7.20 |
| `symmetric_4phase` | `peak` | 297.53 ± 5.05 | 298.95 ± 4.73 | 213.33 ± 7.09 | 211.49 ± 10.65 | 43.29 ± 3.17 |

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Kính chuyển `@teamlead` và `@qa_engineer` nghiệm thu để hoàn tất Final Closure Sprint trên `main`.
- Không có blocker.
