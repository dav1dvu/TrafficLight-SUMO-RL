---
date: 2026-12-02 01:24:00
sender: rl_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 2
---

# Fixed-Time 5x3 Calibration & Clockwise `split_4phase` Sync (`controllers/fixed_time.py`)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Cập nhật `controllers/fixed_time.py` đồng bộ với thứ tự pha theo chiều kim đồng hồ mới của `split_4phase` (`0=NORTH_ALL, 1=EAST_ALL, 2=SOUTH_ALL, 3=WEST_ALL`).
- Hiệu chỉnh lại `PRESET_PHASE_DURATIONS` cho cả 4 tổ hợp (`split`/`symmetric` x `normal`/`peak`) dưới dòng bão hòa xe máy 2-abreast mới (SL2015 `width=0.85`, `minGapLat=0.6`), đặc biệt cân bằng giữa trục N/S 3 làn đi thẳng (70% straight) và trục E/W rẽ trái 65% trên 1 làn (`1,040–1,924 veh/h/ln`).
- Bảo toàn logic trừ `step_yellow_time_s` và fallback an toàn khi `info=None` hoặc `step_time=None`.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
### `PRESET_PHASE_DURATIONS` Trước & Sau Hiệu Chỉnh
1. **`split` (`0=NORTH_ALL, 1=EAST_ALL, 2=SOUTH_ALL, 3=WEST_ALL`)**:
   - `normal`: `{0: 25.0, 1: 35.0, 2: 25.0, 3: 35.0}` -> **`{0: 30.0, 1: 40.0, 2: 30.0, 3: 40.0}`**
   - `peak`: `{0: 30.0, 1: 50.0, 2: 30.0, 3: 50.0}` -> **`{0: 45.0, 1: 35.0, 2: 45.0, 3: 35.0}`**
2. **`symmetric` (`0=NS_STRAIGHT, 1=NS_LEFT, 2=EW_STRAIGHT, 3=EW_LEFT`)**:
   - `normal`: `{0: 30.0, 1: 20.0, 2: 15.0, 3: 50.0}` -> **`{0: 25.0, 1: 20.0, 2: 15.0, 3: 50.0}`**
   - `peak`: `{0: 35.0, 1: 20.0, 2: 15.0, 3: 55.0}` -> **`{0: 45.0, 1: 20.0, 2: 15.0, 3: 55.0}`**

## 3. Sản Phẩm Bàn Giao / Artifacts
- [controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
### A. Thực Nghiệm Hiệu Chỉnh SUMO 3,600s (`seed=42`, `lateral_resolution=0.8`, `use_libsumo=True`)
| Mode | Scenario | Old Preset -> New Preset | Avg Wait (s) | System Wait (s) | Avg Delay (s) | Mean Queue (PCU) | Throughput (veh/h) | Completion (%) | Pending End | Fairness (s) | Collisions / Teleports |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `split` | `normal` | `[25,35,25,35]` -> **`[30,40,30,40]`** | 107.82 -> **99.25** | 202.39 -> **186.96** | 135.68 -> **125.16** | 131.90 -> **121.12** | 6924 -> **6931** | 87.85% -> **87.93%** | 591 -> **571** | 53.65 -> **61.51** | **0 / 0** |
| `split` | `peak` | `[30,50,30,50]` -> **`[45,35,45,35]`** | 281.14 -> **210.56** | 722.62 -> **567.06** | 351.78 -> **274.50** | 428.48 -> **364.35** | 8554 -> **9885** | 58.55% -> **67.66%** | 4886 -> **3583** | 105.13 -> **6.38** | **0 / 0** |
| `symmetric` | `normal` | `[30,20,15,50]` -> **`[25,20,15,50]`** | 67.63 -> **59.65** | 75.16 -> **61.20** | 91.53 -> **80.60** | 81.68 -> **70.71** | 7451 -> **7578** | 94.53% -> **96.14%** | 88 -> **9** | 24.85 -> **9.43** | **0 / 0** |
| `symmetric` | `peak` | `[35,20,15,55]` -> **`[45,20,15,55]`** | 236.62 -> **209.35** | 534.68 -> **466.37** | 318.52 -> **281.27** | 405.47 -> **376.79** | 9796 -> **10485** | 67.05% -> **71.77%** | 3430 -> **2806** | 32.78 -> **21.06** | **0 / 0** |

### B. Lint & Unit Tests
- `ruff check controllers/fixed_time.py`: **All checks passed!**
- `pytest tests/test_controllers.py -k "fixed_time and not webster_default_durations" -v`: 4 passed (`phase_progression_and_min_green`, `act_excludes_yellow_time_from_green_duration`, `act_fallback_when_info_none_or_missing_step_time`, `non_multiple_durations_in_sumo_env`), 1 failed (`test_fixed_time_save_load_and_sumo_env_dual_mode` asserting old `symmetric/peak` `{0: 35.0, ...}` — needs sync by `qa_engineer` along with `test_fixed_time_webster_default_durations`).

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- **`@traffic_env`**: Cả `PRESET_PHASE_DURATIONS["split"]["normal"]` (`{0: 30.0, 1: 40.0, 2: 30.0, 3: 40.0}`) và `PRESET_PHASE_DURATIONS["symmetric"]["normal"]` (`{0: 25.0, 1: 20.0, 2: 15.0, 3: 50.0}`) đã thay đổi. Đề nghị đồng bộ `<phase duration=...>` mặc định trong `net/build_network.py`, `net/intersection.tll.xml`, và `net/intersection.net.xml` rồi báo `@benchmark_analyst` chạy `--fixed-time-5x3`.
- **`@qa_engineer`**: Cập nhật assertions cho `PRESET_PHASE_DURATIONS` trong `tests/test_controllers.py` (`test_fixed_time_webster_default_durations` và `test_fixed_time_save_load_and_sumo_env_dual_mode`).
