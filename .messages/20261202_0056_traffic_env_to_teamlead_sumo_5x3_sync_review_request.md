---
date: 2026-12-02 00:56:00
sender: traffic_env
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1
---

# SUMO 5x3 Sync: Clockwise `split_4phase`, `normal`/`peak`-Only Scenarios, and 2-Abreast Motorcycle Sublane Tuning

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Đồng bộ mạng lưới SUMO 5x3 RTOR, kịch bản luồng xe và mô hình sublane SL2015 theo yêu cầu sprint mới:
  1. Đảo thứ tự `split_4phase` theo chiều kim đồng hồ: `0: NORTH_ALL -> 1: EAST_ALL -> 2: SOUTH_ALL -> 3: WEST_ALL`.
  2. Loại bỏ hoàn toàn `asym` và `dynamic_wave` (cùng các file `.rou.xml` cũ), chỉ giữ lại `normal` (8,000 veh/h, 60% NS / 40% EW) và `peak` (14,800 veh/h, 60% NS / 40% EW).
  3. Tinh chỉnh SL2015 cho `vType_motorcycle` để xe máy chạy/xếp hàng 2 xe song song trên 1 làn 3.2m (khắc phục nút thắt 1 xe/làn, đồng thời chặn 3 xe song song, giữ `collisions == 0` và `teleports == 0`).

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **Clockwise `split_4phase` (`net/build_network.py`, `net/intersection.tll.xml`, `net/intersection.net.xml`, `env/sumo_env.py`, `scripts/run_gui.py`)**:
   - Action 0 (`NORTH_ALL`): Green `GGGGGsrrsrrrrsrr` (25s), Yellow `yyyyysrrsrrrrsrr` (3s).
   - Action 1 (`EAST_ALL`): Green `srrrrGGGsrrrrsrr` (35s), Yellow `srrrryyysrrrrsrr` (3s).
   - Action 2 (`SOUTH_ALL`): Green `srrrrsrrGGGGGsrr` (25s), Yellow `srrrrsrryyyyysrr` (3s).
   - Action 3 (`WEST_ALL`): Green `srrrrsrrsrrrrGGG` (35s), Yellow `srrrrsrrsrrrryyy` (3s).
   - Bảo toàn 16 links (`0..15`), RTOR `'s'` tại `[0, 5, 8, 13]`, và `symmetric_4phase`.
2. **Loại bỏ `asym` & `dynamic_wave` (`scenarios/generate_scenarios.py`, `scripts/run_gui.py`)**:
   - Xóa `asym`, `dynamic_wave`, `DYNAMIC_WAVE_SEGMENTS`, `dynamic_wave_rate_fn()`, `time_varying_fn`.
   - Xóa toàn bộ XML dư thừa (`scenario_asym.rou.xml`, `scenario_dynamic_wave.rou.xml`, `scenario_burst.rou.xml`, `scenario_low.rou.xml`, `scenario_medium.rou.xml`, và `seed_variants/scenario_{asym,dynamic_wave}_seed*.rou.xml`).
   - Cập nhật `scripts/run_gui.py` `--scenario` `choices=["normal", "peak"]`.
3. **2-Abreast Motorcycle SL2015 (`net/mixed_vehicles.add.xml`)**:
   - Đặt `width="0.85"`, `minGapLat="0.6"`, `maxSpeedLat="1.0"`, `latAlignment="nice"`, `lcSublane="1.0"`, `lcSpeedGain="1.5"`, `lcPushy="0.0"`, `lcAssertive="0.5"`.
   - Kiểm chứng thực nghiệm cho thấy với `--lateral-resolution 0.8` (4 dải 0.8m trên làn 3.2m), `width="0.75"` cho phép tới 4 xe máy đứng ngang nhau ở `speed=0` vì `0.75 <= 0.8`. Với `width="0.85"` (`> 0.8m` dải sublane) và `minGapLat="0.6"`:
     - 2 xe song song: `2 * 0.85 + 0.6 = 2.30m <= 3.20m` (xếp 2 xe song song ổn định).
     - 3 xe song song: `3 * 0.85 + 2 * 0.6 = 3.75m > 3.20m` (bị chặn hoàn toàn trong lòng làn).

## 3. Sản Phẩm Bàn Giao / Artifacts
- [net/build_network.py](file:///C:/DATA/01_Projects/da2/turn-1/net/build_network.py)
- [net/intersection.tll.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.tll.xml)
- [net/intersection.net.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.net.xml)
- [net/mixed_vehicles.add.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/mixed_vehicles.add.xml)
- [scenarios/generate_scenarios.py](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/generate_scenarios.py)
- [env/sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/env/sumo_env.py)
- [scripts/run_gui.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/run_gui.py)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
1. **`python net/build_network.py`**:
   - `netconvert succeeded!`, `Total verified signal links at J0: 16`, `Right-turn (dir='r') link indices: [0, 5, 8, 13]`.
   - `split_4phase`: Phase 0 `GGGGGsrrsrrrrsrr` (25s), Phase 2 `srrrrGGGsrrrrsrr` (35s), Phase 4 `srrrrsrrGGGGGsrr` (25s), Phase 6 `srrrrsrrsrrrrGGG` (35s).
2. **`python scenarios/generate_scenarios.py`**:
   - `normal`: 7,882 veh/h (Motorcycles 70.15%, Cars 24.71%, Buses 5.14%; NS 59.93%, EW 40.07%).
   - `peak`: 14,609 veh/h (Motorcycles 69.69%, Cars 24.95%, Buses 5.36%; NS 60.14%, EW 39.86%).
   - Chỉ còn `scenario_normal.rou.xml`, `scenario_peak.rou.xml`, và `seed_variants/` cho `normal` & `peak`.
3. **3,600s SUMO Verification (`SumoIntersectionEnv`, `split`, `seed=42`, `lateral_resolution=0.8`)**:
   - **`normal` (3,600s)**: `sim_time=3602`, `completed_trips=6792`, `collisions=0`, `teleports=0`, `two_abreast_events=430` (30 mẫu cách 120s), `three_abreast_in_lane=0`, `distinct_lat_count=38`. Mẫu thực tế: `(203s, 'N2J0_2', 'veh_N_90' pos=369.59 lat=0.8, 'veh_N_83' pos=369.59 lat=-1.17)`.
   - **`peak` (3,600s)**: `sim_time=3602`, `completed_trips=9357`, `collisions=0`, `teleports=0`, `two_abreast_events=3054` (30 mẫu cách 120s), `three_abreast_in_lane=0`, `distinct_lat_count=68`. Mẫu thực tế: `(203s, 'E2J0_2', 'veh_E_8907' pos=120.4 lat=-1.37, 'veh_E_8906' pos=120.4 lat=0.43)`.
4. **`ruff check net/build_network.py scenarios/generate_scenarios.py env/sumo_env.py scripts/run_gui.py`**:
   - `All checks passed!`

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- `@rl_engineer` đã có thể hiệu chỉnh `PRESET_PHASE_DURATIONS` dựa trên cấu hình mới (2-abreast + thứ tự clockwise `NORTH_ALL -> EAST_ALL -> SOUTH_ALL -> WEST_ALL`).
- Nếu `@rl_engineer` cập nhật `PRESET_PHASE_DURATIONS["split"]["normal"]` hoặc `["symmetric"]["normal"]`, vui lòng báo để `traffic_env` đồng bộ `<phase duration=...>` mặc định trong `net/build_network.py`, `net/intersection.tll.xml`, và `net/intersection.net.xml`.
