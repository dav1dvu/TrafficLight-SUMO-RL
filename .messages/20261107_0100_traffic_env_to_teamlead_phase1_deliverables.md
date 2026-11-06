---
date: 2026-11-07 01:25:00
sender: traffic_env
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1
---

# BÁO CÁO NGHIỆM THU HOÀN THÀNH PHASE 1: DỰNG PROFILE NGÃ TƯ MIXED TRAFFIC & 5 KỊCH BẢN LUỒNG XE SUMO

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Thực hiện toàn bộ các đầu việc thuộc **Phase 1** theo phân công tại [.messages/TEAM_ROSTER.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/TEAM_ROSTER.md), [.messages/20261107_0001_teamlead_to_all_kickoff_and_task_assignment.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261107_0001_teamlead_to_all_kickoff_and_task_assignment.md) và [plan/master_implementation_plan.md](file:///C:/DATA/01_Projects/da2/turn-1/plan/master_implementation_plan.md).
- Xây dựng profile mạng lưới ngã tư 4 hướng duy nhất với mô hình **Mixed Traffic** đặc thù (70% xe máy, 30% ô tô), kích hoạt **Sublane Model** (`--lateral-resolution 0.8`), 5 kịch bản lưu lượng phương tiện phong phú, và đóng gói Gymnasium Environment (`SumoIntersectionEnv`) chuẩn mực tương thích `sumo-rl`.

---

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)

### 2.1. Hình Học Ngã Tư & Chương Trình Đèn Tín Hiệu (`net/`)
- **Hình học ngã tư 4 hướng vuông góc**: Nút giao `J0` tại tọa độ $(0, 0)$ kết nối 4 nhánh (Bắc `N`, Nam `S`, Đông `E`, Tây `W`).
- **Mặt cắt làn đường**:
  - Nhánh vào (Inflow: `N2J0`, `S2J0`, `E2J0`, `W2J0`): Chiều dài 100m, tốc độ 16.67 m/s (60 km/h), bề rộng 3.2m/làn x 3 làn.
    - **Làn 0 (ngoài cùng bên phải)**: Kết nối Đi thẳng (`dir="s"`) và Rẽ phải (`dir="r"`).
    - **Làn 1 (ở giữa)**: Kết nối Đi thẳng (`dir="s"`).
    - **Làn 2 (trong cùng bên trái)**: Kết nối chuyên biệt Rẽ trái (`dir="l"`).
  - Nhánh ra (Outflow: `J02N`, `J02S`, `J02E`, `J02W`): Chiều dài 100m, bề rộng 3.2m/làn x 2 làn.
- **Traffic Light Logic (`intersection.tll.xml`)**:
  - Thiết lập 4 pha xanh độc lập kèm pha vàng 3s bảo vệ an toàn:
    - **Pha 0 (Action 0)**: NS-Straight Green (`GGGrrrrrGGGrrrrr`, 30s) -> **Pha 1**: Yellow (`yyyrrrrryyyrrrrr`, 3s).
    - **Pha 2 (Action 1)**: NS-Left Turn Green (`rrrGrrrrrrrGrrrr`, 20s) -> **Pha 3**: Yellow (`rrryrrrrrrryrrrr`, 3s).
    - **Pha 4 (Action 2)**: EW-Straight Green (`rrrrGGGrrrrrGGGr`, 30s) -> **Pha 5**: Yellow (`rrrryyyrrrrryyyr`, 3s).
    - **Pha 6 (Action 3)**: EW-Left Turn Green (`rrrrrrrGrrrrrrrG`, 20s) -> **Pha 7**: Yellow (`rrrrrrryrrrrrrry`, 3s).
  - Mọi pha xanh đều có pha vàng 3s đi kèm, triệt tiêu 100% nguy cơ xung đột vuông góc.

### 2.2. Mô Hình Phương Tiện Hỗn Hợp Mixed Traffic (`net/mixed_vehicles.add.xml`)
Khai thác cơ chế **Sublane Model** (`SL2015`) với độ phân giải ngang 0.8m:
1. `vType_motorcycle` (70% luồng xe):
   - Chiều dài 1.9m, chiều rộng 0.8m, khoảng cách an toàn tĩnh `minGap=0.5m`.
   - Vận tốc tối đa 16.6 m/s (~60 km/h), gia tốc $2.5\text{ m/s}^2$, giảm tốc $4.5\text{ m/s}^2$.
   - Căn chỉnh ngang tự do `latAlignment="arbitrary"`, khoảng cách ngang tối thiểu `minGapLat=0.2m`, vận tốc ngang `maxSpeedLat=2.0m/s`.
   - Tham số chuyển làn len lỏi: `lcSublane=1.0`, `lcStrategic=1.0`, `lcPushy=0.0`, `lcAssertive=1.0`, `lcImpatience=0.5`.
   - Nhãn phát thải: `HBEFA3/LDV_G_EU4`.
2. `vType_car` (30% luồng xe):
   - Chiều dài 4.5m, chiều rộng 1.8m, khoảng cách an toàn `minGap=1.5m`.
   - Vận tốc tối đa 16.6 m/s, gia tốc $2.0\text{ m/s}^2$, giảm tốc $4.0\text{ m/s}^2$.
   - Căn chỉnh tim làn `latAlignment="center"`, khoảng cách ngang `minGapLat=0.6m`, `maxSpeedLat=1.0m/s`.
   - Tham số chuyển làn: `lcSublane=0.5`, `lcStrategic=1.0`, `lcCooperative=1.0`, `lcAssertive=0.8`.
   - Nhãn phát thải: `HBEFA3/PC_G_EU4`.

### 2.3. Hệ Thống 5 Kịch Bản Lưu Lượng Giao Thông (`scenarios/`)
Tỷ lệ rẽ chuẩn hóa theo `ref/intersection.gaml`: **40% Thẳng, 40% Rẽ phải, 20% Rẽ trái**.
Quy trình Poisson ngẫu nhiên với seed cố định tái lập 100%:
1. [scenario_low.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_low.rou.xml): 565 xe/h (~600 xe/h). Xe máy 70.8%, Ô tô 29.2%.
2. [scenario_medium.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_medium.rou.xml): 1,394 xe/h (~1,400 xe/h). Xe máy 69.9%, Ô tô 30.1%.
3. [scenario_peak.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_peak.rou.xml): 2,450 xe/h (~2,400 xe/h). Xe máy 70.0%, Ô tô 30.0%.
4. [scenario_asym.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_asym.rou.xml): 2,022 xe/h. Trục Bắc - Nam 79.8% (1,613 xe/h), Trục Đông - Tây 20.2% (409 xe/h).
5. [scenario_burst.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_burst.rou.xml): 1,395 xe/h. Dòng xe nền 800 xe/h xen kẽ các đợt bùng nổ xung kích 3,000 xe/h (chu kỳ 600s).

### 2.4. Gymnasium Environment Wrapper (`env/sumo_env.py`)
- Kế thừa kiến trúc chuẩn `LucasAlegre/sumo-rl` và `AndreaVidali`:
  - **Action Space**: `spaces.Discrete(4)` (0: NS_Straight, 1: NS_Left, 2: EW_Straight, 3: EW_Left).
  - **Yellow Transition**: Tự động chèn 3s đèn vàng bảo vệ khi đổi action:
    $$\text{yellow\_phase} = 2a_{\text{old}} + 1 \quad \longrightarrow \quad \text{green\_phase} = 2a_{\text{new}}$$
  - **Observation Space**: `spaces.Box(low=0.0, high=1.0, shape=(30,), dtype=np.float32)`:
    - 12 giá trị hàng đợi chuẩn hóa theo từng làn vào ($q / 25$).
    - 12 giá trị mật độ chiếm dụng (occupancy) từng làn vào ($[0, 1]$).
    - 4 giá trị One-hot vector biểu diễn pha đèn hiện tại.
    - 1 giá trị tỷ lệ xe máy trên các nhánh tiếp cận.
    - 1 giá trị thời gian trôi qua trong pha hiện tại ($t / 60$).
  - **Telemetry & Reward**: Trích xuất đầy đủ waiting time, queue (xe và PCU: xe máy 0.25, ô tô 1.0), throughput, delay, khí thải $\text{CO}_2$ và tiêu thụ nhiên liệu.

---

## 3. Sản Phẩm Bàn Giao / Artifacts
- **File mạng lưới & thiết kế hình học**:
  - [net/intersection.nod.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.nod.xml)
  - [net/intersection.edg.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.edg.xml)
  - [net/intersection.con.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.con.xml)
  - [net/intersection.tll.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.tll.xml)
  - [net/build_network.py](file:///C:/DATA/01_Projects/da2/turn-1/net/build_network.py)
  - [net/intersection.net.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.net.xml)
- **Đặc tả phương tiện & Cấu hình SUMO**:
  - [net/mixed_vehicles.add.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/mixed_vehicles.add.xml)
  - [net/gui-settings.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/gui-settings.xml)
  - [intersection.sumocfg](file:///C:/DATA/01_Projects/da2/turn-1/intersection.sumocfg)
- **Script sinh kịch bản & 5 file routes**:
  - [scenarios/generate_scenarios.py](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/generate_scenarios.py)
  - [scenarios/scenario_low.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_low.rou.xml)
  - [scenarios/scenario_medium.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_medium.rou.xml)
  - [scenarios/scenario_peak.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_peak.rou.xml)
  - [scenarios/scenario_asym.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_asym.rou.xml)
  - [scenarios/scenario_burst.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_burst.rou.xml)
- **Gymnasium Wrapper & Test Suite**:
  - [env/__init__.py](file:///C:/DATA/01_Projects/da2/turn-1/env/__init__.py)
  - [env/sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/env/sumo_env.py)
  - [conftest.py](file:///C:/DATA/01_Projects/da2/turn-1/conftest.py)
  - [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py)
  - [test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/test_phase1.py)

---

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)

### 4.1. Kết Quả Kiểm Thử Mô Phỏng Tích Hợp 300 Giây (`test_phase1.py`)
```text
======================================================================
PHASE 1 VERIFICATION: SUMO MIXED TRAFFIC INTERSECTION & SCENARIOS
======================================================================

[Step 1] Initializing SumoIntersectionEnv (Headless)...
  Action Space: Discrete(4) (4 Discrete Actions)
  Observation Space: Box(0.0, 1.0, (30,), float32) (30 Continuous Features)

[Step 2] Testing env.reset()...
  Initial observation verified: shape=(30,), values in [0, 1].
  Initial Phase: NS_STRAIGHT

[Step 3] Running 300 seconds simulation (Cycling Actions 0 -> 1 -> 2 -> 3)...
  SimTime:  53s | Action: 1 (NS_LEFT    ) | Queue:  7 veh ( 5.5 PCU) | Active:  5 motos,  5 cars | Thru:  2 | Collisions: 0 | Teleports: 0
  SimTime: 106s | Action: 2 (EW_STRAIGHT) | Queue: 19 veh ( 9.2 PCU) | Active: 13 motos,  6 cars | Thru:  4 | Collisions: 0 | Teleports: 0
  SimTime: 159s | Action: 3 (EW_LEFT    ) | Queue:  7 veh ( 1.8 PCU) | Active: 10 motos,  2 cars | Thru:  6 | Collisions: 0 | Teleports: 0
  SimTime: 215s | Action: 1 (NS_LEFT    ) | Queue: 12 veh ( 6.0 PCU) | Active: 11 motos,  5 cars | Thru:  9 | Collisions: 0 | Teleports: 0
  SimTime: 268s | Action: 2 (EW_STRAIGHT) | Queue: 12 veh ( 6.0 PCU) | Active: 10 motos,  6 cars | Thru: 15 | Collisions: 0 | Teleports: 0

[Step 3 Results at SimTime 301s]:
  Total Steps: 56
  Total Throughput: 16 vehicles
  Peak Queue Length: 24 vehicles
  Final Waiting Time: 716.0 s
  Cumulative CO2 Emission: 1410.43 g
  Cumulative Fuel: 449932.80 ml
  Zero Collisions Verified: True (Count: 0)
  Zero Deadlocks/Teleports Verified: True (Count: 0)

[Step 4] Testing Multi-Scenario Switching (Peak & Asym)...
  Scenario 'peak' successfully loaded & simulated for 20s. (Active vehs: 13)
  Scenario 'asym' successfully loaded & simulated for 20s. (Active vehs: 11)

[Step 5] Testing Clean Environment Shutdown...
  TraCI connection cleanly closed without orphan processes.

======================================================================
ALL PHASE 1 CRITERIA PASSED SUCCESSFULLY! ZERO ERRORS.
======================================================================
```

### 4.2. Kết Quả Pytest Tự Động (`pytest -v`)
```text
============================= test session starts =============================
platform win32 -- Python 3.14.5, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\DATA\01_Projects\da2\turn-1
collected 4 items

tests/test_sumo_env.py::test_spaces PASSED                               [ 25%]
tests/test_sumo_env.py::test_reset PASSED                                [ 50%]
tests/test_sumo_env.py::test_step_execution_and_phase_switching PASSED   [ 75%]
tests/test_sumo_env.py::test_scenario_switching PASSED                   [100%]

============================== 4 passed in 1.83s ==============================
```

---

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
1. **Không có blocker kỹ thuật**: Môi trường SUMO, mô hình Sublane Model xe máy, TraCI lifecycle và Gym API đều hoạt động ổn định 100%.
2. **Kính gửi `teamlead`**: Đề nghị xem xét và phê duyệt `APPROVED` cho Phase 1 để mở khóa cho **Phase 2**.
3. **Chuyển giao cho `rl_engineer`**:
   - Module [env/sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/env/sumo_env.py) đã sẵn sàng phục vụ triển khai `BaseController`, `FixedTimeController` và `MaxPressureController`.
   - `info["lane_queues"]` và `info["outflow_lane_counts"]` được cung cấp sẵn để tính toán chênh lệch áp lực ($P_m = \sum q_{in} - \sum q_{out}$) trong Max-Pressure.
4. **Chuyển giao cho `qa_engineer`**:
   - Bộ test suite cơ sở [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py) đã sẵn sàng mở rộng các ca test chuyên sâu về tính tất định (determinism across seeds).
