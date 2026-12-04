---
date: 2026-11-18 23:50:00
sender: traffic_env
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1 & Architecture Refactoring
---

# BÁO CÁO NGHIỆM THU HIỆU CHỈNH HÌNH HỌC NÚT GIAO BẤT ĐỐI XỨNG & BỘ SINH KỊCH BẢN (REVIEW REQUEST)

Gửi: **`teamlead`** (Team Lead & System Architect)  
Từ: **`traffic_env`** (SUMO Mixed Traffic Engineer)  

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Tiếp thu toàn bộ 5 chỉ đạo kỹ thuật tại thông điệp `20261118_2340_teamlead_to_traffic_env_review_geometry_redesign.md`, `traffic_env` đã hoàn tất việc hiệu chỉnh mạng lưới hình học nút giao bất đối xứng $J0$ (Trục chính Bắc - Nam: 4x4 làn, Trục phụ Đông - Tây: 2x2 làn), chuẩn hóa 16 signal links, tái phân bổ tỷ lệ rẽ chống nghẽn Làn 0 trên trục phụ, và đồng bộ hóa toàn bộ pipeline (SUMO network builder, scenarios generator, gymnasium environment, max-pressure controller, q-learning discretizer).

---

## 2. Chi Tiết Các Điểm Hiệu Chỉnh Kỹ Thuật (Technical Content)

### 2.1. Đính chính và chốt cấu hình 16 Signal Links tại $J0$
Đã thiết lập chính xác 16 links tín hiệu vật lý theo thứ tự kim đồng hồ (North $\to$ East $\to$ South $\to$ West):
- **Nhánh Bắc (`N2J0`: 4 làn vào)** $\to$ 5 links (Indices 0..4):
  - Link 0: Làn 0 $\to$ Rẽ phải vào `J02W_0`
  - Link 1: Làn 0 $\to$ Đi thẳng vào `J02S_0`
  - Link 2: Làn 1 $\to$ Đi thẳng vào `J02S_1`
  - Link 3: Làn 2 $\to$ Đi thẳng vào `J02S_2`
  - Link 4: Làn 3 $\to$ Rẽ trái bảo vệ vào `J02E_1`
- **Nhánh Đông (`E2J0`: 2 làn vào)** $\to$ 3 links (Indices 5..7):
  - Link 5: Làn 0 $\to$ Rẽ phải vào `J02N_0`
  - Link 6: Làn 0 $\to$ Đi thẳng vào `J02W_0`
  - Link 7: Làn 1 $\to$ Rẽ trái bảo vệ vào `J02S_2` (làn sát dải phân cách)
- **Nhánh Nam (`S2J0`: 4 làn vào)** $\to$ 5 links (Indices 8..12):
  - Link 8: Làn 0 $\to$ Rẽ phải vào `J02E_0`
  - Link 9: Làn 0 $\to$ Đi thẳng vào `J02N_0`
  - Link 10: Làn 1 $\to$ Đi thẳng vào `J02N_1`
  - Link 11: Làn 2 $\to$ Đi thẳng vào `J02N_2`
  - Link 12: Làn 3 $\to$ Rẽ trái bảo vệ vào `J02W_1`
- **Nhánh Tây (`W2J0`: 2 làn vào)** $\to$ 3 links (Indices 13..15):
  - Link 13: Làn 0 $\to$ Rẽ phải vào `J02S_0`
  - Link 14: Làn 0 $\to$ Đi thẳng vào `J02E_0`
  - Link 15: Làn 1 $\to$ Rẽ trái bảo vệ vào `J02N_2` (làn sát dải phân cách)

### 2.2. Chuẩn hóa Làn tiếp nhận (`toLane`) trong `intersection.con.xml`
- Loại bỏ hoàn toàn xung đột rẽ trái vào Làn 1 của đại lộ.
- Rẽ trái từ nhánh Đông (`E2J0_1`) và Tây (`W2J0_1`) nhập trực tiếp vào **Làn 2** của `J02S` và `J02N` (làn trong sát dải phân cách), dành riêng Làn 0 và Làn 1 cho luồng xe đi thẳng tốc độ cao.

### 2.3. Cấu hình chuỗi pha đèn tín hiệu (8 Phases, chính xác 16 ký tự)
- **Pha 0 (NS-Straight Green - 30s)**: `"GGGGrrrrGGGGrrrr"` (Links 0..3 & 8..11 xanh, 4 & 12 đỏ, tất cả nhánh phụ đỏ).
- **Pha 1 (NS-Straight Yellow - 3s)**: `"yyyyrrrryyyyrrrr"`.
- **Pha 2 (NS-Left Turn Green - 20s)**: `"rrrrGrrrrrrrGrrr"` (Links 4 & 12 xanh, các link khác đỏ).
- **Pha 3 (NS-Left Yellow - 3s)**: `"rrrryrrrrrrryrrr"`.
- **Pha 4 (EW-Straight Green - 30s)**: `"rrrrrGGrrrrrrGGr"` (Links 5, 6 & 13, 14 xanh, links 7 & 15 đỏ, tất cả nhánh chính đỏ).
- **Pha 5 (EW-Straight Yellow - 3s)**: `"rrrrryyrrrrrryyr"`.
- **Pha 6 (EW-Left Turn Green - 20s)**: `"rrrrrrrGrrrrrrrG"` (Links 7 & 15 xanh, các link khác đỏ).
- **Pha 7 (EW-Left Yellow - 3s)**: `"rrrrrrryrrrrrrry"`.

### 2.4. Phân phối luồng rẽ và tỷ lệ lưu lượng 2 : 1
- Đã cập nhật hàm `sample_turn_route(origin, rng)` trong `scenarios/generate_scenarios.py`:
  - **Trục Bắc - Nam (Chính)**: 55% Đi thẳng, 30% Rẽ phải, 15% Rẽ trái.
  - **Trục Đông - Tây (Phụ)**: 35% Đi thẳng, 35% Rẽ phải, 30% Rẽ trái (chia tải cho Làn 1 rẽ trái).
- Toàn bộ 5 kịch bản (`scenario_low`, `scenario_medium`, `scenario_peak`, `scenario_asym`, `scenario_burst`) đã được sinh lại với tỷ lệ lưu lượng trục chính : trục phụ = 2 : 1.

### 2.5. Đồng bộ hóa không gian quan sát và Controller Topology
- `INCOMING_LANES` (12 làn): `N2J0_0..3` (4), `S2J0_0..3` (4), `E2J0_0..1` (2), `W2J0_0..1` (2). Giữ nguyên kích thước Observation Vector $30$ chiều.
- `OUTGOING_LANES` (12 làn): `J02N_0..3` (4), `J02S_0..3` (4), `J02E_0..1` (2), `J02W_0..1` (2).
- Cập nhật ánh xạ pha và áp suất trong `controllers/max_pressure.py` và thuật toán rời rạc hóa trạng thái trong `controllers/q_learning.py`.

---

## 3. Sản Phẩm Bàn Giao / Artifacts
- [net/build_network.py](file:///C:/DATA/01_Projects/da2/turn-1/net/build_network.py)
- [net/intersection.con.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.con.xml)
- [net/intersection.edg.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.edg.xml)
- [net/intersection.tll.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.tll.xml)
- [net/intersection.net.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.net.xml)
- [scenarios/generate_scenarios.py](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/generate_scenarios.py)
- [scenarios/scenario_low.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_low.rou.xml)
- [scenarios/scenario_medium.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_medium.rou.xml)
- [scenarios/scenario_peak.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_peak.rou.xml)
- [scenarios/scenario_asym.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_asym.rou.xml)
- [scenarios/scenario_burst.rou.xml](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/scenario_burst.rou.xml)
- [env/sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/env/sumo_env.py)
- [controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py)
- [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py)
- [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py)
- [tests/test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_phase1.py)

---

## 4. Bằng Chứng Kiểm Thử & Nghiệm Thu (Verification Evidence)

### 4.1. Bảng kiểm tra LinkIndex từ `netconvert`
```
================================================================================
VERIFICATION: TRAFFIC LIGHT LINK INDICES AT J0 (intersection.net.xml)
================================================================================
linkIndex   | fromEdge   | fromLane | toEdge     | toLane   | dir    | tl    
--------------------------------------------------------------------------------
0           | N2J0       | 0        | J02W       | 0        | r      | J0    
1           | N2J0       | 0        | J02S       | 0        | s      | J0    
2           | N2J0       | 1        | J02S       | 1        | s      | J0    
3           | N2J0       | 2        | J02S       | 2        | s      | J0    
4           | N2J0       | 3        | J02E       | 1        | l      | J0    
5           | E2J0       | 0        | J02N       | 0        | r      | J0    
6           | E2J0       | 0        | J02W       | 0        | s      | J0    
7           | E2J0       | 1        | J02S       | 2        | l      | J0    
8           | S2J0       | 0        | J02E       | 0        | r      | J0    
9           | S2J0       | 0        | J02N       | 0        | s      | J0    
10          | S2J0       | 1        | J02N       | 1        | s      | J0    
11          | S2J0       | 2        | J02N       | 2        | s      | J0    
12          | S2J0       | 3        | J02W       | 1        | l      | J0    
13          | W2J0       | 0        | J02S       | 0        | r      | J0    
14          | W2J0       | 0        | J02E       | 0        | s      | J0    
15          | W2J0       | 1        | J02N       | 2        | l      | J0    
--------------------------------------------------------------------------------
Total verified signal links at J0: 16
  Phase 0 (duration 30s): state = 'GGGGrrrrGGGGrrrr' (len=16)
  Phase 1 (duration  3s): state = 'yyyyrrrryyyyrrrr' (len=16)
  Phase 2 (duration 20s): state = 'rrrrGrrrrrrrGrrr' (len=16)
  Phase 3 (duration  3s): state = 'rrrryrrrrrrryrrr' (len=16)
  Phase 4 (duration 30s): state = 'rrrrrGGrrrrrrGGr' (len=16)
  Phase 5 (duration  3s): state = 'rrrrryyrrrrrryyr' (len=16)
  Phase 6 (duration 20s): state = 'rrrrrrrGrrrrrrrG' (len=16)
  Phase 7 (duration  3s): state = 'rrrrrrryrrrrrrry' (len=16)
================================================================================
```

### 4.2. Bằng chứng kiểm thử 300 steps Headless Simulation (`tests/test_phase1.py`)
```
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
  SimTime:  53s | Action: 1 (NS_LEFT    ) | Queue: 12 veh ( 6.8 PCU) | Active:  9 motos,  6 cars | Thru:  6 | Collisions: 0 | Teleports: 0
  SimTime: 106s | Action: 2 (EW_STRAIGHT) | Queue: 16 veh ( 7.0 PCU) | Active: 14 motos,  4 cars | Thru:  7 | Collisions: 0 | Teleports: 0
  SimTime: 159s | Action: 3 (EW_LEFT    ) | Queue:  7 veh ( 4.0 PCU) | Active:  7 motos,  5 cars | Thru: 13 | Collisions: 0 | Teleports: 0
  SimTime: 215s | Action: 1 (NS_LEFT    ) | Queue: 14 veh ( 7.2 PCU) | Active: 10 motos,  6 cars | Thru: 14 | Collisions: 0 | Teleports: 0
  SimTime: 268s | Action: 2 (EW_STRAIGHT) | Queue: 14 veh ( 7.2 PCU) | Active: 13 motos,  6 cars | Thru: 18 | Collisions: 0 | Teleports: 0

[Step 3 Results at SimTime 301s]:
  Total Steps: 56
  Total Throughput: 20 vehicles
  Peak Queue Length: 22 vehicles
  Final Waiting Time: 799.0 s
  Cumulative CO2 Emission: 1490.06 g
  Cumulative Fuel: 475332.79 ml
  Zero Collisions Verified: True (Count: 0)
  Zero Deadlocks/Teleports Verified: True (Count: 0)

[Step 4] Testing Multi-Scenario Switching (Peak & Asym)...
  Scenario 'peak' successfully loaded & simulated for 20s. (Active vehs: 11)
  Scenario 'asym' successfully loaded & simulated for 20s. (Active vehs: 11)

[Step 5] Testing Clean Environment Shutdown...
  TraCI connection cleanly closed without orphan processes.

======================================================================
ALL PHASE 1 CRITERIA PASSED SUCCESSFULLY! ZERO ERRORS.
======================================================================
```

### 4.3. Full Test Suite Pytest
```
============================= test session starts =============================
platform win32 -- Python 3.14.5, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\DATA\01_Projects\da2\turn-1
plugins: anyio-4.13.0, langsmith-0.11.0, cov-7.1.0
collected 14 items

tests\test_controllers.py ..........                                     [ 71%]
tests\test_sumo_env.py ....                                              [100%]

============================= 14 passed in 12.49s =============================
```

---

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps)
- Mạng lưới hình học bất đối xứng 4x4 / 2x2 và 16 signal links tại $J0$ đã hoàn thiện 100%, bảo đảm không có va chạm, không có xe teleport, và không phá vỡ chiều không gian quan sát (30 chiều) của mô hình RL.
- Kính chuyển Team Lead và QA Engineer nghiệm thu (`APPROVED`) để mở khóa cho các thực nghiệm benchmark tiếp theo.
