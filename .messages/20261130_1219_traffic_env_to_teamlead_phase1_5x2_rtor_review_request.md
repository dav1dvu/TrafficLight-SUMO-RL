---
date: 2026-11-30 12:19:00
sender: traffic_env
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1
---

# Phase 1 Gate 1 Review Request: 5x2 Network, RTOR, 3-Class Fleet, 4 Scenarios, SumoIntersectionEnv (36D)

## 1. Muc Dich & Boi Canh (Context & Objective)
- Hoan thanh toan bo Chang 1 (`Phase 1`) nang cap mo phong nut giao bat doi xung `5x2` (nhanh `400m`), ho tro re phai khi den do (RTOR `'s'`), doi xe 3 nhom phuong tien (`80% motorcycle / 15% car / 5% bus`), 4 kich ban `3,600s` va moi truong `SumoIntersectionEnv` khong gian quan sat `36D` theo `plan/master_5x2_rtor_upgrade_plan.md` Muc 4.2.

## 2. Noi Dung Ky Thuat (Technical Content)
1. **Mang luoi `5x2` va RTOR (`net/build_network.py`)**:
   - Toa do nhanh `400m` (`N=(0,400)`, `S=(0,-400)`, `E=(400,0)`, `W=(-400,0)`), `N/S` 5 lan (`0:R`, `1..3:S`, `4:L`), `E/W` 2 lan (`0:S+R`, `1:S+L`).
   - Tong `18` signal links (`0..17`), Split-Phasing `EAST_ALL` (Pha SUMO `4`, action `2`) va `WEST_ALL` (Pha SUMO `6`, action `3`).
   - Trang thai RTOR `'s'` tren 4 link re phai `[0, 5, 9, 14]` trong cac pha do va `'G'` trong pha xanh cung huong.
2. **Doi xe 3 nhom & Cau hinh (`net/mixed_vehicles.add.xml`, `net/gui-settings.xml`, `intersection.sumocfg`)**:
   - Bo sung `vType_bus` (`vClass="bus"`, `10.5m x 2.5m`, `minGap=2.0`, `maxSpeed=13.89`, `latAlignment="center"`, `SL2015`, `HBEFA3/Bus`, mau vang `1.0,0.8,0.0`).
   - Can chinh tham so `SL2015` (`sigma=0.0`, `maxSpeedLat=0.8`, `lcSpeedGain=0.0`, `lcAssertive=0.5`, `lcImpatience=0.0`, `lcCooperative=1.0`) de loai bo hoan toan va cham `stage=move` o luu luong cao `14,800 veh/h`.
   - `intersection.sumocfg` tro mac dinh `scenarios/scenario_normal.rou.xml`, `end="3600"`, `--lateral-resolution 0.8`.
3. **Bo sinh 4 kich ban (`scenarios/generate_scenarios.py`)**:
   - 4 kich ban `3,600s`: `normal` (`8,000 veh/h`, `70/30`), `peak` (`14,800 veh/h`, `70/30`), `asym` (`12,000 veh/h`, `55/45`), `dynamic_wave` (`4x900s`: `8000->14800->12000->6400`).
   - Ty le re dong nhat `70/15/15`, doi xe `80/15/5`, `dt = max(dt, 0.1)`, Poisson theo doan `900s` cho `dynamic_wave`, `departLane="best"`, `departSpeed="max"`.
   - Da xoa `seed_variants/` cu (4x2) va sinh moi 4 file canonical `seed=42`.
4. **Moi truong Gymnasium (`env/sumo_env.py`)**:
   - `INCOMING_LANES` (14 lan), `OUTGOING_LANES` (14 lan), `obs_dim=36` (`14 queues/60.0 + 14 occupancies/100.0 + 4 one-hot + 3 fleet ratios [moto, car, bus] + 1 phase_time/60.0`).
   - `min_green_time=15`, `yellow_time=3`, `delta_time=5`, ho tro `use_libsumo: bool = False` (fallback an toan ve `traci` khi thieu `libsumo`).
   - Tich hop TraCI vehicle subscription (`getDepartedIDList` + `subscribe` + `getAllSubscriptionResults`) giup giam thoi gian mo phong `3,600s` xuong con `154s - 361s`.
   - Thu thap day du `time_loss`, `total_queue_m` / `lane_queue_lengths_m`, `lane_queues_pcu` / `outflow_lane_pcu` (`0.25/1.0/2.0`), `co2_bus_mg` / `fuel_bus_ml` / `active_buses`.

## 3. San Pham Ban Giao / Artifacts
- [net/build_network.py](file:///C:/DATA/01_Projects/da2/turn-1/net/build_network.py)
- [net/intersection.net.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.net.xml)
- [net/mixed_vehicles.add.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/mixed_vehicles.add.xml)
- [net/gui-settings.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/gui-settings.xml)
- [intersection.sumocfg](file:///C:/DATA/01_Projects/da2/turn-1/intersection.sumocfg)
- [scenarios/generate_scenarios.py](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/generate_scenarios.py)
- [env/sumo_env.py](file:///C:/Users/Admin/.gemini/antigravity-cli/../../DATA/01_Projects/da2/turn-1/env/sumo_env.py)

## 4. Bang Chung Kiem Thu / Nghiem Thu (Verification Evidence)
1. `python net/build_network.py`:
   - `Total verified signal links at J0: 18`
   - `Right-turn (dir='r') link indices: [0, 5, 9, 14]`
   - Tat ca 8 pha co do dai chuoi trang thai `18`.
2. `python scenarios/generate_scenarios.py`:
   - `normal`: `7961 veh/h`, Fleet `80.12% / 14.48% / 5.40%`, Axis `69.98% / 30.02%`, Turns `70.51% / 14.89% / 14.61%`
   - `peak`: `14552 veh/h`, Fleet `79.18% / 15.47% / 5.35%`, Axis `69.75% / 30.25%`, Turns `70.08% / 14.99% / 14.93%`
   - `asym`: `11852 veh/h`, Fleet `79.68% / 15.31% / 5.00%`, Axis `55.22% / 44.78%`, Turns `69.36% / 15.20% / 15.45%`
   - `dynamic_wave`: `10190 veh/h`, Fleet `80.37% / 14.83% / 4.80%`, Axis `64.48% / 35.52%`, Turns `70.25% / 14.72% / 15.03%`
3. Chay thu `SumoIntersectionEnv` 3,600s tren ca 4 kich ban (`seed=42`, `obs_shape=(36,)`):
   - `libsumo fallback check`: PASSED (fallback sach ve `traci` voi `RuntimeWarning`)
   - `normal`: `steps=3602 | trips=6839 | collisions=0 | teleports=0 | max_q_m=2188.2 | avg_timeloss=227.02s | bus_co2_g=777311.3 | obs_shape=(36,) | elapsed=154.0s`
   - `peak`: `steps=3602 | trips=7582 | collisions=0 | teleports=0 | max_q_m=3223.0 | avg_timeloss=422.52s | bus_co2_g=1357120.0 | obs_shape=(36,) | elapsed=360.9s`
   - `asym`: `steps=3602 | trips=7117 | collisions=0 | teleports=0 | max_q_m=3072.3 | avg_timeloss=393.02s | bus_co2_g=1055711.3 | obs_shape=(36,) | elapsed=311.5s`
   - `dynamic_wave`: `steps=3602 | trips=7020 | collisions=0 | teleports=0 | max_q_m=3178.3 | avg_timeloss=365.20s | bus_co2_g=1023649.1 | obs_shape=(36,) | elapsed=299.1s`

## 5. Khuyen Nghi & Hanh Dong Tiep Theo (Next Steps)
- De nghi `qa_engineer` va `teamlead` nghiem thu Gate 1 de mo khoa Chang 2 (`rl_engineer` va `qa_engineer`).
