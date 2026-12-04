---
date: 2026-11-30 21:56:30
sender: traffic_env
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1
---

# Phase 1 Bugfix Complete: SumoIntersectionEnv (`env/sumo_env.py`)

## 1. Muc Dich & Boi Canh (Context & Objective)
- Sua triet de 4 nhom loi goc re trong `env/sumo_env.py` ma khong thay doi dac ta mang luoi 5x2 RTOR, ty le re 70/15/15, dong xe 80/15/5, `min_green=15s`, `yellow_time=3s`, hay 4 kich ban (`normal`, `peak`, `asym`, `dynamic_wave`).

## 2. Noi Dung / Chi Tiet Sua Loi (Technical Content & Diff Summary)
Diff summary: `env/sumo_env.py | 323 ++++++++++++++++++++++++++++++++++++++++++++++++++------` (291 insertions, 32 deletions).

1. **Khoa auto-advance cua `<tlLogic>` & dong bo phase SUMO**:
   - Trong `reset()` va trong `step()` (khi chuyen pha vang, chuyen pha xanh, va khi giu pha), goi `self.traci_conn.trafficlight.setPhaseDuration(self.tls_id, 100000.0)` de ngan SUMO tu dong chuyen pha sau duration mac dinh (38s/15s/20s).
   - Bo sung `_sync_phase_from_sumo()` doc `traci_conn.trafficlight.getPhase(self.tls_id)` va doi chieu voi `GREEN_PHASE_TO_ACTION`, dam bao `self.current_action`, `obs[28:32]`, va `info["current_action"]` khop 100% voi pha thuc te cua SUMO.

2. **Do `phase_switch_count` va thoi gian den vang thuc te tu SUMO**:
   - Trong `_execute_micro_step()`, doc `getPhase(self.tls_id)` moi giay: dem `total_yellow_time_s` khi SUMO dang o pha vang (`YELLOW_PHASE_TO_ACTION`) va tang `phase_switch_count` khi chuyen pha thuc te tren SUMO.
   - Xuat vao `info`: `sumo_phase`, `phase_switch_count`, `total_yellow_time_s`, `step_yellow_time_s`, `effective_green_ratio` (`1.0 - total_yellow_time_s / sim_step`).

3. **Khac phuc mat du lieu cho & virtual insertion backlog + an toan `close()`/`__del__`**:
   - Nang `--waiting-time-memory` len `str(max(4000, self.sim_max_time + 400))` (`4000` khi `sim_max_time <= 3600`).
   - Bo sung `_load_scheduled_depart_times()` doc lich `depart` tu `route_file` va `_advance_scheduled_backlog()` theo doi xe tre nhap mang (`_due_not_departed`).
   - Ghi nhan `scheduled_depart` va `depart_delay` cho moi xe trong `_micro_vehicle_records`.
   - Xuat vao `info`: `pending_vehicles` (`getMinExpectedNumber() - len(getIDList())`), `pending_vehicles_end` (so xe den han `depart <= sim_step` nhung chua vao duoc mang), `mean_depart_delay_s`, va `system_avg_wait_s` (bao gom ca `accum_wait`, `depart_delay` cua xe da vao mang va thoi gian cho cua xe dang ket ngoai mang).
   - Sua `close()` dung `getattr(self, "is_running", False)` va `getattr(self, "traci_conn", None)` de khong bao loi khi `__init__` fail som.

4. **Sua don vi nhien lieu (`VAR_FUELCONSUMPTION` trong SUMO la `mg/s`)**:
   - Xuat ca gia tri tho theo don vi `mg` (`step_fuel_*_mg`, `fuel_*_mg`, `inst_fuel_consumption_mg`) va quy doi chinh xac sang `ml` (`step_fuel_*_ml`, `fuel_*_ml`, `inst_fuel_consumption_ml`) theo khoi luong rieng chuan (`_FUEL_DENSITY_MG_PER_ML`: `motorcycle=745.0`, `car=745.0`, `bus=832.0` mg/ml).
   - Giu nguyen cac key `*_ml` de tuong thich nguoc voi `tests/test_sumo_env.py` va `experiments/run_benchmark.py` (tai lieu hoa cho Pha 3 dong bo neu can).

## 3. San Pham Ban Giao / Artifacts
- [env/sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/env/sumo_env.py)

## 4. Bang Chung Kiem Thu / Nghiem Thu (Verification Evidence)

### 4.1. `pytest -v tests/test_sumo_env.py`
```text
============================= test session starts =============================
platform win32 -- Python 3.14.5, pytest-9.1.1, pluggy-1.6.0 -- C:\Users\Admin\AppData\Local\Programs\Python\Python314\python.exe
cachedir: .pytest_cache
rootdir: C:\DATA\01_Projects\da2\turn-1
plugins: anyio-4.13.0, langsmith-0.11.0, cov-7.1.0
collecting ... collected 6 items

tests/test_sumo_env.py::test_spaces PASSED                               [ 16%]
tests/test_sumo_env.py::test_reset PASSED                                [ 33%]
tests/test_sumo_env.py::test_step_execution_and_phase_switching PASSED   [ 50%]
tests/test_sumo_env.py::test_scenario_switching[peak] PASSED             [ 66%]
tests/test_sumo_env.py::test_scenario_switching[asym] PASSED             [ 83%]
tests/test_sumo_env.py::test_scenario_switching[dynamic_wave] PASSED     [100%]

============================== 6 passed in 4.58s ==============================
```

### 4.2. Gate 1 Verification (300s `peak` scenario, consecutive `env.step(0)`, switching, early `close()`)
```text
GATE1_HOLD_PHASE0: steps= 60 mismatches= 0
  t=40s: sumo_phase=0, action=0, switches=0, eff_green=1.0, backlog=3, depart_delay=1.53, sys_wait=2.2, fuel_mg=659223.36, fuel_ml=867.75
  t=100s: sumo_phase=0, action=0, switches=0, eff_green=1.0, backlog=2, depart_delay=1.57, sys_wait=11.71, fuel_mg=1073254.35, fuel_ml=1416.58
  t=250s: sumo_phase=0, action=0, switches=0, eff_green=1.0, backlog=5, depart_delay=1.55, sys_wait=39.82, fuel_mg=1975016.22, fuel_ml=2601.76
  t=300s: sumo_phase=0, action=0, switches=0, eff_green=1.0, backlog=6, depart_delay=1.55, sys_wait=50.27, fuel_mg=2120115.72, fuel_ml=2785.05
GATE1_SWITCH_TEST: t= 77 switches= 4 yellow_s= 12.0 eff_green= 0.8442 sumo_phase= 0 action= 0
GATE1_EARLY_CLOSE: OK
```

### 4.3. `ruff check --select E,F,W env/sumo_env.py`
- 0 `F` (Pyflakes) / `W` (Warning) errors; chi con 22 `E501` (> 88 chars).

## 5. Khuyen Nghi & Hanh Dong Tiep Theo (Next Steps)
- De nghi `qa_engineer` va `teamlead` nghiem thu Gate 1 cho Pha 1.
- Luu y cho Pha 3 (`benchmark_analyst`): `env/sumo_env.py` hien xuat ca `*_mg` va `*_ml` (da quy doi chinh xac tu `mg/s` theo ty trong xang/dau) cung voi `phase_switch_count`, `total_yellow_time_s`, `effective_green_ratio`, `pending_vehicles_end`, `mean_depart_delay_s`, `system_avg_wait_s`.
