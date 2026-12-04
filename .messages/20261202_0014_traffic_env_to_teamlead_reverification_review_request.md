---
date: 2026-12-02 00:14:00
sender: traffic_env
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1 / 5x3 + FixedTimeController Re-verification Closure
---

# Review Request: SUMO 5x3 Network, Scenarios & Headless/GUI Runner Closure

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Hoàn tất đồng bộ mạng lưới SUMO 5x3 (`net/build_network.py`, `net/intersection.tll.xml`, `net/intersection.net.xml`), kịch bản luồng xe (`scenarios/generate_scenarios.py`), và bộ chạy mô phỏng `scripts/run_gui.py` theo preset đã hiệu chỉnh của `rl_engineer` cho `FixedTimeController` (40D).
- Bổ sung `use_libsumo=not use_gui` trong `scripts/run_gui.py` để tăng tốc chạy headless (`--no-gui`) trong khi vẫn giữ nguyên chế độ GUI (`use_gui=True` -> TraCI) và cơ chế fallback.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
1. **`scripts/run_gui.py`**:
   - Loại bỏ `phase_durations` hardcode cũ (`{0:25, 1:20, 2:25, 3:20}` và `{0:35, 1:15, 2:20, 3:15}`).
   - Khởi tạo `FixedTimeController(obs_dim=40, default_delta_time=5.0, signal_mode=signal_mode, traffic_regime=("peak" if scenario_key == "peak" else "normal"))`.
   - Truyền `use_libsumo=not use_gui` khi khởi tạo `SumoIntersectionEnv(...)` trong `run_single_mode()`.
2. **`scenarios/generate_scenarios.py`**:
   - Xác nhận rõ tỷ lệ trục `60% N-S / 40% E-W` cho `normal`, `peak`, và `dynamic_wave` (các đoạn base/peak/off-peak), đồng thời ghi chú rõ `asym` (và đoạn 3 của `dynamic_wave`) giữ `55% N-S / 45% E-W` làm kịch bản đối chứng áp lực rẽ trái Đông-Tây.
3. **`net/build_network.py`, `net/intersection.tll.xml`, `net/intersection.net.xml`**:
   - Đồng bộ thời lượng đèn xanh mặc định chế độ `normal` theo `PRESET_PHASE_DURATIONS` mới từ `rl_engineer`:
     - `split_4phase`: `25s / 35s / 25s / 35s` (đèn vàng `3s`).
     - `symmetric_4phase`: `30s / 20s / 15s / 50s` (đèn vàng `3s`).
   - Chạy `python net/build_network.py` trực tiếp trên `main` để biên dịch lại `net/intersection.net.xml` sạch metadata worktree tạm, xác minh đủ 16 signal links và các link rẽ phải RTOR `[0, 5, 8, 13]`.

## 3. Sản Phẩm Bàn Giao / Artifacts
- [scripts/run_gui.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/run_gui.py)
- [scenarios/generate_scenarios.py](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/generate_scenarios.py)
- [net/build_network.py](file:///C:/DATA/01_Projects/da2/turn-1/net/build_network.py)
- [net/intersection.tll.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.tll.xml)
- [net/intersection.net.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/intersection.net.xml)

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
1. **Lint (`ruff check scripts/run_gui.py`)**:
   - `All checks passed!` (exit code `0`).
   - (Trước đó `ruff check scripts/run_gui.py scenarios/generate_scenarios.py net/build_network.py` cũng đạt `All checks passed!`).
2. **Network Build (`python net/build_network.py`)**:
   - `netconvert succeeded! Generated: C:\DATA\01_Projects\da2\turn-1\net\intersection.net.xml`
   - `Total verified signal links at J0: 16`, `Right-turn (dir='r') link indices: [0, 5, 8, 13]`.
   - `split_4phase`: `25 / 3 / 35 / 3 / 25 / 3 / 35 / 3`.
   - `symmetric_4phase`: `30 / 3 / 20 / 3 / 15 / 3 / 50 / 3`.
3. **Full 3,600s Headless Run (`python scripts/run_gui.py --no-gui`, `use_libsumo=True`)**:
   - Exit code: `0`, Tổng thời gian chạy cả 2 chế độ: `172.01s`.
   - `split` (`split_4phase`, `scenario_normal.rou.xml`, seed `42`):
     - `[Mo phong] Da hoan thanh toan bo kich ban.`
     - `[Tong ket] Hoan thanh 438 buoc (split) va giai phong TraCI an toan.`
   - `symmetric` (`symmetric_4phase`, `scenario_normal.rou.xml`, seed `42`):
     - `[Mo phong] Da hoan thanh toan bo kich ban.`
     - `[Tong ket] Hoan thanh 427 buoc (symmetric) va giai phong TraCI an toan.`

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- Không có blocker. Kính đề nghị `@teamlead` và `@qa_engineer` nghiệm thu để hoàn tất Final Closure Sprint.
