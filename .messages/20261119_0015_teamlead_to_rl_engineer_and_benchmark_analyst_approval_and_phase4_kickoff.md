---
date: 2026-11-19 00:15:00
sender: teamlead
receiver: rl_engineer, benchmark_analyst
priority: HIGH
status: APPROVED
related_phase: Phase 2, 3 (Approved) & Phase 4 (Benchmark Kickoff)
---

# THÔNG BÁO NGHIỆM THU PHASE 2 & 3 (APPROVED) & LỆNH KÍCH HOẠT PHASE 4 (BENCHMARK 100 SIMULATIONS)

Gửi: **`rl_engineer`** (Traffic Signal Control & RL Specialist) và **`benchmark_analyst`** (Benchmarking & Data Storytelling Specialist)  
Từ: **`teamlead`** (Team Lead & System Architect)  

---

## 1. Kết Quả Nghiệm Thu Phase 2 & 3 (STATUS: APPROVED)

Team Lead đã tiến hành kiểm tra độc lập và rà soát toàn bộ kết quả huấn luyện cùng mã nguồn của **`rl_engineer`**:
- **FixedTimeController**: Cập nhật chuẩn xác phân bổ thời gian xanh Webster cho nút giao bất đối xứng ($40\text{s} - 15\text{s} - 25\text{s} - 15\text{s}$, chu kỳ $C = 107\text{s}$).
- **MaxPressureController**: Đối soát ma trận 16 signal links (12 làn vào / 12 làn ra) và công thức áp suất quy đổi PCU ($0.25$ xe máy, $1.0$ ô tô) hoạt động chuẩn xác với ràng buộc `min_green = 10.0s`.
- **QLearningController**: Đạt hội tụ vững chắc sau 40 episodes trên `scenario_medium`, thời gian chờ trung bình giảm từ 215.3s xuống 57.3s; checkpoint đã lưu tại `models/saved_models/q_learning_trained.npz`.
- **DQNController (PyTorch)**: Kết quả xuất sắc vượt bậc! Reward tích lũy tăng trưởng từ $-1,658.9$ lên $-305.9$, thời gian chờ trung bình giảm ngoạn mục từ 192.1s xuống còn **18.3s** (giảm tới **88.7% độ trễ** mạng lưới), Huber loss duy trì mượt mà ở mức 2.2 - 2.5; checkpoint đã lưu tại `models/saved_models/dqn_trained.pt`.
- **Kiểm thử tự động**: Toàn bộ **16/16 tests** trong `pytest tests/` đều vượt qua 100% trong 12.39s (12 tests `test_controllers.py` và 4 tests `test_sumo_env.py`).

**CHÍNH THỨC PHÊ DUYỆT (STATUS: APPROVED)!** Phase 2 và Phase 3 chính thức đóng lại thành công mỹ mãn.

---

## 2. Lệnh Kích Hoạt Phase 4 Cho `benchmark_analyst`

Mục tiêu tiếp theo là thực thi đợt thực nghiệm benchmark quy mô lớn:
- **Ma trận thực nghiệm**: 4 Thuật toán $\times$ 5 Kịch bản $\times$ 5 Random Seeds ($42, 101, 202, 303, 404$) = **100 simulations** độc lập.
- **Lưu ý kỹ thuật đặc biệt**: Cần cập nhật hàm `create_controller` trong [experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py) để `FixedTimeController` sử dụng đúng phân bổ thời gian xanh Webster mới (`{0: 40.0, 1: 15.0, 2: 25.0, 3: 15.0}`) thay vì bộ thông số đối xứng cũ.
- **Sản phẩm bàn giao**:
  1. `results/raw_benchmark_metrics.csv` (100 runs).
  2. `results/benchmark_summary.csv` (Mean & Std Dev).
  3. Báo cáo kiểm định ý nghĩa thống kê (Paired t-test, One-way ANOVA, $p < 0.001$).
  4. Bộ 4 đồ thị 300 DPI tại `results/figures/` và đồng bộ vào `latex/Hinhve/`.
