---
date: 2026-11-07 00:15:00
sender: teamlead
receiver: all
priority: HIGH
status: IN_PROGRESS
related_phase: Phase 1 & 2
---

# KICKOFF DỰ ÁN: MÔ PHỎNG NGÃ TƯ MIXED TRAFFIC TRÊN SUMO VỚI 4 THUẬT TOÁN ĐIỀU KHIỂN

## 1. Mục Đích & Bối Cảnh
Giảng viên đã giao đề bài nghiên cứu thực nghiệm:
- **Môi trường**: SUMO Simulation với **1 profile ngã tư Mixed Traffic duy nhất** (Xe máy + Ô tô).
- **Kịch bản**: Nhiều kịch bản luồng giao thông khác nhau (Low, Medium, Peak Congested, Asymmetric Rush Hour, Wave Burst).
- **4 Thuật toán điều khiển đèn tín hiệu**:
  1. Fixed-Time (Chu kỳ cố định baseline)
  2. Max-Pressure (Giải thuật thích nghi dựa trên chênh lệch áp lực hàng đợi)
  3. Q-Learning (Reinforcement Learning dạng bảng - Tabular MDP)
  4. Deep Q-Learning (Deep Q-Network với Deep Neural Network & Experience Replay)
- **Đo đạc chỉ số**: Waiting time, Delay, Queue length, Throughput, CO2/Nhiên liệu, Phân phối công bằng.
- **Tài liệu tham khảo**: Thư mục `ref/`, đặc biệt là `ref/github-ref.md` (repos `sumo-rl`, `RESCO`, `AndreaVidali`, `Sumo_intersection_catalog`) và `ref/intersection.gaml`.

---

## 2. Phân Công Nhiệm Vụ Ngay Lập Tức (Immediate Work Breakdown)

### A. Nhiệm vụ cho `traffic_env` (SUMO Mixed Traffic Engineer)
- **Mục tiêu**: Xây dựng profile ngã tư 4 hướng duy nhất chuẩn hóa (`net/intersection.net.xml`) và 5 kịch bản luồng xe (`scenarios/*.rou.xml`).
- **Yêu cầu kỹ thuật cốt lõi**:
  - Dựa trên thông số từ `ref/intersection.gaml`: Ngã tư 4 hướng (Đông - Tây - Nam - Bắc), mỗi hướng 2-3 làn vào, 2-3 làn ra.
  - **Mô phỏng Mixed Traffic**: Bật cờ Sublane Model SUMO `--lateral-resolution 0.8` (hoặc `0.6`).
  - Định nghĩa 2 chủng loại phương tiện chính:
    + `vType_motorcycle`: length=1.9m, width=0.8m, maxSpeed=16.6m/s, minGap=0.5m, latAlignment="sublane", chiếm 70% luồng xe.
    + `vType_car`: length=4.5m, width=1.8m, maxSpeed=16.6m/s, minGap=1.5m, chiếm 30% luồng xe.
  - Đóng gói Gym/Gymnasium Environment wrapper (tham khảo `LucasAlegre/sumo-rl` trong `ref/github-ref.md`).
- **Deadline Checkpoint**: Hoàn thành file mạng lưới và script sinh kịch bản.

### B. Nhiệm vụ cho `rl_engineer` (Control & RL Specialist)
- **Mục tiêu**: Thiết kế module điều khiển chuẩn hóa `controllers/` hỗ trợ 4 thuật toán:
  - `BaseController` (Interface chuẩn: `act(obs)`, `reset()`, `update(...)`)
  - `FixedTimeController`: Chu kỳ xanh NS -> vàng -> xanh EW -> vàng (chu kỳ 90s hoặc tối ưu Webster).
  - `MaxPressureController`: Tính áp lực $P = \sum q_{in} - \sum q_{out}$, chọn pha có áp lực giải tỏa lớn nhất (tham khảo thuật toán từ repo `RESCO`).
  - `QLearningController`: Rời rạc hóa không gian hàng đợi theo bin (Low, Med, High), cập nhật bảng $Q(s, a)$.
  - `DQNController`: PyTorch 2.x MLP, Replay Buffer, Target Network, $\epsilon$-decay (tham khảo `AndreaVidali` và `sumo-rl`).
- **Đặc thù Mixed Traffic**: Xe máy có thể xếp hàng ngang trong cùng 1 làn vật lý, do đó độ dài hàng đợi hoặc density phải đo theo số lượng phương tiện thực tế từ TraCI loop/lane detector.

### C. Nhiệm vụ cho `benchmark_analyst` (Benchmarking Specialist)
- **Mục tiêu**: Xây dựng module runner tự động `experiments/run_benchmark.py`:
  - Cho phép chạy quét ma trận: `4 Algorithms` x `5 Scenarios` x `5 Random Seeds` = 100 mô phỏng.
  - Ghi nhận telemetry từng giây và tổng hợp chỉ số toàn episode:
    + Average Waiting Time ($s$)
    + Average Travel Time / Delay ($s$)
    + Queue Length (Max & Mean)
    + Throughput ($veh/h$)
    + Total CO2 Emission ($g$) & Fuel ($ml$)
  - Viết pipeline xuất báo cáo tự động ra file CSV, biểu đồ PNG (Matplotlib/Seaborn) và bảng so sánh Markdown.

### D. Nhiệm vụ cho `qa_engineer` (QA & Testing)
- **Mục tiêu**: Thiết lập bộ test tự động `tests/`:
  - `test_env_lifecycle.py`: Khởi động SUMO không lỗi, TraCI đóng/mở an toàn, reset không memory leak.
  - `test_controllers.py`: Kiểm tra output của 4 controller đảm bảo hợp lệ trong action space.
  - `test_determinism.py`: Với cùng 1 seed, cùng 1 controller, chỉ số mô phỏng phải trùng khớp 100%.

### E. Nhiệm vụ cho `research_writer` (Academic Documenter)
- **Mục tiêu**:
  - Đối chiếu các bài báo trong `ref/paper/` (như *A Comparative Study of Algorithms for Intelligent Traffic Signal Control*, *Traffic-Signal-Control-with-Deep-Q-Learning-Network-DQN-Algorithm-at-Isolated-Intersection*).
  - Soạn thảo khung lý thuyết: Công thức hóa Max-Pressure, Markov Decision Process (MDP) cho Mixed Traffic, hàm Reward.

---

## 3. Quy Ước Báo Cáo
- Khi hoàn thành từng đầu việc, các thành viên cập nhật kết quả vào file tin nhắn theo định dạng `.messages/[YYYYMMDD_HHMM]_[SENDER]_to_teamlead_[TOPIC].md`.
- Mọi thành viên bắt đầu thực hiện ngay!
