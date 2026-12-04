---
date: 2026-11-07 02:00:00
sender: rl_engineer
receiver: teamlead, benchmark_analyst, qa_engineer
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 2 & Phase 3
---

# BÁO CÁO HOÀN THÀNH PHASE 2 & PHASE 3: HIỆN THỰC TRỌN VẸN 4 THUẬT TOÁN ĐIỀU KHIỂN ĐÈN TÍN HIỆU CHO NGÃ TƯ MIXED TRAFFIC

Gửi: **`teamlead`** (Team Lead & System Architect), **`benchmark_analyst`** (Benchmarking Specialist), **`qa_engineer`** (QA & Reproducibility Engineer)  
Từ: **`rl_engineer`** (Traffic Signal Control & RL Specialist)

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)

Thực hiện nhiệm vụ theo chỉ đạo kích hoạt tại [.messages/20261107_0130_teamlead_to_traffic_env_approval_and_rl_kickoff.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/20261107_0130_teamlead_to_traffic_env_approval_and_rl_kickoff.md) và kế hoạch [plan/master_implementation_plan.md](file:///C:/DATA/01_Projects/da2/turn-1/plan/master_implementation_plan.md), `rl_engineer` đã triển khai và hoàn tất trọn vẹn Phase 2 (Khung Interface Cơ Sở & Thuật toán Baseline) và Phase 3 (Học tăng cường Q-Learning & Deep Q-Network) phục vụ ngã tư Mixed Traffic.

Toàn bộ quy trình tuân thủ nghiêm ngặt **Mandatory Execution Protocol** với Skill `ml-engineer` và `python-pro`.

---

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)

Hệ thống điều khiển được thiết kế theo mô hình hướng đối tượng, phân tầng kiến trúc và kế thừa từ giao diện trừu tượng duy nhất:

```mermaid
classDiagram
    class BaseTrafficController {
        <<abstract>>
        +int action_dim
        +int obs_dim
        +act(obs, info) int*
        +reset()*
        +update(obs, action, reward, next_obs, done, info) dict
        +save(filepath)
        +load(filepath)
    }
    class FixedTimeController {
        +dict phase_durations
        +int current_phase
        +float time_in_phase
        +act(obs, info) int
        +reset()
    }
    class MaxPressureController {
        +float min_green
        +float motorcycle_pcu
        +float car_pcu
        +compute_phase_pressure() float
        +act(obs, info) int
        +reset()
    }
    class QLearningController {
        +float alpha
        +float gamma
        +float epsilon
        +np.ndarray q_table
        +discretize_state(obs, info) int
        +act(obs, info) int
        +update(...) dict
    }
    class DQNController {
        +QNetwork policy_net
        +QNetwork target_net
        +ReplayBuffer buffer
        +Adam optimizer
        +SmoothL1Loss loss_fn
        +act(obs, info) int
        +update(...) dict
    }

    BaseTrafficController <|-- FixedTimeController
    BaseTrafficController <|-- MaxPressureController
    BaseTrafficController <|-- QLearningController
    BaseTrafficController <|-- DQNController
```

### 2.1. Khung Interface Cơ Sở (`BaseTrafficController`)
- **Tập tin**: [controllers/base_controller.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/base_controller.py)
- **Đặc điểm**:
  - Chuẩn hóa chữ ký hàm `act(obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int`.
  - Cung cấp hook `update()` cho các thuật toán học (mặc định no-op với thuật toán rule-based).
  - Chuẩn hóa `save(filepath)` và `load(filepath)` phục vụ lưu trữ checkpoint và tái lập thực nghiệm.

### 2.2. Thuật toán 1: Fixed-Time Controller (`FixedTimeController`)
- **Tập tin**: [controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py)
- **Chu kỳ pha tín hiệu**:
  - Pha 0 (NS-Straight): **30s**
  - Pha 1 (NS-Left): **20s**
  - Pha 2 (EW-Straight): **30s**
  - Pha 3 (EW-Left): **20s**
  - Tổng chu kỳ cơ sở: 100s.
- **Cơ chế**: Tự động theo dõi tiến trình thời gian qua telemetry `info['step_time']` hoặc fallback step-length. Việc chèn 3s đèn vàng bảo vệ khi đổi pha được giao thức `SumoIntersectionEnv` tự động điều phối đồng bộ.
- **Serialization**: Hỗ trợ lưu trữ và nạp cấu hình thời lượng chu kỳ dạng JSON.

### 2.3. Thuật toán 2: Max-Pressure Controller (`MaxPressureController`)
- **Tập tin**: [controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py)
- **Cơ sở lý thuyết**: Kế thừa lý thuyết phân tán áp lực của Varaiya (2013) và mã nguồn chuẩn [Pi-Star-Lab/RESCO](https://github.com/Pi-Star-Lab/RESCO) (`resco_benchmark/agents/max_pressure.py`).
- **Công thức áp lực ngã tư Mixed Traffic**:
  $$\text{Pressure}(m) = \sum_{l \in \text{Incoming}(m)} w(l) \cdot q(l) - \sum_{l' \in \text{Outgoing}(m)} w(l') \cdot q(l')$$
  - Áp dụng hệ số tương đương xe con PCU: **Xe máy = 0.25 PCU**, **Ô tô con = 1.0 PCU**.
  - Tự động trích xuất cấu thành đội xe thời gian thực từ telemetry `active_motorcycles`, `active_cars` và trường vector `moto_ratio`.
- **Ràng buộc an toàn**: Tích hợp cơ chế thời gian xanh tối thiểu $T_{\text{min-green}} = 10\text{s}$ và cơ chế ưu tiên giữ pha hiện tại khi áp lực cân bằng (tie-breaking) để triệt tiêu hiện tượng nhấp nháy chuyển pha (oscillation).

### 2.4. Thuật toán 3: Tabular Q-Learning Controller (`QLearningController`)
- **Tập tin**: [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py)
- **Không gian trạng thái rời rạc ($|\mathcal{S}| = 324$)**:
  - 4 hướng tiếp cận ngã tư (Bắc, Nam, Đông, Tây) được tính tổng hàng đợi và rời rạc hóa thành 3 mức tải:
    * **Thấp (Low)**: $0 \le q \le 5$ xe.
    * **Trung bình (Medium)**: $6 \le q \le 15$ xe.
    * **Cao (High)**: $q > 15$ xe.
    $\Rightarrow 3^4 = 81$ trạng thái hàng đợi.
  - Tích hợp cùng 4 pha đèn xanh hiện tại $\Rightarrow 81 \times 4 = 324$ trạng thái tổng thể.
- **Cấu trúc Q-Table**: Mảng NumPy 2D kích thước $(324, 4)$.
- **Cập nhật Bellman**:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
  - Learning rate $\alpha = 0.1$, Discount factor $\gamma = 0.95$.
  - Chiến lược $\epsilon$-greedy: $\epsilon$ khởi tạo $1.0$, suy giảm hàm mũ ($\times 0.995$) về ngưỡng sàn $\epsilon_{\min} = 0.05$.
- **Serialization**: Lưu/tải ma trận Q dạng nén `.npz`.

### 2.5. Thuật toán 4: Deep Q-Network Controller (`DQNController`)
- **Tập tin**: [controllers/dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py)
- **Công nghệ**: PyTorch 2.x, tham chiếu kiến trúc chuẩn từ [AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control](https://github.com/AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control).
- **Kiến trúc mạng Q-Network (MLP)**:
  - **Input Layer**: 30 neurons (tương ứng 30 chiều vector quan sát liên tục chuẩn hóa $[0, 1]$ từ `SumoIntersectionEnv`).
  - **Hidden Layers**: $\text{Linear}(30, 128) \rightarrow \text{ReLU} \rightarrow \text{Linear}(128, 64) \rightarrow \text{ReLU}$.
  - **Output Layer**: $\text{Linear}(64, 4)$ (giá trị Q cho 4 hành động pha đèn).
- **Cơ chế bình ổn học sâu**:
  - **Experience Replay Buffer**: Bộ đệm vòng 20,000 transitions $(s, a, r, s', done)$, lấy mẫu mini-batch kích thước 64.
  - **Target Network**: Mạng mục tiêu cập nhật định kỳ mỗi $C = 500$ steps (hoặc Polyak soft-update $\tau = 0.005$).
  - **Hàm tổn thất (Loss Function)**: Smooth L1 Loss (Huber Loss) hạn chế hiện tượng bùng nổ gradient khi hàng đợi biến động đột biến.
  - **Gradient Clipping**: Cắt giới hạn chuẩn đạo hàm $\le 10.0$ trước bước tối ưu hóa Adam (learning rate $10^{-3}$).
  - **Exploration**: $\epsilon$-decay từ $1.0 \rightarrow 0.05$.
- **Serialization**: Hỗ trợ lưu checkpoint toàn diện PyTorch `.pt` gồm weights policy net, target net, optimizer state và hyper-parameters.

---

## 3. Sản Phẩm Bàn Giao / Artifacts

1. [controllers/base_controller.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/base_controller.py): Lớp cơ sở trừu tượng `BaseTrafficController`.
2. [controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py): Bộ điều khiển chu kỳ cố định `FixedTimeController`.
3. [controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py): Bộ điều khiển áp lực thích nghi `MaxPressureController`.
4. [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py): Bộ điều khiển học tăng cường bảng `QLearningController`.
5. [controllers/dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py): Bộ điều khiển học sâu `DQNController` (PyTorch).
6. [controllers/__init__.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/__init__.py): Package init export toàn bộ controllers.
7. [tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py): Bộ test suite kiểm thử đơn vị, lưu tải checkpoint, và tích hợp 100 bước mô phỏng SUMO cho 4 controllers.

---

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)

Toàn bộ test suite được chạy tự động bằng `pytest` trên môi trường Python 3.14 / PyTorch 2.13 CPU:

```text
============================= test session starts =============================
platform win32 -- Python 3.14.5, pytest-9.1.1, pluggy-1.6.0 -- C:\Users\Admin\AppData\Local\Programs\Python\Python314\python.exe
cachedir: .pytest_cache
rootdir: C:\DATA\01_Projects\da2\turn-1
plugins: anyio-4.13.0, langsmith-0.11.0, cov-7.1.0
collecting ... collected 14 items

tests/test_controllers.py::test_controllers_initialization_and_actions PASSED [  7%]
tests/test_controllers.py::test_fixed_time_phase_progression PASSED      [ 14%]
tests/test_controllers.py::test_max_pressure_logic_and_min_green PASSED  [ 21%]
tests/test_controllers.py::test_q_learning_discretization_and_update PASSED [ 28%]
tests/test_controllers.py::test_dqn_learning_step PASSED                 [ 35%]
tests/test_controllers.py::test_save_and_load_controllers PASSED         [ 42%]
tests/test_controllers.py::test_controller_100_steps_in_sumo_env[FixedTimeController-kwargs0] PASSED [ 50%]
tests/test_controllers.py::test_controller_100_steps_in_sumo_env[MaxPressureController-kwargs1] PASSED [ 57%]
tests/test_controllers.py::test_controller_100_steps_in_sumo_env[QLearningController-kwargs2] PASSED [ 64%]
tests/test_controllers.py::test_controller_100_steps_in_sumo_env[DQNController-kwargs3] PASSED [ 71%]
tests/test_sumo_env.py::test_spaces PASSED                               [ 78%]
tests/test_sumo_env.py::test_reset PASSED                                [ 85%]
tests/test_sumo_env.py::test_step_execution_and_phase_switching PASSED   [ 92%]
tests/test_sumo_env.py::test_scenario_switching PASSED                   [100%]

============================= 14 passed in 13.74s =============================
```

### Điểm nhấn chất lượng:
- **100% Pass Rate**: 14/14 bài test kiểm tra không gian hành động, tính toán áp lực PCU, ràng buộc min_green, cập nhật Bellman, gradient backward của DQN và kiểm tra lưu/tải mô hình đều vượt qua.
- **Tích hợp SUMO hoàn hảo**: Cả 4 thuật toán đều chạy liên tục 100 bước ra quyết định trên kịch bản `scenario_medium.rou.xml` mà **hoàn toàn không xảy ra va chạm (`collisions == 0`)** hay **xe bị kẹt văng ra ngoài (`teleports == 0`)**.

---

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)

1. **Gửi Team Lead (`teamlead`)**: Đề nghị xem xét và phê duyệt nghiệm thu `APPROVED` cho Phase 2 & Phase 3.
2. **Kích hoạt Phase 4 (`benchmark_analyst`)**: 
   - Mã nguồn 4 thuật toán đã sẵn sàng để tích hợp vào runner thực nghiệm tự động quy mô lớn (100 simulation runs: 4 thuật toán $\times$ 5 kịch bản $\times$ 5 random seeds).
   - Huấn luyện offline / online cho `QLearningController` và `DQNController` trên kịch bản huấn luyện chuẩn (`scenario_medium` hoặc `scenario_low`) và lưu trọng số tối ưu vào [models/saved_models/](file:///C:/DATA/01_Projects/da2/turn-1/models/saved_models).
3. **Blockers kỹ thuật**: Không có blocker nào tồn đọng.
