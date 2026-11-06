# KẾ HOẠCH TRIỂN KHAI TOÀN DIỆN (MASTER IMPLEMENTATION PLAN)
## MÔ PHỎNG NGÃ TƯ GIAO THÔNG HỖN HỢP (MIXED TRAFFIC) TRÊN SUMO VỚI 4 THUẬT TOÁN ĐIỀU KHIỂN ĐÈN TÍN HIỆU

> **Dự án**: Nghiên cứu & Thực nghiệm Điều khiển Tín hiệu Giao thông Ngã tư Hỗn hợp (Mixed Traffic Signal Control)  
> **Môi trường mô phỏng**: SUMO (Simulation of Urban MObility)  
> **Cấu hình hình học**: 1 Profile ngã tư duy nhất (Single 4-Way Intersection Profile)  
> **Kịch bản**: 5 kịch bản lưu lượng đa dạng (Low, Balanced Medium, Congested Peak, Asymmetric Rush Hour, Wave Burst)  
> **Thuật toán so sánh**: Fixed-Time, Max-Pressure, Tabular Q-Learning, Deep Q-Network (DQN)  
> **Kênh trao đổi & giao tiếp nội bộ**: Folder `.messages/`  
> **Vai trò điều phối**: `team-lead`  

---

## 1. TỔNG QUAN YÊU CẦU & MỤC TIÊU KỸ THUẬT

### 1.1. Yêu Cầu Từ Giảng Viên
1. **Hạ tầng mô phỏng**: Sử dụng phần mềm SUMO (kết hợp Python TraCI / Libsumo).
2. **Profile ngã tư duy nhất (Single Intersection Profile)**: Thiết kế 1 nút giao 4 hướng (4-way intersection) đặc trưng cho đô thị Việt Nam với luồng giao thông hỗn hợp (**Mixed Traffic**).
3. **Đặc thù Mixed Traffic**: Mô hình hóa sự tương tác giữa **Xe máy (Motorcycles - ~70%)** và **Ô tô (Passenger Cars - ~30%)**. Kích hoạt cơ chế **Sublane Model** trong SUMO để phản ánh đúng hiện thực xe máy len lỏi, đi song song trong cùng làn đường.
4. **Đa dạng kịch bản (Multi-Scenarios)**: Kiểm thử 4 thuật toán trên các mức lưu lượng từ thấp, trung bình, cao điểm kẹt xe, dòng xe bất đối xứng và xung kích đột ngột.
5. **4 Thuật toán điều khiển**:
   - **Fixed-Time Control**: Điều khiển chu kỳ đèn cố định (Baseline kinh điển).
   - **Max-Pressure Control**: Điều khiển thích nghi phi tham số dựa trên chênh lệch áp lực hàng đợi đến / đi (Heuristic / Classic Adaptive).
   - **Q-Learning**: Học tăng cường dạng bảng (Tabular Reinforcement Learning) với không gian trạng thái rời rạc.
   - **Deep Q-Learning (DQN)**: Học tăng cường sâu với mạng nơ-ron xấp xỉ hàm giá trị $Q(s, a)$, Experience Replay Buffer và Target Network.
6. **Đo đạc & Đánh giá định lượng**: Ghi nhận toàn diện các bộ chỉ số đo lường hiệu năng giao thông, khí thải môi trường và tính công bằng giữa các hướng di chuyển.

### 1.2. Khai Thác Toàn Diện Tài Liệu Tham Khảo (Repo GitHub & Papers trong `ref/`)
- Dựa trên [github-ref.md](file:///C:/DATA/01_Projects/da2/turn-1/ref/github-ref.md):
  - **`LucasAlegre/sumo-rl`**: Tận dụng thiết kế Gym/Gymnasium Environment wrapper chuẩn mực, kết nối TraCI trích xuất metrics sạch sẽ, module kiểm thử test suite.
  - **`Pi-Star-Lab/RESCO` (NeurIPS 2021)**: Tham khảo triển khai thuật toán **Max-Pressure** chuẩn lý thuyết (`resco_benchmark/agents/max_pressure.py`), thuật toán Fixed-Time và giao thức benchmark đa seed.
  - **`AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control`**: Tham khảo kiến trúc mạng DQN điều khiển ngã tư 4 hướng, Experience Replay, hàm loss Huber và cơ chế gom pha vàng bảo đảm an toàn.
  - **`chirayu08/dql-traffic-signal` & `RituPande/DQL-TSC`**: Tham khảo phương pháp rời rạc hóa không gian trạng thái cho **Tabular Q-Learning** và cấu hình reward function.
  - **`pagand/Eco-Light`**: Kế thừa module trích xuất lượng phát thải $\text{CO}_2$ và tiêu thụ nhiên liệu HBEFA phân rã theo nhóm phương tiện (xe máy vs ô tô con).
  - **`bmetrafficlab/Sumo_intersection_catalog`** & **`ref/intersection.gaml`**: Trích xuất kích thước hình học ngã tư 4 hướng chuẩn, tỉ lệ xe máy/ô tô (70/30), chiều dài xe máy 1.9m, ô tô 4.5m và phân bổ rẽ (thẳng 40%, rẽ trái 20%, rẽ phải 40%).
  - **`RoadwayVR/SUMO-Traffic-Simulator-Tutorial` & `eclipse/sumo`**: Tài liệu hướng dẫn chính thức về dựng mạng lưới bằng `netedit`, sinh luồng xe bằng `randomTrips.py`/`duarouter` và điều khiển qua `traci_tls`.

```mermaid
flowchart TD
    subgraph SUMO_Env["SUMO Mixed Traffic Environment (Single 4-Way Profile)"]
        Sublane["Sublane Model (--lateral-resolution 0.8)"]
        VehTypes["Mixed Fleet: 70% Motorcycle + 30% Car"]
        Scenarios["5 Scenarios (Low, Med, Peak, Asym, Wave)"]
    end

    subgraph Controllers["4 Traffic Control Algorithms"]
        FT["1. Fixed-Time (Webster Baseline)"]
        MP["2. Max-Pressure (Queue Differential)"]
        QL["3. Tabular Q-Learning (Discretized MDP)"]
        DQN["4. Deep Q-Learning (PyTorch DQN + Replay)"]
    end

    subgraph Metrics_Engine["Telemetry & Benchmarking Engine"]
        WTime["Average Waiting Time (s)"]
        Queue["Queue Length (Veh & Meters)"]
        Delay["Travel Time Delay (s)"]
        Throughput["Throughput (Veh/hour)"]
        Emissions["CO2 Emissions & Fuel Consumption"]
        Fairness["Queue Fairness Across Approaches"]
    end

    SUMO_Env --> Controllers
    Controllers --> SUMO_Env
    SUMO_Env --> Metrics_Engine
```

---

## 2. CƠ CẤU ĐỘI NGŨ CHUYÊN TRÁCH, PHÂN BỔ GLOBAL SKILLS & ÁNH XẠ REPOSITORIES

Để bảo đảm chất lượng đồ án ở mức cao nhất, đội ngũ được phân chia thành 6 thành viên chuyên trách với năng lực chuyên biệt, kế thừa các **Global Skills** tối ưu từ `AGENTS.md` và ánh xạ trực tiếp đến các kho mã nguồn hàng đầu trong `ref/github-ref.md`.

| Mã Định Danh | Vai Trò (Role) | Chuyên Môn Chính | Global Skills Chỉ Định (Từ `AGENTS.md`) | Repositories Tham Chiếu Trực Tiếp (Từ `ref/github-ref.md`) | Trách Nhiệm Chi Tiết |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`teamlead`** | **Team Lead & System Architect** | Quản trị dự án, thiết kế kiến trúc hệ thống, tích hợp module & nghiệm thu | `agent-orchestration-multi-agent-optimize`<br>`workflow-patterns`<br>`track-management`<br>`architecture-decision-records`<br>`code-review-excellence` | Toàn bộ danh mục repo (Giám sát thiết kế kiến trúc) | - Lập kế hoạch tổng thể, chia sprint, quản lý track theo `track-management`.<br>- Lập và duy trì các Architecture Decision Records (ADRs).<br>- Code review nghiêm ngặt theo `code-review-excellence` trước khi duyệt `APPROVED`.<br>- Đảm bảo thỏa mãn 100% yêu cầu của Giảng viên. |
| **`traffic_env`** | **SUMO Mixed Traffic Engineer** | Thiết kế mạng lưới SUMO, mô hình hóa Mixed Traffic & tạo kịch bản luồng xe | `python-pro`<br>`architecture-patterns`<br>`python-performance-optimization`<br>`uv-package-manager` | 1. **`bmetrafficlab/Sumo_intersection_catalog`**<br>2. **`LucasAlegre/sumo-rl`**<br>3. **`eclipse/sumo`** (traci_tls)<br>4. **`RoadwayVR/SUMO-Traffic-Simulator-Tutorial`** | - Dựng `net/intersection.net.xml` ngã tư 4 hướng duy nhất chuẩn hóa dựa trên `Sumo_intersection_catalog`.<br>- Cấu hình Sublane Model (`--lateral-resolution 0.8`) cho xe máy len lỏi dựa trên `sumo-rl`.<br>- Thiết lập 5 kịch bản luồng xe (`scenarios/*.rou.xml`) bằng `duarouter` & `randomTrips.py`.<br>- Tối ưu hóa hiệu năng giao tiếp TraCI / Libsumo bằng `python-performance-optimization`. |
| **`rl_engineer`** | **Traffic Signal Control & RL Specialist** | Thuật toán điều khiển đèn tín hiệu (Cổ điển & Học máy RL/DRL) | `ml-engineer`<br>`python-pro`<br>`async-python-patterns`<br>`debugging-strategies` | 1. **`Pi-Star-Lab/RESCO`** (NeurIPS 2021)<br>2. **`AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control`**<br>3. **`chirayu08/dql-traffic-signal`** & **`RituPande/DQL-TSC`**<br>4. **`LucasAlegre/sumo-rl`** | - Hiện thực **Fixed-Time** & **Max-Pressure** kế thừa trực tiếp từ `Pi-Star-Lab/RESCO`.<br>- Hiện thực **Deep Q-Learning (DQN)** (PyTorch, Replay Buffer, Target Network, Huber Loss) dựa trên `AndreaVidali`.<br>- Hiện thực **Tabular Q-Learning** (rời rạc hóa không gian trạng thái) dựa trên `chirayu08` và `sumo-rl`.<br>- Áp dụng `debugging-strategies` chẩn đoán hiện tượng phân kỳ loss và giá trị Q. |
| **`benchmark_analyst`** | **Benchmarking & Data Storytelling Specialist** | Thực nghiệm quy mô lớn, trích xuất TraCI, thống kê & trực quan hóa | `data-storytelling`<br>`data-engineering-data-pipeline`<br>`data-scientist`<br>`data-quality-frameworks` | 1. **`Pi-Star-Lab/RESCO`** (Benchmark protocol)<br>2. **`pagand/Eco-Light`**<br>3. **`LucasAlegre/sumo-rl`** (CSV logger) | - Thiết lập runner chạy batch tự động: 4 thuật toán x 5 kịch bản x 5 seeds = 100 runs.<br>- Thu thập 6 nhóm chỉ số định lượng chuẩn hóa theo giao thức của `RESCO`.<br>- Trích xuất dữ liệu phát thải khí nhà kính $\text{CO}_2$ & tiêu thụ nhiên liệu HBEFA phân rã theo nhóm xe từ `pagand/Eco-Light`.<br>- Áp dụng `data-scientist` thực hiện kiểm định ý nghĩa thống kê (ANOVA, t-test, confidence intervals) và `data-quality-frameworks` làm sạch số liệu. |
| **`qa_engineer`** | **QA & Reproducibility Engineer** | Kiểm thử tự động, tính tất định (Determinism), code review & bảo đảm không lỗi | `python-testing-patterns`<br>`code-reviewer`<br>`test-automator`<br>`error-detective` | 1. **`LucasAlegre/sumo-rl`** (`tests/`)<br>2. **`Pi-Star-Lab/RESCO`** (assertions & validation) | - Viết bộ test `pytest` tự động dựa trên test suite của `sumo-rl`.<br>- Kiểm tra tính tất định theo seed (Reproducibility 100%).<br>- Sử dụng `error-detective` giám sát log SUMO để bắt kịp thời các lỗi va chạm (collisions), xe bị kẹt (deadlock) hoặc xe bị teleport. |
| **`research_writer`** | **Academic Research, LaTeX & Quality Gate Specialist** | Khảo sát tài liệu tham khảo, soạn thảo đồ án chuẩn LaTeX (`latex/`), kiểm soát chất lượng văn phong chống AI Slop (Anti AI Slop & Human-Like Writing) | `docs-architect`<br>`reference-builder`<br>`paper-latex-review`<br>`humanizer`<br>`viet-ai-detector`<br>`multilingual-ai-human-text-detection` | 1. Toàn bộ bài báo trong **`ref/paper/`**<br>2. Toàn bộ repo trong **`ref/github-ref.md`** | - Soạn thảo toàn bộ nội dung đồ án trực tiếp trên template LaTeX trong thư mục `latex/` (`DoAn.tex`, `Chuong/*.tex`, `Danh_sach_tai_lieu_tham_khao.bib`).<br>- Áp dụng triệt để `humanizer` để loại bỏ toàn bộ dấu hiệu AI Slop, viết văn phong tự nhiên, học thuật, thực chất như một nhà nghiên cứu người thật.<br>- Sử dụng `viet-ai-detector` và `multilingual-ai-human-text-detection` để rà quét và đảm bảo văn bản tiếng Việt và tóm tắt tiếng Anh không bị nhận diện là AI-generated.<br>- Tích hợp trích dẫn BibTeX IEEE chuẩn xác từ các bài báo trong `ref/paper/` và các repo trong `ref/github-ref.md`. |

---

## 3. QUY TẮC LÀM VIỆC & TRAO ĐỔI NỘI BỘ QUA THƯ MỤC `.messages/`

Hệ thống giao tiếp nội bộ tuân thủ nghiêm ngặt [PROTOCOL.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/PROTOCOL.md) và [TEAM_ROSTER.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/TEAM_ROSTER.md):

### 3.1. Quy Ước Tin Nhắn
- **Thư mục lưu trữ**: Mọi thông điệp, yêu cầu, phản hồi và kết quả kiểm thử bắt buộc phải tạo file trong thư mục `.messages/`.
- **Cú pháp tên file**:
  ```
  .messages/[YYYYMMDD_HHMM]_[SENDER]_to_[RECEIVER]_[TOPIC].md
  ```
- **Metadata Header bắt buộc**: Mỗi tin nhắn phải có YAML frontmatter ghi rõ ngày giờ, người gửi, người nhận, độ ưu tiên (`LOW`, `NORMAL`, `HIGH`, `URGENT`) và trạng thái (`PROPOSAL`, `IN_PROGRESS`, `BLOCKED`, `REVIEW_REQUEST`, `APPROVED`, `COMPLETED`).

### 3.2. Chu Trình Phê Duyệt & Chuyển Giao (Review Gatekeeper Workflow)
```mermaid
sequenceDiagram
    participant TL as teamlead
    participant TE as traffic_env
    participant RL as rl_engineer
    participant BA as benchmark_analyst
    participant QA as qa_engineer

    TL->>TE: Giao nhiệm vụ dựng Net & Scenarios
    TE->>TL: Nộp file Net & Gym Env (REVIEW_REQUEST)
    QA->>TE: Chạy Pytest kiểm tra TraCI & Sublane
    QA-->>TL: Test PASS
    TL->>RL: Duyệt & Kích hoạt triển khai 4 Controllers
    RL->>TL: Nộp code 4 thuật toán (REVIEW_REQUEST)
    QA->>RL: Kiểm tra tính hội tụ & Action Space
    TL->>BA: Kích hoạt Batch Benchmarking (100 runs)
    BA->>TL: Báo cáo kết quả số liệu & Biểu đồ
```

---

## 4. THIẾT KẾ KỸ THUẬT CHI TIẾT (TECHNICAL SPECIFICATIONS)

### 4.1. Profile Ngã Tư Mixed Traffic Duy Nhất (`net/intersection.net.xml`)
- **Hình học ngã tư**: Nút giao 4 nhánh (Bắc, Nam, Đông, Tây) vuông góc.
- **Quy mô làn đường**:
  - Mỗi nhánh vào (Inflow approach): 3 làn xe x 100m.
    - Làn 0 (ngoài cùng bên phải): Cho phép đi thẳng và rẽ phải.
    - Làn 1 (ở giữa): Đi thẳng.
    - Làn 2 (trong cùng bên trái): Cho phép rẽ trái và đi thẳng.
  - Mỗi nhánh ra (Outflow approach): 2 làn xe x 100m.
- **Cấu hình Mixed Traffic (Sublane Model)**:
  - Bật tham số SUMO: `--lateral-resolution 0.8` (cho phép chia tách làn đường thành các dải phụ).
  - Phân loại phương tiện (`vType`):
    - `motorcycle`: dài 1.9m, rộng 0.8m, maxSpeed 16.6m/s (60 km/h), minGap 0.5m, acc 2.5m/s², dec 4.5m/s², `latAlignment="sublane"`. Tỷ lệ chiếm **70%**.
    - `passenger_car`: dài 4.5m, rộng 1.8m, maxSpeed 16.6m/s, minGap 1.5m, acc 2.0m/s², dec 4.0m/s², `latAlignment="center"`. Tỷ lệ chiếm **30%**.
  - Hành vi rẽ dựa trên `ref/intersection.gaml`: 40% Đi thẳng, 40% Rẽ phải, 20% Rẽ trái.

### 4.2. 5 Kịch Bản Lưu Lượng Giao Thông (Scenarios)
1. **Scenario 1 - Lưu lượng thấp (Off-Peak / Low Flow)**: Tổng lưu lượng ~600 xe/giờ phân bổ đều 4 hướng.
2. **Scenario 2 - Lưu lượng trung bình cân bằng (Balanced Medium)**: Tổng lưu lượng ~1,400 xe/giờ phân bổ đều 4 hướng.
3. **Scenario 3 - Giờ cao điểm / Ùn tắc (Congested Peak)**: Tổng lưu lượng ~2,400 xe/giờ, vượt quá năng lực thoát tự nhiên, hàng đợi tích tụ nhanh.
4. **Scenario 4 - Bất đối xứng / Hướng tâm trục chính (Asymmetric Rush Hour)**: Trục Bắc - Nam chiếm 80% lưu lượng (1,600 xe/giờ), trục Đông - Tây chỉ chiếm 20% (400 xe/giờ).
5. **Scenario 5 - Luồng xe xung kích / Sóng phương tiện (Wave Burst)**: Lưu lượng nền trung bình xen kẽ các đợt bùng nổ phương tiện đột biến trong khoảng thời gian ngắn (mô phỏng tan tầm/đèn giao thông phía trước xả xe).

### 4.3. Mô Hình Hóa 4 Thuật Toán Điều Khiển

#### A. Thuật toán 1: Fixed-Time Control (Baseline Cố Định)
- **Cơ chế**: Luân chuyển tuần tự các pha với thời gian xanh cố định định trước.
- **Pha đèn**: 4 pha chính (Pha 1: Xanh thẳng NS -> Pha 2: Xanh rẽ trái NS -> Pha 3: Xanh thẳng EW -> Pha 4: Xanh rẽ trái EW).
- **Thời gian chuyển pha**: Đèn vàng 3s bảo đảm an toàn trước khi đổi pha xanh.
- **Tính toán chu kỳ**: Tính toán chu kỳ chuẩn tối ưu theo công thức Webster cho kịch bản trung bình làm mốc đối chứng.

#### B. Thuật toán 2: Max-Pressure Control (Điều Khiển Áp Lực Hàng Đợi)
- **Cơ chế**: Tại mỗi bước ra quyết định (mỗi 5 hoặc 10 giây), thuật toán tính "áp lực" (Pressure) của từng pha đèn giao thông $m$:
  $$P_m = \sum_{l \in In(m)} w(l) \cdot q(l) - \sum_{l' \in Out(m)} w(l') \cdot q(l')$$
  Trong đó $q(l)$ là số lượng phương tiện trên làn vào $l$, $q(l')$ là số lượng phương tiện trên làn ra $l'$.
- **Đặc thù Mixed Traffic**: Vì xe máy chiếm diện tích nhỏ hơn ô tô, hàm trọng số $w(l)$ được chuẩn hóa theo hệ số quy đổi tương đương xe con (PCU - Passenger Car Unit: Xe máy = 0.25 PCU, Ô tô = 1.0 PCU).
- **Hành động**: Chọn pha đèn $m^* = \arg\max_m P_m$ (áp lực giải tỏa cực đại). Nếu pha chọn khác pha hiện tại, kích hoạt chu kỳ đèn vàng 3s.

#### C. Thuật toán 3: Tabular Q-Learning (RL Dạng Bảng)
- **Markov Decision Process (MDP)**:
  - **State ($s$)**: Rời rạc hóa số lượng xe chờ trên 4 hướng vào thành 3 mức cho mỗi hướng: Thấp (0-5 xe), Trung bình (6-15 xe), Cao (>15 xe). Tổng số trạng thái rời rạc $3^4 = 81$ trạng thái kết hợp với 4 pha hiện tại $\Rightarrow 324$ trạng thái.
  - **Action ($a$)**: Chọn 1 trong 4 pha xanh tiếp theo (thực thi tối thiểu 10s).
  - **Reward ($r$)**: Âm tổng thời gian chờ tích lũy và hàng đợi:
    $$r_t = - \sum_{i \in \text{lanes}} (q_i + 0.1 \cdot w_i)$$
  - **Q-Update**:
    $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
  - Chiến lược $\epsilon$-greedy với decay từ 1.0 xuống 0.05.

#### D. Thuật toán 4: Deep Q-Learning (DQN)
- **State Space**: Vector liên tục kích thước $N$:
  - Mật độ xe (Density) và độ dài hàng đợi (Queue length) trên từng làn tiếp cận (chuẩn hóa về $[0, 1]$).
  - Tỷ lệ xe máy / ô tô hiện diện trên các làn.
  - One-hot vector biểu diễn pha đèn hiện tại.
  - Thời gian trôi qua kể từ lần đổi pha gần nhất.
- **Action Space**: 4 pha đèn khả dụng.
- **Mạng nơ-ron (DQN Architecture)**:
  - Input Layer: Kích thước State vector.
  - Hidden Layers: 2 Fully-Connected layers (128 units, 64 units) với kích hoạt ReLU.
  - Output Layer: 4 giá trị $Q(s, a)$ tương ứng 4 pha đèn.
- **Kỹ thuật chống mất ổn định**:
  - **Experience Replay Buffer**: Lưu trữ $10,000$ transitions $(s, a, r, s', done)$, lấy mẫu ngẫu nhiên mini-batch $64$.
  - **Target Network**: Cập nhật chậm trọng số sau mỗi $C = 500$ steps ($\theta^- \leftarrow \theta$).
  - **Loss Function**: Smooth L1 (Huber Loss) để chống gradient nổ khi lưu lượng biến động đột ngột.

### 4.4. Hệ Thống Đo Đạc Chỉ Số Định Lượng (Metrics Engine)
Để có kết quả khách quan và khoa học, toàn bộ 4 thuật toán sẽ được đo đạc song song thông qua TraCI:
1. **Average Waiting Time ($s$)**: Thời gian chờ trung bình của phương tiện (tốc độ $< 0.1$ m/s).
2. **Average Travel Time / Delay ($s$)**: Thời gian di chuyển thực tế so với thời gian di chuyển lý tưởng ở vận tốc tối đa.
3. **Queue Length (xe & mét)**: Số lượng xe và chiều dài mét hàng đợi cực đại và trung bình trên từng làn.
4. **Intersection Throughput ($veh/h$)**: Tổng số phương tiện thoát khỏi ngã tư thành công trong 1 giờ mô phỏng.
5. **Khí thải & Tiêu thụ năng lượng (Emissions & Fuel)**:
   - Tổng lượng phát thải $\text{CO}_2$ ($g$)
   - Lượng nhiên liệu tiêu thụ ($ml$) trích xuất từ mô hình HBEFA của SUMO.
6. **Chỉ số công bằng (Fairness / Starvation Index)**: Độ lệch chuẩn thời gian chờ giữa các nhánh đường (tránh hiện tượng thuật toán ưu tiên nhánh đông mà bỏ quên nhánh vắng).

---

## 5. LỘ TRÌNH TRIỂN KHAI THEO GIAI ĐOẠN (PHASED ROADMAP)

```mermaid
gantt
    title Lộ Trình Triển Khai Mô Phỏng SUMO Mixed Traffic (6 Phases)
    dateFormat  YYYY-MM-DD
    section Phase 1: Setup & Net
    Dựng Profile Ngã Tư & Mixed Traffic        :p1_1, 2026-11-07, 1d
    Sinh 5 Kịch Bản Lưu Lượng                 :p1_2, after p1_1, 1d
    Đóng gói Gym Env (sumo-rl bridge)          :p1_3, after p1_2, 1d
    section Phase 2: Baselines
    Khung BaseTrafficController                :p2_1, after p1_3, 1d
    Hiện thực Fixed-Time & Max-Pressure        :p2_2, after p2_1, 1d
    section Phase 3: RL Agents
    Hiện thực Tabular Q-Learning               :p3_1, after p2_2, 1d
    Hiện thực Deep Q-Learning (PyTorch DQN)    :p3_2, after p3_1, 2d
    section Phase 4: Training & Bench
    Huấn luyện Q-Learning & DQN                :p4_1, after p3_2, 2d
    Chạy Batch Benchmarking (100 runs)         :p4_2, after p4_1, 1d
    section Phase 5: Metrics & Viz
    Trích xuất Data & Vẽ Biểu Đồ So Sánh       :p5_1, after p4_2, 1d
    section Phase 6: Deliverables
    Báo Cáo Học Thuật & Hoàn Thiện Code        :p6_1, after p5_1, 2d
```

### Chi Tiết Từng Giai Đoạn

#### **Phase 1: Dựng Môi Trường SUMO & Hồ Sơ Ngã Tư Mixed Traffic**
- **Thành viên chủ trì**: `traffic_env`, phối hợp cùng `qa_engineer`.
- **Đầu ra (Deliverables)**:
  - File mạng lưới chuẩn: `net/intersection.net.xml`.
  - Cấu hình phương tiện: `net/mixed_vehicles.add.xml` (Xe máy 70%, Ô tô 30%).
  - 5 file kịch bản: `scenarios/scenario_low.rou.xml`, `scenario_medium.rou.xml`, `scenario_peak.rou.xml`, `scenario_asym.rou.xml`, `scenario_burst.rou.xml`.
  - File cấu hình SUMO: `intersection.sumocfg` kèm cờ sublane `--lateral-resolution 0.8`.
  - Module môi trường: `env/sumo_env.py` (Gymnasium API tương thích `sumo-rl`).
- **QA Gate**: Chạy SUMO GUI kiểm tra trực quan xe máy di chuyển len lỏi trong làn, các pha rẽ không bị va chạm/kẹt cứng (deadlock).

#### **Phase 2: Khung Điều Khiển Chung & Thuật Toán Baseline (Fixed-Time, Max-Pressure)**
- **Thành viên chủ trì**: `rl_engineer`, phối hợp cùng `traffic_env`.
- **Đầu ra (Deliverables)**:
  - `controllers/base_controller.py`: Interface trừu tượng chuẩn hóa.
  - `controllers/fixed_time.py`: Bộ điều khiển chu kỳ cố định có pha vàng chuyển tiếp.
  - `controllers/max_pressure.py`: Bộ điều khiển áp lực thích nghi theo chênh lệch hàng đợi.
- **QA Gate**: Unit test xác nhận hai bộ điều khiển ra quyết định ổn định, không nảy sinh lỗi TraCI trong 3,600s mô phỏng.

#### **Phase 3: Hiện Thực Thuật Toán Học Tăng Cường (Q-Learning & Deep Q-Learning)**
- **Thành viên chủ trì**: `rl_engineer`, phối hợp cùng `research_writer`.
- **Đầu ra (Deliverables)**:
  - `controllers/q_learning.py`: Tabular Q-learning agent với hàm rời rạc hóa trạng thái cho mixed traffic.
  - `controllers/dqn.py`: Deep Q-Network agent (PyTorch) với kiến trúc mạng MLP, Replay Buffer, Epsilon Greedy, Huber Loss.
  - Module quản lý checkpoint mô hình đã huấn luyện: `models/saved_models/`.
- **QA Gate**: Test kiểm tra gradient step của DQN hoạt động, loss giảm dần theo các bước huấn luyện.

#### **Phase 4: Huấn Luyện (Training) & Thực Nghiệm Đa Kịch Bản (Benchmarking)**
- **Thành viên chủ trì**: `benchmark_analyst`, phối hợp cùng `rl_engineer` và `qa_engineer`.
- **Đầu ra (Deliverables)**:
  - Huấn luyện Q-Learning & DQN trên kịch bản huấn luyện trong 50-100 episodes cho đến khi hội tụ.
  - `experiments/run_benchmark.py`: Script tự động hóa chạy ma trận thực nghiệm:
    $$4 \text{ Thuật toán} \times 5 \text{ Kịch bản} \times 5 \text{ Random Seeds} = 100 \text{ simulations}$$
  - File dữ liệu thô: `results/raw_metrics.csv`.
- **QA Gate**: Xác minh tính độc lập giữa hạt giống huấn luyện và kiểm thử; kiểm tra dữ liệu đo đạc không có giá trị rỗng (NaN) hay lỗi TraCI ngắt giữa chừng.

#### **Phase 5: Phân Tích Dữ Liệu & Trực Quan Hóa (Data Storytelling & Plots)**
- **Thành viên chủ trì**: `benchmark_analyst`.
- **Đầu ra (Deliverables)**:
  - Module trực quan hóa: `analysis/visualize.py`.
  - Bộ biểu đồ đạt chuẩn xuất bản:
    1. **Bar chart so sánh 4 thuật toán** trên 5 kịch bản (Waiting time & Travel time).
    2. **Boxplot phân bổ hàng đợi** qua 5 random seeds (thể hiện độ ổn định).
    3. **Time-series queue dynamics**: Biến thiên độ dài hàng đợi theo thời gian (giây) tại kịch bản Congested Peak.
    4. **Learning Curves**: Đồ thị phần thưởng tích lũy (Cumulative Reward) và Waiting Time qua các episode của Q-Learning vs DQN.
    5. **Trade-off Plot**: Phân tích đánh đổi giữa Throughput và $\text{CO}_2$ Emission (Pareto frontier).
  - Bảng tổng hợp số liệu Markdown/LaTeX: `results/summary_table.md`.

#### **Phase 6: Soạn Thảo Đồ Án Chuẩn LaTeX, Kiểm Soát Chống AI Slop & Bàn Giao**
- **Thành viên chủ trì**: `research_writer`, phối hợp cùng `teamlead`.
- **Hạ tầng tài liệu chính**: Soạn thảo trực tiếp trên bộ template tại thư mục `latex/`:
  - `latex/DoAn.tex`: Tài liệu tổng (Master LaTeX document).
  - `latex/Chuong/1_Gioi_thieu.tex`: Bối cảnh ùn tắc, ngã tư Mixed Traffic xe máy 70%, sự cần thiết của điều khiển thích nghi/RL.
  - `latex/Chuong/2_Khao_sat.tex`: Khảo sát tài liệu từ `ref/paper/` và các benchmark từ `ref/github-ref.md` (`sumo-rl`, `RESCO`, `AndreaVidali`).
  - `latex/Chuong/3_Cong_nghe.tex`: Công nghệ SUMO, mô hình Sublane Model, giao thức TraCI, PyTorch, Gymnasium.
  - `latex/Chuong/4_Ket_qua_thuc_nghiem.tex`: Thiết kế thực nghiệm 1 profile ngã tư 4 hướng duy nhất x 5 kịch bản x 4 thuật toán; bảng phân tích số liệu 6 nhóm chỉ số và các biểu đồ thực nghiệm.
  - `latex/Chuong/5_Giai_phap_dong_gop.tex`: Đóng góp về hàm reward cho mixed traffic, phân tích tính công bằng và cân bằng giữa thông lượng vs khí thải.
  - `latex/Chuong/6_Ket_luan.tex`: Kết luận và hướng mở rộng mạng lưới đa nút giao.
  - `latex/Danh_sach_tai_lieu_tham_khao.bib`: Trích dẫn IEEE chuẩn xác.
- **Tiêu chuẩn chống AI Slop (Anti-AI Slop & Human-Like Writing Protocol)**:
  - Bắt buộc áp dụng `humanizer`: Loại bỏ toàn bộ các dấu hiệu AI ("not-X-but-Y", "landscape", "pivotal", mở đầu kịch tính sáo rỗng, nhịp điệu quy tắc ép buộc). Văn phong tự nhiên, chân thực, nhịp điệu câu biến hóa linh hoạt theo văn phong nghiên cứu thực chứng của con người.
  - Bắt buộc kiểm thử qua `viet-ai-detector` (VietBinoculars PPL/X-PPL) cho các chương tiếng Việt và `multilingual-ai-human-text-detection` cho tóm tắt tiếng Anh (`0_4_Tom_tat_noi_dung_English.tex`), bảo đảm chỉ số Perplexity đạt ngưỡng an toàn Human-Written.
- **Đầu ra (Deliverables)**:
  - Bộ mã nguồn LaTeX hoàn chỉnh trong `latex/` biên dịch ra file PDF hoàn hảo (`latex/DoAn.pdf`).
  - Hướng dẫn vận hành nhanh: `README.md` với các lệnh chạy 1-click (One-click reproduction script).
  - Slide tóm tắt bảo vệ đồ án: `docs/presentation_slides.md`.

---

## 6. MA TRẬN KẾT QUẢ ĐỐI CHỨNG DỰ KIẾN (BENCHMARKING MATRIX)

| Kịch Bản | Chỉ Số Đánh Giá | Fixed-Time | Max-Pressure | Q-Learning | Deep Q-Learning (DQN) | Xu Hướng Dự Đoán |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **S1: Low Flow** | Avg Waiting Time (s)<br>Throughput (veh/h) | Cơ bản | Tốt | Tốt | Xuất sắc | DQN & Max-Pressure phản ứng nhanh, triệt tiêu thời gian đèn xanh thừa. |
| **S2: Balanced Med**| Avg Waiting Time (s)<br>Queue Length (veh) | Chấp nhận | Rất tốt | Tốt | Vượt trội | DQN học được pha rẽ tối ưu trong dòng xe hỗn hợp. |
| **S3: Peak Congested**| Avg Delay (s)<br>Total CO2 (kg) | Kém (Ùn ứ) | Xuất sắc | Tốt | Xuất sắc | Max-Pressure & DQN ngăn chặn tràn nút giao hiệu quả nhất. |
| **S4: Asymmetric** | Waiting Time NS vs EW<br>Fairness Index | Rất kém (Lãng phí) | Tốt | Rất tốt | Vượt trội | Thuật toán học máy dồn đèn xanh cho trục Bắc-Nam (80%). |
| **S5: Wave Burst** | Thời gian giải tỏa xung kích (s) | Chậm chạp | Nhanh | Khá | Cực nhanh | DQN phát hiện xung kích qua detector và kéo dài pha xanh tức thì. |

---

## 7. KẾ HOẠCH HÀNH ĐỘNG TỨC THÌ (IMMEDIATE ACTION ITEMS)

1. [x] Khởi tạo giao thức liên lạc và cấu trúc thư mục `.messages/`.
2. [x] Ban hành quy chế đội ngũ `TEAM_ROSTER.md` và tin nhắn khởi động dự án `20261107_0001_teamlead_to_all_kickoff_and_task_assignment.md`.
3. [x] `traffic_env`: Tiến hành dựng file mạng lưới ngã tư 4 hướng duy nhất với Sublane Model (`net/intersection.net.xml`), 5 file kịch bản và Gym Environment (`env/sumo_env.py`) - **ĐÃ NGHIỆM THU APPROVED (07/11/2026)**.
4. [x] `rl_engineer`: Dựng lớp trừu tượng `BaseTrafficController` và triển khai 4 thuật toán (Fixed-Time, Max-Pressure, Tabular Q-Learning, DQN) - **ĐÃ NGHIỆM THU APPROVED (07/11/2026)**.
5. [x] `benchmark_analyst`: Huấn luyện mô hình RL và chạy ma trận thực nghiệm tự động 100 simulations (Phase 4) - **ĐÃ NGHIỆM THU APPROVED (07/11/2026)**.
6. [x] `benchmark_analyst`: Trích xuất telemetry, phân tích thống kê và vẽ bộ biểu đồ đối chứng (Phase 5) - **ĐÃ NGHIỆM THU APPROVED (07/11/2026)**.
7. [x] `research_writer`: Soạn thảo toàn bộ nội dung đồ án trên template LaTeX trong `latex/Chuong/`, nhúng bảng số liệu và 5 biểu đồ, biên dịch ra `latex/DoAn.pdf` (51 trang, 2.17 MB), kiểm soát chất lượng chống AI Slop (Phase 6) - **ĐÃ NGHIỆM THU APPROVED (07/11/2026)**.
8. [x] `qa_engineer`: Kiểm tra tính tái lập toàn diện (End-to-End Audit), xây dựng Master README.md và soạn thảo Slide thuyết trình bảo vệ đồ án (Final Delivery) - **ĐÃ NGHIỆM THU APPROVED (07/11/2026) - HOÀN TẤT 100% TOÀN BỘ DỰ ÁN**.
