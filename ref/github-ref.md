# Danh sách các GitHub Repositories liên quan đến mô phỏng ngã tư giao thông bằng SUMO

Dưới đây là danh sách tổng hợp các repository GitHub tiêu biểu nhất liên quan đến **mô phỏng ngã tư giao thông (Intersection Simulation) bằng SUMO (Simulation of Urban MObility)**, được phân loại theo từng nhóm mục đích nghiên cứu và ứng dụng:

---

### 1. Frameworks & Chuẩn Benchmark RL cho ngã tư (Khuyên dùng hàng đầu)

* **[LucasAlegre/sumo-rl](https://github.com/LucasAlegre/sumo-rl)** (~1.1k+ ⭐)
  * **Mô tả:** Thư viện môi trường Reinforcement Learning (RL) chuẩn mực và phổ biến nhất cho SUMO.
  * **Tính năng:** Hỗ trợ giao diện Gymnasium (`gym.Env`) và PettingZoo (Multi-Agent RL), kết nối trực tiếp với Stable-Baselines3, RLlib. Cung cấp sẵn các mẫu ngã tư 4 hướng (4-way intersection) đơn và mạng lưới ngã tư (Grid).
  * **Công nghệ:** Python, TraCI / Libsumo, Gymnasium, PettingZoo.

* **[Pi-Star-Lab/RESCO](https://github.com/Pi-Star-Lab/RESCO)** (NeurIPS 2021)
  * **Mô tả:** Bộ benchmark chuẩn đánh giá thuật toán điều khiển đèn tín hiệu ngã tư (Traffic Signal Control).
  * **Tính năng:** Cung cấp sẵn các kịch bản ngã tư thực tế trích xuất từ các thành phố lớn (Cologne, Ingolstadt, Salt Lake City,...), tích hợp sẵn các thuật toán cổ điển (Fixed-time, MaxPressure, GreenWave) và các thuật toán DRL (IDQN, MADDPG,...).
  * **Công nghệ:** Python, SUMO, PyTorch.

* **[daRL-LibSignal/LibSignal](https://github.com/daRL-LibSignal/LibSignal)**
  * **Mô tả:** Thư viện benchmark đa nền tảng, hỗ trợ thống nhất giữa **SUMO**, **CityFlow** và **CBEngine**.
  * **Tính năng:** Cung cấp bộ dữ liệu nút giao thực tế, công cụ chuyển đổi mạng lưới đường và triển khai sẵn hàng chục mô hình DRL cho ngã tư.

---

### 2. Mô phỏng Deep Q-Learning (DQN) & Học tăng cường điều khiển đèn tín hiệu

* **[AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control](https://github.com/AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control)** (~600+ ⭐)
  * **Mô tả:** Dự án mẫu kinh điển dành cho người muốn áp dụng Deep Q-Learning (DQN) vào một ngã tư 4 hướng (4-way intersection) trên SUMO.
  * **Tính năng:** Code sạch, có tài liệu hướng dẫn từng bước: khởi tạo kịch bản xe ngẫu nhiên bằng Python, kết nối TraCI trích xuất hàng đợi và thay đổi pha đèn.
  * **Công nghệ:** Python, PyTorch, SUMO TraCI.

* **[zamweis/sumo-marl-traffic-control](https://github.com/zamweis/sumo-marl-traffic-control)**
  * **Mô tả:** Hệ thống điều khiển tín hiệu đèn đa ngã tư (Multi-Agent) sử dụng thuật toán PPO (Proximal Policy Optimization).
  * **Tính năng:** Mô phỏng các nút giao thông thực tế được import từ bản đồ OpenStreetMap (OSM), tối ưu hóa thời gian chờ và khí thải $\text{CO}_2$.
  * **Công nghệ:** Python, Stable-Baselines3, OSM.

* **[chirayu08/dql-traffic-signal](https://github.com/chirayu08/dql-traffic-signal)** & **[RituPande/DQL-TSC](https://github.com/RituPande/DQL-TSC)**
  * **Mô tả:** Các repo mẫu triển khai DQN/DDQN điều khiển pha đèn tại ngã tư đơn và cụm ngã tư, thích hợp để học tập và làm đồ án/luận văn.

* **[pagand/Eco-Light](https://github.com/pagand/Eco-Light)**
  * **Mô tả:** Mở rộng từ `sumo-rl`, tập trung tối ưu tín hiệu đèn ngã tư theo mục tiêu giảm thiểu phát thải và ưu tiên phương tiện theo nhóm xe.

---

### 3. Bộ sưu tập file mạng lưới (Network Catalog) & Kịch bản ngã tư đa dạng

* **[bmetrafficlab/Sumo_intersection_catalog](https://github.com/bmetrafficlab/Sumo_intersection_catalog)**
  * **Mô tả:** Kho lưu trữ tổng hợp các file `.net.xml` thiết kế sẵn nhiều loại ngã tư khác nhau trong SUMO.
  * **Nội dung:** Gồm ngã 3 (T-junction), ngã 4, bùng binh/vòng xuyến (roundabout), các ngã tư có làn ưu tiên xe buýt, làn xe đạp và lối qua đường cho người đi bộ. Rất hữu ích nếu không muốn tự vẽ lại mạng lưới đường bằng Netedit.

* **[eclipse/sumo](https://github.com/eclipse/sumo)** (Official SUMO Repository)
  * **Thư mục mẫu:** `<SUMO_HOME>/docs/tutorial/traci_tls` và tài liệu [TraCI4Traffic Lights Tutorial](https://eclipse.dev/sumo/doc/Tutorials/TraCI4TrafficLights.html).
  * **Nội dung:** Hướng dẫn chính thức từ nhà phát triển SUMO về cách lập trình phát hiện xe qua cảm biến vòng từ (Induction Loops) và đổi đèn tự động bằng script Python.

* **[RoadwayVR/SUMO-Traffic-Simulator-Tutorial](https://github.com/RoadwayVR/SUMO-Traffic-Simulator-Tutorial)**
  * **Nội dung:** Hướng dẫn từ cơ bản: dựng bản đồ ngã tư bằng công cụ đồ họa `netedit`, tạo luồng xe bằng `randomTrips.py` hoặc `duarouter`, và điều khiển xe bằng TraCI.