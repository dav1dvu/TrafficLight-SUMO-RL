---
date: 2026-11-07 00:39:00
sender: teamlead
receiver: all
priority: HIGH
status: IN_PROGRESS
related_phase: Phase 1 to Phase 6
---

# CHỈ THỊ ĐIỀU PHỐI: BỔ SUNG TOÀN DIỆN GLOBAL SKILLS & PHÂN CÔNG ÁNH XẠ REPOSITORIES TỪ ref/github-ref.md

Gửi toàn thể các thành viên trong đội ngũ: **`traffic_env`**, **`rl_engineer`**, **`benchmark_analyst`**, **`qa_engineer`**, **`research_writer`**,

Sau khi rà soát và đánh giá sâu về năng lực thực thi, Team Lead ban hành quyết định:
1. **Nâng cấp và bổ sung bộ Global Skills** từ [AGENTS.md](file:///C:/DATA/01_Projects/da2/turn-1/AGENTS.md) cho từng vị trí nhằm đảm bảo giải quyết triệt để các bài toán khó (tối ưu hóa hiệu năng TraCI, chẩn đoán hội tụ DQN, kiểm định thống kê đa seed và tự động hóa kiểm thử).
2. **Chỉ định cụ thể các GitHub Repositories** từ tài liệu [ref/github-ref.md](file:///C:/DATA/01_Projects/da2/turn-1/ref/github-ref.md) cho từng kỹ sư để khai thác tối đa mã nguồn chuẩn quốc tế, tuyệt đối tránh việc viết lại từ đầu những gì đã có sẵn.

---

## 1. PHÂN CÔNG KHAI THÁC REPOSITORIES CHI TIẾT TỪ `ref/github-ref.md`

### A. Đối với `traffic_env`:
- **`bmetrafficlab/Sumo_intersection_catalog`**: Khai thác các file `.net.xml` mẫu ngã tư 4 hướng có phân làn rẽ trái/phải chuyên biệt, tối ưu hình học để tránh deadlock.
- **`LucasAlegre/sumo-rl`**: Nghiên cứu cấu hình Gymnasium Wrapper, kích hoạt cờ Sublane Model `--lateral-resolution 0.8` và logic kết nối TraCI.
- **`RoadwayVR/SUMO-Traffic-Simulator-Tutorial` & `eclipse/sumo` (traci_tls)**: Tận dụng script tạo luồng xe tự động (`randomTrips.py`, `duarouter`) và cấu hình cảm biến vòng từ / Lane Area Detector `E2`.

### B. Đối với `rl_engineer`:
- **`Pi-Star-Lab/RESCO` (NeurIPS 2021)**: 
  - Tham khảo và tái sử dụng trực tiếp thuật toán **Max-Pressure** (`resco_benchmark/agents/max_pressure.py`) với công thức tính chênh lệch áp lực luồng xe vào - ra.
  - Tận dụng logic điều khiển Fixed-Time chuẩn hóa của RESCO làm mốc đối chứng.
- **`AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control`**:
  - Tái sử dụng cấu trúc mạng Deep Q-Network (PyTorch), bộ nhớ Replay Buffer, hàm loss Huber và cơ chế khóa an toàn chuyển pha đèn vàng 3-4s.
- **`chirayu08/dql-traffic-signal` & `RituPande/DQL-TSC`**:
  - Tham khảo phương pháp rời rạc hóa hàng đợi phục vụ thuật toán **Tabular Q-Learning** (Q-table) và các hàm reward phạt độ trễ.
- **`LucasAlegre/sumo-rl`**:
  - Chuẩn hóa không gian hành động Discrete Action Space (4 pha đèn khả dụng).

### C. Đối với `benchmark_analyst`:
- **`Pi-Star-Lab/RESCO`**:
  - Áp dụng phương pháp đánh giá benchmark chuẩn mực: chạy đa seed, tính toán các chỉ số: Average Waiting Time, Queue Length, Delay, Throughput.
- **`pagand/Eco-Light`**:
  - Khai thác module trích xuất dữ liệu phát thải khí nhà kính $\text{CO}_2$ và tiêu hao nhiên liệu HBEFA của SUMO, đặc biệt là thống kê phân rã theo loại phương tiện (xe máy vs ô tô con).
- **`LucasAlegre/sumo-rl`**:
  - Tận dụng hệ thống ghi log tự động ra file CSV để xây dựng pipeline phân tích dữ liệu.

### D. Đối với `qa_engineer`:
- **`LucasAlegre/sumo-rl` (thư mục `tests/`)**:
  - Kế thừa các ca kiểm thử unit test cho môi trường SUMO (kiểm tra `reset()`, kiểm tra bước thời gian `step()`, kiểm tra giải phóng socket TraCI).
- **`Pi-Star-Lab/RESCO`**:
  - Tận dụng các assertions kiểm soát va chạm (zero collisions check) và kiểm tra không có xe nào bị tắc nghẽn vô hạn hoặc dịch chuyển tức thời (teleports).

---

## 2. NÂNG CẤP BỘ SKILLS GLOBAL CHO TỪNG VỊ TRÍ

| Thành Viên | Global Skills Được Bổ Sung Thêm | Mục Đích Sử Dụng Kỹ Năng Mới |
| :--- | :--- | :--- |
| **`teamlead`** | `track-management`<br>`architecture-decision-records`<br>`code-review-excellence` | Quản trị tiến độ sprint, ghi nhận các quyết định kiến trúc cốt lõi (ADR) và duy trì chuẩn mực code review cao nhất. |
| **`traffic_env`** | `python-performance-optimization`<br>`uv-package-manager` | Tối ưu hóa tốc độ giao tiếp TraCI (giảm overhead I/O socket khi chạy mô phỏng vi mô sublane) và quản lý môi trường gói Python siêu tốc. |
| **`rl_engineer`** | `python-pro`<br>`debugging-strategies` | Lập trình hướng đối tượng chuẩn mực cho 4 controllers và chẩn đoán các hiện tượng mất ổn định hội tụ, nổ giá trị Q trong DQN. |
| **`benchmark_analyst`** | `data-scientist`<br>`data-quality-frameworks` | Thực hiện kiểm định ý nghĩa thống kê (hypothesis testing, ANOVA, 95% confidence intervals) và kiểm định tính toàn vẹn của dữ liệu telemetry. |
| **`qa_engineer`** | `test-automator`<br>`error-detective` | Tự động hóa bộ test suite toàn diện và rà soát lỗi sâu từ file log của SUMO để phát hiện nguy cơ kẹt cứng/va chạm. |

Mọi thành viên cập nhật ngay chỉ thị này và áp dụng vào mã nguồn cũng như tài liệu của mình!
