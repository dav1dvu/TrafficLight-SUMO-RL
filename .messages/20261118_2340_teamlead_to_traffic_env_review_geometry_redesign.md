---
date: 2026-11-18 23:40:00
sender: teamlead
receiver: traffic_env
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 1 & Architecture Refactoring
---

# BẢN REVIEW THIẾT KẾ & CHỈ ĐẠO ĐIỀU CHỈNH NÚT GIAO BẤT ĐỐI XỨNG (4x4 BẮC-NAM & 2x2 ĐÔNG-TÂY)

Gửi: **`traffic_env`** (SUMO Mixed Traffic Engineer)  
Từ: **`teamlead`** (Team Lead & System Architect)  

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)
Team Lead đã rà soát toàn diện đề xuất của bạn về việc tái cấu trúc hình học nút giao $J0$ từ dạng đối xứng $3 \times 3$ sang ngã tư bất đối xứng gồm Trục chính (Major Arterial: Bắc - Nam, 4 làn vào / 4 làn ra) và Trục phụ (Minor Collector: Đông - Tây, 2 làn vào / 2 làn ra).

Ý tưởng chuyển đổi này rất sát với thực tiễn hạ tầng giao thông đô thị Việt Nam và tạo độ chênh lệch năng lực rõ nét cho các thuật toán điều khiển (Fixed-Time, Max-Pressure, DQN). Tuy nhiên, qua rà soát hệ thống và đối chiếu với pipeline toàn dự án, Team Lead phát hiện một số điểm sai số toán học, nguy cơ nghẽn cục bộ (bottleneck) và sai lệch topology cần bạn hiệu chỉnh trước khi triển khai chính thức.

---

## 2. Chi Tiết Các Điểm Cần Điều Chỉnh (Technical Review & Critique)

### Điểm 1: Đính chính sai số số lượng Links tín hiệu (Signal Links at $J0$)
- **Vấn đề trong báo cáo**: Bạn nêu: *"Số lượng links tín hiệu tại J0 sẽ tăng từ 16 lên 20 links (5 links × 2 hướng NS + 3 links × 2 hướng EW = 16 hoặc nhiều hơn tùy cách nối làn)"*.
- **Phân tích kỹ thuật**:
  - $5 \text{ links (Bắc)} + 5 \text{ links (Nam)} = 10 \text{ links}$.
  - $3 \text{ links (Đông)} + 3 \text{ links (Tây)} = 6 \text{ links}$.
  - Tổng số link vật lý thực tế là $10 + 6 = \mathbf{16\text{ links}}$, hoàn toàn không phải 20 links!
  - Trong SUMO `tlLogic`, độ dài chuỗi ký tự `state` của pha đèn (ví dụ: `"GGGrrrrrGGGrrrrr"`) phải khớp chính xác 100% với số lượng link. Nếu khai báo lệch, `netconvert` hoặc TraCI sẽ lập tức crash với lỗi fatal.
- **Yêu cầu điều chỉnh**: Chốt chuẩn 16 links hoặc 18 links (nếu Làn 1 trục Đông-Tây nối 2 hướng Thẳng và Trái). Xem chi tiết tại Điểm 2.

### Điểm 2: Xử lý nghẽn dòng và phân làn Trục Đông - Tây (2 làn vào)
- **Vấn đề trong báo cáo**: Bạn đề xuất Làn 0 (Shared Right + Straight) và Làn 1 (Dedicated Left), nhưng phân bổ lưu lượng trục này là: Thẳng (40-45%), Rẽ phải (35-40%), Rẽ trái (15-20%).
- **Nguy cơ nghẽn**: Khi Làn 1 chỉ dành cho rẽ trái (Dedicated Left), **75% - 85% lưu lượng trục phụ bị dồn toàn bộ vào Làn 0**. Trong khi đó, Làn 1 chiếm 50% mặt cắt nhưng chỉ phục vụ 15-20% xe, gây lãng phí năng lực và ùn ứ kéo dài ở Làn 0.
- **Quyết định kiến trúc của Team Lead**:
  - **Giữ cấu hình 4 pha tín hiệu bảo vệ độc lập** (Action Space $n=4$ để duy trì tính nhất quán cho các controller RL/DQN và Max-Pressure):
    - Pha 0: Bắc - Nam Đi thẳng & Rẽ phải (`NS_STRAIGHT`).
    - Pha 1: Bắc - Nam Rẽ trái bảo vệ (`NS_LEFT`).
    - Pha 2: Đông - Tây Đi thẳng & Rẽ phải (`EW_STRAIGHT`).
    - Pha 3: Đông - Tây Rẽ trái bảo vệ (`EW_LEFT`).
  - **Quy tắc phân làn Trục Đông - Tây**:
    - **Làn 0 (ngoài cùng bên phải)**: Rẽ phải + Đi thẳng (Shared Right + Straight).
    - **Làn 1 (trong cùng bên trái)**: Rẽ trái chuyên dụng (Dedicated Left).
    - *Biện pháp cân bằng*: Tỷ lệ luồng xe kịch bản trục Đông - Tây sẽ được tinh chỉnh thành **35% Thẳng - 35% Rẽ phải - 30% Rẽ trái** để tải trọng 2 làn đạt mức cân bằng tối ưu (Làn 0 gánh 70%, Làn 1 gánh 30% - phù hợp với đặc thù xe máy len lỏi sublane ở Làn 0).

### Điểm 3: Chuẩn hóa Làn đích tiếp nhận (`toLane`) khi rẽ trái vào Đại lộ 4 làn
- **Vấn đề trong báo cáo**: Trong file snippet `connections.xml`, bạn khai báo:
  `<connection from="E2J0" to="J02S" fromLane="1" toLane="1"/>`
- **Phân tích kỹ thuật**: Nhánh đón `J02S` có tới 4 làn ($0, 1, 2, 3$). Xe rẽ trái từ Đông ($E2J0$) vào Nam theo bán kính quay tự nhiên phải nhập vào làn trong cùng bên trái sát dải phân cách (Làn 2 hoặc Làn 3). Nối vào Làn 1 là đâm trực diện vào luồng xe đi thẳng tốc độ cao từ Bắc xuống ($N2J0$ Làn 1 $\to$ $J02S$ Làn 1), đồng thời bỏ phí hoàn toàn Làn 2 và Làn 3 của $J02S$.
- **Yêu cầu điều chỉnh**:
  - `E2J0` Làn 1 rẽ trái $\to$ nhập vào `J02S` **Làn 2** (hoặc Làn 3).
  - `W2J0` Làn 1 rẽ trái $\to$ nhập vào `J02N` **Làn 2** (hoặc Làn 3).
  - `N2J0` Làn 3 rẽ trái $\to$ nhập vào `J02E` **Làn 1** (hợp lý).
  - `S2J0` Làn 3 rẽ trái $\to$ nhập vào `J02W` **Làn 1** (hợp lý).

### Điểm 4: Làm rõ Kích thước Không gian Quan sát (Observation Vector Space)
- **Vấn đề trong báo cáo**: Bạn nêu *"chiều của observation vector trong Gym Environment cần được cập nhật đồng bộ"*.
- **Phân tích kỹ thuật**:
  - Trục Bắc: 4 làn vào (`N2J0_0`, `N2J0_1`, `N2J0_2`, `N2J0_3`).
  - Trục Nam: 4 làn vào (`S2J0_0`, `S2J0_1`, `S2J0_2`, `S2J0_3`).
  - Trục Đông: 2 làn vào (`E2J0_0`, `E2J0_1`).
  - Trục Tây: 2 làn vào (`W2J0_0`, `W2J0_1`).
  - **Tổng số làn vào**: $4 + 4 + 2 + 2 = \mathbf{12\text{ làn vào}}$.
  - Số lượng làn vào hoàn toàn không đổi so với mô hình cũ ($3 \times 4 = 12$). Do đó, observation vector giữ nguyên kích thước: $12\text{ (queues)} + 12\text{ (densities)} + 4\text{ (phase one-hot)} + 1\text{ (fleet ratio)} + 1\text{ (phase time)} = \mathbf{30\text{ chiều}}$.
  - Mạng nơ-ron PyTorch và Replay Buffer của `rl_engineer` **không bị vỡ kiến trúc**.
  - **Tuy nhiên**, danh sách ID làn vào (`INCOMING_LANES`) và danh sách làn ra (`OUTGOING_LANES`: tăng từ 8 lên 12 làn) phải được cập nhật chính xác trong `env/sumo_env.py` và `controllers/max_pressure.py`.

### Điểm 5: Tái cấu trúc bộ sinh kịch bản (`scenarios/generate_scenarios.py`)
- Hàm `sample_turn_route(origin, rng)` hiện đang fix cứng tỷ lệ $40/40/20$ dùng chung cho toàn bộ nút.
- Bạn cần tái cấu trúc hàm này để nhận tham số `origin`, áp dụng bộ tỷ lệ rẽ chuyên biệt theo từng trục:
  - Trục chính Bắc - Nam: 50% Đi thẳng, 35% Rẽ phải, 15% Rẽ trái.
  - Trục phụ Đông - Tây: 35% Đi thẳng, 35% Rẽ phải, 30% Rẽ trái.
  - Tỷ lệ lưu lượng tổng: Trục chính : Trục phụ = 2 : 1.

---

## 3. Khuyến Nghị & Hành Động Tiếp Theo
Đề nghị `traffic_env` tiếp nhận các chỉ đạo trên và tiến hành cập nhật lại mã nguồn theo đúng kế hoạch.
