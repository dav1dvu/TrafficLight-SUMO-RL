# KẾ HOẠCH TỔNG ĐIỀU CHỈNH NÂNG CẤP HỆ THỐNG MÔ PHỎNG NGÃ TƯ BẤT ĐỐI XỨNG 5x2, RẼ PHẢI KHI ĐÈN ĐỎ VÀ ĐỘI XE 3 NHÓM PHƯƠNG TIỆN

- Người lập kế hoạch: `teamlead` (Team Lead & System Architect)
- Ngày ban hành: 2026-11-30
- Trạng thái: Draft for Execution (Chưa chỉnh sửa mã nguồn trong bước lập kế hoạch)
- Tham chiếu đội ngũ & giao thức: [TEAM_ROSTER.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/TEAM_ROSTER.md), [PROTOCOL.md](file:///C:/DATA/01_Projects/da2/turn-1/.messages/PROTOCOL.md)
- Kho mã nguồn tham chiếu: [github-ref.md](file:///C:/DATA/01_Projects/da2/turn-1/ref/github-ref.md)

---

## 1. TỔNG QUAN YÊU CẦU ĐIỀU CHỈNH VÀ THAM SỐ ĐÃ CHỐT

Hệ thống hiện tại vận hành trên cấu hình nút giao bất đối xứng 4x2 (Bắc - Nam 4 làn, Đông - Tây 2 làn), đội xe 2 nhóm (70% xe máy, 30% ô tô), chưa hỗ trợ rẽ phải khi đèn đỏ (RTOR), chiều dài nhánh `100m` và cửa sổ mô phỏng `1,000s`. Bản kế hoạch này chuyển dịch toàn bộ hệ thống sang cấu hình mới với các thông số kỹ thuật đã thống nhất như sau:

1. **Hình học mạng lưới 5x2 và phân làn cứng**:
   - Trục chính Bắc - Nam (`N2J0`, `S2J0`, `J02N`, `J02S`): đại lộ 5 làn vào / 5 làn ra mỗi hướng, chiều dài nhánh `400m`, chiều rộng làn `3.2m`, độ phân giải Sublane `0.8m` (tương ứng 20 sublane ảo mỗi chiều).
     - Làn ngoài cùng bên phải (chỉ số `0`): chỉ dành cho phương tiện rẽ phải.
     - Ba làn ở giữa (chỉ số `1`, `2`, `3`): chỉ dành cho phương tiện đi thẳng.
     - Làn trong cùng bên trái (chỉ số `4`): chỉ dành cho phương tiện rẽ trái.
   - Trục phụ Đông - Tây (`E2J0`, `W2J0`, `J02E`, `J02W`): đường gom 2 làn vào / 2 làn ra mỗi hướng, chiều dài nhánh `400m`, chiều rộng làn `3.2m`, độ phân giải Sublane `0.8m` (tương ứng 8 sublane ảo mỗi chiều).
     - Làn ngoài bên phải (chỉ số `0`): phương tiện đi thẳng hoặc rẽ phải.
     - Làn trong bên trái (chỉ số `1`): phương tiện đi thẳng hoặc rẽ trái.
2. **Quy tắc rẽ phải khi đèn đỏ (RTOR - Right Turn On Red)**:
   - Trong toàn bộ mạng lưới, phương tiện rẽ phải dùng trạng thái tín hiệu `'s'` của SUMO trong các pha đỏ và `'G'` trong pha xanh cùng hướng.
   - Khi đủ điều kiện an toàn (không bị phương tiện đi thẳng phía trước chặn trên làn dùng chung Đông - Tây, không cắt vào quỹ đạo xe đang chạy trong làn đích), phương tiện được rẽ phải ngay mà không chờ đèn xanh.
3. **Tỷ lệ chuyển hướng tại nút giao**: 70% đi thẳng, 15% rẽ phải, 15% rẽ trái (áp dụng đồng nhất cho cả 4 hướng tiếp cận).
4. **Cơ cấu dòng phương tiện hỗn hợp (3 nhóm xe)**:
   - 80% xe máy (`vType_motorcycle`, quy đổi `0.25 PCU`, `length=1.9m`, `width=0.8m`, `minGap=0.5m`, `latAlignment="arbitrary"`, `SL2015`, `HBEFA3/LDV_G_EU4`).
   - 15% ô tô con (`vType_car`, quy đổi `1.0 PCU`, `length=4.5m`, `width=1.8m`, `minGap=1.5m`, `latAlignment="center"`, `SL2015`, `HBEFA3/PC_G_EU4`).
   - 5% xe buýt (`vType_bus`, `vClass="bus"`, quy đổi `2.0 PCU`, `length=10.5m`, `width=2.5m`, `minGap=2.0m`, `maxSpeed=13.89m/s`, `latAlignment="center"`, `SL2015`, `HBEFA3/Bus`), đi theo phân làn chuyển hướng 70/15/15.
   - Hệ số quy đổi trung bình kỳ vọng toàn dòng xe: `0.80 * 0.25 + 0.15 * 1.0 + 0.05 * 2.0 = 0.45 PCU/xe`.
5. **Kịch bản mô phỏng (`sim_max_time = 3600s`, giãn cách sinh tối thiểu `dt >= 0.1s`)**:
   - **S1 (`normal`) - Giờ bình thường**: `8,000 xe/giờ` (tổng 4 hướng), tỷ lệ trục `70% BN / 30% ĐT` (`N=2,800`, `S=2,800`, `E=1,200`, `W=1,200` xe/giờ).
   - **S2 (`peak`) - Giờ cao điểm**: `185%` giờ bình thường = `14,800 xe/giờ`, tỷ lệ `70% BN / 30% ĐT` (`N=5,180`, `S=5,180`, `E=2,220`, `W=2,220` xe/giờ).
   - **S3 (`asym`) - Lưu lượng lệch hướng**: `150%` giờ bình thường = `12,000 xe/giờ`, tỷ lệ `55% BN / 45% ĐT` (`N=3,300`, `S=3,300`, `E=2,700`, `W=2,700` xe/giờ).
   - **S4 (`dynamic_wave`) - Sóng lưu lượng động**: `3,600s` chia 4 khung giờ 15 phút (`900s`/khung), chuyển tiếp theo trình tự:
     - Khung 1 (`0 - 900s`): Bình thường `8,000 xe/giờ` (`70% BN / 30% ĐT`).
     - Khung 2 (`900 - 1800s`): Cao điểm `14,800 xe/giờ` (`70% BN / 30% ĐT`).
     - Khung 3 (`1800 - 2700s`): Lệch hướng `12,000 xe/giờ` (`55% BN / 45% ĐT`).
     - Khung 4 (`2700 - 3600s`): Giảm tải chuyển tiếp `6,400 xe/giờ` (`60% BN / 40% ĐT`; `N=1,920`, `S=1,920`, `E=1,280`, `W=1,280` xe/giờ).
6. **Quy chuẩn điều khiển bắt buộc**: Thời gian đèn xanh tối thiểu `min_green = 15s` trên toàn bộ pha và toàn bộ thuật toán thích nghi (`SumoIntersectionEnv`, `MaxPressureController`, `QLearningController`, `DQNController`), thời gian đèn vàng chuyển tiếp `3s`.
7. **Hệ thống chỉ số đo đạc (8 nhóm chỉ số và biểu đồ trực quan)**:
   - Thời gian chờ trung bình (`avg_waiting_time_s`, kèm `in_network_avg_wait_s`).
   - Độ trễ trung bình (`avg_delay_s` / SUMO `timeLoss`, giây/xe).
   - Độ dài hàng đợi trung bình (`mean_queue_veh`, `mean_queue_m` theo mét và `mean_queue_pcu`).
   - Thông lượng giải tỏa (`throughput_veh_h`, xe/giờ).
   - Thời gian chờ cực đại và phân vị thứ 95 (`max_waiting_time_s`, `p95_waiting_time_s`).
   - Lượng khí thải CO2 (`avg_co2_mg_per_veh` tính theo `mg/xe` và `total_co2_kg` phân rã theo 3 nhóm xe máy, ô tô, xe buýt).
   - Nhóm đánh giá riêng cho quá trình học (`Q-Learning` vs `DQN`): Đường cong hội tụ phần thưởng (`Learning Curve / Cumulative Reward`) và Thời gian suy luận (`Inference Time` tính bằng `ms/quyết định` gồm Mean, P95, Max).

---

## 2. PHÂN TÍCH TÁC ĐỘNG KIẾN TRÚC VÀ RÀNG BUỘC KỸ THUẬT (CHANGE IMPACT)

Trước khi phân công triển khai, bảng dưới đây khóa các thay đổi hợp đồng giao tiếp giữa các module dựa trên mã nguồn thực tế đã kiểm tra:

| Thành phần hiện tại | Thay đổi bắt buộc | Rủi ro kỹ thuật & Biện pháp xử lý |
| :--- | :--- | :--- |
| [net/build_network.py](file:///C:/DATA/01_Projects/da2/turn-1/net/build_network.py) | Nâng `N2J0`/`S2J0`/`J02N`/`J02S` lên `numLanes="5"`, kéo dài tọa độ nút ra `400m`, viết lại `18` kết nối (`0..17`), dùng Split-Phasing cho trục Đông - Tây và RTOR `'s'`. | Trục Đông - Tây có làn `1` dùng chung đi thẳng và rẽ trái; nếu chạy 2 pha tách `EW-Straight` / `EW-Left` thì xe đi thẳng và rẽ trái chặn nhau gây kẹt làn `1`. Chuyển 2 pha Đông - Tây thành `East-All` (`Phase 4`) và `West-All` (`Phase 6`) giữ nguyên `action_dim = 4` mà không gây khóa chéo làn `1`. |
| [net/mixed_vehicles.add.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/mixed_vehicles.add.xml) | Bổ sung `vType_bus` (`HBEFA3/Bus`, `10.5m x 2.5m`, `minGap=2.0m`, `SL2015`). | Cần kiểm tra chiều dài làn và góc cua tại `J0` với xe dài `10.5m` để số va chạm và teleport bằng `0`. |
| [scenarios/generate_scenarios.py](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/generate_scenarios.py) | Chuyển từ 5 kịch bản cũ sang 4 kịch bản mới (`normal`, `peak`, `asym`, `dynamic_wave`), tỷ lệ rẽ `70/15/15`, tỷ lệ xe `80/15/5`, thời lượng `3600s`, `dt = max(dt, 0.1)`. | Với `dynamic_wave`, khi bước nhảy Poisson vượt qua mốc chuyển khung (`900s, 1800s, 2700s`), phải cắt thời điểm `t` tại biên khung rồi lấy mẫu lại theo tốc độ mới để không làm trễ sóng lưu lượng. |
| [env/sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/env/sumo_env.py) | Mở rộng `INCOMING_LANES`/`OUTGOING_LANES` lên `14` làn, `observation_space` lên `36` chiều, chuẩn hóa hàng đợi theo sức chứa làn `400m` (`60.0` xe), thu thập `timeLoss`, `queue_m`, tách CO2/Fuel cho `bus`, hỗ trợ backend `libsumo`/`traci`. | Với `80` lượt chạy `3,600s` (gấp `3.6x` thời lượng cũ), chạy qua TCP `traci` thuần sẽ chậm; tích hợp cờ chọn `libsumo` theo mẫu `sumo-rl` giúp tăng tốc mô phỏng đáng kể trong khi giữ `traci` cho GUI và kiểm thử. |
| [controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py)<br>[controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py) | `FixedTimeController`: tính lại Webster splits cho `8,000 xe/giờ` (`70/30`), `min_green >= 15s`, `P2 == P3`.<br>`MaxPressureController`: đồng bộ `min_green = 15.0` (sửa lỗi đang để `10.0`), ánh xạ `14` làn mới, dùng trọng số PCU theo từng làn (`0.25 / 1.0 / 2.0`). | Nếu `MaxPressureController` giữ `min_green = 10.0` như cũ sẽ sai lệch so với quy định `15s` của bài toán và lệch pha với `SumoIntersectionEnv`. |
| [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py)<br>[controllers/dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py)<br>[experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py) | `QLearningController`: cập nhật `obs_dim=36`, ngưỡng rời rạc `curr_bin`/`gap_bin` hiệu chỉnh cho dải `8,000-14,800 xe/giờ`, thêm `bus_pcu=2.0`.<br>`DQNController`: nâng input lên `36`, huấn luyện công bằng cùng lịch kịch bản với Q-Learning. | Không được dùng lại ngưỡng cũ `<= 1.0, <= 4.0 PCU` của lưu lượng `600-2,400 xe/giờ` vì mọi hàng đợi trên trục chính 5 làn sẽ rơi hết vào bin cao nhất, gây State Aliasing. |
| [experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py)<br>[analysis/visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py)<br>[analysis/export_tables_and_stats.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py) | Ma trận mới: `4 thuật toán x 4 kịch bản x 5 seeds = 80 runs` (`3,600s/run`); bỏ hằng số `FREE_FLOW_TRAVEL_TIME_SEC=16.0` thay bằng `timeLoss` thực; thêm `max/p95 wait`, `queue_m`, `avg_co2_mg_per_veh`, `inference_time_ms`; cập nhật biểu đồ. | Phải khởi động làm nóng (warm-up) PyTorch trước khi đo `inference_time_ms` ở chế độ `eval` (không tính độ trễ cấp phát tensor lần đầu), tách riêng `training_log.csv` công bằng giữa Q-Learning và DQN. |

### Thiết Kế Chi Tiết Ánh Xạ Signal Links (18 Links) và 8 Pha Đèn

Thứ tự `linkIndex` tại nút `J0` sau khi chạy `netconvert` (theo chiều kim đồng hồ: Bắc -> Đông -> Nam -> Tây, từ làn ngoài cùng bên phải index `0` vào làn trong cùng):

- **Nhánh Bắc (`N2J0`, 5 làn)**: `0`: `N2J0_0 -> J02W_0` (R), `1`: `N2J0_1 -> J02S_1` (S), `2`: `N2J0_2 -> J02S_2` (S), `3`: `N2J0_3 -> J02S_3` (S), `4`: `N2J0_4 -> J02E_1` (L).
- **Nhánh Đông (`E2J0`, 2 làn)**: `5`: `E2J0_0 -> J02N_0` (R), `6`: `E2J0_0 -> J02W_0` (S), `7`: `E2J0_1 -> J02W_1` (S), `8`: `E2J0_1 -> J02S_4` (L).
- **Nhánh Nam (`S2J0`, 5 làn)**: `9`: `S2J0_0 -> J02E_0` (R), `10`: `S2J0_1 -> J02N_1` (S), `11`: `S2J0_2 -> J02N_2` (S), `12`: `S2J0_3 -> J02N_3` (S), `13`: `S2J0_4 -> J02W_1` (L).
- **Nhánh Tây (`W2J0`, 2 làn)**: `14`: `W2J0_0 -> J02S_0` (R), `15`: `W2J0_0 -> J02E_0` (S), `16`: `W2J0_1 -> J02E_1` (S), `17`: `W2J0_1 -> J02N_4` (L).

Bảng chuỗi pha 18 ký tự trong `net/intersection.tll.xml` (4 pha xanh `min_green >= 15s`, 4 pha vàng `3s`):

| Pha SUMO | Hành động (`action`) | Tên pha | Chuỗi trạng thái 18 ký tự (`0..4 \| 5..8 \| 9..13 \| 14..17`) | Ghi chú RTOR |
| :---: | :---: | :--- | :--- | :--- |
| `0` | `0` | `NS_STRAIGHT` (Xanh) | `GGGGrsrrrGGGGrsrrr` | Link `0, 9` xanh ưu tiên `'G'`; link `5, 14` RTOR `'s'` |
| `1` | - | `NS_STRAIGHT` (Vàng 3s) | `yyyyrsrrryyyyrsrrr` | Chuyển tiếp vàng cho link `0..3, 9..12`; link `5, 14` giữ `'s'` |
| `2` | `1` | `NS_LEFT` (Xanh) | `srrrGsrrrsrrrGsrrr` | Link `4, 13` xanh `'G'`; tất cả 4 link rẽ phải `0, 5, 9, 14` ở `'s'` |
| `3` | - | `NS_LEFT` (Vàng 3s) | `srrrysrrrsrrrysrrr` | Chuyển tiếp vàng cho link `4, 13`; 4 link rẽ phải giữ `'s'` |
| `4` | `2` | `EAST_ALL` (Xanh) | `srrrrGGGGsrrrrsrrr` | Toàn bộ nhánh Đông (`5..8`: R, S, S, L) xanh `'G'`; link `0, 9, 14` ở `'s'` |
| `5` | - | `EAST_ALL` (Vàng 3s) | `srrrryyyysrrrrsrrr` | Chuyển tiếp vàng nhánh Đông; link `0, 9, 14` giữ `'s'` |
| `6` | `3` | `WEST_ALL` (Xanh) | `srrrrsrrrsrrrrGGGG` | Toàn bộ nhánh Tây (`14..17`: R, S, S, L) xanh `'G'`; link `0, 5, 9` ở `'s'` |
| `7` | - | `WEST_ALL` (Vàng 3s) | `srrrrsrrrsrrrryyyy` | Chuyển tiếp vàng nhánh Tây; link `0, 5, 9` giữ `'s'` |

---

## 3. LỘ TRÌNH PHỤ THUỘC VÀ LUỒNG SONG SONG (EXECUTION DAG & KANBAN)

Quá trình thực thi chia thành 5 chặng liên hoàn với các cổng kiểm duyệt (`Review Gate`) do `teamlead` và `qa_engineer` nắm giữ theo đúng quy trình `PROTOCOL.md`:

```text
[Lane 0: teamlead] ADR + Kickoff (net/env contract freeze)
        |
        v
[Lane 1: traffic_env] 5x2 Network + RTOR + 3-Class Fleet + 4 Scenarios + SumoIntersectionEnv (36D)
        |
        +---> [Gate 1: qa_engineer + teamlead] Verify 18 links, RTOR behavior, 3600s 0 collisions/teleports
        |
        +-----------------------+-----------------------+
        | (Parallel after G1)   | (Parallel after G1)   |
        v                       v                       |
[Lane 2A: rl_engineer]   [Lane 2B: qa_engineer]         |
Controllers + Train      Update unit tests &            |
QL vs DQN (fair log)     metric contract tests          |
        |                       |                       |
        +-----------+-----------+                       |
                    |                                   |
                    v                                   |
        [Gate 2: teamlead + qa_engineer] Check min_green=15s, training curves, pytest unit tests
                    |
                    v
[Lane 3: benchmark_analyst] Batch 80 runs (3600s) + Inference Timing + Stats + Charts (8 groups)
                    |
                    v
        [Gate 3: qa_engineer + teamlead] Verify 80/80 runs, P95/Max, CO2 mg/veh, zero NaNs
                    |
        +-----------+-----------+
        | (Parallel after G3)   |
        v                       v
[Lane 4A: research_writer]  [Lane 4B: qa_engineer]
Update LaTeX, Docs,         Full verification loop,
README + Anti-Slop Gate     reproducibility audit & GUI check
        |                       |
        +-----------+-----------+
                    |
                    v
        [Gate 4: teamlead] Final Release Sign-off & DoAn.pdf verification
```

---

## 4. PHÂN CÔNG CHI TIẾT TỪNG THÀNH VIÊN

### 4.1. `teamlead` (Team Lead & System Architect)

**Global Skills áp dụng**: `ponytail`, `full-output-enforcement`, `coding-standards`, `error-handling`, `verification-loop`, `agent-self-evaluation`, `team-agent-orchestration`, `architecture-decision-records`, `conventional-commit-review`, `delivery-gate`, `change-impact`.

**Repositories tham chiếu (`ref/github-ref.md`)**: Giám sát chuẩn thiết kế đối chiếu đồng thời `LucasAlegre/sumo-rl`, `Pi-Star-Lab/RESCO`, `AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control`, `pagand/Eco-Light`, `bmetrafficlab/Sumo_intersection_catalog`.

**Nhiệm vụ cụ thể và cách thực hiện**:
1. **Khóa hợp đồng kiến trúc (ADR) và phát lệnh Kickoff**:
   - Ghi nhận 3 quyết định kiến trúc cốt lõi vào `.messages/` (hoặc `docs/adr/` nếu mở rộng): (a) nâng chiều dài nhánh lên `400m` và `sim_max_time = 3600s`, (b) áp dụng Split-Phasing `East-All` / `West-All` cho trục Đông - Tây có làn `1` dùng chung đi thẳng và rẽ trái, (c) nâng `obs_dim = 36` và chuẩn hóa `min_green = 15s` đồng bộ giữa `SumoIntersectionEnv` và các bộ điều khiển.
   - Phát tin nhắn giao việc theo định dạng `.messages/20261130_XXXX_teamlead_to_all_5x2_rtor_kickoff.md` tuân thủ YAML frontmatter trong `PROTOCOL.md`.
2. **Kiểm soát các cổng nghiệm thu (`Gate 1` đến `Gate 4`)**:
   - Ở mỗi cổng, chỉ phát tin nhắn `APPROVED` khi thành viên nộp đủ bằng chứng chạy lệnh thực tế (không chấp nhận placeholder, không suy đoán số liệu).
   - Tại `Gate 1`: kiểm tra bảng `inspect_net_connections()` xác nhận đủ `18` links, đúng index `0, 5, 9, 14` là rẽ phải (`dir="r"`), và kiểm tra hành vi RTOR trên `sumo-gui` hoặc log TraCI.
   - Tại `Gate 2`: kiểm tra `MaxPressureController.min_green == 15.0`, ngưỡng rời rạc `QLearningController` khớp phân bố hàng đợi `8,000 - 14,800 xe/giờ`, và lịch huấn luyện `Q-Learning` vs `DQN` có số tập và thứ tự kịch bản tương đương.
   - Tại `Gate 3`: rà soát khớp số liệu giữa `raw_benchmark_metrics.csv` (`80` dòng), `benchmark_summary.csv`, `statistical_tests.json`, `summary_table.md` và biểu đồ.
   - Tại `Gate 4`: rà soát toàn bộ `git diff`, kiểm tra đầu ra của `quality_gate_eval.py` (0 AI slop, không icon/emoji), `pytest`, `ruff`, và biên dịch `DoAn.pdf`.
3. **Quản lý commit theo `conventional-commit-review`**: Rà soát từng chặng nhỏ để đảm bảo tách biệt commit rõ ràng (`feat(net): ...`, `feat(env): ...`, `feat(controllers): ...`, `feat(benchmark): ...`, `docs(thesis): ...`).

**Kết quả cần đạt**:
- Bảng Kanban trạng thái `Merged/Completed` cho toàn bộ 5 chặng, không có xung đột giao diện giữa `env`, `controllers`, `experiments`, `analysis`, `tests`, `latex`.
- Toàn bộ tin nhắn giao nhận và biên bản phê duyệt lưu đầy đủ trong `.messages/`.

---

### 4.2. `traffic_env` (SUMO Mixed Traffic Engineer)

**Global Skills áp dụng**: `ponytail`, `full-output-enforcement`, `coding-standards`, `error-handling`, `verification-loop`, `agent-self-evaluation`, `python-patterns`, `latency-critical-systems`, `data-throughput-accelerator`, `backend-patterns`.

**Repositories tham chiếu (`ref/github-ref.md`)**:
- `bmetrafficlab/Sumo_intersection_catalog` & `eclipse/sumo` (`traci_tls`): dựng nút giao bất đối xứng `5x2`, phân làn rẽ chuyên biệt, cấu hình `netconvert` và cơ chế RTOR `'s'`.
- `RoadwayVR/SUMO-Traffic-Simulator-Tutorial`: quy trình `nodes/edges/connections/tllogic` và sinh luồng phương tiện đa lớp.
- `LucasAlegre/sumo-rl`: chuẩn hóa Gymnasium wrapper `SumoIntersectionEnv`, chuyển đổi `traci` / `libsumo` giúp tăng tốc mô phỏng `3,600s`.
- `pagand/Eco-Light`: tách thu thập phát thải HBEFA3 theo 3 nhóm phương tiện (`motorcycle`, `car`, `bus`).

**Nhiệm vụ cụ thể và cách thực hiện**:
1. **Dựng mạng lưới `5x2` và RTOR ([net/build_network.py](file:///C:/DATA/01_Projects/da2/turn-1/net/build_network.py))**:
   - Sửa `generate_nodes()`: đặt tọa độ `J0=(0, 0)`, `N=(0, 400.0)`, `S=(0, -400.0)`, `E=(400.0, 0)`, `W=(-400.0, 0)`.
   - Sửa `generate_edges()`: `N2J0`, `S2J0`, `J02N`, `J02S` đặt `numLanes="5"`; `E2J0`, `W2J0`, `J02E`, `J02W` đặt `numLanes="2"`; giữ `speed="16.67"`, `width="3.2"`.
   - Sửa `generate_connections()`: khai báo chính xác `18` kết nối như Bảng ánh xạ tại Mục 2:
     - Tuyệt đối không tạo kết nối đi thẳng trên `N2J0_0` / `S2J0_0` (chỉ rẽ phải) và không tạo kết nối rẽ trên `N2J0_1..3` / `S2J0_1..3` (chỉ đi thẳng).
     - Trên `E2J0` và `W2J0`: làn `0` nối rẽ phải (`J02N_0` / `J02S_0`) và đi thẳng (`J02W_0` / `J02E_0`); làn `1` nối đi thẳng (`J02W_1` / `J02E_1`) và rẽ trái (`J02S_4` / `J02N_4`).
   - Sửa `generate_tllogic()`: viết 8 pha tín hiệu 18 ký tự với trạng thái `'s'` cho mọi link rẽ phải trong các pha đỏ và `'G'` trong pha xanh cùng hướng; chạy `netconvert` và cập nhật `inspect_net_connections()` để assert đủ `18` links và xác nhận vị trí `dir="r"` tại `[0, 5, 9, 14]`.
2. **Bổ sung xe buýt vào đội xe hỗn hợp ([net/mixed_vehicles.add.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/mixed_vehicles.add.xml) & [net/gui-settings.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/gui-settings.xml))**:
   - Giữ `vType_motorcycle` (len `1.9m`, width `0.8m`, `latAlignment="arbitrary"`, `SL2015`, `HBEFA3/LDV_G_EU4`) và `vType_car` (len `4.5m`, width `1.8m`, `latAlignment="center"`, `SL2015`, `HBEFA3/PC_G_EU4`).
   - Thêm `vType_bus`: `vClass="bus"`, `guiShape="bus"`, `length="10.5"`, `width="2.5"`, `minGap="2.0"`, `maxSpeed="13.89"`, `accel="1.2"`, `decel="3.5"`, `emergencyDecel="5.0"`, `sigma="0.5"`, `tau="1.4"`, `latAlignment="center"`, `minGapLat="0.6"`, `maxSpeedLat="0.8"`, `laneChangeModel="SL2015"`, `lcSublane="0.2"`, `lcCooperative="1.0"`, `color="1.0,0.8,0.0"` (màu vàng dễ nhận diện trên `sumo-gui`), `emissionClass="HBEFA3/Bus"`.
   - Cập nhật [intersection.sumocfg](file:///C:/DATA/01_Projects/da2/turn-1/intersection.sumocfg) trỏ mặc định tới `scenarios/scenario_normal.rou.xml`, `end="3600"`, giữ `--lateral-resolution 0.8`.
3. **Viết lại bộ sinh 4 kịch bản lưu lượng ([scenarios/generate_scenarios.py](file:///C:/DATA/01_Projects/da2/turn-1/scenarios/generate_scenarios.py))**:
   - Đổi danh mục `SCENARIO_RATES` sang 4 kịch bản: `"normal"`, `"peak"`, `"asym"`, `"dynamic_wave"` với định mức xe/giờ theo từng hướng ở Mục 1.
   - Viết lại `sample_turn_route()`: đồng nhất tỷ lệ `70% straight`, `15% right`, `15% left` cho cả Bắc - Nam và Đông - Tây.
   - Viết lại `sample_vtype()`: `80% vType_motorcycle`, `15% vType_car`, `5% vType_bus`.
   - Viết lại hàm `dynamic_wave_rate_fn(t, direction)` cho 4 khung `900s` (`[0, 900)`, `[900, 1800)`, `[1800, 2700)`, `[2700, 3600)`). Trong vòng lặp sinh Poisson `generate_scenario_vehicles()`, hạ ngưỡng `dt = max(dt, 0.1)`, và khi `time_varying_fn` hoạt động, tách vòng lặp theo từng đoạn khung thời gian (`segment_start, segment_end`) để không bị lỗi bước nhảy vượt biên khi tốc độ chuyển từ thấp lên cao.
   - Thiết lập `departLane="best"` và `departSpeed="max"` để xe máy/ô tô/xe buýt vào đúng làn hợp lệ ngay từ đầu nhánh `400m`, không gây kẹt chuyển làn sát nút.
   - Sinh sẵn 4 file canonical `seed=42` (`scenario_normal.rou.xml`, `scenario_peak.rou.xml`, `scenario_asym.rou.xml`, `scenario_dynamic_wave.rou.xml`) và cập nhật `ensure_scenario_route_file()` cho các seeds `101, 202, 303, 404`.
4. **Nâng cấp môi trường Gymnasium ([env/sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/env/sumo_env.py))**:
   - Hỗ trợ tham số `use_libsumo: bool = False` (nạp `libsumo as traci` khi không bật GUI theo chuẩn `sumo-rl`, fallback về `traci` chuẩn khi `use_gui=True` hoặc môi trường Windows thiếu thư viện).
   - Cập nhật `INCOMING_LANES` (14 làn) và `OUTGOING_LANES` (14 làn).
   - Nâng `observation_space` lên `Box(low=0.0, high=1.0, shape=(36,), dtype=np.float32)`:
     - `0..13`: số xe dừng trên 14 làn vào chuẩn hóa theo `60.0` (`min(q / 60.0, 1.0)`).
     - `14..27`: mật độ chiếm dụng (`getLastStepOccupancy / 100.0`) trên 14 làn vào.
     - `28..31`: one-hot 4 pha xanh hiện tại.
     - `32..34`: tỷ lệ 3 loại xe đang hiện diện `[moto_ratio, car_ratio, bus_ratio]` (mặc định `[0.80, 0.15, 0.05]` khi rỗng).
     - `35`: thời gian đã trôi qua trong pha xanh hiện tại (`min(current_phase_time / 60.0, 1.0)`).
   - Giữ cứng `min_green_time = 15`, `yellow_time = 3`, `delta_time = 5`.
   - Nâng cấp `_execute_micro_step()` và `_compute_info()`:
     - Theo dõi từng giây `traci.vehicle.getTimeLoss(vid)` và lưu vào `_micro_vehicle_records[vid]["time_loss"]` để tính chính xác Độ trễ trung bình (`avg_delay_s`).
     - Tính chiều dài hàng đợi theo mét (`total_queue_m` và `lane_queue_lengths_m`) bằng cách tổng hợp `length + minGap` của các xe đang dừng (`speed < 0.1 m/s`) trên mỗi làn vào (theo logic chuẩn `RESCO` / `sumo-rl`).
     - Tính chính xác `lane_queues_pcu` và `outflow_lane_pcu` từng làn với trọng số `0.25` (xe máy), `1.0` (ô tô), `2.0` (xe buýt).
     - Tách riêng phát thải CO2 (`mg`) và nhiên liệu (`ml`) cho `motorcycle`, `car`, và `bus` (`step_co2_bus_mg`, `step_fuel_bus_ml`, `active_buses`).

**Kết quả cần đạt**:
- `python net/build_network.py` chạy thành công, `assert len(tls_conns) == 18`, xác minh đúng cấu trúc `5x2` và RTOR `'s'`.
- `python scenarios/generate_scenarios.py` sinh đủ 4 file kịch bản chuẩn (`duration=3600s`) với thống kê in ra khớp tỷ lệ rẽ `70/15/15` và đội xe `80/15/5` (sai số lấy mẫu < 1%).
- `SumoIntersectionEnv` chạy thông suốt `3,600s` trên cả 4 kịch bản với `0 collisions`, `0 teleports`, `obs.shape == (36,)`.

---

### 4.3. `rl_engineer` (Traffic Signal Control & RL Specialist)

**Global Skills áp dụng**: `ponytail`, `full-output-enforcement`, `coding-standards`, `error-handling`, `verification-loop`, `agent-self-evaluation`, `mle-workflow`, `pytorch-patterns`, `python-patterns`, `agent-introspection-debugging`.

**Repositories tham chiếu (`ref/github-ref.md`)**:
- `Pi-Star-Lab/RESCO`: trích xuất công thức Max-Pressure (`resco_benchmark/agents/max_pressure.py`) và thiết lập baseline Fixed-Time.
- `AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control`: kiến trúc mạng MLP, Replay Buffer, Target Network, Huber Loss và vòng lặp huấn luyện tương tác TraCI.
- `chirayu08/dql-traffic-signal` & `RituPande/DQL-TSC`: định chuẩn hàm thưởng và rời rạc hóa trạng thái cho Tabular Q-Learning.
- `LucasAlegre/sumo-rl`: chuẩn hóa giao diện `act(obs, info)` / `update(...)` theo `action_dim=4, obs_dim=36`.

**Nhiệm vụ cụ thể và cách thực hiện**:
1. **Cập nhật lớp cơ sở ([controllers/base_controller.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/base_controller.py))**:
   - Đổi giá trị mặc định `obs_dim: int = 36` và giữ hợp đồng `act(obs, info) -> int`, `update(...)`, `save()`, `load()`.
2. **Hiệu chỉnh `FixedTimeController` ([controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py))**:
   - Cập nhật `obs_dim: int = 36`.
   - Tính lại thời lượng xanh tối ưu theo công thức Webster cho kịch bản Giờ bình thường (`8,000 xe/giờ`, `70% BN / 30% ĐT`, `0.45 PCU/xe`, tỷ lệ rẽ `70/15/15`, có RTOR và Split-Phasing Đông - Tây), thỏa mãn bắt buộc mọi pha `>= 15.0s` và đối xứng `Pha 2 == Pha 3`:
     - Pha `0` (`NS_STRAIGHT`): `38.0s` (giải tỏa `1,960 xe/giờ/chiều` trên 3 làn).
     - Pha `1` (`NS_LEFT`): `15.0s` (giải tỏa `420 xe/giờ/chiều` trên 1 làn).
     - Pha `2` (`EAST_ALL`): `20.0s` (giải tỏa `1,200 xe/giờ` trên 2 làn, trừ phần RTOR).
     - Pha `3` (`WEST_ALL`): `20.0s` (đối xứng nhánh Đông).
     - Tổng thời gian xanh `93.0s` + `12.0s` vàng bảo vệ = chu kỳ `105.0s`.
   - Kiểm tra điều kiện trong `act()` để không bao giờ trả hành động đổi pha khi `time_in_phase < 15.0`.
3. **Hiệu chỉnh `MaxPressureController` ([controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py))**:
   - Đổi mặc định `min_green: float = 15.0` (tuân thủ chặt quy định đèn xanh tối thiểu `15s`) và `obs_dim: int = 36`, thêm tham số `bus_pcu: float = 2.0`.
   - Cập nhật `ORDERED_INCOMING_LANES` (14 làn) và bảng ánh xạ mới:
     - `PHASE_INCOMING_LANES[0]` (`NS_STRAIGHT`): `["N2J0_0", "N2J0_1", "N2J0_2", "N2J0_3", "S2J0_0", "S2J0_1", "S2J0_2", "S2J0_3"]` (gồm làn rẽ phải `0` vì pha `0` cấp `'G'` ưu tiên giải tỏa nếu RTOR bị kẹt do làn đích đông).
     - `PHASE_OUTGOING_LANES[0]`: `["J02S_1", "J02S_2", "J02S_3", "J02N_1", "J02N_2", "J02N_3", "J02W_0", "J02E_0"]`.
     - `PHASE_INCOMING_LANES[1]` (`NS_LEFT`): `["N2J0_4", "S2J0_4"]`; `OUTGOING`: `["J02E_1", "J02W_1"]`.
     - `PHASE_INCOMING_LANES[2]` (`EAST_ALL`): `["E2J0_0", "E2J0_1"]`; `OUTGOING`: `["J02N_0", "J02W_0", "J02W_1", "J02S_4"]`.
     - `PHASE_INCOMING_LANES[3]` (`WEST_ALL`): `["W2J0_0", "W2J0_1"]`; `OUTGOING`: `["J02S_0", "J02E_0", "J02E_1", "J02N_4"]`.
   - Cập nhật `compute_phase_pressure()` dùng trực tiếp `info["lane_queues_pcu"]` và `info["outflow_lane_pcu"]` (fallback về trọng số trung bình 3 lớp xe `[moto, car, bus]` tính từ `obs[32:35]` khi chạy unit test không có `info`).
4. **Nâng cấp `QLearningController` ([controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py))**:
   - Cập nhật `obs_dim = 36`, thêm `bus_pcu = 2.0`, đọc pha một-hot tại `obs[28:32]` và tỷ lệ 3 nhóm xe tại `obs[32:35]`.
   - Cập nhật `_get_phase_demands()` theo 4 pha mới (`NS_STRAIGHT`, `NS_LEFT`, `EAST_ALL`, `WEST_ALL`) sử dụng `lane_queues_pcu` trực tiếp (hoặc giải mã từ `obs[0:14] * 60.0 * pcu_weight`).
   - Hiệu chỉnh lại ngưỡng rời rạc hóa 3 mức cho dải lưu lượng `8,000 - 14,800 xe/giờ` (`0.45 PCU/xe`):
     - `_bin_curr_demand(demand)`: phân 3 ngưỡng dựa trên phân vị thực nghiệm của tải mới (ví dụ `<= 4.0 PCU`, `<= 12.0 PCU`, `> 12.0 PCU`; kiểm chuẩn tỷ lệ phân bố trạng thái qua 1-2 tập chạy thử trước khi chốt).
     - `_bin_gap(gap)`: phân 3 ngưỡng (`<= 2.0 PCU`, `<= 6.0 PCU`, `> 6.0 PCU`).
   - Giữ cấu trúc `144` trạng thái đồng trục theo pha, `visit_counts` masking, Semi-MDP `gamma_eff` (`dt_stay = 5.0`, `dt_switch = 18.0` ứng với `3s vàng + 15s xanh`), và `alpha_eff` suy giảm theo lượt thăm.
5. **Nâng cấp `DQNController` ([controllers/dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py))**:
   - Đổi `obs_dim = 36` (`Linear(36, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 4)`).
   - Bổ sung theo dõi hoặc đảm bảo `act()` ở chế độ `eval` dùng `torch.inference_mode()` để tối ưu `Inference Time (ms/quyết định)`.
   - Kiểm tra lưu/nạp checkpoint (`dqn_trained.pt`) kèm `obs_dim=36` để không bị nạp nhầm trọng số `30` chiều cũ.
6. **Chuẩn hóa huấn luyện đối chứng Q-Learning vs DQN ([experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py))**:
   - Thiết lập quy trình huấn luyện **công bằng và đồng nhất** giữa Q-Learning và DQN:
     - Cả hai tác tử cùng huấn luyện với `sim_max_time = 3600s`, `min_green_time = 15`, `yellow_time = 3`, `delta_time = 5`.
     - Cùng số tập huấn luyện (ví dụ `60` episodes xoay vòng đủ 4 kịch bản `["normal", "peak", "asym", "dynamic_wave"]` = 15 chu kỳ x 4 kịch bản) với cùng bộ seed (`seed = 42 + ep`).
     - Ghi đầy đủ vào `results/training_log.csv` các cột: `agent, episode, scenario, cumulative_reward, avg_waiting_time, avg_loss, epsilon, throughput, duration_sec, mean_inference_ms`.
     - Dùng `replay_start_size = 500`, `batch_size = 64`, cập nhật Target Network mỗi `500` steps (hoặc mỗi `3-5` episodes), lưu mô hình hội tụ tốt nhất dựa trên đánh giá trung bình cả 4 kịch bản (tránh thiên lệch theo 1 kịch bản dễ như `normal`).

**Kết quả cần đạt**:
- Cả 4 controller (`FixedTimeController`, `MaxPressureController`, `QLearningController`, `DQNController`) tương thích hoàn toàn `obs_dim = 36`, `action_dim = 4`, `min_green = 15s`.
- Đường cong hội tụ trong `results/training_log.csv` thể hiện xu hướng tăng dần và ổn định của `cumulative_reward` cho cả Q-Learning và DQN trên cùng số tập và tập kịch bản.
- Checkpoint mới được lưu sạch tại `models/saved_models/q_learning_trained.npz` và `models/saved_models/dqn_trained.pt`.

---

### 4.4. `benchmark_analyst` (Benchmarking & Data Storytelling Specialist)

**Global Skills áp dụng**: `ponytail`, `full-output-enforcement`, `coding-standards`, `error-handling`, `verification-loop`, `agent-self-evaluation`, `benchmark-methodology`, `benchmark`, `benchmark-optimization-loop`, `dashboard-builder`.

**Repositories tham chiếu (`ref/github-ref.md`)**:
- `Pi-Star-Lab/RESCO`: chuẩn hóa ma trận chạy thực nghiệm đa kịch bản, đa hạt giống và định nghĩa metrics hàng đợi/độ trễ.
- `pagand/Eco-Light`: công thức tổng hợp và phân rã khí thải CO2 theo từng nhóm phương tiện (xe máy, ô tô, xe buýt).
- `LucasAlegre/sumo-rl`: cấu trúc xuất log CSV chi tiết theo từng bước và từng lượt chạy.

**Nhiệm vụ cụ thể và cách thực hiện**:
1. **Cập nhật Batch Benchmark Runner ([experiments/run_benchmark.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/run_benchmark.py))**:
   - Đổi `ALGORITHMS = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]`, `SCENARIOS = ["normal", "peak", "asym", "dynamic_wave"]`, `SEEDS = [42, 101, 202, 303, 404]` (tổng `4 x 4 x 5 = 80` lượt chạy, mỗi lượt `sim_max_time = 3600`).
   - Bỏ `FREE_FLOW_TRAVEL_TIME_SEC = 16.0`. Tính `avg_delay_s` trực tiếp từ `time_loss` tích lũy từng giây của các phương tiện trong `env.get_vehicle_records()`.
   - Tính đầy đủ toàn bộ 8 nhóm chỉ số vào `raw_benchmark_metrics.csv` và `benchmark_summary.csv`:
     - `avg_waiting_time_s`, `in_network_avg_wait_s`
     - `avg_delay_s` (Time Loss trung bình, giây/xe)
     - `mean_queue_veh`, `peak_queue_veh`, `mean_queue_m`, `peak_queue_m`, `mean_queue_pcu`, `peak_queue_pcu`
     - `throughput_veh_h`, `completed_trips`, `demand_veh_h`, `completion_rate_pct`
     - `max_waiting_time_s`, `p95_waiting_time_s` (từ phân bố `accum_wait` của toàn bộ phương tiện trong episode)
     - `total_co2_kg`, `avg_co2_mg_per_veh`, `co2_motorcycle_g`, `co2_car_g`, `co2_bus_g`, `total_fuel_ml`, `fuel_motorcycle_ml`, `fuel_car_ml`, `fuel_bus_ml`
     - `inference_time_mean_ms`, `inference_time_p95_ms`, `inference_time_max_ms` (đo bằng `time.perf_counter_ns()` bọc quanh `controller.act(obs, info)` sau bước warm-up `1` lần trước vòng lặp chính)
     - `fairness_index_s`, `phase_switch_count`, `effective_green_ratio`, `collisions`, `teleports`.
   - Ghi dữ liệu chuỗi thời gian `3,600s` (step-by-step) cho cả 2 kịch bản động lực quan trọng là `peak` (`seed=42` -> `results/peak_dynamics.csv`) và `dynamic_wave` (`seed=42` -> `results/dynamic_wave_dynamics.csv`) để chứng minh phản ứng theo từng khung 15 phút (`900s`, `1800s`, `2700s`).
2. **Cập nhật kiểm định thống kê & xuất bảng ([analysis/export_tables_and_stats.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/export_tables_and_stats.py))**:
   - Mở rộng `metrics_to_test` trong `perform_statistical_tests()` bao gồm thêm `mean_queue_m`, `max_waiting_time_s`, `p95_waiting_time_s`, `avg_co2_mg_per_veh`, `inference_time_mean_ms`.
   - Cập nhật nhãn 4 kịch bản mới (`S1 Normal`, `S2 Peak`, `S3 Asym`, `S4 Dynamic Wave`) và giữ nguyên xử lý `is_deterministic` (không để `t=inf`).
   - Thực hiện Paired t-test riêng giữa **DQN vs Q-Learning** cho `inference_time_mean_ms` và `avg_waiting_time_s`, xuất đầy đủ vào `results/statistical_tests.json`, `results/statistical_test_report.md`, `results/summary_table.md` và `results/summary_table.tex`.
3. **Thiết kế bộ biểu đồ trực quan đầy đủ theo yêu cầu ([analysis/visualize.py](file:///C:/DATA/01_Projects/da2/turn-1/analysis/visualize.py))**:
   - Xây dựng và đồng bộ (DPI=300 tại `results/figures/` và `latex/Hinhve/`) bộ biểu đồ bao quát 100% các chỉ số yêu cầu:
     1. `fig1_waiting_time_delay_comparison.png`: So sánh `Average Waiting Time` (kèm `In-Net Wait`) và `Average Time Loss / Delay` qua 4 kịch bản (có 95% CI error bars).
     2. `fig2_queue_length_comparison.png`: Phân bố `Average Queue Length` theo cả **số xe (`veh`)** và **chiều dài (`m`)** (kèm `PCU`) qua 4 kịch bản.
     3. `fig3_max_p95_waiting_time.png`: So sánh **Thời gian chờ cực đại (`Max`)** và **Phân vị thứ 95 (`P95`)** giữa 4 thuật toán (biểu đồ cột nhóm 2 panel).
     4. `fig4_throughput_co2_comparison.png`: **Thông lượng giải tỏa (`Throughput - veh/h`)** và **Khí thải CO2 (`avg mg/xe` & `tổng kg` phân rã 3 nhóm: Xe máy 80% / Ô tô 15% / Xe buýt 5%)**.
     5. `fig5_dynamic_wave_and_peak_dynamics.png`: Chuỗi thời gian `3,600s` tại `S2 Peak` và `S4 Dynamic Wave` (đánh dấu vạch phân khung `900s`, `1800s`, `2700s` thể hiện khả năng thích ứng khi lưu lượng biến thiên mỗi 15 phút).
     6. `fig6_rl_learning_curves_comparison.png`: Biểu đồ đánh giá quá trình học **Q-Learning vs. DQN** cùng trục số tập huấn luyện (`Cumulative Reward` thô + Moving Average và `Avg Waiting Time`).
     7. `fig7_rl_inference_time_comparison.png`: Biểu đồ đánh giá **Thời gian suy luận (`Inference Time - ms/quyết định`)** so sánh trực tiếp `Q-Learning` vs `DQN` (cùng mốc `Fixed-Time`, `Max-Pressure`), hiển thị Mean, P95 và thanh lỗi / phân bố boxplot.
     8. `fig8_radar_and_switching_tradeoff.png`: Biểu đồ Radar đa mục tiêu và đánh đổi `Phase Switching` / `Effective Green Ratio` (`min_green = 15s`).

**Kết quả cần đạt**:
- Hoàn thành `80/80` lượt benchmark `3,600s`, không có giá trị `NaN`/`Inf`, toàn bộ `collisions == 0` và `teleports == 0`.
- Sinh đủ bộ CSV, JSON thống kê, bảng `.md`/`.tex` và bộ 8 biểu đồ 300 DPI không chồng chữ, đồng bộ sang `latex/Hinhve/`.

---

### 4.5. `qa_engineer` (QA & Reproducibility Engineer)

**Global Skills áp dụng**: `ponytail`, `full-output-enforcement`, `coding-standards`, `error-handling`, `verification-loop`, `agent-self-evaluation`, `python-testing`, `tdd-workflow`, `ai-regression-testing`, `agent-introspection-debugging`.

**Repositories tham chiếu (`ref/github-ref.md`)**:
- `LucasAlegre/sumo-rl` (`tests/`): mẫu kiểm thử vòng đời Gymnasium, reset đa kịch bản và TraCI teardown sạch sẽ.
- `Pi-Star-Lab/RESCO`: các kiểm tra ràng buộc pha, thời gian xanh tối thiểu và tính bất biến dữ liệu.

**Nhiệm vụ cụ thể và cách thực hiện**:
1. **Kiểm thử Phase 1 cho mạng lưới `5x2` & RTOR ([tests/test_phase1.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_phase1.py) & [tests/test_sumo_env.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_sumo_env.py))**:
   - Viết test xác thực:
     - `net/intersection.net.xml` có đúng `14` incoming lanes, `14` outgoing lanes, `18` signal links, các làn Bắc - Nam phân đúng chức năng (`0: R`, `1..3: S`, `4: L`) và Đông - Tây (`0: S+R`, `1: S+L`).
     - `observation_space.shape == (36,)`, các giá trị nằm trong `[0.0, 1.0]`.
     - **Test hành vi RTOR (Right Turn On Red)**: chạy kịch bản kiểm thử ngắn kiểm tra xe rẽ phải tại link `'s'` thực sự đi qua nút trong pha đỏ khi làn đích thông thoáng, nhưng vẫn dừng nhường khi có xe cắt ngang hoặc bị xe đi thẳng phía trước chặn trên làn `E2J0_0`/`W2J0_0`.
     - Kiểm tra xuất hiện cả 3 loại phương tiện (`vType_motorcycle`, `vType_car`, `vType_bus`) đúng tỷ lệ xấp xỉ `80/15/5` và hướng rẽ `70/15/15`.
2. **Kiểm thử 4 thuật toán điều khiển ([tests/test_controllers.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_controllers.py))**:
   - Cập nhật `dummy_obs` lên `(36,)` và `dummy_info` lên `14` làn kèm `active_buses`, `lane_queues_pcu`, `outflow_lane_pcu`.
   - Kiểm tra bắt buộc **`min_green = 15s`** trên `MaxPressureController` (thử chuyển pha tại `t=5s` và `t=10s` phải giữ pha cũ; chỉ được đổi khi `>= 15s`).
   - Kiểm tra `QLearningController` với `bus_pcu=2.0`, rời rạc hóa đúng ngưỡng mới, `visit_counts` masking và Semi-MDP `gamma_eff`.
   - Kiểm tra `DQNController` với `obs_dim=36`, gradient step và save/load checkpoint.
3. **Kiểm thử các chỉ số benchmark mới ([tests/test_benchmark_metrics.py](file:///C:/DATA/01_Projects/da2/turn-1/tests/test_benchmark_metrics.py))**:
   - Viết unit test kiểm tra công thức tính `max_waiting_time_s`, `p95_waiting_time_s`, `mean_queue_m`, `avg_co2_mg_per_veh`, `avg_delay_s` (từ `time_loss`), `inference_time_mean_ms`.
   - Kiểm tra tính toàn vẹn của `results/raw_benchmark_metrics.csv`: đủ `80` dòng (`4 algos x 4 scenarios x 5 seeds`), `0` collisions, `0` teleports, không có `NaN`.
4. **Cập nhật công cụ kiểm định tái lập & demo GUI ([scripts/verify_reproducibility.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py), [scripts/run_gui.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/run_gui.py))**:
   - Cập nhật danh sách file kiểm tra (`4` file `.rou.xml` mới, `80` dòng benchmark, các hình `fig1`..`fig8` mới, kích thước checkpoint `obs_dim=36`).
   - Cập nhật `run_gui.py` cho 4 kịch bản mới (`normal`, `peak`, `asym`, `dynamic_wave`), hiển thị log cả tỷ lệ Xe máy / Ô tô / Xe buýt và tên pha mới (`Pha 2: Nhánh Đông Toàn phần`, `Pha 3: Nhánh Tây Toàn phần`).
   - Thực thi `pytest -v`, `ruff check .`, kiểm tra determinism 100% khi lặp lại cùng seed trên cùng kịch bản.

**Kết quả cần đạt**:
- `pytest -v` đạt 100% PASS (không bỏ qua test).
- `ruff check` sạch lỗi; `python scripts/verify_reproducibility.py` trả về `[STATUS: SUCCESS]`.
- Xác nhận trực quan trên `sumo-gui` không xảy ra kẹt cứng (`gridlock`) tại các khung cao điểm `14,800 xe/giờ` hoặc lệch hướng `12,000 xe/giờ`.

---

### 4.6. `research_writer` (Academic Research, LaTeX & Quality Gate Specialist)

**Global Skills áp dụng**: `ponytail`, `full-output-enforcement`, `coding-standards`, `error-handling`, `verification-loop`, `agent-self-evaluation`, `humanizer`, `viet-ai-detector`, `multilingual-ai-human-text-detection`, `article-writing`, `scientific-thinking-literature-review`.

**Repositories & Tài liệu tham chiếu**: Toàn bộ các bài báo trong `ref/paper/` và 6 nhóm repo trong `ref/github-ref.md`.

**Nhiệm vụ cụ thể và cách thực hiện**:
1. **Cập nhật toàn bộ các chương LaTeX liên quan (`latex/Chuong/*.tex`)**:
   - `0_3_Tom_tat_noi_dung.tex` & `0_4_Tom_tat_noi_dung_English.tex`: cập nhật tóm tắt cấu hình `5x2`, rẽ phải khi đèn đỏ, đội xe `80/15/5`, `min_green=15s`, `80` lượt mô phỏng `3,600s`, kết quả định lượng mới.
   - `3_Cong_nghe.tex`: mô tả mặt cắt mới (`Bắc - Nam 5 làn: 1 phải, 3 thẳng, 1 trái`; `Đông - Tây 2 làn: 1 thẳng+phải, 1 thẳng+trái`, dài `400m`), bảng `18` Signal Links, bảng `8` pha Split-Phasing Đông - Tây kèm cơ chế RTOR `'s'`, thông số 3 loại xe (gồm xe buýt `2.0 PCU`), không gian quan sát `36` chiều, và thiết kế 4 kịch bản (`8,000` - `14,800` - `12,000` - `sóng động 4 khung 15 phút`).
   - `4_Ket_qua_thuc_nghiem.tex`: thay toàn bộ bảng số liệu và nhúng bộ biểu đồ mới (`fig1`..`fig8`), phân tích đủ 8 nhóm chỉ số bao gồm `Max/P95 Waiting Time`, `CO2 mg/xe`, và mục riêng so sánh quá trình học `Q-Learning vs. DQN` (`Learning Curve` và `Inference Time ms/quyết định`).
   - `5_Giai_phap_dong_gop.tex` & `6_Ket_luan.tex`: bàn luận tác động của RTOR `'s'` và xe buýt `5%` lên giải tỏa hàng đợi, đánh đổi tốc độ suy luận giữa bảng tra O(1) của Q-Learning và mạng nơ-ron DQN.
2. **Đồng bộ tài liệu dự án và bộ slide bảo vệ**:
   - Cập nhật [README.md](file:///C:/DATA/01_Projects/da2/turn-1/README.md), [docs/presentation_slides.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.md), [docs/presentation_slides.html](file:///C:/DATA/01_Projects/da2/turn-1/docs/presentation_slides.html), [docs/oral_presentation_speech.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/oral_presentation_speech.md), [docs/defense_qa_guide.md](file:///C:/DATA/01_Projects/da2/turn-1/docs/defense_qa_guide.md).
3. **Thực thi cổng chống AI Slop nghiêm ngặt**:
   - Biên tập toàn bộ văn bản qua quy trình `humanizer`: loại bỏ mọi cấu trúc sáo rỗng, câu đối lập giả ("không chỉ X mà còn Y"), từ ngữ thổi phồng, dấu gạch ngang dài (em-dash), và tuyệt đối không dùng icon/emoji trong tài liệu kỹ thuật hoặc báo cáo.
   - Chạy `python scripts/quality_gate_eval.py` và `python scripts/print_quality_report.py` xác nhận toàn bộ các chương đạt `Human-written`, `AI buzzwords = 0`.
   - Biên dịch `pdflatex` + `biber` sinh file `latex/DoAn.pdf` sạch lỗi tham chiếu và lỗi tràn khung hình.

**Kết quả cần đạt**:
- Toàn bộ số liệu trong `latex/Chuong/*.tex`, `README.md`, `docs/*` khớp 100% với `results/benchmark_summary.csv`, `results/statistical_tests.json` và `results/training_log.csv`.
- `quality_gate_eval.py` đạt `Human-written` 100%, `latex/DoAn.pdf` biên dịch thành công với mã thoát `0`.

---

## 5. DANH MỤC TIÊU CHÍ NGHIỆM THU TỔNG THỂ (DEFINITION OF DONE)

Đợt điều chỉnh toàn diện chỉ được phép phê duyệt hoàn thành khi đáp ứng đồng thời các tiêu chí định lượng sau:

1. **Hình học & Giao thông SUMO**: Nút giao `5x2` (`400m` mỗi nhánh, `18` links, `8` pha), xe buýt chiếm `5%` (`2.0 PCU`), xe máy `80%` (`0.25 PCU`), ô tô `15%` (`1.0 PCU`), tỷ lệ rẽ `70/15/15`, và RTOR `'s'` vận hành đúng điều kiện vật lý tại `sumo-gui` và headless.
2. **Thời gian xanh tối thiểu**: Khẳng định qua unit test và log chạy thật rằng không có bất kỳ pha xanh nào bị cắt trước `15.0s` trên toàn bộ 4 thuật toán.
3. **Kịch bản đầy đủ 3,600s**: Hoàn tất `4` kịch bản mới (`normal` 8,000 xe/giờ, `peak` 14,800 xe/giờ, `asym` 12,000 xe/giờ 55/45, `dynamic_wave` 4 khung 15 phút) với `0` va chạm và `0` teleport qua toàn bộ `80` lượt benchmark.
4. **Đo đạc & So sánh RL công bằng**: Xuất đủ `8` nhóm chỉ số định lượng (bao gồm `Max/P95 Waiting Time`, `CO2 mg/xe`, `Queue length veh & m`, `Time Loss Delay`, `Learning Curve` và `Inference Time ms/quyết định` cho `Q-Learning vs. DQN`) cùng bộ biểu đồ 300 DPI.
5. **Kiểm chứng & Văn phong**: `pytest -v` pass 100%, `verify_reproducibility.py` báo `[STATUS: SUCCESS]`, `quality_gate_eval.py` báo `Human-written` với `0` AI slop, và `latex/DoAn.pdf` biên dịch sạch sẽ.
