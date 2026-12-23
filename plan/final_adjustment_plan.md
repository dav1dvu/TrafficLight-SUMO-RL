# BẢN ĐẶC TẢ ĐIỀU CHỈNH CUỐI CÙNG (COLD-START IMPLEMENTATION BLUEPRINT)

**Dự án:** Tối ưu đèn giao thông tại ngã tư sử dụng thuật toán học tăng cường (`TrafficLight-SUMO-RL`)  
**Phạm vi:** Điều khiển tín hiệu đèn giao thông Mixed Traffic Việt Nam từ ngã tư cơ bản đối xứng `3x3` chuyển giao sang ngã tư bất đối xứng thực tế `5x3` (`Zero-Shot` & `Fine-Tuned`)  
**Trạng thái:** Đã chốt 100% yêu cầu với chủ dự án — Sẵn sàng giao cho Agent triển khai ở phiên làm việc kế tiếp  
**Nguyên tắc bắt buộc cho Agent thực thi:**
1. Đọc `.agents/SKILLS_CATALOG.md`, `.messages/TEAM_ROSTER.md` và nạp các Global Skills (`ponytail`, `coding-standards`, `mle-workflow`, `pytorch-patterns`, `python-patterns`, `python-testing`, `tdd-workflow`, `verification-loop`, `agent-self-evaluation`) trước khi sửa code.
2. Tuyệt đối **không thêm kỹ thuật/thuật toán mới**, **không cài heuristic gọt đẽo số liệu**, và **không ép RL phải thắng `Fixed-Time`**. Kết luận *"RL thắng ở điều kiện X / chỉ số Y nhưng không thắng tuyệt đối ở điều kiện Z"* là kết luận khoa học hợp lệ của đồ án.
3. Nếu phát sinh bất kỳ điểm nào chưa rõ trong quá trình thực thi, phải hỏi lại người dùng, tuyệt đối không làm mò / không bịa số liệu.

---

## 0. TÓM TẮT 4 QUYẾT ĐỊNH KIẾN TRÚC ĐÃ KHÓA (LOCKED DECISIONS)

1. **Định nghĩa "Ngã tư `3x3` cơ bản" $\rightarrow$ "Ngã tư `5x3` Mixed Traffic" (Giữ nguyên 100% mạng lưới & kịch bản luồng xe hiện có):**
   - Cả hai ngã tư đều mô phỏng **dòng giao thông hỗn hợp đặc thù Việt Nam** (`70% xe máy [0,25 PCU]`, `25% ô tô con [1,0 PCU]`, `5% xe buýt [2,0 PCU]`, mô hình phân làn phụ **`Sublane SL2015`** `--lateral-resolution 0.8`, và cơ chế rẽ phải khi đèn đỏ **`RTOR 's'`**).
   - **`3x3` cơ bản (`net/3x3/`, `scenarios/3x3/`)**: "Cơ bản" về mặt **hình học đơn giản và đối xứng** — mỗi hướng 3 làn chuyên biệt (`0: R [RTOR 's'], 1: S, 2: L`), 12 làn vào/ra, nhánh 400m, phân bổ lưu lượng đối xứng `50/50` BN–ĐT, tỷ lệ rẽ đồng nhất `60% thẳng / 20% phải / 20% trái`, tải `normal = 6.000 xe/giờ` và `peak = 11.100 xe/giờ`.
   - **`5x3` thực tế (`net/5x3/`, `scenarios/5x3/`)**: Hình học **bất đối xứng** lấy ý tưởng từ nút giao Đại La – Giải Phóng – Trường Chinh (Hà Nội) — trục chính BN 5 làn (`0: R, 1..3: S, 4: L`), trục phụ ĐT 3 làn (`0: R, 1: S, 2: L`), 16 làn vào/ra, lưu lượng lệch `60/40` BN–ĐT (`NS: 70/15/15`, `EW: 15% thẳng / 20% phải / 65% rẽ trái`), tải `normal = 8.000 xe/giờ` và `peak = 14.800 xe/giờ`.
   - **Không chỉnh sửa** các file trong `net/*` và giữ nguyên logic sinh kịch bản chính trong `scenarios/generate_scenarios.py` (chỉ xóa phần `--fd-sweep`).

2. **Chuẩn hóa 4 Thuật Toán về Đúng Bản Cốt Lõi Kinh Điển (Tham chiếu `ref/paper/` & `ref/github-ref.md`):**
   - Chỉ giữ **ràng buộc vận hành bắt buộc** để chạy mô phỏng an toàn: thời gian xanh tối thiểu **`min_green = 15s`**, đèn vàng chuyển tiếp **`yellow = 3s`**, quy đổi đơn vị **`PCU`** cho xe hỗn hợp và vector quan sát **`32D`** cấp độ luồng di chuyển (12 movements) để nạp thẳng mô hình từ `3x3` sang `5x3`.
   - **Gỡ bỏ triệt để** các biến thể/kỹ thuật thêm vào ở vòng trước:
     - Gỡ bỏ `FRAPQNetwork` (`FRAP-DQN`) và `lane_scales`.
     - Gỡ bỏ `Binary 720×2 Q-Learning` (`KEEP/SWITCH`), mặt nạ `candidate_actions` và `visit_counts`.
     - Gỡ bỏ cắt vùng hai khoảng cách `ATS 85m / RESCO 150m` (`DETECTOR_RANGE_M`, `EFFECTIVE_RANGE_M`, `max150_85`).
     - Gỡ bỏ các heuristic ngoại lai: `lane_norm_exp = 0.5`, `hysteresis = 6.0`, bộ ép chuyển pha `max_red_time = 120.0`, phạt ẩn `_phase_red_wait_s > 60s`, và phạt đúp `switch_penalty = 120.0`.
     - Gỡ bỏ cơ chế ép `EarlyStoppingMonitor` phải thắng `Fixed-Time` (`beats_fixed_time`).

3. **Chế độ chuyển giao từ `3x3` sang `5x3`:**
   - Đánh giá đầy đủ cả **Zero-Shot** (đóng băng mô hình đã train trên `3x3`, đem chạy thẳng trên `5x3`) và **Fine-Tuned** (khởi tạo từ checkpoint `3x3`, tinh chỉnh tiếp trên `5x3` với tốc độ học & $\epsilon$ nhỏ hơn).

4. **Tinh gọn Chỉ số, Biểu đồ & Gỡ bỏ Fundamental Diagram ($k-v-q$):**
   - **Xóa hoàn toàn** hạng mục Fundamental Diagram ($k-v-q$).
   - Tập trung đo đạc, lập bảng và kiểm định thống kê (`One-Way ANOVA`, `Paired Student's t-test`, `Wilcoxon`, `Cohen's d`) xoay quanh **4 nhóm chỉ số chính**:
     1. **Thời gian chờ & độ trễ trung bình** (`system_avg_wait_s`, `avg_waiting_time_s`, `avg_delay_s`).
     2. **Chiều dài hàng đợi trung bình** (`mean_queue_veh`, `mean_queue_m`, `mean_queue_pcu`).
     3. **Thông lượng** (`throughput_veh_h`, `completion_rate_pct`).
     4. **Thời gian tín hiệu đèn thực tế** *(bổ sung thống kê trực tiếp từng pha)*: thời lượng xanh trung bình mỗi lượt cấp cho từng pha (`mean_green_p0_s..mean_green_p3_s`), tổng tỷ trọng xanh từng pha, chu kỳ đèn thực tế trung bình (`mean_cycle_s`), số lần chuyển pha (`phase_switch_count`) và tỷ lệ xanh hiệu dụng (`effective_green_ratio`).

---

## 1. CƠ SỞ THAM CHIẾU CHUẨN CỐT LÕI CHO MÔI TRƯỜNG & 4 THUẬT TOÁN

| Thành phần | Công trình & Repo chuẩn trong `ref/` | Công thức / Kiến trúc cốt lõi áp dụng |
| :--- | :--- | :--- |
| **Môi trường MDP, State `32D` & Reward** | - `LucasAlegre/sumo-rl` (`ref/github-ref.md` #1)<br>- Zheng et al., *LIT: Diagnosing RL for TSC*, 2019 (`ref/paper/LIT_DiagnosingRL_for_TSC_2019.md` §3.2 & §4.3.1)<br>- Ault & Sharon, *RESCO*, NeurIPS 2021 (`ref/paper/RESCO_benchmark_NeurIPS2021.md` §2.2) | - **State `32D`** theo 12 luồng `N/S/E/W × {R, S, L}` (trung bình mỗi làn trên toàn nhánh 400m, không cắt 85m/150m):<br>  `obs[0:12]` = hàng đợi dừng PCU/làn (`/ 40.0`);<br>  `obs[12:24]` = độ chiếm dụng làn `occupancy %` (`/ 100.0`);<br>  `obs[24:28]` = one-hot pha xanh hiện tại (`4`);<br>  `obs[28:31]` = tỷ lệ `[moto, car, bus]`;<br>  `obs[31]` = thời gian xanh đã giữ `min(t_green / 120.0, 1.0)`.<br>- **Action**: Chọn 1 trong 4 pha xanh $a_t \in \{0, 1, 2, 3\}$. Giữ pha tiến $\Delta t = 5\text{s}$; đổi pha (khi đã đủ `min_green = 15s`) thi hành `3s` vàng + `15s` xanh ($\Delta t = 18\text{s}$).<br>- **Reward (theo Định lý 4.3.1 của LIT)**: âm hàng đợi dừng PCU trung bình trên các làn có đèn điều khiển (loại trừ 4 làn RTOR `_0`):<br>  $r_{1\text{s}} = -\frac{1}{|L_{\text{ctrl}}|} \sum_{l \in L_{\text{ctrl}}} q_{\text{pcu}}(l)$, tích lũy chiết khấu bước $R_t = \sum_{k=0}^{\Delta t - 1} \gamma_{1\text{s}}^k r_{t+k}$. |
| **1. `Fixed-Time`** | - F. V. Webster (1958)<br>- Wei et al., *A Survey on TSC Methods* (`ref/paper/Survey_TSC_Methods_Wei2019.md` §3.1)<br>- `Pi-Star-Lab/RESCO` (`Fixed-time`) | Chu kỳ cố định xoay vòng `0 -> 1 -> 2 -> 3` tính từ công thức Webster: $y_p = \max_{m \in \mathcal{M}_p}(q_m / S_m)$, $Y = \sum_p y_p$, $C_0 = \frac{1,5 L + 5}{1 - Y}$ (giới hạn $[68, 150]\text{s}$), $g_p \propto \frac{y_p}{Y}(C_0 - 4 t_{\text{yellow}})$ với ràng buộc $g_p \ge 15\text{s}$. *(Hiện trạng `controllers/fixed_time.py` đã chuẩn 100%, giữ nguyên)*. |
| **2. `Max-Pressure`** | - Varaiya (2013)<br>- Wei et al., *Survey* (`ref/paper/Survey_TSC_Methods_Wei2019.md` §3.6, Algorithm 1)<br>- `Pi-Star-Lab/RESCO` (`max_pressure.py`) | Tại nút giao đơn lập biên thoát tự do (`out_pressure = 0`, loại trừ 4 làn RTOR `_0`), áp lực pha $p$ là tổng hàng đợi dừng PCU của các làn vào thuộc pha $p$ đọc từ `obs[0:12]`:<br>$P_p = \sum_{m \in \mathcal{M}_p} n_m \cdot (\text{obs}[m] \cdot 40,0)$.<br>Khi `time_in_phase < 15s`: giữ pha hiện tại; khi `time_in_phase >= 15s`: chọn $p^* = \arg\max_p P_p$ (ưu tiên giữ pha hiện tại nếu bằng điểm cực đại). Không dùng `hysteresis`, `lane_norm_exp`, `max_red_time`, `ATS 85m`. |
| **3. `Q-Learning`** | - Watkins & Dayan (1992)<br>- `LucasAlegre/sumo-rl` (`ql_agent.py`)<br>- Bouderba & Moussa (2019) (`ref/paper/Reinforcement Learning (Q-LEARNING)...md` §4.1–4.2)<br>- Maiti & Chilukuri (`ref/paper/Traffic Signal Control for An Isolated Intersection...md` §III–IV) | **Tabular Q-Learning chuẩn 4 hành động** $a \in \{0, 1, 2, 3\}$, bảng $Q \in \mathbb{R}^{648 \times 4}$:<br>- Trạng thái $s = (b_0, b_1, b_2, b_3, p_{\text{curr}}, b_{\text{dur}})$:<br>  + $b_p \in \{0, 1, 2\}$ ($p=0..3$): hàng đợi PCU/làn của pha $p$ từ `obs[0:12]` chia 3 mức (`<= 3.0`, `(3.0, 10.0]`, `> 10.0` PCU/làn) $\rightarrow 3^4 = 81$ mức;<br>  + $p_{\text{curr}} \in \{0, 1, 2, 3\}$: pha xanh hiện tại từ `obs[24:28]`;<br>  + $b_{\text{dur}} \in \{0, 1\}$: thời gian xanh hiện tại từ `obs[31]` (`<= 30s` vs `> 30s`).<br>  $\Rightarrow 81 \times 4 \times 2 = 648$ trạng thái (bất biến 100% giữa `3x3` và `5x3`).<br>- Khi `time_in_phase < 15s`: giữ `p_curr`; khi `>= 15s`: $\epsilon$-greedy trên $\{0, 1, 2, 3\}$.<br>- Cập nhật Bellman chuẩn: $Q(s, a) \leftarrow Q(s, a) + \alpha [R_t + \gamma_{\text{eff}}(1 - d_t)\max_{a'} Q(s', a') - Q(s, a)]$ với $\gamma_{\text{eff}} = \gamma^{\Delta t / 5}$. |
| **4. `DQN`** | - Mnih et al. (*Nature*, 2015)<br>- `AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control` (`ref/github-ref.md` #2)<br>- Qi et al. (`ref/paper/Traffic-Signal-Control-with-Deep-Q-Learning-Network-DQN...md` Alg. 1)<br>- `Pi-Star-Lab/RESCO` (`IDQN`, `target_update = 500`) | **MLP DQN chuẩn** xấp xỉ $Q(s, a; \theta)$ trên đầu vào `32D` $\rightarrow$ `4` pha:<br>$\text{Linear}(32, 128) \rightarrow \text{ReLU} \rightarrow \text{Linear}(128, 64) \rightarrow \text{ReLU} \rightarrow \text{Linear}(64, 4)$.<br>- Bộ đệm vòng `ReplayBuffer` lấy mẫu ngẫu nhiên đồng đều (`capacity = 50.000`, `batch_size = 64`).<br>- Mạng đích `target_net` ($\theta^-$) đồng bộ cứng $\theta^- \leftarrow \theta$ sau mỗi `target_update_freq = 500` bước gradient.<br>- Mục tiêu Bellman chuẩn: $y_t = R_t + \gamma_{\text{eff}}(1 - d_t)\max_{a'} Q(s_{t+1}, a'; \theta^-)$, hàm mất mát Smooth L1 (Huber), bộ tối ưu Adam (`lr = 5e-4` khi train `3x3`, `lr = 1e-4` khi fine-tune `5x3`, `grad_clip = 1.0`).<br>- Khi `time_in_phase < 15s`: giữ `p_curr`; khi `>= 15s`: $\epsilon$-greedy trên $\{0, 1, 2, 3\}$. |

---

## 2. DANH MỤC TỆP CẦN XÓA & CẦN CHỈNH SỬA CHI TIẾT (THEO THỨ TỰ THỰC THI)

### Bước A1 — Dọn bỏ triệt để hạng mục Fundamental Diagram ($k-v-q$) & test cũ
1. **Xóa các tệp sau khỏi repository:**
   - `experiments/run_fundamental_diagram.py`
   - `analysis/fundamental_diagram.py`
   - `tests/test_fundamental_diagram.py`
   - `tests/test_stage1_blueprint.py` *(chứa các assert cũ ép dùng `FRAPQNetwork` và `Binary 720×2`)*
   - `.github/workflows/fundamental_diagram.yml`
   - Xóa thư mục `results/fd/` và các ảnh `results/figures/fig_fd_*.png`, `latex/Hinhve/fig_fd_*.png`.
2. **Làm sạch tham chiếu FD trong các tệp liên quan:**
   - `scenarios/generate_scenarios.py`: xóa hằng số `FD_DEMAND_LEVELS`, hàm sinh kịch bản quét FD và cờ CLI `--fd-sweep`. Giữ nguyên 100% logic sinh kịch bản `normal` / `peak` của `3x3` và `5x3`.
   - `cloud/merge_benchmark_shards.py`: bỏ lựa chọn `"fd"` khỏi `--mode` (chỉ giữ `["benchmark", "dynamics"]`).

### Bước A2 — Chuẩn hóa `controllers/base_controller.py` và `env/sumo_env.py`
1. **`controllers/base_controller.py`:**
   - Xóa `DETECTOR_RANGE_M`, `EFFECTIVE_RANGE_M`, `OBS_EFFECTIVE_PCU_SCALE`. Giữ `OBS_QUEUE_PCU_SCALE = 40.0`, `OBS_OCCUPANCY_SCALE = 100.0`, `OBS_PHASE_TIME_SCALE = 120.0`.
   - Cập nhật `extract_phase_demands_32d(obs, signal_mode, topology="5x3", curr_phase=None, per_lane=False)`:
     - Luôn đọc hàng đợi dừng PCU/làn từ `obs[0:12]` (`val_per_lane = clip(obs[idx], 0, 1) * OBS_QUEUE_PCU_SCALE`) cho cả 4 pha một cách đồng nhất (không phân nhánh `curr_phase` sang `obs[12:24]`).
     - Nhân với `mov_counts[idx]` từ `TOPOLOGY_CONFIGS[topology]["movement_lane_counts"]`; trả về trung bình `total_pcu / total_lanes` nếu `per_lane=True`, ngược lại trả về `total_pcu`.
   - Thêm helper dùng chung `infer_time_in_phase_from_obs(obs) -> float`: trả về `float(np.clip(obs[31], 0.0, 1.0)) * OBS_PHASE_TIME_SCALE` để mọi controller kiểm tra `min_green = 15.0s` thống nhất từ `obs[31]`.
2. **`env/sumo_env.py`:**
   - Xóa toàn bộ biến/phương thức Fundamental Diagram (`collect_fd_series`, `fd_window_s`, `fd_warmup_s`, `_fd_*`, `_record_fd_micro_step`, `get_fd_records`) và xóa `_phase_red_wait_s`, `DETECTOR_RANGE_M`, `EFFECTIVE_RANGE_M`.
   - **`_compute_observation()`**:
     - `obs[0:12]`: với mỗi làn vào, tính tổng PCU các xe đang dừng (`speed < 0.1 m/s`) trên toàn chiều dài làn (400m); lấy trung bình theo nhóm làn của từng luồng trong `ORDERED_MOVEMENTS`, chia cho `40.0`.
     - `obs[12:24]`: với mỗi làn vào, lấy độ chiếm dụng phần trăm `LAST_STEP_OCCUPANCY` từ subscription làn của SUMO (`_last_lane_subs` hoặc `traci_conn.lane.getLastStepOccupancy(lane)`); lấy trung bình theo nhóm làn của từng luồng, chia cho `100.0`.
     - `obs[24:28]`: one-hot `current_action` (`4` chiều).
     - `obs[28:31]`: tỷ lệ `[moto_ratio, car_ratio, bus_ratio]` trên các làn vào (fallback `[0.70, 0.25, 0.05]` khi mạng rỗng).
     - `obs[31]`: `min(float(self.current_phase_time) / 120.0, 1.0)`.
   - **`_execute_micro_step()` (Hàm thưởng chuẩn LIT)**:
     - Tính tổng `halting_pcu` của các xe có `speed < 0.1` trên `self.CONTROLLED_INCOMING_LANE_SET` (loại trừ 4 làn RTOR `_0`).
     - Đặt `n_ctrl = float(max(len(self.CONTROLLED_INCOMING_LANES), 1))` (`8.0` trên `3x3`, `12.0` trên `5x3`).
     - `micro_reward = -(halting_pcu / n_ctrl)` (không cộng phạt ẩn `_phase_red_wait_s`, không trừ đúp phạt vàng nhân tạo).
     - Cập nhật đồng bộ `_compute_reward()` fallback theo cùng đơn vị `-(halting_pcu / n_ctrl)` trên `CONTROLLED_INCOMING_LANES` (vẫn thỏa mãn `micro_reward == 0.0` khi chỉ có xe dừng trên làn RTOR `_0`).
   - **Bổ sung thống kê Thời gian tín hiệu đèn thực tế (`Signal Timing Telemetry`)**:
     - Trong `reset()` và `_execute_micro_step()`: theo dõi mỗi giây xanh thực tế của từng pha `p in {0, 1, 2, 3}`:
       - `self._phase_green_total_s = [0.0, 0.0, 0.0, 0.0]` (tổng số giây xanh cấp cho pha `p` trong suốt tập).
       - `self._phase_green_holds: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}` và bộ đếm lượt giữ xanh hiện tại `self._active_green_run_s = 0.0`: mỗi khi chuyển từ xanh sang vàng (hoặc khi kết thúc tập `sim_step >= sim_max_time` với `_active_green_run_s > 0`), ghi nhận độ dài lượt xanh đó vào `_phase_green_holds[active_phase]`.
     - Trong `_compute_info()`: xuất thêm các khóa tường minh:
       - `"phase_green_total_s"`: `[round(x, 2) for x in self._phase_green_total_s]`
       - `"mean_green_p0_s"`, `"mean_green_p1_s"`, `"mean_green_p2_s"`, `"mean_green_p3_s"`: trung bình thời lượng mỗi lượt cấp xanh của pha `0..3` (giây; bằng `0.0` nếu pha chưa từng được bật).
       - `"mean_cycle_s"`: chu kỳ thực tế trung bình $= \sum_{p=0}^{3} \bar{g}_p + 4 \cdot t_{\text{yellow}}$ (giây).

### Bước A3 — Hiện thực chuẩn cốt lõi cho 4 Bộ Điều Khiển (`controllers/`)
1. **`controllers/fixed_time.py`:**
   - **Giữ nguyên 100%** (công thức Webster 1958 và thời lượng các pha hiện có đã chuẩn mực và tương thích toàn bộ test).
2. **`controllers/max_pressure.py`:**
   - Viết gọn lại đúng chuẩn **Varaiya (2013) / `Pi-Star-Lab/RESCO`**:
     - Giữ chữ ký `__init__` tương thích ngược nhưng đặt mặc định chuẩn cốt lõi: `min_green: float = 15.0`, `hysteresis: float = 0.0` (không ngưỡng trễ nhân tạo), bỏ `lane_norm_exp`, bỏ `max_red_time` override, bỏ `ATS 85m / 150m`.
     - `compute_phase_pressure` & `_compute_pressures_32d(obs)`: tính tổng hàng đợi dừng PCU của từng pha `p in 0..3` từ `extract_phase_demands_32d(obs, self.signal_mode, self.topology, per_lane=False)` (với `border_sink_exit=True` cho nút đơn lập thì `out_pressure = 0.0`).
     - Trong `act(obs, info)`: cập nhật `time_in_phase` (trừ `step_yellow_time_s`); nếu `time_in_phase < self.min_green` thì giữ `self.current_action`; ngược lại chọn pha có `P_p` lớn nhất (nếu `P[current_action] >= max(P) - self.hysteresis` thì giữ nguyên `current_action` để tránh đổi pha khi áp lực bằng nhau).
3. **`controllers/q_learning.py`:**
   - Thay thế toàn bộ logic `Binary 720×2` bằng **Tabular Q-Learning chuẩn 4 hành động (`Watkins 1992` / `sumo-rl`)**:
     - `NUM_QUEUE_BINS = 3`, `NUM_PHASES = 4`, `NUM_DUR_BINS = 2` $\Rightarrow$ `NUM_STATES = (3 ** 4) * 4 * 2 = 648`, `action_dim = 4`, `q_table.shape == (648, 4)`, `visit_counts.shape == (648, 4)`.
     - `discretize_state(obs, info=None) -> int`:
       - Lấy hàng đợi dừng trung bình PCU/làn của 4 pha `per_lane = extract_phase_demands_32d(obs, self.signal_mode, self.topology, per_lane=True)`.
       - Rời rạc hóa mỗi pha $p \in \{0,1,2,3\}$ thành $b_p \in \{0, 1, 2\}$ theo ngưỡng `<= 3.0`, `<= 10.0`, `> 10.0` PCU/làn.
       - Lấy pha hiện tại $p_{\text{curr}} \in \{0,1,2,3\}$ từ `obs[24:28]` và mức thời gian xanh $b_{\text{dur}} \in \{0, 1\}$ từ `obs[31]` (`<= 30.0 / 120.0` $\rightarrow 0$, `> 30.0 / 120.0` $\rightarrow 1$).
       - Mã hóa đa thức cơ số hỗn hợp sang chỉ số `state_idx in [0, 647]`.
     - `act(obs, info=None) -> int`:
       - Ràng buộc bắt buộc: kiểm tra thời gian xanh đã giữ (`time_in_phase` theo `step_time`/`step_yellow_time_s` đồng bộ `obs[31]`); nếu `time_in_phase < 15.0` thì trả về `curr_phase`.
       - Khi `time_in_phase >= 15.0`: nếu `self.training` và `rng.random() < self.epsilon` thì chọn ngẫu nhiên đồng đều trong `{0, 1, 2, 3}`; ngược lại chọn `argmax_{a in 0..3} q_table[state_idx, a]` (tie-break ưu tiên giữ `curr_phase` nếu đồng điểm cao nhất).
     - `update(obs, action, reward, next_obs, done, info=None)`:
       - Tính `dt = float(info.get("step_dt_s", self.dt_stay))` (nếu có) và $\gamma_{\text{eff}} = \gamma^{\Delta t / 5.0}$.
       - Lấy phần thưởng bước `r = float(info.get("step_discounted_reward", reward)) * self.reward_scale` (không trừ `switch_penalty`).
       - Cập nhật Bellman chuẩn: `td_target = r if done else r + gamma_eff * np.max(self.q_table[next_state])`; `self.q_table[state, action] += alpha_eff * (td_target - self.q_table[state, action])`.
     - `save(filepath)` & `load(filepath, preserve_topology=True)`: lưu/nạp `.npz` chứa `q_table (648, 4)`, `visit_counts (648, 4)`, `obs_dim = 32`, `signal_mode`, `epsilon`, `alpha`, `gamma`.
4. **`controllers/dqn.py`:**
   - Thay `FRAPQNetwork` bằng **`QNetwork` MLP chuẩn (`Mnih 2015` / `AndreaVidali`)**:
     ```python
     class QNetwork(nn.Module):
         def __init__(self, obs_dim: int = 32, action_dim: int = 4) -> None:
             super().__init__()
             self.net = nn.Sequential(
                 nn.Linear(obs_dim, 128),
                 nn.ReLU(),
                 nn.Linear(128, 64),
                 nn.ReLU(),
                 nn.Linear(64, action_dim),
             )

         def forward(self, x: torch.Tensor) -> torch.Tensor:
             return self.net(x)
     ```
   - `DQNController`:
     - Ràng buộc bắt buộc duy nhất trong `act(obs, info=None)`: nếu `time_in_phase < 15.0` thì giữ `curr_phase`; khi `>= 15.0` dùng $\epsilon$-greedy chuẩn trên `{0, 1, 2, 3}` (không `max_red_time` override, không `switch_penalty`).
     - Sử dụng `ReplayBuffer` vòng chuẩn (`capacity = 50000`, `batch_size = 64`), cập nhật cứng mạng đích `target_net.load_state_dict(policy_net.state_dict())` mỗi `target_update_freq = 500` bước gradient (`RESCO IDQN` / `Mnih 2015`).
     - Mục tiêu DQN chuẩn: `next_q = self.target_net(next_obs_t).max(dim=1)[0]`; `target_q = rew_t + gamma_t * (1.0 - done_t) * next_q`; Smooth L1 Loss (`Huber`), Adam (`lr = 5e-4` mặc định, `1e-4` khi `--finetune`), `clip_grad_norm_(..., 1.0)`.
     - `save()` & `load(..., preserve_topology=True)`: lưu/nạp `policy_net_state_dict`, `target_net_state_dict`, `obs_dim=32`, `action_dim=4`, `signal_mode` tương thích 100% giữa `3x3` và `5x3`.

### Bước A4 — Gỡ bỏ cơ chế ép thắng `Fixed-Time` trong `experiments/train_agents.py` & `.github/workflows/train_agents.yml`
1. **`experiments/train_agents.py`:**
   - Gỡ bỏ `beats_fixed_time`, `beats_overall`, `beats_regimes`, `regime_baselines` khỏi `EarlyStoppingMonitor` và `_is_better_checkpoint`:
     - `EarlyStoppingMonitor.step(cycle, epsilon, val_metrics, has_nan)`:
       - Dừng `EARLY_STOP_BAD` **chỉ khi** có lỗi kỹ thuật/an toàn thực sự (`has_nan`, `collisions > 0`, `teleports > 0`).
       - Trong giai đoạn khởi động (`cycle <= warmup_cycles` hoặc `epsilon > min_epsilon_for_stop`), cập nhật `best_wait` và trả về `("CONTINUE", "warmup_or_exploration")`.
       - Sau khi hết thăm dò (`epsilon <= min_epsilon_for_stop`): nếu `mean_wait` cải thiện $\ge \text{min\_delta}$ (`1.5s`) so với `best_wait` thì cập nhật `best_wait`, đặt `plateau_streak = 0`; ngược lại tăng `plateau_streak += 1`. Khi `plateau_streak >= patience_converged` (`5` lần kiểm định liên tiếp đi ngang), trả về `("EARLY_STOP_CONVERGED", "Validation waiting time plateaued after exploration decay")`.
     - `_is_better_checkpoint(cand, best)`: ưu tiên an toàn (`collisions == 0`, `teleports == 0`, `not has_nan`), sau đó chọn trực tiếp mô hình có `cand["mean_wait"] < best["mean_wait"]` trên tập `VALIDATION_SEEDS = (9001, 9002)` (tuyệt đối không chạm vào `TEST_SEEDS = {42, 101, 202, 303, 404}`).
   - Gỡ bỏ `switch_penalty = 120.0` (chỉ truyền `step_discounted_reward * reward_scale` từ môi trường cho cả `Q-Learning` và `DQN`).
   - Với `DQN`, dùng `ReplayBuffer` đồng đều chuẩn và đặt số bước cập nhật gradient mỗi chu kỳ vừa phải (`num_grad_steps = max(32, cycle_transitions // 4)`, đồng bộ mạng đích cứng mỗi `500` bước gradient) để tránh hiện tượng over-updating làm trôi mạng đích.
2. **`.github/workflows/train_agents.yml`:**
   - Xóa dòng upload `fixed_time_val_baseline_${{ inputs.signal_mode }}.json` không còn cần thiết để workflow upload artifact sạch cảnh báo.

### Bước A5 — Chuẩn hóa 4 Nhóm Chỉ Số Chính, Bảng Kiểm Định & 5 Biểu Đồ Cốt Lõi
1. **`experiments/run_benchmark.py` & `cloud/merge_benchmark_shards.py`:**
   - Bổ sung vào `RAW_FIELDNAMES` và `SUMMARY_METRIC_COLS` 5 cột thời gian tín hiệu đèn thực tế lấy từ `info` cuối mỗi lượt chạy `3.600s`:
     - `mean_green_p0_s`, `mean_green_p1_s`, `mean_green_p2_s`, `mean_green_p3_s`, `mean_cycle_s` (bên cạnh `phase_switch_count` và `effective_green_ratio`).
2. **`analysis/export_tables_and_stats.py`:**
   - Đặt danh sách chỉ số kiểm định thống kê (`ANOVA`, `Paired Student's t-test`, `Wilcoxon`, `Cohen's d`, `95% CI`) tập trung đúng vào **4 nhóm chỉ số chính**:
     1. Thời gian chờ & độ trễ TB: `system_avg_wait_s`, `avg_waiting_time_s`, `avg_delay_s`
     2. Chiều dài hàng đợi TB: `mean_queue_veh`, `mean_queue_m`, `mean_queue_pcu`
     3. Thông lượng: `throughput_veh_h`, `completion_rate_pct`
     4. Thời gian tín hiệu đèn: `mean_green_p0_s`, `mean_green_p1_s`, `mean_green_p2_s`, `mean_green_p3_s`, `mean_cycle_s`, `phase_switch_count`, `effective_green_ratio`
   - Xuất `summary_table.md` và `summary_table.tex` tách thành **2 bảng rõ ràng, dễ đọc** cho mỗi cấu hình (thay vì 1 bảng 18 cột chữ siêu nhỏ):
     - **Bảng 1 (Hiệu năng giao thông)**: Thời gian chờ HT (s), Chờ qua nút (s), Độ trễ (s), Hàng đợi TB (xe / mét / PCU), Thông lượng (xe/h), Hoàn thành (%).
     - **Bảng 2 (Đặc trưng thời gian tín hiệu đèn thực tế)**: Thời lượng xanh TB `Pha 0`, `Pha 1`, `Pha 2`, `Pha 3` (s), Chu kỳ TB (s), Số lần chuyển pha, Tỷ lệ xanh hiệu dụng.
3. **`analysis/visualize.py`:**
   - Tinh gọn bộ hình xuất ra (300 DPI, đồng bộ sang `latex/Hinhve/{topology}_fig*.png` và dọn sạch các ảnh `fig6..fig8` / `fig_fd_*` cũ) còn **đúng 5 biểu đồ cốt lõi** cho mỗi cấu hình (`3x3` và `5x3_transfer`):
     1. `fig1_waiting_time_delay.png`: So sánh Thời gian chờ trung bình & Độ trễ hành trình qua 2 kịch bản `normal` & `peak` (95% CI).
     2. `fig2_queue_length.png`: So sánh Chiều dài hàng đợi trung bình theo số xe, mét vật lý và PCU.
     3. `fig3_throughput_and_peak_dynamics.png`: Thông lượng giải tỏa (`xe/giờ`, tỷ lệ hoàn thành `%`) và diễn biến chiều dài hàng đợi theo thời gian `3.600s` ở kịch bản Cao điểm.
     4. `fig4_signal_timing_allocation.png` *(MỚI)*: Phân bổ thời lượng đèn xanh trung bình thực tế cho 4 pha (`Pha 0..3`), chu kỳ trung bình, số lần chuyển pha và tỷ lệ xanh hiệu dụng của từng thuật toán.
     5. `fig5_rl_learning_curves.png`: Đường cong hội tụ quá trình huấn luyện của `Q-Learning` và `DQN` (phần thưởng tích lũy & thời gian chờ validation theo episode).

### Bước A6 — Cập nhật Bộ Kiểm Thử (`tests/`), `scripts/verify_reproducibility.py` & `SETUP.md`
1. **Cập nhật bộ `pytest`:**
   - `tests/test_sumo_env.py`: cập nhật kiểm tra `obs[12:24]` là `occupancy / 100.0`, `micro_reward = -(halting_pcu / n_ctrl)` loại trừ làn RTOR `_0`, và kiểm tra các khóa `mean_green_p0_s..p3_s`, `mean_cycle_s`.
   - `tests/test_controllers.py` & `tests/test_transfer_32d.py`: kiểm tra `QNetwork` MLP `32 -> 128 -> 64 -> 4`, `QLearningController` bảng `(648, 4)` 4 hành động, `MaxPressureController` thuần Varaiya PCU, `FixedTimeController` Webster, cưỡng chế `min_green = 15s`, `EarlyStoppingMonitor` không phụ thuộc `Fixed-Time`, và nạp trực tiếp checkpoint `3x3 -> 5x3` (`Zero-Shot` & `Fine-Tuned`).
   - `tests/test_benchmark_metrics.py`: kiểm tra sự hiện diện và tính hợp lệ của 4 nhóm chỉ số chính (bao gồm `mean_green_p0_s..p3_s`, `mean_cycle_s`).
2. **Cập nhật `scripts/verify_reproducibility.py`:**
   - Kiểm tra đúng `q_table.shape == (648, 4)`, `DQN` `in_dim == 32`, và danh sách 5 biểu đồ cốt lõi `fig1..fig5` cho cả `3x3` và `5x3_transfer`.
3. **Cập nhật `SETUP.md` và `README.md`:**
   - Lược bỏ Bước 6 (Fundamental Diagram) khỏi `SETUP.md`.
   - Ghi chú rõ: vì mạng `3x3` Mixed Traffic và `FixedTimeController` (Webster) không đổi nên kết quả **Bước 1 (`results/3x3/best_signal_mode.json` $\rightarrow$ `symmetric`) vẫn giữ nguyên hiệu lực**, chỉ cần chạy lại 4 bước trên GitHub Actions:
     1. `train_agents.yml` (`task = train_3x3`, `signal_mode = symmetric`, `agents = all`) $\rightarrow$ lưu & push `models/saved_models/3x3/`.
     2. `benchmark_matrix.yml` (`experiment = step2_3x3_all_algos`, `signal_mode = symmetric`) $\rightarrow$ lưu `results/3x3/`.
     3. `train_agents.yml` (`task = finetune_5x3`, `signal_mode = symmetric`, `agents = all`) $\rightarrow$ lưu & push `models/saved_models/5x3_finetuned/`.
     4. `benchmark_matrix.yml` (`experiment = step3_5x3_transfer_benchmark`, `signal_mode = symmetric`) $\rightarrow$ lưu `results/5x3_transfer/`.

---

## 3. ĐỒNG BỘ BÁO CÁO ĐỒ ÁN LATEX (`latex/Chuong/*.tex`) — THỰC HIỆN SAU KHI CÓ SỐ LIỆU BENCHMARK MỚI

Sau khi người dùng chạy xong 4 lượt GitHub Actions ở trên và tải kết quả về `results/3x3/` cùng `results/5x3_transfer/`, Agent thực hiện đồng bộ toàn bộ báo cáo trong `latex/`:
1. **`latex/Chuong/2_Khao_sat.tex` & `latex/Chuong/3_Cong_nghe.tex`**:
   - Trình bày chính xác vector quan sát `32D` chuẩn (`hàng đợi dừng PCU/làn` + `độ chiếm dụng occupancy` + `one-hot pha` + `tỷ lệ xe` + `thời gian xanh`), hàm thưởng hàng đợi chuẩn theo LIT (Zheng et al., 2019), và mô hình toán học cốt lõi nguyên bản của 4 thuật toán (`Fixed-Time` Webster 1958, `Max-Pressure` Varaiya 2013, `Tabular Q-Learning` Watkins 1992 bảng $648 \times 4$, `DQN` Mnih 2015 / Vidali MLP $32 \rightarrow 128 \rightarrow 64 \rightarrow 4$) cùng cơ chế dừng sớm hội tụ độc lập không ép thắng baseline.
2. **`latex/Chuong/4_Ket_qua_thuc_nghiem.tex`, `5_Giai_phap_dong_gop.tex`, `6_Ket_luan.tex`**:
   - Thay hệ thống 6 bảng rườm rà cũ bằng bộ bảng tinh gọn xoay quanh **4 nhóm chỉ số chính** (đặc biệt có bảng & phân tích trực quan **Thời gian tín hiệu đèn thực tế theo từng pha `Pha 0..3` và chu kỳ trung bình** của từng thuật toán) và nhúng đúng **5 biểu đồ cốt lõi** cho `3x3` và `5x3`.
   - Phân tích khách quan, trung thực kết quả thực nghiệm và kiểm định thống kê (`ANOVA`, `Paired t-test`, `Wilcoxon`, `Cohen's d`): chỉ rõ trong điều kiện nào (đối xứng `3x3` vs bất đối xứng rẽ trái lớn `5x3`, tải `Normal` vs `Peak`, `Zero-Shot` vs `Fine-Tuned`) và trên chỉ số nào thì `Fixed-Time`, `Max-Pressure`, `Q-Learning` hay `DQN` phát huy ưu thế hoặc bộc lộ hạn chế.

---

## 4. TIÊU CHÍ NGHIỆM THU BẮT BUỘC (`ACCEPTANCE CRITERIA`)

- **`AC-001` (Giữ nguyên bối cảnh Mixed Traffic Việt Nam `3x3` $\rightarrow$ `5x3`)**: Không thay đổi `net/*` và lưu lượng/cơ cấu đội xe `70/25/5 + SL2015 + RTOR` trên cả `3x3` (`6.000 / 11.100 xe/h`) và `5x3` (`8.000 / 14.800 xe/h`); mô phỏng đạt `0` collisions, `0` teleports.
- **`AC-002` (Đúng chuẩn cốt lõi 4 thuật toán & 32D không cắt vùng)**:
  - `obs` hình dạng `(32,)` trong `[0, 1]`, không còn hằng số/logic cắt vùng `85m` hay `150m`.
  - `FixedTimeController`: giữ nguyên công thức Webster (1958).
  - `MaxPressureController`: tổng hàng đợi dừng PCU thuần Varaiya (2013) từ `obs[0:12]`, `hysteresis = 0.0`, không `lane_norm_exp`, không `max_red_time`.
  - `QLearningController`: bảng `q_table.shape == (648, 4)` với 4 hành động pha `{0, 1, 2, 3}`, cập nhật Bellman chuẩn Watkins (1992).
  - `DQNController`: mạng MLP `32 -> 128 -> 64 -> 4` chuẩn Mnih (2015) / Vidali, `ReplayBuffer` đồng đều + đồng bộ `target_net` định kỳ `500` bước, nạp thẳng `state_dict` `3x3 -> 5x3`.
  - Cả 4 thuật toán đều tôn trọng `min_green = 15s` và `yellow = 3s`.
- **`AC-003` (Huấn luyện trung thực không ép thắng baseline)**: `EarlyStoppingMonitor` và `_is_better_checkpoint` trong `experiments/train_agents.py` hoàn toàn không so sánh hay phụ thuộc vào kết quả của `Fixed-Time`.
- **`AC-004` (Đo đủ 4 nhóm chỉ số chính, có Thời gian tín hiệu đèn từng pha)**: Output của `run_benchmark.py` và `export_tables_and_stats.py` xuất đầy đủ Thời gian chờ/trễ TB, Chiều dài hàng đợi TB, Thông lượng, và Thời gian tín hiệu đèn (`mean_green_p0_s..p3_s`, `mean_cycle_s`, `phase_switch_count`, `effective_green_ratio`) kèm kiểm định `ANOVA` / `Paired t-test`.
- **`AC-005` (Xóa sạch Fundamental Diagram & Tinh gọn 5 biểu đồ)**: Không còn bất kỳ tệp hoặc tham chiếu FD nào trong repo; `analysis/visualize.py` sinh sạch 5 biểu đồ cốt lõi (`fig1..fig5`) ở 300 DPI.
- **`AC-006` (Kiểm thử tự động xanh 100%)**: `pytest -v` pass 100% và chạy thử ngắn (`smoke-run` cục bộ với `libsumo`) không lỗi cho cả 4 thuật toán trên `3x3` và `5x3` trước khi bàn giao để đẩy lên GitHub Actions.
