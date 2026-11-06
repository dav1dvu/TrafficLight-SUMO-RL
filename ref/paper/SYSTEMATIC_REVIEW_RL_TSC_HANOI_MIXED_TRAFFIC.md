# Systematic review: Reinforcement Learning cho tối ưu tín hiệu giao thông trong mixed traffic và chương trình nghiên cứu cho Hà Nội

## Tóm tắt điều hành

Review này khảo sát **toàn bộ 171 tệp Markdown** trong corpus, thay vì chọn một tập con theo mức nổi tiếng. Sau khử trùng lặp và đọc toàn văn: không có tệp trùng byte; **130** tài liệu là nghiên cứu trực tiếp về traffic signal control (TSC), **12** là review/benchmark/simulator/deployment, **14** là nghiên cứu lân cận, **6** là nền tảng phương pháp hoặc quản trị RL, và **9** bị loại vì nội dung thực tế sai chủ đề. Danh mục, quyết định và lý do của từng tệp nằm trong [ma trận bằng chứng 171/171](<SYSTEMATIC_REVIEW_EVIDENCE_MATRIX.md>).

Kết luận trung tâm không phải “thuật toán nào tốt nhất”, mà là: **kết quả hiện có chưa trực tiếp giải bài toán mixed traffic kiểu Hà Nội**. Phần lớn literature tối ưu dòng ô tô có kỷ luật làn. Ngay cả các bài tự gọi là *mixed traffic* thường chỉ trộn connected/non-connected vehicles hoặc human-driven/robot vehicles [S064](<ENHANC~2.md>), [S081](<Heterogeneous_Mixed_Traffic_Control_and_Coordinati.md>), [S099](<LargeScale_MixedTraffic_MARL_2025.md>), [S127](<NeighborAware_MixedTraffic_2024.md>). Đó là một bài toán khác với dòng xe có tỷ lệ xe máy cao, sử dụng không gian linh hoạt, chen/lọc dòng, queue không có ranh giới làn rõ, tương tác mạnh với xe buýt, ô tô, xe đạp và người đi bộ.

Các tiến bộ đáng tin cậy nhất của lĩnh vực nằm ở năm hướng: (i) đưa traffic-flow theory vào state/reward như max-pressure; (ii) điều khiển nhiều nút bằng MARL và graph learning; (iii) tạo action phù hợp bộ điều khiển thật; (iv) học nhanh/chuyển miền/offline; và (v) safety, fairness, robustness, explainability và edge deployment. Nhưng các hướng này chủ yếu được phát triển rời rạc. Khoảng trống có giá trị nhất cho Hà Nội là **tích hợp chúng thành một hệ Safe-POMDP/MARL**, với:

1. biểu diễn **person–space–movement pressure** thay cho đếm xe theo làn;
2. sensor fusion và belief state chịu che khuất/mất dữ liệu;
3. action lai nhưng giữ thứ tự chu kỳ, min-green, yellow/all-red và pedestrian clearance;
4. safety, spillback và max-wait là constraint, không chỉ là trọng số reward;
5. học offline từ log, hiệu chỉnh bằng hành vi xe máy địa phương, rồi chỉ thích nghi online qua safety shield;
6. benchmark mở cho Hà Nội với nhiều mức cầu, mưa/sự cố, lỗi cảm biến và thay đổi tỷ lệ phương tiện.

Đóng góp nghiên cứu nên được phát biểu là: **điều khiển tín hiệu an toàn, quan sát không đầy đủ và công bằng trong motorcycle-dominant mixed traffic**, chứ không chỉ là áp dụng PPO/DQN mới lên một bản đồ Hà Nội trong SUMO.

---

## 1. Câu hỏi review và phạm vi

Review trả lời năm câu hỏi:

- **RQ1 — Phương pháp:** RL-TSC đã phát triển thành những nhánh phương pháp nào, và cơ chế tạo lợi ích của từng nhánh là gì?
- **RQ2 — Bằng chứng:** thiết lập thực nghiệm nào đủ mạnh, giới hạn nào lặp lại, và tại sao không thể so trực tiếp các phần trăm cải thiện giữa các bài?
- **RQ3 — Mixed traffic:** literature đã mô hình hóa dạng dị thể nào—kết nối/tự động hóa, kích thước phương tiện, hay đa phương thức/người tham gia dễ tổn thương?
- **RQ4 — Khả năng chuyển sang Hà Nội:** giả định nào của phương pháp hiện tại sẽ hỏng khi dòng xe máy chiếm dụng không gian linh hoạt và cảm biến bị che khuất?
- **RQ5 — Research agenda:** khoảng trống nào vừa mới, vừa kiểm chứng được, vừa có đường triển khai thực tế?

Đơn vị khảo sát là **tệp tài liệu**, không mặc định là một công bố độc lập. Hai tệp EMVLight [S062](<EMVLight_EmergencyVehicle_2021.md>) và [S063](<EMVLight_routing_signal_2022.md>) là các phiên bản gần nhau; vì không trùng byte nên đều được mã hóa, nhưng không được coi là hai lần xác nhận độc lập. Tương tự, nhiều bài dùng chung CityFlow/SUMO, cùng tập dữ liệu và cùng họ baseline nên các kết quả có tương quan.

### 1.1. Định nghĩa vận hành của “mixed traffic”

| Dạng dị thể | Ví dụ trong corpus | Đã giải quyết gì | Chưa tương ứng với Hà Nội ở đâu |
|---|---|---|---|
| Connected / non-connected | CVLight, PPO data fusion [S036](<CVLight_TRC2022.md>), [S064](<ENHANC~2.md>) | Quan sát không đầy đủ khi penetration CV thấp | Xe không kết nối vẫn chủ yếu là ô tô theo làn; missingness thường ngẫu nhiên và sạch |
| Human-driven / robot vehicles | CoTV, RV coordination [S034](<CoTV_Cooperative_Control_for_Traffic_Light_Signals_and_Connected_Autonomous_Vehicles_Using_Deep_Reinforcement_Learning.md>), [S081](<Heterogeneous_Mixed_Traffic_Control_and_Coordinati.md>), [S099](<LargeScale_MixedTraffic_MARL_2025.md>) | Đồng điều khiển signal/vehicle hoặc dùng RV tổ chức dòng | Phụ thuộc V2I/CAV penetration; không phù hợp triển khai gần hạn khi đa số xe máy không kết nối |
| Vehicle classes / size / emission | weighted DDQL, EcoLight, heterogeneous vehicles [S006](<Adaptive-traffic-light-control-using-deep-reinforcement-learning-technique.md>), [S053](<DRL_TSC_optimizedCO2_2023.md>), [S081](<Heterogeneous_Mixed_Traffic_Control_and_Coordinati.md>) | Trọng số xe buýt/truck/CO2, khác biệt kích thước | Phần lớn vẫn gán xe vào lane và dùng vehicle count; chưa mô hình hóa sử dụng bề rộng động |
| Multimodal road users | pedestrians/cyclists/transit/person throughput [S013](<AssessmentRewardFunctions_MultiModal_2020.md>), [S050](<DRL_cyclists_waitingtime_2023.md>), [S086](<HumanCentric_Equity_MARL_2026.md>), [S096](<JointPedestrianVehicle_RL_2025.md>), [S166](<TransitSignalPriority_MARL_2024.md>) | Đưa người đi bộ, xe đạp, hành khách và bus priority vào reward/state | Thường mỗi bài chỉ thêm một mode; tương tác xe máy–pedestrian–bus và hành vi không tuân thủ chưa được tích hợp |
| Motorcycle-dominant, weak-lane discipline | Gần như vắng mặt; nghiên cứu Hà Nội tự nêu là future work [S047](<Design_of_Deep_Reinforcement_Learning_Approach_for.md>) | Chưa hình thành benchmark hay formulation chuẩn | Đây chính là miền mục tiêu và là khoảng trống cốt lõi |

Vì vậy, trong báo cáo này “mixed traffic Hà Nội” được hiểu ở nghĩa mạnh: **đa loại phương tiện, đa kích thước/động học, đa mức tuân thủ và kết nối, có pedestrian/cyclist/transit, sử dụng làn và bề rộng đường không đồng nhất**.

---

## 2. Phương pháp systematic review

### 2.1. Nguồn, sàng lọc và mã hóa

Corpus cố định gồm 171 tệp Markdown trong thư mục làm việc tại thời điểm review. Quy trình gồm:

1. kiểm kê tên tệp và nội dung, loại báo cáo tổng hợp cũ khỏi tập nguồn;
2. đối chiếu hash nội dung để phát hiện trùng lặp chính xác—kết quả 0;
3. đọc title, abstract, formulation, method, experiments, conclusion/limitations và kiểm tra nội dung khi tên tệp đáng ngờ;
4. mã hóa mỗi tệp theo vai trò P/R/A/F/X, nhánh phương pháp, dạng state/action/reward, topology, road users, simulator/data, đóng góp, giới hạn và mức bằng chứng;
5. tổng hợp theo cơ chế, không theo tên network;
6. suy luận khoảng trống chỉ khi có chuỗi bằng chứng từ nhiều nhánh hoặc khi thiếu vắng có thể kiểm toán trong toàn corpus.

### 2.2. Tiêu chí đưa vào và loại ra

Nghiên cứu trực tiếp (P) phải điều khiển tín hiệu hoặc kế hoạch tín hiệu bằng RL/learning/optimization có liên hệ trực tiếp đến RL-TSC. Review, benchmark và deployment framework được giữ riêng (R). Điều khiển xe/eco-driving/nút không đèn và mô hình hành vi được giữ làm bằng chứng lân cận (A), nhưng không được dùng để tuyên bố một signal controller có hiệu quả. Tài liệu RL tổng quát về reward, fairness hay interpretability được giữ làm nền tảng (F). Chỉ các tệp mà toàn văn thực tế không liên quan mới bị loại (X).

Chín tệp X gồm kinh tế vĩ mô/tiền tệ [S018](<BarroGordon_1983_RulesDiscretionReputation.md>), [S020](<BehaviouralMacro_TimeInconsistency_2019.md>), [S085](<HowMacroeconomistsLostControl_2020.md>), [S110](<Lucas_1976_EconometricPolicyEvaluation_Critique.md>), [S154](<Taylor_1993_DiscretionVsPolicyRules.md>); dịch tễ [S060](<EcoDriving_signalized_JayawardanaWu_2021.md>); pseudo-games [S098](<KydlandPrescott_1977_RulesVsDiscretion.md>); cơ học thiên thể [S136](<PRGLight_GNN_RL_2020.md>); và kinematics báo săn [S169](<UniTSA_universalAgent_2023.md>). Việc nêu rõ chúng giải thích vì sao mẫu số 171 không thể đồng nghĩa 171 nghiên cứu TSC.

### 2.3. Đánh giá sức mạnh bằng chứng

Mức H/M/L đánh giá **thiết kế bằng chứng trong phạm vi corpus**, không đánh giá uy tín venue:

- H: nhiều topology/demand hoặc mạng dựa dữ liệu thực; baseline đủ mạnh; có ablation/generalization/robustness hoặc realism rõ.
- M: mô phỏng và đối chứng hợp lý nhưng một số miền, một số seed, hoặc thiếu kiểm thử triển khai.
- L: một nút/mạng tổng hợp nhỏ, baseline chủ yếu fixed-time, báo cáo thống kê hoặc reproducibility hạn chế.

Không thực hiện meta-analysis số học vì travel time, delay, queue, throughput, emissions và conflicts được định nghĩa khác nhau; simulator, demand, horizon, warm-up, action interval, baseline và seed cũng khác. Con số “giảm 40%” so fixed-time ở một nút không thể so ngang với “giảm 5%” so SOTA trên cả mạng. RESCO và LibSignal thực nghiệm cho thấy chỉ cần đổi simulator, sensing hoặc layout cũng có thể đổi thứ hạng phương pháp [S143](<RESCO_benchmark_NeurIPS2021.md>), [S105](<LibSignal_MachineLearning2024.md>).

### 2.4. Giới hạn của chính review

Đây là **systematic corpus review**, không phải systematic database review toàn thế giới. Corpus không cung cấp search string, database, khoảng năm, DOI deduplication hay citation chasing theo PRISMA; một số tệp là preprint/2026, thiếu metadata hoặc lỗi OCR. Vì vậy báo cáo có thể kết luận chắc chắn về **171 tệp được cung cấp**, và dùng chúng để xây chương trình nghiên cứu, nhưng không nên tuyên bố corpus đã bao phủ mọi công bố tồn tại ngoài thư mục.

---

## 3. Khung chung của RL-TSC: khác biệt quan trọng nằm ở formulation

Một TSC agent thường quan sát (o_t), duy trì hoặc không duy trì belief/history, chọn action (a_t), nhận reward (r_t), và tối ưu discounted/average return. Đối với mạng nhiều nút, bài toán thực chất là Dec-POMDP: mỗi nút chỉ thấy cục bộ, hành động của nút khác làm transition thay đổi và spillback tạo phụ thuộc trễ. Do đó tên thuật toán DQN/PPO/SAC không đủ mô tả phương pháp. Năm quyết định thiết kế thường quan trọng hơn là:

| Thành phần | Các lựa chọn trong corpus | Hệ quả |
|---|---|---|
| State/observation | vehicle grid/image; count/queue/wait/speed; pressure; movement features; graph/hypergraph; history/prediction; latent/belief | Quyết định nhu cầu cảm biến, invariance, partial observability và khả năng chuyển site |
| Action | chọn pha; switch/extend; chọn duration; phase+duration hai tầng; cycle/split; joint action branching | Quyết định độ linh hoạt, dimension, predictability, phase safety và tương thích controller |
| Reward/objective | delay/wait/queue/throughput; pressure; emissions; TTC/conflict; person delay/fairness; priority | Quyết định hành vi thực; scalar proxy dễ gây starvation, trade-off ẩn và reward hacking |
| Coordination | independent; shared reward/state; CTDE; value decomposition; graph attention; region/hierarchy; communication prediction | Quyết định scalability, nonstationarity, credit assignment và phụ thuộc truyền thông |
| Learning/deployment | online model-free; meta/transfer; model-based; imitation; offline; offline-to-online; residual/shield; edge | Quyết định sample cost, sim-to-real risk, compute và khả năng kiểm toán |

Kết quả “một kiến trúc sâu hơn thắng” thường chỉ đúng trong một formulation. LIT, Efficient Pressure, FRAP và AttentionLight cho thấy state/reward có prior giao thông hoặc thậm chí heuristic đơn giản có thể thắng network phức tạp [S107](<LIT_DiagnosingRL_for_TSC_2019.md>), [S061](<EfficientPressure_2021.md>), [S102](<Learning Phase Competition for Traffic Signal Control.md>), [S137](<QueueLength_Attention_TSC.md>). Đây là bài học trực tiếp cho Hà Nội: đóng góp không nên bắt đầu bằng chọn PPO hay DQN, mà bằng định nghĩa đúng “queue”, “movement”, “person served” và “unsafe state” trong dòng xe máy.

---

## 4. Tổng hợp chuyên sâu các nhánh phương pháp

### 4.1. Tabular Q-learning và function approximation: nền móng còn giá trị

Các công trình sớm mô hình hóa trạng thái congestion rời rạc và học Q-table hoặc value function. Q-learning trên cellular automaton đưa “mức hợp tác tài xế” vào trạng thái [S139](<Reinforcement Learning (Q-LEARNING) traffic light controller within intersection traffic system.md>); Q-learning cho nút đơn [S159](<Traffic Signal Control for An Isolated Intersection Using Reinforcement Learning.md>) cho thấy proof-of-concept. Function approximation giảm curse of dimensionality bằng đặc trưng congestion low/medium/high với số feature tăng tuyến tính theo số làn [S141](<Reinforcement_Learning_With_Function_Approximation_for_Traffic_Signal_Control.md>). Average-cost Q-learning và actor–critic tối ưu long-run cost thay vì discounted episodic return [S140](<Reinforcement_learning_with_average_cost_for_adaptive_control_of_traffic_lights_at_intersections.md>).

**Ưu điểm.** Các phương pháp này gọn, có thể giải thích, ít dữ liệu và compute; average-cost formulation gần với vận hành liên tục hơn episode tùy ý. Chúng cũng phơi bày rõ state abstraction và reward, giúp kiểm toán tốt hơn deep model.

**Nhược điểm.** Rời rạc hóa làm mất vi cấu trúc; Q-table bùng nổ khi số nút/phase tăng; function approximation cổ điển khó biểu diễn tương tác không gian–thời gian và nonstationarity. Quan trọng hơn, “low/medium/high per lane” vẫn giả định lane là đơn vị ổn định—điều không đúng khi xe máy xếp nhiều hàng, đổi vị trí bên trong approach và dùng khoảng trống cạnh xe lớn.

**Hàm ý.** Không nên bỏ nhánh này. Một baseline tabular/linear với state **space occupancy + person queue** là đối chứng diễn giải bắt buộc; nếu deep MARL không thắng nó qua nhiều seed/domain shift thì đóng góp kiến trúc không thuyết phục.

### 4.2. Deep value-based RL: DQN, Double/Dueling/PER và recurrent variants

Deep Q-learning là nhánh dày nhất corpus. Các bài dùng traffic-image/grid với CNN [S011](<An Intersection Signal Control Method Based on Deep Reinforcement Learning.md>), [S104](<Liang_DRL_TrafficLightCycleControl_2018.md>), [S170](<Using a Deep Reinforcement Learning Agent for Traffic Signal Control.md>); dùng Double/Dueling DQN và prioritized replay để giảm overestimation, tăng sample efficiency [S055](<Dueling Double Deep Q-Network for Adaptive Traffic Signal Control with Low Exhaust Emissions in A Single Intersection.md>), [S163](<Traffic-Signal-Control-with-Deep-Q-Learning-Network-DQN-Algorithm-at-Isolated-Intersection.md>), [S164](<Traffic-signal-optimization-control-method-based-on-adaptive-weighted-averaged-double-deep.md>); dùng DRQN/RNN để mang lịch sử vào POMDP [S160](<Traffic Signal Control with Deep Reinforcement learning.md>); hoặc ensemble để ổn định target [S142](<RELight-a-random-ensemble-reinforcement-learning-based-method-for-traffic-light-control.md>).

Một nhánh quan trọng không chỉ sửa optimizer mà thay representation. IntelliLight hệ thống hóa state/reward và đọc policy trên dữ liệu camera [S093](<IntelliLight A Reinforcement Learning Approach for Intelligent Traffic Light Control.md>). FRAP học cạnh tranh giữa các pha và dùng symmetry invariance nên hội tụ/chuyển topology tốt hơn [S102](<Learning Phase Competition for Traffic Signal Control.md>). MoveLight chuyển trọng tâm sang movement/conflict [S117](<MoveLight_2024.md>). MTLight tạo latent state bằng auxiliary tasks [S119](<MTLight_2024.md>).

**Ưu điểm.** DQN tự nhiên với action pha rời rạc, inference nhanh, replay tái sử dụng dữ liệu và có hệ baseline rộng. Double/Dueling/PER giải quyết một phần bias/variance; recurrent model có thể xấp xỉ belief từ chuỗi quan sát; phase-invariant design tăng sample efficiency.

**Nhược điểm.** Chọn pha rời rạc ở interval cố định thường tạo chuỗi acyclic khó dự đoán; Q-value nhạy scale/reward và distribution shift; grid/image cần tracking chi tiết mà camera thực khó cung cấp ổn định. Nhiều bài chứng minh cải thiện chủ yếu so fixed-time ở một nút [S055](<Dueling Double Deep Q-Network for Adaptive Traffic Signal Control with Low Exhaust Emissions in A Single Intersection.md>), [S163](<Traffic-Signal-Control-with-Deep-Q-Learning-Network-DQN-Algorithm-at-Isolated-Intersection.md>), nên external validity thấp. RNN xử lý lịch sử nhưng không tự định lượng epistemic uncertainty.

**Hàm ý.** Với Hà Nội, DQN phù hợp làm baseline và có thể dùng nếu action rời rạc/cyclic. Nhưng đóng góp nên nằm ở observation/belief và constraint, không phải thêm một biến thể Double–Dueling–Prioritized nữa.

### 4.3. Actor–critic và continuous/hybrid timing

Actor–critic giải quyết policy trực tiếp và action liên tục/đa thành phần. PPO xuất hiện ở các bài một nút và hành lang thực tế: action interval được khảo sát [S012](<An-adaptive-traffic-signal-control-scheme-with-Proximal-Policy-Optimization-based-on-deep.md>), nhiều nút 8-phase theo chuẩn controller [S014](<ATSC_MARL_realworld_corridor_2025.md>), robustness theo O-D [S066](<EvaluatingRobustness_RL_TSC_2026.md>) và edge-IoT intersection [S145](<RLbased_TSC_2026.md>). DDPG/TD3/SAC dùng continuous actions hoặc CTDE cho multi-agent [S041](<Deep Deterministic Policy Gradient for Traffic Signal Control of Single.md>), [S120](<Multi-agent deep reinforcement learning for urban traffic light control in vehicular networks.md>), [S162](<Traffic-signal-control-using-a-cooperative-EWMA-based-multi-agent-reinforcement-learning.md>).

**Ưu điểm.** Policy gradient xử lý stochastic policy và vector timing tự nhiên; PPO tương đối ổn định và action masks dễ tích hợp; DDPG/TD3 có thể điều chỉnh duration/split mịn. Actor–critic CTDE cho critic dùng global context nhưng actor chạy cục bộ.

**Nhược điểm.** Continuous action không tự bảo đảm tổng split bằng cycle, min/max green hay clearance; clipping sau khi policy xuất action làm thay đổi MDP. DDPG/TD3 nhạy hyperparameter và exploration; PPO sample-intensive. Một policy timing mịn nhưng dựa trên state sai vẫn không giúp mixed traffic.

**Hàm ý.** Action nên được parameter hóa trong miền khả thi—ví dụ simplex cho split, bounded cycle, action mask cho phase transition—thay vì cho actor xuất giá trị rồi sửa hậu kỳ. PPO/actor–critic hợp lý cho luận án nếu kết hợp constrained formulation và controller logic.

### 4.4. Action design: từ chọn pha tùy ý đến điều khiển tương thích bộ điều khiển thật

Literature dịch chuyển qua bốn dạng action:

1. **Choose-phase tại interval cố định:** linh hoạt và đơn giản cho DQN nhưng dễ nhảy pha khó đoán.
2. **Switch/extend:** giữ thứ tự pha nhưng dễ kéo dài một movement và gây starvation.
3. **Hai tầng phase–duration:** DynamicLight dùng policy chọn pha rồi policy chọn duration [S057](<DynamicLight_TwoStage_2022.md>); DynLight dùng Max-QueueLength chọn pha và DQN chọn duration [S058](<DynLight_2022.md>); GPlight đưa flow forecast vào cả pha và green time [S079](<GPlight_GNNprediction_2020.md>).
4. **Cycle/split hoặc action branching:** CycleControl chọn toàn bộ cycle ở tần suất can thiệp thấp [S037](<CycleControl_VaryingInterventionFrequencies_2024.md>); DHCP phân cấp cycle cho NS/EW rồi straight/left [S083](<Hierarchical_PredictableCyclePlanning_2025.md>); MA2B-DDQN phân nhánh local allocations và global duration [S086](<HumanCentric_Equity_MARL_2026.md>).

GuideLight ép quan hệ cycle–flow và output cyclic theo thực hành công nghiệp [S080](<GuideLight_IndustrialSolution_2024.md>); DynLight-C hy sinh một phần tự do để duy trì thứ tự chu kỳ [S058](<DynLight_2022.md>); LemgoRL tách policy khỏi traffic-signal logic unit kiểm soát transition hợp lệ [S157](<TowardsRealWorldDeployment_2021.md>). Explainable PPO và constrained MARL dùng action masking/costs [S068](<ExplainableRL_ATSC_2026.md>), [S029](<ConstrainedMARL_TSC_2025.md>).

**Ưu điểm.** Hai tầng và action branching giảm joint action explosion; cycle-level control phù hợp hạ tầng và tạo predictability; safety mask ngăn policy phát lệnh bất hợp lệ ngay cả khi Q/policy sai.

**Nhược điểm.** Hierarchy có lỗi lan truyền; cấu trúc NS/EW không tổng quát cho nút lệch/ba nhánh; cycle control phản ứng chậm với sự cố; choose-phase tối ưu simulation có thể không được chấp nhận ngoài đời. Không bài nào giải quyết đầy đủ xung đột khi xe máy tràn qua stop-line hoặc chiếm vùng rẽ không đúng lane.

**Hàm ý.** Hà Nội cần **hybrid cyclic action**: policy chọn cycle/split hoặc extension trong tập hợp được traffic engineer phê duyệt; safety layer cưỡng chế phase order, clearance, pedestrian timing và maximum red. Đây vừa giảm action dimension vừa tạo đường chuyển sang shadow/hardware-in-the-loop.

### 4.5. Traffic-theory-guided RL: pressure, queue và movement competition

Đây là nhánh có cơ sở cơ chế mạnh nhất. PressLight đưa max-pressure vào reward/state và liên hệ mục tiêu throughput [S135](<PressLight_KDD2019.md>); MPLight dùng pressure và parameter sharing ở 2.510 nút [S118](<MPLight_ThousandLights_AAAI2020.md>); Efficient Pressure làm state nhỏ và chuẩn hóa signal settings [S061](<EfficientPressure_2021.md>); AdvancedMP cải tiến state/pressure [S007](<AdvancedMP_ICML2022.md>); PDLight thêm remaining capacity của downstream lane để phản ứng spillback [S130](<PDLight_2020.md>); G2P mở rộng pressure bằng queueing theory [S076](<GeneralizedPhasePressure_2025.md>). LIT kết nối reward/state tối giản với traffic theory [S107](<LIT_DiagnosingRL_for_TSC_2019.md>), còn AttentionLight cho thấy Max-QueueLength heuristic có thể thắng nhiều RL [S137](<QueueLength_Attention_TSC.md>).

**Ưu điểm.** State gọn, dễ đo hơn traffic image, sample-efficient, có khả năng mở rộng và đôi khi có throughput/stability justification. Pressure tạo phối hợp ngầm vì downstream queue nằm trong local objective. Đây là lý do nhiều “XLight” đạt kết quả ổn định hơn RL thuần black-box.

**Nhược điểm cốt lõi.** Các chứng minh thường cần lane/movement rõ, flow conservation, saturation/service rate tương đối ổn định, đôi khi infinite storage hoặc homogeneous lanes. Vehicle count coi một xe máy và một xe buýt là tương đương; queue length theo mét không đo số người; pressure tối ưu throughput có thể tăng max-wait của dòng nhỏ/pedestrian. Dependency analysis cho thấy khi spillback tạo coupling, independent control có thể không còn tương đương centralized coordination [S046](<DependencyDynamics_MARL_2025.md>).

**Hàm ý.** Không nên bỏ pressure, mà phải **tổng quát hóa đại lượng áp lực**. Candidate cho Hà Nội là pressure theo movement-region và occupied area, nhân occupancy/person-equivalent, trừ downstream usable capacity, kèm uncertainty interval. Đây là đóng góp khoa học rõ hơn “đổi DQN thành PPO”: nó kiểm tra xem định luật phối hợp hiệu quả nhất literature cần được sửa thế nào khi lane không còn là đơn vị vật lý đúng.

### 4.6. MARL: independent, CTDE, value decomposition và credit assignment

Điều khiển mạng nhiều nút tạo ba vấn đề: quan sát cục bộ, nonstationarity vì các policy cùng đổi, và credit assignment giữa local action với network outcome. Early MARL dùng global information/value sharing [S091](<Implementing Traffic Signal Optimal Control by Multiagent Reinforcement Learning.md>), [S121](<Multi-agent reinforcement learning for traffic light control.md>). Independent RL mở rộng tốt nhưng coi agent khác là môi trường; CIL-DDQN dùng forgetful replay và lenient weights để giảm stale experience/nonstationarity [S092](<IndependentRL_WeaklyCooperative.md>). MA2C dùng fingerprint của policy láng giềng và spatial discount [S111](<MA2C_Chu_LargeScale_TITS2020.md>).

CTDE cho critic thấy thông tin rộng khi train, actor chạy cục bộ khi deploy. MARDDPG thêm LSTM và parameter sharing [S120](<Multi-agent deep reinforcement learning for urban traffic light control in vehicular networks.md>); corridor MA-PPO dùng full 8 phases [S014](<ATSC_MARL_realworld_corridor_2025.md>). VDN phối hợp TSP tốt và ổn định hơn các agent độc lập [S166](<TransitSignalPriority_MARL_2024.md>). SocialLight ước lượng marginal contribution bằng counterfactual critic cục bộ [S150](<SocialLight_2023.md>); KindMARL dùng counterfactual intention như social shaping [S097](<Kindness_in_MARL_2023.md>). Mean-field Co-DQL/CoTD3 giảm dimension bằng ảnh hưởng trung bình của agent lân cận [S100](<LargeScale_NovelMARL_TSC.md>), [S162](<Traffic-signal-control-using-a-cooperative-EWMA-based-multi-agent-reinforcement-learning.md>).

**Ưu điểm.** Independent/parameter sharing mở rộng và fault-isolation tốt; CTDE cải thiện observability khi học mà không bắt buộc central server lúc chạy; VDN/counterfactual tạo credit có ý nghĩa hơn global reward; mean field giảm độ phức tạp.

**Nhược điểm.** Policy sharing giả định các nút đủ tương đồng; central critic có thể không mở rộng; communication bị coi là tức thời và chính xác; mean field làm mất quan hệ có hướng và rare-but-critical event. Global reward dễ sparse, local reward dễ selfish; composite reward cần trọng số thủ công. Khi topology và demand không đồng nhất, cùng policy có thể underfit—động lực của HeteroLight [S082](<HeteroLight_IROS2024.md>).

**Hàm ý.** Hà Nội phù hợp với **region-based CTDE/decentralized execution**, nhưng vùng không nên cố định chỉ theo khoảng cách. Nó nên thay đổi theo dependency/spillback và corridor phase, trong khi local fallback vẫn hoạt động khi mất communication.

### 4.7. Graph, attention và hypergraph: biểu diễn phụ thuộc không–thời gian

CoLight dùng graph attention học trọng số giao tiếp [S024](<CoLight Learning Network-level Cooperation for Traffic Signal Control.md>); AGRCNet mã hóa attentional graph relations [S008](<AGRCNet-communicate-by-attentional-graph-relations-in-multi-agent-reinforcement-learning.md>); diffusion graph MARL xây graph shift từ topology [S101](<LearnDecentralized_GraphMARL_2023.md>); STMARL kết hợp RNN lịch sử và GNN không gian [S152](<STMARL A spatio-temporal multi-agent reinforcement learning approach for cooperative traffic light control.md>). UniComm không gửi raw observation mà gửi dự báo tác động của nút lên láng giềng [S168](<UniLight_IJCAI2022.md>). Hypergraph cho phép một hyperedge nối nhiều nút để mô hình quan hệ bậc cao [S088](<Hypergraphs_MARL_TSC_2024.md>); DHLight dùng directed dynamic hypergraph [S049](<DHLight_2024.md>). GPlight dùng GNN để dự báo flow trước khi điều khiển [S079](<GPlight_GNNprediction_2020.md>).

**Ưu điểm.** Inductive bias phù hợp mạng đường, parameter count không nhất thiết tăng theo số nút, tổng hợp láng giềng có chọn lọc và cho phép policy dùng chung. Dynamic/hypergraph có thể mô tả platoon, corridor hoặc spillback vượt cặp nút.

**Nhược điểm.** Road adjacency không đồng nghĩa influence; edge weights học trong training có thể sai khi sự cố đổi hướng dòng. Message passing tăng latency, bandwidth và correlated failure. Attention weights không mặc định là causal explanation. Prediction-control cascade khuếch đại sai số nếu forecast không calibrated. Hầu hết bài chưa thử packet loss, asynchronous clocks hoặc structured occlusion.

**Hàm ý.** Graph cho Hà Nội nên có **dynamic directed edges dựa travel time, queue propagation và downstream blockage**, kèm age-of-information/missingness mask. Cần ablation so với pressure local và fixed-neighbor CTDE để chứng minh graph phức tạp thực sự cần thiết.

### 4.8. Hierarchical và region-based coordination

SHLight chia mạng thành region, manager giao subgoal và worker điều khiển nút [S084](<HierarchicalRL_TSC_SciReports2025.md>). SEMI-CTDE huấn luyện tập trung trong vùng, chạy phân tán và dùng state/reward local+regional [S149](<Semi_CTDE_MARL_TSC_2025.md>). CoordLight dùng queue dynamics và neighbor-aware actor–critic [S033](<CoordLight_2026.md>). DHCP phân cấp ngay bên trong action cycle [S083](<Hierarchical_PredictableCyclePlanning_2025.md>).

**Ưu điểm.** Giảm không gian joint action, tách mục tiêu corridor/network khỏi phản ứng local, ổn định hơn dưới incident trên mạng bất quy tắc theo benchmark T-REX [S147](<Robustness_RL_TSC_under_Incidents_2025.md>). Region manager cũng phù hợp cấu trúc vận hành theo hành lang/khu vực.

**Nhược điểm.** Chọn partition và timescale khó; vùng tối ưu thay đổi khi spillback/sự kiện; manager sai tạo lỗi đồng loạt. Hierarchical methods chậm hội tụ và phức tạp hơn, đúng như so sánh incident [S147](<Robustness_RL_TSC_under_Incidents_2025.md>).

**Hàm ý.** Một đóng góp tốt là **event-triggered dynamic regionalization**: bình thường local pressure control; khi detector phát hiện spillback/corridor disruption, manager kích hoạt coordination cho subgraph liên quan. Cách này tránh duy trì MARL toàn thành phố mọi lúc.

### 4.9. Generalization, transfer, meta-learning, federation và universal policies

MetaLight dùng MAML để thích nghi nhanh scenario mới [S115](<MetaLight_AAAI2020.md>); GeneraLight tạo nhiều flows bằng WGAN rồi cluster/meta-learn [S075](<GeneraLight_CIKM2020.md>); Bayesian meta-RL bổ sung uncertainty [S019](<BayesianMetaRL_TSC.md>); MetaVIM dùng latent variable đại diện neighbor/task ẩn [S116](<MetaVIM_2021.md>). Curriculum transfer mở rộng từ task dễ/nhỏ [S009](<A-multi-agent-reinforcement-learning-method-with-curriculum-transfer-for-large-scale-dynamic.md>); DuaLight và PLight/PRLight chọn/ghép tri thức source theo scenario similarity [S054](<DuaLight_2023.md>), [S134](<PLight_PRLight_ModelBasedRL_2025.md>); CROSS dùng contrastive clustering và mixture-of-experts [S035](<CROSS_MoE_generalizable_2026.md>).

Universal/inductive policies xử lý topology khác nhau: AttendLight attention qua phase [S015](<AttendLight_NeurIPS2020.md>), IG-RL graph policy zero-shot [S090](<IG-RL_TITS2022.md>), CityLight neighborhood-shared policy [S023](<CityLight_2024.md>), HeteroLight thêm latent riêng nút [S082](<HeteroLight_IROS2024.md>). X-Light dùng hai tầng Transformer để học trajectory trong và qua thành phố [S171](<X-Light_IJCAI2024.md>). Federated RL/FitLight chia tri thức toàn cục nhưng fine-tune phần cục bộ [S070](<FederatedRL_scalable_TSC_SciReports2023.md>), [S071](<FitLight_2025.md>).

**Ưu điểm.** Giảm thời gian/site-specific retraining, khai thác nhiều thành phố/nút mà không gom raw data, cho phép parameter sharing vẫn giữ đặc thù local. Meta/mixture methods phù hợp các chế độ sáng–trưa–tối hoặc weekday–weekend.

**Nhược điểm.** “Unseen” trong phần lớn bài vẫn giữ cùng simulator, lane semantics, behavior model và sensor definitions; đó là covariate/demand/topology shift, chưa phải concept shift từ ô tô theo làn sang xe máy phi làn. Source–target similarity có thể không phản ánh controllability; adaptation online thiếu safety. WGAN/MoE có thể không bao phủ tail events. Federated learning không tự giải quyết privacy attacks, non-IID hay communication outage.

**Hàm ý.** Đánh giá transfer Hà Nội phải tách bốn trục: topology, demand, **mode share/behavior**, và **observation pipeline**. Nếu chỉ đổi bản đồ CityFlow thì chưa chứng minh chuyển miền thực. AMM là gợi ý tốt vì tách sensor adapter khỏi shared dynamics [S133](<PlanningObservationMismatch_WorldModels_2025.md>), nhưng cần uncertainty-aware rollout.

### 4.10. Demonstration, offline RL, sequence modeling và model-based planning

DemoLight dùng demonstrations để tăng tốc A2C [S045](<DemoLight_CIKM2019.md>). DataLight học offline từ spatial segments/speed/history [S039](<DataLight_2023.md>). D2TSC suy ra reward từ coarse real-world data rồi học offline không cần tương tác simulator trong pipeline huấn luyện [S073](<FullyDataDriven_OfflineRL_2023.md>). OffLight xử lý dataset do nhiều behavior policies tạo bằng GMM-VGAE, importance sampling và return-prioritized sampling [S128](<OffLight_2024.md>).

TransformerLight và MADT biến RL thành sequence modeling, lần lượt cho single/multi-agent [S165](<TransformerLight_KDD2023.md>), [S151](<SpatiotemporalDecisionTransformer_MADT_2026.md>). DTLight distill teacher thành controller nhẹ và chỉ fine-tune adapters ít bước online [S106](<LightweightTransformers_Offline2Online_2023.md>). PLight/PRLight học environment model và tái sử dụng policy [S134](<PLight_PRLight_ModelBasedRL_2025.md>); AMM tách observation adapter, shared dynamics và receding-horizon planning [S133](<PlanningObservationMismatch_WorldModels_2025.md>).

**Ưu điểm.** Tránh trial-and-error trực tiếp; tận dụng log signal/detector; sequence models dùng long history; model-based planning cho phép xem trước và thay objective khi chạy. Offline-to-online/adapters giảm compute và dữ liệu target.

**Nhược điểm.** Offline policy không biết action ngoài support; dataset do fixed/actuated controller tạo thường thiếu recovery actions sau congestion. Importance weighting dễ variance cao; ưu tiên return có thể tăng reward bias. Transformer học correlation chứ không bảo đảm physical consistency. World model tích lũy rollout error, đặc biệt khi behavior model sai. “Simulator-free training” vẫn có thể được đánh giá trong mô phỏng, nên chưa phải deployment proof.

**Hàm ý.** Đây là đường an toàn nhất cho Hà Nội nếu có log controller/camera: học representation và conservative policy offline, kiểm thử counterfactual trong digital twin, sau đó shadow mode. Nhưng dataset phải ghi **behavior policy, sensor quality, incident/weather context**, và phải có coverage diagnostics trước khi tin offline policy.

### 4.11. Multi-objective, safety, fairness, pedestrian, cyclist, transit, emergency và emissions

Các nghiên cứu emission-aware dùng weighted pressure/wait/vehicle class [S053](<DRL_TSC_optimizedCO2_2023.md>) hoặc DDDQN reward phát thải [S055](<Dueling Double Deep Q-Network for Adaptive Traffic Signal Control with Low Exhaust Emissions in A Single Intersection.md>). Multi-objective D3QN cân bằng delay, surrogate conflicts và carbon, đồng thời quan sát trade-off [S126](<MultiObj_DRL_safety_decarbonization_2024.md>). SafeLight gắn safety module/residual RL [S148](<SafeLight_AAAI2023.md>); constrained MARL mã hóa green/phase constraints [S029](<ConstrainedMARL_TSC_2025.md>); explainable PPO chặn invalid transitions [S068](<ExplainableRL_ATSC_2026.md>).

Fair TSC định nghĩa fairness theo delay và throughput giữa flows [S069](<Fair_TSC_DRL_2021.md>). HumanLight thay vehicle pressure bằng person pressure [S087](<HumanLight_2023.md>); MA2B-DDQN đếm delayed persons gồm pedestrians, occupants, transit passengers [S086](<HumanCentric_Equity_MARL_2026.md>). Joint pedestrian–vehicle RL dùng cầu thực từ Wi-Fi/video [S096](<JointPedestrianVehicle_RL_2025.md>), cyclist-specific 3DQN thêm dedicated phases [S050](<DRL_cyclists_waitingtime_2023.md>), TS-PVL ghép PPRT signal với CAV speed planning [S167](<TS-PVL_Two-Stage_Deep-Reinforcement-Learning-Based_Traffic_Light_With_Pedestrian-Vehicle_Control_in_Mixed-Autonomy_Traffic.md>). Transit priority qua VDN giảm bus delay và ổn định hơn independent agents [S166](<TransitSignalPriority_MARL_2024.md>); EMVLight đồng tối ưu routing/pre-emption [S062](<EMVLight_EmergencyVehicle_2021.md>), [S063](<EMVLight_routing_signal_2022.md>).

**Ưu điểm.** Dịch mục tiêu từ cars sang people và vulnerable users; mở rộng metric ngoài mean delay; safety module/action mask và priority classes gần yêu cầu vận hành. Các kết quả cho thấy cải thiện một mục tiêu thường gây chi phí nhỏ ở mục tiêu khác—trade-off phải được công khai.

**Nhược điểm.** Phần lớn cộng trọng số vào một scalar reward. Cách này không bảo đảm max pedestrian wait, collision risk hoặc min service; trọng số khó chuyển site/time. Surrogate TTC/conflict phụ thuộc model fidelity. Person reward cần occupancy estimates; Wi-Fi/CV data có bias và privacy. Reward misspecification literature cho thấy agent càng mạnh có thể khai thác proxy càng mạnh [S077](<GoodhartLaw_in_RL_ICLR2024.md>), [S129](<Pan2022_RewardMisspecification.md>).

**Hàm ý.** Hà Nội cần **lexicographic/constrained optimization**: safety và statutory timing là hard constraints; spillback/max-red là operational constraints; sau đó mới tối ưu person delay, emissions và priority. Reward Report nên ghi rõ đối tượng được lợi/hại và metric “true” giữ lại để audit [S144](<RewardReports_2022.md>).

### 4.12. Robustness, interpretability, compute và con đường triển khai

The Real Deal chỉ ra bốn nút thắt hệ thống: detection uncertainty, communication reliability, compliance/interpretability và heterogeneous road users [S155](<TheRealDeal_review_2022.md>). RESCO cho thấy thuật toán không robust khi sensing/layout bớt cách điệu [S143](<RESCO_benchmark_NeurIPS2021.md>). T-REX cho thấy pressure/value-based controllers có thể giảm mạnh dưới incident distribution shift, trong khi hierarchy ổn định hơn nhưng tốn học [S147](<Robustness_RL_TSC_under_Incidents_2025.md>). PPO robustness study cho thấy train trên một O-D chỉ generalize sang pattern tương tự; đa dạng O-D khi train mới giữ lợi thế trên pattern rất khác [S066](<EvaluatingRobustness_RL_TSC_2026.md>).

Về deployability, GuideLight dùng input flow thực tế và cyclic action [S080](<GuideLight_IndustrialSolution_2024.md>); LemgoRL tích hợp logic tuân thủ [S157](<TowardsRealWorldDeployment_2021.md>); TinyLight chạy trên MCU 2KB RAM/32KB ROM [S156](<TinyLight_onDevices_IJCAI2022.md>); FitLight hỗ trợ thiết bị 16KB/32KB và imitation/federation [S071](<FitLight_2025.md>). GPLight dùng cây urgency có thể đọc [S078](<GPLight_GeneticProgramming_explainable_2024.md>); entity-attention PPO tạo ma trận lane–phase để audit [S068](<ExplainableRL_ATSC_2026.md>); EvolveSignal dùng LLM tìm heuristic fixed-time diễn giải được [S067](<EvolveSignal_2025.md>).

LLMLight/CoLLMLight/DGLight đưa LLM vào decision/reasoning hoặc dùng critic hướng dẫn LLM [S108](<LLMLight_LightGPT_KDD2025.md>), [S025](<CoLLMLight_2025.md>), [S048](<DGLight_LLM_2026.md>). Chúng có ưu thế natural-language explanation và prior tri thức, nhưng latency, nondeterminism, cost, hallucination, reproducibility và formal verification khiến LLM **chưa thích hợp nằm trong safety-critical fast control loop**. Vai trò hợp lý hơn là offline strategy discovery, incident operator support, reward audit hoặc giải thích—như EvolveSignal—trong khi certified layer thi hành action.

**Kết luận nhánh.** “Chạy được trên MCU” mới giải quyết compute; “action hợp lệ” mới giải quyết signal logic; “attention nhìn hợp lý” mới là face validity; “train trên real demand” chưa phải real-world deployment. Một hệ sẵn sàng triển khai phải đồng thời qua sensing, communications, behavior calibration, OOD, safety logic, failover, interpretability và institutional approval.

---

## 5. Đánh giá tổng thể ưu điểm, nhược điểm và độ mạnh của bằng chứng

### 5.1. Những gì literature đã chứng minh tương đối thuyết phục

1. **RL có thể khai thác demand động tốt hơn fixed-time trong mô phỏng**, nhưng đây là kết luận yếu nếu baseline chỉ là fixed-time. Các bài thuyết phục hơn dùng actuated/max-pressure/SOTA, layout thực tế hoặc cross-simulator [S014](<ATSC_MARL_realworld_corridor_2025.md>), [S061](<EfficientPressure_2021.md>), [S105](<LibSignal_MachineLearning2024.md>), [S143](<RESCO_benchmark_NeurIPS2021.md>), [S145](<RLbased_TSC_2026.md>).
2. **Traffic inductive bias thường có giá trị hơn tăng độ phức tạp network.** Pressure, queue, phase competition và movement conflict đem lại state gọn, convergence tốt và transfer hợp lý [S007](<AdvancedMP_ICML2022.md>), [S102](<Learning Phase Competition for Traffic Signal Control.md>), [S107](<LIT_DiagnosingRL_for_TSC_2019.md>), [S135](<PressLight_KDD2019.md>), [S137](<QueueLength_Attention_TSC.md>).
3. **Mạng nhiều nút cần coordination khi dependency mạnh.** Graph/CTDE/hierarchy giúp hơn independent policy khi spillback, topology bất quy tắc hoặc incident [S046](<DependencyDynamics_MARL_2025.md>), [S084](<HierarchicalRL_TSC_SciReports2025.md>), [S147](<Robustness_RL_TSC_under_Incidents_2025.md>), [S150](<SocialLight_2023.md>).
4. **Generalization không xuất hiện tự động.** Diverse training, task structure, topology invariance, meta-learning hoặc adapters đều cần thiết [S015](<AttendLight_NeurIPS2020.md>), [S066](<EvaluatingRobustness_RL_TSC_2026.md>), [S075](<GeneraLight_CIKM2020.md>), [S090](<IG-RL_TITS2022.md>), [S133](<PlanningObservationMismatch_WorldModels_2025.md>), [S171](<X-Light_IJCAI2024.md>).
5. **Multimodal/safety/fairness thay đổi policy và tạo trade-off có thật.** Reward theo người, pedestrian, bus và conflict có thể cải thiện nhóm mục tiêu nhưng không miễn phí [S013](<AssessmentRewardFunctions_MultiModal_2020.md>), [S086](<HumanCentric_Equity_MARL_2026.md>), [S126](<MultiObj_DRL_safety_decarbonization_2024.md>), [S166](<TransitSignalPriority_MARL_2024.md>).
6. **Có đường giảm rủi ro học**, qua demonstrations, offline RL, distillation/adapters, model-based planning và certified signal logic [S045](<DemoLight_CIKM2019.md>), [S073](<FullyDataDriven_OfflineRL_2023.md>), [S106](<LightweightTransformers_Offline2Online_2023.md>), [S128](<OffLight_2024.md>), [S157](<TowardsRealWorldDeployment_2021.md>).

### 5.2. Những điều corpus chưa chứng minh

- Không có bằng chứng rằng một model duy nhất tốt nhất qua mọi simulator, topology, demand, sensor và road-user mix.
- “Real-world dataset/map” không có nghĩa điều khiển thật; phần lớn vẫn replay demand hoặc điều khiển trong simulator.
- Không có field trial quy mô mạng được mô tả trong corpus; review gần triển khai cũng nêu đúng lỗ hổng này [S001](<A survey of reinforcement and deep reinforcement learning for coordination in intelligent traffic light control.md>), [S155](<TheRealDeal_review_2022.md>).
- Chưa có benchmark motorcycle-dominant, weak-lane-discipline và calibrated multimodal interaction đủ để xác nhận policy cho Hà Nội.
- Chưa có formal guarantee rằng weighted reward sẽ giữ an toàn/công bằng; collision-free trong simulator không tương đương safety assurance ngoài đời.
- Zero-shot qua các city maps trong cùng simulator chưa chứng minh zero-shot từ giao thông theo làn sang giao thông phi làn.

Trong 130 nghiên cứu trực tiếp, đánh giá nội bộ phân loại 59 H, 50 M và 21 L. Con số H không có nghĩa 59 field studies; nó chỉ có nghĩa mạnh tương đối trong corpus. Phần lớn H vẫn là mô phỏng với network/demand thực hoặc benchmark rộng. Do đó tổng bằng chứng là **mạnh về proof-of-concept và comparative simulation, yếu về ecological validity và deployment**.

### 5.3. Các nguồn bias lặp lại

| Bias / threat | Biểu hiện | Cách khắc phục trong nghiên cứu Hà Nội |
|---|---|---|
| Baseline bias | So chủ yếu với fixed-time, thiếu actuated/MP/SOTA | Dùng optimized fixed-time, actuated, SOTL, max-pressure và ít nhất hai RL mạnh |
| Simulator/behavior bias | SUMO/CityFlow mặc định, xe theo làn, tuân thủ cao | Hiệu chỉnh trajectory/class-specific behavior; cross-simulator hoặc sensitivity ensemble |
| Observation optimism | Queue/position hoàn hảo; CV penetration giả định | Camera-derived noisy state, structured dropout, occlusion và confidence mask |
| Reward bias | Một scalar reward, weights không audit | Constraints + Pareto/lexicographic analysis; true metrics giữ ngoài reward |
| Selection bias | Train/test traffic gần nhau | Tách theo ngày, mùa, mode share, incident, site và sensor pipeline |
| Reporting bias | Nêu best run hoặc phần trăm không CI | Nhiều seed, paired scenarios, CI/effect size, report failures |
| Unit-of-analysis bias | Xe thay vì người/mode | Person delay, bus passengers, pedestrian/cyclist/motorcycle stratification |
| Deployment gap | Real map nhưng không controller/hardware | Signal logic unit, shadow mode, HIL, failover và runtime budget |

---

## 6. Research gaps ưu tiên cho mixed traffic tại Hà Nội

### Gap 1 — Sai khớp khái niệm “mixed traffic”: mixed autonomy không phải motorcycle-dominant multimodality

**Bằng chứng.** Nhóm tự nhận mixed traffic chủ yếu nghiên cứu CV/non-CV [S036](<CVLight_TRC2022.md>), [S064](<ENHANC~2.md>), HDV/RV [S081](<Heterogeneous_Mixed_Traffic_Control_and_Coordinati.md>), [S099](<LargeScale_MixedTraffic_MARL_2025.md>), [S127](<NeighborAware_MixedTraffic_2024.md>) hoặc CAV/HDV + pedestrian [S027](<ConnectedATSC_Pedestrians_EXPDDQN_PLOS2025.md>), [S167](<TS-PVL_Two-Stage_Deep-Reinforcement-Learning-Based_Traffic_Light_With_Pedestrian-Vehicle_Control_in_Mixed-Autonomy_Traffic.md>). Nghiên cứu ba nhánh tại Hà Nội lại dùng phương tiện đồng nhất và tự nêu xe máy/bus/emergency là mở rộng tương lai [S047](<Design_of_Deep_Reinforcement_Learning_Approach_for.md>).

**Khoảng trống.** Chưa có formulation chuẩn trong corpus cho dòng xe hai bánh chiếm bề rộng động, chen/lọc dòng, tạo nhiều hàng ngang và có movement intention không chắc chắn.

**Đóng góp khả thi.** Xây ontology và benchmark phân biệt vehicle class, footprint, person occupancy, connectivity, lateral freedom, compliance và intended movement. Đây là gap nền—nếu không giải quyết, mọi kết quả RL sau đó chỉ là đổi địa danh của một bài ô tô theo làn.

### Gap 2 — State/pressure theo lane và vehicle count không còn là sufficient statistic

**Bằng chứng.** Phần lớn họ mạnh nhất—PressLight/MPLight/Efficient Pressure/G2P/AttentionLight—dựa lane queue, movement count hoặc homogeneous lanes [S061](<EfficientPressure_2021.md>), [S076](<GeneralizedPhasePressure_2025.md>), [S118](<MPLight_ThousandLights_AAAI2020.md>), [S135](<PressLight_KDD2019.md>), [S137](<QueueLength_Attention_TSC.md>). PDLight đã cho thấy downstream remaining capacity quan trọng [S130](<PDLight_2020.md>), nhưng capacity vẫn theo lane.

**Khoảng trống.** Chưa biết pressure law nên định nghĩa thế nào khi service capacity phụ thuộc thành phần phương tiện và sử dụng bề rộng, còn “queue” là một vùng mật độ chứ không phải hàng xe.

**Đóng góp khả thi.** Đề xuất **movement-region person–space pressure (PSP)** dùng occupancy theo diện tích, estimated persons, effective discharge rate theo class mix và usable downstream space. So sánh PSP với count-pressure, queue-meter pressure, PCU pressure và learned latent state; kiểm tra cả efficiency lẫn stability/spillback.

### Gap 3 — Thiếu mô hình hành vi và digital twin được hiệu chỉnh cho xe máy/người đi bộ địa phương

**Bằng chứng.** Review IDM chỉ rõ deterministic model và driver-homogeneity hạn chế mixed traffic [S089](<IDM_25years_review_2025.md>). Nghiên cứu cyclist dùng arrival Poisson và hành vi SUMO tuân thủ [S050](<DRL_cyclists_waitingtime_2023.md>); nghiên cứu dilemma zone chỉ bốn tài xế nhưng cho thấy personalization cải thiện dự báo stop/go [S132](<PersonalizedDilemmaZones_2024.md>). RESCO/LibSignal chứng minh thay simulator/layout/sensing có thể đổi kết quả [S105](<LibSignal_MachineLearning2024.md>), [S143](<RESCO_benchmark_NeurIPS2021.md>).

**Khoảng trống.** Literature thường randomize demand nhưng không randomize/calibrate lateral filtering, start-up lost time theo class mix, stop-line encroachment, gap acceptance, yellow response, pedestrian crossing/jaywalking, bus dwell và tương tác khi mưa.

**Đóng góp khả thi.** Hiệu chỉnh theo trajectory/video thay vì chỉ khớp flow counts; dùng multi-objective calibration cho speed/headway/lateral position/discharge/queue shape/conflict. Dùng ensemble tham số hành vi làm domain randomization và báo cáo policy sensitivity.

### Gap 4 — POMDP do che khuất có cấu trúc chưa được giải quyết đúng

**Bằng chứng.** Partial-detection DQN, CVLight và DRQN khảo sát penetration/probe thấp [S036](<CVLight_TRC2022.md>), [S044](<Deep-Reinforcement-Q-Learning-for-Intelligent-Traffic-Signal-Control-with-Partial-Detection.md>), [S160](<Traffic Signal Control with Deep Reinforcement learning.md>). The Real Deal coi detection uncertainty là deployment barrier [S155](<TheRealDeal_review_2022.md>). AMM tách observation adapter khi sensor semantics thay đổi [S133](<PlanningObservationMismatch_WorldModels_2025.md>).

**Khoảng trống.** Missing data thường được mô phỏng bằng penetration/dropout ngẫu nhiên. Trong dòng xe máy, occlusion phụ thuộc mật độ, góc camera, xe buýt/ô tô che khuất và vị trí—tức missing-not-at-random. Sai số phân lớp còn thay đổi trực tiếp person/space pressure.

**Đóng góp khả thi.** Belief encoder nhận observation + confidence + sensor age, fusion camera/loop/controller log nếu có, và xuất distribution/interval cho state. Train với structured occlusion và đánh giá calibration, không chỉ control return. Policy phải có degraded mode khi uncertainty vượt ngưỡng.

### Gap 5 — Safety hiện được “thưởng/phạt”, chưa được bảo đảm cho hành vi mixed traffic

**Bằng chứng.** SafeLight, action masks và constrained MARL tiến gần hard safety [S029](<ConstrainedMARL_TSC_2025.md>), [S068](<ExplainableRL_ATSC_2026.md>), [S148](<SafeLight_AAAI2023.md>); multi-objective conflict model vẫn dùng reward [S126](<MultiObj_DRL_safety_decarbonization_2024.md>). Pedestrian uncertainty và dilemma-zone studies cho thấy tail behavior quan trọng [S131](<PedestrianUncertainty_SignalFree_2025.md>), [S132](<PersonalizedDilemmaZones_2024.md>).

**Khoảng trống.** Chưa có safety shield tính đến xe vượt stop-line, clear-out time theo class mix, pedestrian còn trong conflict zone, xe máy tích tụ trong vùng chờ/rẽ, và observation uncertainty. “Zero collision” trong simulator không phải formal or empirical field guarantee.

**Đóng góp khả thi.** CMDP hoặc shielded residual RL: certified finite-state signal logic cưỡng chế intergreen/min-green/pedestrian clearance; learned risk model điều chỉnh extension trong tập action an toàn; risk-sensitive constraint dùng CVaR/chance constraint với uncertainty. Đánh giá conflicts/TTC/PET/red-light exposure riêng khỏi reward.

### Gap 6 — Công bằng phải chuyển từ vehicle-flow fairness sang bảo đảm dịch vụ theo người và nhóm

**Bằng chứng.** Fair TSC xử lý delay/throughput giữa flows [S069](<Fair_TSC_DRL_2021.md>); HumanLight và MA2B-DDQN chuyển sang person-level [S086](<HumanCentric_Equity_MARL_2026.md>), [S087](<HumanLight_2023.md>); reward study cho thấy weights modal làm kết quả thay đổi mạnh [S013](<AssessmentRewardFunctions_MultiModal_2020.md>). Transit và pedestrian studies tối ưu riêng từng nhóm [S096](<JointPedestrianVehicle_RL_2025.md>), [S166](<TransitSignalPriority_MARL_2024.md>).

**Khoảng trống.** Chưa có formulation đồng thời bảo đảm maximum wait/service frequency cho pedestrian, cyclists, side-street motorcycles và transit, trong khi vẫn kiểm soát spillback. Average person delay có thể che tail wait hoặc ưu tiên mode đông người đến mức starvation nhóm khác.

**Đóng góp khả thi.** Dùng constraints (P(W_g > 	au_g)), max-red/service debt theo group, và person-throughput objective. Báo cáo mean, median, P95, maximum và disparity ratio theo mode/movement/time-of-day; phân tích Pareto thay vì chọn một bộ trọng số duy nhất.

### Gap 7 — Phối hợp cần theo dependency/spillback động, không chỉ adjacency tĩnh

**Bằng chứng.** Dependency dynamics cho thấy coupling chỉ thực sự quan trọng khi spillback [S046](<DependencyDynamics_MARL_2025.md>). Graph/hypergraph/hierarchy học quan hệ rộng [S024](<CoLight Learning Network-level Cooperation for Traffic Signal Control.md>), [S049](<DHLight_2024.md>), [S084](<HierarchicalRL_TSC_SciReports2025.md>), nhưng thường dựa topology hoặc message lý tưởng. T-REX cho thấy incident làm pressure/decentralized policies suy giảm [S147](<Robustness_RL_TSC_under_Incidents_2025.md>).

**Khoảng trống.** Chưa có cơ chế nhẹ để bật/tắt coordination region theo spillback probability và reliability của communication trong mạng phố ngắn/bất quy tắc.

**Đóng góp khả thi.** Dynamic influence graph dựa predicted queue propagation/travel time/downstream capacity; event-triggered regional critic/manager; decentralized fallback khi mất link. So sánh fixed adjacency GAT, hypergraph, independent pressure và dynamic-region method trên cùng budget truyền thông.

### Gap 8 — Generalization đang đo sai loại domain shift cần cho Hà Nội

**Bằng chứng.** MetaLight, GeneraLight, IG-RL, CROSS và X-Light cải thiện qua flow/topology/city scenarios [S035](<CROSS_MoE_generalizable_2026.md>), [S075](<GeneraLight_CIKM2020.md>), [S090](<IG-RL_TITS2022.md>), [S115](<MetaLight_AAAI2020.md>), [S171](<X-Light_IJCAI2024.md>). Nhưng robustness study chỉ ra khác biệt cấu trúc O-D lớn vẫn gây suy giảm nếu training không đa dạng [S066](<EvaluatingRobustness_RL_TSC_2026.md>).

**Khoảng trống.** Chưa tách và kiểm tra cross-product shift: topology × demand × class mix × compliance × weather/incident × sensor. “Cross-city” trong cùng simulator có thể giữ nguyên dynamic law và observation semantics.

**Đóng góp khả thi.** Thiết kế held-out axes: giữ toàn bộ một site, một dải motorcycle share, một sensor setup và một incident family khỏi training. Báo cáo zero-shot, few-shot và calibrated-adapter performance riêng; so meta/MoE/domain randomization với retrain-from-scratch theo cùng data budget.

### Gap 9 — Thiếu robustness/fail-safe cho sự cố đặc thù đô thị và vận hành suy giảm

**Bằng chứng.** T-REX mới tập trung incidents/rerouting/lane-change [S147](<Robustness_RL_TSC_under_Incidents_2025.md>); SHLight để malfunction/accident/external event cho future work [S084](<HierarchicalRL_TSC_SciReports2025.md>); sensing/communication failure là barrier hệ thống [S155](<TheRealDeal_review_2022.md>).

**Khoảng trống.** Corpus chưa đồng thời stress-test mất camera, sai phân lớp, mất kết nối giữa nút, demand surge, mưa/ngập, lane blockage, xe hỏng, đoàn ưu tiên và manual police override.

**Đóng góp khả thi.** Hanoi-TSC stress suite với severity/duration/location kiểm soát; risk metrics gồm performance degradation, recovery time, constraint violations và worst-case/CVaR. Fallback là actuated/max-pressure plan được chứng nhận, không phải “giữ action RL cuối”.

### Gap 10 — Thiếu pipeline từ log đến shadow/HIL và benchmark tái lập cho Hà Nội

**Bằng chứng.** Offline RL và adapters giảm rủi ro [S073](<FullyDataDriven_OfflineRL_2023.md>), [S106](<LightweightTransformers_Offline2Online_2023.md>), [S128](<OffLight_2024.md>); TinyLight/FitLight giảm compute [S071](<FitLight_2025.md>), [S156](<TinyLight_onDevices_IJCAI2022.md>); LemgoRL/GuideLight giải quyết signal logic/action công nghiệp [S080](<GuideLight_IndustrialSolution_2024.md>), [S157](<TowardsRealWorldDeployment_2021.md>). Tuy nhiên corpus vẫn chưa có triển khai RL-TSC thực địa được xác nhận.

**Khoảng trống.** Chưa có dataset card, behavior-policy log, calibrated simulator, standard split, controller interface, safety case và reward report chung cho Hà Nội.

**Đóng góp khả thi.** Phát hành benchmark cùng pipeline: raw/anonymized detections → calibrated digital twin → offline dataset có policy provenance → simulator evaluation → shadow replay → software/HIL. Đây có thể là đóng góp độc lập có giá trị cao, kể cả khi policy mới chỉ cải thiện vừa phải.

### 6.1. Xếp hạng gap theo giá trị khoa học và tính khả thi

| Ưu tiên | Gap | Tính mới trong corpus | Khả thi luận án | Rủi ro chính |
|---|---|---:|---:|---|
| 1 | Person–space pressure + calibrated motorcycle behavior | Rất cao | Cao nếu có video/trajectory | Ground truth movement/person occupancy |
| 2 | POMDP sensor uncertainty + safe hybrid action | Cao | Cao | Calibration uncertainty và formal constraints |
| 3 | Hanoi benchmark + stress suite + offline/shadow pipeline | Rất cao | Trung bình–cao | Quyền dữ liệu và công hiệu chỉnh |
| 4 | Equity constraints theo mode/person | Cao | Cao | Xác định ngưỡng chính sách và occupancy |
| 5 | Dynamic spillback regional MARL | Trung bình–cao | Trung bình | Complexity và communication evaluation |
| 6 | Cross-axis transfer/generalization | Trung bình | Trung bình | Cần nhiều site/domain để kết luận |

Ba ưu tiên đầu kết hợp thành một chương trình nhất quán; không nên cố nhồi cả sáu gap vào một model duy nhất ngay từ đầu.

---

## 7. Hướng nghiên cứu đề xuất

### 7.1. Đề tài lõi

**Tên đề xuất:** *Safe and Uncertainty-Aware Multi-Agent Reinforcement Learning with Person–Space Pressure for Motorcycle-Dominant Mixed Traffic Signal Control in Hanoi*.

**Luận điểm khoa học:** lane-count/vehicle-pressure không phải biểu diễn đủ trong mixed traffic phi làn; một belief state theo movement-region, kết hợp person–space pressure và action được che chắn, sẽ cải thiện hiệu quả theo người và độ bền spillback mà không tăng vi phạm safety/fairness.

Điểm mới không phải tổ hợp tùy ý nhiều module. Chuỗi lập luận nhân quả là:

```mermaid
flowchart LR
  A["Xe máy và che khuất làm lane-count state sai"] --> B["Belief state theo movement-region"]
  B --> C["Person–space pressure phản ánh cầu và downstream capacity"]
  C --> D["Dynamic graph chỉ phối hợp khi spillback tạo dependency"]
  D --> E["Hybrid cyclic action trong certified safety shield"]
  E --> F["Tối ưu person delay dưới constraints safety, max-wait và spillback"]
```

### 7.2. Formulation đề xuất

#### Observation và belief state

Chia mỗi approach thành các **movement-regions** thay vì lane cứng: vùng gần stop-line, vùng upstream, vùng rẽ/đi thẳng chồng lấn và conflict zone. Với mỗi vùng (r), observation gồm:

- occupied-area ratio theo class hoặc footprint;
- số người ước lượng và số phương tiện theo class;
- speed quantiles, stopped ratio, arrival/discharge rate;
- phân phối intended movement thay vì nhãn movement chắc chắn;
- pedestrian waiting/crossing occupancy, bus/emergency indicators;
- downstream usable capacity và spillback probability;
- sensor confidence, missingness mask và age-of-information.

Temporal belief encoder (b_t=f(o_{t-k:t},q_{t-k:t})) nhận cả observation lẫn chất lượng (q), xuất mean + uncertainty cho state. Có thể bắt đầu bằng GRU/temporal attention nhỏ; chỉ dùng Transformer lớn nếu ablation chứng minh lịch sử dài cần thiết. DRQN và AMM cung cấp hai điểm xuất phát [S160](<Traffic Signal Control with Deep Reinforcement learning.md>), [S133](<PlanningObservationMismatch_WorldModels_2025.md>).

#### Person–space pressure

Một dạng thử nghiệm cho movement (m) là:

\[
P_m = D_m^{up} - \lambda C_m^{down},
\]

trong đó

\[
D_m^{up}=w_a\rho_m^{area}+w_p\tilde n_m^{person}+w_w\tilde W_m,
\qquad
C_m^{down}=\left(1-\rho_m^{down}\right)\hat s_m.
\]

(\rho^{area}) là occupied-area ratio, (\tilde n^{person}) là person demand chuẩn hóa, (\tilde W) là service debt/wait, và (\hat s_m) là discharge/service estimate phụ thuộc class mix. Các đại lượng phải chuẩn hóa để tránh cộng đơn vị tùy tiện. Không nên mặc định trọng số đúng; cần học/hiệu chỉnh có ràng buộc và làm sensitivity/Pareto analysis. Uncertainty-aware version dùng lower confidence bound cho downstream capacity hoặc upper bound cho conflict risk.

Đóng góp lý thuyết tối thiểu nên phân tích PSP trở về count-pressure trong trường hợp homogeneous lane traffic, và chỉ ra điều kiện PSP phản ánh conservation/service tốt hơn khi vehicle footprints khác nhau. Nếu chưa thể chứng minh stability đầy đủ, cần nêu rõ đây là empirical stability hypothesis, không gán nhãn “max-pressure optimal”.

#### Action và safety layer

Action agent không xuất màu đèn trực tiếp. Nó chọn một trong các phương án khả thi:

- cycle/split trong bounds và phase library đã phê duyệt;
- extend/terminate pha trong min/max green;
- ở tầng phối hợp, corridor offset hoặc regional subgoal.

Certified logic unit thực hiện yellow/all-red, pedestrian clearance, phase-conflict matrix, maximum red, transition order và manual override. Learned safety/risk layer chỉ thu hẹp thêm feasible set theo conflict-zone occupancy và uncertainty; fallback về actuated/pressure controller nếu observation hoặc communication suy giảm. Thiết kế này kế thừa bài học từ CycleControl, DynLight-C, GuideLight, Explainable PPO và LemgoRL [S037](<CycleControl_VaryingInterventionFrequencies_2024.md>), [S058](<DynLight_2022.md>), [S068](<ExplainableRL_ATSC_2026.md>), [S080](<GuideLight_IndustrialSolution_2024.md>), [S157](<TowardsRealWorldDeployment_2021.md>).

#### Coordination

Mỗi nút chạy actor cục bộ. CTDE critic dùng subgraph động gồm các nút có predicted spillback/inflow dependency. Edge có hướng và feature gồm travel time, queue propagation probability, downstream capacity, message age/confidence. Khi dependency thấp, agent trở về local PSP để giảm bandwidth và fault coupling. Khi dependency cao, regional critic/manager tối ưu subgoal corridor.

Điều này trực tiếp kiểm tra kết quả cơ chế của dependency dynamics [S046](<DependencyDynamics_MARL_2025.md>) và trade-off hierarchy dưới incident [S147](<Robustness_RL_TSC_under_Incidents_2025.md>), thay vì chỉ thêm một GAT vào PPO.

#### Objective dưới dạng CMDP

Objective chính có thể là tổng discounted person delay + stop/emission cost. Constraints nên gồm:

- xác suất/expected surrogate conflict theo mode;
- maximum red và tail wait theo pedestrian/movement;
- downstream occupancy/spillback threshold;
- legal timing và phase transition—cưỡng chế cứng trong shield;
- optional bus/emergency service requirement.

Không dùng cùng một metric vừa làm reward vừa tuyên bố là “true welfare”. Giữ một tập audit metrics ngoài training để phát hiện Goodhart/reward hacking [S077](<GoodhartLaw_in_RL_ICLR2024.md>), [S129](<Pan2022_RewardMisspecification.md>), và lập Reward Report [S144](<RewardReports_2022.md>).

#### Learning pipeline

1. **Behavior/sensor calibration:** hiệu chỉnh digital twin từ video/trajectory và detector diagnostics.
2. **Offline pretraining:** imitation/conservative offline RL từ fixed/actuated/manual logs, ghi rõ behavior policy.
3. **Simulation robustification:** domain randomization cho demand, class share, hành vi, weather friction, occlusion và incidents.
4. **CTDE training:** actor local + uncertainty/risk critic + dynamic regional critic.
5. **Offline evaluation/OPE:** reject policy nếu support hoặc uncertainty không đạt.
6. **Shadow mode:** policy nhận live-like stream nhưng không điều khiển; so lệnh với operator/controller.
7. **SIL/HIL:** certified logic và actual controller interface.
8. **Pilot giới hạn:** chỉ sau khi có thẩm quyền, safety case và failover; không phải bước mặc định của luận án.

Offline/imitative stages dựa trên DemoLight, D2TSC, OffLight và DTLight [S045](<DemoLight_CIKM2019.md>), [S073](<FullyDataDriven_OfflineRL_2023.md>), [S106](<LightweightTransformers_Offline2Online_2023.md>), [S128](<OffLight_2024.md>), nhưng thêm coverage diagnostics và safety gate để không coi “offline” đồng nghĩa “an toàn”.

### 7.3. Câu hỏi nghiên cứu và giả thuyết kiểm định

- **RQ-HN1:** Person–space pressure có cải thiện person delay, throughput và spillback so lane-count/queue/PCU pressure khi motorcycle share và lane discipline thay đổi không?
  - **H1:** lợi ích PSP tăng theo vehicle-footprint heterogeneity và lateral freedom; trong homogeneous lane traffic, PSP không kém pressure baseline đáng kể.
- **RQ-HN2:** Belief state có confidence/missingness có bền hơn raw observation, frame stacking và DRQN dưới structured occlusion không?
  - **H2:** uncertainty-aware policy giảm tail degradation và constraint violations, không chỉ tăng nominal return.
- **RQ-HN3:** Hybrid cyclic action + shield đổi bao nhiêu efficiency để lấy predictability/safety/deployability?
  - **H3:** phần mất mean efficiency nhỏ hơn phần giảm invalid transitions, max-wait và tail risk.
- **RQ-HN4:** Dynamic dependency region có tốt hơn fixed-neighbor GAT/independent control trên cùng communication budget không?
  - **H4:** cải thiện chủ yếu xuất hiện ở saturated/incident conditions; dưới free flow, local policy tương đương nhưng nhẹ hơn.
- **RQ-HN5:** Policy có generalize qua site, time, motorcycle share, behavior và sensor pipeline không?
  - **H5:** diverse calibrated domain training + site adapter tốt hơn demand-only meta-learning trong behavior/sensor OOD.

Mỗi câu hỏi gắn với một ablation và một failure criterion; nếu H1 không được ủng hộ, PSP vẫn có thể là negative result hữu ích thay vì tiếp tục tăng độ sâu model.

---

## 8. Protocol thực nghiệm được khuyến nghị

### 8.1. Ba cấp mạng và cách chia dữ liệu

1. **Nút đơn phức tạp:** nút ba/ bốn nhánh, turning conflicts mạnh, pedestrian crossing và bus stop gần nút. Mục đích: xác thực state/action/safety.
2. **Hành lang 5–10 nút:** khoảng cách ngắn và nguy cơ queue spillback. Mục đích: dynamic coordination và transit progression.
3. **Mạng khu vực 20–50 nút:** topology bất quy tắc, nhiều class và incidents. Mục đích: scalability/generalization/failover.

Không chia train/test bằng cách lấy ngẫu nhiên các episode cùng ngày. Nên giữ lại hoàn toàn: một số ngày, một time-of-day regime, một site, một dải motorcycle share, một sensor configuration và một incident family. Báo cáo bốn setting: in-distribution, OOD-demand, OOD-behavior/mode, OOD-sensor/site.

### 8.2. Baseline bắt buộc

| Nhóm | Baseline | Lý do |
|---|---|---|
| Kỹ thuật giao thông | optimized fixed-time/Webster, actuated, SOTL, max-pressure, M-QL | Tránh lợi thế giả do chỉ so fixed-time; M-QL/MP là đối thủ rất mạnh và gọn |
| Value RL | DQN/Double DQN, FRAP, PressLight/MPLight | Đo lợi ích state/action mới so họ value/pressure chuẩn |
| Policy/actor–critic | PPO hoặc MA2C/MAPPO | Đo lợi ích constraint/CTDE ngoài thuật toán policy |
| Dynamic action | DynLight-C hoặc CycleControl | Đo trade-off với controller-compatible timing |
| Coordination | independent PSP, fixed-neighbor GAT/CoLight, regional/hierarchical baseline | Cô lập lợi ích dynamic graph/region |
| Data-efficient | behavior cloning + một offline RL baseline | Đo đóng góp offline pipeline và support handling |

Các baseline phải dùng cùng detector interface, phase safety, action interval, demand seeds và compute budget. Không cho phương pháp đề xuất thấy ground-truth vehicles nếu baseline chỉ thấy noisy detections.

### 8.3. Ma trận kịch bản stress-test

| Trục | Mức gợi ý | Câu hỏi |
|---|---|---|
| Demand | undersaturated, near-capacity, oversaturated, directional surge | Stability và spillback |
| Mode share | nhiều mức motorcycle/car/bus/pedestrian | Representation có giữ hiệu lực? |
| Behavior | compliant → weak-lane, aggressive gap, stop-line encroachment | Behavior OOD |
| Sensor | occlusion theo mật độ, misclassification, delay, camera loss | POMDP/degraded mode |
| Network | link blockage, crash, bus dwell, road work | Dynamic dependency/recovery |
| Environment | mưa/giảm tốc, event surge | Transfer và robustness |
| Communication | latency, packet loss, one-node isolation | Decentralized failover |

### 8.4. Metrics: không nén mọi thứ thành một con số

- **Hiệu quả:** person travel time/delay, vehicle delay để đối chiếu, throughput người/xe, stops, queue area/length, spillback duration.
- **Phân phối/công bằng:** P50/P95/max wait theo mode và movement; service debt; disparity ratio; pedestrian/bus passenger delay.
- **An toàn:** conflicts theo loại, TTC, PET, hard braking, red/clearance exposure, shield interventions và infeasible-action rate.
- **Môi trường:** fuel/energy/CO2/NOx theo class và per person; nêu rõ emission model.
- **Robustness:** normalized degradation, worst-case/CVaR, recovery time, constraint violation under shift.
- **Triển khai:** inference latency P95/P99, memory, communication bytes, sensor dependency, action changes/hour, fallback frequency.
- **Học:** sample efficiency, convergence variance, offline coverage, calibration error của belief/risk model.

Safety và fairness metrics không được chỉ báo trong reward. Nếu reward có TTC, vẫn phải đánh giá PET/conflict/hard braking holdout. Nếu reward có mean person delay, vẫn phải đánh giá tail wait và group disparity.

### 8.5. Ablation và thống kê

Minimum ablations:

1. lane-count pressure vs PCU pressure vs area pressure vs person–space pressure;
2. raw observation vs history vs belief + uncertainty;
3. no shield vs rule shield vs uncertainty-aware shield;
4. independent vs fixed-neighbor vs dynamic-region coordination;
5. online-from-scratch vs imitation vs conservative offline vs offline-to-safe-online;
6. demand-only randomization vs behavior/sensor randomization;
7. vehicle objective vs person objective vs constrained equity.

Dùng nhiều seed trên **cùng scenario seeds**, báo cáo paired difference, bootstrap/confidence interval và effect size. Thực hiện sensitivity theo reward weights/constraint thresholds. Nêu cả scenario thất bại và số lần fallback. Một phương pháp chỉ được coi tốt hơn nếu cải thiện qua nhiều regime mà không tăng safety/equity violations; không chọn model theo test set hoặc theo một scalar tổng hợp duy nhất.

### 8.6. Tiêu chí “đủ để tuyên bố đóng góp”

- **Representation contribution:** PSP thắng hoặc giữ ngang efficiency nhưng cải thiện robustness/fairness qua mode-share/behavior shifts; ablation cho thấy lợi ích không chỉ do thêm feature.
- **POMDP contribution:** belief calibrated hơn và giảm control degradation dưới structured occlusion; không chỉ tốt hơn ở random dropout.
- **Coordination contribution:** dynamic region tốt hơn fixed graph trên cùng bandwidth, đặc biệt khi spillback/incident; không tăng lỗi khi communication mất.
- **Safety contribution:** zero invalid signal transitions do shield theo construction, giảm tail risk với CI; không tuyên bố zero crashes ngoài miền mô phỏng.
- **Deployment contribution:** chạy đúng latency/memory budget, tương thích phase logic và có deterministic fallback trong SIL/HIL.

---

## 9. Lộ trình bài báo/luận án có thể tách thành các đóng góp độc lập

### Study 1 — Hanoi mixed-traffic benchmark và person–space pressure

Xây dataset/digital twin hiệu chỉnh, định nghĩa PSP, so với MP/M-QL/FRAP/PPO ở nút đơn và hành lang. Đây là đóng góp cơ sở và có thể công bố ngay cả chưa có multi-agent phức tạp.

### Study 2 — Uncertainty-aware safe controller

Mô hình structured occlusion, belief calibration, CMDP + certified signal shield; đánh giá safety/tail wait/robustness. Study này trả lời trực tiếp deployment barriers của The Real Deal [S155](<TheRealDeal_review_2022.md>) và đi xa hơn partial detection/CV penetration [S036](<CVLight_TRC2022.md>), [S044](<Deep-Reinforcement-Q-Learning-for-Intelligent-Traffic-Signal-Control-with-Partial-Detection.md>).

### Study 3 — Spillback-triggered regional MARL và cross-site transfer

Dynamic influence graph, event-triggered region, decentralized fallback; train offline/CTDE và kiểm thử held-out site/behavior/sensor. So với CoLight, MA2C, SHLight, fixed-region CTDE và X-Light [S024](<CoLight Learning Network-level Cooperation for Traffic Signal Control.md>), [S084](<HierarchicalRL_TSC_SciReports2025.md>), [S111](<MA2C_Chu_LargeScale_TITS2020.md>), [S149](<Semi_CTDE_MARL_TSC_2025.md>), [S171](<X-Light_IJCAI2024.md>).

### Study 4 — Shadow/HIL and governance package

Triển khai inference trên edge, controller logic unit, replay/shadow evaluation, Reward Report và failure protocol. Study này không cần hứa field activation nếu chưa có thẩm quyền; một benchmark SIL/HIL tái lập vẫn khép khoảng cách quan trọng mà TinyLight, GuideLight và LemgoRL mới giải quyết từng phần [S080](<GuideLight_IndustrialSolution_2024.md>), [S156](<TinyLight_onDevices_IJCAI2022.md>), [S157](<TowardsRealWorldDeployment_2021.md>).

---

## 10. Kết luận

Khảo sát toàn bộ corpus cho thấy RL-TSC đã đi qua ba giai đoạn: từ Q-learning/DQN ở nút đơn; sang pressure-guided MARL/GNN ở mạng lớn; rồi sang generalization, offline learning, safety, fairness và deployability. Các ưu thế đáng tin cậy đến từ **formulation có cấu trúc**, không đơn thuần từ model lớn. Các yếu điểm lặp lại là lane-centric state, scalar reward, simulator behavior đơn giản, observation lý tưởng, baseline yếu và thiếu field validation.

Đối với Hà Nội, research gap có sức nặng nhất không phải “chưa dùng thuật toán X”, mà là **chưa có lý thuyết/biểu diễn, benchmark và pipeline an toàn cho motorcycle-dominant mixed traffic quan sát không đầy đủ**. Hướng đề xuất—person–space pressure, belief state có uncertainty, dynamic spillback coordination, constrained person-centric objective và certified hybrid action—kết nối trực tiếp các nhánh tốt nhất của literature trong khi giải quyết giả định mà chúng còn bỏ ngỏ.

Tuyên bố nghiên cứu nên được giới hạn và kiểm chứng rõ: trước hết chứng minh trong benchmark Hà Nội hiệu chỉnh và stress-test rằng representation/constraints mới tạo lợi ích; sau đó mới bàn đến shadow/HIL và triển khai. Cách tiếp cận này tạo đóng góp vừa có chiều sâu phương pháp, vừa có giá trị địa phương, và tránh lặp lại mô-típ phổ biến “đưa một DRL model vào SUMO rồi so với fixed-time”.

---

## Phụ lục dẫn nguồn

Tất cả trích dẫn `[S001]–[S171]`, kể cả nguồn lân cận và chín tệp bị loại, được mô tả và liên kết tới toàn văn trong [SYSTEMATIC_REVIEW_EVIDENCE_MATRIX.md](<SYSTEMATIC_REVIEW_EVIDENCE_MATRIX.md>). Ma trận là phần bắt buộc của review này và là bằng chứng rằng 171/171 tệp đã được khảo sát.
