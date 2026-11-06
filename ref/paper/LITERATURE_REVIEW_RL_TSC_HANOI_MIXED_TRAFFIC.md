# Ứng dụng Reinforcement Learning cho tối ưu tín hiệu giao thông trong điều kiện mixed traffic tại Hà Nội

> **Trạng thái:** Bản chọn lọc ban đầu này đã được thay thế bởi [systematic review 171/171](<SYSTEMATIC_REVIEW_RL_TSC_HANOI_MIXED_TRAFFIC.md>) và [ma trận bằng chứng](<SYSTEMATIC_REVIEW_EVIDENCE_MATRIX.md>). Không dùng số lượng trích dẫn của bản này để đại diện cho toàn corpus.

## Literature review, phê bình phương pháp và chương trình nghiên cứu đề xuất

### Tóm tắt điều hành

Tài liệu trong thư mục cho thấy nghiên cứu điều khiển tín hiệu bằng reinforcement learning (RL-TSC) đã tiến từ Q-learning/DQN tại một nút sang các họ phương pháp có cấu trúc giao thông như pressure-based RL, multi-agent RL (MARL), graph/attention/transformer, meta-RL, offline RL và safe/constrained RL. Tuy nhiên, sự tiến bộ về thuật toán chưa chuyển tương ứng thành bằng chứng triển khai thực địa. Bốn vấn đề lặp lại xuyên suốt là: giả định cảm biến hoàn hảo, mô phỏng quá sạch, tối ưu một proxy hiệu quả thay vì mục tiêu xã hội đầy đủ, và đánh giá thiếu chuẩn hóa [R1], [R9]–[R13].

Đối với Hà Nội, khoảng trống quan trọng hơn cả là sự nhập nhằng của thuật ngữ *mixed traffic*. Phần lớn các bài gần đây dùng nó để chỉ *mixed autonomy*—human-driven vehicles (HDV) trộn với connected/robot/autonomous vehicles (CV/RV/CAV)—hoặc chỉ xét nhiều loại ô tô. Trong khi đó, bài toán thực tế cần *heterogeneous, multimodal and behaviorally mixed traffic*: xe máy, ô tô, xe buýt, xe tải, xe đạp, người đi bộ; khác biệt mạnh về kích thước, động học, mức tuân thủ làn/vạch dừng và quyền ưu tiên. Các kết quả dựa vào tỷ lệ CAV 60–100% hoặc hàng đợi theo làn không thể chuyển thẳng sang bối cảnh này [R12], [R24]–[R31], [R37].

Khoảng trống nghiên cứu có giá trị cao nhất là xây dựng một khung **uncertainty-aware, safety-constrained, person-centric graph MARL cho giao thông hỗn hợp ưu thế xe máy**, đi cùng benchmark được hiệu chỉnh bằng dữ liệu Hà Nội. Khung nên:

- biểu diễn trạng thái theo *movement/road-space region* và loại người tham gia, thay vì chỉ đếm xe theo làn;
- xem quan sát camera là không chắc chắn trong một POMDP, có che khuất, mất vết và sai phân loại;
- dùng pressure/occupancy có trọng số theo không gian hoặc passenger-car equivalent (PCE/PCU) làm inductive bias, nhưng tối ưu person-delay, tail delay và ưu tiên vận tải công cộng;
- đưa minimum green, yellow/all-red, clearance, pedestrian service, maximum red và chỉ báo xung đột như TTC/PET thành ràng buộc cứng hoặc CMDP, không chỉ là một số hạng reward;
- phối hợp động giữa các nút khi xuất hiện spillback, còn khi mạng thưa thì thực thi phân tán để giảm chi phí;
- học trước từ dữ liệu lịch sử/mô phỏng, sau đó chỉ fine-tune có bảo vệ và đánh giá ở chế độ shadow trước triển khai.

Đóng góp này mới hơn và có ý nghĩa hơn một so sánh thuần thuật toán kiểu DQN–PPO–SAC, vì nó đánh trực tiếp vào những giả định khiến các chính sách hiện có không phù hợp với Hà Nội.

---

## 1. Phạm vi và cách đọc kho tài liệu

### 1.1. Phạm vi

Review này tổng hợp các tệp Markdown trong thư mục hiện tại theo sáu câu hỏi:

1. TSC được mô hình hóa thành state–action–reward như thế nào?
2. Các họ thuật toán xử lý một nút, nhiều nút, khả năng tổng quát hóa và chi phí học ra sao?
3. Các nghiên cứu hiểu “mixed traffic” theo nghĩa nào?
4. Bằng chứng thực nghiệm có đủ để suy luận cho triển khai thực tế hay không?
5. Những giả định nào bị phá vỡ trong giao thông ưu thế xe máy và đa phương thức?
6. Khoảng trống nào vừa có tính mới, vừa có thể triển khai thành luận án/bài báo cho Hà Nội?

Các bài tổng quan, benchmark và bài chẩn đoán được dùng để xác định xu hướng chung; các bài thuật toán được dùng làm bằng chứng cho từng cơ chế; các bài 2025–2026 chưa thể hiện rõ tình trạng phản biện được xem là bằng chứng định hướng, không được đặt ngang với bài đã công bố.

### 1.2. Kiểm soát chất lượng corpus

Kho có độ phủ tốt nhưng không phải mọi tệp đều đúng nhãn. Ít nhất các tệp sau không được dùng làm bằng chứng:

- `PRGLight_GNN_RL_2020.md`: nội dung thực tế là bài toán Newtonian n-body;
- `UniTSA_universalAgent_2023.md`: nội dung thực tế là động học báo săn;
- `EcoDriving_signalized_JayawardanaWu_2021.md`: nội dung thực tế là mô hình dịch bệnh trên mạng;
- một số tệp kinh tế vĩ mô và game theory không trực tiếp thuộc RL-TSC.

Ngoài ra, “real-world network/data” trong review này không đồng nghĩa “field deployment”. Một bài có thể dùng hình học hoặc lưu lượng quan sát ngoài thực địa nhưng vẫn dùng hành vi xe mặc định, trạng thái hoàn hảo và điều khiển hoàn toàn trong SUMO/CityFlow. Tôi phân biệt bốn mức bằng chứng:

1. mạng và lưu lượng tổng hợp;
2. hình học hoặc demand thực, mô phỏng chưa hiệu chỉnh đầy đủ;
3. mô phỏng vi mô được hiệu chỉnh với sensing/controller constraints;
4. shadow test/pilot/điều khiển thực địa.

Phần lớn corpus nằm ở mức 1–2; LemgoRL, nghiên cứu reward đa phương thức và D2TSC tiến gần mức 3 [R13], [R14], [R19].

---

## 2. Định nghĩa đúng bài toán “mixed traffic” cho Hà Nội

### 2.1. Ba lớp “mixed” khác nhau

| Lớp | Thành phần | Ví dụ trong corpus | Mức phù hợp trực tiếp với Hà Nội |
|---|---|---|---|
| Mixed autonomy | HDV + CV/RV/CAV, khác nhau về kết nối/quyền điều khiển | CVLight, CoTV, TS-PVL, Neighbor-Aware, Large-Scale Mixed Traffic [R24], [R26]–[R29] | Thấp–trung bình trong ngắn hạn nếu tỷ lệ CAV thấp |
| Heterogeneous vehicles | xe con, van, pickup, truck, semi-trailer; khác kích thước/động học | Heterogeneous Mixed Traffic Control [R25] | Trung bình; có xét động học nhưng thiếu xe máy và hành vi phi làn |
| Heterogeneous multimodal road users | ô tô, xe máy, xe buýt, xe tải, xe đạp, người đi bộ; khác occupancy, vulnerability và hành vi | The Real Deal, HumanLight, cyclist/pedestrian/TSP studies [R12], [R30]–[R36] | Cao nhất, nhưng nghiên cứu hiện còn phân mảnh |

Một lỗi khái niệm cần tránh là coi “heterogeneous intersection” trong HeteroLight là heterogeneous road users. HeteroLight chủ yếu giải quyết khác biệt **topology và traffic distribution giữa các nút** bằng general feature extraction và intersection-specific latent variables; nó không tự động giải quyết xe máy, người đi bộ hay hành vi phi làn [R40].

### 2.2. Mô hình bài toán đề xuất

Với mạng nút giao $G=(V,E)$, mỗi nút $i\in V$ là một agent. Trạng thái thật $s_t$ gồm:

- occupancy, tốc độ, hướng chuyển động và queue/spillback theo vùng không gian;
- phân bố loại phương tiện/người tham gia $c\in\{motorcycle,car,bus,truck,bicycle,pedestrian\}$;
- phase, elapsed green, downstream receiving capacity;
- thông tin ngữ cảnh: thời điểm, mưa/tầm nhìn nếu có, incident/roadwork;
- trạng thái liên nút và độ tin cậy truyền thông.

Agent chỉ thấy quan sát nhiễu $o_t\sim Z(o\mid s_t)$ từ camera/detector, nên mô hình phù hợp hơn là Dec-POMDP hoặc constrained Dec-POMDP, không phải MDP quan sát đầy đủ. Chính sách phải tối đa hóa hiệu quả theo người trong khi thỏa các ràng buộc an toàn và phục vụ tối thiểu:

\[
\max_\pi\; \mathbb{E}\left[\sum_t \gamma^t r_t^{\text{person-efficiency}}\right]
\quad \text{s.t.}\quad
J_k^C(\pi)\le d_k,\; k=1,\ldots,K.
\]

Các $J_k^C$ nên bao gồm vi phạm pha, maximum-red/service starvation, pedestrian clearance, conflict surrogate và rủi ro hàng đợi tràn ngược. Cách đặt này tách “mục tiêu muốn tốt hơn” khỏi “điều kiện không được vi phạm”, tránh việc một reward trọng số cho phép hiệu quả bù trừ an toàn.

---

## 3. Sự phát triển của các phương pháp RL-TSC

### 3.1. Từ điều khiển giao thông truyền thống đến RL

Các baseline truyền thống gồm fixed-time/Webster, green wave/offset, actuated control, SCOOT/SCATS, self-organizing control và max-pressure [R1]. Chúng có ba ưu điểm mà nghiên cứu RL thường đánh giá thấp:

- logic dễ kiểm toán và tương thích controller hiện hữu;
- ít hoặc không cần exploration;
- max-pressure có bảo đảm throughput/stability dưới các giả định hàng đợi.

Nhược điểm là phụ thuộc mô hình/quy tắc, hiệu chỉnh chuyên gia và kém thích nghi khi demand thay đổi ngoài thiết kế. Tuy nhiên, kết luận “RL tốt hơn truyền thống” chỉ có giá trị khi baseline được tối ưu công bằng. So sánh với fixed-time không tối ưu là ngưỡng quá thấp; tối thiểu phải có actuated, SOTL và max-pressure, tốt hơn nữa là controller thực hành đã hiệu chỉnh [R1], [R9], [R10].

### 3.2. Tabular Q-learning và DQN tại một nút

Các nghiên cứu ban đầu dùng Q-learning/SARSA, sau đó chuyển sang DQN để xấp xỉ (Q(s,a)). IntelliLight đưa state giàu hơn và đánh giá bằng demand thực; LIT/PressLight chỉ ra rằng thiết kế state–reward có cơ sở giao thông thường quan trọng hơn việc làm mạng phức tạp [R3], [R4]. Double DQN giảm overestimation; dueling architecture tách state value và action advantage; Rainbow kết hợp nhiều cải tiến. Các biến thể này phù hợp khi action rời rạc như chọn pha/giữ–đổi pha.

**Ưu điểm:** dễ triển khai cho action rời rạc, off-policy và replay buffer giúp tái sử dụng dữ liệu; có thể ổn định hơn actor–critic trong benchmark. RESCO và LibSignal cho thấy IDQN/DQN-based đôi khi vượt các phương pháp phối hợp phức tạp trong mạng thực tế không đều [R9], [R10].

**Nhược điểm:** joint action tăng theo cấp số nhân; Q-learning độc lập gặp non-stationarity trong MARL; DQN khó biểu diễn timing liên tục; hiệu quả nhạy với reward, action interval và observation. Nó cũng không tự giải quyết safety hay partial observability.

### 3.3. Actor–critic: A2C/PPO/DDPG/TD3/SAC

Actor–critic phù hợp với policy stochastic và action liên tục/parameterized như phase duration, split hoặc tốc độ CAV. MA2C dùng advantage actor–critic phân tán, neighborhood fingerprints và spatial discount để cải thiện observability và ổn định học nhiều nút [R7]. TWSAC của nhóm tác giả tại Vietnam National University, Hanoi áp dụng SAC cho ngã ba mô phỏng Unity và vượt fixed-time/PPO/DDPG/TD3 theo reward và số xe qua nút [R37].

**Ưu điểm:** linh hoạt với không gian hành động; PPO/SAC có thể học timing mượt hơn; CTDE cho phép critic dùng thông tin toàn cục nhưng actor thực thi cục bộ.

**Nhược điểm:** sample cost và độ nhạy hyperparameter cao; policy-gradient có thể hội tụ chậm hoặc bất ổn. RESCO ghi nhận IPPO có kết quả tốt ở vài task nhưng thất bại hội tụ ở task khác; LibSignal cũng quan sát actor–critic chậm hơn các DQN-based model trong một số bộ dữ liệu [R9], [R10]. TWSAC mới dừng ở ngã ba mô phỏng với phương tiện đồng nhất; chính tác giả nêu motorcycles, buses và emergency vehicles là hướng tương lai [R37].

### 3.4. Pressure-based RL: inductive bias mạnh nhất từ giao thông

PressLight nối reward/state RL với max-pressure: pressure phản ánh mất cân bằng giữa demand phía vào và receiving capacity phía ra [R4]. MPLight dùng pressure để đạt phối hợp ngầm và mở rộng tới hàng nghìn đèn [R5]. EfficientPressure giản lược representation; Advanced-MP/Advanced-XLight bổ sung cả xe đang chạy và xếp hàng; generalized phase pressure tiếp tục mở rộng lý thuyết cho lane/phase phức tạp [R8], [R39].

**Ưu điểm:** state gọn, học nhanh, ít đòi cảm biến hơn image-based policy; có giải thích giao thông; phù hợp network-level và spillback hơn reward chỉ dựa queue đầu vào.

**Nhược điểm:** pressure theo “số xe/làn” ngầm coi các đơn vị xe tương đối đồng nhất. Trong hỗn hợp xe máy–ô tô–xe buýt, một xe không đại diện cùng diện tích, passenger count, discharge rate hay mức dễ tổn thương. Queue theo làn cũng thiếu ổn định khi xe máy xen kẽ hoặc tạo nhiều hàng ảo. Vì vậy pressure cần được tái định nghĩa theo occupied space, movement-region, PCU/PCE, person count và downstream storage; nếu chỉ thay DQN bằng PressLight sẽ chưa đủ cho Hà Nội.

### 3.5. MARL và phối hợp mạng lưới

Ba kiến trúc chính là:

- **Centralized:** tối ưu toàn mạng nhưng joint state/action không mở rộng và tạo single point of failure.
- **Independent/decentralized:** mở rộng tốt, latency thấp, nhưng partial observability và non-stationarity gây phối hợp kém.
- **CTDE/hierarchical/regional:** critic hoặc training dùng thông tin vùng/toàn cục, actor chạy cục bộ; cân bằng giữa phối hợp và khả năng triển khai.

CoLight dùng graph attention để học ảnh hưởng lân cận thay vì offset cố định [R6]. STMARL ghép RNN thời gian với graph network không gian. Các hướng mới dùng diffusion graph, directed/hypergraph và soft actor–critic để biểu diễn quan hệ bậc cao. SEMI-CTDE chia mạng thành các vùng phụ thuộc mạnh; Dependency Dynamics chỉ ra rằng khi không có spillback, independent RL có thể đủ, còn khi spillback tạo dependency thì phối hợp tập trung có lợi.

**Ưu điểm:** graph/MARL phù hợp cấu trúc mạng đường, có thể ngăn một nút đẩy hàng xe sang downstream đã đầy; parameter sharing giảm số mô hình.

**Nhược điểm:** adjacency hình học không luôn bằng dependency động; GNN thường giả định thông tin lân cận đúng giờ; packet loss, detector failure và latency ít được mô phỏng [R12]. Parameter sharing có thể gây negative transfer giữa nút khác topology/demand; RESCO ghi nhận MPLight có thể divergence ở mạng nút không đều [R9]. Phối hợp toàn thời gian cũng lãng phí khi traffic thấp. Hà Nội phù hợp với **dynamic regional coordination activated by spillback/risk**, hơn là một graph cố định và đồng nhất.

### 3.6. Generalization, meta-learning và universal policies

MetaLight dùng MAML để thích nghi nhanh sang scenario mới; GeneraLight sinh nhiều flow bằng WGAN rồi meta-learn; MetaVIM mã hóa khác biệt task vào latent variable; AttendLight/UniLight dùng attention hoặc communication chuẩn hóa để xử lý cấu trúc biến thiên; X-Light dùng transformer tầng dưới/tầng trên cho transfer xuyên thành phố [R15]–[R17]. HeteroLight kết hợp general feature extraction với intersection-specific latent representation [R40].

**Ưu điểm:** giảm retraining cho từng nút; hữu ích khi Hà Nội có nhiều topology và demand pattern; pretraining đa nút có thể giảm sample cost.

**Nhược điểm:** “universal” thường chỉ đúng trong convex hull của cấu hình đã thấy. AttendLight nói rõ cấu hình mới cần có pattern tương tự trong training [R16]. Transfer giữa Jinan/Hangzhou/Manhattan không chứng minh transfer sang dòng xe máy phi làn. Nếu training distribution thiếu composition, behavior và sensing noise kiểu Hà Nội, meta-RL có thể thích nghi nhanh đến một policy sai. Do đó cần đánh giá **leave-one-intersection/corridor/district-out**, không chỉ random flow split.

### 3.7. Offline RL, imitation learning, transformers và model-based RL

DemoLight học từ controller cổ điển để giảm exploration. TransformerLight biến TSC thành sequence modeling từ state–action–return offline [R20]. D2TSC suy luận reward từ dữ liệu thô thực địa rồi học offline mà không cần simulator lý tưởng [R19]. OffLight xử lý dataset do nhiều behavior policies tạo ra bằng importance sampling, prioritized sampling và graph representation [R21]. Model-based/transfer methods học dynamics để planning hoặc chọn policy nguồn tương tự.

**Ưu điểm:** tránh trial-and-error nguy hiểm; khai thác log controller lịch sử; phù hợp lộ trình shadow deployment; transformer có thể học phụ thuộc dài hạn.

**Nhược điểm:** offline policy không đáng tin ngoài support của dataset; log từ controller hiện hành ít chứa hành động “xấu/lạ” nên khó đánh giá counterfactual. Importance sampling có variance cao; learned dynamics tích lũy model error; return-conditioning không tạo dữ liệu cho tình huống chưa từng xảy ra. Với Hà Nội, offline RL nên là **conservative initialization**, không phải bằng chứng đủ để deploy.

### 3.8. Safe/constrained RL, interpretability và khả năng triển khai

SafeLight dùng residual RL và road safety standards để giảm collision [R18]. Constrained MARL/MAPPO-LCE đưa GreenTime, GreenSkip và PhaseSkip thành cost constraints. Nghiên cứu multi-objective D3QN đồng tối ưu conflict, waiting time và CO₂ cho thấy có trade-off: waiting time tăng nhẹ so với policy chỉ tối ưu hiệu quả, đổi lại an toàn và phát thải tốt hơn [R33]. The Real Deal nhấn mạnh compliance, communication, detector uncertainty và heterogeneous road users là bốn rào cản triển khai [R12].

GuideLight ràng buộc input/output theo thực hành công nghiệp: flow thường là quan sát ổn định hơn queue/position; controller thực tế thường cần phase cycle có cấu trúc và quan hệ cycle–flow hợp lý [R23]. TinyLight chứng minh policy có thể chạy trên MCU 2 KB RAM/32 KB ROM [R22].

**Phê bình quan trọng:** “zero collisions” trong simulator không phải safety guarantee. Nếu simulator ngăn collision, dùng TTC không đầy đủ, hoặc pedestrian/motorcycle behavior không được hiệu chỉnh, policy chỉ an toàn trong thế giới mô phỏng. Reward penalty cho xung đột cũng cho phép bù trừ với throughput. Hướng mạnh hơn là hard safety shield + CMDP + stress testing theo uncertainty và rare events.

### 3.9. LLM cho TSC

Corpus có LLMLight/CoLLMLight/DGLight/EvolveSignal và CoMAL. LLM có lợi cho reasoning, sinh chiến lược, giải thích hoặc high-level planning, nhưng latency, stochasticity, chi phí, khó chứng nhận và thiếu bảo đảm closed-loop khiến chúng chưa phù hợp làm bộ điều khiển tín hiệu lõi. Với luận án Hà Nội, LLM chỉ nên là lớp hỗ trợ: sinh scenario, giải thích policy, truy vấn operator hoặc đề xuất rule; không nên là đóng góp điều khiển thời gian thực chính.

---

## 4. Phân tích state–action–reward ở góc độ mixed traffic

### 4.1. State/observation

Review nền tảng liệt kê queue, waiting time, volume, delay, speed, phase duration, congestion, position và current phase là state phổ biến [R1]. State càng giàu không mặc nhiên càng tốt: image/position grid làm tăng sample complexity, trong khi queue/pressure gọn thường cạnh tranh tốt [R1], [R3], [R11].

| State | Ưu điểm | Nhược điểm chung | Vấn đề riêng cho Hà Nội | Khuyến nghị |
|---|---|---|---|---|
| Vehicle count/flow theo làn | dễ đo, gọn | không biết queue/spillback | cùng số xe nhưng diện tích xe máy/xe buýt rất khác | count theo loại + occupied area + movement |
| Queue length | liên hệ delay, phổ biến | định nghĩa “stopped” khác nhau | queue phi làn, xe máy lọc lên đầu, occlusion | queue polygon/region + uncertainty interval |
| Pressure | inductive bias và scalability tốt | phụ thuộc receiving capacity | vehicle-count pressure gây sai khi composition đổi | spatial/person/PCU-weighted movement pressure |
| Position/occupancy grid | bắt được cấu trúc phi làn | chiều cao, cần camera sạch | phù hợp xe máy nhưng che khuất mạnh | multi-channel occupancy grid + encoder bất biến |
| Speed/acceleration | phản ánh stop–go và emissions | nhiễu tracking | hữu ích nhận biết informal queue và dilemma zone | phân bố/quantile theo class, không chỉ mean |
| Phase + elapsed time | cần cho Markov property | thường bị bỏ qua | clearance khác theo composition | bắt buộc đưa vào observation |
| Neighbor state | ngăn spillback | communication/latency | mạng ngắn, nút dày làm dependency biến đổi nhanh | message có timestamp, mask và confidence |

State đề xuất cho mỗi movement-region $m$ tại nút $i$:

\[
o_{i,m,t}=\big[n_{c},\; A^{occ}_{c},\; \bar v_c,\; q^{area}_c,\;
\hat\lambda_c,\; \sigma^2_{detect,c},\; storage^{down},\;
phase,\; elapsed\big]_{c\in C}.
\]

Ở đây $A^{occ}$ là diện tích mặt đường bị chiếm, $q^{area}$ là queue theo vùng, và $\sigma^2_{detect}$ cho policy biết độ tin cậy cảm biến. Policy không nên coi một estimate là ground truth.

### 4.2. Action

Bốn action phổ biến là chọn duration, chọn split, keep/switch và chọn next phase [R1]. Acyclic phase selection linh hoạt nhưng dễ tạo switching cao, khó dự báo và không tương thích logic controller. Nghiên cứu joint pedestrian–vehicle 2025 ghi nhận policy tăng switching hơn năm lần; dù giảm wait, nó có thể làm tăng stop–go và năng lượng [R30].

Cho Hà Nội, action hợp lý là **hybrid constrained action**:

- high-level theo chu kỳ: cycle, split, offset hoặc mục tiêu green band;
- low-level: extend/terminate trong biên an toàn;
- phase graph chỉ cho phép transition hợp lệ;
- yellow/all-red và pedestrian clearance do safety layer tự chèn;
- minimum/maximum green, maximum red và anti-flicker là hard constraints;
- decision interval có thể thay đổi nhưng reward phải chuẩn hóa theo thời gian.

Cách này giữ tính thích nghi nhưng vẫn kiểm toán và tích hợp được với controller hiện hữu.

### 4.3. Reward và nguy cơ Goodhart

Reward thường là tổ hợp queue, waiting, delay, speed, stops, throughput, switch cost và pressure [R1]. Nghiên cứu đánh giá 30 reward trên nút đa phương thức được hiệu chỉnh cho thấy average-speed và queue-based rewards cho waiting time tổng tốt, trong khi waiting/delay rewards nhạy mạnh với trọng số phương thức và đôi khi “học” không phục vụ người đi bộ [R14]. Điều này là biểu hiện điển hình của reward misspecification/Goodhart: tối ưu proxy mạnh hơn có thể làm proxy tách khỏi mục tiêu thật [R41].

Không nên dùng một weighted sum cố định duy nhất cho Hà Nội. Một cấu trúc tốt hơn là:

1. **Ràng buộc:** không vi phạm clearance/phase, conflict risk dưới ngưỡng, pedestrian/bus/movement không bị starvation.
2. **Mục tiêu chính:** giảm person-delay hoặc generalized person cost.
3. **Mục tiêu phụ:** giảm spillback, stops, emissions và variability.
4. **Risk/fairness:** CVaR hoặc 95th-percentile delay theo loại người dùng/movement.

Ví dụ reward hiệu quả sau khi safety được tách thành constraints:

\[
r_t=-\Delta D_t^{person}
-\lambda_q P_t^{spillback}
-\lambda_s N_t^{stops}
-\lambda_e E_t,
\]

với $D^{person}$ tính theo số hành khách thay vì số xe. Không nên để các hệ số $\lambda$ che giấu lựa chọn chính sách; cần báo Pareto front, sensitivity và reward report nêu rõ nhóm nào được lợi/hại.

### 4.4. Credit assignment và horizon

Một action ảnh hưởng nhiều bước và nhiều nút; reward tại nút downstream có thể do upstream gây ra. Reward thuần local thiếu coordination, reward global có variance và credit assignment kém. Giải pháp phù hợp gồm:

- difference reward/counterfactual advantage;
- value decomposition hoặc centralized critic;
- spatial discount theo thời gian hành trình;
- reward local + regional activated khi spillback;
- temporal model/recurrent belief state cho queue propagation.

Horizon phải đủ để thấy ít nhất vài chu kỳ và propagation qua nhiều nút. Đánh giá episode ngắn có thể ưu tiên xả xe qua biên hoặc chuyển congestion ra ngoài vùng đo.

---

## 5. Bằng chứng hiện tại về mixed traffic và giới hạn chuyển giao

### 5.1. Mixed autonomy: CV/RV/CAV với HDV

CVLight dùng asymmetric actor–critic: critic thấy CV và non-CV khi train, actor chỉ dùng CV khi execute; phương pháp có lợi ở penetration thấp nhưng vẫn khó ở mức cực thấp [R24]. CoTV phối hợp traffic light với CAV gần nhất mỗi approach, báo cáo giảm travel time, fuel, CO₂ và TTC so với baseline trong SUMO; cách giảm số CAV agent cải thiện scalability [R28].

Neighbor-Aware dùng reward cân bằng phân bố RV giữa các nút và báo cáo giảm waiting time so với local policy/traffic signal trong mạng 17 nút [R27]. Large-Scale Mixed Traffic 2025 phối hợp các nút signalized và các nút unsignalized do RV điều tiết; cải thiện rõ nhất ở 80% RV, nhưng một số cấu hình trung gian làm xấu kết quả, cho thấy việc chọn nút và geometry quan trọng [R26].

**Hạn chế cho Hà Nội:** lợi ích thường phụ thuộc penetration cao, V2X tin cậy và quyền điều khiển longitudinal của RV. Trong ngắn hạn, policy tín hiệu phải hoạt động tốt khi $p_{CAV}\approx0$, coi CAV data/control là tùy chọn tăng cường chứ không phải điều kiện cần.

### 5.2. Heterogeneous vehicle types

Heterogeneous Mixed Traffic Control dùng cars, pickups, vans, semi-trailers và trucks với tham số kích thước/động học khác nhau, trên các nút không đèn do RV điều tiết; nghiên cứu phát hiện “rarity advantage” cho loại xe hiếm và trade-off giữa chờ với emissions khi RV rate tăng [R25].

Đây là bước tiến so với xe đồng nhất, nhưng vẫn là mixed traffic trong phạm vi phương tiện bốn bánh và mixed autonomy. Xe máy không chỉ là “xe con ngắn hơn”: nó có khả năng đi song song trong một làn danh nghĩa, lọc qua khe, tạo discharge front nhiều cột và tương tác khác với vạch dừng. Vì vậy, chỉ thay length/max acceleration trong IDM là không đủ.

### 5.3. Pedestrians, cyclists, transit và person-centric control

The Real Deal ghi nhận trong 160 bài RL-TSC được khảo sát chỉ rất ít bài xét non-private vehicles và pedestrian; common state như queue/position không mã hóa khác biệt road-user [R12]. Các hướng tích cực gồm:

- reward đa phương thức được hiệu chỉnh trên nút thực, cho thấy lựa chọn reward có thể làm pedestrian bị bỏ đói [R14];
- cyclist-specific phase với 3DQN giảm chi phí waiting nhưng dùng Poisson arrivals và SUMO default-compliant behavior [R31];
- MARL transit priority dùng VDN/CTDE giảm bus delay 27% so với no-TSP nhưng mới ở hai nút và gây tăng nhẹ side-street delay [R32];
- HumanLight dùng person-pressure để ưu tiên HOV/transit và giảm person delay so với vehicle-level controller [R35];
- Fair TSC tối ưu tail/max waiting hoặc ổn định throughput, chỉ ra average efficiency có thể che khuất extreme waits [R34];
- joint pedestrian–vehicle corridor RL giảm wait của cả hai nhóm nhưng gặp spillback, switching cao và chưa so trực tiếp với strong RL baselines [R30];
- TS-PVL kết hợp protected/prohibited right-turn phase với pedestrian–CAV speed planning, giảm conflict/delay trong mô phỏng hiệu chỉnh từ Changsha; hiệu quả tăng theo CAV penetration và scalability vẫn mở [R29];
- human-centric MA2B-DDQN 2026 tối ưu số người bị delay và action branching, nhưng ablation cho thấy lợi ích tổng thể vẫn có thể làm pedestrian metrics xấu đi khi người trong xe đông hơn [R36].

Kết luận là “person-centric” tốt hơn “vehicle-centric” nhưng chưa tự động công bằng. Tổng số người bị delay vẫn ưu tiên nhóm đông; cần thêm service guarantees hoặc group-risk constraints cho pedestrian, cyclist và bus.

### 5.4. Safety, emissions và hiệu quả là các mục tiêu xung đột

CoTV và multi-objective D3QN cho thấy policy tối ưu đồng thời có thể cải thiện nhiều metric nhưng vẫn tồn tại trade-off [R28], [R33]. TTC/PET/conflict count là surrogate, không phải crash probability. CO₂ từ SUMO phụ thuộc trajectory/car-following calibration; giảm idle không luôn giảm emissions nếu acceleration và speed tăng [R25]. Do đó:

- báo cả mobility, safety surrogate, emissions và comfort;
- không suy diễn “an toàn hơn” chỉ từ reward hoặc zero simulated collisions;
- kiểm tra từng vehicle class vì truck/bus/motorcycle có dynamics và exposure khác;
- đánh giá Pareto front và policy preference, không chỉ một bộ trọng số.

---

## 6. Ma trận so sánh các họ phương pháp

| Họ phương pháp | Đại diện | Điểm mạnh | Điểm yếu | Vai trò nên dùng cho Hà Nội |
|---|---|---|---|---|
| Fixed/actuated/SOTL | Webster, actuated, SOTL [R1] | dễ kiểm toán, baseline thực tế | kém thích nghi ngoài plan | baseline bắt buộc và fallback |
| Max-pressure | MP, Efficient/Advanced/G2P [R4], [R8], [R39] | lý thuyết, gọn, scalable | đồng nhất hóa xe/làn; thiếu equity/safety | inductive bias, không phải giải pháp hoàn chỉnh |
| DQN/DDQN/D3QN/Rainbow | IntelliLight, PressLight, SafeLight [R4], [R18] | tốt cho phase rời rạc, off-policy | overestimation/non-stationarity, action cứng | strong single-agent/local baseline |
| A2C/PPO/SAC | MA2C, TWSAC [R7], [R37] | stochastic/continuous, CTDE | sample-heavy, nhạy và khó chứng nhận | policy backbone nếu action timing cần linh hoạt |
| Graph/attention MARL | CoLight, STMARL, HeteroLight [R6], [R40] | mô hình hóa topology/dependency | communication, fixed graph, negative transfer | backbone mạng lưới với dependency động |
| Meta/universal | MetaLight, GeneraLight, X-Light [R15]–[R17] | thích nghi nhanh, giảm retrain | phụ thuộc diversity của source tasks | pretrain đa nút/quận; phải kiểm tra OOD thật |
| Offline/sequence | D2TSC, TransformerLight, OffLight [R19]–[R21] | an toàn hơn, dùng log | support/coverage và reward inference | khởi tạo conservative + shadow evaluation |
| Safe/constrained | SafeLight, MAPPO-LCE [R18] | tách requirements khỏi efficiency | surrogate/constraint calibration | safety layer + CMDP là thành phần lõi |
| Person/fairness-aware | HumanLight, Fair-TSC, MA2B-DDQN [R34]–[R36] | tránh car-centric metric | group lớn vẫn lấn át group yếu | person-delay + group service constraints |
| Joint signal–CAV | CVLight, CoTV, TS-PVL [R24], [R28], [R29] | tận dụng V2I/trajectory control | phụ thuộc penetration/connectivity | extension dài hạn, không phải giả định nền |
| LLM-based | LLMLight/CoLLMLight/CoMAL | reasoning và giải thích | latency, stochasticity, khó chứng nhận | hỗ trợ operator/scenario, không điều khiển lõi |

---

## 7. Các research gap được ưu tiên cho Hà Nội

Thang ưu tiên dưới đây kết hợp: tính mới khoa học, tác động thực tế và khả năng hoàn thành với dữ liệu/mô phỏng vi mô.

| Ưu tiên | Research gap | Vì sao literature chưa giải quyết | Câu hỏi nghiên cứu khả thi | Mức mới / khả thi |
|---:|---|---|---|---|
| 1 | **Motorcycle-dominant, weak-lane-discipline traffic** | mixed traffic chủ yếu là HDV–CAV hoặc cars–trucks; queue/pressure vẫn theo làn [R24]–[R29], [R37] | Movement-region/space-occupancy state và PCU/person pressure có vượt lane-count PressLight/CoLight khi tỷ lệ xe máy và mức lọc dòng thay đổi? | Rất cao / cao |
| 2 | **Uncertainty-aware observation** | đa số dùng state sạch từ simulator; detector noise/failure ít được thiết kế từ đầu [R12] | Belief-state/POMDP policy có duy trì hiệu quả và an toàn dưới occlusion, missed detection, class confusion và camera outage không? | Rất cao / cao |
| 3 | **Safety as constraints, not reward** | collision/conflict thường là penalty; simulator có thể triệt tiêu va chạm [R12], [R18], [R33] | Hard shield + CMDP có giữ conflict risk, maximum red và clearance dưới ngưỡng mà không mất nhiều person-throughput? | Cao / cao |
| 4 | **Person-centric nhưng bảo vệ nhóm yếu** | person objective vẫn bị nhóm đông chi phối; average delay che tail [R14], [R34]–[R36] | Kết hợp person-delay với CVaR/group service constraints có giảm bất công giữa motorcycle, bus passenger, pedestrian và minor movement? | Cao / cao |
| 5 | **Dynamic coordination theo spillback** | graph thường tĩnh; independent và centralized đều dùng bất kể dependency | Cơ chế chuyển local–regional theo spillback có tốt hơn always-independent và always-coordinated trên corridor ngắn, không đều? | Cao / trung bình–cao |
| 6 | **Hanoi-calibrated benchmark** | corpus không có benchmark Hà Nội mixed traffic; bài VNU Hanoi vẫn dùng phương tiện đơn giản và tự nêu motorcycles là future work [R37] | Có thể tạo benchmark công khai gồm topology, OD/composition, behavior, sensing noise, phase constraints và protocols tái lập không? | Rất cao / trung bình–cao |
| 7 | **Robustness to behavioral and demand shift** | generalization thường chỉ đổi flow/topology, ít đổi compliance/composition; incident làm policy suy giảm [R17], [R38] | Training đa domain theo composition, aggressiveness, rain/incident có giảm worst-case regret tại nút/corridor chưa thấy? | Cao / trung bình |
| 8 | **Offline-to-safe-online deployment** | offline RL bị support mismatch; online exploration nguy hiểm [R19]–[R21] | Conservative offline pretraining + shielded limited adaptation có vượt imitation/fixed policy khi demand drift? | Cao / trung bình |
| 9 | **Controller-compatible hybrid action** | acyclic phase có hiệu quả mô phỏng nhưng khó tích hợp; switching cao [R23], [R30] | Hierarchical cycle/split/offset + bounded extension có giữ gần hiệu quả RL tự do nhưng giảm switch và vi phạm? | Trung bình–cao / cao |
| 10 | **Low/no-CAV first, CAV optional** | nhiều mixed-autonomy result mạnh ở 60–100% penetration [R26], [R29] | Infrastructure-only policy có thể hưởng lợi đơn điệu từ CV/CAV data khi penetration tăng mà không suy giảm tại 0% không? | Cao / cao |
| 11 | **Causal/offline evaluation và policy accountability** | log chỉ phản ánh behavior policy; counterfactual khó; reward choice thiếu documentation | OPE có uncertainty bounds và reward report có dự báo đúng ranking trước simulator/pilot không? | Cao / trung bình |
| 12 | **Compute/communication-aware MARL** | graph MARL giả định truyền thông; TinyLight chủ yếu local [R12], [R22] | Policy pruning/quantization + stale-message training có đạt latency thiết bị biên và graceful degradation không? | Trung bình / cao |

### 7.1. Gap không nên chọn làm đóng góp chính

- Chỉ so sánh DQN, PPO, SAC trên một nút tổng hợp.
- Chỉ thêm một attention layer/GNN mà không thay formulation mixed traffic.
- Chỉ thêm xe máy như “vehicle type có chiều dài nhỏ hơn” trong SUMO.
- Chỉ tối ưu weighted sum queue–delay–emission rồi tuyên bố multi-objective.
- Chỉ dùng real traffic count nhưng không hiệu chỉnh hành vi, sensing và controller.
- Chỉ so với fixed-time hoặc báo best seed/best episode.

Các hướng này có thể là baseline/ablation, nhưng khó tạo đóng góp có sức thuyết phục.

---

## 8. Chương trình nghiên cứu khuyến nghị

### 8.1. Tên hướng đề xuất

**Uncertainty-Aware and Safety-Constrained Graph Multi-Agent Reinforcement Learning for Motorcycle-Dominant Mixed Traffic Signal Control in Hanoi**

Tên tiếng Việt:

**Điều khiển tín hiệu giao thông hỗn hợp ưu thế xe máy tại Hà Nội bằng Graph MARL có xét bất định quan sát, an toàn và công bằng theo người tham gia giao thông.**

### 8.2. Ba đóng góp có thể tách thành bài báo

#### Bài 1 — Mô hình và benchmark Hanoi-MixTSC

- Chọn 1 nút ba/ngã tư phức tạp và 1 corridor 5–10 nút; nếu dữ liệu đủ, thêm một subnetwork không đều.
- Trích xuất demand theo hướng, turning ratio, vehicle class, pedestrian count, trajectory/speed, phase log.
- Hiệu chỉnh motorcycle lateral behavior, filtering, gap acceptance, stop-line compliance và saturation discharge theo từng class.
- Xây observation pipeline mô phỏng đúng camera: detection zone, occlusion, missed/false detection, class confusion, latency.
- Công bố train/validation/test split theo ngày và theo scenario; giữ một nút/corridor hoàn toàn unseen.

**Novelty:** benchmark không chỉ có demand Hà Nội mà còn có *behavioral mixedness + sensing uncertainty + controller constraints*.

#### Bài 2 — Movement-centric, person/fairness-aware constrained RL tại một nút

- So sánh lane-count state với movement-region occupancy grid.
- Đề xuất spatial pressure có trọng số occupied area/PCU và person count.
- Dùng DDQN/PPO/SAC làm backbone, nhưng safety shield quản lý transition/min–max green/yellow/all-red/pedestrian clearance.
- Reward chính là person-delay; constraints cho 95th waiting, maximum red và conflict surrogate.
- Báo Pareto front giữa efficiency–safety–equity, không chốt một bộ trọng số duy nhất.

**Novelty:** formulation mixed traffic, không phải kiến trúc mạng.

#### Bài 3 — Dynamic regional graph MARL và robust transfer

- Mỗi nút chạy actor cục bộ; centralized critic học khi train.
- Graph edge/attention phụ thuộc predicted spillback/travel time và confidence của message.
- Khi dependency thấp, agent dùng local policy; khi spillback tăng, kích hoạt regional coordination.
- Pretrain trên nhiều composition/demand/behavior domains; fine-tune offline hoặc shielded online.
- Stress-test incidents, sensor outage, rain-like detection degradation, communication latency và OD shift.

**Novelty:** coordination theo dependency động và uncertainty, phù hợp mạng không đều.

### 8.3. Giả thuyết nghiên cứu

- **H1:** movement-region occupied-space state giảm person-delay và spillback hơn lane-count state khi motorcycle share/compliance thay đổi, nhưng không làm tăng detector cost quá mức.
- **H2:** PCU/person-weighted spatial pressure tổng quát hóa theo composition tốt hơn vehicle-count pressure.
- **H3:** safety shield + CMDP giữ violation rate gần 0 và giảm tail conflict risk, với mức mất efficiency chấp nhận được so với reward-only policy.
- **H4:** dynamic regional coordination vượt independent MARL ở congested/spillback regimes và gần bằng independent MARL về latency khi traffic nhẹ.
- **H5:** uncertainty-aware belief policy có worst-case regret thấp hơn policy huấn luyện trên observation sạch.
- **H6:** policy infrastructure-only không suy giảm tại 0% CV/CAV và cải thiện đơn điệu khi thêm connected observations.

---

## 9. Thiết kế thực nghiệm tối thiểu nhưng đủ mạnh

### 9.1. Simulator và hiệu chỉnh

SUMO phù hợp vì hỗ trợ hành vi vi mô, pedestrian, collision, dynamic routing và có độ thực hơn CityFlow cho scenario phức tạp; CityFlow có thể dùng cho pretraining/scalability nhưng phải hiệu chỉnh cross-simulator [R10]. Đối với xe máy, cần bật/hiệu chỉnh mô hình chuyển động ngang hoặc bổ sung logic riêng; không dùng default car-following như một đại diện đủ.

Hiệu chỉnh theo thứ tự:

1. vehicle class share và turning movements;
2. speed/headway/acceleration distributions;
3. saturation flow và discharge profile theo composition;
4. queue shape/occupied area và spillback timing;
5. pedestrian arrival/crossing compliance;
6. network travel time/throughput và emissions surrogate.

Validation phải tách khỏi calibration. Nên dùng nhiều chỉ tiêu thay vì chỉ khớp flow tổng.

### 9.2. Baselines

**Giao thông truyền thống:**

- fixed-time/Webster đã tối ưu;
- actuated controller;
- SOTL;
- MaxPressure và một pressure variant.

**RL:**

- IDQN/DDQN hoặc Rainbow;
- IPPO/MA2C;
- PressLight/MPLight;
- CoLight hoặc graph MARL;
- HumanLight/person-pressure nếu có dữ liệu occupancy;
- SafeLight/constrained baseline;
- offline baseline nếu nghiên cứu dùng log.

Phải giữ cùng observation budget khi so sánh. Không cho phương pháp đề xuất dùng camera trajectories đầy đủ nhưng baseline chỉ dùng count, trừ khi mục tiêu là đánh giá giá trị cảm biến và có ablation tương ứng.

### 9.3. Scenarios

Tạo ma trận test ngoài phân phối:

- demand: thấp, trung bình, peak, oversaturated;
- composition: motorcycle share thấp/trung bình/cao, bus/truck pulse;
- behavior: compliant, moderate, aggressive/filtering;
- pedestrians: thấp/cao, jaywalking uncertainty nếu mô hình cho phép;
- disruptions: blocked lane, crash/roadwork, camera dropout, packet delay;
- geometry: 3-leg, 4-leg, short-link corridor, irregular intersections;
- CV/CAV: 0%, thấp, trung bình, cao như một extension.

Không chỉ randomize trong training rồi test cùng phân bố. Phải có hold-out theo composition, behavior và topology.

### 9.4. Metrics

| Nhóm | Metrics bắt buộc |
|---|---|
| Hiệu quả | person-delay, travel time, throughput, queue/occupied area, stops, spillback duration |
| Theo lớp | mean/median/95th wait cho motorcycle, car, bus passenger, pedestrian, minor movement |
| Công bằng | max/95th delay, group disparity, service starvation, Jain index hoặc worst-group performance |
| An toàn | TTC, PET, hard braking, red/clearance violations, conflict count theo loại tương tác |
| Môi trường | fuel/CO₂/energy với caveat về calibration, stop–go intensity |
| Robustness | worst-case/CVaR, relative regret, degradation slope dưới noise/incident |
| Triển khai | inference latency, memory, message size/rate, packet-loss degradation, phase-switch frequency |
| Học | sample efficiency, convergence variance, wall-clock và simulator steps |

Average travel time có survivor bias nếu chỉ tính xe đã hoàn thành; luôn báo throughput/unfinished vehicles. Với dynamic routing, travel time có thể thay đổi do route choice nên cần tách hiệu quả signal khỏi routing [R10].

### 9.5. Protocol thống kê và tái lập

- tối thiểu 5–10 random seeds cho mỗi cấu hình quan trọng;
- báo mean, confidence interval và distribution, không chỉ best episode;
- cùng training budget và hyperparameter-search budget;
- validation dùng để chọn checkpoint, test chỉ chạy một lần theo protocol;
- paired bootstrap hoặc nonparametric test trên các episode/scenario;
- ablation cho state, reward, constraints, dynamic graph, uncertainty module;
- báo failure cases và constraint violations, kể cả khi trung bình tốt;
- công bố code/config/demand/phase map và corpus provenance nếu điều kiện dữ liệu cho phép.

RESCO cho thấy kết luận có thể đảo chiều giữa synthetic và realistic network, còn LibSignal cho thấy simulator khác nhau có thể cho thứ hạng metric khác nhau [R9], [R10]. Vì vậy cross-scenario và, nếu khả thi, cross-simulator validation là cần thiết.

---

## 10. Lộ trình triển khai an toàn

Một lộ trình thực tế nên đi qua các cổng sau:

1. **Replay/offline evaluation:** phát lại log demand và so với controller hiện hành.
2. **Calibrated digital twin:** randomized behavior/sensor/domain và stress testing.
3. **Hardware/controller-in-the-loop:** kiểm tra action latency, transition logic, fail-safe.
4. **Shadow mode:** policy nhận observation thực nhưng không điều khiển; so quyết định và dự báo hậu quả.
5. **Bounded pilot:** chỉ cho phép extension/split trong giới hạn, controller hiện hành làm fallback.
6. **Monitoring:** drift, group delay, constraint violation, sensor health và rollback rule.

Online exploration trực tiếp trên đường không được xem là điều kiện cần của adaptive RL. Policy có thể học offline, thích nghi trong digital twin và chỉ cập nhật ngoài giờ sau kiểm định.

---

## 11. Kết luận tổng hợp

Literature đã giải quyết khá tốt ba bài toán: học phase policy tại nút đơn, mở rộng coordination bằng MARL/graph và giảm sample cost bằng transfer/offline RL. Nhưng các kết quả mạnh nhất vẫn được xây trên ontology giao thông đơn giản: xe là đơn vị tương đương, hàng đợi theo làn, cảm biến sạch, compliance cao và mục tiêu chính là average vehicle delay.

Đối với Hà Nội, research gap không phải là “chưa dùng thuật toán mới nhất”, mà là **chưa có một formulation và benchmark phản ánh mixedness thực sự**. Một nghiên cứu có sức thuyết phục nên chứng minh đồng thời rằng policy:

- hiểu khác biệt xe máy–ô tô–xe buýt–người đi bộ;
- hoạt động khi dữ liệu camera không hoàn hảo;
- không đổi an toàn/công bằng lấy vài phần trăm delay trung bình;
- phối hợp khi cần nhưng vẫn chạy phân tán khi truyền thông hỏng;
- tổng quát hóa qua demand, composition, behavior và topology;
- tương thích logic controller và có fallback kiểm toán được.

Do đó, hướng được khuyến nghị là **movement-centric + person/fairness-aware + safety-constrained + uncertainty-aware graph MARL**, được đánh giá trên **Hanoi-MixTSC benchmark**. Đây là một chuỗi đóng góp liền mạch từ mô hình hóa, thuật toán đến khả năng triển khai, đồng thời trực tiếp lấp khoảng trống mà cả các survey nền tảng lẫn các bài mixed-autonomy gần đây vẫn để ngỏ.

---

## Tài liệu tham khảo từ corpus

[R1] Wei, H., Zheng, G., Gayah, V., & Li, Z. *A Survey on Traffic Signal Control Methods*. [Tệp nguồn](./Survey_TSC_Methods_Wei2019.md).

[R2] Yau, K.-L. A., Qadir, J., Khoo, H. L., Ling, M. H., & Komisarczuk, P. *A Survey on Reinforcement Learning Models and Algorithms for Traffic Signal Control*. [Tệp nguồn](./A%20Survey%20on%20Reinforcement%20Learning%20Models%20and%20Algorithms%20for%20Traffic%20Signal%20Control.md).

[R3] Wei, H. et al. *Diagnosing Reinforcement Learning for Traffic Signal Control*. [Tệp nguồn](./LIT_DiagnosingRL_for_TSC_2019.md).

[R4] Wei, H. et al. *PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network*. [Tệp nguồn](./PressLight_KDD2019.md).

[R5] Chen, C. et al. *Toward A Thousand Lights: Decentralized Deep Reinforcement Learning for Large-Scale Traffic Signal Control*. [Tệp nguồn](./MPLight_ThousandLights_AAAI2020.md).

[R6] Wei, H. et al. *CoLight: Learning Network-level Cooperation for Traffic Signal Control*. [Tệp nguồn](./CoLight%20Learning%20Network-level%20Cooperation%20for%20Traffic%20Signal%20Control.md).

[R7] Chu, T., Wang, J., Codecà, L., & Li, Z. *Multi-Agent Deep Reinforcement Learning for Large-scale Traffic Signal Control*. [Tệp nguồn](./MA2C_Chu_LargeScale_TITS2020.md).

[R8] Zhang, L. et al. *Expression Might Be Enough: Representing Pressure and Demand for Reinforcement Learning Based Traffic Signal Control*. [Tệp nguồn](./AdvancedMP_ICML2022.md).

[R9] Ault, J., & Sharon, G. *Reinforcement Learning Benchmarks for Traffic Signal Control (RESCO)*. [Tệp nguồn](./RESCO_benchmark_NeurIPS2021.md).

[R10] Mei, H. et al. *LibSignal: An Open Library for Traffic Signal Control*. [Tệp nguồn](./LibSignal_MachineLearning2024.md).

[R11] *Back to Basics: Deep Reinforcement Learning in Traffic Signal Control*. [Tệp nguồn](./BackToBasics_DRL_TSC_2021.md).

[R12] *The Real Deal: A Review of Challenges and Opportunities in Moving Reinforcement Learning-Based Traffic Signal Control Systems Towards Reality*. [Tệp nguồn](./TheRealDeal_review_2022.md).

[R13] Müller, A. et al. *Towards Real-World Deployment of Reinforcement Learning for Traffic Signal Control (LemgoRL)*. [Tệp nguồn](./TowardsRealWorldDeployment_2021.md).

[R14] Cabrejas-Egea, A. et al. *Assessment of Reward Functions in Reinforcement Learning for Multi-Modal Urban Traffic Control under Real-World Limitations*. [Tệp nguồn](./AssessmentRewardFunctions_MultiModal_2020.md).

[R15] Zang, X. et al. *MetaLight: Value-based Meta-reinforcement Learning for Traffic Signal Control*. [Tệp nguồn](./MetaLight_AAAI2020.md); Liu, C. et al. *GeneraLight*. [Tệp nguồn](./GeneraLight_CIKM2020.md).

[R16] Oroojlooy, A. et al. *AttendLight: Universal Attention-Based Reinforcement Learning Model for Traffic Signal Control*. [Tệp nguồn](./AttendLight_NeurIPS2020.md); Jiang, Q. et al. *UniLight*. [Tệp nguồn](./UniLight_IJCAI2022.md).

[R17] Jiang, H. et al. *X-Light: Cross-City Traffic Signal Control Using Transformer on Transformer as Meta MARL*. [Tệp nguồn](./X-Light_IJCAI2024.md).

[R18] Du, W. et al. *SafeLight: A Reinforcement Learning Method toward Collision-free Traffic Signal Control*. [Tệp nguồn](./SafeLight_AAAI2023.md).

[R19] Li, J. et al. *A Fully Data-Driven Approach for Realistic Traffic Signal Control Using Offline Reinforcement Learning*. [Tệp nguồn](./FullyDataDriven_OfflineRL_2023.md).

[R20] Wu, Q. et al. *TransformerLight: A Novel Sequence Modeling Based Traffic Signaling Mechanism via Gated Transformer*. [Tệp nguồn](./TransformerLight_KDD2023.md).

[R21] Bokade, R., & Jin, X. *OffLight: An Offline Multi-Agent Reinforcement Learning Framework for Traffic Signal Control*. [Tệp nguồn](./OffLight_2024.md).

[R22] Xing, D. et al. *TinyLight: Adaptive Traffic Signal Control on Devices with Extremely Limited Resources*. [Tệp nguồn](./TinyLight_onDevices_IJCAI2022.md).

[R23] Jiang, H. et al. *GuideLight: “Industrial Solutions” Guidance for More Practical Traffic Signal Control Agents*. [Tệp nguồn](./GuideLight_IndustrialSolution_2024.md).

[R24] Mo, Z. et al. *CVLight: Decentralized Learning for Adaptive Traffic Signal Control with Connected Vehicles*. [Tệp nguồn](./CVLight_TRC2022.md).

[R25] Islam, I. et al. *Heterogeneous Mixed Traffic Control and Coordination*. [Tệp nguồn](./Heterogeneous_Mixed_Traffic_Control_and_Coordinati.md).

[R26] Liu, S. et al. *Large-Scale Mixed-Traffic and Intersection Control using Multi-agent Reinforcement Learning*. [Tệp nguồn](./LargeScale_MixedTraffic_MARL_2025.md).

[R27] Islam, I., & Li, W. *Neighbor-Aware Reinforcement Learning for Mixed Traffic Optimization in Large-scale Networks*. [Tệp nguồn](./NeighborAware_MixedTraffic_2024.md).

[R28] Guo, J., Cheng, L., & Wang, S. *CoTV: Cooperative Control for Traffic Light Signals and Connected Autonomous Vehicles Using Deep Reinforcement Learning*. [Tệp nguồn](./CoTV_Cooperative_Control_for_Traffic_Light_Signals_and_Connected_Autonomous_Vehicles_Using_Deep_Reinforcement_Learning.md).

[R29] Zhang, G., Huang, H., & Chang, F. *TS-PVL: Two-Stage DRL-Based Traffic Light With Pedestrian–Vehicle Control in Mixed-Autonomy Traffic*. [Tệp nguồn](./TS-PVL_Two-Stage_Deep-Reinforcement-Learning-Based_Traffic_Light_With_Pedestrian-Vehicle_Control_in_Mixed-Autonomy_Traffic.md).

[R30] Poudel, B. et al. *Joint Pedestrian and Vehicle Traffic Optimization in Urban Environments using Reinforcement Learning*. [Tệp nguồn](./JointPedestrianVehicle_RL_2025.md).

[R31] Magnana, L., Rivano, H., & Chiabaut, N. *A Deep Reinforcement Learning Solution to Help Reduce the Cost in Waiting Time of Securing a Traffic Light for Cyclists*. [Tệp nguồn](./DRL_cyclists_waitingtime_2023.md).

[R32] Kwesiga, D. K. et al. *Integrating Transit Signal Priority into Multi-Agent Reinforcement Learning Based Traffic Signal Control*. [Tệp nguồn](./TransitSignalPriority_MARL_2024.md).

[R33] Mirbakhsh, S., & Azizi, M. *Adaptive Traffic Signal's Safety and Efficiency Improvement by Multi-Objective Deep Reinforcement Learning*. [Tệp nguồn](./MultiObj_DRL_safety_decarbonization_2024.md).

[R34] Raeis, M., & Leon-Garcia, A. *A Deep Reinforcement Learning Approach for Fair Traffic Signal Control*. [Tệp nguồn](./Fair_TSC_DRL_2021.md).

[R35] Vlachogiannis, D. M. et al. *HumanLight: Incentivizing Ridesharing via Human-centric Deep Reinforcement Learning in Traffic Signal Control*. [Tệp nguồn](./HumanLight_2023.md).

[R36] Zhang, X. et al. *Human-Centric Traffic Signal Control for Equity: A Multi-Agent Action Branching DRL Approach* (tài liệu 2026 trong corpus). [Tệp nguồn](./HumanCentric_Equity_MARL_2026.md).

[R37] Canh, T. N., Tuan, A. P., & HoangVan, X. *Design of Deep Reinforcement Learning Approach for Traffic Signal Control at Three-way Crossroads* (Research Square preprint, 2023). [Tệp nguồn](./Design_of_Deep_Reinforcement_Learning_Approach_for.md).

[R38] Nguyen, D. V. A. et al. *Robustness of Reinforcement Learning-Based Traffic Signal Control under Incidents: A Comparative Study*. [Tệp nguồn](./Robustness_RL_TSC_under_Incidents_2025.md).

[R39] Liao, X.-C. et al. *Generalized Phase Pressure Control Enhanced Reinforcement Learning for Traffic Signal Control*. [Tệp nguồn](./GeneralizedPhasePressure_2025.md).

[R40] *HeteroLight: A General and Efficient Learning Approach for Heterogeneous Traffic Signal Control*. [Tệp nguồn](./HeteroLight_IROS2024.md).

[R41] Pan, A. et al. *The Effects of Reward Misspecification: Mapping and Mitigating Misaligned Models*. [Tệp nguồn](./Pan2022_RewardMisspecification.md); *Goodhart's Law in Reinforcement Learning*. [Tệp nguồn](./GoodhartLaw_in_RL_ICLR2024.md).
