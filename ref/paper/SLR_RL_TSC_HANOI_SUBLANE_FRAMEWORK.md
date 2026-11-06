# Reinforcement Learning for Traffic Signal Control in Hanoi's Motorcycle-Dominant Mixed Traffic

## A Systematic Literature Review and a Sub-Lane Multi-Agent RL Framework

## 1. Executive Summary

### 1.1 Scope and review protocol

This report systematically reviews all **171 Markdown records** in the supplied corpus. The audit identified 130 direct traffic-signal-control (TSC) studies, 12 reviews/benchmarks/deployment studies, 14 adjacent studies on vehicle control, eco-driving, unsignalized intersections, or behavioral modeling, six general RL/governance sources, and nine records whose full text was unrelated to TSC. No byte-identical duplicates were found. Every record, including exclusions, is documented in the companion [complete S001–S171 evidence matrix](<SYSTEMATIC_REVIEW_EVIDENCE_MATRIX.md>).

The review used full-text coding rather than title-only screening. Each record was coded for: state, action, reward, learning algorithm, coordination architecture, temporal/spatial representation, simulator or data source, intersection/network scale, road-user composition, evidence strength, deployment assumptions, and reported limitations. Because studies use different traffic demands, baselines, simulators, metrics, action intervals, and episode definitions, their reported percentage improvements are not statistically commensurable. Accordingly, this is a structured qualitative synthesis rather than an invalid pooled meta-analysis.

The corpus is systematic with respect to the supplied folder, not necessarily exhaustive of all papers published worldwide. Nine mislabeled records are retained in the audit denominator but excluded from TSC inference. The 130 direct TSC papers were internally rated as 59 high-, 50 medium-, and 21 low-strength simulation studies; “high” denotes comparatively strong benchmarking or realism within this corpus, not field deployment. The corpus contains no confirmed network-scale field deployment of an RL controller, consistent with the deployment reviews [S001](<A survey of reinforcement and deep reinforcement learning for coordination in intelligent traffic light control.md>) and [S155](<TheRealDeal_review_2022.md>).

### 1.2 Principal findings

The literature has progressed through four broad stages:

1. tabular Q-learning and function approximation for isolated intersections;
2. DQN/actor–critic control with richer spatial states and flexible phase timing;
3. pressure-guided MARL, graph attention, and hierarchical coordination at network scale;
4. transfer/meta-learning, offline RL, safe/constrained control, multimodal objectives, interpretability, and deployment-oriented design.

The most reproducible gains do not arise simply from deeper networks. They arise from better problem formulation: pressure-based traffic priors [S135](<PressLight_KDD2019.md>), phase competition and invariance [S102](<Learning Phase Competition for Traffic Signal Control.md>), concise queue states [S137](<QueueLength_Attention_TSC.md>), feasible cyclic actions [S058](<DynLight_2022.md>), and realistic signal logic [S157](<TowardsRealWorldDeployment_2021.md>). RESCO and LibSignal show that algorithm rankings change when the simulator, sensing assumptions, and intersection layout change [S105](<LibSignal_MachineLearning2024.md>), [S143](<RESCO_benchmark_NeurIPS2021.md>).

The decisive gap for Hanoi is a **model–reality mismatch**. Most papers assume lane-disciplined passenger-car traffic. Papers labeled “mixed traffic” generally mean connected versus non-connected vehicles, human-driven versus robot vehicles, or several four-wheel vehicle classes [S036](<CVLight_TRC2022.md>), [S064](<ENHANC~2.md>), [S081](<Heterogeneous_Mixed_Traffic_Control_and_Coordinati.md>), [S099](<LargeScale_MixedTraffic_MARL_2025.md>). They do not represent motorcycle filtering, parallel riding, lateral gap exploitation, queue spreading across the road width, stop-line accumulation, class-dependent start-up behavior, or movement intentions that are not aligned with marked lanes. The Hanoi-specific three-way-intersection study itself leaves motorcycles, buses, emergency vehicles, and communication for future work [S047](<Design_of_Deep_Reinforcement_Learning_Approach_for.md>).

### 1.3 Recommended research contribution

The recommended contribution is a **Sub-Lane Spatio-Temporal Graph MAPPO framework (SL-STG-MAPPO)** with the following defining properties:

- each physical approach is divided laterally into elementary sub-lanes;
- a motorcycle occupies one sub-lane and a passenger car occupies two adjacent sub-lanes;
- the observation is a masked spatial–temporal tensor containing sub-lane occupancy, class, intended movement, speed, waiting time, and sensing confidence;
- phase service rates depend on green age and the sub-lane composition at the stop line, explicitly modeling the high early-green motorcycle discharge pulse;
- movement demand is represented by finite-capacity **sub-lane pressure**, not lane-level vehicle count;
- lateral fragmentation, effective sub-lane blockage, zero-discharge deadlock, downstream spillback, and inter-class waiting inequity are penalized;
- a graph-attention CTDE critic coordinates intersections, while local actors execute independently;
- a certified signal-logic shield enforces minimum green, maximum green, yellow/all-red, pedestrian clearance, phase conflicts, and fallback behavior.

The core scientific question is therefore not whether PPO outperforms DQN on a Hanoi-shaped map. It is whether a sub-lane state and finite-capacity service model provide a more sufficient and transferable control representation than lane-count pressure under motorcycle-dominant, weak-lane-disciplined traffic.

---

## 2. Taxonomy and Methodological Mapping

### 2.1 RL formulation taxonomy

Let a signal controller operate in a partially observed Markov game. At time (t), intersection (i) receives observation (o^i_t), selects signal action (a^i_t), and receives local/network reward (r^i_t). The global state is not directly observable, and each neighboring policy changes the effective transition law. The major formulations in the corpus are summarized below.

| Method family | Representative algorithms/papers | Typical state (S) | Typical action (A) | Typical reward (R) | Simulation/evidence | Dominant lane assumption |
|---|---|---|---|---|---|---|
| Tabular RL and compact function approximation | Q-learning, average-cost Q-learning, policy-gradient AC [S139](<Reinforcement Learning (Q-LEARNING) traffic light controller within intersection traffic system.md>), [S140](<Reinforcement_learning_with_average_cost_for_adaptive_control_of_traffic_lights_at_intersections.md>), [S141](<Reinforcement_Learning_With_Function_Approximation_for_Traffic_Signal_Control.md>) | Discretized queue, elapsed red, congestion class | Select phase or timing plan | Queue, wait, long-run average cost | Custom/cellular automata and small simulated networks | One queue per lane; low/medium/high lane congestion |
| Image/grid-based DQN | DQN, Double/Dueling DQN, PER, CNN [S011](<An Intersection Signal Control Method Based on Deep Reinforcement Learning.md>), [S104](<Liang_DRL_TrafficLightCycleControl_2018.md>), [S170](<Using a Deep Reinforcement Learning Agent for Traffic Signal Control.md>) | Cell occupancy/speed matrices or discrete traffic-state image | Direct phase choice; duration increment/decrement | Delay difference, cumulative wait, queue, stops | Predominantly SUMO/custom single-intersection experiments | Vehicles centered in or assigned to lanes; lateral structure usually absent |
| Recurrent/POMDP value control | DRQN, RNN/LSTM-enhanced DQN [S092](<IndependentRL_WeaklyCooperative.md>), [S160](<Traffic Signal Control with Deep Reinforcement learning.md>) | Partial detector/GPS state plus temporal history | Phase selection | Delay/queue/wait | Probe-penetration or partially observed simulation | Missing vehicles modeled mainly as random partial detection |
| Actor–critic and policy optimization | A2C/MA2C, PPO/MAPPO, DDPG/TD3/SAC [S012](<An-adaptive-traffic-signal-control-scheme-with-Proximal-Policy-Optimization-based-on-deep.md>), [S014](<ATSC_MARL_realworld_corridor_2025.md>), [S041](<Deep Deterministic Policy Gradient for Traffic Signal Control of Single.md>), [S111](<MA2C_Chu_LargeScale_TITS2020.md>) | Queue, wait, phase, local/neighborhood state; sometimes image/graph embedding | Categorical phase, continuous duration, or hybrid timing vector | Delay, queue, pressure, multi-objective weighted reward | SUMO, VISSIM, CityFlow; isolated to corridor/network | Standard phase movements and lane-aligned queues |
| Traffic-theory-guided RL | PressLight, MPLight, Efficient/Advanced/G2P pressure, PDLight [S007](<AdvancedMP_ICML2022.md>), [S061](<EfficientPressure_2021.md>), [S076](<GeneralizedPhasePressure_2025.md>), [S130](<PDLight_2020.md>), [S135](<PressLight_KDD2019.md>) | Upstream/downstream lane or movement pressure, current phase | Select phase; fixed or dynamic duration | Negative pressure, remaining-capacity pressure, throughput proxy | CityFlow and large real-map demand datasets | Homogeneous lanes/movements; vehicle count or lane queue is the conserved unit |
| Structured phase competition | FRAP, MoveLight, AttentionLight [S102](<Learning Phase Competition for Traffic Signal Control.md>), [S117](<MoveLight_2024.md>), [S137](<QueueLength_Attention_TSC.md>) | Movement demand, phase pairs, queue features | Select competing phase | Queue, pressure, travel-time proxy | CityFlow/SUMO and several real-demand networks | Movements are inferred from fixed lane-to-turn mappings |
| Dynamic/cyclic timing | DynamicLight, DynLight-C, CycleControl, hierarchical cycle planning [S037](<CycleControl_VaryingInterventionFrequencies_2024.md>), [S057](<DynamicLight_TwoStage_2022.md>), [S058](<DynLight_2022.md>), [S083](<Hierarchical_PredictableCyclePlanning_2025.md>) | Phase demand and queue/pressure | Two-stage phase-duration; cyclic split; switch/extend | Travel time, adjusted delay, queue/pressure | CityFlow/SUMO, multiple real-demand scenarios | Conventional phase libraries; discharge rate assumed lane-stationary |
| Independent and shared-policy MARL | Independent DQN/A2C, parameter sharing, lenient DDQN [S040](<Decentralized_NetworkLevel_TSC_2020.md>), [S092](<IndependentRL_WeaklyCooperative.md>), [S118](<MPLight_ThousandLights_AAAI2020.md>) | Local state, sometimes neighbor fingerprints | Per-intersection phase | Local or shared pressure/delay | Grids, Monaco, Manhattan-scale maps | Local lanes and fixed adjacency; communication often idealized |
| CTDE/value decomposition/counterfactual MARL | MA2C, MAPPO, MADDPG, VDN, SocialLight [S014](<ATSC_MARL_realworld_corridor_2025.md>), [S111](<MA2C_Chu_LargeScale_TITS2020.md>), [S120](<Multi-agent deep reinforcement learning for urban traffic light control in vehicular networks.md>), [S150](<SocialLight_2023.md>), [S166](<TransitSignalPriority_MARL_2024.md>) | Local actor state; critic receives regional/global context | Decentralized phase/timing actions | Local-global mixture, decomposed return, marginal contribution | SUMO/VISSIM/CityFlow; corridor and city networks | Intersection is the agent; movement service remains lane based |
| Graph/hypergraph MARL | CoLight, AGRCNet, STMARL, UniLight, DHLight, hypergraph MA-SAC [S008](<AGRCNet-communicate-by-attentional-graph-relations-in-multi-agent-reinforcement-learning.md>), [S024](<CoLight Learning Network-level Cooperation for Traffic Signal Control.md>), [S049](<DHLight_2024.md>), [S088](<Hypergraphs_MARL_TSC_2024.md>), [S152](<STMARL A spatio-temporal multi-agent reinforcement learning approach for cooperative traffic light control.md>), [S168](<UniLight_IJCAI2022.md>) | Intersection/movement nodes and spatial-temporal messages | Local signal action after message aggregation | Network delay/pressure/queue | CityFlow and SUMO, synthetic and real-map networks | Road graph captures longitudinal connectivity; within-lane lateral interactions omitted |
| Hierarchical/region-based MARL | SHLight, SEMI-CTDE, CoordLight [S033](<CoordLight_2026.md>), [S084](<HierarchicalRL_TSC_SciReports2025.md>), [S149](<Semi_CTDE_MARL_TSC_2025.md>) | Worker local state plus regional manager context | Regional subgoal plus local phase action | Local/regional composite objective | Synthetic and real network simulations | Regions usually fixed or topology-driven rather than spillback-triggered |
| Meta/transfer/federated/universal RL | MetaLight, GeneraLight, MetaVIM, IG-RL, HeteroLight, X-Light, federated RL/FitLight [S070](<FederatedRL_scalable_TSC_SciReports2023.md>), [S071](<FitLight_2025.md>), [S075](<GeneraLight_CIKM2020.md>), [S082](<HeteroLight_IROS2024.md>), [S090](<IG-RL_TITS2022.md>), [S115](<MetaLight_AAAI2020.md>), [S171](<X-Light_IJCAI2024.md>) | Structure-agnostic, latent task, graph, or trajectory representation | Mostly phase choice | Pressure/delay/travel time across tasks | Multi-city/map datasets, mainly CityFlow/SUMO | Domain shift is usually demand/topology, not lane-discipline or behavioral physics |
| Offline/model-based/sequence RL | DemoLight, DataLight, D2TSC, OffLight, DTLight, TransformerLight, MADT, AMM [S039](<DataLight_2023.md>), [S045](<DemoLight_CIKM2019.md>), [S073](<FullyDataDriven_OfflineRL_2023.md>), [S106](<LightweightTransformers_Offline2Online_2023.md>), [S128](<OffLight_2024.md>), [S133](<PlanningObservationMismatch_WorldModels_2025.md>), [S151](<SpatiotemporalDecisionTransformer_MADT_2026.md>), [S165](<TransformerLight_KDD2023.md>) | Logged trajectories, coarse counts, history tokens, learned latent dynamics | Logged/discrete phase action; receding-horizon sequences | Inferred delay/queue reward, return-to-go, pressure | Offline datasets plus customized/CityFlow/SUMO evaluation | Historical support and observation semantics remain lane-based |
| Safety, fairness, and multimodal RL | SafeLight, constrained MARL, HumanLight, pedestrian/vehicle control, TSP, multi-objective D3QN [S013](<AssessmentRewardFunctions_MultiModal_2020.md>), [S027](<ConnectedATSC_Pedestrians_EXPDDQN_PLOS2025.md>), [S086](<HumanCentric_Equity_MARL_2026.md>), [S087](<HumanLight_2023.md>), [S126](<MultiObj_DRL_safety_decarbonization_2024.md>), [S148](<SafeLight_AAAI2023.md>), [S166](<TransitSignalPriority_MARL_2024.md>) | Vehicle/pedestrian/transit demand, conflict/TTC, person occupancy | Protected phase, priority, masked or constrained action | Person delay, fairness, conflicts, emissions, priority | SUMO/VISSIM and calibrated corridor/intersection cases | Adds modes as channels/weights but rarely models unstructured lateral interaction |
| LLM/hybrid interpretable control | LLMLight, CoLLMLight, DGLight, EvolveSignal, genetic-programming GPLight [S025](<CoLLMLight_2025.md>), [S048](<DGLight_LLM_2026.md>), [S067](<EvolveSignal_2025.md>), [S078](<GPLight_GeneticProgramming_explainable_2024.md>), [S108](<LLMLight_LightGPT_KDD2025.md>) | Structured textual/graph traffic description or interpretable features | Phase choice or generated heuristic plan | Simulator score, delay, stops | Mostly offline/simulated evaluation | Promising for explanation/strategy discovery; unsuitable as an uncertified fast safety loop |

### 2.2 State-space mapping

The state representation determines both control sufficiency and sensing feasibility.

| State class | Information retained | Main advantages | Main losses/risks | Representative evidence |
|---|---|---|---|---|
| Discrete queue/congestion bins | Coarse queue and elapsed time | Small, interpretable, low compute | Aliasing; loses within-queue composition and lateral geometry | [S140](<Reinforcement_learning_with_average_cost_for_adaptive_control_of_traffic_lights_at_intersections.md>), [S141](<Reinforcement_Learning_With_Function_Approximation_for_Traffic_Signal_Control.md>) |
| Lane aggregate vectors | Count, queue, wait, speed per lane | Easy integration with conventional detectors | Invalid when lane use is fluid; count treats motorcycles and buses similarly | [S012](<An-adaptive-traffic-signal-control-scheme-with-Proximal-Policy-Optimization-based-on-deep.md>), [S093](<IntelliLight A Reinforcement Learning Approach for Intelligent Traffic Light Control.md>) |
| Grid/image states | Longitudinal cell occupancy and speed | Preserves spatial ordering and stop-line structure | High-dimensional; usually lacks realistic sensor noise and lateral sub-lanes | [S104](<Liang_DRL_TrafficLightCycleControl_2018.md>), [S170](<Using a Deep Reinforcement Learning Agent for Traffic Signal Control.md>) |
| Pressure/movement states | Upstream-minus-downstream load; phase demand | Concise, scalable, grounded in flow theory | Standard proofs rely on lane/movement conservation and stable service rates | [S007](<AdvancedMP_ICML2022.md>), [S061](<EfficientPressure_2021.md>), [S135](<PressLight_KDD2019.md>) |
| Temporal/recurrent states | History of observations/actions | Mitigates partial observability and anticipates arrivals | Does not automatically quantify uncertainty; can overfit simulation patterns | [S079](<GPlight_GNNprediction_2020.md>), [S152](<STMARL A spatio-temporal multi-agent reinforcement learning approach for cooperative traffic light control.md>), [S160](<Traffic Signal Control with Deep Reinforcement learning.md>) |
| Graph/hypergraph states | Intersection/movement topology and neighbor messages | Scales and transfers across network structures | Fixed adjacency may not equal dynamic influence; communication failure is under-tested | [S024](<CoLight Learning Network-level Cooperation for Traffic Signal Control.md>), [S049](<DHLight_2024.md>), [S088](<Hypergraphs_MARL_TSC_2024.md>) |
| Latent/meta/adapted states | Task, site, neighbor, or sensor adapter embedding | Supports transfer and heterogeneous intersections | Hard to interpret; source–target similarity can be misleading | [S082](<HeteroLight_IROS2024.md>), [S116](<MetaVIM_2021.md>), [S133](<PlanningObservationMismatch_WorldModels_2025.md>) |
| Person/multimodal states | Pedestrians, occupancy, bus/passenger demand | Aligns control with human mobility rather than vehicle count | Requires difficult occupancy and cross-mode sensing | [S086](<HumanCentric_Equity_MARL_2026.md>), [S087](<HumanLight_2023.md>), [S096](<JointPedestrianVehicle_RL_2025.md>) |

### 2.3 Action-space mapping

| Action family | Definition | Operational advantage | Principal failure mode | Key papers |
|---|---|---|---|---|
| Direct phase selection | Select any admissible phase every fixed interval | Simple categorical RL action; highly responsive | Acyclic/unpredictable sequences; excessive switching | [S102](<Learning Phase Competition for Traffic Signal Control.md>), [S135](<PressLight_KDD2019.md>) |
| Switch/extend | Extend current phase or advance to next phase | Predictable cyclic order; small action set | Starvation or sluggish response if extension policy is poor | [S083](<Hierarchical_PredictableCyclePlanning_2025.md>) |
| Duration adjustment | Add/subtract seconds or choose duration bin | Represents variable demand without arbitrary phase order | Duration and phase decisions become coupled; large combinatorial action | [S104](<Liang_DRL_TrafficLightCycleControl_2018.md>), [S130](<PDLight_2020.md>) |
| Two-stage phase-duration | First choose phase, then green duration | Reduces joint-action complexity | Error propagation between stages; phase selector may dominate | [S057](<DynamicLight_TwoStage_2022.md>), [S058](<DynLight_2022.md>) |
| Cycle/split allocation | Select full-cycle green allocation and sometimes offsets | Compatible with industrial controllers and lower intervention frequency | Less reactive to incidents within the cycle | [S037](<CycleControl_VaryingInterventionFrequencies_2024.md>), [S080](<GuideLight_IndustrialSolution_2024.md>) |
| Action branching/hierarchy | Decompose intersection or corridor decision into branches | Scales high-dimensional discrete timing | Requires consistency across branches and levels | [S083](<Hierarchical_PredictableCyclePlanning_2025.md>), [S086](<HumanCentric_Equity_MARL_2026.md>) |
| Continuous timing | Actor outputs green duration/split | Fine timing resolution | Feasibility, simplex, intergreen, and clipping problems | [S041](<Deep Deterministic Policy Gradient for Traffic Signal Control of Single.md>), [S162](<Traffic-signal-control-using-a-cooperative-EWMA-based-multi-agent-reinforcement-learning.md>) |
| Shielded/masked action | Unsafe or controller-invalid actions are removed | Enforces signal logic independent of learned policy | Shield can be conservative; learned safety model may be misspecified | [S029](<ConstrainedMARL_TSC_2025.md>), [S068](<ExplainableRL_ATSC_2026.md>), [S148](<SafeLight_AAAI2023.md>) |

### 2.4 Reward-function mapping

| Reward family | Common form | Strength | Weakness in dense mixed traffic |
|---|---|---|---|
| Queue/wait/delay | (-Q), (-W), or change in cumulative delay | Directly interpretable and dense | Saturates in gridlock; mean values hide class/group tails |
| Throughput | Departures or completed trips | Aligns network productivity | Sparse/short-sighted; can starve low-volume movements |
| Pressure | Negative upstream–downstream imbalance | Scalable coordination and theoretical grounding | Lane-count pressure ignores vehicle footprint, lateral access, and finite usable width |
| Speed/stops | Mean speed, stop count, emergency braking | Captures stop-and-go and comfort | Can reward fast dominant streams while delaying vulnerable users |
| Emissions/energy | Modeled CO2/fuel/energy | Adds environmental objective | Simulator-emission model error; may trade against travel time [S053](<DRL_TSC_optimizedCO2_2023.md>) |
| Safety/conflict | TTC, conflicts, collisions, invalid phase penalty | Moves beyond efficiency | Surrogate fidelity and rare-event sparsity; safety should not rely only on reward |
| Fairness/person delay | Group wait variance, person pressure, delayed persons | Represents occupancy and distributional impacts | Requires occupancy/group sensing; scalar weights do not guarantee service bounds |
| Priority | Bus/emergency/pedestrian service | Supports policy goals and vulnerable users | Can displace delay to side streets; needs explicit service and recovery constraints |
| Composite reward | Weighted sum of several metrics | Simple to optimize | Weight sensitivity and Goodhart effects; stronger agents may exploit proxies [S077](<GoodhartLaw_in_RL_ICLR2024.md>), [S129](<Pan2022_RewardMisspecification.md>) |

### 2.5 Simulation platforms and physical assumptions

SUMO is the dominant microscopic platform in the corpus; CityFlow is frequently used for high-throughput, large-network MARL; VISSIM appears in more controller- and calibration-oriented case studies; and custom simulators, cellular automata, Unity, CARLA, MATLAB/RoadRunner, and Flow support narrower experiments. LibSignal demonstrates that results are sensitive to simulator implementation even under nominally aligned tasks [S105](<LibSignal_MachineLearning2024.md>).

| Platform class | Main use in corpus | Strength | Limitation for Hanoi mixed traffic |
|---|---|---|---|
| SUMO | Microscopic TSC, pedestrians, emissions, network control | Open, TraCI integration, many RL environments | Default studies generally use lane-centered traffic; sub-lane behavior must be explicitly enabled and calibrated |
| CityFlow | Fast large-scale MARL and common TSC datasets | High simulation throughput and scalability | Standard tasks emphasize lane counts and simplified lateral dynamics |
| VISSIM | Realistic corridor/controller configurations and calibration | Detailed commercial traffic modeling and signal logic | Reproducibility/licensing; sub-lane motorcycle behavior still requires local calibration |
| Custom/cellular automata | Early Q-learning and tailored theoretical experiments | Full control over rules and computational simplicity | Weak external validity and oversimplified vehicle dynamics |
| Unity/CARLA/RoadRunner | Visualization, driving behavior, safety, local prototypes | Rich geometry and perception/vehicle interaction | High computational cost; not a standard scalable TSC benchmark |
| Flow/SUMO vehicle-control stack | Mixed-autonomy and eco-driving | Integrates RL with vehicle dynamics | Controls vehicles more often than traffic signals; mixed autonomy is not multimodal mixed traffic |

For Phase 4, SUMO is a practical starting point because its current sub-lane model supports configurable lateral resolution, multiple two-wheelers in parallel, vehicle occupancy of multiple lateral stripes, virtual-lane formation, continuous lateral motion, lateral gaps, and class-specific lateral behavior. The resolution should divide the physical lane width evenly and be no wider than the narrowest simulated road user; finer resolution increases computation. These capabilities are documented in the [official SUMO sub-lane model documentation](https://sumo.dlr.de/docs/Simulation/SublaneModel.html). This technical capability does not eliminate the need to calibrate Hanoi-specific lateral behavior.

---

## 3. Critical Comparative Evaluation: Advantages, Limitations, and Scalability

### 3.1 Comparative assessment by algorithmic family

| Family | Convergence/sample efficiency | Stability under stochastic traffic | Cross-intersection generalization | Network scalability | Overall assessment for Hanoi |
|---|---|---|---|---|---|
| Tabular Q-learning | Good only for very small discretized states | Stable if stationarity and state discretization hold | Poor; state/action tables are site-specific | Poor beyond small networks | Valuable interpretable baseline, not the primary controller |
| DQN/Double/Dueling/PER | Better reuse through replay; variants reduce value bias | Sensitive to reward scale, stale replay, partial observation, and nonstationarity | Moderate only with invariant/parameter-shared representations | Moderate; independent agents scale but coordinate weakly | Suitable baseline and local actor when actions are discrete |
| PPO/A2C/MAPPO | PPO is comparatively stable but sample intensive | Better policy stability than naive DQN; still sensitive to demand and observation shifts | Moderate; improves with parameter sharing/meta-training | High under CTDE with local execution, until critic/message size dominates | Strong primary choice for constrained, hybrid sub-lane control |
| DDPG/TD3/SAC | Handles continuous durations directly | Exploration and Q-estimation can be unstable; SAC is more robust but compute-heavy | Usually site/action-range specific | Moderate with CTDE; joint continuous actions grow rapidly | Use only if timing is parameterized into a guaranteed feasible domain |
| Pressure-guided RL | Often fast convergence due to compact state and dense reward | Strong under standard flow assumptions; finite-capacity spillback needs extensions | Good across flows/topologies when movement definitions remain consistent | Very high; supports decentralized coordination | Best traffic-theory baseline, but must be reformulated at sub-lane level |
| FRAP/phase competition | High sample efficiency from symmetry and conflict priors | Stable for familiar phase/movement patterns | Good across symmetric/topologically related intersections | High with shared policy | Useful movement encoder; fixed lane-to-movement mapping is the key limitation |
| Graph/attention MARL | More data/compute than local policies | Can stabilize coordination; message and edge errors create correlated failures | Strong topology transfer in-distribution | High with sparse neighborhoods; expensive with deep/global attention | Recommended for inter-intersection coordination, not for raw cell-level global graphs |
| Hypergraph/hierarchical MARL | Slower and more complex training | Better under network irregularity/incidents in some studies | Moderate–strong if hierarchy/regions match target structure | Better than centralized joint control; region selection remains difficult | Use event-triggered regions rather than a permanently centralized hierarchy |
| Meta/transfer/universal RL | Fast target adaptation after costly source training | Depends on source diversity and task similarity | Strong for demand/topology shifts; unproven for behavioral-physics shifts | High once trained | Helpful after a calibrated Hanoi benchmark exists; not a substitute for local modeling |
| Offline/sequence/model-based RL | High reuse of logs; avoids unsafe online exploration | Vulnerable to dataset support, behavior-policy mixtures, and model rollout error | Moderate with adapters and diverse logs | High at inference; offline multi-agent credit remains difficult | Recommended pretraining path, with conservative support checks and a safety shield |
| Safe/constrained/residual RL | Additional learning or optimization cost | Reduces invalid actions and risk if constraints/models are correct | Constraints may transfer better than rewards | Scales if shields are local; global risk constraints are harder | Mandatory for any deployment-oriented Hanoi framework |
| LLM-based control | Expensive and slow training/inference relative to compact RL | Nondeterministic, difficult to certify, vulnerable to prompt/context variation | Potential semantic generalization | Poor for real-time city-scale fast loops | Restrict to offline strategy discovery, explanation, and operator support |

### 3.2 Isolated-intersection versus network control

Single-intersection experiments provide controlled ablations but remove the primary network failure mode: downstream spillback. Many DQN/PPO studies report large improvements over fixed timing at one intersection [S012](<An-adaptive-traffic-signal-control-scheme-with-Proximal-Policy-Optimization-based-on-deep.md>), [S055](<Dueling Double Deep Q-Network for Adaptive Traffic Signal Control with Low Exhaust Emissions in A Single Intersection.md>), [S163](<Traffic-Signal-Control-with-Deep-Q-Learning-Network-DQN-Algorithm-at-Isolated-Intersection.md>). Such results cannot establish city-scale benefit because an isolated agent is not penalized for sending vehicles into a blocked downstream link.

At network scale, three architectures recur:

- **Independent local control:** computationally scalable and robust to a central-server failure, but each agent treats neighboring policy changes as environmental nonstationarity.
- **CTDE/neighbor communication:** improves observability and coordination, but training complexity, message dependence, and credit assignment increase.
- **Regional/hierarchical control:** limits joint-action dimensionality and can adapt better under incidents, but region definition and multi-timescale learning are difficult.

Dependency analysis provides the key qualification: independent control may be nearly sufficient when intersections are weakly coupled, but it loses equivalence when spillback couples their transitions [S046](<DependencyDynamics_MARL_2025.md>). T-REX similarly finds that local pressure/value methods can degrade sharply under incident-driven distribution shift, while hierarchical methods are more stable at the cost of slower convergence and higher complexity [S147](<Robustness_RL_TSC_under_Incidents_2025.md>). Thus, coordination should be **conditional on dynamic dependency**, not uniformly maximized.

### 3.3 State representation versus network complexity

LIT, Efficient Pressure, FRAP, and AttentionLight collectively show that concise traffic-aware representations can outperform high-dimensional generic neural states [S061](<EfficientPressure_2021.md>), [S102](<Learning Phase Competition for Traffic Signal Control.md>), [S107](<LIT_DiagnosingRL_for_TSC_2019.md>), [S137](<QueueLength_Attention_TSC.md>). This has two implications:

1. a larger CNN/Transformer cannot recover information that lane aggregation has already destroyed;
2. a sufficiently structured sub-lane representation may reduce, rather than increase, the policy complexity needed for Hanoi.

Grid states retain longitudinal order but most use one occupancy value per lane–cell. Graph states represent interactions between intersections but omit within-approach lateral geometry. The appropriate decomposition is therefore **local dense sub-lane encoding plus sparse network graph encoding**, rather than one city-wide cell graph.

### 3.4 Reward design and high-density failure

Queue and waiting rewards are dense under normal demand but can become weakly informative when every approach is saturated. Throughput becomes sparse in gridlock. Conventional pressure remains useful, but lane-level downstream counts do not represent whether the remaining road width contains a contiguous gap usable by a car. A road can have free sub-lane area that is fragmented into isolated one-sub-lane gaps, accessible to motorcycles but not a two-sub-lane car. Conversely, motorcycles can occupy lateral pockets around cars and cause a movement-specific blockage that aggregate density does not reveal.

Weighted-sum rewards add further risk. Multimodal reward experiments show substantial sensitivity to modal weights [S013](<AssessmentRewardFunctions_MultiModal_2020.md>), and safety/efficiency/decarbonization objectives exhibit measurable trade-offs [S126](<MultiObj_DRL_safety_decarbonization_2024.md>). General reward-misspecification studies show that a more capable agent may optimize an imperfect proxy more aggressively while true performance falls [S077](<GoodhartLaw_in_RL_ICLR2024.md>), [S129](<Pan2022_RewardMisspecification.md>). Safety, maximum red, pedestrian clearance, and minimum service should consequently be modeled as constraints or hard logic, not merely negative reward weights.

### 3.5 Sim-to-real and sensing bottlenecks

The principal deployment gaps are not only algorithmic. The Real Deal identifies detection uncertainty, communication reliability, compliance/interpretability, and heterogeneous users as interacting system barriers [S155](<TheRealDeal_review_2022.md>). Partial-detection DQN and CVLight make progress under low probe penetration [S036](<CVLight_TRC2022.md>), [S044](<Deep-Reinforcement-Q-Learning-for-Intelligent-Traffic-Signal-Control-with-Partial-Detection.md>), but typically model missing vehicles more cleanly than camera occlusion in dense motorcycle queues. In Hanoi, missingness is likely to be structured: large vehicles hide motorcycles, occlusion increases with density, and classification errors are correlated with lateral position and weather.

Offline RL reduces direct exploration risk but does not remove distributional risk. Historical fixed/actuated policies may never demonstrate recovery actions after severe spillback, and an offline policy cannot reliably extrapolate beyond its action–state support [S073](<FullyDataDriven_OfflineRL_2023.md>), [S128](<OffLight_2024.md>). The appropriate deployment path is calibrated simulation, conservative offline pretraining, shadow evaluation, software-/hardware-in-the-loop validation, and only then a bounded pilot with deterministic fallback.

### 3.6 Summary of strengths and bottlenecks

The corpus supports the following comparative conclusions:

- **Best efficiency/scalability prior:** movement pressure and phase competition.
- **Best network architecture:** sparse graph/CTDE with decentralized actors, not fully centralized joint action.
- **Best deployment-compatible action:** cyclic or phase-duration hierarchy with hard action masking.
- **Best sample-risk strategy:** demonstration/offline pretraining plus limited shielded adaptation.
- **Most underdeveloped component:** physically meaningful state and discharge modeling for non-lane-bound mixed traffic.
- **Most serious evaluation weakness:** “real-world map/data” is repeatedly treated as equivalent to real-world control.

---

## 4. Synthesis of Open Research Gaps

### Gap 1: “Mixed traffic” is usually mixed autonomy, not unstructured multimodality

The dominant mixed-traffic definition in the corpus combines connected/non-connected or human-driven/robot vehicles [S064](<ENHANC~2.md>), [S081](<Heterogeneous_Mixed_Traffic_Control_and_Coordinati.md>), [S099](<LargeScale_MixedTraffic_MARL_2025.md>), [S127](<NeighborAware_MixedTraffic_2024.md>). Several multimodal studies add pedestrians, cyclists, buses, or vehicle classes [S050](<DRL_cyclists_waitingtime_2023.md>), [S086](<HumanCentric_Equity_MARL_2026.md>), [S096](<JointPedestrianVehicle_RL_2025.md>), but they generally preserve lane-aligned vehicle movement.

**Failed assumption:** a lane contains an ordered longitudinal queue with a reasonably stable service rate.

**Open question:** how should state, capacity, and pressure be defined when multiple motorcycles travel abreast, filter past stopped cars, occupy turning pockets dynamically, and form virtual lanes whose number changes with vehicle mix?

### Gap 2: Lane-count state is not a sufficient statistic for sub-lane access

Pressure and queue methods use lane counts, queue meters, or movement aggregates [S061](<EfficientPressure_2021.md>), [S076](<GeneralizedPhasePressure_2025.md>), [S118](<MPLight_ThousandLights_AAAI2020.md>), [S135](<PressLight_KDD2019.md>). These states cannot distinguish two configurations with the same total occupancy but different lateral arrangements. One arrangement may contain two contiguous empty stripes that admit a car; another may contain two separated one-stripe gaps that only motorcycles can use.

**Failed assumption:** equal aggregate occupancy implies equal service accessibility and discharge capacity.

**Open question:** can a sub-lane tensor or a compact learned sufficient statistic capture vehicle footprint, gap contiguity, movement compatibility, and stop-line composition without creating an intractable state space?

### Gap 3: Saturation-flow and clearance-time models ignore green-age and class composition

Dynamic timing papers select phase and duration adaptively [S037](<CycleControl_VaryingInterventionFrequencies_2024.md>), [S057](<DynamicLight_TwoStage_2022.md>), [S058](<DynLight_2022.md>), but generally treat observed queue as the main service predictor. In a compact motorcycle queue, several motorcycles may discharge in parallel and produce an early-green pulse; after the front cluster clears, the flow can transition to a different mixed-class saturation regime. Cars need contiguous width and may be temporarily trapped behind or between motorcycle streams.

**Failed assumption:** a phase has a stationary or composition-independent discharge rate during green.

**Open question:** should green duration be conditioned on an estimated service curve (mu_m(	au_g,z_t)), where (	au_g) is elapsed green and (z_t) describes stop-line class/lateral composition?

### Gap 4: Detector missingness is structured by lateral geometry

Partial-observation studies examine probe penetration, recurrent memory, or observation adapters [S036](<CVLight_TRC2022.md>), [S044](<Deep-Reinforcement-Q-Learning-for-Intelligent-Traffic-Signal-Control-with-Partial-Detection.md>), [S133](<PlanningObservationMismatch_WorldModels_2025.md>), [S160](<Traffic Signal Control with Deep Reinforcement learning.md>). They rarely model the fact that motorcycles behind a bus or beside a car are more likely to be missed, and that occlusion increases precisely in the most congested states.

**Failed assumption:** undetected vehicles are missing at random or can be represented solely by a lower connected-vehicle penetration rate.

**Open question:** can a confidence-aware temporal belief model remain calibrated under density-, class-, camera-, and weather-dependent occlusion, and can the controller enter a safe degraded mode when uncertainty is excessive?

### Gap 5: Existing rewards do not identify lateral blockage or deadlock

Queue, delay, throughput, and pressure can all become uninformative in severe gridlock. PDLight accounts for downstream remaining capacity [S130](<PDLight_2020.md>), and dependency analysis addresses spillback [S046](<DependencyDynamics_MARL_2025.md>), but neither explicitly measures lateral fragmentation or a green movement that cannot discharge because usable sub-lane paths are blocked.

**Failed assumption:** downstream free area and movement service are captured by lane-level storage/count.

**Open question:** how can reward terms distinguish (i) high demand that is discharging normally, (ii) fragmented free width that excludes cars, (iii) cross-movement lateral interference, and (iv) true zero-discharge deadlock despite green and downstream space?

### Gap 6: Fairness across vehicle types and persons lacks service guarantees

Fair TSC, HumanLight, human-centric action branching, and transit priority improve distributional or person-level objectives [S069](<Fair_TSC_DRL_2021.md>), [S086](<HumanCentric_Equity_MARL_2026.md>), [S087](<HumanLight_2023.md>), [S166](<TransitSignalPriority_MARL_2024.md>). Nevertheless, weighted average delay can favor the numerous, fast-discharging motorcycles, while an aggressive car-delay term can over-allocate width/time to cars. A single scalar weight cannot guarantee service for either group.

**Failed assumption:** average vehicle or person delay adequately protects all classes and movements.

**Open question:** what combination of person-delay objective, class-specific tail waiting, maximum-red constraints, and service debt produces an equitable controller without destroying network throughput?

### Gap 7: Coordination graphs represent roads, not dynamic spillback influence

Graph/hypergraph models learn spatial relationships [S024](<CoLight Learning Network-level Cooperation for Traffic Signal Control.md>), [S049](<DHLight_2024.md>), [S088](<Hypergraphs_MARL_TSC_2024.md>), but road adjacency is usually static. Under Hanoi conditions, influence depends on usable downstream width, blockage location, class composition, turning behavior, bus stopping, and queue propagation.

**Failed assumption:** fixed topological neighbors are always the relevant coordination partners.

**Open question:** can directed edges be activated by predicted spillback and travel-time dependency, allowing local control in weakly coupled periods and regional MARL only when coordination is necessary?

### Gap 8: Generalization tests omit behavioral-physics and sensor shifts

MetaLight, GeneraLight, IG-RL, CROSS, HeteroLight, and X-Light address demand, topology, or city-level transfer [S035](<CROSS_MoE_generalizable_2026.md>), [S075](<GeneraLight_CIKM2020.md>), [S082](<HeteroLight_IROS2024.md>), [S090](<IG-RL_TITS2022.md>), [S115](<MetaLight_AAAI2020.md>), [S171](<X-Light_IJCAI2024.md>). Yet the simulator's behavioral law, vehicle–lane semantics, and sensing pipeline usually remain fixed.

**Failed assumption:** transfer across maps or O-D patterns is equivalent to transfer across traffic cultures and sensing systems.

**Open question:** how does a policy generalize across the cross-product of topology, demand, motorcycle proportion, lateral aggressiveness, compliance, rain/incidents, and camera configuration?

### Gap 9: Safety modules do not yet cover sub-lane conflict-zone occupancy

SafeLight, constrained MARL, and action masks improve compliance [S029](<ConstrainedMARL_TSC_2025.md>), [S068](<ExplainableRL_ATSC_2026.md>), [S148](<SafeLight_AAAI2023.md>). Pedestrian uncertainty and dilemma-zone studies show that unexpected occupancy and heterogeneous stop/go behavior matter [S131](<PedestrianUncertainty_SignalFree_2025.md>), [S132](<PersonalizedDilemmaZones_2024.md>).

**Failed assumption:** fixed yellow/all-red timing and phase-conflict tables are sufficient when motorcycles encroach beyond the stop line or remain dispersed in the conflict zone.

**Open question:** can clearance time and feasible transitions be made uncertainty-aware while retaining a deterministic regulatory safety layer?

### Gap 10: No reproducible Hanoi sub-lane benchmark and deployment chain exists

RESCO and LibSignal provide standardization lessons [S105](<LibSignal_MachineLearning2024.md>), [S143](<RESCO_benchmark_NeurIPS2021.md>); D2TSC, OffLight, TinyLight, GuideLight, and LemgoRL address separate data/deployment constraints [S073](<FullyDataDriven_OfflineRL_2023.md>), [S080](<GuideLight_IndustrialSolution_2024.md>), [S128](<OffLight_2024.md>), [S156](<TinyLight_onDevices_IJCAI2022.md>), [S157](<TowardsRealWorldDeployment_2021.md>). The supplied Hanoi study remains a homogeneous simulation prototype [S047](<Design_of_Deep_Reinforcement_Learning_Approach_for.md>).

**Open question:** what dataset, calibration targets, held-out domains, behavior-policy logs, safety cases, and software-/hardware-in-the-loop interfaces are necessary for a credible Hanoi benchmark?

---

## 5. Proposed RL Framework for Hanoi Mixed Traffic via Sub-Lane Modeling

### 5.1 Design objective and notation

The proposed framework is **SL-STG-MAPPO**: Sub-Lane Spatial-Temporal Graph Multi-Agent Proximal Policy Optimization. It combines a physically explicit local representation with sparse graph coordination and constrained execution.

For intersection (i):

- (mathcal E_i^{in}) and (mathcal E_i^{out}) are its incoming and outgoing approaches;
- (mathcal M_i) is the set of legal turning movements;
- (mathcal P_i) is the library of conflict-free phases;
- (p_t^i) and (	au_t^i) are current phase and elapsed green;
- (cin{mathrm{MC},mathrm{PC},mathrm{bus},ldots}) is vehicle class;
- (b_c) is lateral footprint in elementary sub-lanes, with

\[
b_{\mathrm{MC}}=1,\qquad b_{\mathrm{PC}}=2.
\]

Buses/trucks may be assigned (b_c>2) as an extension, but the required core comparison is one versus two. Signals continue to serve **movements**, not individual sub-lanes. The sub-lane model changes how demand, accessibility, clearance, and downstream supply are estimated.

### 5.2 Sub-lane geometry and simulation dynamics

#### Lateral discretization

For a physical road section or lane group (e) with usable width (W_e), choose an elementary lateral width (w_s) representing one motorcycle occupancy unit including effective lateral clearance:

\[
K_e=\left\lfloor\frac{W_e}{w_s}\right\rfloor
\]

sub-lanes. (w_s) must be calibrated; it should not be interpreted as motorcycle body width alone. A passenger car occupies two contiguous indices ((k,k+1)). A motorcycle occupies one. Longitudinally, divide the detector/control zone of length (L_e) into (J_e=\lceil L_e/\Delta x\rceil) cells. Vehicle (n), of length (l_n), occupies (lceil l_n/\Delta x\rceil) longitudinal cells and (b_{c_n}) adjacent sub-lanes.

The simulator maintains a vehicle-ID ownership mask so that a two-sub-lane car is counted once as a vehicle/person carrier even though it occupies two lateral cells. This avoids the common error of treating rasterized occupied cells as independent vehicles.

The proposed representation is compatible with a continuous-position microscopic simulator: positions and lateral movements remain continuous, while the controller observes a rasterized sub-lane tensor. In SUMO, the lateral-resolution model can implement multi-stripe occupancy and continuous lateral motion; the one-/two-sub-lane rule should be enforced through calibrated effective widths and verified from trajectory output, not assumed from a nominal vehicle label.

#### Class- and green-age-dependent discharge

Let (z_{i,m,t}) summarize the stop-line composition for movement (m): motorcycle fraction in the front region, occupied width, lateral compactness, vehicle lengths, and queue depth. The service rate should depend on elapsed green (	au):

\[
\mu_{i,m}(\tau,z)
=\mu^{\mathrm{base}}_{i,m}(z)\left(1-e^{-\tau/\kappa_s}\right)
+\mu^{\mathrm{burst}}_{i,m}(z)e^{-\tau/\kappa_b}.
\]

The first term represents conventional start-up followed by a saturation regime; the second represents a compact motorcycle front-row discharge pulse that decays as the initial cluster clears. This is a model family to estimate, not a universal physical law. A piecewise or nonparametric monotone model may be used if it fits observed discharge profiles better.

Expected clearance time is

\[
T^{\mathrm{clr}}_{i,m,t}
=\inf\left\{T\ge 0:\int_0^T \mu_{i,m}(\tau,z_{i,m,t})\,d\tau
\ge D^{\mathrm{svc}}_{i,m,t}\right\},
\]

where (D^{\mathrm{svc}}) is service-normalized upstream demand. The controller uses (T^{\mathrm{clr}}) as a feature and duration prior; it does not blindly set green equal to this prediction.

#### Calibration requirements

The sub-lane simulator should be calibrated against local video/trajectory data using separate training and validation periods. Calibration targets must include:

- class-specific longitudinal and lateral speed distributions;
- lateral position and virtual-lane count across density levels;
- lateral gaps, filtering/overtaking rate, and stop-line encroachment;
- queue width and shape, not only queue length;
- class/movement-specific discharge curves as a function of green age;
- start-up lost time, headway, turning gap acceptance, and downstream blocking;
- pedestrian interaction and conflict-surrogate distributions where relevant.

Matching aggregate flow alone is insufficient. The IDM review documents why deterministic, homogeneous car-following assumptions are inadequate for heterogeneous traffic [S089](<IDM_25years_review_2025.md>), and the cyclist study illustrates the external-validity problem when realistic counts are combined with compliant/default microscopic behavior [S050](<DRL_cyclists_waitingtime_2023.md>).

### 5.3 Sub-lane state representation

#### Local spatial tensor

For each incoming/outgoing approach (e), define

\[
X_{e,t}\in\mathbb R^{J_e\times K_e\times F}.
\]

At longitudinal cell (j), sub-lane (k), the feature vector is

\[
X_{e,t}[j,k,:]=
\left[
O^{\mathrm{MC}},
O^{\mathrm{PC}},
O^{\mathrm{other}},
\bar v,
\bar w,
\pi^{L},
\pi^{T},
\pi^{R},
u,
a
\right]_{j,k,t},
\]

where:

- \(O^c\in[0,1]\) is class-specific occupied fraction;
- \(\bar v\) is normalized longitudinal speed;
- \(\bar w\) is normalized accumulated waiting/service debt;
- \(\pi^L,\pi^T,\pi^R\) are probabilities of left/through/right intention, not necessarily hard lane labels;
- \(u\) is sensing uncertainty or inverse confidence;
- \(a\) is observation age.

Optional channels include lateral speed, vehicle length/occupancy, pedestrian conflict-zone occupancy, connected-vehicle flag, bus/emergency indicator, and a vehicle-ID boundary mask. Different approach widths and lengths are padded with explicit validity masks so the network never treats padded cells as empty roadway.

#### Sub-lane density and speed profiles

The lateral occupancy profile is

\[
\rho_{e,k,t}=\frac{1}{J_e}\sum_{j=1}^{J_e}O_{e,j,k,t},
\]

and the occupancy-weighted speed profile is

\[
v_{e,k,t}=\frac{\sum_j O_{e,j,k,t}\,v_{e,j,k,t}}
{\sum_j O_{e,j,k,t}+\varepsilon}.
\]

These profiles explicitly distinguish a queue concentrated on one road side from one spread across all available width. They also reveal asymmetric motorcycle filtering and the formation/dissolution of virtual lanes.

#### Contiguous-width accessibility

Let (F_{e,j,k,t}=1-O_{e,j,k,t}) denote free sub-lane fraction. The normalized number of feasible contiguous placements for a class requiring (b) sub-lanes is

\[
A^{(b)}_{e,j,t}
=\frac{1}{K_e-b+1}
\sum_{k=1}^{K_e-b+1}
\prod_{h=0}^{b-1}F_{e,j,k+h,t}.
\]

For motorcycles, (A^{(1)}) measures single-stripe accessibility. For cars, (A^{(2)}) measures two-stripe contiguous accessibility. This is the critical information missing from lane-level density: two cells of free space need not constitute a car-accessible gap.

#### Movement demand and sub-lane service pressure

Let (p_{n,m,t}) be the estimated probability that vehicle (n) uses movement (m). Define footprint-weighted upstream service demand

\[
D^{\mathrm{svc}}_{i,m,t}
=\sum_{n\in\mathcal V_i^{up}}
p_{n,m,t}\,b_{c_n}\,\ell_{c_n}\,\omega(x_n),
\]

where (ell_{c_n}) is normalized longitudinal footprint and (omega(x_n)) gives greater control relevance to vehicles inside the detection horizon without ignoring upstream arrivals.

Define expected accessible downstream capacity

\[
C^{\mathrm{acc}}_{i,m,t}
=\sum_{j\in\mathcal Z^{down}_{i,m}}
\left[
\pi^{\mathrm{MC}}_{i,m,t}A^{(1)}_{j,t}
+\left(1-\pi^{\mathrm{MC}}_{i,m,t}\right)A^{(2)}_{j,t}
\right],
\]

with additional terms for buses/trucks if modeled. After normalization to ([0,1]), downstream load is (L^{down}=1-\widetilde C^{acc}). A finite-capacity sub-lane pressure is then

\[
P^{\mathrm{SL}}_{i,m,t}
=\widetilde D^{\mathrm{svc}}_{i,m,t}
-\gamma\,L^{down}_{i,m,t}.
\]

Phase pressure is (P^{\mathrm{SL}}_{i,p,t}=\sum_{m\in p}P^{\mathrm{SL}}_{i,m,t}). In homogeneous lane traffic, equal vehicle footprints, deterministic movements, and non-fragmented free width reduce this construction toward a conventional movement-pressure representation. That reduction should be tested analytically and empirically; full max-pressure stability must not be claimed without proving the required conditions.

#### Temporal belief state

Dense motorcycle traffic creates structured occlusion. Let (q_t) contain cell-level confidence, missingness, and sensor age. A temporal encoder estimates a belief representation:

\[
b^i_t=f_{\theta_B}
\left(X^i_{t-H:t},q^i_{t-H:t},a^i_{t-H:t-1},p^i_{t-H:t}\right).
\]

The encoder should output both latent mean and uncertainty. Training targets may include masked-cell reconstruction, next-state prediction, class-count calibration, and downstream-flow prediction. Random dropout is inadequate; masking should reproduce bus/car occlusion, density effects, camera blind zones, rain degradation, and delayed detector messages.

The complete local observation is

\[
o^i_t=\left{
b^i_t,
p^i_t,\tau^i_t,
\mathbf d^{\mathrm{service}}_i,
\mathbf P^{\mathrm{SL}}_i,
\mathbf T^{\mathrm{clr}}_i,
\mathbf u_i
\right},
\]

where (mathbf d^{service}) contains time since each movement/group was last served and (mathbf u_i) summarizes uncertainty.

### 5.4 Sub-lane-informed action and phase control

#### Hierarchical, controller-compatible action

The policy must not assign green to individual sub-lanes because road users do not remain bound to them and signal heads govern legal movements. Sub-lanes inform **when and how long** a movement phase should be served.

Use a two-branch action at local decision epoch (t):

\[
a^i_t=(p^i_{t+1},d^i_{t+1}),
\]

where

\[
p^i_{t+1}\in\mathcal P_i^{safe}(p^i_t,s_t),
\qquad
d^i_{t+1}\in
\{d_{min},d_{min}+\Delta d,\ldots,d_{max}\}.
\]

The phase branch uses masked categorical probabilities. The duration branch is conditioned on the selected phase and on (T^{clr}_{i,m,t}), front-row class composition, accessible downstream capacity, pedestrian clearance, and service debt. A lower-frequency regional branch may select corridor offset or a regional pressure target once per cycle; it should not make second-by-second color decisions.

This design combines the flexibility of DynamicLight with the predictable phase logic of DynLight-C, CycleControl, and GuideLight [S037](<CycleControl_VaryingInterventionFrequencies_2024.md>), [S057](<DynamicLight_TwoStage_2022.md>), [S058](<DynLight_2022.md>), [S080](<GuideLight_IndustrialSolution_2024.md>).

#### Green-duration logic for heterogeneous discharge

For a motorcycle-heavy front queue, the controller may select a shorter initial service interval and re-evaluate after the burst rather than assume a constant saturation flow. For a car-heavy or later-green queue, longer extensions may be required to exploit stable discharge. A duration prior can be formed as

\[
\hat d_{i,p,t}
=\operatorname{clip}
\left(
\max_{m\in p}T^{clr}_{i,m,t}
+t^{ped}_{i,p,t}
+t^{unc}_{i,p,t},
d_{min},d_{max}
\right),
\]

where (t^{unc}) is a conservative uncertainty margin. The RL duration head selects around this prior; it is not forced to use it exactly. This preserves learning while making the effect of sub-lane clearance explicit and auditable.

#### Safety and operational shield

Before execution, a deterministic signal-logic unit enforces:

- legal phase-conflict matrix;
- minimum and maximum green;
- yellow and all-red intervals;
- pedestrian walk and clearance requirements;
- maximum red/service debt limits;
- no release into a downstream region above a hard blockage threshold;
- manual/operator override and a deterministic fallback plan.

An uncertainty-aware risk gate may impose additional conservatism when the conflict zone or stop-line occupancy is uncertain. The learned policy is therefore an optimizer **inside** a certified feasible envelope. This follows the deployment lesson from LemgoRL and action-masking studies [S068](<ExplainableRL_ATSC_2026.md>), [S148](<SafeLight_AAAI2023.md>), [S157](<TowardsRealWorldDeployment_2021.md>).

### 5.5 Reward engineering for dense mixed traffic

The reward should remain informative under saturation and should not use safety as a purely soft preference. Define normalized local components over decision interval ([t,t+\Delta t]).

#### Person throughput and delay

\[
Y^i_t=\sum_{n\in\mathcal V^{out}_i(t,t+\Delta t)}h_n,
\]

where (h_n) is estimated persons carried by road user (n). Person delay is

\[
D^{i,person}_t
=\sum_{n\in\mathcal V_i(t)}h_n
\left(1-\frac{v_n(t)}{v_n^{free}+\varepsilon}\right)\Delta t.
\]

Vehicle throughput and delay remain audit metrics, but person-level terms prevent a full bus and a single-occupant car from being treated as identical when occupancy data are available.

#### Downstream blockage and sub-lane pressure

\[
C^{i,press}_t=\sum_{m\in\mathcal M_i}\left|P^{SL}_{i,m,t}\right|,
\qquad
C^{i,spill}_t=\sum_{m\in\mathcal M_i}
\left[L^{down}_{i,m,t}-\rho_{crit}\right]_+^2.
\]

The first balances movement service demand and supply; the second explicitly penalizes finite-capacity spillback beyond a calibrated threshold.

#### Lateral fragmentation penalty

For cross-section (j), let (N^{free}_{e,j,t}=\sum_kF_{e,j,k,t}), and let (R^{max}_{e,j,t}) be the longest contiguous run of free sub-lanes. Define

\[
\operatorname{Frag}_{e,j,t}=
\begin{cases}
0,&N^{free}=0,\\
1-\dfrac{R^{max}}{N^{free}},&N^{free}>0.
\end{cases}
\]

The fragmentation cost is

\[
C^{i,frag}_t
=\sum_{e,j}
\omega^{PC}_{e,j,t}
\frac{N^{free}_{e,j,t}}{K_e}
\operatorname{Frag}_{e,j,t},
\]

where (omega^{PC}) reflects the local demand for two-sub-lane vehicles. The factor (N^{free}/K) prevents an almost fully occupied section from appearing “fragmented” merely because one small gap exists; full saturation is handled by (C^{spill}) and queue/delay terms. An equivalent implementation can use the gap-accessibility difference (A^{(1)}-A^{(2)}).

#### Front-blocking penalty

For each sub-lane (k), identify the frontmost physical vehicle ID (f(k)). For active phase (p), define demand for served movements trapped behind an unserved front vehicle:

\[
C^{i,front}_t(p)
=\sum_{e,k}
\mathbf 1\!\left[m_{f(k)}\notin p\right]
\sum_{n\in\mathcal B(e,k,f(k))}
\Pr(m_n\in p),
\]

where (mathcal B) is the set of physical vehicles behind (f(k)) sharing at least one required sub-lane. Vehicle-ID deduplication is required because a car spans two sub-lanes. This term detects movement entanglement that aggregate density cannot see.

#### Zero-discharge deadlock penalty

Over a short green window (H_d), movement (m) is considered operationally blocked if it has upstream demand and downstream accessible capacity but discharges substantially less than its calibrated expectation:

\[
C^{i,dead}_t
=\sum_{m\in p_t}
\mathbf 1[D^{svc}_{i,m,t}>d_0]
\mathbf 1[C^{acc}_{i,m,t}>c_0]
\left[\hat Y_{i,m,t:t+H_d}-Y_{i,m,t:t+H_d}\right]_+.
\]

This is preferable to a binary “queue exists” penalty because it distinguishes normal heavy service from a green phase that is failing to discharge.

#### Inter-class waiting inequity

Let groups (g) include at least motorcycles, passenger cars, buses/passengers, pedestrians, and movements. Define

\[
C^{i,fair}_t
=\sum_g\pi_g(\bar W_g-\bar W)^2
+\kappa\sum_g
\left[\operatorname{CVaR}_{\alpha}(W_g)-\tau_g\right]_+.
\]

The variance term discourages systematic disparity; the CVaR term protects severe tail waiting. Hard maximum-red/service constraints remain in the shield and are not replaced by this cost.

#### Composite reward and constraints

The normalized reward is

\[
\begin{aligned}
r^i_t={}&
\lambda_Y\widetilde Y^i_t
-\lambda_D\widetilde D^{i,person}_t
-\lambda_P\widetilde C^{i,press}_t
-\lambda_S\widetilde C^{i,spill}_t\\
&-\lambda_F\widetilde C^{i,frag}_t
-\lambda_B\widetilde C^{i,front}_t
-\lambda_0\widetilde C^{i,dead}_t
-\lambda_W\widetilde C^{i,fair}_t
-\lambda_E\widetilde E^i_t
-\lambda_{sw}I^{switch}_t.
\end{aligned}
\]

All components must be normalized using training-set statistics or physically defined bounds, and a sensitivity/Pareto analysis must be reported. Safety and statutory constraints are represented separately as a constrained Markov game:

\[
\max_{\pi}\;J_R(\pi)
\quad\text{subject to}\quad
J_{C_k}(\pi)\le d_k,
\]

for conflict risk, maximum-red violations, pedestrian-clearance risk, and severe spillback. A Lagrangian MAPPO update may handle operational constraints; deterministic legal timing remains enforced by construction.

To support cooperation without imposing a fully global scalar reward, the training signal can combine local and dynamically weighted neighbor return:

\[
r^{i,team}_t=r^i_t
+\beta\sum_{j\in\mathcal N_i(t)}w_{ij,t}r^j_t,
\]

where (w_{ij,t}) depends on predicted queue propagation and message confidence.

### 5.6 Recommended architecture: SL-STG-MAPPO

```mermaid
flowchart LR
  X["Sub-lane tensors: occupancy, class, speed, intention, wait, uncertainty"] --> C["Local multi-scale sub-lane CNN"]
  C --> T["Temporal belief encoder: GRU/TCN or compact Transformer"]
  T --> M["Movement-level pooling and person-space pressure"]
  M --> G["Dynamic directed graph-attention messages"]
  G --> A["Decentralized actor: masked phase branch + duration branch"]
  G --> V["Regional centralized critic during training"]
  A --> S["Certified signal shield and fallback"]
  S --> E["Sub-lane microscopic simulator / controller interface"]
  E --> X
```

#### Local sub-lane encoder

Use multi-scale convolutions over (J\times K) rather than a fully connected vector. Kernels of lateral width one capture motorcycle channels; width two explicitly capture car-accessible contiguity; longer longitudinal kernels capture queue fronts and platoons. Masked pooling produces one embedding per movement. This architecture preserves the 1-versus-2 footprint relation without constructing a vehicle-level graph over every road user in the city.

#### Temporal belief encoder

A compact GRU/temporal convolution is the primary recommendation because edge inference cost matters. A Transformer is justified only if longer histories improve held-out performance. Auxiliary losses should include masked-cell reconstruction, next-interval discharge, movement-intention prediction, and uncertainty calibration. MTLight supports auxiliary representation learning [S119](<MTLight_2024.md>), while DRQN and STMARL support temporal memory [S152](<STMARL A spatio-temporal multi-agent reinforcement learning approach for cooperative traffic light control.md>), [S160](<Traffic Signal Control with Deep Reinforcement learning.md>).

#### Dynamic spatial graph

Graph nodes may be intersections with internal movement embeddings, or movement nodes grouped by intersection. Directed edge (i\rightarrow j) receives features

\[
e_{ij,t}=
[\hat t_{ij},\;p^{spill}_{ij},\;C^{acc}_{j,t},\;q^{out}_{i,t},\;a^{msg}_{ij},\;u^{msg}_{ij}],
\]

representing predicted travel time, spillback probability, downstream accessible capacity, released flow, message age, and uncertainty. Edges below an influence threshold are pruned. This yields an event-triggered regional graph rather than permanent all-neighbor communication.

#### MAPPO actor–critic

MAPPO is preferred over independent DQN because the environment is a coupled Dec-POMDP and the action is branched. It is preferred over unconstrained DDPG because the phase component is categorical and duration must remain in a discrete feasible library. During centralized training, the critic receives the regional graph state and joint action context. During execution, each actor receives its local belief plus authenticated neighbor messages. Parameter sharing is combined with a site/topology embedding so heterogeneous intersections do not require entirely separate policies.

The phase head uses masked categorical PPO; the duration head uses a conditional categorical distribution over legal bins. If continuous duration is later required, use a bounded Beta/simplex parameterization rather than output clipping.

### 5.7 Training, transfer, and deployment pipeline

1. **Build and calibrate the sub-lane digital twin.** Estimate physical widths, class footprints, lateral parameters, movement intentions, discharge curves, and sensor error from Hanoi data.
2. **Generate behavior-policy-aware offline data.** Store controller plan, action probability where available, detector confidence, weather/event context, and actual outcomes.
3. **Pretrain the local encoder and actor.** Use self-supervised reconstruction/prediction and behavior cloning from fixed/actuated/expert plans, following the data-efficiency motivation of DemoLight and D2TSC [S045](<DemoLight_CIKM2019.md>), [S073](<FullyDataDriven_OfflineRL_2023.md>).
4. **Conservative offline or simulation RL.** Reject unsupported actions and quantify dataset coverage before policy optimization. OffLight is relevant for mixed behavior policies [S128](<OffLight_2024.md>).
5. **Curriculum and domain randomization.** Increase network size, demand, motorcycle share, lateral aggressiveness, sensing error, incidents, and communication faults progressively.
6. **CTDE fine-tuning with constraints.** Train dynamic graph coordination and Lagrange multipliers; retain the deterministic shield throughout training and evaluation.
7. **Cross-domain testing before adaptation.** Evaluate zero-shot on held-out site, behavior, class mix, and sensor pipeline; then report few-shot adapter performance separately.
8. **Shadow and SIL/HIL operation.** The learned policy proposes actions while the production logic remains authoritative; log disagreements, shield intervention, latency, and fallback.
9. **Bounded pilot only after a safety case.** The fallback should be an approved actuated/pressure plan, never “hold the last RL action.”

TinyLight and FitLight show that edge-resource constraints can be met [S071](<FitLight_2025.md>), [S156](<TinyLight_onDevices_IJCAI2022.md>), but computational fit is only one layer of deployment readiness.

### 5.8 Experimental protocol and falsifiable claims

#### Network scales

- **Level I:** one complex three-/four-arm intersection for state, discharge, reward, and shield ablation;
- **Level II:** a 5–10-intersection corridor with short links for dynamic spillback coordination;
- **Level III:** a 20–50-intersection irregular district for scalability, communication failure, and transfer.

#### Baselines

Use the same sub-lane simulator, sensor interface, legal signal logic, seeds, and timing budget for:

- optimized fixed-time/Webster, actuated, SOTL, Max-Pressure, and Max-Queue-Length;
- DQN/Double DQN, FRAP, PressLight/MPLight;
- PPO/MAPPO with lane-aggregate state;
- DynLight-C or CycleControl for dynamic/cyclic timing;
- CoLight/fixed-neighbor GAT and a region/hierarchical controller;
- behavior cloning and one conservative offline-RL baseline.

Comparing the proposed method only against fixed-time would not constitute sufficient evidence.

#### Required ablations

1. vehicle-count pressure vs PCU pressure vs occupied-area pressure vs the full sub-lane service pressure;
2. one aggregate lane per approach vs sub-lane tensor;
3. static service rate vs green-age/class-dependent (mu(\tau,z));
4. no blockage terms vs fragmentation vs front-blocking vs deadlock terms;
5. raw frame vs temporal history vs calibrated uncertainty belief;
6. independent actors vs fixed graph vs dynamic dependency graph;
7. unconstrained reward vs Lagrangian constraints vs deterministic shield;
8. vehicle delay vs person delay vs person delay plus class-tail constraints.

#### Stress-test axes

Hold out entire axes rather than random episodes from the same distribution:

- undersaturated, near-capacity, oversaturated, and directional surges;
- motorcycle proportion and car/bus composition;
- lateral aggressiveness, filtering, stop-line encroachment, and turning compliance;
- structured occlusion, misclassification, delay, and camera failure;
- crashes, lane/width blockage, bus dwell, event demand, rain-related speed change;
- packet loss, communication latency, and isolated intersections;
- unseen topology/site and unseen detector preprocessing.

#### Metrics

- efficiency: person and vehicle delay/travel time, throughput, stops, queue area, spillback duration;
- sub-lane physics: (A^{(1)}), (A^{(2)}), fragmentation, virtual-lane count, discharge curve error, zero-discharge time;
- equity: class/mode/movement P50, P95, maximum wait, CVaR, service debt, disparity ratio;
- safety: TTC, PET, hard braking, conflict-zone exposure, invalid-action proposals, shield interventions;
- robustness: normalized degradation, worst-case/CVaR return, recovery time, constraint violations;
- deployment: P95/P99 inference latency, memory, communication bytes, detector dependency, fallback frequency.

Report paired scenario differences, multiple seeds, confidence intervals, effect sizes, and all failed scenarios. The primary claim is supported only if the sub-lane formulation improves or preserves efficiency across motorcycle-share/behavior shifts while reducing spillback, blockage, and class-tail waiting without increasing safety violations. A larger nominal reward alone is insufficient.

---

## 6. Top 10 Benchmark Papers from the Dataset

These papers are selected for **actionable relevance to the Hanoi sub-lane program**, not merely citation prominence. Together they cover traffic-theory priors, network coordination, dependency, partial sensing, multimodal rewards, offline learning, safety, evaluation realism, deployment, and the existing Hanoi baseline.

| Rank | Paper | Why it is a benchmark for this project | Actionable takeaway for the sub-lane framework | Limitation that the proposed study must address |
|---:|---|---|---|---|
| 1 | [S155 — The Real Deal](<TheRealDeal_review_2022.md>) | Most directly organizes the sim-to-real barriers for RL-TSC | Treat perception, communication, compliance, interpretability, and heterogeneous users as one system; include sensor confidence, fallback, and a certified logic layer | A review rather than a deployed controller; does not provide a motorcycle sub-lane solution |
| 2 | [S135 — PressLight](<PressLight_KDD2019.md>) | Canonical traffic-theory-guided RL formulation | Use pressure as the primary scalable prior and benchmark; derive sub-lane finite-capacity pressure rather than abandoning the theory | Lane/movement queues and conventional service assumptions fail under lateral fragmentation |
| 3 | [S024 — CoLight](<CoLight Learning Network-level Cooperation for Traffic Signal Control.md>) | Canonical graph-attention coordination model | Use sparse learned neighbor influence and parameter sharing for network control | Static road-neighbor communication does not represent dynamic sub-lane spillback or message failure |
| 4 | [S046 — Dependency Dynamics](<DependencyDynamics_MARL_2025.md>) | Provides the clearest mechanistic reason for coordination | Activate regional coordination when spillback creates transition dependency; retain lightweight local control otherwise | Demonstrated on only two intersections and conventional lane queues |
| 5 | [S143 — RESCO](<RESCO_benchmark_NeurIPS2021.md>) | Demonstrates that sensing and non-stylized layouts can reverse algorithm rankings | Build the Hanoi benchmark around common sensors, legal actions, scenarios, and baselines; report robustness rather than a single best score | Existing benchmark tasks do not include motorcycle-dominant sub-lane dynamics |
| 6 | [S013 — Multimodal reward assessment](<AssessmentRewardFunctions_MultiModal_2020.md>) | Systematically compares 30 reward functions in a calibrated multimodal setting | Perform reward sensitivity/Pareto analysis and avoid claiming one weighted sum is universal | Modal weights remain externally chosen; no lateral motorcycle swarm dynamics |
| 7 | [S036 — CVLight](<CVLight_TRC2022.md>) | Strong design for training with richer information and executing under partial observation | Use asymmetric information during training, but expose the deployed actor only to realizable noisy detections | Connected-vehicle penetration is a cleaner missing-data model than structured camera occlusion |
| 8 | [S073 — D2TSC](<FullyDataDriven_OfflineRL_2023.md>) | Most deployment-oriented use of coarse real data and inferred reward | Pretrain from logged data, infer unobserved traffic quantities cautiously, and avoid online trial-and-error | Coarse five-minute/lane-level data cannot capture sub-lane blocking and conflict dynamics without richer perception |
| 9 | [S148 — SafeLight](<SafeLight_AAAI2023.md>) | Establishes safety-enhanced/residual RL as a separate design layer | Combine learned efficiency improvement with domain safety rules and shielded execution | Simulation collision reduction is not a complete safety guarantee; sub-lane conflict-zone occupancy remains untreated |
| 10 | [S047 — Hanoi three-way TWSAC study](<Design_of_Deep_Reinforcement_Learning_Approach_for.md>) | Direct local starting point and evidence of the context gap | Reuse local network/control knowledge and make motorcycles, buses, emergency vehicles, communication, and calibrated behavior explicit | Homogeneous Unity traffic and limited topology; does not yet model Hanoi's mixed-traffic physics |

### Final synthesis

The ten benchmark papers imply a disciplined design sequence:

1. begin with a pressure/phase-competition traffic prior rather than a generic end-to-end network;
2. replace lane aggregates with a calibrated sub-lane state that preserves one-versus-two-stripe accessibility;
3. introduce graph coordination only where spillback creates genuine dependency;
4. train from logged/simulated data under realistic partial observation;
5. separate safety and legal signal logic from the learned optimizer;
6. evaluate with multimodal, distributional, robustness, and deployment metrics in a standardized Hanoi benchmark.

The proposed SL-STG-MAPPO framework is therefore not simply a combination of fashionable components. Each component answers a failure identified in the reviewed evidence: sub-lane tensors repair the state abstraction; green-age service models repair stationary discharge assumptions; finite-capacity pressure repairs downstream supply; blockage/deadlock costs repair saturated reward signals; dynamic graph CTDE repairs spillback coupling; and the shield repairs the gap between optimal simulated action and legally executable signal control.

---

## Evidence Audit and Citation Index

All 171 supplied records—including the 130 direct TSC studies, supporting/adjacent literature, and nine full-text exclusions—are individually classified, summarized, and linked in [SYSTEMATIC_REVIEW_EVIDENCE_MATRIX.md](<SYSTEMATIC_REVIEW_EVIDENCE_MATRIX.md>). This matrix is the review's auditable study-level appendix; the present report provides the cross-study synthesis and the sub-lane framework.
