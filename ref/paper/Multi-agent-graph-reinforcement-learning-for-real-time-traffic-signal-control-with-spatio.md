# Multi-agent graph reinforcement learning for real-time traffic signal control with spatio-temporal awareness 

Tarek Amine Haddad ${ }^{\mathbf{1 , 2}}$. Abdessalam Hattab ${ }^{\mathbf{2}}$

Received: 11 December 2025 / Accepted: 7 June 2026
© The Author(s), under exclusive licence to Springer Science+Business Media, LLC, part of Springer Nature 2026


#### Abstract

This paper presents a decentralized reinforcement learning framework for adaptive traffic signal control that integrates Graph Attention Networks (GAT) to model spatial dependencies in urban traffic networks. In the proposed approach, each intersection is controlled by an independent agent that observes local traffic conditions such as normalized queue lengths, elapsed phase durations, and aggregated neighboring congestion indicators and learns adaptive signal control policies under decentralized execution. Graph-based spatial aggregation enables localized information exchange among neighboring intersections, allowing agents to capture contextual traffic interactions without relying on centralized coordination. The resulting context-aware state representations are combined with temporal policy learning to improve decision quality in dynamically evolving traffic environments. The effectiveness of the proposed method is evaluated through extensive simulations on both synthetic grid networks and a real-world urban scenario from Batna, Algeria. Experimental results demonstrate consistent improvements in key traffic performance metrics, including average queue length, waiting time, throughput, and emissions, when compared to operational and decentralized learning baselines. Furthermore, the framework exhibits stable learning dynamics, faster convergence behavior, and strong scalability across different network topologies. These findings highlight the potential of graph-based decentralized reinforcement learning for efficient and adaptive urban traffic management.


Keywords Traffic signal control • Reinforcement learning • Graph attention networks • Multi-agent systems • Spatiotemporal modeling • Intelligent transportation systems

## 1 Introduction

Traffic congestion remains a critical challenge in modern cities, causing significant delays, increased fuel consumption, and elevated emissions. Traditional fixed-time control systems are inflexible, unable to adapt to dynamic traffic variations or network-wide flow dependencies. In response, research has increasingly applied reinforcement learning

[^0](RL) and deep learning methods to traffic signal control (TSC) [15, 31]. Among these, policy-based and actor-critic RL algorithms like PPO and SAC have shown promise in optimizing intersection-level control policies [51].

Recent developments incorporate Graph Neural Networks (GNN), particularly Graph Attention Networks (GAT), to capture spatial dependencies among intersections [5]. The integration of GAT with PPO enables agents to attend selectively to neighboring traffic features, enhancing coordination in multi-intersection networks [55]. For example, Yang et al., [48] proposed a GAT-DDPG model that reduces travel time across real-world networks. Similarly, Jia et al., [19] applied GNN-based SAC to improve throughput and reduce delays in multi-intersection settings.

Despite these advances, many existing systems suffer from poor scalability, lack of coordination, or reliance on handcrafted state features [16]. Methods like IG-RL provide inductive generalization for massive-scale intersections but still face challenges when transferred across networks [3].

Other recent approaches, such as those using hierarchical MARL or counterfactual actor-critic frameworks, rely on extensive inter-agent communication, which may limit realworld deployment [1, 25, 30, 40].

In the field of intelligent transportation systems, interagent coordination is pivotal for achieving global traffic optimization, particularly in dense urban areas. Traditional fixed-time or actuated controllers are often ineffective in dynamically varying conditions, as they lack adaptability and cooperation mechanisms [41, 44]. Recent developments in decentralized multi-agent reinforcement learning (MARL) allow agents to learn cooperative policies while relying on local observations and partial communications [2, 11, 13]. However, maintaining scalability and low communication cost without sacrificing performance remains challenging [12, 54]. To address this, Graph Neural Networks (GNNs) have been employed to model spatial relationships between intersections, enabling agents to share abstracted neighbor states [37, 49]. Techniques like GAT and messagepassing improve policy learning in dynamic topologies [28, 57]. Additionally, integrating Proximal Policy Optimization (PPO) ensures training stability and robustness across scenarios [36, 50]. These advancements pave the way for realworld deployment of adaptive, decentralized traffic control systems [46, 58].

To address these gaps, we propose a decentralized multiagent approach that combines GAT-encoded embeddings with PPO-based policy learning, where each intersection is managed by an agent that cooperates implicitly through graph-based attention rather than explicit message passing. This architecture balances spatial coordination, scalability, and robustness. Our contributions are:

1. A novel GAT-PPO framework for traffic signal control that learns context-aware, cooperative policies across 12 real urban intersections and synthetic grids.
2. We conduct a comprehensive empirical evaluation against operational and learning-based baselines, demonstrating consistent improvements in key traffic efficiency indicators, including waiting time, queue length, throughput, and emissions.
3. Demonstrated stability, fast convergence, and transferable performance across synthetic and Batna urban scenarios.
4. We provide an analysis of decentralized execution with localized graph-based coordination, clarifying the tradeoffs between independent learning and centralized control in large-scale traffic systems.

The remainder of this paper is structured as follows: Sect. 2 reviews related work in DRL-based TSC, Sect. 3 introduces our problem formulation, Sect. 4 detail the architecture and training process, Sect. 5 describes experiments, Sect. 6 presents results, and Sect. 7 concludes.

## 2 Related works

Traffic signal control (TSC) has been extensively studied, with early approaches based on fixed-time scheduling and actuated controllers [9, 18]. While easy to implement, these rule-based systems lack adaptability in the face of real-time fluctuations and unpredictable traffic flow. To overcome such limitations, Adaptive Traffic Signal Control (ATSC) methods like SCOOT [35] and SCATS [38] introduced centralized and semi-decentralized mechanisms based on traffic sensors, yet their reliance on domain-specific tuning limits scalability.

More recently, Reinforcement Learning (RL) has emerged as a powerful tool for learning traffic policies directly from environment interactions [14]. Pioneering works such as Li et al., [24] and Van der Pol and Oliehoek [41] applied Q-learning and policy gradient methods to isolated intersections, but lacked scalability to larger networks. Deep RL techniques using DQN [32], A2C [36], and PPO [27] have shown promise for multi-intersection control. However, naively applying single-agent RL across intersections leads to poor coordination and suboptimal performance.

Recent advances in multi-agent reinforcement learning (MARL) have also demonstrated strong effectiveness in decentralized low-level control domains such as robotic manipulation [29]. In these settings, multiple agents coordinate continuous control actions under partial observability and dynamic constraints. For instance, decentralized MARL frameworks have been applied to robot manipulators using actor-critic architectures enhanced with structured exploration strategies, such as strong probing noise policies, to improve policy robustness and coordination stability [10]. These approaches enable agents to discover cooperative behaviors through persistent exploration and localized interaction dynamics, leading to improved convergence and adaptability in high-dimensional control spaces. The success of such decentralized MARL paradigms in robotic control highlights the broader applicability of distributed learning and exploration mechanisms, further motivating their use in complex urban traffic signal control systems [4]. Multi-Agent Reinforcement Learning (MARL) has therefore gained traction, enabling decentralized learning and scalability. Methods such as CoLight Wei et al., [45], PressLight Wei et al., [44], and IntelliLight Wei et al., [47] have proposed agents that learn local policies while considering neighbor influence. CoLight, for example, uses GCNs for message passing, whereas PressLight prioritizes phase pressure for minimal delay. However, these models are limited
by shallow communication or heuristic assumptions, which can hinder learning in dense or dynamic traffic scenarios.

To address coordination, some researchers employ communication-based MARL (e.g., DIAL [6], CommNet [39], but this introduces network overhead and latency issues. Graph-based methods, notably GCNs and GATs, have become a focal point for structuring traffic as a graph of intersections. GCN-based MARL like DGN [20] and GATbased systems model spatial relationships efficiently, with GAT allowing dynamic weighting of neighboring information [43, 52]. A recent study proposed a MARL approach for low-level decentralized control of robot manipulators using concurrent learning and strong probing noise policies. The authors employed concurrent learning with strong probing noise policies to improve learning efficiency while ensuring system stability and bounded tracking errors [33].

Hybrid models combining RL with rule-based components have also been explored, such as Max Pressure [42], which uses traffic demand to compute optimal phase transitions without learning, and Independent PPO Zhang et al., [56], which refers to a decentralized reinforcement learning strategy where each traffic signal agent is trained independently using Proximal Policy Optimization (PPO), without policy sharing or inter-agent coordination. Each agent observes only its local state (e.g., queue length, elapsed phase), optimizes its policy based on local rewards, and acts autonomously. Although Independent PPO can stabilize learning in smaller or less congested networks, its lack of explicit coordination often leads to suboptimal global traffic performance in complex urban scenarios. It also generally fails to generalize across different road network layouts due to the absence of shared policy representations or latent features. Devailly et al., [3] introduces Inductive Graph Reinforcement Learning (IG-RL), a scalable method based on GCNs that can be trained on multiple traffic networks and applied directly ("zero-shot") to new, unseen layouts enabling a transferable policy across varied road topologies and traffic distributions, these methods align well with the term Latent-Informed Transfer (LIT), LIT, inspired by the IG-RL framework, refers to an approach that integrates latent variable modeling with inductive GNN-based reinforcement learning to improve policy generalization across varied road networks. LIT extends this foundation by explicitly modeling latent contextual variables (e.g., intersection connectivity patterns, phase timing distribution, traffic demand features), which inform both the state representation and the control policy. Although promising for achieving generalization and stable adaptation, LIT still faces limitations in contextual awareness and real-time coordination. IG-RL has demonstrated the effectiveness of graph-structured policy learning for scalable adaptive traffic signal control. IG-RL leverages graph convolutional architectures to enable decentralized agents to generalize across heterogeneous road networks by learning transferable representations of intersections and their surrounding traffic dynamics. In particular, the inductive design allows policies trained on a subset of networks to be applied to unseen urban layouts without retraining, addressing key challenges related to combinatorial state-action spaces and network scalability.

Inspired by these ideas, the Latent-Informed Transfer (LIT) baseline considered in this study adopts representation-level transfer mechanisms to improve generalization in decentralized traffic signal learning. While both approaches leverage representation learning to improve policy generalization, LIT focuses on transferring latent traffic features across intersections to accelerate convergence in multiagent traffic control tasks. However, unlike IG-RL and LIT approaches that primarily rely on graph convolutional feature propagation or latent transfer strategies, the proposed framework integrates attention-based graph representation learning with policy optimization via PPO. This design enables adaptive importance weighting of neighboring intersections and supports more flexible coordination under dynamic traffic conditions. It typically does not fully incorporate dynamic neighbor states or decentralized message passing, which constrains responsiveness in unseen or irregular urban layouts. This gap motivates our proposed GAT + PPO approach, which embeds spatio-temporal graph attention and decentralized coordination to address such limitations. Recent advances in graph-based learning have demonstrated strong potential for scalable traffic modeling and decentralized coordination in large-scale urban networks. For instance, recent spatio-temporal graph convolutional approaches have been proposed to capture complex spatial and temporal correlations in traffic dynamics and improve predictive performance in signal control and traffic flow estimation tasks. In particular, a spatio-temporal Graph Convolutional Neural Network framework has been developed to support signal timing prediction in large-scale urban environments, highlighting the importance of structured spatial feature learning for network-level traffic management [21]. In parallel, research on iterative learning control (ILC) for networked dynamical systems has provided theoretical insights into decentralized coordination and scalable optimization [7, 8]. These approaches demonstrate how distributed agents can iteratively refine control policies while ensuring computational efficiency and robustness in collaborative tracking scenarios. Such developments emphasize the growing importance of combining learning-based representations with structured networked control principles to enable efficient coordination in complex dynamical systems. Motivated by these trends, the proposed GAT-PPO architecture integrates attention-based graph representation learning
with decentralized reinforcement learning to explicitly address scalability and coordination challenges in adaptive traffic signal control. Unlike prediction-focused graph convolutional models, our approach directly optimizes control policies through interaction with the environment while leveraging attention-weighted spatial aggregation to enhance cooperative decision-making across intersections.

Recent studies also explore hybrid learning strategies, combining imitation learning and reinforcement learning to improve convergence and stability in traffic signal optimization transfer learning [17]. For instance, the MetaLight framework [43, 52] demonstrates effective transfer learning across cities, while curriculum learning approaches enable smoother learning in complex urban scenarios [26, 34]. Moreover, integration with graph neural networks (GNNs) enhances scalability and coordination, as shown in CoLight and GCN-RL models [20, 45]. Realistic traffic simulation environments such as CityFlow [53] and SUMO [23] further enable large-scale experimentation. These trends highlight the importance of both model generalization and urban-scale deployment capabilities. Despite the progress, achieving robust decentralized coordination under dynamic traffic conditions remains an ongoing challenge. Our work addresses this by introducing a context-aware, communication-enabled multi-agent architecture that leverages message passing and local interactions to achieve coordinated control without relying on global synchronization.

In contrast, our approach leverages GAT for dynamic attention across spatial neighbors and PPO for stable policy optimization in a decentralized yet context-aware architecture. We benchmark our system against four state-of-the-art baselines, including Fixed-Time, Max Pressure, LIT, and Independent PPO, and validate it across both synthetic grids and real-world networks.

## 3 Problem formulation

The traffic signal control problem is modeled as a decentralized multi-agent decision-making task, where each intersection in the urban traffic network is controlled by an autonomous learning agent. The goal is to optimize traffic flow and minimize congestion by dynamically adjusting signal phases in real-time based on local and neighboring traffic conditions.

### 3.1 Traffic network representation

To enable decentralized learning and interaction among signalized intersections, the road traffic environment is modeled as a spatio-temporal graph that captures both the physical layout of the network and the dynamic evolution of traffic states over time.

### 3.1.1 Graph-based representation

Although the traffic network topology remains static, node features evolve dynamically over discrete decision intervals $t=1,2, \ldots, T$. At each time step, the graph is updated by replacing node feature vectors with newly observed traffic states. Formally, the time-dependent graph is defined as: $G_{t}$ $=\left(V, E, X_{t}\right)$, where $X_{t}=\left\{x_{i}^{t}\right\}_{\mathrm{i} \in \mathrm{V}}$ represents the set of node feature vectors at time $t$. Each feature vector is constructed from real-time traffic observations including normalized queue lengths, elapsed phase duration, current signal phase indicator, and estimated arrival rates.

The Graph Attention Network (GAT) operates on this evolving feature matrix, enabling spatial aggregation of neighboring information at each decision step. Temporal awareness is therefore achieved through sequential policy learning, where the reinforcement learning agent updates its policy based on the trajectory of graph embeddings $\left\{H_{t}\right\}_{t-1}^{T}$. This formulation allows the model to capture congestion propagation and demand fluctuations over time without modifying the underlying graph connectivity.

We define the traffic network as a directed graph $G=(V$, $E$ ), where:

- $\mathrm{V}=\left\{\mathrm{v}_{1}, \mathrm{v}_{2}, \ldots, \mathrm{v}_{\mathrm{n}}\right\}$ : is the set of nodes, each representing a signalized intersection controlled by an individual agent.
- $\mathrm{E} \subseteq \mathrm{V} \times \mathrm{V}$ : is the set of edges, representing physical road segments (or links) between intersections, along which vehicles can travel.

Each edge $\mathrm{e}_{\mathrm{ij}} \in \mathrm{E}$ implies that vehicles can move from intersection $v_{i}$ to $v_{j}$, and traffic flow can be influenced by the upstream signal at $v_{i}$.

In this work, temporal dependency modeling is implicitly handled through the Markov Decision Process formulation and PPO trajectory updates rather than through explicit recurrent or temporal convolutional modules.

### 3.1.2 Node and edge features

In the graph-based representation of the traffic network, both nodes (intersections) and edges (road segments) are characterized by dynamic features that reflect real-time traffic conditions. These features form the foundation for each agent's state representation and directly influence decision-making.

Node Features Each node in the graph corresponds to a signalized intersection controlled by an agent. The node features capture the internal traffic conditions at that intersection, including.

- Queue Lengths: The number of vehicles waiting on each incoming lane or approach.
- Elapsed Green Time: The time duration for which the current traffic signal phase has been active.
- Current Phase Index: The active traffic light phase, often represented as an integer or one-hot encoded vector.
- Waiting Time: The average or cumulative waiting time of vehicles at the intersection.
- Traffic Flow Rate: The rate at which vehicles are passing through the intersection, providing an estimate of throughput.
- Approach Load: The ratio of arriving vehicles to the intersection capacity, which helps agents detect potential congestion.

These features provide each agent with a localized view of its controlled intersection, enabling responsive and adaptive signal control.

Edge Features Each edge in the graph represents a directed road segment between two intersections and models the interaction between agents. The edge features describe the dynamic state of the connecting roads and include.

- Vehicle Count: The number of vehicles currently traveling along the road segment.
- Traffic Density: The proportion of the road occupied by vehicles, often derived from the vehicle count and road length.
- Travel Time or Speed: The estimated time or average speed required for vehicles to traverse the segment.
- Flow Direction: The permitted movement (e.g., left, through, right) which can influence downstream agent decisions.
- Arrival Rates: The predicted or measured vehicle inflow rate from upstream intersections.

Together, these node and edge features allow the graph model particularly the Graph Attention Network (GAT) to encode both spatial relationships and temporal patterns in the traffic environment, enabling decentralized agents to make coordinated decisions based on local and neighboring conditions, as shown in Fig. 1.

### 3.1.3 Spatio-temporal modeling

The graph evolves over discrete time steps $t$, and a spatiotemporal GNN encoder is used to aggregate information across both space (neighboring intersections) and time (past states). This helps each agent build a contextualized understanding of the network, allowing better anticipation of upstream and downstream congestion. As shown in Eq. 1:

$$
h_{i}^{t}=G A T s_{i}^{t},\left\{s_{i}^{t} \mid j N(i)\right\}
$$

Where:

- $\quad h_{i}^{t}$ : hidden representation for node $i$ at time $t$,
- $s_{i}^{t}$ : local state vector of node $i$,
- $N(i)$ : set of neighbors of node $i$ (connected intersections).

To provide a more explicit formulation of the Graph Attention mechanism, the attention coefficients between intersection $i$ and its neighboring intersection $j$ are computed as: $e_{i j}$ $=\operatorname{LeakyReLU}\left(\mathbf{a}^{T}\left[\mathbf{W} \mathbf{h}_{\boldsymbol{i}} \| \mathbf{W} \mathbf{h}_{\boldsymbol{j}}\right]\right)$, where $\mathrm{h}_{i}$ and $\mathrm{h}_{j}$ denote the input feature vectors of nodes $i$ and $j$, respectively, $\mathbf{W}$ is a learnable linear transformation matrix, a is the attention weight vector, and $\|$ represents vector concatenation. The LeakyReLU activation function is used to introduce nonlinearity in the attention scoring process.

The normalized attention coefficients are then obtained using a softmax function over the neighborhood $\boldsymbol{N}_{\boldsymbol{i}}$ :

$$
a_{i j}=\frac{\exp \left(e_{i j}\right)}{\exp \left(e_{i k}\right)}
$$

Fig. 1 Graph representation of urban traffic: intersections as nodes, roads as edges
![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-05.jpg?height=440&width=826&top_left_y=2052&top_left_x=616)

- Intersections (Nodes)
- Road Connections (Edges)

Finally, the updated node representation is computed as:

$$
h_{i}^{\prime}=\sigma\left(a_{i j} \mathrm{~Wh}_{j}\right), j N_{i}
$$

where $\sigma(\cdot)$ denotes a nonlinear activation function such as ELU.

This formulation enables each traffic signal agent to dynamically assign importance weights to neighboring intersections, thereby improving coordination and spatial awareness in decentralized policy learning and allows each agent to adapt its policy not only to its own state, but also to real-time congestion patterns across nearby intersections essential for managing coordinated flows in dense urban settings.

Example: Batna Urban Network In the real-world scenario of the Batna urban road network, the graph consists of 12 intersections (nodes) and the corresponding road segments connecting them. The topology reflects realistic urban dynamics, including: Varying lane capacities, mixed traffic conditions, Asymmetric intersection layouts, non-uniform vehicle arrival rates.

In the synthetic grid network, the layout is regular and symmetric, making it ideal for controlled benchmarking and policy stability analysis.

### 3.2 State representation

In our decentralized traffic signal control approach, each intersection is controlled by an independent agent equipped with a local state representation that encodes the surrounding traffic environment. This representation is complemented by information exchanged with neighboring agents through the communication mechanism, enabling each agent to make coordinated and context-aware traffic signal decisions in real time.

Figure 2 illustrates the GAT-based neighbor state encoding mechanism used in the proposed decentralized traffic signal control framework.

Fig. 2 GAT-based spatial state encoding for decentralized traffic signal agents. Multi-head attention enables each intersection to aggregate weighted neighbor information and produces a context-aware embedding used by PPO decision networks
![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-06.jpg?height=1219&width=1221&top_left_y=1206&top_left_x=650)

For each controlled intersection $i$, local traffic observations including normalized queue lengths per incoming lane, elapsed signal phase duration, current phase indicator, and aggregated neighboring congestion measures are first concatenated to form the initial node feature vector. These node features are then processed by a multi-head Graph Attention Network consisting of $H=4$ parallel attention heads. Each head computes attention coefficients between node $i$ and its neighboring intersections $j \in N_{i}$, enabling the model to dynamically assign importance weights to surrounding traffic conditions. The attentionweighted neighbor representations are transformed through learnable linear projections and nonlinear activations to capture diverse spatial interaction patterns such as traffic propagation, queue spillback risk, and phase coordination requirements.

The resulting head-specific embeddings are concatenated to produce a unified context-aware state representation. Finally, an attention-weighted aggregation step combines local and neighboring information to generate the GATenhanced state embedding $\widetilde{h}_{i}$, which is subsequently provided as input to the PPO policy and value networks for decentralized signal control decisions.

These elements are encoded into a spatio-temporal representation via a Graph Attention Network (GAT), enabling agents to exchange contextual information with neighboring intersections and learn coordinated, context-aware policies without relying on centralized control. Traffic features are normalized to ensure stable learning. Queue lengths are scaled by lane capacity, elapsed phase duration is normalized by the maximum allowable green time, and arrival rates are estimated using moving averages of vehicle counts detected at entry links. For the Batna urban network scenario, these measurements are obtained from the microscopic traffic simulator at each decision interval.

### 3.3 Signal phase and action space

Each traffic light at intersection i has a discrete action space $A_{i}$, representing all feasible phase configurations (e.g., NS green, $E W$ green, protected left turns, etc.). The action $a_{i}^{t}$ at time $t$ determines which directions receive green signals and for how long.

To ensure safety and realism, constraints such as minimum green time, clearance time, and non-conflicting movements are integrated into the action definition. Although traffic signal control can be formulated as selecting among all feasible phase configurations, the proposed framework adopts a simplified and scalable action design. Specifically, each agent operates with a binary discrete action space: $a_{i}^{t}$ $\in$ \{0,1\} where action 0 corresponds to maintaining the current signal phase, and action 1 triggers a transition to the next phase following a predefined cyclic order.

This formulation significantly reduces the action dimensionality and stabilizes reinforcement learning, especially in large multi-intersection networks. The complete phase structure (e.g., north-south through movement, east-west protected turns) is therefore embedded in the signal timing logic rather than directly selected by the policy.

### 3.4 Reward function

The reward function plays a crucial role in guiding each agent to learn policies that improve traffic flow. In our framework, the reward function is designed to penalize congestion and delays while encouraging smooth vehicle throughput.

### 3.4.1 Local reward design

The reward function integrates multiple traffic performance objectives using tunable weights $\alpha, \beta, \gamma, \delta$, corresponding to queue length minimization, waiting time reduction, throughput maximization, and $\mathrm{CO}_{2}$ emission control, respectively. To determine an effective balance among these competing objectives, a preliminary sensitivity analysis was conducted on the synthetic grid network.

At each timestep $t$, an agent $i$ receives a scalar reward $r_{i}^{t}$ , computed as:

$$
\begin{gathered}
r_{i}^{t}=-\alpha \cdot \text { QueueLengthi }_{i}^{t}-\beta \cdot \text { WaitingTime }_{i}^{t}+ \\
\gamma \cdot \text { Throughput }_{i}^{t}-\delta \cdot \text { CO }_{2}^{t}
\end{gathered}
$$

Where:

- QueueLength ${ }_{i}^{t}$ : Total number of vehicles in all incoming lanes.
- WaitingTime ${ }_{i}^{t}$ : Sum of the time each vehicle has spent waiting.
- Throughput ${ }_{i}^{t}$ : Number of vehicles that successfully passed through during the phase.
- $\mathrm{CO}_{2}^{\mathrm{t}}$ : Estimated $\mathrm{CO}_{2}$ emissions.
- $\alpha, \beta, \gamma, \delta$ : Are tunable weights that balance different traffic objectives.

The negative terms penalize traffic accumulation and long waiting periods, encouraging actions that clear queues efficiently. The throughput term incentivizes movement of vehicles, while optional $\mathrm{CO}_{2}$ metrics reflect environmental considerations.

Such a composite reward encourages the agents to:

- Reduce average waiting time and queue length,
- Improve throughput (vehicles/hour),
- Promote fuel efficiency and emissions reduction.

In the experimental evaluation, the reward function weights were empirically tuned to balance traffic efficiency objectives and ensure stable multi-agent learning. Specifically, several weight configurations were evaluated by varying each parameter within the range [0.1, 0.6] while maintaining normalization $(\alpha+\beta+\gamma+\delta=1)$. The values were set to $\alpha=0.5$, $\beta=0.25, \gamma=0.15$, and $\delta=0.10$, corresponding respectively to queue length minimization, delay reduction, throughput improvement, and phase switching regularization.

These values were determined through preliminary sensitivity experiments conducted on the synthetic grid network, where different weight combinations were evaluated in terms of convergence speed, reward stability, and overall traffic performance metrics. The selected configuration provided the best trade-off between learning stability and global traffic efficiency, and was therefore used consistently across all reported experiments, including the Batna urban scenario.

### 3.4.2 Reward aggregation for training

In our PPO-based training framework, the cumulative reward is used to update the policy:

$$
J\left({ }_{i}\right)=\mathbb{E} \quad \mathrm{t}=0 \quad{ }^{t}{ }_{i}^{t} r_{i}^{t}
$$

Where $\gamma \in[0,1)$ is the discount factor. This long-term reward consideration allows agents to develop foresight in their signal switching strategies.

### 3.5 Signal timing logic

Each agent selects an action every $\Delta \mathrm{t}=5 \mathrm{~s}$. Actions correspond to predefined signal phases following standard tworing barrier logic. Green time updates follow:

$$
G_{t+1}=\min \left(G_{\max }, \max \left(G_{\min }, G_{t}+\Delta \mathrm{g}\right)\right)
$$

with $G_{\text {min }}=10 \mathrm{~s}, G_{\text {max }}=45 \mathrm{~s}$, and mandatory yellow = $3 \mathrm{~s}+$ all-red $=1 \mathrm{~s}$.

At each decision step, the agent selects a discrete action from \{hold current phase, switch to next phase\}. When the agent chooses to hold, the current phase is extended by $\Delta \mathrm{t}(5 \mathrm{~s})$, subject to the minimum and maximum green constraints (10-45 s). When the agent chooses to switch, the controller enforces the required 3 s yellow + 1 s all-red clearance before activating the next phase. The RL agent decides whether to extend or terminate the current phase, while the deterministic timing controller enforces minimum green constraints and executes the phase transition logic described in Eq. (6).

The binary action selected by the PPO agent determines whether the current phase should be extended or terminated. However, to ensure safe and realistic signal operation, phase transitions are governed by minimum green time constraints. Formally, a phase change is executed only if:

$$
\text { If } a_{t}=1 \text { and } G_{t} \geq G_{\text {min }} \Rightarrow \text { phase switch, }
$$

This mechanism ensures operational feasibility while allowing the reinforcement learning agent to optimize phase transition timing based on observed traffic conditions.

### 3.6 Agent definition and decentralization

In our proposed approach, each traffic signal controller is modeled as an intelligent agent responsible for managing a single intersection within the urban traffic network. The system adopts a fully decentralized multi-agent architecture, where agents operate independently yet intelligently within a shared environment, leveraging the local state information and limited observations of neighboring conditions.

### 3.6.1 Agent definition

An agent $i$ is defined by its ability to:

- Observe its local environment through sensors, which include queue lengths, elapsed signal time, and other intersection-specific features.
- Select actions, which correspond to selecting the next traffic phase (e.g., straight, left-turn, all-red).
- Receive feedback in the form of a reward signal designed to reflect the quality of traffic management (e.g., minimizing queue length, waiting time).
- Learn from interactions using reinforcement learning, particularly via the Proximal Policy Optimization (PPO) algorithm enhanced with Graph Attention Networks (GATs).

### 3.6.2 Decentralization strategy

Our approach does not rely on explicit communication or centralized controllers. Instead, the agents are designed to:

- Act independently, with their own policy networks and reward mechanisms.
- Leverage indirect coordination through shared traffic dynamics: actions taken by one agent affect vehicle flow and queue formations in neighboring intersections.
- Utilize learned embeddings via GAT to implicitly account for nearby agents' states through attention-weighted message passing on the traffic graph.

This decentralization is crucial in real-world deployments where centralized control may suffer from computational bottlenecks, communication delays, or single points of failure.

By embedding each agent in a spatial graph and learning how to attend to neighboring nodes through the GAT message-passing mechanism, our architecture achieves effective coordination while avoiding manually designed communication protocols. This design ensures adaptability to dynamic traffic patterns and robustness in heterogeneous traffic conditions, particularly in both synthetic grid networks and complex real-world maps like Batna urban traffic.

## 4 Proposed method: multi-agent graph reinforcement learning for adaptive traffic signal control

In this section, we present our novel framework for adaptive and coordinated traffic signal control, designed to operate in real-time and scale effectively to complex urban traffic networks. The proposed method combines the strengths of multi-agent reinforcement learning (MARL) and graph neural networks (GNNs) to allow intelligent traffic signal agents to make locally optimized yet globally coherent decisions. The system models the road network as a dynamic traffic graph and uses graph-based message passing to enable agents to adapt their behavior based on both local observations and the influence of surrounding intersections. This approach aims to improve traffic flow efficiency, reduce vehicle delays, and enhance responsiveness to fluctuating traffic demands.

### 4.1 Problem motivation

Urban traffic control remains one of the most critical and complex problems in intelligent transportation systems. Traditional fixed-time and actuated signal control schemes often lack the flexibility to respond to real-time changes in traffic patterns, leading to unnecessary delays, congestion, and inefficient energy use. Furthermore, centralized control systems struggle to scale and adapt in real-time due to computational and communication bottlenecks. To overcome these limitations, we propose a decentralized, learningbased framework where each intersection is modeled as an autonomous agent capable of sensing, learning, and adapting to its environment while collaborating with neighboring intersections through learned graph-based interactions. Our method overcomes these limitations by equipping each intersection with an autonomous learning agent that perceives, learns, and acts in a collaborative yet decentralized manner. These agents interact through a dynamic graph structure that captures spatial relationships and temporal traffic patterns, leading to more globally coordinated and locally optimized signal decisions.

### 4.2 Graph-based modeling of the traffic network

To effectively capture the spatial structure and dynamic behavior of urban traffic systems, we represent the traffic network as a dynamic directed graph $G^{t}=\left(V^{t}, E^{t}\right)$, where each node $v \in V^{t}$ corresponds to a signalized intersection at time step $t$, and each directed edge $e_{i j} \in E^{t}$ represents a road segment allowing vehicle flow from intersection $v_{i}$ to $v_{j}$, This graph abstraction not only reflects the topological connectivity of the road infrastructure but also enables the incorporation of time-varying traffic states as features attached to both nodes and edges.

Each node in the graph is augmented with a set of dynamic features that characterize the local traffic condition at the corresponding intersection. These features include:

- The current traffic signal phase, indicating which directions are permitted to move,
- The elapsed time in the current phase, which affects the decision to switch phases,
- The queue lengths for each incoming lane, representing the number of vehicles waiting,
- The average waiting time of vehicles at each lane,
- The arrival rate and departure rate of vehicles over a sliding time window.

Edges between nodes capture the inter-intersection traffic dynamics. For each edge $e_{i j}$, we maintain attributes such as:

- Current vehicle density on the road segment,
- Average vehicle speed,
- Travel time estimates from upstream to downstream intersections,
- Traffic flow rate, indicating how many vehicles pass through per unit time.

This heterogeneous and time-sensitive representation allows the system to model complex and interdependent traffic patterns, which are critical for learning cooperative control policies. Importantly, by updating node and edge features at each timestep, the graph evolves in response to changes in traffic volume, phase transitions, and external events (e.g., accidents, roadblocks, or inclement weather).

To enable information sharing between intersections, the graph structure facilitates message passing between connected nodes. This allows each intersection to consider the traffic conditions of its neighboring intersections when
making signal control decisions. For example, if a downstream intersection is congested, an upstream agent may learn to delay green signals to prevent overflow or gridlock. This form of distributed awareness is essential for avoiding local optima and ensuring that control policies are not shortsighted or reactive, but instead proactive and system-aware.

In this framework, the graph is not static. Although the physical connectivity of intersections (i.e., the graph topology) remains largely constant, the graph features evolve continuously. This dynamic evolution is captured in a temporal sequence of graph snapshots \{G0, G1,...,GT\}, each representing the traffic network state at a particular time step. These snapshots are processed sequentially by the spatio-temporal graph neural network (ST-GNN), enabling the model to learn both spatial dependencies and temporal trends in traffic flow.

The graph-based modeling also provides a natural interface for integrating external data sources. For example, nodes or edges can be enriched with features from weather forecasts, public event calendars, or historical congestion patterns. Additionally, it is possible to incorporate priority signals (e.g., ambulance or fire truck presence) as additional flags or weight modifiers in the node or edge features, guiding the agent's decision-making accordingly.

Overall, this representation transforms a raw and chaotic traffic environment into a structured, learnable input that facilitates both scalable control and cooperative learning across the network. It forms the foundation upon which our reinforcement learning framework builds intelligent, adaptive, and coordinated traffic signal control strategies.

### 4.3 Multi-agent system

In intelligent traffic signal control systems, agents can be designed with varying degrees of autonomy and inter-agent communication. In contrast to fully independent agents, multi-agent systems with explicit coordination and communication aim to improve global performance by enabling cooperation among traffic signal controllers.

### 4.3.1 Coordinated multi-agent architecture

In this approach, each intersection is controlled by an autonomous agent that not only observes its local traffic state but also communicates and coordinates with its neighboring agents. The architecture is composed of the following modules:

- Local Observation Module: Each agent collects realtime data on queue lengths, current phase duration, vehicle arrival rates, and waiting times from its intersection.
- Graph-based Coordination Interface: Coordination among agents is achieved through differentiable message aggregation within the Graph Attention Network rather than explicit communication protocols. During centralized training, the shared encoder learns adaptive attention weights that reflect dynamic traffic influence between neighboring intersections. At execution time, each agent operates using locally observed traffic states enriched with spatially contextualized embeddings, enabling proactive responses to upstream congestion propagation and downstream capacity constraints without direct inter-agent signaling.
- Joint Policy Learning: A shared or partially shared policy is trained across agents using centralized training with decentralized execution (CTDE). This paradigm allows the agents to learn collaborative behaviors during training while operating independently in real time.
- Constraint Handling and Synchronization: Coordination mechanisms also ensure compliance with signal timing constraints (e.g., minimum green/red times, pedestrian phases) across adjacent intersections to avoid phase conflicts or oscillations.

In the proposed multi-agent traffic signal control framework, each agent is assigned to manage a single intersection and relies on a rich, context-sensitive representation of its local environment to make informed decisions. The state representation integrates multiple key elements that reflect both the current traffic situation and temporal dynamics relevant to traffic control.

At the core of this representation is the queue length, which captures the number of vehicles waiting on each incoming lane of the intersection. This provides a direct measure of congestion levels and traffic pressure on different approaches. Complementing this, the elapsed time since the last phase change is included to respect traffic signal timing constraints such as minimum green or red times, ensuring safety and operational stability.

Importantly, to capture the interdependence between intersections, the agent also incorporates information from neighboring intersections. This is achieved via a spatio-temporal graph neural network (ST-GNN), which models the road network as a graph where intersections are nodes and roads are edges. Through message passing and embedding propagation in the graph, each agent receives latent features that encode traffic patterns from nearby agents, enabling a form of decentralized coordination.

Additionally, the phase transition constraints which define the allowable movements and minimum durations for signal phases are encoded to prevent unsafe or inefficient switching, as shown in Fig. 3.

![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-11.jpg?height=637&width=1715&top_left_y=200&top_left_x=178)
Fig. 3 Coordinated multi-agent system architecture for traffic signal control

Overall, the state representation blends local observations, temporal control dynamics, and structured spatial dependencies. This allows agents to make decisions that are not only reactive to immediate traffic conditions but also predictive and cooperative across the broader traffic network.

Figure 3 presents a detailed schematic of coordinated multi-agent traffic signal control architecture. Each traffic light at an intersection is managed by a dedicated intelligent agent. These agents receive real-time state inputs, including local queue lengths, phase durations, and encoded neighbor information via a shared spatio-temporal graph. The graph structure models the urban road network, allowing agents to communicate and share policies or state embeddings. Each agent uses a reinforcement learning policy to select optimal signal phases, while coordination modules facilitate cooperative decision-making across intersections. The system leverages Graph Neural Networks (GNNs) to propagate context-aware information, improving synchronization and reducing overall congestion in the network.

Coordination among agents is achieved via a spatiotemporal graph representation of the traffic network, where intersections are modeled as nodes and road connections as edges. Through graph-based message passing and embedding propagation, agents exchange summarized traffic states and learn cooperative behaviors. A coordination module, implemented using a graph neural network, aggregates neighbor information to produce context-aware latent features that enhance decentralized decision-making.

To explicitly capture spatial interdependencies across intersections, the urban road network is represented as a spatio-temporal graph, where nodes correspond to intersections and edges encode traffic flow connectivity. Coordination is realized through a Spatio-Temporal Graph Neural Network (ST-GNN) that performs iterative message passing to propagate traffic embeddings across neighboring agents. The aggregation process is governed by learnable coordination weights, enabling each agent to selectively attend to the most influential upstream and downstream traffic patterns.

The coordination module generates context-aware latent representations that are integrated into the agent's policy network, thereby enhancing cooperative decision-making while preserving decentralized control. A shared reinforcement learning objective promotes joint optimization of local signal policies toward global performance metrics such as network throughput, delay minimization, and congestion mitigation.

Constraint-aware synchronization mechanisms ensure compliance with operational safety requirements, including minimum green times, phase compatibility, and spillback prevention. Overall, the proposed architecture achieves scalable coordination with reduced communication overhead, enabling robust and efficient traffic management in dynamic urban environments. This architecture enables scalable cooperation across intersections, improving traffic flow synchronization, reducing congestion propagation, and enhancing global network efficiency.

Unlike purely independent or centralized approaches, our framework adopts decentralized decision-making enhanced with localized graph-based coordination. While each intersection agent operates autonomously and executes control decisions based solely on locally available information and messages from immediate neighbors, the proposed framework incorporates lightweight graph-based communication to enable spatial coordination. This design corresponds to a decentralized execution paradigm with localized cooperation, rather than fully independent learning or centralized optimization.

Unlike centralized traffic control approaches that require global state aggregation and a central decision-maker, the
proposed method scales naturally with network size and avoids single-point failures. At the same time, purely independent reinforcement learning often leads to suboptimal behaviors due to non-stationarity and the inability to anticipate upstream or downstream congestion propagation.

By leveraging Graph Attention Networks (GAT) for adaptive neighbor-state aggregation, the proposed architecture provides a middle ground: agents maintain decentralized decision autonomy while benefiting from structured local coordination. This hybrid design improves learning stability, convergence speed, and network-level traffic efficiency without incurring the computational or communication burdens of centralized control.

### 4.4 Overall architecture

In this section, we present our architecture, which is designed to optimize traffic signal control in a decentralized and coordinated manner. The proposed framework integrates Graph Neural Networks (GNNs) with Proximal Policy Optimization (PPO), enabling each intersection to act as an intelligent agent. These agents communicate through the graph structure to exchange traffic-related features, including phase durations and queue lengths, and encoded neighbor information via a shared spatio-temporal graph. The graph structure models the urban road network, allowing agents to communicate and share policies or state embeddings. Each agent uses a reinforcement learning policy to select optimal signal phases, while coordination modules facilitate cooperative decision-making across intersections. This architecture leverages spatial and temporal information to ensure scalability, adaptability, and efficient decision-making across complex urban networks, as shown in Fig. 4.

The architecture consists of several key components:

- Traffic State Observation Module: Collects realtime data (queue length, waiting time, etc.) for each intersection.
- State Encoder (ST-GNN): Processes local and neighboring intersection data to generate high-level embeddings.
- Policy Network (GAT + PPO): Uses the encoded state to determine the optimal traffic light phase for each agent.
- Environment Simulator: Provides feedback (reward signals) based on traffic performance metrics such as throughput, queue length, and delay.
- Training Loop: Continuously updates agent policies using the Proximal Policy Optimization (PPO) algorithm.

![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-12.jpg?height=1118&width=1719&top_left_y=1309&top_left_x=178)
Fig. 4 Overall architecture of the proposed decentralized traffic signal control system

Figure 4. illustrates the overall architecture of the proposed coordinated multi-agent traffic signal control framework. The urban traffic network is modeled as a graph, where intersections are represented as nodes and road segments as edges. Each intersection is controlled by an autonomous reinforcement learning agent operating in a decentralized yet cooperative manner.

At every decision step, each agent collects local observations, including queue lengths, current signal phase duration, traffic flow rates, and neighboring intersection states. These observations are encoded using a Spatio-Temporal Graph Attention Network (GAT), which captures both spatial dependencies among adjacent intersections and temporal traffic dynamics. The attention mechanism enables agents to selectively focus on the most relevant neighboring information, improving coordination efficiency.

The encoded state representation is then fed into a Proximal Policy Optimization (PPO) Actor-Critic network. The actor network outputs the probability distribution over possible signal phases, while the critic network estimates the state value function to guide policy improvement. Based on the selected action, the traffic signal phase is updated and applied to the environment.

Following each action execution, a reward is computed using multi-objective performance metrics, including queue reduction, delay minimization, throughput maximization, and emission reduction. This reward signal is used to update the policy parameters through backpropagation within the PPO framework.

The decentralized multi-agent coordination mechanism allows intersections to exchange information implicitly through graph-based embeddings rather than direct centralized control, ensuring scalability and robustness for largescale urban networks.

### 4.5 Training process

To optimize the traffic signal control policy, we adopt a deep reinforcement learning training procedure based on the PPO algorithm, enhanced with a Graph Attention Network (GAT) for spatial-temporal traffic representation. Each traffic signal agent learns its control policy through repeated interactions with the environment, considering both synthetic grid networks and real-world traffic scenarios such as the Batna urban network in Algeria.

The proposed framework enables decentralized agents to efficiently learn adaptive signal control strategies using GAT-enhanced PPO. In particular, the Graph Attention Network encodes spatial dependencies by selectively attending to critical traffic features from neighboring intersections. This mechanism allows each agent to make context-aware decisions based on both local congestion conditions and surrounding traffic dynamics. Agents rely primarily on local observations, including queue lengths, elapsed signal phase durations, and encoded neighboring states, thereby eliminating the need for centralized coordination while maintaining cooperative behavior.

Although each agent operates with decentralized observations, coordination naturally emerges through the exchange of learned feature representations. The GAT module aggregates and weights information from adjacent intersections, enabling agents to anticipate upstream demand and downstream spillback effects. This cooperative perception enhances policy consistency across the network and supports scalable deployment in large urban environments, as demonstrated in the 12-agent Batna traffic scenario.

To further improve policy learning stability and efficiency, the training process incorporates Generalized Advantage Estimation (GAE), which reduces variance in advantage computation and improves gradient estimation quality. In addition, the clipped PPO objective function constrains policy updates within a trust region, preventing excessively large parameter shifts and ensuring stable convergence during multi-agent training.

To enhance system exploration and mitigate convergence toward locally suboptimal signal policies, several complementary exploration mechanisms are employed. First, the stochastic policy structure of PPO, combined with entropy regularization, encourages agents to continuously explore diverse phase selection strategies during training. Second, the decentralized multi-agent setting promotes heterogeneous exploration behaviors across intersections, allowing the overall system to better cover the joint state-action space. Third, the GAT-based spatial encoding guides exploration using network-level traffic context, enabling agents to adapt exploratory decisions according to neighboring congestion patterns.

While strict global optimality guarantees are generally difficult to establish in decentralized and non-stationary multi-agent environments, these exploration mechanisms facilitate improved coordination and empirical convergence toward near-globally efficient traffic flow control strategies.

Although deriving a strict convergence proof for decentralized multi-agent deep reinforcement learning algorithms in non-stationary traffic environments remains theoretically intractable, the proposed framework incorporates several mechanisms that promote stable learning dynamics and empirical convergence. In particular, the use of the Proximal Policy Optimization (PPO) algorithm provides theoretical guarantees on policy improvement under bounded update constraints through its clipped surrogate objective. Moreover, Generalized Advantage Estimation (GAE) contributes to variance reduction in gradient estimation, further enhancing training stability.

From a multi-agent perspective, the Graph Attention Network (GAT) facilitates structured information sharing among
neighboring agents, which helps reduce environment non-stationarity and improves coordination consistency. Additionally, entropy regularization supports adequate exploration during early training stages while allowing gradual policy stabilization.

To validate convergence behavior, extensive simulations are conducted across multiple traffic scenarios, where training reward curves and performance metrics demonstrate consistent stabilization after sufficient learning episodes. These empirical observations indicate reliable convergence toward coordinated traffic signal control policies.

## Key Notes on the Algorithm:

- Line 9 uses Graph Attention Network (GAT) to encode spatial dependencies from neighboring intersections.
- Line 16-17 applies Generalized Advantage Estimation (GAE) for sample efficiency and variance reduction.
- Lines 20-23 implement the clipped PPO loss to ensure stable policy updates.
- This algorithm supports both synthetic traffic networks and real-world urban settings (e.g., Batna).

Algorithm 1. GAT-PPO-Based Multi-Agent Training

```
Input :
    - Traffic environment \(\mathbb{E}\) (synthetic grid or Batna urban map)
    - Number of agents N (each controlling one intersection)
    - GAT-based policy \(\pi \theta\) and value function \(\mathrm{V} \phi\) with initial parameters \(\theta, \phi\)
    - PPO hyperparameters: learning rate \(\eta\), clipping threshold \(\varepsilon\), discount factor \(\gamma\),
        advantage estimator \(\lambda\), number of epochs K, batch size B
Output :
    - Optimized policy \(\pi \theta^{*}\) for each agent
Initialize
    Initialize \(\pi \theta\) and \(\mathrm{V} \phi\) with random weights
Begin
    For each training episode do
        Reset environment \(\mathbb{E}\)
        For \(\mathrm{t}=1\) to T do
            For each agent \(i \in\{1, \ldots, \mathrm{~N}\}\) do
                Observe local state \(\mathrm{s}_{\mathrm{i}}^{\mathrm{t}}\) (includes queue length, phase time, neighboring info)
                Encode state using GAT to get context-aware embedding \(\mathrm{h}_{\mathrm{i}}{ }^{\mathrm{t}}\)
                Sample action \(\mathrm{a}_{\mathrm{i}}{ }^{\mathrm{t}} \sim \pi \theta\left(\mathrm{h}_{\mathrm{i}}{ }^{\mathrm{t}}\right)\)
            end for
                Execute joint action \(\mathrm{a}=\left\{\mathrm{a}_{1}{ }^{\mathrm{t}}, \mathrm{a}_{2}{ }^{\mathrm{t}}, \ldots, \mathrm{an}^{\mathrm{t}}\right\}\) in environment \(\mathbb{E}\)
                Receive next state \(\mathrm{s}_{\mathrm{i}}{ }^{\mathrm{t}+1}\) and reward \(\mathrm{r}_{\mathrm{i}}^{\mathrm{t}}\) for each agent using Eq. 5.
                Store transition \(\left(\mathrm{s}_{\mathrm{i}}^{\mathrm{t}}, \mathrm{a}_{\mathrm{i}}^{\mathrm{t}}, \mathrm{r}_{\mathrm{i}}^{\mathrm{t}}, \mathrm{s}_{\mathrm{i}}^{\mathrm{t}^{+1}}\right)\) in buffer \(\mathbb{D}\)
        end for
        Compute Generalized Advantage Estimation (GAE) for each agent using:
            \(\mathrm{A}_{\mathrm{i}}{ }^{\mathrm{t}}=\delta_{\mathrm{i}}{ }^{\mathrm{t}}+(\gamma \lambda) \delta_{\mathrm{i}}{ }^{\mathrm{t}^{+} 1}+\ldots+(\gamma \lambda)^{\mathrm{k}} \delta_{\mathrm{i}}{ }^{\mathrm{t}^{+} \mathrm{k}}\)
        For epoch = 1 to K do
            Sample mini-batches from buffer \(\mathbb{D}\)
            Compute PPO objective:
                \(\mathrm{L}(\theta)=\mathrm{E}\left[\min \left(\mathrm{r}_{\mathrm{i}}^{\mathrm{t}}(\theta) \cdot \mathrm{A}_{\mathrm{i}}^{\mathrm{t}}, \operatorname{clip}\left(\mathrm{r}_{\mathrm{i}}^{\mathrm{t}}(\theta), 1-\varepsilon, 1+\varepsilon\right) \cdot \mathrm{A}_{\mathrm{i}}{ }^{\mathrm{t}}\right)\right]\)
            Update \(\theta \leftarrow \theta+\eta \nabla \theta \mathrm{L}(\theta)\)
            Update value network \(\mathrm{V} \phi\) by minimizing MSE between \(\mathrm{V} \phi\left(\mathrm{s}_{\mathrm{i}}{ }^{\mathrm{t}}\right)\) and return
        end for
    end for
    return \(\pi \theta^{*}\) (trained policy network)
    end
```


## 5 Experiments

This section presents the experimental evaluation of our proposed approach for adaptive traffic signal control. We assess its performance using both synthetic and real-world traffic datasets. Our goals are to (i) demonstrate the effectiveness of multi-agent graph reinforcement learning under dynamic traffic conditions, (ii) analyze the scalability and coordination capabilities of the proposed framework, and (iii) compare it against established baseline algorithms using standard traffic control metrics.

### 5.1 Experimental Settings

All experiments were conducted using the open-source microscopic traffic simulator SUMO (Simulation of Urban Mobility). The proposed method was implemented using PyTorch for the reinforcement learning modules and DGL (Deep Graph Library) for GNN components. We simulate real-time traffic over a range of urban scenarios with variable traffic demand, road structures, and signal plans.

The simulation environment operates in discrete time steps, where each step represents one second. The agent decision frequency is set to one decision every 5 simulation seconds, mimicking realistic traffic signal controller cycles. Each training episode simulates a complete traffic cycle of 1 h, and the model is trained over 1000 episodes using Proximal Policy Optimization (PPO) with a shared GNN encoder for all agents.

The hyperparameters in Table 1 are carefully selected to ensure efficient and stable training of the multi-agent system under complex traffic dynamics. Several key parameters directly influence the learning quality and convergence of the PPO-based DRL algorithm combined with GATs. These values, such as a learning rate of 0.0001 and discount factor of 0.99 , were chosen to ensure stable convergence and effective coordination. PPO-specific settings like entropy coefficient (0.01) and clipping (0.2) promote exploration and avoid overfitting. GAT parameters (e.g., 4 heads) enable agents to capture neighborhood traffic dynamics efficiently. All baselines were trained under identical simulation conditions to ensure fair comparison.

### 5.2 Synthetic and real-world datasets

To validate the generalizability of our approach, we evaluate it on both synthetic grid maps and real-world urban layouts:

We construct a $3 \times 3$ with 9 intersections and bidirectional roads. Each road segment is 500 m in length with one lane per direction. Traffic is generated from randomly selected source-destination pairs at varying rates (low, medium, and

Table 1 Summary of training hyperparameters
| Parameters | Values | Descriptions |
| :--- | :--- | :--- |
| Batch size \|B\| | 64 | Number of samples per training batch |
| Simulation time step | 3600 | Time steps per episode |
| Replay Memory size | 20000 | Buffer size for experience collection |
| Clipping Parameter $\varepsilon$ | 0.2 | PPO clip range for policy update stability |
| Activation Function | ReLU | Used in both actor and critic networks |
| Hidden Layer Size | 128 | Size of hidden layers in policy and value networks |
| Learning rate a | 0.0001 | Controls the step size during optimization |
| Loss function / Discount factor g | MSE/0.99 | Balances future vs. immediate rewards |
| Epochs per Update | 10 | Number of PPO updates per batch |
| Attention Heads (GAT) | 4 | Number of attention heads in the GNN |
| Episode | 1000 | Total number of episodes |
| optimizer | Adam | Optimization algorithm |
| Num. of hidden layers | 2 | Hidden layers number |
| GAE Lambda ( $\lambda$ ) | 0.95 | Controls bias-variance tradeoff in advantage estimation |
| Value Function Coef | 0.5 | Weight of critic loss in PPO objective |
| Entropy Coefficient | 0.01 | Encourages exploration via policy entropy |


peak demand). This environment is ideal for studying scalability, coordination, and pattern learning in a controlled setting, as shown in Fig. 5(a).

For real-world validation, we build a traffic simulation model based on the city of Batna, a medium-sized urban center in northeastern Algeria known for its growing traffic density and irregular traffic flow patterns. The network model includes:

- 12 signalized intersections,
- over 120 road segments,
- varying lane counts,
- multiple priority roads, roundabouts, and feeder streets.

The simulated network includes 12 signalized intersections, each with lane lengths ranging from 100 to 300 m . The maximum vehicle speed is set to 13.9 m/s (50 km/h), with acceleration and deceleration limits of $2.6 \mathrm{~m} / \mathrm{s}^{2}$ and 4.5 m/ $\mathrm{s}^{2}$, respectively. Each intersection supports 4 incoming lanes with phase-based signal control. The environment also models realistic vehicle behaviors, including car-following and lane-changing dynamics, as shown in Fig. 5(b).

We reconstruct the Batna city road layout using OpenStreetMap (OSM) data and integrate it into the SUMO

![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-16.jpg?height=843&width=1728&top_left_y=195&top_left_x=172)
Fig. 5 Grid and real-world road network structures

traffic simulator. Vehicle trips are generated using realistic traffic demands inferred from:

- Historical trip patterns,
- Google traffic data during peak and off-peak hours,
- Assumed origin-destination flows reflecting commuting, school, and commercial trips.

The Batna network provides a challenging real-world environment for traffic signal control due to its non-uniform intersection spacing, mixed traffic conditions, and frequent bottlenecks. This setting allows us to test how well our model adapts to traffic irregularities, topology asymmetries, and typical North African urban dynamics.

### 5.3 Evaluation Metrics

To quantitatively evaluate the performance of the proposed approach, we use the following commonly adopted metrics in traffic control research:

- Average Queue Length (vehicles/lane): Measures the mean number of vehicles waiting at an intersection.
- Average Waiting Time (seconds): Captures how long vehicles remain stationary before moving through the intersection.
- Throughput (vehicles/hour): Total number of vehicles successfully passed through the network during the simulation period.
- $\mathbf{C O}_{\mathbf{2}}$ Emission (g): Measures the total or average amount of carbon dioxide ( $\mathrm{CO}_{2}$ ) released by vehicles during the simulation.
- Reward Score: Average cumulative reward per episode, indicating how well the agent is optimizing the objective (for training).

These metrics are computed both globally (across all intersections) and locally (per intersection) to evaluate both systemic performance and agent-specific behaviors.

### 5.4 Benchmark algorithms

To establish the effectiveness of our model, we compare it against the following several widely used baselines and advanced learning-based approaches.

- Fixed-Time Control [22]: Uses static signal timing plans that cycle through predefined phases, regardless of traffic demand.
- Max Pressure Control [42]: A heuristic method that selects phases based on pressure imbalance across opposing lanes.
- LIT (Latent-Informed Transfer) Devailly et al., [3]: inspired by the IG-RL framework, a learning-based adaptive signal control using DRL, combines latent variable modeling with inductive GNN-based reinforcement learning to enhance policy generalization across diverse road network configurations.

- Independent PPO [56]: A baseline where each intersection uses PPO independently without GNN-based coordination.
- GAT-PPO (Ours): Our proposed model using a Graph Attention Network encoder with multi-agent PPO.

While recent multi-agent coordination frameworks could further enrich the comparison, the selected baselines enable controlled analysis of scalability, coordination efficiency, and learning stability under consistent experimental settings.

The Latent-Informed Transfer (LIT) baseline is implemented as a decentralized reinforcement learning approach incorporating graph-structured feature embeddings to facilitate knowledge transfer across intersections. Each agent employs a PPO-based policy network with a latent representation module that aggregates neighboring traffic states through fixed-weight feature fusion.

For fair comparison, the LIT model uses the same observation space, reward formulation, training horizon, and decision interval as the proposed GAT-PPO framework. Hyperparameters, including learning rate, discount factor, batch size, and policy update frequency, are selected through validation experiments to ensure stable convergence. The embedding dimension and network depth are chosen to maintain comparable parameter capacity with the proposed model.

All baseline methods are implemented within the same simulation and learning framework to ensure fair comparison. Hyper-parameters for baselines are selected according to their original publications or optimized for our environments where applicable.

## 6 Results and discussion

This section presents the empirical results of our experiments, including training dynamics, testing performance, and comparative evaluations across different models and environments. The goal is to demonstrate the effectiveness of the proposed graph-based multi-agent reinforcement learning framework under both synthetic and real-world traffic scenarios, with a particular focus on adaptability, coordination, and overall control efficiency.

### 6.1 Training results

To evaluate the learning behavior, stability, and convergence performance of the traffic signal control algorithms, we monitor the evolution of the average cumulative reward per episode throughout the training process. This metric provides a direct and interpretable measure of how effectively an agent learns to optimize decisions over time in a dynamic environment.

The training process was carried out over 1000 episodes for each environment using PPO combined with a shared GAT-based graph encoder. Figure 6 illustrates the training curves showing the convergence behavior of the average reward per episode.

Figure 6 illustrates the evolution of cumulative rewards over training episodes for four traffic signal control algorithms in two environments: a synthetic grid network (left) and the Batna urban network (right). The purpose of this comparison is to evaluate the learning efficiency and stability of each approach during training.

![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-17.jpg?height=728&width=1723&top_left_y=1661&top_left_x=174)
Fig. 6 Comparative visualization of key performance metrics for different methods

In both environments, the GAT + PPO (Ours) model exhibits the most favorable learning behavior. It starts with a modest reward level but rapidly increases as training progresses, converging faster and achieving significantly higher cumulative rewards compared to other baselines. This demonstrates the model's ability to effectively learn optimal policies from the environment by leveraging graph-structured spatial information and attention-based feature weighting.

The LIT and Independent PPO methods show moderate learning improvements over time but lag behind in terms of final reward values and convergence speed. These approaches, while adaptive, lack the explicit graph-based modeling and attention mechanisms that enable our model to better capture complex traffic dependencies and dynamic interactions at intersections.

Meanwhile, the Max-Pressure control method, although deterministic and simple, demonstrates the slowest and most limited reward growth. Its purely reactive nature and absence of learning result in suboptimal long-term policies, particularly in the more complex and Batna urban network scenario.

As illustrated in Fig. 6, the GAT+PPO (Ours) model shows a significant advantage in terms of both training speed and final reward value. In the synthetic grid environment, our method begins to demonstrate steady reward growth as early as episode 150, and reaches a stable plateau with high cumulative rewards around episode 500. In contrast, LIT and Independent PPO require more time to converge, showing moderate reward increases only after episode 300, with signs of plateauing near episode 700. The Max-Pressure control approach exhibits only gradual improvements, with noisy fluctuations and no clear convergence even after 1000 episodes.

In the Batna urban network, the differences become more pronounced. GAT + PPO adapts quickly to the more complex traffic dynamics and achieves convergence around episode 600, while LIT and Independent PPO remain unstable until episode 800 or beyond. Max-Pressure, due to its reactive design and lack of policy learning, fails to adapt effectively and remains nearly flat throughout the training horizon.

These results confirm that our model not only learns faster, but also generalizes more effectively to real-world conditions. The early convergence (episode~500-600) and consistently higher reward values demonstrate that incorporating GAT-based representations and policy-based reinforcement learning leads to more stable and scalable solutions in both structured and unstructured traffic scenarios. The following Table 2 summarizes the quantitative performance across all methods.

Table 2 Benchmarking traffic signal control approaches
| Benchmark Method | Definition | Transferability | Coordination Modeling | Limitations |
| :--- | :--- | :--- | :--- | :--- |
| FixedTime | Predefined cycle lengths and phase order | x | × | Not adaptive; performs poorly under dynamic traffic |
| Max Pressure | Selects phase based on lane pressure (queue difference) | × | × | Local greedy decision; lacks long-term optimization |
| IPPO | Independent PPO agents trained without communication | × | × | Poor coordination; lacks global optimization |
| LIT | Inductive GCNbased RL generalizing to unseen topologies | ✓ Zero-shot | Implicit via GCN | Limited real-time neighbor modeling |
| Our Approach | Graph Attention + PPO with explicit message passing | ✓ Zero-shot | ✓ Explicit via neighbor sharing | Best balance of adaptability, coordination, and scalability |


### 6.2 Testing results

To evaluate the real-world effectiveness of the proposed GAT+PPO model, we conducted extensive testing on both a synthetic traffic grid and the Batna urban road network. Performance was assessed using four key metrics: average waiting time, queue length, throughput, and $\mathrm{CO}_{2}$ emissions. The results demonstrate that our approach significantly outperforms traditional baselines, achieving better traffic flow and reduced environmental impact across both scenarios. Multiple visualization formats are employed to provide complementary insights into the behavior of the proposed multi-agent traffic control framework. Time-series plots illustrate learning dynamics and convergence stability, enabling analysis of transient congestion effects and recovery behavior. Spatial heatmaps are used to capture network-level traffic distribution patterns that cannot be easily inferred from scalar performance metrics.

Radar charts were initially included to provide an intuitive multi-objective comparison across key indicators such as queue length, waiting time, throughput, and emissions. In
the revised manuscript, these visualizations have been streamlined and complemented with quantitative tables and statistical summaries to improve interpretability and avoid redundancy. This combined evaluation strategy ensures both detailed temporal analysis and aggregated performance comparison.

Table 3 Comparative testing results of five traffic signal control methods across two scenarios (Synthetic Grid Network and Batna Urban Network). Metrics include average

Table 3 Comparison of model performance in synthetic and batna scenario
| Model | Avg Waiting Time | Avg. Queue Length | Throughput | Avg $\mathrm{CO}_{2}$ emissions |
| :--- | :--- | :--- | :--- | :--- |
|  | Synthetic/ Batna | Synthetic/ Batna | Synthetic/ Batna | Synthetic/ Batna |
| GAT + POO(Our) | 60.0/35.5 | 22.3/11.9 | 335/416 | 170/415 |
| Fixed-Time | 91.0/45.2 | 30.0/18.5 | 310/403 | 200/425 |
| LIT | 69.3/39.8 | 25.7/12.5 | 330/410 | 177/420 |
| IPPO | 79.0/40.0 | 26.9/14.6 | 325/404 | 185/423 |
| Max-Pressure | 70.5/42.3 | 28.8/15.0 | 312/405 | 187/422 |


waiting time, queue length, throughput, and $\mathrm{CO}_{2}$ emissions. The proposed GAT + PPO approach outperforms all baselines, indicating superior traffic management efficiency and environmental impact.

This table summarizes the performance of five traffic signal control algorithms GAT + PPO (Ours), Fixed-Time, LIT, Independent PPO, and Max-Pressure across two urban environments: a synthetic traffic grid and a real-world Batna urban network. Each method is evaluated based on four critical metrics: average waiting time (seconds), average queue length (vehicles), throughput (vehicles per hour), and average $\mathrm{CO}_{2}$ emissions (g).

The results clearly show that the GAT + PPO model consistently outperforms all other methods. It maintains the lowest average waiting time and queue length, while simultaneously achieving the highest throughput and lowest $\mathrm{CO}_{2}$ emissions in both environments. These outcomes demonstrate the model's capacity to effectively optimize signal policies under both controlled and real-world traffic dynamics. In contrast, traditional rule-based and reactive methods, such as Fixed-Time and Max-Pressure, perform significantly worse across all evaluation criteria.

![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-19.jpg?height=1202&width=1719&top_left_y=1232&top_left_x=174)
Fig. 7 Intersection-wise heatmap of traffic signal control performance

The experimental results presented in Table 3 highlight the effectiveness of the proposed GAT + PPO model across all evaluation metrics in both the synthetic grid and Batna urban traffic networks. Compared to the Fixed-Time baseline, our model achieves a substantial reduction in average waiting time, with improvements of approximately 34.1\% in the synthetic environment and 25.7\% in the Batna scenario. When compared to LIT, the improvement remains significant, reaching $13.4 \%$ and $10.8 \%$, respectively.

In terms of average queue length, the GAT + PPO approach reduces congestion by over 30.7\% relative to Fixed-Time and by more than 9.25\% when compared to LIT in both scenarios. This demonstrates the model's ability to dynamically adapt to fluctuating traffic conditions and efficiently coordinate signal timings.

Furthermore, the throughput metric shows that GAT + PPO can support a higher volume of vehicles per hour, outperforming Fixed-Time by 8.1\% in the synthetic network and by 4\% in the Batna network. Compared to LIT, the improvements in throughput are 3\% and 3\%, respectively, indicating better traffic flow and intersection utilization.

Environmental impact is also addressed, as reflected in the average $\mathrm{CO}_{2}$ emissions, where GAT + PPO achieves a 15.2\% reduction in the synthetic setup and a 3\% drop in the Batna case compared to Fixed-Time. Even when compared to LIT, the emission reduction is over 5\%, showing the added benefit of eco-efficiency achieved through better signal timing and reduced idling.

Overall, these improvements confirm that integrating graph-based traffic modeling with reinforcement learning and attention mechanisms leads to significant gains in traffic efficiency, sustainability, and real-world scalability.

Comparison of performance metrics across 12 intersections in the Batna urban network under five traffic signal control approaches as shown in Fig. 7. Each row represents an intersection, and each column shows a specific metric for each approach. This heatmap provides a detailed visual comparison of the effectiveness of each traffic control algorithm at the intersection level. The metrics include Average Waiting Time, Queue Length, Throughput, and $\mathrm{CO}_{2}$ Emissions. Darker colors indicate better performance (lower delays and emissions, higher throughput).

Our approach (GAT + PPO) consistently shows superior results, particularly in reducing waiting time and queue length across the majority of intersections. Notably, at intersections 3, 6, and 11, the proposed model outperforms all baselines by more than 25\% in terms of waiting time and $\mathrm{CO}_{2}$ reduction, reflecting its adaptive capacity in real urban environments.

Figure 8 presents a comparative analysis of five traffic signal control approaches GAT + PPO (Ours), Fixed-Time, Independent PPO, MaxPressure, and LIT across two distinct

Fig. 8 Comparative performance curves of five traffic signal control methods across two scenarios
traffic environments: (a) Synthetic Grid Scenario, (b) RealWorld Batna Scenario.

The experimental evaluation demonstrates the effectiveness of the proposed GAT + PPO approach in managing traffic signal control compared to traditional and recent learning-based methods. Across both the synthetic grid scenario and the real-world Batna scenario, the approach shows superior performance on four key metrics: Average Queue Length, Average Waiting Time, $\mathrm{CO}_{2}$ Emissions, and Throughput.

In terms of Average Queue Length, the GAT + PPO method successfully maintains significantly shorter queues throughout the simulation. In the synthetic grid scenario, the method achieves rapid convergence with stable performance, while in the real Batna scenario, it effectively handles the complex, non-uniform traffic patterns, outperforming all baselines, including Fixed-Time and MaxPressure, which struggle to adapt to traffic fluctuations.

For Average Waiting Time, our method consistently provides the lowest delay experienced by vehicles, indicating efficient traffic phase management and reduced congestion. This is particularly evident in the synthetic scenario, where the waiting time quickly drops and stabilizes. In contrast, methods like Independent PPO and Fixed-Time suffer from elevated waiting times and unstable performance, primarily due to their lack of coordination and adaptability.

Regarding $\mathrm{CO}_{2}$ Emissions, the GAT + PPO approach significantly reduces emissions by minimizing idle time and stop-start behavior. The emission curves show a consistent and early decline, which confirms the method's ability to ensure smoother traffic flows. Traditional methods like Fixed-Time are less environmentally friendly, as they fail to optimize traffic dynamics in real time.

In terms of Throughput, our approach allows a larger number of vehicles to pass through intersections efficiently, demonstrating improved network utilization. In both the synthetic and real scenarios, throughput increases steadily and remains high, whereas other methods either stagnate early or display irregular increases, especially under realworld complexity.

Overall, the GAT + PPO method exhibits robust convergence, lower variance, and adaptability across scenarios, validating its efficiency for real-time and large-scale traffic environments. The integration of graph-based representations and decentralized reinforcement learning proves crucial for intelligent traffic signal optimization.

Figure 9 presents the radar charts illustrate the comparative performance of five traffic signal control methods, based on four metrics. The left chart corresponds to the

![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-21.jpg?height=1049&width=1650&top_left_y=200&top_left_x=212)
(a) Synthetic Grid Scenario

![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-21.jpg?height=1084&width=1629&top_left_y=1335&top_left_x=200)
(b) Real-World Batna Scenario

![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-22.jpg?height=848&width=1725&top_left_y=197&top_left_x=170)
Fig. 9 Radar chart comparison of traffic control methods across four metrics

synthetic scenario, while the right chart shows the results in a real-world scenario modeled on Batna city.

In both synthetic and real scenarios, our proposed approach consistently outperforms other baselines across all four metrics, achieving lower waiting times, shorter queue lengths, and improved throughput. Independent PPO and LIT demonstrate moderate performance but lack generalization, especially in real-world conditions. Fixed-Time and MaxPressure perform least effectively due to their lack of adaptability. The radar charts highlight the stability and scalability of our method under both controlled and complex urban traffic environments.

To evaluate robustness under sudden demand fluctuations, a traffic surge scenario was introduced in the simulation environment. Specifically, vehicle arrival rates were increased by a factor of 1.8× relative to the nominal demand level during a predefined surge interval. The surge was applied between simulation time $\mathrm{t}=1800 \mathrm{~s}$ and $\mathrm{t}=3000 \mathrm{~s}$, corresponding to a 20 -minute high-congestion period within the overall simulation horizon.

The increased demand was generated by proportionally scaling the Poisson arrival rates at all entry links of the network while maintaining the same turning probability distributions. This approach preserves realistic traffic routing patterns while inducing significant congestion pressure across multiple intersections. After the surge period, arrival rates were gradually restored to baseline levels to observe recovery dynamics. Figure 10 illustrates the variation in average queue length over time during a simulated traffic surge scenario. The stress test evaluates each method's resilience and adaptability under sudden and sustained increases in traffic volume. This experimental design enables consistent evaluation of controller robustness, coordination efficiency, and stabilization behavior under transient overload conditions.

During the traffic surge, traditional methods like FixedTime and Max-Pressure experience a sharp and sustained increase in queue length, indicating poor adaptability to dynamic conditions. Independent PPO and LIT show moderate improvements but still struggle with scalability. In contrast, our GAT + PPO approach maintains significantly lower queue lengths throughout the surge, showcasing its superior coordination, context-awareness, and stability under high-demand conditions. This result confirms the robustness and scalability of our method when facing unpredictable traffic behaviors.

### 6.3 Ablation study

To better understand the contributions of different components of our proposed GAT + PPO framework, we conducted an ablation study using both the synthetic grid network and the real-world Batna urban network. We compare the full model against several ablated variants, examining performance based on Average Waiting Time, Queue Length, Throughput, and $\mathrm{CO}_{2}$ Emissions. This analysis evaluates the impact of the following architectural elements:

- Ours-Full: Full model using GAT, message passing, temporal encoding, and decentralized PPO.

Fig. 10 Stress test under traffic demand surge (1.8× arrival rate increase from 1800 s to 3000 s)
![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-23.jpg?height=719&width=1281&top_left_y=200&top_left_x=612)

- No-MP: Message Passing disabled (no coordination between agents).
- No-Temp: No elapsed phase duration in the state representation (no temporal awareness).
- No-GAT: GAT replaced by simple MLP (no spatial graph encoding).
- Centralized PPO: A single centralized PPO agent controls all intersections.

To better isolate the contribution of each architectural component, controlled ablation variants were implemented while maintaining comparable network capacity. The No-MP variant disables inter-agent feature aggregation by masking neighbor attention coefficients and allowing each agent to process only its local embedding. In contrast, the No-GAT variant replaces the attention mechanism with a parameter-matched multilayer perceptron (MLP) applied to concatenated local and neighbor features. This distinction ensures that message passing and attention modeling effects are evaluated separately.

Similarly, the No-Temporal configuration removes trajectory-level advantage smoothing and temporal feature stacking, while retaining spatial aggregation. These controlled modifications allow us to attribute performance changes to specific coordination or representation mechanisms rather than model size.

The centralized PPO baseline is implemented to provide an upper-bound reference on coordination performance under full observability. To maintain tractability, the joint action space is factorized using independent phase-transition decisions per intersection, resulting in a multi-binary action vector rather than a combinatorial phase selection. Although centralized control may scale poorly in very large networks, this baseline highlights the trade-off between coordination benefits and computational complexity.

Each version is trained and tested under identical conditions for 3600s of simulation. The Table 4 below report detailed results, showcasing how the removal of each component affects the overall system efficiency in both environments. All experiments are repeated over five random traffic seeds, and results are reported as mean ± standard deviation. Performance differences are evaluated using paired t-tests at a 95\% confidence level, confirming that improvements of the full model over ablated variants are statistically significant.

- Message Passing (MP): Its absence results in an average increase of ~24.4\% in waiting time and ~21.6\% in queue length, confirming the benefit of inter-agent coordination.
- Temporal Encoding: Excluding phase duration leads to suboptimal decisions, reducing throughput by ~7.5\% and increasing $\mathrm{CO}_{2}$ emissions by ~8.4\%.

Table 4 Impact of individual components in our approach
| Model | Avg Waiting Time | Avg. Queue Length | Throughput | Avg $\mathrm{CO}_{2}$ emissions |
| :--- | :--- | :--- | :--- | :--- |
|  | Synthetic/Batna | Synthetic/ Batna | Synthetic/ Batna | Synthetic/ Batna |
| OursFull | 18.6/21.3 | 5.4/6.1 | 354/410 | 198.2/213.7 |
| NoMP | 23.7/26.9 | 6.8/7.8 | 210/203 | 231.5/248.1 |
| NOTemp | 21.9/24.6 | 6.3/7.1 | 258/190 | 215.7/231.2 |
| NoGAT | 26.4/28.3 | 7.5/8.6 | 117/102 | 246.2/257.5 |
| Cen-tralized PPO | 22.8/25.8 | 6.9/7.9 | 122/132 | 227.6/246.4 |


- Graph Encoding (GAT): The drop in performance when using MLP (instead of GAT) demonstrates the critical role of capturing spatial dependencies between intersections.
- Decentralization: The centralized PPO agent struggles to scale effectively, with a noticeable degradation in real-world scenarios due to higher network complexity.

The ablation results highlight the synergy between graphbased spatial reasoning, temporal context awareness, and agent-level coordination in achieving intelligent traffic signal control. The most significant contributions to performance come from the GAT module and the message-passing mechanism. These features enable the model to adapt to both regular patterns (in synthetic scenarios) and irregular traffic dynamics (in real-world networks like Batna).

The ablation results in Table 4 highlight the importance of message passing for effective multi-agent coordination. In the proposed framework, message passing is implemented through the exchange of compact encoded state embeddings between neighboring intersections. Each embedding vector has a dimension of 32 and is transmitted at the signal decision interval (e.g., every 5 s).

Assuming an average of four neighboring intersections, the resulting communication load is approximately $32 \times 4=128$ floating-point values per decision step, corresponding to less than 1 kB of data transmission per agent. Under typical urban traffic management network conditions, this communication requirement introduces negligible bandwidth overhead.

In terms of latency, message aggregation is performed locally using lightweight attention operations, resulting in an average computational delay below 5 ms per decision cycle in our implementation. Therefore, the proposed messagepassing mechanism is compatible with real-time traffic signal control constraints. Nevertheless, in extremely large-scale deployments or under unstable communication infrastructure, delayed or missing messages could affect coordination performance. Future work will investigate communication-efficient learning strategies and robustness to partial connectivity.

Comparison of the performance of the full proposed method (Ours-Full) and four ablated versions (No-MP, No-Temp, No-GAT, and Centralized PPO) across two traffic network scenarios: synthetic Grid and real-world Batna Urban Network. The chart visualizes key performance metrics: Average Waiting Time, Queue Length, Throughput, and $\mathrm{CO}_{2}$ Emission, as shown in Fig. 11. This grouped bar chart illustrates how the removal of key components from the proposed approach affects traffic control performance.

The Ours-Full approach consistently achieves lower waiting time and queue length, higher throughput, and reduced $\mathrm{CO}_{2}$ emissions, highlighting the benefit of a decentralized, message-aware, attention-based model.

The curve shown in Fig. 12 highlights the superior performance of our approach (GAT + PPO) in minimizing vehicle waiting times at intersections. Across the simulation, our method consistently maintains a lower average waiting time, demonstrating the benefits of incorporating spatialtemporal features and decentralized learning with attention mechanisms. In contrast, ablated variants and the centralized

![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-24.jpg?height=833&width=1728&top_left_y=1597&top_left_x=170)
Fig. 11 Grouped bar chart of ablation study results for grid and batna scenarios

Fig. 12 Effect of component removal on waiting time
![](https://cdn.mathpix.com/cropped/19b07681-5fae-46df-9286-10947d2e5271-25.jpg?height=715&width=1273&top_left_y=200&top_left_x=616)

baseline show higher delays, reflecting their limited adaptability or coordination inefficiency. The results confirm the effectiveness of the proposed architecture in handling urban traffic dynamics under structured grid settings.

## 7 Conclusion and perspectives

In this paper, we proposed a decentralized traffic signal control framework that integrates reinforcement learning with Graph Attention Networks (GAT), where each intersection is managed by an independent agent operating under decentralized execution. Rather than relying on centralized optimization or global coordination mechanisms, the proposed approach enables agents to learn adaptive local control policies using graph-structured representations of neighboring traffic conditions. Through localized inter-agent information exchange and shared reward objectives, cooperative traffic management behavior emerges implicitly, improving both scalability and network-level efficiency compared to fully independent learning strategies.

Extensive experiments conducted on synthetic grid networks and a real-world urban scenario in Batna demonstrate that the proposed method consistently improves key performance indicators, including waiting time, queue length, throughput, and emissions, when compared to operational and decentralized reinforcement learning baselines.These results highlight the effectiveness of graph-based spatial encoding in capturing traffic propagation dynamics and enabling stable learning across heterogeneous network topologies. Overall, the proposed GAT-PPO framework offers a scalable and context-aware solution for decentralized urban traffic signal optimization.

In future work, we plan to extend this model by incorporating lightweight inter-agent message passing to investigate whether partial coordination can further enhance performance in large-scale and non-stationary environments. Additionally, real-time deployment scenarios with live sensor data and integration of pedestrian and public transport priorities will be explored to further enhance urban mobility and sustainability. We will extend the empirical evaluation by incorporating additional state-of-the-art multi-agent reinforcement learning methods and larger-scale urban traffic scenarios.

## Declarations

Competing Interests The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## References

1. Abdoos M, Bazzan ALC (2021) Hierarchical traffic signal optimization using reinforcement learning and traffic prediction with long-short term memory. Expert Syst Appl 171:114580. https://d oi.org/10.1016/j.eswa.2021.114580
2. Chu T, Wang J, Codeca L, Li Z (2020) Multi-Agent Deep Reinforcement Learning for Large-Scale Traffic Signal Control. IEEE Trans Intell Transp Syst 21:1086-1095. https://doi.org/10.1109/ti ts.2019.2901791
3. Devailly F-X, Larocque D, Charlin L (2022) IG-RL: Inductive Graph Reinforcement Learning for Massive-Scale Traffic Signal Control. IEEE Trans Intell Transp Syst 23:7496-7507. https://doi .org/10.1109/tits.2021.3070835
4. Devin C, Gupta A, Darrell T, Abbeel P, Levine S (2017) Learning modular neural network policies for multi-task and multi-robot transfer, in: 2017 IEEE International Conference on Robotics and Automation (ICRA). Presented at the 2017 IEEE International Conference on Robotics and Automation (ICRA), IEEE, Singapore, Singapore, pp. 2169-2176. https://doi.org/10.1109/ICRA. 2 017.7989250
5. Fan L, Yang Y, Ji H, Xiong S (2025) Optimization of Traffic Signal Cooperative Control with Sparse Deep Reinforcement

Learning Based on Knowledge Sharing. Electronics 14:156. htt ps://doi.org/10.3390/electronics14010156
6. Foerster J, Assael IA, de Freitas N, Whiteson S (2016) Learning to communicate with deep multi-agent reinforcement learning. Adv Neural Inform Process Syst 19
7. Gao L, Zhuang Z, Tao H, Chen Y, Paszke W, Stojanovic V (2025) A Decentralized Optimal Iterative Learning Control Approach With Efficient Computation for Collaborative Tracking. Intl J Robust Nonlinear 35:6652-6669. https://doi.org/10.1002/rnc. 70 020
8. Gao L, Zhuang Z, Tao H, Chen Y, Stojanovic V (2024) Non-lifted norm optimal iterative learning control for networked dynamical systems: A computationally efficient approach. J Franklin Inst 361:107112. https://doi.org/10.1016/j.jfranklin.2024.107112
9. Gartner NH, Pooran FJ, Andrews CM (2002) Optimized Policies for Adaptive Control Strategy in Real-Time Traffic Adaptive Control Systems: Implementation and Field Testing. Transp Res Record: J Transp Res Board 1811:148-156. https://doi.org/10.31 41/1811-18
10. Gupta JK, Egorov M, Kochenderfer M (2017) Cooperative Multi-agent Control Using Deep Reinforcement Learning. In: Sukthankar G, Rodriguez-Aguilar JA (eds) Autonomous Agents and Multiagent Systems. Lecture Notes in Computer Science. Springer International Publishing, Cham, pp 66-83. https://doi.or g/10.1007/978-3-319-71682-4_5
11. Haddad TA (2024a) Traffic Signal Control for Large-Scale Scenario: A Deep Reinforcement Learning-Based Cooperative Approach, in: 2024 12th International Conference on Systems and Control (ICSC). Presented at the 2024 12th International Conference on Systems and Control (ICSC), IEEE, Batna, Algeria, pp. 412-417. https://doi.org/10.1109/icsc63929.2024.10928884
12. Haddad TA (2024b) Deep reinforcement learning for multi-intersection traffic signal control: A new cooperative approach. 2024 6th international symposium on informatics and its applications (ISIA)
13. Haddad TA, Hedjazi D, Aouag S (2022a) A deep reinforcement learning-based cooperative approach for multi-intersection traffic signal control. Eng Appl Artif Intell 114:105019. https://doi.org/1 0.1016/j.engappai.2022.105019
14. Haddad TA, Hedjazi D, Aouag S (2022b) A New Deep Reinforcement Learning-Based Adaptive Traffic Light Control Approach for Isolated Intersection, in: 2022 5th International Symposium on Informatics and Its Applications (ISIA). Presented at the 2022 5th International Symposium on Informatics and its Applications (ISIA), IEEE, M'sila, Algeria, pp. 1-6. https://doi.org/10.1109/IS IA55826.2022.9993598
15. Haddad TA, Hedjazi D, Aouag S (2021) An IoT-Based Adaptive Traffic Light Control Algorithm for Isolated Intersection. In: Senouci MR, Boudaren MEY, Sebbak F, Mataoui M (eds) Advances in Computing Systems and Applications, Lecture Notes in Networks and Systems. Springer International Publishing, Cham, pp 107-117. https://doi.org/10.1007/97 8-3-030-69418-0_10
16. Hu D, Cao J, Lai X, Wang Y, Wang S, Ding Y (2021) Epileptic State Classification by Fusing Hand-Crafted and Deep Learning EEG Features. IEEE Trans Circuits Syst II 68:1542-1546. https://doi.org/10.1109/tcsii.2020.3031399
17. Huang X, Wu D, Jenkin M, Boulet B (2021) ModelLight: modelbased meta-reinforcement learning for traffic signal control https://doi.org/10.48550/ARXIV.2111.08067
18. HUNT PB, ROBERTSON DI, Bretherton RD, ROYLE MC (1982) The SCOOT on-line traffic signal optimisation technique. Traffic Eng Control, Vol. 23, No. 4, pp. 190-192.
19. Jia X, Guo M, Lyu Y, Qu J, Li D, Guo F (2024) Adaptive Traffic Signal Control Based on Graph Neural Networks and DynamicEntropy-Constrained Soft Actor-Critic. Electronics 13:4794. https://doi.org/10.3390/electronics13234794
20. Jiang J, Dun C, Huang T, Lu Z (2018) Graph convolutional reinforcement learning. https://doi.org/10.48550/ARXIV.1810.09202
21. Komarovsky S, Haddad J (2025) Spatio-temporal Graph Convolutional Neural Network for traffic signal prediction in largescale urban networks. Transp Res Interdisciplinary Perspect 32:101482. https://doi.org/10.1016/j.trip.2025.101482
22. Koonce P (2008) Traffic signal timing manual. Federal Highway Administration, United States
23. Krajzewicz D, Erdmann J, Behrisch M, Bieker L (2012) Recent development and applications of SUMO-Simulation of Urban MObility. Int J Adv Syst Measurements 5
24. Li L, Lv Y, Wang F-Y (2016) Traffic signal timing via deep reinforcement learning. IEEE/CAA J Autom Sinica 3:247-254. https://doi.org/10.1109/jas.2016.7508798
25. Li R, Zhu J, Huang J, Zhao Z, Zhang H (2025) Topology-assisted spatio-temporal pattern disentangling for scalable MARL in large-scale. Autonomous Traffic Control https://doi.org/10.4855 0/ARXIV.2506.12453
26. Li X, Li J, Shi H (2023) A multi-agent reinforcement learning method with curriculum transfer for large-scale dynamic traffic signal control. Appl Intell 53:21433-21447. https://doi.org/10.10 07/s10489-023-04652-y
27. Liang X, Du X, Wang G, Han Z (2019) A Deep Reinforcement Learning Network for Traffic Light Cycle Control. IEEE Trans Veh Technol 68:1243-1253. https://doi.org/10.1109/TVT.2018.2 890726
28. Liu Y, Liang J, Zhang Y, Gong P, Luo G, Yuan Q, Li J (2025) GlobalLight: Exploring global influence in multi-agent deep reinforcement learning for large-scale traffic signal control. Neurocomputing 637:130065. https://doi.org/10.1016/j.neucom.2025.130065
29. Lowe R, Wu Y, Tamar A, Harb J, Abbeel OP, Mordatch I (2017) Multi-agent actor-critic for mixed cooperative-competitive environments. Adv Neural Inform Process Syst 30
30. Ma T, Peng K, Rong H, Qian Y, Al-Nabhan N (2024) Hierarchical Coordination Multi-Agent Reinforcement Learning With SpatioTemporal Abstraction. IEEE Trans Emerg Top Comput Intell 8:533-547. https://doi.org/10.1109/tetci.2023.3309738
31. Michailidis P, Michailidis I, Lazaridis CR, Kosmatopoulos E (2025) Traffic Signal Control via Reinforcement Learning: A Review on Applications and Innovations. Infrastructures 10:114. https://doi.org/10.3390/infrastructures10050114
32. Mnih V, Kavukcuoglu K, Silver D, Rusu AA, Veness J, Bellemare MG, Graves A, Riedmiller M, Fidjeland AK, Ostrovski G, Petersen S, Beattie C, Sadik A, Antonoglou I, King H, Kumaran D, Wierstra D, Legg S, Hassabis D (2015) Human-level control through deep reinforcement learning. Nature 518:529-533. https://doi.org/10.1038/nature14236
33. Nguyen D-D, Nguyen T-L (2026) Multi-Agent reinforcement learning for low-Level decentralized control of robot manipulators with strong probing noise policies. Results Eng 29:109686. https://doi.org/10.1016/j.rineng.2026.109686
34. Qiao Z, Muelling K, Dolan JM, Palanisamy P, Mudalige P (2018) Automatically Generated Curriculum based Reinforcement Learning for Autonomous Vehicles in Urban Environment, in: 2018 IEEE Intelligent Vehicles Symposium (IV). Presented at the 2018 IEEE Intelligent Vehicles Symposium (IV), IEEE, Changshu, pp. 1233-1238. https://doi.org/10.1109/ivs.2018.8500603
35. Robertson DI, Bretherton RD (1991) Optimizing networks of traffic signals in real time-the SCOOT method. IEEE Trans Veh Technol 40:11-15. https://doi.org/10.1109/25.69966
36. Schulman J, Wolski F, Dhariwal P, Radford A, Klimov O (2017) Proximal Policy Optimization Algorithms. https://doi.org/10.485 50/arXiv.1707.06347

37. Shang J, Meng S, Hou J, Zhao X, Zhou X, Jiang R, Qi L, Li Q (2025) Graph-Based Cooperation Multiagent Reinforcement Learning for Intelligent Traffic Signal Control. IEEE Internet Things J 12:14362-14374. https://doi.org/10.1109/jiot.2025.3525640
38. Sims AG, Dobinson KW (1980) The Sydney coordinated adaptive traffic (SCAT) system philosophy and benefits. IEEE Trans Veh Technol 29:130-137. https://doi.org/10.1109/T-VT.1980.23833
39. Sukhbaatar S, Fergus R (2016) Learning multiagent communication with backpropagation. Adv Neural Inform Process Syst
40. Tang H, Hao J, Lv T, Chen Y, Zhang Z, Jia H, Ren C, Zheng Y, Meng Z, Fan C, Wang L (2018) Hierarchical deep multiagent reinforcement learning with temporal abstraction. https://doi.org/10.48550/ARXIV.1809.09332
41. Van der Pol E, Oliehoek FA (2016) Coordinated deep reinforcement learners for traffic light control. Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016), 1
42. Varaiya P (2013) The Max-Pressure Controller for Arbitrary Networks of Signalized Intersections, in: Complex Networks and Dynamic Systems. Springer New York, pp. 27-66
43. Wang M, Wu L, Li M, Wu D, Shi X, Ma C (2022) Meta-learning based spatial-temporal graph attention network for traffic signal control. Knowl Based Syst 250:109166. https://doi.org/10.1016/j .knosys.2022.109166
44. Wei H, Chen C, Zheng G, Wu K, Gayah V, Xu K, Li Z (2019a) PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network, in: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining - KDD '19. Presented at the the 25th ACM SIGKDD International Conference, ACM Press, Anchorage, AK, USA, pp. 1290-1298. https://doi.org/10.1145/3292500.3330949
45. Wei H, Li Z, Xu N, Zhang H, Zheng G, Zang X, Chen C, Zhang W, Zhu Y, Xu K (2019b) CoLight: Learning Network-level Cooperation for Traffic Signal Control, in: Proceedings of the 28th ACM International Conference on Information and Knowledge Management - CIKM '19. Presented at the the 28th ACM International Conference, ACM Press, Beijing, China, pp. 1913-1922. https://doi.org/10.1145/3357384.3357902
46. Wei H, Zheng G, Gayah V, Li Z (2021) Recent Advances in Reinforcement Learning for Traffic Signal Control: A Survey of Models and Evaluation. SIGKDD Explor Newsl 22:12-18. https://doi .org/10.1145/3447556.3447565
47. Wei H, Zheng G, Yao H, Li Z (2018) IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control, in: Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining. Presented at the KDD '18: The 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, ACM, London United Kingdom, pp. 2496-2505. https://doi.org/10.1145/32 19819.3220096
48. Yang G, Wen X, Chen F (2025) Multi-Agent Deep Reinforcement Learning with Graph Attention Network for Traffic Signal Control in Multiple-Intersection Urban Areas. Transp Res Record: JTransp Res Board 2679:880-898. https://doi.org/10.1177/036119 81241297979
49. Yousefzadeh N, Sengupta R, Karnati Y, Rangarajan A, Ranka S (2025) Graph Attention Network for Lane-Wise and Topology-Invariant Intersection Traffic Simulation. IEEE Trans Intell Transp Syst 26:5082-5093. https://doi.org/10.1109/tits.2025.3546810
50. YU C, Velu A, Vinitsky E, Gao J, Wang Y, Bayen A, WU Y (2022) The surprising effectiveness of ppo in cooperative multi-agent games. Adv Neural Inf Process Syst 35:24611-24624
51. Zai W, Yang D (2023) Improved Deep Reinforcement Learning for Intelligent Traffic Signal Control Using ECA_LSTM Network. Sustainability 15:13668. https://doi.org/10.3390/su 151813668
52. Zang X, Yao H, Zheng G, Xu N, Xu K, Li Z (2020) MetaLight: Value-Based Meta-Reinforcement Learning for Traffic Signal Control. AAAI 34:1153-1160. https://doi.org/10.1609/aaai.v34i 01.5467
53. Zhang H, Feng S, Liu C, Ding Y, Zhu Y, Zhou Z, Zhang W, Yu Y, Jin H, Li Z (2019) CityFlow: A multi-agent reinforcement learning environment for large scale city traffic scenario. World Wide Web Conf - WWW '19 3620-3624. https://doi.org/10.1145/3308 558.3314139
54. Zhang Y, Goel H, Li P, Damani M, Chinchali S, Sartoretti G (2025) CoordLight: Learning Decentralized Coordination for Network-Wide Traffic Signal Control. IEEE Trans Intell Transp Syst 26:8034-8049. https://doi.org/10.1109/tits.2025.3546261
55. Zhang Y, Yu Z, Zhang J, Wang L, Luan TH, Guo B, Yuen C (2024) Learning Decentralized Traffic Signal Controllers With MultiAgent Graph Reinforcement Learning. IEEE Trans Mob Comput 23:7180-7195. https://doi.org/10.1109/tmc.2023.3332081
56. Zhang Z, Yang J, Zha H (2019) Integrating independent and centralized multi-agent reinforcement learning for traffic signal network optimization. https://doi.org/10.48550/ARXIV.1909.10651
57. Zhao H, Luo J, Xing Z (2024) Graph attention network-based multi-agent reinforcement learning for traffic signal priority control, in: 2024 China Automation Congress (CAC). Presented at the 2024 China Automation Congress (CAC), IEEE, Qingdao, China, pp. 3703-3708. https://doi.org/10.1109/cac63892.2024.1 0864521
58. Zhu J, Ma C, Shi Y, Yang Y, Guo Y, Yang X (2025) Asynchronous decentralized traffic signal coordinated control in urban road network. Comput aided Civil Eng 40:895-916. https://doi.org/10.11 11/mice. 13362

Publisher's note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

Springer Nature or its licensor (e.g. a society or other partner) holds exclusive rights to this article under a publishing agreement with the author(s) or other rightsholder(s); author self-archiving of the accepted manuscript version of this article is solely governed by the terms of such publishing agreement and applicable law.


[^0]:    Tarek Amine Haddad
    tarek.haddad@hns-re2sd.dz
    Abdessalam Hattab
    a.hattab@univ-batna2.dz
    ${ }^{1}$ LEREESI Laboratory, Higher National School of Renewable Energies, Environment \& Sustainable Development, Batna 05078, Algeria
    ${ }^{2}$ LaSTIC laboratory, Department of Computer Science, University of Batna2, Batna 05078, Algeria
