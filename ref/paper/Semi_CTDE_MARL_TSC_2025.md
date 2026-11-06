# A Semi Centralized Training Decentralized Execution Architecture for Multi-Agent Deep Reinforcement Learning in Traffic Signal Control 

Arash Rezaali ${ }^{a, 1}$, Pouria Yazdani ${ }^{a, 1}$ and Monireh Abdoos ${ }^{a, *}$<br>${ }^{a}$ Faculty of Computer Science and Engineering, Shahid Beheshti University, Tehran, Iran

## ARTICLE INFO

Keywords:
Adaptive Traffic Signal Control
Multi-Agent Systems
Deep Reinforcement Learning
Semi Centralized Training
Decentralized Execution


#### Abstract

Multi-agent reinforcement learning (MARL) has emerged as a promising paradigm for adaptive traffic signal control (ATSC) of multiple intersections. Existing approaches typically follow either a fully centralized or a fully decentralized design. Fully centralized approaches suffer from the curse of dimensionality, and reliance on a single learning server, whereas purely decentralized approaches operate under severe partial observability and lack explicit coordination resulting in suboptimal performance. These limitations motivate region-based MARL, where the network is partitioned into smaller, tightly Interdependent intersections that form regions, and training is organized around these regions. This paper introduces a Semi-Centralized Training, Decentralized Execution (SEMI-CTDE) architecture for multi intersection ATSC. Within each region, SEMI-CTDE performs centralized training with regional parameter sharing and employs composite state and reward formulations that jointly encode local and regional information. The architecture is highly transferable across different policy backbones and state-reward instantiations. Building on this architecture, we implement two models with distinct design objectives. A multi-perspective experimental analysis of the two implemented SEMI-CTDE-based models covering ablations of the architecture's core elements including rule based and fully decentralized baselines shows that they achieve consistently superior performance and remain effective across a wide range of traffic densities and distributions.


## 1. Introduction

Traffic congestion is a major and complex challenge for cities worldwide with the rapid growth of urbanization and vehicle ownership. Studies show that heavy traffic conditions raise fuel consumption and increase commute times (Yang et al., 2023). For instance, according to the 2024 INRIX Global Traffic Scorecard, individual commuters in Istanbul, New York City, and Chicago experienced total annual delay of about 105, 102, and 102 hours, respectively, underscoring the magnitude of intersection-driven delays in major metros (INRIX). In urban road networks, currently implemented signal control policies at signalized intersections are often inefficient, making them a major source of congestion, increased delays, queues, and elevated vehicle emissions (Eom and Kim, 2020).

Reinforcement learning (RL) has become a standard solution for adaptive traffic signal control (ATSC), controlling phase selection and timing as a sequential decision problem that optimizes long-horizon objectives such as delay, throughput, and emissions under nonstationary demand (Yau et al., 2017). Deep RL (DRL) extends this approach by using function approximation to digest rich state representations, ranging from detector queues to trajectories and graphstructured networks. This capability enables the implementation of policies that generalize across varying traffic flows and network topologies (Zhao et al., 2024). Collectively, this body of work motivates moving beyond single-intersection

[^0]controllers toward coordinated, network-level solutions and setting the stage for multi-agent formulations.

Multi-agent deep reinforcement learning (MADRL) (Hu et al., 2024) models each intersection as an intelligent agent. This allows the policies to adapt to local, nonstationary demand. Additionally, it learns coordination mechanisms across the network. MADRL is particularly well-suited for ATSC because intersections act as distributed decision makers. Their actions jointly shape traffic flow and dynamics throughout the network, which propagate benefits downstream. By enabling jointly coordinated actions among neighboring agents, MADRL captures the interdependent structure of real networks more accurately than Independent RL (IRL) formulations (Liang et al., 2025).

However, applying MADRL to traffic networks presents several key challenges. Traffic flow dynamics are inherently interdependent, as the chosen action of an agent at one intersection influences the traffic congestion at neighboring intersections. This results in cascade effect, where the queue discharge from one intersection becomes the inflow for downstream intersections. This interaction creates complex spatial-temporal dependencies across the entire network. If each agent optimizes signal timings independently, it can lead to suboptimal or even adverse emergent behaviors (e.g., one intersection starving its neighbors or causing spillback). The multi-agent setting is partially observable from any single intersection's perspective. Each agent has a limited local view, and the environment's dynamics become non-stationary as all agents learn concurrently. Ideally, a fully centralized controller would coordinate all intersections jointly, explicitly accounting for the state and flows of every other agent to optimize global performance (Casas,
2017). Yet in practice it is computationally intractable and not scalable at city scale due to the huge joint state and action spaces. It also imposes significant latency and communication overhead (Chu et al., 2020). Conversely, a purely decentralized approach where each traffic light learns on its own lacks global optimality and may fail to resolve traffic network-level congestion patterns (Bao et al., 2023). In summary, pure centralized and pure decentralized solutions each have drawbacks. This observation has driven researchers towards hybrid approaches that balance coordination and scalability, namely distributed-training decentralized-execution frameworks, covering a spectrum of training paradigms that vary in their degree of centralization, from fully centralized to fully decentralized (Noaeen et al., 2022; Saadi et al., 2025).

Among these, region-based multi-agent approaches have gained attention as a practical compromise between fully centralized and fully decentralized control. Partitioning a large network into smaller regions of closely interacting intersections, can reduce complexity and improve local coordination. Recent studies have shown that dividing a traffic network into strongly interdependent regions and solving regional sub-problems can significantly speed up learning and improve performance compared to tackling the entire traffic network as one problem (Li et al., 2024). Within these set of approaches, the joint design of state and reward is essential for region-based multi-agent approaches because each intersection must reason along two complementary perspectives: a local context (e.g., approach-level queues) and a region context that abstracts interdependent dynamics across same-region neighbors.

Our research thoroughly investigates how a region-based MADRL architecture can operate effectively under this joint design while avoiding the drawbacks of fully centralized and fully decentralized training paradigms. We argue that partitioning the traffic network into tightly interdependent regions of intersections and then applying centralized learning within each region using composite states that capture both local and regional information, and composite rewards that jointly optimize local throughput and regional coordination substantially enhances overall traffic flow efficiency in urban networks. To make these ideas practical, we propose a structured architecture that generalizes across alternative instantiations, allowing regional based methods to be implemented with different policy backbones and state and reward definitions. We refer to this architecture as SEMI-CTDE : Semi-Centralized Training, Decentralized Execution, which we primarily study in the context of urban traffic signal control.

This paper's main contributions are summarized as follows:

- Modular SEMI-CTDE architecture using MADRL. We propose a region-based SEMI-CTDE architecture for TSC that jointly designs composite state and reward definitions together with their dedicated featureblocks, ensuring that both local and regional aspects of traffic dynamics are captured. The architecture is highly transferable, allowing different policy backbones, feature extraction methods, and region formation algorithms to be substituted without changing the underlying conceptual design.
- Two realized implementations. We instantiate the proposed architecture in two models with distinct design in regional objectives, providing concrete examples of how the SEMI-CTDE architecture can be applied in practice.
- Comprehensive and multi-perspective experiments. Core principles of the proposed architecture are assessed through targeted ablation studies and evaluations across diverse traffic conditions, yielding clear relationships between region partitioning, composite state/reward design and different design objectives under varying demand conditions.

## 2. Related Works

RL and MARL have been applied in addressing ATSC problems in recent years, due to their strong empirical performance, and ability to adapt to diverse traffic conditions (Yau et al., 2017). The review in this section begins with RL methods designed for single-intersection environments. Then it transitions to multi-intersection networks, covering both centralized and decentralized MARL for ATSC. We further review methods for extracting regions from urban traffic networks and survey region-based MARL frameworks proposed for adaptive traffic signal control.

### 2.1. Reinforcement Learning for Traffic Signal control

Early work on ATSC model a single intersection as a Markov Decision Process and applied tabular RL, most notably Q-learning (Watkins and Dayan, 1992), to learn mappings from compact state descriptors (e.g., current phase and approach queues) to discrete phase-change actions through trial and error (Abdulhai et al., 2003). While these methods demonstrated that RL can outperform fixed-time and actuated control in simulation, they relied on coarse state discretization, small action spaces, and carefully engineered features. As a result, these methods cannot adequately represent rich state spaces, generalize across different traffic conditions, and scale effectively as the number of phases and lanes increases (Noaeen et al., 2022).

DRL approaches for single-intersection control address many of these limitations by learning value or policy approximators over higher-dimensional representations (Rasheed et al., 2020). The method proposed in Liang et al. (2019) formulates the intersection as a grid-based state constructed from sensor data and use a dueling double-DQN with prioritized replay to adapt cycle lengths and phase durations, achieving lower delay and shorter queues than classical plans. In Ault et al. (2020), an interpretable DRL-based
precedence-function controller and three DQN variants that tune a polynomial control function is developed, showing that such a regulatable policy can match DNN-based controllers. These works illustrate how DRL can exploit richer state spaces with consistent reward function formulations and more expressive policies than tabular RL. This domain has been widely studied and surveyed in recent years (Zhao et al., 2024; Saadi et al., 2025; Bouktif et al., 2023). While single-intersection RL controllers can improve local performance, real-world urban networks invariably include multiple interacting intersections whose dynamics are mutually dependent, making multi-agent RL formulations essential for capturing these dependencies and coordinating control decisions across the network.

### 2.2. Multi-Agent Deep Reinforcement Learning

For multi-intersection adaptive control, the most direct extension of single-agent DRL is to treat the whole network as a single global agent, yielding a centralized-training centralized-execution (CTCE) paradigm. In this setting a single deep network receives a global state that aggregates measurements from all intersections and outputs a joint action vector specifying the signal timings network-wide. A representative example is the spatial-temporal DRL model of Yi et al. (2022), which encodes the entire network's traffic conditions into a spatio-temporal feature representation and computes signal plans for all junctions within one centralized controller. Such CTCE paradigm can in principle exploit global information to coordinate signals, but they quickly encounter the curse of dimensionality in both the state and action spaces as the network grows.

To improve scalability while retaining some form of centralized guidance, many recent works adopt a centralizedtraining-decentralized-execution (CTDE) paradigm, where each intersection is an agent with its own policy, but training is assisted by a centralized critic or server. One area of study employs global critics or value-decomposition structures: for example, in Bie et al. (2024), a collaborative MARL method is proposed with a spatio-temporal graph attention network and value decomposition to learn a joint value function over heterogeneous intersections with decentralized policies at execution time; and Song et al. (2024) use a counterfactual multi-agent actor-critic approach in which a centralized critic leverages joint observations to compute counterfactual advantages for each intersection actor. Another area introduces explicit parameter-server or federated mechanisms: Ren et al. (2024) propose a two-layer coordinated RL approach where local agents send experience to a central learner that optimizes a coordination policy and broadcasts updated parameters back to the intersections, while Li et al. (2025) design a federated DRL framework in which intersection agents periodically upload locally trained models to a central server for aggregation and then receive a global model for continued training and decentralized execution. Other CTDE approaches emphasize neighborhood structure in the agent design: Cai et al. (2025) models each intersection as an interpretable multi-agent RL controller that conditions on local and neighboring information, yet still relies on a central learner that aggregates experience across agents during training while policies are executed locally at each intersection.

A third paradigm pursues fully decentralized training and execution (DTDE), where there is no central critic or server and both learning and control are carried out in a distributed manner. Early work by Abdoos et al. (2011) applies independent multi-agent Q-learning, training a separate tabular Q-learner at each intersection using only local state and reward, without any explicit coordination mechanism. More recent methods introduce local cooperation via peerto-peer communication or consensus: Liu and Ding (2022) propose a distributed DRL method in which each intersection trains a local deep controller and uses a consensus algorithm over the communication graph to align policies without a central learner; Liu et al. (2025)'s decentralized neighboring information fusion (D-NIF) algorithm further develops this idea by letting agents fuse neighbors' information and exchange parameters through an extra-gradient consensus step, achieving both decentralized modeling and decentralized distributed training; and Wu et al. (2020) design a multi-agent DRL method for urban traffic light control in networks where controllers are deployed at intersections and coordinate via local information exchange within the communication network, again without a global training server. Together, these CTCE, CTDE, and DTDE intersection-level MARL paradigms illustrate the spectrum from fully centralized to fully decentralized designs, and motivate region-level MARL architectures that seek a middle ground between global coordination and scalability.

### 2.3. Region-based MARL for TSC

Region-based MARL approaches extend these ideas by introducing an intermediate spatial scale: instead of controlling each intersection independently or aggregating the whole network into a single agent, the network is partitioned into regions of tightly interdependent intersections and RL controllers are defined at the region level. The effectiveness of such approaches depends critically on how these regions are constructed. Beyond the RL literature, several works in traffic networks have studied how to partition heterogeneous networks into internally homogeneous, strongly interacting regions; for example Saeedmanesh and Geroliminis (2016) propose a clustering procedure that groups links into macroscopic-fundamental-diagram-consistent regions based on directional flow patterns, while Xing et al. (2022) design a dynamic regional partitioning method for active traffic control that updates control subareas according to evolving congestion and correlation patterns. These ideas motivate the use of data-driven zoning as a basis for regionlevel reinforcement learning.

One set of approaches keep a largely centralized perspective and uses regions primarily as a decomposition of the global problem. The CODER framework of Tan et al.
(2020) partitions a large traffic grid into several subregions with identical topology, trains a DRL agent for each subregion, and then introduces a centralized global agent that aggregates regional value estimates into a single global $Q$ function from which the joint action over all regions is selected. Training and execution therefore still pass through a global coordinator, and the region abstraction mainly serves to reduce the dimensionality and facilitate reuse of subregion policies rather than to fully decentralize control.

In contrast, region-level CTDE methods assign a distinct learning agent to each region and rely on centralized or shared components only during training. RegionSTLight (Li et al., 2024) derives a regional multi-agent Q-learning framework in which the global $Q$-value is decomposed into a sum of regional $Q$-values and combines this with a dynamic zoning algorithm that groups intersections into strongly interdependent regions on the basis of real-time link flow densities; a lightweight spatio-temporal fusion network encodes intraregion interactions, while the value-decomposition structure provides centralized guidance during training and execution remains distributed across regions. Building on these methods, Gu et al. (2025) augment regional MARL architectures such as RegionLight and Regional-DRL with GA2 communication modules that aggregate macro- and microlevel traffic states across regions; although control actions are executed by regional agents, parameter updates depend on globally aggregated information, preserving the CTDE character at the region scale.

Several region-level DTDE approaches push decentralization further by letting each region learn independently from its own experience. The fuzzy-graph method of Abdoos (2021) first extracts correlated sets of intersections as regions using an $\alpha$-cut on a fuzzy relation graph and then learns a single Q-learning controller per region on regional states and rewards, without any global critic. RegionLight (Gu et al., 2024) formulates a constrained network-partitioning problem that produces star-topology regions and trains an adaptive deep RL controller in each region independently, while (Lu et al., 2025) employ a regional soft actor-critic approach in a connected-vehicle environment where SAC agents control predefined regions using local and neighboring information. Together, these works show that region-based MARL can be realized along the same CTCE-CTDE-DTDE spectrum as intersection-level methods, while region formation and region-level state and reward design play a central role in balancing scalability, decentralization, and coordination.

Overall, the literature shows that, despite substantial progress, there is still no unified, region-centric MADRL architecture that effectively balances coordination, scalability, and practical deployability for urban TSC. These gaps motivate us to develop and empirically test a SEMICTDE architecture that is explicitly region-centric, couples principled region formation with jointly designed composite state and reward representations, and centralizes learning only within tightly interdependent regions while preserving decentralized execution at the intersection level.

Table 1
Summary of key notations.
| Notation | Description |
| :--- | :--- |
| $I$ | Set of all intersection agents in the network |
| $R_{k}$ | Region $k$ |
| $\mathcal{R}(i)$ | Region-assignment mapping for intersection agent $i$ |
| $K$ | Number of regions in the partition |
| $U$ | Set of regional agent sets |
| $U_{k}$ | Set of regional agents associated with region $k$ |
| $u_{i}$ | Regional agent assigned to intersection agent $i$ |
| $\mathcal{A}^{G}$ | Global action space |
| $\mathcal{A}_{i}$ | Admissible action set of intersection agent $i$ |
| $a^{(n)}$ | Action of intersection agent $i$ at decision step $n$ |
| $t_{i}^{(n)}$ | Time of the $n$-th decision at intersection agent $i$ |
| $S_{i}$ | State space of intersection agent $i$ |
| $r_{i}\left(t_{i}^{(n)}\right)$ | Reward assigned to intersection agent $i$ at decision step $n$ |
| $s^{\text {local }}$ | Local component of composite state at intersection agent $i$ |
| $s^{\text {regional }}$ | Regional component of composite state at intersection agent $i$ |
| $\boldsymbol{\phi}_{i}^{p}$ | Local phase context feature at intersection agent $i$ |
| $\boldsymbol{\phi}_{i}^{t}$ | Local throughput feature at intersection agent $i$ |
| $\boldsymbol{\phi}_{i}^{s}$ | Local spatial feature at intersection agent $i$ |
| $\boldsymbol{\psi}_{i}^{p}$ | Regional phase context feature at intersection agent $i$ |
| $\boldsymbol{\psi}_{i}^{t}$ | Regional throughput feature at intersection agent $i$ |
| $\boldsymbol{\psi}_{i}^{s}$ | Regional spatial feature at intersection agent $i$ |
| $r_{i}^{\text {local }}\left(t_{i}^{(n)}\right)$ | Local reward term of intersection agent $i$ at decision step $n$ |
| $r_{i}^{\text {regional }}\left(t_{i}^{(n)}\right)$ | Regional reward term of intersection agent $i$ at decision step $n$ |
| $\beta_{\mathcal{R}(i)}$ | Weight on $r_{i}^{\text {local }}$ in region $\mathcal{R}(i)$ |
| $1-\beta_{\mathcal{R}(i)}$ | Weight on $r_{i}^{\text {regional }}$ in region $\mathcal{R}(i)$ |
| $\mathcal{D}_{R_{k}}$ | Region-level shared replay memory for region $R_{k}$ |
| $\theta_{k}$ | Parameters of the regional DDQN for region $R_{k}$ |
| $\bar{\theta}_{k}$ | Target-network parameters of the regional DDQN for region $R_{k}$ |
| $\mathcal{E}_{R(i)}$ | Set of all approaches belonging to region $\mathcal{R}(i)$ |
| $\tau$ | Spillback threshold for halted vehicles on an approach |
| $\mathcal{E}^{\text {boundary }}$ | Set of boundary approaches of $\mathcal{R}(i)$ |
| $N_{i}^{\text {hop }}$ | Ordered set of directional OneHop neighbors of intersection agent $i$ |
| $g_{s}$ | Short green phase duration |
| $g_{l}$ | Long green phase duration |


## 3. Problem Definition

In this section, we outline RL-based modeling of TSC and then establish the problem formulation for region-based MARL in TSC. Key notations used throughout this paper are summarized in Table 1.

### 3.1. RL-based Modeling of Traffic Signal Control Problem

A standard way to model the problem of ATSC is to model each signalized intersection as a Markov Decision Process (MDP) that repeatedly maps observed traffic conditions into signal control actions. Formally, at each decision time $t$, an intersection $i$ is represented as ( $s_{t}, a_{t}, P, r_{t}, \gamma$ ): the state $s_{t} \in S$ captures local traffic conditions that are sufficient to approximate the Markov property (Sutton and Barto, 2018); the action $a_{t} \in \mathcal{A}$ selects the next admissible signal operation; the transition function $P\left(s_{t+1} \mid s_{t}, a_{t}\right)$ is determined by stochastic arrivals and network flow dynamics; and the reward $r_{t}=r\left(s_{t}, a_{t}\right)$ reflects objectives such as reducing delay and queues.

The control goal is to choose a policy $\pi(a \mid s)$ that maximizes the expected discounted return:

$$
J(\pi)=\mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^{t} r\left(s_{t}, a_{t}\right)\right], \quad \gamma \in(0,1),
$$

where the expectation is taken over trajectories generated by $s_{t+1} \sim P\left(\cdot \mid s_{t}, a_{t}\right)$ and $a_{t} \sim \pi\left(\cdot \mid s_{t}\right)$. Here, the discount factor $\gamma$ down-weights future rewards, induces an
effective horizon $H_{\text {eff }} \approx(1-\gamma)^{-1}$, and (for $0<\gamma<1$ ) makes the Bellman operator a contraction. Choosing $\gamma$ close to 1 emphasizes long-term congestion mitigation, whereas smaller $\gamma$ prioritizes immediate delay reductions.

This formulation captures the core tension in TSC. Phase decisions at each step affect not only instantaneous delay but also future congestion through $P$ and $\gamma$. Modeling each intersection as an MDP thus provides a principled foundation to reason about sequential trade-offs under uncertainty.

Q-learning (Watkins and Dayan, 1992) is a method that implements the objective in Eq. (1) by learning the optimal action-value function $Q^{*}(s, a)$ directly. Given Eq. (1), value functions satisfy the Bellman relations:

$$
\begin{aligned}
V^{\pi}(s) & =\mathbb{E}\left[r(s, a)+\gamma V^{\pi}\left(s^{\prime}\right) \mid s\right] \\
Q^{\pi}(s, a) & =\mathbb{E}\left[r(s, a)+\gamma \mathbb{E}_{a^{\prime} \sim \pi\left(\cdot \mid s^{\prime}\right)} Q^{\pi}\left(s^{\prime}, a^{\prime}\right)\right]
\end{aligned}
$$

Here, $V^{\pi}(s)$ is the state-value under policy $\pi$, and $Q^{\pi}(s, a)$ is the action-value; $r(s, a)$ is the instantaneous or delayed reward obtained when the agent takes action $a$ after observing state $s ; s^{\prime}$ denotes the next observation/state; and the nested expectation $\mathbb{E}_{a^{\prime} \sim \pi\left(\cdot \mid s^{\prime}\right)}$ expresses that the next action is chosen according to policy $\pi$. The outer expectation is with respect to the stochastic transition $s^{\prime} \sim P(\cdot \mid s, a)$. The optimal counterpart obeys the Bellman optimality equation:

$$
Q^{*}(s, a)=\mathbb{E}\left[r(s, a)+\gamma \max _{a^{\prime} \in \mathcal{A}} Q^{*}\left(s^{\prime}, a^{\prime}\right)\right] .
$$

Q-learning updates a tabular estimate toward this fixed point using sampled transitions $\left(s_{t}, a_{t}, r_{t}, s_{t+1}\right)$ :

$$
\begin{aligned}
& Q_{t+1}\left(s_{t}, a_{t}\right) \leftarrow Q_{t}\left(s_{t}, a_{t}\right)+\eta \delta_{t} \\
& \delta_{t}=r_{t}+\gamma \max _{a^{\prime} \in \mathcal{A}} Q_{t}\left(s_{t+1}, a^{\prime}\right)-Q_{t}\left(s_{t}, a_{t}\right)
\end{aligned}
$$

where $\delta_{t}$ is the temporal-difference (TD) error between the target and current estimate; $\eta \in(0,1]$ is the learning rate; and $\left(s_{t}, a_{t}, r_{t}, s_{t+1}\right)$ are sampled by the agent while interacting with the environment; action selection balances exploration and exploitation via an $\varepsilon$-greedy policy (Watkins and Dayan, 1992).

This approach directly yields a control law $\pi(s)=$ $\arg \max _{a} Q_{t}(s, a)$ from experiences, but a tabular $Q$ scales as $\mathcal{O}(|S||\mathcal{A}|)$ and cannot generalize across large, continuous, or high-dimensional descriptions of traffic states-typical in TSC.

Deep Q-learning (DQN) (Mnih et al., 2015) addresses this by approximating $Q(s, a)$ with a neural network $Q_{\theta}(s, a)$ and minimizing a temporal-difference regression loss over mini-batches drawn from an experience replay memory $\mathcal{D}$ :

$$
\begin{aligned}
& \mathcal{L}(\theta)=\mathbb{E}_{\left(s, a, r, s^{\prime}\right) \sim \mathcal{D}}\left[\left(y-Q_{\theta}(s, a)\right)^{2}\right] \\
& y=r+\gamma \max _{a^{\prime} \in \mathcal{A}} Q_{\bar{\theta}}\left(s^{\prime}, a^{\prime}\right)
\end{aligned}
$$

Here, $Q_{\theta}$, represents the Q network and is a trainable parametric approximator whose weights $\theta$ are updated via stochastic gradient steps to minimize $\mathcal{L}(\theta) ; \mathcal{D}$ stores past experiences to decorrelate samples; $\mathcal{L}(\theta)$ is the mean-squared TD loss; $Q_{\bar{\theta}}$ is a slowly updated target network which is a lagged copy of $Q_{\theta}$, used solely to compute the bootstrapped target $y$; the online network $Q_{\theta}$ produces the prediction being trained. In practice, its parameters are copied from the online network at fixed intervals ( $\bar{\theta} \leftarrow \theta$ every $C$ training steps). Finally, $y$ is the one-step TD target computed from the next observation $s^{\prime}$ using this fixed snapshot $Q_{\bar{\theta}}$.
To reduce the overestimation bias of the max operator, Double DQN (DDQN) (van Hasselt et al., 2016) decouples action selection and evaluation in the target:

$$
y_{\mathrm{DDQN}}=r+\gamma Q_{\bar{\theta}}\left(s^{\prime}, \arg \max _{a^{\prime} \in \mathcal{A}} Q_{\theta}\left(s^{\prime}, a^{\prime}\right)\right) .
$$

In this target, the next action is selected by the online network $Q_{\theta}$ but evaluated by the target network $Q_{\bar{\theta}}$, which mitigates the positive bias.

With these components-function approximation for scalability, replay memory for decorrelation, and target networks (plus DDQN) for bias/variance control-value-based DRL retains the experience-driven character of Q-learning while making it practical for the rich state representations encountered in traffic signal control (Rasheed et al., 2020).

### 3.2. Region-based MARL for Traffic Signal Control

We model urban traffic signal control as a multi-agent decision process in which multiple intersections act concurrently and are organized into regions that capture tightly interdependent behavior. Here, we provide this formulation to fix the core entities, notation that will carry through the rest of the paper.

Regional Agent. In our formulation we distinguish the learning module from the physical signal controller. A regional agent refers to the decision-making model parameterized by a DDQN, as introduced in §3.1. This DDQN represents a policy that maps an observed state to action values. In other words, the agent is the learner: it is the function approximator that is optimized during training.

Intersection Agent. An intersection agent is an individual signalized intersection that executes control within the traffic environment. At each control step, the intersection agent observes its own traffic conditions, encodes them as a state vector, and queries the DDQN policy associated with it to obtain and perform the next admissible signal operation. Intersection agents are heterogeneous. To better reflect real urban networks, we include both cross-intersection and Tintersection with their variants, which are depicted in Fig. 1; these geometries admit different non-conflicting movements and therefore expose different admissible actions. This geometric structure also influences how features are presented in their state representation when it queries a regional agent. As a result, multiple distinct intersection agents (with different

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-06.jpg?height=1042&width=790&top_left_y=181&top_left_x=196)
Figure 1: Representative intersection topologies considered. (a): Cross-Intersection with all approaches present. (b-e): Different geometries of T-Intersections in the network.

layouts and feasible phase sets) can be served by the same regional agent, while still behaving in a coordinated manner.

Region. A region $R$ is a set of intersection agents whose behaviors are strongly interconnected: queues, spillback, and discharge at one intersection agent can immediately influence its neighbors. In practice, such regions can be derived from high-density corridors, spatial adjacency, or any structural pattern that creates tight mutual dependence. A region is treated as a coordination unit during training, while execution at runtime remains intersection-level. We denote by $\mathcal{R}(i)$ the region-assignment mapping that returns the unique region to which intersection agent $i$ belongs to. The entire traffic network is partitioned into $K$ disjoint regions:

$$
R_{j} \subseteq I, \quad I=\bigcup_{k=1}^{K} R_{k}, \quad R_{j} \cap R_{\ell}=\varnothing \text { for } j \neq \ell
$$

Here, $I$ denotes the set of all intersection agents in the network.

Let $U$ denote the set of all regional agent sets. Each region $R_{k}$ is associated with a regional agent set $U_{k} \in U$, with $\left|U_{k}\right| \geq 1$ (8). $U_{k}$ contains a single shared agent or multiple regional agents. At runtime, each intersection agent $i \in R_{k}$ queries a designated regional agent $u_{i} \in U_{k}$ for control, where $u_{i}$ denotes the regional agent assigned to coordinate control for intersection $i$. The general problem formulation in this setting is depicted in Fig. 2.

$$
U=\bigcup_{k=1}^{K} U_{k}, \quad U_{k} \neq \varnothing
$$

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-06.jpg?height=887&width=749&top_left_y=543&top_left_x=1102)
Figure 2: Region-based MARL for TSC

Action Space. At each decision step $n$, the intersection agent $i$ executes an action $a_{i}^{(n)}$ that selects which signal phase to activate and for how long it will remain active. For a standard cross-intersection, we define four admissible logics: NS_S (north-south through movements only), NS_L (north-south protected left turns), EW_S (east-west through movements only), and EW_L (east-west protected left turns). Each logic can be executed with one of two discrete duration options: a short option of $g_{s}$ seconds or a long option of $g_{l}$ seconds. This yields eight concrete phases (NS_S short, NS_S long, NS_L short, NS_L long, EW_S short, EW_S long, EW_L short, EW_L long) that the policy may select at runtime. The inclusion of multiple duration choices allows the controller to modulate timing granularity without assuming a fixed control interval, making the action space closer to realistic actuated signal practice.

When switching between different phases, a yellow/allred clearance of 3 s is enforced for safety. Transitions that simply continue the same logic at a different duration do not require an intermediate clearance. For T-intersections, which lack one approach of the crossroads, the action space $\mathcal{A}_{i}$ is defined as the feasible subset of these same phases. In other words, each intersection agent's admissible action set $\mathcal{A}_{i}$ is intersection agent-specific and physically valid by

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-07.jpg?height=762&width=816&top_left_y=194&top_left_x=179)
Figure 3: Base geometry and lane indices used to define phases at a standard cross-intersection (cf. Table 2).

Table 2
Global action space $\mathcal{A}^{G}$ for a standard cross-intersection, listing allowed movements per lane. Lanes marked (r) are right-turn only.
| Phase | Served lanes |
| :--- | :--- |
| NS_S short, NS_S long | 1, 2, 7, 8 |
| NS_L short, NS_L long | 1(r), 3, 7(r), 9 |
| EW_S short, EW_S long | 4, 5, 10, 11 |
| EW_L short, EW_L long | 4(r), 6, 10(r), 12 |


construction. We formally define $\mathcal{A}^{G}$ as the global action space and, for each intersection $i$, let $\mathcal{A}_{i} \subseteq \mathcal{A}^{G}$ denote its admissible (topology-valid) action set. Fig. 3 depicts the base geometry and lane indices for a standard fourleg intersection, and Table 2 summarizes the global action space, $\mathcal{A}^{G}$.

Since each logic can be executed with two duration options, we adopt an event-driven schedule. After executing action $a_{i}\left(t_{i}^{(n)}\right)$, the next action occurs when the executed green expires plus any required inter-phase clearance. Where $n \in \mathbb{N}$ indexes the decision steps at intersection agent $i$. Formally:

$$
t_{i}^{(n+1)}=t_{i}^{(n)}+g\left(a_{i}^{(n)}\right)+c\left(a_{i}^{(n-1)}, a_{i}^{(n)}\right) .
$$

where $g(\cdot)$ denotes the selected action's green duration and $c(\cdot, \cdot)$ encodes whether a yellow/all-red clearance is needed when switching the phase.

State. At each decision time $t$, intersection agent $i$ aggregates its observations into a fixed-length state vector $s_{i}^{(t)} \in S_{i} \subseteq \mathbb{R}^{d}$, where $S_{i}$ denotes the state space. This vector is a compact collection of informative traffic-flow features around intersection $i$. The state $s_{i}^{(t)}$ is then provided to the designated regional agent for $\mathcal{R}(i)$, which evaluates the admissible actions in $\mathcal{A}_{i}$ and returns a control decision. During learning, these states serve as the inputs on which the regional agent set is optimized to favor actions that improve long-term network performance.
Reward. At each decision time $t_{i}^{(n)}$, we attribute to intersection agent $i$ a scalar reward $r_{i}\left(t_{i}^{(n)}\right) \in \mathbb{R}$ that reflects the performance delivered at $i$ and $\mathcal{R}(i)$. Because the outcomes of an executed action take effect with latency, this evaluation is computed after a delay and assigned back to the decision taken at $t$. Without committing to a specific shaping, $r_{i}\left(t_{i}^{(n)}\right)$ should be read as an aggregation aligned with congestion mitigation and efficient discharge. The designated regional agent for $i$ uses these delayed rewards along with the observed states and chosen actions to improve decision making for long-horizon performance.

## 4. Approach: Semi-Centralized Training, Decentralized Execution

In this section, we detail our proposed SEMI-CTDE architecture for ATSC.

### 4.1. Region Formation

In the context of optimizing traffic signal control, the formation of regions serves as a critical strategy to enable effective coordination among intersection agents. The primary goal of region formation is to optimize traffic flow by grouping intersections that exhibit strong mutual dependence in their traffic dynamics. This approach is particularly valuable for managing the interdependencies between tightly coupled intersections, where congestion, queues, and spillback at one intersection can significantly affect its neighbors. Without coordinated control, these spatial and temporal interdependencies can result in suboptimal management, leading to increased delays and inefficiencies in traffic flow. By grouping intersections with similar traffic dynamics, regions partition the network into subsets of intersections requiring coordinated control policy.

We adopt the alpha-cut method in fuzzy graphs, as proposed in Abdoos (2021), to partition the network (see Algorithm 1). The traffic network is modeled as a fuzzy graph, where each vertex represents an intersection and edges reflect dependencies based on traffic flow and congestion. The alpha-cut method partitions the graph into regions by selecting a threshold $\alpha$ that defines the strength of interdependence between intersections. The resulting regions, or "correlated agent sets," consist of intersections that are tightly interdependent in terms of traffic dynamics, ensuring that coordination occurs primarily within these regions.

In SEMI-CTDE, regional agents oversee the behavior of intersection agents within their respective regions, so defining regions with these characteristics aligns naturally with this architecture. By facilitating coordinated actions within these regions, SEMI-CTDE builds on meaningful regional formation to improve traffic management and help to

```
Algorithm 1 Region Formation via Fuzzy Graph \(\alpha\)-Cut
    Inputs: Intersection set \(\mathcal{I}\); simulation horizon \(n\); threshold \(\alpha\).
    Initialization: Define directed graph \(G=(V, E)\) with \(V \leftarrow \mathcal{I}\),
    \(E \leftarrow \emptyset\).
    Warm-up phase: collect congestion data
    for \(t=1\) to \(n\) do
        for all intersection \(i \in \mathcal{I}\) do
            Update cumulative queues on incoming edges of \(i\).
        end for
    end for
    for all intersection \(i \in \mathcal{I}\) do
        queue \((i) \leftarrow\) average queue length on incoming edges of \(i\).
    end for
    Graph construction: assign congestion weights to edges
    for all intersection \(i \in \mathcal{I}\) do
        for all downstream intersection \(j\) reachable from \(i\) do
            Add \((i, j)\) to \(E\) with weight \(c_{i j} \leftarrow\) queue \((i)\).
        end for
    end for
    Fuzzy memberships
    for all vertex \(v \in V\) do
        \(\sigma(v) \leftarrow\) avg congestion on incoming edges of \(v\).
    end for
    for all edge \((u, v) \in E\) do
        \(p_{u v} \leftarrow \frac{c(u, v)}{\sum_{j} c(j, v)}\).
        \(\mu(u, v) \leftarrow \min (\sigma(u), \sigma(v)) \cdot p_{u v}\).
    end for
    Apply \(\alpha\)-cut on edges
    for all edge \((u, v) \in E\) do
        if \(\mu(u, v)<\alpha\) then
            Remove edge \((u, v)\) from \(E\).
        end if
    end for
    Region extraction
    Construct undirected graph \(G_{\alpha}\) from \(G\) by keeping only edges
    with \(\mu(u, v) \geq \alpha\).
    Perform connected component analysis on \(G_{\alpha}\).
    Output: Regions \(\left\{R_{1}, \ldots, R_{K}\right\}\), where each \(R_{k}\) is a connected
    group of intersections.
```

minimize delays. Intersection agents acting together within a region can more effectively mitigate congestion and prevent spillbacks, leading to better overall system performance compared to controlling the entire traffic network as a single entity.

### 4.2. State Space Design

In MADRL based traffic signal control, state representation is crucial since the chosen action at each decision step is highly dependent on the perceived information from the local and regional environment. In order to better address the local and regional context in state space design, SEMI-CTDE requires each intersection agent $i$ to expose composite $s_{i}$ to its regional agent. We conceptualize $s_{i}$ as a modular concatenation

$$
s_{i}=\left[s_{i}^{\text {local }} \| s_{i}^{\text {regional }}\right],
$$

where $s_{i} \in \mathbb{R}^{d}$ and $\|$ denotes concatenation. The local component captures intersection-specific operating context and the regional component summarizes the surrounding coordination context within $\mathcal{R}(i)$. Because execution is decentralized, SEMI-CTDE tolerates richer state representations per intersection agent while retaining coordinated learning benefits.

In SEMI-CTDE, both components are instantiated as a concatenation of feature sub-vectors with a fixed goal. In the following, we define $s_{i}^{\text {local }}$ and $s_{i}^{\text {regional }}$.
Local State $s_{i}^{\text {local }}$ : The local state is limited to intersection agent $i$ and its immediate approaches, encoding only information that can be measured from its own incoming/outgoing movements and fixed topological properties. Its role is to describe how $i$ is currently operating or has operated in the very recent past and what structural constraints shape feasible control patterns. Consequently, we instantiate $s_{i}^{\text {local }}$ using three main features:

$$
s_{i}^{\text {local }}=\left[\phi_{i}^{p}\left\|\phi_{i}^{t}\right\| \phi_{i}^{s}\right]
$$

Local phase context $\phi_{i}^{p}$ : This feature characterizes the current control strategy at intersection agent $i$, providing the agent with short-term operational memory of how the signal is behaving. Typical elements include the current action or active phase, an indicator of whether the intersection is in an intermediate state such as a yellow transition, and the number of recent logical phase switches over a short horizon. These features help the agent reason about phase continuity, switching penalties and existence of stop-and-go behavior when selecting the next action.
Local throughput features $\phi_{i}^{t}$ : This feature summarizes how effectively intersection $i$ is processing vehicles on its immediate approaches. It may include lane- or approach-level queue lengths, average speeds, cumulative or mean waiting times, local demand or arrival rates, and simple discharge or outflow measures on the incoming and outgoing links. By exposing both congestion indicators and throughput measures, this component allows the policy to directly target reduced delay, controlled queue growth, and efficient utilization of green time at the local scale.
Local spatial features $\phi_{i}^{s}$ : This feature encodes invariant structural properties of intersection $i$ that shape its role in the network. Examples include whether intersection $i$ is a T or cross-intersection, its connectivity pattern, such as direction of incoming approaches with respect to itself, and a role indicator such as perimeter vs. interior intersection in gridlike networks. Such features enable the learned policy to associate consistent behaviors with similar geometric and topological roles, improving generalization across heterogeneous intersections while preserving a uniform local-state encoding.
Regional State $s_{i}^{\text {regional }}$ : The regional component equips the intersection agent with a top-down view that extends beyond the immediate approaches to intersection $i$ and summarizes
how its surrounding intersections in $\mathcal{R}(i)$ operate. The exact same goals in Local State $s_{i}^{\text {local }}$ are followed here, and the distinction is in the scope of the encoded features. Accordingly, we define $s_{i}^{\text {regional }}$ as below:

$$
s_{i}^{\text {regional }}=\left[\psi_{i}^{p}\left\|\psi_{i}^{t}\right\| \psi_{i}^{s}\right] .
$$

A key design choice is the receptive field: one may use (a) whole-region summaries that pool information over all intersection agents in $\mathcal{R}(i)$ to expose global imbalances and overall loading, or (b) bounded-neighborhood summaries that emphasize the most influential vicinity to sharpen local coordination. Either option is compatible with SEMI-CTDE, and the choice should reflect region size and complexity of learning network in terms of number of learnable parameters and state space size. To convert a large number of regional features into a fixed-length representation, one can employ invariant pooling (e.g., sum/mean/max over sets) or directionally organized summaries to encode directional imbalance where appropriate.
Regional phase context $\psi_{i}^{p}$ : Instead of only the current phase of a single intersection, this feature encodes aggregated or neighborhood-level information about active phases, recent switching behavior, or synchronization patterns within $\mathcal{R}(i)$. This enables the intersection agent to infer whether it operates within a mostly compatible or mostly conflicting regional signal configuration when selecting its next action.
Regional throughput features $\psi_{i}^{t}$ : Regional throughput summarizes congestion and discharge indicators at the regional scale, constructed via the receptive field choices outlined earlier. It aggregates quantities such as regional queue burdens, delays, or utilization over $\mathcal{R}(i)$, while preserving a fixed-size encoding. In addition, SEMI-CTDE recommends explicitly incorporating throughput indicators at region boundaries, so that the regional signal captures how well the region exchanges traffic with its surroundings and where coordinated discharge is most needed.
Regional spatial features $\psi_{i}^{s}$ : This feature encodes structural information at the regional scale in a way that remains portable across alternative partitions. Typical elements include the relative position of intersection $i$ within $\mathcal{R}(i)$, descriptors of the region's layout, and explicit boundary indicators for nodes or approaches adjacent to other regions. These features allow the policy to associate distinct coordination behaviors with different regional roles and to learn about cross-region interactions.

When instantiating concrete features within each local and regional component, two guidelines should be followed. First, both local and regional components should expose features that are closely aligned with the evaluation objectives. This enables improvements in the learned policy to translate directly into gains in the chosen performance metrics. Second, scale-comparable encodings should be maintained to normalize the number of approaches for each intersection and region size. This helps to keep shared policies comparable across intersections and regions of varying topologies and sizes. Collectively, this modular state design produces a compact and interpretable representation that distinguishes local from regional context, facilitates decentralized execution, and enables centralized learning within each region via shared regional agents.

### 4.3. Reward Function Design

In traffic-signal control, the general network-level objective is to minimize average travel time across the network. Because this global performance objective is neither directly observable at decision time nor immediately attributable to individual control actions, reward formulations instead rely on measurable quantities that approximate or correlate with travel time. In SEMI-CTDE, each intersection agent $i$, between two consecutive decision times $\left[t_{i}^{(n)}, t_{i}^{(n+1)}\right)$, receives a composite reward attributed to the action taken at $t_{i}^{(n)}$ :

$$
r_{i}=\beta_{\mathcal{R}(i)} r_{i}^{\text {local }}+\left(1-\beta_{\mathcal{R}(i)}\right) r_{i}^{\text {regional }} .
$$

Here, the local term evaluates traffic flow quality at intersection $i$, and the regional term captures coordination effects within region $\mathcal{R}(i)$. The weights $\left(\beta_{\mathcal{R}(i)}, 1-\beta_{\mathcal{R}(i)}\right)$ are defined per region and determine the trade-off between local and regional objectives. These weights are kept constant to promote training stability and are chosen empirically. These two terms should be designed with careful attention to several practical considerations; we summarize the key guidelines below.
Local reward $r_{i}^{\text {local }}$ : At each decision step, this term assesses the quality of traffic flow performance at intersection $i$ by considering reductions in vehicle delay and control of queue growth, thereby promoting discharge and spillback avoidance. To keep comparisons fair across heterogeneous geometries, contributing quantities should be normalized with respect to physical geometry. The features used should be jointly designed with the local state vector in §4.2, so that what the agent perceives is tightly aligned with what it is incentivized to improve. To mitigate stop-and-go behavior at intersections, it is also helpful to penalize frequent phase switches which could introduce lost time and inefficiencies. A design including some or all these elements can better approximate the general travel time objective.
Regional reward $r_{i}^{\text {regional }}$ : This term evaluates performance across the entire region $\mathcal{R}(i)$, encouraging coordination that addresses shared bottlenecks and improves region-boundary throughput. It should retain the same core design principles as the local term, but extended to the regional scale. These principles include favoring region-level delay and queue mitigation, employing geometry-based normalization, considering the regional state vector in §4.2 and penalizing frequent phase switches. For the regional reward term, like receptive field choice in regional state design, two design choices are available. Whole-region summaries that pool information over neighborhood intersection agents in $\mathcal{R}(i)$ to

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-10.jpg?height=906&width=1611&top_left_y=220&top_left_x=228)
Figure 4: SEMI-CTDE architecture inside each region.

expose global imbalances and overall loading, and boundedneighborhood summaries that emphasize the most influential vicinity to sharpen local coordination. Either option is compatible with SEMI-CTDE, and the selection should reflect region size, topology, and corridor structure.

Overall, the composite reward in Eq. (13) provides feedback that reflects both local and regional coordination objectives. This supports consistent reward assignment under SEMI-CTDE's decentralized execution paradigm. In addition, Region-specific weights ( $\beta, 1-\beta$ ) allow each region to calibrate the trade-off between local performance and regional coordination. Each region can adapt to its own topology and demand pattern while maintaining the consistency of the overall architecture.

### 4.4. Proposed Architecture (SEMI-CTDE)

Given a fixed partition of the network into regions §4.1, we now describe how the Semi-Centralized Training, Decentralized Execution paradigm operates over these regions. Fig. 4 depicts the proposed architecture of SEMI-CTDE inside each region.

### 4.4.1. Instantiation of Region Entities

Let $\left\{R_{1}, \ldots, R_{K}\right\}$ denote disjoint regions over the set of intersection agents $I$ (Eq. (7)). Each region $R_{k}$ is served by a single regional agent $u_{k}$ parameterized by a DDQN. Thus, for each $R_{k}, U_{k}=\left\{u_{k}\right\}$. Every intersection agent $i \in R_{k}$ queries $u_{k}$ for control, so $u_{i}=u_{k}$. Intersection agents differ in geometry and feasible phase sets but share the same

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-10.jpg?height=779&width=829&top_left_y=1309&top_left_x=1064)
Figure 5: Network partition into regions $\left\{R_{k}\right\}_{k=1}^{K}$ used in this paper. Traffic lights denote intersection agents; dashed lines mark region boundaries. The partition is obtained via the method described in §4.1.

regional agent within $R_{k}$. The network partition employed throughout this work was obtained using the procedure of §4.1 is illustrated in Fig. 5.

### 4.4.2. Intersection Agent-Side Processing Modules

Each intersection agent $i$ contains two independent, nontrainable processing units that operate before and after querying its regional agent. These units depend on the agent's geometry and its location within the region but do not depend on the regional agent or its parameters. We refer to them as the Topology \& Location Encoder (TLE) and the Action Mapping Module (AMM).
(1) Topology \& Location Encoder (TLE): At each $t_{i}^{(n)}$, intersection agent $i$ encodes observations into a topologyand location-aware state vector $s_{i}^{\text {enc }}$ using a routine that depends only on the intersection agent's physical type and its placement within the region. This routine is independent of the regional agent. The TLE's responsibility is orthogonal to the concrete state definition. Regardless of which features are chosen, location and topology always yield intersection agent-specific standardization. The TLE is where these effects are resolved so the regional agent receives a regioncomparable, fixed-layout encoding. Formally, for each intersection agent $i$ let $\mathrm{TLE}_{i}$ denote the encoder. At each $t_{i}^{(n)}$ :

$$
s_{i}^{\mathrm{enc}}=\operatorname{TLE}_{i}\left(s_{i}\right) .
$$

(2) Action Mapping Module (AMM): Upon receiving the global $Q$ vector from the regional agent, the AMM reconciles these scores with the intersection agent's heterogeneous, geometry-specific action space. It applies a fixed, topology-aware mapping from the global action space $\mathcal{A}^{G}$ to the intersection agent's admissible set $\mathcal{A}_{i}$, discarding ineligible entries so selection (and any exploration) occurs only over valid actions. Crucially, when writing the transition to the regional replay memory, the AMM stores the intersection-valid, actually executed $Q$ value corresponding to the selected admissible action after mapping. This module is rule-based and independent of the regional agent. Its role is to enforce physical validity in both decision-making and experience gathering. Formally, for each intersection agent $i$ define a deterministic mapping $\mathrm{AMM}_{i}$ :

$$
Q_{i}\left(t_{i}^{(n)}\right)=\operatorname{AMM}_{i}\left(Q_{\theta_{k}}\left(s_{i}^{\mathrm{enc}}\left(t_{i}^{(n)}\right), \cdot\right)\right) .
$$

Together, TLE (before query) and AMM (after query) let heterogeneous intersection agents expose consistent states to a shared regional agent and execute physically valid controls from global $Q$ values. This design preserves decentralized execution while enabling semi-centralized learning under shared regional parameterization.

### 4.4.3. Intersection Agents and the Regional Agent

Within each $R_{k}$, the regional agent $u_{k}$ serves as a shared global controller for all intersection agents $i \in R_{k}$. The regional agent is a single DDQN with parameters $\theta_{k}$ and $\bar{\theta}_{k}$ and a region-level replay memory $D_{R_{k}}$. Intersection agents act as local controllers: they (i) acquire raw sensor signals locally, (ii) run the TLE to produce a fixed-layout, regioncomparable state, (iii) query $u_{k}$ for $Q$-values, and (iv) invoke their AMM to align the global $Q$ with their topology-specific action set $\mathcal{A}_{i}$, (v) execute the control signal, and store the intersection agent-valid executed action in the experience written to $D_{R_{k}}$.

### 4.4.4. Asynchronous experience gathering and querying

Intersections agents start an episode synchronously but diverge as soon as they commit to different phase durations, so decision step timing becomes intersection agent-specific and query times are therefore generally not aligned. Within each region, each intersection agent queries $u_{k}$ at intervals determined by Eq. (9), yielding distinct query times. Each intersection agent closes its preceding transition by observing the delayed reward attributable to $a_{i}^{(n)}$ and forming $\left(s, a, r, s^{\prime}\right)$. This event-driven mechanism accumulates experiences asynchronously yet maintains correct temporal feedback assignment, since rewards are attached to the action that occupied the green until its scheduled decision step.

### 4.4.5. Regional Optimization and Parameter Sharing

Within each $R_{k}$, a single regional agent $u_{k}$ maintains one parameter vector $\theta_{k}$ shared by all intersection agents in $R_{k}$. Experiences generated asynchronously by the intersection agents are written to the $D_{R_{k}}$. Updates to $\theta_{k}$ are computed from data sampled from $D_{R_{k}}$. This realizes semi-centralized training at region scope while preserving decentralized execution at the intersections. Parameter sharing ensures that all intersections in a region estimate values and select actions consistently. By storing experiences from all intersection agents in $D_{R_{k}}$, the regional agent learns from diverse intersection geometries, traffic conditions, and decision timing patterns, which promotes coordinated behavior.

### 4.4.6. Execution-Time Decentralization

After training, each intersection agent $i \in R_{k}$ acts locally by forming $s_{i}^{\text {enc }}$, querying the frozen regional agent $u_{k}$, and performing the inferenced control signal. No inter-region communication is required at runtime. Coordination arises from regional parameter sharing during training and the state/reward alignment.

### 4.4.7. Instantiation Degrees of Freedom

SEMI-CTDE does not prescribe low-level training specifications. Beyond the state space (§4.2) and reward function (§4.3) backbones, several design choices are intentionally left open to implementation. The target update rule that governs synchronization between evaluation and target networks; the exploration policy that converts admissible value estimates into behavior; the replay memory architecture that specifies how experiences are stored and kept at region scope; and the batch construction policy that determines how samples are drawn for learning steps. Keeping these degrees of freedom explicit makes the architecture broadly

```
Algorithm 2 SEMI-CTDE
    Inputs: Region partition \(\left\{R_{k}\right\}_{k=1}^{K}\); global action space \(\mathcal{A}\);
        reward weights ( \(\beta_{\mathcal{R}(i)}, 1-\beta_{\mathcal{R}(i)}\) ); green-duration function
        \(g(\cdot)\); clearance time \(c(\cdot, \cdot)\); exploration policy \(\Pi_{\text {explore }}\);
        training-step trigger \(\mathcal{T}_{\text {step }}\); target network update law \(\mathcal{L}_{\text {target }}\);
        minibatch sampler \(\mathcal{B}_{k}:\left(D_{R_{k}},|B|\right)\); per-intersection agent
        \(\mathrm{TLE}_{i}\); per-intersection agent \(\mathrm{AMM}_{i}\).
    Initialization: For each region \(k\) : initialize regional agent
        parameters \(\theta_{k}, \bar{\theta}_{k}\) and shared replay \(D_{R_{k}}\).
    for episode \(=1\) to \(M\) do
        reset environment; \(t \leftarrow 0\)
        while episode not terminal do \(\quad \triangleright x\)
            for all regions \(k=1, \ldots, K\) do
                for all intersection agents \(i \in R_{k}\) with \(t=t_{i}^{(n)}\) do
                    State: form \(s_{i}\) using (10)
                    TLE: gather \(s_{i}^{\text {enc }}\left(t_{i}^{(n)}\right)\) using (14)
                    AMM: extract \(Q_{i}(t)\) from \(u_{k}\) using (15)
                    Action selection: \(a_{i}^{(n)} \leftarrow \Pi_{\text {explore }}\left(Q_{i}(t)\right)\).
                    Actuation & scheduling: perform \(a_{i}^{(n)}\) and
                    schedule next query using (9).
                end for
            end for
            advance simulation step to the next event time
                \(t \leftarrow \min _{i} t_{i}^{(n+1)}\).
            for all regions \(k=1, \ldots, K\) do
                for all intersections \(i \in R_{k}\) with \(t=t_{i}^{(n+1)}\) do
                    observe next raw \(s_{i}(t)\) and set \(s_{i}^{\prime \text { enc }} \leftarrow\)
                        \(\operatorname{TLE}_{i}\left(s_{i}(t)\right)\).
                    Rewards: compute \(r_{i}\left(t_{i}^{(n)}\right)\) using (13)
                    Replay append: push
                        ( \(s_{i}^{\text {enc }}\left(t_{i}^{(n)}\right), a_{i}^{(n)}, r_{i}\left(t_{i}^{(n)}\right), s_{i}^{\text {enc }}\), done \(_{i}\); )
                        to \(D_{R_{k}}\).
                end for
                if \(\mathcal{T}_{\text {step }}\) triggers for region \(k\) at time \(t\) then
                    sample minibatch \(B\) according to \(\mathcal{B}_{k}\)
                    update \(\theta_{k}\) using \(B\).
                    if \(\mathcal{L}_{\text {target }}\) triggers for region \(k\) then
                        \(\bar{\theta}_{k} \leftarrow \mathcal{L}_{\text {target }}\left(\theta_{k}, \bar{\theta}_{k}\right)\)
                    end if
                end if
            end for
    end while
    end for
```

applicable, easy to port across learning algorithms, and wellsuited to systematic ablations without altering the backbone.

We summarize the proposed SEMI-CTDE training algorithm in Algorithm 2.

## 5. Applying SEMI-CTDE: Two Implementations

In this section, we instantiate SEMI-CTDE with two concrete models that strictly follow the guidelines stated in §4.2 and §4.3. Both implementations adopt the same region partitioning, regional agent architecture, and interaction mechanics described in §4.4; they differ only in how the regional components of the state and reward are constructed.

We refer to these two models as RegionWide and OneHop. Their distinction stems from the choice of receptive field used in the regional state and reward: OneHop employs a bounded neighborhood-based receptive field, whereas RegionWide uses whole-region summaries. We first define the local state and reward used in the OneHop and RegionWide models and instantiate the AMM employed in them. We then detail the regional state and reward formulations specific to each model.

### 5.1. Local State and Reward Definitions

Here we detail the identical local state and reward formulations employed in OneHop and RegionWide models.

### 5.1.1. Local State $s_{i}^{\text {local }}$

Consistent with the $s_{i}^{\text {local }}$ definition in Eq. (11), we instantiate the local state of intersection agent $i$ as the concatenation of $\phi_{i}^{t}, \phi_{i}^{p}$ and $\phi_{i}^{s}$.
$\phi_{i}^{p}$ : To encode the current control strategy, we use current signal phase at $i$ represented by a one-hot vector

$$
\phi_{i}^{p}=\operatorname{phase}_{i} \in\{0,1\}^{\mathcal{A}^{G}} .
$$

where $\left|\mathcal{A}^{G}\right|=8$ (see Table 2).
$\phi_{i}^{t}$ : To measure how effectively intersection $i$ is managing vehicles in immediate approaches, we group aggregating queue lengths caused by halted vehicles on incoming approaches into four scalars: $q_{i}^{v}, q_{i}^{h}, q_{i}^{v l}$ and $q_{i}^{h l}$. denoting the number of halted vehicles on vertical through approaches, horizontal through approaches, and their associated leftturn lanes, respectively. These quantities are normalized over the immediate incoming approaches and left-turn lanes according to the intersection topology. We collect them as:

$$
\phi_{i}^{t}=\left[q_{i}^{v}, q_{i}^{h}, q_{i}^{v l}, q_{i}^{h l}\right] .
$$

We separate left-turn halted vehicles from their corresponding straight through movements to better align the state representation with the action space, where protected leftturn phases are controlled independently.
$\phi_{i}^{s}$ : To encode structural property of intersections, we use a 5-dimensional one-hot vector:

$$
\phi_{i}^{s}= \begin{cases}{[1,0,0,0,0]} & \text { west blocked, } \\ {[0,1,0,0,0]} & \text { east blocked, } \\ {[0,0,1,0,0]} & \text { south blocked, } \\ {[0,0,0,1,0]} & \text { north blocked, } \\ {[0,0,0,0,1]} & \text { 4-way, }\end{cases}
$$

indicating whether intersection $i$ is one of the four Tintersection variants or a 4-way intersection.

### 5.1.2. Local Reward $r_{i}^{\text {local }}$

Consistent with the design principles in §4.3, we instantiate the local reward at intersection $i$ as an average queuelength penalty over its immediate incoming approaches. Let $\bar{q}_{i}(n)$ denote the topology-normalized sum of queue lengths over all immediate approaches to intersection $i$ at decision step $n$. We define local reward at decision time $t_{i}^{(n)}$ as:

$$
r_{i}^{\text {local }}=-\bar{q}_{i}(n),
$$

This choice directly penalizes congestion at intersection $i$ by assigning more negative rewards when more vehicles are halted, by reusing exactly the queue lengths features that define $\phi_{i}^{t}$, this reward remains tightly aligned with what the agent perceives locally: actions that discharge queues and prevent spillback immediately reduce queue lengths at intersection $i$ and hence yield less negative local rewards.

### 5.2. AMM Instantiation

We instantiate the Action Mapping Module in both models using a topology-aware masking mechanism inspired by the admissibility masking mechanism proposed in Wang et al. (2024).

At each decision time $t_{i}^{(n)}$, the regional agent produces a global $Q$-value vector over the full action space $\mathcal{A}^{G}$. The AMM then applies an elementwise mask over this vector, setting the entries corresponding to actions not admissible in $\mathcal{A}_{i}$ to $-\infty$ :

$$
\operatorname{AMM}_{i}\left(Q_{\theta_{k}}\left(s_{i}^{\text {enc }}\left(t_{i}^{(n)}\right), \cdot\right)\right)= \begin{cases}Q_{\theta_{k}}\left(s_{i}^{\text {enc }}\left(t_{i}^{(n)}\right), a\right), & a \in \mathcal{A}_{i}, \\ -\infty, & a \notin \mathcal{A}_{i},\end{cases}
$$

This masking step guarantees that the subsequent arg max (or $\epsilon$-greedy exploration) is performed strictly over the admissible subset $\mathcal{A}_{i}$, because all invalid actions are effectively removed from consideration.

### 5.3. RegionWide model

RegionWide employs whole-region summaries receptive field to encode regional information. This scheme is presented in Fig. 6.
RegionWide Regional State $s_{i}^{\text {regional }}$ : In the RegionWide model, each intersection agent $i$ exposes to its regional agent a whole-region summary that aggregates information across all intersections within $\mathcal{R}(i)$. Consistent with the structured decomposition of $s_{i}^{\text {regional }}$ in Eq. (12) we instantiate the regional features as follows.
$\psi_{i}^{p}$ : To represent the region-level phase configuration, we compute the proportion of intersections in $\mathcal{R}(i)$ currently executing each admissible logic in the global action set $\mathcal{A}^{G}$. Since $\mathcal{A}^{G}$ contains four admissible logics, in this setup we

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-13.jpg?height=476&width=825&top_left_y=189&top_left_x=1066)
Figure 6: RegionWide model receptive field.

obtain a four-dimensional vector

$$
\psi_{i}^{p}=\frac{1}{|\mathcal{R}(i)|}\left[\sum_{j \in \mathcal{R}(i)} \mathbf{1}\left\{\text { phase }_{j}=a_{k}\right\}\right]_{k=1}^{4} .
$$

where $a_{1}, \ldots, a_{4}$ enumerate the admissible logics. This feature exposes the regional distribution of active logics, allowing the regional agent to infer global synchronization patterns within the region.
$\psi_{i}^{t}$ : The throughput block consists of three components capturing congestion, spillback, and regional exchange flows.
(i) We mirror the throughput structure used in the local state by incorporating the neighbor's halted-vehicle aggregates normalized according to intersection agent $j$ 's topology We aggregate these quantities across $\mathcal{R}(i)$ using regional averaging:

$$
\bar{q}_{\mathcal{R}(i)}=\frac{1}{|\mathcal{R}(i)|} \sum_{j \in \mathcal{R}(i)}\left[q_{j}^{v}, q_{j}^{h}, q_{j}^{v l}, q_{j}^{h l}\right] .
$$

(ii) Let each approach in the region have halted vehicles $q_{a}$, and let the spillback threshold be $\tau=15$, determined from approach length and width and vehicle size. The spillback ratio is:

$$
\begin{gathered}
\text { IsCongested }(a)= \begin{cases}1 & \text { if } q_{a}>\tau \\
0 & \text { otherwise }\end{cases} \\
\chi_{R(i)}=\frac{\sum_{a \in \mathcal{E}_{R(i)}} \operatorname{IsCongested}(a)}{\left|\mathcal{E}_{R(i)}\right|}
\end{gathered}
$$

representing the fraction of approaches experiencing severe congestion.
(iii) Let $\mathcal{E}_{\mathcal{R}(i)}^{\text {boundary }}$ denote the set of boundary approaches, i.e., approaches whose upstream and downstream intersections belong to different regions. For each such approach $a$, let $\Delta N_{a}$ denote the change in the number of vehicles present between two consecutive regional state update intervals.

Over an update duration of length $\Delta t$, we compute

$$
f_{R(i)}=\frac{\sum_{a \in \mathcal{E}_{R(i)}^{\text {boundary }}} \Delta N_{a}}{\Delta t},
$$

which provides an estimate of the region's net exchange flow with its surroundings.

Collecting these three components yields the throughput feature:

$$
\psi_{i}^{t}=\left[\bar{q}_{\mathcal{R}(i)}, \chi_{\mathcal{R}(i)}, f_{\mathcal{R}(i)}\right] .
$$

$\psi_{i}^{S}$ : To encode the relative placement of intersection $i$ within its region, we use a four-dimensional binary vector that indicates, for each cardinal direction, whether the corresponding one-hop neighbor lies outside $\mathcal{R}(i)$. Using $\mathcal{N}_{i}^{\text {hop }}$ to denote the directional neighbor set, we define $\mathcal{N}_{i}^{\text {hop }}$ to denote the directional neighbor set. We define:

$$
\psi_{i}^{s}=[1\{j \notin \mathcal{R}(i)\}]_{j \in \mathcal{N}_{i}^{\mathrm{hop}}},
$$

where the neighbors in $\mathcal{N}_{i}^{\text {hop }}$ are ordered. This indicator identifies the boundary directions of intersection $i$ and provides coarse spatial information useful for regional coordination.

Here the TLE determines which approaches are boundary approaches for computing $f_{\mathcal{R}(i)}$ and identifies which directional neighbors of intersection $i$ lie outside $\mathcal{R}(i)$ when forming $\psi_{i}^{S}$.
RegionWide Regional Reward $r_{i}^{\text {regional }}$ : In the RegionWide model, the regional reward is constructed from whole-region congestion and flow indicators aligned with the regional state design. We first form a region-averaged queue:

$$
\bar{q}_{\mathcal{R}(i)}^{\text {mean }}(n)=\frac{1}{|\mathcal{R}(i)|} \sum_{j \in \mathcal{R}(i)} \bar{q}_{j}(n) .
$$

Next, we reuse the regional spillback ratio $\chi_{\mathcal{R}(i)}$ and the boundary-flow indicator $f_{\mathcal{R}(i)}$ introduced in the RegionWide state definition, and introduce a lost-time estimate $\sigma_{\mathcal{R}(i)}$ defined as the fraction of intersections in $\mathcal{R}(i)$ that are currently in a yellow phase. The scalar regional reward associated with region $\mathcal{R}(i)$ at decision time $t_{i}^{(n)}$ as:

$$
\begin{aligned}
r_{i}^{\text {regional }}= & -\bar{q}_{\mathcal{R}(i)}^{\text {mean }}(n) \\
& -\lambda_{\text {spill }} \chi_{\mathcal{R}(i)}(n) \\
& -\lambda_{\text {switch }} \sigma_{\mathcal{R}(i)}(n) \\
& +\lambda_{\text {out }} f_{\mathcal{R}(i)}(n),
\end{aligned}
$$

which combines with $r_{i}^{\text {local }}$ to finalize the composite reward attributed to intersection $i$ at decision step $n$.

To stabilize learning, the spillback, switching, and outflow terms are smoothed over time using an exponential moving average, while the mean-queue term is kept unsmoothed to preserve its instantaneous sensitivity to congestion.

The regional coefficients $\lambda_{\text {spill }}, \lambda_{\text {switch }}$, and $\lambda_{\text {out }}$ are tuned using Simultaneous Perturbation Stochastic Approximation (SPSA), a gradient-free stochastic optimization method that estimates the gradient of a noisy performance objective by randomly perturbing all parameters at once and forming a two-sided finite-difference estimate (Spall, 1992). In our setting, the objective is defined as the long-run performance of the learned policies under stochastic traffic demand and simulation noise. We first train the regional agents in an initial, long training block, and then proceed through a sequence of alternating short training and SPSA blocks. In each SPSA block, the learning procedure is completely frozen and for every region we generate two perturbed versions of its current coefficients in opposite directions and run paired probe episodes. The difference between the resulting regional rewards under these two oppositely perturbed coefficient settings provides a noisy gradient signal, which is then used to update the underlying coefficients in a direction that improves the average regional reward per episode. This interleaved schedule gradually adapts the regional reward weights while the policies themselves continue to train. According to the experiments, the most effective balance between local and regional terms was obtained with $\beta_{\mathcal{R}(i)}=$ 0.5 for all regions.

### 5.4. OneHop Model

OneHop uses bounded neighborhood receptive field to encode regional information. This scheme is presented in Fig. 7.

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-14.jpg?height=474&width=820&top_left_y=1623&top_left_x=1066)
Figure 7: OneHop model receptive field.

OneHop Regional State $s_{i}^{\text {regional }}$ : In this model, each intersection agent $i$ exposes to its regional agent a short-range description of traffic conditions at and immediately around itself. Rather than aggregating the entire region, the OneHop design focuses exclusively on $i$ and its one-hop neighbors within the same region, enabling the regional agent to coordinate interactions driven by local congestion propagation.

Consistent with the structured decomposition of $s_{i}^{\text {regional }}$ in Eq. (12) we instantiate the regional features as follows.
$\psi_{i}^{p}$ : For each one-hop neighbor $j \in \mathcal{N}_{i}^{\text {hop }}$ that lies in the same region, we include the neighbor's current signal phase encoded by the one-hot vector phase ${ }_{j} \in\{0,1\}^{\left|\mathcal{A}^{G}\right|}$, together with a scalar $\Delta t_{j}$ giving the remaining time until $j$ 's next decision step.

$$
\psi_{i}^{p}=\left[\left\{\text { phase }_{j}, \Delta t_{j}\right\}_{j \in \mathcal{N}_{i}^{\text {hop }}}\right] .
$$

$\psi_{i}^{t}$ : First, we define vertical and horizontal approaching flows to $i$ as

$$
N_{i}^{v}=p_{i}^{v}-q_{i}^{v} \quad N_{i}^{h}=p_{i}^{h}-q_{i}^{h} .
$$

where $p_{i}$ and $q_{i}$ respectively denote the number of vehicles present and the number of vehicles halted on the immediate incoming approaches to intersection $i$, measuring how many vehicles are currently advancing toward $i$ from its neighbors. Additionally, for each neighbor $j$, we further mirror the throughput structure used in the local state by incorporating the neighbor's halted-vehicle aggregates normalized according to $j$ 's topology.

$$
\psi_{i}^{t}=\left[N_{i}^{v}, N_{i}^{h}, q_{j}^{v}, q_{j}^{h}, q_{j}^{v l}, q_{j}^{h l}\right]
$$

$\psi_{i}^{s}$ : For each one-hop neighbor we consider the structural property using the same one-hot topology encoding defined for the local spatial feature in Eq. (18).

Collecting these elements over all neighbors in $\mathcal{N}_{i}^{\text {hop }}$, we obtain a fixed-layout representation even when the number of neighbors differs. Any neighbor that does not exist or lies outside the region partition is handled by the TLE, which inserts an all-zero placeholder for that neighbor's phase, throughput, and spatial blocks.
OneHop Regional Reward $r_{i}^{\text {regional }}$ : In the OneHop model, the regional reward complements the local regional term by evaluating congestion in the immediate neighborhood surrounding intersection $i$. Consistent with the short-range regional state design, we define the regional reward as the negative aggregate queue of all one-hop neighbors of $i$ that lie within the same region. Following the same notations introduced in §5.1.2 the regional reward attributed to $i$ at decision step $t_{i}^{(n)}$ is:

$$
r_{i}^{\text {regional }}=-\sum_{j \in \mathcal{N}_{i}^{\text {hop }}} \bar{q}_{j}(n) .
$$

This formulation encourages intersection $i$ to select actions that support local-neighbor coordination, relieving spillback and stabilizing queue propagation across the immediate

Table 3
Traffic flow configurations.
| Distribution | Total vehicles (veh) | Avg. rate (veh/s) | Name |
| :--- | :--- | :--- | :--- |
| Uniform | 39,600 | 2.2 | U1 |
| Gaussian | 10,800 | 0.60 | G1 |
| Gaussian | 13,500 | 0.75 | G2 |
| Weibull | 14,400 | 0.60 | W1 |
| Weibull | 10,800 | 0.70 | W2 |
| Weibull | 18,000 | 1.0 | W3 |
| Weibull | 19,800 | 1.1 | W4 |


vicinity. The composite coefficients $\left(\beta_{\mathcal{R}(i)}, 1-\beta_{\mathcal{R}(i)}\right)$ balancing the local and regional components are determined empirically; in all experiments, the best-performing configuration was found to be $\beta_{\mathcal{R}(i)}=0.7$ for all regions.

## 6. Experiments

This section details simulation setup, training details, experimental design and extensive comparison addressing the effect of SEMI-CTDE model design and its ablations. We then report quantitative results and discuss their implications.

### 6.1. General Settings

Here, we describe the common simulation and training configuration that underpins all experiments.

### 6.1.1. Traffic Network setting

In this paper, we have used the well-known open source Simulation of Urban MObility (SUMO) simulator (Lopez et al., 2018), to conduct our experiments.

All models are trained and evaluated on a single $5 \times 5$ grid network, including 21 signalized intersections. All approaches have uniform length (470 m), and each approach provides three lanes. Lane-level turning permissions and right-of-way rules follow the specification in §3.2. The network comprises 9 cross-intersections and 12 T-intersections. A single vehicle class is used, with SUMO's default speedFactor of 1.0 for all vehicles. Additionally, $g_{l}$ and $g_{s}$ are set to 15s and 5s, respectively.

### 6.1.2. Traffic Flows

The distribution of vehicle arrival times determines the traffic demand injected into the network. During training, we use a uniform arrival distribution to stabilize learning, since real-world flows often exhibit peaks that corrupt convergence. For testing, we evaluate Weibull and Gaussian arrival distributions. The simulation horizon is fixed at 18,000 seconds. Table 3 summarizes the configuration of all flows used in this work.

Table 4
Training details and hyperparameters.
| Variable | Description | Value |
| :--- | :--- | :--- |
| $\varepsilon_{\text {min }}$ | Minimum exploration rate | 0.01 |
| $\varepsilon_{\text {decay }}$ | Exploration decay | 0.99 |
| $\eta$ | Learning rate | $2.5 \times 10^{-4}$ |
| $\gamma$ | Discount factor | 0.95 |
| $\|B\|$ | Minibatch size | 64 |
| $C_{\text {policy }}$ | Policy network update counter | 20 |
| $C_{\text {target }}$ | Target network update counter | 2000 |
| $\|D\|$ | Replay memory capacity | $5 \times 10^{4}$ |
| $\mathcal{O}$ | Optimizer | Adam |
| $\mathcal{L}$ | Loss function | MSE |


### 6.1.3. Training setting

The training settings are identical across all models. All of them employ Double DQNs with a three-layer MLP backbone (hidden sizes 512-256-128) between the input and output layers. Experiences are stored in a fixed-capacity replay memory with first-in-first-out replacement: once the buffer is full, newly collected transitions overwrite the oldest ones, so each experience remains available only for a limited number of episodes. Minibatches are sampled uniformly from the buffer, and exploration follows an $\varepsilon$-greedy policy with linear decay. Training details and hyperparameters are listed in Table 4.

### 6.1.4. Performance Evaluation Indicators

We assess model performance using four network-wide metrics computed over and during the full simulation horizon.

Average Waiting Time (AWT): Waiting time for vehicle $v$ is the total time under a near-standstill threshold $v_{\text {th }}=$ 0.1 m/s. AWT is the mean waiting time over all vehicles in the simulation.

Average Travel Time (ATT): Travel time for vehicle $v$ is the elapsed time between its network entry and exit. ATT is the mean travel time over all vehicles in the simulation.

Average Queue Length (AQL): The network queue length is defined as the average number of vehicles waiting per lane across the network at time $t$. AQL is the mean queue length over the simulation horizon.

### 6.2. Comparative Settings

In order to thoroughly verify the effectiveness of models designed under SEMI-CTDE, We compare them with other TSC algorithms as below.

### 6.2.1. Rule-based control methods

Actuated (ACT) : As a conventional traffic-responsive rule-based baseline, we employ the built-in actuated traffic signal controller provided by SUMO. This controller implements a detector-based, gap-out strategy: each phase is subject to a minimum green time, may be extended while upstream detectors register continuous demand, and is terminated once a critical gap elapses or the maximum green time is reached.

### 6.2.2. Fully Decentralized (FD)

This baseline follows a purely decentralized learning paradigm with no region definition, communication, or parameter sharing. Each intersection $i$ is controlled by an independent DDQN that optimizes its own signal policy using only locally observable information.

To isolate the value of SEMI-CTDE, we reuse the local components of our implementations of SEMI-CTDE, namely OneHop and RegionWide and remove all regional terms. Concretely,

$$
s_{i}=s_{i}^{\text {local }}, \quad r_{i}=r_{i}^{\text {local }}
$$

This fully decentralized baseline represents a strong, commonly used reference in multi-agent TSC: it preserves sample efficiency and stability characteristics of DDQN while foregoing any explicit coordination. Performance differences relative to SEMI-CTDE models therefore quantify the incremental benefit of region definition and parameter sharing.

### 6.2.3. Partially SEMI-CTDE

This baseline is designed in order to address the effectiveness of composite state and reward definition and particularly regional components. This model implements all the guidelines of SEMI-CTDE including parameter sharing except the regional counterparts in state and reward formulation. Intersection agents within each region $R_{k}$ share a single DDQN policy, but both the state and reward fed to the regional agent $u_{k}$ are strictly local and use the same definition of state and reward local components employed in our implementations of SEMI-CTDE, OneHop and RegionWide models:

$$
s_{i}=s_{i}^{\text {local }}, \quad r_{i}=r_{i}^{\text {local }}, \quad \forall i \in R_{k},
$$

which is equivalent to setting regional weights to zero. Network partitioning follows the same region definitions used throughout this work.

### 6.3. Results

Training behavior: Fig. 8 tracks the evolution of networkwide AWT and ATT during training on the uniform-demand setting (U1). All learning-based policies improve steadily. Curves descend and then stabilize as exploration decays. For ATT, Partially SEMI-CTDE exhibits an early advantage between Episodes 25-40, which is likely due to its smaller, simpler state and reward definitions. Yet from roughly Episode 100 onward, OneHop consistently dominates and maintains a clear margin through the end of training. RegionWide is the second-best performer and, after convergence,

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-17.jpg?height=1372&width=1154&top_left_y=196&top_left_x=456)
Figure 8: 10-episode moving averages of network-wide AWT and ATT over 225 episodes, with a zoom on Episodes 210-222.

opens a clear gap over both FD and Partially SEMI-CTDE. For AWT, Partially SEMI-CTDE again leads in the early stages, but from around Episode 120 OneHop becomes dominant. After Episode 200, RegionWide surpasses OneHop, and both maintain a pronounced margin over the other two baselines. A consistent observation is that FD outperforms Partially SEMI-CTDE on both metrics: because they share identical local state and reward while FD trains a separate network per intersection, Partially SEMI-CTDE's parameter sharing reduces capacity without adding regional terms, indicating that parameter sharing alone does not guarantee gains and that state/reward design is equally critical. As is visible in both metrics, the SEMI-CTDE models (RegionWide, OneHop) outperform the other models, and this confirms that regional state/reward alongside coordination via parameter sharing improves learning.

Test-time performance: To better analyze and compare the results, we group the tests based on the intensity of the arrival distributions. Each model is tested 10 times with different random seeds for each flow. We report the mean and standard deviation of the model performance in AQL and AWT(Tables 5-8).

Under light-demand arrival distributions (Tables 5-6), OneHop consistently achieves the lowest average queues and waiting times among all models. This is expected because, in these distributions, congestion is mild, queues remain short, and interactions are dominated by the immediate upstream and downstream neighbors of each intersection rather than by far-away parts of the region. OneHop's bounded neighborhood design exposes exactly this local coupling: the regional terms summarize only the immediate influential vicinity, so the regional agent receives just enough information to coordinate adjacent intersection agents efficiently without being distracted by weakly relevant fluctuations elsewhere. In contrast, RegionWide aggregates state and reward information over the entire region, mixing lightly loaded and moderately loaded intersections into a single coarse summary. When flows are light, these whole-region aggregates carry little signal about the few locations where

Table 5
AQL (m) - Light flows (10 runs)
| Flow | RegionWide | OneHop | Partially SEMI-CTDE | FD | Actuated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| W1 | $7.67 \pm 0.05$ | $\mathbf{6 . 9 0} \boldsymbol{\pm} \mathbf{0 . 0 4}$ | $7.19 \pm 0.08$ | $7.60 \pm 0.07$ | 7.52 |
| W2 | $8.01 \pm 0.09$ | 7.21 ± 0.02 | $7.54 \pm 0.04$ | $7.91 \pm 0.05$ | 8.20 |
| G1 | $8.46 \pm 0.12$ | $7.86 \pm 0.10$ | $8.26 \pm 0.09$ | $8.52 \pm 0.18$ | 8.92 |


Table 7
AQL (m) - Heavy flows (10 runs)
| Flow | RegionWide | OneHop | Partially SEMI-CTDE | FD | Actuated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| W3 | $\mathbf{1 1 . 5 4} \boldsymbol{\pm} \mathbf{0 . 1 6}$ | $13.07 \pm 0.92$ | $13.59 \pm 0.23$ | $12.34 \pm 0.14$ | 12.96 |
| W4 | 13.26 ± 0.19 | $17.60 \pm 1.49$ | $17.21 \pm 0.48$ | $117.16 \pm 111.39$ | 15.07 |
| G2 | $10.67 \pm 0.17$ | $11.68 \pm 0.44$ | $12.15 \pm 0.14$ | $11.39 \pm 0.29$ | 11.53 |


temporary queues actually form, and they can even be misleading by smoothing out localized imbalances that the regional agent should react to. As a result, the learning signal for RegionWide becomes noisy and poorly aligned with the truly critical decisions at each intersection agent, leading to systematically worse AQL and AWT despite using the same network capacity as OneHop. Finally, the light-flow results also show that Partially SEMI-CTDE consistently outperforms the FD baseline. Both rely purely on local information, but Partially SEMI-CTDE shares a single DDQN per region, so each update is trained on experience collected from multiple similar intersections. This parameter sharing increases sample efficiency, stabilizes learning, and yields smoother, more coherent signal policies across the region, whereas independent learners in the FD setup must each generalize from a much smaller, noisier local experience stream, which hurts their ability to keep queues and delays low even in these relatively easy traffic conditions.

Under heavy-demand arrival distributions (Tables 7-8), RegionWide clearly dominates all other controllers, indicating that whole-region aggregation becomes crucial once congestion intensifies and queues begin to interact across wide spatial scales. In these distributions, bottlenecks no longer arise in isolation: spillback from one intersection can quickly propagate through corridors and across the region, and RegionWide's design, which pools information over all intersections in the region, gives each regional agent a faithful picture of these global imbalances. This richer regional information allows the regional agent to coordinate actions in a way that proactively protects critical corridors and clears queues before they cascade, which is reflected in RegionWide's consistently superior queues and delays across all heavy flows. The most striking case is W4, the heaviest demand pattern in our tests, where RegionWide not only maintains stable performance but opens a very large margin over all other learning-based methods, demonstrating strong generalization under extreme arrivals. In contrast, OneHop performs poorly in these distributions: its bounded neighborhood regional terms, which were ideal under light

Table 6
AWT(s)- Light flows (10 runs)
| Flow | RegionWide | OneHop | Partially SEMI-CTDE | FD | Actuated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| W1 | $38.35 \pm 0.50$ | 28.27 ± 0.22 | $32.35 \pm 0.49$ | $35.73 \pm 0.41$ | 34.31 |
| W2 | $40.36 \pm 0.74$ | $\mathbf{3 0 . 3 3} \boldsymbol{\pm} \mathbf{0 . 2 0}$ | $34.28 \pm 0.33$ | $37.12 \pm 0.28$ | 38.95 |
| G1 | $47.38 \pm 0.99$ | $\mathbf{3 8 . 0 0} \boldsymbol{\pm} \mathbf{0 . 6 5}$ | $43.16 \pm 0.70$ | $45.17 \pm 0.96$ | 50.11 |


Table 8
AWT (s) - Heavy flows (10 runs)
| Flow | RegionWide | OneHop | Partially SEMI-CTDE | FD | Actuated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| W3 | $\mathbf{6 5 . 3 8} \boldsymbol{\pm} \mathbf{1 . 2 2}$ | $67.61 \pm 3.19$ | $72.91 \pm 0.98$ | $66.85 \pm 0.92$ | 76.05 |
| W4 | $75.99 \pm 1.51$ | $95.48 \pm 8.03$ | $94.11 \pm 3.54$ | $400.42 \pm 213.56$ | 91.33 |
| G2 | $\mathbf{6 5 . 9 2} \boldsymbol{\pm} \mathbf{0 . 9 4}$ | 67.65 ± 2.96 | $72.34 \pm 1.02$ | $67.93 \pm 1.97$ | 74.80 |


flows, become insufficient once congestion and spillback span multiple intersections, so the regional agent reacts shortsightedly to local vicinity rather than the region-scale structure of queues. Nevertheless, OneHop still outperforms Partially SEMI-CTDE, which lacks regional information altogether and therefore cannot exploit any cross intersection coordination, underscoring that even limited regional state can be helpful when combined with parameter sharing. FD exhibits an interesting trade-off: in most heavy flows where it runs, its larger parameter capacity (a separate DDQN per intersection) yields slightly better performance than OneHop, suggesting that, in the absence of strong regional signals, sheer model capacity can partially compensate. However, in W4 the FD model fails entirely to mitigate traffic congestion, whereas other algorithms remain stable and effective, reinforcing the importance of region-based design and shared parameters for robustness under extreme congestion. Finally, the actuated baseline is consistently outperformed by all learning-based models. In heavy flows, the gap in AWT and AQL becomes substantial, but even in light flows the learning-based policies retain a smaller yet persistent advantage, indicating that data-driven coordination yields meaningful gains over traditional detector-based control across the whole range of arrival distributions.

To complement the aggregate, episode-level statistics reported in Tables 5-8, we next examine how network performance evolves over simulation time within representative frozen test episodes drawn from the very same runs used to compute these tables. Instead of summarizing each run by a single scalar, these plots track the trajectories of queue length and waiting time of the network. These temporal perspectives, along with waiting time histograms (Figs. 9-10) reveals how each model responds to demand peaks, how it recovers from it and let us compare their performances during different arrival rates, thereby providing a more finegrained view of the mechanisms underlying the performance gaps observed in the tables.

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-19.jpg?height=1496&width=1718&top_left_y=192&top_left_x=174)
Figure 9: Intra-episode performance under light-demand arrivals. Figures (a-c) correspond to Flow G1 and figures (d-f) to Flow W1. (a,d) show the moving average waiting time; (b,e) show waiting time histograms. Bar height is the average vehicle count per bin; $(\mathrm{c}, \mathrm{f})$ show the moving average queue length. All figures are based on the same set of 10 runs in Tables 5-6.

For the light-demand flows (G1, W1), the temporal plots and waiting-time histograms reinforce the same hypothesis as the aggregate tables while revealing more detail about how each model behaves over a full episode. In the Gaussian flow G1, OneHop clearly dominates the other learningbased models in both queue length and waiting time traces (Figs. 9c, 9a): it keeps queues and delays lowest not only around the peak but also in the lower-demand periods before and after, indicating that its bounded-neighborhood regional information is exactly tuned to the spatial scale of interactions in these light arrival distributions. The actuated model, by contrast, performs particularly poorly during the peak, with pronounced spikes in both waiting time and queue length, which explains its consistently inferior episode-level averages; however, its trajectories before and after the peak are slightly better than OneHop, suggesting that a simple rule-based strategy can still be competitive when arrival rates are very low. In G1, Partially SEMI-CTDE maintains lower queues and waiting times than both FD and RegionWide in the off-peak periods, in line with the table results and confirming that regional parameter sharing improves sample efficiency even when only local information is used. Around the peak, these three models show broadly similar behavior, all lagging behind OneHop, but the queue length curves reveal that RegionWide starts to close the gap and can even slightly surpass OneHop in the very center of the Gaussian peak, hinting that whole-region aggregation becomes more helpful once instantaneous arrival approaches heavier rates. The Weibull flow W1 (Figs. 9f, 9d) mirrors most of these patterns with a key difference at peak:

![](https://cdn.mathpix.com/cropped/9764f506-697c-49a0-94dc-19c15363d878-20.jpg?height=1499&width=1718&top_left_y=192&top_left_x=174)
Figure 10: Intra-episode performance under heavy-demand arrivals. Figures (a-c) correspond to Flow G2 and figures (d-f) to Flow W3. (a,d) show the moving average waiting time; (b,e) show waiting time histograms. Bar height is the average vehicle count per bin; $(\mathrm{c}, \mathrm{f})$ show the moving average queue length. All figures are based on the same set of 10 runs in Tables 7-8.

OneHop again yields the lowest queues and waiting times and actuated again performs worst, but now RegionWide is clearly inferior to both FD and Partially SEMI-CTDE at the peak. This can be explained by the fact that the peak in G1 is more intense than the peak in W 1 , confirming that it is only under genuinely heavier arrivals that wholeregion summaries inject useful, relevant information that improves the model's decision making. Finally, the waitingtime histograms for both G1 and W1 (Figs. 9b, 9e) show that OneHop concentrates a much larger fraction of vehicles in the low-wait bins, with markedly fewer vehicles suffering long delays, whereas the other models exhibit heavier tails. This distributional view confirms that OneHop not only improves average performance but also delivers a better individual driving experience by reducing the likelihood of vehicles experiencing prolonged waiting times.

For the heavy-demand flows (G2, W3), the temporal plots again refine and support the aggregate picture from the tables, while clarifying when and why each model succeeds or fails. In the Gaussian flow G2 (Figs. 10c, 10a), the waiting time curves show that before the peak, both OneHop and the actuated models maintain the lowest delays, consistent with our earlier observation that OneHop is well suited to moderate arrivals and that a simple rule-based strategy can be competitive at low demand. In pre-peak arrivals, Partially SEMI-CTDE tracks these two reasonably well and clearly outperforms both FD and RegionWide, as expected from its parameter sharing and purely local information.

Around the peak, however, the ordering reverses: RegionWide becomes the clear best performer, keeping waiting time lowest, while OneHop, Partially SEMI-CTDE, and actuated all exhibit much higher delays; FD sits in between, worse than RegionWide but better than other three, likely because its larger number of learnable parameters grants it stronger representational capacity in the high-demand arrival rates. The most striking behavior occurs after the peak: Partially SEMI-CTDE and FD are unable to discharge the accumulated congestion and their waiting time and queue length curves remain high and even become worse, whereas OneHop and actuated recover quickly and achieve the best post-peak performance, with RegionWide trailing slightly behind them. This pattern suggests that the strong advantage of RegionWide in the episode-level metrics comes primarily from its ability to manage the peak itself; outside the peak it is not the best performer, but its superior control during the most congested period dominates the aggregate outcome. The queue length trajectories for G2 follow a similar pattern: RegionWide dominates at the peak, the gap to OneHop narrows after the peak, and OneHop and Partially SEMI-CTDE can even fall below actuated when regional information is absent, underscoring that in genuinely heavy demand, the presence and scale of regional information are critical. In W3 (Figs. 10f, 10d), the qualitative picture remains the same: RegionWide again dominates at the peak, and One-Hop together with actuated provide the best recovery after the peak, but here only Partially SEMI-CTDE fails to fully recover while FD manages to discharge more effectively than in G2, with all other relative comparisons preserved. The waiting-time histograms for G2 and W3 (Figs. 10b, 10e) further clarify these effects: the lowest waiting-time bin is dominated by OneHop, with actuated contributing the smallest fraction there, which aligns with our conclusion that OneHop is particularly well suited for lower and moderate arrival rates. The second bin is dominated by RegionWide, reflecting its behavior at peak: during the heaviest intervals, RegionWide is essentially the only model that keeps network-wide delays at a moderate and manageable level rather than allowing them to explode, so many vehicles accumulate in this intermediate waiting range. In subsequent bins corresponding to larger waiting times, RegionWide exhibits the lowest frequencies among all learning-based policies, confirming that under heavy flows it not only controls peak congestion more effectively but also substantially reduces the probability of very long individual delays.

Taken together, our detailed, multi-perspective analysis-spanning aggregate episode metrics, stepwise temporal profiles, and waiting-time distributions-shows that SEMI-CTDE with carefully designed regional information delivers robust improvements across a wide range of traffic configurations. OneHop is the most effective in light and moderately loaded traffic flows, where bounded-neighborhood summaries provide just the right level of coordination, while RegionWide is the best choice under heavy congestion, where whole-region aggregation is needed to manage spillback and prevent collapse. These all confirm the value of regional parameter sharing, which highlights that regioncentric semi-centralized learning is key to achieving superior network efficiency and less intense delay distributions.

## 7. Conclusion

In this work, we formulated urban traffic signal control as a region-based multi-agent reinforcement learning problem and introduced SEMI-CTDE architecture, a semi-centralized training, decentralized execution approach tailored to this setting. Beyond this, we provided a self-contained problem formulation for region-based MARL in TSC, explicitly formalizing regions, intersection agents, and regional agents together with their associated decision processes, composite state space and reward functions designed specifically to operate in region based environments. To the best of our knowledge, this is the first work to articulate these components within a unified region-centric paradigm, which can serve as a reusable foundation for subsequent research on coordinated traffic signal control. To obtain regions, we employed a fuzzy-graph $\alpha$-cut method to extract regions whose intersections are tightly interdependent in terms of traffic features, thereby aligning the learning architecture with the dominant flow dependencies in the network. The overall architecture combines topology and location-aware encoders, admissibility-aware action mapping, asynchronous eventdriven experience gathering, and regional parameter sharing via DDQN-based agents, enabling semi-centralized learning at region scope with fully decentralized execution. We instantiated this architecture with two concrete models, RegionWide and OneHop, that share all SEMI-CTDE backbones and differ only in the receptive field used for their regional components: whole-region summaries in RegionWide versus bounded one-hop neighborhoods in OneHop.

Comprehensive experiments on the $5 \times 5$ grid network under Gaussian and Weibull arrival distributions, structured around targeted comparisons, examined (i) the importance of composite local-regional state and reward design, (ii) the effect of regional parameter sharing against a fully decentralized baseline. The results closely align with the main ideas behind SEMI-CTDE: grouping tightly interdependent intersections into regions and coupling this regioning with composite state and reward formulations yields consistently superior performance compared with purely local learning and conventional rule-based control. The results further revealed a clear relation between receptive-field choice and arrival flow demand: OneHop is most effective under light and moderately demanded flows while RegionWide dominates under heavy flows. Together, these findings highlight that region-centric semi-centralized learning combined with carefully structured state and reward designs yields robust, interpretable gains over both purely local learning and traditional rule-based control.

Despite these contributions, our study has several limitations that suggest avenues for future work. First, the implemented models consider a restricted discrete action space
built from four logics with short/long durations; more complex phasing paradigms, as well as continuously variable green durations, are not explored here even though SEMICTDE itself can naturally accommodate them. Second, our state design relies on hand-crafted spatial and temporal aggregates. While this yields interpretability, it may underutilize the expressive power of modern deep models. A natural extension is to integrate learned feature extractors such as graph neural networks to capture finer-grained spatial structure over the road network and LSTM, or other sequence models to encode temporal dynamics. These extensions are all compatible with the SEMI-CTDE backbone, replacing or augmenting the manually designed feature blocks. Exploring these richer feature spaces, together with more general action parameterizations and larger-scale or real-world networks, forms a promising direction for future research on regionbased multi-agent traffic signal control under the SEMI-CTDE paradigm.

## References

Abdoos, M., 2021. Fuzzy graph and collective multiagent reinforcement learning for traffic signals control. IEEE Intelligent Systems 36, 48-55. doi:10.1109/MIS.2020.3000180.
Abdoos, M., Mozayani, N., Bazzan, A.L.C., 2011. Traffic light control in non-stationary environments based on multi agent q-learning, in: 2011 14th International IEEE Conference on Intelligent Transportation Systems (ITSC), pp. 1580-1585. doi:10.1109/ITSC.2011.6083114.
Abdulhai, B., Pringle, R., Karakoulas, G.J., 2003. Reinforcement learning for true adaptive traffic signal control. Journal of Transportation Engineering 129, 278-285. doi:10.1061/(ASCE)0733-947X(2003)129:3(278).
Ault, J., Hanna, J.P., Sharon, G., 2020. Learning an interpretable traffic signal control policy, in: Proceedings of the 19th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2020), p. 88-96. doi:10.5555/3407923.3407957.
Bao, J., Wu, C., Lin, Y., Zhong, L., Chen, X., Yin, R., 2023. A scalable approach to optimize traffic signal control with federated reinforcement learning. Scientific Reports 13, 19184. doi:10.1038/s41598-023-46074-3.
Bie, Y., Ji, Y., Ma, D., 2024. Multi-agent deep reinforcement learning collaborative traffic signal control method considering intersection heterogeneity. Transportation Research Part C: Emerging Technologies 164, 104663. URL: https://www.sciencedirect.com/science/article/pii/S0968090X24001840, doi:https://doi.org/10.1016/j.trc.2024.104663.
Bouktif, S., Cheniki, A., Ouni, A., El-Sayed, H., 2023. Deep reinforcement learning for traffic signal control with consistent state and reward design approach. Knowledge-Based Systems 267, 110440. doi:10.1016/j.knosys. 2023. 110440.
Cai, S., Fang, J., Xu, M., 2025. Xlight: An interpretable multiagent reinforcement learning approach for traffic signal control. Expert Systems with Applications 273, 126938. URL: https: //www.sciencedirect.com/science/article/pii/S0957417425005603, doi:https://doi.org/10.1016/j.eswa.2025.126938.
Casas, N., 2017. Deep deterministic policy gradient for urban traffic light control. arXiv preprint arXiv:1703.09035 .
Chu, T., Wang, J., Codecà, L., Li, Z., 2020. Multi-agent deep reinforcement learning for large-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems 21, 1086-1095. doi:10.1109/TITS. 2019. 2901791.
Eom, M., Kim, B.I., 2020. The traffic signal control problem for intersections: A review. European Transport Research Review 12, 50. URL: https://doi.org/10.1186/s12544-020-00440-8, doi:10.1186/s12544-020-00440-8.
Gu, H., Wang, S., Jia, D., Zhang, Y., Luo, Y., Mao, G., Wang, J., Gee Lim, E., 2025. Communication strategy on macro-and-micro traffic state in cooperative deep reinforcement learning for regional traffic signal control. IEEE Transactions on Intelligent Transportation Systems 26, 12183-12196. doi:10.1109/TITS.2025.3556931.
Gu, H., Wang, S., Ma, X., Jia, D., Mao, G., Lim, E.G., Wong, C.P.R., 2024. Large-scale traffic signal control using constrained network partition and adaptive deep reinforcement learning. IEEE Transactions on Intelligent Transportation Systems 25, 7619-7632. doi:10.1109/TITS. 2024.3352446.
van Hasselt, H., Guez, A., Silver, D., 2016. Deep reinforcement learning with double q-learning, in: Proceedings of the Thirtieth AAAI Conference on Artificial Intelligence (AAAI 2016), pp. 2094-2100. doi:10. 5555/3016100. 3016191.
Hu, K., Li, M., Song, Z., Xu, K., Xia, Q., Sun, N., Zhou, P., Xia, M., 2024. A review of research on reinforcement learning algorithms for multi-agents. Neurocomputing 599, 128068. URL: https: //www.sciencedirect.com/science/article/pii/S0925231224008397, doi:https://doi.org/10.1016/j.neucom.2024.128068.
INRIX, . INRIX 2024 Global Traffic Scorecard. Tech. Rep.. INRIX. URL: https://inrix.com/scorecard/.
Li, M., Pan, X., Liu, C., Li, Z., 2025. Federated deep reinforcement learning-based urban traffic signal optimal control. Scientific Reports 15, 11724. doi:10.1038/s41598-025-91966-1.
Li, Y., Zhang, Y., Li, X., Sun, C., 2024. Regional multi-agent cooperative reinforcement learning for city-level traffic grid signal control. IEEE/-CAA Journal of Automatica Sinica 11, 1987-1998. doi:10.1109/JAS. 2024.124365.
Liang, J., Du, X., Liu, Y., et al., 2025. A survey on multi-agent reinforcement learning for adaptive transportation solutions. SN Computer Science 6, 955. doi:10.1007/s42979-025-04475-3.
Liang, X., Du, X., Wang, G., Han, Z., 2019. A deep reinforcement learning network for traffic light cycle control. IEEE Transactions on Vehicular Technology 68, 1243-1253. doi:10.1109/TVT. 2018. 2890726.
Liu, B., Ding, Z., 2022. A distributed deep reinforcement learning method for traffic light control. Neurocomputing 490, 390-399. URL: https: //www.sciencedirect.com/science/article/pii/S092523122101818X, doi:https://doi.org/10.1016/j.neucom.2021.11.106.
Liu, B., Liu, X., Chen, C., Huang, J., Ding, Z., 2025. Decentralized neighboring information fusion for traffic network signal control. Neurocomputing 650, 130834. URL: https://www.sciencedirect.com/science/ article/pii/S0925231225015061, doi:https://doi.org/10.1016/j.neucom. 2025.130834.
Lopez, P.A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y.P., Hilbrich, R., Lücken, L., Rummel, J., Wagner, P., Wießner, E., 2018. Microscopic traffic simulation using sumo, in: The 21st IEEE International Conference on Intelligent Transportation Systems, IEEE. URL: https://elib.dlr.de/124092/.
Lu, Y., Li, C., Yu, H., Wang, H., 2025. Soft actor-critic based regional traffic signal control in connected environment and its application in priority signal control. Journal of Intelligent Transportation Systems URL: https://www.sciencedirect.com/science/ article/pii/S1547245025000325, doi:https://doi.org/10.1080/15472450. 2025. 2532724.
Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A.A., Veness, J., Bellemare, M.G., Graves, A., Riedmiller, M., Fidjeland, A.K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., Hassabis, D., 2015. Human-level control through deep reinforcement learning. Nature 518, 529-533. doi:10. 1038/nature14236.
Noaeen, M., Naik, A., Goodman, L., Crebo, J., Abrar, T., Abad, Z., Bazzan, A., Far, B., 2022. Reinforcement learning in urban network traffic signal control: A systematic literature review. Expert Systems with Applications 199, 116830. doi:10.1016/j.eswa.2022.116830.
Rasheed, F., Yau, K., Noor, R.M., Wu, C., Low, Y.C., 2020. Deep reinforcement learning for traffic signal control: A review. IEEE Access 8, 208016-208044. doi:10.1109/ACCESS.2020.3034141.
Ren, F., Dong, W., Zhao, X., Zhang, F., Kong, Y., Yang, Q., 2024. Two-layer coordinated reinforcement learning for traffic signal control in traffic network. Expert Systems with Applications 235, 121111. URL: https://www.sciencedirect.com/science/article/pii/ S0957417423016135, doi:https://doi.org/10.1016/j.eswa.2023.121111.

Saadi, A., Abghour, N., Chiba, Z., Moussaid, K., Ali, S., 2025. A survey of reinforcement and deep reinforcement learning for coordination in intelligent traffic light control. Journal of Big Data 12, 84. URL: https://journalofbigdata.springeropen.com/articles/10. 1186/s40537-025-01104-x, doi:10.1186/s40537-025-01104-x.
Saeedmanesh, M., Geroliminis, N., 2016. Clustering of heterogeneous networks with directional flows based on "snake" similarities. Transportation Research Part B: Methodological 91, 250-269. URL: https://www.sciencedirect.com/science/article/pii/S0191261515302605, doi:https://doi.org/10.1016/j.trb.2016.05.008.
Song, X.B., Zhou, B., Ma, D., 2024. Cooperative traffic signal control through a counterfactual multi-agent deep actor critic approach. Transportation Research Part C: Emerging Technologies 160, 104528. URL: https://www.sciencedirect.com/science/article/pii/S0968090X24000494, doi:https://doi.org/10.1016/j.trc.2024.104528.
Spall, J.C., 1992. Multivariate stochastic approximation using a simultaneous perturbation gradient approximation. IEEE Transactions on Automatic Control 37, 332-341. doi:10.1109/9.119632.
Sutton, R.S., Barto, A.G., 2018. Reinforcement Learning: An Introduction. 2 ed., MIT Press, Cambridge, MA.
Tan, T., Bao, F., Deng, Y., Jin, A., Dai, Q., Wang, J., 2020. Cooperative deep reinforcement learning for large-scale traffic grid signal control. IEEE Transactions on Cybernetics 50, 2687-2700. doi:10.1109/TCYB. 2019. 2904742.
Wang, T., Zhu, Z., Zhang, J., Tian, J., Zhang, W., 2024. A large-scale traffic signal control algorithm based on multi-layer graph deep reinforcement learning. Transportation Research Part C: Emerging Technologies 162, 104582. URL: https://www.sciencedirect.com/science/article/pii/S0968090X24001037, doi:https://doi.org/10.1016/j.trc.2024.104582.
Watkins, C.J.C.H., Dayan, P., 1992. Q-learning. Machine Learning 8, 279-292. doi:10.1007/BF00992698.
Wu, T., Zhou, P., Liu, K., Yuan, Y., Wang, X., Huang, H., Wu, D.O., 2020. Multi-agent deep reinforcement learning for urban traffic light control in vehicular networks. IEEE Transactions on Vehicular Technology 69, 8243-8256. doi:10.1109/TVT. 2020. 2997896.
Xing, Y., Li, W., Liu, W., Li, Y., Zhang, Z., 2022. A dynamic regional partitioning method for active traffic control. Sustainability 14. URL: https://www.mdpi.com/2071-1050/14/16/9802, doi:10.3390/su14169802.
Yang, Q., Zhang, X., Xu, X., Mao, X., Chen, X., 2023. Urban congestion pricing based on relative comfort and its impact on carbon emissions. Urban Climate 49, 101431. URL: https: //www.sciencedirect.com/science/article/pii/S2212095523000251, doi:https://doi.org/10.1016/j.uclim.2023.101431.
Yau, K.L.A., Qadir, J., Khoo, H.L., Ling, M.H., Komisarczuk, P., 2017. A survey on reinforcement learning models and algorithms for traffic signal control. ACM Computing Surveys 50. doi:10.1145/3068287.
Yi, C., Wu, J., Ren, Y., Ran, Y., Lou, Y., 2022. A spatial-temporal deep reinforcement learning model for large-scale centralized traffic signal control, in: 2022 IEEE 25th International Conference on Intelligent Transportation Systems (ITSC), pp. 275-280. doi:10.1109/ITSC55140. 2022. 9922459.
Zhao, H., et al., 2024. A survey on deep reinforcement learning approaches for traffic signal control. Expert Systems with Applications 234, 119186. doi:10.1016/j.eswa.2024.2586.


[^0]:    *Corresponding author.
    E-mail address: m_abdoos@sbu.ac.ir (M. Abdoos).
    ${ }^{1}$ Co-first authors. These authors contributed equally to this work and are listed in alphabetical order.

