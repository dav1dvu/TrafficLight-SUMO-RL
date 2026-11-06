# HALO: Hierarchical Reinforcement Learning for Large-Scale Adaptive Traffic Signal Control 

Yaqiao Zhu<br>yz1034@exeter.ac.uk<br>University of Exeter<br>Department of Computer<br>Science<br>Exeter, UK

Hongkai Wen<br>hongkai.wen@warwick.ac.uk University of Warwick<br>Department of Computer<br>Science<br>Coventry, UK

Geyong Min<br>g.min@exeter.ac.uk<br>University of Exeter<br>Department of Computer<br>Science<br>Exeter, UK

Man Luo*<br>m.luo@exeter.ac.uk<br>University of Exeter<br>Department of Computer<br>Science<br>Exeter, UK


#### Abstract

Adaptive traffic signal control (ATSC) is essential for mitigating urban congestion in modern smart cities, where traffic infrastructure is evolving into interconnected Web-of-Things (WoT) environments with thousands of sensing-and-control nodes. However, existing methods face a critical scalability-coordination tradeoff: centralized approaches optimize global objectives but become computationally intractable at city scale, while decentralized multi-agent methods scale efficiently yet lack network-level coherence, resulting in suboptimal performance. In this paper, we present HALO, a hierarchical reinforcement learning framework that addresses this tradeoff for large-scale ATSC. HALO decouples decision-making into two levels: a high-level global guidance policy employs Transformer-LSTM encoders to model spatio-temporal dependencies across the entire network and broadcast compact guidance signals, while lowlevel local intersection policies execute decentralized control conditioned on both local observations and global context. To ensure better alignment of global-local objectives, we introduce an adversarial goal-setting mechanism where the global policy proposes challenging-yet-feasible network-level targets that local policies are trained to surpass, fostering robust coordination. We evaluate HALO extensively on multiple standard benchmarks, and a newly constructed large-scale Manhattan-like network with 2,668 intersections under real-world traffic patterns, including peak transitions, adverse weather and holiday surges. Results demonstrate HALO shows competitive performance and becomes increasingly dominant as network complexity grows across small-scale benchmarks, while delivering the strongest performance in all large-scale regimes, offering up to 6.8\% lower average travel time and 5.0\% lower average delay than the best state-of-the-art.


## CCS Concepts

- Networks → Network design and planning algorithms; • Computing methodologies → Multi-agent systems.

[^0]
## Keywords

Web-of-Things, traffic signal control, hierarchical reinforcement learning

## ACM Reference Format:

Yaqiao Zhu, Hongkai Wen, Geyong Min, and Man Luo. 2026. HALO: Hierarchical Reinforcement Learning for Large-Scale Adaptive Traffic Signal Control. In Proceedings of the ACM Web Conference 2026 (WWW '26), April 13-17, 2026, Dubai, United Arab Emirates. ACM, New York, NY, USA, 12 pages. https://doi.org/10.1145/3774904.3792352

## Resource Availability:

The source code of this paper has been made publicly available at https: //github.com/Julietjobs/HALO.

## 1 Introduction

In modern smart cities, traffic infrastructure is rapidly evolving into a dense Web-of-Things (WoT) environment. Intersections are no longer isolated points with traffic lights; they have become interconnected sensing-and-control nodes in a citywide web, transforming urban road networks into an integrated, city-scale system. This paradigm shift presents a tangible opportunity for globally coordinated traffic management, where adaptive traffic signal control (ATSC) - systems that continuously adjust signal behaviour (e.g., cycle length, splits and offsets) in response to real-time data (e.g., from inductive loop detectors, roadside cameras, and connected vehicles) to reduce delay, queues, and stops - is increasingly deployed in practice. However, in real-world operation ATSC unfolds within a tightly coupled web of cause and effect: a small timing change at one intersection can reshape platoons, trigger queue spillback, or fracture green waves several corridors away. These interactions are non-linear, potentially delayed, and fundamentally non-local, so consequences often emerge far from where they originate. Optimizing such a dynamic, interactive system clearly exceeds the scope of the traditional static, rule-based approaches [17, 25], which typically fail to account for emergent, system-wide dynamics.

Recently, Reinforcement Learning (RL) has become a promising paradigm for ATSC, which aims to learn a policy that maps the observed traffic states (e.g., queues/waiting times, current signal phase) to signal actions (e.g., phase changes, green splits, cycle length/offset), so that a certain reward function (e.g., negative delay/queues/stops, or throughput) is maximized [10, 14, 22]. Broadly speaking, RL-based ATSC approaches can be categorized into two classes, depending on how control decisions are coordinated, as shown in Figure 1a. Centralized RL based ATSC approaches typically employ a single agent controlling all intersections over the entire

![](https://cdn.mathpix.com/cropped/e64787f4-a1c0-45af-8325-ff37c21f6c89-02.jpg?height=597&width=836&top_left_y=288&top_left_x=185)
Figure 1: (a) Traditional centralized vs. decentralized (multiagnet) reinforcement learning (RL) paradigms for ATSC. (b) The proposed HALO framework, which uses a global policy to provide guidance to decentralized local policies.

road network, and therefore optimize a global objective - often can discover globally optimal policy but become computationally intractable as the joint state-action space explodes. On the other hand, decentralized RL (multi-agent RL) based ATSC methods assign an agent to each intersection, improving scalability but risking local myopia - agents may stuck in policies that lack coordination among the others, leading to suboptimal decisions that hinder overall performance across the entire road network. To mitigate this, recent multi-agent RL (MARL) based ATSC approaches typically adopt different forms of communication and/or coordination techniques, e.g., graph-attention messaging [31], pressure-based parameter sharing [6], non-local attention [19], and dynamic grouping [20] to balance coordination and local decisions between agents. Despite successes in certain cases, those approaches still face key limitations when considered in the real world: (i) scalability is bought at the cost of global coherence, where communication and coordination between agents (e.g., neighbor-only messaging or clustering of groups) are rather flat and only happen regionally, leaving global dynamics under-modeled; (ii) agents often struggle to account for effects that emerge far from, and/or long after certain actions being made - they do not have explict mechnisms to capture the nonlocal, long-range dependencies which are common in real-world traffic conditions; (iii) most of them are trained with limited synthetic benchmarks or rather simplified configurations, and thus learned policies are often brittle under real-world dynamics, e.g., peak hours, incidents, holiday rush or advsese weather.

To address these challenges, in this paper we propose HALO, a novel hierarchical reinforcement learning framework with adversarial goal-setting for large-scale adaptive traffic signal control. At its core, HALO separates what the entire road network should achieve from how each road intersection should act: it is designed to directly tackle the scalability-coordination trade-off through a two-level architecture, as shown in Figure 1b. It learns a global guidance policy and local intersection policy respectively, where the former acts as a high-level controller that processes aggregated features of traffic over the whole road network and periodically broadcasts guidance vectors indicating global priorities (e.g., congestion due to incidents), while the latter is per-junction policy that selects signal actions from their local observations, conditioned on the received global guidance. Training is end-to-end with a mixed global-local objective (using a centralized critic during learning), while execution is fully decentralized apart from the lightweight broadcast of guidance vectors. More importantly, HALO considers an adversarial goal setting mechanism, where the global guidance policy is rewarded for proposing challenging-but-feasible goals, while local policies are trained to beat those goals - turning the global-local coupling into a minimax game that avoids trivial solutions and fosters more robust alignment between local executions and global coordination at scale. More concretely, our technical contributions are as follows:

- We propose HALO, a novel hierachical RL framework to solve the critical trade-off between scalability and coordination in large-scale ATSC, which decouples the city-scale objectives (via a global guidance policy) and local decisions (via local intersection policies) in an organic way, so that high-level traffic dynamics and context can be injected into the decentralized control of traffic signals, enabling agents to make locally adaptive decisions with citywide awareness.
- We introduce a novel joint optimization mechanism for both global and local policies via adversarial goal setting. We let the global guidance policy learn to propose challenging but feasible goals, while local intersection policies are trained to exceed them - enhancing coordination between agents while improving sample efficiency under sparse rewards.
- We conduct an extensive evaluation of HALO on both standard benchmarks and a large-scale Manhattan-like setting (containing 2668 intersections), with three real-world traffic patterns (peak transition, adverse weather, holiday rush). Results show that HALO outperforms state-of-the-art MARL-based ATSC baselines, offering up to 6.8\% and 5.0\% improvements in average trip time and delays respectively, with significant gains under realistic flows in large-scale road networks.

## 2 Related Work

Adaptive Traffic Signal Control (ATSC). ATSC dynamically adjusts traffic light behavior to improve traffic flow across a road network. Traditional methods [17, 25, 27]rely on heuristics or local feedback and struggle under non-stationary, uncertain demand. Earlier learning-based work - kernel methods and single-agent reinforcement learning [2, 7, 12, 13, 24] adopt centralized control paradigm: therefore effective on small networks but failing to scale because the joint state-action space grows exponentially with the number of intersections.
Multi-agent RL (MARL) for ATSC. MARL-based ATSC approaches assign one agent per intersection. Many approaches adopt centralized training with decentralized execution - causing agents to behave uncoordinatedly at inference, so local gains can degrade global performance [3, 8, 9, 35]. To encourage coordination, recent work adds explicit collaboration, e.g. neighbor messaging with graph neural networks [30, 38]. However, these mechanisms operate only within limited regions and do not provide citywide context, leaving a mismatch between local optimization and global objectives.

![](https://cdn.mathpix.com/cropped/e64787f4-a1c0-45af-8325-ff37c21f6c89-03.jpg?height=621&width=653&top_left_y=292&top_left_x=273)
Figure 2: Four-leg signalized intersection with eight nonconflicting phases (A-H).

ATSC for Large-Scale Road Networks. Recently there has been a growing interest in pushing ATSC for city-scale road networks - where scalability and global coordination must be achieved simultaneously. For instance, MPLight [6] uses pressure-based rewards with parameter sharing, demonstrating feasibility at high intersection counts. To capture longer-range dependencies, DenseLight [19] applies non-local attention with low-rank decomposition, while GPLight [20] forms dynamically clustered groups for agents. Beyond a single city, X-Light, FedLight, and MetaLight/MetaVIM employ meta-/federated learning to improve crossscenario transfer [16, 34, 36, 39]. However these approaches either trade citywide coordination for efficiency (limited by neighborhood or group-bounded coordination), or incur prohibitive computation/communication costs to model interactions across the whole road networks.
Hierarchical Reinforcement Learning (HRL). HRL approaches typically structure policies across multiple levels, so that high-level policies set goals while low-level ones execute them [1, 5, 11, 23, 28, 29]. This separation improves exploration and captures long-range dependencies, which are essential in the ATSC context. However, most of the existing HRL-based ATSC approaches either: (i) employ a centralized manager that issues sub-goals to all interactions - capturing some global structure but losing scalability [37]; or (ii) learn per-intersection actions without a shared citywide signal - scalable but still locally myopic and sensitive to action design [32, 33]. Moreover, hand-crafted sub-goal spaces often cannot cope well with the diverse, time-varying traffic patterns in the real world. In contrast, our approach adopts a globally guided, decentralized HRL formulation: a lightweight global guidance signal conditions all local controllers, and adversarial goal setting encourages informative, non-trivial solutions robust to real-world traffic dynamics.

## 3 Problem Definition

### 3.1 Preliminaries

Traffic Intersections. An intersection refers to a location in the road network where two or more roads cross or merge, typically equipped with traffic signals to regulate vehicle movement. Figure 2 shows a typical example: a standard four-leg intersection (also called a four-arm intersection), where four roads meet, forming a cross shape. Each approach (leg) contains three incoming lanes $l_{\text {in }}$ dedicated to left-turn, through, and right-turn movements, and typically three corresponding outgoing lanes $l_{\text {out }}$.
Signal Phase. A signal phase is the set of non-conflicting movements that receive right-of-way simultaneously at an intersection. As illustrated in Figure 2, a standard intersection typically adopts eight phases, each governing vehicle movements such as left turns, through movements, and right turns. In some scenarios, a single incoming lane may accommodate multiple movement directions. For example, in the Arterial $4 \times 4$ scenario, certain lanes serve both through and right-turning vehicles. Additionally, in accordance with real-world practices, right-turning vehicles are not regulated by traffic signals.
Pressure. Pressure is a metric used to quantify the imbalance of traffic flow at an intersection, specifically between incoming and outgoing lanes. It is typically defined as the difference between the queue lengths (or vehicle densities) of incoming and outgoing lanes for a specific movement. The total pressure $P$ for a phase is usually calculated as the sum of pressures over all movements controlled by that phase: $P=\sum_{(i, j)}\left(q_{i}-q_{j}\right)$, where $q_{i}$ is the number of vehicles on the incoming lane $l_{i n}^{i}$, and $q_{j}$ is that on the corresponding outgoing lane $l_{\text {out }}^{j}$, as shown in Figure 2.

### 3.2 Problem Formulation

We formulate the large-scale ATSC problem as a Hierarchical Multiagent Markov Decision Process (H-MMDP), defined by the tuple $\langle\mathcal{I}, \mathcal{S}, \mathcal{O}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma\rangle$, where $\mathcal{I}=\{1,2, \ldots, N\}$ is the set of $N$ intersections, each controlled by a local intersection policy agent with shared parameters. $\mathcal{S}$ denotes the global state space, capturing the complete traffic configuration across the network. $O=\left\{o_{i}\right\}_{i \in \mathcal{I}}$ represents the set of local observations, where each $o_{i}$ includes intersection $i$ 's local traffic state, neighboring information, and global guidance from the global policy. $\mathcal{A}=\mathcal{A}^{H} \times \mathcal{A}^{L}$ is the hierarchical action space, where $\mathcal{A}^{H}$ is the global policy's action space (generating global sub-goals), and $\mathcal{A}^{L}=\prod_{i \in \mathcal{I}} \mathcal{A}_{i}^{L}$ is the joint local action space with each $\mathcal{A}_{i}^{L}$ representing signal phase selections at intersection $i . \mathcal{P}: \mathcal{S} \times \mathcal{A} \rightarrow \Delta(\mathcal{S})$ is the state transition function. $\mathcal{R}: \mathcal{S} \times \mathcal{A} \rightarrow \mathbb{R}$ is the reward function combining global and local objectives. $\gamma \in[0,1)$ is the discount factor.

The joint policy $\pi$ is factorized into two levels that operate at different temporal and spatial scales. At the global level, the global policy observes aggregated network state $s \in \mathcal{S}$ and periodically generates a global guidance signal $g^{t}=\left(F_{g}, G^{t}\right)$, where $F_{g}$ is a compact embedding providing contextual awareness and $G^{t}=\left(G_{w}^{t}, G_{q}^{t}\right)$ specifies measurable network-level targets for waiting time and queue length. At the intersection level, each agent $i$ observes its local state $o_{i}$ (including local traffic conditions, neighbor information, and the global guidance $g^{t}$ ) and selects a signal action $a_{i}^{L} \in \mathcal{A}_{i}^{L}$. All local intersection policy agents share the same network parameters but act based on their respective local observations. The factorized joint policy can be expressed as:

$$
\pi\left(a^{H},\left\{a_{i}^{L}\right\}_{i \in \mathcal{I}} \mid s\right)=\pi^{H}\left(g^{t} \mid s\right) \cdot \prod_{i=1}^{N} \pi^{L}\left(a_{i}^{L} \mid o_{i}, g^{t}\right)
$$

The reward function $\mathcal{R}$ integrates both global coordination and local efficiency:

$$
\mathcal{R}\left(s, g^{t},\left\{a_{i}^{L}\right\}_{i \in \mathcal{I}}, s^{\prime}\right)=\mathcal{R}^{H}\left(s, g^{t}, s^{\prime}\right)+\sum_{i \in \mathcal{I}} \mathcal{R}_{i}^{L}\left(o_{i}, a_{i}^{L}, o_{i}^{\prime}\right)
$$

where $\mathcal{R}^{H}$ evaluates the alignment between achieved network-level performance and the global policy's targets $G^{t}$, and $\mathcal{R}_{i}^{L}$ measures local traffic efficiency (e.g., queue length, waiting time, pressure) at intersection $i$. The goal is to learn a joint policy that maximizes the expected cumulative reward:

$$
\max _{\pi} \mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^{t} \mathcal{R}\left(s_{t}, g^{t},\left\{a_{i, t}^{L}\right\}_{i \in \mathcal{I}}, s_{t+1}\right)\right]
$$

This hierarchical formulation enables HALO to maintain global coordination through the global policy's guidance signals while preserving scalability through decentralized local intersection policies execution.

## 4 Methodology

Large-scale ATSC requires both (i) global coordination across distant intersections and (ii) local responsiveness to rapidly changing queues. HALO resolves this by decoupling "global planning" and "local execution": a global guidance policy summarizes network-wide dynamics and sets a compact global goal, while decentralized local intersection policies make per-intersection decisions conditioned on both local observations and the global guidance.

As shown in Figure 3, the high-level global policy employs Transformer and LSTM modules to capture spatiotemporal patterns of the entire network and generates compact global goals, while a sharedparameter local intersection policy makes real-time intersectionlevel decisions by combining local states with this global guidance. To enhance efficiency under sparse rewards and multi-agent objectives, an adversarial training mechanism is introduced in which the global policy sets progressively more challenging goals and the local intersection policy adapts to outperform them, thereby achieving globally consistent yet locally adaptive control.

### 4.1 Global Guidance Policy

Purely local collaboration often misses long-range dependencies, while fully centralized attention across thousands of intersections is computationally prohibitive. We therefore (i) aggregate intersections into $M$ subregions to keep global modeling compact, (ii) capture spatial coupling across subregions per time step via a Transformer with a learnable global token, and (iii) model temporal evolution with an LSTM. The global guidance policy outputs two signals: a global guidance embedding $F_{g}$ fed to all intersections to enhance context awareness, and a measurable global target $G^{t}=\left(G_{w}^{t}, G_{q}^{t}\right)$ that specifies desired network-level congestion and waiting levels (i.e. Sub-Goal in Figure 3).
4.1.1 Input Representation. We partition the network into $M$ subregions $\mathcal{Z}=\left\{z_{1}, \ldots, z_{M}\right\}$. At time $t$, each subregion $z$ produces a regional feature vector $\mathbf{s}_{z}^{t} \in \mathbb{R}^{d_{\text {reg }}}$ that summarizes its local traffic status and spatial context. Concretely, the regional state aggregates: (i) intensity signals reflecting demand and congestion, such as the total number of stopped vehicles and cumulative waiting time within the subregion; (ii) throughput- and density-related indicators, including the total vehicle count and average lane occupancy aggregated over the subregion's intersections and incoming lanes; and (iii) spatial coordinates that encode the subregion's location in the city grid, enabling the model to correlate geography with recurrent congestion patterns. Over a temporal window of length $T$, we form $\mathrm{S}_{z}=\left[\mathrm{s}_{z}^{1}, \ldots, \mathrm{~s}_{z}^{T}\right] \in \mathbb{R}^{T \times d_{\text {reg }}}$ for each $z$, preserving short-term dynamics needed by the global guidance policy for forecasting and target setting.
4.1.2 Transformer Encoding Across Subregions. We apply spatial self-attention per time step to exchange information across subregions while keeping the temporal axis outside the Transformer. For each $t$, we prepend a learnable global token $\mathbf{x}_{\mathrm{cls}} \in \mathbb{R}^{d_{\text {reg }}}$ and form

$$
\mathbf{X}^{t}=\left[\mathbf{x}_{\mathrm{cls}}, \mathbf{s}_{1}^{t}, \ldots, \mathbf{s}_{M}^{t}\right] \in \mathbb{R}^{(M+1) \times d_{\mathrm{reg}}} .
$$

We add sinusoidal positional encodings over subregion indices to preserve spatial order, obtaining $\mathrm{X}_{\text {pos }}^{t}$. The Transformer encoder yields

$$
\left[\mathbf{E}_{G}^{t}, \mathbf{E}_{1}^{t}, \ldots, \mathbf{E}_{M}^{t}\right]=\text { TransformerEncoder }\left(\mathbf{X}_{\text {pos }}^{t}\right) .
$$

Here $\mathbf{E}_{G}^{t}$ summarizes the global spatial context at time $t$ (global token), while $\mathbf{E}_{z}^{t}$ encodes subregion $z$ with cross-region attention. We define the global guidance embedding as $F_{g} \triangleq \mathrm{E}_{G}^{T}$ at the current step and broadcast it to all intersections as part of their observations.
4.1.3 LSTM-based Sub-goal Generation. To provide measurable global targets that align local decisions, we model temporal evolution for each subregion and then aggregate to produce a networklevel target. We first arrange subregion embeddings across the window:

$$
\hat{\mathbf{E}}_{z}=\left[\mathbf{E}_{z}^{1}, \ldots, \mathbf{E}_{z}^{T}\right] \in \mathbb{R}^{T \times d_{\mathrm{reg}}}, \quad z=1, \ldots, M .
$$

Each $\hat{\mathbf{E}}_{z}$ is passed to an LSTM, yielding a final hidden state $\mathbf{h}_{z}^{T} \in \mathbb{R}^{d_{\text {hidden }}}$. We aggregate subregions and project to a 2-D global target:

$$
\mathbf{u}=\left[\mathbf{h}_{1}^{T}\|\cdots\| \mathbf{h}_{M}^{T}\right], \quad G^{t}=\left(G_{w}^{t}, G_{q}^{t}\right)=\psi(\mathbf{u}) \in \mathbb{R}^{2},
$$

where $\psi(\cdot)$ is a lightweight MLP, || represents concatenation. $G^{t}$ serves as the network-level target for total waiting time and total queue length at step $t$, complementing the representation $F_{g}$. We decouple their roles: $F_{g}$ enhances decision context at intersections; $G^{t}$ shapes the global objective for training and evaluation.

### 4.2 Local Intersection Policy

Global guidance policy provides both global representations and high-level optimization objectives, while the core responsibility of the local intersection policy is to perform real-time adaptive traffic signal control decisions at each intersection based on comprehensive observation information. Intersections must react to local conditions but stay aligned with global congestion relief. We therefore fuse (i) locally encoded states with (ii) dynamically weighted nearest-neighbor features and (iii) the global guidance $F_{g}$ from the global guidance policy. This preserves directionality and responsiveness while injecting compact global context.

Each intersection is modeled as an independent agent, and all agents share the same network parameters. The local intersection policy integrates local traffic observations from the surrounding

![](https://cdn.mathpix.com/cropped/e64787f4-a1c0-45af-8325-ff37c21f6c89-05.jpg?height=780&width=1751&top_left_y=286&top_left_x=187)
Figure 3: An overview of the two-level HALO pipeline. The global policy (yellow) compresses regional states with a Transformer and LSTMs to produce a broadcast guidance $F_{g}$ and a measurable sub-goal $G^{t}$; the local intersection policy (blue) forms perjunction observations from the target node and its nearest neighbors, applies MLP + direction-aware graph attention, appends $F_{g}$ for Actor-Critic control; adversarial losses $\mathcal{L}_{\text {Global }}, \mathcal{L}_{\mathrm{AC}}, \mathcal{L}_{\text {Goal }}$ couple the two levels and drive the next-state feedback.

neighbors with the global guidance representation provided by the global guidance policy, thereby constructing a final observation with multi-scale information awareness. This final observation serves as the input to both the policy and value networks within an Actor-Critic framework.
4.2.1 Local Observation Encoding. At each time step, the local observation for a given intersection is composed of its own state and the states of its four nearest neighboring intersections, resulting in a total of five observation vectors. The information from neighboring intersections is dynamically weighted according to its relative importance at the current time step. This design captures both the temporal variability and directional sensitivity of traffic flow. For instance, during morning or evening rush hours, different neighbors may serve as upstream intersections that carry major incoming traffic.

Let $\mathbf{o}_{v}^{t} \in \mathbb{R}^{k}$ denote the raw $k$-dimensional observation vector of intersection $v$ at time $t$. Let $\mathcal{N}(v)$ denote the set of its four nearest neighboring intersections. At time $t$, each observation $\mathbf{o}_{v}^{t}$ is first encoded into an intermediate representation $\mathbf{h}_{v}^{t}$ via a shared Multilayer Perceptron (MLP). The specific observation features are detailed in the Appendix A
4.2.2 Dynamic Neighbor Aggregation. Intersections must respond to rapidly changing local conditions while avoiding myopic behaviors that propagate congestion. Simple averaging of neighbor messages over-smooths directional signals (e.g., dominant upstream inflow), while dense long-range message passing amplifies noise and incurs high cost at city scale. To balance efficiency and sensitivity, we adopt a lightweight, direction-aware neighbor aggregation that learns attention weights over a fixed set of nearest neighbors and concatenates the weighted features, preserving directional information and mitigating over-smoothing.

Let $\mathbf{H}^{t}=\left[\mathbf{h}_{1}^{t}, \ldots, \mathbf{h}_{N}^{t}\right] \in \mathbb{R}^{N \times F}$ be the encoded features at time $t$ and let $\mathrm{A} \in \mathbb{R}^{N \times N}$ denote the adjacency where $A_{i j}=1$ if node $j \in \mathcal{N}(i)$, with $\mathcal{N}(i)$ the four nearest neighbors measured along the road network. For each valid edge ( $i, j$ ) with $A_{i j}=1$, we compute an attention score:

$$
e_{i j}=\operatorname{LeakyReLU}\left(\mathbf{a}^{\top}\left[\mathbf{h}_{i}^{t} \| \mathbf{h}_{j}^{t}\right]\right), \quad \alpha_{i j}=\operatorname{softmax}_{j \in \mathcal{N}(i)}\left(e_{i j}\right)
$$

where $\mathbf{a} \in \mathbb{R}^{2 F}$ is a learnable vector and $\|$ denotes concatenation. The final neighbor-augmented representation concatenates the self feature with directionally weighted neighbor features:

$$
\mathbf{z}_{i}^{t}=\mathbf{h}_{i}^{t}\left\|\alpha_{i j_{1}} \mathbf{h}_{j_{1}}^{t}\right\| \alpha_{i j_{2}} \mathbf{h}_{j_{2}}^{t}\left\|\alpha_{i j_{3}} \mathbf{h}_{j_{3}}^{t}\right\| \alpha_{i j_{4}} \mathbf{h}_{j_{4}}^{t} \in \mathbb{R}^{5 F} .
$$

If fewer than four neighbors exist, we zero-pad to keep a fixed width. Finally, we attach the global policy's guidance embedding by forming $\mathbf{o}_{i}^{\text {final }, t}=\mathbf{z}_{i}^{t} \| F_{g}$, which is fed to the actor and critic to enable globally consistent yet locally responsive control.

### 4.3 Joint Optimization

In this section, we describe the joint optimization mechanism integrating global guidance policy and local intersection policy under an adversarial hierarchical reinforcement learning framework. We elaborate on reward definitions, trajectory formulation, and adversarial loss functions.
4.3.1 Reward and Trajectory. Each intersection $i$ receives a local reward at time $t$ :

$$
r_{i}^{t}=-\left(q l_{i}^{t}+w t_{i}^{t}+d t_{i}^{t}+p s_{i}^{t}\right)+s s_{i}^{t},
$$

where $q l, w t, d t, p s, s s$ denote queue length, waiting time, delay time, pressure, and speed score, respectively. The global guidance policy provides a measurable global target $G^{t}=\left(G_{w}^{t}, G_{q}^{t}\right)$ for the total waiting time $W_{\text {global }}^{t}$ and total queue length $Q_{\text {global }}^{t}$ at step $t$. To

Table 1: Characteristics of evaluation scenarios. Left: 5 small-scale benchmarks; Right: a large-scale Manhattan-like scenario.
| Scenarios | Cologne8 | Grid4×4 | Arterial $4 \times 4$ | Ingolstadt21 | Grid5×5 | Manhattan2668 |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  |  |  |  |  | Config 1 | Config 2 | Config 3 |
| Country | Germany | Synthetic | Synthetic | Germany | Synthetic | United States | United States | United States |
| \# Intersections | 8 | 16 | 16 | 21 | 25 | 2668 | 2668 | 2668 |
| Min flow (/s) | 0.037 | 0.018 | 0.026 | 0.039 | 0.033 | 1.389 | 1.944 | 4.167 |
| Max flow (/s) | 0.059 | 0.038 | 0.185 | 0.209 | 0.379 | 6.944 | 5.139 | 7.639 |
| Flow type | Morning peak Real flow | Multi-modal Gaussian | Multi-modal Gaussian | Morning peak Real flow | Multi-modal Gaussian | Peak Transition Real flow | Adverse Weather Real flow | Holiday Rush Real flow |


encourage surpassing the target while keeping the signal wellbehaved, we adopt a margin-based hinge formulation:

$$
r_{g}^{t}=-\left[\beta_{w}\left(W_{\text {global }}^{t}-G_{w}^{t}\right)_{+}+\beta_{q}\left(Q_{\text {global }}^{t}-G_{q}^{t}\right)_{+}\right],
$$

where $(x)_{+}=\max (0, x)$ and $\beta_{w}, \beta_{q}>0$ weight the two global metrics. The per-step total reward is $r^{t}=\sum_{i} r_{i}^{t}+r_{g}^{t}$. For intersection $i$, a trajectory element is

$$
\tau_{i}^{t}=\left(\mathbf{o}_{i}^{\text {final }, t}, a_{i}^{t}, r^{t}, \mathbf{o}_{i}^{\text {final }, t+1}\right),
$$

and trajectories are formed over the same rollout window used by the local intersection policy's Actor-Critic updates, ensuring consistent evaluation of both global and local objectives.
4.3.2 Adversarial Training Mechanism. The global guidance policy predicts the global evolution and sets slightly ambitious targets to steer the network beyond its current capability. Let $Y^{t}=$ $\left(W_{\text {global }}^{t}, Q_{\text {global }}^{t}\right)$ denote the realized global status and $\hat{Y}^{t}=\left(\hat{W}^{t}, \hat{Q}^{t}\right)$ the global guidance policy's prediction over the window. With a non-negative margin $\delta \geq 0$, we form an ambitious target by

$$
G^{t}=\max \left(\hat{Y}^{t}-\delta, \mathbf{0}\right) \quad \text { (element-wise) } .
$$

The global guidance policy minimizes

$$
\mathcal{L}_{\text {Global }}=\mathbb{E}\left[\left\|\hat{Y}^{t}-Y^{t}\right\|_{2}^{2}+\eta_{1}\left\|G^{t}-\left(\hat{Y}^{t}-\delta\right)\right\|_{2}^{2}\right],
$$

where the first term fits global dynamics and the second maintains an explicit margin-based ambition; $\eta_{1}>0$ balances them.

The local intersection policy maximizes returns via PPO-style Actor-Critic while aligning its achieved performance with $G^{t}$ using a convex penalty:

$$
\mathcal{L}_{\text {Local }}=\mathbb{E}\left[\mathcal{L}_{\mathrm{AC}}+\eta_{2}\left(\beta_{w}\left(W_{\text {global }}^{t}-G_{w}^{t}\right)_{+}+\beta_{q}\left(Q_{\text {global }}^{t}-G_{q}^{t}\right)_{+}\right)\right],
$$

with $\eta_{2}>0$. We adopt two-time-scale updates (global guidance policy updated less frequently than local intersection policy), apply stop-gradient to $G^{t}$ when updating the local intersection policy, and use gradient clipping and reward normalization. These choices reduce adverse feedback loops and stabilize training under the adversarial coupling while preserving the intended global-local alignment. We include the details of methods used to improve training stability in Appendix B.2.

## 5 Evaluation

### 5.1 Experimental Setup

We use the Simulation of Urban MObility (SUMO) traffic simulator [18] for all experiments. Each episode is set to 3600 seconds of simulated time, with a rollout length of 240 steps. The yellow light duration is 5 seconds, and each signal phase iteration lasts 10 seconds. As shown in Table 1, we consider five small-scale benchmarks (Cologne8, Grid4×4, Arterial4×4, Ingolstadt21 and Grid5×5) widely used by existing work. In addition, we construct a new largescale scenario based on road network of Manhattan, containing 2668 traffic lights, and refer to this as Manhattan2668 hereafter. For this scenario, we define the network using OSMWebWizard ${ }^{1}$ and manually refine its intersection details. Traffic flow is generated based on open-source taxi trip data ${ }^{2}$, and we select dates associated with adverse weather conditions using Local Climatological Data ${ }^{3}$ to simulate the Adverse Weather Flow. In addition, we simulate two other realistic traffic patterns based on actual urban traffic conditions: the Peak Transition Flow, which represents a sudden influx of vehicles during the transition from off-peak to peak hours, and the Holiday Rush Flow, which reflects surges in traffic during holiday periods with increased travel demand. Visualizations of the experimental scenarios (e.g. intersection topologies) are included in Appendix C.1. The detailed hyper-parameter settings can be found in Appendix B.1.

### 5.2 Metrics and Baselines

We employ two widely used evaluation metrics in ATSC: Average Travel Time (ATT) and Average Delay Time (ADT). ATT measures the average duration that all vehicles spend in the scenario, from entering to exiting. ADT captures the average delay caused by congestion or traffic signals. More concretely, ATT and ADT are defined as follows:

$$
A T T=\frac{1}{V} \sum_{i=1}^{V}\left(t_{i}^{l}-t_{i}^{e}\right), A D T=\frac{1}{V} \sum_{i=1}^{V}\left(T_{i}^{r}-T_{i}^{t}\right)
$$

where $t_{i}^{e}$ and $t_{i}^{l}$ represent the entry and exit times of the $i$-th vehicle. $T_{i}^{r}$ denotes the actual travel time of the $i$-th vehicle (i.e., $T_{i}^{r}=t_{i}^{l}-t_{i}^{e}$ ), and $T_{i}^{t}$ represents the theoretical travel time of the $i$-th vehicle assuming it travels at the allowed speed without any delay.

We evaluate HALO against both classical and state-of-the-art MARL-based ATSC approaches:

- FTC [25], a fixed-time, rule-based controller that cycles through a predetermined plan without adapting to real-time conditions;
- MaxPressure [17], which selects the phase with the highest queue length (i.e. pressure) to maximize throughput;
- IPPO [4], which runs an independent PPO agent at each intersection with no explicit coordination at inference;
[^1]Table 2: Performance on standard scenarios. Best in bold red, second best in blue, and improvements shown by $\mathrm{v} \%$.
| Methods | Arterial $4 \times 4$ | Ingolstadt21 | Grid5×5 |
| :--- | :--- | :--- | :--- |
| Avg. Trip Time (seconds) ↓ |  |  |  |
| FTC | $828.38_{ \pm 8.17}$ | $319.41_{ \pm 24.48}$ | $550.38_{ \pm 8.31}$ |
| MaxPressure | $686.12_{ \pm 9.57}$ | $375.25_{ \pm 2.40}$ | $274.15_{ \pm 15.23}$ |
| CoLight | $409.93_{ \pm 0.00}$ | 337.46±0.00 | $242.37_{ \pm 0.00}$ |
| MPLight | $541.29_{ \pm 45.24}$ | $319.28_{ \pm 10.48}$ | $261.76 \pm 6.60$ |
| MetaLight | $381.77_{ \pm 12.85}$ | $292.26_{ \pm 4.40}$ | $247.83_{ \pm 5.99}$ |
| IPPO | $431.31_{ \pm 28.55}$ | $379.22 \pm 34.03$ | $259.28_{ \pm 9.55}$ |
| rMAPPO | $565.67_{ \pm 44.8}$ | $453.61_{ \pm 29.66}$ | $300.9_{ \pm 8.31}$ |
| MetaGAT | 374.8±0.87 | $290.73_{ \pm 0.45}$ | 266.6±0.00 |
| GESA | $393.57_{ \pm 13.72}$ | $320.02_{ \pm 5.57}$ | $252.11_{ \pm 9.94}$ |
| CoSLight | $364.21_{ \pm 4.78}$ | $284.62 \pm 2.57$ | $220.32_{ \pm 1.71}$ |
| X-Light | 349.6±0.00 | $278.05_{ \pm 0.00}$ | $220.63_{ \pm 0.00}$ |
| HALO | $\mathbf{3 4 1 . 4 2}_{\mathbf{\pm 4 . 8 6}} \mathbf{v} 2.3 \%$ | $\mathbf{2 7 2 . 5 0}_{\mathbf{\pm 6 . 0 3}} \mathbf{v} 2.0 \%$ | 204.26±8.14 v 7.3\% |
| Avg. Delay Time (seconds) ↓ |  |  |  |
| FTC | $1234.30_{ \pm 6.50}$ | $183.70_{ \pm 26.21}$ | $790.18_{ \pm 7.96}$ |
| MaxPressure | $\mathbf{9 5 2 . 5 3}_{\mathbf{\pm 1 2 . 4 8}}$ | $275.36_{ \pm 14.38}$ | $240.00_{ \pm 18.43}$ |
| CoLight | $776.61_{ \pm 0.00}$ | $226.06 \pm 0.00$ | $248.32_{ \pm 0.00}$ |
| MPLight | $1083.18_{ \pm 63.38}$ | $185.04_{ \pm 10.70}$ | $213.78_{ \pm 14.44}$ |
| MetaLight | $862.32_{ \pm 39.01}$ | $164.80_{ \pm 3.75}$ | $209.13_{ \pm 19.40}$ |
| IPPO | $914.58_{ \pm 36.90}$ | $247.68_{ \pm 35.33}$ | $243.58_{ \pm 9.29}$ |
| rMAPPO | $1185.20_{ \pm 167.48}$ | $372.20_{ \pm 39.85}$ | $346.78_{ \pm 28.25}$ |
| MetaGAT | $772.36 \pm 0.00$ | $176.86 \pm 2.37$ | 234.8±0.00 |
| GESA | $775.22_{ \pm 8.63}$ | $\operatorname{209.57}_{ \pm 3.32}$ | $210.74 \pm 13.56$ |
| CoSLight | $744.98_{ \pm 16.49}$ | $179.73_{ \pm 14.26}$ | $178.54_{ \pm 4.34}$ |
| X-Light | $697.79_{ \pm 0.00}$ | $160.39_{ \pm 0.00}$ | $187.74_{ \pm 0.00}$ |
| HALO | $\mathbf{6 8 2 . 8 6}_{\mathbf{\pm 8 . 9 5}} \mathbf{v} 2.1 \%$ | $\mathbf{1 5 5 . 7 0}_{ \pm \mathbf{1 . 5 6}}{ }_{\mathbf{V}} 2.9 \%$ | $\mathbf{1 6 4 . 9 2}_{\mathbf{2 3 . 7 0}} \mathbf{v} 7.6 \%$ |


- rMAPPO [35], which also assigns PPO agents per intersection but trains with shared data to encourage coordinated learning;
- CoLight [31], which uses graph-attention messaging to incorporate spatial-temporal influence from neighbors;
- MPLight [6], which leverages pressure-based RL with parameter sharing to improve performance across large networks;
- MetaLight [36], which applies gradient-based meta-RL to transfer knowledge and adapt quickly to new traffic scenarios;
- MetaGAT [21], which combines context-based meta-learning with a graph-attention network to improve generalization;
- GESA [15], which considers a scenario-agnostic, unified intersection representations for zero-shot transfer;
- CoSLight [26], which learns a collaborator selection policy to pick effective partners beyond immediate neighbors;
- X-Light [16] which uses a dual-level Transformer to aggregate local and cross-city knowledge for better transferability.

### 5.3 Results

Performance on Standard Benchmarks. As shown in Table 2, HALO offers the best performance on all three standard benchmarks: Arterial4×4, Ingolstadt21 and Grid5×5, where results on Cologne8 and Grid4×4 are included in Table 8 in Appendix C. 3 due to space limits. We see that HALO is increasingly dominant

| Avg. Trip Time | -1.2\% | 0.0\% | +2.3\% | +2.0\% | +7.3\% | +9.1\% | 10.0 0.0 5.0 |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Avg. Delay Time | -0.1\% | -4.6\% | +2.1\% | +2.9\% | +7.6\% | +7.5\% |  |  |
|  | Cologne8 (8) | Grid4×4 (16) | Arterial4×4 (16) | Ingolstadt21 (21) | Grid5 ×5 (25) | Manhattan2668 (2668) |  |  |

Figure 4: Relative gains (\%) of HALO vs. the strongest baseline ordered by road network sizes (left to right, small to large). Color encodes improvement (darker means better).

as the size of road networks grows. On Arterial4×4 (16 intersections), HALO achieves the best ATT (341.42s), a 2.3\% gain over the strongest baseline (X-Light), and exhibits a similar margin on ADT (2.1\% better), and on Ingolstadt21 (21 intersections) it achieves similar performance gains (ATT 2.0\%, ADT 2.9\% better). On Grid5×5 (25 intersections), the advantage widens markedly (ATT 7.3\%, ADT 7.6\% better), indicating that broadcast guidance and adversarial goal setting help coordinate decisions across multiple intersections and mitigate spillback that neighbor-only methods miss. Additional cases (Cologne8 and Grid4×4) are in Table 8 (Appendix C.3), showing a similar pattern. Note that we also include results on the large-scale Manhattan2668 in Table 8 (averaged over three different types of traffic flow), where gains of HALO are more significant (ATT 9.1\%, ADT 7.5\% better). Overall, these trends are visualized in Figure 4, where clearly HALO's benefit grows with network size.
Performance on Large-Scale Road Networks. We also consider a large-scale Manhattan road network (2,668 intersections) with three realistic traffic patterns: Peak Transition, Adverse Weather and Holiday Rush. As shown in Table 3, HALO achieves the lowest ATT/ADT in all cases: 690.88/549.02s (Peak), 913.84/649.71s (Weather), and 980.24/598.65s (Holiday). Comparing to the strongest baselines, this yields about 5.7\% (Peak) and 6.8\% (Holiday) ATT gains, with a smaller but consistent 1.8\% gain under Weather; ADT improves by 3.3\% (Peak), 2.6\% (Weather), and 5.0\% (Holiday). We attribute the larger deltas here to the non-stationary, non-local effects of real-world traffic in large road networks - formation/breakup of platoons, spillback propagation, corridor re-synchronization - where HALO's outperforms the baselines due to (i) its hieratical design, where global guidance signal aligns local agents with corridorlevel priorities (progression/load-balancing) - even more crucial in such a large road network; and (ii) the adversarial goal setting, which prevents trivial or overly conservative targets, discouraging locally stable but globally suboptimal equilibria.
Computational Efficiency. It is well known that stronger global coordination often comes at the cost of higher computation at inference time. We measure FLOPs and wall-clock time of the proposed HALO, and two strongest-performing baselines (GESA [15] and X-Light [16]), for both small (Grid4×4) and large (Manhattan2668) road networks (implementation details provided in Appendix C. 2 ). As shown in Table 4, per control step HALO runs in 0.43ms on Grid4×4 (vs. 0.31ms for GESA and 1.23ms for X-Light) and 6.4ms on Manhattan2668 (vs. 4.9ms and 9.8ms) - well within a typical 10s ATSC control interval. Despite higher FLOPs, HALO's run-time latency remains low because the global guidance policy executes once per 10 steps and thus can be amortized. Beyond latency, HALO's coordination cost scales as $O(N)$ - a single broadcast guidance vector appended to each local observation - whereas dense neighbor

Table 3: Performance of competing approaches on Manhattan2668 under three traffic flow settings. Best in bold red, second best in blue, and improvements shown by $\mathbf{v} \%$.
| Methods | Avg. Trip Time (seconds) ↓ |  |  | Avg. Delay Time (seconds) ↓ |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Peak Transition | Adverse Weather | Holiday Rush | Peak Transition | Adverse Weather | Holiday Rush |
| FTC | $1474.83 \pm 11.45$ | $1942.79_{ \pm 5.14}$ | $\operatorname{2116.07}_{ \pm 10.81}$ | $1385.62 \pm 24.99$ | $1530.38_{ \pm 29.6}$ | $1517.91 \pm 19.78$ |
| MaxPressure | $1175.25 \pm 8.35$ | $1481.05 \pm 9.34$ | $1667.4 \pm 7.09$ | $975.95 \pm 14.13$ | $1092.04 \pm 11.00$ | $1133.57 \pm 18.29$ |
| CoLight | $907.43_{ \pm 0.00}$ | $1194.92 \pm 0.00$ | $1313.62 \pm 0.00$ | $713.15 \pm 0.00$ | $793.59 \pm 0.00$ | $783.52 \pm 0.00$ |
| MPLight | $1111.42 \pm 23.52$ | $1463.75 \pm 10.37$ | $1549.02 \pm 21.5$ | $800.14 \pm 1.59$ | $887.25 \pm 15.4$ | $907.16 \pm 7.78$ |
| MetaLight | $823.6 \pm 24.37$ | $1085.5 \pm 89.04$ | $1178.03_{ \pm 86.22}$ | $567.55 \pm 33.01$ | $752.64 \pm 34.57$ | $746.17 \pm 40.72$ |
| IPPO | $981.12 \pm 58.13$ | $1486.93_{ \pm 75.09}$ | $1411.91 \pm 82.16$ | 794.88±16.84 | $926.85 \pm 14.58$ | $901.33 \pm 10.01$ |
| rMAPPO | $1140.17 \pm 35.26$ | $1338.17 \pm 12.07$ | $1568.61 \pm 26.50$ | 863.48±33.89 | $904.72 \pm 25.77$ | $901.33_{ \pm 11.40}$ |
| MetaGAT | $772.92 \pm 0.00$ | $1024.78_{ \pm 0.00}$ | $1127.09_{ \pm 0.00}$ | $681.61 \pm 0.00$ | $761.8 \pm 0.00$ | $756.24 \pm 0.00$ |
| GESA | $732.28 \pm 7.52$ | $930.47_{ \pm 18.72}$ | $1181.53 \pm 17.65$ | $673.82 \pm 5.39$ | $723.29_{ \pm 8.39}$ | $629.82 \pm 7.74$ |
| CoSLight | $783.15 \pm 14.96$ | $1094.27_{ \pm 34.30}$ | $1284.27_{ \pm 28.87}$ | $586.93_{ \pm 12.04}$ | $728.94 \pm 9.37$ | $662.32 \pm 10.94$ |
| X-Light | $843.36 \pm 0.00$ | $1103.85 \pm 0.00$ | $1051.61_{ \pm 0.00}$ | $634.07 \pm 0.00$ | $667.22 \pm 0.00$ | $641.89_{ \pm 0.00}$ |
| HALO (ours) | 690.88±9.01 5.7\% | $\mathbf{9 1 3 . 8 4} \boldsymbol{\pm} \mathbf{1 4 . 9} \boldsymbol{\vee} 1.8 \%$ | $\mathbf{9 8 0 . 2 4} \boldsymbol{\pm} \mathbf{2 0 . 4 4} \boldsymbol{\nabla} 6.8 \%$ | $\mathbf{5 4 9 . 0 2} \boldsymbol{\pm} \mathbf{6 . 2 4} \boldsymbol{\nabla}$ 3.3\% | 649.71±1.40 $\mathbf{v} 2.6 \%$ | $598.65 \pm 9.16$ v 5.0\% |


Table 4: Computational cost at inference time.
| Scenario | Metric (/step) | HALO | GESA | X-Light |
| :--- | :--- | :--- | :--- | :--- |
| Grid4×4 | FLOPs ( $\times 10^{6}$ ) | 25.2 | 0.96 | 2.53 |
|  | Latency (ms) | 0.43 | 0.31 | 1.23 |
| Manhattan2668 | FLOPs ( $\times 10^{6}$ ) | 707 | 160 | 422 |
|  | Latency (ms) | 6.4 | 4.9 | 9.8 |


messaging schemes can approach $O\left(N^{2}\right)$ in the worst case. Therefore the hierarchical design of HALO preserves global awareness of the city-wide traffic features without incurring quadratic cost, while allowing local policies to make informed decisions given the global context. Overall, HALO satisfies real-time constraints while delivering the strongest performance, making the modest compute overhead a worthwhile trade-off.
Ablations. We further investigate the contributions of several core components of HALO by progressively removing them - resulting in different vanilla versions of the proposed approach - and show the Episode-Reward curves in Figure 5a. We see that dropping GAC (neighbor Graph Attention) yields a small performance dip but noticeably more post-convergence oscillation, indicating reduced local-coordination stability. Removing the global observations (the guidance signal $F_{g}$ ) causes a larger decline and slower, less stable convergence, consistent with loss of long-range dependencies. Disabling adversarial goal setting but keeping the guidance signal $F_{g}$ also degrades performance: guidance becomes uninformative, learning slows, and final rewards fall substantially. The worst outcome arises when the entire global guidance mechanism is removed, eliminating both global modeling and goal generation. We also study the performance of HALO when pretraining of the global guidance policy is affordable. As shown in Figure 5b, pretraining the global guidance policy smooths the early learning phase and slightly accelerates convergence, though final performance is similar. In sum, these results confirm that global guidance and adversarial goal setting are the primary drivers of HALO's gains, while GAC mainly stabilizes local interactions - this aligns with the larger improvements observed on the large-scale Manhattan2668 scenario with realistic traffic patterns, where non-stationary, non-local effects dominate.

![](https://cdn.mathpix.com/cropped/e64787f4-a1c0-45af-8325-ff37c21f6c89-08.jpg?height=342&width=844&top_left_y=978&top_left_x=1098)
Figure 5: Episode-reward curves of HALO variants (a) with different components removed; and (b) with and without pretraining of the global guidance policy.

## 6 Conclusion

In this paper, we introduce HALO, a novel hierarchical reinforcement learning framework designed to resolve the critical scalabilitycoordination trade-off in large-scale Adaptive Traffic Signal Control. By decoupling network-level planning from local execution, HALO effectively balances global strategic coordination with local responsiveness. In particular, the global guidance policy, powered by a Transformer-LSTM architecture, captures city-wide spatiotemporal dynamics to provide all intersections with a unified context, while the proposed adversarial goal-setting mechanism fosters robust alignment and improves learning efficiency. Extensive experiments demonstrate HALO's consistent outperformance of state-of-theart methods, with its advantages becoming more pronounced as network scale and traffic complexity increase. On a large-scale Manhattan network with 2,668 intersections under realistic traffic conditions, HALO achieved significant improvements of up to 6.8\% in travel time and 5.0\% in delay. These results showcase that HALO's hierarchical design with explicit global guidance is a highly effective and computationally feasible solution for managing traffic in the complex, large-scale WoT environments of modern smart cities.

## Acknowledgments

This work was supported by the Engineering and Physical Sciences Research Council (EPSRC) under Grant EP/Y016289/1.

## References

[1] Marcin Andrychowicz, Filip Wolski, Alex Ray, Jonas Schneider, Rachel Fong, Peter Welinder, Bob McGrew, Josh Tobin, OpenAI Pieter Abbeel, and Wojciech Zaremba. 2017. Hindsight experience replay. Advances in neural information processing systems 30 (2017).
[2] Mohammad Aslani, Mohammad Saadi Mesgari, and Marco Wiering. 2017. Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disruption events. Transportation Research Part C: Emerging Technologies 85 (2017), 732-752.
[3] James Ault, Josiah P Hanna, and Guni Sharon. 2019. Learning an interpretable traffic signal control policy. arXiv preprint arXiv:1912.11023 (2019).
[4] James Ault and Guni Sharon. 2021. Reinforcement learning benchmarks for traffic signal control. In Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 1).
[5] Pierre-Luc Bacon, Jean Harb, and Doina Precup. 2017. The option-critic architecture. In Proceedings of the AAAI conference on artificial intelligence, Vol. 31.
[6] Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. 2020. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI conference on artificial intelligence, Vol. 34. 3414-3421.
[7] Tianshu Chu, Jie Wang, and Jian Cao. 2014. Kernel-based reinforcement learning for traffic signal control with adaptive feature selection. In 53rd IEEE Conference on Decision and Control. IEEE, 1277-1282.
[8] Longchao Da, Minquan Gao, Hao Mei, and Hua Wei. 2024. Prompt to transfer: Sim-to-real transfer for traffic signal control with prompt learning. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 38. 82-90.
[9] Longchao Da, Hao Mei, Romir Sharma, and Hua Wei. 2023. Uncertainty-aware grounded action transformation towards sim-to-real transfer for traffic signal control. In 2023 62nd IEEE Conference on Decision and Control (CDC). IEEE, 1124-1129.
[10] Xinqi Du, Ziyue Li, Cheng Long, Yongheng Xing, Philip S Yu, and Hechang Chen. 2024. Felight: Fairness-aware traffic signal control via sample-efficient reinforcement learning. IEEE Transactions on Knowledge and Data Engineering 36, 9 (2024), 4678-4692.
[11] Kevin Frans, Jonathan Ho, Xi Chen, Pieter Abbeel, and John Schulman. 2018. Meta Learning Shared Hierarchies. In International Conference on Learning Representations. https://openreview.net/forum?id=SyX0IeWAW
[12] Wade Genders and Saiedeh Razavi. 2016. Using a deep reinforcement learning agent for traffic signal control. arXiv preprint arXiv:1611.01142 (2016).
[13] Wade Genders and Saiedeh Razavi. 2018. Evaluating reinforcement learning state representations for adaptive traffic signal control. Procedia computer science 130 (2018), 26-33.
[14] Yin Gu, Kai Zhang, Qi Liu, Weibo Gao, Longfei Li, and Jun Zhou. 2024. $\pi$-light: Programmatic interpretable reinforcement learning for resource-limited traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 38. 21107-21115.
[15] Haoyuan Jiang, Ziyue Li, Zhishuai Li, Lei Bai, Hangyu Mao, Wolfgang Ketter, and Rui Zhao. 2024. A general scenario-agnostic reinforcement learning for traffic signal control. IEEE Transactions on Intelligent Transportation Systems (2024).
[16] Haoyuan Jiang, Ziyue Li, Hua Wei, Xuantang Xiong, Jingqing Ruan, Jiaming Lu, Hangyu Mao, and Rui Zhao. 2024. X-Light: Cross-City Traffic Signal Control Using Transformer on Transformer as Meta Multi-Agent Reinforcement Learner. In Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence. 94-102. https://www.ijcai.org/proceedings/2024/11
[17] Anastasios Kouvelas, Jennie Lioris, S Alireza Fayazi, and Pravin Varaiya. 2014. Maximum pressure controller for stabilizing queues in signalized arterial networks. Transportation Research Record 2421, 1 (2014), 133-141.
[18] Daniel Krajzewicz, Jakob Erdmann, Michael Behrisch, and Laura Bieker. 2012. Recent Development and Applications of SUMO - Simulation of Urban Mobility. International Journal On Advances in Systems and Measurements 5, 3\&4 (2012), 128-138.
[19] Junfan Lin, Yuying Zhu, Lingbo Liu, Yang Liu, Guanbin Li, and Liang Lin. 2023. DenseLight: efficient control for large-scale traffic signals with dense feedback. In Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence. 6058-6066.
[20] Yilin Liu, Guiyang Luo, Quan Yuan, Jinglin Li, Lei Jin, Bo Chen, and Rui Pan. 2023. GPLight: Grouped Multi-agent Reinforcement Learning for Large-scale Traffic Signal Control. In IfCAI. 199-207.
[21] Yican Lou, Jia Wu, and Yunchuan Ran. 2022. Meta-reinforcement learning for multiple traffic signals control. In Proceedings of the 31st ACM International Conference on Information \& Knowledge Management. 4264-4268.
[22] Hao Mei, Junxian Li, Bin Shi, and Hua Wei. 2023. Reinforcement Learning Approaches for Traffic Signal Control under Missing Data. In Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence. 2261-2269. doi:10.24963/IJCAI.2023/251
[23] Ofir Nachum, Shixiang Shane Gu, Honglak Lee, and Sergey Levine. 2018. Dataefficient hierarchical reinforcement learning. Advances in neural information processing systems 31 (2018).
[24] Silvia Richter, Douglas Aberdeen, and Jin Yu. 2006. Natural actor-critic for road traffic optimisation. Advances in neural information processing systems 19 (2006).
[25] Roger P Roess, Elena S Prassas, and William R McShane. 2004. Traffic engineering. Pearson/Prentice Hall.
[26] Jingqing Ruan, Ziyue Li, Hua Wei, Haoyuan Jiang, Jiaming Lu, Xuantang Xiong, Hangyu Mao, and Rui Zhao. 2024. Coslight: Co-optimizing collaborator selection and decision-making to enhance traffic signal control. In Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 2500-2511.
[27] Arthur G Sims and Kenneth W Dobinson. 1980. The Sydney coordinated adaptive traffic (SCAT) system philosophy and benefits. IEEE Transactions on vehicular technology 29, 2 (1980), 130-137.
[28] Richard S Sutton, Doina Precup, and Satinder Singh. 1999. Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning. Artificial intelligence 112, 1-2 (1999), 181-211.
[29] Alexander Sasha Vezhnevets, Simon Osindero, Tom Schaul, Nicolas Heess, Max Jaderberg, David Silver, and Koray Kavukcuoglu. 2017. Feudal networks for hierarchical reinforcement learning. In International conference on machine learning. PMLR, 3540-3549.
[30] Tong Wang, Jiahua Cao, and Azhar Hussain. 2021. Adaptive Traffic Signal Control for large-scale scenario with Cooperative Group-based Multi-agent reinforcement learning. Transportation research part C: emerging technologies 125 (2021), 103046.
[31] Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yanmin Zhu, Kai Xu, and Zhenhui Li. 2019. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management. 1913-1922.
[32] Bingyu Xu, Yaowei Wang, Zhaozhi Wang, Huizhu Jia, and Zongqing Lu. 2021. Hierarchically and cooperatively learning traffic signal control. In Proceedings of the AAAI conference on artificial intelligence, Vol. 35. 669-677.
[33] Shantian Yang. 2023. Hierarchical graph multi-agent reinforcement learning for traffic signal control. Information Sciences 634 (2023), 55-72.
[34] Yutong Ye, Wupan Zhao, Tongquan Wei, Shiyan Hu, and Mingsong Chen. 2021. Fedlight: Federated reinforcement learning for autonomous multi-intersection traffic signal control. In 2021 58th ACM/IEEE design automation conference (DAC). IEEE, 847-852.
[35] Chao Yu, Akash Velu, Eugene Vinitsky, Jiaxuan Gao, Yu Wang, Alexandre Bayen, and Yi Wu. 2022. The surprising effectiveness of ppo in cooperative multi-agent games. Advances in neural information processing systems 35 (2022), 24611-24624.
[36] Xinshi Zang, Huaxiu Yao, Guanjie Zheng, Nan Xu, Kai Xu, and Zhenhui Li. 2020. Metalight: Value-based meta-reinforcement learning for traffic signal control. In Proceedings of the AAAI conference on artificial intelligence, Vol. 34. 1153-1160.
[37] Jing Zeng, Jie Xin, Ya Cong, Jiancong Zhu, Yihao Zhang, Weihao Jiang, and Shiliang Pu. 2022. Halight: Hierarchical deep reinforcement learning for cooperative arterial traffic signal control with cycle strategy. In 2022 IEEE 25th International Conference on Intelligent Transportation Systems (ITSC). IEEE, 479-485.
[38] Huichu Zhang, Chang Liu, Weinan Zhang, Guanjie Zheng, and Yong Yu. 2020. Generalight: Improving environment generalization of traffic signal control via meta reinforcement learning. In Proceedings of the 29th ACM international conference on information \& knowledge management. 1783-1792.
[39] Liwen Zhu, Peixi Peng, Zongqing Lu, and Yonghong Tian. 2023. Metavim: Meta variationally intrinsic motivated reinforcement learning for decentralized traffic signal control. IEEE Transactions on Knowledge and Data Engineering 35, 11 (2023), 11570-11584.

## A Additional Details of HALO Design

In designing the observation space for HALO, we carefully select a set of observations that capture the real-time traffic state at each intersection. These observations reflect critical aspects of traffic flow, congestion, and signal efficiency, enabling the model to respond dynamically to varying traffic conditions. Table 5 presents a detailed summary of each observation, including its semantic meaning and the method used for computation. In addition, the regional state includes three components: the "stop_car_num" and "waiting_time" within the region, and the spatial coordinates of the subregion.

## B Implementation Details

## B. 1 Hyper-parameter Settings

Table 6 summarizes the key hyperparameters used in our experiments. When dividing the network into subregions using a gridbased approach, the number of intersections per region is generally

Table 5: Detailed descriptions and computation of observations
| Observation | Meaning | Computation |
| :--- | :--- | :--- |
| car_num | Total number of vehicles on a lane, indicating the overall traffic density at the intersection. | The sum of all vehicles on each lane. |
| queue_length | Length of the queue on incoming lanes, reflecting congestion or signal-induced queuing. | Queue length in meters; represented as an N-dimensional vector, where N is the number of incoming lanes. |
| occupancy | Lane occupancy ratio, indicating the proportion of the lane occupied by vehicles. | The number of vehicles divided by lane capacity, per lane; N-dimensional. |
| flow | Number of vehicles passing through per unit time, measuring traffic throughput. | The total number of vehicles passing through the intersection per unit time. |
| stop_car_num | Number of stationary vehicles on a lane (e.g., stopped due to red lights or congestion). | The number of vehicles with speed $<0.1 m / s$, normalized by lane capacity; N-dimensional. |
| waiting_time | Waiting time of the first vehicle on each incoming lane, reflecting delay at the intersection. | Sum of waiting times for the first vehicle on each incoming lane; N-dimensional. |
| average_speed | Average speed of vehicles passing through the intersection, reflecting potential delays due to signal changes. | The average speed of all vehicles passing through. |
| pressure | Traffic pressure in a specific direction, reflecting imbalance between demand and discharge capacity. | The difference in vehicle count between incoming and corresponding outgoing lanes. |
| delay_time | The time loss due to the vehicle not reaching its expected speed. | The difference between the ideal travel time and the actual travel time. |


kept within the order of $10^{1}$ to ensure training efficiency. For example, in the Manhattan2668 scenario, which contains a total of 2668 intersections and features a long and narrow layout, we partition the network into a 4×15 grid, resulting in 60 regions with an average of approximately 45 intersections per region.

Table 6: Key hyperparameters used in experiments
| Description | Value | Description | Value |
| :--- | :--- | :--- | :--- |
| Total Steps | 380000 | Hidden Layer Size | 64 |
| Clipping Parameter | 0.2 | Output Layer Gain | 0.01 |
| Entropy Coefficient | 0.01 | Number of Actions | 8 |
| Value Loss Coefficient | 1.0 | SUMO Start Port | 15000 |
| Learning Rate | $3 e-4$ | Episode Duration | 3600s |
| Discount Factor | 0.99 | Yellow Light Duration | 5s |
| GAE Lambda | 0.95 | Control Interval | 10s |
| Maximum Gradient Norm | 10.0 | Observation Dimension | 66 |


To analyze the sensitivity of the model's performance to the network partitioning strategy, we conducted a grid-size hyperparameter analysis, and the results are presented in Table 7. The table reports the number of grid cells, the average number of intersections per cell, and the relative performance in ATT and ADT compared with the 4 × 15 grid configuration used in our main experiments.

Table 7: Grid size hyperparameter analysis
| Grid | \# Cells | Intersections /Cell | $\Delta$ ATT vs. $\mathbf{4} \boldsymbol{\times} \mathbf{1 5}$ | $\Delta$ ADT vs. $\mathbf{4} \boldsymbol{\times} \mathbf{1 5}$ |
| :--- | :--- | :--- | :--- | :--- |
| $2 \times 2$ | 4 | 667 | +17\% | +16\% |
| $3 \times 3$ | 9 | 296 | +8\% | +7\% |
| $2 \times 8$ | 16 | 167 | +0.9\% | +0.7\% |
| $3 \times 12$ | 36 | 74 | <0.1\% | <0.1\% |
| $4 \times 15$ | 60 | 45 | 0 | 0 |
| $6 \times 25$ | 150 | 18 | +0.2\% | -0.1\% |


As illustrated in Table 7, the model's performance remains stable across most partitioning strategies, with ATT and ADT nearly unchanged from 16 to 150 intersections per subregion. This robustness is due to the hierarchical design: the global guidance policy operates on compact, aggregated features that preserve key traffic patterns as long as the grid is not too coarse or too fine. The final $4 \times 15$ grid design for Manhattan was chosen based on the city's spatial proportions, as it provides balanced spatial resolution along both vertical and horizontal directions.

## B. 2 Training Details

We train our model using Adam optimizer on NVIDIA GeForce RTX 4090 for around 19 hours and test it on the same GPU. Given the inherent challenges of adversarial training and multi-agent RL, maintaining training stability is crucial for the success of HALO. Several key training techniques are implemented to ensure robust convergence and prevent common training failures:

- Two-time-scale updates: The global guidance policy is updated once every ten local intersection policy steps. This approach decouples the adversarial feedback loop, effectively reducing oscillations and improving training stability.
- Stop-gradient on global targets: Stop-gradient operations are applied to global targets $\left(G^{t}\right)$ when updating the local intersection policy. This technique breaks the backward gradient flow from local intersection policy to global guidance policy, alleviating non-stationarity while preserving the guiding signal.
- Limited neighborhood in Graph Attention: In the Graph Attention module, only the four nearest neighbors are retained in the adjacency matrix. This design choice reduces long-range message noise, lowers variance, and eliminates divergence issues observed with full-scale graphs.
- Gradient clipping and reward normalization: Standard techniques such as gradient clipping and reward normalization are adopted, as omitting them led to occasional NaNs during early experiments.

Table 8: Performance of competing approaches on both standard scenarios (Cologne8, Grid4×4) and the large-scale Manhattan2668. Best in bold red, second best in blue, and improvements shown by ${ }_{\mathbf{v}}$.
| Methods | Cologne8 | Grid4×4 | Manhattan2668 |
| :--- | :--- | :--- | :--- |
| Avg. Trip Time (seconds) ↓ |  |  |  |
| FTC | $124.40_{ \pm 1.99}$ | $\mathrm{206.68}_{ \pm 0.54}$ | $1844.56_{ \pm 9.13}$ |
| MaxPressure | $95.96 \pm 1.11$ | $175.97_{ \pm 0.70}$ | $1441.23_{ \pm 8.26}$ |
| CoLight | 89.72±0.00 | $163.52_{ \pm 0.00}$ | 1138.66±0.00 |
| MPLight | 98.44±0.62 | $179.51_{ \pm 0.95}$ | $1374.73_{ \pm 18.46}$ |
| MetaLight | $91.57_{ \pm 0.75}$ | $169.21_{ \pm 1.26}$ | $1029.04_{ \pm 66.54}$ |
| IPPO | $90.87_{ \pm 0.40}$ | $167.62 \pm 2.42$ | $1293.32_{ \pm 71.79}$ |
| rMAPPO | $97.68_{ \pm 2.03}$ | $164.96_{ \pm 1.87}$ | $1348.98_{ \pm 24.61}$ |
| MetaGAT | 96.74±0.00 | $165.23_{ \pm 0.00}$ | $974.93_{ \pm 0.00}$ |
| GESA | $90.59_{ \pm 0.74}$ | $161.33_{ \pm 1.34}$ | $948.09_{ \pm 14.63}$ |
| CoSLight | 90.46±0.55 | $159.11_{ \pm 3.12}$ | $1053.90_{ \pm 26.04}$ |
| X-Light | $\mathbf{8 8 . 5 5}_{\mathbf{\pm 0 . 0 0}}$ | $162.47_{ \pm 0.00}$ | $999.61_{ \pm 0.00}$ |
| HALO | $90.83_{ \pm 0.34}$ | $\mathbf{1 5 9 . 0 7}_{\mathbf{0 . 9 7}}{ }_{\mathbf{0 . 0 \%}}$ | $\mathbf{8 6 1 . 6 5} \mathbf{\pm 1 4 . 7 8}{ }_{\mathbf{v}}$ 9.1\% |
| Avg. Delay Time (seconds) ↓ |  |  |  |
| FTC | $62.38_{ \pm 2.95}$ | 94.64±0.43 | $1477.97_{ \pm 24.79}$ |
| MaxPressure | $31.93_{ \pm 1.07}$ | 64.01±0.71 | $1067.19_{ \pm 14.47}$ |
| CoLight | $25.56_{ \pm 0.00}$ | $51.58_{ \pm 0.00}$ | $763.42_{ \pm 0.00}$ |
| MPLight | $34.38_{ \pm 0.63}$ | $67.52_{ \pm 0.97}$ | $864.85_{ \pm 8.26}$ |
| MetaLight | $27.61_{ \pm 0.78}$ | $57.56_{ \pm 0.76}$ | $688.79_{ \pm 36.1}$ |
| IPPO | $26.82_{ \pm 0.43}$ | $56.38_{ \pm 1.46}$ | $874.35_{ \pm 13.81}$ |
| rMAPPO | $33.37_{ \pm 1.97}$ | $53.65_{ \pm 1.00}$ | $889.84 \pm 23.69$ |
| MetaGAT | $26.85_{ \pm 0.00}$ | $50.32_{ \pm 0.00}$ | $733.22_{ \pm 0.00}$ |
| GESA | $26.50_{ \pm 0.87}$ | $49.60_{ \pm 0.71}$ | $675.64_{ \pm 7.17}$ |
| CoSLight | $24.79_{ \pm 1.23}$ | $\mathbf{4 6 . 1 1}_{\mathbf{\pm 1 . 2 1}}$ | $659.04 \pm 10.78$ |
| X-Light | $\mathbf{2 4 . 3 1}_{\mathbf{\pm 0 . 0 0}}$ | $50.27_{ \pm 0.00}$ | $647.73_{ \pm 0.00}$ |
| HALO | $24.81_{ \pm 0.93}$ | 48.25±0.53 | $\mathbf{5 9 9 . 1 3}_{\mathbf{\pm 5 . 6 0}}{ }_{\mathbf{v}}$ 7.5\% |


- Adversarial mechanism for optimization guidance: The adversarial training mechanism itself contributes to stability by providing carefully selected sub-goals that offer clearer optimization directions for multi-agent models, helping address optimization instability caused by sparse rewards.

## C Experimental Details

## C. 1 Visualization of Experimental Scenarios

Figure 6, Figure 7, and Figure 8 illustrate representative scenarios used in our experiments.

![](https://cdn.mathpix.com/cropped/e64787f4-a1c0-45af-8325-ff37c21f6c89-11.jpg?height=213&width=705&top_left_y=2045&top_left_x=254)
Figure 6: Synthetic scenarios with sample intersections.

![](https://cdn.mathpix.com/cropped/e64787f4-a1c0-45af-8325-ff37c21f6c89-11.jpg?height=296&width=776&top_left_y=290&top_left_x=1134)
Figure 7: German real-world scenarios with sample intersections

## C. 2 Details on Computational Efficiency

We use the official code repositories provided by GESA [15] and X-Light [16]. All experiments are conducted on an NVIDIA GeForce RTX 4090 GPU using PyTorch with CUDA acceleration. For each method and scenario, we measure wall-clock inference time using PyTorch's torch.cuda.Event, which provides microsecondprecision timing on GPU. The measurement protocol consists of the following: (i) a warm-up phase of 100 control steps to eliminate GPU kernel compilation overhead and ensure stable GPU clock frequencies; (ii) a measurement phase of 1000 forward passes, recording the time required to compute actions for all intersections in each control step; and (iii) aggregation, where we compute both the mean latency and 95th percentile latency to account for potential outliers. The reported values in Table 4 represent the mean latency per control step. FLOPs are calculated using the standard profiling tool fvcore.nn.FlopCountAnalysis, which counts multiply-add operations in the forward pass, with input dimensions matching the actual observation sizes used in each scenario.

## C. 3 Additional Results

This section presents additional performance comparisons on Cologne8, Grid4×4, and Manhattan2668 scenarios to complement the results shown in Section 5.3 of the main text. Note that the results of Manhattan2668 in Table 8 are calculated as the average over the three traffic flow settings (Peak Transition, Adverse Weather, and Holiday Rush) as reported in Table 3.

## D Limitations and Future Work

While HALO demonstrates strong scalability and performance in large-scale adaptive traffic signal control, several limitations remain that suggest meaningful directions for future work.

Global observability and communication assumptions. HALO assumes that network-level information can be reliably aggregated and broadcast by the global guidance policy. In real-world city-scale systems, communication delays, packet loss, or sensor failures may lead to partial or stale global observations. While local intersection policies can still operate based on local states, degraded global guidance may reduce coordination effectiveness. Future work could explicitly model partial observability or uncertainty in the global policy.

Robustness to delayed or imperfect global guidance. The current framework assumes synchronized delivery of global guidance to all intersections. In practice, guidance may arrive with heterogeneous delays or be temporarily unavailable. Incorporating delay-aware conditioning or adaptive reliance on global signals could improve robustness. Evaluating HALO under controlled delay and packetloss settings is a natural next step.

![](https://cdn.mathpix.com/cropped/e64787f4-a1c0-45af-8325-ff37c21f6c89-12.jpg?height=776&width=1656&top_left_y=292&top_left_x=234)
Figure 8: Manhattan real-world scenario with sample intersections

Sim-to-real and deployment challenges. HALO is evaluated in simulation and does not fully capture real-world issues such as noisy sensors, detector failures, or unexpected incidents. Although the hierarchical design and adversarial goal setting improve robustness under non-stationary traffic patterns, additional techniques such as domain randomization or online adaptation would be required for deployment. Testing HALO in real or semi-real traffic systems remains an important direction for future work.


[^0]:    *Corresponding author.

[^1]:    ${ }^{1}$ https://sumo.dlr.de/docs/Tutorials/OSMWebWizard.html
    ${ }^{2}$ https://opendata.cityofnewyork.us/data
    ${ }^{3}$ https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data

