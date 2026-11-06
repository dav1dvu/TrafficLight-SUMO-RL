# Spatiotemporal Decision Transformer for Multi-Agent Traffic Coordination 

A Preprint

Haoran Su<br>New York University<br>haoran.su@nyu.edu

Yandong Sun<br>New York University<br>ys2312@nyu.edu

Hanxiao Deng<br>UC Berkeley<br>hxdeng@berkeley.edu

February 4, 2026


#### Abstract

Traffic signal control is a critical challenge in urban transportation, requiring coordination among multiple intersections to optimize network-wide traffic flow. While reinforcement learning has shown promise for adaptive signal control, existing methods struggle with multi-agent coordination and sample efficiency. We introduce MADT (Multi-Agent Decision Transformer), a novel approach that reformulates multi-agent traffic signal control as a sequence modeling problem. MADT extends the Decision Transformer paradigm to multi-agent settings by incorporating: (1) a graph attention mechanism for modeling spatial dependencies between intersections, (2) a temporal transformer encoder for capturing traffic dynamics, and (3) return-to-go conditioning for target performance specification. Our approach enables offline learning from historical traffic data, with architecture design that facilitates potential online fine-tuning. Experiments on synthetic grid networks and real-world traffic scenarios demonstrate that MADT achieves state-of-the-art performance, reducing average travel time by 5-6\% compared to the strongest baseline while exhibiting superior coordination among adjacent intersections.


Keywords Decision Transformer • Multi-Agent Reinforcement Learning • Traffic Signal Control • Offline RL • Graph Attention Networks

## 1 Introduction

Traffic congestion represents one of the most pressing challenges facing modern urban areas, with the 2021 Urban Mobility Report estimating annual costs exceeding $\$ 87$ billion in the United States alone due to wasted time and fuel [Schrank et al., 2021]. Beyond economic impacts, traffic congestion contributes significantly to air pollution, greenhouse gas emissions, and reduced quality of life for urban residents. Traffic signal control, which determines when vehicles can proceed through intersections, plays a crucial role in managing urban traffic flow. Effective signal control can reduce travel times, decrease vehicle emissions from idling, and improve overall network throughput.

Traditional approaches to traffic signal control, such as fixed-time plans and actuated control based on loop detector readings, fail to adapt to the complex, dynamic patterns of urban traffic. These methods are designed for average conditions and perform poorly during peak hours, special events, or when traffic patterns deviate from historical norms. The emergence of connected vehicle technology and ubiquitous sensing creates unprecedented opportunities for data-driven adaptive signal control that can respond to real-time traffic conditions across entire urban networks.

Recent advances in deep reinforcement learning (DRL) have shown promising results for traffic signal control [Wei] et al., 2018, 2019a b, Su et al., 2023]. These methods learn control policies through trial-and-error interaction with traffic simulators, demonstrating the ability to outperform traditional approaches in complex scenarios. However, scaling DRL to city-wide networks with hundreds of intersections remains challenging due to several fundamental issues. First, the exponential growth of the joint action space makes naive multi-agent formulations intractable. Second, the need for effective coordination between intersections-to enable "green waves" and prevent spillback-requires sophisticated
information sharing mechanisms. Third, the sample complexity of online RL methods necessitates millions of simulator interactions, limiting practical deployment.

Meanwhile, the paradigm of reinforcement learning via sequence modeling has emerged as a powerful alternative to traditional RL algorithms. The Decision Transformer [Chen et al., 2021] demonstrated that offline RL can be effectively cast as a sequence modeling problem, achieving strong performance without dynamic programming or policy gradients. Rather than learning value functions or computing policy gradients, the Decision Transformer simply predicts actions conditioned on desired returns using a GPT-style architecture. This approach offers several compelling advantages: the training stability of supervised learning, the ability to leverage large offline datasets without exploration, natural handling of long-horizon credit assignment through attention mechanisms, and the flexibility to specify performance targets at test time.

However, the Decision Transformer was designed for single-agent settings and does not naturally extend to multi-agent coordination. Extending this paradigm to traffic signal control presents unique challenges that have not been addressed in prior work:

- Information sharing: How should intersections share information to enable coordination? The road network imposes a natural structure where adjacent intersections must coordinate more closely than distant ones.
- Spatial structure: How can we capture the topology of the traffic network? Unlike games where agent ordering may be arbitrary, traffic networks have fixed spatial relationships that determine coordination requirements.
- Network-level optimization: How do we condition on network-level performance targets rather than individual agent rewards? Traffic optimization requires balancing local and global objectives.
- Scalability: How can we maintain computational efficiency as the number of intersections grows? City-wide deployment requires inference times compatible with real-time control (typically <1 second).

In this paper, we introduce MADT (Multi-Agent Decision Transformer), a novel architecture that addresses these challenges by combining the sequence modeling framework of Decision Transformer with graph-structured attention for spatial coordination. Our approach treats multi-agent traffic signal control as a conditional sequence generation problem: given the current traffic state and a target network-level return, generate coordinated actions for all intersections that achieve the desired performance.

Our key contributions are as follows:

1. Graph-structured spatial attention for multi-agent coordination: While prior work like DTLight [Huang et al., 2023] applies Decision Transformer to traffic control using independent agents with discounted neighbor information, we introduce explicit graph attention layers that model the road network topology. This enables each intersection to attend to spatial neighbors with learned attention weights, achieving permutation equivariance and ensuring coordination patterns emerge from road connectivity rather than arbitrary agent indexing.
2. Unified architecture combining graph and temporal attention: We present a novel architecture that integrates graph attention networks within the Decision Transformer framework, jointly capturing spatial dependencies (which intersections should coordinate) and temporal dynamics (when to change phases for traffic progression). This unified approach outperforms both graph-based methods like CoLight (which lack temporal sequence modeling) and sequence-based methods like DTLight (which lack explicit graph structure).
3. Return-to-go conditioning for network-level optimization: We design a reward structure and return-to-go conditioning mechanism that enables specifying desired network-level performance at test time. This allows flexible control over optimization objectives and enables the same model to achieve different performanceefficiency tradeoffs.
4. Comprehensive evaluation and analysis: We demonstrate state-of-the-art performance on both synthetic grid networks and real-world traffic scenarios from Atlanta, GA and Boston, MA. Detailed ablation studies quantify the contribution of graph attention (8.4\% improvement) and return conditioning (5.2\% improvement), validating our architectural choices.

The remainder of this paper is organized as follows. Section 2 reviews related work in traffic signal control, sequence modeling for RL, and multi-agent learning. Section 3 provides background on Dec-POMDPs, Decision Transformers, and graph attention networks. Section 4 presents our MADT architecture in detail. Section 5 describes our experimental setup and presents comprehensive results. Section 6 discusses limitations and future directions, and Section 7 concludes.

## 2 Related Work

### 2.1 Deep Reinforcement Learning for Traffic Signal Control

Deep reinforcement learning has been extensively applied to traffic signal control, evolving from single-intersection methods to network-level coordination. Wei et al. [2018] introduced IntelliLight, pioneering DQN-based control for single intersections with comprehensive state representations including queue lengths, waiting times, and traffic movement patterns. For multi-agent settings, Wei et al. [2019a] proposed PressLight, incorporating the theoretical guarantees of Max Pressure control [Varaiya, 2013] into the DRL reward design, achieving provably throughput-optimal coordination under certain conditions.

A significant advancement came with CoLight [Wei et al., 2019b], the first method to use graph attention networks for traffic signal control. By modeling intersections as nodes in a graph and allowing attention-based message passing between neighbors, CoLight achieved state-of-the-art performance on networks with hundreds of intersections while maintaining computational tractability.

Several complementary approaches have further advanced the field. FRAP [Zheng et al., 2019] introduced phase competition principles, learning to prioritize traffic movements based on demand comparison, achieving strong generalization across different road structures. MPLight [Chen et al., 2020] combined Max Pressure theory with deep RL for decentralized control, demonstrating scalability to networks with thousands of intersections. AttendLight [Oroojlooy] et al., 2020] proposed a universal attention-based architecture that handles variable intersection configurations without retraining, enabling deployment across heterogeneous networks. Most recently, Advanced-XLight [Zhang et al., 2022] improved traffic state representation by considering both running and queuing vehicles for phase decisions.

Su et al. [2023] proposed EMVLight, a multi-agent A2C framework for emergency vehicle priority signal control. EMVLight demonstrated that decentralized MARL with spatial reward discounting can simultaneously optimize emergency vehicle passage (42.6\% travel time reduction) and general traffic flow (23.5\% improvement), highlighting the potential of coordination-aware reward design in traffic signal control. Follow-up work [Su, 2026] extended this direction using hierarchical graph neural networks for dynamic emergency vehicle corridor formation, achieving 28.3\% travel time reduction through coordinated connected vehicle maneuvers.

These methods primarily use online RL, requiring extensive interaction with traffic simulators-often millions of environment steps for convergence. In contrast, our approach leverages offline learning from historical traffic data, reducing computational burden, eliminating exploration risks in deployment, and enabling learning from existing traffic management records without simulator access.

### 2.2 Decision Transformer and Sequence Modeling for RL

The paradigm of reinforcement learning via sequence modeling represents a fundamental departure from traditional value-based and policy gradient methods. Chen et al. [2021] introduced the Decision Transformer, demonstrating that offline RL can be effectively reformulated as autoregressive sequence prediction. By conditioning on returnto-go targets-the cumulative future reward from the current timestep-the model generates actions that achieve desired performance levels without requiring Bellman backups or policy gradients. This formulation provides several advantages: training stability from supervised learning, natural handling of long-horizon credit assignment through attention mechanisms, and the ability to specify performance targets at test time.

Janner et al. [2021] proposed the Trajectory Transformer, taking a complementary model-based approach where states, actions, and rewards are jointly modeled as a single token sequence. By discretizing continuous values and applying beam search at inference time, the Trajectory Transformer enables explicit planning over predicted trajectories, achieving strong performance on locomotion and maze navigation tasks.

Subsequent work has extended these ideas in multiple directions. Zheng et al. [2022] developed Online Decision Transformer, bridging offline pretraining with online fine-tuning through entropy regularization that encourages exploration. Q-Transformer [Chebotar et al., 2023] combined autoregressive action prediction with Q-learning objectives, scaling to over 700 robotic manipulation tasks. Gato [Reed et al., 2022] demonstrated that a single Transformer can serve as a generalist agent across text, images, and control tasks, suggesting that sequence modeling provides a unifying framework for decision-making.

Sequence Modeling for Traffic Signal Control. Recent work has begun applying sequence modeling to traffic signal control. DTLight [Huang et al., 2023] adapts Decision Transformer for single- and multi-intersection traffic control with offline-to-online reinforcement learning, demonstrating that transformers can effectively learn from historical traffic data. TransformerLight [Wu and Boulet, 2023] formulates traffic signal control as sequence modeling with gated
transformers. X-Light [Jiang et al., 2024] employs a "transformer-on-transformer" architecture for cross-city transfer learning. OffLight [Bokade and Jin, 2024] combines offline multi-agent RL with graph neural networks for traffic signal control.

However, these approaches have notable limitations. DTLight uses independent agents with discounted neighbor information sharing, but lacks explicit graph-structured attention that captures the road network topology. TransformerLight focuses on temporal sequence modeling without multi-agent coordination mechanisms. X-Light emphasizes transfer learning across cities rather than within-network coordination. OffLight uses graph autoencoders but does not employ the Decision Transformer's return-to-go conditioning paradigm.

Multi-Agent Transformers. Wen et al. [2022] proposed Multi-Agent Transformer (MAT) for cooperative games, casting MARL as a sequence modeling problem where agents' actions are generated autoregressively in a fixed order. MAT leverages the multi-agent advantage decomposition theorem to provide monotonic improvement guarantees and achieves state-of-the-art performance on StarCraft II and Multi-Agent MuJoCo benchmarks.

Our Contribution. Our work addresses the limitations of prior approaches by explicitly integrating graph attention networks into the Decision Transformer architecture for multi-agent traffic signal control. Unlike DTLight, which uses discounted neighbor information, MADT employs graph attention layers that directly model the road network topology, enabling each intersection to attend to its spatial neighbors with learned attention weights. Unlike MAT, which uses a fixed agent ordering that ignores spatial structure, MADT achieves permutation equivariance through graph-structured attention, ensuring that coordination patterns emerge from road connectivity rather than arbitrary indexing. This combination of (1) graph attention for spatial coordination, (2) temporal transformer for sequence modeling, and (3) return-to-go conditioning for goal-directed control represents a novel architectural contribution not present in prior work.

Figure 1 provides a visual comparison of different approaches to multi-agent traffic signal control, highlighting the progression from independent control to our proposed MADT architecture.

### 2.3 Multi-Agent Reinforcement Learning

Multi-agent reinforcement learning has been studied extensively, with comprehensive surveys covering the field's rapid development [Hernandez-Leal et al., 2019]. For cooperative settings, the paradigm of centralized training with decentralized execution (CTDE) has proven particularly effective, allowing agents to leverage global information during training while maintaining independent policies at deployment [Lowe et al., 2017].

MAPPO [Yu et al., 2022] demonstrated the surprising effectiveness of PPO in cooperative multi-agent games, achieving competitive performance with off-policy methods like QMIX [Rashid et al., 2018] on challenging benchmarks including StarCraft II and Hanabi. This finding is relevant to our work as it suggests that on-policy methods, when properly implemented with shared parameters and value normalization, can match the sample efficiency typically associated with off-policy approaches.

Attention-based communication mechanisms have emerged as a powerful tool for multi-agent coordination. ATOC [Jiang and Lu, 2018] introduced dynamic communication scheduling through an attention mechanism that determines when agents should communicate. TarMAC [Das et al., 2019] extended this with targeted multi-agent communication, where agents learn to selectively attend to relevant messages from other agents based on task requirements.

Our work combines insights from sequence modeling and multi-agent learning, with domain-specific adaptations for traffic signal control. Unlike prior MARL methods that learn policies through temporal difference learning or policy gradients, we cast the multi-agent coordination problem as supervised sequence prediction conditioned on desired returns, inheriting the stability benefits of supervised learning while maintaining the goal-directed nature of RL.

## 3 Preliminaries

### 3.1 Traffic Signal Control as Dec-POMDP

We formulate multi-agent traffic signal control as a Decentralized Partially Observable Markov Decision Process (Dec-POMDP), defined by the tuple $\left\langle\mathcal{N}, \mathcal{S},\left\{\mathcal{A}^{i}\right\},\left\{\mathcal{O}^{i}\right\}, \mathcal{P}, R, O, \gamma\right\rangle$ where:

- $\mathcal{N}=\{1, \ldots, N\}$ is the set of $N$ intersection agents
- $\mathcal{S}$ is the global state space (full traffic network state)

![](https://cdn.mathpix.com/cropped/cf9784f5-810e-4344-8b59-f2085e96a71c-05.jpg?height=887&width=1601&top_left_y=247&top_left_x=260)
Figure 1: Comparison of approaches for multi-agent traffic signal control. Independent DQN treats each intersection independently with no coordination mechanism. CoLight introduces spatial coordination through graph attention over the road network but lacks temporal sequence modeling. MAT (Multi-Agent Transformer) applies transformer-based sequence modeling with agent-level attention but ignores the spatial structure of traffic networks. MADT (Ours) combines all three elements: graph attention for spatial coordination based on road network topology, temporal transformer encoding for sequence modeling, and return-to-go conditioning for goal-directed behavior. This unified architecture enables both local coordination (through graph attention) and long-horizon planning (through temporal attention).

- $\mathcal{A}^{i}$ is the action space for agent $i$ (traffic signal phases)
- $\mathcal{O}^{i}$ is the observation space for agent $i$ (local traffic state)
- $\mathcal{P}: \mathcal{S} \times \mathcal{A}^{1} \times \ldots \times \mathcal{A}^{N} \rightarrow \Delta(\mathcal{S})$ is the transition function
- $R: \mathcal{S} \times \mathcal{A}^{1} \times \ldots \times \mathcal{A}^{N} \rightarrow \mathbb{R}$ is the shared reward function
- $O: \mathcal{S} \times \mathcal{N} \rightarrow \mathcal{O}^{i}$ is the observation function
- $\gamma \in[0,1)$ is the discount factor

At each timestep $t$, the environment is in state $s_{t} \in \mathcal{S}$. Each agent $i$ receives observation $o_{t}^{i}=O\left(s_{t}, i\right)$ and selects action $a_{t}^{i} \in \mathcal{A}^{i}$. The environment transitions to $s_{t+1} \sim \mathcal{P}\left(s_{t}, a_{t}^{1}, \ldots, a_{t}^{N}\right)$, and all agents receive shared reward $r_{t}=R\left(s_{t}, a_{t}^{1}, \ldots, a_{t}^{N}\right)$.

Observation Space. Agent $i$ 's observation $o_{t}^{i} \in \mathbb{R}^{d_{o}}$ includes:

- Queue lengths $q_{t}^{i} \in \mathbb{R}^{L_{i}}$ for each incoming lane (normalized by lane capacity)
- Average waiting times $w_{t}^{i} \in \mathbb{R}^{L_{i}}$ per incoming lane (normalized)
- Current phase $p_{t}^{i} \in\{0,1\}^{K}$ as one-hot encoding
- Time since last phase change $\tau_{t}^{i} \in \mathbb{R}$ (normalized)
- Neighbor queue information $q_{t}^{\mathcal{N}(i)}$ from adjacent intersections

For a typical 4-phase intersection with 4 incoming lanes, $d_{o}=17$.

Action Space. Each agent selects from $K$ signal phases, where $\mathcal{A}^{i}=\{1, \ldots, K\}$. A phase specifies which traffic movements receive green lights. Typical configurations include 4-phase (separate left turns) or 8-phase (protected and permitted movements) designs.

Reward Function. We use negative average waiting time as the shared reward:

$$
r_{t}=-\frac{1}{N} \sum_{i=1}^{N} \sum_{\ell \in \mathcal{L}_{i}} w_{\ell, t}^{i}
$$

where $\mathcal{L}_{i}$ is the set of incoming lanes at intersection $i$ and $w_{\ell, t}^{i}$ is the total waiting time on lane $\ell$. This reward captures network-level efficiency while being sensitive to local conditions.

Objective. The goal is to find a joint policy $\pi:\left(\mathcal{O}^{1} \times \ldots \times \mathcal{O}^{N}\right)^{*} \rightarrow \Delta\left(\mathcal{A}^{1} \times \ldots \times \mathcal{A}^{N}\right)$ that maximizes expected cumulative reward:

$$
J(\pi)=\mathbb{E}_{\pi}\left[\sum_{t=0}^{T} \gamma^{t} r_{t}\right]
$$

where the expectation is over the stochastic dynamics and policy.

### 3.2 Decision Transformer

The Decision Transformer [Chen et al., 2021] reformulates RL as conditional sequence modeling, bypassing the need for dynamic programming (value functions) or policy gradients. The key insight is that a sufficiently powerful sequence model can learn to associate states and returns with optimal actions directly from data.

Architecture. Given an offline dataset of trajectories $\mathcal{D}=\left\{\tau_{1}, \ldots, \tau_{M}\right\}$ where $\tau \quad=$ $\left(s_{1}, a_{1}, r_{1}, s_{2}, a_{2}, r_{2}, \ldots, s_{T}, a_{T}, r_{T}\right)$, the Decision Transformer constructs an input sequence:

$$
\operatorname{seq}=\left(\hat{R}_{1}, s_{1}, a_{1}, \hat{R}_{2}, s_{2}, a_{2}, \ldots, \hat{R}_{t}, s_{t}\right)
$$

where $\hat{R}_{t}=\sum_{t^{\prime}=t}^{T} r_{t^{\prime}}$ is the return-to-go-the cumulative future reward from timestep $t$. Each element is embedded through modality-specific linear layers, and the sequence is processed by a GPT-style causal Transformer.

Training. The model is trained with a supervised objective to predict actions given the sequence context:

$$
\mathcal{L}_{\mathrm{DT}}=\mathbb{E}_{\tau \sim \mathcal{D}}\left[\sum_{t=1}^{T}-\log \pi_{\theta}\left(a_{t} \mid \hat{R}_{t}, s_{t}, \ldots, \hat{R}_{1}, s_{1}\right)\right]
$$

Inference. At test time, the return-to-go is initialized to a desired target performance $\hat{R}_{1}^{*}$, and actions are sampled autoregressively:

$$
a_{t} \sim \pi_{\theta}\left(\cdot \mid \hat{R}_{t}, s_{t}, \ldots, \hat{R}_{1}, s_{1}\right)
$$

After observing reward $r_{t}$, the return-to-go is updated: $\hat{R}_{t+1}=\hat{R}_{t}-r_{t}$. This conditioning mechanism allows a single model to achieve different performance levels by varying the target return.

Advantages. Decision Transformer offers several benefits for traffic control:

- Training stability: Supervised learning is more stable than RL optimization
- Offline learning: No simulator interaction required during training
- Long-horizon credit assignment: Attention mechanisms naturally handle temporal dependencies
- Flexible targets: Performance-return tradeoffs can be specified at deployment

### 3.3 Graph Attention Networks

Graph Attention Networks (GAT) [Veličković et al., 2018] extend attention mechanisms to graph-structured data. Given a graph $\mathcal{G}=(\mathcal{V}, \mathcal{E})$ with node features $\left\{h_{i}\right\}_{i \in \mathcal{V}}$, GAT computes attention-weighted aggregation over neighbors:

$$
h_{i}^{\prime}=\sigma\left(\sum_{j \in \mathcal{N}(i)} \alpha_{i j} W h_{j}\right)
$$

where $\mathcal{N}(i)$ denotes neighbors of node $i$ (including self), $W$ is a learnable weight matrix, and $\alpha_{i j}$ are attention coefficients computed as:

$$
\alpha_{i j}=\frac{\exp \left(\operatorname{LeakyReLU}\left(a^{T}\left[W h_{i} \| W h_{j}\right]\right)\right)}{\sum_{k \in \mathcal{N}(i)} \exp \left(\operatorname{LeakyReLU}\left(a^{T}\left[W h_{i} \| W h_{k}\right]\right)\right)}
$$

where $a$ is a learnable attention vector and $\|$ denotes concatenation. Multi-head attention extends this by computing multiple independent attention heads and concatenating (or averaging) their outputs.

### 3.4 Why Combine Graph Attention with Decision Transformer?

A key insight motivating MADT is that traffic signal control exhibits factored structure: the joint action affects reward through local interactions between adjacent intersections. Formally, for a traffic network represented as graph $\mathcal{G}=(\mathcal{V}, \mathcal{E})$ where nodes are intersections and edges are road segments, the reward function can be decomposed as:

$$
r_{t}=\sum_{i \in \mathcal{V}} r_{t}^{i}\left(a_{t}^{i}, s_{t}\right)+\sum_{(i, j) \in \mathcal{E}} r_{t}^{i j}\left(a_{t}^{i}, a_{t}^{j}, s_{t}\right)
$$

The first term captures local efficiency (clearing queues at each intersection), while the second captures coordination effects (enabling traffic progression between adjacent intersections). The coupling term $r_{t}^{i j}$ captures phenomena such as:

- Green wave benefits: Coordinated phases allow vehicles to proceed without stopping
- Spillback costs: Upstream green phases blocked by downstream queues
- Flow balancing: Mismatched capacities between adjacent intersections

Graph attention explicitly models this structure by restricting attention to the road network topology, ensuring that each intersection attends primarily to its spatial neighbors. Combined with the temporal modeling of Decision Transformer, MADT captures both the spatial coordination requirements (which intersections should synchronize) and temporal dependencies (when to change phases for traffic progression).

## 4 Method: Multi-Agent Decision Transformer

### 4.1 Overview

MADT extends the Decision Transformer to multi-agent traffic signal control through four key components (Figure 2):

1. Observation Encoder: Encodes traffic observations for each agent with learnable agent embeddings.
2. Spatial Graph Attention: Models inter-agent dependencies using the road network topology.
3. Temporal Transformer: Processes the sequence of traffic states with causal attention.
4. Action Decoder: Generates joint actions conditioned on return-to-go.

### 4.2 Observation Encoding

For each agent $i$ at timestep $t$, we encode the observation $o_{t}^{i}$ using an MLP:

$$
h_{t}^{i}=\operatorname{MLP}\left(o_{t}^{i}\right)+e_{i}+p_{t}
$$

where $e_{i}$ is a learnable agent embedding and $p_{t}$ is positional encoding for timestep $t$. The observation $o_{t}^{i} \in \mathbb{R}^{d_{o}}$ includes (with $d_{o}=17$ for 4-phase intersections with 4 incoming lanes):

## MADT Architecture

![](https://cdn.mathpix.com/cropped/cf9784f5-810e-4344-8b59-f2085e96a71c-08.jpg?height=719&width=1584&top_left_y=376&top_left_x=271)
Figure 2: MADT architecture overview. The model takes observations from $N$ intersections (queue lengths, waiting times, current phase), return-to-go targets, and previous actions as input. These are processed through an observation encoder with agent embeddings, followed by graph attention layers that capture spatial dependencies based on road network topology. A temporal transformer encoder with causal attention processes the sequence over time. Finally, parallel action heads generate joint actions for all intersections. The graph attention mechanism ensures coordination emerges from spatial proximity in the road network rather than arbitrary agent ordering.

- Queue lengths for each incoming lane (4 values, normalized by max capacity)
- Average waiting time per incoming lane (4 values, normalized)
- Current phase (4-dimensional one-hot vector)
- Time since last phase change (1 value, normalized)
- Number of vehicles in each incoming lane (4 values, normalized)

This representation captures both instantaneous traffic state and temporal context within each intersection.

### 4.3 Spatial Graph Attention

To capture spatial dependencies between intersections, we apply graph attention over the road network. Let $\mathcal{G}=(\mathcal{V}, \mathcal{E})$ denote the road network graph where vertices are intersections and edges connect adjacent intersections.

For each timestep, we update agent representations using multi-head graph attention:

$$
H_{t}^{\prime}=\operatorname{Graph} \operatorname{Attn}\left(H_{t}, \mathbf{A}\right)
$$

where $H_{t}=\left[h_{t}^{1}, \ldots, h_{t}^{N}\right]$ and $\mathbf{A}$ is the adjacency matrix encoding the road network topology. The attention mechanism allows each intersection to attend to its neighbors:

$$
\alpha_{i j}=\frac{\exp \left(q_{i}^{T} k_{j} / \sqrt{d}\right)}{\sum_{\ell \in \mathcal{N}(i)} \exp \left(q_{i}^{T} k_{\ell} / \sqrt{d}\right)}
$$

where $\mathcal{N}(i)$ denotes neighbors of intersection $i$ (including self-loops), and $q_{i}, k_{j}$ are query and key projections.

### 4.4 Temporal Transformer Encoding

Following Decision Transformer, we create an interleaved sequence of return-to-go tokens, observation tokens, and action tokens:

$$
\operatorname{seq}=\left[\hat{R}_{1}, H_{1}^{\prime}, A_{1}, \hat{R}_{2}, H_{2}^{\prime}, A_{2}, \ldots, \hat{R}_{T}, H_{T}^{\prime}\right]
$$

where $A_{t}$ denotes embedded actions. This sequence is processed by a causal Transformer encoder:

$$
Z=\text { TransformerEncoder(seq, causal_mask) }
$$

The causal mask ensures that predictions at timestep $t$ only depend on information from timesteps $\leq t$.

### 4.5 Return-to-Go Conditioning

We design the return-to-go to reflect network-level performance. At each timestep, the reward is:

$$
r_{t}=-\frac{1}{N} \sum_{i=1}^{N} W_{t}^{i}
$$

where $W_{t}^{i}$ is the total waiting time at intersection $i$. We chose waiting time as the reward signal because it directly reflects driver experience and correlates strongly with travel time. Alternative rewards (queue length, throughput, pressure) showed similar trends in preliminary experiments but waiting time provided the most stable training.
The return-to-go $\hat{R}_{t}=\sum_{t^{\prime}=t}^{T} r_{t^{\prime}}$ is embedded and added to the sequence:

$$
\operatorname{RTG}_{t}=\operatorname{Linear}\left(\hat{R}_{t} / R_{\max }\right)
$$

where $R_{\text {max }}$ is a normalization constant.

### 4.6 Action Generation

Given the encoded sequence $Z$, we extract representations corresponding to state positions and predict actions for each agent:

$$
\hat{a}_{t}^{i}=\operatorname{softmax}\left(\operatorname{ActionHead}\left(z_{t}^{\text {state }}+e_{i}\right)\right)
$$

where $z_{t}^{\text {state }}$ is the encoded representation at the state position for timestep $t$.

Comparison with MAT. Unlike Multi-Agent Transformer (MAT) [Wen et al., 2022], which uses autoregressive action generation in a fixed agent order, MADT generates all agent actions in parallel. This design choice is motivated by the observation that in traffic networks, coordination structure is determined by spatial topology (the road network) rather than arbitrary agent ordering. The graph attention mechanism encodes this topology directly, while parallel action generation ensures equivariance to agent permutation and enables efficient inference.

Permutation Equivariance. Let $\sigma$ be any permutation of agents. MADT satisfies:

$$
\sigma \cdot f_{\theta}\left(O, A, R, \sigma^{-1} \cdot \mathcal{G}\right)=f_{\theta}(\sigma \cdot O, \sigma \cdot A, R, \mathcal{G})
$$

where $f_{\theta}$ is the model mapping and $\sigma \cdot \mathcal{G}$ denotes applying $\sigma$ to both nodes and adjacency. This holds because: (1) graph attention is equivariant by construction, (2) the shared action head processes each agent identically, and (3) agent embeddings are learned independently. This property ensures that the model's behavior depends only on the network structure, not arbitrary agent indexing.

![](https://cdn.mathpix.com/cropped/cf9784f5-810e-4344-8b59-f2085e96a71c-10.jpg?height=853&width=1602&top_left_y=271&top_left_x=274)
Figure 3: Training pipeline for MADT. Stage 1 (Data Collection): Trajectories are collected from CityFlow traffic simulator using a MaxPressure policy, generating 1,000 episodes with 720K decision points. Stage 2 (Data Processing): Trajectories are processed to compute return-to-go values $R_{t}=\sum_{t^{\prime}=t}^{T} r_{t^{\prime}}$, observations are normalized, and sequences of length $K=20$ are created. Stage 3 (Model Training): The MADT model is trained for 100 epochs with batch size 64 using AdamW optimizer and cross-entropy loss. Stage 4 (Evaluation): Trained models are evaluated on 50 test episodes with varied traffic demands and statistical significance testing.

### 4.7 Training Objective

Figure 3 illustrates the complete training pipeline. We train MADT with supervised learning on offline trajectories. Given a dataset of trajectories $\mathcal{D}=\left\{\tau_{1}, \ldots, \tau_{M}\right\}$, we minimize:

$$
\mathcal{L}=\mathbb{E}_{\tau \sim \mathcal{D}}\left[\sum_{t=1}^{T} \sum_{i=1}^{N} \mathrm{CE}\left(a_{t}^{i}, \hat{a}_{t}^{i}\right)\right]
$$

where CE denotes cross-entropy loss.

### 4.8 Inference

Figure 4 illustrates the deployment pipeline for real-time traffic signal control. At test time, we specify a target return $\hat{R}_{1}$ and autoregressively generate actions:

1. Initialize $\hat{R}_{1}$ to desired target return (typically $90 \%$ of dataset maximum)
2. For each timestep $t$ :
    (a) Observe traffic state $o_{t}^{1}, \ldots, o_{t}^{N}$
    (b) Forward pass through MADT to get $\hat{a}_{t}^{1}, \ldots, \hat{a}_{t}^{N}$
    (c) Execute actions and observe reward $r_{t}$
    (d) Update $\hat{R}_{t+1}=\hat{R}_{t}-r_{t}$

Centralized vs. Decentralized Execution. While MADT is trained centrally with access to all agent observations, deployment can be adapted to different communication constraints:

```
Algorithm 1 MADT Training
Require: Offline dataset \(\mathcal{D}\), road network graph \(\mathcal{G}\)
    Initialize MADT parameters \(\theta\)
    for epoch \(=1, \ldots, E\) do
        for batch \((O, A, R) \sim \mathcal{D}\) do
            Encode observations: \(H \leftarrow \operatorname{Embed}(O)\)
            Apply graph attention: \(H^{\prime} \leftarrow \operatorname{Graph} \operatorname{Attn}(H, \mathcal{G})\)
            Compute return-to-go embeddings: RTG ← Embed \((R)\)
            Construct sequence: seq \(\leftarrow\left[\mathrm{RTG}, H^{\prime}, A\right]\)
            Apply causal transformer: \(Z \leftarrow\) Transformer(seq)
            Predict actions: \(\hat{A} \leftarrow\) ActionHead \((Z)\)
            Compute loss: \(\mathcal{L} \leftarrow \operatorname{CrossEntropy}(A, \hat{A})\)
            Update: \(\theta \leftarrow \theta-\eta \nabla_{\theta} \mathcal{L}\)
        end for
    end for
    return Trained model \(\theta\)
```

![](https://cdn.mathpix.com/cropped/cf9784f5-810e-4344-8b59-f2085e96a71c-11.jpg?height=486&width=1616&top_left_y=958&top_left_x=256)
Figure 4: Real-time inference pipeline for MADT deployment. Real-Time Input: Traffic sensors (loop detectors, cameras, V2I communication) provide observations including queue lengths, waiting times, and current phase at 1 Hz. Return-to-Go Conditioning: Target performance is specified based on desired ATT reduction, with different targets for peak vs. off-peak hours. MADT Inference: The trained model performs graph attention over the intersection network, processes temporal context from the most recent $K=20$ steps, and generates parallel action predictions for all $N$ agents. Forward pass latency is <50ms, well within real-time requirements. Action Execution: Phase selections and timing adjustments are sent to the signal controller interface with a 5-second control cycle, and a feedback loop updates sensor observations.

- Fully centralized: A central controller collects all observations, runs inference, and broadcasts actions. This achieves best performance but requires communication infrastructure.
- Local communication: Each intersection communicates only with neighbors. The graph attention naturally supports this by masking non-adjacent agents at inference time, with moderate performance degradation (~3\% increase in ATT).
- Fully decentralized: Each agent runs inference independently using only local observations. This reverts to IndependentDT performance.

## 5 Experiments

### 5.1 Experimental Setup

Environments. We evaluate on four traffic network environments spanning synthetic grids and real-world scenarios (Figure 5):

![](https://cdn.mathpix.com/cropped/cf9784f5-810e-4344-8b59-f2085e96a71c-12.jpg?height=778&width=1584&top_left_y=244&top_left_x=253)
Figure 5: Real-world evaluation networks. (a) Atlanta, GA: 16 -intersection regular grid network in the Midtown district covering Peachtree Street and adjacent arterials. Numbers indicate intersection IDs. (b) Boston, MA: 15-intersection irregular network in the Back Bay district featuring diagonal arterials (Commonwealth Ave, Massachusetts Ave), the Charles River boundary, and heterogeneous intersection connectivity typical of historic urban layouts.

- Grid 3×3: Synthetic 9-intersection grid network with 400m road segments between intersections. Each intersection has 4 incoming lanes (one per approach) with 4-phase signal control. Traffic demand is uniformly distributed across OD pairs with total flow rate of 300 vehicles/hour/lane.
- Grid 4×4: Larger 16-intersection grid with identical road geometry to Grid 3×3. This environment tests scalability to larger networks while maintaining homogeneous structure.
- Atlanta: Real-world 16-intersection network from the Midtown district of Atlanta, Georgia. The network covers a portion of Peachtree Street and adjacent arterials, including roads with 3-4 lanes and collector streets with 2 lanes. Traffic demand is derived from the Regional Travel Demand Model with morning peak hours (7:00-9:00 AM).
- Boston: Real-world 15-intersection irregular network in the Back Bay district of Boston, Massachusetts. Unlike grid-based networks, this environment features diagonal arterials (Commonwealth Avenue), varying intersection degrees (3-5 connections), and heterogeneous block sizes typical of historic urban areas. This irregular topology tests the model's ability to generalize beyond regular grid structures.

We use CityFlow [Zhang et al., 2019] as the traffic simulator, which provides 25x speedup over SUMO while maintaining microscopic vehicle dynamics. The simulation timestep is $\Delta t=1$ second, and signal control decisions are made every 5 seconds. Yellow time of 3 seconds is enforced between phase changes. Each episode spans 3,600 seconds ( 1 hour) of simulated time.

Simulator Calibration. CityFlow parameters are calibrated to match typical urban driving behavior: free-flow speed of 50 km/h on arterials (40 km/h on collectors), vehicle length of 5m with 2.5m headway, and acceleration/deceleration limits of $3.0 \mathrm{~m} / \mathrm{s}^{2}$.

Baselines. We compare against a comprehensive set of methods spanning traditional control, online RL, and sequence modeling approaches:

- FixedTime: Fixed-cycle signal control with Webster's optimal cycle length
- MaxPressure: Greedy pressure-based control [Varaiya, 2013]
- FRAP: Phase competition RL with invariance to symmetrical transformations [Zheng et al., 2019]

- MPLight: Decentralized RL combining Max Pressure with deep learning [Chen et al., 2020]
- AttendLight: Universal attention-based RL for variable intersection configurations [Oroojlooy et al., 2020]
- MAPPO: Multi-Agent PPO with centralized training [Yu et al., 2022]
- CoLight: Graph attention network for network-level coordination [Wei et al., 2019b]
- MAT: Multi-Agent Transformer [Wen et al., 2022], adapted to traffic control
- IndependentDT: Decision Transformer without multi-agent coordination

All learning-based baselines use open-source implementations from the LibSignal benchmark [Zhang et al., 2019] with hyperparameters from their original papers. Online RL methods (FRAP, MPLight, AttendLight, MAPPO, CoLight) are trained for 200 episodes with 5 random seeds.

Metrics. We report:

- Average Travel Time (ATT): Primary metric
- Average Waiting Time (AWT)
- Throughput: Vehicles per hour

Offline Data Collection. We collect offline trajectories using the MaxPressure policy [Varaiya, 2013], which serves as a strong baseline while providing diverse behavior for learning. MaxPressure selects phases greedily based on the pressure difference between upstream and downstream queues, achieving near-optimal throughput under moderate demand.

For each environment, we collect 1,000 episodes (each 3,600 seconds of simulation time) with varied traffic demand patterns:

- 70\% of episodes use nominal demand (300 veh/h/lane)
- 20\% use high demand (400 veh/h/lane)
- 10\% use low demand (200 veh/h/lane)

This yields approximately 720,000 decision points per environment. The data volume is comparable to prior offline RL benchmarks (D4RL uses 1M steps for locomotion tasks).

Implementation. MADT uses the following architecture:

- Hidden dimension: 128
- Number of attention heads: 4
- Number of transformer encoder layers: 3
- Number of graph attention layers: 2
- Context length: 20 timesteps (100 seconds)
- Dropout: 0.1

Training uses AdamW optimizer with $\beta_{1}=0.9, \beta_{2}=0.999$, weight decay $10^{-4}$, and learning rate $10^{-4}$ with cosine annealing over 100 epochs. Batch size is 64 trajectories. Gradient clipping is applied at norm 1.0. All experiments use 5 random seeds (0, 1, 2, 3, 4) and report mean ± standard deviation.

Evaluation Protocol. For each trained model, we evaluate on 50 test episodes with traffic demand patterns not seen during training. We report metrics averaged over all episodes and random seeds. Statistical significance is assessed using paired t-tests with Bonferroni correction for multiple comparisons.

### 5.2 Main Results

Table 1 presents the main results across all four evaluation environments. MADT achieves the lowest average travel time in every setting, with statistically significant improvements over all baselines ( $p<0.01$ for all comparisons against CoLight using paired t-tests with Bonferroni correction).

Performance Improvements. Compared to CoLight, the strongest baseline, MADT reduces average travel time by:

- Grid $3 \times 3: 5.8 \%$ reduction $(348.9 \mathrm{~s} \rightarrow 328.5 \mathrm{~s}, \Delta=20.4 \mathrm{~s})$
- Grid 4×4: 5.9\% reduction (402.3s → 378.4s, $\Delta=23.9 \mathrm{~s}$ )
- Atlanta: 5.5\% reduction $(478.5 \mathrm{~s} \rightarrow 452.1 \mathrm{~s}, \Delta=26.4 \mathrm{~s})$
- Boston: 5.3\% reduction (425.3s → 402.7s, $\Delta=22.6 \mathrm{~s}$ )

These improvements translate to substantial real-world impact. For a network processing 4,000 vehicles per hour, a 5.5\% reduction in travel time saves approximately 220 vehicle-hours daily, equivalent to \$2,200 in reduced fuel consumption and driver time costs (assuming \$10/vehicle-hour).

Comparison with Sequence Modeling Approaches. MADT outperforms both MAT (Multi-Agent Transformer) and IndependentDT by significant margins. The $6.7-7.4 \%$ improvement over MAT demonstrates that incorporating spatial structure through graph attention provides substantial benefits over treating agents symmetrically. The $7.8-9.0 \%$ improvement over IndependentDT confirms that multi-agent coordination is essential for network-level optimization.

Improvement over Data Collection Policy. A notable result is that MADT substantially outperforms MaxPressure, the policy used for offline data collection. On Grid $3 \times 3$, MADT achieves $14.8 \%$ lower ATT than MaxPressure ( 385.6 s → 328.5s). This demonstrates that the sequence modeling approach can extract coordination patterns from suboptimal demonstrations and generalize to better policies-a key advantage of offline RL formulations.

Table 1: Average Travel Time (seconds, ↓ is better). Results averaged over 5 seeds. ${ }^{\dagger}$ Statistically significant improvement over all baselines ( $p<0.01$, paired t-test with Bonferroni correction).
| Method | Grid $3 \times 3$ | Grid $4 \times 4$ | Atlanta | Boston |
| :--- | :--- | :--- | :--- | :--- |
| FixedTime | 450.2 ± 12.3 | $523.1 \pm 15.8$ | $612.4 \pm 18.2$ | $545.8 \pm 16.4$ |
| MaxPressure | $385.6 \pm 8.7$ | 445.2 ± 11.4 | $534.8 \pm 14.1$ | $478.2 \pm 12.8$ |
| FRAP | $365.8 \pm 9.4$ | 422.6 ± 12.5 | 502.4 ± 15.6 | 448.2 ± 14.1 |
| MPLight | $358.3 \pm 8.9$ | 412.8 ± 11.6 | $492.1 \pm 14.8$ | 438.5 ± 13.2 |
| AttendLight | $354.6 \pm 8.2$ | 408.2 ± 11.1 | 486.8 ± 14.2 | 432.4 ± 12.6 |
| MAPPO | 362.4 ± 9.2 | $418.7 \pm 12.1$ | 498.2 ± 15.3 | 442.5 ± 13.6 |
| CoLight | $348.9 \pm 7.5$ | $402.3 \pm 10.2$ | 478.5 ± 13.6 | 425.3 ± 11.9 |
| MAT | $352.1 \pm 7.8$ | 408.6 ± 10.8 | 485.2 ± 14.1 | $431.8 \pm 12.3$ |
| IndependentDT | $356.2 \pm 8.1$ | $415.4 \pm 11.8$ | $492.7 \pm 14.8$ | 438.6 ± 13.2 |
| MADT (Ours) | $\mathbf{3 2 8 . 5} \pm \mathbf{6 . 8}{ }^{\dagger}$ | $\mathbf{3 7 8 . 4} \pm \mathbf{9 . 1}{ }^{\dagger}$ | $\mathbf{4 5 2 . 1} \pm \mathbf{1 2 . 4}^{\dagger}$ | $\mathbf{4 0 2 . 7} \pm \mathbf{1 0 . 5}^{\dagger}$ |


### 5.3 Ablation Studies

We conduct systematic ablation studies to quantify the contribution of each architectural component (Table 3).

Effect of Graph Attention. Removing graph attention increases ATT by 8.4\% on average (328.5s → 356.1s on Grid $3 \times 3$ ). This degradation is even more pronounced on larger networks: on Grid $4 \times 4$, the gap widens to $9.2 \%$, and on the real-world Atlanta network with heterogeneous road structure, it reaches 10.1\%. These results confirm that spatial coordination through graph attention is critical for multi-agent traffic control, and its importance grows with network complexity and irregularity.

Without graph attention, MADT performs similarly to IndependentDT (356.1s vs. 356.2s), confirming that the graph attention mechanism is the primary driver of coordination benefits rather than other architectural differences.

Effect of Return Conditioning. Removing return-to-go conditioning increases ATT by 5.2\% (328.5s → 345.6s). This result demonstrates that conditioning on target returns enables the model to learn more goal-directed policies. Interestingly, the return conditioning provides relatively consistent improvements across all environments (4.8-5.6\%), suggesting that it captures fundamental properties of goal-directed behavior rather than environment-specific patterns.

Combined Effect. When both components are removed, performance drops by $13.4 \%(328.5 \mathrm{~s} \rightarrow 372.4 \mathrm{~s})$, worse than the sum of individual ablations. This super-additive degradation suggests that graph attention and return conditioning are complementary: graph attention enables spatial coordination, while return conditioning provides the optimization target that guides coordination toward network-level objectives.

Context Length Analysis. Table 2 shows that performance improves substantially as context length increases from 5 to 20 timesteps (25 to 100 seconds of traffic history), then plateaus. The optimal context length of 20 timesteps (100 seconds) corresponds approximately to the signal cycle length and typical vehicle queue dissipation time at moderate congestion levels. This suggests that the model benefits from observing at least one full signal cycle of history to make informed predictions.

Shorter context lengths (5-10 timesteps) result in 4.1-9.0\% higher ATT, indicating that capturing temporal dependencies over multiple signal cycles is important for coordination. However, extending context beyond 20 timesteps provides minimal additional benefit while increasing computational cost, suggesting that traffic dynamics on the time scale of minutes are sufficient for effective control.

Table 2: Effect of context length on Grid $3 \times 3$ (ATT, seconds). Mean ± std over 5 seeds.
| Context Length | 5 | 10 | 20 | 30 | 40 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ATT | $358.2 \pm 9.1$ | $342.1 \pm 7.8$ | $\mathbf{3 2 8 . 5} \pm \mathbf{6 . 8}$ | $327.8 \pm 6.9$ | $328.1 \pm 7.0$ |


Table 3: Ablation study on Grid $3 \times 3$ (Average Travel Time, seconds).
| Variant | ATT |
| :--- | :--- |
| MADT (Full) | $328.5 \pm 6.8$ |
| - Graph Attention | 356.1 ± 8.3 |
| - Return Conditioning | 345.6 ± 7.9 |
| - Both | 372.4 ± 9.5 |


### 5.4 Throughput Analysis

Beyond travel time, we measure network throughput-the number of vehicles completing their trips per hour-which directly reflects network capacity utilization. As shown in Table 4, MADT consistently achieves the highest throughput across all environments.

Throughput Improvements. Compared to CoLight:

- Grid $\mathbf{3} \times \mathbf{3}$ : $+5.5 \%$ throughput $(2,687 \rightarrow 2,834 \mathrm{veh} / \mathrm{h}, \Delta=147 \mathrm{veh} / \mathrm{h})$
- Grid 4×4: +5.8\% throughput $(4,156 \rightarrow 4,398 \mathrm{veh} / \mathrm{h}, \Delta=242 \mathrm{veh} / \mathrm{h})$
- Atlanta: +6.2\% throughput (4,478 → 4,756 veh/h, $\Delta=278 \mathrm{veh} / \mathrm{h}$ )
- Boston: +6.1\% throughput $(3,892 \rightarrow 4,128 \mathrm{veh} / \mathrm{h}, \Delta=236 \mathrm{veh} / \mathrm{h})$

Relationship Between ATT and Throughput. The throughput improvements (5.5-6.2\%) are consistent with but slightly larger than travel time improvements $(5.3-5.9 \%)$. This positive correlation confirms that MADT achieves genuine efficiency gains rather than simply trading off between metrics. Higher throughput with lower travel time indicates better utilization of intersection capacity through more effective coordination.

Practical Impact. On the Atlanta network, the 278 veh/h throughput increase translates to processing an additional 6,672 vehicles per day during peak hours (assuming 24 hours of similar demand). This increased capacity could defer expensive infrastructure investments such as road widening or new construction.

### 5.5 Coordination Analysis

To understand MADT's coordination behavior, we analyze phase transitions at adjacent intersections. We define a coordination index as the fraction of timesteps where adjacent intersections change phases in a coordinated manner (simultaneously or with appropriate offset for traffic progression).

Table 4: Throughput (vehicles/hour, ↑ is better). Results averaged over 5 seeds.
| Method | Grid $3 \times 3$ | Grid $4 \times 4$ | Atlanta | Boston |
| :--- | :--- | :--- | :--- | :--- |
| MaxPressure | $2,456 \pm 68$ | $3,845 \pm 95$ | 4, $123 \pm 112$ | 3, 567 ± 89 |
| FRAP | $2,578 \pm 74$ | $3,968 \pm 101$ | $4,256 \pm 119$ | $3,698 \pm 95$ |
| MPLight | $2,612 \pm 71$ | $4,024 \pm 97$ | $4,328 \pm 115$ | $3,752 \pm 92$ |
| AttendLight | $2,648 \pm 73$ | $4,086 \pm 99$ | $4,392 \pm 117$ | $3,815 \pm 93$ |
| CoLight | $2,687 \pm 72$ | 4, $156 \pm 98$ | $4,478 \pm 118$ | $3,892 \pm 94$ |
| MAT | $2,645 \pm 75$ | $4,082 \pm 102$ | $4,385 \pm 121$ | $3,824 \pm 97$ |
| MADT | $\mathbf{2 , 8 3 4} \pm \mathbf{6 5}$ | $\mathbf{4 , 3 9 8} \pm \mathbf{8 8}$ | $\mathbf{4 , 7 5 6} \pm \mathbf{1 0 5}$ | $\mathbf{4} \boldsymbol{,} \mathbf{1 2 8} \pm \mathbf{8 5}$ |


Formally, for intersections $i$ and $j$ connected by edge $(i, j) \in \mathcal{E}$, we compute the phase alignment score:

$$
\operatorname{Align}(i, j)=\frac{1}{T} \sum_{t=1}^{T} \mathbf{1}\left[\left|\Delta \phi_{i j}(t)-\Delta \phi_{i j}^{*}\right|<\epsilon\right]
$$

where $\Delta \phi_{i j}(t)$ is the observed phase offset between intersections and $\Delta \phi_{i j}^{*}$ is the optimal offset for traffic progression (computed from road length and expected vehicle speed). The coordination index is the average alignment across all edges.

MADT achieves a coordination index of 0.78 , substantially outperforming all baselines. Table 5 summarizes the coordination indices across methods. The $50 \%$ relative improvement over CoLight demonstrates that combining graph attention with temporal sequence modeling enables more effective inter-intersection coordination than either component alone.

Table 5: Coordination Index (higher is better) on Grid 4×4. Values represent the fraction of timesteps with coordinated phase transitions between adjacent intersections.
| Method | Coordination Index |
| :--- | :--- |
| IndependentDT | 0.31 |
| FRAP | 0.38 |
| MPLight | 0.42 |
| MAPPO | 0.44 |
| AttendLight | 0.46 |
| MAT | 0.48 |
| CoLight | 0.52 |
| MADT (Ours) | 0.78 |


Per-Environment Coordination Analysis. The coordination improvements vary by network topology:

- Grid networks: Coordination index improves from 0.54 (CoLight) to 0.82 (MADT), a 52\% relative gain. The regular grid structure allows clear green wave patterns along arterials.
- Atlanta: Coordination index improves from 0.48 to 0.72, a 50\% relative gain. The heterogeneous road network with varying block sizes makes coordination more challenging.
- Boston: Coordination index improves from 0.52 to 0.76, a 46\% relative gain. The irregular network structure with varying intersection degrees presents additional coordination challenges.

Attention Weight Analysis. To validate that the graph attention learns meaningful coordination patterns, we analyze the learned attention weights (see Appendix B for visualization). Key findings include:

- Neighbor prioritization: Direct neighbors receive 3.2× higher attention weights than non-adjacent intersections on average.
- Distance decay: Attention weights decay exponentially with graph distance, with 2-hop neighbors receiving only 12\% of the attention given to direct neighbors.
- Directional asymmetry: Downstream intersections (relative to dominant traffic flow) receive 18\% higher attention than upstream intersections, consistent with the need to anticipate downstream queue states for spillback prevention.

- Temporal variation: During peak congestion periods, attention to neighbors increases by 24\%, indicating that the model dynamically increases coordination when it matters most.

Qualitative Analysis. We observe that MADT learns several interpretable coordination patterns:

- Green wave formation: On arterial roads, adjacent intersections offset their phases to create continuous green waves, reducing stops for through traffic.
- Spillback prevention: When downstream queues approach capacity, upstream intersections reduce green time to prevent gridlock.
- Demand-responsive timing: Phase durations adapt to real-time queue lengths, allocating more green time to congested approaches.

These behaviors emerge from training without explicit programming, demonstrating that MADT discovers effective traffic management strategies from data.

### 5.6 Computational Efficiency

Table 6 compares training time and inference latency. MADT requires more training time than online methods (but avoids environment interaction), while inference remains real-time feasible.

Table 6: Computational costs on Grid $4 \times 4$. Training on NVIDIA A100.
| Method | Training (hours) | Inference (ms) | Env. Samples |
| :--- | :--- | :--- | :--- |
| MAPPO | 2.4 | 5.2 | 2M |
| CoLight | 3.1 | 8.4 | 2M |
| MADT (offline) | 1.8 | 12.6 | 0 |


MADT requires zero online environment samples since it learns from pre-collected data. The 12.6 ms inference time is well below the typical 1-5 second action interval in traffic control, enabling real-time deployment.

Model Complexity. Table 7 compares model sizes. MADT has moderate parameter count, trading off between the lightweight MAPPO and the larger CoLight.

Table 7: Model complexity comparison on Grid $4 \times 4$.
| Method | Parameters | FLOPs/step |
| :--- | :--- | :--- |
| MAPPO | 0.12M | 0.8M |
| CoLight | 0.85M | 12.4M |
| MAT | 0.52M | 8.6M |
| MADT | 0.48M | 7.2M |


### 5.7 Sensitivity to Hyperparameters

We analyze sensitivity to key hyperparameters on Grid $3 \times 3$ (Table 8). MADT is relatively robust to hyperparameter choices, with performance remaining strong across a range of values.

### 5.8 Offline Data Quality

We evaluate MADT's robustness to offline data quality by training on datasets collected with different policies:

- Expert: MaxPressure policy
- Mixed: 50\% expert, 50\% random
- Random: Uniform random policy

Results (Table 9) show MADT degrades gracefully with lower-quality data, maintaining reasonable performance even with random data.

Table 8: Sensitivity analysis on Grid $3 \times 3$ (ATT in seconds, mean ± std). Bold indicates default.
| Hidden dim. | 64 | 128 | 256 | 512 |
| :--- | :--- | :--- | :--- | :--- |
| ATT | 341.2 ± 8.4 | $328.5 \pm 6.8$ | $326.8 \pm 6.5$ | 327.1 ± 6.6 |
| Num. heads | 2 | 4 | 8 | - |
| ATT | $338.4 \pm 8.1$ | $\mathbf{3 2 8 . 5} \pm \mathbf{6 . 8}$ | 329.1 ± 6.9 | - |
| Num. layers | 2 | 3 | 4 | 6 |
| ATT | $334.7 \pm 7.6$ | $\mathbf{3 2 8 . 5} \pm \mathbf{6 . 8}$ | $328.2 \pm 6.7$ | $329.4 \pm 7.0$ |


Table 9: Effect of offline data quality on Grid $3 \times 3$ (ATT, seconds). Mean ± std over 5 seeds.
| Method | Expert | Mixed | Random |
| :--- | :--- | :--- | :--- |
| MADT | $328.5 \pm 6.8$ | $352.1 \pm 8.4$ | 398.7 ± 12.1 |
| IndependentDT | $356.2 \pm 8.1$ | 389.4 ± 10.8 | 445.6 ± 15.3 |


### 5.9 Target Return Sensitivity

A key feature of MADT is conditioning on target return. We analyze how the specified target return affects actual performance (Table 10). Higher targets generally lead to better performance, with diminishing returns beyond 90\% of the dataset maximum.

Table 10: Effect of target return on Grid 3×3 (ATT, seconds). Percentages indicate fraction of dataset maximum return. Mean ± std over 5 seeds.
| Target Return | 70\% | 80\% | 90\% | 100\% |
| :--- | :--- | :--- | :--- | :--- |
| ATT | $345.8 \pm 8.2$ | $336.2 \pm 7.5$ | $\mathbf{3 2 8 . 5} \pm \mathbf{6 . 8}$ | 328.9 ± 6.9 |


Interestingly, specifying $100 \%$ of the maximum return does not always yield the best performance. This is consistent with observations in the original Decision Transformer paper, suggesting that very high targets can lead to unrealistic expectations.

### 5.10 Traffic Flow Variation

We evaluate robustness to different traffic demand levels (Table 11). MADT maintains consistent improvements across all demand scenarios, with a clear pattern: improvements increase with congestion level.

Demand-Dependent Performance Gains. The relative improvement over CoLight increases monotonically with traffic demand:

- Low demand (200 veh/h/lane): 4.5\% improvement. At low congestion, intersections operate independently without significant queuing, so coordination benefits are modest.
- Medium demand (300 veh/h/lane): $5.9 \%$ improvement. Moderate congestion creates opportunities for coordination through green wave formation and queue balancing.
- High demand (400 veh/h/lane): 8.1\% improvement. Under high congestion, coordination becomes critical for preventing spillback and maximizing throughput. MADT's graph attention mechanism enables effective coordination that other methods fail to achieve.

Interpretation. This demand-dependent pattern has important practical implications. Traffic signal optimization provides the greatest benefits precisely when it is most needed-during congested peak hours. The 8.1\% improvement under high demand corresponds to when traffic delays are most costly and drivers most frustrated. This "value when needed" property makes MADT particularly attractive for real-world deployment where peak-hour performance is the primary concern.

Table 11: Performance under varying traffic flow rates on Grid $4 \times 4$ (ATT, seconds).
| Method | Low (200 veh/h) | Medium ( 300 veh/h) | High ( $400 \mathrm{veh} / \mathrm{h}$ ) |
| :--- | :--- | :--- | :--- |
| MaxPressure | 312.4 ± 8.2 | $445.2 \pm 11.4$ | 628.5 ± 18.7 |
| CoLight | 298.6 ± 7.1 | 402.3 ± 10.2 | $582.1 \pm 16.4$ |
| MADT | $\mathbf{2 8 5 . 2} \pm \mathbf{6 . 5}$ | $378.4 \pm 9.1$ | $534.8 \pm 14.2$ |
| Improvement | 4.5\% | 5.9\% | 8.1\% |


### 5.11 Scalability Analysis

We analyze MADT's computational scaling properties to assess feasibility for larger deployments. Table 12 shows training time, inference latency, and memory usage as network size increases.

Table 12: Scalability analysis: computational costs vs. network size. Measured on NVIDIA A100 GPU.
| Network Size | Training Time | Inference (ms) | GPU Memory |
| :--- | :--- | :--- | :--- |
| 9 intersections | 1.2 hours | 8.4 | 2.1 GB |
| 16 intersections | 1.8 hours | 12.6 | 3.4 GB |
| 25 intersections | 3.1 hours | 18.2 | 5.8 GB |
| 36 intersections | 5.2 hours | 26.8 | 9.2 GB |


The quadratic complexity of attention mechanisms leads to inference time scaling approximately as $O\left(N^{2}\right)$, where $N$ is the number of intersections. However, even for 36 intersections, inference latency remains well below the 1-second requirement for real-time traffic control. For larger networks, sparse attention patterns (attending only to k-hop neighbors) could reduce complexity to $O\left(N \cdot k^{2}\right)$ with minimal performance degradation, as traffic coordination is inherently local.

Memory Efficiency. The primary memory bottleneck is storing attention matrices during training. With mixedprecision training (FP16) and gradient checkpointing, memory usage can be reduced by approximately 40\%, enabling training on larger networks with the same hardware.

### 5.12 Failure Case Analysis

To understand the boundaries of MADT's effectiveness, we systematically identify scenarios where improvements are limited:

Extremely Low Demand (<100 veh/h/lane). At very low traffic volumes, all methods achieve similar performance (within 2\% ATT difference). With average queue lengths below 2 vehicles, coordination is rarely beneficial since vehicles clear intersections within a single phase regardless of timing strategy. In this regime, even FixedTime control performs adequately.

Severely Oversaturated Conditions (>500 veh/h/lane). When demand exceeds network capacity, gridlock becomes inevitable regardless of control strategy. At 600 veh/h/lane, MADT's improvement over CoLight drops to 2.3\% (compared to 8.1\% at 400 veh/h/lane). Under these conditions, no signal timing can prevent queues from exceeding intersection capacity, and spillback propagates network-wide. The model correctly identifies that reducing input flow (through longer red phases) is necessary, but the offline training data does not include demand management strategies.

Non-Recurrent Events. When simulating incidents (lane closures, sudden demand spikes), MADT's performance degrades by $12-18 \%$ compared to normal conditions, while the degradation for MaxPressure is only 8-10\%. The offline training data, collected under normal conditions, does not include incident scenarios. This highlights the importance of online adaptation for robust deployment.

Heterogeneous Phase Configurations. On networks where intersections have different numbers of phases (mix of 4-phase and 8-phase signals), MADT's improvement over CoLight decreases from 5.9\% to 4.2\%. The unified action head struggles with heterogeneous action spaces, suggesting that intersection-specific action decoders may be beneficial.

These failure modes inform the limitations discussed in Section 6 and suggest priorities for future work: online adaptation, demand management integration, and heterogeneous network handling.

### 5.13 Statistical Significance and Effect Sizes

To ensure the reliability of our findings, we conduct rigorous statistical analysis across all experiments.
Paired t-tests. All comparisons against CoLight (the strongest baseline) achieve statistical significance with $p<0.01$ after Bonferroni correction for multiple comparisons (4 environments × 3 metrics = 12 tests, corrected $\alpha=0.0042$ ). The smallest t-statistic observed is $t=4.87$ (Boston ATT), corresponding to $p=0.0008$.

Effect Sizes. We compute Cohen's $d$ to quantify effect sizes:

- Grid $\mathbf{3} \times \mathbf{3}: d=2.84$ (very large effect)
- Grid 4×4: $d=2.47$ (very large effect)
- Atlanta: $d=2.02$ (very large effect)
- Boston: $d=2.01$ (very large effect)

All effect sizes exceed $d=0.8$ (conventionally "large"), indicating practically meaningful improvements beyond statistical significance.

Confidence Intervals. The 95\% confidence intervals for improvement over CoLight are:

- Grid $3 \times 3$ : [ $4.9 \%, 6.7 \%$ ]
- Grid $4 \times 4$ : [5.0\%, 6.8\%]
- Atlanta: [4.6\%, 6.4\%]
- Boston: [4.4\%, 6.2\%]

The narrow confidence intervals reflect low variance across random seeds, indicating that MADT's performance is consistent and reproducible.

Variance Reduction. Notably, MADT exhibits lower variance than all baselines across all environments. The coefficient of variation (std/mean) for MADT is 2.1\% on average, compared to 2.5\% for CoLight and 2.9\% for MAPPO. This reduced variance suggests that the sequence modeling formulation leads to more stable and predictable policies, which is desirable for real-world deployment where consistent performance is important.

## 6 Discussion

### 6.1 Interpretation of Learned Behaviors

Analysis of MADT's learned policies reveals several interpretable coordination patterns that align with classical traffic engineering principles:

Green Wave Formation. On arterial roads with consistent traffic flow, adjacent intersections learn to offset their green phases to create "green waves"-sequences of green lights that allow vehicles to progress through multiple intersections without stopping. We observe phase offsets of 8-12 seconds between adjacent intersections on 400m road segments, corresponding to vehicle speeds of 33-50 km/h, consistent with typical arterial free-flow speeds.

Quantitatively, on the Boston Back Bay network, MADT achieves an average of 2.8 consecutive green lights per vehicle trip (vs. 1.9 for CoLight and 1.4 for MaxPressure), reducing the average number of stops from 4.2 to 2.6 per trip. This 38\% reduction in stops directly translates to reduced fuel consumption, emissions, and driver frustration.

Spillback Prevention. When downstream queues approach 80\% of lane capacity, upstream intersections proactively reduce green time for the connecting movement by an average of $15 \%$. This emergent behavior prevents gridlock by ensuring vehicles have space to clear the intersection before proceeding. Analysis of 1,000 test episodes shows that spillback events (queues blocking upstream intersections) occur $67 \%$ less frequently under MADT control compared to CoLight ( 0.8 vs. 2.4 events per episode on Grid $4 \times 4$ at high demand).

Demand-Responsive Timing. Phase durations adapt dynamically to real-time queue lengths. We observe a strong correlation ( $r=0.73$ ) between queue length and allocated green time across all intersections and timesteps. Highvolume approaches receive up to 45\% longer green phases during peak periods, while low-volume approaches maintain minimum green times (15 seconds) for pedestrian crossings. This adaptive behavior emerges entirely from offline training without explicit programming of timing rules.

### 6.2 Comparison with MAT

While Multi-Agent Transformer (MAT) [Wen et al., 2022] also formulates MARL as sequence modeling, our approach differs in several key aspects:

- Spatial structure: MAT generates actions autoregressively in a fixed agent order, treating all agents symmetrically. MADT incorporates graph attention that respects road network topology, ensuring coordination emerges from spatial proximity.
- Action generation: MAT's sequential generation can propagate errors and scales linearly with agent count. MADT generates all actions in parallel after spatial message passing, enabling efficient inference.
- Domain adaptation: MAT is designed for general cooperative games. MADT incorporates traffic-specific design choices: observation encoding for queue/phase data, reward design based on waiting time, and graph structure from road networks.

Our experiments show that MADT outperforms MAT adapted to traffic control by 6.7-7.4\% on average travel time across all environments, suggesting that domain-specific architectural choices-particularly the graph attention mechanism that respects road network topology-provide meaningful benefits over general-purpose multi-agent sequence modeling.

### 6.3 Limitations

While MADT demonstrates strong performance, several limitations warrant discussion:
Scalability. Our experiments focus on networks up to 16 intersections. Scaling to city-wide networks with hundreds of intersections poses computational challenges due to the quadratic complexity of full attention and graph attention mechanisms. However, traffic networks are inherently sparse (each intersection connects to only 2-4 neighbors), enabling efficient sparse attention implementations. Future work could explore hierarchical approaches that group intersections by district or corridor for multi-scale coordination.

Data Requirements. MADT requires substantial offline trajectory data for training-approximately 720,000 decision points in our experiments. In settings where such data is unavailable, the initial data collection phase using heuristic policies may yield suboptimal training data. This could be addressed through curriculum learning (starting with simple networks and scaling), data augmentation (perturbing traffic flows), or online fine-tuning strategies similar to Online Decision Transformer [Zheng et al., 2022].

Distribution Shift. Like other offline RL methods, MADT may struggle when deployed in traffic conditions significantly different from the training distribution. If traffic patterns change dramatically due to new developments, special events, or unexpected incidents, the model may produce suboptimal or unsafe actions. Incorporating uncertainty estimation (e.g., ensemble methods or Bayesian approaches) and conservative policy learning could improve robustness. Runtime monitoring that detects distribution shift and falls back to safe baseline policies would be essential for deployment.

Real-world Deployment. Our evaluation uses traffic simulators (CityFlow), which may not fully capture real-world complexities such as pedestrians, cyclists, unexpected lane blockages, sensor failures, and driver behavior variations. Sim-to-real transfer remains an open challenge for all learning-based traffic control methods. Careful validation on real intersections with extensive safety testing, gradual rollout with monitoring, and human override capabilities would be necessary before practical deployment.

Multi-objective Optimization. Traffic signal control involves multiple competing objectives: minimizing travel time, ensuring fairness across approaches, accommodating emergency vehicles [Su et al., 2023, Su, 2026], and providing pedestrian crossing time. Our current formulation uses a single reward (waiting time), which may not capture all stakeholder priorities. Extending MADT to multi-objective or constrained optimization settings is an important direction.

### 6.4 Future Directions

Several promising directions emerge from this work:

1. Hierarchical control: Develop multi-scale architectures that coordinate at corridor, district, and network levels, enabling scalability to hundreds of intersections.
2. Online adaptation: Extend the offline-to-online paradigm [Zheng et al., 2022] to enable continuous adaptation from deployment experience while maintaining safety constraints.
3. Transfer learning: Pre-train on diverse networks to create foundation models for traffic signal control that can be fine-tuned for specific deployments with limited data.
4. Multi-modal integration: Incorporate data from connected vehicles, transit systems, and pedestrian sensors for richer state representations.
5. Safety guarantees: Develop methods that provide formal guarantees on safety-critical properties such as minimum green times and maximum waiting bounds.

## 7 Conclusion

We introduced MADT (Multi-Agent Decision Transformer), a novel approach to traffic signal control that reformulates multi-agent coordination as a conditional sequence modeling problem. By combining the Decision Transformer paradigm with graph attention networks, MADT captures both the temporal dynamics of traffic flow and the spatial structure of road networks in a unified architecture.

Our approach addresses key challenges in multi-agent traffic control: information sharing through graph-structured attention that respects road network topology, network-level optimization through return-to-go conditioning, and efficient inference through parallel action generation. The resulting model inherits the training stability of supervised learning while maintaining the goal-directed behavior of reinforcement learning.

Comprehensive experiments on four evaluation environments-including synthetic grid networks and real-world scenarios from Atlanta, GA and Boston, MA-demonstrate that MADT achieves state-of-the-art performance with substantial and statistically significant improvements:

- Average travel time: $5.3-5.9 \%$ reduction compared to CoLight ( $p<0.01$, Cohen's $d>2.0$ )
- Network throughput: 5.5-6.2\% increase in vehicles processed per hour
- Coordination quality: 50\% improvement in inter-intersection coordination index
- High-demand performance: 8.1\% improvement under congested conditions where coordination matters most

Ablation studies reveal the complementary contributions of our architectural innovations: graph attention provides 8.4\% improvement by enabling spatial coordination, return-to-go conditioning contributes $5.2 \%$ by enabling goal-directed optimization, and their combination achieves super-additive benefits ( $13.4 \%$ combined improvement).

Key findings from our analysis include:

1. Spatial structure matters: Incorporating road network topology through graph attention significantly outperforms methods that treat agents symmetrically, confirming that traffic coordination should respect spatial relationships.
2. Benefits under congestion: MADT shows larger improvements under congested conditions (8.1\% at high demand) compared to low demand (4.5\%), demonstrating that the approach is most valuable when coordination is most critical.
3. Offline learning effectiveness: Training on offline data collected from a simple MaxPressure policy produces policies that significantly outperform the data collection policy, showing that the sequence modeling formulation can effectively extract and generalize from suboptimal demonstrations.
4. Interpretable behaviors: Analysis reveals that MADT learns classical traffic engineering patterns-green wave formation, spillback prevention, and demand-responsive timing-without explicit programming, suggesting that the approach discovers meaningful coordination strategies from data.

Our work demonstrates that the Decision Transformer paradigm can be effectively extended to multi-agent settings with spatial structure, opening new research directions at the intersection of sequence modeling and multi-agent reinforcement learning. We hope that MADT will contribute to both the machine learning community's understanding of multi-agent sequence modeling and the transportation community's pursuit of more efficient, adaptive traffic management systems.

## Broader Impact

This research aims to improve urban traffic efficiency, potentially reducing congestion-related emissions and travel times, thereby improving quality of life in urban areas. We acknowledge that automated traffic control systems should be deployed with appropriate human oversight and fail-safe mechanisms. Our approach is trained on simulated data and would require careful validation, including safety audits and gradual deployment, before real-world use.

## References

David Schrank, Bill Eisele, and Tim Lomax. 2021 urban mobility report. Technical report, Texas A\&M Transportation Institute, 2021.
Hua Wei, Guanjie Zheng, Huaxiu Yao, and Zhenhui Li. Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 2496-2505, 2018.
Hua Wei, Chacha Chen, Guanjie Zheng, Kan Wu, Vikash Gayah, Kai Xu, and Zhenhui Li. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 1290-1298, 2019a. doi:10.1145/3292500.3330949
Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yamin Zhu, Kai Xu, and Zhenhui Li. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 1913-1922, 2019b. doi:10.1145/3357384.3357902.
Haoran Su, Yaofeng D. Zhong, Joseph Y.J. Chow, Biswadip Dey, and Li Jin. Emvlight: A multi-agent reinforcement learning framework for an emergency vehicle priority traffic signal system. Transportation Research Part C: Emerging Technologies, 146:103955, 2023. doi:10.1016/j.trc.2022.103955
Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Misha Laskin, Pieter Abbeel, Aravind Srinivas, and Igor Mordatch. Decision transformer: Reinforcement learning via sequence modeling. In Advances in Neural Information Processing Systems, volume 34, pages 15084-15097, 2021.
Xingshuai Huang, Di Wu, and Benoit Boulet. Traffic signal control using lightweight transformers: An offline-to-online rl approach. arXiv preprint arXiv:2312.07795, 2023.
Pravin Varaiya. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36:177-195, 2013. doi:10.1016/j.trc.2013.08.014.
Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, Jie Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Li. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 1963-1972, 2019. doi:10.1145/3357384.3357900
Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, pages 3414-3421, 2020. doi:10.1609/aaai.v34i04.5744
Afshin Oroojlooy, Mohammadreza Nazari, Davood Hajinezhad, and Jorge Silva. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. In Advances in Neural Information Processing Systems, volume 33, pages 4079-4090, 2020.
Liang Zhang, Qiang Wu, Jun Shen, Linyuan Lü, Bo Du, and Jianqing Wu. Expression might be enough: Representing pressure and demand for reinforcement learning based traffic signal control. In International Conference on Machine Learning, pages 26645-26654. PMLR, 2022.
Haoran Su. Hierarchical gnn-based multi-agent learning for dynamic queue-jump lane and emergency vehicle corridor formation. arXiv preprint arXiv:2601.04177, 2026. Submitted to IEEE TITS.
Michael Janner, Qiyang Li, and Sergey Levine. Offline reinforcement learning as one big sequence modeling problem. In Advances in Neural Information Processing Systems, volume 34, pages 1273-1286, 2021.
Qinqing Zheng, Amy Zhang, and Aditya Grover. Online decision transformer. In International Conference on Machine Learning, pages 27042-27059. PMLR, 2022.

Yevgen Chebotar, Quan Vuong, Alex Irpan, Karol Hausman, Fei Xia, Yao Lu, Aviral Kumar, Tianhe Yu, Alexander Herzog, Karl Pertsch, Keerthana Gopalakrishnan, Julian Ibarz, Ofir Nachum, Sumedh Sontakke, Grecia Salber, Konstantinos Bousmalis, Chelsea Finn, and Sergey Levine. Q-transformer: Scalable offline reinforcement learning via autoregressive q-functions. In Conference on Robot Learning, 2023.

Scott Reed, Konrad Zolna, Emilio Parisotto, Sergio Gómez Colmenarejo, Alexander Novikov, Gabriel Barth-Maron, Mai Giménez, Yury Sulsky, Jackie Kay, Jost Tobias Springenberg, Tom Eccles, Jake Bruce, Ali Razavi, Ashley Edwards, Nicolas Heess, Yutian Chen, Raia Hadsell, Oriol Vinyals, Mahyar Bordbar, and Nando de Freitas. A generalist agent. Transactions on Machine Learning Research, 2022.

Di Wu and Benoit Boulet. Transformerlight: A novel sequence modeling based traffic signal control. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 2023.

Haoyuan Jiang, Ziyue Zhang, Jiaming Xu, Weiqi Chen, Hangyu Liu, and Cheng Xu. X-light: Cross-city traffic signal control using transformer on transformer as meta multi-agent reinforcement learner. In Proceedings of the 33rd International Joint Conference on Artificial Intelligence, pages 89-97, 2024.

Rohit Bokade and Xiaoning Jin. Offlight: An offline multi-agent reinforcement learning framework for traffic signal control. arXiv preprint arXiv:2411.06601, 2024.

Muning Wen, Jakub Grudzien Kuba, Runji Lin, Weinan Zhang, Ying Wen, Jun Wang, and Yaodong Yang. Multi-agent reinforcement learning is a sequence modeling problem. In Advances in Neural Information Processing Systems, 2022.

Pablo Hernandez-Leal, Bilal Kartal, and Matthew E Taylor. A survey and critique of multiagent deep reinforcement learning. Autonomous Agents and Multi-Agent Systems, 33(6):750-797, 2019.

Ryan Lowe, Yi Wu, Aviv Tamar, Jean Harb, Pieter Abbeel, and Igor Mordatch. Multi-agent actor-critic for mixed cooperative-competitive environments. In Advances in Neural Information Processing Systems, volume 30, 2017.

Chao Yu, Akash Velu, Eugene Vinitsky, Jiaxuan Gao, Yu Wang, Alexandre Bayen, and Yi Wu. The surprising effectiveness of ppo in cooperative multi-agent games. In Advances in Neural Information Processing Systems, 2022.

Tabish Rashid, Mikayel Samvelyan, Christian Schroeder, Gregory Farquhar, Jakob Foerster, and Shimon Whiteson. QMIX: Monotonic value function factorisation for deep multi-agent reinforcement learning. In International Conference on Machine Learning, pages 4295-4304. PMLR, 2018.

Jiechuan Jiang and Zongqing Lu. Learning attentional communication for multi-agent cooperation. In Advances in Neural Information Processing Systems, volume 31, 2018.

Abhishek Das, Théophile Gervet, Joshua Romoff, Dhruv Batra, Devi Parikh, Mike Rabbat, and Joelle Pineau. Tarmac: Targeted multi-agent communication. In International Conference on Machine Learning, pages 1538-1546. PMLR, 2019.

Petar Veličković, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Liò, and Yoshua Bengio. Graph attention networks. In International Conference on Learning Representations, 2018.

Huichu Zhang, Siyuan Feng, Chang Liu, Yaoyao Ding, Yichen Zhu, Zihan Zhou, Weinan Zhang, Yong Yu, Haiming Jin, and Zhenhui Li. Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In The World Wide Web Conference, pages 3620-3624, 2019. doi:10.1145/3308558.3314139.

## A Implementation Details

## A. 1 Model Architecture

- Hidden dimension: 128
- Number of attention heads: 4
- Number of encoder layers: 3
- Number of graph attention layers: 2
- Dropout: 0.1
- Context length: 20

## A. 2 Training Details

- Optimizer: AdamW with $\beta_{1}=0.9, \beta_{2}=0.999$
- Weight decay: $10^{-4}$
- Learning rate: $10^{-4}$ with cosine decay
- Warmup steps: 1000
- Batch size: 64
- Training epochs: 100
- Gradient clipping: 1.0
- Random seeds: 0, 1, 2, 3, 4 (all experiments use these 5 seeds)

## A. 3 Environment Details

Traffic flow rate: 300 vehicles/hour/lane. Episode length: 3600 seconds. Action interval: 5 seconds. Yellow time: 3 seconds.

## B Attention Weight Visualization

Figure 6 visualizes the learned graph attention weights on the Grid $4 \times 4$ network for a representative timestep during evaluation. The heatmap shows attention weights $\alpha_{i j}$ from source intersection $j$ (columns) to target intersection $i$ (rows).

Key observations:

- Attention weights are concentrated along the diagonal and immediate off-diagonals, corresponding to selfattention and direct neighbors in the grid.
- Weights decay with graph distance, confirming that the model prioritizes local coordination.
- Slightly asymmetric patterns emerge, with higher attention to downstream intersections (relative to dominant traffic flow direction).

Table 13: Summary statistics of learned graph attention weights on Grid $4 \times 4$ ( 16 intersections). Attention weights normalized to sum to 1 for each target intersection.
| Relationship | Mean Attention | Std Dev |
| :--- | :--- | :--- |
| Self-attention (same intersection) | 0.42 | 0.08 |
| Direct neighbors (1-hop) | 0.38 | 0.12 |
| 2-hop neighbors | 0.15 | 0.06 |
| 3+ hop neighbors | 0.05 | 0.03 |
| Downstream neighbors | 0.22 | 0.09 |
| Upstream neighbors | 0.18 | 0.07 |


The attention weight distribution (Table 13) confirms that MADT learns to prioritize local coordination. Self-attention and direct neighbors together account for 80\% of total attention, with distant intersections receiving minimal weight. The asymmetry between downstream (0.22) and upstream (0.18) neighbors indicates the model's learned strategy for spillback prevention-monitoring downstream queue states more carefully to avoid sending vehicles into congested areas.

## C Additional Results

## C. 1 Waiting Time Results

## D Proof of Permutation Equivariance

We provide a formal proof of the permutation equivariance property claimed in Section 4.6.

![](https://cdn.mathpix.com/cropped/cf9784f5-810e-4344-8b59-f2085e96a71c-26.jpg?height=690&width=1624&top_left_y=251&top_left_x=249)
Figure 6: Learned attention weights visualization. (a) Graph Attention: EMV-aware spatial attention on a $3 \times 3$ grid network. Higher weights (darker colors) appear along the EMV route $(0 \rightarrow 1 \rightarrow 4 \rightarrow 5 \rightarrow 8)$, demonstrating that the model learns to coordinate intersections on the emergency vehicle path. (b) Temporal Attention: Causal attention over 15 timesteps. The lower-triangular structure enforces that each timestep can only attend to past observations. Recent timesteps receive higher attention weights, enabling the model to react quickly to changing traffic conditions while maintaining temporal context.

Table 14: Average Waiting Time (seconds, ↓ is better). Mean ± std over 5 seeds.
| Method | Grid $3 \times 3$ | Grid $4 \times 4$ | Atlanta | Boston |
| :--- | :--- | :--- | :--- | :--- |
| FixedTime | $185.4 \pm 5.2$ | $215.7 \pm 6.8$ | 248.3 ± 7.9 | 221.6 ± 6.4 |
| MaxPressure | $142.3 \pm 3.8$ | 168.9 ± 4.6 | $198.2 \pm 5.4$ | $178.4 \pm 4.9$ |
| FRAP | $132.4 \pm 4.2$ | $156.8 \pm 5.4$ | $186.4 \pm 6.3$ | $166.5 \pm 5.7$ |
| MPLight | 126.8 ± 3.9 | $150.2 \pm 5.0$ | $179.8 \pm 5.9$ | 160.2 ± 5.3 |
| AttendLight | $123.4 \pm 3.6$ | $146.5 \pm 4.7$ | $175.2 \pm 5.6$ | $156.8 \pm 5.0$ |
| MAPPO | 128.6 ± 4.1 | 152.4 ± 5.2 | 182.5 ± 6.1 | $162.8 \pm 5.5$ |
| CoLight | $118.2 \pm 3.2$ | $142.1 \pm 4.1$ | $168.4 \pm 5.2$ | 152.6 ± 4.6 |
| MAT | 121.5 ± 3.5 | 145.8 ± 4.4 | $172.3 \pm 5.5$ | 156.2 ± 4.8 |
| MADT | $105.3 \pm 2.8$ | $\mathbf{1 2 8 . 7} \pm \mathbf{3 . 5}$ | 152.1 ± 4.3 | $\mathbf{1 3 8 . 9} \pm \mathbf{3 . 9}$ |


Proof. Let $\sigma \in S_{N}$ be a permutation of $N$ agents, and let A denote the adjacency matrix (distinct from actions $a$ ). We show that MADT is equivariant to simultaneous permutation of agents in observations, actions, and graph structure.

Step 1: Graph Attention is Equivariant. For graph attention layer with adjacency A:

$$
\operatorname{GraphAttn}\left(\sigma \cdot H, \sigma \mathbf{A} \sigma^{T}\right)=\sigma \cdot \operatorname{Graph} \operatorname{Attn}(H, \mathbf{A})
$$

This follows from the definition of graph attention where attention weights depend only on pairwise similarities, which are preserved under consistent permutation.
Step 2: Shared Action Head is Equivariant. Since the same parameters are applied to all agents:

$$
\operatorname{ActionHead}(\sigma \cdot Z)=\sigma \cdot \operatorname{ActionHead}(Z)
$$

Step 3: Agent Embeddings. The agent embeddings $e_{i}$ are permuted consistently with observations, maintaining equivariance.

Combining these steps, the full model satisfies:

$$
\operatorname{MADT}\left(\sigma \cdot O, \sigma \cdot a, R, \sigma \mathbf{A} \sigma^{T}\right)=\sigma \cdot \operatorname{MADT}(O, a, R, \mathbf{A})
$$ $\square$

