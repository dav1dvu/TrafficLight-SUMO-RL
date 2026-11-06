Highlights

## Toward Dependency Dynamics in Multi-Agent Reinforcement Learning for Traffic Signal Control

Yuli Zhang,Shangbo Wang*,Dongyao Jia ${ }^{*}$,Pengfei Fan,Ruiyuan Jiang,Hankang Gu,Andy H.F. Chow

- Analyze spill-back effects impacting MARL dependency dynamics at intersections.
- Prove optimal Q-values can be achieved without scalability challenges in no-spill-back cases.
- Propose DQN-DPUS, blending centralized and distributed learning for robust MARL.
- Validate DQN-DPUS on SUMO, showing superior performance with increased congestion.

# Toward Dependency Dynamics in Multi-Agent Reinforcement Learning for Traffic Signal Control 

Yuli Zhang ${ }^{a}$, Shangbo Wang ${ }^{*} b$, Dongyao Jia ${ }^{*} a$, Pengfei Fan ${ }^{a}$, Ruiyuan Jiang ${ }^{a}$, Hankang Gu ${ }^{a}$ and Andy H.F. Chow ${ }^{c}$<br>${ }^{a}$ School of Advanced Technology, Xi'an Jiaotong-Liverpool University, Suzhou, 215123, China<br>${ }^{b}$ Department of Systems Engineering, University of Sussex, Brighton, BN1 9RH, UK<br>${ }^{c}$ Department of Engineering and Design, City University of Hong Kong, Hong Kong, SAR, China

## ARTICLE INFO

Keywords:
Spill-back
Deep Q-Network
Optimization
Traffic Signal Control
Sumo


#### Abstract

Abstract- Reinforcement learning (RL) emerges as a promising data-driven approach for adaptive traffic signal control (ATSC) in complex urban traffic networks, with deep neural networks substantially augmenting its learning capabilities. However, centralized RL becomes impractical for ATSC involving multiple agents due to the exceedingly high dimensionality of the joint action space. Multi-agent RL (MARL) mitigates this scalability issue by decentralizing control to local RL agents. Nevertheless, this decentralized method introduces new challenges: the environment becomes partially observable from the perspective of each local agent due to constrained interagent communication. Both centralized RL and MARL exhibit distinct strengths and weaknesses, particularly under heavy intersectional traffic conditions. In this paper, we justify that MARL can achieve the optimal global Q-value by separating into multiple IRL (Independent Reinforcement Learning) processes when no spill-back congestion occurs (no agent dependency) among agents (intersections). In the presence of spill-back congestion (with agent dependency), the maximum global Q-value can be achieved by using centralized RL. Building upon the conclusions, we propose a novel Dynamic Parameter Update Strategy for Deep Q-Network (DQN-DPUS), which updates the weights and bias based on the dependency dynamics among agents, i.e. updating only the diagonal sub-matrices for the scenario without spill-back congestion. We validate the DQN-DPUS in a simple network with two intersections under varying traffic, and show that the proposed strategy can speed up the convergence rate without sacrificing optimal exploration. The results corroborate our theoretical findings, demonstrating the efficacy of DQN-DPUS in optimizing traffic signal control. We applied the proposed method to a dual-intersection, and the results indicate that our approach performs effectively under various traffic conditions. These findings confirm the robustness and adaptability of DQN-DPUS in diverse traffic densities, ensuring improved traffic flow and reduced congestion.


## 1. Introduction

Traffic congestion has emerged as a perplexing issue in urban areas, primarily stemming from the challenge of efficiently utilizing the limited road infrastructure. Traffic signal control can effectively mitigate congestion by optimizing the traffic signal timing parameters at signalized intersections without major changes to the existing infrastructure. Current deployed traffic light control systems often rely on fixed schedules that fail to account for realtime traffic conditions or only do so minimally. In contrast, adaptive traffic signal control (ATSC) at intersections is crucial in optimizing road resource utilization and alleviating traffic congestion by dynamically regulating traffic flow [1]. Many classical ATSC systems have been created and extensively implemented worldwide. Existing Traffic Signal Control (TSC) methods can be broadly classified into classical Adaptive ATSC systems and RL-based ATSC systems. Classical ATSC systems, such as the Split Cycle Offset Optimization Technique (SCOOT) [2], Chiu's distributed adaptive control system [3], Zhang's fuzzy logic controller (FLC) [4], Webster's method [5][6], and MaxBand [7], compute optimal signal plans based on various traffic parameters like demand and saturation rate. While classical ATSC systems are widely used due to their responsiveness to real-time traffic, they are often complex, nonlinear, and stochastic, which makes it challenging to find optimal signal settings. To address these computational challenges,

[^0]reinforcement learning (RL) techniques have been widely applied to ATSC. For instance, Prashanth and Bhatnagar (2009) [8] introduced RL with function approximation for ATSC, which reduced computational overhead. Similarly, Cai et al. (2009) applied approximate dynamic programming (ADP) and RL to further enhance signal control [9]. RL-based approaches for ATSC have shown significant advantages, such as high computational efficiency, the ability to adapt to changing traffic patterns in real time, and scalability to various traffic conditions [10]. However, despite these improvements, RL-based ATSC still faces limitations, such as relying solely on vehicles in the current phase, which constrains the optimal use of resources across entire intersections [11].

Recently, deep reinforcement learning (DRL) has made significant advancements by leveraging deep neural networks. Techniques such as Deep Q-Networks (DQN) [12], Advantage Actor-Critic (A2C) [13], and Deep Deterministic Policy Gradient (DDPG) [14] have improved RL's ability to approximate value functions for ATSC. Furthermore, multi-agent RL (MARL) has demonstrated considerable potential in managing complex environments by improving coordination and scalability in large-scale traffic networks, allowing for more effective decision-making through extensive training and real-time feedback.

In MARL, the state observations and rewards for multiple intersections are interdependent, as they are influenced by the actions taken by other intersections, and all intersections share a common optimization goal; Existing MARL technique can be generally classified into three categories: fully centralized learning [15][16], fully decentralized learning and hybrid centralized learning and decentralized execution [17][18]. One of the key challenges encountered by most existing MARL algorithms is their tendency to introduce issues such as non-stationarity, scalability limitations, and communication overhead. These challenges stem from the concurrent learning of multiple agents, the increasing number of agents, and the communication demands within MARL systems [19].

To alleviate the aforementioned challenges of MARL, some researchers have applied techniques such as centralized training with decentralized execution (CTDE) and attention-based communication mechanisms to address nonstationarity and scalability issues [20][21]. Non-stationarity in MARL is primarily caused by the concurrent learning of agents, which indirectly leads to inter-agent dependencies. In multi-agent systems, such dependencies can vary over time, creating dynamic dependency. For example, in cooperative navigation tasks, the behavior of one agent can dynamically influence the optimal strategies of others. This raises an important question: how can such dynamic dependencies be leveraged to mitigate non-stationarity in MARL?

In this paper, we aim to address the proposed question by investigating how to leverage dynamic dependencies in multi-agent systems to improve traffic signal control (TSC). In cases of low traffic density, the optimal approach involves decentralized, independent control at each intersection. Conversely, in regions with high traffic density, cooperation among signals in that specific area becomes imperative for optimizing overall traffic flow [22]. Fig. 1 illustrates the challenge of achieving a balance that allows the entire system to benefit from both the scalability of MARL and the optimality of fully centralized RL techniques simultaneously. In this paper, we aim to investigate how to utilize the dynamics of dependency (spill-back) among agents (intersections) to mitigate the challenges of the non-scalability, non-stationarity and communication overhead in MARL based TSC. We justify that MARL can achieve the optimal global Q-value by separating into multiple IRL (Independent Reinforcement Learning) processes when no spill-back effect occurs (no dependency) among intersections (agents). Based on this conclusion, we propose a novel Dynamic Parameter Update Strategy (DPUS), which dynamically updates the network parameters based on the dependency dynamics among agents. More specifically, the main contributions of this paper are listed as follows:

1) We show that the dependency dynamics in MARL based TSC is caused by the time-varying spill-back effect occurred between adjacent intersections, and provide an analysis about the impact of spill-back effect on the MARL learning process.
2) Through theoretical proofs, we demonstrate that in the absence of spill-back during whole time horizon, IRL can achieve the same performance as fully centralized learning. This finding gives the sufficient condition for IRL achieving the optimal Q-value without introducing the non-stationarity, scalability challenges.
3) We propose a dynamic parameter update strategy for Deep Q-Network (DQN-DPUS), which updates the weights and bias based on the dependency dynamics among agents, i.e. updating only the diagonal sub-matrices for the scenario without spill-back effect. Additionally, DQN-DPUS combines the advantages of centralized learning methods and fully distributed algorithms, leveraging the strengths of both approaches to achieve efficient and robust learning in multi-agent environments.
4) We validate the DQN-DPUS algorithm on the SUMO simulation platform for the scenario with two traffic intersections and varying input vehicle densities. The experimental results demonstrate that as the level of congestion in the road network increases, DQN-DPUS outperforms the baselines.

![](https://cdn.mathpix.com/cropped/709256af-cfbe-40ac-acc3-3d4f922a5bdd-04.jpg?height=764&width=1150&top_left_y=178&top_left_x=369)
Figure 1: Illustration of two scenarios for traffic management: with and without spill-back. In the spill-back scenario, centralized learning is preferred, while distributed learning is more effective in the no-spill-back scenario. Centralized learning coordinates actions among agents to manage congestion, whereas distributed learning allows agents to act independently, improving efficiency without congestion. The choice of algorithm is crucial in different traffic conditions.

The rest of the paper is arranged as follows: Section 2 discusses the related work. Section 3 introduces the MDP and MAMDP. Section 4 introduces dependency dynamics in MARL-based TSC. Section 5 explains our DPUS-DQN algorithm. Section 6 describes the experiment settings. Section 7 discusses the results and section 8 concludes this paper.

## 2. Related Works

In this section, we conduct a literature review of existing MARL based ATSC, which are generally classified into centralized RL and decentralized RL.

### 2.1. Centralized RL

Centralized RL methods involved evaluating the returns of actions for all agents to derive the optimal joint strategy across all traffic intersections. However, in large-scale traffic networks, these methods suffered from the curse of dimensionality due to the exponential growth of the action space as the number of intersections increased. To address this issue, Van der Pol and Oliehoek [23] proposed decomposing the global Q-function into a linear combination of local subproblems. To ensure that individual agents considered the learning processes of other agents, Tan et al. [24] modeled the joint Q-function as a weighted sum of local Q-functions, minimizing deviations from the global return. Furthermore, Zhu et al. [25] introduced a joint tree within a probabilistic graph model to facilitate the computation of joint action probabilistic reasoning. Joint action learning was a critical area in multi-agent reinforcement learning (MARL), particularly in methods based on centralized training and decentralized execution [26][27]. However, the scalability issue became evident with the growth of the number of agents involved [28].

Efforts to scale up the number of agents included the approach by Wang et al. [29], who introduced a cooperative double Q-learning method for the ATSC problem. The method utilized mean-field approximation [30] to model interactions among agents, where the joint actions of other agents were averaged into a scalar using mean-field theory, thereby reducing the dimensionality of the agents' action space in large-scale environments. Compared to centralized RL methods, decentralized RL was more widely used in ATSC.

### 2.2. Decentralized RL

In the field of decentralized RL learning for traffic signal control, each agent autonomously managed a specific intersection, typically with only partial observation of the entire environment. Collaboration among these agents mainly occurred through the exchange of observations and policies [31]. Research efforts were directed towards developing methods that derived comprehensive global state features from local information exchanges and interactions among intersections. For example, the MA2C algorithm [32] extended the independent A2C algorithm to multi-agent scenarios by incorporating state information and strategies from neighboring agents. Similarly, Wei et al. [33] integrated the max-pressure approach [34] into multi-agent RL to achieve a more intuitive representation of state and reward functions.

Despite these advancements, decentralized RL methods often faced challenges related to coordination and scalability, especially in complex traffic scenarios where optimal strategies for intersections could vary significantly. To address these issues, Chen et al. [35] proposed specifying individual rewards for each intersection to capture the coordination demands between neighboring intersections. Zhang et al. [36] introduced a neighborhood cooperative Markov game framework, defining the goal of each intersection as the average accumulated return within its neighborhood and independently learning cooperative strategies based on the 'lenient' principle. Wang et al. [37] presented a decentralized framework based on A2C, where global control was assigned to each local RL agent. In this setup, global information was constructed by concatenating observations (state and reward information) from neighboring intersections, allowing agents to consider local interactions while making decisions.

Ma and Wu [38] extended MA2C with a hierarchical approach by dividing the traffic network into regions, each managed by a high-level agent, while low-level agents controlled the traffic lights within those regions. However, these methods had limitations in dynamic traffic environments. The varying distribution of vehicles at different intersections affected the performance of these approaches, as they did not adapt quickly to changing traffic conditions [39]. Additionally, mechanisms such as attention models used to estimate the correlation between intersections may not have been sufficiently sensitive to fluctuations in traffic patterns [40].

Existing approaches often struggled to effectively balance coordination and scalability in dynamic traffic networks. The main limitations are insufficient adaptability to dynamic traffic distributions and the overhead associated with communication and computation when coordinating multiple agents. These challenges led to suboptimal performance, especially under rapidly changing traffic conditions.

## 3. PRELIMINARIES

To enhance the readability, we firstly review the fundamentals of single-agent and multi-agent RL.

### 3.1. Single-Agent Markov Decision Process

A Markov Decision Process (MDP) is the foundational framework for illustrating reinforcement learning (RL) in a single-agent setting. It is formally defined as a 5-tuple $\langle\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma\rangle$. Here, $\mathcal{S}$ represents the state space, and $\mathcal{A}$ denotes the action space. The transition function $\mathcal{P}: \mathcal{S} \times \mathcal{A} \times S \rightarrow[0,1]$ maps a state-action pair to a new state, reflecting the environment's dynamics. The reward function $\mathcal{R}: \mathcal{S} \times \mathcal{A} \rightarrow \mathbb{R}$ provides feedback to the agent based on its actions. The discount factor $\gamma \in[0,1]$ discounts future rewards to account for the uncertainty in long-term predictions.

Formally, the objective of reinforcement learning in an MDP is to find a policy $\pi: S \rightarrow \Delta(\mathcal{A})$ that maximizes the expected discounted return. This is quantified by the state-value function:

$$
V^{\pi}(s)=\mathbb{E}^{\pi}\left[\sum_{k=0}^{\infty} \gamma^{k} \mathcal{R}\left(s^{(t)}, \pi\left(s^{(t)}\right) \mid s_{0}=s\right)\right]
$$

where $\pi$ maps states to a probability distribution over actions. The action-value function, which provides the expected return for taking an action $a$ in state $s$ under policy $\pi$, is given by:

$$
Q^{\pi}(s, a)=\mathbb{E}^{\pi}\left[\mathcal{R}\left(s^{(t)}, a^{(t)}\right)+\gamma V^{\pi}\left(s^{(t+1)}\right) \mid s^{(t)}, a^{(t)}\right]
$$

The optimal policy $\pi^{*}$ maximizes the state-value function for all states, leading to the optimal state-value function $V^{*}(s)$. Similarly, the optimal action-value function $Q^{*}(s, a)$ is obtained by following the optimal policy $\pi^{*}$. The

Table 1
Definitions of the Traffic Network Components
| Notation | Definition |
| :--- | :--- |
| $\mathcal{N}$ | Set of intersections |
| $\mathcal{N}_{i}$ | Set of intersection $i$ 's neighbors |
| $\mathcal{E}$ | Edges between adjacent intersections |
| $L_{i}$ | Incoming lanes of $i$ |
| wait ${ }_{l}$ | Number of waiting vehicles along incoming lane $l$ |
| phase ${ }_{i}$ | Phase of intersection $i$ |
| $r_{i}$ | Individual reward of intersection $i$ |
| $o_{i}$ | Observation of agent $i$ |


Bellman equations for the optimal state-value and action-value functions are given by:

$$
\begin{aligned}
& V^{*}(s)=\max _{a} \mathbb{E}\left[\mathcal{R}\left(s^{(t)}, a^{(t)}\right)+\gamma V^{*}\left(s^{(t+1)}\right) \mid s^{(t)}, a^{(t)}\right] \\
& Q^{*}(s, a)=\mathbb{E}\left[\mathcal{R}\left(s^{(t)}, a^{(t)}\right)+\gamma \max _{a^{(t+1)}} Q^{*}\left(s^{(t+1)}, a^{(t+1)}\right) \mid s^{(t)}, a^{(t)}\right]
\end{aligned}
$$

### 3.2. Multi-Agent Markov Decision Process

The standard multi-agent reinforcement learning (RL) model is formally defined as a 7-tuple $\langle\mathcal{N}, \mathcal{S}, \mathcal{O}, \mathcal{A}, P, R, \gamma\rangle$. Here, $\mathcal{N}$ represents the set of agents, with $|\mathcal{N}|$ indicating the number of agents. The state space is denoted by $\mathcal{S}$. Each agent $i$ in $\mathcal{N}$ can only observe a portion of the state $s \in S$, represented by the observation $o_{i}$. The joint observation space is $\mathcal{O}=\left\langle\mathcal{O}_{1}, \ldots, \mathcal{O}_{|\mathcal{N}|}\right\rangle$. Similarly, $\mathcal{A}_{i}$ represents the action space of agent $i$, and the joint action space is denoted as $\mathcal{A}=\left\langle\mathcal{A}_{1}, \ldots, \mathcal{A}_{|\mathcal{N}|}\right\rangle$. The transition function $P: \mathcal{S} \times \mathcal{A} \times S \rightarrow[0,1]$ maps a state-action pair to a new state, reflecting the environment changes caused by agent actions. The reward function $\mathcal{R}_{i}: S \times \mathcal{A} \rightarrow \mathbb{R}$ maps a state-action pair to a real value, representing the feedback received by agent $i$ due to the joint actions of all agents.

Formally, the objective of multi-agent reinforcement learning (MARL) in an MDP is to find a joint policy $\pi=\left\langle\pi_{i}, \ldots, \pi_{|\mathcal{N}|}\right\rangle$ such that each agent $i$ can maximize its expected discounted return. This is quantified by the state-value function:

$$
V_{i}^{\pi}(s)=\mathbb{E}^{\pi}\left[\sum_{k=0}^{\infty} \gamma^{k} \mathcal{R}_{i}\left(s^{(t)}, \pi\left(s^{(t)}\right) \mid s_{0}=s^{(t+1)}\right)\right]
$$

where $\pi_{i}: O_{i} \rightarrow \Delta\left(A_{i}\right)$ is the individual policy of agent $i$, mapping the observation space to a probability distribution over the action space. The action-value function is given by:

$$
Q_{i}^{\pi}(s, a)=\mathbb{E}^{\pi}\left[\mathcal{R}_{i}\left(s^{(t)}\right)+\gamma V_{i}^{\pi}\left(s^{(t+1)}\right) \mid s^{(t)}\right]
$$

A Markov game becomes a cooperative game when the learning goals of the agents are positively correlated, meaning $\forall i \neq j \in \mathcal{N}, V_{i}^{\pi}(s) \propto V_{j}^{\pi}(s)$. The objective of a cooperative Markov game is typically defined as the average expected discounted return of the team of agents.

Similarly, a networked Markov game (NMG) is a Markov game that includes the adjacency relationships among agents. It is formally defined as a 7-tuple $\langle\mathcal{G}(\mathcal{N}, \mathcal{E}), \mathcal{S}, \mathcal{O}, \mathcal{A}, P, R, \gamma\rangle$, where $(i, j) \in \mathcal{E}$ indicates that agents $i$ and $j$ are adjacent, meaning there is information sharing between them. Apart from $\mathcal{N}$ being replaced by the graph $\mathcal{G}(\mathcal{N}, \mathcal{E})$, the other elements in the tuple are defined in the same way as in a Markov game.

## 4. Dependency Dynamics for MARL based TSC

In this section, we start by proposing the concept of dependency dynamics for a networked Multi-Agent Markov Decision Process (MAMDP), followed by elaborating the mechanisms to utilize the dependency dynamics to mitigate the challenges of non-stationarity, scalability, and coordination complexity. Then, we show that in MARL-based TSC, the dynamic spill-back effect can be modeled as dependency dynamics and provide an analysis about the impact of the spill-back effect on the MARL learning process.

![](https://cdn.mathpix.com/cropped/709256af-cfbe-40ac-acc3-3d4f922a5bdd-07.jpg?height=817&width=1632&top_left_y=231&top_left_x=129)
Figure 2: Spill-back process in ATSC.

### 4.1. Dependency Dynamics in a Networked MAMDP

In dynamic environments like traffic networks, the dependencies among agents are not static but evolve over time based on factors such as traffic density, congestion levels, and agents' actions. To effectively model and address these changing dependencies, we introduce the concept of dependency dynamics.
Definition 1 (Traffic Network). A traffic network can be defined as a graph $G(\mathcal{N}, \mathcal{E})$, where $i, j \in \mathcal{N}$ and $i j \in \mathcal{E}$ indicate that the two intersections $i, j \in \mathcal{N}$ are physically connected. Similarly, we denote $\mathcal{N}_{i}=\{j \in \mathcal{N} \mid(i, j) \in \mathcal{E}\}$ as the set of $i$ 's neighbors. Table 1 provides definitions of the various components of the traffic network.
Definition 2 (Dependency Dynamics). Dependency dynamics refers to the temporal evolution of dependency among agents caused by time-varying states of agents. It captures how the influence of one agent's actions on another agent's state or reward changes over time due to environmental factors and agents' policies. Dependency dynamics are characterized by time-varying functions that quantify the degree of dependency between agents. These functions can be influenced by various factors, such as the volume of traffic flow between intersections, queue lengths, and occurrences of congestion phenomena such as spill-back.

### 4.2. Spill-back Dynamics in Traffic Networks

Spill-back effect occurs when traffic congestion propagates to upstream road sections [41]. It happens when the queue at an intersection grows so long that it blocks the upstream intersection or roadway, preventing the free flow of traffic (Fig. 2). In Fig. 2, we can see that the congestion on the central lanes has caused a spill-back, blocking vehicles in the upstream sections, while the side lanes without spill-back allow vehicles to flow more freely.

Consider a multi-agent network $G(\mathcal{N}, \mathcal{E})$, where agents $i$ and $j$ are neighbors if there exists an edge $(i, j) \in \mathcal{E}$. The neighborhood of agent $i$ is denoted as $\mathcal{N}_{i}$, and the local region is defined as $\mathcal{V}_{i}=\mathcal{N}_{i} \cup\{i\}$. The distance $d(i, j)$ between two agents $i$ and $j$ is measured as the minimum number of edges connecting them. For instance, $d(i, i)=0$ and $d(i, j)=1$ for any $j \in \mathcal{N}_{i}$. In the Q-learning framework, each agent learns its policy $\pi$ and the corresponding value function $V_{w_{i}}$. The optimal action $a^{*}$ that maximizes the Q-value is determined by:

$$
a_{i}^{*}=\operatorname{argmax} Q\left(\left(p_{L_{i}}^{1}, p_{L_{i}}^{2}, \ldots, p_{L_{i}}^{n_{L_{i}}}\right), a_{i}\right)
$$

where $n_{L_{i}}$ denotes the number of cars on the incoming lane, and $p_{L_{i}}^{c}$ represents the position of the $c$-th car. Then, we can propose the following theorem:

Theorem 1: In the presence of spill-back, the congestion at one intersection can influence the state and actions of the agent at the neighboring intersection.

Proof for Theorem 1: Formally, let $p_{L_{i}}^{c}$ represent the position of the $c$-th car on the incoming lane $L_{i}$ of intersection $i$, and similarly, $p_{L_{j}}^{c}$ for intersection $j$. The observations $o_{i}$ and $o_{j}$ of agents $A_{i}$ and $A_{j}$ are defined as:

$$
o_{i}^{t}=\left(p_{L_{i}}^{1}, p_{L_{i}}^{2}, \ldots, p_{L_{i}}^{n_{L_{i}}}\right), \quad o_{j}^{t}=\left(p_{L_{j}}^{1}, p_{L_{j}}^{2}, \ldots, p_{L_{j}}^{n_{L_{j}}}\right)
$$

When spill-back occurs at intersection $i$, the effective state transition of the neighboring intersection $j$ is influenced.

$$
\boldsymbol{S} \boldsymbol{P}_{i}= \begin{cases}1 & \text { if } \exists c \in\left\{1,2, \ldots, n_{L_{i}}\right\} \text { such that } p_{L_{i}}^{c} \leq P_{\mathrm{th}} \\ 0 & \text { otherwise }\end{cases}
$$

Equivalently, it can be expressed as:

$$
\mathcal{S} \mathcal{P}_{i}=\max _{1 \leq c \leq n_{L_{i}}} \delta_{\left[p_{L_{i}}^{c} \leq P_{t h}\right]}
$$

Let $\mathcal{S P}$ denotes the spill-back state of intersection $i$ and $j$. If $\mathcal{S} \mathcal{P}_{i}=1$, the observation $o_{j}$ of agent $A_{j}$ changes due to the congestion propagated from intersection $i$ :

$$
o_{i}^{(t+1)}=T\left(o_{i}^{(t)}, a_{i}^{(t)} \mid S \mathcal{P}_{i}\right)
$$

where $T$ is the transition function that now depends on the spill-back state $\mathcal{S} \mathcal{P}_{i}$. The joint state transition considering the influence of spill-back can be expressed as:

$$
\left(p_{L_{i}}^{1^{(t+1)}}, p_{L_{i}}^{2^{(t+1)}}, \ldots, p_{L_{i}}^{n_{L_{i}}^{(t+1)}}, p_{L_{j}}^{1^{(t+1)}}, p_{L_{j}}^{2^{(t+1)}}, \ldots, p_{L_{j}}^{n_{L_{j}}^{(t+1)}}\right)=T\left(\left(p_{L_{i}}^{1^{(t)}}, p_{L_{i}}^{2^{(t)}}, \ldots, p_{L_{i}}^{n_{L_{i}}^{(t)}}, p_{L_{j}}^{1^{(t)}}, p_{L_{j}}^{2^{(t)}}, \ldots, p_{L_{j}}^{n_{L_{j}}^{(t)}}\right),\left(a_{i}^{(t)}, a_{j}^{(t)}\right)\right)
$$

Given that spill-back affects the next state of neighboring agents, the Q-value updates must consider these dependencies. The optimal $Q^{*}$ value for the agent $A_{i}$ at intersection $i$ from (4) becomes:

$$
Q^{*}\left(o_{i}, a_{i}\right)=\mathcal{R}\left(o_{i}^{(t)}, a_{i}^{(t)}\right)+\gamma \max _{a_{i}^{(t+1)}} Q^{*}\left(o_{i}^{(t+1)}, a_{i}^{(t+1)}\right)
$$

where $o_{i}^{(t+1)}$ is influenced by $o_{j}$ through spill-back state $\mathcal{S} \mathcal{P}_{i}$ :

$$
o_{i}^{(t+1)}=\left\{\begin{array}{l}
T\left(o_{i}^{(t)}, a_{i}^{(t)} \mid S \mathcal{P}_{i}=1\right) \\
T\left(o_{i}^{(t)}, a_{i}^{(t)} \mid S \mathcal{P}_{i}=0\right)
\end{array}\right.
$$

Spill-back causes the same state to use the same action throughout the reinforcement learning process, and the state shifts to a different state, as shown in the following Eq. 14. By integrating Eq. 13 and Eq. 14, it is evident that spill-back causes changes in the optimal Q-value, rendering the system non-deterministic.

### 4.3. Impact of spill-back dynamics on MARL learning process

The challenges of coordination complexity, communication overhead, and non-stationarity can be alleviated by decomposing MARL into multiple independent reinforcement learning (IRL) processes when no spill-back occurs across all intersections throughout the entire episode. Based on Definition 1 and Theorem 1, the following Corollary can be derived:

Corollary 1: Equivalence of fully decentralized and fully centralized RL without spill-back process
Proof for Corollary 1: Consider two intersections, $i$ and $j$, represented by agents $A_{i}$ and $A_{j}$, respectively, Let $\mathcal{N}$ be the set of all intersections, where each intersection $i \in \mathcal{N}$ is controlled by an agent $A_{i}$. Let $\mathcal{N}_{i} \subset \mathcal{N}$ denote the set of neighbors of intersection $i$. Let $s_{i} \in S$ and $s_{j} \in S$ be the states of intersections $i$ and $j$, respectively, and the joint state be $s=\left(s_{i}, s_{j}\right)$. The observations of agents $A_{i}$ and $A_{j}$ are $o_{i} \in \mathcal{O}_{i}$ and $o_{j} \in \mathcal{O}_{j}$, respectively, where $o_{i}$ and $o_{j}$ depend only on the local states $s_{i}$ and $s_{j}$, respectively, in a decentralized setting.

Let $a_{i} \in \mathcal{A}_{i}$ and $a_{j} \in \mathcal{A}_{j}$ be the actions taken by agents $A_{i}$ and $A_{j}$, respectively, with the joint action being $a=\left(a_{i}, a_{j}\right) \in \mathcal{A}$. The local rewards received by agents $A_{i}$ and $A_{j}$ are $r_{i}\left(s_{i}, a_{i}\right) \in \mathcal{R}$ and $r_{j}\left(s_{j}, a_{j}\right) \in \mathcal{R}$, respectively. The joint reward in a centralized setting is $r(s, a)=r_{i}\left(s_{i}, a_{i}\right)+r_{j}\left(s_{j}, a_{j}\right)$. The local transition probabilities for intersections $i$ and $j$ are $P\left(s_{i}^{(t+1)} \mid s_{i}, a_{i}\right)$ and $P\left(s_{j}^{(t+1)} \mid s_{j}, a_{j}\right)$, respectively, with the joint transition probability in a centralized setting being $P\left(s^{(t+1)} \mid s, a\right)=P\left(s_{i}^{(t+1)} \mid s_{i}, a_{i}\right) \cdot P\left(s_{j}^{(t+1)} \mid s_{j}, a_{j}\right)$, where $s^{(t+1)}=\left(s_{i}^{(t+1)}, s_{j}^{(t+1)}\right)$.

In the absence of spill-back, the state transitions and rewards at each intersection are independent. Consequently, the joint state $s=\left(s_{i}, s_{j}\right)$ transitions to $s^{(t+1)}=\left(s_{i}^{(t+1)}, s_{j}^{(t+1)}\right)$ as a result of the independent actions $a_{i}$ and $a_{j}$ executed by agents $A_{i}$ and $A_{j}$ respectively. Without spill-back, the traffic dynamics at intersection $i$ do not affect those at intersection $j$, and vice versa, implying that the state transitions and rewards are independent for the two intersections. In a decentralized setting, the Q-value functions for agents $A_{i}$ and $A_{j}$ are defined as:

$$
\left\{\begin{array}{l}
Q_{i}^{\operatorname{dec}}\left(s_{i}, a_{i}\right)=\mathbb{E}\left[r_{i}\left(s_{i}, a_{i}\right)+\gamma \sum_{s_{i}^{(t+1)}} P\left(s_{i}^{(t+1)} \mid s_{i}, a_{i}\right) V_{i}^{\operatorname{dec}}\left(s_{i}^{(t+1)}\right)\right] \\
Q_{j}^{\operatorname{dec}}\left(s_{j}, a_{j}\right)=\mathbb{E}\left[r_{j}\left(s_{j}, a_{j}\right)+\gamma \sum_{s_{j}^{(t+1)}} P\left(s_{j}^{(t+1)} \mid s_{j}, a_{j}\right) V_{j}^{\operatorname{dec}}\left(s_{j}^{(t+1)}\right)\right]
\end{array}\right.
$$

In a centralized setting, the joint Q-value function is defined as:

$$
Q^{\text {cen }}(s, a)=\mathbb{E}\left[r(s, a)+\gamma \sum_{s^{(t+1)}} P\left(s^{(t+1)} \mid s, a\right) V^{\text {cen }}\left(s^{(t+1)}\right)\right]
$$

Substituting the joint reward and transition probabilities, we get:

$$
Q^{\text {cen }}\left(\left(s_{i}, s_{j}\right),\left(a_{i}, a_{j}\right)\right)=\mathbb{E}\left[r_{i}\left(s_{i}, a_{i}\right)+r_{j}\left(s_{j}, a_{j}\right)+\gamma \sum_{s_{i}^{(t+1)}} P\left(s_{i}^{(t+1)} \mid s_{i}, a_{i}\right) \sum_{s_{j}^{t+1}} P\left(s_{j}^{(t+1)} \mid s_{j}, a_{j}\right) V^{\text {cen }}\left(s_{i}^{(t+1)}, s_{j}^{(t+1)}\right)\right]
$$

Since the rewards and transitions are independent, the centralized value function can be decomposed as:

$$
V^{\operatorname{cen}}\left(s_{i}^{(t+1)}, s_{j}^{(t+1)}\right)=V_{i}^{\operatorname{dec}}\left(s_{i}^{(t+1)}\right)+V_{j}^{\operatorname{dec}}\left(s_{j}^{(t+1)}\right)
$$

Therefore,

$$
\begin{aligned}
& Q^{\operatorname{cen}}\left(\left(s_{i}, s_{j}\right),\left(a_{i}, a_{j}\right)\right) \\
& =\mathbb{E}\left[r_{i}\left(s_{i}, a_{i}\right)+\gamma \sum_{s_{i}^{(t+1)}} P\left(s_{i}^{(t+1)} \mid s_{i}, a_{i}\right) V_{i}^{\operatorname{dec}}\left(s_{i}^{(t+1)}\right)\right]+\mathbb{E}\left[r_{j}\left(s_{j}, a_{j}\right)+\gamma \sum_{s_{j}^{(t+1)}} P\left(s_{j}^{(t+1)} \mid s_{j}, a_{j}\right) V_{j}^{\operatorname{dec}}\left(s_{j}^{(t+1)}\right)\right] \\
& =Q_{i}^{\operatorname{dec}}\left(s_{i}, a_{i}\right)+Q_{j}^{\operatorname{dec}}\left(s_{j}, a_{j}\right)
\end{aligned}
$$

Since the Q-values in the decentralized setting sum to the Q-value in the centralized setting, we conclude that, in the absence of spill-back, fully decentralized reinforcement learning is equivalent to fully centralized reinforcement learning.

In traffic theory, spill-back occurs when the queue length at an intersection extends upstream, interfering with traffic flow at preceding intersections. Without spill-back, traffic flow at each intersection is self-contained and does not impact neighboring intersections. This condition ensures that the learning process for traffic signal control at each intersection can be treated independently. Formally, the no spill-back condition is stated as:

$$
\mathcal{S} \mathcal{P}_{i}=0 \quad \text { and } \quad \mathcal{S} \mathcal{P}_{j}=0
$$

where $\mathcal{S} \mathcal{P}_{i}$ and $\mathcal{S} \mathcal{P}_{j}$ are binary variables indicating the absence ( 0 ) of spill-back at intersections $i$ and $j$, respectively.
Under this condition, the state transitions at each intersection are independent:

$$
T_{i}\left(s_{i}, a_{i}\right) \text { and } T_{j}\left(s_{j}, a_{j}\right)
$$

where $T_{i}$ and $T_{j}$ represent the state transition functions for intersections $i$ and $j$, respectively.
Therefore, without spill-back, the decentralized policies $\pi_{i}^{\mathrm{dec}}$ and $\pi_{j}^{\mathrm{dec}}$ learned by agents $A_{i}$ and $A_{j}$ are equivalent to the centralized policy $\pi^{\text {cen }}$ learned by a centralized agent controlling both intersections. This equivalence holds because the traffic dynamics at the intersections are independent, allowing for separate optimization of traffic signal control at each intersection without loss of generality.

## 5. Deep Q-Network with Dynamic Parameter Update Strategy

In this section, we will propose the DQN-DPUS, which can speed up the convergence rate without sacrificing the optimal exploration by updating the weighting matrix and bias based on dependency dynamics.

### 5.1. Steps of the DQN-DPUS algorithm

Step 1 Initialization: Initialize the Q-network parameters $\theta$ and the target Q-network parameters $\theta^{-}$such that $\theta^{-} \leftarrow \theta$. Additionally, initialize the replay buffer $\mathcal{B}$ which will store the transitions observed by the agents during training. This buffer is crucial for experience replay, allowing the algorithm to learn from past experiences and improve stability and efficiency.
Step 2 Training Loop: Begin the main training loop that will iterate for a total of $M$ epochs. Each epoch represents a complete pass through the training process, during which the agent will interact with the environment multiple times. This iterative approach allows the agent to gradually learn and refine its policy over time by repeatedly experiencing different states and rewards.
Step 3 Time Step Loop: Within each epoch, iterate over a total of $T$ time steps. Each time step represents a single interaction with the environment, where the agent observes the current state, selects an action, and then observes the result of that action. This granular interaction is essential for learning the dynamics of the environment and optimizing the agent's actions.
Step 4 Observe, Select, and Execute Action: At each time step $t$, observe the current state $s_{t}$. Based on the observed state $s_{t}$, select an action $a_{t}$ using an $\varepsilon$-greedy policy derived from the Q-network $Q\left(s_{t}, a_{t} ; \theta\right)$. Execute the selected action $a_{t}$, and observe the immediate reward $r_{t}$ and the next state $s_{t+1}$. This feedback loop is critical for learning, as it provides the agent with real-time information about the consequences of its actions, enabling continuous improvement. Step 5 Store Transition: If the current time step $t$ is a multiple of the predefined update frequency $f$, perform a series of updates on the Q-network. Sample a mini-batch of transitions $\left(s, a, r, s^{t+1}\right)$ from the replay buffer $\mathcal{B}$ based on their priorities. Sampling based on priority ensures that more significant transitions, which have a higher TD-error, are more likely to be selected for learning. This technique, known as prioritized experience replay, helps the agent learn more efficiently from important experiences, making the learning process more focused and effective.
Step 6 Periodic Update Check and Mini-batch Sampling: If the current time step $t$ is a multiple of the predefined update frequency $f$, perform a series of updates on the Q-network. Sample a mini-batch of transitions $\left(s, a, r, s^{t+1}\right)$ from the replay buffer $\mathcal{B}$ based on their priorities. Sampling based on priority ensures that more significant transitions, which have a higher TD-error, are more likely to be selected for learning.
Step 7 Compute TD-error and Dynamic Update Parameters: For each transition in the mini-batch, compute the temporal difference (TD) error $\delta$. The TD-error measures the difference between the predicted Q-value and the target Q-value. Update the priorities in the replay buffer based on the computed TD-errors. If a spill-back occurs, update all parameters $\theta$ of the Q-network considering the spill-back effect. Otherwise, update only the diagonal parameters $\theta_{\text {diag }}$ of the Q-network. This selective parameter update helps in efficiently learning the specific dynamics of spill-back

```
Input: Q-network parameter: \(\theta\), target Q-network parameters: \(\theta^{-}\), learning rate: \(\alpha\), discount factor: \(\gamma\), buffer:
        \(\mathcal{B}\), time horizon: \(T\), max epochs: \(M\), update frequency: \(f\)
Output: Updated Q-network parameters: \(\theta\)
Initialize Q-network parameters \(\theta\) and target Q-network parameters \(\theta^{-} \leftarrow \theta\);
Initialize replay buffer \(\mathcal{B}\);
for \(e p o c h=1\) to \(M \mathrm{do}\)
    for \(t=1\) to \(T\) do
        Observe state \(s^{(t)}\);
        Select action \(a^{(t)}\) using \(\epsilon\)-greedy policy from \(Q\left(s^{(t)}, a^{(t)} ; \theta\right)\);
        Execute \(a^{(t)}\), observe \(r^{(t)}, s_{t+1}\);
        Store transition \(\left(s^{(t)}, a^{(t)}, r^{(t)}, s_{t+1}\right)\) in buffer \(\mathcal{B}\) with priority \(p^{(t)}\);
        if \(t \% f==0\) then
            for \(j=1\) to number of updates do
                Compute TD-error \(\delta=r+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; \theta^{-}\right)-Q\left(s^{(t)}, a^{(t)} ; \theta\right)\);
                Update priorities \(p_{t} \leftarrow|\delta|\);
                if spill-back occurs then
                    \(y=r+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; \theta^{-}\right) ;\)
                    \(\theta \leftarrow \theta-\alpha \nabla_{\theta}\left(y-Q\left(s^{(t)}, a^{(t)} ; \theta\right)\right)^{2}\);
                    else if \(y=r+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; \theta^{-}\right)\);
                    \(\theta_{\text {diag }} \leftarrow \theta_{\text {diag }}-\alpha \nabla_{\theta_{\text {diag }}}\left(y-Q\left(s^{(t)}, a^{(t)} ; \theta_{\text {diag }}\right)\right)^{2}\);
                    then
                    end
                end
                Periodically update \(\theta^{-} \leftarrow \theta\);
            end
        end
    end
end
```

Algorithm 1: DQN-DPUS Algorithm
situations.
Step 8 Periodic Target Network Update and Output: Periodically update the target Q-network parameters $\theta^{-} \leftarrow \theta$. This step helps in stabilizing the learning process by keeping the target network parameters fixed for a period of time, reducing the oscillations and divergence that can occur with rapidly changing targets. After completing the training process, return the updated Q-network parameters $\theta$. These parameters represent the learned policy of the agent, which can now be used to make decisions in the environment based on the learned Q -values. The final output is a Q-network that has been trained to optimize the agent's actions for maximum reward, considering both immediate and future consequences.

Fig. 3 illustrates the training process of DQN-DPUS, where $W$ represents the network parameters during training, $m$ and $n$ denote the dimensions of the parameters, $T$ represents the transpose, and $L$ denotes the length.

### 5.2. The effectiveness of the DQN-DPUS algorithm

Definitions and Assumptions: Consider a system with two agents, $A_{1}$ and $A_{2}$, each controlling the traffic lights at two intersections. The state vector is $s=\left(s_{1}, s_{2}\right)$, and the action vector is $a=\left(a_{1}, a_{2}\right)$. The Q-value function is approximated by a neural network with a parameter matrix $W$, which is divided into four sub-matrices, and represented as follows:

$$
W=\left(\begin{array}{ll}
W_{11} & W_{12} \\
W_{21} & W_{22}
\end{array}\right)
$$

![](https://cdn.mathpix.com/cropped/709256af-cfbe-40ac-acc3-3d4f922a5bdd-12.jpg?height=978&width=1617&top_left_y=197&top_left_x=140)
Figure 3: Overall architecture of the approach.

When there is no spill-back, the entire parameter matrix $W$ is updated. When there is spill-back, only the diagonal parameters $W_{11}$ and $W_{22}$ are updated. We define a Lyapunov function $V(Q)$ to evaluate the change in Q-values:

$$
V(Q)=\sum_{s, a}\left(Q(s, a ; W)-Q^{*}(s, a)\right)^{2}
$$

where $Q(s, a ; W)$ is the current Q-value and $Q^{*}(s, a)$ is the optimal Q-value. The goal is to minimize $V(Q)$ over whole episode. When there is no spill-back, the update rule for the parameters is:

$$
W \leftarrow W+\alpha_{t} \nabla_{W} L(W)
$$

where $\alpha^{(t)}$ is the learning rate and $L(W)$ is the loss function defined as:

$$
L(W)=\mathbb{E}_{\left(s^{(t)}, a^{(t)}, r^{(t)}, s^{t+1}\right) \sim D}\left[\left(r+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; W^{-}\right)-Q\left(s^{(t)}, a^{(t)} ; W\right)\right)^{2}\right]
$$

The gradient of the loss function with respect to $W$ is given by:

$$
\nabla_{W} L(W)=\mathbb{E}_{\left(s^{(t)}, a^{(t)}, r^{(t)}, s^{(t+1)}\right) \sim D}\left[2\left(r+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; W^{-}\right)-Q\left(s^{(t)}, a^{(t)} ; W\right)\right)\left(-\nabla_{W} Q\left(s^{(t)}, a^{(t)} ; W\right)\right)\right]
$$

When there is spill-back, the update rules for the diagonal parameters are:

$$
\begin{aligned}
& W_{11} \leftarrow W_{11}+\alpha_{t} \frac{\partial L(W)}{\partial W_{11}} \\
& W_{22} \leftarrow W_{22}+\alpha_{t} \frac{\partial L(W)}{\partial W_{22}}
\end{aligned}
$$

where the partial derivatives are:

$$
\begin{aligned}
& \frac{\partial L(W)}{\partial W_{11}}=\mathbb{E}_{\left(s^{(t)}, a^{(t)}, r^{(t)}, s^{(t+1)}\right) \sim D}\left[2\left(r+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; W^{-}\right)-Q\left(s^{(t)}, a^{(t)} ; W\right)\right) \frac{\partial Q\left(s^{(t)}, a^{(t)} ; W\right)}{\partial W_{11}}\right] \\
& \frac{\partial L(W)}{\partial W_{22}}=\mathbb{E}_{\left(s^{(t)}, a^{(t)}, r^{(t)}, s^{(t+1)}\right) \sim D}\left[2\left(r+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; W^{-}\right)-Q\left(s^{(t)}, a^{(t)} ; W\right)\right) \frac{\partial Q\left(s^{(t)}, a^{(t)} ; W\right)}{\partial W_{22}}\right]
\end{aligned}
$$

Updating only the diagonal parameters $W_{11}$ and $W_{22}$ reduces the computational load for each update, thereby increasing the efficiency of the updates. By focusing on the parameters most relevant to the current state-action pairs, the updates are more precise, leading to faster convergence to the optimal values.

Using gradient descent theory, we can prove that under specific conditions, the diagonal parameter update strategy accelerates convergence. We analyze the expected change in the Lyapunov function as follows:

$$
\mathbb{E}\left[V\left(Q^{(t+1)}\right) \mid Q^{(t)}\right] \leq V\left(Q^{(t)}\right)-2 \alpha_{t} \sum_{s, a}\left(Q\left(s^{(t)}, a^{(t)} ; W\right)-Q^{*}\left(s^{(t)}, a^{(t)}\right)\right) \quad\left(r^{(t+1)}+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; V\right)\right)
$$

where $C$ is a constant representing the bound on the noise term in the update process. By updating only the diagonal parameters, unnecessary computations are avoided, leading to faster reduction in the Lyapunov function and thus accelerated convergence.

We can further decompose the expected change in the Lyapunov function:

$$
\mathbb{E}\left[V\left(Q^{(t+1)}\right) \mid Q^{(t)}\right]=\mathbb{E}\left[\sum_{s, a}\left(Q^{(t+1)}\left(s^{(t+1)}, a^{(t+1)} ; W\right)-Q^{*}\left(s^{(t)}, a^{(t)}\right)\right)^{2} \mid Q^{(t)}\right]
$$

Using the update rule for no spill-back:

$$
Q^{(t+1)}\left(s^{(t+1)}, a^{(t+1)} ; W\right)=Q^{(t)}\left(s^{(t)}, a^{(t)} ; W\right)+\alpha_{t}\left(r+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; W^{-}\right)-Q^{(t)}\left(s^{(t)}, a^{(t)} ; W\right)\right)
$$

We have:

$$
\begin{aligned}
\mathbb{E}\left[V\left(Q^{(t+1)}\right) \mid Q^{(t)}\right]= & \mathbb{E}\left[\sum _ { s , a } \left(Q^{(t)}(s, a ; W)\right.\right. \\
& \left.\left.+\alpha_{t}\left(r+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; W^{-}\right)-Q^{(t)}\left(s^{(t)}, a^{(t)} ; W\right)\right)-Q^{*}\left(s^{(t)}, a^{(t)}\right)\right)^{2} \mid Q^{(t)}\right]
\end{aligned}
$$

Simplifying, we get:

$$
\begin{aligned}
\mathbb{E}\left[V\left(Q^{(t+1)}\right) \mid Q^{(t)}\right] \leq & V\left(Q^{(t)}\right)-2 \alpha_{t} \sum_{s, a}\left(Q^{(t)}\left(s^{(t)}, a^{(t)} ; W\right)-Q^{*}\left(s^{(t)}, a^{(t)}\right)\right) \\
& \times\left(r+\gamma \max _{a^{t+1}} Q\left(s^{(t+1)}, a^{(t+1)} ; W^{-}\right)-Q^{(t)}\left(s^{(t)}, a^{(t)} ; W\right)\right) \\
& +\alpha_{t}^{2} C
\end{aligned}
$$

This shows that by updating only the diagonal matrices, the reduction in the Lyapunov function is more significant, leading to accelerated convergence.

### 5.3. The convergence of the DQN-DPUS algorithm

Definitions and Assumptions: We define a MDP as a tuple ( $\mathcal{S}, \mathcal{A}, P, r$ ), where $\mathcal{S}$ is the (finite) state-space; $\mathcal{A}$ is the (finite) action-space; $P$ represents the transition probabilities; $r$ represents the reward function.

We denote elements of $\mathcal{X}$ as $x$ and $y$ and elements of $\mathcal{A}$ as $a$ and $b$. The reward is defined as a function $r: S \times \mathcal{A} \times S \rightarrow \mathbb{R}$, assigning a reward $r(x, a, y)$ every time a transition from $x$ to $y$ occurs due to action $a$. The
reward $r$ is assumed to be a bounded, deterministic function. The value of a state $x$ is defined for a sequence of controls $\left\{A_{t}\right\}$ as:

$$
J\left(x,\left\{A_{t}\right\}\right)=\mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t} R\left(X_{t}, A_{t}\right) \mid X_{0}=x\right]
$$

The optimal value function is defined for each $x \in \mathcal{X}$ as:

$$
V^{*}(x)=\max _{A_{t}} J\left(x,\left\{A_{t}\right\}\right)
$$

This verifies:

$$
V^{*}(x)=\max _{a \in \mathcal{A}} \sum_{y \in \mathcal{X}} P_{a}(x, y)\left[r(x, a, y)+\gamma V^{*}(y)\right]
$$

From here, we define the optimal Q-function, $Q^{*}$ as:

$$
Q^{*}(x, a)=\sum_{y \in \mathcal{X}} P_{a}(x, y)\left[r(x, a, y)+\gamma V^{*}(y)\right]
$$

In DQN-DPUS, the Q-value function is approximated by a neural network $Q(s, a ; \theta)$ with weights $\theta$. The target value is:

$$
y^{(t)}=r^{(t)}+\gamma \max _{a^{(t+1)}} Q\left(s^{(t+1)}, a^{(t+1)} ; \theta^{-}\right)
$$

where $\theta^{-}$are the parameters of the target network, updated periodically to stabilize learning. The loss function for the DQN algorithm is:

$$
L(\theta)=\mathbb{E}_{\left(s^{(t)}, a^{(t)}, r^{(t)}, s^{(t+1)}\right) \sim \mathcal{D}}\left[\left(y_{t}-Q\left(s^{(t)}, a^{(t)} ; \theta\right)\right)^{2}\right]
$$

In the presence of spill-back, we update only the diagonal elements of the parameter matrix. Let $\theta_{\text {diag }}$ denote the diagonal elements of $\theta$. The update rule for the parameters is:

$$
\theta_{\operatorname{diag}, t+1}=\theta_{\operatorname{diag}, t}+\alpha_{t} \nabla_{\theta_{\operatorname{diag}}} L(\theta)
$$

The target network $Q\left(s, a ; \theta^{-}\right)$is held fixed for a number of iterations, providing a stable target for learning. Periodic updates to $\theta^{-}$help in avoiding oscillations and divergence, a critical factor for ensuring convergence. The use of experience replay ensures that the samples used for learning are independently and identically distributed., breaking the temporal correlations typically found in sequential data. This helps in approximating the theoretical conditions required for Q-learning convergence. The update rule in DQN-DPUS can be bounded similarly to Q-learning. Given the learning rate $\alpha_{t}$, the update step can be expressed as:

$$
\Delta \theta_{\mathrm{diag}, t}=\alpha_{t} \nabla_{\theta_{\mathrm{diag}}} L(\theta)
$$

Ensuring $\sum_{t} \alpha_{t}=\infty$ and $\sum_{t} \alpha_{t}^{2}<\infty$ bounds the variance of the updates, allowing the parameters to converge over time. To establish the convergence of DQN-DPUS, we present the following lemmas [42]:
Lemma 1: Given a finite MDP ( $\mathcal{X}, \mathcal{A}, P, r$ ), the DQN-DPUS, given by the update rule,

$$
\theta_{\operatorname{diag}, t+1}=\theta_{\operatorname{diag}, t}+\alpha_{t} \nabla_{\theta_{\operatorname{diag}}} L(\theta),
$$

converges with probability 1 to a local optimum of the Q-function as long as

$$
\sum_{t} \alpha_{t}=\infty \quad \text { and } \quad \sum_{t} \alpha_{t}^{2}<\infty
$$

To establish Lemma 1, we need an auxiliary result from stochastic approximation, which we promptly present:
Lemma 2: The random process $\left\{\Delta_{t}\right\}$ taking values in $\mathbb{R}^{n}$ and defined as $\Delta_{t+1}(x)=\left(1-\alpha_{t}(x)\right) \Delta_{t}(x)+\alpha_{t}(x) F_{t}(x)$
converges to zero with probability 1 under the following assumptions:
$-0 \leq \alpha_{t} \leq 1, \sum_{t} \alpha_{t}=\infty$ and $\sum_{t} \alpha_{t}^{2}<\infty ;$

- $\left\|\mathbb{E}\left[F_{t}(x) \mid \mathcal{F}_{t}\right]\right\| \leq \gamma\left\|\Delta_{t}\right\|$ with $\gamma<1$;
- $\operatorname{var}\left[F_{t}(x) \mid \mathcal{F}_{t}\right] \leq C\left(1+\|\right.$ Delta $\left._{t} \|^{2}\right)$, for $C>0$.
We start by rewriting the update rule as:

$$
\theta_{\operatorname{diag}, t+1}=\theta_{\operatorname{diag}, t}+\alpha_{t} \nabla_{\theta_{\operatorname{diag}}} L(\theta) .
$$

Subtracting $\theta_{\text {diag }}^{*}$ from both sides and letting $\Delta_{\text {diag }, t}=\theta_{\text {diag }, t}-\theta_{\text {diag }}^{*}$ we get:

$$
\Delta_{\operatorname{diag}, t+1}=\left(1-\alpha_{t}\right) \Delta_{\operatorname{diag}, t}+\alpha_{t} \nabla_{\theta_{\operatorname{diag}}} L(\theta) .
$$

If we write

$$
F_{t}\left(\theta_{\text {diag }}\right)=\nabla_{\theta_{\text {diag }}} L(\theta)
$$

we have

$$
\mathbb{E}\left[F_{t}\left(\theta_{\text {diag }}\right) \mid \mathcal{F}_{t}\right]=\nabla_{\theta_{\text {diag }}} L(\theta)-\nabla_{\theta_{\text {diag }}} L\left(\theta_{\text {diag }}^{*}\right)
$$

Using the fact that $\theta_{\text {diag }}^{*}$ is a local minimum of $L(\theta)$, we get

$$
\mathbb{E}\left[F_{t}\left(\theta_{\text {diag }}\right) \mid \mathcal{F}_{t}\right]=\nabla_{\theta_{\text {diag }}} L(\theta)-\nabla_{\theta_{\text {diag }}} L\left(\theta_{\text {diag }}^{*}\right) \leq \gamma\left\|\Delta_{\text {diag }, t}\right\|
$$

Finally, the variance of $F_{t}\left(\theta_{\text {diag }}\right) \mid \mathcal{F}_{t}$ is

$$
\operatorname{var}\left[F_{t}\left(\theta_{\mathrm{diag}}\right) \mid \mathcal{F}_{t}\right]=\mathbb{E}\left[\left(\nabla_{\theta_{\mathrm{diag}}} L(\theta)-\nabla_{\theta_{\mathrm{diag}}} L\left(\theta_{\mathrm{diag}}^{*}\right)\right)^{2} \mid \mathcal{F}_{t}\right] \leq C\left(1+\left\|\Delta_{\mathrm{diag}, t}\right\|^{2}\right)
$$

for some constant $C$. Then, by lemma $2, \Delta_{\text {diag }, t}$ converges to zero with probability 1 , i.e., $\theta_{\text {diag }, t}$ converges to $\theta_{\text {diag }}^{*}$ with probability 1 .

## 6. EXPERIMENTAL ENVIRONMENT

In this section, we will describe the applied experimental environment for this research. We will firstly illustrate the road network model, followed by giving the definition of states, actions and reward.

### 6.1. Scenario

Our experimental scenario is a $1 \times 2$ road network, as shown in Figure 2. The distance between the two intersections is 300 meters. The traffic flow input for the experiment is illustrated in Figure 4. Figure 4 illustrates the throughput at two intersections over a period of 60 minutes, with the left column representing Intersection I and the right column representing Intersection II. Each subplot corresponds to different traffic input levels, with the traffic volume increasing from top to bottom.

### 6.2. Definition of state, action and reward

The state representation is defined as a matrix that captures the positions of vehicles within the road network. The road network is divided into a matrix, where cells containing a vehicle are marked as '1' and empty cells are marked as '0'.

The action space, denoted as $\mathcal{A}$, represents adjustments to the green light phase duration, specified by $a_{i}$. Possible actions include increasing, decreasing, or maintaining the current phase duration.

Consider that the objective of the ATSC problem is to enhance the traffic conditions within a specific region, with the count of vehicles waiting near intersections serving as a meaningful evaluation criterion. The cumulative rewards for all agents, observed following their actions at time $t$, can be determined by computing the average number of waiting vehicles across all incoming lanes.

$$
r_{i^{(t)}}=-\sum_{l \in L_{i}, i \in \mathcal{N}} \gamma^{t-1} \text { waiting time }[l]^{(t+1)}
$$

Since our goal is to minimize the number of waiting vehicles, we take a negative value in reward function.

![](https://cdn.mathpix.com/cropped/709256af-cfbe-40ac-acc3-3d4f922a5bdd-16.jpg?height=1184&width=1636&top_left_y=182&top_left_x=129)
Figure 4: presents the traffic data stream we used (one hour), showing an increase in vehicle input from top to bottom. As the vehicle input increases, the degree of intersection spill-back also becomes more significant.

### 6.3. Baseline Methods

We compare the performance of the DQN-DPUS with the following baseline methods, for which the algorithms are presented as follows: s
(1) Multi-agent Advantage Actor-Critic (MA2C) [14]: We use A2C method separately at each intersection. Each agent uses a critic network to evaluate the policy of each actor and guide them to optimize their policies (fc is fully connected layer).

$$
\begin{aligned}
\text { Actor, } \pi_{t}^{i}\left(s_{t}^{i}\right) & =\operatorname{softmax}\left(f c\left(f c\left(s_{t}^{i}\right)\right)\right) \\
\operatorname{Critic}, Q_{t}^{i}\left(s_{t}^{i}\right) & =\operatorname{relu}\left(f c\left(f c\left(s_{t}^{i}\right)\right)\right)
\end{aligned}
$$

(2) Fully Independent DQN Approach (In-DQN) [8]: We use the traditional DQN method in multi-agent reinforcement learning where each agent operates independently, without explicit coordination or communication with other agents.
(3) Cooperative Multi-agent Deep RL Approach (Co-MARL): Haddad et al., proposed a Co-MARL approach in 2022 [43]. The Co-MARL method applies a DQN, while transferring state, action and reward received from their neighbor agents to its own loss function during the learning process. Co-MARL uses the information transmitted by the neighbors as the state of learning to achieve the purpose of agent cooperation, the target value is:

$$
y_{k}^{i}=r_{t}^{i}+\gamma \cdot Q^{i}\left(s_{t+1}^{i}, \mathcal{S}_{t+1}^{\mathcal{G}_{i}}, a_{t+1}^{i}, \mathcal{A}_{t+1}^{\mathcal{G}_{i}} ; \theta_{i}\right)
$$

![](https://cdn.mathpix.com/cropped/709256af-cfbe-40ac-acc3-3d4f922a5bdd-17.jpg?height=1386&width=1621&top_left_y=193&top_left_x=142)
Figure 5: Performance of four algorithms under different spill-over rates.

## 7. Result

In this study, we compared the performance of four algorithms (A2C, DQN-DPUS, In-DQN, Co-DQN) under different spill-over rates (The frequency of vehicle spill-back occurrences in each episode.) (0, 0.1, 0.3, 0.5). The reward values were tracked over 800 episodes, with the primary metric being the average reward. The results show that the DQN-DPUS method outperforms the baseline methods across all spill-over rates, particularly under strong spill-over effects.

A detailed examination of the reward trends reveals several noteworthy observations. For instance, in the case of A2C at a spill-over rate of 0.5, there is a noticeable drop in performance around the 200th episode, followed by a period of recovery and subsequent fluctuations. This pattern indicates that A2C struggles to maintain stability in highly dynamic environments, reflected by the significant dips and spikes in rewards. Conversely, DQN-DPUS shows a more consistent performance trajectory across all spill- over rates, including 0.5, where the rewards stabilize after an initial learning phase and exhibit smaller fluctuations.

At the 600th episode, DQN-DPUS for a spill-over rate of 0.5 maintains a reward of approximately -18000, whereas A2C and In-DQN have rewards around -22000 and -21000, respectively. This clear margin underscores DQN-DPUS's ability to better manage strong spill-over effect. The reduced volatility in DQN-DPUS's rewards at high spill-over rates
suggests that this algorithm can adapt more effectively to changes in the environment, thereby providing more reliable performance.

Furthermore, when comparing the performance at a spill-over rate of 0.3 , DQN-DPUS not only maintains higher average rewards but also exhibits lower variance compared to Co-DQN and In-DQN. For example, around the 400th episode, DQN-DPUS's reward is approximately -17000, while Co-DQN fluctuates more widely around -18000. This consistency in DQN-DPUS's performance can be attributed to its enhanced learning mechanisms, which allow it to handle the complexities introduced by spill-overs more robustly.

The robustness of DQN-DPUS is also evident when analyzing the initial learning phase (first 200 episodes). DQN-DPUS rapidly increases its reward values even in the presence of spill-over, indicating an efficient learning process. In contrast, In-DQN shows slower improvement and larger instability during this period, which can hinder their effectiveness in real-world applications where quick adaptation is crucial.

In summary, the analysis of specific points and trends within the reward trajectories demonstrates that DQN-DPUS not only achieves higher average rewards but also exhibits superior stability and robustness across varying spill-over rates. These qualities make DQN-DPUS a more reliable choice for environments characterized by high variability and complexity.

## 8. Conclusion and Future Work

The proposed DQN-DPUS algorithm effectively integrates prioritized experience replay and spill-back considerations to optimize traffic signal control in multi-agent environments. This algorithm dynamically adjusts the learning process based on real-time traffic conditions, allowing agents to make intelligent decisions that enhance traffic flow and reduce congestion. We demonstrated that spill-back effects lead to mutual influence between the intersections. Without spill-back, the fully centralized learning approach is equivalent to the fully independent learning algorithm. These experiments validate the effectiveness and convergence of the DQN-DPUS algorithm, highlighting its robustness in handling traffic scenarios. In future work, we plan to apply these approaches in vehicle-signal cooperative control. This will involve leveraging the developed methods to optimize the interaction between vehicles and traffic signals, aiming to improve overall traffic flow and reduce delays.

## References

[1] Y. Wang, X. Yang, H. Liang, Y. Liu, A review of the self-adaptive traffic signal control system based on future traffic environment, Journal of Advanced Transportation 2018 (2018) 1096123.
[2] P. Hunt, D. Robertson, R. Bretherton, M. C. Royle, The scoot on-line traffic signal optimisation technique, Traffic Engineering \& Control 23 (1982).
[3] S. Chiu, S. Chand, Self-organizing traffic control via fuzzy logic, in: Proceedings of 32nd IEEE Conference on Decision and Control, IEEE, 1993, pp. 1897-1902.
[4] L. Zhang, H. Li, P. D. Prevedouros, Signal control for oversaturated intersections using fuzzy logic, in: Transportation and development innovative best practices 2008, 2008, pp. 179-184.
[5] F. V. Webster, R. F. Newby, RRL, Research into the relative merits of roundabouts and traffic-signal controlled intersections., Proceedings of the Institution of Civil Engineers 27 (1964) 47-76.
[6] R. Horak, Webster's new world telecom dictionary, John Wiley \& Sons, 2008.
[7] J. D. Little, M. D. Kelson, N. H. Gartner, Maxband: A versatile program for setting signals on arteries and triangular networks (1981).
[8] L. Prashanth, S. Bhatnagar, Reinforcement learning with function approximation for traffic signal control, IEEE Transactions on Intelligent Transportation Systems 12 (2010) 412-421.
[9] C. Cai, C. K. Wong, B. G. Heydecker, Adaptive traffic signal control using approximate dynamic programming, Transportation Research Part C: Emerging Technologies 17 (2009) 456-474.
[10] Y. Han, M. Wang, L. Leclercq, Leveraging reinforcement learning for dynamic traffic control: A survey and challenges for field implementation, Communications in Transportation Research 3 (2023) 100104.
[11] A. Haydari, Y. Yılmaz, Deep reinforcement learning for intelligent transportation systems: A survey, IEEE Transactions on Intelligent Transportation Systems 23 (2020) 11-32.
[12] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski, et al., Human-level control through deep reinforcement learning, nature 518 (2015) 529-533.
[13] V. Mnih, Asynchronous methods for deep reinforcement learning, arXiv preprint arXiv:1602.01783 (2016).
[14] Y. Hou, L. Liu, Q. Wei, X. Xu, C. Chen, A novel ddpg method with prioritized experience replay, in: 2017 IEEE international conference on systems, man, and cybernetics (SMC), IEEE, 2017, pp. 316-321.
[15] X. Liang, X. Du, G. Wang, Z. Han, A deep q learning network for traffic lights' cycle control in vehicular networks, IEEE Transactions on Vehicular Technology 68 (2019) 1243-1253.
[16] T. Chu, J. Wang, L. Codecà, Z. Li, Multi-agent deep reinforcement learning for large-scale traffic signal control, IEEE transactions on intelligent transportation systems 21 (2019) 1086-1095.
[17] J. Foerster, G. Farquhar, T. Afouras, N. Nardelli, S. Whiteson, Counterfactual multi-agent policy gradients, in: Proceedings of the AAAI conference on artificial intelligence, volume 32, 2018.
[18] J. Foerster, I. A. Assael, N. De Freitas, S. Whiteson, Learning to communicate with deep multi-agent reinforcement learning, Advances in neural information processing systems 29 (2016).
[19] S. Sukhbaatar, R. Fergus, et al., Learning multiagent communication with backpropagation, Advances in neural information processing systems 29 (2016).
[20] A. Vaswani, Attention is all you need, Advances in Neural Information Processing Systems (2017).
[21] A. Marinescu, I. Dusparic, S. Clarke, Prediction-based multi-agent reinforcement learning in inherently non-stationary environments, ACM Transactions on Autonomous and Adaptive Systems (TAAS) 12 (2017) 1-23.
[22] J. Hardy, Smart City: a traffic signal control system for reducing the effects of traffic congestion in urban environments, University of Derby (United Kingdom), 2019.
[23] P. Zhou, X. Chen, Z. Liu, T. Braud, P. Hui, J. Kangasharju, Drle: Decentralized reinforcement learning at the edge for traffic light control in the iov, IEEE Transactions on Intelligent Transportation Systems 22 (2020) 2262-2273.
[24] A. Oroojlooy, M. Nazari, D. Hajinezhad, J. Silva, Attendlight: Universal attention-based reinforcement learning model for traffic signal control, Advances in Neural Information Processing Systems 33 (2020) 4079-4090.
[25] S. Yang, B. Yang, H.-S. Wong, Z. Kang, Cooperative traffic signal control using multi-step return and off-policy asynchronous advantage actor-critic graph algorithm, Knowledge-Based Systems 183 (2019) 104855.
[26] H. Bai, D. Hsu, W. S. Lee, Integrated perception and planning in the continuous space: A pomdp approach, The International Journal of Robotics Research 33 (2014) 1288-1302.
[27] H. Huang, Z. Hu, Z. Lu, X. Wen, Network-scale traffic signal control via multiagent reinforcement learning with deep spatiotemporal attentive network, IEEE transactions on cybernetics 53 (2021) 262-274.
[28] T. Wang, J. Cao, A. Hussain, Adaptive traffic signal control for large-scale scenario with cooperative group-based multi-agent reinforcement learning, Transportation research part C: emerging technologies 125 (2021) 103046.
[29] E. Van der Pol, F. A. Oliehoek, Coordinated deep reinforcement learners for traffic light control, Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016) 8 (2016) 21-38.
[30] T. Tan, F. Bao, Y. Deng, A. Jin, Q. Dai, J. Wang, Cooperative deep reinforcement learning for large-scale traffic grid signal control, IEEE transactions on cybernetics 50 (2019) 2687-2700.
[31] A. Zhu, D. Ouyang, S. Liang, J. Shao, Step by step: A hierarchical framework for multi-hop knowledge graph reasoning with reinforcement learning, Knowledge-Based Systems 248 (2022) 108843.
[32] Y. Zhang, S. Wang, X. Ma, W. Yue, R. Jiang, Large-scale traffic signal control by a nash deep q-network approach, in: 2023 IEEE 26th International Conference on Intelligent Transportation Systems (ITSC), IEEE, 2023, pp. 4584-4591.
[33] H. Gu, S. Wang, X. Ma, D. Jia, G. Mao, E. G. Lim, C. P. R. Wong, Large-scale traffic signal control using constrained network partition and adaptive deep reinforcement learning, IEEE Transactions on Intelligent Transportation Systems (2024).

[34] J. Foerster, Deep multi-agent reinforcement learning, Ph.D. thesis, University of Oxford, 2018.
[35] X. Wang, L. Ke, Z. Qiao, X. Chai, Large-scale traffic signal control using a novel multiagent reinforcement learning, IEEE transactions on cybernetics 51 (2020) 174-187.
[36] H. E. Stanley, Phase transitions and critical phenomena, volume 7, Clarendon Press, Oxford, 1971.
[37] P. Naghizadeh, M. Gorlatova, A. S. Lan, M. Chiang, Hurts to be too early: Benefits and drawbacks of communication in multi-agent learning, in: IEEE INFOCOM 2019-IEEE conference on computer communications, IEEE, 2019, pp. 622-630.
[38] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, Z. Li, Presslight: Learning max pressure control to coordinate traffic signals in arterial network, in: Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining, 2019, pp. 1290-1298.
[39] K. Dresner, P. Stone, A multiagent approach to autonomous intersection management, Journal of artificial intelligence research 31 (2008) 591-656.
[40] H. Yan, X. Ma, Z. Pu, Learning dynamic and hierarchical traffic spatiotemporal features with transformer, IEEE Transactions on Intelligent Transportation Systems 23 (2021) 22386-22399.
[41] D. Tsitsokas, A. Kouvelas, N. Geroliminis, Two-layer adaptive signal control framework for large-scale dynamically-congested networks: Combining efficient max pressure with perimeter control, Transportation Research Part C: Emerging Technologies 152 (2023) 104128.
[42] F. S. Melo, Convergence of q-learning: A simple proof, Institute Of Systems and Robotics, Tech. Rep (2001) 1-4.
[43] T. A. Haddad, D. Hedjazi, S. Aouag, A deep reinforcement learning-based cooperative approach for multi-intersection traffic signal control, Engineering Applications of Artificial Intelligence 114 (2022) 105019.

[^0]:    *Corresponding authors: Shangbo Wang ${ }^{\text {b* }}$ and Dongyao.Jia ${ }^{\text {a* }}$
    Yuli.Zhang20@student.xjtlu.edu.cn (Y. Zhang); Shangbo.Wang@sussex.ac.uk (S. Wang*); Dongyao.Jia@xjtlu.edu.cn (D. Jia ${ }^{*}$ ); Pengfei.Fan22@student.xjtlu.edu.cn (P. Fan); Ruiyuan. Jiang20@student.xjtlu.edu.cn (R. Jiang); Hankang.Gu16@student.xjtlu.edu.cn (H. Gu); andychow@cityu.edu.hk (A.H.F. Chow)

