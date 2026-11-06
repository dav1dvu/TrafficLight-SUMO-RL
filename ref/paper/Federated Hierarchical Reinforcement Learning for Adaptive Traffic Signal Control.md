# Federated Hierarchical Reinforcement Learning for Adaptive Traffic Signal Control 

Yongjie Fu ${ }^{\mathrm{a}}$, Lingyun Zhong ${ }^{\mathrm{b}}$, Zifan Li ${ }^{\mathrm{d}}$, Xuan Di ${ }^{\mathrm{a}, \mathrm{c}, *}$<br>${ }^{a}$ Department of Civil Engineering and Engineering Mechanics, Columbia University<br>${ }^{b}$ Department of Civil and Environmental Engineering, University of Michigan<br>${ }^{c}$ Center for Smart Cities, Data Science Institute, Columbia University<br>${ }^{d}$ Department of Electrical Engineering, Columbia University


#### Abstract

Multi-agent reinforcement learning (MARL) has shown promise for adaptive traffic signal control (ATSC), enabling multiple intersections to coordinate signal timings in real time. However, in large-scale settings, MARL faces constraints due to extensive data sharing and communication requirements. Federated learning (FL) mitigates these challenges by training shared models without directly exchanging raw data, yet traditional FL methods such as FedAvg struggle with highly heterogeneous intersections. Different intersections exhibit varying traffic patterns, demands, and road structures, so performing FedAvg across all agents is inefficient. To address this gap, we propose Hierarchical Federated Reinforcement Learning (HFRL) for ATSC. HFRL employs clustering-based or optimization-based techniques to dynamically group intersections and perform FedAvg independently within groups of intersections with similar characteristics, enabling more effective coordination and scalability than standard FedAvg.Our experiments on synthetic and real-world traffic networks demonstrate that HFRL consistently outperforms decentralized and standard federated RL approaches, and achieves competitive or superior performance compared to centralized RL as network scale and heterogeneity increase, particularly in real-world settings. The method also identifies suitable grouping patterns based on network structure or traffic demand, resulting in a more robust framework for distributed, heterogeneous systems.


Keywords: Federated Learning, Reinforcement learning, Adaptive Traffic Signal Control, Hierarchical Framework.

## 1. INTRODUCTION

Traffic congestion has become a pressing issue in urban areas, exacerbated by the continuous growth in the number of vehicles. In 2023, drivers in New York City lost an average of 101 hours due to traffic congestion, causing approximately $\$ 9.1$ billion in lost productivity (New York Post, 2024). Adaptive Traffic Signal Control (ATSC) systems have emerged as a promising solution to improve the efficiency of traffic flow by coordinating signal operations across multiple intersections in real time. By dynamically adjusting the traffic signal phase, ATSC aims to minimize delays and congestion, providing a more responsive traffic management system. Optimization methods are widely used in ATSC (Mohebifard et al., 2019; Mohebifard and Hajbabaie, 2019; Yin et al., 2023; Zheng et al., 2024).

Recent years have seen a growing amount of literature that applies learning methods for ATSC, with the aim of learning the stochastic and unknown dynamics of traffic environments. Reinforcement learning (RL), in particular, has been widely applied to ATSC (Li et al., 2024; Mo et al., 2022; Zhang et al., 2024; Aslani et al., 2017; Wang et al., 2024). Traffic lights are modeled as intelligent agents that cooperate or

[^0]optimize predefined traffic metrics in a decentralized manner while learning traffic dynamics. Specifically, RL-based approaches can dynamically adapt to real-time traffic conditions, making them well suited to handle variations in flow rates and unexpected congestion patterns. Moreover, these methods often outperform traditional rule-based solutions by continuously learning and refining control strategies based on ongoing feedback from the traffic environment (Wei et al., 2019; Wang et al., 2024).

However, applying RL to ATSC presents several challenges. One potential concern arises when RL models rely on fine-grained data such as vehicle positions, velocities, or trajectories, because collecting and storing such information can raise privacy issues (Wang et al., 2018). While many RL-ATSC approaches rely solely on aggregated traffic counts or intersection-level flow data - reducing privacy risks - some recent methods incorporate detailed trajectory data to capture finer spatiotemporal dynamics (Essa and Sayed, 2020; Yazdani et al., 2023). Although these finer-grained inputs can improve RL-ATSC results, their collection and potential sharing among intersections still require careful consideration of how to protect the information of individual drivers. Implementing data anonymization and secure data sharing protocols can help mitigate these privacy concerns while still enabling advanced RL-ATSC methods to leverage detailed traffic data. Another potential issue in multi-agent reinforcement learning (MARL) is that sharing information between intersections can create a substantial communication burden (Wang et al., 2020, 2021). Consequently, there are an increasing number of studies that have employed Federated Reinforcement Learning (FRL) to ATSC (Wang et al., 2020; Fu and Di, 2023; Bao et al., 2023). FRL ensures vehicle privacy by keeping raw data local at each intersection and allowing each intersection to only share aggregated model parameters. It also reduces communication overhead by transmitting far less data compared to systems that require the exchange of detailed traffic information. In FRL for ATSC, the FedAvg (McMahan et al., 2017) algorithm is predominantly used (Ye et al., 2021; Fu and Di, 2023), allowing agents to send their model weights to the central server periodically and receive the averaged weights from other agents.

FRL has emerged as a promising approach to address privacy and communication challenges in MARL for ATSC. However, intersections in large cities often exhibit significant heterogeneity in traffic volumes, demand patterns, and road geometries. Furthermore, the mix of pedestrians, micromobility, and motor vehicles can vary significantly between different neighborhoods, reflecting various demands of traffic (Zhou and Zhu, 2007). On the supply side, traffic management strategies, such as highway ramp metering and tiered traffic signal systems, illustrate a hierarchical structure, with major and minor roads serving distinct functions in regulating the overall traffic flow (Han et al., 2020). A single, uniformly applied approach like FedAvg may struggle to account for these variations, potentially resulting in suboptimal performance in large-scale networks.

In this paper, we propose Hierarchical Federated Reinforcement Learning (HFRL) for ATSC. Our approach tackles the heterogeneity in traffic patterns, demands, and intersection layouts throughout a city by structuring learning hierarchically and sharing knowledge among intersections in a federated manner. Compared to conventional RL, which learns policies at a single intersection, and FRL, which aggregates models across distributed agents, HFRL introduces an additional hierarchical layer that coordinates local policies while still benefiting from federated updates.

### 1.1. Contribution

This is the first study to apply an HFRL framework to ATSC. To enhance existing FRL algorithms, we propose two new methods: FedFomoLight (an optimization-based approach) and FedClusterLight (a clusterbased approach). Both methods personalize local traffic light agents to accommodate the diverse conditions of different traffic environments. Our experiments on both synthetic and real-world traffic networks (New York City) show that this framework effectively groups agents according to variations in traffic demand and network topology. In particular, despite decentralized training, our approach surpasses centralized and classical FRL methods (e.g., FedAvg) in terms of travel time and waiting time. The key contributions of our work can be summarized as follows:

- Hierarchical Control: We propose an HFRL framework for ATSC, marking the first application of hierarchical federated reinforcement learning to traffic signal control, thereby opening new avenues for

adaptive traffic management. Our method addresses heterogeneity by allowing agents to form clusters or tiers that align with local traffic patterns and hierarchical road structures.
- High Accuracy Despite Decentralized Training: By introducing FedFomoLight and FedClusterLight, we personalize local agents within the HFRL framework to accommodate varying traffic conditions. Our methods achieve performance comparable to centralized approaches in small synthetic networks, and surpass centralized and classical FRL methods as network heterogeneity and scale increase, especially in real-world traffic networks.
- Interpretable Grouping Patterns: Our experiments reveal that the clustering and similarity metrics learned by the proposed method effectively capture patterns in both road topology and traffic demand distributions. This interpretability highlights the potential of HFRL for robust traffic control under low communication constraints.

## 2. RELATED WORKS

MARL represents the state-of-the-art in ATSC systems, as it enables multiple agents to learn and coordinate optimal traffic signal settings. Currently, federated learning (FL), a distributed and collaborative framework, has proven particularly suitable for ATSC due to its ability to leverage decentralized data while preserving privacy. Recently, the integration of FL and RL has further expanded the potential of ATSC by utilizing both collaborative model training and decision-making. This section summarizes existing research on MARL for ATSC, FL-based ATSC, and various HFL approaches that address training data heterogeneity.

### 2.1. MARL for Traffic Signal Control

RL is a branch of machine learning. In ATSC, RL-based methods do not depend on traffic models, but learn from past experience and adjust traffic signal phases according to global or local environments (Mo et al., 2022; Wang et al., 2024). MARL methods (Xu et al., 2021; Soleimany et al., 2023; Yu et al., 2023) surpass traditional single-agent approaches in urban ATSC by deploying individual agents at intersections to make decisions independently using local data. Typically, there are two types of MARL schemes: centralized and decentralized (Song et al., 2024; Wei et al., 2019; Wang et al., 2024). Centralized MARL uses a central controller to oversee the entire traffic network, making decisions for all traffic signals simultaneously. In contrast, decentralized MARL allows each traffic signal to operate as an independent agent, reducing communication overhead and adapting more effectively to dynamic conditions, making it ideal for largescale urban areas (Li et al., 2024; Mo et al., 2022; Zhang et al., 2024; Aslani et al., 2017; Wang et al., 2024).

### 2.2. Federated Learning and Traffic Signal Control

FL is a distributed collaborative learning framework that enables multiple agents to train a shared machine learning model without exchanging raw data, but by sharing models' weights. Initially introduced by Google (McMahan et al., 2017) to predict user text input on Android devices, FL uses local datasets on individual devices while maintaining data privacy and security. This approach is particularly advantageous in scenarios where privacy concerns and large-scale distributed systems are present, as it mitigates the need for central data pooling.

In the context of ATSC, FL offers significant improvements by enabling agents (e.g., traffic lights at different intersections) to collaborate and learn from shared experiences without requiring real-time data transfers. ATSC systems involve numerous intersections, each with unique traffic patterns, where real-time communication and the exchange of information between these agents are crucial to optimize traffic flow and reduce congestion. However, large-scale real-time communication can lead to significant overhead, which can impact the efficiency and scalability of the system. FL mitigates these challenges by enabling decentralized learning, thereby improving the scalability and robustness of MARL-based ATSC approaches.

Tab. 1 summarizes recent applications of FL frameworks integrated with MARL for TSC, highlighting key contributions, RL algorithms, and associated frameworks. These approaches aim to improve traffic
control by leveraging both FL's privacy-preserving benefits and the decentralized coordination of agents in complex traffic environments.

Table 1: Summary of papers about FL and ATSC
| Ref. | Key Contributions | RL Algorithms | Framework |
| :--- | :--- | :--- | :--- |
| Wang et al. (2020) | Introduces two MARL control modes and a FRL framework to solve the ATSC problem. It focuses on improving robustness and computational efficiency by distributing control across multiple agents, allowing local optimization at each intersection. | A2C | MARL with independent and joint control mode and FL |
| Ye et al. (2021) | Presents a cloud-based FRL framework that coordinates decentralized agent training for optimizing multi-intersection traffic control. Uses FL-like gradient aggregation and parameter sharing to enhance training convergence and enables knowledge sharing among agents. | A2C | MARL with FL |
| Hudson et al. (2022) | Introduces a SEAL framework to represent traffic conditions across diverse intersections and proposes a FRL approach for training traffic light decision-making policies. Improves the reward-communication trade-off, reducing communication costs by up to 36.24\% while maintaining only a 2.11\% performance decrease compared to centralized training. | PPO | MARL with FL |
| Fu and Di (2023) | Proposes an open-source simulation framework that integrates SUMO-Gym with Ray's Rllib for FRL to solve the ATSC problem. Introduces the first A3C-based FL framework for ATSC and tests the approach on real-world road networks, calibrating traffic volumes to analyze communication costs. | A3C | MARL with FL |
| Soleimany et al. (2023) | Introduces a hierarchical learning model to address scalability in traffic signal management. Uses profilization-based learning with FRL to process data locally at node and intersection levels, optimizing traffic flow while maintaining source-to-destination delays (SDDs) with deep RL. | DRL | RL on intersection level with FL on cloud level |
| Bao et al. (2023) | Proposes an FRL method for TSC. Introduces a unified state representation and action selection method to handle diverse intersection structures, using partial aggregation and fine-tuning to preserve local specificity. | DQN | Deep Reinforcement Learning with FL |


### 2.3. Heterogeneous Federated Learning

Existing FL approaches predominantly assume that all clients share a uniform network structure or similar data distributions. However, practical scenarios often exhibit substantial differences among clients in terms of data distributions, model structures, communication networks, and edge devices (Ye et al., 2023). Hierarchy naturally arises due to asymmetry in demand and supply. For instance, intersections near schools may experience different peak traffic hours compared to those near sports arenas. To address FL heterogeneity, several state-of-the-art methods have been proposed. These methods, known as HFL, are categorized into data-level, model-level, and server-level approaches(Ye et al., 2023). Among these approaches, it is crucial to identify one that can account for the heterogeneity of different intersections by dynamically grouping similar ones and training models that reflect their specific characteristics.

### 2.3.1. Data-level Methods

Data-level methods focus primarily on tasks related to data management, including data augmentation and anonymization techniques. Significant contributions in this area include (Li et al., 2020) (Li and Wang, 2019) (Yoon et al., 2021). While these efforts are aimed at mitigating statistical heterogeneity between clients and enhancing data privacy, they may not be ideally suited for grouping and training models that accurately reflect the unique characteristics of diverse datasets.

### 2.3.2. Model-level Methods

Model-level methods focus on operations designed specifically for the model layer, including sharing partial structures and model optimization. Recent research on $\Psi$-Net (Yu et al., 2022) and QAvg \& PAvg (Jin et al., 2022) optimizes policy performance in diverse environments without data sharing, although mainly for tabular methods. Per-FedAvg (Fallah et al., 2020) and FedPer (Arivazhagan et al., 2019) focus on personalized federated learning, primarily for supervised learning environments. Related work in FedFormer (Hebert et al., 2022) and the KT-pFL framework (Zhang et al., 2021) enhances personalization through innovative model structures but with potential limitations in direct policy updates.

### 2.3.3. Server-level Methods

Server-level methods focus on the central server's engagement, including tasks such as client selection, grouping, and coordination. Related works include deep reinforcement learning (DRL) on the heterogeneous training intensity assignment problem for FL (Zeng et al., 2023) and RL client grouping (Pang et al., 2021), where both focus on dynamic adjustment via RL. Other works include FedCor (Tang et al., 2022) and QAvg \& PAvg (Jin et al., 2022).

Cluster-based and optimization-based approaches further enhance client coordination and model personalization at the server-level. Cluster-based methods infer the heterogeneity of the data distribution using model information, assigning clients to clusters for model aggregation. Examples include research on Fed-CHAR \& FedCHAR-DC (Li et al., 2023), the Federated Multitask Learning (FMTL) framework (Sattler et al., 2020), and the Iterative Federated Clustering Algorithm (IFCA) (Ghosh et al., 2020). Other clustering methods, such as hierarchical clustering (Briggs et al., 2020), EM clustering (Long et al., 2023), and KMeans (Ghosh et al., 2019), help FL converge faster with lower communication costs. In optimizationbased approaches, client aggregation is often formulated as an integer programming problem to minimize objective functions. Such methods include Ditto (Li et al., 2021), the APPLE framework (Luo and Wu, 2022), and FedFomo (Zhang et al., 2020).

Typical HFL methods rely on static groupings of clients, assuming that their clusters remain fixed over time. However, in real-world ATSC scenarios, traffic conditions evolve, as do the interactions among roads and intersections. To address this gap, we propose a novel HFRL framework that learns to group road interactions dynamically based on ambient conditions. Specifically, we use clustering-based or optimization-based strategies to perform FedAvg independently within groups of intersections that share similar characteristics, while allowing these groups to adapt as traffic environments change. The resulting algorithms, FedFomoLight and FedClusterLight, dynamically adapt to evolving traffic environments.

The remainder of the paper is organized as follows. Sec. 3 introduces the definition of the ATSC problem in MARL. In Sec. 4, we detail the proposed framework and algorithms. Sec. 5 describes the experimental setup and presents both performance evaluations and a sensitivity analysis. Finally, Sec. 6 concludes this study.

| Notations | Definitions |
| :--- | :--- |
| $t$ | FL server training round |
| $\tau$ | local training round |
| $s$ | state |
| $S$ | state space |
| $a$ | action |
| $A$ | action space |
| $o$ | observation |
| $O$ | observation space |
| $o_{n}$ | lane occupancy for intersection $n$ |
| $q_{n}$ | queue length |
| $\bar{v}_{n}$ | average speed for intersection $n$ |
| $p h_{n}$ | ratio of the total phase length of each signal light type for intersection $n$ |
| $\gamma$ | discounted factor |
| $\pi$ | policy |
| $N$ | number of agents |
| $n$ | client $n$ in FL |
| $K$ | total number of clusters |
| $C$ | set of clusters |
| $\delta$ | TD error |
| $\alpha$ | learning rate |
| $A(s, a)$ | advantage function |
| $\phi$ | parameters of critic network |
| $\theta$ | parameters of actor network |
| $w$ | set of network parameters |
| $\mathcal{L}$ | FedFomo optimization objectives |
| $\rho$ | weights of candidate federated models |
| $V_{\phi}(s)$ | value function |
| $\pi_{\theta}$ | current policy |
| $D$ | global update rounds |

Table 2: Lists of Notations

## 3. PROBLEM STATEMENT

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-07.jpg?height=688&width=1599&top_left_y=503&top_left_x=238)
Figure 1: The proposed HFRL framework for ATSC.

Fig. 1 illustrates the proposed HFRL framework for ATSC. The left side represents the decentralized ATSC architecture, where traffic signals are managed independently by local agents. The right side highlights the hierarchical learning process implemented on a central server, which coordinates knowledge sharing across agents. A detailed explanation of this methodology is provided in Section 4.

Fig. 1 presents ATSC as a dynamic multi-agent traffic management strategy that optimizes signal timings in real time to alleviate congestion. In our configuration, an ATSC system is supported by edge computing devices and a central server, over a road traffic network with $N$ nodes. Urban road networks exhibit diverse and complex traffic conditions at multiple scales. A hierarchical approach to ATSC enables intersection-level strategies to handle localized dynamics while ensuring network-wide coordination.

### 3.1. MARL

MARL is a widely used approach for ATSC, as depicted on the left side of Fig. 1. MARL frameworks can be either distributed or centralized. In this work, we adopt a distributed framework where each traffic signal is controlled by an independent RL agent trained locally. Consequently, each traffic signal is managed by an individual RL agent that observes local traffic conditions (for example, queue lengths, speeds, and signal phases) and continually updates its policy based on a locally received reward. By operating in parallel and learning simultaneously, these agents can collectively optimize traffic flow across the network while requiring only limited communication overhead.

Formally, the ATSC on a road network problem is modeled as a Markov game defined by the tuple $(N, S, O, A, P, R, \gamma)$, where $N$ is the number of agents (intersections), and $S, O, A, P, R, \gamma$ denote the state space, joint observation space, action space, state transition functions, reward functions, and discount factor, respectively. Since each agent has only partially observability of the global state, the Markov game is formulated as a partially observable Markov decision process (POMDP). At each time step, each agent chooses an action based on its local policy, transitioning the environment to a new state, and generating a local reward. This cycle repeats until a terminal condition is reached, and agents refine their policies to maximize their individual rewards. However, such self-interested optimization may not directly lead to improved network-wide performance, which motivates our proposed HFRL framework in Sec. 3.2.

We define the state space, the action space, and the local reward function for each traffic light agent as follows:

1. State ( $S$ ). For a traffic light $n$ at round $\tau$, the local state includes lane occupancy ( $o_{n}^{\tau}$ ), queue length $\left(q_{n}^{\tau}\right)$, average speed $\left(\bar{u}_{n}^{\tau}\right)$, and the phase ratios $\left(p h_{n}^{\tau}\right)$ for the relevant signal phases (e.g., green, yellow, red). We follow part of the settings in Hudson's work (Hudson et al., 2022). Although traffic variables are aggregated across lanes, the inclusion of phase ratios preserves information about which lane groups are currently being served, allowing the agent to distinguish traffic conditions across different active phases.

Table 3: Summary of local state features
| Feature | Definition | Unit | Normalization | Aggregation Level |
| :--- | :--- | :--- | :--- | :--- |
| Lane Occupancy $\left(o_{n}^{\tau}\right)$ | Ratio of lane length occupied by vehicles across lanes controlled by traffic light $n$. | - | [0, 1] (inherently normalized) | Per signal (averaged over lanes) |
| Queue Length ( $q_{n}^{\tau}$ ) | Ratio of lane length occupied by halted vehicles (speed $\leq 0.1 \mathrm{~m} / \mathrm{s}$ ) across lanes controlled by traffic light $n$. | - | [0, 1] (inherently normalized) | Per signal (averaged over lanes) |
| Average Speed $\left(\bar{u}_{n}^{\tau}\right)$ | Average vehicle speed on lanes controlled by traffic light $n$. | m/s | Divided by road speed limit to [0,1] | Per signal (aggregated across lanes) |
| Phase Ratios ( $p h_{n}^{\tau}$ ) | Current-phase encoding. Ratio of signal colors (green, yellow, red) in the currently active phase of traffic light $n$. | - | [0,1] (per phase state) | Per signal (current phase) |

2. Action $(A)$. To ensure consistency across agents in the federated learning setting, we define a binary action space $a_{n}^{\tau} \in\{0,1\}$. Here, $a_{n}^{\tau}=1$ indicates that traffic light $n$ will attempt to switch to the next phase at round $\tau$, while $a_{n}^{\tau}=0$ means that it remains in its current phase. The phase sequence itself follows a fixed, pre-defined transition order that ensures non-conflicting traffic flows. When the agent selects the switch action, the system advances to the next phase in this preset cycle (e.g., green → yellow → red → green), subject to minimum and maximum timing constraints between transitions (Hudson et al., 2022).
3. Local Reward ( $R$ ). In a distributed framework, each traffic light agent receives an individual reward to reduce local congestion:
$$
R_{n}^{\tau}=-\left(o_{n}^{\tau}+q_{n}^{\tau}\right)^{2},
$$
where higher occupancy or halted queues at intersection $n$ lead to a more negative reward, encouraging the agent to alleviate congestion locally.

In RL, each agent additionally learns a value function $V_{\phi}(s)$ that estimates the expected discounted return when starting from state $s$ under the current policy $\pi_{\theta}$ :

$$
V\left(s^{\tau}\right)=\mathbb{E}_{l \sim \pi}\left[\sum_{m=0}^{\infty} \gamma^{m} R^{\tau+m} \mid s^{\tau}\right] .
$$

where $l$ denotes a trajectory generated by following the policy $\pi$.This value function serves as a baseline to reduce variance in policy updates and helps guide each agent toward actions that improve long-term performance.

The ATSC system follows a hierarchical MARL framework. At the lower level, each traffic signal agent directly interacts with vehicles at its intersection, making real-time decisions based on local traffic conditions. Edge device, positioned at the same level, collect intersection-specific data and train local models before
sharing updates with the central server. These edge devices then communicate their updates to a central server. At the upper level, the central server aggregates model parameters received from all edge devices, ensuring consistency and optimizing global traffic flow throughout the entire network. Consequently, the intersection-level agents manage local traffic interactions, the edge devices handle localized modeling and training, and the central server coordinates global optimization efforts. This structure effectively combines decentralized decision-making with centralized coordination for efficient urban traffic management.

### 3.2. FRL-A2C

MARL can be adapted to the federated learning to enhance privacy, reduce communication overhead, and facilitate coordinated learning among distributed agents. In this work, we employ synchronized FRL, where model weights are aggregated synchronously following local RL training. In the context of ATSC, MARL is responsible for optimizing the policy of each local agent using only local observations and rewards. By interacting with vehicles in its immediate vicinity, each traffic signal agent refines its control strategy (e.g., deciding when to switch phases) to maximize long-term performance measures such as reduced queue length or minimized travel delay. Meanwhile, FL coordinates knowledge sharing among these decentralized RL agents. Instead of transmitting raw observation data, agents exchange only their locally-trained model parameters with the central FL server. This arrangement reduces communication overhead and preserves data privacy, while still allowing each agent to benefit from updates derived from other intersections. As a result, FRL leverages both local exploration (through RL) and global knowledge aggregation (through FL), enabling more robust and scalable solutions for multi-agent traffic signal control.

We employ the Advantage Actor-Critic (A2C) approach in our federated RL framework. In each local training round $\tau$, each agent $n$ maintains a local model $w_{n}$, consisting of its Actor network parameters $\theta_{n}$ and Critic network parameters $\phi_{n}$ :

$$
w_{n}^{\tau}=\left(\theta_{n}^{\tau}, \phi_{n}^{\tau}\right) .
$$

In an FRL setup, a central FL server coordinates the training process among multiple clients (agents). Each client maintains a local model and interacts with its own environment to collect experience. The central FL server initializes a global model and distributes it to clients. Once clients receive this global model, they proceed to perform local RL updates based on their private data or environmental interactions.

### 3.2.1. Client Side

In FRL, each client $n \in \mathcal{N}=\{1, \ldots, N\}$ corresponds to a traffic light with local model parameters $w_{n}^{\tau}$ in the local round $\tau \in\{1, \ldots, \mathcal{T}\}$, where $\mathcal{T}$ denotes the total number of local interaction time steps within one communication round. At the start of each communication round, a central FL server distributes the current global model to a subset of these clients. Each client then trains its local model by optimizing a local reinforcement learning objective $\mathcal{R}_{n}\left(w_{n}^{\tau}\right)$, using data gathered from its own environment. Once training is complete, each client uploads its updated parameters to the server. The server aggregates these updates and redistributes the resulting global model for the next round. This process facilitates collaborative learning across multiple agents, reduces communication overhead, and preserves data privacy. In its simplest form, each agent's parameters may be updated as follows:

$$
w_{n}^{\tau+1} \leftarrow w_{n}^{\tau}-\eta \nabla R_{n}\left(w_{n}^{\tau}\right),
$$

where $\eta$ is the learning rate, and $\nabla R_{n}(\cdot)$ denotes the gradient based on the agent's local observations. In practice, the updates for each agent proceed as follows:

## Environment Interaction and Trajectory Collection:

Each agent interacts with its local environment for $\mathcal{T}$ rounds. During this phase, it collects trajectories of states, actions, and rewards:

$$
\left\{\left(s_{n}^{\tau}, a_{n}^{\tau}, R_{n}^{\tau}, s_{n}^{\tau+1}\right)\right\}_{\tau=1}^{\mathcal{T}} .
$$

Here, $s_{n}^{\tau}$ is the traffic state of agent $n$ at round $\tau, a_{n}^{\tau}$ is the selected action, and $R_{n}^{\tau}$ is the corresponding reward.

Value Target and Advantage Computation:
To compute the advantage function $A\left(s_{n}^{\tau}, a_{n}^{\tau}\right)$, A2C typically uses a $\mathcal{K}$-step return or a single-step temporal difference (TD) error. A common approach is:

$$
A\left(s_{n}^{\tau}, a_{n}^{\tau}\right)=\sum_{i=0}^{\mathcal{K}-1} \gamma^{i} R_{n}^{\tau+i}+\gamma^{\mathcal{K}} V_{\phi_{n}}\left(s_{n}^{\tau+\mathcal{K}}\right)-V_{\phi_{n}}\left(s_{n}^{\tau}\right),
$$

where $\gamma$ is the discount factor, and $V_{\phi_{n}}(\cdot)$ is the value function parameterized by $\phi_{n}$.
Critic Network Update (value function parameters $\phi_{n}$ ):

$$
\phi_{n}^{\tau+1} \leftarrow \phi_{n}^{\tau}+\eta A\left(s_{n}^{\tau}, a_{n}^{\tau}\right) \nabla_{\phi} V_{\phi}\left(s_{n}^{\tau}\right),
$$

where $A\left(s_{n}^{\tau}, a_{n}^{\tau}\right)$ is the advantage function, and $V_{\phi}\left(s_{n}^{\tau}\right)$ is the value function.
Actor Network Update (policy parameters $\theta_{n}$ ):

$$
\theta_{n}^{\tau+1} \leftarrow \theta_{n}^{\tau}+\eta \nabla_{\theta} \log \pi_{\theta}\left(a_{n}^{\tau} \mid s_{n}^{\tau}\right) A\left(s_{n}^{\tau}, a_{n}^{\tau}\right) .
$$

where $\pi_{\theta}$ is the policy function.
By iterating between these local A2C updates and global aggregations, the FRL framework enables a scalable and privacy-preserving approach to decentralized traffic light control.
3.2.2. Server Side

Once the local training of the round is complete, each agent $n$ sends its updated parameters $w_{n}^{t}$ of global round $t$ to the central FL server. In the following text, the superscript of $w$ denotes the round of global updates. The server then aggregates these parameters using the FedAvg rule:

$$
w^{t} \leftarrow \frac{1}{N} \sum_{n=1}^{N} w_{n}^{t} .
$$

The newly averaged model $w^{t}$ is then broadcast to the agents for the next round of local training, thereby iterating between local reinforcement learning and global model aggregation.

Although FedAvg is straightforward and communication efficient, it can struggle in complex, heterogeneous traffic networks. Simply averaging local models can reduce the ability to adapt to diverse intersection conditions and dynamic traffic flows, limiting the method's overall generalizability. Consequently, advanced HFRL frameworks have been proposed to address these shortcomings by introducing additional structural elements that better capture heterogeneity and enhance the overall learning performance in multi-agent ATSC. We provide detailed descriptions of the two proposed HFRL algorithms in the following section.
4. METHODOLOGY

Urban road networks inherently have hierarchical structures due to varying roles and traffic flow patterns across different intersections and road types. To effectively address this hierarchical nature, our proposed framework incorporates either personalized or cluster-based aggregation of local model parameters, explicitly accounting for model similarities and local performance.
4.1. Hierarchical FRL Algorithms

In the hierarchical FRL framework, each local model is trained within a MARL environment using only its local observations. Following a predefined number of local training rounds, a communication round begins during which each local model uploads its learned parameters and corresponding rewards to a central FL server. The server then applies one of two aggregation methods, as illustrated in Fig. 2:

- FedFomoLight: An optimization-based aggregation method where each local participant receives a personalized aggregated model. This model is generated using a weighted combination of other local models, where the weights depend on local performance rewards and model similarity.
- FedClusterLight: A clustering-based aggregation method where local models are first grouped into clusters. Then aggregation occurs within these clusters, allowing participants with similar traffic characteristics to benefit collectively.

After aggregation, each local model receives its updated federated model from the central FL server and proceeds with local training until convergence. In addition, both FedFomoLight and FedClusterLight evolve dynamically during the RL training process, allowing group assignments and aggregation strategies to adapt in response to the changing behaviors and performance of individual agents. Below, we focus primarily on server-side algorithms, specifically detailing our modifications to FRL, while assuming that all other configurations remain consistent between FedFomoLight and FedClusterLight.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-11.jpg?height=610&width=1597&top_left_y=1001&top_left_x=231)
Figure 2: Illustration of the proposed HFRL algorithms (FedFomoLight and FedClusterLight) within the dashed-line box, with one method applied during execution

### 4.2. FedFomoLight

We adapt the general FedFomo framework to MARL, resulting in the proposed FedFomoLight. Each client $n$ maintains a personalized objective aimed at maximizing its objective function $\mathcal{L}_{n}\left(w_{n}^{t}\right)$ given the current local model parameters $w_{n}^{t}$ in round $t$. The global optimization objective is then defined as finding the optimal set of local model parameters:

$$
\begin{gathered}
\mathcal{L}_{n}\left(w_{n}^{t}\right)=A\left(s_{n}^{t}, a_{n}^{t}\right) \nabla_{\phi} V_{\phi}\left(s_{n}^{t}\right)+\nabla_{\theta} \log \pi_{\theta}\left(a_{n}^{t} \mid s_{n}^{t}\right) A\left(s_{n}^{t}, a_{n}^{t}\right) \\
\left\{\left(w_{1}^{t}\right)^{*},\left(w_{2}^{t}\right)^{*} \ldots,\left(w_{|N|}^{t}\right)^{*}\right\}=\arg \min _{\left\{w_{n}^{t}\right\}_{n=1}^{|N|}} \sum_{n=1}^{|N|} \mathcal{L}_{n}\left(w_{n}^{t}\right)
\end{gathered}
$$

Thus, each agent strives to maximize its personalized RL objective $\mathcal{L}_{n}$, while still benefiting from collaborative updates provided by the federated framework. Formally, this MARL-adapted formulation parallels the supervised definition in the original FedFomo framework, but incorporates RL-specific objectives $\mathcal{L}_{n}$.

Consequently, FedFomoLight offers enhanced flexibility and personalized adaptation suitable for heterogeneous traffic scenarios compared to conventional FedAvg-style methods, without requiring the exchange of raw experience data among agents. A comprehensive overview of the proposed algorithm is provided in Alg. 1.

## Weight Optimization:

Unlike FedAvg, which assigns equal weight to all models (or weights them by local dataset size), for each agent $n$ FedFomoLight optimizes personalized importance $\boldsymbol{\rho}_{\boldsymbol{n}}=\left[\rho_{n 1}, \ldots, \rho_{n N}\right]$, where $\sum_{i=1}^{N} \rho_{n i}=1$ to improve the local RL objective $\mathcal{L}_{n}$. According to Equ. (9), the model deltas $w_{i}^{t}-w_{n}^{t-1}$ determine how much each client should adjust its local model parameters to optimize for $\mathcal{L}_{n}$. The steps we can take toward this objective are restricted by the fixed model parameters $w_{i}^{t}$ available at time $t$. For personalized or non-IID target distributions, we can iteratively solve for the optimal combination of client models using Equ. (10) after the deviation from $t$ to $t+1$ (Xiong et al., 2024).

$$
\begin{aligned}
& w_{n}^{t+1} \leftarrow w_{n}^{t-1}+\sum_{i=1}^{N} \rho_{n i}\left(w_{i}^{t}-w_{n}^{t-1}\right), \\
& w_{n}^{t+1} \leftarrow w_{n}^{t-1}-\alpha \mathbf{1}^{T} \nabla_{\boldsymbol{\rho}_{n}} \mathcal{L}_{n}\left(w_{n}^{t-1}\right),
\end{aligned}
$$

where $\alpha$ is a learning rate. By combining the updating method of model weights prior to the current state in Equ. (9) and Equ. (10), we obtain:

$$
\sum_{i=1}^{N} \rho_{n i}\left(w_{i}^{t}-w_{n}^{t-1}\right)=-\alpha \mathbf{1}^{T} \nabla_{\boldsymbol{\rho}_{n}} \mathcal{L}_{n}\left(w_{n}^{t-1}\right)
$$

To approximate $\frac{\partial}{\partial \rho_{n i}} \mathcal{L}_{n}\left(w_{n}^{t-1}\right)$, we employ a first-order Taylor expansion. Define:

$$
\varphi_{n i}\left(\rho_{n i}\right)=\rho_{n i} w_{i}^{t}+\left(1-\rho_{n i}\right) w_{n}^{t-1} .
$$

Evaluating $\mathcal{L}_{n}\left(\varphi_{n i}\left(\rho_{n i}\right)\right)$ near $\rho_{n i}=0$ and then setting $\rho_{n i}=1$ provides:

$$
\frac{\partial}{\partial \rho_{n i}} \mathcal{L}_{n}\left(w_{n}^{t-1}\right) \approx \mathcal{L}_{n}\left(w_{i}^{t}\right)-\mathcal{L}_{n}\left(w_{n}^{t-1}\right) .
$$

Substituting back into Equ. (11), we solve for $\rho_{n i}$ :

$$
\rho_{n i}=-\alpha \frac{\mathcal{L}_{n}\left(w_{i}^{t}\right)-\mathcal{L}_{n}\left(w_{n}^{t-1}\right)}{\left\|w_{i}^{t}-w_{n}^{t-1}\right\|} .
$$

Finally, we normalize each $\rho_{n i}^{*}$ to ensure non-negativity and that $\sum_{i} \rho_{n i}^{*}=1$ :

$$
\rho_{n i}^{*}=\frac{\max \left(\rho_{n i}, 0\right)}{\sum_{i} \max \left(\rho_{n i}, 0\right)} .
$$

## Weight Updates:

FedFomoLight learns a set of personalized importance $\left\{\rho_{n i}^{*}\right\}$ that control how each agent $i$ combines the model parameters of other agents $n$. Specifically, given a set of available federated model candidates $\left\{w_{i}^{t}\right\}$, agent $n$ updates its own model $w_{n}^{t+1}$ as:

$$
w_{n}^{t+1} \leftarrow w_{n}^{t-1}+\sum_{i=1}^{N} \rho_{n i}^{*}\left(w_{i}^{t}-w_{n}^{t-1}\right),
$$

where $t$ indexes the iteration or communication round. Because the same importance scheme $\left\{\rho_{n i}^{*}\right\}$ applies to both $\theta_{n}^{t}$ and $\phi_{n}^{t}$, FedFomoLight naturally handles the combined actor-critic model in a single federated update step.

By embedding the FedFomo objective into a multi-agent RL framework, FedFomoLight allows each local agent to tailor its Actor-Critic parameters to local conditions while still benefiting from shared knowledge.

```
Algorithm 1 FedFomoLight
    Initialize: For each agent \(n \in\{1, \ldots, N\}\), initialize local parameters \(w_{i}^{0}\)
    Set: Number of global rounds \(T\), local training steps per round \(\mathcal{T}\).
    for each global round \(t=1,2, \ldots, T\) do
        Local A2C Training:
        for each agent \(n\) in parallel do
            Run A2C locally for \(\mathcal{T}\) timesteps using \(w_{n}^{t-1}\).
            Obtain updated local parameters \(w_{n}^{t}\).
            Upload \(w_{n}^{t}\) to the central FL server.
        end for
        Importance Computation:
        Collect \(\left\{w_{1}^{t}, \ldots, w_{N}^{r}\right\}\).
        for each agent \(n\) do
            Let \(\boldsymbol{\rho}_{\boldsymbol{n}}=\left[\rho_{n 1}, \ldots, \rho_{n N}\right]\) be the importance vector for agent \(n\).
            for each agent \(n\) do
                Compute raw importance \(\rho_{n i}\) via Equ. (14)
            end for
            Normalize to ensure \(\rho_{n i} \geq 0\) and \(\sum_{i} \rho_{n i}=1\)
        end for
        Broadcast to Clusters:
        for each agent \(n\) do
            Update model parameters based on Equ. (16).
            Return updated \(w_{n}^{t}\) to agent \(n\).
        end for
    end for
```


### 4.3. FedClusterLight

We also apply a clustering-based approach, FedClusterLight, to address this problem, as illustrated on the left-hand side of Fig. 2. In round $t$, each client $n$ has local model parameters $w_{i}^{t}$. Although standard FRL typically assumes a single global reward or loss function, clustering-based approaches recognize that each client may belong to a subset of agents that share similar characteristics. We detail each step of FedClusterLight in the following section and in Alg. 2.

## Clustering-Based Federation

FedClusterLight builds on the idea that agents with similar model attributes, hyperparameters, or traffic patterns can be grouped together. After each local training session, a central FL server partitions agents into $K$ clusters $\left\{C_{(1)}, \ldots, C_{(K)}\right\}$ through a clustering algorithm such as K-means:

$$
\left\{C_{(1)}, \ldots, C_{(K)}\right\}=\operatorname{Kmeans}\left(\left\{w_{1}^{t}, \ldots, w_{|N|}^{t}\right\}\right) .
$$

Each cluster $C_{(k)}$ contains a subset of agents selected from the full set $\{1, \ldots, \mathrm{~N}\}$ that exhibit similarity in their parameters or other chosen attributes (for instance, traffic density levels, local observations, or state-action distributions).

## Within-Cluster Aggregation

After local training, each agent $n$ uploads its model $w_{n}^{t}$ to the server, which performs clustering (Eq. (17)). Once clusters are formed, each cluster $C_{(k)}$ executes a FedAvg-like update on its members:

$$
\bar{w}_{(k)}^{t}=\frac{1}{\left|C_{(k)}\right|} \sum_{i \in C_{(k)}} w_{i}^{t},
$$

yielding aggregated Actor and Critic parameters $\bar{w}_{(k)}^{t}$ for cluster $k$. This "cluster-level" model reflects the shared traffic characteristics of $C_{(k)}$.

## Broadcast Cluster-Specific Updates

Finally, each agent $n \in C_{(k)}$ receives the aggregated parameters:

$$
w_{n}^{t+1} \leftarrow \bar{w}_{(k)}^{t},
$$

and uses them as initialization for the next local training phase. This clustering-based process repeats for a specified number of global rounds $R$. In effect, agents within the same cluster share a common baseline model, while still adapting to local nuances through additional local A2C steps.

Unlike FedFomoLight, which assigns personalized weights to each foreign model, FedClusterLight operates at higher granularity by forming clusters of agents with similar attributes. All agents in a cluster receive the same aggregated parameters, simplifying computation but potentially forfeiting the finer personalization offered by FedFomoLight. Nonetheless, by aligning agents with broadly similar traffic conditions, FedClusterLight can be effective in large-scale scenarios where a purely personalized scheme may be overly complex or expensive to compute. Agents with similar phase structures, traffic demands, or parameter configurations naturally cluster together, improving learning stability and performance in heterogeneous traffic networks. Meanwhile, the method retains the communication benefits of traditional FedAvg, ensuring scalability for large multi-agent systems.

```
Algorithm 2 FedClusterLight
    Initialize: For each agent \(n \in\{1, \ldots, N\}\), initialize local Actor and Critic parameters \(w_{n}^{0}\).
    for each global round \(t=1,2, \ldots, T\) do
        Local Actor-Critic Training:
        for each agent \(n\) in parallel do
            Run A2C locally for \(\mathcal{T}\) timesteps using \(w_{n}^{t-1}\).
            Obtain updated local parameters \(w_{n}^{t}\).
            Upload \(w_{n}^{t}\) to the central FL server.
        end for
        Clustering Step:
        The server groups agents into \(K\) clusters \(\left\{C_{(1)}, \ldots, C_{(K)}\right\}\) based on similarity of parameters or other
        relevant attributes.
        Within-Cluster Aggregation:
        for each cluster \(C_{(k)}\) in \(\left\{C_{(1)}, \ldots, C_{(K)}\right\}\) do
            Update \(\bar{w}_{(k)}\) based on Equ. (18)
        end for
        Broadcast to Clusters:
        for each agent \(n\) do
            Determine the cluster \(k\) such that \(n \in C_{(k)}\).
            Broadcast the weights to the agents according to Equ. (19).
        end for
    end for
```


## 5. EXPERIMENTS

Experiments are conducted on a local workstation equipped with 14 Intel Xeon Processor E5-2690 v4 CPUs and an NVIDIA 2080 GPU with 8 GB memory in Ubuntu 20.04. The learning rate is 0.001 , the batch size is 3000 , the discount factor $\gamma$ is 0.95 , and the length of the roll-out fragment is 240 .

### 5.1. Experiment Set-up

We utilize Ray's RLlib to train the proposed HFRL methods and evaluate the final policies via simulation. The road networks are shown in Fig. 3: (1) Grid $3 \times 3$ (see Fig. 3a) (2) Grid $5 \times 5$ (see Fig. 3b); (3) Realworld (see Fig. 3c). For the 3 × 3 network, the primary east-west and north-south routes are designed as two-way, four-lane roads, while all other roads are two-way, two-lane roads; for the $5 \times 5$ network, the most central north-south and east-west routes are designed as two-way, six-lane roads, adjacent roads are two-way, four-lane roads, and the outermost roads are two-way, two-lane roads. The real-world network is the road networks near Columbia University generated from the OpenStreetMap ${ }^{1}$. For the Grid 3 × 3 and Grid 5 × 5 configurations, we designated the rightmost lane at each intersection as a mixed lane for straight-through and right-turn movements, allowing some vehicles to proceed through the intersection or turn right. The straight-through and right-turn ratios for these lanes are set at 90\% and 10\%, respectively. Regarding the traffic demand, the light demand is 200 vehicles per lane per hour, while the heavy demand is 400 vehicles per lane per hour. To build a more realistic simulation on the real-world network, we utilize two data sources to calibrate the simulation: TomTom data from the TomTom MOVE web portal ${ }^{2}$ and manually recorded traffic counts at intersections. We then used data from the TomTom dataset to define input flows at each edge intersection, as illustrated in Fig. 4. In addition, we collected real-world traffic data from several intersections over a one-hour period, and these data will also be incorporated into our traffic flow generation file.

We employ the A2C algorithm as the underlying reinforcement learning framework for our proposed HFRL method, with the detailed hyperparameter settings summarized in Tab. 5. A2C is selected because it offers a good balance between training stability and computational efficiency. As a synchronous version of the actor-critic framework, it updates policy and value networks simultaneously, allowing the agents to learn both optimal actions and accurate value estimates. This parallel structure reduces variance in policy gradients compared with purely policy-based methods and enables training stabilization, which is particularly beneficial in multi-agent traffic signal control environments.

Table 4: Simulation Configuration for HFRL Experiments
| Parameter | Value / Description |
| :--- | :--- |
| Simulation software | SUMO v1.19.0 |
| Episode duration | 1000 time steps |
| Total training episodes | 100 (Synthetic networks), 50 (Real-world network) |
| Road networks | Grid $3 \times 3$, Grid $5 \times 5$, Real-world |
| Lane configurations | See Fig. 3, lane length $=100 \mathrm{~m}$ |
| Mixed lane ratio (Grid) | 90\% straight, 10\% right-turn |
| Turning ratios (Real-world) | $\approx 80 \%$ straight, 15\% right-turn, 5\% left-turn |
| Traffic demand (light) | 200 veh/lane/hour |
| Traffic demand (heavy) | 400 veh/lane/hour |
| Phase structure | 4-phase plan: two opposing green phases with yellow transitions |
| Green phase duration | 42 s (per direction, subject to RL control) |
| Yellow phase duration | 3 s |
| Minimum green time | 4 s |
| Maximum green time | 120 s |
| Cluster number $K$ | 4 |
| Calibration data | TomTom MOVE + manual traffic counts |


Table 5: A2C Algorithm Hyperparameters

[^1]| Hyperparameter | Value |
| :--- | :--- |
| Framework | RLlib (Ray) |
| Policy network architecture | 2 fully connected layers, 256 units each, ReLU activation |
| Optimizer | Adam |
| Learning rate | $1 \times 10^{-4}$ |
| Discount factor $(\gamma)$ | 0.99 |
| Entropy coefficient | 0.01 |
| Value function coefficient | 0.5 |
| Rollout length | 20 steps |
| Batch size | 4,000 |
| Gradient clipping | 40.0 |
| Number of workers | 8 |
| Random seed | 42 |


![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-16.jpg?height=738&width=1531&top_left_y=962&top_left_x=254)
Figure 3: Illustrations of the synthetic road networks

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-17.jpg?height=514&width=1165&top_left_y=377&top_left_x=452)
Figure 4: (a) A map of the New York City area near Columbia University, generated from the speed info and coordinates from the TomTom dataset. (b) A detailed segment of an intersection near Columbia University, highlighting specific traffic attributes. The blue box in (b) provides details such as the segment ID, street name, speed limit, distance, functional road class (FRC), time set, average speed, sample size, and geospatial coordinates of the path. The "sample size" refers to the total number of vehicles recorded passing through a specific road segment during a predefined one-hour time period, aggregated across multiple days over a month.

5.1.1. Baseline

1. Centralized RL. In the centralized RL approach, a single policy network serves as a centralized controller that manages all intersections simultaneously. Each intersection periodically sends its local traffic observations to the central controller, which then processes the combined information from the entire network to determine coordinated signal actions for all intersections. Because the controller learns from global observations, it can achieve faster stabilization and more effective coordination across the network. However, this approach requires continuous communication between all intersections and the central controller, leading to significant communication overhead and high computational demand in large-scale systems.
2. Decentralized RL. Here, each intersection has its own independent RL agent that updates its parameters using only local observations. Although this reduces communication and scales better, lack of direct coordination can lead to suboptimal solutions in some scenarios.
3. FedAvg. In this federated learning method, agents at each intersection train local models using only their respective observations. After a fixed number of local training steps, these models are uploaded to a central FL server, which aggregates them by taking a weighted average of the parameters. Each local agent then downloads the aggregated (global) model and continues training on its local data, thereby iterating between local updates and global aggregation.

5.1.2. Performance Metrics

1. Travel Time. The travel time of vehicle $i$ is defined as
$$
T_{i}=t_{i}^{\text {arrival }}-t_{i}^{\text {departure }},
$$
where $t_{i}^{\text {departure }}$ and $t_{i}^{\text {arrival }}$ denote the departure and arrival times of vehicle $i$, respectively. The average travel time across all vehicles is then computed as
$$
\bar{T}=\frac{1}{N_{v}} \sum_{i=1}^{N_{v}} T_{i},
$$
where $N_{v}$ is the total number of vehicles. Note that in SUMO, the departure time corresponds to the time when a vehicle actually enters the network. Therefore, the computed travel time inherently includes departure delay caused by queueing, spillback, or upstream congestion, which is particularly relevant under high-demand conditions.

2. Waiting Time. The waiting time of vehicle $i$ is defined as the total time steps during which its speed $v_{i}(t)$ is below a small threshold, i.e.,
$$
W_{i}=\sum_{t} \mathbb{I}\left[v_{i}(t) \leq 0.1 \mathrm{~m} / \mathrm{s}\right],
$$
where $\mathbb{I}[\cdot]$ is the indicator function. The average waiting time across all vehicles is given by
$$
\bar{W}=\frac{1}{N_{v}} \sum_{i=1}^{N_{v}} W_{i} .
$$
Lower values of $\bar{T}$ and $\bar{W}$ indicate more efficient and coordinated traffic signal control.
3. Communication Cost. This is an estimated communication cost (Hudson et al., 2022) including: (1) transmitting critic and actor parameters from edge devices to the central server; (2) distributing these parameters from the central server back to the edge devices; (3) sending actions from edge devices to traffic lights; (4) relaying observations from traffic lights to edge devices; and (5) transmitting vehicle data from vehicles to the traffic lights.

Together, travel time and waiting time indicate the efficiency of the training strategy for traffic signal control, while communication cost quantifies the overhead required to coordinate agents in the system.

### 5.2. Synthetic Examples

We apply the proposed algorithms to synthetic networks, as shown in Fig. 3a and Fig. 3b. The results are analyzed in terms of travel time, waiting time, and clustering patterns.

### 5.2.1. Reward Stabilization

In Fig. 5 and 6, we compare three distinct training strategies across the Grid $3 \times 3$ synthetic network under different traffic demands. The figure demonstrates that the centralized RL generally achieves the highest rewards. This superior performance is attributed to its comprehensive access to the information from each agent. However, our focus will be on comparing performance metrics.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-18.jpg?height=599&width=1489&top_left_y=1704&top_left_x=290)
Figure 5: Reward curve on Grid $3 \times 3$

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-19.jpg?height=605&width=1478&top_left_y=381&top_left_x=295)
Figure 6: Reward curve on Grid $5 \times 5$

### 5.2.2. Performance Comparison

For the Grid 3 ×3 network, we present comparisons of travel time and waiting time among the proposed FedClusterLight, FedFomoLight, and baseline methods in Tab. 6. The results show that for the Grid $3 \times 3$ network under relatively low traffic demand, the centralized method outperforms both the decentralized and FedAvg methods. FedClusterLight achieves results close to those of FedAvg, while the proposed FedFomo-Light method ranks second only to the centralized approach. Overall, the centralized method achieves the best performance, surpassing all other baselines. Regarding waiting time, the general trend is consistent with that of travel time.
For the Grid $5 \times 5$ network, however, the trend differs. Under light traffic conditions, as shown in Tab. 6, FedFomoLight achieves the best performance, while FedClusterLight also outperforms the other methods. In heavy traffic conditions, the centralized method performs better than the proposed methods, benefiting from complete global observations and relatively low computational and communication overhead, which allows it to coordinate all intersections more effectively.

Table 6: Travel Time and Waiting Time for Different Algorithms on Various Networks
| Algorithm | Volume | $\mathbf{3} \times \mathbf{3}$ Network |  | 5×5 Network |  | Real-world Network |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | Travel ↓ | Waiting ↓ | Travel ↓ | Waiting ↓ | Travel ↓ | Waiting ↓ |
| FedFomoLight | Light | 53.53 | 10.87 | 82.23 | 17.04 | 144.73 | 34.20 |
|  | Heavy | 71.58 | 21.15 | 97.81 | 26.84 | / | / |
| FedClusterLight | Light | 57.90 | 12.85 | 83.44 | 17.81 | 148.70 | 36.62 |
|  | Heavy | 69.65 | 19.6 | 100.22 | 30.46 | / | / |
| FedAvg | Light | 58.57 | 13.42 | 85.77 | 18.36 | 157.41 | 37.16 |
|  | Heavy | 77.85 | 23.35 | 105.61 | 31.04 | / | / |
| Decentralized | Light | 57.18 | 12.46 | 87.23 | 23.40 | 643.75 | 501.38 |
|  | Heavy | 78.31 | 28.25 | 112.11 | 66.45 | / | / |
| Centralized | Light | 50.11 | 8.03 | 83.20 | 17.62 | 356.01 | 247.95 |
|  | Heavy | 69.32 | 19.53 | 96.08 | 24.85 | / | / |
| MPlight | Light | 62.39 | 80.41 | 119.83 | 30.60 | 710.27 | 210.09 |
|  | Heavy | 73.35 | 47.83 | 138.54 | 38.85 | / | / |
| Fixed time | Light | 86.75 | 17.37 | 150.19 | 96.11 | 767.12 | 311.05 |
|  | Heavy | 103.55 | 78.45 | 209.25 | 159.34 | / | / |
| Actuated | Light | 75.24 | 26.09 | 142.32 | 55.02 | 548.35 | 138.29 |
|  | Heavy | 99.45 | 34.57 | 176.83 | 100.98 | / | / |


We compare communication costs across different traffic networks under various traffic demand scenarios in Tab. 7 and Tab. 8. The centralized method typically requires uploading all local observations to a central server for computation, which leads to significantly higher communication costs. In contrast, FRL and the decentralized method generally maintain similarly low communication costs. FRL methods, due to the allowance for model information exchange, ensure more stable communication costs during training.

Table 7: Communication Cost on Grid $3 \times 3$.
| Methods | Grid $3 \times 3$ (Bytes) |  |
| :--- | :--- | :--- |
|  | Light Traffic Demand | Heavy Traffic Demand |
| FedFomoLight | 67337.19±429.06 | $113309.57 \pm 2480.82$ |
| FedClusterLight | $67660.77 \pm 720.60$ | $114201.89 \pm 2373.63$ |
| FedAvg | 67791.21± 693.72 | $114333.80 \pm 2594.93$ |
| Decentralized | $67665.12 \pm 927.51$ | $123520.54 \pm 3573.32$ |
| Centralized | 86504.45±1164.54 | $130151.65 \pm 4976.57$ |


Table 8: Communication Cost on Grid 5×5.
| Methods | Grid $5 \times 5$ (Bytes) |  |
| :--- | :--- | :--- |
|  | Light Traffic Demand | Heavy Traffic Demand |
| FedFomoLight | 191753.69±1617.01 | $279805.56 \pm 3316.91$ |
| FedClusterLight | $192239.33 \pm 1187.04$ | $279871.82 \pm 4698.67$ |
| FedAvg | $191341.04 \pm 1198.80$ | $279109.07 \pm 5050.98$ |
| Decentralized | $193707.06 \pm 2836.18$ | 320436.20±13598.34 |
| Centralized | $243402.81 \pm 1226.49$ | 326909.85±5983.36 |


We also report the average training time per epoch in Tab. 9. As shown in the table, the training time for distributed methods does not differ significantly from that of the centralized approach. In fact, the proposed methods achieve slightly lower training times due to their improved performance, which accelerates the stabilization of simulation trials. To further examine scalability, we conducted additional experiments on larger networks with 100 and 150 intersections on FedFomoLight. The average training time per epoch increases from approximately 550 s to 689.15 s as the number of intersections grows. As shown in Fig. 7, the training time increases approximately linearly with the number of intersections. This demonstrates that the proposed HFRL framework can scale to large networks while maintaining reasonable computational efficiency. Although communication and synchronization overhead inevitably grow with network size, the hierarchical grouping in FedFomoLight and FedClusterLight effectively mitigates these issues by limiting parameter aggregation within smaller clusters, rather than across all agents globally.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-21.jpg?height=758&width=1293&top_left_y=391&top_left_x=384)
Figure 7: Scalability of Training Time with Increasing Number of Intersections

Table 9: Average Training Time on each Epoch.
| Methods | Training Time Each Epoch (Seconds) |  |  |
| :--- | :--- | :--- | :--- |
|  | Grid $3 \times 3$ | Grid 5×5 | Cosmos |
| FedFomoLight | 71.8797 | 97.6731 | 156.6420 |
| FedClusterLight | 72.3310 | 99.0668 | 156.6511 |
| FedAvg | 71.3830 | 101.1719 | 159.7703 |
| Decentralized | 74.0686 | 99.8479 | 159.9270 |
| Centralized | 59.6006 | 87.8595 | 145.9587 |


### 5.2.3. Sensitivity Analysis

This analysis aims to examine the clustering effects of grouping patterns on local models. To this end, we simulated four traffic scenarios by adjusting traffic demand at different intersections and visualized the clustering results from the final round of HFRL. Specifically, this experiment was conducted on a 3 ×3 network. As illustrated in Fig. 8, traffic demand at certain network entrances was doubled, indicated by $2 V$, where $V$ is 300 vehicles per lane per hour. After training, we visualized the grouping distribution generated by FedClusterLight.The results clearly show that when traffic demand is doubled on certain roads, the corresponding intersections tend to cluster into the same group. For instance, in Fig.8(b), intersections A0 and C0 are grouped together. Similarly, in Fig.8(d), intersections B2 and B0 are assigned to the same group. In contrast, in Fig. 8(c), intersections C2 and A0, which are significantly distant from each other, are assigned to different groups. The sensitivity analysis explores the impact of varying traffic demands on the clustering behavior of local models within a 3 × 3 network. By simulating multiple traffic scenarios with adjusted demand levels at specific intersections, the analysis evaluates how changes in traffic demand influence the grouping patterns formed during the final round of training. This helps reveal the relationship between traffic dynamics and model clustering within the framework.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-22.jpg?height=1350&width=1302&top_left_y=379&top_left_x=375)
Figure 8: Cluster distribution under different traffic demand

Fig. 9 illustrates how the relative importance of different intersections changes during training. As training progresses, intersections located in adjacent or symmetric locations exhibit increasingly similar neural network parameters. This suggests that the road network topology (i.e., input traffic demand patterns) significantly influences the performance of our proposed method. Using the signal light network parameters of a 3 ×3 grid as an example, we selected the four most similar intersections for each intersection to illustrate our findings, as shown in Tab. 10. The results indicate that the intersections at the corners exhibit high similarity, while those located along the edges of the main road follow a similar pattern. In addition, the central intersection shows a strong resemblance to the nearest main road edge intersection.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-23.jpg?height=884&width=1633&top_left_y=381&top_left_x=215)
Figure 9: Importance evolves over training epochs under different scenarios: (a) A0, (b) B1, and (c) C1

Table 10: Top 4 similar intersections
| Intersection ID | Most Similar Intersections (Top 4) |
| :--- | :--- |
| A0 | A2, C0, C2, A1 |
| A1 | B0, C1, B2, C0 |
| A2 | A0, C2, C0, A1 |
| B0 | A1, C1, B2, C0 |
| B1 | B2, C1, B0, A1 |
| B2 | B2, C1, B0, A1 |
| C0 | A0, A1, C2, A2 |
| C1 | A1, B0, B2, B1 |
| C2 | A0, A2, C0, A1 |


We calculate similarity based on trained model weights and apply hierarchical clustering to identify two distinct agent groups, as shown in Fig. 10. We also track the training progression of FedClusterLight by computing local model similarity at each communication round and applying hierarchical clustering to the resulting similarity matrix. To clearly illustrate the evolution of grouping patterns, we select representative frames from key training stages (the 1st, 25th, 75th, and 100th epochs), as depicted in Fig. 10.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-24.jpg?height=500&width=1407&top_left_y=381&top_left_x=311)
Figure 10: Intersection grouping pattern for Grid 3 × 3

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-24.jpg?height=720&width=1444&top_left_y=1058&top_left_x=302)
Figure 11: Grouping pattern evolves over training epochs on Grid 3 × 3

### 5.3. Real-world Experiments

In addition to the synthetic examples, we also apply the proposed algorithms to real-world networks near Columbia University, as shown in Fig. 12. We configure the traffic demand using the methodology in Section 5.1 to calibrate the simulation. The results are analyzed in terms of travel time, waiting time, and clustering patterns.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-25.jpg?height=761&width=541&top_left_y=388&top_left_x=765)
Figure 12: Real-world experiment location

### 5.3.1. Reward Stabilization

Fig. 13 presents the reward stabilization curves. The training rewards of all algorithms reach a stable plateau within the fixed number of episodes, with only minor oscillations near the stabilized stage. Such small fluctuations are common in FRL due to heterogeneous local environments and asynchronous updates (Qi et al., 2021; Xie and Song, 2022; Emara et al., 2024). The decentralized method has the lowest reward. Our proposed methods outperform other methods in evaluation tests, as discussed in the next section.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-25.jpg?height=617&width=879&top_left_y=1558&top_left_x=594)
Figure 13: Reward for real-world experiments

### 5.3.2. Performance Comparison

Tab. 6 shows the average travel and waiting time in a real-world traffic network, where FedFomoLight achieves the best performance with both metrics. FedClusterLight and FedAvg perform similarly, slightly worse than FedFomoLight, but still significantly better than the other methods. In contrast, the decentralized method performs the worst, exhibiting the highest travel time, while the centralized method also performs poorly. The results indicate that although the proposed methods may not surpass the centralized
framework in synthetic networks, they exhibit significantly better performance in real-world networks. This is likely due to the complexity of real-world networks, where the centralized method may not effectively capture the diverse characteristics of intersections within the hierarchical structure. Tab. 11 presents the estimated communication cost, calculated using the method in Sec. 5.1.2. The results presented in the Tab. 11 demonstrate that our proposed algorithms, FedClusterLight and FedFomoLight, achieve relatively lower communication costs than the centralized method and FedAvg. Although the decentralized method eliminates the need for communication with a central server, it performs worse than the other methods in real-world settings, as shown in Table 6. As a result, more vehicles remain active on the road, leading to non-negligible communication overhead. This outcome differs from the synthetic experiments, in which the decentralized method exhibits competitive performance and correspondingly lower communication costs.

Table 11: Communication Cost for Real-world Grid.
| Methods | Real-world Network (Bytes) |
| :--- | :--- |
| FedFomoLight | 367212.35±10175.66 |
| FedClusterLight | $370573.72 \pm 11440.88$ |
| FedAvg | $370943.27 \pm 9614.38$ |
| Decentralized | $594852.79 \pm 25315.81$ |
| Centralized | $446646.21 \pm 15198.33$ |


### 5.3.3. Sensitivity Analysis

We conducted a sensitivity analysis on the real-world network and clarified how to select the best $K$ for different networks. Fig. 14 shows the cluster distributions produced by FedClusterLight after training with different numbers of clusters. The results indicate that FedClusterLight can capture adjacency relationships between certain intersections. The main groups remain quite stable across different $K$ values, such as intersections at the corners or those on the main road. As $K$ increases, some new groups may emerge, which aligns with our intuition. To select the optimal $K$ for training, we conducted a preliminary experiment, as shown in Fig. 15, which indicates that the algorithm achieves its best performance when $K=4$.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-26.jpg?height=656&width=1604&top_left_y=1690&top_left_x=233)
Figure 14: Cluster Patterns of FedClusterLight in the Real-World Network with Different $K$

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-27.jpg?height=694&width=1122&top_left_y=393&top_left_x=475)
Figure 15: Reward Curve of FedClusterLight with Different Numbers of Clusters $K$

Fig. 16 presents the hierarchical clustering results of FedFomoLight after training, obtained from a parameter-compression-based matrix. FedFomoLight identifies correlations between model parameters and the traffic network topology, grouping intersection agents accordingly. Cluster group 1 (Fig. 16b) includes intersections along Amsterdam Avenue and Manhattan Avenue. Cluster Group 2 (Fig. 16c) consists of intersections along Broadway, while Cluster Group 3 (Fig. 16b) represents the intersection at the network's corner. Additionally, we randomly selected three intersections and visualized their six most similar counterparts. The results indicate that FedFomoLight captures adjacency relationships among intersections and highlight similarities in their structural features.

![](https://cdn.mathpix.com/cropped/ff20fa75-5e13-444a-a99a-4cfa301e4eb0-27.jpg?height=665&width=1544&top_left_y=1592&top_left_x=263)
Figure 16: Cluster distribution of FedFomoLight in real-world network

## 6. CONCLUSION

This paper introduces an HFRL framework for ATSC, addressing the heterogeneity challenges commonly encountered in large traffic networks using FRL. By integrating hierarchical personalization into FRL,
intersections with similar traffic characteristics can share model parameters more effectively, enhancing traffic signal coordination under diverse conditions.
We propose two methods, FedFomoLight and FedClusterLight, to show how personalized aggregation and clustering improve performance over standard federated methods (e.g., FedAvg) and both centralized and decentralized MARL baselines. Experimental evaluations on both synthetic (3×3 and 5 ×5 grid) and realworld road networks show that these HFRL approaches significantly reduce travel times and waiting times compared to decentralized or globally aggregated baselines, especially in real-world settings. Further analysis reveals that the grouping patterns of FedFomoLight and FedClusterLight strongly correlate with network topology and traffic demand distribution, highlighting their adaptability to heterogeneity.
These results demonstrate the practical benefits of HFRLs: reduced communication overhead, improved scalability for large-scale urban systems, and greater flexibility in handling diverse traffic conditions. Future studies could incorporate the following directions:

(1) Extend the framework to consider additional road users, such as pedestrians at signalized intersections. High pedestrian volumes in urban areas necessitate their inclusion in traffic signal control.
(2) Incorporate additional hierarchical layers (e.g., subregional or corridor-level coordination) into the HFRL framework. This could enhance effectiveness in large-scale traffic networks.
(3) Develop methods to handle sudden disruptions (e.g., road closures, accidents, extreme weather) and enhance model robustness and resilience in atypical scenarios. This helps prevent disruptions at one intersection from negatively impacting the performance of the overall system.
(4) Incorporate fairness-aware learning objectives into the HFRL framework. Future studies could design reward functions or aggregation strategies that ensure intersections receive equally effective models, preventing systematic bias where certain locations experience persistently longer delays.

## Acknowledgments

This work is sponsored by NSF CPS-2038984 and NSF ERC-2133516.

## References

New York Post, NYC Ranked World's Most Congested City Again: Inrix, https://nypost.com/2024/06/26/us-news/ nyc-ranked-worlds-most-congested-city-again-inrix/?utm_source=chatgpt.com, 2024. Accessed: 13 January 2025.
R. Mohebifard, S. B. Al Islam, A. Hajbabaie, Cooperative traffic signal and perimeter control in semi-connected urban-street networks, Transportation Research Part C: Emerging Technologies 104 (2019) 408-427.
R. Mohebifard, A. Hajbabaie, Optimal network-level traffic signal control: A benders decomposition-based solution algorithm, Transportation Research Part B: Methodological 121 (2019) 252-274.
Y. Yin, S. Shen, Y. Feng, X. Fei, X. Yu, X. Wang, T. Mi, Real-time Distributed Optimization of Traffic Signal Timing, Technical Report, 2023.
Z. Zheng, K. An, Z. Su, N. Zheng, W. Ma, Integrated optimization model of lane function and signal control for tandem intersections, Transportation Research Record 2678 (2024) 2209-2223.
W. Li, T. Zhu, Y. Feng, A cooperative perception based adaptive signal control under early deployment of connected and automated vehicles, Transportation Research Part C: Emerging Technologies 169 (2024) 104860.
Z. Mo, W. Li, Y. Fu, K. Ruan, X. Di, Cvlight: Decentralized learning for adaptive traffic signal control with connected vehicles, Transportation Research Part C: Emerging Technologies 141 (2022) 103728. URL: https://www.sciencedirect. com/science/article/pii/S0968090X22001644. doi:https://doi.org/10.1016/j.trc.2022.103728.
K. Zhang, Z. Cui, W. Ma, A survey on reinforcement learning-based control for signalized intersections with connected automated vehicles, Transport Reviews 44 (2024) 1187-1208.
M. Aslani, M. S. Mesgari, M. Wiering, Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disruption events, Transportation Research Part C: Emerging Technologies 85 (2017) 732-752.
T. Wang, Z. Zhu, J. Zhang, J. Tian, W. Zhang, A large-scale traffic signal control algorithm based on multi-layer graph deep reinforcement learning, Transportation Research Part C: Emerging Technologies 162 (2024) 104582.
H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, Z. Li, Presslight: Learning max pressure control to coordinate traffic signals in arterial network, in: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 1290-1298.
X. Wang, Z. Ning, M. Zhou, X. Hu, L. Wang, Y. Zhang, F. R. Yu, B. Hu, Privacy-preserving content dissemination for vehicular social networks: Challenges and solutions, IEEE Communications Surveys \& Tutorials 21 (2018) 1314-1345.
M. Essa, T. Sayed, Self-learning adaptive traffic signal control for real-time safety optimization, Accident Analysis \& Prevention 146 (2020) 105713.
M. Yazdani, M. Sarvi, S. A. Bagloee, N. Nassir, J. Price, H. Parineh, Intelligent vehicle pedestrian light (ivpl): A deep reinforcement learning approach for traffic signal control, Transportation research part C: emerging technologies 149 (2023) 103991.
X. Wang, L. Ke, Z. Qiao, X. Chai, Large-scale traffic signal control using a novel multiagent reinforcement learning, IEEE transactions on cybernetics 51 (2020) 174-187.
T. Wang, J. Cao, A. Hussain, Adaptive traffic signal control for large-scale scenario with cooperative group-based multi-agent reinforcement learning, Transportation research part C: emerging technologies 125 (2021) 103046.
T. Wang, T. Liang, J. Li, W. Zhang, Y. Zhang, Y. Lin, Adaptive traffic signal control using distributed marl and federated learning, in: 2020 IEEE 20th International Conference on Communication Technology (ICCT), IEEE, 2020, pp. 1242-1248.
Y. Fu, X. Di, Federated reinforcement learning for adaptive traffic signal control: A case study in new york city, in: 2023 IEEE 26th International Conference on Intelligent Transportation Systems (ITSC), IEEE, 2023, pp. 5738-5743.
J. Bao, C. Wu, Y. Lin, L. Zhong, X. Chen, R. Yin, A scalable approach to optimize traffic signal control with federated reinforcement learning, Scientific Reports 13 (2023) 19184.
B. McMahan, E. Moore, D. Ramage, S. Hampson, B. A. y Arcas, Communication-efficient learning of deep networks from decentralized data, in: Artificial intelligence and statistics, PMLR, 2017, pp. 1273-1282.
Y. Ye, W. Zhao, T. Wei, S. Hu, M. Chen, Fedlight: Federated reinforcement learning for autonomous multi-intersection traffic signal control, in: 2021 58th ACM/IEEE Design Automation Conference (DAC), IEEE, 2021, pp. 847-852.
J. Zhou, Z. Zhu, Hierarchy analysis and strategies on the imbalance between supply and demand of urban traffic, Journal of Transportation Systems Engineering and Information Technology 7 (2007) 24-29.
Y. Han, M. Ramezani, A. Hegyi, Y. Yuan, S. Hoogendoorn, Hierarchical ramp metering in freeways: An aggregated modeling and control approach, Transportation research part C: emerging technologies 110 (2020) 1-19.
B. Xu, Y. Wang, Z. Wang, H. Jia, Z. Lu, Hierarchically and cooperatively learning traffic signal control, in: Proceedings of the AAAI Conference on Artificial Intelligence, volume 35, 2021, pp. 669-677.
A. Soleimany, Y. Farhang, A. Babazadeh Sangar, Hierarchical federated learning model for traffic light management in future smart, International Journal of Nonlinear Analysis and Applications 14 (2023) 175-186.
J. Yu, P.-A. Laharotte, Y. Han, L. Leclercq, Decentralized signal control for multi-modal traffic network: A deep reinforcement learning approach, Transportation Research Part C: Emerging Technologies 154 (2023) 104281.
X. B. Song, B. Zhou, D. Ma, Cooperative traffic signal control through a counterfactual multi-agent deep actor critic approach, Transportation Research Part C: Emerging Technologies 160 (2024) 104528.
N. Hudson, P. Oza, H. Khamfroush, T. Chantem, Smart edge-enabled traffic light control: Improving reward-communication trade-offs with federated reinforcement learning, in: 2022 IEEE International Conference on Smart Computing (SMART-COMP), IEEE, 2022, pp. 40-47.
M. Ye, X. Fang, B. Du, P. C. Yuen, D. Tao, Heterogeneous federated learning: State-of-the-art and research challenges, ACM Computing Surveys 56 (2023) 1-44.
T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, V. Smith, Federated optimization in heterogeneous networks, Proceedings of Machine learning and systems 2 (2020) 429-450.
D. Li, J. Wang, Fedmd: Heterogenous federated learning via model distillation, arXiv preprint arXiv:1910.03581 (2019).
T. Yoon, S. Shin, S. J. Hwang, E. Yang, Fedmix: Approximation of mixup under mean augmented federated learning, arXiv preprint arXiv:2107.00233 (2021).
F. Yu, W. Zhang, Z. Qin, Z. Xu, D. Wang, C. Liu, Z. Tian, X. Chen, Heterogeneous federated learning, 2022. arXiv:2008.06767.
H. Jin, Y. Peng, W. Yang, S. Wang, Z. Zhang, Federated reinforcement learning with environment heterogeneity, 2022. arXiv:2204.02634.
A. Fallah, A. Mokhtari, A. Ozdaglar, Personalized federated learning: A meta-learning approach, 2020. arXiv:2002.07948.
M. G. Arivazhagan, V. Aggarwal, A. K. Singh, S. Choudhary, Federated learning with personalization layers, 2019. arXiv:1912.00818.
L. Hebert, L. Golab, P. Poupart, R. Cohen, Fedformer: Contextual federation with attention in reinforcement learning, arXiv preprint arXiv:2205.13697 (2022).
J. Zhang, S. Guo, X. Ma, H. Wang, W. Xu, F. Wu, Parameterized knowledge transfer for personalized federated learning, 2021. arXiv:2111.02862.
M. Zeng, X. Wang, W. Pan, P. Zhou, Heterogeneous training intensity for federated learning: A deep reinforcement learning approach, IEEE Transactions on Network Science and Engineering 10 (2023) 990-1002. doi:10.1109/TNSE.2022.3225444.
J. Pang, Y. Huang, Z. Xie, Q. Han, Z. Cai, Realizing the heterogeneity: A self-organized federated learning framework for iot, IEEE Internet of Things Journal 8 (2021) 3088-3098. doi:10.1109/JIOT.2020.3007662.
M. Tang, X. Ning, Y. Wang, J. Sun, Y. Wang, H. Li, Y. Chen, Fedcor: Correlation-based active client selection strategy for heterogeneous federated learning, 2022. arXiv:2103.13822.
Y. Li, X. Wang, L. An, Hierarchical clustering-based personalized federated learning for robust and fair human activity recognition, Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies 7 (2023) 1-38.
F. Sattler, K.-R. Müller, W. Samek, Clustered federated learning: Model-agnostic distributed multitask optimization under privacy constraints, IEEE transactions on neural networks and learning systems 32 (2020) 3710-3722.
A. Ghosh, J. Chung, D. Yin, K. Ramchandran, An efficient framework for clustered federated learning, Advances in Neural Information Processing Systems 33 (2020) 19586-19597.

C. Briggs, Z. Fan, P. Andras, Federated learning with hierarchical clustering of local updates to improve training on non-iid data, in: 2020 International Joint Conference on Neural Networks (IJCNN), IEEE, 2020, pp. 1-9.
G. Long, M. Xie, T. Shen, T. Zhou, X. Wang, J. Jiang, Multi-center federated learning: clients clustering for better personalization, World Wide Web 26 (2023) 481-500.
A. Ghosh, J. Hong, D. Yin, K. Ramchandran, Robust federated learning in a heterogeneous environment, arXiv preprint arXiv:1906.06629 (2019).
T. Li, S. Hu, A. Beirami, V. Smith, Ditto: Fair and robust federated learning through personalization, in: International conference on machine learning, PMLR, 2021, pp. 6357-6368.
J. Luo, S. Wu, Adapt to adaptation: Learning personalization for cross-silo federated learning, in: IJCAI: proceedings of the conference, volume 2022, NIH Public Access, 2022, p. 2166.
M. Zhang, K. Sapra, S. Fidler, S. Yeung, J. M. Alvarez, Personalized federated learning with first order model optimization, arXiv preprint arXiv:2012.08565 (2020).
W. Xiong, Q. Liu, F. Li, B. Wang, F. Zhu, Personalized federated reinforcement learning: Balancing personalization and experience sharing via distance constraint, Expert Systems with Applications 238 (2024) 122290.
J. Qi, S. Zhou, X. Lei, Z. Zheng, Federated reinforcement learning: Techniques, applications, and open challenges, arXiv preprint arXiv:2108.11887 (2021). URL: https://arxiv.org/abs/2108.11887.
Z. Xie, S. Song, Fedkl: Tackling data heterogeneity in federated reinforcement learning by penalizing kl divergence, arXiv preprint arXiv:2204.08125 (2022). URL: https://arxiv.org/abs/2204.08125.
A. Emara, A. Fahim, H. Hassanein, Cascade: Enhancing reinforcement learning with curriculum for federated reinforcement learning, in: IEEE INFOCOM 2024 - IEEE Conference on Computer Communications, IEEE, 2024, pp. 1-10. URL: https://iqua.ece.toronto.edu/papers/emara-infocom24-fogml.pdf.

[^0]:    *Corresponding author. Tel.: +1 212853 0435;
    Email address: sharon.di@columbia.edu (Xuan Di)

[^1]:    ${ }^{1}$ https://www.openstreetmap.org, (C) OpenStreetMap.
    ${ }^{2}$ https://move.tomtom.com, (C) TomTom API.

