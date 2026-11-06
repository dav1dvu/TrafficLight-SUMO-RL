# Learning Decentralized Traffic Signal Controllers with Multi-Agent Graph Reinforcement Learning 

Yao Zhang, Zhiwen Yu, Senior Member, IEEE, Jun Zhang, Fellow, IEEE, Liang Wang, Tom H. Luan, Senior Member, IEEE, Bin Guo, Senior Member, IEEE, Chau Yuen, Fellow, IEEE


#### Abstract

This paper considers optimal traffic signal control in smart cities, which has been taken as a complex networked system control problem. Given the interacting dynamics among traffic lights and road networks, attaining controller adaptivity and scalability stands out as a primary challenge. Capturing the spatial-temporal correlation among traffic lights under the framework of Multi-Agent Reinforcement Learning (MARL) is a promising solution. Nevertheless, existing MARL algorithms ignore effective information aggregation which is fundamental for improving the learning capacity of decentralized agents. In this paper, we design a new decentralized control architecture with improved environmental observability to capture the spatialtemporal correlation. Specifically, we first develop a topologyaware information aggregation strategy to extract correlationrelated information from unstructured data gathered in the road network. Particularly, we transfer the road network topology into a graph shift operator by forming a diffusion process on the topology, which subsequently facilitates the construction of graph signals. A diffusion convolution module is developed, forming a new MARL algorithm, which endows agents with the capabilities of graph learning. Extensive experiments based on both synthetic and real-world datasets verify that our proposal outperforms existing decentralized algorithms.


Index Terms-Intelligent Transportation Systems, Traffic Signal Control, MARL, Graph Learning

## I. Introduction

With the growth of population and urbanization, car parc is steadily increasing all over the world. By 2021, the car parc of China has been raised over 1.9 times as against ten years ago [1]. As a consequence, traffic congestion becomes a severe social problem in metropolises, inevitably incurring severe Carbon Dioxide (CO2) emissions and traffic crashes. Controlling traffic signals adaptively is a straightforward way to reduce traffic congestion. However, it is oftentimes difficult for control policies to be adaptive and scaled up in complex traffic environments because of the dynamic correlation among traffic lights. To address such difficulties, traditional methods mainly focus on heuristic decision-making algorithms based on mathematical optimization for coordinated signaling

[^0]control [2]-[6]. However, those approaches are hard to deploy widely since they require computation-complex decisionmaking processes and ideal assumptions, which make them usually fall into local optima of decisions.

Reinforcement Learning (RL) has recently shown excellent performance in a wide spectrum of practical scenarios, such as autonomous driving [7], Unmanned Aerial Vehicle (UAV) navigation [8], and video games [9]. These advances motivate researchers to develop RL-based policies for adaptive traffic signal control [10]. RL requires the formulation of a Markov Decision Process (MDP) for sequential decision-making tasks and fits parametric models to map the relationship between environmental observations and actions. By characterizing the models with Deep Neural Networks (DNNs), Deep Reinforcement Learning (DRL) with enhanced fitting performance can be used to solve complex decision-making problems. Nevertheless, when both the state space and action space scale up, the learning capabilities of DRL agents will be limited due to the curse of dimensionality. MARL is regarded as a potential alternative for networked system control problems since it learns coordinated control policies from interacting dynamics among agents [11]. In this work, we aim to develop a new MARL algorithm for decentralized traffic signal control.

Considering the learning capacity of MARL in traffic signal control refers to the abilities of agents to acquire decisionmaking skills for making optimal signal control actions. The problem of how to improve the learning capacity has been studied under the assumptions of a global reward and limited communications, e.g., [12]-[16]. Specifically, the modular Q-learning principle in MARL is applied in [12], [13] to formulate traffic signal control policies. Their common goal is to capture the spatial correlation among traffic lights through a decomposable Q-function. In [12], a global goal is optimized by sharing global state information among agents while El-Tantawy et. al [13] focus more on neighboring coordination to facilitate each agent in learning a joint control policy with its neighboring agents.

In MARL, information exchange plays a fundamental role in improving agent cooperation, which accordingly determines the learning capacity of agents. Considering the time-varying characteristics of traffic flow, recent studies, e.g., [14], [15], [17], investigate different information aggregation strategies in MARL. Specifically, based on a Multi-Agent Advantage Actor-Critic (MA2C) framework, Chu et. al [14] propose a spatially discounted information aggregation method, which captures the diverse impact of agents with different distances using a discount factor. This method scales down information

![](https://cdn.mathpix.com/cropped/91b0d1f0-4382-418d-a6be-7fe6c33247d8-02.jpg?height=563&width=1371&top_left_y=202&top_left_x=378)
Fig. 1: Illustration of a decentralized traffic signal control system. MARL is used to deal with the challenges stemming from partial observation and non-stationary while efficiently capturing spatial-temporal correlations.

of the agents with less effect. To aggregate information in a hierarchical way, Tan et. al [17] divide agents into different roles, i.e., a centralized agent and multiple regional agents. Each regional agent updates a local control policy based on regional observations while the central agent collects information from those regional agents and subsequently generates global actions. Similarly, a hierarchical information aggregation architecture is investigated in [15] for an edge-assisted Internet-of-Vehicles (IoV) system. After evaluating the impact of vehicular communications on information aggregation quality, a theoretical optima proof is provided in [15] for the proposed MARL algorithm. Those information aggregation methods focus on the impact of spatial correlation on the learning capacity of agents. Though promising, they ignore a pivotal property that the importance of spatial correlation among agents is not invariant over time. Therefore, the problem of how to capture the spatial correlation among other agents remains unexplored.

In this work, we consider the decentralized control structure for traffic signal control, as shown in Fig. 1. Decentralized control is suitable for multi-agent networked control systems since it allows individual learning of agents and alleviates the impact of interacting dynamics by executing coordinated behaviors of agents. When formulating the decentralized control architecture, we focus on how to augment information aggregation on each individual agent and enable the learned policies to capture the spatial and temporal correlation from other agents in an effective way.

Notably, the underlying topology of traffic lights provides a directed graph that reflects the interacting relationships among agents. The traffic flow transverses over the graph, which constitutes unstructured data that determines the spatial correlation among traffic lights. In addition, the spatial correlation among agents is naturally dynamic, i.e., the importance of neighboring agents for the current agent is time-varying. Capturing the diverse and time-varying importance of agents is conducive to achieving adaptive traffic signal control. Therefore, we propose a graph-based strategy to accomplish topology-aware information aggregation from unstructured data by developing a Stochastic Aggregation Graph Neural Network (SA-GNN).

After aggregating information and constructing graph signals, the second problem is to capture the temporal correlation of traffic flow at individual agents and then learn decentralized control policies constrained by coordinated agent behaviors. We resort to a MARL framework and develop a diffusion convolution module based on Gated Recurrent Units (GRU) [18]. Therefore, a new MARL framework that achieves graph learning on aggregated information for decentralized control systems is formed. Particularly, SA-GNN supports information sharing among agents in an asynchronous way. As such, the learned policy at each agent is invariant to system sizes so that system scalability is guaranteed. In essence, traffic signal control is taken as a decentralized and asynchronous decisionmaking problem in the new MARL framework.

The contributions of this work include three-fold:

- To achieve adaptive traffic signal control, we design a new decentralized control architecture that captures the spatial and temporal correlation among agents with interacting dynamics caused by traffic flow. As far as we know, this is the first work that exploits diffusion convolution in MARL for the networked system control problem. We shed light on the excellent learning capacity of Multi-Agent Graph Reinforcement Learning in extracting correlation-related information and capturing the stochastic correlation from unstructured signals.
- Technically, we develop a topology-aware information aggregation strategy by characterizing the stochastic correlation among agents as a diffusion process, which provides a recursive way to effectively improve the information acquisition of agents with limited communications. Under the framework of Multi-Agent Graph Reinforcement Learning, a new MARL algorithm is formulated. It not only achieves adaptive feature learning but also makes the learned policies scalable to traffic systems with different scales.
- We conduct extensive experiments to evaluate the performance of the proposed MARL algorithm. The evaluation results based on both real-world and synthetic traffic

datasets verify that it improves the learning capacity of agents, control efficiency of traffic systems, and travel experiences of drivers compared with state-of-the-art algorithms.

## II. Related Works And Motivation

In this section, we introduce the related works on learningbased traffic signal control and then illustrate the motivation of our work.

For traffic signal control problems, the traditional optimization-based approach relies on many ideal assumptions to make optimization problems tractable [10]. In contrast, the RL-based approach avoids the deviation of assumptions from the real world. This is because RL, especially DRL, is able to learn the state abstraction and policy approximation from observed high-dimensional environmental data directly. The advances of DRL motivate researchers to carry out a series of studies to solve traffic signal control problems.

## A. DRL \& MARL for Traffic Signal Control

A straightforward way to apply DRL in traffic signal control problems is to combine global information in a centralized way and then make control decisions for agents. For example, a Deep Q Network (DQN) agent is developed in [19] for traffic signal control and evaluated in large-scale real-world datasets. In [20], authors compare the difference between Q-learning and Advantage Actor-Critic (A2C) and then develop an A2Cbased control policy.

The centralized approach is not always feasible since both state and action space increase sharply with the rise of the system scale. MARL distributes the decision-making process into agents, which makes practical implementation possible. However, as environments are observed partially, it is usually difficult for each agent to reach a fast convergence. As such, learning the correlation among agents becomes the primary goal. To this end, the neighbors' information related to states or policies will be collected and encoded at each individual agent to enrich the local information space. Following this principle, we next introduce several popular works about MARL-based traffic signal control.

## B. MARL Based on Q-Learning and A2C

The stochastic control process at a single traffic light with only local information can be characterized by an MDP. Instantaneous information exchange among agents is a key knob that makes MARL outperform single-agent RL. A fundamental problem in MARL is which kind of information should be shared to maximize the cooperation efficiency of agents with the lowest costs, which is first investigated in [11]. Coordinated Q-learning (CQL) [21] [22] is an early attempt to investigate the problem by formulating a coordinated MDP in MARL. CQL requires decomposable Q-function $Q\left(s_{t}, a_{t}\right)=\sum_{i=1}^{N} Q_{i}\left(s_{t}, a_{t}\right)$ and iterative message passing $Q_{i}\left(s_{t}, a_{t}\right) \approx Q_{i}\left(s_{t}, a_{i, t}\right)+\sum_{j \in \mathcal{N}_{i}} \mathcal{M}_{j}\left(s_{t}, a_{j, t}, a_{\mathcal{N}_{j}, t}\right)$, where $N$ refers to number of agents, $\mathcal{M}_{j}(\cdot)$ denotes the message passed from neighbor $j$, and $\mathcal{N}_{i}$ denotes the neighbor set of agent $i . s_{t}$ represents the system state at time $t$, while $a_{t}$ and $a_{i, t}$ denote the global actions and action of agent $i$ at time $t$, respectively. The global state and reward are assumed to be accessible to each agent.

Compared to CQL, Independent Q-Learning (IQL) [11] [23] is a simplified and scalable approach since it omits the message passing in the Q function, denoted as $Q_{i}\left(s_{t}, a_{t}\right)=Q_{i}\left(s_{t}, a_{i, t}\right)$. In essence, it takes the control policies of other agents as environmental observations to extend the local information space. During local learning, the information related to the actions of neighbor agents will be sampled. To mitigate the impact of outdated information from other agents, the temporal difference between the sampling time and updating time is estimated and then used to rectify the training process [24].

MARL also benefits from the policy gradient method in learning multi-agent cooperation in traffic signal control systems. By replacing Q-learning in IQL with A2C, Independent A2C (IA2C) is formed in [14]. Similar to IQL, IA2C combines the policies of other agents to update the local return and incorporates other agents' states into the local state. As such, it suffers from the same problems as IQL. To address that, MA2C [14] uses a factor to discount the information related to policies and states of neighbors with different distances. By combining local state and discounted information from neighbors, the parameterized control policy at agent $i$ could be denoted as:

$$
\pi_{i, t}=\pi_{\theta_{i}}\left(\cdot \mid s_{i, t}, s_{\mathcal{N}_{i}, t}, \pi_{\mathcal{N}_{i}, t-1}\right),
$$

where $\theta$ parameterizes the policy. Moreover, MA2C transforms the global return into a discounted global return, in order to release the complexity of global cooperation. Let $r_{t, j}$ denote the reward of neighbor agent $j$, and the local reward at agent $i$ after combination is denoted as:

$$
r_{i, t}^{c o m}=\sum_{d=0}^{D_{i}}\left(\sum_{j \in \mathcal{N}_{i} \mid d(i, j)=d} \alpha^{d} r_{j, t}\right),
$$

where $D_{i}$ is the maximum distance. $d(i, j)$ denotes the distance between agent $j$ and $i$. The second summation operation is limited by the term $j \in \mathcal{N}_{i} \mid d(i, j)=d$, which denotes that agent $j$ belongs to the neighbor set $\mathcal{N}_{i}$ and locates at a distance of $d$ from agent $i$.

In the works of MARL-based traffic signal control, the state is defined to reflect the property of traffic signal control systems, such as dynamics. The most commonly used items include real-time signal phases of traffic lights, number of vehicles waiting in the lanes of traffic lights, cumulative delay of vehicles on their trip [10] [14]. In terms of action definition, the elements related to signal timing are popular, such as signal phase [14], signal phase switch [13], signal phase duration [20].

## C. LSTM Empowered MARL

In addition to spatial correlation, temporal correlation is also an important property in traffic signal control systems. Fortunately, long-term-short-memory (LSTM) is verified as an effective neural network architecture in learning short-history memory [25]. Both MA2C and Spatio-Temporal MARL
(STMARL) [16] incorporate LSTM into MARL when developing traffic signal control policies. Specifically, STMARL is similar to IQL because it incorporates the observation information of neighbor agents into the local Q-function. It uses a graph attention mechanism to learn the spatial correlation among agents and therefore it outperforms IQL. More spatially related information could be captured by implementing higherorder relation reasoning. Among them, LSTM is adopted to capture the temporal correlation of historical traffic information at each agent. As such, each agent learns its control policy independently based on the local state that combines both spatial and temporal information. However, STMARL inevitably suffers from a huge computation burden when capturing more spatial information in the partially observed environment.

## D. Motivation

According to recent works, traffic signal control based on MARL is challenged by two practical issues, i.e., partial observability and non-stationary MDP. In addition, MARL inherently suffers from low convergence performance and requires extra communication overhead. Motivated by that, this work provides an information aggregation strategy and then develops a graph learning module in MARL, in order to ensure scalability and simultaneously improve the learning capacity. Graph learning has been used in traffic signal control systems to develop control policies, such as STMARL [16]. However, the STMARL-empowered policy has no consideration of the stochastic correlation among agents. Besides, in traffic signal control problems, the scale of information collected from neighbors should be controlled while the effectiveness of information must be guaranteed, which significantly challenges traditional GNN.

## III. Problem Formulation

In this section, we first present the system overview and then formally define the problem of decentralized traffic signal control.

## A. System Overview

We consider a system containing $N$ traffic signal lights and each of them is equipped with a compute unit to update the local control policy.

The connections among traffic lights form an underlying directed graph, which can be characterized by $G=\{\mathcal{V}, \mathcal{E}\}$. $\mathcal{V}$ denotes the set of traffic lights, and two traffic lights $v_{i}$ and $v_{j}$ are connected via edge $e_{i, j} \in \mathcal{E}$. For brevity, in the following, $v_{i}$ and $v_{j}$ are simplified as $i$ and $j$, respectively, while $i j$ is used to replace $e_{i, j}$. We further characterize the system as a multi-agent networked control system, where each traffic light (a.k.a agent hereafter) observes the environment, executes actions based on its learned policy, and communicates with immediate neighboring agents. The state of agent $i$ at time $t$ is denoted as $s_{i, t} \in \mathcal{S}$ while the corresponding action of signal adjustment is $a_{i, t} \in \mathcal{A}$. Both $s_{i, t}$ and $a_{i, t}$ are discrete scalars. Although traffic flow in the system varies in an arbitrary way, the actions of an individual agent will certainly affect the traffic flow observed at nearby agents, resulting in spatial correlation of actions among agents. In order to capture this property, we group local states and actions into the global system observation vector $\mathbf{O}(t)=[\mathbf{s}(t), \mathbf{a}(t)]$, where $\mathbf{s}(t)=\left[s_{1, t}, s_{2, t}, \ldots, s_{N, t}\right]$ and $\mathbf{a}(t)=\left[a_{1, t}, a_{2, t}, \ldots, a_{N, t}\right]$.

Traditionally, the networked system is controlled in a centralized way, i.e., finding the optimal control actions for all agents at a centralized server. This pattern highly relies on the information collected globally, which, however, inevitably degrades the efficiency of signal control when the system is scaled up. Decentralized control allows agents to execute independent or coordinated actions based on local policies with information exchange with neighbors. We focus on the decentralized way and aim to balance the scalability and optimality of traffic signal control. Information exchange plays a fundamental role in decentralized control since it helps capture spatial correlation among agents, which motivates us to first explore an efficient information aggregation strategy.

In decentralized settings, we characterize system dynamics in a discrete approach, i.e., the system state is recorded at each discrete time instance $t$ while control actions are taken at each sampling time $T_{s}$. To aggregate more useful information, we define those nodes who reach agent $i$ via $k$ hops as the $k$ hop neighbors of agent $i$, denoted as $\mathcal{N}_{i}^{k} \subseteq \mathcal{V}$. When $k=1$, the immediate (1-hop) neighbors of agent $i$ are denoted as $\mathcal{N}_{i}=\{j \mid i j \in \mathcal{E}\}$ by neglecting the index of $k=1$. The term hop refers to the minimum number of edges connecting two agents. $k$-hop means the path on which vehicles travel includes $k$ essential traffic lights. The $k$-hop neighbors of agent $i$ at time $t$ are the $(k-1)$-hop neighbors of the agents from the 1-hop neighbors of agent $i$ at time $t-1$, i.e., $\mathcal{N}_{i, t}^{k}=$ $\left\{j^{\prime} \in \mathcal{N}_{j(t-1)}^{k-1} \mid j \in \mathcal{N}_{i, t}\right\} . \mathcal{N}_{j, t-1}^{k-1}$ refers to the set of active neighbors within $\mathcal{N}_{j}^{k-1}$ that cause non-negligible influence on the traffic flow of traffic light $j$ at time $t-1 . \mathcal{N}_{i, t}$ refers to the 1-hop active neighbors of agent $i$ at time $t$. With the multihop neighbor definition, the locally available information of each agent thus involves delayed neighboring information. We define the locally available information of agent $i$ at time $t$ as:

$$
\mathcal{O}_{i, t}=\bigcup_{k=0}^{K-1}\left\{\mathbf{O}_{j}(t-k+1), s_{j,(t-k)}, a_{j,(t-k)} \mid j \in \mathcal{N}_{i, t}^{k}\right\},
$$

where $K$ delineates the upper limit of spatial-temporal correlation. To minimize communication overhead, limited communications are adopted in our work, i.e., information exchange occurs only between two immediately neighboring agents. We assume that each agent saves the initial global observation information $\mathbf{O}(0)$. At time $t$, each agent individually combines both local information and immediate neighboring information, resulting in the formation of $\mathbf{O}_{i}(t)$ at agent $i$. That is, $\mathbf{O}_{i}(t)$ is obtained by combining $s_{i, t}$ and $a_{i, t}$ as well as $\left\{\mathbf{O}_{j}(t-1), s_{j, t-1}, a_{j, t-1} \mid j \in \mathcal{N}_{i, t}^{k}\right\}$ into $\mathbf{O}_{i}(t-1)$. Consequently, the local information $\mathbf{O}_{i}(t)$ is updated in a recursive way. We use a specific symbol $\mathcal{O}_{i, t}$ to represent the combination of all the information locally available at agent $i$. Since $\mathbf{O}_{i}(t)$ is inherent information of agent $i$, we omit it and finalize the form in (3). Notably, with recursive combination
and limited communications, the construction of $\mathbf{O}_{i}(t)$ reduces communication overhead compared with other methods that require real-time global information exchange.

## B. Problem Formulation

The decentralized control problem lies in finding the optimal policies that minimize long-term costs restricted to the information structure in (3). It is famously difficult except in some particularly simple scenarios [26], [27]. The problems with information structure (3) also challenge traditional heuristic methods according to [26]. This is because each agent makes local decisions based on its limited observations, while the decisions must be conducive to a collective task. To develop learned heuristics for optimal policies, we next provide a formal description of the decentralized control problem.

Specifically, the dynamics of environment states in traffic signal control systems is Markovian. The traffic signal control problem can be formulated as an MDP, denoted as $<\mathcal{S}, \mathcal{A}, P, R, \gamma>$. Specifically, the state at each agent is defined as $s_{i, t}=\left\{\operatorname{wave}_{t}[g]\right\}_{g \in \mathcal{G}_{j i}, j i \in \mathcal{E}}$, where $\operatorname{wave}_{t}[g]$ is reflected by the number of vehicles at each incoming lane $g$ of the agent. $\mathcal{G}_{j i}$ refers to the set of lanes on edge $j i$. The action is selected from the available signal phases of traffic lights by following [28]. After observing state $s_{i, t} \in \mathcal{S}$, the agent decides on an appropriate action $a_{i, t} \in \mathcal{A}$ for controlling its attached traffic light. The state then transfers to the next state $s_{i, t+1}$ with the transition dynamics characterized by a transition distribution $P\left\{s_{i, t+1} \mid s_{i, t}, a_{i, t}\right\}$. With the goal of maximizing long-term return discounted by $\gamma$, the total return of agent $i$ is defined as $R_{i, t}=\sum_{\tau=t}^{+\infty} \gamma^{\tau-t} r_{i, \tau}$, where $r_{i, \tau}$ is the step reward received by agent $i . r_{i, \tau}$ is calculated as a combination of wait and queue. For the incoming lanes at traffic light $i$, wait ${ }_{i, \tau}$ is the maximum cumulative delay of the first vehicles present in those lanes while queue ${ }_{i, \tau}$ refers to the queue length denoted by the number of vehicles along each incoming lane. Both of them are calculated in a fixed duration $\Delta \tau$.

Formally, $r_{i, \tau}$ is defined as

$$
r_{i, \tau}=\text { queue }_{i, \tau}+\omega_{\text {wait }_{i, \tau}},
$$

where $\omega$ is a coefficient to balance the traffic congestion and trip delay. queue ${ }_{i, \tau}$ is defined as:

$$
\text { queue }_{i, \tau}=\sum_{g \in \mathcal{G}_{j i, j i \in \mathcal{E}}} \text { veh. }_{\tau+\Delta \tau}[g] .
$$

From the global perspective, the traffic signal control problem is a cooperative game in which all agents participate to optimize a global reward. We thus define the global reward utility as

$$
u(R)=\lim _{T \rightarrow+\infty} \frac{1}{T} \sum_{\tau=0}^{T} \sum_{i \in \mathcal{V}} \gamma^{\tau} r_{i, \tau} .
$$

Denote by $p_{i}\left(\mathcal{O}_{i, t}\right)$ the local policy of agent $i$ at time $t$, the joint policy is defined as a vector $\mathbf{P}\left(\mathcal{O}_{t}\right)=$ $\left[p_{1}\left(\mathcal{O}_{1, t}\right), p_{2}\left(\mathcal{O}_{2, t}\right), \ldots, p_{N}\left(\mathcal{O}_{N, t}\right)\right]$.

Although MARL provides a suitable framework for decentralized control, it is still challenging since there is no explicit knowledge to accurately characterize system transition dynamics and the relationship between reward and actions [26], [29]-[31]. We use a parameterized policy $\pi_{\theta_{i}}\left(\mathcal{O}_{i, t}\right)$ to substitute the local control policy $p_{i}\left(\mathcal{O}_{i, t}\right)$, where $\theta_{i}$ is the parameter tensor. Hence, the action vector is defined as $\mathbf{a}(t) \triangleq\left[\pi_{\theta_{i}}\left(\mathcal{O}_{i, t}, \mathbf{O}_{i}(t-1), s_{i, t}\right), i=1 \ldots N\right]$. The decentralized control problem is thus formalized as

$$
\max _{\left\{\pi_{\theta_{i}}(\cdot), i=1 \ldots N\right\}} u(R)
$$

The problem formulation above has two advantages. First, the dimension of $\theta_{i}$ is controllable and independent of the number of agents, which means that the learned policy can be applied to systems with different scales. Second, the tensor that parameterizes the local policy could be shared with other agents, which avoids learning multiple diverse policies for agents. Nevertheless, a new challenge arises since the historical information dimension varies across agents because the number of adjacent neighbors for individual agents is diverse.

The notations and their descriptions used in this work are shown in TABLE II

## IV. SA-GNN for Traffic Light Control

This section illustrates a new information aggregation strategy, called SA-GNN, to address the challenges identified above. With SA-GNN, each agent is able to aggregate information from neighbors with different distances and then output intermediate features for learning spatial correlation among agents. Limited communications are required by SA-GNN because information is aggregated in a recursive way.

## A. Modelling Stochastic Correlation Based on Random Walk

The correlation among agents is affected by many practical factors in a traffic signal control system, including current phases of signal light, dynamic traffic volumes, and speed limitation of vehicles. Traditionally, the raw message reflecting correlation is directly included to form a correlation model and then develop control policies [32], [33], which, however, inevitably leads to intensive computation. Moreover, a scalar message is usually inadequate to capture the stochastic correlation in complex traffic environments. With recent advances in machine learning, Neural Network (NN) based models are adapted to extract correlation-related features in traffic scenarios, e.g., [16], [34]. The low-dimensional information extracted by trained NNs significantly improves the traffic signal control performance. Nevertheless, the stochastic correlation among agents, which is naturally determined by the stochastic dynamics of traffic flow, has not been considered in the literature.

In SA-GNN, to aggregate more neighboring information and then augment features related to stochastic correlation at each agent, we extend the correlation to $K$-hop neighbors. Note that the information aggregation procedure is independent of downstream tasks, accordingly forming a task-independent feature learning problem.

TABLE I: Key Notations in System Overview
| Notations | Descriptions |
| :--- | :--- |
| $\mathcal{V}$ | Set of traffic lights (agents) |
| $\mathcal{E}$ | Set of edges |
| $v_{i}$ | Traffic light $i$ (agent $i$ ) |
| $e_{i, j}$ | Edge connecting $v_{i}$ and $v_{j}$ |
| $\mathcal{S}$ | State space |
| $\mathcal{A}$ | Action space |
| $\mathbf{a}(t)$ | Vector involves all actions of agents |
| $\mathbf{s}(t)$ | Vector involves all states of agents |
| $a_{i, t}$ | Action determined by agent $i$ at time $t$ |
| $s_{i, t}$ | State observed by agent $i$ at time $t$ |
| $\mathcal{N}_{i}$ | Set of immediate neighbors of agent $i$ |
| O(0) | Initial global observation information |
| $\mathbf{O}_{i}(t)$ | Global information individually updated by agent $i$ |
| $P$ | State transition probability |
| $r_{i, \tau}$ | reward received by agent $i$ at $t$ |
| $R_{i, t}$ | Discounted long-term return obtained by agent $i$ |
| $\gamma$ | Discounted factor |
| $p_{i}\left(\mathcal{O}_{i, t}\right)$ | Local policy of agent $i$ |
| P | Joint policy set |
| $\pi_{\theta_{i}}\left(\mathcal{O}_{i, n}\right)$ | Parameterized policy |
| $K$ | Maximum number of hops |
| $\mathrm{w}_{i, j}$ | Affinity weight from $v_{i}$ to $v_{j}$ |
| W | Weight matrix of edges |
| $\alpha$ | Restart probability of random walk |
| $\mathbf{D}_{\mathbf{W}}^{\text {out }}$ | Diagonal matrix of out degrees |
| $\mathcal{P}_{v_{i}}$ | Graph shift operator (GSO) |
| $\mathcal{P}$ | Diffusion matrix |
| $\mathbf{y}_{i, t}^{\text {Agg }}$ | Traffic aggregation sequence |
| $L$ | Number of neural network layers |
| $\mathcal{G}_{j i}$ | Set of incoming lanes on edge $j i$ |
| $\Psi_{l}^{f g}$ | Filter tap |
| $\mathrm{x}_{l}$ | Intermediate feature of layer $l$ |
| $\mathbf{z}_{l}$ | Output feature of layer $l$ |
| $\theta_{i}$ | Parameter of the policy network at agent $i$ |
| $w_{i}$ | Parameter of critic network at agent $i$ |
| $B$ | Batch in replay buffer |
| $\Re_{t}$ | Reset gate |
| $\mathfrak{Z}_{t}$ | Update gate |
| $\mathbf{h}_{t}$ | Recurrent hidden unit |
| $T$ | Time horizon of episode |
| veh. | Simplified notation of vehicle as index |
| $\tau, t$, | Time variable |


We first model the stochastic correlation among agents by a diffusion process. Considering that connected agents establish an irregular topology over the underlying road network, we opt to characterize the diffusion process by a bidirectional random walk [35]. With a flexible definition, the random walk is able to reflect how traffic flow affects the stochastic correlation among agents on a given underlying road network. Based on diffusion process modeling, an agent is able to combine high-order neighborhood information when learning features locally. We incorporate a non-negative weight matrix W into the network graph and thus form a new graph definition $G=\{\mathcal{V}, \mathcal{E}, \mathbf{W}\}$.

In our work, W is defined as a weighted adjacency matrix whose element $\mathrm{w}_{\mathrm{i}, \mathrm{j}}$ indicates the affinity weight from agent $i$ to agent $j$. With W, the out-degree diagonal matrix is $\mathbf{D}_{\mathbf{W}}^{\text {out }}$. The stationary distribution of random walk with a restart probability $\alpha$ at agent $i$ is calculated as:

$$
\mathcal{P}_{i}=\alpha \sum_{d=0}^{D}(1-\alpha)^{d}\left(\mathbf{W}^{\mathbf{T}}\left(\mathbf{D}_{\mathbf{W}}^{\text {out }}\right)^{-1}\right)^{d} \mathbf{1}_{v_{i}},
$$

where $\mathbf{D}_{\mathbf{W}}^{\text {out }}=\operatorname{diag}\left(\left[d_{1}^{\text {out }}, \ldots d_{n}^{\text {out }}\right]\right)$ denotes the diagonal matrix of out degrees. The diffusion process thus can be charac- terized by two matrices, i.e., $\mathbf{W}^{\mathbf{T}}\left(\mathbf{D}_{\mathbf{W}}^{\text {out }}\right)^{-1}$ and $\mathbf{W}\left(\mathbf{D}_{\mathbf{W}}^{\text {in }}\right)^{-1}$, which are respectively transition matrices and the reverse one. Considering global agents in $G$, we define a diffusion matrix as $\mathcal{P}=\left(\mathcal{P}_{v_{1}}, \mathcal{P}_{v_{2}}, \ldots, \mathcal{P}_{v_{n}}\right)^{T}$ by combining random walk matrices $\mathbf{W}^{\mathbf{T}}\left(\mathbf{D}_{\mathbf{W}}^{\text {out }}\right)^{-1}$ in a convex way. Note that the sparsity of $\mathcal{P}$ implicitly reflects the traffic conditions at each agent. Here, $[\mathcal{P}]_{i, j}$ can be interpreted as the probability of traffic flow visiting agent $j$ on a random walk starting from agent $i$. $D$ is the maximum diffusion step as we set a $D$-step truncation of the diffusion process.

## B. Topology-Aware Information Aggregation

In this part, we illustrate how to aggregate the neighboring information considering the stochastic relationships of agents. Particularly, we focus on the capability of agents that capture time-varying impact due to the behaviors of neighbors.

Recall that (3) provides the definition of historical information, which indicates that agent $i$ collects information from neighbors with maximal $K$ hops. Information aggregation aims to rearrange the information collection and transform local information into the signals supported on graphs. The matrix in (8) can be alternatively interpreted as graph shift operator (GSO) for graph signals according to [36], [37]. That is, $\mathcal{P}$ is used to aggregate neighborhood information through multiplication operations with which graph signals could be developed. We assume that $\boldsymbol{\mathcal { P }}_{t}$ is the updated stationary probabilities at aggregation time $t$ considering that W varies over time. Let $\mathbf{y}_{t}^{0}=\mathbf{O}(t)$, i.e., the initial observation of agents at time $t$, the one-step information aggregation is denoted as

$$
\mathbf{y}_{t}^{1}=\mathcal{P}_{t} \mathbf{y}_{t-1}^{0} .
$$

Note that $\mathbf{y}_{t}^{1}$ could be obtained at each agent by the information exchange with immediate neighbors. For example, the $i$-th element in $\mathbf{y}_{t}^{1}$ could be obtained at agent $i$ as:

$$
\left[\mathbf{y}_{t}^{1}\right]_{i}=\sum_{j \in \mathcal{N}_{i}}\left[\boldsymbol{\mathcal { P }}_{t}\right]_{i, j}\left[\mathbf{y}_{t-1}^{0}\right]_{j},
$$

which is a linear and local operation since only neighboring information aggregation is carried out. We further write the two-step information aggregation as:

$$
\begin{aligned}
\mathbf{y}_{t+1}^{2} & =\boldsymbol{\mathcal { P }}_{t+1} \mathbf{y}_{t}^{1} \\
& =\boldsymbol{\mathcal { P }}_{t+1} \boldsymbol{\mathcal { P }}_{t} \mathbf{y}_{t-1}^{0}
\end{aligned}
$$

Following this line of recursive aggregation, we are able to obtain the $k$-step information aggregation respecting the $k$-hop information collection in (3), denoted as

$$
\mathbf{y}_{t}^{k}=\boldsymbol{\mathcal { P }}_{t} \mathbf{y}_{t-1}^{k-1}=\left(\boldsymbol{\mathcal { P }}_{t} \boldsymbol{\mathcal { P }}_{t-1} \ldots \boldsymbol{\mathcal { P }}_{t-k+1}\right) \mathbf{y}_{t-k}^{0}
$$

By collecting the aggregated signals at each step, the local information sequence at agent $i$ is:

$$
\mathbf{y}_{i, t}^{A g g}=\left[\left[\mathbf{y}_{t}^{0}\right]_{i},\left[\mathbf{y}_{t}^{1}\right]_{i},\left[\mathbf{y}_{t}^{2}\right]_{i}, \ldots,\left[\mathbf{y}_{t}^{K-1}\right]_{i}\right] .
$$

The sequence in (13) is also named as a traffic aggregation sequence.

## C. Graph Convolution Structure

The traffic aggregation sequence defined in (13) exhibits a time structure by transforming the information from irregular topology to structured graph signals. It can be used as the input to convolution operations. We thus provide the principle of graph convolution in SA-GNN.

We first define the graph convolutional filter generalizing from the convolutional filter of Convolutional Neural Network (CNN). For the convolution layer $l$ in a $L$-layer SA-GNN, the output feature is denoted as $\mathbf{z}_{l}$, which will be taken as the input of the graph filter performed locally to produce the features of layer $l+1$, i.e., $\mathbf{z}_{l+1}$. The initial input into 1-th layer is the traffic aggregation sequence $\mathbf{y}_{i, t}^{A g g}$. Denote as $\Psi_{l}$ the $K$-tap filter that contains $K-1$ filter taps, which is used to calculate the intermediate feature of layer $l$ based on the output of layer $l-1$ :

$$
\mathbf{x}_{l}=\Psi_{l} \mathbf{z}_{l-1}=\sum_{k=0}^{K-1} \psi_{l k} \mathbf{z}_{l-1} .
$$

The feature output of layer $l$ is calculated as

$$
\mathbf{z}_{l}=\phi_{l}\left(\mathbf{x}_{l}\right),
$$

where $\phi_{l}$ is a pointwise nonlinearity function.
Notably, frequent calculation of $\boldsymbol{\mathcal { P }}_{t}$ is necessary to accomplish the graph convolution above, which will definitely lead to redundant computation, especially in large-scale traffic systems. We thus consider graph convolution with the fixed graph shift operator, i.e., the graph shift operator $\mathcal{P}$ is constant. Recall that $\mathbf{W}^{\mathbf{T}}\left(\mathbf{D}_{\mathbf{W}}^{\text {out }}\right)^{-1}$ is the transition matrix, we further adopt the reverse transition matrix $\mathbf{W}\left(\mathbf{D}_{\mathbf{W}}^{i n}\right)^{-1}$ to develop the graph convolution operation as

$$
\mathbf{y}_{t}^{k}=\sum_{j=0}^{k-1}\left(\left(\mathbf{W}^{\mathbf{T}}\left(\mathbf{D}_{\mathbf{W}}^{\text {out }}\right)^{-1}\right)^{j}+\left(\mathbf{W}\left(\mathbf{D}_{\mathbf{W}}^{\text {in }}\right)^{-1}\right)^{j}\right) \mathbf{y}_{t-k}^{0} .
$$

With (16), the $K$-hop traffic aggregation sequence in the fixed graph can be constructed. To cater for the extension of graph shift operation in (16), each $\psi_{l k}$ is extended into $\psi_{l k, 1}$ and $\psi_{l k, 2}$, corresponding to the transition matrix and its reverse matrix. The graph convolution with graph signal $\mathbf{y}_{n}^{k}$ will reduce the computation overhead when aggregating global information.

We further augment the expressive power of the graph operation by setting that each layer is able to produce multiple features. To accomplish that, each layer will be processed by a bank of filter taps, denoted as $\Psi_{l}^{f g}$. That is, it is assumed that layer $l-1$ outputs $F_{l-1}$ features, they will be the input of layer $l$ and each of them is processed by a $F_{l}$ filter taps $\Psi_{l}^{f g}$. Applying the operation above to each input feature, layer $l$ finally produces $F_{l-1} \times F_{l}$ intermediate features, i.e.,

$$
\mathbf{x}_{l}^{f g}=\Psi_{l}^{f g} \mathbf{z}_{l-1}^{f}=\sum_{k=0}^{K_{l}-1} \psi_{l k}^{f g} \mathbf{z}_{l-1}^{f} .
$$

The output of layer $l$ is then calculated as:

$$
\mathbf{z}_{l}=\phi_{l}\left(\mathbf{x}_{l}^{f g}\right)=\phi_{l} \sum_{f=1}^{F_{l}} \mathbf{x}_{l}^{f g}=\phi_{l} \sum_{f=1}^{F_{l}} \Psi_{l}^{f g} \mathbf{z}_{l-1}^{f},
$$

where $\mathbf{z}_{l}$ has $F_{l}$ features.

The process above indicates the implementation of graph convolution on graph signals, where $\left[\Psi_{1}^{f g}, \ldots \Psi_{L}^{f g}\right]$ include the set of learnable parameters to complete linear transformation for multiple features at each layer. Therefore, a $L$-layer SA-GNN architecture could be formed by using $L$ times recursive graph convolution operation.

## V. Diffusion Convolution Empowered MARL

SA-GNN provides a scalable approach for agents to aggregate global information. Under the structure of graph convolution structure defined above, we then exploit the multiagent graph learning framework for the decentralized control problem in (7).

Specifically, SA-GNN extends the local information space of each agent by a recursive aggregation way. Note that SA-GNN is specialized in spatial correlation. To further augment the temporal correlation, we develop a GRU-based graph convolution module and then incorporate it into the MARL framework. With SA-GNN and GRU-based graph convolution, each agent in MARL is able to capture the spatial and temporal correlation of neighbors.

## A. Formulation of Multi-Agent Graph Reinforcement Learning

The problem defined in (7) is for a multi-agent networked system where each agent participates in a collaborative game to optimize the global traffic flow. Immediate information exchange between two agents is performed via the connections over the corresponding edge. Considering the procedure of information aggregation in $G=\{\mathcal{V}, \mathcal{E}, \mathbf{W}\}$, we further characterize the MDP of the multi-agent networked system as $<G,\left\{\mathcal{S}_{i}, \mathcal{A}_{i}\right\}_{i \in \mathcal{V}}, P, R,>$, where $\mathcal{S}_{i}$ and $\mathcal{A}_{i}$ respectively denote the state space and action space at agent $i$. The definitions of both state and action are similar to that in III-B $s_{i, t}$ is reflected by the number of vehicles at each incoming lane within 50m of the intersection. Based on the local policy, each agent performs action $a_{i, t}$ at each time $t$ after observing state $s_{i, t}$. With information aggregation, the local control policy at agent $i$ is constructed by encoding locally available information:

$$
\pi_{i}=\pi_{\theta_{i}}\left(\cdot \mid f\left(\mathcal{O}_{i, t}, \mathbf{O}(t-1)_{i}, s_{i, t}\right)\right) .
$$

Thus, the action at time $t$ is obtained as $a_{i, t} \sim \pi_{i}$. A step reward at agent $i$ is observed. For decentralized control, we assume that the transitions at an individual agent are independent of each other. That is, the local transitions are obtained as

$$
\begin{aligned}
& P_{i}\left(s_{i, t+1} \mid s_{i, t}, a_{i, t}\right)= \\
& \sum_{\left\{a_{j, t}, j \in \mathcal{N}_{i}^{k}\right\}} \prod_{j \in \mathcal{N}_{i}^{k}} \pi_{j}\left(a_{j, t} \mid \cdot\right) P\left(s_{i, t+1} \mid s_{i, t}, a_{i, t}, a_{j, t}\right) .
\end{aligned}
$$

The global reward utility $u(R)$ is then calculated according to (6).

We use A2C as the basic learning framework of MARL. By managing the action-value function and state-value function simultaneously, A2C has been demonstrated as an efficient RL

![](https://cdn.mathpix.com/cropped/91b0d1f0-4382-418d-a6be-7fe6c33247d8-08.jpg?height=350&width=754&top_left_y=226&top_left_x=176)
Fig. 2: Block diagram of algorithm pipeline at agent $i$.

framework. To define decentralized actor-critics, we characterize the optimal policy at each agent by the parametric model $\left\{\pi_{\theta_{i}}\right\}_{i \in \mathcal{V}}$. The value function at each agent is characterized by the parametric model $\left\{V_{w_{i}}\right\}_{i \in \mathcal{V}}$.

The loss function used to update the actor is defined as

$$
\begin{aligned}
\mathcal{L}\left(\theta_{i}\right)= & -\frac{1}{|B|} \sum_{\tau \in B}\left(\log \pi_{\theta_{i}}\left(a_{i, \tau} \mid s_{i, \tau}, a_{\mathcal{N}_{i}, \tau-1}\right) \hat{A}_{i, \tau}-\right. \\
& \left.\beta \sum_{a_{i} \in \mathcal{A}_{i}} \pi_{\theta_{i}}\left(a_{i} \mid s_{i, \tau}\right) \log \pi_{\theta_{i}}\left(a_{i, \tau} \mid s_{i, \tau}, a_{\mathcal{N}_{i}, \tau-1}\right)\right),
\end{aligned}
$$

where $\hat{A}_{i, \tau}=\hat{R}_{i, \tau}-V_{w_{i}^{-}}\left(s_{\mathcal{N}_{i}, \tau} \cup s_{i, \tau}, a_{\mathcal{N}_{i}, \tau-1}\right) . \beta$ is the coefficient used to calculate entropy loss.

Similarly, to update the critic, the loss function is:

$$
\mathcal{L}\left(w_{i}\right)=\frac{1}{|B|} \sum_{\tau \in B}\left(\hat{R}_{i, \tau}-V_{w_{i}}\left(s_{i, \tau}, a_{\mathcal{N}_{i}, \tau}\right)\right)^{2} .
$$

Here, $\left\{\left(s_{i, \tau}, a_{i, \tau}, s_{i, \tau+1}, r_{i, \tau}\right)\right\}_{i \in \mathcal{V}, \tau \in B}$ constructs the reply buffer containing experience trajectory. The sampled action value is

$$
\begin{aligned}
\hat{R}_{i, \tau}= & \sum_{\tau^{\prime}=\tau}^{|B|-1} \gamma^{\tau^{\prime}-\tau}\left(\sum_{j \in \mathcal{V}} \alpha^{d_{i, j}} r_{j, \tau^{\prime}}\right)+ \\
& \gamma^{|B|-\tau} V_{w_{i}^{-}}\left(s_{\mathcal{N}_{i}, \tau} \cup s_{i, \tau}, a_{\mathcal{N}_{i}, \tau-1}\right) .
\end{aligned}
$$

## B. Algorithm Design

We design a new MARL algorithm for the system, named Aggregated A2C (Agg-A2C). Agg-A2C resorts to the excellent performance of graph learning in capturing correlationrelated knowledge from unstructured data. It also improves the scalability of the traditional MARL framework by incorporating graph-based information aggregation into the reinforcement learning pipeline. To improve the training performance of Agg-A2C, we replace the matrix multiplications of GRU with graph convolution and formulate GRU-based graph convolution operation.

1) GRU: Recurrent Neural Networks (RNNs) represent a kind of neural network for machine learning tasks by handling variable-length sequences. The recurrent hidden state plays a crucial role in the prediction tasks of RNNs by retaining historical information of the neural network. The calculation of recurrent hidden state at time $t$, i.e., $\mathbf{h}(t)$, is based on $\mathbf{h}(t-1)$ and current input.

Specifically, considering an input sequence $\boldsymbol{x}=\left(\boldsymbol{x}_{1}, \boldsymbol{x}_{2}, \ldots, \boldsymbol{x}_{T}\right)$, an RNN is used to output $\boldsymbol{y}=\left(y_{1}, y_{2}, \ldots, y_{T}\right)$. The output of the RNN for the next element of the sequence is a conditional probability distribution, i.e.,

$$
p\left(\boldsymbol{x}_{t} \mid \boldsymbol{x}_{1}, \boldsymbol{x}_{1}, \ldots, \boldsymbol{x}_{t-1}\right)=p\left(h_{t}\right) .
$$

The traditional way to calculate recurrent hidden unit at time $t$ is:

$$
\mathbf{h}_{t}=g\left(\mathcal{W} \boldsymbol{x}_{t}+U \mathbf{h}_{t-1}\right) .
$$

At the initial time instant $t=0$, the recurrent hidden unit is updated as $\mathbf{h}_{t}=0$.

GRU is a variant of RNNs with sophisticated recurrent units [38]. In GRU, the recurrent hidden unit in traditional RNNs is replaced by update gate $\mathfrak{Z}_{t}^{j} \cdot \mathfrak{Z}_{t}^{j}$ is calculated by the activation $h_{t}^{j}$ based on the previous activation $h_{t-1}^{j}$ and candidate activation $\widetilde{h}_{t}^{j}$. In addition, GRU has a reset gate $\Re_{t}^{j}$ to forget the state computed previously. For a specific GRU unit, the equation set for the definition above is presented as [38]:

$$
\begin{aligned}
h_{t} & =\left(1-\mathfrak{Z}_{t}\right) h_{t-1}+\mathfrak{Z}_{t} \widetilde{h}_{t} \\
\mathfrak{Z}_{t} & =\sigma\left(\mathcal{W}_{\mathfrak{Z}} \boldsymbol{x}_{t}+U_{\mathfrak{Z}} \mathbf{h}_{t-1}\right) \\
\widetilde{h}_{t} & =\tanh \left(\mathcal{W} \boldsymbol{x}_{t}+U\left(\Re_{t} \odot \mathbf{h}_{t-1}\right)\right) \\
\Re_{t} & =\sigma\left(\mathcal{W}_{\Re} \boldsymbol{x}_{t}+U_{\Re} \mathbf{h}_{t-1}\right)
\end{aligned}
$$

2) $A g g-A 2 C$ : Before depicting the newly proposed Agg-A2C algorithm, we first illustrate a new graph convolution module.

Recall that a basic graph convolution structure is formed in IV-C as a template, we then depict its instantiation under the context of GRU. That is, the new graph convolution module incorporates the graph convolution in (18) into the traditional GRU unit in (26) by replacing the matrix multiplications with the diffusion convolution. As such, the new GRU unit becomes

$$
\begin{aligned}
h_{t} & =\left(1-\mathfrak{Z}_{t}\right) h_{t-1}+\mathfrak{Z}_{t} \widetilde{h}_{t}, \\
\mathfrak{Z}_{t} & =\sigma\left(\boldsymbol{\Theta}_{\mathfrak{Z}}\left[\boldsymbol{x}_{t}, \mathbf{h}_{t-1}\right]+\mathbf{b}_{\mathfrak{Z}}\right), \\
\widetilde{h}_{t} & =\tanh \left(\boldsymbol{\Theta}_{\widetilde{h}}\left[\boldsymbol{x}_{t},\left(\mathfrak{Z}_{t} \odot \mathbf{h}_{t-1}\right)\right]+\mathbf{b}_{\widetilde{h}}\right), \\
\Re_{t} & =\sigma\left(\boldsymbol{\Theta}_{\Re}\left[\boldsymbol{x}_{t}, \mathbf{h}_{t-1}\right]+\mathbf{b}_{\mathfrak{Z}}\right) .
\end{aligned}
$$

![](https://cdn.mathpix.com/cropped/91b0d1f0-4382-418d-a6be-7fe6c33247d8-09.jpg?height=361&width=1263&top_left_y=191&top_left_x=428)
Fig. 4: Illustration of information aggregation by selecting an agent $v_{i} \in \mathcal{V}$ and showing the successive local exchanges with its neighbors. (a): Record local observations and build $\mathbf{y}_{i, t}^{\text {Agg }}=\left[\mathbf{y}_{t}^{0}\right]_{i}$. (b): For one-hop neighborhood, record $\left[\mathbf{y}_{t}^{1}\right]_{i}$ and build $\mathbf{y}_{i, t}^{A g g}=\left[\left[\mathbf{y}_{t}^{0}\right]_{i},\left[\mathbf{y}_{t}^{1}\right]_{i}\right]$. (c): For two-hop neighborhood, record $\left[\mathbf{y}_{t}^{2}\right]_{i}$ and build $\mathbf{y}_{i, t}^{A g g}=\left[\left[\mathbf{y}_{t}^{0}\right]_{i},\left[\mathbf{y}_{t}^{1}\right]_{i},\left[\mathbf{y}_{t}^{2}\right]_{i}\right]$. (d): For $K-1$-hop neighborhood, record $\left[\mathbf{y}_{t}^{K-1}\right]_{i}$ and build $\mathbf{y}_{i, t}^{A g g}=\left[\left[\mathbf{y}_{t}^{0}\right]_{i},\left[\mathbf{y}_{t}^{1}\right]_{i},\left[\mathbf{y}_{t}^{2}\right]_{i}, \ldots,\left[\mathbf{y}_{t}^{K-1}\right]_{i}\right]$. Finally, $\mathbf{y}_{i, t}^{A g g}$ will exhibit a regular structure.

Compared with original graph convolution operation defined in (16-18), the modified GRU unit in (27) extends the filter taps $\Psi_{l}^{f g}$ into the combination of weight and bias, i.e., adding three filters with parameter sets $\boldsymbol{\Theta}_{\mathfrak{Z}}, \boldsymbol{\Theta}_{\widetilde{h}}$, and $\boldsymbol{\Theta}_{\Re}$, and three biases, i.e., $\mathbf{b}_{\mathcal{Z}}, \mathbf{b}_{\widetilde{h}}$, and $\mathbf{b}_{\Re}$.

Based on information aggregation and the graph convolution module, the procedures of Agg-A2C under the MARL framework are illustrated in Algorithm 1. $T$ is the episode horizon in the training process. $|B|$ denotes the batch size in the replay buffer. $\eta_{w}$ and $\eta_{\theta}$ are the learning rates of critic and actor, respectively. The training process of Agg-A2C is decomposed into six procedures. Firstly, information aggregation is executed so that graph signals can be constructed locally through immediate communications (lines 3-7). Each agent then explores experience in lines 8-12 and samples actions after updating local policy. Each agent obtains a local reward and observes a new state after criticizing the action by calculating value and executing an action in lines 13-17. After that, the batch in the replay buffer is updated (line 18). The explore process will not be terminated until enough experiences are collected or a stop condition is reached. Initialization is carried out at the end of each episode (lines 20-22). Both actor and critic are updated in lines 23-31 where the gradient-based optimizer is adopted.

Particularly, Agg-A2C preprocess the information at each agent before information aggregation by adding an encoder (line 5). The encoder includes two separate fully-connected layers with 64 units to encode observation information. The outputs are first concatenated by a concat function and then input into the graph convolution module. In the graph convolution module, two GRU layers are connected by a ReLU function. During the graph convolution operation, the number of time slots aligns with the length of the traffic aggregation sequence constructed locally. The final output layer outputs actions and values by setting the activation function of actor and critic as softmax and linear, respectively.

For brief illustration, Fig. 2 depicts the block diagram of Agg-A2C. In Fig. 2, we highlight the connections of three stages within the algorithm from the perspective of agent $i$. Both stage I and stage II constitute the main components of SA-GNN, which can be understood as an embedding process. Two GRU layers in stage II include the new GRU units, which are the instantiation of the graph convolution structure of SA-GNN. Stage III employs two distinct activation functions for the actor and critic. Fig. 3 shows the network architecture of Agg-A2C. The relationships between agents are implicitly depicted in the recursive information aggregation process. We highlight those relationships in Fig. 4 using four subfigures by depicting the step-by-step information aggregation from the perspective of a single agent. Note that Algorithm 1 illustrates a decentralized and synchronous process by assuming synchronous clocks for agents. Agg-A2C also allows asynchronous execution by setting asynchronous operations for agents. For example, a subset of agents is selected to collect information and perform control at each time $t$. It should be satisfied that information exchange is completed within a constant time interval. In addition, each agent maintains periodic model updating and control. In the next section, we present the experimental results under synchronous settings.

## VI. Performance Evaluation

We conduct extensive experiments to evaluate the performance of the newly proposed Agg-A2C algorithm with stateof-the-art MARL algorithms and a traditional algorithm. The experimental results convey two insights into traffic light control problems under the decentralized control framework. The first insight is that graph signals constructed over system topology improve the cooperation of controllers in decentralized control systems by resorting to the excellent learning capacity of graph learning in unstructured data. This is different from traditional solutions that extend the information range of controllers directly. Agg-A2C provides a cost-effective construction strategy of graph signals by incorporating the diffusion process into information aggregation. The second insight is that the performance gain due to graph signals is higher in large-scale systems, which confirms our original idea that Agg-A2C is robust to system scales.

## A. Experimental Settings

1) Traffic System: In terms of experimental stringency, we develop two experimental environments with different scales based on traffic simulation data and a real-world traffic dataset, respectively.
```
Algorithm 1: Agg-A2C
    Input: \(\alpha, \beta, \gamma, T,|B|, \eta_{w}, \eta_{\theta}\)
    Output: Decentralized policies \(\pi_{i}\) for \(\mathrm{i}=1, \ldots \mathrm{~N}\)
    initialize: \(s_{0}, \pi_{-1}, t \leftarrow 0, l \leftarrow 1, B=\emptyset\)
    repeat
        for \(i \in \mathcal{V}\) do
            observe agent information and construct \(\mathbf{O}_{i}(t)\);
            encode local information;
            collect information from neighbors and
                construct aggregation signal (13);
        end
        for \(i \in \mathcal{V}\) do
            execute graph convolution operation;
            update policy \(\pi_{i, t} \leftarrow \pi_{\theta_{i}}\);
            sample \(a_{i, t}\) from \(\pi_{i, t}\);
        end
        for \(i \in \mathcal{V}\) do
            update value \(v_{i, t} \leftarrow V_{w_{i}}\);
            execute \(a_{i, t}\);
            receive local reward \(r_{i, t}\) and transfer to new
            state \(s_{i, t+1}\);
        end
        update batch \(B\);
        \(t \leftarrow t+1, l \leftarrow l+1\);
        if \(t=T\) then
            initialize state and policy, \(t \leftarrow 0\);
        end
        if \(l=|B|\) then
            for \(i \in \mathcal{V}\) do
                estimate \(\hat{R}_{i, \tau}, \tau \in B\),
                estimate \(\hat{A}_{i, \tau}, \tau \in B\),
                update \(w_{i}\) with \(\eta_{w} \Delta \mathcal{L}\left(w_{i}\right)\)
                update \(\theta_{i}\) with \(\eta_{\theta} \Delta \mathcal{L}\left(\theta_{i}\right)\)
            end
            \(B \leftarrow \emptyset, l \leftarrow 0\)
        end
until Stop condition reached;
```

The experimental environments are implemented in SUMO (Simulation of Urban MObility) by importing synthetic and real-world traffic data. As an open-sourced, highly portable traffic simulator [39], SUMO has become popular in the performance evaluation of microscopic traffic. SUMO integrates the interfaces that detect road conditions (e.g., traffic volume) and sets the phases of traffic lights. After setting the initial vehicle status (e.g., speed, acceleration, driving trips), SUMO begins simulating the networked control system by controlling traffic lights based on instructions from external algorithms.

We first implement an experimental environment in SUMO by setting a total of 25 intersections, where traffic lights are connected via lanes in a grid way. Before the simulation, we generate numerous time-variant traffic flows that define the vehicle trips at different times. We set the traffic flows by including various traffic demands, corresponding to the timevarying traffic scenarios in practical systems. Specifically, six traffic flows are included, i.e., three major flows and three minor flows, where the route of each vehicle is randomly generated during run-time. The major flow holds a dynamic vehicle genera rate among [ $0-1100$ ] veh./hour. The minor flow generates vehicles at a dynamic rate of [0-700] veh/hour. Each traffic flow is set with a given Origin-Destination (O-D) pair. After 15 minutes, the volumes of all traffic flows start to decrease, while their opposite flows (with swapped O-D pairs) start to be generated. Based on the lanes attached at each traffic light, we set five available actions for the adjustment of signal phases and each of them is a combination of straight, left-turn, and right-turn phases. At each time $t$, the state of an individual traffic light can be detected locally by induction-loop detectors.

We then develop an experimental environment in SUMO based on a real-world traffic dataset [40]. [40] provides a data statistic report for Monaco City by including the behaviors of various kinds of vehicles, road users, and public transport in practical road networks. The traffic data in [40] covers a maximum area of $70 k m^{2}$ around the city. We select an area consisting of 30 intersections with various connected lanes. The settings of traffic flows in the experiments with real-world data are different. Specifically, four traffic flow groups are generated as a multiple of unit flows of 325 veh./hour, with randomly sampled O-D pairs inside given areas.

In our experiments, each traffic light is controlled by the actions decided by the corresponding agent. To ensure the smooth operation of the traffic systems, regular interactions between agents and traffic lights are required. In our experiments, we set $\Delta t$ as a fixed interaction interval of 5 seconds. That is, every 5 seconds, each agent outputs actions and the corresponding traffic signal accordingly adjusts its signal phase. After adjusting all traffic lights, the system is simulated for a duration of 5 seconds until the next decision-making phase. In each episode, the total interaction number is set as 720, resulting in a time horizon of 3600 seconds. In addition, we also set a time slot of 2 seconds as the guard interval after each signal phase switch to ensure traffic safety, corresponding to real-world traffic systems.
2) Baseline Algorithms: We select multiple start-of-the-art algorithms and apply them in traffic light control to make a performance comparison.

- IA2C: IA2C is an MARL algorithm developed in [14] through replacing the Q-learning module of IQL [11] [23] by a A2C module. It is also a decentralized control method since each agent is allowed to learn its own policy and also update value function locally. The learning process of IA2C is based on an assumption that global reward and state could be observed at each agent.
- IA2C with FingerPrint (IA2C_FP): IA2C_FP is proposed in [24] to combine fingerprints of neighbors into local value function. Specifically, each agent learns local policy conditioned on the policy estimation by observing the behaviors of other agents. IA2C_FP has the potential to avoid the nonstationarity problem if each agent only knows the local state, and nonstationary transition problem in experience replay.
- MA2C with NeurComm (MA2C_NC): MA2C_NC is also a MARL algorithm with a core module of differentiable information exchange strategy (NeurComm),

which improves the information acquisition of each agent via information sharing (such as state and behaviors). The shared information is spatially discounted and thus MA2C_NC is able to balance information acquisition and information redundancy at each agent. An LSTM-based model is used to process the combined information and then output control actions.
- MA2C with Consensus Networks (MA2C_CNet): MA2C_CNet [41] maintains a consensus update step that updates the critic at each agent based on a weighted combination of parameter estimates from the closed neighborhood.
- Max-Pressure: Max-Pressure [42] [43] is a popular heuristic algorithm in traffic signal control. With Max-Pressure, each agent selects the action with the maximum pressure of each traffic movement. The traffic movement (see Definition 3.2 in [44]) indicates the traffic status in an intersection by collecting vehicles across the intersection from incoming lanes to outgoing lanes. Thus, the key principle of Max-Pressure is that it greedily takes actions to maximize the throughput of road networks, under the assumption that the downstream lanes have unlimited capacity. Notably, the results of Max-Pressure exhibit only in the part of performance evaluation.
- Agg-A2C: We implement the newly proposed algorithm illustrated in Algorithm 1 to make performance comparison.
3) Training \& Evaluation: Unless indicated otherwise, the details in both training and evaluation phrases are illustrated below.

We train all the algorithms in 1M steps, corresponding to 1388 hours of experiments in a real-world traffic system. Each episode lasts for 1 hour. In each episode, the experimental environment is initialized using a different random seed to enable the diversity of observations, while different algorithms are trained with the same seed. We set the initial learning rate of the actor as $5 \times 10^{-4}$ and the critic as $2.5 \times 10^{-4}$. Both of them are adaptively adjusted during training. The popular optimizer Adam is adopted. The loss function for the actor and the critic is defined in (21) and (22), respectively. The batch size in the replay buffer is set as $|B|=120$. During training, three parameters in the algorithm, i.e., $\alpha, \beta$, and $\gamma$, are set as 0.75, 0.01 and 0.99, respectively. We implement the experimental environments and all algorithms in TensorFlow. All results will be presented as average values and standard deviation calculated over episodes, denoted by solid lines and shadow areas, respectively.

In the evaluation phase, we test all the trained algorithms through total 20 episodes and present the mean results in a single episode. Different random seeds are set to initialize the experimental environments for each episode, which is same with the training phase. To fully evaluate the impact of different algorithms on driving experiences and efficiency, we define four evaluation metrics and present their formal definitions in the following subsection.
4) Performance Metrics: We conduct a performance comparison between Agg-A2C and various baselines by illustrating the results obtained from both the training and evaluation phases, outlined in VI-B1 and VI-B2, respectively. In addition to recording the results related to rewards, we adopt four metrics to evaluate the performance comparison, i.e., average queue length, average car speed, average trip delay, and average intersection delay, which are specifically defined as follows.

- Average Queue Length: As a practical metric that significantly affects the driving experiences of users, queue length refers to the count of vehicles waiting at each incoming lane of a traffic light. By considering a total $N$ intersections, the average queue length is defined as:
$$
\overline{\text { queue }}_{t}=\frac{1}{N} \sum_{i=1}^{N} \text { queue }_{i, t},
$$
where queue ${ }_{i, t}$ is the queue length along each incoming lane at time $t$, defined as:
$$
\text { queue }_{i, t}=\sum_{g \in \mathcal{G}_{j i}, j i \in \mathcal{E}} \text { veh. } t+\Delta t[g] .
$$
Equation (29) refers to the total number of vehicles waiting at all incoming lanes $\mathcal{G}_{j i}$ of intersection $i$. In experiments, the number of vehicles is recorded within $\Delta t$, corresponding to the information collection duration in experimental settings.
- Average Car Speed refers to the mean velocity of all vehicles in the system, which is also a critical factor that indicates the quality of travel experiences and performance of traffic flow. The specific definition is shown as follows:
$$
\overline{\operatorname{speed}}_{t}=\frac{1}{N_{\text {veh. }}[t]} \sum_{i=1}^{N_{\text {veh. }}[t]} \operatorname{speed}_{i, t},
$$
where $N_{\text {veh. }}[t]$ is the instantaneous number of vehicles in the system while speed ${ }_{i, t}$ is the velocity of vehicle $i$ at time $t$.
- Average Trip Delay is defined as the mean trip time of all vehicles in the system, also indicating the quality of travel experiences and performance of traffic flow. The formal definition is shown as follows:
$$
\overline{\text { delay }}_{\text {trip }}=\frac{1}{N_{\text {veh }}} \sum_{i=1}^{N_{\text {veh }}} t_{i, e d}-t_{i, s t},
$$
where $t_{i, e d}$ and $t_{i, s t}$ denote the ending time and starting time, respectively, of the trip of vehicle $i . N_{\text {veh }}$. is the total number of vehicles in the system.
- Average Intersection Delay is a simplified metric of Average Trip Delay, calculated by aggregating the time each vehicle spends traversing intersections on its trip. It is defined as:
$$
\overline{\operatorname{delay}}_{\text {int. }}=\frac{1}{N_{\text {veh. }}[t]} \sum_{i=1}^{N_{\text {veh. }}[t]} \sum_{i n t . \in \mathcal{N}_{\text {veh }}} t_{i, \text { int.,ed }}-t_{i, \text { int.,st }},
$$
where $\mathcal{N}_{v e h_{i}}$ represents set of intersections encountered by vehicle $i$ during its trip.

![](https://cdn.mathpix.com/cropped/91b0d1f0-4382-418d-a6be-7fe6c33247d8-12.jpg?height=537&width=1573&top_left_y=211&top_left_x=249)
Fig. 5: Training performance in different experimental environments.

![](https://cdn.mathpix.com/cropped/91b0d1f0-4382-418d-a6be-7fe6c33247d8-12.jpg?height=496&width=1504&top_left_y=814&top_left_x=275)
Fig. 6: Queue performance in different experimental environments.

## B. Results

1) Training Results: Fig. 5 compares the training performance of different algorithms on simulation data and realworld datasets, respectively. Average episode reward denotes the longer-term time average reward along the time scale of each episode. From two figures in Fig. 5, it is observed that the proposed Agg-A2C converges faster compared with other MARL algorithms. Specifically, both Agg-A2C and MA2C_NC finally converge to a similar performance level while the other three algorithms obtain a lower convergence level. This is because both Agg-A2C and MA2C_NC enhance information acquisition of agents and thus can stabilize the training process of MARL with partial observation. Compared with MA2C_NC, Agg-A2C achieves a faster convergence rate, which is because it incorporates constructed graph signals into a diffusion convolution module rather than directly combining them using a spatially discounted way.
2) Evaluation Results: Fig. 6 Fig. 10 present the evaluation results in two experimental environments with the performance comparison of different algorithms.

Specifically, Fig. 6 shows the statistics results of average queue length at each simulation step in two experimental environments. A natural phenomenon in practical traffic systems is that the queue length will accumulate gradually if the traffic lights are not controlled properly. In Fig. 6, the lower level of average queue length indicates a better traffic management performance achieved by the corresponding algorithm. From Fig. 6 we observe that the average queue length tends to be stable finally based on the decisions of those algorithms. The performance advantage of both Agg-A2C and MA2C_NC in both experimental environments is also observed. Notably, in terms of the final stable queue state, MA2C_NC outperforms Agg-A2C in the experiments on the simulation dataset while a reverse conclusion is drawn in the experiments on the realworld dataset. In addition, we can observe that MaxPressure obtains similar performance compared to our proposed AggA2C algorithm in the synthetic experiments. However, in the experiments with real-world data, the performance gap between Max-Pressure and Agg-A2C is evident. This validates that Agg-A2C is more suitable in practical systems with complex topology since the simulation dataset is acquired from a grid simulation environment.

Fig. 7 shows the results of reward collected at various experimental steps within two experimental environments. Different from the time-average reward in Fig. 5. Fig. 7 shows the step reward at each experiment and thus exhibits a decreasing trend. From Fig. 7(a), it is seen that both Agg-A2C and MA2C_NC achieve better performance compared with MA2C_CNet, IA2C and IA2C_FP while the reward obtained by Agg-A2C and MA2C_NC reaches to a close level finally. According to Fig. 7(b), IA2C exhibits the worst performance while Agg-A2C is the best among the other four algorithms. The performance gap between Agg-A2C and MA2C_NC is apparent, which is similar to the results shown in Fig. 6(b) Consistent with the findings depicted in Fig. 6. Max-Pressure performs well in synthetic experiments but exhibits weak results in real-world data experiments. Overall, the results in Fig. 7(a) further validate the effectiveness of Agg-A2C in

![](https://cdn.mathpix.com/cropped/91b0d1f0-4382-418d-a6be-7fe6c33247d8-13.jpg?height=533&width=1605&top_left_y=236&top_left_x=204)
Fig. 7: Reward performance in different experimental environments.

![](https://cdn.mathpix.com/cropped/91b0d1f0-4382-418d-a6be-7fe6c33247d8-13.jpg?height=490&width=1491&top_left_y=866&top_left_x=292)
Fig. 8: Speed statistics in different experimental environments.

![](https://cdn.mathpix.com/cropped/91b0d1f0-4382-418d-a6be-7fe6c33247d8-13.jpg?height=520&width=1545&top_left_y=1452&top_left_x=258)
Fig. 9: Trip time in different experimental environments.

![](https://cdn.mathpix.com/cropped/91b0d1f0-4382-418d-a6be-7fe6c33247d8-13.jpg?height=516&width=1515&top_left_y=2058&top_left_x=269)
Fig. 10: Waiting results at intersections in different experimental environments.

decentralized control systems with complex topology.
Fig. 8-Fig. 10 present the travel experiences of vehicles affected by different algorithms in both experimental environments. Specifically, Fig. 8 shows the statistics results of average car speed. The larger average speed means that traffic flow is well controlled in the experiment with gradually rising traffic congestion. Fig. 8(a) shows that Agg-A2C, MA2C_NC, and MA2C_CNet finally reach a close performance level and they outperform IA2C and IA2C_FP. However, there is a little performance gap among different algorithms exhibited in Fig. 8(b) In addition, we see the low average speed, which is because the traffic system reaches a congestion state. Nevertheless, both Agg-A2C and MA2C_NC still contain the recovery capacity in such a saturated condition. The reason why traffic saturates to the congestion is that output (trip completion) flow naturally increases in the experiments. Specifically, the output flow is impacted by vehicle accumulation. An intuitive finding is that when vehicle density is low, output flow increases as accumulation grows; when the network becomes more saturated, further accumulation will decrease the output, leading to potential congestion.

Fig. 9 and Fig. 10 show the results of two metrics that influence travel time, i.e., average trip delay and average intersection delay. Specifically, similar to the results in Fig. 8 , the performance of travel time reflects the capacities of algorithms in managing traffic flow as well as recovery in congested conditions. From Fig. 9 we see that Agg-A2C presents a superior traffic control capacity since it ensures that vehicles travel in the lowest time, similar to MA2C_NC and MA2C_CNet. In terms of average intersection delay, three algorithms, i.e., Agg-A2C, MA2C_NC, and MA2C_CNet, obtain similar performance in the experiments based on simulation dataset as shown in Fig. 10(a). In the experiments based on real-world data, Agg-A2C obtains the best performance and presents an apparent advantage as shown in Fig. 10(b). This also validates that Agg-A2C has a better recovery capacity compared with other baseline algorithms in saturated conditions of complex control systems.

## VII. Conclusions

We conclude the paper by emphasizing that the foundation of adaptive decentralized control systems lies in the effective cooperation of agents based on the cost-effective acquisition of environmental information. In this work, we proposed to improve MARL by forming a new information aggregation strategy based on the principle of graph learning. By diffusionaware information aggregation, our new MARL algorithm improves the management efficiency of traffic systems and also enhances travel experiences. To the best of our knowledge, this is the first study that explores diffusion graph convolution in MARL-controlled adaptive decentralized control systems. This work reveals that graph learning is applicable in practical systems with complex topology.

For future work, it is necessary to extend the graph learning based MARL algorithm into generalized traffic systems by including more elements, such as various vehicles, pedestrians, and different road infrastructure. In addition, it is interesting to reveal the theoretical basis of graph learning in decentralized control systems, e.g., to explain how the system scale and topology complexity impact the cooperation of agents.

## References

[1] "Car parc in china from 2011 to 2021," [Online], 2021, https://www. statista.com/statistics/285306/number-of-car-owners-in-china/
[2] P. Hunt, D. Robertson, R. Bretherton, and M. C. Royle, "The scoot on-line traffic signal optimisation technique," Traffic Engineering \& Control, vol. 23, no. 4, 1982.
[3] J. Luk, "Two traffic-responsive area traffic control methods: Scat and scoot," Traffic engineering \& control, vol. 25, no. 1, 1984.
[4] B. P. Gokulan and D. Srinivasan, "Distributed geometric fuzzy multiagent urban traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 11, no. 3, pp. 714-727, 2010.
[5] H. Ceylan and M. G. Bell, "Genetic algorithm solution for the stochastic equilibrium transportation networks under congestion," Transportation Research Part B: Methodological, vol. 39, no. 2, pp. 169-185, 2005.
[6] Y. Zhang, K. Gao, Y. Zhang, and R. Su, "Traffic light scheduling for pedestrian-vehicle mixed-flow networks," IEEE Transactions on Intelligent Transportation Systems, vol. 20, no. 4, pp. 1468-1483, 2018.
[7] Y. Guan, Y. Ren, Q. Sun, S. E. Li, H. Ma, J. Duan, Y. Dai, and B. Cheng, "Integrated decision and control: toward interpretable and computationally efficient driving intelligence," IEEE transactions on cybernetics, 2022.
[8] Z. Ye, K. Wang, Y. Chen, X. Jiang, and G. Song, "Multi-uav navigation for partially observable communication coverage by graph reinforcement learning," IEEE Transactions on Mobile Computing, 2022.
[9] L. Han, P. Sun, Y. Du, J. Xiong, Q. Wang, X. Sun, H. Liu, and T. Zhang, "Grid-wise control for multi-agent reinforcement learning in video game ai," in International Conference on Machine Learning. PMLR, 2019, pp. 2576-2585.
[10] H. Wei, G. Zheng, V. Gayah, and Z. Li, "Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation," ACM SIGKDD Explorations Newsletter, vol. 22, no. 2, pp. 12-18, 2021.
[11] M. Tan, "Multi-agent reinforcement learning: Independent vs. cooperative agents," in Proceedings of the tenth international conference on machine learning, 1993, pp. 330-337.
[12] M. A. Wiering, "Multi-agent reinforcement learning for traffic light control," in Machine Learning: Proceedings of the Seventeenth International Conference (ICML'2000), 2000, pp. 1151-1158.
[13] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto," IEEE Transactions on Intelligent Transportation Systems, vol. 14, no. 3, pp. 1140-1150, 2013.
[14] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 3, pp. 1086-1095, 2019.
[15] P. Zhou, X. Chen, Z. Liu, T. Braud, P. Hui, and J. Kangasharju, "Drle: decentralized reinforcement learning at the edge for traffic light control in the iov," IEEE Transactions on Intelligent Transportation Systems, vol. 22, no. 4, pp. 2262-2273, 2020.
[16] Y. Wang, T. Xu, X. Niu, C. Tan, E. Chen, and H. Xiong, "Stmarl: A spatio-temporal multi-agent reinforcement learning approach for cooperative traffic light control," IEEE Transactions on Mobile Computing, 2020.
[17] T. Tan, F. Bao, Y. Deng, A. Jin, Q. Dai, and J. Wang, "Cooperative deep reinforcement learning for large-scale traffic grid signal control," IEEE transactions on cybernetics, vol. 50, no. 6, pp. 2687-2700, 2019.
[18] J. Chung, C. Gulcehre, K. Cho, and Y. Bengio, "Empirical evaluation of gated recurrent neural networks on sequence modeling," arXiv preprint arXiv:1412.3555, 2014.
[19] W. Hua, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in the 24th ACM SIGKDD International Conference, 2018.
[20] M. Aslani, M. S. Mesgari, and M. Wiering, "Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disruption events," Transportation Research Part C: Emerging Technologies, vol. 85, pp. 732-752, 2017.
[21] J. R. Kok and N. Vlassis, "Collaborative multiagent reinforcement learning by payoff propagation," Journal of Machine Learning Research, vol. 7, pp. 1789-1828, 2006.

[22] C. Guestrin, D. Koller, and R. Parr, "Multiagent planning with factored mdps," Advances in neural information processing systems, vol. 14, 2001.
[23] G. Tesauro, "Extending q-learning to general adaptive multi-agent systems," Advances in neural information processing systems, vol. 16, 2003.
[24] J. Foerster, N. Nardelli, G. Farquhar, T. Afouras, P. H. Torr, P. Kohli, and S. Whiteson, "Stabilising experience replay for deep multi-agent reinforcement learning," in International conference on machine learning. PMLR, 2017, pp. 1146-1155.
[25] L. S.-T. Memory, "Long short-term memory," Neural computation, vol. 9, no. 8, pp. 1735-1780, 2010.
[26] H. S. Witsenhausen, "A counterexample in stochastic optimum control," SIAM Journal on Control, vol. 6, no. 1, pp. 131-147, 1968.
[27] C. Eksin, P. Molavi, A. Ribeiro, and A. Jadbabaie, "Bayesian quadratic network game filters," IEEE transactions on signal processing, vol. 62, no. 9, pp. 2250-2264, 2014.
[28] L. Prashanth and S. Bhatnagar, "Reinforcement learning with function approximation for traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 12, no. 2, pp. 412-421, 2010.
[29] E. Tolstaya, F. Gama, J. Paulos, G. Pappas, V. Kumar, and A. Ribeiro, "Learning decentralized controllers for robot swarms with graph neural networks," in Conference on robot learning. PMLR, 2020, pp. 671-682.
[30] M. Eisen, C. Zhang, L. F. Chamon, D. D. Lee, and A. Ribeiro, "Learning optimal resource allocations in wireless systems," IEEE Transactions on Signal Processing, vol. 67, no. 10, pp. 2775-2790, 2019.
[31] F. Gama, A. G. Marques, G. Leus, and A. Ribeiro, "Convolutional neural network architectures for signals supported on graphs," IEEE Transactions on Signal Processing, vol. 67, no. 4, pp. 1034-1049, 2018.
[32] W. Yue, C. Li, Y. Chen, P. Duan, and G. Mao, "What is the root cause of congestion in urban traffic networks: Road infrastructure or signal control?" IEEE Transactions on Intelligent Transportation Systems, 2021.
[33] S. Wang, C. Li, W. Yue, and G. Mao, "Network capacity maximization using route choice and signal control with multiple od pairs," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 4, pp. 1595-1611, 2019.
[34] L. Wu, M. Wang, D. Wu, and J. Wu, "Dynstgat: Dynamic spatialtemporal graph attention network for traffic signal control," in Proceedings of the 30th ACM International Conference on Information \& Knowledge Management, 2021, pp. 2150-2159.
[35] S.-H. Teng et al., "Scalable algorithms for data and network analysis," Foundations and Trends® in Theoretical Computer Science, vol. 12, no. 1-2, pp. 1-274, 2016.
[36] A. Sandryhaila and J. M. Moura, "Big data analysis with signal processing on graphs: Representation and processing of massive data sets with irregular structure," IEEE signal processing magazine, vol. 31, no. 5, pp. 80-90, 2014.
[37] S. Chen, R. Varma, A. Sandryhaila, and J. Kovačević, "Discrete signal processing on graphs: Sampling theory," IEEE transactions on signal processing, vol. 63, no. 24, pp. 6510-6523, 2015.
[38] K. Cho, B. Van Merriënboer, D. Bahdanau, and Y. Bengio, "On the properties of neural machine translation: Encoder-decoder approaches," arXiv preprint arXiv:1409.1259, 2014.
[39] D. Krajzewicz, J. Erdmann, M. Behrisch, and L. Bieker, "Recent development and applications of sumo-simulation of urban mobility," International journal on advances in systems and measurements, vol. 5, no. 3\&4, 2012.
[40] L. Codeca and J. Härri, "Monaco sumo traffic (most) scenario: A 3d mobility scenario for cooperative its," EPiC Series in Engineering, vol. 2, pp. 43-55, 2018.
[41] K. Zhang, Z. Yang, H. Liu, T. Zhang, and T. Basar, "Fully decentralized multi-agent reinforcement learning with networked agents," in International Conference on Machine Learning. PMLR, 2018, pp. 5872-5881.
[42] P. Varaiya, "The max-pressure controller for arbitrary networks of signalized intersections," in Advances in dynamic network modeling in complex transportation systems. Springer, 2013, pp. 27-66.
[43] -, "Max pressure control of a network of signalized intersections," Transportation Research Part C: Emerging Technologies, vol. 36, pp. 177-195, 2013.
[44] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining, 2019, pp. 1290-1298.
Yao Zhang is currently a Post-Doctoral Researcher with Northwestern Polytechnical University, Xi'an, China. He received the Ph.D. degree in Telecommunication Engineering from Xidian University, Xi'an, China, in 2020. He was a Research Assistant and Post-Doctoral Fellow with The Hong Kong Polytechnic University in 2019 and 2021, respectively. His current research interests include edge intelligence, crowdsensing, and networked autonomous driving.

Zhiwen Yu (Senior Member, IEEE) received the Ph.D. degree of engineering in computer science and technology from Northwestern Polytechnical University, in 2005. He is currently a professor at Northwestern Polytechnical University, China. He has worked as a research fellow at the Academic Center for Computing and Media Studies, Kyoto University, Japan, from February 2007 to January 2009, and a postdoctoral researcher at the Information Technology Center, Nagoya University, Japan, in 2006-2007. He has been an Alexander von Humboldt fellow at Mannheim University, Germany, from November 2009 to October 2010. His research interests include pervasive computing, context-aware systems, human-computer interaction, mobile social networks, and personalization.

Jun Zhang (Fellow, IEEE) received the B.Eng. degree in Electronic Engineering from the University of Science and Technology of China in 2004, the M.Phil. degree in Information Engineering from the Chinese University of Hong Kong in 2006, and the Ph.D. degree in Electrical and Computer Engineering from the University of Texas at Austin in 2009. He is an Associate Professor in the Department of Electronic and Computer Engineering at the Hong Kong University of Science and Technology. His research interests include wireless communications and networking, mobile edge computing and edge AI, and cooperative AI. Dr. Zhang co-authored the book Fundamentals of LTE (Prentice-Hall, 2010). He is a co-recipient of several best paper awards, including the 2021 Best Survey Paper Award of the IEEE Communications Society, the 2019 IEEE Communications Society \& Information Theory Society Joint Paper Award, and the 2016 Marconi Prize Paper Award in Wireless Communications. Two papers he co-authored received the Young Author Best Paper Award of the IEEE Signal Processing Society in 2016 and 2018, respectively. He also received the 2016 IEEE ComSoc Asia-Pacific Best Young Researcher Award. He is an Editor of IEEE Transactions on Communications, IEEE Transactions on Machine Learning in Communications and Networking, and was an editor of IEEE Transactions on Wireless Communications (2015-2020). He served as a MAC track co-chair for IEEE Wireless Communications and Networking Conference (WCNC) 2011 and a co-chair for the Wireless Communications Symposium of IEEE International Conference on Communications (ICC) 2021. He is an IEEE Fellow and an IEEE ComSoc Distinguished Lecturer.

Liang Wang received the Ph.D. degree in computer science from the Shenyang Institute of Automation (SIA), Chinese Academy of Sciences, Shenyang, China, in 2014. He is currently an associate professor at Northwestern Polytechnical University, Xi'an, China. His research interests include ubiquitous computing, mobile crowd sensing, and data mining.

Tom H. Luan (Senior Member, IEEE) received the B.E. degree from the Xi'an Jiaotong University, China, the Master degree from the Hong Kong University of Science and Technology, Hong Kong, and the Ph.D. degree from the University of Waterloo, Canada, all in Electrical and Computer Engineering. During 2013 to 2017, Dr. Luan was a Lecturer in Mobile and Apps at the Deakin University, Australia. Since 2017, he is with the School of Cyber Engineering in Xidian University, China, as a professor. His research mainly focuses on the content distribution and media streaming in vehicular ad hoc networks and peer-to-peer networking, and protocol design and performance evaluation of digital network and edge computing. Dr. Luan has published over 150 peer reviewed papers in journal and conferences, including IEEE TON, TMC, TMM, TVT and Infocom. He won the 2017 IEEE VTS Best Land Transportation Best Paper award, and IEEE ICCS 2018 best paper award.

Bin Guo (Senior Member, IEEE) received the PhD degree in computer science from Keio University, Minato, Japan, in 2009. He is currently a professor with Northwestern Polytechnical University, Xi'an, China. He was a postdoctoral researcher with the Institut TELECOM SudParis, France. His research interests include ubiquitous computing, mobile crowd sensing, and human-computer interaction.

Chau Yuen (Fellow, IEEE) received his B.Eng. and Ph.D. from Nanyang Technological University (NTU), Singapore, in 2000 and 2004, respectively. He was a Post-Doctoral Fellow with Lucent Technologies Bell Labs, Murray Hill, in 2005, and a Visiting Assistant Professor with The Hong Kong Polytechnic University in 2008. From 2006 to 2010, he was with the Institute for Infocomm Research (12R), Singapore. From 2010 to March of 2023, he was with the Singapore University of Technology and Design. Since April 2023, he has been with the School of EEE, NTU.


[^0]:    Y. Zhang, L. Wang, and B. Guo are with the School of Computer Science, Northwestern Polytechnical University, Xi'an, China.
    Z. Yu is with Harbin Engineering University, and also with the School of Computer Science, Northwestern Polytechnical University, Xi'an, China.
    J. Zhang is with the Department of Electronic and Computer Engineering, Hong Kong University of Science and Technology, Hong Kong.
    T. H. Luan is with the School of Cyber Engineering, Xidian University, Xi'an, China.
    C. Yuen is with the School of Electrical and Electronics Engineering, Nanyang Technological University, Singapore.
    J. Zhang is the corresponding author, Email: eejzhang@ust.hk.

