# Improving the generalizability and robustness of large-scale traffic signal control 

Tianyu Shi<br>Department of Civil Engineering, University of Toronto, 35 St. George Street,Toronto, Ontario, M5S 1A4, Canada<br>François-Xavier Devailly, Denis Larocque, Laurent Charlin<br>Department of Decision Sciences at HEC Montreal,Quebec, Canada


#### Abstract

A number of deep reinforcement-learning (RL) approaches propose to control traffic signals. Compared to traditional approaches, RL approaches can learn from higher-dimensionality input road and vehicle sensors and better adapt to varying traffic conditions resulting in reduced travel times (in simulation). However, these RL methods require training from massive traffic sensor data. To offset this relative inefficiency, some recent RL methods have the ability to first learn from small-scale networks and then generalize to unseen city-scale networks without additional retraining (zero-shot transfer). In this work, we study the robustness of such methods along two axes. First, sensor failures and GPS occlusions create missing-data challenges and we show that recent methods remain brittle in the face of these missing data. Second, we provide a more systematic study of the generalization ability of RL methods to new networks with different traffic regimes. Again, we identify the limitations of recent approaches. We then propose using a combination of distributional and vanilla reinforcement learning through a policy ensemble. Building upon the state-of-the-art previous model which uses a decentralized approach for large-scale traffic signal control with graph convolutional networks (GCNs), we first learn models using a distributional reinforcement learning (DisRL) approach. In particular, we use implicit quantile networks (IQN) to model the state-action return distribution with quantile regression. For traffic signal control problems, an ensemble of standard RL and DisRL yields superior performance across different scenarios, including different levels of missing sensor data and traffic flow patterns. Furthermore, the learning scheme of the resulting model can improve zero-shot transferability to different road network structures, including both synthetic networks and real-world networks (e.g., Luxembourg, Manhattan). We conduct extensive experiments to compare our approach to multi-agent reinforcement learning and traditional transportation approaches. Results show that the proposed method improves robustness and generalizability in the face of missing data, varying road networks, and traffic flows.


Keywords: Distributional reinforcement learning, Graph neural networks, Policy ensemble, Robustness, Generalizability, Traffic signal control.

## 1. Introduction

As the number of cars on our roads continues to rise it is imperative to adapt road networks to minimize congestion. Developing robust yet efficient traffic control strategies is a powerful mitigator [Wei et al., 2018; Devailly et al., 2021; Wei et al., 2019]. Powerful traffic signal control (TSC) methods, for example, based on deep reinforcement learning Silver et al. [2017], now exist to optimize the control signal phase (e.g., red or green). They learn from and use available historical and real-time traffic and vehicle data [Shi et al., 2019; Essa and Sayed, 2020; Wei et al., 2019; Varaiya, 2013].

[^0]Real-time data can be collected from the built-in sensors of the vehicles and then transmitted to the control system to help in decision-making (e.g., to free busy lanes by changing the phase of the TSC) [Zhang et al., 2020b]. However, missing values in the collected data from vehicles [Nanthawichit et al., 2003], (e.g., caused by GPS occlusions and transmission delays) - are common. Downstream, missing data will introduce uncertainty in the observations of the system, which will then be challenging for the decision-making module. Controlling traffic signals under these exogenous sources of uncertainty requires robust control policies.

A second challenge is that traffic conditions can be non-stationary because of singular events such as accidents and construction and also due to recurring patterns (e.g., periodic daily and weekly ones). They can also evolve over time as a result of other infrastructure changes (e.g., new roads nearby). As a result, it is advantageous to use control policies that can adapt to new scenarios, varying traffic-flow patterns, and even allow deployment across networks of different scales.

The ability to obtain policies that are both robust (to sensor failures) and that can generalize to new situations (traffic and networks) is important for deploying control policies in complex road systems that are ubiquitous in our cities. Current methods do not yield policies with both desiderata (we show this below). This is the gap we address in this paper. Next, we introduce the classes of existing approaches for traffic signal control.

First, hand-crafted policies for TSCs form a class of traditional approaches. For example, fixed-time approaches [Koonce and Rodegerdts, 2008] define a fixed cycle length and phase time for each intersection based on the road configuration. Greedy [Varaiya, 2013] maximizes the throughput of the road networks by greedily picking the phase that can maximize the pressure. In principle, hand-crafted policies generalize across networks and traffic conditions. However, they rely on unrealistic assumptions, such that the road lanes have unlimited capacity and that the traffic flow is constant. As a result, their application in real-world and complex road networks is limited [Varaiya, 2013].

Reinforcement learning (RL), a formalism for sequential decision-making, is proving to be an effective tool to learn complex policies for diverse traffic-control problems [Wei et al., 2018, 2019; Chu et al., 2019]. RL models traffic signals as agents that use the current state of the environments (e.g., the position of all nearby vehicles) to control the light phase. Reinforcement learning agents are trained to maximize a utility function called a reward. For traffic-signal control, rewards are often taken to be proxies of the traffic efficiency, measured, for example, as the inverse (vehicle) delay or queue length. In simulation, RL has been trained to control traffic lights in real-world road networks and outperforms hand-crafted policies [Wei et al., 2018; Koonce and Rodegerdts, 2008].

RL has shown robustness in small-scale road networks (one to five intersections). In particular, the standard Deep Q-Networks (DQNs) for RL, using a replay buffer to store previous experiences, have demonstrated a level of generalizability for different traffic demands. [Rodrigues and Azevedo, 2019; Zhang et al., 2020b]. Figure 1 shows that DQNs still suffer from a performance decrease when faced with missing data. The performance further decreases in larger road networks.

Generalizability is also important for RL policies since training RL agents is computationally costly even for small-scale networks. To scale agents to larger-scale road networks (of the order of neighborhoods or whole cities) with different traffic flow patterns, Wei et al. [2019] and Devailly et al. [2021] explore scalable and decentralized multi-agent reinforcement learning (MARL) approaches. In particular, to encourage better utilization of the spatial-temporal information, researchers model the road network using graph neural networks [Zhou et al., 2018] trained with RL to encourage cooperation [Wei et al., 2019] and improve transferability [Devailly et al., 2021].

We are interested in further studying these approaches. In particular, we investigate their robustness to missing data as well as their ability to generalize to larger-size networks with different traffic regimes.

We introduce an initial experiment to demonstrate the limitation of current deep-reinforcement learning approaches. We learn a traffic signal control agent based on decentralized independent deep reinforcement learning [Rodrigues and Azevedo, 2019]. We also add a few standard Deep RL tricks: Double Q-Learning [Hasselt, 2010] to prevent overestimation and to stabilize the learning process, and parameter noise for exploration [Fortunato et al., 2017]. The experiment compares the performance of this Deep RL agent

![](https://cdn.mathpix.com/cropped/9132de24-4c2f-47fc-9da6-422646d21e92-03.jpg?height=518&width=778&top_left_y=200&top_left_x=666)
Figure 1: Sensor failures can create larger delays in large networks compared to small networks. In the experiment, the large-scale network has 30 intersections while the small-scale network has 3 intersections. We tune the traffic demand parameter so that both small and large networks have a similar queue length. As a result, we can obtain a comparable baseline (shown in green).

![](https://cdn.mathpix.com/cropped/9132de24-4c2f-47fc-9da6-422646d21e92-03.jpg?height=509&width=780&top_left_y=947&top_left_x=675)
Figure 2: The comparison of different road networks given different traffic demands. In the test, we tune the arrival rate to make two networks have similar congestion (i.e., average queue length across the whole simulation steps), then increase the traffic regime (density) by two times to simulate the demand surge.

trained on a small network with 3 intersections and tested on the same small network as well as a larger one with 30 intersections. Sensor failures are also presented in the test scenarios (the exact setup is described later 4.1).

As noted above, we find that faced with sensor failures, the RL agent performs comparatively worse in a large road network versus in a small one (Figure 1). Furthermore, we find that when demand surges, ${ }^{1}$ the performance decreases more in the large road network (Figure 2). This result demonstrates that a shift in the distribution of network architectures and the distribution of demand hinders the robustness of reinforcement learning approaches. These observations 1 and 2 motivate the development of robust and transferable Deep RL-based methods for traffic signal control.

In this work, we propose RGLight, a method that can further improve both the robustness and generalizability of traffic-signal controllers compared to previous works (as shown in Table 1). RGLight uses distributional RL (DisRL) [Bellemare et al., 2017; Dabney et al., 2018a]. Compared to standard RL that estimates the mean value of returns (actions in each state), DisRL constructs a (full) distribution over returns. DisRL tends to improve the stability of the learning process, i.e., improve convergence, especially in dynamic environments [Bellemare et al., 2017; Lyle et al., 2019]. Until now, DisRL instantiations focus on the single-agent setting without exogenous uncertainty. We conjecture that DisRL can also improve the

[^1]learning stability in multi-agent settings and in particular in large-scale traffic signal control settings.
Building upon the prior work of IGRL [Devailly et al., 2021], we find that a policy ensemble that combines distributional and deterministic modeling further boosts the generalizability of IGRL across a number of scenarios.

We also propose several criteria to evaluate the robustness and generalizability of the learned policies and conduct extensive experiments to evaluate RGLight in both real-world settings and synthetic settings. Results show that RGLight improves the robustness and generalizability of traffic signal control compared to several state-of-the-art baselines.

To summarize, our main contributions are:

- A method based on a policy ensemble of distributional RL and standard graph-based RL for traffic signal control. Our approach focuses on improving the overall generalization performance and robustness of the trained RL policies.
- An empirical evaluation with different types of missing values, flow patterns, and network structures using both synthetic and real-world road networks. We compare approaches using an evaluation matrix to provide a more systematic analysis of the generalization ability of different models. We highlight that RGLight outperforms several state-of-the-art baselines.

## 2. Background and Related work

### 2.1. RL-based Traffic Signal Control

The very first implementation of RL in TSC uses tabular Q-Learning to learn from a single intersection [Wiering et al., 2004]. Cai et al. [2009] then uses RL with function approximations. However, most previous investigations are limited to toy scenarios. To develop RL methods for more realistic traffic data, researchers turned their attention to deep RL. Wei et al. [2018]; Shabestary and Abdulhai [2022] show that deep reinforcement learning can dynamically adjust to real-time traffic. However, the high dimension of the joint action space still limits the scalability of centralized RL approaches.

### 2.2. Large-Scale Traffic Signal Control

Multi-agent Reinforcement Learning (MARL) is introduced to improve the scalability of RL agents by using a decentralized control framework. Chu et al. [2019] use advantage actor-critic (A2C) as a large-scale TSC method. To be specific, neighbors' information is adapted to improve sample efficiency and promote cooperative strategy. Furthermore, a spatial discount factor is introduced to improve the learning efficiency, i.e. to reduce fitting difficulty. To enable cooperation of traffic signals, recent works study how to encourage cooperation through graph representation learning. Wei et al. [2019] propose to use a graph attention neural network in the setting of large-scale road networks with hundreds of traffic signals. They model each TSC as an agent. Agents learn to communicate by attending to the representations of neighboring intersections. Their results demonstrate the effectiveness of the attention mechanism to help cooperation and achieve superior performance over state-of-the-art methods. Concurrently, Devailly et al. [2021] further exploit the vehicular data at its finest granularity by representing every vehicle as a node. They demonstrate the flexibility of GCNs, which can enable transferability to unseen road networks. However, neither of these works evaluates their methods under exogenous uncertainties.

### 2.3. Robustness in Traffic Signal Control

There are several factors that could affect the model's robustness, such as sensor failures and demand surges. In transportation research, a very straightforward way to solve the exogenous uncertainty problem from sensor failure is to use imputation methods [Tang et al., 2015; Chen et al., 2019, 2021]. For example, recent work uses a variational Bayes approach to predict missing values accurately [Chen et al., 2019]. Graph Neural Network (GNN) can also be an efficient and effective tool for recovering information from malfunctioning sensors [Wu et al., 2020b]. Bayesian multiple imputation and bootstrap have also been used
to approximate the distribution of the training set in order to estimate the state-action value function given missing data [Lizotte et al., 2008].

Such methods are tailored to sensor failures and do not solve problems related to demand surges and different road networks. Therefore, we do not focus on imputation methods here.

Recently, deep RL has proved to be robust in small-scale networks under the impact of special events, such as demand surges, sensor failures, and partial detection. Rodrigues and Azevedo [2019] developed the callback-based framework to enable flexible evaluation of different deep RL configurations under special events. They concluded that when training in scenarios with sensor failures, the RL approach can be quite robust to the wide sensor failure and demand surge problems. Zhang et al. [2020b] demonstrate that deep RL agents can be robust within the partially detected intelligent transportation systems (PDITS), which is a partially observable Markov decision process (POMDP) in the RL community, in which only part of vehicle information can be acquired. They have conducted experiments under different detection rates and report that the RL-based control method can improve travel efficiency even with a low detection rate. However, their evaluation scenario is limited to one to five intersection cases. Most importantly, they have not further discussed how to improve the robustness based on previous reinforcement learning methods. Our model can be extended to a large-scale network. Ghanadbashi et al. [2023] introduces a model called OnCertain to improve decision-making in self-adaptive systems that interact with each other in dynamic environments. The proposed system can handle uncertainty caused by unpredictable and rare events while having limited information about the environment.

### 2.4. Generalization in Traffic Signal Control

The training mechanism for Deep RL follows a trial-and-error approach and is computationally expensive (see chapter 4 in Sutton and Barto [2018]). For traffic signal control, training models on large-scale networks or using a variety of different traffic demands quickly becomes prohibitive [Wei et al., 2019]. As a result, designing methods that can learn on smaller networks and transfer their knowledge to large-scale ones can be beneficial.

Recently, meta-RL ${ }^{2}$ has been applied to traffic signal control problems. Zang et al. [2020] propose to use value-based meta-reinforcement learning for traffic signal control which includes periodically alternating individual-level adaptation and global-level adaptation. Based on the previous work [Zang et al., 2020], Zhu et al. [2023] take the policies of neighbor agents into consideration and consider learning a latent variable to represent task-specific information to not only balance exploration and exploitation but also help learn the shared structures of reward and transition across tasks. Zhang et al. [2020a] design a WGAN-based [Arjovsky et al., 2017] flow generator to generate different traffic flows to improve the generalization ability of TSC models to different traffic flow environments. However, MetaLight [Zang et al., 2020] considers training on larger-scale networks, then testing on a subset of training networks or smaller networks. Recently, GNNs have demonstrated generalizability to different road structures and traffic flow rates or demands. Nishi et al. [2018] stack multiple GCN layers onto neural networks to improve the generalizability to different vehicle generation rates during training. Wei et al. [2019] use graph attentional networks to facilitate communication and promote cooperation among intersections. Devailly et al. [2021] represent traffic entities as nodes in the graph to enable generalizability to new road networks, traffic distributions, and traffic regimes.

### 2.5. Summary of Previous Work on Robustness and Generalizability for Traffic Signal Control

Table 1 summarizes and compares the previous works with respect to the following aspects: 1. Generalizability to different networks and traffic flows or demands, and 2. Robustness to sensor failures (noise).

[^2]Deep reinforcement learning methods have demonstrated robustness to sensor failures [Tan et al., 2020; Rodrigues and Azevedo, 2019]. Furthermore, by using the transfer learning technique [Tan et al., 2020], the trained model can also handle demand surges. However, the above methods do not adapt to new road networks. At best these methods require a fine-tuning step before being deployed on a new network.

Some work proposes using meta-learning to improve the generalizability to different road networks and traffic flow distributions [Zang et al., 2020; Zhu et al., 2023; Zhang et al., 2020a]. However, the training data sets usually include more scenarios than the testing sets, or the testing sets are a subset of training sets [Zang et al., 2020]. Furthermore, MetaLight [Zang et al., 2020] still needs to re-train its model parameter on new intersections. As a result, they cannot perform zero-shot transfer to new road networks.

Recently, graph-convolutional networks have demonstrated their ability to further improve generalizability, enabling zero-shot transfer learning to new road structures and traffic settings that have never been experienced during training. In summary, IGRL Devailly et al. [2021] is the only work that can enable zero-shot transfer learning for new scenarios. Therefore, we choose the IGRL model and its variant as our reinforcement learning baseline methods.

In this work, we build upon the previous work [Devailly et al., 2021] and systematically evaluate the transferability of IGRL. We are the first to jointly improve generalizability to different networks and robustness to sensor failures and demand surges.

Table 1: Previous works address generalization and robustness separately. RGLight, the method proposed in this paper, studies their combination.
| Method | Disjoint train \& test networks | Varying Traffic flows (demand) | Sensor failure (noise) |
| :--- | :--- | :--- | :--- |
| MetaLight [Zang et al., 2020] | (1) | (D) | ○ |
| MetaVIM [Zhu et al., 2023] | (1) | (D) | ○ |
| GeneraLight [Zhang et al., 2020a] | (1) | (1) | ○ |
| GCN + RL [Nishi et al., 2018] | ○ | ○ | ○ |
| CoLight [Wei et al., 2019] | ○ | ○ | ○ |
| IGRL [Devailly et al., 2021] | ● | ● | ○ |
| Transfer learning+Dueling DQN [Wu et al., 2020a] | ○ | ● | ○ |
| Call-back based Deep RL [Rodrigues and Azevedo, 2019] | ○ | ○ | ● |
| Robust TSC [Tan et al., 2020] | ○ | ○ | ● |
| Interpolation-based robust feedback controller [Komarovsky and Haddad, 2019] | ○ | ● | ○ |
| RGLight (this paper) | • | • | • |


- investigated; ○ : not investigated; (D : partly investigated. In particular, Meta-learning methods generalize to different networks or different traffic flows by re-training the model parameters given the new network. In other words, they do not perform zero-shot transfer learning.


## 3. Methodology

The proposed framework is shown in Figure 3. Like Devailly et al. [2021], we first encode the road network around each TSC including the moving components as a graph with nodes and edges. We abstract each vehicle feature (V), lane feature (L), connection feature (C), and traffic signal controller (TSC) feature as nodes of the graph (Section 3.1). Then a representation of the graph is learned using a graph convolutional network (GCN), see Section 3.2.

We train the GCN to estimate state-action values (or returns) either using a standard RL objective (Section 3.2) or a DisRL objective (Section 3.3). In standard RL, the GCN provides a graph representation embedding $\psi$ (Figure 3 right branch). In DisRL, we combine the embedding with an embedding function $\phi(\cdot)$ (Figure 3 left branch). We then combine the values of the returns estimated by the DisRL and the standard RL objectives (Section 3.4).

The combined estimated returns can then be decoded (greedily) to obtain the agent's action. Once an action $a_{t}$ is executed, the environment changes (e.g., following a micro-traffic simulator) and the agent can then pick its next action $\left(a_{t+1}\right)$. In practice, we assume that the agent can execute an action every second (i.e., a timestep lasts one second).

From Figure 3, we can find that on the right (traditional DQN/IGRL), pointwise estimates of state-action returns are used (one point per action/color) while on the left, multiple samples (i.e. multiple points per

![](https://cdn.mathpix.com/cropped/9132de24-4c2f-47fc-9da6-422646d21e92-07.jpg?height=751&width=783&top_left_y=195&top_left_x=688)
Figure 3: Framework overview (inspired by Dabney et al. [2018a]). The graph (nodes and edges) encodes the structure of the road network. The current state of the road network at each time step is encoded as node features in this graph. The graph is modeled using a graphical convolutional network (GCN). The parameters of the GCN are learned using one of two objectives. Either the standard RL objective [Devailly et al., 2021] which estimates pointwise state-action returns. Either the distributional RL objective for which multiple samples (left branch, multiple points per action/color) are drawn from quantiles and implicitly define the distribution of state-action returns for all actions (right branch, one point per action/color). In both cases, an embedding function $\psi$ is used followed by a non-linear layer (not represented on the figure) to provide the value function $Q(s, a)$. In the distributional RL case, the embedding is combined with a quantile embedding $\phi$. Mathematical details are provided in Sections 3.2 and 3.3.

action/color) are drawn from quantiles and implicitly define the distribution. of state-action returns for all actions.
3.1. Agent Design
3.1.1. State space

Given the state observation for each signal controller $i$, the state-action pairs for each TSC are denoted $\left(s_{i}, a_{i}\right) \in S \times A, i=1, \ldots, K$.

We assume that there are $K$ intersections in the system and each agent, i.e., TSC, can observe part of the system state $s \in S$. The number of layers in the GCN defines how large the observable part of the state space is for a given agent. For instance, when using only 2-3 layers, given the architecture of the GCN, only information regarding a local intersection (connectivity features corresponding to controllable connections and traffic features corresponding to immediately inbound and outbound lanes) is perceivable to that intersection's agent. Based on [Devailly et al., 2021], we consider the following features in each entity:

- TSC feature: represents the state of a controller. The features are the number of seconds since a traffic controller performed its last phase switch.
- Connection feature: represents the state of an existing link between an entry lane and an exit lane. For example, the connection exists between an entry lane A and an exit lane B if a vehicle on lane A is allowed to continue its travel to lane B. The features in the connection feature are whether a connection is opened under the current phase; whether an open connection between an entry and an exit lane has priority or not; the number of switches the controller has to perform before the next opening of a given connection; and whether the next opening of the connection will have priority or not.

- Lane feature: represents the state of a lane. It includes the length of the lane.
- Vehicle feature: represents the state of a vehicle which includes its current speed and position on the current lane as a feature.

3.1.2. Action space

At every intersection of the road network, there is a predefined logical program, composed of a given number of phases, depending on the roads, lanes, and the connection information. The program is given by the road network. The binary action of the agent is either to switch to the next phase or prolong the current phase. This modelling is compatible with TSCs using different programs.
3.1.3. Reward function

Each agent $i$ obtains a reward $r_{i}^{t}$ at time $t$ from the environment. In this paper, we want to minimize the travel time of the vehicles. The reward is defined as the negative sum of total queue lengths per intersection $q, r_{i}^{t}=-\sum_{l} q_{i, l}^{t}$. where $q_{i, l}^{t}$ is the queue length on the lane $l$ at time $t$.
3.2. Graph Representation Learning on Different Nodes
3.2.1. Graph representation using a GCN

As in Devailly et al. [2021], we encode the state of the network as a graph. Traffic signal controllers, lanes, connections between lanes, and vehicles are nodes in this graph. Edges connect nodes that are adjacent on the road network (e.g., a vehicle node to its current lane node or a lane node to its connections with a neighbor lane).

The graph is encoded using its adjacency matrix $A$ and it is processed by a graph convolutional network (GCN) [Kipf and Welling, 2017; Liu and Zhou, 2020]. The GCN propagates information between nodes to obtain a representation $H^{n}$ at each layer $n$ :

$$
H^{n+1}=\sigma\left(D^{-\frac{1}{2}} A D^{-\frac{1}{2}} H^{n} W^{n}\right)
$$

where $D$ is a (diagonal) degree matrix $\left(D_{i i}=\sum_{j} A_{i j}\right)$ which normalizes $A$ using its number of neighbors, $W^{n}$ are learned parameters and $\sigma$ is the sigmoid activation function [Kipf and Welling, 2017].

Along with the graph structure, nodes and edges can have features $X$. These features are used to obtain the first-layer representation:

$$
H^{0}=\sigma\left(W^{0 \top} X+b^{0}\right)
$$

where $W^{0}$ and $b^{0}$ are learned parameters.
Assuming $N$ hidden layers, we use the last-layer representation $H^{N}$ to predict a value function. Let $\psi: \mathcal{X} \rightarrow \mathbb{R}^{d}$ be an embedding function parameterized by the GCN layers. We add a subsequent fullyconnected layer to map $\psi(x)$ to the estimated action values, such that $Q(x, a) \equiv f(\psi(x))_{a}$, where $a$ in $f(\cdot)_{a}$ indexes the output action. We can get the estimated Q values as:

$$
Q(s, a)=\left(H^{N} W_{p}+b_{p}\right)_{(s, a)},
$$

where $W_{p} \in R^{c \times p}$ and $b_{p} \in R^{p}$ are parameters of the neural networks, and $p$ is the number of phases (action space).

In Deep RL, the objective to optimize at each time step $t$ is

$$
\mathcal{L}(\theta)=\left(y_{t}-Q\left(s_{t}, a_{t} ; \theta\right)\right)^{2},
$$

where $y_{t}=r_{t}+\gamma \max _{a} Q\left(s_{t+1}, a_{t+1}\right), \theta$ represents all trainable parameters $\left(b^{0}, W^{0, \ldots, N-1}, b_{p}, W_{p}\right)$ and $\gamma$ is the (fixed) discount factor.

The (greedy) action associated with the value function can be obtained for each state as:

$$
\pi(s)=\underset{a \in A}{\arg \max } Q(s, a) .
$$

where $\pi(s)$ denotes the policy in state $s$.

### 3.2.2. Parameter sharing

Each TSC learns to maximize its local reward and as such TSCs are independent. However, the parameters of all TSCs are shared to encourage learning parameters that transfer to a variety of situations. In particular, nodes of the same type both within the same TSC and across TSCs share the same parameters. Parameter sharing also reduces the memory footprint of the system (since the number of parameters is now independent of the number of TSCs). The system can then scale to very large networks [Devailly et al., 2021].

### 3.3. Distributional RL

The previous section introduces standard RL for GCNs (4). Now, we discuss learning the GCN model using distributional RL (DisRL). Compared to traditional RL, DisRL models the distribution over returns. The expectation of that distribution yields the standard value function. In this work, we use implicit quantile networks [Dabney et al., 2018a], a distributional version of Deep Q-Networks [Silver et al., 2017]. Implicit quantile networks can approximate any distribution over returns and show superior performance compared to other DisRL methods [Bellemare et al., 2017; Dabney et al., 2018b].

Implicit quantile networks define an implicit distribution using samples $\tau$ from a base distribution $\tau \sim U([0,1]))$. The implicit distribution is parameterized using $\phi:[0,1] \rightarrow R^{d}$. The function $\phi$ provides the embedding for quantile $\tau$. This embedding $\phi$ is combined with the GCN's output embedding $\psi$ to form the approximation of the distributional Q-values (see Figure 3 (a)):

$$
Z_{\tau}(s, a) \equiv f(\psi(s) \odot \phi(\tau))_{a},
$$

where ⊙ represents the element wise product, the $a$ on the RHS indexes the output of the function $f$. We use the same embedding function as in [Dabney et al., 2018a]:

$$
\phi_{j}(\tau):=\operatorname{ReLU}\left(\sum_{i=0}^{n-1} \cos (\pi i \tau) w_{i j}+b_{j}\right),
$$

where $n$ is the size of the input embedding, $j \in 1, \ldots, d$ indexes different units (neurons), and $w_{i j}$ and $b_{j}$ are parameters shared across all TSCs (much like parameters of the GCN Equation (1) are also shared across TSCs).

As a result, the state-action value function can be represented as the expectation:

$$
Q(s, a):=\underset{\tau \sim U([0,1])}{E}\left[Z_{(\tau)}(s, a)\right],
$$

and its associated greedy policy can be obtained from Equation (5).
In DisRL, we want to minimize the distance between two distributions so as to minimize the temporal difference error (TD-Error). For two samples $\tau, \tau^{\prime} \sim U([0,1])$, and policy $\pi$, the TD-Error at time step $t$ can be computed as:

$$
\delta_{t}^{\tau, \tau^{\prime}}=r_{t}+\gamma Z_{\tau^{\prime}}\left(s_{t+1}, \pi\left(s_{t+1}\right)\right)-Z_{\tau}\left(s_{t}, a_{t}\right) .
$$

Furthermore, the random return is approximated by a uniform mixture of $K$ Dirac delta function:

$$
Z(s, a):=\frac{1}{K} \sum_{i=1}^{K} \delta_{\mu_{i}(s, a)},
$$

where each $\mu_{i}$ assigned a fixed quantile target. The quantile target's estimations are trained using the Huber loss [Crow and Siddiqui, 1967] with threshold $\lambda$.

As a result, the distributional version of loss function is formulated as:

$$
\mathcal{L}_{d i s}(\theta)=\frac{1}{M^{\prime}} \sum_{i=1}^{M} \sum_{j=1}^{M^{\prime}} \rho_{\tau_{i}}^{\lambda}\left(\delta_{t}^{\tau_{i}, \tau_{j}^{\prime}}\right),
$$

with $\rho_{\tau_{i}}^{\lambda}$ is the quantile regression term [Dabney et al., 2018a], $M$ and $M^{\prime}$ the number of samples used to evaluate the TD-error.

### 3.4. RGLight

In the previous sections, we introduce two different reinforcement learning formulations for learning TSC policies (see Figure 3). Our initial experiments show important empirical differences between the two approaches.

First, we find that distributional RL converges faster than classical RL in our domain. We also note that the embeddings learned by both approaches are different (see Figure 6 in the supplementary material for an example).

We suspect a combination of the learned policy might yield the best of both worlds. To do so, we train both approaches separately and then combine their (estimated) Q-values (during testing) (see Figure 3).

Given a set of actions $A\left(s_{t}\right)=\{a[1], \ldots, a[n]\}$, The estimated Q-value for action $a_{i}$ is $Q\left(s_{t}, a_{i}\right)$ at time $t$. We first normalize the Q values of both methods. We find that exponentiating the values first yields better results [Wiering and Van Hasselt, 2008]:

$$
\tilde{Q}(s, a)=\frac{e^{Q(s, a) / T}}{\sum_{i} e^{Q\left(s, a_{i}\right) / T}} .
$$

We then obtain $\tilde{Q}^{R G}$ the Q-value used by RGLight as a convex combination of the normalized Q-values of the two methods:

$$
\tilde{Q}^{R G}=\kappa \tilde{Q}^{\text {deter }}+(1-\kappa) \tilde{Q}^{d i s},
$$

where we dropped the $s$ and $a$ indexes for clarity and $\kappa \in[0,1]$ is the relative importance of the standard RL approach. We ensemble the prediction results from two frameworks to improve the robustness and generalizability of our model. Based on preliminary simulations, we find that $\kappa=0.6$ and $T=5$ offer more consistent and higher performance across experiments.

## 4. Experiments

In this section, we study the effectiveness of the RGLight method for multi-agent TSC. We aim at answering the following questions:

- How does the proposed method perform compared with other state-of-the-art baselines? (Section 4.2.1 and Section 4.2.2)
- Is the proposed method more robust to sensor failure problems compared to other baseline methods? (Section 4.2.1 and Section 4.2.2)
- Can the proposed method generalize to different road network structures and traffic regimes? (Section 4.3)
- How can we balance the trade-off between representation capacity and learning stability to improve the overall robustness and generalizability? (Section 4.3 and Section 4.2.2)

### 4.1. Experiment Setup

The scenario we study is one where a system learns in a "controlled environment" on synthetic networks with no missing data. Then the performance, robustness, and generalizability of the system are tested by "deploying" it in a more realistic scenario that involves new networks (synthetic or from the real world), different traffic regimes (demand surges), and missing data. A visualization of the learning setup is shown in Figure 4.

To be more precise, we train RL methods (DGRL, IGRL, and GNN-TSC) on synthetic road networks for 60 episodes without missing data or demand surge. Then we test their performance on either other synthetic networks or, perform zero-shot generalization by controlling the TSCs of two real-world networks (a part of Luxembourg and Manhattan). All of our studies use the simulation of urban mobility (SUMO) [Krajzewicz et al., 2002] micro simulator.
4.1.1. Background and Assumption

- Sensor Failures: In all of our experiments, we assume that we know the lane each vehicle is in. We imagine, for example, that on each traffic signal controller, there would be a camera/detector that can sense which vehicle has entered which lane, and it is not likely to fail [Wu et al., 2020a]. The most common cause of missing data comes from the sensor failure of probed vehicles, which means that the system detects the vehicle, but does not get its current speed and exact position [Lu et al., 2008; Qiu et al., 2010]. We assume faulty vehicle sensors provide a value of zero.
- Traffic flows: We consider different traffic flows as both different traffic distributions and traffic demands. Particularly, different traffic demands are based on the arrival rate. For all these experiments, the trip is generated by SUMO's trip generator. ${ }^{3}$ The arrival rate is controlled by the option period in SUMO [Krajzewicz et al., 2002]. By default, this generates vehicles with a constant period and arrival rate of (1/period) per second. Note that for different scales of road networks, the same arrival rate will end up with different traffic signal performances. ${ }^{4}$ For the trip distribution, the number of departures per second will be drawn from a binomial distribution. In our experiment setting, the trip distribution (the probability of a successful departure) will be changed every 120 seconds. As a result, both the traffic distribution and the traffic demands can be changed in our study.

- Evaluation metrics: We discuss the performance of the methods using several standard evaluation metrics ( Devailly et al. [2021]; Wei et al. [2018]).

Travel time
The travel time is defined as the time duration between the real departure time and the time the vehicle has arrived. The information is generated for each vehicle as soon as the vehicle arrives at its destination and is removed from the network.

Queue length
The queue length is calculated at the lane level using the end of the last standing vehicle. This criterion measures congestion, representing whether it significantly slowed close to an intersection.

Delay
The delay $d_{t}$ measures the gap between the current speed of the vehicle and its maximum theoretically reachable speed, which is constrained by the type of the vehicle and the maximum allowed speed on the current lane

$$
\begin{gathered}
s_{v}^{*}=\min \left(s_{v^{*}}, s_{l}\right) \\
d_{t}=\sum_{v \in V}\left(s_{v}^{*}-s_{v t}\right) / s_{v}^{*}
\end{gathered}
$$

where $V$ is the total number of vehicles traveling in the current network, $s_{v^{*}}$ is the maximum speed that the vehicle can reach, $s_{l}$ is the speed limit of this road, and $s_{v t}$ is the vehicle speed at time step $t$ and $d_{t}$ denotes the delay at time $t$. Instantaneous delay for 1 vehicle is how far it currently is from its optimal theoretically reachable speed

[^3]
### 4.1.2. Datasets

We evaluate the different methods using both synthetic networks with synthetic data and real-world networks with real-world traffic routes.

- Synthetic networks: We use the same approach to generate the synthetic networks as in IGRL [Devailly et al., 2021]. The structure of the synthetic road networks is generated at random using the SUMO simulator, the number of intersections varies between two and ten; the length of every edge is between 100 and 300 meters, and the number of lanes per route is between one and four. Some examples of the generated networks can be seen in Figure 4. We try to maximize the variability of the training networks by generating random networks to cover the most typical cases in real-world networks.
- Real-world networks: We use representative traffic data ${ }^{5}$ from part of Luxembourg and Manhattan to evaluate the performance of our model in real-world settings. Manhattan has a grid-like road network and contains 75 traffic lights and 550 intersections. The Luxembourg network contains 22 traffic lights and 482 intersections. It is also more irregular than Manhattan. Both networks have different traffic demand evolution characteristics as shown in Figure 1 and 2 in the supplementary material.

![](https://cdn.mathpix.com/cropped/9132de24-4c2f-47fc-9da6-422646d21e92-12.jpg?height=545&width=891&top_left_y=995&top_left_x=620)
Figure 4: Learning scheme for our model. Diverse synthetic road networks are used for the training set while real-world road networks are used for the testing set.

### 4.1.3. Baselines

We compare our method with several state-of-the-art methods, including both classical transportation methods and learned ones.

Transportation Methods:

- Fixed time Baseline [Koonce and Rodegerdts, 2008]: It uses a predetermined plan for cycle length and phase time. This technique is widely used when the traffic flow is steady [Koonce and Rodegerdts, 2008].
- Max-moving-car-dynamic-heuristic (Greedy): This dynamic heuristic-based method aims at ensuring that as many vehicles as possible are moving on inbound lanes at any given time, in the spirit of the popular baseline Greedy [Varaiya, 2013] under a cyclic setting. Controllers switch to the next phase if, on inbound lanes, the number of stopped vehicles is superior to the number of moving vehicles, and prolongs the current phase otherwise.

Reinforcement Learning Methods:

[^4]

- Inductive Graph Reinforcement Learning (IGRL) [Devailly et al., 2021]: This recent approach uses graph convolutional networks with a decentralized RL objective. The authors show that their approach can scale and transfer to massive-scale networks. Our robust learning framework is based on IGRL. We compare against their best-performing model IGRL-V which models vehicles as nodes.
- Graph Neural Networks for TSC (GNN-TSC) [Wei et al., 2019]: Similar to IGRL, the authors propose a GNN-based RL-trained model. Compared to IGRL [Devailly et al., 2021], the method does not consider individual vehicles as nodes in the graph. Instead, they model information at the lane level. With that in mind, we use IGRL-L, a version of IGRL that models lane nodes rather than vehicles as nodes. This version is similar to the CoLight method [Wei et al., 2019]. ${ }^{6}$
- Independent Reinforcement Learning (IRL): An independent deep Q-Learning (DQN) agent can be used to model each TSC. DQNs have som level of robustness given demand surges and sensor failures [Rodrigues and Azevedo, 2019; Zhang et al., 2020b]. Further, the IRL baseline couples DQNs with recent developments for improved robustness: double Q-Learning [Hasselt, 2010], a dueling architecture [Wang et al., 2016], and noisy layers [Fortunato et al., 2017].


### 4.2. Performance Comparison

In this section, we compare the performance of the above baselines to the performance of RGLight with respect to different traffic regimes and sensor failures. All experiments are repeated 30 times with different random seeds for trip generations and the average results are presented. For every evaluation metric, we report the sum of a 1,000-time-step simulation. Note that for each criterion, for readability, the obtained value is divided by 100 in the tables. We also provide a video illustrating the different methods. ${ }^{7}$

Table 2: Comparison result under different traffic regimes (average and standard deviation in seconds). In this experiment, we use synthetic traffic data to better control the traffic demand surge, where the heavy regime's traffic demand is twice the normal traffic regime. Lower is better, and the best mean value is bolded.
| Normal regime |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Methods | Delay | Queue length | Travel time | Delay | Queue length | Travel time |
| Fixed time | 789.26(36.36) | 588.88(35.39) | 1182.26(125.57) | 4059.19(108.54) | 4553.34(112.34) | 13901.72(922.15) |
| Greedy | 379.91(12.22) | 191.91(10.41) | 670.28(32.55) | 6201.11(183.23) | 6865.94(190.42) | 15150.86(734.36) |
| IRL | 1257.58(31.84) | 1013.89(29.40) | 1242.38(46.78) | 5257.58(152.62) | 6670.75(160.25) | 14112.98(498.12) |
| GNN-TSC | 311.85(4.32) | 210.43(10.53) | 517.15(34.32) | 2998.63(61.47) | 3645.75(92.68) | 6092.63(428.75) |
| IGRL | 288.16(8.66) | 125.89(7.72) | 501.36(22.22) | 2962.92(81.81) | 3515.23(86.00) | 6051.32(355.51) |
| RGLight | 244.15(4.25) | 80.11(2.74) | 501.95(20.77) | 2503.96(71.91) | 3029.45(76.57) | 5030.31(313.82) |


### 4.2.1. Comparison under Different Traffic Regime in Synthetic Networks

Table 2 reports the performance of different methods for both normal and heavy traffic regimes in synthetic networks. ${ }^{8}$ We use the same road network (not seen in the training set) in tests for all methods with 30 random seeds for trips.

Overall, RGLight outperforms others in the normal regime across the three metrics except in terms of travel time where IGRL does as well. RGLight also shines in a heavy regime showing that it is more robust to demand surges.

We see that Fixed time does not perform as well as Greedy in normal traffic regimes but better than Greedy in heavy traffic regimes. In terms of travel time, RGLight performs about the same as IGRL in the

[^5]normal regime. As shown in Figure 7, although IGRL and RGLight provide similar average travel times, the empirical distribution of their difference is skewed to the right. This seems to indicate that under this evaluation RGLight is more equitable. In a heavy traffic regime, we see that RGLight outperforms IGRL by a large margin.

Table 3: Comparison result under missing values in Manhattan road network (average and standard deviation in seconds). These two experiments with real-world road networks can test not only test the robustness of different methods but also test how they generalize to different road networks since we train our model on smaller synthetic networks.
| Methods | Missing Probability ( $20 / 40 / 60$ \%) |  |  |
| :--- | :--- | :--- | :--- |
|  | Delay | Queue Length | Travel time |
| Fixed time | 1356.45(41.29) | 937.47(40.48) | 1871.86 (238.99) |
| Greedy | 1144.30(34.32) | 907.24(44.43) | 1630.67(264.48) |
| GNN-TSC | 484.49(4.84) / 497.18(9.61) / 696.15(9.82) | 469.75(7.84) / 578.98(7.68) / 612.96(5.24) | 973.46(27.23) / 1273.31(12.67) / 1346.75(41.45) |
| IGRL | 413.94(9.94) / 518.41(11.87) / 653.22(13.76) | 314.74(3.96) / 417.93(3.36) / 499.89(3.55) | 966.65(25.47) / 1163.89(10.32) / 1260.46(18.27) |
| RGLight | 364.23(3.95) / 397.91(4.05) / 492.89(9.12) | 311.99(3.01) / 363.60(3.17) / 403.11(3.22) | 954.28(15.66)/ 1032.58(13.63) / 1088.67(17.36) |


### 4.2.2. Comparison under Sensor Failures in Different Real-world Road Networks

Table 4: Comparison Result under missing values in Luxembourg road Network.
| Methods | Missing Probability ( $20 / 40 / 60$ \%) |  |  |
| :--- | :--- | :--- | :--- |
|  | Delay | Queue Length | Travel time |
| Fixed time | 594.22(16.24) | 509.79(14.33) | 620.98(68.54) |
| Greedy | 754.27(22.16) | 661.03(19.97) | 781.38(131.84) |
| GNN-TSC | 489.50 (6.38) / 595.84(8.82) / 723.65(10.79) | 385.65 (5.06) / 511.68 (8.71) / 627.66(10.59) | 534.16(29.69) / 651.36(49.48) / 721.98(58.02) |
| IGRL | 438.26 (8.31) / 531.25(9.30) / 678.75(14.37) | 373.33 (4.89) / 460.07 (6.23) / 589.61(7.35) | 527.38(31.20) / 591.92(32.71) / 683.25(40.51) |
| RGLight | 419.43(6.23) / 501.86(7.12) / 545.68(8.56) | 356.28(3.27) / 421.85(5.71) / 469.28(7.91) | 467.94(16.35) / 535.66(23.98) / 572.67(28.01) |


In this experiment, we test our model's performance with two real-world road networks using real traffic demand (see Figure 1 and 2 in supplementary material). The IRL method does not scale to such large networks (the parameters increase linearly with the number of TSCs) and so we cannot report its performance. Transportation baselines do not consider speed or vehicle position and so their performance is robust to noisy sensors.

We first discuss the performance in the Manhattan road network from table 3. We find RGLight outperforms other methods. It is also more robust in scenarios with higher proportions of missing data compared to the other RL baselines.

Second, we study methods on Luxembourg's road network. Results in table 4 are similar to previous ones. RGLight outperforms other methods, especially as missing data increases. However, given higher probabilities of missing data, i.e., 60\%, both IGRL, and GAT-TSC perform worse than the Fixed time method, which might limit their usefulness.

Contrary to the Manhattan study, Greedy performs worse than the Fixed time method. This result suggests that when the road network becomes more irregular as is the case for Luxembourg, Greedy tends to fail. To confirm, we tested the Greedy method on two synthetic networks with the same number of intersections, one with irregular road patterns (more similar to Luxemburg) and the second one laid out as a grid (similar to Manhattan). We confirm that Greedy performs better on the latter.

To visualize the performance of the learned policy, we collect the average delays per time step in two road networks. We select the best RL baseline and two transportation baselines. In Figure 5, we see that RGLight better mitigates the effect of demand surge compared to other baselines. Moreover, from Figure 6, faced with a more challenging demand evolution in the Luxembourg road network, RGLight also demonstrates the overall best robustness.

![](https://cdn.mathpix.com/cropped/9132de24-4c2f-47fc-9da6-422646d21e92-15.jpg?height=578&width=851&top_left_y=453&top_left_x=623)
Figure 5: Average delays evolution in Manhattan road network.

![](https://cdn.mathpix.com/cropped/9132de24-4c2f-47fc-9da6-422646d21e92-15.jpg?height=567&width=829&top_left_y=1663&top_left_x=634)
Figure 6: Average delays evolution in Luxembourg road network.

![](https://cdn.mathpix.com/cropped/9132de24-4c2f-47fc-9da6-422646d21e92-16.jpg?height=445&width=662&top_left_y=193&top_left_x=735)
Figure 7: Differences of paired trips travel time compared to RGLight. We report the difference between RGLight and the method (i.e. RGLight - method) and so numbers higher than 0 indicate the method being outperformed by RGLight. The y-axis is normalized.

### 4.3. Generalizability analysis

Now we test more systematically the ability of the models to generalize to networks of different shapes and scales and under different traffic demands. This departs from most previous works [Wei et al., 2019; Zhang et al., 2020a; Oroojlooy et al., 2020] that keep training and testing conditions similar.

We also introduce DGRL, a pure distributional baseline version of IGRL, obtained by setting $k=0$ in Equation 13.

We train models on irregular synthetic networks with 2 to 6 intersections. The horizontal direction on each sub-figure in Figures 8 and 9 represents different traffic demands (0.5, 1, 2, 4), and the vertical direction represents different grid network scales, that is, how many columns and rows in the grid network (4, 6, 8). In total, we test 16 different scenarios for each model to evaluate its generalizability.

We use the average delay over the whole simulation process to evaluate model performance. Furthermore, we normalize the average delay of each method for readability:

$$
x_{i}^{\prime}=\frac{x_{i}-x_{\min }}{x_{\max }-x_{\min }} \times 10,000
$$

where $x_{i}$ is the average delay calculated from method $i, x_{\text {max }}$ and $x_{\text {min }}$ are the maximum and minimum delay calculated across all methods given the specific scenario. Then we can use the normalized average delay to plot the colormap in Figure 8. The values of $x_{i}^{\prime}$ range between 0 and 10,000 and smaller values indicate better performances.

Figure 8 shows that all methods tend to perform worse for heavy-traffic regimes in small networks (upper-left corner). This matches common knowledge about network traffic capacity [Loder et al., 2019]. We also find that the Greedy baseline performs relatively well in small-scale networks but performs worse in large-scale networks. We hypothesize it assumes that the downstream lanes have an unlimited capacity which makes it not very realistic in large-scale networks. As a result, we can see that the model's performance worsens when the network scale increases. This is similar to the finding in Wei et al. [2019]. On the other hand, we find that RL-based methods (i.e., IGRL and DGRL) are less sensitive to network scale change compared to the transportation method. This result demonstrates that RL methods can better generalize to different network structures than standard transportation baselines.

We now focus on the reinforcement-learning methods. In the bottom right corner, IGRL performs better than DGRL, but DGRL performs better than IGRL in the upper-left corner (i.e., smaller network with higher demand). These results indicate the weaker generalization ability of IGRL since its performance tends to decrease in test scenarios that are very different from the training scenarios (e.g., a small network under a heavy-traffic regime). We also find that DGRL performs better than IGRL in a small network with a heavy-traffic regime. We suspect that since the distributional approach uses a robust loss it might be less sensitive to outliers. However, in a normal traffic regime with a larger network, DGRL performs worse than IGRL. These findings further motivate the policy ensemble approach. Overall, we find that the RGLight

![](https://cdn.mathpix.com/cropped/9132de24-4c2f-47fc-9da6-422646d21e92-17.jpg?height=1020&width=1419&top_left_y=717&top_left_x=333)
Figure 8: Comparison of generalizability using delay for different methods. The lateral direction on each sub-figure represents different traffic demands and the longitudinal direction represents different grid network scales (how many columns and rows are in the grid network). For example, in a scenario with a network scale of 4 and a demand of 0.5, we have a grid network with 4 columns and 4 rows and the arrival rate is $1 / 0.5=2 \mathrm{veh} /$ seconds. The shading can only be compared across the methods by using the same scenario configuration (network scale and demand). For example, in a scenario with a network scale of 2 and a demand of 0.5, the Fixed time approach performs the worst so the color is darker compared to corresponding cells in other methods.

method performs best across most scenarios. This result indicates that an ensemble of policies can boost generalizability.
4.4. Interpretation of Learned Policies

![](https://cdn.mathpix.com/cropped/9132de24-4c2f-47fc-9da6-422646d21e92-18.jpg?height=1575&width=1215&top_left_y=389&top_left_x=314)
Figure 9: Comparison of switch rates for different methods. We also use the same strategy to normalize the switch rate. Values closer to 1 indicate a higher switch rate. The numbers on each cell stand for the average switch rate multiplied by 1000.

To further analyze the characteristics of the policies learned by the RL methods, we examine the switch rates of IGRL, DGRL, and RGLight. Recall that the actions are binary and correspond to either switching to the next phase in a signal's program (action 1) or not switching (action 0). The switching rate is the ratio of signals that perform a phase switch (action 1) in a single timestep across all intersections. Using a similar matrix across network scale and demand as before, Figure 9 reports the average switch rate across methods.

Comparing Figure 9 (b) and (c), we see that overall IGRL exhibits a higher switch rate compared to DGRL. In contrast, RGLight is often in-between IGRL and DGRL except when the demand is the highest (first column) and it switches more often than both. This seems to indicate that RGLight attains states
that are different than the two other methods.
We further discuss the scenario with a 2x2 network and a demand of 1800 veh/h. By considering Figure 8 (a) and Figure 9 (a) together, we observe that RGLight does best. Further, its switch rate (58) is in-between IGRL's (109.4) and DGRL's (30.62). We provide a video demonstration of this simulation. ${ }^{9}$ In the video we notice that a policy that switches too often (IGRL) leads to a shock wave or gridlock. On the other hand, switching too slowly (DGRL) ends up preventing significant traffic from passing to allow less busy lanes to advance. RGLight seems to have found a good comprise. We believe it is worth further investigating how to design the signal phase and the action space based on these types of results.

## 5. Conclusions and Discussion

Motivated by gaps in the current literature (Table 1), we propose RGLight, an RL approach that combines two reinforcement learning agents and that provides more generalizable and robust policies. Further, we conduct a series of experiments on two different real-world networks with real traffic demands and show that our method outperforms several state-of-the-art baselines.

In future work, we plan to study the empirical and theoretical properties of RGLight to model multi-agent systems in other similar domains. Such general multi-agent settings include connected and automated vehicles environment [Wang et al., 2020] and traffic junction environment [Liu et al., 2020]. As a second avenue, we will investigate combinations of RGLight (model-free) and model-based reinforcement learning that can both improve performance and also (training) data efficiency [Schrittwieser et al., 2020].

## Acknowledgment

This research is supported by the Natural Sciences and Engineering Research Council (NSERC) of Canada, Mitacs Canada, the Canada Foundation for Innovation (CFI), and LC is supported by a Canada AI CIFAR Chair.

## References

Arjovsky, M., Chintala, S., Bottou, L., 2017. Wasserstein generative adversarial networks, in: International conference on machine learning, PMLR. pp. 214-223.

Bellemare, M.G., Dabney, W., Munos, R., 2017. A distributional perspective on reinforcement learning. arXiv preprint arXiv:1707.06887 .

Cai, C., Wong, C.K., Heydecker, B.G., 2009. Adaptive traffic signal control using approximate dynamic programming. Transportation Research Part C: Emerging Technologies 17, 456-474.

Chen, X., He, Z., Chen, Y., Lu, Y., Wang, J., 2019. Missing traffic data imputation and pattern discovery with a bayesian augmented tensor factorization model. Transportation Research Part C: Emerging Technologies 104, 66-77.

Chen, X., Lei, M., Saunier, N., Sun, L., 2021. Low-rank autoregressive tensor completion for spatiotemporal traffic data imputation. arXiv preprint arXiv:2104.14936 .

Chu, T., Wang, J., Codecà, L., Li, Z., 2019. Multi-agent deep reinforcement learning for large-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems 21, 1086-1095.

Crow, E.L., Siddiqui, M., 1967. Robust estimation of location. Journal of the American Statistical Association 62, 353-389.
Dabney, W., Ostrovski, G., Silver, D., Munos, R., 2018a. Implicit quantile networks for distributional reinforcement learning. arXiv preprint arXiv:1806.06923 .

Dabney, W., Rowland, M., Bellemare, M.G., Munos, R., 2018b. Distributional reinforcement learning with quantile regression, in: Thirty-Second AAAI Conference on Artificial Intelligence.

[^6]Devailly, F.X., Larocque, D., Charlin, L., 2021. IG-RL: Inductive graph reinforcement learning for massive-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems .

Essa, M., Sayed, T., 2020. Self-learning adaptive traffic signal control for real-time safety optimization. Accident Analysis \& Prevention 146, 105713.

Fortunato, M., Azar, M.G., Piot, B., Menick, J., Osband, I., Graves, A., Mnih, V., Munos, R., Hassabis, D., Pietquin, O., et al., 2017. Noisy networks for exploration. arXiv preprint arXiv:1706.10295 .

Ghanadbashi, S., Safavifar, Z., Taebi, F., Golpayegani, F., 2023. Handling uncertainty in self-adaptive systems: an ontology-based reinforcement learning model. Journal of Reliable Intelligent Environments , 1-26.

Hasselt, H.V., 2010. Double q-learning, in: Advances in neural information processing systems, pp. 2613-2621.
Kipf, T.N., Welling, M., 2017. Semi-Supervised Classification with Graph Convolutional Networks, in: Proceedings of the 5th International Conference on Learning Representations. URL: https://openreview.net/forum?id=SJU4ayYgl.

Komarovsky, S., Haddad, J., 2019. Robust interpolating traffic signal control for uncertain road networks, in: 2019 18th European Control Conference (ECC), IEEE. pp. 3656-3661.

Koonce, P., Rodegerdts, L., 2008. Traffic signal timing manual. Technical Report. United States. Federal Highway Administration.
Krajzewicz, D., Hertkorn, G., Rössel, C., Wagner, P., 2002. Sumo (simulation of urban mobility)-an open-source traffic simulation, in: Proceedings of the 4th middle East Symposium on Simulation and Modelling (MESM20002), pp. 183-187.

Liu, Y., Wang, W., Hu, Y., Hao, J., Chen, X., Gao, Y., 2020. Multi-agent game abstraction via graph attention neural network, in: Proceedings of the AAAI Conference on Artificial Intelligence, pp. 7211-7218.

Liu, Z., Zhou, J., 2020. Introduction to graph neural networks. Synthesis Lectures on Artificial Intelligence and Machine Learning 14, 1-127.

Lizotte, D.J., Gunter, L., Laber, E., Murphy, S.A., 2008. Missing data and uncertainty in batch reinforcement learning, in: Neural Information Processing Systems (NIPS).

Loder, A., Ambühl, L., Menendez, M., Axhausen, K.W., 2019. Understanding traffic capacity of urban networks. Scientific reports 9, 1-10.

Lu, X.Y., Varaiya, P., Horowitz, R., Palen, J., 2008. Faulty loop data analysis/correction and loop fault detection, in: 15th World Congress on Intelligent Transport Systems and ITS America's 2008 Annual Meeting.

Lyle, C., Bellemare, M.G., Castro, P.S., 2019. A comparative analysis of expected and distributional reinforcement learning, in: Proceedings of the AAAI Conference on Artificial Intelligence, pp. 4504-4511.

Nanthawichit, C., Nakatsuji, T., Suzuki, H., 2003. Application of probe-vehicle data for real-time traffic-state estimation and short-term travel-time prediction on a freeway. Transportation research record 1855, 49-59.

Nishi, T., Otaki, K., Hayakawa, K., Yoshimura, T., 2018. Traffic signal control based on reinforcement learning with graph convolutional neural nets, in: 2018 21st International Conference on Intelligent Transportation Systems (ITSC), IEEE. pp. 877-883.

Oroojlooy, A., Nazari, M., Hajinezhad, D., Silva, J., 2020. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. arXiv preprint arXiv:2010.05772 .

Qiu, T.Z., Lu, X.Y., Chow, A.H., Shladover, S.E., 2010. Estimation of freeway traffic density with loop detector and probe vehicle data. Transportation Research Record 2178, 21-29.

Rodrigues, F., Azevedo, C.L., 2019. Towards robust deep reinforcement learning for traffic signal control: Demand surges, incidents and sensor failures, in: 2019 IEEE Intelligent Transportation Systems Conference (ITSC), IEEE. pp. 3559-3566.

Schrittwieser, J., Antonoglou, I., Hubert, T., Simonyan, K., Sifre, L., Schmitt, S., Guez, A., Lockhart, E., Hassabis, D., Graepel, T., et al., 2020. Mastering atari, go, chess and shogi by planning with a learned model. Nature 588, 604-609.

Shabestary, S.M.A., Abdulhai, B., 2022. Adaptive traffic signal control with deep reinforcement learning and high dimensional sensory inputs: Case study and comprehensive sensitivity analyses. IEEE Transactions on Intelligent Transportation Systems

Shi, T., Wang, P., Cheng, X., Chan, C.Y., Huang, D., 2019. Driving decision and control for automated lane change behavior based on deep reinforcement learning, in: 2019 IEEE Intelligent Transportation Systems Conference (ITSC), IEEE. pp. 2895-2900.

Silver, D., Schrittwieser, J., Simonyan, K., Antonoglou, I., Huang, A., Guez, A., Hubert, T., Baker, L., Lai, M., Bolton, A., et al., 2017. Mastering the game of go without human knowledge. nature 550, 354-359.

Sutton, R.S., Barto, A.G., 2018. Reinforcement learning: An introduction. MIT press.
Tan, K.L., Sharma, A., Sarkar, S., 2020. Robust deep reinforcement learning for traffic signal control. Journal of Big Data Analytics in Transportation , 1-12.

Tang, J., Zhang, G., Wang, Y., Wang, H., Liu, F., 2015. A hybrid approach to integrate fuzzy c-means based imputation method with genetic algorithm for missing traffic volume data estimation. Transportation Research Part C: Emerging Technologies 51, 29-40.

Varaiya, P., 2013. The max-pressure controller for arbitrary networks of signalized intersections, in: Advances in Dynamic Network Modeling in Complex Transportation Systems. Springer, pp. 27-66.

Wang, J., Shi, T., Wu, Y., Miranda-Moreno, L., Sun, L., 2020. Multi-agent graph reinforcement learning for connected automated driving, in: Proceedings of International Conference on Machine Learning (ICML) Workshop on AI for Autonomous Driving.

Wang, Z., Schaul, T., Hessel, M., Hasselt, H., Lanctot, M., Freitas, N., 2016. Dueling network architectures for deep reinforcement learning, in: International conference on machine learning, PMLR. pp. 1995-2003.

Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., Zhang, W., Zhu, Y., Xu, K., Li, Z., 2019. Colight: Learning network-level cooperation for traffic signal control, in: Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pp. 1913-1922.

Wei, H., Zheng, G., Yao, H., Li, Z., 2018. Intellilight: A reinforcement learning approach for intelligent traffic light control, in: Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pp. 2496-2505.

Wiering, M., Veenen, J.v., Vreeken, J., Koopman, A., 2004. Intelligent traffic light control.
Wiering, M.A., Van Hasselt, H., 2008. Ensemble algorithms in reinforcement learning. IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics) 38, 930-936.

Wu, C., Ma, Z., Kim, I., 2020a. Multi-agent reinforcement learning for traffic signal control: Algorithms and robustness analysis, in: 2020 IEEE 23rd International Conference on Intelligent Transportation Systems (ITSC), IEEE. pp. 1-7.

Wu, Y., Zhuang, D., Labbe, A., Sun, L., 2020b. Inductive graph neural networks for spatiotemporal kriging. arXiv preprint arXiv:2006.07527 .

Zang, X., Yao, H., Zheng, G., Xu, N., Xu, K., Li, Z., 2020. Metalight: Value-based meta-reinforcement learning for traffic signal control, in: Proceedings of the AAAI Conference on Artificial Intelligence, pp. 1153-1160.

Zhang, H., Liu, C., Zhang, W., Zheng, G., Yu, Y., 2020a. Generalight: Improving environment generalization of traffic signal control via meta reinforcement learning, in: Proceedings of the 29th ACM International Conference on Information \& Knowledge Management, pp. 1783-1792.

Zhang, R., Ishikawa, A., Wang, W., Striner, B., Tonguz, O.K., 2020b. Using reinforcement learning with partial vehicle detection for intelligent traffic signal control. IEEE Transactions on Intelligent Transportation Systems .

Zhou, J., Cui, G., Zhang, Z., Yang, C., Liu, Z., Wang, L., Li, C., Sun, M., 2018. Graph neural networks: A review of methods and applications. arXiv preprint arXiv:1812.08434 .

Zhu, L., Peng, P., Lu, Z., Tian, Y., 2023. Metavim: Meta variationally intrinsic motivated reinforcement learning for decentralized traffic signal control. IEEE Transactions on Knowledge and Data Engineering .


[^0]:    *Corresponding author. Address: 35 St.George Street, Toronto, Ontario, M5S 1A4, Canada
    Email address: ty.shi@mail.utoronto.ca (Tianyu Shi)

[^1]:    ${ }^{1}$ The heavy traffic regime is simulated by doubling the number of cars in the network.

[^2]:    ${ }^{2}$ meta-RL: a learning-to-learn approach that involves learning on training tasks in order to ease training on test tasks drawn from the same family of problems.

[^3]:    ${ }^{3}$ https://sumo.dlr.de/docs/Tools/Trip.html
    ${ }^{4}$ To obtain a fair comparison, we consider the heavy traffic regime as two times the normal traffic regime in simulated data. In our experiment, we set the normal traffic regime with period $=4$ and the heavy traffic regime with period $=2$.

[^4]:    ${ }^{5}$ Luxembourg: https://github.com/lcodeca/LuSTScenario, Manhattan: https://traffic-signal-control.github.io/

[^5]:    ${ }^{6}$ The authors of [Wei et al., 2019] rely on the CityFlow simulator https://cityflow-project.github.io/, we use SUMO, which prevents a direct comparison without a major code rewrite.
    ${ }^{7}$ Simulation video link: https://youtu.be/wTUkoXvVghs
    ${ }^{8}$ We conduct the demand surge experiment in a synthetic network because it is difficult to control the demand parameter in real networks with real traffic demand.

[^6]:    ${ }^{9}$ Simulation video link: https://youtu.be/-n_LUbNjJUs

