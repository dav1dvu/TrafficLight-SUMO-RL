# Towards Multi-agent Reinforcement Learning based Traffic Signal Control through Spatio-temporal Hypergraphs 

Kang Wang, Zhishu Shen, Member, IEEE, Zhen Lei, Xianhui Liu and Tiehua Zhang, Member, IEEE


#### Abstract

Traffic signal control systems (TSCSs) are integral to intelligent traffic management, fostering efficient vehicle flow. Traditional approaches often simplify road networks into standard graphs, which results in a failure to consider the dynamic nature of traffic data at neighboring intersections, thereby neglecting higher-order interconnections necessary for real-time control. To address this, we propose a novel TSCS framework to realize intelligent traffic control. This framework collaborates with multiple neighboring edge computing servers to collect traffic information across the road network. To elevate the efficiency of traffic signal control, we have crafted a multi-agent soft actor-critic (MA-SAC) reinforcement learning algorithm. Within this algorithm, individual agents are deployed at each intersection with a mandate to optimize traffic flow across the road network collectively. Furthermore, we introduce hypergraph learning into the critic network of MA-SAC to enable the spatiotemporal interactions from multiple intersections in the road network. This method fuses hypergraph and spatio-temporal graph structures to encode traffic data and capture the complex spatio-temporal correlations between multiple intersections. Our empirical evaluation, tested on varied datasets, demonstrates the superiority of our framework in minimizing average vehicle travel times and sustaining high-throughput performance. This work facilitates the development of more intelligent urban traffic management solutions. We release the code to support the reproducibility of this work at https://github.com/Edun-Eyes/TSC.


Index Terms-Traffic signal control, mobile data mining, multiaccess edge computing, hypergraph learning, deep reinforcement learning

## I. Introduction

TRAFFIC signal control systems (TSCSs) have been widely deployed for monitoring and controlling vehicular movements on the roads, by which the traffic flows can be effectively managed to ensure traffic safety [1]. A typical method is to control the color of traffic signals at the road intersections according to a fixed periodic schedule [2]. However, this approach fails to incorporate real-time traffic conditions into the adjustment of traffic light status. Consequently, it may

[^0]result in traffic congestion during peak traffic hours and energy wastage due to unnecessary control of traffic signal during offpeak periods. While manual traffic signal control can address this issue, its implementation at every road intersection in the real world is both costly and complex.

Intelligent TSCS is a viable solution to dynamically control the traffic signal cost-effectively [3]-[5]. Empowered by the state-of-the-art technologies including information sensing, data analysis, and optimization algorithms, the intelligent system is expected to automatically adjust the timing of traffic signal control according to real-time traffic conditions. Intelligent TSCSs offer significant advantages over static or manually controlled methods. These systems leverage realtime and historical data collected by monitoring sensors and cameras to make superior decision-making. Additionally, they have the ability to optimize the timing and cycle of traffic signal based on the current traffic flow, thereby improving the road condition.

Efficient control of traffic signals based on real-time status of intersections is crucial for achieving effective operation of TSCSs. The traditional centralized intelligent systems require to upload the collected traffic data to a remote central server. This process leads to an increase in data processing time and computational overhead, which can compromise the efficiency of the TSCSs [6]. Edge intelligence is a promising technology that distributes the computational capability to the edge devices in the vicinity of the end users [7], [8]. Integrating edge intelligence to TSCSs enables the real-time decision-making, by which the latency associated with the data transmission and processing can be reduced. In this study, we explicitly illustrate the TSCSs based on edge intelligence, in which a multiaccess edge computing (MEC) server is used to manage the traffic data collected from several road intersections (areas). By leveraging the collaboration of multiple neighboring MEC servers for data acquisition, model training, and decisionmaking, the traffic signal status of all intersections across the entire area can be efficiently managed.

Reinforcement learning algorithms have been widely studied to achieve effective traffic signal control [9]-[11]. Specifically, the problem of controlling traffic signals at multiple intersections can be formulated as a Markov decision process (MDP), wherein training can yield a policy for selecting the optimal action at each state [12]. Reinforcement learning algorithms can be applied to solve the MDP by learning the optimal decision on traffic signal control through value functions and policy optimization methods. Among these
algorithms, soft actor-critic (SAC) is a potential candidate to extract the traffic information due to the inherent stochasticity of the policy with entropy regularization. State-of-the-art work has demonstrated the effectiveness of the SAC-based method in training optimally control decisions for traffic signal. The primary achievement includes attaining a consistently high traffic throughput while substantially reducing the average travel time for all vehicles [13], [14].

In practice, road network is graph-structured, where intersections and roads can be represented as nodes and edges respectively. The recent advancement of graph neural network (GNN) has demonstrated the promising capability to automatically extract the information (traffic features) from adjacent intersections [15], [16]. This aligns with the crucial role of traffic signals in influencing traffic conditions at intersections, which can in turn affect neighboring intersections. Furthermore, the current traffic conditions at an intersection can have an ripple effect on the traffic conditions at nearby intersections in subsequent moments. For this reason, by analyzing spatio-temporal information, TSCSs can dynamically adjust the duration of traffic lights to maximize traffic efficiency and reduce congestion. The recently proposed spatio-temporal GNN-based method has shown impressive success in reducing the average vehicular travel time [17]. However, this method does not comprehensively take into consideration the influence that adjacent intersections exert on an individual intersection's traffic flow. Consequently, it might not be fully equipped to navigate the intricate and dynamic traffic conditions typical of real-world environments. The concept of a hypergraph, an extension of a traditional graph where an edge-referred to as a hyperedge-can connect more than two nodes, offers a promising alternative [18], [19]. This unique characteristic allows for the representation of more complex node correlations, such as those observed in real-world road traffic conditions. As a result, hypergraph is suitable for conducting higher-order network analysis with richer information.

By sharing traffic information among multiple MEC servers, each agent deployed in the road network can obtain the traffic conditions of other intersections. To facilitate the coordination among multiple agents for effective decision-making while enhancing their capability to process spatio-temporal information, we integrate hypergraph learning into the multi-agent SAC (MA-SAC). Specifically, the agents can dynamically construct spatio-temporal hyperedges and update embeddings by leveraging the heterogeneous properties of graphs. Therefore, the intelligent TSCS framework can dynamically adjust the phase sequence of traffic signals according to the traffic conditions at each intersection to promote seamless traffic flow across intersections. The main contributions of this work are summarized as below:

- Framework: We propose a framework based on edge intelligence, which involves dividing the entire road network into multiple areas and deploying a MEC server in each area. This framework provides traffic information exchange between intersections and enables the training of multiple intelligent agents deployed at intersections.
- Reinforcement Learning: We adopt multi-agent SAC (MA-SAC), which is a stable off-policy algorithm basedon the maximum entropy to the reinforcement learning framework. To enhance coordination in controlling traffic conditions across multiple intersections, we implement an agent at each intersection. In addition to enabling agents interaction through the dynamical construction of hypergraph, we innovatively incorporate the loss generated by constructing hyperedges into the reinforcement learning loss, guiding the training of the learning process.
- Hypergraph Learning: Based on the proposed framework, we introduce hypergraph module to enable information interaction between intersections. In this module, we study the dynamic construction of spatial and temporal hyperedges to capture the spatio-temporal dependencies between multiple traffic signals. Our proposal offers greater flexibility compared to the traditional methods that solely consider the information of neighboring intersections in the surrounding area. To the best of the author's knowledge, this is the first work that introduces the concept of hypergraphs in the field of intelligent TSCSs.
- Experiments: We conduct extensive experiments on both synthetic and real-world traffic datasets. The experimental results demonstrate that our proposal can outperform state-of-the-art methods in various metrics including average travel time and throughput.

The remainder of the paper is organized as follows: Section II summarizes the related work. Section III introduces the problem formulation. Section IV devises our proposed hypergraph-based deep reinforcement learning method. Section V evaluates the performance of our proposal, and the paper is concluded with future work in Section VI.

## II. Related Work

This section discusses the state-of-the-art work in terms of traffic signal control based on reinforcement learning, integration of reinforcement learning with graph learning, and hypergraph learning.

## A. Traffic Signal Control Based on Reinforcement Learning

The traditional transportation control method includes the timed-based control that uses a pre-determined plan for cycle length and phase time [20], and that controls the signal that balances the queue length [21]. Recently proposed methods focus on utilizing reinforcement learning to realize self-adaptive traffic signal control in a single intersection [22].

Combining deep learning with reinforcement learning can further improve the learning performance of reinforcement learning in complex traffic scenarios [23]. For example, Wang et al. proposed a double q-learning algorithm for traffic signal control [24]. However, the value-based methods like DQN require complex operations to find the maximum reward value, making it difficult to handle high-dimensional action spaces. To address this issue, extensive researches have been conducted on policy-based reinforcement learning. Rizzo et al. proposed a time critic policy gradient method to maximize the throughput while avoiding traffic congestion [25]. Chu et al. introduced a multi-agent deep reinforcement learning
method based on advantage actor-critic (A2C) [26]. However, these methods only include the traffic information of the firstorder neighbors of each agent, while those from higher-order are neglected. This results in the inaccurate estimation of traffic flow information within the road network, which in turn hinders the performance of traffic signal management.

## B. Integration of Reinforcement Learning and Graph Learning

Wei et al. included the max-pressure metric in the reward function for traffic signal control [27]. Neighbor RL is a multiagent reinforcement learning method that directly connects the observation results from neighboring intersections to the state table [28]. However, both method only considers the information from the nearest intersections while ignoring that of the distant intersections. Specifically, the deep q-network (DQN) methods focus on using vector representations to capture the geometric features of the road network. Nevertheless, these algorithms are insufficient to cope with complex road network involving different topological structures.

Graph neural networks (GNNs) can automatically extract features by considering the traffic features between distant roads by stacking multiple neural network layers [16]. Nishi et al. proposed a method based on reinforcement learning and graph learning, where GNNs are deployed to realize efficient signals control at multiple intersections [29]. Specifically, they utilized the GNN method proposed in [30] to extract the geometric features of the intersections. Wei et al. proposed CoLight which utilizes graph attention networks to achieve traffic signal control. Specifically, to address conflicts in learning the influence of neighboring intersections on the target intersection, a parameter-sharing index-free learning approach that averages the influence across all adjacent intersections is employed [31].

## C. Hypergraph Learning

Although the aforementioned standard graph-based methods are capable of forming pairwise relationships between two nodes, they fail to capture the multi-edge relationships among multiple nodes [32]. For instance, in a real-world road network, an intersection is not only influenced by its immediate neighbors, but may also by a group of distant intersections. Standard graphs are typically represented by adjacency matrices to capture the relationships between nodes and edges. However, for the complex network systems like road network, individual nodes may have multiple features, resulting in multi-layer interactions among the nodes. The standard graph-based methods face challenges in effectively handling multimodal data. Additionally, the current traffic conditions at intersections are influenced by the traffic conditions of neighboring roads in the previous time step. Therefore, it is essential to consider the spatio-temporal dependencies among different intersections when performing traffic signal control. As a prospective solution, the utilization of spatio-temporal graph neural networks (STGNNs) is anticipated to capture the spatial and temporal dependencies present within a graph. The implementation of STGNNs allows for a better understanding and utilization of the intricate relationships in multimodal data. Consequently, this enhances the capability of graph processing for multimodal data, enabling improved performance [33].

The emergence of hypergraph-based methods enables efficient handling of multi-modal data [34]. In contrast to standard graphs where each edge can only connect with two nodes, hypergraphs introduce multiple hyperedges, which is capable of connecting any number of nodes. Therefore, hypergraphs can establish relationships beyond pairwise connections and have the potential to extract higher-order correlations from multiple related nodes. Hypergraph learning methods are gradually being utilized for clustering and classification problems. Arya et al. employed geometric hypergraph learning to accomplish social information classification, yielding superior performance compared to pairwise standard graphs [35]. Wu et al. proposed a hypergraph collaborative network that classifies both vertices and hyperedges [36]. Li et al. employed geometric hypergraph learning and heterogeneous hypergraph clustering to achieve network motif clustering. The experimental results demonstrated that inhomogeneous partitioning offers significant performance improvements in various applications, including structure learning of rankings, subspace segmentation, and motif clustering [37]. Wang et al. constructed a hypergraph within the topological structure of subway systems and proposes a multi-layer spatio-temporal hypergraph neural network for subway traffic flow prediction. The effectiveness of the proposal is verified in terms of prediction accuracy [38]. Zhang et al. proposed a hypergraph signal processing (HGSP) framework based on the tensor representation to generalize the standard graph signal processing (GSP) to tackle higher-order interactions [39].

In summary, hypergraph combine multiple types of hyperedges to represent higher-order relationships, thus effectively addressing the association problem in multi-modal data. Given the presence of complex structural relationships in traffic network, this study introduces hypergraph to efficiently represent the traffic network. Within the hypergraph, spatial hyperedges and temporal hyperedges are dynamically generated based on the road network structure, resulting in a hypergraph with enhanced modeling capabilities. Subsequently, the intersection information is updated using multi-head attention, which facilitates dynamic spatio-temporal interactions among road intersections.

## D. Discussion

Recent researches like CoLight [31] have explored the application of reinforcement learning in traffic signal control by incorporating standard pairwise graph learning to model road network structures to enhance signal control across multiple intersections. However, these approaches primarily focus on the traffic data from first-order neighbors at each intersection, which neglects the impact of more distant intersections and failing to consider the multi-edge relationships among various nodes. Furthermore, real-world datasets exhibit dynamic fluctuations in traffic flow that create higher-order correlations between intersections, which is critical for standard graph learning models to adequately capture. This limitation poses challenges in effectively managing complex road networks with diverse topological structures.

![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-04.jpg?height=668&width=672&top_left_y=217&top_left_x=264)
Fig. 1: A road intersection that includes four phases information.

## III. Problem Statement

This section introduces the preliminaries on intelligent TSCS and presents the problem description with the problem objective.

## A. Preliminaries

In this paper, we divide the original road network into multiple circular areas, while a MEC server is deployed in each of them [12]. Each MEC server covers a certain area of the actual road network and collects traffic information around each intersection in the respective area. By sharing traffic information among the MEC servers, the information for various intersections in the entire road network can be acquired. Meanwhile, we assume a road traffic environment with three vehicle lanes and four movement directions, i.e., East (E), South (S), West (W), and North (N). Each intersection is equipped with a traffic light to control the traffic flows, i.e. Drive Through (T), Turn Left (L) and Turn Right (R), by switching among various phases. A phase is a combination of non-conflict vehicular movement signals. Fig. 1 illustrates a road intersection including four phases: Phase 1 (ET and WT), Phase2 (EL and WL), Phase3 (ST and NT), and Phase4 (NL and SL). When vehicles are making a right turn at the current intersection, they can be executed in all four phases mentioned above.

We use an agent to control the variation of phase for each intersection. Based on the information of the current intersection at time $t$, the agent selects one phase from the given four phases illustrated in Fig. 1. The selected phase will be then implemented at the intersection for the time duration from $t$ to $t+\Delta t$. We set $\Delta t$ to 10 seconds to avoid excessive switching of actions by agents. The objective is to minimize the average travel time of all vehicles in the entire road network. After each change in the phase, a fixed interval (e.g., between 3 to 6 seconds) with a yellow signal will be conducted to regulate the traffic flow.

Regarding the network system, we first define the road network structure as a graph $G(V, E)$, where $V$ and $E$ denote a set of nodes and edges, respectively. $v_{i} \in V$ and $e_{i} \in E$ represent the observation information of $i$-th node and the $i$ th edge, which include the current phase of the traffic lights at the road intersection and the number of vehicles on each lane between the sender node and the receiver node. Agent $i$ is deployed at $i$-th road intersection, which is capable of observing the information of $i$-th node as well as that of all edges connected to this node. Based on the observed information $o_{i}$, agents autonomously select an appropriate phase stage.

Let $\mathcal{X}=\left\{O^{1}, \ldots, O^{T}\right\} \in \mathcal{R}^{T \times N \times d}$ denotes a spatialtemporal data containing $T$ timestamps, where $O^{t}=$ $\left\{o_{1}^{t}, \ldots, o_{N}^{t}\right\} \in \mathcal{R}^{N \times d}$ represents the signal of $N$ road intersections at the timestamp $t$, and the size of each road intersection's feature dimension is $d$. We define a hypergraph as $\mathcal{G}=\{\mathcal{V}, \mathcal{E}\}$, where $\mathcal{V}$ is the set of node set, $\mathcal{E}=\left\{E_{1}, \ldots, E_{m}\right\}$ is a set of $m$ hyperedges in the hypergraph. $E_{\alpha}$ is the hyperedge $\alpha$, which is an unordered set of nodes. Each hyperedge $e \in \mathcal{E}$ contains two or more nodes. $|e|$ is the size of hyperedge $e$. When each hyperedge $e \in \mathcal{E}$ satisfies $|e|=2$, the hypergraph will degenerate into the standard graph. In signal light control scenarios, using pairwise graphs to represent the relationships between intersections may lead to the loss of valuable information. Hypergraphs are more suitable for capturing the relevance of actual data with complex non-pairwise relationships.

## B. Problem Description

We define the problem of traffic signal control as a Markov decision process. The problem is characterized by the following major components:

- State Space $\mathcal{S}$ : The environment state $s_{t}$ consists of the number of agents, the current phase of all agents, and the number of vehicles on each lane heading towards that agent at time $t$.
- Observation Space $\mathcal{O}$ : At time $t$, each agent $i$ can only access a local observation $o_{i}^{t}$, which does not directly provide the complete system state, including all information in the traffic light adjacency graph. As illustrated in Fig. 2, $o$ consists of agent information, its current phase, the number of vehicles on each lane connected with the intersection, and the adjacency matrix that to extract information about the agent and its neighbors.
- Action $\mathcal{A}$ : At time $t$, each agent $i$ chooses an action $a_{i}^{t}$ (i.e., phase) for the next period of time. The actions taken by an intersection traffic signal control would impact its surrounding traffic flow, which in turn would influence its observations.
- Transition probability $\mathcal{P}$ : $p\left(s_{t+1} \mid s_{t}, a_{t}\right)$ is the probability of transition from state $s_{t}$ to $s_{t+1}$ when all the agents take joint action $a_{t}=\left\{a_{i}^{t}\right\}_{i=1}^{N} \in \mathcal{A}$.
- Reward $\mathcal{R}$ : Agent $i$ obtains a reward $r_{i}^{t}$ by reward function $\mathcal{S} \times \mathcal{A}_{1} \times \cdots \times \mathcal{A}_{N} \rightarrow \mathcal{R}$. In this paper, the agent's objective is to minimize the travel time for all vehicles in the road network. We define the reward for

![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-05.jpg?height=950&width=1646&top_left_y=193&top_left_x=211)
Fig. 2: An overview of our proposed framework.

each intersection $n$ as:

$$
r_{n}^{t}=-\sum_{l} u_{n, l}^{t}
$$

where $u_{n, l}^{t}$ is the queue length on the approaching lane $l$ at time $t$. For each intersection, the waiting time for vehicles is influenced by the length of the queue in the lane. As the queue lengthens, the waiting time for vehicles increases, which results in a rise in overall travel time.

- Policy $\pi$ : At time $t$, agent $i$ chooses an action $a$ based on a certain policy $\mathcal{O} \times \mathcal{A} \rightarrow \pi$, aiming to maximize the total reward.
- Entropy $\mathcal{H}$ : Entropy is a measure of the randomness or uncertainty of a random variable. Specifically, $H(\pi(\cdot \mid s))$ represents the randomness or stochasticity of a policy $\pi$ in a given state $s$. By incorporating this entropy regularization term into the objective of reinforcement learning, we maximize the cumulative reward while promoting increased randomness in the policy $\pi$.

For the given road traffic network, each traffic signal agent $i$ at time $t$ makes action $a_{i}^{t}$ with reward $r_{i}^{t}$. The objective is to approximate the total reward $\sum_{\forall i} r_{i}^{t}$ by minimizing the loss. It is worth noting that, besides the loss defined in reinforcement learning algorithm, we additionally include the hypergraph reconstruction loss (See $\operatorname{loss}_{i}^{\text {RECON }}$ in Fig. 2) to enhance the training performance of the proposed framework. We assume all agents are trained jointly while parameter sharing is not implemented due to the significant variation in the influence of each intersection's neighbors on the target intersection [31]. More details will be described in Section IV.

## IV. Hypergraph-based Deep Reinforcement Learning Algorithm

This section introduces the details of our proposed hypergraph-based deep reinforcement learning for traffic signal control with edge intelligence.

## A. Framework

Fig. 2 illustrates an overview of our proposed framework. In this framework, the road information at each intersection is collected from the MEC server. The role of the agent is to make an efficient control decision on the traffic signal phase for the respective intersection. Edge intelligence is used to enhance the data processing performance by sharing the necessary information among various MEC servers. Edge intelligence enables computation close to the data source, thereby significantly reducing data transmission latency and bandwidth requirements. Moreover, edge intelligence allows each agent to rapidly process traffic data locally, facilitating real-time traffic information sharing between intersections and the training of multiple intelligent agents deployed at intersections. This collaborative mechanism can better address the complexities of traffic flow, leading to more efficient traffic signal control. .

The construction of hypergraph involves incorporating multiple surrounding agents to acquire the spatial and temporal structure information, i.e., $o_{t}$ includes the state information of all intersections at time $t$. Meanwhile, the training process considers the historical state information as incorporating temporal dependency, i.e., $\left(o_{t}, o_{t-\Delta t}\right)$ that covers the information at time $t$ and $t-\Delta t$.

The proposed framework includes the following modules:

- Observation embedding: It is an initialization module to obtain the current observation information $o_{i}^{t}$ from agent $i$.
- Hypergraph Learning: The input of this module is the state information $O^{t}$ and $O^{t-1}$. The purpose of this module is to enhance the capabilities of both Critic Q1 and Q2 networks through the utilization of hypergraph learning. This module first creates spatial and temporal hyperedges separately to build node correlations, then it conducts hypergraph learning process to encode the attributes into the embedding space. One of the outputs of this module is the hypergraph reconstruction loss, which will be further utilized in the multi-agent reinforcement learning module to improve the training performance.
- Multi-agent deep reinforcement learning: The input of this module is the agent $i$ 's observation $o_{i}^{t}$ and reward $r$. A multi-agent soft actor-critic (MA-SAC) is introduced to obtain the best action $a_{i}^{t}$ that minimizes the predefined loss function. MA-SAC is composed of an actor network, two critic networks (Q1 and Q2 network), and two target-critic networks, which are all composed of fully connected neural networks.

## B. Observation Embedding

Each MEC server collects and aggregates road information observed by agents within MEC's respective region, such as the count of vehicles in each lane and the current signal phase. We employ multiple fully connected neurons in the multilayer perceptron (MLP) to achieve non-linear transformations and feature extraction on the input $d$-dimensional features. Rectified linear unit (ReLU) functions are applied to introduce non-linearity, resulting in an $l$-dimensional representation as:

$$
h_{i}^{t}=\operatorname{Embed}\left(o_{i}^{t}\right)=\sigma\left(o_{i}^{t} W_{e}+b_{e}\right)
$$

where $o_{i}^{t} \in \mathbb{R}^{d}$ is the observation of agent $i$ at time $t$, and $d$ is the feature dimension of intersection $i . W_{e} \in \mathbb{R}^{d \times l}$ and $b_{e} \in \mathbb{R}^{l}$ are trainable weight matrix and bias vector. $\sigma(\cdot)$ is the ReLU function. The resulting hidden state $h_{i}^{t} \in \mathbb{R}^{l}$ represents the traffic information of the $i$-th intersection at time $t . H_{\mathcal{G}}^{t}=\left\{h_{1}^{t}, \ldots, h_{N}^{t}\right\}$ that represents the initial node embedding of the entire road network, will be served as the input of the following spatio-temporal hypergraph construction process.

## C. Spatio-temporal Hypergraph Construction

First, we define the spatio-temporal hypergraph at times$\operatorname{tamp} t$ as $\mathcal{G}^{t}=\left\{\mathcal{V}^{t}, \mathcal{E}^{t}\right\}$. To better explore the spatial correlation between intersections in road network, we aggregate the features of all intersections represented by $V^{t} \in R^{N \times d}$. By constructing spatial hyperedges, we can capture higherorder spatial correlations among multiple neighboring nodes compared to the standard graph. Then, to model the temporal dependencies between intersections along the time dimension, we utilize the nodes feature of one timestamp previous to capture the historical information [40]. Thus, the node set $\mathcal{V}^{t}$ contains nodes (state information) from two consecutive timestamps, $t-1$ and $t$, which is defined as $\mathcal{V}^{t}=\left\{V^{t}, V^{t-1}\right\}$. The node feature matrices for these timestamps are $H_{\mathcal{G}}^{t}$ and $H_{\mathcal{G}}^{t-1}$ respectively.

Owing to the dynamic nature of traffic flow and road conditions, employing initial hypergraph structures alone would overlook the dynamic modifications of such structures from adjusted feature embedding. As a result, some important implicit relationships may not be directly reflected in the inherent structural framework of hypergraphs. Therefore, it is necessary to dynamically modify the hypergraph structure during the process of model optimization to adapt to the changes of traffic conditions in the road network. We propose a dynamic learning process that generates two types of hyperedges: spatial hyperedges that capture heterogeneity between traffic light agents, encoding relations among different intersections in one timestamp, and temporal hyperedges that scrutinize interactivity of historical traffic flow, modeling the continuous interaction of road intersections in consecutive timestamps. During the dynamic hyperedges generation process, we introduce two kinds of nodes: master node and candidate node. A master node $\dot{v} \in \mathcal{V}$ acts as an anchor when generating the hyperedge $e(\dot{v}) \in \mathcal{E}$, combining with a set of candidate nodes $S(\dot{v})=\{\hat{v}\}$ to collectively make up the hyperedge.

For each master node $\dot{v}_{i}^{t} \in V^{t}$ in spatio-temporal hypergraph $\mathcal{G}^{t}$ at timestamp $t$, the spatial hyperedge $e_{\text {spa }}\left(\dot{v}_{i}^{t}\right) \in \mathcal{E}^{t}$ can be generated based on the reconstruction of the master node $\dot{v}_{i}^{t}$ and the spatial candidate node set $\tilde{S}^{\text {spa }}\left(\dot{v}_{i}^{t}\right)=$ $\left\{v \mid v \in V^{t}, v \neq \dot{v}_{i}^{t}\right\}$, which is denoted as:

$$
c_{\text {spa }}\left(\dot{v}_{i}^{t}\right)=\left\|H_{\mathcal{G}}^{t}\left(\dot{v}_{i}^{t}\right) \cdot \theta_{\text {spa }}-p_{\dot{v}_{i}^{t}}^{\text {spa }} \cdot H_{\mathcal{G}}^{t}\left(\tilde{S}^{\text {spa }}\left(\dot{v}_{i}^{t}\right)\right)\right\|_{2}
$$

where $c_{\text {spa }}\left(\dot{v}_{i}^{t}\right)$ denotes the spatial reconstruction error. $\|\cdot\|_{2}$ denotes the $l 2$ norm of the vector. $H_{\mathcal{G}}^{t}\left(\dot{v}_{i}^{t}\right)$ and $H_{\mathcal{G}}^{t}\left(\tilde{S}^{\text {spa }}\left(\dot{v}_{i}^{t}\right)\right)$ are node feature matrices of the master node and the spatial candidate node set respectively. $\theta_{\text {spa }}$ is a specific trainable projection matrix when generating the spatial hyperedge $e_{\text {spa }}\left(\dot{v}_{i}^{t}\right) \in \mathcal{E}^{t} . p_{\dot{v}_{i}^{t}}^{\text {spa }} \in \mathcal{R}^{(N-1)}$ denotes the trainable reconstruction coefficient vector, with each element $p_{i_{i}^{t}}^{s p a}(v)$ representing the learned reconstruction coefficient of each node $v \in \tilde{S}^{\text {spa }}\left(\dot{v}_{i}^{t}\right)$ relative to the master node $\dot{v}_{i}^{t}$. According to $p_{\dot{v}_{i}^{t}}^{\text {spa }}$, the nodes in the spatial candidate node set $\tilde{S}^{\text {spa }}\left(\dot{v}_{i}^{t}\right)$ with reconstruction coefficient larger than the threshold $\zeta$ are selected to generate a spatial hyperedge of the master node $\dot{v}_{i}^{t}$ (See the connected through green solid lines in Fig. 2). In contrast, unselected nodes with reconstructions coefficient values lower than $\zeta$ are connected by dotted lines. This facilitates the dynamic learning of the reconstruction coefficients between the master node and each other node within the road network. By comparing with threshold $\zeta$, we are able to dynamically filter nodes more appropriate for interactions, not merely acquiring the correlation coefficients of neighbor nodes to the master node. Consequently, our approach offers greater adaptability than traditional graphbased methods when it comes to handling the interplay of spatio-temporal information between intersections. This allows for a refined and contextual response to the ever-changing dynamics of traffic networks. $S^{\text {spa }}\left(\dot{v}_{i}^{t}\right)$ is denoted as:

$$
S^{s p a}\left(\dot{v}_{i}^{t}\right)=\left\{v \mid v \in \tilde{S}^{s p a}\left(\dot{v}_{i}^{t}\right), p_{\dot{v}_{i}^{t}}^{s p a}(v)>\zeta\right\}
$$

Similarly, as shown in Fig. 2, temporal candidate nodes are encircled from $V^{t-1}$ to form the temporal hyperedge $e_{\text {tem }}\left(\dot{v}_{i}^{t}\right)$ with the master node based on the trainable reconstruction coefficient vector $p_{\dot{v}_{i}^{t}}^{\text {tem }} \in \mathcal{R}^{N}$. Overall, the loss of hyperedges generation in one timestamp is defined as:

$$
\begin{gathered}
\mathcal{L}_{\text {recon }}=\sum_{i=[1, \ldots, N]} \lambda\left(c_{\text {spa }}\left(\dot{v}_{i}^{t}\right)+c_{\text {tem }}\left(\dot{v}_{i}^{t}\right)\right)+\left(\left\|p_{\dot{v}_{i}^{t}}^{\text {spa }}\right\|_{1}+\left\|p_{\dot{v}_{i}^{t}}^{\text {tem }}\right\|_{1}\right) \\
+\gamma_{2}\left(\left\|p_{\dot{v}_{i}^{t}}^{\text {spa }}\right\|_{2}+\left\|p_{\dot{v}_{i}^{t}}^{\text {tem }}\right\|_{2}\right)
\end{gathered}
$$

where $\|\cdot\|_{1}$ denotes the $l 1$ norm of the vector and $c_{\text {tem }}$ denotes the reconstruction error of temporal hyperedges. $\lambda$ is the weight hyperparameter of the reconstruction error. $\gamma_{2}$ is the regularizing factor to balance $l 1$ norm and $l 2$ norm of the two types of reconstruction coefficient vectors.

## D. Spatio-temporal Hypergraph Learning

1) Hyperedge Embedding Updating: Let Re represents the correlation between all nodes (within and not within the candidate node set $S^{s p a}\left(\dot{v}_{i}^{t}\right)$ ) in the road network and the master node $\dot{v}_{i}^{t}$ at timestamps t , with entries are as below:

$$
\operatorname{Re}\left(v, e\left(\dot{v}_{i}^{t}\right)\right)=\left\{\begin{array}{cc}
1, & v=\dot{v}_{i}^{t} \\
p_{\dot{v}_{i}^{t}}(v), & v \in S^{s p a}\left(\dot{v}_{i}^{t}\right) \\
0, & \text { otherwise }
\end{array}\right.
$$

The embedding of hyperedges is aggregated by node features as follows:

$$
E\left(e\left(\dot{v}_{i}^{t}\right)\right)=\frac{\sum_{v \in \mathcal{V}^{t}} \operatorname{Re}\left(v, e\left(\dot{v}_{i}^{t}\right)\right) \times H_{\mathcal{G}}^{t}(v)}{\sum_{v \in \mathcal{V}^{t}} \operatorname{Re}\left(v, e\left(\dot{v}_{i}^{t}\right)\right)}
$$

2) Multi-head Node Embedding Updating: After implementing the update of hyperedges embeddings, we can utilize the information from the spatial hyperedge and temporal hyperedges to accomplish the update of the master node $\dot{v}_{i}^{t}$. The hyperedges associated with node $\dot{v}_{i}^{t}$ is denoted as $\left\{e_{\text {spa }}\left(\dot{v}_{i}^{t}\right), e_{\text {tem }}\left(\dot{v}_{i}^{t}\right)\right\}$. We calculate multi-head attention between the master node and the two types of hyperedge, and subsequently employ the normalized attention as the weight for each hyperedge. The calculation process for the weights of the two types of hyperedge is similar, and we thus take calculating spatial hyperedge attention as an example:

$$
\operatorname{att}^{h}\left(\dot{v}_{i}^{t}, e_{s p a}\left(\dot{v}_{i}^{t}\right)\right)=\frac{Q^{h}\left(\dot{v}_{i}^{t}\right) \cdot \Theta_{s p a}^{a t t} \cdot K_{s p a}^{h}\left(\dot{v}_{i}^{t}\right)^{T}}{\sqrt{d}}
$$

where

$$
\begin{gathered}
Q^{h}\left(\dot{v}_{i}^{t}\right)=H_{\mathcal{G}}^{t}\left(\dot{v}_{i}^{t}\right) \cdot Q-\text { Lin }^{h} \\
K_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right)=E\left(e_{\text {spa }}\left(\dot{v}_{i}^{t}\right)\right) \cdot K-\text { Lin }_{\text {spa }}^{h}
\end{gathered}
$$

First, for the $h$-th attention head $\operatorname{att}^{h}\left(\dot{v}_{i}^{t}, e_{\text {spa }}\left(\dot{v}_{i}^{t}\right)\right)$, we apply a linear transformation matrix $Q$-Lin ${ }^{h} \in \mathcal{R}^{d \times \frac{d}{K}}$ to project the feature information of the master node $\dot{v}_{i}^{t}$ into the $h$-th query vector $Q^{h}\left(\dot{v}_{i}^{t}\right)$. The value of $K$ is the number of attention heads. Additionally, We project the spatial hyperedge $e_{\text {spa }}\left(\dot{v}_{i}^{t}\right)$ into the $h$-th key vector $K_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right)$ on the same dimension. Next, we apply a trainable weight matrix $\Theta_{\text {spa }}^{\text {att }} \in \mathcal{R} \frac{d}{K} \times \frac{d}{K}$ to obtain $h$-th spatial attention, and $\sqrt{d}$ acts as a scaling factor. The $h$-th temporal attention $a t t^{h}\left(\dot{v}_{i}^{t}, e_{\text {tem }}\left(\dot{v}_{i}^{t}\right)\right)$ is calculated in a similar manner. Finally, the weight of the spatial hyperedge $w_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right)$ and the temporal hyperedge $w_{\text {tem }}^{h}\left(\dot{v}_{i}^{t}\right)$ are calculated by softmax normalization to att $^{h}\left(\dot{v}_{i}^{t}, e_{\text {tem }}\left(\dot{v}_{i}^{t}\right)\right)$ and $\operatorname{att}^{h}\left(\dot{v}_{i}^{t}, e_{\text {spa }}\left(\dot{v}_{i}^{t}\right)\right)$. The attentive aggregation of different heads among hyperedges for updating node embedding of $\dot{v}_{i}^{t}$ (referred to as wavy lines in Fig. 2 is denoted as :

$$
\begin{aligned}
Q_{V^{t}}\left(\dot{v}_{i}^{t}\right)=M L P\left(\|_{h \in[1, K]}\right. & \left(w_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right) \times K_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right)\right. \\
& \left.\left.+w_{\text {tem }}^{h}\left(\dot{v}_{i}^{t}\right) \times K_{\text {tem }}^{h}\left(\dot{v}_{i}^{t}\right)\right)\right)
\end{aligned}
$$

where || represents concatenation. We first aggregate two types of hyperedges associated with the master node on the $h$-th attention head, and then concatenate the results from all $K$ heads. Subsequently, the node embedding of $\dot{v}_{i}^{t}$ is updated by a shallow MLP. We average the node embedding of all nodes $Q_{V^{t}}$ in road network at timestamp $t$ to read-out the graph representation of $\mathcal{G}^{t}$, which is denoted as $Q_{\mathcal{G}^{t}} \in \mathcal{R}^{d}$.

To realize the procedure in an end-to-end fashion, the loss function used in the training process is denoted as :

$$
\mathcal{L}_{H G}=\beta \mathcal{L}_{\text {recon }}+(1-\beta) M S E\left(M L P\left(Q_{\mathcal{G}^{t}}\right), y^{t}\right)
$$

where MSE is the mean squared error function. $\beta$ is a weight hyperparameter to balance the impact of reconstruction loss and Q-value loss. $y^{t}$ is the target Q-value (referred to as $T D_{\text {target }}$ in Fig. 2)

## E. Multi-agent Deep Reinforcement Learning

We introduce MA-SAC based on the entropy-regularized reinforcement learning for traffic signal control. In entropyregularized reinforcement learning, the agent gets a reward $r$ at each time $t$ proportional to the entropy of the policy at that time. The objective of MA-SAC is to not only optimize the cumulative expected rewards, but also maximize the expected entropy of the policy as:

$$
\pi^{*}=\arg \max _{\pi} \mathbb{E}_{\pi}\left(\sum_{\forall t} r\left(o_{t}, a_{t}\right)+\alpha H\left(\pi_{t}\left(\cdot \mid o_{t}\right)\right)\right)
$$

where $\alpha$ is temperature parameter that determines the relative importance of the entropy term versus the reward [41]. $H\left(\pi_{t}\left(\cdot \mid o_{t}\right)\right)$ is the entropy calculated by:

$$
H\left(\pi_{t}\left(\cdot \mid o_{t}\right)\right)=-\sum_{a} \pi_{t}\left(a_{t} \mid o_{t}\right) \log \left(\pi_{t}\left(a_{t} \mid o_{t}\right)\right)
$$

To assist the automatic process of tuning the entropy regularization, the expected entropy can be limited to be no less than an objective value $\mathcal{H}_{0}$, and thus, the objective can be reformulated as a constrained optimization problem as:

$$
\pi^{*}=\max _{\pi} \mathbb{E}_{\pi}\left(\sum_{\forall t} r\left(o_{t}, a_{t}\right)\right)
$$

s.t.

$$
\mathbb{E}_{\left(o_{t}, a_{t}\right) \sim \rho_{\pi}}\left(-\log \left(\pi_{t}\left(a_{t} \mid o_{t}\right)\right)\right) \geq \mathcal{H}_{0}
$$

During the process of adjusting the entropy regularization coefficient for each agent, the temperature parameter $\alpha$ is utilized to improve the training performance of actor network. The value of $\alpha$ increases when the entropy obtained from the actor network is lower than the target value $\mathcal{H}_{0}$. In this way, it increases the importance of the policy entropy term in the actor network's loss function. Conversely, decreasing the value of $\alpha$ will reduce the importance of the policy entropy term and allow for a greater focus on the reward value improvement. Therefore, the choice of the entropy regularization coefficient $\alpha$ is crucial. By automatically adjusting the entropy regularization term, we derive the loss function for $\alpha$ using simple mathematical techniques so that we do not need to set it as a hyperparameter. The loss function of $\alpha$ is defined as:

$$
L(\alpha)=\mathbb{E}_{\pi}\left[-\alpha \log \pi\left(a_{t} \mid o_{t}\right)-\alpha \mathcal{H}_{0}\right]
$$

MA-SAC adopts an actor-critic architecture with policy and value networks, which can reuse the collected data and entropy maximization to achieve effective exploration. As illustrated in the upper-right part of Fig. 2. MA-SAC consists of six networks: an actor network and four critic networks (Q1 network, Q2 network, Q1 target network, and Q2 target network) and an $\alpha$ network. The summary of these networks is as below:

- Actor network: The actor network is responsible for exploring and selecting actions based on the learned policy, which influences the behavior of the agent in the multi-agent environment. The input includes the batch size, the number of intersections and state. Based on the probability that each action to be executed, the training results aim to maximize the overall state value $V^{\pi}(o)$ calculated by:
$$
V^{\pi}(o)=\mathbb{E}_{\pi}\left(Q^{\pi}\left(o_{t}, a_{t}\right)+\alpha H\left(\pi_{t}\left(\cdot \mid o_{t}\right)\right)\right)
$$
where $Q^{\pi}\left(o_{t}, a_{t}\right)$ is the Q-function expressed by:
$$
Q^{\pi}\left(o_{t}, a_{t}\right)=\mathbb{E}_{\pi}\left(r\left(o_{t}, a_{t}, o_{t+1}\right)+\gamma V^{\pi}\left(o_{t+1}\right)\right)
$$
The actor network outputs the probability of the available actions as $\pi_{\phi}\left(a_{t} \mid o_{t}\right)$ and its respective entropy value as $H_{\pi}\left(a_{t} \mid o_{t}\right)$.
- Critic network: The critic network is designed to calculate the Q value to evaluate the action. As illustrated in Fig. 2. the critical Q-network represents the estimation of the action value while the target critic network indicates the estimation of the state value. To stabilize the training process, the update frequency of target critic networks is less than that of the critic Q-network. Different from the actor networks, the output of the critic network is the value of Q function as $q_{1}\left(o_{t+1}, a_{t}\right)$ and $q_{2}\left(o_{t+1}, a_{t}\right)$.

Algorithm 1 shows the details of our developed MA-SAC algorithm. This algorithm mainly consists of two phases: experience gathering and network training. In experience gathering phase, the experience replay mechanism is incorporated to mitigate the correlation among data samples. Each agent $i$ performs the actions a generated in each episode, and then stores the tuples ( $o_{t}, a_{t}, r_{t}, o_{t+1}$ ) into the replay buffer (line 3 to 4 in Algorithm 1).

The training stage begins once the data in the replay buffer reaches the given threshold Thres ${ }_{\text {size }}$. During each step, some data will be randomly chosen from the replay buffer to update the parameters of both the actor networks and critic networks. The actor network updates the target by:

$$
\begin{aligned}
\mathcal{J}= & \mathbb{E}_{o_{t}, a_{t}}\left(\alpha \log \left(\pi_{i}\left(a_{i} \mid o_{i}\right)\right)\right. \\
& \left.-\left.Q_{i}^{\pi}\left(o_{t}, a_{1}, \ldots, a_{N}\right)\right|_{a_{i}=\pi_{i}\left(o_{i}\right)}\right), i=1,2
\end{aligned}
$$

The target for Q functions is expressed by:

$$
\begin{aligned}
& y_{i}=r_{i}+ \\
& \quad \gamma \mathbb{E}\left(\min _{i=1,2} Q_{\phi_{\text {targ }, i}}\left(o_{t+1}, \tilde{a}_{t+1}\right)-\alpha \log \pi_{\theta}\left(\tilde{a}_{t+1} \mid o_{t+1}\right)\right), \\
& \tilde{a}_{t+1} \sim \pi_{\theta}\left(\cdot \mid o_{t+1}\right)
\end{aligned}
$$

Based on the obtained targets, the critic networks are updated by minimizing the loss function calculated by:

$$
\mathcal{L}=(1-\beta) \mathbb{E}_{o_{t}, a_{t}, r_{t}, o_{t+1}}\left(Q_{i}^{\pi}\left(o_{t}, a_{1}, \ldots, a_{N}\right)-y_{i}\right)^{2}+\beta \mathcal{L}_{\text {recon }}
$$

where $\beta$ is a weight hyperparameter to trade off the effects of temporal difference (TD) target and the loss of hyperedges generation (See Equation 5) to enhance the training capability of Q1 and Q2 networks in hypergraph learning module.

In order to ensure the stability of training, the parameters of both actor networks and critic networks are copied to the corresponding target networks using the soft update method. This process is illustrated in line 11 of Algorithm 1, where $\rho$ is the update ratio.

```
Algorithm 1: Multi-agent Soft Actor-Critic (MA-SAC)
Initial policy parameters \(\theta\), Q-function parameters \(\phi_{1}\),
    \(\phi_{2}\), empty replay buffer \(\mathcal{D}\);
Set target parameters equal to main parameters
    \(\phi_{\text {targ. } 1} \leftarrow \phi_{1}, \phi_{\text {targ. } 2} \leftarrow \phi_{2}\);
Repeat Observe state \(s\) and select action \(a \sim \pi_{\theta}\left(\cdot \mid o_{t}\right)\);
Store ( \(o_{t}, a_{t}, r_{t}, o_{t+1}\) ) in replay buffer \(\mathcal{D}\);
    for each training step
        Sample a random mini-batch of transitions,
            \(\mathcal{B}=\left\{\left(o_{t}, a_{t}, r_{t}, o_{t+1}\right)\right\}\) from \(\mathcal{D}\);
        Compute targets for the Q functions by
            Equation 21:
        Update critic networks by Equation 22;
        Update actor networks by Equation 20;
        Update temperature by Equation 17;
        Update target networks with
            \(\phi_{\text {targ }, 1} \leftarrow \rho \theta_{\text {targ }, 1}+(1-\rho) \phi_{1}\),
            \(\phi_{\text {targ }, 2} \leftarrow \rho \theta_{\text {targ }, 2}+(1-\rho) \phi_{2} ;\)
    end
    Until convergence
```


## V. Experiments

This section presents a detailed description of the extensive experiments conducted to analyze the performance of our proposed method and validate its effectiveness in traffic signal control.

TABLE I: Main parameter settings.
| Parameter | Value |
| :--- | :--- |
| Batch size | 20 |
| Episodes | 50 |
| Target entropy | -0.5 |
| Learning rate | 0.0001 (actor), 0.01 (critic), and 0.001( $\alpha$ ) |
| Replay memory (Thres ${ }_{\text {size }}$ ) | 1000 |
| Optimizer | Adam |
| Head number (K) | 1 |
| Discount rate $(\gamma)$ | 0.98 |
| Reconstruction error ( $\lambda$ ) | 0.001 |
| Regularizing factor $\left(\gamma_{2}\right)$ | 0.2 |
| Update ratio ( $\rho$ ) | 0.005 |


## A. Experimental Settings

We conduct the experiments on CityFlow [42], which is an open-source traffic simulator that supports city-wide largescale traffic signal controller and flexible definitions for road network and traffic flow. After feeding the given traffic datasets into the simulator, a vehicle moves towards its destination according to the environment setting. This simulator provides the road state based on the given traffic signal control method and simulates the behavior of individual vehicles, providing the detail of traffic evolution in a road network.

We introduce four synthetic traffic datasets (Unidirect ${ }_{6 \times 6}$, Bidirect $_{6 \times 6}$, Unidirect ${ }_{10 \times 10}$, and Bidirect ${ }_{10 \times 10}$ ) and two realworld traffic datasets ( $D_{\text {Hangzhou }}$ and $D_{\text {Jinan }}$ ) to validate the robustness of our proposed method. The details of them are as below:

- Synthetic dataset: Unidirect and Bidirect indicate uniand bi-directional traffic, respectively. $6 \times 6$ and $10 \times 10$ represent the size of network, i.e., a 6×6 or a 10×10 grid network. For these datasets, each intersection has four directions as East (E), South (S), West (W), and North (N). Each direction is with 3 lanes (300 meters in length and 3 meters in width). In bi-directional traffic, vehicles arrive uniformly with 300 vehicles/lane/hour in $\mathrm{W} \leftrightarrow \mathrm{E}$ direction and 90 vehicles/lane/hour in $\mathrm{S} \leftrightarrow \mathrm{N}$ direction. Only W→E and N→S directional flows travel in unidirectional traffic.
- Real-world dataset: $D_{\text {Hangzhou }}$ and $D_{\text {Jinan }}$ are publicly available real-world traffic data for Hangzhou City and Jinan City, respectively. The traffic flows are processed from multiple sources. The number of intersections is 16, and 12 for these two datasets respectively. More details can be found in [31].

The main parameter settings of our proposed methods are summarized in Table I.

## B. Baseline Methods

We verify the performance of our proposed hypergraphbased deep reinforcement learning method, referred to as HG-DRL, with 6 comparative methods. These methods include the traditional transportation methods, reinforcement learning methods, and some that incorporate graph learning. To ensure a fair comparison, we utilize the optimal parameters configurations for various datasets as specified in the original open sourcecodes of the baseline methods. The details of the baseline methods are described as below:

- Fixed-time [20]: Employing a pre-defined plan for cycle length and phase time in traffic light control. It is widely applied when the traffic flow is steady.
- MaxPressure [21]: Implementing traffic signal control by relieving the vehicles on the lane with maximum pressure (a pre-defined metric about upstream and downstream queue length).
- PressLight [27]: Utilizing the concept of MaxPressure and deep reinforcement learning to effectively optimize the pressure at each intersection. This method is designed to solve the multi-intersection signal control problems. The batch size is 20, episodes is 100, learning rate is 0,001, replay memory is 3000, discount rate is 0.8, and Adam is used as optimizer.
- MPLight [22]: This method utilizes the concept of pressure to achieve signal coordination at the regional level in a reinforcement learning-based approach, while also employing a network structure specifically designed to handle unbalanced traffic flow. The key parameters are configured to match those used in PressLight.
- CoLight [31]: A graph attention network is introduced in the reinforcement learning setting of multiintersection traffic signal control to enhance coordination and decision-making. The replay memory is 1000, while RMSProp is used as optimizer. Other main parameters are set as the same as those in Presslight.
- GCN-SAC: We design this method for conducting ablation experiments to validate the performance between standard graphs and hypergraphs. In the reinforcement learning module, we set GCN-SAC to be the identical as HG-DRL, while in GCN-SAC, graph attention network (GAT) is used to facilitate information interaction between adjacent nodes. The key parameters are configured to match those used in HG-DRL.

## C. Evaluation Metric

1) Travel Time: It is defined as the average travel time (ATT) of all vehicles spend between entering and leaving the area. This value is affected by the factors such as red/yellow traffic signals and traffic congestion. Travel time is a widely adopted criterion to measure the performance of traffic signal control [43].
2) Throughput: It indicates the number of vehicles that have finished their trips until the current simulation step. A larger throughput value indicates the better performance in traffic signal control.

It is worth noting that ATT represents the average travel time of all vehicles across the entire road network within a given time period. In cases where vehicles enter the network but do not exit it, a simulated end time is assigned as their exit time from the current network. Consequently, these vehicles, which enter the network later and do not exit, play a role in reducing the overall ATT for all vehicles. Therefore, throughput also serves as a crucial evaluation metric, with higher values indicating that a greater number of vehicles have successfully completed their trips within the specific time period. This signifies improved control performance of a given method.

TABLE II: Performance of average travel time (in seconds) for various methods.
| Methods | Unidirect $_{6 \times 6}$ | Bidirect $_{6 \times 6}$ | Unidirect $_{10 \times 10}$ | Bidirect $_{10 \times 10}$ | $D_{\text {Hangzhou }}$ | $D_{\text {Jinan }}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Fixed-time | 210.94 | 210.94 | 345.82 | 345.82 | 718.29 | 814.11 |
| MaxPressure | 186.56 | 195.49 | 297.18 | 322.71 | 407.17 | 343.90 |
| PressLight | 365.58 | 256.89 | 313.23 | 349.07 | 421.18 | 354.93 |
| MPLight | 214.69 | 238.27 | 297.38 | 311.05 | 324.67 | 334.01 |
| CoLight | 174.73 | 173.88 | 347.87 | 352.75 | 301.75 | 326.75 |
| GCN-SAC | 173.37 | 172.31 | 297.75 | 306.16 | 336.15 | 332.36 |
| HG-DRL | $\mathbf{1 6 8 . 8 5} \pm \mathbf{2 . 7 0}$ | $\mathbf{1 6 7 . 7 7} \pm \mathbf{1 . 0 1}$ | $\mathbf{2 8 6 . 8 7} \pm \mathbf{2 . 4 2}$ | $\mathbf{2 8 5 . 8 5} \pm \mathbf{1 . 7 5}$ | $\mathbf{2 9 5 . 7 1} \pm \mathbf{2 . 0 4}$ | $\mathbf{2 7 8 . 2 2} \pm \mathbf{3 . 4 6}$ |


TABLE III: Performance of throughput for various methods.
| Methods | Unidirect $_{6 \times 6}$ | Bidirect $_{6 \times 6}$ | Unidirect $_{10 \times 10}$ | Bidirect ${ }_{10} \times 10$ | $D_{\text {Hangzhou }}$ | $D_{\text {Jinan }}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Fixed-time | 2190 | 4380 | 3480 | 6960 | 1989 | 3475 |
| MaxPressure | 2214 | 4408 | 3542 | 7036 | 2664 | 5613 |
| PressLight | 2295 | 4627 | 3859 | 7736 | 2802 | 6043 |
| MPLight | 2313 | 4640 | 3866 | 7736 | 2923 | 5927 |
| CoLight | 2327 | 4652 | 3865 | 7743 | 2929 | 6061 |
| GCN-SAC | 2324 | 4652 | 3870 | 7744 | 2915 | 6069 |
| HG-DRL | $\mathbf{2 3 2 7} \pm \mathbf{3}$ | $\mathbf{4 6 5 2} \pm \mathbf{2}$ | $\mathbf{3 8 7 0} \pm \mathbf{6}$ | $7755 \pm 4$ | $\mathbf{2 9 3 2} \pm \mathbf{4}$ | $\mathbf{6 1 4 9} \pm \mathbf{5}$ |


## D. Performance Evaluation

Tables II and III summarize the performance of our proposed HG-DRL against the classic transportation methods as well as state-of-the-art reinforcement learning methods in both synthetic and real-world datasets. The results demonstrate that our proposed HG-DRL outperforms other comparative methods in all datasets, achieving the minimum ATT for all vehicles entering the road network while maximizing throughput. These findings indicate that our proposal exhibits superior traffic signal control strategies.

In details, HG-DRL reduces ATT by 2.60\% and 2.63\% compared to the second-best method GCN-SAC in Unidirect ${ }_{6 \times 6}$ and Bidirect $_{6 \times 6}$ respectively. When the road network scale expands to 10×10, the advantage of our proposal against the second-best method grows to 3.46\% and 6.63\% for unidirection and bi-direction topology respectively. This is because our introduced hypergraph can capture abundant higherorder temporal and spatial correlations between multiple intersections in large-scale road network. Meanwhile, in real-world dataset $D_{\text {Jinan }}$, HG-DRL can reduce ATT by 14.85\% compared to the second-best method Colight. This is due to the fact that the driving paths of vehicles in real datasets are more complex than the synthetic datasets, and our proposed method can dynamically process key information from multiple upstream and downstream intersections based on historical road conditions.

In terms of the learning curves for different methods, our proposed method HG-DRL demonstrates enhanced postconvergence stability compared to other baseline methods. This stability arises from HG-DRL's ability to dynamically construct hyperedges, enabling efficient capture and representation of complex spatio-temporal correlations inherent in traffic signal control systems. For example, CoLight demonstrates notable fluctuations in result values across a broad range of episodes, whereas our proposed method maintains consistent stability within the same range. This further substantiates the capability of HG-DRL to sustain stability across a wide range while achieving optimal performance. These findings align with the trends observed in the throughput evolution, as shown in Fig. 4.

Regarding the other comparative methods, the traditional

![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-10.jpg?height=382&width=851&top_left_y=962&top_left_x=1074)
Fig. 3: Learning curves for different methods.

![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-10.jpg?height=382&width=849&top_left_y=1491&top_left_x=1074)
Fig. 4: Throughput evolution for different methods.

non-reinforcement learning algorithms like Fixed-time and MaxPressure are found to have subpar performance in traffic signal control since they are unable to learn from the environmental feedback, and thus cannot adopt more reasonable traffic signal control strategies in real-time based on the overall condition of the road network. Additionally, these two methods aim to enhance the efficiency of ATT at the expense of throughput as shown in Table III. On the other hand, reinforcement learning-based methods like PressLight and MPLight utilize a basic DQN in their reinforcement learning module. However, their reward functions solely focus on pressure, which fails to account for the number of vehicles on entering lanes. This oversight results in a decrease in the performance of both average travel time and throughput.

![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-11.jpg?height=471&width=1738&top_left_y=226&top_left_x=165)
Fig. 5: Impact of threshold $\zeta$.

![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-11.jpg?height=468&width=1745&top_left_y=829&top_left_x=161)
Fig. 6: Impact of hypergraph loss coefficient $\beta$

![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-11.jpg?height=406&width=591&top_left_y=1390&top_left_x=170)
(a) Bidirect $_{6 \times 6}$

![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-11.jpg?height=406&width=587&top_left_y=1392&top_left_x=769)
(b) $D_{\text {Hangzhou }}$

(c) $D_{\text {Jinan }}$

Fig. 7: Impact of attention head number $K$.

## E. Ablation Study

We conduct the ablation study to validate the importance of hypergraph and DRL across three different datasets as shown in Table IV In this table, "w/o HG" indicates the replacement of hypergraph with traditional pairwise GAT, while "w/o DRL" removes the DRL and installs regular actorcritic method. The results demonstrate that the hypergraph module enhances the average travel time by at most 16\% compared with the one without it, which verifies that the dynamic construction of spatial and temporal hyperedges DRL can outperform that with actor-critic in terms of travel time up to 10\%. This advantage primarily attributes to the ability of MA-SAC to adaptively learn optimal policies by analyzing the interaction between traffic signal timing and road traffic flow dynamics.

TABLE IV: Results of ablation study in terms of average travel time

| Method | $D_{\text {Hangzhou }}$ | $D_{\text {Jinan }}$ | Bidirect $_{6 \times 6}$ |
| :--- | :--- | :--- | :--- |
| w/o HG | 336.15 | 332.36 | 172.31 |
| w/o DRL | 305.4 | 310.60 | 175.4 |
| HG-DRL (Ours) | 295.71 | 278.22 | 167.77 |

effectively captures the spatio-temporal dependencies among traffic signals within road network. Meanwhile, HG-DRL with
F. Sensitive Analysis

We validate the impact of three key parameters of our proposed HG-DRL in three datasets: Bidirect $_{6 \times 6}, D_{\text {Hangzhou }}$, and $D_{\text {Jinan }}$.

1) Impact of threshold $\zeta$ : Threshold $\zeta$ serves as an important parameter in dynamically constructing hypergraph and capturing crucial neighbor information (See Equation 4). Fig. 5 show the impact of threshold $\zeta$. With the initial increase in the threshold value $\zeta$, ATT of all vehicles in the entire road network decreases. This reduction occurs due to a reduction in the number of nodes included in the hyperedges constructed by the master node within the road network. For all datasets, the best ATT performance is observed when the threshold $\zeta$ is set at 0.1. If the threshold value $\zeta$ surpasses 0.1, the filtering based on this threshold becomes more stringent, resulting in the exclusion of nodes with potential correlations from information interaction. Consequently, it diminishes the performance of ATT.
2) Impact of hypergraph loss coefficient $\beta$ : As an essential component of our proposed method, the hypergraph incorporates two types of hyperedge construction losses into the reinforcement learning loss function (see Equation 12). To investigate the impact of the hypergraph construction loss on the experimental results, we conducted a sensitivity experiment on the hypergraph loss coefficient $\beta$ in the aforementioned three datasets. The selected range [0, 0.1] for the $\beta$ value is chosen to effectively scale the two components of the loss function (see Equation 12). This ensures their values fall within a comparable range, facilitating a thorough analysis of the trade-off between them. The experimental results are shown in Fig. 6. When $\beta$ is set to 0.001, ATT reaches its optimal value across all three datasets. This observation confirms that satisfactory results are not solely dependent on a single $\beta$ value in our proposed method, but rather occur within a consistent range of $\beta$ values. On the other hand, when $\beta$ is set to 0, it indicates that the loss incurred by hypergraph construction is ignored, resulting in substantial decrease in ATT performance compared to the optimal value. While the results demonstrate the promising performance of our proposed method in the current experimental setup, achieving robust sensitivity performance remains a challenging task, which should be further investigated in future work.
3) Impact of Attention Head Number K: To evaluate the effectiveness of multi-head attention, we tested different numbers of attention heads $K$ across three datasets. Selecting an appropriate $K$ is beneficial for better control of intersection signals. As shown in Fig. 7, in Bidirect ${ }_{6 \times 6}$ and $D_{\text {Hangzhou }}$, the ATT increases with the number of attention heads compared to the case when $K=1$. This suggests that having more types of attention do not improve the decision-making performance of model when the head number $K>1$. For $D_{\text {Jinan }}$, as the number of attention heads increased, the ATT gradually decreased. However, when $K>5$, the advantage of having more types of attention vanished, leading to a significant increase in ATT.

## VI. Conclusion

In this paper, we propose a framework that can cooperate with multiple edge computing servers for realizing intelligent traffic signal control. Within this framework, we introduce a multi-agent collaborative reinforcement learning algorithm based on MA-SAC in multi-intersection environments. In order to promote the effective decision-making and improved processing of spatio-temporal information among multiple agents, we incorporate hypergraph learning into the MA-SAC. We design the dynamic generation of spatio-temporal hyperedges to construct hypergraphs with enhanced modeling capabilities. We then utilize multi-head attention to update intersection information, enabling dynamic spatio-temporal interactions between road intersections. The results obtained from extensive experiments demonstrate that our proposed method outperforms state-of-the-art ones in traffic signal control, achieving improvements in both travel time and throughput, while exhibiting a more stable post-convergence performance. Our future direction is to study data cleaning and integration schemes to mitigate the impact of missing or noisy existing in the collected input data, which aims to enhance the robustness of our proposed method.

## References

[1] L. F. P. de Oliveira, L. T. Manera, and P. D. G. D. Luz, "Development of a smart traffic light control system with real-time monitoring," IEEE Internet of Things Journal, vol. 8, no. 5, pp. 3384-3393, 2021.
[2] O. Younis and N. Moayeri, "Employing cyber-physical systems: Dynamic traffic light control at road intersections," IEEE Internet of Things Journal, vol. 4, no. 6, pp. 2286-2296, 2017.
[3] Z.-G. Chen, Z.-H. Zhan, S. Kwong, and J. Zhang, "Evolutionary computation for intelligent transportation in smart cities: A survey [review article]," IEEE Computational Intelligence Magazine, vol. 17, no. 2, pp. 83-102, 2022.
[4] H. Dui, S. Zhang, M. Liu, X. Dong, and G. Bai, "IoT-enabled real-time traffic monitoring and control management for intelligent transportation systems," IEEE Internet of Things Journal, vol. 11, no. 9, pp. 15 842-15854, 2024.
[5] Y. Gu, K. Zhang, Q. Liu, W. Gao, L. Li, and J. Zhou, " $\pi$-Light: Programmatic interpretable reinforcement learning for resource-limited traffic signal control," Proceedings of the AAAI Conference on Artificial Intelligence, vol. 38, pp. 21 107-21 115, 2024.
[6] P. Arthurs, L. Gillam, P. Krause, N. Wang, K. Halder, and A. Mouzakitis, "A taxonomy and survey of edge cloud computing for intelligent transportation systems and connected vehicles," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 7, pp. 6206-6221, 2022.
[7] D. Xu, T. Li, Y. Li, X. Su, S. Tarkoma, T. Jiang, J. Crowcroft, and P. Hui, "Edge intelligence: Empowering intelligence to the edge of network," Proceedings of the IEEE, vol. 109, no. 11, pp. 1778-1837, 2021.
[8] T. Zhang, Z. Shen, J. Jin, X. Zheng, A. Tagami, and X. Cao, "Achieving democracy in edge intelligence: A fog-based collaborative learning scheme," IEEE Internet of Things Journal, vol. 8, no. 4, pp. 2751-2761, 2021.
[9] M. Wang, X. Xiong, Y. Kan, C. Xu, and M.-O. Pun, "UniTSA: A universal reinforcement learning framework for V2X traffic signal control," IEEE Transactions on Vehicular Technology, pp. 1-16, 2024.
[10] B. Zhou, Q. Zhou, S. Hu, D. Ma, S. Jin, and D.-H. Lee, "Cooperative traffic signal control using a distributed agent-based deep reinforcement learning with incentive communication," IEEE Transactions on Intelligent Transportation Systems, vol. 25, no. 8, pp. 10 147-10 160, 2024.
[11] H. Jiang, Z. Li, Z. Li, L. Bai, H. Mao, W. Ketter, and R. Zhao, "A general scenario-agnostic reinforcement learning for traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 25, no. 9, pp. 11330-11344, 2024.
[12] T. Wang, A. Hussain, L. Zhang, and C. Zhao, "Collaborative edge computing for social internet of vehicles to alleviate traffic congestion," IEEE Transactions on Computational Social Systems, vol. 9, no. 1, pp. 184-196, 2022.

[13] H. Ge, D. Gao, L. Sun, Y. Hou, C. Yu, Y. Wang, and G. Tan, "Multi-agent transfer reinforcement learning with multi-view encoder for adaptive traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 8, pp. 12572-12587, 2022.
[14] F. Mao, Z. Li, Y. Lin, and L. Li, "Mastering arterial traffic signal control with multi-agent attention-based soft actor-critic model," IEEE Transactions on Intelligent Transportation Systems, vol. 24, no. 3, pp. 3129-3144, 2023.
[15] T. Nishi, K. Otaki, K. Hayakawa, and T. Yoshimura, "Traffic signal control based on reinforcement learning with graph convolutional neural nets," in Proceedings of the International Conference on Intelligent Transportation Systems, 2018, pp. 877-883.
[16] S. Rahmani, A. Baghbani, N. Bouguila, and Z. Patterson, "Graph neural networks for intelligent transportation systems: A survey," IEEE Transactions on Intelligent Transportation Systems, vol. 24, no. 8, pp. 8846-8885, 2023.
[17] Y. Wang, T. Xu, X. Niu, C. Tan, E. Chen, and H. Xiong, "STMARL: A spatio-temporal multi-agent reinforcement learning approach for cooperative traffic light control," IEEE Transactions on Mobile Computing, vol. 21, no. 6, pp. 2228-2242, 2022.
[18] A. Antelmi, G. Cordasco, M. Polato, V. Scarano, C. Spagnuolo, and D. Yang, "A survey on hypergraph representation learning," ACM Computing Surveys, vol. 56, no. 1, 2023.
[19] T. Zhang, Y. Liu, Z. Shen, X. Ma, X. Chen, X. Huang, J. Yin, and J. Jin, "Learning from heterogeneity: A dynamic learning framework for hypergraphs," IEEE Transactions on Artificial Intelligence, 2024.
[20] P. Koonce, L. A. Rodegerdts, K. Lee, S. Quayle, S. Beaird, C. Braud, J. A. Bonneson, P. J. Tarnoff, and T. Urbanik, "Traffic signal timing manual," in Federal Highway Administration, 2008.
[21] P. Varaiya, The Max-Pressure Controller for Arbitrary Networks of Signalized Intersections. Springer, 2013, vol. 2, pp. 27-66.
[22] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, pp. 3414-3421, 2020.
[23] F. Mao, Z. Li, and L. Li, "A comparison of deep reinforcement learning models for isolated traffic signal control," IEEE Intelligent Transportation Systems Magazine, vol. 15, no. 1, pp. 160-180, 2023.
[24] X. Wang, L. Ke, Z. Qiao, and X. Chai, "Large-scale traffic signal control using a novel multiagent reinforcement learning," IEEE Transactions on Cybernetics, vol. 51, no. 1, pp. 174-187, 2021.
[25] S. Rizzo, G. Vantini, and S. Chawla, "Time critic policy gradient methods for traffic signal control in complex and congested scenarios," in Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2019, pp. 1654-1664.
[26] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 3, pp. 1086-1095, 2020.
[27] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "PressLight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 1290- -1298.
[28] I. Arel, C. Liu, T. Urbanik, and A. G. Kohls, "Reinforcement learningbased multi-agent system for network traffic signal control," IET Intelligent Transport Systems, vol. 4, no. 2, pp. 128-135, 2010.
[29] T. Nishi, K. Otaki, K. Hayakawa, and T. Yoshimura, "Traffic signal control based on reinforcement learning with graph convolutional neural nets," in Proceedings of the International Conference on Intelligent Transportation Systems, 2018, pp. 877-883.
[30] M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov, and M. Welling, "Modeling relational data with graph convolutional networks," in The Semantic Web. Springer International Publishing, 2018, pp. 593-607.
[31] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "CoLight: Learning network-level cooperation for traffic signal control," in Proceedings of the ACM International Conference on Information and Knowledge Management, 2019, pp. 1913-1922.
[32] S. Zhang, Z. Ding, and S. Cui, "Introducing hypergraph signal processing: Theoretical foundation and practical applications," IEEE Internet of Things Journal, vol. 7, no. 1, pp. 639-660, 2019.
[33] Z. Wu, S. Pan, F. Chen, G. Long, C. Zhang, and P. S. Yu, "A comprehensive survey on graph neural networks," IEEE Transactions on Neural Networks and Learning Systems, vol. 32, no. 1, pp. 4-24, 2021.
[34] Y. Gao, Y. Feng, S. Ji, and R. Ji, "HGNN+: General hypergraph neural networks," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 45, no. 3, pp. 3181-3199, 2023.
[35] D. Arya and M. Worring, "Exploiting relational information in social networks using geometric deep learning on hypergraphs," in Proceedings of the ACM on International Conference on Multimedia Retrieval, 2018, p. 117-125.
[36] H. Wu, Y. Yan, and M. K.-P. Ng, "Hypergraph collaborative network on vertices and hyperedges," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 45, no. 3, pp. 3245-3258, 2023.
[37] P. Li and O. Milenkovic, "Inhomogeneous hypergraph clustering with applications," in Proceedings of the Advances in Neural Information Processing Systems (NIPS), vol. 30, 2017.
[38] J. Wang, Y. Zhang, Y. Wei, Y. Hu, X. Piao, and B. Yin, "Metro passenger flow prediction via dynamic hypergraph convolution networks," IEEE Transactions on Intelligent Transportation Systems, vol. 22, no. 12, pp. 7891-7903, 2021.
[39] S. Zhang, Z. Ding, and S. Cui, "Introducing hypergraph signal processing: Theoretical foundation and practical applications," IEEE Internet of Things Journal, vol. 7, no. 1, pp. 639-660, 2020.
[40] T. Zhang, Y. Liu, Z. Shen, R. Xu, X. Chen, X. Huang, and X. Zheng, "An adaptive federated relevance framework for spatial temporal graph learning," IEEE Transactions on Artificial Intelligence, 2023.
[41] P. Christodoulou, "Soft actor-critic for discrete action settings," ArXiv, vol. abs/1910.07207, 2019. [Online]. Available: https://api. semanticscholar.org/CorpusID:204734462
[42] H. Zhang, S. Feng, C. Liu, Y. Ding, Y. Zhu, Z. Zhou, W. Zhang, Y. Yu, H. Jin, and Z. Li, "CityFlow: A multi-agent reinforcement learning environment for large scale city traffic scenario," in Proceedings of The World Wide Web Conference (WWW), 2019, pp. 3620--3624.
[43] H. Mei, X. Lei, L. Da, B. Shi, and H. Wei, "LibSignal: an open library for traffic signal control," Machine Learning, 2023.

## Bibliographies

![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-13.jpg?height=318&width=245&top_left_y=1560&top_left_x=1085)

Kang Wang received his B.E. degree from the School of Civil Engineering and Architecture at Wuhan University of Technology, China, in 2022. He is currently working toward a master degree from the School of Computer Science and Artificial Intelligence at Wuhan University of Technology, Wuhan, China. His major interests include edge computing, traffic signal control and graph learning.
![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-13.jpg?height=309&width=254&top_left_y=1925&top_left_x=1081)

Zhishu Shen [M'21] received the B.E. degree from the School of Information Engineering at the Wuhan University of Technology, Wuhan, China, in 2009, and the M.E. and Ph.D. degrees in Electrical and Electronic Engineering and Computer Science from Nagoya University, Japan, in 2012 and 2015, respectively. He is currently an Associate Professor in the School of Computer Science and Artificial Intelligence, Wuhan University of Technology. From 2016 to 2021, he was a research engineer of KDDI Research, Inc., Japan. His major interests include network design and optimization, data learning, edge computing and the Internet of Things.
![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-13.jpg?height=320&width=256&top_left_y=2365&top_left_x=1081)

Zhen Lei received his B.E. degree from the School of Civil Engineering and Architecture at Wuhan University of Technology, China, in 2022. He is currently working toward a master degree from the School of Computer Science and Artificial Intelligence at Wuhan University of Technology, Wuhan, China. His major interests include intelligent transportation system and machine learning.
![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-14.jpg?height=318&width=251&top_left_y=204&top_left_x=168)

Xianhui Liu received his PhD from Tongji University in 2014. He is currently an Associate Professor with the College of Electronic and Information Engineering of Tongji University, Shanghai, China. And he is currently the director of CAD Research Center of Tongji University. He is also a member of Artificial Intelligence Committee of Shanghai. His research interests include industrial internet, in-depth learning and fault prediction.

Tiehua Zhang [M'22] received B.S. degree from the
![](https://cdn.mathpix.com/cropped/0a07fe66-dda7-4910-b337-1234e8827f3a-14.jpg?height=281&width=243&top_left_y=587&top_left_x=172)
School of Computer Science and Technology, Jilin University, China, in 2013, M.E. degree from the School of Computing and Information Systems, University of Melbourne, Australia, in 2015, and Ph.D. degree from the School of Software and Electrical Engineering, Swinburne University of Technology, Australia, in 2020. He was a Research Scientist at Ant Group, China from 2021 to 2024, a Postdoctoral Researcher with the School of Computing, Macquarie University from 2020 to 2021. He is currently an Assistant Professor with the School of Computer Science and Technology, Tongji University, China. His research interests encompass collaborative learning/optimization, edge intelligence, graph learning, and the Internet of Things.


[^0]:    Corresponding author: Zhishu Shen and Tiehua Zhang
    Kang Wang, Zhishu Shen and Zhen Lei are with the School of Computer Science and Artificial Intelligence, Wuhan University of Technology, Wuhan, China (e-mail: wangk7733@whut.edu.cn, z_shen@ieee.org, studentlz@whut.edu.cn). Zhishu Shen is also with the Hubei Key Laboratory of Transportation Internet of Things, School of Computer Science and Artificial Intelligence, Wuhan University of Technology, Wuhan, China.
    Xianhui Liu is with the College of Electronics and Information Engineering, Tongji University, Shanghai, China (e-mail: lxh@tongji.edu.cn).
    Tiehua Zhang is with the School of Computer Science and Technology, Tongji University, Shanghai, China (e-mail: tiehuaz@tongji.edu.cn).
    This work was supported in part by the National Natural Science Foundation of China (Grant No. 62472332 and 62372330).

