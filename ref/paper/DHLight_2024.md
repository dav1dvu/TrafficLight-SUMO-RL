# DHLight: Multi-agent Policy-based Directed Hypergraph Learning for Traffic Signal Control 

Zhen Lei ${ }^{\mathrm{a}}$, Zhishu Shen ${ }^{\mathrm{a}, *}$, Kang Wang ${ }^{\mathrm{a}}$, Zhenwei Wang ${ }^{\mathrm{b}}$ and Tiehua Zhang ${ }^{\mathrm{c}, *}$<br>${ }^{\mathrm{a}}$ School of Computer Science and Artificial Intelligence, Wuhan University of Technology, China<br>${ }^{\mathrm{b}}$ School of Computer Science, University of Nottingham Ningbo China, China<br>${ }^{\mathrm{c}}$ School of Computer Science and Technology, Tongji University, China


#### Abstract

Recent advancements in Deep Reinforcement Learning (DRL) and Graph Neural Networks (GNNs) have demonstrated notable promise in the realm of intelligent traffic signal control, facilitating the coordination across multiple intersections. However, the traditional methods rely on standard graph structures often fail to capture the intricate higher-order spatio-temporal correlations inherent in real-world traffic dynamics. Standard graphs cannot fully represent the spatial relationships within road networks, which limits the effectiveness of graph-based approaches. In contrast, directed hypergraphs provide more accurate representation of spatial information to model complex directed relationships among multiple nodes. In this paper, we propose DHLight, a novel multi-agent policy-based framework that synergistically integrates directed hypergraph learning module. This framework introduces a novel dynamic directed hypergraph construction mechanism, which captures complex and evolving spatio-temporal relationships among intersections in road networks. By leveraging the directed hypergraph relational structure, DHLight empowers agents to achieve adaptive decision-making in traffic signal control. The effectiveness of DHLight is validated against state-of-the-art baselines through extensive experiments in various network datasets. We release the code to support the reproducibility of this work at https://github.com/LuckyVoasem/TrafficLight-control


## 1 Introduction

Traffic Signal Control Systems (TSCSs) are essential components of contemporary transportation infrastructure, playing a vital role in managing and coordinating the flow of traffic across road networks. Traditional traffic signal control methods rely on presetting light timings based on historical traffic patterns, periodically adjusted to manage vehicle flow through intersections [7]. However, the substantial rise in vehicle numbers has introduced challenges such as a lack of adaptability to dynamic traffic conditions and rudimentary delay coordination among traffic lights within the network. As a result, these systems fail to effectively mitigate traffic congestion throughout the road networks [42, 17].

In recent years, the integration of Artificial Intelligence (AI) and Internet of Things (IoT) technologies has been explored to enhance intelligent traffic light control systems. Leveraging IoT sensor data from nodes across the road networks, coupled with advanced big data

[^0]analytics, these intelligent systems can autonomously adjust the timing of traffic signal phases to reflect real-time traffic conditions. This approach significantly improves the responsiveness and efficiency of traffic management [15], which enhances road network throughput and alleviates the pressure of traffic congestion. Additionally, a line of research [34, 29, 19] focuses on using Deep Reinforcement Learning (DRL) to tackle the complex situation of road networks, aiming to model the traffic environment and achieve intelligent traffic light control. By using reward feedback, DRL progressively learns to make optimal decisions for signal light phase selections within the road networks. Some classic DRL algorithms such as Deep QNetwork (DQN) and Asynchronous Advantage Actor Critic (A3C) have been implemented in the traffic control use case with promising results [3, 21]. However, these methods primarily focus on optimizing individual intersections (single-agent) without considering the interactions between intersections, which may result in local optimal solutions [28]. In contrast, multi-agent reinforcement learning enables multiple traffic lights to collaborate and learn cooperative strategies. For instance, the work in [25] merged the cooperative vehicle infrastructure system into a value-based multi-agent reinforcement learning model and designed a spatial discount reward, facilitating collaborative strategy optimization among traffic lights. Nonetheless, due to the complexities of the large action space dimensions, achieving the maximum reward value is still challenging.
On the other hand, recent advancements in Graph Neural Networks (GNNs) have improved the representation embeddings of traffic signal control nodes by utilizing the inherent topological structure of the road network [18]. Inspired by the idea of incorporating the reward feedback mechanism into the learning process, some recent studies have employed spatio-temporal graph neural network methods combined with multi-agent reinforcement learning to reduce vehicle travel time and alleviate congestion in the road network, yielding promising results [16, 31, 41]. However, these approaches do not comprehensively account for the impact of spatio-temporal traffic flow between adjacent intersections. Meanwhile, compressing complex relationships into pairwise relationships loses high-order spatial-temporal information, posing challenges in handling realworld dynamic road network situations. To address this issue, hypergraph learning offers a promising approach to capture the complex spatio-temporal relationships among neighboring intersections [1]. In contrast to the standard graph in pairwise style, hypergraphs utilize hyperedges to connect more than two nodes to form hyperedges, by which provides distinct benefits in modeling complex relation-
ships among multiple nodes and enable comprehensive higher-order network analysis [14, 4]. However, hypergraphs may overlook the directed nature of spatio-temporal relationships, which limits their effectiveness in accurately capturing dynamic interactions in realworld scenarios like TSCSs.

To this end, we propose a novel multi-agent policy-based directed hypergraph learning DHLight for mining high-order hidden correlations among traffic lights in the road network. Compared to the traditional undirected hypergraphs, directed hypergraphs are superior in modeling the directionality of traffic flow and have a distinct advantage in representing complex directed relationships among multiple nodes exist in TSCSs. Moreover, we utilize the Multi-agent Proximal Policy Optimization (MA-PPOs [20]), which employs a simple yet effective clipping mechanism that restricts the magnitude of policy updates, preventing significant policy changes during the learning process. In large-scale complex environments, MA-PPO is an effective solution among DRL algorithms [12]. The main contributions of this paper are as below:

- Framework: We propose a multi-agent policy-based directed hypergraph learning framework. In this framework, agents are deployed at each intersection to coordinate traffic flow conditions between multiple intersections. Interaction between agents is realized by dynamically constructing directed hypergraphs. Empowered by with MA-PPO, signal light decision optimization between multiple intersections strikes a balance between network-level and single-intersection-level.
- Directed hypergraph learning: The directed hypergraph module is introduced to extract the directed spatial attributes of the road network according to the driving direction of traffic flow. Spatialtemporal correlations among multiple node groups are captured through hyperedges generated by a couple of dynamical headset and tailset, which contribute to updating node embeddings via the multi-head attention mechanism.
- Experiments: We conduct rigorous experiments based on two real-world road network datasets and two synthetic network datasets. The obtained results validate the effectiveness of our proposal against several state-of-the-art methods in terms of average travel time.

The rest of this paper is organized as follows: Section 2 summarizes the related work. Section 3 formulates the traffic signal control as a multi-agent reinforcement learning problem, following by the description of our proposed multi-agent policy-based directed hypergraph learning framework in Section 4. Section 5 evaluates the performance of our proposed DHLight. Finally, the paper is concluded with future work in Section 6.

## 2 Related Work

### 2.1 Reinforcement Learning for TSCSs

Traditional TSC methods use deterministic offline strategies such as phase switching with predefined rules [11, 10, 23]. In contrast, reinforcement learning methods seek to adjust the signal light switching strategy adaptively based on the real-time situation at the intersection [17]. Although these DRL methods can develop effective optimization strategies for individual intersections, the in-depth collaborative interaction between intersections remains inadequately explored. Therefore, when considering the overall road network, it may become trapped in local optimal situations. To mitigate this issue, max-pressure control [2, 30, 5], independent Advantage ActorCritic (A2C) [6], policy gradient method [32], MixLight [33], and GPLight [13] are employed with multi-agent DRL schema, leading to a collaboration of various intersections for the global traffic optimization. However, the aforementioned studies primarily focus on extracting information from the first-order neighbors of each intersection, which overlooks the potential essential high-order information across different intersections.

### 2.2 Integration of Reinforcement Learning and Graph Learning

Due to the inherent topological properties of road networks, our proposed framework is closely related to the recent advances of GNNbased studies [31, 16, 35, 40, 27, 24]. Therein, Colight [31] utilizes Graph Attention Networks (GAT) combined with parameter-sharing to balance the influences among adjacent intersections. Nishi et al. [16] demonstrated a model that uses Graph Convolutional Networks (GCN) to learn representations among multiple adjacent nodes. GP-Light [13] aggregates neighborhood features from distant intersections using GCN and a grouping model. eMARLIN+ [27] achieves the sharing of embedded information among adjacent intersections through an encoder-decoder structure. Wang et al. [24] proposed a spatio-temporal hypergraph-based multi-agent reinforcement learning framework, which integrates hypergraph learning [38] into the multi-agent soft actor-critic algorithm to optimize traffic signal control. Although these methods utilize the message-passing strategy in graph learning to absorb the representation information of adjacent nodes, the traffic flow direction on the graph are not incorporated. Comparatively, we present a directed hypergraph-based framework to enhance high-order correlation extraction among multiple nodes in the road networks.

## 3 Problem Formulation

In this paper, we assume a road traffic scenario featuring three vehicle lanes and four directions of movement: East (E), South (S), West (W), and North (N). A traffic light is deployed at each intersection to regulate traffic flow by managing three types of movements: Drive Through (T), Turn Left (L), and Turn Right (R), achieved through a sequence of different phases. A phase consists of a set of vehicular movement signals that do not conflict with one another. Figure 1 illustrates a road intersection with four distinct phases: Phase 1 (ET and WT), Phase 2 (EL and WL), Phase 3 (ST and NT), and Phase 4 (NL and SL). Vehicles making a right turn at this intersection can proceed during any of these four phases. An agent is employed to manage the phase changes at each intersection. At any given time $t$, the agent assesses the current intersection conditions and chooses one of the four available phases.

This paper frames the control of traffic signal lights as a multiagent reinforcement learning problem, which deploys an intelligent agent at each intersection to manage the switching of signal light phases. To model the relationship between the traffic state and control action, it is reasonable to simplify the traffic signal control as the Markov decision process, and the effectiveness is supported by numerous empirical studies[29]. The problem is characterized by the following components:

State space $\mathcal{S}$ and Observation space $\mathcal{O}$ : At time $t$, each agent $i$ can only access a local observation $o_{i}^{t}$ from local system state $s_{i}^{t}$. $o_{i}^{t}$ consists of agent information, its current phase represented by a one-hot vector, the number of vehicles on each lane connected with the intersection.

Action $\mathcal{A}$ : We assume each intersection contains assumed four signal phases. At each time $t$, each agent $i$ chooses one of the four traffic signal phases as its action $a_{i}^{t}$. The decisions made by the traffic signal at an intersection can impact the traffic flow in the surrounding area, which subsequently affects the observations of the agent.

Reward $\mathcal{R}$ and Policy $\pi$ : After agent $i$ select the action, it obtains a reward $r_{i}^{t}$ by reward function $\mathcal{S} \times \mathcal{A}_{1} \times \cdots \times \mathcal{A}_{N} \rightarrow \mathcal{R}$. We define the immediate reward for agent $i$ as:

$$
r_{i}^{t}=-\sum_{l} u_{i, l}^{t}
$$

where $u_{i, l}^{t}$ is the queue length on the approaching lane $l$ at time $t$.At each intersection, the waiting time for vehicles is affected by the queue length in the lane. As the queue becomes longer, the waiting time for vehicles increases, leading to an overall increase in travel time. Agent $i$ chooses an action $a$ based on a certain policy $\mathcal{O} \times \mathcal{A} \rightarrow \pi$, with the goal of reducing travel time for all vehicles within the road network.

## 4 Multi-agent Policy-based Directed Hypergraph Learning Framework

In this section, we introduce our proposed framework DHLight for TSCSs. This section first gives an overview of DHLight. Then, a detailed description of the two key modules is presented: directed hypergraph module (including hyperedge construction and directed hyperedge learning) and multi-agent deep reinforcement learning module. The time complexity analysis is provided at the end of this section.

### 4.1 Overview

We propose a novel framework DHLight to extract the directed spatio-temporal attributes of the road networks. As illustrated in Figure 1, the overview of our proposed DHLight is summarized as below:

Firstly, we obtain real-time intersection status from the agents deployed at each intersection as the input to the network, which refers to the number of vehicles in each lane of the intersection and the encoding of the current phase of the traffic lights. Subsequently, we employ an on-policy gradient reinforcement learning method PPO, to continuously optimize decision-making at each intersection, thereby enhancing policy performance, as depicted in the bottom right corner of Figure 1. The PPO composes of an actor network and a critic network. In the actor network, by using the intersection's status, we calculate the probability distribution of each action, then stochastically select an action based on this distribution for execution, thereby enabling the phase transition at the current intersection. Meanwhile, in the critic network, to effectively capture spatio-temporal relationships across different intersections, we utilize the directed hypergraphs to enhance coordination among multiple agents at these intersections. As illustrated in the top right section of Figure 1, we introduce a directed hypergraph module (comprising directed hyperedge construction and directed hyperedge learning), aimed at capturing the complex and directed spatio-temporal relationships among multiple nodes in traffic signal control, thus updating the representation of each node. Finally, the critic network optimizes the actor network process to enhance decision-making efficiency, thereby improving the overall policy performance of TSCSs. Moreover, when dealing with large-scale road networks, a partitioning approach can be adopted to divide them into multiple sub-networks, with each subnetwork being controlled by DHLight respectively.

### 4.2 Directed Hypergraph Construction

We assume that the spatial-temporal hypergraph at time $t$ is represented as $\mathcal{G}^{t}=\left\{\mathcal{V}^{t}, \mathcal{E}^{t}\right\}$. To account for the temporal relationships among nodes, we incorporate the features of nodes from the previous timestamp to capture historical data following the method proposed in [37]. Consequently, the node set $\mathcal{V}^{t}$ includes nodes from the two consecutive timestamps, defined as $\mathcal{V}^{t}=\left\{V^{t}, V^{t-1}\right\}$. The feature matrices for these timestamps are denoted as $X^{t}$ and $X^{t-1}$, respectively.

A hyperedge encompasses a specific group of nodes that share common attributes or implicit data relationships, representing local group dynamics among the nodes. To facilitate the creation of hyperedges, we introduce two types of nodes: master nodes and candidate nodes. A master node $\dot{v} \in \mathcal{V}$ serves as a reference point when forming the hyperedge $e(\dot{v}) \in \mathcal{E}$, which is formed in conjunction with a collection of candidate nodes $S(\dot{v})=\{\hat{v}\}$. We propose a dynamic learning framework that generates two categories of hyperedges: the spatial hyperedges, which capture heterogeneity by encoding relationships among different channels at a single timestamp, and the temporal hyperedges, which examine interactivity by modeling the ongoing interactions of channels across consecutive timestamps.

Due to the complex spatio-temporal nature of traffic flow, intersections exhibit intricate spatio-temporal correlations. Unlike edges in standard graphs that only describe relationships between two nodes, directed hyperedges in directed hypergraphs can capture the complex spatio-temporal correlations between two sets of nodes, i.e., head node set and tail node set [14].

Inspired by the methodology proposed in [9] designed for hypergraph construction, we adopt the dynamic construction of directed hypergraphs to capture the spatio-temporal correlations between multiple sets of intersections by:

$$
h_{i}^{t}=\sigma\left(o_{i}^{t} W_{e}+b_{e}\right)
$$

where $o_{i}^{t} \in \mathbb{R}^{d}$ is the observation of agent $i$ at time $t$, which incorporates the traffic flow state of the intersection and the traffic signal phase. $W_{e} \in \mathbb{R}^{d \times l}$ and $b_{e} \in \mathbb{R}^{l}$ are trainable weight matrix and bias vector. $\sigma(\cdot)$ is the ReLU function. $h_{i}^{t} \in \mathbb{R}^{l}$ represents the traffic information of the $i$-th intersection at time $t . H_{\mathcal{G}}^{t}=\left\{h_{1}^{t}, \ldots, h_{N}^{t}\right\} \in$ $R^{N \times l}$ is the initial node embedding of the entire road network.

Then, we capture the complex spatio-temporal correlations between nodes in the road network by dynamically constructing spatial hyperedges and temporal hyperedges. The spatial hyperedge $e_{\text {spa }}\left(\dot{v}_{i}^{t}\right) \in \mathcal{E}^{t}$ can be generated based on the reconstruction of the master node $\dot{v}_{i}^{t} \in V^{t}$ and the spatial candidate node set $\tilde{S}^{\text {spa }}\left(\dot{v}_{i}^{t}\right)=$ $\left\{v \mid v \in V^{t}, v \neq \dot{v}_{i}^{t}\right\}$, which is denoted as:

$$
c_{s p a}\left(\dot{v}_{i}^{t}\right)=\left\|H_{\mathcal{G}}^{t}\left(\dot{v}_{i}^{t}\right) \cdot \theta_{s p a}-p_{\dot{v}_{i}^{t}}^{s p a} \cdot H_{\mathcal{G}}^{t}\left(\tilde{S}^{s p a}\left(\dot{v}_{i}^{t}\right)\right)\right\|_{2}
$$

where $c_{\text {spa }}\left(\dot{v}_{i}^{t}\right)$ denotes the spatial reconstruction error. $\|\cdot\|_{2}$ denotes the $l 2$ norm of the vector. $H_{\mathcal{G}}^{t}\left(\dot{v}_{i}^{t}\right)$ and $H_{\mathcal{G}}^{t}\left(\tilde{S}^{\text {spa }}\left(\dot{v}_{i}^{t}\right)\right)$ are node feature matrices of the master node and the spatial candidate node set respectively. $\theta_{\text {spa }}$ is a trainable projection matrix when generating the spatial hyperedge $e_{\text {spa }}\left(\dot{v}_{i}^{t}\right) \in \mathcal{E}^{t} \cdot p_{\dot{v}_{i}^{t}}^{\text {spa }} \in \mathcal{R}^{(N-1)}$ is the trainable reconstruction coefficient vector. $S^{\text {spa }}\left(\dot{v}_{i}^{t}\right)$ is denoted as:

$$
S^{s p a}\left(\dot{v}_{i}^{t}\right)=\left\{v \mid v \in \tilde{S}^{s p a}\left(\dot{v}_{i}^{t}\right), p_{\dot{v}_{i}^{t}}^{s p a}(v)>\zeta\right\}
$$

Based on the trainable vector $p_{\dot{v}_{i}^{t}}^{\text {spa }}$ and threshold $\zeta$, we filter the candidate nodes to construct the tail node set $\mathcal{H}_{T}$ in a more flexible manner. We group master nodes that share the same candidate

![](https://cdn.mathpix.com/cropped/19d7f477-f676-4ac9-99d5-1ba1c9d75bf0-4.jpg?height=1087&width=1734&top_left_y=260&top_left_x=183)
Figure 1: An overview of our proposed framework DHLight.

node set to form the head node set $\mathcal{H}_{H}$. Finally, we form directed hyperedges composed of head and tail node-sets. Similarly, temporal candidate nodes are encircled from $V^{t-1}$ to form the temporal hyperedge. Overall, the loss of hyperedges generation in one timestamp is defined as:

$$
\begin{gathered}
\mathcal{L}_{\text {recon }}=\sum_{i=[1, \ldots, N]} \lambda\left(c_{\text {spa }}\left(\dot{v}_{i}^{t}\right)+c_{\text {tem }}\left(\dot{v}_{i}^{t}\right)\right)+\left(\left\|p_{\dot{v}_{i}^{t}}^{\text {spa }}\right\|_{1}+\left\|p_{\dot{v}_{i}^{t}}^{\text {tem }}\right\|_{1}\right) \\
+\gamma_{2}\left(\left\|p_{\dot{v}_{i}^{t}}^{\text {spa }}\right\|_{2}+\left\|p_{\dot{v}_{i}^{t}}^{\text {tem }}\right\|_{2}\right)
\end{gathered}
$$

where $\|\cdot\|_{1}$ denotes the $l 1$ norm of the vector and $c_{\text {tem }}$ denotes the reconstruction error of temporal hyperedges. $\lambda$ is the weight hyperparameter. $\gamma_{2}$ is the regularizing factor to balance $l 1$ norm and $l 2$ norm. The reconstruction error ensures accurate feature restoration, $l 1$ aids feature selection, and $l 2$ prevents overfitting, enabling the model to capture high-order spatio-temporal correlations in road networks.

### 4.3 Directed Hypergraph Learning

Let $M \in R^{N \times N}$ represents the correlation between all nodes and the master node $\dot{v}_{i}^{t}$ at time $t$, with entries are as below:

$$
M\left(v, e\left(\dot{v}_{i}^{t}\right)\right)=\left\{\begin{array}{cc}
1, & v=\dot{v}_{i}^{t} \\
p_{\dot{v}_{i}^{t}}(v), & v \in \mathcal{H}_{T}\left(\dot{v}_{i}^{t}\right) \\
1 /\left|\mathcal{H}_{H}\left(\dot{v}_{i}^{t}\right)\right|, & v \in \mathcal{H}_{H}\left(\dot{v}_{i}^{t}\right) \\
0, & \text { otherwise }
\end{array}\right.
$$

where $\mathcal{H}_{H}$ and $\mathcal{H}_{T}$ denote the set of head nodes and the set of tail nodes, respectively.

The embedding of hyperedges is aggregated by node features following:

$$
E\left(e\left(\dot{v}_{i}^{t}\right)\right)=\frac{\sum_{v \in \mathcal{V}^{t}} M\left(v, e\left(\dot{v}_{i}^{t}\right)\right) \times H_{\mathcal{G}}^{t}(v)}{\sum_{v \in \mathcal{V}^{t}} M\left(v, e\left(\dot{v}_{i}^{t}\right)\right)}
$$

We calculate multi-head attention between the master node and the two types of hyperedge ( $e_{\text {spa }}\left(\dot{v}_{i}^{t}\right), e_{\text {tem }}\left(\dot{v}_{i}^{t}\right)$ ). The calculation process for the weights of the two types of hyperedge is similar, and thus we obtain spatial hyperedge attention $a t t_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right)$ by:

$$
a t t_{s p a}^{h}\left(\dot{v}_{i}^{t}\right)=\frac{H_{\mathcal{G}}^{t}\left(\dot{v}_{i}^{t}\right) \cdot Q-\text { Lin }^{h} \cdot \Theta_{s p a}^{a t t} \cdot K_{s p a}^{h}\left(\dot{v}_{i}^{t}\right)^{T}}{\sqrt{d}}
$$

where

$$
K_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right)=E\left(e_{\text {spa }}\left(\dot{v}_{i}^{t}\right)\right) \cdot K-\text { Lin }_{\text {spa }}^{h}
$$

Here, for the $h$-th attention head att $^{h}\left(\dot{v}_{i}^{t}\right), Q-$ Lin $^{h} \in \mathcal{R}^{d \times \frac{d}{K}}$ is the linear transformation matrix, and $K-$ Lin $_{\text {spa }}^{h}$ is a trainable matrix with the same dimensions. $K$ is the number of attention heads. $\Theta_{\text {spa }}^{\text {att }} \in \mathcal{R}^{\frac{d}{K} \times \frac{d}{K}}$ is trainable weight matrix. The $h$-th temporal attention $a t t_{\text {tem }}^{h}\left(\dot{v}_{i}^{t}\right)$ is calculated in a similar manner. The weight of the spatial hyperedge $w_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right)$ and the temporal hyperedge $w_{\text {tem }}^{h}\left(\dot{v}_{i}^{t}\right)$ are calculated by softmax normalization to $a t t_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right)$ and $a t t_{\text {tem }}^{h}\left(\dot{v}_{i}^{t}\right)$.

$$
\begin{array}{r}
Q_{V^{t}}\left(\dot{v}_{i}^{t}\right)=\|_{k=1}^{K}\left(w_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right) \times K_{\text {spa }}^{h}\left(\dot{v}_{i}^{t}\right)\right. \\
\left.+w_{\text {tem }}^{h}\left(\dot{v}_{i}^{t}\right) \times K_{\text {tem }}^{h}\left(\dot{v}_{i}^{t}\right)\right)
\end{array}
$$

where || is the concatenation operator. We average the the node embedding of all nodes $Q_{V^{t}}$ to generate the graph representation of $\mathcal{G}^{t}$, which is represented as $Q_{\mathcal{G}^{t}}$.

### 4.4 Multi-agent Deep Reinforcement Learning

PPO-Clip [20] modifies the surrogate objective by clipping the probability ratio, to penalize changes to the policy that move the value of $r_{t}(\theta)$ away from 1. $r_{t}(\theta)$ is defined as:

$$
r_{t}(\theta)=\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)}
$$

The policy loss function is obtained by:

$$
L_{\pi}^{c l i p}(\theta)=\hat{\mathbb{E}}_{t}\left[\min \left(r_{t}(\theta) \hat{A}_{t}, \operatorname{clip}\left(r_{t}(\theta), 1-\epsilon, 1+\epsilon\right) \hat{A}_{t}\right)\right]
$$

where $\epsilon$ is a hyperparameter indicating the range for clipping. $\hat{A}_{t}$ is an estimator of the advantage function at time $t$ :

$$
\hat{A}_{t}=\delta_{t}+\left(\gamma \lambda_{G A E}\right) \delta_{t+1}+\cdots+\left(\gamma \lambda_{G A E}\right)^{T-t+1} \delta_{T-1}
$$

where the discount rate $\gamma$ is used to balance short-term and long-term rewards. $\lambda_{G A E}$ is the smoothing coefficient. The temporal difference error is calculated by:

$$
\delta_{t}=r_{t}+\gamma V\left(s_{t+1}\right)-V\left(s_{t}\right)
$$

To realize the procedure in an end-to-end fashion, we design the loss function used in the training process as:

$$
\mathcal{L}_{H G}=\beta \mathcal{L}_{\text {recon }}+(1-\beta) M S E\left(M L P\left(Q_{\mathcal{G}^{t}}\right), y^{t}\right)
$$

where MSE is the mean squared error function. $\beta$ is a weight hyperparameter to balance the impact of reconstruction loss and Q-value loss. $y^{t}$ is the target Q-value.

### 4.5 Time Complexity Analysis

The observation embedding layer is involved with time complexity $O\left(N d^{2}\right)$, where $N$ is the number of nodes, $d$ is the feature dimension. For the actor network, the time complexity is $O\left(N d^{2}\right)$. In critic network, the time complexity of directed hypergraph construction is $O\left(N d^{2}+N^{2} d\right)$. The time complexity of directed hypergraph learning is $O\left(N d+N N+N d^{2}+N^{2} d\right) \approx O\left(N d^{2}+N^{2} d\right)$. The time complexity of graph readout is $O\left(N d^{2}\right)$. Hence, the overall time complexity is $O\left(6 N d^{2}+2 N^{2} d+N d+N N\right) \approx O\left(N d^{2}+N^{2} d\right)$.

## 5 Experiments

### 5.1 Experimental Setup

We establish a simulation testbed based on CityFlow [36], which is an open-source traffic simulator that supports large-scale traffic signal control. After feeding the given traffic datasets into the simulator, vehicles navigate towards their destinations according to the defined environmental parameters. This simulator assesses the road conditions based on the specified traffic signal control strategy and models the actions of each vehicle, offering the details of the traffic evolution within the road network. The main parameter configurations for our proposal are presented in Table 1.

![](https://cdn.mathpix.com/cropped/19d7f477-f676-4ac9-99d5-1ba1c9d75bf0-5.jpg?height=1076&width=619&top_left_y=244&top_left_x=1176)
Figure 2: Road networks for real-world datasets.

### 5.2 Dataset

We introduce four datasets (Table 2) to evaluate the effectiveness of our proposed method: two synthetic datasets, $D_{4 \times 4}$ and $D_{6 \times 6}$, along with two real-world datasets, $D_{\text {Hangzhou }}$ and $D_{\text {Jinan }}$. The specifics of these datasets are outlined below.

- Synthetic Datasets: We examine two synthetic traffic datasets of varying scales. For the $D_{4 \times 4}$ dataset, the simulator generated a total of 1,473 traffic flow data records following the Gaussian distribution. All vehicles entered and exited the network from the edge roads on the periphery. The turning ratios of the vehicles were 10\% for left turns, 60\% for going straight, and 30\% for right turns. In the $D_{6 \times 6}$ dataset, vehicles arrived uniformly, with a flow of 300 vehicles per lane per hour in the west-east direction and 90 vehicles per lane per hour in the south-north direction.
- Real-world Datasets: Two real-world datasets $D_{\text {Hangzhou }}$ and $D_{\text {Jinan }}$ [31] are adopted in the experiment. Specifically, the road layout in $D_{\text {Hangzhou }}$ consists of a $4 \times 4$ grid located in Gudang Sub-district. In a similar manner, $D_{\text {Jinan }}$ features a 3 × 4 grid in Dongfeng Sub-district of Jinan. Both datasets provide information regarding the road network configurations and the associated traffic flow details. The distribution of intersections within these two datasets is illustrated in Figure 2.

### 5.3 Baselines

We use twelve methods as baselines to validate the effectiveness of our proposed DHLight. The baselines encompass traditional transportation methods, reinforcement learning techniques, and those that

Table 1: Main parameter settings.
| Parameter | Value |
| :--- | :--- |
| Batch size | 50 |
| Episodes | 100 |
| Learning rate | 0.0003 (actor \& critic) |
| Replay memory (Thres ${ }_{\text {size }}$ ) | 1000 |
| Optimizer | Adam |
| Head number (K) | 1 |
| Discount rate $(\gamma)$ | 0.91 |
| Smoothing coefficient $\left(\lambda_{G A E}\right)$ | 0.86 |
| Reconstruction error ( $\lambda$ ) | 0.001 |
| Regularizing factor $\left(\gamma_{2}\right)$ | 0.2 |
| Clipping parameter ( $\epsilon$ ) | 0.3 |


Table 2: Traffic flow details of different traffic datasets.
| Dataset | Intersections | Total Vehicle Flow | Type |
| :--- | :--- | :--- | :--- |
| $D_{\text {Hangzhou }}$ | 16 | 6984 | Real-world |
| $D_{\text {Jinan }}$ | 12 | 6295 | Real-world |
| $D_{4 \times 4}$ | 16 | 1473 | Synthetic |
| $D_{6 \times 6}$ | 36 | 3000 | Synthetic |


integrate graph learning. To ensure a fair comparison, we utilize the optimal parameters configurations for various datasets as specified in the original open source codes of the baseline methods. The details of the baseline methods are as below:

- Fixed-time [11]: Assigning a constant cycle length with a predetermined green ratio distribution across all phases.
- MaxPressure [23]: Controlling traffic signals by alleviating congestion on the upstream and downstream queue length with the max pressure.
- GCN [16]: Using graph convolution neural network to extract traffic features among multiple intersections.
- PressLight [30]: Integrating pressure into the state and reward design of the reinforcement learning model to solve the multiintersection signal control problems.
- CoLight [31]: Using a graph attention network to enhance coordination and decision-making of multi-intersection traffic signal control.
- MPLight [5]: A decentralized network level traffic signal control RL algorithm with parameter sharing which enables large scale application based on Presslight.
- Attn-CommNet [8]: A reinforcement learning method that incorporates a local attention mechanism, leveraging local selection and attention between hidden layers to enhance cooperation among agents.
- GPLight [13]: A multi-agent reinforcement learning method that maintains a balance between accuracy and complexity in largescale traffic signal control systems by clustering agents that share a high degree of similarity.
- SO2 [39]: An offline-to-online reinforcement learning method that improves Q-value estimation by perturbing the target action and boosting the frequency of Q-value updates.
- EMC [26]: A multi-agent coordination method that models each intersection as an autonomous agent, using a cost function to optimize traffic signal decisions and minimize vehicle travel time through decentralized message passing.
- CrossLight [22]: It combines offline meta-training with online adaptation to facilitate the transfer of traffic signal control strategies between different cities.
- MixLight [33]: A multi-agent reinforcement learning approach that employs an executor-guide dual network to facilitate bilateral cooperation in multi-intersection TSCSs.

Table 3: The ATT performance of different methods.
| Method [Source] | Average travel time (secs) |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | $D_{\text {Hangzhou }}$ | $D_{\text {Jinan }}$ | $D_{4 \times 4}$ | $D_{6 \times 6}$ |
| Fixed-time | 718.29 | 814.11 | 213.04 | 334.68 |
| MaxPressure | 407.17 | 343.90 | 159.56 | 195.49 |
| GCN [ITSC18'] | 709.70 | 596.67 | - | 272.14 |
| PressLight [KDD19'] | 416.73 | 311.39 | 232.04 | 256.89 |
| CoLight [CIKM19'] | 302.37 | 309.93 | 141.79 | 173.88 |
| MPLight [AAAI20'] | 319.71 | 304.93 | 177.01 | 238.27 |
| Attn-CommNet [ICTAI21'] | 384.00 | 334.30 | - | 209.30 |
| GPLight [IJCAI23'] | 301.45 | 307.52 | - | - |
| SO2 [AAAI24'] | 333.29 | 281.02 | 135.08 | - |
| EMC [TITS24'] | 362.10 | 304.10 | - | - |
| CrossLight [KDD24'] | 329.98 | 279.52 | 128.73 | - |
| MixLight [TII24'] | 317.90 | 303.04 | - | 227.99 |
| DHLight (Ours) | 292.56 | 277.94 | 123.51 | 166.10 |


- indicates results are inapplicable to certain dataset.


### 5.4 Performance Evaluation

In the field of traffic signal control, Average Travel Time (ATT) is commonly used as a metric to evaluate the performance of TSCSs. ATT is defined as the average time all vehicles spend traveling between entering and exiting a designated area. This value is influenced by factors such as red and yellow traffic signals, as well as traffic congestion. A lower ATT indicates better performance of the TSCSs.

Table 3 summarizes the performance of our proposed DHLight against baselines in four datasets. The results demonstrate that DHLight outperforms the baselines in minimizing ATT: Traditional control methods (Fixed-time and MaxPressure) rely on predetermined strategies to regulate traffic signals, which results in unsatisfactory performance in terms of ATT. In contrast, GCN and Colight utilize GNNs to enable interactions between multiple intersections to improve overall efficiency. However, in real-world datasets, the dynamic changes in traffic flow create higher-order correlations between intersections that traditional graphs cannot fully capture. PressLight and MPLight incorporate the concept of MaxPressure at each intersection but do not account for the dynamic changes in traffic flow that introduce complex spatio-temporal attributes to the entire road network. The Attn-CommNet model incorporates a local attention mechanism to improve cooperation among agents by facilitating local selection and attention between hidden layers. However, this approach may fall short in capturing global information in complex scenarios, limiting the effectiveness of agent collaboration and ultimately affecting the model's performance. GPlight is effective in balancing accuracy and complexity through agent clustering, but it struggles to capture intricate interactions among agents in diverse traffic scenarios. SO2 enhances Q-value estimation by perturbing the target action and increasing the frequency of Q-value updates; however, the performance of this method is constrained by its inability to fully address the inherited estimation bias and inaccurate Q-value ranking resulting from offline pretraining while applying to TSCSs. EMC models each intersection as an autonomous agent, using a cost function to optimize traffic signal decisions and minimize vehicle travel time through decentralized message passing; however, it is limited in capturing complex higher-order spatio-temporal relationships, failing to fully leverage the intricate interactions among traffic flows. CrossLight facilitates the transfer of traffic signal control strategies between cities through offline meta-training and online adaptation; however, it inadequately models the spatio-temporal traffic differences across cities, which restricts its transferability. Similarly, while MixLight employs an executor-guide dual network to promote bilateral cooperation in multi-agent systems, it fails to sufficiently capture global spatio-temporal dependencies, potentially hindering its performance in large-scale traffic networks.

![](https://cdn.mathpix.com/cropped/19d7f477-f676-4ac9-99d5-1ba1c9d75bf0-7.jpg?height=407&width=1695&top_left_y=240&top_left_x=174)
Figure 3: Ablation results on different datasets.

![](https://cdn.mathpix.com/cropped/19d7f477-f676-4ac9-99d5-1ba1c9d75bf0-7.jpg?height=397&width=1688&top_left_y=754&top_left_x=171)
Figure 4: Impact of hypergraph loss coefficient $\beta$ and threshold $\zeta$ on real-world datasets ( $D_{\text {Hangzhou }}$ and $D_{\text {Jinan }}$ ).

In contrast, our proposed DHLight effectively addresses the issues present in baseline methods by dynamically constructing directed hyperedges. By forming directed hyperedges that connect multiple intersections rather than being limited to actual geographical connections, DHLight is able to capture and represent the complex directed spatio-temporal attributes inherent in TSCSs. This innovative approach enables a more comprehensive understanding of the interdependencies among various traffic nodes, allowing for deeper insights into how changes in one area can affect others. By elucidating these relationships, DHLight enhances decision-making processes and improves adaptability within dynamic traffic environments. This capability is crucial for effectively responding to real-time traffic conditions, ultimately leading to more efficient traffic management and optimized flow.

### 5.5 Ablation Study

Figure 3 plots the results of ablation study for our proposed DH-Light. "w/o DHG module" replaces the directed hypergraph module with a traditional pairwise GAT to capture correlations between intersections.The results demonstrate that DHLight achieves satisfactory ATT performance more rapidly and smoothly compared to the traditional graph learning approach ("w/o DHG module"). This result can be attributed to the capability of directed hypergraphs to simultaneously represent relationships involving multiple intersections, which is particularly valuable in traffic networks where interactions often involve more than two intersections. By utilizing directed edges that connect multiple nodes, DHLight can model complex traffic patterns more accurately, capturing the nuances of traffic flow between various intersections. The findings demonstrate the exceptional capability of directed hypergraphs in capturing correlations among multiple intersections.

Similarly, "w/o PPO module" replaces the MA-PPO-based method with the ones with the Multi-Agent Soft Actor-Critic (MA-SAC). From Figure 3, it is clear that DHLight achieves lower and more stable ATT during the first half of the experiments, ultimately yielding comparable results by the end. The underlying reason for this phenomenon is that the MA-PPO method provides more stable policy updates during the initial training phase, leading to the development of higher-quality initial policies. This stability allows the model to quickly and effectively capture the dynamic characteristics of the traffic network, facilitating a more responsive adaptation to changing conditions. In contrast, while the MA-SAC method boasts stronger exploration capabilities, its lower quality of initial policy adversely impacts ATT performance in the early stages of training. The exploratory nature of MA-SAC can lead to suboptimal decisionmaking as it navigates uncharted areas of the policy space, hindering early performance compared to the more stable and effective approach of MA-PPO. Overall, the advantages of the MA-PPO algorithm lies in its ability to formulate an effective initial policy, which is crucial for efficiently addressing complex traffic dynamics.

### 5.6 Sensitivity Analysis

Figure 4 investigates the impact of the hyperparameter $\beta$ and $\zeta$ in Equation 15 and Equation 4, respectively. $\beta$ is the weight coefficient assigned to the hyperedge construction losses within the model. This coefficient plays a pivotal role in balancing the contributions of different loss components during the training process, thereby influencing the overall effectiveness of hyperedge formation. The findings reveal that the optimal value of $\beta$ for both $D_{\text {Hangzhou }}$ and $D_{\text {Jinan }}$ is identified as 0.3. As $\beta$ increases, the proportion of loss associated with the dynamic construction of directed hypergraphs also escalates. This indicates that $\beta$ is crucial in balancing the trade-off between the complexity of hypergraph construction and the overall performance of the model.

Meanwhile, the threshold $\zeta$ serves as a key parameter in the dynamic construction of the hypergraph, determining which candidate nodes will be included in the hyperedges. The candidate nodes whose correlation with the master node exceeds the threshold $\zeta$ will be in-
corporated into the hyperedges. An increase in threshold $\zeta$ leads to a decrease in the number of candidate nodes incorporated into the hyperedges. The results show that the optimal value of $\zeta$ is 0.3 for $D_{\text {Hangzhou }}$ and 0.0 for $D_{\text {Jinan }}$. This reduction adversely affects the ability to effectively capture the spatiotemporal correlations between intersections, ultimately degrading the performance of ATT. Similar trends are recorded when testing on two synthetic datasets $D_{4 \times 4}$ and $D_{6 \times 6}$ (We omit the details due to space limitation).

## 6 Conclusion

In this paper, we propose a multi-agent policy-based framework DH-Light that incorporates a directed hypergraph module to capture the correlation in road traffic by dynamically constructing spatiotemporal hyperedges. This innovative approach allows for a deep comprehension of the directed spatio-temporal relationships between multiple intersections and their traffic signals, enabling the obtained model to adapt to varying traffic conditions in real time. Extensive experimental results demonstrate the superiority of DHLight against the baselines in traffic signal control. Our future work is to enhance the robustness of our method by studying the data cleaning schemes to mitigate the impact of missing or noisy existing in the collected data.

## Acknowledgements

This work was supported in part by the National Natural Science Foundation of China (Grant No. 62472332) and the Natural Science Foundation of Shanghai (No.25ZR1402511).

## References

[1] A. Antelmi, G. Cordasco, M. Polato, V. Scarano, C. Spagnuolo, and D. Yang. A survey on hypergraph representation learning. ACM Computing Surveys, 56(1), 2023.
[2] A. Boukerche, D. Zhong, and P. Sun. A novel reinforcement learningbased cooperative traffic signal system through max-pressure control. IEEE Transactions on Vehicular Technology, 71(2):1187-1198, 2021.
[3] S. Bouktif, A. Cheniki, A. Ouni, and H. El-Sayed. Deep reinforcement learning for traffic signal control with consistent state and reward design approach. Knowledge-Based Systems, 267:110440, 2023.
[4] S. Cao, L. Wu, R. Zhang, Y. Chen, J. Li, and Q. Liu. A spatialtemporal gated hypergraph convolution network for traffic prediction. IEEE Transactions on Vehicular Technology, 73(7):9546-9559, 2024.
[5] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. Proceedings of the AAAI Conference on Artificial Intelligence, 34:3414-3421, 2020.
[6] T. Chu, J. Wang, L. Codecà, and Z. Li. Multi-agent deep reinforcement learning for large-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems, 21(3):1086-1095, 2019.
[7] L. F. P. De Oliveira, L. T. Manera, and P. D. G. Da Luz. Development of a smart traffic light control system with real-time monitoring. IEEE Internet of Things Journal, 8(5):3384-3393, 2020.
[8] J. Gao, X. Shi, and J. J. Yu. Attn-CommNet: Coordinated traffic lights control on large-scale network level. In Proceedings of the IEEE International Conference on Tools with Artificial Intelligence (ICTAI), pages 289-293, 2021.
[9] Y. Gao, Y. Feng, S. Ji, and R. Ji. HGNN+: General hypergraph neural networks. IEEE Transactions on Pattern Analysis and Machine Intelligence, 45(3):3181-3199, 2023.
[10] A. Haydari and Y. Yılmaz. Deep reinforcement learning for intelligent transportation systems: A survey. IEEE Transactions on Intelligent Transportation Systems, 23(1):11-32, 2020.
[11] P. Koonce, L. A. Rodegerdts, K. Lee, S. Quayle, S. Beaird, C. Braud, J. A. Bonneson, P. J. Tarnoff, and T. Urbanik. Traffic signal timing manual. In Federal Highway Administration, 2008.
[12] G. H. Lee, H. Park, J. W. Jang, J. Han, and J. K. Choi. PPO-based autonomous transmission period control system in IoT edge computing. IEEE Internet of Things Journal, 10(24):21705-21720, 2023.
[13] Y. Liu, G. Luo, Q. Yuan, J. Li, L. Jin, B. Chen, and R. Pan. GPLight: Grouped multi-agent reinforcement learning for large-scale traffic signal control. In Proceedings of the International Joint Conference on Artificial Intelligence, pages 199-207, 2023.
[14] X. Luo, J. Peng, and J. Liang. Directed hypergraph attention network for traffic forecasting. IET Intelligent Transport Systems, 16:85-98, 2021.
[15] F. Mao, Z. Li, and L. Li. A comparison of deep reinforcement learning models for isolated traffic signal control. IEEE Intelligent Transportation Systems Magazine, 15(1):160-180, 2022.
[16] T. Nishi, K. Otaki, K. Hayakawa, and T. Yoshimura. Traffic signal control based on reinforcement learning with graph convolutional neural nets. In Proceedings of the International Conference on Intelligent Transportation Systems, pages 877-883, 2018.
[17] M. Noaeen, A. Naik, L. Goodman, J. Crebo, T. Abrar, Z. S. H. Abad, A. L. Bazzan, and B. Far. Reinforcement learning in urban network traffic signal control: A systematic literature review. Expert Systems with Applications, 199:116830, 2022.
[18] S. Rahmani, A. Baghbani, N. Bouguila, and Z. Patterson. Graph neural networks for intelligent transportation systems: A survey. IEEE Transactions on Intelligent Transportation Systems, 24(8):8846-8885, 2023.
[19] S. G. Rizzo, G. Vantini, and S. Chawla. Time critic policy gradient methods for traffic signal control in complex and congested scenarios. In Proceedings of the ACM SIGKDD International Conference, pages 1654-1664, 2019.
[20] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy optimization algorithms. ArXiv, abs/1707.06347, 2017.
[21] H. Su, Y. D. Zhong, J. Y. Chow, B. Dey, and L. Jin. EMVLight: A multi-agent reinforcement learning framework for an emergency vehicle decentralized routing and traffic signal control system. Transportation Research Part C: Emerging Technologies, 146:103955, 2023.
[22] Q. Sun, R. Zha, L. Zhang, J. Zhou, Y. Mei, Z. Li, and H. Xiong. CrossLight: Offline-to-online reinforcement learning for cross-city traffic signal control. In Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pages 2765-2774, 2024.
[23] P. Varaiya. The Max-Pressure Controller for Arbitrary Networks of Signalized Intersections, volume 2, pages 27-66. Springer, 2013.
[24] K. Wang, Z. Shen, Z. Lei, X. Liu, and T. Zhang. Towards multiagent reinforcement learning based traffic signal control through spatiotemporal hypergraphs. IEEE Transactions on Mobile Computing, 2025.
[25] T. Wang, J. Cao, and A. Hussain. Adaptive traffic signal control for large-scale scenario with cooperative group-based multi-agent reinforcement learning. Transportation research part C: emerging technologies, 125:103046, 2021.
[26] W. Wang, H. Zhang, T. Qiao, J. Ma, J. Jin, Z. Li, W. Wu, and Y. Jiang. Real-time network-level traffic signal control: An explicit multiagent coordination method. IEEE Transactions on Intelligent Transportation Systems, 25(12):19688-19698, 2024.
[27] X. Wang, A. Taitler, I. Smirnov, S. Sanner, and B. Abdulhai. Emarlin+: Overcoming partial-observability caused by sensor limitations and short detection ranges in traffic signal control. In Proceedings of the IEEE International Conference on Intelligent Transportation Systems, pages 2337-2342. IEEE, 2023.
[28] Y. Wang, T. Xu, X. Niu, C. Tan, and H. Xiong. STMARL: A spatiotemporal multi-agent reinforcement learning approach for cooperative traffic light control. IEEE Transactions on Mobile Computing, 21(6): 2228-2242, 2020.
[29] H. Wei, G. Zheng, H. Yao, and Z. Li. IntelliLight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, page 2496-2505, 2018.
[30] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li. PressLight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, page 1290-1298, 2019.
[31] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li. CoLight: Learning network-level cooperation for traffic signal control. In Proceedings of the ACM International Conference on Information and Knowledge Management, pages 1913-1922, 2019.
[32] T. Wu, P. Zhou, K. Liu, Y. Yuan, and D. O. Wu. Multi-agent deep reinforcement learning for urban traffic light control in vehicular networks. IEEE Transactions on Vehicular Technology, 69(8):8243-8256, 2020.
[33] M. Yang, Y. Wang, Y. Yu, M. Zhou, and L. H. U. MixLight: Mixedagent cooperative reinforcement learning for traffic light control. IEEE Transactions on Industrial Informatics, 20(2):2653-2661, 2024.
[34] K.-L. A. Yau, J. Qadir, H. L. Khoo, M. H. Ling, and P. Komisarczuk. A survey on reinforcement learning models and algorithms for traffic

signal control. ACM Computing Surveys, 50(3):1-38, 2017.
[35] J. Yoon, K. Ahn, J. Park, and H. Yeo. Transferable traffic signal control: Reinforcement learning with graph centric state representation. Transportation Research Part C: Emerging Technologies, 130:103321, 2021.
[36] H. Zhang, S. Feng, C. Liu, Y. Ding, Y. Zhu, Z. Zhou, W. Zhang, Y. Yu, H. Jin, and Z. Li. CityFlow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In Proceedings of The World Wide Web Conference, pages 3620-3624, 2019.
[37] T. Zhang, Y. Liu, Z. Shen, R. Xu, X. Chen, X. Huang, and X. Zheng. An adaptive federated relevance framework for spatial temporal graph learning. IEEE Transactions on Artificial Intelligence, 5(5):2227-2240, 2024.
[38] T. Zhang, Y. Liu, Z. Shen, X. Ma, P. Qi, Z. Ding, and J. Jin. Learning from heterogeneity: A dynamic learning framework for hypergraphs. IEEE Transactions on Artificial Intelligence, 6(6):1513-1528, 2025. doi: 10.1109/TAI.2024.3524984.
[39] Y. Zhang, J. Liu, C. Li, Y. Niu, Y. Yang, Y. Liu, and W. Ouyang. A perspective of Q-value estimation on offline-to-online reinforcement learning. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pages 16908-16916, 2024.
[40] Y. Zhang, Z. Yu, J. Zhang, L. Wang, T. H. Luan, B. Guo, and C. Yuen. Learning decentralized traffic signal controllers with multi-agent graph reinforcement learning. IEEE Transactions on Mobile Computing, 23 (6):7180-7195, 2024.
[41] T. Zhong, Z. Xu, and F. Zhou. Probabilistic graph neural networks for traffic signal control. In Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing, pages 4085-4089, 2021.
[42] F. Zhou, Q. Yang, T. Zhong, D. Chen, and N. Zhang. Variational graph neural networks for road traffic prediction in intelligent transportation systems. IEEE Transactions on Industrial Informatics, 17(4):2802-2812, 2021.

[^0]:    * Corresponding Authors. Email: z_shen@ieee.org (Zhishu Shen) and tiehuaz@tongji.edu.cn (Tiehua Zhang).

