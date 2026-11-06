# Using a single actor to output personalized policy for different intersections 

Kailing Zhou ${ }^{\mathrm{a}}$, Chengwei Zhang ${ }^{\mathrm{a}, *}$, Furui Zhan ${ }^{\mathrm{a}, * *}$, Wanting Liu ${ }^{\mathrm{a}}$, Yihong Li ${ }^{\mathrm{a}}$<br>${ }^{a}$ Dalian Maritime University, 1 Linghai Road, Dalian, 116026, Liaoning, China


#### Abstract

Recently, with the development of Multi-agent reinforcement learning (MARL), adaptive traffic signal control (ATSC) has achieved satisfactory results. In traffic scenarios with multiple intersections, MARL treats each intersection as an agent and optimizes traffic signal control strategies through learning and real-time decision-making. To enhance the efficiency of training and deployment in largescale intersection scenarios, existing work predominantly employs shared parameter methods. Considering that observation distributions of intersections might be different in real-world scenarios, shared parameter methods might lack diversity and thus lead to high generalization requirements in the shared-policy network. A typical solution is to increase the size of network parameters. However, simply increasing the scale of the network does not necessarily improve policy generalization, which is validated in our experiments. Moreover, practical traffic signal control systems must consider the deployment cost of decision devices. Accordingly, an approach that considers both the personalization of intersections and the efficiency of parameter sharing is required. To this end, we propose Hyper-Action Multi-Head Proximal Policy Optimization (HAMH-PPO), a Centralized Training with Decentralized Execution (CTDE) MARL method that utilizes a shared PPO policy network to deliver personalized policies for intersections with non-iid observation distributions. The centralized critic in HAMH-PPO uses graph attention units to calculate the graph representations of all intersections and outputs a set of value estimates with multiple output heads for each intersection. The decentralized execution actor takes the local observation history as input and output distributions of action as well as a so-called hyper-action to balance the multiple values estimated from the centralized critic to further guide the updating of TSC


[^0]policies. The combination of hyper-action and multi-head values enables multiple agents to share a single actor-critic while achieving personalized policies. The effectiveness of HAMH-PPO is validated through extensive experiments on real-world and synthetic road network traffic.

Keywords: Multi-agent reinforcement learning, Adaptive traffic signal control, Personalization policy, Execution efficiency

## 1. Introduction

Multi-Agent Reinforcement Learning (MARL) focuses on collaboratively training a group of agents to solve specific tasks in shared environments. Recent research primarily concentrated on optimizing feature extraction techniques [1, 2], refining agent modeling [3], and designing hierarchical cooperative strategies [4, 5, 6]. However, a relatively overlooked key issue is how to effectively extend multi-agent algorithms to scenarios involving a large number of agents, especially in complex Traffic Signal Control (TSC) applications. Statistical data reveals that up to 96\% of related studies only involve simulation environments with fewer than 100 intersections [7]. A critical yet underexplored issue in the domain of multiagent systems pertains to the scalable extension of algorithms to accommodate a substantial number of agents, particularly within the intricate context of Traffic Signal Control.

To facilitate the training of multi-agent systems in large-scale traffic signal control, a common technique is parameter sharing, where network parameters are shared among agents [8]. In many cases, this policy is highly effective, and algorithms such as Colight [9] and MPLight [10] have achieved remarkable results with parameter sharing on large-scale road networks over 2,000 intersections. This is mainly attributed to the existence of similar environmental characteristics between many intersections, allowing the agent to find similar observations and reward functions. This similarity allows agents to be uniformly represented across the neural network layers, thus speeding up the training process. However, this representation method also loses a part of the individual-specific information. Although parameter sharing can speed up training, it ignores the personalized characteristics of each intersection. In real scenarios, the difference in traffic environment is often very significant [11]. For example, there is high traffic near schools and hospitals, while relatively few vehicles are at remote intersections. In our experiments, we observe that the simple parameter-sharing policy becomes ineffective when the traffic environment becomes complex and irregular. This

![](https://cdn.mathpix.com/cropped/8b29a15c-e1dd-45ec-8152-bbe3ac18c865-03.jpg?height=1222&width=1416&top_left_y=425&top_left_x=371)
Figure 1: The traffic flow distribution and the observed distribution of a 1 × 3 network, as well as the learning curve for parameter sharing and non-parameter sharing methods (plotted based on 5 testing runs, with smoothing applied every 9 episodes.). This means that the personalization of the intersection needs to be considered.

indicates that it is difficult to form a unified hidden representation in a complex environment, and it is unreasonable to consider the state features of all intersections indiscriminately. To solve this problem, some approaches [11, 12, 13] try to achieve personalization by making distinctions among agents. However, this approach goes against the original purpose of large-scale problems, since that it is impractical to design unique parameters for each agent in large-scale networks. Recent work attempts to increase the diversity of agents by grouping intersections
and sharing strategies within groups. For example, FMA2C [14] divides the traffic network into fixed areas, where different managers are used to control areas and each intersection is controlled by a worker. GPLight [7] dynamically groups agents based on extracted environment features and employs two loss functions to maintain a learnable dynamic clustering. Alternatively, GoMARL [15] proposed a sharing mechanism that specialized policy parameters by value decomposition. This selective sharing approach can accommodate agents' diversity while retaining parameter sharing's advantages. However, it relies on the capability of agent partition and does not take into account the specific preferences of each agent. Therefore, future research should further explore how to better utilize each agent's personalized characteristics while maintaining the system's efficiency.

The above demo shows an ATSC task where three consecutive intersections on a straight road have different traffic flow distributions. The heterogeneity of traffic flow distribution can also be understood as the heterogeneity of observation distribution in reinforcement learning, which results in agents having distinct optimal policies. As shown in Figure 1(a), the proportions of vehicles in lanes approaching intersections from four directions are different. For example, the 20.7\% indicated by the yellow arrow at the first intersection represents the percentage of vehicles passing through that ingoing lane to the total flow at that intersection. The red rectangles represent the vehicle entities. To present the heterogeneity of traffic flow distribution more intuitively, we collected observations over 360 steps in an episode and plotted the distribution of these observations at three intersections using dimensionality reduction techniques. As shown in Figure 1(b), the observations of three intersections are clustered in different areas, showing significant differences. To further illustrate the necessity of intersection diversity and personalized policies, we conducted a comparative analysis between two experimental sets: one training a single agent for parameter sharing (PPO-share), and the other training an independent agent for each intersection (PPO-non share). Both experimental sets are based on the PPO algorithm [16] and are trained with 1000 episodes. The curves in Figure 1(c) show the training results of the two methods with average travel time. The experimental results show that the training time of the parameter-sharing method is only 119 minutes, which is significantly less than the 492 minutes of the non-sharing method. In addition, it can be seen that the parameter-sharing method can find faster find a relatively good policy at the early training stage. However, with the deepening of training, this method gradually shows its limitations, because it fails to fully consider the uniqueness of each intersection, and it is difficult to achieve the optimal policy. In contrast, nonparameter sharing methods, although slower in the initial phase, can ultimately
achieve better results. The experimental results demonstrate the importance of considering the diversity of intersections and adopting individualized strategies in the complex traffic network environment. How to effectively combine the training efficiency and the individual requirements of the intersection will be the main consideration of our research.

Our objective is to create a cooperative joint policy training framework and model mechanism for ATSC scenarios, that facilitate efficient, robust policy learning by policy parameter sharing between multiple intersections without inheriting the disadvantage of policy sharing. The local observations with different distributions push agents to local solutions at the expense of the overall average performance between multiple intersections. A similar phenomenon in federated learning is also known as client drift [17].

To more comprehensively consider the personalized requirements under shared parameters, we propose a multi-agent reinforcement learning model for traffic signal control that balances diversity and efficiency, namely Hyper-Action Multi-Head Proximal Policy Optimization (HAMH-PPO). HAMH-PPO adopts the centralized training and decentralized execution (CTDE) paradigm, where all agents share parameters. The critic network estimates multiple value functions and hyperaction output through actor network to provide personalized policy for agents. Our goal is to jointly guide the learning of the actor through multiple value functions. Specifically, the centralized critic takes global observations as input to estimate the travel time at each intersection and outputs a vector containing multiple value functions. The actor network takes local observations as input to capture timedependent feature information through a Gate Recurrent Unit (GRU)[18], and outputs actions acting on the environment. In addition, a hyper-action is used to evaluate the importance of the value function, which takes temporal features and intersection subscripts as input and outputs personalized hyper-action. Since the number of value functions is limited, selecting only one value function for estimation may not be accurate enough. The hyper-action network can directly generate the weights of the corresponding value functions and obtain the joint value function to provide more comprehensive and accurate policy guidance so that the representation ability can be enhanced.

We evaluate the performance of the algorithm with both real and synthetic datasets, especially in a large-scale road network with 100 intersections. The experimental results show that our proposed algorithm can flexibly adjust the weight according to the dynamic characteristics of the intersection, and the learned policy can effectively deal with the complex traffic environment. To summarize, the main contributions of this work are as follows:

- We analyzed and verified that there are differences in the observed distribution of intersections in TSC scenarios, and these differences have a direct impact on the performance of signal light control policies.
- A HAMH-PPO model is proposed, which achieves the balance between diversity and efficiency of traffic signal control through the critic network of multi-valued functions and the hyper-action mechanism. Additionally, the model can provide personalized policy services for agents with different observation distributions.
- We conducted experiments on six datasets, including two real road networks and two synthetic road networks, to verify the efficiency and diversity of this method. We release our source code at https://github.com/ET-zkl/HAMH-PPO.git.

The remainder of this paper is organized as follows. Section 2 discusses the related works. Section 3 describes the basic notations of ATSC and MARL. The proposed algorithm is presented in Section 4, and the experiments and performance analysis are detailed in Section 5. Finally, we conclude the article in Section 6.

## 2. Related Work

Traditional traffic signal control methods are mostly based on expert rules and cannot adaptively adjust signal phases based on real-time traffic flow. In recent years, MARL-based adaptive traffic signal control algorithms have shown promising results. InteliLight [19] emphasizes the importance of features, where the state inputs include the queue length of each lane, the total number of vehicles at the intersection, updated waiting times, images of the positions of each vehicle at the intersection, the current agent's action, and the next action. Colight [9] first introduces graph attention networks (GAT) [20] to learn the dynamic impact of neighbor intersections and capture the spatial characteristics of intersections. PDA-TSC [21] considers fairness issues and uses Long Short Term Memory (LSTM) to predict the duration of actions. MARL-DSTAN [22] and STMARL [23] respectively use graph attention and graph convolution to capture spatial features of intersections, while RNN is utilized to extract temporal dependencies. GCQN-TSC [24] is a graph cooperation Q-learning model designed with the starting point of ecological traffic. Considering the heterogeneity of intersections, IG-RL [25]
utilizes the flexible computational graph and inductive capability of graph convolutional networks (GCNs) [26] to obtain a set of parameters suitable for various road network controls, so that the generalization and transferability of multiple agents can be enhanced. The IHG-MA [27] algorithm can generate embeddings for new incoming vehicles and new traffic networks. Unlike homogeneous algorithms, the IHG-MA algorithm not only encodes the heterogeneous features of each node but also encodes heterogeneous structural (graph) information. Coevo-MARL [28] utilizes the relationship-driven Progressive LSTM (RDP-LSTM) to dynamically evolve the learned spatial interaction network of signals over time. CCGN [29] enables collaboration between intersections by combining local policy networks (LPN) and global policy networks (GPN) to achieve signal-free traffic flow control. CI-MA [30] utilizes causal inference modeling to handle the non-stationarity of multi-agent traffic environments, resulting in effective cooperative traffic signal strategies.

In these methods, multiple agents share a learning network, which greatly improves the training efficiency of the neural network. However, they do not take into account the individualization of intersections, which may lead to some performance degradation. As a result, MA2C [12] trains independent agents for each intersection to control traffic signals through local observation and communication between neighbors. PressLight [31] optimizes rewards but cannot consider all relevant intersections as a whole, making global optimization difficult. PNC-HDQN [11] separates the associated calculations between intersections from the training of RL agents, enabling RL algorithms to handle dynamic data changes. Zhang et al. [32] proposed a neighborhood cooperative Markov game framework. This framework assigns the objective of each intersection to be the average cumulative payoff of its neighborhood and employs a forgetful experience mechanism to reduce the importance of past experiences. Moreover, the framework can independently learn cooperative strategies based on the 'generous' principle. However, fully considering the individualization of agents is infeasible in large-scale traffic scenarios, as it leads to inefficient model training. The leader-following paradigm [33] is also an effective method for distinguishing between heterogeneous agents. Luan et al. used this model to distinguish roles in ATSC scenarios with two types of agents controlling intersections in traffic scenarios. However, the traffic flow distribution at each intersection is often different, and distinguishing roles may not account for the specific characteristics of each intersection.

In summary, traffic signal control (TSC) is essentially a multi-agent problem in which each intersection can be treated as an independent agent. In these complex systems, the coordination mechanism between agents is critical, which not only
needs to consider the dynamic influence of neighbor intersections but also needs to accurately grasp the traffic flow characteristics of different periods within the same intersection. The transportation network in the real world often covers a large number of intersections, and these intersections cannot be simply treated as uniform nor considered in isolation. Therefore, we train a set of value functions by a single critic network with multi-head outputs shared by all intersections and dynamically adjust the weights of these value functions with the help of hyperaction output from the actor with a network to generate a value function with preference for each intersection.

## 3. Preliminary

### 3.1. Partially Observable Markov Decision Process

In this section, the traffic signal control problem is described as a partially observable Markov decision process using the basic problem defined in multiintersection traffic signal control [9]. Each intersection in the system is controlled by an RL agent, which observes a portion of the entire system. The goal of each agent is to adaptively control the phase change of the signal lights to minimize the cumulative number of waiting vehicles at the intersection where it is located for a long time. Define the problem as a tuple: $\langle S, O, A, P, R, \gamma\rangle$.

- System state space $S$ and observation space $O$. Suppose there are $N$ intersections in the system, and $S$ is the state space used to describe all possible system states. $\left\{O_{1}, \ldots, O_{|N|}\right\}$ is the observation space, and $O_{i}$ of agent $i$ is observed partially from the state of the system. The observation space should reflect the characteristics of the road network as precisely as possible and in line with real-world constraints. In a TSC scenario, the number of vehicles waiting in the incoming lanes can be an indication of the traffic situation in time. Therefore, the observation is defined as: $o_{i}^{t}=$ wave $[l]^{t}{ }_{l \in L_{i}}$. where $L_{i}$ is the set of incoming lanes at intersections $i$. wave $[l]^{t}$ is the number of waiting vehicles in the incoming lane $l$ at time $t$.
- Action space $A .\left\{A_{1}, \ldots, A_{|N|}\right\}$ is the joint action space of all agents. At each time $t$, agent $i$ selects an action $a_{i}^{t} \in A_{i}$ as a decision for the next period. In this work, we follow the standard definition of action space, which is defined as a set of phases, i.e., a set of non-conflicting traffic movements. A traffic movement is a pair of one incoming lane and one outgoing lane. At the intersection shown in Figure 2, there are eight phases in total.

![](https://cdn.mathpix.com/cropped/8b29a15c-e1dd-45ec-8152-bbe3ac18c865-09.jpg?height=518&width=1174&top_left_y=430&top_left_x=459)
Figure 2: Signal phase and corresponding action set of crossroads.

- Transition probability $P$. The transition probability $P\left(s^{t+1} \mid s^{t}, \mathbf{a}^{t}\right): S \times$ $A_{1} \times \cdots \times A_{N} \times S \rightarrow[0,1]$ is the transition probability space that assigns a probability to each state-action-state transition.
- Reward $R$. The reward $R_{i}$ of each agent $i$ is obtained by the reward function $R_{i}: S \times A_{1} \times \cdots \times A_{N} \rightarrow \mathbb{R}$. The optimization goal in ATSC is to shorten the travel time of vehicles, which is difficult to quantify directly with the reward of each intersection in each step. Therefore, we use the sum of the waiting queue lengths of vehicles in all lanes of the intersection as an alternative objective. In detail, the reward of agent $i$ at time $t$ is formalized by $r_{i}^{t}=-\sum_{l \in L_{i}}$ wave $[l]^{t}$.
- Policy $\pi$ and discount factor $\gamma$. At time $t$, each agent chooses an action following a certain policy $\pi$. The aim is to learn an optimal joint policy $\pi^{*}=$ $\pi_{1}^{*} \times \cdots \times \pi_{N}^{*}$ to maximize the cumulative discounted average reward $R^{t}=$ $E\left[\frac{1}{|N|} \sum_{i \in N} \sum_{t=\tau}^{T} \gamma^{t-\tau} r_{i}^{t}\right]$, and $\gamma \in[0,1)$ distinguish rewards according to temporal proximity.

It should be noted here that in the model defined above, each agent has its own reward, which is different from the common multi-agent cooperation problem, where all agents share one reward. Obviously, the POMDP defined in this article is a mixed game problem, in which multiple agents with different individual rewards cooperate with each other to maximize their average return. There are two reasons why we define TSC issues in this way. Firstly, explicitly designing rewards for each agent helps improve the learning efficiency of the algorithm, as it does not need to face the credit assignment problem in cooperation MARL
scenarios. In addition, we have also demonstrated the rationality of this design in our previous works [11, 32]. Previous works show that there is a weak cooperative relationship between multiple intersections in the same road network, and their individual returns are positively correlated. Therefore, optimizing individual returns will also optimize the overall average return.

This environmental setting directly leads to the personalized needs of different agents. Because different agents in the same system state have different rewards, the value function estimates for each agent under the same joint policy should also be different, which further leads to personalized requirements for individual policies. As described as above, we want all agents to share the same network to improve learning efficiency. The next question is how to design a MARL algorithm so that multiple agents with shared policy network can efficiently learn the optimal joint policy, while also ensuring the personalized needs of all agents.

### 3.2. PPO

PPO (Proximal Policy Optimization) [16] is a popular reinforcement learning algorithm that combines the advantages of policy optimization and value estimation methods. It aims to effectively optimize policies while ensuring stability and convergence by limiting the difference between the new policy and the old policy in each update, thereby preventing the policy from deviating too far during training. Specifically, PPO introduces a clipping mechanism to limit the updating steps of policy and optimizes the policy parameter $\theta$ by maximizing the PPO-clip objective of

$$
L^{\mathrm{CLIP}}(\theta)=E\left[\min \left(\rho_{t}(\theta) A_{t}, \operatorname{clip}\left(\rho_{t}(\theta), 1-\varepsilon, 1+\varepsilon\right) A_{t}\right)\right]
$$

where $\theta$ is the policy parameter, $E$ denotes the empirical expectation over timesteps. $\rho_{t}$ is the importance sampling ratio, i.e., the ratio of the probability under the new and old policies formalized by $\rho_{t}=\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)}$. $A_{t}$ is the estimated advantage at time $t$ and $\varepsilon$ is a hyperparameter. The function $\operatorname{clip}(a, b, c)$ clips the value $a$ to the interval $[a, b]$. In this article, we propose a centralized training and decentralized executing (CTDE) MARL algorithm based on the PPO framework, where all agents share parameters but have different preferences.

## 4. Hyper-Action Multi-Head Proximal Policy Optimization

In this section, we provide the implementation details of the Hyper-Action Multi-Head Proximal Policy Optimization (HAMH-PPO) algorithm. Fig.3(a) shows

![](https://cdn.mathpix.com/cropped/8b29a15c-e1dd-45ec-8152-bbe3ac18c865-11.jpg?height=670&width=1373&top_left_y=432&top_left_x=380)
Figure 3: The overall structure of HAMH-PPO is illustrated in Figure (a) and is designed based on the PPO algorithm. It consists of N agents, each corresponding to an intersection, and a centralized critic. Figure (b) shows the structure of a single actor, where local observations are passed through feature extraction and output action $a_{i}^{t}$ that affects the environment, while cyclic features combined with the intersection index $i$ output the hyper-action $w_{i}^{t}$. Figure (c) represents the structure of the critic, where global observations and graph information are processed using GAT to generate a set of value functions for each intersection. The joint value function, obtained by dot product with the hyperaction, estimates the average travel time at the current intersection.

the overall framework of HAMH-PPO. HAMH-PPO consists of a shared decentralized actor Fig.3(b) and a shared centrally trained critic Fig.3(c), and employs the CTDE paradigm to train agents to learn coordinated policies. Unlike the classical cooperative CTDE algorithm MAPPO, our algorithm provides estimates of the value function for each intersection, and the centralized training mainly involves training with global data combined together, for the reason that we need to estimate different state value for agents with different individual returns.

Specifically, in a TSC scenario with $|N|$ shared network parameter (a shared actor network and a shared critic network) agents, where all agents make decisions based on their local observation history by actor network and estimate their state values by a centralized critic network. The centralized critic network, shown in Fig.3(c), is shared by all agents, estimating returns for each agent by accessing global information. Considering the obvious characteristics of the graph structure between intersections in TSC scenarios, the critic uses a graph attention neural
network to calculate the graph representations of all intersections (nodes in the graph) in the road network. This graph representation is further processed through a shared MLP layer to output the state value of each intersection (agent). In addition, as shown in Fig.1(b), it is noted that there are differences in the observation distribution and state transitions of different intersections in the road network, and the sampling frequency of the corresponding data for the observation representation of different agents is different, resulting in different returns. Even if graph neural networks can output different observation representations for different agents from one global system state, it is insufficient to use a single linear mapping (i.e., MLP layer) to estimate the values of all agents. To this, the critic network in HAMH-PPO outputs a set of value functions $z_{i}^{t}$ with set size $\left|z_{i}^{t}\right|=k$ for each agent which is implemented by an MLP layer with multiple heads. The decentralized execution actor network, shown in Fig.3(b), is also shared by all agents. They take the local observation history as input and extract the time characteristics of the intersection through GRU. The outputs are distributions of action $a_{i}^{t}$ and hyper-action $w_{i}^{t}$ of agent $i$. The action distribution is the same as the standard RL definition, which outputs the probability of selecting a certain action $a_{i}^{t}$ in the action space, and the hyper-action $w_{i}^{t}$ is also a probability used to balance the multiple values estimated from the centralized critic using a dot-product operation and further guide the updating of action policies. So we call the actor and the critic networks hyper-action actor (HA-Actor) and multi-head critic (MH-Critic) respectively. The following are the specific details of the two networks.

### 4.1. Hyper-action actor network (HA-Actor)

In the traffic signal control problem, historical observations are critical. Therefore, HA-Actor uses the GRU to handle long sequential data to capture the temporal dependency at intersections. As can be seen from Fig.3(b), for each agent $i$, the actor network's input is the observation $o_{i}^{t}$ and historical representation $h_{i}^{t-1}$. A multi-layer perception is used to obtain the observation embedding $x_{i}^{t}$, followed by a GRU unit to capture a temporal representation of the current state of agent $i$, formally,

$$
\begin{gathered}
\left.x_{i}^{t}=\operatorname{Embed}\left(o_{i}^{t}\right)=\operatorname{ReLU}\left[W_{c} \cdot \operatorname{ReLU}\left(W_{d} \cdot o_{i}^{t}+b_{d}\right)+b_{c}\right)\right] \\
h_{i}^{t}=\operatorname{GRU}\left(x_{i}^{t}, h_{i}^{t-1}\right)
\end{gathered}
$$

where $W_{c}, W_{d}, b_{c}$ and $b_{d}$ are the weight matrixs and bias vectors to learn. The hidden feature $h_{i}^{t}$ outputs the action probability distribution through the linear layer on the left, and then selects an action $a_{i}^{t}$ based on the probability sampling.

In HAMH-PPO, the core idea of personalization is personalized learning through generating distinct value estimation guidance policies for intersections. Compared to a single value function, a set of value functions can select different estimates for different intersections. However, selecting an estimation value function from a finite set of value functions for the current action may not be sufficient. One idea is to consider whether we can permit several value functions to jointly guide the update of the policy network. A hyper-action network is hence introduced, which takes the hidden features $h_{i}^{t}$ and intersection index $i$ as input to generate weights $w_{i}^{t}$ for each value function. We can provide numerous combinations of value functions, thereby liberating the solution space from constraints. It is noteworthy that $w_{i}^{t}$ is a probability distribution of the value functions, rather than a multidimensional action. For the sake of convenience, we will designate the dashed portion in Fig. 3 as $h p_{\varphi}$.

$$
w_{i}^{t}\left(\cdot \mid o_{i}^{t}, h_{i}^{t-1}, i\right)=\operatorname{softmax}\left(\left(h_{i}^{t} \oplus i\right) W_{e}+b_{e}\right)
$$

where $W_{e}$ and $b_{e}$ are the weight matrix and bias vector to learn, $h_{i}^{t}$ is the historical representation at time $t$ output from the GRU unit. ⊕ is the concat operator.

The algorithm adopts a centralized training method to train actors. Due to parameter sharing, we can integrate the local observation data of all agents to jointly train the actor network. Given a trajectory of interactive data $\left\{\left\langle o_{i}^{t}, a_{i}^{t}, o_{i}^{t+1}, r_{i}^{t}\right\rangle\right\}_{i \in N}^{t<T}$, the hyper-actor trains its network parameters $\theta$ based on the following averaged PPO [16] loss,

$$
L^{P P O}(\theta)=\frac{1}{T|N|} \sum_{t<T} \sum_{i \in N} \min \left(\rho_{i}^{t}(\theta) A_{i}^{t}, \operatorname{clip}\left(\rho_{i}^{t}(\theta), 1-\varepsilon, 1+\varepsilon\right) A_{i}^{t}\right)
$$

where $A_{i}^{t}$ is the advantage value calculated from the Generalized Advantage Estimation (GAE) [34]. $\rho_{i}^{t}$ is the importance sampling ratio. In addition, to prevent the slow update of certain value functions due to excessively small individual weights, we added an entropy regularization term for the hyper-action distribution, i.e., $H\left(w_{i}^{t}(\theta)\right)$, where $w_{i}^{t}(\theta)$ denotes the $w_{i}^{t}\left(\cdot \mid o_{i}^{t}, h_{i}^{t-1}, i\right)$ parameterized by $\theta$. In conclusion, the current loss function of the actor network is:

$$
L(\theta)=L^{P P O}(\theta)-\lambda H\left(w_{i}^{t}(\theta)\right)
$$

where $\lambda$ is the weight entropy coefficient. The use of entropy regularization term in the new loss can enable the distribution of hyper-action to learn in the direction of increasing entropy, preventing it from tending towards a deterministic distribution prematurely.

### 4.2. Multi-head critic network (MH-Critic)

![](https://cdn.mathpix.com/cropped/8b29a15c-e1dd-45ec-8152-bbe3ac18c865-14.jpg?height=950&width=1133&top_left_y=557&top_left_x=498)
Figure 4: The detailed structure of the cubic network, which ultimately outputs $k$ dimensional value estimates.

The centralized critic needs to access global information, which is composed of the local observations of all agents and the adjacency relationships between graph nodes. We employ a Graph Attention Network (GAT) to process the structural information of the graph and extract spatial features between intersections. Fig. 4 illustrates the detailed structure of the critic network, which includes $N$ agents. The local observations of each agent are processed through a multi-layer perception to obtain the observation embedding. To improve the overall system's generalization ability and performance, the actor and critic share an observation embedding layer, which not only reduces the number of parameters in the network but also promotes better information sharing and complementarity between them. The observations of all agents are fed through an embedding layer to obtain the embedding features $\left\{x_{i}^{t}\right\}_{i \in N}$ of each intersection.

As shown in Fig. 4, the embedding features pass through a layer of GAT to combine neighbor information based on their importance and obtain $x_{i}{ }^{t}$. To increase the perceptual range of agents, we use multiple layers of GAT. In addition, more attention heads focus on different feature subspaces to acquire more relational representations, making the training more stable. The extracted spatial features undergo dimensionality reduction and aggregation through multiple perceptions, ultimately resulting in a vector $z_{i}^{t}$. Each intersection has its value function vector, representing multiple reward estimates for the current state. The set of value functions are used as experts to guide the training of agents' policies, and our core idea is to make these experts learn in parallel and cooperatively to guide the updates of the policy network. Here, the hyper-actions $w_{i}^{t}=w_{0} \ldots w_{k-1}$ represent the probability distribution of data items in $z_{i}^{t}$. Our experiments show that as the differences in traffic conditions at intersections increase, the disparities among these weights also grow. As a result, the proportions of value functions in the policy updates vary, and thus personalized learning of the policy can be achieved. Multi-valued functions and hyper-action have the same dimension $k$, and their dot product produces the final joint value function, providing precise and comprehensive guidance for optimizing the policy network. Formally, the value function of agent $i$ at time $t$ can be calculated by following,

$$
V_{i}^{t}=z_{i}^{t}\left(\cdot \mid\left\{o_{i}^{t}\right\}_{i \in N}, G\right) \odot w_{i}^{t}\left(\cdot \mid o_{i}^{t}, h_{i}^{t-1}, i\right)
$$

where ⊙ is the dot product operator of two vectors. $z_{i}^{t}$ and $w_{i}^{t}$ are value distribution and hyper-action of agent $i$ respectively. $G$ is the connectivity matrix between intersections used for GAT, which is fixed as a constant matrix in each traffic scenario in this article.

The critic loss function is consistent with PPO [16], i.e., the TD squared error. Using a network $\varphi$ to parameterize $V$, then the loss function of the MH-Critic can be defined by following

$$
L(\varphi)=\frac{1}{2 N T} \sum_{t<T} \sum_{i \in N}\left[r_{i}^{t}+\gamma V_{i}^{t+1}(\varphi)-V_{i}^{t}(\varphi)\right]^{2} .
$$

Algorithm 1 shows details of HAMH-PPO. HAMH-PPO trains two neural networks that all agents share: an actor network $\theta$ and a critic-network $\varphi$. For each episode, the agents interact with the environment by executing their joint policy and collecting a set of trajectories (Step 4). The trajectories are stored in a replay memory $D$ (Step5), and all networks are trained based on Eq. 6 (Step 8) and Eq. 8 (Step 9). To increase data utilization and improve sample efficiency, we train $E$ epochs on the same trajectory.

```
Algorithm 1 HAMH-PPO
Input: Episodes \(K\), Number of agents \(N\), Time steps per episode \(T\), Epoch \(E\).
Output: Trained critic \(\varphi\) and actor \(\theta\).
    Initialize critic-network \(\varphi\), actor network \(\theta\), Replay buffer \(D\).
    for \(k=0,1, \ldots, K-1\) do
        Reset simulator environment.
        Set data buffer \(D=\phi\)
        Collect a set of trajectories by running the policy \(\pi_{\theta}\).
        Store \(\left(o_{i}^{t}, a_{i}^{t}, r_{i}^{t}, o_{i}^{t+1}\right)_{i \in N, t \in\{0, \ldots, T-1\}}\) in buffer \(D\)
        for \(e=0,1, \ldots, E-1\) do
            For each trajectory from \(D\).
            Update \(\theta\) by Eq.6.
            Update \(\varphi\) by Eq.8.
        end for
    end for
```


## 5. Experiments

In this section, we conduct extensive experiments to answer the following questions:

- RQ1: How does our proposed method perform compared to other advanced methods?
- RQ2: Can HAMH-PPO generate personalized value estimates in road networks?
- RQ3: How do the components used in HAMH-PPO affect the performance of the algorithm?

### 5.1. Settings

We conducted experiments on the CityFlow traffic simulator. CityFlow is an open-source simulator widely used for traffic signal control at multiple intersections. After inputting traffic data into the simulator, the vehicle moves toward its destination according to environmental settings. The simulator provides status to the signal control method and executes traffic signal actions from the control method. Typically, there is a three seconds yellow light signal and a two-second full red light signal after each green light signal.

Table 1: Scenarios statistics.
| Scenarios | Intersections | Arrival num(vehicles/300s) |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | Mean | Std | Max | Min |
| Grid $_{10 \times 10}$ | 100 | 880 | 0 | 880 | 880 |
| Grid $_{4 \times 4}$ | 16 | 935.92 | 17.47 | 960 | 896 |
| $D_{\text {Jinan } 1}$ | 12 | 645.42 | 3.45 | 652 | 639 |
| $D_{\text {Jinan 2 }}$ | 12 | 645.75 | 4.75 | 654 | 639 |
| $D_{\text {Jinan } 3}$ | 12 | 419.67 | 98.53 | 672 | 256 |
| $D_{\text {NewY ork }}$ | 48 | 235.33 | 5.59 | 244 | 224 |


### 5.2. Dataset

We conducted algorithm validation in a total of 6 scenarios (Jinan × 3, New York $\times 1$, synthetic road networks $\times 2$ ) on two real road networks and two synthetic road networks. Table 1 shows the distribution of traffic flow in each scenario. In all scenarios, each car has its own parameters, such as acceleration and maximum speed. Each road has three lanes, one left turn lane and two through lanes. We set the phase number as eight and the minimum action duration as 10 seconds.

Synthetic Data. In the synthetic dataset, we will use two kinds of maps. They are made up of different numbers of intersections. Each road at the intersection has three lanes with 3 meters in width. Synthetic maps are generated via Cityflow and the traffic of the two road networks has a period of 3600 seconds.

- Grid $_{10 \times 10}$. The road network has $100(10 \times 10)$ intersections, each of which is four-way. The road network structure is irregular. The east→west traffic flow is 900 vehicles/lane/hour and 150 vehicles/lane/hour, and the north→south traffic flow is 720 vehicles/lane/hour and 90 vehicles/lane/hour.
- $G r i d_{4 \times 4}$. The road network has $16(4 \times 4)$ intersections. Each intersection is four-way, with two 300-meter(East-West) road segments and two 300-meter (South-North) road segments. The traffic flow is not regular.

Real-world Data. We also use real-world traffic data from two cities: Jinan and New York. Their road network structure is imported from OpenStreetMap. The traffic of the two road networks has a period of 3600 seconds. Jinan includes three traffic flow distributions with different traffic arrival rates.

- $D_{\text {Jinan }}$. The road network has $12(3 \times 4)$ intersections. Each intersection is four-way, with two 400-meter(East-West) road segments and two 800meter (South-North)road segments. In our experiment, this road network has three datasets settings.
- $D_{\text {Newyork }}$. The road network has 48 (3×16) intersections. Each intersection is four-way, with two 350-meter(East-West) road segments and two 100meter (South-North)road segments.

### 5.3. Baseline

Our experiment mainly compares two types of methods, traditional traffic signal control methods and signal control methods based on RL. For a fair comparison, all RL methods select phase from the set of actions. Table 2 shows parameter settings used in each RL algorithm. The details are as follows:

- Fixedtime[35]. Traffic signals at intersections operate according to a predetermined timing scheme, with traffic signals changing periodically.
- MaxPressure[36]. The objective is to minimize the phase "pressure" at intersections by balancing the queue lengths between adjacent intersections, to minimize the phase pressure at each intersection to maximize the throughput of the entire road network.
- PNC-HDQN[11]. A fully decentralized neighborhood learning framework, where each agent preprocesses neighborhood data based on the correlation between two intersections.
- MA2C[12]. A fully decentralized and scalable MARL algorithm where each local agent is optimized through coordination between multiple intersections.
- MPLight[10]. A large-scale traffic road network algorithm using FRAP [37] as the base model to train parameter-sharing agents using DQN.
- Colight[9]. By introducing the graph attention network, the dynamic influence of surrounding intersections on the current intersection is considered.

Table 2: Main hyperparameters of HAMH-PPO.
| Parameter | Value |
| :--- | :--- |
| Hidden state dimension of GRU | 128 |
| Hidden state dimension of GAT | 128 |
| Actor learning rate $\alpha_{\theta}$ | 5e-4 |
| Critic learning rate $\alpha_{\varphi}$ | 5e-4 |
| PPO clip $\varepsilon$ | 0.2 |
| PPO epoch $E$ | 15 |
| Discount factor $\gamma$ | 0.98 |
| Network optimizer | Adam |
| Entropy coefficient $\lambda$ | 0.01 |
| Dimension $k$ of hyper-action | 32 |


### 5.4. Evaluation Metric

The goal of traffic signal control is to move vehicles through intersections more quickly, and the average travel time is the average time spent by all vehicles entering and exiting the road network. Therefore, we use average travel time to evaluate the performance of signal control algorithms. This is also the most commonly used performance metric in the transportation domain. The average travel time of all vehicles:

$$
m_{t t}=\frac{1}{\left|v_{i n}\right|} \sum_{v \in v_{i n}}\left(t_{v}^{\text {out }}-t_{v}^{\text {in }}\right),
$$

where $t_{v}^{\text {out }}$ and $t_{v}^{\text {in }}$ represent the entry and exit times of vehicle $v$, respectively, while $v_{i n}$ denotes vehicles entering the road network.

### 5.5. Performance Comparison (RQ1)

In this section, we present the performance of HAMH-PPO, comparing it with the traditional transportation methods and RL methods in six scenarios. Figure 2 summarizes the hyperparameter settings in HAMH

Table 3 compares HAMH-PPO and six other methods, including two traditional TSC methods and four advanced TSC methods for MARL. Compared to the two traditional methods, HAMH-PPO showed an average improvement of 48.67\% over Fixedtime and 31.42\% over MaxPressure across six datasets. This is because traditional traffic signal control is not suitable for traffic conditions that change over time.

Table 3: Performance on synthetic data and real-world data.
| Methods | Grid $_{4 \times 4}$ | Grid $_{10 \times 10}$ | $D_{\text {Jinan } 1}$ | $D_{\text {Jinan } 2}$ | $D_{\text {Jinan } 3}$ | $D_{\text {Newyork }}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FixedTime | 725.11 | 1440.88 | 537.64 | 537.76 | 514.14 | 1122.95 |
| MaxPressure | 431.76 | 953.98 | 798.89 | 694.90 | 374.56 | 203.08 |
| PNC-HDQN | 512.64 | 1170.48 | 727.73 | 584.65 | 374.78 | 1187.89 |
| MA2C | 677.12 | 1199.02 | 970.6 | 825.25 | 445.91 | 1215.44 |
| MPLight | 1047.59 | 1405.92 | 480.02 | 430.84 | 348.21 | 194.23 |
| Colight | 389.02 | 1100.49 | 635.55 | 502.32 | 335.89 | 186.49 |
| HAMH-PPO | 273.90 | 669.34 | 427.44 | 366.26 | 306.45 | 181.69 |
| HAMH-PPO | 273.90 | 669.34 | 427.44 | 366.26 | 306.45 | 181.69 |


We also compare HAMH-PPO with four state-of-the-art MARL-based TSC methods. As can be seen from the table, our algorithm achieves the best results in all scenarios. Firstly, the traffic flow in synthetic road network $4 \times 4$ is very large, and MPLight cannot deal with this situation without neighbor information. HAMH-PPO is highly effective, which is $29.6 \%$ higher than Colight. Secondly, it can be seen that PNC-HDQN and MA2C are ineffective in the NewYork road network. These two algorithms train one agent for each intersection, which cannot deal with such large-scale complex real road networks. The final training results of MPLight, Colight, and HAMH-PPO are similar because there is less traffic distribution in the road network. In addition, since the synthetic $10 \times 10$ road network is large and irregular, HAMH-PPO shows the advantage more prominently on this map than other maps. HAMH-PPO achieves a $29.8 \%$ reduction in maximum travel time compared to the second-best scheme, which highlights the effectiveness of our method in large-scale TSC. The main reason is that our method trains personalized strategies and selects appropriate value estimates for different intersections in the training process, which enhances the representation ability of the trained model. The experimental results show that the model can significantly improve the efficiency of vehicle traffic. In summary, HAMH-PPO can effectively adjust the hyper-action according to the current road conditions, and generate a unique value estimate for each intersection. It achieves excellent performance in different road networks, especially in large-scale TSC.

In Fig. 5, we compare PNC-HDQN, MA2C, MPLight, Colight, and HAMHPPO's convergence rates during training. The lines and shadows around the curves represent these algorithms' average travel time and error range on learning episodes. It is worth noting that MA2C and PNC-HDQN train an agent for each intersection,

![](https://cdn.mathpix.com/cropped/8b29a15c-e1dd-45ec-8152-bbe3ac18c865-21.jpg?height=1507&width=1324&top_left_y=439&top_left_x=400)
Figure 5: Performance comparison of RL methods (PNC-HDQN '-', MA2C '-', Colight '-', MPLight '-' and HAMH-PPO '-') in six datasets.

and the convergence behavior of the two methods is quite similar. This fully heterogeneous algorithm takes a relatively long time to converge with 200 episodes not yet leading to convergence. In the early stage of training, the Colight algorithm
showed a fast convergence speed, which indicated that the algorithm could effectively use the information of the traffic network and quickly find a more reasonable traffic signal control policy, but it could not learn the optimal policy. Compared with other three methods, HAMH-PPO performs well in terms of convergence speed and final learning results. Therefore, we conclude that the HAMH-PPO model can learn better policy methods and have excellent convergence speed.

### 5.6. Effectiveness of HAMH-PPO (RQ2)

In this section, we will visualize the intersections' diversity value estimates to demonstrate this method's feasibility. We conducted experiments on the real road network of 12 intersections in $D_{\text {Jinan } 1}$ to facilitate graphical representation. The traffic flow distribution in $D_{\text {Jinan1 }}$ 's road network has a large variance, making the diversity of intersections more apparent. Fig. 6(a) shows the values of hyperaction for all 12 intersections at time $t=1400 s$ and $t=3500 s$, with a hyperaction dimension of 2 . For example, in the first intersection, the two bar graphs represent the values of hyper-action at 1400s as 0.7414\&0.2586, and at 3500s as 0.466\&0.534. The importance of the value function varies at different time points, indicating that our algorithm can calculate preference-based value function estimates based on the environment of intersections.

To further demonstrate the variations and effects of hyper-action in continuous time, we conducted additional experiments. We counted traffic flows (vehicles/300s) at two intersections, i.e., 1 and 11. As shown in Fig 6(b), the traffic flow of intersection 1 has a higher traffic volume than 11. Additionally, during the time intervals of 1200s to 1500s and 3000s to 3300s, traffic flows at the two intersections are highly similar. We still set the output dimension of hyper-action to 2 and calculate the probability values of hyper-action taken by the agent at each step after training for 200 episodes. In the simulator, actions are sampled every ten seconds, so the range of the horizontal axis is from 0 to 360. As shown in Fig 6(c), we only plot the values of the first dimension of the hyper-action. It can be seen that the probability values at the two intersections are extremely similar at the 150th step (i.e., the 1500s), but the probabilities change opposite after the 330th step (i.e., 3300s), which is consistent with the distribution of traffic flow at the two intersections. This indicates that the hyper-action network can dynamically adjust the importance of the value function based on different environments, thereby taking into account the preferences between intersections.

![](https://cdn.mathpix.com/cropped/8b29a15c-e1dd-45ec-8152-bbe3ac18c865-23.jpg?height=1070&width=1360&top_left_y=428&top_left_x=378)
Figure 6: Effectiveness of hyper-action in HAMH-PPO (dataset: $D_{\text {Jinan } 1}$ ).

5.7. Ablation Study (RQ3)
5.7.1. The effectiveness of the components

The hyper-action proposed in this paper is used to capture the preferences of intersections, while entropy is employed to ensure more even updates of the value function, to facilitate effective learning for all value functions. To validate the effectiveness of the hyper-action and weight entropy, we conducted ablation experiments with all methods sharing agent parameters. Our algorithm is PPO+hyper+Entrony, where PPO+hyper contains only hyper-action network. From Fig. 7, it can be observed that adding hyper-action network and weight entropy produces the best performance and has a faster rate of convergence.
5.7.2. The effectiveness of the dimensions in hyper-action

To further verify the influence of the hyper-action dimension, we set the value functions in different dimensions to compare the training results. Considering the

![](https://cdn.mathpix.com/cropped/8b29a15c-e1dd-45ec-8152-bbe3ac18c865-24.jpg?height=498&width=1324&top_left_y=441&top_left_x=400)
Figure 7: Learning dynamics of PPO+hyper+Entrony, PPO+hyper and PPO in two traffic flow distributions.

complexity of the collaborative scenarios is directly influenced by traffic density, we selected datasets 1 and 2 for the Jinan road network, which feature heavy traffic flows. In Fig. 8(a), we calculate the travel time when different value function counts converged for three traffic flow distributions in two traffic environments. The line graph represents the average of three training results, and the orange line in the box denotes the median. The experimental results indicate that the dimension of hyper-action (or size of candidate values in the multi-head critic) has the best effect around 32. Too few candidate values prevent HAMH-PPO from fully representing the individual characteristics of each intersection, resulting in inaccurate value estimation. Conversely, the features of the intersection are excessively represented with too many value functions, resulting in interference.

### 5.7.3. Comparison of neural network parameter scale

Our algorithm combines the advantages of shared and non-shared parameter algorithms. Parameter sharing can improve model training efficiency but cannot consider the preferences of each intersection. Non-parameter sharing trains a set of parameters for each agent, and the parameter scale will be very large when there are many intersections in the environment. Our algorithm retains the advantages of parameter sharing and discards its disadvantages, to achieve good results even with a smaller scale of neuron network. We compared the performance of five reinforcement learning-based methods at four different parameter scales. As shown in Fig. 8(b), our algorithm performs the best under all four scales of networks. Especially when the parameter scale is 1000, HAMH-PPO has achieved the effect that other algorithms cannot achieve. Additionally, it can be observed

![](https://cdn.mathpix.com/cropped/8b29a15c-e1dd-45ec-8152-bbe3ac18c865-25.jpg?height=584&width=1378&top_left_y=441&top_left_x=371)
Figure 8: Experimental comparisons of algorithms in the dimensions of hyper-action and neural network parameter scale.

that when the parameter scale is small, all algorithms fail to explore the best policy due to the neural network's inability to represent the features of the intersection fully. As the number of neural network parameters increases, the performance of shared parameter algorithms (HAMH-PPO, Colight, MPlight) initially improves and then tends to be stable. The performance of HAMH-PPO decreases when the number of parameters is very large, which we consider to be a problem of overfitting. Increasing the weight entropy coefficient can appropriately alleviate the overfitting of the neural network.

## 6. Conlcusion

The Hyper-Action Multi-Head Proximal Policy Optimization (HAMH-PPO) algorithm proposed in this paper offers an effective solution for traffic signal control in large-scale intersection scenarios. By introducing the concepts of hyperaction and multi-value estimation, HAMH-PPO achieves personalized policy learning for intersections with non-independent and identically distributed (non-iid) observational distributions, while maintaining efficient parameter sharing. Experimental results demonstrate that HAMH-PPO enhances traffic efficiency while ensuring efficient training. Leveraging hyper-action from the HA-Actor, HAMH-PPO can learn preferential policies without increasing the number of network parameters, thus better accommodating the specific needs of different intersections. Furthermore, the critic network integrated with multi-value estimation provides a
more accurate assessment of the average travel time for each intersection, further improving the performance of the policies. By efficiently sharing parameters and learning personalized policies, the number of parameters is significantly reduced thus lowering deployment costs and enhancing the feasibility and efficiency of the algorithm in practical applications.

In the future, we will continue to study how to further enrich the information encompassed in hyper-action, which can take the form of communication with other intersections or predictions of the overall traffic state. The goal is to provide a more comprehensive and detailed description of traffic conditions so that more efficient cooperation among agents can be achieved.

## Acknowledgments

This work was supported by the National Natural Science Foundation of China under Grant 62376048, the Shandong Provincial Natural Science Foundation, China under Grant ZR2022LZH002, and the Fundamental Research Funds for the Central Universities under Grant 3132024250.

## References

[1] H. Ge, D. Gao, L. Sun, Y. Hou, C. Yu, Y. Wang, G. Tan, Multi-agent transfer reinforcement learning with multi-view encoder for adaptive traffic signal control, IEEE Transactions on Intelligent Transportation Systems 23 (2021) 12572-12587.
[2] L. Qi, Y. Sun, W. Luan, Large-scale traffic signal control based on multiagent q-learning and pressure, IEEE Access 12 (2024) 1092-1101.
[3] Q. Wu, L. Zhang, J. Shen, L. Lü, B. Du, J. Wu, Efficient pressure: Improving efficiency for signalized intersections, CoRR abs/2112.02336 (2021).
[4] B. Xu, Y. Wang, Z. Wang, H. Jia, Z. Lu, Hierarchically and cooperatively learning traffic signal control, in: Proceedings of the AAAI conference on artificial intelligence, volume 35, 2021, pp. 669-677.
[5] M. Abdoos, A. L. Bazzan, Hierarchical traffic signal optimization using reinforcement learning and traffic prediction with long-short term memory, Expert Systems with Applications 171 (2021) 114580.

[6] J. Shen, J. Hu, Q. Zhao, W. Rao, Heterogeneous traffic intersections control design based on reinforcement learning, IET Intelligent Transport Systems (2023) 1-17.
[7] Y. Liu, G. Luo, Q. Yuan, J. Li, L. Jin, B. Chen, R. Pan, Gplight: grouped multi-agent reinforcement learning for large-scale traffic signal control, in: Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence, 2023, pp. 199-207.
[8] F. Christianos, G. Papoudakis, M. A. Rahman, S. V. Albrecht, Scaling multiagent reinforcement learning with selective parameter sharing, in: International Conference on Machine Learning, PMLR, 2021, pp. 1989-1998.
[9] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, Z. Li, Colight: Learning network-level cooperation for traffic signal control, in: Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1913-1922.
[10] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, Z. Li, Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control, in: Proceedings of the AAAI conference on artificial intelligence, volume 34, 2020, pp. 3414-3421.
[11] C. Zhang, Y. Tian, Z. Zhang, W. Xue, X. Xie, T. Yang, X. Ge, R. Chen, Neighborhood cooperative multiagent reinforcement learning for adaptive traffic signal control in epidemic regions, IEEE Transactions on Intelligent Transportation Systems 23 (2022) 25157-25168.
[12] T. Chu, J. Wang, L. Codecà, Z. Li, Multi-agent deep reinforcement learning for large-scale traffic signal control, IEEE Transactions on Intelligent Transportation Systems 21 (2019) 1086-1095.
[13] S. Liu, Y. Zhou, J. Song, T. Zheng, K. Chen, T. Zhu, Z. Feng, M. Song, Contrastive identity-aware learning for multi-agent value decomposition, in: Proceedings of the AAAI Conference on Artificial Intelligence, volume 37, 2023, pp. 11595-11603.
[14] J. Ma, F. Wu, Feudal multi-agent deep reinforcement learning for traffic signal control, in: Proceedings of the 19th International Conference on Autonomous Agents and Multiagent Systems (AAMAS), 2020, pp. 816-824.

[15] Y. Zang, J. He, K. Li, H. Fu, Q. Fu, J. Xing, J. Cheng, Automatic grouping for efficient cooperative multi-agent reinforcement learning, Proceedings of the 37th International Conference on Neural Information Processing Systems 36 (2024).
[16] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, Proximal policy optimization algorithms, arXiv preprint arXiv:1707.06347 (2017).
[17] S. P. Karimireddy, S. Kale, M. Mohri, S. Reddi, S. Stich, A. T. Suresh, SCAFFOLD: Stochastic controlled averaging for federated learning, in: Proceedings of the 37th International Conference on Machine Learning, volume 119, 2020, pp. 5132-5143.
[18] J. Chung, Ç. Gülçehre, K. Cho, Y. Bengio, Empirical evaluation of gated recurrent neural networks on sequence modeling, CoRR abs/1412.3555 (2014).
[19] H. Wei, G. Zheng, H. Yao, Z. Li, Intellilight: A reinforcement learning approach for intelligent traffic light control, in: Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2018, pp. 2496-2505.
[20] P. Velickovic, G. Cucurull, A. Casanova, A. Romero, P. Lio, Y. Bengio, et al., Graph attention networks, stat 1050 (2017) 10-48550.
[21] Z. Fang, F. Zhang, T. Wang, X. Lian, M. Chen, Monitorlight: Reinforcement learning-based traffic signal control using mixed pressure monitoring, in: Proceedings of the 31st ACM International Conference on Information \& Knowledge Management, 2022, pp. 478-487.
[22] H. Huang, Z. Hu, Z. Lu, X. Wen, Network-scale traffic signal control via multiagent reinforcement learning with deep spatiotemporal attentive network, IEEE transactions on cybernetics 53 (2021) 262-274.
[23] Y. Wang, T. Xu, X. Niu, C. Tan, E. Chen, H. Xiong, Stmarl: A spatiotemporal multi-agent reinforcement learning approach for cooperative traffic light control, IEEE Transactions on Mobile Computing 21 (2020) 2228-2242.

[24] L. Yan, L. Zhu, K. Song, Z. Yuan, Y. Yan, Y. Tang, C. Peng, Graph cooperation deep reinforcement learning for ecological urban traffic signal control, Applied Intelligence 53 (2023) 6248-6265.
[25] F.-X. Devailly, D. Larocque, L. Charlin, Ig-rl: Inductive graph reinforcement learning for massive-scale traffic signal control, IEEE Transactions on Intelligent Transportation Systems 23 (2021) 7496-7507.
[26] W. Hamilton, Z. Ying, J. Leskovec, Inductive representation learning on large graphs, Advances in neural information processing systems 30 (2017) 1024-1034.
[27] S. Yang, B. Yang, Z. Kang, L. Deng, Ihg-ma: Inductive heterogeneous graph multi-agent reinforcement learning for multi-intersection traffic signal control, Neural networks 139 (2021) 265-277.
[28] W. Chen, S. Yang, W. Li, Y. Hu, X. Liu, Y. Gao, Learning multi-intersection traffic signal control via coevolutionary multi-agent reinforcement learning, IEEE Transactions on Intelligent Transportation Systems (2024) 1-17.
[29] H. Mukhtar, A. Afzal, S. Alahmari, S. Yonbawi, Ccgn: Centralized collaborative graphical transformer multi-agent reinforcement learning for multiintersection signal free-corridor, Neural networks 166 (2023) 396-409.
[30] S. Yang, B. Yang, Z. Zeng, Z. Kang, Causal inference multi-agent reinforcement learning for traffic signal control, Information Fusion 94 (2023) 243-256.
[31] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, Z. Li, Presslight: Learning max pressure control to coordinate traffic signals in arterial network, in: Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining, 2019, pp. 1290-1298.
[32] C. Zhang, S. Jin, W. Xue, X. Xie, S. Chen, R. Chen, Independent reinforcement learning for weakly cooperative multiagent traffic control problem, IEEE Transactions on Vehicular Technology 70 (2021) 7426-7436.
[33] D. A. Feiye Zhang, Qingyu Yang, A leader-following paradigm based deep reinforcement learning method for multi-agent cooperation games, in: Neural Networks, volume 156, 2022, pp. 1-12.
[34] J. Schulman, P. Moritz, S. Levine, M. I. Jordan, P. Abbeel, High-dimensional continuous control using generalized advantage estimation, in: 4th International Conference on Learning Representations, 2016.
[35] P. Koonce, L. Rodegerdts, K. Lee, S. Quayle, S. Beaird, C. Braud, J. Bonneson, P. Tarnoff, T. Ii, Traffic signal timing manual. (2008).
[36] P. Varaiya, The Max-Pressure Controller for Arbitrary Networks of Signalized Intersections, 2013, p. 27-66.
[37] G. Zheng, Y. Xiong, X. Zang, J. Feng, H. Wei, H. Zhang, Y. Li, K. Xu, Z. Li, Learning phase competition for traffic signal control, in: Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1963-1972.


[^0]:    *corresponding author. E-mail: chenvy@dlmu.edu.cn
    **corresponding author. E-mail: izfree@dlmu.edu.cn

