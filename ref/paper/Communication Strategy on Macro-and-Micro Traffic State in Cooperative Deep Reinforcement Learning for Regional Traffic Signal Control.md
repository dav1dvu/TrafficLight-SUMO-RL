# Communication Strategy on Macro-and-Micro Traffic State in Cooperative Deep Reinforcement Learning for Regional Traffic Signal Control 

Hankang Gu, Shangbo Wang Member, IEEE, Dongyao Jia, Member, IEEE, Yuli Zhang, Yanrong Luo, Guoqiang Mao, Fellow, IEEE, Jianping Wang, Fellow, IEEE, Eng Gee Lim, Senior Member, IEEE


#### Abstract

Adaptive Traffic Signal Control (ATSC) has become a popular research topic in intelligent transportation systems. Regional Traffic Signal Control (RTSC) using the Multi-agent Deep Reinforcement Learning (MADRL) technique has become a promising approach for ATSC due to its ability to achieve the optimum trade-off between scalability and optimality. Most existing RTSC approaches partition a traffic network into several disjoint regions, followed by applying centralized reinforcement learning techniques to each region. However, the pursuit of cooperation among RTSC agents still remains an open issue and no communication strategy for RTSC agents has been investigated. In this paper, we propose communication strategies to capture the correlation of micro-traffic states among lanes and the correlation of macro-traffic states among intersections. We first justify the evolution equation of the RTSC process is Markovian via a system of store-and-forward queues. Next, based on the evolution equation, we propose two GAT-Aggregated (GA2) communication modules-GA2-Naive and GA2-Aug to extract both intra-region and inter-region correlations between macro and micro traffic states. While GA2-Naive only considers the movements at each intersection, GA2-Aug also considers the lane-changing behavior of vehicles. Two proposed communication modules are then aggregated into two existing novel RTSC frameworks-RegionLight and Regional-DRL. Experimental results demonstrate that both GA2-Naive and GA2-Aug effectively improve the performance of existing RTSC frameworks under both real and synthetic scenarios. Hyperparameter testing also reveals the robustness and potential of our communication modules in large-scale traffic networks.


Index Terms-Adaptive Regional Traffic Signal Control, Cooperative Multi-agent Deep Reinforcement Learning, Communication Strategy

## I. Introduction

Hankang Gu is with the School of Advanced Technology, Xi'an JiaotongLiverpool University, Suzhou 215123, China, also with the Department of Computer Science, University of Liverpool, L69 3GJ Liverpool, U.K.(email: Hankang.Gu16@student.xjtlu.edu.cn)

Shangbo Wang is with the Department of Engineering and Design, University of Sussex, BN1 9RH Brighton, U.K. (e-mail: shangbo.wang@sussex.ac.uk)

Dongyao Jia and Yuli Zhang are with the School of Advanced Technology, Yanrong Luo is with International Business School Suzhou, Xi'an Jiaotong-Liverpool University, Suzhou 215123, China, (e-mail: Dongyao.Jia@xjtlu.edu.cn; \{Yuli.Zhang20, Yanrong.Luo21\}@student.xjtlu.edu.cn)

Guoqiang Mao is with the ISN State Key Lab, Xidian University, Xi'an 710126, China (email:gqmao@xidian.edu.cn)

Jianping Wang is with the Department of Computer Science, City University of Hong Kong, Kowloon, Hong Kong SAR, China, and City University of Hong Kong Shenzhen Research Institute. (e-mail: jianwang@cityu.edu.hk)

WITH rapid urbanization and population growth in recent years, traffic congestion is becoming a prominent issue agitating all participants in the transportation system [1], [2]. The alleviation of traffic congestion brings both economic and environmental benefits [3]-[5]. Motivated by the urgent need, intelligent transportation systems have been widely studied to improve transportation efficiency by exploring optimal traffic flow control and optimal traffic signal control (TSC). TSC is a promising and cost-efficient approach where the vehicles' movements at each intersection are managed by traffic signals [6]. Conventional TSC techniques such as GreenWave [7] and Maxband [8] focus on rule-based control strategies which usually cast predefined assumptions on expected travel speeds or traffic cycle lengths [9]. However, traffic dynamics in real scenarios are much more complex. Consequently, conventional TSC techniques have limitations in adapting to these complicated conditions [10].

The recent rapid development of model-free deep reinforcement learning (DRL) techniques, which can adapt to large high dimensional states, has demonstrated significant potential in various research areas, including autonomous driving [11] and cyber security [12]. The agent of the DRL technique makes sequential decisions in the Markov decision process (MDP) through a trial-and-error procedure [13], [14]. Singleagent reinforcement learning (RL) techniques have been applied to scenarios involving either one isolated intersection or several connected intersections [15]-[17]. These completely centralized RL techniques exhibit a good convergence rate in small-scale traffic networks. However, as the scale of the traffic networks increases, the growth of traffic state space and joint action space becomes exponential, making the search for a joint optimal policy for all signals computationally impractical [6].

To alleviate the scalability issue of completely centralized RL techniques, multi-agent deep reinforcement learning (MADRL) techniques have been proposed and studied by numerous researchers [6], [9], [18]-[21]. Most existing MADRL techniques apply completely decentralized strategies in which one agent is assigned to control one specific intersection. The optimal joint action for the entire traffic network is the union of the optimal actions for each agent. Although the scalability issue in MADRL is alleviated, the environment becomes nonstationary due to the intricate interactions between agents [22]. Independent RL (IRL) agents even face theoretical convergence failure because each agent maximizes only its own
rewards without considering the impact on other agents [23]. To foster cooperation among agents, various communication and coordination strategies are examined. This involves either the exchange of information between agents or the pursuit of an optimal joint action facilitated by coordinators [24]-[26]. Nonetheless, certain cooperative agents fail to converge when the number of agents becomes substantial [27].

To balance scalability and optimality, regional traffic signal control (RTSC) is a compromised method typically involving two stages [28]-[30]. The first stage partitions a large network into several disjoint smaller regions, each comprising a set of intersections. One straightforward way is to partition the traffic network into several fixed-shape regions [29]. However, fixed-shape regions lack adaptability. The regions in [28] are partitioned by grouping intersections with internal strong traffic density dynamically and the regions in [30] are partitioned by only constraining the topology of each region. After the network is partitioned, a centralized DRL technique is applied to control each region. While Regional-DRL (RDRL) [29] and RegionLight [30] continue to utilize decentralized independent agents, cooperative deep reinforcement learning framework (Coder) implements a decentralized-to-centralized coordinator to estimate the global Q-value for the entire traffic network [29]. The regional control methods have successfully converged and identified globally optimal actions in large-scale traffic networks, managing up to 24 intersections [29] and up to 48 intersections [30]. However, current regional control methods still exhibit the following limitations:

- The model-free DRL agent interacts with the environment through trial-and-error procedures. Thus, modeling the nature of the environment as one MDP is crucial for the agent's convergence and performance. The assumption of MDP for an isolated intersection was justified in [31] using a store-and-forward model [32]. If the agent is assigned to control a region of signals, it has to consider the interactions among signals either inside the region (intra-region) or outside the regions (inter-region). However, the characterization of RTSC as the MDP has not yet been formally justified.
- The development of cooperative regional signal control agents still faces a great challenge. One global coordinator is utilized to develop cooperative regional signal control agents by estimating the global Q-value [29]. However, searching for the optimal joint global action necessitates multiple rounds of estimations on different combinations of regional sub-optimal actions, and the convergence of the global coordinator is not yet guaranteed. Unlike coordination strategies, communication strategies enable agents to exchange specific information, thereby alleviating non-stationarity. However, no communication strategy between RTSC agents has yet been studied.

To enhance cooperation among regional control agents, we first justify that the signal regional control process can be modeled as a Markov chain through a system of store-andforward queueing models. Then, based on the evolution pattern of the Markov chain, we utilize the graph attention layer(GAT) to capture the correlations between different regions, considering both macro and micro traffic states. More specifically, our main contributions are listed as follows:

1) In traffic networks, vehicles transit between lanes, moving from one incoming lane to one designated outgoing lane at each intersection. Once in an outgoing lane, vehicles can shift to any adjacent lanes. To characterize these traffic flow dynamics, we define both the movement matrix and the routing proportion matrix. Subsequently, we formulate the updating equation for the signal regional control process using a system of store-and-forward queuing models, and we demonstrate that the updating equation exhibits the Markov property.
2) Based on the updating equation of the RTSC process, we further propose two novel communication modules -GA2-Naive and GA2-Augmented (GA2-Aug) that capture the correlations of lane-level micro-traffic states and those of intersection-level macro-traffic states. The micro-traffic state is the number of vehicles within each lane segmentation. The macro-traffic state is the number of moving and waiting vehicles on lanes. Then, we utilize GAT to aggregate micro and macro traffic states. More specifically, in Naive-GA2, the micro-traffic state is aggregated by involving the movement matrix, and the macro-traffic state is aggregated by involving adjacency between intersections. Additionally, the lane-changing behavior of vehicles is involved by using adjacency between lanes in Augmented-GA2. Finally, we aggregate two proposed communication modules with RegionLight and R-DRL frameworks.
3) We evaluate our model on 4 × 4 and 16 × 3 grid traffic networks with both real and synthetic traffic flows. Empirical results show that the proposed communication modules improve the performance of RTSC models. We further examine the stability of our model by using different hyper-parameter settings, typically on the number of multi-attention heads in the GAT and the number of cells in lane segmentations.

The rest of the paper is organized as follows: Section II reviews the related work on communication and coordination strategies for MADRL-based TSC models. Section III introduces the background of TSC and MADRL. Section IV presents the formal justification of the Markov decision process (MDP) in the regional signal control process. Section V describes the communication strategy developed based on the evolution equation formulated in the previous section. Section VI outlines the experimental setup and discusses our findings. Finally, Section VII summarizes the paper.

## II. Related Work

In this section, we mainly review the related work on cooperative MADRL-based TSC models that apply either communication or coordination strategies. We exclude IRL methods because they encounter convergence problems due to the non-stationary issue.

## A. Communication Strategy

We review the related work on communication strategies, focusing primarily on three aspects: who to exchange with, what information to exchange, and how to exchange it.

One straightforward approach is to augment the observation of one agent by concatenating it with the observations of its neighboring agents [33]. In contrast, some studies discriminate the contributions of neighboring agents by augmenting observations with weighted values. Zhang et al. extended Hysteretic DQN (HDQN) [34] to neighborhood cooperative hysteretic DQN (NC-HDQN) by considering the correlation between two neighboring intersections [20]. In their work, the observation of one intersection is concatenated with the observation of its neighboring intersections, weighted by correlation degree. They further proposed a rule-based method, namely empirical NC-HDQN (ENC-HDQN), and a Pearson-correlationcoefficient-based method, namely Pearson NC-HDQN (PNC-HDQN). In ENC-HDQN, the correlation degree is defined based on the number of waiting vehicles between two intersections with a pre-defined threshold. In contrast, PHC-HDQN collects the short-term reward trajectories for each agent and then applies the Pearson method to compute the correlations between neighboring intersections.

Instead of concatenating neighboring information directly to local observation, the following studies encode neighboring information through neural networks. CoLight utilizes a stack of GAT to embed the observation of each agent by incorporating a dynamically weighted average of the observations from its neighboring agents [35]. Zhou et al. proposed Multiagent Incentive Communication Deep Reinforcement Learning (MICDRL) to enable agents to create customized messages [36]. MICDRL utilizes a multivariate Gaussian distribution (MGD) to infer other agents' actions based on their local information. The local Q-value is then combined with the weighted messages from neighboring agents, which are computed using the MGD. Similarly, Mess-Net was proposed in Information Exchange Deep Q-Network (IEDQN) to facilitate information exchange among all agents [37]. In this approach, the current timestep observation and the previous timestep Q-value for each agent are first concatenated and embedded as local information. Then, the local information from all agents is concatenated and embedded centrally as a message block. This message block is subsequently divided into several message vectors, evenly allocated to all agents. Finally, each agent predicts its Q-value based on its observation and the corresponding message vector.

To further enhance communication, the following studies further exchange local policies or historical information. In [38], the actor-critic agent considers its neighboring agents' observations and their policies. Spatialtemporal correlations between agents are considered in NeurComm [39]. At each time step, the observations, historical hidden states, and previous timestep policies of the agent and its neighboring agents are merged and embedded as current hidden states. The spatiotemporal hidden state is then used to predict the state value. Zhang et al. proposed the off-policy Nash deep Q-network (OPNDQN) which utilizes a fictitious play ap- proach to increase the local agent's rewards without reducing those of its neighborhood [26]. The agents in OPNDQN exchange actions and OPNDQN also facilitates reaching a Nash equilibrium. The agents in [18] exchange information with their neighboring agents by determining the corresponding distances and utilizing mix-encoders to aggregate messages.

## B. Coordination Strategy

Apart from communication strategies, many researchers have studied the nature of the interactions between agents and proposed various coordination strategies to choose global joint action. Some studies assume the global Q-value of joint action is the sum of the Q-value of each local action. The maxplus algorithm and transfer planning are applied to optimize the joint global action based on factorized global Q-value [40]. Lee et al. proposed a more straightforward method for computing the global Q-value [41]. In their approach, the Q-values of all possible joint actions are first calculated by summing all local Q-values. The optimal joint action is then identified as the one with the highest global Q-value.

Another common strategy is to utilize one parameterized global coordinator to evaluate the global Q-value for global joint action, allowing for more flexible assumptions. Li et al. proposed an Adaptive Multi-agent Deep Mixed Reinforcement Learning (AMDMRL) model using a mixed state-action value function inspired by QMIX [42] [18]. The mixed state-action value assumes all agents contribute positively to the global Q-value, implying that there is no competition between these agents. Cooperative deep reinforcement learning (Coder) is proposed to take the last hidden layers of all agents and predict the global Q-value without the above assumptions [29]. Meanwhile, the Coder initially collects several local suboptimal actions proposed by agents and then estimates the global Q-values of different combinations of these proposed actions through an Iterative Action Search process.

## III. Preliminaries

## A. TSC

A traffic network is defined as a directed graph $\mathcal{G}=(\mathcal{V}, \mathcal{E})$ where $v \in \mathcal{V}$ represents an intersection and $e_{v u}=(v, u) \in \mathcal{E}$ represents the adjacency between two intersections and an approach connects two intersections. Among all intersections $\mathcal{V}=\left\{\mathcal{V}_{\text {internal }} \cup \mathcal{V}_{\text {external }}\right\}, \mathcal{V}_{\text {internal }}$ stands for the intersection whose traffic signals are considered to be controlled and $\mathcal{V}_{\text {external }}$ can be seen as sinks or sources of traffic flows. Approaches are further categorized into three types based on the type of the starting and ending intersections. If the starting intersection is external, then the approach is an entry approach in $\mathcal{E}_{\text {entry }}$. If the ending intersection is external, then the approach is an exit approach in $\mathcal{E}_{\text {exit }}$. If both the starting and ending intersections are internal, then the approach is an internal approach in $\mathcal{E}_{\text {internal }}$. The neighborhood of intersection $v$ is denoted as $N B_{v}=\left\{u \mid(v, u) \in \mathcal{E}_{\text {internal }}\right\}$.

An approach $e_{v u}$ serves as the incoming route where vehicles enter intersection $u$ and as the outgoing route where vehicles exit intersection $v$. Each approach $e$ includes multiple lanes, referred to as $L[e]$. All lanes on the same approach are

![](https://cdn.mathpix.com/cropped/846b417d-82f0-4ddf-ba17-8708d8d621e9-04.jpg?height=455&width=853&top_left_y=213&top_left_x=191)
Fig. 1. Isolated Intersection and Phase Configuration

TABLE I
Notion Table
| $\mathcal{V}$ | set of all intersections |
| :--- | :--- |
| $\mathcal{E}$ | set of all approaches |
| $N B_{v}$ | neighborhood intersections of $v$ |
| $I n_{v}$ | set of all incoming lanes of intersection $v$ |
| Out $_{v}$ | set of all outgoing lanes of intersection $v$ |
| $x(l, m)$ | number of vehicles leaving $l$ to $m$ |
| $x(l)$ | number of vehicles on lane $l$ |
| $c(l)$ | discharging rate of lane $l$ |
| $a(l)$ | 1 if the signal for lane ( $l$ ) is green;0 otherwise |
| $r\left(l, l^{\prime}\right)$ | routing proportion from lane $l$ to its adjacent lane $l^{\prime}$ |


adjacent lanes. Then, we have incoming and outgoing lanes corresponding to different approaches. In ${ }_{v}$ denotes the set of incoming lanes of intersection $v$ and $O u t_{v}$ denotes the set of outgoing lanes of intersection $v$. Then, all incoming lanes of the traffic network is $\mathcal{L}_{i n}=\cup_{v \in \mathcal{V}_{i n t e r n a l}} I n_{v}$.

A traffic movement $(l, m)$ at intersection $v$ is defined as a pair of one incoming lane $l \in I n_{v}$ and one outgoing lane $m \in$ Out $_{v}$. A phase is a set of permitted or restricted traffic movements. As illustrated right side in Fig. 1, one intersection has four phases which are North-South Straight (NS), North-South Left-turn (NSL), East-West Straight (EW), and East-West Left-turn (EWL); right-turn movements are always permitted.

## B. Markov Grame Framework and Q-Learning

The multi-agent reinforcement learning problem is typically modeled as a Markov Game (MG) [43], defined as a tuple $\langle\mathcal{N}, \mathcal{S}, \mathcal{O}, \mathcal{A}, R, P, \gamma\rangle$ where $\mathcal{N}$ represents the set of agents, $\mathcal{S}$ denotes the state space, $\mathcal{O}=\left\{\mathcal{O}_{1}, \ldots, \mathcal{O}_{|\mathcal{N}|}\right\}$ denotes the space of local observations for each individual agent $i$ and each local observation is generated partially from $\mathcal{S}$, $\mathcal{A}=\left\{\mathcal{A}_{1}, \ldots, \mathcal{A}_{|\mathcal{N}|}\right\}$ denotes the set of joint action space. The local reward function $R_{i} \in R: \mathcal{O} \times \mathcal{A} \rightarrow \mathbb{R}$ maps a pair of observation and joint action to a real number. The transition probability $P: \mathcal{S} \times \mathcal{A} \times \mathcal{S} \rightarrow[0,1]$ assigns a probability to each state-joint action-state transition. $\gamma$ denotes the reward discounted factor which manages the trade-off between immediate and future rewards.

Each agent $i$ in MG has its own policy $\pi_{i}: \mathcal{O}_{i} \times \mathcal{A}_{i} \rightarrow[0,1]$ indicating the probability distribution of its action over the observation of agent $i$. Each agent tries to maximize its own expected cumulative reward, i.e., the state value function

$$
V\left(o_{i}\right)=\mathbb{E}_{\pi_{i}}\left[\sum_{k=0}^{\infty} \gamma^{k} r_{i, t+k} \mid o_{i, t}=o_{i}\right]
$$

and the Q-value function

$$
\left.Q\left(o_{i}, a_{i}\right)=\mathbb{E}_{\pi_{i}}\left[\sum_{k=0}^{\infty} \gamma^{k} r_{i, t+k} \mid o_{i, t}=o_{i}, a_{i, t}=a_{i}\right)\right]
$$

Traditional tabular Q-learning method stores Q-value in a table [44]. However, for some complicated problems with large state space and action space, tabular Q-learning becomes computationally impractical. Deep Q-network (DQN) utilizes a neural network to approximate Q-value and utilizes gradient descent to update the parameters [14]. The loss function for DQN is

$$
L\left(\theta_{i}\right)=\mathbb{E}_{\left(o_{i, t}, a_{i, t}, r_{i_{t}}, o_{i, t+1}\right) \sim D}\left[\left(y_{i, t}-Q\left(o_{i, t}, a_{i, t} ; \theta_{i}\right)\right)^{2}\right]
$$

where

$$
y_{i, t}=r_{i, t}+\gamma \max _{a^{\prime}} Q\left(o_{i, t+1}, a^{\prime} ; \theta_{i}^{-}\right)
$$

$\theta_{i}$ denotes the parameter of DQN, $\theta_{i}^{-}$denotes the parameter of the target DQN and $D$ is the experience buffer.

## C. GAT

The GAT was proposed to capture hidden features for data in the forms of graphs [45]. The input of the single-head GAT is a set of features with nodal structure, $\mathbf{h}=\left\{h_{1}, h_{2}, \ldots, h_{N}\right\}$, $h_{i} \in \mathbb{R}^{F}$, where $N$ is the number of nodes and $F$ is the number of features in each node. The output of the layer is a set of node features, $\mathbf{h}^{\prime}=\left\{h_{1}^{\prime}, h_{2}^{\prime}, \ldots, h_{N}^{\prime}\right\}, h_{i}^{\prime} \in \mathbf{R}^{F^{\prime}}$. The first step is to compute the correlated importance coefficients $\mathbf{E} \in \mathbb{R}^{N \times N}$ between nodes by embedding the input features into a higher dimension using a shared weight matrix $\mathbf{W} \in \mathbb{R}^{F^{\prime} \times F}$ followed by a self-attention mechanism, i.e.,

$$
e_{i j}=\operatorname{LeakyReLU}\left(a^{T}\left[\mathbf{W} h_{i} \| \mathbf{W} h_{j}\right]\right)
$$

where $a \in \mathbb{R}^{2 F^{\prime}}$ and || is the concatenation operation. Next, a masked attention mechanism is applied to allow each node only to consider the importance coefficients among its neighboring node. The selected importance coefficients are then normalized by the softmax function

$$
\alpha=\exp (\mathbf{E}) \oslash(\exp (\mathbf{E}) \cdot \mathbf{M})
$$

where $\varnothing$ is the element-wise division operation between matrices and M is the adjacent matrix of these nodes, i.e.,

$$
\mathbf{M}_{i j}= \begin{cases}1 & i \text { and } j \text { are neighbourhoods } \\ 0 & \text { otherwise }\end{cases}
$$

. Once we have normalized importance coefficients, the final hidden feature of each node is a weighted linear combination of the embedded features of its neighboring nodes, i.e.,

$$
h_{i}^{\prime}=\sum_{j \in N_{i}} \alpha_{i j} \mathbf{W} h_{j}
$$

where $N_{i}$ is the neighborhood of node $i$. However, the single-head GAT could be unstable in certain circumstances.

![](https://cdn.mathpix.com/cropped/846b417d-82f0-4ddf-ba17-8708d8d621e9-05.jpg?height=488&width=1742&top_left_y=221&top_left_x=189)
Fig. 2. An arbitrary traffic network with external intersections (cycles with dash line) and internal intersections (cycles with solid line). Intersections of the current region $\mathcal{W}$ are filled with yellow and intersections outside the current region are filled with gray. Intersections that are not adjacent to $\mathcal{W}$ are omitted for simplicity. Red arrows in (b), (c), and (d) describe specific interactions in three scenarios.

Therefore, the multi-head GAT is introduced to stabilize the learning process. Compared to single-head attention, multihead attention applies $K$ independent attention mechanism with $K$ independent pairs of $a^{k}$ and $\mathbf{W}^{k}$ involved. The input of the multi-head attention layer remains unchanged while the output of that is a concatenation of each single-head attention's results, i.e.,

$$
h_{i}^{\prime}=\|_{k=1}^{K} \sum_{j \in N_{i}} \alpha_{i j}^{k} \mathbf{W}^{k} h_{j}
$$

and $h_{i}^{\prime} \in \mathbb{R}^{K F^{\prime}}$. To conclude, the whole process of the multihead attention layer is denoted as

$$
\mathbf{h}^{\prime}=\operatorname{GAT}(\mathbf{h}, M)
$$

where $M$ is the neighborhood matrix for mask attention

## IV. Markovian Property of RL-based Regional Traffic Signal Control Process

A store-and-forward queueing network model is proposed to model the transition of the state of a single intersection and is used to prove such transition satisfies the property of Markov chain [31], [32]. We first revisit the single intersection queueing network model by specifying lane-to-lane movements and adjacency lanes. Then, we extend the queueing network model to a group of intersections.

## A. Single Traffic Signal Control Modeling

For internal intersection $v \in \mathcal{V}_{\text {internal }}$ and its incoming lane $l$, the number of vehicles leaving $l$ to an outgoing lane $m$ at the beginning of period $t$ is denoted as $x^{t}(l, m)$. For simplicity, we omit $m$ as each lane $l$ has one unique downstream lane. Two variables independent of $x^{t}(l)$ are defined follows:

- Routing proportion $r^{t}\left(l, l^{\prime}\right)$ : After a vehicle enters an incoming lane, it can either stay or change to an adjacent lane for the next movement. Therefore, for an incoming lane $l$, a non-negative i.i.d random variable $r\left(l, l^{\prime}\right)$ denotes the proportion of the entering vehicles that move to lane $l^{\prime}$ from lane $l$. The sum of routing proportion from $l$ toall lanes on approach $e$ which $l$ belongs to is 1, i.e., $\sum_{l^{\prime}} r^{t}\left(l, l^{\prime}\right)=1$.
- Discharging rate $c^{t}(l, m)$ : For each movement $(l, m)$, a non-negative i.i.d random variable $c^{t}(l, m)$ denotes the queue discharging rate and is bounded by saturation flow rate.

The transition of $x(l)$ in period ( $t, t+1$ ) involves both entering and leaving vehicles. Entered vehicles are contributed directly by vehicles of the movements from the upstream intersections or by vehicles moved from adjacent lanes. Leaving vehicles will move to lane $m$ if movement $(l, m)$ is permitted, i.e., $a(l)=1$. The queue update equation for an internal lane $l$ on one internal approach $e$ is formulated as follows:

$$
+\sum_{l^{\prime} \in \text { Lane }[e]} \min \left\{c^{t}\left(k^{\prime}, l^{\prime}\right) \cdot a^{t}\left(k^{\prime}\right), x^{t}\left(k^{\prime}, l^{\prime}\right)\right\} \cdot r\left(l^{\prime}, l\right)
$$

where $\operatorname{wave}(m)$ is the current number of vehicles on lane $m$ and $\operatorname{wave}_{\text {max }}(m)$ is the capacity of lane $m$. The second term (Eq. 12) represents the movements of vehicles expected to enter lane $l$. For each lane $l^{\prime}$ including lane $l$ on incoming approach $e$, there are up to $c\left(k^{\prime}, l^{\prime}\right)$ vehicles enter if $a^{t}\left(k^{\prime}\right)=$ 1. Then, the proportion $r\left(l^{\prime}, l\right)$ of vehicles will finally move to lane $l$. The third term (Eq. 13) represents the movements of vehicles expected to leave lane $l$ where two conditions must be satisfied. The first condition is that the signal allows the vehicle to pass through the intersection which is $a^{t}(l)=1$ and the second condition is its downstream lane must have the capacity to take the vehicles which is $\operatorname{wave}(m) \leq \operatorname{wave}_{\max }(m)$.

Similarly, the queue update equation for the entry lane whose upstream intersection is outside of the network is formulated as follows

$$
\begin{aligned}
& \quad x^{t+1}(l)=x^{t}(l)+d^{t+1}(l) \\
& -\min \left\{c^{t+1}(l) \cdot a^{t}(l), x^{t}(l)\right\} \cdot \mathbf{1}\left(\operatorname{wave}(m) \leq \operatorname{wave}_{\max }(m)\right)
\end{aligned}
$$

where $d^{t}(l)$ is the demanding flow from intersection $v \in$ $\mathcal{V}_{\text {external }}$.

Since the RL agent generates signal action $a$ and the policy of actions is dependent on state $x$, the queue update equation only depends on state $x$, and the process $X(t)$ is a Markov chain.

## B. Regional Traffic Signal Control Modeling

Based on the single intersection evolution model, we now extend the model for a group of intersections and justify that the process of traffic movements under a group of intersections is still a Markov chain.

Suppose one region is composed of a group of intersections $\mathcal{W} \subset \mathcal{V}_{\text {internal }}$, other intersections are either external intersections or ones with pre-defined behaviors. The incoming and outgoing lanes of these intersections are denoted as $\mathcal{F}_{\text {in }}=$ $\cup_{v \in \mathcal{W}} I n_{v}$ and $\mathcal{F}_{\text {out }}=\cup_{v \in \mathcal{W}}$ Out $_{v}$ respectively. The state of these intersections is stored in a vector $X\left(\mathcal{F}_{i n}\right) \in \mathbb{R}^{\left|\mathcal{F}_{i n}\right|}$. $C\left(\mathcal{F}_{\text {in }}\right) \in \mathbb{R}^{\left|\mathcal{F}_{\text {in }}\right|}$ is a vector of discharging rate of all lanes in $\mathcal{F}_{i n} . A\left(\mathcal{F}_{i n}\right) \in \mathbb{R}^{\left|\mathcal{F}_{i n}\right|}$ denoted the signal control phase of all incoming lanes inside the region. $a_{l}=1$ if the signal of lane $l$ is green and $a_{l}=0$ otherwise.

Definition 1 (Movement Matrix). Movement matrix $\mathbf{M}\left(\mathcal{F}_{1}, \mathcal{F}_{2}\right) \in \mathbb{R}^{\left|\mathcal{F}_{1}\right| \times\left|\mathcal{F}_{2}\right|}$ between two sets of lanes describes the movements between two sets of lanes $\mathcal{F}_{1}$ and $\mathcal{F}_{2}$ where

$$
m(k, l)= \begin{cases}1 & (k, l) \text { is a valid movement } \\ 0 & \text { otherwise }\end{cases}
$$

Definition 2 (Routing Proportion Matrix). Routing proportion matrix $\mathbf{R P}\left(\mathcal{F}_{1}, \mathcal{F}_{2}\right) \in \mathbb{R}^{\left|\mathcal{F}_{1}\right| \times\left|\mathcal{F}_{2}\right|}$ between two sets of lanes describes the route proportion between two sets of lanes $\mathcal{F}_{1}$ and $\mathcal{F}_{2}$ where

$$
r p\left(l, l^{\prime}\right)= \begin{cases}{[0,1]} & l, l^{\prime} \text { are adjacent } \\ 0 & \text { otherwise }\end{cases}
$$

and

$$
\sum_{l^{\prime} \in \mathcal{F}_{2}} r p\left(l, l^{\prime}\right)=1
$$

Definition 3 (Blockage Matrix). Blockage matrix $\mathbf{B M}\left(\mathcal{F}_{1}, \mathcal{F}_{2}\right)$ between two sets of lanes describes whether the number of vehicles on the downstream lane reaches the lane's capacity where

$$
\operatorname{bm}(k, l)= \begin{cases}1 & (l, k) \text { is a movement } \\ & \text { and wave }(k) \leq \text { wave }_{\max }(k) \\ 0 & \text { otherwise }\end{cases}
$$

. If the capacity is reached, then there is a blockage on the downstream lane and no vehicle can leave from the upstream lanes.

The queue updating equation for a region involves movements between intra-region intersections, movements between inter-region intersections, and movements from external intersections, i.e.,

$$
X^{t+1}\left(\mathcal{F}_{\text {in }}\right)=X^{t}\left(\mathcal{F}_{\text {in }}\right)+\text { Intra }^{t}+\text { Inter }^{t}+\text { External }^{t}
$$

1) Intra-region: Intra ${ }^{t}$ represents the traffic movement caused by the traffic signals inside the region at time $t$ (Fig. 2(b)).

$$
\begin{aligned}
\text { Intra }^{t} & =\hat{X}^{t}\left(\mathcal{F}_{\text {in }}\right) \cdot \hat{\mathbf{M}}\left(\mathcal{F}_{\text {in }}, \mathcal{F}_{\text {in }}\right) \\
& -\hat{X}^{t}\left(\mathcal{F}_{\text {in }}\right) \cdot \mathbf{B} \mathbf{M}\left(\mathcal{F}_{\text {in }}, \mathcal{F}_{\text {out }}\right) \\
& =\hat{X}^{t}\left(\mathcal{F}_{\text {in }}\right) \cdot\left(\hat{\mathbf{M}}\left(\mathcal{F}_{\text {in }}, \mathcal{F}_{\text {in }}\right)-\mathbf{B} \mathbf{M}\left(\mathcal{F}_{\text {in }}, \mathcal{F}_{\text {out }}\right)\right)
\end{aligned}
$$

where

$$
\hat{X}^{t}\left(\mathcal{F}_{i n}\right)=\min \left\{C\left(\mathcal{F}_{i n}\right) \circ A^{t}\left(\mathcal{F}_{i n}\right), X^{t}\left(\mathcal{F}_{i n}\right)\right\}
$$

describes the number of vehicles that are about to leave each lane due to the signal, min denotes the operation of taking element-wise minimum between two vectors, ○ denotes the operation of element-wise multiplication between two vectors, and

$$
\hat{\mathbf{M}}\left(\mathcal{F}_{1}, \mathcal{F}_{2}\right)=\mathbf{M}\left(\mathcal{F}_{1}, \mathcal{F}_{2}\right) \cdot \mathbf{R} \mathbf{P}^{t}\left(\mathcal{F}_{2}, \mathcal{F}_{2}\right)
$$

assigns the vehicles from incoming lanes inside the region to themselves.
2) Inter-region: Inter ${ }^{t}$ describes the traffic movements caused by the traffic signal outside the region at time $t$ (Fig. 2(c)). We use $\mathcal{W}^{\prime}=\cup_{v \in \mathcal{W}} N B_{v}-\mathcal{W}$ to denote the neighbouring intersections outside the region. Then, the number of vehicles coming from outside of the region is denoted as

$$
\text { Inter }^{t}=\hat{X}^{t}\left(\mathcal{F}_{i n}^{\prime}\right) \cdot\left(\hat{\mathbf{M}}\left(\mathcal{F}_{i n}^{\prime}, \mathcal{F}_{i n}\right)-\mathbf{B} \mathbf{M}\left(\mathcal{F}_{i n}^{\prime}, \mathcal{F}_{i n}\right)\right)
$$

3) External Entry Lane: Among all incoming lanes in $\mathcal{F}_{\text {in }}$, some lanes might belong to $\mathcal{E}_{\text {external }}$ which originate from sources (Fig. 2.(d)). Therefore, the last part External ${ }^{t} \in$ $\mathbb{R}^{\left|\mathcal{F}_{\text {in }}\right|}$ represents the vehicles from sources where

$$
\text { External }^{t}[l]= \begin{cases}d_{l} & \text { if } l \text { originates from sources } \\ 0 & \text { otherwise }\end{cases}
$$

Then, the queue updating equation of $X^{t+1}\left(\mathcal{F}_{\text {in }}\right)$ only depends on previous state $X^{t}\left(\mathcal{F}_{i n}\right)$. Therefore, the process of regional traffic signal control is also a Markov chain.

## V. GAT-based Communication Technique on LANE-LEVEL AND INTERSECTION-LEVEL TRAFFIC STATES

In the queue updating equation of the RTSC process, the transition involves both intra-region and inter-region traffic flows. However, the transition will become non-stationary if we apply multiple RTSC agents in a large traffic network. Then, the control problem turns out to be a Partially observable Markov decision process (POMDP) since the intersections outside the region are controlled by other agents. To alleviate the issue caused by a partially observable environment, we propose a centralized communication module that applies GAT

![](https://cdn.mathpix.com/cropped/846b417d-82f0-4ddf-ba17-8708d8d621e9-07.jpg?height=776&width=1760&top_left_y=217&top_left_x=170)
Fig. 3. The architecture of proposed information sharing module. Macro and micro state inputs of the whole traffic network are first centralizedly embedded by stacked GATs and two stacks of GATs do not share weights. Then, the macro and micro hidden features are regrouped and concatenated as the observation of each regional agent according to the region configurations respectively. Next, each decentralized agent predicts the best action based on its observations. Finally, the union of the best actions of all agents is the optimal global control strategy for the whole traffic network.

![](https://cdn.mathpix.com/cropped/846b417d-82f0-4ddf-ba17-8708d8d621e9-07.jpg?height=410&width=823&top_left_y=1253&top_left_x=200)
Fig. 4. Overall Framework. Our framework contains three components, simulator, agent and memory. The simulator will simulate the traffic environment and offer traffic states for agents. Then agents will make decisions based on traffic states through three stages. First, the centralized communication stage will process network-level traffic state to enable RTSC agents to share information. Then, hidden features will be regrouped and flattened for each region in the feature regrouping stage. Finally, in the decentralized control stage, RTSC agents will choose the actions for their regions in a decentralized manner. The memory component will store the recent transition tuples for future training.

to capture correlations in both macro traffic states among intersections and micro traffic states among lanes. The overall framework of our work is illustrated in Fig 4 and the architecture of the proposed communication module is illustrated in Fig. 3. The traffic state of the entire traffic network is first embedded in a centralized manner. Then, the embedded state is split and regrouped as the observation for each RTSC agent and each RTSC agent makes decisions based on its individual observations.

In this section, we first present the formulation of our communication module with two variants and then describe

![](https://cdn.mathpix.com/cropped/846b417d-82f0-4ddf-ba17-8708d8d621e9-07.jpg?height=198&width=831&top_left_y=1259&top_left_x=1104)
Fig. 5. Example of Lane Segmentation. Suppose we have an incoming road with three lanes and each lane is segmented into three cells. Then the lane level state of these incoming lanes is \{[1, 3, 2], [2, 2, 0], [2, 0, 2]\}.

how this module can be aggregated with RegionLight [30] and RDRL [29].

## A. Lane-Level GAT

We segment each incoming lane into $B$ cells with and the number of vehicles traveling inside each cell is observed (Fig. 5). Then the input to the lane-level state embedding module is the set of all segmented incoming lanes and is denoted as $\mathbf{S}^{\text {lane }}=\left\{S^{\text {lane }}[l], \ldots, S^{\text {lane }}[m]\right\} \in \mathbb{R}^{\left|\mathcal{L}_{\text {in }}\right| \times B}$, where $S^{\text {lane }}[l] \in \mathbb{R}^{B}$ and $l, m \in \mathcal{L}_{i n}$. Then, inspired by [46], we propose two movement matrices to describe the neighborhood relationship between lanes and stack several GATs to embed the lane-level states.
a) Naive Movement Matrix: Based on the Def. 1, vehicles move from one incoming lane to one outgoing lane. Therefore, a correlation exists between the pair of lanes in any valid movement. We propose a naive movement matrix $M_{\text {naive }}^{\text {lane }} \in \mathbb{R}^{\left|\mathcal{L}_{\text {in }}\right| \times\left|\mathcal{L}_{\text {in }}\right|}$ to capture the correlation of both upstream and downstream flow, i.e.,

$$
M_{\text {naive }}^{\text {lane }}\left(\mathcal{L}_{\text {in }}, \mathcal{L}_{\text {in }}\right)=\mathbf{M}\left(\mathcal{L}_{\text {in }}, \mathcal{L}_{\text {in }}\right)+\mathbf{M}^{T}\left(\mathcal{L}_{\text {in }}, \mathcal{L}_{\text {in }}\right)+\mathbf{I}_{\left|\mathcal{L}_{\text {in }}\right|}
$$

where $\mathbf{I}_{\left|\mathcal{L}_{i n}\right|}$ is the identical matrix of dimension $\left|\mathcal{L}_{i n}\right|$.
b) Augmented Movement Matrix: The naive movement matrix considers only the traffic movements caused by vehicles passing the intersection. However, in Eq. (25), a vehicle might move to one adjacent lane after it enters one outgoing lane. Therefore, the naive movement matrix fails to consider the lane-changing behaviors of vehicles. Hence, we propose an augmented movement matrix $M_{\text {aug }}^{\text {lane }}$ to capture the correlation between adjacent lanes more comprehensively, i.e.,

$$
M_{\text {aug }}^{\text {lane }}\left(\mathcal{L}_{i n}, \mathcal{L}_{i n}\right)=M_{\text {naive }}^{\text {lane }}\left(\mathcal{L}_{i n}, \mathcal{L}_{i n}\right)+A D J\left(\mathcal{L}_{i n}, \mathcal{L}_{i n}\right)
$$

where $A D J\left(\mathcal{L}_{i n}, \mathcal{L}_{i n}\right)$ is the adjacent matrix between lanes, i.e.,

$$
\operatorname{adj}\left(l, l^{\prime}\right)= \begin{cases}1 & l \text { and } l^{\prime} \text { are adjacent lanes } \\ 0 & \text { otherwise }\end{cases}
$$

. With the help of $A D J\left(\mathcal{L}_{i n}, \mathcal{L}_{i n}\right)$, the GATs also compute the importance coefficients between adjacent lanes and consider the evolution between adjacent lanes caused by lane-changing behaviors.

Next, the architecture for lane-level state embedding is listed as follows

$$
\begin{aligned}
\mathbf{h}_{1}^{\text {lane }} & =\operatorname{GAT}\left(\mathbf{S}^{\text {lane }}, M^{\text {lane }}\right) \\
\mathbf{h}_{2}^{\text {lane }} & =\operatorname{GAT}\left(\mathbf{h}_{1}^{\text {lane }}, M^{\text {lane }}\right) \\
\ldots & \\
\mathbf{h}_{m}^{\text {lane }} & =\operatorname{GAT}\left(\mathbf{h}_{m-1}^{\text {lane }}, M^{\text {lane }}\right)
\end{aligned}
$$

where $M^{\text {lane }}$ denotes the mask attention matrix between lanes.

## B. Intersection-Level GAT

The input to the intersection-level state embedding module is a summarised information of each internal intersection $v \in$ $\mathcal{V}_{\text {internal }}$ and is denoted as $\mathbf{S}^{i t s x}=\left\{S^{i t s x}[v], \ldots, S^{i t s x}[u]\right\} \in$ $\mathbb{R}^{\left|\mathcal{V}_{\text {internal }}\right| \times 2 \mid \text { Inv }_{v} \mid}$ where

$$
S^{i t s x}[v]=\left\{\{\operatorname{wait}(l)\}_{l \in I n_{v}},\{\operatorname{wave}(l)\}_{l \in I n_{v}}\right\}
$$

and $\operatorname{wait}(l)$ is the number of waiting vehicles on lane $l$. Note that, if the number of cells in the lane-level state is set to 1, then the lane-level state is equivalent to the wave on each lane.

Similar to previous work [35], we use the adjacent matrix between intersections as the masked attention matrix in GAT, i.e.,

$$
\begin{aligned}
\mathbf{h}_{1}^{i t s x} & =\operatorname{GAT}\left(\mathbf{S}^{i t s x}, M^{i t s x}\right) \\
\mathbf{h}_{2}^{i t s x} & =\operatorname{GAT}\left(\mathbf{h}_{1}^{i t s x}, M^{i t s x}\right) \\
\ldots & \\
\mathbf{h}_{m}^{i t s x} & =\operatorname{GAT}\left(\mathbf{h}_{m-1}^{i t s x}, M^{i t s x}\right)
\end{aligned}
$$

where $M^{i t s x}$ is the adjacent matrix between intersections and $m^{i t s x}(v, u)=1$ if $(v, u) \in \mathcal{E}_{\text {internal }} ; m^{i t s x}(v, u)=0$ otherwise.

## C. Intersection Grouping and Observation Construction

The hidden features of lane-level and intersection-level traffic states are then regrouped according to the configuration of each region. Each region $\mathcal{W}_{i}$ is a set of intersections that obeys the following two constraints:

$$
\begin{aligned}
\cup_{i} \mathcal{W}_{i} & =\mathcal{V}_{\text {internal }} \\
\mathcal{W}_{i} \cap \mathcal{W}_{j} & =\emptyset, \forall i \neq j
\end{aligned}
$$

where the first constraint ensures all regions cover all internal intersections and the second constraint ensures all regions are disjoint. In this paper, we follow the constrained network partition rule proposed in [30] to construct the configuration of each region but with the dummy intersection removed. Then, each region $\mathcal{W}_{i}$ contains at least one internal intersection $v$ and a subset of the neighborhoods of $v$, i.e., $\mathcal{W}=\{\{v\} \cup U\}$ where $U \subset N B_{v}$.

Remark 1. One GAT embeds each node feature with its neighborhood. With more stacked GAT, each hidden node feature is embedded in more nodes. Since the diameter of each region is at most 2, we set the number of stacked GAT to 2, i.e., $m=2$ in Eq.(34) and (39). Hence, the complexity analysis of both modules can be analyzed. For lane-level GAT, the computational complexity for single-head is $\mathbf{O}\left(\left|\mathcal{L}_{\text {in }}\right|\left|\mathbf{h}_{1}^{\text {lane }}[l]\right|\left|\mathbf{h}_{2}^{\text {lane }}[l]\right|+|g|\left|\mathbf{h}_{2}^{\text {lane }}[l]\right|\right)$ where $g$ denotes the number of one in $M_{\text {naive }}^{\text {lane }}\left(\mathcal{L}_{i n}, \mathcal{L}_{i n}\right)$ or $M_{\text {aug }}^{\text {lane }}\left(\mathcal{L}_{i n}, \mathcal{L}_{i n}\right)$ For intersection-level GAT, the computational complexity for single-head is $\mathbf{O}\left(\left|\mathcal{V}_{\text {internal }}\right|\left|S^{i t s x}[v]\right|\left|\mathbf{h}_{2}^{i t s x}[v]\right|+\right.$ $\left.\left|\mathcal{E}_{\text {internal }}\right|\left|\mathbf{h}_{2}^{i t s x}[v]\right|\right)$. Although we apply multi-head GAT, multi-head computation is independent and can be parallelized.

Next, the hidden features $\mathbf{h}_{m}^{\text {lane }}$ and $\mathbf{h}_{m}^{i t s x}$ are regrouped and concatenated as the observation feature for regional control agents, i.e.,

$$
O_{i}=\left\{\left\{\mathbf{h}_{m}^{\text {lane }}[l]\right\}_{l \in I n_{v}}, \mathbf{h}_{m}^{i t s x}[v]\right\}_{v \in \mathcal{W}_{i}}
$$

where $\left\{\mathbf{h}_{m}^{\text {lane }}[l]\right\}_{l \in \text { In }}$ represents the hidden micro traffic state for all incoming lanes to the region and $\left\{\mathbf{h}_{m}^{i \operatorname{tsx}}[v]\right\}_{v \in \mathcal{W}_{i}}$ represents the hidden macro traffic state for all intersections in the region. Note that in different networks, the number of intersections in different regions can be different, indicating that the dimensions of observation for each agent can differ. Therefore, two possible strategies can be applied. One naive strategy is to model each agent specifically according to the exact configuration of each region which indicates that agents do not share parameters of their networks. The other strategy is to follow the modeling in [30] which is to fix the maximum number of intersections inside one region and the maximum number of lanes one intersection can have, followed by using dummy intersections to fill the absence.

## D. Action Space and Reward Function

As defined in Fig. 1, each intersection has four phases: North-South through (NS), East-West through (EW), North-South left-turn, and East-West left-turn (EWL). Therefore, the joint action space for each region is denoted as

$$
\mathcal{A}_{i}=\{N S, N S L, E W, E W L\}^{\left|\mathcal{W}_{i}\right|}
$$

. The ultimate goal for TSC is to reduce the average travel time of all vehicles. However, this delayed metric is not directly applicable to the DRL problem as agents need immediate rewards to optimize performance. The reward function of each agent is the negative sum of the number of waiting vehicles on all incoming lanes inside the region, i.e.,

$$
R_{i}^{t}=-\sum_{v \in \mathcal{W}_{i}} \sum_{l \in I n_{v}} w a i t^{t}(l)
$$

same as the reward function in previous work [20], [30], [47].
E. Centralized Experience Buffer and $\epsilon$-greedy policy

In common MADRL training, previous transition tuples are sampled from its experiment randomly and are used by agents to update parameters independently. However, given that the proposed communication modules embed macro and micro traffic states in a centralized manner, this independent sampling technique can lead to stability issues. To address the issues and ensure that our communication modules effectively capture the correlation between traffic states, we store the experiences of all agents in a centralized experience buffer. Sampling experiences from this centralized buffer will maintain the underlying traffic dynamics between intersections while facilitating information exchange.

To achieve a trade-off between exploration and exploitation, agents follow $\epsilon$-greedy policy [44], i.e.,

$$
\pi(s)= \begin{cases}\text { Random Action } & \text { with probability } \epsilon \\ \operatorname{argmax}_{a \in A} Q(s, a) & \text { with probability } 1-\epsilon\end{cases}
$$

. The value of $\epsilon$ starts from $\epsilon_{\text {max }}$ close to 1 and decays to $\epsilon_{\text {min }}$ in certain steps.

## VI. Experiment and Result

In this section, we examine the performance of our communication modules when applied to RegionLight and RDRL, specifically GA2-RegionLight(Naive), GA2-RegionLight(Aug), GA2-RDRL(Naive), and GA2-RDRL(Aug). These four aggregated models are deployed in both real and synthetic traffic scenarios. We compare their performance against other baseline models and present the improvements observed across all regions. Additionally, to assess the robustness and stability of our communication modules, we test various sets of hyperparameters.

## A. Experiment Settings

In our experiment, we utilized three grid traffic networks which are Hangzhou ( 4 × 4), synthetic ( 4 × 4), and New York (16 × 3). The illustrations of two real traffic networks (Hangzhou and New York) are shown in Fig.6. In the Hangzhou grid, we applied both a flat traffic flow and a peak traffic flow. The volumes of these two traffic flows were collected from camera data in Hangzhou city, while the turning ratios were synthesized from taxi GPS data statistics. In the Hangzhou scenarios, the average turning ratios for vehicles are distributed as follows: 10\% turning left, 60\% going straight, and 30\% turning right but the exact turning ratios at different

TABLE II
The Configuration of Scenarios
| Scenario | $\mathcal{V}_{\text {internal }}$ | Approach Length | Throughput |
| :--- | :--- | :--- | :--- |
| Hangzhou(Flat) | 16 | 800m(EW),600m(NS) | 2983 |
| Hangzhou(Peak) | 16 | 800m(EW),600m(NS) | 6538 |
| Synthetic | 16 | 300m(EW),300m(NS) | 11231 |
| New York | 48 | 350m(EW),100m(NS) | 2824 |


intersections are not identical. Similarly, the traffic flow for the New York scenario is sampled from taxi trajectory data. The traffic flow for the synthetic scenario is sampled from a Gaussian distribution with a mean of 500 vehicles/hour/lane. The datasets are open-source ${ }^{1}$ and some statistical information is listed in Table II.

![](https://cdn.mathpix.com/cropped/846b417d-82f0-4ddf-ba17-8708d8d621e9-09.jpg?height=1121&width=554&top_left_y=842&top_left_x=1240)
Fig. 6. Traffic Grid Network for Hangzhou and New York scenarios. Intersections are annotated by dots. Dots with solid borders indicate internal intersections while dots with dashed borders indicate external intersections. Additionally, we use different colors to distinguish different regions. For example, the 4 Hangzhou network is partitioned into 4 regions, and the 16 New York network is partitioned into 13 regions.

An open-source traffic simulator CityFlow [48] is selected to simulate the above scenarios. For each scenario, we simulate 4000 time steps, with each time step representing one second in the real world. The agent selects one action every 20 time steps. An all-red phase, lasting 3 time steps, is inserted between two different phases to clear the intersection and ensure safety. The length of each episode is 200.

[^0]B. Baseline Model and Hyperparameter

We choose both conventional TSC methods and RL methods as baselines.

Conventional TSC methods:

- Fixed time: Fixed time is a classic TSC method that switches traffic signal phases according to a predetermined schedule and is not influenced by real-time traffic conditions.
- Self-organizing traffic lights (SOTL) [49]: SOTL considers real-time traffic demands of all phases. The switch will be approved if the number of approaching vehicles in the current phase reaches a threshold.

Offline RL methods first collect the experience of each entire episode and then perform learning after the episode terminates:

- CoLight ${ }^{2}$ The state of CoLight consists of a one-hot vector of the current phase and the number of vehicles on each incoming lane. The reward for each intersection is the sum of all waiting vehicles on all incoming lanes.
- Efficient-PressLight ${ }^{3}$ [50]: Efficient Pressure extends the original computation of pressure presented in [32] by considering lane-changing behaviors on outgoing lanes. This modified pressure calculation is then used as the reward function.
- Efficient-CoLight [50]: Similarly to Efficient-PressLight, this method uses efficient pressure as the reward function.

Online RL methods learn from existing during the interaction with the environment:

- ENC-HDQN ${ }^{4}$ : ENC-HDQN assumes that if two intersections are positively correlated to the number of vehicles between two intersections. Then, an empirical threshold is defined to divide the correlation into three categories.
- PNC-HDQN: PNC-HDQN stores synchronous reward trajectories for all agents. Then, the correlation degree is computed using Pearson coefficient of these trajectories.
- R-DRL: R-DRL applies deep deterministic policy gradient [51] to predict proto-action and then use Wolpertinger Architecture [52] to map continuous actions to candidate discrete actions.
- RegionLight ${ }^{5}$ : Extended from the Branching Dueling Qnetwork (BDQ) [53], Adaptive-BDQ (ADBQ) is proposed to mitigate the negative effects of fictitious intersections introduced during network partitioning. Unlike R-DRL, ADBQ directly predicts discrete actions for each region.

To ensure fairness, we run the source code of baselines and the code of the proposed method is open-sourced ${ }^{6}$. The hyperparameters of the RegionLight and R-DRL follow the original paper [30], [54], and the hyperparameters for our GA2 module and experiment are listed in Table III.

[^1]TABLE III
Hyperparameter Configuration
| Module | Name | Value |
| :--- | :--- | :--- |
| GA2 | $L_{2}$ regularization | 0.0005 |
|  | Activation Function | Leaky-ReLu |
|  | Head Num for GAT | 8 |
|  | Hidden Unit for $1_{s t}$ GAT | 8 |
|  | Hidden Unit for $2_{n d}$ GAT | 16 |
| RL | $\gamma$ | 0.9 |
|  | Cell Number Size | 5 |
|  | Replay Buffer Size | 200000 |
|  | Episode Number | 2000 |
|  | Episode Step Length | 200 |
|  | Learning Frequency | 5 |
|  | Target Network Update Frequency | 200 |
|  | Batch Size | 32 |
| $\epsilon$-greedy Policy | $\epsilon_{\text {max }}$ | 1 |
|  | $\epsilon_{\text {min }}$ | 0.001 |
|  | decay steps | 20000 |


## C. General Results

Similar to previous works, the performance of TSC techniques is evaluated based on the average travel time of all vehicles. The numerical results of the average travel time for all models are listed in Table IV and the best results are marked with red color. From Table IV, all MADRL-based models converge in $4 \times 4$ networks, while some models fail to converge in the 16 × 3 network, with the corresponding results omitted in Table IV In general, the average travel time of MADRL-based models is better than Rule-based methods. Among MADRL-based models, the standard deviation of average travel time across different episodes is higher in offline models because learning occurs after the entire simulation episode is completed. Unlike offline models, online models learn during the simulation, allowing them to adjust their policies in real-time based on previous experiences. Among all baselines, although RegionLight deploys the independent RL agents, it achieves the best average travel time in most scenarios except for HangzhouFlat.

After the two regional signal control models are aggregated with the proposed communication module, the average travel time decreases in all scenarios. Compared to RegionLight among all scenarios, GA2-RegionLight(Naive) improves the average travel time by approximately 5 seconds, while GA2-RegionLight(Aug) improves the average travel time by about 7 seconds. In the Synthetic scenario, the performance of GA2-RegionLight(Naive) is worse than that of RegionLight but the augmented movement matrix fixed this issue. The number of traveling vehicles is significantly higher in the Synthetic scenario compared to other scenarios. Consequently, more frequent lane-changing behaviors occur in this scenario, and the naive movement matrix probably fails to capture the correlation between these behaviors since it ignores the lanechanging behaviors of vehicles. Compared to RDRL among all scenarios, the average travel time decreased by about 6\% with GA2-Naive and decreased by about 8\% with GA2-Aug.

## D. Regional Reward Improvement

The previous section evaluates the overall performance of the models using average travel time and the proposed

TABLE IV
Average Travel Time in Testing Scenarios
|  | Model | Hangzhou(Flat) | Hangzhou(Peak) | Synthetic | New York |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Rule-based | Fixed Time | 799.48 | 1102.67 | 983.83 | 1985.99 |
|  | SOLT | 625.32 | 682.45 | 529.48 | 850.32 |
| Offline | CoLight | $357.63 \pm 4.95$ | $476.33 \pm 5.56$ | $253.26 \pm 6.23$ | $247.92 \pm 5.56$ |
|  | EfficientCoLight | $349.06 \pm 0.93$ | $466.07 \pm 1.67$ | $261.49 \pm 4.87$ | $279.67 \pm 10.55$ |
|  | EfficientPressLight | $374.06 \pm 10.20$ | $553.59 \pm 15.06$ | $289.61 \pm 9.29$ | - |
| Online | ENCHDQN | $428.03 \pm 0.53$ | $464.58 \pm 1.54$ | $251.36 \pm 1.96$ | $242.56 \pm 1.74$ |
|  | PNCHDQN | $432.57 \pm 1.24$ | $459.01 \pm 3.15$ | $252.35 \pm 1.88$ | - |
|  | RDRL | $373.33 \pm 3.95$ | $490.09 \pm 2.92$ | $306.51 \pm 15.40$ | $286.03 \pm 5.67$ |
|  | RegionLight | $354.08 \pm 0.97$ | $454.37 \pm 2.09$ | $249.39 \pm 1.75$ | $238.21 \pm 1.43$ |
| Online(OURS) | GA2-RDRL(Naive) | $344.76 \pm 0.80$ | $458.82 \pm 2.82$ | $277.14 \pm 1.70$ | $254.05 \pm 3.22$ |
|  | GA2-RDRL(Aug) | $345.22 \pm 0.79$ | $453.86 \pm 2.75$ | $276.30 \pm 1.15$ | $253.83 \pm 3.80$ |
|  | GA2-RegionLight(Naive) | $347.75 \pm 0.87$ | $451.54 \pm 2.39$ | $252.40 \pm 1.60$ | $234.40 \pm 1.27$ |
|  | GA2-RegionLight(Aug) | $346.52 \pm 0.73$ | $449.93 \pm 2.14$ | $246.84 \pm 1.48$ | $232.89 \pm 1.29$ |


![](https://cdn.mathpix.com/cropped/846b417d-82f0-4ddf-ba17-8708d8d621e9-11.jpg?height=395&width=1796&top_left_y=1246&top_left_x=176)
Fig. 7. Reward Score improvement in Regions

communication modules improve the performance of existing RTSC models. This section demonstrates the improvements in reward scores of each region after the GA2 communication module is aggregated with RTSC models. The ratio of reward score improvement is depicted in Fig. 7 and the performance will be compared through each scenario. In the Hangzhou(Flat) scenario, reward scores are improved across all regions, and the improvement for RDRL is more significant than that for RegionLight. The majority of improvements are in Region 1,2,3 for GA2-RegionLight(Naive) and GA2-RegionLight(Aug). However, GA2-RDRL(Naive) and GA2-RDRL(Aug) achieve more improvements in Region 4 than RegionLight(Naive) and GA2-RegionLight(Aug). The overall improvement for GA2-RDRL(Naive) is slightly higher than that of GA2-RDRL(Aug). In the Hangzhou (Peak) scenario with more traffic flows, the most significant improvements in reward scores are observed in Region 2. In the Synthetic scenario, although the performance of models is generally better than the original models, the reward scores of some regions decreased for RDRL. The reward scores of GA2- RDRL(Naive) decrease 7\% in Region 1 but increase significantly in other regions. In the New York scenario, the reward scores of Region 11 decrease across all models, and those of Region 7 decrease across most models except GA2-RDRL(Aug).

Although the communication modules improve the overall performance, the benefits are not shared among all agents. This indicates that the agents face a fairness issue. Due to the natural interactions between agents, the decrease in the queue length for one intersection is probably causing an increase in the queue length of its neighboring agents. Hence, the problem is mixed with cooperative and competitive interactions. Meanwhile, our communication modules only enable agents to exchange information while the objective of agents still focuses on individual rewards. Without an explicit coordination strategy, the rewards of some agents are possible to be sacrificed.

![](https://cdn.mathpix.com/cropped/846b417d-82f0-4ddf-ba17-8708d8d621e9-12.jpg?height=367&width=1768&top_left_y=251&top_left_x=172)
Fig. 8. Robustness test on different values of multi-head number

![](https://cdn.mathpix.com/cropped/846b417d-82f0-4ddf-ba17-8708d8d621e9-12.jpg?height=395&width=1798&top_left_y=726&top_left_x=176)
Fig. 9. Robustness test on different values of cell number

## E. Impact of Cell Number and Multi-head Number

Two crucial hyperparameters are involved in the proposed communication modules. The first is the number of multiheads in the GAT introduced in Section III-C and the second is the number of cells introduced in Section V-A In this section, we examine the impact of different numbers of headers in GAT and different numbers of cells when constructing micro traffic states. Note that the default number of cells is 5 and the default number of multi-head is 8 which are listed in Table III and tested in previous sections.

Fig. 8 illustrates the average travel time of all scenarios when varying multi-head numbers from 5 to 9. We can observe that the performance of GA2-RegionLight(Naive) and GA2-RegionLight(Aug) remained stable under different numbers of multi-head. The performance of GA2-RegionLight(Aug) consistently outperformed GA2-RegionLight(Naive) except when the number of multi-head is 6 in Hangzhou(Flat) scenario. However, the performance of GA2-RDRL(Naive) and GA2-RDRL(Aug) showed less stability, and more instances of tangling were observed between the curves of these two models, especially in the New York scenario.

Fig. 9 illustrates the average travel time of all scenarios when varying the number of cells from 1 to 10. Note that when the number of cells is 1, then the micro traffic state is equivalent to the wave defined in Eq. 13. With larger cell numbers, the micro-traffic state should provide more information on different intervals on each lane. Therefore, the model has the potential to capture more useful hidden correlations. From Fig. 9, the performance when the cell number is 1 in all scenarios is the worst. When the number of cells increases, the performance improves. However, as the number of cells increases above 5, there is no significant improvement in all scenarios. For GA2-RegionLight models, both Naive and Augmented variants are highly stable across changes in the number of cells. Fluctuations in performance are minimal, indicating that these models are less sensitive to hyperparameter variations. However, the performance stability of GA2-RDRL is less robust compared to GA2-RegionLight. There are noticeable oscillations in performance, particularly in the New York scenario when varying the number of cells. Although there are oscillations in all models across all scenarios, the performance is still better than the baselines given a not too small number of cells.

## VII. Conclusion

In this paper, to enhance the communication and cooperation between RTSC agents, we first justify that the updating equation of the RTSC process is a Markovian chain by using a system of store-and-forward queues. We then propose a novel communication module for RTSC models based on the updating equation. Our communication module leverages GAT to capture correlations between both macro and micro traffic states. The adjacent matrix of intersection is used to embed the macro traffic state. Two movement matrices are proposed to embed micro traffic states constructed by segmenting each lane into several cells. The naive Movement matrix only considers the movement at each intersection while the augmented movement matrix also considers the lane-changing behavior of vehicles on each approach.

To evaluate the proposed module, we aggregate it with two existing RTSC models. The numerical results show the aggregated models outperform baseline models and demonstrate the efficacy of our communication module in both real and synthetic scenarios. The reward scores of all regions for the
aggregated models achieve improvements in the Hangzhou scenarios. Interestingly, in the synthetic and New York scenarios, the rewards of some agents are sacrificed to achieve better global performance. We also explored different settings for the number of cells and multi-heads in GAT by observing their impact on performance. However, our work still has two limitations. First, although agents share information through GA2 modules, no explicit coordination strategy is applied to guide agents' decisions. Hence, a fairness issue appears. Second is that the roadnets in our experiments are all grid roadnets. The performance of our model in more complex roadnets still remains to be explored.

In the future, we plan to investigate more aggregation techniques to capture the correlations between lane-level and intersection-level traffic states. We also plan to study the coordination strategy for RTSC models and decentralized communication strategies. Meanwhile, addressing the fairness issue among MADRL agents is also our focus. With the updating equation justified in this paper, model-based MADRL techniques are also a promising topic for further research.

## References

[1] Z. Hussain, M. Kaleem Khan, and Z. Xia, "Investigating the role of green transport, environmental taxes and expenditures in mitigating the transport co2 emissions," Transportation Letters, vol. 15, no. 5, pp. 439-449, 2023.
[2] "smog, soot, and other air pollution from transportation," 2022. [Online]. Available: https://www.epa.gov/transportation-air-pollution-and-climate-change/smog-soot-and-other-air-pollution-transportation
[3] Z. Geng, Q. Chen, Q. Xia, D. S. Kirschen, and C. Kang, "Environmental generation scheduling considering air pollution control technologies and weather effects," IEEE Transactions on Power Systems, vol. 32, no. 1, pp. 127-136, 2016.
[4] "Inrix 2021 global traffic scorecard: As lockdowns ease uk city centres show signs of return to 2019 levels of congestion," 2022. [Online]. Available: https://inrix.com/press-releases/2021-traffic-scorecard-uk/
[5] W. Brilon and T. Wietholt, "Experiences with adaptive signal control in germany," Transportation research record, vol. 2356, no. 1, pp. 9-16, 2013.
[6] A. Haydari and Y. Yılmaz, "Deep reinforcement learning for intelligent transportation systems: A survey," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 1, pp. 11-32, 2020.
[7] R. P. Roess, E. S. Prassas, and W. R. McShane, Traffic engineering. Pearson/Prentice Hall, 2004.
[8] J. D. Little, M. D. Kelson, and N. H. Gartner, "Maxband: A versatile program for setting signals on arteries and triangular networks," 1981.
[9] H. Wei, G. Zheng, V. Gayah, and Z. Li, "A survey on traffic signal control methods," arXiv preprint arXiv:1904.08117, 2019.
[10] M. Abdoos, N. Mozayani, and A. L. Bazzan, "Traffic light control in non-stationary environments based on multi agent q-learning," in 2011 14th International IEEE conference on intelligent transportation systems (ITSC). IEEE, 2011, pp. 1580-1585.
[11] B. R. Kiran, I. Sobh, V. Talpaert, P. Mannion, A. A. Al Sallab, S. Yogamani, and P. Pérez, "Deep reinforcement learning for autonomous driving: A survey," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 6, pp. 4909-4926, 2021.
[12] T. T. Nguyen and V. J. Reddi, "Deep reinforcement learning for cyber security," IEEE Transactions on Neural Networks and Learning Systems, vol. 34, no. 8, pp. 3779-3795, 2021.
[13] R. S. Sutton and A. G. Barto, Reinforcement learning: An introduction. MIT press, 2018.
[14] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski et al., "Human-level control through deep reinforcement learning," nature, vol. 518, no. 7540, pp. 529-533, 2015.
[15] L. Li, Y. Lv, and F.-Y. Wang, "Traffic signal timing via deep reinforcement learning," IEEE/CAA Journal of Automatica Sinica, vol. 3, no. 3, pp. 247-254, 2016.
[16] W. Genders and S. Razavi, "Using a deep reinforcement learning agent for traffic signal control," arXiv preprint arXiv:1611.01142, 2016.
[17] S. S. Mousavi, M. Schukat, and E. Howley, "Traffic light control using deep policy-gradient and value-function-based reinforcement learning," IET Intelligent Transport Systems, vol. 11, no. 7, pp. 417-423, 2017.
[18] L. Li, R. Zhu, S. Wu, M. Xu, and J. Lu, "Adaptive multi-agent deep mixed reinforcement learning for traffic light control," IEEE Transactions on Vehicular Technology, 2023.
[19] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2018, pp. 2496-2505.
[20] C. Zhang, Y. Tian, Z. Zhang, W. Xue, X. Xie, T. Yang, X. Ge, and R. Chen, "Neighborhood cooperative multiagent reinforcement learning for adaptive traffic signal control in epidemic regions," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 12, pp. 25 157-25168, 2022.
[21] H. Ge, D. Gao, L. Sun, Y. Hou, C. Yu, Y. Wang, and G. Tan, "Multi-agent transfer reinforcement learning with multi-view encoder for adaptive traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 8, pp. 12572-12587, 2021.
[22] S. Gronauer and K. Diepold, "Multi-agent deep reinforcement learning: a survey," Artificial Intelligence Review, vol. 55, no. 2, pp. 895-943, 2022.
[23] M. Tan, "Multi-agent reinforcement learning: Independent vs. cooperative agents," in Proceedings of the tenth international conference on machine learning, 1993, pp. 330-337.
[24] A. Oroojlooy and D. Hajinezhad, "A review of cooperative multi-agent deep reinforcement learning," Applied Intelligence, vol. 53, no. 11, pp. 13677-13722, 2023.
[25] C. Zhu, M. Dastani, and S. Wang, "A survey of multi-agent deep reinforcement learning with communication," Autonomous Agents and Multi-Agent Systems, vol. 38, no. 1, p. 4, 2024.
[26] Y. Zhang, S. Wang, X. Ma, W. Yue, and R. Jiang, "Large-scale traffic signal control by a nash deep q-network approach," in 2023 IEEE 26th International Conference on Intelligent Transportation Systems (ITSC). IEEE, 2023, pp. 4584-4591.
[27] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, no. 04, 2020, pp. 3414-3421.
[28] T. Chu, S. Qu, and J. Wang, "Large-scale traffic grid signal control with regional reinforcement learning," in 2016 american control conference (acc). IEEE, 2016, pp. 815-820.
[29] T. Tan, F. Bao, Y. Deng, A. Jin, Q. Dai, and J. Wang, "Cooperative deep reinforcement learning for large-scale traffic grid signal control," IEEE transactions on cybernetics, vol. 50, no. 6, pp. 2687-2700, 2019.
[30] H. Gu, S. Wang, X. Ma, D. Jia, G. Mao, E. G. Lim, and C. P. R. Wong, "Large-scale traffic signal control using constrained network partition and adaptive deep reinforcement learning," IEEE Transactions on Intelligent Transportation Systems, vol. 25, no. 7, pp. 7619-7632, 2024.
[31] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 1290-1298.
[32] P. Varaiya, "Max pressure control of a network of signalized intersections," Transportation Research Part C: Emerging Technologies, vol. 36, pp. 177-195, 2013.
[33] I. Arel, C. Liu, T. Urbanik, and A. G. Kohls, "Reinforcement learningbased multi-agent system for network traffic signal control," IET Intelligent Transport Systems, vol. 4, no. 2, pp. 128-135, 2010.
[34] S. Omidshafiei, J. Pazis, C. Amato, J. P. How, and J. Vian, "Deep decentralized multi-task multi-agent reinforcement learning under partial observability," in International Conference on Machine Learning. PMLR, 2017, pp. 2681-2690.
[35] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1913-1922.
[36] B. Zhou, Q. Zhou, S. Hu, D. Ma, S. Jin, and D.-H. Lee, "Cooperative traffic signal control using a distributed agent-based deep reinforcement learning with incentive communication," IEEE Transactions on Intelligent Transportation Systems, 2024.

[37] D. Xie, Z. Wang, C. Chen, and D. Dong, "Iedqn: Information exchange dqn with a centralized coordinator for traffic signal control," in 2020 International Joint Conference on Neural Networks (IJCNN). IEEE, 2020, pp. 1-8.
[38] M. Wang, L. Wu, J. Li, and L. He, "Traffic signal control with reinforcement learning based on region-aware cooperative strategy," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 7, pp. 6774-6785, 2021.
[39] T. Chu, S. Chinchali, and S. Katti, "Multi-agent reinforcement learning for networked system control," arXiv preprint arXiv:2004.01339, 2020.
[40] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016), vol. 1, 2016.
[41] J. Lee, J. Chung, and K. Sohn, "Reinforcement learning for joint control of traffic signals in a transportation network," IEEE Transactions on Vehicular Technology, vol. 69, no. 2, pp. 1375-1387, 2019.
[42] T. Rashid, M. Samvelyan, C. S. De Witt, G. Farquhar, J. Foerster, and S. Whiteson, "Monotonic value function factorisation for deep multiagent reinforcement learning," Journal of Machine Learning Research, vol. 21, no. 178, pp. 1-51, 2020.
[43] M. L. Littman, "Markov games as a framework for multi-agent reinforcement learning," in Machine learning proceedings 1994. Elsevier, 1994, pp. 157-163.
[44] C. J. Watkins and P. Dayan, "Q-learning," Machine learning, vol. 8, no. 3, pp. 279-292, 1992.
[45] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Lio, and Y. Bengio, "Graph attention networks," arXiv preprint arXiv:1710.10903, 2017.
[46] W.-Y. Lin, Y.-Z. Song, B.-K. Ruan, H.-H. Shuai, C.-Y. Shen, L.-C. Wang, and Y.-H. Li, "Temporal difference-aware graph convolutional reinforcement learning for multi-intersection traffic signal control," IEEE Transactions on Intelligent Transportation Systems, 2023.
[47] G. Zheng, X. Zang, N. Xu, H. Wei, Z. Yu, V. Gayah, K. Xu, and Z. Li, "Diagnosing reinforcement learning for traffic signal control," arXiv preprint arXiv:1905.04716, 2019.
[48] H. Zhang, S. Feng, C. Liu, Y. Ding, Y. Zhu, Z. Zhou, W. Zhang, Y. Yu, H. Jin, and Z. Li, "Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario," in The world wide web conference, 2019, pp. 3620-3624.
[49] C. Gershenson, "Self-organizing traffic lights," arXiv preprint nlin/0411066, 2004.
[50] Q. Wu, L. Zhang, J. Shen, L. Lü, B. Du, and J. Wu, "Efficient pressure: Improving efficiency for signalized intersections," arXiv preprint arXiv:2112.02336, 2021.
[51] T. P. Lillicrap, J. J. Hunt, A. Pritzel, N. Heess, T. Erez, Y. Tassa, D. Silver, and D. Wierstra, "Continuous control with deep reinforcement learning," arXiv preprint arXiv:1509.02971, 2015.
[52] G. Dulac-Arnold, R. Evans, H. van Hasselt, P. Sunehag, T. Lillicrap, J. Hunt, T. Mann, T. Weber, T. Degris, and B. Coppin, "Deep reinforcement learning in large discrete action spaces," arXiv preprint arXiv:1512.07679, 2015.
[53] A. Tavakoli, F. Pardo, and P. Kormushev, "Action branching architectures for deep reinforcement learning," in Proceedings of the aaai conference on artificial intelligence, vol. 32, no. 1, 2018.
[54] T. Tan, T. Chu, B. Peng, and J. Wang, "Large-scale traffic grid signal control using decentralized fuzzy reinforcement learning," in Proceedings of SAI Intelligent Systems Conference (IntelliSys) 2016: Volume 1. Springer, 2018, pp. 652-662.

[^0]:    ${ }^{1}$ https://traffic-signal-control.github.io/\#open-datasets

[^1]:    ${ }^{2}$ https://github.com/wingsweihua/colight
    ${ }^{3}$ https://github.com/LiangZhang1996/Efficient_XLight
    ${ }^{4}$ https://github.com/RL-DLMU/PNC-HDQN
    ${ }^{5}$ https://github.com/HankangGu/RegionLight
    ${ }^{6}$ https://github.com/HankangGu/GA2NaiveAug

