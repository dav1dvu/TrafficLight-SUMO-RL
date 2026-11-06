# CycLight: learning traffic signal cooperation with a cycle-level strategy 

Gengyue Han ${ }^{a, b, c, 1}$, Xiaohan Liu ${ }^{a, b, c, 1}$, Xianyue Peng ${ }^{a, b, c}$, Hao Wang ${ }^{a, b, c, *}$ and Yu Han ${ }^{a, b, c}$<br>${ }^{a}$ Jiangsu Key Laboratory of Urban ITS, Southeast University, Nanjing, China<br>${ }^{b}$ Jiangsu Province Collaborative Innovation Center of Modern Urban Traffic Technologies, Nanjing, China<br>${ }^{c}$ School of Transportation, Southeast University, Nanjing, China


#### Abstract

ARTICLE INFO

Keywords: Adaptive traffic signal control Cycle-level traffic signal control Deep reinforcement learning Parameterized Deep Q-Networks Attention mechanism


#### Abstract

This study introduces CycLight, a novel cycle-level deep reinforcement learning (RL) approach for network-level adaptive traffic signal control (NATSC) systems. Unlike most traditional RL-based traffic controllers that focus on step-by-step decision making, CycLight adopts a cycle-level strategy, optimizing cycle length and splits simultaneously using Parameterized Deep Q-Networks (PDQN) algorithm. This cycle-level approach effectively reduces the computational burden associated with frequent data communication, meanwhile enhancing the practicality and safety of real-world applications. A decentralized framework is formulated for multi-agent cooperation, while attention mechanism is integrated to accurately assess the impact of the surroundings on the current intersection. CycLight is tested in a large synthetic traffic grid using the microscopic traffic simulation tool, SUMO. Experimental results not only demonstrate the superiority of CycLight over other state-of-the-art approaches but also showcase its robustness against information transmission delays.


## 1. Introduction

Adaptive traffic signal control (ATSC) aims to mitigate potential congestion and enhance traffic efficiency in urban road networks, by dynamically adjusting signal timing according to real-time traffic conditions (Chu et al., 2019). ATSC approaches have not only been extensively investigated in academic research, but have also gained wide recognition for their robustness and effectiveness in practical implementation across numerous cities worldwide. Classic strategies, like SCOOT (Hunt et al., 1978) and SCAT (Luk, 1983), employ dynamic traffic coordination, leveraging vehicle count detectors to optimize signal cycles, splits, and offsets. However, due to the highly dynamic nature of traffic operation, implementing efficient ATSC requires intricate adjustments to accommodate diverse traffic conditions. Since the 1990s, a variety of techniques have been proposed to optimize the ATSC system, encompassing model-based methods (Daganzo, 1995; Mohajerpoor et al., 2019), max pressure-based method (Varaiya, 2013), simulation-based optimization (Chong and Osorio, 2018; Osorio and Selvama, 2017), and data-driven approaches (Li et al., 2016; Wiering, 2000).

In recent years, the reinforcement learning (RL)-based technique, as a popular data-driven method, has gained increasing attention due to its capability of online traffic signal optimization without prior knowledge about the given environment (Richard S. Sutton and Barto, 2018). The RLbased controllers can learn from the interactions with the environment via trial and error without relying on predefined rules which are often used in conventional methods (Han et al., 2022). Initially, RL applications to ATSC were

[^0]investigated in an isolated intersection (Thorpe and Anderson, 1996; Abdulhai et al., 2003). The impressive results achieved by standard RL demonstrated the superiority of this data-driven approach over conventional methods. Nevertheless, computational burdens pose challenges to both training efficiency and control effectiveness with the scaling of the traffic network (Haydari and Yilmaz, 2020). Therefore, several deep RL-based ATSC methods embedded with deep neural networks (DNN) were proposed, enabling RL agents to effectively recognize and process high-dimensional states, as well as facilitate the approximation of value functions (Mnih et al., 2015).

Even though DNN has significantly advanced the development of RL, training a single agent for network-level adaptive traffic signal control (NATSC) remains infeasible. Recent studies have explored the application of multi-agent reinforcement learning (MARL) (Lucian Buşoniu, 2010) in NATSC. MARL emphasizes collaboration among agents, which can be categorized into centralized and decentralized settings according to various information structures (Zhang, K., Yang, Z., Başar, 2019). Representative centralized methods include QMIX (Rashid et al., 2018) and VDN (Sunehag et al., 2012) were already utilized in NATSC, where a global single agent controls multiple local agents (Lee et al., 2020). Building upon this approach, subsequent research (Wei et al., 2019) condensed the global scope into a smaller neighborhood. Graph convolution networks (GCN) and attention mechanism were introduced to facilitate coordination. However, centralized methods suffer from high latency, increased failure rates in practice, and the loss of topological information within the traffic network. Further, the joint action space grows exponentially as the complexity of traffic networks increases. Therefore, it is efficient and natural to formulate a decentralized NATSC system, where each intersection is controlled by a local RL agent, upon local observation and limited communication (Chu et al., 2019). The decentralized architecture is believed to
be scalable, as the training and inference can be performed in parallel across intersections (Liu et al., 2021). Notably, as the cooperation in the decentralized system is achieved by information sharing among the neighboring agents, the delay of information transmission between intersections must be taken into account.

Another challenge that arises in the RL-based NATSC system is its practicability. Within the framework of RL, there are three commonly used methods for action selection at a single intersection (Haydari and Yilmaz, 2020). The first method involves choosing a green phase from all possible phase sets, which is the most frequently employed (Li et al., 2016; van der Pol and Oliehoek, 2016). The second method is a binary action selection that allows for either maintaining the current phase or transitioning to the next one (Lin et al., 2018; Wei et al., 2018). Finally, the less common method involves updating the phase duration according to a predefined length (Casas, 2017; Yazdani et al., 2023). Although these methods offer excellent control and timely decisionmaking, they impose significant computational burden due to high-frequency data communication in real-world applications (Shabestary et al., 2020). Moreover, disordered phase switching can greatly impact the driving experience and increase the risk of traffic accidents. Different from the step-by-step control strategy aforementioned, the cyclelevel strategy is more preferred considering the issue of practicability.

However, there are seldom papers on cycle-level RLbased ATSC, primarily due to the intricate and extensive action space involved (Shabestary et al., 2020). Cycle-level controllers encounter a continuous action space where the duration of both the cycle and each individual phase can vary. Even if time is discretized, the action space expands significantly as the number of feasible phases increases. It is worth noting that commonly used MARL approaches typically generate either discrete or continuous actions, whereas cycle-level ATSC requires the simultaneous adjustment of discrete cycle length and continuous splits. Several studies compromise the optimization effectiveness, adjusting the splits under a constant cycle length (Chin et al., 2011; Abdoos, 2021; Abdoos et al., 2014). Besides, Wang et al. (2018) optimized the cycle length based on model-driven methods, while the splits were determined by RL agents. However, the relationship between the cycle and splits was not well established, making separate optimization susceptible to converging to local optimum. Shabestary et al. (2020) adopts RL agents to produce continuous actions, where each action indicated the duration of a specific phase. This method imposes no limit on the cycle length, resulting in large exploration domains that are hard to learn.

In this paper, we propose a novel cycle-level RL-based approach for NATSC, namely CycLight. The proposed approach leverages Parameterized Deep Q-Networks (PDQN) algorithm, performing discrete-continuous hybrid actions to optimize cycle length and splits simultaneously. Specifically, the cycle length is decided by discrete action, while the splits are represented as continuous parameters. During the joint evolution of both the discrete action and continuous parameters, CycLight is expected to find the optimal cycle length as well as avoid exhaustive search over continuous splits. To the best of our knowledge, this is the first paper that adopts MARL with discrete-continuous hybrid action space for cycle-level NATSC. To facilitate cooperation among intersections, a decentralized framework is formulated, where each local agent at intersection cooperates with others through information sharing. Moreover, the attention mechanism is embedded to correct the influence weight of surroundings on the current intersection. The proposed approach is tested in a 5*5 synthetic traffic grid using microscope simulation tool, SUMO (Lopez et al., 2018). Various traffic demand scenarios are designed to simulate different traffic distributions and flow rates. The proposed approach is compared with existing RL-based NATSC strategies as well as other state-of-art approaches. Additionally, we assess the robustness of CycLight by considering the delay of information transmission among intersections.

The rest of this paper is structured as follows. Section 2 provides an overview of the preliminary concepts. Section 3 introduces the framework of CycLight method. In Section 4, the results of simulation experiments are presented in detail. Finally, concluding remarks and future implications are discussed in Section 5.

## 2. Preliminary

### 2.1. Problem formulation

Network-level road is a typical urban traffic scenario that encompasses numerous intersections spread across a large-scale area. It bears the brunt of the traffic volume and therefore requires effective coordination among all intersections to achieve smooth travel for most vehicles. By employing MARL, the NATSC problem can be treated as a Markov Decision Process (MDP) $\mathbf{M}=\{\mathbb{S}, \mathbb{A}, \mathcal{P}, \mathbb{R}, \gamma\}$. Each intersection is controlled by a unique agent, which can interact with the environment and gain an optimal strategy of action decision. At each time step $t$, assuming the MDP is in state $s_{t} \in \mathbb{S}$, the agent selects an action $a_{t} \in \mathbb{A}$, subsequently observing an immediate reward $r\left(s_{t}, a_{t}\right)$ and transiting to the next state $s_{t+1}$. The transition function can be represented by $\mathcal{P}: \mathbb{S} \times \mathbb{A} \times \mathbb{S} \rightarrow \mathbb{R}$. The objective of the agent is to maximize the discounted cumulative reward function $\mathbb{E}\left[\sum_{t=0}^{T} \gamma^{t} r_{t}\right]$ by continuously exploring and exploiting, through constant interactions with the environment. In this paper, the problem requests to reduce the average waiting time of each vehicle and improve the throughputs of the whole network.

Notably, with the cycle-level strategy, the MDP with a parameterized action space is considered. As shown in Figure 1, the agents performing discrete-continuous hybrid actions to optimize cycle length and splits simultaneously.

### 2.2. Parameterized Deep Q-Networks (PDQN)

PDQN, as one of the state-of-art RL methods, combines the spirits of both DQN (dealing with discrete action space)

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-03.jpg?height=676&width=1548&top_left_y=189&top_left_x=256)
Figure 1: Illustration of a cycle-level TSC learning with discrete-continuous hybrid actions. The cycle length is decided by discrete action, while the splits are represented as continuous parameters.

(Mnih et al., 2013) and DDPG (dealing with continuous action space) (Lillicrap et al., 2016) by seamlessly integrating them (Xiong et al., 2018). Accordingly, the Parameterized Action Markov Decision Process (PAMDP) (Masson et al., 2016) is formulated as $\tilde{\mathbf{M}}=\{\mathbb{S}, \mathbb{H}, \mathcal{P}, \mathbb{R}, \gamma\}$. PAMDP is an extension of standard MDP with a discrete-continuous hybrid action space $\mathbb{H}$ :

$$
\mathbb{H}=\left\{\left(k, x_{k}\right) \mid x_{k} \in \chi_{k} \text { for all } k \in[K]\right\},
$$

where $[K]=\{1, \cdots, K\}$ is the discrete action set; and $\chi_{k}$ is the corresponding continuous parameter set for each $k \in[K]$. In turn, we have state transition function $\mathcal{P}$ : $\mathbb{S} \times \mathbb{H} \times \mathbb{S} \rightarrow \mathbb{R}$, reward function $\mathcal{R}: \mathbb{S} \times \mathbb{H} \rightarrow \mathbb{R}$, agent's policy $\pi: \mathbb{S} \rightarrow \mathbb{H}$ and hybrid-action value function $Q\left(s, k, x_{k}\right)$ (Li et al., 2022). Then the Bellman equation is derived as:

$$
Q\left(s, k, x_{k}\right)=\underset{r, s^{-}}{\mathbb{E}}\left[r+\gamma \max _{k^{\prime} \in[K]} \sup _{x_{k}^{\prime} \in \chi_{k}} Q\left(s^{-}, k^{\prime}, x_{k}^{\prime}\right)\right],
$$

where $s^{-}$denotes the next state after taking the hybrid action $\left(k, x_{k}\right)$. The cycle length and splits illustrated in Figure 1 are decided by the discrete $k$ and continuous $x_{k}$ from PDQN agent, respectively.

## 3. Method

This section offers a comprehensive overview of CycLight. To begin, PAMDP settings are specifically tailored for the cycle-level ATSC system. Subsequently, we present a decentralized control framework designed for NATSC.

### 3.1. PAMDP formulations

A well-designed PAMDP is utilized to accurately capture key traffic flow features while minimizing computational load. In the case of a signalized intersection operating at cycle level, an RL agent engages with the environment to acquire real-time information and executes hybrid control actions at the end of each cycle. The cycle length and splits of the subsequent cycle are contingent upon the hybrid control action undertaken.

### 3.1.1. State

In the conventional step-by-step control strategy mentioned in Section 1, agents gather instantaneous observations from the environment as states and take actions at regular intervals, typically of a short time slot such as 5 or 10 seconds. Given the relatively stable traffic dynamics during brief intervals, the collected instantaneous observations are logically valid. Conversely, this notion does not hold true in the cycle-level strategy, as the control intervals are more widely spaced due to the longer duration of the cycle length compared to the shorter time slots. Consider a scenario where an RL controller performs actions at the end of the last phase and consequently receives the instantaneous observations at the same time. The lanes controlled by the last phase always exhibit reduced queues (or queues shorter than the average) since they have just been served, making it challenging for agents to accurately recognize the realtime traffic dynamics. Therefore, time-series data gathered throughout a complete cycle, rather than instantaneous observations, prove more appropriate for informing the cyclelevel strategy.

Figure 2 displays the formulation of traffic states using time-series data. As is shown in Figure 2 (a), the lane area sensors detect the vehicle counts on each approach and exit, within a distance of 100 meters from the corresponding stop lines. The vectors $\bar{c}_{p}^{\mathrm{a}}(\kappa)$ and $\bar{c}_{p}^{\mathrm{e}}(\kappa)$ are introduced to store the detected vehicle counts at the end of each phase. Integrating time-series data throughout a complete cycle, the time-series observations are formulated. Specifically, the vectors $\bar{c}_{p}^{\mathrm{a}}(\kappa)$ and $\bar{c}_{p}^{\mathrm{e}}(\kappa)$ are collected at the end of each phase within a cycle, and then the vectors are concatenated

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-04.jpg?height=736&width=1705&top_left_y=220&top_left_x=181)
Figure 2: The process of observed states gathering. (a) is an example of RL-based ATSC at a single intersection. The lane area sensors detect the vehicle counts on each approach and exit at the end of Phase III, and store them as $\bar{c}_{p}^{\mathrm{a}}(\kappa)$ and $\bar{c}_{p}^{\mathrm{e}}(\kappa)$, respectively. (b) shows the formulation of time-series observations, which are gathered throughout a complete cycle.

to form a time-series observation sequence at the end of the cycle. Subsequently, the time-series observation is fed into the RL agent for further processing. With access to the traffic conditions during the pivotal moments of phase changes, the agent can employ interpolation to approximate the traffic conditions at any intermediate point. The local time-series state of cycle $\kappa$ is represented as:

$$
s^{\text {local }}(\kappa)=\bigcup_{i=1}^{4}\left[\bar{c}_{p_{i}}^{\mathrm{a}}(\kappa), \bar{c}_{p_{i}}^{\mathrm{e}}(\kappa)\right],
$$

where $p_{i}$ denotes the phase $i$. A detailed depiction of this process can be found in Figure 2 (b).

### 3.1.2. Reward

In the ATSC system, rewards are designed to minimize the average delay of vehicles and enhance the efficiency of traffic flow at intersections. In our proposed cycle-level control strategy, each local reward is calculated based on the average waiting time experienced by vehicles during the previous cycle. To achieve this, the sensors detect the stopped waiting (speed is below than 0.1m/s) time of vehicles within a cycle, and the average waiting time at the intersection per vehicle is quantified as follows:

$$
w(\kappa)=\frac{1}{V} \sum_{v=1}^{V} \varpi(v),
$$

where $\varpi(v)$ denotes the waiting time of vehicle $v$ during the previous cycle; and $V$ is the total number of vehicles detected. Notably, longer cycle time inherently leads to increased cumulative delays within a cycle, whereas excessively short cycle lengths lead to decreased intersection capacity due to the additional loss time introduced by frequent phase shifts. The release of vehicles in the current cycle that exceeds the intersection capacity results in residual vehicles waiting in front of the stop line, leading to the formation of secondary queues. An optimal cycle length should strike a balance to ensure both lower cumulative delays and higher intersection capacity. Therefore, a penalty item $\Gamma(k)=$ $N^{S, T} \cdot \lambda_{p}\left(\lambda_{p}>0\right)$ is introduced to penalize the number of vehicles $N^{S, T}$ in the secondary queues or even triple queues within the cycle. The reward function is given:

$$
R(\kappa)=-w(\kappa)-\Gamma(\kappa) .
$$

### 3.1.3. Action

With PDQN, discrete-continuous hybrid actions are produced to determine the cycle length and splits, respectively. The cycle length ranges from 60 to 120 seconds, which is discretized by 12 seconds. Therefore, the discrete set $[K]$ is defined as $[K]=[60,72,84,96,108,120]$. The splits are controlled by continuous action $x_{k}$, where $x_{k}=$ $\left[l_{1}, l_{2}, l_{3}, l_{4}\right] \cdot l_{i}$ denotes the green scale factor of the phase $i$, and $\sum_{i=1}^{4} l_{i}=1$. Based on the cycle length $k$ and green scale factor $l_{i}$, the effective green time of each phase $L_{i}$ is derived as:

$$
L_{i}=\left(k-\sum_{i=1}^{4} g_{i}^{\min }-\sum_{i=1}^{4} y_{i}^{L}\right) \cdot l_{i}+g_{i}^{\min },
$$

where $g_{i}^{\text {min }}$ is the minimum green time of phase $i ; y_{i}^{L}$ is the yellow light duration for connection. The implementation of the minimum green time has elevated the lower threshold of control effectiveness, effectively preventing the occurrence of extremely undesirable situations.

### 3.2 The architecture of CycLight

On the basis of well designed PAMDP, the multi-agent system can be established for NATSC. The proposed CycLight adopts decentralized framework, sharing important

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-05.jpg?height=644&width=1557&top_left_y=183&top_left_x=254)
Figure 3: PDQN agents with decentralized setting. The current intersection attaches more attention to important neighbors during information sharing process.

information with the neighbors. Besides, the attention mechanism is introduced to correct the influence weight of surroundings on the current intersection (Figure 3).

### 3.2.1. Multi-agent extension

During the training process of CycLight, traffic features are detected and extracted by the agent, and subsequently the local time-series state $s_{i}^{\text {local }}(\kappa)$ defined in Eq.(3) can be derived. As depicted in the top-left of Figure 4, communication takes place among the current intersection and its adjacent neighbors. The neighbor set of the agent $i$ is defined as $N_{i}$. In most existing studies, the shared information typically comprises the local states of each neighbor agent. In our settings, some critical real-time control scheme and timelines are also incorporated, since the cycle-level TSC are inherently asynchronous. Current agent is supposed to be informed of the real-time phase rolling of the neighbor agents. Therefore, the multi-agent information-sharing vector $m_{i}(\kappa)$ can be defined as:

$$
m_{i}(\kappa)=\left[s_{j}^{\text {local }}(\kappa), \delta_{j}(\kappa)\right], j \in N_{i},
$$

where $\delta_{j}(\kappa)=\left[k_{j}, x_{k_{j}}, \rho_{j}\right] ; \rho_{j}$ denoted the remaining time of the current cycle for agent $j$. Consequently, the state and reward in the mode of multi-agent extensions can be written as:

$$
\tilde{s}_{i}(\kappa)=s_{i}^{\text {local }}(\kappa) \cup m_{i}(\kappa),
$$

$$
\tilde{R}_{i}(\kappa)=\frac{1}{\left|N_{i}\right|+1}\left[R_{i}(\kappa)+\sum_{j \in N_{i}} \varphi R_{j}(\kappa)\right],
$$

where $\left|N_{i}\right|$ is the total number of elements in the set $N_{i}$; while $\varphi \in(0,1)$ is a constant discount factor.

### 3.2.2. Updating process of CycLight

The updating process of CycLight is described in detail at the bottom of Figure 4. PDQN agent employs the deterministic actor network from DDPG to generate continuous splits, while the Q-network from DQN is utilized to obtain discrete cycle length. To be specific, the observed states are fed into the actor network to solve $x_{k}^{*}=$ $\arg \sup _{x_{k} \in \chi_{k}} Q\left(s, k, x_{k}\right)$ for each $k \in[K]$, and then the largest $Q\left(s, k, x_{k}^{*}\right)$ is selected. The Q-network $Q^{w}$ with network weights $w$ is employed to approximate $Q\left(s, k, x_{k}\right)$. Additionally, we approximate $x_{k}(s)$ with the deterministic actor network $\mu^{\theta}$, where $\theta$ denotes its network weights. Assuming $w$ is fixed, $\theta$ can be optimized based on the assumption:

$$
Q^{w}\left(s, k, \mu_{\theta}(s)\right) \approx \sup _{x_{k} \in \chi_{k}} Q\left(s, k, x_{k}\right) \quad \text { for each } k \in[K] .
$$

$w$ in the Q-network could be estimated by the mean-squared Bellman error via gradient descent. In the $\kappa$-th control step, the n-step target $y(\kappa)$ is derived as:

$$
y(\kappa)=\sum_{i=0}^{n-1} \gamma^{i} \tilde{R}(\kappa+i)+\gamma^{n} \max _{k \in[K]} Q^{w}\left(\tilde{s}(\kappa+n), k, \mu^{\theta}(\tilde{s}(\kappa+n))\right) .
$$

The loss functions of the Q-network and actor network are displayed as follows:

$$
\ell^{w}(\kappa)=\frac{1}{2}\left[Q^{w}\left(\tilde{s}(\kappa), k(\kappa), x_{k}(\kappa)\right)-y(\kappa)\right]^{2},
$$

$$
\ell^{\theta}(\kappa)=-\sum_{k=1}^{K} Q^{w}\left(\tilde{s}(\kappa), k, \mu^{\theta}(s(\kappa))\right) .
$$

### 3.2.3. Attention mechanism embedding

Notably, given the large dimension of the multi-agent state, there is a risk that the current agent may be overwhelmed by the complex inputs. To address this issue, an

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-06.jpg?height=1290&width=1552&top_left_y=183&top_left_x=256)
Figure 4: Detailed structure of CycLight.

attention mechanism has been incorporated into both the Qnetwork and actor network, as depicted in Figure 4. This mechanism enhances the accuracy of approximation by the DNNs. Specifically, the outputs from the Q-network for each agent can be reformulated as follows:

$$
Q_{i}^{w}\left(\tilde{s}_{i}, k_{i}, x_{k_{i}}\right)=\mathcal{F}\left(e_{i}, b_{i}\right),
$$

where $\mathcal{F}$ is a three-layer dense perceptron; and $e_{i}$ denotes the state-action factor obtained by passing through a single-layer perceptron $\mathcal{D}$ with the activation function leakyReLU, i.e. $e_{i}=\mathcal{D}\left(s_{i}^{\text {local }}, k_{i}, x_{k_{i}}, \rho_{i}\right)$. Moreover, the information from the neighboring agents is extracted using $b_{i}$, which is a vector that concatenates the weighted sum of the value function of each agent.

In order to estimate $b_{i}$, we employ the multiple attention heads approach proposed by Vaswani et al. (2017). Each attention head is assigned its own set of parameters $\left[W_{k}, W_{q}, V\right]$, which collectively generate an aggregated contribution factor $h_{i l}$ from all neighboring agents to the target agent. Since each attention head can focus on different weighted combination, the contribution factors $h_{i l}$ are concatenated into the vector $b_{i}$. Specifically, for a model with $n$ attention heads, the output $b_{i}=\left[h_{i 1}, \ldots, h_{i n}\right]$ can be expressed as the sum of the contribution factors $h_{i l}$, which is derived as follows:

$$
h_{i l}=\sum_{j \in N_{i}} \alpha_{i j} V e_{j}, l \in[1, \ldots, n],
$$

where the state-action factor $e_{j}=\mathcal{D}\left(s_{j}^{\text {local }}, k_{j}, x_{k_{j}}, \rho_{j}\right)$. Then $e_{j}$ is linearly transformed by a shared matrix $V$. In addition, $\alpha_{i j}$ corresponds to attention score, indicating the degree of similarity between $e_{i}$ and $e_{j}$. Following a similar approach to the differentiable key-value memory model (Oh et al., 2016), a query-key technique is employed. Specifically, $W_{q}$ transforms $e_{i}$ into a query, while $W_{k}$ transforms $e_{j}$ into a key. $v_{i j}=e_{j}^{T} W_{k}^{T} W_{q} e_{i}$ reflects the influence of the adjacent intersection $j$ on the current intersection $i$. The attention score is derived as:

$$
\alpha_{i j}=\frac{\exp \left(v_{i j}\right)}{\sum_{k \in N_{i}} \exp \left(v_{i k}\right)} .
$$

Similarly, the outputs from the actor network can also be rewritten as:

$$
\mu_{i}^{\theta}\left(\tilde{s}_{i}\right)=\mathcal{F}^{\prime}\left(e^{\prime}{ }_{i}, b^{\prime}{ }_{i}\right) .
$$

```
Algorithm 1: CycLight
    Input: Step-size \(\left\{\beta^{w}, \beta^{\theta}\right\}\), reward discount factor \(\gamma\), exploration parameter \(\varepsilon\), minibatch size \(|B|\), a probability
    distribution \(\xi\), time horizon per episode \(T\), episode horizon \(\Xi\), PAMDP parameters \(\lambda_{p}, \varphi, g^{\min }, y_{i}^{L}\)
    Initialize Q-network \(Q^{w}\) and actor network \(\mu^{\theta}\) with random parameters \(w, \theta\)
    Initialize attention head parameters \(\left[W_{k}, W_{q}, V\right]\)
    Initialize \(E \leftarrow 0, t \leftarrow 0, \kappa \leftarrow 0\)
    Prepare replay buffer \(D=\phi\)
    repeat
        for \(t=0,1,2, \ldots, T\) do
            if Control condition then
                Compute continuous actions \(x_{k}(\kappa)=\mu^{\theta}(\tilde{s}), x_{k}(\kappa) \in \chi_{k}\) with attention mechanism \(\quad \triangleright\) see Eq. (17)
                Select discrete actions based on \(\varepsilon-\) greed \(y\) policy with attention mechanism: □ see Eq. (14)
                \((\kappa)-\oint\) a sample from distribution \(\xi\) with probability \(\varepsilon\)
                    with probability \(1-\varepsilon\)
                Execute \(\left(k(\kappa), x_{k}(\kappa)\right)\), observe \(\tilde{R}(\kappa)\) and transmit to the next state \(\tilde{s}(\kappa+1) \quad \triangleright\) see Eq. (8) and (9)
                Store transition \(\left[\tilde{s}(\kappa), k(\kappa), x_{k}(\kappa), \tilde{R}(\kappa), \tilde{s}(\kappa+1)\right]\) into \(D\)
                Sample a mini-batch of \(B\) experience from \(D\)
                Compute loss functions \(\ell^{w}(\kappa)\) and \(\ell^{\theta}(\kappa) \quad \triangleright\) see Eq. (12) and (13)
                Update the weights by \(w_{\kappa+1} \leftarrow w_{\kappa}-\beta^{w} \nabla_{w} \ell^{w}(\kappa)\) and \(\theta_{\kappa+1} \leftarrow \theta_{\kappa}-\beta^{\theta} \nabla_{\theta} \ell^{\theta}(\kappa)\)
                \(\kappa \leftarrow \kappa+1\)
            end
        end
        \(\boldsymbol{E} \leftarrow \boldsymbol{E}+1\)
    until reaching maximum total environment steps: \(E=\Xi\);
```

It is worth mentioning that the attention mechanism serves as a supplementary tool in DNNs for approximating Q values. Its primary purpose is to adjust the influence weights of the surroundings on the current intersection in the multiagent system. The embedding of attention mechanism is not contradictory to Eq.(12) and (13) in any sense.

Algorithm 1 describes the pseudo-code of CycLight. Given an environmental state, we obtain a hybrid action so as to interact with the environment. Then the collected transition sample is stored in the replay buffer, after which the policy learning is performed using the data sampled from $D$. At the end of learning, the converged parameters are saved, so that the hybrid optimal action set $\left(k^{*}, x_{k}^{*}\right)$ can be obtained according to:

$$
\left\{\begin{array}{l}
x_{k}^{*}=\mu^{\theta^{*}}(\tilde{s}) \\
k^{*}=\arg \max _{k \in[K]} Q^{w^{*}}\left(\tilde{s}, k, x_{k}^{*}\right)
\end{array} .\right.
$$

## 4. Experiments

CycLight is evaluated in a large synthetic traffic grid simulated by SUMO. This section focuses on designing challenging and time-varying traffic environments to facilitate fair comparisons among different controllers.

### 4.1. General setups

Figure 5 presents the schematic diagram of the synthetic 5*5 traffic grid considered in this study. The traffic grid comprises two-lane arterial streets where the speed limit

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-07.jpg?height=715&width=835&top_left_y=1352&top_left_x=1059)
Figure 5: The synthetic traffic gird test-bed.

is set at 20 m/s. In order to create a challenging PAMDP, we simulate four groups of time-varying traffic flows with specific origin-destination (O-D) pairs. Within the first flow group, denoted as $F 1$, there are five origins represented by $\left\{\lambda_{1}, \cdots, \lambda_{5}\right\}$. Each origin generates traffic flows towards one randomly selected destination from the set of destinations $\left\{\lambda_{9}, \cdots, \lambda_{13}\right\}$ in the opposite direction. The selection of destinations is determined by the episode random seed $\zeta(E)$,

Table 1
The demand upper bound for each flow group.
| Flow group | Upper bound $(\mathrm{pcu} / \mathrm{h})$ |
| :--- | :--- |
| $F 1$ | 300 |
| F2 | 350 |
| $f 1$ | 200 |
| $f 2$ | 250 |


Table 2
The setups of RL controller.
|  | Parameters | Value |
| :--- | :--- | :--- |
| RL hyper-parameters | $\beta^{w}$ | 0.001 |
|  | $\beta^{\theta}$ | 0.001 |
|  | $\gamma$ | 0.99 |
|  | $\|B\|$ | 128 |
|  | $\varepsilon$ | 0.05 ~ 1 |
|  | $n$ | 4 |
| MDP parameters | $\lambda_{p}$ | 10 |
|  | $\varepsilon$ | 0.9 |
|  | $g^{\text {min }}$ | $12 s$ |
|  | $y_{i}^{L}$ | $3 s$ |


which remains constant throughout each episode $E$. Consequently, there are five possible routes for each flow group in every episode. A similar traffic flow generation paradigm is also adopted for flow groups $F 2, f 1$, and $f 2$. The traffic demands for these flow groups are determined by multiplying the upper bounds specified in Table 1 with a random factor $\sigma \in(0,1)$. To capture various traffic dynamics, $\sigma$ is reset every 300 seconds. As a result, the time-varying traffic demand displays an uneven distribution, meaning that the traffic patterns within neighboring intersections of a targeted intersection may significantly differ. Hence, the superiority of the attention mechanism embedded algorithm becomes evident in handling such variations.

Besides, the time horizon per episode $T$ is set to 3000 seconds. The RL models are trained for $\Xi=700$ episodes with different random seeds. Several RL hyper-parameters and PAMDP parameters are displayed in Table 2:

### 4.2. Testing scenarios

### 4.2.1. State-of-art ATSC baselines

To evaluate the control performance of the proposed CycLight, several state-of-art ATSC controllers are selected as baselines, i.e. 1) Single PDQN, 2) MAADDPG, 3) Cyclelevel BackPressure and 4) Adaptive Webster control strategies.

Baseline 1: With single PDQN, each intersection is controlled by an independent PDQN agent with no information sharing among the neighbors. Model parameters are updated according to the local states detected at local intersections.

Baseline 2: Multi-Agent Attention Deep Deterministic Policy Gradient (MAADDPG) is the multi-agent extension of DDPG, designed to tackle multi-agent scenarios. It also incorporates attention mechanism into the critic network, further enhancing its capabilities of recognizing important surroundings. Since DDPG utilizes the deterministic policy that enables continuous action selection, the agent directly outputs the duration of green light for each phase, without being constrained by cycle length. To avoid exceedingly high traffic delay, a maximum limit of 60 seconds is imposed on the duration of each green phase.

Baseline 3: The cycle-level BackPressure controller (Le et al., 2015) determines the splits within a pre-defined fixed cycle length, taking into consideration the vehicle pressure of each phase. This controller is an adaptation of the well-regarded BackPressure scheme, which has gained widespread recognition in the field of NATSC.

Baseline 4: The Adaptive Webster controller (Genders and Razavi, 2019) collects data over a specific time interval, denoted as $I$, and utilizes Webster's method to compute the cycle length and splits for the subsequent time interval. This adaptive approach essentially relies on the most recent $I$ interval to gather data, while assuming that the traffic demand will remain relatively stable during the upcoming interval.

The four baselines mentioned above correspond to testing Scenario A.1-4, respectively.

### 4.2.2. Advance control considering information transmission delay

Given that cooperation among agents relies on information sharing, it is crucial to consider the delay in information transmission between intersections. In our proposed CycLight system, RL agents collect the multi-agent state at the end of each cycle and subsequently execute control actions based on the information. This interaction process can be easily replicated in simulators. However, in real-world scenarios, there are information transmission delays, especially during periods of communication congestion. Consequently, agents may encounter challenges in executing actions promptly. To tackle this issue, we try to perform advance control. Specifically, agents gather the environmental states approximately 5 seconds prior to the end of each cycle, allowing them to devise appropriate phase plans for the subsequent cycle. The advance control strategy, denoted as Advance CycLight, is referred to as Scenario B.

### 4.3. Performance evaluation

### 4.3.1. Training results

Figure 6 illustrates the training curve of each RL-based controller, where the line shows the average waiting time per training episode. Typically, the training curve exhibits a downward trend followed by convergence, as RL leverages accumulated experience and ultimately attains a local optimum. Moreover, we extract the average waiting time values from episodes 400 to 700 and compute their corresponding standard deviations. The findings reveal that CycLight and its variant, Advance CycLight, demonstrate standard deviations of 25.65 and 26.97, respectively. While single PDQN and MAADDPG exhibit standard deviations of 34.03

Table 3
ATSC performance in the synthetic traffic grid.
|  | CycLight | Single PDQN | MAADDPG | BackPressure | Adaptive Webster | Advance CycLight |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Waiting time (s/veh) | 205.15 | 276.35 | 256.88 | 223.75 | 271.68 | 205.31 |
| Throughput (veh) | 4161 | 3909 | 3987 | 4090 | 3815 | 4157 |


and 42.54, respectively. It is evident that both CycLight and Advance CycLight converges to the most optimal and stable policy with a narrow deviation range.

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-09.jpg?height=568&width=758&top_left_y=730&top_left_x=211)
Figure 6: Training curve of each RL-based controller.

### 4.3.2. Evaluation results

The well-trained and fine-tuned controllers are evaluated across 600 distinct episodes, each with a unique random seed by performing $\zeta(E+1)=\zeta(E)+1$. Various traffic flow patterns are simulated to assess the performance of different controllers. Figure 9 illustrates the average waiting time and the throughput of the whole network for each episode. Both CycLight and Advance CycLight excel in optimizing waiting time by maximizing throughput. Particularly, they outperform the suboptimal BackPressure method by an impressive margin of $8.31 \%$ in terms of reducing average waiting time, as displayed in Table 3.

Furthermore, we designed two representative traffic demands for further evaluation. Figure 10 illustrates the average waiting time over simulation time for the sampled episodes, with Figure 10 (a) and (b) representing medium and high traffic demand, respectively. As anticipated, both CycLight and Advance CycLight exhibit lower congestion levels and faster recovery. They effectively maintain low waiting times even during peak periods, while the other methods fall short. Encouragingly, the experimental results of Scenario B demonstrate that our advanced control strategy in Advance CycLight does not compromise its performance. The robustness of our proposed method against information transmission delay is effectively showcased.

### 4.3.3. Effect of attention mechanism

To clarify how CycLight benefits from attention mechanism, we select an intersection $C$ located at the central traffic grid as the experimental target, observing the trend of its attention scores over the episodes. Accordingly, the neighbors $N_{C}=\{\mathrm{I} 1, \mathrm{I} 2, \mathrm{I} 3, \mathrm{I} 4\}$ depicted in Figure 7 contribute their respective information to $C$ during the training process. Given that the major traffic flows $F 1$ and $F 2$ surpass minor flows $f 1$ and $f 2$ (as shown in Table 1), it becomes evident that Edge 2 and 4 are more prone to severe traffic congestion compared to Edge 1 and 3. As expected, Figure 8 shows that intersection I2 exerts the highest impact on $C$, followed by I4. Consequently, the RL agent stationed at $C$ would dynamically adjust the cycle and splits to accommodate the major traffic flow in the north-south direction.

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-09.jpg?height=575&width=575&top_left_y=1214&top_left_x=1189)
Figure 7: The selected intersection $C$ and its neighbors.

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-09.jpg?height=538&width=723&top_left_y=1955&top_left_x=1115)
Figure 8: Attention scores of intersection $C$.

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-10.jpg?height=881&width=1703&top_left_y=217&top_left_x=177)
Figure 9: Evaluation results over 600 episodes. (a) and (b) depict the average waiting time and throughput, respectively.

![](https://cdn.mathpix.com/cropped/a395a3c0-3ccd-4612-b1ce-118cf452a194-10.jpg?height=670&width=1632&top_left_y=1229&top_left_x=211)
Figure 10: Average waiting time within one episode. (a) for medium traffic demand, while (b) for high traffic demand.

## 5. Conclusions

In this paper, we propose a novel cycle-level RL-based approach, namely CycLight, aiming to enhance the traffic efficiency of the NATSC system. The proposed CycLight adopts the cycle-level TSC logic, leveraging PDQN agents to perform discrete-continuous hybrid actions. By jointly evolving the discrete action and continuous parameters, CycLight aims to identify the optimal cycle length while avoiding exhaustive search of continuous splits. Moreover, we establish a decentralized framework that promotes efficient and scalable cooperation among the agents. To account for the influence of surroundings on the current intersection, an attention mechanism is embedded in the approximating process of DNNs to adjust the weight accordingly. To the best of our knowledge, this is the first paper to adopt MARL with a discrete-continuous hybrid action space for cyclelevel NATSC.

The proposed CycLight approach has been tested using SUMO. Experiments in a large-scale 5*5 traffic grid effectively substantiate the superiority, scalability, and robustness of our approach. Notably, the CycLight surpasses other stateof-the-art methods by exhibiting remarkable reductions in average waiting time and notable improvements in network
throughput. Moreover, our proposed method displays commendable resilience against information transmission delays, as evidenced by the experimental findings derived from the advance control strategy.

For future work, given the flexibility of PAMDP settings offered by CycLight, incorporating pedestrian safety into RL training holds promise. Furthermore, a small-scale field experiment would better illustrate the practical superiority of CycLight, thus bridging the gap between theoretical advancements and real-world applications.

## Acknowledgements

This work was supported in part by the National Key Research and Development Program of China (No. 2022ZD011 5600); and in part by the National Natural Science Foundation of China (No.52072067)

## References

Abdoos, M., 2021. A Cooperative Multiagent System for Traffic Signal Control Using Game Theory and Reinforcement Learning. IEEE Intelligent Transportation Systems Magazine 13, 6-16. doi:10.1109/MITS. 2020. 2990189.
Abdoos, M., Mozayani, N., Bazzan, A.L., 2014. Hierarchical control of traffic signals using Q-learning with tile coding. Applied Intelligence 40, 201-213. doi:10.1007/s10489-013-0455-3.
Abdulhai, B., Pringle, R., Karakoulas, G.J., 2003. Reinforcement learning for true adaptive traffic signal control. Journal of Transportation Engineering 129, 278-285. doi:10.1061/(ASCE)0733-947X(2003)129:3(278).
Casas, N., 2017. Deep Deterministic Policy Gradient for Urban Traffic Light Control , 1-38URL: http://arxiv.org/abs/1703.09035, arXiv:1703.09035.
Chin, Y.K., Lee, L.K., Bolong, N., Yang, S.S., Teo, K.T.K., 2011. Exploring Q-learning optimization in traffic signal timing plan management. Proceedings - 3rd International Conference on Computational Intelligence, Communication Systems and Networks, CICSyN 2011 , 269-274doi:10.1109/CICSyN.2011.64.
Chong, L., Osorio, C., 2018. A simulation-based optimization algorithm for dynamic large-scale urban transportation problems. Transportation Science 52, 637-656. doi:10.1287/trsc. 2016. 0717.
Chu, T., Wang, J., Codecà, L., Li, Z., 2019. Multi-Agent Deep Reinforcement Learning for Large-scale Traffic Signal Control URL: http://arxiv.org/abs/1903.04527, arXiv:1903.04527.
Daganzo, C.F., 1995. The cell transmission model, part II: Network traffic. Transportation Research Part B 29, 79-93. doi:10.1016/0191-2615(94)00022-R.
Genders, W., Razavi, S., 2019. An Open-Source Framework for Adaptive Traffic Signal Control X, 1-11. URL: http://arxiv.org/abs/1909.00395, arXiv:1909.00395.
Han, Y., Wang, M., Li, L., Roncoli, C., Gao, J., Liu, P., 2022. A physics-informed reinforcement learning-based strategy for local and coordinated ramp metering. Transportation Research Part C: Emerging Technologies 137, 103584. URL: https://doi.org/10.1016/j.trc. 2022.103584, doi:10.1016/j.trc.2022.103584.
Haydari, A., Yilmaz, Y., 2020. Deep Reinforcement Learning for Intelligent Transportation Systems: A Survey. IEEE Transactions on Intelligent Transportation Systems 23, 11-32. doi:10.1109/TITS.2020.3008612,arXiv:2005.00935.
Hunt, P.B., Robertson, D.I., Bretherton, R.D., Royle, M.C., 1978. The SCOOT Online Traffic Signal Optimisation Technique. Traffic Engineering \& Control 23, 190-192. URL: https://trid.trb.org/view/186640.
Le, T., Kovács, P., Walton, N., Vu, H.L., Andrew, L.L., Hoogendoorn, S.S., 2015. Decentralized signal control for urban road networks. Transportation Research Part C: Emerging Technologies 58, 431-450. URL: http://dx.doi.org/10.1016/j.trc.2014.11.009, doi:10.1016/j.trc.2014. 11.009, arXiv:1310.0491.
Lee, J., Chung, J., Sohn, K., 2020. Reinforcement Learning for Joint Control of Traffic Signals in a Transportation Network. IEEE Transactions on Vehicular Technology 69, 1375-1387. doi:10.1109/TVT. 2019. 2962514.
Li, B., Tang, H., Zheng, Y., Hao, J., Li, P., Wang, Z., Meng, Z., Wang, L., 2022. Hyar: Addressing Discrete-Continuous Action Reinforcement Learning Via Hybrid Action Representation. ICLR 2022-10th International Conference on Learning Representations, 1-22arXiv: 2109.05490.
Li, L., Lv, Y., Wang, F.Y., 2016. Traffic signal timing via deep reinforcement learning. IEEE/CAA Journal of Automatica Sinica 3, 247-254. doi:10. 1109/JAS.2016.7508798.
Lillicrap, T.P., Hunt, J.J., Pritzel, A., Heess, N., Erez, T., Tassa, Y., Silver, D., Wierstra, D., 2016. Continuous control with deep reinforcement learning. 4th International Conference on Learning Representations, ICLR 2016 - Conference Track Proceedings arXiv:1509.02971.
Lin, Y., Dai, X., Li, L., Wang, F.Y., 2018. An Efficient Deep Reinforcement Learning Model for Urban Traffic Control , 1-10URL: http://arxiv. org/abs/1808.01876, arXiv:1808.01876.
Liu, J., Zhang, H., Fu, Z., Wang, Y., 2021. Learning scalable multi-agent coordination by spatial differentiation for traffic signal control. Engineering Applications of Artificial Intelligence 100, 104165. URL: https:// doi.org/10.1016/j.engappai.2021.104165, doi:10.1016/j.engappai.2021. 104165, arXiv:2002.11874.
Lopez, P.A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flotterod, Y.P., Hilbrich, R., Lucken, L., Rummel, J., Wagner, P., Wiebner, E., 2018. Microscopic Traffic Simulation using SUMO. IEEE Conference on Intelligent Transportation Systems, Proceedings, ITSC 2018-Novem, 2575-2582. doi:10.1109/ITSC.2018.8569938.
Lucian Buşoniu, R.B..B.D.S., 2010. Multi-agent Reinforcement Learning: An Overview. Springer.
Luk, J.Y., 1983. Two traffic responsive area traffic control methods: SCAT and SCOOT. Traffic Engineering \& Control 25.
Masson, W., Ranchod, P., Konidaris, G., 2016. Reinforcement learning with parameterized actions. 30th AAAI Conference on Artificial Intelligence, AAAI 2016, 1934-1940doi:10.1609/aaai.v30i1.10226, arXiv:1509.01644.
Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., Riedmiller, M., 2013. Playing Atari with Deep Reinforcement Learning, 1-9URL: http://arxiv.org/abs/1312.5602, arXiv:1312.5602.
Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A.A., Veness, J., Bellemare, M.G., Graves, A., Riedmiller, M., Fidjeland, A.K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., Hassabis, D., 2015. Human-level control through deep reinforcement learning. Nature 518, 529-533. URL: http://dx.doi.org/10.1038/nature14236, doi:10.1038/nature14236.
Mohajerpoor, R., Saberi, M., Ramezani, M., 2019. Analytical derivation of the optimal traffic signal timing: Minimizing delay variability and spillback probability for undersaturated intersections. Transportation Research Part B: Methodological 119, 45-68. URL: https://doi.org/10.1016/j.trb.2018.11.004, doi:10.1016/j.trb.2018.11.004.
Oh, J., Singh, S., Lee, H., 2016. Control of Memory, Active Perception, and Action in Minecraft. International Conferenceon Machine Learning arXiv:arXiv:1605.09128v1.
Osorio, C., Selvama, K.K., 2017. Simulation-based optimization: Achieving computational efficiency through the use of multiple simulators. Transportation Science 51, 395-411. doi:10.1287/trsc.2016.0673.
van der Pol, E., Oliehoek, F.A., 2016. Coordinated deep reinforcement learners for traffic light control , 8.
Rashid, T., Samvelyan, M., De Witt, C.S., Farquhar, G., Foerster, J., Whiteson, S., 2018. QMIX: Monotonic value function factorisation for deep multi-agent reinforcement Learning. 35th International Conference on Machine Learning, ICML 2018 10, 6846-6859. arXiv:2003. 08839.
Richard S. Sutton, Barto, A.G., 2018. Reinforcement Learning: An Introduction.

Shabestary, S.M.A., Abdulhai, B., Ma, H., Huo, Y., 2020. Cycle-level vs. Second-by-Second Adaptive Traffic Signal Control using Deep Reinforcement Learning. 2020 IEEE 23rd International Conference on Intelligent Transportation Systems, ITSC 2020 doi:10.1109/ITSC45102. 2020. 9294171.
Sunehag, P., Lever, G., Sonnerat, N., Jaderberg, M., 2012. Value-Decomposition Networks For Cooperative Multi-Agent Learning arXiv:arXiv:1706.05296v1.
Thorpe, T.L., Anderson, C.W., 1996. Traffic Light Control Using SARSA with Three State Representations. IBM Corporation .
Varaiya, P., 2013. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies 36, 177-195. URL: http://dx.doi.org/10.1016/j.trc.2013.08.014, doi:10. 1016/j.trc.2013.08.014.
Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł., Polosukhin, I., 2017. Attention is all you need. Advances in Neural Information Processing Systems 2017-Decem, 5999-6009. arXiv:1706.03762.
Wang, Y., Yang, X., Liu, Y., Liang, H., 2018. Evaluation and Application of Urban Traffic Signal Optimizing Control Strategy Based on Reinforcement Learning. Journal of Advanced Transportation 2018. doi:10.1155/2018/3631489.
Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., Zhang, W., Zhu, Y., Xu, K., Li, Z., 2019. Colight: Learning network-level cooperation for traffic signal control. International Conference on Information and Knowledge Management, Proceedings , 1913-1922doi:10.1145/3357384.3357902, arXiv:1905.05717.
Wei, H., Zheng, G., Yao, H., Li, Z., 2018. IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control, 2496-2505doi:10.1145/3219819. 3220096.
Wiering, M., 2000. Multi-Agent Reinforcement Learning for Traffic Light Control. Proc Intl Conf Machine Learning , 1151-1158URL: http://igitur-archive.library.uu.nl/math/2007-0330-200425/wiering_00_multi.pdf.
Xiong, J., Wang, Q., Yang, Z., Sun, P., Han, L., Zheng, Y., 2018. Parametrized Deep Q-Networks Learning : Reinforcement Learning with Discrete-Continuous Hybrid Action Space , 1-18arXiv:arXiv:1810.06394v1.
Yazdani, M., Sarvi, M., Asadi Bagloee, S., Nassir, N., Price, J., Parineh, H., 2023. Intelligent vehicle pedestrian light (IVPL): A deep reinforcement learning approach for traffic signal control. Transportation Research Part C: Emerging Technologies 149, 1-29. doi:10.1016/j.trc.2022.103991.
Zhang, K., Yang, Z., Başar, T., 2019. Multi-Agent Reinforcement Learning : A Selective Overview of Theories and Algorithms. arXiv preprint arXiv:1911.10635 , 1-73arXiv:arXiv:1911.10635v2.


[^0]:    *Corresponding author.
    gyhan@seu.edu.cn (G. Han); lxh_fy97@163.com (X. Liu); xypeng@seu.edu.cn (X. Peng); haowang@seu.edu.cn (H. Wang); yuhan@seu.edu.cn (Y. Han)
    ORCID(s):
    ${ }^{1}$ The first two authors contributed equally to this paper.

