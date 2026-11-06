# Coordination for Connected and Automated Vehicles at Non-signalized Intersections: A Value Decomposition-based Multiagent Deep Reinforcement Learning Approach 

Zihan Guo, Yan Wu, Lifang Wang, Junzhi Zhang


#### Abstract

The recent proliferation of the research on multiagent deep reinforcement learning (MDRL) offers an encouraging way to coordinate multiple connected and automated vehicles (CAVs) to pass the intersection. In this paper, we apply a value decomposition-based MDRL approach (QMIX) to control various CAVs in mixed-autonomy traffic of different densities to efficiently and safely pass the non-signalized intersection with fairish fuel consumption. Implementation tricks including network-level improvements, Q value update by TD ( $\lambda$ ), and reward clipping operation are added to the pure QMIX framework, which is expected to improve the convergence speed and the asymptotic performance of the original version. The efficacy of our approach is demonstrated by several evaluation metrics: average speed, the number of collisions, and average fuel consumption per episode. The experimental results show that our approach's convergence speed and asymptotic performance can exceed that of the original QMIX and the proximal policy optimization (PPO), a state-of-the-art reinforcement learning baseline applied to the non-signalized intersection. Moreover, CAVs under the lower traffic flow controlled by our method can improve their average speed without collisions and consume the least fuel. The training is additionally conducted under the doubled traffic density, where the learning reward converges. Consequently, the model with maximal reward and minimum crashes can still guarantee low fuel consumption, but slightly reduce the efficiency of vehicles and induce more collisions than the lower-traffic counterpart, implying the difficulty of generalizing RL policy to more advanced scenarios.


Index Terms-Intersection Management, Deep Reinforcement Learning, Multi-agent Reinforcement Learning

## I. Introduction

Copyright (c) 2015 IEEE. Personal use of this material is permitted. However, permission to use this material for any other purposes must be obtained from the IEEE by sending a request to pubs-permissions@ieee.org.

This work is financially supported by the Institute of Electrical Engineering Chinese Academy of Sciences (E1553301).
Z. Guo, Y. Wu, L. Wang are with the Key Laboratory of Power Electronics and Electric Drives, Institute of Electrical Engineering Chinese Academy of Sciences, Beijing 100190, China and also with University of Chinese Academy of Sciences, Beijing 100190, China. J. Zhang is with the State Key Laboratory of Automotive Safety and Energy, Department of Automotive Engineering, Tsinghua University, Beijing 100084, China. (Email: zh_guo97@163.com; wuyan@mail.iee.ac.cn; wlf@mail.iee.ac.cn; jzhzhang@mail.tsinghua.edu.cn)
*The corresponding author is Yan Wu and Lifang Wang. All questions about this paper should be sent to email wuyan@mail.iee.ac.cn and wlf@mail.iee.ac.cn

Digital Object Identifier 10.1109/TVT.2022.3219428

THE traffic congestion and potential accidents in urban areas result from the growing urbanized population and the resulting rise in vehicle demands. It has imposed challenges to the modern transportation system. In 2014, people in cities suffered 6.9 billion hours more wasted time on the road, and the extra fuel consumption was about 3 billion gallons. [1]. Fortunately, CAVs-related technologies, such as vehicleto-vehicle communication (V2V) and vehicle-to-infrastructure communication(V2I), empower vehicles to expand their line of sight to obtain more information about the surroundings, e.g., the position, speed of all cars and other road participants within the communication range of road infrastructures [2]. Consequently, it is possible and beneficial for vehicles to cooperate with others to acquire safe and efficient traffic.

According to the literature, the most straightforward attempt to manage the traffic at an intersection is to build traffic lights. For instance, the manual [3] uses a pre-defined signal phase and timing (SPaT) plan to handle steady traffic conditions. P. Varaiya [4] designs a greedy policy such that the infrastructure can select the signal phase maximizing the pressure. However, these schemes still have several limitations: 1) they cannot eliminate the stop delay of vehicles during the red phase; 2) if the traffic of each incoming approach distributes equally, the overall efficacy could be undermined [5]. Therefore, one branch develops adaptive traffic signal control (ATSC) strategies based on deep reinforcement learning (DRL). H. Wei, et al., [6] propose a mix of online and offline RL framework based on deep Q network (DQN) with the state defined by queue length, waiting time, traffic signal phase, etc., discrete action determining if the traffic light can change its phase, a reward function including the sum of queue length and delay, etc.

Another line of work is to forsake traffic signals and employ the RL framework to control one or more vehicles. The authors of the paper [7] train an RL agent based on deep Q-learning. The goal is to navigate an ego vehicle with limited sensing ability to pass the road. The action space is represented in three different macro ways (time-to-go, sequential actions, and creep-and-go), and the empirical results show that the DQN agent can beat the rule-based time-to-collision (TTC) method in most scenarios. Nonetheless, one of the drawbacks is that a specific car-following model describes the behavior of the surrounding cars not controlled by DQN, and hence behaviors out of the scope of such a model are not well-comprehended
by RL-controlled vehicles. In research [5], a gradient-based RL agent (i.e., proximal policy optimization, with abbreviation PPO) is trained with the help of a fixed environment model. The simulation results are more sample efficient and robust to the environmental noise as appropriate imagination depth is selected than the pure PPO approach and more computationally efficient than the conventional centralized optimization-based algorithm. Moreover, E. Vinitsky et al. [8] propose a FLOW framework, a benchmark for applying RL in mixed-autonomy scenarios, including intersections with and without traffic signals, merging, and bottleneck scenarios. Furthermore, they also test the performances of two RL algorithms, Trust Region Policy Optimization (TRPO) and PPO, and the other two non-RL baselines. These RL approaches are better solutions for merging scenarios. B. Peng et al. [9] expand the figureeight scenario in the FLOW benchmark to a two-lane nonsignalized intersection and control two CAVs to reduce the queuing phenomenon. Besides, the enthusiasm of researchers applying DRL or deep learning (DL) methods to the scenarios beyond the intersection, such as ramp metering and estimating the traffic incident duration, is growing [10], [11].

However, directly deploying single-agent RL framework to multi-agent cooperative setting can cause the non-stationarity problem [12]. Intended to conquer this problem, a centralized training and decentralized execution (CTDE) framework appears in the field of multi-agent deep reinforcement learning (MDRL). Firstly, the decentralization scheme is easy to implement but brings about instability to learning as the environment is dynamically changing with other agents' learning and explorations. On the other hand, it is granted that the centralization architecture can overcome the non-stationarity, splicing all agents' joint actions and observations impairs its scalability to large-scale applications when thousands of agents are involved [13]. The basic procedure of the CTDE framework is to use the global states for training and to deploy the learned model in a decentralized fashion when the training has been completed. One instantiation of the CTDE framework is to employ the value decomposition mechanism. One mode is to decompose the total fitted Q value directly into the sum of each agent's approximate Q value during training, called the value decomposition networks (VDNs) [14]. However, VDN does not fully exploit the benefits of adding global states during training, which has potential to increase the representing power of joint action-value functions. Therefore, QMIX [15] creatively employs a monotonic constraint to achieve better expressivity of the centralized actionvalue function. Although a band of research endeavors to relax the monotonicity constraint of QMIX theoretically [16], [17], a recent study [18] manifests that QMIX can gain the stateof-the-art average score at StarCraft Multi-agent Challenge (SMAC) task [19] after fine-tuning with some code-level tricks. Another important work is based on policy gradient to solve a multi-agent continuous control task (MADDPG) [20]. However, the computational complexity of MADDPG architecture increases with the number of agents, which is detrimental to its scalability.

The key contributions of our work are: 1) Adding several implementation tricks to the original QMIX algorithm, including employing the eligibility traces, reward clipping, and network-level improvements. 2) Using modified QMIX to control multiple vehicles (8 vehicles in total) at the nonsignalized intersection with four road segments and eight lanes in mixed-autonomy traffic, where human-driven vehicles (HDVs) are simulated by Intelligent Driver Model(IDM). 3) Compared to the PPO algorithm, our approach can improve the average speed, average delayed time, and average fuel consumption and simultaneously assure safety.

The rest of this paper is arranged as follows. Section II. gives a concise introduction of the necessary background knowledge of DRL and principles behind the QMIX approach, and Section III. transforms the coordination problem of multiple CAVs at the intersection into an RL framework. Section IV. elaborates on the control flow of the QMIX algorithm and code-level tricks we employed for fine-tuning. Section V. illustrates the simulation settings and exhibits the empirical results. Section VI. provides the summary and the works in the future.

## II. Preliminaries

## A. Decentralized POMDP

The decentralized partially observable Markov decesion process(Dec-POMDP) [21] describes a fully cooperative multiagent setting with partial observation. It is defined as a tuple $G=\left(I, S,\left\{A_{i}\right\}, T, r,\left\{\Omega_{i}\right\}, O, \gamma\right)$, in which $I \in \mathbb{R}^{N}$ is the finite set of all agents contained in the problem, $s \in S$ denotes the true state of the environment. $A_{i}$ is a finite set of actions of agent $i \in I$, and the space of joint actions is defined as $A=\times_{i} A_{i}$ ( × is the operator of Cartesian product) and $\hat{a} \in A$ represents the joint actions taken by all agents. $T: S \times A \times S \rightarrow \mathbb{R}$ is a state transition probability function, which is defined as $T\left(s, \boldsymbol{a}, s^{\prime}\right)=\operatorname{Pr}\left(s^{\prime} \mid \boldsymbol{a}, s\right)$. A reward function $r: S \times A \times S \rightarrow \mathbb{R}$ is a scalar received by the team of all agents, which means the individual reward cannot be offered in Dec-POMDP setting. $\Omega_{i}$ is denoted as a finite set of observations for each agent $i \in I$ and correspondingly $\Omega=\times_{i} \Omega_{i}$ the set of joint observations. An observation probability function is $O: S \times A \times \Omega \rightarrow[0,1]$ with the joint actions and observations (where $o_{i} \in \Omega_{i}$ and $\boldsymbol{o} \in \Omega$ ) as independent variables, which is subtly different from that in POMDP. Hence, $O\left(\boldsymbol{o}, \boldsymbol{a}, s^{\prime}\right)=\operatorname{Pr}\left(\boldsymbol{o} \mid \boldsymbol{a}, s^{\prime}\right)$. The last element $\gamma$ is described as the discount factor.

## B. Deep Q-learning

Deep Q-learning algorithm [22] utilizes an approximate function parameterized by $\theta$ to represent the action-value function $Q(\cdot)$ and employs a replay buffer to store the transition data $\left(s, a, r, s^{\prime}\right)$ at each time step for the purpose of stabilizing the policy training, where the action $a$ taken by the agent in state $s$ leads to next state $s^{\prime}$. To update the parameter of deep Q networks (DQNs), a mini-batch with size $b$ is sampled from the replay buffer, and the following loss function based on TD-error is minimized:

$$
\mathcal{L}(\theta)=\sum_{i=1}^{b}\left[\left(y_{i}^{\text {target }}-Q(s, a ; \theta)\right)^{2}\right]
$$

where $y^{\text {target }}=r_{t}+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime} ; \theta^{\prime}\right) . \theta^{\prime}$ is the parameter of the target network that replicates the network $\theta$ for a fixed period and keeps unvarying.

## C. Independent Q-learning and VDNs

One straightforward way to solve a multi-agent problem is to transform it into a combination of single-agent problems in which each agent resides in the same environment. One of the earliest methods with this idea is called independent Qlearning (IQL) [23]. However, the concurrently and constantly changing policies of multiple agents force the IQL to experience the non-stationarity problem, and consequently, the convergence of this algorithm cannot be guaranteed. Nonetheless, the performance of IQL is not overshadowed by this risk of divergence, and when researchers tackle with cooperative or competitive games, IQL becomes a common benchmark [24].

Conversely, Sunehag et al. comes up with an MDRL algorithm called VDNs intended to utilize individual action-value function $Q_{i}\left(\tau_{i}, a_{i} ; \theta_{i}\right)$ with local trajectory $\tau_{i}$, local action $a_{i}$, and parameters $\theta_{i}$ to estimate a joint value function $Q_{\text {tot }}(\boldsymbol{\tau}, \mathbf{a})$, where $\boldsymbol{\tau} \in \mathcal{T}^{N}$ is a joint action-observation history trajectory, and $\boldsymbol{a} \in A^{N}$ is a joint action. The decomposition formula is shown as follows.

$$
Q_{t o t}(\boldsymbol{\tau}, \boldsymbol{a})=\sum_{i=1}^{N} Q_{i}\left(\tau_{i}, a_{i} ; \theta_{i}\right)
$$

The loss function of VDNs is the same as eq. (1) except that $Q$ is substituted by $Q_{t o t}$. The convenience of the value decomposition mechanism is that it can avoid the combinatorial nature of multi-agent problems since each value function approximator only employs the local trajectory and action of each learning agent [13].

## D. The Key Insights of QMIX

There are two key aspects of the QMIX framework, consisting of the individual-global-max (IGM) principle [16] and the monotonicity constraint proposed in QMIX.

The IGM principle states as follows. The optimal joint action derived from the global maximization of the joint action-value function $Q_{\mathrm{jt}}: \mathcal{T}^{N} \times A^{N} \rightarrow \mathbb{R}$ (where $\boldsymbol{\tau} \in \mathcal{T}^{\mathcal{N}}$ is a joint action-observation history trajectory) of a team of agents is equivalent to a collection of individually maximized action-value function $\left[Q_{i}: \mathcal{T} \times A \rightarrow \mathbb{R}\right]_{i=1}^{N}$.

$$
\underset{\mathbf{a}}{\arg \max } Q_{\text {tot }}(\boldsymbol{\tau}, \boldsymbol{a})=\left(\begin{array}{c}
\arg \max _{a_{1}} Q_{1}\left(\tau_{1}, a_{1}\right) \\
\vdots \\
\arg \max _{a_{N}} Q_{N}\left(\tau_{N}, a_{N}\right)
\end{array}\right)
$$

Moreover, the monotonicity constraint is one sufficient condition of eq. (3)

$$
\frac{\partial Q_{t o t}(\boldsymbol{\tau}, \mathbf{a})}{\partial Q_{i}\left(\tau_{i}, a_{i}\right)} \geq 0, \quad \forall i \in I
$$

A thorough procedure of QMIX and some implementation tricks added to it in our work is illustrated in Section IV.

## III. Problem Statement and Formulation

## A. Problem Statement

We construct an isolated and non-signalized intersection with four ways and two lanes (composed of left-turn and through movements) to solve the CAVs coordination problem under different mixed-autonomy traffic densities of 150veh/hour/lane and 300veh/hour/lane. These density values of traffic flow used in our work are referred to as the parameters of the Grid scenario in research. [8]. Moreover, we employ modified QMIX to coordinate 8 CAVs from each lane. When some of the CAVs leave the intersection, the vehicle behind it will be controlled by the MDRL algorithm, and the rest of the HDVs residing in the control zone will be simulated by the IDM model. The whole simulation is implemented in opensourced Simulation of Urban Mobility (SUMO) simulator, as illustrated in Fig. 1.

![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-03.jpg?height=477&width=791&top_left_y=920&top_left_x=1124)
Fig. 1. Illustration of intersection with four road segments and two lanes. 8 DRL-controlled CAVs are colored in red, and IDM-controlled HDVs in this scenario are colored in yellow. The ranges of intersection and control zone are also shown in this figure.

IDM is a typical model aiming to control the mixed traffic at the intersection [25] and can accurately represent driver behavior in the real-world [26]. This controller sends the acceleration command as follows,

$$
a_{I D M}=a\left[1-\left(\frac{v}{v_{d}}\right)^{\delta}-\left(\frac{s^{*}(v, \Delta v)}{s}\right)^{2}\right]
$$

where $a$ is the acceleration term, $v_{d}$ is the expected speed, $\delta$ serves as an acceleration exponent, the vehicle's actual headway is denoted by $s, \Delta v$ marks the speed difference between the ego and the lead vehicle, and $s^{*}(\cdot)$ is a function of the speed and the speed difference, which is expressed as:

$$
s^{*}(v, \Delta v)=s_{0}+\left(\max \left(0, v T+\frac{v \Delta v}{2 \sqrt{a b}}\right)\right)
$$

In which $s_{0}$ represents the minimum gap, $T$ is a time gap, the comforTable.deceleration is denoted as $\Delta v$. The corresponding parameters adopted in this paper are presented in Table.I.

The lateral movements of all cars are fixed by the routes built in SUMO, and the longitudinal motion control is given by:

$$
\begin{aligned}
& x^{i}(t+1)=x^{i}(t)+v^{i}(t) \cdot \Delta+\frac{1}{2} a^{i}(t) \cdot \Delta^{2} \\
& v^{i}(t+1)=v^{i}(t)+a^{i}(t) \cdot \Delta,
\end{aligned}
$$

TABLE I
IDM parameters
| Parameters | Value |
| :--- | :--- |
| Desired Speed | $15 \mathrm{~m} / \mathrm{s}$ |
| Time Gap | 1.0s |
| Minimum Gap | 5.0m |
| $\delta$ for Acceleration Exponent | 4 |


where $x^{i}(t)$ is the travelling distance of vehicle $i$ at time step $t, v^{i}$ and $a^{i}$ denotes the velocity and acceleration of vehicle $i$ at time step $t$. The discrete time step is $\Delta$. Our approach outputs the acceleration of each vehicle.

## B. RL Formulation

The coordination problem has the following assumptions:

a) CAVs can communicate perfectly with each other during the training process.
b) Each CAV can only observe its own position, speed. Moreover, to make this application partially observable, CAVs are set not to observe the information of HDVs surrounded.
c) The lateral behaviors of CAV are predefined.
d) The behaviors of HDVs are controlled by IDM.

The main goal of our distributed controller is to output the longitudinal acceleration for each vehicle. Depending on those assumptions, the transform to RL problem is shown as follows.

1) State, observation and action space: The observation space of each CAV contains the following information (the notations are consistent with that in the Dec-POMDP definition):

$$
o^{i}=\left[x_{i}, y_{i}, v_{i}\right]
$$

in which $\left[x_{i}, y_{i}, v_{i}\right]$ presents the individual vehicle's ( $i=$ $1,2, \ldots, 8)$ position in Cartesian coordinated originated at the intersection center and speed respectively. Consequently, the global state space is simply the concatenation of all individual's observations, i.e., $s=\left[o^{i}\right]_{i=1}^{N}$, where $N$ is the number of controlled CAVs.

As for the actions taken by the agents, some RL research endeavors to deal with the continuous action to control realworld robotic tasks [20], [27]. However, we construct a discrete action space for the purpose of lower computational demand. It is natural to extend the dimensions of the discrete action space for controlling the agents at a smaller granularity level when applied to real-world scenarios. The definition of action and joint action space is shown as follows, the individual action space is $a^{i}=\left[\left[a_{j}\right]_{j=1}^{p}, 0,\left[d_{j}\right]_{j=1}^{p}\right]$ coded in a one-hot manner, where $p$ denotes the granularity of discretization. Only one element can be selected at each time step. For example, an action may be [1, 0, 0, 0, 0, 0, 0] (where $p=3$ ), meaning that the agent $i$ will accelerate with $a_{1}$. The acceleration and deceleration is clamped not to surpass the corresponding extremums. The joint action space is the concatenation of individual action, $\left[a^{i}\right]_{i=1}^{N}$.To facilitate the policy training, we collect the history action-observation trajectories as $\tau^{i}=\left(o^{i} \times a^{i}\right)$ for each agent. Moreover, the action masking mechanism similar to the work [19] is incorporated into the design of valid action spaces of agents. Specifically, when the vehicle approaches the other within the minimal head-to-tail distance, it must slow down with available discrete deceleration values.
2) Reward setting: Designing the reward function in the RL algorithm is of paramount significance, implicitly influencing the convergence speed and asymptotic performance of the algorithm. Empirically, more negative rewards can stimulate the agent to finish the episode with minimal timesteps due to cumulative punishments. On the other hand, more positive rewards motivate the agents to gather more prizes as they can, hence consuming more timesteps.

In our scenario, the vehicles need maximize their speed, and simultaneously guarantee safety within an episode. As a result, our reward function is composed of three macro perspectives: 1) traffic efficiency; 2) collision avoidance (for safety);

As for the efficiency, the low-speed and the long waiting time at the control and intersection zone can be penalized, and the higher speed than the predefined threshold is encouraged. The expression is shown as:

$$
r_{e f f}=-\sum_{i=1}^{N} \alpha_{1} \cdot \mathbb{I}\left(v_{i}<V_{\min }\right)+\sum_{i=1}^{N} \alpha_{2} \cdot v_{i}
$$

in which $\mathbb{I}(\cdot)$ is the indicator function denoting that the function value is set to 1 if $v_{i}<V_{\text {min }}$ (where $v_{i}$ is the normalized speed ranging from 0 to $1, V_{\text {min }}$ is the minimal allowed speed for vehicles in this scenario), or 0 otherwise. The rest of parameters: $\alpha_{1}, \alpha_{2}$ are adjustable during the training.

The safety of each vehicle can be guaranteed by the setting of the reward function such that the collision cases can be severely punished. This part is formulated as follows:

$$
r_{c a}=-\sum_{i=1}^{N} \alpha_{3} \cdot \mathbb{I}(\text { Collision })
$$

where the collision is detected by the relative distance of vehicles. Compared to enumerating all conflict points at the intersection, this setup can reduce the computational complexity and ease the implementation in practice. $\alpha_{3}$ is also a variable parameter during the training.

Besides, in our scenario, each episode with a fixed length will record the number of collision times where the collision criterion is that the relative distance of two vehicles (head-totail distance) is smaller than the predefined threshold shown in Table.II

## IV. Methods

## A. Architecture of QMIX Algorithm

The framework of QMIX with a detailed description of input and output is shown in Fig. 2. The agent network and mixing network are two pedestals of this approach from the forward perspective and all controlled agents share the same networks (i.e., parameter sharing). The merit of parameter sharing is that it can considerably avoid the scalability issue as the dimension of action space does not explode with the increasing number of learning agents. The input to the agent network is the local

![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-05.jpg?height=892&width=853&top_left_y=196&top_left_x=180)
Fig. 2. The overall architecture of QMIX algorithm with specified input and output using the related definitions of intersection scenario, where FC is short for fully connected layer, the alphanumeric description after FC aims to distinguish each FC layer and GRU for the gated recurrent network.

observation vector of each vehicle plus its identification vector coded in one-hot form. It outputs the estimate of action value $Q_{i}$ of the agent $i$ which is fed into the mixing network. The mixing network then takes as input the global state of the environment plus the estimate of actions values. It utilizes the hypernetworks composed of several fully connected network layers with different activation functions such as rectified linear unit (ReLU) units [28] to compute the weights and biases $W_{1}, W_{2}, b_{1}, b_{2}$. One further significant remark is that the hypernetwork uses an absolution operation to generate weights $W_{1}, W_{2}$ such that the monotonicity constraint can be properly enforced and hence makes it a sufficient condition for IGM principle.

The eventual output of the mixing network is $Q_{\text {tot }}$, a rough estimate of the immediate team reward after the joint actions are taken by agents. The parameters of all networks are updated by the gradient descent algorithm by computing the gradient of the loss function. The full implementation of QMIX is based on Pytorch [29], a machine learning library. During the training, each agent adopts the $\epsilon$-greedy policy ( $\epsilon$ controls the balance of exploration and exploitation of each agent, decreasing with the rising number of training steps) to choose the action.

## B. Implementation Tricks

Recent work demonstrates that improving the code-level implementations of QMIX can positively affect its asymptotic performance [18]. Therefore, we are inspired to perform the following tricks:

1) The eligibility traces based on Peng's Q( $\lambda$ ) [30] method is exploited in our work. This trick empirically enables QMIX to become stable and converge faster and avoids the significant bias against bootstrap returns caused by non-sufficiently trained Q networks [18]. The formula of Peng's Q( $\lambda$ ) for the mixing network is shown below:

$$
\begin{aligned}
& G_{l}^{\lambda} \doteq(1-\lambda) \sum_{n=1}^{\infty} \lambda^{n-1} G_{l: l+n} \\
& G_{l: l+n} \doteq \sum_{t=l}^{l+n} \gamma^{t-l} r_{t}+\gamma_{n+1} \max _{\boldsymbol{a}} Q_{t o t}\left(\boldsymbol{\tau}, \boldsymbol{a}, s_{t} ; \theta_{t o t}\right)
\end{aligned}
$$

in which $G_{l}^{\lambda}$ replaces the $y^{\text {target }}$ in eq. (1), and $\lambda$ is the discount factor of traces with the property that $\prod_{l=1}^{t} \lambda=1$ when $t=0$.
2) Clipping the reward at each time step to a fixed range can stabilize the training for deep Q learning [22]. We regard this range as an adjusTable.parameter, and the value is shown in Table. III.
3) Network-level improvements: after tweaking the components at the network level, we find out that it is useful to alter the optimizer of the QMIX from RMSProp [15] to Adam [31] with exponentially decaying learning rate [32], improve the initialization of network parameters from a uniform distribution to the Xavier normal distribution [33], and employ the orthogonal initialization for GRU. The experimental results in section V show the improved efficacy of QMIX with our implementation tricks compared to the original one.

## V. Simulation and Analysis

## A. Experimental Settings

For clarity, Fig. 1 illustrates the DRL-controlled CAVs colored in red and IDM-controlled HDVs colored in yellow, and Table.II shows the parameters of our simulation environment established on SUMO 1.10.0. To ease the implementation and environment construction, we set the lane length of each road segment to 100m, and vehicles in traffic flow with different density values (150 and 300veh/hour/lane) approach the intersection at random speeds. Moreover, the absolution value of discretization granularity of acceleration and deceleration is symmetric, $[1.5,2.5,3.5] \mathrm{m} / \mathrm{s}^{2}$.

Table.III summarizes all parameters related to the RL problem, specifying the dimensions of state, action space, and maximum steps of one episode.

To the best of our knowledge, PPO is the most commonly used DRL algorithm applied to the non-signalized intersection [5], [8], [9], [25]. The parameters of the PPO we implement are shown in Table. V. Hence, we first train two MDRL algorithms, including the original and modified QMIX and one single-agent DRL algorithm PPO, in the scenario with the traffic flow of the density 150veh/hour/lane. Afterward, the density of traffic flow is doubled to 300veh/hour/lane, and on which the modified QMIX policy is trained. Furthermore, all training processes are conducted under three random seeds to exclude the influence of randomness. During the training phase, the policy with the maximum reward and the minimum number of collisions is stored and evaluated by average speed and fuel consumption metrics. Besides, the hyperparameters

TABLE II
Simulation parameters.
| Parameters | Value |
| :--- | :--- |
| Lane Length | 100m |
| Lane Width | 3.2m |
| Length of CAV | 5m |
| Maximal Allowed Speed of CAV | 15 m/s |
| Initial Speed of All CAVs | random |
| Minimal Allowed Speed of CAV | $2 \mathrm{~m} / \mathrm{s}$ |
| Acceleration Granularity | $[1.5,2.5,3.5] \mathrm{m} / \mathrm{s}^{2}$ |
| Deceleration Granularity | $[-1.5,-2.5,-3.5] \mathrm{m} / \mathrm{s}^{2}$ |
| Safe Relative Distance at Intersection | 0.2m |
| SUMO Version | 1.10.0 |


TABLE III
RL environment parameters
| Parameters | Value |
| :--- | :--- |
| The Number of Controlled CAVs | 8 |
| Discrete Time Step | 0.1s |
| Episode Timesteps | 200 |
| Dimension of Individual Observation Space | 10 |
| Dimension of Individual Action Space | 7 |
| Dimension of Global State Space | 80 |
| Maximum Reward at Each Step | 10 |
| Minimum Reward at Each Step | -5 |


of the QMIX algorithm and some tricks-related parameters throughout the training stage are jointly summarized in Table.IV. All simulations were conducted on a single computer with 3.7GHz Intel(R) Core(TM) i7-8700K CPU and NVIDIA GeForce RTX 2080 GPU.
B. Comparison of QMIX policy and PPO under a fixed traffic density

We first compare the learning performance comprising

TABLE IV
Hyperparameters in QMIX training
| Parameters | Value) |
| :--- | :--- |
| FC_A1 | [16, 64] |
| GRU | [64, 64] |
| FC_A2 | [64, 3] |
| FC_W1 | [64, 256] |
| FC_b1 | [64, 32] |
| FC_W2 | [64, 32] |
| FC_b21 | [64, 32] |
| FC_b22 | [32, 1] |
| Total Training Timesteps | 1500000 |
| Optimizer | Adam |
| Learning Rate | $1 \times 10^{-4} \rightarrow 0$ |
| Initial Value of $\epsilon$ in $\epsilon$-greedy Policy | 1.0 |
| Terminate Value of $\epsilon$ | 0.05 |
| Annealing Steps for $\epsilon$ | 100000 |
| Batch Size | 64 |
| $\lambda$ in $\mathrm{Q}(\lambda)$ | 0.4 |
| Target Update Cycle | 100 |
| learning rate decay | 0.991 |
| $\alpha_{1}$ | 0.5 |
| $\alpha_{2}$ | 1.0 |
| $\alpha_{3}$ | 5 |


TABLE V
Parameters of PPO
| Parameters | Value |
| :--- | :--- |
| Discount factor $\gamma$ | 0.99 |
| $\lambda$ | 0.95 |
| Clip range $\epsilon$ | 0.2 |
| Total timesteps | 1500000 |
| Minibatch size | 8 |
| Epoch | 4 |
| Learning rate | $0.0003 \rightarrow 0$ |
| Hidden layer number | 2 |
| Hidden units number | 128 |
| Initialization | orthogonal |
| Optimizer | Adam |


the change of episode reward and the number of collisions in one episode, as shown in Fig. 3, in which the maximal and minimal values determine the shaded area implying the variance in each subplot. In Fig. 3a, the episode reward of the modified QMIX first climbs quickly to nearly the maximum value under the effect of Xavier normal and orthogonal initialization schemes introduced in section IV. As the progress of active exploration, agents may first fall into poor decisions, in which the episode reward collapses. Then they learn from their erratic experiences and gradually find the correct action, as they change the strategy from exploration to exploitation. In the end, the episode reward for the modified QMIX converges with the minimum variance compared to the other two methods. The variance of episode reward for the original QMIX is monstrous, which may be caused by the lack of reward clipping, the absence of eligibility traces, and network-level improvements. Moreover, it does not converge, and the mean of its asymptotic performance is significantly lower than the modified counterpart.

Moreover, although the learning performance of PPO stays superior at the beginning of the training, it becomes weakened with the exploration progress, and its final mean of the episode reward declines and becomes lower than that of the modified QMIX with more variance. In Fig. 3b, the number of collisions of modified QMIX finally converges to nearly zero with slight fluctuation. Unsurprisingly, the values in the curves of the other two intend to diverge as the progress of training, which raises the safety issue and indicates the divergence of these two algorithms.

During the training process, we store the model of each DRL or MDRL algorithm with the highest reward and the lowest number of crashes. Moreover, we take the snapshots of the trained QMIX policy with implementation tricks to intuitively illustrate its emergent behaviors under the traffic flow of 150veh/hour/lane, as shown in Fig. 4. Since this traffic density is relatively low, each road segment for a particular time duration only contains CAVs, and after they pass through the intersection safely, a time period in which there are no vehicles exists. At 3.7 s , CAV 5 enters the junction with a maximal speed of 15m/s, and the rest of the vehicles on the road attempt to accelerate. Afterward, at 6.5 s , vehicle 4 leaves the intersection zone with maximum

![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-07.jpg?height=1332&width=810&top_left_y=198&top_left_x=198)
Fig. 3. The training process of the modified QMIX, the original QMIX and PPO. including (a) the change of episode reward, and (b) records of the change of the number of collisions per episode. The experiments are conducted under three random seeds.

speed, and vehicles 0,2 , and 6 speed up to enter the junction. Only one vehicle (with index 1) enters the intersection at 9.2s. Finally, vehicles 3 and 7 enter the zone, and the others accelerate to maximum speed to leave the control zone.

Then we evaluate the stored models of these three algorithms under three metrics: (1) The change of average speed of all vehicles in the scenario with timestep in one episode. (2) The change of average fuel consumption of all vehicles with timestep per episode. (3) The number of collisions per episode for these three algorithms. These experimental results are recorded as Fig. 5 and Table. VI. In Fig. 5a, the speed pattern of the modified QMIX model first moves up from the initial speed value and swiftly reaches nearly the maximum speed. The climbing phase and plateau of speed correspond to the time duration when vehicles enter and leave the intersection and finally leave the control zone, respectively. The zero average speed afterward in this curve represents a period where no vehicle is on the road since one group of CAVs controlled by QMIX efficiently leaves the intersection,

![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-07.jpg?height=748&width=862&top_left_y=208&top_left_x=1089)
Fig. 4. A set of snapshots produced by SUMO-GUI at different timesteps with several illustrative marks aims to demonstrate the efficacy of the modified QMIX policy to coordinate vehicles at a non-signalized intersection under the traffic flow of 150veh/hour/lane. The color of each vehicle marks its current speed.

and the next group is awaiting to be generated by the SUMO simulator. The longer this period becomes, the more efficient the traffic can be under lower traffic density. This phenomenon will disappear when the traffic density increases, as shown in the next subsection. The line graph of fuel consumption follows an approximate opposite trend with some spikes as shown in 5b. The average fuel consumed by all vehicles on the road decrease with fluctuations as they speed up, and the spikes appear when vehicles drive to their maximum speed or constantly change their decisions of accelerating or slowing down.

However, the other two methods' speed and fuel consumption patterns are not as clear as the modified QMIX. Concerning the speed profile of vehicles controlled by the pure QMIX model, the speed-increasing rate and the duration of zero speed are lower than the modified one. Vehicles frequently change their speed, leading to variations during the climbing phase. The behavior of more frequent alternation between the acceleration and deceleration emerges in the baseline case (PPO), causing the traffic inefficiency and more consumption of fuels shown in 5b. As summarized in Table.VI, vehicles controlled by the modified QMIX can drive with the most significant average speed at 13.52m/s and consume the least average fuel of 2.06ml/s among these three approaches. Noticeably, these values are computed by wiping out the zero-speed duration. Moreover, these two QMIX methods can eliminate the phenomenon of vehicle crashes, but PPO cannot.

## C. Comparison of results on different scenario cases

In this part, we double traffic density to 300veh/hour/lane and retrain our modified QMIX algorithm for this scenario. The influence of more vehicles on the training process is first demonstrated, where the randomness of learning is eliminated

![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-08.jpg?height=1392&width=825&top_left_y=191&top_left_x=198)
Fig. 5. (a) The average speed of all vehicles on the road, where CAVs are controlled by the stored policies (the modified QMIX, the original QMIX, and PPO) in one episode. (b) The average fuel consumption of all vehicles on the road, in which CAVs are controlled by stored policies (the modified QMIX, the original QMIX, and PPO) in one episode.

TABLE VI
Comparison of QMIX and PPO
|  | Ours | Original QMIX | PPO |
| :--- | :--- | :--- | :--- |
| Average speed | $13.52 \mathrm{~m} / \mathrm{s}$ | $11.32 \mathrm{~m} / \mathrm{s}$ | $10.48 \mathrm{~m} / \mathrm{s}$ |
| Average fuel consumption | $2.06 \mathrm{ml} / \mathrm{s}$ | $2.20 \mathrm{ml} / \mathrm{s}$ | $2.27 \mathrm{ml} / \mathrm{s}$ |
| Collisions | 0 | 0 | 4 |


by training on three random seeds, similar to the previous subsection. Then we evaluate the average speed, fuel consumption, and the number of collisions of the stored model with the maximum reward and the minimum crashes during the training stage and compare it with its counterpart in the 150veh/hour/lane scenario.

Some insights can be obtained from the learning curves in Fig. 6 under different traffic densities. In general, the rewardlearning processes under both scenarios (Fig. 6a) eventually converge. Both demonstrate substantial variances (as shown

![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-08.jpg?height=1326&width=812&top_left_y=204&top_left_x=1109)
Fig. 6. The training process of applying the modified QMIX algorithm to different traffic densities with values 150veh/hour/lane and 300veh/hour/lane under three random seeds. (a) The change of episode reward under two different traffic densities, and (b) the change of the number of collisions under two different traffic densities.

in the shaded area) during the early heavy exploration period. When agents explore the environment, the reward signal may dramatically fall due to the wrong decision sequences of different acceleration or deceleration values, despite the problem formulation containing the action masking mechanism described in the previous section. Seemingly, the task of coordinating fewer vehicles on the road may cripple policy training. The reason may be that this circumstance brings more local optima to the learning process and confuses the algorithm not to find the global optimum, obtaining the maximal reward and lowest collisions. Further, the reward under the scenario with more dense traffic asymptotically exceeds the counterpart of lower traffic flow since more vehicles with high speed can accumulate more rewards during one episode (Eq. 9). The convergence of our modified QMIX applied to both scenarios validates its efficacy. In Fig. 6b, at the beginning, the car crashes is substantially higher than the period afterward. Although these values under both scenarios tend to converge as the learning rewards, the scenario of more vehicles on the road eventually demonstrates slightly more crashes than the

TABLE VII
Comparison under different densities
|  | 150veh/hour/lane | 300veh/hour/lane |
| :--- | :--- | :--- |
| Average Speed | 13.52m/s | $12.61 \mathrm{~m} / \mathrm{s}$ |
| Average Fuel Consumption | $2.06 \mathrm{ml} / \mathrm{s}$ | 1.82ml/s |
| Collisions | 0 | 4 |


lower traffic scene.
We store the model with the maximum reward and the minimum crashes during the training stage as the previous subsection does and compare it with the model under the traffic flow of 150veh/hour/lane using the same three metrics. First, from Fig. 7a and Fig. 7b, both of the zero plateaus under the traffic density of 150veh/hour/lane disappear since the speed of simulator (SUMO) generating vehicles becomes faster due to the doubled traffic density. However, the speed pattern of more dense traffic is not the same as the scenario with fewer vehicles. Especially in this figure, the rate of speeding becomes lower. The average speed tends to grow from the initial speed to a value slightly lower than the maximum speed of 15m/s and infrequently strikes this maximum value. Subsequently, when there are no vehicles on the road, the average speed value decreases to the random initial speed for the next group of vehicles. Afterward, it rises again, corresponding to the fact that these vehicles coordinate to pass the intersection. Moreover, the vehicles may occasionally decelerate to avoid crashes due to the reward function imposing safety constraints. In Fig. 7b, the pattern of average fuel consumption becomes noisy in the case of more dense traffic. The spikes with high instantaneous fuel consumption are reduced, resulting from a lower speed-increasing rate and a small gap between the accelerations at consecutive steps.

Table. VII summarizes the metrics of comparative study between two scenarios. Although the overall average speed decreases when the traffic density doubles, the average fuel consumption is reduced. Unfortunately, few crashes emerge in the dense traffic scenario under the control of our modified QMIX, reflecting the difficulty of generalizing the DRL policy to more realistic traffic scenarios with a large number of vehicles. We leave it to the focus of our future work.

## VI. Conclusions and Future Works

This paper applies the QMIX algorithm with implementation tricks to coordinate several CAVs at a non-signalized intersection under different densities of mixed-autonomy traffic. First, we conduct a comparative study using the state-of-theart DRL algorithm, PPO, applied in this area and the original QMIX method under the lower traffic density. The results show that our approach's convergence rate and asymptotic performance beat the others. The model obtained by our algorithm improves the average speed without collisions and coordinates vehicles to leave the intersection with the least fuel consumption. Further, the modified QMIX is trained under the doubled traffic density, where the reward signal

![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-09.jpg?height=1399&width=821&top_left_y=196&top_left_x=1113)
Fig. 7. (a) The comparison of the average speed of all vehicles on the road, where CAVs are controlled by the modified QMIX policy, under different densities of traffic flow. (b) The comparison of the average fuel consumption of all vehicles on the road, where CAVs are controlled by the modified QMIX policy, under different densities of traffic flow.

eventually converges. Consequently, the stored model can still keep the fuel consumption low, although slightly reducing the efficiency of vehicles and creating marginally more collisions than the lower-traffic counterpart, implying the difficulty of generalizing RL policy to more advanced scenarios.

In the future, we will attempt to assign more explicit credits to each vehicle when they are approaching the intersection by the Shapley value in coalitional game theory, aiming to improve the interpretability of our algorithm. Second, to avoid crashes, we will allow agents to safely explore the environment with higher traffic density, which is consistent with the requirements of real-world applications.

## VII. Acknowledgments

This work is financially supported by the Institute of Electrical Engineering Chinese Academy of Sciences (E1553301).

## References

[1] J. Rios-Torres and A. A. Malikopoulos, "A survey on the coordination of connected and automated vehicles at intersections and merging at highway on-ramps," IEEE Transactions on Intelligent Transportation Systems, 2017.
[2] L. Chen and C. Englund, "Cooperative intersection management: A survey," IEEE Transactions on Intelligent Transportation Systems, vol. 17, no. 2, pp. 1-17, 2016.
[3] P. Koonce and L. Rodegerdts, "Traffic signal timing manual," United States. Federal Highway Administration, Report, 2008.
[4] P. Varaiya, "The max-pressure controller for arbitrary networks of signalized intersections," in Advances in dynamic network modeling in complex transportation systems. Springer, 2013, pp. 27-66.
[5] Y. Guan, Y. Ren, S. E. Li, Q. Sun, and K. Li, "Centralized cooperation for connected and automated vehicles at intersections by proximal policy optimization," IEEE Transactions on Vehicular Technology, vol. PP, no. 99, pp. 1-1, 2020.
[6] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in the 24th ACM SIGKDD International Conference, 2018, Conference Proceedings.
[7] D. Isele, R. Rahimi, A. Cosgun, K. Subramanian, and K. Fujimura, "Navigating occluded intersections with autonomous vehicles using deep reinforcement learning," in 2018 IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2018, Conference Proceedings, pp. 2034-2039.
[8] E. Vinitsky, A. Kreidieh, L. Le Flem, N. Kheterpal, K. Jang, C. Wu, F. Wu, R. Liaw, E. Liang, and A. M. Bayen, "Benchmarks for reinforcement learning in mixed-autonomy traffic," in Conference on robot learning. PMLR, 2018, pp. 399-409.
[9] B. Peng, M. F. Keskin, B. Kulcsár, and H. Wymeersch, "Connected autonomous vehicles for improving mixed traffic efficiency in unsignalized intersections with deep reinforcement learning," Communications in Transportation Research, vol. 1, no. 1, pp. 100 017-100 017, 2021.
[10] W. Zhu, J. Wu, T. Fu, J. Wang, J. Zhang, and Q. Shangguan, "Dynamic prediction of traffic incident duration on urban expressways: A deep learning approach based on 1stm and mlp," Journal of intelligent and connected vehicles, 2021.
[11] F. Belletti, D. Haziza, G. Gomes, and A. M. Bayen, "Expert level control of ramp metering based on multi-task deep reinforcement learning," IEEE Transactions on Intelligent Transportation Systems, vol. 19, no. 4, pp. 1198-1207, 2017.
[12] P. Hernandez-Leal, B. Kartal, and M. E. Taylor, "A survey and critique of multiagent deep reinforcement learning," Autonomous Agents and MultiAgent Systems, vol. 33, no. 6, pp. 750-797, 2019.
[13] Y. Yang and J. Wang, "An overview of multi-agent reinforcement learning from game theoretical perspective," arXiv preprint arXiv:2011.00583, 2020.
[14] P. Sunehag, G. Lever, A. Gruslys, W. M. Czarnecki, V. F. Zambaldi, M. Jaderberg, M. Lanctot, N. Sonnerat, J. Z. Leibo, K. Tuyls et al., "Value-decomposition networks for cooperative multi-agent learning based on team reward," in AAMAS, 2018.
[15] T. Rashid, M. Samvelyan, C. Schroeder, G. Farquhar, J. Foerster, and S. Whiteson, "Qmix: Monotonic value function factorisation for deep multi-agent reinforcement learning," in International Conference on Machine Learning. PMLR, Conference Proceedings, pp. 4295-4304.
[16] K. Son, D. Kim, W. J. Kang, D. E. Hostallero, and Y. Yi, "Qtran: Learning to factorize with transformation for cooperative multi-agent reinforcement learning," in International Conference on Machine Learning. PMLR, 2019, Conference Proceedings, pp. 5887-5896.
[17] Y. Yang, Y. Wen, J. Wang, L. Chen, K. Shao, D. Mguni, and W. Zhang, "Multi-agent determinantal q-learning," in International Conference on Machine Learning. PMLR, 2020, pp. 10757-10766.
[18] J. Hu, S. Jiang, S. A. Harding, H. Wu, and S.-w. Liao, "Riit: Rethinking the importance of implementation tricks in multi-agent reinforcement learning," arXiv preprint arXiv:2102.03479, 2021.
[19] M. Samvelyan, T. Rashid, C. Schroeder de Witt, G. Farquhar, N. Nardelli, T. G. Rudner, C.-M. Hung, P. H. Torr, J. Foerster, and S. Whiteson, "The starcraft multi-agent challenge," in Proceedings of the 18th International Conference on Autonomous Agents and MultiAgent Systems, 2019, pp. 2186-2188.
[20] R. Lowe, Y. WU, A. Tamar, J. Harb, O. Pieter Abbeel, and I. Mordatch, "Multi-agent actor-critic for mixed cooperative-competitive environments," Advances in Neural Information Processing Systems, vol. 30, pp. 6379-6390, 2017.
[21] C. Amato, G. Chowdhary, A. Geramifard, N. K. Üre, and M. J. Kochenderfer, "Decentralized control of partially observable markov decision processes," in 52nd IEEE Conference on Decision and Control. IEEE, Conference Proceedings, pp. 2398-2405.
[22] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski et al., "Human-level control through deep reinforcement learning," nature, vol. 518, no. 7540, pp. 529-533, 2015.
[23] M. Tan, "Multi-agent reinforcement learning: Independent vs. cooperative agents," in Proceedings of the tenth international conference on machine learning, 1993, pp. 330-337.
[24] A. Tampuu, T. Matiisen, D. Kodelja, I. Kuzovkin, K. Korjus, J. Aru, J. Aru, and R. Vicente, "Multiagent cooperation and competition with deep reinforcement learning," PloS one, vol. 12, no. 4, p. e0172395, 2017.
[25] D. Quang Tran and S.-H. Bae, "Proximal policy optimization through a deep reinforcement learning framework for multiple autonomous vehicles at a non-signalized intersection," Applied Sciences, vol. 10, no. 16, p. 5722, 2020.
[26] M. Treiber, A. Hennecke, and D. Helbing, "Congested traffic states in empirical observations and microscopic simulations," Physical review E, vol. 62, no. 2, p. 1805, 2000.
[27] T. P. Lillicrap, J. J. Hunt, A. Pritzel, N. Heess, T. Erez, Y. Tassa, D. Silver, and D. Wierstra, "Continuous control with deep reinforcement learning." in ICLR (Poster), 2016, pp. 834-843.
[28] V. Nair and G. E. Hinton, "Rectified linear units improve restricted boltzmann machines," in Proceedings of the 27th International Conference on International Conference on Machine Learning, 2010, Conference Proceedings, pp. 807-814.
[29] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, and L. Antiga, "Pytorch: An imperative style, high-performance deep learning library," Advances in neural information processing systems, vol. 32, pp. 8026-8037, 2019.
[30] J. Peng and R. J. Williams, Incremental multi-step Q-learning. Elsevier, 1994, pp. 226-232.
[31] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in ICLR (Poster), 2015, pp. 1051-1060.
[32] A. Senior, G. Heigold, M. Ranzato, and K. Yang, "An empirical study of learning rates in deep neural networks for speech recognition," in 2013 IEEE international conference on acoustics, speech and signal processing. IEEE, 2013, pp. 6724-6728.
[33] X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," in Proceedings of the thirteenth international conference on artificial intelligence and statistics. JMLR Workshop and Conference Proceedings, 2010, Conference Proceedings, pp. 249-256.

![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-10.jpg?height=307&width=230&top_left_y=1968&top_left_x=1094)

Zihan Guo received the B.Eng. degree from Glasgow college, University of Electronic Science and Technology (UESTC), Chengdu, China, and also the B.Eng. degree in Electronics and Electrical Engineering (with Honors of the First Class) from University of Glasgow in 2019. He is pursuing his Ph.D. degree in the Institute of electrical engineering Chinese Academy of Sciences. His research interests include multi-agent deep reinforcement learning, decision making and motion planning for autonomous driving.
![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-10.jpg?height=318&width=234&top_left_y=2342&top_left_x=1091)

Yan Wu received the Ph.D. degree in power electronics and electric drives from the Institute of Electrical Engineering Chinese Academy of Sciences, Beijing, China, in 2019. She is currently an Associate Professor with the Department of Vehicle Energy System and Control Technology Institute of Electrical Engineering Chinese Academy of Sciences. Her research interests include vehicle network information security, X-by-wire systems, vehicle motion control, and intelligent vehicle technology.
![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-11.jpg?height=322&width=234&top_left_y=202&top_left_x=178)

Lifang Wang (M'09) received the Ph.D. degree in automobile engineering from Jilin University, Jilin, China, in 1997. She then joined the Institute of Electrical Engineering Chinese Academy of Sciences, Beijing, China. During the Chinese 10th five-year plan (2001-2005), she was a member of the National Specialist Group of the Key Special Electric Vehicle Project of the National 863 Program, and she was the Head of the 863 Special EV Project Office. She is currently the Director of the Department of Vehicle Energy System and Control Technology, Institute of Electrical Engineering Chinese Academy of Sciences, Beijing, China. She is also the Vice Director of the Key Laboratory of Power Electronics and Electric Drives, Chinese Academy of Sciences. Her research interests include electric vehicle control systems, EV battery management systems, wireless charging systems for EVs, electromagnetic compatibility, and smart electricity use. She has directed more than 15 projects in these fields and has published more than 60 papers and 30 patents.
![](https://cdn.mathpix.com/cropped/1780c572-c198-4892-848a-5f1d1ac98dc8-11.jpg?height=318&width=223&top_left_y=836&top_left_x=185)

Junzhi Zhang (M'09) received the Ph.D. degree in automobile engineering from Jilin University, Jilin, China, in 1997. Since 1998, he has been working in the Department of Automotive Engineering, Tsinghua University, Beijing, China. He is the chairman of the International Electric Vehicle Conference Committee, the expert of the National Energy Conservation and New Energy Vehicle 863 project planning group, and the director of the Electric Vehicle Industry Technology Innovation Alliance. His research interests include Braking energy feedback and dynamic control of the electric vehicle, Energy management and control of hybrid electric vehicles, matching the design of the hybrid electric vehicle, and Design and control of the hybrid transmission.

