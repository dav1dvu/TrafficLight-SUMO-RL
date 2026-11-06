# A Deep Reinforcement Learning Approach for Traffic Signal Control Optimization 

Zhenning Li ${ }^{\mathrm{a}}$, Chengzhong Xu ${ }^{\mathrm{a} *}$, Guohui Zhang ${ }^{\mathrm{b}}$

${ }^{\mathrm{a}}$ University of Macau
${ }^{\mathrm{b}}$ University of Hawaii at Manoa

* Corresponding Author


#### Abstract

Inefficient traffic signal control methods may cause numerous problems, such as traffic congestion and waste of energy. Reinforcement learning (RL) is a trending data-driven approach for adaptive traffic signal control in complex urban traffic networks. Although the development of deep neural networks (DNN) further enhances its learning capability, there are still some challenges in applying deep RLs to transportation networks with multiple signalized intersections, including non-stationarity environment, exploration-exploitation dilemma, multi-agent training schemes, continuous action spaces, etc. In order to address these issues, this paper first proposes a multi-agent deep deterministic policy gradient (MADDPG) method by extending the actor-critic policy gradient algorithms. MADDPG has a centralized learning and decentralized execution paradigm in which critics use additional information to streamline the training process, while actors act on their own local observations. The model is evaluated via simulation on the Simulation of Urban MObility (SUMO) platform. Model comparison results show the efficiency of the proposed algorithm in controlling traffic lights.


Keywords: Multi-agent reinforcement learning; Deep learning; Adaptive traffic signal control; Transportation network

## INTRODUCTION

Traffic signal control is an efficient method of protecting traffic participants at intersections where multiple streams of traffic interact. Because of the capability of responding to fluctuating traffic demands, the adaptive signal control technology has been broadly implemented, and has attracted considerable interest in the research community (Wu et al., 2017; Fu et al., 2018; van de Weg et al., 2018). By receiving and processing data from strategically placed sensors, adaptative control works based on real-time traffic dynamics about travel demand and traffic conditions and performance measurements of the control logic, such as traffic volume, queue length, travel speed and travel time (Wang, Huang and Lo, 2019). Compared to the fixed-time control, adaptive signal control has been proved to improve the quality of service that travelers experience on roadways, especially in busy urban areas, while reducing travel time by more than 10\% on average (USDOT, 2017). However, inefficient adaptive control strategies can also cause numerous problems, such as forcing frustrated commuters to wait in congestion, resulting in more gasoline waste and air pollution, and even incurring vehicular accidents (Zhao et al., 2018; Li et al., 2019).

Numerous interdisciplinary approaches have been applied to improve the efficiency of adaptive signal control in the past two decades, including but not limited to fuzzy logic (Cheng et al., 2016), case-based reasoning (De Schutter et al., 2003; Elkosantini, Mnif and Chabchoub, 2011), artificial neural networks (Adeli and Samant, 2000; Ghanim and Abu-Lebdeh, 2015), genetic algorithm (Odeh et al., 2015), and immune network algorithm (Darmoul et al., 2017; Louati et al., 2018). Among these technologies, reinforcement learning (RL), developed under the framework of Markov decision process (MDP), is a promising approach to learn adaptive signal control based on real-world traffic measurements. Different with conventional model-driven approaches or supervised learning algorithms, reinforcement learning is a type of goal-oriented algorithm, which learns how to achieve complex objectives (i.e., optimal control) in specific dimensions through many steps by learning from the experience interacting with complex transportation systems (Li, 2017).

As shown in Fig.1, in the RL framework for an isolated traffic signal control, the signal light is treated as an agent, and interacts with the traffic environment (i.e., traffic conditions) in a closed-loop MDP. The control policy is obtained by mapping from the traffic states (e.g., waiting time, queue length, total delay, etc.) to the corresponding optimal control actions (e.g., phase shift, cycle length change, green time increase, etc.). The agent iteratively receives a feedback reward for actions taken and adjusts the policy until it converges to the optimal control policy (El-Tantawy, Abdulhai and Abdelgawad, 2013). During the decision process, the policy that the agent takes combines both the exploitation of already learned policy and exploration of new policy that never met before. The RL algorithms can also be extended to a transportation network with multiple intersections. As the other settings remain the same, the goal of traffic signal agents changes to learn the optimal policies of each agent and to optimize the traffic condition of the whole traffic environment simultaneously. Studies using RLs to manipulate traffic signals are not rare in the last decade and have provided beneficial references for research (Abdulhai, Pringle and Karakoulas, 2003; Arel et al., 2010; Prashanth and Bhatnagar, 2010).

![](https://cdn.mathpix.com/cropped/f4d704c2-b8af-4ecc-8134-88192c3b73d0-04.jpg?height=455&width=1072&top_left_y=313&top_left_x=526)
FIGURE 1. Reinforcement learning framework for traffic light control

With recent vast developments in the field of deep learning, we have been witnessing the renaissance of reinforcement learning, especially, the combination of deep neural networks (DNNs) and reinforcement learning, i.e., deep reinforcement learning (Schmidhuber, 2015). Deep RL has been prevailing in last several years with different applications, such as resources management in computer clusters (Mao et al., 2016), games (Mnih et al., 2013), natural language processing (NLP) (Young et al., 2018), robotics (Kober, Bagnell and Peters, 2013), web system configuration (Bu, Rao and Xu, 2009), personalized recommendations (Wang et al., 2014), etc. Deep RLs significantly outperform the traditional RLs since the deep learning architecture enables it to scale to decision-making problems that were previously intractable (Arulkumaran et al., 2017). Considerable research efforts have been devoted to using deep RLs to solve operational problems in the domain of adaptive signal control in the past few years (Genders and Razavi, 2016; Li, Lv and Wang, 2016; Mousavi, Schukat and Howley, 2017). There are three major model-free deep RL approaches, including methods based on value functions, methods based on policy search, and methods which employ both value functions and policy search, namely actor-critic (AC) approach. More specifically, value function methods, for instance, Q-learning and state-action-reward-state-action (SARSA) algorithms, attempt to find a policy that maximizes the return by maintaining a set of estimates of expected returns for some policies (Zhao and Eskenazi, 2016). The stateaction-value is updated by efficient bootstrapping, i.e., using current values of the estimate of the state-action-value to improve the estimate. These methods bear the flaws in practice due to the good convergence requires a stationary MDP transition, which is less likely in the domain of adaptive signal control. In addition, the policy degradation issue, i.e., current policy may still be far from optimal even if the value function estimation is already exceptionally accurate (Kakade and Langford, 2002). On contrast, policy search methods do not need to maintain a value function model, but directly search for an optimal policy. These methods assumed that the policy is stochastic and follows a parameterized distribution. This treatment enables these methods can learn stochastic policies and be effective in high-dimensional or continuous action spaces. However, the drawbacks are also significant, i.e., evaluating a policy is typically inefficient and high variance, and moreover, these methods always converge to a local rather than global optimum (Busoniu et al., 2017). The actor-critic methods have grown in popularity as an
effective means of combining value function with an explicit representation of the policy, and use the value function as a baseline for policy gradients. The fundamental difference between actor-critic methods and other baseline methods are that the former utilizes benefits of policy search methods with learned value function, which are able to learn from full returns and/or temporal difference (TD) errors (Schmidhuber, 2015). Recent papers have demonstrated that the actor-critic methods outperform other deep RLs in various applications (Lillicrap et al., 2015; Wang et al., 2016; Lowe et al., 2017).

Although DNN significantly improves the applicability of RLs, there are still some challenges in applying deep RLs to transportation networks with multiple signalized intersections, including non-stationarity environment, exploration-exploitation dilemma, multi-agent training schemes, continuous action spaces, etc. The following contents will detailed describe these challenges. Firstly, in a single agent environment, an intersection only needs to concern the outcome of its individual actions. However, in the network domain, an intersection not only needs to observe the outcome of its own actions but also the behaviors of other intersections. In addition, all intersections are not homogeneous in real world since each intersection has different geometric characteristics, traffic components and volumes. The procedure is further complex because all intersections potentially need to interact with others and learn their actions concurrently. Therefore, this is a moving-target learning problem, i.e., learning among intersections may cause changes in the policy of an agent, and can affect the optimal policy of others. The estimated potential rewards on the action will be inaccurate, and thus a good strategy at a given point in the multi-agent setup will not be retained in the future, i.e., the optimal control policy of one intersection may not the networkwide optimal policy. At this condition, the traffic environment becomes non-stationary, and the Markov property no longer exists in this environment. This poses a huge challenge to the direct use of past experience replays, making Q-learning problematic to stabilize in such a multi-agent environment. On the other hand, policy gradient methods usually have a very high variance when multiple agents need to be coordinated (Lowe et al., 2017).

In addition, collecting and processing information must be repeated to some extent, while ensuring that it does not affect the stability of the agent. Further complications of the exploration-exploitation dilemma arise due to the presence of multiple agents. The exploration-exploitation trade-off requires online RL algorithms that balance between the exploitation of the agent's current knowledge with exploratory information gathering actions taken to improve that knowledge (Buşoniu, Babuška and De Schutter, 2010). Agents have to not only explore information about the environment, but also the information of other agents in order to adapt to their behaviors. However, too much exploration can undermine the stability of other agents and affect the efficiency of the algorithm, making it more difficult to explore the agent's learning tasks.

Besides, most previous studies that directly extended the single agent deep RL to multi-agent environment is to learn each agent independently by considering other agents as part of the environment (Tampuu et al., 2017). Due to structural limitations of traditional RLs, the method is prone to overfitting and is computationally expensive, and thus the number of agents involved is limited. Therefore, it is not surprising that those early attempts were only primarily aimed at controlling traffic on isolated intersections or small transportation networks with special attention on arterials (Bingham, 2001; Balaji,

German and Srinivasan, 2010). An alternative and popular approach is to use centralized learning and decentralized execution, where a group of agents can apply a centralized approach to training through open communication channels (Kraemer and Banerjee, 2016). The advantages of decentralized polices lie especially on partial observability and limited communication of agents. Centralized learning of decentralized strategies has become a standard paradigm for multi-agent setups because the learning process can be without communication constraints and additional state information can be obtained (Foerster et al., 2018).

A recent paper introduced a multi-agent deep deterministic policy gradient (MADDPG) method based on the actor-critic policy gradient algorithms (Lowe et al., 2017). MADDPG has a centralized learning and decentralized execution paradigm in which critics use additional information to streamline the training process, while actors act on their own local observations. This framework perfectly solves the networkwide adaptive traffic signal control problems which are difficult to be handled with other deep RLs, such as deep Q-learning (Zeng, Hu and Zhang, 2018), actor-critic (Wang et al., 2016), etc. More specifically, the action value functions are learned in a centralized manner, implying that the actions of all intersections can be taken into account concurrently. Thus, the algorithm learns a collection of policies for each agent, rather than individual policies of a single agent. In each episode of the learning process, each intersection uniformly extracts a control policy from its ensemble. This treatment significantly reduces the non-stationarity caused by multiple agents learning simultaneously. In addition, at execution time the learned policies can only use local information (i.e., their own observations), so that the policies can be used by each agent without relying on further communication, which can significantly reduce the computational burden. In addition, previous deep RLs always assume the environment is discrete or differentiable, while the assumption is contrary to the real-world traffic environment dynamics. These advantages allow the MADDPG algorithm to formulate the adaptive traffic signal control problems in the traffic network environment consisting of both cooperative and competitive agents.

To the best of our knowledge, this is the first paper that formulates MADDPG for adaptive traffic signal control, by extending the algorithm of actor-critic policy gradient methods (specifically deep deterministic policy gradient, DDPG). In order to develop a robust and efficient control framework, several techniques are further proposed to deal with the issues arose by the multi-agent environment. We assume traffic conditions can be obtained by loop detectors, and different intersections can share their information. By this means, actions taken by all the others are known to each individual agent, thus the environment is stationary as the policies change. In addition, to reduce the computational burden and resolve the potential communication failure between agents, we relax the common assumption in other RLs that each agent's policies are always known to others. The remainder of the paper is organized as follows: In the Methodology Section, we first review the classical reinforcement learning algorithms, and then we carefully state our proposed MADDPG algorithm. In the Numerical Experiments Section, the proposed algorithm is evaluated by a real-world traffic network in Montgomery County, Maryland. Finally, the paper is concluded in the Conclusion Section.

## METHODOLOGY

## Problem Statement

We consider a road network with $N(N>1)$ intersections, and each intersection has multiple lanes. Our goal is to find an optimal traffic control strategy with the aim of maximizing throughput in this network, i.e., the number of vehicles that have completed their trips in the road network during throughout a period. We formulated the problem in a reinforcement learning framework with four main components including: reward, state, action, and coordination strategy. A four-tuple $<\mathcal{S}, \mathcal{A}, \mathcal{R}, T>$ is used to define the RL model, where $\mathcal{S}$ is the possible state space, $\mathcal{A}$ is the possible action space, $R$ denotes the reward space, and $\mathcal{T}$ is the transition function space among all states. An agent is an action executor that obtains a numerical reward by taking actions based on the environment and current state. The reward is the goal in a reinforcement learning problem. Equivalently, RL can be treated as an optimization method for the target which is specified as a reward function in the RL context. The agent takes an action according to the environment at each decision point, and the environment sends the reward back to the agent. In the long run, the agent's goal is to maximize the objective rewards through trial and error. A policy is built up of a series of consequent actions. The goal of reinforcement learning is to learn an optimal policy and maximize the cumulative expected rewards from the initial state.

In the network-wide traffic signal control problem, each signal light in the intersection is treated as an agent. The following contents give a description of actions, states, and rewards in this network. At each time step, the agent receives some quantitative information of the environment as the state representation. We assume that all intersections are equipped with near-intersection loop detectors which can detect real-time traffic conditions and send this information to the signal control center. Therefore, the traffic state data such as queue lengths, flow rate, vehicle speed, etc., can be easily obtained. In this study, we select two easily measurable elements including waiting time and volume as key indexes of the state of agents. The waiting time of a vehicle is defined as the time period a vehicle during which the vehicle is in a waiting status, i.e., the status that the vehicle with a speed of less than 0.1 m/s. The volume of a lane is defined as the number of vehicles on the lane, which equals to the sum of queueing vehicles and moving vehicles on the lane. More specifically, the state of intersection $i$ at time $t$ is defined as a two-value vector $s_{t, i}=<\sum w_{t, i}[l], \sum f_{t, i}[l]>, \forall l$, where $w_{t, i}[l]$ is the waiting time for the first vehicle in the each incoming lane $l$, and $f_{t, i}[l]$ is the flow rate of lane $l$.

Different action schemes have significant impacts on the performance of traffic signal control strategies. In current adaptive control algorithms, such as SCOOT and SCATS, there are several different control strategies, for instance, phase shift, phase length change, phase itself, etc., or a combination of some of the above. However, a complicated action design may considerably increase the computational burden. In this study, we follow the conventional adaptive control settings and define the action of each agent as phase switch. More specifically, the agent could choose one phase from the set of all feasible phases, in which the phase sequence is not predetermined. Consequently, this type of signal timing is more flexible, and the agent is learning to select the stage to change without assuming that the signal will change in a round-robin method.

Due to the complex spatial-temporal structure of traffic data, the reward should be spatially decomposable and can be easily measured after an action. Besides, since our primary goal is to maximize the total throughput of the network, the reward here is defined with two components, including the queue length and the sum of waiting time of vehicles on each individual incoming lane. In addition, different priorities could be assigned according to the traffic volume or emergency situations if needed. Let $L_{p}$ indicate the set of lanes on the roads that need to be assigned higher priority, then the reward of the intersection $i$ at time $t$ can be written as $r_{t, i}=-a_{1}\left(\sum_{l \in L_{p, i}} a_{2} q_{t+\Delta t, i}[l]+\right.$ $\left.\sum_{l \notin L_{p, i}} b_{2} q_{t+\Delta t, i}[l]\right)-b_{1}\left(\sum_{l \in L_{p, i}} a_{2} w_{t+\Delta t, i}[l]+\sum_{l \notin L_{p, i}} b_{2} w_{t+\Delta t, i}[l]\right)$, where $q_{t+\Delta t, i}[l]$ is the sum of queue length over each approaching lane $l, a_{1}, a_{2}, b_{1}, b_{2}$ are non-negative parameters, $a_{2} \geq b_{2}$, and $a_{2}+b_{2}=1$. It is worth noting that since the reward is post-decision and thus both the two components are measured at time $t+\Delta t$ instead of at time $t$.

There are various algorithmic frameworks for RL methods from different perspectives. The RL method can be classified into a value-based method or a policy gradient method, respectively, depending on whether it is a learning value function or an explicit learning strategy parameter. The following content first reviews some classical reinforcement learning algorithms, and then proposes improved algorithms based on these algorithms to solve our problems.

## Background

A. Multi-agent Extension of Markov Decision Processes

A multi-agent extension of Markov decision processes called partially observable Markov games is considered in this study (Littman, 1994). A Markov game for multiple $N(N>1)$ agents is defined by a set of states $\mathcal{S}$, a set of actions, $\mathcal{A}=\left\{\mathcal{A}_{1}, \ldots, \mathcal{A}_{N}\right\}$, and a set of observations $\mathcal{O}=\left\{\mathcal{O}_{1}, \ldots, \mathcal{O}_{N}\right\}$, one for each agent on the environment. State transitions are controlled by the current state and one action from each agent: $\mathcal{T}: \mathcal{S} \times \mathcal{A}_{1} \times \ldots \times \mathcal{A}_{N} \mapsto \operatorname{PD}(\mathcal{S})$. Each agent also has an associated reward function, $\mathcal{R}_{i}: \mathcal{S} \times \mathcal{A}_{1} \times \ldots \times \mathcal{A}_{N} \mapsto \Re$, and receives a private observation correlated with the state $\boldsymbol{o}_{i}: \mathcal{S} \mapsto \mathcal{O}_{i}$. The initial states are determined by a distribution $\rho: \mathcal{S} \mapsto[0,1]$. Each agent $i$ aims to maximize its expected sum of discounted rewards, $R_{i}=\sum_{t=0}^{T} \gamma^{t} r_{i}^{t}$, where $\gamma$ is a discount factor, $T$ is the time horizon, and $r_{i}^{t}$ is the reward received by agent $i$.
B. Q-learning and Deep Q-networks

Q-learning is a fundamental RL method that fits the Q-function with a parametric model $Q_{\theta}$. The action-value function in Q-learning for policy $\boldsymbol{\pi}$ is given as $Q^{\boldsymbol{\pi}}(s, a)=$ $\mathbb{E}\left[R \mid s^{t}=s, a^{t}=a\right]$. This Q function can be recursively rewritten as $Q^{\pi}(s, a)=$ $\mathbb{E}_{s^{\prime}}\left[r(s, a)+\gamma \mathbb{E}_{a^{\prime} \sim \pi}\left[Q^{\pi}\left(s^{\prime}, a^{\prime}\right)\right]\right]$. On the other hand, deep Q-networks (DQN) learns the action-value function $Q^{*}$ corresponding to the optimal policy by minimizing the loss:

$$
\mathcal{L}(\theta)=\mathbb{E}_{s, a, r, s^{\prime}}\left[\left(Q^{*}(s, a \mid \theta)-y\right)^{2}\right], \text { where } y=r+\gamma \max _{a^{\prime}} \bar{Q}^{*}\left(s^{\prime}, a^{\prime}\right)
$$

where $\bar{Q}$ is a target Q function whose parameters are intermittently updated with the latest $\theta$, which helps to stabilize learning.

The multi-agent extension of Q-learning can be achieved by having each agent $i$ learning an independently optimal function $Q_{i}$ (Tan, 1993). However, as aforementioned, since the agent independently updates its policies during the learning process, the environment seems to be non-stationary from the perspective of any agent, violating the Markov assumptions required for convergence of Q-learning. Another difficulty is that the experience replay buffer cannot be used in such a setting since in general, $P\left(s^{\prime} \mid s, a, \boldsymbol{\pi}_{1}, \ldots, \boldsymbol{\pi}_{N}\right) \neq P\left(s^{\prime} \mid s, a, \boldsymbol{\pi}_{1}^{\prime}, \ldots, \boldsymbol{\pi}_{N}^{\prime}\right)$ when any $\boldsymbol{\pi}_{i} \neq \boldsymbol{\pi}_{i}^{\prime}$.

## C. Policy Gradient Algorithms

The major idea of policy gradient (PG) algorithms is to directly adjust the parameters $\theta$ of the policy in order to maximize the objective $J(\theta)=\mathbb{E}_{s \sim p^{\pi}, a \sim \pi_{\theta}}[R]$ by taking steps in the direction of $\nabla_{\theta} J(\theta)$. Using the Q function defined previously, the gradient of the policy can be written as:

$$
\nabla_{\theta} J(\theta)=\mathbb{E}_{s \sim p^{\pi}, a \sim \pi_{\theta}}\left[\nabla_{\theta} \log \pi_{\theta}(a \mid s) Q^{\pi}(s, a)\right]
$$

where $p^{\pi}$ is the state distribution. There are several methods to estimate $Q^{\pi}$, resulting in different practical algorithms, for instance, REINFORCE (Duan et al., 2016), actor-critic (Konda and Tsitsiklis, 2000), etc. Specifically, the actor-critic algorithm uses an approximation, $Q_{\varpi}(s, a)$, to estimate the true action-value function $Q^{\pi}(s, a)$.

The multi-agent extension of PG algorithms also faces various challenges. In a multiagent environment, since the reward of an individual agent is usually associated with the actions of other agents, the reward conditioned only on the agent's own actions (when the agent's optimization process does not consider the actions of other agents) exhibits much more variability, therefore increasing the variance of its gradients (Buşoniu, Babuška and De Schutter, 2010; Lowe et al., 2017). Other algorithms that typically used to moderate high variance, for instance, actor-critic with baseline, are also problematic in multi-agent settings due to non-stationarity issues aforementioned (Foerster et al., 2018).

## D. Deterministic Policy Gradient Algorithms

A recent extension of the policy gradient framework using deterministic policies $\mu_{\theta}: \mathcal{S} \mapsto \mathcal{A}$, named deterministic policy gradient (DPG), combined the benefits of DQN and actor-critic algorithms (Silver et al., 2014). In particular, if the action space $\mathcal{A}$ and the policy $\boldsymbol{\mu}$ are continuous (then the Q-function is presumed to be differentiable with respect to the action argument), the gradient of the objective $J(\theta)=\mathbb{E}_{s \sim p^{\mu}}[R(s, a)]$ can be rewritten as:

$$
\nabla_{\theta} J(\theta)=\mathbb{E}_{s \sim \mathcal{D}}\left[\left.\nabla_{\theta} \boldsymbol{\mu}_{\theta}(a \mid s) \nabla_{a} Q^{\mu}(s, a)\right|_{a=\mu_{\theta}(s)}\right]
$$

One of the major advantages of DPGs is that although stochastic policy gradients are integrated in both state and action spaces, DPGs are only integrated over the state space, requiring fewer samples in problems with large action spaces. Previous studies have shown that DPG greatly improves the stochastic policy gradient equivalence in highdimensional continuous control problems (Silver et al., 2014).

By integrating DNN, later work introduced Deep DPG (DDPG), which uses deep neural networks to concurrently approximate the policy $\boldsymbol{\mu}$ and critic-function $Q^{\mu}$. It is also an off-policy algorithm, and can be thought of as being deep Q-learning for continuous action spaces.

## Multi-Agent Deep Deterministic Policy Gradient Algorithms (MADDPG)

Considering the studied multi-intersection environment, each intersection is both cooperating and competing with other intersections simultaneously, resulting a mixed-cooperative-competitive environment. As aforementioned, the naïve policy gradient methods do not have outstanding performance in such a multi-agent environment, since the policies of each agent are unstable and the environment is non-stationary for each agent. That is, $P\left(s^{\prime} \mid s, a, \pi_{1}, \ldots, \pi_{N}\right) \neq P\left(s^{\prime} \mid s, a, \pi_{1}^{\prime}, \ldots, \pi_{N}^{\prime}\right)$ for any $\pi_{i} \neq \pi_{i}^{\prime}$. To some extent, it does not make sense for agents to optimize their policies based on this unstable environment state. Policies that are optimized in the current state may not be effective in the next changed environment state. These problems are indeed caused by the fact that there is no interaction between the agents, and they do not know what policies the "teammates" or "opponents" will adopt, resulting in the selection of actions only according to their own circumstances, while ignoring the whole environment. Naturally, a promising way to solve this problem is to propose an algorithm that can take advantage of the information of other agents.

In the article of Lowe et al. (2017), the authors adopted a framework of centralized training with decentralized execution. The proposed algorithm can be regarded as a multi-agent extension of the actor-critic policy gradient methods where the critic is augmented with extra information about the policies of other agents. More specifically, in a game with $N$ agents with policies parametrized by $\boldsymbol{\theta}=\left\{\theta_{1}, \ldots, \theta_{N}\right\}$, and let $\boldsymbol{\pi}=$ $\left\{\boldsymbol{\pi}_{1}, \ldots, \boldsymbol{\pi}_{N}\right\}$ be the set of all agent policies. The gradient of the expected return for agent $i, J\left(\theta_{i}\right)=\mathbb{E}\left[R_{i}\right]$, can be written as:

$$
\nabla_{\theta_{i}} J\left(\theta_{i}\right)=\mathbb{E}_{s \sim p^{\mu}, a_{i} \sim \pi_{i}}\left[\nabla_{\theta_{i}} \log \pi_{i}\left(a_{i} \mid o_{i}\right) Q_{i}^{\pi}\left(\mathrm{x}, a_{1}, \ldots, a_{N}\right)\right]
$$

where $a_{1}, \ldots, a_{N}$ are the $N$ agents, and $Q_{i}^{\pi}\left(\mathrm{x}, a_{1}, \ldots, a_{N}\right)$ is the centralized action-value function that takes as input of all these agents and state information x, and outputs the Q-value for agent $i$. It can be seen in Eq. (4), each $Q_{i}^{\pi}$ is learned separately. Thus, agents can have indiscriminate reward structures, and even resulting in rewards confliction in competitive environments.

In order to let the above algorithm more accommodate to multi-agent settings, we can extend this idea by introducing deterministic policies. Let $\boldsymbol{\mu}_{i}$ be continuous policies with respect to parameters $\boldsymbol{\theta}_{i}$, then Eq. (4) can be written as

$$
\nabla_{\theta_{i}} J\left(\mu_{i}\right)=\mathbb{E}_{\mathrm{x}, a \sim \mathcal{D}}\left[\left.\nabla_{\theta_{i}} \boldsymbol{\mu}_{i}\left(a_{i} \mid o_{i}\right) \nabla_{a_{i}} Q_{i}^{\mu}\left(\mathrm{x}, a_{1}, \ldots, a_{N}\right)\right|_{a_{i}=\mu_{i}\left(o_{i}\right)}\right]
$$

where $\mathcal{D}$ indicates the experience reply buffer and contains the tuples $\left(\mathrm{x}, \mathrm{x}^{\prime}, a_{1}, \ldots, a_{N}, r_{1}, \ldots, r_{N}\right)$, recording experiences of all agents. The centralized actionvalue function $Q_{i}^{\mu}$ is updated as:

$$
\mathcal{L}\left(\theta_{i}\right)=\mathbb{E}_{\mathrm{x}, a, r, \mathrm{x}^{\prime}}\left[\left(Q_{i}^{\mu}\left(\mathrm{x}, a_{1}, \ldots, a_{N}\right)-y\right)^{2}\right]
$$

and

$$
y=r_{i}+\left.\gamma Q_{i}^{\mu^{\prime}}\left(\mathrm{x}^{\prime}, a_{1}^{\prime}, \ldots, a_{N}^{\prime}\right)\right|_{a_{j}^{\prime}=\mu_{j}^{\prime}\left(o_{j}\right)}
$$

where $\boldsymbol{\mu}^{\prime}=\left\{\boldsymbol{\mu}_{\theta_{1}^{\prime}}, \ldots, \boldsymbol{\mu}_{\theta_{N}^{\prime}}\right\}$ is the set of target policies with delayed parameters $\theta_{i}^{\prime}$.
In order to obtain multi-agent policies that are more robust to changes in the policy of other agents in this mixed-cooperative-competitive environment, a collection of $K$ different sub-policies is trained. At each episode, one particular sub-policy is randomly selected for each agent to execute. Suppose that policy $\boldsymbol{\mu}_{i}$ is an ensemble of $K$ different sub-policies with sub-policy $k$ denoted by $\boldsymbol{\mu}_{i}^{k}$. For agent $i$, we are then maximizing the ensemble objective: $J_{e}\left(\boldsymbol{\mu}_{i}\right)=\mathbb{E}_{k \sim \operatorname{unif}(1, K), s \sim p^{\mu}, a \sim \mu_{i}^{k}}\left[R_{i}(s, a)\right]$. Since different sub-policies will be executed in different episodes, we maintain a replay buffer $\mathcal{D}_{i}^{k}$ for each subpolicy $\boldsymbol{\mu}_{i}^{k}$ of agent $i$. Accordingly, we can derive the gradient of the ensemble objective with respective to $\theta_{i}^{k}$ as follows:

$$
\nabla_{\theta_{i}^{(k)}} J_{e}\left(\boldsymbol{\mu}_{i}\right)=\frac{1}{K} \mathbb{E}_{\mathrm{x}, a \sim \mathcal{D}_{i}^{(k)}}\left[\left.\nabla_{\theta_{i}^{(k)}} \boldsymbol{\mu}_{i}^{k}\left(a_{i} \mid o_{i}\right) \nabla_{a_{i}} Q^{\boldsymbol{\mu}_{i}}\left(\mathrm{x}, a_{1}, \ldots, a_{N}\right)\right|_{a_{i}=\boldsymbol{\mu}_{i}^{k}\left(o_{i}\right)}\right]
$$

The detailed learning schemes and algorithm procedure are shown in Fig. 2 and Algorithm 1, respectively.

![](https://cdn.mathpix.com/cropped/f4d704c2-b8af-4ecc-8134-88192c3b73d0-11.jpg?height=651&width=1299&top_left_y=1220&top_left_x=412)
FIGURE 2. Centralized Learning and Decentralized Execution Structure of MADDPG

```
Algorithm 1 Multi-Agent Deep Deterministic Policy Gradient for \(N\) agents
    for episode = 1 to \(M\) do
        Initialize a random process \(\mathcal{N}\) for action exploration
        Receive initial state x
        for \(t=1\) to max-episode-length do
            for each agent \(i\), select action \(a_{i}=\boldsymbol{\mu}_{\theta_{i}}\left(o_{i}\right)+\mathcal{N}_{t} \mathrm{w} / \mathrm{r} / \mathrm{t}\) the current policy and exploration
            Execute actions \(a=\left(a_{1}, \ldots, a_{N}\right)\) and observe reward \(r\) and new state \(\mathrm{x}^{\prime}\)
            Store ( \(\mathrm{x}, a, r, \mathrm{x}^{\prime}\) ) in replay buffer \(\mathcal{D}\)
            \(\mathrm{x} \leftarrow \mathrm{x}^{\prime}\)
            for agent \(i=1\) to \(N\) do
                Sample a random minibatch of \(S\) samples \(\left(\mathrm{x}^{j}, a^{j}, r^{j}, \mathrm{x}^{j}\right)\) from \(\mathcal{D}\)
                Set \(y^{j}=r_{i}^{j}+\left.\gamma Q_{i}^{\mu^{\prime}}\left(\mathrm{x}^{\prime j}, a_{1}^{\prime}, \ldots, a_{N}^{\prime}\right)\right|_{a_{k}^{\prime}=\mu_{k}^{\prime}\left(o_{k}^{j}\right)}\)
                Update critic by minimizing the loss \(\mathcal{L}\left(\theta_{i}\right)=\frac{1}{s} \sum_{j}\left(y^{j}-Q_{i}^{\mu}\left(\mathrm{x}^{j}, a_{1}^{j}, \ldots, a_{N}^{j}\right)\right)^{2}\)
                Update actor using the sampled policy gradient:
                    \(\left.\nabla_{\theta_{i}} J \approx \frac{1}{S} \sum_{j} \nabla_{\theta_{i}} \boldsymbol{\mu}_{i}\left(o_{i}^{j}\right) \nabla_{a_{i}} Q_{i}^{\mu}\left(\mathrm{x}^{j}, a_{1}^{j}, \ldots a_{i}, \ldots, a_{N}^{j}\right)\right|_{a_{i}=\boldsymbol{\mu}_{i}\left(o_{i}^{j}\right)}\)
            end for
            Update target network parameters for each agent \(i\) :
                    \(\theta_{i}^{\prime} \leftarrow \tau \theta_{i}+(1-\tau) \theta_{i}^{\prime}\)
        end for
    end for
```


## NUMERICAL EXPERIMENTS

General Setups
The proposed MADDPG algorithm is evaluated in the Simulation of Urban MObility (SUMO) simulation platform, using a real-world complex traffic network extracted from Montgomery County, Maryland (as shown in Fig. 3). SUMO is an open-source traffic simulation package designed by the Institute of Transportation Systems at the German Aerospace Center to handle large road networks (Krajzewicz et al., 2012). The multiagent extension of the OpenAI Gym framework is utilized to setup the simulated environment (Brockman et al., 2016). We used Python APIs provided by SUMO to convert the network from Open Street Map, and detailed intersection structures are shown in Fig. 4. In order to test the robustness and effectiveness of the proposed MADDPG algorithm, the traffic demand data consisting both PM peak hours (17:30-18:00) and congestion recovery hours (18:00-18:30) are used as the input to simulate the recurrent congestion situation. The daily Origin-Destination (OD) matrices are extracted from the Montgomery-National Capital Park and Planning Commission, and the traffic volumes are obtained from Maryland Department of Transportation and utilized to estimate the OD matrix from the raw daily OD matrices. For the unsignalized intersections, the default control logic in SUMO are utilized. In the simulation setting, the maximal speed of a vehicle is 60 mile/h, and the maximal acceleration and deceleration rates are 3.3 feet/ $\mathrm{s}^{2}$ and 15 feet/ $\mathrm{s}^{2}$, respectively. The duration of yellow signals is set to be 4 seconds.

![](https://cdn.mathpix.com/cropped/f4d704c2-b8af-4ecc-8134-88192c3b73d0-13.jpg?height=768&width=1004&top_left_y=262&top_left_x=554)
FIGURE 3. Traffic Network in Montgomery County

![](https://cdn.mathpix.com/cropped/f4d704c2-b8af-4ecc-8134-88192c3b73d0-13.jpg?height=978&width=1450&top_left_y=1189&top_left_x=324)
FIGURE 4. Detailed Traffic Network Structure

The MADDPG algorithm is trained in episodes, and different random seeds are used for generating different training and evaluation episode. The length of training and
control step is one second, and thus, one episode contains totally 3,600 training steps. As shown in Fig. 5, the deep neural network architecture of our proposed MADDPG consists two networks, i.e., the actor network $\pi$ and the critic network $Q$. The actor network receives the current transportation state obtained by loop detectors and outputs the actions. More specifically, it starts with several fully connected layers with non-linear Leaky Rectified Linear Unit (ReLU) activations (Maas, Hannun and Ng, 2013). Thus, the width of the network is the same as the traffic light phases. A batch normalization layer and another fully connected layer with ReLU activation is designed following the lastmentioned layer to scale the output into a reasonable range. In addition, noise is injected as another layer prior to phase adjustment to keep exploration. The critic network receives the current state of simulation and actions generated by all agents, and outputs the Q-values associated to them. Like the actor, it is comprised of several fully connected layers with leaky ReLU activations, and a final fully connected layer with linear activation. Detailed hyperparameters of the MADDPG algorithm are presented in Table 1.

![](https://cdn.mathpix.com/cropped/f4d704c2-b8af-4ecc-8134-88192c3b73d0-14.jpg?height=759&width=1510&top_left_y=1009&top_left_x=307)
FIGURE 5. Network Structure of MADDPG

TABLE 1. Values of Selected Hyperparameters
| Parameter | Value | Description |
| :--- | :--- | :--- |
| $M$ | 100000 | Replay memory buffer size |
| B | 512 | Minibatch size |
| $\gamma$ | 0.95 | Discount factor |
| $\tau$ | 0.01 | Soft update of target parameters |
| $\varepsilon_{a}$ | 0.001 | Actor learning rate |
| $\varepsilon_{c}$ | 0.001 | Critic learning rate |
| $w$ | 0 | L2 weight decay |
| $r_{c}$ | 1.0 | Reward scaling (1.0 means no scaling) |


| $\sigma$ | 0.01 | Noise standard deviation |
| :--- | :--- | :--- |
| $l$ | 1 | Frequency of performing learning step |
| $g_{c}$ | True | Gradient clipping true or false |
| $g_{v}$ | 1 | Gradient clipping value |
| $F C_{1}$ | 64 | Input channels for the first hidden layer |
| $F C_{2}$ | 64 | Input channels for the second hidden layer |

The performance of the proposed algorithm is compared with the fixed time traffic controls and two well-trained state-of-the-art benchmark algorithms in a simulation replication with the same random state, including DQN (Li, Lv and Wang, 2016) and DDPG (Casas, 2017). In the DQN implementation, a centralized control method is designed, i.e., an agent manages all intersections simultaneously. On the other hand, the network architectures used in DDPG is the same as those in MADDPG. To ensure fair comparison, all controllers have the same action space, state space, and interaction frequency. In addition, different hyperparameters for benchmarks are tested for several times to ensure adequate performance, and fine-tuned values are injected in the two models. Finally, all algorithms are trained with 1,000 episodes.

## Experiment Results

As shown in Fig. 6(a), the average reward of all episodes for MADDPG, DQN, and DDPG algorithms are -48.0, -79.5, and -152.9, respectively. On the other hand, the maximum reward for these three algorithms are -14.0, -26.9, and -39.73, respectively. In addition, MADDPG remains remarkably stable once it reached its peak performance, while the other two are unstable and difficult to converge. Therefore, it is clearly that MADDPG outperforms others for this given objective. The reason is that Q-learning is difficult to maintain stable in such a non-stationary environment, while DDPG is challenged by the high variance when multiple intersections need to be coordinated simultaneously.

The average queue lengths and delays per vehicle networkwide for different algorithms are shown in Figs. 6(b) and 6(c). All these comparison results are extracted from the best preformed episode of these algorithms. The average queue lengths for MADDPG, DQN, DDPG, and fixed time controllers are 0.8 veh, 2.3 veh, 5.0 veh, and 9.8 veh, respectively. The average delays for the four controllers are 5.2 s/veh, 9.06 s/veh, 13.4 s/veh, and 21.2 s/veh, respectively. It should be noted that even though the traffic volumes and ODs are the same for all these controllers, the trends of queue lengths and delays are different because the controllers generated different control strategies. These results show that all reinforcement learning algorithms have better control performance than the fixed time control, and have the abilities to recover from congestion. As contrast, the fixed time control has the worst performance, and the queues are difficult to mitigate even though the traffic volume becomes lower at the last 30 minutes. Among all these deep RL algorithms, MADDPG provides the most stable control policy since it has the smallest variance, and has the shortest average queue length and smallest average delay.

The throughputs for different algorithms are presented in Fig. 6(d). The flow rate is aggregated into one minute to provide significant comparison results. It can be seen that at the first beginning, there are not many differences of traffic throughput between the four controllers. However, in the middle part of the simulation (20-40min), MADDPG has the largest output flow beating all others, while fixed time control has the smallest flow rate and thus fails to quickly eliminate congestions. In the last part of the simulation, MADDPG still stays ahead but the advantage is not particularly obvious. Totally, in this one-hour simulation, 6118, 5596, 5511, and 4977 vehicles finished their trips under the control of MADDPG, DQN, DDPG, and fixed time, respectively. These results also evidenced that our proposed model has better performance than other peers.

![](https://cdn.mathpix.com/cropped/f4d704c2-b8af-4ecc-8134-88192c3b73d0-16.jpg?height=666&width=913&top_left_y=782&top_left_x=565)
FIGURE 6(a). Training Curves of Different Algorithms

![](https://cdn.mathpix.com/cropped/f4d704c2-b8af-4ecc-8134-88192c3b73d0-16.jpg?height=683&width=930&top_left_y=1633&top_left_x=561)
FIGURE 6(b). Average Queue Length Comparison of Different Algorithms

![](https://cdn.mathpix.com/cropped/f4d704c2-b8af-4ecc-8134-88192c3b73d0-17.jpg?height=634&width=857&top_left_y=277&top_left_x=602)
FIGURE 6(c). Average Delay Comparison of Different Algorithms

![](https://cdn.mathpix.com/cropped/f4d704c2-b8af-4ecc-8134-88192c3b73d0-17.jpg?height=655&width=889&top_left_y=1098&top_left_x=584)
FIGURE 6(d). Accumulated Output Flow Comparison of Different Algorithms

## CONCLUSIONS AND LIMITATIONS

In this paper, a multi-agent deep deterministic policy gradient algorithm is proposed to formulate the adaptive traffic signal control problems. The proposed algorithm is evaluated in the Simulation of Urban MObility (SUMO) simulation platform, using a real-world complex traffic network extracted from Montgomery County, Maryland. Experiment results demonstrate that the robustness, optimality, and scalability of the proposed MADDPG algorithm, which outperformed other state-of-the-art benchmark algorithms.

There are still some limitations for real-world implementation of the proposed algorithm. First, different definitions in formulating the reward functions and state
characteristics could significantly affect the control outcomes. Furthermore, the state representation can be in a high dimensional space, especially when dynamic traffic conditions are used as part of the state representation. In this case, the neural network will require more training data samples and become more difficult to converge. Therefore, how to learn efficiently (e.g., learning from limited data samples, efficient explorationexploitation, etc.) is a critical question in the application of RL in traffic signal control.

## ACKNOWLEDGEMENT

The research findings in this paper are the opinions of the authors and do not necessarily reflect the views of any organizations with which the authors have affiliations.

## REFERENCES

Abdulhai, B., Pringle, R. and Karakoulas, G. J. (2003) 'Reinforcement learning for true adaptive traffic signal control', Journal of Transportation Engineering. American Society of Civil Engineers, 129(3), pp. 278-285.
Adeli, H. and Samant, A. (2000) 'An adaptive conjugate gradient neural network-wavelet model for traffic incident detection', Computer-Aided Civil and Infrastructure Engineering. Wiley Online Library, 15(4), pp. 251-260.
Arel, I., Liu, C., Urbanik, T. and Kohls, A. G. (2010) 'Reinforcement learning-based multi-agent system for network traffic signal control', IET Intelligent Transport Systems. IET, 4(2), pp. 128-135.
Arulkumaran, K., Deisenroth, M. P., Brundage, M. and Bharath, A. A. (2017) 'A brief survey of deep reinforcement learning', arXiv preprint arXiv:1708.05866.
Balaji, P. G., German, X. and Srinivasan, D. (2010) 'Urban traffic signal control using reinforcement learning agents', IET Intelligent Transport Systems. IET, 4(3), pp. 177-188.
Bingham, E. (2001) 'Reinforcement learning in neurofuzzy traffic signal control', European Journal of Operational Research. Elsevier, 131(2), pp. 232-241.
Brockman, G., Cheung, V., Pettersson, L., Schneider, J., Schulman, J., Tang, J. and Zaremba, W. (2016) 'Openai gym', arXiv preprint arXiv:1606.01540.
Bu, X., Rao, J. and Xu, C.-Z. (2009) 'A reinforcement learning approach to online web systems auto-configuration', in 2009 29th IEEE International Conference on Distributed Computing Systems. IEEE, pp. 2-11.
Buşoniu, L., Babuška, R. and De Schutter, B. (2010) 'Multi-agent reinforcement learning: An overview', in Innovations in multi-agent systems and applications-1.
Springer, pp. 183-221.
Busoniu, L., Babuska, R., De Schutter, B. and Ernst, D. (2017) Reinforcement learning and dynamic programming using function approximators. CRC press.
Casas, N. (2017) 'Deep deterministic policy gradient for urban traffic light control', arXiv preprint arXiv:1703.09035.
Cheng, J., Wu, W., Cao, J. and Li, K. (2016) 'Fuzzy group-based intersection control via vehicular networks for smart transportations', IEEE Transactions on Industrial Informatics. IEEE, 13(2), pp. 751-758.
Darmoul, S., Elkosantini, S., Louati, A. and Said, L. Ben (2017) 'Multi-agent immune
networks to control interrupted flow at signalized intersections', Transportation Research Part C: Emerging Technologies. Elsevier, 82, pp. 290-313.
Duan, Y., Chen, X., Houthooft, R., Schulman, J. and Abbeel, P. (2016) 'Benchmarking deep reinforcement learning for continuous control', in International Conference on Machine Learning, pp. 1329-1338.
El-Tantawy, S., Abdulhai, B. and Abdelgawad, H. (2013) 'Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (MARLIN-ATSC): methodology and large-scale application on downtown Toronto', IEEE Transactions on Intelligent Transportation Systems. IEEE, 14(3), pp. 1140-1150.
Elkosantini, S., Mnif, S. and Chabchoub, H. (2011) 'A system for the traffic control in signposted junctions', in 2011 IEEE Symposium on Computational Intelligence in Vehicles and Transportation Systems (CIVTS) Proceedings. IEEE, pp. 52-58.
Foerster, J. N., Farquhar, G., Afouras, T., Nardelli, N. and Whiteson, S. (2018)
'Counterfactual multi-agent policy gradients', in Thirty-Second AAAI Conference on Artificial Intelligence.
Fu, Y., Li, C., Luan, T. H., Zhang, Y. and Mao, G. (2018) 'Infrastructure-cooperative algorithm for effective intersection collision avoidance', Transportation research part C: emerging technologies. Elsevier, 89, pp. 188-204.
Genders, W. and Razavi, S. (2016) 'Using a deep reinforcement learning agent for traffic signal control', arXiv preprint arXiv:1611.01142.
Ghanim, M. S. and Abu-Lebdeh, G. (2015) 'Real-time dynamic transit signal priority optimization for coordinated traffic networks using genetic algorithms and artificial neural networks', Journal of Intelligent Transportation Systems. Taylor \& Francis, 19(4), pp. 327-338.
Kakade, S. and Langford, J. (2002) 'Approximately optimal approximate reinforcement learning', in ICML, pp. 267-274.
Kober, J., Bagnell, J. A. and Peters, J. (2013) 'Reinforcement learning in robotics: A survey', The International Journal of Robotics Research. SAGE Publications Sage UK:
London, England, 32(11), pp. 1238-1274.
Konda, V. R. and Tsitsiklis, J. N. (2000) 'Actor-critic algorithms', in Advances in neural information processing systems, pp. 1008-1014.
Kraemer, L. and Banerjee, B. (2016) 'Multi-agent reinforcement learning as a rehearsal for decentralized planning', Neurocomputing. Elsevier, 190, pp. 82-94.
Krajzewicz, D., Erdmann, J., Behrisch, M. and Bieker, L. (2012) 'Recent development and applications of SUMO-Simulation of Urban MObility', International Journal On Advances in Systems and Measurements, 5(3\&4).
Li, L., Lv, Y. and Wang, F.-Y. (2016) 'Traffic signal timing via deep reinforcement learning', IEEE/CAA Journal of Automatica Sinica. IEEE, 3(3), pp. 247-254.
Li, Y. (2017) 'Deep reinforcement learning: An overview', arXiv preprint arXiv:1701.07274.
Li, Z., Wu, Q., Yu, H., Chen, C., Zhang, G., Tian, Z. Z. and Prevedouros, P. D. (2019) 'Temporal-spatial dimension extension-based intersection control formulation for connected and autonomous vehicle systems', Transportation Research Part C: Emerging Technologies, 104, pp. 234-248. doi: https://doi.org/10.1016/j.trc.2019.05.003.
Lillicrap, T. P., Hunt, J. J., Pritzel, A., Heess, N., Erez, T., Tassa, Y., Silver, D. and Wierstra, D. (2015) 'Continuous control with deep reinforcement learning', arXiv
preprint arXiv:1509.02971.
Littman, M. L. (1994) 'Markov games as a framework for multi-agent reinforcement learning', in Machine learning proceedings 1994. Elsevier, pp. 157-163.
Louati, A., Darmoul, S., Elkosantini, S. and ben Said, L. (2018) 'An artificial immune network to control interrupted flow at a signalized intersection', Information Sciences. Elsevier, 433, pp. 70-95.
Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, O. P. and Mordatch, I. (2017) 'Multiagent actor-critic for mixed cooperative-competitive environments', in Advances in Neural Information Processing Systems, pp. 6379-6390.
Maas, A. L., Hannun, A. Y. and Ng, A. Y. (2013) 'Rectifier nonlinearities improve neural network acoustic models', in Proc. icml, p. 3.
Mao, H., Alizadeh, M., Menache, I. and Kandula, S. (2016) 'Resource management with deep reinforcement learning', in Proceedings of the 15th ACM Workshop on Hot Topics in Networks. ACM, pp. 50-56.
Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D. and Riedmiller, M. (2013) 'Playing atari with deep reinforcement learning', arXiv preprint arXiv:1312.5602.
Mousavi, S. S., Schukat, M. and Howley, E. (2017) 'Traffic light control using deep policy-gradient and value-function-based reinforcement learning', IET Intelligent Transport Systems. IET, 11(7), pp. 417-423.
Odeh, S. M., Mora, A. M., Moreno, M. N. and Merelo, J. J. (2015) 'A hybrid fuzzy genetic algorithm for an adaptive traffic signal system', Advances in Fuzzy Systems. Hindawi Publishing Corp., 2015, p. 11.
Prashanth, L. A. and Bhatnagar, S. (2010) 'Reinforcement learning with function approximation for traffic signal control', IEEE Transactions on Intelligent Transportation Systems. IEEE, 12(2), pp. 412-421.
Schmidhuber, J. (2015) 'Deep learning in neural networks: An overview', Neural networks. Elsevier, 61, pp. 85-117.
De Schutter, B., Hoogendoorn, S. P., Schuurman, H. and Stramigioli, S. (2003) 'A multiagent case-based traffic control scenario evaluation system', in Proceedings of the 2003 IEEE international conference on intelligent transportation systems. IEEE, pp. 678-683. Silver, D., Lever, G., Heess, N., Degris, T., Wierstra, D. and Riedmiller, M. (2014) 'Deterministic policy gradient algorithms', in ICML.
Tampuu, A., Matiisen, T., Kodelja, D., Kuzovkin, I., Korjus, K., Aru, J., Aru, J. and Vicente, R. (2017) 'Multiagent cooperation and competition with deep reinforcement learning', PloS one. Public Library of Science, 12(4), p. e0172395.
Tan, M. (1993) 'Multi-agent reinforcement learning: Independent vs. cooperative agents', in Proceedings of the tenth international conference on machine learning, pp. 330-337.
USDOT (2017) Adaptive Signal Control Technology, Center for Accelerating Innovation. Available at: https://www.fhwa.dot.gov/innovation/everydaycounts/edc-1/asct.cfm.
Wang, S., Huang, W. and Lo, H. K. (2019) 'Traffic parameters estimation for signalized intersections based on combined shockwave analysis and Bayesian Network', Transportation Research Part C: Emerging Technologies. Elsevier BV, 104, pp. 22-37. doi: 10.1016/j.trc.2019.04.023.
Wang, X., Wang, Y., Hsu, D. and Wang, Y. (2014) 'Exploration in interactive personalized music recommendation: a reinforcement learning approach', ACM

Transactions on Multimedia Computing, Communications, and Applications (TOMM). ACM, 11(1), p. 7.
Wang, Z., Bapst, V., Heess, N., Mnih, V., Munos, R., Kavukcuoglu, K. and de Freitas, N. (2016) 'Sample efficient actor-critic with experience replay', arXiv preprint arXiv:1611.01224.
van de Weg, G. S., Vu, H. L., Hegyi, A. and Hoogendoorn, S. P. (2018) 'A Hierarchical Control Framework for Coordination of Intersection Signal Timings in All Traffic Regimes', IEEE Transactions on Intelligent Transportation Systems. IEEE, (99), pp. 1-13.
Wu, J., Ghosal, D., Zhang, M. and Chuah, C.-N. (2017) 'Delay-based traffic signal control for throughput optimality and fairness at an isolated intersection', IEEE Transactions on Vehicular Technology. IEEE, 67(2), pp. 896-909.
Young, T., Hazarika, D., Poria, S. and Cambria, E. (2018) 'Recent trends in deep learning based natural language processing', ieee Computational intelligenCe magazine. IEEE, 13(3), pp. 55-75.
Zeng, J., Hu, J. and Zhang, Y. (2018) 'Adaptive traffic signal control with deep recurrent Q-learning', in 2018 IEEE Intelligent Vehicles Symposium (IV). IEEE, pp. 1215-1220. Zhao, T. and Eskenazi, M. (2016) 'Towards end-to-end learning for dialog state tracking and management using deep reinforcement learning', arXiv preprint arXiv:1606.02560. Zhao, W., Ngoduy, D., Shepherd, S., Liu, R. and Papageorgiou, M. (2018) 'A platoon based cooperative eco-driving model for mixed automated and human-driven vehicles at a signalised intersection', Transportation Research Part C: Emerging Technologies. Elsevier, 95, pp. 802-821.

