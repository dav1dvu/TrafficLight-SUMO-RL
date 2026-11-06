# Batch-Augmented Multi-Agent Reinforcement Learning for Efficient Traffic Signal Optimization 

Yueh-Hua Wu ${ }^{1,2}$, I-Hau Yeh ${ }^{3}$, David Hu ${ }^{3}$, Hong-Yuan Mark Liao ${ }^{2}$<br>${ }^{1}$ National Taiwan University<br>${ }^{2}$ Academia Sinica, Taiwan<br>${ }^{3}$ Elan Corporation


#### Abstract

The goal of this work is to provide a viable solution based on reinforcement learning for traffic signal control problems. Although the state-of-the-art reinforcement learning approaches have yielded great success in a variety of domains, directly applying it to alleviate traffic congestion can be challenging, considering the requirement of high sample efficiency and how training data is gathered.

In this work, we address several challenges that we encountered when we attempted to mitigate a serious traffic congestion occurring in a metropolitan area. Specifically, we are required to provide a solution that is able to (1) handle the traffic signal control when certain surveillance cameras that retrieve information for reinforcement learning are down, (2) learn from batch data without a traffic simulator, and (3) make control decisions without shared information across intersections.

We present a two-stage framework to deal with the above-mentioned situations. The framework can be decomposed into an Evolution Strategies approach that gives a fixed-time traffic signal control schedule and a multi-agent off-policy reinforcement learning that is capable of learning from batch data with the aid of three proposed components, bounded action, batch augmentation, and surrogate reward clipping.

We show that the evolution strategies method is able to obtain a fixed-time control schedule that outperforms reinforcement learning agents dynamically adjusting traffic light duration with much fewer samples from simulators. For the multi-agent reinforcement learning part, the bounded action component maintains stability under the multi-agent scenario where controller at each intersection should make decision independently. The surrogate reward clipping enables multi-agent and off-policy reinforcement learning approaches to learn from batch data without a simulator in a cooperative task. Lastly, the batch augmentation mitigates the lack of efficiency in collecting data in traffic signal control problems. Our experiments show that the proposed framework reduces traffic congestion by 36\% in terms of waiting time compared with the currently used fixed-time traffic signal plan. Furthermore, the framework requires only 600 queries to a simulator to achieve the result.


## 1 Introduction

Reinforcement learning (RL) as well as multi-agent reinforcement learning (MARL) are of great interest since plenty of real-world problems can be modeled as sequential decision-making problems. Although RL $^{1}$ has showed its unprecedented capability of learning to achieve complicated tasks such as playing Go [Silver et al., 2017], it is, however, quite sample inefficient and usually requires a strong simulator so that the RL agent can learn from a large number of trial and error.

[^0]As a result, the real-world application of RL is still quite limited since a simulator that can well react as a real environment and is fast enough to generate sufficient data is usually unaffordable.

Throughout the process of developing an efficient and portable RL solution that is compatible with traffic light controllers, we realize that some settings that previous work considered may be impractical due to its requirement of collecting real-time information from all intersections to make a thorough control decision and its authority of changing traffic signals at will. In practice, making control decision according to all observed information from intersections can be challenging since the transmission of local observations may be lagging or even shutdown. Besides, for better user experience, the countdown signals of traffic lights should be provided, which suggests that the number of the collected training data for RL learning would be much fewer and the decision made by the RL controllers should be able to handle traffic situations for more than a hundred seconds.

In this work, we address the following challenges that we encountered when applying RL and MARL approaches to alleviate traffic congestion in a metropolitan area: (1) collecting training data from simulators and real world can be slow especially when predicting the length of traffic signals is required; (2) RL methods are easily stuck at local optimum when solving traffic signal control for multiple adjacent intersections; and (3) learning in the on-policy or the off-policy setting is not always allowed since a traffic simulator and exploration for RL in real world are sometimes unavailable.

We propose a decentralized framework that allows traffic light controllers at different intersections to make decision independently. The framework is composed of an Evolution Strategies (ES) part and an MARL part. The ES method first optimizes a fixed-time traffic control schedule that serves as an initialization for the following MARL part. The advantages of using ES are twofold. The learning is much more sample efficient than directly applying RL methods and learning from scratch. Even though the result is merely a fixed-time schedule, it outperforms RL methods in terms of traffic control objective such as waiting time by a large margin. The other advantage is that the result is a fixed-time schedule that does not take real-time information as input; instead, it learns from the whole traffic flow distribution within a period, which provides a steady and reliable solution when surveillance cameras are down.

The MARL part can learn from a fixed-time control schedule in a batch RL fashion [Lange et al., 2012]; that is, the proposed MARL method does not need further interactions with simulators or the real world while training. The method is based on an off-policy MARL approach, MADDPG [Lowe et al., 2017], that requires interactions with environments to update the estimate of its value function. To enable off-policy MARL approaches to learn from batch data, we start from discussing the current limitation of off-policy methods and attribute it to the overfitting to the given reward function. Then, we propose surrogate reward clipping that regularizes the learned value function and mitigates the overfitting problem. Besides, we propose batch augmentation that deals with the lack of training data by incorporating traffic knowledge and introducing additional information that RL methods can utilize.

### 1.1 Background

In this section, we will first define the terms that are commonly used in traffic signal control literature. Then, we will introduce the problem setting of reinforcement learning and the corresponding objective that would be optimized to learn the desired tasks. Lastly, a brief introduction will be provided to bridge the gap between traffic signal control and reinforcement learning. The introduction is regrading what traffic information is usually adopted to serve as the input, output, and the objective in reinforcement learning.

### 1.1.1 Term Definition in Traffic Signal Control

To ensure the validity of the term definition adopted in this work, we refer to the definition given by Wei et al. [2019].

- Movement signal: A movement signal is defined on the traffic movement, with green signal indicating the corresponding movement is allowed and red signal indicating the movement is prohibited.
- Phase: A phase is a combination of movement signals. To comprehend the concept of the phase in an intersection, one may produce a representation of the intersection by lining up all the traffic lights at that intersection with a certain order and such representation correspond to the phase. Different representations indicate different phases.
- Signal plan: A signal plan of an intersection is a sequence of phases $p_{i}$ with $t_{i}$ indicating the corresponding phase period. It can be represented by a set $\left\{\left(p_{i}, t_{i}\right)\right\}_{i=1}^{n}$ and $p_{i+1}$ occurs right after $p_{i}$.
- Cycle-based signal plan: A cycle-based signal plan is a kind of signal plan where the sequence of phases operates in a cyclic order.

### 1.1.2 Multi-Agent Reinforcement Learning and Markov Games

Our setting is based on the standard Markov Decision Process (MDP) [Sutton and Barto, 1998]. MDP is represented by a tuple $\langle\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma\rangle$, where $\mathcal{S}$ is the state space, $\mathcal{A}$ is the action space, $\mathcal{P}\left(s_{t+1} \mid s_{t}, a_{t}\right)$ is the transition density of state $s_{t+1}$ at time step $t+1$ given action $a_{t}$ made under state $s_{t}$ at time step $t, \mathcal{R}(s, a)$ is the reward function, and $\gamma \in(0,1)$ is the discount factor. An agent's behavior corresponds to a policy $\pi$ in reinforcement learning. A policy $\pi$ maps states to a probability distribution over the actions, $\pi: S \rightarrow \mathcal{P}(\mathcal{A})$. The performance of $\pi$ is evaluated in the $\gamma$-discounted infinite horizon setting and its expectation can be represented with respect to the trajectories generated by $\pi$ :

$$
\mathbb{E}_{\pi}[\mathcal{R}(s, a)]=\mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t} \mathcal{R}\left(s_{t}, a_{t}\right)\right],
$$

where the expectation on the right-hand side is taken over the densities $p_{0}\left(s_{0}\right), \mathcal{P}\left(s_{t+1} \mid s_{t}, a_{t}\right)$, and $\pi\left(a_{t} \mid s_{t}\right)$ for all time steps $t$. Reinforcement learning algorithms [Sutton and Barto, 1998] aim to maximize Eq. (1) with respect to $\pi$.

In this work, we consider a multi-agent extension of MDPs called partially observable Markov games [Littman, 1994] since our goal is to develop a decentralized framework, where the information is not allowed to be shared among intersections. Similarly to MDP, the Markov game for $N$ agents is defined by a set of states $\mathcal{S}_{1}, \mathcal{S}_{2}, \cdots, \mathcal{S}_{N}$ and a set of actions $\mathcal{A}_{1}, \mathcal{A}_{2}, \cdots, \mathcal{A}_{N}$. The states in this setting are only partially observable and what the agents are given is a set of observations $\mathcal{O}_{1}, \mathcal{O}_{2}, \cdots, \mathcal{O}_{N}$. Each agent $i$, depending on the type of RL approaches, follows a stochastic policy $\pi_{i}: \mathcal{O}_{i} \times \mathcal{A}_{i} \mapsto[0,1]$ or a deterministic policy $\mu_{i}: \mathcal{S} \mapsto \mathcal{A}_{i}$ to choose an action. The next states will be produced according to the chosen actions, the states, and the state transition function $\mathcal{T}: \mathcal{S} \times \mathcal{A}_{1} \times \cdots \times \mathcal{A}_{N} \mapsto \mathcal{S}$. Each agent $i$ aims to optimize its own total expected return $R_{i}=\sum_{t=0}^{T} \gamma^{t} r_{i}^{t}$, where $r_{i}: \mathcal{S} \times \mathcal{A}_{i} \mapsto \mathbb{R}$ is a reward function, $\gamma$ is a discount factor, and $T$ is the time horizon.

### 1.1.3 Multi-Agent Deep Deterministic Policy Gradient

Policy Gradient. Policy gradient algorithms are a popular choice for a variety of RL tasks and have been applied to multi-agent settings [Lowe et al., 2017]. Denote the state visitation density by policy $\pi$ as $\rho^{\pi}$. The main idea is to update the policy $\pi$ parameterized by $\theta$ so that the objective $J(\theta)=\mathbb{E}_{s \sim \rho^{\pi}, a \sim \pi}[R]$ is maximized, by taking gradient steps in the direction of $\nabla_{\theta} J(\theta)$ :

$$
\nabla_{\theta} J(\theta)=\mathbb{E}_{s \sim \rho^{\pi}, a \sim \pi}\left[\nabla_{\theta} \log \pi(a \mid s) Q^{\pi}(s, a)\right],
$$

where $Q^{\pi}$ is the value function that is used to estimate the total expected return of following policy $\pi$. Several practical algorithms have been proposed by adopting different approaches to estimate $Q^{\pi}$ [Sutton and Barto, 2018; Williams, 1992].
Deterministic Policy Gradient (DPG). It is of interest for policy gradient (Eq. 2) to consider the case when the policy is deterministic [Silver et al., 2014]. With a slight abuse of notation, we denote that the deterministic policy $\mu$ is parameterized by $\theta$. We may rewrite Eq. 2 under the condition that the action space $\mathcal{A}$ is continuous:

$$
\nabla_{\theta} J(\theta)=\mathbb{E}_{s \sim \mathcal{D}}\left[\left.\nabla_{\theta} \mu(a \mid s) \nabla_{a} Q^{\mu}(s, a)\right|_{a=\mu(s)}\right],
$$

where $\mathcal{D}$ is the replay buffer where DPG stores state samples with previous policies.
Deep Deterministic Policy Gradient (DDPG). DDPG is based on the above deterministic policy gradient. DDPG is an off-policy approach that utilizes neural networks as function approximators for the policy $\mu$ and the value function $Q^{\mu}$. To stabilize the learning of the value function, the use of the target network is proposed in DDPG. Since the update of the value function is via minimizing a loss in a recursive fashion,

$$
\mathcal{L}=\mathbb{E}_{s_{t} \sim \rho^{\beta}, a_{t} \sim \beta}\left[\left(Q^{\mu}\left(s_{t}, a_{t}\right)-y_{t}\right)^{2}\right],
$$

where $y_{t}=r\left(s_{t}, a_{t}\right)+\gamma Q^{\mu}\left(s_{t+1}, \mu\left(s_{t+1}\right)\right)$ and $\beta$ is a stochastic policy for exploration, the change of the target $y_{t}$ keeps the value function from converging to a proper local optima. The proposed target network replaces the value function used to estimate $y_{t}$ with a delayed value function so that the target value will not be altered too much during training.
Multi-Agent Deep Deterministic Policy Gradient (MADDPG). There are different multi-agent settings related to information sharing for MARL. Some approaches consider a completely independent case where the agents are totally isolated at the training and the inference phases. MADDPG is operated upon the setting where the information sharing is allowed in the training phase but the agents can only observe local information at execution time. Therefore, similarly to Foerster et al. [2018], MADDPG is a framework of centralized training with decentralized execution.

The motivation behind MADDPG is the non-stationary environment induced from the other agents that prevents traditional single-agent policy gradient from converging to an optimal policy. Consider a game with $N$ agents with policies parameterized by $\boldsymbol{\theta}=\left\{\theta_{1}, \cdots, \theta_{N}\right\}$ and let $\pi=\left\{\pi_{1}, \cdots, \pi_{N}\right\}$. For agent $i$, since the other agents can be regarded as a part of the environment, the fact that each agent is changing during training results in optimization under a dynamic environment. From another aspect, if the actions taken by all agents are known, the environment can still remain stationary as the policies change since $\operatorname{Pr}\left(s^{\prime} \mid s, a_{1}, \cdots, a_{N}, \pi_{1}, \cdots, \pi_{N}\right)=\operatorname{Pr}\left(s^{\prime} \mid s, a_{1} \cdots, a_{N}\right)=\operatorname{Pr}\left(s^{\prime} \mid s, a_{1}, \cdots, a_{N}, \pi_{1}^{\prime}, \cdots, \pi_{N}^{\prime}\right)$ for any $\pi_{i} \neq \pi_{i}^{\prime}$. Based on the above observation, MADDPG proposes to extend the value function to a centralized state-value function $Q_{i}=\left(x, a_{1}, \cdots, a_{N}\right)$, where $x=\left(o_{1}, \cdots, o_{N}\right)$ consist of the
observations of all agents. The policy gradient of the expected return for agent $i$ can then be expressed as,

$$
\nabla_{\theta_{i}} J\left(\theta_{i}\right)=\mathbb{E}_{s \sim p^{\mu}, a_{i} \sim \pi_{i}}\left[\nabla_{\theta_{i}} \log \pi_{i}\left(a_{i} \mid o_{i}\right) Q_{i}\left(x, a_{1}, \cdots, a_{N}\right)\right] .
$$

Since MADDPG is straightforward and easy to implement, we use MADDPG as the underlying MARL method in our experiments. However, it should be noted that the proposed Batch Augmentation and Surrogate Reward Clipping are compatible with any off-policy RL approaches and also MARL in cooperative scenarios.

### 1.2 Reinforcement Learning for Traffic Signal Control

To utilize RL to optimize traffic signal control, it is required to determine the objective of the control problem and discover the corresponding reward function. In addition to the reward function, the features that potentially give a correct description of a traffic network are also discussed in some previous work.

There are some possible reward functions such as queue length, waiting time, and change of delay and the choice of the reward function determines the task the RL agents attempt to learn. To take care of every aspect, we may also optimize a weighted linear combination of all the components. The state features are also an important factor for RL agents to learn well-behaved policies. Without informative states, it would be harder for RL agents to make an inference from the received observation $o$ to the real state $s$. There are some common options to represent traffic situations such as queue length, volume, speed, and position of vehicles.

In this work, we propose a state- and reward-agnostic framework, which means that we do not focus on a certain type of state or reward and it is capable of handling a variety of kinds of states and rewards such as queue length and change of delay. With the aid of neural network architectures, it is also straightforward to handle high-dimensional states such as multiple images by adding convolution layers to the function approximators for the policy and value networks.

We study a specific type of action space, cycle-based signal plan, for traffic signal control. There are some common action definitions [Wei et al., 2019] in previous work such as:

- Keep or change the current phase in a fixed order of a signal plan.
- Keep or choose the next phase to change.
- Set current phase duration.
- Set cycle-based phase ratio.
- Set cycle-based phase length. The difference in determining the length and the ratio is that setting the ratio indicates that the total length is fixed and setting the length has more flexibility of choosing a better cycle length.

In this work, setting cycle-based phase length for multiple intersections at the beginning of a cycle is the action. Although keeping or changing the current seems to be a straightforward action space for RL, this kind of action fails to provide countdown signals for drivers and results in worse user experience empirically. Furthermore, since the currently used fixed-time signal controllers take the signal length as input, to make the developed algorithm compatible with the controllers and to prevent additional cost at designing new controllers, setting cycle-based phase length is the best option among the common action spaces. Setting cycle-based length, however, is relatively difficult to optimize since it takes a longer time to collect a single state-action pair. For instance, when the action is to keep or to change the current phase, to collect one
state-action pair, it takes merely a sampling step that is usually between 1 to 10 seconds. On the other hand, the cycle length can be up to 100 to 200 seconds at a major avenue, and gathering the state-action pairs become rather time-consuming.

To sum up, from the standpoint of providing easy-to-use and economic algorithm, we develop a framework that is able to optimize the cycle-based phase length and to learn from much fewer state-action pairs compared with the standard MARL method.

### 1.3 Problem Setting

Denote the given phase sequences for $N$ intersections as $\left\{\left\{p_{i, j}\right\}_{i=1}^{n_{j}}\right\}_{j=1}^{N}$, where $n_{j}$ is the number of phases of intersection $j$. The action is the corresponding phase length $\boldsymbol{a}_{t}=\left\{\left\{t_{i, j}\right\}_{i=1}^{n_{j}}\right\}_{j=1}^{N}$. To make the action space more manageable and to synchronize intersections for better traffic flow, we impose a length constraint such that

$$
\sum_{i=1}^{n_{j}} t_{i, j}=\sum_{i=1}^{n_{z}} t_{i, z}, \quad \text { for } j \neq z .
$$

The objective we aim to optimize is the total reward sum $\mathbb{E}_{s \sim \rho_{\pi}, a \sim \pi}[R]$ as mentioned in Section 1.1.3. It can be any factors such as queue length or change of delay. In our experiments, we maximize the negative average waiting time,

$$
\begin{aligned}
R & =\sum_{t=0}^{T} r\left(s_{t}, a_{t}\right) \\
& =-\sum_{t=0}^{T} \mathbb{E}_{s_{t} \sim \rho_{\pi}, a_{t} \sim \pi}\left[\frac{1}{\ell\left(a_{t}\right)} \text { WaitingTime }\left(s_{t}, a_{t}\right)\right],
\end{aligned}
$$

where

$$
\ell\left(a_{t}\right)=\frac{\text { length of } a_{t} \text { in seconds }}{\text { sampling length } \delta_{s} \text { in seconds }},
$$

and $\pi=\left\{\pi_{1}, \pi_{2}, \cdots, \pi_{N}\right\}$ is a set of all policies at each intersection. The policies are decentralized and sharing information at execution time is not allowed. It should be noted that the symbol $t$ in Eq. 8 indicates the number of cycles. The WaitingTime function gives the summation of waiting time of vehicles in the targeted traffic network during $a_{t}$.

## 2 Related work

To the best of our knowledge, this work presents the first framework that optimizes the cyclebased signal plan in the decentralized multi-agent scenario. Furthermore, the proposed MARL method is able to directly learn from batch data, which suggests its potential to improve the current traffic signal control plan without simulators.

Some previous work considers a similar action space but for only one intersection. To reduce action space, Liang et al. [2018] proposes to estimate the length difference between the next cycle and the current one but it considers that only one phase is changed and the amount of the difference is fixed. For example, if there are three phases and the corresponding phase length are $\left(t_{1}, t_{2}, t_{3}\right)$, then the possible length combinations for the next cycle are $\left(t_{1} \pm \triangle t, t_{2} \pm \triangle t, t_{3} \pm \triangle t\right)$ and $\left(t_{1}, t_{2}, t_{3}\right)$ with $\triangle t$ some predefined value. The action space in Casas [2017] is the cycle-based phase ratio and the cycle length is decided via grid search. Although Casas [2017] aims to solve traffic congestion for multiple intersections, it assumes that the controllers are centralized and the proposed algorithm can be realized by a single agent.

![](https://cdn.mathpix.com/cropped/dd3b9c5b-3f87-4b5b-8a52-989ee20cd95e-07.jpg?height=527&width=965&top_left_y=248&top_left_x=551)
Figure 1: Framework details.

## 3 Proposed Method

In this section, we will present our framework as shown in Figure. 1. The proposed Evolution Strategies for fixed-time traffic signal optimization (ES) provides a stable and sample-efficient algorithm to optimize the length of each phase for multiple intersections. Note that the total cycle length is changeable and we empirically found that the cycle length plays an important role in traffic signal control.

The proposed MARL method is able to learn an adaptive control system from a fixed-time control schedule. To enhance its generalizability and applicability, we consider the batch RL setting [Lange et al., 2012], where interacting with simulators or the real world is not allowed. This setting is especially suitable for traffic signal control since creating a simulator that is able to perfectly imitate the real transition in the real world is quite costly and the simulation rate may be too slow to satisfy the sample complexity of typical RL methods. Toward this end, we propose three components, surrogate reward clipping, bounded action, and batch augmentation, which empower the approach's potential to learn from batch data in our experiments with much fewer data than the MADDPG baseline. Concretely, the MADDPG is not able to attain a multi-agent policy that is able to surpass the original fixed-time control plan with the same amount of data and the proposed components obtain a multi-agent policy that reduces waiting time by 16\% in our experiments.

Since we use neural networks as the function approximators for the policy and the value function, thanks to a variety of neural network architectures, the proposed method is capable of handling a wide range of state and reward representations. The states can be given in the form of high-dimensional sequential representations such as images and temporal data, respectively. To learn from such data, we may simply incorporate convolutional layers [Karpathy et al., 2014; Kim, 2014; Krizhevsky et al., 2012] or transformer [Jaderberg et al., 2015] to our function approximators. In other words, the proposed framework including the ES and the MARL parts is both state-agnostic and reward-agnostic, which suggests that the users of our framework are free to utilize any task-specific information and network architecture.

### 3.1 Evolution strategies for fixed-time traffic signal optimization

Evolution strategies (ES) [Rechenberg, 1994] is a particular set of black-box optimization algorithms, which is indifference to the distribution of the fitness function it attempts to optimize. Specifically, the ES algorithms we use in this work belong to natural evolution strategies (NES) [Glasmachers et al., 2010a,b; Schaul et al., 2011]. NES considers a population with a distribution over parameters $p_{\phi}(\theta)$ and the goal of NES is to maximize the average fitness function over the
distribution $\mathbb{E}_{\theta \sim p_{\phi}}[F(\theta)]$. The parameter $\theta$ usually represents weights of a neural network in optimization problems.

To utilize NES to solve traffic signal optimization, we propose to directly concatenate all phase length to represent the signal state of the current traffic network: $\theta=\left(t_{1,1}, t_{2,1}, \cdots, t_{n_{1}, 1}, \cdots, t_{n_{N}, N}\right)$. The fitness function, as mentioned in Section 1.3, is average negative waiting time.

To learn to maximize $F(\theta)$, we may parameterize the distribution $p_{\phi}$ as an isotropic multivariate Gaussian with mean $\phi$ and fixed covariance $\sigma^{2} I$, which gives another form of the average fitness function:

$$
\mathbb{E}_{\theta \sim p_{\phi}}[F(\theta)]=\mathbb{E}_{\epsilon \sim N(0, I)}[F(\theta+\sigma \epsilon)] .
$$

To optimize the objective, we may derive the gradient with the aid of the score function estimator [Salimans et al., 2017]:

$$
\nabla_{\theta} \mathbb{E}_{\epsilon \sim N(0, I)}[F(\theta+\sigma \epsilon)]=\frac{1}{\sigma} \mathbb{E}_{\epsilon \sim N(0, I)}[F(\theta+\sigma \epsilon) \epsilon] .
$$

Since the gradient in Eq. 11 can be empirically estimated by gathering samples and calculating (simulating) the fitness value, the NES algorithm optimizes the fitness function $F(\theta)$ by altering between two phases [Salimans et al., 2017]: (1) sampling perturbations $\epsilon_{1}, \epsilon_{2}, \cdots, \epsilon_{n} \sim \mathcal{N}(0, I)$ and (2) updating parameters,

$$
\theta_{t+1} \leftarrow \theta_{t}+\alpha \frac{1}{n \sigma} \sum_{i=1}^{n} F_{i} \epsilon_{i},
$$

where $\alpha$ is learning rate and $n$ is the number of samples.
To employ NES to optimize the length of the phases at each intersection, it should be noted that there are a number of constraints for the parameter $\theta$ :

1. to synchronize each intersection for better traffic flow, the cycle length at each intersection are the same;
2. the length of each phase is lower and upper bounded for reasonable traffic signal design.

As a result, we should put more effort in sampling perturbations for traffic signal phases. We propose a sampling method exclusively for optimizing fixed-time traffic signal control:

1. find the intersection $i$ with the least number of phases,
2. sample perturbations for each phase $\triangle t_{1, i}, \cdots, \triangle t_{n_{i}, i}$ from $\mathcal{N}(0, \sigma)$ at intersection $i$ and clip the values so that $t_{1, i}+\Delta t_{1, i}, \cdots, t_{n_{i}, i}+\Delta t_{n_{i}, i}$ are within the valid range,
3. compute the sum of the perturbations $\Delta t=\sum_{j=1}^{n_{i}} \Delta t_{j, i}$,
4. for each intersection $k \neq i$, sample perturbations for phases 1 to $n_{k}-1$ from $\mathcal{N}(0, \sigma)$ and the perturbation for the last phase is determined by $\Delta t-\sum_{z=1}^{n_{k}-1} \Delta t_{z, k}$; clipping the phase difference so that the new phases are valid.

The reason why we aim to choose the intersection with the least number of phases to compute the difference sum is because the variance of the sum $n_{i} \sigma^{2}$ is in proportion to the number of phases. Therefore, if the chosen $n_{i}$ is too much larger than $n_{j}$, it is equivalent to using large learning rate and the update would be less stable.

In the above-mentioned perturbation method, all perturbations are sampled from a normal distribution $\mathcal{N}(0, \sigma)$ and since we maintain the same cycle length for all intersections, the scale of
the perturbation of the last phase may be different. To handle the mismatch of perturbation scale within an intersection, an alternative way is to apply intersection-conditioned variance. Instead of sampling from $\mathcal{N}(0, \sigma)$, for each intersection $i$, we may obtain the perturbation from $\mathcal{N}\left(0, \frac{\sigma}{\sqrt{n_{i}}}\right)$ so that the variance of the sum of the perturbations at each intersection is approximately $\sigma^{2}$. The method is summarized below:

1. randomly choose an intersection $i$,
2. sample perturbations for each phase $\Delta t_{1, i}, \cdots, \Delta t_{n_{i}, i} \sim \mathcal{N}\left(0, \frac{\sigma}{\sqrt{n_{i}}}\right)$ at intersection $i$ and clip the values so that $t_{1, i}+\triangle t_{1, i}, \cdots, t_{n_{i}, i}+\triangle t_{n_{i}, i}$ are within the valid range,
3. compute the sum of the perturbations $\Delta t=\sum_{j=1}^{n_{i}} \Delta t_{j, i}$,
4. for each intersection $k \neq i$, sample perturbations for phases 1 to $n_{k}-1$ from $\mathcal{N}\left(0, \frac{\sigma}{n_{k}}\right)$ and the perturbation for the last phase is determined by $\Delta t-\sum_{z=1}^{n_{k}-1} \Delta t_{z, k}$; clipping the phase difference so that the new phases are valid.

Although the proposed perturbation is no longer i.i.d. and Eq. 11 may not hold, the real gradient can be approximated by Eq. 11 when the variance $\sigma^{2}$ is smaller. Empirically, we will show in the experiments that such approximation is accurate enough to consistently improve the performance.

### 3.2 Multi-Agent Reinforcement Learning from Batch Data

In this section, we present an MARL method that is capable of learning from batch data. Specifically, we propose three components that enable off-policy MARL approaches such as MADDPG to learn from batch data without suffering from extrapolation error [Fujimoto et al., 2018].

To be more precise, the problem setting of our MARL approach is that given a fixed-time signal control plan $\pi_{\text {fix }}$ and state-action pairs sampled with $\pi_{\text {fix }}$, our goal is to find an adaptive control policy that is decentralized at execution time and outperforms $\pi_{\mathrm{fix}}$. The setting is practical and allows us to easily improve the currently used traffic signal plan without additional construction of an accurate simulator or effort in collecting new data.

Although it may sound trivial that adaptive policies are superior to the fixed ones, empirically there are some challenges induced from empirical traffic concerns that hinder us from directly employing state-of-the-art MARL approaches and attaining better results. Examples are the above-mentioned decentralized decision making and the difficulty in gathering a large amount of training data due to the time-consuming action space.

### 3.2.1 bounded action

To learn from a set of state-action pairs, a straightforward way is to utilize behavior cloning [Schaal, 1999] (BC) or batch RL [Lange et al., 2012] (BRL) to derive a similar or superior policy to the one collecting those pairs. However, we found that to imitate the given policy, directly adopting BC and BRL methods and learning from scratch can easily fall into local optimums that are much worse than the given policy. We attribute this observation to the fact that a reasonable plan for traffic networks should properly arrange traffic lights so that traffic flows can proceed from one intersection to another. Although the concept is simple, it is hard for RL controllers to pick up the idea mostly because the viable solution space gets smaller when the traffic network becomes larger; as we consider more intersections, the influence of phase conflict among intersections will be amplified. This explains why the currently employed fixed-time signal plan is likely to perform better than RL results.

As a result, we propose to predict a bounded phase difference instead of the whole phase length. Concretely, the original MARL produce phase length $\boldsymbol{a}_{t}=\left\{\left\{t_{i, j}\right\}_{i=1}^{n_{j}}\right\}_{j=1}^{N}$ at the beginning of each phase cycle to maximize the return and we propose to produce the phase length difference $\boldsymbol{a}_{t}^{\prime}=\left\{\left\{\triangle t_{i, j}\right\}_{i=1}^{n_{j}}\right\}_{j=1}^{N}$ and the phase length can be recovered via

$$
\boldsymbol{a}_{t}=\left\{\left\{b_{i, j}+\Delta t_{i, j}\right\}_{i=1}^{n_{j}}\right\}_{j=1}^{N},
$$

where $\left\{\left\{b_{i, j}\right\}_{i=1}^{n_{j}}\right\}_{j=1}^{N}$ is a fixed-time traffic plan. We may directly use the currently deployed traffic signal plan or the result from the ES method as $\left\{\left\{b_{i, j}\right\}_{i=1}^{n_{j}}\right\}_{j=1}^{N}$. The value of $\triangle t_{i, j}$ is bounded by $\pm \delta$ and $\delta>0$.

There are a number of advantages of learning the phase difference. The first aspect is that to alleviate traffic congestion, the traffic signal should be reliable and usually predictable. Learning to give a bounded difference also bound the phase difference between the last cycle and the current one (at most $2 \delta$ ). Another advantage is that it enables the decentralized traffic system to become more trustworthy. Since the traffic information is not shareable while the adaptive system is deployed, it is possible that the other agents do not respond as expected, which may result in serious blockage. The use of the bounded difference greatly reduces such risk to a tolerable level. Lastly, we will show in the proposed batch augmentation that the bound of the phase difference $\delta$ influences the quality of the approximation and provides a trade-off between output flexibility and learning efficiency.

### 3.2.2 batch augmentation

To correctly represent situations of a traffic network, various kind of elements have been proposed to describe the environment such as queue length, waiting time, volume, etc. As a result, the state representation is usually of high dimension. As discussed in previous sections, the neural network architectures of the policies are capable of handling high dimensional state space but the estimation of reward function still rely on standard sampling on high dimensional space. Concretely, since the action of our problem setting is the cycle-based phase length, it takes several sampling steps to compute the WaitingTime function in Eq. 8,

$$
\operatorname{WaitingTime}\left(s_{t}, a_{t}\right)=\sum_{i=0}^{\ell\left(a_{t}\right)-1} \operatorname{WaitingTime}\left(s_{t+\frac{i}{\ell\left(a_{t}\right)}} \delta_{s}, a_{t+\frac{i}{\ell\left(a_{t}\right)}}^{\prime} \delta_{s}\right),
$$

where $a_{t+\frac{i}{\ell\left(a_{t}\right)} \delta_{s}}^{\prime}$ is an action that indicates the current phase that lasts $\left|a_{t+\frac{i}{\ell\left(a_{t}\right)} \delta_{s}}^{\prime}\right|=\delta_{s}$. This result is derived from the fact that the MDP $(\mathcal{M})$ we consider consist of a smaller MDP $\left(\mathcal{M}^{\prime}\right)$, where decision making occurs at every sampling step.

Although it is valid to utilize sampling to acquire $\operatorname{WaitingTime}\left(s_{t}, a_{t}\right)$, the stochastic environment and high dimensional state representation result in high estimation variance. The empirically high variance is one of the reasons for sample inefficiency. An example is that if we already know that distribution has low or no variance, then usually few samples are required to draw the outline of such distribution and vice versa. As a result, we propose a data augmentation method that incorporates traffic knowledge and enables us to learn sample enhanced value function for multiple phases. The additional value functions substantially reduce the variance of policy gradient estimates at the cost of some bias. The discussion about the trade-off between estimation bias and variance for RL can be found in Schulman et al. [2015].

In the following content, we will first introduce the batch augmentation method for intersections with two phases and will further extend the method to the cases with multiple phases.

![](https://cdn.mathpix.com/cropped/dd3b9c5b-3f87-4b5b-8a52-989ee20cd95e-11.jpg?height=337&width=1427&top_left_y=272&top_left_x=325)
Figure 2: Batch augmentation for two phases.

Two Phases. Before introducing batch augmentation, we would like to reiterate that the update of the value function of off-policy RL depends on the exploration policy $\beta$ instead of the agent policy $\mu$ as indicated in the expected value of Eq. 4. In other words, the update of the value function can be comprehended as a way to improve understanding of the consequences and the knowledge regarding the environment. As a result, although it takes much time to collect a single state-action pair when the action is to set the cycle-based phase length, we may utilize the consequences given in the state-action pair to provide more knowledge to the value function.

An example is illustrated in Figure 2. For better clarity, we will use a state and the next state to represent a state-action pair. Suppose that the intersection has only two phases and the sampling step length equals 0.25 cycle length. Originally, in the given example, we have only two state-action pairs, $\left(s_{t}, s_{t+1}\right)$ and $\left(s_{t+1}, s_{t+2}\right)$. In addition to the two pairs, we may also infer a consequence $\left(s_{t+0.25}, s_{t+1}\right)$, which means that if we reduce the length of phase 1 with 0.25 cycle length and begin from $s_{t+0.25}$, we will end up with $s_{t+1}$. Similarly, we may enhance the given data and the number of pairs increases from 2 to 5. It should be noted that we cannot directly infer $\left(s_{t+0.75}, s_{t+1}\right)$ or $\left(s_{t+1.5}, s_{t+2}\right)$ since those consequences do not include information about phase 1. Consequently, the above-mentioned batch augmentation may work well for intersections that have few phases but the influence becomes limited as the number of phases increases. To address the problem, we propose to learn truncated value functions in the following discussion for multiple phases.

Multiple Phases. To utilize the batch augmentation method for intersections with multiple phases, we may first decompose the original value function with respect to different phases. Since this method can cope with common reward function used for traffic signal control such as queue length, speed, and waiting time, for better representability, we replace the negative WaitingTime function in Eq. 8 and Eq. 13 with a reward function $f_{r}(s, a)$. Let $n$ denote the number of phases, the action $a_{t}=\left(t_{1}, \cdots, t_{n}\right)$ represents the length of each phase, and $s_{i}^{\prime}:=s_{t+\frac{\sum_{j=0}^{i-1} t_{j}}{\sum_{j=1}^{n} t_{j}}}$. We may

![](https://cdn.mathpix.com/cropped/dd3b9c5b-3f87-4b5b-8a52-989ee20cd95e-12.jpg?height=265&width=1001&top_left_y=274&top_left_x=529)
Figure 3: The green dotted lines indicate augmented data that can be utilized to train the truncated value function $Q_{i}^{\mu}$.

rewrite the expected value of the value function $Q^{\mu}$ :

$$
\begin{aligned}
Q^{\mu}\left(s_{t}, a_{t}\right) & =\mathbb{E}_{s_{t+1} \sim \mathcal{D}}\left[r\left(s_{t}, a_{t}\right)+\gamma Q^{\mu}\left(s_{t+1}, \mu\left(s_{t+1}\right)\right)\right] \\
& =\mathbb{E}_{s_{t+1} \sim \mathcal{D}}\left[\frac{1}{\ell\left(a_{t}\right)} f_{r}\left(s_{t}, a_{t}\right)+\gamma Q^{\mu}\left(s_{t+1}, \mu\left(s_{t+1}\right)\right)\right] \\
& =\mathbb{E}_{s_{t+1} \sim \mathcal{D}}\left[\frac{1}{\ell\left(a_{t}\right)} \sum_{i=1}^{n} f_{r}\left(s_{i}^{\prime}, t_{i}\right)+\gamma Q^{\mu}\left(s_{t+1}, \mu\left(s_{t+1}\right)\right)\right] \\
& =\mathbb{E}_{s_{t+1} \sim \mathcal{D}}\left[\frac{1}{\ell\left(a_{t}\right)} \sum_{i=1}^{n} t_{i} \bar{Q}_{i}^{\mu}+\gamma Q^{\mu}\left(s_{t+1}, \mu\left(s_{t+1}\right)\right)\right] \quad\left(\bar{Q}_{i}^{\mu}:=\frac{1}{t_{i}} f_{r}\left(s_{i}^{\prime}, t_{i}\right)\right) \\
& =\mathbb{E}_{s_{t+1} \sim \mathcal{D}}\left[\frac{1}{\ell\left(a_{t}\right)} \sum_{i=1}^{n}\left(b_{i}+\Delta t_{i}\right) \bar{Q}_{i}^{\mu}+\gamma Q^{\mu}\left(s_{t+1}, \mu\left(s_{t+1}\right)\right)\right] \\
b_{i} \gg \Delta t_{i} & \mathbb{E}_{s_{t+1} \sim \mathcal{D}}\left[\sum_{i=1}^{n}\left(\frac{b_{i}}{\ell\left(a_{t}\right)}\right) \bar{Q}_{i}^{\mu}+\gamma Q^{\mu}\left(s_{t+1}, \mu\left(s_{t+1}\right)\right)\right],
\end{aligned}
$$

where $\bar{Q}_{i}^{\mu}$ is called the truncated value function and it is essentially the average of rewards collected within phase $i$. It should be noted that since we consider the multi-agent setting, the state $s_{i}^{\prime}$ is composed of observations from different intersection. The advantages of the use of the truncated value function are twofold. Incorporating the truncated value function to estimate the average reward enables us to reduce the estimation variance, which improves the sample complexity of the underlying MARL approach. The other advantage is that the truncated value function can utilize batch augmentation to gather more data as shown in Figure 3. For each simulation step, we can collect the corresponding state, action, and average reward as a training pair, which is not limited to the first phase. To implement the method, it is not necessary to train $n-1$ networks for the truncated value functions; instead, we found that the learned model would be more generalized if we train only one model which takes state $s$, action $a$, and a phase code $c$ as inputs. The phase code $c$ indicates which phase the model is referring to.

To sum up, the proposed batch augmentation is able to apply to intersections with multiple phases. Specifically, we utilize the first batch augmentation method to enhance the replay memory $\mathcal{D}$ to obtain $\mathcal{D}^{\prime}$ and the expected value in Eq. 19 can be estimated with respect to $\mathcal{D}^{\prime}$ :

$$
Q^{\mu}\left(s_{t}, a_{t}\right) \approx \mathbb{E}_{s_{t+1} \sim \mathcal{D}^{\prime}}\left[\sum_{i=1}^{n}\left(\frac{b_{i}}{\ell\left(a_{t}\right)}\right) \bar{Q}_{i}^{\mu}+\gamma Q^{\mu}\left(s_{t+1}, \mu\left(s_{t+1}\right)\right)\right],
$$

where the truncated value function $\bar{Q}_{i}^{\mu}$ can be learned by adopting the second batch augmentation method to acquire more accurate estimates.

### 3.2.3 off-policy learning from batch data via surrogate reward clipping

Off-policy RL approaches claim to be capable of updating the agent policy $\mu$ with another exploration policy $\beta$ since the expected value of the value function is independent of the agent policy. Although the approaches seem to be promising to the batch RL setting, directly employing off-policy RL approaches to learn from data gathered with some unknown policy does not obtain decent performance as expected.

Fujimoto et al. [2018] claims that previous off-policy approaches are not truly off-policy due to the extrapolation error, a phenomenon in which unseen state-action pairs are erroneously estimated to have unrealistic values. When the state-action pairs are collected from a policy that is much different from the agent policy, the mismatch in the distribution of data makes the empirical estimate of the expected value inaccurate and harmful to the update of the agent policy.

To prevent the neural network estimator from estimating via extrapolation, we proposed Surrogate Reward Clipping (SRC) to constrain the learning of the value function. We observe that off-policy RL approaches are able to learn from the batch data from the beginning of the training iterations, which suggests that off-policy approaches are still able to capture knowledge about the tasks to some extent. As the learning proceeds, off-policy approaches may become unstable and the performance can even degrade, which is aligned with the observation of Fujimoto et al. [2018]. We approach this phenomenon from the perspective of overfitting. In typical RL settings, an RL agent is able to update its belief to the world by collecting interactions with the environment. On the other hand, in the batch RL setting, gathering new state-action pairs is not allowed and overfitting may occur when an RL agent keeps optimizing its objective, the reward function. Based on the observation, we develop SRC for cooperative multi-agent scenarios, which leverages reward shaping to regularize RL optimization without the need to carefully tune the weight.

In this method, we consider the reward function that can be used to evaluate any types of traffic networks, which is common in the domain of traffic signal control such as waiting time, queue length, throughput, etc. Concretely, to estimate the performance of a method that attempts to alleviate traffic congestion, average waiting time at the traffic network can be a viable option no matter what the network size is, which suggests that average negative waiting time is a proper reward function for our method.

Since a traffic network is a decomposable structure that consists of multiple smaller networks, the use of the average negative waiting time can as well be applied to the networks at the lower level of the hierarchy. Although there are a number of possibilities of such hierarchies, to apply SRC, we may consider a two-level hierarchy where each intersection represents a sub-network in the lower level. The reward function for intersection $i$ at time $t$ is denoted as $r_{i, t}$ and the one for the whole network $r_{g, t}$. It should be noted that directly optimizing $r_{i, t}$ for each intersection will not lead to optimal policies.

The motivation behind SRC is to regularize the learning of the value function with $r_{i}$ and a weight $\alpha$,

$$
R_{i}^{\prime}=\sum_{t=0}^{T} \gamma^{t}\left(\alpha r_{g, t}+(1-\alpha) r_{i, t}\right),
$$

where $0<\alpha<1$. However, it may be tricky and inefficient to determine the optimal value of $\alpha$. Overly small $\alpha$ results in agents ignoring the importance of cooperation and too large $\alpha$ makes the additional term useless. In addition, the optimal value of $\alpha$ may alter according to different traffic networks and such value is hard to be directly obtained. Therefore, we propose to clip $r_{i, t}$
with an upper bound so that the system will tend to improve all the agents,

$$
R_{i}^{\prime \prime}=\sum_{t=0}^{T} \gamma^{t}\left(\alpha r_{g, t}+(1-\alpha) \min \left(r_{i, t}, c_{i}\right)\right) .
$$

Another advantage of SRC is that it is easier to determine the value of $c_{i}$ than the weight $\alpha$ because the physical meaning of $c_{i}$ is clear - it filters out a proportion of the surrogate rewards $r_{i, t}$ so that the new reward function $R_{i}^{\prime \prime}$ is less sensitive to the extreme values of the surrogate rewards. Consequently, we may directly set the value of $c_{i}$ according to statistics such as the second or the third quartile.

Given Eq. 22, we may rewrite the value function:

$$
\begin{aligned}
Q^{\mu} & =\mathbb{E}_{\rho^{\mu}}\left[R_{i}^{\prime \prime}\right] \\
& =\mathbb{E}_{s_{t} \sim \rho^{\mu}}\left[\sum_{i=0}^{T} \gamma^{t}\left(\alpha r_{g}\left(s_{t}, \mu\left(s_{t}\right)\right)+(1-\alpha) \min \left(r_{i}\left(s_{t}, \mu\left(s_{t}\right)\right), c_{i}\right)\right)\right] \\
& =\mathbb{E}_{s_{t} \sim \rho^{\mu}}\left[\sum_{i=0}^{T} \gamma^{t} \alpha r_{g}\left(s_{t}, \mu\left(s_{t}\right)\right)\right]+\mathbb{E}_{s_{t} \sim \rho^{\mu}}\left[\sum_{i=0}^{T} \gamma^{t}(1-\alpha) \min \left(r_{i}\left(s_{t}, \mu\left(s_{t}\right)\right), c_{i}\right)\right] \\
& =\alpha \mathbb{E}_{s_{t} \sim \rho^{\mu}}\left[\sum_{i=0}^{T} \gamma^{t} r_{g}\left(s_{t}, \mu\left(s_{t}\right)\right)\right]+(1-\alpha) \mathbb{E}_{s_{t} \sim \rho^{\mu}}\left[\sum_{i=0}^{T} \gamma^{t} \min \left(r_{i}\left(s_{t}, \mu\left(s_{t}\right)\right), c_{i}\right)\right] \\
& =\alpha(Q_{g}^{\mu}+\frac{(1-\alpha)}{\alpha} \underbrace{Q_{i}^{\mu}}_{\text {regularization term }}),
\end{aligned}
$$

where $Q_{g}^{\mu}:=\mathbb{E}_{s_{t} \sim \rho^{\mu}}\left[\sum_{i=0}^{T} \gamma^{t} r_{g}\left(s_{t}, \mu\left(s_{t}\right)\right)\right]$ and

$$
Q_{i}^{\mu}:=\mathbb{E}_{s_{t} \sim \rho^{\mu}}\left[\sum_{i=0}^{T} \gamma^{t} \min \left(r_{i}\left(s_{t}, \mu\left(s_{t}\right)\right), c_{i}\right)\right] \leq c_{i} \frac{1-\gamma^{T+1}}{1-\gamma} .
$$

We may interpret the result from the perspective of regularization. The value function $Q_{i}^{\mu}$ is an upper bounded regularization term with weight $\frac{1-\alpha}{\alpha}$. The regularization term prevents the policy from overfitting to the given batch dataset and obtains much better results in our experiments. Although it is possible to fine tune the weight $\frac{1-\alpha}{\alpha}$ when a simulator is accessible, it should be noted that it is a batch MARL setting and accessibility to a simulator is prohibited. Therefore, we are not able to evaluate the performance for multiple times to choose the best set of parameters. Instead of relying on parameter search, the proposed upper-bounded regularization empirically show a stable learning curve without additional tuning of parameters.

## 4 Experiments

In this section, we will present the experiment results of the proposed framework. To validate the effectiveness of each proposed component, the experiments are arranged into two parts, evolution strategies and ablation studies for MARL components. In the ES experiments, since the proposed method is capable of optimizing both cycle length and phase length, we will present the learning curve of the ES method as well as visualize the relationship among learning performance, phase length, and cycle length. For the proposed MARL components, the experiment is an ablation study that reveals how each element improve the learning of MADDPG from batch data in terms of waiting time.

![](https://cdn.mathpix.com/cropped/dd3b9c5b-3f87-4b5b-8a52-989ee20cd95e-15.jpg?height=701&width=1432&top_left_y=254&top_left_x=318)
Figure 4: Learning curve of the proposed Evolution Strategies. The lower waiting time the better.

In our experiments, we consider a traffic network in a metropolitan area suffering from traffic congestion. The network consists of five intersections and the numbers of phases are $\left(n_{1}, n_{2}, n_{3}, n_{4}, n_{5}\right)=(5,3,2,2,2)$. The time interval we consider in our experiments is between five-thirty and six o'clock in the afternoon when traffic congestion is the most serious due to the afternoon rush hour. To optimize the fixed-time traffic control plan and to collect state-action pairs for the next MARL training, we adopt VISSIM [Fellendorf and Vortisch, 2010] as our traffic flow simulator.

### 4.1 Evolution Strategies

To improve learning efficiency and reduce variance, we utilize antithetic sampling [Geweke, 1988] that samples pairs of perturbations $\epsilon$ and $-\epsilon$. Due to the length constraint of each phase, the corresponding counterpart of the perturbation may not necessarily exist. For example, if the current phase length is 12 seconds and the sampled perturbation $\epsilon=4$, we are unable to directly apply $-\epsilon$ to derive a new phase since phase length is lower bounded by 10 seconds. For such a case, we will use 16 and 10 seconds as the new phase length. We sample 10 pairs from the above perturbation to form a new generation.

The scale of fitness function also requires careful handling. As shown in Eq. 12, the gradient term $\alpha \frac{1}{n \sigma} \sum_{i=1}^{n} F_{i} \epsilon_{i}$ is directly related to the scale of $F_{i}$ but it may be different from that of $\theta$. Although it is possible to adjust the scale via choosing a proper learning rate $\alpha$, the process may be tricky and time-consuming. To resolve the scale mismatch, we found that the fitness shaping that applies a rank transformation [Wierstra et al., 2014] to the fitness function before each parameter update is particularly useful.

We set the initialization of the parameters $\theta$ to be the currently used fixed-time traffic signal control plan so that the difference can be easily observed. Since we directly adopt phase length as the parameters $\theta$, the optimization process is sample-efficient as shown in Figure 4. The ES method reduces the average waiting time by around 25\% in 30 generations, which is equivalent to merely 600 queries the fitness function.

The distributions of cycle length and each phase length is visualized in Figure 5 and Figure 6. At the beginning of learning, the ES method discovers that the cycle length is too long and the proposed perturbation enables it to explore for more suitable length for the traffic network. In addition to cycle length, the ratio of each phase is of importance to improve traffic flows.

![](https://cdn.mathpix.com/cropped/dd3b9c5b-3f87-4b5b-8a52-989ee20cd95e-16.jpg?height=699&width=1435&top_left_y=256&top_left_x=315)
Figure 5: Learning curve with respect to cycle length.

We observe from the distribution plots in Figure 6 that enlarging phase ratio of phase 2 and phase 3 reduces average waiting time effectively, which is aligned with the fact that the second and the third phases allow huge traffic flow to pass through. Although the ES method has no background knowledge regarding the traffic structure and the phase information, it is still able to find a proper distribution for each phase length as well as cycle length, through the process of pursuing lower waiting time.

### 4.2 An Ablation Study for Multi-Agent Reinforcement Learning Components

In Figure 7, we show a throughout ablation study of each proposed component. We use MADDPG as the underlying off-policy MARL method and the learning curve shows that the baseline is unable to learn an adaptive system superior to its initialization. As discussed above, since the system is decentralized at execution, the decision making can easily collapse when the action space is not well constrained.

The ablation study shows that the influence of batch augmentation and SRC is clearly different. We may first compare the methods with and without batch augmentation. The methods with batch augmentation such as the green and the brown line, are able to derive shorter waiting time compared with their counterpart. Since the use of batch augmentation provides more traffic consequences regarding the traffic network, those incorporating batch augmentation are able to better optimize the given objective. On the other hand, SRC improves MARL from the perspective of preventing overfitting. Even though methods with batch augmentation can achieve lower waiting time, the curves soon become upward-sloping and obtain worse performance. As in Section 3.2.3, we approach the problem from the aspect of reward overfitting since in the batch setting, interacting with an environment is not allowed and the belief learned from the given batch data cannot be corrected. Therefore, the methods with SRC, the red and the brown curves, are regularized with the surrogate reward acquired from local networks, which shows stability toward reducing waiting time without going off the rails.

Lastly, the method equipped with the three proposed components is able to decrease waiting time by 15\% without suffering from instability during training even in the batch setting. It should be noted that the waiting time is initialized by the result of the ES method. Therefore, compared with the currently used traffic control plan, the whole framework reduces waiting time

![](https://cdn.mathpix.com/cropped/dd3b9c5b-3f87-4b5b-8a52-989ee20cd95e-17.jpg?height=705&width=1441&top_left_y=253&top_left_x=310)
Figure 6: The distributions of the phase ratio and the corresponding waiting time for the first four phases at intersection 1 observed during learning. The lower waiting time the better.

by 35\% with merely 600 queries to a simulator.

## 5 Conclusion

In this work, we have proposed a sample-efficient framework for traffic signal control optimization. Specifically, our goal is to provide a solution that is able to provide a fixed-time control plan to handle situations where surveillance cameras are down, to learn a cooperative control system without communication between controllers at each intersection, and to achieve the abovementioned goals with as few samples as possible.

The framework is composed of two parts, an evolution strategies method, and a multiagent reinforcement learning method. In the evolution strategies method, we have proposed a perturbation approaches sufficing the constraint that the cycle length should remain the same for all intersection. Besides, the proposed perturbation handles variance inconsistency for each phase within an intersection and attain better stability. The evolution strategies method optimizes the phase length and the cycle length to obtain a fixed-time traffic control plan that achieves 25\% improvement compared with the currently used fixed-time traffic control plan in terms of waiting time.

For the multi-agent reinforcement learning, we address several empirical problems, the instability under the multi-agent scenario that communication is prohibited, the reward overfitting in the batch reinforcement learning setting, and the sample inefficiency due to the time-consuming action space. We have proposed three components, bounded action, surrogate reward clipping, and batch augmentation, respectively, to handle the above-mentioned problems. The off-policy multi-agent algorithm can improve a fixed-time traffic plan and learn from batch data without additional interactions with a simulator or the real world. The method is not only sample-efficient since no interactions with an environment are required but also data-efficient from the perspective of the number of the batch data. We have shown in the experiment section with a thorough ablation study regarding the effectiveness of each proposed components and the method equipped with all the components are capable of further improving the result of the evolution strategies by 15\%, drawing 36\% improvement in total compared with the currently used fixed-time traffic plan.

![](https://cdn.mathpix.com/cropped/dd3b9c5b-3f87-4b5b-8a52-989ee20cd95e-18.jpg?height=779&width=1430&top_left_y=249&top_left_x=320)
Figure 7: Learning curves of the effectiveness of each proposed component. For conciseness, we omit the MADDPG in the legend for the other five curves. The lower waiting time the better.

## Bibliography

Noe Casas. Deep deterministic policy gradient for urban traffic light control. arXiv preprint arXiv:1703.09035, 2017.

Martin Fellendorf and Peter Vortisch. Microscopic traffic flow simulator vissim. In Fundamentals of traffic simulation, pages 63-93. Springer, 2010.

Jakob N Foerster, Gregory Farquhar, Triantafyllos Afouras, Nantas Nardelli, and Shimon Whiteson. Counterfactual multi-agent policy gradients. In Thirty-second AAAI conference on artificial intelligence, 2018.

Scott Fujimoto, David Meger, and Doina Precup. Off-policy deep reinforcement learning without exploration. arXiv preprint arXiv:1812.02900, 2018.

John Geweke. Antithetic acceleration of monte carlo integration in bayesian inference. Journal of Econometrics, 38(1-2):73-89, 1988.

Tobias Glasmachers, Tom Schaul, and Jürgen Schmidhuber. A natural evolution strategy for multi-objective optimization. In International Conference on Parallel Problem Solving from Nature, pages 627-636. Springer, 2010a.

Tobias Glasmachers, Tom Schaul, Sun Yi, Daan Wierstra, and Jürgen Schmidhuber. Exponential natural evolution strategies. In Proceedings of the 12th annual conference on Genetic and evolutionary computation, pages 393-400, 2010b.

Max Jaderberg, Karen Simonyan, Andrew Zisserman, et al. Spatial transformer networks. In Advances in neural information processing systems, pages 2017-2025, 2015.

Andrej Karpathy, George Toderici, Sanketh Shetty, Thomas Leung, Rahul Sukthankar, and Li Fei-Fei. Large-scale video classification with convolutional neural networks. In Proceedings of the IEEE conference on Computer Vision and Pattern Recognition, pages 1725-1732, 2014.

Yoon Kim. Convolutional neural networks for sentence classification. arXiv preprint arXiv:1408.5882, 2014.

Alex Krizhevsky, Ilya Sutskever, and Geoffrey E Hinton. Imagenet classification with deep convolutional neural networks. In Advances in neural information processing systems, pages 1097-1105, 2012.

Sascha Lange, Thomas Gabel, and Martin Riedmiller. Batch reinforcement learning. In Reinforcement learning, pages 45-73. Springer, 2012.

Xiaoyuan Liang, Xunsheng Du, Guiling Wang, and Zhu Han. Deep reinforcement learning for traffic light control in vehicular networks. arXiv preprint arXiv:1803.11115, 2018.

Michael L Littman. Markov games as a framework for multi-agent reinforcement learning. In Machine learning proceedings 1994, pages 157-163. Elsevier, 1994.

Ryan Lowe, Yi I Wu, Aviv Tamar, Jean Harb, OpenAI Pieter Abbeel, and Igor Mordatch. Multi-agent actor-critic for mixed cooperative-competitive environments. In Advances in neural information processing systems, pages 6379-6390, 2017.

Ingo Rechenberg. Evolutionsstrategie: Optimierung technischer systeme nach prinzipien der biologischen evolution. frommann-holzbog, stuttgart, 1973. Step-Size Adaptation Based on Non-Local Use of Selection Information. In Parallel Problem Solving from Nature (PPSN3), 1994.

Tim Salimans, Jonathan Ho, Xi Chen, Szymon Sidor, and Ilya Sutskever. Evolution strategies as a scalable alternative to reinforcement learning. arXiv preprint arXiv:1703.03864, 2017.

Stefan Schaal. Is imitation learning the route to humanoid robots? Trends in Cognitive Sciences, 3(6):233-242, 1999.

Tom Schaul, Tobias Glasmachers, and Jürgen Schmidhuber. High dimensions and heavy tails for natural evolution strategies. In Proceedings of the 13th annual conference on Genetic and evolutionary computation, pages 845-852, 2011.

John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan, and Pieter Abbeel. Highdimensional continuous control using generalized advantage estimation. arXiv preprint arXiv:1506.02438, 2015.

David Silver, Guy Lever, Nicolas Heess, Thomas Degris, Daan Wierstra, and Martin Riedmiller. Deterministic policy gradient algorithms. 2014.

David Silver, Julian Schrittwieser, Karen Simonyan, Ioannis Antonoglou, Aja Huang, Arthur Guez, Thomas Hubert, Lucas Baker, Matthew Lai, Adrian Bolton, et al. Mastering the game of go without human knowledge. Nature, 550(7676):354-359, 2017.

Richard S Sutton and Andrew G Barto. Introduction to Reinforcement Learning, volume 135. MIT press, 1998.

Richard S Sutton and Andrew G Barto. Reinforcement Learning: An Introduction. MIT press, 2018.

Hua Wei, Guanjie Zheng, Vikash Gayah, and Zhenhui Li. A survey on traffic signal control methods. arXiv preprint arXiv:1904.08117, 2019.

Daan Wierstra, Tom Schaul, Tobias Glasmachers, Yi Sun, Jan Peters, and Jürgen Schmidhuber. Natural evolution strategies. The Journal of Machine Learning Research, 15(1):949-980, 2014.

Ronald J Williams. Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine learning, 8(3-4):229-256, 1992.


[^0]:    ${ }^{1}$ For conciseness, RL is used to indicate both RL and MARL in the following content.

