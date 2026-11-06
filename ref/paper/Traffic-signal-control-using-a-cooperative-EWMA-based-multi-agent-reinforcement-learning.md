# Traffic signal control using a cooperative EWMA-based multi-agent reinforcement learning 

Zhimin Qiao ${ }^{\mathbf{1}}$ ® • Liangjun Ke ${ }^{\mathbf{1}}$ • Xiaoqiang Wang ${ }^{\mathbf{1}}$

Accepted: 14 April 2022 / Published online: 11 June 2022
© The Author(s), under exclusive licence to Springer Science+Business Media, LLC, part of Springer Nature 2022


#### Abstract

In contemporary urban, traffic signal control is still enormously difficult. Multi-agent reinforcement learning (MARL) is a promising ways to solve this problem. However, most MARL algorithms can not effectively transfer learning strategies when the agents increase or decrease. This paper proposes a new MARL algorithm called cooperative dynamic delay updating twin delayed deep deterministic policy gradient based on the exponentially weighted moving average (CoTD3-EWMA) to solve the problem. By introducing mean-field theory, the algorithm implicitly models the interaction between agents and environment. It reduces the dimension of action space and improves the scalability of the algorithm. In addition, we propose a dynamic delay updating method based on the exponentially weighted moving average (EWMA), which improves the $Q$ value overestimation problem of the traditional TD3 algorithm. Moreover, a joint reward allocation mechanism and state sharing mechanism are proposed to improve the global strategy learning ability and robustness of the agent. The simulation results show that the performance of the new algorithm is better than the current state-of-the-art algorithms, which effectively reduces the delay time of vehicles and improves the traffic efficiency of the traffic network.


Keywords Mean-field • Traffic signal control • TD3 • Multi-agent reinforcement learning

## 1 Introduction

At present, traffic congestion in an urban is becoming increasingly prominent. It seems easy to alleviate congestion by building new roads or widening existing roads. However, such thinking is a bit impractical since the urban land resources are limited.Traffic signal control (TSC) is an essential ways to solve the problem [1]. By adjusting the traffic signal timing and phase sequence, TSC is helpful to reduce the delay time and parking times of vehicles at the intersections to maximize the road's utilization [2].

The traditional TSC methods mainly adopts centralized control, which can be roughly divided into two categories:

[^0]the fixed TSC [3] and the adaptive TSC [4]. The fixed TSC method [3] can't adjust the signal timing in realtime according to the change of traffic flow, so it is easy to cause congestion during rush hour. The adaptive TSC [4, 5] method, which is based on intelligent optimization algorithms (such as IM-FWA [6], CLPSO [7], HPGA [8], FWA-EI [9]), solves the dynamic optimization problem of coordinated timing of single intersections and multiple intersections of a single arterial road. When the adaptive method is applied to a traffic network with ring structure, the control efficiency will be significantly reduced due to phase conflicts. Reinforcement learning (RL) [10], as a learning paradigm stemmed from the nature of animal learning, is very suitable to deal with problems such as learning with feedback or sequential decision-making. It has been applied to deal with sequential decision-making problems, such as TSC [11, 12]. It implicitly models the complex TSC system by learning the relationship between signal control actions and traffic flow changing [13-16]. The most classic $Q$ learning method [17] uses the state-action value function $Q_{\pi}(s, a)$ to evaluate the cumulative reward expectation after a control action $a$ is executed according to a certain strategy $\pi$ under traffic state $s$, that is, to measure the quality of action $a$ in traffic state $s$ through the $Q$-value. In recent
years, many scholars propose to use deep neural network as function approximators to calculate the value function and combine the deep learning with reinforcement learning to produce the deep reinforcement learning [18]. The commonly used deep reinforcement learning algorithms include DQN [19], A2C [20, 21], DDPG [22] and TD3 [23].

For TSC, a common method is centralized control. Dozens of intersections are regarded as a single central agent [24, 25], which centrally controls the signal switching of each intersection. However, this method has several obvious disadvantages: 1) The central agent needs to collect all the traffic flow data and state information of the intersections [22], so it is difficult to meet the real-time requirements of TSC. 2) The robustness is poor. Once the central agent fails, dozens of intersections will be paralyzed, resulting in congestion of the whole traffic network. 3) The scalability is weak. It is necessary to re-evaluate the relevant action of each intersection after adding a new intersection.

An alternative way for TSC is MARL, which regards every intersection as an independent agent. In this method, the interactions between each agent and the environment will affect the decision-making and response of other agents [26]. Therefore, how to achieve the coordinated management of multiple agents and maximize the global traffic efficiency is a huge challenge for MARL. In addition, most of the current MARL methods can only solve the TSC problem with a small-scale traffic network [27, 28]. In [29], a model-based RL is applied to a single intersection, other intersections can use the same method, and finally achieve the multi-agent signal control. However, the amount of calculation of this method increases exponentially with the increase of the number of states, so it is difficult to apply in practice. In [30], a general framework is designed to achieve coordinated control by sharing data information between adjacent intersections. Simulation results show that the average delay time is greatly improved compared with independent multi-agent signal control. In [31], a single intersection shares the state information of adjacent intersections and considers the traffic flow data of the upstream and downstream of the intersections, which greatly reduces the traffic jam in the case of large traffic flow. In [32], the interaction among agents is modeled based on meanfield theory, which reduces the dimension of action space and computational complexity, and improves the real-time performance of the TSC while reducing the delay time. However, none of the above three methods can effectively solve the problem of overestimation, which may lead to TSC not converging to the optimal joint strategy.

In this paper, we propose a decentralized and scalable MARL method called cooperative dynamic delay updating twin delayed deep deterministic policy gradients based on the exponentially weighted moving average (CoTD3-EWMA) for TSC. It adopts a dynamic delay updating method based on EWMA [33] to improve the $Q$ value overestimation problem in traditional TD3 [34]. In order to consider the effect of population cooperation in multi-agent learning problems, including the influence of current agents and their roles they play in the population, it introduces a mean-field theory [35], which has been studied in [36]. It approximates the complex interaction among many agents to the simple interaction between a single agent and the mean-field virtual agent of other agents, which effectively reduces the action space dimension and computational complexity. In addition, we propose a local state sharing mechanism and a joint reward allocation mechanism according to the priority of the intersection to ensure that the learning process is more comprehensive and stable, and can quickly converge to the optimal joint strategy. Meantime, we use SUMO as the simulation platform to compare the proposed algorithm with several state-of-the-art MARL algorithms. The experimental results show that the performance of our algorithm is promising.

The rest of the paper is organized as follows. Section 2 introduces the basic knowledge of single agent RL and MARL. Section 3 introduces the proposed CoTD3-EWMA algorithm, which is used to solve TSC problems. Section 4 describes how to apply the proposed algorithm to TSC. Section 5 presents the experimental study of the proposed algorithm by comparing with other several algorithms. Finally, the conclusion is given in Section 6.

## 2 Background

### 2.1 Single-Agent reinforcement learning

RL is a machine learning (ML) method that guides learning through reward and punishment.

RL focuses on how agents learn certain policies in the environment to maximize the long-term reward. RL model is abstracted as Markov Decision Process (MDP), which contains a tuple: $\langle S, A, R\rangle . S$ is state space. $A$ is action space. $R$ is reward value. In MDP, $v_{\pi}(s)$ is called state value function. It is the expected value of the probability of the reward obtained by the agent according to the strategy $\pi$ in state $s$. We define $v_{\pi}(s)$ as follows:

$$
v_{\pi}(s)=E_{\pi}\left[\sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1} \mid S_{t}=s\right], s \in \mathcal{S}
$$

where $\gamma$ is called discount factor, and its value range is [0,1]. $t$ can be any time.

Similarly, the state-action value function $Q_{\pi}(s, a)$ in MDP represents the expected reward of all possible decision
sequences after the agent executes action $a$ according to strategy $\pi$ in state $s$. We define $Q_{\pi}(s, a)$ as follows:

$$
Q_{\pi}(s, a)=E_{\pi}\left[\sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1} \mid S_{t}=s, A_{t}=a\right]
$$

When $Q_{\pi}(s, a)$ takes the maximum value, we define it as $Q_{\pi}^{*}(s, a)$.

In addition, if we use a neural network as a function approximator to calculate the state value function or action state value function, it is called deep RL. According to the functions of function approximators and different RL algorithms, it can be roughly divided into the following categories:

1) Q-learning and Deep Q Network (DQN): The Q-learning and DQN [37] learn the optimal strategy through the value function $Q_{\pi}(s, a)$ in the process of interaction with the environment. The definition of $Q_{\pi}(s, a)$ is as follows (based on the strategy $\pi$ ):

$$
Q_{\pi}(s, a)=E_{s^{\prime}}\left[r(s, a)+\gamma E_{a^{\prime} \pi}\left[Q_{\pi}\left(s^{\prime}, a^{\prime}\right)\right]\right]
$$

where $r(s, a)$ is an immediate reward. $\gamma$ is used to calculate the cumulative reward from the state $s^{\prime}$ to the end of the episode.

The DQN adds a dual neural network based on Q-Learning, and updates the neural network parameters by using loss function, as follows:

$$
\left\{\begin{array}{l}
y=r+\gamma \max _{a^{\prime}} \bar{Q}^{*}\left(s^{\prime}, a^{\prime}\right) \\
L(\boldsymbol{\theta})=E_{s, a, r, s^{\prime}}\left[\left(Q^{*}(s, a \mid \boldsymbol{\theta})-y\right)^{2}\right]
\end{array}\right.
$$

where $\bar{Q}$ is the target $Q$ value, and $\boldsymbol{\theta}$ is the parameter of the evaluation network. Every interval certain time steps, the Q target network will update its own parameters using latest $\boldsymbol{\theta}$. The purpose of this "freezing" network is to cut off the correlation of the data and stabilize the training procession.
2) Policy Gradient and Actor-Critic: The Policy Gradient is a policy-based algorithm, which maximizes the goal by adjusting the policy parameter $\boldsymbol{\theta}$ along the gradient direction of the objective function. The objective function is the expected value of the reward as follows:

$$
J(\boldsymbol{\theta})=E_{s p_{\pi}, a \pi_{\theta}}[R]
$$

Using the Q function mentioned above, the strategy parameters can be updated by a gradient descent method, as follows:

$$
\nabla J(\theta)=E_{s p_{\pi}, a \pi_{\theta}}\left[\nabla_{\theta} \log \pi_{\theta}(a \mid s) Q_{\pi}(s, a)\right]
$$

where $\pi_{\boldsymbol{\theta}}(a \mid s)$ is the probability of taking an action $a$ in state $s . p_{\pi}$ is the state distribution.

Because the strategy-based algorithm updates along the gradient direction, it often deviates from the expected reward, resulting in a high variance. We can mitigate this by adding a baseline as follows:

$$
\nabla J(\boldsymbol{\theta})=E_{s p_{\pi}, a \pi_{\boldsymbol{\theta}}}\left[\nabla_{\boldsymbol{\theta}}\left(Q_{\pi}(s, a)-b(s)\right) \log \pi_{\boldsymbol{\theta}}(a \mid s)\right]
$$

where $b(s)$ is the baseline function, when $b(s)=E_{a}\left(Q_{\pi}\right.$ $(s, a))=V(s)$, the variance will be minimum.

If the value-based algorithm (such as DQN) is combined with a policy gradient, and the method of temporal difference (TD) [38] is used to update, then the parameters of the algorithm will be changed from the episode update to the single-step update, which is called "critic", and the various actor-critic algorithms will be developed.

### 2.2 Multi-Agent reinforcement learning

MARL's model is a stochastic game framework based on MDP. It contains a tuple $\left\langle S, A_{1}, \cdots, A_{n}, R_{1}, \cdots, R_{n}, P\right\rangle$. Where $n$ is the number of agents. $A$ is the joint action space set of all agents, $A=A_{1} \times \cdots \times A_{n}$, $R_{i}$ is the reward function of each agent $i, R_{i}: S \times A \times S \rightarrow R . P$ is a state transition function, $P: S \times A \times S \rightarrow[0,1]$. We assume that the reward function is bounded.

In a multi-agent system, the state transition is a result of all agents' joint action, so the reward of each agent also depends on the joint strategy. The strategy $H$ is defined as the joint strategy $H_{i}: S \times A \rightarrow H$ of the agents. Accordingly, the reward of each agent is as follows:

$$
R_{i}^{H}=E\left[R_{t+1} \mid S_{t}=s, A_{t, i}=a, H\right]
$$

The Bellman equation is as follows:

$$
v_{i}^{H}(s)=E_{i}^{H}\left[R_{t+1}+\gamma V_{i}^{H}\left(S_{t+1}\right) \mid S_{t}=s\right]
$$

$$
\begin{gathered}
Q_{i}^{H}(s, a)=E_{i}^{H}\left[R_{t+1}+\gamma Q_{i}^{H}\left(S_{t+1}, A_{t+1}\right) \mid S_{t}\right. \\
\left.=s, A_{t}=a\right]
\end{gathered}
$$

According to the types of tasks, MARL can be divided into the fully cooperation, fully competition and mixed task.

1) Fully cooperation: In the fully cooperative MARL, the agents have the same reward function and the learning objectives are described as follows:

$$
\begin{aligned}
Q_{t+1}\left(s_{t}, a_{t}\right)=Q_{t}\left(s_{t}, a_{t}\right)+\alpha[ & r_{t+1}+\gamma \max Q_{t+1}\left(s_{t+1}, a^{\prime}\right) \\
& \left.-Q_{t}\left(s_{t}, a_{t}\right)\right]
\end{aligned}
$$

Each agent $k$ will adopts a greedy strategy to maximize the reward, which is described as follows:

$$
h_{i}(x)=\arg \max _{a_{i}} \max _{a_{i} \cdots a_{n}} Q^{*}(s, a)
$$

2) Fully competition: Assuming that there are two agents in the MARL, in the worst case, the reward of one agent is maximized and the other agent always tries to minimize
its reward, which is called the minimax principle. The calculation method of agent 1 is as follows:

$$
h_{1, t}\left(s_{t}, \cdot\right)=\arg m_{1}\left(Q_{t}, x_{t}\right)
$$

$$
\begin{aligned}
Q_{t+1}\left(s_{t}, a_{1, t}, a_{2, t}\right)= & Q_{t}\left(s_{t}, a_{1, t}, a_{2, t}\right) \\
& +\alpha\left[r_{k+1}+\gamma m_{1}\left(Q_{t}, \quad a_{t+1}\right)\right. \\
& \left.-Q_{t}\left(s_{t}, a_{1, t}, a_{2, t}\right)\right]
\end{aligned}
$$

where $m_{1}$ is the minimax reward of agent 1 .

$$
m_{1}(Q, s)=\max _{\left.h_{1(s, .,}\right)} \min _{a_{2}} \sum_{a_{1}} h_{1}\left(x, a_{1}\right) Q\left(s, a_{1}, a_{2}\right)
$$

where the random strategy of agent 1 in the state s is represented by $h_{1(s, \cdot)}$ and • are action parameters.
3) Mixed task: In the mixed task MARL, the reward function of an agent is unconstrained, which is most suitable for a selfish agent. When the strategies obtained by different agents are not unique, the problem of balanced selection will appear. A common method is Nash Q-learning. Besides, there are related balanced Q-learning (CE-Q) [39] or asymmetric Q-learning [40], which use related or stackelberg equilibrium, respectively. Table 1 briefly compares and summarizes the related algorithms.

Where $o$ represents the actions taken by the relevant agents in the game.

Note that, for MARL, nash equilibrium is a very important concept. It is a fixed point reached by multiple agents after playing games with each other. For any agent, it can not get a higher cumulative reward by adopting other strategies, which can be expressed as follows:

$$
V_{\pi^{i, *}, \pi^{-i, k}}^{i} \geq V_{\pi^{i}, \pi^{-i, *}}^{i}, \forall i \in \text { agents }
$$

where $\pi^{i}$ represents the Nash equilibrium strategy of agent $i$.

## 3 Description of the proposed method

### 3.1 Independent EWMA-based TD3 method

Many MARL methods are based on TD3 [34], which is widely used as a classical algorithm in the field of continuous action control. TD3 is an improved version of DDPG, only partially solves the overestimation problem of DDPG. Inspired by IQL [41], and further reduce the impact of value overestimation on strategy estimation in TD3 and speed up the efficiency of model learning, we propose an improved TD3 with a dynamic delayed strategy updating.

For each agent $k$, the actor network $C_{k, \boldsymbol{\phi}}$ outputs the current action $a$ according to the current state $s$, and the actor target network $\tilde{C}_{k, \boldsymbol{\phi}^{\prime}}$ outputs the target action $\tilde{a}$ according to the next state $s^{\prime}$. The critic network $Q_{k, \boldsymbol{\theta}_{i}}$ calculates the $Q_{k, \boldsymbol{\theta}_{i}}(s, a)$ in the case of state $s$ and action $a$. The critic target network $\tilde{Q}_{k, \boldsymbol{\theta}_{i}^{\prime}}$ calculates the target $\tilde{Q}_{k, \theta_{i}^{\prime}}\left(s^{\prime}, \tilde{a}\right)$ in the case of next state $s^{\prime}$ and target action $\tilde{a} . \boldsymbol{\phi}$ and $\boldsymbol{\theta}_{i}$ are the parameters of the actor network $C_{k}$ and the critic network $Q_{k}$, respectively. $\boldsymbol{\phi}^{\prime}$ and $\boldsymbol{\theta}_{\boldsymbol{i}}^{\prime}$ are the parameters of the actor target network $\tilde{C}_{k}$ and critic target network $\tilde{Q}_{k}$, respectively, $i=1,2$. When the critic network updates parameters, the smaller $\tilde{Q}_{k}$ value of the two critic target networks is selected as the target value $y_{k}$, as follows:

$$
\left\{\begin{array}{l}
L\left(\boldsymbol{\theta}_{i}\right)=M^{-1} \sum\left(y_{k}-Q_{k, \boldsymbol{\theta}_{i}}(s, a)\right)^{2} \\
y_{k}=r_{k}+\gamma \min _{i=1,2} \tilde{Q}_{k, \boldsymbol{\theta}_{i}^{\prime}}\left(s^{\prime}, \tilde{a}\right) \\
\tilde{a}=\tilde{C}_{k, \boldsymbol{\phi}^{\prime}}\left(s^{\prime}\right)+\varepsilon^{\prime}
\end{array}\right.
$$

where $M$ is the number of samples, $\varepsilon^{\prime}$ is the added random noise, which obeys the truncated Gaussian distribution $\operatorname{clip}(N(0, \sigma),-c, c), c>0 . y_{k}$ is called target velue. The parameters of the six networks are updated as follows:

$$
\left\{\begin{array}{l}
\nabla_{\boldsymbol{\phi}} J(\boldsymbol{\phi})=\left.M^{-1} \sum \nabla_{a} Q_{k, \boldsymbol{\theta}_{i}}(s, a)\right|_{a=C_{k, \boldsymbol{\phi}}(s)} \nabla_{\boldsymbol{\phi}} C_{k, \boldsymbol{\phi}}(s) \\
\boldsymbol{\theta}_{i}^{\prime} \leftarrow \tau \boldsymbol{\theta}_{i}+(1-\tau) \boldsymbol{\theta}_{i}^{\prime} \\
\boldsymbol{\phi}^{\prime} \leftarrow \tau \boldsymbol{\phi}+(1-\tau) \boldsymbol{\phi}^{\prime}
\end{array}\right.
$$

where $\tau \leq 1$.
In TD3, due to the time difference updating mechanism, the estimation of the value function is based on the estimation of the subsequent states, and the Bellman equation determines that the TD errors will accumulate gradually, resulting in overestimation and suboptimal strategy updating. It can be seen from (19) that $Q_{\boldsymbol{\theta}}\left(s_{t}, a_{t}\right)$ is the expected estimation of cumulative attenuation sum of reward value

Table 1 Comparison of MARL algorithm based on game theory
| Algorithm | Value function update | Action selection |
| :--- | :--- | :--- |
| Asymmetric Q | $Q(s, a, o) \leftarrow(1-\alpha) Q(s, a, o)+\alpha\left[r+\gamma V\left(s^{\prime}\right)\right]$ | Stackelberg equilibrium selection action based on the current game |
| FM Q | $V\left(s^{\prime}\right)=\max _{\pi} \min _{o} \sum a Q\left(s^{\prime}, a, o\right) \pi\left(s^{\prime}, a^{\prime}\right)$ | Select actions based on the current learned strategy $\pi$ |
| Nash Q | $Q(s, a) \leftarrow(1-\alpha) Q(s, a)+\alpha\left[r_{i}+\gamma \operatorname{Nash} Q_{i}\left(s^{\prime}\right)\right]$ | Nash equilibrium action selection based on the current game |
| CE-Q | $Q(s, a) \leftarrow(1-\alpha) Q(s, a)+\alpha\left[r_{i}+\gamma C E Q_{i}\left(s^{\prime}\right)\right]$ | Relative equilibrium selection action based on the current game |


minus TD error, and its variance is proportional to the variance of reward value and TD error. If a larger discount factor is given, the variance will increase rapidly. Moreover, it can be seen from (18) that $\left.\nabla_{a} Q_{k, \boldsymbol{\theta}_{i}}(s, a)\right|_{a=C_{k, \boldsymbol{\phi}}(s)}$ affects the update direction and step size of the strategy gradient $\nabla_{\boldsymbol{\phi}} C_{k, \boldsymbol{\phi}}(s)$ of the actor network, which determines the quality of the strategy updating. When there is a suboptimal Q value function, the updating of the strategy function is also suboptimal, and the suboptimal strategy function will produce poor behavior according to the environmental information, which further worsens the estimation of the value function, and eventually leads to the cyclic deterioration of the Q value function and the strategy function.

$$
\begin{aligned}
& Q_{\boldsymbol{\theta}}\left(s_{t}, a_{t}\right) \\
= & r_{t}+\gamma E\left[Q_{\boldsymbol{\theta}}\left(s_{t+1}, a_{t+1}\right)\right]-\delta_{t}=r_{t} \\
& +\gamma E\left[r_{t+1}+\gamma E\left[Q_{\boldsymbol{\theta}}\left(s_{t+2}, a_{t+2}\right)-\delta_{t+1}\right]\right]-\delta_{t} \\
= & E_{s_{i} \sim p_{\pi}, a_{i} \sim \pi}\left[\sum_{i=t}^{T} \gamma^{i-t}\left(r_{i}-\delta_{i}\right)\right]
\end{aligned}
$$

In order to solve the overestimation of TD3, we improve the fixed step delay updating strategy of the algorithm, and propose a dynamic step delay updating method based on EWMA [33]. Compared with the traditional average value, EWMA does not need to save all the past values, and the amount of calculation is significantly reduced. The represention of EWMA is as follows:

$$
v_{t}=\beta v_{t-1}+(1-\beta) \rho_{t}
$$

where $\rho_{t}$ is the actual value of time $t$. The coefficient $\beta$ is the weighted rate of decline, and the smaller the value is, the faster the decline is. $v_{t}$ is the EWMA value at time $t$.

We use the difference between the EWMA value and the current value of $L\left(\boldsymbol{\theta}_{i}\right)$ to evaluate the update degree of critic. If the difference is large, then the Q value estimation is suboptimal. We set more steps for the actor to wait for a better Q value estimation. It should be noted that if the number of steps is too large, the optimal Q value estimation may be missed, resulting in the failure to update the actor network parameters in time.

According to $L\left(\boldsymbol{\theta}_{i}\right)$ in (17) and (20), the EWMA-Loss $\left(E_{L}\right)$ of the critic network is calculated as follows:

$$
\begin{aligned}
E_{L}= & \beta(M-1)^{-1} \sum\left(y_{k}-Q_{k, \theta_{i}}(s, a)\right)^{2} \\
& +(1-\beta) M^{-1} \sum\left(y_{k}-Q_{k, \theta_{i}}(s, a)\right)^{2}
\end{aligned}
$$

The updating degree of the critic network is evaluated as follows:

$$
f=\mathrm{e}^{M^{-1} \sum\left(y_{k}-Q_{k, \theta_{i}}(s, a)\right)^{2}-E_{L}}
$$

Then $f$ is compressed and mapped to the delay updating steps range (1,5): $\operatorname{clip}(f) \rightarrow(1,5)$. It is calculated as follows:

$$
\omega \mathrm{e}^{M^{-1} \sum\left(y_{k}-Q_{k, \theta_{i}}(s, a)\right)^{2}-E_{L}} \sim \operatorname{clip}(1,5)
$$

where $\omega$ is a linear coefficient, which is used to adjust the distribution of $f$ in the range (1,5).

### 3.2 Coopertative EWMA-based TD3 method

The dimension of joint action a will increase rapidly with the increase of the number of agents, so it becomes very difficult to calculate $Q_{k}(s, \mathbf{a})$ value directly. The general methods, such as joint action learner (JAL) [42] and frequency maximum Q-value (FMQ) [43], can only deal with small-scale multi-agent problems. In problems with a large number of agents, such as TSC, the agents interact with each other. Due to the limitation of real-time and computational complexity, the general equilibrium method is difficult to deal with this problem. The mean-field approximation [36] method is proposed by UCL scholars to solve the group problems. It uses a simplified modeling idea: for one agent, the combined effects of all other agents can be defined and measured by an "average". At this time, for one of the agents, the influence of all other agents is equivalent to the influence of a single agent. This modeling method can significantly reduce the dimension and computational complexity of joint action a, and enhance the scalability of multi-agent systems. Specifically, the joint action value function $Q_{k}(s, \mathbf{a})$ of agent $k$ is decomposed as follows:

$$
Q_{k}(s, \mathbf{a})=\frac{1}{N^{k}} \sum_{m \in \mathcal{N}(k)} Q_{k}\left(s, a_{k}, a_{m}\right)
$$

where $\mathcal{N}(k)$ is the index set of agents in the neighborhood of agent $k$, and $N_{k}=|\mathcal{N}(k)|$ is the size of agents in the neighborhood. Consider that each agent has $P$ possible discrete actions $\{1,2, \ldots, P\}$. Then, the action $a_{k}$ of agent $k$ is represented by one-hot encoding, that is, $a_{k} \triangleq\left[a_{k, 1}, \ldots, a_{k, P}\right]$. The actions of $N_{k}$ agents in the neighborhood of agent $k$ can be expressed as an action of a virtual agent, which is called mean action $\bar{a}_{k}$ as follows:

$$
\bar{a}_{k}=\frac{1}{N^{k}} \sum_{m} a^{m}
$$

where $\bar{a}_{k} \triangleq\left[\bar{a}_{k, 1}, \ldots, \bar{a}_{k, P}\right]$. Meanwhile, the one-hot encoding action $a_{m}$ of agent $m$ in the neighborhood is defined as follows:

$$
a_{m}=\bar{a}_{k}+\delta_{k, m}
$$

where $\delta_{k, m}$ is a small fluctuation.

According to Taylor's theorem and (23), $Q_{k}(s, \mathbf{a})$ can be expressed as follows [36]:

$$
\begin{aligned}
Q_{k}(s, \boldsymbol{a})= & \frac{1}{N^{k}} \sum_{m} Q_{k}\left(s, a_{k}, a_{m}\right) \\
= & \frac{1}{N^{k}} \sum_{m}\left[Q_{k}\left(s, a_{k}, \bar{a}_{k}\right)+\nabla_{\bar{a}_{k}} Q_{k}\left(s, a_{k}, \bar{a}_{k}\right) \cdot \delta_{k, m}\right. \\
& \left.+\frac{1}{2} \delta_{k, m} \cdot \nabla_{\bar{a}_{k, m}}^{2} Q_{k}\left(s, a_{k}, \tilde{a}_{k, m}\right) \cdot \delta_{k, m}\right] \\
= & Q_{k}\left(s, a_{k}, \bar{a}_{k}\right)+\nabla_{\bar{a}_{k}} Q_{k}\left(s, a_{k}, \bar{a}_{k}\right) \cdot\left[\frac{1}{N^{k}} \sum_{m} \delta_{k, m}\right] \\
& +\frac{1}{2 N^{k}} \sum_{m}\left[\delta_{k, m} \cdot \nabla_{\bar{a}_{k, m}}^{2} Q_{k}\left(s, a_{k}, \tilde{a}_{k, m}\right) \cdot \delta_{k, m}\right] \\
= & Q_{k}\left(s, a_{k}, \bar{a}_{k}\right)+\frac{1}{2 N^{k}} \sum_{m} R_{s, a_{k}}^{k}\left(a_{m}\right) \\
\approx & Q_{k}\left(s, a_{k}, \bar{a}_{k}\right)
\end{aligned}
$$

where $\delta_{k, m}=0$ is easily obtained from (25) and (26). $R_{s, a_{k}}^{k}\left(a_{m}\right) \triangleq \delta_{k, m} \cdot \nabla_{\bar{a}_{k, m}}^{2} Q_{k}\left(s, a_{k}, \tilde{a}_{k, m}\right) \cdot \delta_{k, m}$ denotes the Taylor polynomial's remainder with $\bar{a}_{k}+\epsilon_{k, m} \cdot \delta_{k, m}$ and $\epsilon_{k, m} \in[0,1]$. In some mild conditions, $R_{s, a_{k}}^{k}\left(a_{m}\right)$ is a small fluctuation near zero, so it can be omitted.

Correspondingly, the strategy of agent $k$ will be updated iteratively based on the $Q$ value, using the Boltzmann distribution as follows:

$$
C_{k}\left(s, \bar{a}_{k}\right)=\frac{\exp \left(-\beta Q_{k}\left(s, a_{k}, \bar{a}_{k}\right)\right)}{\sum_{a_{k^{\prime} \in \mathscr{A}_{k}}} \exp \left(-\beta Q_{k}\left(s, a_{k^{\prime}}, \bar{a}_{k}\right)\right)}
$$

For TSC, this method greatly reduces the dimension of joint action (from $D^{N_{k}}$ to $D^{2}$ ) without losing the impact of other agents on the environment, and reduces the coupling and computational complexity between agent $k$ and other agents in the neighborhood. More importantly, as the number of agents in the traffic network continues increasing, this method can fundamentally avoid the occurrence of dimensional disasters, and make the TSC system has strong extensibility and robustness.

Due to the limitation of TSC communication ability and real-time requirement, the environment is partially observable, so agent $k$ can only get its own reward $r_{k}$ and state $s$, as well as the reward $r_{\mathcal{N}(k)}$ and state $s_{\mathcal{N}(k)}$ of other agents in the neighborhood. The goal of a cooperative MARL is to maximize the global rewards. Usually, each agent regards the global reward as their own reward. However, there may be the so-called credit assignment problem [44] in MARL. On the contrary, if we only consider the agent's own immediate reward, the agent will become selfish, which is not conducive to cooperation, and it is difficult to obtain the global maximum reward of the MARL. Based on the above two points and the inherent properties of the TSC, we propose a new reward allocation mechanism for each agent $k$ as follows:

$$
\hat{r}_{k}=r_{k}+\sum_{i \in \mathcal{N}(k)} \alpha_{i} \cdot r_{i}
$$

where $\alpha_{i} \in[0,1] i \in \mathcal{N}(k)$, is a variable weighted factor that can be set according to the priority of each agent $k$ in the neighborhood ( How to determine the priority of each intersection $k$ (agent $k$ ) can refer to our previous work [6]). If $\alpha_{i}$ is set to 1 , it means that the priority of each agent in the neighborhood of agent $k$ is the same. At this time, the credit allocation problem mentioned above will appear. If $\alpha_{i}$ is set to 0, it means that each agent is selfish and only considers maximizing its own reward, which is not conducive to the cooperation among agents and is difficult to obtain the global maximum reward. Specifically, for TSC, the traffic flow of each intersection in the traffic network is different, and it is impossible for each intersection to have traffic jam at the same time. Therefore, for the global reward, the contribution of each intersection is different. Therefore, based on our previous work, we assign a variable weighted factor to each intersection according to the priority of each intersection. The reward allocation mechanism of (29) effectively solves the credit allocation problem and agent selfishness problem. At the same time, it reasonably strengthens the cooperation among the agents and maximizes the global reward.

Similarly, we define a state sharing method. For agent $k$, we take the average state of agents in its neighborhood as the auxiliary input. The state of agent $k$ is defined as follows:

$$
\hat{s}_{k}=\left\langle s_{k}, \frac{1}{N_{k}} \sum_{j \in \mathcal{N}(k)} s_{j}\right\rangle
$$

where $\hat{s}_{k}$ is the joint state of agent $k$.
Based on the above introduction, we proposed a CoTD3-EWMA method. Compared with the centralized control method [22, 45], this method greatly reduces the input dimension of the action value function (from $C^{N_{k}} \cdot|s|^{N_{k}}$ to $C^{2} \cdot|s|^{2}$ ), which is conducive to relieving the communication pressure among agents and reducing the computational complexity. The specific process of CoTD3-EWMA as follows:

Step 1 (Initializing): Initializing critic network $Q_{\theta_{k, 1}}$, $Q_{\theta_{k, 2}}$ and actor network $C_{\phi_{k}}$ parameters $\theta_{k, 1}, \theta_{k, 2}, \phi_{k}$ and mean action $\bar{a}_{k}$ for agent $k$. Initializing the target network $\theta_{k, 1}^{\prime} \leftarrow \theta_{k, 1}, \theta_{k, 2}^{\prime} \leftarrow \theta_{k, 2}, \phi_{k}^{\prime} \leftarrow \phi_{k}$.
Step 2 (Checking the Termination Condition): If the termination criterion is met, stop and save the parameters of the trained function approximator.
Step 3 (Selecting Action): For agent $k$, selecting action $a_{k}$ in the state $\hat{s}_{k}$.
Step 4 (Executing Action): All agents $k$ executing their own action $a_{k}$ at the same time, and then get own reward $r_{k}$ and state $s_{k}^{\prime}$.
Step 5 (Obtain Samples): The joint reward $\hat{r}_{k}$, agent shared state $\hat{s}_{k}^{\prime}$ and mean-field action $\bar{a}_{k}$ are calculated for each agent $k$.
Step 6 (Storing Samples in Buffer): For each agent $k$, the sample $\left\langle\hat{\boldsymbol{s}}, \boldsymbol{a}, \hat{\boldsymbol{r}}, \hat{\boldsymbol{s}}^{\prime}, \overline{\boldsymbol{a}}\right\rangle$ is stored in the experience buffer $\xi_{k}$;
Step 7 (Computing Sample Values): For each agent $k$, small batch of experience samples are randomly sampled
from experience buffer $\xi_{k}$, and then $Y_{k}^{\mathrm{CoTD} 3-\mathrm{EWMA}}$ is calculated according to the samples.
Step 8 (Updating critic network Parameters): For each agent $k$, updating critic network parameters $\theta_{k, 1}$ and $\theta_{k, 2}$.
Step 9 (Calculating delay updating step): $d=$ int $\left(\operatorname{clip}\left(\omega \mathrm{e}^{M^{-1} \sum\left(y_{k}^{\text {CoTD3-EWMA }}-Q_{k, \theta_{i}}(s, a)\right)^{2}-E_{L}}, 1,5\right)\right)$.
Step 10 (Updating actor network Parameters): The actor network parameter $\phi_{k}$ is updated according to the delay updating step $d$ and the deterministic policy gradient.
Step 11 (Updating target network Parameters): For each agent $k$, updating the target network parameters $\theta_{k, 1}^{\prime}, \theta_{k, 2}^{\prime}$ and $\phi_{k}^{\prime}$, go to Step 1.
where $Y_{k}^{\text {CoTD3-EWMA }}$ is derived from (17) and is calculated as follows:

$$
Y_{k}^{\mathrm{CoTD} 3-\mathrm{EWMA}}=\hat{r}_{k}+\gamma \min _{i=1,2} \tilde{Q}_{k, \boldsymbol{\theta}_{i}^{\prime}}\left(\hat{s}_{k}^{\prime}, \tilde{a}_{k}, \bar{a}_{k}\right)
$$

The pseudocode of the proposed CoTD3-EWMA is given in Algorithm 1.

```
Algorithm 1 CoTD3-EWMA algorithm.
Input: For each agent \(k\), initial critic networks \(Q_{\theta_{k, 1}}, Q_{\theta_{k, 2}}\)
    and actor network \(C_{\phi_{k}}\) with random parameters \(\theta_{k, 1}\),
    \(\theta_{k, 2}\) and \(\phi_{k}\). Initial target networks \(\theta_{k, 1}^{\prime} \leftarrow \theta_{k, 1}, \theta_{k, 2}^{\prime} \leftarrow\)
    \(\theta_{k, 2}, \phi_{k}^{\prime} \leftarrow \phi_{k}\). Initial replay buffer \(\xi\) and mean action
    \(\bar{a}_{k}\).
    while termination criterion is not met do
        The action \(a_{k}\) is selected according to (17) for agent
        \(k\)
        Taking the joint action \(\boldsymbol{a}=\left(a_{1}, \ldots a_{N}\right)\) and getting
        the reward \(\boldsymbol{r}=\left(r_{1}, \ldots, r_{N}\right)\) and the next states
        \(\boldsymbol{s}^{\prime}=\left(s_{1}^{\prime}, \ldots, s_{N}^{\prime}\right)\)
        Store \(\left\langle\hat{\boldsymbol{s}}, \boldsymbol{a}, \hat{\boldsymbol{r}}, \hat{\boldsymbol{s}}^{\prime}, \overline{\boldsymbol{a}}\right\rangle\) in buffer \(\xi_{k}\)
        Calculating the target value \(Y_{k}^{\text {CoTD3-EWMA }}\) by (31)
        for agent \(k\) to agent \(N\) do
            Sampling small batch sample \(\left\langle\hat{\boldsymbol{s}}, \boldsymbol{a}, \hat{\boldsymbol{r}}, \hat{\boldsymbol{s}}^{\prime}, \overline{\boldsymbol{a}}\right\rangle\)
            from buffer \(\xi_{k}\)
            Calculating \(\overline{\boldsymbol{a}}, \hat{\boldsymbol{r}}, \hat{\boldsymbol{s}}\) and \(\hat{\boldsymbol{s}}^{\prime}\) respectively
            Updating critic networks parameters \(Q_{\theta_{k, 1}}\) and
            \(Q_{\theta_{k, 2}}\)
            Calculating delay updating step
            \(d=\operatorname{int}\left(\operatorname{clip}\left(\omega \mathrm{e}^{M^{-1} \Sigma\left(y_{k}^{\text {coTD3-ewma }}-Q_{k, \theta_{i}}(s, a)\right)^{2}-E_{L}}, 1,5\right)\right)\)
            Updating actor network parameters \(\phi_{k}\)
            by delay updating step \(d\) and strategy gradient
            \(\left.M^{-1} \sum \nabla_{a_{k}} Q_{\theta_{k, 1}}\left(\hat{s}_{k}, a_{k}\right)\right|_{a_{k}=C_{\phi_{k}}\left(\hat{s}_{k}\right)} \nabla_{\phi_{k}} C_{\phi_{k}}\left(\hat{s}_{k}\right)\)
            Updating target networks parameters \(\theta_{k, i}^{\prime} \leftarrow\)
            \(\tau_{k} \theta_{k, i}+\left(1-\tau_{k}\right) \theta_{k, i}^{\prime}, \phi_{k}^{\prime} \leftarrow \tau_{k} \phi_{k}+\left(1-\tau_{k}\right) \phi_{k}^{\prime}\)
        end for
    end while
    Output: Parameters \(\theta_{k, 1}, \theta_{k, 2}\) and \(\phi_{k}\) for each agent \(k\)
```

Figure 1 shows how CoTD3-EWMA algorithm is applied to TSC problem. The input of each agent includes the shared local state and the average action calculated according to the actions of adjacent agents in the previous time step. Each agent will receive a redistributed reward after taking action.

## 4 Application of CoTD3-EWMA to TSC

In this section, we transform the TSC problem into a Markov game so as to solve the TSC problem with MARL. In order to set up the TSC environment parameters and evaluate the TSC model, we also introduce a TSC simulator.

### 4.1 Description of TSC based on Markov game

Suppose a traffic network contains $N$ signalized intersections ( $N$ agents) and we use the basic idea of TSC to set up the relevant elements of MARL. In this paper, we use 8phase signal control method, including: east-west straight, north-south straight, east-west left turning, north-south left turning, south straight-left turning, north straight-left turning, east straight-left turning, west straight-left turning. We define $\Delta t$ as the interaction period between agents and the traffic environment, so that the signal lights time lasts $\Delta t$. It should be noted that the value of $\Delta t$ should be in a reasonable range. If $\Delta t$ is too long, it will cause traffic congestion. If $\Delta t$ is too short, the switching frequency of signal lights will increase, and the red light signal loss time will be greatly increased, which will lead to the reduction of traffic network efficiency. Moreover, in order to further guarantee the safety, a yellow time $t_{y}<\Delta t$ is enforced after each signal light switch. At time step $t$, the state, action and reward of agent $k$ are $s_{k, t}, a_{k, t}$ and $r_{k, t}$ respectively.

![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-07.jpg?height=635&width=831&top_left_y=1792&top_left_x=1060)
Fig. 1 Structure diagram of multi-agent TSC based on CoTD3-EWMA

1) State Definition: To retain the vehicle information as much as possible and describe the traffic situation accurately, we gridded the lanes connected with the intersection and each grid can only hold one vehicle. As shown in Fig. 2, we take an intersection $k$ for a detailed description. Let's take the east road connected with intersection $k$ as an example, as shown in Fig. 3a. According to the distribution of vehicles, we can get its corresponding binary position information and vehicle speed information, as shown in Fig. 3b and c respectively. Note that, in this paper, we make the following assumptions: 1) The vehicles are the same, and the vehicle length is equal to the grid length $L$. 2) There will be no collision among vehicles. 3) The distance from each grid line to the stop line is known. According to the above assumptions and the location and speed information of each vehicle, we can calculate the waiting time $\sum_{j \in\{n, s, w, e\}}$ wait $_{k}[k j]$ and queue length $\sum_{j \in\{e, s, w, n\}}$ queue ${ }_{k}[k j]$ of each road connected with intersection $k$. Where, $k e, k s, k w$ and $k n$ represent the roads in the east, south, west and north directions connected with intersection $k$, respectively. Then the state of each intersection $k$ at step $t$ can be defined as follows:

$$
s_{k, t}=\left\langle\sum_{j \in\{n, s, w, e\}} \text { wait }_{k, t}[k j], \sum_{j \in\{e, s, w, n\}} \text { queue }_{k, t}[k j]\right\rangle
$$

2) Action Definition: At the intersection $k$, according to the adopted 8-phase signal control and safe passage principle, as shown in Fig. 4, we give the action set $A=\{1,2,3,4,5,6,7,8\}$, and design a one-dimensional binary matrix to represent the signal light state for the corresponding action. For example, when action 1 is selected by intersection $k$ at time step $t$, we can see that phase 1 and phase 2 are green signals, which is represented by $a_{k, t}=[1,1,0,0,0,0,0,0]$.

If the selected action is the same as the current action, it will continue to execute the current green signal for $\Delta t$. Otherwise, it needs to execute the transition signal (yellow signal) for $t_{y}$ first.

![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-08.jpg?height=768&width=837&top_left_y=200&top_left_x=1058)
Fig. 3 Traffic flow state diagram

3) Reward Definition: For intersection $k$, the reward in time step $t$ can be calculated by the queue length and waiting time as follows:

$$
r_{k, t}=-\sum_{j \in\{n, s, w, e\}}\left(\text { wait }_{k, t}[k j]+\beta \cdot \text { queue }_{k, t}[k j]\right)
$$

where $\beta$ is the regularization factor used to adjust queue $_{k, 1}[k j]$ to the same range as wait $_{k, t+1}[k j]$.

Note that the traffic signal state is switched once every interval $\Delta t$, so calculating the accumulated reward in $\Delta t$ can better reflect the real traffic situation. Then, the state transition from $T$ th to $(T+1) t h$, the accumulated reward of agent $k$ is calculated as follows:

$$
\boldsymbol{R}_{k, T}=\sum_{t=(T-1) \Delta t}^{T \Delta t-1} \boldsymbol{r}_{t}\left(s_{t}, \boldsymbol{a}_{t}\right)
$$

Fig. 2 Intersection diagram
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-08.jpg?height=479&width=1286&top_left_y=1923&top_left_x=612)

Fig. 4 Intersection phase-action diagram
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-09.jpg?height=633&width=1090&top_left_y=210&top_left_x=803)

### 4.2 Description of the simulation platform

In this paper, Xi'an traffic network is taken as a experimental scene, as shown in Fig. 5, we choose nine intersections in the red circle for simulation. This paper selects SUMO as the simulation platform, which is an open source, micro and multimodal traffic simulation software. It is purely microscopic and can control each vehicle separately, so it is very suitable for the development of traffic control model. Firstly, the required vehicle information, lane number, intersection signal phase and traffic signal state are set in SUMO, and the waiting time, queue length and delay time are obtained through the simulation environment. Then, the TSC simulation is realized through the combination of Traci interface provided by the SUMO and tensorflow.

![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-09.jpg?height=839&width=828&top_left_y=1592&top_left_x=176)
Fig. 5 Traffic network simulation environment

The main parameters of the simulation environment are shown in Table 2. The longest distance among intersections in the traffic network is $300 m$ and the shortest distance is $50 m$. The number of intersections that vehicles passed are defined as the routing span, the smallest of which is $2 n$ and the largest is $9 n$. The maximum speed of the vehicle is $60 k m / h$ and the minimum speed is $0 k m / h$. According to reference [46], the green signal time should be within a reasonable range. If the time is too long, it will lead to intersection congestion, and if the time is too short, it will reduce the traffic efficiency. Here we set the value range of left turning and straight-right as $17 s \leqq z g \leqq 35 s$ and $23 s \leqq s g \leqq 80 s$ [46] respectively. In addition, we set the initial phase sequence of traffic signal at each intersection as [1, 2, 3, 3, 4, 5, 6, 7, 8].

Table 2 Parameters setting of simulator
| Parameters type | Value |
| :--- | :--- |
| Number of intersections | 9 |
| Minimum road length | $50[m]$ |
| Maximum road length | $300[m]$ |
| Smallest routing span | $2[n]$ |
| Largest routing span | $9[n]$ |
| Grid length | 5 [m] |
| Maximum traveling speed | $60[k m / h]$ |
| Left turning maximum and minimum green time | $z g_{\text {max }}=35[\mathrm{~s}], z g_{\text {min }}=17[\mathrm{~s}][46]$ |
| Straight-right maximum and minimum green time | $s g_{\text {max }}=80[\mathrm{~s}], s g_{\text {min }}=23[\mathrm{~s}][46]$ |
| Initial number of vehicles | $200[v]$ |
| Vehicles increasing speed | 3;2;1 [ $v / s p$ ] |


3;2;1 [v/sp] represents vehicles increasing speed at each time step of each intersection, and 3, 2 and 1 can be selected according to the needs. $[n]$ represents node (agent)

Figure 6a and b are the simulation diagram of TSC in peak period and off-peak period respectively, in which each rectangle represents a signal intersection and each intersection is controlled by an agent. Adjacent intersections are connected by two lanes. The color of each lane indicates the degree of congestion. The darker the color, the more serious the congestion.

## 5 Numerical experiments

### 5.1 General setups

We analyze the performance of CoTD3-EWMA algorithm by comparing it with four state-of-the-art MARL algorithms under the same traffic conditions. The configuration of each algorithm is as follows:

1) CoTD3-EWMA: We have described the detailed steps of the algorithm in Section 3. We use multi-layer fully connected neural network as the approximator of $Q$ function (critic-1 and critic-2) and strategy function (actor) of each agent. In order to achieve an accurate and stable output of the approximator, we adopt a nonlinear activation function ReLU among the hidden layers. Adam method is used to update the parameters of the neural network. The actor network learning rate is $1 e-4$ and the critic network (critic-1 and critic-2) learning rate is $2 e-4$. The discounted factor $\gamma$ is set to 0.99 . The experience replay buffer $\xi$ size is $1 e+6$. The number of small batch samples is 64. In (21), the parameter $\beta$ of EWMA is 0.3. In the reward allocation mechanism, the sum of variable weighted factors $\sum_{i=1}^{N} \alpha_{i}=1$, where $N$ is the number of agents in the neighborhood. The parameter $\tau$ is 0.01, which is used to update the target network.
2) Co-DQL: The setting of network structure and the hyperparameters of the algorithm are exactly the same as that in the reference [32].
3) MA2C: The setting of NetworkArchitecture and Normalization for $D N N$ and the hyperparameters of the algorithm are exactly the same as that in the reference [47].
4) MATD3: MATD3 has almost the same network structure and hyperparameters setting as CoTD3-EWMA. The delay update of MATD3 step is a fixed value 2.
5) MADDPG: MADDPG has one less critic network than CoTD3-EWMA, except that the network structure settings are the same. The parameters setting of MADDPG is basically the same as that of CoTD3-EWMA, except that there is no delay update step size.

### 5.2 Algorithm comparison and data analysis

In order to comprehensively evaluate the effectiveness of the proposed algorithm, we choose peak period and offpeak period traffic scenarios for simulation respectively. In the training of the MARL model, the mean episode reward curves in peak period and off-peak period are shown in Figs. 7 and 8 respectively. From these two figures, we can see that although there are still large fluctuations after 200 episodes, the trend of the curve is basically clear. MADDPG obtains the least reward, which means longer traffic delay time and more serious congestion. The mean episode reward curve fluctuates obviously in the whole training process, indicating that the problem of overestimation of $Q$ value leads to poor performance of reward value and it is difficult to find the optimal strategy. The mean episode reward of MATD3 and MA2C are better than MADDPG, but the curve has greater fluctuation. Especially in MA2C, it is difficult to learn the optimal strategy because of the lack of target network mechanism

Fig. 6 TSC simulation
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-10.jpg?height=567&width=1099&top_left_y=1828&top_left_x=798)

Fig. 7 Mean episode reward at peak period
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-11.jpg?height=680&width=1099&top_left_y=208&top_left_x=798)

and experience replay mechanism and the overestimation problem of critic network. MATD3 cannot evaluates the state value efficiently, so the curve fluctuates greatly. The fluctuation of the mean episode reward curve of Co-DQL is also large, which is also caused by the failure to solve the overestimation problem. However, the double estimator used in it improves the performance to a certain extent. CoTD3-EWMA is obviously better than the other four algorithms in terms of convergence speed, mean episode reward and stability of the curve, indicating that the dynamic delay updating strategy can updates the actor network well according to the value estimation. The more effective data generated can be used as the input of the critic network to optimize the parameters and improves the problem of $Q$ value overestimation. At the same time, the efficiency and ability to find the optimal strategy are improved, and the robustness is also strengthened. In addition, COTD3-EWMA uses the mean field approximation to directly model the strategies of other agents to learn better cooperative strategies and maximize the mean episode reward value of the traffic network.

If the model is trained only once, there may be random errors. Therefore, in order to avoid the impact of random errors on our evaluation of algorithms performance, we trained the models of the five algorithms for 50 times respectively, and then conducted the statistical analysis. The statistical histogram of mean episode rewards are shown in Fig. 9. From the statistical results, we can see that the proposed algorithm has satisfactory performance in terms of mean episode reward compared with the other four algorithms.

As shown in Tables 3 and 4, we describe the statistical results in detail, including the best value, the worst value, the mean value and the standard deviation. It can be seen more intuitively from the tables that the agent using CoTD3-EWMA algorithm obtains the maximum mean value, that is,

Fig. 8 Mean episode reward at off-peak period
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-11.jpg?height=682&width=1099&top_left_y=1786&top_left_x=798)

Fig. 9 Statistical histogram of mean episode reward
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-12.jpg?height=569&width=1097&top_left_y=206&top_left_x=794)

Table 3 Algorithm test results at peak period
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-12.jpg?height=395&width=1281&top_left_y=841&top_left_x=614)

| Algorithm | Episode Reward |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | Best | Worst | Mean | Standard deviation |
| CoTD3-EWMA | -704.56 | -843.64 | -784.65 | 46.41 |
| Co-DQL | -806.66 | -950.54 | -878.57 | 52.52 |
| MA2C | -860.45 | -1065.56 | -959.60 | 81.75 |
| MATD3 | -843.36 | -1147.54 | -987.95 | 107.88 |
| MADDPG | -881.45 | -1188.34 | -1032.28 | 138.70 |

Fig. 10 Average delay time at peak period

Table 4 Algorithm test results at off-peak period
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-12.jpg?height=715&width=1097&top_left_y=1768&top_left_x=798)

Fig. 11 Average delay time at off-peak period
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-13.jpg?height=721&width=1103&top_left_y=208&top_left_x=794)

Fig. 12 Average queue length at peak period
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-13.jpg?height=721&width=1101&top_left_y=985&top_left_x=796)

Fig. 13 Average queue length at off-peak period
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-13.jpg?height=719&width=1099&top_left_y=1764&top_left_x=798)

the minimum traffic delay time and the minimum standard deviation, that is, the best robustness.

Figures 10 and 11 are the average delay time curves of the traffic network during peak period and off-peak period respectively.

It can be seen from these two figures that after the CoTD3-EWMA algorithm is adopted, the average delay time is significantly less than the other four algorithms in both peak and off-peak periods, which means that the traffic congestion is effectively reduced. The test results are also basically consistent with the performance of the trained model, which shows that the model trained in this paper is effective.

Figures 12 and 13 are the curves of the vehicle average queue length of an intersection in the traffic network during peak and off-peak periods respectively. It can be seen from these two figures that when using the CoTD3-EWMA algorithm, the average queue length is the smallest, and the increase of vehicle congestion is the slowest and the recovery is the fastest. In addition, it can be seen that when the CoTD3-EWMA algorithm is used, the vehicle queue length peak is the smallest in both peak and off-peak periods. If Fig. 10 is compared with Figs. 12 and 11 is compared with Fig. 13, we can notice that these curves have a similar trend, that is, they increase early, then reach the peak at the different episode, and finally tend to decrease. Therefore, it can be inferred that the average queue length is associated with the average delay time. If the queue length of vehicles becomes longer gradually, it may increase the average delay time in the later stage. At the same time, it can also be noted that all algorithms effectively learn from the accumulated traffic flow data and reduce the average queue length to varying degrees.

In order to further verify the advantages of multi-agent deep reinforcement learning method in traffic signal control, we used five multi-agent deep reinforcement learning algorithms and common fixed-time and adaptive signal control methods to evaluate a number of traffic indicators. The experimental results are shown in Table 5.

It can be seen from the Table 5 that through the evaluation of five traffic indicators such as average vehicle speed, travel delay, travel arrival rate, average number of stops and average queue length, the traffic signal control based on five multi-agent deep reinforcement learning algorithms has obvious advantage compared with fixed-time and adaptive signal control methods. In particular, the algorithm CoTD3-EWMA proposed by us has the best performance in the evaluation of five traffic indicators.

## 6 Conclusion

Traffic signal control is one of the most effective ways to reduce the traffic congestion and delay time. MARL is a popular approach to deal with TSC problem, however, there are two main challenges: 1) How to make dozens or even hundreds of intersections (agents) cooperate efficiently. 2) How to ensure the scalability and robustness of the algorithm when new agents are added. Based on the above two challenges and some important research in the literature, we proposed an algorithm called CoTD3-EWMA and the action and state sharing mechanism among agents. More specifically, CoTD3-EWMA introduces the TD3 algorithm based on EWMA, which can ensure the exploration ability and improve the $Q$ value overestimation problem. At the same time, the algorithm uses the mean-field approximation theory to model the multi-agent environment implicitly, which not only reduces the action space dimension, but also improves the cooperation ability between agents, and makes it easier to learn the joint optimal strategy. In addition, we proposed a joint reward allocation mechanism and state sharing mechanism to improve the global strategy learning ability and robustness of the agents. We model the TSC problem as a Markov game and test the proposed algorithm on SUMO traffic simulation platform. In order to evaluate the performance of the new algorithm, we compare it with the four state-of-the-art algorithms CoDQL, MA2C, MATD3 and MADDPG. The experimental results show that CoTD3-EWMA achieves better results.

In the future, we hope to further test CoTD3-EWMA in real traffic network. In addition, it should be noted that we proposed a linear joint reward allocation mechanism, but the impact of the agent reward on other agents in its neighborhood may be nonlinear. Therefore, it may be interesting to further study the reward allocation mechanism. Finally, if we introduce the Internet of vehicles

Table 5 Performance of several methods in various traffic indicators
| Traffic indicators | Fixed-time | Adaptive | MADDPG | MATD3 | MA2C | Co-DQL | CoTD3-EWMA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Average vehicle speed (m/s) | 2.84 | 3.19 | 4.21 | 4.42 | 3.79 | 4.64 | 5.33 |
| Travel delay (s) | 424.75 | 372.64 | 288.11 | 251.71 | 308.84 | 249.02 | 179.54 |
| Travel arrival rate | 0.42 | 0.53 | 0.73 | 0.79 | 0.60 | 0.78 | 0.92 |
| Average number of stops | 2.31 | 2.04 | 1.93 | 1.88 | 1.76 | 1.84 | 1.60 |
| Average queue length (v) | 11.84 | 10.29 | 11.38 | 9.80 | 5.89 | 3.33 | 1.77 |


technology into the TSC problem, it may be more meaningful to solve the TSC problem at a more micro level.

Acknowledgements This work was supported by National Natural Science Foundation of China (No. 61973244, 72001214).

## References

1. Guo Q, Li L, Ban XJ (2019) Urban traffic signal control with connected and automated vehicles: A survey. Transp Res Part C: Emerging Technol 101:313-334
2. Gao K, Zhang Y, Su R, Yang F, Suganthan PN, Zhou M (2018) Solving traffic signal scheduling problems in heterogeneous traffic network by using meta-heuristics. IEEE Trans Intell Transp Syst 20(9):3272-3282
3. Wei H, Zheng G, Gayah V, Li Z (2019) A survey on traffic signal control methods. arXiv:1904.08117
4. Deng LY, Liang HC, Wang C-T, Wang C-S, Hung L-P (2005) The development of the adaptive traffic signal control system. In: 11th International conference on parallel and distributed systems (ICPADS'05), vol 2. IEEE, pp 634-638
5. Zhang Y, Zhou Y (2018) Distributed coordination control of traffic network flow using adaptive genetic algorithm based on cloud computing. J Netw Comput Appl 119:110-120
6. Qiao Z, Ke L, Zhang G, Wang X (2021) Adaptive collaborative optimization of traffic network signal timing based on immunefireworks algorithm and hierarchical strategy. Appl Intell. https://doi.org/10.1007/s10489-021-02256-y
7. Yu X, Qiao Y, Li Q, Xu G, Kang C, Estevez C, Deng C, Wang S (2020) Parallelizing comprehensive learning particle swarm optimization by open computing language on an integrated graphical processing unit. Complexity
8. Zhang Y, Zhou Y, Lu H, Fujita H (2021) Spark cloud-based parallel computing for traffic network flow predictive control using non-analytical predictive model. IEEE Trans Intell Transp Syst
9. Zhang B, Zheng Y-J, Zhang M-X, Chen S-Y (2015) Fireworks algorithm with enhanced fireworks interaction. IEEE/ACM Trans Comput Biol Bioinform 14(1):42-55
10. Sutton RS, Barto AG (2018) Reinforcement learning: An introduction. MIT press
11. Wiering MA, Veenen J, Vreeken J, Koopman A (2004) Intelligent traffic light control. Utrecht University: Information and Computing Sciences
12. Prashanth LA, Bhatnagar S (2010) Reinforcement learning with function approximation for traffic signal control. IEEE Trans Intell Transp Syst 12(2):412-421
13. Ozan C, Baskan O, Haldenbilen S, Ceylan H (2015) A modified reinforcement learning algorithm for solving coordinated signalized networks. Transp Res Part C: Emerging Technol 54:40-55
14. El-Tantawy S, Abdulhai B, Abdelgawad H (2013) Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto. IEEE Trans Intell Transp Syst 14(3):1140-1150
15. Zhang Y, Zhou Y, Lu H, Fujita H (2020) Traffic network flow prediction using parallel training for deep convolutional neural networks on spark cloud. IEEE Trans Ind Inf 16(12):7369-7380
16. Zhao L, Zhou Y, Lu H, Fujita H (2019) Parallel computing method of deep belief networks and its application to traffic flow prediction. Knowl-Based Syst 163:972-987
17. Arulkumaran K, Deisenroth MP, Brundage M, Bharath AA (2017) Deep reinforcement learning: A brief survey. IEEE Signal Proc Mag 34(6):26-38
18. François-Lavet V, Henderson P, Islam R, Bellemare MG, Pineau J (2018) An introduction to deep reinforcement learning. arXiv:1811.12560
19. Wang S, Liu H, Gomes PH, Krishnamachari B (2018) Deep reinforcement learning for dynamic multichannel access in wireless networks. IEEE Trans Cogn Commun Netw 4(2):257-265
20. Haarnoja T, Zhou A, Hartikainen K, Tucker G, Ha S, Tan J, Kumar V, Zhu H, Gupta A, Abbeel P et al (2018) Soft actor-critic algorithms and applications. arXiv:1812.05905
21. Zhang Y, Zhou Y, Lu H, Fujita H (2021) Cooperative multiagent actor-critic control of traffic network flow based on edge computing. Futur Gener Comput Syst 123:128-141
22. Casas N (2017) Deep deterministic policy gradient for urban traffic light control. arXiv:1703.09035
23. Zhang F, Li J, Li Z (2020) A td3-based multi-agent deep reinforcement learning method in mixed cooperation-competition environment. Neurocomputing 411:206-215
24. Ceylan H, Bell MGH (2004) Traffic signal timing optimisation based on genetic algorithm approach, including drivers' routing. Transp Res B Methodol 38(4):329-342
25. Wei H, Zheng G, Yao H, Li Z (2018) Intellilight: A reinforcement learning approach for intelligent traffic light control. In: Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp 2496-2505
26. Claus C, Boutilier C (1998) The dynamics of reinforcement learning in cooperative multiagent systems. AAAI/IAAI 1998(746-752):2
27. Shamshirband S (2012) A distributed approach for coordination between traffic lights based on game theory. Int Arab J Inf Technol 9(2):148-153
28. Arel I, Liu C, Urbanik T, Kohls AG (2010) Reinforcement learning-based multi-agent system for network traffic. IET Intell Transp Syst 4(2):128-135
29. Wiering M, Vreeken J, Van Veenen J, Koopman A (2004) Simulation and optimization of traffic in a city. In: IEEE Intelligent Vehicles Symposium, 2004. IEEE, pp 453-458
30. Salkham A, Cunningham R, Garg A, Cahill V (2008) A collaborative reinforcement learning approach to urban traffic control optimization. In: 2008 IEEE/WIC/ACM International Conference on Web Intelligence and Intelligent Agent Technology, vol 2. IEEE, pp 560-566
31. Aziz HM, Feng Z, Ukkusuri SV (2013) Reinforcement learningbased signal control using r-markov average reward technique (rmart) accounting for neighborhood congestion information sharing. Technical report
32. Wang X, Ke L, Qiao Z, Chai X (2020) Large-scale traffic signal control using a novel multiagent reinforcement learning. IEEE Trans Cybern
33. Nguyen HD, Tran KP, Heuchenne C (2019) Monitoring the ratio of two normal variables using variable sampling interval exponentially weighted moving average control charts. Qual Reliab Eng Int 35(1):439-460
34. Pan L, Cai Q, Huang L (2020) Softmax deep double deterministic policy gradients. Adv Neural Inf Process Syst 33
35. Domb C (2000) Phase transitions and critical phenomena. Elsevier
36. Yang Y, Luo R, Li M, Zhou M, Zhang W, Wang J (2018) Mean field multi-agent reinforcement learning. In: International Conference on Machine Learning. PMLR, pp 5571-5580
37. Mnih V, Kavukcuoglu K, Silver D, Rusu AA, Veness J, Bellemare MG, Graves A, Riedmiller M, Fidjeland AK, Ostrovski G et al (2015) Human-level control through deep reinforcement learning. Nature 518(7540):529-533
38. Cai Q, Yang Z, Lee JD, Wang Z (2019) Neural temporaldifference learning converges to global optima. In: Advances in Neural Information Processing Systems, pp 11315-11326

39. Sadhu AK, Konar A (2018) An efficient computing of correlated equilibrium for cooperative $q$-learning-based multi-robot planning. IEEE Transactions on Systems, Man, and Cybernetics: Systems
40. Alshehri A, Badawy A-HA, Huang H (2020) Fq-ago: Fuzzy logic q-learning based asymmetric link aware and geographic opportunistic routing scheme for manets. Electronics 9(4):576
41. Abed-Alguni BH, Paul DJ, Chalup SK, Henskens FA (2016) A comparison study of cooperative q-learning algorithms for independent learners. Int J Artif Intell 14(1):71-93
42. Banerjee D, Sen S (2007) Reaching pareto-optimality in prisoner dilemma using conditional joint action learning. Auton Agent Multi-Agent Syst 15(1):91-108
43. Buşoniu L, Babuška R, De Schutter B (2010) Multi-agent reinforcement learning: An overview. Innov Multi-Agent Syst Appl-1, pp 183-221
44. Agogino AK, Tumer K (2008) Analyzing and visualizing multiagent rewards in dynamic and stochastic domains. Auton Agent Multi-Agent Syst 17(2):320-338
45. Lowe R, Wu Y, Tamar A, Harb J, Abbeel P, Mordatch I (2017) Multi-agent actor-critic for mixed cooperative-competitive environments. arXiv:1706.02275
46. Sutandi AC (2020) Advanced traffic control systems: Performance evaluation in a developing country. LAP Lambert Academic Publishing
47. Chu T, Wang J, Codecà L, Li Z (2019) Multi-agent deep reinforcement learning for large-scale traffic signal control. IEEE Trans Intell Transp Syst

Publisher's note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-16.jpg?height=479&width=391&top_left_y=1311&top_left_x=174)

Zhimin Qiao received the B.E. degree in automation from North University of China, Taiyuan, China, in 2012, and the M.S. degree in control engineering from Northeastern University, Shenyang, China, in 2015 and Ph.D. degree in control science and engineering from Xi'an Jiaotong University, Xi'an, China, in 2021.12. His active research interests include connected and automated vehicles, intelligent transportation system, traffic flow forecasting, multi-agent reinforcement learning and evolutionary computation.
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-16.jpg?height=479&width=388&top_left_y=215&top_left_x=1062)

Liangjun Ke received the BSc and MSc degrees in mathematics from Wuhan University, Wuhan, China, in 1998 and 2001, respectively, and the PhD in systems engineering from Xi'an Jiaotong University, China, in 2008. He is currently a Full Professor with Xi'an Jiaotong University. His main research interests include optimization theory and applications, especially multiobjective optimization, evolutionary computation and reinforcement learning.
![](https://cdn.mathpix.com/cropped/a62eda1c-3a2c-4141-a405-0a866d9b3b60-16.jpg?height=476&width=391&top_left_y=906&top_left_x=1060)

Xiaoqiang Wang received the B.E. degree in automation from Chongqing University, Chongqing, China, in 2018. He is currently pursuing the Ph.D. degree in control science and engineering with the Xi'an Jiaotong University, Xi'an, China. His current research interests include multi-agent reinforcement learning and causal discovery.


[^0]:    Liangjun Ke
    keljxjtu@xjtu.edu.cn
    Zhimin Qiao
    qiao.miracle@gmail.com
    Xiaoqiang Wang
    wangxq4398@qq.com
    ${ }^{1}$ School of Automation Science and Engineering, Xi'an Jiaotong University, Xi'an, 710049, China

