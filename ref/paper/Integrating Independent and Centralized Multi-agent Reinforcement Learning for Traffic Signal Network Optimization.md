# Integrating independent and centralized multi-agent REINFORCEMENT LEARNING FOR TRAFFIC SIGNAL NETWORK OPTIMIZATION 

Zhi Zhang,*, Jiachen Yang, Hongyuan Zha<br>Georgia Institute of Technology<br>\{zhizhang, jiachen.yang\}@gatech.edu zha@cc.gatech.edu


#### Abstract

Traffic congestion in metropolitan areas is a world-wide problem that can be ameliorated by traffic lights that respond dynamically to real-time conditions. Recent studies applying deep reinforcement learning (RL) to optimize single traffic lights have shown significant improvement over conventional control. However, optimization of global traffic condition over a large road network fundamentally is a cooperative multi-agent control problem, for which single-agent RL is not suitable due to environment non-stationarity and infeasibility of optimizing over an exponential joint-action space. Motivated by these challenges, we propose QCOMBO, a simple yet effective multi-agent reinforcement learning (MARL) algorithm that combines the advantages of independent and centralized learning. We ensure scalability by selecting actions from individually optimized utility functions, which are shaped to maximize global performance via a novel consistency regularization loss between individual utility and a global action-value function. Experiments on diverse road topologies and traffic flow conditions in the SUMO traffic simulator show competitive performance of QCOMBO versus recent state-of-theart MARL algorithms. We further show that policies trained on small sub-networks can effectively generalize to larger networks under different traffic flow conditions, providing empirical evidence for the suitability of MARL for intelligent traffic control.


Keywords Traffic light control, multi-agent reinforcement learning, deep reinforcement learning

## 1 Introduction

With increasing urbanization, traffic congestion is a significant and costly problem [13, 19]. While early works proposed to optimize traffic light controllers based on expert knowledge and traditional model-based planning [23, 12, 6], there are promising recent results on applying flexible model-free methods in reinforcement learning (RL) [26] and deep RL, such as DQN in particular [20], to find optimal policies for traffic light controllers that dynamically respond to real-time traffic conditions [1, 10, 14, 31]. These works model a single traffic light as a Markov decision process (MDP) equipped with a discrete action space (e.g. signal phase change) and a continuous state space (e.g. vehicle waiting time, queue length), and train a policy to optimize the expected return of an expert-designed reward function.

However, the single-agent RL perspective on traffic control optimization fails to account for the fundamental issue that optimizing global traffic flow over a densely connected road network is a cooperative multi-agent problem, where independently-learning agents face difficulty in finding global optimal solutions. For example, if an intersection with low vehicle density in the North-South direction selfishly lets East-West traffic flow with little interruption to maximize its own performance, it will cause severe issues for any adjacent intersection that has heavy North-South traffic. Instead, all traffic light agents must act cooperatively to optimize the global traffic condition while optimizing their own individual reward based on local observations.

On the other hand, existing work that adopt the multi-agent perspective on traffic signal optimization either fall back to independent learning [16] or resort to centralized optimization of coordinated agents [2, 30]. Independent learners [29] only optimize their own reward based on local observations, cannot optimize for global criteria (e.g., different priorities for different intersections), and they face a nonstationary environment due to other learning agents, which violates

[^0]![](https://cdn.mathpix.com/cropped/74dd6bcc-1dab-4f14-b759-9a907e91ecc6-02.jpg?height=552&width=1122&top_left_y=249&top_left_x=502)
Figure 1: QCOMBO architecture combining independent learning of $Q^{n}\left(o^{n}, a^{n}\right)$ with centralized training of $Q(s, \mathbf{a})$ via a novel consistency loss $L\left(Q,\left\{Q^{n}\right\}_{n}\right)$

stationarity assumptions of RL algorithms. While centralized training can leverage global information, it requires maximization over a combinatorially-large joint action space and hence is difficult to scale.

Motivated by these challenges, our paper focuses on deep multi-agent reinforcement learning (MARL) for traffic signal control with the following specific contributions:

1. Novel objective function combining independent and centralized training. We propose QCOMBO, a Q-learning based method with a new objective function that combines the benefits of both independent and centralized learning (Figure 1). The key insight is to learn a global action-value function using the global reward, employ agent-specific observations and local rewards for fast independent learning of local utility functions, and enforce consistency between local and global functions via a novel regularizer. Global information shapes the learning of local utility functions that are used for efficient action selection.
2. Evaluation of state-of-the-art MARL algorithms on traffic signal optimization. Recent cooperative MARL algorithms specifically tackle the case when all agents share a single global reward [9, 25, 24]. However, as these methods were not designed for settings with individual rewards, it is open as to whether their performance can be surpassed by leveraging such agent-specific information. While they have shown promise on video game tasks, to the best of our knowledge they have not been tested on the important real-world problem of optimizing traffic signal over a network. Hence we conducted extensive experiments comparing our algorithm versus independent Q-learning (IQL), independent actor-critic (IAC), COMA [9], VDN [25] and QMIX [24] on a variety of road networks with varying traffic conditions.
3. Generalizability of traffic light control policies. To the best of our knowledge, we conduct the first investigation on the generalizability and transferability of deep MARL policies for traffic signal control. Reinforcement learning methods are especially suitable for dynamic traffic light control since the transfer of a policy learned in simulation to real-world execution is arguably more feasible than in other domains (e.g. robotics). Similar to domains where deep RL excels [20], each traffic light has a small set of discrete actions for a signal phase change, which poses negligible issues for sim-to-real transfer. Given improvements in sensor technology, measurements of traffic conditions can be increasingly accurate and real-world measurements can approach ideal simulated data. Powerful model-free RL methods also do not require an accurate transition model that predicts traffic flow. Hence, there is strong motivation to investigate whether a decentralized policy trained with simulated traffic approximating real-world conditions can be transferred to larger networks and different traffic conditions without loss of performance.

## 2 Related Work

Early work demonstrated the application of RL to single traffic light control [1]. The success of deep RL has spurred recent works that incorporate high dimensional state information into a more realistic problem definition [10, 21, 31, 15], which we further extend to define the observation and action spaces of our new multi-agent setting. Various choices of the reward function were proposed for training a single traffic light agent [3, 5, 21]. We extended the definition of a single-agent reward [31] by defining the global reward as a weighted sum of individual rewards using the PageRank algorithm [22].

Previous work on multi-agent traffic light control mostly relied on independent Q-learning (IQL) with heuristics to account for nonstationarity and coordination, such as: single-agent Q-learning for a central intersection surrounded by non-learning agents [2]; applying a Q function learned on a sub-problem to the full problem with max-plus actionselection [30]; training only one agent during each episode while fixing other agents' policies [16]; sharing information among neighboring Q-learning agents [7, 17]. These approaches do not account for the importance of macroscopic measures of traffic flow [11]. In contrast, our formulation explicitly shapes the learning of individual agents via a global reward.

Recent work proposed more sophisticated deep MARL algorithms for cooperative multi-agent problems with a global reward [25, 9, 24], under the paradigm of centralized training with decentralized execution [4]. However, these methods only learn from a global reward without using available individual rewards, which motivates our proposal for a simple yet effective way to combine individual and centralized training. To the best of our knowledge, these algorithms have yet to be evaluated and compared in the real-world problem of multi-agent traffic light control, which we do as part of our main contributions.

## 3 Markov game model of multi-agent traffic light control

We formulate the multi-agent traffic light control problem as a partially-observed Markov game $\left\langle S,\{O\}^{n},\{A\}^{n}, P, R, N, \gamma\right\rangle$, consisting of $N$ agents labeled by $n=[1 . . N]$, defined as follows:
Agents $n \in[1 . . N]$. Each agent controls the phase of one traffic light at an intersection.
Observation space $O^{n}$. Since all traffic lights have the same measurement capabilities, all agents' observation spaces $O:=O^{1}=\cdots=O^{N}$ have the same definition. Each agent's individual observation vector $o^{n} \in O$ depends on its own local traffic flow, with the following components: $q^{n} \in \mathbb{R}^{l}, v^{n} \in \mathbb{R}^{l}, w t^{n} \in \mathbb{R}^{l}$, delay ${ }^{n} \in \mathbb{R}^{l}$ (for $l$ incoming lanes at a traffic light), $p h^{n} \in \mathbb{R}^{2}$, and $d^{n} \in \mathbb{R}$, defined as:

- $q^{n}$ : the length of queue on incoming lanes, defined as the total number of halting vehicles (speed less than $0.1 \mathrm{~m} / \mathrm{s}$ );
- $v^{n}$, the number of vehicles on each incoming lane;
- $w t^{n}$, the average waiting time of all vehicles on each incoming lane; defined as the time in minutes a vehicle spent with a speed below 0.1m/s since the last time it was faster than 0.1m/s
- delay ${ }^{n}$, the average delay of all vehicles on each incoming lane, the delay of a lane is equal to 1 - (average vehicle speed)/(maximum allowed vehicle speed);
- $p h^{n}$ : the traffic light's current phase, indicating the status of the east-west and north-south directions, represented by a one-hot variable $p h^{n}: E W \times N S \mapsto\{0,1\}^{2}$;
- $d^{n}$ : phase duration in seconds since the last phase change.

Prior work used an image representation of positions of all vehicles near a traffic light and required convolutional networks Wei et al. [31]. In contrast, we show this is not necessary and hence significantly reduce computational cost.

Global state space $S$ contains all global information including every route and traffic light. Global state $s \in S$ is the concatenation of all local observation vectors.

Action space $A^{n}$. Traffic controllers with the same capabilities means $A:=A^{1}=\cdots=A^{N}$. Extension to controllers with different types is easily done by learning separate $Q$ functions for each type. The action $a^{n}$ of each agent is a binary variable to indicate whether or not the traffic light will keep the current phase or switch to another phase. This definition is sufficient for policy learning because the agent's current phase is included in its own observation vector. The game has joint action space $\mathbf{A} \equiv A^{1} \times \ldots \times A^{n}$. Agents produce joint action $\mathbf{a}:=\left(a^{1}, \ldots, a^{N}\right) \in \mathbf{A}$ at each time step. Let $\mathbf{a}^{-n}$ denote all actions except that of agent $n$.
Individual reward $R^{n}(s, \mathbf{a}): S \times \mathbf{A} \mapsto \mathbb{R}$. We base our individual reward on previous work that used weighted route features as the reward for the single-agent traffic light setting [30, 31] There are seven features used to calculate the individual reward (Appendix A.2). The individual reward is a combination of these meaningful features that capture many intuitive metrics of desirable and undesirable traffic conditions.

Global reward $R^{g}$, defined as a weighted sum of individual rewards. We explored different methods to compute these weights. We used the PageRank algorithm to compute weights on each individual reward [22], since traffic intersections with higher risk of congestion are generally located in the central areas of the map that have higher interactions with surrounding traffic, and therefore should receive higher priority. Hence $R^{g}(s, \mathbf{a}):=\sum_{n=1}^{N} k_{n} R^{n}(s, \mathbf{a})$, where $k_{n}=\operatorname{PageRank}(n)$. While we considered using the traffic flow conditions under a fixed control policy to compute the
weights for each traffic light, this is not a good choice since an arbitrary suboptimal nominal policy may produce a bad estimation of weights. In contrast, the PageRank algorithm accounts for the topological structure of the transportation network, addresses the connectivity and interaction between agents, and assigns higher weights to the rewards of highly-connected traffic lights.

Evaluation criteria. Given a reward function designed with sufficient expert domain knowledge and specified with enough precision to disambiguate different traffic states, we can investigate the performance of state-of-the-art MARL algorithms by directly evaluating them using the cumulative reward and components of the reward. Hence we do not resort to manual inspection of policy behavior, in contrast to previous work where certain states were aliased (i.e. produce the same reward) and manual inspection of the policy was required Wei et al. [31].

## 4 Multi-agent Reinforcement Learning Algorithms

In this section, we give an overview of early and recent MARL algorithms, focusing on their respective strengths and weaknesses, with details in Appendix B. We use them as baselines for our experiments.

IQL and IAC. Independent Q-learning (IQL) and independent actor-critic (IAC) have demonstrated surprisingly strong performance in complex multi-agent systems [29, 28, 9, 24]. For each agent $n$, IQL directly applies single-agent Q-learning to learn a local utility function $Q^{n}\left(o^{n}, a^{n}\right)$, which is not a true action-value function because the presence of other learning agents result in a nonstationary environment from any single agent's perspective. Similarly, IAC directly applies the single-agent policy gradient [27] to train an actor-critic pair for each agent, resulting in actors $\pi^{n}\left(a^{n} \mid o^{n}\right)$ and critics $Q^{n}\left(o^{n}, a^{n}\right)$. While IQL and IAC agents display strong ability to optimize individual rewards [29, 33], the lack of global information and a mechanism for cooperation means they are likely to settle for sub-optimal solutions.

COMA. In cooperative MARL with a single global reward, COMA [9] estimates a centralized action-value function $Q^{\boldsymbol{\pi}}(s, \mathbf{a})$ to compute a counterfactual advantage function for a multi-agent policy gradient. Their formulation is a low variance gradient estimate, as the advantage function evaluates the contribution of an agent's chosen action $a^{n}$ versus the average of all possible counterfactuals $\hat{a}^{n}$, keeping other agents' $a^{-n}$ fixed. However, since the only learning signal comes from the global reward and individual agents are not directly trained to improve local performance, COMA may exhibit slower training in cooperative traffic light control.

VDN. While IQL agents cannot learn to cooperate for a global reward, it is also not feasible to learn a single optimal action-value function $Q^{*}(s, \mathbf{a})$ since the maximization step requires searching over $|\mathcal{A}|^{N}$ joint actions. Instead, VDN [25] learns a joint action-value function that decomposes as $Q^{\mathrm{VDN}}(s, \mathbf{a}):=\sum_{n=1}^{N} Q^{n}\left(o^{n}, a^{n}\right)$, so that agents act greedily with respect to their own utility functions, while global reward is used for overall training. However, there is no guarantee in general settings that the true optimal $Q^{*}(s, \mathbf{a})$ can be decomposed as a linear combination of individually-optimized utilities, which could limit VDN's performance.

QMIX. QMIX [24] generalizes VDN by representing the optimal action-value function as a nonlinear function $Q^{*}(s, \mathbf{a})=F\left(Q^{1}, \ldots, Q^{N}\right)$ of individual utility functions, while ensuring that the combination of individual argmax on each $Q^{n}$ yields the same joint action as a global argmax on $Q^{*}(s, \mathbf{a})$. This is achieved by enforcing positive weights in the nonlinear mixing network $F$. Despite being a more expressive model than VDN, the stability of QMIX depends on appropriate choices of mixing network architecture, for which there is little theoretical guidance, and QMIX also relies on global reward without using local reward for training.

## 5 Method

We propose QCOMBO, a novel combination of centralized and independent learning with coupling achieved via a new consistency regularizer. We optimize a composite objective consisting of three parts: an individual term based on the loss function of independent DQN, a global term for learning a global action-value function, and a shaping term that minimizes the difference between the weighted sum of individual Q values and the global Q value. This algorithm ensures that agents cooperate to maximize the global reward, which is difficult for independent learning agents to achieve, and also maintain the ability to optimize their individual performance using agent-specific observations and rewards, which is more efficient than a purely centralized approach.

### 5.1 Individual Part

Using individual observations and rewards for each agent is computationally efficient, since local observations generally have lower dimension than global state information, and also algorithmically efficient, since it avoids the difficult credit assignment problem of decomposing a single global reward signal for each agent to learn. Furthermore, by optimizing
individual utility functions $Q^{n}$ instead of a global optimal Q function, we reduce the maximization problem at each step of Q-learning from $O\left(|\mathcal{A}|^{N}\right)$ to $O(N|\mathcal{A}|)$. Parameterizing the local utility function for agent $n$ with parameter $\theta^{n}$, we minimize the loss

$$
\begin{aligned}
\mathcal{L}\left(\theta^{n}\right) & =\frac{1}{N} \sum_{n=1}^{N} \mathbb{E}_{\boldsymbol{\pi}}\left[\frac{1}{2}\left(y_{t}^{n}-Q^{n}\left(o_{t}^{n}, a_{t}^{n} ; \theta^{n}\right)\right)^{2}\right] \\
y_{t}^{n} & =r_{t}^{n}+\gamma \max _{\hat{a}^{n}} Q^{n}\left(o_{t}^{n}, \hat{a}^{n}, \theta^{\prime n}\right)
\end{aligned}
$$

Since the agent population is homogeneous (i.e. all agents have the same observation and action spaces), we improve memory and computational efficiency by employing parameter-sharing [9] among all agents, which means $\theta:=$ $\theta^{n}, \forall n \in[1 . . N]$. Agents still act differently since they receive different observations, and we further give an agent indicator as input for agent disambiguation. $\hat{\theta}$ are parameters of a target network Mnih et al. [20].

### 5.2 Global Part

Without global information, independently learning agents face a nonstationary environment due to the presence of other learning agents, and they may have insufficient information to find cooperative optima. On the other hand, training an optimal global Q function is not scalable, since the Q-learning step would require maximization over $|\mathcal{A}|^{N}$ possible joint actions for $N$ agents. To address this dilemma, our key insight is that we can learn the global Q function under the joint policy induced by all agents' local utility functions, rather than learn the optimal global Q function, and use it to shape the learning of individual agents via information in global state $s$ and global reward $R^{g}$. Specifically, the joint policy defined by $\mathbf{a} \sim \boldsymbol{\pi}(\mathbf{a} \mid s)=\left\{\operatorname{argmax}_{a^{n}} Q^{n}\left(o^{n}, a^{n}\right)\right\}_{n=1}^{N}$ is associated with a global action-value function (letting $R_{t}^{g}:=R_{t}^{g}(s, \mathbf{a})$ ):

$$
Q^{\boldsymbol{\pi}}(s, \mathbf{a}):=\mathbb{E}_{\boldsymbol{\pi}}\left[\sum_{t=0}^{\infty} \gamma^{t} R^{g} \mid s_{0}=s, \mathbf{a}_{0}=\mathbf{a}\right]
$$

Parameterizing $Q_{w}^{\boldsymbol{\pi}}(s, \mathbf{a})$ with $w$, we minimize the loss:

$$
\begin{aligned}
& \mathcal{L}(w)=\mathbb{E}_{\boldsymbol{\pi}}\left[\frac{1}{2}\left(y_{t}-Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)\right)^{2}\right] \\
& y_{t}=R_{t}^{g}+\left.\gamma Q_{\hat{w}}^{\boldsymbol{\pi}}\left(s^{\prime}, \mathbf{a}^{\prime}\right)\right|_{a^{\prime n}=\operatorname{argmax}_{a^{n}}} Q_{\hat{\theta}}^{n}\left(o^{\prime n}, a^{n}\right)
\end{aligned}
$$

where we let $(\cdot)^{\prime}:=(\cdot)_{t+1}$. Crucially, action selection for computing the TD target (5) uses the greedy action from local utility functions and does not use the global Q function. The collection of local utility functions induce a joint policy $\boldsymbol{\pi}$ that generates data for off-policy learning of the global action-value function $Q^{\pi} . \hat{w}$ are target network parameters.

### 5.3 Combined objective

If each agent greedily optimizes its own local utility function, the global return can be suboptimal. For example, if agent $n$ (with low weight $k^{n}$ ) has no flow in the N-S direction while adjacent agent $m$ (with high weight $k^{m}$ ) has heavy flow in the N-S direction, the individual optimal policy for $n$ is to let W-E traffic flow continuously to $m$, which negatively impacts conditions at $m$ and leads to low global reward. This is supported by experimental results in a 1×2 network. To address the suboptimality of independent learning, we propose a new consistency regularization loss

$$
\mathcal{L}_{\text {reg }}:=\mathbb{E}_{\boldsymbol{\pi}}\left[\frac{1}{2}\left(Q_{w}^{\boldsymbol{\pi}}(s, \mathbf{a})-\sum_{n=1}^{N} k^{n} Q_{\theta}^{n}\left(o^{n}, a^{n}\right)\right)^{2}\right]
$$

between global $Q_{w}^{\pi}$ and individual utility functions $Q_{\theta}^{n}$. Since $Q_{w}^{\pi}$ is the true global action-value function with respect to the induced joint policy, this regularization brings the weighted sum of individual utility functions closer to global expected return, so that the optimization of individual utility functions is influenced by the global objective rather than purely determined by local information. Hence the regularizer prevents any individual agent from attaining high individual performance at the cost of collective performance.

The complete QCOMBO architecture (Figure 1) combines the individual loss (1), global loss (4), and consistency regularizer (6) into the overall objective:

$$
\mathcal{L}_{t o t}(w, \theta)=\mathcal{L}(w)+\mathcal{L}(\theta)+\lambda \mathcal{L}_{r e g}
$$

where $\lambda$ controls the extent of regularization. Whenever any agent learns to attains high individual reward at the cost of global performance, which is likely when minimizing the individual loss, the consistency loss will increase to reflect
inconsistency between individual and global performance; it will then decrease once global information influences the learning of individual $Q^{n}$. Our experiments provide evidence of this dynamic learning process that balances individual and global learning (Figure 6(a)). Since the third term is a regularizer, which in general is not necessarily zero at convergence, (7) does not force $Q_{w}^{\pi}$ to equal the weighted sum of all $Q_{\theta}$. Even at equality, agents still retain cooperation and are not independent because $Q_{w}^{\pi}$ is trained using the total reward and (6) weighs each agent by $k^{n}$. Optimizing $\mathcal{L}(w)$ by itself does not enable action selection due to combinatorial explosion of the joint action space; optimizing $\mathcal{L}(\theta)$ alone amounts to IQL; and, crucially, removing our novel regularization term from (7) would decouple the global and individual losses and reduce (7) to IQL.

At each training step, we interleave the updates to $\theta$ and $w$ to exchange information between the global and individual parts, allowing each agent to learn a policy that considers the effects of other agents' learning. The parameters $w$ and $\theta$ are updated by gradient descent (derived in Appendix C.4):

$$
\begin{aligned}
& \nabla_{w} \mathcal{L}_{t o t}=-E_{\boldsymbol{\pi}}\left[\left[Y-(1+\lambda) Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)\right.\right. \\
& \left.\left.+\lambda \sum_{n} k^{n} Q_{\theta}^{n}\left(o_{t}^{n}, a_{t}^{n}\right)\right] \nabla_{w} Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)\right] \\
& Y:=R^{g}+\left.\gamma Q_{\hat{w}}^{\boldsymbol{\pi}}\left(s^{\prime}, \mathbf{a}^{\prime}\right)\right|_{\mathbf{a}^{\prime}=\left\{\operatorname{argmax}_{a^{n}} Q_{\hat{\theta}}\left(o^{\prime n}, a^{n}\right)\right\}} \\
\nabla_{\theta} \mathcal{L}_{t o t}= & -\mathbb{E}_{\boldsymbol{\pi}}\left[\sum_{n=1}^{N}\left(Z_{1}+\lambda k^{n} Z_{2}\right) \nabla_{\theta} Q_{\theta}^{n}\left(o_{t}^{n}, a_{t}^{n}\right)\right] \\
Z_{1}:= & \frac{1}{N}\left(R_{t}^{n}+\gamma \max _{\hat{a}^{n}} Q_{\hat{\theta}}^{n}\left(o^{\prime n}, \hat{a}^{n}\right)-Q_{\theta}^{n}\left(o_{t}^{n}, a_{t}^{n}\right)\right) \\
Z_{2}:= & Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)-\sum_{m=1}^{N} k^{m} Q_{\theta}^{m}\left(o_{t}^{m}, a_{t}^{m}\right)
\end{aligned}
$$

## 6 Experimental Setup

We evaluated the performance of our method against a large set of baselines (described in Appendix B) on multiple road networks under a variety of traffic conditions in the SUMO simulator [32, 18]. We describe all key experimental setup details in this section. Section 7 provides detailed analysis of each algorithm's performance. For each algorithm, we report the mean of five independent runs, with standard deviation reported in Table 2.

### 6.1 Environment

We used the Flow framework Wu et al. [32] with the SUMO simulator. We used homogeneous vehicles of the same type and size in all experiments. Extension to heterogeneous vehicles requires no modification to our algorithm, but only redefinition of observation vectors (e.g., a longer vehicle takes up two units in queue length). Road networks are defined as the intersection of $m$ horizontal and $n$ vertical roads (e.g. a 1 × 2 network has one horizontal route intersecting two vertical routes.). Each traffic light situated at an intersection is a learning agent. Each road between two intersections is 400m long and has two lanes with opposite directions of travel. Hence each agent has one incoming and one outgoing lane for each edge. Vehicles are emitted at the global outer boundaries of each edge with random starting lane and fixed entering speed. We used different traffic flow programs which vary in the number of vehicles per hour in the specific period to show our findings. Table 1 contains all traffic configurations. At each time step, the traffic light is green exclusively for either the horizontal or the vertical direction.

Uniform flow on symmetric 2 × 2 network. The first road network is a symmetric environment with $N=4$ traffic light agents defined by a 2 × 2 network Figure 2(c). Vehicle emissions from all route boundaries are equal and uniform throughout the entire training horizon. Due to symmetry, all agents' rewards are weighted equally, and all agents should learn the same policy or value functions.

Non-uniform traffic flow on 1 × 2 network. The second traffic control scenario has more challenging traffic dynamics. One horizontal route and two vertical routes form two interactions (Figure 2(b)). The horizontal route has 700 vehicles/hour, one vertical route on the left has only 10 vehicles/hour, while the second vertical route on the right has 600 per hour. This is a common real-world scenario where one main arterial road with dense traffic is adjacent and parallel to a smaller local road with sparse traffic. The greedy strategy for the left traffic light is to let vehicles in the E-W direction pass almost all the time, which would lead to high incoming E-W traffic for the second traffic light that

![](https://cdn.mathpix.com/cropped/74dd6bcc-1dab-4f14-b759-9a907e91ecc6-07.jpg?height=310&width=294&top_left_y=267&top_left_x=253)
(a)
![](https://cdn.mathpix.com/cropped/74dd6bcc-1dab-4f14-b759-9a907e91ecc6-07.jpg?height=314&width=299&top_left_y=629&top_left_x=253) (c) (c)
Figure 2: Grid topology used : (a) 1 traffic light example; (b) 2 traffic lights; (c) 2 × 2 traffic lights; (d) 6 × 6 traffic lights;

![](https://cdn.mathpix.com/cropped/74dd6bcc-1dab-4f14-b759-9a907e91ecc6-07.jpg?height=308&width=292&top_left_y=269&top_left_x=674)
(b) (d)

| Program And Topology | Time Period A:train B:test | Num Vehicles/Hour |  |
| :--- | :--- | :--- | :--- |
|  |  | Horizontal | Vertical |
|  |  | (Bot to Top)( | Left to Right) |
| 1 × 2 two Agents | A:0-12000 | 700 | 10,620 |
| 2 × 2 Same State | A:0-12000 | 700, 700 | 700, 700 |
| Generalization | A:0-12000 | 700, 280 | 10, 620 |
| different flow 1 | B:0-2000 | 700, 280 | 10,620 |
| 2 × 2 | B:2000-4000 | 1000, 800 | 900, 700 |
|  | B:4000-6000 | 1400, 1000 | 400, 900 |
| Generalization | A:0-12000 | 1000, 580 | 110, 920 |
| different flow 2 | B:0-2000 | 1000, 580 | 110, 920 |
| 2 × 2 | B:2000-4000 | 1000, 800 | 900, 700 |
|  | B:4000-6000 | 1400, 1000 | 400, 900 |
| Generalization | A:0-12000 | 700, 700 | 700, 700 |
| different flow 3 | B:0-2000 | 700, 700 | 700, 700 |
| 2 × 2 | B:2000-4000 | 1000, 800 | 900, 700 |
|  | B:4000-6000 | 1400, 1000 | 400, 900 |
| Train on 2 × 2 | A:0-12000 | 700, 700 | 700, 700 |
| test on 6 × 6 | B:0-12000 | 700,280, | 10,620, |
|  |  | 260,240, | 620,50, |
|  |  | 780,200 | 90,700 |

Table 1: Network topologies, flow schedules and flow rates in all training and testing configurations

already has heavy N-S traffic. Hence cooperative learning is necessary for the left light to close the E-W route to some extent, to optimize global performance.

Generalization To Different Flows. We investigated how well policies learned by each algorithm in one traffic condition generalize to different traffic conditions without further training. This is crucial for real-world applicability since training on every possible traffic condition is not feasible. In the first experiment, we trained a policy under a static traffic flow in the 2 × 2 network, but tested it on three consecutive equal-duration time periods with different vehicle densities. Denoting the flow as a vector $f:=$ (bot, up, left, right) $\in \mathbb{R}^{4}$ specifying the number of vehicles per hour on each vertical and horizontal route, traffic flows in the second and third test periods are $f_{t_{2}}:=(1000,800,900,700)$ $f_{t_{3}}:=(1400,1000,400,900)$ (Table 1 third row). The first test period has the same traffic flow as the training phase.

We further investigated the extent to which generalization performance is affected by the specific traffic condition used in training. Specifically, we trained separate QCOMBO policies with different flows in the same network topology (with one policy per training flow), and test all policies under the same flow. We denote the $i$-th train-test combination $(i=1,2,3)$ as 4-component sequence $F^{i}=\left\{f_{t_{0}}^{i}, f_{t_{1}}^{i}, f_{t_{2}}, f_{t_{3}}\right\}$, where the first flow is the training flow followed by three test flows, and $f_{t_{2}}$ and $f_{t_{3}}$ are shared by all train-test combinations. Then the three train-test programs are: $F^{1}=\left\{f_{t_{0}}^{1}, f_{t_{1}}^{1}, f_{t_{2}}, f_{t_{3}}\right\}, F^{2}=\left\{f_{t_{0}}^{2}, f_{t_{1}}^{2}, f_{t_{2}}, f_{t_{3}}\right\}, F^{3}=\left\{f_{t_{0}}^{3}, f_{t_{1}}^{3}, f_{t_{2}}, f_{t_{3}}\right\}$, where $f_{t_{0}}^{1}=f_{t_{1}}^{1}:=(700,280,10,620)$, $f_{t_{0}}^{2}=f_{t_{1}}^{2}:=(1000,580,110,920), f_{t_{0}}^{3}=f_{t_{1}}^{3}:=(700,700,700,700)$ are training flows and the testing flow in the first 1/3 period. Three programs use the same testing flow for the second and third periods $\left(f_{t_{2}}, f_{t_{3}}\right)$, specified in Table 1. Time periods $t_{0}, t_{1}, t_{2}, t_{3}$ are $10000,1000,1000,1000$ steps, respectively.

Generalization to larger networks. Directly training on simulations of large real-world traffic networks may not be computationally practical due to the combinatorially-large state and joint-action spaces, regardless of independent or centralized training. Previous approaches first formulated simple models for regional traffic and then realigned to the whole system Esser and Rickert [8], or relied on transfer planning Van der Pol and Oliehoek [30]. In contrast, we investigated the feasibility of training on a sub-network and directly transferring the learned policies without further training into a larger network. Direct deployment in a larger systems is possible as QCOMBO learns decentralized policies. We constructed a $6 \times 6$ traffic network with 36 traffic lights (Figure 2(d)) and nonuniform traffic flows, which severely reduces the possibility that any traditional hand-designed traffic control plan can be the optimal policy. Policies trained via QCOMBO in the 2 × 2 network were directly tested on the 6 × 6 network.

### 6.2 Algorithm implementations

We implemented all algorithms using deep neural networks as function approximators. We ensure that all policy, value, and action-value functions have the same neural network architecture among all algorithms-to the extent allowed

![](https://cdn.mathpix.com/cropped/74dd6bcc-1dab-4f14-b759-9a907e91ecc6-08.jpg?height=396&width=1636&top_left_y=242&top_left_x=242)
Figure 3: (a) (d) show rewards under different topology among algorithms

Table 2: Final Traffic Condition After Learning
|  | 2 × 2 balanced |  | 1 × 2 unbalanced |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Queue Length | Wait Time | Vehicle Delay | Queue Length | Wait Time | Vehicle Delay |
| QCOMBO | 1.80(0.05) | 0.03(0.00) | 3.30(0.01) | 1.12 (0.96) | 0.14(0.20) | 2.08 (0.11) |
| IDQN | 23.92(24.98) | 191.98(270.65) | 3.44(0.29) | 29.78(22.97) | 44.63(52.58) | 2.37 (0.95) |
| IAC | 41.89(1.71) | 9.16 (1.29) | 3.45(0.02) | 34.37 (33.20) | 42.13 (78.92) | 2.27 (1.14) |
| COMA | 2.10(0.30) | 0.05 (0.01) | 3.26(0.03) | 7.72(8.53) | 0.84 (1.06) | 2.19(1.25) |
| QMIX | 25.10(32.10) | 115.72(163.57) | 3.57(0.31) | 16.91(19.11) | 40.57 (58.34) | 2.82 (0.12) |
| VDN | 38.12(29.13) | 106.34(105.83) | 3.45(0.30) | 10.29(15.08) | 16.13 (34.09) | 2.91 (0.47) |
| Random | 26.57(0.00) | 2.49(0.00) | 3.65 (0.00) | 25.15(7.77) | 4.96(1.37) | 2.81(0.49) |
| Static | 36.14(0.00) | 6.90(0.00) | 3.51 (0.00) | 27.59(4.51) | 4.18(1.60) | 2.83(0.02) |


by each algorithm (e.g. hypernetwork architecture required by QMIX)-for fair comparison. The individual utility functions $Q^{n}$ of IDQN, VDN, QMIX, and QCOMBO are represented by fully-connected three-layer neural networks, where the last layer has $|A|$ output nodes. QMIX has a two level hypernetwork that generates the weight matrix and bias vector from the global state $s$, to compute the inner product with each $Q^{n}$ and produce one state action value $Q(s, \mathbf{a})$. VDN takes the sum of $Q^{n}$ to calculate the total $Q$, which is minimized by the squared error loss. The critic of IAC is a value function $V$, which is used to estimate the TD error. The COMA uses a centralized $Q$ minus a counterfactual baseline to compute the COMA policy gradient. The critics of COMA and IAC have the same three-layer neural network structure, similar to the Q-functions in IDQN, VDN, QMIX. Both IAC and COMA use the same actor network to approximate $\pi\left(a_{t} \mid o_{t}\right)$, which is also a three-layer fully connected neural network that takes the agent's observation, with a softmax activation in the last layer. We give the agent's observations, last actions, and one-hot vector of agent labels as input to utility functions ( $Q^{n}$ of IDQN, QMIX, and VDN, $V^{n}$ of IAC) We give the global state, all other agents' actions, and agent labels as inputs to $Q$ of COMA. Motivated by the possibility of periodic behavior of traffic, we also experimented with RNN and GRU cells for $Q^{n}$ of IDQN, VDN, QMIX and QCOMBO, and the $\pi\left(a_{t} \mid o_{t}\right)$ of IAC and COMA. Appendix C contains more architecture details.

## 7 Results

To analyze differences in algorithms, we show full learning curves for all algorithms in addition to reporting final performance. This is crucial because previous work on deep RL for traffic signal control noted the potential for instability during training [30]. Our learning curves were generated by conducting evaluation measurements periodically during training (i.e. test the current policy for 400 steps). Since it takes time to populate the road networks, our learning curves start after 1000 simulation time steps. For every experiment, we ran a static policy (change light phase every 30s), and a random policy (keep or change the current phase every 5s) so that improvements due to learning can be clearly seen.

### 7.1 Static Traffic Flows

Figure 3 shows the global reward in both the 2 × 2 and 1 × 2 road networks using both fully-connected and RNN neural networks. Over all flow and network configurations, QCOMBO attained the global optimal performance and is most stable among all algorithms. Policy-based methods COMA and IAC, which mitigate issues with state aliasing and are more robust to small changes of observation, show lower variance and higher average reward than other value-based methods (IDQN, VDN and QMIX).

In the $2 \times 2$ environment Figure 3(a), QCOMBO and COMA converged to global optimal policies. Both two maintain good traffic condition throughout learning, as reflected by queue length, waiting time, and delay time of vehicles in

![](https://cdn.mathpix.com/cropped/74dd6bcc-1dab-4f14-b759-9a907e91ecc6-09.jpg?height=600&width=1620&top_left_y=256&top_left_x=258)
Figure 5: More Generalization Results, (a) generalization to different traffic flows among algorithms; (b) Impact of training conditions on performance in new test condition; (c) Policy trained in 2 × 2 network generalizes to 6 × 6 network

Table 2. VDN performed better than the random and static policies, but worse than QCOMBO and COMA, as it can only learn a restricted set of linearly-combined Q functions. IDQN and IAC were not stable and failed to reach a global optimum, showing that learning cooperation from the global reward is necessary. QMIX diverged possibly due to the difficulty of stabilizing its hypernetwork. All algorithms (with the exception of QMIX) improved with the use of RNN for policy or value functions (Figure 3(c)), giving strong evidence that RNNs are especially suitable for handling history information and periodicity of traffic.

Performance differences between algorithms are more apparent in the 1 × 2 environment with non-uniform traffic flow (Figure 3(b)). QCOMBO converged to the optimal policy, exceeding the performance of all other algorithms. VDN began with high performance but struggled to maintain a good policy as more vehicles enter the road. QCOMBO's higher performance and stability over IDQN shows that the new regularization loss in QCOMBO helps to stabilize learning of independent utility functions by limiting their deviation from the centralized action-value function. The benefit of centralized learning (e.g. QCOMBO and COMA) over independent learning (e.g. IDQN, IDQN) is more apparent than in the 2 × 2 environment, since the non-uniform flow increases the impact of each agent on other agents' performance, resulting in the need for cooperation. IDQN, VDN and IAC exhibits oscillation, similar to behavior reported in [30]. QMIX suffers from convergence issues when using a fully-connected network (RNN results shown in Figure 3(d)).

We further explain differences in algorithm performance in 1 × 2 by analyzing actions (E-W or N-S phase) selected by the learned policies. In order to achieve cooperation, the left traffic light should open N-S and close E-W periodically to reduce incoming E-W traffic for the right light, who already experiences heavy N-S traffic. Figure 4 shows that QCOMBO and COMA achieve cooperation by turning off E-W traffic periodically (with low frequency, since it receives higher E-W than N-S traffic). However, IDQN greedily keeps E-W open for long durations, which is not globally optimal; IAC switches between the two phases almost equally; VDN switches to N-S too often than necessary; QMIX incorrectly chooses N-S more frequently than E-S.

### 7.2 Generalizing To Dynamic Traffic Flows

QCOMBO displayed the highest generalization performance, when trained on one traffic condition and deployed on two different test conditions Figure 5(a). As reflected by the decrease in performance of all policies when traffic flow changes at time step 2000, the test conditions were more difficult. While COMA and QCOMBO have equal performance on the training flow (first 1000 steps), QCOMBO generalized much more gracefully to the test conditions as the consistency regularizer prevents overfitting to local training conditions. VDN perform worse on the training flow than COMA but generalized better, despite experiencing a large drop in the second test flow when the vehicle density increases. IAC shows high variance on the test condition, while IDQN and QMIX could not adapt to new flows due to low training performance.

Figure 5(b) shows results of the second generalization experiment, where we evaluated QCOMBO policies trained on three different traffic flows, using the same test program. The first 1000 steps have the same flow as during training, while the new flows appear at $t=2000$ and $t=3000$. QCOMBO policies show flow invariance during the $t_{2}$ and $t_{3}$
period: trained on different traffic conditions, generalization performance on new unseen conditions exhibit only small variability. This gives evidence that performance of QCOMBO on test conditions does not heavily depend on specific choices of training conditions.

### 7.3 Generalization To Larger Traffic Topology

We directly applied the QCOMBO policy trained in the 2 × 2 traffic network to the 6 × 6 network with 36 traffic light agents, which poses a significant generalization challenge due to the decreased observability for any particular agent and the different traffic flow induced by the different network topology. Figure 5(c) shows that QCOMBO's policy is able to maintain high and stable test performance, with almost negligible difference from its training performance. Surprisingly, it sometimes attains higher reward even than a policy that was trained specifically on the 6 × 6 environment. This shows that centralized training with few agents can still produce policies that generalize well to larger settings, mitigating concerns about scalability of centralized training. This is strong evidence that a policy trained on a subset of a city road network can be deployed with little loss of performance at a larger scale.

### 7.4 Conclusion

We proposed QCOMBO, a novel MARL algorithm for traffic light control. QCOMBO combines the benefits of independent and centralized training, with a novel objective function that enforces consistency between a global action-value function and the weighted sum of individual optimal utility functions. We conducted detailed empirical evaluation of state-of-the-art MARL algorithms (IDQN, IAC, VDN, COMA, and QMIX) on network traffic light control under different map topologies and traffic flows, and showed that QCOMBO is a simple yet competitive approach to this real-world problem. Experiments also indicate that QCOMBO can be generalized with limited loss of performance to large traffic networks. Our work gives strong evidence for the feasibility of training cooperative policies for generalizable, scalable and intelligent traffic light control.

## References

[1] Abdulhai, B., Pringle, R., and Karakoulas, G. J. (2003). Reinforcement learning for true adaptive traffic signal control. Journal of Transportation Engineering, 129(3), 278-285.
[2] Arel, I., Liu, C., Urbanik, T., and Kohls, A. (2010). Reinforcement learning-based multi-agent system for network traffic signal control. IET Intelligent Transport Systems, 4(2), 128-135.
[3] Balaji, P., German, X., and Srinivasan, D. (2010). Urban traffic signal control using reinforcement learning agents. IET Intelligent Transport Systems, 4(3), 177-188.
[4] Bernstein, D. S., Givan, R., Immerman, N., and Zilberstein, S. (2002). The complexity of decentralized control of markov decision processes. Mathematics of operations research, 27(4), 819-840.
[5] Chin, Y. K., Bolong, N., Kiring, A., Yang, S. S., and Teo, K. T. K. (2011). Q-learning based traffic optimization in management of signal timing plan. International Journal of Simulation, Systems, Science \& Technology, 12(3), 29-35.
[6] Cools, S.-B., Gershenson, C., and D'Hooghe, B. (2013). Self-organizing traffic lights: A realistic simulation. In Advances in applied self-organizing systems, pages 45-55. Springer.
[7] El-Tantawy, S., Abdulhai, B., and Abdelgawad, H. (2013). Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto. IEEE Transactions on Intelligent Transportation Systems, 14(3), 1140-1150.
[8] Esser, K. N. J. and Rickert, M. (2000). Large-scale traffic simulations for transportation planning. World Scientific, Singapore.
[9] Foerster, J. N., Farquhar, G., Afouras, T., Nardelli, N., and Whiteson, S. (2018). Counterfactual multi-agent policy gradients. In Thirty-Second AAAI Conference on Artificial Intelligence.
[10] Genders, W. and Razavi, S. (2016). Using a deep reinforcement learning agent for traffic signal control. arXiv preprint arXiv:1611.01142.
[11] Geroliminis, N., Daganzo, C. F., et al. (2007). Macroscopic modeling of traffic in cities. In 86th Annual Meeting of the Transportation Research Board, Washington, DC.
[12] Gershenson, C. (2004). Self-organizing traffic lights. arXiv preprint nlin/0411066.

[13] Guerrini, F. (2014). Traffic congestion costs americans \$124 billion a year, report says. Forbes, October, 14.
[14] Li, L., Lv, Y., and Wang, F.-Y. (2016). Traffic signal timing via deep reinforcement learning. IEEE/CAA Journal of Automatica Sinica, 3(3), 247-254.
[15] Liang, X., Du, X., Wang, G., and Han, Z. (2018). Deep reinforcement learning for traffic light control in vehicular networks. arXiv preprint arXiv:1803.11115.
[16] LIU, M., DENG, J., XU, M., ZHANG, X., and WANG, W. (2017). Cooperative deep reinforcement learning for tra ic signal control.
[17] Liu, Y., Liu, L., and Chen, W.-P. (2017). Intelligent traffic light control using distributed multi-agent q learning. arXiv preprint arXiv:1711.10941.
[18] Lopez, P. A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y.-P., Hilbrich, R., Lücken, L., Rummel, J., Wagner, P., and Wießner, E. (2018). Microscopic traffic simulation using sumo. In The 21st IEEE International Conference on Intelligent Transportation Systems. IEEE.
[19] McNew, L. (2014). Americans will waste $\$ 2.8$ trillion on traffic by 2030 if gridlock persists.
[20] Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., et al. (2015). Human-level control through deep reinforcement learning. Nature, 518(7540), 529.
[21] Mousavi, S. S., Schukat, M., and Howley, E. (2017). Traffic light control using deep policy-gradient and value-function-based reinforcement learning. IET Intelligent Transport Systems, 11(7), 417-423.
[22] Page, L., Brin, S., Motwani, R., and Winograd, T. (1999). The pagerank citation ranking: Bringing order to the web. Technical report, Stanford InfoLab.
[23] Porche, I. and Lafortune, S. (1999). Adaptive look-ahead optimization of traffic signals. Journal of Intelligent Transportation System, 4(3-4), 209-254.
[24] Rashid, T., Samvelyan, M., Schroeder, C., Farquhar, G., Foerster, J., and Whiteson, S. (2018). QMIX: Monotonic value function factorisation for deep multi-agent reinforcement learning. In Proceedings of the 35th International Conference on Machine Learning, pages 4295-4304.
[25] Sunehag, P., Lever, G., Gruslys, A., Czarnecki, W. M., Zambaldi, V., Jaderberg, M., Lanctot, M., Sonnerat, N., Leibo, J. Z., Tuyls, K., et al. (2017). Value-decomposition networks for cooperative multi-agent learning. arXiv preprint arXiv:1706.05296.
[26] Sutton, R. S. and Barto, A. G. (2018). Reinforcement learning: An introduction. MIT press.
[27] Sutton, R. S., McAllester, D. A., Singh, S. P., and Mansour, Y. (2000). Policy gradient methods for reinforcement learning with function approximation. In Advances in neural information processing systems, pages 1057-1063.
[28] Tampuu, A., Matiisen, T., Kodelja, D., Kuzovkin, I., Korjus, K., Aru, J., Aru, J., and Vicente, R. (2017). Multiagent cooperation and competition with deep reinforcement learning. PloS one, 12(4), e0172395.
[29] Tan, M. (1993). Multi-agent reinforcement learning: Independent vs. cooperative agents. In Proceedings of the tenth international conference on machine learning, pages 330-337.
[30] Van der Pol, E. and Oliehoek, F. A. (2016). Coordinated deep reinforcement learners for traffic light control. Proceedings of Learning, Inference and Control of Multi-Agent Systems (at NIPS 2016).
[31] Wei, H., Zheng, G., Yao, H., and Li, Z. (2018). Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 2496-2505. ACM.
[32] Wu, C., Kreidieh, A., Parvate, K., Vinitsky, E., and Bayen, A. M. (2017). Flow: Architecture and benchmarking for reinforcement learning in traffic control. arXiv preprint arXiv:1710.05465.
[33] Yang, J., Nakhaei, A., Isele, D., Zha, H., and Fujimura, K. (2018). Cm3: Cooperative multi-goal multi-stage multi-agent reinforcement learning. arXiv preprint arXiv:1809.05188.

## Appendix A Environment and Experiment

## A. 1 SUMO Setup

One time step in SUMO corresponds to 0.1s in the real world. We limit the traffic light to control vehicles going straight only. Table 3 has the configuration of SUMO environment.

Table 3: The SUMO Configuration
|  | Parameter | Value | Description |
| :--- | :--- | :--- | :--- |
|  | maxSpeed | 35 m/s | The maxium alllowed speed in the lane |
|  | minGap | 2 m | The minimum empty space that vehicles are allowed to have |
|  |  |  | The minimum time gap of tau between the rear bumper |
|  | tau | 1s | of vehicle's leader and its own front-bumper + minGap to assure the possibility to brake in time when its leader starts braking and it needs tau seconds reaction time to start breaking as well |
|  | spacing | uniform | The positioning of vehicles in the network relative to one another |
|  | accel | $1.0 \mathrm{~m} / \mathrm{s}^{2}$ | The acceleration ability |
|  | decel | $1.5 m / s^{2}$ | The deceleration ability |
|  | speed_factor | 1 | The vehicles expected multiplicator for lane speed limits |
|  | speed_dev | 0.1 | The deviation of the speedFactor |
|  | car_follow_model | IDM | The numerical integration method used to control the dynamic update of the simulation, the intelligent driver model results in very conservative lane changing gap acceptance. |
| traffic light | phase | green, yellow, red | The traffic light alternating phase |
|  | green | 30s | The green light duration |
|  | yellow | 3s | The yellow light duration |
|  | red | 30s | The red light duration |
|  | tls_type |  | Static traffic lights are traffic lights with pre-defined phases, they cannot dynamically adjust according to traffic needs; they simply follow the same pattern repeatedly. |


## A. 2 Reward Definition

The individual reward $R^{n}=c_{1} \times q l^{n}+c_{2} \times w t l^{n}+c_{3} \times d l^{n}+c_{4} \times e m l^{n}+c_{5} \times f l^{n}+c_{6} \times v l^{n}$ is a weighted linear combination of features $q l^{n}, w t l^{n}, d l^{n}, e m l^{n}, f l^{n}, v l^{n}$ with weights $c_{1}, c_{2}, c_{3}, c_{4}, c_{5}, c_{6}$, given for each $\Delta_{t}=5 \mathrm{~s}$ interval.

- $q l^{n}:=\sum_{\Delta_{t}} \sum_{l} q_{l}^{n}$ is the sum of queue length of all incoming lanes, weighted by $c_{1}=-0.5$
- $w t l^{n}:=\sum_{\Delta_{t}} \sum_{l} w t_{l}^{n}$ is the sum of vehicle waiting time among all incoming lanes, with $c_{2}=-0.5$.
- $d l^{n}:=\sum_{\Delta_{t}} \sum_{l}$ delay $_{l}^{n}$ is the sum of vehicle delay of all incoming lanes queue, with $c_{3}=-0.5$.
- eml ${ }^{n}$, the number of vehicles that have emergence stops on the traffic light lanes over $\Delta_{t}$, a vehicle is counted in this category if its current speed more than 4.5m/s less than the 1 second before, and $c_{4}=-0.25$
- $f l^{n}$, the number of times that traffic lights change its phase over $\Delta_{t}$, and $c_{5}=-1$.
- $v l^{n}$, the number of vehicles that pass the traffic light over $\Delta_{t}$, and $c_{6}=1$.

## Appendix B MARL algorithms

## B. 1 QCOMBO Loss Curve

Figure 6 shows the learning curve for loss in QCOMBO.

## B. 2 IQL and IAC

IQL directly applies single-agent Q-learning to each agent of the Markov game. While the optimal action-value function of an MDP is defined as

$$
Q^{*}(s, a):=\max _{\pi} \mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^{t} R_{t} \mid s_{0}=s, a_{0}=a\right],
$$

![](https://cdn.mathpix.com/cropped/74dd6bcc-1dab-4f14-b759-9a907e91ecc6-13.jpg?height=353&width=1527&top_left_y=242&top_left_x=253)
Figure 6: Training Loss on 1 × 2 map: (a) consistency loss; (b) global loss; (c) individual loss;

IQL agents learn a local utility function $Q\left(o^{n}, a^{n}\right)$ by minimizing the loss function [20]

$$
L(\theta)=\mathbb{E}_{\boldsymbol{\pi}}\left[\left(R_{t}^{n}+\gamma \max _{a^{n}} Q\left(o_{t+1}^{n}, a_{t}^{n} ; \theta^{\prime}\right)-Q\left(o_{t}^{n}, a_{t}^{n} ; \theta\right)\right)^{2}\right]
$$

where $\theta$ are parameters of the function approximation and $\theta^{\prime}$ are parameters of a target network. IAC directly applies the single-agent policy gradient with a variance-reduction baseline $b(s)$ [27]

$$
\nabla_{\theta} J(\pi)=\mathbb{E}_{\boldsymbol{\pi}}\left[\nabla_{\theta} \log \pi\left(a^{n} \mid o^{n}\right)\left(Q^{\pi}\left(o^{n}, a^{n}\right)-b(s)\right)\right]
$$

## B. 3 COMA

The counterfactual multi-agent policy gradient [9] is

$$
\begin{aligned}
\nabla_{\theta} J(\boldsymbol{\pi}) & =\mathbb{E}_{\boldsymbol{\pi}}\left[\sum_{n} \nabla_{\theta} \log \pi^{n}\left(a^{n} \mid o^{n}\right)\left(Q^{\boldsymbol{\pi}}(s, \mathbf{a})-b\left(s, a^{-n}\right)\right)\right] \\
b\left(s, a^{-n}\right) & :=\sum_{\hat{a}^{n}} \pi^{n}\left(\hat{a}^{n} \mid o^{n}\right) Q^{\boldsymbol{\pi}}\left(s,\left(a^{-n}, \hat{a}^{n}\right)\right)
\end{aligned}
$$

## B. 4 VDN

The joint action-value function $Q^{\mathrm{VDN}}(s, \mathbf{a}):=\sum_{n=1}^{N} Q_{n}\left(o^{n}, a^{n}\right)$ in VDN [25] is trained with

$$
\begin{aligned}
L(\theta) & =\mathbb{E}_{\boldsymbol{\pi}}\left[\left(y_{t}-Q^{\mathrm{VDN}}\left(s_{t}, \mathbf{a}_{t}\right)\right)^{2}\right] \\
y_{t} & :=R+\left.\gamma Q^{\mathrm{VDN}}\left(s_{t+1}, \mathbf{a}_{t+1}\right)\right|_{\mathbf{a}_{t+1}=\left\{\operatorname{argmax}_{a^{n}} Q\left(o_{t+1}^{n}, a^{n}\right)\right\}_{n}}
\end{aligned}
$$

Agents act greedily with respect to their own $Q^{n}\left(o^{n}, a^{n}\right)$.

## B. 5 QMIX

QMIX [24] enforces the monotonicy of $Q^{*}(s, \mathbf{a})=F\left(Q_{1}, \ldots, Q_{N}\right)$ by using hypernetworks, which passes the state variable through linear layers followed by absolute-activation functions, to generate the weights of a mixing network that takes in all agents' $Q_{n}$ and produces a joint Q value.

## Appendix C Architecture and Training

## C. 1 Fully Connected Neural Network

For standardization, the $Q^{n}$ of IDQN, VDN, QMIX, QCOMBO and $V^{n}$ of IAC use the same nerual network architecture, which is a three-layer fully-connected neural network, with 256 units in the hidden layers and ReLu activation. The output has $|A|$ units to represent the agent's state action value function output. The input is the agent's own observation vector $o^{n}$, its last action $a_{t-1}^{n}$, and one hot agent label $n$. The actors of IAC and COMA use the same neural network structure, which is a three-layer fully-connected network with 64 hidden units and ReLu activation. The output of actor
neural network uses the softmax activation, and the input is $o^{n}$. All agents share the same parameter $\theta$. The global $Q^{\pi}$ of QCOMBO is approximated by a three-layer fully-connected neural network with 256 hidden units, its input is the global state $s$ and all agents' action a, and the output is a single node. The $Q^{\pi}$ of COMA also has three layers, and has inputs $\left\{s, \mathbf{a}^{-n}, n, o^{n}\right\}$. The learning rate is 0.001 for $Q$ and $V$, and 0.0001 for the actor network. The target network is updated gradually in every training step as a sum of 1\% of online network parameters and 99\% of current target network parameters. All the network training uses the Adam optimizer.

## C. 2 RNN Network

An alternative implementation of the algorithms use RNN with GRU cell to approximate the $Q^{n}$ of IDQN, QMIX, VDN, QCOMBO, and the actors of COMA and IAC. The RNN has 64 hidden units with a Relu activation function, the input of RNN is linearly transformed from input space to 64 units, and the output of the hidden layer is linearly transformed into $|A|$ outputs to represent each discrete action. The hidden state is retained for each time step and also re-used for next training batch.

## C. 3 Training Strategy

All the algorithms have same training strategy. The total time horizon for training and online evaluation is limited to 12K SUMO time steps. We limit the agents to make decisions for every 5 times steps to avoid high-frequency flickering of traffic lights. For each training run, the environment runs freely for 1000 steps using a random policy to populate the road network with vehicles before training begins. Then we alternate between training and evaluation, with each training and evaluation period lasting 400 time steps. During every training step (once per 5 time steps), the algorithm updates parameters of the the current networks via stochastic gradient descent with 100 minibatches of 30 samples from the replay buffer. The replay buffer is a first-in first-out queue containing the 1000 most recent samples. If the RNN framework is involved, we use a different sampling strategy: 1. every training cycle contains 6 consecutive periods; 2. in each period, we collect 30 consecutive samples and feed them into the RNN in the order of their corresponding time periods from the earliest to the latest; 3. after we finish one period parameter learning with 30 time steps data, we record the hidden state and use it to initialize the hidden state for the next learning step. The current action is selected through an $\epsilon$-greedy behavior policy with $\epsilon$ starting with 0.9 and a decay geometric factor of $0.995 . \epsilon$ is decayed every training cycle and fixed within a cycle. A training cycle is followed with an on-policy evaluation period. During the evaluation period of 400 time steps, the system executes the current policy and stops decaying the $\epsilon$. We record rewards only during the last 200 of the 400 time steps, to measure the steady-state of the system under the current policy.

## C. 4 Gradients

$$
\begin{aligned}
& \nabla_{w} \mathcal{L}(w, \theta)=E_{\boldsymbol{\pi}}\left[-\left(y_{t}-Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)\right) \nabla_{w} Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)\right. \\
& \left.+\lambda\left(Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, a_{t}\right)-\sum_{n} k^{n} Q_{\theta}^{n}\left(o_{t}^{n}, a_{t}^{n}\right)\right) \nabla_{w} Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)\right] \\
& =-E_{\boldsymbol{\pi}}\left[\left[R^{g}+\left.\gamma Q_{\hat{w}}^{\boldsymbol{\pi}}\left(s_{t+1}, \mathbf{a}_{t+1}\right)\right|_{\mathbf{a}_{t+1}=\left\{\operatorname{argmax}_{a^{n}} Q_{\hat{\theta}}\left(o_{t+1}^{n}, a^{n}\right)\right\}_{n}}\right.\right. \\
& \left.\left.-(1+\lambda) Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)+\lambda \sum_{n} k^{n} Q_{\theta}^{n}\left(o_{t}^{n}, a_{t}^{n}\right)\right] \nabla_{w} Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)\right]
\end{aligned}
$$

$$
\begin{aligned}
& \nabla_{\theta} \mathcal{L}(w, \theta)=-\mathbb{E}_{\boldsymbol{\pi}}\left[\frac{1}{N} \sum_{n=1}^{N}\left(y_{t}^{n}-Q_{\theta}^{n}\left(o_{t}^{n}, a_{t}^{n}\right)\right) \nabla_{\theta} Q_{\theta}^{n}\left(o^{n}, a^{n}\right)\right. \\
& \left.+\lambda\left(Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, a_{t}\right)-\sum_{m=1}^{N} k^{m} Q_{\theta}^{m}\left(o_{t}^{m}, a_{t}^{m}\right)\right) \nabla_{\theta} \sum_{n=1}^{N} k^{n} Q_{\theta}^{n}\left(o_{t}^{n}, a_{t}^{n}\right)\right] \\
& =-\mathbb{E}_{\boldsymbol{\pi}}\left[\sum _ { n = 1 } ^ { N } \left(\frac{1}{N}\left[R_{t}^{n}+\gamma \max _{\hat{a}^{n}} Q_{\hat{\theta}}^{n}\left(o_{t+1}^{n}, \hat{a}_{t}^{n}\right)-Q_{\theta}^{n}\left(o_{t}^{n}, a_{t}^{n}\right)\right]\right.\right. \\
& \left.\left.+\lambda k^{n}\left[Q_{w}^{\boldsymbol{\pi}}\left(s_{t}, \mathbf{a}_{t}\right)-\sum_{m=1}^{N} k^{m} Q_{\theta}^{m}\left(o_{t}^{m}, a_{t}^{m}\right)\right]\right) \nabla_{\theta} Q_{\theta}^{n}\left(o_{t}^{n}, a_{t}^{n}\right)\right]
\end{aligned}
$$


[^0]:    *Preprint. Work in progress

