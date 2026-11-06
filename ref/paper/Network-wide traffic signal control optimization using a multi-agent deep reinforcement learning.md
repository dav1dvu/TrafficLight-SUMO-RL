## Highlights

Network-wide Traffic Signal Control Optimization Using a Multiagent Deep Reinforcement Learning

Zhenning Li, Hao Yu, Guohui Zhang, Shangjia Dong, Chengzhong Xu

- A multi-agent reinforcement learning for adaptive traffic signal control optimization.
- Consider control unit at intersection as agent that can communicate with others through knowledge-sharing protocol.
- Proposed algorithm achieves consistent improvements over baselines on both simulated and real-world data.

# Network-wide Traffic Signal Control Optimization Using a Multi-agent Deep Reinforcement Learning 

Zhenning Li ${ }^{\mathrm{a}}$, Hao Yu ${ }^{\mathrm{b}, *}$, Guohui Zhang ${ }^{\mathrm{c}}$, Shangjia Dong ${ }^{\mathrm{d}}$, Chengzhong Xu ${ }^{\mathrm{a}}$<br>${ }^{a}$ State Key Laboratory of Internet of Things for Smart City, University of Macau<br>${ }^{b}$ School of Transportation, Southeast University<br>${ }^{c}$ Department of Civil and Environmental Engineering, University of Hawaii at Manoa<br>${ }^{d}$ Department of Civil and Environmental Engineering, University of Delaware


#### Abstract

Inefficient traffic control may cause numerous problems such as traffic congestion and energy waste. This paper proposes a novel multi-agent reinforcement learning method, named KS-DDPG (Knowledge Sharing Deep Deterministic Policy Gradient ) to achieve optimal control by enhancing the cooperation between traffic signals. By introducing the knowledge-sharing enabled communication protocol, each agent can access to the collective representation of the traffic environment collected by all agents. The proposed method is evaluated through two experiments respectively using synthetic and real-world datasets. The comparison with state-of-the-art reinforcement learning-based and conventional transportation methods demonstrate the proposed KS-DDPG has significant efficiency in controlling large-scale transportation networks and coping with fluctuations in traffic flow. In addition, the introduced communication mechanism has also been proven to speed up the convergence of the model without significantly increasing the computational burden.


Keywords:
Multi-agent reinforcement learning, Knowledge sharing, Adaptive traffic signal control, Deep learning, Transportation network

[^0]
## 1. Introduction

Traffic signal control is an efficient method of protecting traffic participants at intersections where multiple streams of traffic interact. Because of the capability of responding to fluctuating traffic demands, the adaptive traffic signal control (ATSC) system has been broadly implemented, and has attracted considerable interest in the research community [1]. By receiving and processing data from strategically placed sensors, the ATSC system works based on real-time traffic dynamics about travel demand, traffic conditions and performance measurements of the control logic, such as traffic volume, queue length, vehicle speed, and travel time [2]. Compared to the fixed-time control, ATSC has been proved to improve the quality of service that travelers experience on roadways, especially in busy urban areas, while reducing travel time by more than 10\% on average [3]. However, a malfunctioning ATSC system may bring about more serious congestion and even traffic accidents [4].

Numerous interdisciplinary approaches have been applied to improve the efficiency of ATSC in the past two decades, including but not limited to fuzzy logic [5], case-based reasoning [6], artificial neural networks [7], genetic algorithm [8], and immune network algorithm [9]. Among these approaches, reinforcement learning (RL), which takes sequential actions rooted in Markov Decision Process (MDP) with a rewarding or penalizing criterion, is a promising approach to optimize the ATSC system. It is a type of goal-oriented algorithm that learns how to achieve complex objectives in specific dimensions by learning from the experience. Different from conventional model-driven approaches that only work well under certain assumptions [10, 11] (e.g., deterministic arrival rate, unlimited road capacity), RL is able to learn how to achieve complex objectives in specific dimensions by learning from the experience of interacting with the environment. Therefore, it has the potential to solving the ATSC optimization problem without strong assumptions, and to learn good strategies directly from trials and errors [12] .

Let us take one of the most common settings for ATSC optimization using a single-agent RL framework in previous studies as an illustration [13]. As shown in Fig. 1, the control unit in an isolated intersection is treated as an agent, and interacts with the traffic environment in a closed-loop MDP. The control policy is obtained by mapping from the traffic states (e.g., waiting time, queue length, total delay, etc.) to the corresponding optimal control actions (e.g., phase shift, cycle length change, green time extension, etc.).

![](https://cdn.mathpix.com/cropped/dda1ef20-3795-489f-af31-fa73cde06c4d-04.jpg?height=570&width=1342&top_left_y=457&top_left_x=387)
Figure 1: Reinforcement Learning Framework for Traffic Light Control

The agent iteratively receives a feedback reward for actions taken and adjusts the policy until it converges to the optimal control results. During the decision process, the policy that the agent takes combines both exploitation of already learned policies and exploration of new policies that never met before. Studies using similar RL frameworks to manipulate ATSC are not rare in the last two decades and have provided beneficial references for research [14, 15, 16, 17, 18]. For instance, a single-agent model-free Q-learning algorithm was developed for optimizing signal timing in a single intersection [14].In this study, the authors used queue length as the state representation and accumulative delay between two action cycles as the reward. The comparison between the algorithm and the fixed-time control strategy under different traffic flows demonstrated the advantages of the RL-based method in dealing with fluctuating traffic flow demand. Single-agent SARSA-based algorithms using similar state-action-reward settings were also widely implemented in previous studies to solve the ATSC optimization problem of isolated intersections [19, 20, 21].

However, many additional challenges arise when extending such a singleagent RL to a multi-agent system such as ATSC in a transportation network with multiple interacting intersections. First, in the commonly used centralized learning scheme, different agents are represented by a single agent and collaboratively executed towards a joint policy. The foremost drawback of this structure is that as the number of agents increases, the input size increases linearly, while the output joint policy space grows exponentially,
making it difficult to tackle the network-wide ATSC optimization problem, especially in a large network. For instance, in the work of [22], they trained one centralized agent to determine the joint actions for all intersections in the network. However, this approach did not perform as well as expected due to the dimension curse of action space. In addition, in this kind of centralized optimization framework, collecting and processing information must be repeated to some extent, therefore it may face stability issues during deployment. Further complications of the exploration-exploitation dilemma also arise due to the presence of multiple intersections. The explorationexploitation trade-off requires online RL algorithms that balance between the exploitation of the agent's current knowledge with exploratory information gathering actions taken to improve that knowledge [23]. Agents have to not only explore information about the environment, but also the information from other control units in order to adapt to their behaviors. However, too much exploration can undermine the stability of other agents and affect the efficiency of the algorithm, making it more difficult to explore the agent's learning tasks. While in a decentralized structure, since multiple control units need to interact with each other during the optimization, therefore, the property in an MDP that the reward distribution and dynamics need to be stationary is violated as the reward received by an agent also depends on other agents' actions [24]. This issue, known as the moving-target problem, i.e., the best policy changes as the other agents' policies change, eliminates convergence guarantees and introduces extra learning instabilities. It becomes more troublesome, as our environment is characterized by a partially observable feature, that is, the agent cannot fully access the entire state space, and coordination is essential [25]. In an ATSC system, the need for coordination comes from the fact that the environmental impact of any agent's actions also depends on actions taken by other agents. Therefore, each agent's action must be consistent with others in order to achieve their expected results, e.g., minimizing network-wide delay, maximizing total throughput, etc.

In order to mitigate these issues, many previous studies have adopted various independently modeling RL frameworks, in which they treated each intersection as one agent and trained them separately [26, 27, 28]. For instance, [29] developed three RL-based ATSC optimization algorithms and compared the control performance of them with a fixed-time control via experiments designed in a simple 3×3 grid network with uniform traffic flow. In their settings, each RL agent is responsible for controlling the light sequences of a single junction and can only observe the traffic state on the
lanes directly connecting with the intersection. It should be noted that many early attempts like this work did not fully take advantage of communication protocols between different agents, and they assumed the agent can only adapt to its private observations accordingly without considering any other parts of the entire environment [30]. In some simple scenarios (such as small synthetic network and arterial network), this processing method has been proven to have acceptable performance [31, 32]. However, when the network becomes more complex, the non-stationary problem can no longer be neglected. Previous studies have found that if there is no communication or coordination mechanism among agents, the learning process usually lasts significantly longer than expected, or even is unable to converge to stationary policies [33]. The underlying reason for this situation is that the agent is unable to timely respond and adapt to the environment change before the environment has already changed again.

A recently proposed algorithm, named Multi-Agent Deep Deterministic Policy Gradient (MADDPG) [34], is a trending state-of-the-art multi-agent $R L$ paradigm and could partially address the above-mentioned problems encountered by single-agent RLs. This algorithm is enlightened of the actorcritic algorithm [35] in which each agent has an actor to select actions and a critic to evaluate them. MADDPG utilizes a centralized learning and decentralized execution paradigm where a group of agents can be trained simultaneously by applying a centralized method. In addition, this approach can address the emergence of environment non-stationary and has been shown to perform well in a variety of mixed competitive and cooperative environments [36, 37]. However, MADDPG is still not the ideal panacea for our problem. First, as the studied network-wide ATSC optimization is a partially observable and sequential multi-agent decision-making problem, each agent is unable to observe the underlying Markov state. Taking into account the fact that traffic traverses the network from one intersection to another, cooperation among intersections is essential to help the agent have a better understanding of the entire environment. Based on the engineering experience, it is quite common that a well-functioning phase setting at this intersection without considering the state of the entire traffic environment may lead to significant congestion at other intersections after a period of time. In addition, if each agent only takes its optimal actions based on its own observation, in order to adapt to fluctuating traffic flows, the agent may need to constantly shift its phase setting, which may, unfortunately, result in the control system being less robust and effective. Numerous stud-
ies have also proven that considering cooperation during ATSC optimization could reduce phase adjustment times and achieve better control performance (e.g., larger average speed, less delay, etc.) [12, 15, 38]. Since intersections are able to interact, developing an efficient communication protocol to allow agents to share their observations with others may be a promising way to achieve cooperation and collaboration among traffic signals. However, under the MADDPG framework, agents can only share each other's actions and observations during training through the critics, and there are no means to develop an explicit form of communication through their experiences.

In order to address all the aforementioned issues, based on the MADDPG framework, we further propose a novitiate multi-agent RL algorithm allowing agents to efficiently communicate, named KS-DDPG (Knowledge Sharing-Deep Deterministic Policy Gradient). In our setting, communication among agents is realized via a carefully-designed knowledge sharing mechanism. The knowledge that represents the collective understanding of the environment by all agents is stored in the shared knowledge container. It is a highly compact vector with a pre-defined capacity and is constantly updated condition of the local observation history of each agent during the modeling process through non-linear gating-based operations. With the knowledge sharing mechanism, each agent could capture relevant aspects of the environment, and interpret and reconstruct the shared knowledge in its own way. The agent makes its decision based on not only its private observation but also its unique understanding of the shared knowledge obtained via the communication protocol. As far as we are aware, this is the first paper using such techniques. The remainder of this paper is organized as follows. Section 2 reviews related work on MDP and reinforcement learning. Section 3 presents the formalization of the problem setup, the details of the proposed method, and the description of the learning process. In Section 4, the proposed method is evaluated by a grid simulated network and a real-world traffic network in Montgomery County, Maryland, respectively. Section 5 summarizes this paper and discusses future research directions.

## 2. Related Work

In this section, we will introduce concepts and terminology that are related to our work, including MDP, classical reinforcement learning algorithms, and the MADDPG algorithm, respectively.

### 2.1. Multi-agent Extension of Markov Decision Process

The network-wide ATSC optimization problem can be described as a Partially Observable Markov Decision Process (POMDP) with $N$ interacting agents (Littman, 1994). This formulation assumes a set of state, $\mathcal{S}$, containing all the states characterizing the environment; a set of actions $\mathcal{A}=\left\{\mathcal{A}_{1}, \ldots, \mathcal{A}_{N}\right\}$ where each $\mathcal{A}_{i}$ is a set of possible actions for the $i^{\text {th }}$ agent; and a set of observations $O=\left\{O_{1}, \ldots, O_{N}\right\}$, one for each agent in the environment. Each $\mathbf{o}_{i}$ in $\mathcal{O}_{i}$ indicates a partial characterization of the current state and is private for the agent. State transitions are controlled by the current state and one action from each agent: $\mathcal{T}: \mathcal{S} \times \mathcal{A}_{1} \times \ldots \times \mathcal{A}_{N} \mapsto \mathcal{S}$, $i=1, \ldots, N$. Each agent also has an associated reward function based on the joint actions, $r_{i}: \mathcal{S} \times \mathcal{A}_{1} \times \ldots \times \mathcal{A}_{N} \mapsto \mathbb{R}, i=1, \ldots, N$. The joint policy is given by $\pi:=\left(\pi_{\theta_{1}}, \ldots, \pi_{\theta_{N}}\right) \subset \Pi$. Because the rewards of the agents depend on the joint policy, the return for each agent is denoted as follows:

$$
R_{i}^{\pi}(\mathcal{S})=E\left(\sum_{k=0}^{\infty} \gamma^{k} r_{i, k+1} \mid s_{0} \in \mathcal{S}, \pi\right)
$$

where $\gamma$ is discount factor of future rewards, $s_{0}$ is the initial state.

### 2.2. Q-learning Algorithms

Q-learning is a classical RL method that fits the Q-function with a parametric model $Q_{\theta}$. The action-value function in Q-learning for policy $\boldsymbol{\pi}$ is given as $Q^{\pi}(s, a)=\mathbb{E}\left[R \mid s^{t}=s, a^{t}=a\right]$. This Q function can be recursively rewritten as $Q^{\pi}(s, a)=\mathbb{E}_{s^{\prime}}\left[r(s, a)+\gamma \mathbb{E}_{a^{\prime} \sim \pi}\left[Q^{\pi}\left(s^{\prime}, a^{\prime}\right)\right]\right]$. On the other hand, deep Q-networks (DQN) learns the action-value function $Q^{*}$ corresponding to the optimal policy by minimizing the loss:

$$
\mathcal{L}(\theta)=\mathbb{E}_{s, a, r, s^{\prime}}\left[\left(Q^{*}(s, a \mid \theta)-y\right)^{2}\right], \text { where } y=r+\gamma \max _{a^{\prime}} \bar{Q}^{*}\left(s^{\prime}, a^{\prime}\right)
$$

where $\bar{Q}$ is a target Q function whose parameters are intermittently updated with the latest $\theta$, which helps to stabilize learning.

### 2.3. Policy Gradient Algorithms

The major idea of policy gradient (PG) algorithms is to directly adjust the parameters $\theta$ of the policy in order to maximize the objective $J(\theta)=$
$\mathbb{E}_{S \sim p^{\boldsymbol{\pi}}, a \sim \boldsymbol{\pi}_{\theta}}[R]$ by taking steps in the direction of $\nabla_{\theta} J(\theta)$. Using the Q function defined previously, the gradient of the policy can be written as:

$$
\nabla_{\theta} J(\theta)=\mathbb{E}_{s \sim p^{\pi}, a \sim \boldsymbol{\pi}_{\theta}}\left[\nabla_{\theta} \log \boldsymbol{\pi}_{\theta}(a \mid s) Q^{\pi}(s, a)\right]
$$

where $p^{\boldsymbol{\pi}}$ is the state distribution. There are several methods to estimate $Q^{\pi}$, resulting in different practical algorithms, for instance, REINFORCE [39], actor-critic [35], etc. Specifically, the actor-critic algorithm uses an approximation, $Q_{\varpi}(s, a)$, to estimate the true action-value function $Q^{\pi}(s, a)$.

A recent extension of the policy gradient framework using deterministic policies $\mu_{\theta}: \mathcal{S} \mapsto \mathcal{A}$, named deterministic policy gradient (DPG), combined the benefits of DQN and actor-critic algorithms [40]. In particular, if the action space $\mathcal{A}$ and the policy $\boldsymbol{\mu}$ are continuous (then the Q-function is presumed to be differentiable with respect to the action argument), the gradient of the objective $J(\theta)=\mathbb{E}_{s \sim p^{\mu}}[R(s, a)]$ can be rewritten as:

$$
\nabla_{\theta} J(\theta)=\mathbb{E}_{s \sim \mathcal{D}}\left[\left.\nabla_{\theta} \boldsymbol{\mu}_{\theta}(a \mid s) \nabla_{a} Q^{\mu}(s, a)\right|_{a=\mu_{\theta}(s)}\right]
$$

One of the major advantages of DPGs is that although stochastic policy gradients are integrated into both state and action spaces, DPGs are only integrated over the state space, requiring fewer samples in problems with large action spaces. Previous studies have shown that DPG greatly improves the stochastic policy gradient equivalence in high-dimensional continuous control problems [40].

### 2.4. Multi-Agent Deep Deterministic Policy Gradient Algorithm

In the article of [34], the authors proposed a multi-agent extension of the actor-critic policy gradient methods where the critic is augmented with extra information about the policies of other agents. More specifically, in the game with $N$ agents, let $\boldsymbol{\mu}_{i}$ be the set of continuous policies with respect to parameters $\boldsymbol{\theta}_{i}$. Then, the gradient of the expected return for agent $i$ is equal to

$$
\nabla_{\theta_{i}} J\left(\mu_{i}\right)=\mathbb{E}_{x, a \sim \mathcal{D}}\left[\left.\nabla_{\theta i} \boldsymbol{\mu}_{i}\left(a_{i} \mid o_{i}\right) \nabla_{a_{i}} Q_{i}^{\mu}\left(x, a_{1}, \ldots, a_{N}\right)\right|_{a_{i}=\boldsymbol{\mu}_{i}\left(o_{i}\right)}\right]
$$

where $Q_{i}^{\mu}\left(x, a_{1}, \ldots, a_{N}\right)$ is the centralized action-value function that takes as input of all agents and state information $x$, and outputs the Q-value for agent $i . \mathcal{D}$ is the experience reply buffer and contains the element of
$\left(x, x^{\prime}, a_{1}, \ldots, a_{N}, r_{1}, \ldots, r_{N}\right)$, which keeps a memory of previous actionreward pairs and train the network with samples. Furthermore, $Q_{i}^{\mu}$ is updated as:

$$
\mathcal{L}\left(\theta_{i}\right)=\mathbb{E}_{\mathbf{x}, a, r, \mathbf{x}^{\prime} \sim \mathcal{D}}\left[\left(Q_{i}^{\mu}\left(x, a_{1}, \ldots, a_{N}\right)-y\right)^{2}\right]
$$

where $y$ is the expected return computed by target network, and is equals to

$$
y=r_{i}+\left.\gamma Q_{i}^{\mu^{\prime}}\left(\mathrm{x}^{\prime}, a_{1}^{\prime}, \ldots, a_{N}^{\prime}\right)\right|_{a_{j}^{\prime}=\mu_{j}^{\prime}\left(o_{j}\right)}
$$

where $\boldsymbol{\mu}^{\prime}=\left\{\boldsymbol{\mu}_{\theta_{1}^{\prime}}, \ldots, \boldsymbol{\mu}_{\theta_{N}^{\prime}}\right\}$ is the set of target policies with delayed parameters $\theta_{i}^{\prime}$.

## 3. Methodology

### 3.1. Problem Statement

We consider a road network with $N(N>1)$ signalized intersections, and adopt a multi-agent extension of partially observable Markov decision process characterized by the components $\langle\mathcal{S}, \mathcal{O}, \mathcal{A}, \mathcal{P}, r, \pi, \gamma\rangle$ as mentioned in Section 2.1. More specifically, we assume that each intersection is controlled with a control unit that is able to adapt its phase setting based on the traffic patterns or human inputs. Traffic sensors are implemented at each lane of each intersection and are able to automatically collect real-time traffic data and send them to the nearest control unit. A novel knowledge-sharing mechanism enabled reinforcement learning approach is proposed to solve the networkwide ATSC optimization problem. Through the proposed knowledge-sharing framework, each agent is able to explicitly capture relevant traffic state of the system observed by other agents (i.e., control units), and therefore could simultaneously learn from both its private observations and the collectively learned representation of the system that accumulates through experiences coming from others to optimize its policy. The agent can also interpret the shared knowledge in its own unique way as needed to optimize its policy. In addition, this knowledge-sharing mechanism is designed to be used in both training and execution.

### 3.2. Knowledge Sharing Architecture

As aforementioned, a knowledge-sharing mechanism is proposed as the communication protocol for the agent to share and utilize its understanding
of its and others' observations. A centralized knowledge container $C$ is designed to store the collective knowledge $\mathbf{k} \in \mathbb{R}^{1 \times K}$ that progressively collected by all agents as they interact. k is a highly compact vector and represents the collective understanding of the environment by all agents. Each agent has its own way to interpret it and rebuild it. When making a decision, the agents need to taking both its private observation but also its own comprehension of the collective knowledge k into account via the help of the communication protocol. As presented in Fig. 2, each agent needs to first execute an Observation Embedding operation to encode its private observation into a latent space. Then, prior to taking an action, the agent has to execute an Knowledge Obtaining operation in order to access the knowledge container, and initially retrieve and interpret the knowledge stored in it. After obtaining the knowledge, the agent will perform a Knowledge Updating operation, and update the current knowledge content based on its own observations. During training, these operations are learned without imposing any prior constraints on the nature of the collective knowledge. Whilst in the execution process, the agents use the communication protocol that they have learned to obtain and update the knowledge over the whole episode. In order to build a trainable end-to-end model, we use deep neural networks as function approximators for policies, and use learnable gated functions to facilitate each agent's interactions with the knowledge. The details of these operations are introduced and discussed below. In order to make the description more concise, time-related subscripts in the formulas will be omitted once there is no ambiguity.

![](https://cdn.mathpix.com/cropped/dda1ef20-3795-489f-af31-fa73cde06c4d-11.jpg?height=514&width=1292&top_left_y=1683&top_left_x=414)
Figure 2: Flowchart of knowledge-sharing

I. Observation Embedding. At time $t$, the up-to-date $n$-dimensional private observations received by agent $i$, i.e., the traffic volume on each entrance lane and the current phase at the $i$-th intersection, $\mathbf{o}_{i}$, are mapped on to an embedding latent space $\mathbf{M}_{i}^{\text {ENC }} \in \mathbb{R}^{1 \times m}$, through a multi-layer perceptron:

$$
\mathbf{M}_{i}^{E N C}=\operatorname{Embed}\left(\mathbf{o}_{i}\right)=\operatorname{ReLU}\left(\mathbf{o}_{i} \mathbf{W}_{i, o M}+\mathbf{b}_{i, M}\right)
$$

where $\mathbf{W}_{i, o M} \in \mathbb{R}^{n \times m}$ and $\mathbf{b}_{i, M} \in \mathbb{R}^{1 \times m}$ are the weight matrix and the bias vector to learn, and ReLU represents the ReLU activation function. The second element of the subscript of $\mathbf{W}_{i, o M}$ indicates that the vector is related to the observation o and the embedding result $\mathbf{M}^{\text {ENC }}$. Similarly, the $M$ in the subscript of $\mathbf{b}_{i, M}$ implies this vector is related to $\mathbf{M}^{E N C}$. The following formulas will also use this notation method. The embedding $\mathbf{M}_{i}^{\text {ENC }}$ represents latent state of the current traffic condition at the $i$-th intersection, and plays a fundamental role in selecting new actions and in the following knowledge obtaining and updating phases.
II. Knowledge Obtaining. This obtaining operation is performed after the encoding operation and allows the agent to acquire and comprehend the collective knowledge k previously captured by other agents. By interpreting this knowledge content, the agent has access to what others have learned. The intuition behind this setting is that for the intersections in the network, some of them may have strong correlations, i.e., some traffic patterns always travel through them in a sequence; while others have limited interactions since only a few travelers are likely to choose the routes that consist of them conjointly. Therefore, taking observations obtained by other agents into account may have significant favorable impacts on the agent's control performance when making decisions. Instead of gathering all historical observations of others, we use an update gate and reset gate mechanism inspired by Gated Recurrent Unit (GRU) [41] to let the agent itself decides what data in the collective knowledge is kept or threw away. Therefore, compared to fully communicating, this operation could remarkably enhance the execution efficiency.

Let the vector $\mathbf{r}_{i} \in \mathbb{R}^{1 \times K}$ denote the knowledge content that the agent $i$ decides to obtain at time $t$, then the update gate vector $\mathbf{z}_{i} \in \mathbb{R}^{1 \times K}$ that helps the model determine how much of the past knowledge (from previous time steps) needs to be passed along to the future can be written as

$$
\mathbf{z}_{i}=\sigma_{g}\left(\mathbf{M}_{i}^{E N C} \mathbf{W}_{i, M z}+\mathbf{k} \mathbf{W}_{i, k z}+\mathbf{b}_{i, z}\right)
$$

where k is the knowledge content already stored in the container, $\mathbf{W}_{i, M z} \in$ $\mathbb{R}^{m \times K}$ and $\mathbf{W}_{i, k z} \in \mathbb{R}^{K \times K}$ are the weights to be learned, $\mathbf{b}_{i, z} \in \mathbb{R}^{1 \times K}$ is the bias term, and $\sigma_{g}$ is the sigmoid activation function to squash the result between 0 and 1.

Essentially, the reset gate vector $\mathbf{l}_{i} \in \mathbb{R}^{1 \times K}$ is used from the model to decide how much past knowledge to forget. To calculate it, we use a similar formula like that in Eq. 9 :

$$
\mathbf{l}_{i}=\sigma_{g}\left(\mathbf{M}_{i}^{E N C} \mathbf{W}_{i, M l}+\mathbf{k} \mathbf{W}_{i, k l}+\mathbf{b}_{i, l}\right)
$$

where $\mathbf{W}_{i, M l} \in \mathbb{R}^{m \times K}$ and $\mathbf{W}_{i, k l} \in \mathbb{R}^{K \times K}$ are also learnable weight matrices, and $\mathbf{b}_{i, l} \in \mathbb{R}^{1 \times K}$ is the bias term. Assuming $\tilde{\mathbf{r}}_{i} \in \mathbb{R}^{1 \times K}$ is the candidate knowledge obtaining vector, and its calculation method is as follows:

$$
\tilde{\mathbf{r}}_{i}=\tanh \left(\mathbf{M}_{i}^{E N C} \mathbf{W}_{i, M k}+\mathbf{l}_{i} \odot\left(\mathbf{k} \mathbf{W}_{i, k k}\right)+\mathbf{b}_{i, k}\right)
$$

where ⊙ is the Hadamard (element-wise) product operator between two vectors, tanh is the activation function and is applied to every element of its input. Here we use a nonlinearity in the form of tanh to ensure that the values in $\tilde{\mathbf{r}}_{i}$ remain in the interval (-1, 1). The result is a candidate since we still need to consider the action of the update gate. Therefore, at the last step, we incorporate the effect of the update gate $\mathbf{z}_{i}$. This determines the extent to which the final knowledge content $\left(\mathbf{r}_{i}\right)$ obtained by agent $i$ at time $t$ is just that already exists in the container(k) and by how much the new candidate knowledge $\left(\tilde{\mathbf{r}}_{i}\right)$ is used. The update gate $\mathbf{z}_{i}$ can be used for this purpose, simply by taking elementwise convex combinations between $\tilde{\mathbf{r}}_{i}$ and $\mathbf{z}_{i}$, that is,

$$
\mathbf{r}_{i}=\mathbf{z}_{i} \odot \mathbf{k}+\left(1-\mathbf{z}_{i}\right) \odot \tilde{\mathbf{r}}_{i}
$$

The knowledge obtaining operation can be further summarized as Fig. 3. We use a single pole single throw switch to represent the effect of the reset gate, and a single pole double throw switch to demonstrate the effect of the update gate. When $\mathbf{l}_{i}$ equals to 0 , indicating there are no impacts of previous knowledge on the current knowledge content; otherwise, the impacts exist. It should also be noteworthy that when $\mathbf{z}_{i}$ equals to 0 and $\mathbf{l}_{i}$ equals to 1 , this operation degenerates into a standard RNN. In summary, the reset and update gates help the agent capture short-term and long-term dependencies in sequences respectively. All the weights and bias vectors in this operation are learnable and agent-specific, indicating that each agent is able to interpret the knowledge in its own unique way.

![](https://cdn.mathpix.com/cropped/dda1ef20-3795-489f-af31-fa73cde06c4d-14.jpg?height=391&width=1217&top_left_y=430&top_left_x=452)
Figure 3: A Brief Summary of Knowledge Obtaining Operation

III. Knowledge Updating. In the updating phase, we also use a GRU based operation to let the agent itself decides what in its observations should be updated and what to discarded. Assuming the agent first generates a candidate knowledge updating content, $\widehat{\mathbf{k}}_{i} \in \mathbb{R}^{1 \times K}$, which depends on its own observations and the stored knowledge through a non-linear mapping, that is,

$$
\widehat{\mathbf{k}}_{i}=\tanh \left(\mathbf{M}_{i}^{E N C} \mathbf{W}_{i, M \widehat{k}}+\mathbf{p}_{i} \odot\left(\mathbf{k} \mathbf{W}_{i, k \widehat{k}}\right)+\mathbf{b}_{i, \widehat{k}}\right)
$$

where $\mathbf{W}_{i, M \widehat{k}} \in \mathbb{R}^{m \times K}$ and $\mathbf{W}_{i, k \widehat{k}} \in \mathbb{R}^{K \times K}$ are weights to learn, $\mathbf{b}_{i, \widehat{k}} \in \mathbb{R}^{1 \times K}$ is the bias vector, and $\mathbf{p}_{i} \in \mathbb{R}^{1 \times K}$ is the reset gate which is similar to Eq. 10, and can be further written as

$$
\mathbf{p}_{i}=\sigma_{g}\left(\mathbf{M}_{i}^{E N C} \mathbf{W}_{i, M p}+\mathbf{k} \mathbf{W}_{i, k p}+\mathbf{b}_{i, p}\right)
$$

where $\mathbf{W}_{i, M p} \in \mathbb{R}^{m \times K}$ and $\mathbf{W}_{i, k p} \in \mathbb{R}^{K \times K}$ are learnable weight matrices, and $\mathbf{b}_{i, \widehat{k}} \in \mathbb{R}^{1 \times K}$ is the bias vector.

Following Eq. 9, we can have the update gate $\mathbf{q}_{i} \in \mathbb{R}^{1 \times K}$ as

$$
\mathbf{q}_{i}=\sigma_{g}\left(\mathbf{M}_{i}^{E N C} \mathbf{W}_{i, M q}+\mathbf{k} \mathbf{W}_{i, k q}+\mathbf{b}_{i, q}\right)
$$

where $\mathbf{W}_{i, M q} \in \mathbb{R}^{m \times K}, \mathbf{W}_{i, k q} \in \mathbb{R}^{K \times K}$ and $\mathbf{b}_{i, q} \in \mathbb{R}^{1 \times K}$ are learnable weight metrics and bias vector, respectively.

Agent $i$ then finally generates an updated knowledge $\check{\mathbf{k}}_{i}$ as a weighted combination based on its current observations and previous knowledge k, as follows:

$$
\check{\mathbf{k}}_{i}=\mathbf{q}_{i} \odot \mathbf{k}+\left(1-\mathbf{q}_{i}\right) \odot \widehat{\mathbf{k}}_{i}
$$

The updated knowledge $\check{\mathbf{k}}_{i}$ is stored in the container $\mathcal{C}$ as $\mathbf{k}$ and made accessible to all the agents. At each time step, agents sequentially obtain and update the content of knowledge using above procedures.
IV. Action Selector. Once the agent completing both obtaining and updating operations, it can develop its action, $a_{i}$ which depends on its current encoding of its observations $\mathbf{M}_{i}^{\text {ENC }}$, its own interpretation of the current knowledge content $\mathbf{r}_{i}$ and its updated version $\check{\mathbf{k}}_{i}$, that is

$$
a_{i}=\phi_{\theta_{i}^{a}}^{A C T}\left(\mathbf{M}_{i}^{E N C}, \mathbf{r}_{i}, \check{\mathbf{k}}_{i}\right)
$$

where $\phi_{\theta_{i}^{a}}^{A C T}$ is a neural network parameterized by $\theta_{i}^{a}$. Therefore, the resulting policy function can be further written as a composition of functions:

$$
\boldsymbol{\mu}_{\theta_{i}}\left(\mathbf{o}_{i}, \mathbf{k}\right)=\varphi_{\theta_{i}^{a}}^{A C T}\left(\mathbf{M}_{i}^{E N C}\left(\mathbf{o}_{i}\right), \mathbf{r}_{i}\left(\mathbf{o}_{i}, \mathbf{k}\right), \check{\mathbf{k}}_{i}\left(\mathbf{o}_{i}, \mathbf{k}\right)\right)
$$

in which $\theta_{i}$ contains all the relevant parameters from the encoding, obtaining, and updating phases.

![](https://cdn.mathpix.com/cropped/dda1ef20-3795-489f-af31-fa73cde06c4d-15.jpg?height=862&width=1231&top_left_y=1188&top_left_x=443)
Figure 4: Framework of KS-DDPG algorithm

### 3.3. Learning Algorithm

All agent-specific policy parameters, i.e., $\theta_{i}$, are learned end-to-end. Inspired by the MADDPG algorithm introduced in Section 2.4, an actor-critic
model enables knowledge sharing within a centralized learning and decentralized execution framework is adopted. The framework of the proposed KS-DDPG algorithm is presented in Fig. 4. In actor-critic models, the actor is used to select actions, while the critic is used to evaluate the actor's actions and provide feedback. Since the input of the policy of our model (as described in Eq. 18) is $\left(\mathbf{o}_{i}, \mathbf{k}\right)$, we therefore use Eq. 5 to rewrite the gradient of the expected return for agent $i$ as

$$
\nabla_{\theta_{i}} J\left(\boldsymbol{\mu}_{\theta_{i}}\right)=\mathbb{E}_{\mathbf{x}, a, \mathbf{k} \sim \mathcal{D}}\left[\left.\nabla_{\theta_{i}} \boldsymbol{\mu}_{\theta_{i}}\left(\mathbf{o}_{i}, \mathbf{k}\right) \nabla_{a_{i}} Q^{\mu_{\theta_{i}}}\left(\mathbf{x}, a_{1}, \ldots, a_{N}\right)\right|_{a_{i}=\boldsymbol{\mu}_{\theta_{i}}\left(\mathbf{o}_{i}, \mathbf{k}\right)}\right]
$$

where $\mathcal{D}$ is the replay buffer storing past experiences. It contains transitions in the form of $\left(\mathbf{x}, \mathbf{x}^{\prime}, a_{1}, \ldots, a_{N}, \mathbf{k}, r_{1}, \ldots, r_{N}\right)$. $Q^{\boldsymbol{\mu}_{\theta_{i}}}$ is updated according to Eqs. 6 and 7. The detailed pseudo-code of the learning and execution procedure is presented in Algorithm 1.

```
Algorithm 1 KS-DDPG Algorithm for \(N\) Interacting Agents
    Initialize actors \(\left(\boldsymbol{\mu}_{\theta_{1}}, \ldots, \boldsymbol{\mu}_{\theta_{N}}\right)\) and critics networks \(\left(Q_{\theta_{1}}, \ldots, Q_{\theta_{N}}\right)\)
    Initialize actor target networks \(\left(\boldsymbol{\mu}_{\theta_{1}}^{\prime}, \ldots, \boldsymbol{\mu}_{\theta_{N}}^{\prime}\right)\) and critic target networks
    \(\left(Q_{\theta_{1}}^{\prime}, \ldots, Q_{\theta_{N}}^{\prime}\right)\)
    Initialize replay buffer \(\mathcal{D}\)
    for episode \(=1\) to \(E\) do
        Initialize a random process \(\mathcal{N}\) for action exploration
        Initialize knowledge container \(\mathcal{C}\), and receive initial state x
        for \(t=1\) to max episode length do
            for agent \(i=1\) to \(N\) do
                Receive observation \(\mathbf{o}_{i}\) and the collective knowledge k
                Set \(\mathbf{k}_{i}=\mathbf{k}\)
                Generate knowledge encoding vector \(\mathbf{M}_{i}^{\text {ENC }}\) using Eq. 8
                Generate knowledge obtaining vector \(\mathbf{r}_{i}\) using Eq. 12
                Generate knowledge updating vector \(\check{\mathbf{k}}_{i}\) using Eq. 16
                Store the new knowledge in the container \(\mathbf{k} \leftarrow \mathfrak{k}_{i}\)
                Generate new time dependent noise instance \(\mathcal{N}_{t}\)
                Select action \(a_{i}\) using Eq. 17
            end for
            Set \(\mathbf{x}=\left(\mathbf{o}_{1}, \ldots, \mathbf{o}_{N}\right)\) and \(\boldsymbol{\Phi}=\left(\mathbf{k}_{1}, \ldots, \mathbf{k}_{N}\right)\)
            Execute actions \(\mathbf{a}=\left(a_{1}, \ldots, a_{N}\right)\), observe rewards \(r\) and next state
            x'
            Store ( \(\mathbf{x}, \mathbf{x}^{\prime}, \mathbf{a}, \boldsymbol{\Phi}, r\) ) in replay buffer \(\mathcal{D}\)
```

```
end for
for agent \(i=1\) to \(N\) do
    Sample a random minibatch \(\Theta\) of \(S\) samples \(\left(\mathbf{x}, \mathbf{x}^{\prime}, \mathbf{a}, \boldsymbol{\Phi}, r\right)\) from \(\mathcal{D}\)
    Set \(y=r_{i}+\left.\gamma Q^{\mu_{\theta_{i}}^{\prime}}\left(\mathbf{x}^{\prime}, a_{1}^{\prime}, \ldots, a_{N}^{\prime}\right)\right|_{a_{j}^{\prime}=\boldsymbol{\mu}_{\theta_{j}}^{\prime}\left(\mathbf{o}_{j}, \mathbf{k}_{j}\right)}\)
    Update critic by minimizing the loss:
    \(\mathcal{L}\left(\theta_{i}\right)=\frac{1}{S} \sum_{(\mathbf{x}, \mathbf{x}, \mathbf{a}, \mathbf{\Phi}, r) \in \Theta}\left(y-Q^{\boldsymbol{\mu}_{\theta_{i}}}\left(\mathbf{x}, a_{1}, \ldots, a_{N}\right)\right)^{2}\)
    Update actor using the sampled policy gradient:
    \(\nabla_{\theta_{i}} J \approx \frac{1}{S} \sum_{\left(\mathbf{x}, \mathbf{x}^{\prime}, \mathbf{a}, \mathbf{\Phi}, r\right) \in \Theta}\left(\left.\nabla_{\theta_{i}} \boldsymbol{\mu}_{\theta_{i}}\left(\mathbf{o}_{i}, \mathbf{k}\right) \nabla_{a_{i}} Q_{i}^{\boldsymbol{\mu}_{\theta_{i}}}\left(\mathbf{x}, a_{1}, \ldots, a_{i}, \ldots, a_{N}\right)\right|_{a_{i}=\boldsymbol{\mu}_{\theta_{i}}\left(\mathbf{o}_{i}, \mathbf{k}_{i}\right)}\right)\)
end for
Update target network parameters for each agent \(i\) :
    \(\theta_{i}^{\prime}=\tau \theta_{i}+(1-\tau) \theta_{i}^{\prime}\)
end for
```

As illustrated in Algorithm 1, only the learned actors are used to make decisions and select actions during execution. Each agent takes its action successively. The agent receives its private observations, obtains the knowledge stores in $\mathcal{C}$, generates a new version of the knowledge, stores it back into $\mathcal{C}$ and selects its action $a_{i}$ using $\boldsymbol{\mu}_{\theta_{i}}$. The policy of the next agent is then driven by the update $\mathcal{C}$. An experience replay buffer contains the tuples $\left(\mathbf{x}, \mathbf{x}^{\prime}, \mathbf{a}, \boldsymbol{\Phi}, r\right)$ is adpoted to record experiences of all agents. By minimizing the loss function $\mathcal{L}\left(\theta_{i}\right)$, the model attempts to improve the estimate of the critic network which is used to improve the policy itself through update with the sampled policy gradient $\nabla_{\theta_{i}} J$.

### 3.4. Agent Design

State Space and Observation Space. We assume that at time $t$ agent $i$ can only observe part of the system state $\mathbf{s}_{i} \in \mathcal{S}$ as its observation $\mathbf{o}_{i} \in \mathcal{O}$. Although sensing additional combinations of data from upstream and downstream may have more advantageous impacts on the control performance, the dramatically increased state space can readily result in an intractability
model. In order to limit the state space, two effortlessly collected elements, including the current phase and traffic volume in each entrance lane, were selected as key indicators to describe the state of the agent. The volume of a lane is defined as the number of vehicles on the lane, which equals the sum of queuing vehicles and moving vehicles on the entrance lane.
Set of Actions. Different action schemes have significant influences on traffic signal control strategies. In current ATSC systems, such as SCOOT and SCATS, there are several different control strategies, for instance, phase shift, phase length change, phase itself, etc., or a combination of some of the above. Undoubtedly, using a flexible candidate action set could considerably increase the action space as well as the computational burden. In contrast, fixing the phase structure and phase sequence during the optimization process may bring forth lags in timing plan updating, making it unable to respond to the traffic flow fluctuation. Therefore, this kind of control method is a responsive ATSC rather than a real-time ATSC.

![](https://cdn.mathpix.com/cropped/dda1ef20-3795-489f-af31-fa73cde06c4d-18.jpg?height=661&width=1339&top_left_y=1235&top_left_x=394)
Figure 5: Diagram of Candidate Actions in an Acyclic ATSC

In order to seek a balance between the benefits of flexible action setting and its impacts on the ease of problem handling, it is assumed that the cycle lengths are not fixed in this case, but can only be adjusted between the maximum and minimum limits to ensure practicality. As shown in Fig. 5, the agent accounts for a variable phasing sequence in an acyclic timing scheme with an unfixed cycle length and an unsettled phasing sequence.

More specifically, the control action is either to extend the current phase (i.e., choose the number of units of green extension) or to switch to any other phase, and consequently, some unnecessary phases may be skipped according to the fluctuations in traffic. In addition, each chosen phase is assumed to have a length limit with predetermined minimal green time, yellow time, and red time as the settings in engineering practice. It can be considered that it is desirable to limit the variability of consecutive cycles and ensure traffic safety, although some degradation of performance is likely.
Reward. Due to the complex spatial-temporal structure of traffic data, the reward should be spatially decomposable and can be easily measured after an action. Therefore, the reward of an agent is defined as the reduction of the average delay of vehicles at all entrance lanes associated with the control units, i.e., the difference between the average delays of two successive decision points. A positive value of the reward indicates that the delay is reduced by this value after executing the selected action; otherwise, this action results in an increase in the average delay.

## 4. Experiments

4.1. General Setups

![](https://cdn.mathpix.com/cropped/dda1ef20-3795-489f-af31-fa73cde06c4d-19.jpg?height=738&width=1380&top_left_y=1480&top_left_x=371)
Figure 6: Network Structures in Numerical Experiments (a)Grid (b) MoCo

The proposed KS-DDPG algorithm is evaluated in the Simulation of Urban MObility (SUMO) platform. SUMO is an open-source traffic simulation package designed by the Institute of Transportation Systems at the German Aerospace Center to handle large road networks and has already been widely used in transportation-related research [42]. SUMO was chosen because of its scalability as it includes an API called TraCI (Traffic Control Interface). TraCI allows users to query and modify the simulation status and extend the existing SUMO functionality. Finally, the OpenAI Gym which is a framework designed for the development and evaluation of reinforcement learning algorithms runs compatible with SUMO to set up a simulation environment [43].

The numerical experiments are carried out through two different networks: (1) Grid: a Manhattan-style virtual 10×10 grid network with the same signalized intersection structures; and (2) MoCo: a real-world network extracted from downtown Montgomery County, Maryland with heterogeneous intersections of both signalized and non-signalized ones. The detailed structures of the two networks are illustrated in Fig. 6. In addition, Table 1 presents the detailed information of lanes and phase combinations at each signalized intersection in both experiments.

Table 1: Information regarding signals under the control
| Experiment | Intersection ID | Lanes of Approaches | Legal Movement of Phases | Aberrations |
| :--- | :--- | :--- | :--- | :--- |
| Grid | All | NB:1*LTR <br> SB:1*LTR <br> WB:1*LTR <br> EB:1*LTR | NL+NT <br> SL+ST <br> WL+WT <br> EL+ET | Approaches: <br> NB: Northbound <br> SB: Southbound <br> WB: Westbound <br> EB: Eastbound <br> Movement of a Lane: <br> T: Through <br> L: Left turning <br> R: Right turning <br> Legal Movement of a Phase: <br> First digit: Approach <br> Second digit: <br> Turning Movement |
| MoCo | A | NB:1*L+1*TR | NL+NT |  |
|  |  |  |  |  |
|  |  |  |  |  |
|  | B | NB:1*LT+1*R | NL+NT |  |
|  |  |  |  |  |
|  | C | NB:1*T <br> WB:3*L+2*T <br> EB:2*T+1*R | NT <br> WL+WT <br> ET |  |
|  | D | NB:1*L+2*T+2*R <br> $\mathrm{SB}: 1^{*} \mathrm{~L}+1^{*} \mathrm{~T}+1^{*} \mathrm{TR}$ <br> WB:2*L+2*T+1*R <br> EB: $1^{*} \mathrm{~L}+1^{*} \mathrm{~T}+1^{*} \mathrm{TR}$ | NL+NT <br> SL+ST <br> WL+WT <br> EL+ET |  |
|  | E | NB:1*L+1*TR <br> SB:1*L+2*T+1*TR <br> WB:1*L+2*T+1*R <br> EB:1*LT+1*T+1*TR | NL+NT <br> SL+ST <br> WL+WT <br> EL+ET |  |
|  | F | NB:1*L+1*T+1*TR <br> $\mathrm{SB}: 2^{*} \mathrm{~L}+1^{*} \mathrm{~T}+1^{*} \mathrm{TR}$ <br> WB:1*LT <br> EB:1*L+1*TR | NL+NT <br> SL+ST <br> WL+WT <br> EL+ET |  |
|  | G | NB:2*L+1*TR <br> SB:1*LT+1*TR <br> WB:1*L+1*T+1*TR <br> EB:1*L+2*T+2*R | NL+NT <br> SL+ST <br> WL+WT <br> EL+ET |  |


Table 2: Basic Settings of Signalized Intersections
| Terms | Through | Left (if applicable) |
| :--- | :--- | :--- |
| Unit of Green Extension (s) | 2 | 2 |
| Minimum Green (s) | 15 | 5 |
| Maximum Green (s) | 60 | 25 |
| Yellow (s) |  | 3 |
| Red Clearance (s) |  | 3 |
| Cycle Length (s) |  | 50 to 120 |


In both experiments, all vehicles are set to be homogeneous. The carfollowing behavior is modeled with the Intelligent Driver Model [44], and the lane-changing behavior is modeled with the SUMO built-in dynamics models
[45]. The maximum speed of all vehicles is 50 mph, and the maximal acceleration and deceleration rates are 3.3 feet $/ s^{2}$ and 15 feet $/ s^{2}$, respectively. In the Grid experiment, traffic flows are generated according to Poisson distribution from the intermediate nodes at the edge of each direction and merge into the four corner nodes. The volume of each traffic flow is constant and equal to 750 pcu/h. The OD matrices are first randomly generated, and then stored and used without any other further changes in the subsequent experiment. In the MoCo experiment, in order to test the robustness and effectiveness of the proposed KS-DDPG algorithm, the traffic demand data consisting of both congestion generation and recovery processes are used as the input to simulate the recurrent congestion situation. The volume increased from almost 332 pcu/h/ln to 694 pcu/h/ln and then gradually recovered to 358 pcu/h/ln at the end of simulation time. The daily Origin-Destination (OD) matrices are extracted from the Montgomery-National Capital Park and Planning Commission, and the traffic volumes are obtained from the Maryland Department of Transportation and utilized to estimate the OD matrix from the raw daily OD matrices. For the unsignalized intersections, the default stop-sign control logic in SUMO is utilized. In addition, other basic settings of all signalized intersections in both experiments are listed in Table 2. The KS-DDPG algorithm is trained in episodes, and different random seeds are used for generating different training and evaluation episode, but the same seed is shared for the same episode. The KS-DDPG consists of two networks, i.e., the actor network and the critic network. The actor network receives the state and the obtained knowledge and outputs the actions. A one-layer network with $2^{9}$ units is used for observation embedding, and a one-layer network with $2^{8}$ units is used for actor selector. We used networks with three hidden layers ( $2^{10}, 2^{9}$ and $2^{8}$ units) for critics, and networks with two hidden layers ( $2^{9}$ and $2^{8}$ units) for the actors. The Adam optimizer with a learning rate of 0.001 for critic and 0.0001 for policies are selected. The reward discount factor is set to be 0.95, the size of replay buffer is $10^{6}$, and the batch size is $2^{10}$. We update network parameters after every 100 samples added to the replay buffer using soft updates with $\tau=0.01$.

### 4.2. Benchmarks

The performance of the proposed algorithm is compared with the fixedtime traffic control, a state-of-the-art network-wide signal control method named MaxPressure [46], and three well-trained benchmark RL algorithms in a simulation replication with the same random state, including DQN in-
troduced in Section 2.2, DDPG introduced in Section 2.3, and MADDPG introduced in Section 2.4, respectively. Webster's method is used to determine the fixed-time control plan for each intersection [47]. For the MaxPressure approach, we follow its original setting, which is to greedily choose the phase that maximizes the pressure (i.e., a metric related to the upstream and downstream queue lengths) [46]. In both DQN and DDPG, the agents are trained independently. In other words, each intersection is controlled by an agent. The agent does not share observations and parameters with others, but independently updates their own networks. For the MADDPG algorithm, all settings except for knowledge sharing related parameters are the same as KS-DDPG. In addition, different hyperparameters for benchmarks are tested several times to ensure adequate performance, and fine-tuned values are injected into these models. Finally, all algorithms are trained with 1,200 episodes given episode horizon $T=720$ steps. All the computations are performed in an NVIDIA DGX-2 system.

### 4.3. Experiment Results and Discussions

### 4.3.1. Convergence Comparison

The average reward per agent per training episode of each algorithm which quantifies how well the task has been solved is calculated as

$$
\bar{R}=\frac{1}{T} \sum_{t=0}^{T-1}\left(\frac{1}{N} \sum_{\forall i \in N} r_{i, t}\right)
$$

![](https://cdn.mathpix.com/cropped/dda1ef20-3795-489f-af31-fa73cde06c4d-24.jpg?height=1577&width=1369&top_left_y=432&top_left_x=391)
Figure 7: Training Curves for KS-DDPG and Other RL Baselines

The convergence comparison results calculated by Eq. 20 between KSDDPG and other RL-based baselines for both experiments are demonstrated in Fig. 7. In general, as RLs learn from accumulated experience and eventually achieves a local optimum, the training curve will increase and then
converge. It should be noted that the presented curves are the best ones selected from all tests, and they are smoothed with a moving average of 5 points.

From Fig. 7(a), we can find that for the large-scale Grid experiment, the two independently trained RLs, i.e., DQN and DDPG, fail to learn very stable policies in given 1,200 episodes. Although the curves have shown some promising trends, given the great computational costs of running the full set of simulations, it was not affordable to let it run indefinitely, therefore, we only presented the convergence results within 1,200 episodes. In contrast, the two multi-agent algorithms, MADDPG and KS-DDPG, both successfully converge as their rewards fluctuate in very small ranges at the end of the training. Moreover, compared to MADDPG, KS-DDPG presents a more superior learning curve.

Nevertheless, for the small-scale MoCo experimental results presented in Fig. 7(b), the difference between learning curves of KS-DDPG and MAD-DPG is not as significant as in the Grid experiment. It may indicate that the policy inferring mechanism of MADDPG could yield acceptable performance when the number of agents is not too large. In addition, although not very stable, DQN and DDPG are also able to obtain positive rewards, implying that they have learned favorable policies to mitigate delays during the training process.

As the MADDPG algorithm is what our method builds on, the comparison between KS-DDPG and MADDPG (in which agents cannot communicate with others) has great potential to better demonstrate the improvements brought by the proposed commutation protocol. Based on several benchmark empirical performance metrics, including jumpstart performance, asymptotic performance, and time to threshold ${ }^{1}$ [50], we can discover that KS-DDPG performs betters than MADDPG in both experiments by a huge amount. These results indicate that the knowledge-sharing mechanism does not retard model convergence, but on the contrary speeds up the search for optimal policy. Besides, these results also imply that this explicit communication technique could help MARL learn better policies more effortlessly in complex environments.

[^1]
### 4.3.2. Control Performance Comparison

![](https://cdn.mathpix.com/cropped/dda1ef20-3795-489f-af31-fa73cde06c4d-26.jpg?height=1439&width=1369&top_left_y=534&top_left_x=389)
Figure 8: Average Queue Length for KS-DDPG and Other Baselines

Table 3: Control Performance Comparison in Grid Experiment
| Metrics | KS-DDPG | MADDPG | DQN | DDPG | Fixed-time | MaxPressure |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Avg. Reward | 9.20 | 5.84 | 1.88 | 1.05 | NA | NA |
| Avg. Queue Length [veh] | 5.45 | 6.03 | 7.22 | 7.67 | 9.82 | 7.66 |
| Avg. Intersection Delay [s] | 30.74 | 35.73 | 45.71 | 47.10 | 62.21 | 47.35 |
| Avg. Vehicle Speed [feet/s] | 22.34 | 20.59 | 18.25 | 19.03 | 13.77 | 18.88 |
| Avg. Number of Stops [/s] | 6.28 | 6.73 | 7.99 | 8.02 | 11.35 | 7.90 |


Table 4: Control Performance Comparison in MoCo Experiment
| Metrics | KS-DDPG | MADDPG | DQN | DDPG | Fixed-time | MaxPressure |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Avg. Reward | 9.47 | 8.17 | 6.31 | 6.73 | NA | NA |
| Avg. Queue Length in Period I [veh] | 4.57 | 5.26 | 6.60 | 5.54 | 6.35 | 5.93 |
| Avg. Queue Length in Period II [veh] | 6.80 | 8.71 | 9.65 | 9.01 | 12.62 | 8.88 |
| Avg. Queue Length in Period III [veh] | 5.47 | 6.28 | 7.26 | 8.20 | 13.55 | 7.13 |
| Avg. Queue Length [veh] | 6.27 | 7.34 | 9.03 | 9.44 | 13.85 | 8.53 |
| Avg. Intersection Delay [s] | 41.75 | 50.33 | 62.72 | 65.14 | 93.27 | 62.04 |
| Avg. Vehicle Speed [feet/s] | 20.45 | 18.02 | 16.20 | 16.16 | 13.55 | 17.23 |
| Avg. Number of Stops [/s] | 11.76 | 13.82 | 15.47 | 16.06 | 24.35 | 16.22 |


The performance comparison between KS-DDPG and other baselines with reference to the average queue length of the entire network at each simulation step in the Grid experiment is presented in Fig. 8(a). It is noteworthy that the obvious variability of these curves is caused by phase switching. It can be observed that all the RL-based methods have smaller average queue lengths than the fixed-time control, and KS-DDPG outperforms others as expected. In addition, both DQN and DDPG have very similar performance with the state-of-the-art model-driven traffic control optimization approach, i.e., MaxPressure. These results demonstrate that all RL-based control methods, especially KS-DDPG, have certain improvements in reducing intersection congestion compared with traditional methods. Table 3 further demonstrates the comprehensive comparison results these control methods. These metrics in Table 3 are firstly spatially aggregated at each time over evaluation episodes, then the temporally averaged results are calculated and presented. As the results show, KS-DDPG achieves significant performance improvements over all the baselines. Compared with MaxPressure, on average, KS-DDPG reduces about 28.9\% queue length, 35.1\% intersection delay, and 21.0\% number of stops, and increases about 18.3\% vehicle speed. KS-DDPG also has about at least 10\% improvement on each measurement than the MADDPG control method.

Similarly, the evaluation results on queue lengths of the MoCo experiment are presented in Fig. 8(b). Besides, the detailed comparisons on control metrics of these methods are listed in Table 4. Different from that in the Grid experiment, based on the V/C ratio, we roughly divide the whole simulation process into three periods, including congestion generation, congestion duration, and congestion recovery. It can be discovered that when the traffic volume is not large (V/C <0.5), all the methods have acceptable control performance. When the volume increases sharply in Period II, the average queue lengths of different methods also grow significantly, and pretty noticeable differences of them could be perceived in the figure. During this period, the maximum average queue length of the fixed time control has reached above 25 veh/ln, indicating the network is highly congested. In contrast, the KS-DDPG has a more favorable control outcome, as its maximum average queue length is less than 10 veh/ln. The control performance of other RLs are all better than the fixed time but worse than KS-DDPG in Period II, and MADDPG performs the best among these three RLs. Besides, Max-Pressure performs better than DQN and DDPG, but the difference is not very significant. In Period III, all RLs and MaxPressure demonstrate a significant trend to alleviate congestion. However, for fixed-time, this trend is not apparent. As shown in the green area of Fig. 8(b), KS-DDPG can promptly alleviate congestion as expected, while the average queue lengths of other RLs rebounded to some extent with the fluctuation of traffic. Interestingly, as shown in Table 4, the performance gaps between KS-DDPG and other baselines become significantly larger than those in the Grid experiment. For instance, in the Grid experiment, the number of stops for MADDPG, DQN, DDPG, fixed-time, and MaxPressure are 1.07, 1.27, 1.28, 1.81, and 1.26 times than that for KS-DDPG, respectively. However, these numbers in the MoCo experiment became 1.17, 1.32, 1.37, 2.01, and 1.38, respectively. Similar findings can also be observed in the comparison of these methods in other metrics. All in all, the above results prove that KS-DDPG has a sound control outcome, no matter during the periods of congestion generation, duration or recovery.

In conclusion, compared with conventional transportation and RL-based baselines, KS-DDPG achieves consistent performance improvements across different road networks and traffic conditions. The advantage becomes even larger as the assessed traffic scenario changes from synthetic regular network to real-world irregular and dynamic environment. We believe these favorable results are attributed to the explicit communication among agents
enabled by the knowledge-sharing mechanism. More specifically, since fixedtime and MaxPressure controls are not able to learn from the feedback of the environment, it is not surprising that they can barely achieve satisfactory results. DQN and DDPG also show limited capabilities in alleviating congestion, especially in dynamic traffic situations, mainly because they independently optimize the strategy of a single intersection. Furthermore, our approach also has obtained at least 10\% control improvements over the stateof-the-art multi-agent RL, i.e., MADDPG. Since there are no communication channels in MADDPG, agents are unable to share their understanding of the environment during modeling. Instead, this algorithm utilizes a probabilistic network and maximizes the log probability of outputting another agent's observed actions to infer other agents' policies. The growing performance gaps between KS-DDPG and MADDPG from the Grid experiment to the MoCo experiment also demonstrate that direct cooperation through knowledge sharing is better than implicit cooperation through inference of other policies.

Table 5: Training time for different models
| Experiment | Avg. training time for one episode (minutes) |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | KS-DDPG | MADDPG | DQN | DDPG |
| Grid | 36.37 | 30.86 | 125.28 | 111.11 |
| MoCo | 5.22 | 5.13 | 8.13 | 7.85 |


In addition, we also compare the training time of KS-DDPG and other RL-based baselines, and the results are presented in Table 5. In order to keep fair comparisons, all the methods are individually evaluated on the computing platform. It can be discovered that the training time for the proposed KS-DDPG is comparable to that of MADDPG in both experiments, indicating the extra computational burden brought by the communication channel is acceptable.

## 5. Conclusions

In this work, we have introduced KS-DDPG, a novel multi-agent reinforcement learning framework, to optimize network-wide ATSC. A knowledgesharing mechanism is utilized as the intra-agent communication protocol
to improve coordination skills among agents. The knowledge stored in the knowledge container is a representation of the collective learning of the traffic environment collected by all agents, and is used to better form individual policies for each agent. The proposed algorithm is compared with both stateof-the-art conventional transportation and RL-based methods by careful evaluation in synthetic and real-world scenarios. Results show that KS-DDPG achieves superior performance relative to all the baselines with acceptable computational costs. Compared with MADDPG, the significantly more stable training curves and favorable traffic control results strongly prove the importance of introducing explicit communication channels to achieve agent cooperation.

One of the main limitations of the algorithm is that all agents need to perform communication during the entire modeling process, resulting in limited overall communication efficiency. One possible solution is to add a "master agent" to determine the appropriate time for each agent to access the knowledge container. Although this measure adds an extra layer of complexity to the model, it may reduce the number of knowledge container accesses required in a large-scale system and increase overall scalability. Besides, in future work, we will consider using heterogeneous vehicles to build a more realistic traffic flow. We will also try to optimize traffic control and route guidance coordinately under the mixed flow consisting of both connected and conventional vehicles.

## Acknowledgments

This paper is supported by National Key Research and Development Program of China (No. 2019YFB2102100), The Science and Technology Development Fund of Macau SAR (File no. 0015/2019/AKP), and Guangdong-Hong Kong-Macao Joint Laboratory of Human-Machine Intelligence-Synergy Systems (No. 2019B121205007).

## References

[1] van de Weg, G. S., Vu, H. L., Hegyi, A., and Hoogendoorn, S. P. (2018). A hierarchical control framework for coordination of intersection signal timings in all traffic regimes. IEEE Transactions on Intelligent Transportation Systems, 20(5), 1815-1827.

[2] Wang, S., Huang, W., and Lo, H. K. (2019). Traffic parameters estimation for signalized intersections based on combined shockwave analysis and Bayesian Network. Transportation research part C: emerging technologies, 104, 22-37.
[3] USDOT (2017). Adaptive Signal Control Technology. United States Department of Transportation Center for Accelerating Innovation.
[4] Li, Z., Wu, Q., Yu, H., Chen, C., Zhang, G., Tian, Z. Z., and Prevedouros, P. D. (2019). Temporal-spatial dimension extension-based intersection control formulation for connected and autonomous vehicle systems. Transportation Research Part C: Emerging Technologies, 104, 234-248.
[5] Cheng, J., Wu, W., Cao, J., and Li, K. (2016). Fuzzy group-based intersection control via vehicular networks for smart transportations. IEEE Transactions on Industrial Informatics, 13(2), 751-758.
[6] Elkosantini, S., Mnif, S., and Chabchoub, H. (2011, April). A system for the traffic control in signposted junctions. In 2011 IEEE Symposium on Computational Intelligence in Vehicles and Transportation Systems (CIVTS) Proceedings (pp. 52-58). IEEE.
[7] Ghanim, M. S., and Abu-Lebdeh, G. (2015). Real-time dynamic transit signal priority optimization for coordinated traffic networks using genetic algorithms and artificial neural networks. Journal of Intelligent Transportation Systems, 19(4), 327-338.
[8] Odeh, S. M., Mora, A. M., Moreno, M. N., and Merelo, J. J. (2015). A hybrid fuzzy genetic algorithm for an adaptive traffic signal system. Advances in Fuzzy Systems, 2015.
[9] Darmoul, S., Elkosantini, S., Louati, A., and Said, L. B. (2017). Multiagent immune networks to control interrupted flow at signalized intersections. Transportation Research Part C: Emerging Technologies, 82, 290-313.
[10] Hegyi, A., De Schutter, B., and Hellendoorn, H. (2005). Model predictive control for optimal coordination of ramp metering and variable speed limits. Transportation Research Part C: Emerging Technologies, 13(3), 185-209.
[11] Liu, H. X., Wu, X., Ma, W., and Hu, H. (2009). Real-time queue length estimation for congested signalized intersections. Transportation research part C: emerging technologies, 17(4), 412-427.
[12] Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., and Li, Z. (2019, November). Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management (pp. 1913-1922).
[13] Prashanth, L. A., and Bhatnagar, S. (2010). Reinforcement learning with function approximation for traffic signal control. IEEE Transactions on Intelligent Transportation Systems, 12(2), 412-421.
[14] Abdulhai, B., Pringle, R., and Karakoulas, G. J. (2003). Reinforcement learning for true adaptive traffic signal control. Journal of Transportation Engineering, 129(3), 278-285.
[15] Arel, I., Liu, C., Urbanik, T., and Kohls, A. G. (2010). Reinforcement learning-based multi-agent system for network traffic signal control. IET Intelligent Transport Systems, 4(2), 128-135.
[16] Genders, W., and Razavi, S. (2016). Using a deep reinforcement learning agent for traffic signal control. arXiv preprint arXiv:1611.01142.
[17] Mousavi, S. S., Schukat, M., and Howley, E. (2017). Traffic light control using deep policy-gradient and value-function-based reinforcement learning. IET Intelligent Transport Systems, 11(7), 417-423.
[18] Zhang, R., Ishikawa, A., Wang, W., Striner, B., and Tonguz, O. K. (2020). Using Reinforcement Learning With Partial Vehicle Detection for Intelligent Traffic Signal Control. IEEE Transactions on Intelligent Transportation Systems.
[19] Thorpe, T. L., and Anderson, C. W. (1996). Tra c light control using sarsa with three state representations. Technical report, Citeseer.
[20] Wen, K., Qu, S., and Zhang, Y. (2007, December). A stochastic adaptive control model for isolated intersections. In 2007 IEEE International Conference on Robotics and Biomimetics (ROBIO) (pp. 2256-2260). IEEE.
[21] El-Tantawy, S., Abdulhai, B., and Abdelgawad, H. (2014). Design of reinforcement learning parameters for seamless application of adaptive traffic signal control. Journal of Intelligent Transportation Systems, 18(3), 227-245.
[22] Prashanth, L. A., and Bhatnagar, S. (2010). Reinforcement learning with function approximation for traffic signal control. IEEE Transactions on Intelligent Transportation Systems, 12(2), 412-421.
[23] Buşoniu, L., Babuška, R., and De Schutter, B. (2010). Multi-agent reinforcement learning: An overview. In Innovations in multi-agent systems and applications-1 (pp. 183-221). Springer, Berlin, Heidelberg.
[24] Shou, Z., Di, X., Ye, J., Zhu, H., Zhang, H., and Hampshire, R. (2020). Optimal passenger-seeking policies on E-hailing platforms using Markov decision process and imitation learning. Transportation Research Part C: Emerging Technologies, 111, 91-113.
[25] Zhang, R., Leteurtre, R., Striner, B., Alanazi, A., Alghafis, A., and Tonguz, O. K. (2019, December). Partially Detected Intelligent Traffic Signal Control: Environmental Adaptation. In 2019 18th IEEE International Conference On Machine Learning And Applications (ICMLA) (pp. 1956-1960). IEEE.
[26] Abdoos, M., Mozayani, N., and Bazzan, A. L. (2011, October). Traffic light control in non-stationary environments based on multi agent Q-learning. In 2011 14th International IEEE conference on intelligent transportation systems (ITSC) (pp. 1580-1585). IEEE.
[27] Aslani, M., Mesgari, M. S., and Wiering, M. (2017). Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disruption events. Transportation Research Part C: Emerging Technologies, 85, 732-752.
[28] Xiong, Y., Zheng, G., Xu, K., and Li, Z. (2019, November). Learning traffic signal control from demonstrations. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management (pp. 2289-2292).
[29] Mannion, P., Duggan, J., and Howley, E. (2016). An experimental review of reinforcement learning algorithms for adaptive traffic signal control.

In Autonomic road transport support systems (pp. 47-66). Birkhäuser, Cham.
[30] Khamis, M. A., and Gomaa, W. (2012, December). Enhanced multiagent multi-objective reinforcement learning for urban traffic light control. In 2012 11th International Conference on Machine Learning and Applications (Vol. 1, pp. 586-591). IEEE.
[31] Brys, T., Pham, T. T., and Taylor, M. E. (2014). Distributed learning and multi-objectivity in traffic light control. Connection Science, 26(1), 65-83.
[32] Prashanth, L. A., and Bhatnagar, S. (2011, October). Reinforcement learning with average cost for adaptive control of traffic lights at intersections. In 2011 14th International IEEE Conference on Intelligent Transportation Systems (ITSC) (pp. 1640-1645). IEEE.
[33] Nowé, A., Vrancx, P., and De Hauwere, Y. M. (2012). Game theory and multi-agent reinforcement learning. In Reinforcement Learning (pp. 441-470). Springer, Berlin, Heidelberg.
[34] Lowe, R., Wu, Y. I., Tamar, A., Harb, J., Abbeel, O. P., and Mordatch, I. (2017). Multi-agent actor-critic for mixed cooperative-competitive environments. In Advances in neural information processing systems (pp. 6379-6390).
[35] Konda, V. R., and Tsitsiklis, J. N. (2000). Actor-critic algorithms. In Advances in neural information processing systems (pp. 1008-1014).
[36] Wang, R. E., Everett, M., and How, J. P. (2020). R-maddpg for partially observable environments and limited communication. arXiv preprint arXiv:2002.06684.
[37] Qie, H., Shi, D., Shen, T., Xu, X., Li, Y., and Wang, L. (2019). Joint optimization of multi-UAV target assignment and path planning based on multi-agent reinforcement learning. IEEE Access, 7, 146264-146272.
[38] Chu, T., Wang, J., Codecà, L., and Li, Z. (2019). Multi-agent deep reinforcement learning for large-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems, 21(3), 1086-1095.
[39] Duan, Y., Chen, X., Houthooft, R., Schulman, J., and Abbeel, P. (2016, June). Benchmarking deep reinforcement learning for continuous control. In International Conference on Machine Learning (pp. 1329-1338).
[40] Silver, D., Lever, G., Heess, N., Degris, T., Wierstra, D., and Riedmiller, M. (2014, June). Deterministic policy gradient algorithms.
[41] Chung, J., Gulcehre, C., Cho, K., and Bengio, Y. (2014). Empirical evaluation of gated recurrent neural networks on sequence modeling. arXiv preprint arXiv:1412.3555.
[42] Krajzewicz, D., Erdmann, J., Behrisch, M., and Bieker, L. (2012). Recent development and applications of SUMO-Simulation of Urban MO-bility. International journal on advances in systems and measurements, 5(3\&4).
[43] Brockman, G., Cheung, V., Pettersson, L., Schneider, J., Schulman, J., Tang, J., and Zaremba, W. (2016). Openai gym. arXiv preprint arXiv:1606.01540.
[44] Treiber, M., Hennecke, A., and Helbing, D. (2000). Congested traffic states in empirical observations and microscopic simulations. Physical review E, 62(2), 1805.
[45] Erdmann, J. (2015). SUMO's lane-changing model. In Modeling Mobility with Open Data (pp. 105-123). Springer, Cham.
[46] Varaiya, P. (2013). Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36, 177-195.
[47] Webster, F. V. (1958). Traffic signal settings (No. 39).
[48] Maas, A. L., Hannun, A. Y., and Ng, A. Y. (2013, June). Rectifier nonlinearities improve neural network acoustic models. In Proc. icml (Vol. 30, No. 1, p. 3).
[49] Casas, N. (2017). Deep deterministic policy gradient for urban traffic light control. arXiv preprint arXiv:1703.09035.
[50] Taylor, M. E., and Stone, P. (2009). Transfer learning for reinforcement learning domains: A survey. Journal of Machine Learning Research, 10(7).


[^0]:    *Corresponding author
    Email address: haoyu@hawaii.edu (Hao Yu)

[^1]:    ${ }^{1}$ Jumpstart performance: The initial performance after the first episode; Asymptotic performance: The final learned performance after total episodes; Time to threshold: The learning time needed to achieve a prespecified performance level.

