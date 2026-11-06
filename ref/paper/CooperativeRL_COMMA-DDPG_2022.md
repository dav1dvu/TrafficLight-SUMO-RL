# Cooperative Reinforcement Learning on Traffic Signal Control 

Chi-Chun Chao, Student Member, IEEE, , Jun-Wei Hsieh, Member, IEEE, and Bor-Shiun Wang, Student Member, IEEE,


#### Abstract

Traffic signal control is a challenging real-world problem aiming to minimize overall travel time by coordinating vehicle movements at road intersections. Existing traffic signal control systems in use still rely heavily on oversimplified information and rule-based methods. Specifically, the periodicity of green/red light alternations can be considered as a prior for better planning of each agent in policy optimization. To better learn such adaptive and predictive priors, traditional RL-based methods can only return a fixed length from predefined action pool with only local agents. If there is no cooperation between these agents, some agents often make conflicts to other agents and thus decrease the whole throughput. This paper proposes a cooperative, multi-objective architecture with agedecaying weights to better estimate multiple reward terms for traffic signal control optimization, which termed COoperative Multi-Objective Multi-Agent Deep Deterministic Policy Gradient (COMMA-DDPG). Two types of agents running to maximize rewards of different goals - one for local traffic optimization at each intersection and the other for global traffic waiting time optimization. The global agent is used to guide the local agents as a means for aiding faster learning but not used in the inference phase. We also provide an analysis of solution existence together with convergence proof for the proposed RL optimization. Evaluation is performed using real-world traffic data collected using traffic cameras from an Asian country. Our method can effectively reduce the total delayed time by 60\%. Results demonstrate its superiority when compared to SoTA methods.


Index Terms-Reinforcement learning, Traffic signal control

## I. Introduction

TRAFFIC signal control is a challenging real-world problem whose goal tries to minimize the overall vehicle travel time by coordinating the traffic movements at road intersections. Existing traffic signal control systems in use still rely heavily on manually designed rules which cannot adapt to dynamic traffic changes. Recent advance in reinforcement learning (RL), especially deep RL [1], [2], offers excellent capability to work with high dimensional data, where agents can learn a state abstraction and policy approximation directly from input states. This paper explores the possibility of RL to on-policy traffic signal control with fewer assumptions.

In literature, there have been different RL-based frameworks [3] proposed for traffic signal control. Most of them [2], [4], [5], [6], [7], [8], [9] are value-based and can achieve faster convergences on traffic signal control. However, the actions, states, and time space they can handle are discrete. Thus, the time slots for each action to be executed are fixed and cannot reflect the real requirements to optimize traffic conditions. Moreover, a small change in the value function will cause great effects on the policy decision. To make decisions on continuous space, recent policy-based RL methods [10], [11], [12] become more popularly adopted in traffic signal control so that a non-discrete length of phase duration can be inferred. However, its gradient estimation is strongly dependent on sampling and not stable if sampling cases are not general, and thus easily trapped to a non-optimal solution.

Another vital problem of the above RL-based methods is that their agents are trained in an off-policy way. They are not retrained on-fly during inference. Its means their policy decision strategy cannot be amended and adapted to real traffic conditions. Moreover, they make action decisions continuously along the time and give drivers very short reaction time to change their behaviors. Outcomes from these methods are less practical since in real-world traffic control scenarios, considering the next traffic light phase from pre-defined discrete cyclic sequences of red/green lights is actually important to let drivers know how much reminding time the next traffic signal phase will be changed. For traffic optimization, this means when the agent makes decisions not only on which action to be performed but also how long it should be performed. To determine a proper period for action to be executed, some frameworks [13], [14] pre-define some time slots for the agent to choose for computation efficiency and traffic control simplification. However, this solution of pre-defining time slots is less flexible than an on-demand solution to better relieve traffic congestion.

To bridge the gaps between value-based and policy-based RL approaches, the actor-critic framework is widely adopted to stabilize the RL training process, where the policy structure is known as the actor and the estimated value function is known as the critic. Thus, there are some actor-critic frameworks proposed for traffic signal control. For example, in [15], [16], a model-free actor-critic method named as "Deep Deterministic Policy Gradient" (DDPG) [17] was adopted to learn a deterministic policy mapping states to actions. However, it is a "single-agent" solution and cannot output a proper execution period for the chosen action to more effectively relieve traffic congestion. This paper incorporates multiple agents in an actor-critic framework to develop a COoperative Multi-objective Multi-Agent DDPG (COMMA-DDPG) for optimal traffic signal control. This novelty of our method is to introduce a global agent to trade off different local agents' requirements and cooperate them to find better strategies for traffic signal control. The global agent is used as a means for aiding faster learning and not used in the inference phase. This idea is very different from other RL-based multi-agent
methods which use only local agents to search solutions and often produce conflicts between two agents' strategies, thus decreasing the whole throughput.

Fig. 1 shows the diagram of this COMMA-DDPG architecture. A local agent is first used to learn and optimize the policy at an intersection. During the training process, we introduce a global agent to cooperate each local agent and then optimize the global traffic throughput among all intersections in the whole observed site. With the actor-critic framework, the global agent can optimize and send various information exchange among local intersections to local agents so as to optimize the final reward globally. It can aid faster learning while not constraining the deployment since it is not used during the inference phase. To finish this goal, the parameters of each local DDPG-based agent is initialized by the global agent. Thus, the COMMA-DDPG framework can select the best policy for controlling periodical phases of traffic signals that maximizes throughput by trading off the requirements and reducing conflicts between agents. It can yield a dynamic length of the next traffic light phase in seconds. This is very different from other RL-based methods which can only return a fixed length from a predefined action pool. Then, the remaining seconds of a traffic light phase can be dynamically predicted and sent to the drivers for doing next driving plans. It is noticed again that the global agent is only used during the training process to cooperate different local agents' requirements.

Convergence Analysis. To prove the convergence of COMMA-DDPG, we also analyze the existence and uniqueness of our actor-critic model in the "Appedix" Section for proof. This proof provides theoretical supports of the convergence of our COMMA-DDPG approach.

Evaluation. Our traffic data consists of visual traffic monitoring sequences from five consecutive intersections during morning rush hour in one local country of Taiwan. We conducted various ablation studies on COMMA-DDPG with different SoTA to evaluate the performance comparisons. Results show that COMMA-DDPG provides significant improvement of the overall traffic waiting time in better alleviating traffic congestion.

The remaining of this paper is organized in the following. Section 2 surveys related works of intelligent traffic control. Section 3 describes the RL notations and schemes. Section 4 describes the architecture of COMMA-DDPG. Section 5 shows the experiment results.

## II. Related Work

## A. Traditional traffic control

Traditional traffic control methods can be categorized into the following classes: (1) fixed time control [18], (2) actuated control [19], [20], and (3) adaptive control [21], [2]. They are mostly based on human knowledge or manual efforts to design an appropriate cycle length and strategies for better traffic control. The involved manual tasks will make parameter settings very cumbersome and difficult to satisfy different scenarios' requirements including peak hours, normal hours, and off-peak hours. Fixed time control is simply, easy, and

![](https://cdn.mathpix.com/cropped/f092affd-63af-426b-a864-95c9820fa590-02.jpg?height=520&width=883&top_left_y=193&top_left_x=1081)
Fig. 1. COMMA-DDPG architecture.

thus becomes the most commonly adopted method in traffic signal control. Its time length for each traffic light phase is pre-calculated and still keep the same even though traffic conditions have been changed. Actuated control determines traffic conditions using pre-determined thresholds; that is, if the traffic condition (e.g., the car queue length) exceeds a threshold, a green light will be issued accordingly. Adaptive control methods including SCATS [22] and SCOOT [23] determine the best signal phase according to the on-going traffic conditions, and thus can achieve more effective traffic optimization.

## B. RL traffic control

The recent advancement of RL shed a light on automatic traffic control improvement. RL agents use knowledge from the traffic data to learn and optimize the policies without human intervention for traffic sign control. There are two main approaches to solving traffic sign control problems, i.e., value-based and policy-based. There is also a hybrid, actorcritic approach, which employs both value-based and policybased searches. The value-based method first estimates the value (expected return) of being in a given state and then finds the best policy from the estimated value function. One of the most used value-based methods is $Q$ learning [24]. The first $Q$-learning method applied to control traffic signals at street intersection is traced from [25]. However, in $Q$ learning, a huge table should be created and updated to store the $Q$ values of each action in each state. Thus, it is both memory- and time-consuming, and improper for problems with complicated states and actions. Recently, the advent of deep learning has cast significant impacts on many areas such as object detection, speech recognition, language translation, and so on. Thus, deep reinforcement learning methods such as value-based methods DQN (Deep Q Network) [2], [26], [27] and AC (Actor Critic) methods [13], [28] are widely used in traffic control. However, to the best of our knowledge, none of the above methods can reliably predict the remaining seconds of a traffic light phase. We note that such predicting capability can provide useful information for drivers to prepare their next driving behaviors in real-life traffic control regarding passenger safety. The proposed MOMA-DDPG model in this paper is a new
action design that can solve and predict this phase remaining time.

On the other hand, RL can be classified according to the adopted action schemes, such as: (1) setting the length of green light, (2) choosing whether to change phase, and (3) choosing the next phase. The DQN and AC methods are suitable for action schema 2 and 3, but improper for setting the length of the green line since the action space of DQN is discrete and huge for this task, and much calculation efficacy will be wasted for the AC method. Compared with DQN whose action space is discrete, DDPG [17] can solve continuous action spaces which are more suitable to model the length of green light. Although DDPG is originated from the AC method, it performs more robustly than the AC method since it creates two networks as regression models to estimate values. Therefore, this paper uses DDPG [17] as the main architecture to adapt and model the action space of green light length. Given a range of green light duration, the proposed DDPG-based method can easily output seconds within the range. In the past, the DDPG-based traffic control frameworks [15], [16] focus on only a single intersection. This paper will use the idea of DDPG to model traffic conditions on multiple intersections by introducing a global agent to trade off different local agents'requirements and then find better strategies for traffic signal control.

## III. RL Background and Notations

The basic elements of a RL problem for traffic signal control can be formulated as the Markov Decision Process (MDP) mathematical framework of $\langle S, A, T, R, \gamma\rangle$, with the following definitions:

- $S$ denotes the set of states, which is the set of all lanes containing all possible vehicles. $s_{t} \in S$ is a state at time step $t$ for an agent.
- $A$ denotes the set of possible actions, which is the duration of green light. In our scenarios, both duration lengths for a traffic cycle and a yellow light are fixed. Then, once the state of green light is chosen, the duration of a red light can be determined. At time step $t$, the agent can take an action $a_{t}$ from $A$.
- $T$ denotes the transition function, which stores the probability of an agent transiting from state $s_{t}$ (at time $t$ ) to $s_{t+1}$ (at time $t+1$ ) if the action $a_{t}$ is taken; that is, $T\left(s_{t+1} \mid s_{t}, a_{t}\right): S \times A \rightarrow S$.
- $R$ denotes the reward, where at time step $t$, the agent obtains a reward $r_{t}$ specified by a reward function $R\left(s_{t}, a_{t}\right)$ if the action $a_{t}$ is taken under state $s_{t}$.
- $\gamma$ denotes the discount, which not only controls the importance of the immediate reward versus future rewards, but also ensures the convergence of the value function, where, $\gamma \in[0,1)$.

At time-step $t$, the agent determines its next action $a_{t}$ based on the current state $s_{t}$. After executing $a_{t}$, it will be transited to next state $s_{t+1}$ and receive a reward $r_{t}(s, a)$; that is, $r_{t}(s, a)=$ $\mathbb{E}\left[R_{t} \mid s_{t}=s, a_{t}=a\right]$, where $R_{t}$ is named as the one-step reward. The way that the RL agent chooses an action is named policy and denoted by $\pi$. Policy is a function $\pi(s)$ that chooses an action from the current state $s$; that is, $\pi(s): S \rightarrow A$. The goal of this paper is to find such a policy to maximize the future reward $G_{t}$ :

$$
G_{t}=\Sigma_{k=0}^{\infty} \gamma^{k} R_{t+k} .
$$

A value function $V\left(s_{t}\right)$ indicates how good the agent is at state $s_{t}$, and is defined as the expected total return of the agent starting from $s_{t}$. If $V\left(s_{t}\right)$ is conditioned on a given strategy $\pi$, it will be expressed by $V^{\pi}\left(s_{t}\right)$; that is, $V^{\pi}\left(s_{t}\right)=\mathbb{E}\left[G_{t} \mid s_{t}=\right.$ $s], \forall s_{t} \in S$. The optimal policy $\pi^{*}$ at state $s_{t}$ can be found by solving

$$
\pi^{*}\left(s_{t}\right)=\arg \max _{\pi} V^{\pi}\left(s_{t}\right),
$$

where $V^{\pi}\left(s_{t}\right)$ is the state-value function for a policy $\pi$. Similarly, we can define the expected return of taking action $a$ in state $s_{t}$ under a policy $\pi$ denoted by a $Q$ function:

$$
Q^{\pi}\left(s_{t}, a_{t}\right)=\mathbb{E}\left[G_{t} \mid s_{t}=s, a_{t}=a\right] .
$$

The relationship between $Q^{\pi}\left(s_{t}, a_{t}\right)$ and $V^{\pi}\left(s_{t}\right)$ is derived as

$$
\mathrm{V}^{\pi}(s)=\sum_{a \in A} \pi(a \mid s) Q^{\pi}(s, a) .
$$

Then, the optimal solution $Q^{*}\left(s_{t}, a\right)$ is found by iteratively solving:

$$
Q^{*}\left(s_{t}, a\right)=\max _{\pi} Q^{\pi}\left(s_{t}, a\right) .
$$

With the $Q$ function, the optimal policy $\pi^{*}$ at state $s_{t}$ can be found by solving:

$$
\pi^{*}\left(s_{t}\right)=\arg \max _{a} Q^{*}\left(s_{t}, a\right) .
$$

$Q^{*}\left(s_{t}, a\right)$ is the sum of two terms: (i) the instant reward after a period of execution in the state $s_{t}$ and (ii) the discount expected future reward after the transition to the next state $s_{t+1}$. Then, we can use the Bellman equation [29] to express $Q^{*}\left(s_{t}, a\right)$ as follows:

$$
Q^{*}\left(s_{t}, a\right)=R\left(s_{t}, a\right)+\gamma \mathbb{E}_{s_{t+1}}\left[V^{*}\left(s_{t+1}\right)\right] .
$$

$V^{*}\left(s_{t}\right)$ is the maximum expected total reward from state $s_{t}$ to the end. It will be the maximum value of $Q^{*}(s, a)$ among all possible actions. Then, $V^{*}$ can be obtained from $Q^{*}$ as follows:

$$
V^{*}\left(s_{t}\right)=\max _{a} Q^{*}\left(s_{t}, a\right), \forall s_{t} \in S .
$$

Two strategies, i.e., value iteration and policy iteration can be used to calculate the optimal value function $V^{*}\left(s_{t}\right)$. The value iteration calculates the optimal state value function by iteratively improving the estimation of $V(s)$. It repeatedly updates the values of $Q(s, a)$ and $V(s)$ until they converge. Instead of repeatedly improving the estimation of $V(s)$, the policy iteration redefines the policy at each step and calculate the value according to this new policy until the policy converges.

Deep Q-Network (DQN): In [30], [31], a deep neural network is used to approximate the $Q$ function, which enables the RL algorithm to learn $Q$ well in high-dimensional spaces. Let $Q_{\text {tar }}$ be the targeted true value which is expressed as $Q_{\text {tar }}=r+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime} ; \theta\right)$. In addition, let $Q(s, a ; \theta)$ be the estimated value, where $\theta$ is the set of parameters of the
used deep neural network. We define the loss function for training the DQN as:

$$
L(\theta)=\mathbb{E}_{s, a, r, s^{\prime}}\left[\left(Q_{t a r}-Q(s, a ; \theta)\right)^{2}\right] .
$$

As described in [32], the value of $Q_{\text {tar }}$ is constantly changing and often overestimated during training and results in the problem of unstable convergence of the $Q$ function. In [31], a DDQN (Double DQNs) was proposed to deal with this unstable problem by separating the neural network into two DQNs with two value functions such that there are two sets of weights $\theta$ and $\phi$ for parameterizing the original value function and the second target network, respectively. The second DQN $Q_{\text {tar }}$ with parameters $\phi$ is a lagged copy of the first DQN $Q(s, q ; \theta)$ to fairly evaluate the $Q$ value; that is,

$$
Q_{t a r}=r+\gamma Q\left(s^{\prime}, \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime} ; \theta\right) ; \phi\right) .
$$

Deep Deterministic Policy Gradient (DDPG): DDPG is also a type of model-free and off-policy, and it also uses a deep neural network for function approximation. But unlike DQN which can only solve discrete and low-dimensional action spaces, DDPG can solve continuous action spaces. In addition, DQN is a value-based method, while DDPG is an Actor-Critic method, which has both a value function network (critic) and a policy network (actor). The critic network used in DDPG is the same as the actor-critic network(described before). The difference between DDPG and the actor-critic network is that: derived from DDQN [31], DDPG makes the training process more robustly by creating two DQNs (target and now) to estimate the value functions.

## IV. Method

This paper proposes a cooperative, multi-objective architecture with age-decaying weights for traffic signal control optimization. This architecture represents each intersection with a DDPG architecture which contains a critic network and an actor network. In a given state, the critic network is responsible for judging the value of doing an action, and the actor network tries to make the best decision to output an action. The outcome of an action is the number of seconds of green light. This paper assumes that the duration for a phase cycle (green, yellow, red) is different at different intersections but fixed at an intersection. In addition, the duration of yellow light is the same and fixed for all intersections. Then, the duration of red light can be directly derived once the duration of green is known.

The RL-based method for traffic signal control can be value-based or policy-based. The value-based method can achieve faster convergence on traffic signal control but its time space is discrete, and cannot reflect the real requirements to optimize traffic conditions. The policy-based method can infer a non-discrete length of phase duration but its gradient estimation is strongly dependent on sampling an not stable due to sampling bias. Thus, the DDPG method is adopted in this paper to concurrently learns the desired $Q$-function and the corresponding policy.

The original DDPG uses off-policy data and the Bellman equation [29] (see Eq.(7)) to learn the $Q$-function, and then

![](https://cdn.mathpix.com/cropped/f092affd-63af-426b-a864-95c9820fa590-04.jpg?height=930&width=864&top_left_y=198&top_left_x=1083)
Fig. 2. Architectures for local agent. (a) Local critic.(b) Local actor.

![](https://cdn.mathpix.com/cropped/f092affd-63af-426b-a864-95c9820fa590-04.jpg?height=930&width=859&top_left_y=1242&top_left_x=1087)
Fig. 3. Architectures for global agent. (a) Global critic.(b) Global actor.

to derive the policy. It interleaves learning an approximator to find the best $Q^{*}(s, a)$ and also learning another approximator to decide the optimal action $a^{*}(s)$, and so in a way the action space is continuous. The output of this DDPG is a continuous probability function to represent an action. In this paper, an action corresponds to the seconds of green light. Although DDPG is off-policy, we can mix the past data into
the training set and thus make the distribution of the training set diverse by feeding current environment parameters to a traffic simulation software named TSIS [33] to provide onpolicy data for RL training. In a general DDPG, to make the agents have more opportunities to explore the environment, noise (random sampling) is added to the output action space during the training process, but will also makes the agent blindly explore the environments. In the scenarios of traffic signal control, most of SoTA methods adopted local agents to model different intersections. During training, the same training mechanism "adding noise to action model" is used to make each agent explore the environment more. However,"increasing the whole throughput" is the same goal for all local agents. The learning strategy "adding noise to action model" will decrease not only the effectiveness of learning but also the whole throughput since blinding exploration will make local agents choose conflict actions to other agents. It means there should be a cooperation mechanism to be included to the DDPG mechanism among different local agents to increase the final throughput during the learning process. The major novelty of this paper is to introduce a cooperative learning mechanism via a global agent to avoid local agents blindly exploring the environments so that the whole throughput and the learning effectiveness can be significantly improved.

## A. Cooperative DPGG Network Architecture

Most of policy-based RL methods [10], [11], [12] use only local agents to perform RL learning for traffic control. The requirements of a local agent will easily produce conflicts to other agents and results in the divergence problem during optimization. A cooperative DPGG architecture is designed in this paper, where a local agent controls each intersection and a global agent manages all intersections. Details of this COMMA DPGG algorithm are described in Algorithm 1. Although the DDPG method is off-policy, we use TSIS (Owen et al. 2000) to collect on-policy data for RL training. Details of the on-policy data collection process are described in the GOD (Generating On-policy Data) algorithm (see Algorithm 2). With the set of on-policy data, the parameters of local and global agents are then updated by the LAU (Local Agent Updating) algorithm and GAU(Global Agent Updating) algorithm, respectively. The global agent is involved only during the training stage to generate on-policy data. Let $W_{G}^{m}$ represent the global agent's importance to the $m$ th intersection. Then, the importance $W_{L}^{m}$ of the $m$ th local agent will be 1- $W_{G}^{m}$, i.e., $W_{L}^{m}=1-W_{G}^{m}$. For the $m$ th intersection, the GOD algorithm predicts the next actions by using the local agent and global agent via an epsilon greedy exploration scheme, respectively. The competition between the output seconds of the global agent and the local agent depends on $W_{G}^{m}$ and $W_{L}^{m}$.Then, the one with higher importance will be chosen to output seconds. The output seconds are fed into TSIS (Owen et al. 2000) to generate on-policy data for RL training. To avoid the training being too biased to one side, we will have a penalty mechanism by the time-decayed method. Assuming that the model selects the global output for $t$ consecutive times, the global weight should be multiplied by $(0.95)^{t}$; that is, $W_{\text {global }}^{m}=W_{\text {global }}^{m} \times(0.95)^{t}$. This COMMA-DDPG method runs one hour of simulation with an epsilon greedy exploration scheme to collect on-policy data. The set of on-policy data collected for training the $m$ th local agent is denoted by $B^{m}$. The on-policy data set B for training the global agent is the union of all $B^{m}$, i.e., $\mathbf{B}=\left(B^{1}, \ldots, B^{m}, \ldots, B^{M}\right)$. In the following, details of each local agent and the global agent are described.

## B. Generating On-policy Data

As mentioned earlier, the major contribution of this paper is to add a global agent to trade off different local agents'requirements and cooperate them to find better strategies for traffic signal control. Here we explain how global output and local output compete. The global output contains the number of seconds and weight $W_{G}^{m}$ which represent the global agent's importance to the $m$ th intersection. Then, the value $W_{L}^{m}=\left(1-W_{G}^{m}\right)$ is the importance of the $m$ th local agent to the global agent. The one with higher importance is chosen to output seconds. To avoid the training being too biased to one side, we will have a penalty mechanism by the time-decayed method. Assuming that the model selects the global output for $t$ consecutive times, the global weight should be multiplied by $(0.95)^{t}$; that is, $W_{G}^{m}=W_{G}^{m} \times(0.95)^{t}$.

Our method is based on MA-DDPG [34] with $M$ local agents, using the decentralized reinforcement learning method [35]. The proposed COMMA-DDPG method adds a global agent, based on MA-DDPG, to control all intersections by using average stopped delay time of vehicle as the reward. Its actor output is not only the duration of the green light of each intersection, but also the weight $W_{G}^{m}$ relative to each local agent $m$. It is involved only during the training stage to generate on-policy data. During the data generation process, a specific local agent is created at each intersection, using the clearance degree as the reward. As shown in Fig. 2(a), its critic's input state will not only have information about its own intersection, but also takes the actions of other agents as its own state, so as to achieve information transmission between all the agents during the training process.

During the RL-based training process, before starting each epoch, we will perform a one-hour simulation to collect data (see Algorithm 2) and store it in the replay buffer B. In the process of interacting with the environment, we will add epsilon greedy and weight-decayed method to the selection of actions. In particular, the epsilon greedy method will gradually reduce epsilon from 0.9 to 0.1.

## C. Local Agent

In our scenario, a fixed duration of a traffic signal change cycle is assigned to each intersection. In addition, there are 5 seconds prepared for the yellow light. Then, we only need to model the phase duration for the green light. After that, the phase duration for the red light can be directly estimated. At each intersection, a DPGG-based architecture is constructed to model the local agent for traffic control. To describe this local agent, some definitions are given as the following.

1) The duration of traffic phase ranges from $D_{\text {min }}$ to $D_{\text {max }}$ seconds.
2) Stopped vehicles are defined as those vehicles whose speeds are less than $3 k m / h r$.
3) The state at an intersection is defined by a vector in which each entry records the number of stopped vehicles of each lane at this intersection at the end of the green light, and current traffic signal phase.

The reward evaluating the quality of a state at an intersection is defined as the clearance degree of this state at this intersection, i.e., the number of vehicles remaining in the intersection when the period of green light ends. There are two cases to give a reward to qualify a state; that is, (1) the green light ends but there is still traffic and (2) the green light is still but there is no traffic. There is no reward or penalty for other cases. Let $N_{m, t}$ denote the number of vehicles in the intersection $m$ at time $t$, and $N_{\text {max }}$ be the maximum traffic flow in the $m$ th intersection. This paper uses the clearance degree as a reward for qualifying the $m$ th local agent. When the green light ends and there is no traffic, a pre-defined max reward $R_{\text {max }}$ is assigned to the $m$ th local agent. If there is still traffic, a penalty proportional to $N_{m, t}$ is given to this local agent. More precisely, for Case 1, the reward $r_{m, t}^{\text {local }}$ for the $m$ th intersection is defined as:
Case 1: If the green light ends but there is still traffic,

$$
r_{m, t}^{\text {local }}=\left\{\begin{array}{l}
R_{\max }, \text { if } \frac{N_{m, t}}{N_{\max }} \leq \frac{1}{N_{\max }} \\
-R_{\max } \times N_{m, t} / N_{\max }, \text { else }
\end{array}\right.
$$

For Case 2, if there is no traffic but a long period still remaining for the green light, various vehicles moving on another road should stop and wait until this green light turns off. To avoid this case happening again, a penalty should be given to this local agent. Let $g_{m, t}$ denote the remnant green light time (counted by seconds) when there is no traffic flow in the $m$ th intersection at time step $t$, and $G_{\text {max }}$ the largest duration of green light. Then, the reward function for Case 2 is defined as follows.
Case 2: If there is no traffic but the green light is still on,

$$
r_{m, t}^{\text {local }}=\left\{\begin{array}{l}
R_{\max }, \text { if } \frac{g_{m, t}}{G_{\max }} \leq \frac{1}{G_{\max }} \\
-R_{\max } \times g_{m, t} / G_{\max }, \text { else }
\end{array}\right.
$$

Detailed architectures for local agents are shown in Fig. 2. Fig. 2(a) shows the proposed local critic architecture. Its inputs include the numbers of stopped vehicles at the end of the green light at each lane, the the remaining green light seconds, and current traffic signal phases of all intersections. Thus, the input dimension for each local critic network is $\left(2 M+\sum_{m=1}^{M} N_{\text {lane }}^{m}\right)$, where $M$ denotes the number of intersections and $N_{\text {lane }}^{m}$ is the number of lanes in the $m$ th intersection. Then, a hyperbolic tangent function is used as an activation function to normalize all the input and output values. There are two hidden fully-connected layers used to model the $Q$-value. The output is the expected value of future return of doing the action at the state.

The architecture of the local actor network is shown in Fig. 2(b). Three inputs are used to model this network including the numbers of stopped vehicles at the end of the green light at each lane, and current traffic signal phases of all intersections. Thus, the input dimension for each local actor network is ( $M+$ $\left.\sum_{m=1}^{M} N_{\text {lane }}^{m}\right)$.

Let $\theta_{m}^{Q}$ and $\theta_{m}^{\mu}$ denote the sets of parameters of the $m$ th local critic and actor networks, respectively. To train $\theta_{m}^{Q}$ and $\theta_{m}^{\mu}$, we sample a random minibatch of $N_{b}$ transitions ( $\boldsymbol{S}_{i}, \boldsymbol{A}_{i}, \boldsymbol{R}_{i}, \boldsymbol{S}_{i+1}$ ) from B, where

1) each state $\boldsymbol{S}_{i}$ is an $M \times 1$ vector and contains the local states of all intersections.
2) each action $\boldsymbol{A}_{i}$ is represented as an $M \times 1$ vector which contains the seconds of current phase of all intersections.
$3)$ reward $\boldsymbol{R}_{i}$ is an $M \times 1$ vector which contains the rewards obtained from each intersection after performing $\boldsymbol{A}_{i}$ at the state $\boldsymbol{S}_{i}$. In addition, $\boldsymbol{R}_{i}(m)$ denotes the reward of the $m$ th intersection after performing $\boldsymbol{A}_{i}$.

Let $y_{i}^{m}$ denote the reward obtained from the $m$ th target critic nework. The loss function for updating $\theta_{m}^{Q}$ is then defined as follows:

$$
L_{\text {critic }}^{m}=\frac{1}{N_{b}} \sum_{i=1}^{N_{b}}\left(y_{i}^{m}-Q\left(\boldsymbol{S}_{i}, \boldsymbol{A}_{i} \mid \theta_{m}^{Q}\right)\right)^{2} .
$$

In addition, the loss function for updating $\theta_{m}^{\mu}$ is defined as

$$
L_{\text {actor }}^{m}=-\frac{1}{N_{b}} \sum_{i=1}^{N_{b}} Q\left(\boldsymbol{S}_{i}, \mu\left(\boldsymbol{S}_{i} \mid \theta_{m}^{\mu}\right) \mid \theta_{m}^{Q}\right)
$$

With $\theta_{m}^{Q}$ and $\theta_{m}^{\mu}$, the parameters $\theta_{m}^{Q^{\prime}}$ and $\theta_{m}^{\mu^{\prime}}$ for the target network are updated as follows:

$$
\theta_{m}^{Q^{\prime}} \leftarrow(1-\tau) \theta_{m}^{Q}+\tau \theta_{m}^{Q^{\prime}},
$$

and

$$
\theta_{m}^{\mu^{\prime}} \leftarrow(1-\tau) \theta_{m}^{\mu}+\tau \theta_{m}^{\mu^{\prime}} .
$$

The parameter $\tau$ is set to 0.8 for updating the target network. Details to update the parameters of local agents are described in Algorithm 3.

## D. Global Agent

To make the output action no longer blindly explore the environment, we introduces a global agent to explore the environment more precisely when outputting actions. The global agent controls the total waiting time at all intersections. Fig. 3 shows the detailed architectures of the global critic and actor networks, where (a) is the one of global critic network and (b) is for the global actor network. For the $m$ th intersection, we use $V_{m}$ to denote the number of its total vehicles, and $T_{m, n}^{w, i}$ to be the waiting time of vehicle $n$ in at the time step $i$. Then, the total waiting time across the whole site is used to define the global reward as follows:

$$
r_{i}^{G}=-\frac{1}{M} \sum_{m=1}^{M} \sum_{n=1}^{V_{m}} T_{m, n}^{w, i} .
$$

Let $\theta_{G}^{Q}$ and $\theta_{G}^{\mu}$ denote the parameters of the global critic and actor networks, respectively. To train $\theta_{G}^{Q}$ and $\theta_{G}^{\mu}$, we sample a random minibatch of $N_{b}$ transitions $\left(\boldsymbol{S}_{i}, \boldsymbol{A}_{i}, \boldsymbol{R}_{i}, \boldsymbol{S}_{i+1}\right)$ from B. Let $y_{i}^{G}$ denote the reward obtained from the global target
critic network at the time step $i$. Then, the loss function for updating $\theta_{G}^{Q}$ is defined as follows:

$$
L_{\text {critic }}^{G}=\frac{1}{N_{b}} \sum_{i}\left(y_{i}^{G}-Q_{G}\left(\boldsymbol{S}_{i}, \boldsymbol{A}_{i} \mid \theta_{G}^{Q}\right)\right)^{2} .
$$

The network architecture to calculate the value function $Q_{G}$ is shown in Fig. 3(a). It is noticed that the output of this global critic network is a scalar value, i.e., the predicted total waiting time across the whole site. To train $\theta_{G}^{\mu}$, we use the loss function:

$$
L_{\text {actor }}^{G}=-\frac{1}{N_{b}} \sum_{i} Q_{G}\left(\boldsymbol{S}_{i}, \boldsymbol{\mu}_{\boldsymbol{G}}\left(\boldsymbol{S}_{i} \mid \theta_{G}^{\boldsymbol{\mu}}\right) \mid \theta_{G}^{Q}\right) .
$$

Fig. 3(b) shows the architecture to calculate $\boldsymbol{\mu}_{G}$. In addition, the output of the global actor network is a vector which includes the actions of all intersections, and the weight $W_{G}^{m}$ which represent the global agent's importance to the $m$ th intersection. All the local agents and global agent are modeled as a DDPG. Details to update the global agent are described in Algorithm 4.

```
Algorithm 1: COMMA-DDPG traffic signal control
RL algorithm.
    Initialize critic network \(Q\left(s, a \mid \theta^{Q}\right)\) and actor network
        \(\mu\left(s \mid \theta^{\mu}\right)\) with random weights \(\theta^{Q}\) and \(\theta^{\mu}\).
    Initialize target network \(Q^{\prime}\) and \(\mu^{\prime}\) with weights
        \(\theta^{Q^{\prime}} \leftarrow \theta^{Q}, \theta^{\mu^{\prime}} \leftarrow \theta^{\mu}\) and also initialize replay buffer
        \(R\).
    for \(t=1, \ldots, T\) do
            Clean the replay buffer \(\mathbf{B}\).
            \(/ * \mathbf{B}=\left(\mathbf{B}_{1}, \ldots, \mathbf{B}_{\mathbf{m}}, \ldots, \mathbf{B}_{\mathrm{M}}\right) ;\) */
            \(/ * B^{m}\) : on-policy data for the \(m\) th intersection */
            /* Generate on-policy data */
            \(\mathbf{B}=G O D(t)\);
            for episode=1, ..., 400 do
                for \(m=1, \ldots, M\), Global do
                    if \(m \neq\) Global then
                        \(L A U(\mathbf{B}, m)\);// Update local agents
                    end
                    if agent=Global then
                        \(G A U(B)\);// Update the global agent
                    end
                end
            end
    end
```


## V. Experimental Results

A. Environment Setup

It is difficult to test and evaluate traffic signal control strategies in the real world due to high cost and intensive labor. Simulation is a useful alternative method before actual implementation for most SoTA methods [3]. To build the simulation data, real data were collected from five real intersections in a city in Asia among half a year. The simulation with real traffic flow at the intersections was performed based on the traffic simulation software TSIS [33]. Through TSIS, we

```
Algorithm 2: GOD (Generating On-policy Data)
    /* Run one hour of simulation with noise \(\eta^{* /}\)
    Input: \(\quad t\) : timestamp
            \(\theta_{m}^{\mu}\) : parameters for the \(m\) th actor network
                \(\theta_{G}^{\mu}\) : parameters for the global actor network
        Output: B: on-policy data
    \(\beta=0.95^{t} ; / /\) rate for time decline
    for \(m=1, \ldots, M\) do
            Get \(W_{G}^{m}\) from the global actor network with the
            parameters \(\theta_{G}^{\mu}\);
            \(W_{G}^{m}=\beta \times W_{G}^{m} ; W_{L}^{m}=1-W_{G}^{m}\);
            for \(l=1, \ldots, 3600\) do
                /* \(\epsilon\) : the probability of choosing to explore */
                \(/ * \eta_{m}\) : noise for epsilon greedy exploration*/
            \(p=\operatorname{random}(0,1)\);
                \(\eta_{m}=\left\{\begin{array}{r}0, \text { if } p \leq \epsilon, \\ \operatorname{random}(-5,5), \text { if } p>\epsilon ;\end{array}\right.\)
            \(a_{l}^{m}=\left\{\begin{aligned} \mu\left(s_{l} \mid \theta_{m}^{\mu}\right)+\eta_{m}, & \text { if } W_{L}^{m}>W_{G}^{m}, \\ \boldsymbol{\mu}_{G}\left(s_{l} \mid \theta_{G}^{\mu}\right)(m)+\eta_{m}, & \text { if } W_{L}^{m}<W_{G}^{m} ;\end{aligned}\right.\)
                Execute \(a_{l}^{m}\) and observe \(r_{l}^{m}, s_{l+1}^{m}\);
                Store transition \(\left(s_{l}^{m}, a_{l}^{m}, r_{l}^{m}, s_{l+1}^{m}\right)\) in \(\mathbf{B}_{\mathbf{m}}\);
        end
    end
    \(\mathbf{B}=\left(\mathbf{B}_{1}, \ldots, \mathbf{B}_{\mathbf{m}}, \ldots, \mathbf{B}_{\mathrm{M}}\right) ;\)
    Return(B);
```

```
Algorithm 3: LAU (Local Agent Updating)
    Input:
        B: on-policy data; \(m\) : the \(m\) th agent
        \(\theta_{m}^{Q}\) : set of parameters for the local critic network;
        \(\theta_{m}^{\mu}\) : set of parameters for the local actor network;
        \(\left(\theta_{m}^{Q^{\prime}}, \theta_{m}^{\mu^{\prime}}\right)\) : sets of parameters for the target network;
    Output:
        \(\theta_{m}^{Q}\) : new parameters for the \(m\) th critic network;
        \(\theta_{m}^{\mu}\) : new parameters for the \(m\) th actor network;
        \(\left(\theta_{m}^{Q^{\prime}}, \theta_{m}^{\mu^{\prime}}\right)\) : new parameters for the target network;
    Sample a random minibatch of \(N_{b}\) transitions
    \(\left(\boldsymbol{S}_{i}, \boldsymbol{A}_{i}, \boldsymbol{R}_{i}, \boldsymbol{S}_{i+1}\right)\) from B;
    Set \(y_{i}^{m}=\boldsymbol{R}_{i}(m)+\gamma Q^{\prime}\left(\boldsymbol{S}_{i+1}\left|\mu^{\prime}\left(\boldsymbol{S}_{i+1} \mid \theta_{m}^{\mu^{\prime}}\right)\right| \theta_{m}^{Q^{\prime}}\right)\);
    Update the critic parameters \(\theta_{m}^{Q}\) by minimizing the
    loss: \(L_{\text {critic }}^{m}=\frac{1}{N_{b}} \sum_{i}\left(y_{i}^{m}-Q\left(\boldsymbol{S}_{i}, \boldsymbol{A}_{i} \mid \theta_{m}^{Q}\right)\right)^{2}\);
    Update the actor parameters \(\theta_{m}^{\mu}\) by minimizing the
    loss: \(L_{\text {actor }}^{m}=-\frac{1}{N_{b}} \sum_{i} Q\left(\boldsymbol{S}_{i}, \mu\left(\boldsymbol{S}_{i} \mid \theta_{m}^{\mu}\right) \mid \theta_{m}^{Q}\right) ;\)
    Update the target network:
    \(\theta_{m}^{Q^{\prime}} \leftarrow(1-\tau) \theta_{m}^{Q}+\tau \theta_{m}^{Q^{\prime}}, \theta_{m}^{\mu^{\prime}} \leftarrow(1-\tau) \theta_{m}^{\mu}+\tau \theta_{m}^{\mu^{\prime}} ;\)
```

```
Algorithm 4: GAU(Global Agent Updating)
    Sample a random minibatch of \(N_{b}\) transition
        \(\left(\boldsymbol{S}_{i}, \boldsymbol{A}_{i}, \boldsymbol{R}_{i}, \boldsymbol{S}_{i+1}\right)\) from B;
    Calculate \(r_{i}^{G}\) from Eq.(17).
    Set \(y_{i}^{G}=r_{i}^{G}+\gamma Q_{G}^{\prime}\left(\boldsymbol{S}_{i+1}\left|\boldsymbol{\mu}_{G}^{\prime}\left(\boldsymbol{S}_{i+1} \mid \theta_{G}^{\boldsymbol{\mu}^{\prime}}\right)\right| \theta_{G}^{Q^{\prime}}\right)\);
    Update the critic parameter \(\theta_{G}^{Q}\) by minimizing the loss:
        \(L_{\text {critic }}^{G}=\frac{1}{N_{b}} \sum_{i}\left(y_{i}^{G}-Q_{G}\left(\boldsymbol{S}_{i}, \boldsymbol{A}_{i} \mid \theta_{G}^{Q}\right)\right)^{2} ;\)
    Update the actor parameter \(\theta_{G}^{\boldsymbol{\mu}}\) by minimizing the loss:
        \(L_{\text {actor }}^{G}=-\frac{1}{N_{b}} \sum_{i} Q_{G}\left(\boldsymbol{S}_{i}, \boldsymbol{\mu}_{\boldsymbol{G}}\left(\boldsymbol{S}_{i} \mid \theta_{G}^{\boldsymbol{\mu}}\right) \mid \theta_{G}^{Q}\right) ;\)
    Update the target networks:
    \(\theta_{G}^{Q^{\prime}} \leftarrow(1-\tau) \theta_{G}^{Q}+\tau \theta_{G}^{Q^{\prime}}, \theta_{G}^{\mu^{\prime}} \leftarrow(1-\tau) \theta_{G}^{\mu}+\tau \theta_{G}^{\mu^{\prime}}\)
```

TABLE I
Comparisons of waiting time and speed between COMMA-DDPG and other traditional RL methods.

| Method | Waiting Time | Average Speed |
| :--- | :--- | :--- |
| Fixed | 750628 | 19 |
| IntelliLight [7] | xxx | xx |
| MADDPG [34] | 420561 | 20 |
| TD3 [36] | 716481 | 20 |
| PPO [37] | 873585 | 12 |
| CGRL [38] | xxx | xx |
| Presslight [26] | xxx | xx |
| CoLight [27] | xxx | xx |
| COMMA-DDPG w/o Global Agent | xxx | xxx |
| COMMA-DDPG with Global Agent | 269747 | 43 |

Fig. 4. Time and space diagram.

can control the behaviors of each traffic light with a plugin program and use it as the simulation software needed for performance evaluation.

## B. Results

To train our method, the fixed-time control model was first used to pretrain our COMMA-DDPG model for speeding up the efficiency of training. The base line is a fixed strategy. Three SoTA methods were compared in this paper; that is, CGRL [38], MADDPG [34], TD3 [36], PPO [37], Presslight [26], IntelliLight [7], CoLight [27]. Table 1 shows the comparisons of waiting time and average speed of vehicles among different methods. Clearly, our method performs better than the fixed-time model and other SoTA methods. Table 2 shows the comparisons of throughput between COMMA-DDPG and other methods at different intersections. Due to the control of the global agent, our method performs much better than other methods. In algorithm 3 and 4, there is a soft update $\tau$ to update the network parameters. Table 3 shows the effects of change of $\tau$ to the training result in different situations. It means better performance can be gained if the model is not changed frequently. DDPG is an off-policy method. In

![](https://cdn.mathpix.com/cropped/f092affd-63af-426b-a864-95c9820fa590-08.jpg?height=286&width=445&top_left_y=2277&top_left_x=387)
Fig. 4. Time and space diagram.

TABLE II
Comparisons of throughput between COMMA-DDPG and other traditional RL methods.
| Method | I1 | I2 | I3 | I4 | I5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Fixed | 1530 | 1560 | 1996 | 2288 | 2291 |
| MADDPG | 1782 | 1819 | 2098 | 1896 | 2400 |
| TD3 | 1370 | 1394 | 1787 | 2070 | 2147 |
| PPO | 979 | 957 | 1206 | 1517 | 1619 |
| COMMA-DDPG | 2225 | 2310 | 2784 | 3052 | 2868 |


TABLE III
Comparisons of $\tau$ between random sample and fixed.
| Updating Ratio $\tau$ | Waiting Time | Average Speed |
| :--- | :--- | :--- |
| $\operatorname{random}(0,1)$ | 436538 | 36 |
| $\operatorname{random}(0.8,1)$ | 626936 | 27 |
| random(0.9, 1) | 675703 | 26 |
| $\tau=0.995$ | 269747 | 43 |


Algorithm 2, an on-policy data collection method is proposed to train the agents. The results in Table 4 illustrate the theory we mentioned earlier, that is, using on policy training can achieve better results.

Fig 4 shows that the distance between the two parallel lines is the Green Band, and its slope represents the driving speed. It shows that even during peak working hours, we can continue to pass through all intersections in the system without being hindered by red lights if we use the average speed as the designed continuous speed to drive.

## VI. Conclusions

This paper proposed a novel cooperative RL architecture to handle cooperation problems by adding a global agent. Since the global agent knows all the intersection information, it can guide the local agent to make better actions in the training process, so that the local agent does not use random noise to randomly explore the environment, but has a directional direction. explore. Since RL training requires a large amount of data, we hope to add it to RL through data augmentation in the future, so that training can be more efficient.

## VII. Appendix for Convergence Proof

In this section, we will prove that value function in our method will actually converge.

Definition VII.1. A metric space $\langle M, d\rangle$ is complete (or Cauchy) if and only if all Cauchy sequences in $M$ will converge to $M$. In other words, in a complete metric space, for any point sequence $a_{1}, a_{2}, \cdots \in M$, if the sequence is Cauchy, then the sequence converges to $M$ :

$$
\lim _{n \rightarrow \infty} a_{n} \in M .
$$

Definition VII.2. Let (X,d) be a complete metric space. Then, a map $T: X \rightarrow X$ is called a contraction mapping on $X$ if there exists $q \in[0,1)$ such that $d(T(x), T(y))<q d(x, y)$, $\forall x, y \in X$.

TABLE IV
Comparisons between on-policy and off-policy training.
| Method | Waiting Time | Average Speed |
| :--- | :--- | :--- |
| on-policy | 269747 | 43 |
| off-policy | 275868 | 29 |


Theorem 1 (Banach fixed-point theorem). Let ( $X, d$ ) be a nonempty complete metric space with a contraction mapping $T$ $: X \rightarrow X$. Then $T$ admits a unique fixed-point $x^{*}$ in $X$. i.e. $T\left(x^{*}\right)=x^{*}$.

Theorem 2 (Gershgorin circle theorem). Let $A$ be a complex $n \times n$ matrix, with entries $a_{i j}$. For $i \in 1,2, \ldots, n$, let $R_{i}$ be the sum of the absolute of values of the non-diagonal entries in the $i^{\text {th }}$ row:

$$
R_{i}=\sum_{j=0, j \neq i}^{n}\left|a_{i j}\right| .
$$

Let $D\left(a_{i i}, R_{i}\right) \subseteq \mathbb{C}$ be a closed disc centered at $a_{i i}$ with radius $R_{i}$, and every eigenvalue of $A$ lies within at least one of the Gershgorin discs $D\left(a_{i i}, R_{i}\right)$.

Lemma 3. We claim that the value function of RL can actually converge, and we also apply it to traffic control.

Proof. The value function is to calculate the value of each state, which is defined as follows:

$$
\begin{aligned}
& V^{\pi}(s)=\sum_{a} \pi(a \mid s) \sum_{s^{\prime}, r} p\left(s^{\prime}, r \mid s, a\right)\left[r+\gamma V^{\pi}\left(s^{\prime}\right)\right] \\
& =\sum_{a} \pi(a \mid s) \sum_{s^{\prime}, r} p\left(s^{\prime}, r \mid s, a\right) r \\
& +\sum_{a} \pi(a \mid s) \sum_{s^{\prime}, r} p\left(s^{\prime}, r \mid s, a\right)\left[\gamma V^{\pi}\left(s^{\prime}\right)\right] .
\end{aligned}
$$

Since the immediate reward is determined, it can be regarded as a constant term relative to the second term. Assuming that the state is finite, we express the state value function in matrix form below. Set the state set $S=\left\{S_{0}, S_{1}, \cdots, S_{n}\right\}, V^{\pi}=$ $\left\{V^{\pi}\left(s_{0}\right), V^{\pi}\left(s_{1}\right), \cdots, V^{\pi}\left(s_{n}\right)\right\}^{T}$, and the transition matrix is

$$
P^{\pi}=\left(\begin{array}{cccc}
0 & P_{0,1}^{\pi} & \cdots & P_{0, n}^{\pi} \\
P_{1,0}^{\pi} & 0 & \cdots & P_{1, n}^{\pi} \\
\cdots & \cdots & \cdots & \cdots \\
P_{n, 0}^{\pi} & P_{n, 1}^{\pi} & \cdots & 0
\end{array}\right),
$$

where $P_{i, j}^{\pi}=\sum_{a} \pi\left(a \mid s_{i}\right) p\left(s_{j}, r \mid s_{i}, a\right)$. The constant term is expressed as $R^{\pi}=\left\{R_{0}, R_{1}, \cdots, R_{n}\right\}^{T}$. Then we can rewrite the state-value function as:

$$
V^{\pi}=R^{\pi}+\lambda P^{\pi} V^{\pi} .
$$

Above we define the state value function vector as $V^{\pi}=$ $\left\{V^{\pi}\left(s_{0}\right), V^{\pi}\left(s_{1}\right), \cdots, V^{\pi}\left(s_{n}\right)\right\}^{T}$, which belongs to the value function space $V$. We consider $V$ to be an n-dimensional vector full space, and define the metric of this space is the infinite norm. It means:

$$
d(u, v)=\|u-v\|_{\infty}=\max _{s \in S}|u(s)-v(s)|, \forall u, v \in V
$$

Since $\langle V, d\rangle$ is the full space of vectors, $V$ is a complete metric space. Then, the iteration result of the state value function is $u_{\text {new }}=T^{\pi}(u)=R^{\pi}+\lambda P^{\pi} u$. We can show that it is a contraction mapping.

$$
\begin{aligned}
d\left(T^{\pi}(u), T^{\pi}(v)\right) & =\left\|\left(R^{\pi}+\lambda P^{\pi} u\right)-\left(R^{\pi}+\lambda P^{\pi} v\right)\right\|_{\infty} \\
& =\left\|\lambda P^{\pi}(u-v)\right\|_{\infty} \\
& \leq\left\|\lambda P^{\pi}\right\| u-v\left\|_{\infty}\right\|_{\infty}
\end{aligned}
$$

From Theorem 2, we can show that every eigenvalue of $P^{\pi}$ is in the disc centered at $(0,0)$ with radius 1. That is, the maximum absolute value of eigenvalue will be less than 1 .

$$
\begin{aligned}
d\left(T^{\pi}(u), T^{\pi}(v)\right) & \leq\left\|\lambda P^{\pi}\right\| u-v\left\|_{\infty}\right\|_{\infty} \\
& \leq \lambda\|u-v\|_{\infty} \\
& =\lambda d(u, v)
\end{aligned}
$$

From the Theorem 1, Eq.(2) converges to only $V^{\pi}$. $\square$

## References

[1] S. Alemzadeh, R. Moslemi, R. Sharma, and M. Mesbahi, "Adaptive traffic control with deep reinforcement learning: Towards state-of-theart and beyond," arXiv preprint arXiv:2007.10960, 2020. 1
[2] G. Zheng, X. Zang, N. Xu, H. Wei, Z. Yu, V. Gayah, K. Xu, and Z. Li, "Diagnosing reinforcement learning for traffic signal control," arXiv preprint arXiv:1905.04716, 2019. 1, 2
[3] H. Wei, G. Zheng, V. Gayah, and Z. Li, "Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation," ACM SIGKDD Explorations Newsletter, vol. 22, no. 2, pp. 12-18, 2021. 1, 7
[4] P. Mannion, J. Duggan, and E. Howley, "An experimental review of reinforcement learning algorithms for adaptive traffic signal control," Autonomic road transport support systems, pp. 47-66, 2016. 1
[5] T. T. Pham, T. Brys, M. E. Taylor, T. Brys, M. M. Drugan, P. Bosman, M.-D. Cock, C. Lazar, L. Demarchi, D. Steenhoff et al., "Learning coordinated traffic light control," in Proceedings of the Adaptive and Learning Agents workshop (at AAMAS-13), vol. 10. IEEE, 2013, pp. 1196-1201. 1
[6] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," Proceedings of Learning, Inference and Control of Multi-Agent Systems (at NIPS 2016), 2016. 1
[7] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2018, pp. 2496-2505. 1, 8
[8] I. Arel, C. Liu, T. Urbanik, and A. G. Kohls, "Reinforcement learningbased multi-agent system for network traffic signal control," IET Intelligent Transport Systems, vol. 4, no. 2, pp. 128-135, 2010. 1
[9] J. A. Calvo and I. Dusparic, "Heterogeneous multi-agent deep reinforcement learning for traffic lights control." in AICS, 2018, pp. 2-13. 1
[10] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 3, pp. 1086-1095, 2019. 1, 5
[11] T. Nishi, K. Otaki, K. Hayakawa, and T. Yoshimura, "Traffic signal control based on reinforcement learning with graph convolutional neural nets," in 2018 21st International Conference on Intelligent Transportation Systems (ITSC). IEEE, 2018, pp. 877-883. 1, 5
[12] S. S. Mousavi, M. Schukat, and E. Howley, "Traffic light control using deep policy-gradient and value-function-based reinforcement learning," IET Intelligent Transport Systems, vol. 11, no. 7, pp. 417-423, 2017. 1, 5
[13] M. Aslani, M. S. Mesgari, and M. Wiering, "Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disruption events," Transportation Research Part C: Emerging Technologies, vol. 85, pp. 732-752, 2017. 1, 2
[14] M. Aslani, S. Seipel, M. S. Mesgari, and M. Wiering, "Traffic signal optimization through discrete and continuous reinforcement learning with robustness analysis in downtown tehran," Advanced Engineering Informatics, vol. 38, pp. 639-655, 2018. 1
[15] H. Pang and W. Gao, "Deep deterministic policy gradient for traffic signal control of single intersection," in 2019 Chinese Control And Decision Conference (CCDC). IEEE, 2019, pp. 5861-5866. 1, 3
[16] H. Wu, "Control method of traffic signal lights based on ddpg reinforcement learning," in Journal of Physics: Conference Series, vol. 1646, no. 1. IOP Publishing, 2020, p. 012077. 1, 3
[17] T. P. Lillicrap, J. J. Hunt, A. Pritzel, N. Heess, T. Erez, Y. Tassa, D. Silver, and D. Wierstra, "Continuous control with deep reinforcement learning," arXiv preprint arXiv:1509.02971, 2015. 1, 3
[18] R. P. Roess, E. S. Prassas, and W. R. McShane, Traffic engineering. Pearson/Prentice Hall, 2004. 2

[19] M. Fellendorf, "Vissim: A microscopic simulation tool to evaluate actuated signal control including bus priority," in 64th Institute of Transportation Engineers Annual Meeting, vol. 32. Springer, 1994, pp. 1-9. 2
[20] P. Mirchandani and L. Head, "A real-time traffic signal control system: architecture, algorithms, and analysis," Transportation Research Part C: Emerging Technologies, vol. 9, no. 6, pp. 415-432, 2001. 2
[21] G. Zheng, Y. Xiong, X. Zang, J. Feng, H. Wei, H. Zhang, Y. Li, K. Xu, and Z. Li, "Learning phase competition for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1963-1972. 2
[22] P. Lowrie, Scats, sydney co-ordinated adaptive traffic system: A traffic responsive method of controlling urban traffic. Darlinghurst, NSW, Australia, 1990. 2
[23] P. Hunt, D. Robertson, R. Bretherton, and R. Winton, "SCOOT - a traffic responsive method of coordinating signals," Transport and Road Research Laboratory (TRRL), Tech. Rep., 1981. 2
[24] C. J. Watkins and P. Dayan, "Q-learning," Machine learning, vol. 8, no. 3-4, pp. 279-292, 1992. 2
[25] M. Abdoos, N. Mozayani, and A. L. Bazzan, "Traffic light control in non-stationary environments based on multiagent q-learning," in 2011 14th International IEEE conference on intelligent transportation systems (ITSC). IEEE, 2011, pp. 1580-1585. 2
[26] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 1290-1298. 2, 8
[27] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1913-1922. 2, 8
[28] Y. Xiong, G. Zheng, K. Xu, and Z. Li, "Learning traffic signal control from demonstrations," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 2289-2292. 2
[29] E. N. Barron and H. Ishii, "The bellman equation for minimizing the maximum cost," Nonlinear Analysis: Theory, Methods and Applications, vol. 13, no. 9, pp. 1067-1090, 1989. 3, 4
[30] T. Hester, M. Vecerik, O. Pietquin, M. Lanctot, T. Schaul, B. Piot, D. Horgan, J. Quan, A. Sendonaris, I. Osband et al., "Deep Q-learning from demonstrations," in Proceedings of the AAAI Conference on Artificial Intelligence, 2018. 3
[31] H. Van Hasselt, A. Guez, and D. Silver, "Deep reinforcement learning with double Q-learning," Proceedings of the AAAI Conference on Artificial Intelligence, vol. 30, no. 1, 2016. 3, 4
[32] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski et al., "Human-level control through deep reinforcement learning," nature, vol. 518, no. 7540, pp. 529-533, 2015. 4
[33] L. E. Owen, Y. Zhang, L. Rao, and G. McHale, "Traffic flow simulation using corsim," in 2000 Winter Simulation Conference Proceedings (Cat. No. OOCH37165), vol. 2. IEEE, 2000, pp. 1143-1147. 5, 7
[34] J. K. Gupta, M. Egorov, and M. Kochenderfer, "Cooperative multi-agent control using deep reinforcement learning," in International Conference on Autonomous Agents and Multiagent Systems. Springer, 2017, pp. 66-83. 5, 8
[35] L. Matignon, G. J. Laurent, and N. Le Fort-Piat, "Hysteretic q-learning: an algorithm for decentralized reinforcement learning in cooperative multi-agent teams," in 2007 IEEE/RSJ International Conference on Intelligent Robots and Systems. IEEE, 2007, pp. 64-69. 5
[36] S. Fujimoto, H. Hoof, and D. Meger, "Addressing function approximation error in actor-critic methods," in International Conference on Machine Learning. PMLR, 2018, pp. 1587-1596. 8
[37] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017. 8
[38] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," in NIPS'16 Workshop on Learning, Inference and Control of Multi-Agent Systems, Dec. 2016. [Online]. Available: https://sites.google.com/site/malicnips2016/papers 8
