# Multi-Agent Reinforcement Learning for Traffic Signal Control through Universal Communication Method 

Qize Jiang ${ }^{1,2,3}$, Minhao Qin ${ }^{1,2,3}$, Shengmin Shi ${ }^{1,2,3}$, Weiwei Sun ${ }^{1,2,3}$ and Baihua Zheng ${ }^{4}$<br>${ }^{1}$ School of Computer Science, Fudan University<br>${ }^{2}$ Shanghai Key Laboratory of Data Science, Fudan University<br>${ }^{3}$ Shanghai Institute of Intelligent Electronics \& Systems<br>${ }^{4}$ School of Computing and Information Systems, Singapore Management University<br>\{qzjiang21,mhqin21\}@m.fudan.edu.cn, \{cmshi20,wwsun\}@fudan.edu.cn, bhzheng@smu.edu.sg


#### Abstract

How to coordinate the communication among intersections effectively in real complex traffic scenarios with multi-intersection is challenging. Existing approaches only enable the communication in a heuristic manner without considering the content/importance of information to be shared. In this paper, we propose a universal communication form UniComm between intersections. Uni-Comm embeds massive observations collected at one agent into crucial predictions of their impact on its neighbors, which improves the communication efficiency and is universal across existing methods. We also propose a concise network Uni-Light to make full use of communications enabled by UniComm. Experimental results on real datasets demonstrate that UniComm universally improves the performance of existing state-of-the-art methods, and UniLight significantly outperforms existing methods on a wide range of traffic situations. Source codes are available at https://github.com/zyr17/UniLight.


## 1 Introduction

Traffic congestion is a major problem in modern cities. While the use of traffic signal mitigates the congestion to a certain extent, most traffic signals are controlled by timers. Timerbased systems are simple, but their performance might deteriorate at intersections with inconsistent traffic volume. Thus, an adaptive traffic signal control method, especially controlling multiple intersections simultaneously, is required.

Existing conventional methods, such as SOTL [Cools et al., 2013], use observations of intersections to form better strategies, but they do not consider long-term effects of different signals and lack a proper coordination among intersections. Recently, reinforcement learning (RL) methods have showed promising performance in controlling traffic signals. Some of them achieve good performance in controlling traffic signals at a single intersection [Zheng et al., 2019a; Oroojlooy et al., 2020]; others focus on collaboration of multi-intersections [Wei et al., 2019b; Chen et al., 2020].

Multi-intersection traffic signal control is a typical multiagent reinforcement learning problem. The main challenges include stability, nonstationarity, and curse of dimensionality. Independent Q-learning splits the state-action value function into independent tasks performed by individual agents to solve the curse of dimensionality. However, given a dynamic environment that is common as agents may change their policies simultaneously, the learning process could be unstable.

To enable the sharing of information among agents, a proper communication mechanism is required. This is critical as it determines the content/amount of the information each agent can observe and learn from its neighboring agents, which directly impacts the amount of uncertainty that can be reduced. Common approaches include enabling the neighboring agents i) to exchange their information with each other and use the partial observations directly during the learning [El-Tantawy et al., 2013], or ii) to share hidden states as the information [Wei et al., 2019b; Yu et al., 2020]. While enabling communication is important to stabilize the training process, existing methods have not yet examined the impact of the content/amount of the shared information. For example, when each agent shares more information with other agents, the network needs to manage a larger number of parameters and hence converges in a slower speed, which actually reduces the stability. As reported in [Zheng et al., 2019b], additional information does not always lead to better results. Consequently, it is very important to select the right information for sharing.

Motivated by the deficiency in the current communication mechanism adopted by existing methods, we propose a universal communication form UniComm. To facilitate the understanding of UniComm, let's consider two neighboring intersections $I_{i}$ and $I_{j}$ connected by a unidirectional road $R_{i, j}$ from $I_{i}$ to $I_{j}$. If vehicles in $I_{i}$ impact $I_{j}$, they have to first pass through $I_{i}$ and then follow $R_{i, j}$ to reach $I_{j}$. This observation inspires us to propose UniComm, which picks relevant observations from an agent $A_{i}$ who manages $I_{i}$, predicts their impacts on road $R_{i, j}$, and only shares the prediction with its neighboring agent $A_{j}$ that manages $I_{j}$. We conduct a theoretical analysis to confirm that UniComm does pass the most important information to each intersection.

While UniComm addresses the inefficiency of the current communication mechanism, its strength might not be fully achieved by existing methods, whose network structures are designed independent of UniComm. We therefore design UniLight, a concise network structure based on the observa-
tions made by an intersection and the information shared by UniComm. It predicts the Q-value function of every action based on the importance of different traffic movements.

In brief, we make three main contributions in this paper. Firstly, we propose a universal communication form UniComm in multi-intersection traffic signal control problem, with its effectiveness supported by a thorough theoretical analysis. Secondly, we propose a traffic movement importance based network UniLight to make full use of observations and UniComm. Thirdly, we conduct experiments to demonstrate that UniComm is universal for all existing methods, and UniLight can achieve superior performance on not only simple but also complicated traffic situations.

## 2 Related Works

Based on the number of intersections considered, traffic signal control problem (TSC) can be clustered into i) single intersection traffic signal control (S-TSC) and ii) multiintersection traffic signal control (M-TSC).
S-TSC. S-TSC is a sub-problem of M-TSC, as decentralized multi-agent TSC is widely used. Conventional methods like SOTL choose the next phase by current vehicle volumes with limited flexibility. As TSC could be modelled as a Markov Decision Process (MDP), many recent methods adopt reinforcement learning (RL) [van Hasselt et al., 2016; Mnih et al., 2016; Haarnoja et al., 2018; Ault et al., 2020]. In RL, agents interact with the environment and take rewards from the environment, and different algorithms are proposed to learn a policy that maximizes the expected cumulative reward received from the environment. Many algorithms [Zheng et al., 2019a; Zang et al., 2020; Oroojlooy et al., 2020] though perform well for S-TSC, their performance at M-TSC is not stable, as they suffer from a poor generalizability and their models are hard to train.
M-TSC. Conventional methods for M-TSC mainly coordinate different traffic signals by changing their offsets, which only works for a few pre-defined directions and has low efficiency. When adapting RL based methods from single intersection to multi-intersections, we can treat every intersection as an independent agent. However, due to the unstable and dynamic nature of the environment, the learning process is hard to converge [Bishop, 2006; Nowé et al., 2012]. Many methods have been proposed to speedup the convergence, including parameter sharing and approaches that design different rewards to contain neighboring information [Chen et al., 2020]. Agents can also communicate with their neighboring agents via either direct or indirect communication. The former is simple but results in a very large observation space [El-Tantawy et al., 2013; Arel et al., 2010]. The latter relies on the learned hidden states and many different methods [Nishi et al., 2018; Wei et al., 2019b; Chen et al., 2020] have been proposed to facilitate a better generation of hidden states and a more cooperative communication among agents. While many methods show good performance in experiments, their communication is mainly based on hidden states extracted from neighboring intersections. They neither examine the content/importance of the information, nor consider what is the key information that has to be passed from an agent to a neighboring agent. This makes the learning process of hidden states more difficult, and models may fail to learn a reasonable result when the environment is complicated. Our objective is to develop a communication mechanism that has a solid theoretical foundation and meanwhile is able to achieve a good performance.

## 3 Problem Definition

We consider M-TSC as a Decentralized Partially Observable Markov Decision Process (Dec-POMDP) [Oliehoek et al., 2016], which can be described as a tuple $\mathcal{G}=$ $\langle\mathcal{S}, \mathcal{A}, P, r, \mathcal{Z}, O, N, \gamma\rangle$. Let $s \in \mathcal{S}$ indicate the current true state of the environment. Each agent $i \in \mathcal{N}:=1, \cdots, N$ chooses an action $a_{i} \in \mathcal{A}$, with $\boldsymbol{a}:=\left[a_{i}\right]_{i=1}^{N} \in \mathcal{A}^{N}$ referring to the joint action vector formed. The joint action then transits the current state $s$ to another state $s^{\prime}$, according to the state transition function $P\left(\boldsymbol{s}^{\prime} \mid \boldsymbol{s}, \boldsymbol{a}\right): \mathcal{S} \times \mathcal{A}^{N} \times \mathcal{S} \rightarrow[0,1]$. The environment gets the joint reward by reward function $r(\boldsymbol{s}, \boldsymbol{a}): S \times \mathcal{A}^{N} \rightarrow \mathbb{R}$. Each agent $i$ can only get partial observation $z \in \mathcal{Z}$ according to the observation function $O(s, i): \mathcal{S} \times i \rightarrow \mathcal{Z}$. The objective of all agents is to maximize the cumulative joint reward $\sum_{i=0}^{\infty} \gamma^{i} r\left(\boldsymbol{s}_{i}, \boldsymbol{a}_{i}\right)$, where $\gamma \in[0,1]$ is the discount factor.

Following CoLight [Wei et al., 2019b] and MPLight [Chen et al., 2020], we define M-TSC in Problem 1. We plot the schematic of two adjacent 4-arm intersections in Figure 1 to facilitate the understanding of following definitions.
Definition 1. An intersection $I_{i} \in \mathcal{I}$ refers to the start or the end of a road. If an intersection has more than two approaching roads, it is a real intersection $I_{i}^{R} \in \mathcal{I}^{R}$ as it has a traffic signal. We assume that no intersection has exactly two approaching roads, as both approaching roads have only one outgoing direction and the intersection could be removed by connecting two roads into one. If the intersection has exactly one approaching road, it is a virtual intersection $I_{i}^{V} \in \mathcal{I}^{V}$, which usually refers to the border intersections of the environment, such as $I_{2}$ to $I_{7}$ in Figure 1. The neighboring intersections $\mathcal{I}_{i}^{N}$ of $I_{i}$ is defined as $\mathcal{I}_{i}^{N}=\left\{I_{j} \mid R_{i, j} \in \mathcal{R}\right\} \cup\left\{I_{j} \mid R_{j, i} \in \mathcal{R}\right\}$, where roads $R_{i, j}$ and $\mathcal{R}$ are defined in Definition 2.
Definition 2. A Road $R_{i, j} \in \mathcal{R}$ is a unidirectional edge from intersection $I_{i}$ to another intersection $I_{j} . \mathcal{R}$ is the set of all valid roads. We assume each road has multiple lanes, and each lane belongs to exactly one traffic movement, which is defined in Definition 3.
Definition 3. A traffic movement $T_{x, i, y}$ is defined as the traffic movement travelling across $I_{i}$ from entering lanes on road $R_{x, i}$ to exiting lanes on road $R_{i, y}$. For a 4-arm intersection, there are 12 traffic movements. We define the set of traffic movements passing $I_{i}$ as $\mathcal{T}_{i}=\left\{T_{x, i, y} \mid x, y \in\right.$ $\left.\mathcal{I}_{i}^{N}, R_{x, i}, R_{i, y} \in \mathcal{R}\right\} . T_{3,0,4}$ and $T_{7,1,6}$ represented by orange dashed lines in Figure 1 are two example traffic movements.

Definition 4. A vehicle route is defined as a sequence of roads $V$ with a start time $e \in \mathbb{R}$ that refers to the time when the vehicle enters the environment. Road sequence $V=\left\langle R^{1}, R^{2}, \cdots, R^{n}\right\rangle$, with a traffic movement $T$ from $R^{i}$ to $R^{i+1}$ for every $i \in[1, n-1]$. We assume that all vehicle

![](https://cdn.mathpix.com/cropped/8fd3e6c8-2706-48b7-a133-14028a36ce26-3.jpg?height=574&width=851&top_left_y=183&top_left_x=185)
Figure 1: Visualization of two adjacent 4-arm intersections and their corresponding definitions, and 8 phases. Phase \#6 is activated in $I_{1}$. We omit the turn-right traffic movements in all phases as they are always permitted in countries following right-handed driving.

routes start from/end in virtual intersections. $\mathcal{V}$ is the set of all valid vehicle routes. $V_{0}$ in Figure 1 is one example.

Definition 5. A traffic signal phase $P_{i}$ is defined as a set of permissible traffic movements at $I_{i}$. The bottom of Figure 1 shows eight phases. $\mathcal{A}_{i}$ denotes the complete set of phases at $I_{i}$, i.e., the action space for the agent of $I_{i}$.
Problem 1. In multi-intersection traffic signal control (M-TSC), the environment consists of intersections $\mathcal{I}$, roads $\mathcal{R}$, and vehicle routes $\mathcal{V}$. Each real intersection $I_{i}^{R} \in \mathcal{I}^{R}$ is controlled by an agent $A_{i}$. Agents perform actions between time interval $\Delta t$ based on their policies $\pi_{i}$. At time step $t, A_{i}$ views part of the environment $z_{i}$ as its observation, and tries to take an optimal action $a_{i} \in \mathcal{A}_{i}$ (i.e., a phase to set next) that can maximize the cumulative joint reward r.

As we define the M-TSC problem as a Dec-POMDP problem, we have the following RL environment settings.
True state $\boldsymbol{s}$ and partial observation $\boldsymbol{z}$. At time step $t \in \mathbb{N}$, agent $A_{i}$ has the partial observation $z_{i}^{t} \subseteq s^{t}$, which contains the average number of vehicles $n_{x, i, y}$ following traffic movement $T_{x, i, y} \in \mathcal{T}_{i}$ and the current phase $P_{i}^{t}$.
Action $\boldsymbol{a}$. After receiving the partial observation $z_{i}^{t}$, agent $A_{i}$ chooses an action $a_{i}^{t}$ from its candidate action set $\mathcal{A}_{i}$ corresponding to a phase in next $\Delta t$ time. If the activated phase $P_{i}^{t+1}$ is different from current phase $P_{i}^{t}$, a short all-red phase will be added to avoid collision.
Joint reward $r$. In M-TSC, we want to minimize the average travel time, which is hard to optimize directly, so some alternative metrics are chosen as immediate rewards. In this paper, we set the joint reward $r^{t}=\sum_{I_{i} \in \mathcal{I}^{R}} r_{i}^{t}$, where $r_{i}^{t}=-\overline{n_{x, i, y}^{t+1}}$, s.t. $x, y \in \mathcal{I}_{i}^{N} \wedge T_{x, i, y} \in \mathcal{T}_{i}$ indicates the reward received by $I_{i}$, with $n_{x, i, y}$ the average vehicle number on the approaching lanes of traffic movement $T_{x, i, y}$.

## 4 Methods

In this section, we first propose UniComm, a new communication method, to improve the communication efficiency among agents; we then construct UniLight, a new controlling algorithm, to control signals with the help of UniComm. We use Multi-Agent Deep Q Learning with double Q learning and dueling network as the basic reinforcement learning structure. Figure 2 illustrates the newly proposed model, and the pseudo codes of UniComm and UniLight are presented in our technique report [Jiang et al., 2022].

### 4.1 UniComm

The ultimate goal to enable communication between agents is to mitigate the nonstationarity caused by decentralized multiagent learning. Sharing of more observations could help improve the stationarity, but it meanwhile suffers from the curse of dimensionality.

In existing methods, neighboring agents exchange hidden states or observations via communication. However, as mentioned above, there is no theoretical analysis on how much information is sufficient and which information is important. While with deep learning and back propagation method, we expect the network to be able to recognize information importance via well-designed structures such as attention. Unfortunately, as the training process of reinforcement learning is not as stable as that of supervised learning, the less useful or useless information might affect the convergence speed significantly. Consequently, how to enable agents to communicate effectively with their neighboring agents becomes critical. Consider intersection $I_{0}$ in Figure 1. Traffic movements such as $T_{4,0,2}$ and $T_{3,0,4}$ will not pass $R_{0,1}$, and hence their influence to $I_{1}$ is much smaller than $T_{2,0,1}$. Accordingly, we expect the information related to $T_{4,0,2}$ and $T_{3,0,4}$ to be less relevant (or even irrelevant) to $I_{1}$, as compared with information related to $T_{2,0,4}$. In other words, when $I_{0}$ communicates with $I_{1}$ and other neighboring intersections, ideally $I_{0}$ is able to pass different information to different neighbors.

We propose to share only important information with neighboring agents. To be more specific, we focus on agent $A_{1}$ on intersection $I_{1}$ which learns maximizing the cumulative reward of $r_{1}$ via reinforcement learning and evaluate the importance of certain information based on its impact on $r_{1}$.

We make two assumptions in this work. First, spillback that refers to the situation where a lane is fully occupied by vehicles and hence other vehicles cannot drive in never happens. This simplifies our study as spillback rarely happens and will disappear shortly even when it happens. Second, within action time interval $\Delta t$, no vehicle can pass though an entire road. This could be easily fulfilled, because $\Delta t$ in M-TSC is usually very short (e.g. $10 s$ in our settings).

Under these assumptions, we decompose reward $r_{1}^{t}$ as follows. Recall that the reward $r_{1}^{t}$ is defined as the average of $n_{x, 1, y}$ with $T_{x, 1, y} \in \mathcal{T}_{1}$ being a traffic movement. As the number of traffic movements $\left|\mathcal{T}_{1}\right|$ w.r.t. intersection $I_{1}$ is a constant, for convenience, we analyze the sum of $n_{x, 1, y}$, i.e. $\left|\mathcal{T}_{1}\right| r_{1}$, and $r_{1}^{t}$ can be derived by dividing the sum by $\left|\mathcal{T}_{1}\right|$.

$$
\begin{aligned}
\left|\mathcal{T}_{1}\right| r_{1}^{t} & =\sum n_{x, 1, y}^{t+1} \\
& =\sum\left(\left(n_{x, 1, y}^{t}-m_{x, 1, y}^{t}\right)+l_{x, 1, y}^{t}\right) \\
& =f\left(z_{1}^{t}\right)+g\left(\boldsymbol{s}^{t}\right)
\end{aligned}
$$

![](https://cdn.mathpix.com/cropped/8fd3e6c8-2706-48b7-a133-14028a36ce26-4.jpg?height=410&width=1721&top_left_y=191&top_left_x=206)
Figure 2: UniComm and UniLight structure

In Eq. (1), we decompose $n_{x, 1, y}^{t+1}$ into three parts, i.e. current vehicle number $n_{x, 1, y}^{t}$, approaching vehicle number $l_{x, 1, y}^{t}$, and leaving vehicle number $m_{x, 1, y}^{t}$. Here, $n_{x, 1, y}^{t} \in z_{1}^{t}$ can be observed directly. All leaving vehicles in $m_{x, 1, y}^{t}$ are on $T_{x, 1, y}$ now and can drive into next road without the consideration of spillback (based on first assumption). $P_{1}^{t}$ is derived by $\pi_{1}$, which uses partial observation $z_{1}^{t}$ as input. Accordingly, $m_{x, 1, y}^{t}$ is only subject to $n_{x, 1, y}^{t}$ and $P_{1}^{t}$ that both are captured by the partial observation $z_{1}^{t}$. Therefore, approaching vehicle number $l_{x, 1, y}^{t}$ is the only variable affected by observations $o \notin z_{1}^{t}$. We define $f\left(z_{1}^{t}\right)=\sum\left(n_{x, 1, y}^{t}-m_{x, 1, y}^{t}\right)$ and $g\left(s^{t}\right)=\sum l_{x, 1, y}^{t}$, as shown in Eq. (2).

To help and guide an agent to perform an action, agent $A_{1}$ will receive communications from other agents. Let $c_{1}^{t}$ denote the communication information received by $A_{1}$ in time step $t$. In the following, we analyze the impact of $c_{1}^{t}$ on $A_{1}$.

For observation of next phase $z_{1}^{t+1}=\left\{n_{x, 1, y}^{t+1}, P_{1}^{t+1}\right\}$, we have i) $n_{x, 1, y}^{t+1}=n_{x, 1, y}^{t}+l_{x, 1, y}^{t}-m_{x, 1, y}^{t}$; and ii) $P_{1}^{t+1}=$ $\pi_{1}\left(z_{1}^{t}, c_{1}^{t}\right)$. As $n_{x, 1, y}^{t}$ and $m_{x, 1, y}^{t}$ are part of $z_{1}^{t}$, there is a function $Z_{1}$ such that $z_{1}^{t+1}=Z_{1}\left(z_{1}^{t}, c_{1}^{t}, l_{x, 1, y}^{t}\right)$. Consequently, to calculate $z_{1}^{t+1}$, the knowledge of $l_{x, 1, y}^{t}$, that is not in $z_{1}^{t}$, becomes necessary. Without loss of generality, we assume $l_{x, 1, y}^{t} \subseteq c_{1}^{t}$, so $z_{1}^{t+1}=Z_{1}\left(z_{1}^{t}, c_{1}^{t}\right)$. In addition, $z_{1}^{t+j}$ can be represented as $Z_{j}\left(z_{1}^{t}, c_{1}^{t}, c_{1}^{t+1}, \cdots, c_{1}^{t+j-1}\right)$. Specifically, we define $Z_{0}(\cdots)=z_{1}^{t}$, regardless of the input.

We define the cumulative reward of $A_{1}$ as $R_{1}$, which can be calculated as follows:

$$
\begin{aligned}
R_{1}^{t} & =\sum_{j=0}^{\infty} \gamma^{j} r_{1}^{t+j}=\sum_{j=0}^{\infty} \gamma^{j}\left(f\left(z_{1}^{t+j}\right)+g\left(s^{t+j}\right)\right) \\
& =\sum_{j=0}^{\infty} \gamma^{j}\left(f\left(Z_{j}\left(z_{1}^{t}, c_{1}^{t}, \cdots, c_{1}^{t+j-1}\right)\right)+g\left(s^{t+j}\right)\right)
\end{aligned}
$$

From above equation, we set $c_{1}^{t}$ as the future values of $l$ :

$$
c_{1}^{t}=\left\{g\left(s^{t}\right), g\left(s^{t+1}\right), \cdots\right\}=\left\{\sum l_{x, 1, y}^{t}, \sum l_{x, 1, y}^{t+1}, \cdots\right\}
$$

All other variables to calculate $R_{1}^{t}$ can be derived from $c_{1}^{t}$ :

$$
\begin{array}{ll}
c_{1}^{t+j}=c_{1}^{t} \backslash\left\{g\left(s^{t}\right), \cdots, g\left(s^{t+j-1}\right)\right\} & j \in \mathbb{N}+ \\
g\left(s^{t+k}\right) \in c_{1}^{t} & k \in \mathbb{N}
\end{array}
$$

Hence, it is possible to derive the cumulative rewards $R_{1}^{t}$ based on future approaching vehicle numbers of traffic movements $l_{x, 1, y}^{t} \mathrm{~s}$ from $c_{1}^{t}$, even if other observations remain unknown. As the conclusion is universal to all existing methods on the same problem definition regardless of the network structure, we name it as UniComm. Now we convert the problem of finding the cumulative reward $R_{1}^{t}$ to how to calculate approaching vehicle numbers $l_{x, 1, y}^{t}$ with current full observation $s^{t}$. As we are not aware of exact future values, we use existing observations in $s^{t}$ to predict $l_{x, 1, y}^{t+1}$.

We first calculate approaching vehicle numbers on next interval $\Delta t$. Take intersections $I_{0}, I_{1}$ and road $R_{0,1}$ for example, for traffic movement $T_{0,1, x}$ which passes intersections $I_{0}, I_{1}$, and $I_{x}$, approaching vehicle number $l_{0,1, x}$ depends on the traffic phase $P_{0}^{t+1}$ to be chosen by $A_{0}$. Let's revisit the second assumption. All approaching vehicles should be on $\boldsymbol{T}_{0,1}=\left\{T_{y, 0,1} \mid T_{y, 0,1} \in \mathcal{T}_{0}, y \in \mathcal{I}_{0}^{N}\right\}$, which belongs to $z_{0}^{t}$. As a result, $\boldsymbol{T}_{0,1}$ and the phase $P_{0}^{t+1}$ affect $l_{0,1, x}$ the most, even though there might be other factors.

We convert observations in $\mathcal{T}_{0}$ into hidden layers $\boldsymbol{h}_{0}$ for traffic movements by a fully-connected layer and ReLU activation function. As $P_{0}^{t+1}$ can be decomposed into the permission for every $T \in \mathcal{T}_{0}$, we use self-attention mechanism [Vaswani et al., 2017] between $\boldsymbol{h}_{0}$ with Sigmoid activation function to predict the permissions $\boldsymbol{g}_{0}$ of traffic movements in next phase, which directly multiplies to $\boldsymbol{h}_{0}$. This is because for traffic movement $T_{x, 0, y} \in \mathcal{T}_{0}$, if $T_{x, 0, y}$ is permitted, $h_{x, 0, y}$ will affect corresponding approaching vehicle numbers $l_{0, y, z}$; otherwise, it will become an all-zero vector and has no impact on $l_{0, y, z}$. Note that $R_{x, 0}$ and $R_{0, y}$ might have different numbers of lanes, so we scale up the weight by the lane numbers to eliminate the effect of lane numbers. Finally, we add all corresponding weighted hidden states together and use a fully-connected layer to predict $l_{0, y, z}$.

To learn the phase prediction $P_{0}^{t+1}$, a natural method is using the action $\boldsymbol{a}_{0}$ finally taken by the current network. However, as the network is always changing, even the result phase action $\boldsymbol{a}_{0}$ corresponding to a given $\boldsymbol{s}$ is not fixed, which makes phase prediction hard to converge. To have a more stable action for prediction, we use the action $a_{0}^{r}$ stored in the replay buffer of DQN as the target, which makes the phase prediction more stable and accurate. When the stored action $a_{0}^{r}$ is selected as the target, we decompose corresponding phase $P_{0}^{r}$ into the permissions $\boldsymbol{g}_{0}^{r}$ of traffic movements, and calculate the loss between recorded real permissions $\boldsymbol{g}_{0}^{r}$ and predicted permissions $\boldsymbol{g}_{0}^{p}$ as $L_{p}=$ BinaryCrossEntropy $\left(\boldsymbol{g}_{0}^{r}, \boldsymbol{g}_{0}^{p}\right)$.

For learning approaching vehicle numbers $l_{0, y, z}$ prediction, we get vehicle numbers of every traffic movement from replay buffer of DQN, and learn $l_{0, y, z}$ through recorded results $l_{0, y, z}^{r}$. As actions saved in replay buffer may be different from the current actions, when calculating volume prediction loss, different from generating UniComm, we use $\boldsymbol{g}_{0}^{r}$ instead of $\boldsymbol{g}_{0}$, i.e. $L_{v}=$ MeanSquaredError $\left(\boldsymbol{g}_{0}^{r} \cdot \boldsymbol{h}_{0}, l_{0, y, z}^{r}\right)$.

Based on how $c_{1}^{t}$ is derived, we also need to predict approaching vehicle number for next several intervals, which is rather challenging. Firstly, with off-policy learning, we can't really apply the selected action to the environment. Instead, we only learn from samples. Considering the phase prediction, while we can supervise the first phase taken by $A_{0}$, we, without interacting with the environment, don't know the real next state $s^{\prime} \sim P(s, a)$, as the recorded $a_{0}^{r}$ may be different from $a_{0}$. The same problem applies to the prediction of $l_{0, y, z}$ too. Secondly, after multiple $\Delta t$ time intervals, the second assumption might become invalid, and it is hard to predict $l_{0, y, z}$ correctly with only $z_{0}$. As the result, we argue that as it is less useful to pass unsupervised and incorrect predictions, we only communicate with one time step prediction.

### 4.2 UniLight

Although UniComm is universal, its strength might not be fully achieved by existing methods, because they do not consider the importance of exchanged information. To make better use of predicted approaching vehicle numbers and other observations, we propose UniLight to predict the Q-values.

Take prediction of intersection $I_{1}$ for example. As we predict $l_{x, 1, y}$ based on traffic movements, UniLight splits average number of vehicles $n_{x, 1, y}$, traffic movement permissions $\boldsymbol{g}_{1}$ and predictions $l_{x, 1, y}$ into traffic movements $T_{x, 1, y}$, and uses a fully-connected layer with ReLU to generate the hidden state $\boldsymbol{h}_{1}$. Next, considering one traffic phase $P$ that permits traffic movements $T_{P}$ among traffic movements $\mathcal{T}_{1}$ in $I_{1}$, we split the hidden states $\boldsymbol{h}_{1}$ into two groups $G_{1}=$ $\left\{h_{p} \mid T_{p} \in T_{P}\right\}$ and $G_{2}=\left\{h_{x} \mid h_{x} \in \boldsymbol{h}_{1}, T_{x} \notin T_{P}\right\}$, based on whether the corresponding movement is permitted by $P$ or not. As traffic movements in the same group will share the same permission in phase $P$, we consider that they can be treated equally and hence use the average of their hidden states to represent the group. Obviously, traffic movements in $G_{1}$ are more important than those in $G_{2}$, so we multiply the hidden state of $G_{1}$ with a greater weight to capture the importance. Finally, we concatenate two hidden states of groups and a number representing whether current phase is $P$ through a fully-connected layer to predict the final Q-value.

## 5 Experiments

We conduct our experiments on the microscopic traffic simulator CityFlow [Zhang et al., 2019], set the action time interval $\Delta t$ to $10 s$ and the all-red phase to $5 s$. We train our newly proposed methods and their competitors, including newly proposed ones and the existing ones selected for comparison, with 240, 000 frames on a cloud platform with 2 virtual Intel 8269CY CPU core and 4GB memory. We run all the experiments 4 times independently to pick the best one, which is then tested 10 times to get the average performance.

### 5.1 Experimental Setup

Datasets. We use the real-world datasets from four different cities, including Hangzhou (HZ), Jinan (JN), and Shanghai (SH) from China, and New York (NY) from USA. The HZ, JN, and NY datasets are publicly available [Wei et al., 2019b], and widely used in many related studies. Though these datasets are constructed based on real traffics, they have short simulation time, same road length, a small number of lanes, and vehicle trajectories are simulated. To simulate an environment that is much closer to reality, we construct SH dataset based on real taxi trajectories in Shanghai. The detail of SH dataset (including $S H_{1}$ and $S H_{2}$ ) can be found in our technique report [Jiang et al., 2022].
Competitors. To evaluate the effectiveness of newly proposed UniComm and UniLight, we implement five conventional TSC methods and six representative reinforcement learning M-TSC methods as competitors, which are listed below. (1) SOTL [Cools et al., 2013], a S-TSC method based on current vehicle numbers on every traffic movement; (2) MaxPressure [Varaiya, 2013], a M-TSC method that balances the vehicle numbers between two neighboring intersections; (3) MaxBand [Little et al., 1981] that maximizes the green wave time for both directions of a road; (4) TFP-TCC [Jiang et al., 2021] that predicts the traffic flow and uses traffic congestion control methods based on future traffic condition; (5) MARLIN [El-Tantawy et al., 2013] that uses Qlearning to learn joint actions for agents; (6) MA-A2C [Mnih et al., 2016], a general RL method with actor-critic structure and multiple agents; (7) MA-PPO [Schulman et al., 2017], a popular policy based method; (8) PressLight [Wei et al., 2019a], a RL based method motivated by MaxPressure; (9) CoLight [Wei et al., 2019b] that uses GAT for communication; (10) MPLight [Chen et al., 2020], a state-of-the-art M-TSC method that combines FRAP [Zheng et al., 2019a] and PressLight; and (11) AttendLight [Oroojlooy et al., 2020] that uses attention and LSTM to select best actions.
Performance Metrics. Following existing studies [Oroojlooy et al., 2020; Chen et al., 2020], we adopt the average travel time of all the vehicles as the performance metric to evaluate the performance of different control methods. We also evaluate other commonly-used metrics such as average delay and throughput, as well as their standard deviation in our technique report [Jiang et al., 2022].

### 5.2 Evaluation Results

Overall Performance. Table 1 reports the overall evaluating results. We focus on the results without UniComm, i.e., all competitors communicate in their original way, and UniLight runs without any communication. The numbers in bold indicate the best performance. We observe that RL based methods achieve better results than traditional methods in public datasets. However, in a complicated environment like $\mathrm{SH}_{1}$, agents may fail to learn a valid policy, and accordingly RL based methods might perform much worse than the traditional methods. UniLight performs the best in almost all datasets, and it demonstrates significant advantages in complicated environments. It improves the average performance by 8.2\% in three public datasets and 35.6\% in more compli-

| Datasets |  |  | JN | HZ | NY | $\mathrm{SH}_{1}$ | $\mathrm{SH}_{2}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Traditional | Algorithms | SOTL | 420.70 | 451.62 | 1137.29 | 2362.73 | 2084.93 |
|  |  | MaxPressure | 434.75 | 408.47 | 243.59 | 4843.07 | 788.55 |
|  |  | MaxBand | 378.45 | 458.00 | 1038.67 | 5675.98 | 4501.39 |
|  |  | TFP-TCC | 362.70 | 400.24 | 1216.77 | 2403.66 | 1380.05 |
|  |  | MARLIN | 409.27 | 388.00 | 1274.23 | 6623.83 | 5373.53 |
| DRL | Algorithms | MA-A2C | 355.29 | 353.28 | 906.71 | 4787.83 | 431.53 |
|  |  | MA-PPO | 460.18 | 352.64 | 923.82 | 3650.83 | 2026.71 |
|  |  | PressLight | 335.93 | 338.41 | 1363.31 | 5114.78 | 322.48 |
|  |  | CoLight | 329.67 | 340.36 | 244.57 | 7861.59 | 4438.90 |
|  |  | MPLight | 383.95 | 334.04 | 646.94 | 7091.79 | 433.92 |
|  |  | AttendLight | 361.94 | 339.45 | 1376.81 | 4700.22 | 2763.66 |
|  |  | UniLight | 335.85 | 324.24 | 186.85 | 2326.29 | 209.89 |
| With | UniComm | MA-A2C | 332.80 | 349.93 | 834.65 | 4018.67 | 303.69 |
|  |  | MA-PPO | 331.96 | 349.82 | 847.49 | 3806.77 | 290.99 |
|  |  | PressLight | 317.72 | 330.28 | 1152.76 | 6200.91 | 549.56 |
|  |  | CoLight | 318.93 | 336.66 | 291.40 | 7612.02 | 1422.99 |
|  |  | MPLight | 336.29 | 329.57 | 193.21 | 5095.34 | 542.82 |
|  |  | AttendLight | 363.41 | 330.38 | 608.12 | 4825.83 | 2915.35 |
|  |  | UniLight | 325.47 | 323.01 | 180.72 | 159.88 | 208.06 |

Table 1: The overall performance (average travel time) of UniLight and its competitors with and without UniComm.

![](https://cdn.mathpix.com/cropped/8fd3e6c8-2706-48b7-a133-14028a36ce26-6.jpg?height=217&width=840&top_left_y=917&top_left_x=193)
Figure 3: Phase prediction loss of different phase prediction target in JN and HZ.

cated environments like $\mathrm{SH}_{1} / \mathrm{SH}_{2}$. JN dataset is the only exception, where CoLight and PressLight perform slightly better than UniLight. This is because many roads in JN dataset share the same number of approaching vehicles, which makes the controlling easier, and all methods perform similarly.
The Impact of UniComm. As UniComm is universal for existing methods, we apply UniComm to the six representative RL based methods and re-evaluate their performance, with results listed in the bottom portion of Table 1. We observe that UniLight again achieves the best performance consistently. In addition, almost all RL based methods (including UniLight) are able to achieve a better performance with UniComm. This is because UniComm predicts the approaching vehicle number on $R_{i, j}$ mainly by the hidden states of traffic movements covering $R_{i, j}$. Consequently, $A_{i}$ is able to produce predictions for neighboring $A_{j}$ based on more important/relevant information. As a result, neighbors will receive customized results, which allow them to utilize the information in a more effective manner. In addition, agents only share predictions with their neighbors so the communication information and the observation dimension remain small. This allows existing RL based methods to outperform their original versions whose communications are mainly based on hidden states. Some original methods perform worse with UniComm in certain experiments, e.g. PressLight in $\mathrm{SH}_{1}$. This is because these methods have unstable performance on some datasets with very large variance, which make the results unstable. Despite of a small number of outliers, UniComm makes consistent boost on all existing methods.
Phase Prediction Target Evaluation. As mentioned previ-

| Datasets |  | JN | HZ | NY | $\mathrm{SH}_{1}$ | $\mathrm{SH}_{2}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| UniLight | No Com. | 335.85 | 324.24 | 186.85 | 2326.29 | 209.89 |
|  | Hidden State | 330.99 | 323.88 | 180.99 | 1874.11 | 224.55 |
|  | UniComm | 325.47 | 323.01 | 180.72 | 159.88 | 208.06 |

Table 2: Compare UniComm with hidden state in average travel time.

ously, instead of directly using current phase action to calculate phase prediction loss $L_{p}$, we use actions stored in replay buffer. To evaluate its effectiveness, we plot the curve of $L_{p}$ in Figure 3. Due to space limitation, we only show the curve of datasets JN and HZ. Current and Replay refer to the use of the action taken by the current network and that stored in the replay buffer respectively when calculating $L_{p}$. The curve represents the volume prediction loss, i.e. the prediction accuracy during the training process. We can observe that when using stored actions as the target, the loss becomes smaller, i.e., it has learned better phase predictions. The convergence speed of phase prediction loss with stored actions is slower at the beginning of the training. This is because to perform more exploration, most actions are random at the beginning, which is hard to predict.
UniComm vs. Hidden States. To further evaluate the effectiveness of UniComm from a different angle, we introduce another version of UniLight that uses a 32-dimension hidden state for communication, the same as [Wei et al., 2019b]. In total, there are three different versions of UniLight evaluated, i.e., No Com., Hidden State, and UniComm. As the names suggest, No Com. refers to the version without sharing any information as there is no communication between agents; Hidden State refers to the version sharing 32-dimension hidden state; and UniComm refers to the version that implements UniComm. The average travel time of all the vehicles under these three variants of UniLight is listed in Table 2. Note, Hidden State shares the most amount of information and is able to improve the performance, as compared with version of No Com.. Unfortunately, the amount of information shared is not proportional to the performance improvement it can achieve. For example, UniLight with UniComm performs better than the version with Hidden State, although it shares less amount of information. This further verifies our argument that the content and the importance of the shared information is much more important than the amount.

## 6 Conclusion

In this paper, we propose a novel communication form UniComm for decentralized multi-agent learning based M-TSC problem. It enables each agent to share the prediction of approaching vehicles with its neighbors via communication. We also design UniLight to predict Q-value based on UniComm. Experimental results demonstrate that UniComm is universal for existing M-TSC methods, and UniLight outperforms existing methods in both simple and complex environments.

## Acknowledgements

This research is supported in part by the National Natural Science Foundation of China under grant 62172107.

## References

[Arel et al., 2010] Itamar Arel, Cong Liu, Tom Urbanik, and Airton G Kohls. Reinforcement learning-based multiagent system for network traffic signal control. IET Intelligent Transport Systems, 4(2):128-135, 2010.
[Ault et al., 2020] James Ault, Josiah P. Hanna, and Guni Sharon. Learning an interpretable traffic signal control policy. In AAMAS 2020, pages 88-96, 2020.
[Bishop, 2006] Christopher M Bishop. Pattern recognition and machine learning. springer, 2006.
[Chen et al., 2020] Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In AAAI 2020, pages 3414-3421, 2020.
[Cools et al., 2013] Seung-Bae Cools, Carlos Gershenson, and Bart D'Hooghe. Self-Organizing Traffic Lights: A Realistic Simulation, pages 45-55. Springer London, London, 2013.
[El-Tantawy et al., 2013] Samah El-Tantawy, Baher Abdulhai, and Hossam Abdelgawad. Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto. IEEE Transactions on Intelligent Transportation Systems, 14(3):1140-1150, 2013.
[Haarnoja et al., 2018] Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, and Sergey Levine. Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. In ICML 2018, pages 1856-1865, 2018.
[Jiang et al., 2021] Chun-Yao Jiang, Xiao-Min Hu, and WeiNeng Chen. An urban traffic signal control system based on traffic flow prediction. In ICACI 2021, pages 259-265. IEEE, 2021.
[Jiang et al., 2022] Qize Jiang, Minhao Qin, Shengmin Shi, Weiwei Sun, and Baihua Zheng. Multi-agent reinforcement learning for traffic signal control through universal communication method (long version). CoRR, abs/2204.12190, 2022.
[Little et al., 1981] John DC Little, Mark D Kelson, and Nathan H Gartner. Maxband: A versatile program for setting signals on arteries and triangular networks. Transportation Research Record Journal, 1981.
[Mnih et al., 2016] Volodymyr Mnih, Adrià Puigdomènech Badia, Mehdi Mirza, Alex Graves, Timothy P. Lillicrap, Tim Harley, David Silver, and Koray Kavukcuoglu. Asynchronous methods for deep reinforcement learning. In ICML 2016, pages 1928-1937, 2016.
[Nishi et al., 2018] Tomoki Nishi, Keisuke Otaki, Keiichiro Hayakawa, and Takayoshi Yoshimura. Traffic signal control based on reinforcement learning with graph convolutional neural nets. In ITSC 2018, pages 877-883, 2018.
[Nowé et al., 2012] Ann Nowé, Peter Vrancx, and YannMichaël De Hauwere. Game theory and multi-agent reinforcement learning. Springer, 2012.
[Oliehoek et al., 2016] Frans A Oliehoek, Christopher Amato, et al. A concise introduction to decentralized POMDPs, volume 1. Springer, 2016.
[Oroojlooy et al., 2020] Afshin Oroojlooy, MohammadReza Nazari, Davood Hajinezhad, and Jorge Silva. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. In NeurIPS 2020, 2020.
[Schulman et al., 2017] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. CoRR, abs/1707.06347, 2017.
[van Hasselt et al., 2016] Hado van Hasselt, Arthur Guez, and David Silver. Deep reinforcement learning with double q-learning. In Dale Schuurmans and Michael P. Wellman, editors, AAAI 2016, pages 2094-2100, 2016.
[Varaiya, 2013] Pravin Varaiya. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36:177-195, 2013.
[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. In NeurIPS 2017, pages 5998-6008, 2017.
[Wei et al., 2019a] Hua Wei, Chacha Chen, Guanjie Zheng, Kan Wu, Vikash Gayah, Kai Xu, and Zhenhui Li. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In SIGKDD 2019, pages 1290-1298, 2019.
[Wei et al., 2019b] Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yanmin Zhu, Kai Xu, and Zhenhui Li. Colight: Learning network-level cooperation for traffic signal control. In CIKM 2019, pages 1913-1922, 2019.
[Yu et al., 2020] Zhengxu Yu, Shuxian Liang, Long Wei, Zhongming Jin, Jianqiang Huang, Deng Cai, Xiaofei He, and Xian-Sheng Hua. Macar: Urban traffic light control via active multi-agent communication and action rectification. In IJCAI 2020, pages 2491-2497, 72020.
[Zang et al., 2020] Xinshi Zang, Huaxiu Yao, Guanjie Zheng, Nan Xu, Kai Xu, and Zhenhui Li. Metalight: Value-based meta-reinforcement learning for traffic signal control. In AAAI 2020, pages 1153-1160, 2020.
[Zhang et al., 2019] Huichu Zhang, Siyuan Feng, Chang Liu, Yaoyao Ding, Yichen Zhu, Zihan Zhou, Weinan Zhang, Yong Yu, Haiming Jin, and Zhenhui Li. Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In $W W W 2019$, pages 3620-3624, 2019.
[Zheng et al., 2019a] Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, Jie Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Li. Learning phase competition for traffic signal control. In CIKM 2019, pages 1963-1972, 2019.
[Zheng et al., 2019b] Guanjie Zheng, Xinshi Zang, Nan Xu, Hua Wei, Zhengyao Yu, Vikash V. Gayah, Kai Xu, and Zhenhui Li. Diagnosing reinforcement learning for traffic signal control. CoRR, abs/1905.04716, 2019.

