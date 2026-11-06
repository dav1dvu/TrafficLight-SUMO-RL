# Deep Reinforcement Q-Learning for Intelligent Traffic Signal Control with Partial Detection 

Romain Ducrocq ${ }^{\mathbf{1}}$ • Nadir Farhi ${ }^{\mathbf{1}}$ ®

Received: 11 July 2022 / Revised: 3 January 2023 / Accepted: 6 January 2023 / Published online: 2 February 2023
© The Author(s), under exclusive licence to Intelligent Transportation Systems Japan 2023


#### Abstract

Intelligent traffic signal controllers, applying DQN algorithms to traffic light policy optimization, efficiently reduce traffic congestion by adjusting traffic signals to real-time traffic. Most propositions in the literature however consider that all vehicles at the intersection are detected, an unrealistic scenario. Recently, new wireless communication technologies have enabled cost-efficient detection of connected vehicles by infrastructures. With only a small fraction of the total fleet currently equipped, methods able to perform under low detection rates are desirable. In this paper, we propose a deep reinforcement Q-learning model to optimize traffic signal control at an isolated intersection, in a partially observable environment with connected vehicles. First, we present the novel DQN model within the RL framework. We introduce a new state representation for partially observable environments and a new reward function for traffic signal control, and provide a network architecture and tuned hyper-parameters. Second, we evaluate the performances of the model in numerical simulations on multiple scenarios, in two steps. At first in full detection against existing actuated controllers, then in partial detection with loss estimates for proportions of connected vehicles. Finally, from the obtained results, we define thresholds for detection rates with acceptable and optimal performance levels. The source code implementation of the model is available at: https://github.com/romainducrocq/DQN-ITSCwPD


Keywords Deep reinforcement learning • Intelligent traffic signal control • Partially detected transportation systems

## 1 Introduction

### 1.1 State of the Art

Traffic congestion poses serious economical and social problems; long travelling times, fuel consumption and air pollution; and inefficient traffic signals are significant underlying root causes to the issue. Fixed time traffic signals with predetermined timing have been commonly used, but become inadequate when facing dynamic and varying traffic demands. Thus, with ever growing urban areas and vehicle fleets, adaptive traffic signal control, able to respond to traffic flows in real time, is sought as a major stake of urbanization.

[^0]
### 1.1.1 DQN for Traffic Signal Control

Traffic signal control (TSC) has been addressed by reinforcement learning (RL) methods with Markov chains, dynamic programming, fuzzy logic [1] and tabular Q-learning. However, the advent of deep Q-learning (DQN) in recent years has enabled to explore many novel TSC applications based on DQN algorithms. Initial studies with simpler models have proven DQN to be efficient for TSC, comparing trained multilayer perceptron models at isolated intersections with other algorithms from the literature [7, 22]. Subsequent studies have build on these models to explore the benefits of complex neural network architectures, with stacked auto encoders, convolutional neural networks and recurrent neural networks [5, 15, 16, 27, 29]. Latest work also successfully demonstrated a complete rainbow DQN implementation for TSC, with adaptations of the six DQN extensions [2]. Furthermore, a significant portion of the research in the field is dedicated to achieve decentralized coordination between traffic lights, with applications of multi agent reinforcement learning (MARL) over up to 1000 coordinated agents [3, 25, 30,

31]. We cite also the following interesting works [33, 36]. Yet, the main effort in the literature is put on defining state representations and reward functions. Indeed, the complexity of traffic environments leaves these definitions as unresolved, with many propositions. The action in traffic signal control is clearly to determine the distribution of green time for all the junction inflows, even though cyclic and acyclic control appraoches are distinguished, as explained in Section 3.3.1.

### 1.1.2 TSC with Connected Vehicles

TSC responds to traffic demand based on real time measures of road traffic parameters. While the data are easily recovered in software simulations, real world implementations rely on expensive infrastructures, which exist only at a small fraction of intersections. These are mainly inductive loops under the roads, which allow for macroscopic representations of the traffic, or, in rare cases, radars or video cameras for microscopic descriptions. Most TSC propositions mentioned above require information that are thus difficult to obtain, and are for now mostly inappropriate. However, the rapid development of IoT has created new technologies applicable for sensing vehicles, such as GPS localization systems, dedicated short ranged communications (DSRC), C-V2X, radio frequency identification, Bluetooth, ultra wide band, Zigbee, and apps (e.g. Google Maps) [20, 35]. These communication devices are cost-effective, and do not require heavy infrastructure set ups. An increasing number of equipped connected vehicles (CV) are thus nowadays able to transmit their positions and speeds to infrastructures, allowing for microscopic partial state representations of intersections. Furthermore, latest research have shown that TSC with partial detection applied to CV penetration rates as low as 20\% can significantly improve traffic conditions for all vehicles [34].

### 1.2 Paper Contributions and Organization

In this paper, we apply a DQN algorithm to explore TSC policy optimization in partially observable traffic environments with limited detection on CVs, and the main contributions are:

1. We review the traffic features used in DQN model definitions for TSC applications in the literature, sorted by agent actions, state representations and reward functions.
2. We propose a new DQN model for TSC at single intersections with partial detection over connected vehicles. We introduce a new state representation for partially observable traffic, partial discrete traffic stateencoding (DTSE), and a new reward function for TSC, total squared delay. We provide tuned values for a DQN architecture and its hyper-parameters.
3. We validate the model in full and partial detection with the 3DQN algorithm on three scenarios in the industry-standard SUMO simulator, by comparison against existing actuated TSC algorithms, Max Pressure and SOTL.
4. We evaluate the performance loss in partial detection by proportions of CVs in the traffic, and estimate thresholds for the minimum acceptable and optimal detection rates.

In Section 1, we introduce the subject with a state of the art of TSC with DQN and CVs. In Section 2, we lay the underlying assumptions, and formulate expressly the problem addressed. In Section 3, we expose the background for Q-learning and DQN, detail our implementation of the 3DQN algorithm, and review the literature of DQN traffic features for TSC (contribution 1). In Section 4, we propose the DQN model with the agent actions, state representation and reward function, and a DQN architecture with tuned hyper-parameters (contribution 2). In Section 5, we present the evaluation methodology in SUMO with three simulation scenarios and two actuated comparison algorithms, Max Pressure and SOTL. In Section 6, we validate the model with a comparative analysis of the results in full and partial detection (contribution 3), and conclude on the performances (contribution 4). In Section 7, we conclude on this paper and its perspectives.

## 2 Problem Statement

### 2.1 Assumptions

### 2.1.1 Road Network

We consider a single 4-way intersection, where each leg has an incoming and an outgoing approach, and each approach has a set of incoming or outgoing lanes. Each incoming lane in an incoming approach has a set of connections to outgoing lanes in outgoing approaches. Each connection is controlled by one own traffic signal, and can be either open or closed. Incoming vehicles cross the intersection along open connections with right, left or through movements.

### 2.1.2 Traffic Phases

We consider a traffic phase as the complete sequence of a green phase with interval $T_{g} \geq T_{g, \text { min }}$, a change phase with fixed interval $T_{y}>0$ and a clearance phase with fixed interval $T_{r} \geq 0$, with total phase interval $T_{p}=T_{g}+T_{y}+T_{r}$.

The traffic program is the set of all possible phases, with a cycle being one complete rotation in a predetermined order through all the phases in the program.

### 2.1.3 Connected Vehicles

We consider CVs that can transmit their positions and speeds to traffic infrastructures. The mixed traffic is defined by a CV penetration rate $p_{c v}$, with a percentage $p_{c v}$ of CVs and a percentage $1-p_{c v}$ of non-CVs. We assume that CVs are perfectly observable, i.e. that their positions and speeds can be observed with perfect accuracy. This assumption is debatable; e.g. [20] reports that current GPS localization systems are only precise enough to identify the approach in which a CV is situated, but not the exact lane.

### 2.2 Problem Formulation

We formulate the problem addressed hereinafter as follows: A DQN agent controls the traffic signals at an isolated intersection with the aim to minimize the total vehicle travel time, in a partially observable environment with limited detection over a fraction of the total mixed traffic from connected vehicles.

## 3 Deep Reinforcement Q-Learning

### 3.1 Q-Learning Background

The RL agent in stochastic environment $\varepsilon$ faces a decision making problem formalized as a Partially Observable Markov Decision Process (POMDP), and defined by the tuple $<S, A, T, R, Z, O>$, where $S, A, T, R$ is the are the states, actions, transitions and rewards as in a Markov Decision Process, and $Z, O$ are the observation space and the observation model respectively. In this work, we approximate the POMDP with a MDP by defining the state as the only observable vehicles on the roads (an image-like representation of the connected vehicles on an intersection, or on a network).Therefore, we consider a MDP defined by the tuple $<S, A, P, R>$, where $S$ is the continuous state space with state $s \in S, A$ is the discrete action space with action $a \in A, P$ is the transition dynamics matrix with $p=P\left(s^{\prime} \mid s, a\right)$ the probability of transitioning to state $s^{\prime}$ after taking action $a$ in state $s, R$ is the reward function with $r^{\prime}=R\left(s, a, s^{\prime}\right)$ the reward of taking action $a$ in state $s$ and transitioning to state $s^{\prime}$, and the transition is $\left(s, a, s^{\prime}, r^{\prime}\right)$.

The goal of learning in a MDP is to find a policy $\pi(s)$ mapping from states to actions, that maximizes the cumulative future reward $G_{t}=\sum_{k=t}^{t+T} \gamma^{(k-t)} \cdot r_{k+1}=$ $r_{t+1}+\gamma \cdot G_{t+1}$, with $\gamma \in[0,1]$ a discount factor and a finite time horizon $T$.

The state-value function $V(s)=\mathbb{E}\left[G_{t} \mid s_{t}=s, \pi\right]$ estimates expected cumulative future rewards for successive states in the MDP with the Bellman recursion, and the action-value function $Q(s, a)=\mathbb{E}\left[r_{t+1}+\gamma \cdot V\left(s_{t+1}\right) \mid s_{t}=\right.$ $\left.s, a_{t}=a, \pi\right]$ similarly estimates them for state-action pairs. For an optimal policy $\pi^{*}(s)$ at each step $t$, the Bellman optimality equation defines the relationship between optimal $V^{*}$ and $Q^{*}$ functions as $V^{*}(s)=$ $\max _{a} Q^{*}(s, a)$, and thus the optimal action-value

$$
Q^{*}(s, a)=\mathbb{E}\left[r_{t+1}+\gamma \cdot \max _{a^{\prime}} Q^{*}\left(s_{t+1}, a^{\prime}\right) \mid s_{t}=s, a_{t}=a, \pi^{*}\right]
$$

Q-learning algorithms approximate the $Q$-function by many iterative updates, with a function approximator $\Theta$ such that $Q(s, a, \Theta) \rightarrow Q^{*}(s, a)$ when $t \rightarrow \infty$. The agent then learns an optimal policy over time $\pi(s)=$ $\arg \max _{a} Q(s, a, \Theta)$ [23].

### 3.2 3DQN Implementation

Deep Q-learning algorithms approximate the $Q$-function with a neural network, the deep $Q$-network (DQN) [10, 18, 19] $Q$ with weights $\Theta$, mapping from one continuous state $s \in S$ in an $|s|$-dimensional input layer to all the discrete $Q$-values $Q(s, a, \Theta) \forall a \in A$ in an $|A|$-dimensional output layer. Here, we implemented the dueling double DQN (3DQN) algorithm. We note that the 3DQN algorithm was first proposed and applied in traffic light control in [16].

### 3.2.1 The Dueling Architecture

Wang et al. [28] decouples the state-value function $V(s)$ and the action-advantage function $\widehat{A}(s, a)=Q(s, a)-V(s)$, into a 1-dimensional value stream $V(s, \theta, \kappa)$ and an $|A|$ - dimensional advantage stream $\widehat{A}(s, a, \theta, \iota) \forall a \in A$, with weights $(\theta, \kappa, \iota)=\Theta$. The streams are then recombined in a special aggregation layer to produce the $Q$-function with

$$
Q(s, a, \Theta)=V(s, \theta, \kappa)+\left(\widehat{A}(s, a, \theta, \iota)-\frac{1}{|A|} \sum_{a^{\prime}} \widehat{A}\left(s, a^{\prime}, \theta, \iota\right)\right)
$$

### 3.2.2 The Temporal Difference

(TD) errors $\delta$ are computed from double TD targets [9] by forward propagation through the $Q$-network $Q$ and a target $Q$-network $\widehat{Q}$ with weights $\Theta^{-}$

$$
\delta=r^{\prime}+\gamma \cdot \widehat{Q}\left(s^{\prime}, \arg \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime}, \Theta\right), \Theta^{-}\right)-Q(s, a, \Theta)
$$

and the target $Q$-network $\widehat{Q}$ is updated by Polyak updates [17]

$$
\Theta^{-}=(1-\tau) \cdot \Theta^{-}+\tau \cdot \Theta, \text { with } \tau \ll 1
$$

### 3.2.3 The Replay Memory

$D$ stores the $N$ last transitions, and the online $Q$-network $Q$ is updated by back propagation on a batch $U(D)$ of $M$ past transitions $\left(s, a, s^{\prime}, r^{\prime}\right)_{m}$ drawn uniformly at random from $D$, with Huber Loss over TD errors

$$
L=\frac{1}{2 M} \sum_{m=1}^{M} \begin{cases}\left(\delta_{m}\right)^{2} & \text { if }\left|\delta_{m}\right|<1 \\ 2 \cdot\left|\delta_{m}\right|-1 & \text { else }\end{cases}
$$

and with Adam optimization [12] on the derived gradient $\Delta$.

```
Initialize step \(t=0\);
Initialize online dueling \(Q\)-network \(Q\) with random
weights \(\Theta_{0}\) and target dueling \(Q\)-network \(\widehat{Q}\) with weights
\(\Theta_{0}^{-}=\Theta_{0}\);
Initialize replay memory buffer \(D\) to capacity \(N\)
with \(N \min\) random transitions ( \(s\), rand \(a \in A, s^{\prime}, r^{\prime}\) );
for episode e = 1:E do
    Initialize sequence, observe initial state \(s_{t}=\phi\left(x_{t}\right)\);
    while \(s_{t}\) not terminal do
        With probability \(\epsilon\) select random action \(a_{t} \in A\)
        otherwise select action
        \(a_{t}=\arg \max _{a} Q\left(s_{t}, a, \Theta_{t}\right)\);
        Execute \(a_{t}\) in emulator \(\varepsilon\) and
        observe reward \(r_{t+1}\) and next state
        \(s_{t+1}=\phi\left(x_{t+1}\right)\);
        Store transition \(\left(s_{t}, a_{t}, s_{t+1}, r_{t+1}\right)\) in \(D\);
        Sample batch \(U(D)\) of \(M\) transitions
        \(\left(s, a, s^{\prime}, r^{\prime}\right)_{m}\);
        for m = 1:M do
            Set double TD error \(\delta_{m}\);
        end for
        Update online \(Q\)-network \(Q\) with Adam
        optimization on Huber loss \(L_{t}\) w.r.t. weights
        \(\Theta_{t}\) and gradient \(\Delta_{t}\);
        Soft update target \(Q\)-network \(\widehat{Q}\) with Polyak
        update;
        Decay \(\epsilon\) with exponential decay, increment step \(t\);
    end while
end for
```

Algorithm 1 Dueling Double DQN (3DQN) algorithm.

### 3.3 Review of DQN for TSC

The main effort in the literature of TSC with DQN is placed on the definition of efficient state representations and reward functions. However, RL models are time consuming to tune, and the complexity of TSC environments makes evaluation difficult. Moreover, the issue of reproducibility in RL prevents rigorous comparison of TSC models, and there are no widely accepted representations. We compile here a non-comprehensive list of propositions found in the literature:

### 3.3.1 Agent Actions

Two types exists; either (1) the TSC agent acyclically selects the next phase from the set of possible phases with fixed green interval duration [2, 3, 5, 6, 15, 22, 24, 25, 27, 30, 31, 34, 35], or (2) the TSC agent selects the duration of the next green interval for the upcoming phase in a cycle [7, 16, 29].

### 3.3.2 State Representation

The observations can either be macroscopic, with estimations of global parameters over traffic flows, or microscopic, with raw data for individual vehicles. While earlier work preferred low-dimensional macroscopic state representations, latest work observe individual vehicles for high-dimensional microscopic state representations. Indeed, a significant gain in performance has been measured for microscopic observations over macroscopic ones [6]. Either way, state representations have been usually found to be aggregations of multiple traffic features; among which current phase [3, 5, 7, 25, 29-31, 34, 35], number of vehicles [2, 6, 7, 29, 31, 34, 35], positions of vehicles [5, 6, 16, 25, 27, 29], queue lengths [6, 7, 15, 24, 29], speeds of vehicles [5, 6, 16, 22], history of past phases [2, 6, 22], elapsed time in the current phase [34, 35], green, change and clearance intervals duration [34, 35], distances to nearest vehicles [34, 35], pressures [3, 30], number of waiting vehicles [22], waiting times of vehicles [29], and upcoming phase in a fixed cycle [29].

### 3.3.3 Reward Function

The reward in TSC, overall, aims at reducing total lost travel time caused by traffic signals. As such criterion can not be assessed directly, rewards are mostly defined as weighted combinations of traffic features, which coefficients are set empirically. The lack of solid theoretical justifications is a major challenge for real world deployment, as RL rewards are difficult to transcribe mathematically without distorting the intended goal, especially in complex systems. Here, the reward functions act in effect as punishments, with agents reducing evaluation metrics derived from traffic features, maximizing negative values; among which delays of vehicles [6, 7, 24, 25, 29, 34, 35], waiting times of vehicles [2, 5, 16, 25, 29], queue lengths [15, 24, 29, 31], intersection throughput [2, 22, 24, 29], phase changes [2, 25, 29], pressures [3, 30], accumulated waiting times of vehicles [27], number of waiting vehicles [2], travel times of vehicles [29], emergency stops of vehicles [25], and teleports of vehicles in SUMO [25].

## 4 DQN Model for TSC

### 4.1 Agent Actions

### 4.1.1 Actions

The agent selects the next phase from the set of possible phases for the next $T_{g, \text { min }}$ time of green interval. If the selected phase is the ongoing phase, the current green interval $T_{g}$ is extended by $T_{g, \min }$. Else, the phase is changed to the selection, with an intermediate $T_{y}+T_{r}$ time through change and clearance intervals, and an initial $T_{g, \text { min }}$ time in the green interval of the new phase. Thus, while the action is to select the next phase, the agent also decides the duration of the ongoing phase by consecutively selecting the same phase.

Fig. 1 Action spaces
![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-05.jpg?height=545&width=1058&top_left_y=622&top_left_x=809)

Action 1: $\{\mathbf{N} \rightarrow \mathbf{E S W}, \mathbf{S} \rightarrow \mathbf{W N E}\}$ Action 2: $\{\mathbf{E} \rightarrow \mathbf{S W N}, \mathbf{W} \rightarrow \mathbf{N E S}\}$
![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-05.jpg?height=1200&width=1082&top_left_y=1286&top_left_x=811)

Table 1 Partial DTSE
| Partial DTSE = |  |  |  |  |  |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $\mathrm{P}=$ | $P_{0}$ |  |  | $P_{1}$ |  |  | $P_{2}$ |  |  | $P_{3}$ |  |  |
|  | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
|  | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
|  | 1 | 0 | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
|  | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
|  | $V_{0}$ |  |  | $V_{1}$ |  |  | $V_{2}$ |  |  | $V_{3}$ |  |  |
| $\mathrm{V}=$ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.4 | 0 | 0 | 0 |
|  | 0 | 0.9 | 0 | 0 | 0.2 | 0 | 0 | 0 | 0 | 0 | 0.1 | 0 |
|  | 0.8 | 0 | 0 | 0 | 0 | 0 | 0 | 0.7 | 0 | 0 | 0 | 0 |
|  | 0 | 0.8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| $\mathrm{S}=$ | $S_{0}$ |  |  | $S_{1}$ |  |  | $S_{2}$ |  |  | $S_{3}$ |  |  |
|  | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
|  | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
|  | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
|  | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |


### 4.1.2 Action Space

The action space is defined by the number of possible phases in the traffic program. At a four-way intersection, there is a total of eight valid paired signal phases for nonconflicting movement signals [32]. From this, and as phases aim to separate conflicting connections so that concurrent movements have minimum conflicts, the set of possible phases has either two or four phases. 2-phases programs have two permissive green intervals, one for each axis, with permissive turn left, through and turn right movements. The action space is $A=\{(n \rightarrow e s w, s \rightarrow w n e),(e \rightarrow$ swn, $w \rightarrow n e s$ )\}, with size $|A|=2$. 4-phases programs have four protected green intervals, two for each axis, with protected turn left movements only, or through and turn right movements. The action space is $A=\{(n \rightarrow s w$, $s \rightarrow n e),(n \rightarrow e, s \rightarrow w),(e \rightarrow w n, w \rightarrow e s),(e \rightarrow$ $s, w \rightarrow n)\}$, with size $|A|=4$. The two possible action spaces are shown hereinafter in Fig. 1:

### 4.2 State Representation

Discrete traffic state encoding (DTSE) [5] is a microscopic, image-like state representation of the intersection for TSC. Here, we adapt DTSE to the partially observed environment with detection only on CVs, and we propose the partial DTSE.

In partial DTSE, the state representation is an imagelike construction of stacked matrices for multiple levels of microscopic, individual information provided by CVs and traffic signals at the intersection. Here, all incoming lanes are discretized, over segments from the stop line up to a detection range less than or equal to the total length of the corresponding approach, into grids with cells of fixed length, set to be slightly larger than the average size of a vehicle with inter-vehicle gap. The cells contain data on individual CVs and traffic signals, and the grids are aggregated over the segments. Three matrices are extracted for three levels of information; i.e. the matrix of CV positions $P$, the matrix of CV speeds $V$, and the matrix of traffic signals over lanes $S$; and stacked into a single 3D image-like state representation:

$$
\operatorname{Partial~DTSE}=\left[\begin{array}{c}
P=\left[P_{0}, P_{1}, P_{2}, P_{3}\right] \\
V=\left[V_{0}, V_{1}, V_{2}, V_{3}\right] \\
S=\left[S_{0}, S_{1}, S_{2}, S_{3}\right]
\end{array}\right]
$$

Let us notice that, as already mentioned in Section 2.1.3, we assume in this work that CVs are perfectly observable, and for that it is assumed accurate GPS localization for the car-positions on the network and roads, and accurate V2I communication for the transmission of vehicle positions and speeds from the vehicles to the infrastructure.

The example in Table 1 and Fig. 2 demonstrates partial DTSE applied to a four-way intersection, with CVs in blue and non-CVs in yellow. The matrix of CV positions $P$ is binary encoded, with 1 and 0 being respectively the presence or absence of CVs in the cells. The matrix of CV speeds $V$ encodes the matching speeds, normalized over the speed limits of approaches. The matrix of traffic signals over lanes $S$ is binary encoded, with 1 being a green signal for the lane and 0 a yellow or red signal. We note that the observation of the state is made at the end of each $T_{g, \text { min }}$ interval.

![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-07.jpg?height=1238&width=831&top_left_y=208&top_left_x=174)
Fig. 2 Illustration of the state representation

### 4.3 Reward Function

The goal of the agent is to minimize the total travel time through the intersection for all commuters, i.e. for both CVs and non-CVs. As such, while the state represents only CVs in a partially observed environment, the reward function considers all vehicles in a fully observed environment. This implies that full training is completed in the simulator, where non-CVs are observable, and performances do not improve after deployment [35]. We propose a reward function based on vehicle delay, as delay was considered the most efficient metric for learning by a comparative study [24]. Minimizing delay translates to minimizing the lost travel time $\bar{t}-t_{\text {min }}$, with $\bar{t}$ the average travel time of vehicles and $t_{\text {min }}$ the lowest possible travel time with speed limit $v_{\text {max }}$ [35]. At timestep $t$, for a given vehicle $i$ with speed $v_{i}(t)$, and over the travel distance $t_{\text {min }} \cdot v_{\text {max }}$ :

$$
t_{\min } \cdot v_{\max }=\int_{0}^{\bar{t}} v_{i}(t) d t \Longrightarrow t_{\min }=\frac{1}{v_{\max }} \int_{0}^{\bar{t}} v_{i}(t) d t
$$

$$
\Longrightarrow \bar{t}-t_{\min }=\frac{1}{v_{\max }} \int_{0}^{\bar{t}} v_{\max }-v_{i}(t) d t
$$

Thus, minimizing the total delay is equivalent to minimizing, for each timestep $t$ and vehicle $i$, the individual delay:

$$
d_{i}(t)=\frac{1}{v_{\max }} \cdot\left(v_{\max }-v_{i}(t)\right)=1-\frac{v_{i}(t)}{v_{\max }}
$$

We propose here to minimize the total squared delay, the cumulative delay over all incoming vehicles at the intersection, with a power term that prioritizes many short delays over fewer large delays and thereby encourages fairness among vehicles ${ }^{1}$ :

$$
\operatorname{tsd}(t)=\sum_{i}\left(1-\left(\frac{v_{i}(t)}{v_{\max }}\right)^{2}\right)
$$

The reward function thus maximizes the negative total squared delay. Additionally, the reward is normalized by the maximum total squared delay encountered at that time of training $t s d_{\text {max }}(t)=\max \left(t s d(t), t s d_{\text {max }}(t-1)\right)$, and centered in $[0,1]$ for learning stability [7], i.e. the TSC reward:

$$
r_{t}=1-\frac{\operatorname{tsd}(t)}{t s d_{\max }(t)}
$$

### 4.4 NN Architecture

The convolutional neural network (CNN) [14] is a special architecture for image analysis. It is split into a convolutional module, that assembles patterns of increasing complexity in data with space invariant operations, and a fully connected module. A convolutional layer in the convolutional module performs 2D-convolutions over shared weights of filters, i.e. kernels, sliding with a stride along stacked input feature matrices, i.e. channels, to output feature maps. It is defined by a number of channels $C$, a kernel size $K$ and a stride $S$.

Here, partial DTSE is a 3-channels image-like state representation with cells acting as pixels, and we thus use a CNN for the deep $Q$-network, i.e. the convolutional dueling DQN. After experiments, we shaped the CNN to have two convolutional layers (2) CNN1 with $(C=16, K=4, S=$ 2), (3) $C N N 2$ with $(C=32, K=2, S=1)$, and two fully connected layers (4) $F C 1$ with 128 neurons and (5) $F C 2$ with 64 neurons; and all the activations are exponential linear unit (ELU) functions. With (1) the partial DTSE input layer, (6) the dueling stream layer and (7) the $Q$-value

[^1]![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-08.jpg?height=725&width=1721&top_left_y=197&top_left_x=172)
Fig. 3 Convolutional dueling DQN

aggregation output layer, the convolutional dueling DQN is as in Fig. 3:

We tuned the model by grid search method over the hyper-parameters, with runs of $2 M$ timesteps and episodes of 3600 second simulations. The tuned values are: learning rate $\alpha=1 \times 10^{-4}$ with Adam optimization and Huber loss, discount factor $\gamma=0.99$, minimum epsilon $\epsilon_{\text {min }}=0.01$, epsilon decay $\epsilon_{\text {dec }}=2 \mathrm{M}$ with exponential decay, replay memory buffer capacity $N=1 \mathrm{M}$, replay memory buffer initial size $N_{\min }=0.1 \mathrm{M}$ and target soft update rate $\tau=$ $1 \times 10^{-3}$ with Polyak update.

## 5 Test Methodology

### 5.1 Simulations

We trained and tested the proposed model in the SUMO microscopic continuous road traffic simulator [11, 13], as the RL environment, on three high-fidelity traffic scenarios, with different road network structures and traffic signal programs:

1. Scenario (a): 2 phases, $2 \times 2$ incoming lanes;
2. Scenario (b): 4 phases, 3×3 incoming lanes;
3. Scenario (c): 4 phases, 4×4 incoming lanes.

In scenarios (a) and (b), one incoming lane is reserved for, respectively permissive and protected, left turns. In scenario (c), two incoming lanes are reserved for protected left turns. For all scenarios, the change, clearance and minimum green intervals are fixed to $T_{y}=3$ seconds, $T_{r}=$ 2 seconds and $T_{g, \text { min }}=10$ seconds, and each approach has a length of 300 meters. As the vehicle size and inter-vehicle gap are 5 and 2.5 meters in SUMO, we use cells of 8 meters in partial DTSE, and a detection range of 160 meters for up to 20 CVs per lane.

Episodes are 3600 second SUMO simulations, with randomly generated traffic demand to create heterogeneous traffic. Each episode is assigned a randomly selected CV penetration rate $p_{c v} \in[0,1]$ and randomly selected insertion traffic flows $q_{e} \in[100,1000]$ vehicles per hour per entry approach $e$, with traffic demand following a Poisson process with parameter $\lambda_{e}=q_{e}^{-1} \cdot 3600$. The vehicle turn ratios are randomly split over the movements, relatively to their number of connections.

In a learning phase, the DQN agent was first trained for $4 M$ timesteps, i.e. 40 hours on an 8-core CPU, in each scenario following an epsilon-greedy policy. In a deployment phase, the DQN agent, with trained neural network weights, was then observed in each scenario following the optimal learned policy.

### 5.2 Evaluation Process

In the deployment phase, the performances of the model were evaluated indirectly with a two-step comparative process:

1. The efficiency of the model was first assessed in full detection (FD), with $p_{c v}=1$, by comparing performances with actuated TSC algorithms, Max Pressure and SOTL.
2. The efficiency of the model was then assessed in partial detection (PD), with $p_{c v} \in[0,1]$, by estimating the loss in performances between FD and PD for levels of $p_{c v}$.

Performances are recorded over 1000 episodes for each of the three scenarios; i.e. (a), (b), (c); and for the four traffic signal controllers; i.e. Max Pressure, SOTL, DQN with FD
and DQN with PD. Thus, each algorithm is evaluated over $3 \cdot 1000=3000$ hours of diverse traffic situations. Moreover, a random seed was used at deployment, so that controllers experience the same 3000 hours of exogenous traffic and are comparable by episodes, to evaluate global tendencies in flows.

We measure the performances by the average over an episode of the total delay at the intersection for all vehicles, as episodes are unitary traffic situations and for 3000 comparison points per algorithm: the episode mean total delay (EMTD).

### 5.3 Comparison Algorithms

As there exists no standard algorithm for deep Q-learning TSC with partial detection, the performances of the model are evaluated in full detection against two actuated TSC (ATSC) algorithms: Max Pressure and SOTL. They are adaptive, non-learning TSC algorithms, responding to traffic flows in real time by measuring requests for green signals over the competing phases, according to fixed rules [32]. They rely on full, macroscopic traffic detection and are already deployed at many real intersections with inductive loops under the roads. We choosed these two algorithms for comparison because they are relatively recent, compared to others, and they are probably the more efficient ones among the adaptive non-learning TCS algorithms.

### 5.3.1 Max Pressure

Genders and Razavi [7] and Varaiya [26] is an acyclic ATSC algorithm which minimizes the pressure of phases at an intersection. The pressure of a phase $p$ is defined as the difference between the total number of vehicles in the set of all incoming lanes with authorized movements for that phase $L_{p, \text { inc }}$ and the total number of vehicles in the set of all corresponding outgoing lanes $L_{p, \text { out }}$. After each minimum green interval of time $T_{g, \text { min }}$, the controller selects the phase $p \in P$ with maximum pressure to be relieved in the set of all possible phases. While Max Pressure is efficient and simple to implement, it involves detection on vehicles in both incoming and outgoing lanes and is thus costly to deploy.

```
procedure MaxPressure \(\left(T_{g}, T_{g, \text { min }}\right)\) :
if \(T_{g} \geq T_{g, \text { min }}\) then
    Set next phase to maximum pressure phase
    \(p=\arg \max (\{\operatorname{pressure}(p)\) for \(p \in P\})\)
    with \(\operatorname{pressure}(p)=\sum_{l \in L_{p, \text { inc }}}\left|V_{l}\right|-\sum_{l \in L_{p, \text { out }}}\left|V_{l}\right|\);
end if
```

Algorithm 2 Max Pressure algorithm.

### 5.3.2 SOTL

Genders and Razavi [7] and Gershenson [8] (Selforganizing traffic lights) is a cyclic ATSC algorithm which dynamically sets the green interval duration $T_{g}$ in the current phase $p$. A time integral $\chi$ of the total number of vehicles in the set of all incoming lanes with prohibited movements for that phase $L_{i n c}-L_{p, i n c}$ and in a distance $\psi$ from the stop line is accumulated, and the current phase is maintained until the accumulated time integral reaches a fixed threshold $\mu$. Additionally, small vehicle platoons of size $\eta$, the total number of vehicles in the set of all incoming lanes with authorized movements for that phase $L_{p, i n c}$ and in a distance $\omega \leq \psi$ from the stop line, are kept together and prevent phase changes for sizes less than a fixed threshold $\nu$.

Here, we set the constants to values commonly used in the literature: $\mu=50, \nu=3$, and $\psi=80, \omega=25$ meters [21].

```
procedure \(\operatorname{SOTL}\left(T_{g}, T_{g, \text { min }}, \mu, \nu, \psi, \omega\right)\) :
Accumulate time integral \(\chi=\chi+\sum_{l \in L_{i n c}-L_{p, i n c}}\left|V_{l, \psi}\right|\);
if \(T_{g} \geq T_{g, \min }\) and \(\chi>\mu\) then
    Set vehicle platoon size \(\eta=\sum_{l \in L_{p, i n c}}\left|V_{l, \omega}\right|\);
    if \(\eta\) null or \(\eta>\nu\) then
        Set \(\chi=0\);
        Set next phase to next phase in cycle \(p \in P\);
    end if
end if
```

Algorithm 3 SOTL algorithm.

## 6 Results and Discussion

### 6.1 Analysis

We evaluate the performances of the model by EMTD over 3000 hours of simulation, in a two-step comparative analysis.
(1) We first assess the performances in full detection, by comparing DQN with FD to Max Pressure and SOTL. Figure 4 compares the probability distribution functions by values and scenarios. Figure 5 compares the means and standard deviations by scenarios. (2) We then assess the performances in partial detection, by comparing DQN with PD to DQN with FD. Figure 6 compares values between FD and PD by CV penetration rates and scenarios. Figure 7 estimates the average loss between FD and PD by scenarios and ranges of CV penetration rates.

Fig. 4 EMTD probability distributions for DQN with FD, Max Pressure and SOTL; by value, and by scenario
![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-10.jpg?height=2140&width=1101&top_left_y=204&top_left_x=792)

Fig. 5 EMTD mean and standard deviation for DQN with FD, Max Pressure and SOTL; by scenario
![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-11.jpg?height=790&width=1101&top_left_y=206&top_left_x=796)

### 6.1.1 Full Detection

From Figs. 4 and 5, DQN with FD performs better than the two ATSC algorithms in all scenarios.

In scenario (a) with a 2-phases program, a small improvement is visible in the probability distribution curve. The mean is slightly lower, with a standard deviation similar to those of Max Pressure and SOTL. We assume that this scenario is simple and does not allow for a relevant margin of progress and further optimization past actuated methods, and that the small size of the road network has led to over-saturation in many episodes with high demands. Nonetheless, performances are at least equivalent to ATSC, and this with cost-efficiency.

In scenarios (b) and (c) with 4-phases programs, DQN with FD outperforms significantly Max Pressure and SOTL. While both means are strongly lower, the most notable results here are the differences in standard deviations, which are low for DQN with FD and high for the ATSC algorithms. This is confirmed in the probability distribution curves, which form dense spikes concentrated around lower values for DQN with FD, while being spread out and flattened over wider ranges of values for both Max Pressure and SOTL. This implies that DQN with FD is more robust towards a great diversity of traffic situations than the actuated methods, for complex intersections with varying demands and 4-phases programs. We think that the power term introduced in the reward function (Section 4.3) which prioritizes many short delays over fewer large ones (fairness) has a role in minimizing the variance of car delays.

### 6.1.2 Partial Detection

From Figs. 6 and 7, DQN with PD converges towards FD, as the CV penetration rate increases.

The performances in PD diverge strongly for CV penetration rates less than 10\%. They approach asymptotically the performances for FD for CV penetration rates from 10\% to 40\%, and the performances are quasi identical with CV penetration rates higher than 40\%, from DQN with PD to DQN with FD.

We estimate the average loss of DQN with PD, i.e. the average performance gain of FD over PD, in a range of CV penetration rates, in percentage. For very low CV penetration rates less than $10 \%$, the performance loss is very high, 50\% to 80\%. It then decreases markedly in the following ranges of CV penetration rates from 10\% to 40\%, being approximately in 20\% to 40\%. Finally, it stabilizes under 20\% starting from CV penetration rates in 40\% to 50\%, and then decreases with increasing CV penetration rates until reaching DQN with FD.

### 6.2 Observation in SUMO

We observed the trained, deployed DQN agent controlling traffic signals in SUMO with the optimal learned policy. It effectively learned that phase changes induce wasted time due to the intermediate transitions through change and clearance intervals, and thus maintains the ongoing phases for sufficiently long green intervals to avoid flickering, and to minimize the accumulated waiting time and the number of stops in a queue. Yet, the agent also learned to promote

![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-12.jpg?height=1537&width=841&top_left_y=202&top_left_x=170)
Fig. 6 EMTD for DQN with FD and DQN with PD; by CV penetration rate, and by scenario

fairness among phases, and lanes with lower demand are not blocked in favor of minimum travel times in lanes with higher demand. Moreover, it learned to instantly adapt to changing flows and to balance phase changes adequately to maximize speed for all incoming vehicles, thus minimizing total delay. This learned policy performs efficiently for CV penetration rates as low as 20\%, which appears as the lower bound to infer traffic flow parameters from the CVs in a partially observed environment. We give in Fig. 8 the distributions of different actions (green phases) for different scenarios (a), (b) and (c) with the DQN FD algorithm. These frequencies depend on the definition of the phases, and also on the traffic volumes of the car inflows. For example, actions 2 and 4 in scenarios (b) and (c) correspond to turn left movements, which should be relatively low in the considered traffic inflows.

In Fig. 9, we show possible gains obtained by the introduction of fairness in the definition of the reward in Section 4.3. We give in Fig. 9 the average delays by car obtained for the two cases of fair reward (reward definition of Section 4.3 with Eq. 1), and unfair reward (reward defintion of Section 4.3 where Eq. 1 is replaced with Eq. 2 below). Figure 9 shows clearly that our definition of the reward gives lower car delays compared to a reward definition without the power term for fairness. Although the gains are very low here, but they are expressed by car, and only for passing through one intersection. We think that these gains would be significant for a high traffic demand passing through tens of intersections in a large network. Moreover, as known in road traffic, when the delays increase, the queue lengths increase consequently; and since the length of the roads are limited, spillback phenomena can be observed on a large network, which then generally cause propagation of congestion, and induce amplification of car delays.

$$
\operatorname{ts} d(t)=\sum_{i}\left(1-\frac{v_{i}(t)}{v_{\max }}\right) .
$$

Else, for CV penetration rates under 20\%, the DQN agent performs poorly, and due to the learned cost of phase change and the few detected vehicles, traffic signals are maintained for very long times, creating jams in all incoming approaches and locking the intersection. This issue can be limited in practice by defining a maximum green interval $T_{g, \text { max }}$, after which a phase change is enforced in a cycle, thus the controller acting as a pretimed fixed program for very low CV penetration rates.

### 6.3 Summary

We summarize the performances and draw two main results:

1. From the comparative analysis in full detection and the observations in SUMO, the proposed DQN model substantially improves the performances of TSC compared to deployed actuated methods Max Pressure and SOTL, achieving both fairness between vehicles and global efficiency at the intersection. Moreover, the DQN model is more robust and adaptive to a high diversity of traffic situations, for more complex intersection configurations with varying traffic demands and for 4-phases programs.
2. From the comparative analysis in partial detection and the observations in SUMO, the proposed DQN model functions for CV penetration rates from 20\% upwards. Thus, we propose two performance thresholds: (1) the acceptability threshold, whereupon the DQN model

Fig. 7 EMTD loss (\%) between DQN with FD and DQN with PD for all scenarios; by range of CV penetration rate
![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-13.jpg?height=719&width=1095&top_left_y=206&top_left_x=798)

becomes advantageous to deploy in PD, at CV penetrations rates $p_{c v} \geq 20 \%$, and (2) the optimality threshold, whereupon the DQN model in PD attains high efficiency similar to FD, at CV penetrations rates $p_{c v} \geq 40 \%$.

## 7 Conclusion and Perspectives

### 7.1 Conclusion

In this paper, we presented a novel model for deep Qlearning traffic signal control at single intersections with partial detection over connected vehicles. We introduced a new state representation for partially observable environments, partial DTSE, and a new reward function for TSC, total squared delay. Additionally, we provided tuned values for the convolutional dueling DQN architecture and hyper-parameters.

We evaluated the model performances against two existing actuated controllers, Max Pressure and SOTL, in a two-step comparative analysis by episode mean total delay. As a result, we concluded the model to be more efficient than the ATSC algorithms for 4-phases programs in full detection, and estimated partial detection performance thresholds for CV penetration rates: acceptability at 20\% and optimality at 40\%.

### 7.2 Perspectives

This work can be pursued in many ways: (1) We assumed information on CVs to be exact despite imprecise infrastructures, and probabilistic estimation methods could be used to compensate for the uncertainty in measurements. (2) We trained a new agent for each scenario, and we think that partial DTSE could be generalized across multiple intersection sizes with zero-padding. (3) We proposed a reward function over all vehicles that learns entirely in the simulator, while one based only on CVs could continue to optimize policies after deployment at a real intersection. (4) We suggested to limit degraded performances for low CV penetration rates with a maximum green interval, but

![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-13.jpg?height=474&width=1719&top_left_y=1929&top_left_x=174)
Fig. 8 The distributions of the different actions (green phases) for scenarios (a), (b) and (c) with the DQN FD algorithm. The action indices (1 and 2 for scenario (a), and 1,2,3 and 4 for scenarios (b) and (c) are the ones given in Fig. 1

![](https://cdn.mathpix.com/cropped/6bb1606e-541b-46b3-aa59-ac2e9d0e3001-14.jpg?height=695&width=835&top_left_y=202&top_left_x=172)
Fig. 9 The average delay per car for scenario (b): 4 phases, 3×3 incoming lanes. In red the reward is as defined above in Section 4.3. In blue, the reward is the same as in Section 4.3 but where Eq. 1 is replaced with Eq. 2 above

a more efficient solution appears as necessary. (5) We provided a model for single agent TSC, and we believe that it could be extended to decentralized multi agent RL for communicating grids of coordinated traffic lights. (6) We tested the model only on synthetic edited data, and it could be further validated on real world simulated networks, e.g. with the Luxembourg SUMO traffic (LuST) scenario [4].

Furthermore, other network configurations; e.g. 3-way and 5-way intersections; or road parameters; e.g. prioritized vehicles, pedestrian crossings, public transports; could be explored.

From these perspectives and the results discussed before, we find the proposed model to be both effective and promising.

Abbreviations RL, Reinforcement learning; DQN, Deep Q-learning Network; TSC, Traffic signal control; ATSC, Actuated TSC; MARL, Multi agent reinforcement learning; IoT, Internet of things; GPS, Global Positioning System; DSRC, Dedicated short ranged communications; V2I, Vehicle-to-Infrastructure; C-V2X, Communication Vehicle-to-Everything; CV, Connected vehicles; DTSE, Discrete traffic state encoding; 3DQN, Dueling Double DQN; SUMO, Simulation of Urban mobility; SOTL, Self-organizing traffic lights; MDP, Markov Decision Process; POMDP, Partially Observable Markov Decision Process; FD, Full detection; PD, Partial detection; TD, Temporal difference; E,W,N,S, East, West, North, South; CNN, Convolutional neural network; 2D, Two dimensional; FC, Fully connected; ELU, exponential linear unit; CPU, Central processing unit; EMTD, Episode mean total delay; LuST, Luxembourg SUMO traffic.

## Declarations

Conflict of Interests The authors declare that they have no conflict of interest.

## References

1. Alam, J., ey, M.K.: Design and analysis of a two stage traffic light system using fuzzy logic. J. Inf. Technol. Softw. Eng. 5, 1-9 (2015)
2. Alemzadeh, S., Moslemi, R., Sharma, R., Mesbahi, M.: Adaptive traffic control with deep reinforcement learning towards state-ofthe-art and beyond. arXiv: 2007.10960 (2020)
3. Chen, C., Wei, H., Xu, N., Zheng, G., Yang, M., Xiong, Y., Xu, K., Li, Z.: Toward a thousand lights: decentralized deep reinforcement learning for large-scale traffic signal control. In: Proceedings of the AAAI conference on artificial intelligence, vol. 34(04), pp. 3414-3421. https://doi.org/10.1609/aaai.v34i04.5744. https://ojs.aaai.org/index.php/AAAI/article/view/5744 (2020)
4. Codecà, L., Frank, R., Engel, T.: Luxembourg sumo traffic (lust) scenario: 24 hours of mobility for vehicular networking research. In: 2015 IEEE vehicular networking conference (VNC), pp. 1-8 (2015)
5. Gao, J., Shen, Y., Liu, J., Ito, M., Shiratori, N.: Adaptive traffic signal control deep reinforcement learning algorithm with experience replay and target network. arXiv: 1705.02755 (2017)
6. Genders, W., Razavi, S.N.: Evaluating reinforcement learning state representations for adaptive traffic signal control. In: ANT/SEIT (2018)
7. Genders, W., Razavi, S.N.: An open-source framework for adaptive traffic signal control. arXiv: 1909.00395 (2019)
8. Gershenson, C.: Self-organizing traffic lights. Complex Syst.: 16 (2005)
9. Hasselt, H.V., Guez, A., Silver, D.: Deep reinforcement learning with double q-learning. arXiv: 1509.06461 (2016)
10. Hessel, M., Modayil, J., Hasselt, H.V., Schaul, T., Ostrovski, G., Dabney, W., Horgan, D., Piot, B., Azar, M.G., Silver, D.: Rainbow: Combining improvements in deep reinforcement learning. In: AAAI (2018)
11. Kheterpal, N., Parvate, K., Wu, C., Kreidieh, A., Vinitsky, E., Bayen, A.M.: Flow: deep reinforcement learning for control in sumo (2018)
12. Kingma, D.P., Ba, J.: Adam: a method for stochastic optimization. CoRR arXiv: 1412.6980 (2015)
13. Krajzewicz, D., Erdmann, J., Behrisch, M., Bieker, L.: Recent development and applications of sumo - simulation of urban mobility (2012)
14. Krizhevsky, A., Sutskever, I., Hinton, G.E.: Imagenet classification with deep convolutional neural networks. Commun. ACM 60, 84-90 (2012)
15. Li, L., Lv, Y., Wang, F.: Traffic signal timing via deep reinforcement learning. IEEE/CAA J. Autom. Sinica 3, 247-254 (2016)
16. Liang, X., Du, X., Wang, G., Han, Z.: A deep reinforcement learning network for traffic light cycle control. IEEE Trans. Veh. Technol. 68, 1243-1253 (2019)
17. Lillicrap, T.P., Hunt, J.J., Pritzel, A., Heess, N.M.O., Erez, T., Tassa, Y., Silver, D., Wierstra, D.: Continuous control with deep reinforcement learning. CoRR arXiv: 1509.02971 (2016)
18. Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., Riedmiller, M.A.: Playing atari with deep reinforcement learning. arXiv: 1312.5602 (2013)
19. Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A.A., Veness, J., Bellemare, M.G., Graves, A., Riedmiller, M.A., Fidjeland, A., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., Hassabis, D.: Human-level control through deep reinforcement learning. Nature 518, 529-533 (2015)
20. Nguyen Van Phu, C., Farhi, N.: Estimation of urban traffic state with probe vehicles. IEEE Trans. Intell. Transp. Syst. 22, 2797-2808 (2021)

21. Płaczek, B.: A self-organizing system for urban traffic control based on predictive interval microscopic model. arXiv: 1406.1128 (2014)
22. Stevens, M., Yeh, C.: Reinforcement learning for traffic optimization (2016)
23. Sutton, R., Barto, A.: Reinforcement learning: an introduction (2nd edn.). http://incompleteideas.net/book/RLbook2020.pdf (2018)
24. Touhbi, S., Babram, M.A., Nguyen-Huu, T., Marilleau, N., Hbid, M.L., Cambier, C., Stinckwich, S.: Adaptive traffic signal control : exploring reward definition for reinforcement learning. In: ANT/SEIT (2017)
25. van der Pol, E., Oliehoek, F.A.: Coordinated deep reinforcement learners for traffic light control (2016)
26. Varaiya, P.: Max pressure control of a network of signalized intersections. Trans. Res. Part C-emerging Technol. 36, 177-195 (2013)
27. Vidali, A., Crociani, L., Vizzari, G., Bandini, S.: A deep reinforcement learning approach to adaptive traffic lights management. In: WOA (2019)
28. Wang, Z., Schaul, T., Hessel, M., Hasselt, H.V., Lanctot, M., de Freitas, N.: Dueling network architectures for deep reinforcement learning. arXiv: 1511.06581 (2016)
29. Wei, H., Zheng, G., Yao, H., Li, Z.: IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control, pp. 2496-2505. Association for Computing Machinery, New York (2018). ISBN 9781450355520. https://doi.org/10.1145/3219819.3220096
30. Wei, H., Chen, C., Zheng, G., Wu, K., Gayah, V.V., Xu, K., Li, Z.J.: Presslight: learning max pressure control to coordinate traffic signals in arterial network. In: Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining (2019a)
31. Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., Zhang, W., Zhu, Y., Xu, K., Li, Z.: Colight: Learning network-level cooperation for traffic signal control. In: Proceedings of the 28th ACM international conference on information and knowledgemanagement, CIKM '19, pp. 1913-1922. New York (2019b). Association for Computing Machinery. ISBN 9781450369763. https://doi.org/10.1145/3357384.3357902
32. Wei, H., Zheng, G., Gayah, V.V., Li, Z.J.: A survey on traffic signal control methods. arXiv: 1904.08117 (2019c)
33. Yan, S., Zhang, J., Büscher, D., Burgard, W.: Efficiency and equity are both essential: A generalized traffic signal controller with deep reinforcement learning. In: 2020 IEEE/RSJ international conference on intelligent robots and systems (IROS), pp. 5526-5533 (2020). https://doi.org/10.1109/IROS45743.2020.9340784
34. Zhang, R., Leteurtre, R., Striner, B., Alanazi, A.S., Alghafis, A., Tonguz, O.K.: Partially detected intelligent traffic signal control: environmental adaptation. In: 2019 18th IEEE international conference on machine learning and applications (ICMLA), pp. 1956-1960 (2019)
35. Zhang, R., Ishikawa, A., Wang, W., Striner, B., Tonguz, O.K.: Using reinforcement learning with partial vehicle detection for intelligent traffic signal control. IEEE Trans. Intell. Transp. Syst. 22, 404-415 (2021)
36. Zheng, G., Xiong, Y., Zang, X., Feng, J., Wei, H., Zhang, H., Li, Y., Xu, K., Li, Z.: Learning phase competition for traffic signal control. In: Proceedings of the 28th ACM international conference on information and knowledge management, CIKM '19, pp. 1963-1972. New York (2019). Association for Computing Machinery. ISBN 9781450369763. https://doi.org/10.1145/3357384.3357900

Publisher's Note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

Springer Nature or its licensor (e.g. a society or other partner) holds exclusive rights to this article under a publishing agreement with the author(s) or other rightsholder(s); author self-archiving of the accepted manuscript version of this article is solely governed by the terms of such publishing agreement and applicable law.


[^0]:    - Nadir Farhi
    nadir.farhi@univ-eiffel.fr
    ${ }^{1}$ Cosys-Grettia, University Gustave Eiffel, F-77454, Marne-la-Vallée, France

[^1]:    ${ }^{1}$ Fairness is to be understood here as follows: A distribution $d_{1}$ of delays over vehicles is fairer than another distribution $d_{2}$ of delays over vehicles, if $d_{1}$ is closer to the uniform distribution, compared to $d_{2}$.

