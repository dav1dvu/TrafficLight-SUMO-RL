# TS-PVL: Two-Stage Deep-Reinforcement-Learning-Based Traffic Light With Pedestrian-Vehicle Control in Mixed-Autonomy Traffic 

Gongquan Zhang, Helai Huang ${ }^{\text {(iD) }}$, and Fangrong Chang ${ }^{\text {(D) }}$


#### Abstract

Deep reinforcement learning (DRL) has become a proactive control strategy at intersections in mixed-autonomy traffic of connected autonomous vehicles (CAV) and humandriven vehicles (HDV). Despite the superior performance of DRL in intersection application and vehicle efficiency optimization compared to traditional traffic signal control (TSC) methods, scant research focused on pedestrians, one key and vulnerable component of traffic participants, especially pedestrian safety. Based on DRL techniques and protected/prohibited right-turn (PPRT) policy that regulates vehicular right-turn movement for pedestrian protection, this study proposes a two-stage pedestrianvehicle TSC system called TS-PVL, which cooperative control the traffic signal and pedestrian-vehicle flows, aiming to minimize pedestrian-vehicle conflicts and delays. The first stage adopts the DRL algorithm frameset, comprising the state, action, and reward designed for pedestrians and vehicles, to schedule the green time of PPRT signals. The second stage implements a speed planning model based on the DRL-solved signal timing to manage pedestrian and vehicle movement. To evaluate TS-PVL effectiveness, a real-world intersection with daylong traffic flow data in Changsha City is simulated as the case study in mixed-autonomy traffic using various CAV and HDV carfollowing models. Experimental results show that the proposed TS-PVL method reduces total delay by $\mathbf{1 5 . 6 \%}$, stop frequency by $\mathbf{1 7 . 2 \%}$, pedestrian-vehicle conflicts by $\mathbf{2 8 . 3 \%}$, and jaywalking incidents by 31.5\% compared to current TSC and DRL-based TSC methods. Besides, as the market penetration rates of CAVs in mixed-autonomy traffic increase, the efficacy of TS-PVL reaches its optimal level.


Index Terms-Deep reinforcement learning (DRL), mixedautonomy traffic, pedestrian-vehicle conflict, speed planning, traffic signal control (TSC).

[^0]
## I. Introduction

PEDESTRIANS are an important companent of intensection traffic participants. Houever, evising trafic signal control (TSC) methods do not reservit right: uning venicles. incressing the ris of pedesträn-vehicle collisions II. Win which result in is sinfinican dumange to people and popersy. To minigare hebe conlishon, the procetcaldrophabilied righ: um (PPRT poicy is proposed to offer dedicated signal phases in adjusings sigan timing for right-urun vehicles and crossing persentians 12 l, aiming to minimize pedestrainvehicle ineracritions. Altitoges ppri cen theoretically avoid posetrimin whefice inerestions, its effectivenes in redicing collision rik and envirum, pedestrican safely remains insufficiently valiated [3]. PPRT allocaing gerea signal iminig to padestrians my decresse vehicle throughput (14). Thereforic, decleroping an effective tSC method to improve
![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-01.jpg?height=37&width=801&top_left_y=1431&top_left_x=1081)
![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-01.jpg?height=39&width=846&top_left_y=1470&top_left_x=1113) and verbile-t-infrafactured (V2) technologises revolutionize utratni timescetions, forming mixed-a surforony yufafic consisting of humand-diner, verhieles (HDV) and commected autonomous veticles (CAV) cuipiped with collison avoidatice capabliius [5]. Through onbanard devies and ratar communicition. traffic lights and CAVs can hare resal-ime rafific data, fectiltaing infleligent TSC and corciniated control among (revieles. In this cerard. dep reíriorement learning (DRL), Lechology provides cecticial support for initomation processing and decision-maining in TSC opinimizion (61. Leveraging V2V and V21 communication data. DRL. develop an agent to observe intensection raffe cates and implement appropriate contro stragegis to maximine crevarads, i.e. opinimizion gals. Existing suatis have demonatrade the persedietive espaphilities of DRL in adjusing signal fining to ensure the octerty mocement of vended and pedestrains 17 , 85 , 99 .
Mew of the licrature emphasics its espinicition of DRLbased TSC systems to improve vendice throughput or readuce delass, but very few consider pedestrian safely and cfficinency: Of the suates imoviving pedestrimin optimiziation at intercescions, may atempt 1 orduce overal pedestricianvenicle delass by either exploring trajectory optimization techniques (10), IIII to talance the passes equiones of pedestrings and vehiles of uniliang the pRL ageriting to adjus signal iminings 17 , (18) Homere, these subles have

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-02.jpg?height=400&width=846&top_left_y=183&top_left_x=183)
Fig. 1. Motivation and goals of TS-PVL.

not fully optimized pedestrian safety and leveraged the active collision-avoidance capabilities of CAVs. Thus, there is a gap in the literature on TSC that optimizes pedestrian safety in mixed-autonomy traffic.

To address these gaps, this study proposes a two-stage pedestrian-vehicle light (TS-PVL) to control the traffic signal and pedestrian-vehicle flow using the DRL techniques and speed planning model. TS-PVL balances the advantages of TSC and CAVs to improve pedestrian safety and reduce overall delays. In Fig. 1, TS-PVL addresses inefficiencies and safety risks of traditional traffic control by coordinating vehicles, pedestrians, and signals through V2I/V2V communication and PPRT policy, targeting simultaneous improvements in traffic efficiency and pedestrian safety. Our major contributions are listed below.

1) Construction of Mixed-Autonomy Traffic Scenarios: We craft the simulated intersection using real-world intersection parameters in Changsha City [12]. A mixed-autonomy traffic scenario of CAVs, HDVs, and pedestrians is established by integrating traffic flow data and calibrating car and pedestrian behaviors.
2) Pedestrian Safety Evaluation: We distinguish between pedestrian-vehicle collisions and conflicts, then analyze pedestrian-vehicle conflict scenarios to construct a PPRT policy for TSC to improve pedestrian safety.
3) Novel DRL Framework With Special State/Action/Reward and Speed Planning Model: We develop a DRL algorithm framework incorporating the agent to adjust signal timings and a speed planning model to cruise pedestrians and CAVs. Agents' state definition includes information on pedestrian and vehicle position and velocity. Action is the set of PPRT-based signal phases. The reward involves two optimization goals: (a) pedestrian and (b) vehicle efficiency.
4) Pedestrian-CAV Speed Planning Model to Avoid Collisions and Reduce Delays: Based on the agentsolved signal timing, we construct a speed planning model for pedestrians and CAVs to avoid potential traffic conflicts and reduce delays.
5) Real-World Simulation Experiments: We compare and evaluate the optimization effects of TS-PVL against other TSC methods in terms of pedestrian safety and traffic efficiency, analyzing the optimization mechanisms of TS-PVL. The robustness of TS-PVL under various

CAV penetration scenarios is tested to explore the effectiveness of CAVs in mixed-autonomy traffic.

## II. Related Works

This section presents existing TSC studies considering pedestrians, TSC systems using DRL techniques, and the joint control of traffic signals and CAVs in mixed-autonomy traffic.

## A. TSC Considering Pedestrians

In TSC considering pedestrians, some researches leaned toward conventional methodologies. Li and Wu [13] proposed a pedestrian button activation mechanism to adjust signal phases. Pedestrians can utilize the crossing request system installed at intersections, triggering a crossing request when intending to traverse the pedestrian crosswalk, thereby securing a fixed phase for crossing. However, button malfunction or suboptimal phase configurations result in a meager 50\% utilization rate for crossing request buttons at intersections [4]. To tackle this issue, automated detection systems utilizing sensors, such as infrared and radar were implemented to discern pedestrian presence. Surveillance cameras were deployed to monitor pedestrian activity within crosswalks and optimize clearance times based on pedestrian volumes [14], [15]. Alternatively, methodologies involving the allocation of pedestrian-specific phases were suggested to mitigate pedestrian-vehicle interactions.

Conversely, some research has explored various AI algorithms to refine TSC systems. For example, Zhang et al. [16] introduced a traffic signal methodology combining pedestrian safety and vehicle delay, which set an additional dynamic all-red phase to curb pedestrian violations on crosswalks. Liu [17] proposed an intelligent TSC approach founded on distributed multiagent $Q$-learning, which accommodates realworld TSC constraints, mitigating vehicle delay and pedestrian crossing hazards. Dasgupta et al. [18] devised a multiagent deep deterministic policy gradient (DDPG) model, which accounts for pedestrian wait times within the RL state space and assigns distinct priorities to different vehicles, curtailing pedestrian waiting times at intersections. Additionally, Xu et al. [8] proposed a reinforcement learning (RL)-based TSC system that integrates pedestrian access to enhance the efficiency/safety of multi-intersection control in 6G era. Yazdani et al. [9] presented a novel DRL-based intelligent pedestrian-vehicle light with adjustable timings that optimize vehicle and pedestrian flow, reducing total user delays.

## B. DRL-Based TSC

With the development of artificial intelligence technology, researchers applied RL techniques to TSC. Initially, the $Q$-learning algorithm was used for TSC, which led to a sharp increase in algorithm complexity and hindered model training. Hence, some research combined deep learning (DL) with RL to promote the DRL algorithm in TSC applications. Mo et al. [19] introduced the Distributional DDQN algorithm, enhancing the robustness of TSC systems by incorporating distributed RL methods. Liang et al. [20] improved training
performance with the D3QN model, which combines Dueling DQN and Double DQN [21].

Compared to the $Q$-learning algorithm, another DRL algorithm commonly applied in TSC is the actor-critic (AC) method [22]. The Actor selects actions based on $Q$-value function estimates, while the Critic evaluates the quality of actions. Parallel and asynchronous computing accelerates learning speed, enabling agents to achieve optimal convergence in shorter timeframes to enhance agent performance. The asynchronous advantage AC algorithm (A3C) is widely used in TSC, separately updating policy and value networks using parallel processors [23]. Based on the AC method, the DDPGS algorithm estimates deterministic policy gradients in the state space [24], enhancing learning efficiency in probability algorithms with dual-network structures and experience replay techniques.

## C. Joint Control in Mixed-Autonomy Traffic

V2V and V2I communication technology facilitates the joint control of signal timing and CAVs to regulate traffic flow. In mixed-autonomy traffic, most researches assume that the real-time information of all vehicles is available through the intelligent networked center, achieving complete control or guidance of CAVs and traffic signals through the V2I infrastructure. Li and Zhou [25] used the rolling optimization method to update signal cycles and calculate the speed of future vehicles. Yu et al. [26] constructed a mixed integer linear programming model that optimizes signal timing and CAV trajectory. The model considers all turning traffic flows and optimizes phase sequence and cycle duration. Yao et al. [27] proposed a two-stage adaptive TSC algorithm based on DRL techniques and CAV speed guidance.

To the best of our knowledge, TSC systems based on $Q$ -learning and AC algorithms are widely developed, but DRL methods for the joint control of traffic signals and CAVs have not been well studied. Although existing research indicates that joint control in mixed-autonomy traffic performs better in optimizing vehicle throughput than DRL-based TSC, it has not considered pedestrians. The main reasons are as follows.

1) Signal phase allocation that considers both pedestrians and vehicles is more complex.
2) The interaction changes from between the traffic light controller and CAV to a three-way interaction among the traffic light controller, pedestrians, and CAV, increasing environmental complexity and challenging the stable convergence of DRL training.
3) The compatibility of optimization goals, namely, the tradeoff between pedestrian safety and traffic efficiency, raises the question of minimizing efficiency loss while ensuring pedestrian safety.

The proposed TS-PVL model aims to overcome these difficulties by leveraging the advantages of DRL methods to achieve cooperative control of traffic signals, pedestrians, and CAV, thereby proactively improving pedestrian safety and traffic efficiency at intersections.

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-03.jpg?height=382&width=844&top_left_y=180&top_left_x=1098)
Fig. 2. TSC scenario.

## III. TS-PVL Design

This section states the TSC problem, reviews the DRL techniques in TSC, and proposes the design of the DRL component (state, action, reward). Then, we construct the speed planning model of pedestrians and CAVs to cooperatively control with the TSC system that adopts the double dueling DQN (D3QN) framework.

## A. Problem Statement

1) Intersection Scenario: The simulated intersection features a cross-shaped layout with four approach lanes and bidirectional ten-lane roads, facilitating the movement of vehicles and pedestrians in multiple directions. Typically, along the entrance direction, the leftmost/right-most lane permits vehicular left-turning or right-turning movement, and other lanes are strictly for straight movement, each lane measuring 3.5 m in width. The intersection design spans 500 m upstream and downstream, as illustrated in Fig. 2. Phases 1 and 3 permit vehicular/pedestrian straight movement through the intersection from the North/South or East/West direction. Phases 2 and 4 facilitate left turns for vehicles while prohibiting pedestrian crossing. Right-turning vehicles are unlimited by signal phases. Local authorities determine the duration of each traffic signal phase based on historical traffic data modeling. A three-second yellow signal is set between adjacent phases.
2) Pedestrian-Vehicle Interaction/Conflict: Given the infrequency of accidents, incomplete data, and lengthy data collection cycles, pedestrian-vehicle collisions are unavailable for intersection safety assessment [28]. Traffic conflict is the process where two or more road users approach each other in time and space under observable conditions, and there is the risk of a collision without emergency measures [29]. The subjects and primary conditions of traffic accidents and conflicts are identical. Their distinction lies in the necessity of emergency measures (see Fig. 3). Compared to collisions, traffic conflicts offer advantages in their higher frequency of occurrence, stronger observability, and shorter data collection cycles, rendering traffic conflict technology a practical method for intersection safety assessment.
Safety surrogate measures are critical methods used to assess the occurrence of traffic conflicts, and they are

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-04.jpg?height=382&width=849&top_left_y=180&top_left_x=183)
Fig. 3. Traffic conflict description. (a) Safety level. (b) Difference between conflicts and accidents.

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-04.jpg?height=529&width=849&top_left_y=709&top_left_x=180)
Fig. 4. Pedestrian-vehicle conflict and PET calculation.

classified into three main categories [30]. The first category consists of time indicators, such as time-to-collision (TTC), which refers to the time required for two or more road users approaching each other to travel from a specific moment to the conflict point while maintaining velocity vectors. The second category includes conflict indicators related to the motion state of vehicles, such as the deceleration-safety-time (DST), which represents the deceleration required for cars to avoid crashes with pedestrians. The third category comprises time indicators determined by the combined motion states of both road users, such as post-encroachment-time (PET), which denotes the time difference between one road user leaving the conflict point and another road user arriving at the same moment. Since pedestrians and right-turning vehicles primarily conflict in intersection areas where their movement directions intersect in phase 1 and 3, analyzing the temporal and spatial interaction processes is necessary. Therefore, PET is chosen to calculate the conflict frequency [3]. Regarding the conflict zone, two scenarios are illustrated in Fig. 4. Either vehicles pass the conflict point before pedestrians or pedestrians pass the conflict point before vehicles

$$
\mathrm{PET}=\left|t_{p}-t_{v}\right|
$$

where $t_{p}$ and $t_{v}$ are the moments when pedestrians and vehicles reach the conflict point. A traffic conflict exists

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-04.jpg?height=352&width=743&top_left_y=180&top_left_x=1147)
Fig. 5. Logic of DRL applied in TSC.

as $t_{\text {PET }}(s)<3 s$ [31]

$$
\mathrm{TC}=\left\{\begin{array}{cl}
1, & t_{\mathrm{PET}}(s)<3 s \\
0, & \text { otherwise }
\end{array}\right.
$$

B. Deep Reinforcement Learning

The logic of DRL lies in the agent's perception of the environment's state, action selection, and rewards returned by the environment to learn the optimal policy in Fig. 5. In balancing the relationship between exploration and exploitation, the agent selects the action $a_{t}$ based on the current state $s_{t}$, the environment returns rewards $r_{t}$, and the agent updates its policy $\pi$ or value function based on the rewards. The agent optimizes the policy through continuous interaction and learning processes to maximize long-term cumulative rewards.

In TSC, RL employs the $\varepsilon$-greedy rule to explore the action space, i.e., the signal controller has a certain probability $\varepsilon$ of randomly selecting an action, or it selects the action that maximizes the estimated $Q$-value with probability $1-\varepsilon$. Through continuous exploration and "trial and error," the signal controller learns the optimal policy. The reward is defined as

$$
R_{t}=\sum_{k=0}^{\infty} \gamma^{k} \cdot r_{t+k}
$$

where $r_{t+k}$ is the reward after executing the action $a_{t}$ at time step $t . \gamma \in[0,1]$ is the attenuation coefficient. The reward $R_{t}$ obtained by the signal controller at time step $t$ would decay with the coefficient of $\gamma^{k}$.

The policy $\pi$ for selecting actions by the signal controller is represented through the value function of traffic signal phases

$$
\begin{aligned}
V_{\pi}(s) & =E_{\pi}\left[R_{t} \mid s_{t}=s\right]=E_{\pi}\left[\sum_{k=0}^{\infty} \gamma^{k} \cdot r_{t+k} \mid s_{t}=s\right] \\
& =E_{\pi}\left[r(s, a)+\gamma V_{\pi}\left(s^{\prime}\right) \mid s\right] \\
& =\sum_{a} \pi(a \mid s)\left[r(s, a)+\gamma \sum_{s^{\prime}} P\left(s^{\prime} \mid s, a\right) V_{\pi}\left(s^{\prime}\right)\right]
\end{aligned}
$$

where $V_{\pi}(s)$ denotes the expected return of the adopted policy $\pi$ at the state $s, E_{\pi}$ is the expected value of the adopted policy $\pi, \sum_{k=0}^{\infty} \gamma^{k} . r_{t+k}$ is the cumulative decay future reward, $s_{t}$ and $s^{\prime}$ are the state at time step $t$ and $t+1, r(s, a)$ is current reward of taking action $a$ at state $s, \pi(a \mid s)$ is policy probability,
and $P\left(s^{\prime} \mid s, a\right)$ is the probability from the state $s$ transfers to the state $s^{\prime}$ after taking action $a$

$$
V_{\pi^{*}}(s)=\max _{\pi} V_{\pi}(s)
$$

where $\pi^{*}$ is the optimal policy. In another way, the actionvalue function is defined as

$$
\begin{aligned}
Q_{\pi}(s, a) & =E_{\pi}\left[R_{t} \mid s_{t}=s, a_{t}=a\right] \\
& =E_{\pi}\left[r(s, a)+\gamma \mathrm{Q}\left(s^{\prime}, a^{\prime}\right) \mid s, a\right]
\end{aligned}
$$

where $a_{t}$ is the action taken at time step $t$. Based on the Bellman function, the (6) is composed to

$$
\begin{aligned}
V_{\pi^{*}}(s, a)= & \max _{a} Q_{\pi^{*}}(s, a) \\
& Q(s, a) \leftarrow Q(s, a) \\
& +\alpha\left(r(s, a)+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime}\right)-Q(s, a)\right)
\end{aligned}
$$

where $a^{\prime}$ is the action taken at time step $t+1, r$ is the reward after the action $a$ is taken at the state $s$, and $\alpha$ is learning rate.

In general, TSC policy is represented by a $Q$-value table. However, as the traffic state at intersections is highly complex, using a $Q$-value table to make action decisions leads to the problem of dimension explosion. This issue can be addressed by utilizing neural networks to approximate the utility function of actions, such as in deep $Q$-learning Networks (DQN). The neural network parameters, denoted as $\theta$, determine the actual value of selecting the action $a$ by the signal controller in traffic state $s$ as $y^{*}$. Here, $Q\left(s^{\prime}, a^{\prime} ; \theta\right)$ represents the estimated value of taking phase action $a^{\prime}$ under traffic state $s^{\prime}$ by the neural network $\theta$

$$
Q_{\pi}(s, a)=r+\gamma \max _{a}^{\prime} Q\left(s^{\prime}, a^{\prime} ; \theta\right) .
$$

In the interaction process between the agent and the environment, a sequence of samples consisting of states, actions, and rewards $\left(s, a, r, s^{\prime}\right)$ is collected and stored in a memory pool. Subsequently, a series of samples are randomly selected from the memory pool for batch learning, updating the policy or value function of the agent, and iterating repeatedly to converge the optimal policy.

In this study, a sufficient number of samples are generated by interaction through repeated training on mixed-autonomy traffic simulation until DRL converges to the optimal policy. The D3QN algorithm is selected, which uses two neural networks to address the problem of overestimation in the traditional DQN algorithm and decomposes the $Q$-values into two parts to accelerate the convergence.

## C. Agent Design

1) State Definition: We employ a nonuniform division approach using discrete traffic state encoding to partition sidewalks and each lane, extracting position and velocity information for vehicles and quantity information for pedestrians to represent the intersection state. Lanes and sidewalks are divided into cells, each lane segmented into a single cell, as illustrated in Fig. 6. Within each column of cells, ten rows of cells are partitioned at increments of 7 m near the intersection. Each cell near

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-05.jpg?height=367&width=846&top_left_y=178&top_left_x=1096)
Fig. 6. Discrete traffic state encoding.

the intersection accommodates only one vehicle, accurately reflecting the position and movement information of vehicles. The length of the cell farthest from the intersection is 180 m.
The average speed of vehicles within the cell represents their velocity, which is then normalized by dividing by the road speed limit to ensure a unified numerical range [0, 1]

$$
\begin{aligned}
P_{j} & =\left[p_{1, j}, p_{2, j}, \ldots, p_{i, j}\right]^{T} \\
V_{j} & =\left[v_{1, j}, v_{2, j}, \ldots, v_{i, j}\right]^{T}
\end{aligned}
$$

where $p_{i, j}$ represents the value of the $1 \leq i \leq 10$ cell in $1 \leq j \leq 5$ lane, and $v_{1, j}$ represents the normalized speed value of the corresponding cell

$$
S_{k}=\left[\left[P_{1, k}, P_{2, k}, \ldots, P_{j, k}\right],\left[V_{1, k}, V_{2, k}, \ldots, V_{j, k}\right]\right]
$$

where $P_{j, k}$ is the cell matrix of the $j$ lane in $3 \leq k \leq 4$ entrance, and $V_{j, k}$ is the normalized speed value in the corresponding column of cells. The cell matrix on the pedestrian walkways records the number of pedestrians within each cell

$$
W_{k}=\left[\begin{array}{ccc}
w_{1,1} & \cdots & w_{1, j} \\
\vdots & \ddots & \vdots \\
w_{i, 1,1} & \cdots & w_{i, j}
\end{array}\right]^{k}
$$

where $w_{i, j}$ is the number of pedestrians in the $1 \leq i \leq 10$ cell on $1 \leq j \leq 5$ lane. After grouping the cell matrix of vehicles and pedestrians, state is defined as

$$
S_{t}=\left[\left[S_{1}, S_{2}, \ldots, S_{k}\right],\left[W_{1}, W_{2}, \ldots, W_{k}\right]\right] .
$$

2) Action Definition: We employ the PPRT policy to design traffic signal phases to avoid pedestrian-vehicle conflicts in Fig. 7. Phases 1 and 2 represent the gostraight movements of pedestrians and vehicles in the north-south direction and left-turning and right-turning movements of vehicles, respectively. Similarly, phases 3 and 4 represent the same movement rules for the eastwest direction. Action space is defined as
$$
A=\{\text { phase } 1, \text { phase } 2, \text { phase } 3, \text { phase } 4\} .
$$
The duration of the green signal is set at 15 s to ensure sufficient time for vehicles and pedestrians to pass the intersection.
3) Reward Definition: Given that the action design of PPRT has already avoided the main pedestrian-vehicle

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-06.jpg?height=228&width=831&top_left_y=180&top_left_x=191)
Fig. 7. PPRT action design.

interaction/conflict, it may affect the overall traffic efficiency of the intersection. The primary optimization goal of DRL is to find the optimal signal control strategy with the most minor efficiency loss. We employ the cumulative waiting time within adjacent phases (time steps) as the traffic efficiency evaluation. The reward function for vehicles is defined as

$$
r_{v}^{(t)}=-\left(\mathrm{CVW}^{(t+1)}-\mathrm{CVW}^{(t)}\right)
$$

where $\mathrm{CVW}^{(t+1)}$ and $\mathrm{CVW}^{(t)}$ represents the cumulative vehicle waiting time at the time step $t+1$ and $t$. Similarly, the reward function for pedestrians is defined as

$$
r_{p}^{(t)}=-\left(\mathrm{CPW}^{(t+1)}-\mathrm{CPW}^{(t)}\right)
$$

where $\mathrm{CPW}^{(t+1)}$ and $\mathrm{CPW}^{(t)}$ represents the cumulative pedestrian waiting time at the time step $t+1$ and $t$.
It's worth noting that the units of measurement for vehicle and pedestrian efficiency are equivalent, obviating the necessity for normalization. The pedestrian waiting time is individual, while vehicle waiting time is contingent on passenger load. A balanced reward weighting between pedestrians and vehicles is crucial for stable training [12]

$$
r^{(t)}=w_{v} \cdot r_{v}^{(t)}+w_{p} \cdot r_{p}^{(t)}
$$

where $w_{v}$ and $w_{p}$ is the weight value of vehicle and pedestrian reward functions, respectively.

## D. Pedestrian-CAV Speed Planning Model

Despite the PPRT policy logically avoiding most pedestrianvehicle conflicts at the intersection, potential conflict scenarios still exist. For example, insufficient remaining green signals lead to pedestrian retention at the crosswalk. Here, we construct a pedestrian-CAV speed planning model to couple with signal control, aiming to avoid pedestrian-vehicle conflicts and enhance throughput.

Step 1: Reducing Pedestrian Retention:

$$
T_{i, p}^{(t)}=\frac{d_{i, p}^{(t)}}{v_{i, p}^{(t)}}=\left\{\begin{array}{c}
\frac{-v_{i, p}^{(t)}}{2\left(d_{i, p}^{(t)}-v_{i, p}^{(t)} T_{\text {red }}^{(t)}\right.}, \text { if } T_{\text {green }}^{(t)} \leq T_{i, p}^{(t)} \\
0, \text { if } T_{\text {green }}^{(t)} \geq T_{i, p}^{(t)} \\
\min \left(a_{i, p}^{\text {max }}, \frac{\left(v_{i, p}^{\text {max }}\right)^{2}-\left(v_{i, p}^{(t)}\right)^{2}}{d_{i, p}^{(t)}}\right), \text { if } d_{i, p}^{(t)} \geq \frac{\left(v_{i, p}^{\text {max }}\right)^{2}}{2 a_{i, p}^{\text {max }}}, v_{i, p}^{(t)} \leq v_{i, p}^{\text {max }}
\end{array}\right.
$$

where $0 m / s \leq v_{i, p}^{(t)} \leq 3 m / s$ and $30 m \leq d_{i, p}^{(t)}$ are the current velocity and distance to the opposite side of $i$ pedestrian. $T_{\text {green }}^{(t)}$ is the remaining green timing at time step t. $a_{i, p}^{\text {max }}$ and $v_{i, p}^{\text {max }}$ are the maximum acceleration and speed of $i$ pedestrian.

Based on the remaining green signal time, step 1 calculates whether pedestrians can maintain their current speed to cross the intersection smoothly, accelerate to cross it, or decelerate to avoid crossing. Although intelligent intersections can suggest speed adjustments to pedestrians through signals or signs, controlling all pedestrians is impractical. Hence, we introduce a parameter $(P=0.5)$ [32] indicating that $50 \%$ of pedestrians would follow the suggested acceleration/velocity. Subsequently, CAVs yield priority to retention/jaywalking pedestrians.

Step 2: Controlling CAVs Yield to Pedestrians:

$$
\begin{aligned}
T_{j, p}^{(t)}= & \frac{d_{j, p}^{(t)}}{v_{j, p}^{(t)}} \\
& \sqrt{\frac{2 s_{k, \mathrm{cav}}^{(t)}}{a_{k, \mathrm{cav}}^{(t)}}}-T_{j, p}^{(t)} \geq \mathrm{PET}, \text { if } v_{k, \mathrm{CAV}}^{(t)}=0 \\
T_{k, \mathrm{CAV}}^{(t)}= & \frac{s_{k, \mathrm{CAV}}^{(t)}}{v_{k, \mathrm{CAV}}^{(t)}} \\
a_{k, \mathrm{CAV}}^{(t)}= & \begin{cases}\frac{\left(v_{k, \mathrm{CAV}}^{(T)}\right)^{2}-\left(v_{k, \mathrm{CAV}}^{(t)}\right)^{2}}{2 s_{k, \mathrm{cav}}^{(t)}}, & \text { if } T_{k, \mathrm{CAV}}^{(t)}-T_{j, p}^{(t)} \leq \mathrm{PET} \\
a_{k, \mathrm{CAV}}^{(t)}\end{cases} \\
v_{k, \mathrm{CAV}}^{(T)}= & v_{k, \mathrm{CAV}}^{(t)}+a_{k, \mathrm{CAV}}^{(t)}\left(T_{j, p}^{(t)}+\mathrm{PET}\right)
\end{aligned}
$$

where $0 m \leq d_{j, p}^{(t)} \leq 30 m$ and $0 m / s \leq v_{j, p}^{(t)} \leq 3 m / s$ are the current velocity and distance to the opposite side of $j$ pedestrian at the crosswalk. $s_{k, \text { cav }}^{(t)}, a_{k, \text { cav }}^{(t)}$, and $v_{k, \text { CAV }}^{(t)}$ are the distance to the conflict point, acceleration/deceleration, and current velocity of $k$ vehicle. In (23) and (24), CAVs are requested to decelerate as $a_{k, \text { CAV }}^{(t)}$ to $v_{k, \text { CAV }}^{(T)}$ for $T_{k, \text { CAV }}^{(t)}-T_{j, p}^{(t)} \geq$ PET.

Based on steps 1 and step 2 to avoid pedestrian-vehicle interaction/conflict, the proposed step 3 aims to smooth the mixed-autonomy traffic and minimize traffic delays by adjusting the speeds of CAVs in left-turn and straight-through lanes, adapting to signal phase durations.

Step 3: Minimizing Vehicle Delay:
Several assumptions constrain CAVs. CAVs surrounded by HDVs neither change speed nor change lanes. If HDVs lead the CAVs, they will not change speed. When CAVs act as lead vehicles, HDVs will accelerate together with CAVs, but during deceleration, the deceleration of CAVs would not exceed $1.5 \mathrm{~m} / \mathrm{s}^{2}$. If pedestrians jaywalk, CAVs must yield

$$
\begin{aligned}
\text { Minimize } Z & =\sum_{i \in C A V s} \text { Delay }_{i} \\
\text { Delay }_{i} & =T_{\text {arrival }, i}-T_{\text {expected }, i} \\
T_{\text {arrival }, i} & =\sum_{t=0}^{T} \Delta t \\
T_{\text {expected }, i} & =\frac{x_{\text {goal }}}{v_{\text {expected }}} \\
D_{\text {acc }} & =\frac{\left(v_{\text {max }}\right)^{2}-\left(v_{i}^{t}\right)^{2}}{2 a_{\max }}
\end{aligned}
$$

$$
\begin{aligned}
T_{G}^{i}(t) & =\left\{\begin{array}{c}
\frac{\sqrt{\left(v_{\max }\right)^{2}-\left(v_{i}^{t}\right)^{2}+2 a_{\max } D_{\mathrm{acc}}-v_{i}^{t}}}{a_{\max }}, \text { if } D_{i}^{t} \\
\frac{v_{\max }-v_{i}^{t}+\sqrt{\left(v_{i}^{t}\right)^{2}+2 a_{\max } D_{i}^{t}}}{a_{\max }}, \text { if } D_{i}^{t} \geq \\
a_{\max }, \text { if if } \mathrm{T}_{G}^{i}(t) \leq \mathrm{T}_{p}^{i}(t) \\
\max \left(\frac{-\left(v_{i}^{t}\right)^{2}}{2 D_{i}^{t}},-\operatorname{dec}_{\max }\right), \text { if } \mathrm{T}_{G}^{i}(t)
\end{array}\right. \\
v_{i}^{(t+1)} & =v_{i}^{t}+a_{i}^{t} \Delta t \\
x_{i}^{(t+1)} & =x_{i}^{t}+v_{i}^{t} \Delta t+0.5 a_{i}^{t}(\Delta t)^{2} \\
v_{i}^{t} & \leq v_{\max } \\
-\operatorname{dec}_{\max } & \leq a_{i}^{t} \leq a_{\max } \\
v_{i}^{t} & \leq \sqrt{2 d_{\min } a_{\max }} \\
v_{i}^{t} & \leq v_{H V, \text { lead }}^{t} \\
a_{i}^{t} & \leq 0 \quad \forall j: p_{j}^{t}=1 \\
a_{i}^{t} & \geq-1.5, \text { if } a_{i}^{t} \leq 0 \text { and } v_{i}^{t} \geq v_{H V, \text { follow }}^{t} \\
a_{i, H V}^{t} & \geq a_{i}^{t}, \text { if } d_{\operatorname{gap}}^{t}>d_{\min } \text { and } p_{j}^{t}=0
\end{aligned}
$$

Decision Variables:
$v_{i}^{t}$ : Current velocity of $i$ CAV at time step $t$.
$a_{i}^{t}$ : Acceleration/deceleration of $i$ CAV at time step $t$.
$x_{i}^{t}$ : Position of $i$ CAV at time step
$t p_{j}^{t}$ : presence of $j$ pedestrian at the crosswalk at time step $t$, a binary variable where 0-1 represents absence and presence.

Parameters:
$T_{\text {arrival }, i} / T_{\text {expected }, i}$ : Actual/expected arrival time and of $i$ CAV.
$\Delta t$ : Decision step size.
$x_{\text {goal }}$ : Target position.
$v_{\text {expected }}$ : Expected velocity.
$v_{\text {max }}$ : Maximum velocity for CAVs.
$a_{\text {max }}$ : Maximum acceleration for CAVs.
$\operatorname{dec}_{\text {max }}$ : Maximum deceleration for CAVs.
$D_{i}^{t}$ : Distance of $i$ CAV to the intersection at time step $t$.
$\mathrm{T}_{p}^{i}(t)$ : Duration of the next traffic signal phase for $i$ CAV at time step $t$.
$d_{\text {min }}$ : Minimum gap between vehicles.
$v_{H V, \text { lead }}^{t}$ : Speed of HDVs as the leading vehicle.
$v_{H V, \text { follow }}^{t}$ : Speed of HDVs following a CAV.
$d_{\text {gap }}^{t}$ : Gap between vehicles.

## E. Algorithm Framework and Flow

We design a three-layer convolutional neural network to extract features of the traffic state. The first convolutional layer has a depth of 4, with convolutional kernels of size 64 × 64 and filters of size 8 × 8 (4@64 × 64; 8 × 8). The second layer is $16 @ 32 \times 32 ; 4 \times 4$, and the third layer is $32 @ 16 \times 16 ; 2 \times 2 ~[12]$. The convolutional kernel sizes and filter numbers are determined through empirical tuning, aiming to achieve a balance between feature extraction effectiveness and computational efficiency suitable for real-time control scenarios. The output of the convolutional neural network is fed into a three-layer fully connected neural network, with the first layer containing 128 neurons, the second layer containing 64 neurons, and the third layer split into two parts, each with 16 neurons for calculating the value of the traffic state and the advantage of actions. ReLU is used as the activation

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-07.jpg?height=339&width=846&top_left_y=178&top_left_x=1096)
Fig. 8. TS-PVL algorithm architecture.

function for each neural network layer, Adam is chosen as the optimizer, and mean squared error (MSE) is used as the loss function. The algorithm framework is presented in Fig. 8.

Step 1: To prevent overestimating $Q$-values, the decoupling of action selection from $Q$-value estimation is implemented by establishing both a primary neural network and a target neural network. The structures of these networks are identical. The action-value function is expressed as follows:

$$
Q_{\pi}(s, a)=r+\gamma Q\left[s^{\prime}, Q\left(s^{\prime}, a^{\prime} ; \theta\right) ; \theta^{-}\right]
$$

where $\theta$ and $\theta^{-}$is the parameters of primary and target network.

Step 2: The agent observes the traffic state at the intersection and inputs it into the primary neural network to compute the state value $V_{\pi}(s)$ and action advantage value $A_{\pi}(s, a)$ for each action (traffic signal phase) using (31) and (32)

$$
\begin{aligned}
Q_{\pi}(s, a)= & V_{\pi}(s)+A_{\pi}(s, a) \\
& \left\{\begin{array}{c}
V_{\pi}(s)=E_{a \sim \pi(s)}\left[Q_{\pi}(s, a)\right] \\
E_{a \sim \pi(s)}\left[A_{\pi}(s, a)\right]=0
\end{array}\right.
\end{aligned}
$$

Step 3: The agent chooses the action $s$ with the highest $Q$-value based on the $\varepsilon$-policy in (33)

$$
\varepsilon=\min \left(0.8,1-\frac{e}{E}\right)
$$

where $e$ and $E$ is the current episode and the total episode.
Step 4: The signal controller executes the traffic signal phase $T_{p}$ corresponding to action $a$. The speed planning model computes pedestrian advisory speeds $V_{i, p}$ and CAV's velocities $V_{i, \text { CAV }}$ and accelerations based on the signal phase $T_{p}$ and states of pedestrians/CAVs, influencing the mixed-autonomy traffic flow at the intersection to transition into the next state $s^{\prime}$.

Step 5: The agent stores sample ( $s, a, s^{\prime}, r$ ) in the memory pool $B$, repeating steps 1 to 4 until the number of samples in the memory pool exceeds the threshold $M$. Then, $M$ samples are available for nonuniform sampling used in target network calculations

$$
y^{*}=r+\gamma Q^{T}\left[s^{\prime}, \arg Q^{P}\left(s^{\prime}, a^{\prime} ; \theta\right) ; \theta^{-}\right]
$$

Step 6: To minimize temporal difference error $\delta$, optimizing neural network parameters $\theta$

$$
\begin{aligned}
\delta & =y^{*}-Q_{\pi}(s, a) \\
L_{i}(\theta) & =E_{a \sim \pi_{(s)}}\left(\delta^{2}\right)
\end{aligned}
$$

```
Algorithm 1 TS-PVL Training Pseudocode
Import: Batch size \((B)\), Learning rate \(\left(L_{r}\right)\), Epoch \((E)\),
Greedy parameter \((\varepsilon)\), Discount factor \((\gamma)\), Total episode \(\left(T_{e}\right)\),
Maximum step \(\left(S_{\text {max }}\right)\)
Initialize: \(\theta\) the initial network parameter, \(\theta^{-}\)copy of \(\theta, \mathcal{D}\)
replay buffer, \(N^{-}\)target network update frequency.
Establish the simulation interface (TRACI)
for episode \(=1\) to \(T_{e}\) do
    Initialize: the intersection environment
    Import: the traffic flow data
    for time step \(=1\) to \(S_{\text {max }}\) do
        for \(i\) agent to \(N\) do
            The \(i\) agent acquires the current state \(s_{t}\)
            Calculate optimal \(Q, \varepsilon\)
        Execute action \(a_{t}\), and calculate the optimal speed of
pedestrians and CAVs
            Adjust the traffic signal phase \(T_{p}^{(t)}\) and \(V_{i, p}, V_{i, C A V}\)
            Obtain the \(s_{t+1}\) at next time step \(t+1\)
            Acquire reward function
            Calculate the reward \(r_{t}\)
        end for
        Store ( \(s_{t}, a_{t}, r_{t}, s_{t+1}\) ) in replay buffer \(\mathcal{D}\)
        Calculate \(y_{t}^{*}\)
        Update the parameters of \(\theta\) using \(\left\|y_{t}^{*}-Q(s, a)\right\|^{2}\)
        Update target parameters \(\theta^{-} \leftarrow \theta\) every \(N^{-}\)steps
    end for
end for
```

Step 7: The formula for updating the target network typically employs a soft update method

$$
\theta^{-}=\beta \theta+(1-\beta) \theta^{-}
$$

where $\beta \in[0.001,0.005]$ is the parameter of soft update method. The update frequency is 500 s.

Algorithm 1 presents the detailed logic and process of Steps 1-7 repeated in one episode. To ensure that the TS-PVL model converges to the optimal policy, prioritize training over 100, 200, and 400 episodes, gradually adjusting parameters until the reward results stabilize at a specific value.

## IV. Experiments

A. Intersection Type

We select the isolated intersection scenario of Furong Road (north-south direction) and Youyi Road (east-west direction) in Changsha City, China. The selected intersection in Changsha, a major tourist city with high traffic and pedestrian volumes, features multiple lanes and uncontrolled right-turn movements, leading to frequent pedestrian-vehicle conflicts that align with the core issues addressed in this study. For modeling simplicity, the low-volume service lanes on both sides of Furong Road are omitted. The intersection is bidirectional with 10 lanes, each 500 m long and 3 m wide. This real-world scenario and data validate the feasibility and effectiveness of the proposed TS-PVL method.

To verify the TS-PVL scalability, we simulate and construct a road network of four isolated intersections with six lanes,

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-08.jpg?height=292&width=846&top_left_y=183&top_left_x=1096)
Fig. 9. Intersection type.

each 500 m long and 3 m wide in Fig. 9. The simulation was conducted on a SUMO-Python platform using the SUMO simulator, Anaconda toolkit, and TensorFlow (Keras) with Python 3.8.12, operated on a Windows 10 system with an Nvidia GeForce RTX 3060Ti GPU.
B. Mixed-Autonomy Traffic

The traffic flow data, including vehicles and pedestrians, was collected on April 10th, 2023, from 7:30 AM to 5:30 PM (10 h). This study applies the YOLOv7 algorithm, selected for its superior detection accuracy, speed, and small object recognition capability, to perform category recognition and classification of vehicles and pedestrians on real-time drone video data, and to extract relevant trajectory information. Then, we calculate the location, velocity, acceleration, and traffic light indicators, such as green ratio, queue length, and occupancy rate at intersections. Based on these, the traffic flow parameters in SUMO simulation are calibrated, including vehicle length, car-following model, and maximum speed limitation in Fig. 10. The driving characteristics of CAVs are constructed based on previous research, which changes the proportion of HDVs to simulate the mixed traffic flow of CAVs, HDVs, and pedestrians.

For pedestrian simulation parameters, a minimum gap of $0.5 m$, an initial speed of 1 m/s, a maximum speed of $3 \mathrm{~m} / \mathrm{s}$, a maximum acceleration of $2.5 \mathrm{~m} / \mathrm{s}^{2}$, and a maximum deceleration of $5 \mathrm{~m} / \mathrm{s}^{2}$ are considered. Additionally, $\rho=0.5$ is utilized to signify the potential for rule violations, such as crossing as red signals. Following the generation of traffic flow data, traffic flow rates and average speeds are collected and subjected to fitting analysis alongside video-captured data to validate the precision of simulation parameters. Adjusting the ratio of CAVs to HDVs in mixed-autonomy traffic designs the scenario of diverse market penetration rates (MPRS) for CAVs. Table I, II, and III details the parameter setting of the mixed-autonomy traffic flow and TS-PVL algorithm.
C. Comparison

1) Compared Methods: We compare our TS-PVL system with other representative TSC methods and TS-PVL variants.
1) Fixed Time Control (FTC): FTC refers to the duration of each signal phase is set to a fixed value. We set the duration of each signal phase to 30 s, ensuring sufficient traffic flow time in each direction without exceeding the maximum total duration.

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-09.jpg?height=430&width=842&top_left_y=183&top_left_x=185)
Fig. 10. Simulation process of the mixed-autonomy traffic based on realworld traffic data.

TABLE I
Simulation Parameters of Mixed-Autonomy Traffic
| Simulation parameters and unit | CAVs | HDVs |
| :--- | :--- | :--- |
| Vehicle length $m$ | 4.8 | 4.5 |
| Vehicle width $m$ | 1.8 | 1.8 |
| Car-following model | CACC | Krass |
| Minimum gap $m$ | 1.5 | 2.5 |
| Initial velocity $k m / h$ | 20 | 20 |
| Maximum velocity $k m / h$ | 60 | 60 |
| Maximum acceleration $m / s^{2}$ | 2.5 | 1.0 |
| Maximum deceleration $m / s^{2}$ | 5.0 | 3.5 |
| Sigma $\sigma$ | 0.1 | 0.5 |
| Lane-change model | LC2013 | LC2013 |
| Lc-strategic | 1.6 | 1.0 |
| Lc-cooperative | 1.0 | 1.0 |
| Lc-speed gain | 1.6 | 1.0 |
| Lc-keep right | 1.8 | 1.0 |
| Lc-opposite | 1.0 | 1.0 |
| Lc-look ahead left | 2.5 | 2.0 |
| Lc-speed gain right | 0.1 | 0.1 |
| Lc-assertive | 1.0 | 1.0 |


TABLE II
Experiment Traffic Flow
| Scenario | Duration (minutes) | Vehicle counts | Pedestrian counts | Traffic flow data |
| :--- | :--- | :--- | :--- | :--- |
| Changsha | 600 | 7892 | 9423 | Real-world |
| 2×2 network | 10 | 240 | 300 | Sumo |


2) Webster's Method (WebM): WebM [33] uses the Webster method, which calculates the signal cycle based on historical traffic data at the intersection. It is a fundamental and classic TSC method. This method minimizes travel time by calculating the optimal signal cycle and is widely used in various real-world scenarios. Based on drone traffic data, our experiment sets phases 1 and 3 to 35 s and phases 2 and 4 to 23 s.
3) PPRT: PPRT [2] splits the typical signal phases 1 and 3 to protect pedestrian crossings. During pedestrian crossings, right-turning vehicles are prohibited from passing. The phase duration is consistent with WebM.
4) Actuated Signal Control (ASC): ASC [34] dynamically adjusts the timing of traffic signals by sensing traffic flow data, optimizing traffic flow, and reducing congestion. It typically sets the duration of each phase within a fixed range, adjusting based on traffic flow changes. The duration range for phases 1 and 3 is $15-45$ s, and for phases 2 and 4, it is 20-40 s.

TABLE III
TS-PVL Algorithm Setting
| Parameter | Value |
| :--- | :--- |
| Number of actions $N_{a}$ | 4 |
| Initial weight of pedestrians $w_{p}$ | 1 |
| Initial weight of vehicles $w_{v}$ | 2 |
| Batch size $B$ | 64 |
| Learning rate $L_{r}$ | 0.0005 |
| Epoch $E$ | 200 |
| Starting $\varepsilon$ | 0.8 |
| Ending $\varepsilon$ | 0.01 |
| Minimum memory pool size $M_{\text {min }}$ | 600 |
| Maximum memory pool size $M_{\text {max }}$ | 80000 |
| Discount factor $\gamma$ | 0.99 |
| Length of training step $t_{\text {train }}$ | $1 s$ |
| Parameter of soft update $\beta$ | 0.001 |


5) Self-Organizing Traffic Light (SOTL): SOTL [35] changes phases based on the intersection's queue length and waiting time. In this experiment, if the queue length exceeds 12 vehicles or the waiting time exceeds 100 s, the phase for that direction immediately turns green. If no vehicles pass through the intersection within 5 s, the green phase for that direction ends.
6) Max Pressure (MP): MP [36] is a distributed TSC method that defines the "pressure" at each entrance of the intersection. By changing phase durations, it distributes and controls pressure to maximize traffic flow in the road network.
7) Adaptive TSC (ATSC): ATSC [37] uses a continuous flow data model to monitor and update traffic flow data in real-time. It continuously adjusts split times (green light time for each direction) and cycle times (total signal cycle time) based on rolling updates of traffic data every second, optimizing calculations before the end of each signal cycle to maintain real-time responsiveness to traffic conditions.

Further, we design three TS-PVL for comparison to indicate the role of critical components in our method.

1) TS-PVL Variant 1: Variant 1 and TS-PVL use PPRT for phase design but remove the RL control for traffic signals, retaining the pedestrian-vehicle speed planning model. It functions similarly to the GLOSA system [38], intended to demonstrate the role of RL in signal control.
2) TS-PVL Variant 2: Variant 2 and TS-PVL use PPRT for phase design but remove the pedestrian-vehicle speed planning model. The reward function still considers pedestrian/vehicle waiting time, similar to DRL-based TSC or PressLight [7], [39] for pedestrians/vehicles, intended to demonstrate the role of the speed planning model.
3) TS-PVL Variant 3: Variant 3 and TS-PVL differ only in using traditional phase sequences instead of PPRT for phase design, with other aspects remaining consistent. It also aims to coordinate the control of traffic lights, pedestrians, and CAVs and intends to the functionality of PPRT.
Tables IV and V detail the phase design and differences of TSC methods.

TABLE IV
Phase Designs of TSC Methods
| TSC methods | Signal phase setting |  |  |
| :--- | :--- | :--- | :--- |
| FTC, WebM, ASC, SOTL, MP, ATSC, Variant 3 | ![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-10.jpg?height=142&width=142&top_left_y=314&top_left_x=398) | ![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-10.jpg?height=142&width=143&top_left_y=314&top_left_x=552)![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-10.jpg?height=143&width=142&top_left_y=314&top_left_x=705)![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-10.jpg?height=143&width=143&top_left_y=314&top_left_x=857) |  |
| Normal signal phases |  |  |  |
| PPRT, Variant 1, Variant 2, TS-PVL |  | ![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-10.jpg?height=140&width=138&top_left_y=493&top_left_x=398)![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-10.jpg?height=142&width=143&top_left_y=493&top_left_x=552)![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-10.jpg?height=143&width=138&top_left_y=492&top_left_x=710)![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-10.jpg?height=143&width=143&top_left_y=492&top_left_x=864) <br> PPRT signal phases |  |


TABLE V
Taxonomy Table of TSC Methods
| Method | Phase design | Strategy | Optimization | Collab oration | V2X |
| :--- | :--- | :--- | :--- | :--- | :--- |
| FTC | Normal | Fixed | Delay | X | X |
| WebM | Normal | Webster | Delay | × | X |
| PPRT | PPRT | Webster | Safety | X | X |
| ASC | Normal | Actuated | Delay | X | × |
| SOTL | Normal | Queue-based | Delay | X | X |
| MP | Normal | Distributed | Delay | X | X |
| ATSC | Normal | Adaptive | Delay | × | × |
| TS-PVL | PPRT | DRL-based | Delay+Safety | ✓ | ✓ |
| Variant 1 | PPRT | Webster | Delay+Safety | × | ✓ |
| Variant 2 | PPRT | DRL-based | Delay+Safety | × | ✓ |
| Variant 3 | Normal | DRL-based | Delay | ✓ | ✓ |


2) Evaluation Metrics: We evaluate the traffic optimization effects of various TSC methods in different scenarios using the following metrics.
1) Vehicle Delay (Seconds): The vehicle's delay time refers to the difference between the ideal and actual trip times. Delay time is commonly used in traffic engineering to evaluate traffic flow efficiency.
2) Pedestrian Delay (Seconds): Pedestrian delay time refers to the waiting time a pedestrian takes to start crossing safely after arriving at a crosswalk. Longer delay times may cause pedestrian anxiety, increasing the risk of jaywalking.
3) Total Traffic Delay (Seconds): Pedestrian delays are measured individually, while vehicle delays are based on passenger load [9]. By weighting the delays of pedestrians and vehicles $\left(w_{p}=1\right.$ and $\left.w_{v}=2\right)$, the overall traffic delay is calculated to evaluate the efficiency of the entire intersection traffic system.
4) Stop Frequency: Stop frequency refers to the number of times vehicles stop within a specific road section or period due to traffic signals, congestion, or other reasons. High stop frequencies usually indicate poor traffic flow, which may lead to increased fuel consumption/emissions and a higher risk of vehicle collisions.
5) Pedestrian-Vehicle Conflict: It illustrates the interaction between pedestrians and vehicles in the traffic environment, using PET to calculate and analyze potential conflict points. A high frequency of pedestrian-vehicle conflicts indicates a need for improved road design or traffic control measures.

TABLE VI
Evaluation Results of Different TSC Methods in Different Scenarios of 50\% CAV Penetration
| Method | Vehicle delay (s) | Pedest rian delay (s) | Total delay (s) | Stop | Confli cts | Jaywal king |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Real-world isolated intersection |  |  |  |  |  |
| FTC | 34.52 | 26.41 | 31.48 | 0.82 | 2452 | 1256 |
| WebM | 27.15 | 21.45 | 25.02 | 0.59 | 2177 | 1062 |
| PPRT | 29.26 | 20.06 | 25.82 | 0.61 | 1584 | 587 |
| ASC | 19.56 | 18.27 | 19.08 | 0.47 | 1969 | 881 |
| SOTL | 18.22 | 16.98 | 17.76 | 0.46 | 1835 | 894 |
| MP | 17.02 | 19.86 | 18.08 | 0.47 | 1866 | 1021 |
| ATSC | 16.37 | 15.47 | 16.03 | 0.45 | 1819 | 946 |
| TS-PVL | 14.20 | 7.28 | 11.61 | 0.41 | 897 | 272 |
| Variant 1 | 15.51 | 10.81 | 13.75 | 0.43 | 1119 | 405 |
| Variant 2 | 14.36 | 11.32 | 13.22 | 0.46 | 1201 | 615 |
| Variant 3 | 13.21 | 8.36 | 11.39 | 0.39 | 1490 | 365 |
|  | 2x2 simulated network |  |  |  |  |  |
| FTC | 54.62 | 40.92 | 49.35 | 2.51 | 304 | 160 |
| WebM | 40.90 | 37.47 | 39.58 | 1.67 | 254 | 137 |
| PPRT | 47.96 | 34.10 | 42.63 | 1.82 | 108 | 73 |
| ASC | 30.51 | 31.98 | 31.08 | 1.36 | 218 | 105 |
| SOTL | 28.25 | 29.96 | 28.91 | 1.15 | 198 | 117 |
| MP | 29.33 | 36.04 | 31.91 | 1.23 | 232 | 131 |
| ATSC | 25.11 | 27.29 | 25.95 | 1.21 | 174 | 128 |
| TS-PVL | 22.06 | 10.94 | 17.78 | 1.02 | 46 | 37 |
| Variant 1 | 23.27 | 16.26 | 20.57 | 1.08 | 82 | 63 |
| Variant 2 | 21.64 | 17.93 | 20.21 | 1.19 | 75 | 96 |
| Variant 3 | 19.94 | 12.34 | 17.02 | 0.97 | 142 | 71 |


6) Jaywalking: It indicates the number of times pedestrians violate traffic rules, including jaywalking and retention caused by insufficient crossing time [8]. More jaywalking indicates a lower safety coefficient at the intersection.

\section*{V. Results and Discussion}
A. Performance Analysis
1) Comparison With Representative Methods: TABLE VI shows the improvement of our proposed TS-PVL to representative TSC methods in two configurations under 50\% CAV penetration rates, the same for three variants.
1) Traffic Delays and Smoothness: TS-PVL demonstrates remarkable performance across key traffic efficiency metrics. It achieves the lowest total delay of 11.61 s, significantly reducing delays compared to FTC and WebM. The vehicle delay under TS-PVL is 14.20 s, much lower than FTC's 34.52 s and WebM's 27.15 s. Pedestrian delay is also minimized to 7.28 s with TS-PVL, compared to FTC's 26.41 s and WebM's 21.45 s. Additionally, TS-PVL records the fewest stops at 0.41, showcasing its ability to maintain smooth traffic flow and minimize unnecessary stops. In comparison, PPRT increases vehicle delay to 29.26 s due to phase segmentation, which reduces right-turn vehicle passage time, while pedestrian delay decreases to 20.06 s. This results in a total delay of 25.82 s, slightly higher than WebM. Adaptive methods like ASC and SOTL also show higher delays than TS-PVL, with ASC at 19.08 s and SOTL at 17.76 s. In the 2×2 simulated network, TS-PVL achieves the lowest total delay of 17.78 s and the fewest stops at 1.02. These results underscore TS-PVL's

effectiveness in optimizing intersection efficiency and reducing delays, making it superior to traditional and adaptive TSC methods.
2) Traffic Safety Indicator: As shown in TABLE VI, TS-PVL achieves the lowest conflict count at 897 and jaywalking incidents at 272, indicating a substantial improvement in safety compared to other methods, such as FTC (63\% and 78\% reduction in conflicts and jaywalking incidents) and WebM (59\% and 74\% reduction in conflicts and jaywalking incidents). This highlights TS-PVL's superior capability to create a safer intersection environment. PPRT, although increasing vehicle delay to 29.26 s due to phase segmentation, reduces right-turn vehicle passage time and effectively lowers pedestrian delay to 20.06 s. This results in a total delay of 25.82 s, slightly higher than WebM. However, PPRT significantly reduces conflicts and jaywalking incidents, making the intersection safer. Our TS-PVL combines the safety advantages of PPRT by integrating its phase design with DRL techniques and speed planning model, which balances the tradeoff between vehicle efficiency and pedestrian safety. In the 2x2 simulated network, TS-PVL surpasses other methods, maintaining the lowest conflicts and jaywalking incidents, underscoring its effectiveness in optimizing intersection safety.
2) Comparison With TS-PVL Variants: Compared to TS-PVL, variant 1 and variant 2 show higher delays with vehicle delays of 15.51 and 14.36 s, respectively, and more conflicts at 1119 and 1201, and jaywalking incidents at 405 and 615 due to their lack of integrated control. TS-PVL's coordinated control of traffic lights, pedestrians, and CAVs significantly enhances efficiency and safety. Compared to variant 3, TS-PVL shows a slight 7.5\% increase in vehicle delay with 14.20 s compared to 13.21 s, but a significant 40\% and 25\% reduction in conflicts and jaywalking incidents. This is due to PPRT's phase design, which reduces right-turn phase time for vehicles, thereby lowering pedestrian-vehicle interactions and enhancing safety. In the network scenario, variant 3 achieves the best efficiency optimization, but TS-PVL excels in safety optimization, highlighting the effectiveness of its comprehensive control strategy in balancing safety and efficiency.

## B. Further Analysis

1) Interpreting the Agent: Fig. 11 reveals vehicle and pedestrian pressure distribution differences across directions for the TS-PVL and variant 3. A shorter box length indicates that the traffic pressure distribution is more concentrated, reflecting more stable and consistent traffic flow conditions across different directions. TS-PVL achieves a uniform distribution, balancing traffic flow and green light timing across all directions under uneven traffic flows. It reduces pedestrian pressure, minimizing the likelihood of pedestrian congestion at intersections. The relatively concentrated traffic pressure under TS-PVL suggests that the model achieves stable traffic coordination without abnormal switching behavior. In contrast,

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-11.jpg?height=771&width=795&top_left_y=180&top_left_x=1121)
Fig. 11. Real-time pressure.

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-11.jpg?height=492&width=846&top_left_y=1055&top_left_x=1096)
Fig. 12. TS-PVL training iteration.

variant 3 shows higher pressures in the East-West directions and lower in the North-South, suggesting a strategic preference for green light allocation that favors vehicle throughput, potentially at the expense of pedestrian wait times. The possible reason is variant 3 prioritizes vehicle waiting times over pedestrians in its reward function, thus potentially sacrificing pedestrian convenience for vehicle flow efficiency. Our TS-PVL model employs the same reward function where vehicle priorities are ranked higher than pedestrian needs. However, implementing the PPRT policy in TS-PVL adjusts green phase timings to grant higher priority to pedestrians, effectively balancing the vehicle bias.
2) Robustness to Varying CAV Penetration Rates: TS-PVL shows stable convergence over 400 training rounds across various MPRs of CAVs in mixed traffic flows. The model converges fastest at a 0\% MPR, decreasing convergence speed as MPR increases to 25\% and 50\%. However, at a 100\% MPR, convergence speeds up again since all vehicles are controlled by the speed planning model, simplifying the traffic scenario. As shown in Fig. 12, TS-PVL's convergence performance improves with higher MPRs. While the difference in stability

TABLE VII
Efficiency Performance of TS-PVL Under Different MPRs In Real-World Scenarios
| Penetration rates | Vehicle delay (s) | Pedestrian delay (s) | Total delay (s) | Stop |
| :--- | :--- | :--- | :--- | :--- |
| 0\% | 14.80 | 7.47 | 12.06 | 0.48 |
| 25\% | 14.74 | 7.43 | 12.01 | 0.46 |
| 50\% | 14.20 | 7.28 | 11.61 | 0.41 |
| 100\% | 13.39 | 5.17 | 10.32 | 0.34 |


points between $0 \%, 25 \%$, and $50 \%$ MPRs is minimal, the convergence is optimal at $100 \%$ MPR. This optimal performance occurs as higher MPRs reduce the constraints of the speed planning model, effectively leveraging CAV functionalities.

## C. Effect of CAVs in Mixed-Autonomy Traffic

Analyzing the optimization effects of TS-PVL under varying MPRs of CAVs within a mixed traffic environment indicates its functional advantages and future potential in Table VII. In mixed-autonomy intersections, a subset of pedestrians and CAVs is governed by the pedestrian-CAV speed planning model. The increasing complexity of the traffic scenario constrains the model's benefits.

At 0\% MPR scenario where TS-PVL operates without CAV capabilities, it serves as the baseline, relying solely on traditional DRL-based TSC techniques. This results in longer total delays and higher stop frequencies, as the system cannot utilize the cooperative control benefits of CAV technology. With 25\% MPR, partial integration of CAVs begins to show improvements. These vehicles can communicate with TS-PVL to optimize routes and speeds. Pedestrian-vehicle conflicts decrease by 16.60\% compared to the baseline. At 50\% MPR, there is a significant reduction in total delays and stop frequency as TS-PVL more effectively manages traffic flows using DRL techniques and the pedestrian-CAV speed planning model. The collision-avoidance constraint in the speed planning model becomes more effective with increasing MPRs, leading to fewer pedestrian-vehicle conflicts.

At 100\% MPR, TS-PVL fully realizes its potential, significantly reducing total delays and stop frequency, achieving the smoothest traffic flow and minimal pedestrian-vehicle conflicts. However, this scenario represents an ideal state where all vehicles adaptively respond to real-time traffic conditions. Notably, variations in MPRs do not affect jaywalking rates in Fig. 13, suggesting that such behaviors are more likely tied to pedestrian psychology and behavior. Future studies will further investigate these relationships.

## D. Discussion (When TS-PVL Adapts to Real-World Networks):

In our TS-PVL experiments, a real-world isolated intersection scenario and corresponding traffic data were utilized to validate the proposed method's improvements over existing TSC approaches. In environments with sufficient hardware and software support, TS-PVL has demonstrated the potential to enhance pedestrian safety and overall traffic efficiency at real-world intersections. The method was also

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-12.jpg?height=329&width=849&top_left_y=180&top_left_x=1096)
Fig. 13. Pedestrian-vehicle conflicts of TS-PVL under different MPRs in real-world scenarios. (a) Pedestrian-vehicle conflict. (b) Jaywalking.

tested in a simulated road network environment. However, due to the lack of real-world multi-intersection traffic data, the scalability of TS-PVL in large-scale urban networks remains to be further explored. In the current study, a single-agent framework was employed to control the network's traffic signals, which led to low learning efficiency and increased algorithmic complexity. Expanding TS-PVL to larger networks will require higher computational resources and improvements in model stability. Moreover, factors, such as pedestrian psychology and jaywalking behavior should be incorporated into the cooperative control framework of traffic signals, pedestrians, and CAVs to better reflect real-world conditions. Future work will focus on developing a heterogeneous multiagent RL approach to enhance TS-PVL's scalability and adaptability in complex urban traffic environments. Also, TS-PVL will explicitly consider the impact of V2P communication latency, coverage constraints, and reliability issues to ensure robustness under real-world deployment conditions.

## VI. Conclusion

This article presents a TS-PVL method. In the first stage, TS-PVL designs signal phases using the protected/prohibited right turn (PPRT) policy and then computes optimal traffic signal phases for intersections through DRL techniques. Based on the current optimal signal phases, the second stage develops a pedestrian-vehicle speed planning model that constrains safety and efficiency in traffic conditions, calculating optimal speeds for pedestrians and CAV. TS-PVL achieves cooperative control of traffic lights, pedestrians, and CAVs to enhance intersection safety and efficiency. The mixed-autonomy traffic data of CAVs and HDV is collected and constructed using the Yolov7 algorithm at the intersection of Furong and Youyi Road in Changsha City. Next, we compare TS-PVL with other TSC methods. The results indicate TS-PVL's superiority in reducing total delay, stop frequency, pedestrian-vehicle conflict, and jaywalking, maintaining stable optimization performance regardless of traffic fluctuations. Moreover, TS-PVL's optimization outcomes improve with the increasing MPRs of CAVs. Future work aims to integrate pedestrian psychology and jaywalking behavior into the TS-PVL framework, using heterogeneous multiagent RL to better adapt this method for real-world urban network applicability. It includes systematic comparisons between TS-PVL and typical DRLbased TSC approaches, such as GLOSA, PressLight, DQN, and AC algorithms.

## References

[1] A. Zanella, N. Bui, A. Castellani, L. Vangelista, and M. Zorzi, "Internet of Things for smart cities," IEEE Internet Things J., vol. 1, no. 1, pp. 22-32, Feb. 2014, doi: 10.1109/JIOT.2014.2306328.
[2] Y. Du, S. Yu, X. Zhang, and Y. Bai, "Prohibited-permitted right-turn phasing strategy based on capacity analysis of right-turn movements," Transp. Res. C, Emerg. Technol., vol. 60, pp. 457-479, Nov. 2015, doi: 10.1016/j.trc.2015.09.015.
[3] M. S. Shirazi and B. T. Morris, "Looking at intersections: A survey of intersection monitoring, behavior and safety analysis of recent studies," IEEE Trans. Intell. Transp. Syst., vol. 18, no. 1, pp. 4-24, Jan. 2017, doi: 10.1109/TITS.2016.2568920.
[4] L. Tang et al., "Pedestrian crossing design and analysis for symmetric intersections: Efficiency and safety," Transp. Res. Part A, Policy Pract., vol. 142, pp. 187-206, Dec. 2020, doi: 10.1016/j.tra.2020.10.012.
[5] S. Lu et al., "Integrated sensing and communications: Recent advances and ten open challenges," IEEE Internet Things J., vol. 11, no. 11, pp. 19094-19120, Jun. 2024, doi: 10.1109/JIOT.2024.3361173.
[6] S. Dai et al., "MARP: A cooperative multiagent DRL system for connected autonomous vehicle platooning," IEEE Internet Things J., vol. 11, no. 20, pp. 32454-32463, Oct. 2024, doi: 10.1109/JIOT.2024.3432119.
[7] T. Chu, J. Wang, L, Codeca, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Trans. Intell. Transp. Syst., vol. 21, no. 3, pp. 1086-1095, Mar. 2019, doi: 10.1109/TITS.2019.2901791.
[8] K. Xu, J. Huang, L. Kong, J. Yu, and G. Chen, "PV-TSC: Learning to control traffic signals for pedestrian and vehicle traffic in 6G era," IEEE Trans. Intell. Transp. Syst., vol. 24, no. 7, pp. 7552-7563, Jul. 2023, doi: 10.1109/TITS.2022.3156816.
[9] M. Yazdani, S. Majid, S. A. Bagloee, N. Nassir, J. Price, and H. Parineh, "Intelligent vehicle pedestrian light (IVPL): A deep reinforcement learning approach for traffic signal control," Transp. Res. C, Emerg. Technol., vol. 149, Apr. 2023, Art. no. 103991, doi: 10.1016/j.trc.2022.103991.
[10] W. Li, Y. Zhang, L. Li, Y. Lv, and M. Wang, "A pedestrian trajectory prediction model for right-turn unsignalized intersections based on game theory," IEEE Trans. Intell. Transp. Syst., vol. 25, no. 8, pp. 9643-9658, Aug. 2024, doi: 10.1109/TITS.2024.3398648.
[11] H. Jiang, Z. Yao, Y. Zhang, Y. Jiang, and Z. He, "Pedestrian shuttle service optimization for autonomous intersection management," Transp. Res. C, Emerg. Technol., vol. 163, Jun. 2024, Art. no. 104623, doi: 10.1016/j.trc.2024.104623.
[12] G. Zhang, F. Chang, J. Jin, F. Yang, and H. Huang, "Multi-objective deep reinforcement learning approach for adaptive traffic signal control system with concurrent optimization of safety, efficiency, and decarbonization at intersections," Accid. Anal. Prev., vol. 199, May. 2024, Art. no. 107451, doi: 10.1016/j.aap.2023.107451.
[13] X. Li and Y. Wu, "Real-time estimation of pedestrian volume at buttonactivated midblock crosswalks using traffic controller event-based data," Transp. Res. C, Emerg. Technol., vol. 122, Jan. 2021, Art. no. 102876, doi: 10.1016/j.trc.2020.102876.
[14] E. I. Hamdani, N. Benamar, and M. Younis, "Pedestrian support in intelligent transportation systems: Challenges, solutions and open issues," Transp. Res. C, Emerg. Technol., vol. 121, Dec. 2020, Art. no. 102856, doi: 10.1016/j.trc.2020.102856.
[15] A. M. Cailean, C. Beguni, S. A. Avatamanitei, M. Dimian, and V. Popa, "Design, implementation and experimental investigation of a pedestrian street crossing assistance system based on visible light communications," Sensors., vol. 22, no. 15, p. 5481, Jul. 2022, doi: 10.3390/s22155481.
[16] Y. Zhang, Y. Zhang, and R. Su, "Pedestrian-safety-aware traffic light control strategy for urban traffic congestion alleviation," IEEE Trans. Intell. Transp. Syst., vol. 22, no. 1, pp. 178-193, Jan. 2021. doi: 10.1109/TITS.2019.2955752.
[17] C. Liu, "Research on the game between people and vehicles at intersections equipped with intelligent crossing system," in Proc. Int. Conf. Smart Transport. City Eng., Dec. 2022, pp. 546-551.
[18] S. Dasgupta, M. Rahman, and S. Jon, "Harnessing digital twin technology for adaptive traffic signal control: Improving signalized intersection performance and user satisfaction," IEEE Internet Things J., vol. 11, no. 22, pp. 36596-36618, Nov. 2024, doi: 10.1109/JIOT.2024.3420439.
[19] Z. Mo, W. Li, Y. Fu, K. Ruan, and X. Di, "CVLight: Decentralized learning for adaptive traffic signal control with connected vehicles," Transp. Res. C, Emerg. Technol., vol. 141, Aug. 2022, Art. no. 103728, doi: 10.1016/j.trc.2022.103728.
[20] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light cycle control," IEEE Trans. Veh. Technol., vol. 68, no. 2, pp. 1243-1253, Feb. 2019, doi: 10.1109/TVT.2018.2890726.
[21] A. Haydari and Y. Yilmaz, "Deep reinforcement learning for intelligent transportation systems: A survey," IEEE Trans. Intell. Transp. Syst., vol. 23, no. 1, pp. 11-32, Jan. 2022, doi: 10.1109/TITS.2020.3008612.
[22] F. Mao, Z. Li, and L. Li, "A comparison of deep reinforcement learning models for isolated traffic signal control," IEEE Intell. Transp. Syst. Mag., vol. 15, no. 1, pp. 160-180, Jan./Feb. 2023, doi: 10.1109/MITS.2022.3144797.
[23] H. Kamal, W. Yanez, S. Hassan. and D. Sobhy, "Digital-twin-based deep reinforcement learning approach for adaptive traffic signal control," IEEE Internet Things J., vol. 11, no. 12, pp. 21946-21953, Jun. 2024, doi: 10.1109/JIOT.2024.3377600.
[24] Y. Ren, H. Zhang, X. Cao, C. Yang, J. Zhang, and H. Li, "Promoting or hindering: Stealthy black-box attacks against DRL-based traffic signal control," IEEE Internet Things J., vol. 11, no. 4, pp. 5816-5825, Feb. 2024, doi: 10.1109/JIOT.2023.3308260.
[25] P. Li and X. Zhou, "Recasting and optimizing intersection automation as a connected-and-automated-vehicle (CAV) scheduling problem: A sequential branch-and-bound search approach in phase-time-traffic hypernetwork," Transp. Res. Part B, Methodol., vol. 105, pp. 479-506, Nov. 2017, doi: 10.1016/j.trb.2017.09.020.
[26] C. Yu, Y. Feng, H. X. Liu, W. Ma, and X. Yang, "Integrated optimization of traffic signals and vehicle trajectories at isolated urban intersections," Transp. Res. Part B, Methodol., vol. 122, pp. 89-112, Jun. 2018, doi: 10.1016/j.trb.2018.04.007.
[27] Z. Yao, H. Jiang, Y. Jiang, and B. Ran, "A two-stage optimization method for schedule and trajectory of CAVs at an isolated autonomous intersection," IEEE Trans. Intell. Transp. Syst., vol. 24, no. 3, pp. 3263-3281, Mar. 2023, doi: 10.1109/TITS.2022.3230682.
[28] J. Jin, H. Huang, C. Yuan, Y. Li, G. Zhou, and H. Xue, "Realtime crash risk prediction in freeway tunnels considering features interaction and unobserved heterogeneity: A two-stage deep learning modeling framework," Anal. Methods Accid. Res., vol. 40, Dec. 2023, Art. no. 100306, doi: 10.1016/j.amar.2023.100306.
[29] L. Li, Z. Zhang, Z. Xu, W. Yang, and Q. Lu, "The role of traffic conflicts in roundabout safety evaluation: A review," Accid. Anal. Prev., vol. 196, Mar. 2024, Art. no. 107430, doi: 10.1016/j.aap.2023.107430.
[30] C. Wang, Y. Xie, H. Huang, and P. Liu, "A review of surrogate safety measures and their applications in connected and automated vehicles safety modeling," Accid. Anal. Prev., vol. 157, Jul. 2021, Art. no. 106157, doi: 10.1016/j.aap.2021.106157.
[31] S. Zhang and A. A. Mohamed, "Real-time pedestrian conflict prediction model at the signal cycle level using machine learning models," IEEE Open J. Intell. Transp. Syst., vol. 3, pp. 176-186, 2022.
[32] S. Zhang, A. A. Mohamed, Y. Wu, and Ou Zheng, "Pedestrian crossing intention prediction at red-light using pose estimation," IEEE Trans. Intell. Transp. Syst., vol. 23, no. 3, pp. 2331-2339, May 2021, doi: 10.1109/TITS.2021.3074829.
[33] Y. Zhao, H. Gao, S. Wang, and F. Wang, "A novel approach for traffic signal control: A recommendation perspective," IEEE Intell. Transp. Syst. Mag., vol. 9, no. 3, pp. 127-135, Jul. 2017, doi: 10.1109/MITS.2017.2709779.
[34] Q. He, K. L. Head, and J. Ding, "Multi-modal traffic signal control with priority, signal actuation and coordination," Transp. Res. C, Emerg. Technol., vol. 46, pp. 65-82, Sep. 2014, doi: 10.1016/j.trc.2014.05.001.
[35] S.-B. Cools, C. Gershenson, and B. D'Hooghe, "Self-organizing traffic lights: A realistic simulation," in Advances in Applied Self-Organizing Systems. Cham, Switzerland: Springer, 2008, pp. 41-50.
[36] P. Varaiya, "Max pressure control of a network of signalized intersections," Transp. Res. C, Emerg. Technol., vol. 36, pp. 177-195, Nov. 2013, doi: 10.1016/j.trc.2013.08.014.
[37] K. Pandit, D. Ghosal, H. M. Zhang, and C. N. Chen, "Adaptive traffic signal control with vehicular ad hoc networks," IEEE Trans. Veh. Technol., vol. 62, no. 4, pp. 1459-1471, May 2013, doi: 10.1109/TVT.2013.2241460.
[38] H. Suzuki and Y. Marumo, "A new approach to green light optimal speed advisory (GLOSA) systems for high-density traffic flowe," in Proc. 21st Int. Conf. Intell. Transp. Syst. (ITSC), Nov. 2018, pp. 362-367.
[39] H. Wei et al., "PressLight: Learning max pressure control to coordinate traffic signals in arterial network," in Proc. 25th ACM SIGKDD Int. Conf. Knowl. Disc. Data Min., Jul. 2019, pp. 1290-1298.

![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-14.jpg?height=314&width=254&top_left_y=211&top_left_x=168)

Gongquan Zhang received the B.Eng. degree in transportation engineering from the Hefei University of Technology, Hefei, China, in 2019, and the master's degree in civil engineering from the Southern Methodist University, Dallas, TX, USA, in 2021. He is currently pursuing the Ph.D. degree in traffic and transportation engineering with Central South University, Changsha, China.

He is a joint Ph.D. student with Harvard University, Boston, MA, USA. His current research interests include intelligent transportation systems, reinforcement learning, mixed-autonomy traffic, connected autonomous vehicle, and traffic safety analysis.
![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-14.jpg?height=320&width=256&top_left_y=735&top_left_x=168)

Helai Huang received the Ph.D. degree from the National University of Singapore, Singapore, in 2008.

From 2008 to 2010, he held a Postdoctoral position in transportation engineering with the University of Central Florida, Orlando, FL, USA. He is currently a Professor with the School of Traffic and Transportation Engineering, Central South University, Changsha, China. His research interests include traffic safety planning, spatiotemporal and multilevel modeling, proactive safety control, and intelligent transportation systems.

Prof. Huang is the Editor-in-Chief of Accident Analysis and Prevention.
![](https://cdn.mathpix.com/cropped/c64007b3-ac79-4148-b616-40d4e70db440-14.jpg?height=309&width=251&top_left_y=215&top_left_x=1081)

Fangrong Chang received the Ph.D. degree from the Central South University, Changsha, China, and the City University of Hong Kong, Hong Kong, China, in 2022.

She is currently a Lecturer with the School of Resources and Safety Engineering, Central South University. Her research interests include traffic safety planning, intelligent transportation systems, traffic signal control, and autonomous vehicle testing.


[^0]:    Received 3 December 2024; revised 27 April 2025; accepted 16 May 2025. Date of publication 23 May 2025; date of current version 25 July 2025. This work was supported in part by the National Key Research and Development Program of China under Grant 2023YFB2504704, and in part by the Natural Science Foundation in Hunan Province under Grant S2023JJQNJJ1969. (Corresponding author: Fangrong Chang.)

    Gongquan Zhang is with the School of Traffic and Transportation Engineering, Central South University, Changsha 480009, China, and also with the Harvard Medical School, Harvard University, Boston, MA 02115 USA (e-mail: gzhang15@bwh.harvard.edu).

    Helai Huang is with the School of Traffic and Transportation Engineering, Central South University, Changsha 480009, China (e-mail: huanghelai@csu.edu.cn).

    Fangrong Chang is with the School of Resources and Safety Engineering, Central South University, Changsha 480083, China (e-mail: 222023@ csu.edu.cn).

    Digital Object Identifier 10.1109/JIOT.2025.3573088

