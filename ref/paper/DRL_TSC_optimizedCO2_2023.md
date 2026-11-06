# Deep Reinforcement Learning-based Intelligent Traffic Signal Controls with Optimized CO2 emissions 

Pedram Agand ${ }^{1}$, Alexey Iskrov ${ }^{2}$, and Mo Chen ${ }^{1}$


#### Abstract

Nowadays, transportation networks face the challenge of sub-optimal control policies that can have adverse effects on human health, the environment, and contribute to traffic congestion. Increased levels of air pollution and extended commute times caused by traffic bottlenecks make intersection traffic signal controllers a crucial component of modern transportation infrastructure. Despite several adaptive traffic signal controllers in literature, limited research has been conducted on their comparative performance. Furthermore, despite carbon dioxide (CO2) emissions' significance as a global issue, the literature has paid limited attention to this area. In this report, we propose EcoLight, a reward shaping scheme for reinforcement learning algorithms that not only reduces CO2 emissions but also achieves competitive results in metrics such as travel time. We compare the performance of tabular Q-Learning, DQN, SARSA, and A2C algorithms using metrics such as travel time, CO2 emissions, waiting time, and stopped time. Our evaluation considers multiple scenarios that encompass a range of road users (trucks, buses, cars) with varying pollution levels.


## I. Introduction

Responsive traffic lights prevent people from spending unnecessary and significant time and money on roadways. Forbes reports that traffic congestion costs the United States \$124 billion annually, while up to 1\% of the European Union's GDP is lost due to traffic congestion. In major cities like Los Angeles, New York, and San Francisco, residents spend an average of 3-4 days each year stuck in traffic, wasting \$10 billion in fuel and time in 2017 alone [1]. Land traffic emissions are responsible for one-third of pollution-related mortalities in North America, and air pollution results in approximately 3 million deaths globally each year [2]. Clearly, optimizing traffic flow is a critical issue, and improving traffic light control at intersections is a vital sub-problem. Suboptimal traffic control signals result in over 100 hours of additional driving time each year for big-city drivers in the United States. However, studies like [3] demonstrate that improved traffic control signals can significantly reduce delays, with Hangzhou, China's signal

[^0]optimization resulting in an average time savings of 4.6 minutes per vehicle and a 15.3\% reduction in delays.

A number of approaches have been proposed from simple fixed-time cycles to adaptive traffic control systems. Recently, the state-of-the-art results in traffic optimization were achieved by using Reinforcement Learning (RL) algorithms that can adjust according to traffic conditions. In much of past work, reward has been defined as an ad hoc weighted linear combination of numerous traffic measures [4]. In order to take into account more aspects of the traffic conditions, recent RL techniques incorporate sophisticated states such as images from cameras. This added complexity may result in a less efficient learning process without a considerable improvement in performance.

The authors in [5] use automated vehicles (AVs) as an option to reduce the delay, which has CO2 reduction as a byproduct. Another study also shows how AVs can lead to significant progress towards emission reduction [6]. The study carried out by [7] addresses challenges of the generation of CO2 caused by urban transportation. They determined the amount of CO2 generated according to the type of vehicle, traffic flow, traffic light signal schedule, and vehicle velocity. Additionally, they look at the impact of establishing effective traffic flow management in various scenarios, demonstrating that the majority of CO2 was produced during waiting and accelerating phases in front of traffic lights as opposed to running phases through intersections.

To the best of our knowledge, our paper is the first attempt of intelligent traffic control that directly targets CO2 emissions reductions in a complex setting which includes different types of vehicles. To this end, we propose a reward shaping scheme that weighs different classes of road users such as cars, trucks and buses differently. This additional hyper-parameter allows us to adjust to different scenarios and real world objectives. To avoid instability, the weights are initialized according to the emission class of the vehicles.

## II. Related works

A number of approaches have been proposed for constructing traffic light control policies. For instance, a fixed-time cycle-based traffic signal controller chooses the next phase by displaying it in an ordered sequence known as a cycle with each phase has a fixed, potentially unique duration. Researchers have long attempted to build new traffic signal controllers that can adjust to changing traffic conditions, despite the fixed-time controller's widespread use.

## A. Non-Learning Traffic Signal Controllers

Fixed-time control, actuated approaches, and selectionbased adaptive control systems all rely largely on human understanding since they require manually generated traffic signal designs or regulations. A few non-learning approaches are as follows:

1) Uniform (fixed-time): A simple cycle-based, uniform phase length traffic signal controller to which other controllers can be compared as a baseline. The uniform controller's only hyper-parameter is the green duration $g$, which sets the same duration for all green phases; the next phase is determined by a cycle.
2) Websters: Using phase flow data, Webster's method creates a cycle-based, fixed phase length traffic light controllers [8]. The authors propose an adaptive controller that collects data for $W$ seconds before using Webster's technique to determine the cycle and green phase duration for the following $W$ seconds. Webster recommends minimising travel time by concentrating solely on the busiest intersections and assuming a constant traffic arrival rate.
3) Max-pressure: This algorithm treats traffic lanes as if they were material in a pipe, applying control to maximise pressure relief between list of vehicles in incoming $\left(L_{\text {in }}\right)$ and out-going $\left(L_{\text {out }}\right)$ lanes [9]. Max-pressure greedily chooses the green phase $(p=1)$ with maximum pressure as $\max _{p} \sum_{j \in L_{\text {in }}, p_{i}=1} N_{j}-\sum_{j \in L_{\text {out }}, p_{i}=1} N_{j}$ where $N_{j}$ is the number of vehicles in lane $j, p=\left[p_{1}, p_{2}, \cdots, p_{L_{i n}}\right]$, and $p_{i}$ is a binary value that indicates the phase for the $i$-th incoming and out-going lanes.
4) Self Organizing Traffic Lights (SOTL): Instead of optimizing traffic lights for a particular density and configuration of traffic, SOTL propose an adaptive feasible alternative to reflect changes in the traffic conditions [10].

## B. Learning-based Traffic Signal Controllers

To decide on traffic signal strategies, learning-based approaches rely on observed data rather than human knowledge. Tabular Q-Learning (QT) is limited in large state spaces due to the storage requirements of the value table [11]. Authors in [12] use Deep Q-network (DQN) that approximate the Q-function with a neural network. It has two hidden layers with exponential linear unit (ELU) and a linear output layer. The input is the local intersection state at time $t$. Authors in [13] use State-Action-Reward-StateAction (SARSA) as a low-cost real-time RL algorithm to minimize congestion in networks. Authors in [14] use multiagent advantage Actor-Critic (A2C) deep RL algorithm that improves observability and reduces the learning difficulty of each local agent. Several other deep RL algorithms consider the interactions between different intersections, such as MPlight [15], MADQN [16] and others [17].

## III. Method

This section will describe the design process and reward shaping scheme for prioritised traffic light control. We also provide guidelines for choosing the weights used in the reward function. The structure is shown in Fig. 1, where

![](https://cdn.mathpix.com/cropped/243bbae1-edd3-4f43-92f3-f0281363b76e-2.jpg?height=303&width=622&top_left_y=172&top_left_x=1201)
Fig. 1: Ecolight RL structure

the interpreter box abstracts away any perception system that can provide the state of the environment and the reward which is based on the state. The code is available at https: //github.com/pagand/Eco-Light

## A. Agent design

1) State: The proposed state observation ( $S_{t}$ ) includes the most recent phase ( $p$ ), the lane density ( $D$ ), queue length $(Q)$, and the average vehicle type for incoming lanes $(C)$ at a intersection at time $t$. The state space $S_{t} \in\left(\mathbb{R}^{3 L_{\text {in }}} \times \mathbb{B}^{|p|+1}\right)$ is defined as $S_{t}=[p, D, Q, C]$, where $B, \mathbb{R}$ are binary and real numbers. The intersection has three valid flow and corresponding phases, north-to-south (N-S, $p=[1,0,0]$ ), east-to-west (E-W, $p=[0,1,0]$ ), and north-to-east/southto-west (N-E, $p=[0,0,1]$ ). There is another phase ( $p=$ [0, 0, 0]) that encodes the all-red clearance phase. Note that the flow from north to west and south to east are allowed in phase (N-S), and the reverse is allowed in (W-E). The other quantities are computed for each incoming lane as follows:

$$
D_{j}=\frac{N_{j}}{\bar{L} G}, \quad Q_{j}=\frac{N_{H j}}{D_{j}}, \quad C_{j}=\frac{\sum_{i \leq N_{j}} \mathcal{E}_{i j}}{N_{j} \mathcal{E}_{\max }},
$$

where $G$ is the average length of vehicles plus the minimum gap between stationary vehicles. Also, $\bar{L}$ is the average length of the lanes. $\mathcal{E}_{i j}$ and $\mathcal{E}_{\text {max }}$ are the $i$-th vehicle emission class in lane $j$ and also the lanes' maximum emission which is the most inefficient vehicle class that is permitted, respectively. The queue length is defined to be the concatenation of the normalized number of vehicles traveling less than 5 km/h, also known as the halting state $\left(N_{H j}\right)$ for each incoming lane. Furthermore, the average vehicle type is defined based on the vehicles' normal emission class in each incoming lane.
2) Action: The proposed action space for the traffic signal controller determines the next green phase. Given the policy $(\pi)$, the agent selects one action from a discrete set which is one of the many possible green phases. After a green phase has been selected, it is enacted for a duration equal to the minimum green phase $g_{\text {min }}$ and it can remain unchanged up to $g_{\text {max }}$.
3) Reward: We consider three different rewards: queue length $\left(r_{q}=-\left(\sum_{j \in L_{i n}} N_{H j}\right)^{2}\right)$, waiting time $\left(r_{w}=0.01 \sum_{j \in L_{i n}}\left(T_{j, t}-T_{j, t-1}\right)\right)$, and pressure ( $r_{p}=-\left|\sum_{j \in L_{\text {in }}} N_{j}-\sum_{j \in L_{\text {out }}} N_{j}\right|$ ), where $T_{j, t}$ is the overall waiting time of lane $j$ in step $t$. The vehicle is assumed to be waiting if they are in halting mode. The

![](https://cdn.mathpix.com/cropped/243bbae1-edd3-4f43-92f3-f0281363b76e-3.jpg?height=452&width=604&top_left_y=167&top_left_x=312)
Fig. 2: Two way single intersection with through, left, and right option in each lane with different road user: yellow for car, blue for truck, green for bus, red for light truck

behavior of an agent in its surroundings can be depicted as a Markov Decision Process (MDP). The objective of the agent is to choose actions that maximize the "return" $R_{t}=\sum_{t=0}^{T} \gamma^{t} r$ where $r \in\left\{r_{q}, r_{w}, r_{p}\right\}, T$ is the time step at which the simulation terminates and $\gamma \in[0,1)$ is the discount factor that determines the trade-off between the importance of immediate and delayed rewards.
4) $\boldsymbol{R L}$ agent: For the agent, we consider QT, DQN and SARSA as value-based methods and A2C as a policy-based method. A drawback of neural networks that learn the Q-function directly is that they cannot independently estimate the value of a state and action [18], [19]. QT is an off-policy technique that utilizes the greedy approach to learn the Q-value, whereas SARSA is on-policy and learns the Q-value based on the action taken by the current policy. The loss function is:

$$
L_{Q T}=\sum_{\left(s, a, r, s^{\prime}\right) \sim U(B)}\left(\left[r+\gamma \max _{a} Q\left(s^{\prime}, a ; \theta_{i}\right)\right]-Q\left(s, a ; \theta_{t}\right)\right)^{2}
$$

where $B$ is the experience-replay memory buffer from which experiences are uniform randomly sampled and $\theta_{t}, \theta_{i}$ are the target network parameters and frozen parameters for evaluation, respectively. In SARSA algorithm, as target value for state-action pair is dependent on the next action the loss function is defined as:

$$
L_{S}=\sum_{\left(s, a, r, s^{\prime}, a^{\prime}\right) \sim U(B)}\left(\left[r+\gamma Q\left(s^{\prime}, a^{\prime} ; \theta_{i}\right)\right]-Q\left(s, a, \theta_{t}\right)\right)^{2}
$$

A2C algorithm is a temporal difference (TD) variation of the policy gradient method [20], [21]. It consists of two networks: the Actor network, which determines the appropriate action to take, and the Critic network, which evaluates the action's effectiveness and advises the Actor on how to improve. The losses for the Actor and Critic networks can be computed as follows:

$$
\begin{aligned}
& L_{A, \text { actor }}=-\log \pi\left(a_{t} \mid s_{t} ; \theta_{a}\right) \tilde{A}\left(s_{t} ; \theta_{c}\right) \\
& L_{A, \text { critic }}=\tilde{A}\left(s_{t} ; \theta_{c}\right)^{2}
\end{aligned}
$$

where $\tilde{A}\left(s_{t} ; \theta_{c}\right)=r+\gamma V\left(s_{t+1} \mid s_{t}, a_{t} ; \theta_{c}\right)-V\left(s_{t} ; \theta_{c}\right)$ is the approximate advantage function, $V\left(s_{t}\right)=\mathbb{E}\left[R_{t} \mid s_{t}\right]$ is the value function of state $s_{t}$, and $\theta_{c}, \theta_{a}$ are the critic and actor network weights, respectively.

## B. Reward shaping

In the reward shaping, we propose the weighted version of the reward functions. These weights prioritise the vehicles with inefficient emission class, which results in a reduction of total generated carbon dioxide. The following relation, will present the weighted version rewards for queue length $\left(r_{w q}\right)$, waiting time $\left(r_{w w}\right)$, and pressure $\left(r_{w p}\right)$.

$$
\begin{aligned}
& r_{w q}=-\left(\sum_{j \in L_{i n}} N_{w H j}\right)^{2}, \quad N_{w H j}=\sum_{k=1}^{N_{H j}} W_{k} \\
& r_{w w}=0.01 \sum_{j \in L_{i n}}\left(T_{w j, t}-T_{w j, t-1}\right), \quad T_{w j, t}=\sum_{k=1}^{N_{j}} W_{k} \delta_{j k, t} \\
& r_{w p}=-\left|\sum_{j \in L_{i n}} N_{w j}-\sum_{j \in L_{o u t}} N_{w j}\right|, \quad N_{w j}=\sum_{k=1}^{N_{j}} W_{k},
\end{aligned}
$$

where $\delta_{j k, t}$ is the waiting time of the $k$-th vehicle in the lane $j$ at time step $t$. Also $W_{k}$ is a weight specific for vehicle $k$.

## C. Weight selection

We suggest three ways to determine the weights. The first way is to choose a constant value for each type of vehicle. This constant value can be optimized in different settings. The second approach is to choose the weights based on the normalized emissions of each lane, which means that all vehicles in one lane will get an equal and unique weight. This normalized number is calculated as follows:

$$
W_{j}=\frac{\mathcal{E}_{j}-\overline{\mathcal{E}}}{\mathcal{E}_{\max } N_{j}},
$$

where $\mathcal{E}_{j}$ and $\overline{\mathcal{E}}$ are the total and medium CO2 emissions in lane $j$, respectively. The third way is to consider adaptive weights equal to the normalized version of the corresponding vehicle's concurrent emission [22].

## D. Sensitivity analysis

It is critical to know the sensitivity of any given reward's performance relative to changes in hyperparameters. Sensitivity of the weights are defined as follows:

$$
\gamma_{R_{w}}^{w_{i}}:=\frac{\partial \ln \left(R_{w}{ }^{w_{i}}\right)}{\partial w_{i}}=\frac{\partial R_{w}}{\partial w_{i}} \frac{w_{i}}{R_{w}}
$$

Hence, the sensitivity for different rewards in Eq. (5) are:

$$
\begin{aligned}
\gamma_{R_{w q}}^{w_{i}} & =\frac{2 w_{i}^{2}}{\sum_{j \in L_{i n}}\left(N_{w H j}\right)}, \\
\gamma_{R_{w w}}^{w_{i}} & =\frac{w_{i}\left(T_{J i}-T_{J i} \mathcal{I}(i, t-1)\right)}{\sum_{j \in L_{i n}}\left(T_{w j, t}-T_{w j, t-1}\right)}, \\
\gamma_{R_{w p}}^{w_{i}} & =w_{i} /\left|\sum_{j \in L_{i n}} N_{w j}-\sum_{j \in L_{o u t}} N_{w j}\right|
\end{aligned}
$$

where $J$ is the lane that the corresponding vehicle $i$ is in, and $\mathcal{I}(i, t)$ is an indicator, which is zero only if the vehicle $i$ was moving at time $t$.

## IV. Experiments

A. Setup

Software that is used includes SUMO v1.9.2 [23], Pytorch v1.8.1, Stable-Baselines, Stable-Baseline3 (SB3) v1.0, and Python v3.7. We use the Adam optimizer for gradient-based optimization wherever applicable. The scenario in the SUMO environment is shown in Fig. 2. Travel time is computed as:

$$
\mathcal{T}=\frac{\bar{L} \sum_{j \in L_{\text {in }} \cup L_{\text {out }}} N_{j}}{\sum_{j \in L_{\text {in }} \cup L_{\text {out }}}\left(\bar{V}_{j} N_{j}\right)},
$$

where $\bar{V}_{j}$ is the average velocity of vehicles in lane $j$. As mentioned before, we consider an intersection with 4 directions, each with 2 incoming and 2 outgoing lanes, and a length of 150 m . The simulation sample time interval is set to 5 seconds. The total duration of all simulations is 100,000 time steps (approximately 6 days). For green phase, we consider $g_{\text {min }}=10, g_{\text {max }}=50$ time steps. There are three major traffic flows that are injected into the original traffic at time steps 25,000, 50,000, and 75,000 of the simulation.

For the fixed-time method, we consider the fixed green time of north-south and east-west to be equal to 42 steps. For learning hyper-parameters, we use grid-based search. For QT, we consider learning rate of $\alpha=0.1$, discount factor of $\gamma=0.99$, exploration rate of $\epsilon=0.05$, final exploration of $\epsilon_{\text {min }}=0.005$, weight decay of 1, and an epsilon-greedy policy. For the DQN method, we used an MLP for the policy network of Stable-Baseline3 with $\alpha=$ 0.01, target update interval $100, \epsilon=0.05$, and $\epsilon_{\text {min }}=0.01$. For A2C, we use the synchronous deterministic variant of A3C [20] with MLP policy network and Stable-Baselines for implementation. To avoid using a replay buffer, it employs many workers with $\alpha=0.001$ and uses Kronecker-Factored Trust Region (ACKTR) method [24]. ACKTR is a secondorder optimization method that increase sample efficiency and scalability by utilizing trust region for more consistent improvement, and distributed Kronecker factorization for approximation. Finally, for SARSA, we use an online algorithm with Fourier order 7 for linear function approximation and TD- $\lambda$ to compute the return [25] with $\lambda=0.95, \alpha=0.001$, $\gamma=0.95$, and $\epsilon=0.01$.
B. Hyper-parameter tuning and robustness of weights

For hyperparameter tuning, we utilize a grid search approach to compare the $\mathrm{CO}_{2}$ emissions of different reward weights. We implement two scenarios on distinct, single, 2-way intersections and consider the waiting time reward with the SARSA algorithm with a constant weight as our method. As illustrated in Fig. 3, among the considered weights $\left(W_{k} \in\{1,2,3,4,5\}\right)$, the optimal values are $W_{k}^{*}=\left[W_{k}^{H D V *}, W_{k}^{\text {Bus* }}, W_{k}^{L D V *}\right]=[3,2,1.05]$ for heavyduty vehicle (HDV), Bus, and light-duty vehicle (LDV), respectively. This implies that an HDV priority is considered equivalent to three passenger cars in a conflicting flow.

To assess the robustness of weight values, we explore four different cases ( $W_{k} \in\left\{W_{k}^{*}, 1.1 W_{k}^{*}-0.1,0.9 W_{k}^{*}+\right.$ $\left.\left.0.1,1.7 W_{k}^{*}-0.7\right\}\right)$. Fig. 4 compares their effects on the weighted waiting time and pressure rewards applied under different RL agents. In general, the pressure reward approach exhibits superior performance, and adjusting the weights shifts the points above or below the separator. This observation emphasizes the importance of carefully selecting weights to strike a balance between travel time and CO2 emissions. The results from the sensitivity analysis in Eq. (8) are consistent, as waiting time consistently holds a larger value in the numerator compared to the pressure reward, resulting in an overall less robust approach. Additionally, it is evident that the queue length has a quadratic relation to the initial weight, rendering it the least robust approach to weight perturbation.

![](https://cdn.mathpix.com/cropped/243bbae1-edd3-4f43-92f3-f0281363b76e-4.jpg?height=330&width=785&top_left_y=887&top_left_x=1122)
Fig. 3: Tuning reward weights $\left[W_{k}^{H D V}, W_{k}^{\text {Bus }}, W_{k}^{L D V}\right]$ to optimize CO2 emissions of two different scenarios using waiting time reward, and SARSA algorithm

![](https://cdn.mathpix.com/cropped/243bbae1-edd3-4f43-92f3-f0281363b76e-4.jpg?height=525&width=751&top_left_y=1434&top_left_x=1122)
Fig. 4: Comparison between different weighted rewards of waiting time, pressure, and fixed-time in different settings

## C. Comparison

According to Fig. 5, which compares the top-performing approaches, QT is unable to perform well in sophisticated traffic situations because the number of states is not sufficient to fully represent the traffic complexity. SARSA and A2C can outperform DQN in most cases. Using a weighted reward function with a suitable RL approach, such as SARSA, could decrease CO2 emissions by up to 50\%. FT (fixedtime), WT (waiting time), QL (queue length), P-1/2 (Pressure

TABLE I: Comparing extended experiments inspired from Pressure DQN [26] , queue length A2C [27], waiting time DQN [28], queue length SARSA [13], and waiting time SARSA [29]
| metric | ratio | type | fixed-time | Waiting time |  |  | Queue length |  |  | Pressure |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  |  |  | DQN | A2C | SARSA | DQN | A2C | SARSA | DQN | A2C | SARSA |
| Travel time | 0\% | Baseline Ours | 170.73 | 249.54 | 49.32 | 29.75 | 78.09 | 90.06 | 32.51 | 32.12 | 126.13 | 40.18 |
|  |  |  |  | 240.59 | 47.75 | 29.34 | 126.95 | 119.54 | 35.37 | 31.50 | 158.34 | 42.07 |
|  | 10\% | Baseline Ours | 212.58 | 385.87 | 56.10 | 38.57 | 188.63 | 129.36 | 43.02 | 46.52 | 142.15 | 52.70 |
|  |  |  |  | 223.58 | 59.14 | 38.61 | 317.28 | 106.18 | 43.06 | 41.39 | 98.61 | 55.57 |
|  | 40\% | Baseline Ours | 226.34 | 248.39 | 162.40 | 125.67 | 322.46 | 224.11 | 157.38 | 137.10 | 248.43 | 210.06 |
|  |  |  |  | 311.99 | 153.64 | 110.91 | 295.18 | 229.43 | 164.34 | 136.07 | 262.48 | 236.36 |
| CO2 emission | 0\% | Baseline Ours | 102.60 | 134.79 | 38.40 | 23.62 | 55.88 | 64.53 | 26.93 | 24.35 | 77.68 | 33.92 |
|  |  |  |  | 133.93 | 37.17 | 23.14 | 88.67 | 77.49 | 29.77 | 23.58 | 96.98 | 36.65 |
|  | 10\% |  | 106.91 | 165.08 | 21.42 | 14.21 | 79.19 | 45.56 | 18.08 | 17.48 | 53.37 | 22.26 |
|  |  | Baseline Ours |  | 81.99 | 21.98 | 14.16 | 157.90 | 38.63 | 16.53 | 14.72 | 37.97 | 23.21 |
|  | 40\% | Baseline Ours | 149.76 | 152.19 | 113.48 | 84.11 | 167.57 | 145.45 | 111.26 | 93.31 | 135.85 | 128.35 |
|  |  |  |  | 153.25 | 101.29 | 69.98 | 143.61 | 123.43 | 84.96 | 76.43 | 140.19 | 119.79 |
| Waiting time | 0\% | Baseline Ours | 9351 | 22983 | 454.16 | 82.51 | 8930 | 1444 | 188.08 | 457.78 | 1998 | 326.80 |
|  |  |  |  | 43044 | 407.82 | 79.28 | 44981 | 1995 | 199.07 | 274.51 | 3576 | 433.08 |
|  | 10\% | Baseline Ours | 12114 | 134473 | 178.87 | 41.27 | 20294 | 1564 | 118.59 | 329.04 | 2054 | 246.67 |
|  |  |  |  | 7489 | 201.49 | 41.55 | 93558 | 738.65 | 98.15 | 137.74 | 778.38 | 286.28 |
|  | 40\% | Baseline Ours | 15337 | 11525 | 2371 | 1091 | 21178 | 5365 | 7442 | 2417 | 5025 | 15665 |
|  |  |  |  | 22041 | 2117 | 788.06 | 26812 | 4878 | 5138 | 1840 | 6544 | 11109 |
| Stopped time | 0\% | Baseline Ours | 37.40 | 49.15 | 11.58 | 6.24 | 18.94 | 21.24 | 7.43 | 6.89 | 26.13 | 9.98 |
|  |  |  |  | 48.66 | 11.12 | 6.07 | 31.59 | 26.06 | 8.45 | 6.67 | 33.59 | 10.93 |
|  | 10\% | Baseline Ours | 26.22 | 59.18 | 5.47 | 3.18 | 23.20 | 14.02 | 3.99 | 3.78 | 15.58 | 4.96 |
|  |  |  |  | 28.13 | 5.75 | 3.20 | 49.54 | 11.61 | 3.89 | 3.23 | 10.79 | 5.92 |
|  | 40\% | Baseline Ours | 32.70 | 40.37 | 24.24 | 17.55 | 45.43 | 31.62 | 22.08 | 20.25 | 31.95 | 30.16 |
|  |  |  |  | 43.85 | 23.14 | 15.57 | 40.37 | 30.27 | 23.80 | 18.10 | 33.76 | 35.77 |


![](https://cdn.mathpix.com/cropped/243bbae1-edd3-4f43-92f3-f0281363b76e-5.jpg?height=322&width=851&top_left_y=1248&top_left_x=185)
Fig. 5: Comparison for top performance approaches with respect to different traffic criteria

reward using first two approaches of weight selection), and W (weighted versions of the rewards) are compared for deep Q-Learning (DRL) and SARSA approaches.

For quantitative comparison, the average metrics of the last 10,000 steps using different rewards and RL algorithm are presented for unweighted rewards (baseline) and weighted rewards (ours) in Table I. We spawned a flow of different road users, with a ratio of 0 (only normal vehicles), 10\%, and 40\% (for every 100 vehicles, 40 are normal and the rest are HDV/Bus/LDV) in simulations to see effectiveness of each approach in different scenarios. Since some vehicles are less efficient in terms of fuel consumption, they should be granted a higher priority compared to normal vehicles. When comparing travel time vs. CO2 emissions for a higher ratio, only DQN with waiting time reward had the best performance among all. However, for lower ratios, DQN with pressure reward could also be among the top results. Additionally, the difference between weighted and unweighted rewards becomes noticeable for larger ratios. For the waiting time comparison, regardless of the ratio, the waiting time approach with the SARSA algorithm provides the best performance.

## V. Discussion

For further elaboration, the profiles of the weighted waiting time with SARSA for different metrics are shown in Fig. 6. There are three peak traffic injection at time 2500, 5000, and 7500 which explains the spikes in the results. Note that these plots include the training phase, as we wanted to show how quickly the agent is able to converge. As we can see, after almost 80,000 steps, despite changes in the traffic flow, the profiles of all traffic elements have negligible fluctuations. This shows that the policy network with weighted reward functions was able to function responsively and efficiently. It should be noted that the performance of these results in implementation is limited by the accuracy of the vehicle class detector. Therefore, integrating the results with a computer vision system is suggested to implement this approach in real-world applications. While in our approach we advocate prioritizing inefficient vehicles, it is essential to clarify that this should not be perceived as an incentive. Instead, certain penalties must be enforced by the city to discourage inefficient vehicle usage. The flow of neighboring intersections is neglected in the decision-making of EcoLight. As a future direction, implementing a network approach for this local approach can benefit from unique properties such as green waves or avoiding spikes during engine starting for HDVs.

![](https://cdn.mathpix.com/cropped/243bbae1-edd3-4f43-92f3-f0281363b76e-6.jpg?height=587&width=844&top_left_y=174&top_left_x=187)
Fig. 6: Travel time, CO2 emission, waiting time and reward for weighted waiting time, SARSA algorithm for ten runs.

## VI. Conclusion

We have proposed a reward shaping scheme using weighted versions of pressure, waiting time, and queue length to address the problem of minimizing CO2 emissions at signalized intersections. To prioritize vehicles with inefficient fuel consumption or those given priority by city officials, we have considered different vehicle types at the intersection. Our approach involves introducing new weighted reward functions that reduce travel time, waiting time, and stopped time while minimizing emissions. Through robustness and sensitivity analysis, we have determined suboptimal hyperparameters and acknowledged the trade-off between CO2 emissions and overall travel time.

## References

[1] G. Cookson, "Inrix global traffic scorecard," Tech.Rep., 2018.
[2] W. H. Organization et al., "Ambient air pollution: A global assessment of exposure and burden of disease," 2016.
[3] Y. Tang, Y. Xiong, W. Yu, C. Tian, and Z. Bao, "Research on the development of intelligent transportation based on smart city," in 2018 3rd international conference on control, automation and artificial intelligence (CAAI 2018). Atlantis Press, 2018, pp. 92-95.
[4] P. Agand, M. Chen, and H. D. Taghirad, "Online probabilistic model identification using adaptive recursive mcmc," in 2023 International Joint Conference on Neural Networks (IJCNN). IEEE, 2023, pp. 1-6.
[5] Y. Bichiou and H. A. Rakha, "Developing an optimal intersection control system for automated connected vehicles," IEEE Transactions on Intelligent Transportation Systems, vol. 20, no. 5, pp. 1908-1916, 2018.
[6] O. Pribyl, R. Blokpoel, and M. Matowicki, "Addressing eu climate targets: Reducing co2 emissions using cooperative and automated vehicles," Transportation Research Part D: Transport and Environment, vol. 86, p. 102437, 2020.
[7] B. Jereb, O. Stopka, and T. Skrúcanỳ, "Methodology for estimating the effect of traffic flow management on fuel consumption and co2 production: a case study of celje, slovenia," Energies, vol. 14, no. 6, p. 1673, 2021.
[8] J. Ho and S. Ermon, "Generative adversarial imitation learning," Advances in neural information processing systems, vol. 29, pp. 4565-4573, 2016.
[9] P. Varaiya, "The max-pressure controller for arbitrary networks of signalized intersections," in Advances in Dynamic Network Modeling in Complex Transportation Systems. Springer, 2013, pp. 27-66.
[10] S. Goel, S. F. Bush, and C. Gershenson, "Self-organization in traffic lights: Evolution of signal control with advances in sensors and communications," arXiv preprint arXiv:1708.07188, 2017.
[11] S. El-Tantawy and B. Abdulhai, "Towards multi-agent reinforcement learning for integrated network of optimal traffic controllers (marlinotc)," Transportation Letters, vol. 2, no. 2, pp. 89-110, 2010.
[12] Y. Zhao, H. Gao, S. Wang, and F.-Y. Wang, "A novel approach for traffic signal control: A recommendation perspective," IEEE Intelligent Transportation Systems Magazine, vol. 9, no. 3, pp. 127-135, 2017.
[13] A. Kekuda, R. Anirudh, and M. Krishnan, "Reinforcement learning based intelligent traffic signal control using n-step sarsa," in 2021 International Conference on Artificial Intelligence and Smart Systems (ICAIS). IEEE, 2021, pp. 379-384.
[14] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 3, pp. 1086-1095, 2019.
[15] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, no. 04, 2020, pp. 3414-3421.
[16] F. Rasheed, K.-L. A. Yau, R. M. Noor, and Y.-W. Chong, "Deep reinforcement learning for addressing disruptions in traffic light control," CMC-Computers Materials \& Continua, vol. 71, no. 2, pp. 2225-2247, 2022.
[17] S. M. A. Shabestary and B. Abdulhai, "Adaptive traffic signal control with deep reinforcement learning and high dimensional sensory inputs: Case study and comprehensive sensitivity analyses," IEEE Transactions on Intelligent Transportation Systems, 2022.
[18] T. Hammond, D. J. Schaap, M. Sabatelli, and M. A. Wiering, "Forest fire control with learning from demonstration and reinforcement learning," in 2020 International Joint Conference on Neural Networks (IJCNN). IEEE, 2020, pp. 1-8.
[19] P. Agand, A. Kennedy, T. Harris, C. Bae, M. Chen, and E. J. Park, "Fuel consumption prediction for a passenger ferry using machine learning and in-service data: A comparative study," Ocean Engineering, vol. 284, p. 115271, 2023.
[20] V. Mnih, A. P. Badia, M. Mirza, A. Graves, T. Lillicrap, T. Harley, D. Silver, and K. Kavukcuoglu, "Asynchronous methods for deep reinforcement learning," in International conference on machine learning. PMLR, 2016, pp. 1928-1937.
[21] P. Agand, M. Taherahmadi, A. Lim, and M. Chen, "Human navigational intent inference with probabilistic and optimal approaches," in 2022 International Conference on Robotics and Automation (ICRA). IEEE, 2022, pp. 8562-8568.
[22] P. Agand and M. A. Shoorehdeli, "Adaptive model learning of neural networks with uub stability for robot dynamic estimation," in 2019 International Joint Conference on Neural Networks (IJCNN). IEEE, 2019, pp. 1-6.
[23] D. Krajzewicz, J. Erdmann, M. Behrisch, and L. Bieker, "Recent development and applications of sumo-simulation of urban mobility," International journal on advances in systems and measurements, vol. 5, no. 3\&4, 2012.
[24] Y. Wu, E. Mansimov, R. B. Grosse, S. Liao, and J. Ba, "Scalable trust-region method for deep reinforcement learning using kroneckerfactored approximation," Advances in neural information processing systems, vol. 30, 2017.
[25] H. Van Seijen, A. R. Mahmood, P. M. Pilarski, M. C. Machado, and R. S. Sutton, "True online temporal-difference learning," The Journal of Machine Learning Research, vol. 17, no. 1, pp. 5057-5096, 2016.
[26] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 1290-1298.
[27] H. Chaudhuri, V. Masti, V. Veerendranath, and S. Natarajan, "A comparative study of algorithms for intelligent traffic signal control," in Machine Learning and Autonomous Systems: Proceedings of ICMLAS 2021. Springer, 2022, pp. 271-287.
[28] L. N. Alegre, A. L. Bazzan, and B. C. da Silva, "Quantifying the impact of non-stationarity in reinforcement learning-based traffic signal control," PeerJ Computer Science, vol. 7, p. e575, 2021.
[29] L. N. Alegre, "SUMO-RL," https://github.com/LucasAlegre/sumo-rl 2019.

[^0]:    This work received support from Breeze Traffic Inc. and the Mitacs Accelerate Program. We thank Alexander Kurtynin at Breeze Traffic Inc. for insightful discussions.

    Disclaimer: This work has been accepted for publication in the International Conference on Intelligent Robots and Systems (IROS). © 2023 IEEE. Personal use of this material is permitted. Permission from IEEE must be obtained for all other uses, in any current or future media, including reprinting/republishing this material for advertising or promotional purposes, creating new collective works, for resale or redistribution to servers or lists, or reuse of any copyrighted component of this work in other works.
    ${ }^{1}$ P. Agand and M. Chen are with Simon Fraser University, Burnaby, Canada \{pagand, mochen\}@sfu.ca
    ${ }^{2}$ A. Iskrov is with Breeze Traffic Inc., Vancouver, BC, Canada alexey@breezetraffic.com

