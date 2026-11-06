# Efficiency and Equity are Both Essential: A Generalized Traffic Signal Controller with Deep Reinforcement Learning 

Shengchao Yan, Jingwei Zhang, Daniel Büscher, Wolfram Burgard


#### Abstract

Traffic signal controllers play an essential role in today's traffic system. However, the majority of them currently is not sufficiently flexible or adaptive to generate optimal traffic schedules. In this paper we present an approach to learn policies for signal controllers using deep reinforcement learning aiming for optimized traffic flow. Our method uses a novel formulation of the reward function that simultaneously considers efficiency and equity. We furthermore present a general approach to find the bound for the proposed equity factor and we introduce the adaptive discounting approach that greatly stabilizes learning and helps to maintain a high flexibility of green light duration. The experimental evaluations on both simulated and real-world data demonstrate that our proposed algorithm achieves stateof-the-art performance (previously held by traditional nonlearning methods) on a wide range of traffic situations.


## I. Introduction

Traffic congestion is enormously expensive in terms of fuel and time and many cities all over the world suffer from it [1]. Moreover, the emissions of road transport have been considered as the main cause for air pollution [2], [3]. To alleviate traffic congestion and the associated problems, smarter and cleaner vehicles have been investigated [4], [5]. However, an alternative way to improve the effectivity of road traffic is to optimize the scheduling of traffic lights.

In this paper, we focus on reducing congestion by improving automated traffic light controllers. More specifically, we focus on traffic signal controllers (TSCs) for isolated intersections [6], i.e., signalized intersections whose traffic is unaffected by any other controllers or supervisory devices.

The performance of conventional fixed-time or actuated TSCs is limited by the restricted setup and the relative primitive sensor information available. Recently, adaptive TSCs [7] attracted more attention due to their high degree of flexibility. Advances in perception and vehicle-to-everything (V2X) communication [8] could make such controllers even better by providing additional (real-time) information, such as locations and velocities of the vehicles. With more detailed information available, adaptive TSCs have the potential to provide optimal control according to current traffic situations. One approach to achieve this is to consider traffic signal optimization as a scheduling problem [7], [9], in which a junction is considered as a production line and the input vehicles as different products to be processed. However, this type of methods suffers from the curse of dimensionality which

[^0]limits their applicability to small numbers of vehicles [10]. As a result, these methods in general only satisfy real-time requirements for either oversimplified intersections or under small traffic flow rates.

A recent line of research proposes to design adaptive TSCs based on deep reinforcement learning (DRL). DRL has been shown to reach state-of-the-art performance in various domains [11], [12]. However, we believe that the performance of DRL approaches in the traffic domain can be pushed further, in particular with regards to the following limitations:

- Most previous approaches have focused on improving efficiency, which is calculated according to the throughput of intersections. However, we argue that the equity of the travel time of individual vehicles is also of vital importance. Previous works have been mostly evaluating in scenarios with relatively low traffic flow, in which case the trade-off between efficiency and equity might not have a great influence on the performance of the controller. However, in dense traffic with nearly- or even over-saturated intersections and unbalanced traffic density on incoming lanes, the efficiency-equity tradeoff can be an important factor.
- The flexibility of adaptive TSCs has not been sufficiently explored. Instead, most approaches employ fixed green traffic light duration or fixed traffic light cycles.
- Previously proposed DRL agents are trained and evaluated in relatively simplified traffic scenarios: very few traffic demand episodes with limited variation or evenly distributed flow for each incoming lane [13]. Thus, their experimental results might not be sufficient indicators of their performance in real traffic scenarios.
- Current DRL-based approaches have shown performance improvement mainly against fixed-time or actuated TSCs. They either have not compared with stateof-the-art adaptive TSCs, such as the Max-pressure controller [14], or do not surpass state-of-the-art performance [13], [15].

To overcome these limitations, we present a novel method that introduces the following innovations:

- An equity factor to trade off efficiency (average travel time) against equity (variance of individual travel times) as well as a solution to calculate a rough bound for it.
- An adaptive discounting method to account for the issues brought by transitional phases of traffic signals, which is shown to substantially stabilize learning.
- A learning strategy that surpasses state-of-the-art base-

lines. It is generic with regards to different traffic flow rates, traffic distributions among incoming lanes and intersection topologies.
In line with the aforementioned DRL approaches, we conduct experimental studies in the traffic simulation environment SUMO [16]. We show that our method achieves stateof-the-art performance, which had been held by traditional non-learning methods, on a wide range of traffic flow rates with varying traffic distributions on the incoming lanes.

## II. Related Works

In traditional fixed-time TSC designs [6], the traffic flow rates at intersections are treated as constants, and the greenred phases for each route are scheduled in a cyclic manner. Then the duration for each green phase is optimized using history flow rates. The Uniform TSC with the same fixed duration for all green phases and the Webster's method [17] with pre-timed duration according to latest traffic history are usually used as baselines in TSC works [13]. As the real traffic flow rates generally vary across lanes and across time, the performance of such TSCs could be very restricted.

Actuated TSCs [6] make use of loop detectors, which are electromagnetic sensors mounted within the road pavement. Such sensors can detect the incoming vehicles and estimate their velocity when they pass by, so that actuated TSCs can dynamically react to the vehicles driving into the intersection. Yet, their performance are still restricted due to the limited information provided by the sensor.

Since decades researchers have investigated on developing adaptive TSCs, which can schedule traffic lights acyclic and with flexible green phase duration according to the real-time traffic situation. Some early works like [18], [19] have been largely applied in real traffic designs. Yet it is still believed that the performance of TSC can be further improved. In recent years, analytical [8], [20], heuristic [14], [21] and learning-based [13], [15], [22], [23] approaches have been proposed. Among these, the heuristic Max-pressure method [14] is reported to be holding state-of-the-art performance [13]. DRL-based methods hold great promise with the possibility to learn generalized and flexible controller policies by interacting with traffic simulators, and that they could provide scheduling decisions in real-time, as opposed to some non-learning methods that need optimization iterations before giving out each decision.

A few works have deployed DRL for isolated intersection TSCs [13], [15], [24], [25]. However, none of them were able to surpass state-of-the-art performance achieved by the Maxpressure method. Each of these method proposes its own reward functions for training the agent, but the connection between them has not been clear. In this work we attempt to give such an analysis of those different reward functions that have been proposed (Sec. III-D.2).

While efficiency has been the main objective for most of these works, some previous algorithms actually had considered equity implicitly. They [23], [24], [26] design the reward as a weighted sum of several different quantities about the

![](https://cdn.mathpix.com/cropped/0db52159-719e-49aa-b847-cfa4b0bbbb5d-2.jpg?height=389&width=864&top_left_y=217&top_left_x=1081)
Fig. 1: The intersection and its corresponding action space.

intersection. However, finding the optimal weighting is nontrivial. In this paper we instead propose an equity factor along with a method to calculate its rough bound.

## III. Methods

## A. Background

We consider the task of TSC in standard reinforcement learning settings. At each step, from its state $s \in \mathcal{S}$ the agent selects an action $a \in \mathcal{A}$ according to the policy $\pi(\cdot \mid s)$. It then transits to the next state $s^{\prime} \in \mathcal{S}$ and receives a scalar reward $r \in \mathbb{R}$. The state and action spaces and the reward function in our work are discussed in the next subsections.

For learning the optimal policy that maximizes the discounted (by $\gamma$ ) cumulative expected rewards, we use proximal policy optimization (PPO) [12] as the backbone DRL algorithm. For a policy $\pi_{\theta}$ parameterized by $\theta$, PPO maximizes the following objective:

$$
\begin{aligned}
\mathcal{J}_{\theta}=\mathbb{E}_{t} & {\left[\min \left(\rho_{t}(\theta) A_{t}, \operatorname{clip}\left(\rho_{t}(\theta), 1-\epsilon, 1+\epsilon\right) A_{t}\right)\right.} \\
& \left.+\beta_{\text {entropy }} \cdot H\left(\pi_{\theta}\left(s_{t}\right)\right)\right]
\end{aligned}
$$

where the expectation is taken over samples collected by following $\pi_{\theta_{\text {old }}}$, and $\rho_{t}(\theta)=\pi_{\theta}\left(a_{t} \mid s_{t}\right) / \pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)$ is the importance sampling ratio. $H$ represents the entropy of the current policy, $\beta_{\text {entropy }}$ adjusts the strength of entropy regularization. $A_{t}$ is a truncated version (on trajectory segments of length up to $K$ ) of the generalized advantage estimator [27], which is an exponentially-weighted average (controlled by $\lambda$ ):

$$
A_{t}=\delta_{t}+(\gamma \lambda) \delta_{t+1}+\cdots+(\gamma \lambda)^{K-1-t} \delta_{K-1},
$$

where $\delta_{t}=r_{t}+\gamma V_{\phi_{\text {old }}}\left(s_{t+1}\right)-V_{\phi_{\text {old }}}\left(s_{t}\right)$. The value function $V_{\phi}$, parameterized by $\phi$, is learned by minimizing the following loss (with coefficient $\beta_{\text {value }}$ ):

$$
\mathcal{L}_{\phi}=\beta_{\text {value }} \cdot \mathbb{E}_{t}\left[\left\|V_{\phi}\left(s_{t}\right)-\left(V_{\phi_{\text {old }}}\left(s_{t}\right)+A_{t}\right)\right\|_{2}^{2}\right] .
$$

## B. Action Space

We carry out our method on a four-road intersection where each road contains three incoming lanes (one forward-only, one forward+right-turning, one left-turning, Fig. 1a). We note that our approach can easily generalize to other intersections by adjusting the state and action representations accordingly.

The agent has an action space of size 4: while one of the two sets of facing directions (north and south, east and west)
has only red light, the other set can schedule either of the following two traffic light signal combinations (Fig. 1b):

- Green for the forward-only and forward+right-turning lanes and red for the rest;
- Green for the left-turning lanes and red for the rest.

In order to give the agent more flexibility, we set the duration for each of the 4 actions as 1 second.

We note that choosing one action means scheduling a distinct green phase. During the transition between different green phases, yellow or all-red phases must be scheduled. In our work, a 3s-yellow and 2s-all-red phase is scheduled before activating a new green phase. We denote the constant $\mathrm{T}_{y r}=5 \mathrm{~s}$ as the duration for the yellow-red phase.

Due to this setting, if two different actions (green phases) are scheduled consecutively, the effective duration of the second action is 6s instead of 1s; while if the same action (green phase) is scheduled twice in a row, then the effective duration for the second action is still 1s. During the learning process, the aforementioned two scenarios should not be treated equally. To cope with this we propose the method of adaptive discounting which will be presented when discussing the reward function (Sec. III-D).
C. State Space

At each process step, the state $s_{t}$ the agent receives is comprised of the following components:

- The distance along the lane to the traffic light and the velocity of each vehicle that has not passed the light and is within 150m range (each lane has a maximum capacity of 19 vehicles) to the center of the intersection. A block of 19 × 2 scalars in the state vector is reserved for the vehicles in each incoming lane. The vehicles' states in each block are sorted according to their distance values. The order of lanes in the state vector has to be kept unchanged. All the values are normalized to be within $[-1,1]$. If any lane does not reach its maximum capacity, the corresponding position and velocity values will be set to 1 and -1.
- The action of the last step $a_{t-1}$ (in one hot encoding so a 4-dimensional vector).
- A counter that contains for each action the time in seconds since its last execution. The 4-dimensional vector is normalized by 500s. This component along with the last action $a_{t-1}$ helps to avoid state-aliasing.

D. Reward Function

Several different reward functions have been proposed in previous works to train DRL agents for controlling traffic signals. However, the reasoning behind different designs have not been clearly presented, also the connections between those different choices and the different effects they are causing have not been thoroughly analyzed. We attempt for such an analysis below, which indicates that the vanilla versions of those rewards tend to result in policies that only consider time efficiency (average travel time in an intersection). We then propose solutions that also take equity (variance of individual travel time) into consideration.

1) Definitions: We first give the definitions of several important concepts in traffic intersection systems. We visualize the important ones in Fig. 2.
- Total number of vehicles in the intersection $(N)$ : At $t$, the number of vehicles in the intersection system $N_{t}$ is the total number of vehicles that are within a certain range to the intersection center (e.g. 150m) but have not yet passed through the corresponding traffic lights.
- Throughput $\left(N^{\mathrm{TP}}\right)$ : The number of vehicles that pass through the traffic lights of their corresponding incoming lanes within $(t-1, t]$ is denoted $N_{t}^{\mathrm{TP}}$.
- Travel time $\left(T_{\text {travel }}\right)$ : For a single vehicle, its travel time is counted as the time period starting from when it enters the intersection and ending when it passes through the traffic light. The total travel time of the intersection is the summation of the individual $T_{\text {travel }}$ of each vehicle in the intersection. We note an equivalent way of calculating the total travel time is to count $N_{t}$ at every second and sum it over a given time period.
- Delay time $\left(T_{\text {delay }}\right)$ : Similar to travel time, except that a constant is subtracted from each individual travel time: $T_{\text {delay }}=T_{\text {travel }}-\mathrm{T}_{\text {free }}$, where $\mathrm{T}_{\text {free }}$ is the constant time length for a vehicle to pass through the intersection system with no cars ahead and green lights always on.
- Traffic flow rate $(F)$ : The number of vehicles that pass through an intersection in unit time. A commonly used unit is the number of vehicles per hour v/h.
- Saturation flow rate $\left(\mathrm{F}_{\mathrm{s}}\right)$ : This is a constant representing the traffic flow rate for one lane under the condition that the traffic light stays green during unit time and that the flow of traffic is as dense as it could be [28].
2) Reward Function Categories: Given the above definitions, the majority of the reward functions proposed in the TSC domain can be categorized into the following two types:
- Throughput-based reward functions $\mathcal{R}^{\mathrm{TP}}$ [23]. The vanilla form of this type uses the throughput $N_{t}^{\mathrm{TP}}$ as the reward for step $t$. Learning on this reward function means maximizing the cumulative throughput of the intersection. The change in throughput $N_{t}^{\mathrm{TP}}-N_{t-1}^{\mathrm{TP}}$ has also been used as a reward function [29].
- Travel-time-based reward functions $\mathcal{R}^{\mathrm{TT}}$ [13], [15], [22], [23], [24]. As mentioned before, the total travel time of an intersection for a given period of time $\left[\tau_{\text {start }}, \tau_{\text {end }}\right]$ can be calculated as the summation of $N_{t}$ during that time: $\sum_{\tau_{\text {start }}}^{\tau_{\text {end }}} N_{t}$. The vanilla reward function of this type thus uses $-N_{t}$ as the reward for step $t$. We note that $N_{t}=N_{t-1}-N_{t}^{\mathrm{TP}}+N_{t}^{\mathrm{in}}$ where $N_{t}^{\mathrm{in}}$ denotes the number of new vehicles input into the system from $t-1$ to $t$, which is commonly assumed to be determined solely by the traffic flow distribution thus is out of the control of TSC. Learning on this reward function would result in policies that minimize cumulative travel time. Reward functions utilizing the change of cumulative delay time between actions and the total delay time of the intersection have also been investigated.

The above description indicates that maximizing cumula-

![](https://cdn.mathpix.com/cropped/0db52159-719e-49aa-b847-cfa4b0bbbb5d-4.jpg?height=640&width=1764&top_left_y=221&top_left_x=178)
Fig. 2: Illustration on the proposed adaptive discounting (Sec. III-D.3), as well as several important concepts in the traffic intersection domain (Sec. III-D.1). In the figure we show each released car with a distinguish symbol on top. As for the colors, the cars in yellow are those that have not yet passed through the traffic light, and they would be depicted in purple immediately after they pass through their traffic lights (judged by the head of the car). The cars in yellow are considered in the state representation, while the cars that turned from yellow to purple are calculated into the throughput. The $1^{\text {st }}, 2^{\text {nd }}$ and $4^{\text {th }}$ sub-figures correspond respectively to system elapsed time: $\{10,11,17\} \mathrm{s}$, and to learning process step: $\{t, t+1, t+2\}$. Since the action $a_{t+1}$ chooses to schedule a different green phase than that of $a_{t}$, a 3s-yellow and 2s-red phase will be scheduled before the new green phase. The $3^{\text {rd }}$ sub-figure in red dashed bounding box shows the $1^{\text {st }}$ second in the yellow phase. In previous works, the discounting has been conducted with respect to the process step. While we propose to discount according to system elapsed time which is shown in our experiments to be of vital importance for stable learning.

tive throughput and minimizing total travel time could both result in policies that puts efficiency in the top priority. During research we observed that throughput-based reward generally leads to more stable learning with smaller variance across different runs. Therefore, we focus on throughputbased reward in the following content.
3) Adaptive Discounting: When calculating rewards of either of the two reward categories, the two scenarios discussed in Sec. III-B should not be discounted in the same way. We propose the method of adaptive discounting that properly discount for those scenarios and is shown to be critical for convergence in our experiments.

We illustrate this method under the throughput based reward $R_{t}^{\mathrm{TP}}=N_{t}^{\mathrm{TP}}$ in Fig. 2: At system elapsed time 10s the reinforcement learning process is at step $t$. The action $a_{t}$ is chosen that schedules green lights for the left-turning lanes for the north-south roads. Transitioning from $t$ to $t+1$, the throughput reward obtained is $r_{t+1}=2$. This is a normal RL iteration and no special adjustments need to be done. But at step $t+1$ when the system elapsed time is at 11s, the action $a_{t+1}$ is chosen to schedule green lights for the forward+right turning directions of the north-south roads, which is a different green phase than that of $a_{t}$. This means a 3s-yellow and a 2s-all-red phase will be automatically scheduled before the new green phase. The 5 s intermediate phase and the chosen 1 s green phase are both within step $t+2$ of the learning process. During this step the throughput obtained at elapsed times $\{12,13,14,15,16,17\} \mathrm{s}$ are $\{1,0,0,0,0,2\}$. With no special treatment when calculating the reward for step $t+2$ it would be $r_{t+2}=3$. But this could lead to undesired properties since the agent gets the intermediate phase "for free" for collecting extra rewards whenever it chooses to schedule a different green phase, and that the subsequent states are not sufficiently discounted. Furthermore, given that the throughput of two episodes matches at every system elapsed second, the agent should obtain exactly the same return, even with different traffic light schedules. However, with the transitional phases it is not anymore a one-to-one mapping between the system time and the process step. So when discounting according to process steps, those two episodes of interest could lead to different returns. This issue has been overlooked in the current literature of DRL based TSC designs [13], [22]. Thus we propose the method of adaptive discounting to account for the mismatch between the two timing paradigms, in which we discount the reward according to system elapsed time instead of learning process steps. As a result, the reward for $t+2$ is calculated as:

$$
r_{t+2}=1+\gamma \cdot 0+\gamma^{2} \cdot 0+\gamma^{3} \cdot 0+\gamma^{4} \cdot 0+\gamma^{5} \cdot 2,
$$

and a discount factor of $\gamma^{6}$ instead of $\gamma$ will be used for the subsequent reward or value.
4) The Equity Factor: Having presented the adaptive discounting technique, now we present the equity factor for reward functions for training TSC. The aforementioned two types of reward functions (throughput-based and travel-time based) both treat efficiency, i.e. average travel time of the intersection as the major concern. Equity, the variance of individual travel times, is not explicitly considered. Take
the following scenario as an example: Assuming that the north-south roads are saturated, while the east-west roads have lighter traffic, the policy to maximize the cumulative throughput should always keep the north-south traffic lights green, while keeping the east-west lights red. Consequently, the vehicles on the east-west roads might have to wait for an intolerable long time to pass through the intersection. This is due to that in the vanilla reward definitions (Sec. III-D.2), every vehicle contributes equally to the throughput or to the travel time, regardless of how long it has been waiting.

Following the above analysis, we propose to use the vehicle's travel time together with an equity factor $\eta$ in the reward function. The basic idea is to adapt the contribution of each vehicle to the throughput-based reward according to its travel time in the intersection while passing the traffic light. Instead of just counting value 1 when a vehicle passes through, we consider three ways to incorporate $\eta$ into the reward calculation: linear $\left(\eta \cdot T_{\text {travel }}\right)$, power $\left(T_{\text {travel }}{ }^{\eta}\right)$ and base ( $\eta^{T_{\text {travel }}}$ ). Since simply scaling the rewards does not change the value function landscape, we mainly considered the power and base forms. During research our experiment results show that the power form equity factor leads to convergence to better policies than the base form. Therefore, we focus on the analysis of the $T_{\text {travel }}{ }^{\eta}$ in the following.

To define the proper range of $\eta$, two special scenarios are considered.

- Scenario 1: Only one vehicle is before the traffic light, and its travel time at step $t$ is $\tau$. With the equity factor $\eta$ and the discount factor $\gamma$, the return contributed by this vehicle would be $\tau^{\eta}$ if it passes through the traffic light at $t$, and $\gamma \cdot(\tau+1)^{\eta}$ if one second later. We require $\tau^{\eta}>\gamma \cdot(\tau+1)^{\eta}$ so that releasing this vehicle sooner is more desired. With this we get $\eta<\ln (\gamma) / \ln \frac{\tau}{\tau+1}$,
- Scenario 2: One lane with green light is over-saturated, while a single car is waiting at red light in another lane. In the case where the over-saturated lane always has green light on and the single vehicle is never released, the highest return for any state is:
$$
G^{\mathrm{e}}=\mathrm{T}_{\text {free }} \eta\left(1+\gamma^{\frac{1}{\mathrm{~F}_{\mathrm{s}}}}+\left(\gamma^{\frac{1}{\mathrm{~F}_{\mathrm{s}}}}\right)^{2}+\cdots\right)=\mathrm{T}_{\text {free }} \eta / 1-\gamma^{\frac{1}{\mathrm{~F}_{\mathrm{s}}}}
$$
(denoted as $G^{\mathrm{e}}$ as in this case efficiency is the top priority). If the waiting vehicle is released at step $t$ when its travel time is $\tau$, the upper limit of the return the system can obtain at state $s_{t}$ is:
$$
\begin{aligned}
\sup \left(G^{\mathrm{e}+\mathrm{e}}\right)= & \top_{\text {free }}^{\eta}+\tau^{\eta} \cdot \gamma^{\top_{\mathrm{yr}}}+ \\
& \left(\mathrm{T}_{\text {free }}+2 \cdot \top_{\mathrm{yr}}+1\right)^{\eta} \cdot \gamma^{2 \cdot \mathrm{~T}_{\mathrm{yr}}+1} / 1-\gamma^{\frac{1}{\mathrm{~F}_{s}}}
\end{aligned}
$$
(we use $G^{\mathrm{e}+\mathrm{e}}$ since this strategy cares about efficiency and equity). The three terms in the summation are all calculated out of the best case scenario (the traffic light on the saturated lane turns yellow then red for a total of $\mathrm{T}_{\mathrm{yr}}$ elapsed time, then the light on the single vehicle lane turns green for one second then turns yellow) to get the upper limit: the first term is the reward obtained from the vehicle on the saturated lane that manages to pass through at the beginning of the yellow phase; the second

With these analysis a range of $\eta$ can be found. We note that this is a rough calculation under our system settings as for example the traffic flow in the saturated lane does not recover instantaneously to $\mathrm{F}_{s}$ after the green light switches back. Nevertheless the analysis gives a general solution to calculate a rough bound for $\eta$. The experimental results show that the desirable TSC policies could be learned in this bound.

## IV. Experiments

## A. Experimental Setup

We conduct experiments using the urban traffic simulator SUMO [16] and evaluate the trained agents in both simulated one-hour traffic demand episodes (with the intersection type described above) and a real-world whole-day traffic demand (with a different type of intersection in Freiburg, Germany). Both intersections have a speed limit of $50 \mathrm{~km} / \mathrm{h}$. We compare with the following common baselines in the TSC domain:

- Uniform: This controller circulates ordered green phases in the intersection. Each green phase is scheduled for a same fixed period, the duration of which is a hyperparameter of this algorithm.
- Webster's [17]: Same as the Uniform controller, it schedules traffic phases in a cyclic manner. But each phase duration is adjusted in accordance with the latest traffic flow history. It has three hyperparameters: the length $T_{\text {history }}$ of how long the traffic flow history to take into account for deciding the phase duration for the next $T_{\text {history }}$ period, and the minimum and maximum duration for one complete cycle.
- Max-pressure [14]: Regarding vehicles in lanes as substances in pipes, this algorithm favors control schedules that maximizes the release of pressure between incoming and outgoing lanes. More specifically, with incoming lanes containing all lanes with green traffic light in a certain phase, and outgoing lanes being those lanes where the traffic from the incoming lanes exit the intersection system, this controller tends to minimize the difference in the number of vehicles between the incoming and outgoing lanes. The minimum green phase duration is a hyper-parameter.

We note that previous learning methods were not able to surpass the state-of-the-art performance held by the nonlearning method Max-pressure TSC [13].

Regarding our network architecture for the intersection in Fig. 1a, the input size for both the policy network $\theta$ and the value network $\phi$ is $4+4+2 \cdot 19 \cdot 12=464$. Then $\theta$ consists of fully connected layers of sizes 2048 (ReLU), 1024 (ReLU) and 4 (SoftMax), where 4 is the size of the action space. For $\phi$ the fully connected layers are of sizes 2048 (ReLU), 1024 (ReLU) and 1. We perform a grid search to find the
hyperparameters. We use 2.5e-5 as the learning rate for the Adam optimizer, $1 \mathrm{e}-3$ as the coefficient for weight decay. For PPO, we use 32 actors, 0.2 for the clipping $\epsilon$. In each learning step a total number of around 20 mini-batches of size 1000 is learned for 8 epochs.

## B. Training

Previous methods focused on relatively limited traffic situations, for example a single one-hour demand episode [22] and traffic input less than $3000 \mathrm{v} / \mathrm{h}$ [13], [15]. In this paper we challenge our method to experience a wider range of traffic demand. For the four-way junction we consider, the upper bound of the traffic flow can be calculated as $4 \cdot \mathrm{~F}_{s}$, where $\mathrm{F}_{s}$ is the saturation flow rate for one incoming lane. This maximum flow is reached when all 4 forward-going lanes of either the north-south or the east-west roads have green lights and are in full capacity. However, this extreme scenario rarely happens in real traffic. In our experiments we found that the intersection already starts to saturate with around 3000v/h of total traffic input. In our training we set the range of traffic flow rate to be $\left[F_{\text {min }}, F_{\text {max }}\right]=[0,6000 \mathrm{v} / \mathrm{h}]$ which is much wider than that used in previous works.

With this flow rate range, we sample traffic demand episodes for training. Each episode is 1200s long and defined by these randomly sampled parameters: the total traffic flow at the beginning and end $F_{\text {begin }}$ and $F_{\text {end }}$, and for each incoming lane its traffic flow ratio of the total input at the beginning and end. $F_{\text {begin }}$ is randomly sampled from $\left[F_{\text {min }}, F_{\text {max }}\right]$. Then $F_{\text {end }}$ is sampled uniformly within $\left[\max \left(F_{\text {min }}, F_{\text {begin }}-1500\right), \min \left(F_{\text {max }}, F_{\text {begin }}+1500\right)\right]$. The flow ratios are decided by sampling 12 uniform random numbers then normalized by their sum. The traffic flow during the episode is then linearly interpolated. The sampled episodes with possibly big change of traffic flow and unbalanced distribution should be enough to cover real traffic scenarios.

## C. Evaluation during Training

During training, we conduct evaluation to monitor the learning progress every 20 learning steps, which corresponds to 640 episodes experienced by 32 actors. For each evaluation phase 5 evaluators are deployed, corresponding to traffic flow ranges of [500, 1500], [1 500, 2 500], [2 500, 3500], [3500, 4 500] and [4 500, 5 500] respectively. Each evaluator samples traffic demand for evaluation in the corresponding range similar to how training episodes are sampled except that the flow rates at the beginning and end are independently sampled from the same corresponding range.

An ablation study is conducted to analyze the individual contributions of different components in our proposed algorithm. The plots are shown in Fig. 3, where the following agent configurations are compared: $[\times]+[\eta=0],[\times]+[\eta=$ $0.25],[\operatorname{ad}]+[\eta=0],[\operatorname{ad}]+[\eta=1],[\operatorname{ad}]+[\eta=0.25]$. [ad] means the agent utilizes adaptive discounting while [×] means not; $[\eta=$.$] denotes the value of the equity factor used$ by the agent, where the [ $\eta=0$ ] agents, which use exactly the vanilla throughput-based reward, care only about efficiency while the [ $\eta=1$ ] ones favor equity.

![](https://cdn.mathpix.com/cropped/0db52159-719e-49aa-b847-cfa4b0bbbb5d-6.jpg?height=986&width=838&top_left_y=234&top_left_x=1091)
Fig. 3: Waiting time obtained in evaluation during training for all agent configurations under ablation study. Each plot shows the mean with $\pm \frac{1}{5}$ standard deviation over 3 nontuned random seeds (we show $\frac{1}{5}$ of the standard deviation for clearer visualization). The upper figure shows the logs of the evaluators of traffic flow range [500, 1500], while the lower one shows that of [4 500, 5 500]. The vehicles passed the traffic light are not considered for the waiting time. The waiting time for a vehicle is calculated with $T_{\text {episode }}-T_{\text {in }}$, where $T_{\text {episode }}$ is the episode duration and $T_{\text {in }}$ is the time when it enters the intersection.

Interestingly, from Fig. 3 we can observe that the two agents without the technique of adaptive discounting struggle to learn successful policies in both low and high flow rates. We can also observe the influence of the equity factor $\eta$ : the $[\operatorname{ad}][\eta=0]$ agent who does not care about equity converges to a better policy than the $[\operatorname{ad}][\eta=1]$ agent in lower traffic density, while the latter agent outperforms the former one in denser traffic. This makes sense, since with little traffic input the equity problem is not critical, while with higher traffic flow the intersection could be saturated with continuously growing queues even under optimal policies. The efficiencyfirst policies favor releasing more vehicles in saturated traffic, thus vehicles in other lanes could have long waiting time.

We observe that the $[\mathrm{ad}]+[\eta=0.25]$ configuration obtains the best performance across different traffic flow rates, thus this is used for the agent Ours in the following experiments.

Having compared the plots of travel time (for released vehicles) and waiting time (for not released vehicles), we notice that the average waiting time always decreases during

![](https://cdn.mathpix.com/cropped/0db52159-719e-49aa-b847-cfa4b0bbbb5d-7.jpg?height=520&width=810&top_left_y=232&top_left_x=217)
Fig. 4: Performance comparison of our work with baselines on 150 one-hour simulated demand episodes (30 from each of the 5 ranges). We note that the baselines are optimized for each of the test episodes before they are tested on it.

training when the policy gets better, while the average travel time may vary in different ways. This is because the travel time only considers the released vehicles. Some initial poor policies may choose the same action all the time, which leads to fast throughput for vehicles on the lanes with green light while extremely long waiting time for other vehicles. The waiting time, however, considers only the vehicles not passed the intersection during the episode. As the policy gets better, the number of vehicles staying in the intersection at the end becomes smaller. In order to show the training process clearly, we choose to use the plot of waiting time.

## D. Evaluation on Simulated Traffic Demand

To test the performance of our agent we first evaluate on simulated traffic demand episodes that each lasts one hour. For each of the 5 traffic flow rate ranges as used for the evaluators during training, we randomly sample 30 episodes; this exact set of $5 \cdot 30$ episodes are used to test all compared algorithms. These demand episodes are sampled following the similar procedure to that for evaluation during training.

To ensure a fair comparison, in each demand episode, we use the exactly same vehicles generation time for different methods. Via the sampling process described above, our test set covers a very wide range of traffic scenarios and could in turn provide a more thorough evaluation.

The evaluation results are shown in Fig. 4. We observe that our method reaches state-of-the-art performance on all traffic flow ranges. It is worth noting that for each baseline

TABLE I: Throughput (\%) of considered methods in Fig. 4.
| Traffic Flow Input (v/h) | Throughput (\%) |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | Uniform | Webster's | Max-pressure | Ours |
| 500 ~ 1500 | 97.38 | 97.47 | 97.59 | 97.76 |
| 1500 ~ 2500 | 97.09 | 97.52 | 97.54 | 97.95 |
| 2500 ~ 3500 | 93.77 | 95.34 | 95.91 | 97.76 |
| 3500 ~ 4500 | 87.16 | 86.65 | 88.84 | 92.88 |
| 4500 ~ 5500 | 77.62 | 74.90 | 81.75 | 86.27 |


that we compare with, we find its optimized hyperparameters for each of the 150 test episodes; while our agent is trained only once and a single agent is used to evaluate on all 150 test episodes. This means that the overall performance of our one trained model outperforms that of the 150 individually optimized models. The performance improvement at about 1000v/h and 5000v/h is not very obvious, because in light traffic many vehicles do not have to wait in queue and in over-saturated traffic, where there is a queue in every incoming lane, the best policy is similar to scheduling the green phases cyclically. The capability of our agent to react to real time traffic situation can be fully utilized for the traffic flow ranges in the middle, where the improvement against the Max-pressure controller and the fixed-time controllers could be over 20\% and 40\%. The Webster's method performs worse than the Uniform controller due to the quick change and short duration of the test episodes, which is most of the time not the case in real traffic (Fig. 5).

As mentioned, the travel time only indicates how fast the released vehicles drive through. In order to show that our agent can also benefit more drivers than baselines, we present the testing statistics for throughput in Table I. The percentage values are the ratio of the released vehicles in the total vehicle number generated. With traffic flow lower than about 3000v/h, all TSCs can properly release traffic input. Not 100 percent of the generated vehicles can be released, because the test is stopped directly after one hour. Some vehicles generated at the end do not have enough time to travel through. From about $3000 \mathrm{v} / \mathrm{h}$ the throughput of the baselines start to drop, which means the TSC can not fully release the input traffic flow and traffic jam starts to form, while our agent can avoid traffic jams in much denser traffic. With the increased efficiency, our agent can still guarantee equity, which is shown by the low standard deviation of vehicles travel time and the high throughput. A video of the experimental results can be found at: https: //youtu.be/5-7_XpnCeKg

## E. Evaluation on Real-world Traffic Demand

To further measure the performance of our agent in more realistic traffic scenarios, we conduct additional tests with a whole-day traffic demand of a real-world intersection of Loerracherstrasse and Wiesentalstrasse located in Freiburg, Germany. This intersection has different layout than the one in Fig. 1a. Here each road has one forward+right turning lane with one additional short lane for protected left turn. So the size of the state changes to 224. We regard the short left-turning lane, the forward+right-turning lane and the lane segment before the branching as separated when we construct the state.

Since the size of the input is different from the experiments above, we need to train another agent. As we want to test the generalization capabilities of our method, the training traffic demand is sampled in the same way as before (only the maximum limit of the traffic flow is reduced to $\frac{1}{2}$ to reflect the change in the intersection layout) The trained agent is tested on the real-world traffic demand of February 4, 2020,

![](https://cdn.mathpix.com/cropped/0db52159-719e-49aa-b847-cfa4b0bbbb5d-8.jpg?height=412&width=844&top_left_y=234&top_left_x=193)
Fig. 5: Performance comparison of our work with baseline models on a whole-day real-world traffic demand.

with typical traffic flow peaks at rush hours. The input traffic flow is in the range [0,1740]v/h. We sincerely appreciate the support of city Freiburg (www.freiburg.de/verkehr), which provides us with the traffic flow data measured with inductive-loop detectors.

The results of this real-world experiment is shown in Fig. 5. All the TSCs can properly release all vehicles, because the traffic flow is nearly zero in the night when the demand episode ends. We can observe that our method is again outperforming all baseline methods, even though the baselines are firstly optimized with exactly this wholeday demand and our model is only trained on the simulated episodes with 1200s duration. The substantial improvement of nearly 30\% on average travel time is even greater than the performance gain in the simulated evaluations. This validates that out proposed method has great generalization capabilities and can adapt to a wide range of traffic scenarios.

## V. Conclusion

In this paper we presented a novel approach to learning traffic signal controllers using deep reinforcement learning. Our approach extends existing reward functions by a dedicated equity factor. We furthermore proposed a method that utilizes adaptive discounting to comply with the learning principles of deep reinforcement learning agents and to stabilize training. We validated the effectiveness of our approach using simulated and real-world data. Besides substantially outperforming state-of-the-art methods, our approach is a general method that can be easily adopted to different intersection topologies.

## References

[1] INRIX, "INRIX 2018 Global Traffic Scorecard," https://inrix.com/ scorecard/ 2005, [Online; accessed 16-Jan-2020].
[2] R. A. Silva, Z. Adelman, M. M. Fry, and J. J. West, "The impact of individual anthropogenic emissions sectors on the global burden of human mortality due to ambient air pollution," Environmental health perspectives, vol. 124, no. 11, pp. 1776-1784, 2016.
[3] R. W. Denney Jr, E. Curtis, and P. Olson, "The national traffic signal report card," ITE Journal, vol. 82, no. 6, pp. 22-26, 2012.
[4] H. Lipson and M. Kurman, Driverless: Intelligent Cars and the Road Ahead. The MIT Press, 2017.
[5] C. Menéndez-Romero, F. Winkler, C. Dornhege, and W. Burgard, "Maneuver planning for highly automated vehicles," in Proc. of the IEEE Intelligent Vehicles Symposium (IV), 2017, pp. 1458-1464.
[6] M. Papageorgiou, C. Diakaki, V. Dinopoulou, A. Kotsialos, and Y. Wang, "Review of road traffic control strategies," Proceedings of the IEEE, vol. 91, no. 12, pp. 2043-2067, 2003.
[7] L. Li, D. Wen, and D. Yao, "A survey of traffic control with vehicular communications," IEEE Transactions on Intelligent Transportation Systems, vol. 15, no. 1, pp. 425-432, 2013.
[8] S. I. Guler, M. Menendez, and L. Meier, "Using connected vehicle technology to improve the efficiency of intersections," Transportation Research Part C: Emerging Technologies, vol. 46, pp. 121-131, 2014.
[9] X.-F. Xie, S. F. Smith, L. Lu, and G. J. Barlow, "Schedule-driven intersection control," Transportation Research Part C: Emerging Technologies, vol. 24, pp. 168-189, 2012.
[10] B. Abdulhai and L. Kattan, "Reinforcement learning: Introduction to theory and potential for transport applications," Canadian Journal of Civil Engineering, vol. 30, no. 6, pp. 981-991, 2003.
[11] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski, et al., "Human-level control through deep reinforcement learning," Nature, vol. 518, no. 7540, pp. 529-533, 2015.
[12] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[13] W. Genders and S. Razavi, "An open-source framework for adaptive traffic signal control," arXiv preprint arXiv:1909.00395, 2019.
[14] P. Varaiya, "The max-pressure controller for arbitrary networks of signalized intersections," in Advances in Dynamic Network Modeling in Complex Transportation Systems. Springer, 2013, pp. 27-66.
[15] W. Genders and S. Razavi, "Using a deep reinforcement learning agent for traffic signal control," arXiv preprint arXiv:1611.01142, 2016.
[16] P. A. Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner, and E. Wiessner, "Microscopic traffic simulation using sumo," in Proc. of the IEEE International Conference on Intelligent Transportation Systems (ITSC), 2018, pp. 2575-2582.
[17] F. V. Webster, Traffic signal settings. London : H.M.S.O., 1958.
[18] N. Gartner, "OPAC: A demand-responsive strategy for traffic signal control," Transportation Research Record, vol. 906, pp. 75-81, 1983.
[19] P. R. Lowrie, SCATS, Sydney co-ordinated adaptive traffic system: A traffic responsive method of controlling urban traffic. Roads and Traffic Authority NSW, Darlinghurst, NSW Australia, 1990.
[20] K. Yang, S. I. Guler, and M. Menendez, "Isolated intersection control for various levels of vehicle technology: Conventional, connected, and automated vehicles," Transportation Research Part C: Emerging Technologies, vol. 72, pp. 109-129, 2016.
[21] J. Gregoire, X. Qian, E. Frazzoli, A. De La Fortelle, and T. Wongpiromsarn, "Capacity-aware backpressure traffic signal control," IEEE Transactions on Control of Network Systems, vol. 2, no. 2, pp. 164- 173, 2014.
[22] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Design of reinforcement learning parameters for seamless application of adaptive traffic signal control," Journal of Intelligent Transportation Systems, vol. 18, no. 3, pp. 227-245, 2014.
[23] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proc. of the ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2018, pp. 2496-2505.
[24] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," in NIPS'16 Workshop on Learning, Inference and Control of Multi-Agent Systems, Dec. 2016.
[25] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light cycle control," IEEE Transactions on Vehicular Technology, vol. 68, no. 2, pp. 1243-1253, 2019.
[26] H. Wei, G. Zheng, V. Gayah, and Z. Li, "A survey on traffic signal control methods," arXiv preprint arXiv:1904.08117, 2019.
[27] J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, "High-dimensional continuous control using generalized advantage estimation," in Proc. of the International Conference on Learning Representations (ICLR), 2016.
[28] C. J. Bester and W. L. Meyers, "Saturation flow rates," in Proc. of the South African Transport Conference, 2007, pp. 560-568.
[29] A. Salkham, R. Cunningham, A. Garg, and V. Cahill, "A collaborative reinforcement learning approach to urban traffic control optimization," in Proc. of the IEEE/WIC/ACM International Conference on Web Intelligence and Intelligent Agent Technology, vol. 2, 2008, pp. 560-566.

[^0]:    This project was funded through the Priority Programme "Cooperative Interacting Automobiles" of the German Science Foundation DFG.

    All authors are with the Department of Computer Science, University of Freiburg, Germany. Wolfram Burgard is also with the Toyota Research Institute, Los Altos, USA. \{yan, zhang, buescher, burgard\} @cs.uni-freiburg.de

