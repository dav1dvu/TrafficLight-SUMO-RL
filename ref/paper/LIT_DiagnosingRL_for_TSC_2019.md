# Diagnosing Reinforcement Learning for Traffic Signal Control 

Guanjie Zheng ${ }^{\dagger}$, Xinshi Zang ${ }^{\S}$, Nan Xu ${ }^{\ddagger}$, Hua Wei ${ }^{\dagger}$<br>Zhengyao Yu ${ }^{\dagger}$, Vikash Gayah ${ }^{\dagger}$, Kai Xu ${ }^{\top}$, Zhenhui Li ${ }^{\dagger}$<br>${ }^{\dagger}$ Pennsylvania State University, ${ }^{\S}$ ‡ Shanghai Jiao Tong Univerisity, ${ }^{\top}$ Shanghai Tianrang Intelligent Technology Co., Ltd<br>${ }^{\dagger}$ \{gjz5038, hzw77, zuy107, vvg104, zul17\}@psu.edu,<br>${ }^{\text {§ }}$ zang-xs@foxmail.com, ${ }^{\ddagger}$ xunannancy@sjtu.edu.cn, ${ }^{\top}$ kai.xu@tianrang-inc.com


#### Abstract

With the increasing availability of traffic data and advance of deep reinforcement learning techniques, there is an emerging trend of employing reinforcement learning (RL) for traffic signal control. A key question for applying RL to traffic signal control is how to define the reward and state. The ultimate objective in traffic signal control is to minimize the travel time, which is difficult to reach directly. Hence, existing studies often define reward as an ad-hoc weighted linear combination of several traffic measures. However, there is no guarantee that the travel time will be optimized with the reward. In addition, recent RL approaches use more complicated state (e.g., image) in order to describe the full traffic situation. However, none of the existing studies has discussed whether such a complex state representation is necessary. This extra complexity may lead to significantly slower learning process but may not necessarily bring significant performance gain.

In this paper, we propose to re-examine the RL approaches through the lens of classic transportation theory. We ask the following questions: (1) How should we design the reward so that one can guarantee to minimize the travel time? (2) How to design a state representation which is concise yet sufficient to obtain the optimal solution? Our proposed method LIT is theoretically supported by the classic traffic signal control methods in transportation field. LIT has a very simple state and reward design, thus can serve as a building block for future RL approaches to traffic signal control. Extensive experiments on both synthetic and real datasets show that our method significantly outperforms the state-of-the-art traffic signal control methods.


## KEYWORDS

Reinforcement learning, Transportation theory, Traffic signal control

## 1 INTRODUCTION

Nowadays, the widely-used traffic signal control systems (e.g., SCATS [24, 25] and SCOOT [18, 19]) are still based on manually designed traffic signal plans. At the same time, increasing amount of traffic data have been collected from various sources such as GPSequipped vehicles, navigational systems, and traffic surveillance cameras. How to utilize the rich traffic data to better optimize our traffic signal control system has drawn increasing attention [36].

The ultimate objective in most urban transportation systems is to minimize travel time for all the vehicles. With respect to traffic

![](https://cdn.mathpix.com/cropped/ebf087a8-9b05-422a-bd14-a7dd23ce75ee-01.jpg?height=322&width=846&top_left_y=743&top_left_x=1083)
Figure 1: Performance with different rewards and states.

signal control, traditional transportation research typically formulates signal timing as an optimization problem. A key weakness of this approach is that unrealistic assumptions (e.g., uniform arrival rate of traffic or unlimited lane capacity) need to be made in order to make the optimization problem tractable [30].

On the other hand, with the recent advance of reinforcement learning (RL) techniques, researchers have started to tackle traffic signal control problem through trial-and-error search [34, 38]. Compared with traditional transportation methods, RL technique avoids making strong assumption about the traffic and learns directly from the feedback by trying different strategies.

A key research question for applying RL to traffic signal control is how to define the state and reward. For the reward, although the ultimate objective is to minimize the travel time of all vehicles, travel time is influenced not only by the traffic lights, but also by other factors like to the free flow speed of a vehicle, thus cannot serve as an effective reward in RL. Therefore, existing studies [34, 38, 39] typically define reward as a weighted linear combination of several other traffic measures such as queue length, waiting time, number of switches in traffic signal, and total delay. However, there are two concerning issues with these ad-hoc designs. First, there is no guarantee that maximizing the proposed reward is equivalent to optimizing travel time since they are not directly connected in transportation theory. Second, tuning the weights for each reward function component is rather tricky and minor differences in the weight setting could lead to dramatically different results. This is illustrated in Figure 1(a): although waiting time and queue length are both correlated with travel time, different weighted combinations of them yield very different results. Unfortunately, there is no principled way to select those weights.

In view of this difficulty, in this paper we turn to classic transportation theory to guide us to define the reward. In transportation field, the most classic traffic signal control is based on Webster's
delay formula [30, 37]. Webster [37] proposes to optimize travel time under the assumption of uniform traffic arrival rate and to focus only on the most critical intersection volumes (i.e., those that have the highest volume to capacity ratio). Interestingly, critical volume equals to queue length for one time snapshot. Inspired by this connection, we define reward simply as the queue length and we prove that optimizing queue length is the same as optimizing travel time. Experiments demonstrate that this simple reward design consistently outperforms the other complex, ad-hoc reward designs.

Furthermore, for the state, we observe that there is a trend of using more complicated states in RL-based traffic signal control algorithms in the hope to gain a more comprehensive description of the traffic situation. Specifically, recent studies propose to use images [34, 38] to represent the state, which results in a state representation with thousands or more dimensions. Learning with such a high dimension for state often requires a huge number of training samples, meaning that it takes a long time to train the RL agent. And more importantly, longer learning schedule does not necessarily lead to any significant performance gain. As shown in Figure 1(b), adding image into state (V+M) actually leads to worse performance than simply using the number of vehicles (V) as the state, as the system may have a harder time extracting useful information from the state representation in the former case. For this reason, we ask in this paper: is there a minimal set of features which are sufficient for the RL algorithm to find the optimal policy for traffic signal control? We show that, if the reward is defined as the queue length, we only need one traffic feature (i.e., the number of vehicles) and the current traffic signal phase to fully describe the system.

To validate our findings, we conduct comprehensive experiments using both synthetic and real datasets. We show that our simplified setting achieves surprisingly good performance and converges faster than state-of-the-art RL methods. We further investigate why RL can perform better than traditional transportation methods by examine three important traits of RL. We believe this study can serve as an important building block for future work in RL for traffic signal control.

In summary, the contributions of this paper are:

- We propose a simple state and reward design for RL-based traffic signal control. Our reward is simply the queue length, and our state representation only contains two components: number of vehicles on each approaching lane, and the current signal phase. This simplified setting achieves surprisingly good performance on both synthetic data and real data.
- We draw a connection between our proposed RL method and the classic method in transportation field. We prove that our proposed RL method can achieve the same result as optimal signal timings obtained using classical traffic flow models under steady traffic.
- We systematically study the key factors that contribute to the success of RL. Extensive experiments are conducted to show that, under the complex scenarios of real traffic data, our RL method achieves better result than classic transportation methods.

## 2 RELATED WORK

Classic transportation approaches. Many traffic signal control approaches have been proposed in the transportation research field. The most common method examines traffic patterns during different time periods of day and creates fixed-time plans correspondingly [30]. However, such simple signal setting cannot adapt to the dynamic traffic volume effectively. Therefore, there have been lots of attempts in transportation engineering to set signal policies according to the traffic dynamics. These methods can be categorized into two groups: actuated methods and adaptive methods.

Actuated methods [11, 28] set the signal according to the vehicle distribution on the road. One typical way is to use thresholds to decide whether the signal should change (e.g., if the queue length on the red signal direction is larger than certain threshold and the queue length on the green signal direction is smaller than another threshold, the signal will change). Obviously the optimal threshold for different traffic volumes is very different, and has to be tuned manually, which is hard to implement in practice. Therefore, these methods are primarily used to accommodate minor fluctuations under relatively steady traffic patterns.

Adaptive methods aim at optimizing metrics such as travel time, degree of saturation, and number of stops under the assumption of certain traffic conditions [5, 15, 31, 41]. For instance, the widelydeployed signal control systems nowadays, such as SCATS [2, 24, 25] and SCOOT [2, 18, 19], choose from manually designed signal plans (signal cycle length, phase split and phase offset) in order to optimize the degree of saturation or congestion. They usually assume the traffic will not change dramatically in the next few signal cycles. Another popular theory to minimize the travel time is proposed by Webster [30, 37]. This theory proposes to calculate the minimal cycle length that can satisfy the need of the traffic, and set the phase time proportional to the traffic volume associated with each signal phase.

RL approaches. Recently, reinforcement learning algorithms [10, 20, 26, 40] have shown superior performance in traffic signal control. Typically, these algorithms take the current traffic condition on the road as state, and learn a policy to operate the signals by interacting with the environment. These studies vary in four aspects: RL algorithm, state design, reward design, and application scenario.

(1) In terms of RL algorithm, existing methods use tabular Q-learning [1, 9], deep Q-learning [22, 38], policy gradient methods [29], or actor-critic based methods [6].
(2) Different kinds of state features have been used, e.g., queue length [21, 38], average delay [13, 35], and image features [12, 23, 35].
(3) Different choices of reward includ average delay [3, 35], average travel time [23], and queue length [21, 38].
(4) Different application scenarios are covered in previous studies, including single intersection control [38], and multi-intersection control [4, 8, 10].

To date, these methods mainly focus on designing complex state or reward representations to improve the empirical performance, without any theoretical support. But complex designs typically
require a large quantity of training samples and longer training process, which could lead to potential traffic jam, and large uncertainty in the learned model.

In this paper, we will illustrate how a simpler design of state and reward function could actually help RL algorithms find better policies, by connecting our design with existing transportation theory.
Interpretable RL. Recently, there are studies on interpreting the "black box" RL models. Most of them use self-interpretable models when learning the policies, i.e., to mimic the trained model using interpretable models [16, 17]. This line of work serves a different goal from our work. Rather than providing a general interpretation of RL model, we aim to draw a connection with classic transportation theory and to examine the key factors which lead to the superior performance of RL.

## 3 PROBLEM DEFINITION

### 3.1 Preliminary

In this paper, we investigate the traffic signal control systems. The following definitions in a four-way intersection will be used throughout this paper.

- Entering direction: The entering directions can be categorized as West, East, North and South ('W', 'E', 'N', 'S' for short).
- Signal Phase: A signal light mediating the traffic includes three types: Left, Through, and Right ('L', 'T', and 'R' for short). A complete signal phase is composed of two green signal lights and other red lights. The signal phase is represented as the format of $A_{1} B_{1}-A_{2} B_{2}$, where $A_{i}$ denotes one entering direction, and $B_{i}$ is one type of signal light. For instance, WT-ET means green lights on west and east through traffic and red lights on others.

### 3.2 RL Environment

The RL environment describes the current situation in an intersection, e.g., current signal phase and positions of vehicles. A RL agent will observe the environment and represent it as a numerical state representation $s_{t}$, at each timestamp $t$.

A pre-defined signal phase order is given as $\left(p^{0}, p^{1}, p^{2}, \ldots, p^{K-1}\right)$. Each timestamp, the agent will make a decision on whether to change the signal to next phase ( $a_{t}=1$ ) or keep the current signal $\left(a_{t}=0\right)$. Note that a pre-defined phase order is the common practice in transportation engineering [30, 33], as it aligns with drivers' expectation and can avoid safety issues.

The action $a_{t}$ will be executed at the intersection and the intersection will come to a new state $s_{t+1}$. Further, a reward $r$ is obtained from the environment, which can be described by a function $R\left(s_{t}, a_{t}\right)$ of state $s_{t}$ and action $a_{t}$. Then, the traffic signal control can be formulated as the classic RL problem:

Problem 1. Given the state observations set $\mathcal{S}$, action set $\mathcal{A}$, the reward function $R(s, a)$. The problem is to learn a policy $\pi(a \mid s)$, which determines the best action a given the state $s$, so that the following expected discounted return is maximized.

$$
G_{t}=R_{t+1}+\gamma R_{t+2}+\gamma^{2} R_{t+3}+\ldots=\sum_{b=0}^{\infty} \gamma^{b} R_{t+b+1} .
$$

Specifically, the state, action and reward are defined as below.

- State: The state includes the number of vehicles $v_{j, t}$ on each lane $j$ and the current signal phase $p_{t}$.
- Action: When signal changes, $a_{t}=1$, otherwise $a_{t}=0$.
- Reward: The reward is defined as the summation of queue length over all lanes:

$$
R_{t}=-\sum_{j=1}^{M} q_{t, j} .
$$

Table 1 summarizes the key notation used throughout this paper.

Table 1: Notation
| Notation | Meaning |
| :--- | :--- |
| $s$ | State |
| $a$ | Action |
| $R$ | Reward |
| $q_{j}$ | Queue length on the lane $j$ |
| $v_{j}$ | Number of vehicles on the lane $j$ |
| $p$ | Signal phase |
| $K$ | Number of signal phase |
| $M$ | Number of lanes |
| $N$ | Number of vehicles in system |


### 3.3 Objective

We set the goals of this paper as follows:

- Find an RL algorithm which to solve the above problem.
- Connect the RL algorithm with classic transportation theory, and prove the optimality of the RL algorithm with our concise state and reward definition.
- Analyze the traits that make RL outperform other methods.

## 4 METHOD

Solving traffic signal control problem via RL has attracted lots of attention in recent years [38, 39]. Among these studies, much efforts have been made to the design of reward function and state representation, without understanding why RL performs well in practice. As a consequence, some rewards and states may be redundant and have no contribution to performance improvement. In this section, we first propose a simple but effective design of RL agent to tackle the traffic signal control problem. Then, we illustrate why this simple reward and state design may enable RL to reach the optimal solution. Finally, we describe three traits that make RL outperform the other methods.

### 4.1 Sketch of Our RL Method

We name our method as Light-IntellighT (LIT), which adopts the design of state and reward in Section 3.2. We employ the Deep Q-Network proposed by [38] to seek the action that achieves the maximum long-term reward defined by Bellman Equation [32]:

$$
Q\left(s_{t}, a_{t}\right)=R\left(s_{t}, a_{t}\right)+\gamma \max Q\left(s_{t+1}, a_{t+1}\right) .
$$

As illustrated in Figure 2, all features, i.e., the vehicle number $v_{j}$ and phase indicator $p$ are concatenated first to generate the feature embedding via the fully-connected layers. $K$ distinct paths are

![](https://cdn.mathpix.com/cropped/ebf087a8-9b05-422a-bd14-a7dd23ce75ee-04.jpg?height=434&width=1669&top_left_y=286&top_left_x=226)
Figure 2: Overview of our traffic signal control system.

enabled towards the final reward estimation by the phase selector structure. This structure has been proven to be effective [38] in enabling different state-action-reward mapping function learning under different phases.

### 4.2 Classic Transportation Theory

Before looking into RL-based traffic signal control algorithms, we first discuss how to solve this problem from the transportation research perspective. Typically transportation approaches aim to minimize the total travel time under a certain traffic condition. The problem can be mathematically expressed as:

$$
\begin{array}{cl}
\operatorname{minimize} & \sum_{j=1}^{M} T_{j} \\
\text { subject to } & g^{\min }<=g_{k}<=g^{\max } \\
& \frac{g_{j}}{C}>=\frac{f_{i n, j}}{u_{\text {sat }, j}} j=1,2,3, \ldots, M .
\end{array}
$$

Here, $T_{j}$ is the total travel time for vehicles approaching from lane $j$, $g_{k}$ is the green time allocated to phase $k[\mathrm{sec}], g_{j}$ is the green time allocated to lane $j[\mathrm{sec}], C$ is the cycle length at the intersection, $f_{i n, j}$ is car arrival flow in lane $j$ [vehicles/hour], and $u_{s a t, j}$ is the saturation flow in lane $j$ [vehicles/hour].

Note that vehicles from an approaching lane $j$ can be served by multiple phases, and a phase $k$ can serve multiple lanes, so one should not confuse $g_{j}$ with $g_{k}$. The first constraint set lower and upper bounds for each green phase and the second constraint ensures that each lane gets appropriate green phase length. Assuming uniform vehicle arrivals and no left-over queues for all lanes at the intersection, the Webster' delay formula [37] can be used. The total travel time at an intersection can be estimated as total free-flow travel time (a constant for a lane based on the intersection geometry and free-flow travel speed) plus total delay, which is expressed as:

$$
d_{j}=\sum_{j=1}^{M} \frac{f_{i n, j}}{1-f_{i n, j} / u_{s a t, j}} \times \lambda_{j}
$$

where $d_{j}$ is the total delay for lane $j$ and $\lambda_{j}$ is the time interval between the green phases that serve lane $j$ in two consecutive cycles.

There exists a closed-form solution for the optimal signal cycle length in this case, which is expressed as follows :

$$
C_{d e s}=\frac{K \times t_{L}}{1-V_{c} / \frac{3600}{h}},
$$

where $K$ is the number of phases; $t_{L}$ is the total loss time per phase; $h$ is the saturation headway [seconds/vehicle], defined as the smallest time interval between successive vehicles passing a point; $V_{c}$ is the sum of critical lane volumes from the most constraining movement served by each signal phase.

The solution is commonly used in practice to calculate the desired cycle length at intersections, and then the time allocated to each phase is split according to the critical traffic volume in each lane group. However, these calculations are commonly based on several sets of typical traffic demands (e.g., AM peak, mid-day PM peak, etc.), and therefore can not adapt to dynamic traffic well. Even if the traffic demands are sampled frequently, the usage of a fixed equation may not fit all intersections appropriately.

### 4.3 Connecting RL with Transportation Theory

In this section, we aim to build connections between our RL algorithm and transportation methods by illustrating that, in a simplified transportation system, (1) using queue length as reward function in RL is equivalent to optimizing travel time as in the transportation methods, and (2) the number of vehicles on the lane $j, v_{j}$, and phase $p$ fully describe the system dynamics.
4.3.1 Queue length is equivalent to travel time. To understand our reward function, suppose there is an intersection with $M$ lanes in total considering all entering directions. We consider a set of vehicles with size $N$. Suppose the first vehicle arrives at the intersection at time $t=0$, and the last vehicle passes the intersection at $\tau$. In the following, we only focus on the vehicles in this set when calculating the queue length and travel time. But note that our calculation is general and applies to arbitrary number of vehicles.

First, by setting $\gamma=1$ and restricting our attention in the time interval $[0, \tau]$, we can rewrite our RL objective Eq. (1) as follows:

$$
\underset{\pi}{\operatorname{maximize}} \quad \sum_{t=1}^{\tau} R_{t}(s, a) .
$$

Now, by substituting the queue length as the reward, and dividing the objective by a constant $\tau$, we reach the following formulation:

$$
\underset{\pi}{\operatorname{minimize}} \quad \frac{1}{\tau} \sum_{t=1}^{\tau} \sum_{j=1}^{M} q_{t, j} \doteq \bar{q},
$$

where $\bar{q}$ is the average queue length of all the lanes during the time interval $[0, \tau]$.

Next, let us define a waiting event as the event that a vehicle waits at the intersection for a unit time. Then, the value of $e_{t, i}$ for vehicle $i$ at timestamp $t$ is defined as (5).

$$
e_{t, i}= \begin{cases}0 & \text { vehicle } i \text { is not waiting at timestamp } t \\ 1 & \text { vehicle } i \text { is waiting at timestamp } t\end{cases}
$$

Note that, when vehicle $i$ is not waiting, there could be three different cases:

- Vehicle $i$ is moving on the approaching lane.
- Vehicle $i$ has not arrived on the approaching lane.
- Vehicle $i$ has left the approaching lane.

Next, it is easy to see that, the number of waiting events generated at time $t, e_{t}$, can be computed as the sum of queue length of all lanes at this timestamp:

$$
e_{t}=\sum_{j=1}^{M} q_{t, j} .
$$

Then, the total waiting events generated by all the $N$ vehicles during the interval $[0, \tau]$ can be expressed as

$$
W=\sum_{t=1}^{\tau} e_{t}=\sum_{t=1}^{\tau} \sum_{j=1}^{M} q_{t, j}=\tau \times \bar{q} .
$$

In the meantime, the delay that vehicle $i$ experiences during its trip across the intersection, which represents the additional travel time over the time the vehicle needs to physically move through the intersection (i.e., if it is the only vehicle in the system and there is no traffic signal), can be calculated as

$$
D_{i}=\sum_{t=1}^{\tau} e_{t, i} .
$$

Then, it is evident that the average travel time of the vehicles can be calculated as follows:

$$
\bar{T}=\frac{1}{N} \sum_{i=1}^{N}\left(D_{i}+l / \mu\right)=\frac{1}{N} \sum_{i=1}^{N}\left(\sum_{t=1}^{\tau} e_{t, i}+l / \mu\right)=\frac{W}{N}+l / \mu,
$$

where $l$ is the length of the road, and $\mu$ is the free flow speed of a vehicle. Finally, substituting (7) into (9), we have

$$
\bar{T}=\frac{\tau \times \bar{q}}{N}+l / \mu .
$$

From Eq.(10), we can see that $\bar{T}$ is proportional to the average queue length $\bar{q}$ during the time interval $[0, \tau]$. In other words, by minimizing the average queue length, the RL agent is also minimizing the average travel time of the vehicles! Therefore, in this paper, we use queue length as the reward function. We will further show the effectiveness of our reward function in the experiments.
4.3.2 Number of vehicles on the lane $j\left(v_{j}\right)$ and the phase $p$ fully describe the system dynamics. To further understand why we use $v_{j}$ and $p$ as the only state features in the Deep Q-Network, we now show that the dynamics of the system can be fully determined by these two variables, when the traffic arrive at the intersection uniformly.

Specifically, let $p^{k}$ represents the $k$ th phase in the pre-defined phase sequence $\left(p^{0}, p^{1}, p^{2}, \ldots, p^{K-1}\right)$. Then, given the current phase at time $t, p_{t}=p^{k}$, the system transition function of the lane is:

$$
v_{t+1, j}=v_{t, j}+f_{i n, j}-f_{o u t, j} \times c_{t, j},
$$

where

$$
c_{t, j}= \begin{cases}0 & \text { lane } j \text { is on red light at timestamp } t \\ 1 & \text { lane } j \text { is on green light at timestamp } t\end{cases}
$$

and

$$
p_{t+1}= \begin{cases}p^{k} & a_{t}=0 \\ p^{(k+1) \bmod K} & a_{t}=1\end{cases}
$$

where mod stands for the modulo operation.
Note that while we assume $f_{i n, j}$ and $f_{o u t, j}$ are constant, they may not be known to the agent. However, $f_{i n, j}$ can be easily estimated by the agent from $v_{j}$ at any timestamp when the red light is on: $f_{i n, j}=v_{t+1, j}-v_{t, j}, \forall t: c_{t, j}=0 ;$ and $f_{o u t, j}$ can then be estimated when the green light is on: $f_{\text {out }, j}=v_{t, j}-v_{t+1, j}+f_{\text {in, } j}, \forall t$ : $c_{t, j}=1$. Therefore, in theory, using $v_{j}$ and $p$ as the only features, it is possible for the agent to learn the optimal policy for the system. Although this estimation of system dynamics relies on the assumption that the in flow and out flow are relatively steady, we note that real traffic can often be divided into segments with relatively steady traffic flow in which similar system dynamics are applicable. Therefore, our simple state design can be a good approximation when complex traffic scenario is considered.

### 4.4 Analysis of Traits of RL Approach

In the previous section, we have demonstrated the optimality of our method under simple and steady traffic. However, in most cases where the traffic pattern is complicated, methods from traditional transportation engineering cannot guarantee an optimal solution, and even fail dramatically. For instance, the conventional transportation engineering methods may not adjust well to the rapid change of traffic volume during peak hour. Meanwhile, RL has shown its superiority in such cases. In the next, we discuss three traits that make RL methods outperform the traditional methods.
4.4.1 Online learning. RL algorithms can get feedback from environment and update their models accordingly in an online fashion. If an action leads to inferior performance, the online model will learn from this mistake after model update.
4.4.2 Sampling guidance. Essentially, in this problem, the algorithm aims to search for the best policy for the current situation. RL will always choose an action based on experience learned from past trials. Hence, it will form a path with relatively high reward. In contrast, a random search strategy without guidance will not utilize the previous good experience. This will lead to slow convergence and low reward (i.e., severe traffic jams in the traffic signal control problem) during the search progress.
4.4.3 Forecast. The Bellman equation Eq. (3) enables RL to predict future reward implicitly through the Q-function. This could help the agent take actions which might not yield the highest instant rewards (as most methods in control theory do), but obtain higher rewards in the long run.

## 5 EXPERIMENTS

### 5.1 Experiment Setting

Following the tradition of the traffic signal control study [38], we conduct experiments in a simulation platform SUMO (Simulation of Urban MObility) ${ }^{1}$. After the traffic data being fed into the simulator, a vehicle moves towards its destination according to the setting of the environment. The simulator provides the state to the signal control method and executes the traffic signal actions from the control method. Following the tradition, each green signal is followed by a three-second yellow signal and two-second all red time.

In a traffic dataset, each vehicle is described as $(o, t, d)$, where $o$ is origin location, $t$ is time, and $d$ is destination location. Locations $o$ and $d$ are both locations on the road network. Traffic data is taken as input for simulator.

In a multi-intersection network setting, we use the real road network to define the network in simulator. For a single intersection, unless otherwise specified, the road network is set to be a four-way intersection, with four 300-meter long road segments.

### 5.2 Evaluation Metrics and Datasets

Following existing studies, we use 'travel time' to evaluate the performance, which calculates that the average travel time the vehicles spent on approaching lanes. This is the most frequently used measure for traffic signal performance in transportation field. Other measures indicate similar results and are not shown here due to space limit. Additionally, we will compare some learning methods using the convergence speed, which is the average number of iterations a learning method takes to reach a stable travel time.
5.2.1 Real-world data. The real-world dataset consists of two private traffic datasets from City A and City B, and one public dataset from Los Angeles in the United States. ${ }^{2}$

- City A: This dataset is captured by the surveillance cameras near five road intersections in a city of China. Computer vision methods have been used to extract the the time, location and vehicle information. We reproduce the trajectories of vehicles from these records by putting them into the simulator at the timestamp that they are captured.
- City B: This dataset is collected from the loop sensors in a city of China. One data record is generated in usually 2-3 minutes. Each record contains the traffic volume count in different approaches.
- Los Angeles: This is a public dataset ${ }^{3}$ collected from Lankershim Boulevard, Los Angeles on June 16, 2005. This dataset covers four successive intersections (three are four-way intersections and one is three-way intersection).

[^0]5.2.2 Synthetic data. Uniform traffic is also generated here with an attempt to justify that our proposed RL model can approach the theoretical optimality under the assumption of ideal traffic environment. Specifically, we generate one typical uniform traffic with the traffic volume as 550 vehicles/lane/hour.

### 5.3 Compared Methods

To evaluate the effectiveness of our model, we compare the performance of the following methods:

- Fixedtime: Fixed-time control [27] uses a pre-determined cycle and phase time plan (determined by peak traffic) and is widely used in stable traffic flow scenarios. Here, we allocate 30 seconds to each signal phase and 5 seconds yellow light after each phase.
- Formula: Formula [30] calculates the cycle length of the traffic signal according to the traffic volume by Eq. (4). As illustrated in Section 4.2, the time split for each phase is determined by the critical volume ratio of traffic corresponding to each phase.
- SOTL: Self-Organizing Traffic Light Control [7] is an adaptive method which controls the traffic signal with a hand-tuned threshold of the number of waiting cars. The traffic signal will change when the number of waiting cars exceeds a hand-tuned threshold.
- PG: Policy gradient [29] is another way of solving the traffic signal control problem using RL. It uses the image describing positions of vehicles as state representation, and the difference of cumulative delay before and after action as reward. Different from the value-based RL methods, this method parameterizes and optimizes the policy directly.
- DRL: This method [35] is a deep RL method that employs the DQN framework for traffic signal control. It uses an image describing the positions of vehicles on the road as state and combines several measures into the reward function, such as flickering indicator, emergency times, jam times, delay, and waiting time.
- IntelliLight: This method [38] is also a deep RL method which uses richer representations of the traffic information in the state and reward function. With a better designed network architecture in the DQN framework, it achieves the state-of-the-art performance for traffic signal control.
- LIT: This is our proposed method.

### 5.4 Overall Performance

5.4.1 Real-world traffic. The overall performance of different methods in real-word traffic is shown in Table 2. We can observe that our proposed model LIT consistently outperforms all the other transportation and RL methods on all three datasets. Specifically, some RL methods like PG and DRL perform even worse than the classic transportation methods, such as Formula and SOTL, because of their simple model design and the large training data needed. IntelliLight performs better, but still lags behind LIT due to its use of multiple complicated components in the state and reward function.
5.4.2 Uniform traffic flow. As elaborated in Section 4.3, our definition of state and reward is sufficient for a RL algorithm to learn the optimal policy under uniform traffic flow. Here, we validate it by comparing LIT with Formula, which is guaranteed to achieve the theoretical optimality in the simplified transportation system. As shown in Figure 3, LIT outperforms all the other baseline methods and achieves almost identical performance with Formula.

Table 2: Performance on real-world traffic from City A, City B and Los Angeles. The reported value is the average travel time of vehicles in seconds at each intersection. The lower the better.
|  <br> Model | City A |  |  |  |  | City B |  |  | Los Angeles |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1 | 2 | 3 | 4 | 5 | 1 | 2 | 3 | 1 | 2 | 3 | 4 |
| Fixedtime [27] | 121.70 | 123.37 | 128.98 | 113.39 | 37.66 | 47.15 | 33.86 | 79.91 | 350.18 | 345.85 | 376.11 | 237.57 |
| Formula [30] | 83.19 | 62.23 | 52.27 | 56.07 | 39.56 | 41.84 | 46.63 | 64.79 | 248.44 | 118.72 | 135.16 | 130.44 |
| SOTL [7] | 82.14 | 67.18 | 43.51 | 60.54 | 66.73 | 62.10 | 56.85 | 50.40 | 133.84 | 96.15 | 78.96 | 99.63 |
| $P G$ [29] | 207.69 | 128.77 | 155.32 | 145.37 | 51.92 | 48.74 | 47.16 | 106.74 | 431.56 | 150.63 | 421.71 | 344.12 |
| DRL [35] | 119.86 | 113.92 | 136.49 | 117.78 | 89.43 | 138.60 | 172.01 | 151.65 | 187.61 | 188.84 | 174.12 | 259.73 |
| IntelliLight [38] | 122.09 | 81.39 | 58.33 | 56.72 | 36.24 | 42.80 | 36.19 | 51.01 | 90.38 | 90.46 | 85.20 | 90.52 |
| LIT | 73.61 | 57.68 | 31.21 | 47.84 | 31.85 | 32.51 | 29.76 | 44.16 | 42.16 | 61.94 | 68.73 | 76.41 |


![](https://cdn.mathpix.com/cropped/ebf087a8-9b05-422a-bd14-a7dd23ce75ee-07.jpg?height=290&width=748&top_left_y=894&top_left_x=219)
Figure 3: Performance on uniform traffic with volume = 550 vehicles/lane/hour. LIT outperforms other baseline methods and approaches the theoretical optimality in the uniform traffic (Formula).

Besides the improvement in performance, LIT also greatly reduce the training time on account of succinct state representation and lightweight network. As depicted in Figure 4, the convergence speed of LIT in uniform traffic is twice faster than that of IntelliLight.

![](https://cdn.mathpix.com/cropped/ebf087a8-9b05-422a-bd14-a7dd23ce75ee-07.jpg?height=299&width=776&top_left_y=1654&top_left_x=208)
Figure 4: Convergence comparison between IntelliLight and LIT in uniform traffic. LIT converges after 2,880 iterations, while IntelliLight converges after about 5,760 iterations.

### 5.5 Performance in Multi-intersection Network

In this section, we further explore the traffic signal control in more complex scenarios including different multi-intersection structures with an attempt to justify the universality of our model. Note that, the traffic signal control in multi-intersection is still an open and challenging problem in the literature. Some prior work studies various coordination techniques in multi-intersection setting, but few of them have realized explicit coordination. And regardless of the type of coordination, individual control is always the foundation. Further, Girault et.al. [14] recently argued that coordination between intersections may not be a necessity in the road network setting. As a result, we just focus on the individual control in the multi-intersection scenarios.

![](https://cdn.mathpix.com/cropped/ebf087a8-9b05-422a-bd14-a7dd23ce75ee-07.jpg?height=189&width=797&top_left_y=1126&top_left_x=1121)
Figure 5: The satelite of $1 \times 4$ grid of intersection in Los Angeles. One intersections only has three entering way.

In this experiment, we use three types of road network, including 3 × 4, 4 × 4, and 1 × 4 grids, with the traffic data collected from City A, City B, and Los Angeles, respectively. The satellite image of the four intersections in Los Angeles is shown in Figure 5. For this experiment, $P G$ is not included as it has the worst performance and slowest convergence speed in the single intersection setting. As depicted in Table 3, LIT again outperforms other baselines. Notably, other RL methods sometimes have even worse performance than classic transportation methods, which suggests that the definition of reward and state plays an critical role in the effectiveness of RLbased methods, especially for complex (multi-intersection) scenario.

Table 3: Performance in multi-intersection environment. The reported values are the average travel time of vehicles. The lower the better.
| Model | City A | City B | Los Angeles |
| :--- | :--- | :--- | :--- |
| Fixedtime [27] | 804.63 | 572.60 | 682.50 |
| Formula [30] | 440.13 | 419.13 | 831.34 |
| SOTL [7] | 1360.24 | 834.66 | 1710.86 |
| DRL [35] | 1371.45 | 1155.64 | 1630.0 |
| IntelliLight [38] | 366.26 | 433.89 | 375.21 |
| LIT | 274.83 | 398.92 | 126.63 |


![](https://cdn.mathpix.com/cropped/ebf087a8-9b05-422a-bd14-a7dd23ce75ee-08.jpg?height=690&width=608&top_left_y=320&top_left_x=301)
Figure 6: Illustration of Traffic data and model performance on one intersection from City A. WE-EW denotes total vehicles comming from west and east and Green-WE means green lights on west and east, so do SN-NS and Green-SN.

### 5.6 Case study

We next conduct a case study to gain additional insight about the performance of LIT. Figure 6 depicts one day's traffic condition as well as the model performance on one intersection from City A. The traffic in this intersection has medium volume and clear morning and evening peaks. In Figure 6, arrival rate and travel time of vehicles, and the phase ratio of the proposed model LIT are displayed. For clarity, the vehicles coming from the same direction are merged, so does the phase signal.

From Figure 6, we can observe that travel time increases for both Formula and LIT during the morning peak hour. However, LIT is more robust to the peak hour traffic and manages to keep the average travel time under 100 seconds. Further, during the evening peak hour, we observe the travel time of LIT stays low, suggesting that it has learned how to deal with such peak hour traffic.

### 5.7 Variations of State and Reward Design

In this experiment, we further study the performance of LIT under various choices of state and reward (in terms of different combinations of traffic measures). The results are reported in Table 4. We can make the following observations:

- State. Besides the number of vehicles (V), possible choices for state include average waiting time (W), queue length (L), and image (M). As shown in Table 4 (left), including one of these features in the state results in significantly worse performance at the intersections. The travel time decreases when they are supplemented to V, but the performance is alway worse than using V only (31.66).
- Reward. Similarly, from Table 4 (right), we can observe that all the reward factors, i.e., delay D, average waiting time W,

Table 4: Performance of LIT with different state and reward combinations on uniform traffic. Current phase $p$ is included in state by default. W is average waiting time, L is queue length, V is number of vehicles, M is image, D is delay. Ratio for reward factors are selected through cross validation. Travel time is 31.66 when V and L are selected for states and reward, respectively.
| Reward=L |  | State=V |  |
| :--- | :--- | :--- | :--- |
| State | Travel Time | Reward | Travel Time |
| W | 59.92 | D | 105.57 |
| W, V | 39.35 | D, L | 40.02 |
| L | 50.52 | W | 37.32 |
| L, V | 37.93 | W, L | 34.85 |
| M | 38.16 | V | 33.21 |
| M, V | 38.27 | V, L | 33.46 |


and number of vehicles V, can neither outperform the results achieved by using L only when they are utilized alone, or improve the results when they are utilized together with L.
The above results are consistent with our previous claim that adopting V for state and L for reward is sufficient for the RL agent to find the optimal policy under uniform traffic.

### 5.8 Analysis of Three Traits of RL Approach

In Section 4, we discuss three important aspects of RL: online learning, sampling guidance, and forecast. In this section, we remove each of the three traits from the LIT model to evaluate their contribution to the overall performance on traffic data from City A. The experiment settings are as follows:

- Online learning. We derive a variant of LIT that is trained offline and not updated in the testing process.
- Sampling guidance. We design a variant of LIT which is trained on random logged samples instead of samples logged by RL algorithm. Specifically, in the training stage, this variant makes random decisions following a probability distribution (e.g., $P(a=$ $0)=0.7$ and $P(a=1)=0.3$ ). We conduct a grid search on this probability distribution and report the best performance.
- Forecast. We design another variant of LIT by setting $\gamma$ to 0 in Bellman equation (3). This will prevent the model from considering future rewards.

The results are shown in Figure 7. We can observe that removing any component from LIT will cause a significant performance deterioration. In other words, all these three traits are essential components of an RL model.

To further illustrate the effect of online learning has on the RL model, we show a case study in Figure 8. Here, the traffic volumes on the two days are very similar. We use the first day for training and the second day for testing. As shown in Figure 8, both models perform well before 19:00. However, the performance of the offline model starts to degrade around 19:00, when an abrupt change in traffic volume occurs. Offline LIT ends up with a traffic jam while online LIT always keeps the travel time at a relatively low level.

![](https://cdn.mathpix.com/cropped/ebf087a8-9b05-422a-bd14-a7dd23ce75ee-09.jpg?height=230&width=634&top_left_y=288&top_left_x=273)
Figure 7: Performance of different versions of LIT with one component excluded in City A. OL, SG, and F denote online learning, sampling guidance, and forecast, resptively.

![](https://cdn.mathpix.com/cropped/ebf087a8-9b05-422a-bd14-a7dd23ce75ee-09.jpg?height=524&width=681&top_left_y=700&top_left_x=262)
Figure 8: Hourly traffic volume and travel time of one intersection with signal controlled by offline/online LIT. The online method outperforms the offline one significantly after a sudden traffic increase, which is unseen in the first day.

## 6 CONCLUSION

In this paper, we systematically examine the RL-based approach to traffic signal control. We propose a new, concise reward and state design, and demonstrate its superior performance compared to state-of-the-art methods on both synthetic and real world datasets. To justify the design of our RL method, we draw connections with classic traffic signal control methods under uniform traffic conditions. In addition, our method is also applicable in different complex multi-intersection scenarios. Further, we analyze three essential factors that make RL outperform the other methods. Extensive experiments are conducted to support our analysis.

## ACKNOWLEDGEMENTS

The work was supported in part by NSF awards \#1652525, \#1618448, and \#1639150. The views and conclusions contained in this paper are those of the authors and should not be interpreted as representing any funding agencies.

## REFERENCES

[1] Baher Abdulhai, Rob Pringle, and Grigoris J Karakoulas. 2003. Reinforcement learning for true adaptive traffic signal control. Journal of Transportation Engineering 129, 3 (2003), 278-285.
[2] Rahmi Akcelik. 1981. Traffic signals: capacity and timing analysis.
[3] Itamar Arel, Cong Liu, T Urbanik, and AG Kohls. 2010. Reinforcement learningbased multi-agent system for network traffic signal control. Intelligent Transport Systems (ITS) 4, 2 (2010), 128-135.
[4] Itamar Arel, Cong Liu, T Urbanik, and AG Kohls. 2010. Reinforcement learningbased multi-agent system for network traffic signal control. Intelligent Transport

Systems (ITS) 4, 2 (2010), 128-135.

[5] KL Bång and LE Nilsson. 1976. Optimal control of isolated traffic signals. International Federation of Automatic Control (IFAC) 9, 4 (1976), 173-184.
[6] Noe Casas. 2017. Deep Deterministic Policy Gradient for Urban Traffic Light Control. arXiv preprint arXiv:1703.09035 (2017).
[7] Seungbae Cools, Carlos Gershenson, and Bart D Hooghe. 2013. Self-Organizing Traffic Lights: A Realistic Simulation. IEEE International Conferences on SelfAdaptive and Self-Organizing Systems (SASO) (2013), 45-55.
[8] ALCB Bruno Castro da Silva, Denise de Oliveria, and EW Basso. 2006. Adaptive traffic control with reinforcement learning. In Conference on Autonomous Agents and Multiagent Systems (AAMAS). 80-86.
[9] Samah El-Tantawy and Baher Abdulhai. 2010. An agent-based learning towards decentralized and coordinated traffic signal control. Intelligent Transportation Systems (ITS) (2010), 665-670. https://doi.org/10.1109/ITSC.2010.5625066
[10] Samah El-Tantawy, Baher Abdulhai, and Hossam Abdelgawad. 2013. Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (MARLIN-ATSC): methodology and large-scale application on downtown Toronto. Intelligent Transportation Systems (ITS) 14, 3 (2013), 1140-1150.
[11] Martin Fellendorf. 1994. VISSIM: A microscopic simulation tool to evaluate actuated signal control including bus priority. In 64th Institute of Transportation Engineers Annual Meeting. Springer, 1-9.
[12] Juntao Gao, Yulong Shen, Jia Liu, Minoru Ito, and Norio Shiratori. 2017. Adaptive Traffic Signal Control: Deep Reinforcement Learning Algorithm with Experience Replay and Target Network. arXiv preprint arXiv:1705.02755 (2017).
[13] Wade Genders and Saiedeh Razavi. 2016. Using a deep reinforcement learning agent for traffic signal control. arXiv preprint arXiv:1611.01142 (2016).
[14] Jan-Torben Girault, Vikash V Gayah, Ilgin Guler, and Monica Menendez. 2016. Exploratory analysis of signal coordination impacts on macroscopic fundamental diagram. Transportation Research Record: Journal of the Transportation Research Board 2560 (2016), 36-46.
[15] Jack Haddad, Bart De Schutter, David Mahalel, Ilya Ioslovich, and Per-Olof Gutman. 2010. Optimal steady-state control for isolated traffic intersections. IEEE Trans. Automat. Control 55, 11 (2010), 2612-2617.
[16] Daniel Hein, Steffen Udluft, and Thomas A Runkler. 2017. Interpretable Policies for Reinforcement Learning by Genetic Programming. arXiv preprint arXiv:1712.04170 (2017).
[17] Daniel Hein, Steffen Udluft, and Thomas A Runkler. 2017. Interpretable Policies for Reinforcement Learning by Genetic Programming. arXiv preprint arXiv:1712.04170 (2017).
[18] PB Hunt, DI Robertson, RD Bretherton, and M Cr Royle. 1982. The SCOOT on-line traffic signal optimisation technique. Traffic Engineering \& Control 23, 4 (1982).
[19] PB Hunt, DI Robertson, RD Bretherton, and RI Winton. 1981. SCOOT-a traffic responsive method of coordinating signals. Technical Report.
[20] Lior Kuyer, Shimon Whiteson, Bram Bakker, and Nikos Vlassis. 2008. Multiagent reinforcement learning for urban traffic control using coordination graphs. Machine Learning and Knowledge Discovery in Databases (2008), 656-671. https://doi.org/10.1007/978-3-540-87479-9_61
[21] Li Li, Yisheng Lv, and Fei-Yue Wang. 2016. Traffic signal timing via deep reinforcement learning. IEEE/CAA Journal of Automatica Sinica 3, 3 (2016), 247-254.
[22] Xiaoyuan Liang, Xunsheng Du, Guiling Wang, and Zhu Han. 2018. Deep reinforcement learning for traffic light control in vehicular networks. arXiv preprint arXiv:1803.11115 (2018).
[23] Mengqi Liu, Jiachuan Deng, Ming Xu, Xianbo Zhang, and Wei Wang. 2017. Cooperative Deep Reinforcement Learning for Traffic Signal Control. (2017).
[24] PR Lowrie. 1990. Scats, sydney co-ordinated adaptive traffic system: A traffic responsive method of controlling urban traffic. (1990).
[25] Ingo LÃijtkebohle. 2018. An Introduction To The New Generation Scats 6. http://www.scats.com.au/files/an_introduction_to_scats_6.pdf. (2018). [Online; accessed 5-September-2018].
[26] Patrick Mannion, Jim Duggan, and Enda Howley. 2016. An experimental review of reinforcement learning algorithms for adaptive traffic signal control. In Autonomic Road Transport Support Systems. Springer, 47-66.
[27] Alan J. Miller. 1963. Settings for Fixed-Cycle Traffic Signals. Journal of the Operational Research Society 14, 4 (01 Dec 1963), 373-386.
[28] Pitu Mirchandani and Larry Head. 2001. A real-time traffic signal control system: architecture, algorithms, and analysis. Transportation Research Part C: Emerging Technologies 9, 6 (2001), 415-432.
[29] Seyed Sajad Mousavi, Michael Schukat, and Enda Howley. 2017. Traffic light control using deep policy-gradient and value-function-based reinforcement learning. Intelligent Transport Systems (ITS) 11, 7 (2017), 417-423.
[30] Roger P Roess, Elena S Prassas, and William R McShane. 2004. Traffic engineering. Pearson/Prentice Hall.
[31] JP Silcock. 1997. Designing signal-controlled junctions for group-based operation. Transportation Research Part A: Policy and Practice 31, 2 (1997), 157-173.
[32] Richard S Sutton and Andrew G Barto. 1998. Reinforcement learning: An introduction. Vol. 1.

[33] Thomas Urbanik, Alison Tanaka, Bailey Lozner, Eric Lindstrom, Kevin Lee, Shaun Quayle, Scott Beaird, Shing Tsoi, Paul Ryus, Doug Gettman, et al. 2015. Signal timing manual. Transportation Research Board.
[34] Elise van der Pol and Frans A Oliehoek. 2016. Coordinated Deep Reinforcement Learners for Traffic Light Control. Neural Information Processing Systems (NIPS) (2016).
[35] Elise Van der Pol and Frans A. Oliehoek. 2016. Coordinated Deep Reinforcement Learners for Traffic Light Control. Neural Information Processing Systems (NIPS) (2016).
[36] Yuan Wang, Dongxiang Zhang, Ying Liu, Bo Dai, and Loo Hay Lee. 2018. Enhancing transportation systems via deep learning: A survey. Transportation Research Part C: Emerging Technologies (2018).
[37] FV Webster and BM Cobbe. 1966. Traffic Signals. Road Research Technical Paper 56 (1966).
[38] Hua Wei, Guanjie Zheng, Huaxiu Yao, and Zhenhui Li. 2018. IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control. In ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining (KDD). 2496-2505.
[39] MA Wiering. 2000. Multi-agent reinforcement learning for traffic light control. In International Conference on Machine Learning (ICML). 1151-1158.
[40] MA Wiering. 2000. Multi-agent reinforcement learning for traffic light control. In International Conference on Machine Learning (ICML). 1151-1158.
[41] CK Wong and SC Wong. 2003. Lane-based optimization of signal timings for isolated junctions. Transportation Research: Methodological 37, 1 (2003), 63-84.

[^0]:    ${ }^{1}$ http://sumo.dlr.de/index.html
    ${ }^{2}$ We omit the cities' name here to preserve data privacy.
    ${ }^{3}$ https://ops.fhwa.dot.gov/trafficanalysistools/ngsim.htm

