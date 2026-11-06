# Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control 

Liang Zhang ${ }^{1}$ Qiang Wu ${ }^{2}$ Jun Shen ${ }^{3}$ Linyuan Lü ${ }^{2}$ Bo Du ${ }^{4}$ Jianqing Wu ${ }^{5}$


#### Abstract

Many studies confirmed that a proper traffic state representation is more important than complex algorithms for the classical traffic signal control (TSC) problem. In this paper, we (1) present a novel, flexible and efficient method, namely advanced max pressure (Advanced-MP), taking both running and queuing vehicles into consideration to decide whether to change current signal phase; (2) inventively design the traffic movement representation with the efficient pressure and effective running vehicles from Advanced-MP, namely advanced traffic state (ATS); and (3) develop a reinforcement learning (RL) based algorithm template, called Advanced-XLight ${ }^{1}$, by combining ATS with the latest RL approaches, and generate two RL algorithms, namely "Advanced-MPLight" and "Advanced-CoLight" from Advanced-XLight. Comprehensive experiments on multiple realworld datasets show that: (1) the AdvancedMP outperforms baseline methods, and it is also efficient and reliable for deployment; and (2) Advanced-MPLight and Advanced-CoLight can achieve the state-of-the-art.


Keywords: traffic signal control, reinforcement learning, advanced max pressure, AdvancedXLight, traffic state representation.

[^0]
## 1. Introduction

Traffic signal control (TSC) is essential for improving transportation efficiency and mitigating traffic congestion. In many cities, the classical FixedTime (Koonce \& Rodegerdts, 2008), SCOOT (Hunt et al., 1982), and SCATS (Lowrie, 1992) are still the most commonly deployed TSC systems. Max pressure (MP) control (Varaiya, 2013) and selforganizing traffic lights (SOTL) (Cools et al., 2013) aim to maximize the global throughput from observation of traffic states.

These conventional methods cannot be easily adapted to complex dynamic traffic flows without experts' prior knowledge. Recently, reinforcement learning (RL) has drawn increasing interests. Intuitively, RL-based TSC methods (Van der Pol \& Oliehoek, 2016; Zheng et al., 2019) can directly learn from the complex conditions through trailand-reward, without requiring specific, which are often unrealistic, assumptions about the traffic model. Some RLbased methods have shown superior performance over many traditional methods in certain situations, which can also be used to control large-scale traffic signals (Wei et al., 2019a; Chen et al., 2020; Wei et al., 2019b).

Assume the observation of the number of a lane is $n$. When all signal phases (detailed in Section 3) are considered, the complexity of exploration state space for RL can raise to $O\left(n^{8}\right)$ (Zheng et al., 2019). Hence, the complex RL-based approaches might not be the optimal solutions for TSC. On the other hand, both traffic state and neural network design play essential roles in RL-based methods for TSC. The success of both MPLight (Chen et al., 2020) and EfficientCoLight (Wu et al., 2021b) has shown that combining and optimizing traffic state representations from traditional methods with RL-based models could yield significant improvements, especially in large-scale TSC.

The traffic movement pressure expressed by efficient pressure (EP) (Wu et al., 2021b) is an essential representation of traffic state. Although EP has strong representativeness, it ignores the running vehicles in the traffic network. Here, the "pressure" alone is not sufficient to represent the complex traffic state. Meanwhile, with a greedy strategy, EfficientMP (Wu et al., 2021b) is not flexible.

To summarize, the limitations of current traffic state representation and TSC methods are listed as follows:

- Traditional TSC methods with a greedy strategy are still not flexible (e.g., they cannot maintain current phases when there are multiple running vehicles, while other competing phases have very few queuing vehicles);
- Most current traffic state representations used in the RL-based approaches neglect the running vehicles in the traffic network;
- State-of-the-art RL-based TSC methods still have room for improvement with more effective traffic state representations.

To further address the challenges, we have considered combining the running vehicles and queuing vehicles for traffic state design optimization and leveraged the "request" concept from the actuated control method SOTL (Cools et al., 2013). Hence, the main contributions of this paper are as follows:

1. We present a novel, flexible and efficient method, called advanced max pressure (Advanced-MP), taking both running and queuing vehicles into consideration to decide whether to change the current signal phase;
2. We design the advanced traffic state (ATS), which combines the pressure and effective running vehicles as the traffic state representation;
3. We develop an RL-based algorithm template, namely Advanced-XLight, which combines ATS with any RL approaches and generates two RL algorithms: Advanced-MPLight and Advanced-CoLight, for instance;
4. We demonstrate that our Advanced-MP method and the two RL algorithms generated could achieve new state-of-the-art (SOTA) for large-scale TSC.

## 2. Related Work

Various TSC approaches have been proposed, which can be divided into two typical categories: traditional approaches and RL-based methods.

### 2.1. Traditional approaches

Back in 1958, FixedTime method (Koonce \& Rodegerdts, 2008) specified a fixed cycle length and phase split for each traffic light phase. Subsequently, SCOOT (Hunt et al., 1982), SCATS (Lowrie, 1992), MP control (Varaiya, 2013), and SOTL (Cools et al., 2013), among others, have tried to set the signal according to the road traffic conditions, which are still widely used in most cities.

The concept of MP control (Tassiulas \& Ephremides, 1990) was initially developed for scheduling packets in wireless communication networks. Varaiya et al. (Varaiya, 2013) and Gregoire et al. (Gregoire et al., 2014a) formulated the definition of max-pressure and proved its stability. Adapted for signalized intersections, some studies on MP (Wongpiromsarn et al., 2012; Gregoire et al., 2014b;a; Kouvelas et al., 2014) have demonstrated its efficiency through simulation. Le et.al (Le et al., 2015) and Levin et.al (Levin et al., 2020) proposed cyclical phase structure, which had greater palatability for implementation. The Efficient-MP method (Wu et al., 2021b) proposed a simple but efficient traffic state representation (one "lanes to lanes" approach to calculate pressure) based on MP, and achieved SOTA, even among the latest RL-based approaches.

Despite the high performance of the MP-based control, it lacks flexibility and needs an optimal hyper-parameters set, such as action duration and cycle length. For the implementation of MP applications for TSC, some works set a fixed duration for each activated phase (Wongpiromsarn et al., 2012; Gregoire et al., 2014b;a; Wei et al., 2019a; Chen et al., 2020; Wei et al., 2019c), while some studies used fixed cycle length and then proportionally set phase split (Kouvelas et al., 2014; Le et al., 2015; Levin et al., 2020).

With a fixed action duration or cycle length, the MP control cannot maintain a phase when a platoon of vehicles is passing through the intersection, because the "pressure" only concentrates on the queuing vehicles and ignores the running vehicles. For example, considering there are no running vehicles at the current phase, but many queuing vehicles being at other phases, the phase signal should be changed, and the MP control can make the right decision; while there are many running vehicles at current phase, but fewer queuing vehicles at other phases, the phase signal should not be changed, MP control cannot work properly because it only concentrates on the queuing vehicles.

Self-organizing traffic lights control (SOTL) (Gershenson, 2004; 2012; Cools et al., 2013) is one type of adaptive TSC method, which can autonomously adjust the phase signal according to the traffic state. It evaluates the conditions of the green phase and other competing phases, and adaptively decides whether to maintain or change the current signal phase. The main advantage of the SOTL is its flexibility to dynamic traffic flow. Besides, the SOTL pays attention to the running vehicles crossing through, which may also be essential for traffic optimization. We will leverage the advantages of SOTL into Efficient-MP (Wu et al., 2021b) to make it more adaptive, in this paper.

### 2.2. RL-based methods

So far the RL-based methods have shown excellent performance, mainly for two reasons: 1) advanced deep neural networks; 2) well-designed state and reward strategy.

FRAP (Zheng et al., 2019) proposed a novel network structure realized by phase competition and relation, which can deal with unbalanced traffic flow and have strong transferability. CoLight (Wei et al., 2019b) used graph attention networks (GAT) (Veličković et al., 2017) to realize intersection level cooperation and is capable of handling large scale traffic signal control. PressLight (Wei et al., 2019a) integrated "pressure" into state reward design, and accomplished multi-intersection TSC. Obviously, integrating the concept of pressure into the RL-based methods could bring significant improvement. MPLight (Chen et al., 2020) used FRAP as the base neural network to control city-level traffic signals. Efficient-CoLight (Wu et al., 2021b) introduced "efficient pressure" (EP) and uses its traffic state representational ability to achieve the SOTA. The representation of traffic state will have a strong impact on the quality of the TSC models.

In this paper, our work aims to answer three questions: (1) how to improve Efficient-MP's performance and make it more adaptive to dynamic traffic? (2) how to represent the traffic state more effectively? and (3) how to further improve the performance of the RL-related methods without adding complexity?

## 3. Preliminaries

In this section, we summarize relevant definitions (Chen et al., 2020; Wu et al., 2021b) for TSC in this paper.

Definition 1 (Traffic network). A traffic network is described as a directed graph, in which each node represents the intersection, and each edge represents the road. Each intersection has incoming roads and outgoing roads, and each road consists of several lanes which determine how the vehicle pass through the intersection, such as turn left, go straight, and turn right. An incoming lane for an intersection is where the vehicle enters the intersection. An outgoing lane for an intersection is where the vehicle leaves the intersection. We denote the set of incoming lanes and outgoing lanes of intersection $i$ as $\mathcal{L}_{i}^{\text {in }}$ and $\mathcal{L}_{i}^{\text {out }}$, respectively. We use $l, m, k$ to denote the roads, and $l^{\prime}, m^{\prime}, k^{\prime}$ to denote the lanes. Figure 1(a) illustrates an intersection and eight roads.

Definition 2 (Traffic movement). Traffic movement is defined as the traffic traveling across an intersection from one incoming road to one outgoing road. We denote a traffic movement from road $l$ to road $m$ as $(l, m)$, in which $(l, m)=\operatorname{set}\left\{\left(l^{\prime}, m^{\prime}\right)\right\}, l^{\prime} \in l, m^{\prime} \in m$. For an intersection with each road having three lanes, for instance, each traffic movement contains one entering lane and three exiting lanes. Figure 1(a) uses three green dash lines to describe the traffic from the south to west, and there are a total of twelve traffic movements.

![](https://cdn.mathpix.com/cropped/26a5aa16-3714-4eeb-bd6d-caaeddfacea0-03.jpg?height=423&width=814&top_left_y=434&top_left_x=1068)
Figure 1. An illustration of intersection, traffic movements and traffic signal phase.

Definition 3 (Signal phase). Each signal phase is a set of permissible traffic movements (as shown in Figure 1(b)). We denote one phase with $s$, in which $s=\operatorname{set}\{(l, m)\}$, and $s \in \mathcal{S}_{i}$. Figure 1(c) describes the mostly used four phases.

Definition 4 (Efficient pressure). The efficient pressure of each traffic movement is the average difference of queue length between the upstream and downstream, denoted by

$$
e(l, m)=\frac{1}{M} \sum_{i=1}^{M} q\left(l_{i}^{\prime}\right)-\frac{1}{N} \sum_{j=1}^{N} q\left(m_{j}^{\prime}\right), l^{\prime} \in l, m^{\prime} \in m
$$

in which $q\left(l^{\prime}\right)$ represents the queue length of lane $l^{\prime}$, and $M$ and $N$ are the used lane numbers of road $l$ and $m$, respectively.

Definition 5 (Phase pressure). The pressure of each phase is the sum of efficient pressure of the traffic movements, which form the phase, denoted by

$$
p(s)=\sum e(l, m),(l, m) \in s, s \in \mathcal{S}_{i}
$$

in which $e(l, m)$ represents the traffic movement's efficient pressure and it is calculated by equation (1).

Definition 6 (Intersection pressure). The pressure of each intersection is defined as the difference of queue length between the upstream and downstream, denoted by

$$
P_{i}=\sum q\left(l^{\prime}\right)-\sum q\left(m^{\prime}\right), l^{\prime} \in \mathcal{L}_{i}^{\text {in }}, m^{\prime} \in \mathcal{L}_{i}^{\text {out }}
$$

in which $q\left(l^{\prime}\right)$ represents the queue length of lane $l^{\prime}$.
Definition 7 (Action duration). The action duration of each agent is denoted as $t_{\text {duration }}$, and the phase duration can be $n * t_{\text {duration }}, n \in \mathbb{N}^{+}$.

Table 1. Summary of notations.
| Notation | Description |
| :--- | :--- |
| $\mathcal{L}_{i}$ | set of lanes of intersection $i$ |
| $\mathcal{L}_{i}^{i n}$ | set of incoming lanes of intersection $i$ |
| $\mathcal{L}_{i}^{\text {out }}$ | set of outgoing lanes of intersection $i$ |
| $l^{\prime}, m^{\prime}, k^{\prime}$ | lanes |
| $l, m, k$ | road which is a set of lanes |
| $q\left(l^{\prime}\right)$ | queue length of lane $l^{\prime}$ |
| $(l, m)$ | a traffic movement from road $l$ to $m$ |
| $e(l, m)$ | efficient pressure from road $l$ to $m$ |
| $s$ | phase which is a set of traffic movements |
| $\mathcal{S}_{i}$ | phases of intersection $i$ |
| $p(s)$ | pressure of phase $s$ |
| $P_{i}$ | pressure of intersection $i$ |
| $t_{\text {duration }}$ | action duration of each agent |
| $V_{\text {max }}$ | the maximum velocity of vehicles |
| $L$ | the effective range within $t_{\text {duration }}$ |
| $r_{e}\left(l^{\prime}\right)$ | the running vehicle number within $L$ |
| $d(s)$ | the demand of phase $s$ |
| $A T S(l, m)$ | advanced traffic state for ( $l, m$ ) |


The summary of notations is listed in Table 1.
Problem 1 (Multi-intersection traffic signal control). Each intersection is controlled by one RL agent. At time step $t$, agent $i$ views the environment as its observation $o_{t}^{i}$. Every $t_{\text {duration }}$, the action $a_{t}^{i}$ is taken to control the signal of intersection $i$. The goal of the agent is to take an optimal action $a_{t}^{i}$ (i.e. which phase to set) to maximize the throughput of the systems and minimize the average travel time.

## 4. Method

In this section, we develop the Advanced-MP based on Efficient-MP and SOTL control. Next, we design the novel traffic movement representation with pressure and demand from Advanced-MP, namely advanced traffic state (ATS). Finally, we introduce ATS into RL-base models and develop an template called Advanced-XLight.

### 4.1. Advanced Max Pressure Control

To make Efficient-MP control more adaptive, inspired by SOTL, we propose advanced max pressure (Advanced-MP), which takes both pressure and running vehicles near the intersection into consideration. Advanced-MP can be regarded as an approximation of optimal MP, which sets dynamic phase duration for each phase under dynamic traffic.

### 4.1.1. Definitions

To depict the demand precisely, we herein firstly define some new concepts:

Definition 8 (Effective range). The effective range is the maximum distance to the intersection that a vehicle can pass through within $t_{\text {duration }}$, denoted by

$$
L=V_{\max } \times t_{\text {duration }}
$$

in which $V_{\text {max }}$ is the maximum velocity of vehicles. For example, if the vehicles' maximum velocity is $11 m / s$, then $L=110 \mathrm{~m}$ for $t_{\text {duration }}=10 \mathrm{~s}$, and $L=165 \mathrm{~m}$ for $t_{\text {duration }}=15 s$. The effective range is similar to $\omega$ (the distance to the intersection) in SOTL but with a more precise and deterministic value.

Definition 9 (Effective running vehicle number). The effective running vehicle number is the number of running vehicles of the incoming lanes within the effective range to the intersection, denoted by

$$
r(l, m)=\sum r_{e}\left(l^{\prime}\right), l^{\prime} \in l
$$

in which $r_{e}\left(l^{\prime}\right)$ is the running vehicle number within $L$ of lane $l^{\prime}$.

Definition 10 (Phase demand). The demand of each phase is the sum of the effective running vehicle number from the phase, denoted by

$$
d(s)=\sum r(l, m),(l, m) \in s
$$

in which $r(l, m)$ is calculated by equation (6).
The phase demand precisely explains the demand for passing through the intersection. For the current phase, phase demand can represent the need to maintain the current phase for the next $t_{\text {duration }}$, while phase pressure can represent the need to change the current phase. When the current phase pressure is too small, there may be congestion on the downstream.

Phase demand represents the need for running vehicles, and phase pressure expresses the need for queuing vehicles. They compete for a green signal. For the current phase, we use $W_{1}$ to represent the importance weight of phase demand, and the "request" from the current phase is denoted by:

$$
d(\hat{s}) \times W_{1}
$$

Moreover, the "request" from other competing phases is $\max (p(s))$. We need to compare the "request" values and activate the phase with the maximum value.

In general, we propose the phase demand (Definition 10) under effective range (Definition 8) to quantify the request from the current phase, while the phase's efficient pressure is used as the request from other competing phases.

### 4.1.2. Algorithm

With Advanced-MP, not all the running vehicles have the demand (or request) for green signals because only those
running on the effective range can pass through the intersection for the next $t_{\text {duration }}$.

```
Algorithm 1 Advanced Max-Pressure control
Parameter: time \(t=0\), action duration \(t_{\text {duration }}\), weights
\(W_{1}\), current phase \(a_{\text {cur }}\)
    For each intersection, get \(p(s)\)
    \(a_{\text {cur }}=\arg \max \left(p(s) \mid, s \in \mathcal{S}_{i}\right)\)
    for (time-step) do
        \(t=t+1\)
        if \(t=t_{\text {duration }}\) then
            For each intersection, get \(p(s)\) and \(d(s)\)
            if \(d\left(a_{\text {cur }}\right) \times W_{1}>\max \{p(s)\}\) then
                Maintain the current phase
            else
                \(a_{\text {cur }}=\arg \max \left(p(s) \mid, s \in \mathcal{S}_{i}\right)\)
            end if
            Set the phase as \(a_{\text {cur }}\).
            \(t=0\)
        end if
    end for
```

The advanced MP method is formally summarized in Algorithm 1. With a fixed action duration, we test several simple weights and finally find the best as the final results of this method. For the phases with red signal, phase pressure can represent the need to be set for the next $t_{\text {duration }}$, while phase demand does not work. For each phase, phase pressure and phase demand cannot work together to represent the need for the phase. The phase demand and pressure can represent the "request" of the current phase and other competing phases, respectively. Through the competition of phase pressure and phase demand, Advanced-MP can realize adaptive control.

### 4.1.3. Discussion

One crucial research question is, whether Advanced-MP still stabilizes the queue length in the traffic. Herein we will compare Advanced-MP with those typical MP-based methods using the proportional phase split. Firstly, AdvancedMP can be regarded as one approximate realization of MP using proportional phase split under optimal cycle length. Advanced-MP does not change the properties of MP but it is a more adaptive realization.

It is supposed that MP-based methods could set an optimal phase duration with different traffic conditions, and this duration might vary with different pressures. To get the optimal duration, we need to check whether the system uses small time slots, and evaluate whether to change the phase or not according to the traffic state, and finally get the optimal duration through joining these slots. Obviously, that is what Advanced-MP has done.

From this perspective, Advanced-MP can also be considered as equivalent to setting an optimal phase duration for each activated phase. Clearly, it can stabilize the traffic flows like MP-based methods and achieve superior performance (see details in experiment section).

### 4.2. Advanced Traffic State

Although the efficient pressure (Wu et al., 2021b) also has strong expression capability in representing the traffic states, it can not express the running vehicles in the traffic network. After all, "pressure" alone is not enough to represent the complex traffic state. There is always a hypothesis (Wu et al., 2021a) that representation is critical for computational intelligence algorithms, however, in this paper we want to reconfirm whether 'expression might be enough'.

Based on Advanced-MP, we further design the advanced traffic state (ATS) with efficient traffic movement pressure and effective running vehicles for traffic state representation.

Definition 11 (Advanced traffic state). The combination of representation of the efficient pressure of vehicle queues and effective running vehicles for traffic movement $(l, m)$, named advanced traffic state (ATS), is denoted by:

$$
A T S(l, m)=\{(e(l, m) ; r(l, m)\}
$$

is which $e(l, m)$ and $r(l, m)$ are computed by equation (1) and equation (6), respectively.

### 4.3. Advanced-XLight

We now can develop an advanced RL-based methods template applying ATS as traffic state, namely AdvancedXLight (as Algorithm 2 shows).

MPLight (Chen et al., 2020) and CoLight (Wei et al., 2019b) are adopted as the Q-network baseline architecture of our method considering their high performance. We have generated Advanced-MPLight and Advanced-CoLight by our Advanced-XLight algorithm template. It should be noted that the idea of RL-based design is not limited to MPLight and CoLight, as it can also be integrated into other RL-based models.

State representation Each agent observes the current phase and advanced traffic state (Definition 11) which consists of traffic movement efficient pressure (Definition 4) and effective running vehicles (Definition 9).

Action At time $t$, each agent chooses a phase $\hat{s}$ as its action $a_{t}$, and the traffic signal will be set to phase $\hat{s}$.

Reward For Advanced-MPLight model, the reward is the pressure of the intersection, denoted by $r_{i}=-\left|P_{i}\right|$. The agent tries to stabilize the queues in the system by

```
Algorithm 2 Advanced-XLight
Parameter: Current phase time \(t\), minimum action duration
\(t_{\text {duration }}\)
    for (time-step) do
        \(t=t+1\);
        if \(t=t_{\text {duration }}\) then
            Get \(A T S\) by equation (8) for each intersection;
            Set the phase by \(X\) RL model;
            \(t=0\);
        end if
    end for
```

maximizing the reward. For the Advanced-CoLight model, the reward is the total queue length of the intersection, $r_{i}=$ $-\sum q\left(l^{\prime}\right), l^{\prime} \in \mathcal{L}_{i}^{i n}$. The Advanced-CoLight agent tries to minimize the queue length of the system.

The Advanced-XLight is updated by the Bellman Equation:

$$
Q\left(s_{t}, a_{t}\right)=R\left(s_{r}, a_{t}\right)+\gamma \max Q\left(s_{t+1}, a_{t+1}\right)
$$

## 5. Experiment

We conduct experiments on six real-world datasets to evaluate our proposed methods, especially the performance of Advanced-MP and the importance of ATS in TSC.

### 5.1. Experiment Settings

We conduct experiments on CityFlow (Zhang et al., 2019) ${ }^{2}$, a simulator that supports large-scale traffic signal control. The simulator provides the state to the agent and receives the phase signal settings. Each green signal is followed by a three-second yellow signal and two-second all red time to prepare the transition.

The traffic dataset consists of the road network data and traffic flow data. The road network data describes the traffic road links, traffic movements, and corresponding signal settings. In the traffic flow dataset, each vehicle is described as $(t, u)$ where $t$ is time, $u$ is the pre-planned route, and $u$ is a set of roads located on the road network from the origin location to the destination.

In multi-intersection TSC, the phase number and minimum action duration are important hyper-parameters and should be set as the same before conducting baseline. We set the phase number as four and minimum action duration as 15second, the same as traffic signal settings from EfficientMP (Wu et al., 2021b).

[^1]
### 5.2 Datasets

We use six real-world traffic datasets ${ }^{3}$ in experiments.
JiNan datasets: The road network has $12(3 \times 4)$ intersections. Each intersection is four-way, with two 400-meter(East-West) long road segments and two 800meter(South-North)long road segments. There are three traffic flow datasets under this traffic road network dataset.

HangZhou datasets: The road network has 16 (4 × 4) intersections. Each intersection is four-way, with two 800-meter(East-West) long road segments and two 600meter(South-North)long road segments. There are two traffic flow datasets under this traffic road network dataset.

New York dataset: The road network has 192 (28 × 7) intersections. Each intersection is four-way, with two 300meter(East-West) long road segments and two 300-meter (South-North) long road segments. There are only one traffic flow dataset under this traffic road network dataset.

These traffic datasets are not only different from the perspectives of traffic road network, but also the arrival patterns.

### 5.3. Evaluation Metrics

Following the existing studies (Wei et al., 2019c), we use the average travel time to evaluate the performance of different models for traffic signal control. It calculates the average travel time of all the vehicles spent between entering and leaving the traffic network (in seconds), which is the most frequently used measure of performance to control traffic signals (Zheng et al., 2019; Wei et al., 2019b).

### 5.4. Compared Methods

We compare our methods with the following baseline methods, including traditional traffic and RL methods. All the RL methods are trained with the same hyper-parameters (learning rate, replay buffer size, sample size). Each episode is a 60-minute simulation, and we adopt results as the average of the last ten testing episodes. The final report result is the average of three independent results.

Traditional Methods:

- Fixed-Time (Koonce \& Rodegerdts, 2008): a policy gives a fixed cycle length with a predefined phase split among all the phases.
- Max-Pressure (Varaiya, 2013): the max pressure control selects the phase that has the maximum pressure.
- Efficient-MP (Wu et al., 2021b): it selects the phase with the maximum efficient pressure. It is a
[^2]Table 2. Performance (the average travel time in seconds) comparison of different methods evaluated on JiNan, HangZhou and New York real-world datasets (the smaller the better).
| Method | JiNan |  |  | HangZhou |  | New York |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1 | 2 | 3 | 1 | 2 | 1 |
| FixedTime | 428.11 | 368.77 | 383.01 | 495.57 | 406.65 | 1507.12 |
| MaxPressure | 273.96 | 245.38 | 245.81 | 288.54 | 348.98 | 1179.55 |
| Efficient-MP | 269.87 | 239.75 | 240.03 | 284.44 | 327.62 | 1122.00 |
| MPLight | 297.46 | 270.05 | 276.15 | 314.60 | 357.61 | 1321.40 |
| CoLight | 272.06 | 252.44 | 249.56 | 297.02 | 347.27 | 1065.64 |
| AttendLight | 277.53 | 250.29 | 248.82 | 293.89 | 345.72 | 1586.09 |
| PRGLight | 291.27 | 257.52 | 261.74 | 301.06 | 369.98 | 1283.37 |
| Efficient-MPLight | 261.81 | 241.35 | 238.80 | 284.49 | 321.08 | 1301.83 |
| Efficient-CoLight | 256.84 | 239.58 | 236.72 | 282.07 | 324.27 | 1032.11 |
| Advanced-MP | 253.61 | 238.62 | 235.21 | 279.47 | 318.67 | 1060.41 |
| Advanced-MPLight | 251.29 | 234.78 | 231.76 | 273.26 | 312.68 | 1198.64 |
| Advanced-CoLight | 245.73 | 232.63 | 229.01 | 270.45 | 310.74 | 970.05 |


SOTA method that has superior performance than MP-Light (Chen et al., 2020).

RL Methods:

- MPLight (Chen et al., 2020): using FRAP (Zheng et al., 2019) as the base model, and introduces pressure into the state and reward design.
- CoLight (Wei et al., 2019b): using graph attention network to realize intersection cooperation.
- AttendLight (Oroojlooy et al., 2020): using attention mechanism (Vaswani et al., 2017) to construct phase feature and predict phase transition probability.
- PRGLight (Zhao et al., 2021): using graph neural network to predict traffic state and adjusts the phase duration according to the currently observed traffic state and predicted state.
- Efficient-MPLight (Wu et al., 2021b): FRAP (Zheng et al., 2019) based model, using current phase and efficient traffic movement pressure as observation, intersection pressure as reward.
- Efficient-CoLight (Wu et al., 2021b): CoLight based model, using current phase and efficient traffic movement pressure as observation, intersection queue length as reward. It is the SOTA RL method.

### 5.5. Results

### 5.5.1. Weight setting

Various trials and testings are needed to get an appropriate $W_{1}$ for a particular action duration. From our experiences (as shown in Figure 2), the demand will need a higher weight with a smaller action duration, mainly for two reasons: (1) The time waste of phase transition (yellow time and allred time) should be considered. The wasted time is fixed. Smaller action duration will potentially cause more frequent transition and more wasted time. (2) The smaller action duration will use a shorter efficient range (Definition 8), leading to a smaller value of traffic demand. Therefore the weight should set a higher value. In other words, we should give a higher weight for demand with a small action duration and a lower one with a large action duration.

![](https://cdn.mathpix.com/cropped/26a5aa16-3714-4eeb-bd6d-caaeddfacea0-07.jpg?height=457&width=781&top_left_y=1602&top_left_x=1086)
Figure 2. The performance of Advanced-MP under different weight $W_{1}$.

### 5.5.2. Overall Performance

Table 2 reports our experimental results under JiNan, HangZhou and New York real-world datasets with respect to the average travel time. We have the following findings:
(1) Our proposed Advanced-MP consistently outperforms all other previous methods. With a well-designed weight $W_{1}$, Advanced-MP can outperform the SOTA RL method: Efficient-CoLight in JiNan and HangZhou datasets, and its performance is almost the same with Efficient-CoLight in the New York dataset. Advanced-MP demonstrates the efficiency and adaptiveness of transportation methods. Furthermore, compared to RL-based methods, Advanced-MP is easier to deploy because Advanced-MP only requires action duration and weight, and does not need intensive training.
(2) Our proposed Advanced-CoLight outperforms all other methods. Integrating AST with the RL-based approaches brings excellent improvements. The performance of our RL-based algorithm (Advanced-CoLight) is improved by 13.54\% and 6.01\% from the previous SOTA methods, Efficient-MP and Efficient-CoLight, respectively.

### 5.5.3. Variation with action duration

Action duration (also considered as minimum phase duration, $t_{\text {duration }}$ ) is an essential hyper-parameter, and it influences the control performance of both transportation and RL-based methods. To prove that our proposed methods have a better performance under different action duration, experiments under different action duration are also conducted.

Figure 3 reports the model performance on JiNan and HangZhou datasets under different action duration.

The performance of Advanced-MP gets a better control with a smaller action duration (except at $H a n g Z h o u_{2}$ ). This is in tune with the fact that it can be regarded as an approximation of optimal MP, which sets optimal phase duration all the time. The Advanced-MP can estimate optimal MP more accurately with a smaller phase duration because the controller can update traffic state more frequently and make more precise decisions.

We find that: (1) Phase duration has a great influence on the model performance. All the methods have different model performances under different action durations. (2) Our proposed Advanced-MP outperforms the previous SOTA methods Efficient-CoLight over different action durations. Advanced-MP is more powerful than others. (3) Our proposed Advanced-MPLight and Advanced-CoLight perform better than the previous SOTA methods. Integrating traffic demand truly brings efficient improvement.

### 5.5.4. Effective observation

Comprehensive experiments are conducted to address the importance of effective range and running vehicles. Advanced-CoLight and Advanced-MPLight are evaluated under the three different state configurations with different observations. It differs from getting the number of running

![](https://cdn.mathpix.com/cropped/26a5aa16-3714-4eeb-bd6d-caaeddfacea0-08.jpg?height=436&width=791&top_left_y=236&top_left_x=1074)
Figure 3. Model performance under different action duration, the smaller the better.

vehicles near the intersection: (1) In Config1, the current phase, traffic movement pressure, and the number of running vehicles in the incoming lanes within 100 meters near the intersection are used as the state representation; (2) In Config2, the current phase, traffic movement pressure, and the number of running vehicles in the incoming lanes within 200 meters near the intersection are used as the state representation; (3) In Config3, the current phase, traffic movement pressure, and the number of all the running vehicles in each entering lane are used as the state representation; (4) In Default, the current phase, traffic movement pressure, and the number of effective running vehicles are used as the state representation. The model performances are compared with Default to evaluate the importance of effective range.

![](https://cdn.mathpix.com/cropped/26a5aa16-3714-4eeb-bd6d-caaeddfacea0-08.jpg?height=335&width=784&top_left_y=1512&top_left_x=1081)
Figure 4. Model performance under different state representation

Figure 4 reports the model performance under different state configurations of observation range. We find that (1) the observation range of running vehicles significantly influences the model performance. The performance is the best under the Default configuration. (2) A model cannot perform better with more complex observations. Compared to Efficient-MPLight and Efficient-CoLight (EfficientMPLight and Efficient-CoLight use current phase and traffic movement pressure as the state representation), the model gets worse performance under Config3 with an additional observation of the running vehicles.

Therefore, the effective observation of running vehicles is essential for model improvement. And the excellent performance of Advanced-CoLight and Advanced-MPLight should attribute to effective observation rather than more observations.

### 5.5.5. Model Generalization

To evaluate the generalization of Advanced-XLight, we choose Advanced-MPLight while Advanced-CoLight has a limited capacity of transferability due to the influence of traffic network topologies. We train Advanced-MPLight on JiNan and HangZhou datasets and transfer it to other datasets.

The transfer performance is denoted as an average travel time ratio: $t_{\text {transfer }} / t_{\text {train }}$, where $t_{\text {transfer }}$ and $t_{\text {train }}$ are the average travel time of transfer and direct training respectively. The smaller of $t_{\text {transfer }} / t_{\text {train }}$, the better of the model transferability. Figure 5 reports the model transferability of Advanced-MPLight on all the datasets. The closer the average travel time ratio is to one (red dashed line), the less degradation through the model transfer. The average travel time ratio in New York is smaller than one, indicating that we can get better performance through transferring on it than direct training. As is shown in Figure 5, Advanced-MPLight has high transfer performance over all the datasets, indicating that the model generalization of Advanced-MPLight is of great significance. The results of model generalization indicate that Advanced-MPLight does not have an over-fitting problem in the RL training.

![](https://cdn.mathpix.com/cropped/26a5aa16-3714-4eeb-bd6d-caaeddfacea0-09.jpg?height=350&width=782&top_left_y=1540&top_left_x=208)
Figure 5. The average travel time of transfer divided by average travel time of direct training. The error bars represent 95\% confident interval for average travel time ratio.

## 6. Conclusion

This paper proposes a novel method called Advanced-MP, based on MP and SOTL, and designs an advanced traffic state (ATS) for the traffic movement representation with a pressure of queuing and demand of running for vehicles. Experiments results on the large-scale road networks with hundreds of traffic signals show that our ATS expresses more information for traffic state and boosts the performance of TSC methods.

In the future, we will analyze more traffic factors and provide a more precise traffic state representation to further optimize the TSC methods.

## Acknowledgements

This work is supported by the National Natural Science Foundation of China (Grant Nos. 61673150, 11622538). We acknowledge the Science Strength Promotion Programme of UESTC, Chengdu.

## References

Chen, C., Wei, H., Xu, N., Zheng, G., Yang, M., Xiong, Y., Xu, K., and Li, Z. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, pp. 3414-3421, 2020.

Cools, S.-B., Gershenson, C., and D'Hooghe, B. Selforganizing traffic lights: A realistic simulation. In Advances in applied self-organizing systems, pp. 45-55. Springer, 2013.

Gershenson, C. Self-organizing traffic lights. arXiv preprint nlin/0411066, 2004.

Gershenson, C. Self-organizing urban transportation systems. In Complexity Theories of Cities Have Come of Age, pp. 269-279. Springer, 2012.

Gregoire, J., Frazzoli, E., de La Fortelle, A., and Wongpiromsarn, T. Back-pressure traffic signal control with unknown routing rates. IFAC Proceedings Volumes, 47 (3):11332-11337, 2014a.

Gregoire, J., Qian, X., Frazzoli, E., De La Fortelle, A., and Wongpiromsarn, T. Capacity-aware backpressure traffic signal control. IEEE Transactions on Control of Network Systems, 2(2):164-173, 2014b.

Hunt, P., Robertson, D., Bretherton, R., and Royle, M. C. The scoot on-line traffic signal optimisation technique. Traffic Engineering \& Control, 23(4), 1982.

Koonce, P. and Rodegerdts, L. Traffic signal timing manual. Technical report, United States. Federal Highway Administration, 2008.

Kouvelas, A., Lioris, J., Fayazi, S. A., and Varaiya, P. Maximum pressure controller for stabilizing queues in signalized arterial networks. Transportation Research Record, 2421(1):133-141, 2014.

Le, T., Kovács, P., Walton, N., Vu, H. L., Andrew, L. L., and Hoogendoorn, S. S. Decentralized signal control for urban road networks. Transportation Research Part C: Emerging Technologies, 58:431-450, 2015.

Levin, M. W., Hu, J., and Odell, M. Max-pressure signal control with cyclical phase structure. Transportation Research Part C: Emerging Technologies, 120:102828, 2020.

Lowrie, P. Scats: A traffic responsive method of controlling urban traffic control. Roads and Traffic Authority, 1992.

Oroojlooy, A., Nazari, M., Hajinezhad, D., and Silva, J. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. Advances in Neural Information Processing Systems, 33:4079-4090, 2020.

Tassiulas, L. and Ephremides, A. Stability properties of constrained queueing systems and scheduling policies for maximum throughput in multihop radio networks. In 29th IEEE Conference on Decision and Control, pp. 2130-2132. IEEE, 1990.

Van der Pol, E. and Oliehoek, F. A. Coordinated deep reinforcement learners for traffic light control. Proceedings of Learning, Inference and Control of Multi-Agent Systems (at NIPS 2016), 2016.

Varaiya, P. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36:177-195, 11 2013. doi: 10.1016/j.trc. 2013.08.014.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. Attention is all you need. Advances in neural information processing systems, 30, 2017.

Veličković, P., Cucurull, G., Casanova, A., Romero, A., Lio, P., and Bengio, Y. Graph attention networks. arXiv preprint arXiv:1710.10903, 2017.

Wei, H., Chen, C., Zheng, G., Wu, K., Gayah, V., Xu, K., and Li, Z. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pp. 1290-1298, 2019a.

Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., Zhang, W., Zhu, Y., Xu, K., and Li, Z. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pp. 1913-1922, 2019b.

Wei, H., Zheng, G., Gayah, V., and Li, Z. A survey on traffic signal control methods. arXiv preprint arXiv:1904.08117, 2019c.

Wongpiromsarn, T., Uthaicharoenpong, T., Wang, Y., Frazzoli, E., and Wang, D. Distributed traffic signal control for maximum network throughput. In 2012 15th international IEEE conference on intelligent transportation systems, pp. 588-595. IEEE, 2012.

Wu, J., Wang, Y., Du, B., Wu, Q., Zhai, Y., Shen, J., Zhou, L., Cai, C., Wei, W., and Zhou, Q. The bounds of improvements toward real-time forecast of multi-scenario train delays. IEEE Transactions on Intelligent Transportation Systems, pp. 1-12, 2021a.

Wu, Q., Zhang, L., Shen, J., Lü, L., Du, B., and Wu, J. Efficient pressure: Improving efficiency for signalized intersections, 2021b.

Zhang, H., Feng, S., Liu, C., Ding, Y., Zhu, Y., Zhou, Z., Zhang, W., Yu, Y., Jin, H., and Li, Z. Cityflow: A multiagent reinforcement learning environment for large scale city traffic scenario. In The World Wide Web Conference, pp. 3620-3624, 2019.

Zhao, C., Hu, X., and Wang, G. PRGLight: A novel traffic light control framework with pressure-basedreinforcement learning and graph neural network. In IJCAI 2021 Reinforcement Learning for Intelligent Transportation Systems (RLAITS) Workshop, Virtual, Aug. 2021.

Zheng, G., Xiong, Y., Zang, X., Feng, J., Wei, H., Zhang, H., Li, Y., Xu, K., and Li, Z. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pp. 1963-1972, 2019.


[^0]:    *Equal contribution ${ }^{1}$ School of Life Sciences, Lanzhou University, Lanzhou 730000, China ${ }^{2}$ Institute of Fundamental and Frontier Sciences, University of Electronic Science and Technology of China, Chengdu 611731, China ${ }^{3}$ School of Computing and Information Technology, University of Wollongong, Wollongong, Australia ${ }^{4}$ SMART Infrastructure Facility, University of Wollongong, Wollongong, Australia ${ }^{5}$ School of Information Engineering, Jiangxi University of Science and Technology. Correspondence to: Qiang Wu [qiang.wu@uestc.edu.cn](mailto:qiang.wu@uestc.edu.cn).

    Proceedings of the $39{ }^{\text {th }}$ International Conference on Machine Learning, Baltimore, Maryland, USA, PMLR 162, 2022. Copyright 2022 by the author(s).
    ${ }^{1}$ https://github.com/LiangZhang1996/Advancd_XLight

[^1]:    ${ }^{2}$ https://cityflow-project.github.io

[^2]:    ${ }^{3}$ https://traffic-signal-control.github.io

