# DynLight: Realize dynamic phase duration with multi-level traffic signal control 

Liang Zhang ${ }^{1}$, Shubin Xie ${ }^{1}$, Jiangming Deng ${ }^{1 *}$<br>${ }^{1}$ College of Ecology, Lanzhou University, Lanzhou 730000, China


#### Abstract

Adopting reinforcement learning (RL) for traffic signal control (TSC) is increasingly popular, and RL has become a promising solution for traffic signal control. However, several challenges still need to be overcome. Firstly, most RL methods use fixed action duration and select the green phase for the next state, which makes the phase duration less dynamic and flexible. Secondly, the phase sequence of RL methods can be arbitrary, affecting the real-world deployment which may require a cyclical phase structure. Lastly, the average travel time and throughput are not fair metrics to evaluate TSC performance. To address these challenges, we propose a multilevel traffic signal control framework, DynLight, which uses an optimization method Max-QueueLength (M-QL) to determine the phase and uses a deep Q-network to determine the duration of the corresponding phase. Based on DynLight, we further propose DynLight-C which adopts a well-trained deep Q-network of DynLight and replace M-QL with a cyclical control policy that actuates a set of phases in fixed cyclical order to realize cyclical phase structure. Comprehensive experiments on multiple real-world datasets demonstrate that DynLight achieves a new state-of-the-art. Furthermore, the deep Q-network of DynLight can learn well on determining the phase duration and DynLight-C demonstrates high performance for deployment.


Keywords: traffic signal control, reinforcement learning, multi-level control, cyclical phase structure, real-world deployment

## 1 Introduction

Signalized intersections are one of the commonest types in urban environments, and traffic signal control (TSC) plays an important role in urban traffic management. Nowadays, using reinforcement learning (RL) (Sutton and Barto 2018) for traffic signal control is increasingly popular. RL-based methods can learn directly through trail-and-errors without the strict assumptions in traditional methods. MP-Light (Chen et al. 2020) and CoLight (Wei et al. 2019b) have demonstrated superior performance and capacity for large-scale TSC. Efficient-XLight (Wu et al. 2021) and QL-XLight (Zhang, Wu, and Deng 2021) adopt more effective state representations to further improve the control performance. AttendLight (Oroojlooy et al. 2020) develops a universal model to handle different topologies of intersections.

[^0]RL-based methods have become a promising solution for adapting traffic signal control.

Considering the control logic, most RL-based TSC methods (such as MPLight (Chen et al. 2020), CoLight (Wei et al. 2019b), Efficient-XLight (Wu et al. 2021), and Attend-Light (Oroojlooy et al. 2020)) use fixed action duration and select the green phase for the next state. Such a control logic is the same as in most games (such as Atari games (Mnih et al. 2013)), which are designed for people to play with. Under this control logic, the duration of each phase cannot adapt to dynamic traffic conditions, and the capability of RL methods is strongly limited. Moreover, Efficient-XLight (Wu et al. 2021) and QL-Light (Zhang, Wu, and Deng 2021) have demonstrated that the action duration can significantly influence the model performance.

In several studies, the RL agent can change the duration of green lights to adapt to the changing traffic flow (Liang et al. 2019; Chenguang, Xiaorong, and Gang 2021; Zhao et al. 2022), but they are not flexible enough as expected. In (Liang et al. 2019), the duration of one and only one phase in the next cycle is the current duration added or subtracted by 5 seconds. In the multi-intersection scenario, PRGLight (Chenguang, Xiaorong, and Gang 2021) and IP-DALight (Zhao et al. 2022) change the phase duration for all the intersections rather than set different phase duration for each intersection. Realizing dynamic phase duration according to real-time traffic for different intersections is needed.

Although RL-based TSC methods develop rapidly, most have limited capacity for deployment in the real world. A major obstacle to implementation in practice is the noncyclical phase actuation, which can actuate any phase in any sequence. Specifically, drivers prefer a cyclical phase structure for traffic signals. This arbitrary phase selection can be confusing for travelers expecting regular signal patterns and is therefore unacceptable for some city traffic engineers. Although a non-cyclical phase selection may improve throughput, its limitations include potentially unbounded waiting times and the appearance of phases being "skipped" for waiting drivers. Also, some intersections require additional conditional phase orders such as go-straight must follows turn left with the existence of a waiting area (Ma et al. 2017). Few RL methods support cyclical phase structure.

Considering the evaluation metric, average travel time and throughput are the most used to evaluate TSC perfor-
mance (Wei et al. 2019b c). However, average travel time and throughput are not fair. The throughput is also influenced by the vehicle travel pattern except for the control methods. For example, if few vehicles enter the traffic network in the final period and cannot pass through, then the throughput may all be the same under different methods. The average travel time is influenced by the throughput because it calculates the average travel time of throughput. However, the throughput is different under different control methods, and the calculation of average travel time is not fair. In this way, average travel time and throughput can evaluate which method is better, but cannot explain one method "how" better than another.

In summary, there are still some challenges for TSC:

- Most RL methods use fixed action duration and the phase duration cannot adapt to changing traffic flow, which is not dynamic and flexible.
- Most RL methods have limited capacity to be deployed in the real world when the phase order is determined in a cyclical order. In addition, most RL also cannot be modified for a cyclical phase structure.
- Average travel time and throughput are not fair metrics to evaluate model performance, a true fair metric is needed.

To address these challenges, we develop a multi-level traffic signal control framework DynLight that determines the phase in the first stage and determine the corresponding phase duration in the last stage. With DynLight well trained, the phase selection policy can be replaced to realize cyclical phase actuation, and further be capable of real-world deployment. Finally, we rethink average travel time and throughput and propose adjusted average travel time that extends the testing time to ensure all the vehicles can pass through. All the methods in this article use adjusted average travel time for comparison.

## 2 Related work

### 2.1 Traditional methods for TSC

Traditional methods heavily rely on hand-crafted traffic signal plans or rules. FixedTime (Koonce and Rodegerdts 2008) control requires pre-timed cycle length, fixed phase sequence, and phase split. Actuated control (Cools, Gershenson, and D'Hooghe 2013) triggers traffic signals according to pre-defined rules and real-time traffic data. Adaptive control (Lowrie 1992; Hunt et al. 1982) decides a set of traffic plans and chooses one that is optimal for the current traffic situation based on traffic volume from loop sensors.

Optimization based control (Varaiya 2013) formulate traffic signal control as an optimization problem under a particular traffic model and determines the traffic signal according to observed traffic data. Recently, some optimization based methods such as MaxPressure (Varaiya 2013), Efficient-MaxPressure (Wu et al. 2021), and Max-QueueLength (Zhang, Wu, and Deng 2021) support multiintersection TSC and have demonstrated superior performance than RL methods (such as MPLight (Chen et al. 2020) and FRAP (Zheng et al. 2019a)).

### 2.2 RL based methods

RL methods improve the TSC performance mainly in three ways: (1) design an effective state and reward; (2) develop a new network structure; (3) introduce advanced RL techniques. LIT (Zheng et al. 2019b) introduces a very simple state and reward design and gets significant performance improvement from IntelliLight (Wei et al. 2018). PressLight (Wei et al. 2019a) introduces pressure into state and reward design and gets significant improvement from LIT and IntelliLight. Efficient-XLight (Wu et al. 2021) rethinks the calculation of pressure and introduce efficient pressure as an effective state representation, improving the control performance of MPLight (Chen et al. 2020) and CoLight (Wei et al. 2019b). QL-XLight (Zhang, Wu, and Deng 2021) rethinks queue length and uses it both as state and reward, getting improvement from CoLight (Wei et al. 2019b). FRAP (Zheng et al. 2019a) develops a special network structure to construct phase features and capture phase competition relations. CoLight (Wei et al. 2019b) adopts a graph attention network (Veličković et al. 2017) to realize intersection cooperation. AttendLight (Oroojlooy et al. 2020) adopts the attention network to handle the different topologies of intersections. DemoLight (Xiong et al. 2019) introduces imitation learning (Ho and Ermon 2016), HiLight (Xu et al. 2021) adopts hierarchical RL (Kulkarni et al. 2016), and MetaLight (Zang et al. 2020) introduces meta-learning (Finn, Abbeel, and Levine 2017).

### 2.3 Dynamic phase duration and cycle traffic control

Most RL methods use fixed action duration (denoted as $\left.t_{\text {duration }}\right)$ and select the green phase for the next state. Under this circumstance, the duration of each phase can only be multiple of the fixed $t_{\text {duration }}$ and can't realize dynamic duration. Several studies can realize dynamic traffic light duration but are not adaptive and flexible enough. Liang et al. (Liang et al. 2019) develop a model that can change the duration of a traffic light in a cycle control, but the duration of one and only one phase in the next cycle is the current duration added or subtracted by 5 seconds. IP-DALight (Zhao et al. 2022) dynamically adjusts the phase duration according to the real-time traffic condition. PRGLight (Chenguang, Xiaorong, and Gang 2021) uses dynamic phase duration according to real-time traffic state and predicted traffic state. However, both IPDALight and PRGLight apply the same duration for all the intersections in the multiintersection scenario which ignores the difference in intersections and lacks flexiblility. Moreover, the reported performance of IPDALight and PRGLight cannot outperform AttentionLight (Zhang, Wu, and Deng 2021).

There are several studies that concentrate on cycle traffic signal control in the traditional TSC field (Le et al. 2015; Levin, Hu, and Odell 2020). However, in RL based TSC field, few studies concentrated on cycle traffic control (Liang et al. 2019) due to the performance limitation.

## 3 Preliminary

In this paper, we consider multi-intersection TSC, in which each intersection is controlled by an RL agent. Agent $i$ views the environment as its observation and takes an action to control the signal of intersection $i$. The goal of the agent $i$ is to take an optimal action to maximize its cumulative reward. To illustrate the definitions clearly, we use the intersection of four approaches as an example.

![](https://cdn.mathpix.com/cropped/692d56a5-fbe3-42a2-8d74-4e202659779d-3.jpg?height=801&width=783&top_left_y=550&top_left_x=199)
Figure 1: Illustration of a traffic network.

Traffic network The traffic network is described as a directed graph in which nodes represent intersections and edges represent roads. Each road consists of several lanes, which are the basic unit of vehicle movement and determines the way each vehicle passes through an intersection, such as turning left, going straight, and turning right. An incoming lane is where vehicles enter the intersection, and an outgoing lane is where vehicles leave the intersection. We denote the set of incoming lanes and outgoing lanes of intersection $i$ as $\mathcal{L}_{i}^{i n}$ and $\mathcal{L}_{i}^{i n}$ respectively.
Traffic movements Each traffic movement is defined as traffic traveling across an intersection towards a certain direction, i.e., left, straight, and right. According to the traffic rules of some countries, vehicles that turn right can pass regardless of the signal but must stop at a red light. As shown in Figure 1, each intersection has twelve traffic movements and eight of which are used to construct signal phases.

Signal phase Each signal phase is a set of permitted traffic movements, denoted by $d$, and $\mathcal{D}_{i}$ denotes the set of all the phases at intersection $i$. As shown in Figure 1, twelve traffic movements can be organized into four phases(d) or eights phases (e). We use a four-tuple $\langle A, B\langle C, D\rangle$ to denote 4-phase, and a eight-tuple $<A, B<C, D, E, F, G, H>$ to denote 8-phase.

Phase duration The duration of each phase is the time that the phase spends in the green signal, denoted by $t_{\text {duration }}$. It also represents the action duration of some RL agents.

State representation State representations of each intersection are lane-based, such as number of vehicles(denoted as $x(l), l \in \mathcal{L}_{i}^{i n}$ ) and queue length(denoted as $q(l), l \in \mathcal{L}_{i}^{i n}$ ). Traffic movement pressure is the difference of average queue length between upstream and downstream, which is calculated by above-mentioned queue length.

Table 1: Summary of notation
| Notation | Meaning |
| :--- | :--- |
| $\mathcal{L}_{i}^{\text {2 } n}$ | set of incoming lanes of intersection $i$ |
| $\mathcal{L}_{i}^{\text {out }}$ | set of exiting lanes of intersection $i$ |
| $l, m, k$ | lanes |
| $d$ | a signal phase |
| $\mathcal{D}_{i}$ | set of all phases at intersection $i$ |
| $x(l)$ | number of vehicles on lane $l$ |
| $q(l)$ | queue length on lane $l$ |


## 4 Method

In this section, we first propose a multi-level traffic signal control framework DynLight which divides the TSC into two levels: phase selection and duration selection. The state, action, reward, and network design of DynLight are further described in detail. Next, we develop a model with a cyclical phase structure that is suitable for deployment based on DynLight. Finally, we develop the adjusted average time as a fair evaluation metric.

### 4.1 Multi-level traffic signal control

We divided the progress of traffic signal control into two levels: phase selection and duration selection. Phase selection and duration selection are also called phase action and duration action of each agent. In the stage of phase selection, a phase $\hat{d}$ is determined to be actuated according to the traffic condition. In the stage of duration selection, a phase duration $\hat{t}$ is further determined for phase $\hat{t}_{\text {duration }}$ according to the traffic condition. We refer to the multi-level traffic signal control framework as DynLight. The DynLight is formally summarized in Algorithm 1.

### 4.2 Network design of DynLight

DynLight consists of two complete control approaches: phase selection and duration selection. The phase selection is realized with an optimization method: Max-QueueLenght (M-QL) (Zhang, Wu, and Deng 2021), which selects the phase with the maximum queue length. The duration selection is realized with a deep Q-network (Mnih et al. 2015) which outputs the Q-values of each duration action. Before designing the network of DynLight, we first fully describe the state, action, and reward.

- State. The queue length on each entering lane is used for M-QL to determine the phase. The number of vehicles on each segment of incoming lanes $x(l)_{k}, k=1,2,3,4$
```
Algorithm 1: DynLight
Parameters: Intersection number \(n\); current phase at inter-
```

section $i \hat{d}^{i}$; duration of phase $\hat{d}^{i} \hat{t}_{\text {duration }}^{i}$;current phase time at intersection $i$ hatt ${ }^{i}$.

```
    for (time step) do
        for \(i=1: n\) do
            Select phase \(\hat{d}_{i}\) for intersection \(i\);
            Select duration \(\hat{t}_{\text {duration }}^{i}\) for phase \(\hat{d}_{i}\);
        end for
        for \(\mathrm{i}=1: \mathrm{n}\) do
            \(t^{i}=t^{i}+1\)
            if \(t^{i}=\hat{t}_{\text {duration }}^{i}\) then
                Select phase \(\hat{d}_{i}\) for intersection \(i\);
                Select duration \(\hat{t}_{\text {duration }}^{i}\) for phase \(\hat{d}_{i}\);
                \(t^{i}=0\)
            end if
        end for
    end for
```

is used for duration selection. In this paper, each lane is divided into 100-meter long segments, and we denote the segment on lane $l$ nearest to the intersection as the first segment $x(l)_{1}$.

- Action. At time $t$, each agent first chooses a phase $\hat{d}$ as its phase action from action set $A$, indicating the traffic signal should be set to phase $\hat{d}$. Next, each agent chooses a duration $\hat{t}$ as the duration of $\hat{d}$, indicating the traffic signal of phase $\hat{d}$ will last $\hat{t}$. In this paper, each agent has four permissible phase actions, correspondingly four phases in Figure 1, and each agent has seven permissible duration actions, denoted as \{10, 15, 20, 25, 30, 35, 40\}.
- Reward. Negative intersection queue length is used as the reward. The reward for the agent that is controlling intersection $i$ is denoted by:
$$
r_{i}=-\sum q(l), l \in \mathcal{L}_{i}^{i n}
$$
in which $q(l)$ is the queue length at lane $l$. Intuitively, by maximizing the reward, the agent is trying to minimize the average travel time in the system. In addition, M-QL can optimize the reward.

Network design The network of DynLight mainly consists of three stages (see Figure 2):

- Phase feature selection. After the phase $\hat{d}$ is determined by M-QL, the feature of phase $\hat{d}$ will be extracted from the feature of all the phases according to the phase composition(see Figure 1 (c) and (d)).
- Feature fusion. The features of phase $\hat{d}$ are embedded and fused. In this paper, we use addition to fuse the features.
- Predict Q-values. The feature of phase $\hat{d}$ is further embedded to get Q-values. Dueling block is used to accelerate learning efficiency.

The illustration of DynLight is shown in Figure 2.

![](https://cdn.mathpix.com/cropped/692d56a5-fbe3-42a2-8d74-4e202659779d-4.jpg?height=541&width=559&top_left_y=208&top_left_x=1355)
Figure 2: Network design of DynLight.

### 4.3 Cyclical phase selection

In real-world deployment, the phase is usually required in a fixed cyclical order. To describe the cyclical phase selection, we define fixed cyclical control.

Definition 1 (Fixed Cyclical control). A policy that cyclically actuates a set of phases in order.

Due to the property of DynLight that determines the phase and duration at a different level, we can replace the M-QL with a fixed cyclical control policy that actuates the phase with a fixed cyclical order. Because the fixed phase order cannot support the optimization of reward, we cannot directly learn the RL model with the fixed cyclical phase order. Under fixed phase order, the duration action is required and highly influences the control performance.

To solve this problem, we first well train DynLight, next replacing M-QL with fixed cyclical control. We refer to DynLight with cyclical phase selection as DynLight-C.

### 4.4 Adjusted average travel time

With the problem of average travel time and throughput, we propose adjusted average travel time that extends the testing time of each episode to enable all the vehicles can pass through the traffic network. In this way, with the same throughput, the adjusted average travel time can fully evaluate the model performance.

## 5 Experiments

We conduct comprehensive experiments on CityFlow ${ }^{1}$ which is open-source and supports large-scale traffic signal control (Zhang et al. 2019). CityFlow has been wildly used by multiple RL methods such as MPLight (Chen et al. 2020), CoLight (Wei et al. 2019b), and HiLight (Xu et al. 2021). The simulator provides the environments observations to the TSC methods and executes the actions from the control methods.

[^1]
### 5.1 Datasets

Each traffic dataset consists of two parts: traffic network dataset and traffic flow dataset. The traffic network dataset describes the lanes, roads, intersections, and signal phases. The traffic flow dataset describes how vehicles travel across the network, denoted as $(t, u)$, in which $t$ is the time when the vehicle enters the traffic network, and $u$ is the predefined route from its original location to its destination. After the traffic data is fed into the simulator, each vehicle starts moving according to the pre-defined route $u$ at time $t$.

We use two groups (JiNan and HangZhou) of datasets consisting of seven(three from JiNan, two from HangZhou) real-world traffic flow datasets from China. The average arrival rate of the five datasets are different from each other as shown in Table 2.

- JiNan datasets The traffic network has 12(3 × 4) intersections. Each intersection is four-way, with two 400meter road segments (East-West) and two 800-meter road segments (South-North).
- HangZhou datasets The traffic network has $16(4 \times 4)$ intersections. Each intersection is four-way, with two 800meter road segments (East-West) and two 600-meter road segments (South-North).

Table 2: Average arrival rate of the two datasets.
| Dataset | Arrival rate(vehicles/s) |
| :--- | :--- |
| $D_{\text {JiNan }{ }_{1}}$ | 1.75 |
| $D_{\text {JiNan }_{2}}$ | 1.21 |
| $D_{\text {JiNan }_{3}}$ | 1.53 |
| $D_{H a n g Z h o u_{1}}$ | 0.83 |
| $D_{\text {Hang Zhou }_{2}}$ | 1.94 |


### 5.2 Evaluation metric

Instead of using average travel time and throughput as evaluation metrics in most studies (Zheng et al. 2019a; Wei et al. 2019b: Chen et al. 2020), we adopt adjusted average travel time in this article which is proposed to evaluate model performance.

### 5.3 Compared methods

We compare our proposed methods with the following baseline methods, including traditional and RL TSC methods. For a fair comparison, the phase number is set as four, the action interval is set as 15-second for all the baseline methods. Each episode is a 60 -minutes simulation, and we adopt one result as the average of the last ten episodes of testing. Each reported result is the average of three independent experiments.

## Traditional Methods

- FixedTime (Koonce and Rodegerdts 2008): a policy uses a fixed cycle length with pre-defined phase split among all the phases.
- Max-QueueLength (Zhang, Wu, and Deng 2021): a policy selects the phase with maximum queue length.
- Efficient-MaxPressure (Wu et al. 2021): a policy selects the phase with maximum efficient pressure.
RL Methods
- FRAP (Zheng et al. 2019a): uses a modified network to construct phase features and capture phase competition relations among all the traffic movements.
- CoLight (Wei et al. 2019b): uses a graph attention network (Veličković et al. 2017) to realize intersection cooperation and has shown superior performance in largescale TSC.
- Efficient-MPLight (Wu et al. 2021): uses FRAP (Zheng et al. 2019a) as the base model and introduces efficient pressure as an effective state representation. It has shown superior performance than FRAP (Zheng et al. 2019a) and MPLight (Chen et al. 2020).
- AttentionLight (Zhang, Wu, and Deng 2021): uses selfattention (Vaswani et al. 2017) to learn phase correlation and adopts queue length as the state and reward.

Our Proposed Methods

- DynLight: a multi-level traffic signal control method that uses M-QL for phase selection and a deep RL network for duration selection.
- DynLight-C: with well pre-trained DynLight, the M-QL is replaced with a fixed cyclical control policy to realize cyclical phase structure for real-world deployment.

### 5.4 Overall performance

Table 3 and Figure 3 demonstrate the overall performance under JiNan and HangZhou real-world datasets with respect to the adjusted average travel time.

DynLight consistently outperforms all other previous methods among JiNan and HangZhou real-world datasets. The performance difference is significant. DynLight achieves a new state-of-the-art performance for traffic signal control.

Cyclical phase structure significantly influences the model performance. The comparison of DynLight and DynLight-C indicates that phase selection is essential for traffic signal control. In addition, DynLight-C demonstrates high performance and is a promising solution for traffic signal control.

The performance of DynLight and DynLight-C demonstrates that the network of DynLight can well learn a policy to determine the phase duration. The importance of phase duration is further emphasized for traffic signal control.

### 5.5 Action study

How DynLight performs under different phase action sets and duration action sets is further studied. With the phase action set as 4-phase, the duration action sets are configured with different range and resolution:

- Config1. The duration actions are configured as $\operatorname{set}\{10,20,30,40\}$.
- Config2. The duration actions are configured as $\operatorname{set}\{10,15,20,25,30,35,40\}$.

Table 3: Overall performance comparison with respect to adjusted average travel time, the smaller the better.
| Method | JiNan |  |  | HangZhou |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1 | 2 | 3 | 1 | 2 |
| FixeTime | 585.76 | 411.63 | 465.64 | 611.65 | 834.99 |
| M-QL | 288.84 | 248.36 | 254.74 | 300.54 | 468.28 |
| Efficient-MP | 286.37 | 247.75 | 252.47 | 299.73 | 459.81 |
| FRAP | 331.97 | 272.23 | 282.67 | 326.12 | 524.32 |
| CoLight | 283.14 | 257.44 | 261.23 | 311.54 | 477.77 |
| Efficient-MPLight | 279.42 | 250.59 | 253.53 | 301.26 | 417.60 |
| AttentionLight | 270.14 | 247.16 | 250.61 | 300.22 | 417.62 |
| DynLight | 255.16 | 237.44 | 238.82 | 286.69 | 399.04 |
| DynLight-C | 293.62 | 258.06 | 269.12 | 343.99 | 465.05 |


![](https://cdn.mathpix.com/cropped/692d56a5-fbe3-42a2-8d74-4e202659779d-6.jpg?height=486&width=1699&top_left_y=726&top_left_x=215)
Figure 3: Overall performance comparison.

- Config3. The duration actions are configured as $\operatorname{set}\{10,13,16,19,22,25,28,31,34,37,40\}$.
- Config4. The duration actions are configured as $\operatorname{set}\{10,15,20\}$.
- Config5. The duration actions are configured as set\{10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60\}.

Experiments are conducted on JiNan and HangZhou datasets, and Figure 4 demonstrates the performance of DynLight under different duration action sets. The configuration of duration action significantly influences the performance of DynLight. We select set\{10, 15, 20, 25, 30, 35, 40\} as the default duration action set.

![](https://cdn.mathpix.com/cropped/692d56a5-fbe3-42a2-8d74-4e202659779d-6.jpg?height=339&width=791&top_left_y=1873&top_left_x=202)
Figure 4: Model performance under different duration action sets.

With the duration action as $\operatorname{set}\{10,15,20,25,30,35,40\}$, the phase action sets are configured as 4-phase and 8-phase. Figure 5 demonstrates the model performance under 4-phase and 8-phase. DynLight has better performance under 8-phase than 4-phase. For fair comparison in baseline, the default phase action of DynLight is set as 4-phase.

![](https://cdn.mathpix.com/cropped/692d56a5-fbe3-42a2-8d74-4e202659779d-6.jpg?height=348&width=786&top_left_y=1581&top_left_x=1130)
Figure 5: Model performance under different phase action sets.

### 5.6 State representation study

The performance of DynLight under different state representations is further studied. We choose some typically used state representations for comparison:

- Number of vehicles (NV): total number of vehicles on each entering lanes of the intersection.
- Traffic movement pressure (TMP): we adopt the traffic movement pressure from Efficient-MPLight (Wu et al.

2021) which is the difference of average queue length between upstream and downstream.
- Queue length (QL): queuing vehicle number on each entering lanes of the intersection.
- Number of vehicles under segmented roads (NV-S): the number of vehicles on each segment of incoming lanes $x(l)_{k}, k=1,2,3,4$, under which each road is divided into 100-meter long segments, and we denote the segment on lane $l$ nearest to the intersection as the first segment $x(l)_{1}$.

Figure 6 demonstrates the model performance under four state representations. DynLight performs best under NV-S. Under the framework of DynLight, the model performs better under NV than TMP and QL although TMP and QL have been considered more effective in Efficient-XLight (Wu et al. 2021) and QL-XLight (Zhang, Wu, and Deng 2021). In addition, even under NV, DynLight consistently outperforms previous methods under JiNan and HangZhou datasets. NV-S is more effective than NV under DynLight to determine an optimal phase duration. We choose NV-S as one of the default state representations.

![](https://cdn.mathpix.com/cropped/692d56a5-fbe3-42a2-8d74-4e202659779d-7.jpg?height=342&width=791&top_left_y=1048&top_left_x=204)
Figure 6: Model performance under different state representations.

### 5.7 Phase control study

As an optimization method, Efficient-MP can also be used by DynLight to determine the phase. When Efficient-MP is used, the reward is set as pressure to be consistent with Efficient-MP. With only change phase selection policy and reward, Figure 7 demonstrates the model performance under JiNan and HangZhou real-world datasets. DynLight has better performance under M-QL than Efficient-MP. We finally choose M-QL as the default phase selection policy for DynLight.

![](https://cdn.mathpix.com/cropped/692d56a5-fbe3-42a2-8d74-4e202659779d-7.jpg?height=301&width=793&top_left_y=1994&top_left_x=204)
Figure 7: DynLight performance under different phase selection policies.

### 5.8 Model generalization

Model generalization is an essential property of RL models. An idea RL model should be resilient to different traffic conditions after training in a traffic situation. In addition, the over-fitting problem is addressed by model generalization.

We train DynLight on each dataset and transfer them to other datasets. Same to the training process of baseline models, each transfer result reports the average of three independent experiments, and each experiment shows the average result of the final 10 episodes. Experiments are conducted under JiNan and HangZhou real-world datasets. The transferability of each mode that trained on dataset $i$ and transferred on dataset $j$ is calculated as follows:

$$
E_{i}^{j}=\frac{t_{\text {transfer }}^{j}}{t_{\text {train }}^{i}}-1
$$

in which $t_{\text {train }}^{i}$ represents the training result (average travel time) on datasets $i, t_{\text {transfer }}^{j}$ represents the transfer result on dataset $j$.

Figure 8 demonstrates the transferability of DynLight. DynLight can learn better at JiNan datasets than HangZhou datasets, and they all show high transferability.

| Train on <br> $\mathrm{JiNan}_{2}$ <br> $\mathrm{JiNan}_{3}$ <br> HangZhou ${ }_{1}$ <br> HangZhou ${ }_{2}$ | DynLight |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | 0 | -0.008985 | -0.003964 | -0.004232 | 0.001963 | 0.04 <br> 0.035 <br> 0.03 <br> 0.025 <br> 0.02 <br> 0.015 <br> 0.01 <br> 0.005 <br> 0 <br> -0.005 |
|  | 0.02021 | 0 | 0.007928 | -0.002116 | 0.0169 |  |
|  | 0.01114 | -0.006528 | 0 | -0.00329 | 0.01428 |  |
|  | 0.04048 | 0.009111 | 0.02494 | 0 | 0.03047 |  |
|  | 0.04421 | 0.01161 | 0.04479 | 0.0005116 | 0 |  |
|  | JiNan ${ }_{1}$ | JiNan ${ }_{2}$ | $\mathrm{JiNan}_{3}$ <br> Transfer on | HangZhou ${ }_{1}$ | HangZhou ${ }_{2}$ |  |

Figure 8: The transfer performance comparison, the smaller the better.

### 5.9 Model deployment

DynLight and DynLight-C fully consider deployment issues. If the phase is allowed in arbitrary order, DynLight shows state-of-the-art performance and high transferability. If the phases are required in cyclical order, DynLight-C supports cyclical phase structure and demonstrates superior performance than FRAP (Zheng et al. 2019a).

The demonstrated performance of DynLight and DynLight-C indicates they are promising solutions for realworld traffic signal control. The comparison of DynLight-C and FixedTime further addresses the importance of dynamic duration. As shown in Figure 9, DynLight-C significantly outperforms FixedTime among JiNan and HangZhou datasets.

## 6 Conclusion

In this paper, we rethink the logic of traffic signal control and propose multi-level traffic signal control which first select

![](https://cdn.mathpix.com/cropped/692d56a5-fbe3-42a2-8d74-4e202659779d-8.jpg?height=244&width=808&top_left_y=186&top_left_x=197)
Figure 9: Performance comparison of FixedTime and DynLight-C.

phase next select duration. The phase selection is realized by an optimization method: M-QL and the duration selection is realized by a DQN. In addition, we propose a more fair evaluation metric as adjusted average travel time and use it for model comparison. Comprehensive experiments under realworld datasets demonstrate that DynLight outperforms all the previous methods. With well pre-trained DynLight, the phase selection is replaced with a cyclical phase selection that can also demonstrate high performance. Our proposed DynLight not only achieves state-of-the-art performance but is also flexible enough for deployment. The phase duration is essential for traffic signal control.

In future research, we will consider more complex network and RL techniques for traffic signal control. More efficient state representation is also under consideration.

## 7 Acknowledgments

## References

Chen, C.; Wei, H.; Xu, N.; Zheng, G.; Yang, M.; Xiong, Y.; Xu, K.; and Li, Z. 2020. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, 3414-3421.
Chenguang, Z.; Xiaorong, H.; and Gang, W. 2021. PRG-Light: A novel traffic light control framework with Pressurebased-Reinforcement Learning and Graph Neural Network. In IJCAI 2021 Reinforcement Learning for Intelligent Transportation Systems (RLAITS) Workshop.
Cools, S.-B.; Gershenson, C.; and D'Hooghe, B. 2013. Selforganizing traffic lights: A realistic simulation. In Advances in applied self-organizing systems, 45-55. Springer.
Finn, C.; Abbeel, P.; and Levine, S. 2017. Model-agnostic meta-learning for fast adaptation of deep networks. In International conference on machine learning, 1126-1135. PMLR.

Ho, J.; and Ermon, S. 2016. Generative adversarial imitation learning. Advances in neural information processing systems, 29.
Hunt, P.; Robertson, D.; Bretherton, R.; and Royle, M. C. 1982. The SCOOT on-line traffic signal optimisation technique. Traffic Engineering \& Control, 23(4).
Koonce, P.; and Rodegerdts, L. 2008. Traffic signal timing manual. Technical report, United States. Federal Highway Administration. Kulkarni, T. D.; Narasimhan, K.; Saeedi, A.; and Tenenbaum, J. 2016. Hierarchical deep reinforcement learning: Integrating temporal abstraction and intrinsic motivation. Advances in neural information processing systems, 29.
Le, T.; Kovács, P.; Walton, N.; Vu, H. L.; Andrew, L. L.; and Hoogendoorn, S. S. 2015. Decentralized signal control for urban road networks. Transportation Research Part C: Emerging Technologies, 58: 431-450.
Levin, M. W.; Hu, J.; and Odell, M. 2020. Max-pressure signal control with cyclical phase structure. Transportation Research Part C: Emerging Technologies, 120: 102828.
Liang, X.; Du, X.; Wang, G.; and Han, Z. 2019. A deep reinforcement learning network for traffic light cycle control. IEEE Transactions on Vehicular Technology, 68(2): 1243-1253.

Lowrie, P. 1992. SCATS: A traffic responsive method of controlling urban traffic control. Roads and Traffic Authority.
Ma, W.; Liu, Y.; Zhao, J.; and Wu, N. 2017. Increasing the capacity of signalized intersections with left-turn waiting areas. Transportation Research Part A: Policy and Practice, 105: 181-196.

Mnih, V.; Kavukcuoglu, K.; Silver, D.; Graves, A.; Antonoglou, I.; Wierstra, D.; and Riedmiller, M. 2013. Playing atari with deep reinforcement learning. arXiv preprint arXiv:1312.5602.
Mnih, V.; Kavukcuoglu, K.; Silver, D.; Rusu, A. A.; Veness, J.; Bellemare, M. G.; Graves, A.; Riedmiller, M.; Fidjeland, A. K.; Ostrovski, G.; et al. 2015. Human-level control through deep reinforcement learning. nature, 518(7540): 529-533.

Oroojlooy, A.; Nazari, M.; Hajinezhad, D.; and Silva, J. 2020. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. Advances in Neural Information Processing Systems, 33: 4079-4090.
Sutton, R. S.; and Barto, A. G. 2018. Reinforcement learning: An introduction. MIT press.
Varaiya, P. 2013. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36: 177-195.
Vaswani, A.; Shazeer, N.; Parmar, N.; Uszkoreit, J.; Jones, L.; Gomez, A. N.; Kaiser, Ł.; and Polosukhin, I. 2017. Attention is all you need. Advances in neural information processing systems, 30.
Veličković, P.; Cucurull, G.; Casanova, A.; Romero, A.; Lio, P.; and Bengio, Y. 2017. Graph attention networks. arXiv preprint arXiv:1710.10903.
Wei, H.; Chen, C.; Zheng, G.; Wu, K.; Gayah, V.; Xu, K.; and Li, Z. 2019a. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 1290-1298.
Wei, H.; Xu, N.; Zhang, H.; Zheng, G.; Zang, X.; Chen, C.; Zhang, W.; Zhu, Y.; Xu, K.; and Li, Z. 2019b. Colight: Learning network-level cooperation for traffic signal
control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 1913-1922.
Wei, H.; Zheng, G.; Gayah, V.; and Li, Z. 2019c. A Survey on Traffic Signal Control Methods. arXiv preprint arXiv:1904.08117.
Wei, H.; Zheng, G.; Yao, H.; and Li, Z. 2018. Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2496-2505.
Wu, Q.; Zhang, L.; Shen, J.; Lü, L.; Du, B.; and Wu, J. 2021. Efficient Pressure: Improving efficiency for signalized intersections. arXiv:2112.02336.
Xiong, Y.; Zheng, G.; Xu, K.; and Li, Z. 2019. Learning traffic signal control from demonstrations. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2289-2292.
Xu, B.; Wang, Y.; Wang, Z.; Jia, H.; and Lu, Z. 2021. Hierarchically and Cooperatively Learning Traffic Signal Control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 35, 669-677.
Zang, X.; Yao, H.; Zheng, G.; Xu, N.; Xu, K.; and Li, Z. 2020. Metalight: Value-based meta-reinforcement learning for traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, 1153-1160.
Zhang, H.; Feng, S.; Liu, C.; Ding, Y.; Zhu, Y.; Zhou, Z.; Zhang, W.; Yu, Y.; Jin, H.; and Li, Z. 2019. Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In The World Wide Web Conference, 3620-3624.
Zhang, L.; Wu, Q.; and Deng, J. 2021. Knowledge intensive state design for traffic signal control. arXiv:2201.00006.
Zhao, W.; Ye, Y.; Ding, J.; Wang, T.; Wei, T.; and Chen, M. 2022. IPDALight: Intensity-and phase duration-aware traffic signal control based on Reinforcement Learning. Journal of Systems Architecture, 123: 102374.
Zheng, G.; Xiong, Y.; Zang, X.; Feng, J.; Wei, H.; Zhang, H.; Li, Y.; Xu, K.; and Li, Z. 2019a. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 1963-1972.
Zheng, G.; Zang, X.; Xu, N.; Wei, H.; Yu, Z.; Gayah, V.; Xu, K.; and Li, Z. 2019b. Diagnosing reinforcement learning for traffic signal control. arXiv preprint arXiv:1905.04716.


[^0]:    *Jianming Deng is the corresponding author.

[^1]:    ${ }^{1}$ http://cityflow-project.github.io

