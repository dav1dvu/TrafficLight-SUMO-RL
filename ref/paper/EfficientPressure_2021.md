# Efficient Pressure: Improving efficiency for signalized intersections 

Qiang Wu ${ }^{1}$, Liang Zhang ${ }^{2 *}$, Jun Shen ${ }^{3}$, Linyuan Lü ${ }^{1}$, Bo Du ${ }^{4}$, Jianqing Wu ${ }^{3}$<br>${ }^{1}$ Institute of Fundamental and Frontier Sciences, University of Electronic Science and Technology of China, Chengdu 611731, China<br>${ }^{2}$ School of Life Sciences, Lanzhou University, Lanzhou 730000, China<br>${ }^{3}$ School of Computing and Information Technology, University of Wollongong, Wollongong, Australia<br>${ }^{4}$ SMART Infrastructure Facility, University of Wollongong, Wollongong, Australia qiang502.wu@gmail.com, zhangliang18@lzu.edu.cn, jshen@uow.edu.au, linyuan.lv@uestc.edu.cn, bdu@uow.edu.au, jw937@uowmail.edu.au


#### Abstract

Since conventional approaches could not adapt to dynamic traffic conditions, reinforcement learning (RL) has attracted more attention to help solve the traffic signal control (TSC) problem. However, existing RL-based methods are rarely deployed considering that they are neither cost-effective in terms of computing resources nor more robust than traditional approaches, which raises a critical research question: how to construct an adaptive controller for TSC with less training and reduced complexity based on RL-based approach? To address this question, in this paper, we (1) innovatively specify the traffic movement representation as a simple but efficient pressure of vehicle queues in a traffic network, namely efficient pressure (EP); (2) build a traffic signal settings protocol, including phase duration, signal phase number and EP for TSC; (3) design a TSC approach based on the traditional max pressure (MP) approach, namely efficient max pressure (Efficient-MP) using the EP to capture the traffic state; and (4) develop a general RL-based TSC algorithm template: efficient Xlight (EfficientXLight) under EP. Through comprehensive experiments on multiple real-world datasets in our traffic signal settings' protocol for TSC, we demonstrate that efficient pressure is complementary to traditional and RL-based modeling to design better TSC methods. Our code is released on Github ${ }^{1}$.


Keywords: Signalized intersections, Reinforcement learning, Traffic signal control, Efficient pressure, Efficient-MP, Efficient XLight

## 1 Introduction

Traffic signal control (TSC) plays a vital role in alleviating traffic congestion and improving road safety and transporation efficiency. A pre-determined cycle time plan for TSC was proposed back in 1958 [Webster, 1958], which is still widely used in real traffic scenarios around the world. In

[^0]1963, a method estimated the mean and variance of the queue length in equilibrium for the phase time plan[Miller, 1963]. Typically, traffic movement was modeled as a store and forward (SF) queuing system for TSC [Mirchandani and Head, 2001]. In 2013, the max-pressure (MP) method[Varaiya, 2013] was proposed under the assumption of lanes' pressure (the difference between upstream and downstream queue length). The MP method achieved satisfactory results among traditional approaches, as it maximizes the traffic network's throughput greedily. These conventional approaches take the TSC as an optimization problem under several factors, such as vehicle arrival rate and lane capacity[Varaiya, 2013], which could model the traffic states[Rios-Torres and Malikopoulos, 2017] for TSC. However, traffic conditions are often affected by many other factors such as weather change and heterogeneous driver preferences.

Reinforcement learning (RL)[Sutton and Barto, 2018] methods have achieved outstanding results in computer games like Go and StarCraft II. There is an emerging trend of employing RL for TSC[Yau et al., 2017]. A typical RLbased approach is to model each intersection as an agent. The agent observes its traffic states (e.g., number of vehicles) and optimizes its reward (e.g., queue length) based on the feedback received from the traffic environment after it chooses an action (i.e., change the traffic signals). The advantage of RL-based methods is that they can directly learn and adjust the strategies based on the feedback from the traffic environment. Several RL-based studies, powered by deep learning (DL)[LeCun Y. and G, 2015], have shown superior performance over traditional approaches[Wei et al., 2019a; Yilmaz, 2020; Xu et al., 2021].

However, TSC is still a challenging issue considering that:

- Conventional approaches do not perform well due to a lack of capacity to adapt to dynamic traffic movements.
- RL-based methods are rarely deployed in the real TSC infrastructure due to the requirement of a long training process and significant computing resources.
- It is hard to precisely model a dynamic traffic movement.

To address these challenges, we summarize our contributions in this paper as follows:

1. We innovatively specify the traffic movement representation as a simple but efficient pressure of queue length

in a traffic network, namely efficient pressure (EP);
2. A traffic signal settings protocol is built, including phase duration, signal phase number, and EP for TSC;
3. A TSC approach is designed based on the traditional max pressure (MP) approach, namely efficient max pressure (Efficient-MP) using EP to capture the traffic state;
4. A general RL-based TSC algorithm template is developed: efficient Xlight (Efficient-XLight) under EP.
Through comprehensive experiments on multiple realworld datasets under our traffic signal settings protocol for TSC, we demonstrate that: (1) traditional MP outperforms most latest RL-based methods with similar performance as EP; (2) efficient-MP achieves a new state-of-the-art (SOTA) among all conventional and RL-based methods; and (3) the results of Efficient-XLight are also significantly improved compared to the latest RL-based approaches.

\section*{2 Related Works}

\subsection*{2.1 Conventional approaches}
In 1958, Webster et.al[Webster, 1958] proposed the fixedtime control approach, which changes signal phases according to rules predefined for signal plans. The fixed-time method mechanically controls the traffic signal without paying attention to vehicle queues, which could easily lead to unbalanced vehicle flow. However, the fixed-time method is still widely used in real TSC for its simplicity.
Feedback signal control methods set the signals according to the traffic conditions on the road. SCOOT and SCATS[Lowrie, 1990], consider the manually designed signal plans (set thresholds to determine if the signal should change) to optimize the alleviation of congestion. In the store-and-forward (SF) queuing network model[Mirchandani and Head, 2001], the traffic state is modeled as an SF vehicle queuing network. Feedback policies based on an SF model (queue measurements) are generated to control traffic signals adaptively. The max pressure (MP) control[Varaiya, 2013] was implemented at an intersection in a decentralized model. The MP approach depends on the pressure, which represents the difference of queue length between upstream and downstream, to stabilize and maximize network throughput without requiring knowledge of the external arrivals (vehicle queue demands). Thus, the MP method can automatically adapt to slow changes in traffic movement patterns, which have achieved good results among traditional methods.

\subsection*{2.2 RL-related methods}
RL-related methods are designed for different application scenarios including single intersection control[Li Li and Feiyue, 2016], and multi-intersection control[El-Tantawy et al., 2014; Rasheed et al., 2020]. In 2019, FRAP[Zheng et al., 2019] architecture for RL-based TSC, captured the competition relation between different traffic movements and achieves invariance to symmetry properties. Moreover, it leads to better solutions like (PressLight[Wei et al., 2019a], MPLight[Chen et al., 2020] and CoLight[Wei et al., 2019b], all based on FRAP) for TSC. In 2021, a hierarchical and cooperative RL method[Xu et al., 2021] to learn a high-level

### 2.3 Traffic movement representation

Most TSC methods are feedback signal control under traffic states. Traditional approaches describe traffic state with different models. The SF method[Mirchandani and Head, 2001] represents the traffic as a vehicle queuing network, while the MP approach[Varaiya, 2013] models the traffic movement as lanes' pressure. The average queue length of all the lines is used for computing pressure[Kouvelas et al., 2014]. However, there is not a precise formula to represent the traffic state. Existing RL methods differ in terms of the traffic state representation of the traffic environment. Different kinds of states (features) from traffic environment have been adopted. They include the queue length[Mannion et al., 2016], average delay [El-Tantawy et al., 2014], image features[Van der Pol and Oliehoek, 2016], number of vehicles (NV)[Wei et al., 2019b], traffic movemnt pressure (calculated with NV)[Chen et al., 2020], traffic movement pressure (calculated with queue length) (pressure-queue)[Varaiya, 2013] and travel time[Xu et al., 2021]. Moreover, various traffic signal settings like 4-phase[Wei et al., 2019a], 8-phase[Chen et al., 2020] and 5-phase[Xu et al., 2021] are used for TSC methods. To achieve adaptive TSC, effective and efficient traffic state representation and traffic signal settings could be the key, rather than complex algorithms. Therefore, in this paper, efficient pressure (EP) is designed for computing pressure and representing the state of traffic, which is expected to be effective in TSC for multiple reasons.

Firstly, according to traffic rules, drivers should keep their lanes. However, vehicles often change lanes in the middle of an intersection before entering exiting lanes without breaking traffic rules. However, this behavior is usually neglected when presenting a traffic movement state. Secondly, the actual traffic movement is the queue length difference between entering and exiting lanes rather than lane to lane. The EP can completely depict the imbalance of entering lanes and exiting lanes. At last, the public datasets we choose have the lanechanging behaviors in the middle of an intersection, which supports our EP ideas to conduct experiments.

## 3 Preliminary

### 3.1 Definition

To illustrate relevant definitions, we use a 4 -approach crossroad as a typical intersection, as shown in Figure 1 (a). Each entering road has traffic movements of turn-left, go-straight, and turn-right. Anyhow, this example can be easily generalized and extended from 4-approach crossroads to different intersection structures.

- Lane: A lane $l$ is part of a road designated to be used by a single line of vehicles.

![](https://cdn.mathpix.com/cropped/638ee62a-4db2-4465-ba95-23e5d1b02023-3.jpg?height=550&width=857&top_left_y=190&top_left_x=186)
Figure 1: Illustration of an intersection and different phases.

- Intersection: An intersection $I$ is a junction where several roads converge or cross. Each intersection has a set of entering lanes $\mathcal{L}^{\text {in }}$ and a set of exiting lanes $\mathcal{L}^{\text {out }}$.
- Traffic networks: Each traffic network is a set of intersections $\left(I_{1}, \ldots, I_{N}\right)$ connected by a set of roads $\left(\left(R_{1}, \ldots, R_{M}\right)\right)$, where $N$ is the number of intersections, $M$ is the number of roads.
- Traffic movement: A traffic movement (TM) represents vehicles traveling across an intersection from one entering lane $l$ to an exiting lane $m$, denoted as $(l, m)$. As Figure 1 (b) shows, a 4-approach intersection has twelve TMs, including four go-straight TMs, four "leftturn" TMs and four "right-turn" TMs (gray directions). According to the the traffic rules in most countries, vehicles can turn right regardless of the signal, but sometimes they need to stop at a red light. Therefore, there are usually eight adjustable TMs (\#1-\#8).
- Signal phase: Theoretically, one TM can be represented by one signal. But it is more efficient to use paired-TM (TM pairs) as a phase. A paired-TM phase $s$ is a combination of two single signals (TMs), denoted as:
$$
s=\{(l, m),(k, v)\}
$$
wherein $(l, m)$ and $(k, v)$ are two TMs with entering lane $l, k$ and exiting lane $k, v$.
As Figure 1 (c) and Figure 1 (d) shows all single signals would combine eight or four effective signal pairs settings with non-conflicting signals (8-phase: 'A' to 'H' , 4-phase: 'A' to 'D').
- Traffic movement pressure: A TM pressure is the difference of queue length between the entering lane ( $l$ ) and exiting lane $(m)$, denoted as:
$$
p(l, m)=x(l)-x(m)
$$
wherein $x(l)$ and $x(m)$ represent the queue length at lanes $l$ and $m$, respectively.
- Phase pressure: The pressure of a phase is the sum pressure of two TMs from one phase, denoted as $p(s)$ :
$$
p(s)=x(l, m)+x(k, v)
$$wherein $(l, m)$ and $(k, v)$ are two TMs of entering lanes $l, k$ and exiting lanes $k, v$, respectively. As Figure ?? shows, the pressure of $p\{(l, m),(k, v)\}$ is calculated as: $x(l, m)+x(k, v)=(4-1)+(3-5)=1$.
- Intersection pressure: The pressure of each intersection is the difference of queue length between all entering lanes $\left(\mathcal{L}_{i}^{\text {in }}\right)$ and exiting lanes $\left(m \in \mathcal{M}_{i}^{\text {out }}\right)$, denoted as:
$$
P_{i}=\sum x(l)-\sum x(m),\left(l \in \mathcal{L}_{i}^{\text {in }}, m \in \mathcal{M}_{i}^{\text {out }}\right)
$$
- Phase duration: The minimum duration for each phase signal is denoted as $t_{\text {duration }}$.

All notions are listed on Table 1.

| Notation | Description |
| :--- | :--- |
| $\mathcal{L}_{i}$ | set of lanes of intersection $i$ |
| $l, m, k, v$ | lane ( $l, k$ for incoming; $m, v$ for outgoing) |
| $(l, m)$ | a traffic movement from lane $l$ to $m$ |
| $(k, v)$ | a traffic movement from lane $k$ to $v$ |
| $x(l)$ | queue length at lane $l$ |
| $p(l, m)$ | pressure of a traffic movement $(l, m)$ |
| $s$ | phase which is a set of traffic movements |
| $P_{i}$ | pressure of intersection $i$ |
| $p(s)$ | pressure of phase $s$ |
| $t_{\text {duration }}$ | the minimum duration for each phase |
| $\hat{\mathcal{L}}^{i n}, \hat{\mathcal{M}}^{i n}$ | lanes $\hat{\mathcal{L}}^{i n}, \hat{\mathcal{K}}^{i n}$ for incoming; |
| $\hat{\mathcal{M}}^{\text {out }}, \hat{\mathcal{V}}^{\text {out }}$ | lanes $\hat{\mathcal{K}}^{\text {in }}, \hat{\mathcal{V}}^{\text {in }}$ for outgoing; |
| $\left(\hat{\mathcal{L}}^{\text {in }}, \hat{\mathcal{M}}^{\text {out }}\right)$ | An ETM from lanes $\hat{\mathcal{L}}^{\text {in }}$ to $\hat{\mathcal{M}}^{\text {out }}$ |
| $\hat{p}_{e}\left(\hat{\mathcal{L}}^{\text {in }}, \hat{\mathcal{M}}^{\text {out }}\right)$ | EP from lanes $\hat{\mathcal{L}}^{\text {in }}$ to $\hat{\mathcal{M}}^{\text {out }}$ |
| $\hat{p}_{e}\left(\hat{\mathcal{K}}^{\text {in }}, \hat{\mathcal{V}}^{\text {out }}\right)$ | EP from lanes $\hat{\mathcal{K}}^{\text {in }}$ to $\hat{\mathcal{V}}^{\text {out }}$ |
| $s_{e}$ | an efficient signal phase |
| $\hat{p}_{e}\left(s_{e}\right)$ | an EP for a phase $s_{e}$ |

Table 1: List of notations in this paper.

### 3.2 Problem description

Multi-intersection TSC optimization: Traffic network consists of intersections $\left(I_{1}, \ldots, I_{N}\right)$ and roads. Each intersection $I_{i}$ is controlled by an algorithm $A_{i}$ ( $A_{i}$ could be a traditional or RL-based method). At time step $t, A_{i}$ makes an optimal decision to choose proper signal phase $s$ after analyzing its observation of the traffic state at the intersection. In this case, the time $T$ (average travel time) that vehicles spend in the traffic network can be minimized, denoted as:

$$
\min \sum_{i=1}^{N} T_{i}^{I_{i}\left(A_{i}\right)}
$$

where $T_{i}^{I_{i}\left(A_{i}\right)}$ is the average time vehicles spending at intersection $I_{i}$ based on algorithm $A_{i}$, and $N$ is the number of intersections.

## 4 Methods

In this section, we introduce the newly proposed efficient pressure (EP), a traffic signal settings protocol, a TSC approach efficient max pressure (Efficient-MP), and a general RL-based TSC algorithm template: Efficient- $X$ Light.

### 4.1 Efficient Pressure

The pressure of an intersection is affirmative, while the pressure for traffic movement and phase is uncertain. There are several ways to compute the pressure (e.g., MPLight[Chen et al., 2020] using number of vehicles). Although traffic signal controls traffic movement rather than a lane, we find that calculating pressure from "lane to lane" to "lanes to lanes" could lead to different results and TSC effects.

Inspired by the MP control[Varaiya, 2013], which realized minimal average travel time through balancing the queue length in the network, we design a simple but efficient traffic state representation, in other words, the "lanes to lanes" way to calculate pressure, namely efficient pressure (EP).

To depict the EP precisely, multiple new concepts based on basic definitions in the section 3 are presented as follows:

- Definition 1 - Effective traffic movement. An effective traffic movement (ETM) happens when vehicles across an intersection from entering lanes to exiting lanes (as shown in Figure 2). The direction of vehicles traveling is in line with the TM defined.

![](https://cdn.mathpix.com/cropped/638ee62a-4db2-4465-ba95-23e5d1b02023-4.jpg?height=314&width=557&top_left_y=1027&top_left_x=342)
Figure 2: Illustration of "go-straight" ETM
- Definition 2 - Efficient pressure. The efficient pressure (EP) of one ETM is the difference between the average queue length on entering lanes and the average queue length on exiting lanes ( $l_{i} \in \hat{\mathcal{L}}^{\text {in }}, m_{j} \in \hat{\mathcal{M}}^{\text {out }}$ ).
$$
\hat{p}_{e}\left(\hat{\mathcal{L}}^{\text {in }}, \hat{\mathcal{M}}^{\text {out }}\right)=\frac{1}{L} \sum_{1}^{L} x\left(l_{i}\right)-\frac{1}{M} \sum_{1}^{M} x\left(m_{j}\right)
$$
where $\hat{\mathcal{L}}^{\text {in }}$ and $\hat{\mathcal{M}}^{\text {out }}\left(l_{i} \in \hat{\mathcal{L}}^{\text {in }}, m_{j} \in \hat{\mathcal{M}}^{\text {out }}\right)$ represent one ETM's upstream (entering lanes with number of $L$ ) and its downstream (exiting lanes with number of $M$ ), respectively.
As Figure 1 (a) shows, the EP from $\hat{\mathcal{L}}^{\text {in }}$ (one lane $l$ ) to $\hat{\mathcal{M}}^{\text {out }} \hat{\mathcal{L}}^{\text {in }}$ (three lanes $m_{1}, m_{2}, m_{3}$ ). The efficient pressure in this case is $3=\frac{4}{1}-\frac{1+2+0}{3}$.
- Definition 3 - Efficient signal phase. An efficient signal phase $s_{e}$ can be 8-phases or 4-phases, same as the signal phase definition, which combines two ETMs without conflicting signals. For simplicity, the direction and representation of one ETM are the same as one TM.
$$
s_{e}=\left\{\left(\hat{\mathcal{L}}^{\text {in }}, \hat{\mathcal{M}}^{\text {out }}\right),\left(\hat{\mathcal{K}}^{\text {in }}, \hat{\mathcal{V}}^{\text {out }}\right)\right\}
$$
where $\left(\hat{\mathcal{K}}^{\text {in }}, \hat{\mathcal{V}}^{\text {out }}\right)$ is the other ETM of entering lanes $\hat{K}^{\text {in }}$ and exiting lane $\hat{\mathcal{V}}^{\text {out }}$.
- Definition 4 - Phase efficient pressure. The EP of an efficient signal phase is the sum of the EP (two ETMs) from the phase, denoted as $\hat{p}_{e}(s)$ :
$$
\hat{p}_{e}\left(s_{e}\right)=\hat{p}_{e}\left(\hat{\mathcal{L}}^{\text {in }}, \hat{\mathcal{M}}^{\text {out }}\right)+\hat{p}_{e}\left(\hat{\mathcal{K}}^{\text {in }}, \hat{\mathcal{V}}^{\text {out }}\right)
$$

### 4.2 Basic protocol for TSC

Now, PressLight[Wei et al., 2019a], FRAP[Zheng et al., 2019], and CoLight[Wei et al., 2019b] have not yet depicted the specific protocol on signal duration or signal phase, which could significantly affect the final result.

We set phase duration as $t_{\text {duration }}=15$ under real-world datasets. $t_{\text {duration }}$ can be set pragmatically based on experiments upon other datasets. We aim to prove that, even with a fixed-time approach[Webster, 1958], a proper signal setting could improve TSC performance significantly. Moreover, the MP method can even outperform current RL-related method MPLight[Chen et al., 2020].

Although FRAP[Zheng et al., 2019] stated that 8-phase was better than 4-phases regarding the results during rush hour, we choose 4-phase for the signal phase after comprehensive experiments regarding average travel time. Moreover, the 4-phase setting is simple. Based on MP[Varaiya, 2013], an efficient max pressure (Efficient-MP) algorithm under EP is developed.

Our traffic signal settings is not supposed to be universal for all datasets or conditions, though it is suited for JiNan and HangZhou datasets (detail in experiments). Basic protocol for TSC should depict the phase duration and phase numbe.

### 4.3 Efficient-MP

The Efficient-MP method considers EP as a traffic state, while the other steps are the same as MP. At intersection $i$, for each phase $s_{e} \in \mathcal{S}_{i}, S_{i}$ is the set of signal phase. The pressure $\left.\hat{p}_{( } s\right)$ is calculated by equation (8), then we select the phase with maximum pressure, denoted as:

$$
\hat{s}_{e}=\arg \max \left(\hat{p_{e}}\left(s_{e}\right) \mid s_{e} \in \mathcal{S}_{i}\right)
$$

```
Algorithm 1 Efficient-MP
Parameters: Current phase time \(t\), minimum phase duration
\(t_{\text {duration }}\)
    for (time step) do
        \(t=t+1\);
        if \(t=t_{\text {duration }}\) then
            Input: Get \(\hat{p}\left(s_{e}\right)\) by equation (8) for each intersection;
            Output: Set the phase according to equation (9);
            \(t=0\);
        end if
    end for
```


### 4.4 Efficient-XLight

We develop an efficient RL-based methods template applying EP as the traffic state, namely Efficient-XLight based on different RL models reported in literature recently.

The Efficient-XLight template applies EP as traffic state and processes the original RL method, as shown in Algorithm 2. We also propose Efficient-PressLight, EfficientCoLight, and Efficient-MPLight using our Efficient-XLight
template based on the following: PressLight[Wei et al., 2019a], CoLight[Wei et al., 2019b] and MPLight[Chen et al., 2020], respectively.

```
Algorithm 2 Efficient-XLight
Parameter: Current phase time \(t\), minimum action duration
\(t_{\text {duration }}\)
    for (time step) do
        \(t=t+1\);
        if \(t=t_{\text {duration }}\) then
            Input: Get \(\hat{p}\left(s_{e}\right)\) by equation (8) for each intersection;
            Output: Set the phase by \(X\) RL model;
            \(t=0\);
        end if
    end for
```

Each agent observes the current phase and efficient pressure. At time $t$, each agent chooses a phase $\hat{s}$ as its action $a_{t}$, and the traffic signal will be set to phase $\hat{s}$. For EfficientMPLight and Efficient-PressLight model, the reward is the intersection pressure $-\left|P_{i}\right|$; For Efficient CoLight, the reward is the intersection's queue length $-\sum x(\bar{l}), \bar{l} \in \mathcal{L}_{i}^{\text {in }}$.

The Efficient-XLight is updated by the Bellman Equation:

$$
Q\left(s_{t}, a_{t}\right)=R\left(s_{r}, a_{t}\right)+\gamma \max Q\left(s_{t+1}, a_{t+1}\right)
$$

Theoretically, we could build more RL models by Efficient-XLight. However, because the code PressLight[Wei et al., 2019a], CoLight[Wei et al., 2019b] and MPLight[Chen et al., 2020] are all readily available, we implement these three first, without loss of validity of our conclusion.

## 5 Experiments

We conduct experiments on an open-source simulator CityFlow[Zhang et al., 2019], which has been widely used by multiple RL-based methods such as CoLight[Wei et al., 2019b] and MPLight[Chen et al., 2020].

### 5.1 Datasets

We use five real-world datasets in the experiments, three from JiNan and two from HangZhou in China.

- JiNan dataset: The traffic network is 3 × 4. Each intersection is set to be a 4-approach intersection, with two 400-meters (East-West) long road segments and two 800-meters (South-North) long road segments.
- HangZhou dataset: The road network is 4 × 4. Each intersection is set to be a 4-approach intersection, with two 800-meter (East-West) long road segments and two 600-meter (South-North) long road segments.

### 5.2 Evaluation metrics

Travel time of each vehicle is the time discrepancy between entering and leaving a transportation area (in seconds). The average travel time of all cars in a traffic network is the most frequently used metric to evaluate the performance of TSC.

### 5.3 Methods for Comparison

To evaluate our models, we compare our method with the following baseline approaches.

Transportation Methods:

- Fixed-Time[Webster, 1958]: a policy gives a fixed cycle length with predefined green time among all phases.
- MP[Varaiya, 2013]: the MP control selects the phase that has the maximum pressure.

RL Methods

- PressLight[Wei et al., 2019a]: the PressLight uses the current phase, number of vehicles in entering lanes, and number of vehicles in exiting lanes as traffic state, and intersection pressure as a reward.
- MPLight[Chen et al., 2020]: it uses current phase and traffic movement pressure (number of vehicles) as traffic state, and intersection pressure as a reward.
- CoLight[Wei et al., 2019b]: the CoLight uses the current phase and number of vehicles as traffic state and intersection queue length as a reward.

Our Proposed Methods

- Efficient-MP: the Efficient-MP selects the phase with the maximum efficient pressure.
- Efficient-PressLight: PressLight based model, uses the current phase, EP as a traffic state, and intersection pressure as a reward.
- Efficient-MPLight: an MPLight based model, uses current phase and EP as traffic state, and intersection pressure as a reward.
- Efficient-CoLight: CoLight based model, uses current phase and EP as traffic state, and intersection queue length as a reward.

### 5.4 Experiment settings

All the RL-related methods are trained with the same hyperparameters: learning-rate, replay buffer size, sample size. Each episode is a 60 -minute simulation, and we report one result set as the average of the last 10 episodes of testing. The final result set is the average of three independent results. According to our traffic signal protocol, we pragmatically set phase duration as $t=15$ seconds and signal phase as 4-phases after observing several experiments for all methods. Each green signal is followed by a three-second yellow signal and two-second all red time.

### 5.5 Results

Phase duration
As Figure 3 shows, TSC methods are affected by the phase duration. A unified phase duration is necessary for model comparison, and we set $t_{\text {duration }}=15$ as our and baseline methods. Moreover, we find that the traditional MP model can outperform the lasted RL approach like MPLight for a proper phase duration.

| Method | JiNan |  |  | HangZhou |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1 | 2 | 3 | 1 | 2 |
| FixedTime | 428.11(+56.27\%) | 368.77(+50.29\%) | 383.01(+55.82\%) | 495.57(+71.75\%) | 406.65(+16.53\%) |
| MP | 273.96 | 245.38 | 245.81 | 288.54 | 348.98 |
| PressLight | 314.63(+14.84\%) | 264.62(+7.84\%) | 258.12(+5.01\%) | 385.71(+33.68\%) | 458.12(+31.27\%) |
| MPLight | 297.46(+8.58\%) | 270.05(+10.06\%) | 276.15(+12.34\%) | 314.60(+9.03\%) | 357.61(+2.47\%) |
| CoLight | 272.06(-0.69\%) | 252.44(+2.88\%) | 249.56(+1.53\%) | 297.02(+2.94\%) | 347.27(-0.49\%) |
| Efficient-MP | 269.87(-1.49\%) | 239.75(-2.29\%) | 240.03(-2.35\%) | 284.44(-1.42\%) | 327.62(-6.12\%) |
| Efficient-PressLight | 278.96(+1.83\%) | 253.10(+3.15\%) | 253.16(+2.99\%) | 312.32(+8.24\%) | 414.32(+18.72\%) |
| Efficient-MPLight | 261.81(-4.43\%) | 241.35(-1.64\%) | 238.80(-2.85\%) | 284.49(-1.40\%) | 321.08(-7.99\%) |
| Efficient-CoLight | 256.84(-6.25\%) | 239.58(-2.36\%) | 236.72(-3.70\%) | 282.07(-2.24\%) | 324.27(-7.08\%) |

Table 2: Performance comparison (travel time in seconds) of different methods evaluated on JiNan and HangZhou datasets.

![](https://cdn.mathpix.com/cropped/638ee62a-4db2-4465-ba95-23e5d1b02023-6.jpg?height=380&width=846&top_left_y=805&top_left_x=204)
Figure 3: Performance (average travel time in seconds) comparison of different methods with $t_{\text {duration }}=10,15$ and 20, respectively.

## Signal Phase

We conducted experiments on two signal phase scenarios for different methods evaluated on JiNan and HangZhou realworld datasets. As Table 3 shows, 4-phase would be better. In addition, 4-phase is more common in the real-world. Thus, we use 4-phase as our traffic signal settings protocol.

| Method | Phase | JiNan | HangZhou |
| :--- | :--- | :--- | :--- |
| MP | 4-phase | 255.05 | 318.76 |
|  | 8-phase | 261.07 | 306.78 |
| MPLight | 4-phase | 281.22 | 336.11 |
|  | 8-phase | 302.00 | 337.71 |
| CoLight | 4-phase | 258.02 | 322.15 |
|  | 8-phase | 271.3 | 315.17 |

Table 3: Performance (average travel time in seconds) comparison of different methods with different signal phases.

## Model Performance

Based on our traffic signal settings protocol, the phase duration is set as 15s and signal is set as 4-phase. Experiments are conducted on JiNan and HangZhou datasets. As Table 2 shows: (1) the traditional MP approach outperforms the current methods such as PressLight, MPLight, and Colight; (2) Our Efficient-MP achieves a new state-of-the-art (SOTA); (3) the results of our RL-related methods generated by Efficient$X$ Light template are also largely improved if compared to their original models.

To illustrate the importance of the EP in one TSC method further, we choose CoLight as the base algorithm and use four different representations of the traffic state. State 1: number of vehicles (CoLight used); State 2: TM pressure calculated by number of vehicles (MPLight used); State 3: TM pressure calculated by queue length (MP used); State 4: The EP. As Table 4 shows, we demonstrate that EP is the most efficient way to represent the traffic state compared to others.

We also demonstrate that more complex approaches can not guarantee better results. Our Efficient-MP has only the $\mathcal{O}(1)$ complexity, even not necessary to be compared to longtraining RL-related approaches. For now, the EP is likely the key to traffic movement representation.

| State | JiNan |  |  | HangZhou |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1 | 2 | 3 | 1 | 2 |
| 1 | 272.06 | 252.44 | 249.56 | 297.02 | 347.27 |
| 2 | 274.47 | 253.71 | 251.43 | 298.76 | 347.71 |
| 3 | 260.71 | 240.11 | 237.65 | 282.38 | 319.20 |
| 4 | 256.84 | 239.58 | 236.72 | 282.07 | 324.27 |

Table 4: Performance (average travel time in seconds) comparison of different representations of traffic state in the method of CoLight.

## 6 Conclusion

In this paper, we try to find the key to traffic movement representation and demonstrate that the traffic state is one of the important factors for constructing a less training, lower complexity, and adaptive for TSC. We design efficient pressure (EP) as the traffic movement representation as an efficient and straightforward pressure of vehicle queues in a traffic network. We build a traffic signal settings protocol, including phase duration, signal phase number. In addition, We propose the traditional method based on Efficient-MP and RL-based template Efficient-XLight under the EP model. The experimental results demonstrate our approaches are efficient.

In further research, we will continue to optimize the EP by considering more information from the traffic movement. Simultaneously, Efficient-CoLight performs the best, though the MP performs almost the same level. We will propose a more effective RL-based algorithm for adaptive TSC.

## References

[Chen et al., 2020] Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. Proceedings of the AAAI Conference on Artificial Intelligence, 34(04):3414-3421, 2020.
[El-Tantawy et al., 2014] Samah El-Tantawy, Baher Abdulhai, and Hossam Abdelgawad. Design of reinforcement learning parameters for seamless application of adaptive traffic signal control. Journal of Intelligent Transportation Systems, 18(3):227-245, 2014.
[Kouvelas et al., 2014] Anastasios Kouvelas, Jennie Lioris, S. Alireza Fayazi, and Pravin Varaiya. Maximum pressure controller for stabilizing queues in signalized arterial networks. Transportation Research Record: Journal of the Transportation Research Board, 2421:133-141, 2014.
[LeCun Y. and G, 2015] Bengio Y. LeCun Y. and Hinton G. Deep learning. Nature, 521:436-444, 2015.
[Li Li and Feiyue, 2016] Lv Yisheng Li Li and Wang Feiyue. Traffic signal timing via deep reinforcement learning. IEEE/CAA Journal of Automatica Sinica, 3(3):247-254, 2016.
[Lowrie, 1990] P. R. Lowrie. Scats, sydney co-ordinated adaptive traffic system: A traffic responsive method of controlling urban traffic. Roads and Traffic Authority NSW, 1990.
[Mannion et al., 2016] Patrick Mannion, Jim Duggan, and Enda Howley. An Experimental Review of Reinforcement Learning Algorithms for Adaptive Traffic Signal Control, pages 47-66. 052016.
[Miller, 1963] Alan J. Miller. Settings for fixed-cycle traffic signals. Journal of the Operational Research Society, 14(4):373-386, 1963.
[Mirchandani and Head, 2001] Pitu Mirchandani and Larry Head. A real-time traffic signal control system: Architecture, algorithms, and analysis. Transportation Research Part C: Emerging Technologies, 9:415-432, 122001.
[Rasheed et al., 2020] Faizan Rasheed, Kok-Lim Alvin Yau, and Yeh-Ching Low. Deep reinforcement learning for traffic signal control under disturbances: A case study on sunway city, malaysia. Future Generation Computer Systems, 109:431-445, 2020.
[Rios-Torres and Malikopoulos, 2017] Jackeline RiosTorres and Andreas A. Malikopoulos. A survey on the coordination of connected and automated vehicles at intersections and merging at highway on-ramps. IEEE Transactions on Intelligent Transportation Systems, 18(5):1066-1077, 2017.
[Sutton and Barto, 2018] Richard S. Sutton and Andrew G. Barto. Reinforcement Learning: An Introduction. The MIT Press, second edition, 2018.
[Van der Pol and Oliehoek, 2016] Elise Van der Pol and Frans A. Oliehoek. Coordinated deep reinforcement learners for traffic light control. In NIPS'16 Workshop on

Learning, Inference and Control of Multi-Agent Systems, 2016.
[Varaiya, 2013] Pravin Varaiya. The max-pressure controller for arbitrary networks of signalized intersections. Advances in Dynamic Network Modeling in Complex Transportation Systems, pages 27-66, 2013.
[Webster, 1958] F. V. Webster. Traffic signal settings. Technical Report 39, 1958.
[Wei et al., 2019a] Hua Wei, Chacha Chen, Guanjie Zheng, Kan Wu, Vikash Gayah, Kai Xu, and Zhenhui Li. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 1290-1298, 2019.
[Wei et al., 2019b] Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yanmin Zhu, Kai Xu, and Zhenhui Jessie Li. Colight: Learning network-level cooperation for traffic signal control. Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019.
[Xu et al., 2021] Bingyu Xu, Yaowei Wang, Zhaozhi Wang, Huizhu Jia, and Zongqing Lu. Hierarchically and cooperatively learning traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 35, pages 669-677, 2021.
[Yau et al., 2017] Kok Lim Alvin Yau, Junaid Qadir, Hooi Ling Khoo, Mee Hong Ling, and Peter Komisarczuk. A survey on reinforcement learning models and algorithms for traffic signal control. ACM Computing Surveys, 50(3), 2017.
[Yilmaz, 2020] Yasin Yilmaz. Deep reinforcement learning for intelligent transportation systems: A survey. IEEE Transactions on Intelligent Transportation Systems, pages 1-22, 2020.
[Zhang et al., 2019] Huichu Zhang, Yaoyao Ding, and Weinan Zhang. Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In the Web Conference 2019 - Proceedings of the World Wide Web Conference (WWW), page 3620-3624, 2019.
[Zheng et al., 2019] Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, Jie Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Li. Learning phase competition for traffic signal control. pages 1963-1972, 112019.


[^0]:    *Liang Zhang is the corresponding author.
    ${ }^{1}$ https://github.com/LiangZhang1996/Efficient_XLight

