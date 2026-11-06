# Generalized Phase Pressure Control Enhanced Reinforcement Learning for Traffic Signal Control 

Xiao-Cheng Liao ${ }^{1}$ Yi Mei ${ }^{1}$ Mengjie Zhang ${ }^{1}$ Xiang-Ling Chen ${ }^{1}$


#### Abstract

Appropriate traffic state representation is crucial for learning traffic signal control policies. However, most of the current traffic state representations are heuristically designed, with insufficient theoretical support. In this paper, we (1) develop a flexible, efficient, and theoretically grounded method, namely generalized phase pressure (G2P) control, which takes only simple lane features into consideration to decide which phase to be actuated; 2) extend the pressure control theory to a general form for multi-homogeneous-lane road networks based on queueing theory; (3) design a new traffic state representation based on the generalized phase state features from G2P control; and 4) develop a reinforcement learning (RL)-based algorithm template named G2P-XLight, and two RL algorithms, G2P-MPLight and G2P-CoLight, by combining the generalized phase state representation with MPLight and CoLight, two wellperformed RL methods for learning traffic signal control policies. Extensive experiments conducted on multiple real-world datasets demonstrate that G2P control outperforms the state-ofthe-art (SOTA) heuristic method in the transportation field and other recent human-designed heuristic methods; and that the newly proposed G2P-XLight significantly outperforms SOTA learningbased approaches. Our code is available online ${ }^{1}$.


## 1. Introduction

Traffic signals, positioned at signalized intersections, play a crucial role in regulating traffic flow across different directions, thereby substantially enhancing both transportation efficiency and road safety. However, effectively overseeing

[^0]traffic signals in intricate and dynamic urban road networks remains a formidable undertaking.

Traditional methods to control traffic signal primarily concentrate on developing efficient heuristic algorithms (Wang et al., 2024), dynamically adjusting traffic light configurations based on traffic conditions at intersections (Varaiya, 2013). However, these methods heavily rely on manual design, demanding substantial human effort and domain knowledge (Lai et al., 2023), which limits the ability to learn from traffic data (Gu et al., 2024).

With the increasing accessibility of transportation infrastructure such as surveillance cameras, road sensors enable the collection and analysis of extensive real-time data on crucial vehicle and road conditions (Lee \& Atkison, 2021). Thus, there is an increasing inclination towards utilizing Deep Reinforcement Learning (DRL) (Mnih et al., 2015; Sutton \& Barto, 2018) to fully leverage those real-time data to address the Traffic Signal Control (TSC) problem. In DRL-based methods, agent(s) can learn traffic signal control strategies via interactions with the environment, resulting in superior performance to traditional approaches (Noaeen et al., 2022; Da et al., 2024).

The design of traffic state, reward and neural network architecture all play essential roles in DRL (Hu et al., 2020). Some studies (Chu et al., 2021; Wei et al., 2018; Van der Pol \& Oliehoek, 2016) employ visual images to depict the complete traffic situation at the intersection, resulting in a high-dimensional state with thousands of features. However, the inclination towards employing more intricate state representations or additional information is not always beneficial. Recent research (Zheng et al., 2019b) demonstrated that merely the current number of vehicles on lanes and the current traffic signal phase are sufficient to fully describe the overall system. The success of effective running state (Zhang et al., 2022) and efficient pressure (Wu et al., 2021) has demonstrated that significant improvements can be achieved by designing, combining, and optimizing traffic state representations based on simple traffic features with DRL-based models. The heuristic features designed in these methods have been shown to further improve the performance of RL-based algorithms for TSC. Despite these studies, current research on heuristic traffic state representa-
tions for TSC still faces limitations that can be summarized as follows:

1. The current pressure-based state representations, which is typically calculated based on the relative difference between upstream and downstream queues, overlooks the absolute traffic conditions at the intersection. The state-of-the-art (SOTA) algorithms for TSC still have room for improvement by developing more effective traffic state representations.
2. The existing heuristic-based traffic state representations lack sufficient theoretical justification, which potentially leads to unstable control.
3. The development of pressure theory is insufficient in multi-lane and multi-homogeneous-lane settings, which are more common in real-world traffic scenarios, and thus require further advancements.

In this paper, we aim to address the above limitations of the existing heuristically designed state representations. Our core contributions are as follows:

1. We present a new method called generalized phase pressure (G2P) control based on the newly designed intersection traffic condition representation, accounting for traffic conditions on both incoming and outgoing roads, as well as the absolute traffic state. We demonstrate G2P control outperforms the SOTA heuristic-based methods.
2. We extend the pressure control theory to a general form for multi-homogeneous-lane road networks based on queueing theory, and prove that the proposed G2P control is capable of keeping queues of vehicles bounded.
3. We develop an RL-based algorithm template called G2P-XLight, which combines the generalized turn movement pressure with other learning-based methods and generate two algorithms: G2P-MPLight and G2P-CoLight. Experiment results show that our algorithms are significantly better than SOTA TSC methods.

## 2. Background

### 2.1. Preliminaries

In this section, we summarize relevant definitions for TSC in this paper. For interested readers, more detailed problem description for TSC can be found in previous research (Zheng et al., 2019a).

Traffic network A traffic network, also called a road network, comprises a series of roads $\left\{\mathcal{R}_{0}, \mathcal{R}_{1}, \mathcal{R}_{2}, \cdots\right\}$ and intersections $\left\{\mathcal{I}_{0}, \mathcal{I}_{1}, \mathcal{I}_{2}, \cdots\right\}$ interconnected to establish a comprehensive transportation system facilitating vehicular and pedestrian movements within a geographical area.
Road Each road $\mathcal{R}_{r}=\left\{\mathcal{L}_{r}^{\dagger}, \mathcal{L}_{r}^{\uparrow}, \mathcal{L}_{r}^{r}\right\}$ typically consists of three types of lanes that dictate how vehicles navigate through intersections, including left-turn lane set $\mathcal{L}_{r}^{\natural}$, gostraight lane set $\mathcal{L}_{r}^{\uparrow}$, and right-turn lane set $\mathcal{L}_{r}^{r}$. Lanes in the same set are called homogeneous lanes because all vehicles on them have the same turning direction at the intersection.

Intersection An intersection $\mathcal{I}$ is a junction where two or more roads converge or cross. At an intersection, roads can be categorized into two types: incoming roads and outgoing roads. Incoming roads are where vehicles enter an intersection, and outgoing roads are where they leave the intersection.

Traffic turn movement A traffic turn movement $(\mathrm{TM}) \mathcal{T}_{j}=$ $\left(\mathcal{R}_{j}^{\text {in }}, \mathcal{R}_{j}^{\text {out }}\right)$ at an intersection refers to the traffic traveling from one incoming road $\mathcal{R}_{j}^{\text {in }}$ to an outgoing road $\mathcal{R}_{j}^{\text {out }}$. We assume that traffic must travel on the right side and that Uturns are not allowed (Wu et al., 2021; Zhang et al., 2022). According to typical traffic regulations, only vehicles on a specific type of homogeneous lanes (denoted as $\mathcal{L}_{j}^{\Rightarrow}$ in this work) on the incoming road $\mathcal{R}_{j}^{\text {in }}$ can cross the intersection from $\mathcal{R}_{j}^{\text {in }}$ and $\mathcal{R}_{j}^{\text {out }}$. For example, in a left-turn $\mathrm{TM} \mathcal{T}_{j}{ }^{\mathrm{y}}$, only vehicles on lanes $\mathcal{L}_{j}^{r} \in \mathcal{R}_{j}^{\text {in }}$ are involved. In this case, $\mathcal{L}_{j}^{\Rightarrow}$ is equivalent to $\mathcal{L}_{j}^{\ulcorner }$. Similarly, in a go-straight $\mathrm{TM} \mathcal{T}_{j} \rightarrow, \mathcal{L}_{j}^{\Rightarrow}$ is equivalent to $\mathcal{L}_{j}^{\uparrow}$.
Traffic signal phase Some signals cannot turn green simultaneously due to potential conflicts in vehicle movements of different TMs. At an intersection, there are eight possible pairs of non-conflicting signals (Zheng et al., 2019a; Buckholz, 2023), known as traffic signal phases $\mathcal{S}=\left\{s_{1}, s_{2}, \ldots, s_{8}\right\}$. A traffic signal phase $s_{i}=\left\{\mathcal{T}_{1}, \mathcal{T}_{2}\right\}$ refers to a collection of two permitted TMs. During a signal phase, all the signals for the TMs associated with that phase turn green, allowing the corresponding vehicles to cross the intersection, while all other TMs are given a red light, ensuring safe and orderly traffic flow.

Multi-intersection traffic signal control Effective traffic signal control is crucial for preventing accidents, minimizing congestion, and maintaining smooth traffic flow. At any given intersection, when a traffic signal transition is needed, the learned policy should determine the optimal phase to actuate based on the current traffic state. Given the time period $T$ of analysis, the objective is to minimize the average travel time of all vehicles spent between entering and leaving area in the traffic network.

### 2.2. Related Work

Recently, the remarkable success of RL-based TSC methods (Wei et al., 2021) can be credited to two key factors: 1) the
utilization of advanced deep neural networks for modeling the TSC problem; 2) the development of well-designed traffic state representations and reward systems (Chen et al., 2024; Wei et al., 2019a).

FRAP (Zheng et al., 2019a) introduces an innovative network structure based on phase competition and relations, which effectively manages unbalanced traffic flow and ensures invariance to symmetry properties. CoLight (Wei et al., 2019b) models the communication among intersections based graph attention networks and achieves intersection level cooperation. MPLight (Chen et al., 2020) bases the neural network architecture on FRAP and implements city-level traffic signal control in a decentralized manner (El-Tantawy et al., 2013; Arel et al., 2010) with parameter sharing. PressLight (Wei et al., 2019a) designs the RL reward based on the concept of pressure and demonstrates that the theoretically grounded reward design can lead to exceptional performance.

Most TSC methods rely on feedback signal control based on the real-time traffic conditions (Xu et al., 2021; Liu et al., 2017; Liao et al., 2024b). Some methods (Chu et al., 2021; Wei et al., 2018) utilize the visual images of the intersection directly as observations for the RL agent. This type of state representation can result in thousands of dimensions, necessitating a vast number of training samples. Recent studies (Zheng et al., 2019b; Chen et al., 2020) demonstrate that merely the number of queuing vehicles on lanes and the current traffic signal phase are sufficient to find a good policy for TSC. On this empirical basis, efficient pressure (Wu et al., 2021) is heuristically designed as the average difference of queue length between the upstream and downstream. Utilizing efficient pressure as the traffic state can enhance the performance of RL-based methods. Besides, advanced traffic state (Zhang et al., 2022) is designed as a combination of efficient pressure and the count of vehicles currently in motion on upstream lanes. By incorporating the advanced traffic state into CoLight, Advanced-CoLight achieves SOTA performance in learning-based methods and Advanced-MP achieves the new SOTA in heuristic methods. The traffic state representation significantly influences the quality of TSC models (Zheng et al., 2019b; Van der Pol \& Oliehoek, 2016). However, the existing methods still have limitations, such as lack of reflection of absolute traffic conditions and necessary theoretical justification.

In this work, we aim to address these limitations by designing more effective and theoretically grounded traffic state representation. Consequetly, the following research questions are to be answered: RQ1) is it possible to design an entirely new pressure-based algorithm that outperforms Advanced-MP? RQ2) how to represent the traffic state with consideration of absolute traffic conditions and ensure it is theoretically supported? and RQ3) how to further improve the performance of RL-based methods without significantly increasing the algorithm complexity?

## 3. Method

In this section, we begin by outlining the generalized phase pressure (G2P) control method. Following this, the theoretical justification for G2P is presented. Finally, we integrate G2P into RL-based models and devise the corresponding G2P-XLight algorithms.

### 3.1. Generalized Phase Pressure (G2P) Control

In order to better describe the proposed G2P, we first design the following new concepts:
Queue length The traffic dynamics within a signalized road network can be represented as a network of vehicle queues (Varaiya, 2013). Specifically, the road network state is defined by a vector comprising the queue lengths at the intersections of the road network. The vehicle queue length is typically calculated based on the smallest unit of vehicle movement, the lane $l$. The queue length of lane $l$ is denoted as $Q(l)$ and can be calculated by:

$$
Q(l)=\left|\left\{\mathcal{C}_{k} \mid \mathcal{C}_{k} \Subset l\right\}\right|,
$$

where $\mathcal{C}_{k} \Subset l$ indicates that a vehicle $\mathcal{C}_{k}$ queuing on $l$.
In a scenario with multiple homogeneous lanes, i.e., $|\mathcal{L}|>1$, since vehicles on homogeneous lanes all turn into the same outgoing road at the intersection, every vehicle queue on lane $l \in \mathcal{L}$ will eventually transfer to this outgoing road. Therefore, in this work, we define the actual vehicle queue length for a set of homogeneous lanes to be the sum of the queue lengths of vehicles on all relevant homogeneous lanes:

$$
Q(\mathcal{L})=\sum_{l \in \mathcal{L}} Q(l),
$$

where $Q(\mathcal{L})$ denotes the actual queue length of a set of lanes.

Turn probability All vehicles on homogeneous incoming lanes $\mathcal{L} \Rightarrow$ will cross the intersection and enter the same outgoing road. However, they will be distributed across different types of lanes (i.e., $\mathcal{L}^{দ}, \mathcal{L}^{\uparrow}$ and $\mathcal{L}^{\vec{r}}$ ) on that outgoing road. To represent this mathematically, we introduce a concept of turn probability $P(\mathcal{L} \mid \mathcal{L} \equiv)$. For example, $P\left(\mathcal{L}^{\natural} \mid \mathcal{L} \equiv\right)$ is the turn probability of vehicles on $\mathcal{L} \equiv$ cross the intersection and enter the left-turn lanes of $\mathcal{L}^{\eta}$.

Truncated queue length Before introducing truncated queue length, the concept of effective range (Zhang et al., 2022) is presented firstly. Effective range $L_{\text {max }}$ refers to the maximum distance that vehicles can travel to reach the intersection before the next signal change. It can be calculated by:

$$
L_{r}^{\max }=\min \left(V_{r}^{\max }, V_{c}^{\max }\right) \Delta t,
$$

where $V_{c}^{\text {max }}$ and $V_{r}^{\text {max }}$ are the maximum speed of vehicles and the maximum speed limit of the road, respectively. $\Delta t$ is the duration of the actuated signal phase.

![](https://cdn.mathpix.com/cropped/1fd88fb9-ed34-4706-9a1a-4e04d6807f45-04.jpg?height=438&width=825&top_left_y=226&top_left_x=187)
Figure 1. A multi-homogeneous-lane intersection, where a single road has multiple lanes with the same turning direction, is shown with illustrations of some symbols and concepts as well as an example of calculating the generalized turn movement pressure $\mathbb{P}\left\{\mathcal{T}^{\rightarrow}\right\}$.

Based on the effective range, we introduce the new concept of truncated vehicle queue. The truncated vehicle queue refers to the portion of the queue in the incoming lanes that is within the effective range, its length can be calculated by:

$$
Q^{+}\left(\mathcal{L}^{\Rightarrow}\right)=\sum_{l \in \mathcal{L} \Rightarrow}\left|\left\{\mathcal{C}_{k} \mid D\left(\mathcal{C}_{k}, \mathcal{I}\right) \leq L_{\max } \wedge \mathcal{C}_{k} \Subset l\right\}\right|,
$$

where $D\left(\mathcal{C}_{k}, \mathcal{I}\right)$ denotes the distance between vehicle $\mathcal{C}_{k}$ and the intersection $\mathcal{I}, L_{\text {max }}$ is the corresponding effective range of lane $l$. An illustration of the truncated queue length is presented in Figure 1.

Traffic movement pressure Traffic movement refers to the movement of vehicles from homogeneous lanes $\mathcal{L} \Rightarrow$ on the incoming road to a specific homogeneous lane set $\mathcal{L}$ on the outgoing road, which can be represented as a pair $(\mathcal{L} \Rightarrow, \mathcal{L})$, where $\mathcal{L} \in \mathcal{R}^{\text {out }}$.

Intuitively, a traffic movement with higher (lower) pressure should be more (less) urgent to be actuated in order to reduce the average travel time of vehicles in the road network. A reasonable traffic movement pressure should consider the three factors: 1) take into account the traffic conditions of the incoming lanes; 2) take into consideration the traffic conditions of the outgoing lanes; and 3) reflect the absolute traffic conditions rather than relative states.

Based on the above three considerations, we base absolute limit on the operator $\min (\cdot)$ and design the traffic movement pressure as follows:

$$
\mathbb{P}\{(\mathcal{L} \#, \mathcal{L})\}=\min (P(\mathcal{L} \mid \mathcal{L} \#) Q(\mathcal{L} \#), \beta)-Q(\mathcal{L}),
$$

where $\beta$ is proposed to be a value determined by the specific configuration of the corresponding involved roads and intersection. The motivation for incorporating term $\beta$ into the pressure is to ensure that the pressure is able to reflect the absolute traffic conditions to some extent. When the vehicle queues on both the incoming lanes and the corresponding outgoing lanes are long, a relative value may fail to accurately capture the pressure of that traffic movement. In this case, selecting an appropriate value for $\beta$ is crucial. In this work, we propose to design $\beta$ based on the truncated queue from incoming lanes: We propose to set $\beta$ as the number of vehicles in the truncated queue from incoming lanes that are expected to enter the lanes $\mathcal{L}$ :

$$
\begin{aligned}
\mathbb{P}\left\{\left(\mathcal{L}^{\Rightarrow}, \mathcal{L}\right)\right\} & =\min \left(P\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right) Q\left(\mathcal{L}^{\Rightarrow}\right)\right. \\
& \left.P^{+}\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right) Q^{+}\left(\mathcal{L}^{\Rightarrow}\right)\right)-Q(\mathcal{L})
\end{aligned}
$$

where $P^{+}(\mathcal{L} \mid \mathcal{L} \equiv)$ denotes the turn probability of vehicles within the truncated queue of $\mathcal{L} \Rightarrow$ cross the intersection and enter the lanes of $\mathcal{L}$ in the outgoing road. The rationale for setting $\beta$ this way is that only vehicles in the truncated queue are likely to be directly affected by the current phase. Since $\forall \mathcal{L} \in \mathcal{R}^{\text {out }}$,

$$
P\left(\mathcal{L} \mid \mathcal{L}^{\#}\right) Q\left(\mathcal{L}^{\Rightarrow}\right) \geq P^{+}\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right) Q^{+}\left(\mathcal{L}^{\Rightarrow}\right)
$$

always holds. Therefore, the calculation for the traffic movement pressure can be simplified to:

$$
\mathbb{P}\left\{\left(\mathcal{L}^{\Rightarrow}, \mathcal{L}\right)\right\}=P^{+}\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right) Q^{+}\left(\mathcal{L}^{\Rightarrow}\right)-Q(\mathcal{L}) .
$$

### 3.2. Generalized Turn Movement Pressure

Based on the traffic movement pressure defined above, which defines lane-level pressure, we can further extend it to generalized road-level pressure, referred to as generalized turn movement pressure:

$$
\begin{aligned}
\mathbb{P}\left\{\mathcal{T}_{j}\right\} & =\sum_{\mathcal{L} \in \mathcal{R}_{j}^{\text {out }}} \mathbb{P}\left\{\left(\mathcal{L}^{\Rightarrow}, \mathcal{L}\right)\right\} \\
& =\sum_{\mathcal{L} \in \mathcal{R}_{j}^{\text {out }}}\left[P^{+}\left(\mathcal{L} \mid \mathcal{L}_{j}^{\Rightarrow}\right) Q^{+}\left(\mathcal{L}_{j}^{\Rightarrow}\right)-Q(\mathcal{L})\right] \\
& =Q^{+}\left(\mathcal{L}_{j}^{\Rightarrow}\right) \sum_{\mathcal{L} \in \mathcal{R}_{j}^{\text {out }}} P^{+}\left(\mathcal{L} \mid \mathcal{L}_{j}^{\Rightarrow}\right)-\sum_{\mathcal{L} \in \mathcal{R}_{j}^{\text {out }}} Q(\mathcal{L}) \\
& =Q^{+}\left(\mathcal{L}_{j}^{\Rightarrow}\right)-\sum_{\mathcal{L} \in \mathcal{R}_{j}^{\text {out }}} Q(\mathcal{L}) \\
& =Q\left(\mathcal{L}_{j}^{\Rightarrow}\right)-Q^{-}\left(\mathcal{L}_{j}^{\Rightarrow}\right)-\sum_{\mathcal{L} \in \mathcal{R}_{j}^{\text {out }}} Q(\mathcal{L})
\end{aligned}
$$

where $Q^{-}\left(\mathcal{L}_{j}^{⇒}\right)$ is the residual queue length which is defined as:

$$
Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)=\sum_{l \in \mathcal{L} \Rightarrow}\left|\left\{\mathcal{C}_{k} \mid D\left(\mathcal{C}_{k}, \mathcal{I}\right)>L_{\max } \wedge \mathcal{C}_{k} \Subset l\right\}\right| .
$$

According to (9), the value of any turn probability is not required for calculating the generalized turn movement pressure, which is of importance for real-world application. To facilitate reader understanding, an example to calculate $\mathbb{P}\left\{\mathcal{T}_{j}\right\}$ is presented in Figure 1.

```
Algorithm 1: G2P control
for each time step \(t\) do
    for each intersection of the road network do
        for each phase \(s_{i} \in \mathcal{S}\) of the intersection do
            for each \(T M \mathcal{T}_{j} \in s_{i}\) do
                Calculate \(\mathbb{P}\left\{\mathcal{T}_{j}\right\}\) by Eq. (9)
            end
            Calculate \(\mathbb{P}\left\{s_{i}\right\}\) by Eq. (11)
        end
        \(s^{*}=\underset{s_{i} \in \mathcal{S}}{\arg \max } \mathbb{P}\left\{s_{i}\right\}\)
        Set the signal phase of the intersection to \(s^{*}\)
    end
    Switch the corresponding red and yellow lights
    based on changes in signal phase at each
    intersection
end
```


### 3.3. Generalized Phase Pressure (G2P)

The generalized phase pressure is defined as the sum of generalized TM pressure of two traffic movements from one phase $s_{i}$, denoted as $\mathbb{P}\left\{s_{i}\right\}$ :

$$
\mathbb{P}\left\{s_{i}\right\}=\sum_{\mathcal{T}_{j} \in s_{i}} \mathbb{P}\left\{\mathcal{T}_{j}\right\}
$$

The generalized phase pressure accurately reflects the necessity to actuate the corresponding phase by considering the absolute traffic state of both incoming lanes and outgoing roads. When the $\mathbb{P}\left\{s_{i}\right\}$ is too small, there is likely congestion on the involved outgoing lanes.

### 3.4. Algorithm

Algorithm 1 provides a formal summary of the G2P control. At each time when a traffic signal phase transition is needed at any intersection, G2P control first calculates the generalized turn movement pressure $\mathbb{P}\left\{\mathcal{T}_{j}\right\}$ for each $\mathrm{TM} \mathcal{T}_{j}$, and then further computes the generalized phase pressure for each phase $s_{i}$. Based on the computed pressures, the method determines the signal phase with the highest generalized phase pressure, denoted as $s^{*}$, which is selected as the next phase to be actuated. Consequently, the corresponding yellow and red lights are actuated to clear the vehicles from the intersection. Finally, all signals associated with phase $s^{*}$ are turned green. Thus, a complete phase decision process is finished. Each time traffic signals of an intersection needs to be changed, the above process will be followed.

### 3.5. G2P Control Stability Analysis

A key research question is whether the proposed G2P control method can stabilize the queue lengths in traffic. It is of great significance in real-world applications to guarantee that the algorithm will produce a stable closed-loop system (Kouvelas et al., 2014). Herein, we will prove that the proposed G2P control can stabilize the queue lengths in this subsection.

Let $d_{\mathcal{L}}$ represents the exogenous flow of vehicles per period in lanes $\mathcal{L}, f_{\mathcal{L}}$ represents the flow of vehicles per period in lanes $\mathcal{L} . \mathcal{R}_{\text {entry }}$ represents the set of entry roads, it means that external vehicles can enter the road network through these roads, $\mathcal{R}_{\text {exit }}$ represents the set of exit roads which means that vehicles can exit the road network through these roads, and $\mathcal{R}_{\text {int }}$ represents the internal roads in the road network. Based on queuing theory (Miller, 1963; Anokye et al., 2013), the following definitions are provided:
Law of Routing and flow conservation:

$$
\begin{gathered}
f_{\mathcal{L}_{i}}=d_{\mathcal{L}_{i}}, \mathcal{L}_{i} \in \mathcal{R}_{i}, \mathcal{R}_{i} \in \mathcal{R}_{\text {entry }}, \\
f_{\mathcal{L}_{j}}=\sum_{\mathcal{L}_{j} \in \mathcal{R}_{j}, \mathcal{R}_{j} \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {exit }}} f_{\mathcal{L}_{i}} P\left(\mathcal{L}_{j} \mid \mathcal{L}_{i}\right),
\end{gathered}
$$

where $P\left(\mathcal{L}_{j} \mid \mathcal{L}_{i}\right)$ is the proportion of vehicles leaving $\mathcal{L}_{i}$ and entering $\mathcal{L}_{j}$. Flows on entry lanes (connected to external incoming lanes) are determined by exogenous demands: (12). Flows on other lanes are governed by routing proportions and flow conservation: (13).
Definition 1. At the end of each period $t$, a signal control matrix $A(t)=\{a(\mathcal{T})(t)\}$ must be selected for use in period $t+1$, where $a(\mathcal{T})$ indicates that the turn movement $\mathcal{T}$ in this direction is allowed to move safely. Therefore, $A(t)=u(Q(t))$ is determined by the feedback control policy, also the admissible phase control sequence $A=\{A(t)\}$ accommodates $f$ ( d is a feasible demand) if:

$$
\forall \mathcal{T}, \quad c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \Sigma_{A}(\mathcal{T})>f_{\mathcal{L}} \Rightarrow
$$

where

$$
\begin{aligned}
& \Sigma_{A}(\mathcal{T})=\liminf _{T} \frac{1}{T} \sum_{t=1}^{T} A(t)(\mathcal{T}) \\
& \mathcal{L}^{\Rightarrow} \in \mathcal{R}^{\text {in }}, \mathcal{R}^{\text {in }} \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{T}=\left(\mathcal{R}^{\text {in }}, \mathcal{R}^{\text {out }}\right) .
\end{aligned}
$$

This implies that the queue length in homogeneous lanes $\mathcal{L} \equiv$ waiting to turn into $\mathcal{R}^{\text {out }}$ is always bounded.
Definition 2. The lane queue length process $Q(t)=$ $\{Q(\mathcal{L} \equiv)(t)\}$ is considered stable in the mean, and the control policy $u$ is a stabilizing control policy if there exists a constant $K<\infty$ :

$$
\forall T, \quad \frac{1}{T} \sum_{t=1}^{T} \sum_{\mathcal{L} \Rightarrow} E\left\{Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right\}<K .
$$

Stability in the mean indicates that the chain is positively recurrent and possesses a unique steady-state probability distribution. In this equation, $E\{\cdot\}$ denotes expectation.

```
Algorithm 2: G2P-XLight
for each time step \(t\) do
    for each intersection of the road network do
        Get the generalized traffic state \(O_{t}^{\mathrm{G} 2 \mathrm{P}}\)
        Calculate the next phase \(s^{*}\) by XLight RL
        model
        Set the signal phase of the intersection to \(s^{*}\)
        Switch the corresponding red and yellow lights
        based on changes in signal phase at each
        intersection
    end
end
```

In our control policy, the control policy $u^{*}$ is to select the signal phase with the largest generalized phase pressure:

$$
u^{*}(\mathcal{S})=\underset{s_{i} \in \mathcal{S}}{\arg \max } \mathbb{P}\left\{s_{i}\right\}
$$

Based on the above definitions, we can have the following theorem regarding the G2P stability.

Theorem 1. The G2P control policy $u^{*}$ is stabilizing whenever the average demand vector d is a feasible demand ( $d \in D$, where $D$ is a feasible demand set).

Proof: See Appendix A.

### 3.6. G2P-XLight

Based on the proposed G2P control method, we can create an RL-based algorithm template (as shown in Algorithm 2), referred to as G2P-XLight. In this work, two SOTA neural network models, MPLight (Chen et al., 2020) and Colight (Wei et al., 2019b) are utilized as the basic model for our method, given their respective advantages in convergent stability and strong performance. Notably, the RL-based design concept is not restricted to only MPLight and CoLight; it can also be integrated into other RL-based models and other learning-based methods. The following content describes some important components of the proposed XLight.
State According to (8), since the turn probability is unknown to the algorithm, we cannot accurately calculate the traffic movement pressure. Instead, we utilize the traffic turn movement pressure of all TMs in the intersection to construct the traffic state:

$$
O_{\mathrm{TM}}=\left\{\begin{array}{l}
\mathbb{P}\left\{\mathcal{T}^{\downarrow}\right\}, \mathbb{P}\left\{\mathcal{T}^{\leftarrow}\right\}, \mathbb{P}\left\{\mathcal{T}^{\uparrow}\right\}, \mathbb{P}\left\{\mathcal{T}^{\rightarrow}\right\}, \\
\mathbb{P}\left\{\mathcal{T}^{\downarrow}\right\}, \mathbb{P}\left\{\mathcal{T}^{\downarrow}\right\}, \mathbb{P}\left\{\mathcal{T}^{\natural}\right\}, \mathbb{P}\left\{\mathcal{T}^{\star}\right\}, \\
\mathbb{P}\left\{\mathcal{T}^{\star}\right\}, \mathbb{P}\left\{\mathcal{T}^{\curvearrowright}\right\}, \mathbb{P}\left\{\mathcal{T}^{⿱}\right\}, \mathbb{P}\left\{\mathcal{T}^{\llcorner }\right\}
\end{array}\right\},
$$

where dimension of $O_{\mathrm{G} 2 \mathrm{P}}$ is determined by the specific road network intersection configuration. Based on G2P, we design the generalized traffic state by combining the current phase (Zheng et al., 2019b), $O_{\mathrm{TM}}$, and the advanced traffic state (Zhang et al., 2022) together. In G2P-XLight, at each timestep $t$ each agent observes the newly proposed generalized traffic state $O_{t}^{\mathrm{G} 2 \mathrm{P}}$ and performs the appropriate actions.

Action The action space is set as the set of phases for the intersection, that is $\mathcal{S}$. At each timestep $t$, each agent selects a traffic signal phase $s^{*} \in \mathcal{S}$ as its action $a_{t}$, and the traffic signal is then set to phase $s^{*}$.

Reward For G2P-MPLight algorithm, the reward is defined as $-\left|\sum_{\forall \mathcal{L} \Rightarrow \in \mathcal{I}}\left[Q(\mathcal{L} \Rightarrow)-\sum_{\forall \mathcal{L} \in \mathcal{I}} Q(\mathcal{L})\right]\right|$, which is a theoretically grounded (Wei et al., 2019a) reward design. The reward for G2P-CoLight is the total length of the intersection $-\sum_{\forall \mathcal{L} \Rightarrow \in \mathcal{I}} Q(\mathcal{L} \equiv)$. The goal of G2P-CoLight is to minimize the queue length of the transportation road network.

## 4. Experiment Setup

Experiment settings Our experiments are conducted on CityFlow ${ }^{2}$, a traffic simulator which supports large-scale traffic signal control. In accordance with tradition (Chen et al., 2020), each green signal is followed by a three-second yellow light and a two-second all-red interval. The phase number is set to eight that is the full phase configuration for a complex intersection and the minimum action duration to 10-second (Wei et al., 2019b).

Datasets In this paper, we take three commonly used realworld traffic datasets ${ }^{3}$ : 1) Jinan (comprises three distinct traffic flow datasets); 2) Hangzhou (comprises two distinct traffic flow datasets) and 3) large-scale scenarios in Manhattan (comprises two distinct traffic flow datasets).

Evaluation metrics Following established research (Wei et al., 2019b; Zhang et al., 2022), we assess the performance of various traffic signal control models by measuring average travel time of vehicles.

Compared methods We select five rule-based baselines Random, Fixed-time (Koonce, 2008), Max-pressure (Varaiya, 2013), Efficient-MP (Wu et al., 2021) and Advanced-MP (Zhang et al., 2022) as baselines for comparison. Besides, six RL-based methods MPLight (Chen et al., 2020), CoLight (Wei et al., 2019b), Efficient-MPLight (Wu et al., 2021), Efficient-CoLight (Wu et al., 2021), Advanced-MPLight (Zhang et al., 2022) and AdvancedCoLight (Zhang et al., 2022) are utilized as learning-based baselines for our methods.

Notably, Advanced-MPLight and Advanced-CoLight are state-of-the-art methods (Gu et al., 2024) and all the hyper-

[^1]Table 1. Performance (the average travel time in seconds) comparison of different algorithms evaluated on 30 independent runs (for learning-based methods) cross real-world datasets (the smaller the better).
| Method |  |  | Jinan | Hangzhou |  |  | Manhattan |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | 1 | 2 | 3 | 1 | 2 | 1 | 2 |
| Traditional methods |  |  |  |  |  |  |  |  |
| Random | avg. | 722.1711 | 644.0502 | 674.3132 | 690.8250 | 641.2051 | 1603.7671 | 1504.7746 |
| Fixed-time | avg. | 514.1358 | 425.3143 | 456.3192 | 575.5564 | 563.8811 | 1582.1029 | 1476.5341 |
| Max-pressure | avg. | 374.5641 | 328.9629 | 332.9403 | 365.0634 | 446.9059 | 1335.7877 | 1121.3834 |
| Efficient-MP | avg. | 366.7037 | 285.7890 | 309.5715 | 320.2789 | 431.9006 | 1369.8349 | 1132.3524 |
| Advance-MP | avg. | 352.9977 | 282.5613 | 303.2879 | 317.7901 | 428.4886 | 1331.5656 | 1091.0796 |
| G2P control | avg. | 353.1016 | 279.4178 | 295.6718 | 311.1354 | 415.1403 | 1279.5890 | 1046.5328 |
| Learning-based methods |  |  |  |  |  |  |  |  |
| MPLight (Chen et al., 2020) | best | 327.6437 | 304.5425 | 303.7150 | 327.3208 | 416.5344 | 1201.2206 | 925.3551 |
|  | avg. | 341.1644(+) | 309.3685(+) | 314.9360(+) | 329.8745(+) | 423.1737(+) | 1240.7652(+) | 961.9344(+) |
|  | std. | 7.9328 | 2.3608 | 7.9433 | 1.5704 | 4.2424 | 32.9315 | 26.7568 |
| CoLight (Wei et al., 2019b) | best | 335.0111 | 298.0151 | 297.3183 | 327.1559 | 424.4160 | 1201.4507 | 928.1192 |
|  | avg. | 585.2686(+) | 330.8309(+) | 449.0182(+) | 329.3097(+) | 478.4843(+) | 1354.3869(+) | 974.2463(+) |
|  | std. | 97.3547 | 88.3939 | 132.4389 | 1.3632 | 46.5520 | 70.0379 | 39.5790 |
| Efficient-MPLight (Wu et al., 2021) | best | 303.4494 | 278.5507 | 276.2241 | 316.2668 | 390.8584 | 1218.0373 | 955.2109 |
|  | avg. | 314.5611(+) | 279.6051(+) | 277.8913(+) | 316.9375(+) | 395.2163(+) | 1269.4947(+) | 1026.0611(+) |
|  | std. | 5.9581 | 0.4852 | 1.1198 | 0.3454 | 3.0347 | 34.9415 | 45.5581 |
| Efficient-CoLight (Wu et al., 2021) | best | 334.6210 | 280.3205 | 285.2552 | 315.7187 | 413.2984 | 1207.1723 | 945.4937 |
|  | avg. | 498.5503(+) | 281.5098(+) | 303.4334(+) | 316.2652(+) | 418.7666(+) | 1280.6021(+) | 980.9108(+) |
|  | std. | 126.8593 | 0.7810 | 43.2528 | 0.2987 | 4.1263 | 40.4760 | 21.8228 |
| Advanced-MPLight (Zhang et al., 2022) | best | 282.4828 | 268.1462 | 265.4618 | 305.8079 | 377.3693 | 1216.9679 | 933.5639 |
|  | avg. | 284.4935(+) | 268.6490(+) | 266.0353(+) | 306.4337(+) | $380.8768(\approx)$ | 1264.5822(+) | 1030.1002(+) |
|  | std. | 1.2856 | 0.2267 | 0.4116 | 0.1522 | 1.7325 | 24.4470 | 46.4305 |
| Advanced-CoLight (Zhang et al., 2022) | best | 290.0361 | 269.9070 | 266.6070 | 306.1686 | 391.7235 | 1172.4191 | 911.8467 |
|  | avg. | 448.6822(+) | 271.2544(+) | 291.7819(+) | 306.7133(+) | 398.2087(+) | 1226.5437(+) | 942.8266(+) |
|  | std. | 114.3992 | 0.7593 | 58.8422 | 0.2148 | 5.7507 | 43.3741 | 15.4605 |
|  | best | 280.9738 | 267.9407 | 264.8071 | 305.5619 | 375.7645 | 1211.8514 | 931.5773 |
|  | avg. | 282.6323 | 268.4085 | 265.3298 | 306.2399 | 379.8963 | 1247.8534(+) | 1010.6038(+) |
|  | std. | 0.8537 | 0.2079 | 0.3866 | 0.2628 | 2.2614 | 23.1139 | 23.4603 |
| G2P-CoLight | best | 288.0631 | 269.9911 | 266.4933 | 306.0583 | 388.2922 | 1167.2658 | 897.1371 |
|  | avg. | 489.1190(+) | 278.7193(+) | 337.0601(+) | 306.7082(+) | 397.0420(+) | 1199.4369 | 919.0087 |
|  | std. | 89.8805 | 21.5407 | 82.6323 | 0.2358 | 13.2278 | 27.8526 | 19.4524 |


The best values (including the best value, average, and standard deviation) for each scenario are highlighted.
The symbols "+", " $\approx$ ", and "-" denote whether the corresponding result is significantly worse than, statistically comparable to, or better than the corresponding highlighted learning-based method.
parameters of baseline methods in this paper follow the recommendations from their respective the original papers. The hyper-parameters of G2P-MPLight and G2P-CoLight also follow the recommendations from the original papers of MPLight and CoLight, respectively. Since random seeds can have a certain impact on RL-based methods, the Wilcoxon rank-sum test (Mann \& Whitney, 1947) at a significance level of 0.05 is conducted with Bonferroni correction (Liao et al., 2024a) for 30 independent runs.

## 5. Results

### 5.1. Overall Performance

We demonstrate the performance of heuristic methods as well as RL-based methods on real-world datasets with respect to the average travel time of vehicles in Table 1. As can be seen in Table 1, the proposed G2P control outperforms all the other heuristic methods in almost all scenarios, except for one small-scale scenario in Jinan where G2P control is slightly worse than Advanced-MP. Although Advanced-MP considers more traffic features, such as vehicle speed, its performance shows a significant gap compared to G2P control in many scenarios. The superior performance of G2P control compared to Efficient-MP indicates that the proposed generalized phase pressure, which accounts for absolute traffic conditions, is more effective in reducing the average travel time of vehicles than efficient pressure, which only considers relative traffic conditions. In addition, Figure 4 demonstrates that G2P control can effectively reduce the average queue length of vehicles than other heuristic-based methods in most scenarios.

Promisingly, the performance of G2P control in many scenarios is close to or even surpasses that of some learningbased methods in small-scale scenarios (i.e., Jinan and Hangzhou). This demonstrates the potential value of G2P. Compared with Advanced-MP, its implementation requires only a simple and commonly used lane feature, whereas Advanced-MP also requires additional information, such as vehicle speed. Compared with learning-based methods, G2P control does not need deep models and intensive training, which is easier to be applied in real-world scenarios than learning-based methods.

It can be seen in Table 1 that CoLight-based performs exceedingly well in large-scale scenarios (i.e., scenarios of Manhattan) but it exhibits convergence instability in smallerscale scenarios, whereas MPLight-based methods demonstrate good convergence stability across all scenarios. G2P-MPLight significantly outperforms all the baselines in scenarios of Jinan and Hangzhou and G2P-CoLight significantly outperforms all the compared algorithms in scenarios of Manhattan. This suggests that in large-scale scenarios, communication among intersections (introduced in CoLight) is more important and can significantly improve the algorithm's performance. However, in small-scale scenarios,

![](https://cdn.mathpix.com/cropped/1fd88fb9-ed34-4706-9a1a-4e04d6807f45-08.jpg?height=672&width=728&top_left_y=234&top_left_x=230)
Figure 2. For each algorithm we used 30 seeds and obtained the mean-curve with 95\% confidence interval presented as shadowed regions. For clarity, only the average value curves are shown after 125 episodes.

the relative complex model of CoLight potentially lead to some convergence instability. Additionally, G2P-MPLight is always significantly better than Advanced-MPLight. This demonstrates the effectiveness of the proposed generalized traffic state.

### 5.2. Convergence

The convergence curves of all RL-based comparison algorithms in scenarios Manhattan1 and Manhattan2 are presented in Figure 2. All the other convergence curves are shown in Appendix B, which show the same patterns as Figure 2. The decentralized manner and relatively simple model in MPLight-based methods exhibit good data efficiency, but without a communication mechanism, it leads to potential performance shortcomings. CoLight-based methods converge more slowly, but they ultimately achieve much better performance. This indicates that the communication mechanism introduced by CoLight has a significant impact on the algorithm's performance in large-scale scenarios. Additionally, by scanning horizontally we can see that the ranking of data efficiency is G2P-CoLight > Efficient-CoLight > Advanced-CoLight. This indicates that the additional information introduced by advanced traffic state reduces the data efficiency, whereas the generalized traffic state does not have this issue and even achieves higher data efficiency while maintaining algorithm performance.

### 5.3. Performance on Unseen Scenarios

We test the performance of the trained models of CoLightbased algorithms on unseen scenarios. To this end, we train

![](https://cdn.mathpix.com/cropped/1fd88fb9-ed34-4706-9a1a-4e04d6807f45-08.jpg?height=481&width=722&top_left_y=241&top_left_x=1109)
Figure 3. The average travel time (the smaller the better) of different algorithms on unseen scenarios.

![](https://cdn.mathpix.com/cropped/1fd88fb9-ed34-4706-9a1a-4e04d6807f45-08.jpg?height=301&width=722&top_left_y=894&top_left_x=1109)
Figure 4. The average queue length (the smaller the better) of different algorithms.

a model on one Mahattan scenario and test on the other Manhattan scenario. The results are presented in Figure 3. It can be seen that G2P-CoLight stills performs better than other compared methods in unseen Manhattan traffic scenarios. This indicates that under different traffic conditions within the same road network, G2P-CoLight demonstrates a certain level of generalization ability.

## 6. Conclusions

This paper introduces a entirely new pressure-based algorithm for TSC, called G2P control, which outperforms the SOTA rule-based algorithm [RQ1]. The newly proposed G2P considers both relative and absolute traffic conditions and is proved to be able to stabilize the queue lengths in traffic in this paper [RQ2]. To effectively represent the traffic conditions at an intersection, a new generalized traffic state is designed based on G2P to improve the performance of RL-based methods for TSC [RQ3]. Experimental results show that G2P can significantly improve the performance of RL-based methods as well as data efficiency.

In the future, we will analyze additional unstructured traffic data, such as vehicle routes enabled by the development of the Internet of Vehicles, and develop a more precise traffic state representation based on theoretical justification to further optimize TSC methods.

## References

Anokye, M., Abdul-Aziz, A., Annin, K., and Oduro, F. T. Application of queuing theory to vehicular traffic at signalized intersection in kumasi-ashanti region, ghana. American International Journal of Contemporary Research, 3(7):23-29, 2013.

Arel, I., Liu, C., Urbanik, T., and Kohls, A. G. Reinforcement learning-based multi-agent system for network traffic signal control. IET Intelligent Transport Systems, 4 (2):128-135, 2010.

Buckholz, J. W. Introduction to traffic signal phasing. CE-Dengineering. com: An Online Continuing Education Provider for Professional Engineers; CEDengineering. com: Woodcliff Lake, NJ, USA, pp. 1-27, 2023.

Chen, C., Wei, H., Xu, N., Zheng, G., Yang, M., Xiong, Y., Xu, K., and Li, Z. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI conference on artificial intelligence, volume 34, pp. 3414-3421, 2020.

Chen, W., Yang, S., Li, W., Hu, Y., Liu, X., and Gao, Y. Learning multi-intersection traffic signal control via coevolutionary multi-agent reinforcement learning. IEEE Transactions on Intelligent Transportation Systems, 2024.

Chu, K.-F., Lam, A. Y., and Li, V. O. Traffic signal control using end-to-end off-policy deep reinforcement learning. IEEE Transactions on Intelligent Transportation Systems, 23(7):7184-7195, 2021.

Da, L., Gao, M., Mei, H., and Wei, H. Prompt to transfer: Sim-to-real transfer for traffic signal control with prompt learning. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pp. 82-90, 2024.

El-Tantawy, S., Abdulhai, B., and Abdelgawad, H. Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto. IEEE transactions on Intelligent transportation systems, 14(3):1140-1150, 2013.

Gu, Y., Zhang, K., Liu, Q., Gao, W., Li, L., and Zhou, J. πlight: Programmatic interpretable reinforcement learning for resource-limited traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pp. 21107-21115, 2024.

Hu, Y., Wang, W., Jia, H., Wang, Y., Chen, Y., Hao, J., Wu, F., and Fan, C. Learning to utilize shaping rewards: A new approach of reward shaping. Advances in Neural Information Processing Systems, 33:15931-15941, 2020.

Koonce, P. Traffic signal timing manual. technical report. Kittelson \& Associates, Inc., Portland, OR, USA, Tech. Rep. FHWA-HOP-08-024, 2008.

Kouvelas, A., Lioris, J., Fayazi, S. A., and Varaiya, P. Maximum pressure controller for stabilizing queues in signalized arterial networks. Transportation Research Record, 2421(1):133-141, 2014.

Lai, S., Xu, Z., Zhang, W., Liu, H., and Xiong, H. Large language models as traffic signal control agents: Capacity and opportunity. arXiv preprint arXiv:2312.16044, 2023.

Lee, M. and Atkison, T. Vanet applications: Past, present, and future. Vehicular Communications, 28:100310, 2021.

Liao, X.-C., Hu, X.-M., Chen, X.-L., Mei, Y., Jia, Y.-H., and Chen, W.-N. Learning to communicate among agents for large-scale dynamic path planning with genetic programming hyper-heuristic. IEEE Transactions on Artificial Intelligence, 2024a.

Liao, X.-C., Mei, Y., and Zhang, M. Learning traffic signal control via genetic programming. In Proceedings of the Genetic and Evolutionary Computation Conference, pp. 924-932, 2024b.

Liu, M., Deng, J., Xu, M., Zhang, X., and Wang, W. Cooperative deep reinforcement learning for traffic signal control. In 23rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD), Halifax, volume 2017, 2017.

Mann, H. B. and Whitney, D. R. On a test of whether one of two random variables is stochastically larger than the other. The annals of mathematical statistics, pp. 50-60, 1947.

Miller, A. J. Settings for fixed-cycle traffic signals. Journal of the Operational Research Society, 14(4):373-386, 1963.

Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., et al. Human-level control through deep reinforcement learning. nature, 518(7540): 529-533, 2015.

Noaeen, M., Naik, A., Goodman, L., Crebo, J., Abrar, T., Abad, Z. S. H., Bazzan, A. L., and Far, B. Reinforcement learning in urban network traffic signal control: A systematic literature review. Expert Systems with Applications, 199:116830, 2022.

Sutton, R. S. and Barto, A. G. Reinforcement learning: An introduction. MIT press, 2018.

Van der Pol, E. and Oliehoek, F. A. Coordinated deep reinforcement learners for traffic light control. Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016), 8:21-38, 2016.

Varaiya, P. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36:177-195, 2013.

Wang, M., Pang, A., Kan, Y., Pun, M.-O., Chen, C. S., and Huang, B. Llm-assisted light: Leveraging large language model capabilities for human-mimetic traffic signal control in complex urban environments. arXiv preprint arXiv:2403.08337, 2024.

Wei, H., Zheng, G., Yao, H., and Li, Z. Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery \& data mining, pp. 2496-2505, 2018.

Wei, H., Chen, C., Zheng, G., Wu, K., Gayah, V., Xu, K., and Li, Z. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining, pp. 1290-1298, 2019a.

Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., Zhang, W., Zhu, Y., Xu, K., and Li, Z. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management, pp. 1913-1922, 2019b.

Wei, H., Zheng, G., Gayah, V., and Li, Z. Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation. ACM SIGKDD Explorations Newsletter, 22(2):12-18, 2021.

Wu, Q., Zhang, L., Shen, J., Lü, L., Du, B., and Wu, J. Efficient pressure: Improving efficiency for signalized intersections. arXiv preprint arXiv:2112.02336, 2021.

Xu, B., Wang, Y., Wang, Z., Jia, H., and Lu, Z. Hierarchically and cooperatively learning traffic signal control. In Proceedings of the AAAI conference on artificial intelligence, volume 35, pp. 669-677, 2021.

Zhang, L., Wu, Q., Shen, J., Lü, L., Du, B., and Wu, J. Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control. In International Conference on Machine Learning, pp. 26645-26654. PMLR, 2022.

Zheng, G., Xiong, Y., Zang, X., Feng, J., Wei, H., Zhang, H., Li, Y., Xu, K., and Li, Z. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management, pp. 1963-1972, 2019a.

Zheng, G., Zang, X., Xu, N., Wei, H., Yu, Z., Gayah, V., Xu, K., and Li, Z. Diagnosing reinforcement learning for traffic signal control. arXiv preprint arXiv:1905.04716, 2019b.

## Appendix

## A. Proof of Theorem 1

For each turn movement $\mathcal{T}=\left(\mathcal{R}^{\text {in }}, \mathcal{R}^{\text {out }}\right)$ with its corresponding incoming lanes $\mathcal{L} \Rightarrow$ (if $\mathcal{L} \equiv$ is an internal lane set, i.e., $\mathcal{R}^{\text {in }} \in \mathcal{R}_{\text {int }}$ ), the queue length on lanes $\mathcal{L} \equiv$ can be update as follows:

$$
\begin{aligned}
Q\left(\mathcal{L}^{\Rightarrow}\right)(t+1) & =Q\left(\mathcal{L}^{\Rightarrow}\right)(t)-\left[C_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right] \\
& +\sum_{k}\left[C_{\mathcal{R}_{k}}\left(\mathcal{L}^{\Rightarrow}\right)(t+1) A\left(\mathcal{R}_{k}, \mathcal{L}^{\Rightarrow}\right)(t) \wedge Q\left(\mathcal{R}_{k}\right)(t)\right]
\end{aligned}
$$

where $z \wedge y=\min \{z, y\}, Q(\mathcal{L} \Rightarrow)(t)$ is the length of these homogeneous lanes at the beginning of period $t . C_{a}(b)(t)$ is non-negative bounded iid random variables with mean value equal to the service or saturation flow rate $c_{a}(b)$, the second term indicates that up to $C_{a}(b)(t+1)$ vehicles will leave lane set $a$ and they will be routed to lane set $b$. When $A(\mathcal{T})(t)=1$, the turn movement $\mathcal{T}=\left(\mathcal{R}^{\text {in }}, \mathcal{R}^{\text {out }}\right)$ is actuated.

If $\mathcal{L} \equiv \in \mathcal{R}^{\text {in }}$ is an entry lane set, it means that external vehicles can enter the road network through these lanes, i.e., $\mathcal{R}^{\text {in }} \in \mathcal{R}_{\text {entry }}$, for each turn movement $\mathcal{T}=\left(\mathcal{R}^{\text {in }}, \mathcal{R}^{\text {out }}\right)$ with its corresponding incoming lanes $\mathcal{L} \equiv$, the queue length on lanes $\mathcal{L} \equiv$ can be update as follows:

$$
Q\left(\mathcal{L}^{\Rightarrow}\right)(t+1)=Q\left(\mathcal{L}^{\Rightarrow}\right)(t)-\left[C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right]+d_{\mathcal{L}} \Rightarrow(t+1)
$$

where $d_{\mathcal{L} \Rightarrow}(t+1)$ is the exogenous demands with expected rate $d_{\mathcal{L}} \Rightarrow$ vehicles per period, which $d_{\mathcal{L}} \Rightarrow$ is the exogenous flow of vehicles in lanes $\mathcal{L} \equiv$ per period.
Let $A(t)=u^{*}(Q(t))$ be the phase signal control selected by the G2P control policy (9) in paper. The update method of queue length is given by (A.19) and (A.20). For any state $Q \in \mathcal{Q}$, let $|Q|^{2}=\sum_{\mathcal{T}}[Q(\mathcal{L} \Rightarrow)]^{2}$ be the sum of squares of all the lane lengths. We will show that there exist $q<\inf$ and $\epsilon>0$ such that under $u^{*}$ :

$$
E\left\{|Q(t+1)|^{2}-|Q(t)|^{2} \mid Q(t)\right\} \leqslant q-\epsilon|Q(t)|, t=1,2, \ldots
$$

Suppose (A.21) holds. Taking (unconditional) expectations and summing over $t=1, \ldots, T$ gives:

$$
E|Q(T+1)|^{2}-E|Q(1)|^{2} \leqslant q T-\epsilon \sum_{t=1}^{T} E|Q(t)|,
$$

and so,

$$
\epsilon \frac{1}{T} E|Q(t)| \leqslant q+\frac{1}{T} E|Q(1)|^{2}-\frac{1}{T} E|Q(T+1)|^{2} \leqslant q+\frac{1}{T} E|Q(1)|^{2},
$$

which indicates

$$
\frac{1}{T} E|Q(t)| \leqslant \frac{q}{c}
$$

it immediately implies the stability condition (16) in paper. Now our goal is to prove that inequality (A.21) holds. For convenience, in the subsequent sections, this paper uses $\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}$ to denote $\mathcal{L} \Rightarrow \in \mathcal{R}^{\text {in }}$, where $\mathcal{R}^{\text {in }} \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}$, and similarly for other cases.

## A.1. Proof of (A.21)

Let $A(t)=u(Q(t))$ be any feedback G2P control policy. Recall that $Q(t+1)$ is given by (A.19) and (A.20). Define the array $\delta=\{\delta(\mathcal{L} \Rightarrow)\}$ by $\delta=Q(t+1)-Q(t)$, so

For $\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }}$ :

$$
\delta\left(\mathcal{L}^{\Rightarrow}\right)=-\left[C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right]+\sum_{k}\left[C_{\mathcal{R}_{k}}\left(\mathcal{L}^{\Rightarrow}\right)(t+1) A\left(\mathcal{R}_{k}, \mathcal{L}^{\Rightarrow}\right)(t) \wedge Q\left(\mathcal{R}_{k}\right)(t)\right]
$$

For $\mathcal{L} \equiv \in \mathcal{R}_{\text {entry }}$ :

$$
\delta\left(\mathcal{L}^{\Rightarrow}\right)=-\left[C_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right]+d_{\mathcal{L} \Rightarrow}(t+1),
$$

For any two array $Y=\{y(\mathcal{L})\}$ and $Z=\{z(\mathcal{L})\}$, let $Y^{T} Z=\sum_{\mathcal{T}} Y(\mathcal{L}) Z(\mathcal{L})$. So $|Q(t+1)|^{2}=Q(t+1)^{T} Q(t+1)$. Hence:

$$
|Q(t+1)|^{2}-|Q(t)|^{2}=|Q(t)+\delta|^{2}-|Q(t)|^{2}=2 Q(t)^{T} \delta+|\delta|^{2}=2 \sigma+\theta
$$

## A.1.1. Bound on $\sigma$

$$
\begin{aligned}
& \sigma=Q(t)^{T} \delta=-\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }}} Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\left[C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right] \\
& +\sum_{\mathcal{R}_{k}} \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }}} Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \sum_{k}\left[C_{\mathcal{R}_{k}}\left(\mathcal{L}^{\Rightarrow}\right)(t+1) A\left(\mathcal{R}_{k}, \mathcal{L}^{\Rightarrow}\right)(t) \wedge Q\left(\mathcal{R}_{k}\right)(t)\right] \\
& +\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {entry }}} Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\left\{-\left[C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right]+d_{\mathcal{L}} \Rightarrow(t+1)\right\} \\
& =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}}\left[C_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right]\left\{-Q\left(\mathcal{L}^{\Rightarrow}\right)(t)+\sum Q\left(\mathcal{R}^{\text {out }}\right)(t)\right\}+\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}^{\text {entry }}} d_{\mathcal{L} \Rightarrow}(t+1) Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}}\left[C_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right]\left\{-\left(Q\left(\mathcal{L}^{\Rightarrow}\right)-Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)-\sum_{\mathcal{L} \in \mathcal{R}^{\text {out }}} Q(\mathcal{L})\right)-Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)\right\} \\
& +\sum_{\mathcal{L} \in \mathcal{R}_{\text {entry }}} d_{\mathcal{L} \Rightarrow}(t+1) Q\left(\mathcal{L}^{\Rightarrow}\right)(t)
\end{aligned}
$$

since $C_{a}(b)(t+1)$ is independent of $Q(t)$

$$
\begin{aligned}
& E\left\{\left[C_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right] Q\left(\mathcal{R}^{\text {out }}\right)(t) \mid Q(t)\right\} \\
& =E\left\{E\left\{\left[C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right] Q\left(\mathcal{R}^{\text {out }}\right)(t) \mid C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1), Q(t)\right\} \mid Q(t)\right\} \\
& =E\left\{\left[C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right] \mid Q(t)\right\} Q\left(\mathcal{R}^{\text {out }}\right)(t)
\end{aligned}
$$

By (9) in paper: $\mathbb{P}(\mathcal{T})(t)=\mathbb{P}(\mathcal{T})(Q(t))=Q(\mathcal{L} \Rightarrow)-Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)-\sum_{\mathcal{L} \in \mathcal{R}^{\text {out }}} Q(\mathcal{L})$, so:

$$
\begin{aligned}
E\{\sigma \mid Q(t)\} & =-\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}} E\left\{C_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\} \mathbb{P}(\mathcal{T})(t) \\
& -\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}} E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\} Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& +\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {entry }}} d_{\mathcal{L} \Rightarrow Q(\mathcal{L})}(t)
\end{aligned}
$$

Next, using (12) and (13) in paper:

$$
\begin{aligned}
& \qquad \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{L} \in \mathcal{R}^{\text {out }}} f_{\mathcal{L}} \Rightarrow p\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right) \mathbb{P}(\mathcal{T})=\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{L} \in \mathcal{R}^{\text {out }}} f_{\mathcal{L}} \Rightarrow p\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right)\left[Q\left(\mathcal{L}^{\Rightarrow}\right)-Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)-\sum_{\mathcal{L} \in \mathcal{R}^{\text {out }}} Q(\mathcal{L})\right] \\
& =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{L} \in \mathcal{R}^{\text {out }}} f_{\mathcal{L}} \Rightarrow p\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right) Q\left(\mathcal{L}^{\Rightarrow}\right)-\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{L} \in \mathcal{R}^{\text {out }}} f_{\mathcal{L}} \Rightarrow p\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right) Q^{-}\left(\mathcal{L}^{\Rightarrow}\right) \\
& \left.=\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}} f_{\mathcal{L}} \Rightarrow\left[\sum_{\mathcal{L} \in \mathcal{R}^{\text {out }}} f_{\mathcal{L}} \Rightarrow p\left(\mathcal{L} \mid \mathcal{L}^{\text {out }}\right)\right] \sum_{\mathcal{L} \in \mathcal{R}^{\text {out }}} Q\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right)\right] Q\left(\mathcal{L}^{\Rightarrow}\right)-\sum_{\mathcal{L} \in \mathcal{R}^{\text {out }} \in \mathcal{R}_{\text {int }}} f_{\mathcal{L}} Q(\mathcal{L})-\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}} f_{\mathcal{L}} \Rightarrow\left[\sum_{\mathcal{L} \in \mathcal{R}^{\text {out }}} p\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right)\right] Q^{-}\left(\mathcal{L}^{\Rightarrow}\right) \\
& =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}} f_{\mathcal{L} \Rightarrow} Q\left(\mathcal{L}^{\Rightarrow}\right)-\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }}} f_{\mathcal{L} \Rightarrow Q\left(\mathcal{L}^{\Rightarrow}\right)}-\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}} f_{\mathcal{L}} Q^{-}\left(\mathcal{L}^{\Rightarrow}\right) \\
& =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {entry }}} f_{\mathcal{L} \Rightarrow} Q\left(\mathcal{L}^{\Rightarrow}\right)-\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}} f_{\mathcal{L}} \Rightarrow Q^{-}\left(\mathcal{L}^{\Rightarrow}\right) \\
& =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {entry }}} d_{\mathcal{L}} Q\left(\mathcal{L}^{\Rightarrow}\right)-\sum_{\mathcal{L} \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}} f_{\mathcal{L} \Rightarrow} Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)
\end{aligned}
$$

Therefore,

$$
\begin{aligned}
& E\{\sigma \mid Q(t)\}=-\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\} \mathbb{P}(\mathcal{T})(t) \\
& -\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\} Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& +\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {entry }}} \sum_{\mathcal{R}^{\text {out }}} d_{\mathcal{L}} \Rightarrow(t+1) Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& =-\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\} \mathbb{P}(\mathcal{T})(t) \\
& -\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R} \text { out }} E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\} Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& +\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} f_{\mathcal{L}} \Rightarrow p\left(\mathcal{L} \mid \mathcal{L}^{\Rightarrow}\right) \mathbb{P}(\mathcal{T})+\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} f_{\mathcal{L}} \Rightarrow Q^{-}\left(\mathcal{L}^{\Rightarrow}\right) \\
& =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left(f_{\mathcal{L}} \Rightarrow-E\left\{C_{\mathcal{L}}^{\Rightarrow}\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\}\right) \mathbb{P}(\mathcal{T})(t) \\
& +\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left(f_{\mathcal{L}} \Rightarrow-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\}\right) Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& =\xi_{1}+\xi_{2}
\end{aligned}
$$

A.1.2. Bound on $\xi_{1}$

We can have:

$$
\begin{aligned}
& \xi_{1}=\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left(f_{\mathcal{L}} \Rightarrow-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\}\right) \mathbb{P}(\mathcal{T})(t) \\
& =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R} \text { out }}\left[f_{\mathcal{L}} \Rightarrow-c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t) A(\mathcal{T})\right] \mathbb{P}(\mathcal{T})(t) \\
& +\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {in }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q(\mathcal{L} \Rightarrow)(t)\right\}\right] \mathbb{P}(\mathcal{T})(t) \\
& =\xi_{1}^{1}+\xi_{1}^{2}
\end{aligned}
$$

with

$$
\begin{gathered}
\xi_{1}^{1}=\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[f_{\mathcal{L}} \Rightarrow-c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t) A(\mathcal{T})\right] \mathbb{P}(\mathcal{T})(t) \\
\xi_{1}^{2}=\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}_{\text {out }}}\left[c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q(\mathcal{L} \Rightarrow)(t)\right\}\right] \mathbb{P}(\mathcal{T})(t)
\end{gathered}
$$

Lemma 1. For all $\mathcal{T}=\left(\mathcal{R}^{\text {in }}, \mathcal{R}^{\text {out }}\right)$ with its corresponding incoming lanes $\mathcal{L} \#$ and $t$,

$$
\xi_{1}^{2} \leqslant \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)
$$

Proof. The function $c \mapsto c \wedge Q$ is concave in $c$. Hence:

$$
\begin{aligned}
E\left\{C_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\} & \leqslant E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) \mid Q(t)\right\} \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& =c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& \leqslant c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)
\end{aligned}
$$

Let $\bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)$ be the maximum value of the random service rate $C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t)$, since $\mathbb{P}(\mathcal{T})(t) \leqslant Q(\mathcal{L} \Rightarrow)(t), A(\mathcal{T})(t)$ is
a 0-1 function of $Q(t)$, we can get:

$$
\begin{aligned}
\xi_{1}^{2} & \leqslant \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right\}\right] Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& = \begin{cases}{\left[c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q(\mathcal{L} \Rightarrow)(t) \mid Q(t)\right\}\right] Q(\mathcal{L} \Rightarrow)(t),} & \text { if } Q(\mathcal{L} \Rightarrow) \leqslant \bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \\
0, & \text { if } Q(\mathcal{L} \Rightarrow)>\bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)\end{cases}
\end{aligned}
$$

Therefore:

$$
0 \leqslant \xi_{1}^{2} \leqslant \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} c_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right) \bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)
$$

which proves the lemma.
Lemma 2. If the G2P control policy $u^{*}$ is used and $d \in D$ (feasible demand set) there exists $\epsilon>0$ such that:

$$
\xi_{1}^{1} \leqslant-\epsilon|Q(t)|
$$

Proof. Let $A^{*}(t)=u^{*}(Q(t))$, By (17) in paper,

$$
\sum A^{*}(\mathcal{T})(t) c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \mathbb{P}((T))(t)=\max \sum A(\mathcal{T}) c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \mathbb{P}(\mathcal{T})(t)=\max \sum \Sigma_{A}(\mathcal{T}) c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \mathbb{P}(\mathcal{T})(t)
$$

Since $d$ is a feasible demand (i.e., $d \in D$ ), there exist $\epsilon>0$ such that $c_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right) \Sigma_{A}^{+}(\mathcal{T})>f_{\mathcal{L}} \Rightarrow+\epsilon$ for all $\mathcal{T}=\left(\mathcal{R}^{\text {in }}, \mathcal{R}^{\text {out }}\right)$ with its corresponding incoming lanes $\mathcal{L} \Rightarrow$ when $0 \leqslant \Sigma \leqslant \Sigma^{+}$. Hence for fixed $t$, there exists $\Sigma$ such that:

$$
\Sigma_{A}(\mathcal{T}) c_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right)= \begin{cases}f_{\mathcal{L}} \Rightarrow+\epsilon, & \text { if } \mathbb{P}(\mathcal{T})(t)>0 \\ 0, & \text { if } \mathbb{P}(\mathcal{T})(t) \leqslant 0\end{cases}
$$

Then,

$$
\begin{aligned}
\xi_{1}^{1} & =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[f_{\mathcal{L}} \Rightarrow-c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) A^{*}(\mathcal{T})(t)\right] \mathbb{P}(\mathcal{T})(t) \\
& \leqslant \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[f_{\mathcal{L}} \Rightarrow-\Sigma_{A}(\mathcal{T}) c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)\right] \mathbb{P}(\mathcal{T})(t) \\
& =-\epsilon \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} \mathbb{P}^{+}(\mathcal{T})(t)+\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} f_{\mathcal{L}} \Rightarrow p\left(\mathcal{R}^{\text {out }} \mid \mathcal{L}^{\Rightarrow}\right) \mathbb{P}^{-}(\mathcal{T})(t) \\
& \leqslant-\epsilon|\mathbb{P}(\mathcal{T})(t)|
\end{aligned}
$$

Above $\mathbb{P}^{+}=\max \{\mathbb{P}, 0\}, \mathbb{P}^{-}=\max \{-\mathbb{P}, 0\}$.
Since the array $\mathbb{P}(\mathcal{T})=Q(\mathcal{L} \Rightarrow)-Q^{-}(\mathcal{L} \Rightarrow)-\sum_{\mathcal{L} \in \mathcal{R}^{\text {out }}} Q(\mathcal{L})$ is a linear function of the array $Q=\{Q(\mathcal{L} \Rightarrow)\}$, there exists $\zeta>0$ such that:

$$
\sum|\mathbb{P}(\mathcal{T})| \geqslant \zeta|Q(t)|
$$

which, together with (A.43) gives

$$
\xi_{1}^{1} \leqslant-\epsilon \zeta|Q(t)|
$$

which proves the Lemma 2.
A.1.3. Bound on $\xi_{2}$

We can have:

$$
\begin{aligned}
& \xi_{2}=\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}_{\text {out }}}\left(f_{\mathcal{L}} \Rightarrow-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \mid Q(t)\right\}\right) Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[f_{\mathcal{L}} \Rightarrow-c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t) A(\mathcal{T})\right] Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& +\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right\}\right] Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& =\xi_{2}^{1}+\xi_{2}^{2}
\end{aligned}
$$

with

$$
\begin{gathered}
\xi_{2}^{1}=\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[f_{\mathcal{L}} \Rightarrow-c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t) A(\mathcal{T})\right] Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
\xi_{2}^{2}=\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}_{\text {out }}}\left[c_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right)-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right\}\right] Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t)
\end{gathered}
$$

Lemma 3. For all $\mathcal{T}=\left(\mathcal{R}^{\text {in }}, \mathcal{R}^{\text {out }}\right)$ with its corresponding incoming lanes $\mathcal{L} \#$ and $t$,

$$
\xi_{2}^{2} \leqslant \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)
$$

Proof. Since $Q^{-}(\mathcal{L} \#)(t) \leqslant Q(\mathcal{L} \equiv)(t), A(\mathcal{T})(t)$ is a 0-1 function of $Q(t)$, we can get:

$$
\begin{aligned}
\xi_{2}^{2} & \leqslant \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R} \text { out }}\left[c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q\left(\mathcal{L}^{\Rightarrow}\right)(t)\right\}\right] Q\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& = \begin{cases}{\left[c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)-E\left\{C_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1) A(\mathcal{T})(t) \wedge Q(\mathcal{L} \Rightarrow)(t) \mid Q(t)\right\}\right] Q(\mathcal{L} \Rightarrow)(t),} & \text { if } Q(\mathcal{L} \Rightarrow) \leqslant \bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \\
0, & \text { if } Q(\mathcal{L} \Rightarrow)>\bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)\end{cases}
\end{aligned}
$$

Therefore:

$$
0 \leqslant \xi_{2}^{2} \leqslant \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)
$$

which proves the lemma 3.
Lemma 4. If the G2P control policy $u^{*}$ is used and $d \in D$ (feasible demand set) there exists $\epsilon>0$ such that:

$$
\xi_{2}^{1} \leqslant-\epsilon|Q(t)|
$$

Proof. According to Lemma 2, we can get:
there exist $\epsilon>0$ such that $c_{\mathcal{L} \Rightarrow}\left(\mathcal{R}^{\text {out }}\right) \Sigma_{A}^{+}(\mathcal{T})>f_{\mathcal{L}} \Rightarrow+\epsilon$ for all $\mathcal{T}=\left(\mathcal{R}^{\text {in }}, \mathcal{R}^{\text {out }}\right)$ with its corresponding incoming lanes $\mathcal{L} \equiv$ when $0 \leqslant \Sigma \leqslant \Sigma^{+}$.
Then,

$$
\begin{aligned}
\xi_{2}^{1} & =\sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[f_{\mathcal{L}} \Rightarrow-c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) A^{*}(\mathcal{T})(t)\right] Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& \leqslant \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}}\left[f_{\mathcal{L}} \Rightarrow-\Sigma(\mathcal{T}) c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)\right] Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t) \\
& =-\epsilon Q^{-}\left(\mathcal{L}^{\Rightarrow}\right)(t)
\end{aligned}
$$

Above $Q^{-}(\mathcal{L} \Rightarrow)$ can be seen as a linear function of the array $Q=\{Q(\mathcal{L} \Rightarrow)\}$, there exists $\phi>0$ such that:

$$
Q^{-}\left(\mathcal{L}^{\#}\right)=\phi|Q(t)|
$$

which, together with (A.43) gives

$$
\xi_{2}^{1} \leqslant-\epsilon \phi|Q(t)|
$$

which proves the Lemma 4.
Combining Lemmas 1, 2, 3, and 4 gives the upper bound:

$$
E\{\sigma \mid Q(t)\} \leqslant-\epsilon|Q(t)|+2 \cdot \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)
$$

## A.2. Bound on $\theta$

From (A.25) and (A.26), we can have the bounds:

$$
\begin{gathered}
\left|\delta\left(\mathcal{L}^{\Rightarrow}\right)\right| \leqslant \max \left\{\bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right), \sum_{\mathcal{R}_{k}} \bar{C}_{\mathcal{R}_{k}}\left(\mathcal{L}^{\Rightarrow}\right)\right\}, \quad \mathcal{L}^{\Rightarrow} \in \mathcal{R}_{\text {int }} \\
\left|\delta\left(\mathcal{L}^{\Rightarrow}\right)\right| \leqslant \max \left\{\bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right), \bar{d}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)\right\}, \quad \mathcal{L}^{\Rightarrow} \in \mathcal{R}_{\text {entry }}
\end{gathered}
$$

in which $\bar{d}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)$ is the maximum value of the random demand $d_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)(t+1)$. Let $\Omega$ be the maximum value of all these bounds. Then:

$$
\theta=|\delta|^{2} \leqslant B \Omega^{2}
$$

in which $B$ is the total number of lanes in the traffic network.
From the above, it can be concluded that:

$$
E\left\{Q|t+1|^{2}-|Q(t)|^{2} \mid Q(t)\right\}=E\{2 \sigma+\theta \mid Q(t)\} \leqslant-2 \epsilon|Q(t)|+2 \sum_{\mathcal{L} \Rightarrow \in \mathcal{R}_{\text {int }} \cup \mathcal{R}_{\text {entry }}, \mathcal{R}^{\text {out }}} c_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right) \bar{C}_{\mathcal{L}} \Rightarrow\left(\mathcal{R}^{\text {out }}\right)+B \Omega^{2}
$$

This proves (A.21), which indicates that G2P control policy $u^{*}$ is stabilizing on any-homogeneous-lane road networks.

## B. Convergence Curves

![](https://cdn.mathpix.com/cropped/1fd88fb9-ed34-4706-9a1a-4e04d6807f45-16.jpg?height=1034&width=1656&top_left_y=1129&top_left_x=208)
Figure 5. Convergence curves of different algorithms in different scenarios. For each algorithm we used 30 seeds and obtained the mean-curve with 95\% confidence interval presented as shadowed regions. MPLight-based methods consistently achieve faster convergence efficiency compared to CoLight-based methods. As the scale increases (from Jinan to Hangzhou), the advantages of G2P-CoLight become increasingly evident.


[^0]:    ${ }^{1}$ Centre for Data Science and Artificial Intelligence \& School of Engineering and Computer Science, Victoria University of Wellington, Wellington, New Zealand. Correspondence to: Xiao-Cheng Liao [xiaocheng@ecs.vuw.ac.nz](mailto:xiaocheng@ecs.vuw.ac.nz).

[^1]:    ${ }^{2}$ https://cityflow-project.github.io
    ${ }^{3}$ https://traffic-signal-control.github.io/

