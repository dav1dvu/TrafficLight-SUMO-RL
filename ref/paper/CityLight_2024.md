# CityLight: A Neighborhood-inclusive Universal Model for Coordinated City-scale Traffic Signal Control 

Jinwei Zeng<br>Department of Electronic Engineering, Tsinghua University<br>Beijing, China

Chao Yu<br>Department of Electronic Engineering, Tsinghua University<br>Beijing, China

Xinyi Yang<br>Department of Electronic Engineering, Tsinghua University<br>Beijing, China

Wenxuan Ao<br>Department of Electronic Engineering, Tsinghua University<br>Beijing, China

Qianyue Hao<br>Department of Electronic Engineering, Tsinghua University<br>Beijing, China

Jian Yuan<br>Department of Electronic Engineering, Tsinghua University<br>Beijing, China

Yong Li<br>Department of Electronic Engineering, Tsinghua University<br>Beijing, China

Yu Wang<br>Department of Electronic Engineering, Tsinghua University<br>Beijing, China

Huazhong Yang<br>Department of Electronic Engineering, Tsinghua University<br>Beijing, China


#### Abstract

City-scale traffic signal control (TSC) involves thousands of heterogeneous intersections with varying topologies, making cooperative decision-making across intersections particularly challenging. Given the prohibitive computational cost of learning individual policies for each intersection, some researchers explore learning a universal policy to control each intersection in a decentralized manner, where the key challenge is to construct a universal representation method for heterogeneous intersections. However, existing methods are limited to universally representing information of heterogeneous ego intersections, neglecting the essential representation of influence from their heterogeneous neighbors. Universally incorporating neighborhood information is nontrivial due to the intrinsic complexity of traffic flow interactions, as well as the challenge of modeling collective influences from neighbor intersections. To address these challenges, we propose CityLight, which learns a universal policy based on representations obtained with two major modules: a Neighbor Influence Encoder to explicitly model neighbor's influence with specified traffic flow relation and connectivity to the ego intersection; a Neighbor Influence Aggregator to attentively aggregate the influence of neighbors based on their mutual competitive relations. Extensive experiments on five city-scale datasets, ranging from 97 to 13,952 intersections, confirm the efficacy of CityLight, with an average throughput improvement of 11.68\% and a lift of $22.59 \%$ for generalization. Our codes and datasets are released: https://github.com/JinweiZzz/CityLight.


## CCS Concepts

- Do Not Use This Code → Generate the Correct Terms for Your Paper; Generate the Correct Terms for Your Paper; Generate the Correct Terms for Your Paper; Generate the Correct Terms for Your Paper.


## Keywords

Traffic Signal Control, Multi-agent Reinforcement Learning, Universal Representations

## ACM Reference Format:

Jinwei Zeng, Chao Yu, Xinyi Yang, Wenxuan Ao, Qianyue Hao, Jian Yuan, Yong Li, Yu Wang, and Huazhong Yang. 2018. CityLight: A Neighborhoodinclusive Universal Model for Coordinated City-scale Traffic Signal Control. In Proceedings of Make sure to enter the correct conference title from your rights confirmation email (Conference acronym 'XX). ACM, New York, NY, USA, 10 pages. https://doi.org/XXXXXXX.XXXXXXX

## 1 Introduction

Given the severe traffic congestion in modern metropolitan cities [1], developing effective traffic signal control (TSC) methods for cityscale traffic management becomes imperative. With the goal of ensuring the smooth passing of vehicles inside and between intersections, TSC methods are expected to greatly improve traffic efficiency [3], reduce congestion [20], and decrease vehicle emissions [31].

Despite great efforts in TSC, cooperative decision-making across thousands of heterogeneous intersections with varying topologies and arbitrary scales is still at a preliminary stage and has shortcomings. Conventional methods [8,15] rely on human-crafted decision rules and lack flexibility in addressing complex traffic dynamics. Multi-agent reinforcement learning (MARL) methods excel in flexibility by adaptively learning optimal strategies based on environmental feedback, but the city-scale optimization urges the construction of a universal policy for resource and training efficiency considerations. However, since universal policy methods assign a shared policy network for heterogeneous intersections, a key point here is to universally represent these intersections with varying topologies

![](https://cdn.mathpix.com/cropped/76df5f5f-79f8-42eb-b4d0-e4e2776cbd25-02.jpg?height=374&width=808&top_left_y=322&top_left_x=208)
Figure 1: Diverse and intricate neighbor intersection traffic flow relations come from (a) heterogeneity of neighbor intersections that causes inconsistent phase compositions; (b) arbitrary connecting directions and connectivity from neighbor intersections to ego intersection.

and physical properties so that the shared policy can effectively interpret and generalize across diverse intersections. Nevertheless, existing universal policy methods are limited to achieving the representation of heterogeneous ego intersections' information [10, 12]. The effective universal representation of neighbor intersection influences is insufficiently addressed, leaving space for performance improvement.

Universally representing and aggregating neighborhood influences to enhance cooperation in the learned universal policy is non-trivial and challenging. Firstly, heterogeneous neighbor intersections have inconsistent traffic flow relations to the ego intersection (Fig 1(a)), and the diversity is even exacerbated by their arbitrary connecting directions and connectivity (indicated by distance and number of connecting lanes) (Fig 1(b)). Representing neighbor intersections' influences under the varying traffic flow relation and connectivity in an aligned measure is challenging. Secondly, the rotational symmetry of intersections governs the inherent competitive and collaborative relationships between neighboring intersections, increasing the complexity of modeling their combined influences when aggregating their representations.

To address this challenge, we propose CityLight, a MARL-based method to learn a universal policy based on representations that consider the influences of heterogeneous neighbor intersections. Built on the parameter-sharing Multi-Agent Proximal Policy Optimization (MAPPO) algorithm [25], CityLight comprises two major modules to universally representing the intricate neighbor influences: a Neighbor Influence Encoder to project neighbor observations onto a uniform influence space based on specified traffic relations and connectivities to the ego intersection; a Neighbor Influence Aggregator to attentively fuse neighbor intersections' influence representations based on their mutual collaborative and competitive relations. We further introduce a neighborhood-inclusive reward design to better incorporate neighborhood outcomes into the optimization process. Extensive experiments on five datasets that comprise 97 to 13952 heterogeneous real-world intersections show that CityLight consistently outperforms both state-of-the-art universal policy models and individual policy methods, bringing an average 11.68\% lift of the throughput. Meanwhile, CityLight shows superior generalizability, achieving a 22.59\% increase of throughput in transfer scenarios. These comprehensive evaluations validate our designs' strength in effectively aligning and aggregating diverse and intricate neighborhood influences, enabling the universal policy to learn the shared strategy of neighborhood coordination across heterogeneous intersections. Our main contributions can be summarized as:

- We target the challenging city-scale traffic signal control problems, extending existing universal policy methods from universally representing only ego intersections' information to also effectively representing heterogeneous neighbors' influences.
- By proposing a Neighbor Influence Encoder and a Neighbor Influence Aggregator that project neighbor observations into a uniform influence space and attentively fuse their representations based on traffic relations and interactions with the ego intersection, CityLight manages to learn a cooperative universal policy for city-scale heterogeneous intersections.
- Extensive experiments on five city-scale datasets with up to 14k intersections validate the effectiveness of CityLight, with an overall 11.68\% improvement and a superiority of 22.59\% in transfer scenarios in throughput.
- We have open-sourced our high-authenticity city-scale datasets, which are the first to achieve the scale of 10k intersections, with the hope of facilitating research advancement in cityscale traffic signal control.

## 2 Related Work

City-scale traffic signal control is a vital measure for traffic efficiency enhancement, which has therefore been extensively researched. Conventional approaches generally incorporate manually designed rules for signal transition judgement [4, 8, 11, 13]. Although applicable to large-scale intersections, rule-based methods lack flexibility in addressing complex traffic dynamics and achieving coordination [5], resulting in limited effectiveness. Recent advancements in reinforcement learning have led to a surge in RL-based solutions [19, 23]: FRAP [32] models phase selection as a competition between phases, utilizing the intrinsic symmetry of intersections; CoLight [18] introduces a graph neural network to model coordination between intersections. [30](Advanced-) and [22](Efficient-) introduce more informative observations that improve the performance of existing methods. However, most existing methods address intersection heterogeneity by assigning each intersection an independent policy network, resulting in excessively high resource demands and low training efficiency when dealing with numerous city-scale intersections. Therefore, city-scale TSC necessitates the adoption of universal policy-based methods.

Constructing a universal policy for city-scale TSC has to address the heterogeneity of intersections, enabling the wide applicability of the policy to intersections with varying topologies and scales. Existing universal policy methods simplify this problem to tackling only the heterogeneous ego intersections' information, neglecting the effective utilization of their heterogeneous neighbor intersections. Specifically, MPLight [2] designs universal observations of traffic states at intersections and uses parameter-sharing techniques to train large-scale solutions. UniTSA [17] and GESA [6] leverage the symmetry of intersections to improve the training efficiency of

![](https://cdn.mathpix.com/cropped/76df5f5f-79f8-42eb-b4d0-e4e2776cbd25-03.jpg?height=361&width=793&top_left_y=303&top_left_x=204)
Figure 2: Illustration of (a) intersections, (b) traffic movements, and (c) phases. The grey area indicates the removed section for 3-arm intersections. We also annotate going-straight phases, turning-left phases, and phases from the same incoming direction in (c). Best viewed in colors.

the universal policy. Attendlight [12] and OAM [10] design representation techniques that accommodate variable-length inputs, making the model applicable to intersections with varying topologies and scales. However, the effective representation of the influence from neighbor intersections is largely unexplored, possibly due to the existence of intricate and varying traffic flow relations between intersections that challenge the construction of a universal and consistent neighbor influence representation. Therefore, our City-Light aims to solve the challenge of consistently representing and aggregating neighbor influences, so that the universal TSC policy can learn shared coordinated policies that fit city-scale heterogeneous intersections.

## 3 Preliminaries

### 3.1 Definitions

Road (Fig. 2(a)): Roads of an intersection are unidirectional edges connecting to or from the intersection. Each road has multiple lanes and each lane usually leads to one exact traffic movement at the intersection.
Traffic Intersection (Fig. 2(a)): A traffic intersection is where multiple roads intersect and traffic signals are used to regulate the smooth flow of vehicles. Intersections in cities show heterogeneity, varying in topology (3-arm or 4-arm) and scale (number of connecting lanes).
Traffic Movement (Fig. 2(b)): The progression of vehicles across an intersection in a specific direction, namely, turning left, going straight, or turning right.
Phase (Fig. 2(a)): A set of two traffic movements that do not conflict and are generally allowed simultaneously. Consistent with the standard setting in traffic management and planning, the number of phases in the intersections can be three or four.

### 3.2 Task Setup

Our research problem is a city-scale multi-agent coordination traffic signal control problem, with the number of agents scaling up to ten thousand levels. At each time step $t$, the partial observation $o_{i}^{t}$ of agent $i$, i.e. an intersection, includes the number of queueing vehicles of each phase, the number of lanes of each phase, and the passing state (which phase is the last passing phase). The objective of the task is to maximize the overall traffic efficiency of the system, which is commonly measured by the average vehicle travel time and overall vehicle throughput.

### 3.3 Problem Formulation

To apply RL training, we model the problem as a decentralized partially observable Markov decision process (Dec-POMDP). Dec-POMDP is parameterized by ( $S, A, O, R, P, n, \gamma, h$ ). $n$ is the number of agents. $S$ is the state space, $A$ is the joint action space. $o_{i}=O(s ; i)$ is agent $i$ 's observations at state $s . P\left(s^{\prime} \mid s, a\right)$ defines the transition probability from state $s_{i}$ to state $s_{i}^{\prime}$ via agents' joint action $a . R(s, a)$ is the reward function. $\gamma$ is the discount factor. The objective function is $J(\theta)=\mathbb{E}_{a, s}\left[\sum_{t} \gamma^{t} R\left(s^{t}, a^{t}\right)\right]$. In this task, all agents share the same policy $\pi_{\theta}$. The action space is the available phases at each decision-making step.

## 4 Method: CityLight

Our proposed method, CityLight, aims to learn a universal coordinated TSC policy for large-scale heterogeneous intersections with diverse and intricate neighbor intersections, tackling the insufficient representation of neighbor influences in existing universal policybased methods. The overall framework of CityLight is illustrated in Fig. 3, which uses the centralized training with decentralized execution paradigm in MARL and assigns each agent a parameter-sharing policy to enable the learning of the universal policy. To obtain the the universal representations of heterogeneous intersections, City-Light first fixes the inner phase orders of heterogeneous intersections and constructs phase-based unified observations for them. Since the traffic flow relation space between adjacent intersections is narrowed after phase order fixing, an attention-based Neighbor Influence Encoder follows to model the influence of neighbors based on the specified neighbor relation and connectivity information. A Neighbor Influence Aggregator further attentively aggregates neighbor influences, accounting for mutual competitive relationships between neighbors. Inspired by mean field theory [24], we further design a neighborhood-incorporated reward to boost coordination in optimization.

### 4.1 Phase-based Intersection Observation

As real-world heterogeneous intersections consist of various numbers of lanes, it is hard to construct unified lane-level observations to represent the states inside intersections. Since the number of phases has a smaller range (only 3 or 4), we turn to construct the observation from the phase perspective. However, since the traffic flow relationships between the phases of neighboring intersections and the ego intersection are diverse (Fig.1(a)), observing phases in an arbitrary order creates a vast and complex traffic flow relation space between adjacent intersections, making it difficult to universally represent neighbor influences. Therefore, we propose a phase reindexing operation to fix the inner relative observation phase order for heterogeneous intersections. Specifically, we select any of the two going-straight phase as the first phase, and choose the turning-left phase with the same incoming direction as the second phase, followed by the other going-straight phase and turning-left phase

![](https://cdn.mathpix.com/cropped/76df5f5f-79f8-42eb-b4d0-e4e2776cbd25-04.jpg?height=997&width=1605&top_left_y=301&top_left_x=256)
Figure 3: Illustrations of CityLight's major modules for universally modeling and aggregating the influences of heterogeneous neighbor intersections. Best viewed in colors.

pair as the third and fourth one (please refer to Fig. 2(c) for illustrations). A standard four-arm intersection can have two possible phase observation orders. For each phase, we observe the number of queueing vehicles in this phase, its passing state (whether it is the last passing phase), and the number of lanes in the phase. The observation $o_{i} \in \mathbb{R}^{12}$ of an intersection $i$ is obtained by concatenating the phases' features along the order. For three-arm intersections, features of the missing phase are padded by -1 (Fig. 3(a)).

### 4.2 Neighbor Influence Encoder

4.2.1 4.2.1 Traffic Flow Relation Specification. To universally represent the influences of various neighbors, it is essential to specify the traffic flow relations of each phase of the neighboring intersections on that of the ego intersection. Since we have fixed the inner phase observation order, the traffic flow relation space between adjacent intersections is reduced from 4 × 4 to 2, and can be classified by whether flows in their first phases intersect. Therefore, we specify this relation with a one-hot vector $S \in \mathbb{R}^{1}$.
4.2.2 4.2.2 Neighbor Influence Modeling Workflow. Considering the validated effectiveness of the cross-attention mechanism in modeling the interactions between queries and values [16], we incorporate it to learn neighbors' relative traffic movement representations based on their observations and specified flow relation vectors. Specifically, with the relation vector $S$ as the query and the observation $o_{j}$ of the neighbor intersection $j$ as the value, the crossattention mechanism adaptively maps the neighbor observation onto a relative traffic movement representation space. A self-attention layer further extracts features as the relative traffic movement representation $X_{j}^{r}$ of neighbor $j$ to ego intersection $i$, the process can be formulated as

$$
X_{j}^{r}=\operatorname{SA}\left(\operatorname{CA}\left(o_{j}, f\left(S_{i j}\right)\right)\right), j \in \mathcal{M}(i) .
$$

Here, $f \in \mathbb{R}^{1 \times k}$ is a linear layer, where $k$ is the embedding dimension and is a hyperparameter. $o_{j}$ is the observation of neighbor intersection $j$, and $S_{i j}$ is the specified relation of neighbor intersection $j$ to ego intersection $i . \mathcal{M}(i)$ is the set of one-hop neighbors, $\mathrm{SA}(r)$ and $\mathrm{CA}(r, q)$ are short for self-attention and cross-attention.

Besides the traffic flow relation, the connectivity from neighbor intersections to the ego intersection, which can be indicated by distance and number of connected lanes from them, can also impact their influence intensities. Therefore, denoting the connectivity information with $C \in \mathbb{R}^{2}$, we again use cross-attention to model the connectivity-informed influence intensities. Specifically, using connectivity information $C$ and the ego intersection $i$ 's feature $X_{i}$ as the query and the learned relative traffic movement representation $X^{r}$ of neighbors as the value, cross-attention outputs representations $X_{j}^{n}$ of the ego intersection's perceived influence. The process can be formulated as

$$
X_{j}^{n}=\mathrm{CA}\left(X_{j}^{r}, \mathrm{SA}\left(X_{i}\right) \oplus f\left(C_{i j}\right)\right), j \in \mathcal{M}(i) .
$$

Here $f \in \mathbb{R}^{2 \times k}$ is a linear layer, and ⊕ denotes vector concatenation. SA serves as a self encoder to extract informative parts from the ego intersection's observation $x_{i}$.

### 4.3 Neighbor Influence Aggregator

Due to the rotational symmetry of intersections, the influence of reversed neighbors on the ego intersection is consistent. The two groups of reversed neighbors are typically arranged orthogonally, each exerting a competitive influence on the ego intersection. Therefore, directly concatenating or summing over the influence representations of multiple neighbors will overlook their mutual competitive relationship, resulting in insufficient representations of the overall neighborhood influences. To explicitly consider the inner correlations between neighbors, we regard each group of reversed neighbors as a competing group. For each group, we obtain its overall influence representations by attentively aggregating neighbors' influences, putting higher weight on noteworthy neighboring patterns. Denoting the competing group as $\mathcal{M}_{c_{m}}$, where $m$ denotes the competing group index and is $\in$ \{1, 2\}, for neighbor intersections in $\mathcal{M}_{c_{m}}$, the process of calculating the attentive weights can be formulated as

$$
s_{j}=\frac{e^{a_{j}}}{\sum_{z \in \mathcal{M}_{c_{m}}(i)} e^{a_{z}}}, j \in \mathcal{M}_{c_{m}}(i), m \in\{0,1\},
$$

where

$$
a_{j}=c \cdot \operatorname{Tanh}\left(W \cdot X_{j}^{n}+b\right), j \in \mathcal{M}_{c_{m}}(i), m \in\{0,1\} .
$$

Here $W \in \mathbb{R}^{1 \times d}, b \in \mathbb{R}^{1}$, and $c \in \mathbb{R}^{1}$ are the learnable parameters, and $d$ is the dimension of neighboring representations $\left\{X^{n}\right\}$. The representation of each competing group is the weighted sum of its influence representations, and the overall representation of the ego intersection is the concatenation of its own representation with the representation of its two competing groups. Based on the representation, our action decoder, which is a multi-layer perception followed by a softmax layer, outputs the selection possibilities of candidate actions, i.e., the phases of the intersections.

### 4.4 Neighborhood-Inclusive Reward Design

Existing literature in traffic signal controls typically assigns independent rewards for intersections, aiming to maximize each intersection's traffic efficiency. For instance, releasing numerous vehicles from one upstream intersection to the already congested downstream intersection might enhance the traffic efficiency itself, but it could exacerbate extreme congestion at the downstream intersection, even leading to a gridlock. However, the combination of local optimal policies may not ensure a global optimal policy [23]. Thus, it is important to include neighbor intersections' situations in the optimization target to boost coordination further. Inspired by mean field theory [24], we design our reward as a weighted sum of the local traffic metric and the averaged neighborhood metric. Following established traffic RL works [18, 28, 32], we adopt the average queue length as the local metric $q_{i}$ for intersection $i$. The integrated reward $R_{i}$ is formulated as

![](https://cdn.mathpix.com/cropped/76df5f5f-79f8-42eb-b4d0-e4e2776cbd25-05.jpg?height=361&width=739&top_left_y=294&top_left_x=1152)
Figure 4: Illustrations of our collected real-world city-scale datasets: (a) Chaoyang; (b) Central Beijing.

$$
R_{i}=q_{i}+\alpha \cdot \frac{\sum_{j \in \mathcal{M}(i)} q_{j}}{|\mathcal{M}(i)|} .
$$

where $\mathcal{M}(i)$ denotes the one-hop neighbor set; $\alpha$ is a tunable coefficient to balance local-global optimization.

## 5 Numerical Experiments

### 5.1 Experimental Setup

This section summarizes the setting of our testbed, datasets, baselines, metrics, and implementations.
5.1.1 Datasets. Since we target city-scale TSC optimization, we incorporate one city-scale benchmark dataset, Manhattan (196 intersections), and another four city-scale datasets collected from the real world: Chaoyang (97 intersections) (Fig. 4(a)), Central Beijing (885 intersections) (Fig. 4(b)), Jinan (3930 intersections) and Beijing (13952 intersections). For the collected datasets, the road network is directly extracted from OpenStreetMap, and the vehicle flows are obtained from collected real-world traffic data: For Beijing, we obtain a 2020 hour-level OD flow matrix from a Chinese location-based service (LBS) provider; For Jinan, the traffic flows are recovered from traffic camera videos [26, 27]. Statistics of the five datasets are presented in Table 1.
5.1.2 Testbed. Since we target city-scale optimization, the simulation efficiency is vital for our testbed selection. Therefore, we refer to the MObility Simulation System (MOSS) [29] ${ }^{1}$. MOSS uses the well-acknowledged IDM car-following model [14] and the MOBIL lane-changing model [7] to simulate the realistic motions of vehicles. Its simulation efficiency is achieved by the GPU acceleration, which has a 100 times acceleration compared to the existing CityFlow and SUMO simulators [29]. The experimental setting of the TSC follows existing work [21]: For a 60-minute timeframe, every 15-second time interval, each signal selects its next phase.
5.1.3 Baselines and Metrics. For comprehensive comparisons, we compare with conventional rule-based, large language modelempowered, individual policy-based, and universal policy methods. Rule-based methods:

- Fixed Time [8]. Transit along the phase set with the fixed time interval.
[^0]Table 1: The basic information and statistics of our five datasets.
| Datasets | Manhattan | Chaoyang | Central Beijing | Beijing | Jinan |
| :--- | :--- | :--- | :--- | :--- | :--- |
| \#Intersections | 196 | 97 | 885 | 13952 | 4064 |
| \#Three-phase intersections | 0 | 49 | 630 | 9752 | 2466 |
| \#Four-phase intersections | 196 | 48 | 255 | 4200 | 1595 |
| \#Roads | 854 | 608 | 4640 | 76806 | 23950 |
| Covered Area | $25.3 \mathrm{~km}^{2}$ | $14.2 k m^{2}$ | $79.3 k m^{2}$ | $3104.4 k m^{2}$ | $1477.5 \mathrm{~km}^{2}$ |
| \#Agents | 16317 | 9000 | 55429 | 143298 | 99712 |


Table 2: Average performances on three random seeds in five city-scale datasets. Bold denotes the best results and underline denotes the second-best. '-' denotes 'no result' due to extremely high resource demands or expenses. TP and ATT are short for throughput and average travel time.
| Model | Manhattan |  | Chaoyang |  | Central Beijing |  | Jinan |  | Beijing |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | TP↑ | ATT↓ | TP↑ | ATT↓ | TP↑ | ATT↓ | TP↑ | ATT↓ | TP↑ | ATT↓ |
| Fixed Time | 2343 | 1687 | 6076 | 827 | 18602 | 1515 | 33681 | 1605 | 60615 | 1134 |
| Max Pressure | 2731 | 1588 | 1215 | 1776 | 5448 | 1880 | 2492 | 2052 | 15563 | 1567 |
| Adjusted Max Pressure | 3371 | 1499 | 5909 | 785 | 18950 | 1497 | 33367 | 1602 | 64613 | 1090 |
| LLMLight | 2325 | 1717 | 1835 | 1654 | 7568 | 1828 | - | - | - | - |
| CoLight | 3480 | 1519 | 6661 | 758 | 18584 | 1491 | - | - | - | - |
| Advanced-CoLight | 3523 | 1515 | 6730 | 749 | 17608 | 1548 | - | - | - | - |
| FRAP | 1957 | 1682 | 6188 | 920 | 17156 | 1576 | 27358 | 1715 | 52720 | 1112 |
| MPLight | 3136 | 1575 | 6104 | 888 | 17535 | 1550 | 30476 | 1633 | 60652 | 1146 |
| Efficient-MPLight | 2819 | 1636 | 5916 | 965 | 16063 | 1592 | 29249 | 1659 | 57826 | 1165 |
| Advanced-MPLight | 3339 | 1548 | 6347 | 814 | 16691 | 1578 | 33800 | 1609 | 64764 | $\underline{1088}$ |
| GESA | 2857 | 1655 | 6013 | 955 | 15748 | 1608 | 28199 | 1698 | 55814 | 1178 |
| CityLight (Ours) | 3962 | 1423 | 7702 | 600 | 21548 | 1440 | 36742 | 1554 | 70451 | 1030 |
| Improvement | 12.46\% | 6.07\% | 14.45\% | 23.65\% | 13.71\% | 3.97\% | 8.70\% | 3.01\% | 9.05\% | 5.34\% |


![](https://cdn.mathpix.com/cropped/76df5f5f-79f8-42eb-b4d0-e4e2776cbd25-06.jpg?height=619&width=741&top_left_y=1521&top_left_x=236)
Figure 5: Architecture of CityLight.

- Max Pressure [15]. Pressure is defined as the discrepancy in the number of vehicles for the entering lanes and existing lanes of a phase. Max pressure transits the traffic signal to the phase withthe maximum value of pressure. In this way, the traffic system reaches equitable traffic flow.
- Adjusted Max Pressure [15]. The length of roads in real-world road systems varies a lot, leading to wide-range vehicle capacity. We take into account the inherent discrepancies of road capacities and distill such impact by redefining pressure as the discrepancy in the number of vehicles per road length for the entering lanes and exiting lanes.

Individual policy methods:

- CoLight [18]. A reinforcement learning-based method that uses a graph attentional network to model neighbor interactions. Each intersection has its own independent policy network.
- Advanced-CoLight [30]. It adjusts CoLight by taking into account the running vehicles approaching the intersection in the observation.

Universal policy methods:

- FRAP [32]. A universal traffic signal control method that considers the rotation-symmetry of intersections by modeling from the perspective of phase competition relation.
- MPLight [2]. It adopts a parameter-sharing FRAP model as the unified policy network and introduces pressure of the intersection, which is the discrepancy in the number of vehicles for all entering lanes and all exiting lanes, as the reward.

![](https://cdn.mathpix.com/cropped/76df5f5f-79f8-42eb-b4d0-e4e2776cbd25-07.jpg?height=254&width=1674&top_left_y=296&top_left_x=226)
Figure 6: Performance of ablation variants.

- Efficient-MPLight [22]. It introduces the efficient pressure into the observation space, which is calculated by the discrepancy in the number of vehicles per entering lane and per exiting lane of every phase.
- Advanced-MPLight [30]. It adjusts MPLight by taking into account the running vehicles approaching the intersection in the observation.
- GESA [6].A general scenario-agnostic (GESA) reinforcement learning framework for traffic signal control, which eliminates the need for heavy manual labeling, co-trains a generic agent across multiple city scenarios, and achieves superior transferability and performance in zero-shot settings.

Large language model-empowered method:

- LLMLight [9]. It employs Large Language Models (LLMs) as decision-making agents for TSC. In our experiments, we use GPT-4o-mini as our agents.

Following existing methods [32], we introduce two common metrics for traffic efficiency measurement:

- Throughput (TP). The total number of finished travels in the simulation episode. A higher throughput corresponds to a higher traffic efficiency.
- Average Travel Time (ATT). The average travel time spent by all vehicles in the simulation episode. A low average travel time corresponds to a higher traffic efficiency.

### 5.2 Implementation

Figure 5 illustrates the overall architecture of our model, including detailed layer configurations and dimensions to facilitate reproducibility. During training, we adopted the Adam optimizer for gradient-based model optimization. The learning rates for both the actor and critic were set to 5e-4, following the default configuration of MAPPO [25]. We performed a grid search over other MAPPOrelated hyperparameters, and the best configurations are available at https://github.com/JinweiZzz/CityLight. The balancing coefficient $\alpha$ was searched within the range 0.1, 0.2, 0.3. For a fair comparison, we also fine-tuned the hyperparameters of all baselines on each dataset individually. All experiments were conducted on a single RTX 4090 GPU. The GPU memory usage of CityLight is approximately 20 GB. Training CityLight takes around 9 hours, which is comparable in efficiency to other universal policy methods and significantly faster than individual policy methods, which require over two days.

### 5.3 Overall Performance

Comparisons between CityLight and the 11 state-of-the-art baselines over five datasets are presented in Table 2. As Colight and Advanced-Colight are individual policy methods that assign an independent policy network to each intersection, they demand excessively high memory and suffer from low training efficiency in city-scale optimization scenarios. LLMLight, which leverages large language models, also incurs prohibitively high API costs in such large-scale settings. Therefore, we do not apply these methods to the Jinan and Beijing datasets. Based on Table 2, we have drawn these noteworthy observations:

- Consistent Superiority. Our CityLight consistently achieves the best performance across different metrics and datasets. Compared with the best baselines, the average performance gain of CityLight is $11.67 \%$ in terms of throughput and $8.41 \%$ in terms of average travel time. Such a consistent and large performance gain validates CityLight's effectiveness in dealing with city-scale intricate road networks and diverse traffic patterns.
- CityLight outperforms existing non-universal policy-based coordination methods. CoLight and Advanced-CoLight assign each intersection an independent policy network to learn coordination based on neighborhood representations aggregated with graph neural networks. In contrast, our approach consistently represents and aggregates influences from heterogeneous neighbor intersections with varying traffic flow interdependencies. This demonstrates that through training with diverse coordination scenarios across heterogeneous intersections, our learned universal strategy gains more effectiveness in tackling coordination.
- Incorporating neighbor information enhances the robustness and effectiveness of the learned universal policy. As the datasets scale up, the heterogeneity of intersection topologies and traffic patterns increases, and the performance of baseline universal policy methods deteriorates, even falling below that of rule-based approaches. This demonstrates existing universal policy methods' applicability to diverse and intricate situations. In contrast, our CityLight significantly outperforms both rule-based and universal policy methods, showing its effective coordination and robustness of the learned universal policy.

### 5.4 Generalizability Test

Unlike individual policy methods that have to learn the individual policy networks from scratch when transferred to new regions, the universal policy trained in one region can be easily applied to others as it's commonly applicable to various intersection topologies. Therefore, we conduct comprehensive generalizability tests on universal policy methods, directly applying the learned policy in one

Table 3: Generalizability of CityLight and three most competitive universal policy baselines across scale and city. Due to space limits, we shorten Chaoyang to 'CY' and Central Beijing to 'CB'.
| Model | $C B \Longrightarrow C Y$ |  | $C Y \Longrightarrow C B$ |  | Beijing ⟹ Jinan |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | TP↑ | ATT↓ | TP↑ | ATT↓ | TP↑ | ATT↓ | TP↑ | ATT↓ |
| FRAP | 4988 | 1055 | 14522 | 1667 | 25190 | 1704 | 51920 | 1304 |
| MPLight | 5048 | 1026 | 15010 | 1625 | 26621 | 1695 | 52615 | 1186 |
| Efficient-MPLight | 1955 | 1626 | 14966 | 1626 | 23144 | 1749 | 53175 | 1208 |
| Advanced-MPLight | 5137 | 926 | 15040 | 1623 | 29933 | 1636 | 57199 | 1150 |
| GESA | 4691 | 1092 | 14409 | 1702 | 24880 | 1721 | 52310 | 1270 |
| CityLight (Ours) | 6704 | 742 | 19648 | 1477 | 34016 | 1580 | 66116 | 1071 |
| Improvement | 30.50\% | 19.94\% | 30.64\% | 9.04\% | 13.64\% | 3.42\% | 15.59\% | 6.94\% |


region to the other. We select two transfer pairs: The first pair is Chaoyang and Central Beijing for evaluations of generalizability across scales. The second pair is Beijing and Jinan for evaluations of generalizability across cities. As shown in Table 3, CityLight shows great transferability across both scale and city. The performance gain of CityLight over the best baseline even enlarges compared with the non-transfer scenarios, with an average improvement of 30.57\% when transferred across scales and 14.62\% when transferred across cities in terms of throughput. All these phenomena underline the robustness of the universal policy gained by uniformly considering neighborhood information. By learning from diverse neighborhood connectivity and traffic flow relations, the universal policy effectively captures a shared and widely applicable coordination strategy.

### 5.5 Ablation Studies

To assess the contribution of each component in CityLight, we conduct ablation studies on four key modules: the relation-based relative traffic movement projector, connectivity-informed influence modeling, competitiveness-aware influence aggregator, and neighborhoodinclusive reward design. As shown in Figure 6, removing the relative traffic movement projector reduces throughput by $2.23 \%$, highlighting the importance of consistently representing neighbor intersections. Excluding the connectivity-informed module leads to a 1.66\% drop, showing the value of modeling distance and lane connections. Removing the competitiveness-aware aggregator results in a 1.85\% decrease, confirming the benefit of capturing competitive and cooperative relationships between intersections. Lastly, adding the neighborhood-inclusive reward brings a 1.28\% gain, demonstrating its role in enhancing coordination. These results collectively validate the effectiveness of our components in building a universal coordinated TSC policy.

### 5.6 Effectiveness of Our Universal Policy

In CityLight, we aim to develop a universal coordinated traffic signal control (TSC) strategy for heterogeneous intersections. To evaluate whether a single universal policy is more effective than training separate ones, we conduct two comparative experiments to see whether our universal representation can unify intersections with varying numbers of neighbors and generalize across regions with different road network characteristics, such as density and layout. The validation of these two aspects can further support the effectiveness of our method in consistently representing heterogeneous intersections and

Table 4: Performance comparison of one universal policy across different topologies versus separate policies for each topology in terms of throughput.
|  | Chaoyang | Central Beijing | Jinan | Beijing |
| :--- | :--- | :--- | :--- | :--- |
| Separate | 7325 | 20944 | 35943 | 70031 |
| Universal | 7702 | 21548 | 36742 | 70451 |
| Improv. | 5.15\% | 2.88\% | 2.22\% | 0.60\% |


![](https://cdn.mathpix.com/cropped/76df5f5f-79f8-42eb-b4d0-e4e2776cbd25-08.jpg?height=258&width=715&top_left_y=1229&top_left_x=1164)
Figure 7: Performance comparison of one universal coordinated policy across space versus separate policies for regions divided horizontally, vertically, and quarterly in terms of throughput.

complex neighbor relationships, enabling a robust and generalizable universal policy. A theoretical analysis in Appendix A further supports the rationality of employing a 'universal' method, arguing that due to shared goals and patterns across intersections, the benefits of generalization may outweigh those of learning intersection-specific details.
5.6.1 Effectiveness of one universal policy across heterogeneous intersections. As shown in Table 4, training one universal policy for both three-arm and four-arm intersections together outperforms training separate policies respectively by 2.71\%. Such a performance gain emphasizes our model's capacity to tackle heterogeneous intersections, which could stem from modeling the influence of neighbors and normalizing this influence through attentive fusion. As a result, the representation of neighbor influence will not be affected by the number of neighbors.
5.6.2 Effectiveness of one universal policy across space. Although conducting city-level traffic signal control is essential, it remains a question of whether intersections across space fit into a universal traffic signal control strategy. Thereby, we conduct a
case study of CityLight in Jinan and Beijing where we divide the dataset into halves horizontally, vertically, and into quarters and learn the universal policy for easch subgroup respectively. As shown in Figure 7, as the number of sub-regions increases, the performance of the overall traffic signal control system declines. This phenomenon implies that while different regions of the city vary in terms of road network density, characteristics, and traffic patterns, our universal policy can learn their commonalities in traffic signal control by effectively aligning their representations.

## 6 Conclusion

In this work, we propose CityLight to learn a city-scale universal traffic signal control policy that achieves coordination. By consistently representing and aggregating neighbor influence out of intricate traffic flow relations and implicit competitive relationships among neighbors, CityLight learns a shared policy that can effectively incorporate neighborhood information for city-scale heterogeneous intersections. The great performance gain on five datasets that scale to the ten thousand intersections validates the effectiveness of City-Light. Further generalizability tests and case studies validate the wide applicability potentials of CityLight, underscoring its contribution to boosting coordination and enhancing traffic efficiency in city-scale traffic management.

## References

[1] Tanzina Afrin and Nita Yodo. 2020. A survey of road traffic congestion measures towards a sustainable and resilient transportation system. Sustainability 12, 11 (2020), 4660.
[2] Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. 2020. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI conference on artificial intelligence, Vol. 34. 3414-3421.
[3] Steven I Chien, Kitae Kim, and Janice Daniel. 2006. Cost and Benefit analysis for optimized signal timing-case study: New Jersey route 23. Institute of Transportation Engineers. ITE Journal 76, 10 (2006), 37.
[4] Seung-Bae Cools, Carlos Gershenson, and Bart D'Hooghe. 2013. Self-organizing traffic lights: A realistic simulation. Advances in applied self-organizing systems (2013), 45-55.
[5] Maxim Friesen, Tian Tan, Jürgen Jasperneite, and Jie Wang. 2022. Multi-Agent Deep Reinforcement Learning For Real-World Traffic Signal Controls-A Case Study. In 2022 IEEE 20th International Conference on Industrial Informatics (INDIN). IEEE, 162-169.
[6] Haoyuan Jiang, Ziyue Li, Zhishuai Li, Lei Bai, Hangyu Mao, Wolfgang Ketter, and Rui Zhao. 2024. A general scenario-agnostic reinforcement learning for traffic signal control. IEEE Transactions on Intelligent Transportation Systems (2024).
[7] Arne Kesting, Martin Treiber, and Dirk Helbing. 2007. General lane-changing model MOBIL for car-following models. Transportation Research Record 1999, 1 (2007), 86-94.
[8] Peter Koonce et al. 2008. Traffic signal timing manual. Technical Report. United States. Federal Highway Administration.
[9] Siqi Lai, Zhao Xu, Weijia Zhang, Hao Liu, and Hui Xiong. 2023. Large language models as traffic signal control agents: Capacity and opportunity. arXiv preprint arXiv:2312.16044 (2023).
[10] Enming Liang, Zicheng Su, Chilin Fang, and Renxin Zhong. 2022. Oam: An option-action reinforcement learning framework for universal multi-intersection control. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 36. 4550-4558.
[11] Francisco J Martinez, Chai Keong Toh, Juan-Carlos Cano, Carlos T Calafate, and Pietro Manzoni. 2011. A survey and comparative study of simulators for vehicular ad hoc networks (VANETs). Wireless Communications and Mobile Computing 11, 7 (2011), 813-828.
[12] Afshin Oroojlooy, Mohammadreza Nazari, Davood Hajinezhad, and Jorge Silva. 2020. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. Advances in Neural Information Processing Systems 33 (2020), 4079-4090.
[13] Roger P Roess, Elena S Prassas, and William R McShane. 2004. Traffic engineering. Pearson/Prentice Hall.
[14] Martin Treiber, Ansgar Hennecke, and Dirk Helbing. 2000. Congested traffic states in empirical observations and microscopic simulations. Physical review E 62, 2 (2000), 1805.
[15] Pravin Varaiya. 2013. The max-pressure controller for arbitrary networks of signalized intersections. In Advances in dynamic network modeling in complex transportation systems. Springer, 27-66.
[16] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. Advances in neural information processing systems 30 (2017).
[17] Maonan Wang, Xi Xiong, Yuheng Kan, Chengcheng Xu, and Man-On Pun. 2024. UniTSA: A universal reinforcement learning framework for V2X traffic signal control. IEEE Transactions on Vehicular Technology (2024).
[18] Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yanmin Zhu, Kai Xu, and Zhenhui Li. 2019. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management. 1913-1922.
[19] Libing Wu, Min Wang, Dan Wu, and Jia Wu. 2021. Dynstgat: Dynamic spatialtemporal graph attention network for traffic signal control. In Proceedings of the 30th ACM international conference on information \& knowledge management. 2150-2159.
[20] Na Wu, Dewei Li, and Yugeng Xi. 2018. Distributed weighted balanced control of traffic signals for urban traffic congestion. IEEE transactions on intelligent transportation systems 20, 10 (2018), 3710-3720.
[21] Qiang Wu, Mingyuan Li, Jun Shen, Linyuan Lü, Bo Du, and Ke Zhang. 2023. Transformerlight: A novel sequence modeling based traffic signaling mechanism via gated transformer. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 2639-2647.
[22] Qiang Wu, Liang Zhang, Jun Shen, Linyuan Lü, Bo Du, and Jianqing Wu. 2021. Efficient pressure: Improving efficiency for signalized intersections. arXiv preprint arXiv:2112.02336 (2021).
[23] Bingyu Xu, Yaowei Wang, Zhaozhi Wang, Huizhu Jia, and Zongqing Lu. 2021. Hierarchically and cooperatively learning traffic signal control. In Proceedings of the AAAI conference on artificial intelligence, Vol. 35. 669-677.
[24] Yaodong Yang, Rui Luo, Minne Li, Ming Zhou, Weinan Zhang, and Jun Wang. 2018. Mean field multi-agent reinforcement learning. In International conference on machine learning. PMLR, 5571-5580.
[25] Chao Yu, Akash Velu, Eugene Vinitsky, Jiaxuan Gao, Yu Wang, Alexandre Bayen, and Yi Wu. 2022. The surprising effectiveness of ppo in cooperative multi-agent games. Advances in Neural Information Processing Systems 35 (2022), 24611-24624.
[26] Fudan Yu, Wenxuan Ao, Huan Yan, Guozhen Zhang, Wei Wu, and Yong Li. 2022. Spatio-temporal vehicle trajectory recovery on road network based on traffic camera video data. In Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 4413-4421.
[27] Fudan Yu, Huan Yan, Rui Chen, Guozhen Zhang, Yu Liu, Meng Chen, and Yong Li. 2023. City-scale vehicle trajectory data from traffic camera videos. Scientific data 10, 1 (2023), 711.
[28] Xinshi Zang, Huaxiu Yao, Guanjie Zheng, Nan Xu, Kai Xu, and Zhenhui Li. 2020. Metalight: Value-based meta-reinforcement learning for traffic signal control. In Proceedings of the AAAI conference on artificial intelligence, Vol. 34. 1153-1160.
[29] Jun Zhang, Wenxuan Ao, Junbo Yan, Can Rong, Depeng Jin, Wei Wu, and Yong Li. 2024. MOSS: A Large-scale Open Microscopic Traffic Simulation System. arXiv:2405.12520 [cs.DC]
[30] Liang Zhang, Qiang Wu, Jun Shen, Linyuan Lü, Bo Du, and Jianqing Wu. 2022. Expression might be enough: Representing pressure and demand for reinforcement learning based traffic signal control. In International Conference on Machine Learning. PMLR, 26645-26654.
[31] Yingying Zhang, CHEN Xumei, Xiao Zhang, SONG Guohua, HAO Yanzhao, and YU Lei. 2009. Assessing effect of traffic signal control strategies on vehicle emissions. Journal of Transportation Systems Engineering and Information Technology 9, 1 (2009), 150-155.
[32] Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, Jie Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Li. 2019. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management. 1963-1972.

## A Theoretical Analyses

In our method, we adopt the full parameter-sharing framework, MAPPO, to generate a universally applicable policy for heterogeneous intersections with intricate between-intersection interactions. Through our experiments, we found that such full parameter-sharing training is effective across different intersection configurations and the entire city, with superiority over assigning each configuration one parameter-sharing policy network and assigning each sub-region one parameter-sharing policy network. Here we present some theoretical analyses of how to explain such a phenomenon.

Proposition 1 (Full Parameter Sharing in TSC). When controlling traffic signals in $N$ intersections with $N$ individual agents, full parameter sharing among all agents may be the optimal parameter-sharing strategy.

Considering an arbitrary grouping strategy that divides the $N$ agents into $n$ groups, where the policy and state value function of group $i$ is denoted as $\pi^{i}$ and $V_{\pi^{i}}^{i}(s)$, respectively. We have:

$$
V_{\pi^{i}}^{i}(s)=\mathrm{E}_{a^{i} \sim \pi^{i}\left(a^{i} \mid s\right)}\left[r^{i}\left(s, a^{i}\right)+\gamma V_{\pi^{i}}^{i}\left(s^{\prime}\right)\right] .
$$

The global state value function is the sum of all local state value functions as:

$$
\mathbf{V}_{\left\{\pi^{1}, \ldots, \pi^{n}\right\}}(s)=\sum_{i} V_{\pi^{i}}^{i}(s) .
$$

We eliminate $(s)$ for short in the following analyses.
Considering a learning algorithm that approximates the optimal policy $\pi_{*}$ with $\pi_{+}$regarding a given state value function $\hat{V}_{\pi}$, where

$$
\pi_{*}=\operatorname{argmax}_{\pi} \hat{V}_{\pi}
$$

The algorithm's capability of approximation is denoted as:

$$
\hat{V}_{\pi_{*}}-C_{R} \leq \hat{V}_{\pi_{+}} \leq \hat{V}_{\pi_{*}}-C_{L},
$$

which holds for $\forall s$ with the constants

$$
0 \leq C_{L} \leq C_{R} .
$$

When the parameters are globally shared among all agents, the learned policy

$$
\bar{\pi}_{+}=\bar{\pi}_{+}^{1}=\ldots=\bar{\pi}_{+}^{n}
$$

and the optimal policy

$$
\bar{\pi}_{*}=\bar{\pi}_{*}^{1}=\ldots=\bar{\pi}_{*}^{n}=\operatorname{argmax}_{\pi} \mathbf{V}_{\{\pi, \ldots, \pi\}}
$$

satisfies

$$
\mathbf{V}_{\left\{\bar{\pi}_{*}, \ldots, \bar{\pi}_{*}\right\}}-C_{R} \leq \mathbf{V}_{\left\{\bar{\pi}_{+}, \ldots, \bar{\pi}_{+}\right\}} \leq \mathbf{V}_{\left\{\bar{\pi}_{*}, \ldots, \bar{\pi}_{*}\right\}}-C_{L},
$$

where

$$
\mathbf{V}_{\left\{\tilde{\pi}_{*}, \ldots, \bar{\pi}_{*}\right\}}=\sum_{i} V_{\tilde{\pi}_{*}}^{i} \quad \mathbf{V}_{\left\{\tilde{\pi}_{+}, \ldots, \tilde{\pi}_{+}\right\}}=\sum_{i} V_{\tilde{\pi}_{+}}^{i} .
$$

When the parameters are locally shared among agents within each group, the learned policies

$$
\pi_{+}^{1}, \ldots, \pi_{+}^{n}
$$

and optimal policies

$$
\pi_{*}^{i}=\operatorname{argmax}_{\pi} V_{\pi}^{i}
$$

satisfy

$$
V_{\pi_{*}^{i}}^{i}-C_{R} \leq V_{\pi_{+}^{i}} \leq V_{\pi_{*}^{i}}-C_{L} .
$$

Having

$$
\mathbf{v}_{\left\{\pi_{*}^{1}, \ldots, \pi_{*}^{n}\right\}}=\sum_{i} V_{\pi_{*}^{i}}^{i} \mathbf{V}_{\left\{\pi_{+}^{1}, \ldots, \pi_{+}^{n}\right\}}=\sum_{i} V_{\pi_{+}^{i}}^{i},
$$

we can obtain

$$
\mathbf{V}_{\left\{\pi_{*}^{1}, \ldots, \pi_{*}^{n}\right\}}-n C_{R} \leq \mathbf{V}_{\left\{\pi_{+}^{1}, \ldots, \pi_{+}^{n}\right\}} \leq \mathbf{V}_{\left\{\pi_{*}^{1}, \ldots, \pi_{*}^{n}\right\}}-n C_{L}
$$

by summing up Eq. (17) over $i=1, \ldots, n$.
Traffic signal control for large-scale intersections is a relatively uniform task where the common goal is to maximize the overall traffic efficiency and there isn't mutual conflict and competence among intersections. Therefore, we may infer that some similarities exist for agents in traffic signal control. Considering the similarities among agents, the optimal policy with global parameter sharing, i.e., $\bar{\pi}_{*}$, may approximate individual optimal policies, i.e., $\pi_{*}^{i}$, as:

$$
V_{\pi_{*}^{i}}^{i}-L_{R} \leq V_{\tilde{\pi}_{*}}^{i} \leq V_{\pi_{*}^{i}}^{i}-L_{L},
$$

which holds for $\forall s$ with the constants

$$
0 \leq L_{L} \leq L_{R} .
$$

Combining Equ (13) (19) (20), we can obtain that when:

$$
L_{L} \leq C_{L}-\frac{1}{n} C_{R},
$$

we have

$$
\mathbf{V}_{\left\{\pi_{+}^{1}, \ldots, \pi_{+}^{n}\right\}} \leq \mathbf{V}_{\left\{\tilde{\pi}_{+}, \ldots, \tilde{\pi}_{+}\right\}},
$$

indicating that the policy learned by full parameter-sharing among all agents outperforms policies learned locally within each group.

## B Training Curves

We visualized the training curve of both our CityLight and the stateof-the-art baselines in Fig. 8. From the figure, we can see that all of the methods reach convergence. Parameter-sharing methods have a quicker convergence speed. CityLight not only has a relatively high convergence speed but also exhibits a stable and consistent superiority over all state-of-the-art methods.

![](https://cdn.mathpix.com/cropped/76df5f5f-79f8-42eb-b4d0-e4e2776cbd25-10.jpg?height=563&width=761&top_left_y=1727&top_left_x=1121)
Figure 8: Training curve comparisons. Since the rewards of different methods are not uniform, we visualize the distribution of the throughput metric as the number of episodes increases.


[^0]:    ${ }^{1}$ https://moss.fiblab.net/

