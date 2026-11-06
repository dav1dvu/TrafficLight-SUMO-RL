# CoSLight: Co-optimizing Collaborator Selection and Decision-making to Enhance Traffic Signal Control 

Jingqing Ruan<br>ruanjingqing2019@ia.ac.cn<br>Institute of Automation, Chinese<br>Academy of Sciences<br>Beijing, China

Ziyue Li*<br>zlibn@wiso.uni-koeln.de<br>University of Cologne<br>EWI gGmbH<br>Cologne, Germany

Hua Wei<br>hua.wei@asu.edu<br>Arizona State University<br>Arizona, U.S.A

Haoyuan Jiang<br>jianghaoyuan@zju.edu.cn<br>Baidu Inc.<br>Shenzhen, China

Jiaming Lu<br>lujia_ming@126.com<br>Fudan University<br>Shanghai, China

Xuantang Xiong<br>xiongxuantang2021@ia.ac.cn<br>Institute of Automation, Chinese<br>Academy of Sciences<br>Beijing, China

Hangyu Mao*<br>hy.mao@pku.edu.cn<br>Peking University<br>Beijing, China

Rui Zhao<br>Qing Yuan Research Institute of<br>Shanghai Jiao Tong University<br>Shanghai, China


#### Abstract

Effective multi-intersection collaboration is pivotal for reinforcementlearning-based traffic signal control to alleviate congestion. Existing work mainly chooses neighboring intersections as collaborators. However, quite an amount of congestion, even some wide-range congestion, is caused by non-neighbors failing to collaborate. To address these issues, we propose to separate the collaborator selection as a second policy to be learned, concurrently being updated with the original signal-controlling policy. Specifically, the selection policy in real-time adaptively selects the best teammates according to phase- and intersection-level features. Empirical results on both synthetic and real-world datasets provide robust validation for the superiority of our approach, offering significant improvements over existing state-of-the-art methods. Code is available at https://github.com/bonaldli/CoSLight.


## CCS CONCEPTS

- Computing methodologies → Neural networks; Partially-observable Markov decision processes; Multi-agent reinforcement learning; Sequential decision making.


## KEYWORDS

Traffic Signal Control, Multi-intersection Transportation, Multiagent Systems, Multi-agent Reinforcement Learning

[^0][^1]
#### Abstract

ACM Reference Format: Jingqing Ruan, Ziyue Li*, Hua Wei, Haoyuan Jiang, Jiaming Lu, Xuantang Xiong, Hangyu Mao*, and Rui Zhao. 2024. CoSLight: Co-optimizing Collaborator Selection and Decision-making to Enhance Traffic Signal Control. In Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '24), August 25-29, 2024, Barcelona, Spain. ACM, New York, NY, USA, 24 pages. https://doi.org/10.1145/3637528.3671998


## 1 INTRODUCTION

Traffic Signal Control (TSC) plays a critical role in managing urban traffic flow and alleviating congestion. Over the past decade, multi-agent reinforcement learning (MARL) has emerged as a powerful tool for optimizing TSC [11, 15, 30, 53]. However, effectively promoting multi-intersection collaboration remains a persistent challenge in applying MARL to TSC.

Traditionally, researchers have treated geographically adjacent intersections as natural collaborators, and combined MARL methods with graph neural networks (GNNs) [4, 9, 24, 34, 52, 56, 60] and approaches multi-level embeddings [14, 17, 22, 32, 36, 64] to model multi-intersection collaboration. However, the collaboration among intersections might be far beyond topological proximity in the real world [57, 67]. For instance, during morning rush hours, signals from residential to business areas must be strategically coordinated to facilitate driving in town. As shown in Figure 1(a), intersections in upper streams should regulate incoming traffic to prevent downstream congestion, requiring them to synchronize with signals closer to business districts, which direct traffic towards parking and alternate routes. This coordination goes beyond mere proximity, emphasizing the need for dynamic and non-adjacent collaboration across the network. Likewise, during evening rush hours in Figure 1(b), signals from business to residential areas also need to cooperate for better driving out of town. The coordination between areas of intersections in the morning and evening peaks mostly differ due to different origin-destination flows and other factors such as weather and trip purpose.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-02.jpg?height=619&width=769&top_left_y=281&top_left_x=219)
Figure 1: (a)-(b): The coordination between areas of intersections during rush hours; (c)-(d): The collaboration policy $\rho$ and decision policy $\boldsymbol{\theta}$ should be jointly optimized to prevent suboptimal.

In this paper, we propose CoSLight to investigate the collaboration among intersections beyond topological neighbors, which comes along with two questions:

- Whom to collaborate for better decisions? While existing methods relying on heavy GNNs to learn whom to collaborate require information propagation within the whole network, in realtime, the collaborator selection must be light and agile. In this paper, we utilize a simple two-layer MLP structure for top- $k$ collaborator selection, which not only reduces computational complexity [13, 40, 49] but also achieves better performance in experiments. Instead of counting on GNNs to learn the relationships by themselves, we incorporate two golden rules in the MLP collaboration matrix: that "you are your biggest collaborator" and "mutual reciprocity", which penalize the diagonal to be the largest and the matrix to be symmetric. These rules significantly improve collaboration benefits.
- How to collaborate and optimize decisions? The goodness of collaborator selection largely influences the goodness of the decision policy. For example, the traditional practice is to first select collaborators without training and then to decide the signal policy, as shown in Figure 1(c), which comes with two drawbacks: (1) the decision policy for one intersection might need a longer time to adjust to its collaborators, (2) the decision policy is optimized towards maximizing the cumulative reward, while the collaborators are selected separately without acknowledgment of the performance of decision policy. To address this challenge, in this paper, we design a joint optimization scheme that simultaneously trains the collaboration selection policy and decision policy to maximize the cumulative return through a joint policy gradient, reinforcing the strong coupling between collaboration policy and decision policy.

We conduct comprehensive experiments using both syntheticand real data with different traffic flow and network structures. Our method consistently outperforms state-of-the-art RL methods, which shows that the effectiveness of collaborator selection and joint optimization with decision policy. We further showcase that the selected collaborators are not necessarily geographic neighbors, and visualize several interesting collaboration strategies learned by our method to show that our collaborator selection is effective and generalizable to different road networks.

In summary, our contribution is the following:

- CoSLight is the first work to decouple and co-optimize the collaborator selection policy and signal planning policy.
- Specifically, CoSLight combines a Dual-Feature Extractor, capturing both phase- and intersection-level features, with a Multi-Intersection Collaboration module designed to strategically choose cooperating intersections. Moreover, a joint optimization strategy is derived to co-train the collaborator selection and decision-making policies, which uses a joint policy gradient to enhance the cumulative return, emphasizing the interdependence between collaboration selection and decision-making.
- Extensive evaluations and multi-dimensional analysis using synthetic and real-world datasets demonstrate the effectiveness and superiority of CoSLight.

## 2 RELATED WORK

In this section, we review existing approaches based on how they collaborate: implicit and explicit collaboration.

Implicit collaboration only accesses information from other agents during the update phase to assist gradient backpropagation. MPLight repurposes FRAP [45, 66] for a multi-agent context. IDQN [7, 8, 10, 31], IPPO [1] and MAPPO [59] tackle TSC problems directly from the MARL perspective. Works like [20, 42, 50] extend the single-agent DQN solution to multi-agent scenarios using the max-plus coordination algorithm. Other methods such as IntelliLight [54] and PressLight [51] enrich the state space by leveraging different types of additional information, like image frames or max pressure, respectively. FMA2C [26] and FedLight [58] consider collaborative optimization from federated RL. However, these methods focus on multi-intersection information from an update mechanism or gradient design perspective, while the decentralized execution leads to weak attention and may hinder efficient multi-intersection collaboration.

Explicit collaboration allows accessing other agents' information during the decision-making process to enhance collaboration. To overcome the shortcomings of weak collaboration in implicit strategies, explicit collaboration methods can be further categorized into two sub-classes. One line of research focuses on multiintersection representation extraction, such as CoLight [30, 52], DynSTGAT [56], IG-RL [9], MaCAR [60], and MetaGAT [24], which utilize GNNs as the feature extractor to model representations of the current intersection and its neighbors. X-Light [16] instead feeds the neighbors' MDP information into a Transformer. However, these methods risk introducing noise, such as unrelated intersection features, into collaboration; it also suffers from the computational complexity of matrix multiplication. Another line of research leverages group-based cooperation [27, 35, 36, 47, 48]. MT-GAD [18], and JointLight [21] uses heuristic grouping, which requires manual design, while CGB-MATSC [46] applies KNN grouping directly based on state observation, a non-parametric method. GeneraLight [62] utilizes $k$-means to execute the flow clustering to learn diverse metaparameters. GPLight [23] utilizes mutual information and gathering constraints to derive latent representations, which are subsequently
clustered into groups. However, their grouping strategies cannot be directly co-optimized with the decision-making process using the reward signal in RL, leading to a potentially suboptimal signal policy.

In contrast to these existing methods, we introduce a dual-feature extractor to derive collaborator representations beneficial for collaboration. Furthermore, we propose CoS policy co-learned with decision policy with MIRL. This allows for the selection of optimal collaborators and primitive action for each intersection, guiding intense collaboration among multiple intersections.

## 3 PRELIMINARY AND PROBLEM STATEMENT

### 3.1 Preliminary

Firstly, we introduce some fundamental concepts related to traffic signal control, including traffic movement, signal phase, traffic intersection, multi-intersection traffic signal control, queue length, and pressure. In Figure 2, we give a visual representation of these concepts to further aid understanding.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-03.jpg?height=296&width=763&top_left_y=1053&top_left_x=221)
Figure 2: (a) The illustration of intersection. (b) There are 12 movements: [North, South, West, East (four approaches)] × [Left, Go-through, Right (three directions)]. Usually, turning right isn't signal-controlled, so only 8 movements (index from 1-8 in (a)) are signal-controlled. (c) A phase is two nonconflicting movements that can be released together. There are 8 phases, e.g., phase-A combines movements 1 and 5. (d) The signal-control policy is to select one phase for the next time step according to the traffic condition.

Traffic Intersection. A traffic intersection, where multiple roads intersect, uses traffic signals to control vehicle flow. Figure 2 depicts a four-arm intersection, equipped with lanes designated for left turns, straight travel, and right turns. It features four roads and twelve lanes for both entering and exiting traffic. We denote the incoming and outgoing lanes at intersection $i$ as $\mathcal{L}_{\text {in }}^{i}$ and $\mathcal{L}_{\text {out }}^{i}$.

Traffic Movement. It refers to the progression of vehicles across an intersection in a specific direction, namely, turning left, going straight, or turning right. As depicted in Figure 2, twelve distinct traffic movements can be identified. Right-turning vehicles usually proceed regardless of the signal status.

Signal Phase. It is a set of two traffic movements that can be released together without conflicts.As illustrated in Figure 2, the intersection comprises eight distinct phases A-H.

Multi-Intersection Traffic Signal Control (TSC). At each intersection, an RL agent is deployed to manage the traffic signal control. During each time unit denoted as $t_{\text {duration }}$, the RL agent $i$ observes the state of the environment, represented as $o_{t}^{i}$. It then determines the action $a_{t}^{i}$, which dictates the signal phase for intersection $i$. The objective of the agent $i$ is to choose an optimal action (i.e., determining the most appropriate signal phase ) to maximize the cumulative reward.

Queue Length. The queue length at each intersection $i$ is defined as the aggregate length of vehicle queues in all incoming lanes toward the intersection, denoted as:

$$
Q_{\text {len }}^{i}=\sum q(l), l \in \mathcal{L}_{i n}^{i},
$$

where $q(l)$ is the queue length in the lane $l$.
Pressure. Pressure can be divided into intersection-wise and phase-wise categories. Intersection-wise pressure measures the imbalance between incoming and outgoing vehicle queues at an intersection, indicating traffic load discrepancies. Phase-wise pressure concerns a specific signal phase $p$. Each signal phase permits several traffic movements, each marked by ( $l, m$ ). Let $x(l, m)$ signify the vehicle count difference between lane $l$ and lane $m$ for a movement $(l, m)$, and the phase-wise pressure $P(p)$ denotes the cumulative sum of the pressures of all permissible movements within that phase, i.e., $\sum_{(l, m)} x(l, m)$.

Collaborator Matters. As shown in Figure 3, we conducted experiments on Grid 4 × 4 and Grid 5 × 5 to further substantiate our assertion: the optimal number and range of collaborating intersections vary across different scenarios. For instance, in Grid 4 × 4, the impact of collaboration remains largely consistent regardless of increasing distances, suggesting that the benefits of collaboration might be distance-independent in this setting. Alternatively, it could indicate that merely selecting topologically adjacent intersections might not enhance the collaborative outcomes. In contrast, Grid 5 × 5 displays a negative impact with one-hop collaboration, whereas two-hop collaboration produces the greatest benefits. This underscores the significance of precisely and judiciously selecting collaborators, highlighting that not just the presence, but the quality and context of collaboration matters.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-03.jpg?height=374&width=799&top_left_y=1603&top_left_x=1121)
Figure 3: Gains over hops: choosing the right collaborators is important.

### 3.2 Problem Statement

Then, we formulate $N$-intersection problem based on multiagent Markov decision processes (MMDPs) [5] as collaborator-based MMDPs, which can be expressed as $\left\langle\{\mathcal{I}\}, \mathcal{S}, \mathcal{O},\left\{\mathcal{C}^{i}\right\}_{i=1}^{N},\left\{\mathcal{A}^{i}\right\}_{i=1}^{N}\right.$, $\mathbb{P}, r, \gamma>. i \in \mathcal{I}$ is the $i^{\text {th }}$ intersection, $N$ is the number of intersections, and $\mathcal{S}, O$ are the global state space and local observation space. $C^{i}$ and $\mathcal{A}^{i}$ denote the selected collaborator and action space for the $i^{\text {th }}$ intersection. We label $\boldsymbol{i} \boldsymbol{d} \boldsymbol{s}:=\left(\boldsymbol{i} \boldsymbol{d} \boldsymbol{s}^{1}, \ldots, \boldsymbol{i} \boldsymbol{d s}^{N}\right) \in C$ and $\boldsymbol{a}:=\left(a^{1}, \ldots, a^{N}\right) \in \mathcal{A}$ the joint collaborator identifiers and
actions for all intersections. $\mathbb{P}(\cdot \mid s, \boldsymbol{i d s}, \boldsymbol{a})$ is the transition dynamics. All intersections share the same reward function $r(s, \boldsymbol{i d s ,} \boldsymbol{a})$ : $\mathcal{S} \times \mathcal{C} \times \mathcal{A} \rightarrow \mathbb{R} . \gamma \in(0,1)$ denotes a discount factor. Here, we can denote $\tau=\left(s_{0}, \boldsymbol{i} \boldsymbol{d} \boldsymbol{s}_{0}, \boldsymbol{a}_{0}, s_{1}, \ldots\right)$ as the trajectory induced by the policy $\boldsymbol{\pi}^{\text {all }}=\left\{\left\{\rho^{i} \cdot \pi^{i}\right\}_{i=1}^{N}\right\}$, where $\rho^{i}$ denotes the collaborator selection policy, and $\pi^{i}$ is the decision policy. All the intersections coordinate together to maximize the cumulative discounted return $\mathbb{E}_{\boldsymbol{\tau} \sim \boldsymbol{\pi}^{\text {all }}}\left[\sum_{t=0}^{\infty} \gamma^{t} r\left(s_{t}, \boldsymbol{i} \boldsymbol{d} \boldsymbol{s}_{t}, \boldsymbol{a}_{t}\right)\right]$. We can define the overall joint policy as the product of selection policy $\rho$ and decision policy $\pi$ based on Bayesian chain rules.

$$
\boldsymbol{\pi}^{a l l}(\boldsymbol{i d s}, \boldsymbol{a} \mid s)=\prod_{i=1}^{N} \rho^{i}\left(\boldsymbol{i d s} \boldsymbol{s}^{i} \mid o^{i}\right) \times \pi^{i}\left(a^{i} \mid o^{i}, \boldsymbol{i d} \boldsymbol{s}^{i}\right) .
$$

## 4 METHODOLOGY

### 4.1 Main Modules

As shown in Figure 4, the dual-feature extractor pre-processes each intersection by obtaining phase- and intersection-level representations. Subsequently, the CoS identifies the most appropriate collaborators and collects their information to assist with the decision-making process.
4.1.1 Dual-Feature Extractor. To optimize policy-making in TSC, a comprehensive representation of traffic situations is vital. While phase-level features inform individual intersections, they lack broader coordination insights from correlated intersections. Thus, we complement with intersection-level features to better capture networkwide traffic dynamics based on Transformer [44].

At the phase level, we adopt FRAP [66] to obtain the phaselevel representation. The raw observations $o$ from the simulator include $K$ features, such as the number of vehicles, queue length, the current phase, the flow, etc. For any traffic movement $m \in$ $\{1, \ldots, 8\}$ in an intersection $i$, the $k$-th feature in the raw observation can be denoted as $o_{m, k}^{i}$. For brevity, the superscript $i$ is omitted hereinafter. The process can be summarized as follows: $\boldsymbol{e}_{m}=$ $\|_{k=1}^{K} \sigma\left(\operatorname{MLP}_{k}\left(o_{m, k}\right)\right), \boldsymbol{e}_{p c r}=\operatorname{FRAP}\left(\boldsymbol{e}_{m_{1}}, \ldots, \boldsymbol{e}_{m_{8}}\right), \boldsymbol{e}_{p r}^{i}=\operatorname{MLP}\left(\boldsymbol{e}_{p c r}\right)$, where $\|$ is concatenation, $\sigma$ is the activation function, and $\boldsymbol{e}_{m}$ is the embedding of traffic movement. Then FRAP(⋅) module (details in Appendix B) is applied to extract the phase competition representation $\boldsymbol{e}_{p c r}$, and we reshape $\boldsymbol{e}_{p c r}$ as a vector through flatten operation. Finally, $\boldsymbol{e}_{p r}^{i}$ is the phase representation in the intersection $i$.

At the intersection level, we adopt the Transformer encoder [28, 29, 61] as the backbone to model the relationship across multiple intersections: it takes in the phase representations $\boldsymbol{e}_{p r}=\left\{\boldsymbol{e}_{p r}^{i}\right\}_{i=1}^{N}, \boldsymbol{e}_{p r} \in$ $\mathbb{R}^{N \times d}, d$ is the input dimension. Attention can be calculated to obtain the intersection-level representation $\boldsymbol{e}_{i r}$, attending to information from different intersections' representations.

$$
\boldsymbol{e}_{i r}=\operatorname{TransformerEnc}\left(\boldsymbol{e}_{p r}\right), \quad \boldsymbol{e}_{i r} \in \mathbb{R}^{N \times d},
$$

The TransformerEnc is the standard Transformer encoder with multi-head, followed by a feed-forward network.

In summary, by extracting features from both the phase- and intersection-level simultaneously, we are able to obtain a more comprehensive insight to provide sufficient representation for subsequent modeling.
4.1.2 Multi-Intersection Collaboration. The module facilitates cooperation among multiple intersections. By leveraging the rich representation $\boldsymbol{e}_{i r}$, we design the CoS to select suitable collaborators for each intersection.

As mentioned before, since the collaboration policy (CoS) will be co-optimized with the decision policy, a lite and fast module is preferred to avoid becoming the computation bottleneck. Thus, we pursue minimalism: to use two-stacked MLPs. In computer vision, MLP-Mixer [40] is exclusively based on MLP and attains competitive scores as CNN-based methods or even ViT. In the spatiotemporal domain, MLPInit [13] also proves that MLPs could be 600× faster than GNN and achieves comparable results since MLP is free from matrix multiplication. GFS [49] gives an insightful and theoretically-rigid explanation: MLPs with general layer normalization provide similar functionality and effectiveness of aggregating nodes. Moreover, an ablation study by replacing MLPs with GNNs in Section 5.5 empirically confirms the effectiveness of MLPs.

Thus, the top- $k$ Collaborator Selection (CoS) policy is implemented by two-stacked MLP layers, $\boldsymbol{\alpha}^{i}=f_{\text {CoS }}\left(\boldsymbol{e}_{\text {ir }}\right)=\operatorname{MLP}\left(\boldsymbol{e}_{\text {ir }}\right)$, where $\boldsymbol{\alpha}^{i}$ represents the logits from the MLP. Then the probability distribution can be constructed:

$$
\mathcal{P}^{i}:=\text { Categorical }\left(\frac{\exp \left(\alpha_{j}^{i}\right)}{\sum_{j^{\prime} \in \mathcal{I}} \exp \left(\alpha_{j^{\prime}}^{i}\right)}, j \in \mathcal{I}\right),
$$

from which the indices of the selected collaborators for the intersection $i$ can be sampled. Here, we set the hyper-parameter $k$ as 5. We can sample the top- $k$ collaborator identifiers without replacement from $\mathcal{P}^{i}$, which means sampling the first element, then renormalizing the remaining probabilities to sample the next element. Let $I D_{1}^{*}, \ldots, I D_{k}^{*}$ be an (ordered) sample without replacement from the $\mathcal{P}^{i}$, then the joint probability can be formulated as follows.

$$
P\left(I D_{1}^{*}=i d_{1}^{*}, \ldots, I D_{k}^{*}=i d_{K}^{*}\right)=\prod_{i=1}^{k} \frac{\exp \left(\alpha_{i d_{i}^{*}}^{i}\right)}{\sum_{t \in I_{i}^{*}} \exp \left(\alpha_{t}^{i}\right)},
$$

where $i d_{1}^{*}, \ldots, i d_{k}^{*}=\arg$ top- $k\left(\mathcal{P}^{i}\right)$ is the sampled top- $K$ realization of variables $I D_{1}^{*}, \ldots, I D_{k}^{*}$, and $\mathcal{I}_{i}^{*}=\mathcal{I} \backslash\left\{i d_{1}^{*}, \ldots, i d_{i-1}^{*}\right\}$ is the domain (without replacement) for the $i$-th sampled element. Summarized as $\boldsymbol{i} \boldsymbol{d s}^{i} \sim \rho^{i}\left(\boldsymbol{e}_{i r}\right)$, where $\boldsymbol{i} \boldsymbol{d s}^{i} \in \mathbb{Z}^{1 \times k}$ refers to the indices of the selected collaborators for intersection $i$, and $\rho$ represents the CoS, whose parameters are shared among all intersections.

With $\boldsymbol{i} \boldsymbol{d} \boldsymbol{s}^{i}$ and $\boldsymbol{e}_{i r}$, we obtain the $k$ collaborators' representations: $\boldsymbol{e}_{\text {team }}^{i}=\operatorname{lookup}\left(\boldsymbol{e}_{i r}, \boldsymbol{i} \boldsymbol{d} \boldsymbol{s}^{i}\right)$, where lookup operator extracts the vector at index $\boldsymbol{i} \boldsymbol{d s}^{i} \in \mathbb{Z}^{1 \times k}$ from matrix $\boldsymbol{e}_{i r} \in \mathbb{R}^{N \times d}$, thus $\boldsymbol{e}_{\text {team }}^{i} \in$ $\mathbb{R}^{k \times d}$. After that, mean-pooling is used to obtain the final collaboration representation. $\overline{\boldsymbol{e}}_{\text {team }}^{i}=$ mean-pooling $\left(\boldsymbol{e}_{\text {team }}^{i}\right), \quad \overline{\boldsymbol{e}}_{\text {team }}^{i} \in \mathbb{R}^{1 \times d}$.

For the decision policy $\pi^{i}$, it receives the intersection-level representation and collaborator representation and outputs the action $a^{i}$ for the intersection $i: a^{i}=\pi^{i}\left(\cdot \mid\left[\boldsymbol{e}_{i r}^{i}| | \overline{\boldsymbol{e}}_{\text {team }}^{i}\right]\right)$.

### 4.2 Optimization Scheme

We have introduced the inference process of the main modules. In this section, we propose an end-to-end joint optimization scheme to obtain the optimal $\operatorname{CoS} \rho$ and decision policy $\pi$.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-05.jpg?height=711&width=1586&top_left_y=288&top_left_x=271)
Figure 4: Overview of our proposed CoSLight: integrating Dual-Feature Extractor for phase- and intersection-level features with the module of Multi-Intersection Collaboration to select teammates for cooperation.

4.2.1 Overall Optimization Objective. The overall objective $\eta$ is to maximize the cumulative return, formulated as follows:

$$
\max _{\varphi, \theta} \mathcal{J}(\varphi, \theta)=\max _{\varphi, \theta} \mathbb{E}_{\begin{array}{c}
\boldsymbol{i d s} \sim \boldsymbol{\rho}_{\varphi} \\
\boldsymbol{a} \sim \boldsymbol{\pi}_{\theta}(\cdot \mid s, \boldsymbol{i d s})
\end{array}}\left[\sum_{t=0}^{\infty} \gamma^{t} r\left(s_{t}, \boldsymbol{a}_{\boldsymbol{t}}\right)\right],
$$

where $\boldsymbol{\rho}=\left\{\rho^{1}, \ldots, \rho^{N}\right\}$ and $\boldsymbol{\pi}=\left\{\pi^{1}, \ldots, \pi^{N}\right\}$ are joint CoS policy and decision policy, parameterized by $\left\{\varphi^{1}, \ldots, \varphi^{N}\right\}$ and $\left\{\theta^{1}, \ldots, \theta^{N}\right\}$, respectively.

According to Bellman Equation [3, 39], the Q-function provides an estimate to guide the agent toward the optimal policy that maximizes cumulative rewards. Thus, the objective can be written:

$$
\begin{aligned}
& \mathcal{J}(\varphi, \theta)=\mathbb{E}_{s \sim p^{\pi^{\text {all }}},(\boldsymbol{i d s}, \boldsymbol{a}) \sim \pi^{\text {all }}}\left[\pi^{\text {all }}(\boldsymbol{i d s}, \boldsymbol{a} \mid s) Q^{\pi^{\text {all }}}(s, \boldsymbol{a})\right] \\
& =\mathbb{E}_{p^{\pi^{\text {all }}}, \pi^{\text {all }}}\left[\prod_{i=1}^{N} \rho_{\varphi}^{i}\left(\boldsymbol{i d s}^{i} \mid o^{i}\right) \pi_{\theta}^{i}\left(a^{i} \mid o^{i}, \boldsymbol{i d s} \boldsymbol{s}^{i}\right) Q^{\pi^{i}}\left(o^{i}, a^{i}\right)\right],
\end{aligned}
$$

where $p^{\pi^{\text {all }}}$ denotes the stationary distribution induced by policy $\pi^{\text {all }}, Q^{\pi^{\text {all }}}$ is the joint action-value function, and $Q^{\pi^{i}}$ is the individual action-value function. Here, $Q^{\pi^{i}}$ simplifies the learning process by focusing on local state-action pairs rather than the global state, effectively mitigating the scalability issue in large-scale environments.
4.2.2 Optimizing CoS Policy. The CoS policy $\boldsymbol{\rho}_{t}$ aims to choose optimal collaborators for intersections. We follow two rules: (a) Intersections should primarily focus on their own decisions. (b) They should also account for and collaborate with each other's decisions. Thus, two key constraints are introduced to ensure these rules in the collaborator selection process.

Firstly, we can denote the distributions of $\boldsymbol{\rho}_{t}$ for all intersections as a collaborator matrix $\boldsymbol{M}^{\rho} \in \mathbb{R}^{N \times N}$, where each element $M_{i j}^{\rho}$ in the matrix signifies the probability of collaborator selection between the intersections $i$ and $j$.

Rule 1: "You are your biggest collaborator". Diagonal maximization constraint is imposed. To prioritize its decision-making for each intersection, we enforce the diagonal maximization constraint on the matrix $\boldsymbol{M}^{\rho}$, ensuring it remains a valid probability distribution matrix. The main objective is to maximize the sum of the diagonal elements while complying with specific constraints that require the elements to be non-negative, and the row sums must equal to one:

$$
\max \sum_{i=1}^{N} M_{i i}^{\rho} \text { s.t. } M_{i j}^{\rho} \geq 0, \forall i, j ; \sum_{j=1}^{N} M_{i j}^{\rho}=1, \forall i .
$$

Rule 2: "Collaboration should be mutually reciprocal". Symmetry constraint is enforced. To encourage collaboration and mutual consideration between intersections, we incorporate a symmetry constraint into the training. The symmetry constraint, calculated as the mean squared difference between the matrix $M^{\rho}$ and its transpose $\left[M^{\rho}\right]^{T}$, guides the neural network to learn symmetric collaborator selection. Mathematically, the symmetry constraint is formulated as follows:

$$
\min \frac{1}{N^{2}} \sum_{i=1}^{N} \sum_{j=1}^{N}\left(M_{i j}^{\rho}-\left[M_{i j}^{\rho}\right]^{\mathrm{T}}\right)^{2} .
$$

In summary, we can define the loss function for optimizing the CoS policy:

$$
\mathcal{L}\left(\rho_{\varphi}\right)=-\mathcal{J}(\varphi, \theta)-\sum_{i=1}^{N} M_{i i}^{\rho}+\frac{1}{N^{2}} \sum_{i=1}^{N} \sum_{j=1}^{N}\left(M_{i j}^{\rho}-\left[M_{i j}^{\rho}\right]^{\mathrm{T}}\right)^{2} .
$$

Following the multi-agent policy gradient optimization [12, 63], we can derive the gradient for $\rho_{\varphi}$ :

$$
\begin{aligned}
& \nabla_{\varphi^{i}} \mathcal{J}(\varphi, \theta)=\int_{S} p^{\pi^{a l l}}(s) \sum_{\boldsymbol{i} \boldsymbol{d} s} \rho_{\varphi}(\boldsymbol{i d s} \mid s) \cdot \\
& {\left[\nabla_{\varphi} \sum_{i} \log \rho_{\varphi^{i}}^{i}\left(\boldsymbol{i d s} \boldsymbol{s}^{i} \mid s\right) \cdot \sum_{\boldsymbol{a}} \pi(\boldsymbol{a} \mid s, \boldsymbol{i d s})\right] \cdot Q_{\pi^{i}}\left(o^{i}, a^{i}\right) d s} \\
& -\frac{1}{\mathrm{~N}} \nabla_{\varphi} \boldsymbol{M}^{\rho}+\frac{2}{\mathrm{~N}}\left(\boldsymbol{M}^{\rho}-\left[\boldsymbol{M}^{\rho}\right]^{\mathrm{T}}\right) \nabla_{\varphi} \boldsymbol{M}^{\rho}
\end{aligned}
$$

```
Algorithm 1 The optimization process.
    Ensure: Collaborator assignment policy \(\left\{\rho^{i}\right\}_{i=1}^{N}\), collaborator-
    based multi-agent actor \(\left\{\pi^{i}\right\}_{i=1}^{N}\), and critics \(\left\{Q^{i}\right\}_{i=1}^{N}\);
    Initialize: \(\gamma, \mathcal{D} \leftarrow \emptyset, L_{1}, L_{2}, B ; / / L_{1}, L_{2}\) are intervals; \(B\) is the
    mini-batch size.
    Initialize: the parameters \(\theta^{i}, \varphi^{i}, \phi^{i}\) for \(\rho^{i}, \pi^{i}\), and \(Q^{i}\);
    for each episode do
        Reset state \(\leftarrow\left\{o_{0}^{i}\right\}_{i=1}^{N} ; / /\) drop \(i\) as \(\boldsymbol{o}_{0}\) for brevity;
        for each timestep \(t\) do
            Obtain the dual-features \(\boldsymbol{e}_{i r}\);
            for each intersection \(i\) do
                Get the collaborator indices \(\boldsymbol{i} \boldsymbol{d s}^{i}=\rho^{i}\left(\cdot \mid \boldsymbol{e}_{i r}\right)\) for each
                intersection;
                Query the collaborator representation \(\bar{e}_{\text {team }}^{i}\) with \(\boldsymbol{e}_{i r}\)
                and \(\boldsymbol{i} \boldsymbol{d s}^{i}\);
                Get the action \(a^{i}=\pi^{i}\left(\cdot \mid\left[e_{i r}^{i} \| \bar{e}_{\text {team }}^{i}\right]\right)\);
            end for
            Take joint actions \(\boldsymbol{a}_{t}\);
            Receive reward \(\boldsymbol{r}_{t}\) and observe the next state \(\mathbf{o}_{t+1}\);
            Add transition \(\left\{\boldsymbol{o}_{t}, \boldsymbol{i} \boldsymbol{d s}_{t}, \boldsymbol{a}_{t}, \boldsymbol{r}_{t}, \boldsymbol{o}_{t+1}\right\}\) into \(\mathcal{D}\);
        end for
        if episodes \(\geq L_{1}\) then
            Sample batch \(\left\{\boldsymbol{o}_{j}, \boldsymbol{i} \boldsymbol{d s}_{j}, \boldsymbol{a}_{j}, \boldsymbol{r}_{j}, \boldsymbol{o}_{j+1}\right\}_{j=0}^{B} \sim \mathcal{D}\);
            Update the CoS policy \(\rho^{i}\) using (11);
            Update the decision policy \(\pi^{i}\) using (12);
            Update the critic \(\phi^{i}\) using (13);
        end if
        Updating the target networks every \(L_{2}\) episodes ;
    end for
```

Thus, incorporating these constraints into the CoS policy gradient optimization enables the policy $\rho_{\varphi}$ to learn the optimal collaborator composition progressively. As a result, the policy can promote cooperative decision-making among intersections, resulting in enhanced traffic signal control and improved traffic flow efficiency.
4.2.3 Optimizing Decision Policy. Assumed we have $\boldsymbol{i} \boldsymbol{d} \boldsymbol{s} \sim \boldsymbol{\rho}_{t}$ to identify the most appropriate collaborators and then to optimize the multi-agent decision policy $\boldsymbol{\pi}_{t}$ as follows. For the decision policy, we can derive its gradient with the Eq. (7).

$$
\begin{aligned}
& \nabla_{\theta^{i}} \mathcal{J}(\varphi, \theta)=\int_{S} p^{\pi^{a l l}}(s) \sum_{\boldsymbol{i} \boldsymbol{d} \boldsymbol{s}} \rho(\boldsymbol{i} \boldsymbol{d} \boldsymbol{s} \mid s) \sum_{\boldsymbol{a}} \pi_{\theta}(\boldsymbol{a} \mid s, \boldsymbol{i} \boldsymbol{d} \boldsymbol{s}) . \\
& \nabla_{\theta} \sum_{i} \log \pi_{\theta^{i}}^{i}\left(a^{i} \mid o^{i}, \boldsymbol{i} \boldsymbol{d} \boldsymbol{s}^{i}\right) \cdot Q_{\pi^{i}}\left(o^{i}, a^{i}\right) d s \\
& \approx \mathbb{E}_{(s, \boldsymbol{a}, \boldsymbol{i} \boldsymbol{d} \boldsymbol{s}) \sim \mathcal{D}}\left[\nabla_{\theta} \sum_{i} \log \pi_{\theta^{i}}^{i}\left(a^{i} \mid o^{i}, \boldsymbol{i} \boldsymbol{d} s^{i}\right) \cdot Q_{\pi^{i}}\left(o^{i}, a^{i}\right)\right] \\
& =\mathbb{E}_{(s, \boldsymbol{a}, \boldsymbol{i} \boldsymbol{d} \boldsymbol{s}) \sim D}\left[\sum_{i} \frac{\nabla_{\theta^{i}} \pi_{\theta^{i}}^{i}\left(a^{i} \mid o^{i}, \boldsymbol{i} \boldsymbol{d} s^{i}\right)}{\pi_{\bar{\theta}^{i}}^{i}\left(a^{i} \mid o^{i}, \boldsymbol{i} \boldsymbol{d} s^{i}\right)} \cdot Q_{\pi^{i}}\left(o^{i}, a^{i}\right)\right]
\end{aligned}
$$

where $\pi_{\bar{\theta}^{i}}^{i}$ is the old decision policy used for sampling.
The critic is updated to minimize the difference between the predicted and actual returns, which resembles the action-value TDlearning [38]. The loss function for $Q^{\pi^{i}}$ is formulated as follows.

$$
\mathcal{L}_{Q^{\pi^{i}}}(\phi)=\mathbb{E}_{\left(o^{i}, a^{i}, r^{i}, o^{i^{\prime}}\right) \sim \mathcal{D}}\left[\left(y^{i}-Q^{\pi^{i}}\left(o^{i}, a^{i} ; \phi\right)\right)^{2}\right],
$$

| Dataset | Country | \#Total Int. | \#2-arm | \#3-arm | \#4-arm | Flow Type | min Flow (/hour) | max Flow | mean Flow |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Grid 4 × 4 | synthetic | 16 | 0 | 0 | 16 | multi-modal Gaussian (m.m.G) | 66 | 136 | 94.5 |
| Avenue 4 × 4 | synthetic | 16 | 0 | 0 | 16 | m.m.G | 94.5 | 666 | 364.6 |
| Grid 5 × 5 | synthetic | 25 | 0 | 0 | 25 | m.m.G | 120 | 1363 | 269.8 |
| Cologne8 | Germany | 8 | 1 | 3 | 4 | real flow, morning peak (8AM-9AM) | 134 | 212 | 139.0 |
| Nanshan | China | 29 | 1 | 6 | 22 | real flow, evening peak (6PM-7PM) | 160 | 1440 | 172.6 |

Table 1: The detailed statistics about evaluation scenarios

where $y^{i}=r^{i}+\gamma \max _{a^{i^{\prime}}} \widetilde{Q}^{\pi^{i}}\left(o^{i^{\prime}}, a^{i^{\prime}}\right)$ is the learning target, $\gamma$ is the discounted factor, and $\widetilde{Q}^{\pi^{i}}$ is the target network for intersection $i$.

The joint optimization scheme ensures the CoS policy and the collaborator-based decision policy converge in the same direction by optimizing the same objective function, which is to maximize the cumulative discounted return in an end-to-end manner. The proposed method facilitates effective decision-making and collaboration among intersections, allowing the two policies to work together harmoniously toward achieving the overall goal.

### 4.3 Algorithmic Framework

Here we provide a detailed pseudocode to elaborate the overall inference and training process. In the inference process, we first select suitable teammate IDs $\boldsymbol{i} \boldsymbol{d s}^{\boldsymbol{i}}$ for each intersection $i$ based on its observations $o^{i}$. Then we calculate the teammate vectors $\bar{e}_{\text {team }}^{i}$ according to the teammate IDs and concatenate them to the self vector $e_{i r}^{i}$ to obtain the action for decision making, and finally interact with the SUMO environment. In training, we use the derived loss for backpropagation training. The detailed process is presented in Algorithm 1.

## 5 EXPERIMENTS

### 5.1 Environments

The evaluation scenarios come from the Simulation of Urban Mobility (SUMO) ${ }^{1}$, which contains three synthetic scenarios and two real road network maps of different scales, including Grid 4 × 4, Avenue 4 × 4, Grid 5 × 5, Cologne8, and Nanshan. In Table 1, we present detailed statistics including the total number of intersections (\#Total Int.), along with the quantity of 2-arm, 3-arm, and 4-arm intersections in each scenario.

As for each scenario, each individual episode lasts for a time span of 3600 seconds, during which the action interval is $\Delta t=15$ seconds. The network design and hyper-parameter settings are provided in Appendix A.

### 5.2 Baselines

We analyze the performance of our method by comparing it with two conventional transportation techniques and six state-of-the-art (SOTA) RL/MARL algorithms.
Conventional Methods:

- Fixed Time Control (FTC) [33] with random offset executes each phase within a loop, utilizing a pre-defined phase duration.
- MaxPressure [19, 43] greedily chooses the phase with the maximum pressure, which is a SOTA transportation control method.
RL-based Methods:
- IPPO [1, 2] controls each intersection with an independent PPO agent, which is trained with the data from the current intersection.
- MAPPO [37, 59] executes with an independent PPO agent and is

[^2]| Methods | Average Trip Time (seconds) |  |  |  |  | Average Delay Time (seconds) |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Grid $\mathbf{4} \boldsymbol{\times} \mathbf{4}$ | Avenue $\mathbf{4} \times \mathbf{4}$ | Grid $\mathbf{5} \times \mathbf{5}$ | Cologne8 | Nanshan | Grid $\mathbf{4} \times \mathbf{4}$ | Avenue $\mathbf{4} \times \mathbf{4}$ | Grid $\mathbf{5} \times \mathbf{5}$ | Cologne8 | Nanshan |
| FTC | 206.68 ± 0.54 | 828.38 ± 8.17 | 550.38 ± 8.31 | $124.4 \pm 1.99$ | 729.02 ± 37.03 | 94.64 ± 0.43 | 1234.30 ± 6.50 | $790.18 \pm 7.96$ | 62.38 ± 2.95 | $561.69 \pm 37.09$ |
| MaxPressure | 175.97 ± 0.70 | $686.12 \pm 9.57$ | 274.15 ± 15.23 | $95.96 \pm 1.11$ | $720.89 \pm 29.94$ | 64.01 ± 0.71 | $952.53 \pm 12.48$ | 240.00 ± 18.43 | $31.93 \pm 1.07$ | 553.94 ± 32.61 |
| IPPO | 167.62 ± 2.42 | 431.31 ± 28.55 | 259.28 ± 9.55 | 90.87 ± 0.40 | 743.69 ± 38.9 | $56.38 \pm 1.46$ | $914.58 \pm 36.90$ | 243.58 ± 9.29 | 26.82 ± 0.43 | $577.99 \pm 42.22$ |
| MAPPO | $164.96 \pm 1.87$ | $565.67 \pm 44.8$ | $300.90 \pm 8.31$ | 97.68 ± 2.03 | $744.47 \pm 30.07$ | 53.65 ± 1.00 | $1185.2 \pm 167.48$ | 346.78 ± 28.25 | $33.37 \pm 1.97$ | $580.49 \pm 33.6$ |
| MAT | 246.13 ± 24.23 | 421.85 ± 73.13 | 356.81 ± 11.05 | $111.59 \pm 18.82$ | 754.28 ± 58.70 | $106.70 \pm 14.07$ | 565.42 ± 91.35 | 217.93 ± 40.64 | $25.23 \pm 8.69$ | 415.84 ± 75.59 |
| FRAP | $161.58 \pm 1.9$ | 383.71 ± 4.42 | $238.41 \pm 10.66$ | 88.61 ± 0.33 | 709.18 ± 21.46 | 50.02 ± 0.93 | 794.13 ± 42.52 | 203.95 ± 8.92 | 27.5 ± 0.24 | 542.43 ± 21.51 |
| MPLight | 179.51 ± 0.95 | 541.29 ± 45.24 | $261.76 \pm 6.60$ | 98.44 ± 0.62 | 668.81 ± 7.92 | 67.52 ± 0.97 | 1083.18 ± 63.38 | $213.78 \pm 14.44$ | 34.38 ± 0.63 | 494.05 ± 7.52 |
| CoLight | 163.52 ± 0.00 | 409.93 ± 0.00 | 242.37 ± 0.00 | $\underline{89.72 \pm 0.00}$ | 608.01 ± 0.00 | 51.58 ± 0.00 | 776.61 ± 0.00 | 248.32 ± 0.00 | 25.56 ± 0.00 | $\underline{428.95 \text { ± } 0.00}$ |
| Advanced-CoLight | 171.63 ± 1.71 | 421.44 ± 5.61 | 237.67 ± 3.02 | $91.22 \pm 1.01$ | 612.34 ± 9.79 | 52.31 ± 0.01 | $763.78 \pm 14.01$ | 242.50 ± 5.06 | $25.12 \pm 1.08$ | 512.45 ± 6.98 |
| MetaGAT | 165.23 ± 0.00 | $\underline{374.80 \pm 0.87}$ | 266.60 ± 0.00 | 90.74 ± 0.00 | 676.42 ± 0.00 | 53.20 ± 0.00 | 772.36 ± 0.00 | 234.80 ± 0.00 | 26.85 ± 0.00 | $503.42 \pm 0.00$ |
| DuaLight | 161.0 ± 0.00 | 396.65 ± 0.00 | 221.83 ± 0.00 | 89.74 ± 0.00 | 609.89 ± 0.00 | 49.32 ± 0.00 | $756.99 \pm 69.44$ | 237.71 ± 0.00 | 25.35 ± 0.00 | 429.49 ± 0.00 |
| CoSLight | 159.1 ± 3.12 | 364.21 ± 4.78 | 220.32 ± 1.71 | $90.46 \pm 0.55$ | 621.23 ± 7.17 | 46.11 ± 1.21 | $\underline{744.98 \pm 16.49}$ | $\mathbf{1 7 8 . 5 4} \boldsymbol{\pm} \mathbf{4 . 3 4}$ | $24.79 \pm 1.23$ | $476.57 \pm 17.12$ |

Table 2: Scenario-wise evaluation. Our method achieves either the best (boldface) or the second-best (underlined) performance.

| Methods | Average Rewards |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | Grid $\mathbf{4} \times \mathbf{4}$ | Avenue $\mathbf{4} \times \mathbf{4}$ | Grid $\mathbf{5} \times \mathbf{5}$ | Cologne8 | Nanshan |
| FTC | -0.614 ± 0.015 | $-4.503 \pm 0.025$ | $-2.346 \pm 0.052$ | $-2.114 \pm 0.021$ | $-3.479 \pm 0.186$ |
| MaxPressure | -0.393 ± 0.003 | -4.032 ± 0.040 | $-1.132 \pm 0.013$ | $-0.756 \pm 0.012$ | $-3.055 \pm 0.162$ |
| IPPO | -0.336 ± 0.004 | $-2.558 \pm 0.213$ | $-0.943 \pm 0.037$ | $-0.646 \pm 0.015$ | $-3.555 \pm 0.097$ |
| MAPPO | -0.308 ± 0.006 | $-2.744 \pm 0.238$ | $-1.273 \pm 0.107$ | $-1.697 \pm 0.132$ | $-4.161 \pm 0.195$ |
| MAT | -0.328 ± 0.001 | $-3.100 \pm 0.279$ | $-1.109 \pm 0.132$ | $-1.811 \pm 0.117$ | $-5.002 \pm 0.755$ |
| FRAP | -0.274 ± 0.000 | $-2.573 \pm 0.012$ | $-1.064 \pm 0.002$ | $-0.705 \pm 0.020$ | $-3.191 \pm 0.170$ |
| MPLight | -0.414 ± 0.012 | $-4.079 \pm 0.049$ | $-1.087 \pm 0.041$ | $-0.842 \pm 0.026$ | $-3.117 \pm 0.116$ |
| CoLight | -0.309 ± 0.006 | $-2.326 \pm 0.057$ | $\underline{-0.918 \pm 0.042}$ | $-0.695 \pm 0.008$ | $-2.939 \pm 0.092$ |
| Advanced-CoLight | -0.291 ± 0.011 | $\underline{-2.317 \pm 0.018}$ | $-1.112 \pm 0.018$ | $\underline{-0.607 \pm 0.001}$ | $\underline{-2.904 \pm 0.016}$ |
| MetaGAT | -0.468 ± 0.126 | $-2.538 \pm 0.077$ | $-1.326 \pm 0.311$ | $-0.805 \pm 0.168$ | $-3.289 \pm 0.261$ |
| DuaLight | -0.331 ± 0.112 | $-2.711 \pm 0.005$ | $-1.007 \pm 0.622$ | $-0.724 \pm 0.338$ | $-4.330 \pm 0.306$ |
| CoSLight | $-0.251_{ \pm 0.000}$ | $-2.309 \pm 0.068$ | $-0.890 \pm 0.012$ | $-0.538 \pm 0.007$ | $-2.899 \pm 0.014$ |

Table 3: Intersection-wise evaluation. Our method constantly achieves the best performance.

trained collectively using the data from all intersections, enabling an optimized coordinated traffic flow.

- MAT [55] is a strong baseline in MARL with centralized training with centralized execution paradigm, modeling the TSC as a sequential problem.
- FRAP [66] models phase competition and employs deep Q-network agent for each intersection to optimize traffic phase operation.
- MPLight [6] utilizes the concept of pressure as both state and reward to coordinate multiple intersections, which is based on FRAP.
- CoLight [52] leverages a GAT to extract neighboring information, thereby assisting the agent in optimizing queue length.
- Advanced-CoLight [65] combines advanced traffic state for the traffic movement representation with a pressure of queuing and demand of running for vehicles with CoLight, to enhance the decision-making process.
- MetaGAT [24] leverages GAT-based context to boost cooperation among intersections.
- DuaLight [25] introduces a scenario-specific experiential weight module and a scenario-shared co-train module to facilitate the information extraction of scenarios and intersections.


### 5.3 Evaluation Metrics

We utilize two evaluation metrics in our study. Firstly, at the scenario level [2], we compute the average delay, and average trip time by tracking vehicles in the scenario. Specifically, delay signifies the holdup caused by signalized intersections (either stop or approach delay) for a vehicle, and trip time denotes the complete duration of a vehicle's journey from its origin to its destination.

Secondly, at the intersection level, we employ the external reward of the environment as an evaluation criterion, including the average delay time, average wait time, average queue length, and average pressure for each intersection. These metrics are calculated at each individual intersection by averaging the values across all vehicles.

### 5.4 Main Results

Scenario-wise evaluation. As illustrated in Table 2, the performances marked in boldface and underlined represent the best and second-best results, respectively. CoSLight consistently achieves substantial performance improvements, reducing the average delay time by 7.68\%, the average trip time by 1.98\%, which not only validates the effectiveness of CoSLight but also highlights its potential to efficiently manage and enhance multi-intersection collaboration in various traffic scenarios.

Intersection-wise evaluation. Table 3 shows CoSLight achieves the best results in all scenarios. Compared to the second-best result, ours achieved a $7.71 \%$ improvement on average. This consistent performance enhancement across intersection-wise evaluation metrics underlines the robustness of our proposed method.

Notably, these findings provide strong evidence that our algorithm performs well not only in terms of global cooperation (scenario-wise evaluation) but also from the perspective of benefits at individual intersections (intersection-wise evaluation). This dual-level efficacy showcases the effectiveness of our approach, signifying its ability to foster overall road network performance while simultaneously optimizing individual intersection operations.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-08.jpg?height=266&width=829&top_left_y=284&top_left_x=191)
Figure 5: Ablation Studies

### 5.5 Ablation Analysis of Three Settings

Ablation of Components. Firstly, we selectively remove different modules, specifically the FRAP, Transformer, and Collaborator modules, to validate the necessity of each component in CoSLight. In Figure 5(a), (1) it is evident that the Transformer module that aggregates other intersections' information and the Teammate CoS module that adaptively selects collaborators are the most important. (2) Moreover, to justify the MLP design for CoS, we replace it in CoS with GNNs, where we could observe a significant slowdown of convergence and performance drop in CoS with GNN, due to GNN's computational complexity as the bottleneck. (3) To justify Transformer as a better design to aggregate other intersections' information, we replaced the transformer module in the dual extractor with GNNs (Dual with GNN). We see similar performance drops. Such a feature extractor encourages learning better embedding for each agent and understanding them better, shown in Figure 6.

Ablation of the Collaborator Matrix. To further assess the impact of the co-learned collaborator matrix, we conduct experiments where the matrix in the proposed CoS is replaced with both fixed (as topological adjacency matrix) and random (freezing the collaborator selection after randomly initializing top- $k$ selection) matrices. Figure 5(b) shows that using co-learned collaborator matrices in CoS can boost performance, highlighting the critical role of the dynamical collaboration matrix in achieving effective coordination. Thus, the joint optimization of the collaborator matrix with decision policies is key for optimizing cumulative rewards.

Ablation of Constraints on Collaborator Matrix. In Figure 5(c), we further evaluate the contributions of the constraints in Eq (8) and (9) by removing the Diagonal constraint, the Symmetry constraint, or both. Removing the Symmetry constraint significantly degrades performance, which underlines the symmetric interplay between each other is essential. Conversely, the Diagonal constraint has a marginal impact, primarily enhancing the convergence speed. These insights highlight the value of the Symmetry constraint for optimality and the Diagonal constraint for efficiency.

In summary, the ablations provide empirical evidence that each dimension of CoS is vital. The co-learning of the collaborator matrix, the adherence to specific constraints, and the integration of crucial components such as the FRAP, Transformer, and Collaborator modules all contribute to the robustness and effectiveness of the system. Through validation, we demonstrate that our model leads to enhanced performance in complex environments.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-08.jpg?height=342&width=801&top_left_y=254&top_left_x=1124)
Figure 6: Visualization of Dual-feature. Each color represents a specific intersection. CoSLight has captured unique features at each intersection with distinct clustering patterns.

### 5.6 Visualization Analysis of Dual-feature

We analyze the dual-feature embeddings from our Dual-Feature Extractor. As shown in Figure 6, we test 10 episodes for each intersection in each scenario, resulting in 2400 dual-feature embeddings visualized using the t-SNE technique [41].

These embeddings demonstrate a distinct clustering pattern, suggesting that our model captures unique features at each intersection effectively. This allows the model to group similar states together, adapting to variations in traffic conditions and intersection-level characteristics. This adaptability is a crucial advantage of our approach, contributing significantly to its performance improvement.

More results of all five scenarios under the above settings are in Appendix D - I. In conclusion, through rigorous experiments and insightful analysis, our study confirms that our method, which integrates dual-feature extraction and multi-intersection collaboration, provides an effective and efficient solution for the TSC.

### 5.7 Analysis of Collaborator Number $k$

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-08.jpg?height=329&width=799&top_left_y=1480&top_left_x=1121)
Figure 7: Violin plots display the performance trade-offs at varying numbers of collaborators.

Figure 7 shows the trade-off between the number of collaborators and performance. For example, in Avenue 4×4 (Figure 7(a)), $k=8$ yields the best results, suggesting an optimal balance between useful information and performance gains. Information from more collaborators beyond this point does not guarantee improved results and may lead to higher resource usage. This finding poses a direction for future work to dynamically determine the ideal number of collaborators, potentially enhancing the algorithm's efficiency.

### 5.8 Visualization of Collaborator Matrix

In this section, we visually analyze the collaborator matrix to offer an intuitive understanding of attention distribution among intersections during training. The results are shown at the start and end of training in the Cologne8 (8 intersections) and Avenue 4 × 4 (16

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-09.jpg?height=264&width=842&top_left_y=262&top_left_x=185)
Figure 8: Saliency maps of collaborator matrix. The deeper the color, the stronger the correlation. CoSLight has learned diagonal maximization and symmetry constraints.

intersections) scenarios, respectively. The saliency maps in Figure 8 depict the state of the collaborator matrix at the beginning and the end of the training, respectively.

Upon the conclusion of the training, we notice a deepening of the color along the diagonal elements of the saliency map. This signifies an increased self-attention, indicating that the intersections have adapted to pay more heed to their own states. Additionally, the symmetry apparent in the saliency map suggests mutual awareness among intersections. As the training progresses, intersections not only learn to focus on themselves but also pay attention to their peers, signifying a learned mutual collaboration.

These observations validate the effectiveness of our approach in creating a collaborative environment among intersections, thus leading to enhanced performance.

### 5.9 Visualization of Collaborator Selection

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-09.jpg?height=657&width=846&top_left_y=1371&top_left_x=180)
Figure 9: Collaborator selection on Cologne8, showing selfselection and efficient cross-collaboration at (b) $\mathrm{K}=1$ with predominantly solo dynamics, and (c) $\mathrm{K}=3$ with inter-agent collaboration with not just the topological selection.

Figure 9 depicts the collaborator selection process. For $K=1$ in Figure 9 (b), self-selection is prevalent; however, agent 0 displays varied collaboration patterns, likely due to the intricacy of its signal control tasks (refer to Figure 9 (a)), which require engaging with multiple collaborators for optimal traffic management. When $K$ increases to 3, as shown in Figure 9 (c), agents exhibit both selfselection and mutual collaboration, forming complex interaction networks. For example, agent 3 largely collaborates with agents 2 (non-neighbor) and 4 (neighbor); Similarly, agent 4 with agents 3 (neighbor) and 6 (neighbor); Also, agent 2 with agents 6 (nonneighbor) and 7 (non-neighbor). Specifically, agent 2 is quite far from 6 and 7, but they form a strong collaboration since agent 2 is in the office building and agents 6 and 7 are in the community residential region.

Overall, such learned patterns suggest strategic selection beyond topological neighbors. Collectively, these results affirm that the collaborator selection mechanism is adaptively responsive to both the complexity of traffic tasks and the benefits of strategic collaboration to optimize traffic flow.

### 5.10 Average Inference and Training Time

We collected 100 episodes over 100 training epochs to obtain the average inference time for CoS and Decision policies per episode and average training time per epoch. We experimented on 4 NVIDIA TITAN Xp GPUs(12G). In Table 4, across five scenarios, CoS inference and training times average $2.83 \%$ and $31.29 \%$, respectively, while Decision policy averages 2.66\% for inference and 63.21\% for training. The CoS strategy adds a 34.42\% time overhead, justifiable by its performance benefits.

|  | $\operatorname{CoS}$ | Decision policy | CoS Training | Decision Training | Total Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Grid $4 \times 4$ | $0.153 \pm 0.008$ | $0.143 \pm 0.008$ | $1.522 \pm 0.112$ | $2.940 \pm 0.163$ | $4.758 \pm 0.179$ |
| Avenue 4x4 | $0.161 \pm 0.006$ | $0.152 \pm 0.006$ | $1.423 \pm 0.176$ | $3.050 \pm 0.203$ | $4.785 \pm 0.276$ |
| Grid 5×5 | $0.168 \pm 0.011$ | $0.153 \pm 0.011$ | $2.531 \pm 0.093$ | $6.148 \pm 0.123$ | $9.000 \pm 0.123$ |
| Cologne8 | $0.111 \pm 0.007$ | $0.105 \pm 0.007$ | $2.001 \pm 0.096$ | $2.336 \pm 0.192$ | $4.553 \pm 0.186$ |
| Nanshan | $0.190 \pm 0.008$ | $0.181 \pm 0.008$ | $1.321 \pm 0.124$ | $4.130 \pm 0.511$ | $5.822 \pm 0.507$ |
| Avg (Percent) | 0.156(2.83\%) | 0.147(2.66\%) | 1.760(31.29\%) | 3.721(63.21\%) | 5.778 |

Table 4: Average inference and training time (s).

## 6 CONCLUSION

In this paper, we introduce an innovative approach to traffic signal control, employing a top- $k$ collaborator selection policy with a dual-feature extractor. This unique strategy allows for the effective extraction of phase- and intersection-level representations while adaptively selecting collaborators for enhanced multi-intersection collaboration. Moreover, we are the first to propose a joint optimization regime to train the CoS and decision policies simultaneously for maximizing the cumulative discounted return. Comprehensive experiments on both synthetic and real-world datasets validate our approach's superiority. The extensive analysis further reinforces the effectiveness and efficacy of CoSLight.

Future research could potentially explore an adaptive mechanism to efficiently determine the optimal number of collaborators, thereby enhancing the performance and effectiveness of traffic signal control. Moreover, enhancing the explainability of collaborator selection processes could provide valuable insights, potentially enabling more intuitive and transparent decision-making to promote cooperation.

## REFERENCES

[1] Ault, J., Hanna, J. P., and Sharon, G. Learning an interpretable traffic signal control policy. arXiv preprint arXiv:1912.11023 (2019).
[2] Ault, J., and Sharon, G. Reinforcement learning benchmarks for traffic signal control. In Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 1) (2021).
[3] Bellman, R. Dynamic programming. Science 153, 3731 (1966), 34-37.
[4] Böhmer, W., Kurin, V., and Whiteson, S. Deep coordination graphs. In International Conference on Machine Learning (2020), PMLR, pp. 980-991.
[5] Boutilier, C. Planning, learning and coordination in multiagent decision processes. In TARK (1996), vol. 96, pp. 195-210.
[6] Chen, C., Wei, H., Xu, N., Zheng, G., Yang, M., Xiong, Y., Xu, K., and Li, Z. Toward a thousand lights: Decentralized deep reinforcement learning for largescale traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence (2020), vol. 34, pp. 3414-3421.
[7] Da, L., Gao, M., Mei, H., and Wei, H. Prompt to transfer: Sim-to-real transfer for traffic signal control with prompt learning. In Proceedings of the AAAI Conference on Artificial Intelligence (2024), vol. 38, pp. 82-90.
[8] Da, L., Mei, H., Sharma, R., and Wei, H. Uncertainty-aware grounded action transformation towards sim-to-real transfer for traffic signal control. In 2023 62nd IEEE Conference on Decision and Control (CDC) (2023), IEEE, pp. 1124-1129.
[9] Devailly, F.-X., Larocque, D., and Charlin, L. Ig-rl: Inductive graph reinforcement learning for massive-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems 23, 7 (2022), 7496-7507.
[10] Du, W., Ye, J., Gu, J., Li, J., Wei, H., and Wang, G. Safelight: A reinforcement learning method toward collision-free traffic signal control. In Proceedings of the AAAI conference on artificial intelligence (2023), vol. 37, pp. 14801-14810.
[11] Du, X., Li, Z., Long, C., Xing, Y., Philip, S. Y., and Chen, H. Felight: Fairnessaware traffic signal control via sample-efficient reinforcement learning. IEEE Transactions on Knowledge and Data Engineering (2024).
[12] Foerster, J., Farquhar, G., Afouras, T., Nardelli, N., and Whiteson, S. Counterfactual multi-agent policy gradients. In Proceedings of the AAAI conference on artificial intelligence (2018), vol. 32.
[13] Han, X., Zhao, T., Liu, Y., Hu, X., and Shah, N. MLPInit: Embarrassingly simple GNN training acceleration with MLP initialization. In The Eleventh International Conference on Learning Representations (2023).
[14] Hao, Q., Huang, W., Feng, T., Yuan, J., and Li, Y. Gat-mf: Graph attention mean field for very large scale multi-agent reinforcement learning. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (2023), pp. 685-697.
[15] Jiang, H., Li, Z., Li, Z., Bai, L., Mao, H., Ketter, W., and Zhao, R. A general scenario-agnostic reinforcement learning for traffic signal control. IEEE Transactions on Intelligent Transportation Systems (2024).
[16] Jiang, H., Li, Z., Wei, H., Xiong, X., Ruan, J., Lu, J., Mao, H., and Zhao, R. X-light: Cross-city traffic signal control using transformer on transformer as meta multi-agent reinforcement learner. arXiv preprint arXiv:2404.12090 (2024).
[17] Jiang, J., Dun, C., Huang, T., and Lu, Z. Graph convolutional reinforcement learning. arXiv preprint arXiv:1810.09202 (2018).
[18] Jiang, Q., Li, J., Sun, W., and Zheng, B. Dynamic lane traffic signal control with group attention and multi-timescale reinforcement learning. IJCAI.
[19] Kouvelas, A., Lioris, J., Fayazi, S. A., and Varaiya, P. Maximum pressure controller for stabilizing queues in signalized arterial networks. Transportation Research Record 2421, 1 (2014), 133-141.
[20] Kuyer, L., Whiteson, S., Bakker, B., and Vlassis, N. Multiagent reinforcement learning for urban traffic control using coordination graphs. In Machine Learning and Knowledge Discovery in Databases: European Conference, ECML PKDD (2008), pp. 656-671.
[21] Labres, J. V., Bazzan, A. L., and Abdoos, M. Improving traffic signal control with joint-action reinforcement learning. In 2021 IEEE Symposium Series on Computational Intelligence (SSCI) (2021), pp. 01-08.
[22] Liang, E., Su, Z., Fang, C., and Zhong, R. Oam: An option-action reinforcement learning framework for universal multi-intersection control. In Proceedings of the AAAI Conference on Artificial Intelligence (2022), vol. 36, pp. 4550-4558.
[23] Liu, Y., Luo, G., Yuan, Q., Li, J., Jin, L., Chen, B., and Pan, R. Gplight: grouped multi-agent reinforcement learning for large-scale traffic signal control. In Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence (2023), pp. 199-207.
[24] Lou, Y., Wu, J., and Ran, Y. Meta-reinforcement learning for multiple traffic signals control. In Proceedings of the 31st ACM International Conference on Information \& Knowledge Management (2022), pp. 4264-4268.
[25] Lu, J., Ruan, J., Jiang, H., Li, Z., Mao, H., and Zhao, R. Dualight: Enhancing traffic signal control by leveraging scenario-specific and scenario-shared knowledge. arXiv preprint arXiv:2312.14532 (2023).
[26] Ma, J., and Wu, F. Feudal multi-agent deep reinforcement learning for traffic signal control. In Proceedings of the 19th International Conference on Autonomous Agents and Multiagent Systems (AAMAS) (2020), pp. 816-824.
[27] Mao, H., Liu, W., Hao, J., Luo, J., Li, D., Zhang, Z., Wang, J., and Xiao, Z. Neighborhood cognition consistent multi-agent reinforcement learning. In Proceedings of the AAAI conference on artificial intelligence (2020), vol. 34, pp. 7219-7226.
[28] Mao, H., Zhao, R., Chen, H., Hao, J., Chen, Y., Li, D., Zhang, J., and Xiao, Z. Transformer in transformer as backbone for deep reinforcement learning. arXiv preprint arXiv:2212.14538 (2022).
[29] Mao, H., Zhao, R., Li, Z., Xu, Z., Chen, H., Chen, Y., Zhang, B., Xiao, Z., Zhang, J., and Yin, J. Pdit: Interleaving perception and decision-making transformers for deep reinforcement learning. arXiv preprint arXiv:2312.15863 (2023).
[30] Mei, H., Lei, X., Da, L., Shi, B., and Wei, H. Libsignal: An open library for traffic signal control. Machine Learning (2023), 1-37.
[31] Mei, H., Li, J., Shi, B., and Wei, H. Reinforcement learning approaches for traffic signal control under missing data. arXiv preprint arXiv:2304.10722 (2023).
[32] Oroojlooy, A., Nazari, M., Hajinezhad, D., and Silva, J. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. Advances in Neural Information Processing Systems 33 (2020), 4079-4090.
[33] Roess, R. P., Prassas, E. S., and McShane, W. R. Traffic engineering. 2004.
[34] Ruan, J., Du, Y., Xiong, X., Xing, D., Li, X., Meng, L., Zhang, H., Wang, J., and Xu, B. Gcs: Graph-based coordination strategy for multi-agent reinforcement learning. arXiv preprint arXiv:2201.06257 (2022).
[35] Ruan, J., Hao, X., Li, D., and Mao, H. Learning to collaborate by grouping: a consensus-oriented strategy for multi-agent reinforcement learning. arXiv preprint arXiv:2307.15530 (2023).
[36] Ruan, J., Xie, R., Xiong, X., Xu, S., and Xu, B. Made: Multi-scale decision enhancement for multi-agent reinforcement learning. In ICASSP 2024-2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) (2024), IEEE, pp. 31-35.
[37] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347 (2017).
[38] Sutton, R. S. Learning to predict by the methods of temporal differences. Machine learning 3 (1988), 9-44.
[39] Sutton, R. S., and Barto, A. G. Introduction to reinforcement learning. 1998.
[40] Tolstikhin, I. O., Houlsby, N., Kolesnikov, A., Beyer, L., Zhai, X., Unterthiner, T., Yung, J., Steiner, A., Keysers, D., Uszkoreit, J., Lucic, M., and Dosovitskiy, A. Mlp-mixer: An all-mlp architecture for vision. In Advances in Neural Information Processing Systems (2021), pp. 24261-24272.
[41] Van der Maaten, L., and Hinton, G. Visualizing data using t-sne. Journal of machine learning research 9, 11 (2008).
[42] Van der Pol, E., and Oliehoek, F. A. Coordinated deep reinforcement learners for traffic light control. Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016) 8 (2016), 21-38.
[43] Varaiya, P. The max-pressure controller for arbitrary networks of signalized intersections. Advances in dynamic network modeling in complex transportation systems (2013), 27-66.
[44] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. Attention is all you need. In Advances in Neural Information Processing Systems (2017), pp. 5998-6008.
[45] Vlachogiannis, D. M., Wei, H., Moura, S., and Macfarlane, J. Humanlight: Incentivizing ridesharing via human-centric deep reinforcement learning in traffic signal control. Transportation Research Part C: Emerging Technologies 162 (2024), 104593.
[46] Wang, T., Cao, J., and Hussain, A. Adaptive traffic signal control for largescale scenario with cooperative group-based multi-agent reinforcement learning. Transportation research part C: emerging technologies 125 (2021), 103046.
[47] Wang, T., Dong, H., Lesser, V., and Zhang, C. Roma: Multi-agent reinforcement learning with emergent roles. arXiv preprint arXiv:2003.08039 (2020).
[48] Wang, T., Gupta, T., Mahajan, A., Peng, B., Whiteson, S., and Zhang, C. Rode: Learning roles to decompose multi-agent tasks. arXiv preprint arXiv:2010.01523 (2020).
[49] Wang, X., Gu, P., Wang, P., Wang, B., Zhou, Z., Bai, L., and Wang, Y. Graph-free learning in graph-structured data: A more efficient and accurate spatiotemporal learning perspective. arXiv preprint arXiv:2301.11742 (2023).
[50] Wei, H., Chen, C., Wu, K., Zheng, G., Yu, Z., Gayah, V., and Li, Z. Deep reinforcement learning for traffic signal control along arterials.
[51] Wei, H., Chen, C., Zheng, G., Wu, K., Gayah, V., Xu, K., and Li, Z. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining (2019), pp. 1290-1298.
[52] Wei, H., Xu, N., Zhang, H., Zheng, G., Zang, X., Chen, C., Zhang, W., Zhu, Y., Xu, K., and Li, Z. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management (2019), pp. 1913-1922.
[53] Wei, H., Zheng, G., Gayah, V., and Li, Z. A survey on traffic signal control methods. arXiv preprint arXiv:1904.08117 (2019).
[54] Wei, H., Zheng, G., Yao, H., and Li, Z. Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining (2018), pp. 2496-2505.

[55] Wen, M., Kuba, J., Lin, R., Zhang, W., Wen, Y., Wang, J., and Yang, Y. Multiagent reinforcement learning is a sequence modeling problem. Advances in Neural Information Processing Systems 35 (2022), 16509-16521.
[56] Wu, L., Wang, M., Wu, D., and Wu, J. Dynstgat: Dynamic spatial-temporal graph attention network for traffic signal control. In Proceedings of the 30th ACM International Conference on Information \& Knowledge Management (2021), pp. 2150-2159.
[57] Wu, Y., Zhuang, D., Labbe, A., and Sun, L. Inductive graph neural networks for spatiotemporal kriging. In Proceedings of the AAAI Conference on Artificial Intelligence (2021), vol. 35, pp. 4478-4485.
[58] Ye, Y., Zhao, W., Wei, T., Hu, S., and Chen, M. Fedlight: Federated reinforcement learning for autonomous multi-intersection traffic signal control. In 2021 58th ACM/IEEE Design Automation Conference (DAC) (2021), IEEE, pp. 847-852.
[59] Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., and Wu, Y. The surprising effectiveness of ppo in cooperative multi-agent games. Advances in Neural Information Processing Systems 35 (2022), 24611-24624.
[60] Yu, Z., Liang, S., Wei, L., Jin, Z., Huang, J., Cai, D., He, X., and Hua, X.-S. Macar: Urban traffic light control via active multi-agent communication and action rectification. In Proceedings of the Twenty-Ninth International Conference on International Joint Conferences on Artificial Intelligence (2021), pp. 2491-2497.
[61] Zhang, B., Mao, H., Li, L., Xu, Z., Li, D., Zhao, R., and Fan, G. Stackelberg decision transformer for asynchronous action coordination in multi-agent systems. arXiv preprint arXiv:2305.07856 (2023).
[62] Zhang, H., Liu, C., Zhang, W., Zheng, G., and Yu, Y. Generalight: Improving environment generalization of traffic signal control via meta reinforcement learning. In Proceedings of the 29th ACM International Conference on Information \& Knowledge Management (2020), pp. 1783-1792.
[63] Zhang, K., Yang, Z., Liu, H., Zhang, T., and Basar, T. Fully decentralized multi-agent reinforcement learning with networked agents. In International Conference on Machine Learning (2018), pp. 5872-5881.
[64] Zhang, L., Wu, Q., and Deng, J. Attentionlight: Rethinking queue length and attention mechanism for traffic signal control. arXiv preprint arXiv:2201.00006 (2021).
[65] Zhang, L., Wu, Q., Shen, J., Lü, L., Du, B., and Wu, J. Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control. In International Conference on Machine Learning (2022), PMLR, pp. 26645-26654.
[66] Zheng, G., Xiong, Y., Zang, X., Feng, J., Wei, H., Zhang, H., Li, Y., Xu, K., and Li, Z. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management (2019), pp. 1963-1972.
[67] Zhong, L., Yang, J., Chen, Z., and Wang, S. Contrastive graph convolutional networks with generative adjacency matrix. IEEE Transactions on Signal Processing 71 (2023), 772-785.

## Appendices

## A DETAILED NETWORK ARCHITECTURE AND HYPER-PARAMETERS DESCRIPTIONS

There is a summary of all the neural networks used in our framework about the network structure, layers, and activation functions.

|  | Network Structure | Layers | Hidden Size | Activation Functions |
| :--- | :--- | :--- | :--- | :--- |
| FRAP | FRAP ${ }^{1}$ | - | - | - |
| Transformer Backbone | Positional Embedding | 1 | 64 | None |
|  | Encoder Layer | 2 | 64 | ReLu |
|  | Output Layer (MLP) 3 | 1 | 32 | ReLu |
| Top-k Collaborator Assignment | MLP | 2 | 64 | ReLu |
| Actor | MLP+RNN+MLP | 3 | [64]+[64]+[32] | ReLu |
| Critic | MLP | 2 | 64 | ReLu |

Table A1: The Summary for Network Architecture

There are our hyper-parameter settings for the training, shown in Table A2.
By the way, we refer readers to the source code in the supplementary to check the detailed hyper-parameters.

## B THE DETAILS ABOUT FRAP

At the phase level, we adopt FRAP [66] to obtain the phase-wise representation. The raw observations $o$ from the simulator include $K$ features, such as the number of vehicles, queue length, the current phase, the flow, etc. For any traffic movement $m, m \in\{1, \ldots, 8\}$ in an intersection $i$, the $k$-th feature in the raw observation can be denoted as $o_{m, k}^{i}$. For brevity, the superscript $i$ is omitted hereinafter. First, the embedding of traffic movement $m$ is obtained by Multi-Layer Perceptron (MLP):

$$
\boldsymbol{e}_{m}=\|_{k=1}^{K} \operatorname{Sigmoid}\left(M L P_{k}\left(o_{m, k}\right)\right),
$$

where || denotes concatenation, and Sigmoid is the activation function. Then FRAP module is applied to extract the phase competition representation, denoted as follows.

$$
\boldsymbol{e}_{p c r}=\operatorname{FRAP}\left(\boldsymbol{e}_{m_{1}}, \ldots, \boldsymbol{e}_{m_{8}}\right) .
$$

The process can be summarized as follows.

(1) Phase embedding: Each phase $p$ consists of two movements $m_{1}, m_{2}$, and we get the phase embedding $\boldsymbol{e}_{p}=\boldsymbol{e}_{m_{1}}+\boldsymbol{e}_{m_{2}}$.
(2) Phase pair representation: For any pair $p_{k}, p_{l}$ from different phases, the pairwise relation vector is $\boldsymbol{e}_{p_{k}, p_{l}}=\boldsymbol{e}_{p_{k}} \| \boldsymbol{e}_{p_{l}}$. Gathering the vectors of all phase pairs can obtain the pair demand embedding volume $E$. Then the phase pair representation can be denoted as $\boldsymbol{e}_{p p r}=\operatorname{Conv}_{1 \times 1}(E)$, where $\operatorname{Conv}_{1 \times 1}$ is the convolutional layer with $1 \times 1$ filters.
(3) Phase competition: Let $\boldsymbol{M}$ be phase competition mask, and the phase competition representation can be obtained by: $\boldsymbol{e}_{p c r}=$ $\operatorname{Conv}_{1 \times 1}\left(\boldsymbol{e}_{p p r} \otimes \boldsymbol{M}\right)$, where ⊗ is the element-wise multiplication. Here, we reshape $\boldsymbol{e}_{p c r}$ as a vector through flatten operation.

Finally, an MLP is utilized to mine the phase representation in the intersection $i$ as follows.

$$
\boldsymbol{e}_{p r}^{i}=M L P\left(\boldsymbol{e}_{p c r}\right)
$$

## C THE DETAILS ABOUT EVALUATION SETTINGS

In Table 1, we present detailed statistics including the total number of intersections (\#Total Int.), along with the quantity of 2-arm, 3-arm, and 4-arm intersections in each scenario.

In real-world traffic scenarios, many intersections don't conform to a standard four-arm structure, potentially having varied lane counts and orientations. To ensure the broad application of our method across diverse scenarios, we intentionally conducted experiments in two settings that feature non-standard intersections: Cologne8 and Nanshan.

These scenarios incorporate not just the typical four-arm intersections but also irregular ones where the number and direction of lanes deviate from the standard. By running experiments in such environments, we demonstrate that our approach is effective not only in handling standard intersections but also excels in managing these irregularities. This further underscores the robustness and potential wide-scale applicability of our methodology.

[^3]| Description textbfValue |  |
| :--- | :--- |
| optimizer | AdamW |
| learning rate | $5 * 10^{-4}$ |
| group embedding size | 32 |
| attention head | 8 |
| transformer layer | 2 |
| actor embedding size | 32 |
| state key | ['current_phase',' car_num',' queue_length', 'occupancy',' flow',' stop_car_num',' pressure'] |
| number of actions | 8 |
| interaction steps | 300000 |
| $\alpha$ | $10^{-4}$ |
| $\beta_{1}$ | 0.9 |
| $\beta_{2}$ | 0.999 |
| $\varepsilon$-greedy $\varepsilon$ | $10^{-5}$ |
| clipping $\epsilon$ | 0.2 |
| seed | [0, 10) |
| number of process | 64 |
| eval interval | 4000 |
| eval episodes | 100 |

Table A2: The hyper-parameter settings.

## D ADDITIONAL MAIN RESULTS OF INTERSECTION-WISE EVALUATIONS

In the section, we provide the additional results with the intersection-level evaluation in Table A3. Our algorithm consistently yielded favorable results, even achieving superior evaluation improvements in many cases. This consistent performance enhancement across intersection-wise evaluation metrics underlines the robustness of our proposed method.

Notably, these findings provide strong evidence that our algorithm performs well not only in terms of global cooperation but also from the perspective of benefits at individual intersections. This dual-level efficacy showcases the effectiveness of our approach, signifying its ability to foster overall road network performance while simultaneously optimizing individual intersection operations.

Moreover, the consistent and superior performance across various intersection-wise evaluations signifies the algorithm's ability to handle different traffic scenarios and dynamics effectively. It's worth noting that traffic scenarios can be widely varied and unpredictable, thus the adaptability shown by our model underscores its real-world application potential.

| Model | Intersection-wise Metrics | Grid 4 × 4 | Avenue 4 × 4 | Grid 5 × 5 | Cologne 8 | Nanshan |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FTC | Total | -0.614 ± 0.015 | -4.503 ± 0.025 | -2.346 ± 0.052 | -2.114 ± 0.021 | $-3.479 \pm 0.186$ |
|  | Delay time | $-0.065 \pm 0.001$ | $-0.660 \pm 0.004$ | $-0.213 \pm 0.010$ | $-0.214 \pm 0.000$ | $-0.603 \pm 0.050$ |
|  | Wait time | $-0.279 \pm 0.007$ | $-1.175 \pm 0.010$ | $-0.605 \pm 0.006$ | $-1.210 \pm 0.013$ | $-1.566 \pm 0.043$ |
|  | Queue length | $-0.203 \pm 0.005$ | $-2.294 \pm 0.018$ | $-1.154 \pm 0.028$ | $-0.564 \pm 0.007$ | $-1.079 \pm 0.095$ |
|  | Pressure | -0.066 ± 0.001 | $-0.372 \pm 0.005$ | $-0.373 \pm 0.015$ | $-0.125 \pm 0.000$ | $-0.229 \pm 0.052$ |
| MaxPressure | Total | -0.393 ± 0.003 | -4.032 ± 0.040 | $-1.132 \pm 0.013$ | -0.756 ± 0.012 | $-3.055 \pm 0.162$ |
|  | Delay time | $-0.055 \pm 0.000$ | $-0.600 \pm 0.009$ | $-0.123 \pm 0.002$ | $-0.143 \pm 0.002$ | $-0.547 \pm 0.062$ |
|  | Wait time | $-0.173 \pm 0.002$ | $-1.168 \pm 0.012$ | $-0.379 \pm 0.008$ | $-0.373 \pm 0.006$ | $-1.398 \pm 0.032$ |
|  | Queue length | $-0.115 \pm 0.000$ | $-1.811 \pm 0.023$ | $-0.447 \pm 0.009$ | -0.198 ± 0.005 | $-0.958 \pm 0.066$ |
|  | Pressure | $-0.050 \pm 0.001$ | $-0.453 \pm 0.006$ | $-0.184 \pm 0.003$ | $-0.042 \pm 0.001$ | -0.153 ± 0.020 |
| Frap | Total | -0.274 ± 0.000 | -2.573 ± 0.012 | $-1.064 \pm 0.002$ | -0.705 ± 0.020 | $-3.191 \pm 0.170$ |
|  | Delay time | $-0.051 \pm 0.001$ | $-0.403 \pm 0.003$ | $-0.120 \pm 0.001$ | $-0.146 \pm 0.001$ | $-0.600 \pm 0.012$ |
|  | Wait time | $-0.107 \pm 0.001$ | $-0.525 \pm 0.004$ | $-0.352 \pm 0.002$ | $-0.313 \pm 0.003$ | $-1.391 \pm 0.021$ |
|  | Queue length | $-0.079 \pm 0.000$ | $-1.287 \pm 0.010$ | $-0.392 \pm 0.002$ | $-0.196 \pm 0.001$ | $-0.985 \pm 0.090$ |
|  | Pressure | -0.035 ± 0.000 | $-0.436 \pm 0.002$ | $-0.193 \pm 0.001$ | $-0.042 \pm 0.000$ | $-0.215 \pm 0.020$ |
| IPPO | Total | $-0.336 \pm 0.004$ | -2.558 ± 0.213 | $-0.943 \pm 0.037$ | $-0.646 \pm 0.015$ | $-3.555 \pm 0.097$ |
|  | Delay time | $-0.053 \pm 0.000$ | $-0.314 \pm 0.011$ | $-0.104 \pm 0.005$ | $-0.133 \pm 0.001$ | $-0.586 \pm 0.027$ |
|  | Wait time | $-0.145 \pm 0.002$ | $-0.395 \pm 0.064$ | $-0.325 \pm 0.015$ | $-0.314 \pm 0.001$ | $-1.572 \pm 0.056$ |
|  | Queue length | $-0.095 \pm 0.001$ | $-1.103 \pm 0.029$ | $-0.352 \pm 0.011$ | $-0.164 \pm 0.004$ | $-1.170 \pm 0.026$ |
|  | Pressure | $-0.043 \pm 0.001$ | -0.346 ± 0.021 | $-0.162 \pm 0.009$ | $-0.037 \pm 0.001$ | $-0.227 \pm 0.017$ |
| MAPPO | Total | -0.308 ± 0.006 | $-2.744 \pm 0.238$ | $-1.273 \pm 0.107$ | $-1.697 \pm 0.132$ | $-4.161 \pm 0.195$ |
|  | Delay time | $-0.051 \pm 0.001$ | $-0.390 \pm 0.039$ | $-0.126 \pm 0.008$ | -0.207 ± 0.013 | $-0.682 \pm 0.020$ |
|  | Wait time | $-0.132 \pm 0.003$ | $-0.497 \pm 0.060$ | $-0.334 \pm 0.019$ | $-0.899 \pm 0.064$ | $-1.710 \pm 0.094$ |
|  | Queue length | $-0.085 \pm 0.002$ | $-1.433 \pm 0.139$ | $-0.552 \pm 0.054$ | $-0.443 \pm 0.042$ | $-1.446 \pm 0.096$ |
|  | Pressure | $-0.040 \pm 0.001$ | $-0.423 \pm 0.037$ | $-0.260 \pm 0.031$ | $-0.147 \pm 0.022$ | $-0.323 \pm 0.010$ |
| MPlight | Total | $-0.414 \pm 0.012$ | $-4.079 \pm 0.049$ | $-1.087 \pm 0.041$ | $-0.842 \pm 0.026$ | $-3.117 \pm 0.116$ |
|  | Delay time | $-0.056 \pm 0.001$ | $-0.656 \pm 0.022$ | $-0.115 \pm 0.006$ | $-0.150 \pm 0.002$ | $-0.561 \pm 0.019$ |
|  | Wait time | $-0.182 \pm 0.006$ | $-0.907 \pm 0.112$ | $-0.362 \pm 0.008$ | $-0.424 \pm 0.015$ | $-1.430 \pm 0.053$ |
|  | Queue length | $-0.124 \pm 0.003$ | $-2.057 \pm 0.120$ | $-0.429 \pm 0.018$ | $-0.225 \pm 0.008$ | $-0.964 \pm 0.043$ |
|  | Pressure | $-0.052 \pm 0.001$ | $-0.459 \pm 0.013$ | $-0.181 \pm 0.013$ | $-0.045 \pm 0.002$ | $-0.162 \pm 0.006$ |
| CoLight | Total | $-0.309 \pm 0.006$ | $-2.326 \pm 0.057$ | $-0.918 \pm 0.042$ | $-0.695 \pm 0.008$ | $-2.939 \pm 0.092$ |
|  | Delay time | $-0.051 \pm 0.000$ | $-0.395 \pm 0.010$ | $-0.099 \pm 0.004$ | $-0.132 \pm 0.001$ | $-0.559 \pm 0.041$ |
|  | Wait time | $-0.135 \pm 0.003$ | $-0.440 \pm 0.015$ | $-0.283 \pm 0.011$ | $-0.351 \pm 0.005$ | $-1.321 \pm 0.049$ |
|  | Queue length | $-0.083 \pm 0.002$ | $-1.114 \pm 0.032$ | $-0.356 \pm 0.019$ | $-0.171 \pm 0.003$ | $-0.880 \pm 0.012$ |
|  | Pressure | $-0.039 \pm 0.001$ | $-0.376 \pm 0.007$ | $-0.180 \pm 0.017$ | $-0.041 \pm 0.002$ | $-0.179 \pm 0.006$ |
| MetaGAT | Total | $-0.468 \pm 0.126$ | $-2.538 \pm 0.077$ | $-1.326 \pm 0.311$ | $-0.805 \pm 0.168$ | $-3.289 \pm 0.261$ |
|  | Delay time | $-0.059 \pm 0.008$ | $-0.399 \pm 0.009$ | $-0.139 \pm 0.029$ | $-0.144 \pm 0.009$ | $-0.627 \pm 0.031$ |
|  | Wait time | $-0.195 \pm 0.042$ | $-0.531 \pm 0.055$ | $-0.377 \pm 0.045$ | $-0.409 \pm 0.101$ | $-1.424 \pm 0.08$ |
|  | Queue length | $-0.153 \pm 0.06$ | $-1.207 \pm 0.061$ | $-0.55 \pm 0.155$ | $-0.207 \pm 0.047$ | $-1.022 \pm 0.13$ |
|  | Pressure | $-0.061 \pm 0.017$ | $-0.402 \pm 0.014$ | $-0.26 \pm 0.087$ | $-0.046 \pm 0.012$ | $-0.215 \pm 0.028$ |
| Ours | Total | $-0.251 \pm 0.000$ | $-2.309 \pm 0.068$ | -0.890 ± 0.012 | -0.538 ± 0.007 | $-2.899 \pm 0.014$ |
|  | Delay time | $-0.041 \pm 0.000$ | $-0.551 \pm 0.004$ | $-0.090 \pm 0.006$ | -0.117 ± 0.002 | $-0.532 \pm 0.011$ |
|  | Wait time | $-\mathbf{0 . 1 0 0} \pm \mathbf{0 . 0 0 2}$ | $-0.597 \pm 0.008$ | $-0.281 \pm 0.011$ | $-0.243 \pm 0.001$ | $-1.39 \pm 0.037$ |
|  | Queue length | $-\mathbf{0 . 0 6 1} \pm \mathbf{0 . 0 0 1}$ | $-0.231 \pm 0.013$ | $-0.358 \pm 0.007$ | -0.120 ± 0.002 | $-0.801 \pm 0.031$ |
|  | Pressure | $-0.039 \pm 0.002$ | $-0.492 \pm 0.005$ | $-\mathbf{0 . 1 5 1} \pm \mathbf{0 . 0 0 3}$ | $-0.020 \pm 0.007$ | $-0.232 \pm 0.011$ |

Table A3: Performance on synthetic and real-world data using intersection-wise evaluation.

## E ADDITIONAL ABLATION OF VARIOUS SETTINGS

## E. 1 Additional Ablation of Various Collaborator Matrix

We conduct a comprehensive ablation study regarding different collaborator matrices. In this context, the "fixed matrix" signifies selecting the nearest four intersections as neighbors based on the topology, centered around oneself, and keeping it constant throughout the experiment. Meanwhile, the "random matrix" refers to randomly choosing four intersections as collaborators at each instance, making it possible that different intersections to be selected at various times.

The experimental results indicate that our approach, which jointly optimizes the selection of collaborators, is superior. For instance, in scenarios like Grid 4 × 4 and Grid 5 × 5, using a fixed or random collaborator matrix leads to performance degradation, with the performance deteriorating even further in the latter stages of learning. Observing all five scenarios, both the fixed and random matrices demonstrate similar performance trends. This suggests that such non-learning-based approaches may lack adaptability to the dynamic nature of traffic scenarios and can't effectively capture the intricate interactions among intersections. In contrast, our joint optimization paradigm is better positioned to leverage the interplay and achieve optimal collaboration for boosting traffic signal control.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-15.jpg?height=915&width=1633&top_left_y=831&top_left_x=245)
Figure A1: Learning curves of the ablation study about various collaborator matrices.

## E. 2 Additional Ablation about the Constraints

To assess the significance of the constraints in Equations (8) and (9), we conduct a thorough ablation study across five scenarios. Specifically:

- w/o Diagonal: The constraint for diagonal maximization is removed.
- w/o Symmetry: The symmetry constraint is omitted.
- w/o Both: Both the diagonal maximization and symmetry constraints are eliminated.

From this setup, we aim to understand the individual and combined roles of these constraints in the overall performance and adaptability of our model in various traffic situations.

As depicted in Figure A2, for scenarios like Grid 4 × 4 and Grid 5 × 5, all these configurations can eventually achieve similar performance levels. However, when incorporating the proposed constraints, there's a clear advantage in terms of quickly reaching peak performance, thus showcasing faster convergence. Specifically, in the Grid 4 × 4 scenario, removing the diagonal maximization constraint results in significant performance degradation in the early stages. This suggests that decisions in this scenario might rely more heavily on the features of the intersection itself. On the other hand, other scenarios display larger performance drops when the symmetry constraint is removed, indicating a greater need to consider mutual characteristics for more decisive and interoperable decision-making. Both Cologne8 and Nanshan scenarios show a trend of stagnating learning when constraints are removed. This implies that these constraints play a vital role in guiding the learning
process, especially in scenarios with potentially intricate internal dynamics. By adding these constraints, the exploration space becomes more compact, making it easier to learn an effective decision-making strategy.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-16.jpg?height=900&width=1633&top_left_y=434&top_left_x=245)
Figure A2: Learning curves of the ablation study about various constraints.

## E. 3 Additional Ablation about the Main Components

First, let us delineate the experimental setup for this section.

- w/o FRAP: Remove the FRAP module from the dual-feature extractor, retaining only the intersection-level features.
- w/o Transformer: Eliminate the Transformer module from the dual-feature extractor, keeping solely the phase-level features.
- w/o Teammate: Remove the CoS module, resulting in no teammate coordination.
- CoS with GNN: Replace the MLPs in the CoS module with GNNs.

In this section, we present multi-dimensional training curves for various evaluation metrics including average episode rewards, average delay time, average wait time, average queue length, and average pressure across different scenarios. These results supplement our main ablation studies and provide a more comprehensive understanding of the performance and robustness of our algorithm under various conditions.

Ablation analysis on average episode rewards. As shown in Figure A3, In experiments across Grid 4 × 4, Avenue 4 × 4, Grid 5 × 5, and Cologne8, we observed a significantly slower convergence rate for CoS with GNN, taking much longer to reach a plateau compared to our algorithm. For the Nanshan map, which features an irregular topology with 28 intersections, the slowdown was less pronounced. We speculate that in such a complex scenario, GNNs might be better at capturing inherent dynamical information, thus resulting in a decent convergence rate and performance. However, for this setting, training our CoS on a single seed (300k timestamps) took just 13.1 hours, whereas the GNN variant took a staggering 40.8 hours. In terms of GPU consumption for a single process, the MLP version of CoS peaked at 1.5G, while the GNN version utilized nearly 12G. This clearly demonstrates that while achieving competitive performance, CoS with MLPs significantly save on computational resources.

The above is an evaluation of the training curve concerning the average episode reward. Subsequently, the training curves for fine-grained evaluations in each scenario, including the average delay time, average wait time, average queue length, and average pressure, are provided.

Ablation analysis on average delay time. As depicted in Figure A4, which presents the learning curves from the ablation study concerning the average delay time, our algorithm with all its modules demonstrates significant improvements in four out of the five scenarios. The one exception was Nanshan, where the impact of our finely-designed modules appeared to be less substantial.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-17.jpg?height=920&width=1633&top_left_y=305&top_left_x=245)
Figure A3: Learning curves of the ablation study of the various components about the average episode rewards.

We hypothesize that this anomaly may be due to the larger scale of the Nanshan map. The complexity inherent in larger maps might dilute the effects of our specialized modules when it comes to reducing delay times. However, the consistent improvements in the other four scenarios underscore the overall effectiveness of our algorithm and its components, proving their value in optimizing traffic signal control across a majority of scenarios.

Ablation analysis on average wait time. Figure A5 shows the learning curves of the ablation study about the average wait time. In terms of average waiting time, our complete algorithm has shown consistent performance advantages across all maps. This indicates that the full suite of modules in our approach is highly effective in reducing wait times, a critical factor in traffic signal control. The uniform success across all scenarios reinforces the robustness of our method and its potential for broad application in diverse traffic situations.

Ablation analysis on average queue length. As illustrated in Figure A6, which displays the learning curves of the ablation study about the average queue length, our full algorithm showed consistent performance improvements in all scenarios, except for the Avenue 4 × 4. We believe that the complexity and high traffic flow of the Avenue 4 × 4 scenario may have resulted in the less noticeable improvement in queue length by our algorithm.

This suggests that while our method performs excellently across most scenarios, certain situations with high complexity and traffic density may present additional challenges. Despite this, the overall performance advantage in the majority of scenarios reinforces the effectiveness of our approach, demonstrating its capability to manage queue length - an important factor in traffic flow control.

Ablation analysis on average pressure. Figure A7 shows the learning curves of the ablation study about the average pressure. Our complete algorithm performed better in all situations, except for the Avenue 4 × 4 scenario. We conjecture that the high complexity and significant traffic volume of the Avenue × scenario may have led to a less noticeable effect in pressure reduction from our algorithm.

This trend does shed light on a possible limitation of our method, which might yield smaller performance improvements in highly complex scenarios with dense traffic flow. However, this should not be seen as a significant shortcoming. When compared to baseline algorithms, our method still displays substantial advantages. Additionally, our complete algorithm achieved significant and consistent improvements in all other scenarios, attesting to its robustness and general effectiveness in TSC.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-18.jpg?height=917&width=1631&top_left_y=303&top_left_x=247)
Figure A4: Learning curves of the ablation study about the average delay time.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-18.jpg?height=926&width=1629&top_left_y=1349&top_left_x=249)
Figure A5: Learning curves of the ablation study about the average wait time.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-19.jpg?height=935&width=1631&top_left_y=303&top_left_x=247)
Figure A6: Learning curves of the ablation study about the average queue length.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-19.jpg?height=917&width=1631&top_left_y=1366&top_left_x=247)
Figure A7: Learning curves of the ablation study about the average pressure.

## F ADDITIONAL ANALYSIS OF COLLABORATOR NUMBER $k$

In this section, we present violin plots for all scenarios in Figure A8, demonstrating the effect of varying the number of collaborators. Notably, in the Grid 4 × 4 scenario, there is a clear trend of performance enhancement as the number of collaborators increases. This indicates that, in such a straightforward grid environment, the performance improvements brought about by targeted collaboration between collaborators may not be as significant as those from the incorporation of information from across the entire map. In this simple case, the information is either not redundant, or the decision-making is not affected by any redundant information. In the Cologne8 scenario, the performance improvements brought about by increasing the number of collaborators are not apparent. This suggests that, in this extremely simplistic map with sparse traffic and only eight intersections, collaboration between collaborators may not be as crucial. In other maps, a balance similar to what we mentioned earlier is displayed. It signifies the nuanced relationship between the number of collaborators and the resulting performance improvement.

In each map, varying the number of collaborators can influence the performance differently, highlighting the importance of tailoring strategies to specific scenarios. For instance, while Grid 4 × 4 benefits more from a holistic information integration across all intersections, Cologne8 sees limited gains from extensive collaborators due to its simplicity and sparse traffic. The analysis also underscores the fact that the environmental complexity and specific scenario factors heavily influence this relationship. This further highlights the importance of adaptively determining the appropriate number of collaborators, a potential area for future exploration.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-20.jpg?height=937&width=1631&top_left_y=920&top_left_x=247)
Figure A8: Violin plot of analysis about various number of collaborators.

## G ADDITIONAL VISUALIZATION ANALYSIS OF COLLABORATOR MATRIX

In this section, we present an extended visualization analysis, incorporating heat maps across all scenarios in Figure A9 to provide a more comprehensive understanding of the learning dynamics. This additional material affirms the intriguing pattern that we have already discussed: intersections are not only learning to concentrate on their own states, but they also develop an awareness of their peers. This reveals a collaborative learning process among intersections.

Each intersection manages to strike a balance between self-attention and peer attention, learning to recognize when collaboration could bring about performance improvements. In this way, we see that our algorithm has fostered a learned mutual collaboration among intersections. These observations offer a broader validation of the effectiveness of our approach in developing a collaborative environment among intersections, which ultimately leads to performance enhancement across different scenarios.

## H ADDITIONAL VISUALIZATION ANALYSIS OF DUAL-FEATURE

In this section, we offer 2D and 3D TSNE visualization results for each scenario, shown in Figure A10 and A11, respectively. These results consistently demonstrate a distinctive clustering characteristic. While the embeddings for each intersection may differ due to varying traffic

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-21.jpg?height=1296&width=1564&top_left_y=299&top_left_x=279)
Figure A9: Additional visualization of team matrix. The deeper the color, the stronger the correlation.

conditions and intricacies inherent to the location, the clustering pattern indicates that the model successfully interprets and distills these unique characteristics into its decision-making process. This ability to learn and adapt to the unique features of each intersection is a key strength of our approach and provides a significant contribution to performance improvement.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-22.jpg?height=711&width=1207&top_left_y=303&top_left_x=460)
Figure A10: 2-D TSNE Visualization of Dual-feature. Each color represents a specific intersection.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-22.jpg?height=855&width=1190&top_left_y=1143&top_left_x=477)
Figure A11: 3-D TSNE Visualization of Dual-feature. Each color represents a specific intersection.

## I ADDITIONAL VISUALIZATION ANALYSIS OF COLLABORATOR ASSIGNMENT

In this section, we provide additional results for the visualization of the collaborator assignment. Specifically, we conducted tests on the Cologne8 and Avenue 4×4 scenarios, with collaborator counts of 1, 2, 3, 4, and 5. We refrained from testing scenarios with a larger number of intersections and collaborators due to the diversity of bar colors, which could complicate observation and prevent meaningful conclusions.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-23.jpg?height=922&width=1631&top_left_y=513&top_left_x=245)
Figure A12: Visualization of the collaborator assignment on Cologne8.

In Figure A12, we present the evolution of the collaborator assignment on the Cologne8 dataset.

- We have previously analyzed scenarios when the collaborator number K equals 1 and 3 in the main manuscript.
- For K=2, we observe an intriguing mutual selection trend among agents 2 and 3, as well as agents 4 and 5. Through the reconstruction of the original traffic flow, we identified traffic correlations between these agent pairs, further validating the efficacy of our adaptive method in selecting the most suitable collaborators.
- When K is increased to 4, agent 4 primarily chooses agents 4, 2, 1, and 5 as collaborators, agent 2 predominantly selects agents 2, 3, 1, and 6, while agent 1 mainly selects agents 1, 2, 4, and 0. This collaborative behavior suggests that our approach can manage more complex scenarios where multiple agents are involved.
- Upon further increasing K to 5, we observe an emergence of cross-collaboration within the virtual subareas, which solidifies our earlier observations that our algorithm can effectively handle cross-topology collaborator selection.

This cross-collaboration phenomenon also demonstrates the flexibility of our method in creating dynamic, adaptive collaborations, even in complex environments with multiple agents. In summary, these results strongly indicate that our learning-based strategy can adaptively select the optimal collaborators based on the intrinsic dynamics and the evolving nature of the traffic flow. This adaptive approach to collaborator selection provides a more responsive and effective mechanism to manage the complexities of real-world traffic scenarios.

Subsequently, in Figure A13, we present an examination of collaborator assignment on the Avenue 4 × 4 dataset to further substantiate the effectiveness of our approach.

- At $\mathrm{K}=1$, the vast majority of agents are capable of selecting themselves as collaborators. Interestingly, agent 0 consistently chooses agent 11 as its collaborator. Through the reconstruction of the original traffic network, we observed that agents 0 and 11 are situated adjacent to each other on the network, with highly correlated traffic flow. This finding indirectly confirms our method's ability to learn inherent traffic patterns. Other instances of mutual selection are occasionally observed, for example, between agents 4 and 5.
- When K is incremented to 2, agent 0 continues to select agent 11 and adds itself to the list of collaborators. A mutual selection trend is also observed among agent pairs 5 and 10, 1 and 11, as well as 4 and 13.
- For $\mathrm{K}=3$, agent 0 includes a new collaborator, agent 3, in addition to itself and agent 11. Correspondingly, agent 3 tends to choose agents 3, 0, and 11 as its collaborators. Other agents also display mutual selection within their collaborative subareas.

![](https://cdn.mathpix.com/cropped/f1cd3214-6bb6-4027-b916-5754fe9dd11d-24.jpg?height=924&width=1629&top_left_y=305&top_left_x=249)
Figure A13: Visualization of the collaborator assignment on Avenue $\mathbf{4} \times \mathbf{4}$.

- As K expands to 4, agent 0 adds another new collaborator, agent 6, to its previous collaborators (0, 11, 3). This pattern of incrementally adding new collaborators as the number of options increases demonstrates our algorithm's capacity to recognize the intrinsic traffic dynamics and interrelation among multiple intersections.
- With $\mathrm{K}=5$, upon careful analysis, the aforementioned phenomena and supporting conclusions continue to hold.

In conclusion, these results convincingly demonstrate that our approach is effective in selecting collaborators adaptively in different scenarios. Not only does it capture the intrinsic dynamics of the traffic but also discerns the inherent relations between multiple intersections, thus establishing the value of our method in dealing with complex traffic scenarios.


[^0]:    * The corresponding author.

[^1]:    Permission to make digital or hard copies of part or all of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for third-party components of this work must be honored. For all other uses, contact the owner/author(s).
    KDD '24, August 25-29, 2024, Barcelona, Spain
    © 2024 Copyright held by the owner/author(s).
    ACM ISBN 979-8-4007-0490-1/24/08
    https://doi.org/10.1145/3637528.3671998

[^2]:    ${ }^{1}$ https://www.eclipse.org/sumo/

[^3]:    ${ }^{1}$ Refer to the implementation: https://github.com/Chacha-Chen/MPLight

