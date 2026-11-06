# A Fully Data-Driven Approach for Realistic Traffic Signal Control Using Offline Reinforcement Learning 

Jianxiong Li ${ }^{1,2 *}$, Shichao Lin ${ }^{3 *}$, Tianyu Shi ${ }^{4}$, Chujie Tian ${ }^{5}$, Yu Mei ${ }^{5}$, Jian Song ${ }^{5}$, Xianyuan Zhan ${ }^{1,6 \boxtimes}$, Ruimin $\mathbf{L i}^{3 \boxtimes}$,<br>${ }^{1}$ Institute for AI Industry Research (AIR), Tsinghua University, Beijing, China<br>${ }^{2}$ School of Vehicle and Mobility, Tsinghua University, Beijing, China<br>${ }^{3}$ Department of Civil Engineering, Tsinghua University, Beijing, China<br>${ }^{4}$ Department of Civil and Mineral Engineering, University of Toronto, Toronto, Canada<br>${ }^{5}$ Baidu Inc., Beijing China<br>${ }^{6}$ Shanghai Artificial Intelligence Laboratory, Shanghai, China<br>\{li-jx21, linsc19\}@mails.tsinghua.edu.cn, zhanxianyuan@air.tsinghua.edu.cn, lrmin@tsinghua.edu.cn


#### Abstract

The optimization of traffic signal control (TSC) is critical for an efficient transportation system. In recent years, reinforcement learning (RL) techniques have emerged as a popular approach for TSC and show promising results for highly adaptive control. However, existing RL-based methods suffer from notably poor real-world applicability and hardly have any successful deployments. The reasons for such failures are mostly due to the reliance on over-idealized traffic simulators for policy optimization, as well as using unrealistic fine-grained state observations and reward signals that are not directly obtainable from real-world sensors. In this paper, we propose a fully Data-Driven and simulator-free framework for realistic Traffic Signal Control (D2TSC). Specifically, we combine well-established traffic flow theory with machine learning to construct a reward inference model to infer the reward signals from coarse-grained traffic data. With the inferred rewards, we further propose a sample-efficient offline RL method to enable direct signal control policy learning from historical offline datasets of real-world intersections. To evaluate our approach, we collect historical traffic data from a real-world intersection, and develop a highly customized simulation environment that strictly follows real data characteristics. We demonstrate through extensive experiments that our approach achieves superior performance over conventional and offline RL baselines, and also enjoys much better realworld applicability.


## Introduction

Traffic signal control (TSC) is an important and challenging real-world problem, which is central to urban congestion alleviation and improving traffic system efficiency. Over the years, the traffic signal control problem has attracted considerable attention from research communities. Although widely used in practice, conventional transportation engineering methods for TSC (Webster 1958; Hunt et al. 1982; Lowrie 1990; Gartner et al. 1991; Cools, Gershenson, and D'Hooghe 2013; Yan et al. 2019; Lu et al. 2023) heavily rely on domain knowledge (such as pre-defined rules) and field

[^0]calibration, which are not flexible enough to handle highly dynamic traffic conditions and can be costly for large-scale implementation. On the other hand, the recently emerged reinforcement learning (RL) based TSC methods enable direct policy learning from environment interactions without making strong assumptions about the traffic, thus holding great promise for achieving general-purpose and fully adaptive traffic signal control (Wei et al. 2018; Zheng et al. 2019b; Zang et al. 2020; Wei et al. 2021). However, while RL-based methods have achieved impressive performance in traffic simulation environments, there have been few successful attempts to deploy them in the real world.

The poor real-world applicability of existing RL-based TSC methods primarily stems from two notable issues. First, real-world intersections are complicated open systems with many influencing factors, such as heterogeneous driving and pedestrian behaviors, making realistic simulation difficult. Most RL-based TSC methods are built upon conventional online RL framework, which heavily relies on extensive interactions in idealized traffic simulations, and suffers from severe sim-to-real transfer issues (Zhang and Deng 2023). Second, the data collected from real-world intersections are typically coarse-grained, providing much less information as compared to the full-state observation obtainable from traffic simulators. For example, many existing RL-based models leverage highly informative state features from simulators for signal control, such as the position of vehicles (Van der Pol and Oliehoek 2016; Wei et al. 2018; Liang et al. 2019; Mo et al. 2022) and queue lengths (Li, Lv, and Wang 2016; Zheng et al. 2019b; Zhang et al. 2019; Yoon et al. 2021), however, such information is typically not directly obtainable from the widely used detectors for real-world traffic control systems (Hunt et al. 1982; Sims and Dobinson 1980).

The above issues necessitate the need for developing a completely data-driven TSC framework to bypass the limitations of traffic simulators and improve deployment feasibility. The recently emerged offline RL (Fujimoto, Meger, and Precup 2019; Levine et al. 2020) provides an attractive paradigm for RL-based TSC policy learning using historical data from real-world intersections. However, adopting an offline RL solution for TSC also faces two major chal-
lenges. First, the fine-grained reward signal is hard to obtain from real signalized intersections. Important evaluation metrics such as queue lengths and delays, although easily obtainable in simulation, are not monitored nor collected in real-world signal control data, providing no reward information for data-driven optimization. Second, the amount of data we can obtain from real signalized intersections may be very limited. For instance, if we sample in 5-minute intervals, a whole month's historical traffic data of an intersection will only correspond to about 8,600 state-action samples, much smaller in dataset size as compared to typical offline RL benchmark tasks (Fu et al. 2020).

To tackle the above challenges, we develop a fully DataDriven framework for real-world Traffic Signal Control (D2TSC). Our framework combines the merits of both wellestablished traffic flow theories and a state-of-the-art offline RL algorithm to achieve sample-efficient and deploymentfriendly TSC policy learning. Specifically, we first develop a data-driven reward inference model based on shockwave theory (Lighthill and Whitham 1955; Richards 1956; Daganzo 1997; Jin 2015) and Gaussian process interpolation process using realistic coarse-grained intersection data. With the learned reward, we develop an in-sample learning offline RL method with customized state and action encoding design according to real-world TSC data characteristics, as well as data augmentation for sample-efficient policy learning.

To evaluate our framework, we collect real-world data from a signalized intersection in China and build a highly customized simulation environment with state observations strictly following the real-world detection (e.g., 5-minute traffic flow and spatial vehicle count of each lane in the 150m range every 5 seconds monitored by license-plate recognition cameras). We generate 3 months of data based on the actual traffic flows and timing plans and train all models based on these limited data. Numerical experiments show that our framework outperforms all other baselines and exhibits very good deployability, given its sample efficiency, compatibility with coarse-grained TSC data, and capability to infer reward signals directly from the data.

## Related Work

## Traffic Signal Control Using RL

RL methods allow direct learning of an optimized policy through interactions with the unknown environment. This nice property has long attracted researchers to apply RL to solve traffic signal control problems. Early works (Wiering et al. 2004; Cai, Wong, and Heydecker 2009; Abdulhai, Pringle, and Karakoulas 2003) use the tabular Q-learning method to solve highly simplified problems, with states required to be discrete and low-dimensional. With the development of deep RL, many recent works leverage highly expressive deep neural networks to model more complex and information-rich state inputs to improve TSC performance (Wei et al. 2018; Zheng et al. 2019a,b; Rodrigues and Azevedo 2019; Oroojlooy et al. 2020; Wei et al. 2021; Shabestary and Abdulhai 2022). Other advanced modeling tools have also been adopted to improve the signal control scalability and robustness. For example, multi-agent RL and graph neural networks have been adopted to scale the TSC control from a single intersection to multiple intersections in a road network (Wei et al. 2019; Iqbal and Sha 2019; Chu et al. 2019; Chen et al. 2020; Devailly, Larocque, and Charlin 2021); meta-learning has also been explored for RLbased TSC (Zang et al. 2020), to help the learned model adapt quickly and stably in new traffic scenarios.

Although the aforementioned methods achieve impressive performance in simulation environments, they are still far from being able to deploy in real-world scenarios. Their poor practical feasibility mainly stemmed from the over-reliance on the traffic simulation environments, as analyzed in our Introduction section. Recently, there have been some attempts (Kunjir and Chawla 2022; Zhang and Deng 2023) to adopt offline RL methods to solve the TSC problem, which allows policy learning from pre-collected offline datasets. However, these studies still use unrealistic fine-grained state inputs and ground-truth reward information that are only obtainable from simulation environments for modeling, completely deviating from their original intention of offline learning. In this study, we address the drawbacks of the previous works by proposing a novel offline RL framework for traffic signal control, which enables completely simulatorfree and deployment-friendly policy learning using realistic TSC data.

## Offline Reinforcement Learning

Reinforcement learning provides a promising way to solve TSC problems. However, existing studies primarily adopt online $R L$ methods, in which the control policy is learned via interacting with the environment following a trial-and-error paradigm. However, the requirement of online interactions in online RL inhibits the successful applications of RL methods in many complex real-world tasks, as interaction with the real system during policy learning can be costly, unsafe, or ethically problematic, and high-fidelity simulators are also hard to build (Levine et al. 2020; Kiran et al. 2021; Zhan et al. 2022). On the contrary, the recently emerged offline $R L$ methods smartly tackle the challenges of online RL via optimizing policies using only pre-collected offline datasets without further online interactions (Fujimoto, Meger, and Precup 2019; Wu, Tucker, and Nachum 2019; Kumar et al. 2020). Therefore, offline RL holds great promise to utilize existing historical operational data recorded in existing TSC control systems to facilitate signal control optimization.

However, the absence of online interactions also poses new technical difficulties for offline policy learning. Concretely, directly applying online RL methods in the offline setting faces significant training instability when performing model evaluation on samples outside the dataset distribution (also referred to as out-of-distribution (OOD)), where estimation errors can quickly build up and cause the issue of distributional shift and severe value overestimation (Fujimoto, Meger, and Precup 2019; Kumar et al. 2020). One straightforward approach to address these problems is through policy constraints, which incorporates a constraint into the policy learning to prevent excessive deviation of the optimized policy from the behavior policy (the policy present in the
offline dataset) (Fujimoto, Meger, and Precup 2019; Wu, Tucker, and Nachum 2019; Li et al. 2023b). There are also some value regularization methods that penalize the value function to assign low values at OOD regions to mitigate overestimation errors (Kumar et al. 2020; Bai et al. 2021; An et al. 2021; Niu et al. 2022). Although effective, these methods still need to evaluate the value function on policyinduced, possibly OOD actions, which can induce potential instability. Recently, in-sample learning has emerged as a promising alternative for training offline RL without the need to query values on OOD samples (Xu et al. 2023; Kostrikov, Nair, and Levine 2021; Xu et al. 2022; Garg et al. 2023), thereby effectively addressing the issues of overestimation errors in OOD regions. In our study, we also adopt the in-sample learning offline RL framework, with customized state-action encoding designs and a sampleefficient data augmentation scheme tailored to realistic TSC optimization problems.

## Preliminary

## Markov Decision Process

The RL problem is typically formulated as a Markov Decision Process (MDP), modeled by a tuple $\langle\mathcal{S}, \mathcal{A}, r, \gamma, \mathcal{P}, \rho\rangle$. $\mathcal{S}$ and $\mathcal{A}$ denote the state and action space. $r: \mathcal{S} \times \mathcal{A} \rightarrow \mathbb{R}$ is the reward function. $\gamma \in(0,1)$ denotes the discount factor. $\mathcal{P}: \mathcal{S} \times \mathcal{A} \rightarrow \mathcal{S}$ represents the transition dynamic and $\rho$ is the initial state distribution. The goal of RL is to find an optimal policy $\pi^{*}: \mathcal{S} \rightarrow \mathcal{A}$ that can maximize the expected discounted cumulative rewards:

$$
\max _{\pi} \mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t} r\left(s_{t}, a_{t}\right) \mid s_{0} \sim \rho, a_{t} \sim \pi, s_{t+1} \sim \mathcal{P}\right] .
$$

The expected discounted cumulative reward presented in Eq. (1) is typically expressed as a state-value function $V^{\pi}(s):=\mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t} r\left(s_{t}, a_{t}\right) \mid s_{0}=s, a_{t} \sim \pi, s_{t+1} \sim \mathcal{P}\right]$ or an action-value function $Q^{\pi}(s, a) \quad:=$ $\mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t} r\left(s_{t}, a_{t}\right) \mid s_{0}=s, a_{0}=0, a_{t+1} \sim \pi, s_{t+1} \sim \mathcal{P}\right]$. In practice, modern deep RL methods typically approximate the action-value function $Q^{\pi}(s, a)$ using deep neural networks by minimizing the squared Bellman error (Lillicrap et al. 2016; Mnih et al. 2016; Fujimoto, Hoof, and Meger 2018; Haarnoja et al. 2018):

$$
\begin{gathered}
Q^{\pi}=\arg \min _{Q} \mathbb{E}_{\left(s, a, r, s^{\prime}\right) \sim \mathcal{D}}[(r(s, a) \\
\left.\left.+\gamma \mathbb{E}_{a^{\prime} \sim \pi\left(\cdot \mid s^{\prime}\right)} Q\left(s^{\prime}, a^{\prime}\right)-Q(s, a)\right)^{2}\right],
\end{gathered}
$$

where, $\mathcal{D}$ is a data buffer (also known as replay buffer) that contains historical transitions $\mathcal{D}:=\left\{\left(s, a, s^{\prime}, r\right)_{i}\right\}$ gradually filled during online interactions, or a fixed offline dataset in the offline RL setting. With the estimated value function, most RL methods learn an optimized policy $\pi(a \mid s)$ by maximizing the value function as:

$$
\max _{\pi} \mathbb{E}_{s \sim \mathcal{D}, a \sim \pi(\cdot \mid s)}\left[Q^{\pi}(s, a)\right] .
$$

By repeatedly alternating between Eq. (2-3), the reward maximization objective stated in Eq. (1) can be approximately solved (Lillicrap et al. 2016; Fujimoto, Hoof, and Meger 2018; Haarnoja et al. 2018; Mnih et al. 2016).

## Offline Reinforcement Learning

Under the offline RL setting, the dataset $\mathcal{D}$ introduced above is fixed and is pre-collected by some unknown behavior policies $\mu(a \mid s)$ without the possibility of further interacting with the environment. In this case, directly adopting online RL methods in Eq. (2-3) will lead to severe instability caused by distributional shift (Fujimoto, Meger, and Precup 2019) and approximation error accumulations (Kumar et al. 2020). Specifically, maximizing the action value in Eq. (3) may cause the learned policy to deviate from the offline data distribution to some OOD regions. This will introduce approximation errors when learning the action-value function in Eq. (2). Such errors will quickly build up and cause severe value overestimation if no regularization is used to stabilize the training, leading to training instability and policy learning failures (Fujimoto, Meger, and Precup 2019; Kumar et al. 2020; Wu, Tucker, and Nachum 2019; Xu et al. 2021).

To combat these challenges, the most straightforward way is to regularize the optimized policy to stay close to the data distribution (Fujimoto, Meger, and Precup 2019; Kumar et al. 2020; Xu et al. 2023; Wu, Tucker, and Nachum 2019). By doing so, the maximization over the value function in Eq. (3) is performed within the offline data distribution, thus avoiding value overestimation at OOD regions. A neat choice to achieve this is to augment the standard RL objective in Eq. (1) with a behavior regularization term and solves a behavior regularized MDP (Xu et al. 2023):

$$
\max _{\pi} \mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t}\left(r\left(s_{t}, a_{t}\right)-\alpha f\left(\frac{\pi\left(a_{t} \mid s_{t}\right)}{\mu\left(a_{t} \mid s_{t}\right)}\right)\right)\right],
$$

where $f(\cdot)$ can be any $f$-function from $f$-divergences. This objective aims to maximize the cumulative return while minimizing the deviation of the optimized policy $\pi$ to the behavior policy $\mu$ by minimizing the $f$-divergence regularization term $f(\pi / \mu)$, thereby ensuring the learned policy stays close to the data distribution and avoids the distributional shift issue. Akin to the treatment in max-entropy RL (Haarnoja et al. 2017, 2018), the most direct approach to solving the behavior regularized MDP is to augment a behavior regularization term $f(\pi / \mu)$ upon the original objectives in Eq. (2) and Eq. (3):

$$
\begin{aligned}
& \min _{Q} \mathbb{E}_{\left(s, a, s^{\prime}\right) \sim \mathcal{D}}\left[\left(r(s, a)+\gamma \mathbb{E}_{a^{\prime} \sim \pi\left(\cdot \mid s^{\prime}\right)}\left[Q\left(s^{\prime}, a^{\prime}\right)\right.\right.\right. \\
&\left.\left.\left.-\alpha f\left(\frac{\pi\left(a^{\prime} \mid s^{\prime}\right)}{\mu\left(a^{\prime} \mid s^{\prime}\right)}\right)\right]-Q(s, a)\right)^{2}\right],
\end{aligned}
$$

$$
\max _{\pi} \mathbb{E}_{s \sim \mathcal{D}, a \sim \pi}\left[Q(s, a)-\alpha f\left(\frac{\pi(a \mid s)}{\mu(a \mid s)}\right)\right] .
$$

Intuitively, the augmented action-value learning step in Eq. (5) penalizes the action-value $Q(s, a)$ at the regions that undergo large distributional shift measured by the $f$ divergence. Meanwhile, the augmented policy learning step
in Eq. (6) seeks to maximize the value function and force the policy to stay close to the behavior policy using the behavior regularizer. More importantly, (Xu et al. 2023) recently demonstrates that the objectives in Eq. (5-6) can equivalently transfer to a broad class of SOTA in-sample learning offline RL methods (Xu et al. 2023; Kostrikov, Nair, and Levine 2021; Garg et al. 2023), which enjoy great training stability and SOTA performances. In this paper, we also resort to the in-sample version of Eq. (5-6) for its superior performances (Section ).

## Traffic Signal Control Using Real-World Data

Before introducing our framework, we first provide the terminologies and notations in TSC optimization:

- Traffic movement: A traffic movement is defined as traffic moving across the intersection towards a certain direction, such as left-turn, straight, and right-turn.
- Signal phase and phase order: a signal phase $p$ is a continuous period during which the traffic signal for a specific traffic movement displays the same condition (red or green). For example, the activation of the "North-South Straight" phase illuminates green signals for the southbound and northbound straight lanes, while other entrance lanes show red signals. We denote $\mathcal{P}$ as the set of all phases at an intersection. This paper focuses on the main signal phases, ignoring the transition phases like yellow and all-red. A phase order (a.k.a. phase structure) refers to a sequence consisting of specific signal phases that are activated sequentially and cyclically.
- Signal timing plan: signal timing plan is a collection of parameters and logic to allocate the right-of-way at a signalized intersection. It specifies the signal cycle length $T_{c}$ and the green $T_{g}^{p}$ and red times $T_{r}^{p}$ of each phase $p \in \mathcal{P}$.

In modern signalized intersections, traffic condition data are usually collected by video cameras mounted on top of traffic light arms. As shown in Figure 1(a), the camera monitors a limited range (typically about 150m) behind the stopline of each entrance lane. It records the spatial vehicle count $\mathrm{x}^{n}$ within the coverage area and counts the total flow $\mathbf{x}^{f}$ at some fixed time intervals (in our real-world data, $\mathbf{x}^{n}$ and $\mathbf{x}^{f}$ are recorded in 5-minute intervals). Additionally, signal timing plan $\mathbf{x}^{c}$ of each signal cycle is also obtained from the signal controller. As can be noted, the real-world obtainable traffic detection data are very coarse-grained. Informative states (e.g., fine-grained queue lengths at each lane) and important performance measures (e.g., intersection delay) for signal control optimization are not directly available, despite that such information is easily accessible in traffic simulators.

## Methodology

To develop a deployable RL-based solution for real-world traffic signal control, one needs to address two core technical challenges: 1) optimizing a TSC policy without directly available reward information; and 2) learning with coarsegrained and potentially limited offline data. In this paper, we develop the D2TSC framework to tackle the above challenges, which is illustrated in Figure 1. D2TSC leverages real-world intersection data for TSC and consists of two key modules: 1) a reward inference model that extracts queue lengths and delay-based rewards from the coarse-grained TSC data by combining traffic flow theory and machine learning; and 2) a sample-efficient offline RL method that enables stable policy learning from coarse-grained and limited real-world data.

## State and action designs

1) States: We sample both the traffic flows $\mathbf{x}_{t}^{f}=$ $\left[x_{t, 1}^{f}, \cdots, x_{t, L}^{f}\right] \in \mathbb{R}^{1 \times L}$ and spatial vehicle counts $\mathbf{x}_{t}^{n}=$ $\left[x_{t, 1}^{n}, \cdots, x_{t, L}^{n}\right] \in \mathbb{R}^{1 \times L}$ for each lane in 5-min intervals as a part of the states in our RL problem, where $L$ is the set of all lanes in the intersection. While these features provide coarse-grained information, they are considerably easier to obtain from real-world traffic sensors as compared to information-rich state observations that are only obtainable from traffic simulators. Overall, the raw state features include:

$$
s_{t}=\left[\mathbf{x}_{t}^{f}, \mathbf{x}_{t}^{n}\right] \in \mathbb{R}^{1 \times 2 L} .
$$

2) Actions: For general $|\mathcal{P}|$-phase intersections, we record the cycle length $T_{c} \in \mathbb{R}$, and the green time ratio for each phase of the timing plan $T_{\mathrm{g}}=\left[T_{g}^{1}, T_{g}^{2}, \ldots, T_{g}^{|\mathcal{P}|-1}, 1-\right.$ $\left.\sum_{p=1}^{|\mathcal{P}|-1} T_{g}^{p}\right] \in \mathbb{R}^{1 \times|\mathcal{P}|}$, where $T_{g}^{p}$ denotes the green time ratio of the $p$-th phase of the timing plan. Therefore, the green time ratios should sum to 1 and be positive. Overall, we can uniquely define a signal timing plan given a specific cycle length $T_{c}$ and the green time ratio for each phase $T_{\mathrm{g}}$, and the action features at step $t$ include:

$$
a_{t}=\left[T_{c}, T_{\mathbf{g}}\right] \in \mathbb{R}^{1 \times(1+|\mathcal{P}|)}
$$

## Reward Inference

A key difficulty of using data-driven RL for realistic traffic signal control lies in the absence of ground truth reward information. Performance evaluation metrics that are crucial for TSC, such as reduction in queue lengths and intersection delays, are not directly available from real-world observational data. To address the problem, we propose a novel reward inference model by combining domain knowledge and machine learning. As illustrated in Figure 1(b), we first model the queuing process based on the shockwave theory (Lighthill and Whitham 1955; Richards 1956) from transportation engineering and derive a parameterized form of theoretical spatial vehicle count. The associated traffic flow parameters can be estimated by fitting a Gaussian process interpolation model to data. With the estimated parameters, we can further infer the actual queue lengths and delays by analyzing the shockwave boundaries.

Queuing process modeling The lane queuing process in a signal cycle is illustrated in Figure 2. Assuming a constant vehicle arrival rate, the cumulative vehicle arrival $A_{t}$ during the cycle can be characterized by the arrival flow rate $v_{n}$ and the initial spatial vehicle count $\xi_{0}$. The cumulative vehicle departure $D_{t}$ describes the total number of vehicles leaving the lane. As depicted in Figure 2(b), during the red time, no

![](https://cdn.mathpix.com/cropped/ce3520a9-ed4b-4dfd-949e-e25bea0137eb-05.jpg?height=765&width=1676&top_left_y=181&top_left_x=219)
Figure 1: The proposed D2TSC framework: a fully data-driven approach for realistic traffic signal control using offline RL.

vehicles leave the lane, whereas during the green time, the process of vehicle departure can be divided into two stages (Zhan, Li, and Ukkusuri 2020). In the first stage, the queued vehicles are released, constituting the saturated flow with a flow rate of $v_{s}>v_{n}$. This stage occurs from the beginning of green time until all queued vehicles are fully dissipated $\left(T_{r}<t \leq T_{r}+\tau\right)$. Once all queued vehicles have left $\left(T_{r}+\tau<t \leq T_{c}\right)$, the departure rate becomes the same as the arrival rate $v_{n}$. Thus, the arrival and departure processes are expressed as:

$$
\begin{aligned}
& A_{t}=\xi_{0}+v_{n} t \quad 0 \leq t \leq T_{c} \\
& D_{t}= \begin{cases}0 & 0 \leq t \leq T_{r} \\
v_{s}\left(t-T_{r}\right) & T_{r}<t \leq T_{r}+\tau \\
v_{s} \tau+v_{n}\left(t-T_{r}-\tau\right) & T_{r}+\tau<t \leq T_{c} \\
x^{f} & t=T_{c}\end{cases}
\end{aligned}
$$

Ideally, due to flow conservation, the number of vehicles in a lane at time step $t$ is equal to the difference between the cumulative arrival and departure curves (i.e., $A_{t}-D_{t}$ ). However, in real spatial vehicle count data $x_{t}^{n}$, we can only observe vehicles located in the detection range with length $L_{d r}$. To account for this restriction, we model the theoretical spatial vehicle count $\xi_{t}:=\tilde{A}_{t}^{\mathrm{d}}-D_{t}$ by introducing the concept of detected cumulative arrival $\tilde{A}_{t}^{\mathrm{d}}$, which refers to the cumulative number of vehicles that have entered the detection range.

Obviously, as illustrated in Figure 2(b), we have

$$
\tilde{A}_{t}^{\mathrm{d}} \leq A_{t}
$$

as the observed cumulative arrival at each lane does not exceed the actual value. Also, according to the Newell's kinetic theory (Newell 1993), the detected cumulative arrival $\tilde{A}_{t}^{\mathrm{d}}$ and the cumulative departure $D_{t}$ within a detected lane section of a given length have the following relationship:

$$
\tilde{A}_{t}^{\mathrm{d}} \leq D_{t-t^{S}}+L_{d r} k_{j}
$$

where $t^{S}$ is the shockwave propagation time required for traversing the detection range with a length of $L_{d r}$, i.e., $t^{S}=L_{d r} / w_{2} . k_{j}$ is the jam density. They are hyperparameters that reflect the inherent traffic flow characteristics of the laneand can be derived from the fundamental diagram (FD), which will be detailed in Section .

Due to the limited detection range, it is common for the lane queue length to exceed the detection range during the red time, resulting in a "local spillback". In the event of a local spillback, newly arriving vehicles cannot enter the detected range until the queue tail begins to dissipate. Consequently, Eq. (12) specifies that the detected cumulative arrival at any time $t$ should be constrained by its cumulative departure condition of a shockwave propagation time $t^{S}$ earlier. Combining Eqs. (11) and (12), the detected cumulative arrival $\tilde{A}_{t}^{\mathrm{d}}$ of each lane can be approximated as

$$
\tilde{A}_{t}^{\mathrm{d}} \approx \min \left\{A_{t}, D_{t-t^{S}}+L_{d r} k_{j}\right\}
$$

By substituting Eqs. (9) and (10) into Eq. (13), we have

$$
\begin{aligned}
\xi_{t} & :=\tilde{A}_{t}^{\mathrm{d}}-D_{t} \\
& \approx \min \left\{A_{t}-D_{t}, D_{t-t^{S}}-D_{t}+L_{d r} k_{j}\right\} \\
& =\min \left\{\xi_{t}^{(1)}, \xi_{t}^{(2)}+L_{d r} k_{j}\right\}
\end{aligned}
$$

where

$$
\xi_{t}^{(1)}=\xi_{0}+\left\{\begin{array}{lr}
v_{n} t, & 0 \leq t \leq T_{r} \\
-v_{s} T_{r}+\left(v_{n}-v_{s}\right) t, & T_{r}<t \leq T_{r}+\tau \\
v_{n} T_{c}-x^{f}, & T_{r}+\tau<t \leq T_{c}
\end{array}\right.
$$

![](https://cdn.mathpix.com/cropped/ce3520a9-ed4b-4dfd-949e-e25bea0137eb-06.jpg?height=432&width=1777&top_left_y=174&top_left_x=176)
Figure 2: Illustration of queuing process on a lane. (a) Arriving vehicles queue in front of the stopline, forming two shockwaves that propagate backward with speeds $w_{1}$ and $w_{2}$. Given an initial queue length $q_{0}$, the maximum queue length $q_{\text {max }}$ is formed where the two shockwaves meet. However, in real TSC data, we can only observe the number of vehicles within the detection range, causing the queue possibly be partially observed. (b) Cumulative arrival ( $A_{t}$ ) and departure ( $D_{t}$ ) curves of vehicles within a signal cycle. Assuming arrival and saturated departure flow rates $v_{n}$ and $v_{s}$ remain constant within a signal cycle, based on flow conservation and the impact of shockwaves, the detected cumulative arrival curve $\tilde{A}_{t}^{\mathrm{d}}$ lower-bounds the actual cumulative arrival curve. This can be used to construct a theoretical spatial vehicle count curve $\xi_{t}(\theta)$ based on a set of traffic flow parameters (i.e., $\left(v_{n}, v_{s}, \xi_{0}\right)$ ) and the signal timing information $\left(T_{c}, T_{g}, T_{r}\right)$. (c) A Gaussian process interpolation model can be constructed to learn $\theta$ by fitting $\xi_{t}(\theta)$ to the empirically observed spatial vehicle counts $x_{t}^{n}$ and traffic flows $x_{t}^{f}$.

$$
\xi_{t}^{(2)}=\left\{\begin{array}{lr}
0, & 0 \leq t \leq T_{r} \\
-v_{s}\left(t-T_{r}\right), & T_{r}<t \leq T_{r}+t^{S}, t^{S}<\tau \\
-v_{s} t^{S}, & T_{r}+t^{S}<t \leq T_{r}+\tau, t^{S}<\tau \\
-v_{s}\left(t-T_{r}\right), & T_{r}<t \leq T_{r}+\tau, t^{S} \geq \tau \\
v_{n} T_{c}-v_{s}\left(t^{S}+T_{r}\right)-x^{f}+\left(v_{s}-v_{n}\right) t, & T_{r}+\tau<\leq T_{r}+\tau+t^{S}, t^{S}<T_{g}-\tau \\
-v_{n} t^{S}, & T_{r}+\tau+t^{S}<t \leq T_{c}, t^{S}<T_{g}-\tau \\
-x^{f}+v_{n} T_{c}-v_{n} t, & T_{r}+\tau<t \leq T_{r}+t^{S}, t^{S} \geq T_{g}-\tau \\
-v_{s}\left(t^{S}+T_{r}\right)+v_{n} T_{c}-x^{f}+\left(v_{s}-v_{n}\right) t & T_{r}+t^{S}<t \leq T_{c}, t^{S} \geq T_{g}-\tau
\end{array}\right.
$$

and

$$
\tau=\frac{x^{f}-v_{n} T_{g}}{v_{s}-v_{n}} \in\left[0, T_{g}\right]
$$

Eq. (14) introduces a parameterized model for the lane queuing process in a signal cycle with a partial detection range. This model facilitates the comprehensive representation of the theoretical spatial vehicle count $\xi_{t}$, as a function of a series of traffic flow parameters $\theta=\left\{v_{n}, v_{s}, \xi_{0}\right\}$, i.e., $\xi_{t}=\xi_{t}(\theta)$.

Extension to multi-cycle queuing process In order to derive the parameterized queuing process $\xi_{t}(\theta)$, it is necessary to have access to the cycle-level traffic flow $x^{f}$ of each lane. However, in practice, the lane-based traffic flow is often collected at fixed time intervals (such as 5 minutes), thereby making it challenging to directly acquire traffic flow for every signal cycle. To address the issue, we provide a simplistic estimation approach to extend the queuing process modeling to multi-cycle situations.

To estimate $\xi_{t}(\theta)$ using lane-based traffic flow across multiple signal cycles, we maintain the assumption of constant arrival rate within each signal cycle, additionally, we assume that the arrival rate of each signal cycle is proportional to the maximum observed spatial vehicle count in the cycle. Figure 3 illustrates the general queuing process for multi-cycle situations. Suppose that there are $C$ complete signal cycles during the flow detection interval, and, with a slight abuse of notations, let $x^{f}$ represent the total flow in these cycles. We denote the arrival rate, cycle flow, cycle beginning time, red and green durations, and cycle length of the $c$-th cycle as $v_{n}^{c}, x^{f, c}, t_{r}^{c}, T_{r}^{c}, T_{g}^{c}$, and $T_{c}^{c}$, respectively. Based on the proportionality assumption of cycle arrival rates, we have the following relationship:

$$
\begin{aligned}
\frac{v_{n}^{c}}{\max _{t_{r}^{c} \leq t<t_{r}^{c+1}}\left(x_{t}^{n}\right)} & =\frac{v_{n}^{c^{\prime}}}{\max _{t_{r}^{c^{\prime}} \leq t<t_{r}^{c^{\prime}+1}}\left(x_{t}^{n}\right)} \\
& =\zeta, \quad \forall c, c^{\prime} \in\{1, \cdots, C\}
\end{aligned}
$$

where $\zeta$ is the normalized arrival rate. According to Figure 3, the cycle and total traffic flows should satisfy the following conservation conditions,

$$
\begin{gathered}
x^{f}=\sum_{i=1}^{C} x^{f, c}+x^{n_{r}} \\
x^{f, c}=x_{t_{r}^{c}}^{n}+v_{n}^{c} T_{c}^{c}-x_{t_{r}^{c+1}}^{n}, \quad \forall c \in\{1, \cdots, C\}
\end{gathered}
$$

where $x^{n_{r}}$ is the remaining spatial vehicle count at the end of the flow detection interval. Equations (18)-(20) yield a solution $\left\{x^{f, c}\right\}$. Consequently, the general multi-cycle estimation problem can be simplified into multiple independent single-cycle queuing process problems. One can estimate the parameters $\theta$ for each lane in each signal cycle by fitting it to the empirical spatial vehicle counts $x_{t}^{n}$. To this end, we develop a non-parametric approach to find the most likely theoretical spatial queue count curve using a Gaussian process interpolation model in the next section.

Gaussian process interpolation The Gaussian process interpolation technique is a favorable tool within the realm of Bayesian statistical modeling and machine learning. It establishes a probability distribution over functions, linking output $y$ to input $\mathbf{x}$, wherein the values of $y$ for any set of inputs $\mathbf{x}_{1}, \mathbf{x}_{2}, \cdots, \mathbf{x}_{N}$ jointly conform to a Gaussian distribution. As illustrated in Figure 2(c), we can model the empirical observations $x_{t}^{n}$ as the parameterized theoretical spatial vehicle count curve $\xi_{t}(\theta)$ with Gaussian disturbances, i.e.,

$$
\mathbf{x}_{\mathbf{t}}^{n}(\theta)=\xi_{\mathbf{t}}(\theta)+\eta \varepsilon,
$$

![](https://cdn.mathpix.com/cropped/ce3520a9-ed4b-4dfd-949e-e25bea0137eb-07.jpg?height=410&width=962&top_left_y=199&top_left_x=197)
Figure 3: General queuing process in multiple signal cycles.

where $\varepsilon \sim N(0, \mathbf{I})$ represents a Gaussian distributed disturbance, and $\eta$ is a scale hyperparameter. Then it will lead to a Gaussian process:

$$
G P(\mathbf{t} \mid \theta) \sim N\left(\xi_{\mathbf{t}}(\theta), \operatorname{Ker}(\mathbf{t}, \mathbf{t} \mid \eta)\right)
$$

which is parameterized by the mean process of $\xi_{\mathbf{t}}(\theta)$ and a covariance kernel matrix $\operatorname{Ker}(\mathbf{t}, \mathbf{t} \mid \eta))$, defined as

$$
\operatorname{Ker}(\mathbf{t}, \mathbf{t} \mid \eta)=\left[\begin{array}{ccc}
\phi\left(t_{1}, t_{1} \mid \eta\right) & \ldots & \phi\left(t_{1}, t_{n} \mid \eta\right) \\
\vdots & \ddots & \vdots \\
\phi\left(t_{n}, t_{1} \mid \eta\right) & \ldots & \phi\left(t_{n}, t_{n} \mid \eta\right)
\end{array}\right]
$$

where $\phi(\cdot \mid \eta)$ is the kernel function used to measure the covariance between time stamps of a pair of observed spatial vehicle count $x_{t_{i}}^{n}$ and $x_{t_{j}}^{n}$ in a signal cycle. We adopt the squared exponential function with the regulation term as the kernel function:

$$
\phi\left(t_{i}, t_{j} \mid \eta\right)=h_{0} e^{-\left(\frac{t_{i}-t_{j}}{\lambda}\right)^{2}}+\eta^{2} \delta\left(t_{i}, t_{j}\right)
$$

where $\delta\left(t_{i}, t_{j}\right)=1$ if $t_{i}=t_{j}$ and 0 otherwise, and $h_{0}, \lambda$ are scale hyperparameters. Essentially, $\mathbf{x}_{\mathbf{t}}^{n}(\theta)$ in Eq. (21) can be regarded as the observed spatial vehicle count $\mathbf{x}_{\mathbf{t}}^{n}$ drawn at timestamps t from a multivariate Gaussian distribution parameterized by $\theta$ and $\eta$. Therefore, the traffic parameters $\theta$ of a signal cycle that parameterizes the most likely theoretical spatial vehicle count $\xi_{\mathbf{t}}$ given the observations $x_{\mathbf{t}}^{n}$ can be learned by maximizing the joint probability distribution of $G P(\mathbf{t} \mid \theta)$.

Inferring queuing process parameters $\theta$ requires performing maximum likelihood estimation on Gaussian process $\operatorname{GP}(\mathbf{t} \mid \theta)$. However, the joint probability distribution $\operatorname{GP}(\mathbf{t} \mid \theta)$ is complex given a non-differentiable piece-wise linear function $\xi_{t}(\theta)$ in Eq. (14). To this end, we develop a Metropolis-Hastings (M-H) algorithm that efficiently infers $\theta$ using the using Markov Chain Monte-Carlo (MCMC) technique. M-H algorithm is a widely used sampling method, which is useful in estimating parameters from complex probability distributions (Bishop and Nasrabadi 2006; Berger 2013). The developed M-H algorithm for learning parameters $\theta$ is given in Table 1.

Queue length and delay estimation Once we have estimated the queuing process parameters $\theta=\left\{v_{n}, v_{s}, \xi_{0}\right\}$,

![](https://cdn.mathpix.com/cropped/ce3520a9-ed4b-4dfd-949e-e25bea0137eb-07.jpg?height=400&width=611&top_left_y=183&top_left_x=1226)
Figure 4: Fundamental diagram of traffic flow.

Table 1: M-H algorithm for $\theta$ inference.

Input: Timestamps t, the observed spatial vehicle count $\mathbf{x}^{n}$, and the cycle flow $x^{f}$.
Output: Estimated parameters $\theta$
Step 1: Initialize $\theta^{(0)}$
Step 2: Sample $\hat{\theta}$ from a uniform distribution
Step 3: Computing the likelihood of $\hat{\theta}$ and accept it as $\theta^{(k)}$ according to the probability of $\beta=\min \left(p\left(\mathbf{x}^{n} \mid \hat{\theta}\right) / p\left(\mathbf{x}^{n} \mid \theta^{(k-1)}\right), 1\right)$
Step 4: Repeat steps 2-3 for a given number of iterations until $\theta^{(k)}$ is stable
Step 5: Discard the first 75\% of accepted samples as burn-in, and use the mean of remaining values as the result of $\theta$
we can further use them to infer the lane-level queue length and delay in each signal cycle. According to the geometric relationship illustrated in Figure 2(a), the maximum queue length $q_{\text {max }}$ of each lane can be estimated by

$$
q_{\max }=\frac{w_{2}\left(q_{0}+w_{1} T_{r}\right)}{w_{2}-w_{1}}
$$

where $w_{1}, w_{2}$ represent the stopping and starting shockwave speed, respectively, and $q_{0}=\xi_{0} k_{j}$ is the initial queue length at the beginning of the cycle, $k_{j}$ is the jam density of the lane. In the shockwave theory, these parameters can be inferred from the fundamental diagram (FD), which is a common representation of inherent relationship between traffic flow $v$ and density $k$. In this study, we assume that each lane independently satisfies the following flow-density relationship (Daganzo 1997; Jin 2015), as illustrated in Figure 4:

$$
v=G(k)=\min \left\{u k, w\left(k_{j}-k\right)\right\}
$$

The FD hyperparameters include the jam density $k_{j}>0$, the free-flow speed $u>0$, and the shockwave speed $w>0$. According to the shockwave theory, the stopping shockwave speed in Figure 2(a) during the red time can be calculated
from the slope of the secant line AC on the FD curve,

$$
\begin{aligned}
w_{1}=k_{A C} & =\frac{v_{n}}{k_{n}-k_{j}}=\frac{1}{1 / u-k_{j} / v_{n}} \\
& =-\frac{1}{k_{j}\left(1 / v_{n}-1 / v_{s}\right)+t^{S} / L_{d r}}
\end{aligned}
$$

Here, $w_{1}<0$ suggests that the shockwave propagates backward (opposite to the driving direction of vehicles). Similarly, the starting shockwave speed can be obtained by

$$
w_{2}=k_{B C}=-w
$$

With $w_{1}, w_{2}$ and $q_{0}$ being parameterized by the estimated queue length parameters $\theta=\left\{v_{n}, v_{s}, \xi_{0}\right\}$ and static FD hyperparameters $\left\{k_{j}, u, w\right\}$, we can conveniently calculate maximum queue length $q_{\text {max }}$ of each lane in each signal cycle using Eq. (25). The cycle-level total delay $d$ of each lane (total waiting time spent in the queue) can thus be estimated as the area enclosed by the shockwave boundaries as shown in Figure 2(a), mathematically,

$$
d=\frac{1}{2}\left[T_{r} q_{\max }+\frac{q_{0}\left(w_{2} T_{r}+q_{0}\right)}{w_{2}-w_{1}}\right]
$$

Reward function parameterization To be compatible with coarse-grained traffic flow data, we design our RL agent to make decisions in 5-min intervals. Suppose that there are $C_{t}$ complete signal cycles within the $t$-th 5 -min interval, we define the reward as the average vehicle delay within these cycles. In real-world traffic signal control systems, average vehicle delay is commonly used as a direct indicator of the level of service (LoS) of an intersection. We can thus calculate the rewards by weighting the cycle total flow $x_{t, l}^{f, c}$ to the cycle total delay $d_{l, c}$ of lane $l$ of signal cycle $c$, namely,

$$
r_{t}=\frac{\sum_{l=1}^{L} \sum_{c=1}^{C_{t}} d_{l, c} x_{t, l}^{f, c}}{\sum_{l=1}^{L} \sum_{c=1}^{C_{t}} x_{t, l}^{f, c}}
$$

Both $x_{t, l}^{f, c}$ and $d_{l, c}$ in Eq. (30) can be estimated from the coarse-grained information using the proposed techniques in Sections and . Finally, these reward values will be normalized and used for offline RL policy training.

## Signal Control Optimization via Offline RL

With the inferred rewards, we now present the proposed sample-efficient offline RL method used in D2TSC. The coarse-grained and potentially limited real-world TSC data poses a great technical challenge for offline policy learning. To tackle this, we first introduce a phase pooling design to facilitate effective traffic demand information extraction under the time-varied phase orders (Section ). Then, we employ the SOTA in-sample learning offline RL algorithm to achieve stable and high-performing policy learning (Section ). In addition, we propose a data augmentation scheme (Section ) to improve the sample efficiency and the OODgeneralization ability of the learned TSC policy given limited available data.

Phase information modeling For intersections that have $|\mathcal{P}|$ phases with $K$ varied phase orders, it is challenging to accurately grasp the traffic demand for each phase solely from the limited coarse-grained data, as the same lane may belong to different phases in different time periods. This challenge imposes stringent requirements on data quantities and qualities for RL agents to learn good TSC policies. However, in practice, the available offline data are coarsegrained and typically have narrow state-action space coverage, which makes it hard to distill informative features for RL policy learning. Therefore, it is crucial to incorporate some domain knowledge to facilitate RL policy learning.

In this work, we design a phase pooling layer $P P L(\cdot)$ to facilitate the RL agent to better understand the intersectionwide traffic pattern. Specifically, for a specific phase order, we aggregate the traffic information of each phase from the coarse-grained features. In details, all $K$ phase orders could be modeled in a metric $\Phi_{\mathbf{M}} \in \mathbb{R}^{K \times|\mathcal{P}| \times L}$ that contains only binary values, where $\Phi_{\mathbf{M}}(k, p, l)=1$ represents that the $l$-th lane should display green at the $p$-th phase for the $k$-th phase order and $\Phi_{\mathbf{M}}(k, p, l)=0$ denotes red signal. In practice, the intersection will select a phase order $k$ and follow the orders defined in $\Phi_{M}$ to display green or red signals for each lane for a period of time and then switch to another phase order according to some human-defined rules. To model this, we also incorporate a one-hot embedding of the phase order ID $\Phi_{\text {ID }} \in \mathbb{R}^{1 \times K}$ to indicate the specific phase order that the intersection currently undergoes. For instance, $\Phi_{\mathrm{ID}}(k)=1$ means the intersection currently undergoes the $k$-th phase order. In this case, $\Phi_{\text {ID }} \Phi_{\text {M }} \in \mathbb{R}^{|\mathcal{P}| \times L}$ can uniquely determine a phase pattern. Then, $\Phi_{\mathrm{ID}} \Phi_{\mathrm{M}}(p, l)=1$ means that the current intersection has green signal at the $p$-th phase for the $l$-th lane and $\Phi_{\mathrm{ID}} \Phi_{\mathrm{M}}(p, l)=0$ corresponds a red signal. The phase pooling layer is thus defined as:

$$
P P L\left(\mathbf{x}_{t}^{f}, \Phi_{\mathrm{ID}}, \Phi_{\mathrm{M}}\right)=\mathbf{x}_{t}^{f}\left(\Phi_{\mathrm{ID}} \Phi_{\mathrm{M}}\right)^{T} \in \mathbb{R}^{1 \times|\mathcal{P}|},
$$

where the $p$-th item of $\mathbf{x}_{t}^{f}\left(\Phi_{\mathrm{ID}} \Phi_{\mathbf{M}}\right)^{T}$ represents the aggregated flow traffic demand information of the $p$-th phase (sum of the flow information for all the lanes that display green signal at the $p$-th phase). This provides more direct phasebased information to facilitate TSC RL policy learning, as a high traffic demand for a phase often suggests a larger green time ratio should be allocated for this phase. Finally, the augmented state features at step $t$ include:

$$
\hat{s}_{t}=\left[\mathbf{x}_{t}^{f}, \mathbf{x}_{t}^{n}, \Phi_{\mathrm{ID}}, P P L\left(\mathbf{x}_{t}^{f}, \Phi_{\mathrm{ID}}, \Phi_{\mathbf{M}}\right)\right] \in \mathbb{R}^{1 \times(2 L+K+|\mathcal{P}|)}
$$

In-sample offline RL algorithm In this paper, we consider the behavior regularized MDP framework in Eq. (4) for offline TSC policy learning and turn the optimization objectives in Eq. (5-6) to its in-sample learning form for its great training stability and SOTA performances. As formally studied in Xu et al. (2023), the behavior regularized MDP is closely related to a class of state-of-the-art (SOTA) insample learning offline RL methods (Kostrikov, Nair, and Levine 2021; Xu et al. 2023; Garg et al. 2023; HansenEstruch et al. 2023). Specifically, Eq. (5-6) can be easily transferred to its in-sample version by solving the KKT
condition of Eq. (5-6) (Xu et al. 2023). In detail, different choices of the $f$-function in Eq. (4) will lead to different insample learning algorithms, but they all share the following general learning objectives:

$$
\begin{aligned}
& \min _{V} \mathbb{E}_{(s, a) \sim \mathcal{D}}\left[\mathcal{L}_{V}^{f}(Q(s, a)-V(s))\right], \\
& \min _{Q} \mathbb{E}_{\left(s, a, s^{\prime}\right) \sim \mathcal{D}}\left[r(s, a)+\gamma V\left(s^{\prime}\right)-Q(s, a)\right]^{2}, \\
& \min _{\pi} \mathbb{E}_{(s, a) \sim \mathcal{D}}\left[\mathcal{L}_{\pi}^{f}(Q(s, a)-V(s)) \log \pi(a \mid s)\right],
\end{aligned}
$$

where $Q(s, a)$ and $V(s)$ are the action-value function and state-value function, respectively; the forms of $\mathcal{L}_{V}^{f}(\cdot)$ and $\mathcal{L}_{\pi}^{f}(\cdot)$ depend on the specific choice of $f$-function. For instance, we can choose $f(x)=\log (x)$, where $\mathcal{L}_{V}^{f}(x)=$ $\exp (x / \alpha)-x / \alpha$ and $\mathcal{L}_{\pi}^{f}(x)=\exp (x / \alpha)$. This constructs a standard KL-divergence regularized MDP (Haarnoja et al. 2018) and is equivalent to an in-sample learning method, Exponential Q-Learning (EQL) (Xu et al. 2023; Garg et al. 2023; Hansen-Estruch et al. 2023). However, the exponential term in EQL typically faces numerical instability, which requires additional regularization tricks to stabilize the training. Therefore, we choose $f(x)=x-1$ in this paper instead, which is equivalent to another SOTA in-sample learning offline RL method, Sparse Q-Learning (SQL) (Xu et al. 2023), and solves a Neyman $\chi^{2}$-divergence regularized objective (Kumar et al. 2020), from which $\mathcal{L}_{V}^{f}(\cdot)$ and $\mathcal{L}_{\pi}^{f}(\cdot)$ in the general learning objectives in Eq. (33)-(35) become:

$$
\begin{aligned}
& \mathcal{L}_{V}^{f}(x)=\mathbb{I}(1+x / 2 \alpha>0)(1+x / 2 \alpha)^{2}-x / \alpha \\
& \mathcal{L}_{\pi}^{f}(x)=\mathbb{I}(1+x / 2 \alpha>0)(1+x / 2 \alpha)
\end{aligned}
$$

where $\mathbb{I}(\cdot)$ is the indicator function. Observe in Eq. (36) that the state-value function $(V(s))$ learning objective seeks to regress only on high Q -values $Q(s, a)$ where $1+x / 2 \alpha>0$, which can implicitly find the optimal state-value function covered by the offline dataset (Xu et al. 2023). Meanwhile, Eq. (37) shows that the policy behaves in a weighted regression manner (Nair et al. 2020) that only maximizes the likelihood on the regions that attains high values, thus producing optimized policy that leads to good outcomes.

Optimizing the in-sample learning objectives in Eq. (33-35) enjoys several advantages compared to directly optimizing Eq. (5-6). First, note that minimizing the objectives in Eq. (33-35) does not need to explicitly learn a behavior policy $\mu$ to enforce policy regularization with respect to offline data, thus bypassing the notoriously difficult behavior estimation problem (Nair et al. 2020). Second, optimizing the in-sample learning objectives in Eq. (33-35) involves only samples from the offline dataset $\mathcal{D}$, without any counterfactual reasoning on potential OOD policy-induced samples, thereby offering great learning stability as compared to other types of offline RL methods. On the contrary, the objectives in Eq. (5-6) are susceptible to overestimation errors at OOD regions. Specifically, Eq. (5) involves inferring action value function $Q\left(s^{\prime}, a^{\prime}\right)$ for actions $a^{\prime}$ generated by the policy $\pi$, which may not present in the offline dataset and can easily lead to erroneous value estimation. Considering these advantages, we choose to turn Eq. (5-6) to its corresponding in-sample learning offline RL methods to solve the behavior regularized MDP instead in this paper. This facilitates learning the optimal policy using only data that is seen in the offline dataset, avoiding the difficult behavior estimation and bypassing the potential over-estimation issue that arises from the counterfactual reasoning at OOD regions.

Improving sample-efficient via data augmentation By optimizing Eq. (33-35), we can in principle acquire a good TSC policy given enough offline data with good coverage over the state-action space. However, in-sample learning may exhibit poor generalization capability in OOD regions during deployment due to the absence of supervision signal on OOD regions (Li et al. 2023b). Furthermore, real-world TSC datasets are typically small and have narrow coverage of the state-action space, which further exacerbates the challenge of OOD generalization.

To address this, we introduce a data augmentation scheme inspired by S4RL (Sinha, Mandlekar, and Garg 2022) that generates augmented data to mitigate the small dataset learning problem and enhance generalization in OOD regions. Specifically, during training of $V$ and $Q$, small Gaussian noises $\epsilon$ are added to the states in the data batch (i.e., $\tilde{s}:=s+\epsilon$ ), leading to the following augmented training objective:

$$
\begin{aligned}
& \min _{V} \mathbb{E}_{(s, a) \sim \mathcal{D}, \epsilon \sim \mathcal{N}\left(0, \sigma^{2}\right)}\left[\mathcal{L}_{V}^{f}(Q(s, a)-V(\tilde{s}))\right], \\
& \min _{Q} \mathbb{E}_{\left(s, a, s^{\prime}\right) \sim \mathcal{D}, \epsilon \sim \mathcal{N}\left(0, \sigma^{2}\right)}\left[\left(r(s, a)+\gamma V\left(s^{\prime}\right)-Q(\tilde{s}, a)\right)^{2}\right]
\end{aligned}
$$

This data augmentation can be perceived as smoothing the value function in its local $\epsilon$-ball, which is beneficial to combat small perturbations and thus improves generalization on OOD regions. In addition, the augmented data can increase the dataset quantity and thus improve the overall sample efficiency of the offline RL algorithm (Sinha, Mandlekar, and Garg 2022).

## Experiments

## Experiment Settings

Offline datasets and evaluation protocol. In this section, we evaluate our proposed D2TSC framework against several competitive baselines. Specifically, we collect 7 days (June 16-22, 2023) of historical traffic data from one test intersection in Zhuzhou, China, which is a complex 4-phase intersection with 17 lanes, as shown in Figure 6. We develop a highly customized simulation environment based on SUMO (Lopez et al. 2018) that strictly follows the realworld traffic characteristics observed in the collected 7 days of historical traffic data to provide comparable evaluations of all methods since it is infeasible to deploy some inferior baselines in real-world intersections for testing, which can be risky. To obtain the offline dataset for policy learning, we generate 100 days of data from the highly customized simulator using the behavior cloning policy trained on the 7 days' real datasets, as collecting a large amount of real-world data is quite costly. Note that the simulator is used only for generating the offline datasets and evaluating the policies, but is
not accessible during the training process. Also, the generated data are coarse-grained to align with the realistic TSC data.

D2TSC hyperparamters For the hyperparameters of D2TSC in our experiments, we use 2-layer MLPs to model the $Q$ function, $V$ function, and policy $\pi$ in Eq. (33)-(35). The learning rates for all networks are $3 e-5$ since the offline datasets are small, from which a large learning rate may lead to severe overfitting. We use the Adam optimizer to optimize the network parameters. We normalize all the rewards and state features in the offline dataset to $\mathcal{N}(5,1)$ and $\mathcal{N}(0,1)$; the actions are normalized to the range of [0, 1]. The regularization weight $\alpha$ in Eq. (4) is set to 0.01, since we observe that a large conservative strength may be overconservative and lead to unsatisfactory performances. For the data augmentation scale, the standard deviation of the added Gaussian noise is 0.01. We also clip the sampled noise to be smaller than 0.025 akin to TD3 and TD3+BC (Fujimoto, Hoof, and Meger 2018; Fujimoto and Gu 2021) to avoid unrealistic augmented data caused by the overly large added noise.

## Baseline Methods

In this paper, we consider the following baselines for comparison. For all baselines, we keep the network architecture, learning rates, and optimizer the same as D2TSC for a fair comparison. Furthermore, same as D2TSC, we use our inferred rewards to train all RL baselines, as there is no reward signal from the offline TSC dataset, although these methods themselves do not have the capability to learn from realworld reward-free TSC data.

- Fixed plan is the fixed background timing plan used in the actual real-world test intersection.
- Conventional TSC refers to a saturation-balance adaptive control method devised by domain experts and has been deployed in the test intersection for commercial usage. Therefore, this approach is quite high-performing and can be regarded as a near-expert policy.
- Behavior cloning (BC) (Pomerleau 1988) is a widely used imitation learning method that directly mimics the offline data to learn the policy.
- TD3+BC (Fujimoto and Gu 2021) is a well-known policy constraint offline RL method. We re-implement the official codes to be compatible with our simulation evaluation environment. We carefully tune its hyperparameters to ensure the best performance.
- IQL (Kostrikov, Nair, and Levine 2021) is another SOTA in-sample learning offline RL method that utilizes expectile regression to optimize the value functions and extracts policy using advantage-weighted regression. We also reimplement the official codes and fine-tune its hyperparameters to be suitable to our TSC problem.
- DataLight (Zhang and Deng 2023) is an offline TSC optimization method built upon the offline RL algorithm CQL (Kumar et al. 2020). We re-implement the official codes and use the original training parameters. We adapt its input states to be the same as our state features. We also modify their action space to be able to control the phase

- DemoLight (offline) (Xiong et al. 2019) is a recent TSC optimization method that utilizes BC pretrain to accelerate online RL training using A2C algorithm (Mnih et al. 2016). To be compatible with our offline setting, we consider an offline version of DemoLight that initializes the policy with expert demonstrations using BC, and then continues to run A2C on the fixed offline dataset without online interactions.

## Reward Inference Evaluation

The proposed reward inference approach is evaluated on our customized simulation environment configured by realworld traffic data. Vehicle positions and speeds are recorded from the simulator every second (regardless of the detection range). As a result, it is possible to compute the actual delay and queue length. Individual vehicle delay is defined as the cumulative difference between its speed and the free-flow speed over time. The lane delay is calculated by summing all individual vehicle delays occurring in the lane. The maximum queue length of a lane is determined as the farthest position of stopped vehicles (with speeds below 5.4 km/h) in the lane during a signal cycle, corresponding to the maximum range of the shockwave.

In our model, the Gaussian process hyperparameters are selected as $h_{0}=0.5, \lambda=2$, and $\eta=1$. The shockwave hyperparameters are $L_{d r}=150 \mathrm{~m}, k_{j}=7.5 \mathrm{~m} / \mathrm{veh}$, and $t^{S}=25 \mathrm{~s}$. The estimation of parameters $\theta$ using the MH algorithm involves 1000 iterations per signal cycle for each lane. Only lanes associated with signal-controlled traffic movements (i.e., left-turn and straight, excluding right turn) are estimated for the maximum queue length and account for the total delay of the intersection.

Figure 5 illustrates the estimation results of the 5-minute total delay for the test intersection. The estimated total delay closely aligns with the ground truth delay, exhibiting similar distributions. Note that under worse traffic conditions, certain lanes may experience extreme queuing that exceeds the detection range. This could lead to the underestimation of queuing conditions if directly adopting the observed spatial vehicle counts as queue lengths. In contrast, our proposed estimation approach performs very well at capturing the real delay, mainly due to the establishment of parametric formulations for the actual queuing process. The estimated queue lengths also match well with the ground truth during peak hours. These results demonstrate that our model can provide robust and reliable reward signals for TSC optimization.

## Signal Control Optimization Results

Given the inferred reward, we train our method and other baselines for 1M steps and report the total intersection delays and total queue lengths of the best models in Table 2. We also provide ablation studies to evaluate the effectiveness of our proposed phase pooling layer and data augmentation methods.

Effectiveness of inferred rewards. The reward inference evaluation in Section 5.2 convincingly demonstrates that the estimated rewards can accurately reflect the ground-truth

![](https://cdn.mathpix.com/cropped/ce3520a9-ed4b-4dfd-949e-e25bea0137eb-11.jpg?height=576&width=1723&top_left_y=193&top_left_x=213)
Figure 5: Reward estimation results. (a) 5-minute total delay of the intersection. Colorbars represent the data frequency. (b) A case study of cycle-level lane maximum queue length estimation during peak hours.

Table 2: Optimization results of the test intersection. We report the mean and standard deviation across 5 random seeds.
| Total intersection delay (the smaller the better) |  |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Method | 16 Jun. | 17 Jun. | 18 Jun. | 19 Jun. | 20 Jun. | 21 Jun. | 22 Jun. | Mean |
| Fixed plan | 5953 | 6266 | 6120 | 6194 | 6396 | 6383 | 6480 | 6256 |
| Conventional TSC | 4583 | 4646 | 4628 | 4591 | 4618 | 4701 | 4515 | 4612 |
| BC | $4841 \pm 27$ | $4738 \pm 28$ | $4777 \pm 19$ | $4629 \pm 37$ | 4616 ± 42 | $4131 \pm 48$ | $4876 \pm 39$ | $4659 \pm 47$ |
| TD3+BC | 4522 ± 12 | 4714 ± 38 | $4588 \pm 22$ | $4579 \pm 40$ | 4634 ± 37 | $4633 \pm 51$ | $4551 \pm 27$ | $4603 \pm 5$ |
| IQL | $4543 \pm 36$ | $4675 \pm 42$ | $4552 \pm 24$ | $4550 \pm 46$ | $4622 \pm 29$ | $4616 \pm 46$ | $4509 \pm 52$ | $4581 \pm 9$ |
| DataLight | $4542 \pm 32$ | $4679 \pm 39$ | $4558 \pm 48$ | 4549 ± 45 | $4628 \pm 81$ | $4614 \pm 48$ | 4507 ± 38 | $4582 \pm 57$ |
| DemoLight (offline) | $8851 \pm 81$ | $10327 \pm 84$ | $6118 \pm 88$ | $11073 \pm 95$ | $6138 \pm 93$ | $7480 \pm 92$ | $8872 \pm 91$ | $8408 \pm 101$ |
| D2TSC w/o PPL | $4533 \pm 84$ | 4660 ± 99 | $4580 \pm 131$ | $4540 \pm 125$ | $4585 \pm 118$ | $4611 \pm 99$ | $4522 \pm 121$ | 4659 ± 45 |
| D2TSC w/o AG | 4518 ± 30 | 4659 ± 45 | 4565 ± 49 | 4524 ± 33 | 4617 ± 57 | $4604 \pm 44$ | 4490 ± 43 | $4568 \pm 12$ |
| D2TSC (Ours) | $4513 \pm 43$ | 4605 ± 45 | 4505 ± 45 | $4479 \pm 80$ | $\mathbf{4 5 3 5} \pm \mathbf{6 8}$ | $\mathbf{4 5 8 0} \pm \mathbf{5 5}$ | 4463 ± 52 | $\mathbf{4 5 2 6} \pm \mathbf{3 7}$ |
| Total queue Length (the smaller the better) |  |  |  |  |  |  |  |  |
| Method | 16 Jun. | 17 Jun. | 18 Jun. | 19 Jun. | 20 Jun. | 21 Jun. | 22 Jun. | Mean |
| Fixed plan | 5295 | 6339 | 5994 | 6078 | 7090 | 6696 | 6769 | 6323 |
| Conventional TSC | 3558 | 3931 | 3724 | 3627 | 3844 | 3684 | 3384 | 3679 |
| BC | $3528 \pm 58$ | $3805 \pm 63$ | $3553 \pm 76$ | $3931 \pm 54$ | $3808 \pm 58$ | $3552 \pm 57$ | $3427 \pm 32$ | $3658 \pm 89$ |
| TD3+BC | $3392 \pm 67$ | $3922 \pm 76$ | $3636 \pm 62$ | $3603 \pm 38$ | 3817 ± 62 | $3591 \pm 62$ | $3430 \pm 35$ | $3627 \pm 28$ |
| IQL | $3458 \pm 72$ | $3881 \pm 47$ | $3594 \pm 49$ | $3533 \pm 41$ | $3767 \pm 61$ | $3608 \pm 61$ | $3428 \pm 70$ | $3610 \pm 24$ |
| DataLight | $3459 \pm 69$ | $3878 \pm 58$ | $3601 \pm 76$ | $3558 \pm 77$ | $3784 \pm 83$ | $3601 \pm 49$ | $3421 \pm 75$ | $3614 \pm 45$ |
| DemoLight (offline) | 6174 ± 91 | $5589 \pm 121$ | $8297 \pm 598$ | $4400 \pm 81$ | $9823 \pm 883$ | $6532 \pm 193$ | 6754 ± 391 | $6795 \pm 231$ |
| D2TSC w/o PPL | $3311 \pm 114$ | $3851 \pm 96$ | $3564 \pm 142$ | $3643 \pm 130$ | $3743 \pm 156$ | $3522 \pm 104$ | $3410 \pm 159$ | $3552 \pm 122$ |
| D2TSC w/o AG | 3327 ± 56 | $3843 \pm 74$ | $3550 \pm 43$ | $3493 \pm 52$ | $3772 \pm 50$ | $3548 \pm 18$ | $3386 \pm 80$ | $3560 \pm 34$ |
| D2TSC (Ours) | $3309 \pm 76$ | $\mathbf{3 7 8 9} \pm \mathbf{5 8}$ | $\mathbf{3 4 6 7} \pm \mathbf{3 3}$ | $\mathbf{3 4 2 7} \pm \mathbf{7 5}$ | $\mathbf{3 6 8 5} \pm \mathbf{6 1}$ | $\mathbf{3 5 1 3} \pm \mathbf{5 7}$ | $\mathbf{3 3 7 2} \pm \mathbf{7 4}$ | $\mathbf{3 5 0 9} \pm \mathbf{4 5}$ |


delay and queue length information. However, it is widely known that any small wrong reward signal may greatly mislead RL policy learning and cause undesired outcomes (Li et al. 2023a). Therefore, the subsequent evaluation of the optimized policies, grounded in the ground-truth metrics of delay and queue length, should be further considered to evaluate the effectiveness of inferred rewards.

To further examine the impact of the inferred rewards on the final performance of RL agents, we utilize the inferred rewards to train our D2TSC framework and other offline RL methods, including DataLight, TD3+BC, IQL, and DemoLight (offline) and evaluate the optimized policies according to the ground-truth delay and queue length criterion. The results can be found in Table 2. Note that the underperformance of DemoLight is not attributed to the inaccuracy of the inferred rewards. Instead, it stems from the fact that De-

![](https://cdn.mathpix.com/cropped/ce3520a9-ed4b-4dfd-949e-e25bea0137eb-12.jpg?height=532&width=1783&top_left_y=201&top_left_x=172)
Figure 6: Evaluated delays and queue lengths (19 Jun.) on the test intersection

moLight is not specifically tailored to the offline RL setting. This mismatch leads to substantial challenges, including severe distributional shift and an accumulation of overestimation errors (Fujimoto, Meger, and Precup 2019). By contrast, after addressing the inherent challenges in the offline RL setting, Table 2 shows that most offline RL methods including DataLight, TD3+BC, IQL, and D2TSC (ours) exhibit superior performance compared to the BC baseline. This outcome underscores that the inferred rewards do indeed serve as robust guiding signals for RL training, demonstrating the effectiveness of the inferred rewards. Moreover, these findings firstly demonstrate the possibility to extract reliable performance evaluation metrics and RL training rewards only from coarse-grained TSC data, paving the way for future research in more realistic TSC settings where fine-grained information are hard to access and only coarse-grained information are available.

Optimization performance. Leveraging the inferred rewards, we conduct comprehensive comparisons among various methods, highlighting the superiority of the proposed D2TSC framework. Table 2 shows that our D2TSC framework consistently outperforms all baselines in reducing total intersection delays and total queue lengths. Impressively, it achieves top-tier performance across all seven days tested, as detailed in Table 2. While the degree of improvement over established baselines, such as the Conventional TSC approach, might initially appear modest, it's crucial to mention that the Conventional TSC approach is a kind of nearexpert policy. The Conventional TSC approach is carefullydesigned and well-tuned by domain experts, which has been deployed in the real-world intersections for commercial usage and is quite strong. For instance, see from Table 2 that the Conventional TSC approach has gained a great improvement over fixed timing plan. Consequently, the consistent outperformance of the D2TSC framework over this competitive approach underscores the significant advancements and practical effectiveness of D2TSC framework in traffic signal control.

For a more granular analysis, we visualize the evaluated delays and queue lengths within a whole day (19 Jun.) in Figure 6, drawing the comparisons with the Conventional TSC method and the SOTA offline RL baseline IQL. Figure 6 clearly highlights that D2TSC can more effectively alleviate traffic congestion throughout the entire day as compared to the baselines, enjoying less delay time and queue length, demonstrating the superior performance of D2TSC.

Ablation on phase pooling layer and data augmentation. In addition, we conduct an ablation study to assess the contributions of our proposed Phase Pooling Layer (PPL) and data augmentation strategies in enhancing optimization outcomes. Table 2 shows that the performance of D2TSC noticeably dips when either the phase pooling layer (D2TSC w/o PPL) or the data augmentation (D2TSC w/o AG) is excluded. This underperformance confirm the effectiveness of the proposed phase pooling layer in effectively distilling traffic demand patterns, which in turn facilitates more informed and efficient RL training. Meanwhile, the results demonstrate the importance of data augmentation in boosting sample efficiency and out-of-distribution generalization within the realm of offline RL policy learning in the smalldata regime. These findings not only validate the individual significance of these components but also highlight their synergistic effect in elevating the overall efficacy of the D2TSC framework.

## Conclusions

In this paper, we introduce D2TSC, a fully data-driven RL framework for realistic traffic signal control. We develop a novel reward inference model by integrating wellestablished traffic flow theory with Gaussian process interpolation to estimate reward signals from coarse-grained traffic data. Utilizing the inferred rewards, we propose a sampleefficient offline RL method that directly learns optimized signal control policies from small real-world TSC datasets. The entire procedure of D2TSC can be accomplished in a fully offline manner with coarse-grained real-world TSC data, thereby addressing the key drawbacks of existing RLbased TSC methods that rely on traffic simulators and highquality TSC data. Our experiments demonstrate that D2TSC outperforms conventional and offline RL baselines, which
offers a promising framework for deploying offline RL to solve realistic traffic signal control problems.

## Acknowledgment

This work is supported by funding from Baidu Inc. This work is also supported by the National Key Research and Development Program of China under Grant (2022YFB2502904).

## References

Abdulhai, B.; Pringle, R.; and Karakoulas, G. J. 2003. Reinforcement learning for true adaptive traffic signal control. Journal of Transportation Engineering, 129(3): 278-285.
An, G.; Moon, S.; Kim, J.-H.; and Song, H. O. 2021. Uncertainty-based offline reinforcement learning with diversified q-ensemble. Advances in neural information processing systems, 34: 7436-7447.
Bai, C.; Wang, L.; Yang, Z.; Deng, Z.-H.; Garg, A.; Liu, P.; and Wang, Z. 2021. Pessimistic Bootstrapping for Uncertainty-Driven Offline Reinforcement Learning. In International Conference on Learning Representations.
Berger, J. O. 2013. Statistical decision theory and Bayesian analysis. Springer Science \& Business Media.
Bishop, C. M.; and Nasrabadi, N. M. 2006. Pattern recognition and machine learning, volume 4. Springer.
Cai, C.; Wong, C. K.; and Heydecker, B. G. 2009. Adaptive traffic signal control using approximate dynamic programming. Transportation Research Part C: Emerging Technologies, 17(5): 456-474.
Chen, C.; Wei, H.; Xu, N.; Zheng, G.; Yang, M.; Xiong, Y.; Xu, K.; and Li, Z. 2020. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, 3414-3421.
Chu, T.; Wang, J.; Codecà, L.; and Li, Z. 2019. Multiagent deep reinforcement learning for large-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems, 21(3): 1086-1095.
Cools, S.-B.; Gershenson, C.; and D'Hooghe, B. 2013. Selforganizing traffic lights: A realistic simulation. Advances in applied self-organizing systems, 45-55.
Daganzo, C. F. 1997. Fundamentals of transportation and traffic operations. Emerald Group Publishing Limited.
Devailly, F.-X.; Larocque, D.; and Charlin, L. 2021. IGRL: Inductive graph reinforcement learning for massivescale traffic signal control. IEEE Transactions on Intelligent Transportation Systems.
Fu, J.; Kumar, A.; Nachum, O.; Tucker, G.; and Levine, S. 2020. D4rl: Datasets for deep data-driven reinforcement learning. arXiv preprint arXiv:2004.07219.
Fujimoto, S.; and Gu, S. S. 2021. A minimalist approach to offline reinforcement learning. Advances in neural information processing systems, 34: 20132-20145.
Fujimoto, S.; Hoof, H.; and Meger, D. 2018. Addressing function approximation error in actor-critic methods. In

International conference on machine learning, 1587-1596. PMLR.
Fujimoto, S.; Meger, D.; and Precup, D. 2019. Off-policy deep reinforcement learning without exploration. In International Conference on Machine Learning, 2052-2062. PMLR.
Garg, D.; Hejna, J.; Geist, M.; and Ermon, S. 2023. Extreme Q-Learning: MaxEnt RL without Entropy. In The Eleventh International Conference on Learning Representations.
Gartner, N. H.; Assman, S. F.; Lasaga, F.; and Hou, D. L. 1991. A multi-band approach to arterial traffic signal optimization. Transportation Research Part B: Methodological, 25(1): 55-74.
Haarnoja, T.; Tang, H.; Abbeel, P.; and Levine, S. 2017. Reinforcement learning with deep energy-based policies. In International conference on machine learning, 1352-1361. PMLR.

Haarnoja, T.; Zhou, A.; Abbeel, P.; and Levine, S. 2018. Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. In International conference on machine learning, 1861-1870. PMLR.
Hansen-Estruch, P.; Kostrikov, I.; Janner, M.; Kuba, J. G.; and Levine, S. 2023. Idql: Implicit q-learning as an actor-critic method with diffusion policies. arXiv preprint arXiv:2304.10573.
Hunt, P.; Robertson, D.; Bretherton, R.; and Royle, M. C. 1982. The SCOOT on-line traffic signal optimisation technique. Traffic Engineering \& Control, 23(4).
Iqbal, S.; and Sha, F. 2019. Actor-attention-critic for multiagent reinforcement learning. In International Conference on Machine Learning, 2961-2970.
Jin, W.-L. 2015. Point queue models: A unified approach. Transportation Research Part B: Methodological, 77: 1-16.
Kiran, B. R.; Sobh, I.; Talpaert, V.; Mannion, P.; Al Sallab, A. A.; Yogamani, S.; and Pérez, P. 2021. Deep reinforcement learning for autonomous driving: A survey. IEEE Transactions on Intelligent Transportation Systems, 23(6): 4909-4926.
Kostrikov, I.; Nair, A.; and Levine, S. 2021. Offline Reinforcement Learning with Implicit Q-Learning. In International Conference on Learning Representations.
Kumar, A.; Zhou, A.; Tucker, G.; and Levine, S. 2020. Conservative q-learning for offline reinforcement learning. Advances in Neural Information Processing Systems, 33: 1179-1191.
Kunjir, M.; and Chawla, S. 2022. Offline Reinforcement Learning for Road Traffic Control. arXiv preprint arXiv:2201.02381.
Levine, S.; Kumar, A.; Tucker, G.; and Fu, J. 2020. Offline reinforcement learning: Tutorial, review, and perspectives on open problems. arXiv preprint arXiv:2005.01643.
Li, J.; Hu, X.; Xu, H.; Liu, J.; Zhan, X.; Jia, Q.-S.; and Zhang, Y.-Q. 2023a. Mind the Gap: Offline Policy Optimization for Imperfect Rewards. In The Eleventh International Conference on Learning Representations.

Li, J.; Zhan, X.; Xu, H.; Zhu, X.; Liu, J.; and Zhang, Y.-Q. 2023b. When Data Geometry Meets Deep Function: Generalizing Offline Reinforcement Learning. In The Eleventh International Conference on Learning Representations.
Li, L.; Lv, Y.; and Wang, F.-Y. 2016. Traffic signal timing via deep reinforcement learning. IEEE/CAA Journal of Automatica Sinica, 3(3): 247-254.
Liang, X.; Du, X.; Wang, G.; and Han, Z. 2019. A deep reinforcement learning network for traffic light cycle control. IEEE Transactions on Vehicular Technology, 68(2): 1243-1253.
Lighthill, M. J.; and Whitham, G. B. 1955. On kinematic waves II. A theory of traffic flow on long crowded roads. Proceedings of the royal society of london. series a. mathematical and physical sciences, 229(1178): 317-345.
Lillicrap, T. P.; Hunt, J. J.; Pritzel, A.; Heess, N.; Erez, T.; Tassa, Y.; Silver, D.; and Wierstra, D. 2016. Continuous control with deep reinforcement learning. In The Eleventh International Conference on Learning Representations.
Lopez, P. A.; Behrisch, M.; Bieker-Walz, L.; Erdmann, J.; Flötteröd, Y.-P.; Hilbrich, R.; Lücken, L.; Rummel, J.; Wagner, P.; and WieBner, E. 2018. Microscopic traffic simulation using sumo. In IEEE International Conference on Intelligent Transportation Systems (ITSC), 2575-2582.
Lowrie, P. 1990. Scats, sydney co-ordinated adaptive traffic system: A traffic responsive method of controlling urban traffic.
Lu, K.; Tian, X.; Jiang, S.; Lin, Y.; and Zhang, W. 2023. Optimization Model of Regional Green Wave Coordination Control for the Coordinated Path Set. IEEE Transactions on Intelligent Transportation Systems.
Mnih, V.; Badia, A. P.; Mirza, M.; Graves, A.; Lillicrap, T.; Harley, T.; Silver, D.; and Kavukcuoglu, K. 2016. Asynchronous methods for deep reinforcement learning. In International conference on machine learning, 1928-1937. PMLR.
Mo, Z.; Li, W.; Fu, Y.; Ruan, K.; and Di, X. 2022. CV-Light: Decentralized learning for adaptive traffic signal control with connected vehicles. Transportation research part C: emerging technologies, 141: 103728.
Nair, A.; Gupta, A.; Dalal, M.; and Levine, S. 2020. Awac: Accelerating online reinforcement learning with offline datasets. arXiv preprint arXiv:2006.09359.
Newell, G. F. 1993. A simplified theory of kinematic waves in highway traffic, part II: Queueing at freeway bottlenecks. Transportation Research Part B: Methodological, 27(4): 289-303.
Niu, H.; Sharma, S.; Qiu, Y.; Li, M.; Zhou, G.; Jianming, H.; and Zhan, X. 2022. When to Trust Your Simulator: Dynamics-Aware Hybrid Offline-and-Online Reinforcement Learning. In Advances in Neural Information Processing Systems.
Oroojlooy, A.; Nazari, M.; Hajinezhad, D.; and Silva, J. 2020. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. Advances in Neural Information Processing Systems, 33: 4079-4090.

Pomerleau, D. A. 1988. Alvinn: An autonomous land vehicle in a neural network. Advances in neural information processing systems, 1.
Richards, P. I. 1956. Shock waves on the highway. Operations research, 4(1): 42-51.
Rodrigues, F.; and Azevedo, C. L. 2019. Towards Robust Deep Reinforcement Learning for Traffic Signal Control: Demand Surges, Incidents and Sensor Failures. In 2019 IEEE Intelligent Transportation Systems Conference (ITSC), 3559-3566. IEEE.
Shabestary, S. M. A.; and Abdulhai, B. 2022. Adaptive Traffic Signal Control With Deep Reinforcement Learning and High Dimensional Sensory Inputs: Case Study and Comprehensive Sensitivity Analyses. IEEE Transactions on Intelligent Transportation Systems.
Sims, A. G.; and Dobinson, K. W. 1980. The Sydney coordinated adaptive traffic (SCAT) system philosophy and benefits. IEEE Transactions on vehicular technology, 29(2): 130-137.
Sinha, S.; Mandlekar, A.; and Garg, A. 2022. S4rl: Surprisingly simple self-supervision for offline reinforcement learning in robotics. In Conference on Robot Learning, 907-917. PMLR.
Van der Pol, E.; and Oliehoek, F. A. 2016. Coordinated deep reinforcement learners for traffic light control. Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016), 8: 21-38.
Webster, F. 1958. Traffic Signal Settings. Road Research Technical Paper No. 39.
Wei, H.; Xu, N.; Zhang, H.; Zheng, G.; Zang, X.; Chen, C.; Zhang, W.; Zhu, Y.; Xu, K.; and Li, Z. 2019. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 1913-1922.
Wei, H.; Zheng, G.; Gayah, V.; and Li, Z. 2021. Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation. ACM SIGKDD Explorations Newsletter, 22(2): 12-18.
Wei, H.; Zheng, G.; Yao, H.; and Li, Z. 2018. Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2496-2505.
Wiering, M.; Veenen, J. v.; Vreeken, J.; and Koopman, A. 2004. Intelligent traffic light control.
Wu, Y.; Tucker, G.; and Nachum, O. 2019. Behavior regularized offline reinforcement learning. arXiv preprint arXiv:1911.11361.
Xiong, Y.; Zheng, G.; Xu, K.; and Li, Z. 2019. Learning traffic signal control from demonstrations. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2289-2292.
Xu, H.; Jiang, L.; Jianxiong, L.; and Zhan, X. 2022. A policy-guided imitation approach for offline reinforcement learning. Advances in Neural Information Processing Systems, 35: 4085-4098.

Xu, H.; Jiang, L.; Li, J.; Yang, Z.; Wang, Z.; Chan, V. W. K.; and Zhan, X. 2023. Offline RL with No OOD Actions: In-Sample Learning via Implicit Value Regularization. In The Eleventh International Conference on Learning Representations.
Xu, H.; Zhan, X.; Li, J.; and Yin, H. 2021. Offline reinforcement learning with soft behavior regularization. arXiv preprint arXiv:2110.07395.
Yan, H.; He, F.; Lin, X.; Yu, J.; Li, M.; and Wang, Y. 2019. Network-level multiband signal coordination scheme based on vehicle trajectory data. Transportation Research Part C: Emerging Technologies, 107: 266-286.
Yoon, J.; Ahn, K.; Park, J.; and Yeo, H. 2021. Transferable traffic signal control: Reinforcement learning with graph centric state representation. Transportation Research Part C: Emerging Technologies, 130: 103321.
Zang, X.; Yao, H.; Zheng, G.; Xu, N.; Xu, K.; and Li, Z. 2020. MetaLight: Value-Based Meta-Reinforcement Learning for Traffic Signal Control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, 1153-1160.
Zhan, X.; Li, R.; and Ukkusuri, S. V. 2020. Link-based traffic state estimation and prediction for arterial networks using license-plate recognition data. Transportation Research Part C: Emerging Technologies, 117: 102660.
Zhan, X.; Xu, H.; Zhang, Y.; Zhu, X.; Yin, H.; and Zheng, Y. 2022. DeepThermal: Combustion Optimization for Thermal Power Generating Units Using Offline Reinforcement Learning. In Proceedings of the AAAI Conference on Artificial Intelligence.
Zhang, H.; Feng, S.; Liu, C.; Ding, Y.; Zhu, Y.; Zhou, Z.; Zhang, W.; Yu, Y.; Jin, H.; and Li, Z. 2019. Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In The world wide web conference, 3620-3624.
Zhang, L.; and Deng, J. 2023. Data Might be Enough: Bridge Real-World Traffic Signal Control Using Offline Reinforcement Learning. arXiv preprint arXiv:2303.10828.
Zheng, G.; Xiong, Y.; Zang, X.; Feng, J.; Wei, H.; Zhang, H.; Li, Y.; Xu, K.; and Li, Z. 2019a. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 1963-1972.
Zheng, G.; Zang, X.; Xu, N.; Wei, H.; Yu, Z.; Gayah, V.; Xu, K.; and Li, Z. 2019b. Diagnosing reinforcement learning for traffic signal control. arXiv preprint arXiv:1905.04716.


[^0]:    * Authors contributed equally. Correspondence to Xianyuan Zhan: zhanxianyuan@air.tsinghua.edu.cn and Ruimin Li: lrmin@tsinghua.edu.cn.

