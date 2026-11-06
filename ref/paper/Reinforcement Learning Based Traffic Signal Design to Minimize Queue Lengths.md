# Reinforcement Learning Based Traffic Signal Design to Minimize Queue Lengths 

Anirud Nandakumar ${ }^{1,2}$, Chayan Banerjee ${ }^{3, *}$, Lelitha Devi Vanajakshi ${ }^{1,4}$


#### Abstract

Efficient traffic signal control (TSC) is crucial for reducing congestion, travel delays, pollution, and for ensuring road safety. Traditional approaches, such as fixed signal control and actuated control, often struggle to handle dynamic traffic patterns. In this study, we propose a novel adaptive TSC framework that leverages Reinforcement Learning (RL), using the Proximal Policy Optimization (PPO) algorithm, to minimize total queue lengths across all signal phases. The challenge of efficiently representing highly stochastic traffic conditions for an RL controller is addressed through multiple state representations, including an expanded state space, an autoencoder representation, and a K-Planes-inspired representation. The proposed algorithm has been implemented using the Simulation of Urban Mobility (SUMO) traffic simulator and demonstrates superior performance over both traditional methods and other conventional RL-based approaches in reducing queue lengths. The best performing configuration achieves an approximately 29\% reduction in average queue lengths compared to the traditional Webster method. Furthermore, comparative evaluation of alternative reward formulations demonstrates the effectiveness of the proposed queue-based approach, showcasing the potential for scalable and adaptive urban traffic management.


Index Terms-Reinforcement learning, Optimization and control, Traffic networks, Connected and Autonomous Vehicles, Traffic signal control, Queue Length

## I. INTRODUCTION

Traffic signal control (TSC) is a crucial problem that needs to be addressed to manage traffic flows, ensure road safety, reduce delays, and increase efficiency and social benefits. Congestion due to improper TSC might increase pollution, risk, economic loss, and delays. Traditional signal design includes fixed-time, actuated, or adaptive control methods. Fixed-time signal control follows a predetermined pattern that remains unchanged regardless of real-time traffic conditions. In contrast, the actuated control method adjusts traffic signals based on data from detectors, making it responsive to traffic but not fully capable of handling fluctuating demand, especially during high traffic volumes. Adaptive signal control, however, offers a more efficient solution, as it dynamically adjusts to changing traffic conditions without the limitations of the actuated approach.
Recent works on adaptive TSC involves the use of machine learning to overcome the disadvantages of traditional approaches. Among these approaches, reinforcement learning (RL) based approaches for adaptive TSC have gained a lot of attention. RL-based TSC allows greater flexibility to manage

[^0]different traffic conditions and can adapt to a new traffic environment without relying on prior knowledge.
However, existing RL-based approaches focus on optimizing objectives, such as delay minimization, maximizing network pressure, etc. In real-world traffic scenarios, obtaining accurate vehicle-specific delay information is infeasible due to sensor and infrastructure limitations, especially under the heterogeneous and lane-less traffic conditions, such as those existing in countries like India. To mitigate these challenges, an RL-based approach has been introduced that aims to minimize the total queue lengths across all phases.
Queue length is a more observable metric that can be estimated using various methods, such as object detection with cameras, which can be employed to count vehicles and infer queue lengths in real time [1]. Additionally, data-driven models such as supervised machine learning algorithms have been trained on traffic signal and detector data to estimate queue lengths without requiring visual input [2].
The code associated with this paper is publicly available. ${ }^{1}$

Our key contributions are listed as follows:

- A novel RL-based TSC that directly optimizes the total queue length across all phases has been introduced.
- Novel state space representations for reinforcement learning-based traffic control has been introduced.
- The framework has been integrated and evaluated with SUMO traffic simulator.
- The proposed approaches have been compared with traditional TSC methods, as well as RL controllers trained using alternative reward formulations, including delay, pressure-based, and average speed rewards. Results demonstrate the superior performance of the queue length-based PPO-RL controller over both the traditional Webster method and other RL-based approaches.

## II. LITERATURE REVIEW

The TSC strategies have evolved from simple, empirical methods to increasingly complex, data-driven approaches. Broadly, these strategies can be categorized into fixed-time, actuated, and adaptive signal control.
Early TSC methods utilize fixed-time control strategies. These controllers use pre-programmed cycles that are calculated from the historic traffic data, regardless of current traffic volume or patterns. Webster's approach [3] is one such example that provides an empirical formula to determine the optimal cycle length and green timings for each phase. Fixed signal control is easy to implement, but they have limited performance in

[^1]responding to real-time traffic variations.
To address the lack of flexibility in fixed-time control, actuated signal control was introduced. These systems utilize detectors to understand current local traffic conditions and dynamically adjust the green times, including the extension of the green time for phases with high demand or skipping phases with no demand, as discussed in [4]. These methods are more responsive and adaptable to real-time traffic conditions; however, their main limitation lies in their local decision-making, as they often do not perform any form of network-level optimization or account for long-term and downstream effects, as discussed in [5].
Adaptive signal control dynamically optimizes signal timings based on data from across intersections and is based on extensive traffic analysis. It also focusing on long-term impacts or downstream effects, effectively reducing congestion and minimizing delays across intersections. It also demonstrates an improved handling of traffic variability and offers better coordination along traffic corridors. Methods such as Sydney Coordinated Adaptive Traffic System (SCATS) [6], and Split, Cycle, and Offset Optimization Technique (SCOOT)[7], use detector networks and traffic models to predict the flow and use these predictions to dynamically adjust signal parameters. These algorithms depend on the accuracy of the underlying traffic models, which may not always accurately capture complex traffic conditions.
The limitations of these approaches in capturing the variability of traffic conditions led to the use of machine learning techniques to effectively solve the problem of TSC. Reinforcement Learning is an effective data-driven approach that can learn effective control strategies through interaction with the environment, without the need for pre-defined traffic models [8]. Early application of RL for TSC involves the use of simple tabular methods such as Q-Learning [9], depicting the feasibility of use of RL for TSC. The study also showed that simple RL algorithms face scaling issues for larger state action spaces. These inspired the use of Deep RL frameworks, which integrate deep neural networks with RL frameworks, to perform RL-based TSC. There have been several Deep RL frameworks introduced, such as Deep Q Networks (DQN) [10], policy gradient approaches, such as the Asynchronous Advantage Actor-Critic (A3C) [11], etc. Recently, Proximal Policy Optimization (PPO) [12] has become popular, due to its stable learning and sampling efficiency, which makes it well-suited for TSC problems. Reward function formulation is a key component of designing RL frameworks for TSC. Few of the reward functions mentioned in the literature include delay minimization [13], pressure-based [14], average speedbased rewards [15], etc. The selection of an appropriate reward function is essential for learning an optimal TSC strategy. In real-world scenarios, obtaining vehicle-specific information such as delays could be infeasible. Calculating queue length at a macroscopic level is more feasible, especially under traffic conditions with multi-class and lane-less movement.
This paper introduces a novel TSC framework, using RL to minimize the total queue lengths across all phases.

## III. BACKGROUND AND PRELIMINARIES

This section introduces the theoretical background in RL approaches used throughout the paper. Reinforcement Learning (RL) is a machine learning framework in which a controller learns to make decisions through interactions with a dynamic environment. The goal is to learn a policy that maximizes the expected reward over time. TSC is a continuous task problem, where actions must be taken continuously without a predefined endpoint.
RL problems are typically formulated as a Markov Decision Process (MDP), defined by the tuple $\langle\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma\rangle$, where:

- State Space $\mathcal{S}$ : The set of all possible environment states. A state $s_{t} \in \mathcal{S}$ at time $t$ satisfies the Markov property, meaning it contains all relevant information needed to make future decisions.
- Action Space $\mathcal{A}$ : The set of actions the controller can take.
- Transition Function $\mathcal{P}$ : The probability distribution $\mathcal{P}\left(s_{t+1} \mid s_{t}, a_{t}\right)$ gives the likelihood of reaching state $s_{t+1}$ after taking action $a_{t}$ in state $s_{t}$.
- Reward Function $\mathcal{R}$ : A scalar reward $r_{t}=\mathcal{R}\left(s_{t}, a_{t}\right)$ received after taking action $a_{t}$ in state $s_{t}$. The objective is to maximize the expected return:
$$
G_{t}=\sum_{k=0}^{\infty} \gamma^{k} r_{t+k},
$$
where $\gamma \in[0,1)$ is the discount factor.
- Discount Factor $\gamma$ : This controls the trade-off between immediate and future rewards. A value close to 1 prioritizes long-term gains.

The controller's behavior is determined by a policy $\pi(a \mid s)$, which represents the probability of selecting action $a$ given state $s$. The optimal policy maximizes the expected return. The subsequent sections will present the formulation of TSC as a Reinforcement Learning RL problem.

## IV. PROBLEM FORMULATION

The TSC problem is formulated as a MDP, where at each discrete time step $t$, the controller observes the current traffic state and selects an action to optimize signal timings. Based on the actions implemented in the environment, the environment assigns a reward. This reward is an indication of how well the controller performs and how well it reduces traffic congestion. Based on this, the controller learns to choose better actions and moves towards learning an optimal policy to minimize traffic congestion.

## A. State Space Definition

The state space defines the necessary information the RL controller observes from the environment to make an informed action, i.e., to change the green time of the current phase in order to minimize congestion and maximize efficiency. The state space in TSC provides a detailed representation of the traffic in the signalized intersection such as the current cycle time, the active signal phase, the duration of green lights for each phase and the queue lengths in each lane. This paper

![](https://cdn.mathpix.com/cropped/ba587c13-7bf5-4d8b-a36b-a5bc94bff097-03.jpg?height=621&width=1760&top_left_y=213&top_left_x=170)
Fig. 1. The Traffic Controller observes the state $\mathbf{s}(\mathbf{t})$, which consists of the current phase, cycle timings, queue lengths, and remaining phase time. Based on its policy $(\pi)$, the controller selects an action $\mathbf{a}(\mathbf{t})$ to adjust green light timings. It then receives a reward $\mathbf{r}(\mathbf{t})$ from the SUMO environment, which is calculated based on a weighted function of total queue length and queue reduction. This feedback is used to update the policy, progressively improving traffic flow.

introduces several state space representations for efficiently capturing key traffic information, including a preliminary state space, an expanded state space, learned representations using an autoencoder, and a K-Planes inspired fixed transformation, all of which are detailed in section V-A.

## B. Action Space Definition

Action space refers to the set of actions the RL controller can take, after observing the state space. At every $\delta_{\text {time }}$ seconds (set to 5 seconds), the controller selects a discrete action $a_{t}$ from a predefined set to modify the green time allocation of the current traffic signal phase. The action space is defined as:

$$
a_{t} \in\{0,1,2\},
$$

where each action corresponds to:

- 0: End the current phase immediately.
- 1: Continue the current phase with no change (i.e., maintain green time for another $\delta_{\text {time }}$ seconds).
- 2: Extend the current phase by an additional $\delta_{\text {time }}$ seconds.

## C. Reward Function Design

By performing actions within an environment based on its observation of the current state, the RL controller receives numerical rewards that signal how good or bad each action was to reduce congestion, thereby creating a feedback loop that enables it to adjust its behavior to discover and implement a policy that maximizes the rewards it can achieve. The reward function was designed based on the notion that queue lengths directly represent the level of congestion at the signalized intersection. Reducing queue length would imply reducing in the total congestion and improvement in the efficiency of the intersection. Thus, the reward function is a composition of two objectives: penalizing current congestion and rewarding progress in queue reduction. A vehicle is considered part of a queue if its speed is less than 0.1 m/s.For each approach $j \in\{1, \ldots, N\}$ (e.g., North, East, South, West), let $\mathcal{L}_{j}$ be the set of lanes in that approach. Let $q_{l, t}$ denote the queue length of an individual lane $l$ at timestep $t$. The queue length for the approach, denoted $Q_{j, t}$, is then defined as the maximum queue length observed across any of its lanes at that timestep:

$$
Q_{j, t}=\max _{l \in \mathcal{L}_{j}} q_{l, t} .
$$

The final reward $r_{t}$ is a weighted sum that combines a penalty for the absolute queue size with a reward for reducing the queue relative to the previous timestep:

$$
r_{t}=\alpha_{a b s}\left(-\frac{\sum_{j=1}^{N} Q_{j, t}}{N \cdot Q_{\text {norm }}}\right)+\alpha_{\text {red }}\left(\frac{\sum_{j=1}^{N}\left(Q_{j, t-1}-Q_{j, t}\right)}{N \cdot Q_{\text {norm }}}\right),
$$

where the weights were empirically set to $\alpha_{a b s}=0.4$ and $\alpha_{\text {red }}=0.6$ based on experimental results. $N$ is the number of approaches (typically 4) and $Q_{\text {norm }}$ is a normalization constant.

## D. Operational Constraints

For the study, a 4-phase signalized intersection is used, where each approach has two lanes, with each lane of width 3.1 meters. Assuming a pedestrian walking speed of $v_{p}=1.2 \mathrm{~m} / \mathrm{s}$ [16], the minimum green time, $g_{\text {min }}$, required for safe pedestrian crossing is approximately 10 seconds. The maximum green time, $g_{\text {max }}$, for each phase is limited to 40 seconds based on the codal provision [IRC SP: 41- 1994][17].These values define the operational bounds for green time adjustments. Actions are subject to the following constraint: they are only available if the current green time $g_{i}$ for the active phase exceeds a minimum threshold, specifically 10 seconds. Until this threshold is reached, the controller is not allowed to intervene and no action is taken (i.e., the system continues the green phase by default). In addition, all green time adjustments must respect operational bounds:

$$
g_{\min } \leq g_{i} \leq g_{\max },
$$

where $g_{i}$ is the green time for the phase $i$, and $g_{\text {min }}$ and $g_{\text {max }}$ denote the minimum and maximum permissible green times
for a given phase. The yellow time is calculated using the dilemma zone model, which seeks to prevent situations where a vehicle neither stops safely nor clears the intersection in time [18]. The minimum yellow time $Z_{\text {min }}$ is determined using the equation

$$
Z_{\min }=t_{f}+\frac{W+L}{u_{0}}+\frac{u_{0}}{2 a},
$$

where $t_{f}$ is the driver reaction time, $W$ is the intersection width, $L$ is the effective vehicle length, $u_{0}$ is the approach speed of the vehicle, and $a$ is the comfortable deceleration rate. Assuming $t_{f}=1 \mathrm{~s}, W=12.4 \mathrm{~m}, L=10.2 \mathrm{~m}, u_{0}=$ $11.11 \mathrm{~m} / \mathrm{s}$, and $a=3.53 \mathrm{~m} / \mathrm{s}^{2}$, the yellow time is found to be approximately $Z=5 \mathrm{~s}$.

## V. PROPOSED METHODOLOGY

The overall methodology, as shown in Fig. 1, involves setting up an RL framework that interacts with a SUMO traffic simulator. At a time instant $t$, the controller observes the current state, i.e., the current signal phase, total cycle time, individual phase durations, total queue length, and the remaining time in the current phase. Based on these observations, the controller interprets the traffic condition and selects an action that adjusts the green times of the active phases within the ongoing cycle. This action is then applied to the environment (SUMO traffic simulator[19]), which simulates the resulting traffic flow and returns a reward signal to the controller. The reward is designed to reflect the reduction in overall queue length, thereby guiding the learning process. With time, the controller learns an optimal control policy that dynamically adjusts signal timings to minimize congestion and improve traffic efficiency. The upcoming sections present a detailed explanation of each component in this framework.

## A. State Representation Designs

This section explains the formulations used to represent the state space. Different state space representations were explored with the aim of achieving a more data-efficient and noise-robust abstraction of the environment. Such abstractions are considered crucial for improving the controller's learning process. These comparisons aim to find a state representation that is data-efficient yet expressive, helping the controller learn more effectively. Table I summarizes the different state representations implemented.

TABLE I
Overview of different state representations
| Representation | Dimensions | Key Features | Motivation |
| :--- | :--- | :--- | :--- |
| Baseline | 7-D | Basic traffic state | Minimal complexity |
| Expanded | 19-D | Detailed per-lane info | Capture spatial patterns |
| Autoencoder | Variable | Learned compression | Noise reduction |
| K-Planes | 68-D | Fixed transformation | Non-linear features |


1) Baseline Representation: The state $s_{t}$ is defined as:
$$
s_{t}=\left(T_{c}, g_{1}, g_{2}, \ldots, g_{N_{p}}, P, t_{p}, Q\right),
$$
where $T_{c}$ is the current cycle length, $g_{i}$ denotes the green time of phase $i$ for $i=1, \ldots, N_{p}$, where $N_{p}$ denotes the total number of phases (set to 4 phases). $P$ is the index of the current phase, $t_{p}$ is the time remaining in the current phase, and $Q$ is the total queue length across all phases.
2) The Expanded Representation (19-D): The expanded state representation is designed to provide more information for a better understanding of the traffic conditions.
$$
s_{t}=\left[T_{c}, \mathbf{P}, t_{p}, N_{\text {cycles }}, \mathbf{Q}, \Delta \mathbf{Q}, \mathbf{g}\right]
$$
where:
- $T_{c}$ : Normalized time elapsed in the current cycle.
- P: A 4-D one-hot encoding of the active green phase.
- $t_{p}$ : Normalized time elapsed in the current phase.
- $N_{\text {cycles }}$ : Normalized count of completed signal cycles.
- Q: A 4-D vector of normalized maximum queue lengths for each cardinal approach. $Q_{j}=\frac{\text { queue }_{j}}{\text { queue }_{\text {max }}}$.
- $\Delta \mathbf{Q}$ : A 4-D vector of the normalized change in queue length. $\Delta Q_{j}=\frac{\text { queue }_{j, t}-\text { queue }_{j, t-1}}{\text { queue }_{\text {max }}}$.
- g: A 4-D vector of normalized programmed green times for each phase. $g_{i}=\frac{\text { green_time }_{i}}{\text { green_time }_{\text {max }}}$.
Such fixed-state representations are often limited by their inability to reduce noise or capture the most informative features. Hence, autoencoder-based approaches are considered as they can provide compact, denoised representations of the input 19-D state vector while projecting onto more independent axes, overcoming the limitations of fixed state representation.
3) Learned Representations via Autoencoder: An Autoencoder (AE) neural network is used to learn a compressed (or projected) representation of the state space automatically. The objective of the AE is the reconstruction of the 19-D input as accurately as possible. The implemented autoencoder is a standard, feedforward autoencoder.
- Compression (4-D, 8-D, \& 16-D): The 4, 8, and 16dimensional latent spaces are examples of an undercomplete autoencoder, where the latent dimension is smaller than the input dimension. The network is built to learn a compact representation and redundant information is discarded. The objective is to help the network to learn a compressed representation of the input data, capture crucial features, and ignore the noise. Such a representation also helps in data efficiency and better utilization of compute.
- Identity Baseline (19-D): In this configuration, the latent space dimension is equal to the input dimension. The network could potentially learn a simple identity function by simply copying the input to the output without performing significant feature extraction.
- Projection (32-D): The 32-dimensional latent space is an example of an over-complete autoencoder. The input is projected into a higher-dimensional space, which can potentially make the underlying manifold linearly separable and easier for the controller's policy network to handle.

In this method, an autoencoder, comprising an encoder $E$ and a decoder $D$, is used to learn a latent representation $z_{t}$ of the 19-D state $s_{t}$. The input state is mapped to the latent space by the encoder:

$$
z_{t}=E\left(s_{t} ; \theta_{E}\right), \quad \text { where } z_{t} \in \mathbb{R}^{k} .
$$

The state is reconstructed from the latent vector by the decoder:

$$
\hat{s}_{t}=D\left(z_{t} ; \theta_{D}\right) .
$$

The network is trained by minimizing the Mean Squared Error loss function $\mathcal{L}$ over a buffer of collected states $\mathcal{D}$ :

$$
\min _{\theta_{E}, \theta_{D}} \mathcal{L}=\frac{1}{|\mathcal{D}|} \sum_{s \in \mathcal{D}}\left\|s-\hat{s}_{t}\right\|_{2}^{2}
$$

After training, the final observation for the controller is the latent vector $z_{t}$, where the latent dimension $k$ was set to 4,8,16,19 and 32.
a) K-Planes Inspired Fixed Transformation: K-Planes[20] was originally used for efficient representation of radiance fields, which are used to generate novel views of 3D scenes, by converting a d-dimensional input using a set of $\binom{d}{2}$ planes. This is a fixed (non-trainable) non-linear feature transformation that reduces computation costs by using a predefined factorization of the state space. Inspired by the K-planes representation, the paper explores a similar method to abstract the state space. The 19-D input state vector is partitioned into semantic groups, and features are generated by sampling from 2D planes defined within these groups. The 19-D state $s_{t}$ is divided into the following groups:

- Continuous Groups: time $\left(\mathbb{R}^{3}\right)$, queue $\left(\mathbb{R}^{4}\right)$, Change in queue ( $\mathbb{R}^{4}$ ), and green ( $\mathbb{R}^{4}$ ). These groups contain related features like temporal data, queue lengths, change in queues, and green times, respectively.
- Categorical Group: phase $\left(\mathbb{R}^{4}\right)$, the one-hot vector for the active phase. This group is preserved and not transformed.

For each continuous group, the transformation is applied as follows:

1) Plane Decomposition: The group's vector is decomposed into all possible 2D planes, formed by pairs of its features. A group with $d_{g}$ dimensions yields $\binom{d_{g}}{2}$ planes.
2) Grid Sampling: For each plane, the two corresponding feature values are used as coordinates to sample a feature vector $\mathbf{f}_{g, i, j}$ from a fixed, randomly initialized grid using bilinear interpolation.
$$
\mathbf{f}_{g, i, j}=\operatorname{BilinearSample}\left(\Pi_{i, j},\left(v_{g, i}, v_{g, j}\right)\right) .
$$
3) Aggregation: All feature vectors sampled for a group are combined into a single vector $\mathbf{F}_{g}$ using an elementwise product $(\odot)$.
$$
\mathbf{F}_{g}=\bigodot_{(i, j) \in \text { pairs }\left(d_{g}\right)} \mathbf{f}_{g, i, j} .
$$
4) Final Concatenation: The aggregated feature vectors from each continuous group are concatenated with theoriginal categorical 'phase' vector to form the final state $s_{t}^{\prime}$.
$$
s_{t}^{\prime}=\operatorname{Concat}\left(\mathbf{F}_{\text {time }}, \mathbf{F}_{\text {queue }}, \mathbf{F}_{\Delta Q}, \mathbf{F}_{\text {green }}, \mathbf{v}_{\text {phase }}\right) .
$$
This process produces a 68-dimensional feature vector that is passed to the controller.

\section*{B. PPO Algorithm}
In this study, PPO[12] is used as the RL controller for adaptive traffic signal control. PPO optimizes a clipped surrogate objective that encourages improvement while limiting the update step size:
$$
L^{\mathrm{CLIP}}(\theta)=\mathbb{E}_{t}\left[\min \left(r_{t}(\theta) \hat{A}_{t}, \operatorname{clip}\left(r_{t}(\theta), 1-\epsilon, 1+\epsilon\right) \hat{A}_{t}\right)\right],
$$
where
$$
r_{t}(\theta)=\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)},
$$
is the probability ratio between new and old policies, $\hat{A}_{t}$ is the advantage estimate and $\epsilon$ is a small hyperparameter that controls the extent of the policy update.
This clipped objective prevents excessively large policy updates, striking a balance between exploration and stability. PPO has demonstrated strong empirical performance and is widely used in continuous control tasks such as robotic manipulation and traffic signal optimization.

\section*{C. Training Framework}
Our training framework is an iterative interaction loop between the PPO-based Traffic Controller and the SUMO simulation environment, as illustrated in Fig. 1. At each decision point, the controller observes the current state $s(t)$ from the SUMO environment, which represents the current traffic conditions, such as the current signal phase, phase timings, vehicle queue lengths, and the remaining time in the current phase. Based on this state, the controller's policy, $\pi$, selects an action $a(t)$ that determines the green time for the current phase. This action is executed in the SUMO simulator, which models the response of the traffic flow to the actions performed. The environment returns a reward $r(t)$, which provides an estimate of the traffic congestion in terms of queue lengths. The PPO algorithm collects these experience tuples $(s(t), a(t), r(t), s(t+1))$ over multiple steps. This is used by the PPO controller to learn effective policies that maximize reward to minimize traffic congestion. This cycle of observation, action and policy optimization is repeated, allowing the RL controller to learn effective policies.

\section*{VI. EXPERIMENTAL SETUP}
This section details the selected study site, its simulation using the SUMO simulator[19], the implementation of the proposed framework, and the metrics used for evaluation.

\section*{A. Study site description}
This study focuses on an intersection on Puthiyara Road in Kozhikode, a major thoroughfare characterized by high traffic volume, as shown in Fig. 2a. This area is a common connection point for various types of vehicles, including private cars, commercial vehicles, public buses, and taxis. Due to the increasing number of vehicles and the road's capacity, the area is prone to traffic congestion, particularly during peak hours.

![](https://cdn.mathpix.com/cropped/ba587c13-7bf5-4d8b-a36b-a5bc94bff097-06.jpg?height=516&width=814&top_left_y=189&top_left_x=191)
Fig. 2. Overview of the study site and its SUMO traffic simulation environment.

![](https://cdn.mathpix.com/cropped/ba587c13-7bf5-4d8b-a36b-a5bc94bff097-06.jpg?height=1079&width=804&top_left_y=816&top_left_x=198)
Fig. 3. Illustration of intersection configuration: (a) lane-based movement and (b) corresponding signal phasing diagram.

## B. SUMO simulation environment

Fig. 2b shows the study site generated using SUMO traffic simulator[19]. The simulation incorporates a 4-phase signalized intersection with lane-based movements under left-hand traffic conditions as shown in Fig. 3a. It assumes homogeneous traffic and replicates flow patterns based on field data collected from the study site. Each approach has two lanes, one for through and left movement and the other for right movement, with a lane width of 3.1 meters. It is a four phase signal with details as shown in Fig. 3b.

## C. Implementation Details

PPO was implemented for the TSC task using the stable-baselines3 [21] package. PPO is an online, on-

![](https://cdn.mathpix.com/cropped/ba587c13-7bf5-4d8b-a36b-a5bc94bff097-06.jpg?height=513&width=816&top_left_y=191&top_left_x=1109)
Fig. 4. Total Flow of vehicles from the field data collected

TABLE II
Hyperparameters for Training
| Hyperparameter | Value |
| :--- | :--- |
| Learning Rate | 3e-6 |
| Number of Steps | 200 |
| Batch Size | 64 |
| Number of Epochs | 10 |
| Discount Factor | 0.99 |
| Generalized Advantage Estimation weight | 0.95 |
| Clip Range | 0.2 |
| Total Training Timesteps | $100,000 \mathrm{~s}$ |


policy reinforcement learning algorithm. The controller was trained for 100,000 seconds after integration with the SUMO environment. Fig. 4 shows the total flows given to the RL-TSC controller for testing. These flow values are derived from the data collected from the field studies. Table II shows the hyperparameters used in training the RL controller. On an NVIDIA RTX A5000 GPU, the RL algorithms were trained which took about 2 hours to complete 100,000 timesteps for each of the RL algorithms. The autoencoders used for state abstraction were trained separately, which took about 1 hour for training for each.

## D. Evaluation metrics

The total queue length per cycle is used as an evaluation metric to assess the performance of the traffic signal controller. For each approach in the intersection (e.g., North, South,

East, West), the maximum queue length is computed across all lanes belonging to that approach during the cycle. Let $j \in\{1, \ldots, N\}$ denote an approach at the intersection. For each approach $j$, let $\mathcal{L}_{j}$ be the set of lanes belonging to approach $j$, and for each lane $l \in \mathcal{L}_{j}$, let $q_{l}^{\text {max }}$ represent the maximum queue length observed on lane $l$ during the cycle. The total queue length for approach $j$ is computed as the maximum queue length across its lanes:

$$
Q_{j}^{\text {approach }}=\max _{l \in \mathcal{L}_{j}} q_{l}^{\max }
$$

where $Q_{j}^{\text {approach }}$ is the maximum queue observed in the entire approach $j$ during the cycle. The total queue length for the entire cycle is then computed as the sum of maximum queue lengths from all approaches:

$$
Q_{\mathrm{cycle}}=\sum_{j=1}^{N} Q_{j}^{\mathrm{approach}},
$$

where $Q_{\text {cycle }}$ represents the total queue length for the cycle based on per-approach maximum queues.

## VII. BASELINE METHODS

For a proper evaluation of the proposed algorithm, the following state-of-the-art benchmarks have been chosen:

- Dynamic Webster Method: Webster's method [3] is applied dynamically, with signal timings recalculated every 145 seconds based on updated traffic flow conditions, ensuring a fair comparison with adaptive control strategies.
- RESCO (Reinforcement Learning Benchmarks for Traffic Signal Control)[22]: a toolkit for developing and comparing reinforcement learning-based traffic signal controllers using realistic traffic scenarios. It benchmarks DQN ( Deep Q-Network), which employs independent Deep Q-learning controllers for each intersection, utilizing convolutional layers to aggregate data from traffic lanes.
- RL controllers with alternative rewards: to assess the performance of the proposed queue length-based PPO-RL controller, comparisons are made against other RL controllers that are trained using different reward formulations:
    - Delay-Based Reward
    - Pressure-Based Reward
    - Average Speed Reward

These are discussed in detail in the following section.

## A. Dynamic Webster Method

The RL-based TSC is compared with the traditional Webster method [3]. For each traffic flow condition, signal timings are dynamically computed using Webster's formula, providing a meaningful baseline for performance evaluation. The cycle length $C_{o}$ in Webster's method is calculated as:

$$
C_{o}=\frac{1.5 L+5}{1-\sum_{i=1}^{\phi} Y_{i}},
$$

where $C_{o}$ is the optimum cycle length (sec), $L$ is the total lost time per cycle (sec), $Y_{i}$ is the maximum value of the ratios of approach flows to saturation flows for all lane groups using phase $i$ (i.e., $q_{i j} / S_{j}$ ), $\phi$ is the number of signal phases, $q_{i j}$ is the flow on lane group $j$ during phase $i$, and $S_{j}$ is the saturation flow on lane group $j$. Webster's method is applied dynamically with traffic flow updates every 145 seconds to ensure fair comparison with RL-based control. For real-time adaptation, Webster timings are recomputed using moving average flow estimates over the past 15 minutes.

## B. RESCO-DQN

RESCO [22] shows that deep Q networks have been shown to outperform previously reported state-of-the-art algorithms in many cases. Building on this insight, a DQN has been implemented, with state space defined as a matrix of perlane features including an active phase indicator, approaching vehicle count, total wait time, queue length, and the sum of vehicle speeds. The reward function is the negative sum of total waiting time across all lanes, normalized and clipped for stability, as defined by:

$$
R_{t}=\operatorname{clip}\left(\frac{-\sum_{l \in \text { Lanes }^{\text {wait }}}}{\alpha}, R_{\text {min }}, R_{\text {max }}\right),
$$

where $R_{t}$ is the reward at time $t$, wait ${ }_{l}$ is the total wait time in the lane $l, \alpha$ is a normalization factor, and $R_{\text {min }}, R_{\text {max }}$ are the limit of reward clipping.

## C. Alternate Reward Formulations

This section explains the alternative reward formulations that have been used to compare the performance of the proposed queue length-based PPO-RL controller with other RL controllers trained using different optimization objectives.

1) Delay-Based Reward: This reward minimizes the total accumulated delay across all lanes between time steps. It is defined as: The reward based on waiting time is defined as

$$
R_{\text {wait }}(t)=W(t-1)-W(t),
$$

where $W(t)$ is the average accumulated delay across all lanes at time $t$ :

$$
W(t)=\frac{1}{N} \sum_{i=1}^{N} w_{i}(t),
$$

and $R_{\text {wait }}(t)$ denotes the reward at time $t, w_{i}(t)$ is the accumulated delay on lane $i$, and $N$ is the total number of lanes.
2) Pressure-Based Reward: This reward measures traffic pressure, which is defined as the difference between the inflow and outflow of vehicles on each lane, capturing the imbalance between how many vehicles arrive and how many leave at the exact time, indicating a possible build-up or relief of congestion. The objective is to reduce the pressure at intersections by balancing these flows. The reward function is given by:

$$
R_{\text {pressure }}(t)=\sum_{i=1}^{N}\left(q_{i}^{\text {in }}(t)-q_{i}^{\text {out }}(t)\right),
$$

where $q_{i}^{\mathrm{in}}(t)$ is the number of vehicles approaching lane $i$ at time $t, q_{i}^{\text {out }}(t)$ is the number of vehicles leaving lane $i$ at time $t$, and $N$ is the number of lanes.
This is an instantaneous measure. At each instant of time $t$, the difference between the number of vehicles entering and exiting each lane is calculated to determine the pressure.

![](https://cdn.mathpix.com/cropped/ba587c13-7bf5-4d8b-a36b-a5bc94bff097-08.jpg?height=1311&width=1800&top_left_y=189&top_left_x=159)
Fig. 5. Performance evaluation of a PPO controller, configured with various reward functions and state representations, benchmarked against the Dynamic Webster algorithm and RESCO-DQN [22]. Fig. 5a illustrates the testing performance of the trained controllers, plotting the mean total queue length for each cycle; the shaded region represents ±1 standard deviation across five independent runs (trained with different random seeds). Summarizing the aggregate results, Fig. 5b, 5c, and 5d present the phase-wise average queue length as bar charts with error bars (±1 std. dev.) under high, medium, and low traffic flow conditions, respectively.

3) Average Speed Reward: This reward encourages maximizing the average speed of vehicles in the network:

$$
R_{\mathrm{speed}}(t)=\frac{1}{M} \sum_{j=1}^{M} v_{j}(t),
$$

where:

- $v_{j}(t)$ : speed of vehicle $j$ at time $t$
- $M$ : total number of vehicles

## VIII. RESULTS AND ANALYSIS

Fig. 5 shows the comparison of the performance of the proposed queue-based RL algorithms against the benchmarks. From Fig. 5a and Table III, it is evident that the proposed queue-based algorithm demonstrates superior performance in minimizing the total queue length across all phases. The queue-based RL algorithm with 16-D auto-encoder state representation surpasses all the other baselines, including delaybased reward formulation. The delay-based RL controller, average speed-based RL controller, pressure-based RL controller,

TABLE III
Average Total Queue Length per Cycle across 5 Random Seeds
| Algorithm | Average Queue Length per Cycle ↓ (Mean ± Std Dev) |
| :--- | :--- |
| PPO (Queue AE-16D) | $53.01 \pm 9.63$ |
| PPO (Delay) | $54.26 \pm 7.59$ |
| PPO (Speed) | $55.36 \pm 5.76$ |
| PPO (Queue AE-8D) | $57.41 \pm 17.37$ |
| PPO (K-Planes) | $57.56 \pm 6.65$ |
| PPO (Pressure) | $58.57 \pm 5.75$ |
| PPO (Full State) | $58.76 \pm 7.28$ |
| PPO (Queue AE-19D) | $58.94 \pm 9.21$ |
| PPO (Queue AE-32D) | $62.34 \pm 7.28$ |
| PPO (Queue) | $62.38 \pm 4.73$ |
| PPO (Queue AE-4D) | $68.22 \pm 13.03$ |
| RESCO-DQN | $68.37 \pm 15.75$ |
| Dynamic Webster | $74.74 \pm 0$ |


queue-based preliminary state representation, K-planes representation and full state representation and other auto-encoderbased state representation exhibit comparable performance and outperform the dynamic Webster baseline and RESCO-DQN in reducing total queue lengths. The RESCO-DQN algorithm

![](https://cdn.mathpix.com/cropped/ba587c13-7bf5-4d8b-a36b-a5bc94bff097-09.jpg?height=1173&width=1811&top_left_y=223&top_left_x=157)
Fig. 6. Analysis of the Performance of Queue-based PPO-RL algorithm for each phase

TABLE IV
Autoencoder Performance: MSE and Average Queue Length across 5 Random Seeds
| Autoencoder Latent Dimension | MSE↓ Mean | MSE↓ Std Dev | Queue Length per Cycle ↓ (Mean ± Std Dev) |
| :--- | :--- | :--- | :--- |
| 4 | 0.000072 | 0.000011 | $68.22 \pm 13.03$ |
| 8 | 0.000062 | 0.000002 | $57.41 \pm 17.37$ |
| 16 | 0.000063 | 0.000009 | $53.01 \pm 9.63$ |
| 19 | 0.000061 | 0.000004 | $58.94 \pm 9.21$ |
| 32 | 0.000063 | 0.000009 | $62.34 \pm 7.28$ |


shows suboptimal results, as shown by the significantly higher queue lengths.
An analysis of the performance of various autoencoder representations is presented in Table IV. A 16-D latent space autoencoder demonstrated the best performance by minimizing total queue length. In contrast, a 4-D latent space resulted in a high Mean Squared Error (MSE) upon reconstruction, indicating significant information loss and leading to suboptimal performance with high queue lengths. The 16-D autoencoder outperformed 8-D, 19-D, and 32-D representations, suggesting it effectively filtered noise from the state space without overfitting. This optimal compression achieved a superior state space representation. Another key finding, presented in Table III, is the similar performance between the 19-D autoencoder and the full state representation. This result validates the hypothesis that the autoencoder learns an approximation of the identity function.
An analysis of the queue-based PPO-RL controller's performance is presented in Fig. 6, which illustrates the correlation between the green time allocated and the corresponding queue length for each phase. Plots show that the green time of a phase adapts based on the queue observed. A higher queue in a phase means more green time is given to the phase. This could be seen in detail for the critical phases north-south through and left movements, Fig. 6c, and east-west through and left movements, Fig. 6a, where an increase in queue length also observes an increase in the green time allocated, depicting the desired performance of the RL TSC controller. Fig. 7a and Fig. 7b explain the correlation of total queue length and total flow with the total cycle length. Here also, a pattern of increasing cycle length with increasing queue length can be observed. Fig. 5b, Fig. 5c, and Fig. 5d present a comparison of the proposed algorithm with benchmark approaches under high, medium, and low traffic flow conditions, respectively. The north-south through and left movement phase is identified as the most critical, experiencing the highest volumes, followed by the east-west through and left movement phase. The plots clearly show that the queue-based RL approach with 16-D autoencoder representation consistently achieves reduced queue lengths across all phases and flow conditions. Although the dynamic webster design results in reduced queue lengths for the east-west through and left movement phase, it causes

![](https://cdn.mathpix.com/cropped/ba587c13-7bf5-4d8b-a36b-a5bc94bff097-10.jpg?height=537&width=1732&top_left_y=189&top_left_x=189)
Fig. 7. Comparison of total cycle length with (a) total queue length and (b) total flow across different cycle numbers.

increased queue lengths in the north-south through and left phase, contributing to its overall sub-optimal performance. A similar trend of sub-optimal performance is observed in the RESCO-DQN algorithm, where improvement in one phase (north-south through and left) leads to compromise in another (east-west through and left), ultimately reducing overall effectiveness.

## IX. CONCLUSIONS AND FUTURE SCOPE

A Reinforcement Learning-based framework was developed to perform Adaptive Traffic Signal Control with the objective of minimizing total queue lengths. Different state space representations were introduced, such as expanded state space, an autoencoder-based representation, and a novel K-Planes-inspired state representation. Comparative analysis demonstrates that the queue-based PPO controllers utilizing the 16-D autoencoder based state representation, shows superior performance, significantly outperforming the traditional Webster method in reducing queue lengths. Furthermore, the PPO controller trained with a queue length-based reward also surpasses other RL controllers trained with alternative reward formulations, including those optimized for minimizing delay, maximizing average speed, and minimizing pressure. The results highlight the effectiveness of queue length as a reward signal for learning efficient TSC policies. Phase-level analysis revealed that the green time allocation becomes adaptive and correlates with the queue length observed during each cycle; phases with higher queues were assigned longer green times. For future work, systematic testing under heterogeneous traffic conditions and coordination of multiple signals along the corridor can be explored to further evaluate and enhance the performance of the proposed framework.

## References

[1] M. Li, X. Tian, Y. Zhang, K. Xu, and D. Zheng, "A review of visionbased vehicle detection and tracking techniques for intelligent vehicle," in 2015 international conference on intelligent systems research and mechatronics engineering. Atlantis Press, 2015, pp. 402-405.
[2] T. Seo, A. M. Bayen, T. Kusakabe, and Y. Asakura, "Traffic state estimation on highway: A comprehensive survey," Annual reviews in control, vol. 43, pp. 128-151, 2017.
[3] F. V. Webster, "Traffic signal settings," Tech. Rep., 1958.
[4] D. C. Gazis, "Optimum control of a system of oversaturated intersections," Operations Research, vol. 12, no. 6, pp. 815-831, 1964.
[5] P. Koonce et al., "Traffic signal timing manual," United States. Federal Highway Administration, Tech. Rep., 2008.
[6] A. G. Sims and K. W. Dobinson, "The sydney coordinated adaptive traffic (scat) system philosophy and benefits," IEEE Transactions on vehicular technology, vol. 29, no. 2, pp. 130-137, 1980.
[7] P. Hunt, "Split, cycle and offset optimisation tecnique," Traffic Engineering \& Control, pp. 190-192, 1982.
[8] R. S. Sutton, A. G. Barto et al., Reinforcement learning: An introduction. MIT press Cambridge, 1998, vol. 1, no. 1.
[9] B. Abdulhai, R. Pringle, and G. J. Karakoulas, "Reinforcement learning for true adaptive traffic signal control," Journal of Transportation Engineering, vol. 129, no. 3, pp. 278-285, 2003.
[10] M. Roderick, J. MacGlashan, and S. Tellex, "Implementing the deep q-network," arXiv preprint arXiv:1711.07478, 2017.
[11] M. Babaeizadeh, I. Frosio, S. Tyree, J. Clemons, and J. Kautz, "Reinforcement learning through asynchronous advantage actor-critic on a gpu," arXiv preprint arXiv:1611.06256, 2016.
[12] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[13] P. Pinyoanuntapong, M. Lee, and P. Wang, "Delay-optimal traffic engineering through multi-agent reinforcement learning," in IEEE INFO-COM 2019-IEEE Conference on Computer Communications Workshops (INFOCOM WKSHPS). IEEE, 2019, pp. 435-442.
[14] A. Boukerche, D. Zhong, and P. Sun, "A novel reinforcement learningbased cooperative traffic signal system through max-pressure control," IEEE Transactions on Vehicular Technology, vol. 71, no. 2, pp. 1187-1198, 2021.
[15] F. Zhu and S. V. Ukkusuri, "Accounting for dynamic speed limit control in a stochastic traffic environment: A reinforcement learning approach," Transportation research part C: emerging technologies, vol. 41, pp. 30-47, 2014.
[16] H. C. Manual, "Highway capacity manual," Washington, DC, vol. 2, no. 1, p. 1, 2000.
[17] "Irc:sp. guidelines for the design of at grade intersections in rural and urban areas. indian road congress." 1994.
[18] N. H. Gartner, C. J. Messer, and A. Rathi, "Traffic flow theory-a stateof-the-art report: revised monograph on traffic flow theory," 2002.
[19] D. Krajzewicz, "Traffic simulation with sumo-simulation of urban mobility," in Fundamentals of traffic simulation. Springer, 2010, pp. 269-293.
[20] S. Fridovich-Keil, G. Meanti, F. R. Warburg, B. Recht, and A. Kanazawa, "K-planes: Explicit radiance fields in space, time, and appearance," in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2023, pp. 12479-12488.
[21] A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, and N. Dormann, "Stable-baselines3: Reliable reinforcement learning implementations," Journal of machine learning research, vol. 22, no. 268, pp. 1-8, 2021.
[22] J. Ault and G. Sharon, "Reinforcement learning benchmarks for traffic signal control," in Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks, J. Vanschoren and S. Yeung, Eds., vol. 1, 2021.

[^0]:    ${ }^{1}$ Department of Civil Engineering, IIT Madras
    ${ }^{2}$ Wadhwani School of Data Science \& AI, IIT Madras
    ${ }^{3}$ School of Electrical Engineering \& Robotics, QUT, Brisbane, Australia
    ${ }^{4}$ Robert Bosch Centre for Data Science \& AI, IIT Madras
    *Corresponding author: Chayan Banerjee (chayan.banerjee@qut.edu.au)

[^1]:    ${ }^{1}$ https://github.com/AnirudN/RLTSCQ.git

