# A Distributionally Robust Multi-agent Reinforcement Learning Framework for Intelligent Intersection Control 

Shuwei Pei, Joran Borger, Arda Kosay, Bayu Jayawardhana, Muhammed O. Sayin, Saeed Ahmed


#### Abstract

Multi-agent reinforcement learning (MARL) has emerged as a promising approach for traffic signal control. However, standard MARL policies typically optimize for expected returns under nominal conditions, leaving them highly vulnerable to spatial-temporal demand shifts and catastrophic congestion under adverse scenarios. To address this critical limitation, this paper proposes an algorithm-agnostic Distributionally Robust (DR) MARL framework integrating an adaptive Contextual-Bandit Worst-Case Estimator (CB-WCE). Operating on a slower timescale, the CB-WCE co-evolves with the traffic controllers by dynamically generating adversarial demand mixtures during training. This steers the learning process to fortify policies against bottleneck scenarios without requiring modifications to the underlying MARL architectures. The framework is evaluated across value-based, actor-critic, and policy-gradient methods on both a synthetic 5 × 5 grid and a heterogeneous Monaco City network. Empirical results demonstrate that the DR framework prevents unbounded queue growth and profoundly enhances both worst-case robustness and average-case efficiency. Notably, for the Proximal Policy Optimization (PPO) architecture in the Monaco environment, on average, robust retraining reduced the worstcase queue length by 74.39\% and improved the average-case network-wide queue length by $75.45 \%$. Furthermore, the retrained policies exhibit strong zero-shot generalization to unseen traffic distributions, highlighting the framework's scalability and potential for resilient real-world urban deployment.


Index Terms-Reinforcement Learning; Distributionally Robust Optimization; Traffic Signal Control; Intelligent Transportation Systems.

## I. Introduction

Signalized intersections are critical bottlenecks in urban road networks, contributing significantly to travel delays, fuel consumption, and pollutant emissions. Suboptimal signal timing exacerbates congestion, causing economic and environmental impacts [1], while also worsening air quality and associated public health risks [2]. As urbanization and population growth increasingly strain saturated transport infrastructure [3], developing traffic signal control strategies resilient to highly variable and uncertain demand remains a paramount challenge for sustainable urban mobility.

Conventional traffic signal control predominantly relies on fixed-time plans, actuated logic, or rule-based adaptive schemes. Widely deployed systems, such as SCOOT [4] and SCATS [5], adapt cycle lengths and splits using historical data

[^0]![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-01.jpg?height=718&width=868&top_left_y=567&top_left_x=1089)
Fig. 1. Schematic of the proposed DR-MARL training framework for intelligent intersection management. The diagram is adapted and extended from our previous work [9] to reflect the broader set of traffic networks and learning algorithms considered in this paper.

and localized real-time measurements. Although optimizationbased approaches like OPAC [6] and PRODYN [7] formulate signal control as a dynamic programming problem, their computational complexity hinders network-level scalability. Crucially, these traditional and heuristic methods degrade when traffic patterns deviate from nominal assumptions due to incidents, special events, or spatial imbalances. Coping with the inherent stochasticity of urban traffic is notoriously difficult; in dense networks, performance further deteriorates due to complex interactions involving queue spillback and blocking [8].

Reinforcement learning (RL) offers a compelling datadriven alternative, learning optimal policies directly through environmental interaction without explicit traffic models [10]. While deep RL has substantially outperformed fixed-time control at isolated intersections [11], scaling to network levels typically requires multi-agent reinforcement learning (MARL). In MARL, decentralized agents control individual intersections using local observations and neighborhood communications, demonstrating promising coordination on complex road networks [12]. However, a critical limitation persists: most existing MARL controllers are trained on nominal demand distributions and optimize solely for expected return [13]. Consequently, they overfit to average-case scenarios and lack resilience against distributional shifts.

From an operational perspective, optimizing average per-
formance alone is insufficient; traffic authorities prioritize travel time reliability under adverse conditions, such as extreme congestion or disrupted flows, where the predictability of the system is as critical as its efficiency [14]. Standard RL formulations lack explicit tail-performance guarantees, necessitating robust objectives [15]. While distributionally robust optimization (DRO) has succeeded in standard machine learning domains [15], [16], its application to complex MARL traffic signal control remains unexplored.

Our recent work in [9], a precursor to this paper, introduced a distributionally robust multi-agent reinforcement learning (DR-MARL) framework for localized traffic grids by employing a contextual-bandit worst-case estimator (CB-WCE) [17] that adaptively reweights traffic scenarios during training ${ }^{1}$. As shown in Fig. 1, this estimator actively steers existing MARL controllers toward improved worstcase performance without altering their underlying policy architectures. However, that work was constrained to smallscale environments and limited algorithmic testing, leaving its scalability and general applicability an open question. In this present work, we extend our previous results in [9] as follows. Firstly, we do not keep the estimator fixed during retraining (as shown later in Algorithm 1 in section IV): because the identity of the "worst" scenario can change as the controller improves, the CB-WCE continues to update so that it tracks the evolving worst-case conditions induced by the multi-agent policy. Secondly, this study significantly scales the methodology to complex environments, including an expanded 5 × 5 synthetic grid and the real-world Monaco Traffic network (MoST) [18]. Finally, we demonstrate the framework's generality across multiple MARL paradigms: Independent Advantage Actor-Critic (IA2C) [19], Multi-Agent Advantage Actor-Critic (MA2C) [19], Proximal Policy Optimization (PPO) [20], and Independent Q-Learning with Linear Regression (IQL-LR) [21].

The main contributions of this work are summarized as follows:

1) We implement a CB-WCE that co-evolves with a MARL traffic controller by adaptively reweighting demand scenarios during their simultaneous training, enabling distributionally robust learning under demand uncertainty.
2) We demonstrate that the implemented CB-WCE framework is algorithm-agnostic and can be seamlessly integrated with existing RL traffic signal controllers across value-based, actor-critic, and policy-based methods, without requiring modifications to their architectures. Beyond synthetic 5 × 5 grids, we validate its scalability using the heterogeneous Monaco network, proving its efficacy in the real-world.
3) Through extensive simulations, we show that retraining existing MARL controllers using the CB-WCE improves worst-case performance across demand scenarios while enhancing average-case performance. In particular, for the PPO architecture in the Monaco environment, robust retraining reduced the worst-case queue length

[^1]by 74.39\% and improved the average-case networkwide queue length by 75.45\%. Notably, the framework exhibits robust zero-shot generalization, maintaining improvement under unseen demand distributions without requiring additional fine-tuning.
The rest of the paper is organized as follows. Section II surveys the current state of MARL for traffic systems and robustness techniques. Section III provides the mathematical problem formulation and baseline descriptions, while Section IV provides a methodology of CB-WCE framework. We describe our experimental environment and training protocols in Section V. In Section VI, we evaluate the framework's performance across synthetic and real-city benchmarks. Finally, we conclude in Section VII with contributions and future research.

## II. Related Work

RL has been extensively applied to traffic signal control, transitioning from isolated intersection management to largescale, coordinated network operations. In this section, we review the evolution of MARL for traffic control and discuss recent advances in robust and DR-RL that motivate our proposed framework.

## A. MARL for Traffic Controller: Single and Multi-Agent

This section traces the progression of deep reinforcement learning for traffic signal control from isolated-intersection controllers to multi-agent coordination across road networks.

1) Deep RL at Isolated Intersections: Early applications of deep RL to traffic signal control focused on isolated intersections, leveraging deep neural networks to process highdimensional state representations. The work in [22] introduced a Deep Q-Network (DQN) controller evaluated in high-fidelity simulation environments, using a Convolutional Neural Network (CNN)-based encoding of approaching traffic. Similarly, both value-based and policy-gradient methods using visual state representations are explored in [23]. Subsequently, an image-like state formulation, IntelliLight, is proposed in [24], capturing lane occupancy, waiting time, and phase context to determine optimal phase switching. While highly effective locally, these single-agent formulations struggle with networkwide coordination and the non-stationarity induced by neighboring intersections.
2) Multi-Agent Coordination: To achieve scalable networklevel control, the field shifted toward MARL, often leveraging actor-critic architectures to stabilize learning across multiple intersections. Initial efforts demonstrated that decentralized agents relying on local observations could implicitly coordinate across arterial networks [25]. With the maturation of deep RL, explicit coordination mechanisms were introduced. In this context, a decentralized DQN-based controller, PressLight, was proposed in [26], utilizing pressure-based traffic features for stability. Building on spatial dependencies, CoLight, proposed in [27], utilized graph attention networks to model interactions at intersections, while traffic control using message passing was formulated in [12]. Furthermore, a scalable deep MARL framework was introduced in [19] using local queue,
waiting-time, and phase-timer observations alongside spatial discounting, setting a strong benchmark for grid networks.

Despite sophisticated coordination mechanisms, these MARL approaches typically optimize for expected returns under static, nominal demand distributions. Consequently, they are highly sensitive to traffic-demand variability and often suffer severe performance degradation under unseen or adversarial demand shifts [28], [29]. In addition, brute-force attempts to train across all possible traffic states demand impractical amounts of computational resources, hindering real-world deployment. This operational gap emphasizes the need for training paradigms that can efficiently enhance the resilience of MARL traffic controllers against distributional shifts in demand.

## B. Distributionally Robust RL in Traffic Controller

This section reviews robustness-oriented reinforcement learning approaches for traffic signal control.

1) Robust Reinforcement Learning under Uncertainty: To address performance degradation under shifting environment dynamics, robustness in RL has traditionally been framed through robust Markov decision processes (MDPs) and risksensitive objectives [30]. In this context, the work of [31] provides an extensive survey of the safe and robust RL landscape. Early robust MDP formulations sought policies optimized against worst-case transition or reward uncertainties [32], [33], while risk-sensitive methods focused on variancerelated criteria [34]. In continuous control and deep RL, domain randomization, adversarial perturbations [35], and worsttrajectory sampling [36] are frequently used to bias training toward difficult environments.

Recently, these concepts have begun to permeate traffic signal control. For instance, [13] proposed adversarial regularization to enforce policy Lipschitz continuity, stabilizing MARL traffic controllers against state perturbations. Similarly, the work in [37] incorporated belief-space optimization and explicit safety constraints to handle partial observability. However, these methods primarily focus on robustness to state perturbations or sensor noise rather than addressing macroeconomic distributional shifts in traffic demand, which fundamentally alter the underlying environment dynamics and require a different robustness paradigm.
2) Distributionally Robust Optimization: An alternative to adversarial noise injection is DRO, which adaptively controls the emphasis placed on different contexts or subpopulations during training [38]. Contextual-bandit formulations treat distinct environment configurations as inducing stochastic returns, allocating samples to optimize a robustness objective [39]-[41]. This aligns closely with Group DRO, which improves worst-group performance by dynamically upweighting underperforming scenarios [15], [16], while online algorithms for Distributionally Robust Markov Games (DRMGs) handle model uncertainties without prior offline data [42].

Extending this to MARL, recent work by [17] demonstrates that treating environmental variations as contexts and reweighting adverse instances during training can substantially elevate worst-case returns without compromising average performance in Amazon warehouse dispatching. However, to the best of the authors' knowledge, in the domain of traffic signal control, the explicit integration of dynamic traffic demand distributions to optimize robust RL policies remains unexplored.

Motivated by these findings, our work bridges the gap between structured traffic demand and DR-RL. By treating distinct traffic demand regimes as contexts, we adopt a CB-WCE that adaptively samples difficult traffic conditions, seamlessly grafting distributional robustness onto established MARL traffic controllers.

## III. MARL Based Traffic Signal Control

This section introduces the traffic-signal control problem and the baseline learning algorithms evaluated in this work. We first formulate network-wide signal control as a MARL problem, specifying the environment dynamics, agent observations, action space with safety constraints, and reward structure. This problem formulation is shared across all methods considered. We model network-wide traffic signal control as a MARL problem on urban road networks simulated in SUMO [43]. It is instantiated on two distinct networks: a synthetic 5 × 5 grid and a real-world subarea of Monaco City [18]. We model each signalized intersection as a single learning agent. Let $\mathcal{I}:=\{1, \ldots,|\mathcal{I}|\}$ denote the set of controlled junctions, and let $t \in\{0, \ldots, H-1\}$ index discrete decision steps, at which signal actions are updated every $\Delta t$ seconds, within an episode of length $H$.

## A. Action Space

Traffic signal control is formulated using discrete, finite action spaces that specify which groups of vehicle movements are granted right-of-way at each decision step. At decision step $t$, the agent controlling intersection $i$ selects a signal phase $a_{t}^{i}$ from a predefined set of mutually exclusive and conflict-free phases. In the synthetic $5 \times 5$ grid network, all intersections share an identical geometry and phase design, resulting in a common action space $\mathcal{A}^{i}=\{0,1,2,3,4\}$ for all agents $i \in \mathcal{I}$. By contrast, in the Monaco city network, intersection geometries and permitted turning movements vary, and each intersection $i$ therefore operates on its own individual action space $\mathcal{A}^{i}=\left\{0,1, \ldots,\left|\mathcal{P}^{i}\right|-1\right\}$, where $\mathcal{P}_{i}$ denotes the set of feasible signal phases defined by the local layout. Thus, at any time step $t$, the action taken by intersection $i$ is drawn from its specific action space, $a_{t}^{i}$.

In both environments, an action determines which vehicle movements receive right-of-way during the subsequent control interval, while all incompatible movements remain red. Signal timing constraints and safety protocols are intrinsically managed by the simulation environment and remain exogenous to the learning process. In this framework, actions are executed over a fixed control interval of $\Delta t=5 \mathrm{~s}$. While recent literature, such as [44], utilizes a longer interval of $\Delta t=10 \mathrm{~s}$ with a yellow phase of $t_{y}=5 \mathrm{~s}$, this study adopts a reduced $\Delta t=5 \mathrm{~s}$ and a clearance sequence (comprising yellow and all-red intervals) of 2 s . This parameterization was selected to enhance the temporal resolution of the control policy, thereby increasing the system's adaptiveness to rapid fluctuations in traffic flow.

TABLE I
Observation design for each controller and network.
| Controller | Local observation |  | Neighbor information |
| :--- | :--- | :--- | :--- |
|  | 5 × 5 Grid | Monaco |  |
| IA2C | wave + wait | wave | wave |
| MA2C | wave + wait | wave | wave + policy |
| IQL-LR | wave + wait | wave | wave |
| PPO | wave + wait | wave | wave |


## B. State Space

To capture local traffic dynamics, agents rely on compact lane-level measurements. Following [19], the primary observation includes two features: wave (the number of approaching vehicles per incoming lane) and wait (the cumulative delay of the lead vehicle). For real-world application, both metrics can be derived from data collected by on-road sensing units.

Formally, the base local observation for intersection $i$ at decision step $t$ is:

$$
\left\{\text { wave }_{t}[l], \text { wait }_{t}[l]\right\}_{l \in \mathcal{L}_{i}},
$$

where $\mathcal{L}_{i}$ is the set of incoming lanes at intersection $i$. This full feature set is used in the synthetic 5 × 5 grid network. For the Monaco city network, to mitigate observation noise and improve learning stability under heterogeneous intersection geometries, the state is simplified to exclude the wait feature.

To mitigate partial observability and non-stationarity in decentralized multi-agent settings, baseline controllers augment this local observation with neighbor information. Specifically, IQL-LR, PPO, and IA2C incorporate the wave features of immediate neighbors. MA2C further integrates spatially discounted neighboring states and low-dimensional policy fingerprints (recent action probabilities of adjacent agents). Table I summarizes the observation components for each controller.

Let $\mathbf{o}_{t}:=\left\{o_{t}^{i}\right\}_{i \in \mathcal{I}}$ denote the global joint traffic state and $\mathbf{a}_{t}:=\left\{a_{t}^{i}\right\}_{i \in \mathcal{I}}$, the joint action across all intersections. The environment follows a Markovian transition process:

$$
\mathbf{o}_{t+1} \sim P_{\mathrm{env}}\left(\cdot \mid \mathbf{o}_{t}, \mathbf{a}_{t}\right),
$$

where the transition kernel $P_{\text {env }}$ is governed by SUMO's microscopic vehicle dynamics and the executed signal phases over the control interval $\Delta t$.

## C. Reward

The reward function is formulated to be locally measurable and spatially decomposable, allowing for decentralized credit assignment. At each decision step $t$, every agent $i \in \mathcal{I}$ receives a post-decision signal $r_{t}^{i}$ that penalizes the congestion and delay accumulated on its incoming lanes during the control interval $\Delta t$.

For the synthetic 5 × 5 grid, we define the reward as a weighted sum of spatial and temporal penalties:

$$
r_{t}^{i}=-\sum_{l \in \mathcal{L}_{i}}\left(\text { queue }_{t+\Delta t}[l]+a \cdot \text { wait }_{t+\Delta t}[l]\right)
$$

Here, queue ${ }_{t+\Delta t}[l]$ represents the lane's queue length in vehicles, and wait ${ }_{t+\Delta t}[l]$ denotes the cumulative waiting time in seconds, both measured immediately following the control interval $\Delta t$. The intuition behind this dual-objective reward is to balance network-wide throughput with individual vehicle fairness: penalizing the queue length discourages spatial spillback, while the waiting time penalty prevents phase starvation where a small number of vehicles are delayed indefinitely. The coefficient is set to $a=0.2$. This specific value is selected to balance the scale difference between the discrete vehicle count and the continuous temporal delay, effectively penalizing longstanding vehicles to prevent localized gridlock.

In the heterogeneous Monaco City network, the reward is simplified to strictly penalize queue length:

$$
r_{t}^{i}=-\sum_{l \in \mathcal{L}_{i}} \text { queue }_{t+\Delta t}[l] .
$$

This simplification is motivated by the irregular topology of the real-world network. Incorporating waiting times in such asymmetric environments often introduces excessive reward variance due to the varying lengths and capacities of the links, which can destabilize multi-agent coordination. By isolating queueing as the primary penalty, the framework prioritizes the clearing of critical bottlenecks to maintain systemic stability.

In both environments, these post-decision rewards explicitly map the selected signal phase to its direct impact on subsequent traffic conditions.

## D. Baseline MARL Algorithms

Following the benchmark established by [19], we use IA2C, MA2C, PPO, and IQL-LR as our baseline controllers [19]-[21]. To ensure diverse function approximation mechanisms, IA2C, MA2C, and PPO utilize deep neural networks, whereas IQL-LR employs linear regression. Because these four algorithms span value-based, policy-based, and actor-critic methods, they provide a comprehensive testbed to evaluate whether our distributionally robust framework can yield consistent improvements. Each algorithm uses a experience replay buffer to store observed transitions, and updates are performed using mini-batches sampled from this buffer.

## IV. Distributionally Robust MARL for Traffic Signal Control

Rather than optimizing for a single nominal pattern, we seek policies resilient across a finite set of representative scenarios. To achieve this, CB-WCE adaptively samples challenging demand mixtures during training, enhancing worstcase robustness, while preserving average performance. This section presents a DR training framework for network-level traffic signal control under heterogeneous demand.

## A. Distributionally Robust Performance Objective

Traffic-signal control policies deployed in practice face substantial demand variability due to time-of-day effects, incidents, and routing shifts. Rather than optimizing under a single nominal demand distribution, we consider a finite set

```
Algorithm 1: Distributionally Robust MARL via
Contextual-Bandit Worst-Case Estimator
    Input: Demand profiles \(\left\{\lambda^{(k)}\right\}_{k \in \mathcal{K}}\); Initial traffic
        policies \(\left\{\pi_{\theta_{0}^{i}}\right\}_{i \in \mathcal{I}}\); Initial estimator \(\mu_{\psi_{0}}\); Step
        size \(\Delta t\); window length \(T_{\text {win }}\); Windows per
        episode \(H_{\mathrm{W}}\); Learning rates \(l_{\theta}, l_{\psi}\); Total
        episodes \(N_{\text {rollout }}\)
    Output: Robust traffic policies \(\left\{\pi_{\theta^{i *}}\right\}_{i \in \mathcal{I}}\); Optimized
            estimator \(\mu_{\psi^{*}}\)
    Initialize estimator replay buffer \(\mathcal{D}_{\psi} \leftarrow \emptyset\);
    Initialize estimator parameters \(\psi \leftarrow \psi_{0}\);
    for intersection \(i \in \mathcal{I}\) do
        Initialize controller replay buffer \(\mathcal{D}_{\theta}^{i} \leftarrow \emptyset\);
        Initialize policy parameters \(\theta^{i} \leftarrow \theta_{0}^{i}\);
    for episode \(k=1, \ldots, N_{\text {rollout }}\) do
        Reset environment and initialize estimator state \(s_{0}\);
        for window \(\tau=1, \ldots, H_{\mathrm{W}}\) do
            // Train Contextual-Bandit Worst-Case Estimator
            Update estimator observation \(s_{\tau}\);
            Sample demand weights \(w_{\tau} \sim \mu_{\psi}\left(\cdot \mid s_{\tau}\right)\);
            Construct mixed demand \(\lambda_{\tau}=\sum_{k \in \mathcal{K}} w_{\tau, k} \lambda^{(k)}\);
            Initialize window reward \(r_{\tau}^{\mathrm{CB}} \leftarrow 0\);
            // Train Traffic Controllers under Adversarial Demand
            for step \(t=1, \ldots, T_{\text {win }}\) do
                for intersection \(i \in \mathcal{I}\) do
                    Observe local state \(o_{t}^{i}\);
                    Sample local action \(a_{t}^{i} \sim \pi_{\theta^{i}}\left(\cdot \mid o_{t}^{i}\right)\);
                Construct joint action \(A_{t}=\left\{a_{t}^{i}\right\}_{i \in \mathcal{I}}\);
                Execute safe joint action \(A_{t}\) for \(\Delta t\);
                for intersection \(i \in \mathcal{I}\) do
                    Obtain \(r_{t}^{i}\) and next observation \(o_{t+1}^{i}\);
                    \(\mathcal{D}_{\theta}^{i} \leftarrow \mathcal{D}_{\theta}^{i} \cup\left\{\left(o_{t}^{i}, a_{t}^{i}, r_{t}^{i}, o_{t+1}^{i}\right)\right\} ;\)
                Update cumulative estimator reward \(r_{\tau}^{\mathrm{CB}}\);
            Observe next estimator state \(s_{\tau+1}\);
            \(\mathcal{D}_{\psi} \leftarrow \mathcal{D}_{\psi} \cup\left\{\left(s_{\tau}, w_{\tau}, r_{\tau}^{\mathrm{CB}}, s_{\tau+1}\right)\right\} ;\)
            // MARL Traffic signal Policy Update
            for intersection \(i \in \mathcal{I}\) do
                Sample mini-batch \(B_{\theta}^{i} \sim \mathcal{D}_{\theta}^{i}\);
                \(\theta^{i} \leftarrow \theta^{i}+l_{\theta} \nabla_{\theta^{i}} J_{\text {MARL }}\left(\theta^{i} ; B_{\theta}^{i}\right) ;\)
        // Estimator Update
        Sample mini-batch \(B_{\psi} \sim \mathcal{D}_{\psi}\);
        \(\psi \leftarrow \psi+l_{\psi} \nabla_{\psi} J_{\mathrm{CB}}\left(\psi ; B_{\psi}\right) ;\)
    return \(\left\{\pi_{\theta^{i} *} \leftarrow \pi_{\theta^{i}}\right\}_{i \in \mathcal{I}}, \mu_{\psi^{*}} \leftarrow \mu_{\psi}\);
```

of representative scenarios $\mathcal{K}=\{1, \ldots, K\}$. Each scenario encodes a distinct traffic context (e.g., peak hours or spatial imbalances) obtained via synthetic generation, as detailed in Section V-B.

Let $\theta$ denote the parameter vector governing the multiagent policy $\pi_{\theta}$. For a fixed policy parameterized by $\theta$ and a given traffic demand scenario $k \in \mathcal{K}$, the scenario-conditioned expected return is defined as: $J_{k}(\theta)=\mathbb{E}\left[R(\tau) \mid k, \pi_{\theta}\right]$, where $\tau$ denotes a rollout trajectory and $R(\tau)$ is the cumulative reward (formulated as a negative proxy for delay). System performance across these scenarios is summarized by average and worst-case criteria:

$$
J_{\text {avg }}(\theta)=\frac{1}{K} \sum_{k \in \mathcal{K}} J_{k}(\theta), \quad J_{\text {worst }}(\theta)=\min _{k \in \mathcal{K}} J_{k}(\theta) .
$$

Standard MARL typically maximizes expected returns over a fixed sampling distribution. Consequently, controllers often overfit to frequently sampled regimes and degrade substantially under challenging or underrepresented scenarios [29]. To mitigate this, we formulate a finite-support DR objective. Our goal is to maximize $J_{\text {worst }}(\theta)$ to guard against the most adverse scenario, while preserving a strong $J_{\text {avg }}(\theta)$ to avoid conservative, inefficient behavior.

To achieve this balance, we introduce an adaptive training mechanism that dynamically shifts sampling emphasis toward scenarios where the current policy underperforms. The following section presents the CB-WCE used to produce these adaptive weights and couple them with MARL retraining.

## B. Contextual-Bandit Worst-Case Estimator

To improve the worst-case performance defined in (5), we adopt a CB-WCE that operates on a slower timescale than the traffic-signal controllers. The CB-WCE acts as an adversary: given a fixed signal-control policy $\pi_{\theta}$, it selects traffic-demand patterns that maximize network-wide congestion, thereby biasing subsequent updates of $\pi_{\theta}$ toward challenging conditions. Unlike the signal-control agents which actuate every step $\Delta t$ seconds, the CB-WCE updates at a window-level timescale, acting once per traffic window of fixed duration $T_{\text {win }}$.

1) Observation: At the end of each window $\tau$, the recent network evolution is compressed into a fixed-format feature vector $s_{\tau} \in \mathbb{R}^{2|\mathcal{I}|}$. For each intersection $i \in \mathcal{I}, s_{\tau}$ concatenates two aggregated scalars computed over the preceding window: the average speed and the average density. ${ }^{2}$ Stacking these per-intersection features provides a compact, scale-agnostic snapshot of emerging congestion.

To effectively extract spatial dependencies from this snapshot, the CB-WCE's neural network architecture is tailored to the underlying road topology. For the structurally homogeneous 5 × 5 grid, the feature vector is reshaped into a twodimensional spatial matrix and processed using a CNN [45] to capture localized congestion patterns. In contrast, for the highly irregular and heterogeneous topology of the Monaco city network, we represent the intersections as nodes in a graph and process the feature vector $s_{\tau}$ utilizing a Graph Convolutional Network (GCN) [46] to model complex, nonEuclidean spatial correlations.
2) Action: Based on $s_{\tau}$, the CB-WCE outputs a probability distribution over the scenario set

$$
w_{\tau} \in \Delta^{K}=\left\{w \in \mathbb{R}_{\geq 0}^{K} \mid \sum_{k=1}^{K} w_{k}=1\right\}
$$

[^2]with one component $w_{\tau, k}$ per traffic-demand scenario $k \in \mathcal{K}$. In our implementation, $w_{\tau}$ is produced by a neural network policy utilizing a softmax activation to enforce the simplex constraint.

These selected weights parameterize the demand used during the next traffic window of length $T_{\text {win }}$ by forming a convex combination of scenario-specific demand descriptors. Denoting $\left\{\lambda^{(k)}\right\}_{k \in \mathcal{K}}$ as the base demand parameters for each scenario, the resulting mixed demand is

$$
\lambda_{\operatorname{mix}}\left(w_{\tau}\right)=\sum_{k \in \mathcal{K}} w_{\tau, k} \lambda^{(k)}
$$

This mixed demand is instantiated in the simulator and held constant for the duration of the subsequent window, after which the CB-WCE receives a new observation and repeats the cycle.
3) Reward: During the ensuing window of length $T_{\text {win }}$ under demand $\lambda_{\text {mix }}\left(w_{\tau}\right)$, the traffic-signal controller executes its standard (faster) control loop. The CB-WCE subsequently receives a scalar congestion reward reflecting the severity of the induced traffic conditions. We use the network-wide cumulative waiting time:

$$
r_{\tau}^{\mathrm{CB}}=\sum_{t=1}^{T_{\text {win }}} \sum_{v \in \mathcal{V}_{t}} \text { wait_time }_{v}(t)
$$

where $\mathcal{V}_{t}$ is the set of vehicles present at time $t$, and wait_time ${ }_{v}(t)$ denotes vehicle $v$ 's waiting-time contribution at time $t$. The CB-WCE is trained to maximize $r_{\tau}^{\mathrm{CB}}$ to synthesize "hard" scenarios, directly counteracting the trafficsignal controller's objective to minimize delay.

Parameterized by a stochastic policy $\mu_{\psi}(w \mid s)$, the CB-WCE is trained using window-level experience tuples $\left(s_{\tau}, w_{\tau}, r_{\tau}^{\mathrm{CB}}, s_{\tau+1}\right)$ stored in a replay buffer $\mathcal{D}_{\psi}$, as shown in Algorithm 1. While the controller parameters $\theta_{0}$ are fixed during this stage, $\psi$ is updated via a REINFORCE-style contextual-bandit objective. For a mini-batch $B$ sampled from $\mathcal{D}_{\psi}$, we maximize

$$
J_{\mathrm{CB}}(\psi ; B):=\frac{1}{|B|} \sum_{\left(s_{\tau}, w_{\tau}, r_{\tau}^{\mathrm{CB}}, s_{\tau+1}\right) \in B} r_{\tau}^{\mathrm{CB}} \log \mu_{\psi}\left(w_{\tau} \mid s_{\tau}\right),
$$

and apply stochastic gradient ascent,

$$
\psi \leftarrow \psi+l_{\psi} \nabla_{\psi} J_{\mathrm{CB}}(\psi ; B) .
$$

This yields a trained estimator policy $\mu_{\psi^{*}}$ that effectively prioritizes scenario mixtures inducing maximum delay.

## C. Distributionally Robust MARL via CB-WCE

We now describe how the CB-WCE is coupled to MARL training to obtain a DR controller. Starting from a baseline signal-control policy $\pi_{\theta_{0}}$ trained under the nominal demand setting (Section V-B), the CB-WCE provides an online mechanism to emphasize traffic-demand scenarios that are currently difficult for the controller. In contrast to our previous work [9], as shown in Algorithm 1, we do not keep the estimator fixed during retraining: because the identity of the "worst" scenario can change as the controller improves, the CB-WCE continues to update so that it tracks the evolving worst-case conditions induced by $\pi_{\theta}$.

Training proceeds on two interacting time scales. Each episode is divided into traffic windows of duration $T_{\text {win }}$. At the start of window $\tau$, the CB-WCE observes the windowlevel state summary $s_{\tau}$ (Section IV-B1) and samples scenario weights $w_{\tau} \sim \mu_{\psi}\left(\cdot \mid s_{\tau}\right)$, which define the mixed demand $\lambda_{\text {mix }}\left(w_{\tau}\right)$ applied for the upcoming window. Within the window, the traffic-signal controller executes its standard control loop at interval $T_{\text {ctrl }}$, collecting the usual per-step rewards and transitions. At the end of the window, we compute the CB-WCE reward $r_{\tau}^{\mathrm{CB}}$ (Section IV-B3) and the next CB-WCE observation $s_{\tau+1}$, and store the tuple $\left(s_{\tau}, w_{\tau}, r_{\tau}^{\mathrm{CB}}, s_{\tau+1}\right)$ in $\mathcal{D}_{\psi}$. Over the full episode, the controller experience is stored in $\mathcal{D}_{\theta}$ and used to update $\theta$ with the same MARL objective as in the baseline (Section III-D).

The key difference from standard training is that sampling is performed under an adaptive mixture distribution: the CB-WCE is repeatedly updated (via the contextual-bandit objective in Section IV-B3) to assign higher probability to scenario mixtures that yield high delay under the current controller $\pi_{\theta}$. Consequently, the controller is trained on a continually refreshed set of hard demand patterns, which biases learning toward improving worst-case performance while still allowing generalization across the scenario set.

## V. Experimental Setup

This section describes the demand-generation procedures, training protocol, and evaluation methodology used to quantify the effect of worst-case demand training. We evaluate each trained controller under the same set of demand-group scenarios and report standard network-level performance metrics. ${ }^{3}$

## A. Network

In the experiment, it is instantiated on two distinct networks: a synthetic 5 × 5 urban grid and a real-world traffic network derived from a subarea of Monaco City [18].

1) Synthetic 5 × 5 Grid: The synthetic grid, shown in Fig. 2, comprises 25 signalized intersections arranged in a regular lattice. This grid is a common benchmark for studying coordination under identical local control logic [12], [19].
2) Monaco City Network.: The Monaco benchmark, shown in Fig. 3 is a real-world road network extracted from a central district of Monaco [18]. It comprises 30 signalized intersections connected by links with varying lengths, lane counts, speed limits, and turning configurations. To facilitate analysis, the map is partitioned into distinct directional groups based on the relative distances between locations. In contrast to the homogeneous grid, intersections in Monaco differ substantially in topology and feasible phase sets, resulting in heterogeneous local action spaces and non-uniform interaction patterns.
[^3]![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-07.jpg?height=533&width=533&top_left_y=193&top_left_x=342)
Fig. 2. Synthetic 5 × 5 grid network, with an example intersection shown in the middle. Horizontal approaches have two lanes (one left-turn and one shared through/right) with a speed limit of 20 m/s, while vertical approaches have a single mixed lane with a speed limit of 11 m/s. The grid's regular structure allows for controlled experiments on coordination under homogeneous local control logic.

![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-07.jpg?height=595&width=621&top_left_y=1042&top_left_x=294)
Fig. 3. Monaco traffic network with controller locations overlaid by directional classification glyphs. Each glyph is a marker in which the filled outer sectors indicate the assigned directional classes (N, NE, E, SE, S, SW, W, NW), the filled inner circle denotes membership in the center group, and the red outer ring indicates the periphery class; multiple filled sectors indicate multi-directional assignment for the same controller.

## B. Demand groups

We define a finite set of $K=11$ synthetic demand groups, each specifying a distinct origin-destination (OD) inflow pattern on the network boundaries to represent qualitatively diverse traffic scenarios. In total, across the $K=11$ training demand groups, indexed as $k \in\{1, \ldots, 11\}$, this set encompasses directional corridor flows (e.g., north-south and east-west), diagonal flows, center-focused loading (peripheryto-center and center-to-periphery), and a uniform demand distribution. We apply these scenarios to two distinct networks.

For the 5 × 5 grid network in Fig. 2, dominant directional flows are assigned an intensity of approximately 2000 veh/h, yielding a total network demand of roughly 3000 veh/h per scenario when combined with secondary background traffic. For the Monaco City benchmark (see Fig. 3), the network is partitioned into distinct spatial and directional groups based on relative distances. Following the dataset established in [18], the total demand is maintained at a baseline of approximately 2383.3 veh/h, but is systematically redistributed to reflect our variable OD patterns. During the simulation, vehicle departures are generated stochastically to preserve the macroscopic OD structure while ensuring that individual episodes differ in their microscopic vehicle realizations.

1) Baseline training demand: For baseline training, each episode cycles through all $K$ demand groups once. Within each window exactly one demand group is active, so that every episode exposes the controller to the full scenario family.
2) Demand for robust retraining: During robust retraining, the demand groups remain unchanged but the sequence of groups is no longer fixed. Instead, the CB-WCE selects mixture weights over the $K$ demand groups at the window time scale. Let $\mathbf{w}_{\tau} \in \Delta^{K-1}$ denote the weight vector produced by the CB-WCE at demand window $\tau$. The applied demand is then given by the convex combination, as shown in Eq. (7). By adaptively shifting probability mass toward demand groups that induce poor performance for the current controller, the CB-WCE biases training toward challenging traffic conditions while preserving the underlying scenario family.

## C. Training Protocol

The framework evaluates $K=11$ distinct demand groups. Each group is active for a demand window of $T_{\text {win }}=600 \mathrm{~s}(10$ minutes). This duration is explicitly selected to emulate realworld traffic dynamics, operating under the practical assumption that a specific macroscopic traffic demand distribution typically persists for 10 minutes before undergoing a temporal shift. Consequently, the total duration of a single simulation episode is $H=6600 \mathrm{~s}$. Within these windows, a fixed control interval of $\Delta t=5 \mathrm{~s}$ is maintained.

1) Phase I: Baseline Training: Baseline MARL controllers (IA2C, MA2C, IQL-LR, PPO) are trained for $10^{6}$ environment steps under a deterministic schedule. Each episode cycles sequentially through all $K=11$ predefined demand groups exactly once, yielding converged policies optimized for averagecase returns.
2) Phase II: CB-WCE Initialization: With MARL parameters temporarily frozen, the CB-WCE is trained to exploit baseline vulnerabilities. Updating at the $T_{\text {win }}=600 \mathrm{~s}$ timescale, the CB-WCE learns a policy $\mu_{\psi}(w \mid s)$ that outputs a probability distribution over the $K$ demand groups for 500 episodes. Each simulation episode is $H=6600 \mathrm{~s}$, including $K=11$ predefined demand groups. By maximizing network congestion, it generates adversarial demand mixtures tailored to the controllers' weaknesses.
3) Phase III: Robust Retraining: MARL controllers are initialized with their Phase I parameters and co-evolved with the CB-WCE for 1,000 episodes. Instead of a fixed schedule, traffic demand is dynamically constructed every $T_{\text {win }}=600 \mathrm{~s}$ using the adaptive mixtures sampled by the CB-WCE. Each simulation episode is $H=6600 \mathrm{~s}$. The controllers update to minimize delay under these challenging conditions, while the CB-WCE continuously tracks their shifting vulnerabilities, driving the learning toward robust policies.

## D. Evaluation and Metrics

Trained controllers are evaluated across the 11 training demand groups via 10 independent rollouts of length $H_{\text {eval }}=$ 3600 s, during which both the selected demand profile and the learned policy remain fixed. Furthermore, to independently test the controllers' zero-shot generalization to unseen traffic distributions, we include an additional demand pattern (designated as Group 12). For the $5 \times 5$ grid, this pattern is derived from the Hangzhou traffic scenario [27], [47], [48], systematically mapped from its original 4 × 4 layout to the 5 × 5 benchmark. For the Monaco environment, it is the real life demand in the Monaco dataset [18].

To assess performance, we compute two horizon-averaged, network-level metrics for each rollout: queue length, defined as the total number of queued vehicles network-wide, and average speed, representing the mean speed across all active vehicles. Finally, to quantify the efficacy of worst-case training, we directly compare the baseline controllers against their DR variants, with the resulting performance across all demand scenarios detailed in Section VI.

## VI. Results and Discussion

This section presents the empirical evaluation of the proposed DR training framework for multi-agent traffic signal control. We first report the results on the synthetic $5 \times 5$ grid network, followed by experiments on the Monaco traffic network. Finally, we discuss the observed performance trends and their implications for worst-case robustness, average performance, and the general applicability of the proposed approach. For every controller and demand group, we compute the horizon-averaged queue length and average speed, and report the mean of these metrics across the 10 rollouts.

## A. Results: $5 \times 5$ grid network

The horizon-averaged performance across demand groups is summarized in Figs. 4 and 5. These plots compare the baseline MARL controllers with their DR counterparts. Across all evaluated algorithms, baseline performance varies significantly depending on the demand group. However, robust retraining consistently yields improvements in both average capabilities and worst-case bottleneck scenarios (depicted in Fig. 6). The following subsections detail the specific numerical improvements for each algorithm.

1) IA2C: Across all groups, the overall mean queue length decreased by 4.32\% (from 114.98 to 109.03), while mean speed improved by 4.38\% (from 3.53 to 3.68 m/s). Regarding worst-case performance, the maximum queue length (observed in group 3 for both variants) dropped by 18.13\% to 179.72 vehicles. The worst-case speed also saw a 20.87\% relative improvement, rising from 2.06 m/s (group 3) to 2.49 m/s (shifting to group 7).
2) MA2C: Overall, after retraining, this represents a 16.15\% reduction in average queue length (from 112.90 to 94.94) and a 12.42\% increase in average speed (from 3.52 to 4.15 m/s). The worst-case queue length shifted from group 3 (203.02) to group 7 (148.93), marking a substantial 26.64\% reduction. The worst-case speed, consistently found in group 7, improved by 19.00\% from 2.21 to 2.63m/s.

![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-08.jpg?height=1523&width=868&top_left_y=206&top_left_x=1094)
Fig. 4. Horizon- and rollout-averaged performance of baseline and distributionally robust (DR) controllers across demand groups in the 5 × 5 grid. The subplots depict the absolute average queue length in vehicles (Upper) and vehicle speed in $\mathrm{m} / \mathrm{s}$ (Lower) per intersection. Queue length utilizes an orange-red color scale, where optimal performance (lower queue lengths) is represented by less red, while vehicle speed utilizes a yellow-greenblue scale where optimal performance (higher speeds) is indicated by dark blue. Four MARL architectures are evaluated in baseline and DR-retrained configurations, separated by dashed lines. Groups 1-11 represent training distributions, while Group 12 (red box) serves as an unseen environment for evaluating zero-shot generalization.

3) IQL-LR: On average, queue lengths fell by 34.33\% (from 159.64 to 104.15) and speeds surged by 48.22\% (from 3.63 to 5.21m/s). The worst-case queue length remained in group 3 but dropped by 20.33\% to 279.70 vehicles. The worstcase speed improved by 29.03\%, increasing from 1.55 m/s (group 7) to 2.00 m/s (group 7).
4) PPO: The robust retraining corresponds to an 83.46\% drop in average queue length (from 94.51 to 16.71) and a 108.91\% increase in average speed (from 3.86 to 8.65 m/s).

![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-09.jpg?height=879&width=763&top_left_y=206&top_left_x=226)
Fig. 5. Performance distributions of baseline (light fill, dashed) and DRretrained (dark fill, solid) MARL controllers in the $5 \times 5$ grid. Boxplots evaluate Queue Length (Upper) and Average Speed (Lower) across four architectures. Numeric annotations denote mean values, and top grey boxes indicate the relative percentage change post-retraining. DR retraining consistently improves both metrics across all models, highlighted by an 83.46\% queue reduction and a 108.91\% speed increase for PPO.

The worst-case queue length plunged by 86.53\%, shifting from group 3 (250.00) to group 5 (33.68). Similarly, the worstcase speed improved by an exceptional 200.52\%, rising from 1.91 m/s (group 3) to 5.74 m/s (group 6).

## B. Results: Monaco city network

To assess the scalability and effectiveness of the proposed framework under realistic, irregular network structures, we evaluate the controllers on the Monaco City benchmark. This real-world road network introduces significant heterogeneity in intersection layouts, lane counts, and turning structures, which poses a greater challenge for multi-agent coordination compared to the synthetic grid. Similar to the previous study, we compare the baseline MARL controllers with their DR counterparts across 11 demand groups and additional unseen group 12, as summarized in Figs. 7 to 9. The real-time traffic congestion after optimization is illustrated in Fig. 10. The specific numerical enhancements for each algorithm are detailed below.

1) IA2C: Overall, the mean queue length decreased by 71.62\% (from 55.28 to 15.69), while the average speed improved by 154.55\% (from 2.76 to 7.02 m/s). The worstcase queue length shifted from group 11 (203.24) to group 2 (55.49), representing a 72.70\% reduction. The worst-case speed improved by 128.68\%, rising from 1.36 m/s (group 6) to 3.11 m/s (group 2).
2) MA2C: The retraining corresponds to a $29.25 \%$ reduction in average queue length (from 19.35 to 13.69) and a

![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-09.jpg?height=1304&width=799&top_left_y=211&top_left_x=1115)
Fig. 6. Temporal evolution of worst-case queue length (upper) and average speed (lower) in the $5 \times 5$ grid over a 3600 s simulation horizon. Trajectories compare baseline MARL controllers (dashed) against their DR-retrained counterparts (solid), with shaded regions indicating min-max variance across evaluation rollouts. Retraining effectively flattens performance variance and yields a global performance lift, frequently shifting the worst-case demand distribution (e.g., from Group 03 to Group 06 for PPO).

$22.29 \%$ increase in average speed (from 5.66 to $6.92 \mathrm{~m} / \mathrm{s}$ ). The maximum queue length consistently occurred in group 2, reducing by 3.47\% to 47.20 vehicles. The worst-case speed, also in group 2, improved by 7.14\% to 3.15m/s.
3) IQL-LR: Overall, average queue lengths dropped by 78.84\% (from 124.13 to 26.27), and speeds surged by 219.16\% (from 1.87 to 5.96 m/s). The worst-case queue shifted from group 11 (315.46) to group 6 (80.72), a 74.41\% reduction. Similarly, worst-case speed improved by 557.89\%, rising from 0.38 m/s (group 11) to 2.50 m/s (group 6).
4) PPO: After robust retraining, it brings a 75.45\% decrease in overall average queue length (from 64.35 to 15.80) and a 161.74\% boost in average speed (from 2.50 to 6.55 m/s). The worst-case queue length shifted from group 11 (215.10) to group 2 (55.08), dropping by 74.39\%. The worst-case speed improved by $141.79 \%$, increasing from $1.34 \mathrm{~m} / \mathrm{s}$ (group 11) to 3.24m/s (group 2). Fig. 10 illustrates the reduction in

![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-10.jpg?height=1519&width=859&top_left_y=208&top_left_x=183)
Fig. 7. Horizon- and rollout-averaged performance of baseline and distributionally robust (DR) controllers across demand groups in the Monaco city network. The subplots depict the absolute average queue length in vehicles (upper) and vehicle speed in $\mathrm{m} / \mathrm{s}$ (lower) per intersection. Queue length utilizes an orange-red color scale where optimal performance (lower queue lengths) is represented by less red, while vehicle speed utilizes a yellow-greenblue scale where optimal performance (higher speeds) is indicated by dark blue. Four MARL architectures are evaluated in baseline and DR-retrained configurations, separated by dashed lines. Groups 1-11 represent training distributions, while Group 12 (red box) serves as an unseen environment for evaluating zero-shot generalization.

congestion within the unseen group after retraining PPO using a worst-case estimator.

As observed in the other scenarios, the exceptional relative increases in speed (exceeding 100\%) are largely a statistical artifact of the baseline controller's degraded performance under specific traffic conditions. The baseline model struggles to learn a generalized policy capable of accommodating diverse traffic scenarios simultaneously. As a result, the initial speeds for these challenging groups are near zero, meaning that

![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-10.jpg?height=879&width=761&top_left_y=208&top_left_x=1139)
Fig. 8. Performance distributions of baseline (light fill, dashed) and DRretrained (dark fill, solid) MARL controllers in the Monaco city network. Boxplots evaluate Queue Length (upper) and Average Speed (lower) across four architectures. Numeric annotations denote mean values, and top grey boxes indicate the relative percentage change post-retraining. DR retraining consistently improves both metrics across all models, highlighted by a 78.84\% queue reduction and a 219.16\% speed increase for IQL-LR.

standard absolute improvements in traffic flow translate into inflated relative percentage gains.

## C. Discussion

The empirical evaluation across both the $5 \times 5$ grid and the Monaco City network reveals critical vulnerabilities in standard average-case training for multi-agent traffic signal control, while demonstrating the profound efficacy of the proposed DR framework. By analyzing the performance disparities between baseline and robustly retrained controllers, several key insights emerge.

1) Topological Sensitivity and Scalability: Our analysis reveals that different network topologies struggle with varying traffic distributions due to their unique structural characteristics. For instance, the $5 \times 5$ topology experiences significant performance degradation when handling the group 3 traffic distribution. This distribution features a high demand from the west to the east (2 lanes), which creates a bottleneck at the central intersection of the grid. Furthermore, the Monaco City topology struggles significantly with group 11. When demand shifts, this spatial-temporal overfitting causes catastrophic failures, such as the baseline IQL-LR degrading to 0.38 m/s in Group 11. The root cause of this lies in the topology's inherent structural asymmetry. Under a high-load uniform distribution (Group 11), the few critical bridge links connecting different network regions quickly become bottlenecks. The DR framework prevents this collapse, confirming that complex geography amplifies the penalty of demand

![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-11.jpg?height=1296&width=799&top_left_y=208&top_left_x=202)
Fig. 9. Temporal evolution of worst-case queue length (upper) and average speed (lower) in the Monaco city network over a 3600 s simulation horizon. Trajectories compare baseline MARL controllers (dashed) against their DRretrained counterparts (solid), with shaded regions indicating min-max variance across evaluation rollouts. Retraining effectively flattens performance variance and yields a global performance lift, frequently shifting the worstcase demand distribution (e.g., from Group 11 to Group 02 for PPO).

uncertainty. Consequently, distributionally robust optimization is not merely a performance enhancement, but a prerequisite for ensuring stability and scalability when deploying these controllers across larger, increasingly heterogeneous urban networks.
2) Observation Space and Generality: The results highlight a critical relationship between observation space, network topology, and performance. During initial baseline evaluations in the Monaco network (Fig. 8), MA2C exhibits superior performance and stability, an advantage driven by its explicit integration of neighbor policies and spatial states. However, following robust retraining, algorithms utilizing smaller, localized state representations achieve comparable performance levels. This indicates that with effective robust training, extensive neighbor observations are not strictly necessary to reach a high performance ceiling. This dynamic is further elucidated by the synthetic 5 × 5 grid results (Fig. 5). Although MA2C initially

![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-11.jpg?height=591&width=619&top_left_y=202&top_left_x=1199)
Fig. 10. Performance comparison at the Monaco city intersection using the PPO algorithm: Baseline MARL vs. Retrained MARL. This specific location was selected for evaluation as it represents a critical bottleneck characterized by peak congestion levels.

outperforms IA2C and IQL-LR, it underperforms compared to PPO even in the initial baseline. Furthermore, despite robust retraining, MA2C fails to match the performance ceilings of both IQL-LR and PPO. This limitation stems from the $5 \times 5$ grid's dense and uniform topology, which generates highly redundant neighbor observations. Such spatial data overload creates a learning bottleneck for MA2C, hindering further improvement despite robust retraining. In contrast, Monaco's irregular topology naturally restricts the available neighbor information, mitigating this redundancy and allowing MA2C to achieve a post-retraining performance on par with the other baseline algorithms.

These contrasting results demonstrate that merely expanding the observation space is not a substitute for optimal state design. Overloading the state space with dense neighbor data can inadvertently constrain the policy's upper bounds. Instead, observation features must be carefully formulated, allowing the DR framework to teach the policy how to isolate the most critical, localized signals that prevent systemic failure.

Crucially, despite these fundamental differences in observation design, the CB-WCE consistently improved performance across actor-critic, value-based, and policy-gradient architectures. This confirms that the framework is robust and algorithm-agnostic. Furthermore, CB-WCE accelerates training procedure. By actively prioritizing worst-case demand groups, the framework focuses precisely on critical state-action spaces, avoiding the redundant simulation of easily managed episodes.
3) Global Performance and Zero-Shot Generalization: The proposed framework improves controller efficacy across virtually all demand distributions by training on the worst demand distributions. Rather than compromising average performance to hedge against extremes, training against adversarial demand mixtures yielded substantial system-wide enhancements. For example, the overall average queue length of all algorithms dropped between 29.25\% and 78.84\% in the Monaco network. As the framework aggressively optimizes against primary vulnerabilities, the identity of the worst-case demand group
shifts, as shown in Fig. 9 (e.g., IQL-LR's worst-case queue shifting from Group 10 to Group 5 in Monaco). This dynamic is a natural and expected outcome of the training methodology: by continuously targeting and optimizing for the current worstperforming scenario, the policy improves its handling of that specific condition until a different scenario takes its place at the bottom of the performance distribution. Because these newly established worst-case metrics substantially outperform the original baseline vulnerabilities, the framework effectively flattens performance variance across the uncertainty set while delivering an uncompromised, global performance lift.

Crucially, this system-wide enhancement shows potential to extend beyond the training distribution, suggesting a possibility for zero-shot generalization. In our evaluation, group 12 served as a completely unseen test dataset withheld during training. Despite having no prior exposure to these specific spatial-temporal distributions, as shown in Figs. 4 and 7, all algorithmic architectures exhibited improved performance on group 12 post-retraining. Specifically for the Monaco scenario (Fig. 10), the retrained MARL model significantly improves unseen group traffic performance, exhibiting fewer queued vehicles at identical intersections after the same simulation duration. Instead, by optimizing for worst-case bottlenecks, the controllers appear to learn more fundamental trafficclearing dynamics. However, while these results demonstrate a promising possibility for zero-shot generalization against novel demand profiles, confirming the full extent and reliability of this capability requires further investigation.
4) Practical Implications for Real-World Deployment:

From a practical traffic engineering perspective, the framework's value is validated by its performance in worst-case and unseen scenarios. Time-series analysis (Figs. 6 and 9) reveals that while baseline models suffer from unbounded queue growth leading to gridlock, our DR-retrained models maintain stability. Crucially, this robustness translates to unseen traffic patterns (Fig. 10), where the model effectively mitigates congestion, confirming its potential for real-world application.

Ultimately, the practical utility of this framework lies in its direct adaptability to empirical traffic data. While discrete demand groups serve as proxies in this study, traffic management agencies can construct custom uncertainty sets using historical sensor arrays. By feeding city-specific temporal dynamics using data-driven macroscopic clustering. (e.g., rush hour peaks, weekend events, adverse weather anomalies) into the DR framework, one can autonomously identify and optimize against localized network vulnerabilities, preemptively immunizing urban infrastructure against congestion collapse.

## VII. Conclusion and Future Work

This paper proposed a DR training framework utilizing CBWCE for multi-agent traffic signal control. Empirical evaluations across a synthetic grid and the real-world Monaco City network demonstrate that baseline MARL is highly vulnerable to spatial-temporal demand shifts. By proactively targeting adversarial demand mixtures, our framework prevents unbounded queue growth and systemic gridlock. The CB-WCE approach consistently enhances both worst-case robustness and average-case efficiency across diverse architectures (IA2C, MA2C, IQL-LR, PPO), while showing strong potential for zero-shot generalization.

Future work will first benchmark the DR framework against established real-world adaptive controllers and evaluate the performance bounds and computational efficiency of extended baseline training. Second, we aim to investigate alternative state-action representations to address partial observability in sensor-degraded environments, while extending the framework to multi-objective control for co-optimizing throughput, travel times, and vehicular emissions. Third, policy resilience must be evaluated under severe spatiotemporal disruptions, including traffic accidents and unannounced road closures. Finally, integrating dynamic macroscopic traffic assignment is critical to account for induced demand. Because optimized signal control improves local capacity, it inevitably alters global user behavior, attracting greedy routing and shifting socio-economic activity patterns. Modeling these coupled macroscopic-microscopic dynamics is essential to prevent congestion rebound and ensure long-term, sustainable network user equilibrium.

## References

[1] M. Barth and K. Boriboonsomsin, "Real-world carbon dioxide impacts of traffic congestion," Transportation Research Record, vol. 2058, no. 1, pp. 163-171, 2008.
[2] J. D. Stanaway, A. Afshin et al., "Global, regional, and national comparative risk assessment of 84 behavioural, environmental and occupational, and metabolic risks or clusters of risks for 195 countries and territories, 1990-2017: A systematic analysis for the global burden of disease study 2017," The Lancet, vol. 392, no. 10159, pp. 1923-1994, 2018.
[3] L. Dijkstra, A. J. Florczyk, S. Freire, T. Kemper, M. Melchiorri, M. Pesaresi, and M. Schiavina, "Applying the degree of urbanisation to the globe: A new harmonised definition reveals a different picture of global urbanisation," Journal of Urban Economics, vol. 125, p. 103312, 2021.
[4] P. Hunt, D. Robertson, R. Bretherton, and M. C. Royle, "The SCOOT on-line traffic signal optimisation technique," Traffic Engineering \& Control, vol. 23, no. 4, pp. 190-192, 1982.
[5] J. Luk, "Two traffic-responsive area traffic control methods: SCAT and SCOOT," Traffic Engineering \& Control, vol. 25, no. 1, pp. 14-22, 1984.
[6] N. H. Gartner, Demand-Responsive Decentralized Urban Traffic Control. US Department of Transportation, Research and Special Programs Administration, 1982.
[7] J.-J. Henry, J. L. Farges, and J. Tuffal, "The PRODYN real time traffic algorithm," in Control in Transportation Systems. Elsevier, 1984, pp. 305-310.
[8] A. Stevanovic, "Adaptive traffic control systems: Domestic and foreign state of practice," National Cooperative Highway Research Program (NCHRP), Synthesis 403, 2010.
[9] S. Pei, J. Borger, A. Kosay, M. O. Sayin, and S. Ahmed, "Distributionally robust multi-agent reinforcement learning for intelligent traffic control," IFAC-PapersOnLine, 2026, accepted to the 23rd IFAC World Congress, Busan, Republic of Korea. arXiv:2512.18558.
[10] R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction. Cambridge, MA: MIT Press, 1998.
[11] S.-C. Huang, K.-E. Lin, C.-Y. Kuo, L.-H. Lin, M. O. Sayin, and C.-W. Lin, "Reinforcement-learning-based job-shop scheduling for intelligent intersection management," in Proceedings of the Design, Automation \& Test in Europe Conference \& Exhibition (DATE), 2023, pp. 1-6.
[12] Y. Zhang, Z. Yu, J. Zhang, L. Wang, T. H. Luan, B. Guo, and C. Yuen, "Learning decentralized traffic signal controllers with multiagent graph reinforcement learning," IEEE Transactions on Mobile Computing, vol. 23, no. 6, pp. 7180-7195, 2023.
[13] A. Bukharin, Y. Li, Y. Yu, Q. Zhang, Z. Chen, S. Zuo, C. Zhang, S. Zhang, and T. Zhao, "Robust multi-agent reinforcement learning via adversarial regularization: Theoretical foundation and stable algorithms,"

in Advances in Neural Information Processing Systems (NeurIPS), vol. 36, 2023, pp. 68 121-68 133.
[14] A. Jose and S. Ram, "Travel time reliability to airport: Review and assessment," Transportation Research Procedia, vol. 48, pp. 2771-2783, 2020.
[15] S. Sagawa, P. W. Koh, T. Hashimoto, and P. Liang, "Distributionally robust neural networks for group shifts: On the importance of regularization for worst-case generalization," in Proceedings of the 8th International Conference on Learning Representations (ICLR), 2020.
[16] T. Hashimoto, M. Srivastava, H. Namkoong, and P. Liang, "Fairness without demographics in repeated loss minimization," in Proceedings of the 35th International Conference on Machine Learning (ICML), 2018, pp. 1929-1938.
[17] G. Liu, S. Iloglu, M. Caldara, J. W. Durham, and M. M. Zavlanos, "Distributionally robust multi-agent reinforcement learning for dynamic chute mapping," in Proceedings of the 42nd International Conference on Machine Learning (ICML), 2025, pp. 38 722-38 743.
[18] L. Codeca and J. Härri, "Monaco SUMO Traffic (MoST) scenario: A 3D mobility scenario for cooperative ITS," EPiC Series in Engineering, vol. 2, pp. 43-55, 2018.
[19] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 3, pp. 1086-1095, 2019.
[20] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.
[21] M. Tan et al., "Multi-agent reinforcement learning: Independent vs. cooperative agents," in Proceedings of the 10th International Conference on Machine Learning (ICML), 1993, pp. 330-337.
[22] W. Genders and S. Razavi, "Using a deep reinforcement learning agent for traffic signal control," arXiv:1611.01142, 2016.
[23] S. S. Mousavi, M. Schukat, and E. Howley, "Traffic light control using deep policy-gradient and value-function-based reinforcement learning," IET Intelligent Transport Systems, vol. 11, no. 7, pp. 417-423, 2017.
[24] H. Wei, G. Zheng, H. Yao, and Z. Li, "IntelliLight: A reinforcement learning approach for intelligent traffic light control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining (KDD), 2018, pp. 2496-2505.
[25] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," in Proceedings of the NIPS Workshop on Learning, Inference and Control of Multi-Agent Systems, vol. 8, 2016, pp. 21-38.
[26] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining (KDD), 2019, pp. 1290-1298.
[27] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management (CIKM), 2019, pp. 1913-1922.
[28] C. Wu, Z. Ma, and I. Kim, "Multi-agent reinforcement learning for traffic signal control: Algorithms and robustness analysis," in Proceedings of the 23rd IEEE International Conference on Intelligent Transportation Systems (ITSC), 2020, pp. 1-7.
[29] S.-Y. Huang, H.-C. Chang, Y.-C. Chen, T.-H. Wei, I.-H. Yeh, S.-Y. Kuan, C.-Y. Wang, H.-H. Lee, and I.-C. Wu, "A robust and efficient multi-agent reinforcement learning framework for traffic signal control," arXiv:2603.12096, 2026.
[30] K. Zhang, T. Sun, Y. Tao, S. Genc, S. Mallya, and T. Basar, "Robust multi-agent reinforcement learning with model uncertainty," arXiv:2010.05445, 2020.
[31] T. Yamagata and R. Santos-Rodriguez, "Safe and robust reinforcement learning: Principles and practice," arXiv:2403.18539, 2024.
[32] G. Iyengar, "Robust dynamic programming," Mathematics of Operations Research, vol. 30, no. 2, pp. 257-280, 2005.
[33] A. Nilim and L. El Ghaoui, "Robust control of markov decision processes with uncertain transition matrices," Operations Research, vol. 53, no. 5, pp. 780-798, 2005.
[34] A. Tamar, Y. Glassner, and S. Mannor, "Policy gradients with variance related risk criteria," in Advances in Neural Information Processing Systems (NeurIPS), 2015, pp. 1653-1661.
[35] L. Pinto, J. Davidson, R. Sukthankar, and A. Gupta, "Robust adversarial reinforcement learning," in Proceedings of the 34th International Conference on Machine Learning (ICML), 2017.
[36] A. Rajeswaran, K. Lowrey, E. Todorov, and S. Kakade, "EPOpt: Learning robust neural network policies using model ensembles," in Proceedings of the 5th International Conference on Learning Representations (ICLR), 2017.
[37] J. Bodagala and B. Bodagala, "Uncertainty-aware counterfactual traffic signal control with predictive safety and starvation-avoidance constraints using vision-based sensing," arXiv:2602.07784, 2026.
[38] D. Kuhn, S. Shafiee, and W. Wiesemann, "Distributionally robust optimization," Acta Numerica, vol. 34, pp. 579-804, 2025.
[39] J. Langford and T. Zhang, "Epoch-greedy algorithm for contextual bandits," in Advances in Neural Information Processing Systems (NeurIPS), 2008.
[40] M. Dudík, J. Langford, and L. Li, "Doubly robust policy evaluation and learning," in Proceedings of the 28th International Conference on Machine Learning (ICML), 2011.
[41] A. Agarwal, D. Hsu, S. Kale, J. Langford, L. Li, and R. E. Schapire, "Taming the monster: A fast and simple algorithm for contextual bandits," in Proceedings of the 31st International Conference on Machine Learning (ICML), 2014.
[42] Z. U. Farhat, D. Ghosh, G. K. Atia, and Y. Wang, "Sample-efficient distributionally robust multi-agent reinforcement learning via online interaction," in Proceedings of the 14th International Conference on Learning Representations (ICLR), 2026.
[43] D. Krajzewicz, J. Erdmann, M. Behrisch, and L. Bieker, "Recent development and applications of SUMO - simulation of urban MObility," International Journal on Advances in Systems and Measurements, vol. 5, no. 3 \& 4, pp. 128-138, 2012.
[44] M. Aslani, M. S. Mesgari, and M. Wiering, "Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disruption events," Transportation Research Part C: Emerging Technologies, vol. 85, pp. 732-752, 2017.
[45] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," Proceedings of the IEEE, vol. 86, no. 11, pp. 2278-2324, 2002.
[46] T. N. Kipf and M. Welling, "Semi-supervised classification with graph convolutional networks," arXiv:1609.02907, 2016.
[47] H. Wei, G. Zheng, V. Gayah, and Z. Li, "A survey on traffic signal control methods," arXiv:1904.08117, 2019.
[48] G. Zheng, Y. Xiong, X. Zang, J. Feng, H. Wei, H. Zhang, Y. Li, K. Xu, and Z. Li, "Learning phase competition for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management (CIKM), 2019, pp. 1963-1972.

![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-13.jpg?height=318&width=251&top_left_y=1641&top_left_x=1083)

Shuwei Pei is currently pursuing the Ph.D. degree with the Faculty of Science and Engineering at the University of Groningen, Groningen, The Netherlands. Previously, he received the B.S. and M.S. degrees in Vehicle Engineering from the University of Science and Technology Beijing, Beijing, China, in 2021 and 2024, respectively. His research interests include intelligent transportation systems, multi-agent reinforcement learning and cooperative autonomous driving. His current work focuses on developing coordinated control strategies for urban traffic signal management, multi-lane traffic stabilization, and high-level decision-making for autonomous vehicle fleets.

Joran Borger is currently pursuing a Master's de-
![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-13.jpg?height=281&width=247&top_left_y=2209&top_left_x=1085)
gree in Mechanical Engineering at the University of Groningen, Groningen, The Netherlands. He previously obtained his Bachelor's degree in Mechanical Engineering from Hanze University of Applied Sciences, Groningen, The Netherlands, in 2023. During his Master's studies, he conducted research on the application of reinforcement learning in traffic signal control. He is currently completing his graduation research on the analysis of helical wire thread insertion processes, where machine learning techniques are applied to torque-angle data to investigate the quality and behavior of helical wire thread insertions.

Arda Kosay is currently pursuing a Master's degree
![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-14.jpg?height=254&width=258&top_left_y=238&top_left_x=165)
in Electrical and Electronics Engineering at Bilkent University, Ankara, Türkiye. He received his B.S. degree in the same department from Bilkent University, Ankara, Türkiye, in 2025. His research interests include developing learning-based and gametheoretic foundations for coordination, autonomy, and decision-making in dynamic multi-agent systems, with applications to intelligent transportation systems and networked control.
![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-14.jpg?height=318&width=254&top_left_y=836&top_left_x=168)

Bayu Jayawardhana (Senior Member, IEEE) received the B.Sc. degree in electrical and electronics engineering from Institut Teknologi Bandung, Bandung, Indonesia, in 2000, the M.Eng. degree in electrical and electronics engineering from Nanyang Technological University, Singapore, in 2003, and the Ph.D. degree in electrical and electronics engineering from Imperial College London, London, U.K., in 2006. He was with the University of Bath, Bath, U.K., and with the Manchester Interdisciplinary Biocentre, University of Manchester, Manchester, U.K. He is currently a Full Professor with the Faculty of Science and Engineering, University of Groningen, Groningen, The Netherlands. His research interests include analysis of nonlinear systems, systems with hysteresis, mechatronics, and smart transportation systems. He is a member of the Conference Editorial Board of the IEEE Control Systems Society, a Subject Editor of the International Journal of Robust and Nonlinear Control, and an Associate Editor of the European Journal of Control.
![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-14.jpg?height=320&width=258&top_left_y=202&top_left_x=1081)

Muhammed O. Sayin (Member, IEEE) received the B.S. and M.S. degrees in electrical and electronics engineering from Bilkent University, Ankara, Türkiye, in 2013 and 2015, respectively, and the Ph.D. degree in electrical and computer engineering from the University of Illinois at UrbanaChampaign, Champaign, IL, USA, in December 2019. He is an Assistant Professor with the Department of Electrical and Electronics Engineering, Bilkent University. He was a Postdoctoral Associate with the Laboratory for Information and Decision Systems, Massachusetts Institute of Technology, Cambridge, MA, USA. His research interests include developing the theoretical foundation of learning and autonomy in complex, dynamic, and multiagent systems.
![](https://cdn.mathpix.com/cropped/38afd9d9-6dd3-400f-98e4-7a79012af7c8-14.jpg?height=320&width=236&top_left_y=758&top_left_x=1091)

Saeed Ahmed is an Assistant Professor of Systems and Control at the University of Groningen, The Netherlands, where he is affiliated with the Engineering and Technology Institute Groningen and the Jan C. Willems Center for Systems and Control. Prior to joining this position, he held postdoctoral positions at the University of Groningen and at the Technical University of Kaiserslautern (now RPTU), Germany. He completed his Ph.D. at Bilkent University, Turkey, in collaboration with Inria, CentraleSupélec, University of Paris-Saclay, France. His research interests span various topics in systems and control engineering. From a theoretical point of view, he is interested in stability and control, feedback optimization, observer design, and nonlinear and hybrid (switched and impulsive) systems. From an application point of view, he is interested in designing intelligent control algorithms for autonomous vehicles and energy systems. He received the best presentation award in the Control/Robotics/Communications/Network category at the IEEE Graduate Research Conference 2018 held in Bilkent University, Turkey, the outstanding reviewer award from the European Journal of Control in 2017, and the Investments in Practical Innovations (IPI) Award 2025 from the University of Groningen, The Netherlands. He is an associate editor of Systems and Control Letters and the IEEE Technology Conference Editorial Board (TCEB). He is a member of the IFAC Technical Committees on Networked Systems, Nonlinear Control Systems, and Distributed Parameter Systems. He is also the publicity co-chair of the IEEE CSS NextCom committee.


[^0]:    This work was supported by the Holland High Tech (TKI HTSM) strategic program PPS-I Flex HighTech under the project number 24PPS173-CABS. Shuwei Pei, Joran Borger, Bayu Jayawardhana, and Saeed Ahmed are with Engineering and Technology Institute Groningen, Faculty of Science and Engineering, University of Groningen, 9747 AG Groningen, the Netherlands. Arda Kosay and Muhammed O. Sayin are with the Department of Electrical, Electronics Engineering, Bilkent University, TR-06800 Ankara, Turkey. Email: s.pei@rug.nl, j.borger.3@student.rug.nl, arda.kosay@bilkent.edu.tr, b.jayawardhana@rug.nl, sayin@ee.bilkent.edu.tr, s.ahmed@rug.nl

[^1]:    ${ }^{1}$ The implementation and results for this DR-MARL framework are available at: https://github.com/TravidP/DRMARL_CBWCE_Traffic_Controller

[^2]:    ${ }^{2}$ Other congestion summaries could be used; we choose speed and density because they are readily available in microscopic simulation and provide complementary information about traffic conditions.

[^3]:    ${ }^{3}$ The source code and configuration files for the updated training protocol are available at: https://github.com/TravidP/updated_worst_case_MARL

