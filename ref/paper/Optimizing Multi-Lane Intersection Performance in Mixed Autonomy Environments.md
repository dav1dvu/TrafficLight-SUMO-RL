# Optimizing Multi-Lane Intersection Performance in Mixed Autonomy Environments 

Manonmani Sekar and Nasim Nezamoddini


#### Abstract

Abstract-One of the main challenges in managing traffic at multilane intersections is ensuring smooth coordination between human-driven vehicles (HDVs) and connected autonomous vehicles (CAVs). This paper presents a novel traffic signal control framework that combines Graph Attention Networks (GAT) with Soft Actor-Critic (SAC) reinforcement learning to address this challenge. GATs are used to model the dynamic graph- structured nature of traffic flow to capture spatial and temporal dependencies between lanes and signal phases. The proposed SAC is a robust off-policy reinforcement learning algorithm that enables adaptive signal control through entropyoptimized decision making. This design allows the system to coordinate the signal timing and vehicle movement simultaneously with objectives focused on minimizing travel time, enhancing performance, ensuring safety, and improving fairness between HDVs and CAVs. The model is evaluated using a SUMO-based simulation of a four-way intersection and incorporating different traffic densities and CAV penetration rates. The experimental results demonstrate the effectiveness of the GAT-SAC approach by achieving a 24.1\% reduction in average delay and up to $\mathbf{2 9 . 2 \%}$ fewer traffic violations compared to traditional methods. Additionally, the fairness ratio between HDVs and CAVs improved to 1.59, indicating more equitable treatment across vehicle types. These findings suggest that the GAT-SAC framework holds significant promise for real-world deployment in mixed-autonomy traffic systems.


Index Terms-Traffic Flow Optimization, Mixed Autonomy Traffic, Graph Attention Networks, Soft Actor-Critic Reinforcement Learning, Connected Autonomous Vehicles.

## I. Introduction

THE Urban traffic congestion has emerged as one of the most pressing challenges facing modern cities, with significant implications for economic productivity, environmental sustainability, and quality of life. Traditional traffic control systems, which predominantly rely on fixed-time signal plans [1] or rule-based adaptive methods such as SCOOT [2] and SCATS [3], [4], have demonstrated limited capacity to accommodate the dynamic and stochastic nature of contemporary traffic demands [5]. These conventional approaches were designed for relatively homogeneous traffic streams consisting primarily of human-driven vehicles, and their performance degrades substantially when faced with the complexities introduced by mixed autonomy scenarios.

The advent of connected and automated vehicles (CAVs) represents a transformative development in transportation systems, offering unprecedented opportunities for improved coordination, efficiency, and safety [6], [7]. CAVs possess several advantageous characteristics compared to conventional humandriven vehicles (HDVs): they exhibit deterministic behavior,

[^0]maintain precise vehicle control, respond to control signals with minimal latency (on the order of milliseconds), and can communicate with infrastructure and other vehicles through vehicle-to-everything (V2X) technologies [8], [9]. These capabilities enable cooperative driving behaviors, optimized trajectory planning, and real-time adaptation to traffic conditions that were previously unattainable with human drivers alone.

However, the transition to fully automated transportation will necessarily involve an extended period during which CAVs and HDVs must coexist on shared infrastructure. This mixed autonomy environment introduces substantial modeling and control challenges that cannot be adequately addressed by existing traffic management systems. Human drivers exhibit significantly different operational characteristics compared to automated vehicles: reaction times typically range from 0.7 to 2.0 seconds [10], driving behaviors vary considerably across individuals and contexts [11], and compliance with traffic regulations and control directives is neither guaranteed nor uniform. Research has demonstrated that even modest fractions of HDVs can disrupt the coordinated behavior of CAV platoons, leading to traffic instability, increased delays, and elevated collision risks [12], [13].

The heterogeneous nature of mixed traffic demands sophisticated modeling frameworks capable of capturing the diverse behavioral characteristics of different vehicle types. Microscopic traffic flow models such as the Intelligent Driver Model (IDM) [14] and lane-changing models like MOBIL [15] provide foundations for representing individual vehicle dynamics, but must be extended to accommodate the distinct response patterns and decision-making processes of automated systems. Continuum models that incorporate mixed autonomy [13] have revealed complex interactions between vehicle classes, demonstrating that the benefits of automation can be either amplified or diminished depending on penetration rates, spatial distributions, and control strategies employed.

A critical consideration in designing traffic control systems for mixed autonomy environments concerns fairness and equity across different vehicle classes and user groups [16]- [18]. Optimization strategies that exclusively prioritize overall system efficiency may inadvertently create substantial disparities in service quality, systematically disadvantaging certain user groups-typically human drivers-while disproportionately benefiting others. Such inequitable outcomes are ethically problematic and may also hinder public acceptance of automated vehicle technologies. Transportation equity research [18] emphasizes the importance of distributional impacts in infrastructure design and control policies, suggesting that fairness considerations should be explicitly incorporated into optimization objectives rather than treated as
afterthoughts.
Safety represents another paramount concern in mixed traffic operations. The introduction of automated vehicles with different sensing capabilities, decision-making algorithms, and motion dynamics alters fundamental assumptions underlying traditional safety analysis [19], [20]. Surrogate safety measures such as time-to-collision (TTC), post-encroachment time (PET), and deceleration rates must be adapted to account for the heterogeneous nature of vehicle interactions [21]. Network-level safety assessment frameworks [22] are required to evaluate system-wide implications of control policies, particularly at signalized intersections where conflicts between different traffic streams are most pronounced.

Recent advances in machine learning, particularly reinforcement learning (RL) and multi-agent reinforcement learning (MARL), have demonstrated considerable promise for adaptive traffic control [23]-[25]. Early applications of RL to traffic signal control [26], [27] established the feasibility of learning-based approaches, while subsequent developments incorporating deep neural networks [28] and policy gradient methods [29], [30] have substantially improved performance and scalability. The Soft Actor-Critic (SAC) algorithm [31] represents a state-of-the-art approach for continuous control problems, offering stable learning through entropy regularization and off-policy updates. Applications of SAC to traffic signal control [32] have demonstrated superior sample efficiency and robustness compared to alternative methods.

The representation of traffic systems as graphs provides a natural framework for modeling spatial relationships and interactions among vehicles, lanes, and intersections [33], [34]. Graph neural networks (GNNs), particularly those employing attention mechanisms [35], enable adaptive information aggregation that respects the underlying topology of transportation networks. Graph convolutional approaches have been successfully applied to traffic forecasting [36], [37] and traffic signal control [38], demonstrating the capability to capture complex spatial-temporal dependencies. Recent work has explored attention-based architectures for traffic speed prediction [39] and long-term flow forecasting [40], achieving state-of-theart results through adaptive feature weighting and multi-scale temporal modeling.

Despite these advances, existing approaches to traffic control in mixed autonomy environments exhibit several important limitations. First, most proposed methods do not explicitly differentiate between CAV and HDV agents in their state representations or learning processes, treating all vehicles as homogeneous entities [13]. This simplification precludes the system from exploiting the distinct characteristics of different vehicle types or adapting control strategies to varying penetration rates. Second, fairness considerations are typically absent from objective formulations, potentially leading to solutions that optimize aggregate metrics while creating substantial inequities [41]. Third, the selection of hyperparameters for learning-based controllers often relies on manual tuning or limited grid search, introducing subjectivity and potentially compromising generalization across different scenarios.

This work addresses these limitations through the development of a Graph Attention Network-Soft Actor-Critic (GAT-

SAC) framework specifically designed for traffic signal control in mixed autonomy environments. The proposed architecture integrates graph attention networks for spatial reasoning with the SAC reinforcement learning algorithm for adaptive policy learning, while explicitly modeling the behavioral heterogeneity between CAVs and HDVs. The framework incorporates fairness-aware reward formulations that balance efficiency and equity objectives, and employs Tree-structured Parzen Estimator (TPE) optimization for automated hyperparameter tuning across diverse traffic scenarios.

The primary contributions of this research are:

- Integrated GAT-SAC Architecture: A novel framework combining spatial reasoning (via GAT) and adaptive control (via SAC) for mixed-traffic signal optimization.
- Fairness-Aware Control:Explicit consideration of HDV-CAV behavioral variations is required to achieve equal traffic performance and safety.
- Automated Optimization and Evaluation: A three-phase experimental methodology employing TPE-based hyperparameter tuning, comparative scenario analysis, and production-scale training.

The remainder of this paper is organized as follows. Section 2 reviews related work in traffic signal control, reinforcement learning applications, graph neural networks, and fairness considerations in transportation systems. Section 3 presents the problem formulation, including the formal definition of the mixed autonomy traffic control problem and the multiobjective optimization framework. Section 4 describes the proposed GAT-SAC architecture in detail, covering the graph attention mechanism, the SAC learning algorithm, and the integration strategy. Section 5 discusses the experimental design, including traffic scenarios, simulation configuration, baseline methods, and evaluation metrics. Section 6 presents results and analysis, examining performance across different CAV penetration rates, traffic demands, and fairness-efficiency trade-offs. Section 7 concludes with a discussion of findings, limitations, and directions for future research.

## II. Related Work

Managing mixed autonomy traffic at intersections requires understanding several interconnected research areas: adaptive traffic signal control, reinforcement learning, graph neural networks, and fairness-aware optimization. This section examines how these fields have evolved and identifies the gaps that motivate the current work. Traffic signal control has progressed through distinct phases over the past several decades. The earliest systems used fixed timing plans based on Webster's formula [1], which optimized signal cycles for average historical traffic patterns. While simple to implement, these systems could not respond to real-time changes in traffic conditions. The second generation brought adaptive control systems like SCOOT [2] and SCATS [3], [4], which adjusted timing based on detector data. These systems represented a significant improvement in responsiveness, but their reliance on hand-crafted rules and simplified traffic models limits their effectiveness in complex, mixed autonomy scenarios [5]. More recently, thirdgeneration approaches have emerged using optimization and
data-driven learning. Model Predictive Control frameworks can optimize future signal phases but become computationally expensive for large networks. Recent reviews [23], [42] have highlighted the growing interest in machine learning methods that can learn control policies directly from data without requiring explicit traffic models.

Reinforcement learning is one of the techniques that has gained traction as a flexible approach to adaptive traffic signal control. The core idea is to let agents learn effective policies by interacting with the environment and receiving feedback. Early work applied tabular methods like Q-learning and SARSA [26], [27] to single intersections. As computational power increased, deep learning enabled more sophisticated approaches such as Deep Q-Networks (DQN) [28] and Prximal Policy Optimization(PPO) [29] to handle high-dimensional state spaces and continuous action domains. The Soft Actor-Critic algorithm [31] represents an important advance in continuous control through maximum entropy reinforcement learning. Traditional RL methods focus solely on maximizing expected rewards, which can lead to overly deterministic policies with poor exploration. To solve this issue, SAC takes a different approach by optimizing an entropy-regularized objective that encourages some randomness in the policy. This strategy maintains exploration throughout training and avoids getting stuck in local optima. Empirical studies have shown that SAC offers better sample efficiency and more stable convergence compared to methods such as PPO [29] and A3C [30]. Given the exploration power of the SAC in handling high dimentional spaces, it was applied for traffic signal control problems [32] and demonstrated faster convergence compared to DQN-based approaches. In traffic management problems, coordinating multiple intersections requires multiagent reinforcement learning (MARL). In the related literature for MARL applications, some approaches treat each intersection as an independent learner [26], while others use centralized training with decentralized execution or counterfactual methods like COMA [43] to improve coordination through shared learning. However, most MARL-based traffic controllers treat intersections or lanes as isolated units without explicitly modeling the spatial relationships that are crucial to understanding traffic flow [33], [38], [44].

One of the efficient techniques to model such relations is using GNN that have fundamentally changed how researchers model transportation systems. By representing roads, intersections, and vehicles as graphs, GNNs can capture structural relationships that traditional neural networks miss. Graph Convolutional Networks [36], [45] propagate information through connected nodes to learn spatial patterns, while Graph Attention Networks [35], [46] go further by learning which connections matter most in different contexts. GNNs have achieved impressive results in traffic forecasting [39], [40], [47], flow prediction [36], [37], and trajectory modeling [48]. Some recent work has combined GNNs with reinforcement learning for multi-intersection control [38]. However, a common limitation is that these models typically assume all vehicles behave similarly, ignoring the substantial differences between automated vehicles and human drivers.

This assumption contradicts with current and future's modern transportation systems in which connected autonomous vehicles and human-driven vehicles share the roads [6]. Research has shown that even modest levels of CAV penetration can improve traffic stability and throughput when vehicles coordinate effectively [7]. However, most analyses assume vehicles behave uniformly, which does not reflect reality. The differences between vehicle types are substantial: CAVs can react in 10-100 milliseconds [10], while human reaction times typically range from 0.7 to 2 seconds [49]. This timing asymmetry creates coordination challenges and safety concerns. Studies of mixed traffic flow [12], [13] have revealed that the benefits of automation depend heavily on how the system accounts for behavioral diversity. Path planning and car-following models designed for uniform fleets often perform poorly when vehicle types are mixed [50], [51]. This underscores the importance of adaptive control strategies that explicitly recognize and respond to behavioral heterogeneity. In addition to heterogeneity considerations, the controller should consider fairness between different types of vehicles. In majority of the RL-based controllers the efficiencyfocused reward functions ignore fairness considerations by over-prioritizing certain actions at the expense of others [41]. On the other hand, including fairness constraints reduces the overall efficiency of the systems [52]. In mixed autonomy settings, fair treatment of both HDVs and CAVs is particularly important for social acceptance and safety [16], [17]. If automated vehicles receive systematically better service, human drivers may perceive the system as unfair, potentially affecting public support for automation.

In summary, the review of the existing literature highlights the following research gaps:

- Most work addresses traffic signal timing and vehiclelevel coordination separately rather than treating them as interconnected problems requiring holistic solutions.
- Current traffic control models typically assume uniform vehicle dynamics, failing to account for the substantial differences in reaction times, decision-making patterns, and capabilities between HDVs and CAVs and decision fairness for their traffic control.
- The combination of structural awareness and spatial relations between intersections and continuous, stable control has not been fully explored for traffic management applications.

These limitations motivate the proposed framework, which integrates Graph Attention Networks with Soft Actor-Critic to achieve adaptive, interpretable, and equitable control in mixed autonomy traffic environments. By explicitly modeling vehicle heterogeneity and incorporating fairness considerations into the optimization objective, this work aims to address the identified gaps and advance the state of the art in intersection control for mixed autonomy scenarios.

## III. Problem Formulation

We consider a signalized intersection operating under mixed autonomy traffic, where Connected Autonomous Vehicles (CAVs) and Human-Driven Vehicles (HDVs) coexist. Let the vehicle set at time $t$ be $\mathcal{V}(t)=\mathcal{V}_{\mathrm{CAV}}(t) \cup \mathcal{V}_{\mathrm{HDV}}(t)$, and the

CAV penetration rate be $\rho_{\text {CAV }}(t)=\frac{\left|\mathcal{V}_{\text {CAV }}(t)\right|}{|\mathcal{V}(t)|}$. CAVs exhibit an average reaction time of 0.1 s, while HDVs respond with an average delay of 1.5 s.

Traffic management includes a different set of decisions for lane channelization, flow allocations, and signal timing control. Lane channelization is a fundamental design principle in intersection management, in which each lane is designated for specific movements-typically left turn, movement, or right turn-to minimize conflict in the context of mixed autonomy traffic systems comprising both CAVs and HDVs. Traditional static channelization assumes uniform driver behavior and fixed flow patterns. HDVs may require more conservative separation due to variability in reaction time and maneuvering behavior. Once lanes are classified, we allocate the vehicle flows across them. Flow allocation determines the optimal number of vehicles that transition between lanes. In parallel with flow control, we also need to determines the signal timing parameters for each control cycle. The action vector $a_{t}$ includes:

- $G_{k}$ : Green time duration for phase $k$
- $\Delta_{k}$ : Phase switching decision
- $C_{k}$ : Clearance time between phases

Signal timing optimization is constrained by standard traffic control bounds for minimum and maximum durations for phase duration and green time:

$$
\begin{aligned}
T_{\min } \leq \Delta_{k} & \leq T_{\max } \\
G_{\min } \leq & G_{k} \leq G_{\max } \\
& C_{k} \geq C_{\min }
\end{aligned}
$$

We are looking for the best traffic control strategies that jointly optimizes traffic efficiency, safety, and fairness within the mixed-autonomy environment. At each simulation step $t$, the agent evaluates three primary objectives:

- Delay Cost $D(t)$ : Measures the cumulative waiting time of all vehicles in the system, serving as an indicator of traffic efficiency.
$$
D(t)=\frac{1}{|\mathcal{V}(t)|} \sum_{i \in \mathcal{V}(t)} \max \left(0, t-t_{i}^{\text {arrival }}-t_{i}^{\text {freeflow }}\right)
$$
- Fairness Cost $F(t)$ : Represents the disparity between the average waiting times of Human-Driven Vehicles ( $d_{\mathrm{HDV}}$ ) and Connected and Automated Vehicles $\left(d_{\text {CAV }}\right)$, encouraging equitable signal control. This ensures equitable performance between CAVs and HDVs [16], [53].
$$
F(t)=\frac{\left|\bar{d}_{\mathrm{HDV}}(t)-\bar{d}_{\mathrm{CAV}}(t)\right|}{\max \left(\bar{d}_{\mathrm{HDV}}(t), \bar{d}_{\mathrm{CAV}}(t)\right)}
$$
- Safety Cost $S(t)$ : The third term introduces a soft penalty for safety-related violations by relaxing hard safety constraints into differentiable penalty functions to enable gradient-based optimization.
$$
S(t)=\alpha \operatorname{RLR}(t)+\beta \operatorname{TTC}(t)+\delta \operatorname{HB}(t)
$$
where RLR, TTC, and HB represent red-light violations, time-to-collision conflicts, and hard-braking events.

The total multi-objective cost function is expressed as:

$$
C_{\text {total }}(t)=w_{d} D(t)+w_{f} F(t)+w_{s} S(t)
$$

where $w_{d}, w_{f}$, and $w_{s}$ denote the respective weighting coefficients for delay, fairness, and safety objectives.

This formulation captures the key challenges of mixed autonomy intersections-behavioral heterogeneity, safety-risk trade-offs, and multi-objective optimization under uncertainty.

## IV. Methodology

![](https://cdn.mathpix.com/cropped/b15ed1f1-05bc-47f2-a743-12773e67b058-04.jpg?height=273&width=653&top_left_y=730&top_left_x=1177)
Fig. 1. Graph Attention Network-Soft Actor-Critic framework

This study proposes a hybrid Graph Attention Network-Soft Actor-Critic (GAT-SAC) framework as shown in Figure 1 for adaptive traffic signal control in mixed autonomy environments containing both CAVs and HDVs. The methodology integrates graph-based spatial reasoning [35], entropyregularized reinforcement learning [31], and multi-objective optimization to enable scalable, fair, and safe traffic management. The framework comprises three principal components:

1) Traffic and environment modeling representing traffic flow states and its environment setting with intersections, lanes, and flow dependencies.
2) Graph Attention Network (GAT) encoder that models spatial correlations among intersections and lanes.
3) Soft Actor-Critic (SAC) reinforcement learning agent that optimizes lane flow allocation and signal timing policies.

A. Traffic and Environment Modeling

Traffic signal control inherently operates under conditions of partial observability. The complete state of the traffic network-including precise vehicle positions, speeds, accelerations, origins, destinations, and driver intentions-remains hidden from direct observation. The Partially Observable Markov Decision Process (POMDP) framework provides the theoretical foundation for decision-making under such uncertainty. The problem is modeled as a POMDP defined by the tuple ( $S, A, O, T, Z, R, \gamma$ ), where

- $S$ : State space
- A: Action space
- $O$ : Observation space
- $T: S \times A \times S \rightarrow[0,1]$ : Transition function
- $Z: S \times A \times O \rightarrow[0,1]$ : Observation function
- $R: S \times A \rightarrow \mathbb{R}$ : Reward function
- $\gamma \in[0,1)$ : Discount factor

State space is represented by $S_{t}=\left\{x_{i}^{t} \in \mathbb{R}^{d} \mid i=\right.$ $1,2, \ldots, N\}$ where $x_{i}$ denotes the feature vector for intersection or lane that $x_{i}=\left[\bar{v}_{i} / v_{0}, \rho_{i}, \gamma_{i}, q_{i}\right]$ with $\bar{v}_{i}$ as mean speed, $\rho_{i}$ as density, $\gamma_{i}$ as CAV ratio, and $q_{i}$ as queue length [54]. This representation captures both macroscopic and microscopic traffic characteristics. The action space is $a_{t}=\left\{a^{\text {lane }}, a^{\text {signal }}, a^{\text {conflict }}\right\}$ where $a^{\text {lane }}$ is the decision on lane change and flow control weights conditioned on the global intersection state $s_{t}, a^{\text {signal }}$ is the decision on signal change and phase duration, and $a^{\text {conflict }}$ representing conflicts resolution decisions. Observation Space is $o_{t}=$ $\left\{c_{1, t}, c_{2, t}, \ldots, c_{M, t}, \phi_{t}\right\}$ where $c_{m, t}$ the reading from vehicle $m$ at time $t$. The transition function is $T\left(s_{t+1} \mid s_{t}, a_{t}\right)=$ $P\left(s_{t+1} \mid s_{t}, a_{t}\right)$. The observation function is $Z\left(o_{t} \mid s_{t}, a_{t}\right)=$ $P\left(o_{t} \mid s_{t}, a_{t}\right)$ and the belief state representation is given by $b_{t}(s)=P\left(s_{t}=s \mid o_{1}, a_{1}, \ldots, o_{t}, a_{t-1}\right)$ and the belief next state is $b_{t+1}\left(s^{\prime}\right)=\eta \cdot Z\left(o_{t+1} \mid s^{\prime}, a_{t}\right) \sum_{s \in S} T\left(s^{\prime} \mid s, a_{t}\right) b_{t}(s)$.

A custom simulation environment was developed using the Gymnasium and SUMO (Simulation of Urban Mobility) version 1.15.0. The traffic network is modeled as a directed graph and vehicle motion follows the Intelligent Driver Model (IDM) to simulate realistic longitudinal dynamics. IDM allows for simulating a reasonable number of vehicles and episodes without excessive computational load, while still providing a more realistic foundation for vehicle movement than simple kinematic models. It can also serve as a basis for modeling HDV behavior. CAVs are modeled with reduced reaction times and smoother acceleration control, whereas HDVs exhibit stochastic variability to reflect human driving behavior.

## B. Graph Attention Network (GAT)

To capture spatial dependencies among vehicles and lanes, the intersection state is represented as a directed graph $\mathcal{G}_{t}=$ $\left(\mathcal{V}_{t}, \mathcal{E}_{t}\right)$, where nodes correspond to vehicles or lane segments, and edges represent car-following or crossing interactions and vehicle transitions. Each node $v_{i}$ is described by the normalized state vector $x_{i}$. Given input features $x_{i}$ and $x_{j}$, the unnormalized attention coefficient is computed as:

$$
e_{i j}=\operatorname{LeakyReLU}\left(a^{\top}\left[W x_{i} \| W x_{j}\right]\right)
$$

where $W$ is a learnable transformation and $a$ an attention vector. Coefficients are normalized via softmax:

$$
b_{i j}=\frac{\exp \left(e_{i j}\right)}{\sum_{k \in \mathcal{N}(i)} \exp \left(e_{i k}\right)}
$$

The updated node representation is:

$$
h_{i}=\sigma\left(\sum_{j \in \mathcal{N}(i)} b_{i j} W x_{j}\right)
$$

where $\sigma(\cdot)$ is the ELU activation, W is a learnable weight matrix, and $\mathcal{N}_{i}$ is the neighborhood of the node. To improve robustness, multi-head attention is used:

$$
h_{i}=\|_{k=1}^{K} \sigma\left(\sum_{j \in \mathcal{N}(i)} b_{i j}^{(k)} W^{(k)} x_{j}\right)
$$

where $K$ is the number of attention heads. Two-layer GATs with ( $K_{1}=4, K_{2}=1$ ) were empirically found to balance expressiveness and computational efficiency. In dynamic lane channelization, the output vector $h_{i}$ is used to assign lane types dynamically:

$$
\text { LaneType }_{i}=\arg \max _{l}\left(\operatorname{Softmax}\left(h_{i}\right)\right)
$$

where $l$ indexes possible lane configurations, such as CAV-only, HDV-only, or mixed-use lanes. This approach ensures separation of CAVs and HDVs, reducing collision risks and interference.

## C. Soft Actor-Critic (SAC) Reinforcement Learning

The SAC algorithm learns an optimal stochastic policy $\pi_{\theta}\left(a_{t} \mid s_{t}\right)$ with entropy regularization to promote exploration. It consists of a centralized critic, distributed actors (Q-networks), and a temperature parameter $\alpha$ controlling entropy contribution. The critic minimizes the soft Bellman residual:

$$
\mathcal{L}_{Q}=\mathbb{E}_{\left(s_{t}, a_{t}, r_{t}, s_{t+1}\right)}\left[\left(Q_{\phi}\left(s_{t}, a_{t}\right)-\left(r_{t}+\gamma V_{\psi}\left(s_{t+1}\right)\right)\right)^{2}\right] .
$$

The actor maximizes the entropy-regularized reward:

$$
\mathcal{L}_{\pi}=\mathbb{E}_{s_{t}}\left[\alpha \log \pi_{\theta}\left(a_{t} \mid s_{t}\right)-Q_{\phi}\left(s_{t}, a_{t}\right)\right] .
$$

The temperature $\alpha$ is adjusted automatically via:

$$
\mathcal{L}_{\alpha}=\mathbb{E}_{a_{t} \sim \pi_{\theta}}\left[-\alpha\left(\log \pi_{\theta}\left(a_{t} \mid s_{t}\right)+\mathcal{H}_{\text {target }}\right)\right] .
$$

## D. Integrated Framework

The proposed GAT-SAC framework is extended to a hierarchical decision system consisting of three layers:

- Lane Channelization: Uses GAT to classify lanes as CAVonly, HDV-only, or mixed-use based on embeddings.
- Flow Allocation: SAC allocates flow between lanes using learned weights $f_{i j}$.
- Signal Timing: SAC optimizes phase durations and switching decisions under safety constraints.

The training of SAC and its integration with GAT is described in Algorithm 1.

## V. Experiments and Results

This section presents the experimental results for hyperparameter setting, training outcomes, and performance analysis and comparison of the proposed Graph Attention Soft Actor-Critic (GAT-SAC) framework. The experiments are designed to rigorously evaluate control stability, safety, and efficiency under varying CAV penetration levels, traffic demand intensities, and reward-weighting conditions.

```
Algorithm 1 GAT-SAC for Multi-Agent Traffic Control with
Lane Changing and Signal Coordination
Require: Number of episodes \(N\), replay buffer size \(M\), batch
    size \(B\), warmup steps \(W\)
Require: GAT encoder \(\phi_{\theta}\), actor \(\pi_{\phi}\), critics \(Q_{\psi_{1}}, Q_{\psi_{2}}\), target
    critics \(Q_{\bar{\psi}_{1}}, Q_{\bar{\psi}_{2}}\)
    Initialize replay buffer \(\mathcal{D} \leftarrow \emptyset\)
    Initialize parameters \(\theta, \phi, \psi_{1}, \psi_{2}\)
    Set target networks: \(\bar{\psi}_{1} \leftarrow \psi_{1}, \bar{\psi}_{2} \leftarrow \psi_{2}\)
    for each episode \(e=1, \ldots, N\) do
        Reset environment: \(s_{0} \leftarrow\) env.reset()
        while episode not done do
            // Encode state using Graph Attention Network
    (GAT)
            \(\mathbf{X} \leftarrow\) TransformState \(\left(s_{t}\right)\)
            \(\mathbf{Z} \leftarrow \phi_{\theta}(\mathbf{X}, \mathcal{E}) \quad \triangleright\) Graph encoding of agents
            \(\mathbf{z} \leftarrow \frac{1}{K} \sum_{i} \mathbf{z}_{i} \quad \triangleright\) Aggregate embeddings
            // Policy outputs joint action vector
            \(a_{t}=\left[a^{\text {lane }}, a^{\text {signal }}, a^{\text {conflict }}\right] \sim \pi_{\phi}(\cdot \mid \mathbf{z})\)
            Apply lane-changing action \(a^{\text {lane }}\) to manage
    vehicle-level flow
            Adjust signal phase timing via \(a^{\text {signal }}\) for queue
    balancing
            Resolve intersection conflicts using \(a^{\text {conflict }}\)
            Execute action: \(\left(s_{t+1}, r_{t}, d_{t}\right) \leftarrow\) env.step \(\left(a_{t}\right)\)
            Compute reward: \(r_{t}=\) weighted sum of delay,
    throughput, and safety
            Store transition \(\left(\mathbf{z}, a_{t}, r_{t}, \mathbf{z}^{\prime}, d_{t}\right)\) in \(\mathcal{D}\)
            if \(|\mathcal{D}|>W\) then
                Sample mini-batch \(\mathcal{B} \sim \mathcal{D}\)
                Compute target \(y=r+\gamma(1-\)
    \(d)\left[\min _{i} Q_{\bar{\psi}_{i}}\left(\mathbf{z}^{\prime}, a^{\prime}\right)-\alpha \log \pi_{\phi}\left(a^{\prime} \mid \mathbf{z}^{\prime}\right)\right]\)
                Update critics: \(\mathcal{L}_{Q}=\sum_{i} \mathbb{E}\left[\left(Q_{\psi_{i}}(\mathbf{z}, a)-y\right)^{2}\right]\)
                Update actor: \(\mathcal{L}_{\pi}=\mathbb{E}\left[\alpha \log \pi_{\phi}(\tilde{a} \mid \mathbf{z})-\right.\)
    \(\left.\min _{i} Q_{\psi_{i}}(\mathbf{z}, \tilde{a})\right]\)
                Update temperature: \(\mathcal{L}_{\alpha}=\)
    \(-\mathbb{E}\left[\alpha\left(\log \pi_{\phi}(\tilde{a} \mid \mathbf{z})+\mathcal{H}_{\text {target }}\right)\right]\)
                Soft update: \(\bar{\psi}_{i} \leftarrow \tau \psi_{i}+(1-\tau) \bar{\psi}_{i}\)
            end if
        end while
    end for
    return trained policy \(\pi_{\phi}\)
```

This algorithm 1 presents the Graph Attention Network with Soft Actor-Critic algorithm for multi-intersection traffic signal control using the Intelligent Driver Model (IDM) car-following environment.

## A. Hyperparameter Optimization

We employ Optuna, a Bayesian optimization framework with Tree-structured Parzen Estimator (TPE) sampling, to systematically search the hyperparameter space.

The search space includes 12 parameters (Table I): learning rate and soft update rate use log-uniform distributions in ranges $\left[10^{-5}, 10^{-3}\right]$ and $[0.001,0.02]$ respectively, discount factor varies uniformly in [ $0.90,0.995$ ], batch size is selected categorically from \{32, 64, 128, 256 \}, and reward weights are

TABLE I Hyperparameter search space for Optuna optimization
| Parameter | Search Range | Distribution |
| :--- | :--- | :--- |
| Learning rate ( $\alpha_{l r}$ ) | $\left[10^{-5}, 10^{-3}\right]$ | Log-uniform |
| Soft update rate ( $\tau$ ) | [0.001, 0.02] | Log-uniform |
| Discount factor $(\gamma)$ | [0.90, 0.995] | Uniform |
| Batch size | \{32, 64, 128, 256\} | Categorical |
| Temperature ( $\alpha$ ) | [0.05, 0.5] | Uniform |
| Entropy multiplier | [0.3, 1.0] | Uniform |
| GAT hidden dim | \{64, 128, 256\} | Categorical |
| GAT dropout | [0.1, 0.5] | Uniform |
| Gradient clipping | [0.5, 2.0] | Uniform |
| Delay weight $\left(w_{d}\right)$ | [0.5, 2.0] | Uniform |
| Fairness weight $\left(w_{f}\right)$ | [0.1, 1.0] | Uniform |
| Safety weight $\left(w_{s}\right)$ | [1.0, 3.0] | Uniform |


TABLE II
Final hyperparameters after Optuna optimization
| Parameter | Default | Optimized |
| :--- | :--- | :--- |
| Learning rate | $1 \times 10^{-4}$ | $3 \times 10^{-5}$ |
| $\tau$ | 0.01 | 0.005 |
| $\gamma$ | 0.99 | 0.95 |
| Batch size | 256 | 64 |
| Target entropy | -8 | -4 |
| GAT hidden dim | 128 | 128 |
| Gradient clipping | 1.0 | 1.0 |


optimized in ranges [0.5, 2.0] for delay, [0.1, 1.0] for fairness, and [1.0, 3.0] for safety. The MedianPruner terminates unpromising trials after 40 episodes if performance falls below the median of previous trials, enabling efficient exploration of the search space. The objective function maximizes average normalized reward over the last 50 episodes with a throughput bonus. After 50 trials, the optimized hyperparameters (Table II) achieve an average reward of 0.45 compared to -12.3 with default parameters, representing a 103\% improvement. Key findings include reducing learning rate from $1 \times 10^{-4}$ to $3 \times 10^{-5}$, decreasing soft update rate $\tau$ from 0.01 to 0.005 for stability, lowering discount factor $\gamma$ from 0.99 to 0.95 to focus on immediate rewards, and reducing batch size from 256 to 64 for better gradient estimates.

Based on Table III, the proposed MARL demonstrates significant improvement throughout training. Average reward increased by 90.6\% with reduced variance, while average delay decreased by 38.9\%. Throughput improved by 2.8\% and safety violations reduced by 27.4\%. Stable critic and actor losses indicate consistent learning dynamics.

## B. Comparative Analysis

To verify efficiency of the proposed framework, its results are compared with traditional fixed-time control, and DQNbased reinforcement learning. For DQN, the traffic phase was selected from a discrete action space. Each simulation scenario ran for 1000 seconds, and vehicle flows were dynamically adjusted to reflect different CAV penetration rates. Performance was measured using four key metrics: average vehicle delay, fairness ratio (HDV delay to CAV delay), safety violations (based on time-to-collision), and a performance score function J, which integrates queue delay, flow variance, and safety costs. The core objective is to evaluate how each control

TABLE III
Performance comparison: Initial vs. Final training phases
| Metric | Initial (ep 1-20) | Final (ep 280-300) | Improvement |
| :--- | :--- | :--- | :--- |
| Avg. Reward | $-8.5 \pm 25.3$ | $-0.8 \pm 18.2$ | +90.6\% |
| Throughput (vehicles) | 56.2 ± 8.1 | $57.8 \pm 6.4$ | +2.8\% |
| Avg. Delay (s/ep) | $85.3 \pm 42.7$ | $52.1 \pm 28.3$ | -38.9\% |
| Safety Violations | $8.4 \pm 3.2$ | $6.1 \pm 2.5$ | -27.4\% |
| Critic Loss | 48.2 ± 2.1 | 47.1 ± 0.8 | Stable |
| Actor Loss | $-4.8 \pm 0.6$ | $-5.1 \pm 0.3$ | Stable |


method responds to varying CAV penetration rates (from 10\% to 100\%) in terms of key defined metrics.

The results in Table III demonstrate that the GAT-SAC method outperforms both MARL-DQN and fixed timing across multiple performance metrics. In terms of temporal efficiency, GAT-SAC demonstrates significant advantages, reducing average delay by 24.1\% compared to fixed timing and $51.7 \%$ compared to MARL-DQN. Figure 2 illustrates the relationship between the percentage of CAVs in the traffic flow and the average delay experienced by vehicles at an intersection, comparing three different traffic control methods.

![](https://cdn.mathpix.com/cropped/b15ed1f1-05bc-47f2-a743-12773e67b058-07.jpg?height=563&width=866&top_left_y=1098&top_left_x=183)
Fig. 2. Average delay versus CAV penetration rate for different control strategies. The figure compares the average vehicle delay under three control methods-Fixed Timing, MARL-DQN, and GAT-SAC-across varying connected autonomous vehicle (CAV) penetration rates. The GAT-SAC approach consistently achieves the lowest delay, demonstrating improved efficiency as CAV participation increases.

The fixed timing method shows the least sensitivity to changes in CAV penetration, with its average delay decreasing at a slower rate compared to the other methods. The MARL-DQN method demonstrates an intermediate level of improvement in average delay as CAV penetration increases. The method's effectiveness becomes particularly pronounced in high-density scenarios where it maintains a 36.6\% reduction in delay during heavy traffic conditions relative to the nextbest approach. While all methods show improved performance with increasing CAV penetration, GAT-SAC achieves the most dramatic enhancements by cutting delays by 65.9\% when moving from 0\% to 100\% CAV penetration. This scalability suggests the method's particular suitability for future autonomous vehicle-dominated traffic ecosystems. GAT-SAC achieves a reduction in HDV delays of $6.9 \%$ and CAV delays of 15.9\% compared to MARL-DQN.

The evaluation reveals an interesting trade-off in system fairness, where GAT-SAC's superior efficiency comes with an 11.2\% wider HDV-to-CAV delay ratio compared to MARL-DQN. GAT-SAC maintains robust safety performance, achieving a 13.1\% reduction in traffic violations compared to MARL-DQN, and shows its optimization framework successfully balances multiple competing objectives. GAT-SAC demonstrates a remarkable performance, scoring $16.9 \%$ higher than MARL-DQN and showing a significant $40.9 \%$ improvement over fixed timing. The method has performed exceptionally well in all tested situations, from light to heavy traffic, and with different levels of autonomy integration. This impressive versatility highlights GAT-SAC as a strong candidate for the future of traffic management systems, especially as we move towards environments with mixed autonomy. However, the fairness trade-off observed may be something to consider in specific deployment scenarios.

![](https://cdn.mathpix.com/cropped/b15ed1f1-05bc-47f2-a743-12773e67b058-07.jpg?height=655&width=883&top_left_y=1347&top_left_x=1087)
Fig. 3. Safety performance comparison across different control strategies. The figure presents the number of safety violations and normalized violations for Fixed Timing, MARL-DQN, and GAT-SAC control methods. The GAT-SAC approach achieves the lowest safety and normalized violations, indicating enhanced operational safety and stability in mixed-autonomy traffic environments.

The safety performance is illustrated in the Figure 3. The results show that achieves the lowest normalized safety violations (3.58 per 100 vehicles), demonstrating a 29.2\% improvement over fixed timing (5.06 violations) and a 13.1\% improvement over MARL-DQN (4.12 violations). In contrast, MARL-DQN shows moderate safety gains over fixed timing but struggles to balance fairness at higher penetration rates. These findings emphasize the dual benefits of GAT-SAC in
enhancing both safety and fairness, though it's important to note that fairness may gradually decrease as penetration levels rise. This trade-off indicates that GAT-SAC is particularly well-suited for mixed-autonomy traffic situations where safety is the top priority. For practical implementation, this suggests that GAT-SAC could work effectively in busy urban areas, although adjustments to maintain fairness may be necessary in situations where equity is a concern.

## C. Experiments on Environment Setup

Two distinct traffic control scenarios were implemented to evaluate the performance of the proposed MARL control framework:

1) Simple Intersection Model: A baseline configuration with fundamental vehicle movement dynamics and basic traffic flow parameters. Standardized 12 lane- fourapproach intersection model that accurately reflects realworld urban traffic dynamics.
2) Car-Following Model: An advanced configuration of Standardized 12 lane- four-approach intersection model incorporating Intelligent Driver Model dynamics, lanechanging behavior, and enhanced lane changing the conflict resolution logics to work with the car-following model's outputs and potentially include more detailed intersection crossing behavior.

Both models were trained using the GAT-SAC algorithm with identical network architectures and hyperparameters to ensure fair comparison. Training was conducted for approximately 300 episodes in each scenario. Each approach contained three lanes corresponding to distinct movement types-left-turn, through, and right-turn-resulting in a total of twelve lanes. Lane lengths were fixed at 300meter, consistent with conventional urban design guidelines [55]. This geometry ensured realistic queue formation, acceleration, and clearance characteristics, allowing direct translation of simulated behaviors to real-world intersections.

Vehicle dynamics followed an enhanced IDM variant with distinct behavioral parameters for HDVs and CAVs. The time-headway parameters were set to $T_{\mathrm{HDV}}=1.5$ second and $T_{\text {CAV }}=0.8$ second, respectively, capturing the superior perception-reaction and coordination abilities of CAVs [14], [56].

CAVs were modeled with idealized Vehicle-to-Infrastructure (V2I) communication at 10hertz, sharing positional, kinematic, and intention data. This configuration assumed perfect communication reliability and negligible latency, isolating control performance from external disturbances. A layered safety validation mechanism was integrated, incorporating Time-toCollision (TTC) checks, minimum gap enforcement, and intervehicle clearance validation to ensure that all control actions adhered to safe operational bounds during simulation.

The comparative performance analysis, summarized in Table V, reveals significant insights into the models' capabilities:

The experimental results demonstrate that the Car-Following Model achieved superior operational efficiency despite comparable training stability. Key observations include:

- Traffic Flow Efficiency: The Car-Following Model showed a 3.7\% improvement in throughput and 5.5\% reduction in average delay, indicating better traffic flow management under realistic driving dynamics.
- Training Consistency: Both models maintained stable learning dynamics, as evidenced by consistent critic losses (47.1 vs 47.3) and actor losses (-5.0 vs -5.2), confirming the robustness of the MARL approach.
- Behavioral Realism: The Car-Following Model's incorporation of IDM dynamics and lane-changing behavior provided more realistic vehicle interactions, contributing to improved traffic metrics despite slightly lower final reward values.

The marginal difference in final reward values (-0.8 vs -1.979) can be attributed to the more complex state space and additional constraints in the Car-Following Model, which introduced stricter safety and behavioral requirements that slightly penalized the reward signal while improving actual traffic performance.

## D. Traffic State Visualization

Figure 4 and Figure 5 illustrate the spatial distribution of vehicles at a representative simulation step $(t=200)$ under different traffic conditions and CAV penetration levels. Blue markers denote CAVs, while red markers indicate HDVs. The central black box represents the intersection control zone. Figure 4 WHICH IS corresponding to a scenario with moderate traffic flow and a higher CAV ratio, vehicles are more evenly distributed across approaches, and the overall throughput reaches 292 with only 42 vehicles present in the system. This configuration demonstrates efficient traffic progression and reduced congestion, highlighting the agent's ability to coordinate phase switching effectively when CAV communication is more prevalent.

Conversely, Figure 5 represents a denser traffic condition with a lower proportion of CAVs. Here, 87 vehicles are present with a throughput of 257, indicating increased queue formation and slower discharge rates. The higher vehicle accumulation around the intersection reflects the limitations of the control strategy when HDV dominance reduces cooperative maneuvering and responsiveness to the signal decisions.

Overall, these visualizations confirm that CAV presence significantly enhances intersection efficiency by improving coordination and reducing average delay. The GAT-SAC controller adapts more effectively in mixed-autonomy environments with higher CAV penetration, achieving smoother traffic flow and better utilization of the green phase.

## E. CAV Penetration Rate Analysis

This section presents the evaluation results of the proposed GAT-SAC-based traffic control framework under varying CAV penetration rates ranging from 0\% to 100\%. The performance metrics include average episode reward, total delay, throughput, and safety violations. Figure 6 visualizes the impact of CAV penetration on each of these metrics, while Table VI summarizes the corresponding numerical results.

TABLE V
Performance Comparison of Traffic Control Models
| Metric | Simple Intersection | Car-Following Model |
| :--- | :--- | :--- |
| Total Training Episodes | 300 | 288 |
| Best Average Reward | 12.768 | 12.768 |
| Final Average Reward | $-0.8 \pm 18.2$ | -1.979 |
| Throughput (vehicles/episode) | $57.8 \pm 6.4$ | 59.95 |
| Average Delay (seconds) | $52.1 \pm 28.3$ | 49.25 |
| Critic Loss | $47.1 \pm 0.8$ | 47.2789 |
| Actor Loss | -5.0 | -5.2301 |
| Entropy Coefficient ( $\alpha$ ) | - | 0.9384 |


![](https://cdn.mathpix.com/cropped/b15ed1f1-05bc-47f2-a743-12773e67b058-09.jpg?height=730&width=853&top_left_y=627&top_left_x=172)
Fig. 4. High CAV penetration (60-80\%) scenario showing balanced flow and stable queue distributions. Throughput reached 87 vehicles per simulation cycle, indicating efficient coordination under mixed autonomy.

1) Reward and Delay Analysis: The mean reward, which reflects the overall optimization performance of the agent, shows non-monotonic behavior with increasing CAV penetration. The best reward value (-341.6) is observed at a 60\% CAV ratio, suggesting that moderate CAV penetration provides the most favorable trade-off between control stability and system adaptability. At very low or very high CAV penetration levels, the reward slightly deteriorates, indicating that either excessive heterogeneity (low penetration) or lack of diversity (full autonomy) might limit learning generalization.

Total delay generally decreases from the baseline (0\% CAV) to 20-60\% CAV, with the lowest average delay of 2930.7 seconds at $20 \%$ penetration. Beyond this point, delay slightly increases again, likely due to network saturation and higher vehicle coordination overhead among fully autonomous agents.
2) Throughput and Safety Performance: Throughput remains relatively stable across all penetration levels, varying between 55.6 and 56.5 vehicles per minute. This stability suggests that the proposed control algorithm maintains efficient traffic flow regardless of the vehicle composition.

Safety violations show a noticeable decrease as CAV ratio increases from 0\% to 40\%, dropping from 5539.85 to 4816.75 on average. This improvement reflects the cooperative driving and reduced reaction delays enabled by CAVs. However, at

![](https://cdn.mathpix.com/cropped/b15ed1f1-05bc-47f2-a743-12773e67b058-09.jpg?height=730&width=853&top_left_y=627&top_left_x=1100)
Fig. 5. Moderate CAV penetration (40-50\%) scenario dominated by HDVs with visible queuing and less synchronized flow. Throughput achieved 42 vehicles, constrained by limited cooperative control.

100\% CAV penetration, safety violations increase again to 5416.95, implying that over-coordination among autonomous agents might introduce unexpected collective behaviors under certain dynamic conditions.

Table VI presents the complete results across all tested configurations. The metrics evaluated include: (1) mean reward, representing overall system performance; (2) total delay in seconds; (3) throughput measured in vehicles per minute; and (4) safety violations count.
3) Mean Reward Analysis: Figure 6 (left panel) illustrates the non-monotonic relationship between CAV penetration rate and mean reward. Notably, the 60\% configuration achieved the best performance (-341.62 ± 202.13), marginally outperforming the baseline (-344.46 ± 287.17). Conversely, the 40\% penetration rate exhibited the worst performance (-472.02±365.79), representing a 37\% degradation compared to the best configuration.

The 60\% configuration also demonstrated the lowest standard deviation (202.13), suggesting more stable and predictable system behavior compared to other configurations. This stability is particularly noteworthy given that the baseline system showed 42\% higher variance.
4) Traffic Delay Performance: The total delay metric, shown in Figure 6 (right panel), revealed that the 20\% CAV penetration achieved the minimum delay of $2930.7 \pm 622.29$

## CAV Penetration Rate Impact Analysis

![](https://cdn.mathpix.com/cropped/b15ed1f1-05bc-47f2-a743-12773e67b058-10.jpg?height=1375&width=1788&top_left_y=335&top_left_x=170)
Fig. 6. Impact of CAV Penetration Rate on Traffic Performance Metrics. The figure illustrates the effect of varying Connected and Autonomous Vehicle (CAV) penetration rates (0\%-100\%) on four key performance indicators: mean reward, total delay, safety violations, and throughput. Error bars denote one standard deviation across 20 simulation runs per configuration. The fifth subplot presents normalized multi-metric performance (0-100 scale) to facilitate cross-metric comparison, where higher values indicate better performance. Overall, performance improves up to approximately 60\% CAV penetration, beyond which gains stabilize, suggesting a critical threshold for effective system-wide coordination in mixed traffic environments.

seconds, representing a 13.3\% improvement over the baseline. However, as penetration increased beyond 20\%, delays gradually increased, with the 100\% configuration showing delays comparable to the baseline (3306.95 seconds).

This pattern suggests that modest CAV adoption provides the most significant delay reduction benefits, while higher penetration rates do not maintain this advantage. The increasing standard deviations at higher penetration rates (reaching 997.30 seconds at $80 \%$ ) indicate greater variability in system response.
5) Safety Performance: Figure 6 (left panel) demonstrates consistent safety improvements with CAV adoption. All CAV configurations reduced safety violations compared to the baseline, with reductions ranging from 9.3\% (20\% penetration) to 13.0\% (40\% penetration). The 40\% configuration achieved the minimum safety violations (4816.75 ± 1570.03), though the 60\% configuration provided a similar level of safety $(4930.55 \pm 804.08)$ with significantly lower variance.

The substantial reduction in standard deviation for the 60\% configuration (804.08 vs. 1570.03 for 40\%) suggests more reliable safety performance, which may be more valuable in practice than marginal improvements in mean values.
6) Throughput Stability: As shown in Figure 6 (right panel), throughput remained remarkably stable across all configurations, varying only between 55.6 and 56.25 vehicles per minute (a 1.2\% range). This minimal variation suggests that the system operates near capacity regardless of CAV penetration rate, and that throughput is likely constrained

TABLE VI
Performance metrics for different CAV penetration rates (20 runs per configuration)
| CAV | Reward |  | Total Delay (s) |  | Throughput (veh/min) |  | Safety Violations |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Rate | Mean | Std | Mean | Std | Mean | Std | Mean | Std |
| 0\% | -344.46 | 287.17 | 3381.1 | 726.68 | 56.5 | 5.36 | 5539.85 | 1179.22 |
| 20\% | -384.07 | 413.51 | 2930.7 | 622.29 | 56.0 | 7.10 | 5024.8 | 1236.74 |
| 40\% | -472.02 | 365.79 | 3206.55 | 713.80 | 55.6 | 7.83 | 4816.75 | 1570.03 |
| 60\% | -341.62 | 202.13 | 3087.8 | 928.38 | 55.95 | 7.13 | 4930.55 | 804.08 |
| 80\% | -424.91 | 320.66 | 3172.4 | 997.30 | 56.0 | 9.46 | 4989.65 | 1176.62 |
| 100\% | -414.12 | 373.82 | 3306.95 | 737.94 | 56.25 | 7.05 | 5416.95 | 1009.61 |


by physical infrastructure rather than vehicle coordination capabilities.

The $100 \%$ CAV configuration achieved the highest throughput (56.25±7.05 vehicles/minute), though this represents only a marginal $0.4 \%$ improvement over the baseline. The increasing standard deviations at higher penetration rates indicate greater variability in throughput performance.

## F. Analysis of Multi-Objective Cost Components

Figure 7 illustrates the variation of the average cost components and the total multi-objective cost across different experimental configurations with varying CAV penetration rates (0.0, 0.5, and 1.0) and traffic densities (low, medium, and high). The cost terms represent the weighted aggregation of delay, fairness, and safety objectives as defined in Equation 4.

1) Delay Cost $(D(t))$ : The delay cost remains relatively stable across scenarios, generally ranging between 7 and 12, with slightly higher values under high-density conditions. The lowest delay cost (7.38) occurs for the CAV0.5-low configuration, reflecting improved flow due to partial CAV coordination. In contrast, fully human-driven (CAV0.0) and fully autonomous (CAV1.0) settings at high density produce higher delay costs (11.37 and 11.14, respectively), indicating that extreme homogeneity without mixed negotiation can reduce efficiency under congestion.
2) Fairness Cost $(F(t))$ : Fairness cost values are consistently low (< 1) across all experiments, signifying that the proposed GAT-SAC controller achieves robust performance between HDVs and CAVs. Minor increases in fairness cost under high CAV ratios are attributed to reduced heterogeneity, which limits lane-level interaction diversity and increases local imbalance among flows.
3) Safety Cost $(S(t))$ : Safety cost exhibits the highest variability, dominating the total cost trends. The lowest safety cost (18.70) is again observed for CAV0.5-low, while the highest (62.10) occurs for CAV1.0-high. This suggests that partial CAV penetration fosters cooperative behavior and smoother deceleration patterns, whereas extreme CAV or HDV dominance can lead to increased stop-and-go events and higher conflict frequency.
4) Total Multi-Objective Cost ( $C_{\text {total }}$ ): The overall cost follows the same pattern as the safety component, reaffirming its dominant contribution in the total performance measure. The CAV0.5-low configuration yields the minimum total cost (45.27), corresponding to the highest overall reward (51.09). Conversely, CAV0.0-high and CAV1.0-high scenarios exhibit the highest total costs (136.68 and 136.93, respectively), confirming that balanced mixed autonomy enhances stability and intersection efficiency.

These results demonstrate the interdependence between safety and efficiency objectives in the multi-objective framework. While fairness remains stable, the safety term largely dictates total cost fluctuations. The agent effectively minimizes total cost in partially mixed traffic environments by exploiting cooperative lane negotiation among CAVs and adaptive phase selection. However, extreme traffic densities or homogeneous vehicle types reduce performance due to either lack of coordination (HDV-only) or excessive synchronization (CAV-only).

## G. Overall Summary and Discussion

The experimental findings collectively demonstrate the benefits of integrating Graph Attention Networks (GAT) with Soft Actor-Critic (SAC) reinforcement learning for intelligent traffic control under varying levels of Connected and Autonomous Vehicle (CAV) penetration. The comparison between the proposed technique and fixed timing and MARL-DQN reveals substantial improvements in delay reduction.

When evaluating traffic performance metrics across different CAV penetration levels, the results reveal a non-monotonic relationship between automation and system efficiency. Performance initially improves as the proportion of CAVs increases, reaching an optimal point near 60\%, after which the gains stabilize or slightly decline in full automation. This pattern challenges the assumption that higher automation uniformly enhances efficiency, suggesting that mixed-traffic interactions produce complex behavioral dynamics between autonomous and human-driven vehicles.

The poor performance observed at 40\% CAV penetration indicates a transitional instability regime, where coordination among autonomous agents is insufficient to overcome the disruptions caused by heterogeneous human behavior. Conversely, at approximately 60\% penetration, CAVs achieve a critical density that allows for effective cooperative control, resulting in the best overall performance-high mean reward, low delay, and reduced variance. This level represents a balance where CAV coordination is strong enough to influence overall traffic flow, yet human behavior remains sufficiently predictable for stable interactions. From a deployment standpoint, moderate penetration levels between 50-70\% may thus deliver most of the benefits of automation even before full adoption.

Interestingly, the configuration minimizing delay (20\%) differs from that maximizing overall reward (60\%). The 20\% sce-

![](https://cdn.mathpix.com/cropped/b15ed1f1-05bc-47f2-a743-12773e67b058-12.jpg?height=559&width=1699&top_left_y=196&top_left_x=213)
Fig. 7. Average cost components (left) and total multi-objective cost (right) under varying CAV penetration and traffic density.

nario likely benefits from localized smoothing effects, where a few strategically positioned CAVs reduce shockwaves and improve flow efficiency. However, system-wide coordination and safety stability emerge only when CAV density is higher, reinforcing the multi-objective trade-offs between throughput, delay, and reliability.

Throughput remained nearly constant across all configurations (within 1.2\%), suggesting that the network operates close to its physical capacity. This indicates that CAV technology primarily enhances traffic reliability, safety, and temporal efficiency rather than increasing throughput under saturated conditions. Consistent with traffic flow theory, once infrastructure constraints dominate, behavioral improvements yield diminishing returns in capacity.

Finally, the reduction in performance variance-especially at 60\% CAV penetration and under GAT-SAC control-demonstrates enhanced reliability and policy robustness. In practice, such consistency is as valuable as mean improvements, as it ensures predictable operation and user satisfaction. Nevertheless, these findings are derived from idealized simulations assuming perfect sensing and communication. Future research should therefore investigate heterogeneous driver models, imperfect connectivity, and real-world signal dynamics to validate scalability and robustness under practical constraints.

## VI. Conclusion and Future Work

This paper proposed an integrated Graph Attention Network-based Soft Actor-Critic (GAT-SAC) multi-agent reinforcement learning framework for smart management of mixed autonomy traffic with human-driven vehicles (HDVs) and connected autonomous vehicles (CAVs). The proposed decentralized platform enables the controller to learn spatial and relational dependencies between traffic entities and propose the best strategies considering delay, fairness, and safety cost for lane channelization, flow allocation, and traffic signal timing. This system and its efficiency are tested in the developed simulation environment incorporating realistic vehicle dynamics through the Intelligent Driver Model (IDM), lane-changing behavior, and conflict resolution mechanisms. The experimental evaluation, including hyperparameter optimization, baseline comparison, environment setting, and CAV penetration analysis revealed this framework effectively balances competing objectives, enabling the agent to learn traffic control strategies that improved overall performance. The results revealed that the safety cost dominated the total cost landscape, followed by delay, while fairness remained relatively low but consistent. Among all tested scenarios, the configuration with 50\% Connected and Autonomous Vehicle (CAV) penetration achieved the lowest average total cost, indicating an optimal trade-off between safety and efficiency in mixed-traffic environments. These findings confirm that the multi-objective cost design successfully aligns reinforcement learning objectives with real-world traffic management goals, leading to more stable, equitable, and safer intersection operations.

Building upon the current framework, several avenues for advancement can be followed to enhance the robustness and scalability of the proposed intelligent signal control in mixedtraffic environments. For example, more sophisticated carfollowing, lane-changing, and intersection negotiation models can be included for both human-driven and autonomous vehicles to better capture realistic mixed-traffic dynamics. The proposed framework can be also extended to include cooperative or semi-autonomous CAV agents that interact directly with the signal controller, enhancing multi-agent coordination capabilities. Training can also be optimized by conducting systematic ablation studies to quantify the contributions of GAT architecture, observation features, and reward components, coupled with advanced training methods such as curriculum learning, transfer learning, and hyperparameter optimization.

In summary, this research establishes a strong foundation for intelligent, adaptive, and safe traffic signal control in mixed autonomy scenarios. The proposed GAT-SAC architecture demonstrates the potential of graph-based reinforcement learning in handling complex traffic interactions. Future advancements in adaptive control, agent cooperation, and infrastructure co-optimization will be key to realizing practical, real-world deployment of intelligent intersection management systems.

## References

[1] F. V. Webster, Traffic Signal Settings. London, U.K.: Road Research Laboratory, 1958.
[2] P. B. Hunt, D. I. Robertson, R. D. Bretherton, and R. I. Winton, "Scoot-a traffic responsive method of coordinating signals," TRRL Laboratory, Tech. Rep. 1014, 1981.
[3] P. R. Lowrie, "The sydney coordinated adaptive traffic system - principles, methodology, algorithms," in Proceedings of the International Conference on Road Traffic Signaling. London, UK: Institution of Electrical Engineers, 1982, p. 67-70.
[4] A. G. Sims, "The sydney coordinated adaptive traffic system," in Proc. IFAC/IFIP/IFORS Symp. Control in Transportation Systems, 1979, pp. 27-34.
[5] M. Papageorgiou, H. Gartner, and A. Messmer, "Review of road traffic control strategies," Proceedings of the IEEE, vol. 91, no. 12, pp. 2043-2066, Dec 2003.
[6] S. E. Shladover, "Connected and automated vehicle systems: Introduction and overview," Journal of Intelligent Transportation Systems, vol. 22, no. 3, pp. 190-200, 2018.
[7] A. Talebpour and H. S. Mahmassani, "Influence of connected and autonomous vehicles on traffic flow stability and throughput," Transp. Res. Part C Emerg. Technol., vol. 71, pp. 143-163, Oct 2016.
[8] W. Tong, A. Hussain, W. X. Bo, and S. Maharjan, "Artificial intelligence for vehicle-to-everything: A survey," IEEE Access, vol. 7, pp. 10 823-10843, 2019.
[9] Y. Li and Q. Liu, "Intersection management for autonomous vehicles with vehicle-to-infrastructure communication," PLOS ONE, vol. 15, no. 7, p. e0235644, Jul 2020.
[10] P. L. Olson and M. Sivak, "Perception-response time to unexpected roadway hazards," Hum. Factors, vol. 28, no. 1, pp. 91-96, Feb 1986.
[11] H. Farah, A. Polus, and M. A. Cohen, "Development of an infrastructure coefficient by an analytic hierarchy process and its relationship to safety," IATSS Research, vol. 31, no. 1, pp. 12-22, 2007.
[12] A. Olia, S. N. Razavi, B. Abdulhai, and H. Abdelgawad, "Traffic capacity implications of automated vehicles mixed with regular vehicles," Journal of Intelligent Transportation Systems, vol. 23, no. 3, pp. 294-305, 2019.
[13] H. Li, J. Wen, and M. Dai, "A heterogeneous continuum traffic flow model considering mixed automated and human-driven vehicles," Ap-plied Mathematical Modelling, vol. 77, pp. 178-193, 2020.
[14] M. Treiber, A. Henning, D. Helbing, and B. Rohrbach, "Congested traffic states in empirical observations and microscopic simulations," Physical Review E, vol. 62, no. 2, pp. 1805-1824, Aug 2000.
[15] A. Kesting, M. Treiber, M. Schönhoff, and D. Helbing, "General lane-changing model mobil for car-following models," Transportation Research Part B: Methodological, vol. 41, no. 6, pp. 668-684, Jul 2007.
[16] K. Zhang, Z. Yang, and T. Basar, "Fairness in mixed autonomy traffic systems," Transportation Research Part C: Emerging Technologies, vol. 121, p. 102872, 2020.
[17] X. Chen, H. Liu, and Y. Zhang, "Equity-aware traffic control in mixed autonomy systems," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 8, pp. 10245-10258, 2021.
[18] T. Litman, "Evaluating transportation equity: Guidance for incorporating distributional impacts," World Transport Policy \& Practice, vol. 21, no. 2, pp. 15-26, 2015.
[19] J. Archer, "Indicators for traffic safety assessment and prediction," Accident Analysis \& Prevention, vol. 37, no. 2, pp. 294-303, 2005.
[20] B. E. Porter and K. J. England, "A comprehensive review of red-light running behavior," Journal of Safety Research, vol. 45, pp. 105-111, 2013.
[21] J. C. Hayward, "Near-miss determination through use of a scale of danger," Traffic Engineering \& Control, vol. 13, no. 11, pp. 520-523, 1972.
[22] X. Chen et al., "Network-level safety metrics for overall traffic safety assessment: A case study," IEEE Access, vol. 11, pp. 17755-17778, 2023.
[23] L. Fan, Y. Yang, H. Ji, and S. Xiong, "Research on cooperative control of traffic signals based on deep reinforcement learning," in Proc. IEEE Data Driven Control and Learning Systems Conf. (DDCLS), Xiangtan, China, May 2023, pp. 1608-1612.
[24] R. Wang et al., "Multi-agent reinforcement learning for edge information sharing in vehicular networks," Digit. Commun. Netw., vol. 8, no. 3, pp. 267-277, Jun 2022.
[25] K. Ahmadi and V. H. Allan, "Smart city: Application of multi-agent reinforcement learning systems in adaptive traffic management," in Proc.IEEE Int. Smart Cities Conf. (ISC2), Manchester, United Kingdom, Sep 2021, pp. 1-7.
[26] M. Tan, "Multi-agent reinforcement learning for traffic light control," in Machine Learning: ECML-93, P. B. Brazdil, Ed. Berlin, Heidelberg: Springer, 1993, pp. 348-363.
[27] T. L. Thorpe, "Vehicle traffic light control using sarsa," in Proc. IEEE Intelligent Transportation Systems Conference (ITSC), 1996, pp. 45-50.
[28] W. Li, R. He, Q. Liu, and X. Ma, "Traffic signal control via deep qnetwork," in Proc. IEEE Intelligent Transportation Systems Conference (ITSC), 2016, pp. 247-252.
[29] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.
[30] V. Mnih et al., "Asynchronous methods for deep reinforcement learning," in Proc. International Conference on Machine Learning (ICML), 2016, pp. 1928-1937.
[31] T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, "Soft actor-critic: Offpolicy maximum entropy deep reinforcement learning with a stochastic actor," arXiv:1801.01290, Aug 2018.
[32] H. Wei, W. Cai, V. S. Sheng, and Y. Yu, "An efficient soft actorcritic algorithm for traffic signal control," in Proc. IEEE Intelligent Transportation Systems Conference (ITSC), 2019, pp. 1876-1881.
[33] S. Chen et al., "Graph neural network and reinforcement learning for multi-agent cooperative control of connected autonomous vehicles," Comput.-Aided Civ. Infrastruct. Eng., vol. 36, no. 7, pp. 838-857, Jul 2021.
[34] J. Gao et al., "A review of graph-based multi-agent pathfinding solvers: From classical to beyond classical," Knowl.-Based Syst., vol. 283, p. 111121, Jan 2024.
[35] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, "Graph attention networks," arXiv:1710.10903, Feb 2018. [Online]. Available: http://arxiv.org/abs/1710.10903
[36] Y. Li, D. Yu, C. Shahabi, and Y. Liu, "Diffusion convolutional recurrent neural network: Data-driven traffic forecasting," in Proc. ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), 2017, pp. 629-637.
[37] B. Yu, H. Yin, and Z. Li, "Spatio-temporal graph convolutional networks for traffic flow forecasting," in Proc. Neural Information Processing Systems (NeurIPS), 2019, pp. 7053-7063.
[38] X. Chen, X. Yao, Z. Li, and K. Q. Li, "Urban traffic signal control based on graph convolutional network and deep reinforcement learning," IEEE Transactions on Intelligent Transportation Systems, vol. 22, no. 1, pp. 580-593, Jan 2021.
[39] S. W. Ham and D.-K. Kim, "Rethinking traffic speed prediction with traffic flow-aware graph attention networks," in Proc. IEEE Int. Conf. Intell. Transp. Syst. (ITSC), Bilbao, Spain, Sep 2023, pp. 4770-4775.
[40] Y. Song et al., "Graph attention informer for long-term traffic flow prediction under the impact of sports events," Sensors, vol. 24, no. 15, p. 4796, Jul 2024.
[41] T. Zhang et al., "Quantifying and mitigating unfairness in urban traffic control via multi-agent reinforcement learning," Nature Communications, vol. 12, no. 1, p. 7234, Dec 2021.
[42] D. Chen, T. Xu, S. Ma, X. Gao, and G. Zhao, "Research on intelligent signal timing optimization of signalized intersection based on deep reinforcement learning using floating car data," Transp. Res. Rec. J. Transp. Res. Board, vol. 2678, no. 12, pp. 1126-1147, Dec 2024.
[43] J. N. Foerster, G. Yannakakis, N. Tardif, M. Whittle, J. Scholz, and S. Whiteson, "Coma: Counterfactual multi-agent policy gradients," in Proc. AAAI Conference on Artificial Intelligence and Multi-Agent Systems, 2018, pp. 232-240.
[44] H. Wei, S. Chen, W. Cai, and V. S. Sheng, "Hierarchical reinforcement learning for traffic signal control at isolated intersections," in Proc. IEEE Intelligent Vehicles Symposium (IV), 2021, pp. 1326-1331.
[45] M. Defferrard, X. Bresson, and P. Vandergheynst, "Convolutional neural networks on graphs with fast localized spectral filtering," in Advances in Neural Information Processing Systems, vol. 29, 2016, pp. 3844-3852.
[46] K. Xu, W. Hu, J. Leskovec, and S. Jegelka, "How powerful are graph neural networks?" in International Conference on Learning Representations, 2018.
[47] E. V. N. Jyothi, "A graph neural network-based traffic flow prediction system with enhanced accuracy and urban efficiency," J. Electr. Syst., vol. 19, no. 4, pp. 336-349, Jan 2024.
[48] Z. Wang, J. Guo, Z. Hu, H. Zhang, J. Zhang, and J. Pu, "Lane transformer: A high-efficiency trajectory prediction model," IEEE Open J. Intell. Transp. Syst., vol. 4, pp. 2-13, 2023.
[49] Transportation Research Board, Highway Capacity Manual, 7th ed. Washington, DC, USA: National Academies Press, 2022.

[50] J. Jiang et al., "Integrated decision and control at multi-lane intersections with mixed traffic flow," J. Phys. Conf. Ser., vol. 2234, no. 1, p. 012015, Apr 2022.
[51] D. Tian and B. Zheng, "Path planning and collision avoidance approach for a multi-agent system in grid environments," J. Phys. Conf. Ser., vol. 2816, no. 1, p. 012012, Aug 2024.
[52] S. Shirasaka, N. Kodama, and T. Harada, "Distributed traffic signal control with fairness using deep reinforcement learning," in Proc. SICE Int. Symp. Control Syst. (ISCS), Kusatsu, Japan, Mar 2023, pp. 117-122.
[53] X. Chen, H. Liu, and Y. Zhang, "Equity-aware traffic control in mixed autonomy systems," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 8, pp. 10 245-10258, 2021.
[54] J. Li et al., "Road traffic flow prediction based on dynamic spatiotemporal graph attention network," Scientific Reports, vol. 13, p. 15509, 2023.
[55] R. P. Roess, E. S. Prassas, and W. R. McShane, Traffic Engineering, 4th ed. Upper Saddle River, NJ: Pearson, 2011.
[56] H. Li, J. Wen, and M. Dai, "Mixed platoon control of automated and human-driven vehicles at a signalized intersection: Dynamical analysis and optimal control," Transportation Research Part C: Emerging Technologies, vol. 141, p. 103697, 2022.

[^0]:    Industrial and Systems Engineering Department, Oakland University, MI, USA. E-mail: nezamoddini@oakland.edu.

