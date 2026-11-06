# Smart Traffic Signals: Comparing MARL and Fixed-Time Strategies 

Saahil Mahato<br>Keele University<br>Suryabinayak, Bhaktapur, Nepal<br>mahatosaahil4@gmail.com


#### Abstract

Urban traffic congestion, particularly at intersections, significantly affects travel time, fuel consumption, and emissions. Traditional fixed-time signal control systems often lack the adaptability to effectively manage dynamic traffic patterns. This study explores the application of multi-agent reinforcement learning (MARL) to optimize traffic signal coordination across multiple intersections within a simulated environment. A simulation was developed to model a network of interconnected intersections with randomly generated vehicle flows to reflect realistic traffic variability. A decentralized MARL controller was implemented in which each traffic signal operates as an autonomous agent, making decisions based on local observations and information from neighboring agents. Performance was evaluated against a baseline fixed-time controller using metrics such as average vehicle wait time and overall throughput. The MARL approach demonstrated statistically significant improvements, including reduced average waiting times and improved throughput. These findings suggest that MARL-based dynamic control strategies hold substantial promise to improve urban traffic management efficiency. More research is recommended to address the challenges of scalability and real-world implementation.


Index Terms-Multi-agent reinforcement learning, Adaptive traffic control, Urban traffic management, Intelligent Transportation Systems, Traffic simulation, Smart cities

## I. Introduction

Urban traffic congestion is a significant challenge faced by cities worldwide, resulting in longer travel times, higher fuel consumption, and increased environmental pollution [1]. Traditional traffic signal control methods, such as fixed-time control, operate on predetermined schedules that do not adapt to real-time traffic conditions [2]. Although these systems are easy to implement and maintain, they often do not perform well in dynamic environments characterized by unpredictable traffic patterns [2]. To overcome these limitations, adaptive traffic control strategies have been developed utilizing realtime data to adjust signal timings for optimal traffic flow [3]. Recent advances in artificial intelligence, particularly in Reinforcement Learning (RL), have introduced Multi-Agent Reinforcement Learning (MARL), wherein each traffic signal acts as an autonomous agent capable of learning optimal control policies through environmental interactions [4]. This study aims to conduct a comparative analysis of the performance of a traditional fixed-time controller versus a MARL-based controller in a simulated multi-intersection traffic environment, using computer simulation to model a network with randomly spawned vehicles that emulate real-world traffic variability. The research specifically examines the effectiveness of MARL in reducing average vehicle travel time, minimizing queue lengths, and improving overall traffic throughput compared to fixed-time control systems.

## II. Research Objective

The primary objective of this research is to conduct a comparative analysis between a fixed-time traffic signal controller and a multi-agent reinforcement learning (MARL)-based controller within a simulated multi-intersection traffic network. The study aims to evaluate the performance of each control strategy by simulating realistic traffic flow scenarios, systematically recording key performance metrics such as average waiting time and throughput. Through statistical comparison of the results, the research seeks to determine the relative effectiveness of each approach and assess the significance of any observed differences, thus providing empirical insight into the potential advantages of adaptive, learning-based traffic control systems over traditional fixed-time methods.

## III. Related Work

Optimization of traffic signal control has been a central theme of research for decades, evolving significantly from traditional static timing strategies to more sophisticated intelligent systems. This section critically evaluates the progression of traffic signal control methodologies, elucidating the limitations of conventional approaches while underscoring the advancements introduced by artificial intelligence, with a particular focus on Multi-agent Reinforcement Learning (MARL).

## A. Fixed-Time and Actuated Signal Control

Conventional traffic signal control methods, particularly fixed-time control, operate on the basis of established schedules that do not adjust to real-time traffic conditions [2]. Although these systems are relatively straightforward to implement, their static nature often results in inefficiencies in dynamic traffic environments [5]. In contrast to this, actuated signal control introduced a degree of responsiveness by adjusting the signal phases based on data obtained from sensors [2]. However, despite this advancement, such systems still lack the requisite adaptability to effectively manage the complexities inherent in urban traffic scenarios [6].

## B. Adaptive Traffic Control Systems (ATCS)

To address the deficiencies associated with static control methods, Adaptive Traffic Control Systems (ATCS) emerged as a progressive alternative. Prominent examples of ATCS include the Split Cycle Offset Optimization Technique (SCOOT) and the Sydney Coordinated Adaptive Traffic System (SCATS). SCOOT uses real-time traffic flow data to adaptively adjust signal timings, demonstrating performance enhancements of approximately 15\% relative to fixed-time systems [7]. SCATS, which has been successfully implemented in more than 180 cities, dynamically modifies signal phases in response to actual traffic data, thus improving traffic flow and reducing congestion more effectively than earlier methodologies [8], [9].

## C. Artificial Intelligence in Traffic Signal Control

The integration of artificial intelligence (AI) into the realm of traffic management has catalyzed substantial advances in efficiency and performance. For example, systems such as SURTRAC utilize a decentralized, schedule-driven approach for intersection control, achieving average reductions in travel time that exceed 25\% in pilot deployments [10], [11]. Furthermore, Google's Green Light project exemplifies the application of AI in optimizing traffic signal timings, producing reductions of up to 30\% idle time at red lights accomplished without the need for new hardware installations [12]. This highlights the potential of AI-driven solutions to revolutionize traffic signal control by enabling a more fluid and responsive traffic management system.

## D. Reinforcement Learning Approaches

Reinforcement Learning (RL) has gained prominence as a potent tool for adaptive control of traffic signals. Although single-agent RL methodologies have demonstrated their effectiveness in optimizing individual intersection operations, they often encounter scalability challenges when applied to larger traffic networks [13]. To mitigate these limitations, Multi-Agent Reinforcement Learning (MARL) frameworks have been proposed, facilitating decentralized decision-making among multiple agents [4], [14].

In a significant advancement, a scalable MARL algorithm was introduced that utilizes the Advantage Actor-Critic (A2C) approach, specifically designed for large-scale traffic networks [15]. This method exhibits both robustness and sample efficiency and is effective in both synthetic environments and realworld applications. Building on this foundation, QCOMBO was developed as a MARL algorithm that merges independent and centralized learning strategies [16]. This approach achieves competitive performance in a variety of road topologies, thereby enhancing the versatility of MARL applications in traffic control. Additionally, IG-RL was created to use graph-convolutional networks to facilitate the development of transferable adaptive traffic signal control policies that adapt to various network structures [17].

Furthering the exploration of cooperative strategies, KS-DDPG was presented as an innovative framework that integrates a knowledge-sharing communication protocol between agents [18]. This enhancement significantly improves cooperation and control efficiency within large-scale transportation networks. Moreover, the exploration of Mean Field Reinforcement Learning methods has revealed promising results, showcasing improved convergence rates and reduced vehicle loss times compared to traditional deep RL methodologies.

## E. Multimodal and Safety-Oriented Traffic Control

Recent investigations have increasingly turned their attention to multi-modal traffic environments and the imperative of safety optimization in signal control. A noteworthy contribution in this domain is the decentralized MARL approach known as eMARLIN-MM, which was specifically designed to optimize signal timings for both vehicular and transit traffic. This approach has successfully achieved significant reductions in total delays in people's time [19]. In a complementary study, Essa and Sayed developed RS-ATSC, an adaptive traffic signal control algorithm that is capable of optimizing intersection safety in real-time, utilizing data derived from connected vehicles [20].

## F. Future Directions

Comprehensive reviews of the literature have emphasized the transformative potential of integrating AI, IoT, and predictive analytics into adaptive traffic control systems. Various techniques, including fuzzy logic, deep neural networks, and hybrid models that fuse Long Short-Term Memory networks (LSTMs) with Convolutional Neural Networks (CNNs), have been used to analyze complex traffic patterns. These methodologies enable dynamic adjustment of signal timings, thus effectively alleviating congestion and minimizing queueing issues. As the field continues to evolve, ongoing research will likely further refine these approaches, promoting smarter and safer traffic management solutions.

## G. Summary

The evolution of traffic signal control methodologies signifies a critical shift towards the implementation of intelligent and adaptive systems that can respond effectively to realtime traffic dynamics. Multi-Agent Reinforcement Learning (MARL) approaches, in particular, have emerged as promising solutions that offer scalable and decentralized strategies for managing the complexities inherent in urban traffic networks. This research endeavors to build upon these advancements by rigorously comparing the performance of a traditional fixed-time traffic signal controller with that of a MARLbased controller in a simulated multi-intersection environment. The findings of this comparative study aim to contribute valuable insights to the ongoing development of efficient traffic management strategies, ultimately enhancing urban mobility and reducing congestion.

## IV. Methodology

To assess the efficacy of fixed-time control in comparison to Multi-agent Reinforcement Learning (MARL) for optimizing traffic signal management, a traffic simulation environment utilizing the Pygame [21] library was developed. This environment enables systematic experimentation across a spectrum of traffic scenarios and control strategies. The source code for this simulation is publicly accessible in the GitHub Repository [22].

## A. Simulation Environment

The simulation environment is meticulously designed to replicate a simplified urban traffic network, providing a platform to analyze traffic flow dynamics under various signal control methodologies.

1) Simulation Framework: At the core of the simulation is Pygame [21], a versatile cross-platform suite of Python modules specifically designed for game development. Pygame [21] offers extensive capabilities for rendering graphics and managing real-time events. Its inherent flexibility makes it particularly suitable for constructing custom simulations that require dynamic visualizations and interactive user engagement.
2) Road Network Configuration: The simulated road network is structured as a 900 × 900 pixel grid, designed to represent a four-way intersection characterized by four traffic lights positioned at the coordinates (300, 300), (600, 300), (300, 600), and (600, 600). Each intersection operates independently, allowing for the implementation and comparative analysis of various traffic signal control strategies.

A representative screenshot of the simulation environment is shown in Figure 1. This figure captures the intricate layout of the road network, including the positioning of traffic signals and vehicles, as well as the vehicle count displays observed during a typical simulation run.
3) Traffic Signal Parameters: Traffic signals function on a predetermined fixed-time cycle, comprising three distinct phases:

- Green Phase: Taking place for 5 seconds, during this time, vehicles traveling in the horizontal direction are allowed to proceed, while vertical vehicle movement is stopped.
- Red Phase: Also spanning 5 seconds, this phase allows vehicles moving in the vertical direction to advance, while vehicles in the horizontal direction must remain stationary.
- Yellow Phase: This 2-second interval requires that all vehicles, irrespective of their direction, come to a complete stop.

The operational behavior of the traffic lights is uniformly applied across all intersections in the fixed-time control simulations. In contrast, in simulations using Multi-Agent Reinforcement Learning (MARL), the signal phases are dynamically adjusted according to the policies developed by the learning agents.

![](https://cdn.mathpix.com/cropped/61036466-ee66-4826-aecc-6f76293f5d29-03.jpg?height=904&width=874&top_left_y=174&top_left_x=1083)
Fig. 1. Screenshot of the Pygame-based traffic simulation environment

4) Vehicle Generation and Movement: To simulate realistic traffic patterns, vehicles are generated at eight designated entry points at precise intervals of 0.5 seconds. The specific spawn locations and their corresponding movement directions are delineated as follows:
- $(0,280)$ moving right
- $(0,580)$ moving right
- $(900,320)$ moving left
- $(900,620)$ moving left
- $(320,0)$ moving down
- $(620,0)$ moving down
- $(280,900)$ moving up
- $(580,900)$ moving up

Each vehicle adheres to a predetermined trajectory, observing crucial traffic rules such as stopping at red signals and proceeding during green phases. For simplicity and to maintain consistency in the simulation environment, vehicles are modeled to travel at a constant speed and are restricted to linear movement. Furthermore, vehicles are programmed to stop when a vehicle traveling in the same direction comes to a halt immediately ahead of them.
5) Traffic Light Vehicle Count Display: To augment the analytical capabilities of the simulation framework, each traffic light is equipped with a display mechanism that provides a real-time count of approaching vehicles. This feature serves as a crucial tool for monitoring local traffic density at each intersection, thus facilitating a more comprehensive assessment of traffic flow and potential levels of congestion. The implementation of such displays has been shown to improve
signal timing optimization, as documented in previous traffic simulation studies.
6) Simulation Dynamics: The simulation operates at a frame rate of 60 frames per second (FPS) over a total duration of 10 minutes for each experimental run. Throughout each simulation, data are systematically collected on critical performance metrics, specifically:

- The total number of vehicles that successfully navigate the intersection and exit
- The average wait time experienced by each vehicle

These metrics serve as fundamental quantitative indicators to assess the effectiveness of various traffic signal control strategies.
7) Relevance and Applications: Using a Pygame-based simulation facilitates a controlled and adaptable environment for the rigorous testing and comparative analysis of diverse traffic control strategies. This approach is consistent with methodologies utilized in previous studies aimed at modeling and examining traffic systems. The insights derived from such simulations have the potential to significantly enhance the development of more efficient traffic management systems in real-world urban contexts.

## B. Traffic Signal Control Strategies

Effective management of urban traffic flow is essential to optimize transportation systems. This study explores two principal traffic signal control strategies: the traditional fixedtime controller and a Multi-Agent Reinforcement Learning (MARL) based controller. This section provides an in-depth examination of the fixed-time control approach utilized in the simulation.

## C. Fixed-Time Controller

The fixed-time control strategy is characterized by its operation on an established schedule in which traffic signal phases transition through fixed durations without regard for real-time traffic conditions. This method is commonly adopted in traffic management frameworks due to its inherent simplicity and ease of implementation, particularly in contexts where traffic patterns exhibit relative consistency or where infrastructural limitations preclude the adoption of adaptive control mechanisms [6], [2], [23].

1) Determination of Fixed Timings: In the simulation, the fixed timings were selected primarily to enable efficient data collection within practical simulation time constraints. Although cycle lengths and phase durations do not strictly follow established traffic engineering optimization principles, they were designed to represent plausible urban intersection scenarios.

The total cycle length was calibrated to 24 seconds ( 12 seconds for North-South and 12 seconds for East-West), incorporating the following phases:

- Green Phase: 5 seconds
- Yellow Phase: 2 seconds
- Red Phase: 5 seconds

This sequence facilitates the alternating green phases for perpendicular traffic flows.
2) Implementation in Simulation: In the simulation environment, each traffic signal operates on a predetermined fixed-time schedule, operating independently of adjacent signals. The controller systematically cycles through predefined phases, updating the status of the traffic lights at each interval. Vehicles react to the current state of the traffic signal at their respective intersections, advancing during the green phases while stopping during the red and yellow phases.

This methodology establishes a fundamental baseline for assessing the efficacy of more sophisticated control strategies, such as the Multi-Agent Reinforcement Learning (MARL)based controller. By providing consistent and predictable traffic signal behavior, the fixed-time approach enables a clear framework against which the improvements offered by advanced methodologies can be evaluated.

## D. Multi-Agent Deep Q-Network Architecture

The approach uses a multi-agent reinforcement learning framework where each traffic light is controlled by an independent Deep Q-Network (DQN) agent. Each agent observes a global state representation and selects actions to optimize local traffic flow, while implicitly coordinating with other agents through shared state information [14], [24]. This decentralized control mechanism improves scalability and robustness in large traffic networks, since each agent independently learns and adapts to traffic conditions, yet maintains overall network efficiency through shared information [25].

1) Neural Network Architecture: Each DQN agent utilizes a fully connected feedforward neural network with the following architecture:
- Input layer: $n \times 20$ dimensions, where $n$ is the number of traffic lights
- Hidden layer 1: 128 neurons with ReLU activation
- Hidden layer 2: 64 neurons with ReLU activation
- Output layer: $|\mathcal{A}|$ neurons (corresponding to available light states)

The network approximates the Q-function $Q(s, a ; \theta)$, which estimates the expected cumulative reward for taking action $a$ in state $s$ with parameters $\theta$.
2) State Representation: The global state vector concatenates local observations from all traffic lights, where each light contributes 20 features:

- Queue lengths (4 features): Number of vehicles approaching from each cardinal direction (N, S, E, W)
- Average distances (4 features): Mean distance to the traffic light for vehicles in each direction
- Movement ratios (4 features): Proportion of moving vehicles in each approaching direction
- Spatial features (8 features): Average relative positions $(\Delta x, \Delta y)$ of vehicles in each direction

This global state representation enables implicit coordination between agents by providing visibility into traffic conditions at all intersections.

![](https://cdn.mathpix.com/cropped/61036466-ee66-4826-aecc-6f76293f5d29-05.jpg?height=2039&width=866&top_left_y=178&top_left_x=174)
Fig. 2. Deep Q-Network Architecture

![](https://cdn.mathpix.com/cropped/61036466-ee66-4826-aecc-6f76293f5d29-05.jpg?height=1631&width=874&top_left_y=183&top_left_x=1083)
Fig. 3. State Representation

E. Reinforcement Learning Framework

1) Action Space and Constraints: Each agent selects from the discrete action space $\mathcal{A}=$ \{GREEN, RED, YELLOW\} corresponding to the available traffic light states. To ensure realistic traffic signal behavior, temporal constraints were enforced:
- Minimum duration: $t_{\text {min }}=1.0$ seconds - prevents rapid switching
- Maximum duration: $t_{\text {max }}=10.0$ seconds - ensures fairness across directions

When $t<t_{\text {min }}$, the previous action is kept. When $t \geq t_{\text {max }}$,
the agent is forced to switch to the next-best action according to the current Q-values.
2) Reward Function: The reward function balances throughput maximization with congestion minimization:

$$
r_{t}=\operatorname{moved}_{t}-0.1 \cdot \text { queue }_{t}-0.2 \cdot \text { stopped }_{t}
$$

where:

- $\operatorname{moved}_{t}$ : Number of vehicles that pass through the intersection in favorable directions
- queue ${ }_{t}$ : Total queue length in all directions
- stopped $_{t}$ : Number of stopped vehicles in all directions

This reward structure incentivizes maximizing vehicle throughput while penalizing queue buildup and vehicle stoppages [26], [27], [28].
F. Training Algorithm

1) Experience Replay: Experience replay is a crucial technique used to stabilize the training of deep reinforcement learning models for traffic signal control. Each agent maintains a replay buffer $\mathcal{D}_{i}$ with a capacity of 10,000 transitions, which stores tuples $\left(s_{t}, a_{t}, r_{t}, s_{t+1}, d_{t}\right)$, where $d_{t}$ indicates whether the episode has terminated [29], [30], [31].

This buffer allows the model to learn from a diverse set of past experiences, breaking the correlation between sequential data, thus improving training stability and convergence [29], [31]. The stored transitions are sampled randomly during training updates, which helps mitigate the risk of overfitting to recent experiences and smooths the learning process [30].
2) Q-Learning Update: At each time step, after all agents execute their actions and observe rewards, the following update were performed for each agent $i$ :

1) Sample a mini-batch of $B=64$ transitions from $\mathcal{D}_{i}$
2) Compute current Q-values: $Q\left(s_{t}, a_{t} ; \theta_{i}\right)$
3) Compute target Q-values using the target network:
$$
y_{t}=r_{t}+\gamma \max _{a^{\prime}} Q\left(s_{t+1}, a^{\prime} ; \theta_{i}^{-}\right)
$$
where $\theta_{i}^{-}$are the target network parameters and $\gamma=$ 0.99 is the discount factor
4) Minimize the loss function:
$$
\mathcal{L}\left(\theta_{i}\right)=\mathbb{E}_{\left(s, a, r, s^{\prime}\right) \sim \mathcal{D}_{i}}\left[\left(y_{t}-Q\left(s_{t}, a_{t} ; \theta_{i}\right)\right)^{2}\right]
$$
5) Update network parameters using Adam optimizer with learning rate $\alpha=10^{-3}$
3) Target Network and Exploration: To improve training stability, a target network $Q\left(s, a ; \theta^{-}\right)$is updated every 100 time steps by copying the weights from the main network: $\theta^{-} \leftarrow \theta$.
$\epsilon$-greedy exploration with decaying epsilon was used:
$$
a_{t}= \begin{cases}\operatorname{random} \text { action } & \text { with probability } \epsilon_{t} \\ \arg \max _{a} Q\left(s_{t}, a ; \theta\right) & \text { with probability } 1-\epsilon_{t}\end{cases}
$$

where $\epsilon_{t}$ decays linearly from $\epsilon_{0}=1.0$ to $\epsilon_{\text {min }}=0.05$ with decay rate $\lambda=10^{-4}$ per update step [29], [30], [31].

```
Algorithm 1 Multi-Agent Traffic Light Training
    Initialize DQN agents \(\left\{Q_{i}\right\}_{i=1}^{n}\) with random weights
    Initialize target networks \(\left\{Q_{i}^{-}\right\}_{i=1}^{n}\) with \(\theta_{i}^{-} \leftarrow \theta_{i}\)
    Initialize replay buffers \(\left\{\mathcal{D}_{i}\right\}_{i=1}^{n}\)
    for each timestep \(t\) do
        Observe global state \(s_{t}\)
        for each agent \(i\) do
            Select action \(a_{i}^{t}\) using \(\epsilon\)-greedy policy
            Apply temporal constraints
            Execute action and update traffic light state
        end for
        Observe next global state \(s_{t+1}\)
        for each agent \(i\) do
            Calculate reward \(r_{i}^{t}\)
            Store transition \(\left(s_{t}, a_{i}^{t}, r_{i}^{t}, s_{t+1}\right)\) in \(\mathcal{D}_{i}\)
            Sample mini-batch and perform Q-learning update
        end for
        if \(t \bmod 100=0\) then
            Update all target networks: \(\theta_{i}^{-} \leftarrow \theta_{i}\) for all \(i\)
        end if
    end for
```

G. Training Procedure

The complete training procedure operates as follows:
This decentralized training approach allows each agent to learn independently while coordinating implicitly through the shared global state representation, enabling scalable multiagent traffic control.
H. Experimental Design

1) Simulation Framework: To rigorously evaluate the performance of the Fixed-Time (FT) controller compared to the Multi-Agent Reinforcement Learning (MARL) controller, a discrete-event traffic simulation model was created. Within this framework, vehicles are randomly generated at one of eight predefined locations at intervals of 0.5 seconds. All other elements of the simulation-including vehicle dynamics and traffic signal operations-are deterministic. This methodological structure ensures that the sole source of stochasticity lies in the vehicle spawning process, thereby permitting a controlled and valid comparison between the two controller types.
2) Handling Randomness and Ensuring Fairness: The inherent randomness associated with vehicle spawning requires the execution of multiple simulation runs to achieve statistically significant findings. Relying on a singular simulation run risks yielding misleading conclusions, potentially skewed by outlier effects. 20 independent simulation runs were performed for each type of controller, each using a distinct random seed to promote variability in vehicle spawning patterns.

This methodology is in line with established best practices in traffic simulation, which advocate running multiple simulations to adequately capture the intrinsic variability of stochastic systems [32], [33], [34]. By averaging the results across these runs, the influence of random fluctuations is

![](https://cdn.mathpix.com/cropped/61036466-ee66-4826-aecc-6f76293f5d29-07.jpg?height=1652&width=874&top_left_y=174&top_left_x=170)
Fig. 4. Full Training Procedure

mitigated, thereby facilitating a fair and equitable comparison between the fixed-time and MARL controllers.
3) Justification for Experimental Design: The decision to implement 20 simulation runs per controller is strongly supported in the literature, which highlights the critical importance of multiple iterations in stochastic simulations to generate reliable and valid results. Furthermore, isolating the randomness solely from the vehicle spawning process ensures that any observed performance differentials are attributable directly to the controllers themselves, devoid of interference from extraneous variables.

By adhering to such rigorous methodological principles, the experimental design provided a robust and fair comparison between the fixed-time and MARL controllers [32], [33], [34].

## I. Performance Metrics

In the investigation of traffic signal control strategies, two primary performance metrics served as critical indicators of efficacy:

- Average Vehicle Delay: This metric calculates the mean duration that vehicles are required to wait at intersections, thereby providing a direct reflection of traffic flow efficiency and the effectiveness of signal timing strategies. The Highway Capacity Manual (HCM) identifies the average vehicle delay as a fundamental metric for assessing the Level of Service (LOS) at signalized intersections, highlighting its pivotal role in evaluating traffic performance [35], [36], [37].
- Throughput: Throughput is defined as the total number of vehicles that successfully traverse the traffic network in a specified time. This metric serves as a quantitative indicator of both the capacity and efficiency of the traffic system. High throughput values are indicative of improved traffic movement and reduced levels of congestion [38], [35].

Together, these metrics provide a comprehensive framework for assessing the performance of traffic signals. Although average vehicle delay emphasizes the temporal aspect of traffic efficiency, throughput addresses the volumetric capacity of the network.

## V. Results

The performance of the fixed-time traffic controller and the Multi-Agent Reinforcement Learning (MARL) controller was evaluated through 20 simulation runs for each approach. The simulations measured two key performance indicators: the number of vehicles that passed through the intersection and the average waiting time experienced by the vehicles. Tables I and II present the complete results of all simulation runs.

## A. Statistical Methodology

To determine whether the observed differences between the fixed-time and MARL controllers are statistically significant, hypothesis testing was performed for both performance metrics.

1) Hypotheses: For each metric, null and alternative hy-

## For Vehicles Passed:

- $H_{0}: \mu_{\text {MARL }}=\mu_{\text {Fixed }}$ (no difference in vehicles passed)
- $H_{1}: \mu_{M A R L}>\mu_{\text {Fixed }}$ (MARL passes more vehicles)

## For Wait Time:

- $H_{0}: \mu_{\text {MARL }}=\mu_{\text {Fixed }}$ (no difference in wait time)
- $H_{1}: \mu_{M A R L}<\mu_{F i x e d}$ (MARL has shorter wait times)
2) Test Selection: Given that there are two independent samples of equal size ( $n=20$ for each controller) and comparing their means, the independent samples t-test was used. Since there is a directional hypothesis (MARL is expected to perform better), one-tailed tests were used. This statistical approach is appropriate when data distributions are approximately normal and variances are equal, as confirmed by preliminary diagnostics [39], [40].

The t-test statistic is calculated as follows:

$$
t=\frac{\bar{x}_{1}-\bar{x}_{2}}{s_{p} \sqrt{\frac{2}{n}}}
$$

where $\bar{x}_{1}$ and $\bar{x}_{2}$ are the sample means, $n$ is the sample size, and $s_{p}$ is the pooled standard deviation:

$$
s_{p}=\sqrt{\frac{\left(n_{1}-1\right) s_{1}^{2}+\left(n_{2}-1\right) s_{2}^{2}}{n_{1}+n_{2}-2}}
$$

The assumptions for the t-test are the following:

1) Independence: Each simulation run is independent
2) Normality: The data should be approximately normally distributed (verified using Shapiro-Wilk test)
3) Equal variances: The variances of both groups should be approximately equal (verified using Levene's test)

If the equal variance assumption is violated, Welch's t-test should be used, which does not assume equal variances. The significance level was set at $\alpha=0.05$ [40], [41], [42].

## B. Fixed-Time Controller Results

Table I shows the results of 20 simulation runs using the fixed-time traffic controller.

TABLE I
Fixed-Time Controller Simulation Results
| Run | Vehicles Passed | Wait Time (s) |
| :--- | :--- | :--- |
| 1 | 1146 | 5283.23 |
| 2 | 1148 | 5193.31 |
| 3 | 1146 | 5262.83 |
| 4 | 1146 | 5081.75 |
| 5 | 1144 | 5250.06 |
| 6 | 1146 | 5327.18 |
| 7 | 1146 | 5228.23 |
| 8 | 1146 | 5347.56 |
| 9 | 1146 | 5310.16 |
| 10 | 1149 | 5249.45 |
| 11 | 1148 | 5280.27 |
| 12 | 1148 | 5382.48 |
| 13 | 1145 | 5244.82 |
| 14 | 1143 | 5227.23 |
| 15 | 1147 | 5374.63 |
| 16 | 1145 | 5370.44 |
| 17 | 1146 | 5150.83 |
| 18 | 1147 | 5364.79 |
| 19 | 1149 | 5142.19 |
| 20 | 1147 | 5205.03 |


## C. MARL Controller Results

Table II shows the results of 20 simulation runs using the MARL traffic controller.

TABLE II
MARL Controller Simulation Results
| Run | Vehicles Passed | Wait Time (s) |
| :--- | :--- | :--- |
| 1 | 1154 | 1149.46 |
| 2 | 1155 | 1104.94 |
| 3 | 1154 | 1156.51 |
| 4 | 1153 | 1111.07 |
| 5 | 1155 | 1107.69 |
| 6 | 1152 | 1128.64 |
| 7 | 1152 | 1208.07 |
| 8 | 1153 | 1166.85 |
| 9 | 1150 | 1129.98 |
| 10 | 1153 | 1135.63 |
| 11 | 1154 | 1154.45 |
| 12 | 1152 | 1173.42 |
| 13 | 1152 | 1145.04 |
| 14 | 1152 | 1115.58 |
| 15 | 1155 | 1174.28 |
| 16 | 1155 | 1148.37 |
| 17 | 1153 | 1122.54 |
| 18 | 1153 | 1137.87 |
| 19 | 1153 | 1168.26 |
| 20 | 1153 | 1156.70 |


## D. Descriptive Statistics

Table III presents the descriptive statistics for both controllers in both performance metrics.

TABLE III
Descriptive Statistics Comparison
| Metric | Vehicles Passed |  | Wait Time (s) |  |
| :--- | :--- | :--- | :--- | :--- |
|  | Fixed-Time | MARL | Fixed-Time | MARL |
| Mean | 1146.40 | 1153.15 | 5263.82 | 1144.77 |
| Std. Deviation | 1.54 | 1.31 | 84.06 | 26.36 |
| Variance | 2.36 | 1.71 | 7065.51 | 694.74 |
| Minimum | 1143.00 | 1150.00 | 5081.75 | 1104.94 |
| Maximum | 1149.00 | 1155.00 | 5382.48 | 1208.07 |
| Median | 1146.00 | 1153.00 | 5256.45 | 1146.71 |


## E. Statistical Analysis

1) Vehicles Passed Analysis: Before hypothesis testing, assumptions for the t-test were verified. The Shapiro-Wilk normality test indicated that both datasets were normally distributed (Fixed-Time: $W=0.939, p=0.225$; MARL: $W=0.906, p=0.053)$. Levene's test confirmed equal variances between groups $(F=0.221, p=0.641)$. Therefore, the test proceeded with the standard independent sample t-test.

The results showed a statistically significant difference in vehicle throughput:

- MARL mean: $\mu_{\text {MARL }}=1153.15$ vehicles
- Fixed-Time mean: $\mu_{\text {Fixed }}=1146.40$ vehicles
- Difference: 6.75 vehicles (0.59\% improvement)
- Test statistic: $t(38)=14.96$
- $p$-value: $p=8.20 \times 10^{-18}$
- Cohen's $d=4.73$ (large effect size)

Since $p<0.05, H_{0}$ was rejected, and it was concluded that the MARL controller passes significantly more vehicles than the fixed-time controller.
2) Wait Time Analysis: The Shapiro-Wilk test confirmed normality for both datasets (Fixed-Time: $W=0.960, p=$ 0.537 ; MARL: $W=0.966, p=0.679$ ). However, Levene's test revealed unequal variances $\left(F=15.43, p=3.50 \times 10^{-4}\right)$, necessitating the use of Welch's t-test.

The results demonstrated a highly significant reduction in wait time:

- MARL mean: $\mu_{M A R L}=1144.77$ seconds
- Fixed-Time mean: $\mu_{\text {Fixed }}=5263.82$ seconds
- Difference: 4119.06 seconds (78.25\% reduction)
- Test statistic: $t(22.70)=-209.11$
- $p$-value: $p=4.30 \times 10^{-39}$
- Cohen's $d=-66.13$ (large effect size)

Since $p<0.05, H_{0}$ was rejected and it was concluded that the MARL controller has a significantly shorter waiting time than the fixed-time controller.
F. Summary

Statistical analysis provides strong evidence that the MARL controller outperforms the fixed-time controller on both performance metrics. The MARL controller achieved the following:

1) A statistically significant $0.59 \%$ increase in vehicle throughput $\left(p=8.20 \times 10^{-18}\right)$
2) A statistically significant $78.25 \%$ reduction in average wait time ( $p=4.30 \times 10^{-39}$ )

Both improvements have large effect sizes (Cohen's $d=$ 4.73 and -66.13 respectively), indicating that the differences are not only statistically significant, but also practically meaningful. The extremely small p-values provide overwhelming evidence against the null hypotheses, strongly supporting the adoption of MARL for traffic signal control.
VI. Discussion

This research investigated the effectiveness of Multi-Agent Reinforcement Learning (MARL) for traffic signal control compared to traditional fixed-time controllers. Through 20 independent simulation runs for each control strategy, performance was evaluated in two critical metrics: vehicle throughput and average wait time.
A. Key Findings

The experimental results provide compelling evidence for the superiority of MARL-based traffic control. Statistical analysis revealed that the MARL controller achieved statistically significant improvements in both performance metrics:

- Vehicle Throughput: The MARL controller increased vehicle throughput by 0.59\% (from 1146.40 to 1153.15 vehicles per interval), with an extremely significant pvalue of $8.20 \times 10^{-18}$ and a large effect size (Cohen's $d=4.73$ ).
- Wait Time Reduction: The MARL controller reduced the average wait time by 78.25\% (from 5263.82 to 1144.77 seconds), demonstrating a dramatic improvement in traffic flow efficiency with a p-value of $4.30 \times 10^{-39}$ and an exceptionally large effect size (Cohen's $d=$ -66.13).

The magnitude of the reduction in waiting time is particularly significant from a practical point of view. A reduction of more than 4000 seconds in the average waiting time translates to substantially improved traffic flow, reduced fuel consumption, lower emissions, and increased driver satisfaction. Although the improvement in vehicle throughput appears modest in percentage terms, the large effect size and extremely small p-value indicate that this improvement is consistent and reliable in all simulation runs.
B. Implications

These findings have important implications for urban traffic management:

- Adaptive Control Advantage: The MARL controller's ability to adapt signal timing based on real-time traffic conditions clearly outperforms the rigid, predetermined timing of fixed-time controllers. This adaptive capability allows the system to respond dynamically to traffic patterns, resulting in more efficient intersection management.
- Multi-Agent Coordination: The multi-agent framework used in this research demonstrates that reinforcement learning approaches can effectively coordinate traffic signals across multiple intersections in complex urban environments. The consistent performance across all simulation runs suggests that the learned policies are robust and generalizable.
- Practical Deployment Potential: The substantial improvements observed, particularly in waiting time reduction, provide strong justification for investing in MARLbased traffic control systems. The 78.25\% reduction in wait times could translate to significant economic and environmental benefits in real-world deployments.

VII. Limitations

Although the results are highly promising, several limitations should be acknowledged:

- Simulation Environment: The experiments were conducted in a simulated environment. Real-world deployment would need to account for additional factors, such as pedestrian crossings, emergency vehicles, adverse weather conditions, and sensor noise that can affect system performance. The behavior of road users in reality may differ from simulated agents, introducing unpredictability that could impact controller effectiveness.
- Traffic Pattern Coverage: The simulations evaluated the performance under specific traffic conditions over a limited period of time. The generalizability of these results to different traffic patterns, including peak hours, offpeak periods, special events, and varying traffic compositions (e.g., different proportions of vehicles, busses, and emergency vehicles) remains to be validated. Seasonal variations and changes in long-term traffic patterns were not considered in this study.
- Computational Requirements: The computational requirements for training and deploying MARL controllers in large-scale urban networks have not been thoroughly

evaluated. The reinforcement learning training phase can be computationally intensive and the feasibility of realtime inference in resource-constrained embedded systems requires further investigation.
- Comparative Analysis: This study did not compare MARL with other adaptive control methods such as actuated control, genetic algorithms, or fuzzy logic controllers, limiting the ability to assess relative performance among modern traffic control approaches.
- Network Scalability: The performance of MARL controllers across different network topologies, varying numbers of intersections, and diverse infrastructure configurations requires further investigation to establish scalability characteristics and generalization capabilities.

## VIII. Future Work

Several avenues for future research emerge from this study:

- Diverse Traffic Scenarios: Evaluate the performance of the MARL controller in a wider range of traffic scenarios, including various traffic densities, time-of-day patterns, seasonal variations, and special event conditions to establish the robustness and generalizability of the approach [4].
- Transfer Learning: Investigate the transferability of learned policies to different network configurations and traffic patterns. Research into transfer learning and domain adaptation techniques could enable trained controllers to be deployed more efficiently at different locations with minimal retraining [15], [16].
- Comparative Benchmarking: Conduct comprehensive comparisons with other adaptive control methods. Benchmark MARL against actuated control, adaptive traffic signal control systems (SCATS, SCOOT), genetic algorithms, and fuzzy logic controllers to provide a complete picture of its relative advantages and disadvantages [43], [18].
- Real-World Validation: Conduct pilot deployments in real-world settings to validate simulation results. Field trials would reveal practical challenges related to sensor integration, communication infrastructure, system reliability, and maintenance requirements that cannot be fully captured in simulation [44], [20].
- Hybrid Control Approaches: Explore hybrid approaches that combine MARL with traditional control methods to enhance robustness. Incorporating rule-based safety constraints or fallback mechanisms could improve system reliability and facilitate regulatory approval for real-world deployment [43].
- Connected Vehicle Integration: Investigate the integration of connected vehicle data and V2X communication to further improve MARL controller performance. Access to vehicle trajectory predictions, driver intentions, and cooperative awareness messages could enable more proactive and efficient signal control strategies [20], [43].

## IX. Conclusion

This study demonstrates that Multi-Agent Reinforcement Learning represents a significant advancement in traffic signal control technology, achieving a statistically significant 0.59\% increase in vehicle throughput and a remarkable 78.25\% reduction in average wait time compared to fixed-time controllers. The extremely small p-values ( $8.20 \times 10^{-18}$ and $4.30 \times 10^{-39}$ ) and the large effect sizes (Cohen's $d=4.73$ and -66.13) provide overwhelming evidence for the practical value of MARL-based traffic management systems. Although limitations related to simulation environments and the need for realworld validation remain, the dramatic improvements in traffic flow efficiency observed in this research strongly support the continued development and deployment of reinforcement learning-based traffic control systems. As urban populations continue to grow and traffic congestion intensifies, MARL controllers offer a promising path toward more efficient, sustainable, and livable cities.

## References

[1] M. Insights, "Tackling the growing issue of congestion in urban areas," 2019. [Online]. Available: https://www.pwc.com/us/en/industries/ industrial-products/library/mobility-insights-tackling-congestion.html
[2] N. A. of City Transportation, "Fixed vs. actuated signalization," 2025. [Online]. Available: https://nacto.org/publication/ urban-street-design-guide/intersection-design-elements/traffic-signals/ fixed-vs-actuated-signalization/
[3] W. contributors, "Adaptive traffic control," Wikipedia, 2011. [Online]. Available: https://en.wikipedia.org/wiki/Adaptive_traffic_control
[4] Q. Jiang, M. Qin, S. Shi, W. Sun, and B. Zheng, "Multi-agent reinforcement learning for traffic signal control through universal communication method," arXiv preprint arXiv:2204.12190, 2022. [Online]. Available: https://arxiv.org/abs/2204.12190
[5] D. Pavleski, D. K. Nechoska, and E. Ivanjko, "Evaluation of adaptive and fixed time traffic signal strategies: Case study of skopje," Second International Conference "Transport for Today's Society", 2018. [Online]. Available: https://api.semanticscholar.org/CorpusID: 188098273
[6] E. Helou, "Advanced traffic management system (atms) in palestine," 2022. [Online]. Available: https: //www.unescwa.org/sites/default/files/event/materials/Session\ 6_\% 20E-Helou-Traffic\%20signals-design\%20and\%20ops\%20concepts.pdf
[7] A. P, M. K. Sawant, S. Sawant, and R. S. Deshmukh, "A review on adaptive traffic controls systems," International Journal of Latest Engineering and Management Research, vol. 2, no. 1, 2017. [Online]. Available: http://www.ijlemr.com/papers/volume2-issue1/9-IJLEMR-22024.pdf
[8] M. Gandhi, "Adaptive traffic control systems - a comprehensive review," 2023. [Online]. Available: https://pub.aimind.so/ adaptive-traffic-control-systems-a-comprehensive-review-part-3-228f426c6edc
[9] P. T. Martin and A. Stevanovic, "Adaptive signal control v - scats evaluation in park city, utah," Department of Civil Engineering, University of Utah, Tech. Rep., 2008. [Online]. Available: https: //www.library.nd.gov/statedocs/UGPTI/MPC08-20020080910.pdf
[10] S. F. Smith, G. J. Barlow, X.-F. Xie, and Z. B. Rubinstein, "Surtrac: Scalable urban traffic control," 2013. [Online]. Available: https://www.ri.cmu.edu/pub_files/2013/1/13-0315.pdf
[11] G. J. Barlow and C. Kennett, "Optimizing for everyone using cooperative adaptive control," 2019. [Online]. Available: https://www.jctconsultancy.co.uk/Symposium/Symposium2019/ PapersForDownload/Optimizing\%20for\%20Everyone\%20using\% 20Cooperative\%20Adaptive\%20Control.pdf
[12] Y. Matias, "Project green light's work to reduce urban emissions using ai," 2023. [Online]. Available: https://blog.google/outreach-initiatives/sustainability/ google-ai-reduce-greenhouse-emissions-project-greenlight/

[13] I. A. anc C. Liu, T. Urbanik, and A. Kohls, "Reinforcement learning-based multi-agent system for network traffic signal control," IET Intelligent Transportation Systems, 2009. [Online]. Available: https://digital-library.theiet.org/doi/10.1049/iet-its.2009.0070
[14] Z. Luo, J. Xu, and F. Chen, "Multi-agent reinforcement traffic signal control based on interpretable influence mechanism and biased relu approximation," arXiv preprint arXiv:2403.13639, 2024. [Online]. Available: https://arxiv.org/abs/2403.13639
[15] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," arXiv preprint arXiv:1903.04527, 2019. [Online]. Available: https://doi.org/ 10.48550/arXiv.1903.04527
[16] Z. Zhang, J. Yang, and H. Zha, "Integrating independent and centralized multi-agent reinforcement learning for traffic signal network optimization," arXiv preprint arXiv:1909.10651, 2019. [Online]. Available: https://doi.org/10.48550/arXiv.1909.10651
[17] F.-X. Devailly, D. Larocque, and L. Charlin, "Ig-rl: Inductive graph reinforcement learning for massive-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, 2021. [Online]. Available: https://doi.org/10.1109/TITS.2021.3070835
[18] Z. Li, H. Yu, G. Zhang, S. Dong, and C.-Z. Xu, "Network-wide traffic signal control optimization using a multi-agent deep reinforcement learning," Transportation Research Part C: Emerging Technologies, 2021. [Online]. Available: https://doi.org/10.1016/j.trc.2021.103059
[19] X. Wang, A. Taitler, I. Smirnov, and S. Sanner, "emarlin: Distributed coordinated adaptive traffic signal control with topology-embedding propagation," Transportation Research Record Journal of the Trans-portation Research Board, 2023.
[20] M. Essa and T. Sayed, "Self-learning adaptive traffic signal control for real-time safety optimization," Accident Analysis \& Prevention, 2020. [Online]. Available: https://doi.org/10.1016/j.aap.2020.105713
[21] Pygame Community, "Pygame documentation," 2022. [Online]. Available: https://www.pygame.org/docs/
[22] S. Mahato, "Optitraffic simulation repository," 2025. [Online]. Available: https://github.com/saahilmahato/OptiTraffic
[23] M. Easy, "Traffic signals - highway engineering - study material," 2024. [Online]. Available: https://study.madeeasy.in/ce/highway-engineering/ traffic-signals/
[24] S. Aradi, "Multi agent reinforcement learning for traffic signal control," Sustainability, 2023. [Online]. Available: https://doi.org/10. 3390/SU15043479
[25] P. K.J., H. K. A.N, and S. Bhatnagar, "Multi-agent reinforcement learning for traffic signal control," in 17th International IEEE Conference on Intelligent Transportation Systems (ITSC), 2014, pp. 2529-2534.
[26] T.-Y. Hu and Z.-Y. Li, "A multi-agent deep reinforcement learning approach for traffic signal coordination," IET Intelligent Transport Systems, 2024. [Online]. Available: https://doi.org/10.1049/itr2.12521
[27] B. Koohy, S. Stein, E. Gerding, and G. Manla, "Reward function design in multi-agent reinforcement learning for traffic signal control," 2022. [Online]. Available: https://ceur-ws.org/Vol-3173/1.pdf
[28] W. Jia and M. Ji, "Multi-agent deep reinforcement learning for large-scale traffic signal control with spatio-temporal attention mechanism," Applied Sciences, 2025. [Online]. Available: https: //doi.org/10.3390/app15158605
[29] J. Gao, Y. Shen, J. Liu, M. Ito, and N. Shiratori, "Adaptive traffic signal control: Deep reinforcement learning algorithm with experience replay and target network," arXiv preprint arXiv:1705.02755, 2017. [Online]. Available: https://doi.org/10.48550/arXiv.1705.02755
[30] X. Liang, X. Du, G. Wang, and Z. Han, "Deep reinforcement learning for traffic light control in vehicular networks," IEEE Transactions on Vehicular Technology, 2019. [Online]. Available: https://doi.org/10.1109/TVT.2018.2890726
[31] S. M. M. R. Swapno, S. N. Nobel, P. Meena, V. P. Meena, A. T. Azar, Z. Haider, and M. Tounsi, "A reinforcement learning approach for reducing traffic congestion using deep q learning," Scientific Reports, 2024. [Online]. Available: https://doi.org/10.1038/s41598-024-75638-0
[32] PTV Group, "Traffic simulation: Everything you need to know," 2023. [Online]. Available: https://www.ptvgroup.com/en/application-areas/ traffic-simulation
[33] Texas Department of Transportation, "13.7.2 number of simulation runs," 2013. [Online]. Available: https://www.txdot.gov/content/ txdotoms/us/en/manuals/des/tsp/chapter-13-microsimulation-analysis/ 13-7-alternatives-analysis/13-7-2-number-of-simulation-runs.html
[34] Washington State Department of Transportation, "Protocol for vissim simulation," 2014. [Online]. Available: https://wsdot.wa.gov/sites/ default/files/2021-03/TrafficOps-VISSIM-Protocol.pdf
[35] Federal Highway Administration, "Traffic signal timing manual," 2008. [Online]. Available: https://ops.fhwa.dot.gov/publications/ fhwahop08024/chapter3.htm
[36] K. N. Balke, H. Charara, and R. Parker, "Development of a traffic signal performance measurement system (tspms)," 2005. [Online]. Available: https://library.ctr.utexas.edu/hostedpdfs/tti/0-4422-2.pdf
[37] N. Matilya, M. H. Zuidgeest, C. Louw, and O. A. Nnene, "Evaluating traffic signal optimisation systems using multi-criteria analyses," Transportation Research Procedia, 2025. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S2352146525004892
[38] P. J. Jin, T. Zhang, B. Jr., T. M., and M. Jalayer, "Real-time signal performance measurement (rt-spm)," 2019. [Online]. Available: https://rosap.ntl.bts.gov/view/dot/54577
[39] H. Chaudhuri, V. Masti, V. Veerendranath, and S. Natarajan, "A comparative study of algorithms for intelligent traffic signal control," Machine Learning and Autonomous Systems, 2021. [Online]. Available: https://doi.org/10.1007/978-981-16-7996-4_19
[40] N. C. H. R. Program, "Selecting traffic signal control at individual intersections," Transportation Research Board, Tech. Rep., 1991. [Online]. Available: https://onlinepubs.trb.org/Onlinepubs/nchrp/nchrp_ rpt_233.pdf
[41] N. Gartner, C. Messer, and A. Rathi, "Traffic flow theory: A state-of-the-art report," University of Massachusetts Lowell, Tech. Rep., 2001. [Online]. Available: https://www.researchgate.net/publication/ 248146380_Traffic_Flow_Theory_A_State-of-the-Art_Report
[42] H. Rakha, I. Zohdy, J. Du, B. B. Park, J. Lee, and M. El-Metwally, "Traffic signal control enhancements under vehicle infrastructure integration systems," 2011. [Online]. Available: https://rosap.ntl.bts.gov/ view/dot/24355
[43] K. Othman, X. Wang, A. Shalaby, and B. Abdul, "Multimodal adaptive traffic signal control: A decentralized multiagent reinforcement learning approach," Multimodal Transportation, 2024. [Online]. Available: https://doi.org/10.1016/j.multra.2025.100190
[44] O. O. Olusanya, Y. Owosho, I. Daniyan, A. W. Elegbede, Q. B. Sodipo, A. Adeodu, H. S. Phuluwa, T. K. Ramasu, and M. G. K.-K. Katumba, "Multi-agent reinforcement learning framework for autonomous traffic signal control in smart cities," Frontiers in Mechanical Engineering, 2025. [Online]. Available: https://doi.org/10.3389/fmech.2025.1650918

