# Momentum Based Reward Design for Low Emission Traffic Signal Control 

Chinmay Mundane ${ }^{1}$, Amith Manoharan ${ }^{1}$, Arun Singh ${ }^{1}$


#### Abstract

Urban traffic congestion is a growing global issue contributing significantly to long commute times and environmental pollution. Traditional traffic signal control systems often fail to adapt to dynamic traffic conditions. Adaptive traffic signal control can improve urban traffic without changing road infrastructure. Deep Reinforcement Learning (DRL) has shown strong performance for this task, but existing delay and queuebased rewards often produce short-sighted or unstable policies.

This paper proposes a Momentum-Based Reward Function (MBRF) that encourages vehicles to keep moving rather than penalizing congestion alone. The method is evaluated in SUMO (Simulation of Urban MObility) using standard traffic metrics such as waiting time, queue length, throughput, and $\mathbf{C O}_{\mathbf{2}}$ emissions. Results show that the proposed reward produces better throughput-emission trade-offs and more stable learning behavior than delay or queue-based rewards, as well as classical controllers such as Max Pressure and LQF.


## I. Introduction

Urban traffic congestion imposes substantial economic and environmental costs, with recent analyses estimating billions in annual losses due to delayed travel times and lost productivity [1], [2]. This motivates the need for intelligent control strategies that optimize existing infrastructure without major physical expansions. Traditional Adaptive systems (e.g., SCOOT [3] and SCATS or LQF [4]) rely on rule-based or model-driven logic derived from historical traffic patterns. Although effective under moderate demand, these approaches struggle in highly dynamic environments characterized by stochastic flows and nonlinear interactions. Consequently, recent research has increasingly explored Deep Reinforcement Learning (DRL) as a data-driven alternative for adaptive traffic signal control [5], [6]. In DRL-based traffic control, an intersection is modeled as an agent that learns signal policies through interaction with its environment, as illustrated in Fig. 1. Methods based on Deep Q-Networks, policy-gradient algorithms, and multi-agent learning have demonstrated the ability to reduce delay and queue length compared to conventional controllers [7], [8], [9]. Despite these advances, one critical design element remains insufficiently understood: the reward function. Because the reward defines the optimization objective, it directly shapes learned policies. Most existing formulations rely on delay or queue-based penalties, which can induce undesirable behaviors such as

[^0]![](https://cdn.mathpix.com/cropped/8dad3ffc-e4ec-4407-8cac-b97022bc7492-1.jpg?height=397&width=705&top_left_y=670&top_left_x=1175)
Fig. 1. The traffic signal control problem is modeled as a Markov Decision Process (MDP) where the agent observes real-time intersection states (phase, density, queues) from SUMO via its programming interface (TraCI), selects signal phases as actions, and receives a momentum-based reward.

excessive phase switching [10], [11]. Such flickering policies may minimize instantaneous congestion but disrupt vehicle platoons, producing stop-and-go oscillations that increase fuel consumption, emissions, and collision risk [12], [13], [14]. Current mitigation strategies typically impose fixed constraints, such as minimum green times or switching penalties. While these heuristics improve stability, they reduce responsiveness because they do not adapt to real-time traffic conditions. This reveals a fundamental limitation of conventional reward design: the objective often penalizes congestion after it forms rather than encouraging stable flow dynamics. In this context, PressLight [15] integrates Max Pressure [16] as a reward function. However, this approach exhibits a single-objective bias, optimizing throughput without considering other performance metrics. To address this limitation, we propose a Momentum-Based Reward Function (MBRF) that incorporates traffic flow continuity directly into the learning objective. Instead of penalizing delay, the reward promotes sustained vehicle motion by incentivizing phase persistence proportional to observed discharge efficiency. This formulation aligns the learning objective with physical traffic behavior, encouraging smoother control policies without rigid constraints.

This work introduces a momentum-based reward for traffic signal control that promotes continuous vehicle movement. Results show improved traffic efficiency and lower emissions without explicitly optimizing environmental metrics.

## II. Related Work

Traffic signal control has evolved from analytical timing methods to adaptive and learning-based strategies. Early approaches derived optimal signal timings using traffic flow theory, while later adaptive systems introduced feedback mechanisms to adjust parameters in real time. Networklevel controllers, such as max-pressure methods, extended these ideas by using queue dynamics to achieve stability guarantees. Although theoretically grounded, these methods depend on calibrated models and may degrade under highly variable traffic conditions. Reinforcement learning offers a flexible alternative that learns control policies directly from interaction data. Early studies showed that RL controllers can outperform fixed-time signals, and subsequent work incorporated deep neural networks to handle high-dimensional traffic states [8], [9], [17]. Recent research has focused on scalability through decentralized and multi-agent frameworks capable of coordinating large networks [6]. These advances demonstrate the potential of DRL but also reveal sensitivity to system design choices, particularly state representation and reward formulation [5]. Reward design is especially influential because it determines the objective optimized during training. Most existing work uses penalty-based rewards derived from delay, queue length, travel time, or weighted combinations of performance metrics [7], [10], [18], [19], [20]. Although effective in some scenarios, such rewards may provide sparse feedback or bias optimization toward a single metric. Several studies aim to stabilize learning by using switching penalties, action masking, or explicit platoon detection, but these approaches either constrain policy flexibility or introduce additional modeling complexity [11], [20]. Recent efforts have incorporated environmental objectives by embedding emission estimation models into the reward signal [13]. While this can improve sustainability metrics, emission estimates are often noisy, and using them can be computationally expensive. Another work [21] proposed weighted reward-shaping schemes to reduce CO2 emissions. However, it is important to note that their approach depends on the types of vehicles, where they assume the aid of a computer vision system to classify vehicle types and then optimize traffic to reduce CO2 emissions. An alternative is to promote stable traffic flow directly, since instability is a primary cause of excess emissions [12], [14]. Motivated by these observations, this work investigates a motioncentric reward that encourages continuous vehicle movement rather than penalizing congestion. The proposed formulation is compatible with different traffic scenarios and can be extended to heterogeneous traffic settings. By aligning the learning objective with traffic flow dynamics, the proposed approach promotes stable policies that improve efficiency, robustness, and environmental performance.

## III. Problem Formulation

Adaptive traffic signal control is formulated as a Markov Decision Process (MDP), a standard framework used in reinforcement learning-based traffic control. The problem is defined by the tuple $(\mathcal{S}, \mathcal{A}, \mathcal{P}, R, \gamma)$, where $\mathcal{S}$ denotes the

![](https://cdn.mathpix.com/cropped/8dad3ffc-e4ec-4407-8cac-b97022bc7492-2.jpg?height=511&width=516&top_left_y=172&top_left_x=1257)
Fig. 2. Two-way single intersection with through, left, and right options in each lane with different road users

state space, $\mathcal{A}$ the action space, $P$ the transition dynamics, $R$ the reward function, and $\gamma \in[0,1]$ the discount factor. At each decision step, the agent observes the traffic state, selects a signal phase, and receives a reward determined by the resulting traffic conditions.

## A. State Representation

The state vector captures both traffic conditions and signal status, following commonly used representations in DRL-based traffic signal control [21], [22]:

$$
\mathbf{s}=\left[p, g, d_{1}, \ldots, d_{n}, q_{1}, \ldots, q_{n}\right],
$$

where $p$ denotes the current signal phase, $g$ indicates whether the minimum green time constraint has been satisfied, $d_{i}$ represents lane density, and $q_{i}$ denotes queue length for lane $i$. Such hybrid state representations combining signal information and traffic measurements have been shown to provide sufficient information for learning effective signal policies [22]. Fig. 2 shows the intersection environment.

## B. Action Space

The action space is discrete and determines which green phase is activated next. For the two-phase intersection used in this study, the agent selects between North-South green or East-West green, giving $\mathcal{A}=\{0,1\}$. Each action applies the chosen phase for a fixed control interval $\Delta t$. If the selected phase differs from the current one, the simulator automatically inserts a yellow transition phase before switching.

## C. Reward Design

Reward formulation is critical because it defines the learning objective and strongly influences policy behavior. Conventional approaches typically use delay or queue-based penalties to minimize congestion. While effective in some cases, such rewards may encourage short-term optimization and unstable switching behavior.

To address this limitation, we propose a Momentum-Based Reward Function (MBRF) that encourages sustained traffic flow. The reward at time $t$ is defined as

$$
R_{t}=\frac{1}{M} \sum_{i=1}^{M} m_{i} v_{i},
$$

where $m_{i}$ is the mass of vehicle, $v_{i}$ is the speed of vehicle $i$, and $M$ is the number of vehicles in the intersection region. In the homogeneous setting $\left(m_{i}=1\right)$, this formulation effectively incentivizes sustained vehicle motion through a speed-based objective, promoting smoother traffic flow and reducing stop-and-go behavior, which are known contributors to increased emissions and instability [6]. In the heterogeneous setting with mixed traffic, we assign different $m_{i}$ values to vehicles such as buses, trucks, and bikes, thereby creating a true momentum-based metric. This penalizes the deceleration of high-mass vehicles more strongly and helps reduce $C O_{2}$ emissions.

We compare the proposed reward with commonly used formulations: waiting-time reward [23], $r_{t}=-w_{t}$; queuelength reward [22], $r_{t}=-q_{t}$; and differential waiting reward [7], $r_{t}=w_{t-1}-w_{t}$.

## D. Learning Algorithm

We employ a Deep Q-Network (DQN) to learn optimal traffic signal control policies. In reinforcement learning, an agent interacts with the environment by observing a state $\mathbf{s}_{t}$, selecting an action $a_{t}$, receiving a reward $R_{t+1}$, and transitioning to a new state $\mathbf{s}_{t+1}$. The objective is to maximize the expected discounted return [24]

$$
G_{t}=\sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1},
$$

where $\gamma \in(0,1]$ is the discount factor.
To balance exploration and exploitation, actions are selected using an $\epsilon$-greedy policy:

$$
a_{t}= \begin{cases}\operatorname{random} \text { action, } & \text { with probability } \epsilon, \\ \underset{a}{\arg \max } Q\left(\mathbf{s}_{t}, a\right), & \text { with probability } 1-\epsilon .\end{cases}
$$

The Q-values are updated using

$$
Q\left(\mathbf{s}_{t}, a_{t}\right) \leftarrow Q\left(\mathbf{s}_{t}, a_{t}\right)+\alpha\left[R_{t+1}+\gamma \max _{a} Q\left(\mathbf{s}_{t+1}, a\right)-Q\left(\mathbf{s}_{t}, a_{t}\right)\right],
$$

where $\alpha$ is the learning rate. In DQN, a neural network approximates $Q(\mathbf{s}, a)$ for all actions, enabling scalable learning in high-dimensional state spaces.

To stabilize training, we use experience replay and a separate target network. The target network is a copy of the main Q-network and is used to compute the target value in the update step, while the main network is trained. The target network is periodically updated with the weights of the main network, which helps reduce instability and prevents the learning process from diverging. The Q-network is implemented as a multilayer perceptron with two hidden layers of 64 neurons each and ReLU activations. The agent learns a policy $\pi(a \mid \mathbf{s})$ that maximizes the expected cumulative reward

$$
J(\pi)=\mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t} R_{t}\right],
$$

which encourages sustained vehicle motion and improved traffic flow efficiency.

TABLE I
DQN Hyperparameters for Traffic Signal Control
| Parameter | Description / Value |
| :--- | :--- |
| m | 1 |
| Learning Rate $(\alpha)$ | 0.001 |
| Discount Factor $(\gamma)$ | 0.99 |
| Target Network Update Interval | 500 steps |
| Exploration ( $\epsilon$-greedy) | $0.05 \rightarrow 0.01$ |
| Replay Buffer | Enabled |
| Episode Duration | 1000 sec per episode |
| Evaluation Frequency | Every 10,000 steps |


## IV. Experimental Setup and Evaluation

## A. Simulation Environment

Experiments are conducted using the SUMO (Simulation of Urban MObility) traffic simulator. The environment consists of a four-arm single intersection with two-phase control (North-South and East-West). Traffic demand is generated using randomized route files to create variable density conditions and avoid overfitting to a single traffic pattern.

Each episode corresponds to a complete simulation rollout. To ensure statistical reliability, results are averaged over multiple independent evaluation episodes. Signal timing parameters follow fixed operational limits: minimum green time $g_{\text {min }}=5 \mathrm{~s}$, maximum green time $g_{\text {max }}=50 \mathrm{~s}$, yellow phase duration of 2 s, and control interval $\Delta t=5 \mathrm{~s}$. These values match the simulator configuration used during training and evaluation.

## B. Training Configuration

The DQN agent is trained for a fixed number of interaction steps using experience replay and a target network for stabilization. Traffic demand patterns are randomized across episodes to improve generalization. The network hyperparameters used in training are summarized in Table I, and all reward formulations are trained under identical hyperparameters to ensure fair comparison.

## C. Baseline Controllers

We compare the proposed Momentum-Based Reward Function (MBRF) against learning-based baselines using waiting-time, queue-length, and differential waiting rewards, as well as classical controllers including Max Pressure and Longest Queue First (LQF). All reinforcement learning agents use the same network architecture and training configuration to ensure fair comparison.

## D. Evaluation Metrics

Performance is evaluated using standard traffic engineering metrics:

- Average Waiting Time (s)
- Average Queue Length
- Throughput (vehicles completed)
- Average Travel Time (s)
- Total CO ${ }_{2}$ Emissions

$\mathrm{CO}_{2}$ emissions are computed directly from SUMO's emission model. These metrics are widely used in traffic signal control studies [20].

![](https://cdn.mathpix.com/cropped/8dad3ffc-e4ec-4407-8cac-b97022bc7492-4.jpg?height=483&width=812&top_left_y=193&top_left_x=204)
Fig. 3. Average waiting time during evaluation episodes.

![](https://cdn.mathpix.com/cropped/8dad3ffc-e4ec-4407-8cac-b97022bc7492-4.jpg?height=481&width=810&top_left_y=829&top_left_x=206)
Fig. 4. Average queue length during evaluation episodes.

## E. Statistical Evaluation

To account for stochasticity in traffic generation and learning, each experiment is repeated across 3 random seeds. Reported results correspond to mean performance, and standard deviation is included where appropriate.

## V. Results and Discussion

Initially, we show the results for the homogeneous setting in sections V-A to V-D. Table II summarizes the quantitative performance comparison across all evaluated controllers, and Figs. 3-7 illustrate the temporal evolution of each metric. Reported values correspond to the mean ± standard deviation across three random seeds. Then we discuss the heterogeneous setting in Sec. V-E and the results are summarized in Table III.

## A. Traffic Efficiency and Congestion Dynamics

Fig. 3 shows that the waiting-time reward baseline produces rapidly increasing cumulative waiting, consistent with its high final value of 320.1 s in Table II. Classical controllers exhibit similarly large totals (Max Pressure: 323.6 s, Longest Queue First: 314.1 s), indicating limited congestion mitigation capability under the tested demand conditions. In contrast, the differential waiting reward achieves the lowest mean waiting time (4.4 s), followed by the queue-based reward (9.3 s). The proposed momentum-based reward maintains

![](https://cdn.mathpix.com/cropped/8dad3ffc-e4ec-4407-8cac-b97022bc7492-4.jpg?height=481&width=810&top_left_y=196&top_left_x=1106)
Fig. 5. Throughput comparison across methods.

![](https://cdn.mathpix.com/cropped/8dad3ffc-e4ec-4407-8cac-b97022bc7492-4.jpg?height=483&width=810&top_left_y=840&top_left_x=1106)
Fig. 6. Average travel time comparison.

a moderate waiting time of 16.7 s, remaining significantly lower than classical baselines while avoiding the extreme growth observed in delay-minimization approaches.

Queue dynamics in Fig. 4 further highlight these differences. The waiting-time reward leads to severe queue accumulation (79.8 vehicles on average), and classical controllers also sustain large queues (58.1 and 64.4 vehicles for Max Pressure and LQF, respectively). The proposed method achieves the lowest mean queue length (13.0 vehicles), slightly outperforming both the queue-based and differentialreward methods (13.6 vehicles each). Additionally, the queue trajectory under the momentum reward stabilizes earlier and exhibits smaller variance, suggesting faster convergence to steady operating conditions.

Throughput trends shown in Fig. 5 demonstrate clear separation between classical and learning-based strategies. Classical controllers terminate at substantially lower totals (348 and 323 vehicles), whereas learning-based approaches maintain near-linear growth throughout the episode. The proposed method achieves the highest throughput overall (664 vehicles), exceeding differential waiting (656 vehicles) and queue-based reward (654 vehicles). This indicates that encouraging sustained vehicle motion improves effective intersection utilization beyond what is achieved by directly penalizing congestion measures.

TABLE II
Performance averaged across three random seeds. Best values per metric are shown in bold.
| Method | Waiting (s) | Queue | Throughput | Travel (s) | $\mathrm{CO}_{2}(\mathrm{~g})$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| DQN-Wait | $320.1 \pm 0.2$ | $79.8 \pm 0.0$ | $381 \pm 1$ | $\mathbf{2 2 . 6} \pm \mathbf{0 . 2}$ | $28362.1 \pm 78.7$ |
| DQN-Queue | $9.3 \pm 3.6$ | $13.6 \pm 2.1$ | 654 ± 5 | $49.5 \pm 3.7$ | $16818.4 \pm 1040.4$ |
| DQN-Diff | $\mathbf{4 . 4} \pm \mathbf{0 . 5}$ | $13.6 \pm 2.5$ | 656 ± 9 | $47.8 \pm 5.1$ | $16219.6 \pm 1776.7$ |
| Proposed (MBRF) | $16.7 \pm 11.0$ | $\mathbf{1 3 . 0} \pm \mathbf{2 . 6}$ | $\mathbf{6 6 4} \pm \mathbf{4}$ | $41.9 \pm 1.2$ | $14337.1 \pm 673.5$ |
| Max Pressure | $323.6 \pm 77.5$ | $58.1 \pm 10.9$ | $348 \pm 201$ | $26.5 \pm 2.0$ | $22437.0 \pm 406.5$ |
| Longest Queue | $314.1 \pm 95.5$ | $64.4 \pm 5.7$ | $323 \pm 196$ | $35.7 \pm 7.8$ | $24486.5 \pm 1611.7$ |


TABLE III
Heterogeneous traffic control. Best values per metric are shown in bold.
| Method | Waiting (s) | Queue | Throughput | Travel (s) | $\mathrm{CO}_{2}(\mathrm{~g})$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| DQN-Wait | $296.2 \pm 4.4$ | $57.8 \pm 2.3$ | $231 \pm 3$ | $62.3 \pm 3.3$ | $20571.3 \pm 722.9$ |
| DQN-Queue | $16.1 \pm 11.7$ | $22.1 \pm 13.8$ | $429 \pm 60$ | $65.0 \pm 15.4$ | $15257.9 \pm 6722.6$ |
| DQN-Diff | $\mathbf{1 0 . 5} \pm \mathbf{1 3 . 1}$ | $\mathbf{1 5 . 1} \pm \mathbf{1 2 . 7}$ | 455 ± 61 | $53.9 \pm 13.8$ | $12808.6 \pm 6742.3$ |
| Proposed (MBRF) | $11.8 \pm 7.0$ | $15.2 \pm 10.1$ | $\mathbf{5 1 9} \pm \mathbf{1 0 8}$ | $49.6 \pm 8.6$ | $12545.0 \pm 5310.9$ |
| Max Pressure | $298.4 \pm 100.1$ | $52.3 \pm 6.7$ | $348 \pm 193$ | $\mathbf{3 6 . 6} \pm \mathbf{9 . 0}$ | $22052.7 \pm 2345.2$ |
| Longest Queue | $275.7 \pm 102.7$ | $57.2 \pm 5.1$ | $356 \pm 188$ | $44.3 \pm 6.9$ | $23632.1 \pm 2767.4$ |


![](https://cdn.mathpix.com/cropped/8dad3ffc-e4ec-4407-8cac-b97022bc7492-5.jpg?height=486&width=812&top_left_y=928&top_left_x=204)
Fig. 7. Total $\mathrm{CO}_{2}$ emissions comparison.

## B. Travel Time Performance

Average travel time results further illustrate trade-offs between objectives. Although the waiting-time reward achieves the lowest travel time (22.6 s), it is accompanied by extremely poor queue and emission performance. Among the more balanced approaches, the proposed momentum-based reward achieves an average travel time of 41.9 s, improving upon queue-based (49.5 s) and differential waiting (47.8 s) rewards. This suggests that promoting sustained motion enhances end-to-end traffic efficiency rather than merely minimizing instantaneous delay.

## C. Emission Performance

$\mathrm{CO}_{2}$ emission trends in Fig. 7 closely follow stability and throughput patterns. The proposed method achieves the lowest total emissions (14337 g), outperforming queuebased (16818 g) and differential waiting (16219 g) rewards. Compared to the waiting-time reward (28362 g), emissions are reduced by approximately 49\%. Classical baselines also produce substantially higher emissions (22437 g for Max Pressure and 24486 g for LQF). These results support the hypothesis that smoother traffic flow reduces stop-and-go oscillations, thereby lowering fuel consumption and emissions without explicitly optimizing for environmental metrics.

## D. Training Consistency and Performance

Across all figures, delay-oriented rewards exhibit wider confidence intervals, indicating higher variability under stochastic traffic demand. In contrast, the proposed reward demonstrates lower variance across random seeds, particularly in throughput (±4 vehicles) and emissions (±673 g). The relatively small standard deviations suggest consistent policy performance and reduced sensitivity to initialization.

Overall, these results suggest that the motion-centric reward provides a well-conditioned learning signal, leading to consistent training outcomes while maintaining responsiveness to traffic dynamics.

## E. Heterogeneous Traffic

While the primary evaluation utilizes a uniform mass $(m=1)$ to isolate general motion dynamics, real-world traffic is highly heterogeneous. Hence, we conducted an evaluation incorporating actual vehicle masses queried directly from the simulator with a distribution of 50\% passenger cars, 20\% trucks, 15\% buses, and 15\% motorcycles. These classes are assigned masses of 1,500 kg, 8,000kg, 12,000 kg, and 200 kg, respectively. The MBRF calculates rewards by scaling each vehicle's instantaneous momentum relative to a standard car mass (1,500 kg). Under this formulation, reductions in the speed of high-mass vehicles contribute more strongly to the reward signal than equivalent reductions for passenger cars.

As summarized in Table III, this heterogeneous momentum reward achieved a throughput of 519 vehicles and reduced total $\mathrm{CO}_{2}$ emissions to 12545 g during a single-seed run. The differential waiting reward yielded a slightly lower average queue length $(15.1 \pm 12.7)$ than the proposed MBRF (15.2 ± 10.1). However, the difference is very small relative to the variance. In contrast, the proposed method showed more consistent performance across evaluation metrics while maintaining the highest throughput and lowest emissions. Max Pressure achieves a lower average travel time in this
setting, but it performs worse in the remaining metrics, including waiting time, queue length, throughput, and $\mathrm{CO}_{2}$ emissions.

## VI. Conclusion and Future Work

In conclusion, the results demonstrate that optimizing a single congestion metric leads to clear performance tradeoffs. While other rewards reduce nominal travel time, these approaches either degrade throughput, increase emissions, or exhibit instability. Classical pressure-based heuristics remain stable but underutilize intersection capacity. Among the evaluated methods, the proposed reward achieves the highest throughput, the lowest queue length, the lowest emissions, and competitive travel time. These findings indicate that directly incentivizing vehicle motion enables implicit multiobjective optimization, yielding balanced improvements in efficiency, stability, and environmental performance without requiring manually weighted reward terms in the evaluated intersection setting.

A notable limitation of this work is that experiments were performed solely on a fully observable, isolated intersection with basic two-phase control. Deployed traffic systems are inherently more complex, frequently contending with limited sensor visibility, communication latency, and broader multiintersection networks. Currently, experiments have been conducted only with the DQN algorithm. Future work will involve evaluating the method with other RL approaches, such as PPO and actor-critic methods, and implementing larger multi-intersection traffic networks.

## References

[1] European Parliament, "Co2 emissions from cars: facts and figures (infographics)," https://www.europarl.europa.eu/topics/en/article/20190313STO31218/co2emissions-from-cars-facts-and-figures-infographics, 2019.
[2] Niall McCarthy, "Traffic congestion costs u.s. cities billions of dollars every year [infographic])," https://www.forbes.com/sites/niallmccarthy/2020/03/10/trafficcongestion-costs-us-cities-billions-of-dollars-every-year-infographic/, 2020.
[3] K. Liu, "Design and application of real-time traffic simulation platform based on utc/scoot and vissim," Journal of Simulation, vol. 18, no. 4, pp. 539-556, 2024. [Online]. Available: https://doi.org/10.1080/17477778.2023.2233464
[4] R. Wunderlich, I. Elhanany, and T. Urbanik, "A stable longest queue first signal scheduling algorithm for an isolated intersection," in International Conference on Vehicular Electronics and Safety, 2007, pp. 1-6.
[5] H. Wei, G. Zheng, V. Gayah, and Z. Li, "A survey on traffic signal control methods," 2020. [Online]. Available: https://arxiv.org/abs/1904.08117
[6] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 3, pp. 1086-1095, 2020.
[7] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light cycle control," IEEE Transactions on Vehicular Technology, vol. 68, no. 2, pp. 1243-1253, 2019.
[8] S. S. Mousavi, M. Schukat, and E. Howley, "Traffic light control using deep policy-gradient and value-function-based reinforcement learning," IET Intelligent Transport Systems, vol. 11, no. 7, pp. 417-423, 2017. [Online]. Available: https://ietresearch.onlinelibrary.wiley.com/doi/abs/10.1049/ietits.2017.0153
[9] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining. ACM, 2018, pp. 2496-2505.
[10] X. Tan, Y. Zhou, and X. Jiao, "Traffic signal control based on deep reinforcement learning using state fusion and trend reward," Engineering Applications of Artificial Intelligence, vol. 159, p. 111701, 2025. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S0952197625017038
[11] Q. Jiang, M. Qin, H. Zhang, X. Zhang, and W. Sun, "Blindlight: High robustness reinforcement learning method to solve partially blinded traffic signal control problem," IEEE Transactions on Intelligent Transportation Systems, vol. 25, no. 11, pp. 16625-16 641, 2024.
[12] M. Li, Z. Li, C. Xu, and T. Liu, "Deep reinforcement learning-based vehicle driving strategy to reduce crash risks in traffic oscillations," Transportation Research Record: Journal of the Transportation Research Board, vol. 2674, p. 036119812093797, 082020.
[13] J. Lv, Z. Wang, and J. Ma, "Carbon emission reduction in traffic control: A signal timing optimization method based on rainbow dqn," Applied Sciences, vol. 15, no. 3, 2025. [Online]. Available: https://www.mdpi.com/2076-3417/15/3/1101
[14] G. Zhang, F. Chang, J. Jin, F. Yang, and H. Huang, "Multiobjective deep reinforcement learning approach for adaptive traffic signal control system with concurrent optimization of safety, efficiency, and decarbonization at intersections," Accident Analysis \& Prevention, vol. 199, p. 107451, 2024. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S0001457523004980
[15] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, ser. KDD '19. New York, NY, USA: Association for Computing Machinery, 2019, p. 1290-1298. [Online]. Available: https://doi.org/10.1145/3292500.3330949
[16] P. Varaiya, "The max-pressure controller for arbitrary networks of signalized intersections." Springer Nature, mar 2013, pp. 27-66.
[17] J. Tan, Q. Yuan, W. Guo, N. Xie, F. Liu, J. Wei, and X. Zhang, "Deep reinforcement learning for traffic signal control model and adaptation study," Sensors, vol. 22, no. 22, 2022. [Online]. Available: https://www.mdpi.com/1424-8220/22/22/8732
[18] K. Bálint, T. Tamás, and B. Tamás, "Deep reinforcement learning based approach for traffic signal control," Transportation Research Procedia, vol. 62, pp. 278-285, 2022, 24th Euro Working Group on Transportation Meeting. [Online]. Available: https://www.sciencedirect.com/science/article/pii/S2352146522001624
[19] J. Park, G. Zhang, C. Wang, H. Wang, and Z.-P. Jiang, "Integrated routing and traffic signal control for cavs via reinforcement learning approach," in 2024 IEEE 27th International Conference on Intelligent Transportation Systems (ITSC), 2024, pp. 558-563.
[20] T. Yuan and P. A. Ioannou, "Integrated freeway traffic control using q-learning with adjacent arterial traffic considerations," IEEE Trans. on Intelligent Transportation Systems, vol. 26, no. 6, pp. 7655-7666, 2025.
[21] P. Agand, A. Iskrov, and M. Chen, "Deep reinforcement learningbased intelligent traffic signal controls with optimized co2 emissions," in 2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2023, pp. 5495-5500.
[22] L. N. Alegre, "SUMO-RL," https://github.com/LucasAlegre/sumo-rl, 2019.
[23] J. Ault, J. P. Hanna, and G. Sharon, "Learning an interpretable traffic signal control policy," in Proceedings of the 19th International Conference on Autonomous Agents and MultiAgent Systems, ser. AAMAS '20. Richland, SC: International Foundation for Autonomous Agents and Multiagent Systems, 2020, p. 88-96.
[24] R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction, 2nd ed. The MIT Press, 2018. [Online]. Available: http://incompleteideas.net/book/the-book-2nd.html

[^0]:    ${ }^{1}$ Institute of Technology, University of Tartu, mundane@ut.ee, amith.manoharan@ut.ee, arun.singh@ut.ee

    This research was co-funded by the European Union and the Estonian Research Council through the TEM-TA101 project. The work was also funded through the Estonian Research Council Grant PSG753.

