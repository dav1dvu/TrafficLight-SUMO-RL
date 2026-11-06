# Analyzing Collision Rates in Large-Scale Mixed Traffic Control via Multi-Agent Reinforcement Learning 

Muyang Fan<br>Department of Computer Science<br>University of Memphis<br>Memphis, USA


#### Abstract

Vehicle collisions remain a major challenge in largescale mixed traffic systems, especially when human-driven vehicles (HVs) and robotic vehicles (RVs) interact under dynamic and uncertain conditions. Although Multi-Agent Reinforcement Learning (MARL) offers promising capabilities for traffic signal control, ensuring safety within such environments is still difficult. As a direct indicator of traffic risk, the collision rate must be understood and incorporated into traffic control design.

This study investigates the primary factors influencing collision rates in a MARL-governed Mixed Traffic Control (MTC) network. We examine three dimensions: total vehicle count, signalized-unsignalized intersection configurations, and turningmovement strategies. Through controlled simulation experiments, we evaluate how each factor affects collision likelihood.

Results show that the collision rates are susceptible to traffic density, signal coordination level, and turning-control design. The findings provide practical insights for improving the safety and robustness of MARL-based mixed traffic control systems, supporting the development of intelligent transportation systems where both efficiency and safety are jointly optimized.


## I. Introduction

Vehicle collisions remain one of the most critical challenges in modern transportation systems, not only posing direct threats to human life and roadway safety but also reducing traffic efficiency and imposing substantial economic burdens. According to the previous annual report by the U.S. National Highway Traffic Safety Administration (NHTSA), traffic collisions in the United States result in 35,000-43,000 fatalities and more than 2.7 million injuries each year, making traffic crashes one of the most significant public health issues in the nation [1]. Economically, the U.S. Department of Transportation (DOT) reports that the annual economic loss caused by traffic collisions exceeds US\$1 000 billion, including medical expenses, productivity loss, property damage, law enforcement costs, and congestion-related delays [2].

Although autonomous driving technologies and intelligent traffic networks have made significant progress in recent years, ensuring safety in large-scale Mixed Traffic Control (MTC) systems via Multi-Agent Reinforcement Learning (MARL) remains highly challenging. [3] In mixed environments where human-driven vehicles (HVs) and robot vehicles (RVs) coexist, the stochastic nature of human driving behaviour, dynamic signal timing variations, and heterogeneous traffic densities collectively introduce unpredictable risks, thereby increasing uncertainty for Reinforcement Learning (RL) and multi-agent coordination systems [4].

Among various performance indicators, the vehicle collision rate is one of the most direct and quantitative measures of traffic safety [5]. Understanding the key factors that influence collision rates not only helps identify potential safety risks but also provides essential insights for developing more adaptive and robust traffic control strategies. Incorporating collision rate into control objectives enables MARL-based traffic systems to better balance efficiency and safety, ensuring safer and more stable operation under complex and dynamic traffic conditions.

This study systematically analyzes the key factors that affect collision rates in a large-scale mixed traffic network governed by MARL. Specifically, we investigate three dimensions:

- Signalized-unsignalized configuration ratio: representing different levels of Robotic vehicles control coordination;
- Total number of vehicles: reflecting the impact of traffic density on collision risk;
- Turning-movement control: changing left-turn into straight movements could reduce conflicts.

By conducting controlled experiments on a large-scale traffic network of 14 intersections using the Simulation of Urban MObility (SUMO) [6]under various traffic control conditions, this work aims to uncover the underlying mechanisms that lead to collision events and to provide quantitative guidance for designing safer large-scale mixed traffic control systems. The code of our work is available at https://github.com/cgchrfchscyrh/MixedTrafficControl_IROS.

## II. Related Work

Recent studies have shown that traffic flow in mixed traffic environments exhibits increased unpredictability and instability [7]. Further research indicates that in high-density scenarios, interactions between human-driven vehicles (HVs) and robot vehicles (RVs) introduce nonlinear risks that substantially increase the probability of collisions [8]. However, most of the existing work is limited to small-scale corridors or isolated intersections, leaving a lack of systematic collision analysis at the scale of large traffic networks.

Recent advances demonstrate that Multi-Agent Reinforcement Learning (MARL), particularly in distributed forms, can enhance traffic throughput, reduce delays, and achieve scalable signal coordination in large urban networks [9]-[20]. However,
these studies predominantly focus on efficiency-related metrics (e.g., travel time, queue length), while largely neglecting safety considerations. Only a few attempts have incorporated risksensitive objectives into MARL, yet very limited work has explicitly adopted collision rate as a safety evaluation metric or examined it in mixed HV-RV environments.

Existing research also highlights that turning movements at intersections - especially left-turn versus opposing-through conflicts-are among the primary sources of angle collisions and severe crashes [21]. Previous studies have explored approaches such as geometric redesign, protected left-turn phases, and signal phase restructuring to reduce conflict points [22]. Although these methods have demonstrated effectiveness in low- to medium-volume scenarios, they have not been thoroughly validated in large-scale MARL-controlled mixed traffic networks, where the complexity of HV-RV interactions may introduce additional safety challenges.

Unlike recent and existing studies, which primarily focus on efficiency improvements in small-scale networks or single-intersection settings, our work performs a systematic, network-level analysis of collision rates in a 14-intersections mixed traffic system governed by MARL. Specifically, we examine how three conventional structural factors-the proportion of signalized versus unsignalized intersections, the overall traffic demand, and the elimination of left-turn movements-collectively influence collision outcomes in HV-RV environments, which represents one of the large-scale studies to explicitly evaluate collision rate as a primary safety metric under MARL control.

## III. Methodology

The problem for robotic vehicles (RVs) operating at unsignalized intersections is modelled as a decentralized partially observable Markov decision process (Dec-POMDP), formally defined as a six-tuple $\mathcal{M}=\langle\mathcal{S}, \mathcal{U}, P, R, \mathcal{O}, \lambda\rangle$. Here, $\mathcal{S}$ denotes the global state space of the mixed-traffic environment, while $\mathcal{U}$ represents the joint action space comprising individual maneuver decisions made by RVs. The stochastic transition function $P\left(\mathbf{s}_{t+1} \mid \mathbf{s}_{t}, \mathcal{U}\right)$ reflects the evolution of the state of the system driven by vehicle interactions, and the reward function $R\left(\mathbf{s}_{t}, \mathcal{U}\right)$ evaluates immediate performance in terms of safety and mobility. Each RV receives a private observation $\mathbf{s}_{t}^{(j)} \in \mathcal{O}$ rather than full access to the global state, which enforces decision-making under partial observability. The discount factor $\lambda \in(0,1)$ regulates the contribution of long-term effects. This formulation captures decentralized decision-making under incomplete information, which is fundamental for cooperative control in large-scale mixed-traffic systems [23], [24].

## A. Reinforcement Learning Formulation

Rainbow DQN is adopted in this study due to its stability, sample efficiency, and robustness in complex mixed traffic environments. Traditional DQN often suffers from Q-value overestimation, unstable learning, and slow convergence under the high stochasticity and partial observability inherent in MARL-based traffic networks. Rainbow integrates several key enhancements-including Double Q-learning, Dueling Networks, Prioritized Replay, and Distributional RL (C51), which together provide more accurate value estimation, improved training stability, and better sensitivity to sparse high-risk events such as collisions [25]-[27]. The RVs are trained using a multi-agent variant of the Rainbow Deep Q-Network (Rainbow-DQN) through the integration of distributional reinforcement learning, Double Q-learning, and Dueling Network structures. During training, the Q-function is modeled using a Dueling Network architecture to separately represent the statedependent utility and the relative advantage of each action. Formally, the approximation is expressed as:

$$
Q_{\varphi}(\mathbf{s}, u)=U_{\varphi}(\mathbf{s})+\left[A_{\varphi}(\mathbf{s}, u)-\frac{1}{|\mathcal{U}|} \sum_{u^{\prime} \in \mathcal{U}} A_{\varphi}\left(\mathbf{s}, u^{\prime}\right)\right],
$$

where $U_{\varphi}(\mathbf{s})$ denotes the estimated baseline value of observation $\mathbf{s}$ and $A_{\varphi}(\mathbf{s}, u)$ quantifies the relative preference for selecting action $u$. The subtractive normalization ensures that the advantage function remains identifiable and stabilizes optimization in multi-agent settings.

Each RV $j \in \mathcal{M}$ optimizes a shared stochastic driving policy $\pi_{\vartheta}$ by maximizing the discounted sum of future rewards:

$$
J\left(\pi_{\vartheta}\right)=\mathbb{E}_{\pi_{\vartheta}}\left[\sum_{t=0}^{T-1} \lambda^{t} R_{t}^{(j)}\right] .
$$

Its observation vector aggregates lane-level traffic information:

$$
\mathbf{s}_{t}^{(j)}=\left\{L_{k}, d_{k}, \eta_{k} \mid k \in \mathcal{L}\right\},
$$

where $L_{k}$ is the queue length, $d_{k}$ the delay associated with lane $k$, and $\eta_{k}$ an indicator of whether the conflict zone is currently occupied.

The RV selects from two manoeuvre actions:

$$
u_{t}^{(j)} \in\left\{u^{\text {go }}, u^{\text {stop }}\right\} .
$$

The reward function balances mobility and safety using a weighted structure:

$$
R_{t}^{(j)}=\alpha R_{\text {flow }}+\beta R_{\text {safety }}, \quad \alpha>0, \beta<0,
$$

where

$$
R_{\text {flow }}=\left\{\begin{array}{ll}
+d_{k}, & u_{t}^{(j)}=u^{\text {go }}, \\
-d_{k}, & u_{t}^{(j)}=u^{\text {stop }},
\end{array} \quad R_{\text {safety }}=-\mathbb{I}(\text { collision }) .\right.
$$

## B. Modeling of Human-driven Vehicles

All human-driven vehicles (HVs) are governed by the Intelligent Driver Model (IDM) [28] to ensure realistic longitudinal motion based on dynamic headways and relative velocities. RVs adopt IDM behavior outside a predefined safety zone and activate the learned policy within a 30 m radius around intersections, allowing policy transition.

## C. Integrated Mixed Control of Intersections

The traffic network incorporates signalized and unsignalized intersections. Signalized intersections are governed by traffic lights, whereas unsignalized intersections rely on RVs executing the learned Stop/Go policy. This integrated structure forms a scalable mixed control architecture that mirrors real-world urban traffic, allowing coordinated decision-making between RL-controlled RVs and conventional signal control [29]-[31].

## D. Evaluation Metrics

We use Collision Rate (CR) as the primary safety metric for evaluating mixed traffic performance [32]. Collision Rate measures the proportion of vehicles that experienced at least one collision during the simulation. Collision Rate is defined as:

$$
C R=\frac{N_{\text {collided }}}{N_{\text {departed }}}
$$

where:

- $N_{\text {collided }}$ is the total number of vehicles involved in one or more collision events,
- $N_{\text {departed }}$ is the total number of vehicles that successfully departed from the network.

## IV. Experiments and Results

## A. Exeperiment Set-up

This study evaluates the MARL-based mixed traffic control framework on a 14-intersection urban network consisting of both signalized and unsignalized intersections under different scenarios. In this work, we denote U as an unsignalized intersection governed by the RV-based MARL controller, and S as a signalized intersection operated by a traditional fixed-time signal controller. A notation of the form $U+S$ represents the total network composition in terms of the number of unsignalized (U) and signalized (S) intersections. To investigate how network-level control structures influence collision dynamics, we construct five configurations with different proportions of signalized and unsignalized intersections:

- $12 U+2 S$ intersections,
- $10 U+4 S$ intersections,
- $8 U+6 S$ intersections,
- $6 U+8 S$ intersections,
- $4 U+10 S$ intersections.

The learning architecture adopts three fully connected layers with 512 neurons each, while employing a prioritized experience replay with capacity $50,000(\alpha=0.5)$ to accelerate convergence toward optimal policies. Key hyperparameters include discount factor $\gamma=0.99$, learning rate $5 \times 10^{-4}$, mini-batch size of 32 , and a control zone radius of 30 meters, determining when RVs transition from human-behavior emulation (IDM) to learned policies. Performance evaluation is conducted over 100 simulation rollouts, each lasting 1,000 s with approximately 8,000 and 6000 vehicles, separately, circulating in the network, ensuring statistical robustness.

To assess scalability and adaptability under increasing automation, four RV penetration levels (25\%, 40\%, 60\%, and 80\%) are examined. All RVs share the same decentralized policy and act independently based on their local observation $\mathrm{s}_{t}^{(j)}$, as presented in Methodology. Training is performed for 1,000 episodes for every experimental setting utilizing the Ray multi-agent learning framework.

The experimental study consists of three major components, each designed to examine a different factor influencing collision rates in mixed traffic control (MTC) environment under MARL-based decision making:

a Impact of Signalized/Unsignalized Intersection Configurations: We evaluate a 14 -intersections urban network under five mixed-control configurations: $12 U+$ $2 S, 10 U+4 S, 8 U+6 S, 6 U+8 S$, and $4 U$ + 10 S. These configurations are compared against a baseline to analyze how the proportion of traditional signalized intersections versus RV-controlled unsignalized intersections affect overall collision rates, and whether introducing RV-controlled intersections provides measurable safety benefits in MTC via MARL like conventional method does [33]. Signalized and unsignalized intersections rely on fundamentally different conflict-resolution mechanisms: signalized intersections separate movements temporally through phase scheduling, whereas unsignalized intersections resolve conflicts spatially through vehicle interactions. Varying the signalized-unsignalized composition therefore enables a systematic assessment of how intersection control structure influences collision dynamics.
b Impact of Traffic Demand Variation: To investigate the influence of traffic density, we reduce the total number of vehicles in each configuration from 7897 to 5911. Traffic demand directly modulates network density and the frequency of potential conflict events, making it one of the primary amplifiers of collision risk. In MARLcontrolled systems, traffic density additionally affects the stability and sensitivity of learned policies due to dynamic state coupling and partial observability. This allows us to assess whether changes in traffic demand alter collision patterns in an MTC-via-MARL system and whether such effects align with those commonly observed in conventional traffic networks.
c Impact of Turning-Movement Modification: All leftturn movements in the five configurations are replaced with straight-through movements while keeping traffic volume unchanged. Intersection directional modificationparticularly on left-turn is well known as a major contributor to reduce angle collisions in traditional traffic engineering [34], [35]. Eliminating left-turn movements provides a mechanism to examine whether classical safety-enhancing strategies remain effective and the sensitivity of MARL-based mixed traffic control to directional movement changes.

## B. Results

The experimental results presented in Fig. 1, Fig. 2, Fig. 3 and Table I, Table II, Table III demonstrate that increasing the
proportion of unsignalized intersections, reducing overall traffic demand, and converting left-turn movements into straightthrough flows generally lead to lower collision rates across the evaluated mixed traffic scenarios.

| Collision Rate(\%) |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| RV Rate | 12U+2S | 10U+4S | 8U+6S | 6U+8S | 4U+10S | Baseline |
| 20\% | 1.580 | 1.562 | 1.484 | 3.138 | 3.140 | 6.890 |
| 40\% | 0.667 | 1.148 | 1.950 | 2.162 | 3.390 | 4.430 |
| 60\% | 0.879 | 0.788 | 0.634 | 1.266 | 2.480 | 3.920 |
| 80\% | 0.595 | 0.593 | 0.884 | 0.754 | 1.060 | 2.820 |

TABLE I: Collision rates under five intersection configurations and the baseline scenario across different RV penetration rates, under a total of 7897 vehicles. Each configuration varies the proportion of unsignalized intersections controlled by robotic vehicles, enabling examination of how localized autonomy influences system-level safety. Generally, increasing RVs controlled unsignalized intersections reduced collision rates for the network of MTC via MARL.

| Collision Rate(\%) |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
| RV Rate | $\mathbf{1 2 U}+\mathbf{2 S}$ | 10U+4S | 8U+6S | 6U+8S | $\mathbf{4 U}+\mathbf{1 0 S}$ |
| 20\% | 1.060 | 1.096 | 1.230 | 1.510 | 3.060 |
| 40\% | 0.823 | 0.7012 | 1.650 | 1.560 | 1.440 |
| 60\% | 0.118 | 0.945 | 1.030 | 1.290 | 1.705 |
| 80\% | 0.156 | 0.664 | 0.594 | 0.865 | 1.160 |

TABLE II: Collision rates under five intersection configurations across different RV penetration rates of total vehicles 5911. This highlights the sensitivity of mixed-traffic safety outcomes to network loading and demonstrates how lower demand interacts with autonomous negotiation. Generally, reducing the total amount vehicles in the network provides lower collision rates for the network of MTC via MARL.

| Collision Rate(\%) |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
| RV Rate | $\mathbf{1 2 U}+\mathbf{2 S}$ | 10U+4S | 8U+6S | 6U+8S | 4U+10S |
| 20\% | 0.898 | 2.540 | 1.331 | 2.680 | 1.910 |
| 40\% | 0.6405 | 1.950 | 1.245 | 2.1112 | 1.390 |
| 60\% | 0.185 | 0.900 | 0.663 | 1.220 | 0.930 |
| 80\% | 0.154 | 1.330 | 0.870 | 1.120 | 0.900 |

TABLE III: Collision rates under five intersection configurations across different RV penetration rates under circumstances of converting left turns to straight, under a total of 7897 vehicles. The results illustrate how geometric and operational alterations interact with autonomous control across different mixed-intersection layouts. Generallyalthough it does not show effectiveness in the 4S+10u configuration, converting left turns to straight lines provides lower collision rates for the MTC network via MARL.

The details of the experimental results are presented as follows:

- a) Effect of Signalized-Unsignalized Configurations: Across the five configurations with different proportions of signalized and unsignalized intersections, a consistent downward trend in collision rates is observed as the number of RV-controlled unsignalized intersections increases. The 2 signalized + 12 unsignalized network achieves the lowest overall collision levels, while the minimum collision rate (0.595\%) occurs under the 4 signalized + 10 unsignalized configuration at an RV penetration of 80\%. These findings demonstrate that unsignalized intersections controlled by RVs offer substantially improved

- b) Effect of Reducing Network Traffic Demand: When the total inflow to the traffic network is reduced, the collision rates across the original five configurations generally decrease. However, this mitigation effect becomes less consistent at RV penetration levels of $60 \%$ and $80 \%$, where certain configurations show unexpected increases. Under reduced demand, the lowest collision rate is found in the 2 signalized + 12 unsignalized configuration at an RV rate of 60\% (0.118\%). In the 4 unsignalized + 10 signalized configuration, the greatest improvement occurs at an RV rate of 40\%, producing a 57.5\% reduction in collision rate. This demonstrates that reducing overall network inflow can alleviate collision risks, although its benefits vary across configurations and penetration levels, indicating that moderating overall traffic demand can reduce collision risks in MARL-controlled networks.
- c) Effect of Converting Left-Turn Movements to Straight Movements: After converting all left-turn movements in the network to straight-through movements, the collision rates of the original configurations generally decline. However, this modification results in an overall increase for the 4 signalized +10 unsignalized configuration, indicating limited effectiveness in this structure. The lowest collision rate under this modification (0.154\%) is achieved in the 2 signalized + 12 unsignalized configuration at an RV rate of 80\%. For the 4 unsignalized + 10 signalized configuration, the largest reduction occurs at an RV rate of $60 \%$, achieving a 62.3\% decrease. These findings indicate that converting left-turn movements to straight-through flows can reduce conflict points and improve safety in MARL-governed mixed traffic systems, but the magnitude of improvement might be dependent on the geographic distribution of signalized versus unsignalized intersections.

![](https://cdn.mathpix.com/cropped/d3463acf-ce05-4590-918f-c0ac5db432d4-5.jpg?height=606&width=1764&top_left_y=193&top_left_x=178)
Fig. 1: The collision rate under different configurations: Collision rates under different signal and unsignal intersection configurations. As the number of RV-controlled unsignal intersections increases, the overall collision rate exhibits a decreasing trend. This indicates that RV-based control strategies are more effective than traditional traffic signal control in enhancing safety performance within large-scale mixed traffic networks.

![](https://cdn.mathpix.com/cropped/d3463acf-ce05-4590-918f-c0ac5db432d4-5.jpg?height=604&width=1764&top_left_y=990&top_left_x=178)
Fig. 2: The collision rate under different vehicle numbers: Reducing the overall vehicle volume leads to a noticeable decrease in collision rates in large-scale mixed traffic control (MTC) networks managed by MARL. This reduction effect is more significant in configurations with fewer RV-controlled unsignal intersections.

![](https://cdn.mathpix.com/cropped/d3463acf-ce05-4590-918f-c0ac5db432d4-5.jpg?height=604&width=1764&top_left_y=1753&top_left_x=178)
Fig. 3: The collision rate under different turning movements: With all left-turn movements converted into straight-through movements, most configurations exhibit a noticeable decrease in collision rates, indicating improved safety performance. However, the $10 U+4 S$ configuration shows an opposite trend, where collision rates increase across multiple RV penetration levels, suggesting that the removal of left-turn phases may cause increased conflict interaction under this specific network topology.

## V. Conclusion and future work

This study shows that intersection control structure, traffic demand intensity, and turning-movement design each have a substantial impact on collision rates in MARL-controlled mixed traffic networks. Increasing the share of RV-controlled unsignalized intersections consistently reduces collision rates, underscoring the safety benefits of decentralized RV decisionmaking. Reducing network inflow further lowers collision rates in most configurations, though this effect becomes less stable at medium-high RV penetration levels, indicating a nonlinear interaction between traffic density and MARL policies. Eliminating left-turn movements generally improves safety but produces adverse effects in some configurations, suggesting that its effectiveness depends on network geometry and control structure.

In general, the results reveal that classical safety improvement strategies-expanding unsignalized RV control, modifying traffic demand, and reducing conflict points-remain effective under mixed autonomy driven by MARL. The study fills a key gap by providing network-level, collision-focused insights and offers theoretical guidance for designing safer and more robust MARL-based traffic control systems.

Due to time limitations, the present work does not examine a broader range of signalized-unsignalized configurations, and all intersections are modeled as standard layouts without roundabouts. Additionally, the network traffic demand follows a single dominant directional pattern. Future work will extend the experiment design to incorporate richer combinations of control structures, more diverse intersection geometries, and multiple traffic demand distributions to further enhance the generalizability of the conclusions.

Many future research directions exist. First, we aim to evaluate our method in more sophisticated and expansive scenarios that incorporate mobile data calibration to accurately represent real-world traffic patterns [36]-[39]. Second, we plan to enhance our framework by integrating additional general information, including traffic state forecasts and vehicle trajectory data, which may yield further improvements [40]-[47]. Third, we seek to strengthen the robustness of our approach by accounting for potential adversarial attacks. Finally, we would like to explore the integration of this work into the testing of autonomous driving technology [48]-[53].

## References

[1] N. H. T. S. Administration, "Traffic safety facts annual report," U.S. Department of Transportation, Washington, DC, USA, Tech. Rep., 2023. [Online]. Available: https://www.nhtsa.gov/crash-data-systems/ traffic-safety-facts
[2] U.S. Department of Transportation, "The economic and societal impact of motor vehicle crashes," U.S. Department of Transportation, Washington, DC, USA, Tech. Rep., 2022. [Online]. Available: https://www.transportation.gov/
[3] H. Rakha and M. Van Aerde, "Traffic flow and safety implications of mixed traffic with automated and human-driven vehicles," Transportation Research Record, 2019. [Online]. Available: https://journals.sagepub.com/home/trr
[4] S. E. Shladover, "Effects of automated and non-automated vehicle mix on traffic flow," Transportation Research Record, 2018. [Online]. Available: https://journals.sagepub.com/home/trr
[5] Z. He, S. Chiu, and W. Wang, "Safety evaluation of signalized intersections using conflict-based indicators," Accident Analysis \& Prevention, 2020. [Online]. Available: https://www.sciencedirect.com/ journal/accident-analysis-and-prevention
[6] P. A. Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner, and E. Wießner, "Microscopic traffic simulation using sumo," in 2018 21st international conference on intelligent transportation systems (ITSC). Ieee, 2018, pp. 2575-2582.
[7] Z. Islam, M. Abdel-Aty, A. Goswamy, A. Abdelraouf, and O. Zheng, "Effect of signal timing on vehicles' near misses at intersections," Scientific Reports, vol. 13, no. 9065, 2023.
[8] D. Patel, P. Hosseini, and M. Jalayer, "A framework for proactive safety evaluation of intersection using surrogate safety measures and noncompliance behavior," Accident Analysis \& Prevention, p. 107264, 2023.
[9] X. Wang, L. Ke, Z. Qiao, and X. Chai, "Large-scale traffic signal control using a novel multi-agent reinforcement learning," IEEE Transactions on Cybernetics, 2019.
[10] J. Pan, W. Li, W. Liu, I. Islam, K. Guo, Y. Yang, S. Zhang, X. Ji, and D. Wang, "Mixed crowd navigation: Perception, interaction, planning, and control," Annual Review of Control, Robotics, and Autonomous Systems, 2025.
[11] S. Liu, M. Fan, W. Li, J. Du, and S. Li, "Large-scale mixed-traffic and intersection control using multi-agent reinforcement learning," in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2025.
[12] I. Islam, W. Li, X. Wang, S. Li, and K. Heaslip, "Heterogeneous mixed traffic control and coordination," in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2025.
[13] M. Fan, S. Liu, S. Li, and W. Li, "Origin-destination pattern effects on large-scale mixed traffic control via multi-agent reinforcement learning," in IEEE International Conference on Intelligent Transportation Systems (ITSC), 2025.
[14] D. Wang, W. Li, L. Zhu, and J. Pan, "Learning to control and coordinate mixed traffic through robot vehicles at complex and unsignalized intersections," International Journal of Robotics Research, vol. 44, no. 5, pp. 805-825, 2024.
[15] D. Wang, W. Li, and J. Pan, "Large-scale mixed traffic control using dynamic vehicle routing and privacy-preserving crowdsourcing," IEEE Internet of Things Journal, vol. 11, no. 2, pp. 1981-1989, 2024.
[16] B. Poudel, W. Li, and S. Li, "Carl: Congestion-aware reinforcement learning for imitation-based perturbations in mixed traffic control," in International Conference on CYBER Technology in Automation, Control, and Intelligent Systems (CYBER), 2024, pp. 7-14.
[17] B. Poudel, W. Li, and K. Heaslip, "Endurl: Enhancing safety, stability, and efficiency of mixed traffic under real-world perturbations via reinforcement learning," in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2024, pp. 13671-13678.
[18] M. Villarreal, D. Wang, J. Pan, and W. Li, "Analyzing emissions and energy efficiency in mixed traffic control at unsignalized intersections," in IEEE Forum for Innovative Sustainable Transportation Systems (FISTS), 2024, pp. 1-7.
[19] M. Villarreal, B. Poudel, J. Pan, and W. Li, "Mixed traffic control and coordination from pixels," in IEEE International Conference on Robotics and Automation (ICRA), 2024, pp. 4488-4494.
[20] M. Villarreal, B. Poudel, and W. Li, "Can chatgpt enable its? the case of mixed traffic control via reinforcement learning," in IEEE International Conference on Intelligent Transportation Systems (ITSC), 2023, pp. 3749-3755.
[21] X. Zhang, D. Zhao, H. Peng, and D. J. LeBlanc, "Modeling the frequency of opposing left-turn conflicts at signalized intersections," Accident Analysis and Prevention, vol. 70, pp. 273-285, 2014.
[22] F. H. Administration, "Reduced left-turn conflict intersections: Technical summary," U.S. Department of Transportation, Tech. Rep., 2021.
[23] Q. Jiang, M. Qin, S. Shi, W. Sun, and B. Zheng, "Multiagent reinforcement learning for traffic signal control through universal communication method," in Proceedings of the Thirty-First International Joint Conference on Artificial Intelligence (IJCAI-22), L. De Raedt, Ed. International Joint Conferences on Artificial Intelligence Organization, 2022, pp. 3854-3860, main Track. [Online]. Available: https://doi.org/10.24963/ijcai.2022/535
[24] M. Kolat, B. Kővári, T. Bécsi, and S. Aradi, "Multi-agent reinforcement learning for traffic signal control: A cooperative

approach," Sustainability, vol. 15, no. 4, p. 3479, 2023. [Online]. Available: https://www.mdpi.com/2071-1050/15/4/3479
[25] M. Hessel, J. Modayil, H. Van Hasselt, T. Schaul, G. Ostrovski, W. Dabney, D. Horgan, B. Piot, M. Azar, and D. Silver, "Rainbow: Combining improvements in deep reinforcement learning," in Proceedings of the AAAI conference on artificial intelligence, vol. 32, no. 1, 2018.
[26] Z. Wang, T. Schaul, M. Hessel, H. v. Hasselt, M. Lanctot, and N. de Freitas, "Dueling network architectures for deep reinforcement learning," in Proceedings of the 33rd International Conference on Machine Learning (ICML'16), 2016, p. 1995-2003. [Online]. Available: https://arxiv.org/abs/1511.06581
[27] M.-G. Bellemare, W. Dabney, and R. Munos, "A distributional perspective on reinforcement learning," in Proceedings of the 34th International Conference on Machine Learning (ICML'17), 2017, p. 449-458. [Online]. Available: https://arxiv.org/abs/1707.06887
[28] M. Treib er, A. Hennecke, and D. Helbing, "Congested traffic states in empirical observations and microscopic simulations," Physical review E, vol. 62, no. 2, p. 1805, 2000.
[29] B. Peng, M. F. Keskin, B. Kulcsár, and H. Wymeersch, "Connected autonomous vehicles for improving mixed traffic efficiency in unsignalized intersections with deep reinforcement learning," Communications in Transportation Research, vol. 1, p. 100017, 2021.
[30] Y. Shi, Y. Liu, Y. Qi, and Q. Han, "A control method with reinforcement learning for urban un-signalized intersection in hybrid traffic environment," Sensors, vol. 22, no. 3, p. 779, 2022. [Online]. Available: https://www.mdpi.com/1424-8220/22/3/779
[31] C. Spatharis and K. Blekas, "Multiagent reinforcement learning for autonomous driving in traffic zones with unsignalized intersections," Journal of Intelligent Transportation Systems, vol. 28, no. 1, pp. 103-119, 2024. [Online]. Available: https://www.tandfonline.com/doi/ 10.1080/15472450.2022.2109416
[32] Z. Li, J. Zhao, and J. Wu, "Conflict evaluation at intersections under different turning control schemes," Transportation Research Part C, 2021. [Online]. Available: https://www.sciencedirect.com/journal/ transportation-research-part-c
[33] D. Li, F. Zhu, J. Wu, Y. D. Wong, and T. Chen, "Managing mixed traffic at signalized intersections: An adaptive signal control and cav coordination system based on deep reinforcement learning," Expert Systems with Applications, vol. 238, p. 121959, 2024.
[34] C. Liang, W. Wang, and K. Gkritza, "Left-turn phasing strategies and crash risk," Accident Analysis \& Prevention, 2017. [Online]. Available: https://www.sciencedirect.com/journal/accident-analysis-and-prevention
[35] Federal Highway Administration, "Intersection safety: Left-turn phasing strategies," U.S. Department of Transportation, Washington, DC, USA, Tech. Rep., 2020. [Online]. Available: https://highways.dot.gov/safety/ intersection/left-turn-phasing
[36] K. Guo, Z. Miao, W. Jing, W. Liu, W. Li, D. Hao, and J. Pan, "Lasil: Learner-aware supervised imitation learning for long-term microscopic traffic simulation," in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024, pp. 15386-15 395.
[37] Q. Chao, H. Bi, W. Li, T. Mao, Z. Wang, M. C. Lin, and Z. Deng, "A survey on visual traffic simulation: Models, evaluations, and applications in autonomous driving," Computer Graphics Forum, vol. 39, no. 1, pp. 287-308, 2020.
[38] W. Li, D. Wolinski, and M. C. Lin, "City-scale traffic animation using statistical learning and metamodel-based optimization," ACM Trans. Graph., vol. 36, no. 6, pp. 200:1-200:12, 2017.
[39] D. Wilkie, J. Sewall, W. Li, and M. C. Lin, "Virtualized traffic at metropolitan scales," Frontiers in Robotics and AI, vol. 2, p. 11, 2015.
[40] B. Poudel, X. Wang, W. Li, L. Zhu, and K. Heaslip, "Joint pedestrian and vehicle traffic optimization in urban environments using reinforcement learning," in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2025.
[41] C. Raskoti, I. Islam, X. Wang, and W. Li, "Miat: Maneuverintention-aware transformer for spatio-temporal trajectory prediction," in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2025.
[42] L. Lin, W. Li, and L. Zhu, "Data-driven graph filter based graph convolutional neural network approach for network-level multi-step traffic prediction," Sustainability, vol. 14, no. 24, p. 16701, 2022.
[43] L. Lin, W. Li, and S. Peeta, "Predicting station-level bike-sharing demands using graph convolutional neural network," in Transportation Research Board 98th Annual Meeting (TRB), 2019.
[44] B. Poudel and W. Li, "Black-box adversarial attacks on networkwide multi-step traffic state prediction models," in IEEE International Conference on Intelligent Transportation Systems (ITSC), 2021, pp. 3652-3658.
[45] L. Lin, W. Li, and S. Peeta, "Efficient data collection and accurate travel time estimation in a connected vehicle environment via real-time compressive sensing," Journal of Big Data Analytics in Transportation, vol. 1, no. 2, pp. 95-107, 2019.
[46] W. Li, M. Jiang, Y. Chen, and M. C. Lin, "Estimating urban traffic states using iterative refinement and wardrop equilibria," IET Intelligent Transport Systems, vol. 12, no. 8, pp. 875-883, 2018.
[47] W. Li, D. Nie, D. Wilkie, and M. C. Lin, "Citywide estimation of traffic dynamics via sparse GPS traces," IEEE Intelligent Transportation Systems Magazine, vol. 9, no. 3, pp. 100-113, 2017.
[48] M. Villarreal, B. Poudel, R. Wickman, Y. Shen, and W. Li, "Autojoin: Efficient adversarial training for robust maneuvering via denoising autoencoder and joint learning," in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2024, pp. 9374-9380.
[49] L. Lin, W. Li, H. Bi, and L. Qin, "Vehicle trajectory prediction using LSTMs with spatial-temporal attention mechanisms," IEEE Intelligent Transportation Systems Magazine, vol. 14, no. 2, pp. 197-208, 2022.
[50] B. Poudel, T. Watson, and W. Li, "Learning to control dc motor for micromobility in real time with reinforcement learning," in IEEE International Conference on Intelligent Transportation Systems (ITSC), 2022, pp. 1248-1254.
[51] Y. Shen, L. Zheng, M. Shu, W. Li, T. Goldstein, and M. C. Lin, "Gradient-free adversarial training against image corruption for learningbased steering," in Advances in Neural Information Processing Systems (NeurIPS), 2021, pp. 26 250-26 263.
[52] Y. Shen, W. Li, and M. C. Lin, "Inverse reinforcement learning with hybrid-weight trust-region optimization and curriculum learning for autonomous maneuvering," in IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2022, pp. 7421-7428.
[53] W. Li, D. Wolinski, and M. C. Lin, "ADAPS: Autonomous driving via principled simulations," in IEEE International Conference on Robotics and Automation (ICRA), 2019, pp. 7625-7631.
