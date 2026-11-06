# Balancing Efficiency and Fairness in Traffic Light Control through Deep Reinforcement Learning ${ }^{\star}$ 

Matteo Cederle*, Giacomo Scatto*, Gian Antonio Susto<br>University of Padova, Italy<br>(e-mail: matteo.cederle@phd.unipd.it, giacomo.scatto@studenti.unipd.it, gianantonio.susto@unipd.it).


#### Abstract

Urban traffic congestion presents a significant challenge for modern cities, which impacts mobility and sustainability. Traditional traffic light control systems often fail to adapt to dynamic conditions, leading to inefficiencies. This paper proposes a novel deep reinforcement learning agent for traffic light control that addresses this limitation by explicitly integrating fairness considerations for both vehicular and pedestrian traffic. Unlike prior work, our approach dynamically balances these flows based on real-time demand, moving beyond systems focused solely on vehicles. Experimental results demonstrate that our agent effectively reduces congestion while ensuring equitable service for both the categories of road users. This research contributes to a practical and adaptable solution for intelligent traffic management within the framework of smart cities, paving the way for more efficient and inclusive urban mobility.


Keywords: Artificial Intelligence, Fairness, Reinforcement Learning, Smart Cities, Traffic Light Control

## 1. INTRODUCTION

Urbanization is an ever-growing trend in modern cities. The development of large urban centers undoubtedly generates advantages from an economical and technological perspective. However, on the other hand, it also introduces critical challenges from a social, organizational and ecological point of view. Road traffic stands among those challenges as an issue that should not be overlooked; urban centers face daily gridlocks, impacting not only individual mobility, but also public and commercial transportation.

However, the dualistic perspective of the consequences brought by the technological advancement offers us also the instruments to address the traffic management problem: the application of technological innovations at a urban level gives raise to the concept of smart cities, defined as geographical areas in which high technologies such as ICT, logistics, energy production, and so on, cooperate to create benefits for citizens (Dameri et al. (2013)). Within this smart-city framework, traffic management plays a crucial role. To effectively reduce congestion, it is necessary to fully understand traffic patterns and have a wide comprehensions of its dynamics.

One of the key steps towards the improvement of traffic management focuses on the optimization of traffic light systems. Traditional traffic lights operate on fixed timers, often failing to account for real-time traffic conditions.

[^0]This results in inefficient green light durations, unnecessary stops, and extended queues. The inefficiencies of these static systems become more evident during peak hours or unexpected surges in traffic volume (Allsop (1972)). A first step towards the development of smart traffic control schemes is represented by actuated traffic lights, developed to overcome the limitation of fixed-time schemes. They exploit sensors, like inductive loops embedded in the pavement, to detect the presence of vehicles and adjust phases accordingly. Despite being more responsive than fixedtime systems, their decision-making capabilities remain local and still based on hand-crafted rules. As a result, they inevitably fail to coordinate traffic in a consistently effective way.

To address these issues, an important volume of research has been done in academic and industry communities to build adaptive traffic signal control systems. With the advancements in the field of reinforcement learning (RL), traffic control systems are starting to become smarter and more efficient, enabling real-time optimization of traffic flows and significantly reducing congestion (Alegre (2019); Li et al. (2016); Wei et al. (2018); Mousavi et al. (2017); Liang et al. (2019); Yazdani et al. (2023); Aslani et al. (2017)). These works vary under several key aspects. Firstly, in the state representation, including hand-crafted features such as lane density, queue length, traffic light configuration, or image-like features as position and velocity. Secondly, they may differ in the reward design, including waiting time, average delay, queue length and outflow rate. Finally, in terms of action space, the aforementioned works implement two main approaches: exploiting binary actions, i.e. maintain phase or switch to the next one, or
extending the action space by indicating the time duration the current phase, based on a pool of options.

Despite significant progress in recent years, only a limited number of studies (Yazdani et al. (2023); Zhu et al. (2022)) have examined the integration of vehicle and pedestrian flow within traffic-light control systems. This oversight underscores the need for the current investigation. The primary objective of our study is to introduce fairness into the system, by enabling the model to dynamically assess and prioritize the two aforementioned flows based on realtime demand. In this context, fairness refers to avoiding systematic over-prioritization of one category of road users at the expense of another. Recent developments in smart mobility have brought increasing attention to the role of fairness in intelligent transportation systems (Cederle et al. (2025); Salazar et al. (2024)). Within the domain of traffic-light control, fairness has been explored mainly in relation to vehicle flows (Li et al. (2020); Ye et al. (2022)), yet, to the best of our knowledge, only limited attention has been devoted to explicitly modeling fairness between pedestrian and vehicular flows. We therefore propose a system designed to balance both types of traffic, depending on the specific circumstances.

The main contributions brought by this study can be summarized as follows:

(1) We propose a novel RL agent for traffic light control, by combining state-of-the-art techniques, while requiring at the same time realistic observations, to ensure the real world applicability of our method.
(2) We explicitly consider the presence of pedestrians in the environment, by augmenting our algorithm with fairness considerations, to ensure equitable service for both the categories of road users.
(3) We implement our approach in simulation, and we show its effectiveness in learning policies capable of reducing congestion while promoting at the same time fairness of service to both vehicles and pedestrians.

The structure of this study is organized as follows: Section 2 provides an overview of essential concepts in deep reinforcement learning, while Section 3 elaborates on the main contributions of our research. In Section 4, we present the outcomes from various simulated experiments, which assess the effectiveness of our approach. Lastly, Section 5 concludes by summarizing our findings and suggesting potential avenues for future work.

## 2. BACKGROUND

Reinforcement learning is a branch of machine learning in which an agent iteratively learns to solve a task by interacting with its environment. The goal is to maximize the cumulative rewards obtained over time. A RL problem is formalized by the framework of the Markov Decision Process (MDP, Sutton (2018)), which defines the problem as a five-element tuple: $\langle\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma\rangle$. Here, $\mathcal{S}$ and $\mathcal{A}$ represent the state and action spaces, respectively. The agent interacts with the environment through a policy $\pi: \mathcal{S} \rightarrow$ $\mathcal{A}$, which selects actions that influence future states. The state transition function $\mathcal{P}$ models the system's dynamics: $\mathcal{P}\left(s, a, s^{\prime}\right)=P\left[S_{t+1}=s^{\prime} \mid S_{t}=s, A_{t}=a\right]$. Each transition is evaluated through a reward function $\mathcal{R}\left(s, a, s^{\prime}\right): \mathcal{S} \times$ $\mathcal{A} \times \mathcal{S} \rightarrow \mathbb{R}$, which provides information on the quality of the chosen action. Additionally, the discount factor $\gamma \in[0,1)$ controls the importance of future rewards, shaping the cumulative return $G_{t}=\sum_{k=0}^{\infty} \gamma^{k} r_{t+k+1}$. Solving a RL problem coincides with finding the optimal policy that maximizes the action-value function $Q_{\pi}(s, a)=$ $\mathbb{E}_{\pi}\left[G_{t} \mid S_{t}=s, A_{t}=a\right]$. In high-dimensional or complex environments, the action-value function is often parameterized by a neural network with parameters $\theta$, i.e. $Q \rightarrow Q_{\theta}$. To break the correlations between consecutive samples, a replay memory is used to store the transition tuples $\left(s, a, r, s^{\prime}\right)$ at each time step. Finally, the action-value network $Q_{\theta}$ is optimized through the loss in Equation (1), inspired by the temporal difference error of Q-learning (Sutton (2018)):

$$
\mathcal{L}(\theta)=\frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}}\left[\left(r_{i}+\gamma \max _{a^{\prime}} Q\left(s_{i}^{\prime}, a^{\prime} ; \bar{\theta}\right)-Q\left(s_{i}, a_{i} ; \theta\right)\right)^{2}\right] .
$$

Here, $\mathcal{B}$ is a batch of transitions sampled from the replay memory and $\bar{\theta}$ denotes the parameters of a target network, which are slowly updated to stabilize training. All these components originate the Deep Q-Networks (DQN) algorithm, introduced in Mnih et al. (2015). As a final remark, DQN is nowadays usually implemented considering the double network modification (DDQN), useful to reduce the overestimation bias problem (Van Hasselt et al. (2016)). We refer to the original paper for a detailed explanation of its implementation.

![](https://cdn.mathpix.com/cropped/05272b4c-ddc2-4b33-87d3-211fddb17378-2.jpg?height=796&width=796&top_left_y=1338&top_left_x=1099)
Fig. 1. Schematic representation of the four-way three-lane signalized intersection considered for this study.

## 3. PROPOSED APPROACH

The environment considered for this work consists of a signalized four-way three-lane intersection, as shown in Figure 1. As already discussed in Section 1, it is populated by both vehicles and pedestrians, and our objective is to reduce congestion while ensuring at the same time fairness of service for both categories of road users. In the remainder of this section, we will describe the building blocks of the MDP formalization designed for this work.

### 3.1 State and action spaces representation

Taking inspiration from Alegre (2019), and extending their intuitions to suit our specific objectives, we designed a state space composed by five components, which all together provide the RL agent with a comprehensive understanding of the current situation in the environment. The first two components are internal parameters to the intersection controller, i.e. the currently active traffic light phase $a \in \mathcal{A}$, where $\mathcal{A}$ is the finite discrete set containing the available phases, and the elapsed time since the last phase change $T \in \mathbb{R}^{+}$. Moreover, the state also includes two different vehicle-related information, i.e. the density $d \in \mathbb{R}_{[0,1]}^{4 \times 3}$ and the queue length $q \in \mathbb{R}_{[0,1]}^{4 \times 3}$, which are computed for each lane in the network. The former indicates the proportion of each lane's capacity currently occupied by vehicles, while the latter represents the normalized number of queued vehicles ${ }^{1}$ in each lane. Finally, the last state component takes into account the presence of pedestrians, and it is simply computed by counting the number of pedestrians $n \in \mathbb{N}$ currently waiting to cross the intersection.

We remark that all the described state components can be collected without the need for advanced sensors. Thanks to modern technologies, they can be readily available in most real-world scenarios through the use of advanced camera systems, without requiring invasive sensors, as cameras provide a non-intrusive and cost-effective solution for continuous monitoring of the traffic network.

Regarding the action space, we decided to extend the usual approach considered in the literature, i.e. maintaining the current phase or switching to the next one, in order to provide the RL agent with more flexibility. Specifically, we allow the agent to choose at each decision time the specific phase $a \in \mathcal{A}$ to activate, thus allowing the model to adapt to a wide variety of different scenarios.

### 3.2 Reward function design

To balance the needs of both vehicular and pedestrian traffic, we have designed a composite reward function, that accounts for the waiting time of both categories, as well as the stability of the traffic light phases:

$$
R=(1-\beta) \cdot R_{v e h}+\beta \cdot R_{p e d}+R_{s t a b}
$$

Here, $R_{\text {veh }}=-\left(\sum_{v \in \mathcal{V}} t_{v}\right) /|\mathcal{V}|$ assigns a penalty based on the cumulative waiting time of vehicles. This penalty is normalized by the total number of vehicles currently in the environment $(\mathcal{V})$, with $t_{v}$ indicating the travel time for vehicle $v$. Analogously, $R_{\text {ped }}=-\left(\sum_{n \in \mathcal{N}} t_{n}\right) /|\mathcal{N}|$ applies a similar penalty for pedestrians. In this context, $\mathcal{N}$ denotes the set of pedestrians currently in the environment, and $t_{n}$ the waiting time of pedestrian $n$.

In this work, fairness is defined as the balanced allocation of service quality between different categories of road users, namely vehicles and pedestrians. Rather than exclusively optimizing vehicular throughput, the proposed reward formulation explicitly accounts for the waiting times experi-

[^1]enced by both groups. The parameter $\beta$ therefore acts as a fairness trade-off coefficient: it regulates the relative importance assigned to pedestrian and vehicular delays. Values of $\beta$ close to 0 prioritize vehicular efficiency, whereas values close to 1 prioritize pedestrian service. Intermediate values encourage more balanced solutions, preventing one category of users from being systematically disadvantaged.

From a multi-objective optimization perspective, $\beta$ can be interpreted as a scalarization parameter controlling the operating point along the Pareto frontier between vehicle and pedestrian waiting times.

Finally, the term $R_{\text {stab }}$ is needed to stabilize the traffic light phases, by introducing a penalty to discourage excessively frequent phase changes, promoting smoother and more stable traffic signal transitions:

$$
R_{\text {stab }}= \begin{cases}-k & \text { if } \mathcal{A} \subseteq \mathcal{A}_{\tau} \\ 0 & \text { otherwise }\end{cases}
$$

Here, $\mathcal{A}_{\tau}$ denotes the set containing the last $\tau$ actions performed by the RL agent, and $k$ is the assigned penalty.

As a final remark, we note that while implementing such a reward function demands additional data beyond typical state space features-posing challenges in real-world applications-it remains feasible within simulated environments. Here, we can readily access all necessary parameters to compute the reward. Consequently, during simulation-based training, this detailed information aids in optimizing algorithm performance without concern for its computation post-deployment in real-world settings, where such information is no longer required.

Table 1. Vehicles and pedestrians' flow rates
| Light flow N/S | 750 veh/hour |
| :--- | :--- |
| Light flow E/W | 400 veh/hour |
| Moderate flow N/S | 850 veh/hour |
| Moderate flow E/W | 500 veh/hour |
| Heavy flow N/S | 1000 veh/hour |
| Heavy flow E/W | 600 veh/hour |
| Pedestrian flow N/S | 500 ped/hour |
| Pedestrian flow E/W | 300 ped/hour |


## 4. EXPERIMENTS

To effectively train and evaluate our DDQN agent, choosing an appropriate simulation environment is crucial. For this project, we selected the FLOW platform (Wu et al. (2021)), specifically tailored for reinforcement learning experiments in traffic lights control settings. FLOW integrates seamlessly with SUMO (Simulation of Urban MObility, Lopez et al. (2018)), a widely-used microscopic traffic simulator available under an open-source license. In our configuration, FLOW acts as the intermediary between SUMO and the RL framework by conforming to the standard Gymnasium APIs (Towers et al. (2023)), which are extensively adopted within the reinforcement learning community.

As previously introduced in Section 3, our experiments were conducted on a large-scale four-way three-lane intersection scenario. The simulation operates with an internal time step of 1 second, while the RL agent's control step is fixed at 10 seconds. To fully leverage the strengths of

![](https://cdn.mathpix.com/cropped/05272b4c-ddc2-4b33-87d3-211fddb17378-4.jpg?height=592&width=1796&top_left_y=249&top_left_x=139)
Fig. 2. Comparison across different levels of traffic of vehicles (a) and pedestrians' (b) waiting times.

the reinforcement learning paradigm, we trained our algorithm under various traffic conditions, mimicking realistic environments. Additionally, we assumed that the northsouth route (N/S) experienced consistently higher traffic volumes than the east-west route (E/W), reflecting a common real-world situation where the main road intersects with a side road.

In terms of traffic light phases, we utilized the Barnes Dance scheme (Chen et al. (2014)), enabling the agent to select from three primary phases: two dedicated to vehicles and one for pedestrians. Each main phase is followed by a yellow transition phase, which is not managed by the RL agent, as usually done in literature. A summary of the flow rates and simulation hyperparameters employed in this study are reported in Table 1 and 2, respectively ${ }^{2}$.

Table 2. Simulation hyperparameters
| Action space dimension $\|\mathcal{A}\|$ | 3 |
| :--- | :--- |
| Training steps | $2 e 6$ |
| Flow rate change frequency (steps) | $2 e 3$ |
| $R_{\text {stab }}$ hyperparameters $(k, \tau)$ | $(20,3)$ |


### 4.1 Baseline definition

To evaluate our method's efficacy, we have compared it against a baseline consisting of a fixed-time traffic light. The cycle length for our baseline was determined using Webster's formula (Webster (1958)), a well-established approach for calculating the optimal fixed-time cycle length of an intersection controller based on observed traffic volume. Utilizing the vehicle flow data from Table 1, we report the corresponding cycle lengths in Table 3 below.

We selected a fixed-time traffic light controller as baseline because it represents a widely adopted solution in realworld urban deployments and provides an interpretable benchmark for evaluating adaptive traffic management strategies. While fairness-aware reinforcement learning approaches for traffic signal control have recently emerged in the literature, most existing methods focus exclusively on vehicular traffic and do not explicitly incorporate pedestrian flows. Extending and adapting these approaches to

[^2]the mixed pedestrian-vehicle setting considered in this work would require substantial modifications to their state representations and reward formulations, and is therefore left as future work.

Table 3. Optimal fixed-time traffic light phases as a function of the flow rate.
| N/S | E/W | Pedestr. | Light [s] | Moderate [s] | Heavy [s] |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Green | Red | Red | 35 | 40 | 45 |
| Yellow | Red | Red | 5 | 5 | 5 |
| Red | Green | Red | 20 | 25 | 30 |
| Red | Yellow | Red | 5 | 5 | 5 |
| Red | Red | Green | 15 | 15 | 15 |
| Red | Red | Yellow | 5 | 5 | 5 |


![](https://cdn.mathpix.com/cropped/05272b4c-ddc2-4b33-87d3-211fddb17378-4.jpg?height=630&width=854&top_left_y=1512&top_left_x=1069)
Fig. 3. Pareto frontier for the considered multi-objective RL problem. The average pedestrian and vehicle waiting times are represented on the x and y axes, respectively. Each point on the front corresponds to a different value of $\beta$.

### 4.2 Simulation results

We assess the performance of our algorithm in comparison to the baseline introduced above by conducting an evaluation phase lasting 20000 time steps (approximately 5.5 hours of simulation time). During this phase, the incoming

![](https://cdn.mathpix.com/cropped/05272b4c-ddc2-4b33-87d3-211fddb17378-5.jpg?height=594&width=1797&top_left_y=250&top_left_x=137)
Fig. 4. Comparison across different values of $\beta$ of vehicles (a) and pedestrians' (b) waiting times.

vehicle flow rate is periodically varied according to the three configurations presented in Table 1. As shown in Figure 2, our method consistently reduces the individual waiting times for both vehicles and pedestrians across all traffic configurations, outperforming the optimal fixedtime traffic light baseline. Importantly, the advantage of our approach extends beyond the observed reduction in waiting times: indeed it leverages a single reinforcement learning agent that autonomously adapts to varying traffic conditions, without requiring manual adjustments. In contrast, the baseline requires explicit reconfiguration of the traffic light cycle length each time the traffic flow varies, an impractical requirement in real-world deployments.

Moving further, we now present the discussion related to a crucial contribution of our work, i.e. ensuring fairness in the prioritization of vehicles and pedestrians. While for the previous experiments we fixed the fairness temperature $\beta=0.5$, for the following analysis we have trained three different reinforcement learning agents, varying the value of $\beta$ across the set $\mathrm{B}=\{0.4,0.5,0.6\}$, and testing their performances in the same evaluation setup described before. As we can see from Figure 3, all the three agents achieve Pareto optimal performances, considering as minimizing objectives the average individual waiting times of vehicles and pedestrians. As expected, higher values of $\beta$ tend to prioritize more pedestrians, and the opposite happens if $\beta$ decreases. Furthermore, to offer deeper insights into the robustness of the obtained Pareto efficient solutions, we reported in Figure 4 the distributions of both the vehicles and pedestrians' waiting times for the three obtained solutions. As expected, they have opposite trends as $\beta$ increases, consistently with the above discussion. We remark that we could easily extend our analysis by considering a larger set of Pareto-efficient solutions, but we decided instead to focus on a reduced, representative subset since, in practical scenarios, decision-making benefits more from a few high-quality options- around key trade-off regions-than from the full front.

In conclusion, these results confirm the effectiveness and adaptability of using different models tailored to various scenarios: situations that demand greater consideration and attention for vulnerable road users can benefit from models with higher beta values; conversely, scenarios where road traffic reaches critical and challenging levels can leverage models with lower beta values to reduce traffic congestion. Most importantly, these models can be selected online by the service provider, depending on the situation.

## 5. CONCLUSIONS AND FUTURE DIRECTIONS

In this work, we proposed a reinforcement learning-based traffic light control agent that incorporates fairness-aware considerations between vehicles and pedestrians into its decision-making process. Unlike traditional approaches that focus solely on traffic efficiency, our method explicitly accounts for the needs of different categories of road users, aiming to avoid the systematic over-prioritization of one group over the other. By integrating both vehicular and pedestrian waiting times into the reward formulation, the proposed approach promotes a more balanced allocation of green time, while dynamically adapting to varying traffic conditions.

We validated our approach through extensive simulations, demonstrating its ability to outperform standard fixedtime traffic light controllers across different traffic configurations, while promoting more equitable service trade-offs between vehicles and pedestrians. Importantly, our agent achieves this using realistic observations, supporting the potential applicability of the proposed framework in realworld urban environments.

We believe that this study represents a step forward toward fairness-aware urban mobility management. In future work, we plan to evaluate the proposed method on real-world traffic data and extend the framework by integrating environmental sustainability objectives, such as the reduction of $\mathrm{CO}_{2}$ emissions, while continuing to balance the service needs of both vehicles and pedestrians.

## REFERENCES

Alegre, L. (2019). Sumo-rl. GitHub, github. com/LucasAlegre/sumo-rl.
Allsop, R.E. (1972). Delay at a fixed time traffic signal-i: Theoretical analysis. Transportation Science, 6(3), 260-285.
Aslani, M., Mesgari, M.S., and Wiering, M. (2017). Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disrup-
tion events. Transportation Research Part C: Emerging Technologies, 85, 732-752.
Cederle, M., Piron, L.V., Ceccon, M., Chiariotti, F., Fabris, A., Fabris, M., and Susto, G.A. (2025). A fairnessoriented reinforcement learning approach for the operation and control of shared micromobility services. In 2025 American Control Conference (ACC), 565-570. IEEE.
Chen, L., Chen, C., and Ewing, R. (2014). The relative effectiveness of signal related pedestrian countermeasures at urban intersections-lessons from a new york city case study. Transport policy, 32, 69-78.
Dameri, R.P. et al. (2013). Searching for smart city definition: a comprehensive proposal. International Journal of computers \& technology, 11(5), 2544-2551.
Li, C., Ma, X., Xia, L., Zhao, Q., and Yang, J. (2020). Fairness control of traffic light via deep reinforcement learning. In 2020 IEEE 16th International Conference on Automation Science and Engineering (CASE), 652-658. IEEE.
Li, L., Lv, Y., and Wang, F.Y. (2016). Traffic signal timing via deep reinforcement learning. IEEE/CAA Journal of Automatica Sinica, 3(3), 247-254.
Liang, X., Du, X., Wang, G., and Han, Z. (2019). A deep reinforcement learning network for traffic light cycle control. IEEE Transactions on Vehicular Technology, 68(2), 1243-1253.
Lopez, P.A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y.P., Hilbrich, R., Lücken, L., Rummel, J., Wagner, P., and Wießner, E. (2018). Microscopic traffic simulation using sumo. In The 21st IEEE International Conference on Intelligent Transportation Systems.
Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A.A., Veness, J., Bellemare, M.G., Graves, A., Riedmiller, M., Fidjeland, A.K., Ostrovski, G., et al. (2015). Human-level control through deep reinforcement learning. nature, 518(7540), 529-533.
Mousavi, S.S., Schukat, M., and Howley, E. (2017). Traffic light control using deep policy-gradient and valuefunction-based reinforcement learning. IET Intelligent Transport Systems, 11(7), 417-423.
Salazar, M., Giraldo, S.B., Paparella, F., and Pedroso, L. (2024). On accessibility fairness in intermodal autonomous mobility-on-demand systems. IFAC-PapersOnLine, 58(10), 327-333.
Sutton, R.S. (2018). Reinforcement learning: An introduction. A Bradford Book.
Towers, M., Terry, J.K., Kwiatkowski, A., Balis, J.U., Cola, G.d., Deleu, T., Goulão, M., Kallinteris, A., KG, A., Krimmel, M., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J.J., Shen, A.T.J., and Younis, O.G. (2023). Gymnasium. URL https://zenodo.org/record/8127025.
Van Hasselt, H., Guez, A., and Silver, D. (2016). Deep reinforcement learning with double q-learning. In Proceedings of the AAAI conference on artificial intelligence, volume 30.
Webster, F.V. (1958). Traffic signal settings. Technical report.
Wei, H., Zheng, G., Yao, H., and Li, Z. (2018). Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery \& data mining, 2496-2505.
Wu, C., Kreidieh, A.R., Parvate, K., Vinitsky, E., and Bayen, A.M. (2021). Flow: A modular learning framework for mixed autonomy traffic. IEEE Transactions on Robotics, 38(2), 1270-1286.
Yazdani, M., Sarvi, M., Bagloee, S.A., Nassir, N., Price, J., and Parineh, H. (2023). Intelligent vehicle pedestrian light (ivpl): A deep reinforcement learning approach for traffic signal control. Transportation research part C: emerging technologies, 149, 103991.
Ye, Y., Ding, J., Wang, T., Zhou, J., Wei, X., and Chen, M. (2022). Fairlight: Fairness-aware autonomous traffic signal control with hierarchical action space. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 42(8), 2434-2446.
Zhu, R., Wu, S., Li, L., Lv, P., and Xu, M. (2022). Context-aware multiagent broad reinforcement learning for mixed pedestrian-vehicle adaptive traffic light control. IEEE Internet of Things Journal, 9(20), 19694-19705.


[^0]:    ${ }^{\star}$ This work was partially carried out within the Italian National Center for Sustainable Mobility (MOST) and received funding from NextGenerationEU (Italian NRRP - CN00000023 - D.D. 1033 17/06/2022 - CUP C93C22002750006).

    * M. Cederle and G. Scatto have equally contributed to this work.

[^1]:    ${ }^{1}$ A vehicle is said to be in queue if it's velocity $v$ falls below a specified threshold $\bar{v}$.

[^2]:    ${ }^{2}$ Regarding the DDQN hyperparameters, we employed standard values from the literature, which are not reported here for brevity.

