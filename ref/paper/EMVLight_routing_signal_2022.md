# EMVLight: a Multi-agent Reinforcement Learning Framework for an Emergency Vehicle Decentralized Routing and Traffic Signal Control System 

Haoran Su ${ }^{\mathrm{a}, 1}$, Yaofeng D. Zhong ${ }^{\mathrm{b}, 1}$, Joseph Y.J. Chow ${ }^{\mathrm{a}}$, Biswadip Dey ${ }^{\mathrm{b}}$, Li Jin ${ }^{\mathrm{c}, *}$<br>${ }^{a}$ Tandon School of Engineering, New York University, USA<br>${ }^{b}$ Siemens Corporation, Technology, USA<br>${ }^{c}$ UM Joint Institute and Department of Automation, Shanghai Jiao Tong University, China


#### Abstract

Emergency vehicles (EMVs) play a crucial role in responding to time-critical calls such as medical emergencies and fire outbreaks in urban areas. Existing methods for EMV dispatch typically optimize routes based on historical traffic-flow data and design traffic signal pre-emption accordingly; however, we still lack a systematic methodology to address the coupling between EMV routing and traffic signal control. In this paper, we propose EMVLight, a decentralized reinforcement learning (RL) framework for joint dynamic EMV routing and traffic signal pre-emption. We adopt the multi-agent advantage actor-critic method with policy sharing and spatial discounted factor. This framework addresses the coupling between EMV navigation and traffic signal control via an innovative design of multi-class RL agents and a novel pressure-based reward function. The proposed methodology enables EMVLight to learn network-level cooperative traffic signal phasing strategies that not only reduce EMV travel time but also shortens the travel time of non-EMVs. Simulation-based experiments indicate that EMVLight enables up to a 42.6\% reduction in EMV travel time as well as an 23.5\% shorter average travel time compared with existing approaches.


Keywords: Emergency Vehicle Management, Traffic Signal Control, Deep Reinforcement Learning, Multi-agent System

[^0]
## 1. Introduction

Emergency vehicles (EMVs) include ambulances, fire trucks, and police cars, which respond to critical events such as medical emergencies, fire disasters, and public security crisis. Emergency response time is the key indicator of a city's incidents management ability and resiliency. Reducing response time saves lives and prevents property losses. For instance, Berdowski et al. [1] indicates that the survivor rate from a sudden cardiac arrest without treatment drops 7\% - 10\% for every minute elapsed, and there is barely any chance to survive after 8 minutes. EMV travel time, the time interval for an EMV to travel from a rescue station to an incident site, accounts for a major portion of the emergency response time. However, overpopulation and urbanization have exacerbated road congestion, making it more challenging to reduce the average EMV travel time. Records [2] have shown that even with a decline in average emergency response time, the average EMV travel time increased from 7.2 minutes in 2015 to 10.1 minutes in 2021 in New York City, an approximately $40 \%$ increase over six years even accounting for post-Covid traffic conditions. Therefore, there is a severe urgency and significant benefit for shortening the average EMV travel time on increasingly crowded roads.

Existing work has studied strategies to reduce the travel time of EMVs by route optimization and traffic signal pre-emption [3, 4]. Route optimization refers to the search for a time-based shortest path. The traffic network (e.g., city road map) is modeled as a graph with intersections as nodes and road segments between intersections as edges. Based on the time a vehicle needs to travel through each edge (road segment), route optimization calculates an optimal route with the minimal EMV travel time [4]. In addition, as the EMV needs to be as fast as possible, the law in most places requires non-EMVs to yield to emergency vehicles sounding sirens, regardless of the traffic signals at intersections [5]. Even though this practice gives the right-of-way to EMVs, it poses safety risks for vehicles and pedestrians at intersections [6]. To address this safety concern, existing methods [4, 7-9] have also studied traffic signal pre-emption which refers to the process of deliberately altering the signal phases at each intersection to prioritize EMV passage.

However, a major challenge for adaptive EMV operation is the coupling between EMV route optimization and traffic light pre-emption [4]. As the traffic condition constantly changes, static route optimization can potentially become suboptimal as an EMV travels through the network; i.e. the traffic is highly timedependent and exhibits transient properties during a dispatch [10]. Moreover, traf-
fic signal pre-emption has a significant impact on the traffic flow, which would change the fastest route as well. Thus, the optimal route should be updated with real-time traffic flow information, i.e., the route optimization should be solved in a dynamic (time-dependent) way. As an optimal route can change as an EMV travels through the traffic network, the traffic signal pre-emption would need to adapt accordingly. In other words, the subproblems of dynamic route optimization and traffic signal pre-emption are coupled and should be solved ideally simultaneously in real-time. Existing approaches have limited consideration to this coupling.

In addition, most of the existing models on emergency vehicle service have a single objective of reducing the EMV travel time [11-14]. As a result, their traffic signal control strategies have an undesirable effect of increasing the travel time of non-EMVs. Non-EMVs on the path of approaching EMVs would pull over or stop, and they usually do not receive clear guidance from traffic signals on resuming their trips [15], causing unnecessary delay. Non-EMVs elsewhere are also likely indirectly and negatively impacted if adjacent intersections lack coordination to address the incurred delay [4]. Therefore, traffic signal control strategies accommodating both EMVs and non-EMVs need to be recommended.

In this paper, we aim to perform route optimization and traffic signal preemption to not only reduce EMV travel time but also to reduce the average travel time of non-EMVs. In particular, we address the following two key challenges:

1. How to dynamically route an EMV to a destination under time-dependent traffic conditions in a computationally efficient way? As the congestion level of each road segment changes over time, the routing algorithm should be able to update the remaining route as the EMV passes each intersection. Running the shortest-path algorithm each time the EMV passes through an intersection is not efficient. A computationally efficient decentralized routing algorithm is desired.
2. How to coordinate traffic signals to not only reduce EMV travel time but reduce the average travel time of non-EMVs as well? To reduce EMV travel time, only the traffic signals along the route of the EMV need to be altered. However, to further reduce average non-EMV travel time, traffic signals in the whole traffic network need to cooperate.

Reinforcement learning (RL), which gained significant traction in assorted domains of traffic signal control recently, has been extensively studied and proven effective for learning stochastic traffic conditions and dealing with randomness. Thus, to tackle the above challenges, we propose EMVLight, a decentralized
multi-agent reinforcement learning framework with a dynamic routing algorithm to control traffic signal phases for efficient EMV passage. Our experimental results demonstrate that EMVLight outperforms traditional traffic engineering methods and existing RL methods under two metrics - EMV travel time and the average travel time of all vehicles - on different traffic configurations. We extend the preliminary work [16] by taking into account extra capacity of each road segments and the possibility of forming "emergency lanes" for full speed EMV passage. In addition, we demonstrate EMVLight's performance on synthetic and real-world maps with extra capacities. We also present the difference in EMV routing between EMVLight and benchmark methods with an emphasize on the number of successfully formed emergency lanes.

Our contributions are threefold. First, we capture the emergency capacity in road segments for emergencies and incidents. We also propose a mathematical model to decide whether an emergency lane can be formed for full speed EMV passage based on emergency capacity and number of vehicles of a road segment. Second, we incorporate a decentralized path-finding scheme for EMVs based on real time traffic information. Third, we propose to solve EMV routing and traffic signal control problems simultaneously in a multi-agent reinforcement learning framework. In particular, we set up different types of reinforcement learning agents based on the location of the EMV and design different rewards for each type. This leads to up to a 42.6\% reduction in EMV travel time as well as an 23.5\% shorter average travel time of all trips completed in the network compared with existing benchmark methods.

The rest of the paper is organized as follows. Section 2 reviews relevant literature. Section 3 introduces our definition of pressure and emergency capacity. Section 4 presents our EMVLight methodology, i.e., dynamic routing and reinforcement learning. Benchmark methods and experimental setup are presented in Section 5. Section 6 discussed and compared the performance of EMVLight and benchmark methods in terms of EMV travel time, average travel time of all vehicles as well as EMV route choices. We conclude in Section 7 and share inspirations on future directions.

## 2. Literature Review

Conventional routing optimization and traffic signal pre-emption for EMVs.
Although, routing and pre-emption are coupled in reality, existing methods usually solve them separately. Many of the existing approached leverage Dijkstra's shortest path algorithm to get the optimal route [17-42]. An A* algorithm
for ambulance routing was proposed by Nordin et al. [43]. However, this line of work assumed that the routes and traffic conditions are fixed and static and fails to address the dynamic nature of real-world traffic flows. Another line of work considered the change of traffic flows over time. Ziliaskopoulos and Mahmassani [44] proposed a shortest-path algorithm for time-dependent traffic networks, but the travel time associated with each edge at each time step is assumed to be known prior. Musolino et al. [45] proposed different routing strategies for different times in a day (e.g., peak/non-peak hours) based on traffic history data at those times. However, in the problem of our consideration, routing and pre-emption strategies can significantly affect the travel time associated with each edge during the EMV passage, and the existing methods cannot deal with this kind of real-time changes. Haghani et al. [12] formulated the dynamic shortest path problem as a mixed integer programming problem. Koh et al. [46] have used RL for real-time vehicle navigation and routing. Related lines of work [47-63] tackled the optimal adaptive routing problem in a variety of stochastic and time-dependent settings. However, none of these studies have considered the traffic signal pre-emption coupling, nor did they took the context of EMV passage into account solving shortest path problems.

Once an optimal route for the EMV has been determined, traffic signal preemption is deployed to further reduce the EMV travel time. A common preemption strategy is to extend the green phases of green lights to let the EMV pass each intersection along a fixed optimal route [17, 64]. Pre-emption strategies for multiple EMV requests were introduced by [65]. Wu et al. [66] approached the emergency vehicle lane clearing from an microscopic motion planning perspective and Hosseinzadeh et al. [67] investigated an EMV-centered traffic control scheme through multiple intersections to alleviate traffic congestion. These work scrutinized strategies on pre-emption, but they had not considered EMV's dynamic routing which leads to the optimal path.

Please refer to Lu and Wang [3] and Humagain et al. [4] for a thorough survey of conventional routing optimization and traffic signal pre-emption methods. We would also like to point out that the conventional methods prioritize EMV passage and have significant disturbances on the traffic flow which increases the average non-EMV travel time.

RL-based traffic signal control. Deep learning based techniques have improved the multi-domain study in recent years [68-76]. Traffic signal pre-emption only alters the traffic phases at the intersections where an EMV travels through. However, to reduce congestion, traffic phases at nearby intersections also need to be changed cooperatively. The coordination of traffic signals to mitigate traf-
fic congestion is referred to as traffic signal control which has been addressed by leveraging deep RL in a growing body of work. Abdulhai et al. [77] is among the first to explore Q-learning, which is a model-free reinforcement learning method to learn the optimal action in a particular state, for adaptive traffic signal control. The idea was outlined for an isolated traffic signal controller as well as a network of traffic signal controllers. However, the size of the state representation grows exponentially as more traffic signals are considered and the learning process becomes extremely expensive. Only the isolated scenario was numerically shown to have an advantage over traditional methods. To address this curse of dimensionality, Prashanth and Bhatnagar [78] introduced feature-based state representations, which grows linearly in the number of lanes considered. The improved state representation reduces computational complexity and improves performance. El-Tantawy et al. [79] avoided the curse of dimensionality by introducing game-theoretic approaches into Q-learning where each agent converges to the best response policy to all neighbors' policies.

The increasing compute power in recent years enables the training of deep neural networks, in particular, the deep Q-learning RL method. Van der Pol et al. Van der Pol and Oliehoek [80] are the first to incorporate deep Q network (DQN) into traffic jam assessment and extend it to coordinated adjacent intersections. Based on that inspiration, a line of work proposes to leverage the Q-learning framework for traffic signal control. CoLight [81] facilitated communication and cooperation between nearby traffic signals by graph attentional networks. FRAP [82] improved RL-based methods by adding a phase competition model. PressLight [83] incorporated the method of max pressure, which aggressively selects the traffic signal phase with maximum pressure to smooth congestion[84-[88], into the reward design and shows improvement over traditional reward design. Chen et al. [89] combined the idea from FRAP [82] and PressLight [83] to achieve city-level traffic signal control. Zang et al. [90] leveraged meta-learning algorithms to speed up Q-learning for traffic signal control. This line of Q-learning methods assumed the traffic signal control agents to be homogeneous and the neural network parameters are shared among all the agents, which enables the methods to scale up. However, this assumption makes it hard to adapt these methods to non-regular traffic grids where different intersections might have different numbers of incoming and outgoing links.

The actor-critic method is another category of reinforcement learning methods which does not suffer from the curse of dimensionality challenge in multi-agent settings. Aslani et al. [91] studied actor-critic methods for adaptive traffic signal control under different traffic disruption scenarios and show that actor-critic con-
trollers outperforms Q-learning-based controllers. Xu et al. [92] proposed a hierarchical actor-critic method to encourage cooperation between intersections. Chu et al. [93] leveraged a multi-agent independent advantage actor-critic algorithm for adaptive traffic signal control. Ma and Wu [94] introduced a manager-worker hierarchy and split the entire traffic networks into unique regions, so that it can manage traffic conditions locally based on the actor-critic framework. Existing RL-based traffic control methods focus on reducing the congestion in the traffic network and are not designed specifically for EMV pre-emption. In contrast, our RL framework is built upon state-of-the-art ideas such as max pressure and is designed to reduce both the EMV travel time and the overall congestion. The centralized training with decentralized execution framework empowers the scheme to be compatible with stochastic traffic settings and realize negligible communication and synchronization cost among vehicles. Under the actor-critic framework, Mo et al. [95] investigated the traffic signal control strategy based on connected vehicle communications. We recommend [96, 97] for a comprehensive and systematic review on RL-based traffic signal control methods. Although RL methods have been extensively studied on the particular problem of traffic signal control and proven beneficial and effective, no existing study has considered EMV passages as well as their negative impacts on non-EMVs traffic flow.

Intra-link EMV traversal strategies. Recent advances of vehicle-to-vehicle communication technology [98] have drawn attention to designing optimal link level traversal strategies for EMVs in congested roads. Agarwal and Paruchuri [99] proposed Fixed Lane Strategy (FLS) and Best Lane Strategy (BLS) for EMVs to travel through a congested urban roadway. Based on the findings of [99], Ismath et al. [100] studied the performance of both strategies from a communication perspective and conclude that FLS outperforms BLS when speed variance is small. Hannoun et al. [101, 102] designed and improved a semi-automated warning system to instruct downstream traffic to yield using mixed integer linear programming. The proposed strategy adapts to varying market penetration rate of connected vehicles and is validated to be computationally efficient for the real-time deployment. Su et al. [103] suggested the dynamic queue-jump lane (DQJL) strategy using multi-agent reinforcement learning.

## 3. Preliminaries

In this section, we introduce relevant preliminary terms and definitions which facilitate the problem formulation.
3.1. Traffic map, movement and signal phase

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-08.jpg?height=801&width=830&top_left_y=536&top_left_x=633)
Figure 1: Traffic movements of a four-way two-lane bidirectional intersection.

A traffic map can be represented by a graph $G(\mathcal{V}, \mathcal{E})$, with intersections as nodes and road segments between intersections as edges. We refer to a one-directional road segment between two intersections as a link. A link has a fixed number of lanes, denoted as $h(l)$ for lane $l$. Vehicles are allowed to switch lane between two intersections. Fig. 1 shows 8 links and each link has 2 lanes.

A traffic movement $(l, m)$ is defined as the traffic traveling across an intersection from an incoming lane $l$ to an outgoing lane $m$. The intersection shown in Fig. 1 has 24 permissible traffic movements. As an example, vehicles on lane 1 are turning left, and vehicles on lane 2 may go straight or turn right. After turning into the link, vehicles will enter either lane. Thus, the incoming South link has the potential traffic movements of $\{(1,7),(1,8),(2,5),(2,6),(2,3),(2,4)\}$. The set of all permissible traffic movements of an intersection is denoted as $\mathcal{M}$.

A traffic signal phase is defined as the set of permissible traffic movements. As shown in Fig. 2, an intersection with 4 links has 8 phases.

### 3.2. Pressure

The pressure of an incoming lane $l$ measures the unevenness of vehicle density between lane $l$ and corresponding out going lanes in permissible traffic move-

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-09.jpg?height=715&width=1176&top_left_y=471&top_left_x=452)
Figure 2: Top: 8 signal phases; Left: phase \#2 illustration; Right: phase \#5 illustration.

ments. The vehicle density of a lane is $x(l) / x_{\text {max }}(l)$, where $x(l)$ is the number of vehicles on lane $l$ and $x_{\text {max }}(l)$ is the vehicle capacity on lane $l$, which is related to the length of a lane. Then the pressure of an incoming lane $l$ is

$$
w(l)=\left|\frac{x(l)}{x_{\max }(l)}-\sum_{\{m \mid(l, m) \in \mathcal{M}\}} \frac{1}{h(m)} \frac{x(m)}{x_{\max }(m)}\right|,
$$

where $h(m)$ is the number of lanes of the outgoing link which contains $m$. In Fig. 1, $h(m)=2$ for all the outgoing lanes. An example for Eqn. (1) is shown in Fig. 1.

Taking the intersection's traffic conditions shown in Fig. 1 as an example, assuming the maximum capacity for each lane is 5 vehicles, we can calculate the lane pressure for lane 2 to be

$$
w(2)=|\underbrace{\frac{1}{5}}_{\text {lane } 2}-\frac{1}{2}(\underbrace{\frac{1}{5}+\frac{2}{5}}_{\text {lane } 3 \text { and } 4})-\frac{1}{2}(\underbrace{\frac{3}{5}+\frac{0}{5}}_{\text {lane } 5 \text { and } 6})|=\frac{2}{5}
$$

The pressure of an intersection indicates the unevenness of vehicle density between incoming and outgoing lanes in an intersection. Intuitively, reducing the
pressure leads to more evenly distributed traffic, which indirectly reduce congestion and average travel time of vehicles. EMVLight defines pressure of an intersection in EMVLight as the average of the pressure of all incoming lanes,

$$
P_{i}=\frac{1}{\left|\mathcal{I}_{i}\right|} \sum_{l \in \mathcal{I}_{i}} w(l),
$$

where $\mathcal{I}_{i}$ represents the set of all incoming lanes of intersection $i$. According to such definition, the intersection pressure shown in Fig. 1 is computed to be $\frac{25}{80}$.

PressLight [83] assumes that traffic movements are lane-to-lane, i.e., vehicles in one lane can only move into a particular lane in a link. Because of the lane-tolane assumption, in PressLight, the pressure is defined per movement. PressLight defines the pressure of a movement as the difference of the vehicle density between an incoming lane $l$ and the outgoing lane $m$, i.e.,

$$
w^{*}(l, m)=\frac{x(l)}{x_{\max }(l)}-\frac{x(m)}{x_{\max }(m)},
$$

For instance, lane 2, shown in Fig.1, carries $w^{*}(2,3), w^{*}(2,4), w^{*}(2,5), w^{*}(2,6)$, $w^{*}(2,7)$ and $w^{*}(2,8)$. Taking the permissible traffic movement from lane 2 to lane 4 as an example, we can get the pressure for this movement as

$$
w^{*}(2,4)=\frac{1}{5}-\frac{2}{5}=-\frac{1}{5}
$$

PressLight then defines the pressure of an intersection $i$ as the absolute value of the sum of pressure of movements of intersection $i$, i.e., When calculating the pressure intersection, PressLight has

$$
P_{i}^{*}=\left|\sum_{(l, m) \in \mathcal{M}_{i}} w^{*}(l, m)\right|,
$$

where $\mathcal{M}_{i}$ is the set of permissible traffic movements of intersection $i$. According to PressLight's definition of intersection pressure, Fig. 1 shows an intersection with pressure of 6.

Pressure in our work. EMVLight assumes a lane-to-link style traffic movement as vehicles can enter either lane on the target link, see Fig.1. Following lane pressure defined in (1),

Comparison. The first difference between the two definitions is that $w^{*}(l, m)$ can be both positive or negative, but $w(l)$ can only take positive values that measures the unevenness of the vehicle density in the incoming lane and that of the corresponding outgoing lanes. We take the absolute value since the direction of pressure is irrelevant here, and the goal of each agent is to minimize this unevenness. The second difference is that at the intersection level, $P_{i}^{*}$ takes a sum but $P_{i}$ takes an average. The average is more suitable for our purpose since it scales the pressure down and the unit penalty for normal agents would be relatively large as compared to rewards for pre-emption agents (Eqn. (3)). This design puts the efficient passage of EMV vehicles at the top priority. Our experimentation results, presented in Sec. 6 indicate the proposed pressure design produces a more robust reward signal during training and outperforms PressLight in congestion reduction.

### 3.3. Emergency capacity

A roadway segment may have additional capacity, e.g. shoulder, parking lanes, bike lanes, dedicated to providing extra space that can be used under emergencies and incidents. In the presence of EMVs, existing vehicles are allowed to pull-over or park on the shoulders temporarily, forming an emergency lane for the emergency vehicle to pass. An emergency lane is an lane formed between original lanes dedicated for EMV passage, see Fig. 3 bottom. EMVs are assumed to travel freely on the emergency lane through the dense traffic. This is referred as an emergency yielding and non-EMVs are experiencing an part-time shoulder use [104].

Adaptive traffic management strategies based on part-time shoulder use, such as dynamic hard shoulder running (D-HSR) [105], have proven beneficial and cost-effective for such scenarios.

We use an intuitive mathematical model to determine whether such an emergency lane for EMV passage can be established. First, we define emergency capacity $C_{i}^{\mathrm{EC}}$ of a link $i$ to be the additional capacity in the link for emergencies and incidents. The emergency capacity depends on the segment's shoulder width, lane width, geometric clearance and other factors. We say that a link is emergencycapacitated if it has a nonzero emergency capacity. In order to express the maximum number of vehicles allowed in a link, for forming an emergency lane, we assume there are $n_{i}$ non-EMVs in the link $i$ with an average speed of $s_{i}$. We also assume that the normal capacity $k_{i}$ is evenly distributed among $l_{i}$ lanes so that each lane has a capacity of $k_{i} / l_{i}$. The overall capacity of the link is then $k_{i}+C_{i}^{\mathrm{EC}}$. To form an emergency lane for EMV passage with maximum speed, all the nonEMVs need to move out of the emergency lane. Thus the maximum number of

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-12.jpg?height=672&width=1156&top_left_y=437&top_left_x=482)
Figure 3: A demonstration of an emergency lane for EMV passage. Top: the EMV has to follow the congested queue due to insufficient emergency capacity; Bottom: the EMV is traversing on the yielded emergency lane due to sufficient emergency capacity.

vehicles allowed is $k_{i}+C_{i}^{\mathrm{EC}}-k_{i} / l_{i}$. As a result, the travel speed of the EMV is

$$
s_{i}^{\mathrm{EMV}}= \begin{cases}s_{f} & n_{i} \leq k_{i}+C_{i}^{\mathrm{EC}}-\frac{k_{i}}{l_{i}}, \\ s_{i} & \text { else }\end{cases}
$$

where $s_{f}$ represents the maximum speed allowed for EMVs.

## 4. Methodology

In this section, we elaborate the methodology of EMVLight. We begin with implementing a decentralized shortest path onto EMV navigation in traffic networks, and then incorporate it into the proposed multi-class RL agent design. Subsequently, we introduce the multi-agent advantage actor-critic framework as well as the RL training workflow in details.

### 4.1. Decentralized Routing for EMVLight

Dijkstra's algorithm is an algorithm that finds the shortest path between a given node and every other nodes in a graph. The time-based Dijkstra's algorithm finds the fastest path and has been widely used for EMV routing. In order to find such a path, the EMV travel time along each link need to be estimated first and we refer to
it as the intra-link travel time. Dijkstra's algorithm takes as input the traffic graph, the intra-link travel time and a destination, and can return the time-based shortest path as well as estimated travel time from each intersection to the destination. The latter is usually referred to as the estimated time of arrival (ETA) of each intersection.

In a traffic network, the intra-link travel time usually depends on the link's emergency capacity and number of vehicles in that link. In our model, this dependency is captured by EMV speed Eqn. (2). The intra-link travel time is then calculated as the link length divided by the EMV speed. However, traffic conditions are constantly changing and so does EMV travel time along each link. Moreover, EMV pre-emption techniques alter traffic signal phases, which will significantly change the traffic condition as the EMV travels. The pre-determined shortest path might become congested due to stochasticity and pre-emption. Thus, updating the optimal route dynamically can facilitate EMV passage. One option is to run Dijkstra's algorithm repeatedly as the EMV travels through the network in order to take into account the updated EMV intra-link travel time. However, this requires global traffic information of the entire traffic network throughout EMVs' trips. Even when a centralized controller is established to navigate the EMV, the synchronization and communication cost grows exponentially when the network size increases and the nonscability disallows the centralized scheme to be real-time for the navigation.

Decentralized routing approaches [106-108] were introduced to find the shortest path with partial observability of the system. However, these models require network decomposition or partitioning in advance, and solve optimal paths with polynomial-bounded time complexity at best [109]. Some other approach heavily relies on V2I communication [110]. Considering the massive amount of iterations of trial-and-error in reinforcement learning, none of these decentralized routing methods provide a suitable design for a learning-based framework.

To achieve efficient decentralized dynamic routing, we extend Dijkstra's algorithm to update the optimal route based on the updated intra-link travel times. As shown in Algorithm 1, first a pre-populating process is carried out where a standard Dijkstra's algorithm is run to get the ETA ${ }^{0}$ from each intersection to the destination. For each intersection, the next intersection $\mathrm{Next}^{0}$ along the shortest path is also calculated. For an intersection $i$, the result $\mathrm{ETA}_{i}^{0}$ and $\mathrm{Next}_{i}^{0}$ are stored locally in the intersection. We assume this process can be done before the EMV leaves the dispatching hub. This is reasonable since a sequence of processes, including call-taker processing, are performed before the EMVs are dispatched. Once the pre-populating process is finished, we can update ETA and Next for each intersec-
tion efficiently in parallel in a decentralized way, since the update only depends on information of neighboring intersections. Fig. 4 provides an example com-

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-14.jpg?height=604&width=1353&top_left_y=577&top_left_x=380)
Figure 4: EMVLight routing (top) vs conventional Dijkstra's routing (bottom).

paring between Algorithm. 1 and conventional Dijkstra's algorithm on an 3-by-3 traffic network. The numerical value represents the ETA of each intersection, and it gets updated as described above. EMVLight, rather than solving the full shortest path like the conventional Dijkstra's algorithm, only determines the next link to travel each iteration. A comparison of the worst-case time complexity between the EMVLight routing heuristic and a Dijkstra-based dynamic shortest path method is provided in Table1. Notice that the Dijkstra' algorithm can be implemented with a Fibonacci heap min-priority queue and solve the shortest path with a time complexity of $\mathcal{O}(|\mathcal{V}| \log |\mathcal{V}|+|\mathcal{E}|)$ [111].

|  | EMVLight heuristic | Dynamic shortest-path based on Dijkstra's |
| :--- | :--- | :--- |
| Initialization updating updating frequency | $\begin{gathered} \mathcal{O}(\|\mathcal{V}\| \log \|\mathcal{V}\|+\|\mathcal{E}\|) \\ \mathcal{O}(\|\mathcal{V}\|) \\ \|\mathcal{V}\| \end{gathered}$ | $\mathcal{O}\left(\|\mathcal{V}\| \log _{M}\|\mathcal{V}\|+\|\mathcal{E}\|\right)$ |

Table 1: Time complexities of the proposed routing heuristic and the dynamic shortest-path approach. $M$ can be arbitrarily set to determine the updating frequency. The larger $M$ is, the shorter selected route can be.

By adopting the proposed heuristic routing algorithm, we facilitate the RL agent design, which is introduced in Sec. 4.2.

```
Algorithm 1: Decentralized routing for EMVs
    Input :
        \(G=(\mathcal{V}, \mathcal{E}) \quad\) traffic map as a graph
        \(T^{t}=\left[T_{i j}^{t}\right] \quad\) intra-link travel time at time \(t\)
        \(i_{d} \quad\) index of the destination
    Output:
        \(\mathrm{ETA}^{t}=\left[\mathrm{ETA}_{i}^{t}\right] \quad\) ETA of each intersection
        \(\mathrm{Next}^{t}=\left[\mathrm{Next}_{i}^{t}\right] \quad\) next intersection to go
                from each intersection
    /* pre-populating */
    ETA \(^{0}\), Next \(^{0}=\) Dijkstra \(\left(G, T^{0}, i_{d}\right)\)
    /* dynamic routing */
    for \(t=0 \rightarrow T\) do
        foreach \(i \in \mathcal{V}\) do (in parallel)
            \(\mathrm{ETA}_{i}^{t+1} \leftarrow \min _{(i, j) \in \mathcal{E}}\left(\mathrm{ETA}_{j}^{t}+T_{j i}^{t}\right)\)
            \(\operatorname{Next}_{i}^{t+1} \leftarrow \arg \min _{\{j \mid(i, j) \in \mathcal{E}\}}\left(\mathrm{ETA}_{j}^{t}+T_{j i}^{t}\right)\)
```

Remark 1. In static Dijkstra's algorithm, the shortest path is obtained by repeatedly querying the Next attribute of each node from the origin until we reach the destination. In our dynamic Dijkstra's algorithm, since the shortest path changes, at a intersection $i$, we only care about the immediate next intersection to go to, which is exactly $\mathrm{Next}_{i}$.

### 4.2. Reinforcement Learning Agent Design

While dynamic routing directs the EMV to the destination, it does not take into account the possible waiting times for red lights at the intersections. Thus, traffic signal pre-emption is also required for the EMV to arrive at the destination in the least amount of time. However, since traditional pre-emption only focuses on reducing the EMV travel time, the average travel time of non-EMVs can increase significantly. Thus, we set up traffic signal control for efficient EMV passage as a decentralized RL problem. In our problem, an RL agent controls the traffic signal phases of an intersection based on local information. Multiple agents coordinate the control signal phases of intersections cooperatively to (1) reduce EMV travel time and (2) reduce the average travel time of non-EMVs. First we design 3 agent types. Then we present agent design and multi-agent interactions.

### 4.2.1. Types of agents for EMV passage

When an EMV is on duty, we distinguish 3 types of traffic control agents based on EMV location and routing (Fig. 5). An agent is a primary pre-emption agent $i_{p}$ if an EMV is on one of its incoming links. The agent of the next intersection $i_{s}=\operatorname{Next}_{i_{p}}$ is refered to as a secondary pre-emption agent. The rest of the agents are normal agents. We design these types since different agents have different local goals, which is reflected in their reward designs.

### 4.2.2. Agent design

State: The state of an agent $i$ at time $t$ is denoted as $s_{i}^{t}$ and it includes the number of vehicles on each outgoing lanes and incoming lanes, the distance of the EMV to the intersection, the estimated time of arrival (ETA), and which link the EMV will be routed to (Next), i.e.,

$$
s_{i}^{t}=\left\{x^{t}(l), x^{t}(m), d_{\mathrm{EMV}}^{t}\left[L_{j i}\right], \mathrm{ETA}_{i}^{t^{\prime}}, \mathrm{Next}_{i}^{t^{\prime}}\right\},
$$

where $L_{j i}$ represents the links incoming to intersection $i$ from its adjacent intersections $j \in \mathcal{N}_{i}$. With a slight abuse of notation, $l$ and $m$ denote the set of incoming and outgoing lanes, respectively. The vector $d_{\text {EMV }}^{t}$ contains the information about the distance of an EMV to the intersection is an EMV is present. For the intersection shown in Fig. 1, $d_{\text {EMV }}^{t}$ is a vector of four elements. In particular, for primary pre-emption agents, one of the elements represents the distance of EMV to the intersection in the corresponding link and the rest of the elements are set to -1. For all other agents, $d_{\text {EMV }}^{t}$ are padded with -1.

Action: Prior work has focused on using phase switch, phase duration and phase itself as actions. In this work, we define the action of an agent as one of the 8 phases in Fig. 2; this enables more flexible signal patterns as compared to the traditional cyclical patterns. Due to safety concerns, once a phase has been initiated, it should remain unchanged for a minimum amount of time, e.g. 5 seconds. Because of this, we set our MDP time step length to be 5 seconds to avoid rapid switch of phases.

Reward: PressLight has shown that minimizing the pressure is an effective way to encourage efficient vehicle passage. For normal agents, we adopt a similar idea, as shown in Eqn. 4a. For secondary pre-emption agents, we additionally encourage less vehicles on the link where the EMV is about to enter in order to encourage efficient EMV passage. Thus, the reward is a weighted sum of the pressure and this additional term, with a weight $\beta$, as shown in Eqn. 4b. For a default setting of balancing EMV navigation and traffic congestion alleviation,
we choose $\beta=0.5$. For primary pre-emption agents, we simply assign a unit penalty at each time step to encourage fast EMV passage, as shown in Eqn. 4c. Thus, depending on the agent type, the local reward for agent $i$ at time $t$ is as follows

$$
r_{i}^{t}= \begin{cases}-P_{i}^{t} & i \notin\left\{i_{p}, i_{s}\right\}, \\ -\beta P_{i_{s}}^{t}-\frac{1-\beta}{\left|L_{i_{p} i_{s}}\right|} \sum_{l \in L_{i_{p} i_{s}}} \frac{x(l)}{x_{\max }(l)} & i=i_{s}, \\ -1 & i=i_{p} .\end{cases}
$$

Justification of agent design. The quantities in local agent state can be obtained

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-17.jpg?height=609&width=910&top_left_y=1093&top_left_x=602)
Figure 5: Types of agents through the EMV's passage to the destination.

at each intersection using various technologies. Numbers of vehicles on each lane $\left(x^{t}(l), x^{t}(m)\right)$ can be obtained by vehicle detection technologies, such as inductive loop [112] based on the hardware installed underground. The distance of the EMV to the intersection $d_{E M V}^{t}\left[L_{j i}\right]$ can be obtained by vehicle-to-infrastructure technologies such as VANET[113], which broadcasts the real-time position of a vehicle to an intersection. Prior work by Wang et al. [114] and Noori et al. [115] have explored these technologies for traffic signal pre-emption.

The dynamic routing algorithm (Algorithm 1) can provide (ETA, Next) for each agent at every time step. However, due to the stochastic nature of traffic
flows, updating the route too frequently might confuse the EMV driver, since the driver might be instructed a new route, say, every 5 seconds. There are many ways to ensure reasonable frequency. One option is to inform the driver only once while the EMV travels on a single link. We implement it by updating the state of a RL agent (ETA ${ }_{i}^{t^{\prime}}$, Next ${ }_{i}^{t^{\prime}}$ ) at the time step when the EMV travels through half of a link. For example, if the EMV travels through a link to agent $i$ from time step 11 to 20 in constant speed, then dynamic routing information in $s_{i}^{16}$ to $s_{i}^{20}$ are the same, which is $\left(\mathrm{ETA}_{i}^{15}, \mathrm{Next}_{i}^{15}\right)$, i.e., $t^{\prime}=15$.

As for the reward design, one might wonder how an agent can know its type. As we assume an agent can observe the state of its neighbors, agent type can be inferred from the observation. This will become clearer in Section 4.3.

### 4.3. Multi-agent Advantage Actor-critic

We adopt a multi-agent advantage actor-critic (MA2C) framework similar to Chu et al. [93] to address the coupling of EMV navigating and traffic signal control simultaneously in a decentralized manner. The difference is that our local state includes dynamic routing information and our local reward encourages efficient passage of EMV. Here we briefly introduce the MA2C framework.

In a multi-agent network $G(\mathcal{V}, \mathcal{E})$, the neighborhood of agent $i$ is denoted as $\mathcal{N}_{i}=\{j \mid j i \in \mathcal{E}$ or $i j \in \mathcal{E}\}$. The local region of agent $i$ is $\mathcal{V}_{i}=\mathcal{N}_{i} \cup i$. We define the distance between two agents $d(i, j)$ as the minimum number of edges that connect them. For example, $d(i, i)=0$ and $d(i, j)=1, \forall j \in \mathcal{N}_{i}$. In MA2C, each agent learns a policy $\pi_{\theta_{i}}$ (actor) and the corresponding value function $V_{\phi_{i}}$ (critic), where $\theta_{i}$ and $\phi_{i}$ are learnable neural network parameters of agent $i$.

Local Observation. In an ideal setting, agents can observe the states of every other agent and leverage this global information to make a decision. However, this is not practical in our problem due to communication latency and will cause scalability issues. We assume an agent can observe its own state and the states of its neighbors, i.e., $s_{\mathcal{V}_{i}}^{t}=\left\{s_{j}^{t} \mid j \in \mathcal{V}_{i}\right\}$. The agents feed this observation to its policy network $\pi_{\theta_{i}}$ and value network $V_{\phi_{i}}$.

Fingerprint. In multi-agent training, each agent treats other agents as part of the environment, but the policy of other agents are changing over time. Foerster et al. [116] introduce fingerprints to inform agents about the changing policies of neighboring agents in multi-agent Q-learning. Chu et al. [93] bring fingerprints into MA2C. Here we use the probability simplex of neighboring policies $\pi_{\mathcal{N}_{i}}^{t-1}=$ $\left\{\pi_{j}^{t-1} \mid j \in \mathcal{N}_{i}\right\}$ as fingerprints, and include it into the input of policy network and value network. Thus, our policy network can be written as $\pi_{\theta_{i}}\left(a_{i}^{t} \mid s_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right)$ and
value network as $V_{\phi_{i}}\left(s_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right)$, where $s_{\mathcal{V}_{i}}^{t}$ is the local observation with spatial discount factor introduced below.

Spatial Discount Factor and Adjusted Reward. MA2C agents cooperatively optimize a global cumulative reward. We assume the global reward is decomposable as $r_{t}=\sum_{i \in \mathcal{V}} r_{i}^{t}$, where $r_{i}^{t}$ is defined in Eqn. (4). Instead of optimizing the same global reward for every agent, here we employ the spatial discount factor $\alpha$, introduced by [93], to let each agent pay less attention to rewards of agents farther away. The adjusted reward for agent $i$ is

$$
\tilde{r}_{i}^{t}=\sum_{d=0}^{D_{i}}\left(\sum_{j \in \mathcal{V} \mid d(i, j)=d}(\alpha)^{d} r_{j}^{t}\right),
$$

where $D_{i}$ is the maximum distance of agents in the graph from agent $i$. When $\alpha>$ 0, the adjusted reward include global information, it seems this is in contradiction to the local communication assumption. However, since reward is only used for offline training, global reward information is allowed. Once trained, the RL agents can control a traffic signal without relying on global information.

Temporal Discount Factor and Return. The local return $\tilde{R}_{i}^{t}$ is defined as the cumulative adjusted reward $\tilde{R}_{i}^{t}:=\sum_{\tau=t}^{T} \gamma^{\tau-t} \tilde{r}_{i}^{\tau}$, where $\gamma$ is the temporal discount factor and $T$ is the length of an episode. We can estimate the local return using value function,

$$
\tilde{R}_{i}^{t}=\tilde{r}_{i}^{t}+\gamma V_{\phi_{i}^{-}}\left(s_{\mathcal{V}_{i}}^{t+1}, \pi_{\mathcal{N}_{i}}^{t} \mid \pi_{\theta_{-i}^{-}}\right),
$$

where $\phi_{i}^{-}$means parameters $\phi_{i}$ are frozen and $\theta_{-i}^{-}$means the parameters of policy networks of all other agents are frozen.

Network architecture and training. As traffic flow data are spatial temporal, we leverage a long-short term memory (LSTM) layer along with fully connected (FC) layers for policy network (actor) and value network (critic). Fig. 6 provides an overview for the MA2C frameworks for EMVLight.

Value loss function With a batch of data $B=\left\{\left(s_{i}^{t}, \pi_{i}^{t}, a_{i}^{t}, s_{i}^{t+1}, r_{i}^{t}\right)_{i \in \mathcal{V}}^{t \in \mathcal{F}}\right\}$, each agent's value network is trained by minimizing the difference between bootstrapped estimated value and neural network approximated value

$$
\mathcal{L}_{v}\left(\phi_{i}\right)=\frac{1}{2|B|} \sum_{B}\left(\tilde{R}_{i}^{t}-V_{\phi_{i}}\left(s_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right)\right)^{2} .
$$

Policy loss function Each agent's policy network is trained by minimizing its

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-20.jpg?height=588&width=1206&top_left_y=462&top_left_x=459)
Figure 6: Overview of MA2C framework for EMVLight's navigation and traffic signal control.

policy loss

$$
\begin{aligned}
\mathcal{L}_{p}\left(\theta_{i}\right)=- & \frac{1}{|B|} \sum_{B}\left(\ln \pi_{\theta_{i}}\left(a_{i}^{t} \mid s_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right) \tilde{A}_{i}^{t}\right. \\
& \left.-\lambda \sum_{a_{i} \in \mathcal{A}_{i}} \pi_{\theta_{i}} \ln \pi_{\theta_{i}}\left(a_{i} \mid s_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right)\right),
\end{aligned}
$$

where $\tilde{A}_{i}^{t}=\tilde{R}_{i}^{t}-V_{\phi_{i}^{-}}\left(s_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right)$ is the estimated advantage which measures how much better the action $a_{i}^{t}$ is as compared to the average performance of the policy $\pi_{\theta_{i}}$ in the state $s_{i}^{t}$. The second term is a regularization term that encourage initial exploration, where $\mathcal{A}_{i}$ is the action set of agent $i$. For an intersection as shown in Fig. 1, $\mathcal{A}_{i}$ contains 8 traffic signal phases.

Training algorithm Algorithm S1 shows the multi-agent A2C training process.

## 5. Experimentation

In this section, we demonstrate our RL framework using Simulation of Urban MObility (SUMO) [117] SUMO is an open-source traffic simulator capable of simulating both microscopic and macroscopic traffic dynamics, suitable for capturing the EMV's impact on the regional traffic as well as monitoring the overall traffic flow. An RL-simulator training pipeline is established between the proposed

```
Algorithm S1: Multi-agent A2C Training
    Input :
        \(T\) maximum time step of an episode
        \(N_{\mathrm{bs}}\) batch size
        \(\eta_{\theta}\) learning rate for policy networks
        \(\eta_{\phi} \quad\) learning rate for value networks
        \(\alpha\) spatial discount factor
        \(\gamma\) (temporal) discount factor
        \(\lambda\) regularizer coefficient
    Output:
        \(\left\{\phi_{i}\right\}_{i \in \mathcal{V}}\) learned parameters in value networks
        \(\left\{\theta_{i}\right\}_{i \in \mathcal{V}}\) learned parameters in policy networks
    initialize \(\left\{\phi_{i}\right\}_{i \in \mathcal{V}},\left\{\theta_{i}\right\}_{i \in \mathcal{V}}, k \leftarrow 0, B \leftarrow \varnothing\); initialize SUMO, \(t \leftarrow 0\), get
        \(\left\{s_{i}^{0}\right\}_{i \in \mathcal{V}}\)
    repeat
            /* generate trajectories */
            foreach \(i \in \mathcal{V}\) do (in parallel)
                sample \(a_{i}^{t}\) from \(\pi_{i}^{t}\)
                receive \(\tilde{r}_{i}^{t}\) and \(s_{i}^{t+1}\)
            \(B \leftarrow B \cup\left\{\left(s_{i}^{t}, \pi_{i}^{t}, a_{i}^{t}, s_{i}^{t+1}, r_{i}^{t}\right)_{i \in \mathcal{V}}\right\}\)
            \(t \leftarrow t+1, k \leftarrow k+1\)
            if \(t==T\) then
                initialize SUMO, \(t \leftarrow 0\), get \(\left\{s_{i}^{0}\right\}_{i \in \mathcal{V}}\)
            /* update actors and critics */
            if \(k==N_{\mathrm{bs}}\) then
                foreach \(i \in \mathcal{V}\) do (in parallel)
                    calculate \(\tilde{r}_{i}^{t}\) (Eqn. (4)), \(\tilde{R}_{i}^{t}\) (Eqn. (5))
                    \(\phi_{i} \leftarrow \phi_{i}-\eta_{\phi} \nabla \mathcal{L}_{v}\left(\phi_{i}\right)\)
                    \(\theta_{i} \leftarrow \theta_{i}-\eta_{\theta} \nabla \mathcal{L}_{p}\left(\theta_{i}\right)\)
                \(k \leftarrow 0, B \leftarrow \varnothing\)
    until Convergence
```

RL framework and SUMO, i.e., the agents collect observations from SUMO and preferred signal phases are fed back into SUMO.

### 5.1. Datasets and Maps Descriptions

We conduct the following experiments based on both synthetic and real-world map.

Synthetic Grid ${ }_{5 \times 5}$. We synthesize a 5 × 5 traffic grid, where intersections are connected with bi-directional links. Each link contains two lanes. We assume all the links have zero emergency capacity. We design 4 configurations of time-varying traffic flows, listed in Table 2. The origin (O) and destination (D) of the EMV are labelled in Fig. 7. The traffic for this map has a time span of 1200s. We dispatch the EMV at $t=600 s$ to ensure the roads are compacted when it starts travel.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-22.jpg?height=609&width=1032&top_left_y=1032&top_left_x=543)
Figure 7: Left: the synthetic $\operatorname{grid}_{5 \times 5}$. Origin and destination for EMV are labeled. Right: an intersection illustration in SUMO, the teal area are inductive loop detected area.

Emergency-capacitated (EC) Synthetic Grid ${ }_{5 \times 5}$. This map adopts the same network layout as the Synthetic Grid $_{5 \times 5}$ but with emergency-capacitated segments. As shown in Fig. 8, segments approaching intersections highlighted by blue are emergency-capacitated with $C^{E C}=0.2 k$, with $k$ represents the normal vehicle capacity of this segment. All other segments are not emergency-capacitated.

Manhattan $_{16 \times 3}$. This is a $16 \times 3$ traffic network extracted from Manhattan Hell's Kitchen area (Fig. 9) and customized for demonstrating EMV passage. In this traffic network, intersections are connected by 16 one-directional streets and 3 one-directional avenues. We assume each avenue contains four lanes and each

| Config | Traffic Flow (veh/lane/hr) |  | Origin | Destination |
| :--- | :--- | :--- | :--- | :--- |
|  | Non-peak | Peak |  |  |
| 1 | 200 | 240 | N,S | E,W |
| 2 | 160 | 320 |  |  |
| 3 | 200 | 240 | Randomly generated |  |
| 4 | 160 | 320 |  |  |  |

Table 2: Configuration for Synthetic Grid $_{5 \times 5}$. Peak flow is assigned from 400s to 800s and nonpeak flow is assigned out of this period. For Config. 1 and 2, the vehicles enter the grid from North and South, and exit toward East and West.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-23.jpg?height=652&width=661&top_left_y=986&top_left_x=706)
Figure 8: Emergency-capacitated Synthetic Grid $_{5 \times 5}$. Segments towards intersections highlighted by blue have emergency capacities.

street contains two lanes so that the right-of-way of EMVs and pre-emption can be demonstrated. We assume the emergency capacity for avenues and streets are $C_{\text {avenue }}^{E C}=0.2 k_{\text {avenue }}$ and $C_{\text {street }}^{E C}=0.15 k_{\text {street }}$, respectively. The traffic flow for this map is generated from open-source NYC taxi data. Both the map and traffic flow data are publicly available. ${ }^{2}$ The origin and destination of EMV are set to be far away as shown in Fig. 9.

[^1]![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-24.jpg?height=615&width=1344&top_left_y=434&top_left_x=389)
Figure 9: Manhattan ${ }_{16 \times 3}$ : a 16-by-3 traffic network in Hell's Kitchen area. Origin and destination for the EMV dispatching are labeled. Left: on Google Map; Right: in SUMO simulator.

Hangzhou $_{4 \times 4}$. An irregular 4 × 4 road network represents major avenues in Gudang sub-district in Hangzhou, China. All the road segments are bi-directional with two lanes in each direction. Both the map and traffic flow data are publicly available. We set the origin and destination for EMV routing as shown in Fig. 10. The emergency capacity for each segment is set as $C^{E C}=0.2 k$.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-24.jpg?height=572&width=1342&top_left_y=1550&top_left_x=389)
Figure 10: Gudang ${ }_{4 \times 4}$ : a 4-by-4 irregular and asymmetric network. Origin and destination for the EMV dispatching are labeled. Left: on Google Map; Right: in SUMO simulator.

### 5.2. Benchmark Methods

Due to the lack of existing RL methods for efficient EMV passage, we select traditional methods and RL methods for each subproblem and combine them to set up benchmarks.

For traffic signal pre-emption, the most intuitive and widely-used approach is the idea of extending green light period for EMV passage at each intersection which results in a Green Wave [118]. Walabi (W) [64] is an effective rule-based method that implemented Green Wave for EMVs in SUMO environment. We integrate Walabi with combinations of routing and traffic signal control strategies introduced below as benchmarks. We first present two routing benchmarks.

- Static routing: static routing is performed only when EMV starts to travel and the route remains fixed. We adopt A* search as the implementation of static routing since it is a powerful extension to the Dijkstra's shortest path algorithm and is used in many real-time applications. ${ }^{3}$
- Dynamic routing: dynamic routing updates the route by taking into account real-time information of traffic conditions. The route is then updated by repeatedly running static routing algorithms. To set up the dynamic routing benchmark, we run A* every 50s as EMV travels. The update interval is set to 50s since running the full A* to update the route is not as efficient as our proposed dynamic Dijkstra's algorithm.

Traffic signal control benchmarks:

- Fixed Time (FT): Cyclical fixed time traffic phases with random offset [119] is a policy that split all phases with an predefined green ratio. The coordination between traffic signals are predefined so it is not updated based on real-time traffic. Because of its simplicity, it is the default strategy in real traffic signal control for steady traffic flow.
- Max Pressure (MP): Varaiya [84] studies max pressure control and use it as the main criterion for selecting traffic signal phases. It defines pressure for each signal phases and aggressively selects the traffic signal phase with maximum pressure to smooth congestion. Hence the name Max Pressure. It is the state-of-the-art network-level signal control strategy that is not based on learning.

[^2]

- Coordinated Deep Reinforcement Learners (CDRL): CDRL [80] is a Q-learning based coordinator which directly learns joint local value functions for adjacent intersections. It extends Q-learning from single-agent scenarios to multi-agent scenarios. It also employs transfer planning and max-plus coordination strategies for joint intersection coordination.
- PressLight (PL): PL [83] is also a Q-learning based method for traffic signal coordination. It aims at optimizing the pressure at each intersection. However, it defines pressure for each intersection, which is slightly different from the definition in Max Pressure. Our definition of pressure Eqn. (4). is also different from that in PL.
- CoLight (CL): CoLight [81] uses a graph-attentional-network-based reinforcement learning method for large scale traffic signal control. It adjusts queue length with information from neighbor intersections.


### 5.3. Metrics

We evaluate performance of all strategies under two metrics: EMV travel time, which reflects the routing and pre-emption ability, and average travel time, which indicates the ability of traffic signal control for efficient vehicle passage. Vehicles which have completed their trips during the simulation interval are counted when calculating the average travel time.

## 6. Results and Discussion

In this section, we demonstrate the performance of EMVLight and compare it against that of all benchmark methods on four experimentation maps. The results show a clear advantage of EMVLight under the two metrics. In addition, we illustrate the difference of underlying route selection by EMVLight and benchmark methods. We further conduct ablation studies to investigate the contribution of different components to EMVLight's performance.

### 6.1. Performance Comparison

To evaluate the performance of the proposed EMVLight and all benchmark methods, we conduct SUMO simulation with five independent runs for each setting. Randomly generated seeds are used in learning-based methods. Means as
well as standard deviations of the simulation results are reported for a full numerical assessment. The differences in simulation results for the same setting under independent SUMO runs are coming from configuration noise during generation, such as vehicles' lengths/accelerations/lane-changing eagerness, and, for RL-based methods, random seeds for initialization.

We provide implementation details of EMVLight on different experimentation settings in Appendix A. Hyper-parameters choices for EMVLight and RL-based benchmarks are provided in Appendix B.

### 6.1.1. Synthetic Grid ${ }_{5 \times 5}$ results

| Method | EMV Travel Time $T_{\text {EMV }}$ [s] |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | Config 1 | Config 2 | Config 3 | Config 4 |
| FT w/o EMV | N/A | N/A | N/A | N/A |
| W + static + FT | $258.18 \pm 5.32$ | $273.32 \pm 9.74$ | $256.40 \pm 6.20$ | 240.84 ± 4.43 |
| W + static + MP | $260.22 \pm 10.87$ | $272.40 \pm 10.92$ | $265.74 \pm 11.98$ | $242.32 \pm 9.48$ |
| W + static + CDRL | $269.42 \pm 7.32$ | $282.20 \pm 5.28$ | $276.14 \pm 2.58$ | $280.32 \pm 4.82$ |
| W + static + PL | $270.68 \pm 9.13$ | $279.14 \pm 9.22$ | $281.42 \pm 5.62$ | $266.10 \pm 8.32$ |
| W + static + CL | $255.72 \pm 4.23$ | $272.06 \pm 8.13$ | $270.22 \pm 2.81$ | $277.12 \pm 6.10$ |
| W + dynamic + FT | $229.38 \pm 8.28$ | $212.87 \pm 3.17$ | $218.46 \pm 4.28$ | $220.69 \pm 7 \mathrm{~s} .96$ |
| W + dynamic + MP | $220.48 \pm 9.26$ | $208.08 \pm 12.90$ | $212.46 \pm 9.82$ | $220.98 \pm 10.62$ |
| W + dynamic + CDRL | $239.84 \pm 5.24$ | $219.15 \pm 8.26$ | $211.86 \pm 7.13$ | $232.46 \pm 10.16$ |
| W + dynamic + PL | $243.32 \pm 13.86$ | $244.82 \pm 10.52$ | $250.12 \pm 8.13$ | $255.02 \pm 12.76$ |
| W + dynamic + CL | $220.12 \pm 4.19$ | $209.12 \pm 4.76$ | $224.00 \pm 5.31$ | $226.32 \pm 4.13$ |
| EMVLight | $\mathbf{1 9 5 . 4 6} \pm 7.48$ | $\mathbf{1 9 0 . 6 6} \pm 8.28$ | $\mathbf{1 8 3 . 1 2} \pm 6.43$ | $\mathbf{1 8 9 . 4 4} \pm 8.32$ |

Table 3: EMV travel time in the four configurations of Synthetic Grid $_{5 \times 5}$. Lower value indicates better performance and the lowest values are highlighted in bold.

Table3 and 4 present the experimental results on average EMV travel time and average travel time on Synthetic $\operatorname{Grid}_{5 \times 5}$. In terms of EMV travel time $T_{\text {EMV }}$, the dynamic routing benchmark performs better than static routing benchmarks. This is expected since dynamic routing considers the time-dependent nature of traffic conditions and update optimal route accordingly. The best learning and non-learning benchmark methods are dynamics routing with CoLight and Max Pressure, respectively. EMVLight further reduces EMV travel time by 16\% on average as compared to dynamic routing benchmarks. This advantage in performance can be attributed to the design of secondary pre-emption agents. This type of agents learns to "reserve a link" by choosing signal phases that help clear the vehicles in the link to encourage high speed EMV passage (Eqn. (4)).

| Method | Average Travel Time $T_{\text {avg }}$ [s] |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | Config 1 | Config 2 | Config 3 | Config 4 |
| FT w/o EMV | $353.43 \pm 4.65$ | $371.13 \pm 4.58$ | $314.25 \pm 2.90$ | $334.10 \pm 3.73$ |
| W + static + FT | $380.42 \pm 13.35$ | $395.17 \pm 15.37$ | $350.16 \pm 13.66$ | $363.90 \pm 15.39$ |
| W + static + MP | $355.10 \pm 15.36$ | $362.09 \pm 16.15$ | $318.76 \pm 14.90$ | $330.69 \pm 15.52$ |
| W + static + CDRL | $559.19 \pm 3.60$ | $540.81 \pm 12.04$ | $568.13 \pm 13.25$ | $568.13 \pm 6.67$ |
| W + static + PL | $369.52 \pm 8.72$ | $372.32 \pm 16.05$ | $339.18 \pm 7.17$ | $339.12 \pm 5.33$ |
| W + static + CL | $365.64 \pm 14.08$ | $380.13 \pm 8.20$ | $328.42 \pm 17.52$ | $333.74 \pm 5.76$ |
| W + dynamic + FT | $380.76 \pm 10.70$ | $404.81 \pm 18.76$ | $345.09 \pm 11.60$ | $358.90 \pm 15.27$ |
| W + dynamic + MP | $360.38 \pm 10.31$ | $365.10 \pm 8.33$ | $327.98 \pm 18.90$ | $351.62 \pm 3.79$ |
| W + dynamic + CDRL | $565.38 \pm 16.10$ | $544.29 \pm 19.23$ | $598.73 \pm 11.01$ | $572.22 \pm 13.94$ |
| W + dynamic + PL | $373.17 \pm 17.98$ | $387.25 \pm 13.98$ | $349.12 \pm 16.25$ | $330.21 \pm 17.23$ |
| W + dynamic + CL | $359.14 \pm 9.52$ | $370.45 \pm 4.02$ | $320.64 \pm 4.10$ | $335.27 \pm 7.62$ |
| EMVLight | $\mathbf{3 3 5 . 0 9} \pm 4.13$ | $\mathbf{3 3 3 . 2 8} \pm 8.81$ | $\mathbf{3 0 7 . 9 0} \pm 3.89$ | $\mathbf{3 2 1 . 0 2} \pm 5.87$ |

Table 4: Average travel time for all vehicles which have completed trips in the four configurations of Synthetic Grid $_{5 \times 5}$.

As for average travel time $T_{\text {avg }}$, we first notice that the traditional pre-emption technique (W + static + FT) indeed increases the average travel time by around 10\% as compared to a traditional Fix Time strategy without EMV (denoted as "FT w/o EMV" in Table 4), thus decreasing the efficiency of vehicle passage. Different traffic signal control strategies have a direct impact on overall efficiency. Fixed Time is designed to handle steady traffic flow. Max Pressure, as a SOTA traditional method, outperforms Fix Time and, surprisingly, nearly outperforms all RL benchmarks in terms of overall efficiency. This shows that pressure is an effective indicator for reducing congestion and this is why we incorporate pressure in our reward design. Coordinate Learner performs the worst probably because its reward is not based on pressure. PressLight doesn't beat Max Pressure because it has a reward design that focuses on smoothing vehicle densities along a major direction, e.g. an arterial. Grid networks with the presence of EMV make PressLight less effective. CoLight achieves similar performance as Max Pressure and is the best learning benchmark method. Our EMVLight improves its pressure-based reward design to encourage smoothing vehicle densities of all directions for each intersection. This enable us to achieve an advantage of 7.5\% over our best benchmarks (Max Pressure).

### 6.1.2. Emergency-capacitated Synthetic Grid ${ }_{5 \times 5}$ results

Table5 shows $T_{\text {EMV }}$ of all the methods implemented on the emergency-capacitated synthetic Grid $_{5 \times 5}$ map. By comparing Table 3 and Table 5, we conclude that the

| Method | EMV Travel Time $T_{\text {EMV }}$ [s] |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | Config 1 | Config 2 | Config 3 | Config 4 |
| FT w/o EMV | N/A | N/A | N/A | N/A |
| W + static + FT | $254.04 \pm 7.42$ | $260.18 \pm 12.03$ | $252.12 \pm 11.03$ | $232.47 \pm 12.23$ |
| W + static + MP | $233.76 \pm 8.05$ | $258.60 \pm 9.06$ | $252.74 \pm 13.05$ | $233.20 \pm 8.96$ |
| W + static + CDRL | $240.10 \pm 8.65$ | $266.28 \pm 8.54$ | $258.10 \pm 9.27$ | $270.43 \pm 6.18$ |
| W + static + PressLight | $265.28 \pm 7.28$ | $269.10 \pm 6.65$ | $270.18 \pm 8.83$ | $259.20 \pm 7.13$ |
| W + static + CoLight | $250.82 \pm 6.73$ | $267.08 \pm 10.21$ | $266.12 \pm 4.13$ | $270.18 \pm 8.12$ |
| W + dynamic + FT | $210.28 \pm 8.90$ | $206.18 \pm 7.19$ | 210.28 ± 8.81 | $207.64 \pm 10.02$ |
| W + dynamic + MP | $202.28 \pm 8.54$ | $203.20 \pm 9.07$ | $206.64 \pm 7.98$ | $210.86 \pm 8.59$ |
| W + dynamic + CDRL | $218.36 \pm 8.12$ | $209.28 \pm 7.19$ | $208.180 \pm 10.54$ | $230.22 \pm 9.22$ |
| W + dynamic + PressLight | $270.08 \pm 10.20$ | $238.10 \pm 9.22$ | $242.10 \pm 6.98$ | 248.24 ± 10.24 |
| W + dynamic + CoLight | $216.04 \pm 4.91$ | $206.12 \pm 6.27$ | $219.26 \pm 6.87$ | $223.78 \pm 5.10$ |
| EMVLight | $\mathbf{1 5 0 . 2 8} \pm 7.48$ | $\mathbf{1 5 8 . 2 0} \pm 6.28$ | $\mathbf{1 5 4 . 2 8} \pm 4.19$ | $\mathbf{1 5 9 . 2 8} \pm 6.03$ |

Table 5: EMV travel time in the four configurations of Synthetic Grid $_{5 \times 5}$ with an emergency capacity co-efficient of 0.25 .

emergency-capacitated map exhibits overall shorter $T_{\text {EMV }}$ in all configurations. For benchmark methods, the nonzero emergency capacity shorten $T_{\text {EMV }}$ by an average of approximately 12 seconds. In particular, dynamic routing-based methods benefit more from the additional emergency capacity, resulting in an average reduction of in 16.28 seconds $T_{\text {EMV }}$. This is due to the adaptive nature of dynamic navigation. By comparing EMVLight and benchmark methods in Table 5, we observe that EMVLight reduce $T_{\text {EMV }}$ by up to 50 seconds (25\%) as compared to the best benchmark method in all configurations. The substantial difference in $T_{\text {EMV }}$ reduction between benchmark methods and EMVLight is due to high success rate of emergency lane forming under coordination, which is investigated further in Section 6.2.

As the EMV travels faster and more emergency lanes are formed, the average travel time of non-emergency vehicles increases. Table 6 shows $T_{\text {avg }}$ with emergency capacity added. By comparing Table 4 and Table 6, we observe that with added emergency capacity, the average increase in $T_{\text {avg }}$ for non-learning-based and learning-based benchmarks are 12.04 seconds and 7.78 seconds, respectively. Learning-based methods lead to a smaller average increase since agents gradually learn to direct non-EMVs, which are interrupted by EMV passages, to resume their trips as soon as possible. As a result, potential congested queues would not be formed on these segments, effectively reducing the overall $T_{\text {avg }}$.

EMVLight, surprisingly, manages to achieve nearly no increase in $T_{\text {avg }}$ with added emergency capacity, even though more emergency lanes are formed as

| Method | Average Travel Time $T_{\text {avg }}$ [s] |  |  |  |
| :--- | :--- | :--- | :--- | :--- |
|  | Config 1 | Config 2 | Config 3 | Config 4 |
| FT w/o EMV | $353.43 \pm 4.65$ | $371.13 \pm 4.58$ | $314.25 \pm 2.90$ | $334.10 \pm 3.73$ |
| W + static + FT | $395.28 \pm 5.17$ | 410.94 ± 9.16 | $365.82 \pm 6.14$ | $379.64 \pm 6.21$ |
| W + static + MP | $370.52 \pm 6.18$ | $375.44 \pm 6.48$ | $331.62 \pm 5.92$ | $345.13 \pm 8.63$ |
| W + static + CDRL | $575.28 \pm 7.76$ | $555.62 \pm 10.04$ | $574.91 \pm 19.86$ | $585.20 \pm 7.53$ |
| W + static + PL | $385.28 \pm 12.09$ | $380.83 \pm 10.07$ | $360.09 \pm 11.62$ | $369.72 \pm 18.02$ |
| W + static + CL | $382.17 \pm 6.02$ | $380.13 \pm 8.21$ | $344.19 \pm 16.02$ | $352.07 \pm 4.10$ |
| W + dynamic + FT | $389.12 \pm 18.21$ | $411.98 \pm 15.31$ | $353.72 \pm 9.09$ | $367.74 \pm 16.82$ |
| W + dynamic + MP | $370.28 \pm 12.51$ | $362.82 \pm 9.05$ | $335.10 \pm 9.16$ | $360.02 \pm 17.18$ |
| W + dynamic + CDRL | $575.05 \pm 9.67$ | $550.92 \pm 14.06$ | $609.26 \pm 11.12$ | $578.10 \pm 12.09$ |
| W + dynamic + PL | $380.29 \pm 6.10$ | $395.28 \pm 5.62$ | $359.16 \pm 14.07$ | $337.26 \pm 4.96$ |
| W + dynamic + CL | $366.14 \pm 8.21$ | $380.74 \pm 15.84$ | $330.44 \pm 17.29$ | $343.58 \pm 14.27$ |
| EMVLight | $\mathbf{3 3 4 . 9 6} \pm 5.52$ | $\mathbf{3 3 6 . 1 8} \pm 17.09$ | $\mathbf{3 0 9 . 1 0} \pm 15.56$ | $\mathbf{3 2 3 . 7 6} \pm 17.24$ |

Table 6: Average travel time for all vehicles which have completed trips in the four configurations of Synthetic Grid ${ }_{5 \times 5}$ with an emergency capacity coefficient of 0.25.

indicated by smaller $T_{\text {EMV }}$. This result shows that EMVLight is able to learn a strong traffic signal coordination strategy while navigating EMVs simultaneously. The proposed multi-class agent design demonstrates EMVLight's capability of addressing the coupled problems of EMV routing and traffic signal control simultaneously. EMVLight manages to prepare segments for incoming EMVs by reducing the number of vehicles on those segments and restores the impacted traffic in a timely manner after the EMV passage.

### 6.1.3. Manhattan ${ }_{16 \times 3}$ results

Table 7 presents EMV travel time and average travel time of all the methods on the Manhattan ${ }_{16 \times 3}$ map. In terms of $T_{\text {EMV }}$, dynamic routing benchmarks in general result in faster EMV passasge, as expected. Compared with benchmark methods, EMVLight produces a considerably low average $T_{\text {EMV }}$ of 292.82 seconds, which is 38\% faster than the best benchmark (W+static+CL). As for $T_{\text {avg }}$, We have similar observation as in the synthetic maps that Max Pressure achieves a similar level of performance on reducing congestion as PressLight and beats CDRL by a solid margin of $25 \%$. CoLight stands out among benchmarks regarding both metrics. Particularly, CoLight shortens $T_{\text {avg }}$ by approximately one minute than Max Pressure strategies on this map.

Fig. 11 and Fig. 12 shows the learning curves of $T_{\text {EMV }}$ and $T_{\text {avg }}$, respectively, in the four RL methods. From both figures, we observe that EMVLight has the fastest convergence - in 500 epochs for $T_{\text {EMV }}$ and in 1000 epoches for $T_{\text {avg }}$ - among all

| Method | Manhattan ${ }_{16 \times 3}$ |  |
| :--- | :--- | :--- |
|  | $T_{\text {EMV }}$ | $T_{\text {avg }}$ |
| FT w/o EMV | N/A | 1649.64 |
| W + static + FT | $817.37 \pm 17.40$ | $1816.43 \pm 68.96$ |
| W + static + MP | $686.72 \pm 19.23$ | $917.52 \pm 52.16$ |
| W + static + CDRL | $702.62 \pm 24.29$ | $1247.67 \pm 83.47$ |
| W + static + PL | $626.88 \pm 24.82$ | $992.06 \pm 47.67$ |
| W + static + CL | 545.26 ± 30.21 | $855.28 \pm 41.29$ |
| W + dynamic + FT | $820.54 \pm 28.86$ | $1808.25 \pm 68.04$ |
| W + dynamic + MP | $632.68 \pm 13.29$ | $921.18 \pm 49.29$ |
| W + dynamic + CDRL | $680.62 \pm 20.17$ | $1262.39 \pm 60.09$ |
| W + dynamic + PL | $521.42 \pm 27.62$ | $977.62 \pm 53.45$ |
| W + dynamic + CL | $501.26 \pm 28.71$ | $862.94 \pm 45.19$ |
| EMVLight | $\mathbf{2 9 2 . 8 2} \pm 16.23$ | 782.13 ± 39.31 |

Table 7: $T_{\text {EMV }}$ and $T_{\text {avg }}$ for Manhattan ${ }_{16 \times 3}$. The average travel time without the presence of EMVs (1649.64) is retrieved from data.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-31.jpg?height=501&width=1343&top_left_y=1096&top_left_x=387)
Figure 11: $T_{\text {EMV }}$ convergence by learning-based dynamic routing strategies on $\operatorname{Manhattan}_{16 \times 3}$.

four methods. In Fig. 11, both PressLight and CDRL struggle with converging to a stable $T_{\text {EMV }}$. In Fig. 12, CDRL converges very slowly as compared to the other three methods. Both figures shows that CDRL behaves the worst since its DQN design hardly scales with an increasing number of intersections. These learning curves demonstrate the fast and stable learning of EMVLight.

### 6.1.4. Hangzhou ${ }_{4 \times 4}$ results

Table 8 presents $T_{\text {EMV }}$ and $T_{\text {avg }}$ of EMVLight and benchmark methods on $\operatorname{Hangzhou}_{4 \times 4}$. EMVLight achieves the lowest $T_{\text {EMV }}$ of 194.52 seconds, beating the best benchmark (W+dynamic+CL) by 115 seconds (37\%). As for $T_{\text {avg }}$, EMVLight also has excellent performance, exhibiting a 10\% advantage over W+dynamic+CL, and a 20\% advantage over W+dynamic+MP. Once again, Max Pressure outper-

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-32.jpg?height=505&width=1345&top_left_y=445&top_left_x=387)
Figure 12: $T_{\text {avg }}$ convergence by learning-based dynamic routing strategies on Manhattan ${ }_{16 \times 3}$.

| Method | Hangzhou ${ }_{4 \times 4}$ |  |
| :--- | :--- | :--- |
|  | $T_{\text {EMV }}$ | $T_{\text {avg }}$ |
| FT w/o EMV | N/A | 764.08 |
| W + static + FT | 466.19 ± 10.25 | 779.13 ± 12.90 |
| W + static + MP | $377.20 \pm 14.42$ | $404.37 \pm 8.12$ |
| W + static + CDRL | $409.56 \pm 12.06$ | $749.10 \pm 10.02$ |
| W + static + PL | $380.82 \pm 6.72$ | 425.46 ± 9.74 |
| W + static + CL | $368.20 \pm 14.66$ | $366.14 \pm 8.25$ |
| W + dynamic + FT | $415.63 \pm 9.03$ | $783.89 \pm 10.03$ |
| W + dynamic + MP | $328.42 \pm 12.28$ | $410.25 \pm 6.23$ |
| W + dynamic + CDRL | $401.08 \pm 15.25$ | $755.28 \pm 12.82$ |
| W + dynamic + PL | $321.52 \pm 14.58$ | 431.27 ± 8.24 |
| W + dynamic + CL | $319.84 \pm 11.09$ | $370.20 \pm 7.13$ |
| EMVLight | $\mathbf{1 9 4 . 5 2} \pm 9.65$ | $\mathbf{3 3 1 . 4 2} \pm 6.18$ |

Table 8: $T_{\text {EMV }}$ and $T_{\text {avg }}$ for Gudang $_{4 \times 4}$. The average travel time without the presence of EMVs (764.08) is retrieved from data.

forms PressLight in terms of $T_{\text {avg }}$. This is consistent with our observations with other maps above, suggesting Max Pressure result in great traffic signal coordination strategies to reduce overall congestion.

Based on results of all introduced experiments, Max Pressure has evinced the consistency to restrict congestion, particularly when restoring stagnant traffic after EMV passages. Consequently, Max Pressure accomplishes the comparable congestion reduction acquirement with, if not better than, RL-based strategies.

CDRL fails to learn an effective coordination strategy to manage congestion, where its $T_{\text {avg }}$ trivially differs from Fix Time strategy's $T_{\text {avg }}$. CoLight surpasses other methods by shortening $T_{\text {avg }}$ by at least 40 seconds but it does not illustrate significant improvement in terms of $T_{\text {EMV }}$ from alternative benchmarks. Learning
curves in Fig. 13 and 14 show that EMVLight converges in 500 epochs.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-33.jpg?height=501&width=1347&top_left_y=544&top_left_x=385)
Figure 13: $T_{\text {EMV }}$ convergence by learning-based dynamic routing strategies on Hangzhou ${ }_{4 \times 4}$.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-33.jpg?height=507&width=1345&top_left_y=1229&top_left_x=385)
Figure 14: $T_{\text {avg }}$ convergence by learning-based dynamic routing strategies on Gudang $_{4 \times 4}$.

### 6.2. Routing choices

In this section, we investigate the reason behind EMVLight's best performance in $T_{\text {EMV }}$ from a routing perspective. In particular, we show how EMVLight is able to leverage emergency capacity to achieve maximum speed passage. To understand different route choices between benchmark methods and EMVLight, we analyze EMV routes on emergency-capacitated Synthetic Grid $_{5 \times 5}$ as well as Hangzhou ${ }_{4 \times 4}$ to gain insight into the advantage of EMVLight.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-34.jpg?height=355&width=1367&top_left_y=430&top_left_x=382)
Figure 15: EMV's routing choice on Emergency-capacitated Synthetic Grid ${ }_{5 \times 5}$ based on EMV-Light. Emergency lane established for EMV passage on segments highlighted in green, and not established on segments in red.

Emergency-capacitated Synthetic Grid ${ }_{5 \times 5}$ routes. Routes selected by EMVLight are demonstrated in Fig. 15 for all four configurations. As this is a regular grid, first we notice that the length of all EMV routes are the Manhattan distance between the origin and destination. This is the shortest length possible to achieve successful EMV dispatch. The four routes confirm that EMVLight directs EMVs to enter the region in the east as soon as possible to leverage the extra emergency capacity for full speed passage. This results in 4 full speed links in Config 1 and 3 as well as 5 full speed links in Config 2 and 4.

We also present the route choices of W+static+MP and W+dynamic+MP in Config 1, of this map, as shown in Fig. 16). By comparing these routes with EMVLight (Fig. 15a), we can clearly see the benchmark method cannot actively leverage the emergency capacity, generating routes with only 1 full speed segment (Fig. 16a) and 2 full speed segment (Fig. 16b).

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-34.jpg?height=348&width=964&top_left_y=1697&top_left_x=577)
Figure 16: EMV's routing choice on config 1 of Emergency-capacitated Synthetic Grid ${ }_{5 \times 5}$ under MP-based benchmarks.

Hangzhou $_{4 \times 4}$ routes. Since Hangzhou $_{4 \times 4}$ is an irregular grid where different links have different lengths, the routes optimized by different algorithms have differ-
ent total lengths. This provides another perspective on evaluating routing performance of different models. Fig. 17 shows EMV routes given by W+static+MP, W+dynamic+MP and EMVLight in this grid. By comparing the total distances of the three routes, we find that the route chosen by EMVLight is the longest among the three models. However, EMVLight achieves the smallest EMV travel time on this route. This is because EMVLight is able to coordinate traffic signals to leverage the emergency capacity to let the EMV travel at its maximum speed on more than half of the route, indicated by the green segments.

As for static routing (W+static+MP), it chooses a fixed route given the traffic conditions upon dispatching, favoring the shortest-in-distance route. The dynamic routing method (W+dynamic+MP) recalculate the time-based shortest path every 30 seconds as EMV travels. Most of the time, however, Max Pressure fails to reduce the number of vehicles on the upcoming links to enable an emergency lane. Fig. 17b shows that the emergency lane is only formed in one of the six links. EMVLight is able to further reduce EMV travel time partly because the time-based shortest path is updated in real time. More importantly, EMVLight is able to reduce the number of vehicles in upcoming links so that emergency lanes can be formed. This can be attributed to the design of primary and secondary preemption agents in EMVLight, which will be further examined in Sec.6.3.1.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-35.jpg?height=403&width=1231&top_left_y=1430&top_left_x=443)
Figure 17: The corresponding route selected by (a) W+static+MP, (b) W+dynamic+MP, (c) EMV-Light on Hangzhou ${ }_{4 \times 4}$. Distance and $T_{\text {EMV }}$ for the selected path are indicated. The lowest values are highlighted in bold.

### 6.3. Ablation Studies

### 6.3.1. Ablation studies on reward

We propose three types of agents and design their rewards (Eqn. (4)) based on our improved pressure definition and heuristics. In order to see how our improved
pressure definition and proposed agent types influence the results, we propose three ablation studies:

1. replacing our pressure definition by that defined in PressLight
2. replacing secondary pre-emption agents with normal agents
3. replacing primary pre-emption agents with normal agents

| Ablations | Ablation 1 | Ablation 2 | Ablation 3 | EMVLight |
| :--- | :--- | :--- | :--- | :--- |
| $T_{\text {EMV }}[\mathrm{s}]$ | $205.20 \pm 6.92$ | $311.52 \pm 5.18$ | $384.71 \pm 8.52$ | $\mathbf{1 9 4 . 5 2} \pm 9.65$ |
| $T_{\text {avg }}$ [s] | 389.14 ± 8.40 | $442.73 \pm 6.65$ | 444.15 ± 7.02 | $\mathbf{3 3 1 . 4 2} \pm 6.18$ |

Table 9: Ablation studies on pressure-based reward design and agent types. Experiments are conducted on Hangzhou ${ }_{5 \times 5}$. The lowest value are highlighted in bold.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-36.jpg?height=421&width=1095&top_left_y=1213&top_left_x=511)
Figure 18: EMV's route choice on Hangzhou ${ }_{4 \times 4}$ with replaced primary (a) and secondary (b) agents.

Table 9 shows the results of these ablations on the Hangzhou ${ }_{4 \times 4}$ map. We observe that PressLight-style pressure yields a slightly larger $T_{\text {EMV }}$ but significantly increases the $T_{\text {avg }}$. Without secondary pre-emption agents, $T_{\text {EMV }}$ increases by 60\% since almost no "link reservation" happened. Moreover, without primary pre-emption agents, $T_{\text {EMV }}$ increases considerably, which again proves the importance of pre-emption. We can further confirm the importance of agent designs by inspecting the selected routes in the last two ablation studies. Fig. 18a and 18b shows routes selected by EMVLights after replacing secondary agents and primary agents with normal agents, respectively. Even though the routes are similar as that in Fig. 17c, much fewer emergency lanes are successfully formed. This failure of utilizing emergency capacity lead to the significant increase in EMV
travel time as shown in Table 9. As we can see from the routes, EMVs barely take advantage of emergency yielding during their trips.

### 6.3.2. Ablation study on policy exchanging

In multi-agent RL, fingerprint has been shown to stabilize training and enable faster convergence. In order to see how fingerprint affects training in EMVLight, we remove the fingerprint design, i.e., policy and value networks are changed from $\pi_{\theta_{i}}\left(a_{i}^{t} \mid s_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right)$ and $V_{\phi_{i}}\left(\tilde{s}_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right)$ to $\pi_{\theta_{i}}\left(a_{i}^{t} \mid s_{\mathcal{V}_{i}}^{t}\right)$ and $V_{\phi_{i}}\left(\tilde{s}_{\mathcal{V}_{i}}^{t}\right)$, respectively. Fig. 19 shows the influence of fingerprint on training. With fingerprint, the reward converges faster and suffers from less fluctuation, confirming the effectiveness of fingerprints, i.e. policy exchanging.

![](https://cdn.mathpix.com/cropped/e21122dd-a9a5-45d0-b3db-ced223fc6ec9-37.jpg?height=451&width=1212&top_left_y=1031&top_left_x=451)
Figure 19: Reward convergence with and without fingerprint. Experiments are conducted on Config 1 synthetic grid $_{5 \times 5}$.

## 7. Conclusion

In this paper, we introduced a decentralized reinforcement learning framework, EMVLight, to facilitate the efficient passage of EMVs and reduce traffic congestion at the same time. Leveraging the multi-agent A2C framework, agents incorporate dynamic routing and cooperatively control traffic signals to reduce EMV travel time and average travel time of non-EMVs. Our work considers the realistic settings of emergency capacitated road segments and traffic patterns before, during and after EMV passages. Extending Dijkstra's algorithm and embedding into the multi-class RL agent design, EMVLight fundamentally addresses the coupling challenge of EMV's dynamic routing and traffic signal control, filling the research gap on this particular task. Evaluated on both synthetic and real-world map, EMVLight shortens the EMV travel time and average travel time by up to 42.6\%
and 23.5\% respectively, comparing with existing methods from traditional and learning-based traffic signal control for EMV-related managements. Both quantitative and qualitative assessments on EMVLight, including its EMV navigation as well as pre-clear and restore traffic conditions under emergency state, have concluded that EMVLight is a promising control scheme for such task.

Non-trivial future directions for this study including, but not limited to, the followings. First, the interactions among vehicles, especially under emergency, are extremely complicated. As an effort to close the gap between simulation and reality, we are motivated to extend current ETA estimation model to capture more realistic traffic patterns with EMVs so that agents are more responsive in the field tests. Second, we are looking forward to navigating multiple EMVs simultaneously in the same traffic network. The reward design for pre-emption agents (imagine two or more EMVs appears within one intersection) is worth a technical and ethical discussion. Last but not least, as one of the RL applications in the field of transportation, our method has required a massive number of updated iterations, even in the simulated environments, to achieve the desirable result. How to learn efficiently so that our trail-and-error attempts would not bring catastrophic impacts on real traffic is a critical question for all ITS RL applications.

## CRediT authorship contribution statement

Haoran Su: Conceptualization, Investigation, Methodology, Visualization, Validation, Writing - original draft, Final approval of the version to be submitted, Yaofeng D. Zhong: Conceptualization, Investigation, Methodology, Validation, Writing - review \& editing, Final approval of the version to be submitted, Joseph Y.J. Chow: Conceptualization, Methodology, Supervision, Validation, Writing review \& editing, Final approval of the version to be submitted, Dey Biswadip: Conceptualization, Methodology, Validation, Writing - review \& editing, Final approval of the version to be submitted, Li Jin: Conceptualization, Methodology, Supervision, Validation, Writing - review \& editing, Final approval of the version to be submitted.

## Declaration of Competing Interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Acknowledgements

The authors are thankful to Amit Chakraborty for discussion on the conceptualization. This work was in part supported by Siemens Corporation, Technology, Dwight David Eisenhower Transportation Fellowship, C2SMART University Transportation Center, NSFC Project 62103260, SJTU UM Joint Institute, and J. Wu \& J. Sun Endowment Fund.. These supports are gratefully acknowledged, but imply no endorsement of the findings.

## References

[1] J. Berdowski, R. A. Berg, J. G. Tijssen, R. W. Koster, Global incidences of out-of-hospital cardiac arrest and survival rates: systematic review of 67 prospective studies, Resuscitation 81 (2010) 1479-1487.
[2] N. Analytics, End-to-end response times, https://www1.nyc.gov/site/ fdny/about/resources/data-and-analytics/end-to-end-response-times.page, 2021. URL: https://www1.nyc.gov/site/fdny/about/resources/data-andanalytics/end-to-end-response-times.page
[3] L. Lu, S. Wang, Literature review of analytical models on emergency vehicle service: Location, dispatching, routing and preemption control, in: 2019 IEEE Intelligent Transportation Systems Conference (ITSC), 2019, pp. 3031-3036. doi:10.1109/ITSC.2019.8916885.
[4] S. Humagain, R. Sinha, E. Lai, P. Ranjitkar, A systematic review of route optimisation and pre-emption methods for emergency vehicles, Transport reviews 40 (2020) 35-53.
[5] R. A. De Lorenzo, M. A. Eilers, Lights and siren: A review of emergency vehicle warning systems, Annals of emergency medicine 20 (1991) 1331-1335.
[6] P. Grant, The human factors associated with responding to emergency vehicles, Edith Cowan University Theses: Doctorates and Masters (2017).
[7] E. J. Nelson, D. Bullock, Impact of emergency vehicle preemption on signalized corridor operation: An evaluation, Transportation research record 1727 (2000) 1-11.

[8] X. Qin, A. M. Khan, Control strategies of traffic signal timing transition for emergency vehicle preemption, Transportation research part C: emerging technologies 25 (2012) 1-17.
[9] Y.-S. Huang, Y.-S. Weng, M. Zhou, Design of traffic safety control systems for emergency vehicle preemption using timed petri nets, IEEE Transactions on Intelligent Transportation Systems 16 (2015) 2113-2120.
[10] S. Coogan, M. Arcak, A compartmental model for traffic networks and its dynamical behavior, IEEE Transactions on Automatic Control 60 (2015) 2698-2703. doi:10.1109/TAC.2015.2411916.
[11] A. Haghani, Q. Tian, H. Hu, Simulation model for real-time emergency vehicle dispatching and routing, Transportation Research Record 1882 (2004) 176-183. URL: https://doi.org/10.3141/1882-21. doi:10.3141/1882-21. arXiv:https://doi.org/10.3141/1882-21.
[12] A. Haghani, H. Hu, Q. Tian, An optimization model for real-time emergency vehicle dispatching and routing, in: 82nd annual meeting of the Transportation Research Board, Washington, DC, Citeseer, 2003, p. 1.
[13] S. Panahi, M. Delavar, A gis-based dynamic shortest path determination in emergency vehicles, World applied sciences journal 3 (2008) 88-94.
[14] K. Shaaban, M. A. Khan, R. Hamila, M. Ghanim, A strategy for emergency vehicle preemption and route selection, Arabian Journal for Science and Engineering 44 (2019) 8905-8913.
[15] H. Hsiao, J. Chang, P. Simeonov, Preventing emergency vehicle crashes: status and challenges of human factors issues, Human factors 60 (2018) 1048-1072.
[16] H. Su, Y. D. Zhong, B. Dey, A. Chakraborty, Emvlight: A decentralized reinforcement learning framework for efficient passage of emergency vehicles, AAAI proceedings (2022). URL: https://arxiv.org/abs/2109.05429 doi:10.48550/ARXIV.2109.05429.
[17] J. Wang, W. Ma, X. Yang, Development of degree-of-priority based control strategy for emergency vehicle preemption operation, Discrete dynamics in nature and society 2013 (2013).

[18] H. Mu, Y. Song, L. Liu, Route-based signal preemption control of emergency vehicle, Journal of Control Science and Engineering 2018 (2018) 1-11. doi:10.1155/2018/1024382.
[19] L. Cheng, C. You, Hybrid non-linear dimensionality reduction method framework based on random projections, in: 2016 IEEE International Conference on Cloud Computing and Big Data Analysis (ICCCBDA), IEEE, 2016, pp. 43-48.
[20] L. Cheng, C. You, L. Chen, Identification of power line outages based on pmu measurements and sparse overcomplete representation, in: 2016 IEEE 17th International Conference on Information Reuse and Integration (IRI), IEEE, 2016, pp. 343-349.
[21] L. Cheng, C. You, Y. Guan, Random projections for non-linear dimensionality reduction, International Journal of Machine Learning and Computing 6 (2016) 220-225.
[22] L. Cheng, C. You, Y. Guan, Y. Yu, Body activity recognition using wearable sensors, in: 2017 Computing Conference, IEEE, 2017, pp. 756-765.
[23] C. You, G. Li, Y. Zhang, X. Zhang, H. Shan, M. Li, S. Ju, Z. Zhao, Z. Zhang, W. Cong, et al., CT super-resolution GAN constrained by the identical, residual, and cycle learning ensemble (gan-circle), IEEE Transactions on Medical Imaging 39 (2019) 188-203.
[24] C. You, L. Yang, Y. Zhang, G. Wang, Low-Dose CT via Deep CNN with Skip Connection and Network in Network, in: Developments in X-Ray Tomography XII, volume 11113, International Society for Optics and Photonics, 2019, p. 111131W.
[25] Q. Lyu, C. You, H. Shan, G. Wang, Super-resolution mri through deep learning, arXiv preprint arXiv:1810.06776 (2018).
[26] C. You, R. Zhao, F. Liu, S. Dong, S. Chinchali, U. Topcu, L. Staib, J. S. Duncan, Class-aware generative adversarial transformers for medical image segmentation, arXiv preprint arXiv:2201.10737 (2022).
[27] C. You, J. Yang, J. Chapiro, J. S. Duncan, Unsupervised wasserstein distance guided domain adaptation for 3d multi-domain liver segmentation, in:

Interpretable and Annotation-Efficient Learning for Medical Image Computing, Springer International Publishing, 2020, pp. 155-163.
[28] C. You, R. Zhao, L. Staib, J. S. Duncan, Momentum contrastive voxelwise representation learning for semi-supervised volumetric medical image segmentation, arXiv preprint arXiv:2105.07059 (2021).
[29] C. You, Y. Zhou, R. Zhao, L. Staib, J. S. Duncan, Simcvd: Simple contrastive voxel-wise representation distillation for semi-supervised medical image segmentation, IEEE Transactions on Medical Imaging (2022).
[30] I. Guha, S. A. Nadeem, C. You, X. Zhang, S. M. Levy, G. Wang, J. C. Torner, P. K. Saha, Deep learning based high-resolution reconstruction of trabecular bone microstructures from low-resolution ct scans using gancircle, in: Medical Imaging 2020: Biomedical Applications in Molecular, Structural, and Functional Imaging, volume 11317, International Society for Optics and Photonics, 2020, p. 113170U.
[31] C. You, N. Chen, F. Liu, S. Ge, X. Wu, Y. Zou, End-to-end spoken conversational question answering: Task, dataset and model, arXiv preprint arXiv:2204.14272 (2022).
[32] L. Yang, R. P. Ghosh, J. M. Franklin, S. Chen, C. You, R. R. Narayan, M. L. Melcher, J. T. Liphardt, Nuset: A deep learning tool for reliably separating and analyzing crowded cells, PLoS computational biology (2020).
[33] C. You, J. Xiang, K. Su, X. Zhang, S. Dong, J. Onofrey, L. Staib, J. S. Duncan, Incremental learning meets transfer learning: Application to multi-site prostate mri segmentation, arXiv preprint arXiv:2206.01369 (2022).
[34] C. You, W. Dai, L. Staib, J. S. Duncan, Bootstrapping semi-supervised medical image segmentation with anatomical-aware contrastive distillation, arXiv preprint arXiv:2206.02307 (2022).
[35] F. Liu, B. Yang, C. You, X. Wu, S. Ge, A. Woicik, S. Wang, Graph-ingraph network for automatic gene ontology description generation, arXiv preprint arXiv:2206.05311 (2022).
[36] C. You, L. Han, A. Feng, R. Zhao, H. Tang, W. Fan, Megan: Memory enhanced graph attention network for space-time video super-resolution, in: In Proceedings of WACV, 2021, pp. 301-318.

[37] H. Ma, Y. Huang, H. Tang, C. You, D. Kong, X. Xie, Sparse logits suffice to fail knowledge distillation, in: ICLR 2022 Workshop on PAIR, 2022, pp. 1301-1318.
[38] S. Sun, K. Han, D. Kong, C. You, X. Xie, Mirnf: Medical image registration via neural fields, arXiv preprint arXiv:2206.03111 (2022).
[39] H. Ma, T. Chen, T.-K. Hu, C. You, X. Xie, Z. Wang, Good students play big lottery better, arXiv preprint arXiv:2101.03255 (2021).
[40] H. Ma, T. Chen, T.-K. Hu, C. You, X. Xie, Z. Wang, Undistillable: Making a nasty teacher that cannot teach students, in: International Conference on Learning Representations (ICLR), 2021, pp. 633-643.
[41] E. Kwon, S. Kim, R. Betts, Route-based dynamic preemption of traffic signals for emergency vehicle operations, in: Transportation Research Board 82nd Annual MeetingTransportation Research Board, 2003, p. 1.
[42] A. Jotshi, Q. Gong, R. Batta, Dispatching and routing of emergency vehicles in disaster mitigation using data fusion, Socio-Economic Planning Sciences 43 (2009) 1-24. URL: http://www.sciencedirect. com/science/article/pii/S0038012108000165. doi:https://doi.org/10.1016/j.seps.2008.02.005.
[43] N. A. M. Nordin, Z. A. Zaharudin, M. A. Maasar, N. A. Nordin, Finding shortest path of the ambulance routing: Interface of a-star algorithm using c programming, in: 2012 IEEE Symposium on Humanities, Science and Engineering Research, IEEE, 2012, pp. 1569-1573.
[44] A. K. Ziliaskopoulos, H. S. Mahmassani, Time-dependent, shortest-path algorithm for real-time intelligent vehicle highway system applications, in: Transportation Research Record 1408, 1993, pp. 94-100.
[45] G. Musolino, A. Polimeni, C. Rindone, A. Vitetta, Travel time forecasting and dynamic routes design for emergency vehicles, Procedia-Social and Behavioral Sciences 87 (2013) 193-202.
[46] S. Koh, B. Zhou, H. Fang, P. Yang, Z. Yang, Q. Yang, L. Guan, Z. Ji, Realtime deep reinforcement learning based vehicle navigation, Applied Soft Computing 96 (2020) 106694.

[47] E. D. Miller-Hooks, H. S. Mahmassani, Least expected time paths in stochastic, time-varying transportation networks, Transportation science 34 (2000) 198-215.
[48] S. Gao, I. Chabini, Optimal routing policy problems in stochastic timedependent networks, Transportation Research Part B: Methodological 40 (2006) 93-122.
[49] S. Kim, M. E. Lewis, C. C. White, Optimal vehicle routing with realtime traffic information, IEEE Transactions on Intelligent Transportation Systems 6 (2005) 178-188.
[50] Y. Fan, R. Kalaba, J. Moore Ii, Shortest paths in stochastic networks with correlated link costs, Computers \& Mathematics with Applications 49 (2005) 1549-1564.
[51] L. Yang, X. Zhou, Constraint reformulation and a lagrangian relaxationbased solution algorithm for a least expected time path problem, Transportation Research Part B: Methodological 59 (2014) 22-44.
[52] H. Huang, S. Gao, Optimal paths in dynamic networks with dependent random link travel times, Transportation Research Part B: Methodological 46 (2012) 579-598.
[53] S. Gao, H. Huang, Real-time traveler information for optimal adaptive routing in stochastic time-dependent networks, Transportation Research Part C: Emerging Technologies 21 (2012) 196-213.
[54] S. Samaranayake, S. Blandin, A. Bayen, A tractable class of algorithms for reliable routing in stochastic networks, Transportation Research Part C: Emerging Technologies 20 (2012) 199-217.
[55] L. Cheng, C. You, Analysis of tuition growth rates based on clustering and regression models, International Journal of Data Mining \& Knowledge Management Process (2016).
[56] L. Cheng, C. You, Analysis of rising tuition rates in the united states based on clustering analysis and regression models, in: Computer Science Conference Proceedings in Computer Science \& Information Technology, 2016, pp. 127-144.

[57] G. Li, S. Luo, C. You, M. Getzin, L. Zheng, G. Wang, N. Gu, A novel calibration method incorporating nonlinear optimization and ball-bearing markers for cone-beam ct with a parameterized trajectory, Medical physics 46 (2019) 152-164.
[58] C. You, Q. Wang, C. Sun, sbilsan: Stacked bidirectional self-attention lstm network for anomaly detection and diagnosis from system logs, in: Proceedings of SAI Intelligent Systems Conference, Springer, 2021, pp. 777-793.
[59] N. Chen, C. You, Y. Zou, Self-supervised dialogue learning for spoken conversational question answering, In Proceedings of Interspeech (2021).
[60] Y. M. Nie, X. Wu, T. Homem-de Mello, Optimal path problems with second-order stochastic dominance constraints, Networks and Spatial Economics 12 (2012) 561-587.
[61] C. You, Q. Yang, L. Gjesteby, G. Li, S. Ju, Z. Zhang, Z. Zhao, Y. Zhang, W. Cong, G. Wang, et al., Structurally-sensitive multi-scale deep neural network for low-dose CT denoising, IEEE Access 6 (2018) 41839-41855.
[62] Q. Lyu, C. You, H. Shan, Y. Zhang, G. Wang, Super-resolution mri and ct through gan-circle, in: Developments in X-ray tomography XII, volume 11113, International Society for Optics and Photonics, 2019, p. 111130X.
[63] B. W. Thomas, C. C. White III, The dynamic shortest path problem with anticipation, European journal of operational research 176 (2007) 836-854.
[64] L. Bieker-Walz, M. Behrisch, Modelling green waves for emergency vehicles using connected traffic data, EPiC Series in Computing 62 (2019) 1-11.
[65] M. Asaduzzaman, K. Vidyasankar, A priority algorithm to control the traffic signal for emergency vehicles, in: 2017 IEEE 86th Vehicular Technology Conference (VTC-Fall), 2017, pp. 1-7. doi:10.1109/VTCFall.2017.8288364.
[66] J. Wu, B. Kulcsár, S. Ahn, X. Qu, Emergency vehicle lane pre-clearing: from microscopic cooperation to routing decision making, Transportation research part B: methodological 141 (2020) 223-239.

[67] M. Hosseinzadeh, B. Sinopoli, I. Kolmanovsky, S. Baruah, Mpc-based emergency vehicle-centered multi-intersection traffic control, IEEE Transactions on Control Systems Technology (2022).
[68] N. Chen, F. Liu, C. You, P. Zhou, Y. Zou, Adaptive bi-directional attention: Exploring multi-granularity representations for machine reading comprehension, in: In Proceedings of ICASSP, IEEE, 2021, pp. 7833-7837.
[69] C. You, N. Chen, F. Liu, D. Yang, Y. Zou, Towards data distillation for end-to-end spoken conversational question answering, arXiv preprint arXiv:2010.08923 (2020).
[70] C. You, N. Chen, Y. Zou, Mrd-net: Multi-modal residual knowledge distillation for spoken question answering, in: In Proceedings of IJCAI, 2021, pp. 43-48.
[71] C. You, N. Chen, Y. Zou, Self-supervised contrastive cross-modality representation learning for spoken question answering, in: In Findings of EMNLP, 2021, pp. 143-148.
[72] F. Liu, C. You, X. Wu, S. Ge, S. Wang, X. Sun, Auto-encoding knowledge graph for unsupervised medical report generation, in: In Proceedings of NeurIPS, 2021, pp. 201-218.
[73] F. Liu, X. Wu, C. You, S. Ge, Y. Zou, X. Sun, Aligning source visual and target language domains for unpaired video captioning, IEEE Transactions on Pattern Analysis and Machine Intelligence (2021).
[74] W. Xu, P. Zhou, C. You, Y. Zou, Semantic transportation prototypical network for few-shot intent detection, in: In Proceedings of Interspeech, 2021, pp. 251-255.
[75] C. You, N. Chen, Y. Zou, Contextualized attention-based knowledge transfer for spoken conversational question answering, In Proceedings of Interspeech (2020) 3211-3215.
[76] C. You, N. Chen, Y. Zou, Knowledge distillation for improved accuracy in spoken question answering, in: In Proceedings of ICASSP, IEEE, 2021, pp. 7793-7797.

[77] B. Abdulhai, R. Pringle, G. J. Karakoulas, Reinforcement learning for true adaptive traffic signal control, Journal of Transportation Engineering 129 (2003) 278-285.
[78] L. Prashanth, S. Bhatnagar, Reinforcement learning with function approximation for traffic signal control, IEEE Transactions on Intelligent Transportation Systems 12 (2010) 412-421.
[79] S. El-Tantawy, B. Abdulhai, H. Abdelgawad, Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto, IEEE Transactions on Intelligent Transportation Systems 14 (2013) 1140-1150.
[80] E. Van der Pol, F. A. Oliehoek, Coordinated deep reinforcement learners for traffic light control, Proceedings of Learning, Inference and Control of Multi-Agent Systems (at NIPS 2016) (2016).
[81] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, Z. Li, Colight: Learning network-level cooperation for traffic signal control, in: Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1913-1922.
[82] G. Zheng, Y. Xiong, X. Zang, J. Feng, H. Wei, H. Zhang, Y. Li, K. Xu, Z. Li, Learning phase competition for traffic signal control, in: Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1963-1972.
[83] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, Z. Li, Presslight: Learning max pressure control to coordinate traffic signals in arterial network, in: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 1290-1298.
[84] P. Varaiya, Max pressure control of a network of signalized intersections, Transportation Research Part C: Emerging Technologies 36 (2013) 177-195.
[85] L. Li, S. E. Jabari, Position weighted backpressure intersection control for urban networks, Transportation Research Part B: Methodological 128 (2019) 435-461. URL: https://www.sciencedirect.com/

science/article/pii/S0191261518307896. doi:https://doi.org/10. 1016/j.trb.2019.08.005.
[86] M. W. Levin, J. Hu, M. Odell, Max-pressure signal control with cyclical phase structure, Transportation Research Part C: Emerging Technologies 120 (2020) 102828. URL: https://www.sciencedirect.com/science/article/pii/S0968090X20307324. doi:https://doi.org/10.1016/j.trc.2020.102828.
[87] X. Wang, Y. Yin, Y. Feng, H. X. Liu, Learning the max pressure control for urban traffic networks considering the phase switching loss, Transportation Research Part C: Emerging Technologies 140 (2022) 103670. URL: https://www.sciencedirect.com/science/ article/pii/S0968090X22001139. doi:https://doi.org/10.1016/j.trc.2022.103670.
[88] D. A. Lazar, S. Coogan, R. Pedarsani, Routing for traffic networks with mixed autonomy, IEEE Transactions on Automatic Control 66 (2021) 2664-2676. doi:10.1109/TAC.2020.3020059.
[89] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, Z. Li, Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control, Proceedings of the AAAI Conference on Artificial Intelligence 34 (2020) 3414-3421. URL: https://ojs.aaai. org/index.php/AAAI/article/view/5744. doi:10.1609/aaai.v34i04.5744.
[90] X. Zang, H. Yao, G. Zheng, N. Xu, K. Xu, Z. Li, Metalight: Value-based meta-reinforcement learning for traffic signal control, Proceedings of the AAAI Conference on Artificial Intelligence 34 (2020) 1153-1160.
[91] M. Aslani, M. S. Mesgari, M. Wiering, Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disruption events, Transportation Research Part C: Emerging Technologies 85 (2017) 732-752.
[92] B. Xu, Y. Wang, Z. Wang, H. Jia, Z. Lu, Hierarchically and cooperatively learning traffic signal control, in: Proceedings of the AAAI Conference on Artificial Intelligence, volume 35, 2021, pp. 669-677.

[93] T. Chu, J. Wang, L. Codecà, Z. Li, Multi-agent deep reinforcement learning for large-scale traffic signal control, IEEE Transactions on Intelligent Transportation Systems (2019).
[94] J. Ma, F. Wu, Feudal multi-agent deep reinforcement learning for traffic signal control, in: Proceedings of the 19th International Conference on Autonomous Agents and Multiagent Systems (AAMAS), Auckland, New Zealand, 2020, pp. 816-824.
[95] Z. Mo, W. Li, Y. Fu, K. Ruan, X. Di, Cvlight: Decentralized learning for adaptive traffic signal control with connected vehicles, Transportation Research Part C: Emerging Technologies 141 (2022) 103728. URL: https://www.sciencedirect.com/science/ article/pii/S0968090X22001644. doi:https://doi.org/10.1016/j.trc.2022.103728.
[96] M. Noaeen, A. Naik, L. Goodman, J. Crebo, T. Abrar, Z. S. H. Abad, A. L. Bazzan, B. Far, Reinforcement learning in urban network traffic signal control: A systematic literature review, Expert Systems with Applications 199 (2022) 116830. URL: https://www.sciencedirect. com/science/article/pii/S0957417422002858 doi:https://doi.org/10.1016/j.eswa.2022.116830.
[97] H. Wei, G. Zheng, V. Gayah, Z. Li, A survey on traffic signal control methods, arXiv preprint arXiv:1904.08117 (2019).
[98] J. LeBrun, C.-N. Chuah, D. Ghosal, M. Zhang, Knowledge-based opportunistic forwarding in vehicular wireless ad hoc networks, in: 2005 IEEE 61st Vehicular Technology Conference, volume 4, 2005, pp. 2289-2293 Vol. 4. doi:10.1109/VETECS.2005.1543743.
[99] A. Agarwal, P. Paruchuri, V2v communication for analysis of lane level dynamics for better ev traversal, in: arXiv.org, 2016, p. 0. doi:10.1109/IVS. 2016.7535412 .
[100] I. Ismath, T. Samarasinghe, D. Dias, M. Wimalarathna, W. Rasanga, N. Jayaweera, Y. Nugera, Emergency vehicle traversal using dsrc/wave based vehicular communication, in: 2019 IEEE Intelligent Vehicles Symposium (IV), 2019, pp. 1981-1986. doi:10.1109/IVS.2019.8813981.

[101] G. J. Hannoun, P. Murray-Tuite, K. Heaslip, T. Chantem, Facilitating emergency response vehicles' movement through a road segment in a connected vehicle environment, IEEE Transactions on Intelligent Transportation Systems 20 (2019) 3546-3557. doi:10.1109/TITS. 2018.2877758.
[102] G. J. Hannoun, P. Murray-Tuite, K. Heaslip, T. Chantem, Sequential optimization of an emergency response vehicle's intra-link movement in a partially connected vehicle environment, Transportation Research Record 0 (0) 03611981211017914. URL: https://doi.org/10.1177/03611981211017914. doi:10.1177/03611981211017914.arXiv:https://doi.org/10.1177/03611981211017914.
[103] H. Su, K. Shi, J. Y. J. Chow, L. Jin, Dynamic queue-jump lane for emergency vehicles under partially connected settings: A multi-agent deep reinforcement learning approach, 2021. arXiv:2003.01025.
[104] D. F. H. Administration, Use of freeway shoulders for travel - guide for planning, evaluating, and designing part-time shoulder use as a traffic management strategy, https://ops.fhwa.dot.gov/publications/fhwahop15023/ch1.htm, 2020. Accessed: 2022-04-27.
[105] J. Ma, J. Hu, D. K. Hale, J. Bared, Dynamic hard shoulder running for traffic incident management, Transportation Research Record 2554 (2016) 120-128. URL: https://doi.org/10.3141/2554-13. doi:10.3141/2554-13. arXiv:https://doi.org/10.3141/2554-13.
[106] L. Adacher, G. Oliva, F. Pascucci, Decentralized route guidance architectures with user preferences in urban transportation networks, Procedia - Social and Behavioral Sciences 111 (2014) 1054-1062. URL: https://www.sciencedirect.com/science/article/pii/S1877042814001414. doi:https://doi.org/10.1016/j.sbspro.2014.01.140, transportation: Can we do more with less resources? - 16th Meeting of the Euro Working Group on Transportation - Porto 2013.
[107] Y. Chen, M. G. H. Bell, D. Wang, K. Bogenberger, Riskaverse time-dependent route guidance by constrained dynamic a* search in decentralized system architecture, Transportation Research Record 1944 (2006) 51-57. URL: https://doi.org/10.1177/ 0361198106194400107 doi:10.1177/0361198106194400107.arXiv:https://doi.org/10.1177/0361198106194400107.

[108] Y. He, Z. Liu, J. Shi, Y. Wang, J. Zhang, J. Liu, K-shortest-path-based evacuation routing with police resource allocation in city transportation networks, PLOS ONE 10 (2015) 1-23. URL: https://doi.org/10.1371/journal. pone.0131962. doi:10.1371/journal.pone.0131962.
[109] P. Johnson, D. Nguyen, M. Ng, Large-scale network partitioning for decentralized traffic management and other transportation applications, Journal of Intelligent Transportation Systems 20 (2016) 461-473. URL: https://www.sciencedirect.com/science/article/pii/S1547245022000767 doi:https://doi.org/10.1080/15472450.2016.1151792.
[110] A. Mostafizi, C. Koll, H. Wang, A decentralized and coordinated routing algorithm for connected and autonomous vehicles, IEEE Transactions on Intelligent Transportation Systems (2021) 1-13. doi:10.1109/TITS. 2021.3105057.
[111] M. Fredman, R. Tarjan, Fibonacci heaps and their uses in improved network optimization algorithms, in: 25th Annual Symposium onFoundations of Computer Science, 1984., 1984, pp. 338-346. doi:10.1109/SFCS. 1984.715934.
[112] J. Gajda, R. Sroka, M. Stencel, A. Wajda, T. Zeglen, A vehicle classification based on inductive loop detectors, in: IMTC 2001. Proceedings of the 18th IEEE Instrumentation and Measurement Technology Conference. Rediscovering Measurement in the Age of Informatics, volume 1, IEEE, 2001, pp. 460-464.
[113] A. Buchenscheit, F. Schaub, F. Kargl, M. Weber, A vanet-based emergency vehicle warning system, in: 2009 IEEE Vehicular Networking Conference (VNC), IEEE, 2009, pp. 1-8.
[114] Y. Wang, Z. Wu, X. Yang, L. Huang, Design and implementation of an emergency vehicle signal preemption system based on cooperative vehicleinfrastructure technology, Advances in Mechanical Engineering 5 (2013) 834976.
[115] H. Noori, L. Fu, S. Shiravi, A connected vehicle based traffic signal control strategy for emergency vehicle preemption, in: Transportation Research Board 95th Annual Meeting, 2016, pp. 16-6763.
[116] J. Foerster, N. Nardelli, G. Farquhar, T. Afouras, P. H. Torr, P. Kohli, S. Whiteson, Stabilising experience replay for deep multi-agent reinforcement learning, in: International conference on machine learning, PMLR, 2017, pp. 1146-1155.
[117] P. A. Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner, E. Wießner, Microscopic traffic simulation using sumo, in: 2018 21st International Conference on Intelligent Transportation Systems (ITSC), IEEE, 2018, pp. 2575-2582.
[118] F. Corman, A. D'Ariano, D. Pacciarelli, M. Pranzo, Evaluation of green wave policy in real-time railway traffic management, Transportation Research Part C: Emerging Technologies 17 (2009) 607-616.
[119] R. P. Roess, E. S. Prassas, W. R. McShane, Traffic engineering, Pearson/Prentice Hall, 2004.

## Appendices

Appendix A. Implementation Details
MDP time step. Although MDP step length can be arbitrarily small enough for optimality, traffic signal phases should be maintained a minimum amount of time so that vehicles and pedestrians can safely cross the intersections. To avoid rapid switching between the phases, we set our MDP time step length to be 5 seconds.

Implementation details for Non-emergency-capacitated/Emergency capacitated Synthetic Grid ${ }_{5 \times 5}$

- dimension of $s_{\mathcal{V}_{i}}^{t}: 5 \times(8+8+4+2)=110$
- dimension of $\tilde{s}_{\mathcal{V}_{i}}^{t}: 5 \times(8+8+4+2)=110$
- dimension of $\pi_{\mathcal{N}_{i}}^{t-1}: 4 \times 8=32$
- Policy network $\pi_{\theta_{i}}\left(a_{i}^{t} \mid s_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right)$ : concat $[110 \xrightarrow{\text { FC }} 128$ ReLu, $32 \xrightarrow{\text { FC }} 64$ ReLu $]$ → 64LSTM $\xrightarrow{\mathrm{FC}}$ 8Softmax
- Value network $V_{\phi_{i}}\left(\tilde{s}_{\mathcal{V}_{i}}^{t}, \pi_{\mathcal{N}_{i}}^{t-1}\right)$ : concat $[110 \xrightarrow{\text { FC }} 128$ ReLu, $32 \xrightarrow{\text { FC }} 64$ ReLu $]$ $\rightarrow 64$ LSTM $\xrightarrow{\mathrm{FC}} 1$ Linear
- Each link is $200 m$. The free flow speed of the EMV is $12 m / s$ and the free flow speed for non-EMVs is $6 m / s$.
- Temporal discount factor $\gamma$ is 0.99 and spatial discount factor $\alpha$ is 0.90.
- Initial learning rates $\eta_{\phi}$ and $\eta_{\theta}$ are both 1e-3 and they decay linearly. Adam optimizer is used.
- MDP step length $\Delta t=5 s$ and for secondary pre-emption reward weight $\beta$ is 0.5.
- Regularization coefficient is 0.01.

Implementation details for Manhattan ${ }_{16 \times 3}$ The implementation is similar to the synthetic network implementation, with the following differences:

- Initial learning rates $\eta_{\phi}$ and $\eta_{\theta}$ are both 5e-4.

- Since the avenues and streets are both one-directional, the number of actions of each agent are adjusted accordingly.
- Avenues and streets length are based on real Manhattan block size with each block of $80 m \times 274 m$.

Implementation details for Hangzhou ${ }_{4 \times 4}$ The implementation is similar to the synthetic network implementation, with the following differences:

- Initial learning rates $\eta_{\phi}$ and $\eta_{\theta}$ are both 5e-4.
- Streets length are based on real map of Hangzhou Gudang district.

## Appendix B. Hyperparameters

We provide the the choice of hyper-parameters for RL-based methods in Ta-ble.B.10.

| Hyper-parameters | CDRL | PL | CL | EMVLight |
| :--- | :--- | :--- | :--- | :--- |
| temporal discount | 0.99 |  |  |  |
| batch size | 32 | 128 | 128 | 128 |
| buffer size | 1e5 | 1e4 | 1e4 | 1e4 |
| sample size | 2048 | 1000 | 1000 | 1000 |
| $\eta$ and decay | 0.5\&0.975 | 0.8\&0.95 | 0.8\&0.95 | 0.8\&0.95 |
| optimizer | Adam | RMSprop | RMSprop | Adam |
| Learning rate | 0.00025 | $1 \mathrm{e}-3$ | 1e-3 | $1 \mathrm{e}-3$ |
| \# Conv layers | 1 | - | 3 | - |
| \# MLP layers | 1 | 4 | 3 | 1 |
| \# MLP units | $(168,168)$ | $(32,32)$ | $(32,32)$ | $(192,1)$ |
| MLP Activation | ReLU |  |  |  |
| Initialization | Random Normal |  |  |  |
| step length $\Delta T$ | 5 seconds |  |  |  |

Table B.10: Hyper-parameters selected for RL-based methods.


[^0]:    *Corresponding author
    Email address: li.jin@sjtu.edu.cn (Li Jin)
    ${ }^{1}$ Equal contribution

[^1]:    ${ }^{2}$ https://traffic-signal-control.github.io/

[^2]:    ${ }^{3}$ Our implementation of A* search employs a Manhattan distance as the heuristic function.

