# Learning to Help Emergency Vehicles Arrive Faster: A Cooperative Vehicle-Road Scheduling Approach 

Lige Ding, Dong Zhao, Zhaofeng Wang, Guang Wang, Chang Tan, Lei Fan and Huadong Ma, Fellow, IEEE


#### Abstract

The ever-increasing heavy traffic congestion potentially impedes the accessibility of emergency vehicles (EVs), resulting in detrimental impacts on critical services and even safety of people's lives. Hence, it is significant to propose an efficient scheduling approach to help EVs arrive faster. Existing vehicle-centric scheduling approaches aim to recommend the optimal paths for EVs based on the current traffic status while the road-centric scheduling approaches aim to improve the traffic condition and assign a higher priority for EVs to pass an intersection. With the intuition that real-time vehicle-road information interaction and strategy coordination can bring more benefits, we propose LEVID, a LEarning-based cooperative Vehlcle-roaD scheduling approach including a real-time route planning module and a collaborative traffic signal control module, which interact with each other and make decisions iteratively. The real-time route planning module adapts the artificial potential field method to address the real-time changes of traffic signals and avoid falling into a local optimum. The collaborative traffic signal control module leverages a graph attention reinforcement learning framework to extract the latent features of different intersections and abstract their interplay to learn cooperative policies. Extensive experiments based on multiple real-world datasets show that our approach outperforms the state-of-the-art baselines.


Index Terms-cooperative vehicle-infrastructure system, emergency vehicles, deep reinforcement learning, route planning

## 1 Introduction

With the continual growth of population and vehicles in cities, we have been facing increasingly serious traffic congestion. Heavy traffic congestion not only causes extra air pollution and energy/time waste, but also potentially impedes the accessibility of Emergency Vehicles (EVs), such as ambulances, fire engines and police cars, when facing unexpected accidents, resulting in detrimental impacts on critical services and even safety of people's lives. In medical emergencies such as cardiac arrest, every one-minute delay causes mortality rate to increase by 1\% and imposes additional \$1542 medical cost in USA [1]. The building fires typically grow by 20\% per minute, causing an average \$4000 of additional damages [1]. Therefore, it is of great significance to design an efficient scheduling approach to help EVs arrive faster, especially in congested traffic conditions.

Different from Ordinary Vehicles (OVs), EVs may be exempted from some conventional road rules, such as driving through an intersection when the traffic light is red, or exceeding the speed limit. Nevertheless, EVs may still be obstructed by numerous OVs on roads with a heavy traffic. To address this issue, one research line resorts to

- L. Ding, D. Zhao, Z. Wang and H. Ma are with Beijing Key Laboratory of Intelligent Telecommunication Software and Multimedia, School of Computer Science, Beijing University of Posts and Telecommunications, Beijing 100876, China.
E-mail:\{dinglige, dzhao, wangzhaofeng, mhd\}@bupt.edu.cn
- G. Wang is with Institute for Data, Systems, and Society, Massachusetts Institute of Technology, Cambridge 02139, USA.
E-mail:guangw@mit.edu
- C. Tan and L. Fan are with iFLYTEK Research, IFLYTEK Co., Ltd, Hefei, Anhui 230088, China.
E-mail:\{changtan2, leifan\}@iflytek.com

Recent years have witnessed the great advance in Cooperative Vehicle-Infrastructure Systems (CVIS), wherein the sensing infrastructure (e.g., cameras, GPS) monitors traffic conditions and vehicles' locations in real time, and the communication infrastructure enables vehicles and road infrastructure to exchange real-time information [17]. It provides a new opportunity to design a cooperative vehicle-road scheduling approach. Along this research line, we aim to dynamically optimize the route and concomitantly coordinate the traffic signals along the dynamically updated path for better handling the dynamic traffic flow. However, it is a very challenging task as the route planning and traffic signal
control have complex interactions as follows:

- Impact of frequently changing traffic signals on realtime route planning. The real-time route planning needs to consider not only dynamic traffic flows over the road network but also frequently changing traffic signals. Some cost-centric approaches [18]-|20| are able to address dynamic traffic flows by a stochastic graph based on historical data. However, the traffic signal changes are so frequent (minute-level) that it is hard to accurately predict the travel time costs of different routes with only historical data.
- Collaborative traffic signal control based on dynamic routing. Firstly, the dynamic route planning causes different intersections to become upstream and downstream intersections of EVs, which has different influences on EVs according to the Kinenmatic-wave theory [21]. It is significant but difficult to extract the latent features and dynamic influences of these intersections. Secondly, multiple traffic lights should learn to cooperate with each other to balance the traffic demands of both EVs and OVs. The joint optimization may lead to the scale expansion of the problem and increase the computational complexity. Although extensive studies focus on traffic signal control for OVs, they cannot well handle our problem [22]-[24].

To this end, we propose LEVID, a LEarning-based cooperative VehIcle-roaD scheduling approach, consisting of a real-time route planning module and a collaborative traffic signal control module, which influence each other and make decisions iteratively. The real-time route planning module adapts the artificial potential field method to address the real-time changes of traffic signals and avoid falling into a local optimum by considering the long-term cumulative benefit of a route. The traffic signal control module leverages a graph attention reinforcement learning framework, which models the traffic environment as a dynamic directed graph to present the influences of dynamic routes and increase the receptive field of each agent (traffic signal controller). By employing the multi-head attention as relation kernel, this framework is able to extract the latent features of different intersections and abstract their interplay to learn cooperative policies. Meanwhile, the asynchronous parametersharing method is adopted to reduce the computational complexity. Specifically, our contributions are three-fold as follows:

- We investigate the cooperative vehicle-road scheduling paradigm for helping EVs arrive faster. To the best of our knowledge, this is the first work to simultaneously optimize the route planning and traffic signal control in real time (Sect. 2. Sect. 3).
- We propose the LEVID approach, which considers the long-term cumulative benefit of a dynamically planned route and leverages graph attention reinforcement learning for better cooperation between neighboring intersections (Sect. 4).
- We evaluate our LEVID using both synthetic and realworld datasets from multiple cities. Experimental results demonstrate that our approach greatly reduces the average travel time for both EVs and OVs than the state-ofthe-art baselines (Sect. 5).

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-02.jpg?height=552&width=838&top_left_y=170&top_left_x=1134)
Fig. 1. The architecture of a CVIS.

## 2 Motivation

In this section, we first introduce the supporting devices and technologies of a CVIS, which provides opportunities for designing effective scheduling approaches. Second, we point out the defects of the existing approaches from two separated perspectives, i.e., traffic signal control and route planning, which motivates us to design a cooperative vehicle-road scheduling approach LEVID for sufficiently leveraging the ability of a CVIS.

CVIS. Fig. 1 shows the architecture of a CVIS, which consists of EVs, road infrastructure and a control center. On the EV side, a GPS module is used to collect real-time locations of an EV; a communication module is used to interact with the road infrastructure via Vehicle-to-Roadside (V2R) and Roadside-to-Vehicle (R2V) communications according to the Dedicated Short Range Communication (DSRC) standard, and also interact with the control center via the cellular communications (e.g., 4G/5G). On the road infrastructure side, traffic cameras and traffic signal controllers have been widely deployed on major roads of many cities. For example, there are over 3,000 major intersections in the urban area of Hefei city, China, of which 1,338 intersections have traffic signal controllers that can be adjusted by the control center, and there are 14,967 traffic cameras deployed at intersections and other locations such as entrances/exits of expressways and key locations along arterial roads, as partly shown in Fig. 2. The trajectories of all the vehicles are recorded when they pass through cameras, and can be extracted by the advanced vehicle identification technologies [25]. The traffic volume can also be obtained by counting the number of vehicles passing through intersections. Finally, the control center can obtain real-time locations of EVs and traffic conditions from the road infrastructure; in turn, it can provide a driving plan to the EV and determine a traffic control strategy to the traffic signal controller.

Traffic signal control. GreenWave [14] is the most commonly used traffic signal control approach, which allows all the traffic lights in the route to turn green so that EVs can pass intersections continuously along the emergency corridor. The "green wave" is achieved by signal coordination setting. However, if there is a traffic jam on one road segment, the signal offset time between intersections will be changed such that EVs cannot pass intersections continuously. In other words, GreenWave cannot handle a

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-03.jpg?height=294&width=533&top_left_y=157&top_left_x=172)
Fig. 2. Distribution of cameras (denoted by white dots) and traffic signal controllers (denoted by red dots).

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-03.jpg?height=296&width=284&top_left_y=155&top_left_x=748)
Fig. 3. Three candidate routes with the given origin and destination in Hefei city.

dynamic and heavy traffic flow well. To address this issue, we are working with the traffic police department in Hefei city to improve the GreenWave. More specifically, since the real-time locations of an EV are available, we can adjust the traffic signal to turn green automatically whenever the distance between EV and intersection is less than a certain threshold. Nevertheless, it is still a non-trivial task to determine a proper threshold. If the threshold is too large, it may cause the vehicles in the opposite direction to be blocked for a long time. Conversely, if the threshold is too small, it may fail to clear the way for the EV at an congested intersection. To analyze this phenomenon, we collect the trajectory data of 5,448 vehicles from traffic cameras during 9-11 a.m. on one working day in a region of Hefei city (Fig. 3). We simulate the movement of an EV through an intersection. When the threshold is set as $500 m$ for an intersection with a low traffic pressure, the traffic flow in the opposite direction has to wait for extra 32 seconds. When the threshold is set as $200 m$ for an intersection with a heavy traffic pressure, the EV is blocked by queuing vehicles at the intersection for about 47 seconds. This phenomenon motivates us to design a more effective approach from two perspectives: 1) utilize a learning-based traffic signal control strategy instead of a rule-based strategy, and 2) integrate it with a route planning strategy to further reduce the waiting time at intersections with a heavy traffic.

Route planning. To preliminarily demonstrate the importance of route planning, we generate an EV to move along different routes by data-driven simulations. As shown in Fig. 3, given the same origin and destination, if the EV moves along Route 1 with the shortest distance, the travel time is 236.7s; if it moves along Route 2 with the least congestion, the travel time would be $214.9 s$; whereas, when we further consider the real-time status of traffic signals into account, Route 3 is the best choice with the travel time of $198.5 s$, as the phase in the east-west direction is allowed and the left-turn phase is forbidden at Intersection A. It implies the significance of considering both traffic conditions and changes of traffic signals for route planning.

## 3 Problem Formulation

Definition 1 (Road Network). The road network is defined as a directed graph $G=(V, E)$, where $V=\left\{v_{1}, v_{2}, \cdots, v_{I}\right\}$ is the set of nodes (i.e., intersections) and $E$ is the set of edges (i.e., road segments). An edge $e_{i, j} \in E$ represents a directed road segment from intersection $v_{i}$ to intersection $v_{j}$.

Definition 2 (Route). A route $R$ connects the origin location $v_{o}$ and the destination location $v_{d}$ with an ordered sequence of

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-03.jpg?height=554&width=793&top_left_y=170&top_left_x=1113)
Fig. 4. Illustration of an intersection with eight mutually exclusive phases. In this case, phase \#4 is activated to allow the S-Left and N-left traffic movements.
intersections, i.e., $R: v_{o} \rightarrow v_{1} \rightarrow \cdots \rightarrow v_{i} \rightarrow \cdots \rightarrow v_{d}$, where each pair of consecutive locations corresponds to a road segment $e_{i, i+1}$.

Definition 3 (Incoming/Outgoing Lanes and Traffic Movement). For a specific intersection, we define that (i) a lane where vehicles enter the intersection is called as an incoming lane; (ii) a lane where vehicles leave the intersection is called as an outgoing lane; (iii) the traffic traveling across the intersection from an incoming lane $l$ to an outgoing lane $l^{\prime}$ is called as a traffic movement, denoted by ( $l, l^{\prime}$ ). Each road segment contains one or multiple lanes. The sets of incoming lanes and outgoing lanes are denoted by $L_{\text {in }}$ and $L_{\text {out }}$.

Definition 4 (Movement Signal and Phase). A movement signal $g\left(l, l^{\prime}\right)$ is defined based on the corresponding traffic movement $\left(l, l^{\prime}\right)$. Specifically, $g\left(l, l^{\prime}\right)=1$ indicates that the green light is on for movement ( $l, l^{\prime}$ ), and $g\left(l, l^{\prime}\right)=0$ indicates that the red light is on for movement ( $l, l^{\prime}$ ). A phase is defined as a combination of the legal green movement signals, denoted by $p=\left\{\left(l, l^{\prime}\right) \mid g\left(l, l^{\prime}\right)=1\right\}$, where $l \in L_{\text {in }}$ and $l^{\prime} \in L_{\text {out }}$.

Fig. 4 illustrates a typical intersection with twelve incoming lanes and twelve outgoing lanes. Correspondingly, there are eight movement signals (red and green dots around the intersection) for controlling traffic movements: E-Straight (Go Straight from East), W-Straight, S-Straight, N-Straight, E-Left (Turn Left from East), W-Left, S-Left, and N-Left. Four right-turn signals are omitted as the traffics on the right-turn lanes are always allowed in the real world. Furthermore, there are eight mutually exclusive phases, each of which is a combination of two traffic movements. In this example, the phase \#4 is activated, indicating that the traffics on the left-turn lanes from south and north are allowed to turn left.

Definition 5 (Travel time). Given a route $R$ of an EV, its travel time $T$ consists of the driving time $T_{e}$ on each road segment $e \in R$ and the waiting time $T_{v}$ at each intersection $v \in R$ to wait for the existing queued OVs to pass through the intersection. Note that, although an EV may be exempted from some conventional road rules, such as driving through an intersection when the traffic light is red, or exceeding the speed limit, it may still be obstructed by OVs on roads with a heavy traffic. We denote the travel time of one EV by:

$$
T(R)=\sum_{e \in R} T_{e}+\sum_{v \in R} T_{v} .
$$

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-04.jpg?height=711&width=1729&top_left_y=150&top_left_x=198)
Fig. 5. Framework of LEVID

Problem Statement. Given the origin location $v_{o}$ and the destination location $v_{d}$ of an EV and the dynamic traffic condition $C_{t}$ at each time step $t$, a real-time route planning strategy $\varphi_{1}$ is utilized to determine a driving route $R$. Meanwhile, given the observation $o_{i}^{t}$, such as vehicle distribution and current traffic signal phase, of each intersection $v_{i}$ at each time step $t$, a collaborative traffic signal control strategy $\varphi_{2}$ is utilized to choose a control action (i.e., which phase to set). The objective of this work is expressed as follows:

$$
\varphi^{*}=\arg \min _{\varphi_{1}, \varphi_{2}} T\left(R \mid v_{o}, v_{d}, C_{t}\right) .
$$

## 4 Design of LEVID

### 4.1 Framework

As shown in Fig. 5. LEVID contains a real-time route planning module and a collaborative traffic signal control module, which influence each other and make decisions iteratively.

- Real-time route planning module adapts the artificial potential field method [26] by modeling the estimated travel time as the repulsion and the trend of an EV moving towards the destination as the gravity. Furthermore, it introduces the long-term repulsion to handle the changing traffic lights and avoid falling into a local optimum. At every time interval $\Delta t$, the route with the maximum longterm cumulative benefit is selected according to the current traffic signal phases and traffic condition near the EV. Meanwhile, the length of any candidate route is limited to reduce search depth and computational complexity.
- Traffic signal control module models the traffic environment as a dynamic directed graph and adjusts the relational distance between intersections according to the dynamically updated route and upstream/downstream relationships. The receptive field of each agent contains its top- $K$ relevant neighboring intersections to differentiate valuable local information from global information. The observed features of the top- $K$ relevant intersections are transformed into hidden features with Multi-Layer Perceptron (MLP). Then the multi-head attention is employed as relation kernel to extract the latent features of different

### 4.2 Real-time route planning module

The detailed calculation process of gravity and long-term repulsion is introduced in the following part.

Gravity. The gravity indicates the trend of an EV moving towards the destination. The greater the gravity, the faster the EV can reach the destination. Suppose an EV is arriving at the current intersection $v_{c}$, and will go to the final destination intersection $v_{d}$. Then the gravity of $v_{c}$ 's neighbor $v_{i}$ to the EV is calculated as:

$$
F_{g}\left(v_{c}, v_{i}\right)=\left(\operatorname{dis}\left(v_{c}, v_{d}\right)-\operatorname{dis}\left(v_{i}, v_{d}\right)\right) / S_{c, i}
$$

where $\operatorname{dis}\left(v_{c}, v_{d}\right)$ denotes the road network distance between $v_{c}$ and $v_{d}, \operatorname{dis}\left(v_{i}, v_{d}\right)$ denotes the road network distance between $v_{i}$ and $v_{d}$, and $S_{c, i}$ is the real-time average traffic speed on the road $e_{c, i}$.

Immediate Repulsion. The immediate repulsion represents the estimated travel time of a candidate route. It contains the driving time of an EV on the road segments and the waiting time at the intersections along the route. Suppose an EV is arriving at the current intersection $v_{c}$. Then the immediate repulsion of $v_{c}$ 's neighbor $v_{i}$ to the EV contains time $t_{w}\left(v_{c}, v_{i}\right)$ to wait at the intersection $v_{i}$ and driving time $t_{r}\left(v_{c}, v_{i}\right)$ on the road segment $e_{c, i}$, calculated as follows:

$$
\begin{aligned}
F_{r}\left(v_{c}, v_{i}\right) & =t_{r}\left(v_{c}, v_{i}\right)+t_{w}\left(v_{c}, v_{i}\right) \\
& =\frac{\operatorname{dis}\left(v_{c}, v_{i}\right)-\operatorname{len}\left(e_{c, i}\right)}{S_{c, i}}+\frac{\operatorname{len}\left(e_{c, i}\right)}{S^{\prime}}
\end{aligned}
$$

where $\operatorname{len}\left(e_{c, i}\right)$ denotes the length of the queue about to drive from intersection $v_{c}$ to intersection $v_{i} . S_{c, i}$ is the realtime average traffic speed on the road $e_{c, i}$ and $S^{\prime}$ denotes the maximum speed for vehicles passing through an intersection allowed by law.

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-05.jpg?height=329&width=846&top_left_y=148&top_left_x=180)
Fig. 6. The example of gravity and repulsion of different intersections. The red number shows the gravity of intersection $v_{1}$ towards EV. The value is negative as it will lead EV away from destination. The green numbers denote the repulsion while the black numbers show the discount factors.

Long-term Repulsion. Long-term repulsion helps approximate the long-term cumulative benefit of one route. Some routes with less immediate repulsion may guide vehicles to move to a congested road segment due to short-term shortcomings. Therefore, we expand the search depth and calculate the long-term repulsion $F^{\prime}{ }_{r}\left(v_{c}, v_{i}\right)$ along different routes with a discounted factor $\lambda$ as follows:

$$
F_{r}^{\prime}\left(v_{c}, v_{i}\right)=F_{r}\left(v_{c}, v_{i}\right)+\lambda \min _{v_{j} \in \mathcal{N}_{i}} F_{r}^{\prime}\left(v_{i}, v_{j}\right)
$$

where $\mathcal{N}_{i}$ denotes the set of $v_{i}$ 's neighbors, and this iterative calculation will stop when the search depth num reaches the maximum search depth limit Dep. The repulsion is approximated based on the current traffic condition and it may have changed when an EV travels to the relevant road segment far away from the current location. The greater the distance between intersections, the larger the error of the estimated long-term impact. Therefore, a smaller discounted factor will be assigned to a farther intersection. We limit the depth of search space and calculate the long-term discount repulsion according to Eq. (5).

Fig. 6 illustrates the detailed process of route planning. The orange circle denotes the current location of one EV. There are three candidate routes, i.e. $R_{1}$-red, $R_{2}$-green, $R_{3}$ yellow. Based on a specific traffic condition, the gravity of intersection $v_{1}$ towards EV is -3 as this intersection will lead the EV to move away from the destination. The green numbers show the immediate repulsion of each road segment in route $R_{2}$. Taking route $R_{3}$ as an example, we introduce the discount factor. As the distance increases, the discount factor decreases exponentially. We limit the depth of search space to 4 and set the discount factor $\lambda$ as 0.8 in this example to show the detailed process. The complete algorithm is shown in Algorithm 1.

### 4.3 Traffic signal control module

The control of traffic signals can be formulated as decentralized partially observable markov decision process, where each agent chooses its phase action based on local observation $o^{i}$ at each time interval $\Delta t$.

### 4.3.1 Agent design

The state, action and reward for an agent which controls the signal of one intersection are as follow:

State (Observation). State $\mathcal{S}$ denotes the traffic conditions of the whole urban environment while the observation of one agent in multi-agent RL equals to the state of the

```
Algorithm 1: The real-time route planning module
Input: Current location \(v_{c}\) of EV, destination \(v_{d}\), the
    state of each road segment.
    Initialize the discount factor \(\lambda\), and the depth of
    search space Dep
    for \(\Delta t \in T\) do
        for \(v_{i} \in \mathcal{N}_{c}\) do
            /*Calculate \(v_{i}\) 's gravity towards \(\mathrm{EV}^{*} /\)
                \(F_{g}\left(v_{c}, v_{i}\right)=\left(\operatorname{dis}_{m}\left(v_{c}, v_{d}\right)-\operatorname{dis}_{m}\left(v_{i}, v_{d}\right)\right) / S_{c, i}\);
            /*Calculate \(v_{i}\) 's immediate repulsion*/
            \(F_{r}\left(v_{c}, v_{i}\right)=t_{r}\left(v_{c}, v_{i}\right)+t_{w}\left(v_{c}, v_{i}\right)\);
            \(/{ }^{*} C\) alculate \(v_{i}\) 's long-term repulsion*/
            \(F^{\prime}{ }_{r}\left(v_{c}, v_{i}\right)=F_{r}\left(v_{c}, v_{i}\right)+\lambda \min _{v_{j} \in \mathcal{N}_{i}} F^{\prime}{ }_{r}\left(v_{i}, v_{j}\right)\);
            /*Calculate long-term cumulative benefit*/
            \(B\left(v_{c}, v_{i}\right)=F_{g}\left(v_{c}, v_{i}\right)-F_{r}^{\prime}\left(v_{c}, v_{i}\right) ;\)
        end
    end
    Output: The route with the maximum long-term
    cumulative benefit \(B\left(v_{c}, v_{i}\right)\)
```

intersection. The observation $o^{i}$ of one agent at intersection $v_{i}$ includes the current phase $p h^{i}$, the number of OVs $x_{o}(l)$ on each entering lane $L_{i n^{\prime}}^{i}$, the number of OVs $x_{o}\left(l^{\prime}\right)$ on each exiting lane of this intersection and the corresponding number of EVs on each entering lane $L_{i n}^{i}$ and exiting lane $L_{\text {out }}^{i}$, which are denoted as $x_{s}(l)$ and $x_{s}\left(l^{\prime}\right)$.

Action. At time $t$, each agent chooses different legal available phase set according to the structure of road network and traffic demand. In our problem, we consider four phases (WE-Straight, NS-Straight, WE-Left and NS-Left) for an intersection.

Reward. The traffic light control method should consider both OVs and EVs. Therefore, we design the reward with an evaluation mechanism which considers these two types of traffic demands. We utilize the pressures to help OVs go through intersections more smoothly. As for EVs, they need to pass as soon as possible. Thus we leverage the queue length to measure the benefit of one action. The pressure [27], [28] of a movement for OVs is defined as the difference of OV density between the entering lanes and the exiting lanes. The pressure $P_{o}(i)$ of intersection $v_{i}$ for OVs is the sum of absolute pressures over all traffic movements, which can be defined as:

$$
P_{o}(i)=\sum_{\left(l, l^{\prime}\right) \in i}\left|x_{o}(l)-x_{o}\left(l^{\prime}\right)\right|
$$

where $x_{o}(l)$ is the number of OVs on an entering lane $l$ and $x_{o}\left(l^{\prime}\right)$ is the number of OVs on an exiting lane $l^{\prime}$. What's more, considering the traffic priority of different types of vehicles, we utilize their proportions in the traffic flow to assign the weights in the reward function. Then we define the reward $r_{i}$ as:

$$
r_{i}=-\frac{L_{e}(i)}{\eta}-\frac{P_{o}(i)}{1-\eta}
$$

where $L_{e}(i)$ is the number of EVs on the entering lanes of intersection $v_{i}$ and $\eta$ is the proportion of EVs in all vehicles.

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-06.jpg?height=301&width=703&top_left_y=157&top_left_x=254)
Fig. 7. Top-K relevant neighbor intersections based on dynamic relational distance. The black numbers denote the relational distances between current intersection and other intersections.

### 4.3.2 Dynamic Directed Graph

The dynamic directed graph helps capture the dynamic impacts of neighboring intersections due to real-time route planning. We construct the road network as a graph in which the weight of each edge is calculated as the corresponding real-time road network distance dis between two intersections. Then, we get the top- $K$ relevant neighboring intersections $\mathcal{K}_{i}$ of intersection $v_{i}$ based on the dynamic relational distance. Dynamic relational distance helps the current intersection pay more attention to the traffic flow at the upstream intersection when an EV will come from the upstream of the current intersection. Specifically, according to the planned route, the relational distance between upstream intersections and current intersection is set smaller by assigning a relational factor $\delta$ to these intersections. For an edge $e_{i, i+1}$ in the route of EV $R$, the relational distance dis_r $(i, i+1)$ from intersection $v_{i}$ to $v_{i+1}$ is calculated as:

$$
\operatorname{dis} \_r(i, i+1)=\operatorname{dis}(i, i+1) \cdot \delta
$$

where $\operatorname{dis}(i, i+1)$ is the road network distance from intersection $v_{i}$ to $v_{i+1}$ and $\delta$ is the relational factor.

Fig. 7 illustrates the top- $K$ relevant neighboring intersections and the corresponding relational distance to the current intersection based on different routes of the EV. We set the road network distance between adjacent intersections as 1 , the discount factor $\delta=0.5$ and $K=6$. Please note that the current intersection itself is also included in the top- $K$ neighbors.

### 4.3.3 Multi-head attention relation kernel

The $m$-dimensional observation data $o_{i}$ of intersection $v_{i}$ are transformed into the $n$-dimensional hidden features $\mathcal{H}_{i}$ via a MLP:

$$
\mathcal{H}_{i}=\sigma\left(o_{i} W_{e}+b_{e}\right)
$$

where $W_{e}$ and $b_{e}$ are the weight matrix and bias vector respectively. Then we embed the representation of the current intersection $v_{i}$ and neighbor $v_{j}$ from the previous layer to get different types of importance score $e_{j i}$ of one neighbor. Specifically, we utilize the multi-head attention mechanism where attention functions with different linear projections are performed in parallel to jointly attend to a neighbor from different representation subspaces with the following operations:

$$
e_{j i}^{h}=\left(\mathcal{H}_{i} W_{t}^{h}\right) \cdot\left(\mathcal{H}_{j} W_{s}^{h}\right)^{T}
$$

where $h \in(1,2, \cdots, H)$ is the index of different representation subspaces and $e_{j i}^{h}$ is the importance score of neighbor $v_{j}$ to current intersection $v_{i}$ in the subspace $h$. Please note that $e_{j i}$ is usually different from $e_{i j}$ due to dynamically updated route planning. We retrieve the general attention score between neighbors and the current intersection by normalizing the importance score of different neighbors in the same subspace:

$$
\alpha_{j i}^{h}=\operatorname{softmax}\left(e_{j i}^{h}\right)=\frac{\exp \left(e_{j i}^{h} / \mu\right)}{\sum_{j \in \mathcal{K}_{i}} \exp \left(e_{j i}^{h} / \mu\right)}
$$

where $\mu$ is the temperature factor and $\mathcal{K}_{i}$ is the top- $K$ relevant neighboring intersections of intersection $v_{i}$. Finally we model the overall influence of neighbors to the current intersection in different subspaces by combining the hidden feature representations $\mathcal{H}_{j}$ of all the top- $K$ relevant neighbors with their respective general attention scores $\alpha_{j i}^{h}$ :

$$
h m_{i}=\sigma\left(W_{q} \cdot\left(\frac{1}{H} \sum_{h=1}^{H} \sum_{j \in \mathcal{K}_{i}} \alpha_{j i}^{h}\left(\mathcal{H}_{j} W_{c}^{h}\right)\right)+b_{q}\right)
$$

The averaging operation of multi-head attention is one of the most feasible ways to conclude the neighborhood cooperation.

### 4.3.4 Centralized Critic Model

The key idea of RL is to utilize Bellman equation to estimate the long-term discounted cumulative reward of an action, which is significant for the transportation system with strong spatio-temporal correlations. The long-term impact $\mathcal{R}$ of a signal control action is defined as follows:

$$
\mathcal{R}=\sum_{t=0}^{T} \gamma^{t} r\left(\boldsymbol{o}_{t}^{i}, \boldsymbol{a}_{t}^{i}\right)
$$

where $r\left(\boldsymbol{o}_{t}^{i}, \boldsymbol{a}_{t}^{i}\right)$ is the immediate reward of action $\boldsymbol{a}_{t}^{i}$ based on the observation $\boldsymbol{o}_{t}^{i}$ at intersection $v_{i}$. Based on the processed real-time observation information $h m_{i}$, we leverage the deep RL to estimate the expected reward of the given state-action pair $\left(\boldsymbol{o}_{t}^{i}, \boldsymbol{a}_{t}^{i}\right)$ as $Q\left(\boldsymbol{o}_{t}^{i}, \boldsymbol{a}_{t}^{i} \mid \theta\right)$, which can be calculated as:

$$
Q\left(\boldsymbol{o}_{t}^{i}\right)=h m_{i} W_{p}+b_{p}
$$

where $W_{p} \in \mathbb{R}^{c \times p}$ and $b_{p}$ are the training parameters, $p$ is the number of phases (action space) and $\theta$ represents all the trainable variables in our centralized critic model. The phase action with the maximum long-term reward will be chosen. We optimize our control policy by minimizing the loss function as follows:

$$
L(\theta)=\sum_{t=1}^{T} \sum_{i=1}^{I}\left(Q\left(\boldsymbol{o}_{t}^{i}, \boldsymbol{a}_{t}^{i} \mid \theta\right)-y_{t}\right)^{2}
$$

where $T$ is the number of time steps, $I$ is the number of intersections and $y_{t}$ is the target $Q$ value defined as:

$$
y_{t}=r_{t}^{i}+\gamma \max _{\boldsymbol{a}_{t+1}} Q\left(\boldsymbol{o}_{t+1}^{i}, \boldsymbol{a}_{t+1}^{i}\right)
$$

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-07.jpg?height=436&width=1659&top_left_y=131&top_left_x=241)
Fig. 8. The spatial distribution of traffic flows of different datasets during the experiment period. Each node on the road network represents the traffic flow passing through an intersection. The red, yellow, green and blue colors indicate the decreasing traffic volume.

### 4.4 Complexity analysis

In this subsection, we analyze the scalability of LEVID_Dy, namely the RL part of LEVID. Specifically, we suppose our model gets the $m$-dimensional input data and each layer has $n$ neurons; the scale of traffic signal phase space is $p$. The time and space complexities are analyzed based on the following assumptions: (a) all the distributed actors leverage the centralized critic model to predict the long-term discounted reward of a traffic signal action; (b) each target intersection gets the top- $K$ relevant neighbors based on a breadth first search with a total search number of $2 K$, as excessive search range may cause unnecessary computational consumption; (c) the multi-head attentions are computed independently with the same time consumption as that of single-head attention, and the embedding process of either source or target intersection can be executed simultaneously; (d) all the actors can execute the prediction process independently. Then the time complexity in each component is: (a) top- $K$ search: $O(2 K+K \log K)$; (b) MLP: $O(m n)$; (c) Graph Attentional layers: $O:\left(n^{2}+n^{2}\right)$; (d) Qvalue Prediction layer: $O(n p)$. And the total time complexity is $O(n(m+2 n+p)+K)$, which is approximately equal to $O\left(n^{2}\right)$.

As for space complexity, the size of weight matrix and bias vectors in each component are as follows: (a) top- $K$ search: $2 K$ (b) Observation Embedding layer: $m n+n$; (c) Graph Attention layers: $3 n^{2}+\left(n^{2}+n\right)=n(4 n+1)$; (d) Q-value Prediction layer: $n p+p$. Then the total number of parameters to store is $O(n(4 n+m+p+2)+2 K+p)$. Normally, the size of the hidden layer $n$ is far greater than that of the data dimension $m$ and state space $p$. Therefore, the space complexity of LEVID_Dy is approximately equal to $O\left(n^{2}\right)$. For a method with $N$ separate RL models (without parameter sharing) to control traffic signals in $N$ intersections, the space complexity is approximately equal to $O\left(n^{2} \cdot N\right)$.

## 5 Performance Evaluation

We conduct experiments with an open-source traffic simulator called CityFlow [29]. After the traffic trajectory data with specific route and start time are fed into the simulator, each OV moves towards its destination according to the environmental setting and the phase of traffic lights. The simulator provides states to a traffic signal control strategy and performs traffic signal actions from the control strategy. Meanwhile, we add a route planning module to the simulator, which controls an EV towards its destination along a dynamic route.

### 5.1 Setting

Both synthetic and real-world datasets are utilized to evaluate the effectiveness and efficiency of different approaches. One synthetic dataset is used to generate uniform traffic flows to test the performance of various approaches in steady traffic conditions. Four real-world traffic flow datasets are collected from four cities for evaluations on realistic and dynamic traffic conditions, and the road networks are imported to the simulator from OpenStreeMap ${ }^{1}$. We randomly select some vehicles in the traffic flows as EVs whose routes could be dynamically changed according to a route planning module, and the rest of vehicles still follow their original routes. Indeed, EVs usually account for a very low proportion of the overall traffic flows in the real world. Nevertheless, if the proportion of EVs is set too small, there will be only a small amount of transition experiences of EVs interacting with the environment, which will cause sparse rewards in the training of an RL model. Therefore, we set the proportion of EVs as 1\% for model training, which can not only generate necessary interaction experiences, but also simulate conflicted situations of multiple EVs at the same intersection. While the proportion of EVs is set according to the real-world conditions for model testing (around 0.37 ~ 1\%o). Table 1 lists the statistics of different datasets. Fig. 8 further shows the spatio-temporal distribution of traffic flows. The detailed descriptions on how we set or preprocess these datasets are as follows:

TABLE 1
Statistics of five datasets
| Dataset | \# intersections | Arrival rate (vehicles/300s) |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | Mean | Std | Max | Min |
| $D_{\text {Synthetic }}$ | 36 | 97.5 | 0 | 97.5 | 97.5 |
| $D_{\text {Hefei }}$ | 11 | 437.92 | 51.11 | 514 | 341 |
| $D_{\text {Jinan }}$ | 12 | 457.83 | 46.22 | 544 | 363 |
| $D_{\text {Hangzhou }}$ | 16 | 513.75 | 242.34 | 875 | 203 |
| $D_{\text {NewYork }}$ | 196 | 879.34 | 315.14 | 1314 | 416 |


- $D_{\text {Synthetic }}$ : Following the setting of [30], this dataset contains a $6 \times 6$ grid network where each intersection has 4 directions (West→East, East→West, South→North, North→South) and 3 lanes (300 meters long and 3 meters wide) for each direction. In the traffic flow, vehicles come uniformly with 300 vehicles/lane/hour in the East↔West direction and 90 vehicles/lane/hour in the South↔North direction.

[^0]

- $D_{\text {Hefei }}$ : There are 11 intersections in one region of Baohe district, Hefei city, China. The traffic flow data are collected by roadside surveillance cameras during 9-11 a.m. on the working days of April 2021. The cameras record the time, location and vehicle ID. We set the traffic volume as the number of vehicles passing through these intersections for experiments.
- $D_{\text {Jinan }}$ [30]: There are 12 intersections in Dongfeng Subdistrict, Jinan, China. The traffic flow data are collected by cameras in the similar way to $D_{\text {Hefei }}$.
- $D_{\text {Hangzhou }}$ [30]: There are 16 intersections in Gudang Sub-district, Hangzhou, China. The traffic flow data are collected by cameras in the similar way to $D_{\text {Hefei }}$.
- $D_{\text {NewYork }}$ [30]: There are 192 intersections in the Upper East Side of Manhattan. The traffic flow data are collected based on the taxi trip data containing the origin and destination geo-locations of each trip. The geo-locations are mapped to intersections and the corresponding shortest path between them is obtained. The trips falling within the selected areas are chosen for experiments.


### 5.2 Compared methods

We compare our LEVID approach with various baselines and variants of LEVID. We summarize these approaches from two aspects in Table 2. On the one hand, considering the key technologies (e.g., vehicle-centric or road-centric, whether or not to use the RL method), they can be classified as: conventional traffic signal control approaches, RL-based traffic signal control approaches, route planning approaches and cooperative vehicle-road scheduling approaches. On the other hand, they can also be classified according to whether an approach is specially designed for EVs or just for OVs. All RL-based approaches are learned without any pre-trained parameters for fair comparison. The evaluation metric is the average travel time of all the EVs or OVs between origin and destination (in seconds).

TABLE 2
Classification of various approaches
|  | OVs | EVs |
| :--- | :--- | :--- |
| Conventional Trafic Signal Control | FixedTime, MaxPressure | GreenWave |
| RL-based Traffic Signal Control | Individual RL, OneModel, CoLight | LEVID_UnDy, LEVID_Dy |
| Route Planning | / | Dijkstra |
| CVRS (loosely coupled) | / | $A A F$ |
| CVRS (tightly coupled) | / | LEVID_APF, LEVID |


Baselines:

- FixedTime [31]: It's the most commonly used traffic signal control method with preset offsets in the real world. It utilizes a pre-determined schedule plan considering the cycle length and phase time to handle the traffic flow.
- MaxPressure [32]: It's the most popular network-level traffic signal control approach in the transportation field, which greedily selects the phase with the maximum pressure.
- GreenWave [14]: It allows all the traffic lights in the route to turn green so that EVs can pass intersections continuously

- Dijkstra [3]: It's a vehicle-centric scheduling approach, which builds a dynamic road network model for vehicles evacuation based on the Dijkstra algorithm.
- AAF [33]: It's an advanced adaptive and fuzzy approach to reduce emergency services response time. It selects the fastest path for an EV in advance and gives priority to the EV as soon as it approaches the traffic lights on the preset route. Note that, it is just a loosely coupled cooperation, as the route planning and traffic signal control modules are sequentially conducted, while our LEVID has a tightly coupled cooperation as the two modules are simultaneously conducted.
- Individual RL [34]: It's the individual deep RL approach without considering the information of neighbors. Each intersection is controlled by one heterogeneous agent which updates its own network independently.
- OneModel [35]: It designs the state and reward of the agent in the same way with Individual RL. Each agent only considers the state of the roads connecting the controlled intersections and all agents share the same centralized critic model.
- CoLight [30]: It's an RL-based traffic signal control approach utilizing graph attention networks to automatically extract traffic features of adjacent intersections for facilitating communication.
Variants of LEVID:
- LEVID_UnDy: It removes the real-time route planning module from the LEVID. Meanwhile, its traffic signal control module removes the design of dynamic directed graph, and chooses the top- $K$ relevant neighbors based on the fixed geographic distance. This variant can show the improvements brought by the design of our state and reward function.
- LEVID_Dy: It removes the real-time route planning module from the LEVID and retains the traffic signal control module, which selects the top- $K$ relevant neighbors based on a dynamic directed graph.
- LEVID_APF: It utilizes the artificial potential field method which only considers the gravity and immediate repulsion, instead of the real-time path planning module of LEVID.

### 5.3 Overall Performance Comparison

Table 3 compares the average travel time of both OVs and EVs achieved by LEVID and various baselines/variants on the five datasets.

### 5.3.1 Advantages of LEVID over Conventional Traffic Signal Control Approaches

From Table 3. we observe that FixedTime has similar performance to MaxPressure on $D_{\text {Synthetic }}$ with a uniformly simulated traffic flow, while MaxPressure performs much better than FixedTime on the four real-world datasets, indicating that MaxPressure has a stronger ability of handling dynamic traffic flows. However, both FixedTime and MaxPressure do not consider the priorities of EVs, resulting in that OVs and EVs have similar performance. By contrast, GreenWave is specially designed for EVs and greatly reduce

TABLE 3
Comparisons of average travel time of both OVs and EVs on the five datasets.
| Model | $D_{\text {Synthetic }}$ |  | $D_{\text {Hefei }}$ |  | $D_{\text {Jinan }}$ |  | $D_{\text {Hangzhou }}$ |  | $D_{\text {NewY ork }}$ |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | OVs | EVs | OVs | EVs | OVs | EVs | OVs | EVs | OVs | EVs |
| FixedTime | 209.7 | 209.1 | 1175.9 | 1097.6 | 867.7 | 869.3 | 654.6 | 645.5 | 2239.1 | 1399.4 |
| MaxPressure | 194.5 | 192.4 | 660.2 | 642.45 | 387.4 | 394.7 | 514.2 | 523.4 | 1666.1 | 1113.5 |
| GreenWave | 203.8 | 169.6 | 1384.9 | 529.2 | 832.2 | 245.9 | 796.8 | 336.4 | 2497.1 | 611.6 |
| Dijkstra | 210.4 | 209.8 | 1247.9 | 1114.7 | 893.5 | 841.1 | 690.9 | 572.4 | 2020.5 | 1152.7 |
| AAF | 205.2 | 167.2 | 1417.8 | 544.3 | 829.3 | 241.7 | 676.7 | 343.1 | 2107.5 | 581.3 |
| Individual RL | 189.36 | 188.5 | 569.3 | 570.6 | 343.1 | 347.3 | 404.3 | 403.7 | * | * |
| OneModel | 211.8 | 211.2 | 1411.3 | 1459.2 | 724.9 | 725.8 | 570.8 | 520.5 | 1979.1 | 1219.8 |
| CoLight | 192.5 | 188.4 | 625.7 | 603.3 | 293.3 | 291.6 | 534.4 | 504.82 | 1459.5 | 906.6 |
| LEVID_UnDy | 197.4 | 160.6 | 667.2 | 549.6 | 354.6 | 254.1 | 567.9 | 339.9 | 1596.3 | 732.8 |
| LEVID_Dy | 193.1 | 157.8 | 674.3 | 490.5 | 352.5 | 235.6 | 586.7 | 307.7 | 1574.5 | 624.2 |
| LEVID_APF | 198.6 | 158.5 | 664.0 | 507.5 | 347.4 | 248.4 | 556.6 | 330.5 | 1434.7 | 667.9 |
| LEVID | 195.4 | 155.4 | 654.0 | 443.9 | 341.8 | 220.2 | 571.7 | 291.1 | 1431.8 | 546.5 |


the average travel time of EVs on all the datasets (at most 71.71\% and 45.07\% reductions compared with FixedTime and MaxPressure, respectively). Nevertheless, GreenWave increases the average travel time of OVs (at most 258.0s longer than FixedTime), and there is a large performance gap between OVs and EVs (at most 1885.5s difference). By contrast, our LEVID and also its three variants not only greatly reduce the average travel time of EVs on all the datasets (at most 74.71\% and 50.94\% reductions compared with FixedTime and MaxPressure, respectively, by LEVID), but also shorten the average travel time of OVs in most cases (at most 807.3s difference by LEVID).
not deteriorate OVs too much (at most 125.8s difference by LEVID). The results demonstrate the obvious advantages of our LEVID from two aspects: 1) utilize a learning-based traffic signal control strategy instead of a rule-based strategy for handling dynamic traffic flows, and 2) integrate it with a route planning strategy to further reduce the waiting time at intersections with a heavy traffic.

### 5.3.2 Advantages of LEVID over RL-based Traffic Signal Control Approaches

From Table 3, we observe that Individual RL performs better than other two RL-based baselines, OneModel and CoLight, and even performs best for OVs on four smallscale datasets, $D_{\text {Synthetic }}, D_{\text {Hefei }}, D_{\text {Jinan }}$ and $D_{\text {Hangzhou }}$. It is because Individual $R L$ trains an exclusive agent for each intersection, which can evaluate the intersection state more accurately and reduce the performance loss. However, Individual RL cannot be applied to a large-scale dataset (e.g., $D_{\text {NewYork }}$ ) due to the low computational efficiency. On the contrary, OneModel utilizes a shared centralized critic network, which may ignore the differences between individuals, resulting in an inevitable performance loss. Compared with OneModel, CoLight reduces the average travel time of EVs by 9.1\%, 55.7\%, 59.5\%, 6.4\% and 26.3\% on $D_{\text {Synthetic }}, D_{\text {Hefei }}, D_{\text {Jinan }}, D_{\text {Hangzhou }}$ and $D_{\text {NewYork }}$, respectively, because it considers the state of neighboring intersections and leverages the GAT to model the interactions between neighboring intersections. Compared with CoLight, our LEVID and also its three variants achieve consistent and obvious performance improvements for EVs, and achieve similar performance for OVs. More specifically, LEVID_UnDy reduces the average travel time of EVs by 14.76\%, 8.91\%, 12.94\%, 32.72\% and 19.24\% than CoLight on the five datasets, respectively, which demonstrates the importance of the reward design considering both EVs and OVs simultaneously. LEVID_Dy further reduces the average travel time of EVs by 1.70\%, 10.76\%, 7.36\%, 9.51\% and 14.82\% than LEVID_UnDy on the five datasets, respectively, which demonstrates the importance of utilizing a dynamic directed graph. Moreover, our proposed approaches have a larger advantage with the increase of the road network scale.

### 5.3.3 Advantages of integrating a real-time route planning module

From Table 3. we observe that Dijkstra reduces the average travel time of EVs by 0.29\%, 10.72\%, 5.86\%, 17.25\% and 42.92\% than OVs in the same environment on the five datasets, respectively, which demonstrates the importance of route planning. Nevertheless, this performance improvement is far less than that by several CVRS, because a vehiclecentric approach just avoids congested roads in a passive way while failing to proactively improve traffic conditions. By contrast, AAF reduces the average travel time of EVs by 18.53\%, 61.61\%, 70.97\%, 49.37\% and 72.36\% than OVs in the same environment on the five datasets, respectively. Compared with GreenWave, AAF greatly reduces the average travel time of OVs due to the merit of integrating a route planning module. However, AAF cannot achieve consistent advantages for EVs especially on small-scale datasets, demonstrating its limited ability of handling frequently changing traffic flow in the way of planning routes in advance. Compared with AAF, LEVID_APF reduces the average travel time of OVs and EVs by at most 58.19\% and 6.81\%, respectively, on the five datasets, which demonstrates the importance of the tightly coupled cooperation between route planning and traffic signal control. In spite of this, we observe that LEVID_APF performs worse than AFF for EVs on $D_{\text {NewYork }}$, because LEVID_APF does not consider the limitation of the immediate repulsion in a large-scale road network. By contrast, LEVID reduces the average travel time of EVs by 1.96\%, 12.54\%, 11.48\%, 11.94\% and 18.26\% than LEVID_APF on the five datasets, respectively, which demonstrates the importance of considering the long-term repulsion.

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-10.jpg?height=1347&width=1555&top_left_y=135&top_left_x=266)
Fig. 9. Convergence speed and running time of LEVID_Dy (green continuous curves) and other 4 RL-based traffic signal control approaches (dashed curves) during training. In most cases, LEVID_Dy starts with the best performance (Jumpstart), reaches to the pre-defined performance the fastest (Time to Threshold), and ends with the optimal policy (Aysmptotic). Curves are smoothed with a moving average of 5 points. Note that, the convergence curve of Individual $R L$ is not provided on $D_{\text {New York }}$, as it cannot be applied to a large-scale dataset due to the low computational efficiency.

### 5.4 Convergence comparison

In Fig. 9, we present the average travel time of EVs evaluated at each episode to the corresponding learning curves for the five RL-based traffic signal control approaches. The results show that our method has better performance in both time to threshold (learning time to achieve a pre-specified performance level) and asymptotic performance (final learned performance). The convergence curve also presents the influence of dynamic traffic flows on the convergence. The convergence curves on the synthetic dataset are smoother while the dynamic real-world datasets bring some fluctuations to the convergence curve of most RL-based approaches. The training time (total time for 100 episode training) of all RL-based traffic signal control approaches are also presented. For fair comparison, each model is trained individually. As shown in Fig. 9(f), the time consumption of LEVID_Dy is much less than that of Individual RL and all the approaches with centralized model are efficient. This is consistent with the complexity analysis of the centralized model. In addition, the actual time consumption of Individual RL on $D_{\text {NewYork }}$ is not provided, as each episode takes more than 100 hours when all models are trained centrally

![](https://cdn.mathpix.com/cropped/8dba2aca-5967-487b-90f6-0289bf65b7c6-10.jpg?height=464&width=791&top_left_y=1693&top_left_x=1117)
Fig. 10. Space-time diagram with signal timing plan to illustrate the effect of learned coordination strategy on dataset $D_{\text {NewYork }}$.

on one server.

### 5.5 Case study

The time-space diagrams are utilized to show the trajectory of one EV and the corresponding traffic signal control plan on dataset $D_{\text {NewY ork }}$. In Fig. 10, the left part shows the real-world network structure and the right part denotes the specific driving process of the EV. The x-axis is the time and
y-axis denotes the distance. There are one gray line denoting the trajectory of the EV and 11 bands with green-yellow-red colors denoting the changing phases of 11 intersections in this trajectory. This EV turns right at the 9th intersection, where the right turn signal is always green. Fig. 10 illustrates that the EV takes $300 s$ to pass through 11 intersections. We can observe that LEVID can automatically form a green wave for the EV to help it pass quickly.

## 6 Related Work

### 6.1 Vehicle-centric Scheduling

The vehicle-centric scheduling methods aim at scheduling vehicles with the best routes that can minimize the travel cost or satisfy personalized preferences. Most of studies focus on route planning for OVs, which can be broadly divided into two categories, cost-centric routing [9]-[13], [36], [37] and trajectory-based routing [5]-[8]. Some cost-centric studies mainly focus on route planning on a dynamic stochastic graph with time-dependent, uncertain edge weights [9]-[12], [36]. Other cost-centric studies [13], [37] take the dependencies among time distributions of different roads into account to improve the accuracy of travel time estimation. The trajectory-based studies focus on leveraging historical trajectories for path recommendation [5]-[8]. However, these methods may not apply to EVs as the main concerns of EVs should be the time sensitivity rather than the personalized preferences.

Only a few early studies focus on route planning for EVs [2]-[4]. Nordin et al. [2] utilize $\mathrm{A}^{*}$ algorithm to determine the shortest path for dispatching an ambulance to a specific ambulance station or emergency site. Chen et al. [3] analyze three different emergency evacuation cases and build a dynamic road network model for vehicles evacuation based on the Dijkstra algorithm. Barrachina et al. [4] utilize vehicular communications to accurately estimate the traffic density in a certain area and help reduce the emergency services arrival time with evolution strategies. However, these methods just avoid congested roads in a passive way, while failing to proactively improve the traffic condition to shorten the travel time of EVs.

### 6.2 Road-centric Scheduling

The road-centric scheduling methods aim at actively improving traffic conditions by traffic signal control technologies [22], [23]. Extensive studies focus on traffic signal control for OVs, and the mainstream technologies have undergone an development from rule-based methods to learningbased methods [24], [28], [34], [38], [39]. The conventional traffic signal control method Maxpressure [27], [32] measures the traffic flow in real time and changes the current phase according to the rule-based preset scheme. Reinforcement learning based methods attempt to address traffic signal control problem by interacting with the environment and learning from real-time data. Some studies leverage tabular Q-learning [40], [41] and deep reinforcement learning [34] for the traffic signal control of single intersection. For the multi-intersection traffic signal control, the centralized RL method [38], [42] models the actions of all agents jointly and negotiates the traffic signal control with centralized optimization, which is computationally expensive. While the decentralized RL method makes its decision based on observation of each independent agent. Some methods [39], [43]-[46] handle the non-stationary impacts of other agents in complicated environment with exquisite reward design, which requires more human expert experience. In contrast, other methods [24], [30], [47], [48] add neighbors' traffic condition into observation and enable agents to behave as a group and form coordination. However, these methods do not consider the priority of EVs.

By contrast, the existing traffic signal control studies for EVs are still limited to the rule-based methods [14]-[16]. Kang et al. [14] propose an EV signal coordination approach to provide "green wave" for EVs. Younes et al. [15] design a real-time dynamic traffic signal control method which can handle the presence of one or more EVs over the road networks. Rosayyan et al. [16] leverage a global navigation satellite system based on geo-fencing techniques to identify the entry of EVs and provide green signal automatically. However, these rule-based methods rarely consider the impact of scheduling strategy on OVs and cannot interact with the environment in real-time.

### 6.3 Cooperative Vehicle-Road Scheduling

The cooperative vehicle-road scheduling provides route planning and traffic light control for EVs simultaneously. Djahel et al. [33] design a traffic signal controller, which finds the quickest path for an EV in advance, and utilize RFID to give priority to an EV as soon as it approaches the traffic lights on this route. Karmakar et al. [49] determine the signal lights to be green based on the current traffic condition and calculate the priority levels of different EVs based on the type and the severity of an incident in case of the conflict between EVs. This work also considers the impact on the traffic in the neighboring roads surrounding the EV's travel route. However, these methods are mainly based on pre-set fixed rules and simplified assumptions. They cannot be updated synchronously as the real-time dynamic traffic flow changes [50].

## 7 Conclusion

In this paper, we consider a cooperative vehicleinfrastructure system to help EVs arrive faster. Based on the key insight that real-time vehicle-road information interaction and strategy coordination can bring more benefits, we propose LEVID, a learning-based cooperative vehicleroad scheduling approach. LEVID contains a real-time route planning module and a collaborative traffic signal control module, which influences each other and makes decisions iteratively. The first module adapts the artificial potential field method to handle the real-time changes of traffic signals and jump out of the local optimum. The second module utilizes the multi-agent reinforcement learning framework to handle the traffic features that are hard to be combined linearly based on human experience and predefined rules. It further leverages graph attention networks based on a dynamic directed graph to model the interactions between intersections. Extensive experiments based on multiple realworld datasets demonstrate that our approach outperforms the state-of-the-art baselines.

## References

[1] RapidSOS, "Quantifying the impact of emergency response times." www.RapidSOS.com, 2015.
[2] N. A. M. Nordin, Z. A. Zaharudin, M. A. Maasar, and N. A. Nordin, "Finding shortest path of the ambulance routing: Interface of $A \star$ algorithm using $C \#$ programming," in IEEE Symposium on Humanities, Science and Engineering Research, 2012, pp. 1569-1573.
[3] Y.-z. Chen, S.-f. Shen, T. Chen, and R. Yang, "Path optimization study for vehicles evacuation based on dijkstra algorithm," Procedia Engineering, vol. 71, pp. 159-165, 2014.
[4] J. Barrachina, P. Garrido, M. Fogue, F. J. Martinez, J.-C. Cano, C. T. Calafate, and P. Manzoni, "Reducing emergency services arrival time by using vehicular communications and evolution strategies," Expert Systems with Applications, vol. 41, no. 4, pp. 1206-1217, 2014.
[5] J. Yuan, Y. Zheng, C. Zhang, W. Xie, X. Xie, G. Sun, and Y. Huang, "T-drive: driving directions based on taxi trajectories," in Proc. of ACM SIGSPATIAL, 2010, pp. 99-108.
[6] J. Dai, B. Yang, C. Guo, and Z. Ding, "Personalized route recommendation using big trajectory data," in Proc. of IEEE ICDE, 2015, pp. 543-554.
[7] C. Guo, B. Yang, J. Hu, and C. Jensen, "Learning to route with sparse trajectory sets," in Proc. of IEEE ICDE, 2018, pp. 1073-1084.
[8] S. B. Yang and B. Yang, "Learning to rank paths in spatial networks," in Proc. of IEEE ICDE, 2020, pp. 2006-2009.
[9] J. Hu, B. Yang, C. Guo, and C. S. Jensen, "Risk-aware path selection with time-varying, uncertain travel costs: a time series approach," The VLDB Journal, vol. 27, no. 2, pp. 179-200, 2018.
[10] Y. Yuan, X. Lian, G. Wang, L. Chen, Y. Ma, and Y. Wang, "Weightconstrained route planning over time-dependent graphs," in Proc. of IEEE ICDE, 2019, pp. 914-925.
[11] L. Li, S. Wang, and X. Zhou, "Time-dependent hop labeling on road network," in Proc. of IEEE ICDE, 2019, pp. 902-913.
[12] S. A. Pedersen, B. Yang, and C. S. Jensen, "Fast stochastic routing under time-varying uncertainty," The VLDB Journal, vol. 29, no. 4, pp. 819-839, 2020.
[13] B. Yang, J. Dai, C. Guo, C. S. Jensen, and J. Hu, "Pace: a pa thce ntric paradigm for stochastic path finding," The VLDB Journal, vol. 27, no. 2, pp. 153-178, 2018.
[14] W. Kang, G. Xiong, Y. Lv, X. Dong, F. Zhu, and Q. Kong, "Traffic signal coordination for emergency vehicles," in Proc. of IEEE ITSC, 2014, pp. 157-161.
[15] M. B. Younes and A. Boukerche, "An efficient dynamic traffic light scheduling algorithm considering emergency vehicles for intelligent transportation systems," Wireless Networks, vol. 24, no. 7, pp. 2451-2463, 2018.
[16] P. Rosayyan, S. Subramaniam, and S. I. Ganesan, "Decentralized emergency service vehicle pre-emption system using rf communication and gnss-based geo-fencing," IEEE Transactions on Intelligent Transportation Systems, 2020.
[17] M. Goldsmith, "V2x can help emergency vehicles get there faster," https://www.danlawinc.com/ v2x-can-help-emergency-vehicles-get-faster/, 2019.
[18] L.-Y. Wei, Y. Zheng, and W.-C. Peng, "Constructing popular routes from uncertain trajectories," in Proc. of ACM SIGKDD, 2012, pp. 195-203.
[19] D. Chen, C. S. Ong, and L. Xie, "Learning points and routes to recommend trajectories," in Proc. of ACM CIKM, 2016, pp. 2227-2232.
[20] H. Liu, Y. Li, Y. Fu, H. Mei, J. Zhou, X. Ma, and H. Xiong, "Polestar: An intelligent, efficient and national-wide public transportation routing engine," in Proc. of ACM SIGKDD, 2020, pp. 2321-2329.
[21] W. D. Hayes, "Kinematic wave theory," Proc. of the Royal Society of London. A. Mathematical and Physical Sciences, vol. 320, no. 1541, pp. 209-226, 1970.
[22] C. Sommer, R. German, and F. Dressler, "Bidirectionally coupled network and road traffic simulation for improved ivc analysis," IEEE Transactions on mobile computing, vol. 10, no. 1, pp. 3-15, 2010.
[23] T. Xu, H. Zhu, H. Xiong, H. Zhong, and E. Chen, "Exploring the social learning of taxi drivers in latent vehicle-to-vehicle networks," IEEE Transactions on Mobile Computing, vol. 19, no. 8, pp. 1804-1817, 2019.
[24] Y. Wang, T. Xu, X. Niu, C. Tan, E. Chen, and H. Xiong, "Stmarl: A spatio-temporal multi-agent reinforcement learning approach for cooperative traffic light control," IEEE Transactions on Mobile Computing, 2020.
[25] P. Tong, M. Li, M. Li, J. Huang, and X. Hua, "Large-scale vehicle trajectory reconstruction with camera sensing network." in Mobi-Com, 2021, pp. 188-200.
[26] O. Khatib, "Real-time obstacle avoidance for manipulators and mobile robots," in Proc. of IEEE ICRA, vol. 2, 1985, pp. 500-505.
[27] P. Varaiya, "Max pressure control of a network of signalized intersections," Transportation Research Part C: Emerging Technologies, vol. 36, pp. 177-195, 2013.
[28] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proc. of ACM SIGKDD, 2019, pp. 1290-1298.
[29] H. Zhang, S. Feng, C. Liu, Y. Ding, Y. Zhu, Z. Zhou, W. Zhang, Y. Yu, H. Jin, and Z. Li, "Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario," in World Wide Web Conference, 2019, pp. 3620-3624.
[30] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proc. of CIKM, 2019, pp. 1913-1922.
[31] P. Koonce and L. Rodegerdts, "Traffic signal timing manual." United States. Federal Highway Administration, Tech. Rep., 2008.
[32] J. Lioris, A. Kurzhanskiy, and P. Varaiya, "Adaptive max pressure control of network of signalized intersections," IFAC-PapersOnLine, vol. 49, no. 22, pp. 19-24, 2016.
[33] S. Djahel, N. Smith, S. Wang, and J. Murphy, "Reducing emergency services response time in smart cities: An advanced adaptive and fuzzy approach," in Proc. of IEEE ISC2, 2015, pp. 1-8.
[34] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proc. of ACM SIGKDD, 2018, pp. 2496-2505.
[35] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 21, no. 3, pp. 1086-1095, 2019.
[36] B. Yang, C. Guo, C. S. Jensen, M. Kaul, and S. Shang, "Stochastic skyline route planning under time-varying uncertainty," in Proc. of IEEE ICDE, 2014, pp. 136-147.
[37] S. A. Pedersen, B. Yang, and C. S. Jensen, "A hybrid learning approach to stochastic routing," in Proc. of IEEE ICDE, 2020, pp. 1910-1913.
[38] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," Proc. of NeurIPS, 2016.
[39] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proc. of AAAI, vol. 34, no. 04, 2020, pp. 3414-3421.
[40] B. Abdulhai, R. Pringle, and G. J. Karakoulas, "Reinforcement learning for true adaptive traffic signal control," Journal of Transportation Engineering, vol. 129, no. 3, pp. 278-285, 2003.
[41] S. El-Tantawy and B. Abdulhai, "An agent-based learning towards decentralized and coordinated traffic signal control," in Proc. of IEEE ITSC, 2010, pp. 665-670.
[42] L. Kuyer, S. Whiteson, B. Bakker, and N. Vlassis, "Multiagent reinforcement learning for urban traffic control using coordination graphs," in Proc. of ECML PKDD, 2008, pp. 656-671.
[43] A. Nowé, P. Vrancx, and Y.-M. De Hauwere, "Game theory and multi-agent reinforcement learning," pp. 441-470, 2012.
[44] I. Arel, C. Liu, T. Urbanik, and A. G. Kohls, "Reinforcement learning-based multi-agent system for network traffic signal control," IET Intelligent Transport Systems, vol. 4, no. 2, pp. 128-135, 2010.
[45] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto," IEEE Transactions on Intelligent Transportation Systems, vol. 14, no. 3, pp. 1140-1150, 2013.
[46] X. Zang, H. Yao, G. Zheng, N. Xu, K. Xu, and Z. Li, "Metalight: Value-based meta-reinforcement learning for traffic signal control," in Proc. of AAAI, vol. 34, no. 01, 2020, pp. 1153-1160.
[47] T. Nishi, K. Otaki, K. Hayakawa, and T. Yoshimura, "Traffic signal control based on reinforcement learning with graph convolutional neural nets," in Proc. of IEEE ITSC, 2018, pp. 877-883.
[48] G. Zheng, X. Zang, N. Xu, H. Wei, Z. Yu, V. Gayah, K. Xu, and Z. Li, "Diagnosing reinforcement learning for traffic signal control," arXiv preprint arXiv:1905.04716, 2019.

[49] G. Karmakar, A. Chowdhury, J. Kamruzzaman, and I. Gondal, "A smart priority based traffic control system for emergency vehicles," IEEE Sensors Journal, 2020.
[50] S. Humagain, R. Sinha, E. Lai, and P. Ranjitkar, "A systematic review of route optimisation and pre-emption methods for emergency vehicles," Transport reviews, vol. 40, no. 1, pp. 35-53, 2020.

[^0]:    1. https://www.openstreetmap.org
