# Enhancing traffic signal control with composite deep intelligence 

Zhongnan Zhao ${ }^{\mathrm{a}, \mathrm{b},{ }^{*}}$, Kun Wang ${ }^{\mathrm{c}}$, Yue Wang ${ }^{\mathrm{a}}$, Xiaoliang Liang ${ }^{\mathrm{a}}$<br>${ }^{\mathrm{a}}$ School of Computer Science and Technology, Harbin University of Science and Technology, China<br>${ }^{\mathrm{b}}$ School of Computer Science and Technology, Harbin Engineering University, China<br>${ }^{\mathrm{c}}$ Tianjin Jingwei Hirain Technologies Co., Ltd., China

## ARTICLE INFO

Keywords:
Traffic signal control
Composite intelligence
Graph neural networks
Deep reinforcement learning
Attention
Mechanisms


#### Abstract

Traffic signal control has always been a hot topic in the field of intelligent transportation. With the increasing complexity of urban traffic conditions due to urbanization, how to develop effective scheduling strategies to adapt to the changing traffic demands has become a key problem in current intelligent transportation. In light of this, this paper focuses on the traffic signal control problem at intersections and proposes a composite intelligent traffic signal control model based on heterogeneous graph neural networks with dual attention mechanisms and deep reinforcement learning. For the first time, the model incorporates the dual attention mechanism in graph neural networks into the traffic signal control, integrating graph neural networks with deep reinforcement learning techniques and traffic intersection scenarios. This allows for the construction of traffic condition models and the scheduling control of traffic resources, catering to the perception and decision-making needs in complex traffic environments. Firstly, the graph relationship representation of intersection resources is established, constructing the graph information structure for traffic flow and signal states. Then, a heterogeneous graph neural network is designed, incorporating both node-level and semantic-level dual attention mechanisms to characterize the traffic state and explore the relationships, enabling the extraction of explicit and implicit information in traffic intersections. Lastly, a deep reinforcement learning algorithm that combines Double Deep Q-Network (DDQN) and Dueling DQN is implemented to improve the algorithm's generalization and execution efficiency, enhancing the adaptability and stability of traffic signal scheduling in complex environments. Simulation tests are conducted on the SUMO simulation platform using real-world application datasets. Compared to four other similar traffic control model, the proposed model demonstrates performance advantages of more than 13\% in terms of average reward, average delay, queue length, and waiting time. This validates the effectiveness of the proposed model.


## 1. Introduction

As urban traffic continues to expand in scale, the transportation and facilities become more diverse, and the number of vehicles increases, leading to lane expansions, an increase in the number of roads, and frequent structural renewals. All of these factors contribute to the growing complexity of traffic conditions. Additionally, the rise in vehicle ownership, road capacity saturation limits, and bottleneck effects at intersections result in persistent traffic congestion, inhibiting the smooth flow of traffic and affecting people's travel experience. Consequently, research on intelligent traffic control is gaining attention in line with the development trend of smart cities. Traffic intersection signal control, as a critical node in the traffic system and a key determinant of traffic performance, has become a focal point of current research (Wei

## et al., 2021).

Research on traffic control systems has progressed alongside the development of the traffic environment. In the early stages of traffic signal control, the requirements for road conditions were relatively minimal, and fixed-time control was predominantly used. In the absence of historical traffic demand data, predefined timing schemes were employed based on models such as the classical Webster's method of timing (Yin et al., 2016), which utilized predetermined period and phase times. Furthermore, timing schemes were designed using historical data. For instance, Ma et al. (2021) analyzed the historical traffic demand at intersections and established the ratio of current phase duration to the predefined total phase cycle duration. Zhu et al. (2022) developed a corresponding traffic signal control timing scheme based on intersection traffic density. They modified the predefined signal timing scheme to

[^0]transition from the current phase to the next phase without altering the phase sequence. In the early 21st century, actuated control models gradually emerged to enhance traffic signal control efficiency as traffic demands increased. Actuated control (Nie et al., 2021) is a model that detects the presence of traffic demand to determine whether to switch the right-of-way to the next phase after the current phase has been granted the right-of-way and its minimum green time has expired. Based on actuated control for intersection traffic efficiency, Ghanim et al. (2020) introduced an alternative safety assessment model (SSAM) to evaluate the safety and operational efficiency of signal-controlled roundabouts. The model demonstrated that signal timing and phasing schemes can impact safety performance by adjusting potential traffic conflicts. Wu et al. (2022) proposed a volume-occupancy-based actuated signal control model, employing phase request actuation and updating control logic based on flow and average occupancy data. Despite these advancements, traditional timing and actuated control remain inefficient and inflexible, falling short of meeting current traffic signal control demands.

In recent years, the traffic system has evolved into a vital component of the information society. With the mature development of automation technology, adaptive traffic signal control (Haydari \& Yılmaz, 2020) system has been formed. It regulates traffic signals by dynamically sensing the traffic environment in real time. Game theory has proven to be a suitable method for addressing the coordinated control of urban traffic signals (Aragon-Gómez \& Clempner, 2020). To address the traffic control problem in road networks, Zhu et al. (2022) proposed a twolayer game approach based on trip data. At the same time reinforcement learning is constantly being integrated with traffic control. Guo \& Harmati (2020) combined game theory with a Q-learning algorithm in reinforcement learning (RL) to propose an adaptive traffic signal control model for single intersection signals. Abdoos (2020) introduced a dualmode intelligent framework utilizing adaptive control and reinforcement learning to effectively manage traffic congestion through independent and collaborative processes. In addition, machine learning methods have also been applied in this field, and Mao et al. (2021) proposed a new method to optimize the timing of traffic signals at urban intersections. They combine machine learning (ML) algorithms with optimization genetic algorithms (GA) to design an adaptive traffic control solution. While there have been significant advancements in traffic signal control research, there is still a need for more comprehensive traffic information modeling analysis indices and design models to address the scheduling requirements of complex scenarios. The current models are relatively limited and cannot adequately handle complex traffic situations.

As seen, traffic signal control has always been a hot topic in the field of intelligent transportation. With the increasing complexity of urban traffic conditions in the context of urbanization, it is crucial to develop effective scheduling strategies that can adapt to changes in traffic flow. Addressing the challenges faced by traffic signal control in the field of intelligent transportation, this paper proposes a Traffic Signal Control based on Heterogeneous Graph Attention Mechanism with Deep Reinforcement Learning (TSC-HGAM-DRL) model. This model applies the dual attention mechanism of graph neural networks, integrating graph neural networks with deep reinforcement learning (DRL) technology and traffic intersection scenarios. It enables the construction of a traffic condition model and the scheduling control of traffic resources, meeting the perception and decision-making needs for complex traffic environment conditions.

The main contributions of this paper are as follows:

1. The paper utilizes the graph structure information format to represent the road condition information of complex traffic intersections, addressing the non-Euclidean spatial complex information relationship property of the traffic system. This representation enables a comprehensive and accurate portrayal of the traffic state.
2. A heterogeneous traffic graph neural network model is designed, incorporating both node-level and semantic-level attention mechanisms. This model leverages graph neural networks and attention mechanisms to explore the potential features of traffic nodes and the relationship patterns of environment semantics. This allows for comprehensive feature extraction of traffic information and improves the perception of road condition information in various scenarios.
3. An improved deep reinforcement learning decision algorithm is proposed. Based on the integration of heterogeneous graph neural networks, the deep reinforcement learning algorithm is modified and optimized by combining DDQN and Dueling DQN. This approach ensures the stability of the scheduling algorithm while enhancing convergence, improving the decision efficiency of traffic signal control, and enhancing the scheduling performance at traffic intersections.

## 2. Related work

Aiming at the issue of traffic signal control, many scholars have conducted a series of studies from various perspectives. Their research mainly focuses on the information description of traffic intersections, sensing the operational state, and optimizing signal control.

In terms of intersection signal description, several studies (Xu et al., 2020; Zhang et al., 2020) have explored the partitioning of intersections into fixed-length grids and determining the presence of vehicles at each location through Boolean values. This discrete traffic state coding method allows for high-resolution representation of real intersection information. Li (2020) utilized images to describe traffic information at intersections. Additionally, Kumar et al. (2020) developed techniques to extract vehicle speed, acceleration, and traffic signal phase from snapshots of the current intersection. Another commonly used approach involves representing each lane's specific information, such as cumulative waiting time of the first vehicle, total number of vehicles within a certain distance of the intersection, queue length of vehicles, and signal phase duration, as average or total values in a state vector (Chu et al., 2019). Furthermore, some studies have employed the proportion of left-turning vehicles as intersection description information. Most of these studies use tensor forms or grid diagrams to represent intersection information, but they often overlook the correlation between intersection node information, leading to a lack of comprehensive traffic state description and limiting the efficiency of traffic control systems in complex conditions.

Traffic state perception relies on acquiring and analyzing multidimensional information about traffic intersections, which is often accomplished through deep models (Zamfirache et al., 2023). Xie et al. (2020) proposed a fully connected neural network that learns the traffic state using the current queue length and traffic flow as the state. Guo et al. (2021) represented vehicle location and speed information in the traffic environment as a class diagram based on discrete traffic state encoding. They employed a convolutional neural network (CNN) in deep reinforcement learning (DRL) to extract state features. Several studies (Sherstinsky, 2020; Zhang et al., 2021; Akhtar \& Moridpour, 2021) have concluded that traffic flow and signal schemes exhibit strong temporal correlation as time-series data. Incorporating recurrent neural network (RNN) into DRL-based signal control enables better utilization of the temporal variation characteristics among signal schemes. Most of these studies employ traditional backbone deep neural networks for traffic state awareness learning, which have limited capacity to learn nonEuclidean spatial representations of traffic conditions. Consequently, they fail to fully exploit potential information associations in traffic states and scenario-based information preferences at different traffic intersections, thereby constraining the performance of scheduling schemes and the accuracy of decisions.

In the field of decision optimization for traffic signal control, previous studies have primarily employed reinforcement learning models such as Deep Q-Network (DQN) (Ma et al., 2021) and cooperative multiintelligent (Li et al., 2021) as decision control algorithms. However, the DQN algorithm faces challenges in accurately estimating Q-values during training, leading to the development of various improvement
schemes. Tunc \& Soylemez (2023) combined fuzzy logic and deep Q-learning to enhance the stability and robustness of traffic signal control systems. Tan et al. (2020) utilized DDQN for learning traffic signal control strategies. To further enhance the robustness of traffic signal control systems, they introduced noise information to the queue length in the state set to improve the model's noise immunity in realistic road traffic conditions. Zhang et al. (2021) integrated Multi-Agent Reinforcement Learning (MARL) with game theory and proposed a multiintelligence deep reinforcement learning algorithm based on Nash equilibrium. They employed the equilibrium solution in the game as opposed to the optimal solution to find a relatively effective and reasonable traffic signal control strategy. The aforementioned studies mainly focused on algorithm design based on established decision objectives, with a relatively narrow implementation strategy. They lacked complex solution designs to address the integration of traffic condition information sensing and decision optimization, thereby limiting the improvement of comprehensive traffic control scheduling performance.

In recent years, significant progress has been made in the field of traffic signal control, with a number of influential studies emerging. Further analysis will be conducted on the latest research achievements in this field. Leal \& de Almeida (2023) proposed an active traffic signal control model using the Non-Dominated Sorting Genetic Algorithm. The objective of this approach is to automatically optimize traffic signals, taking into account various factors, such as minimizing average delay time. While this study achieved autonomous signal control, it lacked the ability to learn and acquire information from complex traffic intersection scenarios. Additionally, the model predominantly relied on the flexible use of limited rules, missing the capability to design efficient scheduling strategies. Wu et al. (2023) developed a prediction framework that combines LSTM and Bayesian Deep Learning models to address the signal prediction challenges at traffic intersections. The adoption of deep learning improved system robustness and advanced the exploration of data-driven models. However, this study focused solely on data analysis, neglecting the comprehensive design of the scheme model, including information collection, processing, and control, necessary for systematic scheduling model research. Fang et al. (2023) introduced a multi-agent reinforcement learning (MARL) approach to achieve adaptive traffic signal control and enhance traffic efficiency. Their approach focused on network-wide collaborative signal regulation and control by leveraging the correlation of multiple agents. Nonetheless, this study lacked the analysis and design of information acquisition, representation learning, and pattern processing techniques for complex traffic scenarios, preventing the formation of an effective data-driven scheduling model. The latest research endeavors have predominantly concentrated on adaptive traffic signal control, introducing innovative models and technologies to address current challenges in traffic control. While there has been a shift from algorithm optimization to model design, there is still a need for a comprehensive system model optimization scheme to effectively perceive and control complex scenarios in traffic systems.

Compared to existing research, this paper proposes a composite intelligent traffic signal control model that combines the dual attention mechanism, heterogeneous graph neural network, and deep reinforcement learning. The model aims to achieve a learning-based and optimized control strategy for traffic signal scheduling. Firstly, the integration of the graph neural network with deep reinforcement learning technology enables the construction of a road condition information model and the scheduling control of traffic resources. This integration caters to the perception and decision-making requirements of complex traffic environments. Secondly, a heterogeneous graph neural network model is designed based on the dual attention mechanism, operating at both the node level and semantic level. This model characterizes information and mines relationships in the traffic state, extracting both explicit and implicit patterns of traffic intersections. Lastly, a deep reinforcement learning algorithm is developed by combining DDQN and Dueling DQN. This algorithm enhances the generalization ability, execution efficiency, adaptability, and stability (Precup et al., 2021) of traffic signal scheduling in complex environments. In summary, this study surpasses the limitations of rule-based and fixed duration approaches in traditional traffic signal control. It offers more efficient traffic flow, shorter scheduling delays, and improves the overall performance of traffic systems. The proposed model holds significant potential in practical applications and can provide valuable references and improvement directions for urban traffic management and the construction of intelligent transportation systems.

## 3. Signal control model based on composite deep intelligence

In this paper, a traffic signal control model, TSC-HGAM-DRL, is proposed, combining the technical features of deep reinforcement learning and graph neural networks to accurately perceive traffic operations and make decisions. By leveraging the relational structure of the graph to construct traffic information, node-level and semantic-level attention mechanisms of the graph neural network are utilized to perceive and extract valuable information from the complex traffic state. Furthermore, an enhanced deep reinforcement learning model is employed to optimize decisions and control the traffic system.

The TSC-HGAM-DRL enables the traffic signal control system to adapt to complex road conditions and provide adaptive control. Section 3.1 will outline the framework of the system, Section 3.2 will elucidate the system's design, and Section 3.3 will present the detailed design of the functional modules.

### 3.1. System framework description

The traffic information control system based on the TSC-HGAM-DRL comprises a traffic intersection environment, traffic status representation, and traffic signal core control module, as depicted in Fig. 1. The traffic intersection environment serves as an adaptive scenario for signal scheduling, generating actual traffic and displaying its operational status. The traffic state representation primarily models the current intersection environment and constructs the traffic resource information model for the intersection. This model is then passed as input information to the signal core control module. The core module functions as an agent, enabling real-time sensing of the traffic operation situation in the intersection environment. It also extracts characteristic information and relationship patterns of the traffic state. Additionally, it implements an adaptive signal control decision scheme using the TSC-HGAM-DRL.

The implementation of the signal control decision scheme plays a crucial role in the scheduling operation scenario of the traffic intersection, effectively regulating the current traffic status. Simultaneously, incorporating information feedback from the road condition operation indicators allows the signal control agent to perform reward evaluation. This enables the formation of an efficient closed-loop adaptive adjustment mode, facilitating dynamic and efficient scheduling and control of the traffic conditions.

The signal control agent is composed of the TSC-HGAM-DRL model, which integrates a dual attention based graph neural network and a deep reinforcement learning that combines DDQN and DuelingDQN. These components serve as the state perception and decision center of the traffic signal control system. The graph neural network is responsible for extracting information-hidden correlation features in complex traffic states. By doing so, it comprehensively senses the current traffic situation and provides essential adaptive information for signal decisionmaking. The reinforcement learning based on the combination of DDQN and DuelingDQN, effectively addresses the overfitting problem that may arise during the training process of reinforcement learning. This enhances the algorithm's adaptability and enables it to deliver more efficient decision outputs for signal control. Based on this framework structure, detailed design plans will be provided below.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-04.jpg?height=945&width=1191&top_left_y=187&top_left_x=437)
Fig. 1. Framework of TSC-HGAM-DRL.

### 3.2. Traffic signal control system design

The traffic control system perceives, learns, and schedules traffic intersections through the representation of state information, the design of functional modules, and the generation of decision outputs.

### 3.2.1. Traffic intersection state representation

Currently, most deep reinforcement learning-based intelligent traffic signal control rely on the simple Euclidean spatial data representation form for traffic state representations. However, this form often falls short in capturing the complex information of intersection scenarios, forming effective relationship constructions, and producing informative outputs. To address these limitations and enhance the efficiency and accuracy of organizing traffic flow information, this paper adopts a graph structure information representation form for the traffic intersection state. By utilizing graph structure data, various irregular structural information of the complex environment can be captured. Additionally, through the establishment of nodes and edges, the characteristics and relationships between different samples can be fully and effectively expressed. This approach maximizes the representation of the object structure characteristics and related properties of the intersection environment.

First, the Discrete Traffic State Code (DTSE) technique is employed to acquire the traffic state of the intersection. Subsequently, the traffic state is represented using graph structure information. DTSE is a commonly used technique in recent years for gridding traffic intersections. This approach involves dividing the traffic intersection (as depicted in Fig. 2) into a grid and gathering precise information regarding the position and speed of each vehicle within the grid, as illustrated in Fig. 3. This operational information is then integrated to formulate the traffic flow status of each intersection.

Secondly, the traffic flow of the intersection is depicted through nodes, which include traffic signal lights, incoming lanes, and outgoing lanes. Fig. 4 showcases the specific road conditions of a two-way threelane four-way intersection environment.

The control state of the signal directly impacts the traffic flow diversion effect of the intersection. Therefore, the configuration of its state should fulfill various requirements. Firstly, the basic constraint of

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-04.jpg?height=571&width=594&top_left_y=1257&top_left_x=1206)
Fig. 2. Traffic intersection status.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-04.jpg?height=566&width=594&top_left_y=1957&top_left_x=1206)
Fig. 3. DTSE representation.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-05.jpg?height=588&width=719&top_left_y=187&top_left_x=207)
Fig. 4. Schematic diagram of intersection structure.

ensuring safe passage, which is elaborated in subsection 3.2.2, is taken into account. Different combinations correspond to different control states that facilitate the distribution of various traffic flows. Consequently, for the eight traffic lanes at the depicted typical intersection in Fig. 4, the signal phasing scheme is outlined in Fig. 5.

Signal nodes. The signal state can be further represented as a multidimensional binary vector. For instance, let's consider the traffic passage principle based on the location and flow direction. According to this principle, it is evident that flow direction 1 and flow direction 5 have green signals with the right-of-way at time $t$. Subsequently, the signal control state, denoted as $\boldsymbol{s}_{\text {signal }}$, corresponding to the traffic phase scheme, can be expressed as follows: $\boldsymbol{s}_{\text {signal }}^{\boldsymbol{t}}=[1,0,0,0,1,0,0,0,0]$.

Entrance lane node. The lanes within the traffic intersection are further subdivided into entry lanes and exit lanes. The entry lane node, denoted as $\boldsymbol{s}_{i n}^{i}$, represents the current traffic status of entry lane i. $\boldsymbol{s}_{i n}^{i}$ encompasses relevant information such as the number of vehicles $n_{i}$, queue length $l_{i}$, and average speed of vehicles in the lane $v_{i}$ within the specified range from the traffic intersection stop line. This is illustrated in Eq. (1).

$$
v_{\mathrm{i}}=\frac{1}{n_{i}} \sum_{j=1}^{n_{i}} v_{j}
$$

Where $v_{j}$ represents the speed of vehicle $j$ on the current lane $i$, the entrance lane node $s_{\text {in }}^{i}$ can be defined as a triplet, $s_{\text {in }}^{i}=\left(n_{i}, l_{i}, v_{i}\right)$.

Exit lane node. The exit lane node, denoted as $s_{\text {out }}^{i}$, indicates the traffic information state of exit lane $i$. It encompasses various influencing factors that impact the operational condition of the exit lane. These factors typically include the number of vehicles on the road $m_{o}$, the congestion level $w_{o}$, and the average speed of vehicles in the lane $v_{o}$, as demonstrated in Eq. (2).

$$
v_{o}=\frac{1}{m_{o}} \sum_{j=1}^{m_{o}} v_{j}
$$

This leads to the triadic representation of the exit lane node: $s_{\text {out }}^{i}=\left(m_{o}, w_{o}, v_{o}\right)$. Furthermore, the traffic state of the current intersection can be expressed as $\boldsymbol{S}_{\text {cross }}=\left(\boldsymbol{s}_{\text {in }}^{\mathbf{1}}, \boldsymbol{s}_{\text {in }}^{\mathbf{2}}, \boldsymbol{s}_{\text {in }}^{\mathbf{3}} \ldots \boldsymbol{s}_{\text {in }}^{\boldsymbol{p}}, \boldsymbol{s}_{\text {out }}^{\mathbf{1}} \boldsymbol{s}_{\text {out }}^{\mathbf{2}}, \boldsymbol{s}_{\text {out }}^{\mathbf{3}} \ldots \boldsymbol{s}_{\text {out }}^{\boldsymbol{q}} \boldsymbol{s}_{\text {signal }}^{\boldsymbol{t}}\right)$. Here, $p$ denotes the number of entry lanes of the current intersection, and $q$ denotes the number of exit lanes. The $\boldsymbol{S}_{\text {cross }}$ state includes not only the current information of each lane and vehicle but also the current traffic signal control state information. This approach enables a more comprehensive understanding of the real-time traffic status and facilitates the extraction of internal features and potential relationships within the intersection traffic status.

Finally, the obtained traffic state information is represented in the form of a graph structure, as depicted in Fig. 6. The graph structure representation of the intersection traffic state is denoted as $\boldsymbol{G}=(\boldsymbol{V}, \boldsymbol{E})$. Here, $\boldsymbol{V}$ represents the set of nodes in the graph, $\boldsymbol{V}=\left\{\boldsymbol{i}_{1}, \boldsymbol{i}_{2}, \boldsymbol{i}_{3}, \boldsymbol{i}_{4}, \boldsymbol{o}_{1}, \boldsymbol{o}_{2}, \boldsymbol{o}_{3}\right.$, $\left.\boldsymbol{o}_{\mathbf{4}}, \boldsymbol{t}_{\mathbf{0}}\right\}$. It consists of three types of nodes: traffic light node $\boldsymbol{t}_{\mathbf{0}}$, entrance

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-05.jpg?height=482&width=599&top_left_y=1191&top_left_x=1204)
Fig. 6. Intersection status.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-05.jpg?height=734&width=1193&top_left_y=1791&top_left_x=435)
Fig. 5. Four-Way Intersection Signal Phase Combination.

lane nodes $\left\{\boldsymbol{i}_{1}, \boldsymbol{i}_{2}, \boldsymbol{i}_{3}, \boldsymbol{i}_{4}\right\}$, and exit lane nodes $\left\{\boldsymbol{o}_{1}, \boldsymbol{o}_{2}, \boldsymbol{o}_{3}, \boldsymbol{o}_{4}\right\}$. E denotes the set of relationship types in the graph, $\boldsymbol{E}=\left\{\boldsymbol{R}_{\mathbf{1}}, \boldsymbol{R}_{\mathbf{2}}\right\}$, which comprises two types of relationships. $\boldsymbol{R}_{\mathbf{2}}\left(\boldsymbol{t}_{\boldsymbol{i}}, \boldsymbol{o}_{\boldsymbol{i}}\right)$ signifies the relationship between the traffic light node and the entrance lane node, while $\boldsymbol{R}_{\mathbf{2}}\left(\boldsymbol{t}_{\mathbf{i}}, \boldsymbol{o}_{\mathbf{i}}\right)$ represents the relationship between the traffic light node and the exit lane node. As a result, a heterogeneous graph representation structure emerges, encompassing three node types and two relationships. This heterogeneous graph $\boldsymbol{G}$ is further employed as the information input for the traffic signal agent module. It provides a comprehensive and accurate depiction of the traffic intersection status information, serving as a basis for subsequent relationship extraction and decision planning.

### 3.2.2. Signal decision scheme setting

The traffic signal agent module is responsible for determining the appropriate decision scheduling scheme based on the current traffic status to effectively guide traffic flow at the intersection. To illustrate this, let's consider a typical two-way, three-lane four-way intersection depicted in Fig. 4. Following the engineering principle of dividing phases for safe traffic flow, we have formulated a set of conflict-free phase schemes shown in Fig. 5. The design incorporates eight phases, and the corresponding phase set can be represented as $A=\{N G L, S G L$, WGL, EGL, NSG, WEG, NSL, WEL\}. The specific phase definitions can be found in Table 1.

The traffic signal agent module generates signal decisions based on the incoming traffic state and outputs the corresponding phase scheme. During the phase selection process, if the chosen result aligns with the current phase scheme, the current green light phase, denoted as $\boldsymbol{c}_{\boldsymbol{s}}^{\boldsymbol{g}}$, is executed. Otherwise, the transition phase (yellow light phase), referred to as $\boldsymbol{c}_{\boldsymbol{s}}^{\boldsymbol{y}}$, needs to be implemented first. For instance, the traffic light signal associated with the NGL phase is represented as NGL $=\{$ rrrrrrrGG $\}$, and the transition phase is represented as $\boldsymbol{c}_{\boldsymbol{s}}^{\boldsymbol{y}}=\{$ rrrrrrryy $\}$. Here, " $\boldsymbol{G}$ " signifies green for straight or left turns, "g" indicates green for right turns, "r" represents red, and "y" stands for yellow. The light color sequence follows the order of "north-south-east-west," considering a total of 12 lanes, with the right-turn lane consistently displaying green. Please refer to Table 2 for an overview of the signal phase switching scenarios.

### 3.2.3. Traffic intersection condition evaluation

In the process of scheduling control at traffic intersections, traffic condition evaluation plays a crucial role as an integral component of adaptive closed-loop traffic signal control. It aids the system in establishing a continuous and effective feedback loop to enhance the system's regulatory objectives. Moreover, traffic condition evaluation directly reflects the adaptation effectiveness of the control system in response to the operational dynamics of the scenario.

In the design process, road condition evaluation is quantified and utilized as a reward value to inform control decision-making. The reward value serves as a crucial element in achieving the desired outcomes and enabling the final convergence of deep reinforcement learning. By properly defining the reward, traffic signals can adopt the most effective behavioral strategies. In the context of deep reinforcement learning for traffic signal control, the reward function primarily incorporates indicators such as waiting time difference, delay time dif-

Table 1
Definition of phase sets.
| Phases | Decision-making approach |
| :--- | :--- |
| NGL | Southbound straight left turn passage |
| SGL | Straight northbound left turn passage |
| WGL | Straight eastbound left turn to pass |
| EGL | Straight westbound left turn passage |
| NSG | North-south straight through the traffic |
| WEG | Straight east-west passage |
| NSL | North-south left turn traffic |
| WEL | Straight north-south passage |


Table 2
Phase switching and signal light changes.
| Plans | Current phase light color status | Transition light color status after switching |
| :--- | :--- | :--- |
| Plan 1 | gGGgrrgrrgrr | gyygrrgrrgrr |
| Plan 2 | grrgGGgrrgrr | grrgyygrrgrr |
| Plan 3 | grrgrrgGGgrr | grrgrrgyygrr |
| Plan 4 | grrgrrgrrgGG | grrgrrgrrgyy |
| Plan 5 | gGrgrrgGrgrr | gyrgrrgyrgrr |
| Plan 6 | grrgGrgrrgGr | grrgyrgrrgyr |
| Plan 7 | grGgrrgrGgrr | grygrrgrygrr |
| Plan 8 | grrgrGgrrgrG | grrgrygrrgry |


Note: The sequence of the signal is "North Southeast West", the duration of the plan phase is the 30 s, and the duration of the transition phase is 3 s.
ference, and queue length. However, these indicators often lack adaptability to complex scenarios and fail to provide comprehensive and effective feedback across multiple scenarios. To address this limitation, this paper introduces a multi-indicator coefficient weighting scheme. By assigning weights and summing the waiting time difference, delay time difference, queue length difference, and other factors, a combined reward value function is obtained, as demonstrated in Eq. (3).

$$
r=k_{1}{ }^{*} r_{\text {queue }}+k_{2}{ }^{*} r_{\text {waitTime }}+k_{3}{ }^{*} r_{\text {halting }}+k_{4}{ }^{*} r_{\text {phase }}
$$

The variable $r_{\text {queue }}$ represents the sum of the queue length for each lane at the decision point. The variable $r_{\text {waitTime }}$ indicates the difference in accumulated vehicle waiting time between adjacent decision points. For instance, if the current decision point is $t+1$, then $r_{\text {waitTime }}$ is calculated as $r_{\text {waitTime }}=w_{t+1}-w t$ if $r_{\text {waitTime }}<0$, it signifies that the road network is smoother compared to before; otherwise, it indicates an increase in road network congestion. $r_{\text {halting }}$ corresponds to the sum of the number of waiting cars in each lane at the decision point. $r_{\text {phase }}$ signifies whether the selected action at the current decision point will result in phase switching. If a phase switch occurs, $r_{\text {phase }}$ is assigned a value of 1; otherwise, it is set to 0. The parameter $k$ is dependent on the specific scenario preference.

### 3.3. TSC-HGAM-DRL

Starting from the objective of traffic signal control, this paper proposes the TSC-HGAM-DRL, which comprises two main components: a Heterogeneous Graph Attention Mechanism (HGAM) and a deep reinforcement learning algorithm that combines DDQN and DuelingDQN. These components are utilized to achieve the fusion of traffic intersection state sensing and scheduling decision.

### 3.3.1. HGAM

Traditional deep neural networks, such as CNN, and RNN, are primarily designed for processing regular Euclidean spatial data information. However, they lack effective support for capturing node and relationship structure information in traffic intersections. In contrast, graph neural networks are capable of effectively learning graphstructured data, extracting and exploring features and patterns, and fulfilling the requirements of graph learning tasks, such as clustering and prediction. Therefore, this paper employs a graph neural network model to process the graph-structured information of traffic intersections. This approach aims to achieve improved results in processing structured data and accomplish the embedded characterization of intersection nodes, relationships, and related features. The HGAM primarily consists of two parts: acquiring graph structure information and extracting traffic state graph features.

1. Obtaining the graph structure information: Based on Fig. 6 in Section 3.2.1, a graphical representation of the intersection traffic state $\boldsymbol{G}=(\boldsymbol{V}, \boldsymbol{E})$ can be obtained. This representation corresponds to a heterogeneous graph consisting of three node types and two relationships. In this representation, $\boldsymbol{V}$ represents the set of state nodes $\boldsymbol{V}=\left\{\boldsymbol{i}_{1}, \boldsymbol{i}_{2}, \boldsymbol{i}_{3}, \boldsymbol{i}_{4}, \boldsymbol{o}_{1}\right.$,
$\left.\boldsymbol{o}_{2}, \boldsymbol{o}_{3}, \boldsymbol{o}_{4}, \boldsymbol{t}_{0}\right\}$, which includes the traffic light state node $\boldsymbol{t}_{0}$, the entrance lane state node set $\left\{\boldsymbol{i}_{1}, \boldsymbol{i}_{2}, \boldsymbol{i}_{3}, \boldsymbol{i}_{4}\right\}$, and the exit lane state node set $\left\{\boldsymbol{o}_{1}, \boldsymbol{o}_{2}, \boldsymbol{o}_{3}\right.$, $\left.\boldsymbol{o}_{\mathbf{4}}\right\}$. Meanwhile, $\boldsymbol{E}$ denotes the set of relation types $\boldsymbol{E}=\left\{\boldsymbol{R}_{\mathbf{1}}, \boldsymbol{R}_{\mathbf{2}}\right\}$, where $\boldsymbol{R}_{\mathbf{1}}\left(\boldsymbol{t}_{\boldsymbol{i}}, \boldsymbol{i}_{\boldsymbol{i}}\right)$ represents the relationship between traffic light nodes and entrance lane nodes, and $\boldsymbol{R}_{\mathbf{2}}\left(\boldsymbol{t}_{\mathbf{i}}, \boldsymbol{o}_{\mathbf{i}}\right)$ signifies the relationship between traffic light nodes and exit lane nodes. The graphical representation of $G$ allows for a quantitative depiction of the traffic scene information, which serves as input for the graph model for further computation. This graph structure information not only captures the edge characteristics of nodes, but also illustrates the connections between nodes of the same or different types. Consequently, it facilitates subsequent models in acquiring features and learning patterns for various traffic scene scenarios.
2. Traffic state graph feature extraction: The graph structure exhibits dependencies between its vertices and edges, and the distinctions among different traffic scenarios determine the feature patterns of nodes and their relationships. Therefore, HGAM combines the graph convolutional neural network (GCN) with an attention mechanism to learn the state features of the traffic network intersection environment. This approach enables the extraction of meaningful features from the graph, taking into account the specific relationships and dependencies within the traffic scene.

The GCN has the ability to learn the representation of the target node through iterative propagation of information from its neighboring nodes until reaching a stable state. This process is facilitated by utilizing the convolutional kernel of the GCN, as shown in Eq. (4).

$$
h^{l+1}=\sigma\left(D^{-1 / 2} A D^{-1 / 2} h^{l} W^{l}\right)
$$

Where $\boldsymbol{h}^{\mathbf{1}}$ and $\boldsymbol{h}^{\mathbf{l}+1}$ represent the node representation of layer $l$ and $l+1$, respectively. $\boldsymbol{D}$ represents the degree matrix, and $\boldsymbol{A}$ represents the adjacency matrix as illustrated in Fig. 7. The messaging steps of the GCN are depicted in Fig. 8.

Each node in the graph receives messages from all the nodes in its neighborhood, denoted as $\boldsymbol{N}(k)$. These messages are generated by applying the message function $\boldsymbol{m}($.$) to the hidden states of the pairs of$ nodes in the graph. Subsequently, the messages are further combined using the aggregation function, as shown in Eq. (5). The update function $\boldsymbol{u}($.$) is then applied to calculate the new hidden state of each node, as$ demonstrated in Eq. (6).

$$
M_{k}^{t+1}=\sum_{i \in N(k)} m\left(h_{k}^{t}, h_{k}^{t}\right)
$$

$$
h_{k}^{t+1}=u\left(h_{k}^{t}, M_{k}^{t+1}\right)
$$

The functions $\boldsymbol{m}($.$) and \boldsymbol{u}($.$) are obtained through neural network$ learning. After multiple iterations, the final node state is outputted using the readout function. This allows for the extraction of traffic state information from the homogeneous graph. The representation of the node feature of node $k$ in the propagation process of the $(t+1)$ th layer is denoted as $\boldsymbol{h}_{k}^{\boldsymbol{t}+\mathbf{1}}$.

As the traffic state representation graph constructed in this paper is a

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-07.jpg?height=338&width=601&top_left_y=187&top_left_x=1199)
Fig. 8. GCN messaging.

heterogeneous graph with multiple node types and relationships, managing the information iteration within this graph requires treating each relationship as a homogeneous graph. The node information is then passed through a two-level circular traversal approach, where each relationship is traversed, neighboring features of each node are combined for fusion, and the central node features from the upper level are added. This results in the convolution formula for the heterogeneous graph, as demonstrated in Eq. (7).

$$
h_{i}^{l+1}=\sigma\left(\sum_{r \in E} \sum_{j \in N_{i}^{r}} \frac{1}{C_{i, r}} W_{r}^{(l)} h_{j}^{(l)}+W_{o}^{(l)} h_{i}^{(l)}\right)
$$

where $\boldsymbol{E}$ is the set of relations $\left\{\boldsymbol{R}_{\mathbf{1}}, \boldsymbol{R}_{\mathbf{2}}\right\}, \boldsymbol{N}_{\boldsymbol{i}}^{\boldsymbol{r}}$ represents the set of neighboring nodes of node i under relation $\boldsymbol{R}_{\boldsymbol{i}}, \boldsymbol{C}_{\mathbf{i}, \mathbf{r}}$ is a constant, and $\boldsymbol{W}_{\boldsymbol{r}}$ is a model parameter, defined as shown in Eq. (8).

$$
W_{r}^{(l)}=\sum_{b=1}^{b^{n}} a_{r, b}^{(l)} V_{b}^{(l)}
$$

where $b^{n}$ represents the number of relations in the set $R, V_{\mathrm{b}}$ is the parameter relation matrix of the decomposition at $b$, and the decomposition factor $a_{r, b}^{(l)}$ forms a pair of correlation coefficients associated with the relation type $\boldsymbol{R}_{\boldsymbol{i}}$. In this case, various relations share the parameters of $\boldsymbol{V}_{\boldsymbol{b}}$.

When performing the convolution operation in GCN, the weights on the edges remain fixed for each fusion. However, when the central node aggregates information from its neighbor nodes under the same relation $\boldsymbol{R}_{\boldsymbol{i}}$, the importance of each neighbor node to the central node may vary. The preference for each relationship depends on the specific situation. For instance, under the relationship $\boldsymbol{R}_{\mathbf{1}}$, the importance of node $\boldsymbol{i}_{\mathbf{1}}$ and node $\boldsymbol{i}_{\mathbf{2}}$ to the central node $\boldsymbol{t}_{\boldsymbol{0}}$ may not be equal. Similarly, the neighbor nodes of node $\boldsymbol{t}_{\boldsymbol{0}}$ under the relationship $\boldsymbol{R}_{\mathbf{1}}$ and the neighbor nodes under the relationship $\boldsymbol{R}_{\mathbf{2}}$ have differing levels of importance to $\boldsymbol{t}_{\boldsymbol{0}}$.

To better capture hidden features in different traffic state patterns, this paper introduces a dual attention mechanism in the heterogeneous graph neural network model. This mechanism includes a node-level attention mechanism, which focuses on the varying importance of neighbor nodes to the central node under the same relationship. Additionally, a semantic-level attention mechanism is employed to account

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-07.jpg?height=420&width=1098&top_left_y=2110&top_left_x=482)
Fig. 7. GCN convolution kernel calculation.

for the differences in importance of neighbor nodes to the central node under different relationships. This dual attention mechanism enhances the model's ability to extract meaningful information from the heterogeneous graph.

The neural network structure of HGAM is illustrated in Fig. 9. The overall framework comprises three main components: 1) the input of environmental information; 2) the first graph convolutional layer, which incorporates the node-level attention mechanism; 3) the second graph convolutional layer, which incorporates the semantic-level attention mechanism. Finally, the set of output node-embedded representations is fed into the DRL algorithmic framework.

1. Under the predefined relation $r$, an attention fusion is performed at the neighboring node level to obtain the node-embedded representation of each node, utilizing the node-level attention mechanism.
2. After obtaining node-level embedded expressions using the nodelevel attention mechanism, attention fusion between different relations $E$ occurs to generate node-level embedded expressions based on the semantic-level attention mechanism obtained under different relations $R$. The specific steps are as follows:
(1) In the node-level attention mechanism, the feature conversion of different types of nodes is performed. The features of different types of nodes are denoted as $\boldsymbol{h}_{\boldsymbol{i}}$, and a dimensional conversion matrix $\boldsymbol{M}_{\boldsymbol{i}}^{\boldsymbol{r}}$ is defined in order to unify the different node types into a shared feature space. After mapping, the feature vector is represented as $\boldsymbol{h}^{\prime}{ }_{\boldsymbol{i}}$, as shown in Eq. (9).

$$
h_{i}^{\prime}=M_{i}^{r} h_{i}
$$

(2) The values of attention weights on neighboring edges $(i, j)$ under different relations $r$ are defined, as shown in Eq. (10), to determine the importance of node $j$ to node $i$ under relation $r$.

$$
e_{i j}^{\mathrm{r}}=\operatorname{att}_{\text {node }}\left(\mathrm{h}_{i}^{\prime}, \mathrm{h}_{j}^{\prime} ; r\right)
$$

Based on this, the importance between nodes under different relations $r$ can be obtained. For example, $\left\{\boldsymbol{e}^{r \mathbf{0}}{ }_{\mathbf{t O i} \mathbf{1}, \boldsymbol{e}^{r \mathbf{0}}}{ }_{\mathbf{t O i} \boldsymbol{2}, \boldsymbol{e}^{r \mathbf{0}}}{ }_{\mathbf{t O i} \mathbf{3}, \boldsymbol{e}^{\boldsymbol{r 0}}}{ }_{\mathbf{t O i} \boldsymbol{4}}\right\}$, where $r_{0}=R_{1}$, indicates the importance of entrance lane nodes $\boldsymbol{i}_{\mathbf{1}}, \boldsymbol{i}_{\mathbf{2}}, \boldsymbol{i}_{\mathbf{3}}, \boldsymbol{i}_{\mathbf{4}}$ to traffic light node $\boldsymbol{t}_{\boldsymbol{0}}$ under relation $\boldsymbol{R}_{\boldsymbol{1}}$.
(3) The importance $\boldsymbol{e}_{\boldsymbol{i} \boldsymbol{j}}^{\boldsymbol{r}}$ obtained under the relation $r$ is normalized, as shown in Eq. (11).

$$
\alpha_{i j}^{r}=\operatorname{softmax}_{j}\left(e_{i j}^{\mathrm{r}}\right)=\frac{\exp \left(\sigma\left(\alpha_{r}^{T}\left[\mathrm{~h}_{i}^{\prime} \| \mathrm{h}_{j}^{\prime}\right]\right)\right)}{\sum_{k \in N_{i}^{\prime}} \exp \left(\sigma\left(\alpha_{r}^{T}\left[\mathrm{~h}_{i}^{\prime} \| \mathrm{h}_{k}^{\prime}\right]\right)\right)}
$$

where $\boldsymbol{a}_{\boldsymbol{r}}^{\boldsymbol{T}}$ is the node-level attention vector, which is a model parameter to be learned. $\boldsymbol{N}_{\boldsymbol{i}}^{\boldsymbol{r}}$ denotes the set of neighboring nodes of node $i$ under relation $r$, and the final $\boldsymbol{a}_{\boldsymbol{i} \boldsymbol{j}}^{\boldsymbol{r}}$ represents the weight values of different neighboring nodes to the central node under relation $r$. For instance, $\left\{a^{r 0}{ }_{T 0 I 1}, a^{r 0}{ }_{T 0 I 2}, a^{r 0}{ }_{T 0 I 3}, a^{r 0}{ }_{T 0 I 4}\right\}$, where $r_{0}=R_{1}$, represents the weight values of entrance lane nodes $\boldsymbol{i}_{\boldsymbol{1}}, \boldsymbol{i}_{\boldsymbol{2}}, \boldsymbol{i}_{\boldsymbol{3}}, \boldsymbol{i}_{\boldsymbol{4}}$ to traffic light node $\boldsymbol{t}_{\boldsymbol{0}}$ under relation $\boldsymbol{R}_{\mathbf{1}}$.
(4) From the above, it can be seen that the node-embedded representation of node $i$ can be obtained by performing a weighted summation of its mapped neighbors based on relation $r$, as shown in Eq. (12).

$$
Z_{i}^{r}=\sigma\left(\sum_{j \in N_{i}^{r}} \alpha_{i j}^{r} \mathbf{h}_{j}^{\prime}\right)
$$

This gives the set of all node-embedded representations under the nodelevel attention-based mechanism: $\left\{Z^{r 1}{ }_{T 0}, Z^{r 2}{ }_{t 0}, Z^{r 1}{ }_{i 1}, Z^{r 1}{ }_{i 2}, Z^{r 1}{ }_{i 3}, Z^{r 1}{ }_{i 4}\right.$, $\left.Z^{r 2}{ }_{o 1}, Z_{o 2}^{r 2}, Z^{r 2}{ }_{o 3}, Z^{r 2}{ }_{o 4}\right\}$.

After obtaining the node-embedded representation under the nodelevel attention-based mechanism, the node state is updated according to the given relation $r$. The resulting importance $\omega_{r p}$ of each relation $r$ based on the semantic-level attention mechanism is obtained, as shown in Eq. (13):

$$
\omega_{r_{p}}=\frac{1}{|v|} \sum_{i \in V} q^{T} \cdot \tanh \left(W Z_{i}^{r_{p}}+b\right)
$$

where $q$ represents the semantic-level attention vector, and $W$ and $b$ are regular parameters shared by all relations $r$. Then, the weights corresponding to each relation are obtained by normalizing Eq12, as shown in Eq. (14).

$$
\beta_{r_{p}}=\frac{\exp \left(w_{r_{p}}\right)}{\sum_{p=1}^{p} \exp \left(w_{r_{p}}\right)}
$$

The embedded representations under different relationships were further aggregated, and the aggregation results were obtained as shown in Eq. (15):

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-08.jpg?height=790&width=1593&top_left_y=1738&top_left_x=237)
Fig. 9. Neural network structure of HGAM.

$$
Z=\sum_{p=1}^{p} \beta_{r_{p}} Z_{r_{p}}
$$

This results in the final set of node-embedded representations for all nodes based on the semantic-level attention mechanism: $\left\{\boldsymbol{Z}_{\mathbf{t 0}}, \boldsymbol{Z}_{\mathbf{i 1}}, \boldsymbol{Z}_{\mathbf{i 2}}, \boldsymbol{Z}_{\mathbf{i 3}}\right.$, $\left.Z_{i 4}, Z_{o 1}, Z_{o 2}, Z_{o 3}, Z_{o 4}\right\}$.

Based on the node-level and semantic attention mechanisms, the loss function can be defined as shown in Eq. (16):

$$
L=-\sum_{l \in y_{L}} Y^{l} \ln \left(C Z^{l}\right)
$$

The dual attention mechanism of the graph neural network can extract features from the traffic state graph, enabling the comprehensive extraction of information about the traffic intersection environment state. This effectively enhances the perception of the traffic state, providing decision support for signal control schemes.

The information constructed from the traffic intersection scene exhibits non-Euclidean characteristics. Additionally, there are complex associations and dependencies between the nodes, making it challenging for traditional machine learning models to directly handle such relational data. However, graph neural networks excel at considering the neighbor relationship between nodes. By employing message passing and aggregation techniques, these networks effectively characterize the information and capture the structural features of the relational data. Consequently, they provide a more comprehensive input for reinforcement learning, enriching the information available for decision-making.

HGAM has the capability to generate a low-dimensional feature representation for each node. This representation incorporates both local and global information, enabling it to capture the significant features of each node more effectively. By utilizing these feature representations as inputs for reinforcement learning, the algorithm gains access to richer state information, thereby enhancing its understanding and decision-making capabilities. The parameter information for HGAM can be found in Table 3.

### 3.3.2. Deep reinforcement learning algorithm based on the combination of DDQN and Dueling DQN

In this paper, we propose a deep reinforcement learning algorithm that combines DDQN and Dueling DQN based on the characteristics of traffic signal control. Deep reinforcement learning, which is an artificial intelligence model closer to human thinking, utilizes deep neural networks to extract features from input states. It uses expected return evaluation to fit the state-action value function during informationaware interactions, aiming to achieve the optimal strategy for the target. In this study, HGAM is adopted as the deep neural network for the proposed DRL algorithm. The action-value function $\boldsymbol{Q}(\boldsymbol{G}, \boldsymbol{a})$ is iteratively learned by extracting features from the traffic state graph $\boldsymbol{G}$ using HGAM. This allows for optimal decisions to be made for signal control.

The DDQN and Dueling DQN, which are based on the DQN, enhance the training method and model structure of the DQN individually. However, when it comes to optimizing the traffic signal control problem,

Table 3
HGAM Model parameters.
| Parameters | Value |
| :--- | :--- |
| In_dim | 3 |
| Hidden_dim1 | 15 |
| Hidden_dim2 | 10 |
| Action_dim | 8 |
| Out_dim | 3 |
| Normalize | True |
| Bias | True |
| Learning rate | 0.0001 |
| Optimizer | Adam |
| Batch size | 128 |
| Epoch | 120 |
| Activation function | Relu |


a single algorithm still exhibits certain limitations. To address this issue, this paper combines the DDQN and Dueling DQN algorithms, adjusting the method of updating the Q-value and compensating for their respective shortcomings simultaneously.

The structure of the DDQN algorithm resembles that of DQN; however, it incorporates two separate $Q$-functions. Each $Q$-function is capable of updating the next state by utilizing the value of the other $Q$ function. The $Q$-value update process for the second $Q$-function is illustrated in Eq. (17).

$$
y=r+\gamma Q_{2}\left(\phi\left(s^{\prime}\right), \operatorname{argmax} Q_{1}\left(\phi\left(s^{\prime}\right), a, w_{1}\right), w_{2}\right)
$$

Where $r$ represents the immediate reward, $Q_{1}$ is the current network, $Q_{2}$ is the target network, and $w_{1}$ and $w_{2}$ represent the parameters of the current and target networks, respectively. Additionally, $\gamma$ is the decay factor, which $\phi\left(s^{\prime}\right)$ relates to the next state.

DDQN can effectively address the issue of overestimation. However, it has a limitation in that its output is solely related to the action value of each action in a given state, disregarding the action advantage value. This calculation, therefore, lacks completeness. When both the state value and the action advantage value significantly impact the $Q$-value, the single-branch network structure of DDQN fails to simultaneously obtain accurate representations of both the state value and the action advantage value. As a result, the accuracy of the generated result is compromised, necessitating further optimization. To address this limitation, we combine DDQN with Dueling DQN. Dueling DQN improves upon the network structure of the DQN algorithm by introducing a new architecture that decomposes the computation of the value function into two components: the state value function and the action dominance function. However, Dueling DQN still inherits the action value function update method from the DQN algorithm, which leads to bias maximization and the tendency to overestimate the estimated action value.

Taking into account the limitations of the aforementioned algorithms, this paper integrates DDQN and Dueling DQN into the reinforcement learning model proposed in the TSC-HGAM-DRL algorithm. The architecture of DDQN involves the simultaneous utilization of two $Q$-networks: one serves as the primary network responsible for action selection, while the other is the target network for computing the target $Q$-value. This approach successfully addresses the issue of overestimation in deep reinforcement learning algorithms. Additionally, the inclusion of Dueling DQN aims to enhance the performance of deep reinforcement learning algorithms by optimizing the neural network structure.

The designed algorithm framework is shown in Fig. 10, which consists of three main components: the main network, the target network, and the experience pool.

The main network component is primarily implemented using HGAM, as depicted in Fig. 10. The input consists of the traffic state of the traffic intersection. Firstly, the HGAM convolution operation is applied to this input, resulting in the set $\boldsymbol{Z}$, which represents the nodes in the traffic state. Then, $\boldsymbol{Z}$ is flattened and passed through fully-connected layer 1 for further processing. The conversion process can be represented by Eq. (18).

$$
h=\sigma(W Z+b)
$$

where $\boldsymbol{Z}$ is the output of the HGAM network, $W$ is the weight matrix of the fully connected layer, and $\boldsymbol{b}$ is the bias vector.

Subsequently, Dueling DQN technique is used to divert the abstract features extracted from the fully connected layer 2 into two branches,i. e., the state network flow $\boldsymbol{V}(\boldsymbol{G})$, as shown in Eq. (19):

$$
V(G)=W_{v} \varphi(G)
$$

where $\boldsymbol{V}(\boldsymbol{G})$ denotes the state-value function, $\boldsymbol{W}_{\boldsymbol{v}}$ is the weight parameter of the state-value function, $\boldsymbol{\varphi}(\boldsymbol{G})$ is the abstract feature representation after processing by the fully connected layer 2. and the action

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-10.jpg?height=786&width=1115&top_left_y=189&top_left_x=469)
Fig. 10. Framework based on DDQN, Dueling DQN.

dominance network flow $\boldsymbol{A}(\boldsymbol{G}, \boldsymbol{a})$, as shown in Eq. (20):

$$
A(G, a)=W_{a} \varphi(G, a)
$$

where $\boldsymbol{A}(\boldsymbol{G}, \boldsymbol{a})$ denotes the action dominance function, $\boldsymbol{W}_{\boldsymbol{a}}$ is the weight parameter of the action dominance function, and $\boldsymbol{\varphi}(\boldsymbol{G}, \boldsymbol{a})$ is the feature representation after the joint processing of the abstract feature representation with the action $\boldsymbol{a}$.

Finally, branch aggregation is performed to calculate the $\boldsymbol{Q}(\boldsymbol{G}, \boldsymbol{a})$ value for each action. Furthermore, the DDQN technique is incorporated to separate the action selection and value function computation of the signaling agent. This is accomplished by utilizing both the main and target networks, where the main network is responsible for selecting the traffic signal control phases, and the target network is utilized to compute the $\boldsymbol{Q}(\boldsymbol{G}, \boldsymbol{a})$ values.

The target network and the main network share the same internal structure to facilitate the training of the main network and prevent repeated oscillations in the $Q$-value of the reinforcement learning output. Simultaneously, the experience pool is sampled using a Priority Experience Replay (PER) strategy that incorporates two techniques: Stochastic Prioritization and Importance-Sampling Weights. The Stochastic Prioritization technique maximizes the utilization of samples with large TD-error of the value function while also ensuring sample diversity. Additionally, the importance sampling weights serve to slow down the parameter updates, ensuring the stability of the learning process. This results in the sampling probability formula for sample $p_{j}$ in the empirical pool, as shown in Eq. (21):

$$
p_{\mathrm{s}}(j)=\frac{p_{j}}{\sum_{i}\left(p_{i}\right)}
$$

Where $p_{s}(j)$ determines the sampling probability of the sample $j$ in the experience pool, and $p_{j}$ represents the priority of the sample j in the initialized experience pool.

The experience pool serves primarily as a storage for a limited number of training samples, recording the rewards and state updates for each interaction with the environment. This facilitates the calculation of target values at a later stage. In this study, each experience record includes the state $\boldsymbol{G}$ and $\boldsymbol{G}^{\prime}$ before and after the decision point, the action taken $a$, and the feedback reward $r$. Together, these components form a complete experience record $e$ represented as $\left(\boldsymbol{G}, \boldsymbol{a}, \boldsymbol{G}^{\prime}, \boldsymbol{r}\right)$. Here, $G$ represents the traffic state at the current moment, $\boldsymbol{G}$ ' represents the traffic state at the next moment, and $a$ and $r$ represent the signal phase and the reward value obtained at the current moment, respectively.

To prevent poor training outcomes caused by excessive coupling in the training process, the main network utilizes the Dueling DQN to decouple the traffic signal action selection and the calculation of the state-action value function. In Dueling DQN, the features extracted by HGAM from the traffic state are divided into two parts. The first part is solely related to the traffic state, independent of the specific signal action $a$ to be taken. This component is denoted as the value function $\boldsymbol{V}(\boldsymbol{G}$, $\boldsymbol{\omega}, \boldsymbol{a})$ and represents the state value of the traffic state $\boldsymbol{G}$ given the current network parameters. Its purpose is to assess whether being in a particular traffic state is beneficial for attaining the expected cumulative rewards in the future. The second part is associated with both the traffic state $\boldsymbol{G}$ and the signal action $a$. It is denoted as the dominance function $\boldsymbol{A}$ ( $\boldsymbol{G}, \boldsymbol{\omega}, \boldsymbol{a}, \boldsymbol{\beta}$ ), where/ represents the parameters of the current network. This dominance function reflects the significance of each potential signal action for the current traffic state. Thus, the Dueling DQN value function is expressed in Eq. (22).

$$
Q(G, a, \omega, \alpha, \beta)=V(G, \omega, \alpha)+A(G, a, \omega, \beta)
$$

Where $\omega$ represents the network parameter of the common component, $\alpha$ represents the network parameter of the action value function component, and $\beta$ represents the network parameter of the unique component of the dominance function.

In turn, the action value function $\boldsymbol{Q}(\boldsymbol{G}, \boldsymbol{\alpha} ; \boldsymbol{\theta})=\boldsymbol{Q}(\boldsymbol{G}, \boldsymbol{\alpha}, \boldsymbol{\omega}, \boldsymbol{\alpha}, \boldsymbol{\beta}, \boldsymbol{\theta})$ of the current state of the master network in DDQN and the action value function $\boldsymbol{Q}\left(\boldsymbol{G}, \boldsymbol{\alpha} ; \boldsymbol{\theta}^{-}\right)=\boldsymbol{Q}\left(\mathbf{G}, \boldsymbol{\alpha}, \boldsymbol{\omega}, \boldsymbol{\alpha}, \boldsymbol{\beta}, \boldsymbol{\theta}^{-}\right)$of the target state of the target network can be obtained. The optimal solution is obtained by calculating the extreme value of the difference between the minimized target $\boldsymbol{Q}\left(\boldsymbol{G}, \boldsymbol{\alpha} ; \boldsymbol{\theta}^{-}\right)$value and the current $\boldsymbol{Q}(\boldsymbol{G}, \boldsymbol{\alpha} ; \boldsymbol{\theta})$ value, as shown in Eq. (23):

$$
\begin{aligned}
& \delta=\gamma+\max _{a} Q\left(G^{\prime}, a^{\prime} ; \theta^{-}\right)-Q(G, a ; \theta) \\
& \theta^{-}=\partial \theta^{-}+(1-\partial) \theta
\end{aligned}
$$

Where the parameter $\boldsymbol{\theta}^{-}$in the target network is updated based on $\boldsymbol{\theta}$, following Eq. (24). $\partial$ represents the update rate of the target network, which indicates the level of influence of the latest parameter on the target network. $\gamma$ represents the discount factor. $\boldsymbol{G}$ and $\boldsymbol{G}^{\prime}$ denote the current and next traffic states, respectively.

Based on the aforementioned design, the loss function of the deep neural network in this algorithm is further defined using Mean Squared

Error (MSE), as depicted in Eq. (25).

$$
\operatorname{Loss}(\theta)=\frac{1}{2} \sum_{i=1}^{N} \delta^{2}
$$

The reinforcement learning process proposed in this paper can be described as follows:

Construct the overall model framework and adopt the DDQN algorithm. Introduce the target network to enhance training stability. Periodically update the target network by copying the parameters from the current network. Incorporate the Dueling DQN network, which consists of two components: a value function network for estimating the state value function, and a dominance function network for estimating the dominance function of each action. Implement experience replay, where the agent's experiences in the environment are stored in an experience pool and randomly sampled for training. Train the network by optimizing it with MSE. Update the network parameters using the gradient descent. Execute the strategy by utilizing the trained model. Given the current state, the trained Dueling DQN network is used to select the optimal action for traffic signal control.

This paper utilizes a decision control algorithm for the proposed traffic signal control model, which combines DDQN and Dueling DQN reinforcement learning algorithms. This combination helps to mitigate the issue of overfitting, which commonly occurs during the training process of reinforcement learning. As a result, it enhances the efficiency and effectiveness of signal control decision-making. The parameters for DDQN and Dueling DQN are presented in Tables 4 and 5.

### 3.3.3. TSC-HGAM-DRL

In order to facilitate the understanding of the meaning of the variables in the TSC-HGAM-DRL, the variables are defined in advance to illustrate. As shown in Table 6. The specific steps of the TSC-HGAM-DRL are shown in Fig. 11.

The details can be described as follows:
Step 1: Initialization phase. In this phase, the model performs parameter settings and initialization tasks. This includes determining the decay factor $\gamma$, step size $\alpha$, exploration rate $\in$, batch size for gradient descent $m$, experience pool capacity $e$, target network parameter update frequency c, and the number of training iterations $t$. Additionally, the parameters $\omega$ of the main network $Q$ and the target network $Q^{\prime}$ are randomly initialized, and the action space A for traffic signal control is defined. Step 2: Execution of iterations. In this phase, the algorithm processes the traffic intersection information data and obtains the current traffic state S. HGAM is employed to compute the state values, involving forward propagation of the neural network to estimate the state value. Based on the estimated state value, a greedy strategy is used to select an action $a$, which is then executed to update the traffic intersection environment and obtain a new traffic state and reward $r$. This data sample quaternion $\left(\boldsymbol{s}, a, \boldsymbol{s}^{\prime}, r\right)$ is stored in the experience pool, and the current traffic state $\boldsymbol{s}$ is updated. If the conditions of the experience pool size being greater than $m$ and the target network update frequency $c$ are met, m samples are randomly selected from the

Table 4
DDQN parameters.
| Parameter | Value |
| :--- | :--- |
| Experience Pool Size | 5000 |
| Batch size | 256 |
| Target network update frequency | 0.001 |
| $\varepsilon$-greedyPolicy parameter threshold $\varepsilon$ | 0.9 |
| Action_dim | 8 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Reward coefficient (k1,k2,k3,k4) | -0.5,-0.25,-0.25,-1 |
| Simulation cycle number | 10,000 |
| episode | 100 |
| Loss | MSE |


Table 5
DuelingDQN parameters.
| Parameter | Value |
| :--- | :--- |
| Action_dim | 8 |
| Reward coefficient (k1,k2,k3,k4) | -0.5,-0.25,-0.25,-1 |
| Simulation cycle number | 10,000 |
| episode | 100 |
| Optimizer | Adam |
| Batch size | 128 |
| Loss | MSE |


Table 6
Variable list.
| Variable Name | Explanation |
| :--- | :--- |
| $\gamma$ | Attenuation factor |
| $\alpha$ | step size |
| $m$ | Number of samples for batch gradient descent |
| $e$ | Experience pool capacity |
| $c$ | Target network parameter update frequency |
| $T$ | Epoch |
| $\omega$ | Parameters of the main network Q |
| $A$ | Action Space |
| $\omega^{\prime}$ | Parameter of network Q' |


experience pool for neural network training. The mean-variance loss function is used to calculate the loss $L(\theta)$, followed by updating the parameters $\omega$ of the main network $Q$ and the target network using the stochastic gradient descent optimization algorithm. The algorithm then checks if the number of iterations has reached the termination condition. If the termination condition is not met, it goes back to Step 2 and proceeds with the next iteration. Step 3: Iteration termination check. In this stage, the model examines whether the number of iterations has reached the set value T. If the set value has not been reached, it returns to Step 2 and continues executing iterations.

Step 4: Output optimization decision. In this stage, the model completes the training and iteration process and can output optimized decisions. These decisions can be utilized for signal control scheduling to enhance traffic smoothness or other relevant metrics.

## 4. Tests and simulation results

To validate the efficacy of the proposed model, this section employs four traffic signal control algorithms for comparison. Additionally, to assess the performance of the proposed algorithm under different traffic conditions, two distinct traffic scenarios are established. Four evaluation indicators are employed for analysis and evaluation. Through this multiscene, multi-indicator, and multi-algorithm comprehensive comparison and analysis, the experimental objective is achieved.

### 4.1. Environment setup

1. Simulation platform

The computing environment for this paper is based on the Windows 10 operating system. The hardware resources consist of 32 GB of memory, an Intel Core i7-12650H CPU, and an NVIDIA RTX3070 GPU. The simulation platform employed is SUMO (Simulation of Urban Mobility) along with the deep learning development framework. SUMO is an open-source, microscopic, multimodal traffic simulation system. It provides a rich set of open-source interface functions to cater to various application requirements. For this study, the Traci (Traffic Control Interface) is utilized for online model interaction and integrated with the Pytorch platform for algorithm implementation. This integration allows for real-time traffic status monitoring and adjustment of the traffic signal control strategy.
2. Testing environment

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-12.jpg?height=947&width=1344&top_left_y=185&top_left_x=362)
Fig. 11. The pseudocode for TSC-HGAM-DRL.

Simulation intersection setting: The intersection of Downtown Road and Shanyin Road in Hangzhou is chosen as the traffic simulation scenario for the intersection analysis, as illustrated in Fig. 12. This intersection showcases a typical four-way structure comprising three entrance lanes and three exit lanes in the east-west and north-south directions. Each direction is equipped with a dedicated right-turn lane and a left-turn lane to ensure an efficient distribution of traffic flow. Moreover, in the simulation scenario, the distance between the vehicle entry point and the intersection parking line is set to 600 m. The minimum distance between vehicles is maintained at 1.5 m, and the maximum speed allowed is 10.89 m/s. The lanes are labeled in accordance with the "north-southeast-west" principle, sequentially marked as $\boldsymbol{l}_{\mathbf{0}}, \boldsymbol{l}_{\mathbf{1}}, \boldsymbol{l}_{\mathbf{2}} \ldots \boldsymbol{l}_{\mathbf{1 1}}$.

To closely replicate the real traffic conditions, two sets of data were gathered at the intersection of Shanyin Road and Downtown Road in Hangzhou, China, during both peak and off-peak traffic periods on May 20, 2020. For this study, the collected traffic data is converted into configuration information compatible with the SUMO simulation software. Inductive loop detector E1 and lane area detector E2 are assigned to each lane in the road network configuration to acquire the traffic status information at the intersection. The simulation structure of the intersection, as represented in SUMO, is depicted in Fig. 12. The actual simulated structure of the intersection in SUMO can be observed in Fig. 13.
3. Parameters setting

Model parameter settings: The parameter information for this study is presented in Table 7. The simulation iterations are executed 120 times per round, with traffic data being collected for a duration of two hours during each iteration. Additionally, a road network buffer of two cycles is performed at the initial stage of each iteration, but it is not included in the final experimental results.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-12.jpg?height=657&width=846&top_left_y=1869&top_left_x=144)
Fig. 12. Actual intersection structure.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-12.jpg?height=691&width=850&top_left_y=1834&top_left_x=1074)
Fig. 13. Simulation diagram of intersection structure.

Table 7
Experimental parameter settings.
| Parameters | Value |
| :--- | :--- |
| Experience Playback Unit Size | 5000 |
| Learning Rate ( $\alpha$ ) | 0.0001 |
| Batch size | 256 |
| Discount Factor $(\gamma)$ | 0.99 |
| Target network update rate(tua) | 0.001 |
| Action space size | 8 |
| Number of iterative rounds(episode) | 100 |
| Number of simulation cycles | 10,000 |
| Reward Factor $\left(k_{1}, k_{2}, k_{3}, k_{4}\right)$ | -0.5,-0.25,-0.25,-1 |


To ensure a fair comparison and evaluate the algorithm's performance accurately, all the algorithms compared in this study were configured with identical hyperparameters. The RMSprop optimization algorithm was employed for updating the algorithm, while the $\varepsilon$-greedy algorithm was utilized for exploration and action selection during training. The initial value of $\varepsilon$ was set to 0.1 and exponentially decayed to 0.999 with each training iteration. To enhance the stability of the algorithm and obtain reliable evaluation results, the model parameters were initialized by pre-training the network structure prior to the commencement of training.

### 6.1. Evaluation metrics

In this paper, we evaluate the algorithm's performance using the following four key metrics:

1. Average reward: This metric calculates the average cumulative rewards of all vehicles from entering to exiting the lane. 2. Average delay: It measures the average difference between the average speed of all vehicles passing through the traffic intersection and the maximum allowed speed within the intersection. 3. Average queue length: This metric represents the average length of the queues formed by vehicles at the intersection. (For this study, the intersection parking line is set within 600 m. Vehicles with speeds below 0.5 m/s for more than 5 s are considered to have entered a queue and contribute to the queue length.). 4. Average waiting time: This metric calculates the average dwell time of all vehicles from entering to leaving the lane.

In this study, the algorithm is validated in two distinct traffic scenarios, and these four metrics are used as evaluation indices for the algorithm. A higher average cumulative reward value within the specified timeframe indicates better algorithm performance. Conversely, a smaller average value for the metrics of average delay, average queue length, and average waiting time suggests improved traffic conditions at the intersection, with reduced congestion.

### 6.2. Results and analysis

To verify the effectiveness of the model proposed in this paper, it is compared against four classical traffic signal control models of the same kind. These include:

1. Fixed Timing Control (FTC): This is the most commonly utilized signal control model in realistic traffic signal control scenarios.
2. Deep Q-Learning Network (DQN): A deep reinforcement learningbased algorithm for traffic signal control.
3. Double Deep Q Network model (DDQN): Another scheduling algorithm based on deep reinforcement learning with improved performance.
4. Deep Q-Learning Network based on Prioritized Replay Sampling (DQN-PER): An algorithm that incorporates prioritized experience replay for enhancing traffic signal control with deep reinforcement learning.

The experimental analysis is conducted based on four metrics: average reward, average delay, average waiting time, and average queue length for traffic control. By comparing the model proposed in this paper with the aforementioned models using these metrics, the effectiveness of the proposed algorithm can be evaluated.
(1) Average Reward

The reward is designed to optimize the traffic intersection efficiency by considering the scheduling requirements of signal control. It reflects whether the traffic signal control algorithm can effectively and flexibly schedule traffic signals. A good traffic signal control algorithm should be able to quickly converge towards the maximum reward value. To evaluate the operation and performance of the proposed algorithm based on this metric, two different scenarios with high and low peak traffic flow were verified and analyzed.

In the low-peak traffic scenario, as shown in Fig. 14, all algorithms initially exhibit low reward values, which gradually increase after a period of learning. This is because deep reinforcement learning algorithms need to explore the optimal strategy from the ground up. As learning progresses, the reward values of TSC-HGAM-DRL, DQN-PER, and DDQN are significantly higher than those of DQN. Additionally, the reward value of TSC-HGAM-DRL exhibits the greatest growth. While the DQN algorithm continues to experience large fluctuations during the training process in epochs [40, 80], the other three algorithms converge gradually. Of these, TSC-HGAM-DRL achieves the highest final convergence value, surpassing DQN-PER and DDQN by 15.23 \% and 28.31 \%, respectively.

In the peak traffic scenario, as shown in Fig. 15, the four algorithms exhibit varying degrees of fluctuation during the [0,40] epochs of training, with TSC-HGAM-DRL being the first to converge to the optimal value. After 60 epochs of training, all the algorithms converge to a stable level, and TSC-HGAM-DRL has the highest reward value, which is 22.37 \% higher than that of the second-placed DQN-PER.

From the test results, it can be seen that under different traffic scenarios, the convergence speed and final convergence value of the TSC-HGAM-DRL are better than those of DQN-PER, DDQN, and DQN. The reasons for this are as follows: First, TSC-HGAM-DRL adopts a multiindicator weighting approach to design the reward, allowing it to be oriented towards maximizing the efficiency of the intersection and enhancing the convergence speed. Second, the traffic state is represented by a graph structure, which reduces the dimensionality of traffic state information while retaining the intrinsic correlation within the traffic state and improves the intersection information perception. In contrast, although the other three algorithms use deep reinforcement learning, the complexity of the traffic state design and the informative representation of the traffic state are weak, which affects the improvement of the scheduling efficiency and performance of the algorithms.
(2) Average Delay
For urban traffic intersections with high traffic flow, the goal is to

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-13.jpg?height=655&width=859&top_left_y=1873&top_left_x=1070)
Fig. 14. Average reward under low peak traffic flow.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-14.jpg?height=652&width=861&top_left_y=185&top_left_x=136)
Fig. 15. Average reward under peak traffic flow.

ensure smooth passage for all vehicles entering the intersection, thereby relieving the traffic intersection's burden and avoiding congestion. To evaluate the performance of the proposed algorithm and maximize the intersection's capacity, specific tests were conducted under different traffic scenarios. These tests aimed to measure the average delay experienced by vehicles at the intersection. Lower average delays indicate better performance in terms of reducing congestion and improving traffic flow efficiency.

In the low-peak traffic scenario, the test results are shown in Fig. 16. At the beginning of the training period, the decreasing magnitudes of TSC-HGAM-DRL, DQN-PER, DDQN, and DQN are not significantly different from each other. However, after continuous training, the average delay of all the algorithms is lower than that of the FTC within the [40, 60] period. Following 60 epochs of training, the difference between TSC-HGAM-DRL and other algorithms gradually increases and stabilizes after 80 epochs. The results indicate that TSC-HGAM-DRL has the lowest average latency. Conversely, the decreasing trend of DDQN and DQN is weaker after 60 epochs, and there is a noticeable gap in the convergence value compared to TSC-HGAM-DRL. Additionally, TSC-HGAM-DRL reduces the average latency by approximately 14 \% compared to the improved performance of DQN-PER.

In addition, as depicted in Fig. 17, the high traffic flow during peak hours poses increased scheduling challenges for the algorithms. TSC-HGAM-DRL, DQN-PER, DDQN, and DQN demonstrate varying trends

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-14.jpg?height=665&width=859&top_left_y=1865&top_left_x=138)
Fig. 16. Average delay under low peak traffic flow.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-14.jpg?height=652&width=859&top_left_y=187&top_left_x=1070)
Fig. 17. Average delay under peak traffic flow.

during the training process. Specifically, the average delay of TSC-HGAM-DRL remains the lowest, showcasing a reduction of 19 \% and 39 \% in comparison to DQN-PER and DDQN, respectively. Its performance is optimal and tends to stabilize after sufficient training, indicating superior convergence performance and stability, as well as better adaptability to complex traffic scenarios.

There are several reasons for this. First, TSC-HGAM-DRL incorporates heterogeneous graph neural networks for traffic state feature extraction based on the structural data representation of the traffic intersection graph. This enhances the algorithm's learning efficiency and the accuracy of signal decision-making. Secondly, the adoption of a dual attention mechanism, based on both node level and semantic level, allows automatic attention to be given to the state features of important nodes in the intersection, accelerating the speed of information extraction. Compared with other algorithms, this approach enables better adaptation to the characterization and processing of highly complex information at traffic intersections. It accurately captures traffic flow states and congestion situations, providing a more comprehensive understanding of congestion distribution within the traffic network. Furthermore, when combined with improved reinforcement learning algorithms, it can adjust the signal plan to enhance traffic flow diversion capacity and reduce traffic delays.
(3) Average Waiting Time

Average waiting time is defined as the average waiting time of all vehicles at a traffic intersection. It is primarily used to evaluate the efficiency of traffic intersections and is an indicator of the smoothness of traffic flow. The average waiting time, as an important measure of traffic management, not only reflects the smoothness of traffic flow but also impacts the actual experience of commuters and even affects changes in traffic patterns. An effective traffic signal control algorithm should aim to minimize the time that vehicles spend waiting at traffic intersections. This metric is also assessed in two different traffic scenarios.

Firstly, it can be observed from Fig. 18 that the average waiting time curve of TSC-HGAM-DRL decreases rapidly and ultimately converges to the lowest value, which is 15 \% and 29 \% lower compared to other algorithms, such as DQN-PER and DDQN, respectively. The main reason for this is that the algorithm accurately and efficiently utilizes a heterogeneous graph attention network to model the traffic flow and road topology state in the road network, thereby achieving precise capture and understanding of the traffic backlog in each road segment within the traffic network. This graph-structured data-driven approach enables reinforcement learning to explicitly perceive the distribution of traffic congestion nodes in the road network. Based on this accurate perception, the improved reinforcement learning algorithm in this paper can obtain more timely and accurate environmental feedback, allowing for

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-15.jpg?height=646&width=859&top_left_y=185&top_left_x=136)
Fig. 18. Average waiting time under low peak traffic flow.

quick adjustments and optimization of the signal control strategy. This includes targeted measures such as adjusting the signal period and traffic phasing to efficiently divert the traffic flow and slow down or eliminate congestion at congested nodes, consequently reducing the average waiting time of vehicles significantly.

As depicted in the curves in Fig. 19, the average waiting time of each algorithm is notably higher than that of the low-peak state in the complex peak traffic environment. This is attributed to the high traffic flow and intricate road distribution during peak periods, which increases the challenges faced by the algorithms in optimizing scheduling. However, TSC-HGAM-DRL can consistently maintain the lowest and most stable average waiting time. This is primarily due to the proposed multiperspective modeling and analysis method based on a dual-attention mechanism, which is able to extract multiple features of the complex peak traffic flow state from both intra-node features and inter-node correlation semantics, establishing a comprehensive perception and understanding of congestion environments around congestion nodes. Building on this rich and diverse environmental perception, we employ a reinforcement learning algorithm that combines DDQN and Dueling DQN as the signal control decision-making algorithm. This effectively addresses issues of inaccurate valuation and slow convergence in the training process of traffic signal control algorithms, facilitating the rapid formulation of optimized signal control strategies. This approach also adopts more flexible and effective methods for managing traffic flow, significantly reducing the average waiting time of vehicles during peak

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-15.jpg?height=644&width=861&top_left_y=1884&top_left_x=136)
Fig. 19. Average waiting time under peak traffic flow.

periods.
Based on the aforementioned tests, it is evident that TSC-HGAM-DRL significantly reduces the average waiting time through comprehensive optimized design, and can flexibly adapt to scenarios with varying levels of traffic complexity, such as low and high peak times. This showcases the intelligent and optimized traffic signal control effect achieved under complex dynamic environments.
(4) Average Queue Length

The average queue length refers to the average value of the queue lengths of all vehicles in a traffic intersection. It provides insight into the level of congestion at the intersection as a whole. The test still focuses on two different traffic scenarios, as indicated in Fig. 20 and Fig. 21.

First and foremost, based on the data comparison, TSC-HGAM-DRL achieves optimal test results under two different scenarios with high and low peak traffic flow. Additionally, it exhibits more than a 13 \% performance advantage over other algorithms, respectively. This demonstrates the adaptability of TSC-HGAM-DRL to diverse traffic scenarios and its ability to significantly reduce network congestion. Further analysis reveals that the algorithm tightly integrates graph-structured traffic modeling analysis with reinforcement learning optimization decision-making. On one hand, the graph neural network-based modeling analysis extensively explores the connections between traffic nodes in the road network and comprehensively assesses the overall road conditions, providing essential environment-aware support for reinforcement learning decision-making. The added attention mechanism dynamically learns the distinctive features of different roadway queues, enhancing the environment perception in a comprehensive and personalized manner. On the other hand, leveraging this detailed traffic state knowledge, the improved reinforcement learning algorithm utilizes richer environmental feedback to optimize the signal control policy for the current traffic scenario. The integration of DDQN and Dueling DQN enhances the adaptability and stability of the strategy.

This close combination of model design and optimization decisionmaking allows the algorithm to accurately perceive traffic distribution in the network, deeply understand intersection congestion mechanisms, and formulate effective signal control plans to alleviate road section congestion, reduce vehicle queueing backlog, and optimize the average queue length metric. Particularly in complex peak traffic scenarios, the advantages of this integration become more apparent, reaffirming the effectiveness of TSC-HGAM-DRL.
(5) Comparison of improvements in each evaluation metric under different traffic scenarios

The simulations conducted in this paper aim to examine the performance of the four algorithms-TSC-HGAM-DRL, DQN-PER, DDQN, and DQN-under various performance metrics and different traffic

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-15.jpg?height=646&width=857&top_left_y=1882&top_left_x=1072)
Fig. 20. Average queue length under low peak traffic flow.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-16.jpg?height=648&width=861&top_left_y=187&top_left_x=136)
Fig. 21. Average queue length under peak traffic flow.

complexity scenarios. Throughout the training process, the average reward value, average delay, average waiting time, and average queue length gradually converged for all four algorithms. The final convergence values for these metrics are presented in Tables 8 and 9.

The improvement of various metrics under different traffic scenarios can be seen in Figs. 22-25. In terms of average reward, as shown in Fig. 22, TSC-HGAM-DRL achieved the greatest improvement compared to DQN, with increases of 60.28 \% and 69.35 \% in low and high peak traffic scenarios, respectively. Regarding average delay, as depicted in Fig. 23, TSC-HGAM-DRL demonstrated decreases of 14.38 \% and 19.96 \% compared to DQN-PER in the two scenarios. In terms of average waiting time, as illustrated in Fig. 24, TSC-HGAM-DRL showed reductions of 29.85 \% and 39.27 \% compared to DDQN in the two scenarios. In terms of average queue length, as shown in Fig. 25, TSC-HGAM-DRL exhibited the greatest decrease compared to FTC, at 53.17 \% and 71.86 \% respectively. From the test results, it can be observed that TSC-HGAM-DRL has shown improvements in performance across all metrics compared to the other four algorithms, with a larger improvement in high peak traffic flow scenarios.

Based on the aforementioned data statistics, we can trace back to the original design intent of this paper. We proposed TSC-HGAM-DRL for the intersection traffic control problem, utilizing a composite intelligent model design. This involved employing a graph neural network for multi-dimensional feature extraction and optimizing dynamic real-time reinforcement learning decision-making. The aim was to achieve perceptiveness of complex traffic environment information and enhance signal control decision-making capabilities in intricate traffic environments. Through comparative verification, the algorithm proposed in this paper has achieved optimal test results across each evaluation metric.

## 7. Discussion

The composite intelligent traffic signal control model proposed in

Table 8
Evaluation metric values of each algorithm under low peak traffic flow.
| Parameters | Average Latency/s | Average Queue Length/m | Average waiting time Time/s | Cumulative Rewards |
| :--- | :--- | :--- | :--- | :--- |
| TSC-HGAMDRL | 4.01 | 11.66 | 5.21 | -39.85 |
| DQN-PER | 5.85 | 16.54 | 9.82 | -46.27 |
| DDQN | 6.71 | 27.29 | 12.86 | -57.72 |
| DQN | 10.28 | 38.29 | 19.84 | -89.98 |
| FTC | 11.05 | 43.05 | 22.03 | \# |


Table 9
Evaluation metric values of each algorithm under peak traffic flow.
| Parameters | Average Latency/s | Average Queue Length/m | Average waiting time Time/s | Cumulative Rewards |
| :--- | :--- | :--- | :--- | :--- |
| TSC-HGAMDRL | 8.76 | 31.01 | 8.71 | -59.34 |
| DQN-PER | 13.78 | 45.33 | 18.48 | -83.50 |
| DDQN | 17.37 | 55.15 | 24.35 | -98.63 |
| DQN | 27.25 | 107.02 | 52.96 | -216.76 |
| FTC | 33.55 | 151.01 | 72.25 | \# |


![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-16.jpg?height=667&width=861&top_left_y=633&top_left_x=1068)
Fig. 22. Average Reward.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-16.jpg?height=663&width=859&top_left_y=1417&top_left_x=1070)
Fig. 23. Average Delay.

this paper has several advantages and benefits compared to the existing traditional control models: Firstly, Complex environment self-adaptive capability: Traditional non-learning and non-optimization control models often struggle to adapt to the ever-changing scenario demands of traffic flow and the state of complex traffic environment. The model proposed in this paper utilizes a combination of graph neural network and deep reinforcement learning to extract patterns and mine relationships from explicit and implicit information of traffic intersections. This enables the system to adaptively adjust the signal control strategy based on real-time road condition information, resulting in better adaptability and stability. Secondly, Optimization performance and effect: The

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-17.jpg?height=672&width=859&top_left_y=183&top_left_x=136)
Fig. 24. Average waiting time.

![](https://cdn.mathpix.com/cropped/7397cbe7-64a6-4bdc-a63b-7c0131aaaa34-17.jpg?height=663&width=859&top_left_y=969&top_left_x=136)
Fig. 25. Average Queue Length.

model employs a composite deep reinforcement learning algorithm, integrating DDQN and Dueling DQN, which enhances the generalization ability and execution efficiency of the algorithm. By learning and discovering the optimal traffic signal control strategy, the model demonstrates superior performance in indicators such as average reward, average delay, queue length, and waiting time. These results validate the effectiveness and performance superiority of the model proposed in this paper. Thirdly Combination of learning and optimization techniques: The model combines graph neural network and deep reinforcement learning techniques. This combination enables the automatic learning and optimization of traffic signal control strategies based on real-time traffic conditions and road information. As a result, it improves the robustness of the system and, compared to traditional control models, enhances the efficiency of traffic intersections while guaranteeing traffic safety.

In order to fully demonstrate the validity of the results obtained, the complexity of the traffic control, as well as the scenario fitness, is further analyzed in conjunction with the demonstrated scenario examples. The complexity of the traffic control system involves the interaction of scene elements inside the traffic intersection and external vehicle condition factors, as well as the nonlinear response of traffic behavior. This necessitates considering the multivariate relationships in the system and the nonlinear characteristics when designing the scheduling algorithm. Therefore, it is necessary to first consider the influencing factors of complexity. These factors include: 1. Interaction between vehicles: The interaction between vehicles leads to nonlinear traffic flow dynamics, adding complexity to the interaction between vehicles. 2. Congestion in traffic flow: The emergence of congestion in the traffic flow saturates the flow, making the behavior of the traffic flow unpredictable. 3. Nonlinear effects of flow rate, lane allocation, and priority levels: The change of flow rate at different intersections, the allocation of lanes, and the setting of priority levels have nonlinear effects on the traffic flow. Addressing these nonlinear factors requires complex scheduling strategies that can adapt to changing traffic states and demands. To tackle these complex scheduling problems, this paper employs a graph neural network with a dual attention mechanism. This approach helps capture the nonlinear features in the traffic condition information, enabling more accurate modeling and prediction of traffic flow dynamics. In addition, the deep reinforcement learning can combine the nonlinear scheduling control strategy with the traffic environment to enhance control effectiveness through learning and optimization. Furthermore, in terms of scene adaptation, the configuration parameters of SUMO and the collected traffic data can support the complex nonlinear scheduling decision learning of the scheduling algorithm in this paper by simulating the state of the complex traffic environment. This includes: 1. Real-time traffic data, which reflects the dynamic changes of vehicles in the traffic environment and the load on road sections. 2. Traffic congestion information, which reflects congestion time, road utilization efficiency, and other relevant data. 3. Traffic behavior analysis, which reveals the impact of traffic signal control and changes in traffic demand. Moreover, the demonstrated traffic intersection scenarios can provide a comprehensive set of complex relationship elements such as intersection, signal, phase, traffic flow, etc., which are relevant to the aforementioned nonlinearities. This supports the nonlinear analysis required for the scheduling algorithms. Overall, by setting up scenes, allocating elements, and conducting complexity analysis of traffic scheduling in this paper, the feasibility and effectiveness of the proposed model in real complex traffic environments can be systematically verified.

To further enrich the research in this paper, the aim is to provide additional insights into the ideas and applications of incorporating Liapunov functions in the proposed model. The Liapunov function holds significant importance in the field of control and optimization as it serves as an effective tool for evaluating system stability and convergence.

In this study, the incorporation of the Liapunov function was chosen for the purpose of providing design ideas for analyzing and validating performance evaluation in specific traffic control scenarios. The selection of an appropriate Liapunov function is crucial for practical applications in areas such as traffic signal control. Therefore, the following analysis is conducted to broaden the perspective on choosing the suitable Liapunov function for practical applications: 1. Taking into consideration the dynamic characteristics of the system: When selecting the Lyapunov function, it is important to consider the dynamic characteristics of the system under control. For instance, in the traffic signal control problem, the system can be modeled as the dynamic evolution of variables such as vehicle flow and speed, which accurately captures these dynamic characteristics. 2. Considering the system stability requirements: Continuous and effective traffic signal control requires different levels of system stability. Therefore, when choosing the Lyapunov function, the desired stability criteria must be taken into account. Whether the system needs to achieve asymptotic stability, exponential stability, or bounded stability should be considered. Selecting an appropriate Lyapunov function based on the stability requirements of the system can better fulfill the needs of practical applications. 3. Considering the computational complexity of the function: In real-world traffic control environments, selecting a Lyapunov function with relatively low computational complexity can enhance the algorithm's realtime performance and operability. Functions with simpler forms, such as quadratic and exponential functions, are preferred. These functions
are computationally less demanding and can better accommodate the real-time control needs. 4. Considering constraints imposed by the actual environment: Practical traffic control applications typically encounter various constraints, such as traffic signal regulations and road conditions. To account for these constraints in system control, the Lyapunov function can be chosen to reflect and incorporate these constraints during the control process. The aforementioned analysis of Lyapunov function design ideas assists related research in constructing a suitable Lyapunov function for specific traffic control scenarios. This approach facilitates the effective analysis and evaluation of applied traffic control systems.

## 8. Conclusion

In the context of increasing complexity of urban traffic conditions, this paper proposes a hybrid intelligent traffic signal control model that combines a dual attention mechanism heterogeneous graph neural network and deep reinforcement learning. This model integrates the dual attention mechanism of graph neural network with deep reinforcement learning techniques to tackle the traffic signal control problem at intersections. The innovation lies in the fusion of graph neural networks and deep reinforcement learning to achieve scheduling and control of traffic resources, while meeting the perception and decisionmaking requirements in complex traffic environments. Compared with four other traffic control models, the proposed model exhibits performance advantages of over $13 \%$ across multiple performance indicators. However, there are some limitations in this study. On one hand, although our model performs well in the traffic signal control problem at intersections, its applicability needs further evaluation and validation for other traffic scenarios, especially those with different characteristics and complexities. On the other hand, while deep learning models show excellent performance in traffic flow prediction, they still lack intuitive interpretability. Further research and development are needed to better understand the prediction process and results of these models. Additionally, our study did not consider various potential influencing factors such as environmental factors, system failures, or uncertainties. Further research can incorporate these factors to comprehensively evaluate system performance. In future research, we will expand the work to focus on more complex traffic scenarios, incorporate more dynamic elements, and strengthen the validation and application studies in realworld scenarios.

## CRediT authorship contribution statement

Zhongnan Zhao: Conceptualization, Methodology, Writing - original draft, Supervision, Funding acquisition. Kun Wang: Methodology, Software, Validation, Formal analysis, Investigation, Writing - original draft, Visualization. Yue Wang: Writing - review \& editing. Xiaoliang Liang: Methodology, Data curation, Writing - review \& editing.

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data availability

The data that has been used is confidential.

## Acknowledgements

We would like to thank the experts in Network Technology and Information Security Research at Harbin Engineering University for their valuable comments. This paper was supported by the China Postdoctoral Science Foundation (2019M651263), Education Science Planning Project of Heilongjiang Province (Grant No. GJB1423440), Higher Education Research Project of HeiLongjiang Association of Higher Education (Grant No. 23GJYBC017).

## References

Abdoos, M. (2020). A cooperative multiagent system for traffic signal control using game theory and reinforcement learning. IEEE Intelligent Transportation Systems Magazine, 13(4), 6-16.
Akhtar, M., \& Moridpour, S. (2021). A review of traffic congestion prediction using artificial intelligence. Journal of Advanced Transportation, 2021, 1-18.
Aragon-Gómez, R., \& Clempner, J. B. (2020). Traffic-signal control reinforcement learning approach for continuous-time Markov games. Engineering Applications of Artificial Intelligence, 89, Article 103415.
Chu, T., Wang, J., Codecà, L., \& Li, Z. (2019). Multi-agent deep reinforcement learning for large-scale traffic signal control. IEEE Transactions on Intelligent Transportation Systems, 21(3), 1086-1095.
Fang, J., You, Y., Xu, M., Wang, J., \& Cai, S. (2023). Multi-Objective Traffic Signal Control Using Network-Wide Agent Coordinated Reinforcement Learning. Expert Systems with Applications, 120535.
Ghanim, M., Kharbeche, M., Hannun, J., Hannun, J., \& Shamiyeh, K. (2020). Safety and operational performance of signalized roundabouts: A case study in doha. Procedia Computer Science, 170, 427-433.
Guo, J., \& Harmati, I. (2020). Evaluating semi-cooperative Nash/Stackelberg Q-learning for traffic routes plan in a single intersection. Control Engineering Practice, 102, Article 104525.
Guo, J., Liu, Y., Yang, Q., Wang, Y., \& Fang, S. (2021). GPS-based citywide traffic congestion forecasting using CNN-RNN and C3D hybrid model. Transportmetrica A: transport science, 17(2), 190-211.
Haydari, A., \& Yılmaz, Y. (2020). Deep reinforcement learning for intelligent transportation systems: A survey. IEEE Transactions on Intelligent Transportation Systems, 23(1), 11-32.
Kumar, N., Rahman, S. S., \& Dhakad, N. (2020). Fuzzy inference enabled deep reinforcement learning-based traffic light control for intelligent transportation system. IEEE Transactions on Intelligent Transportation Systems, 22(8), 4919-4928.
Leal, S. S., \& de Almeida, P. E. M. (2023). Traffic light optimization using non-dominated sorting genetic algorithm (NSGA2). Scientific reports, 13(1), 15550.
Li, S. (2020, August). Multi-agent deep deterministic policy gradient for traffic signal control on urban road network. In 2020 IEEE International Conference on Advances in Electrical Engineering and Computer Applications (AEECA) (pp. 896-900). IEEE.
Li, Z., Yu, H., Zhang, G., Dong, S., \& Xu, C. Z. (2021). Network-wide traffic signal control optimization using a multi-agent deep reinforcement learning. Transportation Research Part C: Emerging Technologies, 125, Article 103059.
Ma, D., Zhou, B., Song, X., \& Dai, H. (2021). A deep reinforcement learning approach to traffic signal control with temporal traffic pattern mining. IEEE Transactions on Intelligent Transportation Systems, 23(8), 11789-11800.
Ma, Z., Cui, T., Deng, W., Jiang, F., \& Zhang, L. (2021). Adaptive optimization of traffic signal timing via deep reinforcement learning. Journal of Advanced Transportation, 2021, 1-14.
Mao, T., Mihăită, A. S., Chen, F., \& Vu, H. L. (2021). Boosted genetic algorithm using machine learning for traffic control optimization. IEEE Transactions on Intelligent Transportation Systems, 23(7), 7112-7141.
Nie, C., Wei, H., Shi, J., \& Zhang, M. (2021). Optimizing actuated traffic signal control using license plate recognition data: Methods for modeling and algorithm development. Transportation Research Interdisciplinary Perspectives, 9, Article 100319.
Precup, R. E., Roman, R. C., \& Safaei, A. (2021). Data-driven model-free controllers. CRC Press.
Sherstinsky, A. (2020). Fundamentals of recurrent neural network (RNN) and long shortterm memory (LSTM) network. Physica D: Nonlinear Phenomena, 404, Article 132306.
Tan, K. L., Sharma, A., \& Sarkar, S. (2020). Robust deep reinforcement learning for traffic signal control. Journal of Big Data Analytics in Transportation, 2, 263-274.
Tunc, I., \& Soylemez, M. T. (2023). Fuzzy logic and deep Q learning based control for traffic lights. Alexandria Engineering Journal, 67, 343-359.
Wei, H., Zheng, G., Gayah, V., \& Li, Z. (2021). Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation. ACM SIGKDD Explorations Newsletter, 22(2), 12-18.
Wu, P., Wei, W., Zheng, L., Hu, Z., \& Essa, M. (2023). Cycle-level traffic conflict prediction at signalized intersections with LiDAR data and Bayesian deep learning. Accident Analysis \& Prevention, 192, 107268.
Wu, X., Adhikari, B., Chiu, S., Yang, H., Sajjadi, S., \& Roy, U. (2022). Volume-occupancybased actuated signal control system: Design and implementation to diamond interchanges in Houston. International Journal of Civil Engineering, 1-12.
Xie, D., Wang, Z., Chen, C., \& Dong, D. (2020, July). Iedqn: Information exchange dqn with a centralized coordinator for traffic signal control. In 2020 International Joint Conference on Neural Networks (IJCNN) (pp. 1-8). IEEE.
Xu, M., Wu, J., Huang, L., Zhou, R., Wang, T., \& Hu, D. (2020). Network-wide traffic signal control based on the discovery of critical nodes and deep reinforcement learning. Journal of Intelligent Transportation Systems, 24(1), 1-10.
Yin, B., Dridi, M., \& El Moudni, A. (2016). Traffic network micro-simulation model and control algorithm based on approximate dynamic programming. IET Intelligent Transport Systems, 10(3), 186-196.
Zamfirache, I. A., Precup, R. E., Roman, R. C., \& Petriu, E. M. (2023). Neural Networkbased control using Actor-Critic Reinforcement Learning and Grey Wolf Optimizer
with experimental servo system validation. Expert Systems with Applications, 225, Article 120112.
Zhang, R., Ishikawa, A., Wang, W., Striner, B., \& Tonguz, O. K. (2020). Using reinforcement learning with partial vehicle detection for intelligent traffic signal control. IEEE Transactions on Intelligent Transportation Systems, 22(1), 404-415.
Zhang, X., Kuehnelt, H., \& De Roeck, W. (2021). Traffic noise prediction applying multivariate bi-directional recurrent neural network. Applied Sciences, 11(6), 2714.
Zhang, Z., Qian, J., Fang, C., Liu, G., \& Su, Q. (2021). Coordinated Control of Distributed Traffic Signal Based on Multiagent Cooperative Game. Wireless Communications and Mobile Computing, 2021, 1-13.
Zhu, Y., Cai, M., Schwarz, C. W., Li, J., \& Xiao, S. (2022). Intelligent Traffic Light via Policy-Based Deep Reinforcement Learning. International Journal of Intelligent Transportation Systems Research, 20(3), 734-744.
Zhu, Y., He, Z., \& Li, G. (2022). A bi-hierarchical game-theoretic approach for networkwide traffic signal control using trip-based data. IEEE Transactions on Intelligent Transportation Systems, 23(9), 15408-15419.


[^0]:    * Corresponding author.
    E-mail address: zhaozhongnan@hrbust.edu.cn (Z. Zhao).

