# ADLight: A Universal Approach of Traffic Signal Control with Augmented Data Using Reinforcement Learning 

Maonan Wang<br>School of Science and Engineering, The Chinese University of Hong Kong, Shenzhen<br>Shanghai AI Laboratory, Shanghai, China<br>Email: maonanwang@link.cuhk.edu.cn<br>Yutong Xu<br>School of Data Science, The Chinese University of Hong Kong, Shenzhen<br>Email: yutongxu@link.cuhk.edu.cn<br>Xi Xiong<br>Shenzhen Research Institute of Big Data<br>Email: xiongxi@cuhk.edu.cn<br>\author{ Yuheng Kan<br><br>SenseTime Group Limited, Shanghai, China<br><br>Shanghai AI Laboratory, Shanghai, China<br><br>Email: kanyuheng@sensetime.com }

Chengcheng Xu<br>SenseTime Group Limited, Shanghai, China<br>Email: xuchengcheng@sensetime.com<br>Man-On Pun<br>School of Science and Engineering, The Chinese University of Hong Kong, Shenzhen<br>Shenzhen Research Institute of Big Data<br>Email: simonpun@cuhk.edu.cn (Corresponding Author)

## 1 Abstract

Traffic signal control has the potential to reduce congestion in dynamic networks. Recent studies show that traffic signal control with reinforcement learning (RL) methods can significantly reduce the average waiting time. However, a shortcoming of existing methods is that they require model retraining for new intersections with different structures. In this paper, we propose a novel reinforcement learning approach with augmented data (ADLight) to train a universal model for intersections with different structures. We propose a new agent design incorporating features on movements and actions with set current phase duration to allow the generalized model to have the same structure for different intersections. A new data augmentation method named movement shuffle is developed to improve the generalization performance. We also test the universal model with new intersections in Simulation of Urban MObility (SUMO). The results show that the performance of our approach is close to the models trained in a single environment directly (only a 5\% loss of average waiting time), and we can reduce more than 80\% of training time, which saves a lot of computational resources in scalable operations of traffic lights.

Keywords: traffic signal control, model generalization, reinforcement learning, data augmentation

## 2 Introduction

Traffic congestion has been one of the major challenges in many metropolitan areas. Congestion can not only increase travel time in networks, but also result in environmental problems, e.g., fuel waste and pollutant emissions [1]. One way to address this issue is to control traffic lights dynamically. Nowadays, most traffic lights are controlled with pre-defined fixed-time plans [2]. Conventional traffic signal control methods, such as the Webster model [3] and Self-Organizing Traffic Light Control (SOTL) [4], are also used in this domain. However, these methods rely heavily on expert knowledge and certain assumptions about the traffic model, e.g., uniform traffic flow distribution [5], which is not realistic in real applications [6].

In order to recognize traffic patterns from real traffic data, some reinforcement learning methods are proposed to solve this problem [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 6, 17, 18, 19, 20, 21, 22]. [10] proposed a deep Q-learning algorithm with the phase gate to control signals on a large-scale network. [20] used the Advantage Actor Critic (A2C) method to train the agent and leverage demonstrations collected from classic methods to accelerate the learning process. By directly interacting with the environment, an RL agent can learn effectively how to adapt to changes in traffic conditions with real experience.

In spite of the significant improvement with RL methods in this domain, the major limitation is that the model needs to be redesigned and trained from scratch when faced with intersections of different structures, e.g., different approaching roads, different lanes, and different phases. It will take much time if we choose to learn the optimal policy for each intersection in large-scale networks. There exist some works to design a universal model for different junctions [13, 15, 22]; however, all these methods utilize the choose next phase as the action design, which would lead to safety concerns since this method breaks the traditional traffic cycle by randomly choosing phases.

To address the problem above, we present the ADLight, a novel approach that can be used to train a universal reinforcement learning model with augmented data for the traffic signal control problem. To address the intersections with the different structures, we perform feature extraction by movement, instead of lanes. The features of each movement include not only traffic flows but also the movement itself. To ensure safety and generalization with different phase structures, set current phase duration is chosen as the action in our ADLight. With this design, the agent can select actions from a list of pre-defined time periods to establish the duration for the current phase. A new data augmentation method movement shuffle is developed in the ADLight, and the results show that it can improve the performance significantly. Experiments are conducted on intersections with different approaching roads, different lanes, and different phases in Simulation of Urban MObility (SUMO) [23]. The experiments show that the resulting model from ADLight can achieve satisfactory performance in untrained intersections with different structures.

Our contributions can be summarized as below:

- We propose an agent design that allows the model to have the same structure at different intersections. This paper is, to the best of our knowledge, the first effort that utilizes the set current phase duration to create universal models for the traffic signal control problem.
- A new data augmentation method for traffic signal control is proposed in our approach. The performance can be further improved by incorporating the data augmentation into the agent design.
- We demonstrate the generalization performance of our ADLight at 11 intersections with different structures. The results show that when compared with the model trained on a single environment from scratch (which takes around $6 \times 10^{6}$ steps), the loss of the average waiting time in our generalization model can be reduced to $5 \%$ after only $1 \times 10^{6}$ steps by retraining the universal model. When a network has 1000 intersections, we can save more than $5 \times 10^{9}$ interactions with SUMO, thereby greatly reducing computing resources consumption.

The rest of the paper is organized as follows. We first summarize the related work on traffic signal control. The road and traffic signal terminology is introduced in the following section. This is followed by the Methodology section, which formally describes the ADLight. We then show the dataset and the experiments in the SUMO platform. Finally, we provide the conclusions and future directions.

## 3 Related Work

Conventional Traffic Signal Control. Several classical methods have been developed to reduce the total delay for all vehicles [24]. For example, the Webster [3] method is one of the most widely-used methods for the single intersection in this field. It determines the optimum cycle length and phase split for a single intersection according to traffic volume.

In this research, the Webster method is taken into comparison as a baseline for RL-based methods. Self-Organizing Traffic Light Control (SOTL) [4] is a fully-actuated control algorithm. It decides whether to keep or change the current phase based on whether the number of vehicles approaching the green signal is larger than a threshold. The detailed rules for SOTL can be found in [24]. SCATS (Sydney Coordinated Adaptive Traffic System) [25] is an intelligent transportation system that is widely used at more than 50, 000 intersections in over 180 cities in 28 countries. It selects from pre-defined traffic signal plans (i.e., cycle length, phase split and offsets) according to the data derived from loop detectors or other road traffic sensors. However, these conventional methods are usually based on oversimplified information, assumptions about the traffic model (i.e., assuming the traffic flow is uniform during a certain period), or need expert knowledge to design the pre-defined signal plans.
RL-based Traffic Signal Control. With the success of deep reinforcement learning (DRL) in different areas [26, 27], more and more research studies are trying to use DRL to solve traffic signal problems [28]. A number of works [7, 8, 9, 18, 10, 11, 12, 13, 14, 15, 16, 6] use value-based methods while others [17, 19, 20, 21, 22] use policy-based methods. These works vary in the action designs, including choose next phase [11, 12, 13, 15, 6, 21, 22], keep or change [8, 9, 10] and set current phase duration [7, 18, 19].

A few attempts at training general models for traffic signal control have been made by previous research works. For instance, the FRAP [13] method is proposed to adapt to new scenarios. [15] adapt the parameter sharing method based on FRAP and show strong performance on the scale of thousands of traffic lights. Nevertheless, they all utilize choose next phase as the action design, and it cannot keep the original phase structure of traffic lights. At each action decision step, the signal phase can be chosen from all possible phases that are combined from all non-conflicting movements rather than the original phases, which ignores the pedestrian and are against driving habits. AttendLight [22] incorporates the attention mechanism to train a universal model for the intersections with different structures and traffic flow distribution. Although it can maintain the phase structure, its action design is also choose next phase, which may make traffic signals change in a random sequence. This can be an issue of concern in practice as it leads to an unsafe situation for both drivers and pedestrians [14]. In sharp contrast, set current phase duration is used in our research, which is more reasonable and efficient than choose next phase.

## 4 Preliminary Definitions

A standard four-way intersection shown in Figure 1 a is used as an example to illustrate the terminology. These concepts can be easily extended to the intersections with different structures.

- Traffic movement: A traffic movement is a connection between an incoming lane $l_{\text {in }}$ to an outgoing lane $l_{\text {out }}$, denoted as $l_{\text {in }} \rightarrow l_{\text {out }}$. For the common 4-way intersection in Figure 1a there are a total of 12 movements, including straight, left and right turns in four directions.
- Movement signal: A movement signal is defined on the traffic movement. The green signal means the corresponding movement is allowed and the red signal indicates the movement is prohibited. In Figure 1a, the movement signal 3 is green, indicating that the vehicle can travel from east to west at this time. Although there are 12 movements in a 4-way intersection, as the right-turn traffic can pass regardless of the signal, only eight movement signals are used. Figure 1 b shows the eight movements signals and the incoming lanes and outgoing lanes associated with each signal. For example, $m_{3}$ indicates that the vehicles can go from $l_{5}^{i n}$ to $l_{10}^{\text {out }}, l_{11}^{\text {out }}$ and $l_{12}^{\text {out }}$ respectively.
- Phase: A phase is a combination of movement signals. Figure 1 c shows the four phases of the 4 -way intersection. Each phase involves a set of movement signals. For example, phase-1 involves $m_{1}=\left\{l_{2}^{\text {in }} \rightarrow\right.$ $\left.l_{7}^{\text {out }}, l_{2}^{\text {in }} \rightarrow l_{8}^{\text {out }}, l_{2}^{\text {in }} \rightarrow l_{9}^{\text {out }}\right\}$ and $m_{5}=\left\{l_{8}^{\text {in }} \rightarrow l_{1}^{\text {out }}, l_{8}^{\text {in }} \rightarrow l_{2}^{\text {out }}, l_{8}^{\text {in }} \rightarrow l_{3}^{\text {out }}\right\}$. It should be noted that the number of movement signals contained in different phases may vary.
- Signal plan: A signal plan for an intersection is a sequence of phases and their corresponding durations. Here we denote a signal plan as $\left\{\left(p_{1}, t_{1}\right),\left(p_{2}, t_{2}\right), \cdots,\left(p_{i}, t_{i}\right), \cdots\right\}$, where $p_{i}$ and $t_{i}$ represent a phase and the duration of this phase, respectively. Usually, the phase sequence is in a cyclic order; that is, the signal plan can be denoted as $\left\{\left(p_{1}, t_{1}\right),\left(p_{2}, t_{2}\right), \cdots,\left(p_{N}, t_{N}\right),\left(p_{1}, t_{1}\right),\left(p_{2}, t_{2}\right), \cdots,\left(p_{N}, t_{N}\right), \cdots\right\}$. Figure 1 c shows a cycle-based signal plan and the duration of each phase is 50, 20, 50 and 20 as an example. For the signal plan optimization task, the common methods mainly adjust each phase $p_{i}$ duration $t_{i}$ to achieve the purpose of reducing the total waiting time of vehicles at the intersection.

![](https://cdn.mathpix.com/cropped/b7347913-a07d-4bfd-abf6-73865e9d4b88-04.jpg?height=1502&width=1443&top_left_y=251&top_left_x=348)
Figure 1: A standard 4-way intersection with its movement signals and phases.

## 5 Methodology

In this section, the ADLight, as shown in Figure 2, is proposed to train a universal model for the traffic signal control problem. There are four parts in the ADLight: (1) Movement Features Collection. In order to allow the model to have the same structure at crossings with various topologies and signal schemes, a specific agent design is presented to incorporate features on movements and actions with set current phase duration. (2) Data Augmentation. We propose a new data augmentation technique for traffic signal control that can greatly enhance the models' performance. (3) Intersection Feature Extraction. The generalization of the model is further improved by applying parameter sharing among all the movements and intersections. (4) Actor \& Critic Net. After obtaining information from intersections, an actor net is used to predict the duration of the current phase. The agent design and the RL algorithm are also included in this section.

### 5.1 Agent Design and Feature Collection

For traffic signal control, the RL agent is designed as follows:

![](https://cdn.mathpix.com/cropped/b7347913-a07d-4bfd-abf6-73865e9d4b88-05.jpg?height=550&width=1618&top_left_y=247&top_left_x=253)
Figure 2: The overall structure of ADLight.

State: Different intersections have different numbers of lanes, and if the feature is recorded in units of lanes [10, 22, 6], the shape of the state space will be different. As discussed in Section Preliminary Definitions, there are eight movement signals, no matter how many lanes a 4-way intersection has. More specifically, the eight movement signals are N, NL, E, EL, W, WL, S, and SL (Northbound, Northbound Left-turn, Eastbound, Eastbound Left-turn, Westbound, Westbound Left-turn, Southbound, Southbound Left-turn). Therefore, in this research, the state is defined as $\mathbf{S}=\left[\vec{m}_{1}, \vec{m}_{2}, \cdots, \vec{m}_{8}\right]^{\top}$, where $\vec{m}_{i}$ represents the information extracted by the i-th movement. It should be noted that when the number of movements at an intersection is less than 8 (such as a 3 -way intersection), zero padding is used. For example, Figure 3a shows a common 3-way intersection; only 4 movement signals are in use here, those are E, EL, W, and SL. As shown in Figure 3b, zero padding is used on the rest of the 4 movement signals to keep the size of the state the same as the 4-way intersection.

![](https://cdn.mathpix.com/cropped/b7347913-a07d-4bfd-abf6-73865e9d4b88-05.jpg?height=679&width=1446&top_left_y=1484&top_left_x=360)
Figure 3: A 3-way intersection with its state.

As shown in Eq. (1), each $\vec{m}_{i}$ features three parts, traffic characteristics, movement characteristics and traffic signal characteristics. Traffic characteristics indicate the congestion of the movements; it includes the average traffic flow $F$, the maximum occupancy $O_{\text {max }}$ and the average occupancy $O_{\text {mean }}$ within $k$ seconds. Movement characteristics contain information about the movement itself, that is the direction of the movement (whether it is going straight) $I_{s}$ and how many lanes the movement contains $L$. Traffic signal characteristics include the duration of the movement $D$, whether
the duration torches the min green $i_{m g}$, and whether the movement signal is green now $I_{g}$. The above eight features can be easily obtained, which makes this design practical for deployment.

$$
\vec{m}_{i}=(\underbrace{\text { Flow,Occupancy } \text { mean }, \text { Occupancy } \text { max }}_{\text {Traffic }}, \quad \underbrace{I s_{\text {straight }}, \text { Lanes }}_{\text {Movement }}, \quad \underbrace{\text { Duration }, I s_{\text {min_green }}, I s_{\text {green }}}_{\text {Traffic } \text { Signal }}) .
$$

Action: A realistic and implementable action design needs to consider the safety of all traffic participants. Although the action design choose next phase [15, 22, 6] can greatly enhance the efficiency of the intersection, this action design will change the original phase sequence, thus reducing the safety of drivers. Therefore, the action design set current phase duration [7, 18, 19] is adopted in this experiment. It follows the concept of cycles, and each phase is executed sequentially (i.e., phase 1, phase 2, phase 3, phase 4, phase 1, phase 2 ...). At the beginning of each phase, the agent selects a green time duration from the set $[5 s, 10 s, 15 s, 20 s, 30 s, 35 s, 40 s, 45 s, 50 s, 55 s, 60 s$, $65 s, 70 s]$ for this phase according to the traffic condition $\mathbf{S}$. Set current phase duration only changes the duration for each phase; therefore, it has good scalability for intersections with different signal plans.

Reward: The negative of the average queue length in each movement $q_{m_{i}}$ is used as a reward. Metrics such as waiting time, travel time, and delay are not used since they are hard to obtain from real-world traffic detection devices. We normalize the reward to limit its range and speed up the training process, represented as Eq (2):

$$
r_{t}=\frac{-\sum_{i=1}^{8} q_{\vec{m}_{i}}-\mu}{\sigma+\epsilon}, \quad \text { in which } \mu=\left(\sum_{j=1}^{t-1} r_{j}\right) /(t-1), \sigma=\sqrt{\frac{1}{t-1} \sum_{j=1}^{t-1}\left(r_{j}-\mu\right)^{2}} .
$$

### 5.2 Data Augmentation

Recently, some research works have shown that data augmentation can improve the generalization in RL [29, 30], which means the agent can handle unseen tasks simply by training on more diversely augmented samples. Inspired by this, we propose new data augmentation methods called movement shuffle, which will strongly help to improve the generalization of our method.

Once the traffic condition $\mathbf{S}$ is obtained from an intersection, then we shuffle the row of $\mathbf{S}$ to get the new condition $\mathbf{S}^{\prime}$. For example, in the second part of Figure 2, the raw state is $\mathbf{S}=\left[\vec{m}_{1}, \vec{m}_{2}, \vec{m}_{3}, \vec{m}_{4}, \vec{m}_{5}, \vec{m}_{6}, \vec{m}_{7}, \vec{m}_{8}\right]^{\top}$, and it becomes $\mathbf{S}^{\prime}=\left[\vec{m}_{3}, \vec{m}_{7}, \vec{m}_{1}, \vec{m}_{8}, \vec{m}_{2}, \vec{m}_{4}, \vec{m}_{6}, \vec{m}_{5}\right]^{\top}$ after movement shuffling.

We believe this movement shuffle is in line with the characteristics of the intersection. Figure 4 shows a 3-way intersection and three variations of 90, 180, and 270 degree rotation, respectively. Such rotation changes the order of $\vec{m}_{i}$ in the $\mathbf{S}$ and results in a different state representation. For example, in the intersection without rotation, the vehicles cannot go from north to south, so $\vec{m}_{1}=\mathbf{0}$. In contrast, for the intersection with a 90-degree rotation, vehicles can go straight from south to north, so $\vec{m}_{1}$ is no longer $\mathbf{0}$. Furthermore, $\vec{m}_{1}$ in the original rotation intersection becomes $\vec{m}_{3}$ at the intersection with a 90-degree rotation. An RL agent that learns one case can hardly handle the other three cases. Nevertheless, it is reasonable to assume that the action taken by the agent should not change only after rotating the intersection. Therefore, movement shuffle is used to let the model neglect the different orders of $\vec{m}_{i}$.

### 5.3 Intersection Feature Extraction

To further enhance generalization, 1D convolution layers are used to extract information for movement and intersection. As shown in the third part of Figure 2, a 1D convolution layer with the input channel of size 1, kernel size 1 × 8, and the output channel of size 128 is used to extract information for each movement, which ensures this convolution layer has the generalization to the movement. After this convolution layer, the shape of the data is converted from 1 × 8 × 8 to 128 × 8 × 1. After that, a 1D convolution layer with an input channel of size 128, kernel size 8 × 1, and an output channel of size 256 is used to extract information for the intersections. Finally, the intersection feature extraction part outputs a vector $\mathbf{S}^{\prime \prime}$ of length 256; this vector contains the information of an intersection.

### 5.4 Reinforcement Learning Framework

Proximal Policy Optimization (PPO) [31] is used to solve this RL problem. Actor Net and Critic Net are two neural networks in PPO that take the intersection's information $\mathbf{S}^{\prime \prime}$ as input. More specifically, the Actor Net is used to predict

![](https://cdn.mathpix.com/cropped/b7347913-a07d-4bfd-abf6-73865e9d4b88-07.jpg?height=837&width=1570&top_left_y=265&top_left_x=294)
Figure 4: A 3-way intersection and the variations based on rotation. Ideally, an RL agent should output the same action for all these cases.

the actions, that is the green duration for each phase, while the Critic Net predicts the value for each state. To find the optimal policy, the PPO algorithm uses the ratio between the new and old policies scaled by the advantage to modify the objective function based on the actor-critic method [32, 33]. The PPO objective can be written as (3),

$$
J_{\theta}=\mathbb{E}\left[\min \left(r_{t}(\theta) A_{t}, \operatorname{clip}\left(r_{t}(\theta), 1-\varepsilon, 1+\varepsilon\right) A_{t}\right)\right],
$$

where $A_{t}=r_{t+1}+\gamma V\left(s_{t+1}\right)-V\left(s_{t}\right)$ is denoted the advantage, and the $r_{t}(\theta)=\frac{\pi_{\theta}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta o l d}\left(a_{t} \mid s_{t}\right)}$ is the ratio between the new and the old policies. The clip function can prevent a large update to the policy weights.

The detailed network architecture in ADLight can be found in Table 1 For instance, " $8 \times 1$ Conv 256 " represents a convolutional layer that has 256 filters of size 8 × 1.

Table 1: The network architecture of ADLight
| Module | Layer | Description | Input Size | Output Size |
| :--- | :--- | :--- | :--- | :--- |
| Feature Extractor | Conv | 1 × 8 Conv 128, ReLU | 1 × 8 × 8 | $128 \times 8 \times 1$ |
|  | Conv | 8 × 1 Conv 256, ReLU | $128 \times 8 \times 1$ | 256 × 1 × 1 |
|  | Flatten | - | 256 × 1 × 1 | 256 |
|  | FC Layer | FC-128, ReLU | 256 | 128 |
|  | FC Layer | FC-64, ReLU | 128 | 64 |
| Policy Network | FC Layer | FC-32, ReLU | 64 | 32 |
|  | FC Layer | FC-12 | 32 | 12 |
| Value Network | FC Layer | FC-32, ReLU | 64 | 32 |
|  | FC Layer | FC-1 | 32 | 1 |


## 6 Experiments

### 6.1 Experiment Settings

The experiments are conducted on the SUMO [23]. SUMO is an open source, highly portable, microscopic, and continuous multi-modal traffic simulation platform ${ }^{1}$ In this work, Traffic Control Interface (TraCI) ${ }^{2}$ is used to control traffic lights and retrieve information about traffic conditions for intersections. Induction loops detectors ${ }^{3}$ are used to retrieve traffic flow, and lane area detectors ${ }^{4}$ are used to detect lane occupancy and queue length. Noted that to suit the real-world scenario, the detector length is set to 100m instead of covering the entire lane. Also, a green light is followed by a 3s yellow light before it turns to a red light to ensure the safety of drivers.

![](https://cdn.mathpix.com/cropped/b7347913-a07d-4bfd-abf6-73865e9d4b88-08.jpg?height=952&width=1611&top_left_y=679&top_left_x=258)
Figure 5: 11 intersections with different topologies and phases in SUMO.

### 6.2 Dataset

This study considers intersections with different structures, aiming to employ one single universal model to predict actions for all intersections. Specifically, 11 intersections of varying numbers of phases, lanes on each road, and approaching roads (i.e., 3-way or 4-way intersections) are constructed and used for experiments. Among these 11 intersections, eight for training and three for testing. Figure 5 shows the topologies and phases of the 11 intersections while Table 2 summarizes the configurations of all intersections.

Table 2: All intersection configurations.
| intersection ID | Training Dataset |  |  |  |  |  |  |  | Test Dataset |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | INT1-1 | INT1-2 | INT1-3 | INT2-1 | INT2-2 | INT2-3 | INT3-1 | INT3-2 | INT4 | INT5 | INT6 |
| roads | 4 | 4 | 4 | 4 | 4 | 4 | 3 | 3 | 4 | 4 | 3 |
| lanes per road | (5,4,4,4) | (5,4,4,4) | (5,4,4,4) | (3,3,3,3) | (3,3,3,3) | (3,3,3,3) | (0,4,4,4) | (0,4,4,4) | (5,4,5,4) | (5,4,4,4) | (4,4,4,0) |
| phases | 4 | 4 | 5 | 4 | 4 | 2 | 3 | 3 | 4 | 2 | 3 |


[^0]Taking INT1-1 as an example, as shown in Figure 5. it consists of four bi-directional approaching roads with five lanes in the north-south direction and four lanes in each of the other three directions.

It includes four phases, each of which combines two different movement signals. Therefore, roads, lanes per road and phases are 4, (5, 4, 4, 4) clockwise and 4 in Table 2, respectively.

There are three different intersection topologies in the training dataset, that is INT1-X, including INT1-1, INT1-2 and INT1-3, which represents a large 4-way intersection scenario, where each road has more than four lanes; INT2-X, including INT2-1, INT2-2 and INT2-3, represents a small 4-way intersection scenario, where each road has three lanes; INT3-X, including INT3-1 and INT2-2, represents the 3-way intersection scenario. For the intersections with the same topology, we change the sequences of the phases or the number of phases to generate new intersections. For example, the configurations for INT1-1 and INT1-2 are exactly the same, but the sequence of phases is different. For INT1-1 and INT1-3, the number of phases for these two intersections is different.

In order to validate the performance of the proposed model on unseen intersections, three testing scenarios are formed, namely INT4, INT5 and INT5. For instance, INT4 increases the number of lanes based on INT1 whereas INT5 changes the number of phases space from four to two on the basis of INT1. By rotating INT3, INT6 is obtained.

We also generate 100 unique pieces of route for each intersection, and three-quarters of the routes are used for training while the rest are for evaluation. The duration of each route is 30000 s (about 8 hours).

### 6.3 Evaluation Metric

The waiting time per vehicle is used to evaluate the performance of different methods. The waiting time for each vehicle is defined as follow: the time duration when the vehicle's speed is below or equal to 0.1m/s during the trip ${ }^{5}$ A shorter waiting time means that vehicles spend less time passing through the intersection.

### 6.4 Baseline Methods

To evaluate the performance of the proposed ADLight, we compare the resulting universal model with the following existing methods, including both classical techniques in the transportation field and RL models with different action designs. For RL models, the agents are trained by PPO [31], and the state and the reward design are the same as discussed in Agent Design and Feature Collection

Webster [3]: Using traffic volume and phase sequence to calculate the cycle length and phase split. It can be proved that when the traffic is uniform, the Webster method minimizes the travel time of all vehicles passing the intersection or maximizes the intersection capacity [24]. This Webster method can also be modified for real-time applications. For fairness, we use the Webster method to adjust the traffic lights based on real-time traffic in this study.

Choose Next Phase (single-env) [22, 6]: Using the action choose next phase to train in a single environment. Choose next phase means the agent can change to any legitimate phase in a variable phase sequence. This action design is flexible in that the traffic signal is non-cyclical. However, selecting phases randomly can confuse the drivers, potentially incurring traffic accidents.

Next or Not (single-env) [9, 10]: Using the action next or not to train in a single environment. When applying this action design, the agent decides to keep the current phase or change to the next phase. Compared with choose next phase, next or not can change the signal cyclically. However, the model trained with next or not is related to the phase sequence of the intersection, which means the trained model cannot directly transfer from one intersection to another.

Set Current Phase Duration (single-env) [7, 19]: Using the action set current phase duration to train in a single environment. Set current phase duration means that the agent learns to set the duration for the current phase by choosing from pre-defined candidate time periods. Unlike the universal model trained by ADLight, this model is only trained on a single intersection, instead of multiple intersections.

Set Current Phase Duration (multi-env): Using the action set current phase duration to train in multiple environments. Although this method also trains on multiple intersections at the same time, compared to ADLight, it does not use the data augmentation shown in the second part of Figure 2. This method is used to validate the effectiveness of the proposed data augmentation.

[^1]
### 6.5 Results of the training intersections with different routes

By extracting features according to movement and using the set current phase duration as the agent's action, our method has the same model structure on the intersection with different structures. Therefore, our universal model is trained on eight intersections before being tested on each intersection with different routes in this experiment. We compare ADLight with the Webster model, Choose Next Phase (single-env), Next or Not (single-env), Set Current Phase Duration (single-env) and Set Current Phase Duration (multi-env).

Table 3 shows the waiting time of ADLight and other universal models on the training intersections. It is clear that the RL-based approaches outperform the Webster approach. This is because the Webster model assumes that the traffic is uniform. Unfortunately, this assumption may not hold in reality. As a result, the calculated cycle and phase split will be inaccurate, thus leading to degraded performance.

When comparing the two universal methods, Set Current Phase Duration (multi-env) and ADLight, both of which are trained in multiple environments, the performance of ADLight is improved by an average of 10\% on eight intersections, as compared to Set Current Phase Duration (multi-env). This confirms that the proposed new data augmentation method can improve the performance of universal models.

Table 3: Results of training intersections for universal models
| Method Name | INT1-1 | INT1-2 | INT1-3 | INT2-1 | INT2-2 | INT2-3 | INT3-1 | INT3-2 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Webster | 55.1955 | 53.8775 | 59.9905 | 47.246 | 47.3615 | 10.391 | 9.7525 | 9.825 |
| Set Current Phase Duration (multi-env) | 10.8135 | 9.443 | 12.9 | 12.895 | 12.9885 | 5.274 | 3.831 | 3.8415 |
| ADLight | 9.9505 | 8.8435 | 11.562 | 11.738 | 11.7275 | 3.9385 | 3.8855 | 3.888 |


Table 4 shows the performance of RL models trained on a specific intersection instance using three different action designs. It can be seen that the action choose next phase can achieve the minimum waiting time per vehicle in most cases since it can choose any phase arbitrarily every $N$ seconds ( $N=5$ in this study). However, this disordered phase combination incurs safety concerns for drivers as mentioned in Section Baseline Methods. When dealing with the intersection of only two phases, choose next phase will degenerate to other actions. For example, in intersection INT2-3, the performance of choose next phase is not as good as other actions. At the same time, the result of set current phase duration is better than next or not in most cases.

Table 4: Results of training intersections for single-env models
| Method Name | INT1-1 | INT1-2 | INT1-3 | INT2-1 | INT2-2 | INT2-3 | INT3-1 | INT3-2 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Choose Next Phase (single-env) | 6.757 | 6.689 | 6.312 | 6.2115 | 6.147 | 1.734 | 2.815 | 2.955 |
| Next or Not (single-env) | 10.0645 | 10.2045 | 11.5015 | 10.384 | 10.476 | 1.707 | 3.7745 | 3.835 |
| Set Current Phase Duration (single-env) | 9.0315 | 7.9295 | 10.29 | 9.6085 | 9.4635 | 1.289 | 3.096 | 3.1045 |


Finally, we compare the performance of the models trained in a single environment (as shown in Table 4) with those trained in multiple environments (as shown in Table 3). The comparison of Table 3 and Table 4 shows that the multi-env modes are more versatile at the cost of marginal performance degradation in terms of the waiting time of about 2.3s as compared to the single-env models. This performance loss is acceptable as the universal models take into account consider all intersections. It should be emphasized that the multi-env models only need to be trained once before being tested on eight different intersections without further training. In contrast, the single-env models have to be trained on each intersection. As a result, the training time for the single-env models is eight times longer than that of the multi-env models. When thousands of intersections are considered, the training time for single-env models will be even more problematic.

### 6.6 Results of the test intersections

We evaluate the key feature of ADLight to see whether it can be utilized for new unseen intersections directly. Three intersections, INT4, INT5 and INT6, are used for testing. As discussed in Section Dataset, these intersections differ from the scenarios in the training set in terms of the number of lanes or the number of phases. To the best of our knowledge, no RL models using set current phase duration in the literature can work on more than one intersection scenarios without any retraining or transfer learning. For comparison purposes, we compare the proposed ADLight against the model trained on the three testing intersections. At the same time, by applying the agent design discussed in Section Agent Design and Feature Collection, a model with the same structure can suit the intersections with different
structures. Therefore, the models trained on a single scenario on the training set can also be compared with ADLight to explore whether the inclusion of diverse intersections in the training set would help model performance.

Table 5: Result of test intersections
| Method Name | INT4 | INT5 | INT6 | Degradation |
| :--- | :--- | :--- | :--- | :--- |
| Webster | 156.5445 | 11.045 | 10.5905 |  |
| Models train in the single-env and test in the same environments |  |  |  |  |
| Set Current Phase Duration (single-env) | 13.1445 | 1.8475 | 3.8045 |  |
| Models train in the single-env and test in other environments |  |  |  |  |
| Set Current Phase Duration (INT1-1) | 15.475 (↑ 17.73\%) | 2.881 (↑ 55.94\%) | 5.68 (↑ 49.297\%) | ↑ 40.989\% |
| Set Current Phase Duration (INT2-3) | 17.858 (↑ 35.855\%) | 1.846 (↓ 0.108\%) | 6.285 (↑ 65.199\%) | ↑ 33.649\% |
| Set Current Phase Duration (INT3-1) | 21.514 (↑ 63.673\%) | 2.034 (↑ 10.095\%) | 5.364 (↑ 40.991\%) | ↑ 38.253\% |
| Models train in multi-env |  |  |  |  |
| Set Current Phase Duration (multi-env) | 19.3945 (↑ 47.548\%) | 3.2125 (↑ 73.884\%) | 6.427 (↑ 68.932\%) | ↑ 63.455\% |
| ADLight | 16.917 (↑ 28.7\%) | 1.944 (↑ 5.223\%) | 5.299 (↑ 39.282\%) | ↑ 24.402\% |


Table 5 shows the performance of different models on the test dataset. We also calculate the performance between different methods with respect to the single-env model. The degradation represents the increase in waiting time over the single-environment model. Similar to the results on the training set, the performance of the RL-based algorithms is still far superior to traditional traffic control algorithms. When testing on the unseen environment instances, the model degradation between the multi-env models and the single-env models is $63 \%$. After using movement shuffle, the performance of the proposed method ADLight improves, reducing the waiting time loss to 24\% on average.

Next, we analyze whether including more intersections in the training set can help the model improve its performance. As shown in Table 5, simply training in multiple environments incurs performance loss, which can be effectively alleviated by adding data augmentation. At the same time, the models trained in the single environment can also be transferred to new intersections. In particular, the large similarity between the unseen scene and the training scene leads to less performance degradation. For example, the model trained on INT1-1 can perform well in INT4 compared with INT5 and INT6, as both INT1-1 and INT4 are 4-way intersections with the same phase structure. The only difference between INT1-1 and INT4 is the number of lanes. In contrast, changing the number of phases (e.g., from 4 phases in INT1-1 to 2 phases in INT5) or the number of roads (e.g., from the 4-way intersection in INT1-1 to the 3-way intersection in INT6) incurs significant drop in performance.

### 6.7 Results of retraining in test intersections

In practice, there are some important intersections that we need to pay more attention to their performance. For this purpose, we start from the universal model trained by ADLight. Compared to the single-env model, the resulting model can obtain a quite small performance degradation in an unseen environment only after a few training steps.

Figure 6 shows the training steps and the corresponding cumulative rewards for different models in the test intersections. The black line demonstrates the result of applying the generalized model directly at the new intersections without retraining. It can be seen that the model already demonstrates good results without any transfer learning. The red dashed line represents the model trained from scratch, while the blue dashed line represents the model trained based on the universal model. At about $6 \times 10^{6}$ training steps, the single-env model converges while the retrained model only requires around $10^{6}$ training steps, which amounts to about an 80\% saving of the computation time while maintaining comparable performance.

Table 6: Results of retraining in test intersections
| Method Name | INT4 | INT5 | INT6 | Degradation |
| :--- | :--- | :--- | :--- | :--- |
| Set Current Phase Duration (single-env) | 13.1445 | 1.8475 | 3.8045 |  |
| Set Current Phase Duration (multi-env) | 19.3945 (↑ 47.548\%) | 3.2125 (↑ 73.884\%) | 6.427 (↑ 68.932\%) | ↑ 63.455\% |
| ADLight | 16.917 (↑ 28.7\%) | 1.944 (↑ 5.223\%) | 5.299 (↑ 39.282\%) | ↑ 24.402\% |
| ADLight + Retrain | 13.5725 (↑ 3.256\%) | 1.939 (↑ 4.953\%) | 4.1055 (↑ 7.912\%) | ↑ 5.373\% |


Table 6 shows the detailed model performance after retraining. After $10^{6}$ training steps, the performance degradation drops from 24\% to 5\%, while training a model from scratch needs to take about at least $6 \times 10^{6}$ training steps. This is

![](https://cdn.mathpix.com/cropped/b7347913-a07d-4bfd-abf6-73865e9d4b88-12.jpg?height=1233&width=1489&top_left_y=283&top_left_x=317)
Figure 6: The environment steps of different models at the three test intersections.

particularly attractive for real-time applications. For example, in a road network of more than 1000 junctions, at least $5 \times 10^{9}$ interactions with environments can be reduced, which greatly improves the training efficiency.

## 7 Conclusion

This paper proposes an approach called ADLight that trains a universal model under a comprehensive set of intersections and transfers to unseen intersections. In other words, once the model is trained, it can be used for new intersections and provide reasonable performance. In ADLight, the agent's state and action are specially designed to ensure that the same model structure can handle different intersections. A new data augmentation method named movement shuffle is designed for the signal light control problem. The experiments show that by using this data augmentation method the performance degradation decreases from 63\% to 24\% as compared with single-env models in unseen intersections. In addition, the performance degradation can drop from 24\% to 5\% only after a few steps of retraining on the universal model, this reduces nearly 80\% of training time as compared to training from scratch.

This work can be extended in several directions. First, more intersections with different structures can be added to enhance the generality of the model. Second, waiting time per vehicle should not be the only metric to evaluate the performance of different methods. Metrics such as robustness, safety, and comfort should be also taken into consideration. Finally, ADLight can be further extended to control multiple intersections in the same area.

## 8 Acknowledgements

This work was supported in part by the Shenzhen Science and Technology Innovation Committee under Grant No. JCYJ20190813170803617 and the Shanghai Pujiang Program under Grant No. 21PJD092.

## References

[1] Darkwah Williams Kweku, Odum Bismark, Addae Maxwell, Koomson Ato Desmond, Kwakye Benjamin Danso, Ewurabena Asante Oti-Mensah, Asenso Theophilus Quachie, and Buanya Beryl Adormaa. Greenhouse effect: greenhouse gases and their impact on global warming. Journal of Scientific research and reports, 17(6):1-9, 2018.
[2] Alan J Miller. Settings for fixed-cycle traffic signals. Journal of the Operational Research Society, 14(4):373-386, 1963.
[3] Peter Koonce and Lee Rodegerdts. Traffic signal timing manual. Technical report, United States. Federal Highway Administration, 2008.
[4] Carlos Gershenson. Self-organizing traffic lights. arXiv preprint nlin/0411066, 2004.
[5] Roger P Roess, Elena S Prassas, and William R McShane. Traffic engineering. Pearson/Prentice Hall, 2004.
[6] Soheil Mohamad Alizadeh Shabestary and Baher Abdulhai. Adaptive Traffic Signal Control With Deep Reinforcement Learning and High Dimensional Sensory Inputs: Case Study and Comprehensive Sensitivity Analyses. IEEE Transactions on Intelligent Transportation Systems, pages 1-15, 2022. ZSCC: 0000000.
[7] Lun-Hui Xu, Xin-Hai Xia, and Qiang Luo. The study of reinforcement learning for traffic self-adaptive control under multiagent markov game environment. Mathematical Problems in Engineering, 2013, 2013.
[8] Patrick Mannion, Jim Duggan, and Enda Howley. An experimental review of reinforcement learning algorithms for adaptive traffic signal control. Autonomic road transport support systems, pages 47-66, 2016.
[9] Elise Van der Pol and Frans A Oliehoek. Coordinated deep reinforcement learners for traffic light control. Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016), 1, 2016.
[10] Hua Wei, Guanjie Zheng, Huaxiu Yao, and Zhenhui Li. IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 2496-2505, London United Kingdom, July 2018. ACM. 00000.
[11] Hua Wei, Chacha Chen, Guanjie Zheng, Kan Wu, Vikash Gayah, Kai Xu, and Zhenhui Li. PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 1290-1298, Anchorage AK USA, July 2019. ACM. ZSCC: 0000097.
[12] Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yanmin Zhu, Kai Xu, and Zhenhui Li. CoLight: learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 1913-1922, Beijing China, November 2019. ACM. 00000.
[13] Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, Jie Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Li. Learning Phase Competition for Traffic Signal Control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 1963-1972, Beijing China, November 2019. ACM. ZSCC: 0000066.
[14] Xiaoyuan Liang, Xunsheng Du, Guiling Wang, and Zhu Han. A Deep Reinforcement Learning Network for Traffic Light Cycle Control. IEEE Transactions on Vehicular Technology, 68(2):1243-1253, February 2019.
[15] Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. Toward A Thousand Lights: Decentralized Deep Reinforcement Learning for Large-Scale Traffic Signal Control. Proceedings of the AAAI Conference on Artificial Intelligence, 34(04):3414-3421, April 2020. 00000.
[16] Zian Ma, Chengcheng Xu, Yuheng Kan, Maonan Wang, and Wei Wu. Adaptive coordinated traffic control for arterial intersections based on reinforcement learning. In 2021 IEEE International Intelligent Transportation Systems Conference (ITSC), pages 2562-2567. IEEE, 2021.
[17] Seyed Sajad Mousavi, Michael Schukat, and Enda Howley. Traffic light control using deep policy-gradient and value-function-based reinforcement learning. IET Intelligent Transport Systems, 11(7):417-423, 2017.
[18] Mohammad Aslani, Mohammad Saadi Mesgari, and Marco Wiering. Adaptive traffic signal control with actorcritic methods in a real-world traffic network with different traffic disruption events. Transportation Research Part C: Emerging Technologies, 85:732-752, 2017.

[19] Mohammad Aslani, Stefan Seipel, Mohammad Saadi Mesgari, and Marco Wiering. Traffic signal optimization through discrete and continuous reinforcement learning with robustness analysis in downtown Tehran. Advanced Engineering Informatics, 38:639-655, October 2018. 00000.
[20] Yuanhao Xiong, Guanjie Zheng, Kai Xu, and Zhenhui Li. Learning Traffic Signal Control from Demonstrations. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 2289-2292, Beijing China, November 2019. ACM.
[21] Shantian Yang, Bo Yang, Hau-San Wong, and Zhongfeng Kang. Cooperative traffic signal control using Multistep return and Off-policy Asynchronous Advantage Actor-Critic Graph algorithm. Knowledge-Based Systems, 183:104855, November 2019. ZSCC: 0000031.
[22] Afshin Oroojlooy, Mohammadreza Nazari, Davood Hajinezhad, and Jorge Silva. Attendlight: Universal attentionbased reinforcement learning model for traffic signal control. Advances in Neural Information Processing Systems, 33:4079-4090, 2020.
[23] Daniel Krajzewicz, Georg Hertkorn, Christian Rössel, and Peter Wagner. Sumo (simulation of urban mobility)-an open-source traffic simulation. In Proceedings of the 4th middle East Symposium on Simulation and Modelling (MESM20002), pages 183-187, 2002.
[24] Hua Wei, Guanjie Zheng, Vikash Gayah, and Zhenhui Li. A Survey on Traffic Signal Control Methods, January 2020.
[25] P Lowrie. Scats-a traffic responsive method of controlling urban traffic. Sales information brochure published by Roads \& Traffic Authority, Sydney, Australia, 1990.
[26] Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Alex Graves, Ioannis Antonoglou, Daan Wierstra, and Martin Riedmiller. Playing atari with deep reinforcement learning. arXiv preprint arXiv:1312.5602, 2013.
[27] Hao-nan Wang, Ning Liu, Yi-yun Zhang, Da-wei Feng, Feng Huang, Dong-sheng Li, and Yi-ming Zhang. Deep reinforcement learning: a survey. Frontiers of Information Technology \& Electronic Engineering, 21(12):1726-1744, 2020.
[28] Ammar Haydari and Yasin Yilmaz. Deep Reinforcement Learning for Intelligent Transportation Systems: A Survey. IEEE Transactions on Intelligent Transportation Systems, pages 1-22, 2020. ZSCC: 0000114.
[29] Karl Cobbe, Oleg Klimov, Chris Hesse, Taehoon Kim, and John Schulman. Quantifying generalization in reinforcement learning. In International Conference on Machine Learning, pages 1282-1289. PMLR, 2019.
[30] Kimin Lee, Kibok Lee, Jinwoo Shin, and Honglak Lee. Network randomization: A simple technique for generalization in deep reinforcement learning. arXiv preprint arXiv:1910.05396, 2019.
[31] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.
[32] Vijay Konda and John Tsitsiklis. Actor-critic algorithms. Advances in neural information processing systems, 12, 1999.
[33] Jan Peters and Stefan Schaal. Natural actor-critic. Neurocomputing, 71(7-9):1180-1190, 2008.

[^0]:    ${ }^{1}$ https://sumo.dlr.de/docs/index.html
    ${ }^{2}$ https://sumo.dlr.de/docs/TraCI.html
    ${ }^{3}$ https://sumo.dlr.de/docs/Simulation/Output/Induction_Loops_Detectors_\%28E1\%29.html
    ${ }^{4}$ https://sumo.dlr.de/docs/Simulation/Output/Lanearea_Detectors_\%28E2\%29.html

[^1]:    ${ }^{5}$ https://sumo.dlr.de/docs/Simulation/Output/Summary.html

