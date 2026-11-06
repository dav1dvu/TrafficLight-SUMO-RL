# Design of Deep Reinforcement Learning Approach for Traffic Signal Control at Three-way Crossroads 

Thanh Nguyen Canh<br>Vietnam National University, Hanoi<br>Anh Pham Tuan<br>Vietnam National University, Hanoi<br>Xiem HoangVan ( xiemhoang@vnu.edu.vn )<br>Vietnam National University, Hanoi

Research Article

Keywords: Traffc Light Control, Reinforcement Learning, Artificial Intelligent, Intelligent System

Posted Date: July 6th, 2023
DOI: https://doi.org/10.21203/rs.3.rs-3128875/v1
License: © (i) This work is licensed under a Creative Commons Attribution 4.0 International License.
Read Full License

Additional Declarations: No competing interests reported.

# Design of Deep Reinforcement Learning Approach for Traffic Signal Control at Three-way Crossroads 

Thanh Nguyen Canh, Anh Pham Tuan and Xiem HoangVan*<br>Department of Robotics Engineering, University of Engineering and Technology, Vietnam National University, Hanoi, Vietnam .<br>*Corresponding author(s). E-mail(s): xiemhoang@vnu.edu.vn; Contributing authors: canhthanh@vnu.edu.vn; pta23052k@gmail.com;


#### Abstract

Traffic light control (TSC) is an important and challenging real-world problem with the aim of reducing travel time as well as saving energy. Recent researches have numerous attempts to apply intelligent methods for TSC at four-way crossroads to solve the traffic light scheduling problem. However, there is the limitation of researches on efficient TSC at three-way crossroads. Therefore, this paper introduces a novel TSC solution for three-way crossroad environment (TW-TSC). The proposed TSC method is designed based on a deep reinforcement learning approach, namely Soft Actor-Critic (TWSAC). Firstly, we create a simulation environment for three-way crossroads which consists of numerous transportation and two parallel lanes using Unity framework. Secondly, to achieve practical movements of transportation in three-way crossroads, we carefully design agents which have a high impact to the transportation movement, notably the time to wait for traffic light, the velocity of transportation, and the number of transportation passing successfully. Finally, to achieve TW-TSC efficiency, we propose a novel reward function together with a design of TWSAC algorithm. Experimental results show that the proposed TWSAC in TW-TSC achieves higher performance than both fixed-time TSC methods and relevant RL algorithms.


Keywords: Traffic Light Control, Reinforcement Learning, Artificial
Intelligent, Intelligent System.

## 1 Introduction

Traffic congestion is an ever-growing challenge that plagues urban areas worldwide, exacerbating the complexities of modern living [1]. Its detrimental impact reaches far beyond mere inconvenience, causing severe economic strain and jeopardizing social security. Astonishingly, traffic congestion in the United States alone resulted in a staggering cost of over \$160 billion and the wastage of 3.1 billion gallons of fuel in 2014 [2, 3]. Likewise, the European Union bears the weight of congestion costs, estimated to be as high as 1\% of its GDP [4, 5]. Even more, alarming is the direct threat to human life posed by traffic accidents, with congestion cannot be overstated, as it holds the key to enhancing the quality of life, preserving the environment, and fostering societal wellbeing. As intersections stand as the nerve centers of traffic regulation, the optimization of traffic signal control (TSC) emerges as a pivotal solution in the realm of urban traffic management.

Congestion at intersections and the negative impact it has on waiting times and vehicle stoppages are greatly influenced by the duration for which traffic lights are controlled [6]. Implementing an appropriate policy that allows for adaptive control of traffic lights based on real-time traffic conditions can effectively reduce waiting times and improve the flow of vehicles through intersections. Such an enhanced traffic management system not only improves efficiency but also enhances the security and effectiveness of transportation systems. However, it is worth noting that the majority of traffic lights in use today still operate on fixed-time schedules [7, 8] or self-organizing mechanisms [9], which cannot dynamically adjust to the real-time traffic situation at the intersection. These outdated traffic control systems typically focus on addressing intersection problems without considering the specific challenges faced at three-way crossroads. This can lead to various consequences, including loss of life, property damage, increased fuel costs, air pollution, and congestion. To address these issues effectively, an intelligent traffic light management system is required, one that utilizes advanced processing technologies and smart algorithms to facilitate flexible lane switching. In conclusion, traffic congestion significantly diminishes the quality of life, wastes time and resources, pollutes the environment and poses risks to human safety. It is essential to give due attention to optimizing three-way crossroads systems to minimize these issues.

In the quest for more effective traffic light control systems, computer scientists have introduced a groundbreaking approach that harnesses the power of intelligent agents [6]. These agents, driven by advanced Deep Reinforcement Learning (DRL) techniques, enable the dynamic of traffic light phases to swiftly respond to changing traffic patterns and minimize the average waiting time for vehicles at intersections [10, 11]. Unlike traditional heuristic-based approaches, reinforcement learning-based methods utilize pre-trained models to anticipate the optimal timing for traffic signal changes. These models are the result of a carefully designed control strategy that rewards agent actions based on real-time observations at the intersection, ultimately optimizing traffic flow [12]. By leveraging the capabilities of DRL and intelligent agents, we
can unlock new possibilities for efficient and responsive traffic light control, paving the way for smarter and more sustainable transportation systems.

Traditional reinforcement learning faces significant challenges when it comes to implementing traffic light control systems, primarily due to difficulties in accurately describing the environment and modeling the complex relationship between the environment and decision-making processes [4]. To overcome these challenges, this research employs Deep Reinforcement Learning (DRL) techniques to control traffic lights, with a specific focus on traffic management at three-way crossroads. Figure 1 provides an overview of the proposed smart traffic light system based on deep reinforcement learning. In this system, the traffic light acts as the agent, taking the state of the environment as input and learning a model. The state serves as a feature representation of the current environmental conditions. Based on the learned model, the agent predicts whether it should "maintain the present phase of traffic lights" or "alter the current phase" to optimize traffic flow. The agent's decision is transmitted to the environment, and the environment provides feedback in the form of a reward, which could be the count of vehicles that have successfully crossed the intersection. The agent utilizes this reward to update its model and make informed decisions for the next timestamp, considering the updated state and model.

![](https://cdn.mathpix.com/cropped/e0aab2d5-dc39-4942-bb3a-79bc043420cd-04.jpg?height=323&width=1160&top_left_y=1076&top_left_x=179)
Fig. 1: Overview of intelligent traffic light systems using Deep Reinforcement Learning approach.

In this study, our main contribution is the implementation of reinforcement learning techniques in the context of traffic light control at three-way crossroads. We aim to optimize the performance of traffic light systems in these intersections by leveraging deep reinforcement learning algorithms. Firstly, we design and create a three-dimensional intersection traffic light model environment that accurately represents the dynamics of crossroad traffic. This includes defining the state space and action space of the environment and providing a formal model for our reinforcement learning approach. This environment serves as a realistic testing ground for evaluating the effectiveness of our proposed method. Secondly, we develop an intelligent agent for traffic lights by employing deep reinforcement learning techniques. This agent dynamically adjusts its policies to maximize traffic density through the intersection, taking into
account factors such as traffic flow, congestion, and waiting times. By continuously learning from its interactions with the environment, the agent becomes capable of making informed decisions that optimize the overall traffic flow. Additionally, we propose a novel reward function that serves as a guide for the agent's actions. This reward function is designed based on practical criteria, enabling us to identify "good" behavior that contributes to efficient traffic flow and penalizes "bad" behavior that leads to congestion and delays. The reward function plays a crucial role in shaping the agent's learning process and encouraging desirable traffic control strategies. To validate the effectiveness of our approach, we conduct experiments using various reinforcement learning algorithms on the three-way crossroad environment. The results demonstrate that our reinforcement learning model outperforms traditional fixed-time methods in terms of efficiency and effectiveness. Furthermore, we discuss the implications and challenges associated with implementing reinforcement learning in traffic light control at three-way crossroads. We provide insights into the potential benefits of this approach, as well as areas that require further research and development.

The remainder of the study is organized as follows. Section 2 provides an overview of the related works in the field of traffic light control. In Section 3, we present the details of our proposed model. Section 4 presents the experimental results and performance evaluation of our approach. Finally, Section 5 concludes the study and discusses future research directions.

Table 1: List of abbreviations.
|  | Abbreviations |
| :--- | :--- |
| ANNs | Artificial Neural Networks |
| DCNN | Deep Convolution Neural Network |
| DDPG | Deep Deterministic Policy Gradient |
| DRL | Deep Reinforcement Learning |
| EAs | Evolutionary Algorithms |
| FNN | Fuzzy Neural Network |
| GAs | Genetic Algorithms |
| MPSO | Modified Particle Swarm Optimization |
| PPO | Proximal Policy Optimization |
| RL | Reinforcement Learning |
| SAC | Soft Actor-Critic |
| TD3 | Twin Delayed DDPG |
| TSC | Traffic Signal Control |
| TW-TSC | Three-way Traffic Signal Control |


## 2 Related Works

The control algorithms are built and implemented to address the issues modeled. The issue with intelligent traffic light control is that parameters or
behavior change over time. Additionally, the structural parameters should be very difficult to model, so traditional modeling is very difficult. In this section, first, we introduce traditional methods for controlling traffic lights, and then present methods based on artificial intelligence. To clearly describe the proposed method and related works, Table 1 lists the abbreviations to be used in this paper.

### 2.1 Traditional Traffic Light Control

The use of traditional traffic control techniques has been extensively studied in the literature. These methods are mainly based on fixed-time schedules [7, 8], which are pre-determined for each intersection, and do not adapt to the current traffic conditions. In recent years, self-organizing traffic control methods [9, 13] have been proposed, but they still have limited adaptability to real-time traffic flow.

Various studies have been conducted to improve the performance of traditional traffic control methods. For example, some researchers have proposed a dynamic approach that adapts to real-time traffic conditions by using feedback from sensors [14-16]. However, these approaches still rely on pre-determined control policies, and cannot fully optimize traffic flow in real-time.

### 2.2 Intelligent methods for Traffic Light Control

Intelligent methods such as fuzzy logic, neural networks, evolutionary algorithms, and learning agents have also been applied to traffic signal control.

Fuzzy logic has been used to model the uncertainties and vagueness of traffic conditions and has been shown to be effective in reducing congestion and improving travel time. Some work [17-20] aim to propose intelligent traffic light control systems using fuzzy logic. These papers investigate the use of fuzzy logic to make real-time decisions for traffic light control systems, which can adapt to changing traffic conditions and optimize traffic flow. The system is based on the input of data from vehicle detectors and optimizes the duration of green, yellow, and red signals at an intersection. The proposed method's performance is evaluated using simulation software, and the results show that the proposed system reduces waiting times and increases the efficiency of the intersection compared to traditional fixed-time systems. Moreover, the systems demonstrated the ability to adapt to changing traffic conditions and improve the overall traffic flow in a dynamic environment [18]. The main advantages of using fuzzy logic in traffic light control include the ability to handle imprecise and uncertain input data, the ability to adapt to changing traffic conditions, and the ability to optimize traffic flow in real-time. However, the limitations of fuzzy logic-based systems include the need for accurate data input, calibration of the fuzzy inference system, and the potential for high computational complexity when dealing with larger intersections or more complex traffic patterns. The systems may also require a significant amount of computational resources to process real-time traffic data.

Evolutionary algorithms (EAs) are optimization algorithms that draw inspiration from the principles of natural selection. EAs such as genetic algorithms and particle swarm optimization have been used to optimize traffic signal timings. Hu et al. [21] proposed a hybrid approach of fuzzy logic and evolutionary algorithms for traffic signal control (TSC). The proposed method uses fuzzy logic to make real-time decisions on signal timing and an evolutionary algorithm to optimize these decisions based on traffic data. The paper presents experiments conducted in a simulated traffic network with multiple intersections. The results show that the proposed approach outperforms traditional traffic signal control methods in terms of travel time, delay, and the number of stops. However, the study acknowledges that the requires accurate traffic data and may be limited by the computational resource needed for optimization. Genetic algorithms mimic the natural process of evolution and search for optimal solutions by generating a population of candidate solutions and selecting the fittest individuals for the next generation. Singh et al. [22] have proposed a novel approach for optimizing traffic signal timings using genetic algorithms (GAs). The GAs-based approach aims to improve traffic flow and reduce congestion by optimizing the timing plan for signal phases. The proposed method was implemented and tested on a six-intersection network, and the results showed significant improvement in traffic flow and a reduction in delays compared to traditional fixed-timing plans. However, the study also highlighted some limitations of the approach, such as the need for accurate data and the lack of real-time adaptability to changing traffic conditions. Angraeni et al. [23] proposes a new method for optimizing traffic signal control at isolated intersections using fuzzy neural networks (combined method Artificial neural networks and fuzzy logic system) and modified particle swarm optimization (MPSO). The proposed method involves a three-stage approach: (1) collecting traffic data and creating a fuzzy neural network (FNN) model to predict traffic volume, (2) using MPSO to optimize the traffic signal timing based on the predicted traffic volume, and (3) evaluating the performance of the proposed method using simulation experiments. The results of the study showed that the proposed method outperformed the traditional fixed-time control (FTC) method and the traditional FNN method in terms of reducing average delay time, average queue length, and vehicle waiting time. However, the study also identified some limitations of the proposed method, such as the need for accurate traffic data for the FNN model and the high computational cost of the MPSO algorithm. Overall, evolutionary algorithms were able to improve traffic performance compared to the default timing plans, with GAs performing slightly better in most cases. However, challenges in optimizing traffic signal timing using evolutionary algorithms due to the complexity of the problem and the large number of variables involved [24].

Artificial neural networks (ANNs) have also been widely used in traffic light control systems. ANNs are machine learning algorithm that takes inspiration from the organization and functionality of the human brain. ANNs have the ability to learn from examples and can be trained to predict traffic patterns and
optimize traffic light timings. Methods in [25-27] designed a neural network to predict the number of vehicles approaching a traffic signal from which to optimize the time for lights at each intersection or the optimal cycle length and phase sequence of traffic signals. The results showed that the neural networkbased method achieved better performance in terms of reducing vehicle delay and travel time for vehicles. However, the accuracy of the neural network's predictions could be affected by changes in traffic conditions and the need for ongoing retraining of the network to adapt to new data. With the development of fuzzy logic and neural networks, Araghi et al. [28] combined them together to optimize green time and adjust the predicted values based on the traffic flow and environmental conditions. A major drawback of artificial neural networks is their reliance on large amounts of training data and the requirement to determine optimal parameters for the network.

Learning agents such as reinforcement learning have optimized traffic signal timings in real time based on traffic conditions. Reinforcement learning is distinct from supervised or unsupervised learning in that it involves acquiring the optimal policy by comprehending the states of the environment and receiving non-deterministic feedback from the environment. This approach is reliant on a trial-and-error process. The agent must optimize its policy by utilizing state information, changes in state, actions, and rewards. The combination of Q-learning algorithm and deep neural network is a popular approach for traffic control using reinforcement learning. The approaches described in [29-31] employed convolutional neural networks to compute the state of the environment and facilitate feature learning. These networks were utilized to generate Q-values as outputs. Other studies have focused on dynamic traffic control by adjusting traffic light cycles based on real-time traffic information using modified Q-learning mechanisms or deep reinforcement learning models [32, 33]. Wei et al [4] have also developed intelligent traffic light systems that employ reinforcement learning to replace conventional manually designed rules and reduce average waiting time. The advantage of these approaches is their ability to learn policies from real data and improve the decision-making process through the utilization of the Parameterized Deep Q-Networks (P-DQN) Architecture [34]. A summary of recent studies is presented in Table 2.

Overview, AI methods provide feasible results and have the potential to be applied in practice, but come with some limitations in terms of data and computing power. The learned models of these methods do not meet the continuously changing needs of traffic control. Therefore, it requires a self-adjusting controller suitable for dynamic data flow situations. In addition, most papers discuss four-way crossroads and pay little attention to Three-way crossroads. In this study, we introduce a novel TW-TSC solution based on deep reinforcement learning, from which we learn suitable policies for a dynamic environment without training data.

Table 2: Summary and Analysis of Researches
| Method | Authors | Proposed Function | Advantages | Challenges |
| :--- | :--- | :--- | :--- | :--- |
| Traditional Approach | Miller, A.J. (1963) [7] <br> Webster, F. V. (1958) [8] <br> Cools et al. (2006)[9] <br> Cools et al. (2013)[13] <br> Rachmadi et al. (2011) [14] <br> Viswanathan et al. (2013) [15] <br> Rotake et al. (2012) [16] | Optimizing timing parameters for fixed-cycle traffic signals <br> Utilizing self-organizing algorithms <br> Utilizing sensors and embedded systems | Enhanced traffic flow, reduced travel improved safety | Limited adaptability to real-time traffic flow, rely on pre-determined control policies, scalability to large urban areas |
| Fuzzy logic | Khalid M. (1996) [17] | Control traffic lights intelligently based on real-time traffic conditions and predefined rules <br> Optimize traffic signal timings <br> Incorporates emergency vehicle preemption to improve emergency response times <br> Control traffic signals and optimize signal timings based on real-time traffic conditions | Effective handling of nondeterministic and nonlinear traffic problems, adaptability to varying traffic conditions | Complexity in rule development and membership function tuning, Integration with existing traffic infrastructure and systems, Scalability to handle larger networks, Addressing uncertainties and variations in traffic patterns, Real-time decision-making and response to changing conditions |
| Evolutionary algorithm | Hu et al. (2007) [21] | Fuzzy logic combined with evolutionary algorithms <br> Optimizing traffic signal timings <br> Fuzzy neural network combined with modified particle swarm optimization <br> Genetic algorithm and particle swarm optimization for optimizing traffic signal timings | Ability to adapt to dynamic traffic conditions and patterns, and efficient approximate optimization solutions achieved through sequential mutation within a reasonable timeframe. | High complexity and computational cost, the difficulty of parameter tuning, the need for validation through field tests and simulations, and the requirement for generalization beyond specific scenarios |
| Artificial neural networks | Srinivasan et al. (2006) [25] | Hybrid neural networks for distributed control <br> Recognizing the traffic flow based on extension neural network | Adaptability to changing traffic conditions, effective decision-making, optimal design | Learning only according to data availability and computational resources, complex parameter tuning, and model optimization, not always meet the continuously evolving traffic requirements |


Continued on next page

Table 2 - Continued
| Method | Authors | Proposed Function | Advantages | Challenges |
| :--- | :--- | :--- | :--- | :--- |
|  | Dhingra et al. (2019) [27] | Traffic classification using convolution neural network |  |  |
|  | Araghi et al. (2014) [28] | Combines neural networks and fuzzy logic systems |  |  |
| Reinforcement Learning | Wei et al. (2018) [4] | Utilizing deep Q-learning to | Ability to learn optimal policies through the tradeoff between exploration and exploitation, Ability to handle multiple traffic scenarios and varying vehicle heterogeneity, solve very complex problems without complicated mathematical | Need a lot of computational resources and data for training models, difficult in proof convergence of the learning algorithms and stability. |
|  | Genders et al. (2016) [30] | Discrete traffic state encoding using as input of DCNN | theory |  |
|  | Mousavi et al. (2017) [31] | Deep policy-gradient and value-function-based agents are employed to predict the optimal traffic signal configuration |  |  |
|  | Chu et al. (2019) [33] | A modified Q-learning mechanism to find the optimal cycle configuration |  |  |
|  | Kumar et al. (2019) [32] | The traffic signal phase and duration are dynamically adjusted using Deep Q-learning |  |  |
|  | Bouktif et al. (2021) [34] | Combining both discrete and continuous DRL approaches |  |  |


## 3 Proposed Three-way Traffic Signal Control System

### 3.1 Overall architecture

Reinforcement learning techniques offer significant advantages in the field of traffic control, particularly in optimizing traffic flow at intersections controlled by traffic lights. The proposed Traffic Signal Control (TSC) system framework, as illustrated in Figure 2, leverages reinforcement learning agents that can adapt to various situations based on environmental information. A key advantage is the agent's ability to learn and improve without supervision or prior knowledge of the specific scene. The agent takes actions (action - $a_{t}$ ) that directly influence the environment and receives status information (state $-s_{t}$ ) from each field, along with a reward (reward - $r_{t}$ ) that reflects its performance.

![](https://cdn.mathpix.com/cropped/e0aab2d5-dc39-4942-bb3a-79bc043420cd-11.jpg?height=392&width=1184&top_left_y=818&top_left_x=171)
Fig. 2: Overall TW-TSC architecture.

This study utilizes RL to tackle the challenges of TW-TSC, aiming to optimize the number of successfully passing vehicles. The key components of RL in this context are described as follows:

- The simulation environment serves as the input for the RL system, with the primary agent being the traffic light.
- The agent observes the state of the surrounding environment at time $t$, represented as $s_{t}$. The design of the state space is crucial for optimizing decision-making performance. An excessively small state space may lead to information deficits and hinder learning, while an overly detailed state space can make it challenging to compute or search for solutions in complex environments, resulting in slow learning.
- Based on the observations, the agent interacts with the environment by manipulating the traffic light. The degree of flexibility in implementing the agent's actions depends on the specific area of traffic control being addressed.
- The desired output selects optimal action, which is evaluated based on the reward function in such a way that vehicles can move without causing traffic congestion. The reward captures the impact of action in the state such as vehicle delays, queue lengths, waiting times, or overall throughput.

![](https://cdn.mathpix.com/cropped/e0aab2d5-dc39-4942-bb3a-79bc043420cd-12.jpg?height=557&width=837&top_left_y=189&top_left_x=340)
Fig. 3: Three-way crossroads and traffic flow scenario.

The process of interaction between the agent and the environment is understood as the learning process, which is carried out until the environment reaches the end state, indicating that the task has been performed successfully or failed. Within the traffic light control problem, the task is to control the traffic lights and the result will be considered successful when the system minimizes traffic jams and avoids collisions between vehicles.

### 3.2 State Space for Three-way Crossroads

In this study, the environment is a typical three-way crossroads as shown in Figure 3. The state space represents the information obtained from the environment, including several important factors that directly influence traffic congestion:

- Transformation time $\left(\Delta t_{l}\right)$ : This parameter represents the time taken for the transition between two consecutive green lights. The efficiency of an optimal traffic system is expressed by this parameter's value. Minimizing the transition time corresponds to ensuring that the traffic goes on continuously without being congested.
- Speed of the first $v_{f}$ vehicle and distance from the first $d_{f}$ vehicle to the intersection in each lane: The priority of the green light for each route is determined, in part, based on the speed $\left(v_{f}\right)$ and distance $\left(d_{f}\right)$ of the first vehicle. Lanes with higher speeds or shorter distances to the intersection are given priority to clear congestion.
- Traffic volume $\left(N_{v}\right)$ on each arm: The measured traffic volume on each arm is used to determine the state of the intersection and decide which lane should be given a green light.
- Present state of lights $\left(s_{l}\right)$ : This parameter represents the current state of the traffic lights at the intersection.

The proposed state space consists of 5 parameters for each lane. This indicates that the number of possible models is 15.

### 3.3 Action Space for Three-way Crossroads

![](https://cdn.mathpix.com/cropped/e0aab2d5-dc39-4942-bb3a-79bc043420cd-13.jpg?height=636&width=1057&top_left_y=445&top_left_x=232)
Fig. 4: Traffic flows do not conflict at the intersection.

The action space in this problem is defined as a discrete space comprising different configurations of traffic signal phases in the given scenario. As depicted in Figure 3, each vehicle at the three-way crossroad has two choices: to go straight or to make a left/right turn. Therefore, the three-way crossroad has a total of six distinct movements. We assume that making a right turn is always allowed, and vehicles can make right turns without interference from other traffic flows. Each configuration of traffic signal phases takes into account the various conflicting flows and is designed to ensure efficient and safe scheduling and prioritization of vehicles.

### 3.4 Reward function

The primary objective of reinforcement learning algorithms is to optimize the reward function, which is essential for agents to choose the best action. Therefore, designing the reward functions according to the requirements is extremely important. In this study, the reward function is constructed as a weighted combination of multiple factors to guide the reinforcement learning agent toward optimal actions. The specific components of the reward function include:

- Sum of total waiting time $W_{t}$ in overall approach lanes at time $t$. Traffic density is proportional to the waiting time of the vehicles, which is reflected in

each individual in each context. Waiting for a red light when it is not necessary wastes the time of road users. Minimizing the waiting time for red lights, and at the same time reducing congestion and accidents, contributes to increasing the efficiency of adaptive light control to regulate traffic. Equation 1 presents the formula utilized to compute the overall waiting time:

$$
W_{t}=\sum_{v e h=1}^{n} W_{(v e h, t)}
$$

where waiting time $W_{(v e h, t)}$ of a vehicle is the duration expressed in seconds. Note that the waiting time is distributed according to Equation 2 with $w_{1}, w_{2}$ are factors that increase how much latency affects each vehicle for each speed threshold $\epsilon_{v_{1}}, \epsilon_{v_{2}}$ and reset to 0 every time the vehicle $v$ moves. Vehicle speed $v$ is denoted by $n$ calculated in units of m/s. $n$ is the number of vehicles in the scenario at the time.

$$
W_{(v e h, t)}= \begin{cases}W_{(v e h, t-1)}+w_{1}\left(d_{t}\right), & \text { if } v<\epsilon_{v_{1}} \mathrm{~m} / \mathrm{s} \\ W_{(v e h, t-1)}+w_{2}\left(d_{t}\right), & \text { if } \epsilon_{v_{1}} \leqslant v<\epsilon_{v_{2}} \mathrm{~m} / \mathrm{s} \\ 0, & \text { otherwise }\end{cases}
$$

- Reward when the vehicle passes through the T-W crossroad successfully. When the vehicle successfully passes through the intersection, it is the clearest demonstration of the effectiveness of the light control model. The more vehicles passing through $N_{t}$ at a time $t$, the higher the efficiency.
- Penalties for collision with other vehicles. When the traffic lights allow vehicles to move, the occurrence of collisions between vehicles shows that the signal given by the lights is ineffective and has a high probability of congestion as well as accidents. The collision function $C_{t}$ is sum of collision value for vehicle veh at time $t$ is defined in Equation 3:
$$
C_{t}=\sum_{v e h=1}^{n} C_{(v e h, t)}
$$
In which, $C_{(\text {veh }, t)}$ is depend on the distance of vehicles $\Delta d$ along with min distance thresshold $\epsilon_{d}$ and represented by the equation 4:
$$
C_{(v e h, t)}= \begin{cases}C_{(v e h, t-1)}+c_{1}\left(\epsilon_{d}-\Delta d\right), & \text { if vehicle in lane } \\ C_{(v e h, t-1)}+c_{2}\left(\epsilon_{d}-\Delta d\right), & \text { if vehicle in T-W crossroad } \\ 0, & \text { otherwise }\end{cases}
$$
The reward function is formulated as a weighted sum of these factors, with weights $\left(w_{1}, w_{2}, w_{3}\right)$ determining their relative importance as shown in Equation 5:
$$
r_{t}=\omega_{1} W_{t}+\omega_{2} N_{t}+\omega_{3} C_{t}
$$

### 3.5 Design of TWSAC

SAC (Soft Actor-Critic) is a reinforcement learning algorithm that optimizes a probabilistic policy through off-policy learning, incorporating entropy regularization terms to enhance its performance. In SAC, the goal is to learn a policy that not only maximizes the expected cumulative rewards but also maximizes the entropy of the policy. The entropy of the policy is a measure of the randomness or unpredictability of the actions taken by the policy. By maximizing the entropy of the policy, SAC encourages exploration and prevents the policy from becoming too deterministic. In this context, we propose in this work the use of TWSAC for TW-TSC problem.

The entropy $(\mathcal{H})$ of a random variable $(\mathrm{x})$ with a given probability mass or density function (P) is calculated based on its distribution. The formula for computing the entropy is given by:

$$
\mathscr{H}(P)=\underset{x \sim P}{\mathbb{E}}[-\log P(x)]
$$

The objective of SAC (maximize the expected sum of rewards augmented by entropy):

$$
J(\pi)=\sum_{t=0}^{T} \mathbb{E}_{s_{t}, a_{t}}\left[r\left(s_{t}, a_{t}\right)+\alpha \mathscr{H}\left(\pi\left(a_{t} \mid s_{t}\right)\right)\right]
$$

where $T$ represents the time horizon, $\pi$ denotes the policy that is updated to maximize the overall reward, and $\alpha>0$ is the temperature parameter that governs the trade-off between the entropy term and the reward. $\mathscr{H}\left(\pi\left(a_{t} \mid s_{t}\right)\right)=$ $-\sum_{a \sim \pi} \pi\left(a_{t} \mid s_{t}\right) \log \pi\left(a_{t} \mid s_{t}\right)$ denotes entropy.

The soft action value function, denoted as $Q_{s_{t}, a_{t}}$ is modified to incorporate a reward bonus at each time step, and it is utilized to train the policy of the agent. In TWSAC, the Soft Q-value is estimated using Deep Neural Networks (DNNs). Specifically, a DNN architecture is employed, which consists of a Fully Connected layer, a dropout layer, and a ReLU activation function layer. This architecture, depicted in Figure 5 is utilized to approximate the soft action value function. We can approximate it with samples as follows:

$$
Q\left(s_{t}, a_{t}\right)=r\left(s_{t}, a_{t}\right)+\gamma \mathbb{E}_{s_{t+1} \sim \mathcal{P}}\left[V\left(s_{t+1}\right)\right]
$$

in which $\gamma$ is discount factor between soft action value function $Q\left(s_{t}, a_{t}\right)$ and soft state value function in the future $V\left(s_{t+1}\right)$.

The soft state value function and soft action value function are defined respectively as follows:

$$
\left.V\left(s_{t}\right)=\mathbb{E}_{a_{t} \sim \pi}\left[Q_{( } s_{t}, a_{t}\right)-\alpha \mathscr{H}\left(\pi\left(a_{t} \mid s_{t}\right)\right)\right]
$$

We can optimize the target networks by minimizing the mean squared error with the estimated soft state value given by:

$$
J\left(V_{\psi}\right)=\mathbb{E}_{s_{t} \sim \mathcal{D}}\left[\frac{1}{2}\left(\left(V_{\psi}\left(s_{t}\right)-\mathbb{E}_{a_{t}}\left[\min _{j=1,2} Q_{\theta_{j}}\left(s_{t}, a_{t}\right)-\alpha \mathscr{H}\left(\pi_{\phi}\left(a_{t} \mid s_{t}\right)\right)\right]\right)^{2}\right]\right.
$$

To mitigate overestimation and prevent assigning high values to incorrect Q-values, SAC employs the clipped double-Q technique, which selects the minimum Q-value from two Q-approximation functions represented by parameters $\theta_{1}$ and $\theta_{2}$ [35]. The loss function for the critic network is defined as follows:

$$
J\left(Q_{\theta_{j}}\right)=\mathbb{E}_{\left(s_{t}, a_{t}\right) \sim \mathcal{D}}\left[\frac{1}{2}\left(Q_{\theta_{j}}\left(s_{t}, a_{t}\right)-y\left(r_{t}, s_{t+1}\right)\right)^{2}\right], j=1,2
$$

where $D$ is the replay buffer and $y($.$) is the target value calculated by target$ networks. The target value is given by:

$$
y\left(r_{t}, s_{t+1}\right)=r_{t}+V_{\psi}\left(s_{t+1}\right)
$$

The gradients of the objective function in target network and critic network are defined as follows:

$$
\nabla_{\psi} J\left(V_{\psi}\right)=\mathbb{E}_{s_{t} \sim \mathcal{D}}\left[\frac{1}{2}\left(\nabla_{\psi}\left(V_{\psi}\left(s_{t}\right)-\mathbb{E}_{a_{t}}\left[\min _{j=1,2} Q_{\theta_{j}}\left(s_{t}, a_{t}\right)-\alpha \mathscr{H}\left(\pi_{\phi}\left(a_{t} \mid s_{t}\right)\right)\right]\right)^{2}\right]\right.
$$

$$
\nabla_{\theta_{j}} J\left(Q_{\theta_{j}}\right)=\mathbb{E}_{\left(s_{t}, a_{t}\right) \sim \mathcal{D}}\left[\nabla_{\theta_{j}} \frac{1}{2}\left(Q_{\theta_{j}}\left(s_{t}, a_{t}\right)-y\left(r_{t}, s_{t+1}\right)\right)^{2}\right], j=1,2
$$

The optimization of the objective function in the actor network can be helped by the soft action value of the critic networks. The gradient is calculated by:

$$
\nabla_{\phi} J\left(\pi_{\phi}\right)=\mathbb{E}_{\left(s_{t}, a_{t}\right) \sim \mathcal{D}}\left[-\nabla_{\phi} \min _{j=1,2} Q_{\theta_{j}}\left(s_{t}, a_{t}\right)+\alpha \nabla_{\phi} \log \left(\pi_{\phi}\left(a_{t} \mid s_{t}\right)\right)\right]
$$

The target network is updated as:

$$
\bar{\psi}=\tau \psi+(1-\tau) \bar{\psi}
$$

where $\tau$ is the update coefficient of the soft update method The details of the implementation of the TWSAC algorithm to train the TW-TSC model can be found in Appendiæ $A$

## 4 Performance Evaluation

### 4.1 Experiment Settings

The experiments in this study are carried out in a simulated traffic network environment using Unity, a widely-used cross-platform software in video game development. With the support of the ML-Agents Toolkit, this simulation environment is tailored to address the specific challenge of enhancing traffic signal control.

![](https://cdn.mathpix.com/cropped/e0aab2d5-dc39-4942-bb3a-79bc043420cd-17.jpg?height=847&width=1172&top_left_y=189&top_left_x=177)
Fig. 5: The structured architecture of the TWSAC model.

The simulated environment accurately replicates a road three-way crossroad scenario, as depicted in Figure 6. In this environment, there are multiple road sections, each equipped with a traffic light that can be in either a green or red state. These traffic lights are responsible for regulating vehicle flow at the intersection, playing a crucial role in managing traffic congestion and ensuring smooth traffic movement.

To conduct the experiments, a set of parameters and reward coefficients are defined. These parameters and coefficients are presented in two tables, namely Table 3 and Table 4. They serve as the basis for configuring the simulation environment and determining the rewards assigned to the agent's actions.

### 4.2 Reward comparison

The training process in this study consists of 7000 episodes, with each episode having a maximum of 2000 steps. The termination of an episode occurs when either the maximum number of steps is reached or when two vehicles collide. Once an episode ends, the environment proceeds to the next set and automatically resets to the initial state to continue the training. This cycle of training and set progression continues until the training is completed, which is when the maximum number of sets is exhausted. The primary objective of the training is to maximize the reward function by manipulating the traffic light state. The aim is to minimize the waiting time of vehicles and reduce the number of cars queuing up in each lane. By optimizing the traffic light control, the goal

![](https://cdn.mathpix.com/cropped/e0aab2d5-dc39-4942-bb3a-79bc043420cd-18.jpg?height=394&width=1176&top_left_y=183&top_left_x=175)
Fig. 6: The intersection geometry for the traffic simulation.

Table 3: Parameters in TWSAC networks
| Parameter | Specifications |
| :--- | :--- |
| Discount factor $\gamma$ | 0.99 |
| Update coefficient $\tau$ | 0.01 |
| Temperature parameter $\alpha$ | 0.2 |
| Actor learning rate | $3 e-4$ |
| Critic learning rate | $3 e-4$ |
| Target learning rate | $1 e-4$ |
| Time step $\left(d_{t}\right)$ | 1s |
| Horizon Time $(T)$ | 3600s |
| Batch size | 128 |
| Buffer memory length | 1000000 |
| Delay update step | 2 |


Table 4: Reward coefficients for TWSAC algorithms
| $\omega_{1}$ | $\omega_{2}$ | $\omega_{3}$ |
| :--- | :--- | :--- |
| -1 | 10 | -20 |


is to improve traffic flow efficiency and alleviate congestion in the simulated TWTSC.

To evaluate the performance of proposed TWSAC algorithms, namely Proximal Policy Optimization (PPO), Deep Deterministic Policy Gradient (DDPG), and Twin Delayed DDPG (TD3), a test will be conducted using the trained models. The test will take place in the traffic light simulation environment. The algorithms will be compared based on their average rewards achieved after training. The algorithm with the highest average reward will be considered the most efficient for the experiment.

The reinforcement learning algorithms are tested in a simulation environment, and the cumulative rewards obtained in each training set are recorded and analyzed. The results of these tests are presented in Figure 7, which displays the trend of cumulative rewards over the training process. Furthermore,

![](https://cdn.mathpix.com/cropped/e0aab2d5-dc39-4942-bb3a-79bc043420cd-19.jpg?height=997&width=1125&top_left_y=206&top_left_x=185)
Fig. 7: Cumulative reward over 7,000 episodes when training: (a) DDPG, (b) PPO, (c) TD3, (d) TWSAC.

the specific data obtained from these tests are presented in Table 5. The table provides detailed information about the cumulative rewards achieved by each algorithm in each training set. This data allows for a more comprehensive comparison and evaluation of the algorithms' performance.

Table 5: Execution performance of various DRL algorithms
| Methods | Reward |
| :--- | :--- |
| PPO | -25 → 480 |
| DDPG | -4700 → 600 |
| TD3 | -3800 → 452 |
| TWSAC | -370 → 517 |


Based on the provided datasheet, it can be somewhat concluded that the TWSAC and PPO algorithms yield higher reward results compared to the other two algorithms (TD3 and DDPG). TWSAC and PPO exhibit higher

![](https://cdn.mathpix.com/cropped/e0aab2d5-dc39-4942-bb3a-79bc043420cd-20.jpg?height=732&width=952&top_left_y=237&top_left_x=262)
Fig. 8: Training performance comparison of various DRL algorithms DDPG (blue), PPO (orange), TD3 (yellow), TWSAC (purple).

cumulative lowest rewards compared to TD3 and DDPG, indicating better performance in minimizing negative rewards. Moreover, the highest reward achieved by SAC and PPO is also notably higher compared to the overall rewards obtained.

However, simply comparing the largest and smallest cumulative values is not sufficient to draw general observations and conclusions about the differences between the reinforcement learning algorithms. To enable a more comprehensive and easier comparison between these algorithms, the average cumulative reward values obtained after the training process are calculated. These average results are presented in Figure 8.

From the analysis of the figure, it can be observed that the proposed algorithm outperforms the other reinforcement learning algorithms in terms of average cumulative reward. Comparing the performance of DDPG and TD3, both algorithms start with relatively low average rewards, with DDPG starting at around -1200 and TD3 ranging from -1000 to -1100. However, TD3 shows improvement in rewards until around the 1600-1700th set of training, after which its average reward declines and becomes worse than DDPG. Until convergence, DDPG consistently provides better results than TD3. Among the tested algorithms, PPO and TWSAC exhibit better performance than DDPG and TD3. Looking at the graph, the average cumulative reward curves of PPO and TWSAC are quite close, but it is evident that TWSAC achieves better results than PPO. In summary, the proposed algorithm performs superiorly
compared to the other algorithms (PPO, DDPG, and TD3) when evaluated in the traffic light control simulation environment at the three-way crossroad.

### 4.3 Number of passing vehicles comparison

In order to assess the performance of our TWSAC model, we conducted a comparison with the fixed-time method. To obtain the data for the fixed-time traffic light control, we created a specific version of the simulation environment dedicated to this timing method. In this environment, we set the durations of the green and red lights for the traffic lights corresponding to road segments 0-2 according to two different timing patterns: (10 seconds green light - 20 seconds red light) and (15 seconds green light - 15 seconds red light). By extrapolating the timing for road segment 1 from the timing of road segments 0-2, we established the green and red light durations for road segment 1.

Similar to the reinforcement learning environment, we divided the fixedtime environment into sets or episodes, with a maximum of 4000 episodes for both methods. We compared the performance of the two methods by analyzing the successful traffic flow through the intersection within specific time intervals: less than 1 minute, under 2 minutes, under 3 minutes, and under 4 minutes. The effectiveness of each method was evaluated based on the number of vehicles that successfully passed through the intersection within these time intervals. A higher number of successfully passing vehicles indicates a more effective method. The results of the comparison between the TWSAC model and the fixed-time method are illustrated in Figure 9.

As expected, the fixed-time method with the settings (10 seconds green - 20 seconds red) and (15 seconds green - 15 seconds red) yield similar outcomes, with the former slightly outperforming the latter. When comparing the deep reinforcement learning method using the SAC algorithm, it is evident that this approach produces superior results to the fixed-time settings. Specifically, within a time frame of less than 1 minute, the SAC algorithm yields slightly better outcomes than the two fixed-time settings. However, within the time frames of less than 2 minutes, under 3 minutes, and particularly under 4 minutes, the SAC algorithm consistently outperforms the fixed-time method in terms of the number of vehicles safely traversing the intersection. These results demonstrate that employing the deep learning method provides better outcomes than using fixed time intervals to control traffic lights.

## 5 Conclusions

To achieve a highly efficient TSC solution for three-way crossroads, this paper presents a novel deep reinforcement learning called TWSAC, in which an intelligent trained agent with the actor and critic network learns effective control policies for managing traffic at intersections. The formal model of three-way crossroad traffic is carefully designed, defining the state space, action space, and reward function. By dynamically scheduling the traffic light phases, the TWSAC agent aims to minimize waiting time and maximize the number of

![](https://cdn.mathpix.com/cropped/e0aab2d5-dc39-4942-bb3a-79bc043420cd-22.jpg?height=814&width=1001&top_left_y=242&top_left_x=244)
Fig. 9: Comparing the number of crossing vehicles.

vehicles passing through the intersection. The proposed TWSAC algorithm demonstrates higher performance compared to both fixed-time TSC methods and relevant reinforcement learning algorithms. Experimental results validate the effectiveness of the TW-TSC approach in optimizing traffic flow and reducing travel time in three-way crossroad scenarios. The findings highlight the superiority of the TWSAC algorithm in addressing complex TSC problems and demonstrate its potential for real-world implementation.

For future work, there are two main areas of focus that can further enhance the TW-TSC system. Firstly, expanding the scope of the traffic system to include a diverse range of vehicles such as motorcycles, buses, and emergency vehicles would provide a more comprehensive understanding of traffic dynamics and enable more effective traffic management strategies. Secondly, improving the communication mechanism within the TW-TSC system can significantly enhance its performance and applicability to real-world scenarios.

## Appendix A

Pseudo code for TW-SAC Algorithm:

```
Algorithm 1 Three-way crossroad Soft Actor-Critic (TWSAC) Algorithms
Input: Initialize parameter \(\theta_{1}, \theta_{2}\) for critic networks,
        Initialize parameter \(\phi\) for actor networks,
        Initialize parameter \(\psi, \bar{\psi}\) for target networks,
        Max epochs \(\mathcal{M}\), Buffer memory \(\mathcal{D}\).
Result: \(\phi, \theta, \psi\)
    for epoch \(=1\) to \(\mathcal{M}\) do
        for \(\mathrm{i}=1\) do to T
                    - Memory for an episode
            state \(s_{t}\);
            calculate \(a_{t}\) based on \(\pi_{\phi}: a_{t}=f_{\phi}\left(s_{t}\right)\);
            execute \(a_{t}\);
                - Get next state and reward
            \(r_{t+1}=r_{t}+\omega_{1} W_{t}+\omega_{2} N_{t}+\omega_{3} C_{t} ;\)
            store the transition \(s_{t}, a_{t}, r_{t}, s_{t+1}, r_{t+1}\) in \(\mathcal{D}\);
                - Parameter update
            update target parameter \(\psi\) based on Eq. 13 and \(\bar{\psi}\) based on Eq. 16;
            update critic parameter \(\theta_{1}\) and \(\theta_{2}\) based on Eq. 14;
            update actor parameter \(\phi\) by gradient descent on based Eq. 15;
        end for
    end for
```


## Declarations

## Ethical Approval

This study does not involve human subjects or animals, and thus no ethical approval was required.

## Competing interests

The authors declare that the authors have no competing interests as defined by Springer, or other interests that might be perceived to influence the results and/or discussion reported in this paper.

## Authors' contributions

- Thanh N. C. conceived and designed the study, implemented the TWSAC algorithm, conducted experiments, processed the data, analyzed the results, and wrote the manuscript.
- Anh T. P. developed the simulation environment for the three-way crossroad, collected data, and assisted in preparing the figure.

- Xiem H. assisted in designing the study, provided guidance on the implementation of the TWSAC algorithm, valuable insights and expertise in the field, contributed to the data analysis, and provided critical revisions to the manuscript.
- All authors have read and approved the final version of the manuscript.

## Funding

This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

## Availability of data and materials

The data used in this study are simulated traffic data generated within the research team and are available upon request. All of the material is owned by the authors and/or no permissions are required.

## References

[1] Rasheed, F., Yau, K.-L.A., Noor, R.M., Wu, C., Low, Y.-C.: Deep reinforcement learning for traffic signal control: A review. IEEE Access 8, 208016-208044 (2020). https://doi.org/10.1109/ACCESS.2020.3034141
[2] Wei, H., Zheng, G., Gayah, V., Li, Z.: A survey on traffic signal control methods. arXiv (2019). https://doi.org/10.48550/ARXIV.1904.08117
[3] The, E.: The cost of traffic jams. https://www.economist.com/blogs/ economist-explains/2014/11/economist-explains-1/. [November 2014] (2014)
[4] Wei, H., Zheng, G., Yao, H., Li, Z.: Intellilight: A reinforcement learning approach for intelligent traffic light control. In: Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining. KDD '18, pp. 2496-2505. Association for Computing Machinery, New York, NY, USA (2018). https://doi.org/10.1145/3219819.3220096
[5] David, S., Bill, E., Tim, L.: TTIâĂŹs 2012 urban mobility report. Texas A\&M Transportation Institute. The Texas A\&M University System 4 (2012)
[6] Shamsi, M., Rasouli Kenari, A., Aghamohammadi, R.: Reinforcement learning for traffic light control with emphasis on emergency vehicles. The Journal of Supercomputing 78(4), 4911-4937 (2022)
[7] Miller, A.J.: Settings for fixed-cycle traffic signals. Journal of the Operational Research Society 14(4), 373-386 (1963)

[8] Webster, F.V.: Traffic signal settings. In: Road Research Technique Paper, vol. 39 (1958)
[9] Cools, S.-B., Gershenson, C., D'Hooghe, B. Advances in Applied Self-Organizing Systems (2006). https://doi.org/10.1007/978-1-84628-982-8_3
[10] Liang, X., Du, X., Wang, G., Han, Z.: A deep reinforcement learning network for traffic light cycle control. IEEE Transactions on Vehicular Technology 68(2), 1243-1253 (2019). https://doi.org/10.1109/TVT.2018. 2890726
[11] Chen, W.-L., Lee, K.-H., Hsiung, P.-A.: Intersection crossing for autonomous vehicles based on deep reinforcement learning. In: 2019 IEEE International Conference on Consumer Electronics - Taiwan (ICCE-TW), pp. 1-2 (2019). https://doi.org/10.1109/ICCE-TW46550.2019.8991738
[12] Gregoire, P.-L., Desjardins, C., Laumonier, J., Chaib-draa, B.: Urban traffic control based on learning agents. In: 2007 IEEE Intelligent Transportation Systems Conference, pp. 916-921 (2007). https://doi.org/10. 1109/ITSC.2007.4357719
[13] Cools, S.-B., Gershenson, C., D'Hooghe, B.: Self-organizing traffic lights: A realistic simulation. Advances in applied self-organizing systems, 45-55 (2013)
[14] Rachmadi, M.F., Al Afif, F., Jatmiko, W., Mursanto, P., Manggala, E., Ma'sum, M.A., Wibowo, A.: Adaptive traffic signal control system using camera sensor and embedded system. In: TENCON 2011-2011 IEEE Region 10 Conference, pp. 1261-1265 (2011). IEEE
[15] Viswanathan, V., Santhanam, V.: Intelligent traffic signal control using wireless sensor networks. In: Proceedings of the 2nd International Conference on Advances in Electrical and Electronics Engineering (ICAEE'2013), March, pp. 17-18 (2013)
[16] Rotake, D., Karmore, S.: Intelligent traffic signal control system using embedded system. Innovative systems design and engineering 3(5), 11-20 (2012)
[17] Khalid, M.: Intelligent traffic lights control by fuzzy logic. Malaysian Journal of Computer Science 9(2), 29-35 (1996)
[18] Alam, J., Pandey, M., Ahmed, H.: Intellegent traffic light control system for isolated intersection using fuzzy logic. In: Conference on Advances in Communication and Control Systems (CAC2S 2013), pp. 209-215 (2013). Atlantis Press

[19] Homaei, H., Hejazi, S., Dehghan, S.A.M.: A new traffic light controller using fuzzy logic for a full single junction involving emergency vehicle preemption. Journal of Uncertain Systems 9(1), 49-61 (2015)
[20] Mohanaselvi, S., Shanpriya, B.: Application of fuzzy logic to control traffic signals. AIP Conference Proceedings 2112(1), 020045 (2019) https://aip.scitation.org/doi/pdf/10.1063/1.5112230. https://doi.org/10. 1063/1.5112230
[21] Hu, Y., Thomas, P., Stonier, R.J.: Traffic signal control using fuzzy logic and evolutionary algorithms. In: 2007 IEEE Congress on Evolutionary Computation, pp. 1785-1792 (2007). IEEE
[22] Singh, L., Tripathi, S., Arora, H.: Time optimization for traffic signal control using genetic algorithm. International Journal of Recent Trends in Engineering 2(2), 4 (2009)
[23] Angraeni, N., Muslim, M., Putra, A.: Traffic control optimization on isolated intersection using fuzzy neural network and modified particle swarm optimization. Journal of Physics: Conference Series 1321, 032023 (2019). https://doi.org/10.1088/1742-6596/1321/3/032023
[24] Abushehab, R.K., Abdalhaq, B.K., Sartawi, B.: Genetic vs. particle swarm optimization techniques for traffic light signals timing. In: 2014 6th International Conference on Computer Science and Information Technology (CSIT), pp. 27-35 (2014). https://doi.org/10.1109/CSIT.2014. 6805975
[25] Srinivasan, D., Choy, M.C., Cheu, R.L.: Neural networks for real-time traffic signal control. IEEE Transactions on Intelligent Transportation Systems 7(3), 261-272 (2006). https://doi.org/10.1109/TITS.2006. 874716
[26] Chao, K.-H., Lee, R.-H., Wang, M.-H.: An intelligent traffic light control based on extension neural network. In: International Conference on Knowledge-Based Intelligent Information \& Engineering Systems (2008)
[27] Dhingra, G., Supreeth, S., Neha, K., Amruthashree, R., Eshitha, D.: Traffic management using convolution neural network. Int J Eng Adv Technol 8(5S), 8471 (2019)
[28] Araghi, S., Khosravi, A., Creighton, D.: Optimal design of traffic signal controller using neural networks and fuzzy logic systems. In: 2014 International Joint Conference on Neural Networks (IJCNN), pp. 42-47 (2014). https://doi.org/10.1109/IJCNN.2014.6889477
[29] Gao, J., Shen, Y., Liu, J., Ito, M., Shiratori, N.: Adaptive Traffic Signal

Control: Deep Reinforcement Learning Algorithm with Experience Replay and Target Network. arXiv (2017). https://doi.org/10.48550/ARXIV. 1705.02755. https://arxiv.org/abs/1705.02755
[30] Genders, W., Razavi, S.: Using a Deep Reinforcement Learning Agent for Traffic Signal Control. arXiv (2016). https://doi.org/10.48550/ARXIV. 1611.01142. https://arxiv.org/abs/1611.01142
[31] Mousavi, S.S., Schukat, M., Howley, E.: Traffic Light Control Using Deep Policy-Gradient and Value-Function Based Reinforcement Learning. arXiv (2017). https://doi.org/10.48550/ARXIV.1704.08883. https: //arxiv.org/abs/1704.08883
[32] Kumar, N., Rahman, S.S.: Deep reinforcement learning with vehicle heterogeneity based traffic light control for intelligent transportation system. In: 2019 IEEE International Conference on Industrial Internet (ICII), pp. 28-33 (2019). https://doi.org/10.1109/ICII.2019.00016
[33] Chu, H.-C., Liao, Y.-X., Chang, L.-h., Lee, Y.-H.: Traffic light cycle configuration of single intersection based on modified q-learning. Applied Sciences 9, 4558 (2019). https://doi.org/10.3390/app9214558
[34] Bouktif, S., Cheniki, A., Ouni, A.: Traffic signal control using hybrid action space deep reinforcement learning. Sensors 21, 2302 (2021). https: //doi.org/10.3390/s21072302
[35] Fujimoto, S., Hoof, H., Meger, D.: Addressing function approximation error in actor-critic methods. In: International Conference on Machine Learning, pp. 1587-1596 (2018). PMLR

