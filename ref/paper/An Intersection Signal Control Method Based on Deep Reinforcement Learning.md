# An Intersection Signal Control Method Based on Deep Reinforcement Learning 

PANG Ha-li, DING Ke*<br>College of Information Science and Engineering, Northeastern University, Shenyang, 110819, China<br>*corresponding author's email: stu_dingke@163.com


#### Abstract

Urban traffic flow is dynamic and uncertain. In this paper, we combine the deep learning and the reinforcement learning, and design an intersection signal controller based on Q-learning and convolutional neural network. We redefine the state space and the reward function. The training and simulation of the controller are carried out in traffic microsimulator SUMO. Compared with timing control, the results show that the method we have proposed is feasible and more effective.


Keywords- Deep leaning, Reinforcement learning, Intersection signal control

## I. Introduction

Traffic signal control plays an important role in reducing the pressure of urban traffic. Due to the limitation of the traditional timing control, the intelligent signal control methods based on optimal control, fuzzy control and neural network control have been proposed [1-4]. These methods have, to a certain extent, increased the utilization of green light resource. But the controller lacks the ability of learning, and the ability of adapting to changes in the environment is not strong. The traffic control method based on the reinforcement learning does not need to establish the precise control model for the intersection, and can adjust the control strategy in real time according to the state of intersection, and find the optimal one.

Abdulhai B et al. applied reinforcement learning to intersection signal control. The experimental results showed that this control method can have significant effect in the relatively congested traffic state [5]. Zhao X H et al. proposed an intersection signal control method based on BP neural network and Q-learning. They used the state of the intersection and the action to be carried out as the inputs of the neural network, and made the BP neural network approximate the Q-function by optimizing the neural network weights [6]. I Arel et al. introduced a novel use of a multi-agent system and reinforcement learning (RL) framework to obtain an efficient traffic signal control policy. They aimed at minimizing the average delay, congestion and likelihood of intersection cross-blocking [7]. S Araghi et al. used Q-learning to control the green time of the single intersection. They defined a new reward function. The reward was the average difference between the number of cars that entered the intersection in the current cycle and the length of queues in related approaching links at the end of the cycle time [8]. Most of these methods use the queuing length of the vehicles to describe the traffic states of the intersection. They miss some of the traffic information, resulting in intelligent controller can't be fully aware of environmental information, thereby affecting the signal control effect.

In this paper, we combine the deep learning and the reinforcement learning, and design a signal controller based on Q-learning and convolutional neural network. The training and simulation of the controller are carried out in traffic micro-simulator SUMO. The results show that the method we have proposed is feasible and effective.

## II. Signal Control of Single Intersection Based on Deep Reinforcement Learning

In this paper, we design a single intersection model including 2 lanes approaching the intersection for each direction, as shown in Figure 1. In order to avoid traffic congestion in all directions and to ensure traffic safety, we design eight signal phases, as shown in Table 1.

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-1.jpg?height=584&width=683&top_left_y=1246&top_left_x=1186)
Figure 1. Single intersection model

Table 1 Phase Scheme
| Phase 1 EWG | Phase 2 EWY | Phase 3 EWLG | Phase 4 EWLY |
| :--- | :--- | :--- | :--- |
| Go straight or turn right from west or east | Wait | Turn left from west or east | Wait |
| Phase 5 SNG | Phase 6 SNY | Phase 7 SNLG | Phase 8 SNLY |
| Go straight or turn right from north or south | Wait | Turn left from north or south | Wait |


The four yellow light phases (phase 2, 4, 6, 8) are buffer phases added to ensure safety after the end of the green light
phase, with duration of 3s. During the yellow light phase, other signal lights remain unchanged.

Urban traffic flow is dynamic and random. The traditional control of fixed phase sequence may cause that cars in some lanes are few, while cars in other lanes are a lot sometimes. Therefore, according to the actual traffic states, we make the sequence of phases variable. This requires that when the traffic flow changes, the signal control system can sense this change online, and can select the appropriate signal plan for the new traffic states. In this paper, we propose a traffic signal controller based on reinforcement learning. The controller can decide the signal phase and duration according to the real-time changes in traffic environment and learn the optimal signal control strategy by interacting with the traffic environment. Traffic signal control process is shown in Figure 2.

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-2.jpg?height=187&width=739&top_left_y=855&top_left_x=266)
Figure 2. Signal control system in intersection

The traffic signal controller is composed of convolutional neural network based on Q-learning. The controller selects the green light phase according to the current traffic state. The new traffic state appears in intersection and a reward is given to the controller after the decision is carried out. Through online training by Q-learning, the controller gets the ability to automatically seek the optimal control strategy according to different traffic states. The design of the controller involves three aspects: the traffic state space, the signal phase decision (actions set) and the reward.
A. State space

Traditionally, vehicle queuing length or traffic flow in each direction are used to describe traffic states [5-8]. This method can't accurately show the real-time positions of the vehicles on the lane, which will miss some traffic information. The real-time position information of the vehicle not only reflects current traffic state, but also can be used to forecast the subsequent traffic state. Therefore, it can describe the traffic state more accurately than the simple vehicle queuing length. Therefore, we use the real-time positions of the vehicles on each lane to describe traffic state.

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-2.jpg?height=378&width=761&top_left_y=1964&top_left_x=260)
Figure 3. (a) Two lanes from west to east (b) Twodimensional array

For example: the traffic state in a phase is shown in Figure 3(a). For each lane approaching the intersection, we discretize a length $l$ of the lane segment, beginning at the stop line, into cells of length $q$. The size of $q$ is set according to the length of the vehicle and the distance between vehicles to ensure that there is only one car in each cell. As shown in Fig 3(b), the position of each vehicle on the lane can be represented by a two-dimensional array. Each element of the array corresponds to one cell on the lane. If there is no vehicle in the cell, then the corresponding element in the array is 0, otherwise 1.
B. Signal phase decision

The purpose of the traffic signal control is to determine the signal phase and duration based on changes of traffic states.

Actions set of traffic control is $\mathrm{A}=$ \{switch to phase 1, switch to phase 3, switch to phase 5, switch to phase 7\}. Each phase has a minimum time of green light phase (20s). If the current green light phase is the same as the selected phase, the duration of current green light phase is extended by 4s. If the duration of green light phase reaches the maximum (80s), the signal light switches to the next green light phase and the duration is 20s; otherwise, the signal light carries out the corresponding yellow light phase (3s), then switches to the next green light phase. The yellow light phase appears only as a buffer phase when the green light phase ends.
C. Reward

The reward provided by the environment is an evaluation of the control decision, and will have an impact on the next decision. Traditional Q-learning methods generally design reward functions based on only one traffic parameter in simulation. But we need to consider a variety of factors to evaluate a decision. Therefore, we design the following reward function:

$$
R_{i}=\left\{\begin{array}{l}
f\left(n_{i}-t_{i} n_{0}\right)+r_{0}, \quad \text { if maximum queuing length is reduced } \\
f\left(n_{i}-t_{i} n_{0}\right),
\end{array}\right.
$$

Where $\mathrm{R}_{i}$ is the reward obtained after the $i$ th selected green light phase is carried out completely; $n_{i}$ is the number of vehicles passing through intersection between the $i$ th and the $(i+1)$ th decision point; $t_{i}$ is the green time between the $i$ th and $(i+1)$ th decision point; $n_{0}$ is half of the average maximum number of vehicles passing through per unit time $(1 \mathrm{~s}) ; r_{0}$ is an additional reward defined by the system; $f$ is the conversion function between the number of vehicles and the reward. $n_{0}$ and $r_{0}$ are constants and are set according to the real simulation experiment. We choose a proportional function with coefficient of 1 as $f$.
D. Controller and learning algorithm

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-2.jpg?height=232&width=808&top_left_y=2090&top_left_x=1100)
Figure 4. Single intersection model

We design a single intersection signal control system based on Q-learning and convolutional neural network, as shown in Figure 4. The inputs of the convolutional neural network are two 0/1 arrays corresponding to the traffic states at the decision point and one second before the decision point, and the Q-values corresponding to the four green light phases are outputs. The agent selects the green light phase to be carried out according to the decreasing $\varepsilon$-greedy exploration policy. After the phase is completed, the traffic state changes, and the agent gets a reward at the same time. The weights of the convolutional neural network are then optimized. Finally, the new state will be input of the neural network again. By repeating this process, the neural network finally approximates the Q-function, the agent will get the optimal control strategy. The convolutional neural network that we design has five layers. The first three layers are convolutional layers with convolutional kernels of size 2x2 applied with stride 1. The difference is that the first layer is the input layer, using 32 convolutional kernels, the second and third layers are 64. The fourth layer is a fully-connected layer, using 512 neurons. The fifth layer is the output layer with 4 neurons. Each layer uses rectified linear units activation function except fifth layer. The initial $\varepsilon$ in decreasing $\varepsilon$-greedy exploration policy is 1 and becomes 0.0001 after reducing 400000 times. The following is the deep reinforcement learning algorithm used in this paper.
Algorithm:
Initialize the weights of the convolutional neural network Initialize reply memory $D$
Observe the initial traffic state $s$
Repeat:
Select an action a
Select a random action with probability $\varepsilon$
Otherwise select an action with the largest Q-value

Carry out action a
Get the reward $r$ from the environment and observe the new state s'
Store experience $<s, a, r, s^{\prime}>$ in memory $D$
Randomly sample batch_size experiences from memory $D$
Train neural network according to the loss

$$
\mathrm{L}=\frac{1}{2}\left[r+\max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime}\right)-Q(s, a)\right]^{2}
$$

$s=s^{\prime}$
Until terminated
We use experience replay in the process of training agent. Each experience is represented by <s, a, r, s'> and is stored in memory D. When the number of experiences in memory D reaches 20 000, the training begins. Batch_size is 16 . Memory D can only store up to 200000 experiences.

## III. EXPERIMENTAL SETUP

The simulation experiments are based on traffic microsimulator SUMO. We use application programming interface (API) provided by SUMO and combine with python programming language to implement control strategy and simulation data collection. Convolutional neural network is implemented using TensorFlow.

Traffic simulation scene of single intersection is shown in Figure 1. The vehicles start from four directions. The distance between the origin of the vehicle and the stop line in intersection is 750m. The length of the vehicle is 4m, the minimum distance between vehicles is 2.5m, the starting speed is $5 \mathrm{~m} / \mathrm{s}$, the maximum speed is $10.67 \mathrm{~m} / \mathrm{s}$. When the traffic state space is defined, $l$ is set to 180m and $q$ is 6m. We train agent for 4400 training epochs, where each epoch is 4500s of simulated traffic. In Q-learning, the learning rate is 0.001 and the discount factor is 0.99 . We set the fixed phase sequence, and the duration of the green light phase is 20s in the timing control.

The way the vehicles are generated will greatly affect the effect of the traffic simulation. For generation of vehicles, we use a binomial distribution to approximate the Poisson process and set two fixed vehicle generation rates. One is two cars are generated in one minute on average, the other is four. Each lane has a vehicle generation rate, and the vehicle generation rates of all lanes change randomly every two hours. The purpose of this is to destroy the balance of the number of vehicles in every lane towards the intersection, and at the same time greatly increase the complexity of the traffic state at the intersection.

## IV. RESULTS AND DISCUSSION

The followings are the simulation results of signal control method based on the deep reinforcement learning.

Figure 5,6,7,9 are the performances of the signal control based on deep reinforcement learning. From Figure 5, we can see that the number of the vehicles passing through shows a rising trend on the whole while training. From Figure 7 and Figure 9, we can see that due to decreasing $\varepsilon$ greedy exploration policy, most of the actions of the agent are random at the beginning, they may be unreasonable. So the intersection will show a crowded state, the queuing length increases, which leads to the longer average delay of each vehicle. As the epochs progress, the average delay of each vehicle and average queuing length of each lane are reduced. In the end, they all reduce by about 75\%. From Figure 6, we can see that the average rewards in the first 2000 epochs show a rising trend, and the agent receive more and more rewards after action is carried out.

Figure 8 and Figure 10 are the simulation results under timing control. Figure 8 is the average delay of each vehicle. Compared with Figure 7, we can clearly see that the average delay under timing control is very unstable throughout the simulation experiment. This means that the passing efficiency is very low for most of the time. Figure 10 is the average queuing length of each lane under timing control. Compared with Figure 9, the average queuing length under timing control is not satisfactory, and long queue will reduce the patience of the driver. So we can see that deep reinforcement learning control is better than timing control.

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-4.jpg?height=430&width=619&top_left_y=249&top_left_x=376)
Figure 5.The number of vehicles passing through

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-4.jpg?height=434&width=608&top_left_y=773&top_left_x=385)
Figure 7.Average delay while training

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-4.jpg?height=434&width=589&top_left_y=1308&top_left_x=404)
Figure 9.Average queuing length while training

## V. CONCLUSION

In this paper, we propose a new signal control method based on deep reinforcement learning. Compared with the timing control, the experimental results show that the method that we propose is more effective.

We can consider the future research work from the following two aspects. The one is to improve the generalization of this control method. Not only to improve the control effect for different traffic flow, but also to make agent that we have trained control different intersections well without repeated learning. The other is that our research is just about the control for single intersection. We have to study the control for two intersections and even multiple

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-4.jpg?height=432&width=602&top_left_y=249&top_left_x=1079)
Figure 6.Average reward while training

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-4.jpg?height=434&width=604&top_left_y=773&top_left_x=1074)
Figure 8.Average delay under timing control

![](https://cdn.mathpix.com/cropped/6ae23148-f4f7-46ed-b496-e6eaa5de7f85-4.jpg?height=436&width=591&top_left_y=1304&top_left_x=1089)
Figure 10. Average queuing length under timing control

intersections. This requires consideration of the mutual cooperation and communication among multiple agents. This is a challenge for us.

## References

[1] Nan T, Mengya A O, Wei L. Traffic Signal Coordination for Urban Arterial Roads Based on Fuzzy Neural Network[J]. Journal of Highway \& Transportation Research \& Development, 2012.
[2] Liu H H, Yang Z S. Real-time traffic signal control and simulation based on neural networks[J]. Journal of Transportation Systems Engineering \& Information Technology, 2008, 8(2):43-47.
[3] Fan X, Liu Y. Alterable-Phase Fuzzy Control Based on Neutral Network[J]. Journal of Transportation Systems Engineering \& Information Technology, 2008, 8(1):80-85.

[4] Pappis C P, Mamdani E H. A Fuzzy Logic Controller for a Trafc Junction[J]. IEEE Transactions on Systems Man \& Cybernetics, 2007, 7(10):707-717.
[5] Abdulhai B, Pringle R, Karakoulas G J. Reinforcement Learning for True Adaptive Traffic Signal Control[J]. Journal of Transportation Engineering, 2003, 129(3):278-285.
[6] Zhao X H, Shi J J, Zhen-Long L I, et al. Traffic Signal Control Based on Q-learning and BP Neural Network[J]. Journal of Highway \& Transportation Research \& Development, 2007.
[7] Arel I, Liu C, Urbanik T, et al. Reinforcement learning-based multiagent system for network traffic signal control[J]. Intelligent Transport Systems Iet, 2010, 4(2):128-135.
[8] Araghi S, Khosravi A, Johnstone M, et al. Q-learning method for controlling traffic signal phase time in a single intersection[C]// International IEEE Conference on Intelligent Transportation Systems. IEEE, 2013:1261-1265.
