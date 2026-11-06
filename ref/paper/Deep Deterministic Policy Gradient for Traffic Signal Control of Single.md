# Deep Deterministic Policy Gradient for Traffic Signal Control of Single Intersection 

Hali Pang, Weilong Gao*<br>College of Information Science and Engineering, Northeastern University, Shenyang, 110819, China<br>*Corresponding author's email: weilongneu@163.com


#### Abstract

This paper aims to apply deep reinforcement learning algorithms to signal control at single intersection to relieve traffic congestion. A deep deterministic policy gradient (DDPG) based method in which continuous actions and variable phases sequence and cycle time adopted is proposed to adjust the sequence and duration of signal phases to minimize average vehicle delay time. The performance of the proposed method is compared with deep Q network (DQN) and fix-time control. Simulation results indicate that DDPG algorithm is superior to DQN algorithm and fix-time control method in dynamic traffic environment.


Keywords: Deep Reinforcement Learning, Deep Deterministic Policy Gradient, Single Intersection, Traffic Signal Control

## 1 INTRODUCTION

Intersection traffic signal control is important to urban traffic efficiency. Efficient traffic signal control can improve the capacity of intersections, save time and reduce emissions. The traditional fix-time control method sets fixed phase sequence and phase execution time, which cannot adjust to the changes of traffic flow. It is easy to cause the waste of signal resources, resulting in traffic congestion or roads idle. Therefore, fuzzy logic [1, 2], neural network [3], evolutionary algorithm [4] and other methods have been proposed to solve traffic signal control successively and these algorithms overcome the disadvantages of fix-time control in some extent. However, the common weakness of these algorithms is lacking the ability of self-learning, and can-not adapt to the time-varying traffic state dynamically to control traffic signal reasonably and efficiently.
Reinforcement learning algorithm is a model-free unsupervised machine learning algorithm. It can gradually accumulate experience and make better and better decisions through the self-learning process without requiring a complete understanding of the environment in advance. The algorithm becomes more and more intelligent in the self-learning process. This method is quite suitable for dealing with dynamic problems, such as traffic signal control. So many researchers used reinforcement learning algorithm to solve the traffic signal control problem.
Genders [5] combined Q-learning with a deep convolutional neural network to control the traffic signals, the current vehicle position matrix, vehicle speed matrix and current phase are used as input information, the CNN automatically extracts traffic flow characteristics, and the satisfactory results were obtained. Gao [6] train a neural network with experience replay and target network to control the traffic signal, these techniques improve the algorithm stability. However, Q-learning is a method based on values, it can only select actions in discrete action space, the drawback will cause to miss the best solution. Some reinforcement learning methods base on policy can output the continuous action, which make up for the defects of method based on value. Mousavi [7] used deep policy gradient, deep Q-learning, shallow neural network to solve traffic signal problem, and compared the methods respectively. The results showed that DPG and DQN are better than that of shallow neural network in effects. Deep deterministic policy gradient (DDPG) is a deep reinforcement learning algorithm based on policy selection action, which is an improvement of Deep Policy Gradient (DPG). DDPG has been widely used because of its strong learning ability and stability. Casas [8] applied DDPG to the traffic signal control and showed the effectiveness of the algorithm in the environment of single intersection, trunk intersection and regional intersection. However, this paper adopts the fix cycle time and phase sequence, it reduces the control efficiency. In addition, the action is defined as the proportion of the duration of different phase in the next cycle, which leads to the excessive time interval between decision points and reduces the timeliness of the decision.

In this paper, DDPG algorithm is applied to traffic signal control problem and a variable phase sequence traffic signal control method for single intersection is proposed. A micro-traffic simulation software called SUMO is used to train and simulate the signal controller and the results show that proposed method is superior to DQN and fix-time control in optimizing traffic signal.

## 2 SINGLE INTERSECTION SIGNAL CONTROL

Our research object is a single traffic intersection. There are 2 lanes in each direction, the inner lane is for vehicles turning left and the outside lane is for vehicles going straight and turning right. Vehicles at this intersection run
under control of traffic signals: vehicles can only pass the intersection when the light is green and must stop to waiting when the light turns to red. If the traffic light turns to yellow, vehicles should slow down and prepare to stop. There are 4 green phases: east-west straight phase, east-west left turning phase, north-south straight phase, north-south left turning phase. To ensure safety, a 3s yellow phase is set between the phases shift for buffering. The phase scheme is shown in Table 1.

Table1. Phase Scheme
| Phase 1 EWG | Phase 2 EWY | Phase 3 EWLG | Phase 4 EWLY |
| :--- | :--- | :--- | :--- |
| Go straight or turn right from west or east | Wait | Turn left from west or east | Wait |
| Phase 5 SNG | Phase 6 SNY | Phase 7 SNLG | Phase 8 SNLY |
| Go straight or turn right from north or south | Wait | Turn left from north or south | Wait |


Single traffic intersection signal control problem can be described as follows: how to determine the order and execution time of the traffic signal phases to maximize the efficiency of intersections under dynamic vehicle flow. In this paper, the average delay is used to measure the traffic efficiency.

## 3 REINFORCEMENT LEARNING FOR TRAFFIC SIGNAL CONTROL

The vehicle flow is dynamic, and the difficulty of traffic intersection signal control is to design an adaptive controller which can adapt to the dynamic traffic environment. From a macro perspective, traffic signal control is a multiple stages sequential decision problem, which can be abstracted as a Markov Decision Process (MDP) and is suitable to be solved by reinforcement learning algorithm. A general reinforcement learning frame is shown in Figure 1. Controller decides an action based on the current traffic state, the action changes environment, and the environment return a reward to the controller, the controller optimize network parameters based on the reward. After training, the controller gradually learned to adjust the phase order and execution time of each phase according to the traffic state, so as to achieve the goal of minimizing the average delay time of vehicles.

![](https://cdn.mathpix.com/cropped/48068555-e29d-42c7-8165-2a8cb9f7b12a-2.jpg?height=440&width=612&top_left_y=174&top_left_x=1197)
Fig 1. Signal control system in intersection

We use two reinforcement learning methods to train the controller, and the two algorithms are introduced as follow:

### 3.1 Deep Q Network

When the dimension of environment state and action is low, a Q-table is enough to store the value of action under a certain state. However, when environment states and actions are high-dimensional and continuous, it is not reality to store Q value in Q tables. So, a function is used to fit Q value. When similar states are input into the function, the similar actions should be output, the function is as follow:

$$
Q(S, A ; \theta) \approx Q^{\prime}(S, A)
$$

In the equation (1), Q represents the value of action under the state S with the parameter $\theta$. Q function is approximated to the optimal Q value by updating parameters. Deep neural network can automatically extract complex features and is suitable as a fitting function. This method is called DQN algorithm. It combines the perceptual ability of neural networks with the decision-making ability of reinforcement learning. In order to ensure the convergence and stability of DQN algorithm, the following two mechanisms are added into DQN:

- Experience Replay: the experience acquired in the learning process is saved as experience samples, and then a fixed number of experience samples are randomly selected for training, which destroys the correlation between training samples.
- Target Network: there is a network whose architecture is corresponding to the main network structure, but update frequency of this network is different with the main network.
The framework of DQN algorithm is shown in Figure 2

![](https://cdn.mathpix.com/cropped/48068555-e29d-42c7-8165-2a8cb9f7b12a-3.jpg?height=376&width=713&top_left_y=172&top_left_x=279)
Fig 2. The frame of DQN algorithm

The process of DQN is summarized in algorithm1:

```
Algorithm1 DQN for signal control
    Randomly initialize weights of \(Q\left(S, A \mid \theta^{\pi}\right)\)
    Initialize target network weights \(\theta^{Q^{\prime}} \leftarrow \theta^{Q}\)
    Initialize replay memory D to capacity N
    Initialize max training step T and current step t
    While \((\mathrm{t}<\mathrm{T})\) :
        If \(\mathrm{t}<\mathrm{N}\) :
            Randomly choose Action
        Else:
            Action \(=\pi\left(S t \mid \theta^{\pi}\right)+\) noise
        Execute At in simulator and get Rt and St+1
        Set: St+1=St
        Store transition \(\left(S_{t}, A_{t}, R_{t}, S_{t+1}\right)\) in R
        Sample from R a batch of N transitions
    Update Q network by minimizing the loss:
            Loss \(=\frac{1}{m} \sum_{i=1}^{m}\left\{\left(R_{t}+\gamma \max _{A^{\prime}} Q\left(S_{t+1}, A^{\prime}\right)\right)-Q\left(S_{t}, A_{t}\right)\right\}\)
    Update target network every K steps:
        \(\theta^{Q^{\prime}} \leftarrow \theta^{Q}\)
```


### 3.2 Deep Deterministic Policy Gradient

DQN shows a great learning effect in many practical problems, but it is a value-based algorithm, which can only select actions in discrete space and cannot output continuous actions. The policy-based method can select actions in continuous space and is more suitable for traffic signal control problems.
DDPG is a policy based reinforcement learning algorithm. There are two major neural networks in the algorithm: an Actor network and a Critic network. Actor network is used to approximate the policy function, the input is the current traffic state, the output is a continuous action to control the traffic signal. Critic network is used to approximate the value function. Its input is the action and state output from the Actor network. The Q value of the output evaluates the action, and the Actor updates according to the evaluation. The two networks both have copy networks, the same structure as the main network, but the parameter update speed is different. In addition to the Actor-Critic mechanism, DDPG also combines the experience replay mechanism and the target network mechanism. The framework of DDPG algorithm is shown in Figure 3

![](https://cdn.mathpix.com/cropped/48068555-e29d-42c7-8165-2a8cb9f7b12a-3.jpg?height=363&width=750&top_left_y=344&top_left_x=1076)
Fig 3. The frame of DDPG algorithm

The process of DDPG is summarized in algorithm2:

```
Algorithm 2 DDPG for single signal control
    Randomly initialize weights of \(Q\left(S, A \mid \theta^{\pi}\right), \pi\left(S \mid \theta^{\pi}\right)\)
    Initialize target net weights \(\theta^{Q^{\prime}} \leftarrow \theta^{Q}, \theta^{\pi^{\prime}} \leftarrow \theta^{\pi}\)
    Initialize replay memory D to capacity N
    Initialize maximum step T, train step t
    While(t<T)
        If \(\mathrm{t}<\mathrm{N}\) :
        Randomly choose Action
        Else:
        Action \(=\pi\left(S t \mid \theta^{\pi}\right)+\) noise
        Execute At in simulator and get Rt and St+1
        Set: St+1=St
        Store transition \(\left(S_{t}, A_{t}, R_{t}, S_{t+1}\right)\) in R
        Sample from R a batch of N transitions
    Set:
            \(\mathrm{y}_{\mathrm{t}}=R_{t}+\gamma Q^{\prime}\left(S_{t+1}, \pi^{\prime}\left(S_{t+1} \mid \theta^{\pi^{\prime}}\right) \mid \theta^{Q^{\prime}}\right)\)
    Update critic by minimizing the loss:
            \(L\) oss \(=\frac{1}{m} \sum_{t}\left(y_{\mathrm{t}}-Q\left(S_{t}, A_{t} \mid \theta^{Q}\right)\right)^{2}\)
        Update the actor by the sampled policy gradient:
        \(\left.\left.\nabla_{\theta^{\pi}} L o s s \approx \frac{1}{m} \sum_{t} \nabla_{A} Q\left(S, A \mid \theta^{Q}\right)\right|_{S=S_{t}, A=\pi(S t)} \nabla_{\theta^{\pi}} \pi\left(S \mid \theta^{\pi}\right) \right\rvert\, S_{t}\)
        Update the target networks:
            \(\theta^{Q^{\prime}} \leftarrow \tau \theta^{Q}+(1-\tau) \theta^{Q^{\prime}}\)
        \(\theta^{\pi^{\prime}} \leftarrow \tau \theta^{\pi}+(1-\tau) \theta^{\pi^{\prime}}\)
```

States, actions and rewards are three key factors of reinforcement learning. The state space representation, phase execution strategy and reward mechanism in our problem are given as follows:

### 3.3 State Space

The real-time position of all vehicles heading for the intersection is adopted to represent the traffic state. The
length of the lane segment starting from the parking line is divided into units of length c. the size of c is set according to the vehicle length and safe distance to ensure that there is at most one car in each interval. If there is no vehicle in an interval at a certain time, then the number at the corresponding position in the array is 0 , otherwise it is 1. The real-time location information of vehicles can not only reflect the current state of traffic flow, but also be used to predict the state of traffic flow at the next moment, which is more accurate than the simple vehicle queue length to describe the state of traffic. The state definition is shown in Figure 4, Figure 4 (a) represents the actual vehicle position on the road, and Figure 4 (b) represents the state matrix of the lane.

![](https://cdn.mathpix.com/cropped/48068555-e29d-42c7-8165-2a8cb9f7b12a-4.jpg?height=215&width=746&top_left_y=769&top_left_x=288)
Fig 4. The method to define state

### 3.4 Action Space

In DQN, four green light phases are used as actions. The action set is \{phase1, phase3, phase5, phase7\}.The minimum execution time of the phase is fixed (5 s), an action is made after the last phase finished. If the current phase is the same as the chosen phase, the controller will continue to implement the current phase, the equivalent of prolong the current phase. If the current phase is inconsistent with the phase to be executed, a yellow phase will be automatically added to switch to the decision phase. This method dose not fix the phase sequence or phase duration, but it is easy to miss better time scheme because of its discrete action selection.
In DDPG, phases order is fixed before action executing, action is the time of next green phase. If the output time is smaller than minimum green light time (5s), controller does not carry out the green light phase, and skip over this phase, and execute the next decision directly, In this way, the utilization of signal time can be improved, and the phases order is variable. It is more flexible, and has stronger adaptive ability to control the traffic flow at the intersection with dynamic traffic flow effectively. In addition, before the conversion between different green signal phases, the corresponding yellow light phase should be added to prevent the collision of vehicles.

### 3.5 Reward

The purpose of signal control at intersections is to reduce congestion and delay time. Therefore, the average delay time of vehicles is used as reward function, the function is as follow:

$$
R_{\mathrm{t}}=k *\left(D_{0}-D_{t}\right)
$$

In the equation (2), $R_{t}$ and $D_{t}$ in the formula represent the reward and the total delay time of the vehicle after the execution of the action respectively. $D_{0}$ is the expected total delay time of the vehicle, which is a constant. Parameter $K$ reduces the magnitude of rewards and guarantee the stability of learning.

## 4 EXPERIMENTS AND RESULTS ANALYSIS

In this section, we first describe the hyper-parameters and training process. Then, the results with DDPG algorithm, DQN algorithm and fix-time control are compared. Finally, the experiment data are analyzed.

### 4.1 Training Configuration

The algorithms are programmed by python. Tensorflow library is used to build neural networks. The training and simulation of the controller are carried out in traffic micro-simulator SUMO.
The traffic environment parameters are as shown in Table 2.

Table2. Traffic environment parameters
| Length of lanes(m) | 750 |
| :--- | :--- |
| Length of vehicles(m) | 4 |
| Minimum distance between vehicles(m) | 2.5 |
| Maximal speed(m/s) | 5 |
| Minimum speed(m/s) | 10.67 |


Vehicles come from four directions: the north and south, east and west. Experiment results are affected by vehicle generation frequency and density. To ensure the dynamic traffic environment, vehicles are generated randomly. And we train the algorithms under three different vehicle densities (low, medium, high). The vehicle generation rate in all directions under different traffic density is shown in Table 3.

Table3. Vehicle generation rate of different traffic density
| Vehicle density grade | Low | Medium | High |
| :--- | :--- | :--- | :--- |
| Vehicle generate density(unit/s) | 10.67 | 13.33 | 16 |


The hyper-parameters of the algorithms are shown in Table 4.

Table4. The hyper-parameter of algorithms
| Hyper-parameter | DDPG | DQN |
| :--- | :--- | :--- |
| Replay Buffer size | 10000 | 10000 |
| Batch size | 32 | 32 |
| Discount rate $\gamma$ | 0.99 | 0.99 |
| Learning rate | 0.0005/0.0005 | 0.0005 |


### 4.2 Experiment Result

The training processes under three different vehicle
density are shown as Figure 5, 6, 7, abscissa axis represents learning step; the average vehicle delay time every 300 step is recorded in the Figures.

![](https://cdn.mathpix.com/cropped/48068555-e29d-42c7-8165-2a8cb9f7b12a-5.jpg?height=672&width=784&top_left_y=292&top_left_x=279)
Fig 5. Training process under low vehicle density

![](https://cdn.mathpix.com/cropped/48068555-e29d-42c7-8165-2a8cb9f7b12a-5.jpg?height=640&width=782&top_left_y=1053&top_left_x=279)
Fig 6. Training process under medium vehicle density

![](https://cdn.mathpix.com/cropped/48068555-e29d-42c7-8165-2a8cb9f7b12a-5.jpg?height=632&width=773&top_left_y=1742&top_left_x=279)
Fig 7. Training process under high vehicle density

It can be seen clearly from the figures that the average vehicle delay of fix-time control fluctuates within a certain high range, and with the increase of traffic flow, the mean value of delay increases and the fluctuation range also increases, since the timing control cannot make real-time decisions based on the dynamic traffic conditions. It means the passing efficiency of the intersection is low for most of the time. This reflects the disadvantages of timing control in some extent.
In the figures, the trends of DDPG and DQN are roughly the same during training. At the early period of training, controller randomly chooses actions to fill the memory buffer, so there is no optimization effects shown; when the memory buffer is filled up, the controller start learning and the average delay keeps decreasing with time.

When the training is carried out to a certain extent, the average delay no longer decreases significantly, but fluctuates within a very small range, which indicates that the controller has learned a quiet good phase control strategy.

### 4.3 Simulation Results Analysis

We compare the simulation results obtained by fix-time control, DQN and DDPG algorithm, under three different vehicle densities, the comparison results are shown in Table5.6.7.

Table5. The comparison of results under low vehicle density
| Method | Mean value(s) | Standard deviation | Maximal value(s) | Minimum Value(s) |
| :--- | :--- | :--- | :--- | :--- |
| DDPG | 14.33 | 0.61 | 16.28 | 13.04 |
| DQN | 17.95 | 0.81 | 19.19 | 15.91 |
| Fix-time | 30.56 | 0.85 | 33.20 | 28.08 |


density

| Method | Mean value(s) | Standard deviation | Maximal value(s) | Minimum Value(s) |
| :--- | :--- | :--- | :--- | :--- |
| DDPG | 16.87 | 0.603 | 18.45 | 15.53 |
| DQN | 20.22 | 0.96 | 23.56 | 18.23 |
| Fix-time | 37.31 | 2.17 | 43.61 | 33.86 |

Table7. The comparison of results under high vehicle density

Table6. The comparison of results under medium vehicle
| Method | Mean value(s) | Standard deviation | Maximal value(s) | Minimum Value(s) |
| :--- | :--- | :--- | :--- | :--- |
| DDPG | 20.67 | 0.75 | 22.30 | 18.56 |
| DQN | 23.03 | 1.15 | 29.32 | 20.05 |
| Fix-time | 40.67 | 2.38 | 48.5 | 36.26 |


From the results above, It can found that the average delay of DDPG are 20\%, 17\%, 10\% are lower than that of DQN respectively, and $51 \%, 55 \%, 49 \%$ lower than
fix-time control respectively in three different vehicle density. In addition, the standard deviation of DDPG is lower than that of DQN. So, it concludes that DDPG outperform DQN in efficiency and stability.

## 5 CONCLUSION

In this paper, two deep reinforcement learning algorithms are applied to traffic signal control of single intersection. The algorithms are tested in three traffic environment of different vehicle densities. The results show that DDPG algorithm is superior to DQN algorithm and the method of fixed time control in efficiency and stability. The reason of DDPG outperform DQN is that DDPG combines value-based method with policy-based method, and the Actor-Critic mechanism is used in the algorithm. In additions, DDPG outputs continuous action, while DQN can only output discrete action, and continuous action is more suitable for obtaining a fine phase execution time to control traffic efficiently.

## REFERENCES

[1] Pappis, C., Mamdani, E. A Fuzzy Logic Controller for a Traffic Junction. IEEE Transactions on Systems, Man, and Cybernetics 7, 707-717 (1977)
[2] Li,Y.,Fan,X. Design of Signal Controllers for Urban Intersections Based on Fussy Logic and Weightings. In: 6thIEEE Conference on Intelligent Transportation Systems,vol.1,pp.867-871. IEEE Press, New York (2003)
[3] Srinivasan, D., Choy, M.C., Cheu, R.L. Neural Networks for Real-Time Traffic Signal Control. IEEE Transactions on Intelligent Transportation Systems 7(3), 261-272 (2006)
[4] Chang, S.C., Tsai, M.W., Huang, G.W. A GA Based Intelligent Traffic Signal Scheduling Model. In: IEEE Symposium on Computational Intelligence in Scheduling, pp. 93-97. IEEE Press, New York (2007)
[5] Genders W, Razavi S. Using a Deep Reinforcement Learning Agent for Traffic Signal Control. arXiv preprint arXiv: 1611.01142, 2016.
[6] J. Gao, Y. Shen, J. Liu, M. Ito, and N. Shiratori. Adaptive traffic signal control: Deep reinforcement learning algorithm with experience replay and target network. arXiv preprint arXiv: 1705.02755, May 2017.
[7] S. S. Mousavi, M. Schukat, P. Corcoran, and E. Howley, Traffic light control using deep policy-gradient and value-function based reinforcement learning. arXiv preprint arXiv: 1704.08883, April 2017
[8] Noe Casas. Deep deterministic policy gradient for urban traffic light control. arXiv preprint arXiv: 1703.09035, 2017.
