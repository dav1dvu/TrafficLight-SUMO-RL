# Traffic Signal Control with Deep Q-Learning Network (DQN) Algorithm at Isolated Intersection 

Fan Qi ${ }^{1}$, Rui He ${ }^{1}$, Longhao Yan ${ }^{1}$, Junfeng Yao ${ }^{2,3}$, Ping Wang ${ }^{1 *}$, Xiangmo Zhao ${ }^{2}$<br>1. School of Electronic and Control Engineering, Chang' an University, Xi'an 710064, Shaanxi, China. E-mail: 2021232080@chd.edu.cn , 2021232001@chd.edu.cn , lhyan@chd.edu.cn<br>2. School of Information Engineering, Chang' an University, Xi'an 710064, Shaanxi, China. E-mail: jtbyaojf@126.com , xmzhao@chd.edu.cn<br>3. China Communications Information Technology Group Co. Ltd, Beijing 100088, China. *Corresponding author: pingwang@chd.edu.cn


#### Abstract

As traffic congestion in cities becomes severe, Intelligent Traffic Signal Control (ITSC) at the isolated intersection has been actively researched and proven to be an effective solution to it. At present, most of the isolated intersections' signals in cities use fixed-time control or actuated control, while the former method cannot dynamically adjust the signal timing scheme according to the real-time conditions of intersections, causing great traffic congestion. Although the latter one can dynamically adjust the signal timing scheme, it is local optimization and cannot obtain the optimal timing scheme. To improve them, this paper extracts the scenario model and implements signal timing optimization with an improved DQN algorithm, which takes a variety of traffic parameters as input and outputs a strategy for changing the signal phase. We refer to a typical intersection in Xi'an to build a virtual simulation platform and verify our proposed method on it. Experimental results show that the traffic signal control method based on Deep Q-Learning Network (DQN) Algorithm is superior to other methods. It reduces the average waiting time of vehicles by 26.7\% and decreases the queue length, which greatly improves the road efficiency of the intersection. Further, the traffic signal control method based on Deep Q-Learning Network (DQN) Algorithm also can be extended to the regional coordination control of road networks.


Key Words: Deep Q-Learning Network, Traffic signal control, Intelligent Traffic Signal Control (ITSC)

## 1 INTRODUCTION

In recent years, with the acceleration of urbanization process and the continuous increase of per capita vehicle ownership in China, urban traffic congestion has become more and more serious, which causes many problems, such as environmental problems (exhaust gas and noise pollution), safety problems (traffic accidents), etc. How to adopt corresponding strategies to solve road congestion problem has become the focus of research. In fact, intersection congestion is the main cause of the entire road congestion, and the best way to solve the congestion at the intersection is to use the advanced signal control algorithm to generate a better timing scheme. At present, Cities mostly use signal fixed-time control and actuated control. The former method generates a timing scheme in advance to control traffic signals based on the survey data of the intersection, so this method cannot adapt to the real-time conditions of intersections, resulting in vehicle delays and traffic congestion. Even in many cases, traffic police intervention is needed to prevent the congestion from getting worse. The latter is to set a vehicle detector on the entrance of the intersection, and then change the timing

[^0]scheme of traffic signal according to the traffic flow information detected by the detector. Compared with the former, it has the ability to adapt to the real-time conditions of intersections, but it is localized and often cannot get the optimal timing scheme. Therefore, it is very necessary to develop Intelligent Traffic Signal Control (ITSC) in cities. Among many intelligent control methods, reinforcement learning does not need to establish a complex mathematical model, it only needs to modify the strategy by continuously interacting with the environment and obtaining reward and punishment signals from the environment. It has excellent sequential decision-making ability, and has been applied to the field of traffic signal control by many scholars and achieved excellent results.
Up to now, a large number of researchers have applied intelligent algorithms to the field of adaptive traffic signal control. Chou et al. [1] presented a fuzzy logic based traffic junction signal controller (FTJSC), which has good performance under low, medium and high flow loads. Dai et al. [2] applied the algorithm of ADP theory to adjust the timing scheme of Isolated intersection signal. The simulation results show that compared with the widely used fixed-time control and actuated control, the ADP algorithm has better adaptability to different traffic flows. Tantawy et al. [3] summarized the method of using reinforcement learning to control the time of traffic signals from 1997 to 2010. Li et al. [4] used the queuing length as the input of the system at time t, and the phase switching as the action,
which verified the feasibility of the DQN algorithm in the field of traffic signal timing, but the traffic environment is relatively simple. Wei et al. [5] used the camera to extract the traffic situation at the intersection and used it with the queue length, waiting time, and current phase as the input, whether to switch the current phase as an action, and finally tested their method with real traffic data and got a good result. Liang et al. [6] discretized the intersection state into a position and velocity matrix as the state, and updated the duration of each phase as the state, then verified the feasibility of reinforcement learning to control traffic signals at intersections with straight, left, and right turns. Cui et al. [7] proposed a signal control scheme of regional intersections based on multi-agent proximal policy optimization (MA-PPO) algorithm. The scheme has the idea of distributed control and centralized optimization, which can dynamically adjust the output phase and duration according to the traffic flow of each intersection in the region, and finally reduce the total waiting time of vehicles in the region. Joo et al. [8] proposed a intelligent traffic signal control system using a Deep Q-network (DQN), which distributes the optimal green signal time by collecting and learning information about the intersection situation. In summary, their algorithm is effective, but the model is complex and the scenario is simple.
In this paper, we followed these achievements and experiences [3-18] and stablishes a DQN network to realize the control of traffic signal, focusing more on the construction of the scenario model and the simplification of the model framework.

## 2 METHOD

In this section, we first introduce the relationship between the traffic signal control problem and reinforcement learning models, and the basic principles of the DQN algorithm. Then, we would construct the experimental scenario. At last, we would design the traffic signal agent's DQN network structure and make a clear definition of state element, action space and reward.

### 2.1 Markov property of adaptive traffic signal control

An ideal Intelligent Traffic Signal Control (ITSC) system can adapt to the real-time traffic flow by changing its phase according to the real-time traffic conditions at the intersection. This process can be described by Markov's theorem. The traffic signal phase change depends only on the current traffic conditions, not on the historical traffic conditions. It is precise because of this feature that reinforcement learning can be introduced to control traffic signals. Among the many reinforcement learning methods, the Deep Q learning network (DQN) is relatively mature in this field.

### 2.2 Deep Q learning

Q learning is a model-free reinforcement learning method, which means that there is no way to know the feedback mechanism of the environment, such as the probability of state transition. It assigns a Q-value for the operation performed in a specific state, and the size of the Q-value reflects the quality of the operation performed. Traditional Q learning actually lists all states in the scene, and each state has a corresponding optimal action and its corresponding Q value. The general idea of this algorithm is to use $\varepsilon$-greedy strategy to sample data to generate trajectory, and perform strategy evaluation for each time step of the trajectory and update the Q value. The Q-value update formula is:

$$
\mathrm{Q}\left(\mathrm{~s}_{t}, \mathrm{a}, \mathrm{t}\right)=\mathrm{R}_{a, t+1}+\gamma \max \mathrm{Q}\left(\mathrm{~s}_{\mathrm{a}, \mathrm{t}+1, \mathrm{a}^{\prime}}, \mathrm{a}^{\prime}, \mathrm{t}+1\right)
$$

where $\mathrm{Q}\left(\mathrm{s}_{t}, \mathrm{a}, \mathrm{t}\right)$ is the action value function of action a in state $s$ at time $t, \mathrm{R}_{a, t+1}$ is the immediate reward for taking action $a$ in state $s . \gamma$ is the discount factor, the larger it is, the more long-term reward are valued.
Traditional Q learning requires a large enough matrix to store the state-behavior pair and its Q value. Therefore, it is only suitable for scenarios with a relatively small state space. However, in traffic scenarios, the state is infinite. If the matrix is used to store the state-behavior pairs and Its Q value, which is very unrealistic. At this time, it is necessary to find an approximate function V(s) , and use the method of function approximation to express the behavior value function:

$$
\mathrm{V}(\mathrm{~s})=\hat{\mathrm{V}}(s, \theta)
$$

where $\theta$ is the introduced parameter, which is actually a vector. This method can use a smaller set of parameters to fit various actual value functions.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-2.jpg?height=423&width=750&top_left_y=1369&top_left_x=1091)
Fig 1. Model framework for traffic signal control based on DQN method

The key to the DQN algorithm is network freezing and experience reuse pool. In order to avoid the network falling into the local optimum and not converging, two neural networks with the same structure are built in DQN, namely the target network and the online network. The online network receives environmental state variables, calculates the action value according to the $\varepsilon$-greedy strategy, and selects the action with the greatest value. When calculating the error function, the online network determines the estimated value of the action in the current state, and the target network determines the real value of the action in the next state. Using the mean square error function to calculate the error of the two, and according to the error calculation results back propagation update the network weight
parameters. Through the way of network freezing, the online network will cover the target network every certain step, that is, the online network is updated quickly and the target network is updated slowly, which improves the stability of convergence. In addition, DQN inherits the Off-Policy feature from Q-learning, and uses the experience reuse pool and random batch sampling techniques for training to break the correlation between samples and improve learning efficiency. Fig1 shows our DQN algorithm framework.

```
Algorithm1 Traffic signal control based on DQN
Initialize replay memory D to capacity N
Initialize observation steps S and total steps T: \(\mathrm{T}=0\)
Initialize a1ction-value function Q with random weights \(\theta\)
Initialize target action-value function Q with weights:
\(\theta^{-}=\theta\)
For episode = 1 to M do
    Observe the initial state \(s_{0}\) of the intersection
    choose action \(a_{0} \sim \pi_{\theta}\left(\mathrm{s}_{0}\right)\)
    For \(\mathrm{t}=1\) to K do
        Observe \(s_{t}, r_{t}\)
        Store transition \(\left(s_{t-1}, a_{t-1}, r_{t-1}, s_{t}\right)\) in D
        Update T:T=T+1
        If T>S do
            Sample random minibatch of transitions
            \(\left(s_{t-1}, a_{t-1}, r_{t-1}, s_{t}\right)\) from D
            Set \(\mathrm{Q}\left(\mathrm{s}_{t}, \mathrm{a}_{t}\right)=\mathrm{R}_{a, t+1}+\gamma \max \mathrm{Q}\left(\mathrm{s}_{\mathrm{a}, \mathrm{t}+1, \mathrm{a}^{\prime}}, \mathrm{a}^{\prime}, \theta^{-}\right)\)
            Perform a gradient to update the weights \(\theta\)
        End If
        Every C steps copy weights into target network
    End For
End For
```


### 2.3 Experimental scenario

The intersection of Hangtian Middle Road and Shenzhou 3rd Road is a typical intersection in Xi'an, Shaanxi Province. This paper refers to this intersection to establish a virtual simulation platform on the international mainstream traffic simulation software (Simulation of Urban Mobility, SUMO).
After simplification, the intersection simulation environment has four entrances, and each entrance contains three lanes. Vehicles can choose to go straight, turn right or turn left at the intersection. When using signal to control the traffic of the intersection, it is mainly divided into four phases based on the principle of non-conflicting vehicles, as shown in Fig 2. As a central controller, the traffic signal can get information such as the speed and position of vehicles from the intersection, and process it as the input state of the traffic signal agent to obtain the phase change strategy, which can optimize the traffic efficiency of the intersection.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-3.jpg?height=797&width=765&top_left_y=204&top_left_x=1109)
Fig 2. Four phases of an isolated intersection

### 2.4 Realization of traffic signal agent's DQN network structure

The model uses convolutional neural networks to extract the features of the speed matrix and location matrix in the intersection road network. This method can reduce the amount of input data without losing important data features, thereby reducing the computational complexity. The role of deep neural networks is to correlate input states and output actions.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-3.jpg?height=425&width=746&top_left_y=1482&top_left_x=1106)
Fig 3. DQN network structure for traffic signal control

Fig 3 shows the overall structure of the model. The model inputs are: speed and position matrix, current traffic signal states, and the number of vehicles turning left. speed and position matrix are calculated by the convolution layer to extract key features, and input to the deep neural network together with the other two input vectors. Finally, the mapping relationship between input and output is obtained through layer-by-layer calculation. Simply put, each traffic state corresponds to a certain optimal action. In theory, after the model has been trained enough, it will always run in an efficient way.

### 2.5 State, Action and Reward

we define the three elements of a traffic signal agent: state, action, and reward.
State: In order to truly reflect the traffic conditions of the intersection, many parameters should be set as the status, but not too many, otherwise the network structure will be complicated. In this paper, we select the position and speed of the vehicle, the number of vehicles turning left, and the current phase as the input state of the model. The traffic signal agent uses two matrices to represent the vehicle position and speed information at the intersection, as shown in the Fig 4., each lane of the entrance is divided into small areas, and then according to the location of the vehicle Determine whether it is in this area. If it is, the corresponding matrix position value is 1, and if it is not, it is 0 . At the same time, store the speed of the vehicle into the corresponding position of the speed matrix.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-4.jpg?height=389&width=713&top_left_y=879&top_left_x=316)
Fig 4. Position matrix and speed matrix

Action: In our model, the actions' space is defined by which phase to switch to. As shown in Fig 2., the paper sets 4 phases at this intersection and define " 0 " means phase 1, "1" means phase 2, and so on. The actions' space can be expressed as [0, 1, 2, 3]. There is no fixed sequence for the phase switching, and if the phase is to be changed, a full red phase needs to be added before the change to clear the vehicles at the intersection to prevent vehicles from different directions from colliding. In addition, there is an important work to find a suitable phase change interval. Because if it is set too small, the whole control process will become unstable. On the contrary, if it is set too large, it cannot adapt to the dynamic traffic flow well.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-4.jpg?height=361&width=672&top_left_y=1865&top_left_x=316)
Fig 5. The oscillogram of the traffic signal phase

Further, as shown in the Fig 5, a series of changes of traffic signals can be abstracted into waveforms that change over time. From the perspective of traffic signal control, what we need to do is actually to adapt the changed curve of the phase waveform to the changing curve of traffic flow, so that it can be real-time to adapt to traffic flow, which is also the goal pursued by any signal timing optimization method.
Reward: The role of rewards is to provide feedback on the performance of previous behaviors for a reinforcement learning model. Therefore, the correct definition of rewards is very important in order to correctly guide the learning process. This paper aims to reduce waiting times at intersections. The model takes the waiting time at the intersection and the length of the queue as the reward of the system feedback after taking the action. The reward at time t is defined by the following equation:

$$
\text { Reward }=w_{1} \times \sum_{\mathrm{i} \in l} \mathrm{~L}_{\mathrm{i}}+w_{2} \times \sum_{\mathrm{i} \in l} \mathrm{~W}_{\mathrm{i}}
$$

where $\mathrm{L}_{\mathrm{i}}$ is the total number of vehicles in lane i with a speed less than $0.1 \mathrm{~m} / \mathrm{s}, \mathrm{W}_{\mathrm{i}}$ is the waiting time of all vehicles in lane i, and $l$ is the collection of all entrance lanes. $w_{1}$ and $w_{2}$ are their respective weights.

## 3 EXPERIMENTS

We will give the experiment parameters in this section, and analyze the experimental results of the three methods.

### 3.1 Experimental Parameters

Evaluation Metrics: The goal of our model learning is to maximize the defined rewards. In this paper, we will evaluate the performance of our model by the average waiting time and queue length of vehicles at intersections.

Traffic and Model Parameters: In this paper, the simulated intersection area is $300 \mathrm{~m} \times 300 \mathrm{~m}$, the length of the vehicle is 5m, and the minimum interval between vehicles is 2m, so we choose 7m as the length of the discretized grid, and the size of the position and velocity matrix is $19 \times 12$. Each entrance has a certain vehicle reach rate, which can be adjusted according to the actual situation. The parameters of the model are shown in Table 1.

Table1. Model Parameters
| Model Parameters | Value |
| :--- | :--- |
| Action time interval $\Delta \mathrm{t}$ | 5 seconds |
| Memory length | 5000 |
| Sample size | 64 |
| Model update interval | 100 steps |
| $\gamma$ for future reward | 0.95 |
| initial $\mathcal{E}$ for exploration | 1 |
| the attenuation factor of $\mathcal{E}$ | 0.995 |
| $w_{1}$ | -0.5 |
| $w_{2}$ | -0.5 |


Comparison Study: In this paper, we select two traditional traffic signal control methods and compare them to illustrate the effectiveness of Deep Q-Learning Network (DQN) Algorithm in the field of traffic signal control. Fixed-time control method: We use the Webster method to
calculate the optimal period and the duration of each phase to generate the timing scheme which cannot be changed during runtime. Actuated Signal Control method: Install a sensor at a certain length away from the stop line at the intersection. Its working principle is that when the sensor detects continuous traffic in the current phase, it will extend the time of the current phase accordingly.

### 3.2 Experimental Results

Training Results: the training process of the entire model is looking for the best action that can be taken in the current state, to obtain the greatest reward. With the training of the model, the average reward (note that the reward is negative since the queue length and waiting time are positive while our aim is to reduce them) becomes larger and larger, tending to an upper limit, that is, the model gradually converges in the end. The trained signal control agent is used to control the intersection, which greatly reduces the number of vehicles waiting in line at the intersection and the average waiting time.
Fig6.7.8 shows the changes of some parameters (average reward, queue length, waiting time) of our model during the training process as the number of training increases. We can also see that the model converges quickly and is relatively stable in this scenario. After analysis, there are the following reasons for this situation: (1) The scene is relatively simple (2) We only trained the model under specific traffic flow conditions.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-5.jpg?height=460&width=621&top_left_y=1319&top_left_x=342)
Fig 6. Average reward of DQN among training episodes.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-5.jpg?height=462&width=629&top_left_y=1951&top_left_x=342)
Fig 7. Queue length of DQN among training episodes.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-5.jpg?height=455&width=604&top_left_y=215&top_left_x=1182)
Fig 8. Average waiting time of DQN among training episodes.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-5.jpg?height=466&width=619&top_left_y=838&top_left_x=1164)
Fig 9. Queue length of DQN among training steps under different traffic signal control methods.

![](https://cdn.mathpix.com/cropped/bed067b1-405e-4e6b-87fe-e9c2a4a57941-5.jpg?height=475&width=606&top_left_y=1493&top_left_x=1182)
Fig 10. The statistical form of queue length corresponding to three traffic signal control methods.

Table2. Average waiting time for different models.
| Model name | Av.value (seconds) |
| :--- | :--- |
| Fixed-time Control | 24.125 |
| Actuated Signal Control | 21.026 |
| DQN | 17.679 |


Comparing results: we use the trained model and two traditional traffic signal control methods (Fixed-time control method, actuated signal control method) to test their performance in the same traffic scene. The results are shown in the Fig 9.10. The traffic signal under the control of the model designed in this paper make the queue length at the intersection smaller than the other two methods. Table 2 shows the average waiting time of vehicles corresponding to the three methods. Compared with the fixed timing method, DQN shortens the average waiting time by 26.7\%. In general, under the condition that the east-west direction is used as the main road (the traffic flow will be larger than the north-south direction and the ratio of incoming traffic flow is about 4:1.5.), the model of reinforcement learning training to control traffic signals can optimize the traffic at intersections more efficient than two traditional traffic signal control methods.

## 4 CONCLUSION AND DISCUSSION

In this paper, we build a virtual simulation platform based on actual intersections and adopt three methods to control the traffic signal. The traffic signal control method based on Deep Q-Learning Network (DQN) Algorithm takes the position and speed matrix of the vehicles at the intersection, the current phase state, and the number of left-turning vehicles as inputs. After the model is trained on enough samples, the optimal strategy will eventually be outputted according to the current state. Experimental results show that using reinforcement learning to control traffic signals could reduce the average waiting time of vehicles by 26.7\%, and decrease the queue length of vehicles at intersections. The experimental environment would be more realistic if more road features could be introduced, and may better contribute to the traffic signal control on actual road networks. In our future research, regarding the Intelligent Traffic Signal Control (ITSC) as the trend of urban traffic management, we would like to use more real data in the experiment verification to provide a stable fundamental for the implementation of the method. Further, in fact, reinforcement learning algorithms can also solve many problems in the field of transportation, such as optimizing traffic emergency strategies [19-22]. In the future, I also hope to have more research in the traffic field.

## REFERENCES

[1] C. H. Chou, J. C. Teng, A fuzzy logic controller for traffic junction signals, Information Sciences, Vol.143, No.1-4, 73-97, 2002.
[2] Y.J.Dai, D.B.Zhao, A traffic signal control algorithm for isolated intersections based on adaptive dynamic programming, 2010 International Conference on Networking, Sensing and Control (ICNSC), 255-260, 2010.
[3] E. T. Samah, A. Baher, A. Hossam, Design of Reinforcement Learning Parameters for Seamless Application of Adaptive Traffic Signal Control, Journal of Intelligent Transportation Systems: Technology, Planning, and Operations, Vol.18, No.3, 227-245, 2014.
[4] L. Li, Y. S. Lv, F. Y. Wang, Traffic signal timing via deep reinforcement learning, IEEE/CAA Journal of Automatica Sinica, Vol.3, No.3, 247-254, 2016.
[5] H. Wei, G. Zheng, H. Yao, Z. Li, Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedingsof the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2496-2505, 2018.
[6] X. Liang, X. Du, G. Wang, Z. Han, A deep reinforcement learning network for traffic light cycle control. IEEE Transactions on Vehicular Technology, Vol.68, No.2, 1243-1253, 2019.
[7] T. Cui, X. Liu and L. Zhang, Distributed Optimization of Regional Traffic Signals via Deep Reinforcement Learning,2021 40th Chinese Control Conference (CCC), 6130-6135, 2021.
[8] H. Joo, Y. Lim, Intelligent Traffic Signal Control System using Deep Q-network, 2021 IEEE 3rd Eurasia Conference on IOT, Communication and Engineering (ECICE), 285-287, 2021.
[9] Wang, M., Wu, L., Li, J., \& He, L. Traffic signal control with reinforcement learning based on region-aware cooperative strategy. IEEE Transactions on Intelligent Transportation Systems, 2021.
[10] J. Lee, J. Chung and K. Sohn, Reinforcement Learning for Joint Control of Traffic Signals in a Transportation Network, in IEEE Transactions on Vehicular Technology, vol. 69, no. 2, pp. 1375-1387, Feb. 2020.
[11] C. H. Wan, M. C. Hwang, Value-based deep reinforcement learning for adaptive isolated intersection signal control. IET Intelligent Transport Systems, Vol.12, No.3, 1005-1010, 2018.
[12] M. A. S. Soheil, A. Baher, Deep learning vs. discrete reinforcement learning for adaptive traffic signal control. 2018 21st International Conference on Intelligent Transportation Systems (ITSC). IEEE, 2018.
[13] I. Jang, K. Donghun, L. Donghun, Y. Song, An agent-based simulation modeling with deep reinforcement learning for smart traffic signal control. 2018 International Conference on Information and Communication Technology Convergence (ICTC). IEEE, 2018.
[14] C. C. Chen, W. Hua, X. Nan, G. J. Zhen et al, Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. Proceedings of the AAAI Conference on Artificial Intelligence. Vol. 34. No. 04. 2020.
[15] H. W. Ge, Y. Song, C. G. Wu, J. K. Ren, G. Z. Tan, Cooperative deep Q-learning with Q-value transfer for multi-intersection signal control. IEEE Access, Vol.7: 40797-40809, 2019.
[16] I. V. Kondratov, DQN-BASED TRAFFIC SIGNAL CONTROL SYSTEMS. Chronos, Vol.6, No.7: 16-18, 2021.
[17] F. Rasheed, K. L. A. Yau, Y. C. Low, Deep reinforcement learning for traffic signal control under disturbances: A case study on Sunway city, Malaysia. Future Generation Computer Systems, Vol.109: 431-445, 2020.
[18] Z. Ge, Reinforcement Learning-based Signal Control Strategies to Improve Travel Efficiency at Urban Intersection, 2020 International Conference on Urban Engineering and Management Science (ICUEMS), pp. 347-351, 2020.
[19] J. W. Yang, P. Wang, Automatic generation of optimal road trajectory for the rescue vehicle in case of emergency on mountain freeway using reinforcement learning approach. IET Intelligent Transport Systems, 15(9), 1142-1152, 2021.
[20] P. Wang, J. Yang, Y. Jin, Research on allocation and dispatching strategies of rescue vehicles in emergency situation on the freeway. In 2020 16th International Conference on Control, Automation, Robotics and Vision (ICARCV) (pp. 130-135). IEEE.
[21] L. H. Yan, P. Wang, Y. Hu, Refined Path Planning for Emergency Rescue Vehicles on Congested Urban Arterial Roads via Reinforcement Learning Approach. Journal of Advanced Transportation, 2021.
[22] P. Wang, L. Yan, An Initial Study to Use Deep Reinforcement Algorithm to Improve Efficiency of Emergency Response, 15th IEEE Conference on Industrial Electronics and Applications, 2020.

[^0]:    This work was supported in part by the National Key Research and Development Program of China (2020YFB1600400), Key and Research and Development Program of Shaanxi Province (No.2020GY020), Thanks to my research team.

