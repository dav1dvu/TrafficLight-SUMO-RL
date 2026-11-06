# Road Intersection Model Based Reward Function Design in Deep Q-Learning Network for Traffic Light Control 

Tanghong Wu<br>School of Computer and Information Science<br>Southwest University<br>Chongqing, China<br>e-mail: wutanghong_5@163.com

Fanchen Kong<br>School of Computer and Information Science<br>Southwest University<br>Chongqing, China<br>e-mail: Kong_fanchen@outlook.com

Peng Peng<br>Chongqing Dexin Robot Testing Center Co., Ltd<br>Chongqing, China<br>e-mail: 272508585@qq.com

Zichuan Fan*<br>School of Computer and Information Science<br>Southwest University<br>Chongqing, China<br>*e-mail: fanzc@swu.edu.cn


#### Abstract

Reinforcement learning based control is an effective approach to traffic light control. In terms of the Deep Q-learning Network (DQN) based traffic light control method, the reward function should be carefully designed, as it affects the performance of the control method and it also brings the challenge in standardized design. Thus, the control method would fail to perform well if the reward function was established improperly. If the reward function was too complicated, it would be time-consuming for the algorithm. To solve this problem, we proposed an intersection-model based reward function in the DQN algorithm. We investigated the different types of urban road intersection structures and analyzed their features. Then we used those features to formulate the reward function. Our model was evaluated via the simulation dataset under different road situations and got less emergency stop with 14\%~32\% improvement while the number of passing vehicles was also a bit more than the baseline. There were also 22\% and 7\% speedup in the training process under the tow training process.


Keywords-traffic signal control; reward function; reinforcement learning

## I. Introduction

Traffic congestion has become serious in most countries [1, 2]. To address this problem, an alternative approach is to improve the efficiency of traffic light control. It has a strong connection to traffic congestion by affecting the trip distribution and route choice [3, 4].

Traffic light control at intersections is one of the main control methods in urban road networks [1]. Many early works proposed the open-loop control, the lights obeyed a pre-defined and fixed-time program [5]. The disadvantages of those methods were that the fixed-time control strategies failed to match different traffic situations. Then the dynamic control methods were developed. Early studies proposed different adaptive control methods that have been widely used, including SCOOT, SCATS, OPAC, and PRODY, etc. [6]. Among those intelligent algorithms, the discrete Q-learning method was one of the most popular methods [7]. This kind of reinforcement learning based method in traffic light control was first introduced in 1997 in [8]. The most widely studied method is the Q-learning algorithm in traffic light control. Balaji, P. G. et al. (2010) and Prabuchandran, K. J.(2015) modified agent in Q-learning to further optimize control strategy [9, 10]. Nevertheless, this method worked with the limitation that the state space needs to be finite because it uses Q-table to record and update the state-action value. However, in the real world, the scale of state space is huge. The states need to describe the exact situation, for instance, the number of cars and their speed, etc. [2]. Thus Q-learning method cannot deal with continuous control. After that, the deep Q-learning Network (DQN) was proposed. It broke through this limitation by using continuous state representations. Li et al. (2016) applied it to find signal timing policies [11]. [2] used it to solve the cooperation control in multiply traffic lights. Recent studies also made progress in control efficiency [12, 13].

One of the challenges in the DQN based methods is that the definition of reward function is not clear-cut [2]. The control method would fail to perform well if the reward function was established improperly or have a long-running time when the reward function was too complex. The reward is a guide that allows the agent to know whether it is getting the optimal policy [14].

To solve these problems, an intersection model-based reward function in traffic control was presented in this paper. Before investigating the formulations of the reward function, we found the most important characteristics based on the general road model, and then it was applied to define the reward function in DQN. Finally, we used the simulation dataset to evaluate our proposed method. Three configurations were set to represent three typical road situations.

The paper was organized as follows. Firstly, we introduced the intersection structure. Based on different intersection model mention in [15], we then construct a reward function which suitable for this general model, specifically, we took important factors which were easily
obtained from the model based on the real-world situation. Then we used those factors to design the reward function in the DQN algorithm to help it deal with the three typical traffic situations. At last, the modified algorithm was tested with the simulation dataset to illustrate its efficiency.

## II. Intersection Model Based Reward Function in the DQN Algorithm

In this section, we introduce the intersection model based reward function. Firstly, the road model with traffic lights was analyzed. Then the reward function was formularies with picked characteristics.

## A. Type of Road Structure and Intersection

Before we get the most important characteristics of the traffic control problem, the environment in traffic control problems needs to be analyzed, i.e. the road model with traffic lights and the vehicles on them.

We can use a model as an element to represent different kinds of road structure as many cities contain road structure that follows a set, repetitive, and sometimes even recursive pattern [16]. As the cities can be divided into many blocks, we take these communities as the essential model, thus the structure of roads in and around communities can also be modeled as the representative of the cities' road system, as shown in Figure 1. Moore and Thorsnes (1994) recommended that measuring the interactions between communities and traffic land-use can improve traffic efficiency [17].

![](https://cdn.mathpix.com/cropped/3c61c7b0-e10e-4de5-b878-e7eafb427917-2.jpg?height=281&width=466&top_left_y=1430&top_left_x=384)
Figure 1. Different types of the road structure and their intersection in communities

## B. Characteristics of Intersection

Here we proposed a model to express all the road types and their intersections. Then we will use it to design the detail of the environment and reward function in reinforcement learning. Normally, numbers of roads meet and form a junction, it can be defined as a traffic node $N$ and corresponding road segments $l$. The main differences among these types are the number of road segments $l$ that the node $N$ connects to and the direction that allows cars to drive. Based on these differences, our model combined the basic intersections and the direction of cars' flow. Figure 2 illustrated that by limiting the direction and vehicles' number, we can express the different types of traffic situations and structures on a common four-way intersection. Based on these analyses and inspired by the previous studies [2, 9-13], specifically, the following paraments were defined: the number of vehicles waiting in lanes $n_{v}$; the flickering times of the lights $\boldsymbol{n}_{f}$; emergency stops around the intersection $e_{s}$, and the number of vehicles passing through the intersection when the lights are green $\boldsymbol{n}_{p}$. The aim is to train the lights to let more cars pass the intersection safely under different traffic situations and road structures. Besides, the data of those factors can be easily gotten from the sensor in the intersection.

![](https://cdn.mathpix.com/cropped/3c61c7b0-e10e-4de5-b878-e7eafb427917-2.jpg?height=260&width=612&top_left_y=594&top_left_x=1167)
Figure 2. Road intersection model

To simplify the problem, we used the two-phase period to model the actions' set of the traffic lights on the intersection [13]. The notations were shown in Table 1.

Table I. Notation
| Notation | Meaning |
| :--- | :--- |
| $l$ | The number of road segments |
| $N$ | Junction |
| $T_{p}$ | Minimum time of each phase |
| $l_{g}$ | Vehicles' average length |
| $V_{s}$ | Standard speed |
| $\boldsymbol{n}_{v}$ | The number of vehicles waiting in the lanes |
| $\boldsymbol{n}_{p}$ | The number of vehicles passing through the intersection when the lights are green |
| $\boldsymbol{n}_{\boldsymbol{f}}$ | The flickering times of the lights |


## III. Road Intersection Model Based DQN Method

## A. Background

Reinforcement learning is a class of methods that is effective in solving learning problems of scientific or economic interest [18]. In reinforcement learning approaches, the plant in the control system field is defined as an agent with the corresponding state $s$ in state space $S$ and action $a$ in its' action space $A$. Whenever the agent takes an action, it will go to a state and receive a numerical reward $R_{s}=\mathrm{E}\left[R_{\mathrm{t}+1} \mid S_{t}=s\right]$. Normally it is a function to every action under the particular state [19]. The goal is to maximize the reward with the process of trial-and-error. One way to achieve the maximum reward is by using the value of the state-action pair, i.e. Q-value. By iterating the Bellman function, we update the Q-value in a table. Thus, we can find the optimal solution to control problems.

$$
Q(s, a)=Q(s, a)+\alpha\left[\mathrm{R}+\gamma \max Q\left(s^{\prime}, a^{\prime}\right)-Q(s, a)\right]
$$

But it can only work when the state space is discrete. So the parameter function was proposed to approximate the Q table [20]:

$$
\hat{Q}(s, a, w) \approx Q_{\pi}(s, a)
$$

which lead to the DQN method. By parameterizing the stateaction function to maintain a join estimation for all Q-values, which means the DQN algorithm can deal with large and continuous state space. It also uses images as state representation [21] by adding some layers of convolution neural network (CNN). In the traffic lights control problem, the general framework of applying the DQN algorithm was shown in Figure 3. The agent represents the traffic lights in an intersection. The environment was the composition of light phases and traffic conditions [13].

![](https://cdn.mathpix.com/cropped/3c61c7b0-e10e-4de5-b878-e7eafb427917-3.jpg?height=359&width=418&top_left_y=768&top_left_x=384)
Figure 3. The general framework

However, the detail of the model could be modeled differently. For example, in [2] and [13] the design of the reward function had a difference, as they contained different terms of factors with weights. Each of them made progress in different aspects. The comparison of previous was shown in Table 2. We would discuss these in the next section.

## B. Reward Specification

The reward function directly reflects the goals of the control task, as the agent in the reinforcement learning algorithm is guided by the numerical reward [22]. In most of the cases, the reward function doesn't need to be designed specially, however, in traffic control problem, things will be different. Defining a reward function for the traffic light control problem is not clear-cut [2].

The reason is there are more goals that have to consider. Differ from the task of a single goal, the traffic light control can be treated as a multi-goals problem, for instance, we want the car flow during the period of green light can be maximum and less car waiting in lanes, meanwhile, the lights can't change too fast or vehicles will never be halted [2], etc.

Table II. Previous Studies using Reinforcement Learning based Methods in Traffic Light Control
| Study | State | Action | Reward | Note |
| :--- | :--- | :--- | :--- | :--- |
| KJ Prabuchandran et al. (2015) | Waiting length in each lane, time of light phases | Multiple phases | Queue length, time of light phases | Q learning |
| Li et al. (2016) | Queue length | 2 phases | Difference between flows in two directions | Stacked auto-encoders |
| Van der Pol and Oliehoek (2016) | Position | 2 phases | Teleport, wait time, stop, switch, and delay | Double Q network with Prioritized experience replay |
| Liang et al. (2018) | Position Speed | 4 phases | Change of the cumulative waiting time | Double Dueling Deep Q-Network |
| Wei et al. (2018) | Queue length Waiting time Map feature | 2 phases | Waiting time, stop and queue length | DQN with phase selection and memory palace |


Further, some terms in reward function can even lead to wrong policy. For example, on the traditional DQN based control algorithm, the travel time is always used. However, it is impractical to calculate the average travel time of vehicles' until they pass the intersection. This will lead to serious delay rewards [2].

Besides, different situations also influence the reward function. If the intersection faces traffic jams or other kinds of situations that have unequal cars flow in each lane, it is unrealistic to train the agent, i.e. traffic lights, and make the cars speed up. So many terms have to be considered when defined the reward function, as the delay time on each lane, the length of the lane, the speed of cars et al [13]. However, if the reward function is simple, the agent may not perform well [12]. On the other hand, if the reward function is complex, it would involve complex assumptions and slow down the speed of the algorithm [2, 13].

It is worth noted that some factors of reward function in previous studies were ideally constructed. For instance, some reward functions require detailed information including each vehicles' speed, position in lanes, etc., which is beyond the detection capability of traditional sensors and hard to realize in the real world case and would bring much noise into the data.

So we define the reward function using the characteristics in Section 2.2, which can be easily obtained: 1) the number of vehicles $n_{v}$ waiting in each lane $l ; 2$ ) the flickering times of the lights $\boldsymbol{n}_{f} ; 3$ ) emergency stops around the intersection, to make it convenient, we use the total time $t_{e}$ of a vehicle $j$ stop in the intersection to represent it, and 4) the number of vehicles passing through the intersection when the lights are green $\boldsymbol{n}_{p}$. We now can formularize the reward function during every step during training:

$$
R=\omega_{1} \cdot \sum_{i \in l} n v_{i}+\omega_{2} \cdot n_{f}+\omega_{3} \cdot \sum_{j \in J} t e_{j}+\omega_{4} \cdot n_{p}
$$

Those selected parameters were based on the road structure model showing in the previous section. To simply we consider linear formula in this paper [11~13].

## Model

Based on the previous analysis, the environment and the agent in the DQN algorithm were formularized as follows.

- Environment: The intersection model in Section 2.2, which can easily extend to different road structures:
$$
\left\{\begin{array}{l}
N=1 \\
l=4
\end{array}\right.
$$
- States: The number of vehicles around the intersection and current phase make up the state. The number of cars directly given by snapshots will then

transform into a binary matrix. The lanes are divided into many grids with the same size. The size depends on the vehicles' length $l_{\mathrm{g}}$, standard speed $v_{s}=\frac{l_{\mathrm{g}}}{t_{s}}$, and cameras' sampling time $t_{s}$ [12]. The difference is the speed was considered to make fewer mistakes in mapping the position to the matrix. The relationship between speed and amount is considered, for instance, if a car drive in quite a low speed $\mathcal{v}<\mathcal{v}_{s}$, the possibility that it happens to appear in the middle of two girds will also increase. Then we directly count both grids as one (Figure 4). By using this technique, we can much less mistake between the low-speed conditions with traffic jams.

![](https://cdn.mathpix.com/cropped/3c61c7b0-e10e-4de5-b878-e7eafb427917-4.jpg?height=247&width=265&top_left_y=923&top_left_x=484)
Figure 4. Distinguish between two condition
- Agent: The traffic lights on the intersection. All of the lights form an agent together.
- Actions: During each episode, the agent chooses an arbitrary phase between the existed two phases. Similarly, we use the following formula [13]:

$$
a= \begin{cases}0 & \text { (north-south green, east-west red) } \\ 1 & \text { (north-south red, east-west green) }\end{cases}
$$

## IV. Experiment

In this section, we take a few types of situations as examples. The types are an intersection with 1) normal car flow, which the four-way intersection, 2) one of the lanes has much fewer cars, which can approximate to the three-way intersection and 3) one of the lanes has a traffic jam. The experiments are running on Python with the support of the traffic platform SUMO [23]. The policy of the traffic lights can also be trained and applied in it. The results were compared to the baseline, which is the IntelliLight model proposed by Wei et al. (2018). The weight of each index and other parameters in the reward function shown in Table 3 were inspired by Wei et al., which were adjusted and given as follows:

Table III. Setting of Parameters
| $\omega_{1}$ | -1 |
| :--- | :--- |
| $\omega_{2}$ | -5 |
| $\omega_{3}$ | -5 |
| $\omega_{4}$ | 5 |
| $T_{p}$ (second) | 10 |


| Total number of cars | 1920 |
| :--- | :--- |
| Simulation time(s) | 7200 |
| Episodes | 50 steps of changing state |

A synthetic dataset was used in this experiment by setting the car flow. The configurations in the experiment were shown in Table 4 based on the setting on Wei et al. (2018) [13] to test different traffic flow under different road structures and traffic conditions. Please note that the total number of vehicles is fixed but the distribution on each lane is different to represent different situations, which can easily extend to a different situation. The generation of the car flow arriving rate obeyed the Poisson distribution.

The results were compared with the baseline method. It considered many factors and formularized into reward function, which some of the factors are assumed ideally as illustrated in Section 3.2. We treated it as an ideal model as it achieved superior performance over the state-of-art method and compared it with our method, which is shown in Section 3.

The results were shown in Table 5. We not only listed the average value of rewards and their variance during the training process but also showed the other values of factors, in terms of rewards, it got a 15\% higher average reward than the baseline and 21\% improvement in variance when facing the traffic jam, while others are the same, shown as Table 5 (a). However, we cannot only evaluate the model based on the rewards and variance simply, as the performance corresponding to each parameter also has important physical meaning. So we mainly focused on Table 5 (b). Under the first conditions, the result was almost the same. Meanwhile, focused on the configure 2 and 3, which are three-way road and traffic jam, our model had less emergency stop with 14\%~32\% improvement while the number of passing vehicles was also a bit more than the baseline. There were also 22\% and 7\% speedup in the training process under the configuration of 2 and 3, which are more complex situations. It shows that the model makes the traffic more safety instead of only concerning the passing number of vehicles.

## V. Conclusions

This paper has proposed an intersection model based reward function in the traffic control problem. We investigated the element of the urban road structures and took the major characteristics to formularies the reward function in the DQN algorithm. At last, the modified algorithm was tested with the synthetic dataset.

There are also some limitations of our model that should be acknowledged. The model still bases on the two phases model and synthetic dataset, which is relatively simple compared with the real-world case. Also, the relationship between the parameters is mainly linearly combination and the efficiency of the algorithm hasn't been studied, which can be investigated in our future work.

Table IV. Configurations of Experiment
| Config | Direction | Arrival rate (cars/s) | Start time (s) | End time (s) |
| :--- | :--- | :--- | :--- | :--- |


| 1 | West ↔ east | 0.06 | 0 | 7200 |
| :--- | :--- | :--- | :--- | :--- |
|  | East ↔ west | 0.06 | 0 | 7200 |
| 2 | West → east | 0 | 0 | 7200 |
|  | East → west | 0.08 | 0 | 7200 |
|  | North ↔ south | 0.08 | 0 | 7200 |
| 3 | West → east | 0.2 | 0 | 7200 |
|  | East → west | 0.01 | 0 | 7200 |
|  | North ↔ south | 0.01 | 0 | 7200 |

Table V. Comparison of Performance

| (a) |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Average value of rewards \& variance |  | Normal car flow |  | Approximate three-way road | Traffic jam in one lane |  |
| Baseline |  | $-3.25 \pm 0.2 \& 5.73 \pm 0.1$ |  | $-2.89 \pm 0.2 \& 5.56 \pm 0.4$ | $-3.88 \pm 2.1 \& 7.29 \pm 0.3$ |  |
|  | Ours | -3.16±0.1\&5.72±0.1 |  | $-2.97 \pm 0.1 \& 5.55 \pm 0.1$ | $-3.09 \pm 0.2 \& 5.72 \pm 0.2$ |  |
| (b) |  |  |  |  |  |  |
| Config | Model |  |  | Waiting vehicles±std |  |  | Flickering times ±std | Emergency stop ±std | Passing vehicles ±std | Average running times (s) |
| 1 | Baseline | $6.73 \pm 2.39$ | 0.11±0.30 | $3.50 \times 10^{-4} \pm 1.28 \times 10^{-4}$ | 10.50±2.01 | 261 |
|  | Ours | $7.98 \pm 2.10$ | 0.11±0.63 | $4.13 \times 10^{-4} \pm 1.32 \times 10^{-4}$ | $9.25 \pm 3.45$ | 279.86 |
| 2 | Baseline | $3.65 \pm 3.01$ | $0.12 \pm 0.33$ | $2.36 \times 10^{-4} \pm 1.44 \times 10^{-4}$ | 8.27±2.88 | 325.56 |
|  | Ours | $3.26 \pm 2.07$ | 0.11±1.2 | $2.02 \times 10^{-4} \pm 2.17 \times 10^{-4}$ | 8.67±1.19 | 252.23 |
| 3 | Baseline | $9.79 \pm 2.86$ | 0.08±0.22 | $1.16 \times 10^{-4} \pm 1.04 \times 10^{-4}$ | 8.41±2.74 | 328.39 |
|  | Ours | $9.56 \pm 3.10$ | 0.07±0.80 | $0.78 \times 10^{-4} \pm 1.99 \times 10^{-4}$ | $8.78 \pm 3.63$ | 304.10 |

References
[1] M. Papageorgiou, C. Diakaki, V. Dinopoulou, and A. Kotsialos, "Review of road traffic control strategies," Proceedings of the IEEE, vol. 91, pp. 2043-2067, Dec 2003.
[2] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," Proceedings of Learning, Inference and Control of Multi-Agent Systems (at NIPS 2016), 2016.
[3] R. E. Allsop, "Some possibilities for using traffic control to influence trip distribution and route choice," In Transportation and traffic theory, proceedings, vol. 6, 1974.
[4] R. Liu and M. Smith, "Route choice and traffic signal control: A study of the stability and instability of a new dynamical model of route choice and traffic signal control," Transportation Research Part B: Methodological, vol. 77, pp. 123-145, 2015.
[5] F. V. Webster, "Traffic signal settings," Technical report, 1958.
[6] D. B. Zhao, D. R. Liu, J. Q. Yi, "An overview on the adaptive dynamic programming based urban city traffic signal optimal control," 2009.
[7] M. Wiering, J. Vreeken, J. Van Veenen, and A. Koopman, "Simulation and optimization of traffic in a city," In IEEE Intelligent Vehicles Symposium, pp. 453-458, IEEE, 2004.
[8] T. L. Thorpe, "Vehicle traffic light control using sarsa," Available: citeseer. ist. psu. edu/thorpe97vehicle. Html, Citeseer, 1997, Online.
[9] P. G. Balaji, X. German, and D. Srinivasan, "Urban traffic signal control using reinforcement learning agents," IET Intelligent Transport Systems, vol. 4, pp. 177-188, 2010.
[10] K. J. Prabuchandran, H. K. AN, and S. Bhatnagar, "Decentralized learning for traffic signal control," In 2015 7th International Conference on Communication Systems and Networks (COMSNETS), pp. 1-6. IEEE, 2015.
[11] L. Li, Y. Lv, and F. Y. Wang, "Traffic signal timing via deep reinforcement learning," IEEE/CAA Journal of Automatica Sinica, vol. 3, pp. 247-254, 2016.
[12] X. Liang, X. Du, G. Wang, and Z. Han, "Deep reinforcement learning for traffic light control in vehicular networks," arXiv preprint arXiv:1803.11115, 2018.
[13] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pp. 2496-2505. ACM, 2018.
[14] C. H. Wan and M. C. Hwang, "Value-based deep reinforcement learning for adaptive isolated intersection signal control," IET Intelligent Transport Systems, vol. 12 pp. 1005-1010, 2018.
[15] T. Wu, F. Kong and Z. Fan, "Road Model Design Based on Reward Function in Traffic Light Control," 2019 5th International Conference on Control, Automation and Robotics (ICCAR), Beijing, China, 2019, pp. 407-412.
[16] D. Haverkamp, "Extracting straight road structure in urban environments using ikonos satellite imagery," Optical Engineering, vol. 41, pp. 2107-2111, 2002.
[17] T. Moore and P. Thorsnes, "The transportation/land use connection," Technical report, 1994.
[18] R. S. Sutton and A. G. Barto. Reinforcement learning: An introduction, MIT press, 2018.
[19] M. Grzes and D. Kudenko, "Plan-based reward shaping for reinforcement learning," In 2008 4th International IEEE Conference Intelligent Systems, vol. 2, pp. 10-22. IEEE, 2008.
[20] T. P. Lillicrap, J. J. Hunt, A. Pritzel, N. Heess, T. Erez, and Y. Tassa, et al. "Continuous control with deep reinforcement learning," Computer ence, vol. 8, A187, 2015.
[21] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, et al. "Human-level control through deep reinforcement learning," Nature, vol. 518, 529, 2015.
[22] A. D.Laud, "Theory and application of reward shaping in reinforcement learning," Technical report, 2004.
[23] D. Krajzewicz, J. Erdmann, M. Behrisch, and L. Bieker, "Recent development and applications of SUMO - Simulation of Urban Mobility," International Journal On Advances in Systems and Measurements, vol. 5, pp. 128-138, December, 2012

