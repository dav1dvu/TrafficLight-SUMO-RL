# Enhancing Robustness of Deep Reinforcement Learning Based Adaptive Traffic Signal Controllers in Mixed Traffic Environments Through Data Fusion and Multi-Discrete Actions 

Tianjia Yang ${ }^{\text {® }}$ and Wei Fan ${ }^{\text {® }}$


#### Abstract

With the rapid development of artificial intelligence (AI) and connected vehicle (CV) technology, researchers are actively exploring the utilization of deep reinforcement learning (DRL) algorithms combined with real-time traffic information from CVs to optimize traffic signal control. These controllers have showcased better performance than traditional controllers. However, a major drawback is their heavy reliance on pure CV environments, which has not been adequately addressed. This study proposes a novel traffic signal controller based on proximal policy optimization (PPO), integrating a multi-discrete action space and a combined state space, to enhance robustness in mixed traffic environments where CVs and non-connected vehicles coexist. Evaluations through simulation experiments on a real-world-based intersection testbed demonstrate superior performance in terms of both effectiveness and robustness compared to some popular controllers, including the deep Q-network (DQN) based controller, pretimed controller, and actuated controller. The results indicate that the proposed controller significantly reduces the average delay. Furthermore, its performance remains reliable even in environments with a CV market penetration rate as low as 20\%. The findings highlight that the utilization of PPO with multi-discrete actions and combined state space effectively addresses the challenges posed by mixed traffic environments, making it a promising solution for real-world traffic signal control.


Index Terms- Connected vehicle, deep reinforcement learning, mixed traffic environment, proximal policy optimization, traffic signal control.

## I. Introduction

CONGESTION is a critical issue in transportation systems, and there are typically two ways to alleviate it: constructing new infrastructure and improving the performance of existing infrastructure. However, constructing new infrastructure is often impractical due to financial and space constraints. Therefore, the more viable option is the latter. Among many

[^0]research topics that can help improve the performance of existing infrastructure, optimization of traffic signal control (TSC) is an important research direction. The evolution of TSC strategies from pretimed control to actuated control, and further advancing towards adaptive control. Compared to pretimed and actuated control strategies, adaptive control strategies have demonstrated superiority in traffic efficiency and thus become the focal point in the TSC research field. In general, the successful implementation of an adaptive signal control system relies on the availability of traffic detection systems capable of providing accurate and comprehensive real-time traffic information, and optimization algorithms that can effectively adjust the signal phase and timing (SPaT). Recent technological advancements within the framework of Smart Cities [1], such as connected vehicle (CV) technology and reinforcement learning (RL) algorithms, have shown great potential in facilitating these two crucial components of adaptive signal control systems.

CV technology refers to equipping vehicles, roadside infrastructure, and other travelers with wireless communication technology, such as Dedicated Short Range Communication (DSRC) and cellular technology [2]. This creates a vehicular network where all traffic participants within their vicinity can exchange traffic information in a timely manner [3]. The development of CV technology enables travelers and infrastructure devices to perceive one another beyond line-of-sight, significantly enhancing the safety, efficiency, and convenience of transportation systems. There are various applications, including vehicle-to-vehicle (V2V), vehicle-to-infrastructure (V2I), and vehicle-to-everything (V2X). Specifically, the adoption of V2I allows traffic signal controllers to obtain accurate vehicle trajectories in real-time, which can be leveraged to enhance the performance of adaptive signal control systems. RL, on the other hand, is one of the basic machine learning paradigms that aims to optimize rewards through trial-and-error search [4]. Its effectiveness in the field of TSC has gathered attention since the mid-1990s [5], [6]. With the availability of more kinds of traffic information due to technological advancements like CV technology, more complex and higher-fidelity state spaces can be modeled and leveraged. This led to the introduction of deep reinforcement learning (DRL), which integrates deep learning approaches for representing high-dimensional state and action
spaces, into the TSC research. It is worth noting that a pure CV traffic environment may never be realized due to privacy concerns. A realistic scenario is a mixed traffic environment where both CVs and non-connected vehicles (NCVs) travel on the road. Critical limitation exists in leveraging data that can be gathered from CVs to program and optimize DRL-based signal controllers in mixed traffic environments. These controllers can only sense the presence of CVs and make decisions based on the traffic state provided by them. Consequently, their performance heavily depends on the market penetration rate (MPR) of CVs. However, most existing studies either assume an environment with a 100\% MPR of CVs, where all vehicle information is readily available, or solely investigate the impact of different MPRs on the performance of their proposed signal controllers. In the field of TSC utilizing RL combined with CV information, there is a lack of research dedicated to enhancing the robustness of signal controllers in mixed traffic environments.

In this study, we present a novel traffic signal controller based on deep reinforcement learning approaches. Our work introduces several key contributions. Firstly, a novel action space, namely the multi-discrete action space, is proposed to improve the effectiveness of the DRL-based controller. Secondly, traffic data from multiple sources, including camera data and CV data, are integrated into the state space to augment the robustness of the controller in mixed traffic environments. Lastly, comprehensive experiments based on a real-world intersection testbed are conducted to validate the effectiveness and robustness of our controller.

The remainder of the paper is organized as follows: Section II provides a thorough literature review of related work. In section III, the methodology employed in the study is detailed. The configuration of the studied intersection and the experimental settings are described in Section IV. Results are carefully analyzed and discussed in Section V. Finally, in Section VI, we summarize the conclusions and provide suggestions for future research.

## II. Related Works

The TSC problem, which focuses on optimizing the SPaT to effectively manage conflicting traffic movements, has long been a classical research topic in the transportation domain and has been extensively studied for over six decades [7]. Signal control strategies can be broadly categorized into three types, namely pretimed, actuated, and adaptive signal control. Pretimed control is the most commonly used control strategy, and there are well-established methods to determine the SPaT based on historic traffic data [8], [9]. Actuated control manages the right-of-way based on real-time traffic data using relatively simple control logic, offering greater flexibility compared to pretimed control. Adaptive control, integrating short-term traffic state prediction and optimization algorithms to manage traffic demand, has emerged as the primary focus in the TSC research field. The effectiveness of optimization algorithms plays a critical role in the success of adaptive signal control systems, leading many researchers to dedicate their efforts to advancing them. Some researchers solve the TSC problem using deterministic algorithms, such as mixed-integer programming and dynamic programming [10], [11], [12]. Implementing these controllers in the real world is challenging since such algorithms rely on comprehensive traffic environment modeling, which often introduces a heavy computational burden. Given that TSC problems are large, complex, nonlinear, and stochastic in nature [13], stochastic algorithms, which are mostly model-free, are more likely to provide feasible solutions. However, traditional stochastic algorithms, such as metaheuristic algorithms [14], [15], [16], often exhibit instability and the decision-making process is time-consuming.

TSC is a sequential decision-making problem that can be formulated as a Markov Decision Process (MDP), and RL algorithms are designed to solve such problems. The initial stage of utilizing RL as an optimization approach has already demonstrated compelling performance improvements. Thorpe and Anderson [6] proposed a traffic signal controller with the goal of minimizing the total travel time of a fixed number of vehicles to traverse a 4 × 4 grid road network. They utilized SARSA, an on-policy RL algorithm, that employed replace traces and greedy action selection in the controller. Simulation results indicated that it could learn a signal control strategy with near-optimal performance. In recent years, the advent of CV technology has significantly improved the accessibility of real-time, high-fidelity traffic data. To fully harness this valuable information, the state space has become increasingly complex, prompting a surge of interest in the utilization of DRL algorithms. Most of the existing research adopts deep Q-network (DQN), which is a classical algorithm that marks an important milestone in the field of DRL [17], [18], [19]. These DQN-based signal controllers show better performance than traditional signal controllers. As DQN is a value-based algorithm, it tends to be less stable [4]. Therefore, policy-based algorithms, such as Proximal Policy Optimization (PPO), have been introduced into the field of TSC research. Ma et al. [20] proposed a controller utilizing PPO, where the input state data was extracted from cameras and formed into the vehicle-based array using the DTSE method. Evaluation results showed that this controller outperformed the fixed-time controller in dynamic traffic flow scenarios. Huang and Qu [21] presented a controller employing PPO with LSTM and evaluated its effectiveness in a hypothetical four-led intersection. They utilized data from loop detectors to form input state representations, which were feature-based vectors. Their comparison of PPO-LSTM with two conventional controllers and four DRL-based controllers indicated that PPO-based controllers not only outperformed conventional controllers but also exhibited superior performance compared to DQN-based controllers.

There are three essential parts for formulating TSC problems into MDPs, namely state, action, and reward. The state represents information observed from the environment. The feature-based vector and vehicle-based array are two commonly used data structures for representing states in TSC problems [22]. For feature-based vectors, scalar values that represent the traffic state of each lane, such as queue length, number of queued vehicles, cumulative waiting time, and average speed, are extracted from the environment and integrated
into a vector. For example, Abdoos et al. [23] constructed state vectors using the average queue length in each approach lane within a fixed cycle. However, this type of state representation may result in a loss of valuable information as it compresses the data collected from the environment. In recent years, vehicle-based state representation has become mainstream due to the ability of DRL to handle high-dimensional data. Regarding vehicle-based arrays, the state array consists of information about an individual vehicle or a subset of vehicles, which may include attributes such as position, speed, acceleration, and passenger occupancy. Discrete traffic state encoding (DTSE) is the most popular method to format such traffic states. Song and Fan [19] discretized each approaching lane into small segments and created lane-based vectors that contain the number of vehicles in each segment. These vectors were then concatenated based on the lane location to form a state array. Considering that traffic behaviors are also influenced by the signal, some researchers have added information such as the current signal phases and/or phase elapsed time into the state representation [18], [24]. However, the potential benefits of leveraging multiple traffic data sources to enhance the robustness of signal controllers remain largely unexplored in existing studies. Actions in the field of TSC generally refer to the control operations of the SPaT. Two commonly used action spaces are the binary action space, where decisions are made to either keep the current phase or switch to the next phase in a fixed phase sequence [25], [26], and a more flexible approach where the action space is defined by the number of possible phases, with each decision step selecting an action from the space to determine the subsequent operation [18], [27]. However, such action spaces often involve frequent decision-making, which may lead to instability and increased operational time. Additionally, there is an alternative action space that controls the duration of the phases [28], [29], but it requires a fixed phase sequence, thereby limiting its flexibility. The reward is feedback from the environment, which is used to evaluate the quality of an action. The formulation of the reward function is closely related to the desired goal. In TSC problems, most studies aim at maximizing mobility. Therefore, common reward definitions include changes in waiting time, delay, queue length, and average speed.

Another key component of the adaptive signal controller is the traffic state prediction model. Maripini et al. [30] conducted a systematic review related to traffic state prediction in the vicinity of intersections. With the emergence of CV technology, real-time high-fidelity vehicle data has become available, and many researchers exploited CV data for prediction as it has the potential to significantly improve the performance of adaptive signal controllers. However, these controllers are sensitive to the MPR of CVs. Therefore, some researchers attempted to leverage multiple data sources to enhance the robustness of their models in low MPR environments. Gao et al. [31] utilized CV data to estimate queue length and augmented accuracy by integrating camera data in environments with low MPRs. Their combined prediction model demonstrated promising performance by taking advantage of diverse data sources. Islam et al. [32] proposed a traffic signal control framework considering partial CV information. They presented traffic state estimation algorithms that leverage both CV and loop detector data to enhance prediction accuracy in mixed traffic environments. Results showed that their controllers can reduce travel time even in scenarios with 0\% MPR and continues to improve with the increase in MPR. However, in the field of utilizing CV data in DRL-based controllers, most proposed controllers operate in a pure CV environment. A few studies have investigated the impact of MPR on their controllers. There is an absence of research focusing on enhancing robustness of DRL-based controllers in mixed traffic environments.

In summary, the DRL-based traffic signal controllers demonstrate better performance than traditional controllers. However, there are areas that can be further improved. Firstly, leveraging multiple data sources can enhance the robustness of DRL-based controllers, as they heavily rely on the quality of information obtained. Secondly, it is worth investigating action spaces that enable simultaneous determination of both phases and durations, as this has the potential to further enhance the effectiveness of DRL-based traffic signal controllers.

## III. Methodology

## A. MDP Formulation

The interactions between the traffic signal control operation and the traffic environment can be modeled as Markov decision processes (MDPs). In this frame, at each time step, the environment is in a state and the controller executes a valid action. In response, the environment transitions to a new state at the next time step and provides a reward. The interaction can be mathematically described by a four-tuple $<S, A, P, R>$, where $S$ (state space) generally represents the set of traffic information obtained from the environment, $A$ (action space) represents the possible operations to control the SPaT, $P$ is the state transition matrix determining the next state based on the current state and action, and $R$ is the reward received from the environment after taking the action. To formulate the TSC problem as MDPs, it is essential to properly define the state space, action space, and reward function.

1) State Space: Two types of state spaces are used in this study: the vehicle-based array state, and the combined state consisting of a vehicle-based array and a feature-based vector, as illustrated in Fig. 1.

For the vehicle-based array state space, the DTSE method is used to create the array. Specifically, each approaching lane within a certain distance $L_{\text {lane }}$ from the intersection stop line is discretized into small cells with a specific length $d$, which is usually the average headway distance between stopped vehicles. Therefore, the state array is formed by assigning the information of each vehicle to the corresponding cells. The location of each vehicle is identified based on the position of its head. Therefore, even when a vehicle covers multiple cells on the road, there will be no problem of being recognized in multiple cells. In this study, the state array consists of two tables, resulting in a state space of $2 \times\left(L_{\text {lane }} / d\right) \times N_{\text {lane }}$. The position table stores binary values indicating the presence of vehicles in each cell, with 1 representing the presence and 0 representing otherwise, while the speed table stores the corresponding speed values of these vehicles. This vehicle-based

![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-04.jpg?height=1063&width=1719&top_left_y=180&top_left_x=193)
Fig. 1. Illustration of state representations in the study.

information can be obtained via CV technology. Please note that the vehicle-based array only contains information from CVs, as the controller cannot communicate with NCVs to gather their information.

The combined state space utilizes fusion data obtained from multiple data sources. A feature-based vector is combined with the previously defined vehicle-based array. The vector has a length of $N_{\text {lane }}$ corresponding to the number of lanes. In this study, the feature value used in the vector is the number of queued vehicles in each lane. This information is assumed to be extractable from images captured by cameras located at the intersection, leveraging the advancements of computer vision techniques in the field of transportation [33].

In this study, a typical four-approach intersection with four lanes in each approach is investigated. To capture the traffic information effectively, we set the detection range $L_{\text {lane }}$ to 350 meters and the cell length $d$ to 7 meters. Therefore, the vehicle-based array has a size of $2 * 50 * 16$, and the feature-based vector has a size of 16 .
2) Action Space: In this study, two types of action spaces are defined: discrete action space and multi-discrete action space. The discrete action space only includes possible phases, while the multi-discrete action space contains both possible phases and timings.

Except for right-turn movements, there are eight traffic movements in a typical four-approach intersection, namely east through (E), west through (W), east left-turn (EL), west left-turn (WL), north through (N), south through (S), north left-turn (NL), and south left-turn (SL). These movements can be combined into eight non-conflicting movements, corresponding to eight valid phases. Each phase indicates that the corresponding movements will be set to green, while other movements except right-turn movements will be set to red. Right turns are permitted all the time with a lower right-ofway.

The discrete action space has eight actions, representing the eight different phases. It can be expressed as $A=$ $\{(E, W),(E L, W L),(E, E L),(W, W L),(S, N),(N L, S L),(N, N L),(S, S L)\}$. At each decision step, an action is selected from this set. If the phase represented by the action is the same as the current phase, the green time is extended by one second. Otherwise, the signal is switched to the chosen phase. Please note that the switching operation includes a transition time, which includes the yellow time, all-red time, and minimum green time. During the transition time, the signal controller remains on hold and does not take any action. Otherwise, it makes decisions every second. In this study, the yellow time is set to 3 seconds, the all-red time is set to 2 seconds, and the minimum green time is set to 5 seconds.

The multi-discrete action space is defined as the cartesian product of two discrete action spaces, denoted as $A=$ $\left\{(n, t) \mid n \in N_{\text {phase }}\right.$ and $\left.t \in T_{\text {duration }}\right\}$. The $N_{\text {phase }}$ represents the set of valid phases and is the same as the previously mentioned action space, $N_{\text {phase }}=\{0,1, \ldots, 7\}$. The $T_{\text {duration }}$ represents the set of time durations for determining the green time of the selected phase. In this study, the phase durations range from 0 to 45 seconds, which aligns with the range used in the ASC. Considering that the minimum green time
is set to 5 seconds, the range of valid phase durations, denoted as $T_{\text {duration }}$, is defined as $0,1, \ldots, 40$. Therefore, the multi-discrete action space defined in this study is $A=$ $\{(n, t) \mid n \in\{0,1, \ldots, 7\}$ and $t \in\{0,1, \ldots, 40\}\}$. At each decision step, a two-element tuple is selected. The first element indicates the phase, and the second element indicates the duration of that phase. The phase-switching logic remains the same as in the discrete action space. The key distinction is that in this action space, the action not only determines the next phase but also specifies the duration of that phase. Therefore, the decision-making frequency is significantly reduced.
3) Reward Function: The reward in this study is defined as the reduction in the total delay of CVs between consecutive decision steps. This is based on the assumption that the real-time delay for CVs is obtainable while obtaining the delay for NCVs is challenging. The equations used to calculate the reward are as follows:

$$
\begin{aligned}
T V D^{k} & =\sum_{i \in V^{k}} d_{i}^{k} \\
r^{k} & =T V D^{k-1}-T V D^{k}
\end{aligned}
$$

At each decision step $k$, the controller obtains $V^{k}$, which is the set of CVs approaching the intersection within the given distance $L_{\text {lane }}$, and $d_{i}^{k}$, which represents the delays of CVs $i \in V^{k}$ at step $k$. The total delay of CVs at step $k$, denoted as $T V D^{k}$, is calculated using equation 1. The total delay of CVs at step $k-1$, denoted as $T V D^{k-1}$, is stored in the controller, and the reward at step $k$, denoted as $r^{k}$, is calculated using equation 2 .

## B. Reinforcement Learning

RL algorithms are considered well-suited for solving MDPs [4]. These algorithms can be categorized into two groups, model-free and model-based. Model-free algorithms do not require explicit modeling of complicated environments, making them easier to implement and tune. As a result, modelfree algorithms are more popular than model-based algorithms. In this study, we utilize Proximal Policy Optimization (PPO), a model-free DRL algorithm proposed by Schulman et al. [34], to solve the defined MDP problem. PPO is an actor-critic algorithm, which is improved based on Trust Region Policy Optimization (TRPO) introduced by Schulman et al. [35]. The actor-critic algorithm has two key components, namely the actor and the critic. The actor, usually refers to as the policy network in DRL, is responsible for selecting actions based on the current state, with the goal of learning an optimal policy. The critic, often refers to as the value network in DRL, evaluates the quality of the action selected by the actor.

The policy can be interpreted as a set of rules used by the agent to choose actions based on the current state. The objective of the actor is to maximize the expected cumulative reward by optimizing the policy. This optimization process can be expressed as follows:

$$
\pi^{*}=\arg \max _{\pi} J(\pi),
$$

where $\pi^{*}$ denotes the optimal policy, and the function $J(\pi)$ is used to calculate the expected cumulative reward. This optimization problem is solved by gradient ascent. In DRL, the policy is parameterized by a set of parameters, such as the weight and bias of a neural network. Therefore, it is often expressed as $\pi_{\theta}$, where $\theta$ refers to the parameter set. The gradient ascent process iteratively updates the parameters $\theta$ using the policy gradient $\nabla_{\theta} J\left(\pi_{\theta}\right)$ with a step size $\alpha$, which can be expressed as the following equation:

$$
\theta_{k+1}=\theta_{k}+\left.\alpha \nabla_{\theta} J\left(\pi_{\theta}\right)\right|_{\theta_{k}} .
$$

The most widely used equation to estimate the policy gradient is shown as follows:

$$
\nabla_{\theta} J\left(\pi_{\theta}\right) \approx \widehat{\mathrm{E}}_{t}\left[\nabla_{\theta} \log \pi_{\theta}\left(a_{t} \mid s_{t}\right) \widehat{A}_{t}\right],
$$

where $\widehat{\mathrm{E}}_{t}$ is the expectation that can be calculated using a batch of samples. $\widehat{A}_{t}$ is an estimator of the advantage function at timestep $t$, which evaluates the quality of taking a specific action in a given state compared to the expected average performance. We employ Generalized Advantage Estimation (GAE) to approximate the advantage function, For implementation details of GAE, please refer to the paper of Schulman et al. [36].

In the implementation of the policy optimization method, a loss function is constructed to facilitate the automatic differentiation process. The loss function is as follows:

$$
L^{P G}(\theta)=\widehat{\mathrm{E}}_{t}\left[\log \pi_{\theta}\left(a_{t} \mid s_{t}\right) \widehat{A}_{t}\right] .
$$

However, in practice, this vanilla policy gradient algorithm may lead to unstable policy updates. PPO is one of the algorithms developed to address this issue, which uses a simple clip operation to constrain the update size. The refined loss function is as follows:

$$
\begin{aligned}
L^{C L I P}(\theta)= & \widehat{\mathrm{E}}_{t}\left[\operatorname { m i n } \left(\frac{\pi_{\theta_{\text {new }}}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)} \widehat{A}_{t}\right.\right. \\
& \left.\left.\operatorname{clip}\left(\frac{\pi_{\theta_{\text {new }}}\left(a_{t} \mid s_{t}\right)}{\pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)}, 1-\varepsilon, 1+\varepsilon\right) \widehat{A}_{t}\right)\right],
\end{aligned}
$$

where $\pi_{\theta_{\text {new }}}\left(a_{t} \mid s_{t}\right) / \pi_{\theta_{\text {old }}}\left(a_{t} \mid s_{t}\right)$ denotes the probability ratio between the new policy and the old policy, and $\varepsilon$ is a hyperparameter introduced to constrain the update size, usually set to 0.2. In this way, the ratio is constrained within a range determined by $\varepsilon$, therefore limiting the magnitude of policy updates and preventing drastic changes that could lead to instability. Additionally, the loss function is augmented by incorporating the entropy bonus to encourage exploration. Entropy is used to measure the uncertainty or randomness of a policy. Higher entropy values indicate more diverse action selections. The entropy can be calculated using the following equation:

$$
H\left(\pi_{\theta}\left(\cdot \mid s_{t}\right)\right)=-\sum_{a \in A} \pi_{\theta}\left(a \mid s_{t}\right) \log \pi_{\theta}\left(a \mid s_{t}\right) .
$$

Therefore, the loss function utilized for the policy optimization is formulated as follows:

$$
L_{\text {actor_t }}(\theta)=\widehat{\mathrm{E}}_{t}\left[L_{t}^{C L I P}(\theta)-c H\left(\pi_{\theta}\left(\cdot \mid s_{t}\right)\right)\right],
$$

where $c$ is the coefficient to adjust the impact of the entropy value. The critic network is denoted as $V_{\omega}$, with $\omega$ as the parameters of the critic network. The goal of the critic network

![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-06.jpg?height=814&width=1729&top_left_y=185&top_left_x=196)
Fig. 2. Illustration of the neural network structure in the study.

is to minimize the mean squared error, which is given by the following equation:

$$
L_{\text {critic_t }}(\omega)=\text { mean } \sum\left(r_{t}+\gamma V_{\omega}\left(s_{t+1}\right)-V_{\omega}\left(s_{t}\right)\right)^{2},
$$

where $V_{\omega}\left(s_{t}\right)$ denotes the value based on the state $s_{t}$, which is the output of the critic network. $\gamma$ is the discount factor with a range of $[0,1]$, and $r_{t}$ is the immediate reward received from the environment at time step $t$.

## C. Neural Network Construction

Based on the state space and the DRL algorithm employed in the study, the neural network (NN) consists of three components: the feature extractor, the actor network, and the critic network. The feature extractor takes the observed state information from the environment as input and generates feature vectors. The actor network and the critic network process the output of the feature extractor, generating actions and values, respectively. The detailed architecture of the NN is depicted in Fig. 2.

The feature extractor is used to process input states. If the state space is the vehicle-based array, it is processed by a convolutional neural network (CNN), resulting in a vector of length 128. On the other hand, if the state space is the combined state of a vehicle-based array and a feature-based vector, the vehicle-based array is initially processed by the CNN. Then, it is concatenated with the feature-based vector, resulting in a vector of length 144. The structure of the CNN is similar to what was adopted by Mnih et al. [37], with slight modifications to accommodate the size of the state space in our study. This CNN consists of five layers, including three convolutional layers, one flatten layer, and one fully connected layer. The first layer has 32 filters with a size of 2*4 and a stride of 1*2. The second layer has 32 filters with a size of 2*3 and a stride of 1*2. The third layer has 32 filters with a size of 2*2 and a stride of 1*1. The output of the fourth layer, after being flattened, is a vector of length 3008. This vector is then processed by a fully connected layer with 128 units. ReLU activation functions are used in the CNN. The actor network and the critic network have the same architecture, consisting of two fully connected layers with 64 units and a Tanh activation function each, followed by an output layer.

## IV. Experimental Setting

## A. Traffic Configuration

In order to evaluate the performance of the proposed traffic signal controller, a simulation testbed is built using Simulation of Urban MObility (SUMO), an open-source traffic simulation software that can be controlled via the Traffic Control Interface (TraCI) by Python. A typical four-approach intersection of Central Avenue and Eastway Drive in Charlotte, North Carolina, U.S.A. is selected as the test intersection, as shown in Fig. 3. Each approach at the intersection has 4 lanes. The north and southbound approaches have two through lanes, one leftturn lane, and one right-turn lane. The east and westbound approaches have two left-turn lanes, one through lane, and one lane for both right-turn and through traffic. The speed limit is 45 mph for the south-north direction and 35 mph for the east-west direction.

## B. Simulation Setting

The longitudinal movements of vehicles are controlled by the intelligent driving model (IDM), a widely used car-following model proposed by Treiber et al. [38]. For lateral movement control, the LC2013 Model, which is the default model in SUMO proposed by Erdmann [39], is utilized. Ten scenarios are designed considering two factors: traffic demand and MPR of CVs. For traffic demand, the peak hour and off-peak hour volumes at the test intersection are used. The

TABLE I
Traffic Flow in Each Direction at the Test Intersection, Veh/h
| Time period | SB |  |  | WB |  |  | NB |  |  | EB |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | R | T | L | R | T | L | R | T | L | R | T | L |
| PM Peak | 176 | 793 | 88 | 68 | 341 | 206 | 325 | 883 | 180 | 193 | 547 | 246 |
| Off-peak | 152 | 707 | 36 | 40 | 319 | 235 | 122 | 541 | 138 | 128 | 197 | 91 |


Note: SB=southbound; WB=westbound; NB=northbound; EB=eastbound; R=right turn; T=Through, L=Left turn.

![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-07.jpg?height=537&width=842&top_left_y=561&top_left_x=185)
Fig. 3. Test intersection used in the study.

peak hour is 5-6 PM on Wednesday, April 21, 2021, and the off-peak hour is 9-10 AM that day. The traffic volume data is obtained from the Charlotte Department of Transportation (CDOT) and is presented in Table I. The traffic flows generated in the simulation follow the Poisson distribution. For the MPR of CVs, there are five different MPRs ranging from 20\% to 100\%, with a 20\% interval. Six traffic signal controllers are developed to evaluate the effectiveness of the proposed controller:

1) Pretimed Signal Controller (PSC): A stage-based phase program with four phases is adopted, as illustrated in Fig. 4(a). The green time for each phase is calculated according to the traffic volume using the Webster method [8].
2) Actuated Signal Controller (ASC): The fully actuated signal control strategy is utilized in this controller. The National Electrical Manufacturers Association (NEMA) phase diagram is adopted, and the phase sequence is shown in Fig. 4(b). The minimum and maximum green time are set in accordance with the signal plan obtained from the CDOT.
3) Double DQN Signal Controller (DDQNSC): A DRL agent is implemented to control the traffic signal. The control algorithm employed in the agent is Double DQN (DDQN), which is known for its improved stability compared to the vanilla DQN algorithm. For detailed implementation, please refer to the papers written by Mnih et al. [37] and Van Hasselt et al. [40]. In this agent, the state space is the vehicle-based array state, the action space is the discrete action space, and the reward is defined as described in section III-A.
4) PPO Signal Controller (PPOSC): PPOSC utilizes the same state space, action space, and reward function as in DDQNSC, but the control algorithm is PPO.

![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-07.jpg?height=700&width=726&top_left_y=563&top_left_x=1156)
Fig. 4. Signal phase program for pretimed and actuated signal controllers.

5) PPO Signal Controller with Multi-discrete Action (PPOSC-M): PPOSC-M utilizes the multi-discrete action space. Other than that, the state space, reward function, and control algorithm are the same as in PPOSC.
6) PPO Signal Controller with Multi-discrete Action and Combined State (PPOSC-M-C): PPOSC-M-C utilizes both the multi-discrete action space and the combined state space. The reward function and the control algorithm remain the same as in PPOSC.

In summary, PSC and ASC represent classical traffic signal control strategies widely used in the real world. DDQNSC, PPOSC, PPOSC-M, and PPOSC-M-C are DRL-based traffic signal controllers. By developing and comparing these six controllers, a comprehensive evaluation of the proposed controller can be conducted.

## C. Training

These four DRL-based controllers are trained before evaluation to ensure stable performance. Specifically, they have been trained using both peak and off-peak demand scenarios with 100\% MPR, generating a total of eight trained controllers. Python libraries used to implement these controllers include TracI, Gymnasium, Pytorch, and Stable-baseline3. The Adam (adaptive moment estimation) optimizer is employed in the training process. The hyperparameters of both DDQN and PPO have been well-tuned, and their values are presented in Table II.

![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-08.jpg?height=1051&width=1659&top_left_y=187&top_left_x=228)
Fig. 5. Mean episode reward curves for DRL-based controllers under peak and off-peak conditions.

TABLE II
Hyperparameter Settings for DRL Algorithms
| Hyperparameter | DDQN | PPO |
| :--- | :--- | :--- |
| Training steps | 400,000 | 400,000 |
| Discount factor | 0.65 | 0.65 |
| Learning rate | 0.0003 | 0.0001 (actor), 0.00005 (critic) |
| Buffer size | 50,000 | - |
| Batch size | 32 | 64 |
| Target update interval | 200 | - |
| Exploration rate | Decrease from 1 to 0.01 | - |
| Clip range | - | 0.2 |
| Entropy coefficient | - | 0.01 |
| Max gradient update | - | 0.5 |


The training performance of these DRL-based controllers under both peak and off-peak demand with 100\% MPR is shown in Fig. 5. While all controllers can converge to similar rewards, the PPO algorithm exhibits faster convergence and more stable performance compared to the DDQN algorithm, particularly in the peak traffic condition. The utilization of the multi-discrete action space effectively accelerates the training process. Additionally, employing both the multi-discrete action space and the combined state space ensures a more stable training performance.

## V. Results and Discussion

The average delay is used as the performance metric to assess the effectiveness of each controller. In the evaluation stage, each simulation run lasts one hour, with a ten-minute warm-up period. The traffic data during the warm-up time is excluded from the analysis. To ensure the reliability of the evaluation, each scenario runs 50 times, with seeds ranging from 1 to 50.

## A. Comparison of Basic Scenarios

In the basic scenarios, all settings remain the same except for differences between traffic demand and control strategies. The performance of PSC is used as the baseline for comparison. As shown in Table III, all four DRL-based controllers outperform these two traditional controllers under both peak and off-peak conditions in terms of the average delay. PPO-based controllers perform slightly better than DDQNSC. PPOSC-M shows the best performance in the peak scenario, with a 24.29\% reduction in average delay compared to the baseline. PPOSC-M-C has the best performance in the offpeak scenario, with a 27.24\% reduction of average delay compared to the baseline. The standard deviations of the average delay among 50 simulation runs demonstrate that PPOSC-M has the most stable performance in the off-peak scenario. In peak scenarios, PSC provides the most stable service while PPO-based controllers show almost the same level of stable performance. These results indicate that PPObased controllers, especially PPOSC-M and PPOSC-M-C, can provide better service while ensuring good stability.

As presented in Table I, the traffic volumes in the real world are unbalanced, such as the northbound left-turn volume being more than 2 times higher than the southbound left-turn volume during the peak hour. To evaluate the effectiveness

TABLE III
Performance Comparison of Basic Scenarios
| Type | Peak |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | PSC | ASC | DDQNSC | PPOSC | PPOSC-M | PPOSC-M-C |
| Average Delay (s) | 39.90 | 34.58 | 33.47 | 31.90 | 30.21 | 30.37 |
| SD | 0.80 | 0.95 | 1.38 | 0.97 | 1.06 | 0.99 |
| Delay Change |  | -13.34\% | -16.12\% | -20.06\% | -24.29\% | -23.89\% |
| Type | Off-peak |  |  |  |  |  |
|  | PSC | ASC | DDQNSC | PPOSC | PPOSC-M | PPOSC-M-C |
| Average Delay (s) | 27.35 | 25.21 | 22.24 | 22.49 | 19.97 | 19.90 |
| SD | 0.65 | 0.73 | 0.79 | 0.63 | 0.56 | 0.61 |
| Delay Change |  | -7.84\% | -18.69\% | -17.77\% | -27.00\% | -27.24\% |


![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-09.jpg?height=1317&width=1571&top_left_y=879&top_left_x=277)
Fig. 6. Average delays in each movement of basic scenarios.

of traffic signal controllers in a more comprehensive manner, it is necessary to investigate vehicle delays in different turning movements. Fig. 6 illustrates the average delay of each movement under basic scenarios for each controller. Right-turn Delays are excluded from the comparison as they have little to do with the controller's behavior. In general, left-turning vehicles experience longer delays compared to those traveling through. In terms of service balance across all directions, the traditional controllers, PSC and ASC, outperform the DRL-based controllers. In peak scenarios, DDQNSC exhibits the least balanced service, with a maximum delay difference of 42.33 seconds between the northbound left-turn (71.73 s)

![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-10.jpg?height=1396&width=1575&top_left_y=193&top_left_x=275)
Fig. 7. Delay statistics under different MPRs in peak scenarios.

and the westbound through (29.40 s). Similarly, in off-peak scenarios, DDQNSC also provides the least balanced service, with a maximum delay difference of 29.91 seconds between the southbound left-turn (45.07 s) and the northbound through (15.16 s). However, PPO-based controllers, especially those using multi-discrete action space, namely PPOSC-M and PPOSC-M-C, can provide nearly the same level of balancing services as traditional controllers. The degraded performance of left-turning traffic controlled by DRL-based controllers is probably due to the overfitting issue. For example, DDQNSC exhibits less balanced performance compared to PPOSC. This is in line with a known limitation of value-based RL algorithms, where actions are selected based on maximum Q values, making them prone to overfitting. Furthermore, the introduction of multi-discrete action spaces reduces the frequency of decision-making by the controllers, resulting in decreased sensitivity to environmental changes on a per-second basis during the simulation.

Based on these comparisons, PPO-based controllers using multi-discrete action space have the most favorable performance. They not only demonstrate the most effective performance in terms of overall average delay but also exhibit a good balance in serving vehicles traveling in different directions.

## B. Comparison of Mixed Traffic Scenarios

The DRL-based controllers heavily rely on traffic information obtained from CV technologies. However, achieving a pure CV environment may take a long time or may never be able to realize. It is more realistic to consider a mixed traffic environment where both CVs and NCVs travel on the road. Thus, it is crucial to evaluate the impact of CV's MPR on the performance of DRL-based controllers, as a controller that remains robust in mixed traffic environments would be more desirable.

The statistical comparison of these DRL-based controllers, which are training in scenarios where the MPRs of CV are 100\%, is depicted in Fig. 7 and Fig. 8. In general, PPO-based controllers utilizing the multi-discrete action space have more robust performance regardless of the variation of MPR. This demonstrates that the implementation of the

![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-11.jpg?height=1396&width=1571&top_left_y=193&top_left_x=277)
Fig. 8. Delay statistics under different MPRs in off-peak scenarios.

multi-discrete action space in PPO-based controllers is well suited for adoption in the field of TSC, especially in mixed traffic environments. This advantage may be due to the reduced frequency of decision-making, which leads to a significantly decreased sensitivity to the information obtained.

In addition, PPOSC-M-C outperforms PPOSC-M in terms of robustness. PPOSC-M-C can provide better services to NCVs while providing the same level of services to CVs compared to PPOSC-M, especially in low MPR scenarios. For example, in the peak demand with a 20\% MPR scenario, the NCVs' average delay (36.92 s) is only 2.96 seconds greater than CVs' average delay (33.96 s) when controlled by PPOSC-M-C. In contrast, the average delay gap is 9.62 seconds between NCVs (44.86 s) and CVs (35.24 s) when controlled by PPOSC-M. This difference is even more obvious in the off-peak demand with a $20 \%$ MPR scenario, where the delay difference between NCVs and CVs is 3.22 seconds with PPOSC-M-C and 15.33 seconds with PPOSC-M. Besides, when using PPOSC-M-C, even in scenarios with as low as 20\% MPR, the average delays of both CVs and NCVs are less than the baseline, represented by the average delays in scenarios controlled by the pretimed controller (39.90 s in the peak scenario and 27.35 s in the off-peak scenario). These results demonstrate that the implementation of the combined state space significantly enhances robustness in mixed traffic environments.

The comparison exhibits a notable deterioration in the performance of PPOSC in scenarios of 20\% MPR, even compared to DDQNSC. However, in other scenarios, PPOSC and DDQNSC show similar levels of performance. This phenomenon suggests that PPO is more sensitive to the information it can observe compared to DDQN. Nevertheless, this issue can be effectively addressed by implementing the multi-discrete action space and the combined state space. This enhancement is likely due to the utilization of a broader set of actions and states, leading to improved adaptability across different scenarios, including those with sparse information availability. The results also indicate that, while all vehicles will experience reduced waiting times compared to traditional controllers, NCVs are expected to have longer average waiting
times than CVs. This fact can be interpreted in a positive way, as suggested by Zhang et al. [41], where this difference can incentivize people to equip their vehicles with connected functions and be more willing to share real-time vehicle information.

## VI. Conclusion

This study proposes a novel PPO-based traffic signal controller, which integrates the multi-discrete action space and the combined state space, resulting in a significant enhancement of robustness in mixed traffic environments. The introduction and literature review provide a comprehensive overview of existing studies and identify their research gaps. In the methodology section, the MDP formulation, the RL algorithm, and the NN architecture employed in the study are explained in detail. The optimization algorithm adopted in the controller is PPO, one of the state-of-the-art RL algorithms. Simulation experiments are conducted on a typical four-approach intersection testbed built based on real-world configurations. The performance of the proposed controller is evaluated and compared with several popular controllers, including the DQN-based controller, pretimed controller, and actuated controller. The comparison considers different traffic conditions, including variations in traffic demand and MPR, to thoroughly evaluate the effectiveness and robustness of the proposed controller.

The results demonstrate that the proposed controller, a PPO-based controller using the multi-discrete action space and combined state space, exhibits superior performance in terms of both effectiveness and robustness. For effectiveness, it reduces average delays by 23.89\% and 27.24\% in peak and off-peak traffic demand conditions, respectively, when compared to the baseline controller. In terms of robustness, the average delays for both CVs and NCVs are lower than the baseline, even in scenarios with an MPR as low as 20\%. Besides, the PPO algorithm can improve training efficiency compared to the DQN algorithm. In summary, PPO-based controllers outperform other controllers in a pure CV environment. The integration of the multi-discrete action space and the combined state space further enhances the performance of PPO-based controllers and mitigates its sensitivity to sparse observations. The findings highlight that the adoption of the PPO algorithm with multi-discrete actions and combined state space is a promising approach for real-world traffic signal control environments.

Further research progress can be achieved in the following ways.

1) There are many factors that could influence the quality of data extracted from CVs and cameras in real-world implementations. Communication delays and disruptions, for instance, can impair the data quality from CVs, while factors such as weather conditions, vehicle types, and detection range can affect the accuracy of data extracted from cameras. Exploring the fusion of a wider range of data sources presents an opportunity to enhance the quality of real-time traffic data and mitigate the negative impacts of such factors. Additionally, many researchers have dedicated their efforts todeveloping traffic state prediction models utilizing multidata sources. Incorporating such prediction models into the state processing stage of DRL-based controllers to enhance robustness in mixed traffic environments is also a promising research direction.
2) The reward function defined in the study relies on real-time vehicle delays, which may be challenging to obtain in field implementations. To address this concern, a potential topic for further research is to explore reward functions that adopt metrics that can be directly measured, such as vehicle speed.
3) In this study, vanilla DRL algorithms were employed without modification. Progress can be made by incorporating other types of neural networks, such as recurrent neural networks, to capture time-series features in consecutive state inputs.
4) Developing hybrid controllers that combine the strengths of DRL algorithms with baseline control rules can help avoid catastrophic behavior and ensure reliability.
5) Exploring more complex traffic conditions is also worthy of research attention, such as multi-modal environments, multi-intersection scenarios, and innovative intersections.
6) Finally, a compelling research topic is the exploration of better traffic state representations that can more accurately capture real-world traffic situations without imposing significant information loss and heavy computational burden.

## References

[1] A. Iqbal and S. Olariu, "A survey of enabling technologies for smart communities," Smart Cities, vol. 4, no. 1, pp. 54-77, Dec. 2020.
[2] Q. Guo, L. Li, and X. J. Ban, "Urban traffic signal control with connected and automated vehicles: A survey," Transp. Res. C, Emerg. Technol., vol. 101, pp. 313-334, Apr. 2019.
[3] D. B. Rawat, B. B. Bista, G. Yan, and S. Olariu, "Vehicle-to-Vehicle connectivity and communication framework for vehicular ad-hoc networks," in Proc. 8th Int. Conf. Complex, Intell. Softw. Intensive Syst., Jul. 2014, pp. 44-49.
[4] R.S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction. Cambridge, MA, USA: MIT Press, 2018.
[5] S. Mikami and Y. Kakazu, "Genetic reinforcement learning for cooperative traffic signal control," in Proc. 1st IEEE Conf. Evol. Comput. World Congr. Comput. Intell., Jun. 1994, pp. 223-228.
[6] T. L. Thorpe and C. W. Anderson, "Traffic light control using SARSA with three state representations," Citeseer, Princeton, NJ, USA, Tech. Rep., 1996.
[7] F. V. Webster, "Traffic signal settings," Road Res. Lab., London, U.K., Road Res. Technique Paper 39, 1958.
[8] P. Koonce and L. Rodegerdts, "Traffic signal timing manual," Federal Highway Admin., USA, Tech. Rep. FHWA-HOP-08-024, 2008.
[9] L. A. Elefteriadou, Transportation Research Board, Highway Capacity Manual 6th Edition: A Guide for Multimodal Mobility Analysis. Washington, DC, USA: The National Academies Press, 2016
[10] Y. Feng, K. L. Head, S. Khoshmagham, and M. Zamanipour, "A realtime adaptive signal control in a connected vehicle environment," Transp. Res. C, Emerg. Technol., vol. 55, pp. 460-473, Jun. 2015.
[11] W. Li and X. Ban, "Connected vehicles based traffic signal timing optimization," IEEE Trans. Intell. Transp. Syst., vol. 20, no. 12, pp. 4354-4366, Dec. 2019.
[12] Q. He, K. L. Head, and J. Ding, "Multi-modal traffic signal control with priority, signal actuation and coordination," Transp. Res. C, Emerg. Technol., vol. 46, pp. 65-82, Sep. 2014.
[13] D. Zhao, Y. Dai, and Z. Zhang, "Computational intelligence in urban traffic signal control: A survey," IEEE Trans. Syst. Man, Cybern. C, Appl. Rev., vol. 42, no. 4, pp. 485-494, Jul. 2012.

[14] T. Yang and W. Fan, "Evaluation of transit signal priority at signalized intersections under connected vehicle environment," Transp. Planning Technol., vol. 46, no. 2, pp. 145-159, Feb. 2023.
[15] J. Lee, B. Abdulhai, A. Shalaby, and E.-H. Chung, "Real-time optimization for adaptive traffic signal control using genetic algorithms," J. Intell. Transp. Syst., vol. 9, no. 3, pp. 111-122, Jul. 2005.
[16] B. Park, C. J. Messer, and T. Urbanik, "Traffic signal optimization program for oversaturated conditions: Genetic algorithm approach," Transp. Res. Rec., vol. 1683, no. 1, pp. 133-142, 1999.
[17] H. Wei, G. Zheng, H. Yao, and Z. Li, "IntelliLight: A reinforcement learning approach for intelligent traffic light control," in Proc. 24th ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining, Jul. 2018, pp. 2496-2505.
[18] S. M. A. Shabestary and B. Abdulhai, "Adaptive traffic signal control with deep reinforcement learning and high dimensional sensory inputs: Case study and comprehensive sensitivity analyses," IEEE Trans. Intell. Transp. Syst., vol. 23, no. 11, pp. 20021-20035, Nov. 2022.
[19] L. Song and W. Fan, "Traffic signal control under mixed traffic with connected and automated vehicles: A transfer-based deep reinforcement learning approach," IEEE Access, vol. 9, pp. 145228-145237, 2021.
[20] Z. Ma, T. Cui, W. Deng, F. Jiang, and L. Zhang, "Adaptive optimization of traffic signal timing via deep reinforcement learning," J. Adv. Transp., vol. 2021, pp. 1-14, Nov. 2021.
[21] L. Huang and X. Qu, "Improving traffic signal control operations using proximal policy optimization," IET Intell. Transp. Syst., vol. 17, no. 3, pp. 592-605, Mar. 2023.
[22] A. Haydari and Y. Yilmaz, "Deep reinforcement learning for intelligent transportation systems: A survey," IEEE Trans. Intell. Transp. Syst., vol. 23, no. 1, pp. 11-32, Jan. 2022.
[23] M. Abdoos, N. Mozayani, and A. L. C. Bazzan, "Traffic light control in non-stationary environments based on multi agent Q-learning," in Proc. 14th Int. IEEE Conf. Intell. Transp. Syst. (ITSC), Oct. 2011, pp. 1580-1585.
[24] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (MARLIN-ATSC): Methodology and large-scale application on downtown Toronto," IEEE Trans. Intell. Transp. Syst., vol. 14, no. 3, pp. 1140-1150, Sep. 2013.
[25] L. Li, Y. Lv, and F.-Y. Wang, "Traffic signal timing via deep reinforcement learning," IEEE/CAA J. Autom. Sinica, vol. 3, no. 3, pp. 247-254, Apr. 2016.
[26] N. Xiao, L. Yu, J. Yu, P. Chen, and Y. Liu, "A cold-start-free reinforcement learning approach for traffic signal control," J. Intell. Transp. Syst., vol. 26, no. 4, pp. 476-485, Jul. 2022.
[27] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light cycle control," IEEE Trans. Veh. Technol., vol. 68, no. 2, pp. 1243-1253, Feb. 2019.
[28] N. Casas, "Deep deterministic policy gradient for urban traffic light control," 2017, arXiv:1703.09035.
[29] H. Ge, Y. Song, C. Wu, J. Ren, and G. Tan, "Cooperative deep Q-learning with Q-value transfer for multi-intersection signal control," IEEE Access, vol. 7, pp. 40797-40809, 2019.
[30] H. Maripini, A. Khadhir, and L. Vanajakshi, "Traffic state estimation near signalized intersections," J. Transp. Eng., A, Syst., vol. 149, no. 5, May 2023, Art. no. 03123002.
[31] K. Gao, S. Huang, F. Han, S. Li, W. Wu, and R. Du, "An integrated algorithm for intersection queue length estimation based on IoT in a mixed traffic scenario," Appl. Sci., vol. 10, no. 6, p. 2078, Mar. 2020.
[32] S. M. A. B. A. Islam, A. Hajbabaie, and H. M. A. Aziz, "A real-time network-level traffic signal control methodology with partial connected vehicle information," Transp. Res. C, Emerg. Technol., vol. 121, Dec. 2020, Art. no. 102830.
[33] N. Buch, S. A. Velastin, and J. Orwell, "A review of computer vision techniques for the analysis of urban traffic," IEEE Trans. Intell. Transp. Syst., vol. 12, no. 3, pp. 920-939, Sep. 2011.
[34] J. Schulman, "Proximal policy optimization algorithms," 2017, arXiv:1707.06347.
[35] J. Schulman, "Trust region policy optimization," in Proc. Int. Conf. Mach. Learn., 2015, pp. 1889-1897.
[36] J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, "Highdimensional continuous control using generalized advantage estimation," 2015, arXiv:1506.02438.
[37] V. Mnih, "Human-level control through deep reinforcement learning," Nature, vol. 518, no. 7540, pp. 529-533, 2015.
[38] M. Treiber, A. Hennecke, and D. Helbing, "Congested traffic states in empirical observations and microscopic simulations," Phys. Rev. E, Stat. Phys. Plasmas Fluids Relat. Interdiscip. Top., vol. 62, no. 2, pp. 1805-1824, Aug. 2000.
[39] J. Erdmann, "SUMO's lane-changing model," in Modeling Mobility With Open Data. Cham, Switzerland: Springer, 2015.
[40] H. Van Hasselt, A. Guez, and D. Silver, "Deep reinforcement learning with double Q-learning," in Proc. AAAI Conf. Artif. Intell., 2016, vol. 30, no. 1, pp. 2094-2100.
[41] R. Zhang, A. Ishikawa, W. Wang, B. Striner, and O. K. Tonguz, "Using reinforcement learning with partial vehicle detection for intelligent traffic signal control," IEEE Trans. Intell. Transp. Syst., vol. 22, no. 1, pp. 404-415, Jan. 2021.
![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-13.jpg?height=320&width=256&top_left_y=1016&top_left_x=1081)
Tianjia Yang received the B.S. degree in transportation from Huazhong University of Science and Technology, Wuhan, China, in 2009, and the M.S. degree in transportation planning and management from Tongji University, Shanghai, China, in 2012. He is currently pursuing the Ph.D. degree with the Department of Civil and Environmental Engineering, The University of North Carolina at Charlotte. He worked for over eight years in leading consulting firms in the industry and gained extensive experience. His research interests include intelligent transportation systems, reinforcement learning, connected and autonomous vehicles, traffic signal control, operation research, and traffic safety.
![](https://cdn.mathpix.com/cropped/408b6e05-be96-47a8-9e66-71afd7146ebf-13.jpg?height=318&width=256&top_left_y=1594&top_left_x=1081)
Wei (David) Fan received the Ph.D. degree in civil engineering-transportation from The University of Texas at Austin. He is currently a Full Professor with the Department of Civil and Environmental Engineering and a Distinguished Scholar with the William States Lee College of Engineering, The University of North Carolina at Charlotte (UNCC). He is currently the Director of the USDOT University Transportation Center for Advanced Multimodal Mobility Solutions and Education (CAMMSE) housed directly under the CEE Department, UNCC. He is also a Thrust Leader/Associate Director of the NC Transportation Center of Excellence on Connected and Autonomous Vehicle Technology (NC-CAV). His research interests include big data analytics for transportation, connected and autonomous vehicles, shared mobility and multimodal transportation, traffic system operation and control, transportation system analysis and network modeling, operation research, and computer software development. He is also serving as a member for two other transportation journal editorial boards. He serves as the Editor-in-Chief for International Journal of Transportation Science and Technology, a Handling Editor for Transportation Research Record (TRR) Inaugural Editorial Board, and an Associate Editor for IEEE Transactions on Intelligent Transportation Systems and the Journal of Transportation Engineering-Part A: Systems (ASCE).

[^0]:    Manuscript received 30 July 2023; revised 10 April 2024 and 29 April 2024; accepted 5 May 2024. Date of publication 22 May 2024; date of current version 4 October 2024. This work was supported by United States Department of Transportation and University Transportation Center through the Center for Advanced Multimodal Mobility Solutions and Education (CAMMSE) at The University of North Carolina at Charlotte under Grant 69A3551747133. The Associate Editor for this article was S. Olariu. (Corresponding author: Wei Fan.)
    The authors are with the Department of Civil and Environmental Engineering, The University of North Carolina at Charlotte, Charlotte, NC 28223 USA (e-mail: tyang35@uncc.edu; wfan7@uncc.edu).
    Digital Object Identifier 10.1109/TITS.2024.3399066

