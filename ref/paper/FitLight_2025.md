# FitLight: Federated Imitation Learning for Plug-and-Play Autonomous Traffic Signal Control 

Yutong Ye<br>East China Normal University<br>Shanghai, China<br>ytye@stu.ecnu.edu.cn

Yingbo Zhou<br>East China Normal University<br>Shanghai, China<br>52215902009@stu.ecnu.edu.cn

Xiao Du<br>East China Normal University<br>Shanghai, China<br>52265902007@stu.ecnu.edu.cn

Zhusen Liu<br>East China Normal University<br>Shanghai, China<br>52184501023@stu.ecnu.edu.cn

Hao Zhou<br>East China Normal University<br>Shanghai, China<br>hzhou6@kent.edu

Xiang Lian<br>Kent State University<br>Kent, United States<br>xlian@kent.edu

Mingsong Chen<br>East China Normal University<br>Shanghai, China<br>mschen@sei.edu.cn


#### Abstract

Although Reinforcement Learning (RL)-based Traffic Signal Control (TSC) methods have been extensively studied, their practical applications still raise some serious issues such as high learning cost and poor generalizability. This is because the "trial-and-error" training style makes RL agents extremely dependent on the specific traffic environment, which also requires a long convergence time. To address these issues, we propose a novel Federated Imitation Learning (FIL)-based framework for multi-intersection TSC, named FitLight, which allows RL agents to plugand-play for any traffic environment without additional pre-training cost. Unlike existing imitation learning approaches that rely on pre-training RL agents with demonstrations, FitLight allows real-time imitation learning and seamless transition to reinforcement learning. Due to our proposed knowledge-sharing mechanism and novel hybrid pressure-based agent design, RL agents can quickly find a best control policy with only a few episodes. Moreover, for resource-constrained TSC scenarios, FitLight supports model pruning and heterogeneous model aggregation, such that RL agents can work on a micro-controller with merely $16 K B$ RAM and 32KB ROM. Extensive experiments demonstrate that, compared to stateof-the-art methods, FitLight not only provides a superior starting point but also converges to a better final solution on both real-world and synthetic datasets, even under extreme resource limitations.


Index Terms-Autonomous System, Traffic Signal Control, Federated Imitation Learning, Hybrid Pressure

## I. Introduction

With the rapid development of cities and the rapid growth of population, more and more cities are suffering from heavy traffic congestion, resulting in various serious problems, such as economic losses, increasing commuting costs, and environmental pollution. The Traffic Signal Control (TSC) has attracted widespread attention as a promising solution to traffic congestion [1]-[3]. In most real-world applications, the control policies are rule-based (e.g., FixedTime [4], GreenWave [5], SCOOT [6], and SCATS [7]) that follow some predefined rules of traffic plan. To better deal with dynamic traffic scenarios, some adaptive methods have been proposed (e.g., Max-Pressure [8], MaxQueue [9], and SOTL [10]), which control traffic in a heuristic manner. Due to the prosperity of Artificial Intelligence (AI) and Internet of Things (IoT) technologies, using Reinforcement Learning (RL), to control traffic signals has been a promising way.

Although RL-based methods can achieve better control performance, their usage is greatly restricted by the issues of high learning cost and poor generalizability. This is because of the "trial-and-error" learning style of RL agents, which requires the RL agent to make a large number of attempts in a specific traffic environment to gradually learn the control strategy. Worse still, as the size of the road network and the number of RL agents increase, the size of the policy space will also increase exponentially, which will make it extremely difficult to find the optimal control strategy in multi-intersection scenarios and require a lot of training costs. Therefore, how to effectively improve both the training efficiency and generalization ability is becoming a major challenge in the application of RL-based TSC methods.
![](https://cdn.mathpix.com/cropped/00ce60b4-b5f8-4bd9-8ef7-6375a3693320-1.jpg?height=408&width=788&top_left_y=1048&top_left_x=1124)

To tackle this problign, in Framepark. of wét ight prove a novel Federated Imitation Learning (FIL)-based framework named FitLight for efficient and effective multi-intersection TSC, which enables RL agents plug-and-play for different traffic environments without additional pre-training cost. In other words, after obtaining a very high-quality solution in the first episode, FitLight can quickly converge to a better final control strategy. As shown in Figure 1. FitLight is built on a cloud-edge framework consisting of one cloud server and multiple edge nodes (i.e., RL agent and its corresponding intersection). Unlike existing methods that either train RL agents directly within the traffic environment or employ imitation learning over pre-collected data for pre-training, FitLight seamlessly integrates imitation learning into the reinforcement learning process. This integration allows the RL agent to achieve a high-quality initial solution in the first episode due to the supervision of imitation learning. Subsequently, due to our novel hybrid pressure-based agent design, the RL agent seamlessly transitions into the reinforcement learning phase, ultimately converging to an even better control strategy. Moreover, FitLight's support for model pruning and heterogeneous model aggregation ensures that RL agents can be deployed in resource-constrained TSC scenarios. In summary, this paper makes the following four major contributions:

- We propose a novel Federated Imitation Learning (FIL)-based framework that can plug and play for any traffic environment without additional pre-training costs.
- We introduce an imitation learning mechanism combined with a hybrid pressure-based agent design, enabling real-time imitation learning and smooth transitions to reinforcement learning,

allowing RL agents to quickly achieve a high-quality solution in the first episode.
- We propose a federated learning-based knowledge sharing mechanism with the support of heterogeneous model aggregation, which improves learning efficiency and enables our FitLight to work in TSC scenarios with extremely limited resources.
- Extensive experiments on various synthetic and real-world datasets show the superiority of our FitLight in terms of average travel time and convergence rate.

## II. Related Work

To improve the performance of TSC, various methods based on RL have been proposed. For example, PressLight [11], CoLight [12], MPLight [13], MetaLight [14], and RTLight [15] performed TSC optimization based on the concept of pressure from the Max Pressure (MP) control theory [8] to design the state and reward. Unlike these methods, IPDALight [16] proposed a new concept named intensity, which investigates both the speed of vehicles and the influence of neighboring intersections. To reflect the fairness of individual vehicles, FairLight [17] and FELight [18] considered the relationship between waiting time and driving time, and the extra waiting time of vehicles, deceptively. To exploit the cooperation among RL agents in the road network, FedLight [19] and RTLight [15] adopt federated reinforcement learning to share knowledge. HiLight [20] cooperatively controls traffic signals to directly optimize average travel time by using hierarchical reinforcement learning. UniLight [21] uses a universal communication form between intersections to implement cooperation. However, the RL agents of these methods are trained from the randomly initialized models, resulting in a long training time before obtaining the final control strategy.

To improve learning efficiency, imitation learning [22]-[25] that makes the RL agent learn from the expert demonstration is a promising way. Currently, imitation learning can be divided into two categories: behavioral cloning [26], [27] and adversarial imitation learning [28]-[30], both of which have been applied in TSC. Specifically, DemoLight [31] is a behavioral cloning-based method that reduces the imitation learning task to a common classification task [32], [33] by minimizing the action difference between the agent strategy and the expert strategy. However, since this method is trained in the single-intersection environment and relies on the pre-collected expert trajectory from the same environment, it cannot be applied to multi-intersection scenarios and is very specific to the training environment. On the other hand, as an adversarial imitation learningbased method, InitLight [34] uses a generative adversarial framework to learn expert's behaviors, where the discriminator iteratively differentiates between pre-collected expert and agent trajectories (generated through real-time agent-environment interactions). Although InitLight can use trajectories from different environments to train RL agents, it still needs a pre-training process to obtain an initial model.

To the best of our knowledge, FitLight is the first federated imitation learning framework for TSC to enable RL agents to plugand-play for any traffic environment without additional pre-training cost, where the RL agent can achieve a high-quality initial solution in the first episode and then converge to an even better final result.

## III. Our FitLight Approach

To make RL agents plug-and-play in different traffic scenarios without pre-training, we design a novel FitLight approach, based on a cloud-edge architecture, where the cloud server is used for knowledge sharing among intersections, and each intersection equips an RL agent and an expert strategy. Figure 2 details the FitLight components and workflow. In our approach, the federated imitation learning framework consists of a cloud server and several edge nodes. The cloud server first dispatches models pruned from a base model to edge nodes, and then shares knowledge among different intersections by aggregating heterogeneous models during the RL training. For each edge node, we deploy an RL agent to monitor traffic dynamics using connected sensors, e.g., cameras, make the traffic signal control decision, and update network parameters. Once capturing the current traffic state $s$, the RL agent will choose one best action $a$ to control traffic lights. Meanwhile, the expert strategy also gives a decision $a_{e}$, which will be stored as the label of the current state for imitation learning. This expert guidance enables the RL agent to quickly identify a high-quality solution. We will give the details of our approach in the following subsections.

## A. Intersection Modeling

The right part of Figure 2 shows an intersection example with three components, i.e., arrival and departure lanes, directed roads, and control phase setting:

- Arrival and Departure Lanes: The intersection consists of a set of arrival lanes $L_{a}=\left\{l_{1}, l_{2}, \cdots, l_{12}\right\}$ and a set of departure lanes $L_{d}=\left\{l_{1}^{\prime}, l_{2}^{\prime}, \cdots, l_{12}^{\prime}\right\}$, where vehicles can enter and exit the intersection, respectively.
- Directed Roads: Based on direction marks at the end of each arrival lane, we define a directed road as $\left(l_{a}, l_{d}\right), l_{a} \in L_{a}, l_{d} \in$ $L_{d}$, where $l_{d}$ is the departure lane indicated by the direction mark on the ground of $l_{a}$. For example, $\left(l_{7}, l_{7}^{\prime}\right)$ and $\left(l_{8}, l_{8}^{\prime}\right)$ are two directed roads.
- Control Phases: According to common sense, the vehicles turning right are not restricted by traffic. Therefore, we design a set of eight feasible control phases $P=\left\{p_{1}, p_{2}, \cdots, p_{8}\right\}$, which are obtained by combining 2 of 8 directed roads and indicate the rights-of-way signaled to vehicles by traffic lights. For example, the intersection on the right side of Figure 2 shows a scenario with control phase $p_{4}$ enabled, where the vehicles on lane $l_{7}$ can turn left to enter lane $l_{7}^{\prime}$ and the vehicles on lane $l_{8}$ can go straight to enter lane $l_{8}^{\prime}$. Note that, the number of control phases is fixed, regardless of the number of lanes.

## B. Hybrid Pressure

Unlike most existing works that utilize pressure from MP control theory to model traffic dynamics, in this paper, we introduce a novel concept of Hybrid Pressure (HP) for the design of RL agents. Specifically, HP considers more dynamics from the individual vehicle level to intersection level rather than only the number of vehicles. Therefore, it can be used for more accurate modeling of RL elements.

Definition 1: (Hybrid Pressure of a Vehicle). The hybrid pressure of a vehicle veh on a lane of an intersection $h p_{v e h}$ is defined as:

$$
h p_{v e h}=\log \left(1+\frac{l_{\max }-d}{l_{\max }}+\frac{v_{\max }-v}{v_{\max }}+\frac{w t_{v e h}}{d t_{v e h}}\right),
$$

where $l_{\text {max }}$ is the lane length, $d$ indicates the distance between the vehicle and the intersection, $v_{\text {max }}$ is the maximum speed of the lane, $v$ is the current speed of the vehicle, $w t_{\text {veh }}$ and $d t_{\text {veh }}$ are the overall waiting time and driving time of the vehicle along its route so far from the time when it entering the traffic network, respectively. Note that we normalize the distance and speed by $l_{\text {max }}$ and $v_{\text {max }}$ to constrain their ranges. Moreover, we use $\log (\cdot)$ to smooth the absolute value of $h_{\text {veh }}$ and plus 1 to make sure $h_{\text {veh }}$ is always greater than 0.

We use the HP of a vehicle to indicate the traffic priority when the vehicle arrives at an intersection. According to Definition 1 we can find that the vehicles with a shorter distance to the intersection, a slower speed, and a longer cumulative waiting time will have higher $h_{\text {veh }}$ value, i.e., have greater priority for the right of way. When

![](https://cdn.mathpix.com/cropped/00ce60b4-b5f8-4bd9-8ef7-6375a3693320-3.jpg?height=477&width=1489&top_left_y=170&top_left_x=316)
Fig. 2. Architecture and workflow of FitLight.

waiting at some intersection, the waiting time of a vehicle increases cumulatively, which results in an increase in the corresponding lane HP value. Along with the increasing lane HP values, the vehicles on some feeder roads can move eventually. Due to the elegant combination of individual vehicles' features, HP can more accurately reflect the traffic dynamics.

Definition 2: (Hybrid Pressure of a Directed Road). The hybrid pressure of a directed road $\left(l_{a}, l_{d}\right)$ is defined as the difference in hybrid pressure between the arrival and departure lanes, where a lane's hybrid pressure is the sum of all vehicles' HP on that lane.

$$
h p_{\left(l_{a}, l_{d}\right)}=\sum_{v e h \in l_{a}} h p_{v e h}-\sum_{v e h \in l_{d}} h p_{v e h} .
$$

To denote the hybrid pressure of all the vehicles on a lane, Definition 2 defines the HP of a directed road $\left(l_{a}, l_{d}\right)$. Since the hybrid pressure of a lane is in a summation form, it implicitly reflects the number of vehicles on on both $l_{a}$ and $l_{d}$. Therefore, $h p_{\left(l_{a}, l_{d}\right)}$ not only reflects the status of individual vehicles but also captures the imbalance in traffic conditions between the upstream and downstream lanes. In our approach, the TSC controller tends to allow the directed road with higher HP values to move first.

Definition 3: (Hybrid Pressure of an Intersection). The hybrid pressure of an intersection $I$ equals the difference between the arrival and departure lanes' HP values, i.e.,

$$
h p_{I}=\sum_{l \in L_{a}} h p_{l}-\sum_{l \in L_{d}} h p_{l},
$$

Definition 3 presents how to calculate the FI for an intersection, which can be used to evaluate the overall traffic pressure faced by the intersection. From this definition, we can find that the hybrid pressure of the intersection can approximately reflect the imbalance of upstream and downstream traffic status at the intersection. Therefore, similar to the MP control theory, if the HP of the intersection can be controlled at a low level, the throughput of vehicles crossing this intersection will be maximized.

## C. Edge Node Design

In our approach, the traffic lights of each edge node are controlled by a Proximal Policy Optimization (PPO) [35] agent. Unlike most existing works that directly train the agent by reinforcement learning, we deploy an expert algorithm to guide the agent for efficient convergence by imitation learning, which can make the RL agent find a high-quality solution in the first episode.
Expert Algorithm. Based on the concept of hybrid pressure, we design a simple but effective control heuristic named MaxHP, which greedily selects the control phase with the maximum HP values. Similar to the classic MP-based heuristic control method MaxPressure [8], by allowing vehicles in the lane with the largest HP value to pass, MaxHP can reduce the HP value of the intersection.

Agent Design. In this paper, we design the key elements of the PPO agent by using the proposed HP concept, i.e.,

- State: State is the information of the intersection captured by the agent as its own observation for phase selection. Take the standard intersection in Figure 2 as an example, the state includes the HP of all directed lanes (i.e., $h p_{l_{1}, l_{1}^{\prime}}, h p_{l_{2}, l_{2}^{\prime}}, \cdots, h p_{l_{12}, l_{12}^{\prime}}$ and the current control phase (i.e., $p_{4}$ ).
- Action: Based on the observed current traffic state, the PPO agent needs to choose one best control phase to maximize the throughput of the intersection. For the intersection example in Figure 2 the PPO agent has 8 permissible control phases (i.e., $\left.p_{1}, \cdots, p_{8}\right)$.
- Reward: Once an action is completed, the environment will return a reward to the agent. The reward mechanism plays an important role in the RL learning process. It is required that a higher reward needs to imply a better action choice. As mentioned in Definition 3 to encourage the agent to maximize the throughput of the intersection by minimizing the hybrid pressure of the intersection $h p_{I}$, in this paper, we define the reward as $r=-h p_{I}$.

A PPO agent consists of two trainable networks, i.e., Actor $\theta_{A}$ and Critic $\theta_{C}$, where $\theta$ is the model parameter. The Actor model is responsible for learning the policy, and determining which action to take given the current state. The Critic model, on the other hand, serves as a value estimator, assessing whether the action selected by the Actor will lead to an improved state in the traffic environment. Therefore, the feedback from the Critic model can also be used to optimize the Actor model. In this paper, since we also utilize imitation learning to guide the agent training, as shown in the right part of Figure 2 there are two loss functions from reinforcement learning $L_{R}$ and imitation learning $L_{I}$. To calculate these loss values for optimizations, a mini-batch of trajectory samples is collected from the agent trajectory memory, where each sample is a quintuple $\left\langle s, a, a_{e}, r, s^{\prime}\right\rangle$.
First, the reinforcement learning loss $L_{R}$ includes the losses of both the Critic model $L_{C}$ and the Actor model $L_{A}$. Note that, the reinforcement learning of PPO requires that trajectory samples in a mini-batch be continuous.

Critic Model. We optimize the Critic model by:

$$
L_{C}=\mathbb{E}\left[\left|\theta_{C}\left(s_{t}\right)_{\text {target }}-\theta_{C}\left(s_{t}\right)\right|\right],
$$

where $\mathbb{E}$ is an operator to calculate the empirical average over a mini-batch of samples, and $\theta_{C}\left(s_{t}\right)_{\text {target }}$ can be calculated as $\theta_{C}\left(s_{t}\right)_{\text {target }}=r_{t+1}+\gamma \cdot C\left(s_{t+1}\right)$ by using the Temporal-Difference (TD) algorithm [36] to estimate the target value.
Actor Model. As a policy gradient-based RL algorithm, the objective of the Actor model is formulated as follows:

$$
L_{A}=\mathbb{E}\left[\min \left(R_{t}, \operatorname{clip}\left(R_{t}, 1-\sigma, 1+\sigma\right)\right) A_{t}\right],
$$

where $R_{t}=\frac{\theta_{A}\left(a_{t} \mid s_{t}\right)}{\theta_{A}^{\text {old }}\left(a_{t} \mid s_{t}\right)}$ is the importance sampling that obtains the expectation of samples under the new Actor model $\theta_{A}$ we need to update, $A_{t}$ is an estimated value of the advantage function at time step $t$, and $\sigma$ is the clipping parameter that restricts the upper/lower bounds in the $\operatorname{clip}(\cdot)$ function to stabilize the updating process. Note that, the samples are gathered from an old Actor model $\theta_{A}^{\text {old }}$. The advantage function $A_{t}$ is computed with the Generalized Advantage Estimator (GAE) [37] as follows:

$$
\begin{aligned}
A_{t}= & \delta_{t}+(\gamma \lambda) \delta_{t+1}+(\gamma \lambda)^{2} \delta_{t+2} \\
& +\cdots+(\gamma \lambda)^{|B|-t+1} \delta_{|B|-1}
\end{aligned}
$$

where $\gamma \in[0,1]$ is the discount factor of future rewards, $\lambda \in[0,1]$ is the GAE parameter, $|B|$ is the batch size of the sampled mini-batch, and $\delta_{t}=r_{t}+\gamma \theta_{C}\left(s_{t+1}\right)-\theta_{C}\left(s_{t}\right)$.

Moreover, the Actor model also has a loss from imitation learning, which is used to guide the agent's behavior.

Imitation Learning. In our approach, we use MaxHP as the expert algorithm to label the state $s$ by selecting the corresponding action $a_{e}$. This labeling process enables us to apply supervised learning to minimize the discrepancy between the Actor's actions and the expert's actions. Since the control phases are discrete actions, we employ the cross-entropy loss function [38], [39] to handle this multi-class classification task:

$$
L_{I}=-\sum_{i=1}^{|P|} a_{e_{i}} \log \left(a_{i}\right),
$$

where $|P|$ is the number of classes (control phases), $a_{e_{i}}$ is the indicator variable of the label (i.e., the action chosen by the expert algorithm) that is encoded by a one-hot vector, $a_{i}$ is the prediction probability of the $i$-th action given by the Actor model.

Finally, considering the balance of exploitation and exploration for the RL agent training, we use a balance factor $\alpha$ to adjust the weighting of different losses:

$$
L=\alpha\left(L_{C}+L_{A}\right)+(1-\alpha) L_{I},
$$

where $\alpha$ increases with the number of training episodes, facilitating a gradual transition from imitation learning to reinforcement learning.

## D. Cloud Server Design

In our approach, we use a cloud server to coordinate the training process among RL agents at different intersections. Specifically, for real traffic environments with extremely limited resources, the cloud server first sends pruned initial models that meet the requirements to each intersection. During the training process, the cloud server facilitates the knowledge sharing, by aggregating gradient information from these heterogeneous models, enabling effective collaboration among agents at different intersections.
a) Model Pruning.: To meet resource requirements, we employ structured pruning at initialization. This technique leverages the concept that a randomly initialized dense network contains a subnetwork (referred to as a "winning ticket") capable of achieving performance comparable to the original dense network [40], [41]. Specifically, for a dense network with parameters $\theta$, network pruning results in a new model $\theta \odot M$, where $M=\{0,1\}^{|\theta|}$ is a binary mask used for the pruning, and ⊙ denotes the Hadamard product (elementwise multiplication). In our approach, we generate multiple Actor and Critic subnetworks for each intersection, applying a fixed set of pruning ratios to different network layers. As illustrated in the left part of Figure 2. we create three pruned submodels from the base model for different intersections. In these submodels, lighter colors indicate pruned neurons, while darker colors represent retained neurons.

```
Algorithm 1 Training Procedure of FitLight
Input: i) episodes \(S\); ii) episode steps \(T\); iii) trajectory memory \(M_{T}\); iv) Actor model
\(\theta_{A}\); v) Critic model \(\theta_{C}\); vi) expert \(E\); vii) batch size \(B\).
Output: i) \(\theta_{C}\); ii) \(\theta_{A}\).
    receive the network structures from the cloud server;
    randomly initialize \(\theta_{A}\) and \(\theta_{C}\);
    for episode \(=1,2, \cdots, S\) do
        for step \(=1,2, \cdots, T\) do
            obtain the current traffic state \(s\) of the intersection;
            choose the action \(a\) based on \(s\);
            obtain the expert behavior \(a_{e}\) from \(E\);
            execute action \(a\) at the intersection;
            observe the next state \(s^{\prime}\) of the intersection;
            store the trajectory \(\left\langle s, a, a_{e}, r, s^{\prime}\right\rangle\) in \(M_{T}\);
            if \(\operatorname{Size}\left(M_{T}\right) \geq B\) then
                sample a mini-batch \(b\) of size \(B\) from \(M_{T}\);
                compute \(L_{C}\) by Equation 4.
                compute \(L_{A}\) by Equation 5
                compute \(L_{I}\) by Equation 7
                compute \(L\) by Equation 8
                update model parameters \(\theta_{C}\) and \(\theta_{A}\);
                upload the gradient \(\nabla L\) to the cloud server for aggregation by Equation 9.
                receive \(\overline{\nabla L}\) from the cloud server to update model parameters \(\theta_{C}\) and
                \(\theta_{A}\);
            end if
        end for
    end for
    return trained models \(\theta_{C}\) and \(\theta_{A}\);
```

b) Knowledge Sharing.: As a specialized form of supervised learning, imitation learning also requires a substantial number of samples to train RL agents effectively. To enhance learning efficiency and maximize the use of trajectory samples, we introduce a knowledgesharing mechanism that aggregates gradients from heterogeneous submodels. Specifically, since the submodels for each intersection are derived from the same base model, we aggregate their gradients using a weighted average operation as follows:

$$
\overline{\nabla L}=\frac{\sum_{i=1}^{N} \nabla L_{i}}{\sum_{i=1}^{N} M_{i}},
$$

where $N$ is the number of intersections, $\nabla L_{i}$ and $M_{i}$ represent the gradient of the loss function and the binary mask from the $i$ th intersection's submodel, respectively.

As shown in the left part of Figure 2 each colored neural network represents different agents' subnetworks, where the generated subnetworks share some subsets of parameters across multiple agents. In the aggregated model, each neuron is colored with the colors of agents who share the corresponding neuron.

## E. FitLight Implementation

Algorithm 1 details the training process of a FitLight agent. In lines 1-2, the agent is initialized with the pruned structure. Lines 5-10 show the interaction between the agent and the intersection, where the exact algorithm gives the label $a_{e}$ for the current state $s$. When the agent stores enough trajectory samples, lines 12-16 update the parameters of the PPO agent by using the local loss. Lines 18-19 show our knowledge-sharing mechanism, where the cloud server collects the gradient from all intersections and then dispatches the aggregated gradient to them for parameter update.

## IV. Performance Evaluation

To evaluate the effectiveness of our approach, we conduct experiments on a Ubuntu server equipped with an Intel Core i9-12900K CPU, 128GB memory, and NVIDIA RTX 3090 GPU. We implement our FitLight approach on an open-source traffic simulator, Cityflow [42], by using Python. During the simulation of traffic scenarios, similar to prior work [11], [19], [34], we set the phase duration to 10

TABLE I
Comparison of average travel time.
| Type | Method | Average Travel Time (seconds) |  |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | Synthetic Dataset |  |  |  | Real-world Dataset |  |  |  |  |
|  |  | Syn1 | Syn2 | Syn3 | Syn4 | Hangzhou1 | Hangzhou2 | Jinan1 | Jinan2 | Jinan3 |
| Non-RL | FixedTime | 380.35 | 453.73 | 534.47 | 606.52 | 525.28 | 537.82 | 444.84 | 378.41 | 403.22 |
|  | MaxPressure | 122.68 | 162.32 | 245.26 | 310.37 | 404.67 | 456.11 | 373.76 | 371.24 | 356.30 |
|  | MaxHP | 122.98 | 159.72 | 211.72 | 267.38 | 362.34 | 419.82 | 330.00 | 330.04 | 320.77 |
| RL | PressLight | 108.23 | 145.43 | 186.28 | 260.41 | 351.55 | 425.61 | 305.21 | 302.56 | 294.08 |
|  | A2C | 117.60 | 133.65 | 236.58 | 433.85 | 339.24 | 416.08 | 375.12 | 322.92 | 288.92 |
|  | FedLight | 108.71 | 136.45 | 172.45 | 217.58 | 341.94 | 410.40 | 290.38 | 290.58 | 278.69 |
|  | PPO | 105.86 | 138.11 | 204.76 | 314.84 | 358.66 | 421.89 | 321.37 | 304.66 | 286.43 |
|  | InitLight | 102.86 | 126.44 | 172.36 | 237.52 | 333.80 | 374.60 | 297.58 | 293.81 | 284.24 |
|  | FairLight | 96.49 | 121.67 | 156.55 | 198.52 | 316.28 | 365.20 | 262.55 | 257.38 | 250.69 |
|  | IPDALight | 89.66 | 110.00 | 146.34 | 182.72 | 299.37 | 403.18 | 264.31 | 256.89 | 253.41 |
|  | FairLight(c) | 98.36 | 132.48 | 193.20 | 228.59 | 314.38 | 383.38 | 281.71 | 277.09 | 270.45 |
|  | IPDALight(c) | 97.26 | 121.78 | 161.18 | 205.31 | 310.30 | 392.15 | 272.67 | 270.59 | 263.20 |
|  | FitLight(p) | 96.13 | 123.62 | 160.23 | 213.52 | 339.15 | 441.40 | 317.18 | 301.83 | 287.60 |
|  | FitLight(mp) | 90.41 | 112.98 | 149.05 | 189.40 | 306.39 | 378.84 | 261.82 | 261.50 | 253.83 |
|  | FitLight | 91.06 | 113.57 | 150.83 | 189.72 | 306.44 | 378.00 | 260.84 | 260.96 | 253.64 |


seconds. In FitLight, the base model of the PPO agent contains two neural networks, i.e., the Actor model with three layers (containing 13, 32, and 8 neurons) and the Critic model with three layers (containing 13, 32, and 1 neurons). We use the Adam optimizer for parameter updating and set the learning rate $\eta$ of Actor and Critic models to 0.0005 and 0.001, respectively. By default, we set the discount factor $\gamma$ to 0.99, the GAE parameter $\lambda$ is set to 0.95, the batch size $N$ of the data sampled for training to 5, the clipping parameter $\epsilon$ to 0.2, and the balance factor $\alpha$ to 0.001× $\#$ of episode.

We design comprehensive experiments to answer the following four research questions:

RQ1 (Effectiveness): Can FitLight explore a better TSC strategy starting from imitation learning?

RQ2 (Efficiency and Generalizability): Can FitLight be plugand-played in any traffic environment?

RQ3 (Benefits): Why can FitLight improve the learning performance and generalizability of RL models?

RQ4 (Applicability): Can FitLight be deployed in real-world embedded scenarios with extremely limited resources?
a) Baselines.: Since we set the duration of the control phase to a constant value of $10 s$, for a fair comparison, we chose eight representative baseline methods with constant duration, including three Non-RL methods and five RL-based methods as follows: i) FixedTime [4]; ii) MaxPressure [8]; iii) MaxHP, our proposed expert algorithm; iv) PressLight [11]; v) A2C [19]; vi) FedLight [19]; vii) PPO [35], and; viii) InitLight [34]. On the other hand, to further evaluate the performance of our approach, we also conduct two state-of-the-art dynamic duration-based methods for comparison: i) FairLight [17], and; ii) IPDALight [16]. Moreover, to validate the effectiveness of our proposed approach, we compare with four ablation methods as follows: i) FairLight(c) [17], a constant duration version of FairLight; ii) IPDALight(c) [16], a constant duration version of IPDALight; iii) FitLight(p), a pressure-based method that replaces the hybrid pressure in the sate representation and reward design of FitLight with pressure, and; iv) FitLight(mp), the light version of the FitLight model pruning. For FitLight(mp), to meet the extremely resource-constrained requirements of [43] (i.e., a microcontroller with merely $16 K B$ RAM and $32 K B$ ROM), we set the pruning rate of each layer of the model to 0.2, 0.4, and 0.6, respectively. Under this setting, the memory cost of each PPO agent is only $14.83 K B$.
b) Datasets.: We consider nine public multi-intersection datasets provided by [44]. For all datasets, each intersection of all the road networks has four incoming roads and four outgoing roads, where each road has three lanes, i.e., turning left, going straight, and turning right. The details of the datasets are as follows:

- Synthetic datasets: Four synthetic datasets, Syn1-4, contain 1 × 3, 2 × 2, 3 × 3, and 4 × 4 intersections, respectively. The vehicle arrival rates are modeled using a Gaussian distribution, with an average rate of 500 vehicles per hour for each entry lane.
- Real-world datasets: Five real-world datasets (i.e., Hangzhou1, 2, and Jinan1-3) were collected using cameras deployed in the Gudang sub-district of Hangzhou and the Dongfeng sub-district of Jinan. Each dataset from Hangzhou contains 16 intersections arranged in a 4 × 4 grid, while each dataset from Jinan includes 12 intersections arranged in a 3 × 4 grid.

A. Results of the Control Performance (RQ1)

To answer RQ1, we compared FitLight against the fourteen baseline methods, in terms of average travel time, where we trained all RL-based methods using 200 episodes. Table I shows experimental results for different control methods. For each dataset, the TSC methods with the best or second-best performance are highlighted in bold. From this table, MaxHP can achieve a shorter average travel time than MaxPressure and competitive results compared with some RL-based methods, especially for larger datasets. These results show the effectiveness of our proposed hybrid pressure and illustrate the reason why we chose MaxHP as the expert algorithm. In this table, FitLight can outperform all constant duration methods. This is because, due to our proposed knowledge sharing mechanism, FitLight enables RL agents to jointly explore the optimal control strategy. On the other hand, due to the full use of duration, dynamic duration methods are significantly better than constant methods. However, our FitLight methods can still achieve a similar level with these two dynamic duration methods, where the biggest gap is only 3.51\%. Compared with the original uncompressed model, the perfomance decrease of FitLight(mp) is negligible, showing the practicality of our model pruning approach.
B. Results of the Convergence (RQ2)

To evaluate the efficiency and the generalization ability of FitLight, Figure 3 evaluates the convergence performance of the RL-based methods on the nine datasets. Compared to all baseline methods, our FitLight method achieves almost the lowest average travel time at the beginning of RL training for all the datasets with much fewer fluctuations. This is because our proposed knowledge sharing mechanism enables RL agents to perform effective imitation learning with only very few trajectory samples. In addition, although InitLight uses a pre-trained model that can also perform well at the beginning and converge fast, our FitLight can always achieve the lowest average travel time for all datasets eventually. This result shows that due to a

TABLE II
Comparison of convergence performance for different TSC methods.
| Method | Average Travel Time (seconds) / Start Episode \# of Converge (\#) |  |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Synthetic Dataset |  |  |  | Real-world Dataset |  |  |  |  |
|  | Syn1 | Syn2 | Syn3 | Syn4 | Hangzhou1 | Hangzhou2 | Jinan1 | Jinan2 | Jinan3 |
| PressLight | 487.54 (79) | 532.26 (123) | 759.62 (142) | 781.93 (157) | 472.46 (80) | 521.24 (61) | 541.44 (75) | 512.36 (76) | 543.18 (82) |
| A2C | 871.73 (95) | 1306.89 (165) | 1032.85 (N/A) | 1315.05 (N/A) | 1241.92 (122) | 765.53 (65) | 1298.90 (N/A) | 1207.52 (105) | 1224.99 (133) |
| FedLight | 916.81 (53) | 1175.63 (111) | 1309.26 (133) | 1357.66 (59) | 1009.92 (48) | 807.72 (52) | 1152.66 (47) | 1213.16 (110) | 1229.11 (70) |
| PPO | 873.82 (83) | 1056.83 (165) | 1127.96 (145) | 1297.66 (N/A) | 813.43 (111) | 694.34 (100) | 972.88 (110) | 1031.68 (89) | 869.87 (80) |
| InitialLight | 115.73 (1) | 164.63 (2) | 202.51 (2) | 262.45 (5) | 330.78 (1) | 387.06 (1) | 300.42 (1) | 294.18 (1) | 288.42 (1) |
| FairLight | 530.37 (30) | 686.65 (39) | 876.40 (76) | 979.99 (58) | 517.50 (11) | 512.99 (11) | 703.27 (18) | 677.06 (16) | 588.71 (14) |
| IPDALight | 228.7 (3) | 237.61 (3) | 415.12 (14) | 420.39 (3) | 345.61 (2) | 419.51 (23) | 358.12 (10) | 299.72 (2) | 313.30 (2) |
| FairLight(c) | 609.42 (92) | 774.53 (167) | 1003.88 (N/A) | 1030.18 (N/A) | 721.58 (35) | 588.67 (29) | 757.77 (103) | 691.84 (99) | 687.28 (92) |
| IPDALight(c) | 592.45 (13) | 819.53 (14) | 979.09 (11) | 951.04 (11) | 558.56 (3) | 533.64 (12) | 711.45 (3) | 634.07 (3) | 672.85 (12) |
| FitLight(p) | 173.23 (4) | 275.91 (6) | 475.40 (7) | 630.18 (8) | 369.91 (8) | 423.10 (1) | 382.60 (6) | 357.85 (6) | 363.30 (7) |
| FitLight(mp) | 104.74 (1) | 136.94 (2) | 183.86 (2) | 310.18 (2) | 330.88 (2) | 392.23 (1) | 281.88 (2) | 282.30 (2) | 274.37 (2) |
| FitLight | 99.21 (1) | 125.05 (2) | 163.77 (2) | 215.21 (2) | 321.58 (1) | 387.98 (1) | 272.97 (2) | 274.22 (1) | 267.41 (1) |


![](https://cdn.mathpix.com/cropped/00ce60b4-b5f8-4bd9-8ef7-6375a3693320-6.jpg?height=672&width=771&top_left_y=683&top_left_x=219)
Fig. 3. Comparison of convergence rates.

better initial solution obtained by imitation learning, the subsequent reinforcement learning process of FitLight enables RL agents to explore a better final result, which confirms the seamless transition between imitation learning and reinforcement learning of our method. Note that, for all the evaluated datasets, FitLight can converge within 2 episodes, significantly faster than most baseline methods. The above facts evidently reveal the efficiency and the generalizability of our FitLight approach.

To further illustrate the advantages of FitLight, Table II provides the detailed convergence information for different RL-based methods, focusing on jumpstart performance (i.e., average travel time during the first episode) and the episode at which the convergence begins, where the best and the second-best results are highlighted in bold. Here, the criterion for the convergence is based on the method described in [16]. From this table, we can find that FitLight achieves the best jumpstart performance on all datasets and the fastest convergence on most datasets. Due to the pre-trained initial model, InitLight can converge faster on some datasets (e.g., Hangzhou1 and Jinan1-3). However, the gap is only 1 episode, and FitLight can achieve better control performance without any pre-training. Note that due to the model pruning, although the jumpstart performance of the pruned FitLight(mp) model has slightly decreased, it can still converge to a final result that is similar to the unpruned version. These results demonstrate the plug-and-play capability of our FitLight approach for arbitrary traffic scenarios.

## C. Quality of the Reward Function (RQ3)

In this paper, we use the newly proposed concept of hybrid pressure to represent the state and design the reward of the RL agent, which

![](https://cdn.mathpix.com/cropped/00ce60b4-b5f8-4bd9-8ef7-6375a3693320-6.jpg?height=589&width=782&top_left_y=692&top_left_x=1130)
Fig. 4. Comparison of average travel time and reward.

makes the agent take more traffic dynamics of individual vehicles into account. To justify our hybrid pressure design and understand why FitLight can plug and play for any datasets, as shown in Figure 4. we compare the average travel time and the average reward of each episode on different datasets. From this figure, we observe that the average travel time is closely correlated with absolute values of the average reward (i.e., the average HP of intersections). These results support the effectiveness of our HP-based agent design in reducing the average travel time of vehicles. Moreover, the smooth change of rewards during training also confirms that our FitLight method supports a smooth transition from imitation learning to reinforcement learning. Thus, our FitLight can improve both the control performance and the generalization ability of RL agents.

## D. Results of the Deployment Cost (RQ4)

To analyze the deployment cost of FitLight, we built a cloudedge simulation platform consisting of the server mentioned above and 16 Raspberry Pi 4B boards (with ARM Cortex-A72 CPU and 2G RAM), where we deploy a FitLight agent on each Raspberry Pi board to simulate real-world intersection scenario. For memory cost, as mentioned above, due to the model pruning, the model size of each agent is only $14.83 K B$. which can be deployed on most resource-constrained embedded systems. For computation cost, the agent only needs $0.05 m s$ to make a control decision of phase selection. Within an autonomous TSC system, the agent also needs to update its model parameters after collecting some trajectory data. In our approach, an agent takes 5 samples from its trajectory memory at a time for model update, which costs around $51.67 m s$. Compared with the 10-second signal phase duration, this inference and training costs can meet the real-time requirements of embedded devices in most real-world scenarios. On the other hand, since FitLight includes
a federated learning-based knowledge-sharing mechanism, we also evaluate the communication cost of our approach. In the experiment, we set the phase duration of traffic lights to 10 seconds, which means that every 10 seconds, the agent of an intersection needs to interact with its traffic environment and store a trajectory sample. Once the agent collects a batch of 5 new samples, it will use these samples to calculate and share the gradient. In other words, every 50 seconds, each edge device needs to send and receive $14.83 K B$ gradients, respectively. This communication cost is tolerable for most IoT devices, since in each hour, one device only has a communication overhead of $2.09 M B$.

## V. Conclusion

Due to trial-and-error attempts during the training process, existing RL-based TSC methods suffer from the problem of high learning costs and poor generalizability. To address this problem, in this paper, we propose a novel FIL-based approach named FitLight, which enables RL agents to be plug-and-play for any traffic scenarios. Based on the proposed federated imitation learning frameworks and hybrid pressure-based agent design, our FitLight agent can smoothly transition from imitation learning to reinforcement learning. Therefore, the RL agent can quickly find a high-quality initial solution and then find a better final control strategy. Experimental results on various well-known benchmarks show that, compared with the state-of-theart RL-based TSC methods, FitLight can not only converge faster to competitive results, but also exhibit stronger robustness in different traffic scenarios. Especially, our approach can achieve near-optimal performance in the first episode.

## References

[1] Q. Chen, Q. Qiu, H. Li, and Q. Wu, "A neuromorphic architecture for anomaly detection in autonomous large-area traffic monitoring," in Proc. of International Conference on Computer-Aided Design (ICCAD), 2013, pp. 202-205.
[2] P. Waszecki, P. Mundhenk, S. Steinhorst, M. Lukasiewycz, R. Karri, and S. Chakraborty, "Automotive electrical and electronic architecture security via distributed in-vehicle traffic monitoring," IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, vol. 36, no. 11, pp. 1790-1803, 2017.
[3] W. Chang, D. Roy, S. Zhao, A. Annaswamy, and S. Chakraborty, "Cpsoriented modeling and control of traffic signals using adaptive back pressure," in Proc. of Design, Automation and Test in Europe Conference (DATE), 2020, pp. 1686-1691.
[4] P. Koonce and L. Rodegerdts, "Traffic signal timing manual." United States. Federal Highway Administration, Tech. Rep., 2008.
[5] J. Török and J. Kertész, "The green wave model of two-dimensional traffic: Transitions in the flow properties and in the geometry of the traffic jam," Physica A: Statistical Mechanics and its Applications, vol. 231, no. 4, pp. 515-533, 1996.
[6] P. Hunt, D. Robertson, R. Bretherton, and M. C. Royle, "The scoot on-line traffic signal optimization technique," Traffic Engineering \& Control, vol. 23, no. 4, 1982.
[7] L. PR, "Scats: A traffic responsive method of controlling urban traffic control/pr lowrie," Roads and Traffic Authority, 1992.
[8] P. Varaiya, "The max-pressure controller for arbitrary networks of signalized intersections," in Advances in dynamic network modeling in complex transportation systems. Springer, 2013, pp. 27-66.
[9] L. Zhang, Q. Wu, and J. Deng, "Knowledge intensive state design for traffic signal control," arXiv preprint arXiv:2201.00006, 2021.
[10] S.-B. Cools, C. Gershenson, and B. D'Hooghe, "Self-organizing traffic lights: A realistic simulation," in Advances in applied self-organizing systems. Springer, 2013, pp. 45-55.
[11] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proc. of International Conference on Knowledge Discovery \& Data Mining (SIGKDD), 2019, pp. 1290-1298.
[12] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proc. of International Conference on Information \& Knowledge Management (CIKM), 2019, pp. 1913-1922.
[13] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proc. of AAAI Conference on Artificial Intelligence (AAAI), 2020, pp. 3414-3421.
[14] X. Zang, H. Yao, G. Zheng, N. Xu, K. Xu, and Z. Li, "Metalight: Valuebased meta-reinforcement learning for traffic signal control," in Proc. of AAAI Conference on Artificial Intelligence (AAAI), 2020, pp. 1153-1160.
[15] Y. Ye, Z. Ling, Y. Yang, X. Wei, C. Cheng, S. Chen, and M. Chen, "Brief industry paper: Rtlight: Digital twin-based real-time federated traffic signal control," in Proc. of Real-Time Systems Symposium (RTSS). IEEE, 2023, pp. 473-477.
[16] W. Zhao, Y. Ye, J. Ding, T. Wang, T. Wei, and M. Chen, "Ipdalight: Intensity-and phase duration-aware traffic signal control based on reinforcement learning," Journal of Systems Architecture, vol. 123, p. 102374, 2022.
[17] Y. Ye, J. Ding, T. Wang, J. Zhou, X. Wei, and M. Chen, "Fairlight: Fairness-aware autonomous traffic signal control with hierarchical action space," IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 2022.
[18] X. Du, Z. Li, C. Long, Y. Xing, S. Y. Philip, and H. Chen, "Felight: Fairness-aware traffic signal control via sample-efficient reinforcement learning," IEEE Transactions on Knowledge and Data Engineering, vol. 36, no. 9, pp. 4678-4692, 2024.
[19] Y. Ye, W. Zhao, T. Wei, S. Hu, and M. Chen, "Fedlight: Federated reinforcement learning for autonomous multi-intersection traffic signal control," in Proc. of Design Automation Conference (DAC), 2021, pp. 847-852.
[20] B. Xu, Y. Wang, Z. Wang, H. Jia, and Z. Lu, "Hierarchically and cooperatively learning traffic signal control," in Proc. of AAAI Conference on Artificial Intelligence (AAAI), 2021, pp. 669-677.
[21] Q. Jiang, M. Qin, S. Shi, W. Sun, and B. Zheng, "Multi-agent reinforcement learning for traffic signal control through universal communicationmethod," in Proc. of International Joint Conference on Artificial Intelligence (IJCAI), 2022, pp. 3854-3860.
[22] A. Agarwal, N. Jiang, S. M. Kakade, and W. Sun, "Reinforcement learning: Theory and algorithms," CS Dept., UW Seattle, Seattle, WA, USA, Tech. Rep, vol. 32, p. 96, 2019.
[23] B. D. Argall, S. Chernova, M. Veloso, and B. Browning, "A survey of robot learning from demonstration," Robotics and Autonomous Systems, vol. 57, no. 5, pp. 469-483, 2009.
[24] A. Hussein, M. M. Gaber, E. Elyan, and C. Jayne, "Imitation learning: A survey of learning methods," ACM Computing Surveys, vol. 50, no. 2, pp. 1-35, 2017.
[25] T. Osa, J. Pajarinen, G. Neumann, J. A. Bagnell, P. Abbeel, J. Peters et al., "An algorithmic perspective on imitation learning," Foundations and Trends® in Robotics, vol. 7, no. 1-2, pp. 1-179, 2018.
[26] M. Bain and C. Sammut, "A framework for behavioral cloning." in Machine Intelligence 15, 1995, pp. 103-129.
[27] D. A. Pomerleau, "Efficient training of artificial neural networks for autonomous navigation," Neural Computation, vol. 3, no. 1, pp. 88-97, 1991.
[28] P. Abbeel and A. Y. Ng, "Apprenticeship learning via inverse reinforcement learning," in Proc. of International Conference on Machine Learning (ICML), 2004, pp. 1-8.
[29] U. Syed and R. E. Schapire, "A game-theoretic approach to apprenticeship learning," in Proc. of Advances in Neural Information Processing Systems (NeurIPS), 2007, pp. 1-8.
[30] B. D. Ziebart, A. L. Maas, J. A. Bagnell, A. K. Dey et al., "Maximum entropy inverse reinforcement learning." in Proc. of AAAI Conference on Artificial Intelligence (AAAI), 2008, pp. 1433-1438.
[31] Y. Xiong, G. Zheng, K. Xu, and Z. Li, "Learning traffic signal control from demonstrations," in Proc. of International Conference on Information \& Knowledge Management (CIKM), 2019, pp. 2289-2292.
[32] S. Ross and D. Bagnell, "Efficient reductions for imitation learning," in Proc. of International Conference on Artificial Intelligence and Statistics (AISTATS), 2010, pp. 661-668.
[33] U. Syed and R. E. Schapire, "A reduction from apprenticeship learning to classification," in Proc. of Advances in Neural Information Processing Systems (NeurIPS), 2010, pp. 1-9.
[34] Y. Ye, Y. Zhou, J. Ding, T. Wang, M. Chen, and X. Lian, "Initlight: Initial model generation for traffic signal control using adversarial inverse reinforcement learning," in Proc. of International Joint Conference on Artificial Intelligence (IJCAI), 2023, pp. 4949-4958.
[35] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv preprint arXiv:1707.06347, 2017.
[36] G. Tesauro et al., "Temporal difference learning and td-gammon," Communications of the ACM, vol. 38, no. 3, pp. 58-68, 1995.
[37] J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, "Highdimensional continuous control using generalized advantage estimation," Proc. of International Conference on Learning Representations (ICLR), pp. 1-14, 2015.
[38] C. E. Shannon, "A mathematical theory of communication," The Bell system technical journal, vol. 27, no. 3, pp. 379-423, 1948.
[39] Z. Zhang and M. Sabuncu, "Generalized cross entropy loss for training deep neural networks with noisy labels," in Proc. of Advances in Neural Information Processing Systems (NeurIPS), 2018, pp. 1-9.
[40] J. Frankle and M. Carbin, "The lottery ticket hypothesis: Finding sparse, trainable neural networks," in Proc. of International Conference on Learning Representations (ICLR), 2018, pp. 1-42.
[41] W. Kim and Y. Sung, "Parameter sharing with network pruning for scalable multi-agent deep reinforcement learning," in Proc. of International Conference on Autonomous Agents and Multiagent Systems (AAMAS), 2023, pp. 1942-1950.
[42] H. Zhang, S. Feng, C. Liu, Y. Ding, Y. Zhu, Z. Zhou, W. Zhang, Y. Yu, H. Jin, and Z. Li, "Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario," in Proc. of World Wide Web Conference (WWW), 2019, pp. 3620-3624.
[43] D. Xing, Q. Zheng, Q. Liu, and G. Pan, "Tinylight: Adaptive traffic signal control on devices with extremely limited resources," in Proc. of International Joint Conference on Artificial Intelligence (IJCAI), 2022, pp. 3999-4005.
[44] H. Wei, G. Zheng, V. Gayah, and Z. Li, "A survey on traffic signal control methods," arXiv preprint arXiv:1904.08117, 2019.
