# Adaptive Traffic Signal Control: Deep Reinforcement Learning Algorithm with Experience Replay and Target Network 

Juntao Gao, Yulong Shen, Jia Liu, Minoru Ito and Norio Shiratori


#### Abstract

Adaptive traffic signal control, which adjusts traffic signal timing according to real-time traffic, has been shown to be an effective method to reduce traffic congestion. Available works on adaptive traffic signal control make responsive traffic signal control decisions based on human-crafted features (e.g. vehicle queue length). However, human-crafted features are abstractions of raw traffic data (e.g., position and speed of vehicles), which ignore some useful traffic information and lead to suboptimal traffic signal controls. In this paper, we propose a deep reinforcement learning algorithm that automatically extracts all useful features (machine-crafted features) from raw real-time traffic data and learns the optimal policy for adaptive traffic signal control. To improve algorithm stability, we adopt experience replay and target network mechanisms. Simulation results show that our algorithm reduces vehicle delay by up to 47\% and 86\% when compared to another two popular traffic signal control algorithms, longest queue first algorithm and fixed time control algorithm, respectively.


## I. Introduction

Traffic congestion has led to some serious social problems: long travelling time, fuel consumption, air pollution, etc [1], [2]. Factors responsible for traffic congestion include: proliferation of vehicles, inadequate traffic infrastructure and inefficient traffic signal control. However, we cannot stop people from buying vehicles and building new traffic infrastructure is of high cost. The relatively easy solution is to improve efficiency of traffic signal control. Fixed-time traffic signal control is common in use, where traffic signal timing at an intersection is predetermined and optimized offline based on history traffic data (not real-time traffic demands). However, traffic demands may change from time to time, making predetermined settings of traffic signal timing out of date. Therefore, fixed-time traffic signal control cannot adapt to dynamic and bursty traffic demands, resulting in traffic congestion.

In contrast, adaptive traffic signal control, which adjusts traffic signal timing according to real-time traffic demand, has been shown to be an effective method to reduce traffic congestion [3]-[8]. For example, Zaidi et al. [3] and Gregoire et al. [4] proposed adaptive traffic signal control algorithms based on back-pressure method, which is similar to pushing water (here vehicles) to flow through a network of pipes

[^0](roads) by pressure gradients (the number of queued vehicles) [9]. Authors in [5]-[8] proposed to use reinforcement learning method to adaptively control traffic signals, where they modelled the control problem as a Markov decision process [10]. However, all these works make responsive traffic signal control decisions based on human-crafted features, such as vehicle queue length and average vehicle delay. Human-crafted features are abstractions of raw traffic data (e.g., position and speed of vehicles), which ignore some useful traffic information and lead to suboptimal traffic signal controls. For example, vehicle queue length does not consider vehicles that are not in queue but will come soon, which is also useful information for controlling traffic signals; average vehicle delay only reflects history traffic data not real-time traffic demand.

In this paper, instead of using human-crafted features, we propose a deep reinforcement learning algorithm that automatically extracts all features (machine-crafted features) useful for adaptive traffic signal control from raw real-time traffic data and learns the optimal traffic signal control policy. Specifically, we model the control problem as a reinforcement learning problem [10]. Then, we use deep convolutional neural network to extract useful features from raw real-time traffic data (i.e., vehicle position, speed and traffic signal state) and output the optimal traffic signal control decision. A well-known problem with deep reinforcement learning is that the algorithm may be unstable or even diverge in decision making [11]. To improve algorithm stability, we adopt two methods proposed in [11]: experience replay and target network (see details in Section III).

The rest of this paper is organized as follows. In Section II, we introduce intersection model and define reinforcement learning components: intersection state, agent action, reward and agent goal. In Section III, we present details of our proposed deep reinforcement learning algorithm for traffic signal control. In Section IV, we verify our algorithm by simulations and compare its performance to popular traffic signal control algorithms. In Section V, we review related work on adopting deep reinforcement learning for traffic signal control and their limitations and conclude the whole paper in Section VI.

## II. System Model and Problem Formulation

In this section, we first introduce intersection model and then formulate traffic signal control problem as a reinforcement learning problem.

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-02.jpg?height=653&width=784&top_left_y=189&top_left_x=213)
Fig. 1. A four-way intersection.

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-02.jpg?height=625&width=836&top_left_y=956&top_left_x=187)
Fig. 2. Reinforcement learning agent for traffic signal control.

Consider a four-way intersection in Fig.1, where each road consists of four lanes. For each road, the innermost lane (referred to as $L_{0}$ ) is for vehicles turning left, the middle two lanes ( $L_{1}$ and $L_{2}$ ) are for vehicles going straight and the outermost lane $\left(L_{3}\right)$ is for vehicles going straight or turning right. Vehicles at this intersection run under control of traffic signals: green lights mean vehicles can go through the intersection, however vehicles at left-turn waiting area should let vehicles going straight pass first; yellow lights mean lights are about to turn red and vehicles should stop if it is safe to do so; red lights mean vehicles must stop. For example, green lights for west-east traffic are turned on in Fig. 1.

We formulate traffic signal control problem as a reinforcement learning problem shown in Fig. 2 [10], where an agent interacts with the intersection at discrete time steps, $t=0,1,2, \cdots$, and the goal of the agent is to reduce vehicle staying time at this intersection in the long run, thus alleviating traffic congestion. Specifically, such an agent first observes intersection state $S_{t}$ (defined later) at the beginning of time step $t$, then selects and actuates traffic signals $A_{t}$. After vehicles move under actuated traffic signals, intersection

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-02.jpg?height=531&width=831&top_left_y=191&top_left_x=1102)
Fig. 3. (a) snapshot of traffic at road 0. (b) matrix of vehicle position. (c) matrix of normalized vehicle speed.

state changes to a new state $S_{t+1}$. The agent also gets reward $R_{t}$ (defined later) at the end of time step $t$ as a consequence of its decision on selecting traffic signals. Such reward serves as a signal guiding the agent to achieve its goal. In time sequence, the agent interacts with the intersection as $\cdots, S_{t}, A_{t}, R_{t}, S_{t+1}, A_{t+1} \cdots$. Next, we define intersection state $S_{t}$, agent action $A_{t}$ and reward $R_{t}$, respectively.

Intersection State: Intersection information needed by the agent to control traffic signals includes vehicle position, vehicle speed at each road and traffic signal state. To easily represent information of vehicle position and vehicle speed (following methods in [12]), we divide lane segment of length $l$, starting from stop line, into discrete cells of length $c$ for each road $i=0,1,2,3$ as illustrated in Fig. 3. We then collect vehicle position and speed information of road $i$ into two matrices: matrix of vehicle position $\mathbf{P}_{i}$ and matrix of vehicle speed $\mathbf{V}_{i}$. If a vehicle is present at one cell, the corresponding entry of matrix $\mathbf{P}_{i}$ is set to 1 . The vehicle speed, normalized by road speed limit, is recorded at the corresponding entry of matrix $\mathbf{V}_{i}$. The matrix P of vehicle position for all roads of the intersection is then given by

$$
\mathbf{P}=\left[\begin{array}{l}
\mathbf{P}_{0} \\
\mathbf{P}_{2} \\
\mathbf{P}_{1} \\
\mathbf{P}_{3}
\end{array}\right]
$$

Similarly, the matrix $\mathbf{V}$ of vehicle speed for all roads of the intersection is given by

$$
\mathbf{V}=\left[\begin{array}{l}
\mathbf{V}_{0} \\
\mathbf{V}_{2} \\
\mathbf{V}_{1} \\
\mathbf{V}_{3}
\end{array}\right]
$$

To represent the state of selected traffic signals, we use a vector L of size 2 since the agent can only choose between two actions: turning on green lights for west-east traffic (i.e., red lights for north-south traffic) or turning on green lights for north-south traffic (i.e., red lights for west-east traffic). When green lights are turned on for west-east traffic, $\mathbf{L}=[1,0]$; when green lights are turned on for north-south traffic, $\mathbf{L}=$ [0, 1].

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-03.jpg?height=436&width=834&top_left_y=187&top_left_x=189)
Fig. 4. Timeline for agent events: observation, choosing action, executing action, observing rewards and training DNN network.

| timeline |  |  | road 0 |  |  |  | road 1 |  |  |  | road 2 |  |  |  | road 3 |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  |  |  | $L_{0}$ | $L_{1}$ | $L_{2}$ | $L_{3}$ | $L_{0}$ | $L_{1}$ | $L_{2}$ | $L_{3}$ | $L_{0}$ | $L_{1}$ | $L_{2}$ | $L_{3}$ | $L_{0}$ | $L_{1}$ | $L_{2}$ | $L_{3}$ |
| step $\boldsymbol{t}-\mathbf{1}$ green $\tau_{g}$ |  |  | g | G | G | G | r | r | r | r | g | G | G | G | r | r | r | r |
| step $\boldsymbol{t}$ green $\tau_{g}$ |  |  | g | G | G | G | r | r | r | r | g | G | G | G | r | r | r | r |
| $\mathrm{l}+7 \mathrm{dəar}$ | uolyisueda | $\tau_{y}$ | g | y | y | y | r | r | r | r | g | y | y | y | r | r | r | r |
|  |  | $\tau_{g}$ | G | r | r | r | r | r | r | r | G | r | r | r | r | r | r | r |
|  |  | $\tau_{y}$ | y | r | r | r | r | r | r | r | y | r | r | r | r | r | r | r |
|  | oceper | $\tau_{g}$ | r | r | r | r | g | G | G | G | r | r | r | r | g | G | G | G |

r: red light
G: green light
g: green light for vehicles turning left, letting vehicles going straight pass first y: yellow light
$L_{i}$ : lane i

Fig. 5. Example of traffic signal timing for actions in Fig. 4

In summary, at the beginning of time step $t$, the agent observes intersection state $S_{t}=(\mathbf{P}, \mathbf{V}, \mathbf{L}) \in \mathcal{S}$ for traffic signal control, where $\mathcal{S}$ denotes the whole state space.

Agent Action: As shown in Fig 4, after observing intersection state $S_{t}$ at the beginning of each time step $t$, the agent chooses one action $A_{t} \in \mathcal{A}, \mathcal{A}=\{0,1\}$ : turning on green lights for west-east traffic ( $A_{t}=0$ ) or for north-south traffic ( $A_{t}=1$ ), and then executes the chosen action. Green lights for each action last for fixed time interval of length $\tau_{g}$. When green light interval ends, the current time step $t$ ends and new time step $t+1$ begins. The agent then observes new intersection state $S_{t+1}$ and chooses the next action $A_{t+1}$ (the same action may be chosen consecutively across time steps, e.g., steps $t-1$ and $t$ in Fig.4). If the chosen action $A_{t+1}$ at time step $t+1$ is the same with previous action $A_{t}$, simply keep current traffic signal settings unchanged. If the chosen action $A_{t+1}$ is different from previous action $A_{t}$, before the selected action $A_{t+1}$ is executed, the following transition traffic signals are actuated to clear vehicles going straight and vehicles at left-turn waiting area. First, turn on yellow lights for vehicles going straight. All yellow lights last for fixed time interval of length $\tau_{y}$. Then, turn on green lights of duration $\tau_{g}$ for left-turn vehicles. Finally, turn on yellow lights for left-turn vehicles. An example in Fig. 5 shows the traffic signal timing corresponding to the chosen actions in Fig. 4.

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-03.jpg?height=539&width=885&top_left_y=189&top_left_x=1079)
Fig. 6. Example of vehicle staying time.

Define action policy $\pi$ as rules the agent follows to choose actions after observing intersection state. For example, $\pi$ can be a random policy such that the agent chooses actions with probability $P\left\{A_{t}=a \mid S_{t}=s\right\}, a \in \mathcal{A}, s \in \mathcal{S}$.

Reward: To reduce traffic congestion, it is reasonable to reward the agent at each time step for choosing some action if the time of vehicles staying at the intersection decreases. Specifically, the agent observes vehicles staying time twice every time step to determine its change as shown in Fig. 6. The first observation is at the beginning of green light interval at each time step and the second observation is at the end of green light interval at each time step.

Let $w_{i, t}$ be the staying time (in seconds) of vehicle $i$ from the time the vehicle enters one road of the intersection to the beginning of green light interval at time step $t$ (vehicle $i$ should still be at the intersection, otherwise $w_{i, t}=0$ ), and $w_{i, t}^{\prime}$ be the staying time of vehicle $i$ from the time the vehicle enters one road of the intersection to the end of green light interval at time step $t$. Similarly, let $W_{t}=\sum_{i} w_{i, t}$ be the sum of staying time of all vehicles at the beginning of green light interval at time step $t$, and $W_{t}^{\prime}=\sum_{i} w_{i, t}^{\prime}$ be the sum of staying time of all vehicles at the end of green light interval at time step $t$. For example, at time step $t$ in Fig. 6, $W_{t}$ is observed at the beginning of time step $t$ because green light interval starts at the beginning of time step $t$ and $W_{t}^{\prime}$ is observed at the end of time step $t$. However, at time step $t+1, W_{t+1}$ is observed not at the beginning of time step $t+1$ but when transition interval ends and green light interval begins, $W_{t+1}^{\prime}$ is observed at the end of time step $t+1$, i.e., when green light interval ends. At time step $t$, if the staying time $W_{t}^{\prime}$ decreases, $W_{t}^{\prime}<W_{t}$, the agent should be rewarded; if the staying time $W_{t}^{\prime}$ increases, $W_{t}^{\prime}>W_{t}$, the agent should be penalized. Thus, we define the reward $R_{t}$ for the agent choosing some action at time step $t$ as follows

$$
R_{t}=W_{t}-W_{t}^{\prime}
$$

Agent Goal: Recall that the goal of the agent is to reduce vehicle staying time at the intersection in the long run. Suppose the agent observes intersection state $S_{t}$ at the beginning of time step $t$, then makes action decisions according to some action policy $\pi$ hereafter, and receives a sequence of rewards after
time step $t, R_{t}, R_{t+1}, R_{t+2}, R_{t+3}, \cdots$. If the agent aims to reduce vehicle staying time at the intersection for one time step $t$, it is sufficient for the agent to choose one action that maximizes the immediate reward $R_{t}$ as defined in (3). Since the agent aims to reduce vehicle staying time in the long run, the agent needs to find an action policy $\pi^{*}$ that maximizes the following cumulative future reward, namely Q-value,

$$
\begin{aligned}
Q_{\pi}(s, a) & =\mathbb{E}\left\{R_{t}+\gamma R_{t+1}+\gamma^{2} R_{t+2}+\cdots \mid S_{t}=s, A_{t}=a, \pi\right\} \\
& =\mathbb{E}\left\{\sum_{k=0}^{\infty} \gamma^{k} R_{t+k} \mid S_{t}=s, A_{t}=a, \pi\right\}
\end{aligned}
$$

where the expectation is with respect to action policy $\pi, \gamma$ is a discount parameter, $0 \leq \gamma \leq 1$, reflecting how much weight the agent puts on future rewards: $\gamma=0$ means the agent is shortsighted, only considering immediate reward $R_{t}$ and $\gamma$ approaching 1 means the agent is more farsighted, considering future rewards more heavily.

More formally, the agent needs to find an action policy $\pi^{*}$ such that

$$
\begin{aligned}
& \pi^{*}=\arg \max _{\pi} Q_{\pi}(s, a) \\
& \quad \text { for all } s \in \mathcal{S}, a \in \mathcal{A}
\end{aligned}
$$

Denote the optimal Q-values under action policy $\pi^{*}$ by $Q^{*}(s, a)=Q_{\pi^{*}}(s, a)$.

## III. Deep Reinforcement Learning Algorithm for Traffic Signal Control

In this section, we introduce deep reinforcement learning algorithm that extracts useful features from raw traffic data and finds the optimal traffic signal control policy $\pi^{*}$, and experience replay and target network mechanisms to improve algorithm stability.

If the agent already knows the optimal Q-values $Q^{*}(s, a)$ for all state-action pairs $s \in \mathcal{S}, a \in \mathcal{A}$, the optimal action policy $\pi^{*}$ is simply choosing the action $a$ that achieves the optimal value $Q^{*}(s, a)$ under intersection state $s$. Therefore, the agent needs to find optimal Q-values $Q^{*}(s, a)$ next. For optimal Q-values $Q^{*}(s, a)$, we have the following recursive relationship, known as Bellman optimality equation [10],

$$
\begin{aligned}
Q^{*}(s, a)= & \mathbb{E}\left\{R_{t}+\gamma \max _{a^{\prime}} Q^{*}\left(S_{t+1}, a^{\prime}\right) \mid S_{t}=s, A_{t}=a\right\} \\
& \text { for all } s \in \mathcal{S}, a \in \mathcal{A}
\end{aligned}
$$

The intuition is that the optimal cumulative future reward the agent receives is equal to the immediate reward it receives after choosing action $a$ at intersection state $s$ plus the optimal future reward thereafter. In principle, we can solve (6) to get optimal Q-values $Q^{*}(s, a)$ if the number of total states is finite and we know all details of the underlying system model, such as transition probabilities of intersection states and corresponding expected reward. However, it is too difficult, if not impossible, to get these information in reality. Complex traffic situations at the intersection constitute enormous intersection states, making it hard to find transition probabilities for those states.

Instead of solving (6) directly, we resort to approximating those optimal Q-values $Q^{*}(s, a)$ by a parameterized deep neural network (DNN) such that the output of the neural network $Q(s, a ; \theta) \approx Q^{*}(s, a)$, where $\theta$ are features/parameters that will be learned from raw traffic data.

DNN Structure: We construct such a DNN network, following the approach in [11] and [12], where the network input is the observed intersection state $S_{t}=(\mathbf{P}, \mathbf{V}, \mathbf{L})$ and the output is a vector of estimated Q-values $Q\left(S_{t}, a ; \theta\right)$ for all actions $a \in \mathcal{A}$ under observed state $S_{t}$. Detailed architecture of the DNN network is given in Fig. 7. (1) position matrix P is fed to a stacked sub-network where the first layer convolves matrix P with 16 filters of 4 × 4 with stride 2 and applies a rectifier nonlinearity activation function (ReLU), the second layer convolves the first layer output with 32 filters of 2 × 2 with stride 1 and also applies ReLU; (2) speed matrix V is fed to another stacked sub-network which has the same structure with the previous sub-network, however with different parameters; (3) traffic signal state vector $\mathbf{L}$ is concatenated with the flattened outputs of the two subnetworks, forming the input of the third layer in Fig. 7. The third and fourth layers are fully connected layers of 128 and 64 units, respectively, followed by rectifier nonlinearity activation functions (ReLU). The final output layer is fully connected linear layer outputting a vector of Q-values, where each vector entry corresponds to the estimated Q-value $Q\left(S_{t}, a ; \theta\right)$ for an action $a \in \mathcal{A}$ under state $S_{t}$.

DNN Training: The whole training algorithm is summarized in Algorithm 1 and illustrated in Fig. 8 Note that time at line 8 simulates the real world time in seconds, time step at line 9 is one period during which agent events occur as shown in Fig. 4. At each time step $t$, the agent records observed interaction experience $E_{t}=\left(S_{t}, A_{t}, R_{t}, S_{t+1}\right)$ into a replay memory $\mathbf{M}=\left\{E_{1}, E_{2}, \cdots, E_{t}\right\}$. The replay memory is of finite capacity and when it is full, the oldest data will be discarded. To learn DNN features/parameters $\theta$ such that outputs $Q(s, a ; \theta)$ best approximate $Q^{*}(s, a)$, the agent needs training data: input data set $\mathbf{X}=\left\{\left(S_{t}, A_{t}\right): t \geq 1\right\}$ and the corresponding targets $\mathbf{y}=\left\{Q^{*}\left(S_{t}, A_{t}\right): t \geq 1\right\}$. For input data set, $\left(S_{t}, A_{t}\right)$ can be retrieved from replay memory M. However, target $Q^{*}\left(S_{t}, A_{t}\right)$ is not known. As in [11], we use its estimate value $R_{t}+\gamma \max _{a^{\prime}} Q\left(S_{t+1}, a^{\prime} ; \theta^{\prime}\right)$ as the target instead, where $Q\left(S_{t+1}, a^{\prime} ; \theta^{\prime}\right)$ is the output of a separate target network with parameters $\theta^{\prime}$ as shown in Fig. 8 (see (8) for how to set $\theta^{\prime}$ ) and the input of the target network is the corresponding $S_{t+1}$ from interaction experience $E_{t}=\left(S_{t}, A_{t}, R_{t}, S_{t+1}\right)$. Define $Q\left(S_{t+1}, a^{\prime} ; \theta^{\prime}\right)=0$ if training episode terminates at time step $t+1$. The target network has the same architecture with the DNN network shown in Fig. 7. Thus, targets $\mathbf{y}=\left\{R_{t}+\gamma \max _{a^{\prime}} Q\left(S_{t+1}, a^{\prime} ; \theta^{\prime}\right): t \geq 1\right\}$.

After collecting training data, the agent learns features/parameters $\theta$ by training the DNN network to minimize the following mean squared error (MSE)

$$
\begin{gathered}
\operatorname{MSE}(\theta)=\frac{1}{m} \sum_{t=1}^{m}\left\{\left(R_{t}+\gamma \max _{a^{\prime}} Q\left(S_{t+1}, a^{\prime} ; \theta^{\prime}\right)\right)\right. \\
\left.-Q\left(S_{t}, A_{t} ; \theta\right)\right\}^{2}
\end{gathered}
$$

where $m$ is the size of input data set $\mathbf{X}$. However, if $m$ is large, the computational cost for minimizing $M S E(\theta)$ is high. To reduce computational cost, we adopt the stochastic

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-05.jpg?height=776&width=1094&top_left_y=189&top_left_x=518)
Fig. 7. DNN structure. Note that the small matrices and vectors in this figure are for illustration simplicity, whose dimensions should be set accordingly in DNN implementation.

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-05.jpg?height=434&width=1085&top_left_y=1100&top_left_x=520)
Fig. 8. Agent training process.

gradient descent algorithm RMSProp [13] with minibatch of size 32. Following this method, when the agent trains the DNN network, it randomly draws 32 samples from the replay memory M to form 32 input data and target pairs (referred to as experience replay), and then uses these 32 input data and targets to update DNN parameters/features $\theta$ by RMSProp algorithm.

After updating DNN features/parameters $\theta$, the agent also needs to update the target network parameters $\theta^{\prime}$ as follows (we call it soft update) [14]

$$
\theta^{\prime}=\beta \theta+(1-\beta) \theta^{\prime}
$$

where $\beta$ is update rate, $\beta \ll 1$.
The explanation for why experience replay and target network mechanisms can improve algorithm stability has been given in [11].

Optimal Action Policy: Ideally, after the agent is trained, it will reach good estimate of the optimal Q-values and learn the optimal action policy accordingly. In reality, however, the agent may not learn good estimate of those optimal Q-values, because the agent has only experienced limited intersection states so far, not the overall state space, thus Q-values for states not experienced may not be well estimated. Moreover the state space itself may be changing continuously, making current estimated Q-values out of date. Therefore, the agent always faces a trade-off problem: whether to exploit already learned Q-values (which may not be accurate or out of date) and select the action with the greatest Q-value; or to explore other possible actions to improve Q-values estimate and finally improve action policy. We adopt a simple yet effective tradeoff method, $\epsilon$-greedy method. Following this method, the agent selects the action with the current greatest estimated Q-value with probability $1-\epsilon$ (exploitation) and randomly selects one action with probability $\epsilon$ (exploration) at each time step.

## IV. Simulation Evaluation

In this section we first verify our deep reinforcement learning algorithm by simulations in terms of vehicle staying time, vehicle delay and algorithm stability, we then compare the vehicle delay of our algorithm to another two popular traffic signal control algorithms.

```
Algorithm 1 Deep reinforcement learning algorithm with
experience replay and target network for traffic signal control
    Initialize DNN network with random weights \(\theta\);
    Initialize target network with weights \(\theta^{\prime}=\theta\);
    Initialize \(\epsilon, \gamma, \beta, N\);
    for episode \(=1\) to \(N\) do
        Initialize intersection state \(S_{1}\);
        Initialize action \(A_{0}\);
        Start new time step;
        for time = 1 to \(T\) seconds do
            if new time step \(t\) begins then
                The agent observes current intersection state \(S_{t}\);
                The agent selects action \(A_{t}=\)
                \(\arg \max _{a} Q\left(S_{t}, a ; \theta\right)\) with probability \(1-\epsilon\) and
                randomly selects an action \(A_{t}\) with probability \(\epsilon\);
                if \(A_{t}==A_{t-1}\) then
                    Keep current traffic signal settings unchanged;
                else
                    Actuate transition traffic signals;
                end if
            end if
            Vehicles run under current traffic signals;
            time = time + 1;
            if transition signals are actuated and transition inter-
            val ends then
                Execute selected action \(A_{t}\);
            end if
            if time step \(t\) ends then
                The agent observes reward \(R_{t}\) and current inter-
                section state \(S_{t+1}\);
                Store observed experience ( \(S_{t}, A_{t}, R_{t}, S_{t+1}\) ) into
                replay memory M;
                Randomly draw 32 samples ( \(S_{i}, A_{i}, R_{i}, S_{i+1}\) ) as
                minibatch from memory M;
                Form training data: input data set \(\mathbf{X}\) and targets \(\mathbf{y}\);
                Update \(\theta\) by applying RMSProp algorithm to train-
                ing data;
                    Update \(\theta^{\prime}\) according to (8);
            end if
        end for
    end for
```


## A. Simulation Settings

To simulate intersection traffic and traffic signal control, we use one popular open source simulator: Simulation of Urban MObility (SUMO) [15]. Detailed simulation settings are as follows.

Intersection: Consider an intersection of four ways, each road with four lanes as shown in Fig. 1. Set road length to be 500 meters, road segment $l$ to be 160 meters, cell length $c$ to be 8 meters, road speed limit to be 19.444 m/s (i.e., 70 km/h), vehicle length to be 5 meters, minimum gap between vehicles to be 2.5 meters.

Traffic Route: All possible traffic routes at the intersection are summarized in Table I.

TABLE I Traffic Routes
| Route | Description |
| :--- | :--- |
| 06 | going straight from road 0 to road 6 |
| 07 | turning left from road 0 to road 7 |
| 24 | going straight from road 2 to road 4 |
| 25 | turning left from road 2 to road 5 |
| 35 | going straight from road 3 to road 5 |
| 36 | turning left from road 3 to road 6 |
| 17 | going straight from road 1 to road 7 |
| 14 | turning left from road 1 to road 4 |


Traffic Arrival Process: Vehicles arrive at road entrances randomly and select a route in advance. All arrivals follow the same Bernoulli process (an approximation to Poisson process) but with different rates $P_{i j}$, where $i j$ is route index, $i \in$ $\{0,1,2,3\}, j \in\{4,5,6,7\}$. For example, a vehicle following route 06 will arrive at entrance of road 0 with probability $P_{06}$ each second. To simulate heterogeneous traffic demands, we set roads 0, 2 to be busy roads and roads 1, 3 to be less busy roads. Specifically, $P_{06}=1 / 5, P_{07}=1 / 20, P_{24}=1 / 5, P_{25}=$ $1 / 20, P_{35}=1 / 10, P_{36}=1 / 20, P_{17}=1 / 10, P_{14}=1 / 20$. All vehicles enter one road from random lanes.

Traffic Signal Timing: Rules for actuating traffic signals have been introduced in Agent Action of Section II and examples are given in Fig. 4 and Fig. 5. Here, we set green light interval $\tau_{g}=10$ seconds and yellow light interval $\tau_{y}=6$ seconds.

Agent Parameters: The agent is trained for $N=2000$ episodes. Each episode corresponds to traffic of 1.5 hours. For $\epsilon$-greedy method in Algorithm 1, parameter $\epsilon$ is set to be 0.1 for all 2000 episodes. Set discount factor $\gamma=0.95$, update rate $\beta=0.001$, learning rate of RMSProp algorithm to be 0.0002 and capacity of replay memory to store data for 200 episodes.

Simulation data processing: Define the delay of a vehicle at an intersection as the time interval (in seconds) from the time the vehicle enters one road of the intersection to the time it passes through/leaves the intersection. From the definition, we know that vehicle staying time is closely related to vehicle delay. During simulations, we record two types of data into separate files for all episodes: the sum of staying time of all vehicles at the intersection at every second and the delay of vehicles at each separate road 0, 1, 2, 3. After collecting these data, we calculate their average values for each episode.

## B. Simulation Results

First, we examine simulation data to show that our algorithm indeed learns good action policy (i.e., traffic signal control policy) that effectively reduces vehicle staying time , thus reducing vehicle delay and traffic congestion, and that our algorithm is stable in making control decisions, i.e., not oscillating between good and bad action policies or even diverging to bad action policies.

The average values for the sum of staying time of all vehicles at the intersection are presented in Fig. 9 From this figure, we can see that the average of the sum of vehicle staying time decreases rapidly as the agent is trained for more

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-07.jpg?height=627&width=849&top_left_y=262&top_left_x=170)
Fig. 9. Average of the sum of vehicle staying time at the intersection.

episodes and finally reduces to some small values, indicating that the agent does learn good action policy from training. We can also see that after 800 episodes, average vehicle staying time keeps stable at small values, indicating that our algorithm converges to good action policy and algorithm stabilizing mechanisms, experience replay and target network, work effectively.

The average values for delay of vehicles at each separate road are presented in Fig. 10, From this figure we see that average vehicle delay at each road is reduced greatly as the agent is trained for more episodes, indicating that our algorithm achieves adaptive and efficient traffic signal control. After the agent learns good action policy, average vehicle delay reduces to small values (around 90.5 seconds for road 0, 107.2 seconds for road 1, 91.5 seconds for road 2 and 109.4 seconds for road 3) and stays stable thereafter. From these stable values, we also know that our algorithm learns a fair policy: average vehicle delay for roads with different vehicle arrival rates does not differ too much. This is because long vehicle staying time, thus vehicle delay, at any road leads penalty to the agent (see (3)), causing the agent to adjust its action policy accordingly.

Next, we compare the vehicle delay performance of our algorithm to that of another two popular traffic signal control algorithms, longest queue first algorithm (turning on green lights for eligible traffic with most queued vehicles) [16] and fixed time control algorithm (turning on green lights for eligible traffic using a predetermined cycle), under the same simulation settings in IV-A. However, we change vehicle arrival rates by a parameter $\rho$ as $\rho P_{i j}, 0.1 \leq \rho \leq 1$, during simulation, where values of $P_{i j}, i \in\{0,1,2,3\}, j \in\{4,5,6,7\}$, are given in Section IV-A Simulation results are summarized in Fig. 11.

From Fig. 11, we can see that for busy roads 0,2, the average vehicle delay of our deep reinforcement learning algorithm is the lowest all the time: up to 86\% reduction when compared to fixed time control algorithm and up to 47\% reduction when compared to longest queue first algorithm. As traffic demand increases (i.e., as $\rho$ increases), average vehicle delay of fixed time control algorithm increases exponentially. This is because fixed time control algorithm is blind thus not adaptable to real-time traffic demands. Longest queue first algorithm can adapt to real-time traffic demand somewhat. However it only considers halting vehicles in queues, vehicles not in queues but to come soon are ignored, which is also useful information for traffic signal control. Our algorithm considers real time traffic information of all relevant vehicles, therefore outperforms the other two algorithms. Another observation from Fig. 11(a) and Fig. 11(c) is that as traffic demand increases, the average vehicle delay of our algorithm increases only slightly, indicating that our algorithm indeed adapts to dynamic traffic demand to reduce traffic congestion. However, this comes at the cost of slight increase in average vehicle delay at less busier roads 1, 3, as shown in the zoomed in portions of Fig. 11(b) and Fig. 11(d).

## V. Related Work

In this section, we review related work on adopting deep reinforcement learning for traffic signal control.

After formulating traffic signal control problem as a reinforcement learning problem, Li et al. proposed to use deep stacked autoencoders (SAE) neural network to estimate the optimal Q-values [17], where the algorithm takes the number of queued vehicles as input and queue difference between westeast traffic and north-south traffic as reward. By simulation, they compared the performance of their deep reinforcement learning algorithm to that of conventional reinforcement learning algorithm (i.e., without deep neural network) for traffic signal control, and concluded that deep reinforcement learning algorithm can reduce average traffic delay by 14\%. However, they did not detail how target network is used for Q-value estimation nor how target network parameters are updated, which is important for stabilizing algorithm. Furthermore, they simulated an uncommon intersection scenario, where turning left, turning right are not allowed and there is no yellow clearance time. Whether their algorithm works for realistic intersection remains unknown. Different from this work, our algorithm does not use human-crafted feature, vehicle queue length, but automatically extracts all useful features from raw traffic data. Our algorithm works effectively for realistic intersections.

Aiming at realistic intersection, Genders et al. [12] also proposed a deep reinforcement learning algorithm to adaptively control traffic signals, where convolutional neural networks are used to approximate optimal Q-values. Their algorithm takes vehicle position matrix, vehicle speed matrix and latest traffic signal as input, change in cumulative vehicle delay as reward, and uses a target network to estimate target Qvalues. Through simulations, they showed that their algorithm could effectively reduce cumulative vehicle delay and vehicle travel time at an intersection. However, a well known problem with deep reinforcement learning is algorithm instability due to the moving target problem as explained in [18]. The authors did not mention how to solve this problem, a major

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-08.jpg?height=1409&width=737&top_left_y=288&top_left_x=226)
Fig. 10. Average vehicle delay for separate roads at the intersection.

drawback of their work. Furthermore, they did not consider fair traffic signal control issues as they mentioned and their intersection model does not have left-turn waiting areas, which is a commonly adopted and efficient mechanism for reducing vehicle delay at an intersection. In comparison, our algorithm not only improves algorithm stability but also finds fair traffic signal control policy for common intersections with left-turn waiting areas.

Pol addressed the moving target problem of deep reinforcement learning for traffic signal control in [18] and proposed to use a separate target network to approximate the target Qvalues. Specifically, they fix target network parameters $\theta^{\prime}$ for $M$ time steps during training, however update DNN network parameters $\theta$ every time step and copy DNN parameters $\theta$ into target network parameters $\theta^{\prime}$ every $M$ time steps (referred to as hard update). By simulation, they showed that algorithm stability is improved if $M$ is set to be a proper value neither small nor large. However, this proper value of $M$ cannot be easily ( ${ }^{6}$ )

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-08.jpg?height=580&width=728&top_left_y=1040&top_left_x=1117)
(d) Road 3

found in practice. Moreover, they used inefficient method to represent vehicle position information, which results in great computation cost during training. Specifically, the author used a binary position matrix: one indicating the presence of a vehicle at a position and zero indicating the absence of a vehicle at that position. Instead of covering only the roads area relevant to traffic signal control, they set the binary matrix to cover a whole rectangular area around the intersection. Since vehicles cannot run at areas except roads, most entries of the binary matrix are zero and redundant, making the binary matrix inefficient. Differently, our algorithm solves moving target problem by softly updating target network parameters $\theta^{\prime}$, not needing to find proper value of $M$. Moreover, our algorithm represents vehicle position information efficiently (vehicle position matrix only covers intersection roads) thus reducing training computation cost.

![](https://cdn.mathpix.com/cropped/1d56f814-bd09-480e-ae7d-bb60dd43a27d-09.jpg?height=1409&width=1680&top_left_y=266&top_left_x=228)
Fig. 11. Average vehicle delay for separate roads at the intersection under different traffic signal control algorithms.

## VI. Conclusion

We proposed a deep reinforcement learning algorithm for adaptive traffic signal control to reduce traffic congestion. Our algorithm can automatically extract useful features from raw real-time traffic data, which uses deep convolutional neural network, and learn the optimal traffic signal control policy. By adopting experience replay and target network mechanisms, we improved algorithm stability in the sense that our algorithm converges to good traffic signal control policy. Simulation results showed that our algorithm significantly reduces vehicle delay when compared to another two popular algorithms, longest queue first algorithm and fixed time control algorithm, and that our algorithm learns a fair traffic signal control policy such that no vehicles at any road wait too long for passing through the intersection.

## References

[1] D. Zhao, Y. Dai, and Z. Zhang, "Computational intelligence in urban traffic signal control: A survey," IEEE Transactions on Systems, Man,

[2] M. Alsabaan, W. Alasmary, A. Albasir, and K. Naik, "Vehicular networks for a greener environment: A survey," IEEE Communications Surveys \& Tutorials, vol. 15, no. 3, pp. 1372-1388, Third Quarter 2013.
[3] A. A. Zaidi, B. Kulcsr, and H. Wymeersch, "Back-pressure traffic signal control with fixed and adaptive routing for urban vehicular networks," IEEE Transactions on Intelligent Transportation Systems, vol. 17, no. 8, pp. 2134-2143, August 2016.
[4] J. Gregoire, X. Qian, E. Frazzoli, A. de La Fortelle, and T. Wongpiromsarn, "Capacity-aware backpressure traffic signal control," IEEE Transactions on Control of Network Systems, vol. 2, no. 2, pp. 164-173, June 2015.
[5] P. LA and S. Bhatnagar, "Reinforcement learning with function approximation for traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 12, no. 2, pp. 412-421, June 2011.
[6] B. Yin, M. Dridi, and A. E. Moudni, "Approximate dynamic programming with recursive least-squares temporal difference learning for adaptive traffic signal control," in IEEE 54th Annual Conference on Decision and Control (CDC), 2015.
[7] I. Arel, C. Liu, T. Urbanik, and A. G. Kohls, "Reinforcement learningbased multi-agent system for network traffic signal control," IET Intelligent Transport Systems, vol. 4, no. 2, pp. 128-135, June 2010.
[8] P. Mannion, J. Duggan, and E. Howley, An Experimental Review of Reinforcement Learning Algorithms for Adaptive Traffic Signal Control.

Springer International Publishing, May 2016, ch. Autonomic Road Transport Support Systems, pp. 47-66.
[9] M. J. Neely, "Dynamic power allocation and routing for satellite and wireless networks with time varying channels," Ph.D. dissertation, LIDS, Massachusetts Institute of Technology, Cambridge, MA, USA, 2003.
[10] R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction. MIT Press, 1998.
[11] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski, S. Petersen, C. Beattie, A. Sadik, I. Antonoglou, H. King, D. Kumaran, D. Wierstra, S. Legg, and D. Hassabis, "Human-level control through deep reinforcement learning," Nature, vol. 518, no. 7540, pp. 529-533, 2015.
[12] W. Genders and S. Razavi, "Using a deep reinforcement learning agent for traffic signal control," November 2016, [Online]. Available: https://arxiv.org/abs/1611.01142.
[13] T. Tieleman and G. Hinton, "Lecture 6.5-rmsprop: Divide the gradient by a running average of its recent magnitude," COURSERA: Neural networks for machine learning, vol. 4, no. 2, 2012.
[14] T. P. Lillicrap, J. J. Hunt, A. Pritzel, N. Heess, T. Erez, Y. Tassa, D. Silver, and D. Wierstra, "Continuous control with deep reinforcement learning," February 2016, [Online]. Available: https://arxiv.org/abs/1509.02971.
[15] D. Krajzewicz, J. Erdmann, M. Behrisch, and L. Bieker, "Recent development and applications of sumo simulation of urban mobility," International Journal On Advances in Systems and Measurements, vol. 5, no. 3 \& 4, pp. 128-138, December 2012.
[16] R. Wunderlich, C. Liu, and I. Elhanany, "A novel signal-scheduling algorithm with quality-of-service provisioning for an isolated intersection," IEEE Transactions on Intelligent Transportation Systems, vol. 9, no. 3, pp. 536-547, September 2008.
[17] L. Li, Y. Lv, and F.-Y. Wang, "Traffic signal timing via deep reinforcement learning," IEEE/CAA Journal of Automatica Sinica, vol. 3, no. 3, pp. 247-254, July 2016.
[18] E. van der Pol, "Deep reinforcement learning for coordination in traffic light control," Master's thesis, University of Amsterdam, August 2016.

[^0]:    J. Gao and M. Ito are with the Graduate School of Information Science, Nara Institute of Science and Technology, 8916-5 Takayama-cho, Ikoma, Nara 630-0192, JAPAN. E-mail: \{jtgao,ito\}@is.naist.jp.
    Y. Shen is with School of Computer Science and Technology, Xidian University, Xian, Shaanxi 710071, PR China. E-mail: ylshen@mail.xidian.edu.cn.
    J. Liu is with National Institute of Informatics, JAPAN.
    N. Shiratori is with Tohoku University, Sendai, JAPAN.

