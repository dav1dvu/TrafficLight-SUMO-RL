# Uncertainty-aware Grounded Action Transformation towards Sim-to-Real Transfer for Traffic Signal Control 

Longchao Da, Hao Mei, Romir Sharma and Hua Wei


#### Abstract

Traffic signal control (TSC) is a complex and important task that affects the daily lives of millions of people. Reinforcement Learning (RL) has shown promising results in optimizing traffic signal control, but current RL-based TSC methods are mainly trained in simulation and suffer from the performance gap between simulation and the real world. In this paper, we propose a simulation-to-real-world (simto-real) transfer approach called UGAT, which transfers a learned policy trained from a simulated environment to a realworld environment by dynamically transforming actions in the simulation with uncertainty to mitigate the domain gap of transition dynamics. We evaluate our method on a simulated traffic environment and show that it significantly improves the performance of the transferred RL policy in the real world.


## I. Introduction

Traffic Signal Control (TSC) is vital for enhancing traffic flow, alleviating congestion in contemporary transportation systems, and providing widespread societal benefits. It remains an active research area due to the intricate nature of the problem. TSC must cope with dynamic traffic scenarios, necessitating the development of adaptable algorithms to respond to changing conditions.

Recent advances in reinforcement learning (RL) techniques have shown superiority over traditional approaches in TSC [1]. In RL, an agent aims to learn a policy through trial and error by interacting with an environment to maximize the cumulative expected reward over time. The biggest advantage of RL is that it can directly learn how to generate adaptive signal plans by observing the feedback from the environment.

One major issue of applying current RL-based TSC approaches in the real world is that these methods are mostly trained in simulation and suffer from the performance gap between simulation and the real world. While training in simulations offers a cost-effective means to develop RLbased policies, it may not fully capture the complexities of real-world dynamics, limiting RL-based TSC models' practical performance [2]. Simulators often employ static vehicle settings, such as default acceleration and deceleration, whereas real-world conditions introduce substantial variability influenced by factors like weather and vehicle types. These inherent disparities between simulation and reality impede

[^0]RL-based models trained in simulations from achieving comparable real-world performance, as depicted in Figure 1.

To bridge this gap, prior research has concentrated on enhancing traffic simulators to align more closely with realworld conditions, using real-world data [3]. This enables smoother policy or model transfer from simulation to reality, minimizing performance disparities. Yet, altering internal simulator parameters can be challenging in practice. To tackle this issue, Grounded Action Transformation (GAT) has emerged as a popular technique, aiming to align simulator transitions more closely with reality. However, GAT has predominantly been applied to robotics, with limited exploration in the context of traffic signal control.

In this paper, we present Uncertainty-aware Grounded Action Transformation (UGAT), an approach that bridges the domain gap of transition dynamics by dynamically transforming actions in the simulation with uncertainty. UGAT learns to mitigate the discrepancy between the simulated and real-world dynamics under the framework of grounded action transformation (GAT), which learns an inverse model that can generate an action to ground the next state in the real world with a desired next state predicted by the forward model learned in simulation. Specifically, to avoid enlarging the transition dynamics gap induced by the grounding actions with high uncertainty, UGAT dynamically decides when to transform the actions by quantifying the uncertainty in the forward model. Our experiments demonstrate the existence of the performance gap in traffic signal control problems and further show that UGAT has a good performance in mitigating the gap with higher efficiency and stability.

## II. Preliminaries

This section will formalize the traffic signal control (TSC) problem and its RL solutions and introduce the grounded action transformation (GAT) framework for sim-to-real transfer.

## A. Concepts of TSC and RL Solutions

In the TSC problem, each traffic signal controller decides the phase of an intersection, which is a set of pre-defined combinations of traffic movements that do not conflict while passing through the intersection. Given the current condition of this intersection, the traffic signal controller will choose a phase for the next time interval $\Delta t$ to minimize the average queue length on lanes around this intersection. Following existing work [4], an agent is assigned to each traffic signal, and the agent will choose actions to decide the phase in the next $\Delta t$. The TSC problem is defined as an MDP which could be characterized by $\mathcal{M}=\langle\mathcal{S}, \mathcal{A}, P, r, \gamma\rangle$ where the state space

![](https://cdn.mathpix.com/cropped/19ae3df8-f446-4bc5-9ee5-e7e0c46670e1-2.jpg?height=505&width=1667&top_left_y=174&top_left_x=229)
Fig. 1: The performance gap in sim-to-real transfer and the schematic of GAT and UGAT. Left: The method [4] trained in simulation has a performance drop when transferred to the real world in all five evaluation metrics in TSC. Middle: GAT method takes grounded action $\hat{a}_{t}$ when a policy returns an action $a_{t}$ from the $E_{\text {sim }}$. Grounded actions taken with high model uncertainty on $g_{\phi(\cdot, \cdot)}$ will enlarge the transition between $P_{\theta}$ and $P^{*}$, making the gap between $E_{\text {sim }}$ and $E_{\text {real }}$ large and policy learning step not stable. Right: UGAT quantifies the model's uncertainty and decide to take or reject the grounded action $\hat{a}_{t}$ based on the current output of model uncertainty $u_{t}$ given the current $s_{t}$ state and action $a_{t}$. This behavior will mitigate the gap between $P_{\phi}$ and $P^{*}$ and make the policy learning step stable.

$\mathcal{S}$ contains each lane's number of vehicles and the current phase of the intersection in the form of the one-hot code, $s_{t} \in \mathcal{S}$. Action space (discrete) $\mathcal{A}$ is the phase chosen for the next time interval $\Delta t$. Transition dynamics $P\left(s_{t+1} \mid s_{t}, a_{t}\right)$ maps $\mathcal{S} \times \mathcal{A} \rightarrow \mathcal{S}$, describing the probability distribution of next state $s_{t+1} \in \mathcal{S}$. Reward $r$ is an immediate scalar return from the environment calculated as $r_{t}=-\sum_{l} w_{t}^{l}$, where $l$ is the lane belonging to the intersection and $w_{t}^{l}$ is the queue length at each lane. And the $\gamma$ is the discount factor. Policy $\pi_{\theta}$ could be represented as the logic of: $\mathcal{S} \rightarrow \mathcal{A}$. An RL approach solves this problem by maximizing the long-term expectation of discounted accumulation reward adjusted $\gamma$. The discounted accumulated reward is $\mathbb{E}_{\left(s_{t}, a_{t}\right) \sim\left(\pi_{\theta}, \mathcal{M}\right)}\left[\sum_{t=0}^{T} \gamma^{T-t} r_{t}\left(s_{t}, a_{t}\right)\right]$. Since the action space $\mathcal{A}$ is discrete, we follow the past work using Deep Q-network (DQN) [4] to optimize the $\pi_{\theta}$, the above procedure is conducted in simulation environment $E_{\text {sim }}$.

## B. Grounded Action Transformation

Grounded action transformation (GAT) is a framework originally proposed in robotics to improve robotic learning by using trajectories from the physical world $E_{\text {real }}$ to modify $E_{\text {sim }}$. Under the GAT framework, MDP in $E_{\text {sim }}$ is imperfect and modifiable, and it can be parameterized as a transition dynamic $P_{\phi}(\cdot \mid s, a)$. Given realworld dataset $\mathcal{D}_{\text {real }}=\left\{\tau^{1}, \tau^{2}, \ldots, \tau^{I}\right\}$, where $\tau^{i}=$ ( $s_{0}^{i}, a_{0}^{i}, s_{1}^{i}, a_{1}^{i}, \ldots, s_{T-1}^{i}, a_{T-1}^{i}, s_{T}^{i}$ ) is a trajectory collected by running a policy $\pi_{\theta}$ in $E_{\text {real }}$, GAT aims to minimize differences between transition dynamics by finding $\phi^{*}$ :

$$
\phi^{*}=\arg \min _{\phi} \sum_{\tau^{i} \in \mathcal{D}_{\text {real }}} \sum_{t=0}^{T-1} d\left(P^{*}\left(s_{t+1}^{i} \mid s_{t}^{i}, a_{t}^{i}\right), P_{\phi}\left(s_{t+1}^{i} \mid s_{t}^{i}, a_{t}^{i}\right)\right)
$$

where $d(\cdot)$ is the distance between two dynamics, $P^{*}$ is the real world transition dynamics, and $P_{\phi}$ is the simulation transition dynamics.

To find $\phi$ efficiently, GAT takes the agent's state $s_{t}$ and action $a_{t}$ predicted by policy $\pi_{\theta}$ as input and outputs a grounded action $\hat{a}_{t}$. Specifically, it uses an action transformation function parameterized with $\phi$ :

$$
\hat{a}_{t}=g_{\phi}\left(s_{t}, a_{t}\right)=h_{\phi^{-}}\left(s_{t}, f_{\phi^{+}}\left(s_{t}, a_{t}\right)\right)
$$

which includes two specific functions: a forward model $f_{\phi^{+}}$, and an inverse model $h_{\phi^{-}}$, as is shown in Fig. 1

- The forward model $f_{\phi^{+}}$is trained with the data from $E_{\text {real }}$, aiming to predict the next possible state $\hat{s}_{t+1}$ given current state $s_{t}$ and action $a_{t}$ :

$$
\hat{s}_{t+1}=f_{\phi^{+}}\left(s_{t}, a_{t}\right)
$$

- The inverse model $h_{\phi^{-}}$is trained with the data from $E_{\text {sim }}$, aiming to predict the possible action $\hat{a}_{t}$ that could lead the current state $s_{t}$ to the given next state. Specifically, the inverse model in GAT takes $\hat{s}_{t+1}$, the output from the forward model, as its input for the next state:

$$
\hat{a}_{t}=h_{\phi^{-}}\left(\hat{s}_{t+1}, s_{t}\right)
$$

Given current state $s_{t}$ and the action $a_{t}$ predicted by the policy $\pi_{\theta}$, the grounded action $\hat{a}_{t}$ takes place in $E_{\text {sim }}$ will make the resulted $s_{t+1}$ in $E_{s i m}$ close to the predicted next state $\hat{s}_{t+1}$ in $E_{\text {real }}$, which makes the dynamics $P_{\phi}\left(s_{t+1} \mid s_{t}, \hat{a}_{t}\right)$ in simulation close to the real-world dynamics $P^{*}\left(\hat{s}_{t+1} \mid s_{t}, a_{t}\right)$. Therefore, the policy $\pi_{\theta}$ is learned in $E_{\text {sim }}$ with $P_{\phi}$ close to $P^{*}$ will have a smaller performance gap when transferred to $E_{\text {real }}$ with $P^{*}$.

## III. Methods

To mitigate the gap in the transition dynamics between traffic simulations and real-world traffic systems, we use the vanilla GAT and analyze its limitations. To overcome it's problem, we propose UGAT to further leverage uncertainty quantification to take grounded action dynamically.

## A. Vanilla GAT for TSC

We use the vanilla GAT for the traffic signal control problem by specifying the learning of $f_{\phi^{+}}$and $h_{\phi^{-}}$:

- The forward model $f_{\phi^{+}}\left(s_{t}, a_{t}\right)$ in traffic signal control problem predicts the next traffic state $\hat{s}_{t+1}$ in the real world given taken action $a_{t}$ and the current traffic state $s_{t}$. We
approximate $f_{\phi+}$ with a deep neural network and optimize $\phi^{+}$by minimizing the Mean Squared Error (MSE) loss:

$$
\mathcal{L}\left(\phi^{+}\right)=\operatorname{MSE}\left(\hat{s}_{t+1}^{i}, s_{t+1}^{i}\right)=\operatorname{MSE}\left(f_{\phi^{+}}\left(s_{t}^{i}, a_{t}^{i}\right), s_{t+1}^{i}\right)
$$

where $s_{t}^{i}, a_{t}^{i}, s_{t+1}^{i}$ are sampled from the trajectories collected from $E_{\text {real }}$.

- The inverse model $h_{\phi^{-}}\left(\hat{s}_{t+1}, s_{t}\right)$ in traffic signal control predicts the grounded action $\hat{a}_{t}^{i}$ in simulation $E_{\text {sim }}$ to reproduce the same traffic states $\hat{s}_{t+1}$. We approximate $h_{\phi^{-}}$with a deep neural network and optimize $\phi^{-}$by minimizing the Categorical Cross-Entropy (CCE) loss since the target $a_{t}^{i}$ is a discrete value:

$$
\mathcal{L}\left(\phi^{-}\right)=\operatorname{CCE}\left(\hat{a}_{t}^{i}, a_{t}^{i}\right)=\operatorname{CCE}\left(h_{\phi^{-}}\left(s_{t+1}^{i}, s_{t}^{i}\right), a_{t}^{i}\right)
$$

where $s_{t}^{i}, a_{t}^{i}, s_{t+1}^{i}$ are sampled from the $E_{\text {sim }}$ trajectories.

## B. Uncertainty-aware GAT

In this section, we will introduce the limitations of the vanilla GAT and propose an uncertainty-aware method on GAT that can benefit from quantifying model uncertainty.

1) Model Uncertainty on $g_{\phi}$ : The vanilla GAT takes supervised learning to train the action transformation function $g_{\phi}$, and grounded action transformation $\hat{a}$ is taken at each step while improving in the $E_{\text {sim }}$. However, the action transformation function $g_{\phi}$ could have high model uncertainty on unseen state and action inputs, which is likely to happen during the exploration of RL. With high model uncertainty on $g_{\phi}$, the grounded action $\hat{a}$ in Equation (2) is likely to enlarge the performance gap instead of mitigating it if the high uncertainty action is taken because it will make policy learning unstable and hard to converge.

To overcome the enlarged gap induced by $\hat{a}$ with high model uncertainty in $g_{\phi}$, we need uncertainty quantification methods [5] to keep track of the uncertainty of $g_{\phi}$. Specifically, we would like the action transformation function to output an uncertainty value $u_{t}$ in addition to $\hat{a}_{t}$ :

$$
\hat{a}_{t}, u_{t}=g_{\phi}\left(s_{t}, a_{t}\right)=h_{\phi^{-}}\left(f_{\phi^{+}}\left(s_{t}, a_{t}\right), s_{t}\right)
$$

In general, any methods capable of quantifying the uncertainty of a predicted class from a deep neural network (since $h_{\phi^{-}}$is implemented with deep neural networks) could be utilized, like evidential deep learning (EDL), Concrete Dropout [6], Deep Ensembles [7], etc. In this paper, we explored different state-of-the-art uncertainty quantification methods and found out that they all perform well with our method (their experimental results can be found in Section IV-B.4). We adopted EDL as the default in our method as it performs the best with our method.

Intuitively, during action grounding, whenever model $g_{\phi}\left(s_{t}, a_{t}\right)$ returns a grounded action $\hat{a}_{t}$, if the uncertainty $u_{t}$ is less than the threshold $\alpha$, the grounded action $\hat{a}_{t}$ will be taken in the simulation environment $E_{\text {sim }}$ for policy improvement; otherwise, we will reject $\hat{a}_{t}$ and take the original $a_{t}$. This uncertainty quantification allows us to evaluate the reliability of the transformation model and take grounded actions $\hat{a}$ when the model is certain that the resulting transition $P_{\phi}\left(s_{t}, \hat{a}_{t}\right)$ would mirror that of the real-world environment $E_{\text {real }}$ transition $P^{*}\left(s_{t}, a_{t}\right)$. This process enables us to minimize the gap in Equation (2) between the policy training environment $E_{\text {sim }}$ and the policy testing environment $E_{\text {real }}$, thereby mitigating the performance gap.
2) Dynamic Grounding Rate $\alpha$ : The threshold $\alpha$, which we referred to as the grounding rate, helps us to decide when to filter out $\hat{a}_{t}$ with uncertainty $u_{t}$. One naive approach of deciding the grounding rate $\alpha$ is to treat it as a hyperparameter for training and keep it fixed during the training process. However, since $g_{\phi}\left(s_{t}, a_{t}\right)$ keeps being updated during the training process, the model uncertainty of $g_{\phi}$ is dynamically changing. Even with the same $s_{t}$ and $a_{t}$, the output $u_{t}$ and $\hat{a}_{t}$ from $g_{\phi}\left(s_{t}, a_{t}\right)$ could be different in different training iterations.

An alternative yet feasible approach is to set grounding rate $\alpha$ dynamically changing with the model uncertainty during different training iterations. To dynamically adjust the grounding rate with the changing of model uncertainty, we keep track of the model uncertainty $u_{t}$ of $g_{\phi}\left(s_{t}, a_{t}\right)$ during each training iteration. At the end of each iteration $i$, we update the grounding rate $\alpha$ for the next iteration based on the past record of model uncertainty by calculating the mean

$$
\alpha=\frac{\sum_{e=1}^{E} \sum_{t=0}^{T-1} u_{t}^{e}}{T \times E}
$$

from the logged uncertainties in the last $E$ epochs. This dynamic grounding rate $\alpha$ can synchronously adjust $\alpha$ with the update of $g_{\phi}$ and relief efforts on hyper-parameter tuning.

## C. Training Algorithm

The overall algorithm for UGAT is shown in Algorithm 1. We begin by pre-training the RL policy $\pi_{\theta}$ for $M$ epochs in the simulation environment $E_{\text {sim }}$. In each training iteration of UGAT, we collect datasets for both $E_{\text {sim }}$ and $E_{\text {real }}$, following the data collection process from [8]. It's worth noting that data collection in $E_{\text {real }}$ does not necessarily occur during the training process; it can be obtained from existing offline logged data. With the collected data, we update $g_{\phi}$ by training both the forward model $f_{\phi^{+}}$and the inverse model $h_{\phi^{-}}$. Using the updated $g_{\phi}$, we employ policy $\pi_{\theta}$ to interact with $E_{\text {sim }}$ for further policy training. Prior to executing the action $a_{t}$ generated by $\pi_{\theta}\left(s_{t}\right)$ in the environment $E_{\text {sim }}$, UGAT grounds the actions using $\hat{a} t$ and the model uncertainty $u_{t}$ from $g \phi\left(s_{t}, a_{t}\right)$. If the model uncertainty $u_{t}$ surpasses the grounding rate $\alpha$, the grounded action $\hat{a} t$ is rejected, and the original action $a_{t}$ is executed in the simulation Esim. Subsequently, $u_{t}$ is added to the logged uncertainty $U$. The RL policy $\pi_{\theta}$ undergoes updates during the interaction with $E_{\text {sim }}$. After $E$ rounds of intersections, we update $\alpha$ using Equation (8) to prepare for the next round of policy training.

## IV. Experiment and Results

In this section, we investigate several aspects of our study: the presence of a performance gap in TSC, the effectiveness of UGAT in mitigating this gap, the influence of dynamic grounding rate $\alpha$, uncertainty quantification, and action grounding on UGAT' performance, and the stability of UGAT across various uncertainty quantification methods.

```
Algorithm 1: Algorithm for UGAT with model
uncertainty quantification
Input: Initial policy \(\pi_{\theta}\), forward model \(f_{\phi^{+}}\), inverse
        model \(h_{\phi^{-}}\), real-world dataset \(\mathcal{D}_{\text {real }}\),
        simulation dataset \(\mathcal{D}_{\text {sim }}\), grounding rate
        \(\alpha=\inf\)
Output: Policy \(\pi_{\theta}, f_{\phi^{+}}, h_{\phi^{-}}\)
Pre-train policy \(\pi_{\theta}\) for M iterations in \(E_{\text {sim }}\)
for \(i=1,2, \ldots, I\) do
    Rollout policy \(\pi_{\theta}\) in \(E_{\text {sim }}\) and add data to \(\mathcal{D}_{\text {sim }}\)
    Rollout policy \(\pi_{\theta}\) in \(E_{\text {real }}\) and add data to \(\mathcal{D}_{\text {real }}\)
    # Transformation function update step
    Update \(f_{\phi^{+}}\)with Equation (5)
    Update \(h_{\phi}\) - with Equation (6)
    Reset logged uncertainty \(U^{i}=\) List ()
    # Policy training
    for \(e=1,2, \ldots, E\) do
        # Action grounding step
        for \(t=0,1, \ldots, T-1\) do
            \(a_{t}=\pi\left(s_{t}\right)\)
            Calculate \(\hat{a}_{t}\) and \(u_{t}\) with Equation (7)
            if \(u_{t}^{e} \geq \alpha\) then
                \(\hat{a}_{t}=a_{t} \#\) Reject grounded action
            end
            \(U\). append \(\left(u_{t}^{e}\right)\)
        end
        # Policy update step
        Improve policy \(\pi_{\theta}\) with reinforcement learning
    end
    Update \(\alpha\) with Equation (8)
end
```


## A. Experiment Settings

In this section, we introduce the overall environment setup for our experiments, and commonly used metrics.

TABLE I: Real-world Configurations for $E_{\text {real }}$
| Setting | accel $\left(\mathrm{m} / \mathrm{s}^{2}\right)$ | decel $\left(\mathrm{m} / \mathrm{s}^{2}\right)$ | eDecel $\left(\mathrm{m} / \mathrm{s}^{2}\right)$ | sDelay (s) | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Default | 2.60 | 4.50 | 9.00 | 0.00 | - |
| V1 | 1.00 | 2.50 | 6.00 | 0.50 | Lighter loaded vehicles |
| V2 | 1.00 | 2.50 | 6.00 | 0.75 | Heavier loaded vehicles |
| V3 | 0.75 | 3.50 | 6.00 | 0.25 | Rainy weather |
| V4 | 0.50 | 1.50 | 2.00 | 0.50 | Snowy weather |


1) Environment Setup: In this paper, we implement UGAT upon LibSignal [9], an open-sourced traffic signal control library that integrates multiple simulation environments. We treat Cityflow [3] as the simulation environment $E_{\text {sim }}$ and SUMO [10] as the real-world environment $E_{\text {real }}$. In later sections, we use $E_{\text {sim }}$ and $E_{\text {real }}$ by default unless specified. To mimic real-world settings, we consider four configurations in SUMO under two types of real-world scenarios: heavy industry roads and special weather-conditioned roads, with their specific parameters defined in Table I.

- Default setting ${ }^{1}$ This is the default parameters for SUMO and CityFlow which describe the normal settings of the vehicle's movement in $E_{\text {sim }}$, with 8 phases TSC strategy.
- Heavy industry roads. We model the places where the majority of vehicles could be heavy trucks. In Table I for the vehicles in $V 1$ and $V 2$, their accelerating, decelerating, and emergency decelerating rates are more likely to be slower than the default settings. We further consider the vehicles' average startup delay (larger than the default assumption $0 s$ ). As shown in Table I, $V 1$ describes roads with lighter-loaded vehicles while $V 2$ describes the same roads with heavier-loaded vehicles, and they vary at startup delay.
- Special weather-conditioned roads. We examine scenarios with adverse weather conditions, specifically rainy (V3) and snowy (V4) conditions, as outlined in Table I. In these settings, vehicle acceleration, deceleration, and emergency deceleration rates are reduced compared to the default values, while startup delays are increased. Notably, in snowy weather, the first three rates are lower than in rainy conditions, and the startup delay difference is extended to simulate tire slip.

2) Evaluation Metrics: Following the literatures in TSC [11], we adopt commonly used traffic signal control metrics as below:

- Average Travel Time (ATT) is the average time $t$ it takes for a vehicle to travel through a specific section of a road network. For a control policy, the smaller ATT, the better.
- Throughput (TP) is the number of vehicles reached their destinations given amount of time. The larger $T P$, the better.
- Reward is an RL term that measures the return by taking action $a_{t}$ under state $s_{t}$. We use the total number of waiting vehicles as the reward, aligned with Preliminaries. The larger the reward, the fewer waiting vehicles, the better.
- Queue is the number of vehicles waiting to pass through a certain intersection in the road network. Smaller is better.
- Delay is the average delay per vehicle in seconds and measures the amount of time that a vehicle spends waiting in the network. Smaller is better.

In this work, our goal is to mitigate the performance gap of trained policy $\pi_{\theta}$ between $E_{\text {sim }}$ and $E_{\text {real }}$, we additionally calculate the gap $\Delta$ for each referred metric as $A T T_{\Delta}, T P_{\Delta}$, Reward $_{\Delta}$, Queue ${ }_{\Delta}$, and Delay ${ }_{\Delta}$. For certain metric $\psi$ :

$$
\psi_{\Delta}=\psi_{\text {real }}-\psi_{\text {sim }}
$$

Because in real-world settings, policy $\pi_{\theta}$ tends to perform worse than in simulation, so the ATT, Queue, and Delay in $E_{\text {real }}$ are normally larger than those in $E_{\text {sim }}$. Based on the goal of mitigating the gap, improving $\pi_{\theta}$ performance in $E_{\text {sim }}$, we expect: for $A T T_{\Delta}$, Queue $_{\Delta}$, and Delay $_{\Delta}$, the smaller the better. Because $T P_{\Delta}$, Reward ${ }_{\Delta}$ will be negative values, the larger, the better.

## B. Experiment Results

1) Gap between real-world and simulator: To investigate the presence of a performance gap in TSC tasks, we conducted an experiment. We employed the Direct-Transfer method,

TABLE II: The performance using Direct-Transfer method compared with using UGAT method. The $(\cdot)$ shows the metric gap $\psi_{\Delta}$ from $E_{\text {real }}$ to $E_{\text {sim }}$ and the ± shows the standard deviation with 3 runs. The ↑ means that the higher value for the metric indicates a better performance and ↓ means that the lower value indicates a better performance.
| Setting | Direct Transfer |  |  |  |  | UGAT |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | $A T T(\Delta \downarrow)$ | $T P(\Delta \uparrow)$ | Reward $(\Delta \uparrow)$ | Queue $(\Delta \downarrow)$ | Delay $(\Delta \downarrow)$ | $A T T(\Delta \downarrow)$ | $T P(\Delta \uparrow)$ | Reward $(\Delta \uparrow)$ | Queue $(\Delta \downarrow)$ | Delay $(\Delta \downarrow)$ |
| V1 | 158.93(47.69) | 1901(-77) | -71.55(-32.11) | 47.71(21.59) | 0.73(0.11) | $\mathbf{1 4 4 . 7 2 ( 3 3 . 4 9 )}_{ \pm 3.61}$ | $\mathbf{1 9 2 5}(-\mathbf{5 2})_{ \pm 4.58}$ | -59.38(-19.94) ${ }_{ \pm 3.08}$ | $39.58(13.47)_{ \pm 2.04}$ | $\mathbf{0 . 6 7}(\mathbf{0 . 0 5})_{ \pm 0.01}$ |
| V2 | 177.27(66.03) | 1898(-80) | -87.71(-48.27) | 58.59(32.47) | 0.76(0.14) | $164.65(53.52)_{ \pm 12.94}$ | $1907(-71)_{ \pm 13.06}$ | -75.18(-35.74 ${ }_{ \pm 8.37}$ | 50.25(24.14) ${ }_{ \pm 5.56}$ | $\mathbf{0 . 7 2}(\mathbf{0 . 1 0})_{ \pm 0.01}$ |
| V3 | 205.86(94.63) | 1877(-101) | -101.26(-61.82) | 67.62(41.51) | 0.76(0.14) | $\mathbf{1 8 3 . 2 2 ( 7 1 . 9 9 )}_{ \pm 13.22}$ | $\mathbf{1 9 0 0}(-\mathbf{7 8})_{ \pm 13.08}$ | -82.38(-42.94) ${ }_{ \pm 9.11}$ | $55.05(28.94)_{ \pm 6.08}$ | $0.72(0.10)_{ \pm 0.01}$ |
| V4 | 332.48(221.25) | 1735(-252) | -126.71(-87.23) | 84.53(58.42) | 0.83(0.21) | $\mathbf{2 8 4 . 2 6 ( 1 7 3 . 0 3 )}_{\mathbf{\pm 6 . 6 7}}$ | $1794(-184)_{ \pm 12.05}$ | $-111.68(-72.24)_{ \pm 7.25}$ | $74.54(48.43)_{ \pm 4.82}$ | $0.8(0.18)_{ \pm 0.01}$ |


training a policy model $\pi_{\text {test }}$ in $E_{\text {sim }}$ using the DQN method for 300 epochs. We then directly transferred $\pi_{\text {test }}$ to four distinct $E_{\text {real }}$ settings, as detailed in Table I. The results are visualized in Fig. 2, using a radar chart with five metrics indicating performance in two environments, $E_{\text {sim }}$ and $E_{\text {real }}$. The blue line connects the metrics in $E_{\text {sim }}$, while the orange line represents $E_{\text {real }}$. A notable performance gap emerges when applying $\pi_{\text {test }}$ to four $E_{\text {real }}$ settings compared to $E_{\text {sim }}$. Our experiment confirms the existence of performance gaps, prompting further study into method generalizability.

![](https://cdn.mathpix.com/cropped/19ae3df8-f446-4bc5-9ee5-e7e0c46670e1-5.jpg?height=720&width=810&top_left_y=1021&top_left_x=206)
Fig. 2: The performance gap using Direct-Transfer to train in $E_{\text {sim }}$ and tested in $4 E_{\text {real }}$ settings.

TABLE III: Direct-Transfer and UGAT performance in $E_{\text {sim }}$
| Env | ATT | $T P$ | Reward | Queue | Delay |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $E_{\text {sim }}$ | $\mathbf{1 1 1 . 2 3}_{\mathbf{\pm 0 . 0 5}}$ | $\mathbf{1 9 7 8}_{\mathbf{\pm 1}}$ | -39.44 ${ }_{ \pm 0.03}$ | $\mathbf{2 6 . 1 1}_{\mathbf{\pm 0 . 0 5}}$ | $\mathbf{0 . 6 2}_{\mathbf{\pm 0 . 0 1}}$ |


2) Gap mitigating by uncertainty-aware UGAT: To verify whether the UGAT can effectively mitigate the performance gap, we compare the performance of directly transferring policies trained in $E_{\text {sim }}$ to $E_{\text {real }}$ with the policies learned under UGAT in four $E_{\text {real }}$ settings. Because they are using the same $E_{\text {sim }}$, so performance in $E_{\text {sim }}$ eventually converges to stable results with tiny variance as shown in Table III

In Table II, we use ( • ) to quantify the performance gap from $E_{\text {real }}$ to $E_{\text {sim }}$, as computed with Equation (9). This gap directly reflects the methods' generalization capability from $E_{\text {sim }}$ to $E_{\text {real }}$. Our findings are as follows: (1) When comparing UGAT to Direct-Transfer, it effectively reduces the performance gap ( $\Delta$ ). Notably, UGAT exhibits smaller gaps in $A T T_{\Delta}$, Queue $_{\Delta}$, and Delay $_{\Delta}$, while showing larger gaps in $T P_{\Delta}$ and Reward $_{\Delta}$, indicating effective performance gap mitigation. (2) In terms of the original traffic signal control metrics, UGAT enhances the performance of policy $\pi_{\phi}$. It achieves lower $A T T$ and higher $T P$ than Direct-Transfer. (3) Table II summarizes experiments across four diverse real-world settings, encompassing five metrics. The results underscore UGAT' robustness and effectiveness in complex environmental conditions.
3) Ablation Study: In Table IV We conducted an ablation study on UGAT to assess the impact of its dynamic grounding module, uncertainty quantification module, and action grounding module. We systematically analyzed each module's influence by removing them step by step. When the dynamic grounding module is removed, $\alpha$ is fixed at 0.5. In the third row, when both $\alpha$ and uncertainty are removed, it becomes Vanilla GAT.

TABLE IV: Ablation Study of UGAT on $V 1$
| Structure | $A T T_{\Delta} (\Delta \downarrow)$ | $T P_{\Delta} (\Delta \uparrow)$ | Reward $_{\Delta} (\Delta \uparrow)$ | Queue $_{\Delta} (\Delta \downarrow)$ | Delay $_{\Delta}$ ( $\Delta \downarrow$ ) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| UGAT | $\mathbf{3 3 . 4 9}_{ \pm \mathbf{3 . 6 1}}$ | $\boldsymbol{-} \mathbf{5 2}_{ \pm \mathbf{4 . 5 8}}$ | $\mathbf{- 1 9 . 9 4}_{\mathbf{\pm 3 . 0 8}}$ | $\mathbf{1 3 . 4 7}_{ \pm \mathbf{2 . 0 4}}$ | $\mathbf{0 . 0 5}_{\mathbf{\pm 0 . 0 1}}$ |
| w/o dynamic $\alpha$ | $39.12_{ \pm 4.21}$ | $-72_{ \pm 7.61}$ | $-25.07_{ \pm 5.71}$ | $16.88_{ \pm 5.11}$ | $0.08_{ \pm 0.01}$ |
| w/o $\alpha$, uncertainty | $44.87_{ \pm 4.81}$ | $-73_{ \pm 12.99}$ | $-30.59_{ \pm 3.80}$ | $20.50_{ \pm 1.97}$ | $0.09_{ \pm 0.01}$ |
| w/o Grounding | $47.71_{ \pm 6.73}$ | $-77_{ \pm 10.64}$ | $-32.11_{ \pm 4.24}$ | $21.60_{ \pm 3.12}$ | $0.11_{ \pm 0.02}$ |


We conducted an ablation study in Table V to investigate the impact of dynamically adjusted grounding rates $\alpha$ on simto-real training. We activated the uncertainty quantification module EDL and manually set $\alpha$ values ranging from 0.2 to 0.8. In this study, if the model's uncertainty output $u$ was less than the static $\alpha$, the action was grounded; otherwise, it was rejected as in Algorithm 1. We compared these results with UGAT, which dynamically adjusts $\alpha$ based on uncertainty. Notably, UGAT significantly improved model performance.

TABLE V: Static vs dynamic $\alpha$ on $V 1$
| $\alpha$ | $A T T_{\Delta} (\Delta \downarrow)$ | $T P_{\Delta} (\Delta \uparrow)$ | Reward $_{\Delta} (\Delta \uparrow)$ | Queue $_{\Delta} (\Delta \downarrow)$ | Delay $_{\Delta}$ ( $\Delta \downarrow$ ) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| dynamic | $\mathbf{3 3 . 4 9}_{ \pm \mathbf{3 . 6 1}}$ | $\boldsymbol{-} \mathbf{5 2}_{ \pm \mathbf{4 . 5 8}}$ | -19.94 ${ }_{ \pm} 3.08$ | $\mathbf{1 3 . 4 7}_{\mathbf{\pm 2 . 0 4}}$ | $\mathbf{0 . 0 5}_{\mathbf{\pm 0 . 0 1}}$ |
| 0.2 | $68.59_{ \pm 7.14}$ | $-117_{ \pm 12.53}$ | $-40.42_{ \pm 3.92}$ | $27.11_{ \pm 4.29}$ | $0.12_{ \pm 0.05}$ |
| 0.4 | $55.87_{ \pm 7.83}$ | $-73_{ \pm 13.01}$ | $-30.69_{ \pm 4.54}$ | $20.30_{ \pm 3.28}$ | $0.12_{ \pm 0.01}$ |
| 0.5 | $39.12_{ \pm 4.21}$ | $-72_{ \pm 7.61}$ | $-25.07_{ \pm 5.71}$ | $16.88_{ \pm 5.11}$ | $0.08_{ \pm 0.01}$ |
| 0.6 | $47.09_{ \pm 2.79}$ | $-77_{ \pm 4.68}$ | $-34.11_{ \pm 3.99}$ | $21.31_{ \pm 2.38}$ | $0.10_{ \pm 0.03}$ |
| 0.8 | $48.53_{ \pm 6.70}$ | $-85_{ \pm 9.17}$ | $-37.85_{ \pm 6.23}$ | $25.60_{ \pm 2.91}$ | $0.11_{ \pm 0.01}$ |


4) Different Uncertainty Methods in UGAT: In our previous experiments, we utilized EDL [12] for uncertainty quantification. To gain deeper insights into the benefits of
model uncertainty, we conducted additional experiments using various uncertainty quantification methods, namely, EDL, Concrete Dropout [6], and Deep Ensembles [7]. We compared these methods with w/o that excluded the uncertainty module shown in Fig. 3, smaller $A T T_{\Delta}$ and larger $T P_{\Delta}$ is better, which demonstrate model uncertainty quantification methods narrow the performance gap, with EDL outperforming the others, validating its use in UGAT.

![](https://cdn.mathpix.com/cropped/19ae3df8-f446-4bc5-9ee5-e7e0c46670e1-6.jpg?height=329&width=810&top_left_y=535&top_left_x=217)
Fig. 3: Uncertainty investigation across 4 methods on $V 1$

## V. Related Work

a) Sim-to-real Transfer: The literature on sim-to-real transfer [13] can be generally categorized into three groups. The domain randomization [14] aims to learn policies that are resilient to changes in the environment. The domain adaptation [15] tackles the domain distribution shift problem by unifying the source domain and the target domain features that mainly applied in the perception of robots [16], whereas in TSC, the gap is mainly from the dynamics. The grounding methods, improve the accuracy of the simulator concerning the real world by correcting simulator bias. Grounded Action Transformation [8] induces the dynamics of the simulator to match reality-grounded action, [17], [18], [19] further explore modeling the stochasticity when grounding, applying RL, and Imitation from observation (IfO) techniques to advance grounding. Inspired by the above work, UGAT leverages uncertainty quantification to enhance action transformation.
b) Uncertainty Quantification: Effective uncertainty quantification (UQ) is essential in current deep learning methods to grasp model limitations and enhance model acceleration and accuracy. Gaussian Process (GPs) [20] is a non-parametric approach for quantifying uncertainty, while another line of research involves using prior distributions on model parameters to estimate uncertainty during training [21]. Evidential Deep Learning (EDL) [12], MC dropout [6], and Deep Ensembles [7] are representative methods that leverage parametric models. This paper experiments on EDL, MC dropout, and Deep Ensembles to explore their benefits.

## VI. Conclusion

In this paper, we identify the performance gap in traffic signal control problems and introduce UGAT, an uncertaintyaware grounding action transformation method, to dynamically adapt actions in simulations. Our experiments confirm that UGAT effectively reduces the performance gap with improved stability. This work represents progress in enhancing the real-world applicability of RL-based traffic signal control models, our code can be found at https://github.com/DaRL-LibSignal/UGAT.git

## References

[1] M. Noaeen, A. Naik, L. Goodman, J. Crebo, T. Abrar, Z. S. H. Abad, A. L. Bazzan, and B. Far, "Reinforcement learning in urban network traffic signal control: A systematic literature review," Expert Systems with Applications, p. 116830, 2022.
[2] Y. Jiang, T. Zhang, D. Ho, Y. Bai, C. K. Liu, S. Levine, and J. Tan, "Simgan: Hybrid simulator identification for domain adaptation via adversarial reinforcement learning," in 2021 IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2021, pp. 2884-2890.
[3] H. Zhang, S. Feng, C. Liu, Y. Ding, Y. Zhu, Z. Zhou, W. Zhang, Y. Yu, H. Jin, and Z. Li, "Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario," in The world wide web conference, 2019, pp. 3620-3624.
[4] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2018, pp. 2496-2505.
[5] H. D. Kabir, A. Khosravi, M. A. Hosen, and S. Nahavandi, "Neural network-based uncertainty quantification: A survey of methodologies and applications," IEEE access, vol. 6, pp. 36218-36 234, 2018.
[6] Y. Gal, J. Hron, and A. Kendall, "Concrete dropout," Advances in neural information processing systems, vol. 30, 2017.
[7] B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," Advances in neural information processing systems, vol. 30, 2017.
[8] J. Hanna and P. Stone, "Grounded action transformation for robot learning in simulation," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 31, no. 1, 2017.
[9] H. Mei, X. Lei, L. Da, B. Shi, and H. Wei, "Libsignal: An open library for traffic signal control," arXiv preprint arXiv:2211.10649, 2022.
[10] P. A. Lopez, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner, and E. Wießner, "Microscopic traffic simulation using sumo," in 2018 21st international conference on intelligent transportation systems (ITSC). IEEE, 2018, pp. 2575-2582.
[11] H. Wei, G. Zheng, V. Gayah, and Z. Li, "Recent advances in reinforcement learning for traffic signal control: A survey of models and evaluation," ACM SIGKDD Explorations Newsletter, vol. 22, no. 2, pp. 12-18, 2021.
[12] M. Sensoy, L. Kaplan, and M. Kandemir, "Evidential deep learning to quantify classification uncertainty," Advances in neural information processing systems, vol. 31, 2018.
[13] W. Zhao, J. P. Queralta, and T. Westerlund, "Sim-to-real transfer in deep reinforcement learning for robotics: a survey," in 2020 IEEE symposium series on computational intelligence (SSCI). IEEE, 2020, pp. 737-744.
[14] J. P. Tobin, Real-World Robotic Perception and Control Using Synthetic Data. University of California, Berkeley, 2019.
[15] E. Tzeng, J. Hoffman, N. Zhang, K. Saenko, and T. Darrell, "Deep domain confusion: Maximizing for domain invariance. arxiv 2014," arXiv preprint arXiv:1412.3474, 2019.
[16] S. James, P. Wohlhart, M. Kalakrishnan, D. Kalashnikov, A. Irpan, J. Ibarz, S. Levine, R. Hadsell, and K. Bousmalis, "Sim-to-real via sim-to-sim: Data-efficient robotic grasping via randomized-to-canonical adaptation networks," in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2019, pp. 12627-12 637.
[17] S. Desai, H. Karnan, J. P. Hanna, G. Warnell, and P. Stone, "Stochastic grounded action transformation for robot learning in simulation," in IEEE/RSJ International Conference on Intelligent Robots and Systems(IROS 2020), October 2020.
[18] H. Karnan, S. Desai, J. P. Hanna, G. Warnell, and P. Stone, "Reinforced grounded action transformation for sim-to-real transfer," in IEEE/RSJ International Conference on Intelligent Robots and Systems(IROS 2020), October 2020.
[19] S. Desai, I. Durugkar, H. Karnan, G. Warnell, J. Hanna, and P. Stone, "An imitation from observation approach to transfer learning with dynamics mismatch," in Proceedings of the 34th International Conference on Neural Information Processing Systems (NeurIPS 2020), December 2020.
[20] M. Seeger, "Gaussian processes for machine learning," International journal of neural systems, vol. 14, no. 02, pp. 69-106, 2004.
[21] Y. Xue, S. Cheng, Y. Li, and L. Tian, "Reliable deep-learning-based phase imaging with uncertainty quantification," Optica, vol. 6, no. 5, pp. 618-629, 2019.

[^0]:    Hua Wei with Longchao Da, Hao Mei, are at School of Computing and Augmented Intelligence (SCAI), Arizona State University, USA, \{hua.wei, longchao, hmei7\}@asu.edu. Romir Sharma is with the West Windsor-Plainsboro High School South, West Windsor, USA, sharmaromir@gmail.com

    The work was partially supported by NSF award \#2153311. The views and conclusions contained in this paper are those of the authors and should not be interpreted as representing any funding agencies.

