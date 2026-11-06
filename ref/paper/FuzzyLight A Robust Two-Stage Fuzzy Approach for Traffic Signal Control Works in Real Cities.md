# FuzzyLight: A Robust Two-Stage Fuzzy Approach for Traffic Signal Control Works in Real Cities 

Mingyuan Li*<br>College of Cyberspace Security, Beijing University of Posts and Telecommunications, Beijing, China<br>henryli_i@bupt.edu.cn

Jiahao Wang*<br>College of Cyberspace Security, Beijing University of Posts and Telecommunications, Beijing, China<br>jhwang@bupt.edu.cn

Bo Du<br>Department of Business Strategy and Innovation, Griffith University, Brisbane, Australia<br>bo.du@griffith.edu.au

Jun Shen<br>School of Computing and Information Technology, University of Wollongong, Wollongong, Australia jshen@uow.edu.au

Qiang Wu ${ }^{\dagger}$<br>Collaborative Innovation Center for Western Ecological Safety, Lanzhou University Lanzhou, China wuq17@lzu.edu.cn


#### Abstract

Effective traffic signal control (TSC) is crucial in mitigating urban congestion and reducing emissions. Recently, reinforcement learning (RL) has been the research trend for TSC. However, existing RL algorithms face several real-world challenges that hinder their practical deployment in TSC: (1) Sensor accuracy deteriorates with increased sensor detection range, and data transmission is prone to noise, potentially resulting in unsafe TSC decisions. (2) During the training of online RL, interactions with the environment could be unstable, potentially leading to inappropriate traffic signal phase (TSP) selection and traffic congestion. (3) Most current TSC algorithms focus only on TSP decisions, overlooking the critical aspect of phase duration, affecting safety and efficiency. To overcome these challenges, we propose a robust two-stage fuzzy approach called FuzzyLight, which integrates compressed sensing and RL for TSC deployment. FuzzyLight offers several key contributions: (1) It employs fuzzy logic and compressed sensing to address sensor noise and enhances the efficiency of TSP decisions. (2) It maintains stable performance during training and combines fuzzy logic with RL to generate precise phases. (3) It works in real cities across 22 intersections and demonstrates superior performance in both realworld and simulated environments. Experimental results indicate that FuzzyLight enhances traffic efficiency by 48\% compared to expert-designed timings in the real world. Furthermore, it achieves state-of-the-art (SOTA) performance in simulated environments using six real-world datasets with transmission noise. The code and deployment video are available at the URL ${ }^{1}$.


[^0]
## CCS Concepts

- Computer systems organization → Real-time systems; • Computing methodologies;

## Keywords

traffic signal control, reinforcement learning, fuzzy logic, Fuzzy-Light, real-world

## ACM Reference Format:

Mingyuan Li, Jiahao Wang, Bo Du, Jun Shen, and Qiang Wu. 2025. Fuzzy-Light: A Robust Two-Stage Fuzzy Approach for Traffic Signal Control Works in Real Cities. In Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1 (KDD '25), August 3-7, 2025, Toronto, ON, Canada. ACM, New York, NY, USA, 12 pages. https: //doi.org/10.1145/3690624.3709393

## KDD Availability Link:

The source code of this paper has been made publicly available at https: //doi.org/10.1145/3690624.3709393.

## 1 Introduction

![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-01.jpg?height=155&width=791&top_left_y=1809&top_left_x=1126)
Figure 1: Using sensing devices (radar and cameras) to get vehicle data. Then, the data input to the TSC algorithm is susceptible to noise interference.

Motivations. Real-time adaptive traffic signal control (TSC) enhances urban transportation network efficiency [30, 34, 35, 46]. In real-world TSC deployments (as shown in Figure 1), existing solutions [22] utilize terminal sensing devices like radars and cameras to capture real-time traffic data. These data are then processed and transmitted to the TSC algorithm, which determines the appropriate traffic signal phase (TSP) or phase duration. However, the transmission process is vulnerable to noise interference from
various sources, including adverse weather conditions [32] and network factors [9]. Noise-affected data can lead to incorrect TSP or phase duration, potentially causing traffic congestion and safety hazards [12, 29].

Most current reinforcement learning (RL) TSC methods rely on online learning, which requires a trial-and-error process with neural networks to determine the appropriate TSP. This dependence on real-time interaction during training could result in inefficient phase selections, which exacerbates traffic congestion. Furthermore, most RL-based methods focus solely on TSP selection without specifying phase duration. Generating appropriate phase duration is crucial for enhancing driver anticipation, preventing sudden road incidents, and improving TSC safety [23]. It also allows better adaptation to current road conditions, thus increasing vehicle throughput [44].

Challenges. Recent RL advances have enabled TSC algorithms to surpass traditional rule-based methods. However, existing RLbased TSC algorithms face several real-world challenges that hinder their practical deployment:
(1) Sensor accuracy deteriorates with increased detection range, and data transmission is prone to noise, potentially resulting in poor TSC performance. Although compressed sensing technology has shown promise in noise suppression through sparse representation and regularization techniques [3, 11, 21], it faces limitations in TSC applications. Real-time traffic flow data often lacks the necessary sparsity, and sensors have limited detection ranges [39]. Expanding detection areas significantly increases deployment costs. Notably, the optimal TSC performance is achieved using vehicle information within a specific range [38].
(2) The training process of RL requires extensive interaction with the intersection environment, leading to inefficiencies in training and limited generalization to diverse traffic scenarios. Traditional RL-based TSC algorithms often need millions of interactions with the environment to converge [36], which is impractical for real-world deployment. Moreover, these algorithms typically struggle to generalize across different intersection layouts and traffic patterns [5]. Recent work has attempted to address these issues through transfer learning [26] and meta-learning [41] approaches, but challenges remain in achieving efficient training and robust generalization across a wide range of urban traffic conditions.
(3) Most current TSC algorithms focus exclusively on TSP decision, overlooking the critical aspect of phase duration. This oversight affects both driver and pedestrian efficiency. Existing online TSC DRL algorithms primarily output TSP decisions. Methods for determining phase duration often rely on preset configurations based on expert experience [24, 42, 43, 45], failing to adjust green light durations based on real-time traffic data. These approaches can result in underutilized or insufficient green light times, leading to idle periods that reduce traffic efficiency or cause congestion and delays.

Contributions. In this paper, we propose FuzzyLight, a robust two-stage fuzzy approach that integrates compressed sensing and RL for TSC. FuzzyLight leverages fuzzy logic [40] to handle uncertainty and imprecision in TSC. Integrating multiple factors (e.g., traffic flow and expert knowledge) and employing diverse rules and fuzzification functions offer a comprehensive solution to address various TSC challenges efficiently. Our main contributions are summarized as following:
(1) Noise-resistant TSC with effective sensor range: We combine fuzzy logic with compressed sensing to effectively mitigate transmission noise, improve robustness, and guide optimal sensor deployment. Moreover, we introduce the concept of an effective sensor detection range for TSC. Within this range, traffic data is transformed into a sparse matrix, enhancing processing efficiency while preserving critical information.
(2) Two-stage fuzzy approach for efficient and stable TSC: FuzzyLight employs a novel two-stage process: (a) fuzzy rules for appropriate TSP selection, and (b) a fuzzy function integrated with RL for precise phase duration prediction. This approach ensures high performance and stability during training while adapting to real-time traffic flow for enhanced efficiency.
(3) Superior performance in real-world and simulated environments: FuzzyLight demonstrates up to 48\% efficiency improvement over expert-designed systems across 22 intersections in two real-world cities. In simulated environments using CityFlow, it achieves competitive or state-of-the-art (SOTA) results on multiple datasets, surpassing baseline algorithms. FuzzyLight also exhibits better generalizability, outperforming solid baseline methods.

## 2 Background

### 2.1 Traffic Signal Control

A traffic network comprises multiple intersections, each with various lanes facilitating vehicle movement across the intersection, including turning left, proceeding straight, or turning right.

An incoming lane is defined as a lane where vehicles enter an intersection, while an outgoing lane facilitates the exit of vehicles. The set of incoming lanes at intersection $i$ is denoted as $\mathcal{L}_{i}^{i n}$.

![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-02.jpg?height=468&width=881&top_left_y=1463&top_left_x=1100)
Figure 2: Definitions of traffic signal control.

Traffic movement refers to vehicles crossing an intersection in a specified direction: left, straight, or right. As illustrated in Figure 2(b), each intersection typically supports twelve traffic movements, eight pivotal in formulating signal phases.

A traffic signal phase comprises a set of permitted traffic movements. As depicted in Figure 2(c), we consider 12 traffic movements, and $p_{i}$ represnts the $i-t h$ TSP . In this configuration, we use four distinct TSP phases.

The phase duration, denoted by $t_{\text {duration }}$, corresponds to the period during which the traffic light remains green. This parameter is critical to optimizing traffic flow at intersections.

![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-03.jpg?height=1087&width=1579&top_left_y=288&top_left_x=273)
Figure 3: The overall structure of FuzzyLight. FuzzyLight consists of two stages. First, it combines compressive sensing and fuzzy logic to denoise and transmit sensor data, ensuring robustness. Then, it uses fuzzy rule to select the appropriate phase. Second, it uses neural network membership function and defuzzification functions to output the precise phase duration.

The state representation of each intersection is based on individual lanes, including metrics such as the total number of vehicles per lane $\left(x(l), l \in \mathcal{L}_{i}^{i n}\right)$, segmentation of each lane defined as $x_{i}(l)$ with segments spaced $m$ meters apart, and the queue length, which measures the number of waiting vehicles $\left(q(l), l \in \mathcal{L}_{i}^{i n}\right)$.

### 2.2 Fuzzy Logic

Fuzzy logic is a reasoning method based on fuzzy set theory designed to handle uncertainty and vagueness in information [10, 17]. Unlike classical binary logic, fuzzy logic allows elements in a set to have partial membership degrees from membership functions, rather than just zeros or ones. By employing fuzzy logic, we can better capture the fuzzy and vague relationships and rules in complex systems, making it an effective tool for dealing with uncertainty in real-world environments.

The fuzzyification technique involves transforming input into fuzzy sets $F_{i}$ and $U_{i}$, it can be a neural network or any other membership function [1, 2]. Simple inputs refer to the information obtained from the traffic network, such as queue lengths.

Reasoning Engine pertains to the determination of which specific fuzzy rule is to be executed in a given context. Fuzzy Rules [14] contain a set of rules in the form of IF-THEN conditions:

$$
\begin{aligned}
& \text { For rules }=1,2, \ldots, N: \\
& \text { if } x_{1} \in F_{1}, x_{2} \in F_{2} \\
& \text { Then } \mathrm{y} \text { is } U_{i}, i=1, . ., N
\end{aligned}
$$

where $x$ and $y$ are inputs and outputs, $F$ and $U$ denote fuzzy sets.
Defuzzification is a step in fuzzy logic that transforms the fuzzy set into accurate output. It performs the defuzzification process in which the membership relations of fuzzy sets are mapped to actual values, converting the fuzzy output into a clear, concrete, and non-fuzzy result for subsequent decision or control operations.

### 2.3 Compressed Sensing

Compressed Sensing [11] is an advanced signal processing technique that enables the reconstruction of signals from a small number of measurements. The principles of compressed sensing can be represented by the following equation:

$$
y=A x+\eta
$$

where $A \in \mathbb{R}^{m \times n}$ is the observation matrix, $y$ is the observed signal, $x \in \mathbb{R}^{n}$ is the original signal, and $\eta \in \mathbb{R}^{m}$ represents the noise interference. Given the observed signal $y$ and the observation matrix $A$, we aim to recover the original signal $x$ with far fewer observations than required by the Nyquist sampling theorem. To solve
this underdetermined problem, we assume that $x$ is sparse. This transforms the optimization problem into the following equation:

$$
\min _{x}\|x\|_{1} \quad \text { subject to } \quad\|y-A x\|_{2} \leq \delta
$$

And $\delta$ is the upper limit of noise estimation. Using the Basis Pursuit Denoising (BPDN) algorithm [28], we can recover the original signal $\hat{x}$ and allow some error $\delta$ between $\hat{x}$ and $x$. This approach leverages the sparsity of $x$ to find the solution that best fits the observed data $y$ while minimizing the impact of noise $\eta$.

### 2.4 Reinforement Learning

The Markov decision process (MDP) is defined as $M=(S, A, P, r, \gamma)$, where $S$ denotes a set of states, $A$ is a set of actions, $P$ defines a transition probability, $r$ is a reward function, and $\gamma(\gamma \in[0,1])$ is a discount factor. The RL algorithm usually learns a policy $\pi$ online for MDP to determine the best action $a(a \in A)$ considering the given state $s(s \in S)$. The objective of RL is to maximize the expected return $G_{t}$ at time $t$ :

$$
G_{t}=\sum_{t=0}^{+\infty} \gamma^{n} r_{t}
$$

## 3 Methods

In this section, we elucidate the structure and functionality of our proposed FuzzyLight model, which is segmented into two distinct stages: Fuzzy Phase Inference and Fuzzy Duration Inference. These stages are designed to generate the TSP and their respective durations (as shown in Figure 3).

### 3.1 Fuzzy Phase Inference

The Fuzzy Phase Inference stage employs compressed sensing techniques to process data into a sparse matrix format and subsequently defuzzifies it to extract accurate traffic data (vehicle information). The system uses fuzzy logic rules to determine the optimal TSP for the current traffic conditions.
3.1.1 Fuzzification: membership function with compressed sensing. Initially, to meet the requirements of compressed sensing, a negotiation between the sensor and the traffic signal controller establishes a random matrix $A \in \mathbb{R}^{z \times n}$. Following this, we construct the sensor data into a sparse matrix $X \in \mathbb{R}^{n \times m}$ to fulfill the sparsity condition essential for effective compressed sensing. It represents the number of waiting vehicles in all lanes, where $n$ represents the number of entry lanes at the intersection $\mathcal{L}^{i n}$, and $m=\frac{E R}{s \text { lice }}$. In this matrix, slice $=v_{l}+$ safe $_{l}$, where $v_{l}$ is the vehicle length, enhancing the sparsity, and safe $_{l}$ is the safety distance between vehicles. The ER denotes the effective observation range used to calibrate the sensor deployment, optimizing cost and performance.

Next, the distance $d_{i}$ of each vehicle in lane $i$ from the stop line is measured using sensors (e.g., radar, cameras). These measurements are used to populate the sparse matrix as per the membership functions:

$$
X[i, j]= \begin{cases}1 & \text { if } j<\frac{d_{i}}{\text { slice }}<j+1, \\ 0 & \text { else }\end{cases}
$$

The processed data $y=A X$ is transmitted from the sensors to the traffic signal controller. During transmission, noise $\eta \in \mathbb{R}^{z \times m}$ can interfere, resulting in $y^{\prime}=A X+\eta$. Compressed sensing is applied to reconstruct the original data $\hat{X}$ according to Equation 2.
3.1.2 Defuzzification: denoising function and fuzzy rules for TSP. Subsequently, a defuzzification function is applied to obtain precise vehicle information:

$$
X_{\text {defuzi }}=\operatorname{round}(\max (\hat{X}, 0))
$$

where round signifies rounding up to the nearest integer. Based on $X_{\text {defuzi }}$, the number of waiting vehicles for each phase $W V_{p_{i}}$ is calculated, and fuzzy rules (detailed in Algorithm 1 lines 7-9) are used to determine the phase $p_{\text {dynamic }}$ corresponding to the largest number of waiting vehicles.

The specific procedures are detailed further in Algorithm 1.

```
Algorithm 1 Fuzzy Phase Inference Algorithm
    Input: Vehicle distance \(d_{i}\), incoherence matrix \(A \in \mathbb{R}^{z \times n}\)
Output: Signal phase \(p_{\text {dynamic }}\)
    Construct sparse matrix \(X\) using Eq. 4.
    Acquire data \(y=A X\).
    Transmit \(y\) and receive noisy data \(y^{\prime}=A X+\eta\).
    Reconstruct data \(\hat{X}\) using compressed sensing (Eq. 2).
    Apply defuzzification to get precise vehicle data \(X_{\text {defuzi }}\) (Eq. 5).
    Calculate waiting vehicles \(W V_{p_{i}}\) for each phase from \(X_{\text {defuzi }}\).
    if \(W V_{p_{i}} \geqslant \max \left(W V_{p_{j}}\right), i \neq j\) then
        return \(p_{\text {dynamic }}=p_{i}\)
    end if
```


### 3.2 Fuzzy Duration Inference

Fuzzy Duration Inference is also guided by fuzzy logic and RL process to calculate the phase duration. Here, we design a neural network fuzzy membership function to fuzzify the number of waiting vehicles in segments to the [0,1] interval. Then, the defuzzification function and RL process are designed to output the precise phase duration.
3.2.1 Fuzzification: Neural network fuzzy membership function (NNFM). Lane Embedding Layer: First, we extract the number of vehicles of different segments (seg $=k *$ slice) of each traffic movement by recovered vehicle matrix $\hat{X}$. Where $k$ defines the length of the segment within each lane. To allow more capacity in feature extraction, each segment of the lane is embedded from one-dimensional into a higher dimensional latent space using a layer of multi-layer perception (MLP):

$$
h_{e m b e d}(l)=\sigma\left(\hat{X}_{e} * W_{e}+b_{e}\right)
$$

where $\hat{X}_{e} \in \mathbb{R}^{m \times n}$ is lane embedding matrix and $\hat{X}_{e}=x_{i}(l)$. One row $\left(x_{i}, i=1,2, \ldots, m\right)$ expresses the number of waiting vehicles in the segment of each lane. $W_{e} \in \mathbb{R}^{n \times d}$ and $b_{e} \in \mathbb{R}^{m \times d}$ are weight matrix and bias vector to learn, respectively. $\sigma$ is the sigmoid function.
Multihead Attention Layer: To focus on information about vehicles in different segments. A multi-head-attention (MHA) layer is used to understand the impact of different segments:

$$
\begin{gathered}
h_{\text {con }}(l)=\operatorname{Concat}\left(h_{\text {embed }}\left(l_{j}\right), h_{\text {embed }}\left(l_{k}\right)\right), l_{j}, l_{k} \in \mathcal{L}_{i}^{\text {in }} \\
h_{\text {att }}(p)=\operatorname{Mean}\left(M H A\left(h_{\text {con }}\left(l_{j}\right), h_{\text {con }}\left(l_{j}\right)\right)\right), l_{j} \in \mathcal{L}_{i}^{\text {in }}
\end{gathered}
$$

where $l_{j}, l_{k}$ are the lanes corresponding to the phase pair, and $\mathcal{L}_{i}^{i n}$ is the set of participating entering lanes.
Lane Fusion Layer: To learn the segment information of the lanes corresponding to different phase pairs. We concat the lane attention information of each phase pair and multiply it with the one hot phase vector:

$$
\begin{array}{r}
h_{\text {fusion }}(p)=\text { Multiply }\left(p_{\text {onehot }}, \text { Concat }\left(h_{\text {att }}\right),\right. \\
\left.\left.\qquad\left(p_{1}\right), h_{\text {att }}\left(p_{2}\right), . ., h_{\text {att }}\left(p_{i}\right)\right)\right), p_{i} \in \mathcal{P}
\end{array}
$$

where $p_{\text {onehot }} \in \mathbb{R}^{1 \times n}$ is phase output from fuzzy phase inference and $n$ is the number of phase.
Multilayer Perceptron (MLP): Then, using two linear layers and Relu function to output the embedding hidden layer:

$$
\begin{array}{r}
h_{\text {layer }_{1}}(p)=\operatorname{relu}\left(h_{\text {fusion }}(p) * W_{c}+b_{c}\right) \\
h_{\text {final }^{2}}(p)=\operatorname{relu}\left(h_{\text {layer }_{1}}(p) * W_{d}+b_{d}\right)
\end{array}
$$

Finally, using the sigmoid function to blur the input features into the [0,1] interval:

$$
h_{\text {fuzzi }}(p)=\operatorname{sigmoid}\left(h_{\text {final }}(p)\right)
$$

3.2.2 Defuzzification: TSP duration defuzzification function and RL process. Next, we design a new defuzzification function to output precise phase duration:

$$
t_{\text {duration }}=\operatorname{clip}\left(h_{\text {fuzzi }} * \text { refer duration }+\epsilon, \text { low, high }\right)
$$

Where the $O U$ noise [25] $\epsilon$ is used for enhancing phase duration exploration. The refer duration is calculated by maximum lane length MaxLaneLength divided by maximum lane speed MaxLaneSpeed: refer duration $=\frac{\text { MaxLaneLength }}{\text { MaxLaneSpeed }}$.

We clip the phase duration to a maximum and minimum value to guarantee safety. To ensure pedestrian safety, set the pedestrian crossing time as the minimum duration of green lights low.

To output the phase duration according to the real-time traffic flow more accurately, we design the RL module based on the Deep Deterministic Policy Gradient(DDPG) [25] to update the fuzzy neural network $\mu_{\theta}$. The actor and critic networks have the same hidden layers, but the final MLP layer differs between them. The actor network parameters are updated by the following equation, $N$ is the sample size:

$$
\nabla_{\theta} J \approx \frac{1}{N} \sum_{i=1}^{N}\left(\left.\nabla_{\theta} \mu_{\theta}\left(s_{i}\right) Q_{w}\left(s_{i}, h_{f u z z i}\right)\right|_{h_{f u z z i}=\mu_{\theta}\left(s_{i}\right)}\right) .
$$

The critic network parameters are updated by the following equation, $s_{i+1}$ is the next state observed from the environment:

$$
\begin{aligned}
L_{i} & =r_{i}+\gamma Q_{w^{-}}\left(s_{i+1}, \mu_{\theta^{-}}\left(s_{i+1}\right)\right), \\
L_{c r i t i c} & =\frac{1}{N} \sum_{i=1}^{N}\left(L_{i}-Q_{w}\left(s_{i}, h_{f u z z i}^{i}\right)\right)^{2}
\end{aligned}
$$

Both the actor and critic networks are updated by function:

$$
\begin{aligned}
w^{-} & =\tau w+(1-\tau) w^{-} \\
\theta^{-} & =\tau \theta+(1-\tau) \theta^{-}
\end{aligned}
$$

where $w^{-}$and $\theta^{-}$are parameters of critic and actor target networks, respectively.

The detailed algorithm is shown in Algorithm 2.
The state, action, and reward are defined below:

```
Algorithm 2 Fuzzy duration inference
Initialize: Actor network \(\mu_{\theta}\), Critic network \(Q_{w}\), OU noise \(\epsilon\) for
        exploration, recover data \(\hat{X}\), Replay buffer \(\mathcal{R}\).
Output: Target actor and critic network \(\mu_{\theta^{-}}, Q_{w^{-}}\), real-time phase
duration \(t_{\text {duration }}: \theta^{-} \leftarrow \theta, w^{-} \leftarrow w\)
    while Each step in environment do
        Get state \(s\) by \(\hat{X}\) from each intersection.
        Fuzzify \(s\) to \(h_{f u z z i}\) by NNFM.
        Get \(\left(s, h_{\text {fuzzi }}, r, s^{\prime}\right)\) put it into buffer \(\mathcal{R}\).
        for Each episode in epochs do
            Sample data from replay buffer \(\mathcal{R}\).
            Update critic network by Eq.(14).
            Update actor network (NNFM) by Eq.(13).
            Update target network by Eq.(15).
        end for
        Defuzzify \(s\) and get phase time \(t_{\text {duration }}\) by Eq.(12).
    end while
```

- State. The state is the number of waiting vehicles in each segment $s=x_{i}(l)$.
    - Action. The action is $h_{\text {fuzzi }}$ for Eq.(12).
    - Reward. Negative queue length $r_{i}=\sum-q(l), l \in \mathcal{L}_{i}^{\text {in }}$ is denoted as the reward.

Detailed structures and hyperparameters of the FuzzyLight are shown in Appendix B.

## 4 Experiments

We conduct extensive experiments in real-world and simulated environments. Moreover, we demonstrate the performance of Fuzzy-Light on a scalable and generalizable platform for city-level TSC and heterogeneous intersections.

### 4.1 Environments

We have two types of environments for experiments: real-world environment and simulated environment.

## Real-world environment:

- City1 dataset: The road network has 4 (2 × 2) intersections. Each intersection is four-way, with two 400-meter (East-West) and two 800-meter (South-North) roads.
- City2 dataset: The road network has 18 (1 × 14 and 1 × 4) intersections. Each intersection has three lanes in the northsouth direction. In the east-west direction, the number of lanes is uneven, with some having 2 or 3 lanes. The lane lengths vary, being either 400 or 800 meters. The intersections are either four-way or three-way junctions.

## Simulated environment:

- JiNan datasets: The road network has $12(3 \times 4)$ intersections. Each intersection is four-way, with two 400-meter (East-West) roads and two 800-meter (South-North) roads .
- HangZhou datasets: The road network has 16 (4 × 4) intersections. Each intersection is four-way, with two 800-meter (East-West) roads and two 600-meter (South-North) roads.

![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-06.jpg?height=303&width=1704&top_left_y=299&top_left_x=211)
Figure 4: Performance in the real world across two cities during three different time periods (peak, normal, off-peak).

Table 1: Performance of all methods attacked by guassian noise (with max scale) in JiNan, HangZhou in terms of ATT. From top to bottom, the methods are conventional, RL-based for TSP and phase duration and FuzzyLight. The shorter the ATT, the better.
| Method | JiNan |  |  | HangZhou |  | New York |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1 | 2 | 3 | 1 | 2 | 1 |
| FixedTime | 428.11 ± 0.00 | $368.76 \pm 0.00$ | 383.01 ± 0.00 | 495.57 ± 0.00 | 406.65 ± 0.00 | 1507.12 ± 0.00 |
| MaxPressure | 312.00 ± 0.00 | $298.23 \pm 0.00$ | 290.24 ± 0.00 | $355.55 \pm 0.00$ | 368.87 ± 0.00 | $1274.50 \pm 0.00$ |
| Efficient-MP | 321.40 ± 0.00 | 298.09 ± 0.00 | $293.47 \pm 0.00$ | $353.88 \pm 0.00$ | $367.63 \pm 0.00$ | $1254.43 \pm 0.00$ |
| MPLight | $403.73 \pm 42.35$ | $501.67 \pm 107.24$ | $385.49 \pm 17.74$ | $554.31 \pm 83.64$ | $396.26 \pm 10.75$ | $1476.65 \pm 112.48$ |
| CoLight | $353.76 \pm 11.16$ | $324.3 \pm 11.28$ | $334.9 \pm 28.59$ | $369.58 \pm 11.24$ | $382.35 \pm 13.79$ | $1225.41 \pm 139.16$ |
| Efficient-MPLight | $498.75 \pm 84.15$ | $359.59 \pm 10.23$ | $526.76 \pm 17.46$ | $454.86 \pm 58.61$ | $388.51 \pm 10.41$ | $1739.95 \pm 340.3$ |
| Efficient-CoLight | $365.24 \pm 16.89$ | $329.76 \pm 14.47$ | $345.69 \pm 16.43$ | $399.85 \pm 29.13$ | $382.93 \pm 10.03$ | $1597.99 \pm 153.87$ |
| DuaLight | $321.14 \pm 9.14$ | $301.54 \pm 8.14$ | $289.41 \pm 9.41$ | $385.13 \pm 21.96$ | $361.51 \pm 31.17$ | $1477.31 \pm 216.31$ |
| Advanced-MP | $320.99 \pm 0.00$ | $298.28 \pm 0.00$ | $289.37 \pm 0.00$ | $351.60 \pm 0.00$ | $363.70 \pm 0.00$ | $1219.24 \pm 0.00$ |
| Advanced-MPLight | $404.34 \pm 22.94$ | $358.37 \pm 29.82$ | $373.53 \pm 41.09$ | $422.33 \pm 34.46$ | $382.89 \pm 34.06$ | $1743.19 \pm 99.84$ |
| Advanced-CoLight | $379.06 \pm 17.6$ | $342.89 \pm 20.93$ | $322.06 \pm 6.33$ | $390.05 \pm 18.09$ | $411.41 \pm 19.85$ | $1548.34 \pm 193.47$ |
| MPCycleTime | $313.79 \pm 0.00$ | $303.86 \pm 0.00$ | $292.56 \pm 0.00$ | $326.62 \pm 0.00$ | $351.29 \pm 0.00$ | $1286.50 \pm 0.00$ |
| DynamicLight | $355.38 \pm 17.66$ | $369.34 \pm 19.01$ | $325.17 \pm 14.96$ | $397.07 \pm 8.01$ | $389.61 \pm 10.75$ | 1624.73 ± 39.34 |
| FuzzyLight | $\mathbf{2 6 4 . 3 9} \pm \mathbf{5 . 6 5}$ | $\mathbf{2 5 1 . 3 8} \boldsymbol{\pm} \mathbf{6 . 3 2}$ | $\mathbf{2 5 4 . 8 6} \boldsymbol{\pm} \mathbf{8 . 8 7}$ | $\mathbf{2 8 4 . 7 8} \boldsymbol{\pm} \mathbf{1 . 2 9}$ | $303.56 \pm 2.57$ | $\mathbf{1 1 2 9 . 8 4} \boldsymbol{\pm} \mathbf{9 . 2}$ |


- New York datasets: There are 196 (28 × 7) intersections of Manhattan with open-source taxi trip data.

### 4.2 Evaluation Metrics and Settings

We use: (1) the number of stops and throughput as metrics for real-world deployment; and (2) average travel time (ATT) [7, 13] as evaluation metrics for the simulated environment.

Each green signal is followed by a three-second yellow signal and a two-second all-red time to clear the vehicles at an intersection. More details on experiment settings in Appendix A.

### 4.3 Compared Methods

For real-world deployment, we use the current expert time duration as the compared method. We conduct a three-month experiments, calculating the number of stops and throughput.

For simulated environment, we use classic traditional and latest DRL methods as the baselines. We train these DRL Methods 50 rounds for each model and each round is a 60-minute simulation. We compute results as the average and variance of the last ten testing episodes. A brief introduction to these methods is shown below.

Traditional Methods include Expert time duration (different expert time duration for different traffic flow), FixedTime [18], Max-Pressure [33], Efficient-MP [38], MPCycleTime[24] (Periodic plus or minus 5 seconds) and Advanced-MP [42].

Reinforcement Learning Methods include MPLight [5], CoLight [34], Efficient-MPLight [38], Efficient-CoLight [38], Dual-Light [27], Advanced-MPLight [42], Advanced-CoLight [42], and DynamicLight [43] (for phase duration).

### 4.4 Results

In this section, we analyze the results of the FuzzyLight on different real-world and simulation environments.
4.4.1 Real-world results. We conducted a three-month experiment with FuzzyLight in the real world, spanning two cities (City1 and City2) and covering 22 intersections. Compared to the expertdetermined time durations over one month, the results are shown in Figure 4.. We collect data on the average number of vehicle stops and throughput for all intersections during three different time periods: peak hours (including morning and evening peak hours for three hours), normal hours (daytime for six hours), and off-peak hours (other times). The results show that during peak hours, the throughput increases by 36\% in City1 and 24\% in City2, and the number of stops decreases by 46\% in City1 and 38\% in City2.

Table 2: Performance without noise for all methods in JiNan, HangZhou regarding ATT. From top to bottom, the methods are conventional, RL-based for TSP and phase duration, and FuzzyLight. The shorter the ATT, the better it is.
| Method | JiNan |  |  | HangZhou |  | New York |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1 | 2 | 3 | 1 | 2 | 1 |
| FixedTime | 428.11 ± 0.00 | $368.76 \pm 0.00$ | 383.01 ± 0.00 | 495.57 ± 0.00 | 406.65 ± 0.00 | 1507.12 ± 0.00 |
| MaxPressure | $273.96 \pm 0.00$ | $245.38 \pm 0.00$ | $243.80 \pm 0.00$ | 288.54 ± 0.00 | 348.98 ± 0.00 | 1179.55 ± 0.00 |
| Efficient-MP | $269.87 \pm 0.00$ | $240.02 \pm 0.00$ | $239.75 \pm 0.00$ | $284.44 \pm 0.00$ | $327.62 \pm 0.00$ | $1122.00 \pm 0.00$ |
| MPLight | $300.25 \pm 5.23$ | $421.01 \pm 68.09$ | $507.53 \pm 158.09$ | $309.35 \pm 2.85$ | 346.32 ± 2.39 | $1890.42 \pm 128.07$ |
| CoLight | $281.58 \pm 2.72$ | $257.13 \pm 1.71$ | $261.34 \pm 4.4$ | $301.70 \pm 1.04$ | $339.26 \pm 5.19$ | $1699.63 \pm 285.68$ |
| Efficient-MPLight | $271.24 \pm 2.67$ | $247.89 \pm 2.29$ | $242.77 \pm 1.92$ | $286.22 \pm 0.99$ | $321.38 \pm 4.99$ | $1925.8 \pm 218.21$ |
| Efficient-CoLight | $296.78 \pm 6.69$ | $244.03 \pm 0.75$ | $249.69 \pm 3.82$ | $285.16 \pm 1.68$ | $327.89 \pm 3.70$ | $1900.3 \pm 93.13$ |
| DuaLight | $265.04 \pm 1.21$ | 242.83 ± 0.61 | $239.89 \pm 1.37$ | $286.57 \pm 1.31$ | $316.85 \pm 3.19$ | $1436.15 \pm 39.81$ |
| Advanced-MP | $253.61 \pm 0.00$ | $238.62 \pm 0.00$ | $235.21 \pm 0.00$ | $279.47 \pm 0.00$ | $318.67 \pm 0.00$ | $1060.41 \pm 0.00$ |
| Advanced-MPLight | $293.75 \pm 19.27$ | $237.51 \pm 1.23$ | $263.03 \pm 49.71$ | $278.55 \pm 1.22$ | $322.58 \pm 4.61$ | $2013.8 \pm 202.18$ |
| Advanced-CoLight | $255.3 \pm 2.03$ | $236.13 \pm 0.63$ | $232.76 \pm 0.69$ | $278.11 \pm 1.01$ | $319.39 \pm 10.58$ | $1010.33 \pm \mathbf{4 3 . 5 6}$ |
| MPCycleTime | $264.08 \pm 0.00$ | $241.74 \pm 0.00$ | $240.02 \pm 0.00$ | $282.87 \pm 0.00$ | $321.80 \pm 0.00$ | $1177.81 \pm 0.00$ |
| DynamicLight | $\mathbf{2 5 1 . 7 2} \boldsymbol{\pm} \mathbf{0 . 8 3}$ | $236.31 \pm 0.91$ | $\mathbf{2 3 1 . 5 2} \boldsymbol{\pm} \mathbf{1 . 3 1}$ | $279.69 \pm 2.48$ | $310.71 \pm 1.58$ | 1117.87 ± 42.94 |
| FuzzyLight | $254.48 \pm 1.06$ | $235.46 \pm 0.94$ | $234.62 \pm 0.71$ | 277.49 ± 0.92 | $297.51 \pm 2.77$ | $1134.08 \pm 12.55$ |


![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-07.jpg?height=415&width=1654&top_left_y=1074&top_left_x=228)
Figure 5: The results of transfer generalization experiments.

During normal hours, the throughput increases by 22\% in City1 and 37\% in City2, and the number of stops decreases by 11\% in City1 and 4\% in City2. During off-peak hours, the throughput increases by 3\% in City1 and 5\% in City2, and the number of stops decreases by 48\% in City1 and 50\% in City2. These experiment results indicate that using our proposed FuzzyLight significantly improves traffic efficiency in both cities across different time periods compared to expert time duration.

The significant improvement during peak hours suggests that FuzzyLight effectively reduces congestion and improves throughput in high traffic volumes by optimizing the phase and duration of the signal. This could be due to its ability to adapt dynamically to fluctuating traffic conditions and prioritize movements that alleviate congestion. While improvements during normal and off-peak hours are also notable, the smaller relative gains compared to peak hours indicate that FuzzyLight is particularly beneficial when traffic demand is high and complex. During less busy times, the algorithm still enhances efficiency, but the impact is naturally less dramatic due to lower initial congestion levels.

![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-07.jpg?height=559&width=756&top_left_y=1607&top_left_x=1143)
Figure 6: Recovery visualisation $\hat{X}$ in HangZhou1 and JiNan1.

4.4.2 Simulated results. We simulate the performance of Fuzzy-Light in two conditions: the presence of transmission noise and noise free.

Performance with noise: As shown in Table 1, FuzzyLight outperforms all other methods even under the maximum noise scale
and performs close to noise-free performance. Additionally, the visualization of compressed sensing recovery as shown in Figure 6 demonstrates that our algorithm effectively recovers data from noise interference and validates its robustness.

Performance without noise: In the noise free of transmission, as shown in Table 2, FuzzyLight outperforms other methods across three datasets, achieving state-of-the-art (SOTA) performance. Additionally, its performance on other datasets is close to existing SOTA methods, demonstrating that FuzzyLight effectively reduces the average travel time of vehicles.
4.4.3 Training performance. We examine the training stability of FuzzyLight to validate if it could deploy to real world environment. As shown in Figure 7, FuzzyLight maintains high performance from the early stages of training due to the selection of appropriate phases in phase inference and the constraints on maximum and minimum green light duration in duration inference. Other RL-based phase selection methods cannot be applied in the real world due to the increased traffic congestion risk during their early trial-and-error training phase. This result guide our real-world deployment.

![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-08.jpg?height=370&width=819&top_left_y=1079&top_left_x=193)
Figure 7: The training process of FuzzyLight

4.4.4 Generalization performance. For the TSC problem, model generalization is crucial. We transfer a model trained on one dataset to another dataset to achieve better performance. We conduct transfer experiments on five datasets to verify the model's generalization ability. The following metric is used to evaluate the model's transferability: $v_{\text {transfer }}=\frac{t_{\text {transfer }}}{t_{\text {train }}}-1$. The transfer results are shown in Figure 5. For $v_{\text {transfer }}$, a smaller value is better. We observe that the JiNan and HangZhou datasets exhibit high transferability.

### 4.5 Ablation Experiments

To verify the effectiveness of the fuzzy phase and fuzzy duration inference, we conduct comparison experiments. We use FuzzyLightCycle (cycle phase selection and duration inference) and FuzzyLightPhase (fuzzy rules phase selection and fixed duration) for comparison, the result is shown in Figure 9(a). After using both fuzzy phase and fuzzy duration inference, the ATT improves about 3. 7\% compared to FuzzyLight-Cycle and FuzzyLight-Phase. It demonstrates the effectiveness of the two-stage process.

To validate the effectiveness of the fuzzy logical in compressed sensing, we conduct a comparison without using fuzzy logical (w/o). As shown in Figure 9(b), incorporating the fuzzy logical results in significant performance improvement under transmission noise across five datasets and it confirms the effectiveness of FuzzyLight. More experiments are provided in Appendix C.

![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-08.jpg?height=226&width=823&top_left_y=299&top_left_x=1111)
Figure 9: Ablation experiments.

## 5 Discussion

(1) Why not use other SOTA RL algorithms in the real world?

The deployment of current SOTA RL algorithms in real-world scenarios is hindered by issues like weather and network conditions that introduce data noise. Furthermore, as shown in Figure 7, training these RL algorithms in the real world is unstable and cause congestion. To the best of our knowledge, this is the first deployment of the TSC algorithm in real cities. Consequently, city traffic management authorities mandate that the algorithms demonstrate robust noise resistance. Regarding safety, the authorities have only allowed us to compare our algorithm with the existing expert time duration.
(2) The RL process still needs to interact with the environment during the fuzzy duration inference process. Is this conducive to deployment?

FuzzyLight employs a two-stage process that innovatively combines fuzzy logic with compressed sensing. The first stage ensures data integrity and reliability by using fuzzy rules to determine appropriate signal phases based on traffic flow dynamics without trial-error process. This initial process reduces the need for multiple interactions, facilitating faster setup and deployment. Despite these advancements, the fuzzy duration inference process still requires some level of interaction with the environment. However, integrating RL with fuzzy logic has been shown to significantly accelerate the convergence of the training process (as illustrated in Figure 7). (3) How to set the refer duration and effective range (ER) for the FuzzyLight?

To set the reference duration in FuzzyLight, we experiment with values ranging from 30 to 50 seconds across various training datasets to assess their impact on ATT. As shown in Figure 8(a), selecting a refer duration close to the mean duration of actual traffic flows is appropriate. The impact of different ER values is also evaluated, particularly in how FuzzyLight processes different state variables like lane vehicle count and lane queue count. As shown in Figures 8(b) and 8(c), reducing ER leads to a decrease in the ATT. This decline is mainly due to the fact that the reduced data does not fully capture intersection conditions, highlighting the importance of a properly set ER to ensure comprehensive data utilization and optimal algorithm performance.
(4) What are the differences between the real world and the simulated world?

In the real world, factors such as weather and network transmission could lead to sensor delays and disconnections. Additionally, we have implemented safety modules for pedestrians and cyclists to ensure they have the shortest green light time when crossing the street. However, the behavior of violating drivers is still constrained by traffic laws. Furthermore, traffic throughput varies at

![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-09.jpg?height=372&width=1641&top_left_y=320&top_left_x=241)
Figure 8: The refer duration and effective range analysis.

different times, and traffic flow changes could be instantaneous. These sudden fluctuations could lead to intersection overflow problems, where vehicles queue at the intersection waiting to exit. These issues distinguish the real world from simulation-based environments.
(5) How does the performance vary under different levels and types of noise?

We have unintentionally exposed the sensors within Gaussian and U-rand noise in different noise levels, the result is shown in Table 3 and Table 4. It can be seen that the ATT performance remains good at a max scale of 100\% and below. As the noise scale increases, the ATT performance gradually declines. These experiments help illustrate how our model adapts to different noise levels, enhancing its robustness and applicability to real-world environments.

Table 3: Gaussian noise in different noise levels.
| Scale (Max_scale) | JiNan |  |  | HangZhou |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1 | 2 | 3 | 1 | 2 |
| 50\% | 262.59 | 239.49 | 235.90 | 281.96 | 303.33 |
| 100\% | 264.39 | 251.38 | 254.86 | 284.78 | 303.56 |
| 150\% | 268.54 | 252.50 | 256.88 | 298.80 | 316.18 |
| 200\% | 278.30 | 261.67 | 255.54 | 314.41 | 323.80 |
| 300\% | 299.51 | 277.79 | 269.69 | 327.95 | 337.81 |
| 500\% | 328.94 | 303.41 | 291.83 | 359.53 | 358.79 |


Table 4: U-rand noise in different noise levels.
| Scale (Max_scale) | JiNan |  |  | HangZhou |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  | 1 | 2 | 3 | 1 | 2 |
| 50\% | 264.29 | 238.79 | 237.03 | 287.09 | 307.25 |
| 100\% | 270.14 | 261.34 | 265.13 | 294.53 | 310.43 |
| 300\% | 275.93 | 273.19 | 274.63 | 305.08 | 323.53 |
| 500\% | 292.20 | 276.85 | 278.77 | 328.32 | 336.35 |
| 700\% | 311.45 | 286.73 | 284.09 | 338.19 | 348.80 |


(6) Why not using PPO and TD3 and how is their performance? We have supplemented the TD3 and PPO experiments in simulator, the results as shown in Table 5. It can be demonstrated that the performance is improved. The reason we chose to use

Table 5: TD3 and PPO experiments.
| Methods | Condition | JiNan |  | HangZhou |  |
| :--- | :--- | :--- | :--- | :--- | :--- |
|  |  | 1 | 3 | 1 | 2 |
| PPO [31] | UN | 261.34 | 251.63 | 279.53 | 301.32 |
|  | NF | 251.32 | 231.64 | 275.14 | 295.65 |
| TD3 [15] | UN | 260.96 | 250.16 | 281.31 | 299.64 |
|  | NF | 250.31 | 230.47 | 274.26 | 296.14 |


DDPG in the real world is its simplicity, but we plan to implement these methods in the future.
More discussions are in Appendix D.

## 6 Conclusion

In this paper, we propose FuzzyLight, a novel two-stage approach that outputs signal phase decisions and corresponding phase durations simultaneously. FuzzyLight leverages compressed sensing technology to effectively mitigate the impact of noise interference during transmission, showcasing robustness and reliability. Meanwhile, it integrates fuzzy logic with deep reinforcement learning to determine optimal phase durations. Our experimental results also confirm that FuzzyLight achieves state-of-the-art performance in real-world and simulated environments, maintaining high performance even under conditions of transmission noise. In the future, we aim to optimize our method to further enhance the effectiveness and efficiency of TSC systems in practical applications.

## Acknowledgements

This work is supported by the Urban Traffic Smart Computing Body Research Project State-owned Capital Operation Budget Supporting Provincial Enterprises' Scientific Research Projects(Grant Nos. 2023GZ012) and the scientific research results transformation project. We are grateful to Silk Road Information Port Co., Ltd., Cloud Gansu Technology Co., Ltd., and Beijing Xiaocheng Intelligent Computing Technology Co., Ltd. for providing the research platform that facilitated this work. We would also like to extend our sincere thanks to the Lanzhou Public Security Bureau and the Qingyang Public Security Bureau for their strong support and collaboration.

## References

[1] Hamid R Berenji. 1992. A reinforcement learning-based architecture for fuzzy logic control. International Journal of Approximate Reasoning 6, 2 (1992), 267-292.
[2] Hamid R Berenji and Pratap Khedkar. 1992. Learning and tuning fuzzy logic controllers through reinforcements. Technical Report.
[3] Emmanuel J Candes and Terence Tao. 2006. Near-optimal signal recovery from random projections: Universal encoding strategies? IEEE transactions on information theory 52, 12 (2006), 5406-5425.
[4] Tamrat D Chala and László T Kóczy. 2024. Intelligent Fuzzy Traffic Signal Control System for Complex Intersections Using Fuzzy Rule Base Reduction. Symmetry 16, 9 (2024), 1177.
[5] Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. 2020. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 34. 3414-3421.
[6] Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Misha Laskin, Pieter Abbeel, Aravind Srinivas, and Igor Mordatch. 2021. Decision transformer: Reinforcement learning via sequence modeling. In Advances in neural information processing systems, Vol. 34. 15084-15097.
[7] Mu-Yen Chen, Hsiu-Sen Chiang, and Kai-Jui Yang. 2022. Constructing Cooperative Intelligent Transport Systems for Travel Time Prediction With Deep Learning Approaches. IEEE Transactions on Intelligent Transportation Systems (2022).
[8] Stephen Chiu. 1992. Adaptive traffic signal control using fuzzy logic. In Proceedings of the Intelligent Vehicles92 Symposium. IEEE, 98-107.
[9] Laurent Clavier, Gareth W Peters, François Septier, and Ido Nevat. 2021. Impulsive noise modeling and robust receiver design. EURASIP Journal on Wireless Communications and Networking 2021 (2021), 1-30.
[10] Robert Czabanski, Michal Jezewski, and Jacek Leski. 2017. Introduction to fuzzy systems. Theory and applications of ordered fuzzy numbers: A tribute to professor Witold Kosiński (2017), 23-43.
[11] David L Donoho. 2006. Compressed sensing. IEEE Transactions on information theory 52, 4 (2006), 1289-1306.
[12] Wenlu Du, Junyi Ye, Jingyi Gu, Jing Li, Hua Wei, and Guiling Wang. 2022. SafeLight: A Reinforcement Learning Method toward Collision-free Traffic Signal Control. arXiv preprint arXiv:2211.10871 (2022).
[13] Zekuan Fang, Fan Zhang, Ting Wang, Xiang Lian, and Mingsong Chen. 2022. MonitorLight: Reinforcement Learning-based Traffic Signal Control Using Mixed Pressure Monitoring. In Proceedings of the 31st ACM International Conference on Information \& Knowledge Management. 478-487.
[14] Fatemeh Fathinezhad, Vali Derhami, and Mehdi Rezaeian. 2016. Supervised fuzzy reinforcement learning for robot navigation. Applied Soft Computing 40 (2016), 33-41.
[15] Scott Fujimoto, Herke Hoof, and David Meger. 2018. Addressing function approximation error in actor-critic methods. In International conference on machine learning. PMLR, 1587-1596.
[16] Scott Fujimoto, Herke van Hoof, and David Meger. 2018. Addressing Function Approximation Error in Actor-Critic Methods. In International Conference on Machine Learning (ICML), Vol. 80. 1587-1596.
[17] Xiaowei Gu, Jungong Han, Qiang Shen, and Plamen P Angelov. 2023. Autonomous learning for fuzzy systems: a review. Artificial Intelligence Review 56, 8 (2023), 7549-7595.
[18] P Koonce. 2008. Traffic signal timing manual. technical report. Kittelson \& Associates, Inc., Portland, OR, USA, Tech. Rep. FHWA-HOP-08-024 (2008).
[19] Aviral Kumar, Justin Fu, Matthew Soh, George Tucker, and Sergey Levine. 2019. Stabilizing off-policy q-learning via bootstrapping error reduction. Advances in Neural Information Processing Systems 32 (2019).
[20] Aviral Kumar, Aurick Zhou, George Tucker, and Sergey Levine. 2020. Conservative Q-Learning for Offline Reinforcement Learning. In Advances in Neural Information Processing Systems, H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin (Eds.), Vol. 33. 1179-1191.
[21] Nojun Kwak. 2008. Principal component analysis based on L1-norm maximization. IEEE transactions on pattern analysis and machine intelligence 30, 9 (2008), 1672-1680.
[22] Wei-Hsun Lee and Chi-Yi Chiu. 2020. Design and implementation of a smart traffic signal control system for smart city applications. Sensors 20, 2 (2020), 508.
[23] Xiaoyuan Liang, Xunsheng Du, Guiling Wang, and Zhu Han. 2019. A deep reinforcement learning network for traffic light cycle control. IEEE Transactions on Vehicular Technology 68, 2 (2019), 1243-1253.
[24] Xiaoyuan Liang, Xunsheng Du, Guiling Wang, and Zhu Han. 2019. A deep reinforcement learning network for traffic light cycle control. IEEE Transactions on Vehicular Technology 68, 2 (2019), 1243-1253.
[25] Timothy P Lillicrap, Jonathan J Hunt, Alexander Pritzel, Nicolas Heess, Tom Erez, Yuval Tassa, David Silver, and Daan Wierstra. 2015. Continuous control with deep reinforcement learning. arXiv preprint arXiv:1509.02971 (2015).
[26] Ying Liu, Lei Liu, and Wei-Peng Chen. 2017. Intelligent traffic light control using distributed multi-agent Q learning. In 2017 IEEE 20th International Conference on Intelligent Transportation Systems (ITSC). 1-8. https://doi.org/10.1109/ITSC.2017. 8317730
[27] Jiaming Lu, Jingqing Ruan, Haoyuan Jiang, Ziyue Li, Hangyu Mao, and Rui Zhao. 2023. Dualight: Enhancing traffic signal control by leveraging scenario-specific and scenario-shared knowledge. arXiv preprint arXiv:2312.14532 (2023).
[28] Wei Lu and Namrata Vaswani. 2010. Modified basis pursuit denoising (modifiedbpdn) for noisy compressive sensing with partially known support. In 2010 IEEE International Conference on Acoustics, Speech and Signal Processing. IEEE, 3926-3929.
[29] Hao Mei, Junxian Li, Bin Shi, and Hua Wei. 2023. Reinforcement Learning Approaches for Traffic Signal Control under Missing Data. arXiv preprint arXiv:2304.10722 (2023).
[30] Afshin Oroojlooy, Mohammadreza Nazari, Davood Hajinezhad, and Jorge Silva. 2020. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. Advances in Neural Information Processing Systems 33 (2020), 4079-4090.
[31] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. 2017. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347 (2017).
[32] Fatih Sezgin, Daniel Vriesman, Dagmar Steinhauser, Robert Lugner, and Thomas Brandmeier. 2023. Safe autonomous driving in adverse weather: Sensor evaluation and performance monitoring. In 2023 IEEE Intelligent Vehicles Symposium (IV). IEEE, 1-6.
[33] Pravin Varaiya. 2013. The Max-Pressure Controller for Arbitrary Networks of Signalized Intersections. Springer New York, New York, NY, 27-66. https://doi. org/10.1007/978-1-4614-6243-9_2
[34] Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yanmin Zhu, Kai Xu, and Zhenhui Li. 2019. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management. 1913-1922.
[35] Hua Wei, Guanjie Zheng, Vikash Gayah, and Zhenhui Li. 2019. A Survey on Traffic Signal Control Methods. arXiv preprint arXiv:1904.08117 (2019).
[36] Hua Wei, Guanjie Zheng, Huaxiu Yao, and Zhenhui Li. 2018. IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining. Association for Computing Machinery, New York, NY, USA, 2496-2505. https://doi.org/10.1145/3219819.3220096
[37] Qiang Wu, Mingyuan Li, Jun Shen, Linyuan Lü, Bo Du, and Ke Zhang. 2023. Transformerlight: A novel sequence modeling based traffic signaling mechanism via gated transformer. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 2639-2647.
[38] Qiang Wu, Liang Zhang, Jun Shen, Linyuan Lü, Bo Du, and Jianqing Wu. 2021. Efficient Pressure: Improving efficiency for signalized intersections. arXiv preprint arXiv:2112.02336 (2021).
[39] Runsheng Xu, Xin Xia, Jinlong Li, Hanzhao Li, Shuo Zhang, Zhengzhong Tu, Zonglin Meng, Hao Xiang, Xiaoyu Dong, Rui Song, et al. 2023. V2v4real: A real-world large-scale dataset for vehicle-to-vehicle cooperative perception. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 13712-13722.
[40] Lotfi A Zadeh. 1965. Fuzzy sets. Information and control 8, 3 (1965), 338-353.
[41] Xinshi Zang, Huaxiu Yao, Guanjie Zheng, Nan Xu, Kai Xu, and Zhenhui Li. 2020. MetaLight: Value-Based Meta-Reinforcement Learning for Traffic Signal Control. Proceedings of the AAAI Conference on Artificial Intelligence 34, 01 (2020), 1153-1160.
[42] Liang Zhang, Qiang Wu, Jun Shen, Linyuan Lü, Bo Du, and Jianqing Wu. 2022. Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control. In International Conference on Machine Learning. PMLR, 26645-26654.
[43] Liang Zhang, Qiang Wu, Jun Shen, Linyuan Lü, Bo Du, Akbar Telikani, Jianqing Wu, and Shubin Xie. 2022. DynamicLight: Dynamically Tuning Traffic Signal Duration with DRL. https://doi.org/10.48550/ARXIV.2211.01025
[44] Wupan Zhao, Yutong Ye, Jiepin Ding, Ting Wang, Tongquan Wei, and Mingsong Chen. 2022. Ipdalight: Intensity-and phase duration-aware traffic signal control based on reinforcement learning. Journal of Systems Architecture 123 (2022), 102374.
[45] Wupan Zhao, Yutong Ye, Jiepin Ding, Ting Wang, Tongquan Wei, and Mingsong Chen. 2022. IPDALight: Intensity-and phase duration-aware traffic signal control based on Reinforcement Learning. Journal of Systems Architecture 123 (2022), 102374.
[46] Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, Jie Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Li. 2019. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management. 1963-1972.

## A Experiment Settings

The specific experiment settings on hyperparameters are shown in Table 6. mart

Table 6: Hyperparameters
| Hyperparameter | Setting |
| :--- | :--- |
| $v_{l}$ | 6 |
| safe $_{l}$ | 2 |
| ER | 160 |
| k | 4 |
| z | 20 |
| $\epsilon$ | mean $=1$, $\operatorname{var}=2$ |
| low | 1 |
| high | 40 |
| actor_lr | $1 \mathrm{e}-5$ |
| critic_lr | $2 \mathrm{e}-3$ |
| refer duration | 40 |
| $\operatorname{discount}(\gamma)$ | 0.8 |
| target critic $(\tau)$ | 0.95 |
| buffer capacity | 12000 |
| epochs | 200 |
| batch_size | 20 |
| learning_rate | 0.001 |
| target update time | 5 |
| normal factor | 20 |
| loss function | MSE |
| optimizer | Adam |


## B Model Details

We detail the design of the network structures of Fuzzy Duration Inference for FuzzyLight (as shown in Table7).

Table 7: Neural Network Fuzzy Membership Function
| Layer name | Lane embedding (input size, output size) |
| :--- | :--- |
| \# Lane embedding | MLP(12×4×1, 12×4×4) Reshape $(12 \times 4 \times 4,12 \times 16)$ Split(12×16, 1×16) |
| \# Lane attention | Concat $(1 \times 16 \times 2,2 \times 16)$ MHA(2x16, 2x16) Mean(2x16, 1x16) |
| \# Lane fusion | Concat( $1 \times 16 \times 4,4 \times 16$ ) Multiply( $1 \times 4,4 \times 16,1 \times 16$ ) Reshape(1x16, 16) |
| \# MLP units | $(16,16) (16,16)$ |


In addition, we detail the design of the network structures of the RL module for FuzzyLight (as shown in Table 8).

Table 8: RL network design
| Layer name |  | Actor (input size, output size) |
| :--- | :--- | :--- |
| \# MLP units | $(16,256) (256,256) (256,1)$ | $(16,16) (16,32)$ Concat(32x2, 64) $(64,256) (256,256) (256,1)$ |


## C More Experiments

We conduct other fuzzy logical experiments, the results are shown in Table 9 and we conduct experiments with eight phases in the simulated environment. As shown in Table 10, our approach achieves SOTA performance in the JiNan2, JiNan3, and HangZhou2 datasets.

We also show the running speed of FuzzyLight in Table 11. Our proposed FuzzyLight has performed best.

Moreover, to verify the effectiveness of the attention mechanism, we conduct comparison experiments. We use the network structure with the attention layer removed (w/o) for comparison, the result is shown in Figure 10. The result shows that, after removing the attention mechanism, the ATT increases in all five datasets, with an average increase of about 3\% compared to the optimal result. It may due to different parts of the road have different effects on the phase time. A shorter travel time is required for the portion of the road closer to the intersection, whereas a longer travel time is required for the portion of the road further from the intersection. The attention module can learn the weight information between different parts of the road to better allocate the phase time dynamically.

Table 9: Other fuzzy logical experiments, UN denotes UnderNoise and NF denotes Noise-Free. ATT the smaller the better.
| Method | Condition | JN1 | JN3 | HZ1 | HZ2 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [8] | UN | 345.13 | 341.36 | 375.32 | 391.13 |
|  | NF | 291.34 | 283.14 | 310.34 | 378.34 |
| [4] | UN | 324.13 | 314.36 | 356.32 | 384.13 |
|  | NF | 286.34 | 278.14 | 301.34 | 361.34 |


Table 10: Performance of all methods in JiNan, HangZhou in terms of average travel time for eight phases. For ATT (in seconds), the smaller the better.
| Method | Average waiting time |
| :--- | :--- |
| JiNan1 | $246.32 \pm 1.33$ |
| JiNan2 | $229.93 \pm 1.60$ |
| JiNan3 | $229.65 \pm 1.41$ |
| HangZhou1 | $274.68 \pm 0.00$ |
| HangZhou2 | $305.51 \pm 2.77$ |
| New York1 | $1211.09 \pm 0.00$ |


Table 11: Comparison on running speed (millisecond).
| Method | Running Time |
| :--- | :--- |
| MPLight | 135.55 |
| CoLight | 155.22 |
| Advanced-CoLight | 99.21 |
| CQL [20] | 77.31 |
| TD3-BC [16] | 204.05 |
| BEAR [19] | 211.31 |
| Decision Transformer [6] | 35.62 |
| TransformerLight [37] | 16.56 |
| FuzzyLight | 10.34 |


![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-12.jpg?height=327&width=754&top_left_y=793&top_left_x=221)
Figure 10: Ablation study for w/o using MHA layer.

## D More Discussion

1. Why not using offline RL algorithm for TSC deployment?

Current offline RL algorithms typically output phase but not phase duration. Using offline algorithms requires collecting online decision data, which can only be generated with FixedTime or other traditional methods and cannot be generated from the online RL algorithm. Training offline RL algorithms with such data theoretically cannot surpass FixedTime performance, resulting in suboptimal performance. Offline-to-online algorithms can maintain suboptimal performance during the offline phase while achieving higher performance when deployed and interacting with the environment. In the future, we aim to explore offline-to-online algorithms that can be deployed in real-world scenarios.
2. How the FuzzyLight affects the throughput rate?

First, we use the following formula to represent the throughput rate of an intersection:

$$
\text { Throughput }=\frac{x(l)}{t_{\text {duration }}}, l \in \mathcal{L}_{i}^{\text {in }}
$$

where $t_{\text {duration }}=\frac{d i s}{v}$, dis represents the distance of the last vehicle from intersections and $v$ denotes the average speed of the vehicle. We Then the throughput rate of a phase pair can be expressed as

$$
\text { Throughput }^{i-j}=\frac{x\left(l_{i}\right)+x\left(l_{j}\right)}{\max \left(t_{\text {duration }}^{i}, t_{\text {duration }}^{j}\right)}
$$

where $l_{i}, l_{j}$ is the lane corresponding the phase pair. We assume that the last car through the intersection time is $t_{\text {duration }}=x(l)$,

$$
\text { Throughput }^{i-j}= \begin{cases}1+\frac{x\left(l_{i}\right)}{x\left(l_{j}\right)}, & x\left(l_{i}\right)<x\left(l_{j}\right) ; \\ 1+\frac{x\left(l_{j}\right)}{\left.x_{( } l_{i}\right)}, & x\left(l_{i}\right)>x\left(l_{j}\right) .\end{cases}
$$

if $x\left(l_{i}\right)=x\left(l_{j}\right)$ then Throughput = 2, therefore 1 <= Throughput <= 2.

As shown in Figure 11. We have divided each road into four segments and the number of vehicles in each segment is represented as $x_{i}(l)$. All vehicles in the E-W and S-N phases need to be set to 4s and 2s to pass the intersection. So the Throughput $=(4+1) / 4=1.25$ and Throughput ${ }^{S-N}=(2+2) / 2=2$. Our FuzzyLight model can learn the effect of different parts of the road on the phase time, set the appropriate phase time for different phases and improve the throughput rate of the intersection.

For example, in the above figure, we set the E-W phase time to 2s, and after switching to the S-N phase is also set to 2s. The throughput rate in 4 s is $Q_{\text {throughput }}=(2+1)+(2+2) /(2+2)=1.75$ and compared to the previous E-W phase in 4s throughput rate of 1.25 improved by 40\%.
![](https://cdn.mathpix.com/cropped/f535a0ad-24d8-4c70-8ca4-54b3daf14d9f-12.jpg?height=569&width=602&top_left_y=1257&top_left_x=1195)

→ □ Phase time = 4s Throughout Rate $=(4+1) / 4=1.25$
buss gree

Figure 11: Vehicles in different segments of the road have different effects on phase times, with vehicles further from the intersection requiring longer green times.


[^0]:    *Contributed equally to this research
    ${ }^{\dagger}$ Qiang Wu is the corresponding author
    ${ }^{1}$ https://github.com/AdvancedAI-ComplexSystem/SmartCity/tree/main/FuzzyLight

