# RELight: a random ensemble reinforcement learning based method for traffic light control 

Jianbin Huang ${ }^{\mathbf{1}} \cdot$ Qinglin $\mathbf{T a n}^{\mathbf{1}} \boldsymbol{( D} \boldsymbol{\cdot} \boldsymbol{R} \boldsymbol{u} \boldsymbol{\mathrm { ijie }} \mathbf{Q i}^{\mathbf{1}} \cdot \boldsymbol{H e} \mathbf{L i}^{\mathbf{1}}$

Accepted: 24 November 2023 / Published online: 5 December 2023
© The Author(s), under exclusive licence to Springer Science+Business Media, LLC, part of Springer Nature 2023


#### Abstract

Traffic lights are crucial for urban traffic management, as they significantly impact congestion reduction and travel safety. Traditional methods relying on hand-crafted rules and operator experience are limited in their ability to adapt to changing traffic environments. To address this challenge, we have been exploring intelligent traffic light control using deep reinforcement learning techniques. However, current approaches often suffer from inadequate training data and unstable training processes, leading to suboptimal performance and real-world consequences. In this study, we propose RELight, a novel random ensemble reinforcement learning-based traffic light control framework. RELight effectively utilizes collected empirical data, ensuring a stable and efficient training process. To evaluate the performance of our proposed framework, we conducted a comprehensive set of experiments on a variety of datasets, including four synthetic datasets and a real traffic dataset collected from surveillance cameras at an intersection in Hangzhou, China. The results show that RELight outperforms existing approaches, demonstrating its superiority and potential for practical traffic light control applications.


Keywords Traffic light control • Reinforcement learning • Ensemble learning • Intelligent transportation system

## 1 Introduction

The increasing number of vehicles in urban areas has led to a significant increase in traffic congestion. This congestion has a number of negative consequences, including economic losses, environmental pollution, and increased traffic accidents. Traffic lights play an important role in managing urban traffic and alleviating congestion.

Despite the evolution of urban traffic, the majority of traffic lights still rely on conventional methods of traffic signal control (TSC), such as the pre-defined rules method [26], the

[^0]adaptive control method [10], and the optimization-based control method [36]. These approaches aim to generalize human experience into common strategies for effectively controlling traffic lights to address typical real-life scenarios. However, the ever-changing traffic conditions in urban environments present significant challenges for fixed-rule traffic signal control techniques. Consequently, it becomes crucial to develop a dynamic method capable of adjusting traffic light control strategies in real-time, adapting to the current traffic conditions, and thereby enhancing overall road traffic efficiency.

In recent decades, deep learning (DL) and reinforcement learning (RL) have made remarkable progress in various fields, including dynamic scheduling [12, 14], graph partitioning [17], and traffic flow prediction [18, 19]. By combining the exceptional feature learning capabilities of deep learning with the decision control benefits of reinforcement learning, deep reinforcement learning (DRL) exhibits tremendous potential in gaming [33, 34], urban road planning [43], and other domains. To enhance the adaptability of traffic lights in complex and dynamic traffic environments, some researchers are exploring the use of deep reinforcement learning technology for intelligent control of traffic lights [7, 29, 39], which can achieve superior performance compared
to traditional methods. [24] presents a robust simulation platform for testing and comparing various deep reinforcement learning methods, which can serve as a valuable tool for researchers to identify optimal traffic signal control strategies.

Figure 1 illustrates the basic framework for utilizing reinforcement learning for traffic signal control, which mainly consists of two composes: agents and environment. The environment reflects real-time traffic conditions at the intersection, and agents dynamically develop signal control strategies based on observed states. A state is a feature representation of multiple features (e.g., vehicle queue length, waiting time, and signal light status) in an observation from the environment. At each episode of the interaction process, agents make the action decision (i.e., change the current light phase or keep the current light phase) based on the state and output it to the environment to receive reward feedback. The state, action, and reward are then bundled and stored in an experience replay buffer. After gathering sufficient historical experience, a batch of experience samples is extracted from the experience pool for policy updates. However, existing methods may suffer from insufficient training data and unstable training processes, resulting in poor performance and negative consequences in real-world scenarios.

To tackle these issues, we develop RELight - an efficient traffic light control framework that can dynamically adapt its strategy based on the traffic conditions at a given intersection. To the best of our knowledge, this is the first study to incorporate ensemble learning into DRL-based traffic light control. In RELight, we integrate ensemble learning into a reinforcement learning framework to improve the accuracy and stability of traffic signal control decisions. By leveraging a large Update-To-Data (UTD) ratio, which denotes the number of updates performed per unit of interaction data, RELight achieves high levels of data utilization. It is worth noting that directly increasing the UTD ratio in model-free reinforcement learning methods can result in inaccurate value function estimates. To address this issue, we introduce the in-target minimization technique proposed in REDQ [4]. REDQ has proven that the in-target minimization technique can help model-free algorithms maintain stable performance even when using higher UTD ratios.

Mirroring the structure of REDQ, RELight also integrates $N Q$-networks, selecting the minimum estimate from its subsets of size $M$ to calculate the target Q value. However, RELight goes a step further by extending the advantages of ensemble learning to the model interaction stage. This enhances the stability and accuracy of decision-making by amalgamating decisions from $N$ Q-networks. Moreover, the DDQN algorithm utilized in RELight is particularly wellsuited to the discrete action space inherent in traffic light control problems, effectively mitigating the overestimation bias that typically arises from maximizing Q-value in traditional Q-learning.

Through experimentation using four synthetic datasets and one real traffic dataset, the proposed method demonstrates superior performance and stability when compared to existing methods. In summary, this paper presents the following contributions:

- RELight is the first approach that leverages ensemble reinforcement learning to tackle TSC tasks, wherein reinforcement learning is employed to achieve automated traffic signal control and enhance algorithmic decision-making accuracy and stability through ensemble learning.
- RELight improves data utilization by increasing the UTD ratio and introduces in-target minimization techniques to mitigate estimation bias and stabilize the training process.

![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-02.jpg?height=603&width=1485&top_left_y=1807&top_left_x=292)
Fig. 1 The basic idea of reinforcement learning framework for traffic signal control

- The results of extensive experiments conducted on four synthetic datasets and one real-world dataset demonstrate that the signal light control strategy generated by RELight outperforms the current approaches.

The remainder of this paper is structured as follows: Section 2 briefly covers related works on traffic light control, Section 3 presents the problem statement and notations used in this article, Section 4 elaborates on the proposed RELight model, Section 5 discusses and analyzes the experiment results, and finally in Section 6 we conclude our work and provide directions for future research.

## 2 Related work

In the realm of urban transportation, traffic lights play a crucial role in enhancing road efficiency and mitigating urban congestion. Their effectiveness in guiding traffic flow on urban streets has led to numerous research efforts over the past few decades, resulting in a variety of traffic light control approaches proposed by researchers. In this section, we will categorize the traffic light control methods into two distinct categories based on the techniques they employ. Each category will be accompanied by a concise overview, highlighting the key aspects and characteristics of the approaches within them. This classification aims to provide a comprehensive understanding of the different traffic light control strategies and their potential contributions to urban traffic management.

### 2.1 Conventional traffic light control methods

Research on traffic light control has been ongoing for many years. However, the majority of methods utilized in current traffic light control systems are still heuristic algorithms based on human experience. For instance, predefined fixedtime control methods [25, 32, 35] control the traffic signal through a fixed cycle with a predefined traffic signal phase sequence and phase time. They cannot adapt the control strategy to dynamic changes in the environment, and is therefore only suitable for stable traffic conditions. Pre-set rule control methods [9, 10, 45] extract general rules (e.g., provide a green light to release traffic flow in one direction if the number of vehicles in that direction reaches a threshold) from long-term human travel activities and apply them to traffic signal control models, which allow them to respond in a limited way to changes in the environment. However, the performance deteriorates drastically when the environment changes outside the coverage of the rules. Additionally, some traffic light control systems (e.g., SCATS [23] and SCOOT [13]) aim to address the dynamics of the traffic environments by predefining a set of traffic light schemes and selecting the appropriate one based on current traffic conditions. While these control methods are cost-effective and easily deployable, they require substantial background knowledge, and their control strategies have limited efficacy in managing complex traffic environments.

Additionally, optimization-based methods have been employed to formalize Traffic Signal Control (TSC) and generate traffic flow patterns under specific assumptions, considering the current traffic situation. These methods then continuously optimize TSC strategies based on the generated traffic pattern. While this approach allows for ongoing optimization of control strategies according to realtime traffic conditions, its practical application in real-world traffic environments poses challenges due to certain unrealistic assumptions. For example, some of these assumptions include constant traffic flow over time [16] or assuming infinite capacity of downstream lanes [36].

### 2.2 Reinforcement learning based traffic light control methods

Reinforcement learning is a powerful technique that can learn from experience without relying on prior knowledge. In recent years, researchers have successfully applied reinforcement learning to tackle tasks in the area of traffic signal control [2, 40, 48], achieving superior performance compared to conventional approaches. These methods typically model traffic signal control as a Markov Decision Process (MDP), and employ an appropriate reinforcement learning framework to derive the optimal solution.

Methods in [1, 6, 44] capture discrete environmental information from road intersections, which are then incorporated as states into the tabular reinforcement learning model to determine appropriate traffic signal control actions. However, maintaining a discrete state-action pair value lookup table becomes challenging in an environment characterized by a complex and expansive state space. To tackle the issue, some researchers [20, 31] propose approximating the Q-function using deep neural networks. In these methods, comprehensive research has been conducted on the types of state feature representation [21, 27], the reuse of historical experiences [50, 51], and different application scenarios [5, 49]. Several studies are also dedicated to enhancing the efficiency of reinforcement learning in tackling traffic signal control issues. For instance, IntelliLight [39] developed a phasegated model to enhance the consideration of the impact of current traffic signal phases on road traffic and evaluate the proposed method using real-world traffic data. FRAP [52] achieves symmetry invariance of signal state in complex traffic environments and greatly reduces the exploration space of the model by integrating competitive relationships between different signal phases. DemoLight [47] leverages demonstrations gathered from a conventional traffic signal control
method to guarantee an expert-like initialization, thereby reducing the exploration cost. In recent years, there has been a growing interest among researchers in employing multiagent reinforcement learning [15, 37, 38, 41] or distributed reinforcement learning [3, 46] for collaborative control of traffic lights at large-scale urban intersections. However, this is not the primary focus of this paper. For a comprehensive explanation of the utilization of multi-agent reinforcement learning in controlling signal lights at multiple intersections, please refer to [30, 42].

Although these methods are proven to be effective, they do not specifically target the inherent limitations of reinforcement learning algorithms in terms of data utilization and decision stability. In this paper, we incorporate ensemble learning and in-target minimization techniques into a meticulously designed reinforcement learning model to enhance the algorithm's decision accuracy and stability, as well as optimize data utilization.

## 3 Preliminary

This section commences with an introduction to the fundamental concepts of the traffic light control environment, followed by a formal definition of the ensemble reinforcement learning problem concerning traffic light control. Additionally, Table 1 presents the notations that will be consistently utilized throughout this paper.

### 3.1 Environment

In this paper, we delve into the problem of traffic light control within the context of a single intersection. A typical four-way junction (shown in Fig. 2) serves as an example for our discussion. However, it's important to note that these concepts

Table 1 Notations
| Notation | Meaning |
| :--- | :--- |
| $L$ | All lanes at the intersection |
| $q_{l}$ | Queue length in lane $l$ |
| $\bar{q}$ | Average queue length across all lanes |
| $d_{l}$ | Average delay of all vehicles in lane $l$ |
| $w_{l}$ | Average waiting time of vehicles in lane $l$ |
| $V$ | Variance of queue length |
| $p_{c}$ | Current signal phase |
| $p_{n}$ | Next signal phase |
| $C$ | A signal phase switch flag |
| $N_{p}$ | Number of vehicles cross the intersection |
| $T_{p}$ | Driving time of $N_{p}$ vehicles through the intersection |


can be readily extended to intersections in any number of ways (n-way intersections).

- Road direction: At an intersection, there are four cardinal directions. These are designated as 'N' for North, 'S' for South, 'W' for West, and 'E' for East.
- Signal light phase: Traffic signals serve as an effective tool for directing traffic flow. They regulate the movement of vehicles at intersections through color changes. Typically, traffic lights feature three colors: red, green, and yellow, each controlling traffic in a specific way. A green light permits vehicles to proceed in their current direction, while a red light prohibits movement in all lanes. A yellow light provides vehicles with a buffer time to safely cross the intersection. In this study, we focus solely on two signal phases: the West-East Green with North-South Red (WEG) and the North-South Green with East-West Red (NSG). As depicted in Fig. 2, the WEG phase allows vehicles to traverse the intersection in both west-east and east-west directions. Conversely, the NSG phase facilitates movement in north-south and south-north lanes.

### 3.2 Formalization

This section begins by formalizing the traffic light control problem as a Markov Decision Process (MDP). Subsequently, a novel ensemble reinforcement learning framework is developed to learn the most effective strategies for traffic light control at an urban intersection. Specifically, we describe the problem as a quadruple $\langle S, A, R, \gamma\rangle$ and provide detailed explanations for each component as follows:

- State space $S$. A state $s_{t} \in S$ represents the environmental information that the agent observed at time step $t$. In our problem, we specifically focus on lane-related and traffic light-related information. The former encompasses queue length $q_{l}$ and vehicle waiting time $w_{l}$, while the latter mainly comprises current phase $p_{c}$ and next phase $p_{n}$.
- Action space $A$. An action $a_{t} \in A$ is defined as a binary variable (i.e., $A=\{0,1\}$ ), which determines whether to keep the current signal phase. If agent $i$ intends to maintain the present traffic light phase at time step $t$, we set $a_{t}^{i}=0$; otherwise, $a_{t}^{i}=1$. Please note that we employ ensemble learning techniques to aggregate the decisions of multiple agents, rather than relying solely on the decision results of a single agent, to obtain the final decision $a_{t}$ (see Section 4.1 for more details).
- Reward $R$. A reward, denoted as $r_{t}$, signifies the return procured by agents for executing action $a_{t}$. This allows agents to assess the effectiveness of their actions and fine-tune their control strategy. The subsequent definition

Fig. 2 Traffic (a) and (b) are two simple cases of vehicle movement at an intersection, each controlled by the WEG phase and NSG phase respectively
![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-05.jpg?height=584&width=1270&top_left_y=191&top_left_x=627)

provides an outline of the immediate reward that agents can receive at step $t$ :

$$
r_{t}=\alpha_{1} V+\alpha_{2} \sum_{l \in L} d_{l}+\alpha_{3} \sum_{l \in L} w_{l}+\alpha_{4} C+\alpha_{5} N_{p}+\alpha_{6} T_{p},
$$

where $\alpha_{j}$ represents the weight of the $j$-th term in the equation and $V$ denotes the variance of queue length across all approaching lanes. It is worth noting that we also consider the switch flag of the phase signal $C$ when calculating the immediate reward at step $t$. This is because our goal is to develop control strategies that are effective over an extended period, rather than frequently changing them. The definitions of other notations used in the equation are provided in Table 1.

$$
V=\overline{\sum_{l \in L}\left(q_{l}-\bar{q}\right)^{2}} .
$$

- Discount factor $\gamma$. The discount factor $\gamma$ is a real-valued parameter ranging from 0 to 1 , which serves as a mechanism for regulating the influence of future rewards on current returns.


## 4 Method

In this section, we first introduce the proposed ensemble reinforcement learning framework. Subsequently, a comprehensive explanation of the training and updating process for the networks within this framework is provided. Finally, we present the algorithm of our proposed method and analyze its time and space complexity.

### 4.1 Network structure

The primary objective of addressing the intelligent traffic light control problem is to design a dynamic model capable of adjusting light control strategies in real time, taking into account the prevailing road traffic conditions. The ultimate aim is to optimize travel time for vehicles passing through the junction and reduce queue length at the intersection. Figure 3 provides an insightful visualization of RELight's structure, which consists of two crucial stages: the interaction stage and the update stage. During the interaction stage, the model actively engages with the environment, gathering valuable experiences and data. This process enables the model to understand the current traffic patterns. On the other hand, the update stage utilizes these gathered experiences to adapt and fine-tune the model's parameters. By combining real-time data with machine learning capabilities, RELight empowers traffic light controllers to make informed and agile decisions. It ensures a more efficient and responsive traffic management system, leading to enhanced traffic flow and reduced congestion, ultimately contributing to a smoother and safer urban transportation experience.

### 4.2 Ensemble learning for interaction

As depicted in Fig. 3, there are $N$ action value networks in the RELight framework, and each provides an action-value function denoted as $Q(s, a ; \theta)$ to approximate the expected cumulative discounted future rewards:

$$
Q(s, a ; \theta) \approx \mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^{t} R\left(s_{t}, a_{t}\right)\right],
$$

where $R\left(s_{t}, a_{t}\right)$ denotes the reward obtained from the environment when taking action $a_{t}$ at state $s_{t}$.

At each step of the interaction process, $N$ action value networks first obtain the observation state $s_{t}$ from the environment and then make an action decision $a_{t}$ according to

Fig. 3 The model framework of our proposed method. $M$ target value networks are randomly selected from $N$ target value networks, which serves to reduce the bias in value estimation of the model
![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-06.jpg?height=1026&width=1262&top_left_y=189&top_left_x=635)

this state. Upon completion of the selected action, the environment transitions to state $s_{t+1}$ and returns a reward $r_{t}$. We package the state $s_{t}$, action $a_{t}$, reward $r_{t}$, and next state $s_{t+1}$ at time step $t$ into a transaction $\left(s_{t}, a_{t}, r_{t}, s_{t+1}\right)$ and store it in the replay memory $D$. After collecting sufficient interaction transactions, RELight proceeds to the learning stage and samples a batch of transactions from the replay memory for loss calculation and updates.

Instead of relying on a single neural network for action decision-making during the interaction stage, $N$ action value networks first make decisions independently (i.e., $\left.a_{t}^{1}, a_{t}^{2}, \ldots, a_{t}^{N}\right)$ based on the current state $s_{t}$ and collectively determine the optimal action $a_{t}$ to be executed in the next step through voting. Moreover, during the exploration stage, all action value networks follow an $\epsilon$-greedy policy (as described in (4)) to ensure that the agent can gather sufficient empirical data and achieve complete environmental exploration.

$$
a_{t}^{i}= \begin{cases}\arg \max _{a} Q\left(s_{t}, a ; \theta_{t}^{i}\right), & \text { with probalility } 1-\epsilon \\ \operatorname{random}(A), & \text { otherwise, }\end{cases}
$$

where $\theta_{t}^{i}$ and $a_{t}^{i}$ respectively denote the parameter set and the action decision of the $i$-th action value network at time step $t$. We gradually decrease $\epsilon$ during the exploration process of agents to enable them to fully leverage the knowledge learned from experiences.

### 4.3 DDQN and in-target minimization for updating

Enhancing an intelligent traffic light control model through reinforcement learning requires a significant amount of interactive data, a process that can often be quite costly. To tackle this issue, RELight introduces a large UTD ratio to enhance data utilization. However, existing research [8, 28] indicates that directly increasing the UTD ratio can lead to inaccurate estimation of the state/action value and may even adversely affect the performance and stability of the algorithm. To lessen the impact of estimation bias on model performance, we have incorporated in-target minimization [4] into RELight and implemented a Double Deep Q Network (DDQN) [11] as its core component.

As depicted in Fig. 4, the model first randomly extracts a mini-batch of transaction samples from experience pool $D$. Then, each sample is divided into three parts and fed into different modules within the model to compute training losses for parameter updates.

With the next state $s_{t+1}$ as input, an action value network within the framework can calculate the Q-value estimation and identify the action with the largest value via

$$
a_{t+1}^{i}=\arg \max _{a} Q\left(s_{t+1}, a ; \theta_{t}^{i}\right), i=1,2, \ldots, N,
$$

Fig. 4 The update process of the ensemble Q-network in the proposed framework. $M$ target value networks generate the target Q-value estimate through the in-target minimization mechanism, while $N$ Q action value networks independently update the parameters using the self-generated Q-value estimate and the target Q-value derived from $M$ target value networks
![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-07.jpg?height=640&width=1247&top_left_y=193&top_left_x=644)

where $\theta_{t}^{i}$ is the parameter set of the $i$-th action value network at step $t$. The next state $s_{t+1}$ and the action $a_{t+1}^{i}$ are fed into the $i$-th target value network to get the Q-value estimation $\hat{Q}_{i}\left(s_{t+1}, a_{t+1}^{i} ; \hat{\theta}_{t}^{i}\right)$. By utilizing the in-target minimization technique, the estimation of the return at step $t$ can be derived as

$$
y_{t}=r_{t}+\gamma \min _{m \in M} \hat{Q}_{m}\left(s_{t+1}, a_{t+1}^{m} ; \hat{\theta}_{t}^{m}\right),
$$

where $M$ is a randomly sampled index set from $N, \hat{Q}_{m}$ denotes the target network of the $m$-th action value network, and $\hat{\theta}_{t}^{m}$ represents the learnable parameter of the target network $\hat{Q}_{m}$ at step $t$.

Based on the Q-value estimations and the target return $y_{t}$ obtained by (6), RELight updates each action value network by minimizing the $M S E$ loss:

$$
L\left(\theta_{t}^{i}\right)=\frac{1}{2}\left[Q\left(s_{t}, a_{t}^{i} ; \theta_{t}^{i}\right)-y_{t}\right]^{2} .
$$

After multiple updates to the action value network, RELight utilizes the soft update algorithm [22] to gradually blend the parameters of the target value network with those of the action value network through

$$
\hat{\theta}_{t+1}^{i}=\rho \hat{\theta}_{t}^{i}+(1-\rho) \theta_{t}^{i},
$$

where $0 \ll \rho \leq 1$ is a weight factor that adjusts the proportion of parameter updates. The soft update algorithm maintains fixed target Q-values during each learning iteration, thereby enhancing the reliability of the learning process and promoting stability by providing a smoother and more gradual transition for the target network's weights.

### 4.4 Algorithm

The comprehensive process of RELight is presented in Algorithm 1, outlining the step-by-step procedure for its functioning. In this subsection, we will delve into a thorough and elucidating explanation of the algorithm. It all begins with the first line, where the model initializes all network parameters and relevant variables, setting the foundation for subsequent operations. This initialization step ensures that the model starts with appropriate configurations, crucial for the effectiveness of its learning and adaptation capabilities.

```
Algorithm 1 Random Ensemble Double DQN Light.
    Initialize action value network's parameters \(\theta_{i}, i=1,2, \ldots, N\) and
        set target network's parameters \(\hat{\theta}_{i}=\theta_{i}\) for \(i=1,2, \ldots, N\). Build an
        empty replay memory \(D\)
        for epoch \(=1,2, \ldots\) do
            Get the current observation state \(s_{t}=s_{0}\)
            for \(i=1,2, \ldots, N\) do
                Choose \(a_{t}^{i} \in A\) according to (4)
            end for
            Aggregate decisions from \(N\) action value networks and conduct
        a vote to determine the final action, \(a_{t}\)
            Perform action \(a_{t}\) to collect reward \(r_{t}\) and next state \(s_{t+1}\)
            Store transition \(\left(s_{t}, a_{t}, r_{t}, s_{t+1}\right)\) in the replay memory \(D\)
            for \(U\) updates do
                Randomly extract a batch of transition samples \(B\) from \(D\)
                Randomly select \(M\) target value networks
                Calculate target value estimate \(y_{t}\) according to (6)
                for \(j=1,2, \ldots, N\) do
                    Update action value network's parameters \(\theta_{t}^{j}\) using
                    \(\nabla_{\theta_{t}^{j}} \frac{1}{|B|} \sum_{\left(s_{t}, a_{t}, r_{t}, s_{t+1}\right) \in B}\left(Q_{j}\left(s_{t}, a_{t} ; \theta_{t}^{j}\right)-y_{t}\right)^{2}\)
                    Update target networks by (8)
                end for
            end for
            \(s_{t} \leftarrow s_{t+1}\)
    end for
```

Lines 3-6 depict the procedure for gathering action decisions from $N$ action value networks. Lines 7-9 elucidate how $N$ action value networks collaborate to generate final action decisions and collect empirical data. In line 12, RELight stochastically selects $M$ target value networks from $N$ candidates to compute the target return (i.e., $y_{t}$ ). Lines 13-15 elaborate on updating the action value networks with sampled empirical data, where $U$ denotes the update-to-data ratio. In line 16, RELight updates the parameters of target value networks via a soft update algorithm.

### 4.5 Complexity analysis

RELight incorporates $N$ Double Deep Q-networks (DDQN) to coordinate traffic signal control decisions. However, each DDQN module operates independently from the others, resulting in RELight's time and space requirements remaining close to $O\left(m^{2} H \cdot N\right)$ and $O\left(m^{2} H\right)$.

### 4.5.1 Space complexity

RELight accepts the traffic observation state as input, outputs the value of all possible actions at this state, and selects the optimal action based on the value. Assuming the embedding dimension of the input state is $k$ and the output size is $a$, each Double Deep Q-network comprises $H$ fully connected layers with $m$ neurons in each layer. The space complexity of each component of RELight is as follows: 1) State Embedding Layer: $k m+m$; 2) Feature Representation Layer: $\left(m^{2}+\right.$ $m) H$; 3) Value Estimation Layer: $a m+m$. Hence, the total number of neural network parameters that need to be stored in RELight is $N\left(m^{2} H+m(k+H+m+2)\right)$. Intuitively, the size of neurons $m$ in each hidden layer is significantly larger than the input size $k$, output dimension $a$, and number of hidden layers $H$. Therefore, the space complexity of RELight is $O\left(m^{2} H \cdot N\right)$.

### 4.5.2 Time complexity

The $N$ Double Deep Q-networks in RELight are mutually independent and thus can be executed in parallel. Based on this assumption, we can get the time complexity in each component of RELight as follows: 1) State Embedding Layer: $O((k+1) m)$; 2) Feature Representation Layer: $O\left(m^{2} H\right)$; 3) Value Estimation Layer: $O((a+1) m)$. Hence the total time complexity of RELight is $O\left(m^{2} H\right)$.

## 5 Experiment

Within this section, we conduct a series of experiments, evaluating the efficacy of our proposed method on a diverse set of datasets. These datasets comprise four synthetic datasets, simulating various traffic scenarios, and one real-world dataset, reflecting actual traffic conditions. The objective is to comprehensively assess the performance and robustness of our approach across different scenarios. Furthermore, as we progress through this section, we showcase a collection of insightful case studies. These case studies serve to provide practical and specific examples of how our method performs in real-life traffic situations. By presenting these case studies towards the end of the section, we aim to offer a deeper understanding of the method's practical applications and potential benefits in addressing real-world traffic management challenges.

### 5.1 Settings

We conduct experiments on SUMO (Simulation of Urban Mobility), an open-source platform that allows users to implement and test various traffic control strategies. Given the traffic flow patterns, SUMO can automatically generate the traffic flow according to the traffic environment. Take the environmental information observed by the simulator as input, and RELight outputs the real-time action decision. The simulator then advances to the next state after completing the action decision and returning the reward. By repeating the above steps, RELight can gather enough experience data. According to SUMO's standard, the green and red lights must be separated by a 3-second yellow light to ensure the safety of vehicles entering the intersection. The main model parameters used in the experiment and the weights of each element in the reward function are detailed in Tables 2 and 3, respectively.

### 5.2 DataSets

### 5.2.1 Synthetic data

For our study, we gathered synthetic data from a four-way intersection featuring six lanes, with three entry lanes and

Table 2 Parameter Settings
| Model Parameter | Value |
| :--- | :--- |
| Action time interval | 5s |
| Reward discount factor $\gamma$ | 0.8 |
| Batch size | 20 |
| Experience pool size | 1000 |
| Learning rate | 0.001 |
| Number of Q-network $N$ | 10 |
| Number of $Q^{\prime}$-network in-target $M$ | 4 |
| UTD ratio $U$ | 20 |
| Soft update coefficient $\rho$ | 0.995 |


Table 3 Weight coefficients of the reward function
| Coefficient | $\alpha_{1}$ | $\alpha_{2}$ | $\alpha_{3}$ | $\alpha_{4}$ | $\alpha_{5}$ | $\alpha_{6}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Value | -0.25 | -0.25 | -0.25 | -5.0 | 1.0 | 1.0 |


three exit lanes in each direction. Each lane extends to a length of 150 meters. For vehicles in the west-east lanes, the WEG phase permits them to either go through or turn left. However, they are only allowed to turn right when the signal phase is NSG. As for vehicles in the north-south lanes, the WEG phase only allows them to turn right, and they can either go through or turn left when the signal phase is NSG. Table 4 outlines four traffic flow conditions in the synthetic data: (a) switch traffic flow, (b) equal traffic flow, (c) unequal traffic flow, and (d) synthetic traffic flow, which is a combination of the first three.

### 5.2.2 Real-world data

Our experiments were conducted using a publicly available dataset ${ }^{1}$ collected from surveillance cameras installed at an intersection in Hangzhou, China. This dataset stores the traffic conditions at this intersection in both directions for one hour, and the average speed at which vehicles arrive at the junction is 0.514 vehicles per second. In the experiments, we first extract the trajectory information of the vehicles passing through the intersection. Then, we integrate these trajectories to generate traffic flow data and input them into SUMO for further processing.

### 5.3 Compared methods

To showcase the superiority of RELight, we perform a comprehensive comparative analysis, pitting our suggested method against several representative approaches from the two categories that are already in use. By conducting these comparisons, we aim to highlight the distinct advantages and improvements offered by RELight over existing methods. In the conventional traffic light control methods, we select the Fixed-cycle control method [25] and the Self-Organizing Traffic Light (SOTL) control method [9] as the baselines. In the RL-based traffic light control methods, we compare the performance of our proposed method with the DRLTL [31] method and the IntelliLight [39] method. In addition, we also compare the proposed method with several of its variants. Please note that we align the baselines with the default hyperparameters set in the corresponding studies and eliminate the pre-training stage in the RL-based method to facilitate a fair comparison.

[^1]Table 4 Configurations for synthetic traffic data
| Configuration | Begin | End | Number | Condition |
| :--- | :--- | :--- | :--- | :--- |
| switch | 0 | 36000 | 14400 | WEG |
|  | 36001 | 72000 | 14400 | NSG |
| equal | 0 | 72000 | 2400 | WEG |
|  | 0 | 72000 | 2400 | NSG |
| unequal | 0 | 72000 | 14400 | WEG |
|  | 0 | 72000 | 2400 | NSG |
| synthetic | 0 | 72000 |  | switch |
|  | 72001 | 144000 |  | equal |
|  | 144001 | 216000 |  | unequal |


## Traditional TSC Methods

- Fixed-cycle Control (FC) [25]: The fixed cycle method controls traffic signals through a predetermined sequence and duration of signal phases. However, this approach lacks the adaptability to dynamic changes in the environment and is therefore only suitable for stable traffic conditions.
- Self-Organizing Traffic Light Control (SOTL) [9]: Compared to the fixed cycle control method, SOTL is more adaptable and flexible in response to changes in the environment. The predefined set of rules in SOTL allows for limited responsiveness to environmental changes (such as adjusting light states when queue lengths exceed preset thresholds). However, this approach's performance significantly deteriorates when environmental changes fall outside the scope of these rules.

## RL-based TSC Methods

- Deep Reinforcement Learning for Traffic Light Control (DRLTL) [31]: DRLTL utilizes deep reinforcement learning techniques to optimize traffic light control strategies. The sole state of the agent is the image of the road intersection, while other fine-grained environmental features are disregarded.
- Intelligent Traffic Light Control (IntelliLight) [39]: IntelliLight is an advanced DRL-based approach for intelligent traffic light control that incorporates multiple fine-grained features at the target intersection compared to the DRLTL method. Additionally, a phase-gated model is designed to prioritize the influence of the current traffic signal phase on road traffic.

## Variants of RELight

- RELight-ne: In this variant, the ensemble learning model is omitted. When formulating a control strategy, a random

Table 5 Performance on switch configuration
| Method | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| Fixed-cycle | 8.532 | 2.479 | 42.230 |
| SOTL | 0.006 | 1.598 | 24.129 |
| DRLTL | 91.412 | 4.483 | 277.430 |
| IntelliLight | 8.125 | 1.883 | 56.109 |
| RELight | 0.076 | 1.619 | 3.841 |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics
selection process is employed to choose one of the $N$ networks for Q-value calculation and action execution.

- RELight-dqn: The original Deep Q-network is employed to estimate the future return in this particular variation.
- RELight-ac: The Actor-Critic framework is utilized in this approach, with a specialized policy network employed for action decision generation and multiple critic networks used to estimate action value.

### 5.4 Evaluation metric

RELight offers a powerful combination of deep reinforcement learning and ensemble learning methodologies, effectively addressing Traffic Signal Control (TSC) problems. It also integrates an in-target minimization strategy designed to reduce overestimation bias and ensure accurate performance evaluation. To gauge the effectiveness of our proposed method, we use a collection of widely accepted metrics commonly used in existing research. These metrics act as reliable performance indicators and enable us to rigorously evaluate the effectiveness of RELight in comparison to other established approaches. Utilizing these metrics provides valuable insights into various aspects of RELight's performance, including traffic flow optimization, queue length reduction, and overall traffic management efficiency.

- Queue length: This metric represents the mean queue length across all lanes at the intersection, with a smaller value indicating fewer vehicles waiting. Rather than directly incorporating queue length into the reward

Table 6 Performance on equal configuration
| Method | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| Fixed-cycle | 1.105 | 2.614 | 34.278 |
| SOTL | 19.874 | 4.384 | 177.747 |
| DRLTL | 3.405 | 3.431 | 52.075 |
| IntelliLight | 0.261 | 1.760 | 0.868 |
| RELight | 0.223 | 1.733 | 0.835 |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics

Table 7 Performance on unequal configuration
| Method | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| Fixed-cycle | 4.159 | 3.551 | 36.893 |
| SOTL | 20.227 | 5.277 | 69.838 |
| DRLTL | 16.968 | 4.704 | 66.485 |
| IntelliLight | 0.865 | 2.676 | 3.133 |
| RELight | 0.843 | 2.974 | 3.068 |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics
function defined in (1), we calculate its variance in all directions. By doing so, the agent can effectively balance queue lengths for each lane and prevent prolonged delays for traffic traveling in any direction.

- Delay: This metric displays the average delay across all lanes at the intersection, with lower values indicating higher travel speeds.
- Travel time: The metric calculates the average travel time for vehicles traversing the junction. A small travel time indicates a lower level of congestion on the road.

### 5.5 Results

We provide a detailed analysis of RELight using carefully designed experiments on synthetic and real-world datasets. The performance of RELight against the baselines is initially compared in this section. Following that, we examine how the hyper-parameters affect performance and investigate the interpretability of the generated strategy in various traffic flow scenarios.

### 5.5.1 Performance comparison with SOTA methods

Using the synthetic dataset with four different configurations, we conducted comparative experiments between RELight and state-of-the-art (SOTA) baselines. The experimental results presented in Tables 5, 6, 7, and 8 demonstrate that RELight outperforms all other baselines, particularly in terms of queue length and travel time metrics. With the exception

Table 8 Performance on synthetic configuration
| Method | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| Fixed-cycle | 4.601 | 2.883 | 39.707 |
| SOTL | 13.372 | 3.753 | 54.014 |
| DRLTL | 91.887 | 4.917 | 469.417 |
| IntelliLight | 3.062 | 2.177 | 18.782 |
| RELight | 0.485 | 2.161 | 2.728 |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics

Table 9 Performance on the real-world dataset
| Method | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| Fixed-cycle | 19.542 | 3.377 | 84.513 |
| SOTL | 16.603 | 4.070 | 64.833 |
| DRLTL | 54.148 | 4.209 | 166.861 |
| IntelliLight | 8.425 | 4.440 | 20.920 |
| RELight | 2.733 | 3.610 | 5.837 |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics
of the switch configuration, RELight outperforms traditional traffic light control benchmarks on almost all datasets. We believe this is because RELight is more adaptable to changing traffic environments than the predefined rule-based method. However, in cases where the changes in the traffic environment are uncomplicated, predefined rule-based solutions prove to be more straightforward and effective, yielding superior performance. Although IntelliLight can produce a better delay than RELight in the unequal setting, it performs poorly in the majority of synthetic settings. The reason is that RELight has a high data utilization rate, and it uses ensemble learning to improve the stability and accuracy of decision-making. Furthermore, we find that the IntelliLight method with a fine-grained reward function outperforms the DRLTL method based on a single metric, which is consistent with the results described in [39]. The experimental results across all synthetic scenarios demonstrate that RELight exhibits enhanced robustness and adaptability in complex and dynamic environments.

We conducted experiments on a real-world dataset and presented the results in Table 9. The findings demonstrate that RELight has made significant progress in both queue length and travel time, with most RL-based TSC approaches outperforming conventional TSC methods on this dataset. But to our surprise, DRLTL achieved the worst performance on the real-world dataset. We think this is because the DRLTL model only uses the image of the road intersection as the state, which makes the performance depend on the model's capacity for feature extraction.

Table 10 Performance of different variants on switch configuration
| Method | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| RELight | 0.045 | 1.614 | 3.783 |
| RELight-ne | 1.053 | 1.659 | 5.144 |
| RELight-ac | 25.61 | 7.232 | 20.859 |
| RELight-dqn | 0.036 | 1.612 | 3.772 |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics

Table 11 Performance of different variants on equal configuration
| Method | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| RELight | 0.212 | 1.721 | 0.829 |
| RELight-ne | 0.220 | 1.728 | 0.832 |
| RELight-ac | 27.015 | 4.630 | 20.386 |
| RELight-dqn | 0.217 | 1.725 | 0.831 |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics

### 5.5.2 Performance comparison with variants

To validate the effectiveness of each module in the RELight model, we construct three variants based on RELight and conduct comparative experiments between RELight and variant methods on four simulation datasets. The experimental results are detailed in Tables 10, 11, 12 and 13. From these tables, we can draw the following conclusions: 1) It is better to use Double DQN than original DQN and Actor-Critic according to the performance improvement of RELight over RELight-dqn and RELight-ac, which illustrates the importance of the Double DQN model. 2) Without ensemble learning, RELight-ne achieves a significantly worse performance than RELight. It reveals that ensemble learning plays an important role in improving performance.

Figure 5 presents the performance variation curves of RELight and its variants across four simulation datasets. In Fig. 5(a), the dramatic shifts in traffic flow within the switch environment lead to significant deviations in the control strategies of RELight and its variants. However, both RELight and RELight-dqn, which employ ensemble learning, are capable of rapidly stabilizing the decision-making process. As depicted in Fig. 5(b), the performance curve of each algorithm exhibits slight fluctuations before eventually stabilizing. This is attributed to the uniform switching of traffic flow between the east-west and south-north directions in the equal environment. Conversely, in the unequal environment where traffic flow is concentrated in a specific direction, there are no frequent drastic changes, resulting in a stable performance curve as depicted in Fig. 5(c). Experiments

Table 12 Performance of different variants on unequal configuration
| Method | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| RELight | 0.822 | 3.055 | 2.964 |
| RELight-ne | 0.918 | 3.132 | 3.029 |
| RELight-ac | 33.830 | 3.747 | 16.766 |
| RELight-dqn | 0.857 | 3.087 | 2.983 |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics

Table 13 Performance of different variants on synthetic configuration
| Method | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| RELight | 0.801 | 3.047 | 2.947 |
| RELight-ne | 0.785 | 3.031 | 2.941 |
| RELight-ac | 18.695 | 5.444 | 47.610 |
| RELight-dqn | 0.860 | 3.077 | 2.991 |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics
were conducted with RELight and its variants in a synthetic environment composed of switch, equal, and unequal environments, with the results presented in Fig. 5(d). The findings suggest that the ensemble learning module in RELight contributes to enhancing both the stability and accuracy of decision-making. The training process of RELight-ac has been omitted from Fig. 5 due to its difficulty in convergence and significant performance gap compared to other variant algorithms. Including RELight-ac with other variants in the same figure would obscure important training details for readers.

Overall, the excellent performance on synthetic and realworld datasets suggests that RELight can learn better traffic light control strategies than existing methods. Furthermore, the comparison between RELight and its variants serves as validation for each crucial component within the model. In the following section, we will conduct a detailed examination of how specific hyperparameters impact the model.

### 5.6 Study of RELight

In the RELight framework, we aim to introduce the UTD ratio as a means of optimizing data utilization and enhancing model learning efficiency. To mitigate variance in Q-function estimation and overestimation bias resulting from increased UTD ratios, we have developed an ensemble deep reinforcement learning framework that incorporates an intarget minimization mechanism. To validate the efficacy of each module, we will examine the impact of various critical control parameters on performance (i.e., the queue length) in subsequent sections.

### 5.6.1 Different number of Q-functions

Parameter $N$ in the RELight model controls the number of DDQN networks, which has an impact on the variance of the Q-function estimation. A large $N$ entails a vast number of network parameters and requires significant computational resources, while an excessively small $N$ may forfeit the benefits of ensemble learning. When we set $N$ to 1 , RELight degrades to a conventional double-deep Q-learning network. To study how the number of Q-networks affects

![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-12.jpg?height=1024&width=1721&top_left_y=1399&top_left_x=172)
Fig. 5 Training process of different variants on four synthetic datasets

Table 14 Performance of RELight with different $N$
| N | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| 2 | $0.873 \pm 0.029$ | $3.100 \pm 0.039$ | $3.010 \pm 0.022$ |
| 4 | $0.863 \pm 0.041$ | $3.098 \pm 0.035$ | $3.001 \pm 0.027$ |
| 8 | $0.863 \pm 0.010$ | $3.093 \pm 0.010$ | $3.006 \pm 0.006$ |
| 10 | $\mathbf{0 . 8 4 3} \pm \mathbf{0 . 0 1 4}$ | $\mathbf{3 . 0 6 8} \pm \mathbf{0 . 0 1 4}$ | $\mathbf{2 . 9 7 4} \pm \mathbf{0 . 0 1 2}$ |
| 20 | $0.883 \pm 0.027$ | $3.118 \pm 0.014$ | $3.048 \pm 0.017$ |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics
the performance of RELight, we conduct experiments with $N=\{2,4,8,10,20\}$ and fix $M=2$ and display the results in Table 14. We can observe from this table that RELight performs better on all three metrics as the value of $N$ increases. Table 14 further shows that RELight performs at its peak when $N$ equals 10 .

Figure 6 displays the training process of RELight, where each curve in this figure provides an intuitive description of the variation trend of the queue length of RELight with a given $N$ over the training iterations. As is shown in this figure, RELight can achieve a faster convergence speed and a more stable training process with an increase of $N$. This finding demonstrates the importance of ensemble learning in reducing the variance of the value estimation and stabilizing the training process. We also sort the performance (the queue length) of RELight with different $N$ in ascending order and display the results in the legend part. The results show that a large $N$ can stabilize the training process, but may cause performance losses. A very small $N$ will compromise both stability and performance. In the following sections, we mainly choose $N=10$ to perform the experiments.

### 5.6.2 Different number of chose Q-functions

Parameter $M$ controls the number of the Q-networks used to update the model. By setting an appropriate value for $M$, RELight can reduce the estimated variance of the Q-

Table 15 Performance of RELight with different $M$
| M | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| 1 | $0.851 \pm 0.037$ | $3.080 \pm 0.032$ | $2.981 \pm 0.025$ |
| 4 | $\mathbf{0 . 8 4 5} \pm \mathbf{0 . 0 2 6}$ | 3.080 ± 0.021 | $2.974 \pm \mathbf{0 . 0 2 2}$ |
| 8 | $0.850 \pm 0.035$ | 3.084 ± 0.028 | $2.979 \pm 0.020$ |
| 10 | $0.913 \pm 0.070$ | $3.136 \pm 0.029$ | $3.009 \pm 0.027$ |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics
function and speed up the training process. We fix $N$ to 10 and conduct experiments with $M=\{1,4,8,10\}$ to study the impact of the parameter $M$ on the model's performance. Table 15 performs RELight changing over $M$. A very small $M$ weakens the influence of in-target minimization and is not conducive to controlling the overestimation bias, but a large $M$ will make a Q-estimation of the Q-functions in the model too conservative and reduce the learning efficiency. This is the reason why the performance of RELight is first on the decrease and then on the increase after $M=4$.

Figure 7 plots the training process of RELight with different $M$ over the training iterations. As $M$ increases, the stability of RELight shows a clear decreasing tendency, since a larger $M$ allows more Q-networks to participate in the updating process. When $M$ is too large or too near to $N$, the estimation of the Q-function based on the in-target minimization becomes overly conservative and reduces learning efficiency. For instance, the performance curve of RELight exhibits substantial fluctuations when $M=10$, with the average performance being at its poorest. In addition, too many networks will bring a large number of learning parameters, which can impede training.

### 5.6.3 UTD

Agents in the RL-based traffic light control model can only gather a small amount of experience data through environment interaction, which is insufficient to fulfill the model's training requirements. In order to fully exploit the experience

Fig. 6 Training process of RELight with different $N$
![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-13.jpg?height=526&width=1095&top_left_y=1957&top_left_x=800)

Fig. 7 Training process of RELight with different $M$
![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-14.jpg?height=524&width=1099&top_left_y=197&top_left_x=798)

data, we introduce the UTD ratio into RELight. This significantly increases data utilization and reduces the dependence of the model on the volume of experience data by allowing the RELight to update the model many times following an interaction. We experimented with the method using various UTD values of 10, 20, 30, 40, and 50 to see how varying UTD ratios affected its performance.

Figure 8 plots the training process of RELight under different UTD values. The results show that in the TSC environment, RELight can benefit from increasing the UTD ratio. Unfortunately, the stability of the model starts to decline and the training curve fluctuates when the UTD ratio goes above a specific threshold. As can be seen from this figure, the data utilization rate of the model is not high enough when the value of UTD is less than 20, and there is still potential for development. However, an extremely high UTD ratio may cause the estimation of the Q-value to be erroneous, undermining the algorithm's performance and stability. In addition, the large shadow on the curve of $U=40$ and $U=50$ indicates that a large UTD value will result in a significant variance and make it difficult for the model to converge. Figure 8 further demonstrates that when $U=20$, RELight provides the best stability.

Table 16 presents the final performance of RELight at UTD ratio values ranging from 10 to 50. As shown in this table, the performance of RELight first increases and then decreases as the UTD value increases, and RELight achieves the best performance when $U=20$. Therefore, we primarily set $U=20$ for conducting subsequent experiments.

### 5.7 Interpretation of learned policy

The traffic light control strategies learned by our proposed RELight algorithm are further examined in this section. For each traffic flow scenario included in the simulation dataset, we plot the control decision of RELight at each step in Fig. 9. The horizontal axis in the subgraph represents the time step of the experiment, while the vertical axis represents optional actions (WEG for green light in the west-east direction and NSG for green light in the north-south direction). The action choice made by RELight at a specific time step is depicted by a green vertical line.

Figure 9(a) displays the traffic signal control strategy learned by RELight under the switch environment. In this case, the entire training process was divided into two parts according to time, with only east-west traffic flow at the intersection in the first part and north-south traffic flow in the second part. From this figure, we can see that the strategy is more inclined to select the WEG phase in the first half of the period, while mainly setting green lights in the

Fig. 8 Queue Length of RELight with different UTD
![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-14.jpg?height=534&width=1099&top_left_y=1947&top_left_x=798)

Table 16 Performance of RELight with different UTD ratio
| UTD | Queue length | Delay | Travel time |
| :--- | :--- | :--- | :--- |
| 10 | $0.890 \pm 0.012$ | $3.108 \pm 0.015$ | $3.008 \pm 0.008$ |
| 20 | $\mathbf{0 . 8 4 3} \pm \mathbf{0 . 0 2 2}$ | $\mathbf{3 . 0 6 8} \pm \mathbf{0 . 0 2 3}$ | $\mathbf{2 . 9 7 4} \pm \mathbf{0 . 0 1 6}$ |
| 30 | $0.864 \pm 0.013$ | $3.090 \pm 0.013$ | $2.989 \pm 0.009$ |
| 40 | $0.905 \pm 0.058$ | $3.119 \pm 0.046$ | 3.004 ± 0.024 |
| 50 | $0.895 \pm 0.041$ | $3.117 \pm 0.032$ | $3.018 \pm 0.031$ |


Bold in the table indicates the best performance achieved by all methods under different evaluation metrics
north-south direction in the late stage. The results illustrate that RELight is capable of dynamically updating control decisions in response to the traffic conditions in the environment and paying more attention to exploring regions with greater influence on the reward.

Figure 9(b) illustrates the traffic light control strategy acquired by RELight in the equal scenario, where vehicles from all directions approach the intersection at identical speeds. Unlike RELight's TSC strategy in the switch environment, its TSC strategy in an equal environment is more evenly distributed across both directions, aligning with changes in traffic flow within the setting.

Figure 9(c) provides a clear explanation of the traffic signal control strategy learned by RELight in the unequal environment, where vehicles predominantly approach the intersection from the east and west directions as opposed to the north-south direction in the equal environment. The figure demonstrates that the agent allocated the east-west direction a much longer green light time than the north-south direction, which corresponds to the situation of traffic flow in this case.

We also analyze the action decision made by RELight in the synthetic environment and display the result in Fig. 9(d). The combination of three traffic flow settings makes the traffic flow in the synthetic environment more complicated. Figure 9(d) illustrates that RELight can dynamically adjust the signal light control strategy according to different traffic flows to make signal light control decisions that are more in line with the traffic environment. This result fully demonstrates the adaptability and robustness of RELight.

![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-15.jpg?height=1258&width=1500&top_left_y=1165&top_left_x=281)
Fig. 9 Traffic signal control strategies generated by RELight on four synthetic datasets

## 6 Conclusion

In this study, we explore the intelligent control of traffic lights at an urban intersection. To effectively tackle the traffic light control problem, we first formulate it as a Markov decision process and subsequently develop a DRL-based framework (named RELight) to resolve it. Leveraging the robust exploration capability of reinforcement learning, RELight can discern the optimal traffic light control strategy that is adaptable to dynamic traffic environments, without the need for any prior knowledge or pre-training procedures. Furthermore, RELight bolsters the stability and effectiveness of the learning process by integrating ensemble learning and UTD ratio into traffic light control problems. The superiority of RELight over existing methods is validated through comprehensive experiments conducted on four synthetic traffic datasets and one real-world traffic dataset.

The current scope of RELight is confined to the twophase scenario of a single intersection, overlooking complex signal phase transformations and multi-intersection traffic interactions prevalent in real-world traffic environments. As such, our future endeavors will be geared towards controlling traffic lights in more complex intersection scenarios and achieving collaborative control of signal lights across multiple intersections.

Acknowledgements This research was supported in part by grant 61876138 from the National Science Foundation of China. Any opinions, findings, and conclusions expressed herein are those of the authors and do not necessarily reflect the views of the funding agencies.

Author Contributions Jianbin Huang provided the research ideas and was responsible for the formulation and implementation of the research plan; Qinglin Tan proposed the method framework and conducted experiments; Ruijie Qi collated the data and visualized the experimental results; He Li prepared and revised the initial draft; Qinglin Tan, Ruijie Qi and He Li collaboratively analyzed and discussed the experimental results and drew conclusions.

Data Availability The data that support the findings of this study are openly available in (https://traffic-signal-control.github.io/).

## Declarations

Ethical approval Not applicable.
Competing interests The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## References

1. Abdoos M, Mozayani N, Bazzan AL (2014) Hierarchical control of traffic signals using q-learning with tile coding. Appl Intell 40:201-213
2. Chacha Chen HW, Xu N, Zheng G et al (2020) Toward a thousand lights: decentralized deep reinforcement learning for large-scale traffic signal control. In: Proceedings of the thirty-fourth AAAI conference on artificial intelligence (AAAI'20), New York, NY, USA, pp 7-12
3. Chen C, Wei H, Xu N et al (2020) Toward a thousand lights: decentralized deep reinforcement learning for large-scale traffic signal control. In: Proceedings of the AAAI conference on artificial intelligence, pp 3414-3421
4. Chen X, Wang C, Zhou Z et al (2021) Randomized ensembled double q-learning: learning fast without a model. In: 9th International conference on learning representations, ICLR 2021, Virtual event, Austria. OpenReview.net, https://openreview.net/forum?id=AY8zfZm0tDd. Accessed 3-7 May 2021
5. Du W, Ye J, Gu J et al (2023) Safelight: a reinforcement learning method toward collision-free traffic signal control. In: Proceedings of the AAAI conference on artificial intelligence, pp 14,801-14,810
6. El-Tantawy S, Abdulhai B (2010) An agent-based learning towards decentralized and coordinated traffic signal control. In: 13th International IEEE conference on intelligent transportation systems. IEEE, pp 665-670. https://doi.org/10.1109/ITSC.2010.5625066
7. El-Tantawy S, Abdulhai B, Abdelgawad H (2013) Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto. IEEE Trans Intell Transp Syst 14(3):1140-1150
8. Fujimoto S, Hoof H, Meger D (2018) Addressing function approximation error in actor-critic methods. In: International conference on machine learning. PMLR, pp 1587-1596
9. Gershenson C (2005) Self-organizing traffic lights. Complex Syst 16(1). http://www.complex-systems.com/abstracts/v16_i01_a02. html
10. Haddad J, De Schutter B, Mahalel D et al (2010) Optimal steady-state control for isolated traffic intersections. IEEE Trans Autom Control 55(11):2612-2617. https://doi.org/10.1109/TAC. 2010.2060245
11. van Hasselt H, Guez A, Silver D (2016) Deep reinforcement learning with double q-learning. In: Proceedings of the thirtieth AAAI conference on artificial intelligence, Phoenix, Arizona, USA, vol 30. AAAI Press, pp 2094-2100. http://www.aaai.org/ocs/index.php/AAAI/AAAI16/paper/view/12389. Accessed 12-17 Feb 2016
12. Huang J, Tan Q, Li H et al (2022) Monte carlo tree search for dynamic bike repositioning in bike-sharing systems. Appl Intell 52(4):4610-4625. https://doi.org/10.1007/s10489-021-02586-x
13. Hunt P, Robertson D, Bretherton R et al (1981) Scoot-a traffic responsive method of coordinating signals. Tech rep
14. Ji S, Zheng Y, Wang Z et al (2019) A deep reinforcement learning-enabled dynamic redeployment system for mobile ambulances. Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies 3(1):1-20. https://doi.org/10.1145/3314402
15. Jiang Q, Qin M, Shi S et al (2022) Multi-agent reinforcement learning for traffic signal control through universal communication method. arXiv preprint arXiv:2204.12190
16. Koonce P, Rodegerdts L (2008) Traffic signal timing manual. Tech rep, United States. Federal Highway Administration
17. Li H, Huang J, Yuan H et al (2021) A two-phase method to balance the result of distributed graph repartitioning. IEEE Transactions on Big Data 8(6):1580-1591
18. Li H, Li X, Su L et al (2022) Deep spatio-temporal adaptive 3d convolutional neural networks for traffic flow prediction. ACM Transactions on Intelligent Systems and Technology (TIST) 13(2):1-21

19. Li H, Jin D, Li X et al (2023) Dmgf-net: an efficient dynamic multigraph fusion network for traffic prediction. ACM Transactions on Knowledge Discovery from Data
20. Li L, Lv Y, Wang FY (2016) Traffic signal timing via deep reinforcement learning. IEEE/CAA Journal of Automatica Sinica 3(3):247-254
21. Liang X, Du X, Wang G et al (2019) A deep reinforcement learning network for traffic light cycle control. IEEE Trans Veh Technol 68(2):1243-1253
22. Lillicrap TP, Hunt JJ, Pritzel A et al (2016) Continuous control with deep reinforcement learning. In: 4th International conference on learning representations, ICLR 2016, San Juan, Puerto Rico, Conference track proceedings. arXiv:1509.02971. Accessed 2-4 May 2016
23. Lowrie P (1990) Scats, sydney co-ordinated adaptive traffic system: a traffic responsive method of controlling urban traffic
24. Mao F, Li Z, Li L (2022) A comparison of deep reinforcement learning models for isolated traffic signal control. IEEE Intell Transp Syst Mag 15(1):160-180
25. Miller AJ (1963) Settings for fixed-cycle traffic signals. Journal of the Operational Research Society 14(4):373-386. https://doi.org/10.1057/jors. 1963.61
26. Mirchandani P, Head L (2001) A real-time traffic signal control system: architecture, algorithms, and analysis. Transportation Research Part C: Emerging Technologies 9(6):415-432. https://doi.org/10.1016/S0968-090X(00)00047-4, https://www.sciencedirect.com/science/article/pii/S0968090X00000474
27. Mousavi SS, Schukat M, Howley E (2017) Traffic light control using deep policy-gradient and value-function-based reinforcement learning. IET Intel Transport Syst 11(7):417-423
28. Nikishin E, Schwarzer M, D'Oro P et al (2022) The primacy bias in deep reinforcement learning. In: International conference on machine learning. PMLR, pp 16,828-16,847
29. Nishi T, Otaki K, Hayakawa K et al (2018) Traffic signal control based on reinforcement learning with graph convolutional neural nets. In: 2018 21st International conference on intelligent transportation systems (ITSC). IEEE, pp 877-883
30. Noaeen M, Naik A, Goodman L et al (2022) Reinforcement learning in urban network traffic signal control: a systematic literature review. Expert Syst Appl 199:116,830
31. Van der Pol E, Oliehoek FA (2016) Coordinated deep reinforcement learners for traffic light control. Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016) 8:21-38
32. Roess RP, Prassas ES, McShane WR (2004) Traffic engineering. Pearson/Prentice Hall
33. Silver D, Huang A, Maddison CJ et al (2016) Mastering the game of go with deep neural networks and tree search. Nature 529(7587):484-489
34. Silver D, Schrittwieser J, Simonyan K et al (2017) Mastering the game of go without human knowledge. Nature 550(7676):354-359
35. Urbanik T, Tanaka A, Lozner B et al (2015) Signal timing manual, vol 1. Transportation Research Board Washington, DC
36. Varaiya P (2013) The max-pressure controller for arbitrary networks of signalized intersections. Springer, New York, NY, pp 27-66. https://doi.org/10.1007/978-1-4614-6243-9_2
37. Wang M, Wu L, Li J et al (2022) Urban traffic signal control with reinforcement learning from demonstration data. In: 2022 International joint conference on neural networks (IJCNN). IEEE, pp 1-8
38. Wang T, Cao J, Hussain A (2021) Adaptive traffic signal control for large-scale scenario with cooperative group-based multi-agent reinforcement learning. Transportation research part C: emerging technologies 125:103,046
39. Wei H, Zheng G, Yao H et al (2018) Intellilight: a reinforcement learning approach for intelligent traffic light control. In: Proceedings of the 24th ACM SIGKDD International conferenceon knowledge discovery \& data mining, KDD 2018, London, UK. ACM, pp 2496-2505. https://doi.org/10.1145/3219819.3220096. Accessed 19-23 Aug 2018
40. Wei H, Chen C, Zheng G et al (2019a) Presslight: learning max pressure control to coordinate traffic signals in arterial network. In: Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining, pp 1290-1298
41. Wei H, Xu N, Zhang H et al (2019b) Colight: learning networklevel cooperation for traffic signal control. In: Proceedings of the 28th ACM international conference on information and knowledge management, CIKM 2019, Beijing, China. ACM, pp 1913-1922. https://doi.org/10.1145/3357384.3357902. Accessed 3-7 Nov 2019
42. Wei H, Zheng G, Gayah V et al (2021) Recent advances in reinforcement learning for traffic signal control: a survey of models and evaluation. ACM SIGKDD Explorations Newsl 22(2):12-18
43. Wei Y, Mao M, Zhao X et al (2020) City metro network expansion with reinforcement learning. In: KDD '20: The 26th ACM SIGKDD conference on knowledge discovery and data mining, Virtual event, CA, USA. ACM, pp 2646-2656. https://doi.org/10. 1145/3394486.3403315. Accessed 23-27 Aug 2020
44. Wiering MA et al (2000) Multi-agent reinforcement learning for traffic light control. In: Machine learning: proceedings of the seventeenth international conference (ICML'2000), pp 1151-1158
45. Wong C, Wong S (2003) Lane-based optimization of signal timings for isolated junctions. Transportation Research Part B: Methodological 37(1):63-84
46. Wu Q, Wu J, Shen J et al (2022) Distributed agent-based deep reinforcement learning for large scale traffic signal control. Knowl-Based Syst 241:108,304
47. Xiong Y, Zheng G, Xu K et al (2019) Learning traffic signal control from demonstrations. In: Proceedings of the 28th ACM international conference on information and knowledge management, pp 2289-2292
48. Xu M, Wu J, Huang L et al (2020) Network-wide traffic signal control based on the discovery of critical nodes and deep reinforcement learning. Journal of Intelligent Transportation Systems 24(1):1-10
49. Ying Z, Cao S, Liu X et al (2022) Privacysignal: privacy-preserving traffic signal control for intelligent transportation system. IEEE Trans Intell Transp Syst 23(9):16,290-16,303
50. Zang X, Yao H, Zheng G et al (2020) Metalight: value-based metareinforcement learning for traffic signal control. In: Proceedings of the AAAI conference on artificial intelligence, pp 1153-1160. https://aaai.org/ojs/index.php/AAAI/article/view/5467
51. Zhang H, Liu C, Zhang W et al (2020) Generalight: improving environment generalization of traffic signal control via meta reinforcement learning. In: Proceedings of the 29th ACM international conference on information \& knowledge management, pp 1783-1792
52. Zheng G, Xiong Y, Zang X et al (2019) Learning phase competition for traffic signal control. In: Proceedings of the 28th ACM international conference on information and knowledge management, CIKM 2019, Beijing, China. ACM, pp 1963-1972. https://doi.org/10.1145/3357384.3357900. Accessed 3-7 Nov 2019

Publisher's Note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

Springer Nature or its licensor (e.g. a society or other partner) holds exclusive rights to this article under a publishing agreement with the author(s) or other rightsholder(s); author self-archiving of the accepted manuscript version of this article is solely governed by the terms of such publishing agreement and applicable law.
![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-18.jpg?height=474&width=386&top_left_y=221&top_left_x=176)

Jianbin Huang received the Ph.D. degree in pattern recognition and intelligent systems from Xidian University, Xi'an. In 2009, he held a postdoctoral research position with the University of Illinois at Urbana-Champaign. He is currently a Professor with the School of Computer Science and Technology, Xidian University. His research interests include data mining and knowledge discovery.
![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-18.jpg?height=476&width=386&top_left_y=803&top_left_x=176)

Qinglin Tan is currently pursuing the Ph.D. degree with the School of Computer Science and Technology, Xidian University, Xi'an, China. His research interests include spatio-temporal data mining, reinforcement learning, and traffic pattern analysis.
![](https://cdn.mathpix.com/cropped/1c7acd02-3292-46b8-a046-4210ef6af477-18.jpg?height=470&width=388&top_left_y=227&top_left_x=1060)

Ruijie Qi received her master's degree from the School of Computer Science and Technology, Xidian University, Xi'an, China. Her research interests include data mining, urban computing, and intelligent transportation system.

He Li received his PhD degree from the Department of Information and Communication Engineering of Chungbuk National University, Rep. of Korea. He is now an Associate Professor in the School of Computer Science and Technology, Xidian University, China. His research interests include graph data management, data mining, and knowledge graph.


[^0]:    Ruijie Qi and He Li contributed equally to this work.

    - Qinglin Tan
    qltan@stu.xidian.edu.cn
    Jianbin Huang
    jbhuang@xidian.edu.cn
    Ruijie Qi
    q18082551023@163.com
    He Li
    heli@xidian.edu.cn
    ${ }^{1}$ School of Computer Science and Technology, Xidian University, Xi'an 710071, Shaanxi Province, China

[^1]:    ${ }^{1}$ https://traffic-signal-control.github.io/

