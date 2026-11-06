# A survey of reinforcement and deep reinforcement learning for coordination in intelligent traffic light control 

Aicha Saadi ${ }^{1^{*}}$, Noureddine Abghour ${ }^{1}$, Zouhair Chiba ${ }^{1}$, Khalid Moussaid ${ }^{1}$ and Saadi Ali ${ }^{2}$

*Correspondence: saadi1.aicha2@gmail.com
${ }^{1}$ LIS Labs, Faculty of Sciences Ain Chock, Hassan II University of Casablanca, Casablanca, Morocco
${ }^{2}$ LPMMAT, Faculty of Sciences Ain Chock, Hassan II University of Casablanca, Casablanca, Morocco


#### Abstract

Intelligent traffic signal control is required for a transportation system to function properly. In contrast to existing traffic signals, where rules are typically developed manually, an intelligent traffic signal control system should dynamically adapt to real-time traffic. The use of reinforcement learning for intelligent traffic signal control is a growing trend, and recent studies have shown promising results. Reinforcement learning (RL) enables a single agent to learn and perform optimal actions independently, whereas multiagent reinforcement learning (MARL) enables traffic light controllers to learn, exchange and optimize their actions. However, none of the current studies has tested actual traffic data yet. This paper presents the primary techniques and methods (RL, DL, DRL, MARL, MADRL). The analysis of each technique, the learning of its strengths and limitations, in order to evaluate at which levels, they satisfy the requirements of urban traffic. The paper also lines some of the simulators, which perform adaptive traffic. Finally, we discuss the advantages, strengths, and weaknesses of the latest transformer models and graph neural network models. Keywords: Reinforcement learning, Deep reinforcement learning, Multi-agent reinforcement learning, Deep Q-network, Multi-agent deep Q-network, Traffic light control, Simulators, Transformer, Graph convolution network


## Introduction

Traditional traffic signal control systems [1, 2] are often far from providing efficient urban traffic management, precisely in terms of travel time, high vehicle density, waiting time, queue length and energy consumption and $\mathrm{CO}_{2}$ emissions [3]. These systems are unable to keep pace with the development of smart cities and urban mobility requirements. Their negative consequences will only increase over time, e.g. problems such as travel delays, increased road accidents [4, 5]. Intelligent traffic light systems [6] have attracted the interest of many researchers. Their approach in the transport domain is to present traffic light control as an optimization problem in an automated and adaptive way under certain assumptions, some of which deviate from the real world (e.g. driver and pedestrian behavior, weather conditions). We offer traffic light control systems to efficiently detect and manage urban traffic.

Reinforcement learning can be implemented on traffic lights in two ways [7]:
The first is single-agent reinforcement learning (SARL) and the second is multi-agent reinforcement learning (MARL). In SARL, the environment is examined, and actions are affected by a single agent, whereas in MARL, several autonomous, interactive agents perform collaborative actions to explore the environment. The SARL method has certain limitations when it comes to exploring real-life situations. MARL overcomes this challenge by working with several agents simultaneously and learning to solve specific problems.
The use of transformers and GNNs in reinforcement learning (RL), a promising to problems such as learning Instability or communication between agents Transformers and Graph Neural Networks (GNNs) [8] have proven to be highly effective in various domains, including computer vision, travel demand forecasting, autonomous vehicles, and intersection management.
The paper is organized as follows: Sect. "Background" covers the basic ideas of reinforcement learning RL [9, 10], deep learning (DL), Deep Reinforcement Learning (DRL) (This learning method combines both RL and DL techniques) and multi-agent (MARL, MADRL) methods used for traffic light control optimization. Additionally, this section introduces a Dynamic and Intelligent Traffic Light Control System (DITLCS), then a brief summary on transformer models and graph neural network models. Section "Results and discussion" focuses on the strengths, limitations, and challenges of (RL, DRL, MARL, MADRL) methods studied, as well as the traffic simulators used. In addition, we present the differences between some recent learning methods and their other approaches, particularly their advantages and disadvantages. Finally, conclusions and references are presented in Sect. "Conclusions".

## Background

In this section, we first describe the reinforcement learning approach, then we provide Deep Learning and Deep Reinforcement Learning (DRL) which is a class of machine learning algorithms that combines reinforcement learning (RL) with deep learning (DL). In addition, we give a brief overview of multi-agent reinforcement learning MARL and multi-agent deep Q-network (MADQN)) including graph neural network, and Transformers. The histogram in Fig. 1 is inspired in [11], shows the evolution of the number of

![](https://cdn.mathpix.com/cropped/f3fd969b-f67b-4cb5-a834-5cf7b9223a79-02.jpg?height=461&width=1195&top_left_y=2002&top_left_x=436)
Fig. 1 Number of RL and DRL publications (2013-2022)

articles published on this attractive field between 2013 and 2022. It is interesting to note that RL and DRL have attracted more attention in recent years, particularly after 2018.

## Reinforcement learning models

In this subsection, we point out some high-level discussions about the basic definitions and concepts of reinforcement learning, including the agent, environment, action and state, as well as the reward and transition function. Then we introduce the different reinforcement learning algorithms (Q-Learning (QL), SARSA Learning).

## Definitions and concepts of reinforcement learning

In this part, we introduce the major aspects investigated in RL-based traffic signal control literature: Reinforcement learning model can be mathematically modelled as a Markov Decision Process (MDP) [12], is well defined by a five-tuples (S, A, T, R, $\gamma$ ) [13] which has the following meanings:

- State (S): Possible set of state space. $\mathrm{S}=\mathrm{s}_{1}, \mathrm{~s}_{2}, \ldots$, a finite of states. The state is a mathematical description of the environment that is relevant and informative to the decision to be made.
- Action (A): Possible set of action space. $\mathrm{A}=\mathrm{a}_{1}, \mathrm{a}_{2}, \ldots$ a finite set of actions. Action is the decision made by the controller in terms of how to control the environment. The environment is the target of control.
- Transition function (T): which defines the probability of moving between the different environment states. It's predicting how the environment will evolve if we take action at state $\mathrm{s}_{\mathrm{t}}$.
- Reward Function (R): The reward function predicts the immediate rewards which at discrete time step t selects an action at given the state st, and that maximizes the cumulative future discounted reward on return [14]
$$
r_{t}+\gamma \times r_{t+1}+\gamma^{2} \times r_{t+2}+\gamma^{3} \times r_{t+3} \cdots=\sum_{k=0}^{\infty} \gamma^{k} \times r_{t+k}
$$

where k denotes the number of actions. where $\mathrm{r}_{\mathrm{t}}$ is the reward at time t, and $\gamma$, $(0 \leq \gamma \leq 1)$ is called the discount factor, which models the relevance of immediate and future rewards. The more $\gamma$ is closer to 0, the more short-term rewards are favored over longterm rewards. RL [15] is the learning process of an agent to act in order to maximize its rewards. RL focuses on the problem of learning behavioral policy, a correspondence between states or situations and actions that maximizes long-term cumulative reward [16]. In a very basic sense RL is a simple loop containing an agent interacting with an environment (see Fig. 2 inspired in [17]).

- Environment: road traffic conditions.
- Agent: a system or robot that interacts and acts in the environment.

The goal of the RL agent is to find the optimal Policy [18, 19, 20], which outputs an optimal action for each state cumulative. The agent has a repertoire of possible actions and discovers those that produce the highest reward in each situation.

![](https://cdn.mathpix.com/cropped/f3fd969b-f67b-4cb5-a834-5cf7b9223a79-04.jpg?height=414&width=700&top_left_y=303&top_left_x=682)
Fig. 2 Agent-environment interaction

Q-Learning (QL)
Is one of the most famous reinforcements learning approaches.in which the agent "learns" an optimal policy by experiencing the consequences of its actions, The QL method was developed as an out-of-policy TD (time difference) control algorithm [21, 22], given by:

$$
Q_{t+1}^{i}\left(s_{t}^{i}, a_{t}^{i}\right) \leftarrow(1-\alpha) Q_{t}^{i}\left(s_{t}^{i}, a_{t}^{i}\right)+\alpha\left[r_{t+1}^{i}\left(s_{t+1}^{i}\right) \gamma \max _{a \in A} Q_{t}^{i}\left(s_{t+1}^{i}, a\right)\right]
$$

where: $\alpha$ is a learning rate $0<\alpha \leq 1,0<\gamma<1 . \max _{a \in A} \mathrm{Q}_{\mathrm{t}}^{\mathrm{i}}\left(\mathrm{s}_{\mathrm{t}+1}^{\mathrm{i}}, \mathrm{a}\right)$ is estimate of the optimal future value.

This is how RL works:

a) At time t the agent i (controller at an intersection) observes the current state $\mathrm{s}_{\mathrm{t}}^{\mathrm{i}}$ (the queue size of lanes).
b) Take an action $\mathrm{a}_{\mathrm{t}}^{\mathrm{i}}$ and receive positive or negative consequences at the next time instant, $\mathrm{t}+1$ by looking at the Q-table. (The Q value of a state-action pair is defined as the efficiency of the execution of the action $\mathrm{a}_{\mathrm{t}}^{\mathrm{i}}$ in the long-run a $\mathrm{s}_{\mathrm{t}}^{\mathrm{i}}$ state. Q-values are maintained and updated in a Q-table.
c) Gets the reward (the waiting time of vehicles).
d) Updates Q-value using (2) in order to calculate the new expected value for this pair of state and action.

SARSA learning
The general principle of Sarsa is summarized by its name: State, Action, Reward, State, Action [23].

The main difference between SARSA and Q-learning [15] is that SARSA is a policy algorithm.

The agent on policy learns the value based on its actual action derived from the present policy instead of the greedy policy (of another policy) [24,25], the agent, in state st, chooses the action to and moves to state st+1, gets the reward rt+1, and performs this action, in several episodes, until it reaches the final node [26]. The equation shows that, based on the current policy Q(s'a'), we can predict the future Q(s,a)' [24].

$$
Q\left(s_{t+1}, a_{t+1}\right) \leftarrow Q\left(s_{t}, a_{t}\right)+\alpha\left[r_{t+1}+\gamma Q\left(s_{t+1}, a_{t+1}\right)-Q\left(s_{t}, a_{t}\right)\right]
$$

Deep learning
In recent years, deep learning has progressively evolved [27]. Deep learning techniques are one of the best solutions for processing high-dimensional data and extracting discriminative information from the data. Deep learning allows a computational model to be fed with data in the form of images, texts etc.
A computational model composed of multiple processing layers can efficiently extract the discriminative information from high-dimensional data with multiple layers of abstraction [28, 29].

The raw data is fed into a network composed of several layers. The output of each layer, which is a non-linear transformation of the features, is used as input for the following layers of the deep network. The deep learning approach can be considered as a kind of representation learning algorithm; they are able to recognize objects in the image. The use of deep neural networks allows deep learning methods to be very powerful tools for solving real problems [30].

Convolutional Neural Networks (CNNs) are categorized in the class of supervised deep feature learning models [31]. Convolutional networks are constructed of many layers [32]. CNN usually contains three types of layers including convolution, pooling, and fully connected layers [29], the first two layers of the CNNs are:

- The convolutional layer performs a convolution operation to create feature maps. Which captures the 2D nature of images preserving the spatial relationship between the pixels [33].
- The pooling layers: The pooling layers performs local averaging that reduces the dimensionality of the procedure feature maps. The output of the final subsampling layer is sent to a fully connected layer for classification or recognition tasks. However, in order to CNNs to be applicable in real applications and achieve reasonable performance this kind of deep network must be provided with a large amount of data (for more information see Fig. 3 inspired in [31-34]).

![](https://cdn.mathpix.com/cropped/f3fd969b-f67b-4cb5-a834-5cf7b9223a79-05.jpg?height=406&width=1204&top_left_y=2056&top_left_x=431)
Fig. 3 CNN architecture

## Deep reinforcement learning (DRL)

This section presents DRL aims to create intelligent agents that can learn to efficiently solve complex problems in a real-world environment. We start with the most famous DRL algorithms include deep.

Q-learning, DQN (Deep QNet), Double Deep Q Network (DDQN), Deep Deterministic Policy Gradient (DDPG) and Deep SARSA (DSARSA). Then we conclude with an intelligent traffic signal control system Dynamic and Intelligent Traffic Light Control System (DITLCS).

Deep Reinforcement Learning DRL combines the two frameworks RL with Deep Learning in order to adapt to different traffic conditions, such as rush hours, different times of the day, etc. These new algorithms have recently achieved human-like performance [33]. It can be understood as consisting of three essential elements: a function approximator, a learning algorithm and a training data generation mechanism [35].
Therefore, DRL can integrates a variety of tasks requiring both rich perception of DL and the decision making of RL [36]. This field seeks to combine the advances in deep neural networks with reinforcement learning algorithms to create agents capable of acting intelligently in complex environments.
The most famous RL algorithms include Q-learning (Deep QNet) SARSA (StateAction-Reward-State-Action), and DDPG (Deep Deterministic Policy Gradients) [37].

The Deep Q-Learning method introduced by Mnih et al. (2015) which employs a single deep network to estimate the value function of each discrete action [13] defined by:

$$
Q(s, a) \leftarrow Q(s, a)+\alpha\left(r+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime}\right)-Q(s, a)\right)
$$

## Deep Q-network (DQN)

Is a combined Q-learning with a deep convolutional ANN and a reinforcement learning approach, a multi-layer and deep ANN specialized in spatial data treatment, and has garnered substantial attention, primarily because of the effectiveness of the deep Q-network [38, 39]. For a given neural network state s, the output is a vector of action values Q $(\mathrm{s}, \mathrm{a} ; \theta)$ [20], where $\theta$ are the parameters of the network [40,41].

$$
Q\left(s_{t}, a_{t} ; \theta_{t}\right) \leftarrow Q\left(s_{t}, a_{t} ; \theta_{t}\right)+\alpha\left(r_{t+1}+\gamma \max _{a} Q\left(s_{t+1}, a_{t} ; \theta_{\bar{t}}\right)-Q\left(s_{t}, a_{t} ; \theta_{t}\right)^{2}\right)
$$

One network in the DQN predicts actions mixed with evaluations based on action probability, the limitation of DQN is that actions are biased by predictions built on a single neural network. [42], the value-based DQN used in [43] updates multiple Q-values simultaneously.

## Double deep Q network (DDQN)

The DDQN approach is a modification of the DQN technique, which utilizes two ANNs. The DDQN algorithm was introduced to alleviate the problem of overestimation when calculating the Q-value with a single target network [44].

Deep deterministic policy gradient (DDPG)
Deep deterministic policy gradient (DDPG) is one of the most widely used DRL algorithms [], which merges the strengths of value-based and policy-based RL, following a critical actor approach [45].

Deep SARSA (DSARSA)
In the learning structure, the approximation of the value function is done with the convolutional neural network (CNN), which uses the Q-network to obtain the Q-value as the DQN. The function is represented by a CNN with weights $\theta$ and an output that represents the Q values for each action [46].

$$
Q\left(s_{t}, a_{t} ; \theta_{t}\right) \leftarrow Q\left(s_{t}, a_{t} ; \theta_{t}\right)+\alpha\left(r_{t+1}+\gamma \max _{a} Q\left(s_{t+1}, a_{t+1} ; \theta_{t-1}\right)-\mathrm{Q}\left(s_{t}, a_{t} ; \theta_{t}\right)^{2}\right)
$$

Dynamic and intelligent traffic light control system (DITLCS)
Kumar et al. [40] propose an intelligent traffic signal control system Dynamic and Intelligent Traffic Light Control System (DITLCS), which instead of using a fixed duration to determine when to switch from one signal color to another (red, yellow, green), the system receives data such as traffic load and traffic load and vehicle heterogeneity, to determine how to traffic considering emergency situations.
The proposed DITLCS is based on fuzzy inference and deep reinforcement learning, accepts real-time traffic information as input and makes dynamic adjustments to traffic signal duration [47].
The main aspects of DITLCS are [47]:

- The time duration of each phase of a traffic signal is evaluated based on the extracted traffic data input.
- An algorithm is proposed that uses a fuzzy inference system to select one of the following three modes: 1) (FM), 2) (PM), 3) (EM).
- An agent that mimics the behavior of an experienced human agent is trained using deep reinforcement learning to predict the phase of traffic lights.

Multi-agent reinforcement learning (MARL)
MARL is a class of methods that apply reinforcement-learning algorithms to solve control tasks in multi-intelligent systems. Using the MARL algorithm, an intelligent agent achieves complex intelligence through collaboration with other agents [48-50], effectively improving the robustness, reliability and flexibility of the overall system. The agent i updates its $\boldsymbol{Q}_{\boldsymbol{t}+1}^{\boldsymbol{i}}\left(\boldsymbol{s}_{\boldsymbol{t}}^{\boldsymbol{i}}, \boldsymbol{a}_{\boldsymbol{t}}^{\boldsymbol{i}}\right)$ value of the action $\mathrm{a}_{\mathrm{t}}$ performed in state $\mathrm{s}_{\mathrm{t}}$ for the state-action pair $\left(\mathrm{s}_{\mathrm{t}}, \mathrm{a}_{\mathrm{t}}\right)$ as shown in the following Eq. (7):

$$
Q_{(t+1)}^{i}\left(s_{t}^{i}, a_{t}^{i}\right) \leftarrow(1-\alpha) Q_{t}^{i}\left(s_{t}^{i}, a_{t}^{i}\right)+\alpha\left[r_{t+1}^{i}\left(s_{t+1}^{i}\right)+\gamma \sum_{j}\left(\eta_{i j} \max _{\alpha \in A} Q_{t}^{j}\left(s_{t+1}^{j}, a_{t}^{j}\right)\right)\right]
$$

where $\sum_{\boldsymbol{j}}\left(\eta_{\boldsymbol{i} \boldsymbol{j}}\right)=1, \eta_{\boldsymbol{i} \boldsymbol{j}}$ represents the importance of neighboring agent j at agent i , MARL can accelerate task learning by using communication, teaching and imitation [51, 52] between multiple agents. In addition, parallelization technology [53] can also accelerate the agent's efficiency in exploring the environment.

MARL studies are generally categorized into three main types [54] independent, centralized, and decentralized algorithms. In independent algorithms, agents learn independently within their local environments. Centralized algorithms utilize a central control unit to coordinate the agents at the intersection, while decentralized algorithms employ various communication protocols to allow agents to be aware of information from other surrounding agents.

## Multi-agent deep reinforcement learning (MADRL)

MADRL is a subset of MARL in which deep learning techniques are employed to approximate value functions, policies, or both. It relies on neural networks to manage the high-dimensional state and action spaces often encountered in complex environments. The MADQN [55, 56] approach consists of several DQN agents that share knowledge (i.e. Q values) by interacting with the operational environment and with each other.

## Transformer model and graph neural networks (GNNs) <br> Transformer model

The Transformer model was initially introduced for the machine translation task as an alternative to recurrent neural networks (RNNs) [57]. Transformers have since become widely used in various applications, including natural language processing [58, 59] and computer vision [60,61]. Transformers have a structure of encoders and decoders. The transformer [62], as an aggregation function for combining information from elements, has shown promising success across various fields. Transformers have also recently been utilized in autonomous driving, particularly for predicting trajectories [63]. Transformer on Transformer as Meta Multi-Agent Reinforcement Learner also called X-Light there is an innovative framework or model for cross-city meta multi-agent traffic signal control which addresses both multi-intersection coordination and cross-city transferability/ generalizability. That has two types of transformers with multi-scenario containing. The Lower Transformer aggregates the states, actions, and rewards from the target intersection and its neighboring intersections within a city such as the Graph Neural Network (GNN)-based methods [64, 65], while the Upper Transformer learns general decisionmaking trajectories across different cities.

## Graph neural networks

Graphical neural networks (GNNs) are a class of deep learning models designed to analyze and learn from data structured in the form of graphs [66,67].

A graph is made up of nodes and edges, where a node generally represents an entity, and an edge represents some kind of relationship between the two connected nodes. Network (GNN) [68] is used to encode the structure and information of a graph, which generally contains an aggregation function and an update function. The aggregation
function is used on each node or edge to gather information from its neighbors. The update function then generates new representations for each node or edge based on the collected information and their previous representations.

GNNs exhibit state-of-the-art performance in various applications [69]. GNNs are ideally suited for traffic forecasting problems. Due to their ability to analyze graph-structured data effectively, they have also become widely popular in intelligent transportation systems. GNNs are typically used for learning or predicting over the edges of the graph or over the entire graph structure [70].

## Results and discussions

This section presents an inquiring review of several recent and pertinent researches, providing new perspectives on learning techniques for urban traffic management. As displayed by Tables 1, 2 and 3, for each of them we give the characteristics/strengths and the limitations/challenges of these works.

## RL limitations

Wei et al. [71] exhibited that RL-based traffic signal control problem is to find ways to adapt risk management (collisions, malfunction of traffic signals, crossing pedestrians) to make RL agents acceptably safe in physical environments.
For Zheng et al. [72] RL methods typically take a long time to converge, and the learned models may fail to adapt with new scenarios for example, the model trained well for morning traffic may not work for the afternoon because the traffic flow could be reversed.

Shabestary, and Abdulhai [73] designed that RL algorithms are prone to instability and divergence when combined with nonlinear function (Q function) approximation techniques. According to Li et al. a Q-table is used to store each state However, maintaining a Q-table is quite [74]. The principal reasons for instability are the correlation in the sequence of data from the interaction between the agent and the environment, and the correlation between the action value function and the target value. In RL, the learning graph has an increasing performance at the beginning as any other RL agent, but after a certain point, its performance decreases, which shows a problem with the learning process [73].
Muresan, and Fu Suggested [75], for reinforcement models, learning speed can be an issue because it is often not possible to train a model on all situations. Vidali et al. proposed [76], that in the "high traffic" scenario, the cumulative negative reward per episode (i.e., the magnitude of the negative results of the actions,) improves but with significant instability.

## RL strengths

Shabestary, and Abdulhai [73] have reported that RL methods can find the optimal strategy using only sensory inputs, known as the state, and a scalar feedback signal evaluating their action performance, known as the reward. RL can learn directly from the feedback. According to Li et al. [74] in shown in Table 4, we can see that under a

Table 1 The used simulators, strengths and limitations of various approach RL and DRL
| Features Reference | Simulator | Method | Strength | Limitations |
| :--- | :--- | :--- | :--- | :--- |
| Recent Advances in Reinforcement Learning for Traffic Signal Control: A Survey of Models and Evaluation (2021) [13] | Matlab Aimsun CityFlow SUMO Paramics | RL DRL | -The DRL recent advances helps to approximate the Q (s, a) function in order to reduce requirements on memory or storage capacity, as well as reduced learning time | RL problem is to find ways to adapt signal control to risk management (collisions, mal function of traffic signals, crossing pedestrians) |
| Adaptive Traffic Signal Control Model on Intersections Based on Deep Reinforcement Learning (2017) [74] | SUMO | RL ( Q-learning) DRL(DQN) | - DQN model is more efficient than the Q-learning method under all conditions Q-learning model exhibit an improvement under a simple environment (single intersection) | In Q-learning, a Q-table is used to store each state However, maintaining a Q-table is quite |
| Learning Phase Competition for Traffic Signal Control (2019) [72] | CityFlow | DRL RL | DRL Use deep neural networks to approximate the state-action value Q (s, a) | RL methods typically take a long time to converge and may fail to adapt with new scenarios |
| Deep Learning vs. Discrete Reinforcement Learning for Adaptive Traffic Signal Control (2018) [73] | Paramics | DRL(DQN) RL | - DRL goals: eliminate manual process such as determining queue lengths achieve better performance and faster training time compared to RL approaches.-DQN: the graph of cumulative rewards increasing and gradually converging to its maximum value | - RL the graph of reward increases at the beginning and then decreases rapidly |
| Adaptive Traffic Signal Control with Deep Reinforcement Learning-An Exploratory Investigation (2019) [75] | VISSIM | DRL RL | A study by Li et al. based on a deep learning approach found that the intersection delays were reduced of about 14\% | For reinforcement models, learning speed can be an issue as it is often impossible to train a model for all situations |
| A Deep Reinforcement Learning Approach to Adaptive Traffic Lights Management (2019) [76] | SUMO | RL DRL(DQN) | The DQN model is a promising approach for multiagent deep learning | RL: In the low traffic scenario, the cumulative negative reward per episode, improves as the number of episodes increase |
| Deep Learning vs. Discrete Reinforcement Learning for Adaptive Traffic Signal Control(2018) [73] | Paramics | - RL | - RL methods can find the optimal strategy using only sensory inputs (state).- the learning processus in RL has an increasing performance at the beginning | - The learning processus performance in RL decreases at the end - RL algorithms are subject to instability and divergence |
| Intelligent traffic light control. (2004) [77] | GLD | RL | - RL algorithms outperform fixed controllers in reducing waiting time by more than 25\% | - In controlling traffic, the co-learning is efficient that reinforcement Learning |
| A Brief Survey of Deep Reinforcement Learning (2017) [79] | TORCS(The Open Racing Car Simulator) | DRL | - DRL, develops an algorithm that can learn to play a range of Atari 2600 video games at a superhuman level, |  |


Table 1 (continued)
| Features Reference | Simulator | Method | Strength | Limitations |
| :--- | :--- | :--- | :--- | :--- |
| Impact of Deep RL-based Traffic Signal Control on Air Quality (2021) [80] | SUMO | DRL | -DRL has shown good results for adaptive adjustment of traffic signal timings- The DRL can achieve the minimal fuel consumption and CO2 emission rate | -The performance of DRL-based TSC (Traffic Signal Control) is slightly lower than that of rule-based adaptive TSC (maximum pressure control) |
| Coordinated Deep Reinforcement Learners for Traffic Light Control (2016) [78] | SUMO |  | - DQN reward function and standard error suffers from oscillations as function as time steps - Because of its instability, DQN approach is sometimes less efficient, especially in the case of four agents | - DQN in a coordination algorithm is a promising approach to multi-agent deep reinforcement learning |
| Applications of multi-agent deep reinforcement learning: Models and algorithms (2021) [92] |  | RL | No prior knowledge of the dynamic perating environment required.No transition probability required | Suffering from the scourge of dimensionality |


Table 2 The used simulators, strengths and limitation of various approach DDQN and DDPG
| Features Reference | Simulator | Method | Strength | Limitations |
| :--- | :--- | :--- | :--- | :--- |
| Comparison of q-learning based traffic light control methods and objective functions. (2020) [81] | SUMO | DDQN | The DDQN model represents a significant improvement over the DQN in terms of overall waiting time, the number of halted vehicles, and $\mathrm{CO}_{2}$ emissions | Required the highest number of steps to achieve a stable reward level |
| RL/DRL meets vehicular task offloading using edge and vehicular cloudlet: A survey. IEEE Internet of Things (2022) [44] |  | DDQN | The convergence process is stable and rapid | Deterministic strategies do not satisfy all cases |
| Deep deterministic policy gradient for urban traffic light Control (2020) [37] | SUMO | DDPG | In a complex network, DDPG can still consistently enhance the rewards obtained | In a real-life scenario, the DDPG approach is unable to control traffic properly, |


simple environment like a single intersection, the Q-learning model exhibit improvement although the DQN method performs fine.

Shabestary, and Abdulhai [73] proposed comparisons of the RL and DRL (DQN) methods are shown in the following Table 5. The table shows that the DQN results are worse than the RL results.

The Muresan et al. [75], suggested-that the research such as the study by Balaji et al. showed that delays at intersections of RL were reduced by 15 \% compared to conventional systems. And in other research conducted by Wiering, et al. [77], on an infrastructure similar to a city have shown that RL algorithms again outperform fixed controllers by reducing waiting time by over 25\%. In addition about the reward ViDALI et al. [39]. Concluded in the low traffic scenario, the cumulative negative reward per episode improves as the number of episodes increases [76].

## DRL limitations

From Van der Pol, and Oliehoek [78], and for the traffic light control problem, DQN meets good policies, but suffers from oscillations in the training process [78] especially when evolving the average reward, standard error and average travel time as a function of step times. Furthermore because of its instability, the DQN approach is sometimes less efficient, especially in the case of four agents.

## DRL strengths

From Arulkumaran et al. [79] amongst success stories of DRL, was the development of an algorithm that could learn to play a range of Atari 2600 video games at a superhuman level, directly from image pixels. In article [72] Zheng et al. have mentioned that DQN use deep neural networks to approximate the state-action value Q(s, a) and choose the action with the best value. According to Li et al. [74], DQN, which combines the benefits of Q-learning and convolutional neural networks (CNNs), can overcome the problem of maintaining a Q-table when the environment becomes very complex. The neural network can analyze and return the Q-value of each action, so that there is no need to record the Q-value in a table.

Table 3 The used simulators, Advantages and Disadvantages of various approach's MARL, MADQN, MADDPG, Transformer and GNN
| Features Reference | Simulator | Method | Advantages | Disadvantages |
| :--- | :--- | :--- | :--- | :--- |
| -Applications of multi-agent deep reinforcement learning: Models and algorithms. Applied (2021) [92] - IALight: ImportanceAware Multi-Agent Reinforcement Learning for Arterial Traffic Cooperative Control (2025) [94]. | SUMO | MARL | -Agents interchange knowledge to resolve Complex problems Ensuring global optimization in the multi-agent environment - MARL has been recognised as an efficient solution control arterial scenarios. | -A higher level of complexity than RL - Treats all intersections equally, neglecting their varying importance, such as traffic volume |
| Applications of multi-agent deep reinforcement learning: Models and algorithms. Applied (2021) [92] |  | MADQN | Effective representation of states, actions and knowledge. Provide a stable Q value for training to ensure convergence | A higher level of complexity than RL and MARL |
| -RL/DRL meets vehicular task offloading using edge and vehicular cloudlet, (2022) [44] - Multi-agent deep reinforcement learning for urban traffic light control in vehicular networks(2020) [93] | SUMO | MADDPG | - Convergence and stability are easy - The algorithm is more suitable for medium-scale traffic networks at multiple intersections. | Deterministic strategies can't explore the action space |
| Intelligent traffic light control using distributed multi-agent Q-learning. (2017). [86] | SUMO | MARL | MARL can significantly reduce vehicle and pedestrian queue lengths | The MARL system is less efficient when there are more pedestrians |
| Multi-agent reinforcement learning for traffic signal control: A cooperative approach. Sustainability, (2023) [76] | SUMO | MADQN | Can significantly minimize pollutant emissions and travel time urban traffic | Requires the establishment of infrastructure and thus entails a higher initial investment cost |
| X-Light: Cross-City Traffic Signal Control Using Transformer on Transformer as Meta Multi-Agent Reinforcement Learner. (2024) [89] | SUMO | X-Light | enhances the agent's ability to transfer knowledge and facilitates simultaneous collaboration across multiple interintersections Handle the minimum and maximum green light durations and pedestrian crossings | Methodology is not yet applicable to my knowledge in the real urban world |
| -Trajectory prediction for autonomous driving using spatialtemporal graph attention transformer (2022) [91] - Feudal multi-agent reinforcement learning with adaptive network partition for traffic signal control (2022) [95]. | CityFlow | GNN | - can effectively model spatial temporal interactions from their surroundings and predict the future trajectories of traffic agents - Can achieve better performance, in terms of average travel time and queue length | These methods overlook the influence of surrounding road infrastructure, such as road geometry and traffic signals |
| Vision transformer for learning driving policies in complex multi-agent environments. (2021) [90] |  | Vision Transformers (ViTs) | The quality of the policy is better, learning converges faster and the policy learned is safer, with a lower percentage of accidents | Real-world constraints, such as traffic rules, pose a challenge for the model |
| -A review of graph neural networks: concepts, architectures, techniques, challenges, datasets, applications, and future directions (2024) [66] - A reinforcement learning-based distributed control scheme for cooperative intersection traffic control (2023) [96] | SUMO | GNNs | -Simplicity and Interpretability: GNNs are often easier to understand and interpret. - RL controller is more flexible for changes in cycle time | - Difficulty Capturing Local Structures: They sometimes struggle to effectively model detailed local patterns. - The tests were performed wmaintaining a constant input. Tcould be a limitation implementation in a environment. |


Table 4 Analysis of performance in single intersection
| Traffic conditions | Method | Reward | Average travel time (s) | Average speed (m/s)) |
| :--- | :--- | :--- | :--- | :--- |
| (a) | DQN | 1.93 | 222.51 | 2.29 |
| (a) | Q-Learning | 1.90 | 228.42 | 2.26 |
| (b) | DQN | 5.02 | 89.31 | 4.83 |
| (b) | Q-Learning | 4.68 | 97.55 | 4.52 |
| (c) | DQN | 3.96 | 113.57 | 3.51 |
| (c) | Q-Learning | 3.54 | 118.98 | 3.37 |


(a) Evenly distributed steady traffic
(b) Simply direction changing traffic
(c) Unevenly distributed steady traffic

Table 5 Numerical results of different methods
|  | RL | DQN |
| :--- | :--- | :--- |
| Intersection travel time [s] | 67.10 | 113.41 |
| Network travel time [s] | 143.90 | 202.84 |
| In queue time [s] | 39.07 | 83.99 |
| In no. of stops | 2.04 | 2.28 |
| Average queue length [veh.] | 7.00 | 13.76 |


Table 6 Analysis of performance in multi-intersection
| Traffic conditions | Method | Reward | Average travel time (s) | Average speed (m/s) |
| :--- | :--- | :--- | :--- | :--- |
| (a) | DQN | 2.54 | 438.26 | 2.49 |
| (a) | Q-learning | 1.49 | 752.17 | 1.28 |
| (b) | DQN | 2.74 | 418.11 | 2.57 |
| (b) | Q-learning | 1.68 | 701.82 | 1.38 |
| (c) | DQN | 2.78 | 391.01 | 2.64 |
| (c) | Q-learning | 1.71 | 681.12 | 1.44 |


Table 6 shows the performances differ in the multi-intersection case. DQN model is more efficient than the Q-learning method under all conditions, but the Q-learning model does not show a considerable improvement in this case. -e failure of Q-learning is evident.

According to Shabestary and Abdulhai [73], Deep convolutional networks DQN are known for their ability to handle large-sized, high-dimensional inputs like images. In fact, the use of deep learning achieves two goals: eliminating the need to manually design a feature extraction process, such as determining queue lengths for example, and achieving better performance and faster learning time compared to conventional discrete reinforcement learning approaches.

For the DQN, the graph of cumulative rewards increases and gradually converges to its maximum value, Contrary to the RL the graph of reward increases at the beginning and
then decreases rapidly. Moreover, the graph of cumulative rewards increases and gradually converges to its maximum value, Contrary to the RL the graph of rewards increases at the beginning then decreases rapidly. Muresan and Pan [75] have mentioned that a study by Li et al. based on a deep learning-approach found that the intersection delays were reduced by about 14\%. Vidali et al. [10] has proposed that the DQN model is a promising approach for multi-agent deep learning. And finally at the level of pollution according to Haydari et al. [80]. DRL can achieve the lowest possible fuel consumption and $\mathrm{CO}_{2}$ emission rate, as well as the total waiting time.

## DDQN and DDPG strength / limitations

DDQN-method is a modification of the DQN-method, which uses two ANNs, and Deep Deterministic Policy Dradient DDPG combines the trick for DQN with the deterministic policy gradient.

The application of Deep Deterministic Policy Gradient (DDPG) [1] to progressively more complex scenarios such as intersections of two 2-lane roads, grids of 3 vertical and 2 horizontal roads, and networks with 6 intersections, including an area in Barcelona with 43 junctions demonstrates that DDPG can consistently enhance the rewards achieved. However, in real-world situations, our DDPG approach struggles to manage traffic more effectively. For instance, the presence of noise in the data from real traffic detectors impacts performance. Table 2 lists the relevant Strength and limitations of DDQN and DDPG.

## Advantages and disadvantages of MARL, MADQN and MADDPG

This paragraph compares the performance measures obtained by MARL, MADQN and MADDPG (Multi-Agent Deep Deterministic Policy Gradient).

The application of (MADQN) to traffic light controllers at several intersections shows that the MADQN outperforms MARL in terms of minimizing cumulative vehicle. In addition, the delay, accumulated delayed reward obtained by MADQN is superior in traffic congestion and traffic networks [56]. Of all these deep RL algorithms, MADDPG offers the most stable control policy, the shortest average queue length and the smallest average delay [82].

Using SUMO and MATLAB, MADQN surpassed other RL and MARL techniques, by decreasing queue length by up to 75\% and waiting time by up to 70\% [83].

The study, which used real-world road networks and was conducted in SUMO, demonstrates that the Multi-Agent DDQN algorithm reduces waiting time by approximately 40 to 60\% and increases sped by about 10 to 18\% across various demand levels, compared to pre-timed signal setting strategies [84]

In [85], the results from the Sumo software in the road network which contains six intersections and each road segment is 500 m long and 3.5 m wide indicate that the MADQN approach can significantly decrease fuel consumption, $\mathrm{CO}_{2}$ emissions (11\%), and other pollutants like NOx (12\%), and CO(16\%), while also reducing travel times (19\%) compared to conventional control methods.
Compared with fixed-time, sensor-based dynamic control solutions, the MARL solution's Q-learning Can significantly reduce vehicle and pedestrian queue lengths. MARL
is less effective when there are more pedestrians, since it only takes into account car traffic [86].

In multiagent traffic control, Prashanth et al. [87] used control to form a global agent of a road network.

The disadvantage of this approach is that the size of the state and action space grows exponentially as the number of actors increases. In MARL's independent structure, each agent receives local information and controls only the traffic lights at that intersection. This assumption simplifies the problem and reduces computation time, but also reduces model performance.

## Advantages and disadvantages of transformer

Recent advances include the introduction of transformer models and graphical neural network models, which help agents to better understand the network's structural relationships. Some of the best-known models are X-Light and X-Light GNN (which replaces the Lower Transformer with GNN [88]. Meta Reinforcement Learning-based TSC (Traffic signal control) methods are gaining attention in TSC Since, they can greatly reduce adaptation costs and have promising performance in new scenarios. This approach bolsters the model's robust generalization and transferability. Notably, when directly transferring to unseen scenarios, surpasses all baseline methods with $+7.91 \%$ on average, and even + 16.3\% in some cases, yielding the best results. X-Light consider existing constraints on stages and cycle lengths, and deal with min-max green durations and pedestrian crossings [89]. Transformer enhances policy learning in several ways: it improves the quality of the policy, accelerates the learning process, and results in a safer policy with a reduced crash rate [90].

## GNNs advantages and disadvantages

Future trajectories are a challenge for autonomous vehicles, as the movement of traffic agents (vehicles, bicycles, pedestrians) is constantly affected by the spatio-temporal interactions of the agents and the road infrastructure. This is why numerous GNN-based methods for modeling these interactions using a graph and predicting future trajectories have been developed [91].
These methods do not take into account the impact of surrounding road infrastructure (e.g. Additionally, these methods do not take into account the influence of surrounding road infrastructure, such as road geometry [91].
There have been a few review studies focusing on various interesting areas, including autonomous vehicle operations, transportation safety analysis, intersection management, and urban planning [70]. To provide an overview of the latest achievements and challenges traffic light field, Table 3 presents the latest research papers on the advantages and disadvantages of the approaches listed below.

## Conclusion

Traffic control is a significant problem in the present-day. In this work we provide an overview of recent advances in reinforcement learning methods for traffic signal control, first we introduced in more detail the various multiple reinforcement learning (RL) and deep reinforcement learning algorithms (DRL) namely Q-Learning (QL), Deep

Q-Network (DQN) and Deep Sarsa (DSARSA), Dynamic and Intelligent Traffic Light Control System DITLCS. Secondly, we provide an overview of more recent advances in single and multi-agent reinforcement learning methods for traffic signal control, such as DDQN, DDPG, MARL, MADQN and MADDPG. At the end of this section, we present a summary of transformer models and graph neural network models.

In the current paper, we study exhaustively and deeply several state-of-the-art research published generally between 2015 and 2025 that have been proposed to understand the basic concepts of the algorithms used in urban traffic. Giving their key specifics, strengths, shortcomings, and challenges. The analysis open the way for new avenues of research for forthcoming researchers. In future work, we would like to test our simulators on more realistic traffic situations.

Abbreviations
| TSC | Traffic signal control |
| :--- | :--- |
| RL | Reinforcement learning |
| DL | Deep learning |
| DRL | Deep reinforcement learning |
| QL | Q-Learning |
| DITLCS | Dynamic and Intelligent Traffic Light Control System |
| MARL | Multi-agent reinforcement learning |
| MADRL | Multi-agent deep reinforcement learning |
| SARL | Single-agent reinforcement learning |
| DQN | Deep Q-network |
| DDQN | Double deep Q-network |
| DDPG | Deep deterministic policy gradient |
| MADQN | Multi agent deep Q-network |
| MADDPG | Multi-agent deep deterministic policy gradient |
| GNNs | Graphical neural networks |
| SARSA | State Action Reward State Action |
| DSARSA | Deep SARSA |
| CNN | Convolutional neural network |
| ANN | Recurrent neural networks |
| MDP | Markov decision process |
| ViTs | Vision transformers |


Acknowledgements
Not applicable.
Author contributions
A.S prepared all of the article.

Funding
We would like to affirm that there are no known conflicts of interest related to this publication, and no financial support has been received for this work that might have affected its results.

Availability of data and materials
All data survey material is included in the manuscript. I would also like to share the content and purpose of our manuscript with Editor-in-Chief.

Declarations
Ethics approval and consent to participate
All authors gave consent for publication.
Consent for publication
Not applicable.
Competing interests
The authors declare no competing interests.
Received: 1 August 2023 Accepted: 11 February 2025
Published online: 07 April 2025

References

1. Casas N. Deep deterministic policy gradient for urban traffic light control. arXiv preprint arXiv:1703.09035. 2017.
2. Gao J, Shen Y, Liu J, Ito M, Shiratori N. Adaptive traffic signal control: deep reinforcement learning algorithm with experience replay and target network. arXiv preprint arXiv:1705.02755. 2017.
3. Schrank D, Eisele B, Lomax T, Bak J. 2015 urban mobility scorecard. 2015.
4. Liang X, Du X, Wang G, Han Z. A deep reinforcement learning network for traffic light cycle control. IEEE Trans Veh Technol. 2019;68(2):1243-53.
5. Abadi A, Rajabioun T, loannou PA. Traffic flow prediction for road transportation networks with limited traffic data. IEEE Trans Intell Transport Syst. 2014;16(2):653-62.
6. Bakker B, Whiteson S, Kester L, Groen FC. Traffic light control by multiagent reinforcement learning systems. In: Babuška R, Groen FC, editors. Interactive collaborative information systems. Berlin, Heidelberg: Springer Berlin Heidelberg; 2010. p. 475-510. https://doi.org/10.1007/978-3-642-11688-9_18.
7. Mushtaq A, Haq IU, Sarwar MA, Khan A, Khalil W, Mughal MA. Multi-agent reinforcement learning for traffic flow management of autonomous vehicles. Sensors. 2023;23(5):2373.
8. Shahsavari B, Abbeel P. Short-term traffic forecasting: modeling and learning spatio-temporal relations in transportation networks using graph neural networks. University of California at Berkeley, Technical Report No. UCB/ EECS(2015). 2015-243.
9. Haydari A, Yılmaz Y. Deep reinforcement learning for intelligent transportation systems: a survey. IEEE Trans Intell Transp Syst. 2020;23(1):11-32.
10. Lillicrap TP. Continuous control with deep reinforcement learning. arXiv reprint. arXiv:1509.02971. 2015. https://doi. org/10.48550/arXiv.1509.02971.
11. Li C, Zheng P, Yin Y, Wang B, Wang L. Deep reinforcement learning in smart manufacturing: a review and prospects. CIRP J Manuf Sci Technol. 2023;40:75-101.
12. Wang Z, Hong T. Reinforcement learning for building controls: the opportunities and challenges. Appl Energy. 2020;269: 115036.
13. Wei H, Zheng G, Gayah V, Li Z. Recent advances in reinforcement learning for traffic signal control: a survey of models and evaluation. ACM SIGKDD Explor Newsl. 2021;22(2):12-8.
14. Steingrover M, Schouten R, Peelen S, Nijhuis E, Bakker B. Reinforcement learning of traffic light controllers adapting to traffic congestion. In BNAIC; 2005. pp. 216-223.
15. Arabnejad H, Pahl C, Jamshidi P, Estrada G. A comparison of reinforcement learning techniques for fuzzy cloud autoscaling. In 2017 17th IEEE/ACM international symposium on cluster, cloud and grid computing (CCGRID). IEEE; 2017, pp. 64-73.
16. Botvinick M, Ritter S, Wang JX, Kurth-Nelson Z, Blundell C, Hassabis D. Reinforcement learning, fast and slow. Trends Cogn Sci. 2019;23(5):408-22.
17. Louw C, Labuschagne L, Woodley T. A comparison of reinforcement learning agents applied to traffic signal optimisation. SUMO Conf Proc. 2022;3:15-43.
18. Henderson P, Islam R, Bachman P, Pineau J, Precup D, Meger D. Deep reinforcement learning that matters. Proc AAAI Conf Artif Intell. 2018. https://doi.org/10.1609/aaai.v32i1.11694.
19. Dulac-Arnold G, Levine N, Mankowitz DJ, Li J, Paduraru C, Gowal S, Hester T. Challenges of real-world reinforcement learning: definitions, benchmarks and analysis. Mach Learn. 2021;110(9):2419-68.
20. Rehman A, Saba T, Haseeb K, Alam T, Lloret J. Sustainability model for the internet of health things (IoHT) using reinforcement learning with mobile edge secured services. Sustainability. 2022;14(19):12185.
21. Parak R, Matousek R. Comparison of multiple reinforcement learning and deep reinforcement learning methods for the task aimed at achieving the goal. MENDEL J. 2021;27(1):1-8.
22. Borges DF, Leite JPR, Moreira EM, Carpinteiro OA. Traffic light control using hierarchical reinforcement learning and options framework. IEEE Access. 2021;9:99155-65.
23. Tokarchuk L, Bigham J, Cuthbert L. Fuzzy sarsa: an approach to fuzzifying sarsa learning. In Proceedings of the International Conference on Computational Intelligence for Modeling, Control and Automation. 2004.
24. Arvind CS, Senthilnath J. Autonomous RL: autonomous vehicle obstacle avoidance in a dynamic environment using MLP-SARSA reinforcement learning. In 2019 IEEE 5th International Conference on Mechatronics System and Robots (ICMSR). IEEE; 2019, pp. 120-124.
25. Alfakih T, Hassan MM, Gumaei A, Savaglio C, Fortino G. Task offloading and resource allocation for mobile edge computing by deep reinforcement learning based on SARSA. IEEE Access. 2020;8:54074-84.
26. Asghari A, Sohrabi MK, Yaghmaee F. Task scheduling, resource provisioning, and load balancing on scientific workflows using parallel SARSA reinforcement learning agents and genetic algorithm. J Supercomput. 2021;77(3):2800-28.
27. Wang H, Zhu J, Gu B. Model-based deep reinforcement learning with traffic inference for traffic signal control. Appl Sci. 2023;13(6):4010.
28. McBee MP, Awan OA, Colucci AT, Ghobadi CW, Kadom N, Kansagra AP, et al. Deep learning in radiology. Acad Radiol. 2018;25(11):1472-80.
29. Garg D, Chli M, Vogiatzis G. Deep reinforcement learning for autonomous traffic light control. In 2018 3rd IEEE international conference on intelligent transportation engineering (ICITE). IEEE; 2018, pp. 214-218.
30. Li Y. Deep reinforcement learning: an overview. arXiv preprint arXiv. 2017;1701.07274.
31. Alzubaidi L, Zhang J, Humaidi AJ, Al-Dujaili A, Duan Y, Al-Shamma O, Farhan L. Review of deep learning: concepts, CNN architectures, challenges, applications, future directions. J Big Data. 2021;8:1-74.
32. Özgür S, Orman M. Application of deep learning technique in next generation sequence experiments. J Big Data. 2023;10(1):160.
33. Schutera M, Goby N, Smolarek S, Reischl M. Distributed traffic light control at uncoupled intersections with realworld topology by deep reinforcement learning. arXiv preprint arXiv:. 2018. 1811.11233.
34. Sayed SA, Abdel-Hamid Y, Hefny HA. Artificial intelligence-based traffic flow prediction: a comprehensive review. J Electric Syst Inf Technol. 2023;10(1):13.

35. Kanis S, Samson L, Bloembergen D, Bakker T. Back to basics: deep reinforcement learning in traffic signal control. arXiv preprint arXiv. (2021),2109.07180.
36. Zhang D, Han X, Deng C. Review on the research and practice of deep learning and reinforcement learning in smart grids. CSEE J Power Energy Syst. 2018;4(3):362-70.
37. Tiong T, Saad I, Teo KTK, Bin Lago H. Deep reinforcement learning with robust deep deterministic policy gradient. In 2020 2nd International Conference on Electrical, Control and Instrumentation Engineering (ICECIE). IEEE; 2020, pp. 1-5.
38. Lee J, Chung J, Sohn K. Reinforcement learning for joint control of traffic signals in a transportation network. IEEE Trans Veh Technol. 2019;69(2):1375-87.
39. Xu M, Wu J, Huang L, Zhou R, Wang T, Hu D. Network-wide traffic signal control based on the discovery of critical nodes and deep reinforcement learning. J Intell Transport Syst. 2020;24(1):1-10.
40. Hausknecht, M., \& Stone, P. Deep reinforcement learning in parameterized action space. arXiv preprint arXiv: (2015),1511.04143.
41. François-Lavet V, Henderson P, Islam R, Bellemare MG, Pineau J. An introduction to deep reinforcement learning. Found Trends ${ }^{\text {® }}$ Mach Learn. 2018;11(3-4):219-354. https://doi.org/10.1561/2200000071.
42. Van Hasselt H, Guez A, Silver D. Deep reinforcement learning with double q-learning. Proc AAAI Conf Artif Intell. 2016. https://doi.org/10.1609/aaai.v30i1.10295.
43. Wan CH, Hwang MC. Value-based deep reinforcement learning for adaptive isolated intersection signal control. IET Intell Transport Syst. 2018;12(9):1005-10.
44. Liu J, Ahmed M, Mirza MA, Khan WU, Xu D, Li J, et al. RL/DRL meets vehicular task offloading using edge and vehicular cloudlet: a survey. IEEE Internet Things J. 2022;9(11):8315-38.
45. Alturkistani H, El-Affendi MA. Optimizing cybersecurity incident response decisions using deep reinforcement learning. Int J Electric Comput Eng. 2022;12(6):6768.
46. Lee D, Koo S, Jang I, Kim J. Comparison of deep reinforcement learning and PID controllers for automatic cold shutdown operation. Energies. 2022;15(8):2834.
47. Kumar N, Rahman SS, Dhakad N. Fuzzy inference enabled deep reinforcement learning-based traffic light control for intelligent transportation system. IEEE Trans Intell Transp Syst. 2020;22(8):4919-28.
48. Wu T, Zhou P, Liu K, Yuan Y, Wang X, Huang H, Wu DO. Multi-agent deep reinforcement learning for urban traffic light control in vehicular networks. IEEE Trans Veh Technol. 2020;69(8):8243-56.
49. Wong A, Bäck T, Kononova AV, Plaat A. Deep multiagent reinforcement learning: challenges and directions. Artif Intell Rev. 2023;56(6):5023-56.
50. Tan M. Multi-agent reinforcement learning: Independent vs. cooperative agents. In Proceedings of the tenth international conference on machine learning. 1993; pp. 330-337.
51. Stone P, Veloso M. Multiagent systems: a survey from a machine learning perspective. Auton Robot. 2000;8:345-83. https://doi.org/10.1023/A:1008942012299.
52. Boutilier C, Price B. Accelerating reinforcement learning through implicit imitation. arXiv e-prints, arXiv-. 2011, 1106.
53. Kok JR, Spaan MT, Vlassis N. Non-communicative multi-robot coordination in dynamic environments. Robot Auton Syst. 2005;50(2-3):99-114.
54. Tuan Trinh H, Bae SH, Duy Tran Q. Improving traffic efficiency in a road network by adopting decentralised multiagent reinforcement learning and smart navigation. Promet-Traffic Transport. 2023;35(5):755-71.
55. Ji G, Yan J, Du J, Yan W, Chen J, Lu Y, et al. Towards safe control of continuum manipulator using shielded multiagent reinforcement learning. IEEE Robot Autom Lett. 2021;6(4):7461-8.
56. Rasheed F, Yau KLA, Noor RM, Chong YW. Deep reinforcement learning for addressing disruptions in traffic light control. Comput Mater Continua. 2022. https://doi.org/10.32604/cmc.2022.022952
57. Jozefowicz, R., Zaremba, W., \& Sutskever, I. An empirical exploration of recurrent network architectures. In International conference on machine learning. PMLR; 2015. pp. 2342-2350.
58. Radford A. Improving language understanding by generative pre-training. 2018.
59. Yang Z. XLNet: generalized autoregressive pretraining for language understanding. arXiv preprint arXiv. 2019, 1906.08237.
60. Carion N, Massa F, Synnaeve G, Usunier N, Kirillov A, Zagoruyko S. End-to-end object detection with transformers. In: Vedaldi A, Bischof H, Brox T, Frahm J-M, editors. Computer vision-ECCV 2020: 16th European Conference, Glasgow, UK, August 23-28, 2020, Proceedings, Part I. Cham: Springer International Publishing; 2020. p. 213-29. https://doi. org/10.1007/978-3-030-58452-8_13.
61. Alexey D. An image is worth 16x16 words: transformers for image recognition at scale. arXiv preprint arXiv: 2020; 2010.11929.
62. Vaswani A. Attention is all you need. Adv Neural Inf Process Syst. 2017.
63. Postnikov A, Gamayunov A, Ferrer G. Transformer based trajectory prediction. arXiv preprint arXiv:2112.04350. 2021.
64. Wei H, Xu N, Zhang H, Zheng G, Zang X, Chen C, et al. Colight: learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management. 2019, pp. 1913-1922.
65. Lou Y, Wu J, Ran Y. Meta-reinforcement learning for multiple traffic signals control. In Proceedings of the 31st ACM International Conference on Information \& Knowledge Management. 2022; pp. 4264-4268.
66. Khemani B, Patil S, Kotecha K, Tanwar S. A review of graph neural networks: concepts, architectures, techniques, challenges, datasets, applications, and future directions. J Big Data. 2024;11(1):18.
67. El-Gayar MM, Abouhawwash M, Askar SS, Sweidan S. A novel approach for detecting deep fake videos using graph neural network. J Big Data. 2024;11(1):22.
68. Kipf TN, Welling M. Semi-supervised classification with graph convolutional networks. arXiv preprint arXiv:1609. 02907. 2016.
69. Wu Z, Pan S, Chen F, Long G, Zhang C, Philip SY. A comprehensive survey on graph neural networks. IEEE Trans Neural Netw Learn Syst. 2020;32(1):4-24.

70. Rahmani S, Baghbani A, Bouguila N, Patterson Z. Graph neural networks for intelligent transportation systems: a survey. IEEE Trans Intell Transp Syst. 2023;24(8):8846-85.
71. Ma D, Zhou B, Song X, Dai H. A deep reinforcement learning approach to traffic signal control with temporal traffic pattern mining. IEEE Trans Intell Transp Syst. 2021;23(8):11789-800.
72. Zheng G, Xiong Y, Zang X, Feng J, Wei H, Zhang H, et al. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM international conference on information and knowledge management. 2019, pp. 1963-1972.
73. Shabestary SMA, Abdulhai B. Deep learning vs. discrete reinforcement learning for adaptive traffic signal control. In 2018 21st International Conference on Intelligent Transportation Systems (ITSC). IEEE; 2018, pp. 286-293.
74. Li D, Wu J, Xu M, Wang Z, Hu K. Adaptive traffic signal control model on intersections based on deep reinforcement learning. J Adv Transp. 2020;2020(1):6505893.
75. Muresan M, Fu L, Pan G. Adaptive traffic signal control with deep reinforcement learning an exploratory investigation. arXiv preprint arXiv:1901.00960. 2019.
76. Vidali A, Crociani L, Vizzari G, Bandini S. A deep reinforcement learning approach to adaptive traffic lights management. In Woa. 2019, pp. 42-50.
77. Wiering M, Van Veenen J, Vreeken J, Koopman A. Intelligent traffic light control. Institute of Information and Computing Sciences. Utrecht University. 2004.
78. Van der Pol E, Oliehoek FA. Coordinated deep reinforcement learners for traffic light control. Proceedings of learning, inference and control of multi-agent systems (at NIPS 2016). 2016, 8: 21-38.
79. Arulkumaran K, Deisenroth MP, Brundage M, Bharath AA. A brief survey of deep reinforcement learning. arXiv preprint arXiv:1708.05866. 2017.
80. Haydari A, Zhang M, Chuah CN, Ghosal D. Impact of deep rl-based traffic signal control on air quality. In 2021 IEEE 93rd Vehicular Technology Conference (VTC2021-Spring). IEEE; 2021, pp. 1-6.
81. Pálos P, Huszák Á. Comparison of q-learning based traffic light control methods and objective functions. In 2020 International Conference on Software, Telecommunications and Computer Networks (SoftCOM). IEEE;2020, pp. 1-6.
82. Li Z, Xu C, Zhang G. A deep reinforcement learning approach for traffic signal control optimization. arXiv preprint arXiv:2107.06115. 2021.
83. Rasheed F, Yau KLA, Low YC. Deep reinforcement learning for traffic signal control under disturbances: a case study on Sunway city, Malaysia. Future Gener Comput Syst. 2020;109:431-45.
84. Hu TY, Li ZY. A multi-agent deep reinforcement learning approach for traffic signal coordination. IET Intel Transport Syst. 2024;18(8):1428-44.
85. Kolat M, Kővári B, Bécsi T, Aradi S. Multi-agent reinforcement learning for traffic signal control: a cooperative approach. Sustainability. 2023;15(4):3479.
86. Liu Y, Liu L, Chen WP. Intelligent traffic light control using distributed multi-agent Q learning. In 2017 IEEE 20th international conference on intelligent transportation systems (ITSC). IEEE; 2017. pp. 1-8.
87. Prashanth LA, Bhatnagar S. Reinforcement learning with function approximation for traffic signal control. IEEE Trans Intell Transp Syst. 2010;12(2):412-21.
88. Hamilton W, Ying Z, Leskovec J. Inductive representation learning on large graphs. Adv Neural Inf Process Syst. 2017;30.
89. Jiang H, Li Z, Wei H, Xiong X, Ruan J, Lu J, et al. X-Light: cross-city traffic signal control using transformer on transformer as meta multi-agent reinforcement learner. arXiv preprint arXiv:2404.12090. 2024.
90. Kargar E, Kyrki V. Vision transformer for learning driving policies in complex multi-agent environments. arXiv preprint arXiv:2109.06514. 2021.
91. Zhang K, Feng X, Wu L, He Z. Trajectory prediction for autonomous driving using spatial-temporal graph attention transformer. IEEE Trans Intell Transp Syst. 2022;23(11):22343-53.
92. Ibrahim AM, Yau KLA, Chong YW, Wu C. Applications of multi-agent deep reinforcement learning: models and algorithms. Appl Sci. 2021;11(22):10870.
93. Wu T, Zhou P, Liu K, Yuan Y, Wang X, Huang H, Wu DO. Multi-agent deep reinforcement learning for urban traffic light control in vehicular networks. IEEE Trans Vehicular Technol. 2020;69(8):8243-56.
94. Lu WEI, Zhang X, Lijun FAN, Lei GAO, Jian YANG. IALight: ImportanceAware multi-agent reinforcement learning for arterial traffic cooperative control. Promet Traffic Transport. 2025;37(1):151-69.
95. Ma J, Wu F (2022) Feudal multi-agent reinforcement learning with adaptive network partition for traffic signal control. arXiv preprint arXiv:2205.13836.
96. Guzmán JA, Pizarro G, Núñez F. A reinforcement learning-based distributed control scheme for cooperative intersection traffic control. IEEE Access. 2023;11:57037-45.

## Publisher's Note

Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

