# Traffic Light Control Using Deep Policy-Gradient and Value-Function Based Reinforcement Learning 

Seyed Sajad Mousavi<br>Discipline of IT<br>National University of Ireland, Galway<br>s.mousavi1@nuiglaway.ie

Michael Schukat<br>Discipline of IT<br>National University of Ireland, Galway<br>michael.schukat@nuigalway.ieenda.howley@nuigalway.ie


#### Abstract

Recent advances in combining deep neural network architectures with reinforcement learning techniques have shown promising potential results in solving complex control problems with high dimensional state and action spaces. Inspired by these successes, in this paper, we build two kinds of reinforcement learning algorithms: deep policy-gradient and value-function based agents which can predict the best possible traffic signal for a traffic intersection. At each time step, these adaptive traffic light control agents receive a snapshot of the current state of a graphical traffic simulator and produce control signals. The policy-gradient based agent maps its observation directly to the control signal, however the value-function based agent first estimates values for all legal control signals. The agent then selects the optimal control action with the highest value. Our methods show promising results in a traffic network simulated in the SUMO traffic simulator, without suffering from instability issues during the training process.


## CCS Concepts

-Theory of computation → Sequential decision making;

## Keywords

Traffic control, Reinforcement learning, Deep learning, Policy gradient method, Value-function method, Artificial neural networks

## 1. INTRODUCTION

With regard to fast growing population around the world, the urban population in the $21^{\text {st }}$ century is expected to increase dramatically. Hence, it is imperative that urban infrastructure is managed effectively to contend with this growth. One of the most critical consideration when designing modern cities is developing smart traffic management systems. The main goal of a traffic management system is reducing traffic congestion which nowadays is one of the major issues of megacities. Efficient urban traffic management results in timea and financial savings as well as reducing $\mathrm{CO}_{2}$ emission into atmosphere. To address this issue, a lot of solutions have been proposed [23, 4, 1, 22]. They can be roughly classified into three groups. The first is pre-timed signal control, where a fixed time is determined for all green phases according to historical traffic demand, without considering possible fluctuations in traffic demand. The second is vehicle-actuated signal control where, traffic demand information is used, provided by inductive loop detectors on an equipped intersection to decide to control the signals, e.g. extending or terminating a green phase. The third is adaptive signal control, where the signal timing control is managed and updated automatically according to the current state of the intersection (i.e. traffic demand, queue length of vehicles in each lane of the intersection and traffic flow fluctuation) [13]. In this study, we are interested in the third approach and aim to propose two novel methods for traffic signal control by leveraging recent advances in machine learning and artificial intelligence fields [26, 27].

Reinforcement learning [34] as a machine learning technique for traffic signal control problem has led to impressive results [4, 30] and has shown a promising potential solver. It does not need to have a perfect knowledge of the environment in advance, for example traffic flow. Instead they are able to gain knowledge and model the dynamics of the environment just by interacting with it. A reinforcement learning agent learns based on trial and error. It receives a scalar reward after taking each action in the environment. The obtained reward is based on how well the taken action is and the agent's goal is to learn an optimal control policy so the discounted cumulative reward is maximized via repeated interaction with its environment. Aside from traffic control, reinforcement learning has been applied to a number of real world problems such as cloud computing [12, 11].

Typically the complexity of using reinforcement learning in real world applications such as traffic signal management, grows exponentially as state and action spaces increase. To deal with this problem, function approximation techniques and hierarchical reinforcement learning approaches can be used. Recently, deep learning has gained huge attraction and has been successfully combined with reinforcement learning techniques to deal with complex optimization problems such as playing Atari 2600 games [27], Computer Go program [33], etc., where the classical RL methods could not provide optimal solutions. In this way, the current state of the environment is fed into a deep neural net (e.g. a convolutional neural network [20]) trained by reinforcement learning techniques to predict the next possible optimal action(s).

Inspired by the successes of combining reinforcement learning with deep learning paradigm and with regard to the complex nature of environment of traffic signal control problem, in this paper we aim to use the effectiveness and power of deep reinforcement learning to build adaptive signal control methods in order to optimize the traffic flow. Although a few previous studies have tried to apply deep reinforcement
learning in the traffic signal control problem [38, 14], in this research the state representation is different. Also, One of our methods uses policy gradient method which does not suffer from oscillations and instabilities during training process and can take full advantage of the available data of the environment to develop the optimal control policy.

We propose adaptive signal controllers by combination two reinforcement learning approaches (i.e. policy gradient and action-value function) and a deep convolution neural network, which perceive embedded camera observations in order to produce control signals in an isolated intersection. We conduct simulated experiments with our proposed methods in SUMO traffic simulator.

The rest of the paper is organized as follows. Section 2 provides related work in the area of traffic light control (TLC). Section 3 gives a brief review of reinforcement learning techniques which we have used in this research. Section 4 presents how to formulate the TLC problem as a reinforcement learning task and the proposed methods to solve the task. Then Section 5 provides simulation results and the performance of the proposed approaches. Finally Section 6 concludes the paper and give some directions for future research.

## 2. RELATED WORK

A lot of research has been done in academic and industry communities to build adaptive traffic signal control systems. In particular, significant research has been conducted employing reinforcement learning methods in the area of traffic light signal control [39, 2, 7]. These works have achieved promising results. However, their simulation testbeds have not been mature enough to be comparable with more realistic situations. Developing advance traffic simulation tools have made researchers develop novel state representation and reward functions for reinforcement learning algorithms, which could consider more aspects of complexity and reality of real-world traffic problems 13, 1, 8, 3]. All this these attempts viewed the traffic light control problem as a fully observable Markov decision process (MDP) and investigated whether Q-learning algorithm can be applied to it. However, Richter's study formulated the traffic problem as a partially observable MDP (POMDP) and applied policy gradient methods to guarantee local convergence under a partial observable environment [31].

By utilizing advances in deep learning and its application to different domains [10, 11], deep learning has gained attention in the area of traffic management systems. Previous research has used deep stacked autoencoders (SAE) neural networks to estimate Q-values, where each Q-value is corresponding to each available signal phase [21]. It considered measures of speed and queueing length as its state in each time step of learning process of its proposed method. Two recent studies by 38, 14 provided deep reinforcement learning agents that used deep Q-netwok [27] to map from given states to Q-values. Their state representations were a binary matrix of the positions of vehicles on the lanes of an intersection, and a combination of the presence matrix of vehicles, speed and the current traffic signal phase, respectively. However, we use raw visual input data of the traffic simulator snapshots as system states. Moreover, in addition to estimating Q-function, one of the proposed methods directly maps from the input state to a probability distribution over actions (i.e. signal phases) via deep policy gradient method.

## 3. BACKGROUND

In this section, we will review Reinforcement Learning (RL) approaches and briefly describe how RL is applied to real world problems where the number of states and actions are extremely high so that the regular reinforcement learning techniques cannot deal with them.

### 3.1 Reinforcement Learning

A common reinforcement learning [34] setting is shown in Figure 1 where an RL agent interacts with an environment. The interaction is continued until reaching a terminal state or the agent meets a termination condition. Usually the problems that RL techniques are applied to, are treated as Markov decision processes (MDPs). A MDP is defined as a five-tuple $\langle S, A, T, R, \gamma\rangle$, where S is the set of states in the state space of the environment, A is the set of actions in the action space that the agent can use in order to interact with the environment, T is the transition function, which is the probability of moving between the environment states, R is the reward function and $\gamma \in[0,1]$ is known as the discount factor, which models the importance of the future and immediate rewards. At each time step $t$, the agent perceives the state $s_{t} \in S$ and, based on its observation, selects an action $a_{t}$. Taking the action, leads to the state of the environment transitions to the next states $s_{t+1} \in S$ regarding the transition function $T$. Then, the agent receives reward $r_{t}$ which is determined by the reward function $R$.

The goal of the learning agent in reinforcement learning framework is to learn an optimal policy $\pi: S \times A \rightarrow[0,1]$ which defines the probability of selecting action $a_{t}$ in state $s_{t}$, so that with following the underlying policy the expected cumulative discounted reward over time is maximized. The discounted future reward, $R_{t}$ at time $t$ is defined as follows:

$$
R_{t}=E\left[\sum_{k=0}^{\infty} \gamma^{k} r_{t+k}\right],
$$

where the role of the discount factor $\gamma$ is to trade off the worth of immediate and future rewards. In most real world problems, there are many states and actions which make it impossible to apply classic reinforcement learning techniques, which consider tabular representations for their state and action spaces. For example, in the problem of traffic light optimization, that we interest in this paper, the state space is continuous. Hence, it is common to use function approximators 42 or decomposition and aggregation techniques like Hierarchical Reinforcement Learning (HRL) approaches 5, 15, 28] and advance HRL 16].

Different forms of function approximators can be used with reinforcement learning techniques. For example, linear function approximation, a linear combination of feature of state and action spaces $f$ and learned weights $w$ (e.g. $\left.\sum_{i} f_{i} w\right)$ or a non-linear function approximation (e.g. a neural network). Until recently, the majority of work in reinforcement learning has been applying linear function approximatiors. More recently, deep neural networks (DNNs) such as convolutional neural networks (CNNs), recurrent neural networks (RNNs), stacked auto-encoders (SAE), etc. have also been commonly used as function approximators for large reinforcement learning tasks [19, 26]. The interested readers are referred to [29] for a review of using deep neural networks

![](https://cdn.mathpix.com/cropped/577ea90b-ff75-4651-8dae-8021a289659d-3.jpg?height=527&width=805&top_left_y=190&top_left_x=186)
Figure 1: Deep reinforcement learning agent of traffic signal control.

with reinforcement learning framework.

### 3.2 Deep learning and Deep Q-learning

Deep learning techniques are one of the best solutions to address high dimensional data and extract discriminative information from the data. Deep learning algorithms have the capability of automating feature extraction (the extraction of representations) from the data. The representation are learnt through the data which are fed directly into deep nets without using human knowledge (i.e. automated feature extraction). Deep learning models contain multiple layers of representations. Indeed, it is a stack of building blocks such as auto-encoders, Restricted Boltzmann Machines (RBMs) and convolutional layers. During training, the raw data is fed into a network consisting of multiple layers. The output of the each layer which is nonlinear feature transformations, is used as inputs to the next layers of the deep neural network. The output representation of the final layer can be used for constricting classifiers or those applications which can have the better efficiency and performance with abstract representation of the data in a hierarchical manner as inputs. A nonlinear transformation is applied at each layer on its input to try to learn and extract underlying explanatory factors. Consequently, this process learns a hierarchy of abstract representations.

One of the main advantages of deep neural networks is the capability of automating feature extraction from row input data. A deep Q-learning Network (DQN) [26] uses this benefit of deep learning in order to represent the agent's observation as an abstract representation in learning an optimal control policy. The DQN method aggregates a deep neural network function approximator with Q-learning to learn action value function and as a result a policy $\pi$, the behaviour of the agent which tells the agent what action should be selected for each input state. Applying non-linear function approximators such as neural networks with modelfree reinforcement learning algorithms in high-dimensional continuous state and action spaces, has some convergence problems [37]. The reasons for these issues are: 1) Consecutive states in reinforcement learning tasks have correlation. 2) The underlying policy of the agent is changing frequently, because of slight changes in Q-values. To cope with these problems, the DQN provides some solutions which improve the performance of the algorithm significantly. For the problem of correlated states, DQN uses the previously proposed experience replay approach [24]. In this way, at each time step, the DQN stores the agent's experience $\left(s_{t}, a_{t}, r_{t}, r_{t+1}\right)$ into a date set $D$, where $s_{t}, a_{t}$, and $r_{t}$ are the state, chosen action and received reward, respectively and $s_{t+1}$ is the state at the next time step. To update the network, the DQN utilizes stochastic minibatch updates with uniformly random sampling from the experience replay memory (previous observed transitions) at training time. This negates strong correlations between consecutive samples. Another approach to deal with aforementioned convergence issues, which we also examine in this research, is the policy gradient methods. This approach has demonstrated better convergence properties in some RL problems 35.

### 3.3 Policy Gradient Methods

A Policy Gradient (PG) method tries to optimize a parameterized policy function by gradient descent method. Indeed, policy gradient methods are interested in searching policy space to learn policies directly, instead of estimating state-value or action-value functions. Unlike the traditional reinforcement learning algorithms, PG methods do not suffer from the convergence problems of estimating value functions under nonlinear function approximation or in the environments which might be partially observable MDPs. They can also deal with the complexity of continuous state and action spaces better than purely value-based methods 35. Policy gradient methods estimate policy gradients using Monte Carlo estimates of the policy gradients [6]. These methods are guaranteed to converge to a local optimum of their parametrized policy function. However, typically PG methods result in high variance in their gradient estimates. Hence, in order to reduce the variance of the gradient estimators, some methods subtract a base line function from the policy gradients. The baseline function can be calculated in different manners 32.40 . By inspiring these features of PG methods and successes of neural networks in automatic feature abstractions, we use deep neural networks to represent an optimal traffic control policy directly in the traffic signal control problem.

## 4. SYSTEM DESCRIPTION

In this section, we will formulate traffic light control problem as a reinforcement learning task by describing the states, actions and reward function. We then present the policy as a deep neural network and how to train the network.

### 4.1 State Representation

We represent the state of the system as an image $s_{t} \in R^{d}$ or a snapshot of the current state of a graphical simulator (e.g. SUMO-GUI [18]) which is a vector of row pixel values of current view of the intersection at each step of simulation (as shown in Figure 1). This kind of representation is like putting a camera on an intersection which enables it to view the whole intersection. The state representation in the traffic light control literature usually uses a vector representing the presence of a vehicle at the intersection, a Boolean-valued vector where a value 1 indicates the presence of a vehicle and a value 0 indicates the absence of a vehicle 38, 36], or a combination of the presence vector with another vector indicating the vehicle's speed at the given intersection 14. Regardless of these states representations that are using a prior knowledge provided, they make as-
sumptions which are not generalizable for the real world. For instance, they discretize a lane segment of an intersection into cells with a constant length $c$ which is supposed to be the vehicle length to build the vehicle's speed and presence vectors. However, by feeding the state as an image to a convolutional neural network, the system can detect the location and presence of all vehicles with different lengths and as result the vehicles' queue on each lane. Furturmore, by stacking a history of consecutive observations as input, the convolutional layers of a deep network are able to estimate velocity and travel direction of vehicles. Hence, the system can implicitly benefit from these information as well.

### 4.2 Action Set

To control traffic signal phases, we define a set of possible actions $A=\{$ North $/$ South Green (NSG), East/West Green (EWG)\}. NSG allows vehicles to pass from North to South and vice versa, and also indicates the vehicles on East/West route should stop and not proceed through the intersection. EWG allows vehicles to pass from East to West and vice versa, and implies the vehicles on North/South route should stop and not proceed through the intersection. At each time step t, an agent regarding its strategy chooses an action $a_{t} \in A$. Depending the selected action, the vehicles on each lane are allowed to cross the intersection.

### 4.3 Reward Function

Typically an immediate reward $r_{t} \in \mathbb{R}$ is a scalar value which the agent receives after taking the chosen action in the environment at each time step. We set the reward as the difference between the total cumulative delays of two consecutive actions, i.e.

$$
r_{t}=D_{t-1}-D_{t},
$$

where $D_{t}$ and $D_{t-1}$ are the total cumulative delays in the current and previous time steps. The total cumulative delay at time t, is the summation of the cumulative delay of all the vehicles appeared from $t=0$ to current time step t in the system. The positive reward values imply the taken actions led to decrease the total cumulative delay and the negative rewards imply an increase in the delay. With regard to the reward values, the agent may decide to change its policy in certain states of the system in the future.

### 4.4 Agent's Policy

The agent chooses the actions based on a policy $\pi$. In the policy-based algorithm, the policy is defined as a mapping from the input state to a probability distribution over actions $A$. We use the deep neural network as the function approximator and refer its parameters $\theta$ as policy parameters. The policy distribution $\pi\left(a_{t} \mid s_{t} ; \theta\right)$ is learned by performing gradient descent on the policy parameters. In the value-function based algorithm, the deep neural network is utilized to estimate the action-value function. The actionvalue function maps the input state to action values, which each represents the future reward that can be achieved for the given state and action. The optimal policy can then be extracted by performing a greedy approach to select the best possible action.

### 4.5 Objective Function and System Training

There are many measures such as maximizing throughput, minimizing and balancing queue length, minimizing the

```
Algorithm 1 Deep Value-Function based reinforcement
learning agent of traffic signal control with experience re-
play
    Initialize parameters, \(\theta\) with random values
    Initialize replay memory \(M\) with capacity \(L\)
    for each simulation do
        initialize \(s\) with current view of the intersection
        repeat # each step in the simulation
            choose action \(a\) according to \(\epsilon\)-greedy policy
            take action \(a\), observe reward \(r\) and next state \(s^{\prime}\)
            store transition \(\left(s, a, r, s^{\prime}\right)\) in \(M\)
            \(s \leftarrow s^{\prime}\)
            \(b \leftarrow\) sample random minbatch of transitions from
            the replay memory, \(M\)
            for each transition \(\left(s_{j}, a_{j}, r_{j}, s_{j}^{\prime}\right)\) in \(b\) do
                if \(s_{j}^{\prime}\) is terminal then
                    \(y_{i} \leftarrow r_{j}\)
                else
                    \(y_{j}=r_{j}+\gamma \max _{a^{\prime}} Q\left(s^{\prime}{ }_{j}, a^{\prime} ; \theta^{-}{ }_{i-1}\right)\)
                end if
                update parameters \(\theta\) according to equation (7)
            end for
        until \(s\) is terminal
    end for
```

delay, etc. in the traffic signal management literature to consider as the learning agent's objective function. In this research, the agent aims to maximize the reduction in the total cumulative delay, which empirically has been shown to maximize throughput and to reduce queue length (more details discussed in Section 5.3).

The objective of agent is to maximize the expected cumulative discounted reward. We aim to maximize the reward under the probability distribution $\pi\left(a_{t} \mid s_{t} ; \theta\right)$ :

$$
J(\theta)=E_{\pi_{\theta}}\left[\sum_{t=0}^{T} \gamma^{t} r_{t}\right]=E_{\pi_{\theta}}[R] .
$$

We divide the system training based two RL approaches: Value-function based and Policy-based. in value-function based approach, the value function, $Q_{\pi}(s, a)$ is defined as follows:

$$
Q_{\pi}(s, a)=E_{\pi}\left[r_{t}+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime}\right) \mid s, a\right]
$$

Where it is implicit that $s, s^{\prime} \in S$ and $a \in A$. the value function can be parameterized, $Q(s, s ; \theta)$ with parameter vector $\theta$. Typically, the gradient-descent methods are used to learn parameters, $\theta$ by trying to minimize the following loss function of mean-squared error in Q values:

$$
J(\theta)=E_{\pi}\left[\left(r+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime} ; \theta\right)-Q(s, a ; \theta)\right)^{2}\right]
$$

Where $r+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime} ; \theta\right)$ is the target value. In the DQN algorithm, a target Q-network is used to address the instability problem of the policy. The network is trained with the target Q-network to obtain consistent Q-learning targets by keeping the weight parameters $\left(\theta^{-}\right)$used in the Qlearning target fixed and updating them periodically every N steps through the parameters of the main network, $\theta$. The target value of the DQN is represented as follows:

$$
y_{i}=r+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime} ; \theta_{i-1}^{-}\right)
$$

![](https://cdn.mathpix.com/cropped/577ea90b-ff75-4651-8dae-8021a289659d-5.jpg?height=507&width=672&top_left_y=183&top_left_x=265)
Figure 2: The intersection geometry for the traffic simulation.

Where $\theta^{-}$is parameters of the target network. The stochastic gradient descent method is used in order to optimize equation (5). The parameters of the deep Q-learning algorithm are updated as follows:

$$
\theta_{i} \leftarrow \theta_{i-1}+\alpha\left(y_{i}-Q\left(s, a ; \theta_{i}\right)\right) \nabla_{\theta_{i}} Q\left(s, a ; \theta_{i}\right)
$$

Where $y_{i}$ is the target value for iteration $i$ and $\alpha$ is a scalar learning rate. Algorithm 4.4 presents the pseudo-code for the training algorithm.

In policy-based approach, The gradient of the objective function represented in equation (3) is given by:

$$
\nabla_{\theta} J=\sum_{t=0}^{T} E_{\pi_{\theta}}\left[\nabla_{\theta} \log \left(a_{t} \mid s_{t} ; \theta\right) R_{t}\right] .
$$

This equation (8) is standard learning rule of the REINFORCE algorithm [41]. It updates the policy parameters $\theta$ in the direction $\nabla_{\theta} \log \left(a_{t} \mid s_{t} ; \theta\right)$ so that the probability of action $a_{t}$ at state $s_{t}$ is increased if it has led to high cumulative reward, however it is decreased if the action has result in a low reward. The gradient estimate in equation 2 results to have high variance. It is common to reduce the variance by subtracting a baseline function $b_{t}\left(s_{t}\right)$ from the return $R_{t}$, without changing expectation. Commonly an estimate of the state value function is used as the baseline, $b_{t}\left(s_{t}\right)=V^{\pi_{\theta_{v}}}\left(s_{t}\right)$. Thus, the adjusted gradient is $\nabla_{\theta} \log \left(a_{t} \mid s_{t} ; \theta\right)\left(R_{t}-b_{t}\left(s_{t}\right)\right)$. The value $R_{t}-b_{t}$ is known as the advantage function.

With regard to the advantage actor-critic method 25, computing a single update is done by selecting actions using the underlying policy for up to $M$ steps or till a terminal state is met. In this way, the agent obtains up to $M$ rewards from the environment at each update point and updates the policy parameters after every $n \leq M$ steps regarding n-step returns. The vector parameters $\theta$ is updated through the stochastic gradient descent method:

$$
\theta \leftarrow \theta+\alpha \sum_{t} \nabla_{\theta} \log \left(a_{t} \mid s_{t} ; \theta\right) A\left(s_{t}, a_{t} ; \theta, \theta_{v}\right),
$$

where $A\left(s_{t}, a_{t} ; \theta, \theta_{v}\right)$ is an estimate of the advantage function corresponding $\sum_{i=0}^{n-1} \gamma^{i} r_{t+i}+\gamma^{n} V\left(s_{t+n} ; \theta\right)-V\left(s_{t} ; \theta_{v}\right)$, where $n$ might have different values with respect to the state, up to $M$. this process is an actor-critic algorithm, the policy
$\pi\left(a_{t} \mid s_{t} ; \theta\right)$ refers to the actor and the estimate of the state value function $V^{\pi_{\theta v}}\left(s_{t}\right)$ implies to the critic 9, 25. Algorithm 4.5 shows the pseudo-code for the training algorithm.

```
Algorithm 2 Deep Policy-Gradient based reinforcement
learning agent of traffic signal control
    Initialize parameters, \(\theta, \theta_{v}\) with random values
    Initialize step counter \(t \leftarrow 0\)
    for each simulation do
        initialize \(s\) with current view of the intersection
        \(t_{\text {start }}=t\)
        repeat
            perform action \(a\) according to policy \(\pi(a \mid s ; \theta)\)
            observe reward \(r\) and next state \(s^{\prime}\)
            \(t \leftarrow t+1\)
        until \(s\) is terminal or \(t-t_{\text {start }}==M\) (Max step)
        if \(s\) is terminal then
            \(R=0\)
        else
            \(R=V\left(s ; \theta_{v}\right)\)
        end if
        for \(i \in\left\{t-1, \ldots, t_{\text {start }}\right\}\) do
        \(n<=M\) times
            \(R \leftarrow r_{i}+\gamma R\)
            \(\theta \leftarrow \theta+\alpha \nabla_{\theta} \log \left(a_{i} \mid s_{i} ; \theta\right)\left(R-V\left(s_{i} ; \theta_{v}\right)\right)\)
            \(\theta_{v} \leftarrow \theta_{v}+\frac{\partial\left(R-V\left(s_{i} ; \theta_{v}\right)\right)^{2}}{\partial \theta_{v}}\)
        end for
    end for
```


## 5. EXPERIMENT AND RESULTS

In this section, we present the simulation environment, where our experiments have been done. We then describe the details of the deep neural network utilised, including hyper-parameters to represent the agent's policy.

### 5.1 Experiment Setup

We have used the Simulation of Urban MObility (SUMO) [18] tool to simulate traffic in all experiments. SUMO is a well-known open source traffic simulator which provides useful Application Programming Interfaces (APIs) and a Graphical User Interface (GUI) view to model large road networks as well as some possibilities to handle them. In particular, we utilised SUMO-GUI v0.28.0. as it allows to have snapshots of each step of the simulation. The intersection geometry used in this study is shown in Figure 2 There are 4 incoming lanes to the intersection and four outgoing lanes from the intersection. To generate traffic demands from different directions (i.e. north-to-south and west-to-east and vice versa) to the road network, a uniform probability distribution with the probability 0.1 was used.

### 5.2 System Architecture and Hyperparameters

We took the snapshots from the SUMO-GUI and did some basic pre-processing. The snapshots are converted from redgreen-blue (RGB) representation to gray-scale and resized them to 128 × 128 frames. To enable our system to memorize a history of the past observations, we stacked the last four frames of the history and provided them to the system as input. So, the input to the network was a $128 \times 128 \times 4$ image. We applied approximately the same architecture of the Deep Q-Network (DQN) algorithm introduced by Mnih

Table 1: Comparison of performance of the proposed methods against the SNN method
| Evaluation Metric ( $\mu, \sigma ; n=100$ ) | Policy-based | Value-function based | SNN |
| :--- | :--- | :--- | :--- |
| Queue (Vehicles) | (1.79, 0.073) | (1.74, 0.10) | (5.55, 0.73) |
| Cumulative Delay (s) | (11.25, 0.39) | (11.01, 0.69) | (41.40, 7.31) |
| Reward (r) | (6.14, 0.29) | (7.14, 0.44) | (1.73, 0.62) |


![](https://cdn.mathpix.com/cropped/577ea90b-ff75-4651-8dae-8021a289659d-6.jpg?height=657&width=838&top_left_y=460&top_left_x=187)
Figure 3: A comparison of performance of the average reward received during the evaluation time for the proposed method and the baseline.

et al. [26, 27]. The network consists a stack of two convolutional layers with filters 168 × 8 and 324 × 4 and strides 4 and 2, respectively. The final hidden layer is fully-connected with 256 hidden node. All three hidden layers are followed by a rectifier nonlinearity. The main difference with the network architecture of the DQN method is the last layer, where the last layer of DQN is a fully-connected linear layer with a number of output neurons (i.e. Q-values $Q(a, s)$ ) corresponding to each action in a given Atari 2600 game, while in policy-based model the last layer represents two set of outputs, a softmax output resulting in a probability distribution over the actions A (i.e. the policy $\pi(a, s)$ ), and a single linear output node resulting in the estimate of the state value function $V(s)$. For value-function model we used the architecture, the same as the DQN. The output layer is corresponding to action values. In all of our experiments, the discount factor was set to $\gamma=0.99$ and all weights of the network were updated by the Adam optimizer [17] with a learning rate $\alpha=0.00001$ and with mini batches of size $M$ (up to 32), the maximum number of steps that the agent can take to follow its policy and afterwards needs to update it. The network was trained for about 1050 epoch, approximately 2 million time steps. Each epoch is corresponded 10 episodes and each episode was a complete SUMO-GUI simulation. The learned policies by the agent was evaluated every 10 episodes by running SUMO-GUI for 5 episodes and averaging the resulting rewards, total cumulative delay and queue length.

To evaluate our proposed method we also built a shallow neural network (SNN) with one hidden layer. The hidden layer has 64 hidden nodes followed by a rectifier nonlinearity. The output layer is a fully-connected linear layer with

![](https://cdn.mathpix.com/cropped/577ea90b-ff75-4651-8dae-8021a289659d-6.jpg?height=647&width=836&top_left_y=460&top_left_x=1100)
Figure 4: Average Cumulative delay per vehicle using the suggested model and the baseline during the evaluation time.

a number of output neurons corresponding to each traffic signal phase in the intersection. Two vectors are used as input state of the network. The first representing the number of queued vehicles at the lanes of the intersection (i.e. North, South, East and West) and the second corresponding to the current traffic signal phase of the intersection. SNN is trained with the same hyper-parameters and optimization method (i.e. the gradient decent algorithm) as the proposed methods.

### 5.3 Results and Discussion

To evaluate the performance of the proposed methods, we compared them against a baseline traffic controller, a controller that gives an equal fixed time to each phase of the intersection. We ran SUMO-GUI simulator for the proposed model using the configuration setting explained in Section 5.2 and compared the average reward, average total cumulative delay and average queue length achieved to the baseline. Figure 3 shows the received average reward while the agent follows a certain policy. As shown in Figure 3, the proposed method performs significantly better than the baseline and results more reward magnitudes by doing more epochs. This gradually increasing reward reflects the agent's ability to learn an optimal control policy in a stable manner. Unlike using deep reinforcement learning for estimating the Q-values in traffic light optimisation problem [38], the proposed agent doesn't suffer stability issues. In order to assess the learned policy by the agent, two of the most common performance metrics in the traffic signal control literature is implemented: the cumulative delay and queue length. Figures 4 and 5 illustrate the performance comparison of the leaning agent regarding average cumulative delay time and

![](https://cdn.mathpix.com/cropped/577ea90b-ff75-4651-8dae-8021a289659d-7.jpg?height=666&width=838&top_left_y=185&top_left_x=185)
Figure 5: Average queue length of the intersection using the proposed model and the baseline during the evaluation time.

average queue length metrics, respectively, to the baseline, while the agent is following the learning policy over time. The plots clearly show the agent is able to find a policy resulting minimizing queue length and total cumulative delay. Moreover, these graphs reveal that by using the reward function for reducing cumulative delay, the intersection queue length is reduced as well as the total cumulative delay of all vehicles.

We also compared the proposed methods with the SNN, which is a shallow neural network with one hidden layer. Table 1 reports a comparison of the proposed models and the SNN model in terms of the average and standard deviation $(\mu, \sigma)$ of average queue length, average cumulative delay time and the received average reward metrics. The results on Table 1 are calculated from the last 100 training epochs of each method. Comparing the metrics shown in Table 1, demonstrates that the proposed models significantly outperform the SNN method. Based on the data in Table 1 we can induce 67\% and 72\% reductions in the average cumulative delay and queue length for the policy gradient method and 68\% and 73\% reductions for value-function based method compared to the SNN. Furthermore, we can see that the proposed methods have received average rewards superior to the SNN. Considering these results, it is obvious that the policy gradient and value-function agents could learn the control policies better than the SNN approach.

## 6. CONCLUSION

In this paper, we applied deep reinforcement learning algorithms with focusing on both policy and value-function based methods to traffic signal control problem in order to find optimal control policies of signalling, just by using raw visual input data of the traffic simulator snapshots. Our approaches have led to promising results and showed they could find more stable control policies compared to previous work of using deep reinforcement learning in traffic light optimization. In our work, we developed and tested the proposed methods in a small application, extending the work for more complex traffic simulations, for instance considering many intersections and multiple agents to control each intersection, using multi-agent learning techniques to handle coordination problem between agents would be a direction for future research.

## Acknowledgments

We would like to thank FotoNation company for letting us to work with their GPU cluster.

## REFERENCES

[1] M. Abdoos, N. Mozayani, and A. L. Bazzan. Holonic multi-agent system for traffic signals control. Engineering Applications of Artificial Intelligence, 26(5):1575-1587, 2013.
[2] B. Abdulhai, R. Pringle, and G. J. Karakoulas. Reinforcement learning for true adaptive traffic signal control. Journal of Transportation Engineering, 129(3):278-285, 2003.
[3] I. Arel, C. Liu, T. Urbanik, and A. Kohls. Reinforcement learning-based multi-agent system for network traffic signal control. IET Intelligent Transport Systems, 4(2):128-135, 2010.
[4] P. Balaji, X. German, and D. Srinivasan. Urban traffic signal control using reinforcement learning agents. IET Intelligent Transport Systems, 4(3):177-188, 2010.
[5] A. G. Barto and S. Mahadevan. Recent advances in hierarchical reinforcement learning. Discrete Event Dynamic Systems, 13(4):341-379, 2003.
[6] J. Baxter, P. L. Bartlett, and L. Weaver. Experiments with infinite-horizon, policy-gradient estimation. Journal of Artificial Intelligence Research, 15:351-381, 2001.
[7] E. Brockfeld, R. Barlovic, A. Schadschneider, and M. Schreckenberg. Optimizing traffic lights in a cellular automaton model for city traffic. Physical Review E, 64(5):056132, 2001.
[8] Y. K. Chin, N. Bolong, A. Kiring, S. S. Yang, and K. T. K. Teo. Q-learning based traffic optimization in management of signal timing plan. International Journal of Simulation, Systems, Science \& Technology, 12(3):29-35, 2011.
[9] T. Degris, P. M. Pilarski, and R. S. Sutton. Model-free reinforcement learning with continuous action in practice. In American Control Conference (ACC), 2012, pages 2177-2182. IEEE, 2012.
[10] L. Deng. A tutorial survey of architectures, algorithms, and applications for deep learning. APSIPA Transactions on Signal and Information Processing, 3:e2, 2014.
[11] M. Duggan, J. Duggan, E. Howley, and E. Barrett. An autonomous network aware vm migration strategy in cloud data centres. In Cloud and Autonomic Computing (ICCAC), 2016 International Conference on, pages 24-32. IEEE, 2016.
[12] M. Duggan, K. Flesk, J. Duggan, E. Howley, and E. Barrett. A reinforcement learning approach for dynamic selection of virtual machines in cloud data centres. In Sixth International Conference on Innovating Computing Technology. IEEE, 2016.
[13] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad. Multiagent reinforcement learning for integrated

network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto. IEEE Transactions on Intelligent Transportation Systems, 14(3):1140-1150, 2013.
[14] W. Genders and S. Razavi. Using a deep reinforcement learning agent for traffic signal control. arXiv preprint arXiv:1611.01142, 2016.
[15] B. Ghazanfari and N. Mozayani. Enhancing nash q-learning and team q-learning mechanisms by using bottlenecks. Journal of Intelligent \& Fuzzy Systems, 26(6):2771-2783, 2014.
[16] B. Ghazanfari and N. Mozayani. Extracting bottlenecks for reinforcement learning agent by holonic concept clustering and attentional functions. Expert Systems with Applications, 54:61-77, 2016.
[17] D. Kingma and J. Ba. Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980, 2014.
[18] D. Krajzewicz, J. Erdmann, M. Behrisch, and L. Bieker. Recent development and applications of sumo-simulation of urban mobility. International Journal On Advances in Systems and Measurements, 5(3\&4), 2012.
[19] S. Lange and M. Riedmiller. Deep auto-encoder neural networks in reinforcement learning. In Neural Networks (IJCNN), The 2010 International Joint Conference on, pages 1-8. IEEE, 2010.
[20] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11):2278-2324, 1998.
[21] L. Li, Y. Lv, and F.-Y. Wang. Traffic signal timing via deep reinforcement learning. IEEE/CAA Journal of Automatica Sinica, 3(3):247-254, 2016.
[22] L. Li and D. Wen. Parallel systems for traffic control: A rethinking. IEEE Transactions on Intelligent Transportation Systems, 17(4):1179-1182, 2016.
[23] L. Li, D. Wen, and D. Yao. A survey of traffic control with vehicular communications. IEEE Transactions on Intelligent Transportation Systems, 15(1):425-432, 2014.
[24] L.-J. Lin. Reinforcement learning for robots using neural networks. PhD thesis, Fujitsu Laboratories Ltd, 1993.
[25] V. Mnih, A. P. Badia, M. Mirza, A. Graves, T. P. Lillicrap, T. Harley, D. Silver, and K. Kavukcuoglu. Asynchronous methods for deep reinforcement learning. In International Conference on Machine Learning, 2016.
[26] V. Mnih, K. Kavukcuoglu, D. Silver, A. Graves, I. Antonoglou, D. Wierstra, and M. Riedmiller. Playing atari with deep reinforcement learning. arXiv preprint arXiv:1312.5602, 2013.
[27] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski, et al. Human-level control through deep reinforcement learning. Nature, 518(7540):529-533, 2015.
[28] S. S. Mousavi, B. Ghazanfari, N. Mozayani, and M. R. Jahed-Motlagh. Automatic abstraction controller in reinforcement learning agent via automata. Applied Soft Computing, 25:118-128, 2014.
[29] S. S. Mousavi, M. Schukat, and E. Howley. Deep reinforcement learning: An overview. Intelligent Systems Conference, 2016.
[30] L. Prashanth and S. Bhatnagar. Reinforcement learning with function approximation for traffic signal control. IEEE Transactions on Intelligent Transportation Systems, 12(2):412-421, 2011.
[31] S. Ritcher. Traffic light scheduling using policy-gradient reinforcement learning. In The International Conference on Automated Planning and Scheduling., ICAPS, 2007.
[32] J. Schulman, N. Heess, T. Weber, and P. Abbeel. Gradient estimation using stochastic computation graphs. In Advances in Neural Information Processing Systems, pages 3528-3536, 2015.
[33] D. Silver, A. Huang, C. J. Maddison, A. Guez, L. Sifre, G. Van Den Driessche, J. Schrittwieser, I. Antonoglou, V. Panneershelvam, M. Lanctot, et al. Mastering the game of go with deep neural networks and tree search. Nature, 529(7587):484-489, 2016.
[34] R. S. Sutton and A. G. Barto. Introduction to Reinforcement Learning. MIT Press, 1998.
[35] R. S. Sutton, D. A. McAllester, S. P. Singh, Y. Mansour, et al. Policy gradient methods for reinforcement learning with function approximation. In NIPS, volume 99, pages 1057-1063, 1999.
[36] T. L. Thorpe and C. W. Anderson. Traffic light control using sarsa with three state representations. Technical report, Citeseer, 1996.
[37] J. N. Tsitsiklis, B. Van Roy, et al. An analysis of temporal-difference learning with function approximation. IEEE transactions on automatic control, 42(5):674-690, 1997.
[38] E. Van der Pol and F. A. Oliehoek. Coordinated deep reinforcement learners for traffic light control. In NIPS'16 Workshop on Learning, Inference and Control of Multi-Agent Systems, 2016.
[39] M. Wiering et al. Multi-agent reinforcement learning for traffic light control. In ICML, pages 1151-1158, 2000.
[40] D. Wierstra, A. Förster, J. Peters, and J. Schmidhuber. Recurrent policy gradients. Logic Journal of IGPL, 18(5):620-634, 2010.
[41] R. J. Williams. Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine learning, 8(3-4):229-256, 1992.
[42] X. Xu, L. Zuo, and Z. Huang. Reinforcement learning algorithms with function approximation: Recent advances and applications. Information Sciences, 261:1-31, 2014.
