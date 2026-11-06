# An Open-Source Framework for Adaptive Traffic Signal Control 

Wade Genders and Saiedeh Razavi


#### Abstract

Sub-optimal control policies in transportation systems negatively impact mobility, the environment and human health. Developing optimal transportation control systems at the appropriate scale can be difficult as cities' transportation systems can be large, complex and stochastic. Intersection traffic signal controllers are an important element of modern transportation infrastructure where sub-optimal control policies can incur high costs to many users. Many adaptive traffic signal controllers have been proposed by the community but research is lacking regarding their relative performance difference - which adaptive traffic signal controller is best remains an open question. This research contributes a framework for developing and evaluating different adaptive traffic signal controller models in simulation - both learning and non-learning - and demonstrates its capabilities. The framework is used to first, investigate the performance variance of the modelled adaptive traffic signal controllers with respect to their hyperparameters and second, analyze the performance differences between controllers with optimal hyperparameters. The proposed framework contains implementations of some of the most popular adaptive traffic signal controllers from the literature; Webster's, Max-pressure and Self-Organizing Traffic Lights, along with deep Q-network and deep deterministic policy gradient reinforcement learning controllers. This framework will aid researchers by accelerating their work from a common starting point, allowing them to generate results faster with less effort. All framework source code is available at https://github.com/docwza/sumolights.


Index Terms-traffic signal control, adaptive traffic signal control, intelligent transportation systems, reinforcement learning, neural networks.

## I. Introduction

CITIES rely on road infrastructure for transporting individuals, goods and services. Sub-optimal control policies incur environmental, human mobility and health costs. Studies observe vehicles consume a significant amount of fuel accelerating, decelerating or idling at intersections [1]. Land transportation emissions are estimated to be responsible for one third of all mortality from fine particulate matter pollution in North America [2]. Globally, over three million deaths are attributed to air pollution per year [3]. In 2017, residents of three of the United States' biggest cities, Los Angeles, New

[^0]York and San Francisco, spent between three and four days on average delayed in congestion over the year, respectively costing 19, 33 and 10 billion USD from fuel and individual time waste [4]. It is paramount to ensure transportation systems are optimal to minimize these costs.

Automated control systems are used in many aspects of transportation systems. Intelligent transportation systems seek to develop optimal solutions in transportation using intelligence. Intersection traffic signal controllers are an important element of many cities' transportation infrastructure where sub-optimal solutions can contribute high costs. Traditionally, traffic signal controllers have functioned using primitive logic which can be improved. Adaptive traffic signal controllers can improve upon traditional traffic signal controllers by conditioning their control on current traffic conditions.

Traffic microsimulators such as SUMO [5], Paramics, VIS-SUM and AIMSUM have become popular tools for developing and testing adaptive traffic signal controllers before field deployment. However, researchers interested in studying adaptive traffic signal controllers are often burdened with developing their own adaptive traffic signal control implementations de novo. This research contributes an adaptive traffic signal control framework, including Webster's, Max-pressure, Selforganizing traffic lights (SOTL), deep Q-network (DQN) and deep deterministic policy gradient (DDPG) implementations for the freely available SUMO traffic microsimulator to aid researchers in their work. The framework's capabilities are demonstrated by studying the effect of optimizing traffic signal controllers hyperparameters and comparing optimized adaptive traffic signal controllers relative performance.

## II. Background

## A. Traffic Signal Control

An intersection is composed of traffic movements or ways that a vehicle can traverse the intersection beginning from an incoming lane to an outgoing lane. Traffic signal controllers use phases, combinations of coloured lights that indicate when specific movements are allowed, to control vehicles at the intersection.

Fundamentally, a traffic signal control policy can be decoupled into two sequential decisions at any given time; what should the next phase be and for how long in duration? A variety of models have been proposed as policies. The simplest and most popular traffic signal controller determines the next phase by displaying the phases in an ordered sequence known as a cycle, where each phase in the cycle has a fixed, potentially unique, duration - this is known as a fixed-time, cycle-based traffic signal controller. Although simple, fixedtime, cycle-based traffic signal controllers are ubiquitous in
transportation networks because they are predictable, stable and effective, as traffic demands exhibit reliable patterns over regular periods (i.e., times of the day, days of the week). However, as ubiquitous as the fixed-time controller is, researchers have long sought to develop improved traffic signal controllers which can adapt to changing traffic conditions.

Actuated traffic signal controllers use sensors and boolean logic to create dynamic phase durations. Adaptive traffic signal controllers are capable of acyclic phase sequences and dynamic phase durations to adapt to changing intersection traffic conditions. Adaptive controllers attempt to achieve higher performance at the expense of complexity, cost and reliability. Various techniques have been proposed as the foundation for adaptive traffic signal controllers, from analytic mathematical solutions, heuristics and machine learning.

## B. Literature Review

Developing an adaptive traffic signal control ultimately requires some type of optimization technique. For decades researchers have proposed adaptive traffic signal controllers based on a variety of techniques such as evolutionary algorithms [6], [7], [8], [9], [10], [11] and heuristics such as pressure [12], [13], [14], immunity [15], [16] and self-organization [17], [18], [19]. Additionally, many comprehensive adaptive traffic signal control systems have been proposed such as OPAC [20], SCATS [21], RHODES [22] and ACS-Lite [23].

Reinforcement learning has been demonstrated to be an effective method for developing adaptive traffic signal controllers in simulation [6], [24], [25], [26], [27], [28]. Recently, deep reinforcement learning has been used for adaptive traffic signal control with varying degrees of success [29], [30], [31], [32], [33], [34], [35], [36], [37], [38], [39]. A comprehensive review of reinforcement learning adaptive traffic signal controllers is presented in Table I

Readers interested in additional adaptive traffic signal control research can consult extensive review articles [40], [41], [42], [43], [44].

Although ample research exists proposing novel adaptive traffic signal controllers, it can be arduous to compare between previously proposed ideas. Developing adaptive traffic signal controllers can be challenging as many of them require defining many hyperparameters. The authors seek to address this problem by contributing an adaptive traffic signal control framework to address these problems and aid in their research.

## C. Contribution

The authors' work contributes in the following areas:

- Diverse Adaptive Traffic Signal Controller Implementations: The proposed framework contributes adaptive traffic signal controllers based on a variety of paradigms, the broadest being non-learning (e.g., Webster's, SOTL, Max-pressure) and learning (e.g., DQN and DDPG). The diversity of adaptive traffic signal controllers allows researchers to experiment at their leisure without investing time developing their own implementations.
- Scalable, Optimized: The proposed framework is optimized for use with parallel computation techniques leveraging modern multicore computer architecture. This feature significantly reduces the compute time of learningbased adaptive traffic signal controllers and the generation of results for all controllers. By making the framework computationally efficient, the search for optimal hyperparameters is tractable with modest hardware (e.g., 8 core CPU). The framework was designed to scale to develop adaptive controllers for any SUMO network.

All source code used in this manuscript can be retrieved from https://github.com/docwza/sumolights.

## III. Traffic Signal Controllers

Before describing each traffic signal controller in detail, elements common to all are detailed. All of the included traffic signal controllers share the following; a set of intersection lanes $L$, decomposed into incoming $L_{\text {inc }}$ and outgoing lanes $L_{\text {out }}$ and a set of green phases $P$. The set of incoming lanes with green movements in phase $p \in P$ is denoted as $L_{p, \text { inc }}$ and their outgoing lanes as $L_{p, \text { out }}$.

## A. Non-Learning Traffic Signal Controllers

1) Uniform: A simple cycle-based, uniform phase duration traffic signal controller is included for use as a base-line comparison to the other controllers. The uniform controller's only hyperparameter is the green duration $u$, which defines the same duration for all green phases; the next phase is determined by a cycle.
2) Websters: Webster's method develops a cycle-based, fixed phase length traffic signal controller using phase flow data [53]. The authors propose an adaptive Webster's traffic signal controller by collecting data for a time interval $W$ in duration and then using Webster's method to calculate the cycle and green phase durations for the next $W$ time interval. This adaptive Webster's essentially uses the most recent $W$ interval to collect data and assumes the traffic demand will be approximately the same during the next $W$ interval. The selection of $W$ is important and exhibits various trade-offs, smaller values allow for more frequent adaptations to changing traffic demands at the risk of instability while larger values adapt less frequently but allow for increased stability. Pseudocode for the Webster's traffic signal controller is presented in Algorithm 1.

In Algorithm 1, $F$ represents the set of phase flows collected over the most recent $W$ interval and $R$ represents the total cycle lost time. In addition to the time interval hyperparameter $W$, the adaptive Webster's algorithm also has hyperparameters defining a minimum cycle duration $c_{\text {min }}$, maximum cycle duration $c_{\text {max }}$ and lane saturation flow rate $s$.
3) Max-pressure: The Max-pressure algorithm develops an acyclic, dynamic phase length traffic signal controller. The Max-pressure algorithm models vehicles in lanes as a substance in a pipe and enacts control in a manner which attempts to maximize the relief of pressure between incoming

TABLE I
Adaptive Traffic Signal Control related work.
| Research | Network | Intersections | Multi-agent | RL | Function Approximation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [45] | Grid | 15 | Max-plus | Model-based | N/A |
| [27] | Grid, Corridor | <10 | None | Q-learning | Linear |
| 46 | Springfield, USA | 20 | Max-plus | Q-learning | N/A |
| 28 | Toronto, Canada | 59 | Game Theory | Q-learning | Tabular |
| 47 | N/A | 50 | Holonic | Q-learning | N/A |
| 48 | Grid | 22 | Reward Sharing | Q-learning | Bayesian |
| 49 | Grid | 100 | Regional | Q-learning | Linear |
| [50] | Barcelona, Spain | 43 | Centralized | DDPG | DNN ${ }^{1}$ |
| 33 | Tehran, Iran | 50 | None | Actor-Critic | RBF, ${ }^{2}$ Tile Coding |
| [51] | Changsha, China | 96 | Reward sharing | Q-learning | Linear |
| [52] | Luxembourg City | 195 | None | DDPG | DNN |


```
Algorithm 1 Webster's Algorithm
    procedure Webster \(\left(c_{\text {min }}, c_{\text {max }}, s, F, R\right)\)
        #compute critical lanes for each phase
        \(Y=\left\{\max \left(\left\{\frac{F_{l}}{s}\right.\right.\right.\) for \(l\) in \(\left.\left.L_{p, \text { inc }}\right\}\right)\) for \(p\) in \(\left.P\right\}\)
        #compute cycle length
        \(C=\frac{(1.5 * R)+5}{1.0-\sum Y}\)
        if \(C<c_{\text {min }}\) then
            \(C=c_{\text {min }}\)
        else if \(C>c_{\text {max }}\) then
            \(C=c_{\text {max }}\)
        end if
        \(G=C-R\)
        #allocate green time proportional to flow
        return \(C,\left\{G \frac{y}{\sum Y}\right.\) for \(y\) in \(\left.Y\right\}\)
    end procedure
```

and outgoing lanes [13]. For a given green phase $p$, the pressure is defined in (1).

$$
\operatorname{Pressure}(p)=\sum_{l \in L_{p, \text { inc }}}\left|V_{l}\right|-\sum_{l \in L_{p, \text { out }}}\left|V_{l}\right|
$$

Where $L_{p, \text { inc }}$ represents the set of incoming lanes with green movements in phase $p$ and $L_{p, \text { out }}$ represents the set of outgoing lanes from all incoming lanes in $L_{p, i n c}$.

Pseudo-code for the Max-pressure traffic signal controller is presented in Algorithm 2

```
Algorithm 2 Max-pressure Algorithm
    procedure Maxpressure \(\left(g_{\text {min }}, t_{p}, P\right)\)
        if \(t_{p}<g_{\text {min }}\) then
            \(t_{p}=t_{p}+1\)
        else
            \(t_{p}=0\)
            #next phase has largest pressure
            return \(\operatorname{argmax}(\{\operatorname{Pressure}(p)\) for \(p\) in \(P\})\)
        end if
    end procedure
```

In Algorithm 2, $t_{p}$ represents the time spent in the current phase. The Max-pressure algorithm requires a minimum green time hyperparameter $g_{\text {min }}$ which ensures a newly enacted phase has a minimum duration.
4) Self Organizing Traffic Lights: Self-organizing traffic lights (SOTL) [17], [18], [19] develop a cycle-based, dynamic phase length traffic signal controller based on self-organizing principles, where a "...self-organizing system would be one in which elements are designed to dynamically and autonomously solve a problem or perform a function at the system level." [18, p. 2].

Pseudo-code for the SOTL traffic signal controller is presented in Algorithm 3

```
Algorithm 3 SOTL Algorithm
    procedure \(\operatorname{SOTL}\left(t_{p}, g_{\text {min }}, \theta, \omega, \mu\right)\)
        #accumulate red phase vehicles time integral
        \(\kappa=\kappa+\sum_{l \in L_{i n c}-L_{p, i n c}}\left|V_{l}\right|\)
        if \(t_{p}>g_{\text {min }}\) then
            #vehicles approaching in current green phase
            \(\#<\omega\) distance of stop line
            \(n=\sum_{l \in L_{p, i n c}}\left|V_{l}\right|\)
            #only consider phase change if no platoon
            #or too large \(n>\mu\)
            if \(n>\mu\) or \(n==0\) then
                if \(\kappa>\theta\) then
                    \(\kappa=0\)
                    #next phase in cycle
                    \(i=i+1\)
                    return \(P_{i \bmod |P|}\)
                end if
            end if
        end if
    end procedure
```

The SOTL algorithm functions by changing lights according to a vehicle-time integral threshold $\theta$ constrained by a minimum green phase duration $g_{\text {min }}$. Additionally, small (i.e. $n<\mu$ ) vehicle platoons are kept together by preventing a phase change if sufficiently close (i.e., at a distance $<\omega$ ) to the stop line.
B. Learning Traffic Signal Controllers

Reinforcement learning uses the framework of Markov Decision Processes to solve goal-oriented, sequential decisionmaking problems by repeatedly acting in an environment.

At discrete points in time $t$, a reinforcement learning agent observes the environment state $s_{t}$ and then uses a policy $\pi$ to determine an action $a_{t}$. After implementing its selected action, the agent receives feedback from the environment in the form of a reward $r_{t}$ and observes a new environment state $s_{t+1}$. The reward quantifies how 'well' the agent is achieving its goal (e.g., score in a game, completed tasks). This process is repeated until a terminal state $s_{\text {terminal }}$ is reached, and then begins anew. The return $G_{t}=\sum_{k=0}^{k=T} \gamma^{k} r_{t+k}$ is the accumulation of rewards by the agent over some time horizon $T$, discounted by $\gamma \in[0,1)$. The agent seeks to maximize the expected return $\mathbb{E}\left[G_{t}\right]$ from each state $s_{t}$. The agent develops an optimal policy $\pi^{*}$ to maximize the return.

There are many techniques for an agent to learn the optimal policy, however, most of them rely on estimating value functions. Value functions are useful to estimate future rewards. State value functions $V^{\pi}(s)=\mathbb{E}\left[G_{t} \mid s_{t}=s\right]$ represent the expected return starting from state $s$ and following policy $\pi$. Action value functions $Q^{\pi}(s, a)=\mathbb{E}\left[G_{t} \mid s_{t}=s, a_{t}=a\right]$ represent the expected return starting from state $s$, taking action $a$ and following policy $\pi$. In practice, value functions are unknown and must be estimated using sampling and function approximation techniques. Parametric function approximation, such as neural networks, use a set of parameters $\theta$ to estimate an unknown function $f(x \mid \theta) \approx f(x)$. To develop accurate approximations, the function parameters must be developed with some optimization technique.

Experiences are tuples $e_{t}=\left(s_{t}, a_{t}, r_{t}, s_{t+1}\right)$ that represent an interaction between the agent and the environment at time $t$. A reinforcement learning agent interacts with its environment in trajectories or sequences of experiences $e_{t}, e_{t+1}, e_{t+2}, \ldots$. Trajectories begin in an initial state $s_{\text {init }}$ and end in a terminal state $s_{\text {terminal }}$. To accurately estimate value functions, experiences are used to optimize the parameters. If neural network function approximation is used, the parameters are optimized using experiences to perform gradient-based techniques and backpropagation [54], [55]. Additional technical details regarding the proposed reinforcement learning adaptive traffic signal controllers can be found in the Appendix.

To train reinforcement learning controllers for all intersections, a distributed acting, centralized learning architecture is developed [56], [57], [58]. Using parallel computing, multiple actors and learners are created, illustrated in Figure 1. Actors have their own instance of the traffic simulation and neural networks for all intersections. Learners are assigned a subset of all intersections, for each they have a neural network and an experience replay buffer $D$. Actors generate experiences $e_{t}$ for all intersections and send them to the appropriate learner. Learners only receive experiences for their assigned subset of intersections. The learner stores the experiences in an experience replay buffer, which is uniformly sampled for batches to optimize the neural network parameters. After computing parameter updates, learners send new parameters to all actors.

There are many benefits to this architecture, foremost being that it makes the problem feasible; because there are hundreds of agents, distributing computation across many actors and learners is necessary to decrease training time. Another benefit is experience diversity, granted by multiple environments and varied exploration rates.

## C. DQN

The proposed DQN traffic signal controller enacts control by choosing the next green phase without utilizing a phase cycle. This acyclic architecture is motivated by the observation that enacting phases in a repeating sequence may be contributing to sub-optimal control policy. After the DQN has selected the next phase, it is enacted for a fixed duration known as an action repeat $a_{\text {repeat }}$. After the phase has been enacted for the action repeat duration, a new phase is selected acyclically.

1) State: The proposed state observation for the DQN is a combination of the most recent green phase and the density and queue of incoming lanes at the intersection at time $t$. Assume each intersection has a set $L$ of incoming lanes and a set $P$ of green phases. The state space is then defined as $S \in\left(\mathbb{R}^{2|L|} \times \mathbb{B}^{|P|+1}\right)$. The density and queue of each lane are normalized to the range [0,1] by dividing by the lane's jam density $k_{j}$. The most recent phase is encoded as a onehot vector $\mathbb{B}^{|P|+1}$, where the plus one encodes the all-red clearance phase.
2) Action: The proposed action space for the DQN traffic signal controller is the next green phase. The DQN selects one action from a discrete set, in this model one of the many possible green phases $a_{t} \in P$. After a green phase has been selected, it is enacted for a duration equal to the action repeat $a_{\text {repeat }}$.
3) Reward: The reward used to train the DQN traffic signal controller is a function of vehicle delay. Delay $d$ is the difference in time between a vehicle's free-flow travel time and actual travel time. Specifically, the reward is the negative sum of all vehicles' delay at the intersection, defined in (2):

$$
r_{t}=-\sum_{v \in V} d_{t}^{v}
$$

Where $V$ is the set of all vehicles on incoming lanes at the intersection, and $d_{v}^{t}$ is the delay of vehicle $v$ at time $t$. Defined in this way, the reward is a punishment, with the agent's goal to minimize the amount of punishment it receives. Each intersection saves the reward with the largest magnitude experienced to perform minimum reward normalization $\frac{r_{t}}{\left|r_{\text {min }}\right|}$ to scale the reward to the range [-1, 0] for stability.
4) Agent Architecture: The agent approximates the actionvalue $Q$ function with a deep artificial neural network. The action-value function $Q$ is two hidden layers of $3\left(\left|s_{t}\right|\right)$ fully connected neurons with exponential linear unit (ELU) activation functions and the output layer is $|P|$ neurons with linear activation functions. The $Q$ function's input is the local intersection state $s_{t}$. A visualization of the DQN is presented in Fig. 1

## D. DDPG Traffic Signal Controller

The proposed DDPG traffic signal controller implements a cycle with dynamic phase durations. This architecture is motivated by the observation that cycle-based policies can

![](https://cdn.mathpix.com/cropped/d483aa61-b02e-4be6-9f09-fe727a1940e4-05.jpg?height=664&width=1714&top_left_y=204&top_left_x=219)
Fig. 1. Adaptive traffic signal control DDPG and DQN neural network agents (left) and distributed acting, centralized learning architecture (right) composed of actors and learners. Each actor has one SUMO network as an environment and neural networks for all intersections. Each learner is assigned a subset of intersections at the beginning of training and is only responsible for computing parameter updates for their assigned intersections, effectively distributing the computation load for learning. However, learners distribute parameter updates to all actors.

maintain fairness and ensure a minimum quality of service between all intersection users. Once the next green phase has been determined using the cycle, the policy $\pi$ is used to select its duration. Explicitly, the reinforcement learning agent is learning how long in duration to make the next green phase in the cycle to maximize its return. Additionally, the cycle skips phases when no vehicles are present on incoming lanes.

1) Actor State: The proposed state observation for the actor is a combination of the current phase and the density and queue of incoming lanes at the intersection at time $t$. The state space is then defined as $S \in\left(\mathbb{R}^{2|L|} \times \mathbb{B}^{|P|+1}\right)$. The density and queue of each lane are normalized to the range [0, 1] by dividing by the lane's jam density $k_{j}$. The current phase is encoded as a one-hot vector $\mathbb{B}^{|P|+1}$, where the plus one encodes the all-red clearance phase.
2) Critic State: The proposed state observation for the critic combines the state $s_{t}$ and the actor's action $a_{t}$, depicted in Figure 1
3) Action: The proposed action space for the adaptive traffic signal controller is the duration of the next green phase in seconds. The action controls the duration of the next phase; there is no agency over what the next phase is, only on how long it will last. The DDPG algorithm produces a continuous output, a real number over some range $a_{t} \in \mathbb{R}$. Since the DDPG algorithm outputs a real number and the phase duration is defined in intervals of seconds, the output is rounded to the nearest integer. In practice, phase durations are bounded by minimum time $g_{\text {min }}$ and a maximum time $g_{\text {max }}$ hyperparameters to ensure a minimum quality of service for all users. Therefore the agent selects an action $\left\{a_{t} \in \mathbb{Z} \mid g_{\text {min }} \leq a_{t} \leq g_{\text {max }}\right\}$ as the next phase duration.
4) Reward: The reward used to train the DDPG traffic signal controller is the same delay reward used by the DQN traffic signal controller defined in (2).
5) Agent Architecture: The agent approximates the policy $\pi$ and action-value $Q$ function with deep artificial neural networks. The policy function is two hidden layers of $3\left|s_{t}\right|$ fully connected neurons, each with batch normalization and ELU activation functions, and the output layer is one neuron with a hyperbolic tangent activation function. The action-value function $Q$ is two hidden layers of $3\left(\left|s_{t}\right|+\left|a_{t}\right|\right)$ fully connected neurons with batch normalization and ELU activation functions and the output layer is one neuron with a linear activation function. The policy's input is the intersection's local traffic state $s_{t}$ and the action-value function's input is the local state concatenated with the local action $s_{t}+a_{t}$. The action-value $Q$ function also uses a $L_{2}$ weight regularization of $\lambda=0.01$.

By deep reinforcement learning standards the networks used are not that deep, however, their architecture is selected for simplicity and they can easily be modified within the framework. Simple deep neural networks were also implemented to allow for future scalability, as the proposed framework can be deployed to any SUMO network - to reduce the computational load the default networks are simple.

## IV. Experiments

## A. Hyperparameter Optimization

To demonstrate the capabilities of the proposed framework, experiments are conducted on optimizing adaptive traffic signal control hyperparameters. The framework is for use with the SUMO traffic microsimulator [5], which was used to evaluate the developed adaptive traffic signal controllers. Understanding how sensitive any specific adaptive traffic signal controller's performance is to changes in hyperparameters is important to instill confidence that the solution is robust. Determining optimal hyperparameters is necessary to ensure a balanced comparison between adaptive traffic signal control methods.

![](https://cdn.mathpix.com/cropped/d483aa61-b02e-4be6-9f09-fe727a1940e4-06.jpg?height=453&width=806&top_left_y=193&top_left_x=165)
Fig. 2. Two intersection SUMO network used for hyperparameter experiments. In addition to this two intersection network, a single, isolated intersection is also included with the framework.

Using the hyperparameter optimization script included in the framework, a grid search is performed with the implemented controllers' hyperparameters on a two intersection network, shown in Fig. 2 under a simulated three hour dynamic traffic demand scenario. The results for each traffic signal controller are displayed in Fig. 3 and collectively in Fig. 4

As can be observed in Fig. 3 and Fig. 4 the choice of hyperparameter significantly impacts the performance of the given traffic signal controller. As a general trend observed in Fig. 3, methods with larger numbers of hyperparameters (e.g., SOTL, DDPG, DQN) exhibit greater performance variance than methods with fewer hyperparameters (e.g., Maxpressure). Directly comparing methods in Fig. 4 demonstrates non-learning adaptive traffic signal control methods (e.g., Max-pressure, Webster's) robustness to hyperparameter values and high performance (i.e., lowest travel time). Learning-based methods exhibit higher variance with changes in hyperparameters, DQN more so than DDPG. In the following section, the best hyperparameters for each adaptive traffic signal controller will be used to further investigate and compare performance.

## B. Optimized Adaptive Traffic Signal Controllers

Using the optimized hyperparameters all traffic signal controllers are subjected to an additional 32 simulations with random seeds to estimate their performance, quantified using network travel time, individual intersection queue and delay measures of effectiveness (MoE). Results are presented in Fig. 5 and Fig. 6.

Observing the travel time boxplots in Fig. 5, the SOTL controller produces the worst results, exhibiting a mean travel time almost twice the next closest method and with many significant outliers. The Max-pressure algorithm achieves the best performance, with the lowest mean and median along with the lowest standard deviation. The DQN, DDPG, Uniform and Webster's controllers achieve approximately equal performance, however, the DQN controller has significant outliers, indicating some vehicles experience much longer travel times than most.

Each intersection's queue and delay MoE with respect to each adaptive traffic signal controller is presented in Fig. 6. The results are consistent with previous observations from the hyperparameter search and travel time data, however, the reader's attention is directed to comparing the performance of DQN and DDPG in Fig. 6. The DQN controller performs poorly (i.e., high queues and delay) at the beginning and end of the simulation when traffic demand is low. However, at the demand peak, the DQN controller performs just as well, if not a little better, than every method except the Max-pressure controller. Simultaneously considering the DDPG controller, the performance is opposite the DQN controller. The DDPG controller achieves relatively low queues and delay at the beginning and end of the simulation and then is bested by the DQN controller in the middle of the simulation when the demand peaks. This performance difference can potentially be understood by considering the difference between the DQN and DDPG controllers. The DQN's ability to select the next phase acyclically under high traffic demand may allow it to reduce queues and delay more than the cycle constrained DDPG controller. However, it is curious that under low demands the DQN controller performance suffers when it should be relatively simple to develop the optimal policy. The DQN controller may be overfitting to the periods in the environment when the magnitude of the rewards are large (i.e., in the middle of the simulation when the demand peaks) and converging to a policy that doesn't generalize well to the environment when the traffic demand is low. The author's present these findings to reader's and suggest future research investigate this and other issues to understand the performance difference between reinforcement learning traffic signal controllers. Understanding the advantages and disadvantages of a variety of controllers can provide insight into developing future improvements.

## V. Conclusion \& Future Work

Learning and non-learning adaptive traffic signal controllers have been developed within an optimized framework for the traffic microsimulator SUMO for use by the research community. The proposed framework's capabilities were demonstrated by studying adaptive traffic signal control algorithm's sensitivity to hyperparameters, which was found to be sensitive with hyperparameter rich controllers (i.e., learning) and relatively insensitive with hyperparameter sparse controllers (i.e., heuristics). Poor hyperparameters can drastically alter the performance of an adaptive traffic signal controller, leading researchers to erroneous conclusions about an adaptive traffic signal controller's performance. This research provides evidence that dozens or hundreds of hyperparameter configurations may have to be tested before selecting the optimal one.

Using the optimized hyperparamters, each adaptive controller's performance was estimated and the Max-pressure controller was found to achieve the best performance, yielding the lowest travel times, queues and delay. This manuscript's research provides evidence that heuristics can offer powerful solutions even compared to complex deep-learning methods. This is not to suggest that this is definitively the case in all environments and circumstances. The authors' hypothesize that learning-based controllers can be further developed to offer

![](https://cdn.mathpix.com/cropped/d483aa61-b02e-4be6-9f09-fe727a1940e4-07.jpg?height=836&width=1525&top_left_y=191&top_left_x=292)
Fig. 3. Individual hyperparameter results for each traffic signal controller. Travel time is used as a measure of effectiveness and is estimated for each hyperparameter from eight simulations with random seeds in units of seconds ( $s$ ). The coloured dots gradient from green (best) to red (worst) orders the hyperparameters by the sum of the travel time mean and standard deviation. Note differing scales between graph axes making direct visual comparison biased.

![](https://cdn.mathpix.com/cropped/d483aa61-b02e-4be6-9f09-fe727a1940e4-07.jpg?height=868&width=1502&top_left_y=1203&top_left_x=303)
Fig. 4. Comparison of all traffic signal controller hyperparameter travel time performance. Note both vertical and horizontal axis limits have been clipped at 200 to improve readability.

improved performance that may yet best the non-learning, heuristic-based methods detailed in this research. Promising extensions that have improved reinforcement learning in other applications and may do the same for adaptive traffic signal control include richer function approximators [59], [60], [61] and reinforcement learning algorithms [62], [63], [64].

The authors intend for the framework to grow, with the addition of more adaptive traffic signal controllers and features. In its current state, the framework can already aid adaptive traffic signal control researchers rapidly experiment on a SUMO network of their choice. Acknowledging the importance of optimizing our transportation systems, the authors hope this research helps others solve practical problems.

![](https://cdn.mathpix.com/cropped/d483aa61-b02e-4be6-9f09-fe727a1940e4-08.jpg?height=838&width=1480&top_left_y=189&top_left_x=314)
Fig. 5. Boxplots depicting the distribution of travel times for each traffic signal controller. The solid white line represents the median, solid coloured box the interquartile range (IQR) (i.e., from first (Q1) to third quartile (Q3)), solid coloured lines the Q1-1.5IQR and Q3+1.5IQR and coloured crosses the outliers.

![](https://cdn.mathpix.com/cropped/d483aa61-b02e-4be6-9f09-fe727a1940e4-08.jpg?height=883&width=1465&top_left_y=1171&top_left_x=324)
Fig. 6. Comparison of traffic signal controller individual intersection queue and delay measure of effectiveness in units of vehicles (veh) and seconds $(s)$. Solid coloured lines represent the mean and shaded areas represent the 95\% confidence interval. SOTL has been omitted to improve readability since its Queue and Delay values are exclusively outside the graph range.

Appendix A DQN

Deep Q-Networks [65] combine Q-learning and deep neural networks to produce autonomous agents capable of solving complex tasks in high-dimensional environments. Q-learning [66] is a model-free, off-policy, value-based temporal difference [67] reinforcement learning algorithm which can be used to develop an optimal discrete action space policy for a given problem. Like other temporal difference algorithms, Q-learning uses bootstrapping [68] (i.e., using an estimate to improve future estimates) to develop an action-value function $Q(s, a)$ which can estimate the expected return of taking action $a$ in state $s$ and acting optimally thereafter. If the $Q$ function can be estimated accurately it can be used to derive the optimal policy $\pi^{*}=\operatorname{argmax}_{a} Q(s, a)$. In DQN the $Q$ function is approximated with a deep neural network. The DQN algorithm
utilizes two techniques to ensure stable development of the $Q$ function with DNN function approximation - a target network and experience replay. Two parameter sets are used when training a DQN, online $\theta$ and target $\theta^{\prime}$. The target parameters $\theta^{\prime}$ are used to stabilize the return estimates when performing updates to the neural network and are periodically changed to the online parameters $\theta^{\prime}=\theta$ at a fixed interval. The experience replay is a buffer which stores the most recent $D$ experience tuples to create a slowly changing dataset. The experience replay is uniformly sampled from for experience batches to update the $Q$ function online parameters $\theta$.

Training a deep neural network requires a loss function, which is used to determine how to change the parameters to achieve better approximations of the training data. Reinforcement learning develops value functions (e.g., neural networks) using experiences from the environment.

The DQN's loss function is the gradient of the mean squared error of the return $G_{t}$ target $y_{t}$ and the prediction, defined in (3).

$$
\begin{aligned}
y_{t} & =r_{t}+\gamma Q\left(s_{t+1}, \operatorname{argmax}_{a} Q\left(s_{t+1}, a \mid \theta^{\prime}\right) \mid \theta^{\prime}\right) \\
L_{\mathrm{DQN}}(\theta) & =\left(y_{t}-Q\left(s_{t}, a_{t} \mid \theta\right)\right)^{2}
\end{aligned}
$$

## Appendix B <br> DDPG

Deep deterministic policy gradients [69] are an extension of DQN to continuous action spaces. Similiar to Q-learning, DDPG is a model-free, off-policy reinforcement learning algorithm. The DDPG algorithm is an example of actor-critic learning, as it develops a policy function $\pi(s \mid \phi)$ (i.e., actor) using an action-value function $Q(s, a \mid \theta)$ (i.e., critic). The actor interacts with the environment and modifies its behaviour based on feedback from the critic.

The DDPG critic's loss function is the gradient of the mean squared error of the return $G_{t}$ target $y_{t}$ and the prediction, defined in (4).

$$
\begin{aligned}
y_{t} & =r_{t}+\gamma Q\left(s_{t+1}, \pi\left(s_{t+1} \mid \phi^{\prime}\right) \mid \theta^{\prime}\right) \\
L_{\text {Critic }}(\theta) & =\left(y_{t}-Q\left(s_{t}, a_{t} \mid \theta\right)\right)^{2}
\end{aligned}
$$

The DDPG actor's loss function is the sampled policy gradient, defined in (5).

$$
L_{\text {Actor }}(\theta)=\nabla_{\theta} Q\left(s_{t}, \pi\left(s_{t} \mid \phi\right) \mid \theta\right)
$$

Like DQN, DDPG uses two sets of parameters, online $\theta$ and target $\theta^{\prime}$, and experience replay [70] to reduce instability during training. DDPG performs updates on the parameters for both the actor and critic by uniformly sampling batches of experiences from the replay. The target parameters are slowly updated towards the online parameters according to $\theta^{\prime}=(1-$ $\tau) \theta^{\prime}+(\tau) \theta$ after every batch update.

## Appendix C <br> Technical

Software used include SUMO 1.2.0 [5], Tensorflow 1.13 [71], SciPy [72] and public code [73]. The neural network parameters were initialized with He [74] and optimized using Adam [75].

To ensure intersection safety, two second yellow change and three second all-red clearance phases were inserted between all green phase transitions. For the DQN and DDPG traffic signal controllers, if no vehicles are present at the intersection, the phase defaults to all-red, which is considered a terminal state $s_{\text {terminal }}$. Each intersection's state observation is bounded by 150 m (i.e., the queue and density are calculated from vehicles up to a maximum of 150 m from the intersection stop line).

## Acknowledgments

This research was enabled in part by support in the form of computing resources provided by SHARCNET (www. sharcnet.ca), their McMaster University staff and Compute Canada (www.computecanada.ca).

## References

[1] L. Wu, Y. Ci, J. Chu, and H. Zhang, "The influence of intersections on fuel consumption in urban arterial road traffic: a single vehicle test in harbin, china," PloS one, vol. 10, no. 9, 2015.
[2] R. A. Silva, Z. Adelman, M. M. Fry, and J. J. West, "The impact of individual anthropogenic emissions sectors on the global burden of human mortality due to ambient air pollution," Environmental health perspectives, vol. 124, no. 11, p. 1776, 2016.
[3] World Health Organization et al., "Ambient air pollution: A global assessment of exposure and burden of disease," 2016.
[4] G. Cookson, "INRIX global traffic scorecard," INRIX, Tech. Rep., 2018.
[5] D. Krajzewicz, J. Erdmann, M. Behrisch, and L. Bieker, "Recent development and applications of SUMO - Simulation of Urban MObility," International Journal On Advances in Systems and Measurements, vol. 5, no. 3\&4, pp. 128-138, December 2012.
[6] S. Mikami and Y. Kakazu, "Genetic reinforcement learning for cooperative traffic signal control," in Evolutionary Computation, 1994. IEEE World Congress on Computational Intelligence., Proceedings of the First IEEE Conference on. IEEE, 1994, pp. 223-228.
[7] J. Lee, B. Abdulhai, A. Shalaby, and E.-H. Chung, "Real-time optimization for adaptive traffic signal control using genetic algorithms," Journal of Intelligent Transportation Systems, vol. 9, no. 3, pp. 111-122, 2005.
[8] H. Prothmann, F. Rochner, S. Tomforde, J. Branke, C. Müller-Schloer, and H. Schmeck, "Organic control of traffic lights," in International Conference on Autonomic and Trusted Computing. Springer, 2008, pp. 219-233.
[9] L. Singh, S. Tripathi, and H. Arora, "Time optimization for traffic signal control using genetic algorithm," International Journal of Recent Trends in Engineering, vol. 2, no. 2, p. 4, 2009.
[10] E. Ricalde and W. Banzhaf, "Evolving adaptive traffic signal controllers for a real scenario using genetic programming with an epigenetic mechanism," in 2017 16th IEEE International Conference on Machine Learning and Applications (ICMLA). IEEE, 2017, pp. 897-902.
[11] X. Li and J.-Q. Sun, "Signal multiobjective optimization for urban traffic network," IEEE Transactions on Intelligent Transportation Systems, vol. 19, no. 11, pp. 3529-3537, 2018.
[12] T. Wongpiromsarn, T. Uthaicharoenpong, Y. Wang, E. Frazzoli, and D. Wang, "Distributed traffic signal control for maximum network throughput," in Intelligent Transportation Systems (ITSC), 2012 15th International IEEE Conference on. IEEE, 2012, pp. 588-595.
[13] P. Varaiya, "The max-pressure controller for arbitrary networks of signalized intersections," in Advances in Dynamic Network Modeling in Complex Transportation Systems. Springer, 2013, pp. 27-66.
[14] J. Gregoire, X. Qian, E. Frazzoli, A. De La Fortelle, and T. Wongpiromsarn, "Capacity-aware backpressure traffic signal control," IEEE Transactions on Control of Network Systems, vol. 2, no. 2, pp. 164- 173, 2015.
[15] S. Darmoul, S. Elkosantini, A. Louati, and L. B. Said, "Multi-agent immune networks to control interrupted flow at signalized intersections," Transportation Research Part C: Emerging Technologies, vol. 82, pp. 290-313, 2017.
[16] A. Louati, S. Darmoul, S. Elkosantini, and L. ben Said, "An artificial immune network to control interrupted flow at a signalized intersection," Information Sciences, vol. 433, pp. 70-95, 2018.
[17] C. Gershenson, "Self-organizing traffic lights," arXiv preprint nlin/0411066, 2004.

[18] S.-B. Cools, C. Gershenson, and B. DHooghe, "Self-organizing traffic lights: A realistic simulation," in Advances in applied self-organizing systems. Springer, 2013, pp. 45-55.
[19] S. Goel, S. F. Bush, and C. Gershenson, "Self-organization in traffic lights: Evolution of signal control with advances in sensors and communications," arXiv preprint arXiv:1708.07188, 2017.
[20] N. Gartner, "A demand-responsive strategy for traffic signal control," Transportation Research Record, vol. 906, pp. 75-81, 1983.
[21] P. Lowrie, "Scats, sydney co-ordinated adaptive traffic system: A traffic responsive method of controlling urban traffic," 1990.
[22] P. Mirchandani and L. Head, "A real-time traffic signal control system: architecture, algorithms, and analysis," Transportation Research Part C: Emerging Technologies, vol. 9, no. 6, pp. 415-432, 2001.
[23] F. Luyanda, D. Gettman, L. Head, S. Shelby, D. Bullock, and P. Mirchandani, "Acs-lite algorithmic architecture: applying adaptive control system technology to closed-loop traffic signal control systems," Transportation Research Record: Journal of the Transportation Research Board, no. 1856, pp. 175-184, 2003.
[24] T. L. Thorpe and C. W. Anderson, "Traffic light control using sarsa with three state representations," Citeseer, Tech. Rep., 1996.
[25] E. Bingham, "Reinforcement learning in neurofuzzy traffic signal control," European Journal of Operational Research, vol. 131, no. 2, pp. 232-241, 2001.
[26] B. Abdulhai, R. Pringle, and G. J. Karakoulas, "Reinforcement learning for true adaptive traffic signal control," Journal of Transportation Engineering, vol. 129, no. 3, pp. 278-285, 2003.
[27] L. Prashanth and S. Bhatnagar, "Reinforcement learning with function approximation for traffic signal control," IEEE Transactions on Intelligent Transportation Systems, vol. 12, no. 2, pp. 412-421, 2011.
[28] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Multiagent reinforcement learning for integrated network of adaptive traffic signal controllers (marlin-atsc): methodology and large-scale application on downtown toronto," IEEE Transactions on Intelligent Transportation Systems, vol. 14, no. 3, pp. 1140-1150, 2013.
[29] T. Rijken, "Deeplight: Deep reinforcement learning for signalised traffic control," Ph.D. dissertation, Masters Thesis. University College London, 2015.
[30] E. van der Pol, "Deep reinforcement learning for coordination in traffic light control," Ph.D. dissertation, Masters Thesis. University of Amsterdam, 2016.
[31] L. Li, Y. Lv, and F.-Y. Wang, "Traffic signal timing via deep reinforcement learning," IEEE/CAA Journal of Automatica Sinica, vol. 3, no. 3, pp. 247-254, 2016.
[32] W. Genders and S. Razavi, "Using a deep reinforcement learning agent for traffic signal control," arXiv preprint arXiv:1611.01142, 2016, https: //arxiv.org/abs/1611.01142
[33] M. Aslani, M. S. Mesgari, and M. Wiering, "Adaptive traffic signal control with actor-critic methods in a real-world traffic network with different traffic disruption events," Transportation Research Part C: Emerging Technologies, vol. 85, pp. 732-752, 2017.
[34] S. S. Mousavi, M. Schukat, P. Corcoran, and E. Howley, "Traffic light control using deep policy-gradient and value-function based reinforcement learning," arXiv preprint arXiv:1704.08883, 2017.
[35] X. Liang, X. Du, G. Wang, and Z. Han, "Deep reinforcement learning for traffic light control in vehicular networks," arXiv preprint arXiv:1803.11115, 2018.
[36] -, "A deep reinforcement learning network for traffic light cycle control," IEEE Transactions on Vehicular Technology, vol. 68, no. 2, pp. 1243-1253, 2019.
[37] S. Wang, X. Xie, K. Huang, J. Zeng, and Z. Cai, "Deep reinforcement learning-based traffic signal control using high-resolution event-based data," Entropy, vol. 21, no. 8, p. 744, 2019.
[38] W. Genders and S. Razavi, "Asynchronous n-step q-learning adaptive traffic signal control," Journal of Intelligent Transportation Systems, vol. 23, no. 4, pp. 319-331, 2019.
[39] T. Chu, J. Wang, L. Codecà, and Z. Li, "Multi-agent deep reinforcement learning for large-scale traffic signal control," IEEE Transactions on Intelligent Transportation Systems, 2019.
[40] A. Stevanovic, Adaptive traffic control systems: domestic and foreign state of practice, 2010, no. Project 20-5 (Topic 40-03).
[41] S. El-Tantawy, B. Abdulhai, and H. Abdelgawad, "Design of reinforcement learning parameters for seamless application of adaptive traffic signal control," Journal of Intelligent Transportation Systems, vol. 18, no. 3, pp. 227-245, 2014.
[42] S. Araghi, A. Khosravi, and D. Creighton, "A review on computational intelligence methods for controlling traffic signal timing," Expert systems with applications, vol. 42, no. 3, pp. 1538-1550, 2015.
[43] P. Mannion, J. Duggan, and E. Howley, "An experimental review of reinforcement learning algorithms for adaptive traffic signal control," in Autonomic Road Transport Support Systems. Springer, 2016, pp. 47-66.
[44] K.-L. A. Yau, J. Qadir, H. L. Khoo, M. H. Ling, and P. Komisarczuk, "A survey on reinforcement learning models and algorithms for traffic signal control," ACM Computing Surveys (CSUR), vol. 50, no. 3, p. 34, 2017.
[45] L. Kuyer, S. Whiteson, B. Bakker, and N. Vlassis, "Multiagent reinforcement learning for urban traffic control using coordination graphs," in Joint European Conference on Machine Learning and Knowledge Discovery in Databases. Springer, 2008, pp. 656-671.
[46] J. C. Medina and R. F. Benekohal, "Traffic signal control using reinforcement learning and the max-plus algorithm as a coordinating strategy," in Intelligent Transportation Systems (ITSC), 2012 15th International IEEE Conference on. IEEE, 2012, pp. 596-601.
[47] M. Abdoos, N. Mozayani, and A. L. Bazzan, "Holonic multi-agent system for traffic signals control," Engineering Applications of Artificial Intelligence, vol. 26, no. 5, pp. 1575-1587, 2013.
[48] M. A. Khamis and W. Gomaa, "Adaptive multi-objective reinforcement learning with hybrid exploration for traffic signal control based on cooperative multi-agent framework," Engineering Applications of Artificial Intelligence, vol. 29, pp. 134-151, 2014.
[49] T. Chu, S. Qu, and J. Wang, "Large-scale traffic grid signal control with regional reinforcement learning," in American Control Conference (ACC), 2016. IEEE, 2016, pp. 815-820.
[50] N. Casas, "Deep deterministic policy gradient for urban traffic light control," arXiv preprint arXiv:1703.09035, 2017.
[51] W. Liu, G. Qin, Y. He, and F. Jiang, "Distributed cooperative reinforcement learning-based traffic signal control that integrates v2x networks dynamic clustering," IEEE Transactions on Vehicular Technology, vol. 66, no. 10, pp. 8667-8681, 2017.
[52] W. Genders, "Deep reinforcement learning adaptive traffic signal control," Ph.D. dissertation, McMaster University, 2018.
[53] F. Webster, "Traffic signal settings, road research technical paper no. 39," Road Research Laboratory, 1958.
[54] S. Linnainmaa, "Taylor expansion of the accumulated rounding error," BIT Numerical Mathematics, vol. 16, no. 2, pp. 146-160, 1976.
[55] D. E. Rumelhart, G. E. Hinton, and R. J. Williams, "Learning representations by back-propagating errors," nature, vol. 323, no. 6088, p. 533, 1986.
[56] V. Mnih, A. P. Badia, M. Mirza, A. Graves, T. Lillicrap, T. Harley, D. Silver, and K. Kavukcuoglu, "Asynchronous methods for deep reinforcement learning," in International Conference on Machine Learning, 2016, pp. 1928-1937.
[57] D. Horgan, J. Quan, D. Budden, G. Barth-Maron, M. Hessel, H. Van Hasselt, and D. Silver, "Distributed prioritized experience replay," arXiv preprint arXiv:1803.00933, 2018.
[58] L. Espeholt, H. Soyer, R. Munos, K. Simonyan, V. Mnih, T. Ward, Y. Doron, V. Firoiu, T. Harley, I. Dunning et al., "Impala: Scalable distributed deep-rl with importance weighted actor-learner architectures," arXiv preprint arXiv:1802.01561, 2018.
[59] M. G. Bellemare, W. Dabney, and R. Munos, "A distributional perspective on reinforcement learning," in Proceedings of the 34th International Conference on Machine Learning-Volume 70. JMLR. org, 2017, pp. 449-458.
[60] W. Dabney, M. Rowland, M. G. Bellemare, and R. Munos, "Distributional reinforcement learning with quantile regression," in Thirty-Second AAAI Conference on Artificial Intelligence, 2018.
[61] W. Dabney, G. Ostrovski, D. Silver, and R. Munos, "Implicit quantile networks for distributional reinforcement learning," arXiv preprint arXiv:1806.06923, 2018.
[62] R. S. Sutton, D. Precup, and S. Singh, "Between mdps and semi-mdps: A framework for temporal abstraction in reinforcement learning," Artificial intelligence, vol. 112, no. 1-2, pp. 181-211, 1999.
[63] P.-L. Bacon, J. Harb, and D. Precup, "The option-critic architecture," in Thirty-First AAAI Conference on Artificial Intelligence, 2017.
[64] S. Sharma, A. S. Lakshminarayanan, and B. Ravindran, "Learning to repeat: Fine grained action repetition for deep reinforcement learning," arXiv preprint arXiv:1702.06054, 2017.
[65] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski et al., "Human-level control through deep reinforcement learning," Nature, vol. 518, no. 7540, pp. 529-533, 2015.
[66] C. J. Watkins and P. Dayan, "Q-learning," Machine learning, vol. 8, no. 3-4, pp. 279-292, 1992.

[67] R. S. Sutton, "Learning to predict by the methods of temporal differences," Machine learning, vol. 3, no. 1, pp. 9-44, 1988.
[68] R. S. Sutton and A. G. Barto, Reinforcement learning: An introduction. MIT press Cambridge, 1998, vol. 1, no. 1.
[69] T. P. Lillicrap, J. J. Hunt, A. Pritzel, N. Heess, T. Erez, Y. Tassa, D. Silver, and D. Wierstra, "Continuous control with deep reinforcement learning," arXiv preprint arXiv:1509.02971, 2015.
[70] L.-J. Lin, "Self-improving reactive agents based on reinforcement learning, planning and teaching," Machine learning, vol. 8, no. 3-4, pp. 293-321, 1992.
[71] M. Abadi, A. Agarwal, P. Barham, E. Brevdo, Z. Chen, C. Citro, G. S. Corrado, A. Davis, J. Dean, M. Devin, S. Ghemawat, I. Goodfellow, A. Harp, G. Irving, M. Isard, Y. Jia, R. Jozefowicz, L. Kaiser, M. Kudlur, J. Levenberg, D. Mané, R. Monga, S. Moore, D. Murray, C. Olah, M. Schuster, J. Shlens, B. Steiner, I. Sutskever, K. Talwar, P. Tucker, V. Vanhoucke, V. Vasudevan, F. Viégas, O. Vinyals, P. Warden, M. Wattenberg, M. Wicke, Y. Yu, and X. Zheng, "TensorFlow: Large-scale machine learning on heterogeneous systems," 2015, software available from tensorflow.org. [Online]. Available: https://www.tensorflow.org/
[72] E. Jones, T. Oliphant, P. Peterson et al., "SciPy: Open source scientific tools for Python," 2001, "http://www.scipy.org/"
[73] P. Tabor, 2019. [Online]. Available: https://github.com/philtabor/ Youtube-Code-Repository/blob/master/ReinforcementLearning/ PolicyGradient/DDPG/pendulum/tensorflow/ddpg_orig_tf.py
[74] K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on imagenet classification," in Proceedings of the IEEE international conference on computer vision, 2015, pp. 1026-1034.
[75] D. Kingma and J. Ba, "Adam: A method for stochastic optimization," arXiv preprint arXiv:1412.6980, 2014.

![](https://cdn.mathpix.com/cropped/d483aa61-b02e-4be6-9f09-fe727a1940e4-11.jpg?height=307&width=234&top_left_y=1349&top_left_x=178)

Wade Genders earned a Software B.Eng. \& Society in 2013, Civil M.A.Sc. in 2014 and Civil Ph.D in 2018 from McMaster University. His research interests include traffic signal control, intelligent transportation systems, machine learning and artificial intelligence.
![](https://cdn.mathpix.com/cropped/d483aa61-b02e-4be6-9f09-fe727a1940e4-11.jpg?height=305&width=221&top_left_y=1839&top_left_x=185)

Saiedeh Razavi Saiedeh Razavi is the inaugural Chair in Heavy Construction, Director of the McMaster Institute for Transportation and Logistics and Associate Professor at the Department of Civil Engineering at McMaster University. Dr. Razavi has a multidisciplinary background and considerable experience in collaborating and leading national and international multidisciplinary team-based projects in sensing and data acquisition, sensor technologies, data analytics, data fusion and their applications in safety, productivity, and mobility of transportation, construction, and other systems. She combines several years of industrial experience with academic teaching and research. Her formal education includes degrees in Computer Engineering (B.Sc), Artificial Intelligence (M.Sc) and Civil Engineering (Ph.D.). Her research, funded by Canadian council (NSERC), as well as the ministry of Transportation of Ontario, focuses on connected and automated vehicles, on smart and connected work zones and on computational models for improving safety and productivity of highway construction. Dr. Razavi brings together the private and public sectors with academia for the development of high quality research in smarter mobility, construction and logistics. She has received several awards including McMasters Student Union Merit Award for Teaching, the Faculty of Engineering Team Excellent Award, and the Construction Industry Institute best poster award.


[^0]:    W. Genders was a Ph.D. student with the Department of Civil Engineering, McMaster University, Hamilton, Ontario, Canada e-mail: genderwt@mcmaster.ca
    S. Razavi is an Associate Professor, Chair in Heavy Construction and Director of McMaster Institute for Transportation \& Logistics at the Department of Civil Engineering, McMaster University, Hamilton, Ontario, Canada e-mail: razavi@mcmaster.ca
    20XX IEEE. Personal use of this material is permitted. Permission from IEEE must be obtained for all other uses, in any current or future media, including reprinting/republishing this material for advertising or promotional purposes, creating new collective works, for resale or redistribution to servers or lists, or reuse of any copyrighted component of this work in other works. Manuscript received August X, 2019; revised August X, 2019.

