# Kindness in Multi-Agent Reinforcement Learning 

Farinaz Alamiyan-Harandi<br>Department of Electrical \& Computer Engineering<br>Isfahan University of Technology<br>Isfahan 84156-83111, Iran<br>farinaz.alamiyan@gmail.com<br>Mersad Hassanjani<br>Department of Electrical \& Computer Engineering<br>Isfahan University of Technology<br>Isfahan 84156-83111, Iran<br>mersadhassanjani@gmail.com

Pouria Ramazi<br>Department of Mathematics \& Statistics<br>Brock University<br>St. Catharines, ON L2S 3A1, Canada<br>p.ramazi@gmail.com


#### Abstract

In human societies, people often incorporate fairness in their decisions and treat reciprocally by being kind to those who act kindly. They evaluate the kindness of others' actions not only by monitoring the outcomes but also by considering the intentions. This behavioral concept can be adapted to train cooperative agents in Multi-Agent Reinforcement Learning (MARL). We propose the KindMARL method, where agents' intentions are measured by counterfactual reasoning over the environmental impact of the actions that were available to the agents. More specifically, the current environment state is compared with the estimation of the current environment state provided that the agent had chosen another action. The difference between each agent's reward, as the outcome of its action, with that of its fellow, multiplied by the intention of the fellow is then taken as the fellow's "kindness". If the result of each reward-comparison confirms the agent's superiority, it perceives the fellow's kindness and reduces its own reward. Experimental results in the Cleanup and Harvest environments show that training based on the KindMARL method enabled the agents to earn 89\% (resp. 37\%) and 44\% (resp. 43\%) more total rewards than training based on the Inequity Aversion and Social Influence methods. The effectiveness of KindMARL is further supported by experiments in a traffic light control problem.


## 1 Introduction

Reinforcement Learning (RL) is a promising framework of machine learning where an intelligent agent interacts within a given environment, by applying actions and receiving rewards, to learn an optimal policy, a probability distribution over the available actions that maximizes the total obtained rewards for each visited environment state (Sutton et al., 1998). RL tackles a wide range of tasks by using a simple concept of rewards and punishments without requiring prior knowledge about the given problem. Many real-world problems such as resource allocation (Naderializadeh et al., 2021) and real-time traffic flow control (Wei et al., 2019b) consider group activities in an environment with shared resources where a conflict of interest exists between individual and social preferences. To handle these problems, the single-agent RL algorithms are extended as Multi-Agent RL (MARL) settings, where each agent learns a policy from its own observations. However, partial observability and the environmental impact of the actions applied by other agents raise uncertainty in the environmental states and makes the training process unstable (Chu et al., 2019). Learning
communication protocols to exchange the agents' information (Foerster et al., 2016) and enriching the extrinsic rewards received from the environment by using some intrinsic rewards (Jaques et al., 2019) are techniques that are introduced to stabilize training and improve the learned policies in MARL approaches.

Intrinsic rewards encode some aspects of agents' behavior that are not represented by extrinsic rewards explicitly. They are scalar signals that an agent internally computes and are typically defined based on the behavioral practices and social concepts in human societies. Examples of these concepts incorporated in MARL as intrinsic rewards are as follows: (i) social influence, the agent's ability to select the action that influences its fellows' next action (Jaques et al., 2019), (ii) joint attention, the agent's ability to manage its attention to the same object or event that one of its fellows attends (Lee et al., 2021), (iii) curiosity, the agent's capability to predict the outcomes of its own actions (Heemskerk, 2020), (iv) environmental impact, the agent's criterion to measure the fellows' role in reaching the current rewarding environmental state (Anonymous), and (v) inequity aversion, the agent's comparison-based criterion to judge its fellows' cooperation (Hughes et al., 2018).
Consider the Inequity Aversion (IA) method (Hughes et al., 2018), for example, where each agent changes its own extrinsic reward based on the envy and guilt concepts by comparing its own extrinsic reward with that of each of its fellows. If the result of a pair-comparison confirms the agent's advantageous inequity, that it has earned more than its fellow, then the agent feels guilty and if the result confirms the agent's disadvantageous inequity, the agent experiences envy. In both situations, the agent reduces its own reward as a punishment.
We aim to enrich the IA model based on the theory of reciprocity (Falk and Fischbacher, 2006) in social psychology, stating that consequences of an action are not the only criterion to evaluate its kindness-the actor's intentions also influence others' conclusions. In MARL, an agent's intention can be measured by its impact in reaching the current environment state that resulted in the agents' rewards (Anonymous). To this end, we propose the KindMARL method. We equip each agent with the Extended Intrinsic Curiosity Module (EICM) (Anonymous) to predict the role of every other agent's actions in reaching the current environment state. An agent considers the action set of its fellow as the fellow's alternatives and predicts the follow's counterfactual roles in achieving the current environment state. Then the agent measures its fellow's intention by dividing the impact of the fellow's action to the maximum impact obtained by any of the fellow's available actions. Multiplying every IA pair-comparison by the intention of its corresponding fellow, the agent becomes sensitive to others' intentions as well as their rewards and reacts to other agents differently according to their kindness. The agent, hence, can act fairer in dealing with itself as well as the others. We test the KindMARL method on CLeanup and Harvest environments (the common pool resource problems (Leibo et al., 2017)) and also the problem of traffic light control. We compare the results with those of the state-of-the-art methods.

The remaining of this paper is organized as follows: Section 2 formalizes the MARL problem and describes the proposed KindMARL method. The case study and experimental results are given in Section 3 and are discussed in Section 4

## 2 The KindMARL approach

We consider the following MARL problem: $N$ agents coexist in an environment with the state space $\mathcal{S}$. At each time step $t$, each agent $k$ partially observes the environment's global state $s_{t}$ as the local state $s_{t}^{k}$, and selects an action $a_{t}^{k}$ from the action set $\mathcal{A}^{k}=\left\{a_{1}, \ldots, a_{m}\right\}$ by using a policy $\pi^{k}$, that is a probability distribution over the agent's action set $\mathcal{A}^{k}$. By applying the joint action $\boldsymbol{a}_{\boldsymbol{t}}=\left[a_{t}^{1}, \ldots, a_{t}^{k}, \ldots, a_{t}^{N}\right]$ at the global state $s_{t}$, the environment transfers to the global state $s_{t+1}$ according to a transition distribution $\mathcal{T}\left(s_{t+1} \mid s_{t}, \boldsymbol{a}_{t}\right)$, resulting the reward $r_{t+1}^{k}$ to each agent $k$. The reward is used it to compute a state-action value function $Q^{\pi^{k}}\left(s_{t}^{k}, a_{t}^{k}\right)$ for all local states $s_{t}^{k}$ and agent $k$ 's action set $\mathcal{A}^{k}$, where $Q^{\pi^{k}}\left(s_{t}^{k}, a_{t}^{k}\right)$ approximates the return $R_{t}^{k}=\sum_{i=0}^{\infty} \gamma^{i} r_{t+i+1}^{k}$, that is an estimation of the cumulative $\gamma$ - discounted rewards over all local states visited in future by applying action $a_{t}^{k}$ on local state $s_{t}^{k}$ and following policy $\pi^{k}$. Agent $k$ selects the action with maximum $Q^{\pi^{k}}\left(s_{t}^{k}, a_{t}^{k}\right)$ in each time step $t$.
To train cooperative agents, we use the linear reward function $r_{t}^{k}=\alpha e_{t}^{k}+\beta i_{t}^{k}$ where $\alpha$ and $\beta$ are constant scalars, $e_{t}^{k}$ is the extrinsic reward that agent $k$ receives from the environment, and $i_{t}^{k}$ is
the intrinsic reward that agent $k$ computes by incorporating its fellows' kindness in the IA model (Hughes et al., 2018) as follows:

$$
i_{t}^{k}=-\frac{\alpha_{k}}{N-1} \sum_{j \neq k} d_{t}^{k, j} \max \left(w_{t}^{j}-w_{t}^{k}, 0\right)-\frac{\beta_{k}}{N-1} \sum_{j \neq k} d_{t}^{k, j} \max \left(w_{t}^{k}-w_{t}^{j}, 0\right),
$$

where parameters $\alpha_{k}, \beta_{k} \in \mathbb{R}$ are adjustable parameters of the IA model, $w_{t}^{j}$ as a temporary memory of the extrinsic reward occurrence (Hughes et al., 2018) is computed as

$$
w_{t}^{j}=\gamma \lambda w_{t-1}^{j}+e_{t}^{j} \quad \forall t \geq 1, w_{0}^{j}=0,
$$

where $\lambda \in[0,1]$ is a trace-decay hyper-parameter, and $d_{t}^{k, j}$ is agent $j$ 's intention computed by agent $k$.

To measure the fellows' intention as the main factor of evaluating kindness, agent $k$ estimates the environment impact of each of its fellows considering counterfactual reasoning. It estimates what would happen in the current state if agent $j$ had acted differently. In other words, agent $k$ predicts its current local state $s_{t}^{k}$ by supposing each agent $j$ applies one of its other available actions. To this end, agent $k$ uses the forward model of EICM structure (Anonymous), that estimates the current encoded local state of the environment $\left(\hat{\phi}\left(\phi\left(s_{t-1}^{k}\right), \boldsymbol{a}_{t-1}\right)\right)$ by receiving the previous encoded local state $\phi\left(s_{t-1}^{k}\right)$ and the previous joint action, $\boldsymbol{a}_{t-1}$, where $\phi$ is an encoding function. Agent $k$ estimates the current encoded local state by replacing agent $j$ 's action with one of its counterfactual actions $\tilde{a}_{t-1}^{j}=\left\{b \mid b \neq a_{t-1}^{j}, b \in A\right\}$. Then it measures the difference between the previous encoded local state $\phi\left(s_{t-1}^{k}\right)$ with the counterfactual prediction of the current encoded local state $\hat{\phi}_{\tilde{a}_{t-1}^{j}}\left(\phi\left(s_{t-1}^{k}\right), \boldsymbol{a}_{t-1}^{\tilde{j}}\right)$ by using the mean square error function as follows:

$$
\left.L_{t}=\frac{1}{2} \| \phi\left(s_{t-1}^{k}\right)-\hat{\phi}\left(\phi\left(s_{t-1}^{k}\right), \boldsymbol{a}_{t-1}^{\tilde{j}}\right)\right) \|_{2}^{2},
$$

where $\boldsymbol{a}_{t-1}^{\tilde{j}}$ indicates that agent $j$ 's action in the joint action $\boldsymbol{a}_{t-1}$ is replaced by one of its counterfactual actions. Let $l$ be the difference that is computed by using the joint action $\boldsymbol{a}_{\mathbf{t}-\mathbf{1}}$ and $L_{t}^{j}$ be the list of differences, that each of its elements is calculated considering one counterfactual action of agent $j$. Then agent $j$ 's intention is computed as follows (Figure. 1):

![](https://cdn.mathpix.com/cropped/5af96cb5-145d-4a2d-8804-b35c7a1dec47-03.jpg?height=471&width=1364&top_left_y=1552&top_left_x=385)
Figure 1: The process of computing agent $j$ 's intention by agent $k$.

## 3 Experiments

### 3.1 The problem of Cleanup and Harvest

Cleanup is a public goods game wherein agents must clean a river before apples can develop, but aren't able to harvest apples at the same time as cleaning. In Cleanup, agents should effectively time harvesting apples and cleaning the river, and allow agents cleaning the river a chance to consume apples. Harvest is a public pool resource game where players must cooperate to harvest the most
apples while being careful not to "kill" the trees by gathering all the apples they contain. If harvesting is done too quickly, the apples will not grow back. Therefore, players must strategically distribute their harvests in order to avoid over-harvesting in any one area and hurting the trees' health. In both games, the agents receive +1 extrinsic reward when they collect an apple and are punished by -1 extrinsic reward when they use their punishment beam as an action to fire others. The hit agent also receives -50 extrinsic reward. The Cleanup and Harvest environments are open-source python codes developed by Vinitsky et.al (Vinitsky et al., 2019).

### 3.1.1 Experimental setup

For Cleanup and Harvest environments, the EICM network structure used in the KindMARL method is taken from Anonymous where an actor-critic structure is used to learn the policy and value functions. Since the input of this structure is a 15 × 15 pixels image, a single-layer convolutional network is utilized as the feature extraction network. To learn the parameters of the actor-critic structure, Proximal Policy Optimization (PPO) (Schulman et al., 2017) and the Asynchronous Advantage Actor-Critic (A3C) (Mnih et al., 2016) algorithms are used in Cleanup and Harvest environments, respectively. A Linux server with 3 CPUs, a $P 100$ Pascal GPU, and 100 G RAM was used to execute 7 (resp. 5) experiments with random seeds in Cleanup (resp. Harvest) environment. The number of agents operating in each run was 5 (resp. 4) in Cleanup (resp. Harvest) environment and they were the advantageous IA types with $\alpha=0.05$ and $\beta=0$ for both IA and KindMARL methods.

We compared the KindMARL method with three methods: (i) the baseline method utilizing only the extrinsic rewards, (ii) the IA method (Hughes et al., 2018), and (iii) the Social Influence (SI) method (Jaques et al., 2019) that added the intrinsic rewards derived from social empowerment to the extrinsic rewards.

### 3.1.2 Experimental result

We utilized The total reward received by all agents as a performance measure. According to numerical comparisons (Table 1), in Cleanup environment, training based on the KindMARL method enabled the agents to earn 60.8\%, 88.6\% and 44.2\% more total rewards than training based on the baseline, IA model, and SI method, respectively. The KindMARL agents could also earn 9.1\%, 37.2\% and 42.7\% more total rewards compared to baseline, IA, and SI method in Harvest environment. The superiority of the KindMARL method is obvious in Figure. 2 and Figure. 3 for the Cleanup and Harvest environments, respectively.

Table 1: Collected rewards in Cleanup and Harvest environments. The collective reward obtained by agents in the last 192,000 and 1,600,000 steps is averaged over 7 and 5 experiments in Cleanup and Harvest environments, respectively. The results of IA and KindMARL methods are reported for the advantageous-IA agents.
|  |  | Environment (Algorithm) |  |
| :--- | :--- | :--- | :--- |
|  |  | Cleanup (PPO) | Harvest (A3C) |
| Methods | Baseline | 470.9 | 622.2 |
|  | IA | 401.6 | 494.7 |
|  | SI | 525.3 | 475.5 |
|  | KindMARL | 757.4 | 678.5 |


### 3.2 The problem of traffic light control

We consider the problem of traffic light control to cooperate between intersections, the traffic generating situations where a large number of vehicles have to wait for traffic permits to reach

![](https://cdn.mathpix.com/cropped/5af96cb5-145d-4a2d-8804-b35c7a1dec47-05.jpg?height=563&width=1369&top_left_y=242&top_left_x=378)
Figure 2: The results for the Cleanup environment using PPO algorithm. The opaque curve is the mean of the results of 7 experiments.

![](https://cdn.mathpix.com/cropped/5af96cb5-145d-4a2d-8804-b35c7a1dec47-05.jpg?height=566&width=1364&top_left_y=946&top_left_x=380)
Figure 3: The results for the Harvest environment using A3C algorithm. The opaque curve is the mean of the results of 5 experiments.

their destinations while avoiding accidents. Many researchers took into account this challenge and introduced various methods of controlling traffic signals to improve transportation efficiency.

Besides many conventional methods, the problem was recently tackled with RL methods. Some examples are as follows: (i) IntelliLight (Wei et al., 2018) used real data collected from surveillance cameras and trained a DQN method to control the traffic lights of one intersection in SUMO simulator (Lopez et al., 2018). It evaluated the learned policy not only by obtained rewards but also by considering the quality of the pattern learned for light switching. (ii) DemoLight (Xiong et al., 2019) utilized the Self-Organizing Traffic Light Control (Cools et al., 2013) to make the agents learn from an expert using CityFlow simulator, that is an open-source traffic simulator designed for large-scale traffic scenarios (Zhang et al., 2019). To speed up the learning process, DemoLight applied the Advantage Actor-Critic (A2C) algorithm (Mnih et al., 2016). (iii) PressLight (Wei et al. 2019a) defined the reward function according to Max Pressure method (Lioris et al., 2016) and trained a DQN structure to control the traffic lights of several intersections in CityFlow simulator. (iv) MetaLight (Zang et al., 2020) applied the gradient-based meta-learning algorithm (Finn et al. 2017) in CityFlow simulator to speed up the learning process and improve generalization so that the knowledge gained in previous traffic scenarios can be used in new ones. This method also improved the Flipping and Rotation and considers All Phase (FRAP) model (Zheng et al., 2019), that is based on the DQN structure to train the agents. (v) MPLight method (Chen et al., 2020) is another DQN based method that employed a shared DQN structure to control all intersections and also used the concept of pressure in traffic. It conducted the experiments on an environment with more than 1, 000 traffic lights using CityFlow simulator. (vi) Colight (Wei et al., 2019b) utilized the graph attention
network (Veličković et al., 2017), that represents the neighboring intersections as an overall summary and enables the agents to learn the model of neighboring influence on their under-control intersection. Each agent managed an intersection in CityFlow simulator and had an instance of a DQN structure.

### 3.2.1 Experimental setup

We utilized the Colight method (Wei et al., 2019b) as a baseline to implement the KindMARL method. Colight creates some environments on the CityFlow simulator to implement traffic light signal control methods by collecting data from Chinese cities such as Hangzhou and Jinan and New York City in the United States, as well as artificially generated data. In this environment, several vehicles move from various origins to their destinations while encountering traffic lights. The green signal of each traffic light is accompanied by a yellow three-second signal and a two-second red signal.

We conducted our experiments on the environment that has been created by using Hangzhou dataset, which consists of a 4 × 4 grid ( 16 intersections). Each agent controls an intersection and sends its information to its four neighbors that located at its four main directions. To learn appropriate polices in this environment, each experiment includes several episodes. Each episode contains 1440 samples, that is the maximum amount of data that can be created in an intersection during a day.

Here in EICM Structure, each agent learns the parameters of a Deep Q-Network (DQN) structure (Mnih et al., 2015) as $Q^{\pi^{k}}\left(s_{t}^{k}, a_{t}^{k}\right)$, that receives the visited local state $s_{t}^{k}$ as input and estimates the state-action value of applying each available action of agent $k$ in the local state $s_{t}^{k}$ as output (Figure. 4).

We compared the KindMARL method with two methods: (i) the CoLight method (Wei et al., 2019b), and (ii) the IA method (Hughes et al., 2018). Since the goal of the traffic light control problem is minimizing the vehicles' travel times, the extrinsic reward received by each agent is defined by the quarter of the collective time of all vehicles stopped at its associated intersection. To evaluate the performance of each method, the time distance between the entering and leaving the grid for each vehicle was measured and their average was used as the vehicle travel time metric. We executed each method 3 times and took an average between the obtained evaluation metric. For the CoLight method, we have set the number of the heads in the attention mechanism to 5. For the IA, and KindMARL methods, first we used the typical advantageous type of IA model where the $\alpha$ is zero and $\beta$ is set to 0.05 and executed experiments including a length of 200 episodes. Then, we searched the range of -1 to 1 for the $\alpha$ and $\beta$ hyperparameters in the IA model to investigate the effect of agents' aversion to each of the advantageous and disadvantageous inequities and to find the best combination of these coefficients. To reduce the execution time, this search was done for IA and KindMARL methods separately by executing experiments including a length of 100 episodes. Each experiment took around 8 hours to perform on a Linux server with 16 CPUs and 120G RAM.

### 3.2.2 Experimental results

According to the results obtained by the typical advantageous IA agents in IA and KindMARL methods (Figure 5), the convergence speed of the KindMARL method is better than others, but the IA and CoLight methods have a lower distance between the two convergence indexes. The average travel time computed for the last 20 episodes demonstrates that the KindMARL outperforms other methods. The exact values of the average travel times reported for the methods also confirm the superiority of the KindMARL method (Table. 2). It is observed that the KindMARL method had the best average travel time of the last 20 steps of each episode as the final learned performance and it is better than the CoLight and IA methods by 8.8\%, and 5.9\%, respectively. The $\alpha$ and $\beta$ search for the IA and KindMARL methods (Figure. ??) resulted in some combinations of these parameters that improve the travel time. The results of the IA and KindMARL methods with the best $\alpha$ and $\beta$ combination (Figure. 6, Table. 3) also demonstrate the IA and KindMARL methods obtain lower travel times and better convergence speed than the CoLight method.

![](https://cdn.mathpix.com/cropped/5af96cb5-145d-4a2d-8804-b35c7a1dec47-07.jpg?height=1007&width=1371&top_left_y=244&top_left_x=373)
Figure 4: The EICM network structure used in the Traffic light control problem. The inputs of each agent $k$ 's EICM are the previous joint action $\boldsymbol{a}_{t-1}$ and the previous local state $s_{t-1}^{k}$ that is composed of the representing features provided by the output of the graph attentional network that is utilized for graph-structured environment where a summary of each graph node's neighborhood is prepared by embedding information from the neighbors and their importance to the central node. The $L$ graph attention layers of this network are illustrated by GAT. The EICM uses the DQN structure to learn the state-action value function, the MOA network to predict the next action of other agents, the feature encoding network to extract q features from the local state $s_{t-1}^{k}$, the forward model to learn $\hat{\phi}$, and the inverse model to predict the applied actions. In each time step $t$, feature encoding is done for the local states $s_{t-1}^{k}$ and $s_{t}^{k}$. The layers represented by the transparent gray rectangles inside the purple dashed rectangle just indicates the same operation done for $s_{t}^{k}$. Fully connected layers are indicated by FC, and the parameter u determines the number of their neurons. To predict each agent $j$ 's action $a_{t}^{j}$, agent $k$ 's MOA captures the state transition in its internal LTSM state $u_{t-1}^{k}$. The graph attentional network and DQN structures are taken from Wei et al. (2019b). The MOA structure is taken from Jaques et al. (2019). The forward and inverse model are based on the structures presented by Heemskerk (2020); Anonymous

## 4 Conclusion

We introduced a method of modeling the kindness concept in human societies to improve the cooperativeness of agents trained in MARL problems. To determine the kindness of the other agents, each agent evaluates the intentions of its fellows. Then it uses the intentions as the weights of the agents' rewards comparison to improve the intrinsic reward functions of the IA method to encourage agents to cooperate effectively in the MARL environments. To demonstrate the superiority of the proposed KindMARL method, we conducted the experiments on real data from Hangzhou city and compared the result of the KindMARL with three state-of-the-art methods IA, EMuReL, and Colight. The comparison results showed that the KindMARL method reduces the average travel delay of the vehicles more than the other methods.

Table 2: Statistical results for the Hangzhou dataset using the typical advantageous IA agents in the IA and KindMARL methods.
| Methods | Episode (From 20 to 200) | Performance (Second) | Convergence (Episode numbers) |
| :--- | :--- | :--- | :--- |
| CoLight | 366.8 | 347.4 | 187, 188 |
| IA $\alpha=0, \beta=0.05$ | 373.4 | 336.7 | 182, 182 |
| KindMARL $\alpha=0, \beta=0.05$ | 364.9 | 316.9 | 170, 199 |


Note: The first numerical column displays the average travel time obtained by whole vehicles in episodes from 20 to 200 over 3 individual experiments of CoLight, IA and KindMARL for the Hangzhou dataset. The second and third numerical columns indicate the average of the last 20 steps of each episode as the final learned performance and the convergence thresholds, respectively. The $\alpha$ and $\beta$ values are reported for the advantageous type of IA model typically used in IA method.

![](https://cdn.mathpix.com/cropped/5af96cb5-145d-4a2d-8804-b35c7a1dec47-08.jpg?height=567&width=1280&top_left_y=965&top_left_x=430)
Figure 5: The comparison between the mean travel times of all methods using the typical advantageous IA agents in the IA and KindMARL methods. The reported delay time at each point of these curves is computed by considering all 16 agents and over 3 individual experiments. The vertical dashed lines illustrated with same color as each method's curve represent the position where the method converges. The closer this line is to the vertical axis, the faster is the method's convergence. To draw these lines, we calculated the average travel time obtained in the last 20 episodes of each method as a threshold. Then we checked if there is an episode in range of 50 and 200 that the maximum travel time computed for each episode from that episode to end is less that 1.1 and 1.2 times of the threshold. If the episodes with the first and second conditions were found, we determined the first and second vertical lines at those episode numbers, respectively. The horizontal lines indicate the average of the last 20 steps of each episode, that the lower line means the less travel time of the method. The result of the KindMARL method is the best considering the above evaluation metrics.

These experiments can be performed considering more episodes on data in larger volumes to evaluate the KindMARL method for more realistic environments. An exhaustive search over the IA method parameters can also improve the final results. These cases are postponed to future work.

## Acknowledgments and Disclosure of Funding

We would like to thank Digital Research Alliance of Canada for providing computational resources that facilitated our experiments.

![](https://cdn.mathpix.com/cropped/5af96cb5-145d-4a2d-8804-b35c7a1dec47-09.jpg?height=481&width=1343&top_left_y=249&top_left_x=395)
The results of the average travel time over the last 20 episodes achieved by the 3 experiments done for each IA model's $\boldsymbol{\alpha}$ and $\boldsymbol{\beta}$ combination using the Hangzhou dataset. (a) The search result for the IA method, (b) The search result for the KindMARL method. In each figure, the result of CoLight is obtained by $\alpha=0, \beta=0$.

Table 3: Statistical results for the Hangzhou dataset using the best combination of IA model's hyperparameters in the IA and KindMARL methods.
| Methods | Episode (From 20 to 100) | Performance (Second) | Convergence (Episode numbers) |
| :--- | :--- | :--- | :--- |
| CoLight | 407.9 | 363.4 | 89, 94 |
| IA (Exhaustive search) $\alpha=0.6, \beta=-0.2$ | 398.43 | 309.1 | 78, 88 |
| KindMARL (Exhaustive search) $\alpha=0, \beta=-1$ | 360.9 | 319.9 | 85,85 |


Note: The numerical columns display the same information as described in Figure. 2 except the first column showing the average travel time obtained by whole vehicles in episodes from 20 to 100 over 3 individual experiments of CoLight, IA, and KindMARL for the Hangzhou dataset. The $\alpha$ and $\beta$ values are reported for the best results of different types of IA model considering the positive and negative ranges of these coefficients.

![](https://cdn.mathpix.com/cropped/5af96cb5-145d-4a2d-8804-b35c7a1dec47-09.jpg?height=593&width=1332&top_left_y=1616&top_left_x=397)
Figure 6: The comparison between the mean travel times of all methods using the best combination of IA model's hyperparameters in the IA and KindMARL methods. To draw vertical dashed lines, we did the same operation as described in Figure. 5 except reducing the range of episodes from 200 to 100. The result of CoLight is obtained by $\alpha=0, \beta=0$.

## References

Anonymous, A. Environmental-impact based multi-agent reinforcement learning.
Chen , C., Wei , H., Xu , N., Zheng , G., Yang , M., Xiong , Y., Xu , K., and Li , Z. Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, pages 3414-3421, 2020.

Chu, T., Chinchali, S., and Katti, S. Multi-agent reinforcement learning for networked system control. In International Conference on Learning Representations, 2019.

Cools , S.-B., Gershenson , C., and D'Hooghe , B. Self-organizing traffic lights: A realistic simulation. In Advances in applied self-organizing systems, pages 45-55. Springer, 2013.

Falk , A. and Fischbacher , U. A theory of reciprocity. Games and economic behavior, 54(2):293-315, 2006.

Finn, C., Abbeel , P., and Levine , S. Model-agnostic meta-learning for fast adaptation of deep networks. In International conference on machine learning, pages 1126-1135. PMLR, 2017.

Foerster , J., Assael , I. A., De Freitas , N., and Whiteson , S. Learning to communicate with deep multi-agent reinforcement learning. Advances in neural information processing systems, 29, 2016.

Heemskerk , H. Social curiosity in deep multi-agent reinforcement learning. Master's thesis, 2020.
Hughes , E., Leibo , J. Z., Phillips , M., Tuyls , K., Dueñez-Guzman , E., Castañeda , A. G., Dunning , I., Zhu , T., McKee , K., Koster , R., and others . Inequity aversion improves cooperation in intertemporal social dilemmas. In Proceedings of the 32nd International Conference on Neural Information Processing Systems, pages 3330-3340, 2018.

Jaques , N., Lazaridou , A., Hughes , E., Gulcehre , C., Ortega , P., Strouse , D., Leibo , J. Z., and De Freitas , N. Social influence as intrinsic motivation for multi-agent deep reinforcement learning. In International Conference on Machine Learning, pages 3040-3049. PMLR, 2019.

Lee , D., Jaques , N., Kew , C., Wu , J., Eck , D., Schuurmans , D., and Faust , A. Joint attention for multi-agent coordination and social learning. In ICRA Workshop on Social Intelligence in Humans and Robots, 2021. URL https://arxiv.org/abs/2104.07750.

Leibo, J. Z., Zambaldi , V., Lanctot , M., Marecki , J., and Graepel , T. Multi-agent reinforcement learning in sequential social dilemmas. In Proceedings of the 16th Conference on Autonomous Agents and MultiAgent Systems, International Foundation for Autonomous Agents and Multiagent Systems, page 464?473, 2017.

Lioris , J., Kurzhanskiy , A., and Varaiya , P. Adaptive max pressure control of network of signalized intersections. IFAC-PapersOnLine, 49(22):19-24, 2016.

Lopez , P. A., Behrisch , M., Bieker-Walz , L., Erdmann , J., Flötteröd , Y.-P., Hilbrich , R., Lücken , L., Rummel , J., Wagner , P., and Wießner , E. Microscopic traffic simulation using sumo. In The 21st IEEE International Conference on Intelligent Transportation Systems. IEEE, 2018. URL https://elib.dlr.de/124092/.

Mnih , V., Kavukcuoglu , K., Silver , D., Rusu , A. A., Veness , J., Bellemare , M. G., Graves , A., Riedmiller , M., Fidjeland , A. K., Ostrovski , G., and others . Human-level control through deep reinforcement learning. nature, 518(7540):529-533, 2015.

Mnih , V., Badia , A. P., Mirza , M., Graves , A., Lillicrap , T., Harley , T., Silver , D., and Kavukcuoglu , K. Asynchronous methods for deep reinforcement learning. In International conference on machine learning, pages 1928-1937. PMLR, 2016.

Naderializadeh, N., Sydir , J. J., Simsek , M., and Nikopour , H. Resource management in wireless networks via multi-agent deep reinforcement learning. IEEE Transactions on Wireless Communications, 20(6):3507-3523, 2021.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov , O. Proximal policy optimization algorithms. CoRR, abs/1707.06347, 2017. URL http://arxiv.org/abs/1707.06347

Sutton , R. S., Barto , A. G., and others . Introduction to reinforcement learning, volume 135. MIT press Cambridge, 1998.

Veličković , P., Cucurull , G., Casanova , A., Romero , A., Lio , P., and Bengio , Y. Graph attention networks. arXiv preprint arXiv:1710.10903, 2017.

Vinitsky , E., Jaques , N., Leibo , J., Castenada , A., and Hughes , E. An open source implementation of sequential social dilemma games. https://github.com/eugenevinitsky/sequential_social_dilemma_games/issues/182, 2019. GitHub repository.

Wei, H., Zheng, G., Yao, H., and Li, Z. Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 2496-2505, 2018.

Wei , H., Chen , C., Zheng , G., Wu , K., Gayah , V., Xu , K., and Li , Z. Presslight: Learning max pressure control to coordinate traffic signals in arterial network. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 1290-1298, 2019a.

Wei , H., Xu , N., Zhang , H., Zheng , G., Zang , X., Chen , C., Zhang , W., Zhu , Y., Xu , K., and Li , Z. Colight: Learning network-level cooperation for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 1913-1922, 2019b.

Xiong , Y., Zheng , G., Xu , K., and Li , Z. Learning traffic signal control from demonstrations. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 2289-2292, 2019.

Zang, X., Yao, H., Zheng, G., Xu, N., Xu, K., and Li, Z. Metalight: Value-based metareinforcement learning for traffic signal control. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, pages 1153-1160, 2020.

Zhang , H., Feng , S., Liu , C., Ding , Y., Zhu , Y., Zhou , Z., Zhang , W., Yu , Y., Jin , H., and Li , Z. Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In The world wide web conference, pages 3620-3624, 2019.

Zheng , G., Xiong , Y., Zang , X., Feng , J., Wei , H., Zhang , H., Li , Y., Xu , K., and Li , Z. Learning phase competition for traffic signal control. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management, pages 1963-1972, 2019.

