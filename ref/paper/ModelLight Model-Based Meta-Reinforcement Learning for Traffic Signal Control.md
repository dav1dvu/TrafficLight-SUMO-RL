# ModelLight: Model-Based Meta-Reinforcement Learning for Traffic Signal Control 

Xingshuai Huang, Di Wu Member, IEEE,<br>Michael Jenkin Senior Member, IEEE and Benoit Boulet Senior Member, IEEE


#### Abstract

Traffic signal control is of critical importance for the effective use of transportation infrastructures. The rapid increase of vehicle traffic and changes in traffic patterns make traffic signal control more and more challenging. Reinforcement Learning (RL)-based algorithms have demonstrated their potential in dealing with traffic signal control. However, most existing solutions require a large amount of training data, which is unacceptable for many real-world scenarios. This paper proposes a novel modelbased meta-reinforcement learning framework (ModelLight) for traffic signal control. Within ModelLight, an ensemble of models for road intersections and the optimization-based meta-learning method are used to improve the data efficiency of an RL-based traffic light control method. Experiments on real-world datasets demonstrate that ModelLight can outperform state-of-the-art traffic light control algorithms while substantially reducing the number of required interactions with the real-world environment.


Index Terms-Model-based reinforcement learning, metalearning, traffic signal control.

## I. Introduction

Traffic congestion has become an important issue in many cities around the world. Efficient traffic signal control has been treated as one of the most promising and feasible solutions to alleviate traffic congestion and can significantly reduce the average travel time, hence increasing city mobility and promoting urban economic growth [1]. Given the potential advantages of effective signal control, traffic signal control has been a hot research area for many years [2]. Early approaches based on statistical modelling of historical traffic flow have been replaced with more responsive models based on measuring cars queuing for and passing through an intersection.

Reinforcement learning (RL)-based approaches have shown a number of advantages when compared with traditional traffic signal control methods which use pre-defined fixed control schemes [3], [4]. Studies typically focus on applying RL algorithms to different traffic situations, such as a single intersection [5]-[7], roundabout [8], and multi-intersection [9]-[11] conditions. Most RL-based methods are based on model-free reinforcement learning (MFRL) algorithms, which rely on direct interaction with the real environment to learn the control policy. The sample efficiency of such approaches is low and thus a large amount of training data and a large number of training iterations are required to learn an efficient

[^0]control policy. Given the complicated traffic condition of a real intersection, massive real training data is infeasible, and excessive training time is also intolerable [7]. Thus, it is important to improve data efficiency for learning-based traffic control algorithms.

In order to overcome the requirement of a large number of training episodes, MetaLight [7], a meta-reinforcement learning-based method, was proposed. MetaLight improves the learning efficiency of the task by transferring knowledge learned previously from other tasks to the target task. However, MetaLight still requires a large number of interactions with the real environment in other tasks, which is time-consuming and not necessarily possible for real-world applications.

Model-based reinforcement learning (MBRL), a method utilizing one or more learned dynamics models of the environment to assist the policy learning, has been shown to be more sample efficient [12]. Many previous studies in MBRL focus on solving model bias [12]-[14] or developing theoretical bounds for MBRL while only a few studies apply MBRL to practical issues [15]-[18], and the existing applications are typically robotics-specific. This paper utilizes the MBRL method for the traffic signal control problem. Specifically, we learn an ensemble of dynamic models of the environment using neural networks to generate imaginary transitions so as to mitigate the reliance on interactions with the real environment. MetaLight [7], a meta-reinforcement learning framework based on MAML [19] is also adopted in our method to learn an optimal initialization of the parameters which can be tuned to target tasks. Furthermore, FRAP++ networks [7] are adopted to approximate the Q function during policy training.

The contributions of this paper can be summarized as follows: (i) To the best of our knowledge, this is the first attempt that applies MBRL to the traffic signal control problem. Specifically, we propose a novel model-based metareinforcement learning (MBMRL) method named ModelLight for traffic signal control. (ii) The feasibility and advantages of our proposed method are demonstrated by rigorous experiments on real-world datasets. Results show that our method can obtain state-of-the-art traffic signal control performance while significantly reducing the required number of interactions with the real environment.

## II. Related Work

## A. Reinforcement Learning-Based Traffic Signal Control

There are two main types of traffic signal control methods: pre-timed and adaptive methods [20]. As an example of a pre-
timed approach, Webster's method [21] is a representative controller which generates fixed phase setting and cycle duration without considering the current traffic state.

With the growth and reduced cost of computing power, adaptive traffic signal control has become the norm. Given its suitability for RL-based control, RL-based control approaches are one of the most active research directions in the adaptive traffic signal control field. Simple RL algorithms, such as Sarsa [22] and Q-learning [23], were among the RL algorithms applied to traffic signal control. Given increasing numbers of traffic states, deep RL, which uses deep neural networks to approximate the value or policy function, shows its potential in solving more complex traffic control problems. For valuebased deep RL, neural networks are utilized to map states to the value function so as to output a deterministic policy. For instance, Deep Q Network (DQN), a typical value-based deep RL algorithm, is widely studied in traffic signal control [6]. Policy-based deep RL exploits neural networks to learn a policy that directly outputs actions or distribution of actions based on the states [8]. Actor-critic algorithms, which take advantage of both value function and policy gradient-based RL, have also attracted considerable attention in the traffic signal control field [24].

Many works leverage state-of-the-art machine learning techniques to further improve the performance of an RL-based controller. [10] utilizes Message Propagation-based Graph Neural Networks (MPGNN) to form a Communication Agent Network (CAN) which outputs coordinated actions in a multiintersection traffic signal control problem. Colight [25] employs graph attention networks to learn weights for adjacent intersections thus assisting communication between different RL agents. PlanLight [26] proposes to use behaviour cloning to address the concerns on reward design for traffic light control. Meta-learning is also exploited in RL-based traffic signal control. MetaLight [7] adopts enhanced MAML [19] to learn a general initial policy based on some existing tasks, hence accelerating the training process of an RL-based traffic signal controller. [27] applies meta-reinforcement learning to traffic signal control for multi-intersections. To our knowledge, however, existing RL methods applied to traffic signal control are all MFRL-based, which shows low sample efficiency and requires a considerable amount of training data to learn a good policy. [28] proposed a Wasserstein generative adversarial network-based traffic flow generator to improve the model generalization of traffic light control agent over different traffic flow scenarios.

## B. Model-Based Reinforcement Learning (MBRL)

With prior knowledge of how an environment works, MBRL addresses MFRL's requirement that considerably larger amounts of training data are required than are required for human learning [17]. Recent publications on MBRL include both theoretical and practical work. For the most wellknown theoretical MBRL frameworks, [29] proposed three categories: Dyna-style algorithms, shooting algorithms, and policy search with backpropagation through time. Model-Based Meta-Policy-Optimization (MB-MPO) [12], Stochastic Lower Bound Optimization (SLBO) [30] and Model-Ensemble Trust-Region Policy Optimization (ME-TRPO) [14] are typical Dyna-style algorithms which are built based on Dyna frameworks [31]. These approaches use imaginary transitions generated from the learned dynamics model to replace data sampled from the real environment so as to reduce the interaction with the environment. Shooting algorithms adopt the idea of Model Predictive Control (MPC) to handle non-convex reward optimization and nonlinear systems. Examples include the Random Shooting (RS) [32], Probabilistic Ensembles with Trajectory Sampling (PETS) [13], and Mode-Free Model-Based (MB-MF) [33] algorithms. Probabilistic Inference for Learning Control (PILCO) [34], Guided Policy Search (GPS) [35], and Iterative Linear Quadratic-Gaussian (iLQG) [36] approaches belong to the last category which exploit both data and gradient analysis to guide value or policy optimization.

In addition to theoretical studies, MBRL has also shown superior performance in practical applications. For instance, the SOLAR method [18] shows better performance than other MBRL approaches and is more efficient than MFRL on robotic tasks. [15] utilized MBRL to realize low-level control of the hover of a quadrotor with less training data, accelerating the speed of production of low-level controllers. MBRL has also been employed in complex tasks such as Atari games. SimPLe [17] outperformed MFRL methods with a lower data regime. Recently, [37] employed MBRL with a neural renderer to learn to paint like a human painter. Experimental results showed its feasibility on various target images.

In our work, the MBRL algorithm and meta-learning method are combined to improve the performance of traffic signal control and enhance sample efficiency, mitigating the training burden in the real environment.

## III. Preliminaries

## A. Traffic Signal Control Problem

This paper considers the problem of traffic signal control of a standard single intersection consisting of four two-lane approaches, as illustrated in Figure 1a The model includes different approaches, lanes, traffic flows, and phases.

Approaches and Lanes An intersection is composed of multiple approaches with one or more lanes in each approach. Different types of lanes represent different vehicle movements. For instance, as illustrated in Figure 1a, two different lanes restrict the vehicles on respective lanes to turn left or go straight.

Traffic Flow Traffic flow refers to the number of vehicles passing through the cross-section of a road section in unit time.

Phases A phase is an association of different traffic signals in different lanes at the same time, which controls the orderly movement of vehicles at the intersection and prevents conflicts. As summarized in Figure 1b, there are eight different phases in this particular intersection. Each phase permits the movement of two lanes while restricting the remaining lanes.

## B. Model-Based Reinforcement Learning for Traffic Signal Control

The process of traffic signal control is modeled as a Markov Decision Process (MDP) $\langle\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma\rangle$, where $\mathcal{S}$ and $\mathcal{A}$

![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-3.jpg?height=526&width=881&top_left_y=303&top_left_x=163)
Fig. 1. Standard intersection with 8 incoming lanes and primary phases. (a) shows the structure of the intersection while (b) shows the primary traffic phases of traffic flow. Right-hand turn lanes are typically not modelled in traffic flow models.

represent the state space and action space. $\mathcal{P}$ is the state transition and $\mathcal{R}$ denotes the reward function. $\gamma$ is the discount factor. Unlike MFRL algorithms whose state transition $\mathcal{P}$ and reward function $\mathcal{R}$ are unknown, MBRL methods first learn a model of the environment $\operatorname{Model}(S, A)$ and then leverage the learned model to improve value or policy optimization, hence boosting sample efficiency. In the traffic signal control problem, the reward function $\mathcal{R}$ and the state transition $\mathcal{P}$ are learned using supervised learning with some real transitions $\left\{\left(s, a, s^{\prime}, r\right)\right\}$, where $s, a, s^{\prime}, r$ are the current state, selected action, next state, and reward, respectively.

## IV. Methodology

This paper employs model-based reinforcement learning (MBRL) to learn an ensemble of models of the intersection environment and then uses meta learning to learn the optimal initialization parameters that fit target tasks well with a few training steps. In this section, the MDP formulation is first introduced. Next, we present the learning process of the ensemble of intersection models, followed by the model-based meta-reinforcement learning (MBMRL) framework adopted in this study. Finally, the implementation details are described.

## A. Markov Decision Process Formulation

The traffic light control problem can be formulated as a Markov Decision Process. Here, we present the detailed definitions for the state, action, and reward for our problem.

State In a real intersection, the environment state contains a series of variables. Following the MetaLight approach [7], this study considers the two most important state variables: (i) The number of vehicles waiting on each incoming lane except the right-turn lane since vehicles in the right-turn lane can generally turn right without being restricted by traffic light signals. (ii) The current phase of the traffic signal.

Action The only variables in an intersection model that are actively controlled are the alternation and duration of traffic lights on each incoming approach. For simplicity, this paper uses the phase selection for the next time period as the agent action. For a standard intersection with 4 two-lane approaches, the action space contains 8 actions (phases).

Reward Restricted by the delay in obtaining travel time, in this case, we take the opposite of the queue length $q_{k}$ on each incoming lane - an equivalent substitution of travel time [38], as the reward variable: $R=-q_{k}$.

## B. Learning of Intersection Models

For MBRL algorithms, the choice of the type of model which represents the dynamics of the environment is pivotal since the corresponding control policy will be influenced significantly by any flaw in the model [39]. Taking into account the characteristics of traffic flow, we choose long short-term memory (LSTM) to learn each model, since this architecture has shown good performance on time series prediction problems.

We use a function $M_{\phi}$ with parameters $\phi$ to represent the intersection model which predicts the reward $r$ and the next state $s^{\prime}$ according to the current state $s$ and selected action $a$. The learning objective for each model $M_{\phi_{i}}$ is to find the optimal $\phi_{i}$ that minimize the following $L_{2}$ loss:

$$
\min _{\phi_{i}} \frac{1}{\left|\mathcal{D}_{i}\right|} \sum_{\left(\boldsymbol{s}, \boldsymbol{a}, \boldsymbol{s}^{\prime}, \boldsymbol{r}\right) \in \mathcal{D}_{i}}\left\|\left(\boldsymbol{s}^{\prime}, \boldsymbol{r}\right)-M_{\phi_{i}}(\boldsymbol{s}, \boldsymbol{a})\right\|^{2}
$$

where $\mathcal{D}_{i}$ is the subset of randomly sampled transitions from the transition set $\mathcal{B}_{i}$. To further reduce model bias caused by deficiencies of the learned environment model, we adopt an ensemble of dynamic models of the environment [12]; We randomly initialize the parameters of every model and train different models with different samples of the transitions to reduce the correlation between different models. Additionally, new transitions sampled from the real environment are continuously used to retrain every model hence preventing the distributional shift problem [12].

## C. Meta-Reinforcement Learning on Learned Intersection Models

Meta-learning, also known as learning to learn, aims to enable the machine learning agent to learn fast. Model-Agnostic Meta-Learning (MAML) is a well-known metalearning method that which aims to learn a good model initialization [19]. In this work, we propose to tackle the traffic signal control problem with a MAML-based meta-learning MetaLight (Zang et al. 2020), and model-based RL. With the ensemble of intersection models $\left\{M_{\phi_{1}}, M_{\phi_{2}}, \ldots, M_{\phi_{N}}\right\}$, we formulate each traffic signal control task as an MDP which is expressed as $\left\langle\mathcal{S}, \mathcal{A}, M_{\phi_{i}}, \gamma\right\rangle$.

We utilize a function $f_{\theta}$ with parameters $\theta$ to represent the meta policy (meta learner) which maps the current state to the action output. Accordingly, for each task, the adapted policy (base learner) is defined as the function $f_{\theta_{i}^{\prime}}$ with parameters $\theta_{i}^{\prime}$. The meta-training objective is to learn the initialization parameters $\theta$ to optimize the performance of each adapted policy $f_{\theta_{i}^{\prime}}$ on the corresponding task, which can be expressed as minimizing the following loss:

```
Algorithm 1 Meta Training of ModelLight
    Require: Distribution over training tasks \(p(\mathcal{T})\); adaptation step
    size \(\alpha\); meta step size \(\beta\); meta update frequency \(m\); number of
    real transitions \(T\); number of imaginary transitions \(N\); number of
    meta training rounds \(H\)
    Randomly initialize meta policy \(f_{\theta}\) with parameter \(\theta\)
    for \(h=1,2, \ldots, H\) do
        Randomly sample batch of tasks \(\mathcal{T}_{i} \sim p(\mathcal{T})\); initialize transition
        set \(\mathcal{B}_{i}\) to \(\emptyset\)
        for \(t=1, m+1, \ldots, T\) do
            \(\theta_{i}^{\prime} \leftarrow \theta\)
            for \(t^{\prime}=t, t+1, \ldots, \min (t+m-1, T)\) do
                for Each task \(\mathcal{T}_{i}\) do
                    Generate real transitions into \(\mathcal{B}_{i}\) and sample transitions
                    \(\mathcal{D}_{i}\) using \(f_{\theta_{i}^{\prime}}\)
                    Evaluate \(\nabla_{\theta_{i}^{\prime}} \mathcal{L}_{\mathcal{T}_{i}}\left(f_{\theta_{i}^{\prime}}\right)\) using transitions \(\mathcal{D}_{i}\) and Equa-
                    tion 3
                    Compute updated parameters with gradient descent
                    \(\theta_{i}^{\prime} \leftarrow \theta_{i}^{\prime}-\alpha \nabla_{\theta_{i}^{\prime}} \mathcal{L}_{\mathcal{T}_{i}}\left(f_{\theta_{i}^{\prime}}\right)\)
                end for
            end for
            Sample transitions \(\mathcal{D}^{\prime}{ }_{i}\) from \(\mathcal{B}_{i}\)
            Update \(\theta \leftarrow \theta-\beta \nabla_{\theta} \sum_{i} \mathcal{L}_{\mathcal{T}_{i}}\left(f_{\theta_{i}^{\prime}}\right)\) using transitions \(\mathcal{D}_{i}^{\prime}\)
            and Equation 2 and 3
        end for
        Learn intersection models \(M_{\phi_{i}}\) with randomly
        sampled subset \(\mathcal{D}_{i}^{\prime \prime}\) from \(\mathcal{B}_{i}\) to minimize
        \(\min _{\phi_{i}} \frac{1}{\left|\mathcal{D}^{\prime \prime}{ }_{i}\right|} \sum_{\left(\boldsymbol{s}, \boldsymbol{a}, \boldsymbol{s}^{\prime}, \boldsymbol{r}\right) \in \mathcal{D}^{\prime \prime}{ }_{i}}\left\|\left(\boldsymbol{s}^{\prime}, \boldsymbol{r}\right)-M_{\phi_{i}}(\boldsymbol{s}, \boldsymbol{a})\right\|^{2}\)
        for \(t=1, m+1, \ldots, N\) do
            \(\theta_{i}^{\prime} \leftarrow \theta\)
            for \(t^{\prime}=t, t+1, \ldots, \min (t+m-1, N)\) do
                for Each intersection model \(M_{\phi_{i}}\) do
                Generate imaginary transitions into \(\mathcal{B}_{i}\) and sample
                    transitions \(\mathcal{E}_{i}\) using \(f_{\theta_{i}^{\prime}}\)
                Evaluate \(\nabla_{\theta_{i}^{\prime}} \mathcal{L}_{M_{\phi_{i}}}\left(f_{\theta_{i}^{\prime}}\right)\) using transitions \(\mathcal{E}_{i}\) and Equa-
                    tion 3
                    Compute adapted parameters with gradient descent
                    \(\theta_{i}^{\prime} \leftarrow \theta_{i}^{\prime}-\alpha \nabla_{\theta_{i}^{\prime}} \mathcal{L}_{M_{\phi_{i}}}\left(f_{\theta_{i}^{\prime}}\right)\)
                end for
            end for
            Sample imaginary transitions \(\mathcal{E}_{i}^{\prime}\) from \(\mathcal{B}_{i}\)
        Update \(\theta \leftarrow \theta-\beta \nabla_{\theta} \sum_{i} \mathcal{L}_{M_{\phi_{i}}}\left(f_{\theta_{i}^{\prime}}\right)\) using transitions \(\mathcal{E}_{i}^{\prime}\)
            and Equations 2 and 3
        end for
    end for
```

$$
\min _{\theta} \mathcal{L}\left(f_{\theta}\right)=\sum_{i=1}^{N} \mathcal{L}_{M_{\phi_{i}}}\left(f_{\theta_{i}^{\prime}}\right)
$$

With $\mathcal{L}_{M_{\phi_{i}}}\left(f_{\theta_{i}^{\prime}}\right)$ being the loss under the adapted policy $\theta_{i}^{\prime}$ and the intersection model $M_{\phi_{i}}$.

$$
\begin{aligned}
& \mathcal{L}_{M_{\phi_{i}}}\left(f_{\theta_{i}^{\prime}}\right)=\mathbb{E}_{a \sim f_{\theta_{i}^{\prime}}(a \mid s) ; s^{\prime}, r \sim M_{\phi_{i}}(s, a)} \\
& {\left[\left(r+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime} ; f_{\hat{\theta}_{i}}\right)-Q\left(s, a ; f_{\theta_{i}^{\prime}}\right)\right)^{2}\right]}
\end{aligned}
$$

where $Q\left(s^{\prime}, a^{\prime} ; f_{\hat{\theta}_{i}}\right)$ denotes the value function of the next action $a^{\prime}$ under the next state $s^{\prime}$ for a given policy $f_{\hat{\theta}_{i}}$, and $\hat{\theta}_{i}$ is the parameters of the target network. $Q\left(s, a ; f_{\theta_{i}^{\prime}}\right)$ is the value function of the selected action $a$ under the current state $s$ for policy $f_{\theta_{i}^{\prime}}$.

We use imaginary transitions generated by each intersection model $M_{\phi_{i}}$ with adapted policy $f_{\theta_{i}^{\prime}}$ to update the parameters $\theta_{i}^{\prime}$ of adapted policy, which can be formulated as $\theta_{i}^{\prime} \leftarrow$ $\theta_{i}^{\prime}-\alpha \nabla_{\theta_{i}^{\prime}} \mathcal{L}_{M_{\phi_{i}}}\left(f_{\theta_{i}^{\prime}}\right)$, where $\alpha$ is the adaptation step size. We then update the initialization parameters $\theta$ of meta policy with newly sampled imaginary transitions:

$$
\theta \leftarrow \theta-\beta \nabla_{\theta} \sum_{i=1} \mathcal{L}_{M_{\phi_{i}}}\left(f_{\theta_{i}^{\prime}}\right)
$$

where $\beta$ denotes the meta step size.

## D. Algorithm Implementation

In this paper, we propose ModelLight to tackle the traffic signal control problem. There are two main phases for ModelLight, i.e., meta training and meta testing phases. Pseudocode for the meta training phase of ModelLight is presented in Algorithm 1. The meta training phase can be further split into 3 parts: (i) meta training in real world, (ii) learning intersection models, and (iii) meta training in intersection models. We first randomly select a batch of training tasks $\mathcal{T}_{i}$ from the training task distribution $p(\mathcal{T})$. (i) Then, we employ the meta policy $f_{\theta}$ with initialization parameters in real world $\theta$ to obtain real transitions into a transition set $\mathcal{B}_{i}$ for each task $\mathcal{T}_{i}$. The adapted parameters $\theta_{i}^{\prime}$ are then updated using some sampled real transitions $\mathcal{D}_{i}$. When updating the initialization parameters $\theta$, some new transitions $\mathcal{D}^{\prime}{ }_{i}$ are sampled from the transition set $\mathcal{B}_{i}$ and used to calculate the gradients. (ii) After interacting with the real environment, we learn an ensemble of intersection models $M_{\phi_{i}}$ using some newly sampled real transitions $\mathcal{D}^{\prime \prime}{ }_{i}$. (iii) In the subsequent process, the learned intersection models are utilized to generate imaginary transitions for another meta training iteration which are similar to the meta training in real world. In the meta testing phase, we apply the meta policy with the learned optimal initialization parameters $\theta$ for adaptation training. With a small number of interactions with the real environment and gradient updates, the desired adapted policy with the updated adapted parameters will be obtained.

In the implementation, we use a value-based algorithm, i.e., Deep Q Network (DQN) [40], to optimize our policy. FRAP++ [7], an improved FRAP model which is composed of embedding and convolutional layers, is used as the value network. The approximators we adopt to represent intersection models are LSTMs with a shared network structure, where one head outputs predicted $s^{\prime}$, and another generates $r$. The network consists of an input layer with 16 input nodes, a two-layer LSTM with 16 and 64 hidden nodes, and a onelayer fully-connected neural network with 9 output nodes. The Adam optimizer is used to train the networks. The number of models in the ensemble is the same as the number of total different training tasks, and we use real transitions from each task to train the corresponding model. The adaptation and meta step size are both set as 0.001. The numbers of real transitions and imaginary transitions for each episode are both 360, which represents 3600s interaction with the environment. In meta test phase, the initial model will be adaptively trained for 1 episode. To ensure reproducibility, more hyperparameter details are given in Table I. Inspired by [17], we apply the

TABLE I
Values of hyperparameters for reproduction.
| Hyperparameter | Value |
| :--- | :--- |
| Number of meta training rounds $H$ | 100 |
| Number of training epochs for LSTM | 200 |
| Number of randomly sampled tasks per round | 2 |
| Number of real transitions per task per round $(T)$ | 360 |
| Number of imaginary transitions per task per round $(N)$ | 360 |
| Number of sampled real transitions for model training | 300 |
| Batch size of real transitions for policy training | 30 |
| Batch size of imaginary transitions for policy training | 100 |
| Adaptation step size $\alpha$ | 0.001 |
| Meta step size $\beta$ | 0.001 |
| Meta update frequency $m$ | 10 |
| Optimizer for intersection model training | Adam |
| Optimizer for Q-network training | SGD |
| Initial epsilon parameter of $\epsilon$-greedy | 0.8 |
| Minimum epsilon parameter of $\epsilon$-greedy | 0.2 |
| Updating frequency of target network | 5 |


short rollouts technique to reduce compounding errors in learned models. Every 36 time steps we randomly sample a starting state from the transition set when generating imaginary transitions via the learned intersection models. Differing from some Dyna-style MBRL algorithms, in this study, the sampled real transitions are also exploited for meta training to further mitigate compounding errors.

## V. Experiments

Experiments were conducted using the commonly used simulator, CityFlow ${ }^{1}$, on a cloud cluster with 2 x Intel E5-2683 v4 Broadwell @ 2.1GHz CPU. In this work, we use CityFlow to simulate the real environment. The transitions generated from simulator are referred to as real transitions, which represent interactions with the real environment. The transitions generated by the learned intersection models are referred to as imaginary transitions [12]. These experiments aim to answer several questions: Q1 Does the ModelLight boost learning efficiency and lead to better performance on tasks similar to training tasks? Q2 Does ModelLight also improve learning efficiency and performance on tasks distinct from the training tasks? Q3 Does ModelLight well addresses tasks with varying action spaces? Q4 How does ModelLight compare to state-of-the-art meta-learning methods? Q5 Does ModelLight further mitigate reliance on interactions with the real environment?

Considering the comprehensive and sophisticated experimental settings of MetaLight [7], we employ four realworld datasets (traffic flow and roadnet data) from it; $D_{\text {Jinan }}, D_{\text {Hangzhou }}, D_{\text {Atlanta }}$, and $D_{\text {LosAngeles }}$, which are from four different cities: Jinan, Hangzhou, Atlanta, and LosAngeles, respectively. We also adopt a number of the phase settings from MetaLight. Specifically, as shown in Figure 2, intersection with ten different phase settings were used in the experiment, including one 8-phase intersection, four different 4-phase intersections, and five different 6-phase intersections. In order to handle the varying size of the action space caused

[^1]| Phase Setting | ![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-5.jpg?height=65&width=58&top_left_y=217&top_left_x=1219) | ![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-5.jpg?height=67&width=62&top_left_y=217&top_left_x=1305) | ![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-5.jpg?height=65&width=57&top_left_y=218&top_left_x=1393) | ![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-5.jpg?height=65&width=60&top_left_y=217&top_left_x=1477) | ![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-5.jpg?height=67&width=53&top_left_y=217&top_left_x=1566) | ![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-5.jpg?height=57&width=60&top_left_y=217&top_left_x=1651) | ![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-5.jpg?height=67&width=64&top_left_y=217&top_left_x=1738) | ![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-5.jpg?height=65&width=57&top_left_y=217&top_left_x=1828) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 4a |  |  |  |  |  |  |  |  |
| 4b |  |  |  |  |  |  |  |  |
| 4c |  |  |  |  |  |  |  |  |
| 4d |  |  |  |  |  |  |  |  |
| 6a |  |  |  |  |  |  |  |  |
| 6b |  |  |  |  |  |  |  |  |
| 6c |  |  |  |  |  |  |  |  |
| 6d |  |  |  |  |  |  |  |  |
| 6e |  |  |  |  |  |  |  |  |
| 8 |  |  |  |  |  |  |  |  |

Fig. 2. Ten different phase settings. Yellow represents phase setting 1 (PS1) and blue represents phase setting 2 (PS2).

by different phase settings and solve potential intersections with different lanes, we follow the settings of FRAP++ [7] by sharing parameters of embedding layers across lanes and fixing the number of 1 × 1 convolutions.

In the meta training phase, 20 different intersection scenarios with phase setting (PS) 1 from $D_{\text {Hangzhou }}$ are utilized to train our policy, including 3*4a, 3*4b, 3*6a, 3*6b, 3*6c and 5*8, where 4a, 4b, 6a, 6b, 6c and 8 are phase settings of PS1. To evaluate how ModelLight performs, we use 3 task settings in meta test phase. In Task 1, 12 intersection scenarios with PS1 from $D_{\text {Hangzhou }}$ are adopted, which studies the performance on scenarios similar to meta training scenarios except for traffic flow. Task 2 is conducted for the evaluation of performance on scenarios from different cities but with the same phase settings as meta training scenarios, where six different intersection scenarios with PS1 from $D_{\text {Jinan }}, D_{\text {Atlanta }}$, and $D_{\text {LosAngeles }}$ are used for meta testing. In Task 3, we further test how ModelLight performs on a challenging setting. Scenarios are sampled from different cities with different phase settings, where 10 intersection scenarios with PS2 from $D_{\text {Jinan }}, D_{\text {Atlanta }}$, and $D_{\text {LosAngeles }}$ are used for meta testing.

To verify the superiority and effectiveness of ModelLight on traffic signal control problems, several state-of-the-art baselines are used as comparison.

- FRAP++ [7] is the adapted policy of ModelLight. FRAP++ is directly applied to the 3 test tasks with random initialization parameters.
- MAML [19] combines the original FRAP with MAML framework.
- MetaLight [7] learns a good initialization of FRAP++ using an adapted MAML method and is shown to be superior than other baselines in most of the traffic scenarios.

The travel time, a widely adopted traffic measurement which is defined as the average travel time that vehicles spend on approaching lanes (in seconds), is used as the evaluation index to evaluate the performance of different methods under different experimental scenarios.

## A. Adapted Performance

In this experiment, we evaluate how ModelLight compares to other traffic signal control methods when using the same

TABLE II
Adapted performance of different methods on Task 1 (PS1). Each result (mean ± standard deviation) represents the average travel time of 2 scenarios and 5 random seeds. The improvement is calculated by comparing ModelLight with the best baseline.
| Phase Setting | 4a | 4b | 6a | 6b | 6c | 8 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FRAP++ | $96.88 \pm 14.58$ | $259.56 \pm 61.37$ | $413.96 \pm 262.72$ | $724.24 \pm 229.17$ | $294.03 \pm 158.16$ | $99.59 \pm 15.97$ |
| MAML | $98.51 \pm 12.43$ | $257.38 \pm 61.96$ | $353.40 \pm 262.96$ | $528.55 \pm 213.03$ | $450.07 \pm 97.58$ | $112.95 \pm 24.77$ |
| MetaLight | $88.30 \pm 6.46$ | $284.28 \pm 73.94$ | $119.49 \pm 29.15$ | $375.64 \pm 101.10$ | $\mathbf{1 2 2 . 8 9} \pm 11.65$ | $98.07 \pm 9.06$ |
| ModelLight | $80.23 \pm 3.58$ | $\mathbf{2 4 5 . 4 5} \pm 16.59$ | $114.35 \pm 31.52$ | $\mathbf{3 2 5 . 4 9} \pm 50.48$ | $128.85 \pm 17.07$ | $\mathbf{9 5 . 2 9} \pm 11.78$ |
| Improvement | 9.14\% | 4.64\% | 4.30\% | 13.35\% | - | 2.83\% |


TABLE III
Adapted performance of different methods on Task 2 (PS1) AND 3 (PS2). Each RESULT REPRESENTS THE AVERAGE TRAVEL TIME OF scenarios from the same city. ModelLight shows superior performance on all cases. (LA: Los Angeles, AT: Atlanta, JN: Jinan.)
| City | Task 2 (PS1) |  |  | Task 3 (PS2) |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | LA | AT | JN | LA | AT | JN |
| FRAP++ | $148.80 \pm 38.24$ | $271.45 \pm 16.54$ | $371.76 \pm 151.29$ | $553.60 \pm 194.96$ | $532.31 \pm 61.89$ | $357.15 \pm 131.67$ |
| MAML | $134.74 \pm 38.04$ | $524.00 \pm 124.50$ | $284.31 \pm 102.23$ | $686.71 \pm 112.87$ | $640.07 \pm 70.33$ | $502.28 \pm 98.64$ |
| MetaLight | $115.55 \pm 33.27$ | $248.83 \pm 39.47$ | 152.64 ± 40.50 | $402.55 \pm 116.77$ | $455.85 \pm 144.88$ | $179.56 \pm 47.83$ |
| ModelLight | $86.28 \pm 7.05$ | $\mathbf{2 2 0 . 7 4} \pm 21.41$ | $\mathbf{1 2 6 . 3 7} \pm 14.10$ | $\mathbf{3 6 7 . 3 0} \pm 35.93$ | $\mathbf{4 4 9 . 2 8} \pm 115.77$ | $\mathbf{1 4 5 . 7 0} \pm 16.61$ |
| Improvement | 25.33\% | 11.29\% | 17.21\% | 8.76\% | 1.44\% | 18.86\% |


number of interactions with simulator (real transitions) on 3 tasks. 100 training rounds (100 pass over all the dataset) are applied for meta-learning methods (MAML, MetaLight, and ModelLight) and a 3600 -second test is conducted for all methods.

Table II and III reports the performance (average travel time ± standard deviation) of different methods on 3 tasks. Lower average travel time with lower standard deviation denotes better performance. MetaLight is the second-best algorithm and shows better performance when compared with FRAP++ and MAML in most cases. ModelLight outperforms all baselines in five out of six cases of Task 1 and all six cases of Task 2 and 3, yielding average improvements of 5.71\%, 17.94\% and 9.69\% in terms of average travel time for Task 1, 2 and 3 respectively when compared with the best baseline (Q3, Q4). Furthermore, ModelLight achieves the lowest standard deviation in the vast majority of the scenarios, which implies the superior reliability of ModelLight. In most cases, given that model error can significantly influence the final performance of model-based RL, MFRL methods generally achieve similar or better asymptotic performance as MBRL as long as the number of training rounds is not limited [13], [16]. However, our MBRL method can outperform MFRL method when the number of training round is limited considering that an infinite amount of training is not feasible in a real intersection. Additionally, MAML generates similar results as FRAP++, while the other two meta-learning methods, MetaLight and ModelLight, greatly surpass the performance of FRAP++ on both tasks, which addresses Q1 and Q2.

Figures 3 and 4 illustrate learning curves in the meta testing phase for 3 tasks. As we can see, ModelLight shows not only faster convergence rates but also the lowest average travel time among all the methods. Additionally, the variances of performance with 5 random seeds for ModelLight and Metalight are much smaller than those for MAML and FRAP++, which indicates that MAML and FRAP++ are more easily influenced by random seed values while ModelLight and MetaLight are more stable.

![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-6.jpg?height=741&width=877&top_left_y=1021&top_left_x=1083)
Fig. 3. Comparison of adapted performance on Task 1. The duration of an episode is 3600s. Travel time curves with means and variances of 5 random seeds are illustrated.

## B. Sample Efficiency

In this experiment, we test how ModelLight performs using only one-tenth of the interactions with the simulator that other meta-learning methods use. Given that the number of interactions with the simulator is fixed for each training round, we train ModelLight only for 10 training rounds and evaluate its performance on the 3 tasks. The best baseline, MetaLight, is used for comparison, with both 100 and 10-round training.

As illustrated in Table IV and V. ModelLight trained with only 10 training rounds achieves comparable results to the best baseline (MetaLight trained with 100 training rounds) on 3 tasks, even better results on task 2, which demonstrates the improvement in sample efficiency of ModelLight. In practice, with only one-tenth of the training rounds, we can learn a better initialization for meta test, which further mitigates the

TABLE IV
Performance of different methods with different training rounds on Task 1 (PS1). ModelLight trained with 10 rounds generates comparable performance to MetaLight (best baseline) trained with 100 rounds.
| Phase Setting | 4a | 4b | 6a | 6b | 6c | 8 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MetaLight-100r | $88.30 \pm 6.46$ | $284.28 \pm 73.94$ | $119.49 \pm 29.15$ | $375.64 \pm 101.10$ | $\mathbf{1 2 2 . 8 9} \pm 11.65$ | $\mathbf{9 8 . 0 7} \pm 9.06$ |
| MetaLight-10r | $106.77 \pm 22.00$ | $498.51 \pm 203.81$ | $248.83 \pm 78.26$ | $542.22 \pm 130.94$ | $267.16 \pm 75.84$ | $227.62 \pm 98.59$ |
| ModelLight-10r | $84.81 \pm 6.13$ | $\mathbf{2 6 9 . 4 4} \pm 95.08$ | $\mathbf{1 1 8 . 5 0} \pm 28.87$ | $\mathbf{3 5 8 . 9 1} \pm 68.81$ | $158.77 \pm 84.19$ | $101.25 \pm 22.94$ |
| Improvement | 3.95\% | 5.22\% | 0.83\% | 4.45\% | - | - |


TABLE V
Performance of different methods with different training rounds on Task 2 (PS1) and 3 (PS2). ModelLight outperforms MetaLight when both are trained with 10 rounds in task 2, and shows comparable performance on task 3.
| City | Task 2 (PS1) |  |  | Task 3 (PS2) |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | LA | AT | JN | LA | AT | JN |
| MetaLight-100r | $115.55 \pm 33.27$ | $248.83 \pm 39.47$ | $152.64 \pm 40.50$ | $402.55 \pm 116.77$ | $\mathbf{4 5 5 . 8 5} \pm 144.88$ | $\mathbf{1 7 9 . 5 6} \pm 47.83$ |
| MetaLight-10r | $200.89 \pm 113.66$ | $369.41 \pm 120.01$ | $355.07 \pm 167.37$ | $598.58 \pm 192.13$ | $782.03 \pm 183.73$ | $390.15 \pm 135.85$ |
| ModelLight-10r | $\mathbf{9 7 . 5 9} \pm 18.20$ | $\mathbf{2 0 7 . 0 4} \pm 5.50$ | $\mathbf{1 3 8 . 4 1} \pm 30.87$ | $\mathbf{3 7 6 . 5 5} \pm 68.78$ | $470.11 \pm 110.85$ | $229.58 \pm 99.98$ |
| Improvement | 15.54\% | 16.79\% | 9.32\% | 6.46\% | - | - |


![](https://cdn.mathpix.com/cropped/2ca97c57-1bc4-4e03-bcd0-8edf16dba032-7.jpg?height=741&width=879&top_left_y=969&top_left_x=165)
Fig. 4. Comparison of adapted performance on Task 2 and 3. Performance of four scenarios is selected to present. Parts of curves that are out of range are excluded in the selected figures.

reliance on real transitions thus making our proposed method more suitable for traffic signal control issues (Q5).

To eliminate the possibility of overfitting caused by training iterations, we also report the average travel time of MetaLight with 10-round training. It can be seen that MetaLight-10r generates the worst performance, which indicates that MetaLight performs better with more training rounds within a certain range, thus MetaLight trained with 100 rounds can be regarded as the best baseline.

## C. Ablation Study

To further study the design of ModelLight, we conduct several experiments via varying the structure or hyperparameters.

Ensemble of model vs. single global model In this paper, an ensemble of intersection models are learned to mitigate the model bias. To verify its effectiveness, we compare ModelLight with an experiment with only one dynamics model. Both methods are trained for 10 training rounds. Results show that ModelLight with an ensemble of models improves performance by an average of 14.54\%, 19.52\% and 14.08\% on Task 1, 2 and 3, respectively.

Short rollouts and random starts The short rollouts method helps alleviate compounding errors and random starts ensure exploration. To examine whether these techniques are helpful and which length of rollouts (denoted as $L$ ) works the best, we set $L=36$ as default and change $L$ to 10, 120, 360. To eliminate the impact of the total number of imaginary transitions, we keep it the same among these four experiments. Therefore, when $L$ is set to 360, the short rollouts method is equivalently abandoned. Results show that $L=360$ performs the worst, $L=10$ is slightly worse, while $L=120$ achieves similar results as $L=36$.

Approximator of the dynamics model A few choices of the dynamics model are evaluated in our study, including Gaussian Process, fully-connected neural network, and LSTM. The experimental results show that ModelLight with LSTM outperforms other methods in terms of travel time with fewer training parameters.

## VI. Conclusion and Discussion

This paper presents ModelLight, a novel model-based metareinforcement learning method for solving traffic signal control problems. ModelLight takes advantage of model-based reinforcement learning and meta-learning to improve the adapted performance and sample efficiency. To mitigate model bias, an ensemble of dynamics models are learned to generate imaginary transitions for policy training. We use short rollouts and random starts for generating imaginary transitions to further reduce compounding model error. Our experiments demonstrate that ModelLight can improve data efficiency compared with other reinforcement learning-based control methods. Furthermore, ModelLight can achieve even better performance with much less interaction with the real environment, which can be very useful in real-world applications. It is also worth noting that the proposed method can be adapted to different intersection types as long as the state and action settings are adjusted accordingly. In the future, we plan to
combine transfer learning with ModelLight to further improve the data efficiency and study the performance of ModelLight on more types of intersection models.

## References

[1] H. Wei, G. Zheng, H. Yao, and Z. Li, "Intellilight: A reinforcement learning approach for intelligent traffic light control," in Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2018, pp. 2496-2505.
[2] S. Quadri, M. Gokce, and E. Oner, "State-of-art review of traffic signal control methods: challenged and opportunities," European Transport Research Review, vol. 12, p. 55, 2020.
[3] N. H. Gartner, C. Stamatiadis, and P. J. Tarnoff, "Development of advanced traffic signal control strategies for intelligent transportation systems: Multilevel design," in Transportation Research Record. Transportation Research Board, 1995, pp. 98-105.
[4] P. Lowrie, "SCATS-A Traffic Responsive Method of Controlling Urban Traffic. Roads and Traffic Authority, Sydney," New South Wales, Australia, 1990.
[5] A. Oroojlooy, M. Nazari, D. Hajinezhad, and J. Silva, "Attendlight: Universal attention-based reinforcement learning model for traffic signal control," in Advances in Neural Information Processing Systems, 2020, 2020. [Online]. Available: https://proceedings.neurips.cc/paper/ 2020/hash/29e48b79ae6fc68e9b6480b677453586-Abstract.html
[6] G. Zheng, Y. Xiong, X. Zang, J. Feng, H. Wei, H. Zhang, Y. Li, K. Xu, and Z. Li, "Learning phase competition for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1963-1972.
[7] X. Zang, H. Yao, G. Zheng, N. Xu, K. Xu, and Z. Li, "Metalight: Value-based meta-reinforcement learning for traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, New York, NY, 2020, pp. 1153-1160.
[8] S. G. Rizzo, G. Vantini, and S. Chawla, "Time critic policy gradient methods for traffic signal control in complex and congested scenarios," in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, 2019, pp. 1654-1664.
[9] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, New York, NY, 2020, pp. 3414-3421.
[10] Z. Yu, S. Liang, L. Wei, Z. Jin, J. Huang, D. Cai, X. He, and X.-S. Hua, "Macar: Urban traffic light control via active multi-agent communication and action rectification," in IJCAI=PRICAI, Yokahama, Japan, 2020, pp. 2491-2497.
[11] X. Wang, L. Ke, Z. Qiao, and X. Chai, "Large-scale traffic signal control using a novel multiagent reinforcement learning," IEEE Transactions on Cybernetics, vol. 51, pp. 174-187, 2020.
[12] I. Clavera, J. Rothfuss, J. Schulman, Y. Fujita, T. Asfour, and P. Abbeel, "Model-based reinforcement learning via meta-policy optimization," in Conference on Robot Learning. PMLR, 2018, pp. 617-629.
[13] K. Chua, R. Calandra, R. McAllister, and S. Levine, "Deep reinforcement learning in a handful of trials using probabilistic dynamics models," in Advances in Neural Information Processing Systems, 2018, pp. 4754-4765.
[14] T. Kurutach, I. Clavera, Y. Duan, A. Tamar, and P. Abbeel, "Modelensemble trust-region policy optimization," International Conference on Learning Representations 2018, 2018.
[15] N. O. Lambert, D. S. Drew, J. Yaconelli, S. Levine, R. Calandra, and K. S. Pister, "Low-level control of a quadrotor with deep model-based reinforcement learning," IEEE Robotics and Automation Letters, vol. 4, no. 4, pp. 4224-4230, 2019.
[16] A. Nagabandi, I. Clavera, S. Liu, R. S. Fearing, P. Abbeel, S. Levine, and C. Finn, "Learning to adapt in dynamic, real-world environments through meta-reinforcement learning," International Conference on Learning Representations, 2019.
[17] L. Kaiser, M. Babaeizadeh, P. Milos, B. Osinski, R. H. Campbell, K. Czechowski, D. Erhan, C. Finn, P. Kozakowski, S. Levine et al., "Model-based reinforcement learning for atari," International Conference on Learning Representations, 2019.
[18] M. Zhang, S. Vikram, L. Smith, P. Abbeel, M. Johnson, and S. Levine, "Solar: Deep structured representations for model-based reinforcement learning," in International Conference on Machine Learning. PMLR, 2019, pp. 7444-7453.
[19] C. Finn, P. Abbeel, and S. Levine, "Model-agnostic meta-learning for fast adaptation of deep networks," in International Conference on Machine Learning. PMLR, 2017, pp. 1126-1135.
[20] W. Genders and S. Razavi, "Policy analysis of adaptive traffic signal control using reinforcement learning," Journal of Computing in Civil Engineering, vol. 34, no. 1, p. 04019046, 2020.
[21] F. V. Webster, "Traffic signal settings," Road Research Laboratory, Dept. of Scientific and Industrial Research, London, UK, Tech. Rep., 1958, road Research Technical Paper No. 39.
[22] T. L. Thorpe and C. W. Anderson, "Tra c light control using sarsa with three state representations," Citeseer, Tech. Rep., 1996.
[23] B. Abdulhai, R. Pringle, and G. J. Karakoulas, "Reinforcement learning for true adaptive traffic signal control," Journal of Transportation Engineering, vol. 129, no. 3, pp. 278-285, 2003.
[24] S. Yang, B. Yang, H.-S. Wong, and Z. Kang, "Cooperative traffic signal control using multi-step return and off-policy asynchronous advantage actor-critic graph algorithm," Knowledge-Based Systems, vol. 183, p. 104855, 2019.
[25] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019, pp. 1913-1922.
[26] H. Zhang, M. Kafouros, and Y. Yu, "Planlight: Learning to optimize traffic signal control with planning and iterative policy improvement," IEEE Access, vol. 8, pp. 219 244-219 255, 2020.
[27] L. Zhu, P. Peng, Z. Lu, X. Wang, and Y. Tian, "Meta variationally intrinsic motivated reinforcement learning for decentralized traffic signal control," arXiv e-prints, pp. arXiv-2101, 2021.
[28] H. Zhang, C. Liu, W. Zhang, G. Zheng, and Y. Yu, "Generalight: Improving environment generalization of traffic signal control via meta reinforcement learning," in Proceedings of the 29th ACM International Conference on Information \& Knowledge Management, 2020, pp. 1783-1792.
[29] E. Langlois, S. Zhang, G. Zhang, P. Abbeel, and J. Ba, "Benchmarking model-based reinforcement learning," arXiv preprint arXiv:1907.02057, 2019.
[30] Y. Luo, H. Xu, Y. Li, Y. Tian, T. Darrell, and T. Ma, "Algorithmic framework for model-based deep reinforcement learning with theoretical guarantees," International Conference on Learning Representations, 2019.
[31] R. S. Sutton, "Integrated architectures for learning, planning, and reacting based on approximating dynamic programming," in Machine learning proceedings 1990. Elsevier, 1990, pp. 216-224.
[32] A. V. Rao, "A survey of numerical methods for optimal control," Advances in the Astronautical Sciences, vol. 135, no. 1, pp. 497-528, 2009.
[33] A. Nagabandi, G. Kahn, R. S. Fearing, and S. Levine, "Neural network dynamics for model-based deep reinforcement learning with model-free fine-tuning," in 2018 IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2018, pp. 7559-7566.
[34] M. Deisenroth and C. E. Rasmussen, "Pilco: A model-based and data-efficient approach to policy search," in Proceedings of the 28th International Conference on machine learning (ICML-11), 2011, pp. 465-472.
[35] Y. Chebotar, M. Kalakrishnan, A. Yahya, A. Li, S. Schaal, and S. Levine, "Path integral guided policy search," in 2017 IEEE international conference on robotics and automation (ICRA). IEEE, 2017, pp. 3381-3388.
[36] Y. Tassa, T. Erez, and E. Todorov, "Synthesis and stabilization of complex behaviors through online trajectory optimization," in 2012 IEEE/RSJ International Conference on Intelligent Robots and Systems. IEEE, 2012, pp. 4906-4913.
[37] Z. Huang, W. Heng, and S. Zhou, "Learning to paint with model-based deep reinforcement learning," in Proceedings of the IEEE International Conference on Computer Vision, 2019, pp. 8709-8718.
[38] G. Zheng, X. Zang, N. Xu, H. Wei, Z. Yu, V. Gayah, K. Xu, and Z. Li, "Diagnosing reinforcement learning for traffic signal control," arXiv preprint arXiv:1905.04716, 2019.
[39] P. Abbeel, M. Quigley, and A. Y. Ng, "Using inaccurate models in reinforcement learning," in Proceedings of the 23rd international conference on Machine learning, 2006, pp. 1-8.
[40] V. Mnih, K. Kavukcuoglu, D. Silver, A. A. Rusu, J. Veness, M. G. Bellemare, A. Graves, M. Riedmiller, A. K. Fidjeland, G. Ostrovski et al., "Human-level control through deep reinforcement learning," nature, vol. 518, no. 7540, pp. 529-533, 2015.


[^0]:    Xingshuai Huang, Di Wu, Benoit Boulet are with the Department of Electrical and Computer Engineering, McGill University; Email: xingshuai.huang@mail.mcgill.ca, di.wu5@mcgill.ca, benoit.boulet@mcgill.ca. Di Wu is the corresponding author.

    Michael Jenkin is with the department of Electrical Engineering and Computer Science, York University (e-mail: jenkin@eecs.yorku.ca).

[^1]:    ${ }^{1}$ https://cityflow-project.github.io

