# GeneraLight: Improving Environment Generalization of Traffic Signal Control via Meta Reinforcement Learning 

Chang Liu*<br>only-changer@sjtu.edu.cn<br>Shanghai Jiao Tong University<br>Shanghai, China

Huichu Zhang*<br>zhc@apex.sjtu.edu.cn<br>Shanghai Jiao Tong University<br>Shanghai, China

Weinan Zhang<br>wnzhang@apex.sjtu.edu.cn<br>Shanghai Jiao Tong University<br>Shanghai, China

Guanjie Zheng<br>gjz5038@ist.psu.edu<br>The Pennsylvania State University<br>University Park, United States

Yong Yu<br>yyu@apex.sjtu.edu.cn<br>Shanghai Jiao Tong University<br>Shanghai, China


#### Abstract

The heavy traffic congestion problem has always been a concern for modern cities. To alleviate traffic congestion, researchers use reinforcement learning (RL) to develop better traffic signal control (TSC) algorithms in recent years. However, most RL models are trained and tested in the same traffic flow environment, which results in a serious overfitting problem. Since the traffic flow environment in the real world keeps varying, these models can hardly be applied due to the lack of generalization ability. Besides, the limited number of accessible traffic flow data brings extra difficulty in testing the generalization ability of the models. In this paper, we design a novel traffic flow generator based on Wasserstein generative adversarial network to generate sufficient diverse and quality traffic flows and use them to build proper training and testing environments. Then we propose a meta-RL TSC framework GeneraLight to improve the generalization ability of TSC models. GeneraLight boosts the generalization performance by combining the idea of flow clustering and model-agnostic meta-learning. We conduct extensive experiments on multiple real-world datasets to show the superior performance of GeneraLight on generalizing to different traffic flows.


## CCS CONCEPTS

- Information systems → Data mining; Traffic analysis.


## KEYWORDS

Traffic Signal Control, Environment Generalized Model, Meta Reinforcement Learning, Generative Adversarial Network

ACM Reference Format:
Chang Liu, Huichu Zhang, Weinan Zhang, Guanjie Zheng, and Yong Yu. 2020. GeneraLight: Improving Environment Generalization of Traffic Signal Control via Meta Reinforcement Learning. In Proceedings of the 29th ACM

[^0]Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than ACM must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org.
CIKM '20, October 19-23, 2020, Virtual Event, Ireland
© 2020 Association for Computing Machinery.
ACM ISBN 978-1-4503-6859-9/20/10…\$15.00
https://doi.org/10.1145/3340531.3411859

International Conference on Information and Knowledge Management (CIKM '20), October 19-23, 2020, Virtual Event, Ireland. ACM, New York, NY, USA, 11 pages. https://doi.org/10.1145/3340531.3411859

## 1 INTRODUCTION

With the rapid development of cities, the traffic congestion problem has become more and more severe, which significantly affects people's daily lives. Optimizing traffic signal control (TSC) systems is an important way to alleviate traffic congestion [34].

Regarding TSC as a sequential decision-making problem, researchers have recently started to explore the TSC solutions with reinforcement learning (RL), and have achieved promising results [7, 22-25, 29]. Like the solutions of RL for game playing [21], these methods train the TSC policy in a traffic simulator with a traffic flow, and test the solution using the same traffic flow just like playing the same game. However, the real-world situation is much more complicated as the traffic flow is always changing. Figure 1 shows the real traffic flow of a single intersection in Hangzhou, China during three time periods. For each route, we count the number of vehicles in each time interval. As can be easily observed, the traffic flow varies a lot for different time periods. Obviously, under current settings, the aforementioned models are prone to overfitting to one traffic flow environment, and their performance may severely

![](https://cdn.mathpix.com/cropped/8aa434e4-e2ec-4ead-b001-b08070970708-01.jpg?height=449&width=604&top_left_y=1809&top_left_x=1218)
Figure 1: Traffic flow during three time periods (7-8a.m.;8-9a.m.;9-10a.m.) for a single intersection in Hangzhou, China. For each route, we count the number of vehicles in each time interval (10 minutes).

deteriorate if the traffic flow environment changes. This lack of generalization ability brings great difficulties of deploying these models to the real-world.

The only existing RL-based TSC algorithm that considers the generalization ability is MetaLight [26]. MetaLight aims to find a generalized model for any type of intersection and phase settings. For example, MetaLight can be trained on a four-way intersection environment while being tested on a three-way intersection. However, instead of different state and action spaces which can be solved with more training time, different traffic flow environments is more critical and practical. The deployed TSC model must have the ability to handle different patterns of traffic flow (heavy or light, uniform or non-uniform).

In this paper, we aim at increasing the generalization ability of RL-based TSC algorithms to different traffic flow environments. To achieve this goal, we need to overcome two main challenges. First, the validation of a TSC algorithm may need a large amount of traffic data, whereas we can only acquire limited traffic data collected in the real-world due to the privacy and device accuracy issues. For example, in the single intersection data collected in Hangzhou, China ${ }^{1}$ [23, 29, 38], we only have eleven one-hour real traffic flows. If we simply test our model on all these eleven traffic flow environments, our model may just overfit to these environments. Another challenge is how our model can quickly adapt to different traffic flows as the flow distribution in real-world may vary a lot from regular time to rush hours, from one region to another. We hope the TSC model can quickly adapt to different traffic flow environments, especially those that the model has not been trained on.

In this paper, to address the limited data issue, we design a novel traffic flow generator based on Wasserstein generative adversarial network (WGAN) [15] to generate sufficient diverse and quality traffic flows within various similarity levels as the real-world traffic. Based on the generated traffic flows, we can set up traffic environments for training and testing. Furthermore, to improve the generalization ability, we propose GeneraLight, an enhanced model-agnostic meta-learning (MAML) framework. GeneraLight combines the idea of flow clustering [31] and the MAML-based meta reinforcement learning algorithm [8] which learns prior knowledge from the traffic flow environments in the training set to better adapt to the new traffic flow environments in the test set.

In summary, the technical contributions can be listed as follows.

- To the best of our knowledge, we are the first to improve the generalization ability of TSC models which aims to make TSC models generalize to different traffic flow environments.
- We design a WGAN-based flow generator to resolve the limited real data issue and build the train set and test set as a proper way to test the generalization ability of TSC methods.
- We propose GeneraLight to improve the generalization ability of TSC models, which combines the idea of flow clustering and meta RL. GeneraLight can quickly adapt to different flow environment.

## 2 RELATED WORK

Reinforcement Learning for Traffic Signal Control. Traffic signal control is an important topic in transportation field for

[^1] decades, which aims to optimize people's travel time by rescheduling the traffic signal plans. People in transportation fields have proposed many methods that highly rely on prior human knowledge [18, 33, 34]. Recently, using reinforcement learning to control the traffic signal has become a popular topic [32, 39]. Learningbased traffic signal control method is more general in application since it does not require any manually predefined signal plans. Earlier learning-based works mainly utilize the idea of tabular Q-learning with discrete state representations [1, 2].

Since the idea of deep reinforcement learning was proposed, people start to apply deep reinforcement learning methods to the TSC problem. IntelliLight [22] first uses DQN [21] to solve TSC problem. FRAP [29] focuses on improving model performance by reducing the exploration space. CoLight [23] proposes to use the multi-head attention [37] to coordinate the traffic signals in multi-intersection environment. DemoLight [25] proposes to let reinforcement learning agents learn from some simple models to speed up the training process. PressLight [24] redesigns the representation of state and reward, and get good performance in both single and multiple intersection environments. MPLight [7] successfully conduct experiments on the super-large road network of 2510 intersections.

However, the aforementioned RL methods have one common problem that they did not consider the generalization in different traffic environments. In most papers, they train their agents for many rounds in one environment and test their agents in the same environment. MetaLight [26] is the only exception which aims to train and test one agent for different intersections, such as train one agent on a four-way intersection and test it on a five-way intersection. MetaLight mainly focuses on the difference of action and observation spaces. In this paper, we aim to design a TSC model that can be generalized to different traffic flow environments.
Meta Reinforcement Learning. Meta reinforcement learning aims to solve a new reinforcement learning [35] environment by utilizing the experience learned from a set of environments. Early approaches use a recurrent network to learn from the experience in the training environments, such as RL2 [27] and [12]. Then, SNAIL [16] combines the idea of wavenet [36] and RL2 to better utilize historical information. EPG [17] uses a meta loss function to store the information of different environments. MetaGenRL [13] improves EPG by redesign the meta loss function by gradient descent to save training time. MAESN [3] adds noise as a part of the state to enhance the exploration ability of policy. Some people think robust optimization [9, 28] is also a possible solution. EPOPT [5] searches the environment in train set to find some hard environments, and optimize the policy on the hard environments. RARL [14] uses adversarial networks [11] to improve the robustness of model. People have recently proposed novel unsupervised learning-based models to improve the generalization ability [4, 6].

MAML [8] is the most popular meta-learning algorithm that aims to optimize the global parameter initialization, which significantly improves the effectiveness and efficiency of reinforcement learning in new environments. However, people find that only one global initialization is not enough for diverse environments: MU-MOMAML [19] uses environment-specific global initialization for different environments. HSML [10] aims to tailor the global initialization to each environment, by a hierarchical structure that
combines the embedding of environments and global initialization. In this paper, we follow the tailoring idea and propose GeneraLight, which combines the idea of flow clustering to better tailor the global initialization to different environments.

## 3 PRELIMINARIES

We first explain some key concepts in traffic signal control problem, which are widely accepted by previous work [7, 22-24, 29, 38].

- Roadnet. A roadnet $G$ is abstracted from some parts of the real city, including $N$ intersections and a number of roads connecting the intersections. Each road consists of several different lanes.
- Traffic Movement. For each intersection $i$, we denote the set of incoming lanes and outgoing lanes of an intersection as $L_{i n}$ and $L_{\text {out }}$ respectively. A traffic movement is defined as the traffic traveling across an intersection from one incoming lane $l_{1}$ to an outgoing lane $l_{2}$, which we denote as ( $l_{1}, l_{2}$ ).
- Phase. Traffic signals control the corresponding traffic movements, with the green signal indicating the movements are allowed and the red signal indicating the movements are prohibited. We denote the signal of movements as $a\left(l_{1}, l_{2}\right)$, where $a\left(l_{1}, l_{2}\right)=1$ indicates the green light is on for movement $\left(l_{1}, l_{2}\right)$, and $a\left(l_{1}, l_{2}\right)=0$ indicates the red light is on for movement $\left(l_{1}, l_{2}\right)$. Finally, a phase [29] is defined as the combination of several signals, as $\phi=\left\{\left(l_{1}, l_{2}\right) \mid a\left(l_{1}, l_{2}\right)=1\right\}$, where $l_{1} \in L_{\text {in }}$ and $l_{2} \in L_{\text {out }}$.
- Traffic Flow. Traffic flow V consists of vehicle movements. For each vehicle $i$, we have $r_{i}$ which is the route it follows and departure time $t_{i}$. To get a global picture of each traffic flow, we define $R$ as the set of different routes and partition departure time $t$ into $T$ time intervals and use a two-dimensional $|R| \times T$ vector to define the statistics of a particular traffic flow $\mathbf{V}$ where we count the vehicles of each route $r$ in each time interval $t$, shown as
$$
\begin{aligned}
\mathrm{V} & =\left[\mathrm{V}^{1}, \mathrm{~V}^{2}, \cdots, \mathrm{~V}^{|R|}\right], \\
\mathrm{V}^{r} & =\left[V_{1}^{r}, V_{2}^{r}, \cdots, V_{T}^{r}\right] .
\end{aligned}
$$
In most previous RL-based TSC methods, traffic flow is unchanged and remains the same when training and testing.
- Traffic Environment. Based on given traffic flow, the traffic environment will push vehicles into the roadnet at the corresponding departure time, and simulate vehicles travelling in the roadnet following its route. TSC algorithms can control each traffic signal according to current traffics.
- Distribution of Traffic Flows. The traffic flow is always changing in the real world. Therefore, we regard the set of traffic flows as samples of a traffic flow distribution $D$. In particular, we regard the traffic flows in our dataset as the samples from the traffic flow distribution $D_{0}$ (0 denoting zero Wasserstein distance which will be explained soon).
- Distance between Traffic Flow Distributions. We use Wasserstein distance [15] to define the difference between a new traffic flow distribution $D_{d}$ and $D_{0}$, as Equation (2) shows
$$
\mathrm{W}-\operatorname{dis}\left(D_{d}\right)=W\left(D_{d}, D_{0}\right)=\inf _{\xi \in \Pi\left(D_{d}, D_{0}\right)} \mathbb{E}_{(x, y) \sim \xi}[\|x-y\|] .
$$
where $\prod\left(D_{d}, D_{0}\right)$ denotes the set of all joint distributions $\xi(x, y)$ whose marginals are respectively $D_{d}$ and $D_{0}$.

Problem Setting. In this paper, we focus on improving the generalization ability of TSC methods to different traffic flows. We first generate traffic flow distributions that have different Wasserstein distance between $D_{0}$ with the help of WGAN. We use subscripts to show different W-distance between $D_{0}$ of a new traffic flow distribution (e.g. $D_{0.1}$ ). We will introduce the detail of this WGAN module in Section 4.1. Agents are trained in the traffic environments using traffic flows sampled from $D_{0}$, and are tested in new traffic environments using traffic flows generated from $D_{\text {test }}$. The goal of agents is to minimize the average travel time (explained in 5.4) of all vehicles on both training and testing traffic flow distribution.

## 4 METHOD

In this section, we will introduce the main modules of our proposed method. First, we propose a WGAN-based model to generate the train and test traffic flow environments for our RL model. WGAN is known to be one of the state-of-the-art methods for fitting data distribution and generating new data [15]. Then, we briefly introduce our RL model for traffic signal control, based on a state-of-the-art method named PressLight [24]. Finally, to improve the generalization ability of the RL-based model, we combine the idea of flow clustering and model-agnostic meta-learning (MAML), and propose the enhanced meta reinforcement learning TSC algorithm GeneraLight. We will illustrate each of these three modules in the following sections.

### 4.1 WGAN-based Traffic Flow Generator

Due to the difficulty of collecting real data, there are only eleven different traffic flows in one of our datasets, which is obviously insufficient. Since traffic flow in the real world is always changing, we need to make sure our model can adapt to the traffic flows that are different from the traffic flows they have experienced when training. Therefore, we decide to use WGAN to generate more traffic flows given the collected ones. The fundamental idea of WGAN is to optimize the following two loss functions alternatively:

$$
\begin{aligned}
& L_{d}=\mathbb{E}_{x \sim D_{g}}[F(x)]-\mathbb{E}_{x \sim D_{r}}[F(x)] \\
& L_{g}=\mathbb{E}_{x \sim D_{r}}[F(x)]-\mathbb{E}_{x \sim D_{g}}[F(x)]=-\mathbb{E}_{x \sim D_{g}}[F(x)]
\end{aligned}
$$

where $L_{d}$ and $L_{g}$ denote the loss function of the discriminator and the generator respectively, $D_{r}$ and $D_{g}$ denote the distribution of real data and generated data respectively, $F$ is the neural network to be optimized. Note that in the loss function of the generator, the first term is removed since it is not related to the generator.

In our implementation, the output of the generator will be the generated traffic flows, with the format defined in Equation 1. Besides, we have made some modifications to make the model meet our requirements:
4.1.1 Proper Wasserstein Distance. The objective of WGAN is to reduce the Wasserstein distance (W-distance) between generated data distribution and real data distribution. However, in our problem, if the generated traffic flow distribution is too similar to $D_{0}$, there is no way to utilize generated traffic flow distribution to test the generalization ability of models. Therefore, we constrain the W-distance to a fixed number $\epsilon$ by changing the loss function of the generator, as Equation (4) shows. By this new loss function, the generator can generate traffic flow distribution that satisfies its W-distance between $D_{0}$ is a fixed number $\epsilon$.

$$
L_{g}=\left(W\left(D_{r}, D_{g}\right)-\epsilon\right)^{2}=\left(\mathbb{E}_{x \sim D_{r}}[F(x)]-\mathbb{E}_{x \sim D_{g}}[F(x)]-\epsilon\right)^{2}
$$

4.1.2 Other Constraints. Apart from the original Wasserstein distance, we also add more criteria to make the generated traffic flows more real. First, we add a constraint that the amount of vehicles in the generated traffic flow cannot vary more from the one in the dataset, to avoid the generator simply increasing the amount of vehicles to extend the Wasserstein distance. Then, we add another constraint to make sure the variation of vehicle count between two adjacent time intervals cannot be too drastic since vehicle count in the real world cannot vary dramatically in one-time interval. We add these two constraints into the loss function of the generator, represented by $L_{\text {sum }}$ and $L_{\text {delta }}$. The final loss function of the generator is the combination of all these losses, with $k_{1}$ and $k_{2}$ as hyperparameters of discount factors:

$$
L_{g}=\left(W\left(D_{r}, D_{g}\right)-\epsilon\right)^{2}+k_{1} \cdot L_{\text {sum }}+k_{2} \cdot L_{\text {delta }} .
$$

4.1.3 Implementation of the Discriminator. In the original design of WGAN, the neural network of the discriminator $F$ is implemented by several two-dimension convolution layers. However, in our problem, the relation of the vehicle count with the same routes is apparently more important than the relation of vehicle count with different routes. Therefore, we apply one-dimension convolution layers on the vehicle count vector of every route. Then, we let the results of 1-D convolution layers pass fully connected layers to learn the relations between different routes as:

$$
\begin{aligned}
& \text { for } m \text { in }[0,|R|): \\
& \boldsymbol{h}_{1}^{c}=\operatorname{Conv}\left(\boldsymbol{V}^{m}\right) \\
& \boldsymbol{e}^{m}=\operatorname{Conv}\left(\boldsymbol{h}_{1}^{c}\right) \\
& o=\boldsymbol{W}_{1} \cdot \boldsymbol{e}+\boldsymbol{b}_{1}
\end{aligned}
$$

where the convolution layers are configured with 1×5 filters, the stride of 1, and Sigmoid activation function.

With the help of the modified WGAN, we can generate traffic flow distributions, of which the Wasserstein distance to $D_{0}$ is a fixed number $\epsilon$. By setting $\epsilon$ to $0.005,0.01,0.05,0.1$, we can generate traffic flow distributions $D_{0.005}, D_{0.01}, D_{0.05}, D_{0.1}$, as the $D_{\text {test }}$ required in the problem definition. Note that we also use WGAN to expand the collected real traffic flows using samples from $D_{0}$. Figure 2 shows the framework of our WGAN-based traffic flow generator.

### 4.2 RL Model for Traffic Signal Control

In this subsection, we introduce the design of the RL agent and learning process with PressLight [24] as our backbone algorithm ${ }^{2}$. We first introduce the definition of state, action, and reward for the RL agent that controls an intersection. Note that our goal is to improve the generalization ability of TSC models, therefore, our GeneraLight framework can be compatible with all TSC models including PressLight.

- State (Observation). Our state includes the current phase $\phi$, the number of vehicles on each outgoing lane $x\left(l_{2}\right)\left(l_{2} \in L_{\text {out }}\right)$, and
[^2]![](https://cdn.mathpix.com/cropped/8aa434e4-e2ec-4ead-b001-b08070970708-04.jpg?height=354&width=799&top_left_y=286&top_left_x=1121)
Figure 2: The framework of the WGAN based traffic flow generator. By setting W -distance threshold $\epsilon$ to 0.005, 0.01, 0.05, 0.1, we can get the traffic flow distributions $D_{0.005}, D_{0.01}, D_{0.05}, D_{0.1}$ to build test traffic environments. Other than the real traffic flows in the dataset, we also utilize the generator to generate more similar traffic flows to build the training environments, by setting $\epsilon$ to 0 .

the number of vehicles on every incoming lane $x\left(l_{1}\right)\left(l_{1} \in L_{\text {in }}\right)$. Note that the definition of state can be apply to multi-intersection scenario, which equals to the definition of observation in multiagent RL.

- Action. The action of each agent is to choose the phase for the next time interval. In this paper, each agent has eight permissible actions, corresponding to eight phases that are generally accepted and reasonable in previous work. [29].
- Reward. We define the reward of each agent as the negative of the pressure on the intersection it controls, as Equation (7) shows.
$$
\begin{aligned}
w\left(l_{1}, l_{2}\right) & =\frac{x\left(l_{1}\right)}{x_{\max }\left(l_{1}\right)}-\frac{x\left(l_{2}\right)}{x_{\max }\left(l_{2}\right)}, \\
P_{i} & =\left|\sum_{\left(l_{1}, l_{2}\right) \in i} w\left(l_{1}, l_{2}\right)\right| \\
r_{i} & =-P_{i} .
\end{aligned}
$$
where $x(l)$ is the number of vehicles on lane $l, x_{\text {max }}(l)$ is the maximum permissible vehicle number on lane $l, w\left(l_{1}, l_{2}\right)$ is the pressure of movement $\left(l_{1}, l_{2}\right)$, and $P_{i}$ is the pressure of the intersection $i$, defined as the sum of the absolute pressures over all traffic movements. Finally, we define the reward of agent $r_{i}$ as the negative value of $P_{i}$. We hope that the vehicles within the traffic system can be evenly distributed by minimizing $P_{i}$, since the pressure $P_{i}$ indicates the degree of disequilibrium between vehicle density on the incoming and outgoing lanes. It has been justified that this reward definition can ultimately minimize the vehicles' average travel time [24].
In this paper, we adopt Deep Q-Network (DQN) [21] as the function approximator to estimate the Q-value function. This Qvalue function network $f_{\theta}$ takes state as input and predicts the Q-value for each action, to get a better reward. Similar to prior work, we maintain an experience replay memory $\mathcal{M}$ that stores the experience of agents, defined as transition $\left(s_{i}, a_{i}, r_{i}, s_{i}^{\prime}\right)$ (denoting state, action, reward and state of next step respectively). As the traffic simulator runs, we add new transitions to the replay memory $\mathcal{M}$ and remove old transitions continuously, and the agents will take samples from the replay memory to update their neural networks.
```
Algorithm 1: Meta-training Process of GeneraLight
    Input: Traffic flow distribution \(D_{0}\); step sizes \(\alpha, \beta, \eta\); number
        of clusters \(C_{n}\); frequency of updating clustering \(C_{u}\);
        total simulate time \(T\);
    Output: Set of optimized parameters initialization
            \(\left\{\theta_{0}^{j} \mid j \in\left[0, C_{n}\right)\right\}\); optimized parameter for the cluster
            predictor \(\theta_{p}\)
    Randomly initialize parameters \(\left\{\theta_{0}^{j} \mid j \in\left[0, C_{n}\right)\right\}\) and \(\theta_{p}\)
    Randomly initialize flow-cluster mapping \(C_{m}\)
    Sample traffic flows \(\mathbf{V}_{i} \sim D_{0}\)
    Empty feature collector \(S, A, R, T^{t}\)
    for round ← 0, 1, 2, . . . do
        for \(t \longleftarrow 0,1,2, \ldots, T\) do
            for all \(\mathrm{V}_{i}\) do
                Find cluster centroid \(j \leftarrow C_{m}\left(\mathbf{V}_{i}\right)\)
                \(\theta_{i} \leftarrow \theta_{0}^{j}\)
                Generate and store transitions in \(\mathcal{M}_{i}\) using \(f_{\theta_{i}}\)
                Update \(\theta_{i} \leftarrow \theta_{i}-\alpha \nabla_{\theta} \mathcal{L}\left(f_{\theta} ; \mathcal{M}_{i}\right)\)
                Generate and store transitions in \(\mathcal{M}_{j}^{\prime}\) using
                updated \(f_{\theta_{i}}\)
                Collect state, action and reward to feature
                collector \(S_{i}, A_{i}, R_{i}\)
                if \(t==T\) then
                    Collect the average total travel time of all
                    vehicles to feature collector \(T_{i}^{t}\)
            for \(j \longleftarrow 0,1,2, \ldots, C_{n}\) do
                Update \(\theta_{0}^{j} \leftarrow \theta_{0}^{j}-\beta \nabla_{\theta} \mathcal{L}\left(f_{\theta} ; \mathcal{M}_{j}^{\prime}\right)\)
        if round \(\% C_{u}==C_{u}-1\) then
            Use \(\left\langle S, A, R, T^{t}\right\rangle\) as features to do clustering, tailor all
            \(\mathbf{V}_{\boldsymbol{i}}\) to \(C_{\boldsymbol{n}}\) cluster centroids
            Update flow-cluster mapping \(C_{m}\)
            Update parameter of the cluster predictor
            \(\theta_{p} \leftarrow \theta_{p}-\eta \nabla_{\theta} \sum_{i} \mathcal{L}\left(f_{\theta}\left(\left\langle S_{i}, A_{i}, R_{i}\right\rangle\right), C_{m}\left(\mathbf{V}_{i}\right)\right)\)
        Empty feature collector \(S, A, R, T^{t}\)
```


### 4.3 GeneraLight Framework

Finally, we introduce our GeneraLight framework, which reuses previously learned knowledge to adapt to different traffic environments. GeneraLight follows the idea of the gradient-based metareinforcement learning framework MAML, and its variants Multimodal Model-Agnostic Meta-Learning (MUMOMAML) [19] and Hierarchical Structured Meta-learning (HSML) [10]. In the original design, MAML aims to find a proper global initialization $\theta_{0}$ that can adapt to all environments in the distribution. However, some researchers find that only one global initialization is not always enough for all complicated environments. They propose the idea to tailor global initialization to each specific task. This situation also holds in traffic signal control problems, where traffic flow may vary a lot from regular time to rush hours, from one region to another. To overcome this issue, GeneraLight utilizes the idea of clustering to train a suitable parameter initialization with specific traffic

```
Algorithm 2: Meta-testing Process of GeneraLight
    Input: Traffic flow Distribution \(D_{\text {test }}\) for testing; step size \(\alpha\);
        Set of learned initialization \(\left\{\theta_{0}^{j}\right\}\) and \(\theta_{p}\); total simulate
            time \(T\); learning start time \(T_{s}\)
    Sample traffic flows \(\mathbf{V}_{i} \sim D_{\text {test }}\)
    Empty feature collector \(S, A, R\)
    for all \(\mathrm{V}_{i}\) do
        for \(t \longleftarrow 0,1,2, \ldots, T_{s}, \ldots, T\) do
            if \(t<T_{s}\) then
                Randomly choose action
                Collect state, action and reward to feature
                collector \(S_{i}, A_{i}, R_{i}\)
            if \(t==T_{s}\) then
                By cluster predictor, tailor \(\mathbf{V}_{\boldsymbol{i}}\) to cluster center
                \(j \leftarrow f_{\theta_{p}}\left(<S_{i}, A_{i}, R_{i}>\right)\)
                Update parameter initialization \(\theta_{i} \leftarrow \theta_{0}^{j}\)
            if \(t>T_{s}\) then
                Generate and store transactions in \(\mathcal{M}_{i}\) using \(f_{\theta_{i}}\)
                Update \(\theta_{i} \leftarrow \theta_{i}-\alpha \nabla_{\theta} \mathcal{L}\left(f_{\theta} ; \mathcal{M}_{i}\right)\)
```

flow environments, while maintaining a set of global parameter initializations. It turns out the clustering idea does improve the performance compared to the origin MAML in our experiments. The whole process of GeneraLight is described in Algorithm 1 for meta-training, and Algorithm 2 for meta-testing. The framework of GeneraLight is shown in Figure 3. We will explain the details in the following subsections.
4.3.1 Flow Clustering. When we try to apply MAML to the traffic signal control model, we find that different traffic flows fed to the traffic environment will make different influences on the experience acquired by RL agents, especially the patterns of state, action, and reward. In addition, we notice that the average travel time of vehicles will intuitively reflect the complexity of the traffic flow environment. With the help of these patterns, we think it is worth trying to recognize traffic flows and tailor them to different parameter initializations.

We design four feature collectors $S, A, R, T^{t}$, to collect state, action, reward, and average travel time features when training with each traffic flow. When clustering, we use k-means [31] which execute three steps alternatively: First, randomly initialize global parameters $\left\{\theta_{0}^{j}\right\}$, and flow-cluster mapping $C_{m}$; Second, after every $C_{u}$ training rounds, calculate the average feature of all feature collectors in every cluster $j$, and use the average feature as the feature of the cluster centroid; Third, for every traffic flow, calculate the distance between its features and the features of all cluster centroids. It will choose the nearest one as its new cluster, and update the flow-cluster mapping $C_{m}$.
4.3.2 Meta-Training Process. As we mentioned before, our RL agent has a Q-value network $Q(s, a)$ to be optimized. As the training progresses, the experience of agents will be stored in the replay memory $\mathcal{M}_{i}$, separated by each traffic flow.

![](https://cdn.mathpix.com/cropped/8aa434e4-e2ec-4ead-b001-b08070970708-06.jpg?height=378&width=1412&top_left_y=290&top_left_x=354)
Figure 3: The framework of the proposed GeneraLight.

During the meta-training process, with each traffic flow $\mathbf{V}_{i}$ fed to the traffic environment, the parameter initialization $\theta_{i}$ is set by the global parameter initialization $\theta_{0}^{j}$ of the corresponding cluster $j$. We maintain a flow-cluster mapping $C_{m}$ to find the corresponding cluster given a traffic flow. Then, the parameter $\theta_{i}$ is updated at every several timesteps by gradient descent, taking one gradient step as exemplary:

$$
\theta_{i} \leftarrow \theta_{i}-\alpha \nabla_{\theta} \mathcal{L}\left(f_{\theta} ; \mathcal{M}_{i}\right),
$$

where $\alpha$ is the step size, $\mathcal{L}$ is the loss function to optimize $\theta_{i}$ :

$$
\begin{aligned}
& \mathcal{L}\left(f_{\theta} ; \mathcal{M}_{i}\right)= \\
& \mathbb{E}_{s, a, r, s^{\prime} \sim \mathcal{M}_{i}}\left[\left(r+\gamma \max _{a^{\prime}} Q\left(s^{\prime}, a^{\prime} ; f_{\theta_{i}^{-}}\right)-Q\left(s, a ; f_{\theta_{i}}\right)\right)^{2}\right],
\end{aligned}
$$

where $\gamma$ is the discount factor for future reward, and $\theta_{i}^{-}$are the parameters of target Q-value network.

After updating $\theta_{i}$, we use the updated neural network $f_{\theta_{i}}$ to generate and store new experience in the replay memory $\mathcal{M}_{j}^{\prime}$ of the corresponding cluster. Then, we use the newly sampled transitions to update the global parameter initializations in each cluster, with $\beta$ as step size. Take one gradient step as exemplary: $\theta_{0}^{j} \leftarrow \theta_{0}^{j}-$ $\beta \nabla_{\theta} \mathcal{L}\left(f_{\theta} ; \mathcal{M}_{j}^{\prime}\right)$.
4.3.3 Meta-Testing Process. In the meta-testing process, we sample new traffic flows from the traffic flow distributions in test set, and feed the new traffic flows to the traffic environment. Then, we put the trained agents in the new traffic environments. However, a problem raised that how to tailor the new traffic flow to existing global parameter initializations in the meta-training process. To solve this problem, we design a cluster predictor, which contains a neural network defined as $f_{p}$. The cluster predictor will predict cluster index based on the features in feature collectors $S, A, R$. We will update the parameter of predictor $\theta_{p}$ during the meta-training process, according to the results of k -means every time. Therefore, we can get a well-trained predictor after the meta-training process via Equation (10), with $\eta$ as step size.

$$
\theta_{p} \leftarrow \theta_{p}-\eta \nabla_{\theta} \sum_{i} \mathcal{L}\left(f_{\theta}\left(\left\langle S_{i}, A_{i}, R_{i}\right\rangle\right), C_{m}\left(\mathbf{V}_{i}\right)\right) .
$$

Note that, we only train the predictor in the meta-training process. We admit that the network of the predictor may be unstable at the beginning of the training process. However, it turns out that the predictor will reach convergence after the clustering mapping become stable in our experiments.

Then, we can utilize this predictor to tailor traffic flows in the test set. In general, when we start to train agents in a new environment, we need to let the agent explore randomly for a short period of time to better adapt to the new environment [26]. Therefore, we can take advantage of this warm-up period. During this period, we use feature collectors to collect state, action and reward features in the new environment. When learning start time ends, we feed features in $S, A, R$ to the cluster predictor, get the suitable cluster index $j$, and use $\theta_{0}^{j}$ to initialize the parameters of agents. Then, we use Equation (8) again to update the parameters.

## 5 EXPERIMENT

### 5.1 Environment settings

We conduct experiments on Cityflow ${ }^{3}$ [30], an open-source traffic simulation platform. Specifically, Cityflow is used as the environment to provide the state and reward of the traffic control agents and execute the action of agents by changing the phase of traffic lights. We will feed the traffic flows sampled from traffic flow distributions to Cityflow in each experiment. Our code has been released on a GitH ub repository ${ }^{4}$.

### 5.2 Datasets

We use three public real-world datasets ${ }^{5}$ [23, 29, 38]. Roadnets are abstracted from OpenStreetMap ${ }^{6}$, and traffic flows are extracted from observed real-world data such as surveillance cameras data and vehicle trajectory data. Specifically, the first dataset contains one intersection in Hangzhou (1×1); the second dataset contains five intersections in Atlanta (1×5); the third dataset contains 16 intersections in Hangzhou (4x4).

### 5.3 Compared Methods

To evaluate the generalization ability and effectiveness of our proposed model, we compare our method with the following methods:

- DQN [21] simply applies the DQN framework in the traffic signal control problem. It uses the positions of vehicles on the road as state and combines several measures into the reward function.
- IntelliLight [22] is also a DQN-based method, which uses richer representations of the traffic information in the state and reward

[^3]

function. In addition, it is optimized for the single intersection scenario by a well-designed neural network.
- DDPG [20] uses a different way to solve the TSC problem, by policy gradient. Instead of optimizing Q-value function, it directly optimizes the policy by an actor-critic based neural network.
- FRAP [29] is an efficient reinforcement learning-based method, which is designed to learning the inherent logic of the traffic signal control problem, called phase competition. By merging similar transactions in exploration regardless of the intersection structure and the local traffic situation, FRAP has become the best method in the single intersection roadnet.
- PressLight [24], as described in Section 4.2, is the state-of-the-art RL based method that can be applied to both single and multiintersection scenarios. It uses the current phase, the number of vehicles on outgoing lanes, and the number of vehicles on incoming lanes as the state, and uses the pressure as the reward.
- CoLight [23] is designed for the multi-intersection scenario. It uses the attention mechanism to represent the information of neighbors, to achieve the goal of cooperative traffic signal control. This method is the state-of-the-art multi-intersection traffic signal control algorithm.
- MAML [8] combines each of the above algorithms and the framework of MAML reinforcement learning. In each episode, this method will alternatively update the parameter for each environment and the global parameter initialization.
- MetaLight [26] is designed for transferring knowledge between different intersections, such as training an agent on a four-way intersection and testing it on a five-way intersection. MetaLight focuses on the different action spaces and state spaces instead of traffic flow. It designed two-step adaption for solving its problem, called Individual-level Adaptation and Global-level Adaptation.
- GeneraLight: This is our proposed method in Section 4.
- FreeFlow: A lower-bound of average travel time of a given road network and flow. It is computed assuming all vehicles in the flow travels from origin to destination without being stopped by red lights or blocked by other vehicles.


Note that for the first six methods DQN, IntelliLight, DDPG, FRAP, PressLight, and CoLight, they are not designed for training and testing in different traffic environments, which makes all these methods perform not well in our experiment settings. For fairness, we add some modifications to these methods, such as add a shared replay memory for different environments. Besides, we combine MAML to the first six methods to improve their generalization ability. We test these methods with and without the combination of MAML in our experiments.

### 5.4 Evaluation Metrics

We choose the average travel time as our evaluation metric, which is the most frequently used measure to judge the performance in the traffic signal control problem [23, 24, 29]. It is calculated by the average travel time of all vehicles spending from origin to destination (in seconds). For every traffic flow distribution, we calculate the max, min, and mean average travel time in all traffic environments with traffic flows sampled from it. Notice that we show two kinds of improvement in our result, one is calculated using raw average travel time, and the other one (relative improvement) is calculated

![](https://cdn.mathpix.com/cropped/8aa434e4-e2ec-4ead-b001-b08070970708-07.jpg?height=281&width=778&top_left_y=303&top_left_x=1139)
Figure 4: Sample of traffic flow distribution $D_{0}$ in Hangzhou 1x1 dataset, with 10 minutes as time interval.

![](https://cdn.mathpix.com/cropped/8aa434e4-e2ec-4ead-b001-b08070970708-07.jpg?height=477&width=791&top_left_y=758&top_left_x=1126)
Figure 5: Samples of generated traffic flow distributions $D_{0.005}, D_{0.01}, D_{0.05}, D_{0.1}$, with 10 minutes as time interval.

with respect to FreeFlow as

$$
\begin{aligned}
\Delta & =\frac{(\text { baseline }- \text { FreeFlow })-(\text { GeneraLight }- \text { FreeFlow })}{\text { baseline }- \text { FreeFlow }} \\
& =\frac{\text { baseline }- \text { GeneraLight }}{\text { baseline }- \text { FreeFlow }} .
\end{aligned}
$$

Since no TSC method can perform better than the lower bound FreeFlow, the relative improvement serves as a more accurate measurement for the true performance boost.

### 5.5 Generated Flow Distributions

In the flow generation algorithm, we regard collected real traffic flows as the samples of traffic distribution $D_{0}$. Since we only have eleven real traffic flow in our dataset, we utilize the idea of data augmentation. Specifically, we shuffle some traffic flows by exchanging the flows in some routes. We also manually make some synthetic traffic flows, such as Poisson, Uniform and Gaussian distribution and mix them in the origin traffic flows.

Generated flow distributions are important to verify the generalization ability of methods. Therefore, we first take a look at the results of the WGAN-based flow generator. We use generated traffic flows and real traffic flows in the Hangzhou 1x1 dataset as demonstrations. We show samples from $D_{0}, D_{0.005}, D_{0.01}, D_{0.05}, D_{0.1}$ in Figure 4 and Figure 5. For simplicity, the sampled traffic flow contains four different routes and twelve time intervals. We can see that the gap between the generated traffic flow and the real traffic flow significantly increases as the W-distance increases.

Table 1: Overall performance comparison on Hangzhou $1 \times 1$ roadnet, where $D_{0}$ is the traffic flow distribution for training, $D_{0.005}, D_{0.01}, D_{0.05}, D_{0.1}$ are the generated traffic flow distributions for testing (subscripts show the Wasserstein Distance between $D_{0}$ ). Average travel time is reported in the unit of second. "Improvement" under GeneraLight shows the improvement over the best baseline. "Improvement" in the last row shows the relative improvement with respect to FreeFlow in Equation (11).
|  | $D_{0}$ |  |  | $D_{0.005}$, W-dis = 0.005 |  |  | $D_{0.01}, \mathrm{~W}$-dis = 0.01 |  |  | $D_{0.05}$, W-dis = 0.05 |  |  | $D_{0.1}, \mathrm{~W}$-dis = 0.1 |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Max | Min | Mean | Max | Min | Mean | Max | Min | Mean | Max | Min | Mean | Max | Min | Mean |
| DQN | 309.6 | 70.6 | 140.8 | 146.0 | 110.7 | 138.5 | 309.4 | 270.1 | 283.3 | 434.9 | 384.6 | 403.5 | 720.3 | 642.9 | 690.4 |
| +MAML | 194.8 | 89.5 | 124.9 | 138.5 | 129.9 | 137.3 | 242.4 | 210.1 | 225.3 | 375.2 | 331.6 | 358.1 | 683.3 | 562.6 | 641.1 |
| IntelliLight | 259.3 | 128.1 | 189.9 | 281.4 | 150.2 | 198.3 | 378.9 | 270.9 | 296.5 | 522.7 | 434.6 | 466.7 | 782.9 | 676.9 | 700.1 |
| +MAML | 198.2 | 109.5 | 165.8 | 248.6 | 169.3 | 178.0 | 326.9 | 254.0 | 286.6 | 502.2 | 376.5 | 413.2 | 726.4 | 573.2 | 656.8 |
| DDPG | 323.2 | 134.2 | 161.1 | 329.6 | 137.8 | 203.3 | 480.8 | 357.5 | 434.7 | 533.4 | 469.3 | 508.3 | 791.4 | 704.1 | 755.0 |
| +MAML | 240.4 | 141.5 | 153.4 | 315.6 | 156.3 | 187.7 | 497.3 | 339.0 | 380.2 | 483.1 | 435.9 | 460.5 | 817.8 | 684.1 | 711.1 |
| FRAP | 215.3 | 96.6 | 137.8 | 215.3 | 99.0 | 145.4 | 296.0 | 118.2 | 168.6 | 404.4 | 101.1 | 244.1 | 575.3 | 485.6 | 530.0 |
| + MAML | 184.3 | 72.6 | 109.6 | 246.7 | 97.9 | 144.7 | 356.8 | 111.7 | 190.4 | 327.2 | 140.0 | 216.7 | 614.3 | 498.1 | 545.5 |
| PressLight | 277.1 | 70.3 | 127.4 | 180.9 | 126.2 | 135.5 | 307.0 | 277.0 | 293.0 | 361.8 | 314.8 | 331.1 | 743.3 | 634.3 | 705.9 |
| +MAML | 252.8 | 89.5 | 119.5 | 168.3 | 117.0 | 137.2 | 201.0 | 159.5 | 178.8 | 236.7 | 190.4 | 220.6 | 589.8 | 514.3 | 560.8 |
| MetaLight | 176.8 | 74.9 | 109.3 | 134.1 | 105.9 | 126.9 | 195.3 | 132.0 | 156.6 | 276.5 | 156.0 | 226.1 | 619.1 | 567.5 | 604.5 |
| GeneraLight | 156.4 | 72.3 | 106.1 | 90.9 | 86.4 | 88.8 | 112.0 | 100.0 | 105.5 | 140.4 | 105.6 | 118.1 | 492.6 | 423.8 | 459.2 |
| Improvement | 11.6\% | 3.5\% | 2.9\% | 32.2\% | 18.4\% | 30.0\% | 42.7\% | 24.2\% | 32.6\% | 57.1\% | 24.6\% | 45.5\% | 14.4\% | 12.7\% | 13.4\% |
| FreeFlow | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 |
| Improvement | 16.6\% | 12.5\% | 5.8\% | 54.0\% | 37.6\% | 52.2\% | 59.0\% | 41.0\% | 49.8\% | 68.4\% | 40.1\% | 60.6\% | 15.9\% | 14.3\% | 14.9\% |


Table 2: Overall performance comparison on Atlanta $\mathbf{1} \boldsymbol{\times} \mathbf{5}$ roadnet. Definitions are the same as in Table 1.
|  | $D_{0}$ |  |  | $D_{0.005}$, W-dis = 0.005 |  |  | $D_{0.01}, \mathrm{~W}$-dis = 0.01 |  |  | $D_{0.05}$, W-dis = 0.05 |  |  | $D_{0.1}, \mathrm{~W}$-dis = 0.1 |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Max | Min | Mean | Max | Min | Mean | Max | Min | Mean | Max | Min | Mean | Max | Min | Mean |
| DQN | 301.7 | 255.5 | 280.3 | 297.1 | 241.8 | 266.1 | 577.1 | 349.1 | 399.9 | 690.1 | 375.5 | 441.9 | 991.3 | 578.3 | 755.3 |
| +MAML | 264.3 | 201.3 | 226.5 | 237.8 | 194.0 | 214.8 | 517.9 | 299.2 | 344.8 | 641.9 | 345.0 | 414.5 | 983.2 | 525.3 | 742.1 |
| PressLight | 472.0 | 207.2 | 286.9 | 477.3 | 198.0 | 277.6 | 561.0 | 297.0 | 346.2 | 631.6 | 383.3 | 430.4 | 968.0 | 684.4 | 859.7 |
| +MAML | 223.0 | 189.5 | 210.1 | 230.9 | 195.8 | 218.5 | 370.8 | 266.2 | 306.4 | 435.7 | 361.9 | 394.3 | 994.5 | 551.8 | 669.8 |
| MetaLight | 206.9 | 176.8 | 196.5 | 258.4 | 177.0 | 209.6 | 463.1 | 279.9 | 338.9 | 583.3 | 386.3 | 429.9 | 991.2 | 616.5 | 819.2 |
| CoLight | 580.7 | 195.5 | 433.3 | 593.6 | 187.1 | 435.2 | 785.4 | 256.6 | 579.1 | 903.4 | 421.9 | 797.5 | 911.1 | 526.5 | 849.2 |
| + MAML | 632.6 | 140.9 | 427.3 | 600.0 | 190.2 | 290.4 | 869.4 | 255.1 | 558.7 | 919.4 | 580.5 | 794.0 | 992.9 | 527.1 | 847.3 |
| GeneraLight | 194.5 | 165.1 | 180.3 | 200.0 | 167.7 | 181.6 | 283.4 | 232.8 | 253.9 | 363.3 | 298.5 | 329.0 | 646.6 | 409.0 | 554.2 |
| Improvement | 6.0\% | 6.6\% | 8.2\% | 13.4\% | 5.3\% | 13.4\% | 23.6\% | 12.5\% | 17.1\% | 16.6\% | 17.5\% | 16.6\% | 35.0\% | 25.9\% | 17.3\% |
| FreeFlow | 59.4 | 59.3 | 59.4 | 59.4 | 59.4 | 59.4 | 58.6 | 58.5 | 58.5 | 60.3 | 60.2 | 60.2 | 52.3 | 52.3 | 52.3 |
| Improvement | 8.4\% | 10.0\% | 11.8\% | 29.3\% | 7.9\% | 18.7\% | 28.0\% | 16.1\% | 21.2\% | 19.3\% | 21.0\% | 19.6\% | 36.9\% | 28.6\% | 18.7\% |


### 5.6 Overall Performance

We train and test our method on all three datasets. GeneraLight performs the best on all datasets with all test distributions. Below we take a close look at the experiment on each dataset.
5.6.1 Hangzhou 1x1. In the Hangzhou 1x1 dataset, we compare our method with all baselines except CoLight, since CoLight is designed for multi-intersections, which is similar to another method DQN when applied to single intersection roadnet. Baselines combined with MAML are shown by the "+MAML" rows under the origin baselines. It shows that MAML does increase the generalization ability of methods since all baselines combined with MAML perform much better than original baselines.

We can see that GeneraLight achieves the lowest average travel time in all traffic flow distributions. DQN and IntelliLight perform similarly in test traffic flow distributions since IntelliLight is the first proposed RL-based traffic signal control method whose optimization is very limited. DDPG performs badly compared to other baselines, which may because DDPG is designed for continuous action space instead of discrete action space in our traffic signal control problem. Though the results of FRAP, PressLight, and MetaLight are close to the result of our method in traffic flow distribution $D_{0}$, their performance drops when we increase the distance between test traffic flow distribution and train traffic flow distribution.

With increasing W-distance of test traffic flow distribution, the performances of all the methods tend to downgrade, while GeneraLight maintains decent performance. When the W-distance of test traffic flow distribution is less than 0.05, the performance of GeneraLight only fluctuates slightly compared to the performance

Table 3: Overall performance comparison on Hangzhou $4 \times 4$ roadnet. Definitions are the same as in Table 1.
|  | $D_{0}$ |  |  | $D_{0.005}$, W-dis = 0.005 |  |  | $D_{0.01}, \mathrm{~W}$-dis = 0.01 |  |  | $D_{0.05}$, W -dis $=0.05$ |  |  | $D_{0.1}, \mathrm{~W}$-dis = 0.1 |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Max | Min | Mean | Max | Min | Mean | Max | Min | Mean | Max | Min | Mean | Max | Min | Mean |
| DQN | 979.1 | 846.6 | 921.0 | 1016 | 935.7 | 986.7 | 1069 | 964.1 | 1010 | 1127 | 1024 | 1088 | 1284 | 1209 | 1249 |
| +MAML | 530.1 | 394.8 | 448.2 | 605.0 | 462.0 | 529.5 | 707.9 | 504.2 | 617.0 | 855.8 | 715.7 | 781.0 | 1147 | 884.4 | 1021 |
| PressLight | 395.9 | 384.6 | 389.9 | 435.8 | 415.7 | 426.6 | 484.2 | 436.2 | 460.3 | 662.0 | 565.7 | 592.9 | 855.1 | 749.2 | 813.4 |
| +MAML | 468.1 | 395.6 | 424.0 | 597.9 | 468.9 | 520.5 | 712.4 | 569.1 | 634.5 | 909.8 | 665.9 | 801.4 | 1100 | 817.0 | 1004 |
| MetaLight | 514.4 | 475.0 | 497.2 | 587.3 | 512.0 | 545.6 | 671.6 | 580.5 | 637.8 | 843.3 | 719.9 | 767.4 | 937.9 | 814.2 | 861.1 |
| CoLight | 425.6 | 368.7 | 383.9 | 603.0 | 387.7 | 456.4 | 721.5 | 402.7 | 537.8 | 887.9 | 517.1 | 624.1 | 1040.4 | 726.2 | 880.2 |
| +MAML | 402.7 | 390.9 | 397.5 | 490.4 | 424.8 | 452.0 | 531.7 | 458.6 | 482.9 | 643.1 | 513.0 | 570.2 | 785.4 | 638.0 | 718.3 |
| GeneraLight | 385.1 | 376.3 | 380.0 | 410.2 | 393.6 | 402.0 | 458.7 | 409.4 | 432.2 | 582.0 | 443.5 | 493.5 | 652.2 | 579.8 | 622.5 |
| Improvement | 9.5\% | \} | 1.0\% | 5.9\% | 5.3\% | 5.8\% | 5.3\% | 6.1\% | 6.1\% | 9.5\% | 13.5\% | 13.5\% | 17.0\% | 9.1\% | 13.3\% |
| FreeFlow | 332.3 | 331.4 | 331.8 | 332.5 | 331.9 | 332.2 | 330.2 | 329.2 | 329.9 | 339.1 | 338.2 | 338.6 | 350.1 | 349.7 | 349.9 |
| Improvement | 43.5\% | \} | 7.5\% | 24.8\% | 26.3\% | 26.0\% | 16.6\% | 25.0\% | 21.6\% | 20.1\% | 39.8\% | 33.1\% | 30.6\% | 20.2\% | 26.0\% |


on $D_{0}$. This has verified the generalization ability of our method facing new environments with different traffic flows.
5.6.2 Atlanta 1x5. For multi-intersection traffic signal control, we compare GeneraLight with DQN, PressLight, MetaLight, and CoLight, with and without MAML in both Atlanta 1x5 dataset and Hangzhou 4x4 dataset. When applying DQN, PressLight, and MetaLight to the multi-intersection scenario, each agent will be trained individually and regard other agents as part of the environment.

We can see that GeneraLight still performs the best in all traffic flow distributions. Note that when finding the best baseline in one traffic flow distribution, we select the one with the lowest mean travel time. Similar to the results in the Hangzhou 1x1 dataset, the improvement of our method is more significant when the Wdistance of test traffic flow distribution is larger. When testing on the most challenging traffic flow distribution $D_{0.1}$, GeneraLight even achieves a more than 30\% improvement.
5.6.3 Hangzhou 4x4. In the Hangzhou 4x4 dataset, we find that the performance of PressLight is unsatisfactory when applied to 16-agent reinforcement learning. Therefore, we use CoLight as the base RL model in GeneraLight.

We can see that GeneraLight still performs the best. The performance of CoLight is much better than PressLight since CoLight has more optimization for multi-intersections. We notice that the raw improvement in this dataset is not as significant as before. Since the problem of traffic signal control in such a large roadnet is much harder than in 1×1 and 1×5 roadnet, the average travel times of all methods are very long. Though GeneraLight has saved more than one hundred seconds compared to baselines, the raw improvement of our method is as high as it supposed to be. However, the relative improvement which indicates real performance boost still remains high, showing the effectiveness of our method.

### 5.7 Hyperparameter Study

The most important hyperparameter in GeneraLight is the number of clusters. In Figure 6, we show how cluster amount impacts the performance of GeneraLight. We conduct experiments on Hangzhou 1x1 dataset, and use the mean average travel time of all sampled traffic flows as the metric. When setting cluster number

![](https://cdn.mathpix.com/cropped/8aa434e4-e2ec-4ead-b001-b08070970708-09.jpg?height=299&width=705&top_left_y=952&top_left_x=1169)
Figure 6: Performance of GeneraLight with respect to different cluster amount. For each test flow distribution, we treat no cluster (cluster number is one) as baseline and show the relative travel time of different cluster by proportion.

to 1, it means we are not performing clustering when training. For each test flow distribution, we treat no cluster (cluster number is one) as our baseline and show the relative travel time of different clusters by proportion.

We can see that GeneraLight achieves the best performance with the cluster number as 3, which verifies the necessity of flow clustering. However, as the cluster amount grows from 5 to 9, the performance of GeneraLight begins to drop since too many clusters will result in insufficient training samples in each cluster, which leads to underfitting. In general, 3 to 5 clusters are suitable for traffic signal control problems.

### 5.8 Case Study

To show the generalization ability of our model, we take a closer look at the traffic control result in Hangzhou 1x1 dataset. As Figure 7 shows, we choose the traffic flow environment sampled from traffic flow distribution $D_{0.01}$, and compare GeneraLight with MetaLight, the best baseline in these settings. We can see that the performances of GeneraLight and MetaLight are similar at the beginning since the traffic flow is very gradual and steady. However, we can see there are two traffic surges at around 500s and 750s, as Figure 7(a) shows. These two traffic surges can be regarded as a form of traffic flow environmental change, which we hope the traffic control model can handle by its generalization ability. In the first traffic surge around 500s, the real-time vehicle count of GeneraLight and MetaLight

![](https://cdn.mathpix.com/cropped/8aa434e4-e2ec-4ead-b001-b08070970708-10.jpg?height=223&width=804&top_left_y=284&top_left_x=202)
Figure 7: Results of Hangzhou 1x1 roadnet, with traffic flow sampled from distribution $D_{0.01}$. We compare GeneraLight with the best baseline MetaLight. (a) shows the real-time total vehicle count in the whole roadnet. (b) shows the realtime average travel time of all vehicles.

![](https://cdn.mathpix.com/cropped/8aa434e4-e2ec-4ead-b001-b08070970708-10.jpg?height=236&width=535&top_left_y=778&top_left_x=337)
Figure 8: Probability of each cluster predicted by the cluster predictor during the first 200 steps.

both begin to rapidly rise, indicating the traffic congestion occurs. As a result, GeneraLight successfully alleviates the congestion as the real-time vehicle count begins to decrease at around 600s, while MetaLight fails to handle the congestion and its real-time vehicle count continues to increase. Similar situation happens in the second traffic surge at around 750s. We can see that after two traffic surges, the real-time vehicle count of GeneraLight tend to decrease to the previous level, indicating that GeneraLight has relieved the traffic congestion twice. In contrast, MetaLight fails to deal with traffic congestion and the real-time vehicle count rises to a higher level and never goes down. The same conclusion is also shown in Figure 7(b), where the gap between the real-time average travel time of the two methods is clearly widened after the traffic congestion. Above all, GeneraLight has proven its generalization ability in this case study.

We also plot the probability of each cluster predicted by the cluster predictor during the first several hundred steps in Figure 8. We can see that the cluster predictor quickly choose the right cluster using the features collected during the beginning period. Due to the page limit, we do not show the accuracy of the predictor in each experiment. On average, our predictor can reach more than 75\% accuracy. In practice, we can reset the cluster at predefined time interval (e.g. every 4 hours), allowing adjustment for unexpected changes in traffic flows.

## 6 CONCLUSION

In this paper, we aim at improving the generalization ability of RL-based traffic signal control methods in different traffic flow environment. We first design a WGAN-based traffic flow generator to generate more flows and use them to test the generalization of TSC models. Then, We propose GeneraLight, which combines the idea of flow clustering and MAML to improve the generalization ability of RL-based TSC models. GeneraLight uses the experience of agents as features to perform clustering and maintains a set of global parameter initializations. Extensive experiments show the superior generalization ability to different traffic flow environments of GeneraLight compared to various baselines. For future work, we will try to find more aspects of difference in traffic environments, such as different roadnets, instead of just different traffic flows.

## REFERENCES

[1] Samah El-Tantawy and Baher Abdulhai. 2010. An agent-based learning towards decentralized and coordinated traffic signal control. In IEEE ITSC.
[2] Abdulhai Baher et al. 2003. Reinforcement learning for true adaptive traffic signal control. JTE 129, 3 (2003).
[3] Abhishek Gupta et al. 2018. Meta-Reinforcement Learning of Structured Exploration Strategies. In NeurIPS.
[4] Abhishek Gupta et al. 2018. Unsupervised Meta-Learning for Reinforcement Learning. ArXiv abs/1806.04640 (2018).
[5] Aravind Rajeswaran et al. 2017. EPOpt: Learning Robust Neural Network Policies Using Model Ensembles. ArXiv abs/1610.01283 (2017).
[6] Benjamin Eysenbach et al. 2018. Diversity is All You Need: Learning Skills without a Reward Function. ArXiv abs/1802.06070 (2018).
[7] Chacha Chen et al. [n.d.]. Toward A Thousand Lights: Decentralized Deep Reinforcement Learning for Large-Scale Traffic Signal Control. ([n. d.]).
[8] Chelsea Finn et al. 2017. Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks. In ICML.
[9] Daniel Kuhn et al. 2019. Wasserstein Distributionally Robust Optimization: Theory and Applications in Machine Learning. ArXiv abs/1908.08729 (2019).
[10] Huaxiu Yao et al. 2019. Hierarchically Structured Meta-learning. ArXiv abs/1905.05301 (2019).
[11] Ian J. Goodfellow et al. 2014. Generative Adversarial Networks. ArXiv abs/1406.2661 (2014).
[12] Jane X. Wang et al. 2017. Learning to reinforcement learn. ArXiv abs/1611.05763 (2017).
[13] Louis Kirsch et al. 2019. Improving Generalization in Meta Reinforcement Learning using Learned Objectives. ArXiv abs/1910.04098 (2019).
[14] Lerrel Pinto et al. 2017. Robust Adversarial Reinforcement Learning. In ICML.
[15] Martín Arjovsky et al. 2017. Wasserstein GAN. ArXiv abs/1701.07875 (2017).
[16] Nikhil Mishra et al. 2018. A Simple Neural Attentive Meta-Learner. In ICLR.
[17] Rein Houthooft et al. 2018. Evolved Policy Gradients. In NeurIPS.
[18] Roess Roger P et al. 2004. Traffic engineering. Pearson/Prentice Hall.
[19] Risto Vuorio et al. 2018. Toward Multimodal Model-Agnostic Meta-Learning. ArXiv abs/1812.07172 (2018).
[20] Timothy P. Lillicrap et al. 2015. Continuous control with deep reinforcement learning. CoRR abs/1509.02971 (2015).
[21] Volodymyr Mnih et al. 2015. Human-level control through deep reinforcement learning. Nature 518 (2015).
[22] Wei Hua et al. 2018. Intellilight: A reinforcement learning approach for intelligent traffic light control. In SIGKDD. 2496-2505.
[23] Wei Hua et al. 2019. Colight: Learning network-level cooperation for traffic signal control. In CIKM. 1913-1922.
[24] Wei Hua et al. 2019. PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network. In SIGKDD.
[25] Xiong Yuanhao et al. 2019. Learning Traffic Signal Control from Demonstrations.
[26] Xinshi Zang et al. 2020. MetaLight: Value-based Meta-reinforcement Learning for Traffic Signal Control. In AAAI.
[27] Yan Duan et al. 2016. $R L^{2}$ : Fast Reinforcement Learning via Slow Reinforcement Learning. ArXiv abs/1611.02779 (2016).
[28] Yesmina Jaâfr et al. 2019. Robust Reinforcement Learning for Autonomous Driving. In DeepRLStructPred@ICLR.
[29] Zheng Guanjie et al. 2019. Learning phase competition for traffic signal control. In CIKM. 1963-1972.
[30] Zhang Huichu et al. 2019. Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario. In WWW.
[31] James B. MacQueen. 1967. Some methods for classification and analysis of multivariate observations.
[32] Patrick et al. Mannion. 2016. An experimental review of reinforcement learning algorithms for adaptive traffic signal control. In Autonomic road transport support systems. Springer, 47-66.
[33] Alan J Miller. 1963. Settings for fixed-cycle traffic signals. FORS 14, 4 (1963).
[34] Pitu Mirchandani and Larry Head. 2001. A real-time traffic signal control system: architecture, algorithms, and analysis. Transportation Research 9, 6 (2001).
[35] Richard S. Sutton and Andrew G. Barto. 1998. Reinforcement Learning: An Introduction. IEEE Trans. Neural Networks 16 (1998).
[36] Aäron van den Oord et al. 2016. WaveNet: A Generative Model for Raw Audio. ArXiv abs/1609.03499 (2016).
[37] Petar et al. Veličković. 2017. Graph attention networks. arXiv:1710.10903 (2017).

[38] Hua Wei, Guanjie Zheng, Vikash V. Gayah, and Zhenhui Li. 2019. A Survey on Traffic Signal Control Methods. ArXiv abs/1904.08117 (2019).
[39] MA Wiering. 2000. Multi-agent reinforcement learning for traffic light control. In ICML. 1151-1158.


[^0]:    *Both authors contributed equally to this research.

[^1]:    ${ }^{1}$ https://traffic-signal-control.github.io/\#open-datasets

[^2]:    ${ }^{2}$ PressLight can be regarded as a running RL algorithm in our framework and other RL-based TSC algorithms can be seamlessly incorporated.

[^3]:    ${ }^{3}$ https://github.com/cityflow-project/CityFlow
    ${ }^{4}$ https://github.com/only-changer/GeneraLight
    ${ }^{5}$ https://traffic-signal-control.github.io/\#open-datasets
    ${ }^{6}$ https://www.openstreetmap.org

