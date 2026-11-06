Ruijie Zhu ${ }^{\mathrm{a}}$, Lulu Li ${ }^{\mathrm{a}}$, Shuning Wu ${ }^{\mathrm{a}}$, Pei Lv ${ }^{\mathrm{a}}$, Yafei Li ${ }^{\mathrm{a}}$, Mingliang Xu ${ }^{\mathrm{a}, *}$<br>${ }^{\mathrm{a}}$ School of Computer and Artifical Intelligence, Zhengzhou University, Zhengzhou 45001, China

## ARTICLE INFO

Article history:
Received 20 July 2022
Received in revised form 1 October 2022
Accepted 13 November 2022
Available online 17 November 2022

Keywords:
Intelligent traffic light control
Deep neural networks
Broad reinforcment learning
Multi-agent deep reinforcement learning


#### Abstract

Intelligent traffic light control (ITLC) aims to relieve traffic congestion. Some multi-agent deep reinforcement learning (MADRL) algorithms have been proposed for ITLC, and most of them use deep neural networks to make decisions. However, the abundant parameters of deep structure lead to the time-consuming training process of MADRL. Recently, a broad reinforcement learning (BRL) approach has been proposed to improve the efficiency of training for an agent. Unlike MADRL algorithms that use deep architecture, BRL utilizes a broad architecture. In this paper, we propose a multi-agent broad reinforcement learning (MABRL) algorithm for ITLC. The MABRL algorithm adopts the broad network to process the joint information and updates the parameters using ridge regression. To increase the effectiveness of interaction among agents, we design a dynamic interaction mechanism (DIM) based on the attention mechanism. The DIM enables agents to aggregate information on particular intersections at appropriate moments. We conduct experiments on three different datasets. The results demonstrate that the effectiveness of MABRL outperforms several state-of-the-art algorithms in alleviating traffic congestion with shorter training time.


© 2022 Elsevier Inc. All rights reserved.

## 1. Introduction

The rapid advancement of artificial intelligence and the internet of things provides progressive technologies for relieving traffic congestion with intelligent traffic light control (ITLC) [13,6]. In particular, deep reinforcement learning (DRL) with strong perception and decision-making abilities has been used for ITLC. Most DRL-based methods model the entire road network as a single agent, and the agent inputs the traffic conditions to deep neural networks (DNNs) for controlling the alternation of traffic signals. However, as the number of intersections increases, the environment becomes more complex, and the state space of agent grows exponentially. Thus, it is challenging for DRL-based methods to make decisions at multiple intersections.

Different intersections with varying degrees of traffic congestion affect each other in environments with multiple intersections. Recently, multi-agent deep reinforcement learning (MADRL) methods have been proposed to enhance the performance of ITLC at multiple intersections [38,46]. Unlike DRL-based approaches, most MADRL methods decentralize the computation and storage by modeling each intersection as an agent. Multiple agents are coordinated to reduce the waiting time of vehicles. Therefore, agents need to consider the influence of other agents when making decisions and updating policies.Several MADRL approaches conduct the joint information by adopting the original deep network structure or building the additional deep network structure [18,25,29,36]. Although deep network structures are commonly used in MADRL, it is

[^0]difficult to process the data and update parameters rapidly due to the abundant parameters and complex structure. Moreover, the complicated architecture is hard to analyze theoretically, and most algorithms improve the performance by stacking more layers or adjusting parameters.

Specifically, broad reinforcement learning (BRL), as an alternative to using DNNs in reinforcement learning, combines a broad learning system (BLS) with the reinforcement learning paradigm [37]. Unlike the deep architecture of DNNs, the architecture of BLS is flat [5]. BLS uses mapped and enhancement nodes to process the data and adopts ridge regression to compute the parameters directly without iterating [12,8]. In summary, BLS has a succinct structure and decreases time consumption without losing network effectiveness [44]. Furthermore, each intersection has different traffic conditions for a road network with multiple intersections. The perception of the intersection is finite, and their decisions are mutually influenced [2]. Given that BRL was primarily designed for the single intersection problem, it is unable to handle the above multi-agent features comprehensively.

To relieve the traffic congestion in multiple intersections, we propose a multi-agent broad reinforcement learning (MABRL) algorithm for ITLC. Fig. 1 illustrates the framework of the MABRL algorithm, which applies the BRL to a multiagent system.It has generality that the extensions of BLS and RL can also be compatible with this framework. In order to improve the effectiveness of decisions for ITLC, the MABRL algorithm uses the broad network to process the state of intersections, and updates the parameters by ridge regression. Moreover, we design a dynamic interaction mechanism (DIM) based on the attention mechanism to capture the joint information among agents for interaction. Agents are able to aggregate information about specific intersections at suitable moments via the DIM, improving the stability of training. Finally, experiments on three datasets demonstrate the effectiveness of MABRL, which outperforms several state-of-the-art algorithms in alleviating traffic congestion with shorter training time. The contributions of this study are summarized as follows:
(1) We propose the MABRL algorithm, and apply it to control traffic lights at multiple intersections. MABRL uses broad networks to conduct models and process the joint information among agents. Compared with MADRL algorithms that employ gradient descent to update parameters in deep structure, MABRL computes the parameters using ridge regression, which achieves fast remodeling.
(2) To enhance the efficiency of interactions among agents in ITLC, we design a DIM based on the attention mechanism. DIM enables agents to aggregate information on specific intersections at appropriate steps, improving training stability.
(3) We conduct experiments on three different datasets, and the results demonstrate that MABRL outperforms several state-of-the-art algorithms in alleviating traffic congestion with shorter training time.

![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-02.jpg?height=1011&width=1193&top_left_y=1334&top_left_x=349)
Fig. 1. The framework of MABRL.

This paper is organized as follows. Section 2 summarizes the related work. Section 3 indicates the MABRL algorithm. In Section 4, the implementation of MABRL for ITLC has been introduced. Section 5 illustrates the experiment and results. Finally, Section 6 concludes the paper.

## 2. Related Work

The researches related to the MABRL for ITLC are briefly reviewed in this section. We first discuss the MADRL approaches, then introduce the BLS. Finally, the approaches based on MADRL and BLS for ITLC are presented in the subsection.

### 2.1. Multi-Agent Deep Reinforcement Learning

DRL is an important machine learning subfield and has achieved profound impact recently [35,3,10]. Many DRL-based methods have been proposed and used in various domains, including resource allocation, robot control, autonomous driving, traffic control, and other fields [48,19]. In particular, the DRL-based methods build the entity as an agent, and agents constantly explore the environment and maximize rewards to improve performance.

As the environment becomes complicated, MADRL-based approaches have been proposed to solve the issues of multiagent systems (MAS) [40,39,49]. The independent DRL-based methods were first used to solve the MAS problems, such as independent deep Q-Network, and independent actor-critic [30]. These methods have modeled each agent individually without considering the interactions among agents, so their robustness is weak. In order to improve the effectiveness of MADRL, the mutual influence of agents should be evaluated [27]. Three structures have been widely adopted to consider the interaction: centralized training and execution, distributed training and execution, centralized training and distributed execution (CTDE). Specifically, multi-agent incentive communication (MAIC), and swarm reinforcement learning (SRL) methods are based on distributed structure [43,50]. The frameworks of multi-agent deep deterministic policy gradient (MADDPG), QMIX, value-decomposition networks (VDN) and multi-agent variational exploration (MAVEN) methods are CTDE [25,29,20]. The manners for processing joint information are designed after confirming the structure of MADRL-based methods. The MAIC, SRL, and MAVEN methods have adopted DNNs to conduct joint observations among agents. MADDPG has evaluated the performance of agents by an entire critic according to the actions of all agents. QMIX and VDN have defined a total Q-value to process the value of agents. The deep structure of them helps to obtain the optimized parameters through gradient descent, and they improve the performance of algorithms by stacking more layers or turning parameters [41].

### 2.2. Broad Learning System

In 2017, Ph. Chen proposed BLS to substitutethe deep structure [4]. Traditional deep structures consist of an input layer, a hidden layer, and an output layer, as indicated in Fig. 2(a). The hidden layer contains multiple fully connected neural layers or convolutional layers, which have numerous nodes and connecting hyper-parameters. Thus, it is challenging for deep structure to ensure the efficiency of models while using less training time. Unlike the radial basis function (RBF) [23], which is a single-layer network based on deep structure, BLS is an incremental algorithm with a succinct structure constituted by the mapped and enhancement nodes. The structure of BLS is shown in Fig. 2(b). Input data X is first projected to the mapped nodes, forming the mapped layer $Z$ by randomly constructed parameters. The mapped layer $Z$ transfers to the enhancement nodes to conduct the enhancement layer $H$. The mapped layer $Z$ and enhancement layer $H$ are concatenated together, and utilize the connecting weight $W_{n}^{m}$ to conduct the final value. $W_{n}^{m}$ can be calculated by ridge regression directly. In summary, BLS has a succinct structure with fewer parameters, and the complexity and time-consuming of it for training are substantially relieved.

Recently, BLS-based algorithms have been proposed to improve performance in various fields. In the application of multilabel classification, BLS with network regularization relieves the data sparsity and adopts a kernel function to reduce noise,

![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-03.jpg?height=427&width=1527&top_left_y=1918&top_left_x=183)
Fig. 2. (a) The typical network architecture of deep structure. (b) The network structure of the BLS.

which aims to retain more valid information [12]. As BLS-based algorithms require massively labeled data, a semi-supervised method based on the steam regularization framework has been combined with BLS to improve the classification accuracy [47]. The reliability and efficiency of data sharing have been enhanced by integrating federated learning and BLS [44]. To solve the signal feedback problem, BLS has been integrated with RL to optimize the parameters of convolution networks [21]. Moreover, BLS-based approaches have been used in other fields, including image classification [42], medical care [1], maximum information exploitation [9], traffic flow prediction [16].

### 2.3. Intelligent Traffic Light Control

Intelligent transportation is a popular application of the internet of things, including the internet of vehicles, autonomous vehicles, traffic control, and so on [34,45]. The purpose of the above applications is to relieve traffic congestion and provide convenience for traveling. Especially, ITLC is the most efficient and direct mode.

With the development of MADRL and BLS, many algorithms are used to optimize ITLC. Most of them model each intersection as an agent. The states of agents are traffic condition, rewards are the number of waiting vehicles or waiting time, and agents adjust the duration of traffic lights to improve the vehicle access rate. In particular, the multi-agent deep deterministic policy gradient (MADDPG) method constructs models of intersections that aim to minimize the average waiting time of vehicles [15,31]. Multi-agent recurrent deep deterministic policy gradient (MARDDPG) is an optimization approach for MADDPG that utilizes the long short-term memory (LSTM) to capture the hidden state of agents [38]. In the scenario with mixed pedestrians and vehicles at a single intersection, MARDDPG has designed an adaptive traffic signal control strategy to reduce the waiting time of vehicles and pedestrians. Most algorithms need heavy traffic data exchange among adjacent intersections to reach adaptive traffic light signal control (ATSC), which is limited by bandwidth-limited communication links. The communication-efficient decentralized ATSC framework is designed for traffic networks with multiple intersections, and the generative adversarial network (GAN) is applied for traffic data recovery [36]. Cooperative important lenient double deep Q-network (CILDDQN) also provides a manner to reduce the cooperative difficulty among multiple agents [46]. It enhances the positive update by adjusting the parameters, and abandons useless experience through a forgetful experience mechanism. In addition, traffic prediction has been adopted to reduce the queue length of vehicles [16,14]. In order to support the application of the fast autonomous internet of things, the BRL method has been proposed [37]. The BRL algorithm combines BLS and the RL paradigm, achieving superior performance in ITLC. From the experimental results, the efficacy of BRL is comparable to DRL-based methods, and its execution time is less than the DRL-based methods. Except for BRL, another method has been proposed for intelligent city traffic services, and it has employed a semi-supervised double dueling algorithm based on BLS [32].

## 3. Proposed Approach

In this section, we demonstrate the motivation of our study. Then, we detail the implementation of MABRL.

### 3.1. Motivation

Fig. 2(a) illustrates the basic framework of deep structure. The hidden layer of deep structure contains a series of fully connected layers or convolutional layers. Besides, there are activation functions between layers. Most MADRL methods adopt deep structures to enhance perception ability, but they are subjected to a long training time and intricate structure. As the number of agents increases, the parameters of MADRL grow exponentially, and the training becomes time-consuming. BLS provides a novel way to substitute deep structure. It reduces the depth of networks and expands the network structures transversely, as Fig. 2(b) indicates. BLS adopts ridge regression to calculate the parameters directly, achieving fast remodeling.

Recently, BRL combined BLS and the RL paradigm to relieve traffic congestion at one intersection, which proves the effectiveness of BRL for adjusting traffic lights. In a multi-agent environment, the perceptions of agents are finite, and the decisions of agents are mutually influential, so it is necessary to consider the interaction among agents. In addition, the attention mechanism provides a manner to interact with others dynamically. Inspired by the BRL method and the attention mechanism, we propose the MABRL algorithm to enhance the performance of BRL in a multi-intersection environment.

### 3.2. The Implementation of MABRL

We introduce the implementation of MABRL in this section, which includes: 1) MABRL network structure; 2) interaction mechanism; 3) decision-making policy; and 4) update mechanism.

### 3.2.1. MABRL Network Structure

Fig. 1 demonstrates the framework of MABRL. Specifically, the network structure of MABRL is illustrated in Fig. 3. At time step $t$, agent $_{i}$ obtains the local observation $o_{t}^{i}$ from the multi-agent environment, $i \in\{1, \ldots, \mathfrak{n}\}$. According to the DIM, agent $_{i}$ obtains joint information $s_{t}^{j}$ from $\operatorname{agent}_{j}$, where $j \in\left\{1, \ldots, n_{i}^{j}\right\}, n_{i}^{j}$ is the number of other agents that need to interact. The state

![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-05.jpg?height=887&width=1547&top_left_y=183&top_left_x=169)
Fig. 3. The network structure of MABRL.

of agent $_{i}$ comprises the local observation $o_{t}^{i}$ and joint information $s_{t}^{j}$, where $s_{t}^{i}=\left\{o_{t}^{i}, s_{t}^{j}\right\}$. In addition, agent ${ }_{i}$ inputs $s_{t}^{i}$ to the evaluation broad network (EBN) to obtain action $a_{t}^{i}$ at time $t$. In particular, $o_{t}^{i}$ is processed by the mapped nodes of EBN, and the connection value of $o_{t}^{i}$ and $s_{t}^{i}$ are conducted by the enhancement nodes of EBN. The parameter of EBN is $\theta_{E}^{i}=\left\{W_{m}^{i}, \beta_{m}^{i}, W_{e}^{j}, \beta_{e}^{j}\right\}$, where $m$ indicates the mapped nodes, $e$ means the enhancement nodes, $W_{m}^{i}$ is the weight of mapped nodes, $\beta_{m}^{i}$ is the bias of mapped nodes, $W_{e}^{j}$ and $\beta_{e}^{j}$ are the parameters of enhancement nodes. Furthermore, agent $_{i}$ executes action $a_{t}^{i}$ in the environment to obtain new observation $o_{t+1}^{i}$, state $s_{t+1}^{i}$ and reward $r_{t}^{i}$. Then, agent ${ }_{i}$ stores $\left(s_{t}^{i}, s_{t+1}^{i}, a_{t}^{i}, r_{t}^{i}\right)$ into memory. Finally, agent ${ }_{i}$ updates the connecting weight $W_{i}$ by ridge regression. In summary, there are three critical parts of MABRL: the interaction mechanism, the decision-making policy and the update mechanism. We elaborate on the three sections as follows.

### 3.2.2. Interaction Mechanism

In order to enhance the effectiveness of the algorithm, most of MADRL approaches emphasize the interaction among agents. The communication neural network (CommNet) has been designed to manage the continuous variables of agents [28]. The bidirectionally coordinated network (BiCNet) shares partial parameters of agents to interact [24]. The targeted multi-agent communication (TarMAC) indicates that each agent actively selects other agents by addressing messages [7]. The above approaches focus on the interaction information, and agents cooperate with others at every decision-making time, increasing the computation burden. The attention mechanism has been adopted in MADRL. It provides a manner to capture necessary information to reduce communication costs dynamically [33,17].

Inspired by the attention mechanism, we design a dynamic interaction mechanism (DIM) to aggregate joint information with particular intersections at suitable moments. If the intersection is congested, it needs to cooperate with others to alleviate the current dilemma by transmitting joint information. Specifically, DIM includes two parts: determining of the time and relevant agents for interacting; processing the joint information by the broad network. We describe the details of DIM as follows.

Initially, we evaluate whether or not the local agent needs to interact according to $g_{t}$ after per-training. $g_{t}$ has been defined to reflect the current situation, which is calculated by:

$$
g_{t}=\sum_{i=0}^{\mathrm{n}-1} r_{t}^{i} / \mathrm{n}, \quad i \in\{0, \ldots, \mathrm{n}-1\},
$$

where $n$ represents the total number of agents, and $r_{t}^{i}$ denotes the reward of $a g e n t_{i}$. If the reward $r_{t}^{i}$ of $a g e n t_{i}$ is smaller than $g_{t}$, agent $_{i}$ needs to cooperate with the other agents at the next time step $t+1$, and the interactive label $T_{t}^{i}$ of it is true:

$$
T_{t}^{i}=\left\{\begin{array}{ll}
\text { True }, & r_{t}^{i} \leqslant g_{t} \\
\text { False }, & r_{t}^{i}>g_{t}
\end{array} .\right.
$$

Then, we confirm the relevant agents of agent $_{i}$. Since the position of agent is obtainable in most applications, we adopt the location information to reflect the relevance among agents. $p_{i}\left(x_{i}, y_{i}\right)$ indicates the position of $\operatorname{agent}_{i}, p_{j}\left(x_{j}, y_{j}\right)$ indicates the position of agent $_{j}$. We calculate the euclidean distance $d_{i}^{j}$ between $p_{i}\left(x_{i}, y_{i}\right)$ and $p_{j}\left(x_{j}, y_{j}\right)$ :

$$
d_{i}^{j}=\sqrt{\left(x_{i}-x_{j}\right)^{2}+\left(y_{i}-y_{j}\right)^{2}},
$$

then regard the distance $d_{i}^{T}$ as the threshold:

$$
D_{i}^{T}=f\left(d_{i}^{1}, \ldots, d_{i}^{j}\right),
$$

where $f(\cdot)$ is a function that determines the threshold, such as average, minimum, maximum, or median functions. After confirming $D_{i}^{T}$, we identify the number of relevant agents $n_{i}^{j}$ :

$$
n_{i}^{j}=\left\{\begin{array}{ll}
n_{i}^{j}, & d_{i}^{j}>D_{i}^{T} \\
n_{i}^{j}+1, & d_{i}^{j} \leqslant D_{i}^{T}
\end{array} .\right.
$$

The joint information of agent $_{i}$ is calculated by:

$$
\operatorname{DIM}\left(o_{t}^{i}, o_{t}^{j}\right)=\zeta_{i}\left(\phi_{i}\left(o_{t}^{i}\right), s_{t}^{j}\right), \quad s_{t}^{j}=\frac{1}{n_{i}^{j}} \sum_{j=0}^{n_{i}^{j}} w_{i}^{j} o_{t}^{j},
$$

where $o_{t}^{j}$ is the observation of $\operatorname{agent}_{j}, w_{i}^{j}=d_{i}^{j} / D_{i}^{T}$ is the relevance among agents, $j \in\left\{1, \ldots, n_{i}^{j}\right\} . \zeta_{i}(\cdot)$ and $\phi_{i}(\cdot)$ are the non-linear functions, which are defined in the mapped and enhancement nodes of MABRL. Besides, the $s_{t}^{i}\left(o_{t}^{i}, s_{t}^{j}\right)$ is regarded as the state of agent $_{i}$, and $s_{t+1}^{i}\left(o_{t+1}^{i}, s_{t+1}^{j}\right)$ is the state at the next time $t+1$.

### 3.2.3. Decision-Making Policy

There are two networks of MABRL for each agent, the EBN is used to make decisions and the TBN is adopted to update. EBN has mapped and enhancement nodes, and the parameters of it for each agent are $\theta_{E}^{i}=\left\{w_{m}^{i}, \beta_{m}^{i}, w_{e}^{j}, \beta_{e}^{j}\right\}$. Firstly, the observation $o_{t}^{i}$ of each agent transfers to the input features $X^{i}=\left[o_{1}^{i}, \ldots, o_{t}^{i}\right]$. Then, $X_{i}$ transfers to the mapped nodes calculated by:

$$
Z^{i}=\phi_{i}\left(X^{i} w_{m}^{i}+\beta_{m}^{i}\right),
$$

where $\phi_{i}(\cdot)$ is a nonlinear transformation. $w_{m}^{i}$ and $\beta_{m}^{i}$ are the random weights and biases of mapped nodes, which are randomly generated without updating. The mapped features of agent $_{i}$ are denoted as $Z^{i}=\left[Z_{1}^{i}, Z_{2}^{i}, \ldots, Z_{l_{m}}^{i}\right] . l_{m}$ is the number of mapping nodes. $s_{t}^{j}$ regards as the $X^{j}=\left[s_{1}^{j}, \ldots, s_{t}^{j}\right]$, and $Z^{i}$ combines the $X^{j}$ by:

$$
Z^{i}=\left[Z_{1}^{i}, \ldots, Z_{l_{m}}^{i} \mid X^{j}\right]=\left[\phi_{i}\left(o_{t}^{i} w_{m}^{i}+\beta_{m}^{i}\right) \mid s_{t}^{j}\right] .
$$

Then taking the $Z^{i}$ as the input of enhancement nodes to calculate the $H^{i}$ :

$$
H^{i}=\zeta_{i}\left(Z^{i} w_{e}^{j}+\beta_{e}^{j}\right),
$$

where $\zeta_{i}(\cdot)$ is a high-dimension nonlinear activation function, $w_{e}^{j}$ and $\beta_{e}^{j}$ are the weights and biases of enhancement nodes, which are randomly generated and remain unchanged. All the enhancement features of agent ${ }_{i}$ are denoted as $H^{i}=\left[H_{1}^{i}, H_{2}^{i}, \cdots, H_{l_{e}}^{i}\right] . l_{e}$ is the number of enhancement nodes. Connecting the mapped features $Z^{i}$ and enhancement features $H^{i}$ as $U_{i}$ :

$$
U_{i}=\left[Z_{1}^{i}, \ldots, Z_{l_{m}}^{i} \mid H_{1}^{i}, \ldots, H_{l_{e}}^{i}\right],
$$

where $U_{i}$ is the input of the output layer. When adding enhancement nodes (® in the Fig.3) to network to improve performance of MABRL, $\hat{U}_{i} \triangleq\left[U_{i} \mid H_{l_{e}+1}^{i}\right]$. According to the pseudo-inverse of partitioned matrix:

$$
I_{\left(l_{m}+l_{e}+1\right)}=\hat{U}_{i}^{+} \hat{U}_{i}=\hat{U}_{i}^{+}\left[U_{i} \mid H_{l_{e}+1}^{i}\right],
$$

where $I_{\left(l_{m}+l_{e}+1\right)}$ is the identity matrix, the pseudoinverse matrix of $\hat{U}_{i}$ is $\hat{U}_{i}^{+}$, and $\hat{U}_{i}^{+}$equals:

$$
\hat{U}_{i}^{+}=\left[\begin{array}{l}
U_{i}^{+}-d P^{T} \\
P^{T}
\end{array}\right], \quad d=U_{i}^{+} H_{l_{e}+1}^{i}, P^{T}=\left\{\begin{array}{ll}
\left(H_{l_{e}+1}^{i}-U_{i} d\right)^{+}, & \text {if }\left(H_{l_{e}+1}^{i}-U_{i} d\right)^{+} \neq 0 \\
\left(1+d^{T} d\right)^{-1} d^{T} U_{i}^{+}, & \text {if }\left(H_{l_{e}+1}^{i}-U_{i} d\right)^{+}=0
\end{array} .\right.
$$

Accordingly, the $\hat{W}_{i}$ is calculated by:

$$
\hat{W}_{i}=\left[\begin{array}{l}
W_{i}-d P^{T} Y_{i} \\
P^{T} Y_{i}
\end{array}\right]
$$

Therefore, the $U_{i}$ and $W_{i}$ are defined as:

$$
\begin{cases}U_{i}=U_{i}, W_{i}=W_{i}, & \text { if } H_{l_{e+1}}^{i} \in H^{i} \\ U_{i}=\hat{U}_{i}, W_{i}=\hat{W}_{i}, & \text { else }\end{cases}
$$

After obtaining the $U_{i}$ and $W_{i}$, they are transmitted to the output layer to obtain the $Q_{E}^{i}$, which is calculated by:

$$
Q_{E}^{i}\left(s_{t}^{i}, \theta_{E}^{i}\right)=U_{i} \times W_{i},
$$

Accordingly, we adopt the greedy algorithm to acquire the action:

$$
a_{t}^{i}=\operatorname{argmax}\left(Q_{E}^{i}\left(s_{t}^{i}, \theta_{E}^{i}\right)\right) .
$$

The $Q_{E}^{i}$ requires the weight $W_{i}$ to calculate the value. The $W_{i}$ is obtained from the TBN introduced in Section 3.2.4. According to the scheme of increment learning, Eq. 11-Eq. 13 deducing the parameters associated with $H_{l_{e}+1}^{i}$ need to be calculated, and other parameters without re-train. Thus, fast remodeling of MABRL can be realized. Compared with the approaches based on deep structure, which utilize gradient descent to update parameters, MABRL computes the pseudoinverse of added nodes and uses ridge regression to update their parameters. As the number of agents increases, the scale of updating parameters is raised. This mechanism guarantees the ability of decision-making and computational efficiency.

```
Algorithm 1: MABRL Algorithm
    Initialize the parameters \(\theta_{E}^{i}, \theta_{T}^{i}, W_{i}\) of each agent.
    for episode = 0 to \(\mathscr{M}\) do
        Initialize the environment;
        for \(\mathrm{t}=0\) to \(\mathscr{T}\) do
            Each agent obtains the observation \(o_{t}^{i}\);
            if \(t \leqslant k\) then
                Random initialization \(\theta_{E}^{i}\) and \(W_{i}\);
                Putting the \(\left\{o_{t}^{i}, \theta_{E}^{i}\right\}\) to EBN calculating the \(Q_{E}^{i}\) by Eq. (15);
                Storing the \(\left\{o_{t}^{i}, o_{t+1}^{i}, a_{t}^{i}, r_{t}^{i}\right\}\) in each memory;
            else
                    Determining the joint information \(s_{t}^{i}\left(o_{t}^{i}, s_{t}^{j}\right)\) as time \(t\) by Eq. (1)-(6);
                    Obtaining \(Q_{T}^{i}\) from TBN by Eq. (19);
                    Updating the \(W_{i}\) by Eq. (22);
                    Each agent inputs the \(s_{t}^{i}\) and \(W_{i}\) into EBN to obtain the action \(a_{t}^{i}\) by Eq. (16);
                end if
                Executing action \(a_{t}^{i}\), and calculate reward \(r_{t}^{i}\);
                Storing the ( \(s_{t}^{i}, s_{t+1}^{i}, a_{t}^{i}, r_{t}^{i}\) ) in memory;
            end for
            Updating the parameters of EBN and TBN at every \(\mathscr{K}\) episode by Eq. (23);
    end for
```


### 3.2.4. Update Mechanism

As $Q_{E}^{i}$ is calculated by $W_{i}$, the prime mission of update mechanism is to comfirm the $W_{i}$. Unlike the DRL approach, which modifies the hyperparameters with DNNs, MABRL adopts ridge regression to update $W_{i}$. In a flatted network, the pseudoinverse is adopted to calculate output-layer weights of neural networks. It is defined as the least square estimator of linear equations:

$$
\underset{W}{\arg \min }:\|X W-Y\|_{2}^{2}, W=\left(X^{T} X\right)^{-1} X^{T} Y,
$$

where $X$ is the input data, $W$ is the weight and $Y$ is the real value. However, if the data are not orthogonal, the results of the least square function are unsatisfactory or incorrect. Ridge regression adds a positive number to the diagonal of $X^{T} X$ or $X X^{T}$ :

$$
\underset{W}{\arg \min }:\|X W-Y\|_{2}^{2}+\lambda\|W\|_{2}^{2}, W=\left(\lambda I+X X^{T}\right)^{-1} X^{T} Y,
$$

where $\lambda$ is the coefficient of ridge regression, $I$ is the identity matrix [11]. Thus, ridge regression has been adopted to find desired connection weights [4].

According to the principle of BLS, we randomly initialize $W_{i}$ at time $k$. During the execution period $\mathscr{T}$, each agent stores the $\left(s_{t}^{i}, s_{t+1}^{i}, a_{t}^{i}, r_{t}^{i}\right)$ into memory, and agent has sufficient samples after pre-training. In order to optimize $W_{i}$, we calculate $Q_{T}^{i}$ as follows:

$$
Q_{T}^{i}\left(s_{t+1}^{i}, \theta_{T}^{i}\right)=U_{i^{\prime}} \times W_{i^{\prime}},
$$

where $\theta_{T}^{i}=\left\{w_{m}^{i}, \beta_{m^{\prime}}^{i}, w_{e}^{j}, \beta_{e^{\prime}}^{j}\right\}, W_{i}{ }^{\prime}$ is obtained from EBN. Then, the target value $Y_{i}$ is formulated as:

$$
Y^{i}=\left\{\begin{array}{l}
r_{t}^{i}, \quad t<\mathscr{T}, \\
r_{t}^{i}+\gamma Q_{T}^{i}\left(s_{t+1}^{i}, \theta_{T}^{i}\right), t \geqslant \mathscr{T} .
\end{array}\right.
$$

After obtaining the output $Y^{i}$, the optimization problem is formulated by ridge regression:

$$
\underset{W_{i}}{\arg \min }:\left(\left\|U_{i} W_{i}-Y^{i}\right\|_{2}^{2}+\lambda\left\|W_{i}\right\|_{2}^{2}\right), W_{i}=\left(U_{i} U_{i}^{T}+\lambda I_{i}\right)^{T} U_{i}^{T} Y_{i},
$$

which $I_{i}$ denotes an identity matrix with proper dimensions, and $\lambda$ is a non-negative constant for regularization. When $\lambda \rightarrow 0$, the above solution is equivalent to:

$$
W_{i}=U_{i}^{+} Y_{i}, W_{i}^{+}=\lim _{\lambda \rightarrow 0}\left(U_{i} U_{i}^{T}+\lambda I_{i}\right)^{-1} U_{i}^{T} Y_{i},
$$

where $U_{i}^{+}$denotes the pseudoinverse of $U_{i}$. After $\mathscr{K}$ episode, $\theta_{T}$ is updated by:

$$
\theta_{T}^{i}=\epsilon \times \theta_{T}^{i}+(1-\epsilon) \times \theta_{E}^{i},
$$

where $\epsilon$ is the coefficient of soft update. In summary, the MABRL algorithm uses the broad network to process the joint information among agents for making decisions, and update the parameter $W_{i}$ by ridge regression. The notations about the framework are described in Table 1, and the pseudocode of MABRL is illustrated in Algorithm 1.

## 4. The MABRL Algorithm for Intelligent Traffic Light Control

Each intersection is modeled as an agent by MABRL in an encironment with multiple junctions. The state of agent is the traffic conditions, its action controls the alternation of traffic lights, and its reward reflects the congestion circumstances. Fig. 4 shows the structure of MABRL for ITLC, and the symbols are specified in Table 2. Then, we indicate the models as follows.

State: Each agent observes the number of vehicles $n_{t}^{i}$, the waiting time $\omega_{t}^{i}$, and the queue length $\ell_{t}^{i}$ of each lane at time $t$. The data of each intersection during $\Delta t$ is:

$$
\mathscr{X}_{t}^{i}=\sum_{t=0}^{\Delta t} \sum_{1}^{l} x_{t}^{i}, \quad \mathscr{X}_{t}^{i} \in\left\{\mathscr{N}_{t}^{i}, \mathscr{W}_{t}^{i}, \mathscr{L}_{t}^{i}\right\}, \quad x_{t}^{i} \in\left\{x_{t}^{i}, \omega_{t}^{i}, \ell_{t}^{i}\right\},
$$

where $\mathscr{X}_{t}^{i}$ is a symbol that represents the $\mathscr{N}_{t}^{i}, \mathscr{W}_{t}^{i}, \mathscr{L}_{t}^{i} . x_{t}^{i}$ represents the $x_{t}^{i}, w_{t}^{i}, e_{t}^{i} . l$ is the number of lanes of each intersection. We collect the data of each lane in the intersection, and the observation is $o_{t}^{i}=\left\{\mathcal{N}_{t}^{i}, \mathscr{W}_{t}^{i}, \mathscr{L}_{t}^{i}\right\}$. In the MABRL algorithm, agents combine the local observation $o_{t}^{i}$ and the joint information $s_{t}^{j}$ as the state $s_{t}^{i}\left\{o_{t}^{i}, s_{t}^{j}\right\}$. The $s_{t}^{j}$ is introduced in Section 3.2.2, and we adopt the minimum as the $f(\cdot)$ to determine the threshold.

Action: Each agent obtains the state $s_{t}^{i}$ from the environment and inputs $s_{t}^{i}$ into EBN to obtain the action $a_{t}^{i}$, which is indicated in Section 3.2.3. The action of ITLC is used to control the traffic phase, as Fig. 6 shows. Regarding the policy for decisionmaking in MABRL, the probability of each phase will be calculated by:

$$
\left(\psi_{p_{1}}^{i}, \ldots, \psi_{p_{\mathrm{i}}}^{i}, \ldots, \psi_{p_{\mathrm{p}}}^{i}\right)=Q_{E}^{i}\left(s_{t}^{i}, \theta_{E}^{i}\right),
$$

where $p_{\mathrm{i}}$ indicates the phase, $\mathfrak{i} \in\{1, \ldots, \mathfrak{p}\}$, and $\mathfrak{p}$ is the number of phases. According to the greedy policy, each agent chooses the maximum value of the probability in phase as the action $a_{i}^{t}$ of agent:

$$
a_{t}^{i}=\operatorname{argmax}\left(\psi_{p_{1}}^{i}, \ldots, \psi_{p_{\mathrm{i}}}^{i}, \ldots, \psi_{p_{\mathrm{p}}}^{i}\right) .
$$

Reward: We record the traffic condition of each intersection during execution time $\Delta t$. Given the reason that queue length immediately reflects the traffic situation, we adopt the queue length as the reward:

Table 1
(a) is the parameters in the broad network of MABRL. (b) is the notations of the MABRL Algorithm.
| Symbol | Meaning |
| :--- | :--- |
| (a) |  |
| $Q_{E}^{i}$ | The action value of agent $_{i}$ |
| $\theta_{E}^{i}$ | The parameters of agent $_{i}$ in EBN |
| $w_{m}^{i}$ | The weight of mapped nodes in EBN |
| $\beta_{m}^{i}$ | The bias of mapped nodes in EBN |
| $l_{m}$ | The number of mapped nodes in EBN |
| $w_{e}^{j}$ | The weight of enhancement nodes in EBN |
| $\beta_{e}^{j}$ | The bias of enhancement nodes in EBN |
| $l_{e}$ | The number of enhancement nodes in EBN |
| $W_{i}$ | The updating weight of agent ${ }_{i}$ |
| $\theta_{T}^{i}$ | The parameters of agent $_{i}$ in TBN |
| (b) |  |
| $o_{t}^{i}$ | The observation of agent ${ }_{i}$ |
| $s_{t}^{j}$ | The relevant information of agent ${ }_{j}$ |
| $s_{t}^{i}$ | The state of agent ${ }_{i}$ |
| $a_{t}^{i}$ | The action of agent ${ }_{i}$ |
| $r_{t}^{i}$ | The reward of agent ${ }_{i}$ |
| n | The total number of agents |
| $\mathscr{M}$ | The total training episodes |
| $\mathscr{T}$ | The total time of each episode |
| k | The pre-training time of each episode |
| $\mathscr{K}$ | The update frequency of $\theta_{T}^{i}$ |


![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-09.jpg?height=687&width=1334&top_left_y=1173&top_left_x=280)
Fig. 4. The structure of MABRL for ITLC.

Table 2
Notations of MABRL for ITLC.
| Symbol | Meaning |
| :--- | :--- |
| $\mathscr{N}_{t}^{i}$ | The number of vehicles in each intersection |
| $\mathscr{W}_{t}^{i}$ | The waiting time of each intersection |
| $\mathscr{L}_{t}^{i}$ | The queue length of each intersection |
| $N$ | The total number of intersections |
| $\Delta t$ | The execution time |


$$
R_{t}^{i}=\sum_{t=0}^{\Delta t} w_{l} \times L_{t}^{i},
$$

where $w_{l}$ represents the weight of queue length, and $L_{t}^{i}$ is the negative value. The fewer waiting vehicles at the junction, the higher reward value of agents. In addition to recording the performance of the current action, rewards also guide the update of TBN and EBN. TBN adopts rewards to calculate the target value $Y^{i}$, then uses the $Y^{i}$ to update the $W_{i}$ of EBN by pseudoinverse. Each agent of MABRL maximizes reward by updating policy, and the update mechanism is detailed in Section 3.2.4.

## 5. Experiment

In this section, we conduct experiments to compare the performance of MABRL with seven algorithms on three open traffic datasets. This section describes datasets, experimental details and experimental results,respectively.

### 5.1. Datasets

We adopt three experimental datasets which obtained by the open database ${ }^{1}$. Each dataset includes the independent vehicle data and road network. Particularly, these datasets have been simplified due to the low quality of the original data, which was gathered via surveillancecameras or GPS data. The information about the three datasets is shown in Table 3, and we introduce the detail of datasets as follows.

G-X Dataset: The G-X dataset is generated artificially according to the Gaussian distribution. In this dataset, 60\% vehicles go straight, 30\% vehicles turn right, and the remaining vehicles turn left. The speed of each vehicle is restricted to 35 km per hour. It comprises 8412 vehicles in total. The road network structure is collected from openstreetmap ${ }^{2}$, as Fig. 5(a) shows.

Jinan Dataset: The dataset is derived from surveillance data in Hongqi Street of Jinan and has been simplified due to the poor quality of real data. It provides traffic conditions of the road network with 12 junctions and 2983 vehicles. The road network structure is depicted in Fig. 5(b).

Hangzhou Dataset: The Hangzhou dataset comes from the GPS data from taxis on Gudang Street. This dataset includes 6295 cars and 16 junctions, and the road network is shown in Fig. 5(c).

### 5.2. Experimental Details

This section includes: (1) experimental setup; (2) evaluative indicators; and (3) comparison algorithms.

### 5.2.1. Experimental Setup

We conduct experiments on the simulator named cityflow $(\mathrm{CF})^{3}$. CF is operated on a desktop equipped with the Ubuntu operating system, an Intel i7 processor and 32 GB of RAM. It is able to visualize the road network and traffic flow with time. The number of vehicles and the travel time can be obtained from CF.

In this experiment, each intersection is modeled as an agent. The state of agent is the traffic condition, reward is defined by the queue length of waiting vehicles, and actions determine the phases of traffic light. Four phases are used to adjust the traffic light, as Fig. 6 shows. Particularly, vehicles in the east-west direction go straight at phase 1 and turn left at phase 2. Vehicles in the south-north direction go straight at phase 3 and turn left at phase 4. Moreover, we outline the value of parameters: the total number of episodes is 100, the memory capacity is 10000, and the learning rate $\alpha$ is 1e-3. In addition, the width of the model affects the performance of BRL. According to the statement of BRL, the width is determined by the enhancement nodes $l_{e}$ in the incremental learning method [37]. We conduct two comparison experiments to obtain an appropriate value of $l_{e}$. As can be seen in Fig. 7, the average reward value of MABRL with $\left(l_{m}: 10, l_{e}: 100\right)$ enhances $12.48 \%$ than the MABRL with $\left(l_{m}: 10, l_{e}: 25\right)$, but the training time prolongs by more than 50\%. In order to tradeoff the performance and training time, we discreetly define the number of mapped nodes $l_{m}$ as 10, and the number of enhancement nodes $l_{e}$ as 25 . The settings of MABRL are demonstrated in Table 4.

### 5.2.2. Evaluative Indicators

The approaches for ITLC aim to alleviate traffic congestion with shorter training time. We evaluate the performance of algorithms according to the reward, average travel time and total training time. The above three evaluative indicators are listed as follows.

Reward: The reward value illustrates the total number of vehicles waiting at intersections, calculated by Eq. 27. A shorter queue length is regarded as an algorithm with a higher reward.

Average Travel Time: This element represents the average duration of all vehicles across the road network. The shorter travel time represents the shorter waiting time.

[^1]Table 3
The information of three datasets.
| Datasets | Number of Intersections | Time Span (seconds) | Number of Vehicles |
| :--- | :--- | :--- | :--- |
| G-X Dataset | 9 | 3600 | 8412 |
| Jinan Dataset | 12 | 3600 | 2983 |
| Hangzhou Dataset | 16 | 3600 | 6295 |


![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-11.jpg?height=486&width=1499&top_left_y=473&top_left_x=193)
Fig. 5. The road network of three condition.

![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-11.jpg?height=407&width=1489&top_left_y=1072&top_left_x=197)
Fig. 6. The phases of traffic light.

![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-11.jpg?height=598&width=1497&top_left_y=1721&top_left_x=193)
Fig. 7. The performance of different enhancement nodes in MABRL, (a) is the reward of different numbers in enhancement nodes, (b) is the training time of different numbers in enhancement nodes..

Table 4
The parameter settings of MABRL.
| Model Parameter | Symbol | Value |
| :--- | :--- | :--- |
| Decay coefficient | $\gamma$ | 0.99 |
| Iterations | episode | 100 |
| Memory capacity | m | 10000 |
| Learning rate | $\alpha$ | 0.001 |
| The number of mapped nodes | $l_{m}$ | 10 |
| The number of enhancement nodes | $l_{e}$ | 25 |


Total Training Time: The total training time is the sum of the training time of each algorithm in each episode. The shorter time illustrates the high computational efficiency of algorithms.

### 5.2.3. Comparison Algorithms

We compare MABRL with several state-of-art algorithms. The fixed time traffic light control (FT) and self-organizing traffic light control (SOTL) approaches are the traditional approaches for ITLC. Single agent deep reinforcement learning (SADRL), MARDDPG, CILDDQN and GD-ATSC are DRL-based methods, and single agent broad reinforcement learning (SABRL) is based on BRL. To ensure the algorithms are comparable, the definition of the state, reward, and action of each algorithm are the same. The comparison algorithms are elucidated as follows. Fixed time traffic light control (FT) [26]: The FT method depends on the phase duration of traffic lights. When the duration exceeds the pre-determined period, the traffic lights change to the next phase by cycle. Self-organizing traffic light control (SOTL) [6]: SOTL is an improved approach of FT. SOTL selects the phase by comparing the measured values with predetermined thresholds. The phase will change when the estimated value exceeds the threshold. Single agent deep reinforcement learning (SADRL) [22]: The SADRL method is based on the traditional DQN method. This method models a single agent to process the whole traffic conditions. Single agent broad reinforcement learning (SABRL) [37]: The SABRL method models a single agent to control whole traffic lights in the road network. Unlike the SADRL with a deep network structure, SABRL utilizes a broad network to process the observation of agents. Multi-agent recurrent deep deterministic policy gradient (MARDDPG) [38]: The MARDDPG approach is based on MADDPG, which models each intersection as an agent. Each agent has its actor and critic network without additional channels for communication. To alleviate the instability of multiple agents, MARDDPG adopts LSTM to the network to process the observation of local agents.

Cooperative important lenient double deep Q-network (CILDDQN) [46]: The CILDDQN algorithm models each intersection as an independent agent. Two mechanisms have been designed to regulate experience training and mitigate forgetful experiences to reduce the cooperative learning difficulty.

GAN-aided decentralized ATSC (GD-ATSC) [36]: The GD-ATSC algorithm is a decentralized DRL algorithm. In order to achieve collaboration among adjacent intersections, the local intersection adopts GAN to recover traffic data and uses the value decomposition technique to obtain the global reward. The algorithm is robust to traffic flow variations by interacting with the environment.

### 5.3. Experimental Results

We analyze the experimental results in three portions. The first section introduces the performance of DRL-based and BRL-based approaches. The second section compares the capability of single-agent and multi-agent algorithms. The last section indicates the effect of the interaction mechanism in MABRL.

### 5.3.1. The Performance of DRL-based and BRL-based Approaches

This section compares the performance of DRL-based approaches with BRL-based methods. In particular, the SADRL, MARDDPG, CILDDQN and GD-ATSC approaches are based on DRL. MABRL and SABRL are BRL-based methods. To demonstrate the performance of MABRL and other approaches, Fig. 8 and Fig. 9 depict the training processes of reward and average travel time. The average value of reward and travel time are detailed in Table 5, and Table 6 lists the total training time of multiagent algorithms. In the G-X dataset, the reward values of MABRL are 17.11\%, 1.87\% and 6.56\% higher than MARDDPG, CILDDQN and GD-ATSC, although the reward curves of them are coincidental. Moreover, the average travel time of MABRL is not the shortest, but the total training time of MABRL is 35.03\%, 27.51\% and 18.22\% faster than the above three algorithms, respectively. In the Jinan datasets, the reward value of MABRL are 15.65\%, 15.59\%, and 16.60\% better than MARDDPG, CILDDQN and GD-ATSC, respectively. According to Table 6, the training time of MABRL is 34.57 s, 24.73 s and 18.45 s less than the above three algorithms at each episode. In the Hangzhou datasets, the reward of MABRL is better than other DRL-based methods, and it has minimal traveling time. MABRL decreases by 28.10\%, 28.31\% and 25.24\% in training time, respectively. In three datasets, the performance of SADRL and SABRL are similar, the maximum difference in reward of them is 4.16, and the minimum difference is 0.98. Nevertheless, the training processes of SABRL are more stable than SADRL.

The results detail that the efficacy of SABRL and SADRL are similar, and the performance of MABRL is better than the DRLbased approaches. Particularly, the total traveling time of MABRL is shorter than DRL-based methods. The main reason for this phenomenon is that their network structures are different. The layers of DRL-based methods are deeper than BRL-based

![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-13.jpg?height=1122&width=1412&top_left_y=179&top_left_x=240)
Fig. 8. Experimental results in three datasets. (a) is the rewards in the G-X dataset, (b) is the rewards in the Jinan dataset, (c) is the rewards in the Hangzhou dataset, and (d) is the reward of MABRL in different datasets.

methods, and their number of updating hyper-parameters is more than BRL-based methods. Moreover, the DRL-based methods update parameters by policy gradient, and the BRL-based methods adopt pseudoinverse to calculate the parameters based on the last parameters. In conclusion, the MABRL performs better than DRL-based methods and has a shorter training time.

### 5.3.2. The Effect of Single-Agent and Multi-Agent Approaches

The SADRL and SABRL are single-agent approaches. MARDDPG, CILDDQN, GD-ATSC and MABRL are multi-agent approaches. In three datasets, the average rewards of multi-agent approaches are 18.56\%, 31.08\%, 32.18\% higher than SADRL, and $6.15 \%, 12.68 \%, 19.94 \%$ better than the SABRL approach, respectively. In particular, the average travel time of MABRL reduces $32.29 \mathrm{~s}, 29.21 \mathrm{~s}$ and 29.62 s than SADRL, and $11.95 \mathrm{~s}, 9.40 \mathrm{~s}$ and 10.12 s shorter than SABRL in three datasets at every episode, respectively.

The single-agent methods handle the global information about the traffic situation. However, most of these methods disregard the communication among multiple intersections, resulting in long queue lengths and travel time. The number of agents in the G-X dataset is fewer than in other datasets, and the difference between the Single-Agent and Multi-Agent methods is less than in other datasets. As the number of intersections increases, the difference between them is more than 30\%. In contrast, the multi-agent methods model each intersection as an agent to control the traffic lights, and design interactive mechanisms to process the joint information. MARDDPG adopts LSTM to capture the hidden joint information. CILDDQN designs an optimistic parameter to regulate updateing and uses a forgetful experience mechanism to ignore the unimportant experience. GD-ATSC utilizes the converged GAN model to generate the joint information, and updates the parameters by value decomposition. In the experimental setup of GD-ATSC, intersections that have neighbors in four directions are modeled as agents, and the fixed-time schedule controls the other intersections. When the number of intelligent intersections is equal to or more than the number of other intersections, the performance of the intelligent intersections can be well evaluated. However, when the number of intelligent intersections is less than the number of other intersections, the performance of the whole road network is determined by the fixed-time scheme. To make the experiments comparable, we model each intersection as an agent that adopts the same execution network, and the center intersection is updated by the total q-value obtained from the mixing network. The reward value and travel time of the above three algorithms are sim-

![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-14.jpg?height=1090&width=1410&top_left_y=179&top_left_x=242)
Fig. 9. Experimental results of average travel time in three datasets. (a) is the average travel time in the G-X dataset, (b) is the average travel time in the Jinan dataset, (c) is the average travel time in the Hangzhou dataset, and (d) is the average travel time of MABRL in different datasets..

Table 5
Experimental results of algorithms on three datasets.
| Algorithms | Datasets |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | G-X Dataset |  | Jinan Dataset |  | Hangzhou Dataset |  |
|  | Reward | Average Travel Time | Reward | Average Travel Time | Reward | Average Travel Time |
| FT | -54.46 | 322.29 | -54.46 | 369.03 | -10.68 | 369.56 |
| SOTL | -45.11 | 301.15 | -19.14 | 287.05 | -6.85 | 334.55 |
| SADRL | $-32.52 \pm 19.44$ | $226.92 \pm 81.97$ | $-19.74 \pm 10.73$ | $300.82 \pm 44.28$ | $-6.41 \pm 2.02$ | $335.55 \pm 22.15$ |
| SABRL | $-28.22 \pm 14.41$ | $206.58 \pm 60.08$ | $-15.58 \pm 5.90$ | $281.01 \pm 25.24$ | $-5.43 \pm 1.70$ | $317.45 \pm 22.43$ |
| MARDDPG | $-29.75 \pm 20.40$ | $193.07 \pm 64.67$ | $-14.12 \pm 5.75$ | $274.17 \pm 25.19$ | $-4.77 \pm 1.66$ | $311.37 \pm 20.77$ |
| CILDDQN | $-25.13 \pm 16.03$ | $193.20 \pm 62.04$ | $-14.11 \pm 5.37$ | $274.55 \pm 23.84$ | $-4.49 \pm 1.73$ | $308.16 \pm 22.04$ |
| GD-ATSC | $-26.39 \pm 17.74$ | $198.24 \pm 70.08$ | $-14.28 \pm 5.89$ | $275.03 \pm 26.16$ | $-4.79 \pm 1.73$ | $311.86 \pm 21.95$ |
| MABRL | $-24.66 \pm 16.20$ | $193.24 \pm 64.15$ | $-11.91 \pm 6.95$ | $262.71 \pm 21.51$ | $-3.34 \pm 2.23$ | $292.34 \pm 30.18$ |


Table 6
The total training time of multi-agent algorithms on three datasets.
| Algorithms | Datasets |  |  |
| :--- | :--- | :--- | :--- |
|  | Total Training Time (seconds) |  |  |
|  | G-X Dataset | Jinan Dataset | Hangzhou Dataset |
| MARDDPG | 6551.59 | 8686.68 | 8900.22 |
| CILDDQN | 5871.93 | 7702.49 | 8926.32 |
| GD-ATSC | 5204.69 | 7074.84 | 8559.71 |
| MABRL | 4256.52 | 5229.68 | 6399.31 |


![](https://cdn.mathpix.com/cropped/2132fb1c-89cc-4551-9d08-8909e61efe6f-15.jpg?height=409&width=1555&top_left_y=177&top_left_x=169)
Fig. 10. The performance of interaction mechanisms on three datasets.

Table 7
The results of MABRL in different interaction mechanisms on three datasets.
| Algorithms | Datasets |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | G-X Dataset |  | Jinan Dataset |  | Hangzhou Dataset |  |
|  | Reward | Average Travel Time | Reward | Average Travel Time | Reward | Average Travel Time |
| MABRL_RANDOM | $-31.23 \pm 15.25$ | $216.65 \pm 63.22$ | $-14.92 \pm 6.81$ | $278.54 \pm 29.76$ | $-4.83 \pm 1.87$ | $308.63 \pm 24.98$ |
| MABRL_FIX | $-26.16 \pm 15.09$ | $204.25 \pm 63.89$ | $-14.50 \pm 6.97$ | $275.73 \pm 29.76$ | $-4.85 \pm 1.65$ | $312.07 \pm 21.92$ |
| MABRL_DIM | $-24.66 \pm 16.21$ | $193.24 \pm 64.15$ | $-11.91 \pm 6.95$ | $262.71 \pm 32.51$ | $-3.34 \pm 2.23$ | $292.34 \pm 30.18$ |


ilar, but the total training time of GD-ATSC is shorter than MARDDPG and CILDDQN. The reason is that GD-ATSC adopts welltrained GAN models to recover neighbor data without collecting and storing data at every execution time. Moreover, the training time of MABRL is shorter than GD-ATSC. Except for the reason of network structure, another reason is that GD-ATSC needs to train the GAN model before training the model of agents. MABRL collects the necessary joint information at suitable moments rather than every time.

In conclusion, the differences in rewards and travel time between multi-agent approaches are slight, especially in the G-X dataset, but the training time of MABRL is faster than other algorithms. Moreover, as the number of intersections increases, the difference between MABRL and other multi-agent approaches increases. Therefore, the multi-agent approaches receive a greater reward and shorter travel time than single-agent methods in the experiments. MABRL performs better with a shorter training time than other multi-agent approaches.

### 5.3.3. The Effectiveness of Interaction Mechanism

To evaluate the efficacy of DIM, we define three compared algorithms: MABRL_DIM, MABRL_FIX, and MABRL_RANDOM. The interactive time of MABRL_FIX is fixed, and MABRL_RANDOM interacts with other intersections at a random time. Firstly, we compare the performances of MABRL_FIX and MABRL_RANDOM. As can be seen in Fig. 10(a), MABRL_RANDOM performs worse than MABRL_FIX. In the Jinan dataset, the difference between them becomes smaller, as illustrated in Fig. 10 (b). Fig. 10(c) demonstrates that MABRL_RANDOM performs better than the MABRL_FIX method. However, the curves of MABRL_RANDOM are unstable in all experiments. The reason for this phenomenon is the uncertainty of joint information among agents, which influences decision-making. Secondly, we compare the MABRL_FIX and MABRL_DIM. The reward of MABRL_DIM is $5.7 \%, 17.86 \%$ and $31.13 \%$ higher than the MABRL_FIX in the three datasets, respectively. Besides, the travel time of MABRL_DIM is also lower than MABRL_FIX. Although the curves of the MABRL_FIX are steady, its reward values are lower than the MABRL_DIM. Thus, it is difficult to set an appropriate fixed value to achieve better results.

According to Fig. 10 and Table 7, MABRL_ DIM has higher rewards and less travel time than the other two approaches. The performances of MABRL_FIX and MABRL_RANDOM demonstrate that the decision has negative influences when the interaction mechanism is unsuitable. Consequently, MABRL_DIM is more stable and efficient than MABRL_RANDOM and MABRL_FIX.

## 6. Conclusion

This paper proposes the MABRL approach for ITLC in multiple intersections. Unlike the MADRL methods that use deep architecture, MABRL uses broad architecture to control traffic lights. Specifically, each agent of MABRL uses a broad network to build a model and process the state information. Moreover, the ridge regression method has been adopted to update the connecting parameters. In addition, we design DIM based on the attention mechanism to regulate the interaction process in MABRL, and conduct the joint information among agents by adopting enhancement nodes. We first confirm the number of mapped and enhancement nodes in the experimental section by comparing and analyzing. Then, we conduct experiments with seven algorithms on three different datasets. The compelling experimental results demonstrate that MABRL can effec-
tively relieve traffic congestion with shorter training time. Future work will concentrate on the succinct and effective structure of MABRL, and utilize it to optimize the performance of real applications.

## CRediT authorship contribution statement

Ruijie Zhu: Conceptualization, Methodology, Formal analysis, Investigation, Supervision, Writing - original draft. Lulu Li: Conceptualization, Methodology, Formal analysis, Investigation, Writing - original draft. Shuning Wu: Conceptualization, Investigation, Writing - review \& editing. Pei Lv: Supervision, Writing - review \& editing. Yafei Li: Supervision, Writing review \& editing. Mingliang Xu: Supervision, Writing - review \& editing.

## Declaration of Competing Interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Acknowledgment

This work was supported in part by the National Science Foundation of China under Grant 62001422, and Henan Scientific and Technology Innovation Talents under number 22HASTIT016.

## References

[1] R. Ali, B. Sheng, P. Li, Y. Chen, H. Li, P. Yang, Y. Jung, J. Kim, and C.P. Chen. Optic disk and cup segmentation through fuzzy broad learning system for glaucoma screening. IEEE Trans. Ind. Informat., 17(4), 2020.
[2] D. Bertsekas. Multiagent reinforcement learning: Rollout and policy iteration. IEEE/CAA J. Autom. Sinica, 8(2), 2021.
[3] S. Chang-Yin and M. Chao-Xu. Important scientific problems of multi-agent deep reinforcement learning. Acta Automat. Sinica, 46(7), 2020.
[4] C.P. Chen, Z. Liu, Broad learning system: A new learning paradigm and system without going deep, Proc. Youth Acad. Annual Conf. Chinese Assoc. Auto. (2017).
[5] C.P. Chen and Z. Liu. Broad learning system: An effective and efficient incremental learning system without the need for deep architecture. IEEE Trans. Neural Netw. Learn. Syst., 29(1), 2017.
[6] S.-B. Cools, C. Gershenson, and B. D'Hooghe. Self-organizing traffic lights: A realistic simulation. In Proc. appl. self-organizing syst. 2013.
[7] A. Das, T. Gervet, J. Romoff, D. Batra, D. Parikh, M. Rabbat, and J. Pineau. Tarmac: Targeted multi-agent communication. In Proc. Conf. Mach. Learn., 2019.
[8] Q. Feng, Z. Liu, C.P. Chen, Broad and deep neural network for high-dimensional data representation learning, Inform. Sci. (2022).
[9] M. Han, W. Li, S. Feng, T. Qiu, and C.P. Chen. Maximum information exploitation using broad learning system for large-scale chaotic time-series prediction. IEEE Trans. Neural Netw. Learn. Syst., 32(6), 2020.
[10] L. Hirsch, G. Katz, Multi-objective pruning of dense neural networks using deep reinforcement learning, Inform. Sci. (2022).
[11] A.E. Hoerl, R.W. Kennard, Ridge regression: Biased estimation for nonorthogonal problems, Technometrics 12 (1) (1970).
[12] J. Huang, C.-M. Vong, C.P. Chen, Y. Zhou, Accurate and efficient large-scale multi-label learning with reduced feature broad learning system using label correlation, IEEE Trans. Neural Netw. Learn. Syst. (2022).
[13] A. Jarwan, M. Ibnkahla, Edge-based federated deep reinforcement learning for iot traffic management, IEEE Internet Things J. (2022).
[14] M.A.S. Kamal, T. Hayakawa, and J.-I. Imura. Development and evaluation of an adaptive traffic signal control scheme under a mixed-automated traffic scenario. IEEE Trans. Intell. Transp. Syst., 21(2), 2019.
[15] S. Li, Multi-agent deep deterministic policy gradient for traffic signal control on urban road network, In Adv. Electr. Eng. Comput. App. (2020).
[16] D. Liu, S. Baldi, W. Yu, J. Cao, and W. Huang. On training traffic predictors via broad learning structures: A benchmark study. IEEE Trans. Syst., Man, Cybern., Syst., 2020.
[17] Y. Liu, W. Wang, Y. Hu, J. Hao, X. Chen, Y. Gao, Multi-agent game abstraction via graph attention neural network. In Proc. AAAI conf, Artif. Intell. (2020).
[18] R. Lowe, Y.I. Wu, A. Tamar, J. Harb, O. Pieter Abbeel, I. Mordatch, Multi-agent actor-critic for mixed cooperative-competitive environments, In Adv. Neural Inf. Process. Syst. (2017).
[19] Q. Lu, H. Jung, K.-D. Kim, et al, An optimization-based approach for resilient connected and autonomous intersection crossing traffic control under v2x communication, IEEE Trans. Intell. Veh. (2021).
[20] A. Mahajan, T. Rashid, M. Samvelyan, S. Whiteson, Maven: Multi-agent variational exploration, Adv. Neural Inf. Process. Syst. (2019).
[21] R. Mao, R. Cui, C.P. Chen, Broad learning with reinforcement learning signal feedback: Theory and applications, IEEE Trans. Neural Netw. Learn. Syst. (2021).
[22] V. Mnih, K. Kavukcuoglu, D. Silver, A. Graves, I. Antonoglou, D. Wierstra, M. Riedmiller, Playing atari with deep reinforcement learning, 2013, arXiv:1312.5602.
[23] J. Park and I.W. Sandberg. Universal approximation using radial-basis-function networks. Neural Comput., 3(2), 1991.
[24] P. Peng, Y. Wen, Y. Yang, Q. Yuan, Z. Tang, H. Long, and J. Wang. Multiagent bidirectionally-coordinated nets: Emergence of human-level coordination in learning to play starcraft combat games. arXiv:1703.10069, 2017.
[25] T. Rashid, M. Samvelyan, C. Schroeder, G. Farquhar, J. Foerster, and S. Whiteson. Qmix: Monotonic value function factorisation for deep multi-agent reinforcement learning. In Proc. Intern. Conf. Mach. Learn., 2018.
[26] D.I. Robertson. Transyt: a traffic network study tool. 1969.
[27] Y. Shoham, R. Powers, and T. Grenager. If multi-agent learning is the answer, what is the question? Artif. Intell., 171(7), 2007.
[28] S. Sukhbaatar, R. Fergus, et al, Learning multiagent communication with backpropagation, Adv. Neural Inf. Process. Syst. (2016).
[29] P. Sunehag, G. Lever, A. Gruslys, W.M. Czarnecki, V. Zambaldi, M. Jaderberg, M. Lanctot, N. Sonnerat, J.Z. Leibo, K. Tuyls, et al. Value-decomposition networks for cooperative multi-agent learning. arXiv:1706.05296, 2017.
[30] M. Tan, Multi-agent reinforcement learning: Independent vs. cooperative agents. In Proc, Con. Mach. Learn. (1993).
[31] T. Tan, F. Bao, Y. Deng, A. Jin, Q. Dai, and J. Wang. Cooperative deep reinforcement learning for large-scale traffic grid signal control. IEEE Trans. Cybern., 50(6), 2019.
[32] J. Tang, X. Wei, J. Zhao, and Y. Gao. Semi-supervised double duelling broad reinforcement learning in support of traffic service in smart cities. IET Intel. Transport Syst., 14(10), 2020.
[33] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A.N. Gomez, Ł. Kaiser, I. Polosukhin, Attention is all you need, Adv. Neural Inf. Process. Syst. (2017).

[34] C. Wang, Y. Xu, J. Zhang, B. Ran, Integrated traffic control for freeway recurrent bottleneck based on deep reinforcement learning, IEEE Trans. Intell. Transp. Syst. (2022).
[35] J. Wang, C. Jiang, H. Zhang, Y. Ren, K.-C. Chen, and L. Hanzo. Thirty years of machine learning: The road to pareto-optimal wireless networks. IEEE Commun. Surv. Tut., 22(3), 2020.
[36] Z. Wang, H. Zhu, M. He, Y. Zhou, X. Luo, and N. Zhang. Gan and multi-agent drl based decentralized traffic light signal control. IEEE Trans. Veh. Technol., 71(2), 2021.
[37] X. Wei, J. Zhao, L. Zhou, and Y. Qian. Broad reinforcement learning for supporting fast autonomous iot. IEEE Internet Things J., 7(8), 2020.
[38] T. Wu, P. Zhou, K. Liu, Y. Yuan, X. Wang, H. Huang, and D.O. Wu. Multi-agent deep reinforcement learning for urban traffic light control in vehicular networks. IEEE Trans. Veh. Technol., 69(8), 2020.
[39] Z. Xia, J. Du, J. Wang, C. Jiang, Y. Ren, G. Li, and Z. Han. Multi-agent reinforcement learning aided intelligent uav swarm for target tracking. IEEE Trans. Veh. Technol., 71(1), 2021.
[40] F. Xue, Q. Hai, T. Dong, Z. Cui, Y. Gong, A deep reinforcement learning based hybrid algorithm for efficient resource scheduling in edge computing environment, Inform. Sci. (2022).
[41] H. Yang, X. Zhao, Q. Yao, A. Yu, J. Zhang, Y. Ji, Accurate fault location using deep neural evolution network in cloud data center interconnection, IEEE Trans. on Cloud Comput. (2020).
[42] H. Ye, H. Li, and C.P. Chen. Adaptive deep cascade broad learning system and its application in image denoising. IEEE Trans. Cybern., 51(9), 2020.
[43] L. Yuan, J. Wang, F. Zhang, C. Wang, Z. Zhang, Y. Yu, C. Zhang, Multi-agent incentive communication via decentralized teammate modeling, Proc. Conf. Artif. Intell. (2022).
[44] X. Yuan, J. Chen, N. Zhang, X. Fang, and D. Liu. A federated bidirectional connection broad learning scheme for secure data sharing in internet of vehicles. China Commun., 18(7), 2021.
[45] S. Zhancheng, Research on application of deep reinforcement learning in traffic signal control, Proc. Inter. Conf. Front. Sig. Proces. (2021).
[46] C. Zhang, S. Jin, W. Xue, X. Xie, S. Chen, and R. Chen. Independent reinforcement learning for weakly cooperative multiagent traffic control problem. IEEE Trans. Veh. Technol., 70(8), 2021.
[47] H. Zhao, J. Zheng, W. Deng, and Y. Song. Semi-supervised broad learning system based on manifold regularization and broad network. IEEE Trans. Circuits Syst. I, 67(3), 2020.
[48] R. Zhu, G. Li, P. Wang, M. Xu, S. Yu, Drl based deadline-driven advance reservation allocation in eons for cloud-edge computing, IEEE Internet Things J. 9 (20) (2022).
[49] R. Zhu, S. Li, P. Wang, M. Xu, and S. Yu. Energy-efficient deep reinforced traffic grooming in elastic optical networks for cloud-fog computing. IEEE Internet Things J., 8(15), 2021.
[50] X. Zhu, F. Zhang, H. Li, Swarm deep reinforcement learning for robotic manipulation, Proc. Conf. Comput. Sci. (2022).

Ruijie Zhu is currently an associate professor in the School of Computer and Artifical Intelligence, Zhengzhou University. He is also a member of the Center for interdisciplinary Information Science Research. His research interests include multi-agent systems, machine learning.

Lulu Li is currently pursuing Ph.D. degree in the School of Computer and Artifical Intelligence, Zhengzhou University. Her research interests include multiagent reinforcement learning, machine learning, and broad learning systems.

Shuning Wu is currently pursuing Master degree in the School of Computer and Artifical Intelligence, Zhengzhou University. He received his Bachelor degree in Computer Science and Technology in Zhengzhou University. His research interests include deep learning and multi-agent deep reinforcement learning.

Pei Lv is an professor in the School of Computer and Artifical Intelligence, Zhengzhou University, China. His research interests include video analysis and crowd simulation.

Yafei Li is currently an professor in the School of Computer and Artifical Intelligence, Zhengzhou University, China. His research interests span data management and location-based services.

Mingliang Xu is a professor in the School of Computer and Artifical Intelligence, Zhengzhou University, China. His current research interests include computer graphics, multimedia and artificial intelligence.


[^0]:    * Corresponding author.

[^1]:    ${ }^{1}$ https://traffic-signal-control.github.io/\#opendatasets
    ${ }^{2}$ https://www.openstreetmap.org
    ${ }^{3}$ https://github.com/cityflow-project/CityFlow

