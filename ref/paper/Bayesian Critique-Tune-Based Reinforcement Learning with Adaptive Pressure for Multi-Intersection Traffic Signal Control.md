# Bayesian Critique-Tune-Based Reinforcement Learning with Adaptive Pressure for Multi-Intersection Traffic Signal Control 

Wenchang Duan, Graduate Student Member, IEEE, Zhenguo Gao, Jiwan He, Graduate Student Member, IEEE, Jinguo Xian, Member, IEEE


#### Abstract

Adaptive Traffic Signal Control (ATSC) system is a critical component of intelligent transportation, with the capability to significantly alleviate urban traffic congestion. Although reinforcement learning (RL)-based methods have demonstrated promising performance in achieving ATSC, existing methods are still prone to making unreasonable policies. Therefore, this paper proposes a novel Bayesian Critique-Tune-Based Reinforcement Learning with Adaptive Pressure for multi-intersection signal control (BCT-APLight). In BCT-APLight, the Critique-Tune (CT) framework, a two-layer Bayesian structure is designed to refine the excessive trust of RL policies. Specifically, the Bayesian inference-based Critique Layer provides effective evaluations of the credibility of policies; the Bayesian decision-based Tune Layer fine-tunes policies by minimizing the posterior risks when the evaluations are negative. Meanwhile, an attention-based Adaptive Pressure (AP) mechanism is designed to effectively weight the vehicle queues in each lane, thereby enhancing the rationality of traffic movement representation within the network. Equipped with the CT framework and AP mechanism, BCT-APLight effectively enhances the reasonableness of RL policies. Extensive experiments conducted with a simulator across a range of intersection layouts demonstrate that BCT-APLight is superior to other state-of-the-art (SOTA) methods on seven real-world datasets. Specifically, BCT-APLight decreases average queue length by 9.60\% and average waiting time by 15.28\%. Codes are open-sourced.


Index Terms-Traffic signal control, Reinforcement learning, Bayesian Critique-Tune, Adaptive pressure.

## I. Introduction

WITH urban populations continuous growth and cities expanding, traffic congestion has become increasingly severe, placing escalating pressure on the environment and economy [1]-[3]. As a significant component of transportation systems, ATSC system can effectively alleviate traffic congestion [4]-[6]. Reinforcement learning (RL) has been extensively explored as an efficient method in the ATSC system [7]-[10]. However, the increasingly complex traffic demands of modern cities have exceeded the capabilities of existing RL-based methods [11]-[15], frequently leading to unreasonable policies. Therefore, it is crucial to enhance the reasonableness of RL policies.

[^0]By effectively optimizing long-term returns and enabling dynamic interactions with environments, RL has demonstrated promising performance [16]-[18]. Specifically, references [19] [20] employed the independently RL agent at each intersection to improve the scalability issues. References [21] [22] introduced graph networks into RL, which implemented parameter sharing mechanisms to incorporate temporal and spatial influences from neighboring intersections. Da et al. [23] proposed the PromptGAT method to bridge the simulation-to-reality performance gap. However, the above methods overlook the reasonableness of RL policies.

To address the unreasonableness of the RL policies, much literature has focused on how to enhance the reliability of the learning process [24]. Specifically, Wang et al. proposed a cooperative double Deep Q-Network (DQN) method [25] to improve the robustness of the learning process. Hinton et al. proposed a teacher-student framework [26], in which the teacher module guides the student module to avoid major errors in the learning process. And references [27], [28] addressed the limitation of traditional teacher-student advising methods, which only offered advice in situating the same state or after having similar experiences. Furthermore, references [29]-[31] introduced the A2C algorithm, allowing for the evaluation and adjustment of the learning process. References [32], [33] proposed the multi-objective Bayesian optimization to solve the model-free problem in the learning process. However, the aforementioned methods simply focus on the learning process while overlooking the policy-making process, which often leads to excessive trust of RL policies.

In the ATSC system, effective traffic movement representation is also crucial to enhance the reasonableness of RL policies [7] [8]. To efficiently represent the traffic scenario, references [34]-[36] developed methods to quantify complex traffic information based on the max-pressure theory. Wu et al. [37] introduced the concept of efficient pressure to represent traffic movement, achieving notable efficiency in signal control. Zhang et al. [38] further incorporated both waiting and running vehicles to enhance the comprehensiveness of traffic movement representation. However, the existing pressure calculation methods overlook the varying influence of multiple upstream lanes on each downstream lane. This limitation may amplify the impact of low-traffic lanes while reducing responsiveness to high-traffic ones, thereby leading to ineffectiveness of traffic movement representation.

According to the aforementioned analysis, the excessive

![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-02.jpg?height=1270&width=1788&top_left_y=202&top_left_x=146)
Fig. 1: Architecture of BCT-APLight. The urban traffic environment for ATSC (a) offers complex traffic dynamics and an interactive framework for reinforcement learning (RL). Attention-based Adaptive Pressure (b) enables RL agents to effectively capture traffic features. This adaptive pressure, combined with traffic lane details, enhances DQN-based traffic signal control (c). The Bayesian-based Critique-Tune framework (d) evaluates and refines RL policies for improved decision-making.

trust of RL policies and the ineffectiveness of traffic movement representation severely limit the formulation of reasonable policies. To address these problems, this paper proposes a Bayesian Critique-Tune-Based Reinforcement Learning with Adaptive Pressure for multi-intersection signal control (BCT-APLight). The framework of the BCT-APLight is shown in Fig. 1. Firstly, the Critique-Tune (CT) framework employs a two-layer Bayesian structure to refine RL policies. Specifically, the Bayesian inference-based Critique Layer constructs a Bayesian credible interval, which using historical rewards to evaluate current policies. If the evaluation is negative, the Bayesian decision-based Tune Layer calculates the posterior risk of each phase according to the posterior probability of Q-values. By minimizing this risk, the Tune Layer fine-tunes the policies. In addition, an attention-based Adaptive Pressure (AP) is designed for measuring the vehicle queues from each upstream to each downstream. By dynamically updating the weight, the AP mechanism achieves effective traffic movement representation for ATSC. With the above designs, the BCT-APLight can effectively enhancing the reasonableness of RL policies.

The contributions of this paper can be summarized as follows.

- This paper proposes a Bayesian Critique-Tune-based Reinforcement Learning with Adaptive Pressure for traffic signal control. Equipped with a Critique-Tune framework, BCT-APLight achieves to refine the excessive trust of RL policies.
- An attention-based Adaptive Pressure is proposed to effectively capture the traffic features. Thereby effectively enhancing the rationality of traffic movement representation in real time.
- This paper conducts extensive experiments on real-world traffic datasets and compare BCT-APLight with existing methods. The experimental results demonstrate that BCT-APLight decreases average queue length by 9.60\% and average waiting time by 15.28\% on average compared with Advanced-CoLight.

The rest of this paper is organized as follows. Section II describes the ATSC in urban intersections and models ATSC problem based on Markov Decision Process (MDP). Section

![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-03.jpg?height=831&width=756&top_left_y=232&top_left_x=189)
Fig. 2: The traditional efficient pressure and the attentionbased adaptive pressure are provided in (a). The eight traffic signals are illustrated in (b).

III presents Bayesian Critique-Tune framework for RL. Section IV presents the RL with attention-based Adaptive Pressure and its training process. Section V gives the performance of the proposed method. Section VI draws conclusions.

## II. Traffic Signal Control with Reinforcement Learning in Urban Intersections

This section describes the concepts and methodology relevant to this paper. Firstly, key definitions related to ATSC are provided in Subsection II-A. Following that, Subsection II-B introduces the mathematical framework of reinforcement learning for ATSC. Based on these concepts and methodology, this paper researches adaptive traffic signal control across multi-intersections to minimize average travel time.

## A. ATSC Definition in Multi-Intersections

Definition 1 (Traffic Intersection and Road): The traffic network can be modeled as a directed graph, where nodes correspond to $n$ number of intersections $I$ and edges represent roads. At each intersection $I_{i}$, the road network consists of four directions $\{E, W, S, N\}$ : east $(E)$, west $(W)$, south $(S)$, and north $(N)$.

Definition 2 (Traffic Lanes): Traffic road networks typically comprise three distinct types of lanes: left-turn lef, straightthrough str, and right-turn rig. The traffic lanes in an intersection $I_{i}$ can be described as the upstream lanes $\left\{X_{y}^{i}\right\}$ and downstream lanes $\left\{X_{y^{\prime}}^{\prime i}\right\}$, in which $X, X^{\prime} \in\{E, W, S, N\}$ and $y, y^{\prime} \in\{$ lef, str, rig $\}$. Specifically, the vehicles enter the intersection $I_{i}$ are denoted as the upstream lanes $\left\{X_{y}^{i}\right\}$, and the vehicles leave the intersection $I_{i}$ are denoted as the downstream lanes $\left\{X_{y^{\prime}}^{\prime i}\right\}$.

Definition 3 (Traffic Movement): Traffic movement is defined as the flow of traffic crossing an intersection from one upstream lane to one downstream lane. A traffic movement, such as from lane $X_{y}^{i}$ to lane $X_{y^{\prime}}^{\prime i}$, is denoted as $\left(X_{y}^{i}, X_{y^{\prime}}^{\prime i}\right)$. At an intersection where each road comprises three lanes, one downstream lane has three upstream lanes to generate traffic movements, thereby a total of nine traffic movements for one road that includes three downstream lanes.

Definition 4 (Traffic Queue Length): The traffic queue length $x\left(X_{y}^{i}\right)$ represents the number of vehicles waiting in lane $X_{y}^{i}$.

Definition 5 (Traffic running vehicle number): The traffic running vehicle number $r\left(X_{y}^{i}\right)$ represents the number of vehicles running in lane $X_{y}^{i}$.

Definition 6 (Traffic Signal Phase): Each traffic signal phase represents a set of allowed traffic movements. The sum of phases in intersection $I_{i}$ is denoted as $J_{i}$, and notation $j$ is used to denote one of the phases. Fig. 2(b) demonstrates the mostly used eight phases.

Definition 7 (Efficient pressure): The efficient pressure (EP) is the difference between the average queue length on upstream lanes and the average queue length on downstream lanes.

$$
p_{e}\left(X_{y}^{i}, X_{y^{\prime}}^{\prime i}\right)=\frac{1}{L} \sum_{i=k}^{L} x\left(l_{k}\right)-\frac{1}{M} \sum_{j=1}^{M} x\left(m_{j}\right),
$$

where $l_{k} \in\left\{X_{y}^{i}\right\}, m_{j} \in\left\{X_{y^{\prime}}^{\prime i}\right\}, L$ and $M$ represent the number of lanes of $\left\{X_{y}^{i}\right\}$ and $\left\{X_{y^{\prime}}^{\prime i}\right\}$. The schema is shown in the left part of Fig. 2(a).

Definition 8 (Adaptive pressure): The attention-based adaptive pressure (AP) is the difference between the queue length at each upstream lane and the weighted queue length on downstream lanes.

$$
p_{e}\left(X_{y}^{i}, X_{y^{\prime}}^{i}\right)=x\left(l_{k}\right)-\sum_{j=1}^{M} \omega_{j}^{k} x\left(m_{j}\right),
$$

where $l_{k} \in\left\{X_{y}^{i}\right\}, m_{j} \in\left\{X_{y^{\prime}}^{\prime i}\right\}, M$ represents the number of lanes of $\left\{X_{y^{\prime}}^{\prime i}\right\}$, and $\omega_{j}^{k}$ represents the weight of vehicle flow of upstream lane $l_{k}$ on downstream lane $m_{j}$. The schema is shown in the right part of Fig. 2(a).

## B. Markov property in RL-based ATSC

Due to the shared Markov property, ATSC can be effectively characterized as a Markov process, where state transitions depend only on the current state and are independent of historical states. This property enables ATSC to be effectively formulated as a Markov Decision Process (MDP). In ATSC, RL provides a powerful framework for solving ATSC problems by optimizing control policies to maximize the expected cumulative reward, leveraging the structure of ATSC scenarios. Therefore, at time $t$ in intersection $I_{i}$, RL is composed of six fundamental elements: the state space $\mathcal{S}=\left\{s_{t}^{1}, \cdots, s_{t}^{n}\right\}$, observation space $O=\left\{o_{t}^{1}, \cdots, o_{t}^{n}\right\}$, action space $A=\left\{a_{t}^{1}, \cdots, a_{t}^{n}\right\}$, transition probability function $P\left(s_{t}^{i^{\prime}} \mid s_{t}^{i}, a_{t}^{i}\right)$, reward function $R\left(s_{t}^{i}, a_{t}^{i}\right)=\left\{r_{t}^{1}, \cdots, r_{t}^{n}\right\}$, and discount factor $\gamma$.

The goal of the MDP formulation in ATSC is to make global optima policies $\pi=\left\{\pi_{t}^{1}, \ldots, \pi_{t}^{n}\right\}$ for each intersection $I_{i}$.

![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-04.jpg?height=1169&width=1800&top_left_y=215&top_left_x=172)
Fig. 3: Framework of Bayesian Critique-Tune for RL.

These policies aim to maximize the own expected cumulative reward of taking a specific action $a_{t}^{i}$ in a given state $s_{t}^{i}$ over all future time steps, i.e., the state value function:

$$
V\left(s_{t}^{i}\right)=\mathbb{E}_{\pi_{t}^{i}}\left[\sum_{k=0}^{\infty} \gamma^{k} r_{t+k+1}^{i} \mid s_{t}^{i}\right],
$$

where $\pi_{t}^{i}: o_{t}^{i} \times a_{t}^{i} \rightarrow[0,1]$ maps the observation of intersection $I_{i}$ to the probability distribution of its action. The Q-value (action-value) of each intersection is defined as

$$
Q\left(s_{t}^{i}, a_{t}^{i}\right)=\mathbb{E}_{\pi_{t}^{i}}\left[\sum_{k=0}^{\infty} \gamma^{k} r_{t+k+1}^{i} \mid s_{t}^{i}, a_{t}^{i}\right] .
$$

Q-learning is an effective RL algorithm that aims to find the optimal action-selection policy by iteratively updating Qvalues based on the Bellman equation [39]. The update rule is expressed as

$$
Q\left(s_{t}^{i}, a_{t}^{i}\right) \leftarrow Q\left(s_{t}^{i}, a_{t}^{i}\right)+\alpha \eta_{t}^{i},
$$

where $\alpha$ is the learning rate and

$$
\eta_{t}^{i}=\left[r_{t}^{i}+\gamma \max _{a_{t+1}^{i}} Q\left(s_{t+1}^{i}, a_{t+1}^{i}\right)-Q\left(s_{t}^{i}, a_{t}^{i}\right)\right] .
$$

For each intersection $I_{i}$, the RL agent calculates the expected Q-values for eight phases. This process derives optimal policies to enhance traffic efficiency.

## III. Bayesian Critique-Tune Framework for RL

To achieve the refinement of excessive trust in RL policies, this paper designs a two-layer Bayesian structure to refine RL policies. Subsection III-A describes the overall description of structure and a prediction network. Subsection III-B provides an in-depth discussion of the Critique Layer and Subsection III-C presents the Tune Layer in detail.
A. Prediction Network and Bayesian Critique-Tune Structure

1) Prediction Network: In the Bayesian Critique-Tune Framework framework, an auxiliary prediction network is implemented to predict the Predictive Reward $\hat{r}_{t+h}^{i}$ corresponding to the next action.

Specifically, the original environment states, including the vehicle queue length at each upstream and downstream lane, the number of running vehicles in each upstream and downstream lane, and the current phase of the intersection, are inputted to the prediction network. In addition, the current Q-value $Q_{\text {cur }}^{i(j)}$, shared from the DQN, is also provided as an input.

This paper employs a multilayer perceptron (MLP) to construct the prediction network. Equipped with three fully connected layers, the prediction network enables simple yet efficient supervised learning. Thereby capable of generating the suitable Predictive Reward.
2) Bayesian Critique-Tune structure: The Bayesian Critique-Tune structure includes two layers. The Bayesian inference-based Critique Layer constructs a credible interval $C I_{\text {Bayes }}$ by utilizing historical rewards $R_{\text {his }}^{i}=\left\{r_{1}^{i}, r_{2}^{i}, \cdots, r_{T}^{i}\right\}$ and Bayesian prior experience. This interval evaluates whether the Predictive Reward $\hat{r}_{t+h}^{i}$ falls within an acceptable range based on prior knowledge. Subsequently, the Bayesian decision-based Tune Layer is activated if the evaluation yields a negative outcome, which meaning that $\hat{r}_{t+h}^{i} \notin C I_{\text {Bayes }}$. For each phase, the Tune Layer computes the posterior risk $\mathcal{R}_{\text {post }}$ by integrating the posterior distribution $p\left(Q \mid Q_{\text {his }}^{i(j)}, Q_{\text {cur }}^{i(j)}\right)$ of the history Q-values $Q_{\text {his }}^{i(j)}=\left\{Q_{1}^{i(j)}, Q_{2}^{i(j)}, \cdots, Q_{T}^{i(j)}\right\}$ and current Q-value $Q_{\text {cur }}^{i(j)}$, in which $j=1,2, \cdots, 8$ denoted as each phase. Via selecting the phase with the minimal posterior risk $\min \mathcal{R}_{\text {post }}$, the Tune Layer ensures the updated policy $\pi_{u p d}^{i}$ aligned with the global optima. Thereby avoid the problem of excessive trust of RL policies.

## B. Critique Layer

The Bayesian inference-based Critique Layer is responsible for evaluating the reasonableness of RL policies. Its judging process is divided into three main sections.

1) SARIMA Modeling of History Rewards: The history rewards $R_{\text {his }}^{i}$ of RL are subjected to rigorous time series analysis. Thus, it can be mathematically represented using a time series model. Initially, the Augmented Dickey-Fuller (ADF) test is employed to judge the stationarity of the history rewards data. If the data exhibits non-stationarity, an appropriate differencing process is applied. Typically, the expression for a $d$-th order differencing is given by:

$$
w_{t}^{i(d)}=(1-B)^{d} r_{t}^{i},
$$

where $r_{t}^{i}$ and $w_{t}^{i(d)}$ represent the original and differenced history rewards data, $B$ is the lag operator that defined as $B r_{t}^{i}=r_{t-1}^{i}$, and $d$ denotes the differencing order.

Due to the long-term dependence properties within a single episode, RL-based ATSC can be modeled using an Autoregressive Integrated Moving Average (ARIMA) model. Each episode's data can then be represented by the ARIMA equation:

$$
\left(1-\sum_{k=1}^{p} \phi_{k} B^{k}\right)(1-B)^{d} r_{t}^{i}=\left(1+\sum_{j=1}^{q} \theta_{j} B^{j}\right) \epsilon_{t},
$$

where $\phi_{i}$ represents the autoregressive coefficients, $\theta_{j}$ represents the moving average coefficients, $\epsilon_{t}$ represents the random error term at time $t$ and typically assumed to be white noise (i.e. $\epsilon_{t} \sim \mathcal{N}\left(0, \sigma^{2}\right)$ ). Moreover, $p$ denotes the order of the autoregressive (AR) part, and $q$ denotes the order of the moving average (MA) part.

Subsequently, the optimal orders $\{p, d, q\}$ of the ARIMA model need to be determined, tailored to the complexities inherent in RL-based ATSC. The determination process uses the Bayesian Information Criterion (BIC) to evaluate and select the model order, balancing complexity and predictive accuracy. The BIC formulation is given as follows:

$$
\mathrm{BIC}=-2 \ln (L)+k \ln (n),
$$

where $L$ is the likelihood function value of the model, and $k$ represents the number of parameters in the ARIMA model.

In order to enhance the rationality of the credible interval, this paper introduces the Seasonal Autoregressive Integrated Moving Average (SARIMA) model to fit the multi-episodes data, with each episode regarded as the same ARIMA model (the detailed theoretical explanation is presented in Appendix A). In detail, the SARIMA model combines non-seasonal and seasonal components, which are the non-seasonal part ARIMA $(p, d, q)$ and the seasonal part SARIMA $(P, D, Q, s)$. The non-seasonal part of ARIMA (p, d, q) is defined as above. The definitions of the seasonal part of SARIMA( $P, D, Q, s$ ) are as follows: $P$ denotes the order of the seasonal autoregressive part, $Q$ denotes the order of the seasonal moving average part, $D$ denotes the seasonal differencing order, and $s$ denotes the seasonal period. The optimal orders $\{P, D, Q\}$ also determined by Eq. (9).

Building on the above methods, the SARIMA equation for historical rewards in the traffic signal control context can be modeled:

$$
\Phi_{P}\left(B^{s}\right) \phi_{p}(B) \nabla^{d} \nabla_{s}^{D} r_{t}^{i}=\Theta_{Q}\left(B^{s}\right) \theta_{q}(B) \epsilon_{t},
$$

where $\phi_{p}(B)=1-\phi_{1} B-\phi_{2} B^{2}-\cdots-\phi_{p} B^{p}, \Phi_{P}\left(B^{s}\right)=$ $1-\Phi_{1} B^{s}-\Phi_{2} B^{2 s}-\cdots-\Phi_{P} B^{P s}, \nabla^{d} r_{t}^{i}=(1-B)^{d} r_{t}^{i}$, $\nabla_{s}^{D} r_{t}^{i}=\left(1-B^{s}\right)^{D} r_{t}^{i}, \theta_{q}(B)=1+\theta_{1} B+\theta_{2} B^{2}+\cdots+\theta_{q} B^{q}$, $\Theta_{Q}\left(B^{s}\right)=1+\Theta_{1} B^{s}+\Theta_{2} B^{2 s}+\cdots+\Theta_{Q} B^{Q s}$.

Establishing this SARIMA model enables an accurate quantity of RL policies by capturing temporal patterns of the data. Achieving the effectiveness of the follow-up evaluation process of the Predictive Reward.
2) Bayesian Prior Distribution of SARIMA Parameters: By integrating the prior experience of traffic data properties, the SARIMA model achieves effective evaluation for the RL policies in the next step. Firstly, the determination of the prior distribution of unknown parameters $\boldsymbol{\xi}=$ $\left(c, \phi_{1}, \ldots, \phi_{p}, \theta_{1}, \ldots, \theta_{q}, \sigma^{2}\right)$ is a pivotal step for this section. Specifically, due to the non-negativity of history rewards $R_{h i s}^{i}$, the Truncated Normal distribution $T N\left(\mu_{c}, \sigma_{c}^{2}, a, b\right)$ is suitable for the intercept term $c$. Where $\mu_{c}$ is the mean of the untruncated normal distribution, $\sigma_{c}^{2}$ is the variance of the untruncated normal distribution, $a$ and $b$ are the lower and upper bounds of the truncation interval, respectively. And due to the complexity of the traffic environment, incorporating a sparsityinducing prior is essential when modeling history rewards $R_{\text {his }}^{i}$. Therefore, the Laplace distribution Laplace ( $\mu_{\phi_{i}}, b_{\phi_{i}}$ ) and Laplace distribution $\operatorname{Laplace}\left(\mu_{\theta_{j}}, b_{\theta_{j}}\right)$ are selected for autoregressive coefficients $\phi_{i}$ and moving average coefficients $\theta_{j}$, respectively. Where $\mu_{\phi_{i}}$ and $\mu_{\theta_{j}}$ are the means, $b_{\phi_{i}}$ and $b_{\theta_{j}}$ are the scale parameters, with a smaller $b$ indicating a stronger tendency toward coefficient sparsity. Furthermore, the random error term $\epsilon_{t}$ in RL has large uncertainties, thereby the Inverse Gamma distribution $\operatorname{IGa}\left(a_{\sigma^{2}}, b_{\sigma^{2}}\right)$ is applied to estimate the variance $\sigma^{2}$ of the random error term $\epsilon_{t}$. Where $a_{\sigma^{2}}$ is the shape parameter and $b_{\sigma^{2}}$ is the scale parameter. The heavy-tailed nature of this distribution effectively captures the potential for larger variance values. Above all, the prior
distribution can be expressed as follows:

$$
\begin{gathered}
p(c)=\frac{1}{\sigma_{c}} \cdot \frac{\phi\left(\frac{c-\mu_{c}}{\sigma_{c}}\right)}{\Phi\left(\frac{b-\mu_{c}}{\sigma_{c}}\right)-\Phi\left(\frac{a-\mu_{c}}{\sigma_{c}}\right)}, \\
p\left(\phi_{i}\right)=\frac{1}{2 b_{\phi_{i}}} \exp \left(-\frac{\left|\phi_{i}-\mu_{\phi_{i}}\right|}{b_{\phi_{i}}}\right), \\
p\left(\theta_{j}\right)=\frac{1}{2 b_{\theta_{j}}} \exp \left(-\frac{\left|\theta_{j}-\mu_{\theta_{j}}\right|}{b_{\theta_{j}}}\right), \\
p\left(\sigma^{2}\right)=\frac{b_{\sigma^{2}}^{a_{\sigma^{2}}}}{\Gamma\left(a_{\sigma^{2}}\right)}\left(\sigma^{2}\right)^{-a_{\sigma^{2}}-1} \exp \left(-\frac{b_{\sigma^{2}}}{\sigma^{2}}\right),
\end{gathered}
$$

where $\boldsymbol{\xi}=\left(c, \phi_{1}, \ldots, \phi_{p}, \theta_{1}, \ldots, \theta_{q}, \sigma^{2}\right)$ are all the parameters to be estimated, and $\Phi(x)=\frac{1}{\sqrt{2 \pi}} e^{-\frac{x^{2}}{2}}$

After obtaining the prior distribution of each parameter, the sample set $\left\{\boldsymbol{\xi}^{(1)}, \boldsymbol{\xi}^{(2)}, \ldots, \boldsymbol{\xi}^{(N t)}\right\}$ can be generated by random sample. And the values set $\left\{\hat{r}_{t+h}^{(i)}\right\}$ using each sample $\left\{\boldsymbol{\xi}^{(i)}\right.$ at future time $t+h$ can be calculated by Eq. (10).

The above process achieves effective estimation of the SARIMA parameters. Despite the high levels of uncertainty and instability present in history rewards data $R_{\text {his }}^{i}$, this process enables the acquisition of reliable sampled RL reward values $\operatorname{set}\left\{\hat{r}_{t+h}^{(i)}\right\}$.In complex traffic environments, the history rewards always fail to serve as robust statistical metrics. Thereby the reasonableness of the RL policies is struggled to evaluate by traditional methods. Conversely, by leveraging the prior experience, the influence of these limitations can be effectively addressed. The above process establishes a foundation for conducting a reasonable and comprehensive evaluation of RL policies in subsequent analyses. Thereby enhancing the reliability and effectiveness of RL policies for ATSC.
3) Bayesian Credible Interval for RL Reward: The Bayesian credible interval for RL reward values $\hat{r}_{t+h}^{(i)}$ is constructed to evaluate the reasonableness of the RL policies. Based on the RL reward values $\operatorname{set}\left\{\hat{r}_{t+h}^{(1)}, \hat{r}_{t+h}^{(2)}, \ldots, \hat{r}_{t+h}^{(N t)}\right\}$, the Bayesian credible interval is calculated by the percentiles of this sample set. Specifically, this paper constructs a 95\% Bayesian credible interval; take the 2.5 th and $97.5 t h$ percentiles of the posterior sample values set:

$$
C I_{\text {Bayes } 95 \%}=\left(\left\{\hat{r}_{t+h}^{(i)}\right\}_{2.5 \%},\left\{\hat{r}_{t+h}^{(i)}\right\}_{97.5 \%}\right),
$$

This interval represents the range within which the future value $r_{t+h}^{(i)}$ falls with a 95\% probability, given the observed data and the prior information.

Building on the above interval, the Predictive Reward $\hat{r}_{t+h}^{i}$ is generated by the prediction network can be evaluated through the Bayesian credible interval. If the Predictive Reward falls within the range of the Bayesian credible interval, the RL policies will be employed. Conversely, the policies need to be fine-tuned.

## C. Tune Layer

The Bayesian decision-based Tune Layer is responsible for fine-tuning RL policies by posterior risk when the evaluation is negative. This layer ensures the RL policies adapt to realtime traffic conditions, enhancing the reasonableness of the policy-making process. The tuning process is divided into two main sections.

1) The Incorporating of $Q$-values Information: This part main involves determining the prior distribution of history Q-values $Q_{\text {his }}^{i(j)}$ and constructing the Q-values $\left\{Q_{\text {cur }}^{i(j)}, Q_{\text {his }}^{i(j)}\right\}$ likelihood function. Firstly, given the high entropy inherent in traffic environments, Q-values often exhibit multiple peaks and may present a noninformative prior. For this complexity, this paper employs the Kernel Density Estimation (KDE), a nonparametric Bayesian method, to estimate the probability density function of history Q-values. This estimated density is then utilized to construct the prior distribution:

$$
\hat{f}(Q)=\frac{1}{T h} \sum_{t=1}^{T} K\left(\frac{Q-Q_{t}^{i(j)}}{b w}\right),
$$

where $b w$ is the bandwidth parameter, $K(u)$ is the Gauss kernel, in which $K(u)=\frac{1}{\sqrt{2 \pi}} \exp \left(-\frac{u^{2}}{2}\right)$

Concurrently, the likelihood function of Q-values can be constructed, which includes two parts. Specifically, based on the Gauss kernel, the likelihood function of the history Q-values $Q_{\text {his }}^{i(j)}$ is defined as the follows:

$$
\begin{aligned}
L\left(Q_{t}^{i(j)} \mid Q\right) & =K\left(\frac{Q-Q_{t}^{i(j)}}{b w}\right) \\
& =\frac{1}{\sqrt{2 \pi b w^{2}}} \exp \left(-\frac{\left(Q-Q_{t}^{i(j)}\right)^{2}}{2 b w^{2}}\right)
\end{aligned}
$$

Additionally, since the current Q-value $Q_{\text {cur }}^{i(j)}$ carries greater significance in RL-based policy-making process, a confidencebased weighting mechanism is designed. This paper uses the normal distribution with an error term to describe the likelihood of the current Q-value, denoted as the "weighted likelihood function":

$$
L\left(Q_{c u r}^{i(j)} \mid Q\right)=\frac{1}{\sqrt{2 \pi \sigma_{c u r}^{2}}} \exp \left(-\frac{\left(Q-Q_{c u r}^{i(j)}\right)^{2}}{2 \sigma_{c u r}^{2}}\right),
$$

where $\sigma_{\text {cur }}^{2}$ is a tuning parameter representing the uncertainty of the current Q-value. A smaller $\sigma_{\text {cur }}^{2}$ value means higher confidence in the current Q-value. This adjustment allows the Tune Layer to prioritize the most recent state information, which is crucial for capturing the dynamic nature of traffic flow.
By combining the weighted likelihood of the current Q-value $L\left(Q_{\text {cur }}^{i(j)} \mid Q\right)$ with the history Q-value prior distribution $\hat{f}(Q)$, the overall likelihood function is expressed as follows:

$$
L(Q)=L\left(Q_{c u r}^{i(j)} \mid Q\right) \times \prod_{t=1}^{T} L\left(Q_{t}^{i(j)} \mid Q\right),
$$

This integrated likelihood function enhances the adaptability and responsiveness of the RL agent to real-time traffic conditions. Ensuring comprehensive and effective subsequent Bayesian-based phase tuning.

![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-07.jpg?height=516&width=1740&top_left_y=217&top_left_x=189)
Fig. 4: Architecture of attention-based adaptive pressure extraction for each intersection direction.

2) Bayesian Posterior Risk of Each Phase: As in the Critique Layer, the Bayesian posterior distribution is initially updated according to Bayes' theorem:

$$
p\left(Q \mid Q_{c u r}^{i(j)},\left\{Q_{t}^{i(j)}\right\}\right) \propto L(Q) \times \hat{f}(Q) .
$$

Subsequently, based on the Bayesian decision theory, a loss function $L\left(Q_{c u r}^{i(j)} Q\right)$ is introduced to measure the posterior risk(this paper adopts the square loss function $L\left(Q_{c u r}^{i(j)}, Q\right)=$ $\left(Q_{c u r}^{i(j)}-Q\right)^{2}$. The expected posterior risk for each phase in the intersection $I_{i}$ is expressed as follows:

$$
\mathcal{R}_{\text {post }}=\int_{\Theta} L\left(Q_{\text {cur }}^{i(j)}, Q\right) p\left(Q \mid Q_{\text {cur }}^{i(j)},\left\{Q_{t}^{i(j)}\right\}\right) d Q .
$$

Building on the Bayesian criteria, the posterior risk for each phase is computed, and the phase that minimizes the expected posterior risk $\mathcal{R}_{\text {post }}$ is selected as the optimal action:

$$
\min \mathcal{R}_{\text {post }}=\inf _{j} \int_{\Theta} L\left(Q_{\text {cur }}^{i(j)}, Q\right) p\left(Q \mid Q_{\text {cur }}^{i(j)},\left\{Q_{t}^{i(j)}\right\}\right) d Q .
$$

Under the square loss function $L\left(Q_{c u r}^{i(j)} Q\right)=\left(Q_{c u r}^{i(j)}-Q\right)^{2}$, it can be theoretically proven that the above process minimizes the posterior risk (the detailed proof is presented in Appendix B). Thereby leading to the most effective policy refinement for RL. This methodology ensures the selected phase achieves the lowest total policy-making risk, enhancing the reasonableness of the RL policies for ATSC.

## IV. RL With Attention-Based Adaptive Pressure for ATSC

This section presents the attention-based adaptive pressure RL for ATSC. In Subsection IV-A, an Attention-Based Adaptive Pressure (AP) is introduced. Subsection IV-B details the AP-based DQN for ATSC, which serves as the policymaking backbone of the total framework. Finally, Subsection IV-C outlines the policy-making and training process for the proposed BCT-APLight.

## A. Attention-Based Adaptive Pressure Extraction

In the complex urban environment, effective and efficient traffic movement representation of each lane is crucial for optimizing signal control. To achieve effectively capture the real-time traffic features, this paper proposes an AttentionBased Adaptive Pressure.

In an intersection $I_{i}$, the AP mechanism identifies the source upstream lane associated with each vehicle and links it to the corresponding downstream lane. The downstream lanes and upstream lanes are represented as four-layer matrices of dimensions 3 × 3, where the matrices are denoted as $K$ and $Q$, respectively. Each of the three columns in these matrices represents: the number of waiting vehicles $k_{\text {wai }}$ and $q_{\text {wai }}$, the number of running vehicles $k_{\text {run }}$ and $q_{\text {run }}$, and the total number of vehicles $k_{\text {tot }}$ and $q_{\text {tot }}$. The three rows correspond to the left-turn lane lef, straight-through lane str, and right-turn lane rig. Besides, the four layers of the matrix represent the directions: east $E$, west $W$, south $S$, and north $N$.

The AP mechanism further utilizes a multi-head attention mechanism to process and extract detailed information from both downstream and upstream lanes. This processed data are subsequently used as inputs for the query matrix $Q$ and key matrix $K$. The multi-head attention mechanism is formalized as follows:

$$
W_{u}^{i}=\psi_{\text {linear }}\left(\operatorname{Concat}\left(W_{1}^{i}, W_{2}^{i}, \ldots, W_{\text {head }}^{i}\right)\right) .
$$

where,

$$
W_{l}^{i}=\operatorname{Softmax}\left(\frac{q_{l}^{i}\left(K_{l}^{i}\right)^{T}}{\sqrt{d_{k}^{i}}}\right) .
$$

In this formulation, head represents the number of attention heads, and $d_{k}$ is the dimensionality of the key $K$. This multihead attention mechanism allows the AP system to construct a four-layer upstream attention weight matrix with dimensions 3 × 3. This matrix represents the weight of vehicle number influence of each upstream lane on three downstream lanes. A higher attention weight signifies a stronger impact. Based on these attention weights and Eq. (2), the AP mechanism can be obtained. Unlike traditional methods that treat the queue lengths of all downstream lanes as coming equally from each upstream lane. AP achieves adaptability and effective capture
of the traffic features, avoiding the lackness of traditional methods. Wherein these weaknesses may amplify the impact of low-traffic lanes while weakening responsiveness to hightraffic ones.

## B. AP-based DQN for ATSC

In the ATSC, this paper adapts the RL method using Deep Q-Networks (DQN), tailored to optimize the traffic signal phase policy-making process at intersections. The AP-based DQN algorithm employs artificial neural networks (ANNs) to approximate the optimal action-value function $Q\left(s_{t}^{i}, a_{t}^{i}\right)$ for each phase selection at each time step $t$. The architecture of AP-based DQN for ATSC is shown in Fig. 4. This dualnetwork framework comprises both an online network and a target network, with parameters $\zeta$ and $\zeta^{*}$ respectively. These two networks maintain the same structure but are updated at different rates to stabilize the learning process.

For AP-based DQN signal control in an intersection $I_{i}$, the state $s_{t}^{i}$ is indicated as the current traffic conditions, which include the AP, the intersection phase, the number of running vehicles of upstream lanes, and the spatial correlation of each intersection. These state information forms the basis upon which the DQN estimates $Q^{\pi_{t}^{i}}\left(s_{t}^{i} \mid \zeta\right)$, enabling the system to select the optimal traffic signal phase $j \in J_{i}$ for minimizing congestion and delay at the intersection. Besides, the action space $A$ consists of predefined signal phases, and the objective is to maximize the cumulative reward by optimizing the traffic flow. The reward $r_{t}^{i}$ is designed to reflect traffic efficiency, integrating both a phase-switching penalty and a traffic throughput incentive. A negative reward is imposed for unnecessary phase switching. In contrast, a positive reward is provided for improvements in transportation efficiency.

By interacting with experience replay pool $\omega$, DQN improves learning efficiency by storing all replay experience $\left\{\left\{\left(s_{t}^{i}, a_{t}^{i}, r_{t}^{i}, s_{t+1}^{i}\right), \cdots,\left(s_{s t}^{i}, a_{s t}^{i}, r_{s t}^{i}, s_{s t+1}^{i}\right)\right\}\right\}_{i=1}^{n}$ of one epoch $s t$, and computing the following gradient by differentiating the loss function with respect to the weights:

$$
\nabla_{\zeta} L(\zeta)=\alpha \eta_{t} \nabla_{\zeta} Q\left(s_{t}^{*}, a_{t}^{*} ; \zeta\right),
$$

where $\alpha$ denotes the learning rate, $s_{t}^{*}, a_{t}^{*}$ belongs to the target network, and the temporal-difference (TD) error $\eta_{t}=$ $\left\{\eta_{t}^{i^{*}}, \cdots, \eta_{t}^{n^{*}}\right\}$ is calculated as:

$$
\eta_{t}^{i^{*}}=r_{t}^{i^{*}}+\gamma \max _{a_{t+1}^{i^{*}}} Q\left(s_{t+1}^{i^{*}}, a_{t+1}^{i^{*}} ; \zeta^{*}\right)-Q\left(s_{t}^{i^{*}}, a_{t}^{i^{*}} ; \zeta\right),
$$

The online network parameters $\zeta$ are updated by stochastic gradient descent and Eq. (25). And the target network parameters $\zeta^{*}$ are updated via soft updates:

$$
\zeta^{*} \leftarrow \tau \zeta+(1-\tau) \zeta^{*} .
$$

In this algorithm, the AP-based DQN framework effectively adapts to ATSC. Equipped with the AP mechanism, the system achieves a more refined and context-aware signal control. This adaptive algorithm minimizes average travel time at urban intersections, making the RL policies efficiently responsive to fluctuating traffic conditions.

```
Algorithm 1: BCT-APLight Policy-Making and Train-
ing Algorithm for Multi-Intersections
Input: DQN-based agents for multi-intersections
        \(\left\{I_{i}\right\}_{i=1}^{n}\) ATSC;
Output: Optimized signal phase policies for all
        intersections \(\left\{\pi_{\text {upd }}^{i}\right\}_{i=1}^{n}\);
Initialize experience replay pool \(\omega\);
    Initialize online network \(\zeta\), target network \(\zeta^{*} \leftarrow \zeta\), and
    auxiliary prediction network;
for episode = 1 to max_epoch do
    for \(t=1\) to \(T\) do
        Initialize traffic states \(s_{0}^{i}\) for intersection \(I_{i}\);
        if episode > 10 then
            Obtain \(R_{\text {his }}^{i}\) and \(Q_{\text {his }}^{i(j)}\) from \(\epsilon^{i}\);
            for \(I_{i}\) in \(\left\{I_{i}\right\}_{i=1}^{n}\) do
                Obtain \(a_{t}^{i}\) by \(Q_{c u r}^{i(j)}\); Obtain \(\hat{r}_{t+h}^{i}\);
                Critique Layer: Construct \(C I_{\text {Bayes }}\);
                Evaluate if \(\hat{r}_{t+h}^{i} \in C I_{\text {Bayes }}\);
                if \(\hat{r}_{t+h}^{i} \notin C I_{\text {Bayes }}\) then
                    Tune Layer: Update \(\pi_{u p d}^{i}\) by
                        obtaining the phase with \(\min \mathcal{R}_{\text {post }}\);
                end
            end
        end
        Observe \(s_{t+1}^{i}\) and \(r_{t}^{i}\);
        Store \(\left(s_{t}^{i}, a_{t}^{i}, r_{t}^{i}, s_{t+1}^{i}\right)\) in \(\omega\);
        Update \(\zeta\) via \(\nabla_{\zeta} L(\zeta)\);
    end
    if Done then
        break;
    end
end
return Optimal \(\left\{\pi_{\text {upd }}^{i}\right\}_{i=1}^{n}\) of intersections;
```


## C. BCT-APLight Policy-Making and Training Process

The policy-making and training process of the BCT-APLight for multi-intersections is illustrated in Algorithm 1 Firstly, a DQN-based agent for ATSC is employed for multiple intersections $\left\{I_{i}\right\}_{i=1}^{n}$. With the initialization of the experience replay pool $\omega$, the online network $\zeta$, target network $\zeta^{*} \leftarrow \zeta$, and auxiliary prediction network are initialized for all intersections $\left\{I_{i}\right\}_{i=1}^{n}$. For each intersection, the algorithm follows an episodic method to facilitate learning, updating the networks iteratively.

During each episode, the algorithm initializes the traffic states $s_{0}^{i}$, retrieves history rewards $R_{h i s}^{i}$ and history Q-values $Q^{i(j)} h i s$ from the experience replay pool $\omega$. Subsequently, for each time step $t$ within each episode, the current Q -values $Q^{i(j)}$ cur are obtained using the $\epsilon$-greedy policy to select the most suitable action $a_{t}^{i}$. Concurrently, the Predictive Reward $\hat{r}_{t+h}^{i}$ is predicted using the auxiliary prediction network, providing a forecast for next performance.

Within each time step, the Critique Layer is employed to evaluate the credibility of the predicted reward. The history rewards $R_{h i s}^{i}$ are used to construct a Bayesian credible interval
$C I_{\text {Bayes }}$. If the predicted reward $\hat{r}_{t+h}^{i}$ falls outside this credible interval, the algorithm activates the Tune Layer. This layer updates the policy by calculating posterior risk $\mathcal{R}$ post using the current Q-values Qcur $^{i(j)}$ and the history Q-values $Q_{\text {his }}^{i(j)}$, selecting the signal phase with the lowest risk.

The agent then observes the next state $s_{t+1}^{i}$ and corresponding reward $r_{t}^{i}$, which is subsequently used to update the online network via gradient descent. Besides, the agent stores the transition tuple ( $s_{t}^{i}, a_{t}^{i}, r_{t}^{i}, s_{t+1}^{i}$ ) in each replay buffer, ensuring the necessary experience is recorded for future use. After processing all time steps, the target network $\zeta^{*}$ is updated based on the online network, ensuring stability in the learning process.

At the end of the process, the global optimal signal phase RL policies $\left\{\pi_{\text {upd }}^{i}\right\}_{i=1}^{n}$ for all intersections are returned, culminating the training phase.

## V. Experiments and Results

To empirically evaluate the BCT-APLight, extensive experiments are conducted. Subsection V-A describes the overall experiment settings. Subsection V-B provides the analysis of experiment results in detail. The ablation study is shown in the V-C.

## A. Experiment Setup

1) Environment Settings: This paper conducts experiments on the CityFlow traffic simulator [40], which is open-sourced and simulates the kind of data that is collected at real-world intersections for ATSC. In the environment, each road has three lanes, which the number 0 corresponds to the left-turn lane, number 1 corresponds to the straight-through lane, and number 2 corresponds to the right-turn lane. Following most existing methods, the minimum action duration is set at 30 seconds, and a three-second yellow signal and a two-second all-red time follow each green signal to prepare the transition. Besides, this paper employs an epsilon decay strategy modeled as a power function, with a minimum epsilon value set at 0.2 during the training phase. Following the completion of training, epsilon decay is disabled (epsilon decay set to 0 ) for model evaluation in the testing phase.

![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-09.jpg?height=309&width=855&top_left_y=2099&top_left_x=178)
Fig. 5: The road network systems of the datasets from Jinan, Hangzhou, and New York, with uniform dimensions. The blue dots mark the traffic signal lights controlled by RL-agent.

2) Datasets: The experiments are conducted on seven real-world traffic flow datasets, including three datasets in Jinan(3 × 4), two datasets in Hangzhou(4 × 4), and two datasets in New York(28 × 7). There are four directions (E,W,S,N) at each intersection. Each direction has an incoming road and an outgoing road, and each road has three lanes: left-turn lane, straight-through lane, right-turn lane. The visualization of three areas is shown in Fig. 5.
3) Baselines: For evaluating the effectiveness of BCT-APLight, this paper compares it with three transportation methods, six RL-based methods, and one LLM-based method. Transportation methods:
- Random: A baseline method switches signal phases at random with a fixed duration.
- FixedTime [41]: Generally used in the majority of traffic situations, a method provides a pre-defined set cycle duration with phase time.
- MaxPressure [42]: The SOTA ATSC method in the traditional transportation filed, maximizing traffic throughput by giving preference to the signal phase with the most traffic pressure.

RL-based methods:

- MPLight [43]: A RL-based method that utilizes pressure as both observation and reward, and extends FRAP method as its foundational model.
- AttendLight [44]: Introducing attention mechanism to state space and action space of RL.
- PressLight [45]: Optimizing the pressure of the intersection by utilizing the MaxPressure concept with DRL.
- CoLight [46]: Employing the graph attention network among intersections, to capture the neighborhood information and enhance the coordination ability of the RL agent.
- Efficient-CoLight [47]: Building upon the CoLight model. Introducing the concept of efficient pressure, which is noticing the equal length of entering lanes.
- Advanced-CoLight [38]: Building upon the CoLight model. Considering both the running and waiting vehicles to incorporate advanced traffic states features.

LLM-based method:

- LightGPT [48]: Introducing the Large Language Models into ATSC, leveraging the reasoning and decision-making process akin to human intuition for effective traffic control.
4) Metrics: Following previous studies [38], this paper leverages average travel time (ATT), average waiting time (AWT), and average queue length (AQL) of vehicles to evaluate the performance of each method.
- Average traveling time (ATT): The average traveling time measures the average duration of all the vehicles traveling from their starting points to their final destinations.
- Average queue length (AQL): The average queue length is defined as the average number of queuing vehicles waiting in the road network system.
- Average waiting time (AWT): The average waiting time measures the average queuing time of vehicles in line at each intersection in the road system

TABLE I: OVERALL PERFORMANCES OF BCT-APLIGHT AND PREVIOUS TRADITIONAL METHODS ON JINAN AND HANGZHOU DATASETS. THE BEST RESULTS ARE HIGHLIGHTED THROUGH BOLDFACE.
| Method | Jinan |  |  |  |  |  |  |  |  | Hangzhou |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Dataset-1 |  |  | Dataset-2 |  |  | Dataset-3 |  |  | Dataset-1 |  |  | Dataset-2 |  |  |
|  | ATT | AQL | AWT | ATT | AQL | AWT | ATT | AQL | AWT | ATT | AQL | AWT | ATT | AQL | AWT |
| Random | 604.32 | 693.25 | 101.46 | 565.03 | 434.52 | 103.42 | 622.04 | 292.18 | 95.16 | 632.41 | 325.86 | 75.19 | 601.35 | 689.71 | 94.55 |
| FixedTime | 464.35 | 471.23 | 78.05 | 412.03 | 275.33 | 65.04 | 432.23 | 385.31 | 68.03 | 513.04 | 187.92 | 63.64 | 420.65 | 396.73 | 68.97 |
| MaxPressure | 298.03 | 191.61 | 48.86 | 280.21 | 114.09 | 41.39 | 279.22 | 149.24 | 43.77 | 319.82 | 67.52 | 61.82 | 328.59 | 173.97 | 68.82 |
| MPLight | 303.19 | 210.45 | 95.23 | 301.02 | 137.04 | 87.67 | 289.65 | 167.92 | 86.58 | 353.28 | 87.21 | 85.23 | 362.67 | 241.60 | 103.51 |
| AttendLight | 292.35 | 184.33 | 63.21 | 282.84 | 116.92 | 54.28 | 271.03 | 142.87 | 54.68 | 320.54 | 65.29 | 60.92 | 355.23 | 230.47 | 70.61 |
| PressLight | 294.96 | 189.58 | 46.20 | 284.52 | 117.69 | 42.09 | 277.89 | 146.72 | 42.09 | 349.08 | 84.61 | 49.53 | 361.98 | 233.76 | 79.90 |
| CoLight | 280.26 | 167.41 | 57.05 | 271.52 | 105.89 | 53.85 | 264.17 | 130.08 | 48.99 | 315.24 | 67.73 | 60.87 | 332.02 | 189.16 | 86.43 |
| Efficient-CoLight | 276.48 | 176.27 | 47.41 | 269.93 | 102.94 | 39.51 | 264.27 | 130.43 | 42.37 | 308.49 | 55.33 | 32.15 | 337.03 | 185.85 | 67.63 |
| Advanced-CoLight | 274.27 | 157.36 | 48.40 | 266.82 | 100.29 | 43.51 | 262.38 | 128.32 | 43.04 | 300.90 | 48.46 | 39.27 | 326.61 | 168.53 | 73.55 |
| LightGPT | 287.60 | 176.17 | 53.21 | 282.24 | 114.93 | 48.78 | 271.34 | 139.27 | 49.02 | 326.40 | 71.55 | 56.92 | 343.42 | 200.43 | 74.99 |
| BCT-APLight | 267.83 | 147.88 | 43.34 | 260.83 | 93.19 | 37.28 | 253.95 | 117.74 | 38.90 | 292.84 | 42.77 | 30.65 | 312.52 | 143.48 | 59.74 |


## B. Comparison experiments

This paper evaluates the proposed methods using five realworld traffic flow datasets from Jinan and Hangzhou. Table I presents a comparative analysis of BCT-APLight and existing methods.

Among all existing methods, transportation methods generally underperform compared to RL-based methods. In transportation methods, MaxPressure exhibits relatively strong performance. BCT-APLight average decreases 7.83\% in ATT, 21.74\% in AQL, and 20.69\% in AWT, respectively. In traditional RL-based methods, Advanced-CoLight achieves the best results; BCT-APLight averages decrease 3.01\% in ATT, 9.60\% in AQL, and 15.28\% in AWT, respectively.

Although LightGPT is built upon the Large Language Model (LLM) framework, its performance remains suboptimal for traffic signal control. Specifically, BCT-APLight achieves an average decrease of 8.08\% in ATT, 27.94\% in AQL, and 25.81\% in AWT compared to LightGPT, demonstrating its superior efficiency. Moreover, LightGPT fails to outperform traditional and RL-based methods such as MaxPressure, CoLight, Efficient-CoLight, and Advanced-CoLight. And due to its significant computational requirements and high training costs, LightGPT is not currently a practical or efficient option for real-world traffic signal control implementations. In comparison, RL-based methods demonstrates high performance and achieve effectiveness in handling traffic signal control tasks. In particular, BCT-APLight consistently achieves state-of-the-art (SOTA) across all baselines. This underscores its exceptional effectiveness and efficiency in addressing the challenges of traffic signal control.

## C. Convergence and Stability Analysis

To comprehensively assess the Convergence and Stability of BCT-APLight, this paper evaluates the train process of BCT-APLight alongside four high-performing traditional RL methods: Advanced-CoLight, Efficient-CoLight, CoLight, and PressLight.

As shown in Fig. 6, five twin line charts show the reward trends for each dataset in Jinan and Hangzhou. The upper section illustrates the overall performance of each method over 2000 episodes, capturing the broader training progress. All methods demonstrate the ability to converge effectively during training. The lower section focuses on a smaller reward range and highlights subtle differences across 1000 episodes after convergence. This combined view provides a clear comparison of both the general trends and the finer distinctions between methods. Among all methods, BCT-APLight consistently achieves the most superior performance across training, which highlights its robustness and effectiveness compared to other methods.

Fig. 7 provides two three-group box plots to visualize the average data distribution of ATT, AQL, and AWT in the Jinan and Hangzhou datasets. In detail, the box plot is constructed based on the five-number summary of the data, which includes the minimum, first quartile (Q1), median, third quartile (Q3), and maximum values. The interquartile range (IQR) is calculated as $I Q R=Q 3-Q 1$ to determine the lower and upper limits $Q 1-1.5 \times I Q R$ and $Q 3+1.5 \times I Q R$ to identify potential outliers. Data points beyond these bounds are considered outliers, while the whiskers extend to the nearest data points within the range. Among the evaluated methods, BCT-APLight demonstrated superior performance consistently across all metrics. This superiority is indicated by its smaller median values and a narrower range in the distribution. In particular, all existing methods exhibit some outliers, whereas BCT-APLight only presents seldom outliers, and the deviation is much smaller. This phenomenon indicates the ability of BCT-APLight to make effective and reasonable policies across all intersections.

## D. Large-Scale Intersections Experiments

This paper conducts the large-scale intersections experiments of traditional methods and BCT-APLight, evaluating their performance on a significantly larger road network, New York. Fig. 8 provides two two-group bar charts to visualize the data distribution of ATT and AWT in the New York datasets. The results indicate that BCT-APLight achieves the shortest travel and waiting times, Advanced-CoLight demonstrates the

![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-11.jpg?height=728&width=1547&top_left_y=238&top_left_x=286)
Fig. 6: The twin line chart of the rewards. The upper section illustrates the overall trends of each method over 2000 episodes, while the lower section demonstrates the subtle differences across 1000 episodes after convergence.

![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-11.jpg?height=795&width=866&top_left_y=1147&top_left_x=174)
Fig. 7: The comparative results obtained using only the CT framework.

best performance among all traditional RL-based methods. Specifically, BCT-APLight achieves a decrease of 5.73\% in ATT, 9.17\% in AWT on the New York dataset-1, and 7.09\% in ATT, 10.34\% in AWT on the New York dataset-2. Underscoring the exceptional applicability of BCT-APLight to substantially large road networks.

From the charts, it is evident that as the road network complexity increases from New York dataset-1 to dataset-2, all methods experience an increase in both ATT and AWT. However, the relative performance gap between BCT-APLight and other methods remains significant. For example, in New York dataset-1, the ATT of BCT-APLight (755.06s) is 45.90s lower than Advanced-CoLight and 214.13 s lower than PressLight. Similarly, for dataset-2, BCT-APLight outperforms AdvancedCoLight by 50.46s and PressLight by an even larger margin of 215.52s. A similar trend is observed for AWT, with BCT-APLight achieving substantial improvements in both datasets, indicating its robustness and scalability for managing traffic in large-scale networks effectively.

![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-11.jpg?height=655&width=836&top_left_y=1525&top_left_x=1072)
Fig. 8: The comparative results obtained using only the CT framework.

## E. Ablation Study

This paper evaluates the performance of each component in BCT-APLight, namely the CT framework and the AP mechanism. Firstly, the effectiveness of the AP mechanism is examined by comparing the original DQN algorithm with

TABLE II: RESULTS OF ABLATION STUDY
| Method | Jinan |  |  |  |  |  |  |  |  | Hangzhou |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | Dataset-1 |  |  | Dataset-2 |  |  | Dataset-3 |  |  | Dataset-1 |  |  | Dataset-2 |  |  |
|  | ATT | AQL | AWT | ATT | AQL | AWT | ATT | AQL | AWT | ATT | AQL | AWT | ATT | AQL | AWT |
| DQN | 368.43 | 270.35 | 100.06 | 345.71 | 205.93 | 106.42 | 327.11 | 249.68 | 96.06 | 427.65 | 143.26 | 93.99 | 440.62 | 307.35 | 143.61 |
| AP-Based DQN | 268.45 | 151.00 | 47.54 | 263.75 | 96.87 | 40.16 | 255.61 | 119.90 | 41.21 | 295.83 | 44.30 | 36.29 | 317.62 | 148.49 | 60.52 |
| Advanced-CoLight | 274.27 | 157.36 | 48.40 | 266.82 | 100.29 | 43.51 | 262.38 | 128.32 | 43.04 | 300.90 | 48.46 | 39.27 | 326.61 | 168.53 | 73.55 |
| CT-Based Advanced-CoLight | 270.53 | 152.67 | 45.65 | 264.16 | 97.58 | 40.04 | 257.09 | 121.10 | 42.05 | 297.00 | 45.34 | 33.26 | 317.06 | 157.13 | 69.41 |
| BCT-APLight | 267.83 | 147.88 | 43.34 | 260.83 | 93.19 | 37.28 | 253.95 | 117.74 | 38.90 | 292.84 | 42.77 | 30.65 | 312.52 | 143.48 | 59.74 |


the AP-based DQN. As shown in Fig. II the AP-based DQN significantly outperforms the original DQN algorithm. Specifically, the AP mechanism leads to substantial reductions of 26.62\% in ATT, 52.36\% in AQL, and 58.21\% in AWT. These results highlight the ability of the AP mechanism to optimize the traffic movement representation, thereby substantially improving traffic signal control efficiency.

Additionally, this paper explores the effectiveness of the CT framework by incorporating it into the convergence model of Advanced-CoLight, the best-performing traditional RLbased method, for further training. The results show that integrating the CT framework yields improvements of 1.74\% in ATT, 4.83\% in AQL, and 7.01\% in AWT over Advanced-CoLight. While the relative improvement is smaller compared to the AP-based DQN experiment, this is expected because Advanced-CoLight already achieves near-optimal performance among traditional methods. Nevertheless, the fact that the CT framework can still deliver measurable gains on such a strong baseline underscores its robustness and effectiveness in refining RL-based methods. These results highlight the versatility and value of the CT framework, even when applied to well-optimized models.

Moreover, even when only the AP mechanism is applied without the CT framework, the performance of surpasses all traditional methods, including Advanced-CoLight. This finding underscores the independent effectiveness of the AP mechanism. However, the removal of either the AP mechanism or the CT framework results in a marked degradation of the performance of model, reaffirming the critical role of both components. In conclusion, this ablation study underscores the importance of the CT framework and AP mechanism in advancing the capabilities of RL-based methods for ATSC.

## VI. Conclusion

The Adaptive Traffic Signal Control (ATSC) system plays a vital role in intelligent transportation, offering the potential to effectively mitigate urban traffic congestion. While reinforcement learning (RL)-based methods have shown great promise in enhancing ATSC, current methods struggle with generating rational and effective policies. In this paper, a novel RL-based method (called BCT-APLight) is proposed for optimizing multi-intersection TSC. The BCT-APLight integrates two components: the Critique-Tune (CT) framework and the Attention-Based Adaptive Pressure (AP). Among it, the Critique Layer evaluate the credibility of policies, while the Tune Layer minimizes posterior risks to fine-tune policies when the evaluation is negative. This hierarchical mechanism ensures a robust policy refinement process, enabling more effective decision-making under varying traffic conditions. Meanwhile, the AP mechanism introduces an attention-based adaptive pressure to effectively weight the vehicle queues in each lane, thereby providing a precise and dynamic representation of traffic movement. Experiments conducted across seven real-world datasets with diverse intersection layouts validate the superiority of BCT-APLight over existing state-of-the-art methods. The results demonstrate that BCT-APLight achieves improved traffic flow efficiency, enhancing the reasonableness of RL policies in real-world traffic scenarios.

In the future, the predictive accuracy of the prediction network can be further enhanced by incorporating more advanced modeling techniques or integrating additional real-time traffic data. Furthermore, the transferability of BCT-APLight across diverse traffic scenarios and network layouts is a promising avenue for exploration, ensuring its adaptability and scalability to address future challenges in transportation efficiency and smart city development.

## Appendix A <br> Theoretical Explanation of The Identical ARIMA Models in SARIMA

According to Eq. 8 and Eq. 7, applying the zero-mean transformation to the differenced series $w_{t}^{i(d)}$ :

$$
y_{n, i(d)}=w_{t}^{n, i(d)}-\bar{w}_{t}^{i(d)},
$$

where $\bar{w}_{t}^{i(d)}$ is the mean of the $n-t h$ episode differenced series.

Given that the mean does not affect stationarity:

$$
\begin{aligned}
E\left[y_{t}^{n, i(d)}\right] & =E\left[w_{t}^{n, i(d)}-\bar{w}_{t}^{i(d)}\right] \\
& =E\left[w_{t}^{n, i(d)}-\bar{w}_{t}^{i(d)}\right]-\bar{w}_{t}^{i(d)} \\
& =0,
\end{aligned}
$$

the variance and autocorrelation structure thus remain unchanged:

$$
\begin{aligned}
\operatorname{Var}\left(y_{t}^{n, i(d)}\right. & =\operatorname{Var}\left(w_{t}^{n, i(d)}\right) \\
\operatorname{Cov}\left(y_{t}^{n, i(d)}, y_{t}^{n+s, i(d)}\right) & =\operatorname{Cov}\left(w_{t}^{n, i(d)}, w_{t}^{n+s, i(d)}\right),
\end{aligned}
$$

Therefore, $y_{t}^{n, i(d)}$ remains stationary.
Assume that the original differenced series $w_{t}^{i(d)}$ follows the ARIMA model with parameters $\phi_{k}$ and $\theta_{j}$. Substituting $y_{t}^{n, i(d)}=w_{t}^{n, i(d)}-\bar{w}_{t}^{i(d)}$ into the ARIMA model:

$$
y_{t}^{n, i(d)}+\bar{w}_{t}^{i(d)}=\sum_{k=1}^{p} \phi_{k}\left(y_{t}^{n-k, i(d)}+\bar{w}_{t}^{i(d)}\right)+\epsilon_{n, i}+\sum_{j=1}^{q} \theta_{j} \epsilon_{n-j, i} .
$$

Expanding above equation:

$$
\begin{aligned}
y_{t}^{n, i(d)} & =\sum_{k=1}^{p} \phi_{k} y_{t}^{n-k, i(d)}+\epsilon_{n, i}+\sum_{j=1}^{q} \theta_{j} \epsilon_{n-j, i} \\
& +\sum_{k=1}^{p} \phi_{k} \bar{w}_{t}^{i(d)}-\bar{w}_{t}^{i(d)} .
\end{aligned}
$$

The term $\sum_{k=1}^{p} \phi_{k} \bar{w}_{t}^{i(d)}-\bar{w}_{t}^{i(d)}$ simplifies to 0 because the ARIMA coefficients $\phi_{k}$ satisfy the normalization property $\sum_{k=1}^{p} \phi_{k}=1$. Therefore, the equation reduces to:

$$
y_{t}^{n, i(d)}=\sum_{k=1}^{p} \phi_{k} y_{t}^{n-k, i(d)}+\epsilon_{n, i}+\sum_{j=1}^{q} \theta_{j} \epsilon_{n-j, i} .
$$

Overall, the aforementioned process shows that the zeromean-transformed series $y_{t}^{n, i(d)}$ follows the identical ARIMA model with the same parameters $\phi_{k}$ and $\theta_{j}$.

## Appendix B <br> Proof of the Bayesian posterior risk process

In the Bayesian statistical decision problem, the definition of risk function is expressed as follows:

$$
R(\delta, \theta)=E[L(\delta, \theta)]=\int_{\mathcal{X}} L(\delta, \theta) f(x, \theta) d x
$$

where $\delta$ is the decision rule, and the average loss $R(\delta, \theta)$ is defined as the risk function of $\delta$.

According to Wald's statistical decision theory, the only criterion for evaluating the decision rules $\delta$ is the associated risk function. If there exists a decision rule $\delta^{*}$ such that for all $\theta \in \Theta$ satisfy $R\left(\delta^{*}, \theta\right) \leq R(\delta, \theta)$, the $\delta^{*}$ is called an admissible decision rule or a uniformly better decision rule. In practice, such a decision rule is often absent. As a result, the criteria are always relaxed; the common method is to impose optimality conditions based on the Bayes criterion.

Given a risk function $R(\delta, \theta)$ and a prior distribution $H(\theta)$ on $\theta$, with the prior denoted by $\pi(\theta)$, the Bayes risk is defined as:

$$
\begin{aligned}
R_{H}(\delta) & =E^{\theta}[R(\delta, \theta)]=\int_{\Theta} R(\delta, \theta) d H(\theta) \\
& =\int_{\Theta}\left(\int_{\mathcal{X}} L(\delta, \theta) f(x, \theta) d x\right) d H(\theta)
\end{aligned}
$$

The decision rule that minimizes the Bayes risk is termed the Bayes solution, denoted as $R_{H}\left(\delta^{*}\right)$.

After that, suppose $\theta$ is fixed, and the random variable $X$ follows the distribution $f(x \mid \theta)$. When new data is observed, the posterior distribution of $\theta$ is updated to $H(\theta \mid x)$, using the prior $H(\theta)$ and likelihood $f(x \mid \theta)$. The risk function is now evaluated with respect to the posterior distribution:

$$
R(\delta \mid x)=E^{\theta \mid x}[L(\delta, \theta)]=\int_{\Theta} L(\delta, \theta) d H(\theta \mid x)
$$

This is called the posterior risk of the decision rule $\delta$. If there exists a decision rule $\delta^{*}$ such that:

$$
R\left(\delta^{*} \mid x\right)=\min _{\delta} R(\delta \mid x),
$$

then $\delta^{*}$ is called the Bayes solution that minimizes the posterior risk.

From the Eq. (36), the following expression holds:

$$
\begin{aligned}
R_{H}(\delta) & =E^{\theta}[R(\delta, \theta)]=\int_{\Theta} R(\delta, \theta) d H(\theta) \\
& =\int_{\Theta}\left[\int_{\mathcal{X}} L(\delta, \theta) F(x \mid \theta)\right] d H(\theta) \\
& =\int_{\mathcal{X}}\left[\int_{\Theta} L(\delta, \theta) d(\theta \mid x) d x\right] d F_{m}(x) \\
& =\int_{\mathcal{X}} R(\delta \mid x) d F_{m}(x)=E^{X}[R(\delta \mid x)]
\end{aligned}
$$

where $F_{m}(x)$ is the marginal distribution of $X$, and $f_{m}(x)$ is its density. $E^{\theta}$ represents the expectation taken with respect to the prior distribution of $\theta$. Therefore, the Bayes risk can be written as $E^{X}[R(\delta \mid x)]$ indicating that the Bayes risk is simply the expectation of the posterior risk with respect to the marginal distribution of $X$.

It can be shown that the decision rule $\delta^{*}$ that minimizes the posterior risk $R\left(\delta^{*} \mid x\right)$ is the Bayes solution under the prior distribution $H(\theta)$. Besides, this Bayes solution $R_{H}\left(\delta^{*}\right)$ also minimizes the Bayes risk $R_{H}\left(\delta^{*}\right)$, as shown by the following:

$$
\begin{aligned}
R(\delta \mid x) & =\int_{\Theta} L(\delta, \theta) H(d \theta \mid x) \\
& \geq \int_{\Theta} L\left(\delta_{H}, \theta\right) H(d \theta \mid x)=R\left(\delta_{H} \mid x\right)
\end{aligned}
$$

By taking the expectation of both sides with respect to the marginal distribution $F_{m}(x)$, the following inequality is obtained:

$$
\begin{aligned}
R_{H}(\delta) & =\int_{\mathcal{X}} R(\delta \mid x) d F_{m}(x) \\
& \geq \int_{\mathcal{X}} R\left(\delta_{H} \mid x\right) d F_{m}(x)=R_{H}\left(\delta_{H}\right)
\end{aligned}
$$

Thus, $\delta_{H}$ minimizes the Bayes risk and is the Bayes solution, which achieves the minimal risk of the policy-making process of RL in ATSC.

## References

[1] E. A. Etukudoh, A. Adefemi, V. I. Ilojianya, A. A. Umoh, K. I. Ibekwe, and Z. Q. S. Nwokediegwu, "A review of sustainable transportation solutions: Innovations, challenges, and future directions," World Journal of Advanced Research and Reviews, vol. 21, no. 1, pp. 1440-1452, 2024.
[2] M. Zhang, Z. Li, H. Si, L. Cheng, X. Zhou, and B. Wang, "Urban travel time and residential location choice: The impacts of traffic congestion," Sustainable Cities and Society, vol. 99, p. 104975, 2023.
[3] M. Harleman, L. Harris, M. D. Willis, B. Ritz, P. Hystad, and E. L. Hill, "Changes in traffic congestion and air pollution due to major roadway infrastructure improvements in texas," Science of The Total Environment, vol. 898, p. 165463, 2023.
[4] A. Wided, B. Assia, and B. Fatima, "Traffic management system and traffic light control in smart city to reduce traffic congestion," International Journal of Automation and Smart Technology, vol. 13, no. 1, pp. 2464-2464, 2023.
[5] V. Tong, S. Souihi, H. A. Tran, and A. Mellouk, "Troubleshooting solution for traffic congestion control," Journal of Network and Computer Applications, p. 103923, 2024.
[6] W. Yue, C. Li, Y. Chen, P. Duan, and G. Mao, "What is the root cause of congestion in urban traffic networks: Road infrastructure or signal control?" IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 7, pp. 8662-8679, 2022.

[7] A. Haydari and Y. Yılmaz, "Deep reinforcement learning for intelligent transportation systems: A survey," IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 1, pp. 11-32, 2022.
[8] M. Noaeen, A. Naik, L. Goodman, J. Crebo, T. Abrar, Z. S. H. Abad, A. L. Bazzan, and B. Far, "Reinforcement learning in urban network traffic signal control: A systematic literature review," Expert Systems with Applications, vol. 199, p. 116830, 2022.
[9] Y. Han, M. Wang, and L. Leclercq, "Leveraging reinforcement learning for dynamic traffic control: A survey and challenges for field implementation," Communications in Transportation Research, vol. 3, p. 100104, 2023.
[10] J. Gajcin and I. Dusparic, "Redefining counterfactual explanations for reinforcement learning: Overview, challenges and opportunities," ACM Comput. Surv., vol. 56, no. 9, apr 2024. [Online]. Available: https://doi.org/10.1145/3648472
[11] S. Munikoti, D. Agarwal, L. Das, M. Halappanavar, and B. Natarajan, "Challenges and opportunities in deep reinforcement learning with graph neural networks: A comprehensive review of algorithms and applications," IEEE Transactions on Neural Networks and Learning Systems, pp. 1-21, 2023.
[12] Y. Lei, D. Ye, S. Shen, Y. Sui, T. Zhu, and W. Zhou, "New challenges in reinforcement learning: a survey of security and privacy," Artificial Intelligence Review, vol. 56, no. 7, pp. 7195-7236, 2023.
[13] R. Zhu, L. Li, S. Wu, P. Lv, Y. Li, and M. Xu, "Multi-agent broad reinforcement learning for intelligent traffic light control," Information Sciences, vol. 619, pp. 509-525, 2023.
[14] M. Nie, D. Chen, and D. Wang, "Reinforcement learning on graphs: A survey," IEEE Transactions on Emerging Topics in Computational Intelligence, vol. 7, no. 4, pp. 1065-1082, 2023.
[15] Y. Lei, D. Ye, S. Shen, Y. Sui, T. Zhu, and W. Zhou, "New challenges in reinforcement learning: a survey of security and privacy," Artificial Intelligence Review, vol. 56, no. 7, pp. 7195-7236, 2023.
[16] M. Kejriwal, E. Kildebeck, R. Steininger, and A. Shrivastava, "Challenges, evaluation and opportunities for open-world learning," Nature Machine Intelligence, pp. 1-9, 2024.
[17] Y. Song, Y. Wu, Y. Guo, R. Yan, P. N. Suganthan, Y. Zhang, W. Pedrycz, S. Das, R. Mallipeddi, O. S. Ajani et al., "Reinforcement learningassisted evolutionary algorithm: A survey and research opportunities," Swarm and Evolutionary Computation, vol. 86, p. 101517, 2024.
[18] A. K. Shakya, G. Pillai, and S. Chakrabarty, "Reinforcement learning algorithms: A brief survey," Expert Systems with Applications, vol. 231, p. 120495, 2023.
[19] S. Lin, J. Hu, W. Ma, C. Zheng, and R. Li, "Integrated real-time signal control and routing optimization: A two-stage rolling horizon framework with decentralized solution," Transportation Research Part C: Emerging Technologies, vol. 165, p. 104734, 2024.
[20] B. Zhou, Q. Zhou, S. Hu, D. Ma, S. Jin, and D.-H. Lee, "Cooperative traffic signal control using a distributed agent-based deep reinforcement learning with incentive communication," IEEE Transactions on Intelligent Transportation Systems, 2024.
[21] L. Zhang, Q. Wu, J. Shen, L. Lü, B. Du, and J. Wu, "Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control," in International Conference on Machine Learning. PMLR, 2022, pp. 26645-26 654.
[22] T. Wang, Z. Zhu, J. Zhang, J. Tian, and W. Zhang, "A large-scale traffic signal control algorithm based on multi-layer graph deep reinforcement learning," Transportation Research Part C: Emerging Technologies, vol. 162, p. 104582, 2024.
[23] L. Da, M. Gao, H. Mei, and H. Wei, "Prompt to transfer: Sim-to-real transfer for traffic signal control with prompt learning," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 38, no. 1, 2024, pp. 82-90.
[24] H. Zhao, C. Dong, J. Cao, and Q. Chen, "A survey on deep reinforcement learning approaches for traffic signal control," Engineering Applications of Artificial Intelligence, vol. 133, p. 108100, 2024.
[25] X. Wang, L. Ke, Z. Qiao, and X. Chai, "Large-scale traffic signal control using a novel multiagent reinforcement learning," IEEE Transactions on Cybernetics, vol. 51, no. 1, pp. 174-187, 2021.
[26] G. Hinton, "Distilling the knowledge in a neural network," arXiv preprint arXiv:1503.02531, 2015.
[27] D. Ye, T. Zhu, Z. Cheng, W. Zhou, and P. S. Yu, "Differential advising in multiagent reinforcement learning," IEEE Transactions on Cybernetics, vol. 52, no. 6, pp. 5508-5521, 2022.
[28] C. Zhu, D. Ye, T. Zhu, and W. Zhou, "Location-based real-time updated advising method for traffic signal control," IEEE Internet of Things Journal, vol. 11, no. 8, pp. 14551-14562, 2024.
[29] F. Mao, Z. Li, Y. Lin, and L. Li, "Mastering arterial traffic signal control with multi-agent attention-based soft actor-critic model," IEEE Transactions on Intelligent Transportation Systems, vol. 24, no. 3, pp. 3129-3144, 2023.
[30] B. Liu, W. Han, E. Wang, S. Xiong, L. Wu, Q. Wang, J. Wang, and C. Qiao, "Multi-agent attention double actor-critic framework for intelligent traffic light control in urban scenarios with hybrid traffic," IEEE Transactions on Mobile Computing, vol. 23, no. 1, pp. 660-672, 2024.
[31] X. B. Song, B. Zhou, and D. Ma, "Cooperative traffic signal control through a counterfactual multi-agent deep actor critic approach," Transportation Research Part C: Emerging Technologies, vol. 160, p. 104528, 2024.
[32] M. Turchetta, A. Krause, and S. Trimpe, "Robust model-free reinforcement learning with multi-objective bayesian optimization," in 2020 IEEE International Conference on Robotics and Automation (ICRA), 2020, pp. 10702-10708.
[33] N. Zhang, X. Yang, H. Guo, H. Dong, and W. Ma, "Approximate inference of traffic flow state at signalized intersections using a bayesian learning framework," IEEE Transactions on Intelligent Transportation Systems, vol. 24, no. 5, pp. 4765-4776, 2023.
[34] H. Wei, C. Chen, G. Zheng, K. Wu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, p. 1290-1298, 2019.
[35] T. Xu, S. Barman, and M. W. Levin, "Smoothing-mp: A novel maxpressure signal control considering signal coordination to smooth traffic in urban networks," Transportation Research Part C: Emerging Technologies, vol. 166, p. 104760, 2024.
[36] D. Tsitsokas, A. Kouvelas, and N. Geroliminis, "Two-layer adaptive signal control framework for large-scale dynamically-congested networks: Combining efficient max pressure with perimeter control," Transportation Research Part C: Emerging Technologies, vol. 152, p. 104128, 2023.
[37] Y. Liu, G. Luo, Q. Yuan, J. Li, L. Jin, B. Chen, and R. Pan, "Gplight: Grouped multi-agent reinforcement learning for large-scale traffic signal control." in Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence (IJCAI-23), 2023, pp. 199-207.
[38] L. Zhang, Q. Wu, J. Shen, L. Lü, B. Du, and J. Wu, "Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control," in International Conference on Machine Learning. PMLR, 2022, pp. 26645-26 654.
[39] C. J. Watkins and P. Dayan, "Q-learning," Machine learning, vol. 8, pp. 279-292, 1992.
[40] H. Zhang, S. Feng, C. Liu, Y. Ding, Y. Zhu, Z. Zhou, W. Zhang, Y. Yu, H. Jin, and Z. Li, "Cityflow: A multi-agent reinforcement learning environment for large scale city traffic scenario," in The world wide web conference, 2019, pp. 3620-3624.
[41] P. Koonce et al., "Traffic signal timing manual," United States. Federal Highway Administration, Tech. Rep., 2008.
[42] P. Varaiya, "Max pressure control of a network of signalized intersections," Transportation Research Part C: Emerging Technologies, vol. 36, pp. 177-195, 2013.
[43] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proceedings of the AAAI conference on artificial intelligence, vol. 34, no. 04, 2020, pp. 3414-3421.
[44] A. Oroojlooy, M. Nazari, D. Hajinezhad, and J. Silva, "Attendlight: Universal attention-based reinforcement learning model for traffic signal control," Advances in Neural Information Processing Systems, vol. 33, pp. 4079-4090, 2020.
[45] H. Wei, C. Chen, G. Zheng, K. Wu, V. Gayah, K. Xu, and Z. Li, "Presslight: Learning max pressure control to coordinate traffic signals in arterial network," in Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery \& data mining, 2019, pp. 1290-1298.
[46] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. Li, "Colight: Learning network-level cooperation for traffic signal control," in Proceedings of the 28th ACM international conference on information and knowledge management, 2019, pp. 1913-1922.
[47] Q. Wu, L. Zhang, J. Shen, L. Lü, B. Du, and J. Wu, "Efficient pressure: Improving efficiency for signalized intersections," arXiv preprint arXiv:2112.02336, 2021.
[48] S. Lai, Z. Xu, W. Zhang, H. Liu, and H. Xiong, "Large language models as traffic signal control agents: Capacity and opportunity," arXiv preprint arXiv:2312.16044, 2023.

Wenchang Duan (Graduate Student Member, IEEE)
![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-15.jpg?height=288&width=232&top_left_y=234&top_left_x=178)
received the B.S. degree in statistics from the Xiangtan University, Xiangtan, China, where he is currently pursuing the M.S. degree in Applied Statistics with Shanghai Jiao Tong University, Shanghai, China. His research interests include deep reinforcement learning, intelligent transportation systems, autonomous driving systems, and mathematical statistics.
![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-15.jpg?height=318&width=230&top_left_y=829&top_left_x=180)

Zhenguo Gao is an assistant professor in the School of Mathematical Sciences, Shanghai Jiao Tong University in China. He received his PhD degree in statistics from Virginia Tech US in 2018. His research area includes mathematical statistics, deep reinforcement learning, data mining and machine learning, intelligent transportation systems and highdimensional data analysis.
![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-15.jpg?height=318&width=230&top_left_y=1461&top_left_x=180)

Jiwan He Jiwan He received the B.S. degree in Information and Computational Science from Xi'an Jiaotong University, Xi'an, China. He is currently pursuing the M.S. degree in Applied Statistics with Shanghai Jiao Tong University, Shanghai, China. His research interests include deep learning, Bayesian statistics, and intelligent transportation systems.

Jinguo Xian is an associate professor in the School
![](https://cdn.mathpix.com/cropped/151b21dc-93e4-4488-bf50-c51673c2e5ff-15.jpg?height=271&width=254&top_left_y=2116&top_left_x=168)
of Mathematical Sciences, Shanghai Jiao Tong University in China. He received his PhD degree in Mathematics from Shanghai Jiao Tong University. His research area includes stochastic process monitoring, change point detection, random network, deep reinforcement learning and intelligent transportation systems.


[^0]:    This work was supported in part by the National Natural Science Foundation of China under Grant 12001365.

    Wencang Duan, Zhenguo Gao and Jinguo Xian are with the School of Mathematical Sciences, Shanghai Jiao Tong University (SJTU), Shanghai 200240, China (e-mail: duanwenchang@sjtu.edu.cn, gaozheng@sjtu.edu.cn, kih020429@sjtu.edu.cn, jgxian@sjtu.edu.cn). Correspondence to: Zhenguo Gao.

