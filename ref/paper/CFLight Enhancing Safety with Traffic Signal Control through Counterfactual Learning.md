# CFLight: Enhancing Safety with Traffic Signal Control through Counterfactual Learning 

Mingyuan Li<br>henryli_i@bupt.edu.cn<br>Lanzhou University;<br>Beijing University of Posts and<br>Telecommunications, Lanzhou, China

Chunyu Liu<br>chunyuliu@bupt.edu.cn<br>Beijing University of Posts and Telecommunications, Beijing, China

Zhuojun Li<br>zhuojinli@bupt.edu.cn<br>Beijing University of Posts and Telecommunications, Beijing, China

Xiao Liu<br>liuxiao68@bupt.edu.cn<br>Beijing University of Posts and Telecommunications, Beijing, China

Guangsheng Yu<br>reimusaber@gmail.com<br>Independent Researcher<br>Sydney, Australia

Bo Du<br>bo.du@griffith.edu.au<br>Griffith University, Brisbane, Australia

Jun Shen<br>jshen@uow.edu.au<br>University of Wollongong, Wollongong, Australia

Qiang Wu*<br>wuqiang@lzu.edu.cn<br>Lanzhou University<br>Lanzhou, China


#### Abstract

RL model. Moreover, our method represents a generalized and safe framework for RL methods, opening possibilities for applications in other domains. The data and code are available in the github ${ }^{1}$.


CCS Concepts

- Computing methodologies → Computational control theory; • Applied computing → Transportation.

This work is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License.
KDD 2026, Jeju Island, Republic of Korea.
© 2026 Copyright held by the owner/author(s).
ACM ISBN 979-8-4007-2258-5/2026/08
https://doi.org/10.1145/3770854.3780308

Keywords
traffic signal control, reinforcement learning, counterfactual learning
ACM Reference Format:
Mingyuan Li, Chunyu Liu, Zhuojun Li, Xiao Liu, Guangsheng Yu, Bo Du, Jun Shen, and Qiang Wu. 2026. CFLight: Enhancing Safety with Traffic Signal Control through Counterfactual Learning. In Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1 (KDD 2026), August 9-13, 2025, Jeju Island, Republic of Korea. ACM, New York, NY, USA, 12 pages. https://doi.org/10.1145/3770854.3780308

## 1 Introduction

Motivations. Road accidents have dire consequences, affecting victims, families, and societies worldwide. The World Health Organization reports an annual loss of 1.4 million lives and 20 to 50 million injuries due to road crashes in 2016 [1]. Intersections contribute significantly, causing about one-quarter of traffic fatalities and half of all injuries in the United States every year [2]. Meanwhile, traffic congestion remains an ever-escalating issue in contemporary urban environments, imposing substantial adverse impacts on various aspects of city life, including economic productivity and time consumption [3].

In recent years, Deep Reinforcement Learning (DRL) [4] has garnered increasing attention by adjusting traffic signal control (TSC) to reduce traffic jams. By setting appropriate reward functions, such as

[^0]minimizing vehicle travel time and maximizing traffic flow throughput. DRL continuously learns and optimizes the control strategies, adapting to changing traffic conditions in real time. Thus, DRL models make proper decisions regarding traffic light phases based on the current traffic flow state [5, 6]. Despite the many advances in RL model for TSC, most of the existing DRL models only consider traffic efficiency rather than safety. Now, the safe RL methods are proposed to ensure the agent's learning and decisions align with safety constraints to avert hazardous outcomes [7]. It's vital for real-world RL applications, safe RL holds the potential to tackle unresolved safety challenges in TSC. CounterFactual (CF) learning for safety is an emerging area of research in the field of AI and aims to improve the safety and robustness of AI systems by considering "what-if" scenarios during the training process [8]. Thus, CF learning provides some valuable tools for studying safety. Researchers often conduct CF policy evaluations before deploying any policy to the real world by using CF reasoning to reduce unsafe events.

The unsafe problems of intersections and the potential of CF learning for safe RL motivate us to develop a safe RL method for TSC to ensure intersection safety and efficiency at the same time.

![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-02.jpg?height=580&width=829&top_left_y=1121&top_left_x=200)
Figure 1: The red vehicle, moving at high speed using permittedonly phase, collides with the opposing left-turning vehicle in permitted-only phase. We rewind to the state of pre-collision, and shift to protected-only phase to reduce collisions by avoiding the approach of hostile vehicles

Challenges. In the real-world, many intersections use a permittedonly phase, allowing both straight and left turns. While this improves efficiency, it increases the risk of collisions between straight-moving and left-turning vehicles. Alternatively, the protected-only phase, which separates left turns from straight movements, reduces collision risk but significantly decreases traffic efficiency. These current safe RL and TSC methods [9, 10] are still unsatisfactory in reducing the number of collisions and lack interpretability. Meanwhile, most safe RL methods are developed for specific domains or applications, lacking a universal framework for rapid research and development of specific safe RL solutions. In the TSC field, few methods have been proposed to solve safety problems.

Contributions. In this study, we design a CF framework to improve the safe RL model by answering the CF question: "What if, when an unsafe event occurs, we backtrack to perform alternative actions, will this unsafe event still occur in the subsequent period?". Furthermore, we effectively achieve a balance between traffic efficiency and safety, we have specifically implemented this method in TSC scenarios (as shown in Figure 1) via leveraging this CF framework. Our contributions are summarized as follows:

- We propose the first instantiation of the causal learning for TSC by answering counterfactual questions to improve the safety of TSC. Specifically, we design structure casual models to predict the result after executing different actions and collect the CF result to enrich the data and improve performance.
- We develop a CF+"X" safe RL framework that integrates CF components with various "X" modules. Based on this framework, we introduce a novel algorithm, CFLight, which effectively addresses safety events and incorporates a new reward function to improve both safety and action interpretability.
- Theoretical analysis shows that CFLight, augmented with CF data, converges reliably. Experimental results demonstrate that CFLight significantly reduces collisions, achieving up to a 93.1\% reduction in collision rates compared to 3DQN methods, while maintaining near-zero incident rates.

Furthermore, our "CF+X" framework serves as a generalized safe RL method that can be applied in various other domains.

## 2 Background

### 2.1 Counterfactual learning

CF learning, or counterfactual estimation or reasoning, is a fundamental concept utilized across diverse fields such as machine learning, causal inference, and decision-making. It has recently gained significant attention leverage unreal data instances [11-13]. The origin of CF learning traces back to the pioneering work in 1974 [14], where fundamental concepts such as potential outcomes and causal inference laid the groundwork for subsequent research. The twin network method [15] visually represents reasoning with two networks: one for the factual world and one for the counterfactual (imaginary) world. They share the same structure, but the intervened variables are removed in the counterfactual world. Researchers have successfully used this technique in the healthcare sector to estimate the causal effects of medical treatments and interventions [16]. CF learning has also yielded significant breakthroughs in recommender systems, as seen in methods like CF matrix factorization [17]. Furthermore, RL and CF learning amalgamation have impressive performance in optimizing decision-making processes [18-20].

The scope applications of RL expands into safety-critical domains, ensuring the robustness and safety of RL agents [21]. In the early stages of addressing RL safety, primarily directed toward defending against and it reveals such attacks exploit learned policies, leading to unintended and potentially harmful behaviors within RL-based systems [22]. The event of agent safety within RL has received significant attention, particularly in critical domains like healthcare and autonomous vehicles. A comprehensive framework has been proposed to address the agent safety problem in RL, ensuring agents prioritize safety to mitigate potential risks [21]. For TSC, rare applications are focused on safety rather than efficiency.

Structural Causal Models (SCMs) serve as a formal framework in causal inference and statistics to represent and analyze causal relationships among variables. In a SCM, the causal relationships among variables are explicitly depicted. The set of variables, denoted as $X_{1}, X_{2}, \ldots, X_{n}$, is associated with structural equations:

$$
X_{i}=f_{i}\left(P a\left(X_{i}\right), U_{i}\right),
$$

where: $P a\left(X_{i}\right)$ signifies the parents of $X_{i}$ in the causal graph, $f_{i}(\cdot)$ represents a deterministic function describing how $X_{i}$ is generated based on its parents and $U_{i}$ stands for the error term, and it represents the unobserved factors affect $X_{i}$. The CF Causal Effect (CCE) is formulated as the disparity between the potential outcome under an intervention and the observed outcome without the intervention: CCE $=\tilde{Y}-Y$ where $Y$ signifies the observed outcome, and $\tilde{Y}$ represents the CF outcome. The core objective of CF learning lies in estimating the CF outcome $\tilde{Y}$ or the causal effect, utilizing observed data $\mathcal{D}$ in conjunction with the causal model.

### 2.2 Traffic Signal Control

Due to the continuous advancements in urban transportation, research on TSC has been advancing progressively since its inception. The fixed-time method [23] cannot make optimal signal choices in response to real-time traffic conditions. Self-Organizing Traffic Lights (SOTL) [24] decides phase maintenance or changing by using predefined rules and real-time traffic conditions. Given constraints of the traditional method, the RL TSC dynamically adjusts signal phases in real time based on current traffic, optimizing performance [25-27]. CoLight [28] employs a graph attention and significant optimization through neighboring intersection data. Advanced-CoLight [6] further advances TSC performance. SafeLight [10] integrates a safe component into RL, reducing collision rates.

![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-03.jpg?height=574&width=827&top_left_y=1519&top_left_x=185)
Figure 2: Illustration of a four-way intersection.

Traffic network. A traffic network is composed of a series of intersections $\left(I_{1}, \ldots, I_{N}\right)$, with each intersection hosting a variety of roads and each road further accommodating multiple lanes.
Traffic movement. Traffic movement is the vehicle motion within an intersection that involves lane changes upon entry and exit (as shown in Figure 2(a)).
Traffic signal phase. A Traffic Signal Phase (TSP) specifies vehicle movements at an intersection during a defined interval. It designates proceeding, yielding, or stopping lanes, each linked to a signal indication. Networks use 2, 4, or $k$ phases, denoted as $a=1,2, \ldots, k$. Figure 2(b)(c) shows 6 phases. To enhance traffic efficiency, most cities have established a set of regulations that focus on optimizing left-turn scenarios. Several left-turn phasing guidelines were built by Federal Signal Timing Manual [23]. These regulations encompass two primary modes:

- Permitted-only: allows both straight-ahead and left turns.
- Protected-only: permits only straight-ahead movements while prohibiting left turns.

Although the "permitted-only" traffic signal mode aims to improve traffic efficiency, it inadvertently increases the risk of collisions. This risk arises from faster-moving vehicles on a permissive signal road colliding with vehicles making left turns, posing a critical safety hazard.

To find a solution to this unsafe scenario, the "protected-only" signal mode has been designed to restrict left turns on the current road and eliminate conflicts with oncoming traffic. This aims to decrease collisions on risky roads, enhancing overall traffic safety.

## 3 Methods

In this section, we introduce the CF+"X" framework, which integrates the CF and X modules to enhance the safety of RL. We describe the creation of CF trajectories and present the safe RL algorithm CFLight for TSC by implementing the CF+"X" framework. Figure 3 shows the overview.

### 3.1 CF+"X" Framework

The CF+"X" framework comprises two primary modules: the CF module and the X module. The CF module employs a SCM model to collect CF trajectories, while the X module integrates a Safe component (e.g., collision penalty in reward) and an Efficient-RL component (e.g., throughput or vehicle waiting time optimization in reward).
3.1.1 CF Module. The CF module consists of CF trajectories and the CF objective, which together serve as a vital mechanism for improving RL safety by incorporating CF reasoning into the learning process. CF trajectories offer additional safety-related experiences from which both the TSC agent and the SCM model can learn. The CF objective guides the optimization process during training, encouraging safer decision-making in the TSC model.

SCM Model. Assume that the next state $S^{\prime}$ and the CF result $R$ are governed by the following SCM:

$$
S^{\prime}=\mathcal{M}_{1}\left(S, A, U_{s}\right), \quad R=\mathcal{M}_{2}\left(S, A, U_{r}\right),
$$

where $S$ and $A$ denote the current state and action, respectively. The variable $U$ represents a noise term, which may include factors such as weather conditions and transmission variability. This noise is an unobserved variable that is assumed to be independent of both $S$ and $A$. The model $\mathcal{M}$ functions as a generative model, capable of predicting unknown outcomes in real-world tasks. The SCM is trained using data stored in the experience buffer of the TSC agent and is used to collect CF trajectories.

CF Trajectories. We outline the process for collecting CF trajectories $\left(s, a_{c f}, s_{c f}, r_{c f}\right)$. We begin by recording the states associated
with all unsafe events prior to their occurrence, using a simulator denoted as env. Next, the simulation is rewound to the state immediately before each unsafe event. From this point, given alternative CF actions $a_{c f}$, the SCM model $\mathcal{M}$ is used to predict the corresponding CF reward $r_{c f}$ and the resulting CF state $s_{c f}$. Finally, the outcomes before and after the rewind are compared in order to construct the CF objective.

CF Objective (Reward, Loss, and $Q$ Value). We introduce the concept of a CF objective to enhance safety, defined as:

$$
C F=f\left(R_{C F}, R_{A C}\right),
$$

where $R_{C F}$ represents the outcome resulting from the execution of the CF action $a_{c f}$, while $R_{A C}$ denotes the outcome following the execution of the real world intended action. The function $f$ is designed to measure the distance between $R_{C F}$ and $R_{A C}$. Additionally, $R_{C F}$ can be incorporated as a separate term in the overall optimization objective to explicitly account for CF considerations during learning.
3.1.2 X Module. The X Module consists of two primary components: the Safe component and the Efficient-RL component. The Safe component is designed to incorporate basic safety considerations into the RL model, while the Efficient-RL component represents the efficiency-driven part of the RL model. Different configurations of Safe and Efficient-RL components can be flexibly combined to form the integrated X Module.

Safe component. The Safe component focuses on embedding safety considerations into the design of the reward, loss, and $Q$ functions within the RL framework. In the case of Safe Reward $\left(\right.$ Safe $\left._{r}\right)$, safety concerns influence the reward function in a manner similar to reward shaping; when the safety model detects an unsafe action, a safety constraint is introduced to guide the learning process. For Safe Loss $\left(S a f e_{l}\right)$, the RL model is enhanced with an additional task by integrating the safe component into the loss function, enabling multi-task learning that optimizes multiple objectives simultaneously. In the case of Safe Value $\left(S a f e_{v}\right)$, the RL model is augmented by incorporating the safe component into the $Q$ function, thereby establishing a multi-task learning framework that concurrently optimizes for both performance and safety.

Efficient-RL component. The Efficient-RL component utilizes advanced RL models aimed at optimizing efficiency. It can either maintain consistency with the original algorithm or adopt novel approaches to improve performance and adaptability.

### 3.2 CFLight

We propose CFLight, a method built upon the "CF+X" framework, designed to enhance both the efficiency and safety of TSC, as illustrated in Figure 3.
3.2.1 CF Module Implementation. SCM Model. A Bidirectional Conditional Generative Adversarial Network (BiCoGAN) [29] is used to approximate the SCM model. The core idea is to use a generator network to create fake samples that can deceive the adversarial network. The generator network $\mathcal{M}$ is employed to estimate the next state $S^{\prime}$ and reward $R$, conditioned on $\left(S, A, U_{s}, U_{r}\right)$. Encoder is an inference mapping from $S^{\prime}$ and $R$ to $\left(S, A, \hat{U}_{s}, \hat{U}_{r}\right)$.

$$
S, A, \hat{U}_{s}, \hat{U}_{r}=E\left(S^{\prime}, R\right), \quad \hat{S}^{\prime}, \hat{R}=\mathcal{M}\left(S, A, U_{s}, U_{r}\right)
$$

Using the data from the experience buffer, the SCM model is updated using the following formula:

$$
\mathcal{L}=\min _{\mathcal{M}, E} \max _{D} V(D, \mathcal{M}, E)=\mathcal{L}_{D E}+\mathcal{L}_{D M}+\beta \mathcal{L}_{\mathcal{S R}}+\lambda \mathcal{L}_{\text {mono }},
$$

where $\mathcal{L}_{D E}=\mathbb{E}\left[\log D\left(S, A, R, S^{\prime}, \hat{U}_{s}, \hat{U}_{r}\right)\right]$ and $\mathcal{L}_{D M}=\mathbb{E}[\log D(S, A$, $\hat{R}, \hat{S}^{\prime}, U_{s}, U_{r}$ )] are GAN-based loss functions used to optimize the discriminator, encoder, and generator models, helping to better distinguish between real and generated transitions. The loss $\mathcal{L}_{S R}=$ $\left|\left(S^{\prime}, R\right)-\left(\hat{S}^{\prime}, \hat{R}\right)\right|_{2}$ encourages the generator to produce states and rewards that more closely approximate the ground truth, using the $L_{2}$ norm distance. The monotonicity penalty, $\mathcal{L}_{\text {mono }}=\sum_{l} \sum_{i, j} \max (0$, - $W_{l, i, j}$ ), enforces the monotonicity of the generator $\mathcal{M}$, where $l$ denotes the layer index and $W_{l, i, j}$ represents the weights of $\mathcal{M}$. The hyperparameters $\lambda$ and $\beta$ control the trade-off among the loss components.

Theorem 1. Suppose $R$ and $S^{\prime}$ satisfy the below causal model:

$$
S^{\prime}=\mathcal{M}_{1}\left(S, A, U_{s}\right), R=\mathcal{M}_{2}\left(S, A, U_{r}\right),
$$

where $U_{s}, U_{r} \Perp(S, A), \mathcal{M}_{1}, \mathcal{M}_{2}$ is smooth and monotonic in $U_{s}, U_{r}$ for fixed value of $S, A$. Suppose we have observed $\left(S, A, R, S^{\prime}\right)$, then for the $C F$ action $a_{c f}$, the following $C F$ outcome:

$$
S_{A=a_{c f}}^{\prime}, R_{A=a_{c f}} \mid S=s, A=a, S^{\prime}=s^{\prime}, R=r,
$$

is identifiable.
Proof: Given $S^{\prime}=\mathcal{M}_{1}\left(S, A, U_{s}\right)$ and the observed values $S=s$, $A=a$, and $S^{\prime}=s^{\prime}$, and assuming that $\mathcal{M}_{1}$ is monotonic in $U_{s}$, we can invert the function to obtain $\hat{u}_{s}=\mathcal{M}_{1}^{-1}\left(s^{\prime}, s, a\right)$. Setting $A=a_{c f}$, and noting that $U_{s} \Perp(S, A)$, the noise term $\hat{u}_{s}$ remains unchanged. According to Theorem 1 in [12], we can then compute the CF next state as $S_{A=a_{c f}}^{\prime}=\mathcal{M}_{1}\left(s, a_{c f}, \hat{u}_{s}\right)$. By the same reasoning, the CF reward is given by $R_{A=a_{c f}}^{\prime}=\mathcal{M}_{2}\left(s, a_{c f}, \hat{u}_{r}\right)$. Therefore, the CF outcomes are identifiable.

According to Theorem 1, we obtain the CF outcomes $s_{c f}=$ $\mathcal{M}_{1}\left(s, a_{c f}, r_{s}\right)$ and $r_{c f}=\mathcal{M}_{2}\left(s, a_{c f}, r_{r}\right)$. This indicates that by changing to the CF action $a_{c f}$, we can generate the CF next state $s_{c f}$ and the CF reward $r_{c f}$. Finally, we use the loss function defined in Equation 5 to optimize the SCM model $\mathcal{M}$.

CF Trajectories. Algorithm 1 shows the CF trajectories construction (CTC) step. CF thinking infers what would have happened if an agent had taken a different action. Given a sample $\left(s, a_{c f}, u\right)$, a CF action $a_{c f}$ is randomly drawn from the action space and, together with state $s$ and noise $u$, passed to the generator $\mathcal{M}$ to predict the CF reward $r_{c f}$ and next state $s_{c f}$.

CF Objective. We design different instances of the function $f$ in Equation 3 for reward, loss, and $Q$ value, respectively, to define the CF Objective. Here, $r_{a c}$ and $r_{c f}$ represent the rewards obtained by executing the action and the CF action, respectively. These different CF objectives encourage the agent to learn safer strategies. To emphasize the difference between real-world and CF collisions, we define the following reward-based CF objective:

$$
C F_{r}=r_{c f}-r_{a c},
$$

where $r_{a c}=w_{1} \cdot$ Safe $e_{r}+w_{2} \cdot E f f e_{r}$ captures the reward composed of the number of collisions $\left(\right.$ Safe $\left._{r}\right)$ and the total vehicle waiting time $\left(E f f e_{r}\right)$, both observed after executing the pre-collision action $a$. In

![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-05.jpg?height=642&width=1736&top_left_y=296&top_left_x=189)
Figure 3: The framework of CFLight consists of two modules: the X Module and the CF Module. During the TSC process, pre-collision states $s$ are continuously collected. When a collision occurs, the system rewinds to the recorded pre-collision states and initiates the CF trajectory collection process. In the CF Trajectories Construction (CTC) step, different actions $a_{c f}$ are evaluated by the SCM model $\mathcal{M}$ to predict potential collisions, the resulting next state $s_{c f}$, and to collect the CF trajectory $\left(s, a_{c f}, s_{c f}, r_{c f}\right)$. Finally, the CF Objective is formulated, the CF trajectories are added to the replay buffer, and both the TSC agent and the SCM model are updated.

```
Algorithm 1: Counterfactual Trajectories Construction
(CTC)
Function CTC (SCM models \(\mathcal{M}_{1}\) and \(\mathcal{M}_{2}\), Pre-collision
    state s, Real-world reward \(r_{a c}\) ) :
        trajectory = [ ];
        for \(a_{c f}=1\) to \(n\) do
            Rewind pre-collision state \(s\) and initialize noise \(u_{s}, u_{r}\);
            Predict \(s_{c f}=\mathcal{M}_{1}\left(s, a_{c f}, u_{s}\right), r_{c f}=\mathcal{M}_{2}\left(s, a_{c f}, u_{r}\right)\);
            Construct \(C F_{r}\) by Equation 8, \(C F_{l}\) by Equation 19 and
                \(C F_{q}\) by Equation 10;
            trajectory.append \(\left(s, a_{c f}, s_{c f}, r_{c f}\right)\);
        end
        return trajectory;
```

the computation of the CF reward, $r_{c f}=w_{1} \cdot$ Safe ${ }_{r}^{c f}+w_{2} \cdot E f f e_{r}^{c f}$, various CF actions $a_{c f}$ are explored to determine the number of CF collisions $\operatorname{Safe}_{r}^{c f}$ and the efficiency measure $E f f e_{r}^{c f}$.

This reward quantifies the causal effect of executing the CF action $a_{c f}$. Assuming that efficiency remains constant before and after the intervention, and that collisions decrease from 2 (in the real-world observation) to 0 (in the CF scenario), the resulting reward difference becomes $C F_{r}=0-(-2)=2$. Such a CF trajectory ( $s, a_{c f}, r_{c f}$ ) with an improved reward of 2 can substantially enhance the model's learning performance for safety improvement, and conversely, a negative reward could indicate actions to avoid.

The distributional distance between the CF action and the action is formalized by:

$$
C F_{l}=D_{K L}\left(A_{A C}\left(\pi_{H}(s)\right) \| A_{C F}\left(s, a_{c f} ; \theta\right)\right),
$$

where a collision occurs upon executing a real-world action, and we obtain the unsafe advantage distribution $A_{A C}$ generated by the policy $\pi_{H}(s)$, which takes the current traffic state as input and determines whether an action is unsafe. We capture collision-related information, trace it back to the CF scenario, and explore alternative safe actions to derive the safe advantage distribution $A_{C F}=Q\left(s, a_{c f} ; \theta\right)-V(s)$, measuring the discrepancy via cross-entropy.

The occurrence of a collision in the CF world also introduces a novel objective aimed at risk mitigation. We explore the CF action $a_{c f}$ and evaluate its corresponding value $C F_{q}$ as:

$$
C F_{q}=Q_{c f}\left(s, a_{c f}\right),
$$

where $Q_{c f}$ is a network used to assess the safety value of the CF action $a_{c f}$. This value contributes to the overall Q-value computation. The CF reward $C F_{r}$ is used to update $Q_{c f}$ based on the Bellman Equation 11.
3.2.2 CFLight. We introduce CFLight-R, a variant of the CFLight algorithm based on the "CF+X" framework. The CF Objective utilizes $C F_{r}$, the Safe module incorporates $S a f e_{r}$, and the Efficient-RL module uses $E f f e_{r}$, which represents the total vehicle waiting time. The components of CFLight-R can be succinctly represented as a combination: $C F_{r}+$ Safe $_{r}+E f f e_{r}$.

- State. The state $S$ contains the vehicle speed and location.
- Action. The action $A$ is a combination of the permitted-only and protected-only phases.
- Reward. The reward $r$ takes the value $R_{A C}$ in the real world and $C F_{r}$ in the CF scenario.

Finally, we update the network through 3DQN and $Q$ is updated according to the Bellman function:

$$
Q(s, a) \longleftarrow Q(s, a)+\alpha\left[R+\gamma \max _{a^{\prime} \in a} Q^{\prime}\left(s^{\prime}, a^{\prime}\right)-Q(s, a)\right]
$$

```
Algorithm 2: CFLight Training (CFLight-R, CFLight-Loss,
CFLight-Q)
    Input: Input epoch times \(K\), replay buffer \(D, D_{C F}\), max steps
            maxSteps, pre train steps preTrainSteps, random
            epsilon eps, simulator env and SCM models \(\mathcal{M}\).
    for \(i=1\) to \(K\) do
        \(s=\) env.getState();
        Initialize efficient RL and safe component and get \(Q\)
            network;
        totalSteps = 0;
        for \(j=1\) to maxSteps do
                totalSteps+ = 1;
                if random number < eps then
                    Explore random action;
                else
                    Choose action \(a\) based on \(Q\) network;
                end
                In real world, execute the action \(a\) by env, get \(S a f e_{r}\),
                    real world trajectory ( \(s, a, r, s^{\prime}\) ) and add it into
                    replay buffer \(D\);
                    if totalSteps > preTrainSteps then
                        Sample trajectories from \(D\) and \(D_{C F}\);
                        Update \(Q\) by Equation 11(CFLight-R),
                            Equation 17(CFLight-Loss) or Equation 18
                        (CFLight-Q)
                end
        end
        for \(i \%\) trainGap \(==0\) do
                \(D_{C F . c l e a r() ;}\)
                Update \(\mathcal{M}\) by Equation 5;
                if collision then
                    Go to CF world to collect CF trajectories
                        \(\left(s, a_{c f}, r_{c f}, s_{c f}\right)\) according to CTC function;
                    Add CF trajectories into replay buffer \(D_{C F}\);
                end
        end
    end
```

Using CF data augmentation, the following lemma ensures that the Q-function will achieve the optimal value [12]:

Lemma 2. Given the transition dynamics, Q-learning on the counterfactually augmented data set converges with probability one to the optimal value function $Q^{*}$, as long as the state and action spaces are finite, and the learning rate $\alpha_{t}$ satisfies $\sum_{t} \alpha_{t}=\infty$ and $\sum_{t} \alpha_{t}^{2}<\infty$.

Algorithm 2 shows a specific implementation based on CF module $C F_{r}$, X module (Safe ${ }_{r}$ as safe component; Effe ${ }_{r}$ as efficient-RL component). The specific CFLight easily accommodates different CF and X modules. These methods are detailed in Appendix A.

## 4 Experiments

In this section, we concentrate on non-periodic acyclic phase switching and extensively experiment with synthetic and real-world datasets. These experiments are conducted in the microscopic traffic simulator, SUMO [30]. We set the collision rate to $40 \%$ under time-variant traffic flow. Detailed datasets, network structure and hyperparameters are in Appendix Table 8.

### 4.1 Datasets

We experiment with a synthetic intersection [31] and a real-world intersection [32].

Synthetic: The synthetic intersection comprises four methods and twelve one-way vehicular movements with synthetic traffic flow adopted into SUMO.

Real-world: The real-world dataset is derived from the Cologne, Germany intersection, incorporating real traffic patterns into the SUMO environment. This intersection features 8 approaching lanes. In both cases, the SUMO simulation environment assumes accurate vehicle detection, consistent deceleration rates (modifiable as needed), and permitted left turns within the timing plan.

### 4.2 Compared Methods

In this study, we compared four types of RL methods for intersection control. These methods include:

Traditional method: Fixed-time [23].
RL methods: 3DQN [31], IPPO, Syn-R [33], Syn-Q [9], CPO [34] and SafeLight-Loss [10].

Our methods: CFLight-1 corresponds to $C F_{r}+$ Safe $_{r}+R L_{3 D Q N}$. CFLight-2 corresponds to $C F_{l}+S a f e_{l}+R L_{3 D Q N}$. CFLight-3 corresponds to $C F_{q}+$ Safe $_{v}+R L_{3 D Q N}$.

All methods share the same action space, which includes both protected-only and permitted-only phases. More extended methods showed in Appendix A. We evaluate these TSC methods from the perspectives of efficiency and safety. The efficiency measure includes Average Delay (average vehicle waiting time) and the number of vehicles throughput within a period of time, while the safety measure is the sum of collisions over time.

### 4.3 Results

We average the results from the last 10 rounds across two benchmark datasets, with key outcomes presented in Table 1. On the synthetic dataset, CFLight-Loss reduces collision rates by 93.1\% compared to 3DQN, outperforming current state-of-the-art (SOTA) methods. On the real-world dataset, the three CFLight variants achieve an average $32.6 \%$ reduction in collisions over non-CF methods, with CFLight-R emerging as the top-performing solution based on collision metrics.

Figure 4 illustrates the training curves of the model after incorporating the CF module. It can be observed that the training curve for collisions with the CF module shows an improvement compared to the one without the CF module, demonstrating the effectiveness of our approach.

### 4.4 Safety and Efficiency Trade-off

In this section, we illustrate the influence of adjusting weights on both safety and efficiency in synthetic dataset. Leveraging the CFLight-1 algorithm, we conduct 800 training rounds and establish the benchmark value by averaging the results from the last 10 rounds, as detailed in Figure 2. The outcome reveals the emergence of a Pareto optimal surface. Importantly, a harmonious equilibrium

Table 1: Performance of all methods on synthetic and real-world datasets. Green colors show the percentage improvement when adding the CF module. Red colors indicate the percentage of degradation.
| Synthetic - Acyclic Action |  |  |  |  |  |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | SafeLight-Act | CPO | Syn-R | CFLight-R (Improved) | SafeLight-Loss | CFLight-Loss (Improved) | Syn-Q | CFLight-Q (Improved) | 3DQN | Fixed-time |
| Average Delay (s) | 4.73 ±1.04 | $22.16 \pm 3.23$ | $9.25 \pm 1.03$ | $8.67 \pm 1.07(+6.3 \%)$ | $30.29 \pm 1.28$ | $29.89 \pm 2.15(+1.3 \%)$ | 8.54±0.14 | $8.87 \pm 1.11(-3.8 \%)$ | 4.24±0.13 | 31.22±1.34 |
| Throughput | 1775.3 ±52.35 | $1760.2 \pm 43.31$ | 1784.8±50.03 | 1802.8±80.25 (+1.0\%) | $1106.2 \pm 30.05$ | $1107.2 \pm 30.05(+0.01 \%)$ | $1753 \pm 40.09$ | $1781.3 \pm 40.07(+1.59 \%)$ | 1785.6±0.04 | 1782±0.05 |
| Collision Count | 15.9 ±6.21 | $13.2 \pm 3.53$ | $3.5 \pm 1.16$ | 2.5±1.05(+28.6\%) | $1.8 \pm 0.15$ | 1.3±0.16 (+27.7\%) | 5.7±4.33 | 4.6±2.12 (+19.2\%) | $19 \pm 0.15$ | 7.6±0.16 |
| Real-world - Cologne, Acyclic Action |  |  |  |  |  |  |  |  |  |  |
| Average Delay (s) | 23.32 ±3.12 | 44.06±8.24 | 12.59±3.14 | $20.27 \pm 3.13(-61.1 \%)$ | $66.86 \pm 1.19$ | $47.74 \pm 3.56(+40.0 \%)$ | 16.20±5.18 | $22.28 \pm 6.16(-37.5 \%)$ | $\mathbf{5 . 5 4} \boldsymbol{\pm} \mathbf{1 . 1 2}$ | 67.25±3.25 |
| Throughput | 2013 ±0.04 | 2014.6±0.04 | $2014 \pm 0.07$ | 2014±0.05 | 1733.5±5.03 | 2014.7±0.04 (+16.2\%) | 2014.4±0.05 | 2014.8±0.04(+0.01\%) | $2014 \pm 0.05$ | 2015±0.04 |
| Collision Count | 13.2 ±6.32 | 41.3±8.56 | $20.3 \pm 6.21$ | $\mathbf{5 . 3} \pm \mathbf{4 . 5 6}(+73.8 \%)$ | $13.4 \pm 5.34$ | $13.3 \pm 4.23(+0.01 \%)$ | $13.06 \pm 2.51$ | $9.9 \pm 3.34(+24.1 \%)$ | $40.07 \pm 4.13$ | $35.1 \pm 3.32$ |


![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-07.jpg?height=464&width=1755&top_left_y=821&top_left_x=185)
Figure 4: The figures show the traning curve for safety and efficiency for using CFLight in the Cologne dataset.

Table 2: Ablation experiment in Real-world datasets
|  | Real-world Cologne Acyclic Action |  |  |  |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|  | $C F_{r}$ | $C F_{r}+R L_{3} D Q N$ | 3DQN | Safe $_{r}$ | $C F_{r}+$ Safe $_{r}$ | Fixed-time |
| Average Delay(s) | $412.02 \pm 4.24$ | $10.41 \pm 3.96$ | $5.54 \pm 1.12$ | $706.57 \pm 5.21$ | $710.70 \pm 4.16$ | 67.25±3.25 |
| Throughput | $1684.2 \pm 0.13$ | 2014±0.04 | 2014±0.05 | $1072.1 \pm 0.06$ | $1472.9 \pm 0.05$ | 2015±0.04 |
| Collisions | 21.8±4.16 | 33.5±5.14 | 40.07±4.13 | 6.9±4.17 | $4.4 \pm 3.15$ | 35.1±3.32 |


is attained when the weights assigned to safety and efficiency closely align. These insights are derived from testing on a synthetic dataset using CFLight-R.

### 4.5 Ablation Analysis

We conduct ablation experiments on real datasets involving $C F_{r}$, $C F_{r}+3 \mathrm{DQN}, 3 \mathrm{DQN}$, Safe $_{r}$ and $C F_{r}+$ Safe $_{r}$ configurations to assess the efficacy of the CF module. Notably, employing only the CF reward $C F_{r}$ leads to a 45.5\% reduction in collision incidents compared to 3DQN, but with a huge increase in waiting time because it works without optimization in waiting time. By using $C F_{r}+R L_{3 D Q N}$ method, collision rates decrease by 16.3\%, and waiting times improve significantly compared to the standalone CF module $C F_{r}$. Compared to the Safe $_{r}$ method, CF+Safe ${ }_{r}$ module the collisions reduce about 36.2\% which shows the validity of our CF module (as shown in Table 2).

### 4.6 Case Study

In this section, we present a visualization of the next state and reward predicted by the SCM $\mathcal{M}$ before and after a collision event. The traffic signal phase prior to the collision is set to permitted-only, and we evaluate the state and reward variations when the SCM predicts

![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-07.jpg?height=273&width=829&top_left_y=1416&top_left_x=1109)
Figure 5: In the real world collision case, execute the permittedonly ( $a=0$ ) phase for state, next state, and reward. The third subgraph shows safety (top) and efficiency (bottom).

outcomes for a protected-only phase. The state is modeled as a $60 \times 60$ matrix, with the $x$ - and $y$-axes representing vehicle coordinates and the heatmap values indicating normalized vehicle speeds. The CF reward is computed as $C F_{r}=r_{c f}-r_{a c}$. In the third subplot on the right side of the figure, the upper half of the reward plot reflects safety (higher values improve safety) and the lower half represents efficiency. The results reveal that adopting the protected-only phase, as predicted by the SCM, significantly increases the safety reward, highlighting its effectiveness in improving the learning of the CF trajectory. Moreover, the CF next states closely resemble the realworld next states in structure, validating the robustness and accuracy of our proposed method.

![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-08.jpg?height=275&width=831&top_left_y=292&top_left_x=191)
Figure 6: In the CF world collision case, execute the protectedonly $\left(a_{c f}=3\right)$ phase for state state, next state and reward $C F_{r}$ predict by $\operatorname{SCM} \mathcal{M}$. The third subgraph shows safety (top, the higher the better) and efficiency (bottom)

![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-08.jpg?height=290&width=844&top_left_y=816&top_left_x=183)
Figure 7: The left image shows the safety-efficiency trade-off, while the right compares protected-only and permitted-only phases based on average waiting time and collision counts in the Cologne dataset.

## 5 Discussion

(1) How does the CF module's SCM with GAN approximation operate and what are its benefits? In CFLight, to realistically simulate the aftermath of traffic collisions, we configure the SUMO simulator to introduce a delay after a collision vehicles involved are briefly held before being rerouted to their destinations. This setup leads to temporary congestion and increased waiting time, aligning with real-world traffic scenarios. Moreover, CFLight introduces a SCM and employs a BiCoGAN to generate counterfactual trajectories under alternative actions, enabling counterfactual data augmentation. This technique creates diverse and realistic hypothetical scenarios, enhancing data diversity and model generalization. As a result, it improves sample efficiency and overall performance without requiring additional real-world data, and comes with theoretical convergence guarantees (Lemma 2).
(2) Why not just use protected-only phases? We do experiments using only protected-only in the real-world Cologne (1 intersection) dataset as shown in Figure 7, and we see that passage efficiency is greatly reduced. The number of collisions is greatly increased by using only permitted-only phase. In the real world, we observe that there are only two lanes on each road and each lane contains two directions, and the protected-only phase only allows passage in one direction, which may be the reason for the reduced efficiency. The original intention of our CFLight design is to flexibly switch between these two phases, ensuring both efficiency and safety in traffic.
(3) Are there any other scenario experiments for our proposed method? We conduct lane-changing experiments in an autonomous

Table 3: CFLight performance on 100 intersections of synthetic dataset.
| Synthetic 100 Intersections Acyclic Action |  |  |  |
| :--- | :--- | :--- | :--- |
|  | CFLight-R | Syn-R | Fixed-time |
| Average Delay (s) | 3098.90 | 3162.37 | 32708.37 |
| Throughput | 6831 | 6852 | 7065 |
| Collision Count | 47 | 55 | 699 |


Table 4: Multiple intersection experiments in Cologne3 and Cologne8.
|  | Real-world Cologne3 Acyclic Action |  |  |
| :--- | :--- | :--- | :--- |
|  | CFLight-R | IPPO | Fixed-time |
| Average Delay(s) | $15.21 \pm 2.16$ | $7.37 \pm 3.13$ | 65.9±5.32 |
| Collisions | $14.07 \pm 3.14$ | 30.07±3.65 | $22 \pm 4.13$ |
|  | Real-world Cologne8 Acyclic Action |  |  |
| Average Delay(s) | $12.34 \pm 4.15$ | $5.01 \pm 5.16$ | $110.33 \pm 5.34$ |
| Collisions | $32.31 \pm 5.34$ | $64.31 \pm 6.67$ | $47 \pm 6.78$ |


driving setting to evaluate the CF+X framework. In this task, a vehicle must change across two lanes while assessing collision risk. The state includes the speed of nearby vehicles, the action indicates whether the vehicle changes lanes, and the reward reflects whether a collision occurs. We train an RL agent using CF+X with $C F_{r}$ for 100 rounds and compare it to a baseline without CF+X. As shown in Figure 8, the left graph shows that CF+X reduces the average collision rate to 0.09, compared to 0.34 without the framework, representing a 73.5\% reduction in collisions.

![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-08.jpg?height=339&width=780&top_left_y=1521&top_left_x=1132)
Figure 8: The collision result of using our proposed $\mathbf{C F}+\mathbf{X}$ and without using $\mathbf{C F}+\mathbf{X}$ under the lane change scenario. Our proposed method improved 73.5\% performance in terms of average collisions on 100 rounds

(4) Can our method be applied to multiple intersections? We used the TSC benchmark [35] datasets with multiple intersections (3, 8 and 100 intersections) and conduct experiments with IPPO as the backbone, CFLight uses $C F_{r}$ as the CF objective. Our results, as shown in Table 3 and Table 4, indicate that CFLight effectively enhances performance, demonstrating the effectiveness of our method.
(5) What are the strengths and limitations of the various CFLight extension methods? In which scenarios are these methods most
appropriately applied? CFLight-Loss leverages SCM-derived action advantages and jointly optimizes safety constraints and efficiency in a unified loss function, demonstrating flexibility but higher sensitivity to hyperparameters. CFLight-Q enhances interpretability by directly optimizing Q-values under CF scenarios, yielding near-zero collision rates, albeit at the cost of increased complexity and reliance on Q-network convergence. Each variant offers distinct strengths and trade-offs, making them suitable for different deployment priorities. We also create a table comparing the advantages and disadvantages of CFLight against other safe methods.
(6) How do you identify which action/state in the trajectory was causal? To identify causal actions/states, we compare outcomes by backtracking to pre-collision states and executing safe actions. If a collision is avoided, it reveals causal relationships. Our CTC generates tuples $\left(s, a_{c f}, r_{c f}, s_{c f}\right)$ for capturing these causal relationships. (7) Why is it necessary to assume that $\mathcal{M}$ is monotonic in order to predict CF in an SCM? The monotonicity assumption on $\mathcal{M}_{1}$ and $\mathcal{M}_{2}$ with respect to the exogenous variables $U_{s}, U_{r}$ is essential for counterfactual prediction. Specifically, given observed data $\left(S, A, S^{\prime}, R\right)$ and the structural equations:

$$
S^{\prime}=\mathcal{M}_{1}\left(S, A, U_{s}\right), \quad R=\mathcal{M}_{2}\left(S, A, U_{r}\right),
$$

identifying the hidden variables $U_{s}$ and $U_{r}$ from the observations requires inverting $\mathcal{M}_{1}$ and $\mathcal{M}_{2}$. If $\mathcal{M}_{1}$ and $\mathcal{M}_{2}$ are monotonic in $U_{s}$ and $U_{r}$ respectively (for fixed $S, A$ ), then these mappings are invertible and the values of $U_{s}, U_{r}$ are uniquely determined:

$$
U_{s}=\mathcal{M}_{1}^{-1}\left(S, A, S^{\prime}\right), \quad U_{r}=\mathcal{M}_{2}^{-1}(S, A, R) .
$$

This uniqueness is critical for generating consistent counterfactual outcomes under a hypothetical action $a_{c f}$, as it ensures that the same latent variables can be reused to simulate the counterfactual outcome:

$$
S_{c f}^{\prime}=\mathcal{M}_{1}\left(S, a_{c f}, U_{s}\right), \quad R_{c f}=\mathcal{M}_{2}\left(S, a_{c f}, U_{r}\right) .
$$

Without monotonicity, the inversion may be non-unique or ill-defined, making counterfactual inference ambiguous.
(8) How are CF actions selected to ensure safety for CFLight-

Loss? CF actions are selected by evaluating their advantage using the learned SCM and Q-function. Specifically: We monitor the realworld or simulated trajectory and identify actions leading to safety violations. For each detected unsafe state-action pair $(s, a)$, we generate a set of alternative candidate actions $\left\{a_{c f}^{(1)}, a_{c f}^{(2)}, \ldots\right\}$ and simulate their outcomes using the SCM:

$$
s_{c f}^{\prime}=\mathcal{M}_{1}\left(s, a_{c f}, u_{s}\right), \quad r_{c f}=\mathcal{M}_{2}\left(s, a_{c f}, u_{r}\right)
$$

For each candidate action, we compute its CF advantage:

$$
A_{C F}\left(s, a_{c f}\right)=Q\left(s, a_{c f}\right)-V(s)
$$

We choose the CF action $a_{c f}$ with the highest advantage, under the constraint that it does not trigger unsafe outcomes as predicted by the SCM (i.e., $r_{c f}$ indicates safety). This process balances efficiency and safety, enabling the agent to improve policy performance while avoiding unsafe behaviors.
(9) How sensitive is the method to inaccurate SCM predictions under varying traffic conditions or noise? Figure 9 shows that, CFLight-R exhibits moderate sensitivity to inaccurate SCM predictions under varying traffic conditions, with noise modeled as $N(0$, scale $)$ and states normalized to the [0,1] range. The Collisions

![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-09.jpg?height=322&width=834&top_left_y=292&top_left_x=1109)
Figure 9: Performance under noise of CFLight-R.

Comparison shows that higher noise $(0,1)$ results in slightly more collisions and variability compared to lower noise (0, 0.5). Similarly, the Wait Average Comparison reveals a higher initial wait time and fluctuations with noise scale 1, compared to the smoother decline with scale 0.5, with the impact of noise diminishing over epochs. In the future, we will explore more control methods to improve the robustness of CFLight like [36-38] and more discussion and details as provided in Appendix D.

## 6 Conclusion

In this study, we introduced a flexible "CF+X" safe reinforcement learning framework, integrating counterfactual learning with the "X" module consisting of adjustable safety and efficient RL components. Within this framework, we developed a novel algorithm called CFLight, addressing CF and safety concerns while smoothly integrating with existing RL methods for TSC. Our method was evaluated in the context of safe and efficient traffic management at intersections, showcasing an impressive 93.1\% reduction in collision rates compared to DQN while concurrently enhancing traffic efficiency. This work holds promise for broader applications in safe reinforcement learning, with potential implications for autonomous systems and robotics, offering a robust solution to enhance safety in complex decision-making scenarios.

## Acknowledgments

This work is supported by Fundamental and Interdisciplinary Disciplines Breakthrough Plan of the Ministry of Education of China (Grant No. JYB2025XDXM910), National Natural Science Foundation of China (Grant Nos. 42595590, 42595593), Talent Scientific Fund of Lanzhou University (Grant No. 561120208), and Supercomputing Center of Lanzhou University. G. Yu contributed to this work in a strictly personal capacity as an independent researcher. This research was conceptualized, executed, and completed prior to the implementation of Australia's 2025 policy updates regarding international collaborations. G. Yu did not receive any funding, compensation, in-kind assistance, or material support, directly or indirectly, from any grants (including the grants listed above) or from any other sources for this work. No institutional funds, resources, facilities, equipment, or work hours of his affiliation were utilized. This contribution falls outside the scope of his institutional employment and complies with applicable intellectual property regulations.

## References

[1] W. H. Organization et al., "Global status report on road safety 2018: Summary (no. who/nmh/nvi/18.20)," World Health Organization, 2018.
[2] FHWA, "Intersection safety," 2023, accessed on: August 1, 2023. [Online]. Available: https://highways.dot.gov/safety/intersection-safety/about
[3] B. Pishue, "2021 inrix global traffic scorecard," in INRIX (December 2021), 2021.
[4] E. Van der Pol and F. A. Oliehoek, "Coordinated deep reinforcement learners for traffic light control," Proceedings of Learning, Inference and Control of MultiAgent Systems (at NIPS 2016), 2016.
[5] C. Chen, H. Wei, N. Xu, G. Zheng, M. Yang, Y. Xiong, K. Xu, and Z. Li, "Toward a thousand lights: Decentralized deep reinforcement learning for large-scale traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, no. 04, 2020, pp. 3414-3421.
[6] L. Zhang, Q. Wu, J. Shen, L. Lü, B. Du, and J. Wu, "Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control," in Proceedings of the 39th International Conference on Machine Learning, vol. 162, 2022, pp. 26645-26 654.
[7] F. Rasheed, K.-L. A. Yau, and Y.-C. Low, "Deep reinforcement learning for traffic signal control under disturbances: A case study on sunway city, malaysia," Future Generation Computer Systems, vol. 109, pp. 431-445, 2020.
[8] Y. He, S. C. Payne, X. Yao, and R. Smallman, "Improving workplace safety by thinking about what might have been: A first look at the role of counterfactual thinking," Journal of Safety Research, vol. 72, pp. 153-164, 2020.
[9] Y. Gong, M. Abdel-Aty, J. Yuan, and Q. Cai, "Multi-objective reinforcement learning approach for improving safety at intersections with adaptive traffic signal control," Accident Analysis \& Prevention, vol. 144, p. 105655, 2020.
[10] W. Du, J. Ye, J. Gu, J. Li, H. Wei, and G. Wang, "Safelight: A reinforcement learning method toward collision-free traffic signal control," in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 37, no. 12, 2023, pp. 14801-14810.
[11] S. Verma, V. Boonsanong, M. Hoang, K. E. Hines, J. P. Dickerson, and C. Shah, "Counterfactual explanations and algorithmic recourses for machine learning: A review," 2022.
[12] C. Lu, B. Huang, K. Wang, J. M. Hernández-Lobato, K. Zhang, and B. Schölkopf, "Sample-efficient reinforcement learning via counterfactual-based data augmentation," arXiv preprint arXiv:2012.09092, 2020.
[13] J. Li, K. Kuang, B. Wang, F. Liu, L. Chen, F. Wu, and J. Xiao, "Shapley counterfactual credits for multi-agent reinforcement learning," in Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery \& Data Mining, 2021, pp. 934-942.
[14] D. B. Rubin, "Estimating causal effects of treatments in randomized and nonrandomized studies," Journal of Educational Psychology, vol. 66, no. 5, pp. 688-701, 1974.
[15] J. Pearl, Causality. Cambridge university press, 2009.
[16] M. C. F. Prosperi, Y. Guo, M. Sperrin, J. S. Koopman, J. S. Min, X. He, S. N. Rich, M. Wang, I. E. Buchan, and J. Bian, "Causal inference and counterfactual prediction in machine learning for actionable healthcare," Nat. Mach. Intell., vol. 2, no. 7, pp. 369-375, 2020. [Online]. Available: https://doi.org/10.1038/s42256-020-0197-y
[17] D. Xu, C. Ruan, E. Korpeoglu, S. Kumar, and K. Achan, "Adversarial counterfactual learning and evaluation for recommender system," vol. 33, 2020.
[18] Y. Narita, K. Okumura, A. Shimizu, and K. Yata, "Counterfactual learning with general data-generating policies," Proceedings of the AAAI Conference on Artificial Intelligence, vol. 37, no. 8, pp. 9286-9293, 2023.
[19] T. Mesnard, T. Weber, F. Viola, S. Thakoor, A. Saade, A. Harutyunyan, W. Dabney, T. Stepleton, N. Heess, A. Guez et al., "Counterfactual credit assignment in model-free reinforcement learning," arXiv preprint arXiv:2011.09464, 2020.
[20] T. Liu, J. McCalmon, T. Le, M. A. Rahman, D. Lee, and S. Alqahtani, "A novel policy-graph approach with natural language and counterfactual abstractions for explaining reinforcement learning agents," Autonomous Agents and Multi-Agent Systems, vol. 37, no. 2, p. 34, 2023.
[21] S. Gu, L. Yang, Y. Du, G. Chen, F. Walter, J. Wang, Y. Yang, and A. Knoll, "A review of safe reinforcement learning: Methods, theory and applications," 2023.
[22] J. Sun, T. Zhang, X. Xie, L. Ma, Y. Zheng, K. Chen, and Y. Liu, "Stealthy and efficient adversarial attacks against deep reinforcement learning," Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, pp. 5883-5891, 2020.
[23] P. Koonce, "Traffic signal timing manual. technical report," Kittelson \& Associates, Inc., Portland, OR, USA, Tech. Rep. FHWA-HOP-08-024, 2008.
[24] S.-B. Cools, C. Gershenson, and B. D'Hooghe, "Self-organizing traffic lights: A realistic simulation," in Advances in applied self-organizing systems. Springer, 2013, pp. 45-55.
[25] A. Oroojlooy, M. Nazari, D. Hajinezhad, and J. Silva, "Attendlight: Universal attention-based reinforcement learning model for traffic signal control," Advances in Neural Information Processing Systems, vol. 33, pp. 4079-4090, 2020.
[26] J. Jin, X. Ma, and I. Kosonen, "An intelligent control system for traffic lights with simulation-based evaluation," Control engineering practice, vol. 58, pp. 24-33, 2017.
[27] M. Guo, P. Wang, C.-Y. Chan, and S. Askary, "A reinforcement learning approach for intelligent traffic signal control at urban intersections," in 2019 IEEE Intelligent Transportation Systems Conference (ITSC). IEEE, 2019, pp. 4242-4247.
[28] H. Wei, N. Xu, H. Zhang, G. Zheng, X. Zang, C. Chen, W. Zhang, Y. Zhu, K. Xu, and Z. J. Li, "Colight: Learning network-level cooperation for traffic signal control," Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019.
[29] A. Jaiswal, W. AbdAlmageed, Y. Wu, and P. Natarajan, "Bidirectional conditional generative adversarial networks," in Computer Vision-ACCV 2018: 14th Asian Conference on Computer Vision, Perth, Australia, December 2-6, 2018, Revised Selected Papers, Part III 14. Springer, 2019, pp. 216-232.
[30] D. Krajzewicz, J. Erdmann, M. Behrisch, and L. Bieker, "Recent development and applications of sumo-simulation of urban mobility," International journal on advances in systems and measurements, vol. 5, no. 3\&4, 2012.
[31] X. Liang, X. Du, G. Wang, and Z. Han, "A deep reinforcement learning network for traffic light cycle control," IEEE Transactions on Vehicular Technology, vol. 68, no. 2, pp. 1243-1253, 2019.
[32] H. Mei, X. Lei, L. Da, B. Shi, and H. Wei, "Libsignal: An open library for traffic signal control," arXiv preprint arXiv:2211.10649, 2022.
[33] M. A. Khamis and W. Gomaa, "Adaptive multi-objective reinforcement learning with hybrid exploration for traffic signal control based on cooperative multi-agent framework," Engineering Applications of Artificial Intelligence, vol. 29, pp. 134-151, 2014.
[34] J. Achiam, D. Held, A. Tamar, and P. Abbeel, "Constrained policy optimization," in Proceedings of the International Conference on Machine Learning (ICML), 2017.
[35] J. Ault and G. Sharon, "Reinforcement learning benchmarks for traffic signal control," in Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 1), 2021.
[36] Q. Wu, M. Li, J. Shen, L. Lü, B. Du, and K. Zhang, "Transformerlight: A novel sequence modeling based traffic signaling mechanism via gated transformer," in Proceedings of the 29th ACM SIGKDD conference on knowledge discovery and data mining, 2023, pp. 2639-2647.
[37] M. Li, J. Wang, B. Du, J. Shen, and Q. Wu, "Fuzzylight: A robust two-stage fuzzy approach for traffic signal control works in real cities," arXiv preprint arXiv:2501.15820, 2025.
[38] M. Li, J. Wang, G. Yu, X. Wang, Q. Chen, W. Ni, L. Li, and H. Peng, "Robustlight: Improving robustness via diffusion reinforcement learning for traffic signal control," in Forty-second International Conference on Machine Learning.
[39] A. R. Zamir, A. Sax, W. Shen, L. J. Guibas, J. Malik, and S. Savarese, "Taskonomy: Disentangling task transfer learning," in Proceedings of the IEEE conference on computer vision and pattern recognition, 2018, pp. 3712-3722.

## A Detailed Algorithm

In this section we describe the other algorithms implemented by our CF+"X" framework and we describe the SCM training and inferece time.

## A. 1 SCM Training Detail

In our experiments training the SCM, we utilized NVIDIA A100 GPUs to ensure robust computational performance. To stabilize the quality of data generation, we updated the generator and encoder five times for each discriminator update. To address gradient saturation issues, we assigned a fake label of 0.1 and a real label of 0.9 , which provided more consistent gradient signals from the discriminator during early training phases, thereby enhancing the generator's learning efficiency. Furthermore, we conducted both training and inference experiments to assess the computational time impact of SCM. Using a buffer size of 20,000 and collision data ratios of 10\%, 20\%, 30\%, and 40\%, we trained the SCM model for 500 epochs. The corresponding training time is 17.92 s and inference times are summarized in the Table 5.

It can be observed that the generation time increases with the rise in the amount of collision data. However, the time for a single data generation is 0.27 seconds, meeting real-time requirements.

Table 5: Generation Performance for Different Collision Ratios
| Collision Ratio (\%) | Generation Time (s) | Generated Data Quantity |
| :--- | :--- | :--- |
| 10.0 | 0.79 | 2000 |
| 20.0 | 1.15 | 4000 |
| 30.0 | 1.67 | 6000 |
| 40.0 | 2.32 | 8000 |


## A. 2 CFLight-Loss and CFLight-Q

We introduce the other four CFLight methods, as listed below:
CFLight-Loss: We extend the SafeLight method [10] called CFLight-Loss. The safe component is integrated into the loss function, effectively transforming the learning process into a multi-task method. In multi-task learning, the model is trained to minimize a loss function that encompasses various objectives, each represented by a specific parameter vector, denoted as $\lambda$. These optimizing tasks may differ in their significance and priority [39]. To balance the different optimizing tasks, one adopts simple average or weighted sum techniques. By using these methods, the overall loss function $L(., ., \lambda)$ is represented as a sum of individual task losses, such as $L(., ., \lambda)=\sum_{i} \lambda_{i} * L^{i}(.,$.$) . In our case, we extend this principle and$ incorporate an additional optimizing task, specifically minimizing collisions, into the existing RL model. The resulting loss function is modified as follows:

$$
\begin{gathered}
\mathcal{J}=c_{1} \sum_{s} \mathcal{P}(s)\left[Q_{\text {target }}(s, a)-Q(s, a ; \theta)\right]^{2}+c_{2} \Delta \\
\Delta= \begin{cases}\mathcal{D}_{\mathrm{KL}}\left(A_{A C}\left(\pi_{H}(s)\right) \| A_{A C}(s, a ; \theta)\right), & \text { if Real World } \\
\mathcal{D}_{\mathrm{KL}}\left(A_{\mathrm{AC}}\left(\pi_{H}(s)\right) \| A_{\mathrm{CF}}\left(s, a_{\mathrm{cf}} ; \theta\right)\right), & \text { if Counterfactual World }\end{cases}
\end{gathered}
$$

By introducing the collision-minimization and CF task into the loss function, our RL model gains the ability to focus on both the original objectives and the safe aspect, ensuring a comprehensive learning process that accounts for multiple optimization objectives simultaneously, $c_{1}=0.5, c_{2}=0.5$.

CFLight-Q: We extend Synthetic Value (Syn-Q) [9] called CFLightQ. To obtain a synthetic Q function, the linearly weighted sum of Q-values for the three objectives is used, as shown in Equation 18.

$$
\begin{array}{r}
Q(s, a)=b_{1} \frac{Q_{E f f e}(s, a)-Q_{E f f e, \text { min }}(s, a)}{Q_{E f f e, \text { max }}(s, a)-Q_{E f f e, \text { min }}(s, a)}+ \\
b_{2} \frac{\operatorname{Safe}_{v}(s, a)-\operatorname{Safe}_{v, \text { min }}(s, a)}{\operatorname{Safe}_{v, \text { max }}(s, a)-\operatorname{Safe}_{v, \text { min }}(s, a)}+ \\
b_{c f} \frac{Q_{c f}(s, a)-Q_{c f, \text { min }}(s, a)}{Q_{c f, \text { max }}(s, a)-Q_{c f, \text { min }}(s, a)}
\end{array}
$$

Where $Q(s, a)$ is the synthesized Q-function to control the generation of the next action, $Q_{\text {Effe }}$ determines the q value of the efficient component, $\operatorname{Safe}_{v}$ and $Q_{c f}$ determines safety, they are normalized using max-min values, respectively, and the weights $b_{1}=0.5, b_{2}=0.5, b_{c f}=0.5$ denote importance. Reward is divided into waiting time $r$, number of collisions $S a f e_{r}$ and CF reward $r_{c f}$.

## B Hyperparameter

Detailed parameter settings are given in Table 8. It contains the SUMO simulator, the TSC hyperparameters and the SCM model hyperparameters.

![](https://cdn.mathpix.com/cropped/b9b64275-0dca-488c-af63-52b34b933f32-11.jpg?height=829&width=851&top_left_y=284&top_left_x=1100)
Figure 10: In the upper figure, the first one is the synthetic dataset, and the second one is Cologne 1. In the lower figure, the first one is Cologne 3, and the second one is Cologne 8.

Table 6: Network structures of $\operatorname{SCM} \mathcal{M}$
|  | Hidden Layers | Neurons Per Layer |
| :--- | :--- | :--- |
| Generator $\mathcal{M}_{1}$ | 3 | 600 → 600 → 3600 |
| Generator $\mathcal{M}_{2}$ | 3 | 600 → 600 → 2 |
| Encoder | 3 | 600 → 600 → 7203 |
| Discriminator | 3 | 600 → 600 → 1 |


## C More Experiments Detail

In this section, we describe the network structure, datasets and compared methods.

## C. 1 Network Structure

We describe the network structures of the TSC network and the SCM network. The TSC network uses the same architecture as SafeLight and IPPO. The SCM network employs linear hidden layers with ReLU activation functions and uses a Sigmoid activation function for the final layer of the Discriminator, detailed in Table 6.

## C. 2 Datasets

We experiment with a synthetic intersection [31] and a real-world intersection [32].

Synthetic: The synthetic intersection comprises four methods and twelve one-way vehicular movements with synthetic traffic flow adopted into SUMO and Figure 10).

Real-world: The real-world dataset is derived from the Cologne, Germany intersection, incorporating real traffic patterns into the SUMO environment. This intersection features 8 approaching lanes.

Table 7: Comparison of CFLight-R, CFLight-Loss, and CFLight-Q Methods
| Aspect | CFLight-R | CFLight-Loss | CFLight-Q |
| :--- | :--- | :--- | :--- |
| Components | CF $_{r}+$ Safe $_{r}+$ Effe $_{r}$ | $C F_{l}+$ Safe $_{l}+$ Effe $_{r}$ | $C F_{q}+$ Safe $_{r}+E f f e_{r}$ |
| Advantages | High safety: fewer collisions than baselines. <br> Balances safety and efficiency, Pareto optimal. <br> Reward modification optimizes both objectives. | Uses SCM for action advantages, less reliant on experts. <br> Single model optimizes dual objectives. <br> Flexible for safety constraints. | High interpretability via Q-value optimization. <br> Q-value estimation enables automation vs. Safe-Act. <br> Near-zero collision rates. |
| Disadvantages | Higher delay vs. non-CF methods. <br> Complex due to counterfactual trajectories. | Prioritizes safety, lower efficiency. <br> Sensitive to hyperparameters. <br> Limited experimental data. | Relies on Q-network convergence. <br> Efficiency trade-off in high-delay cases. <br> Complex Q-network integration. |


Table 8: Hyperparameters
| Hyperparameter type | Hyperparameter name | Setting |
| :--- | :--- | :--- |
| SUMO hyperparameter | jmIgnoreJunctionFoeProb | 0.4 |
|  | speedDev | 0.1 |
|  | length | 4.3 |
|  | minGap | 1 |
|  | collision.mingap-factor | 1 |
|  | collision.check-junctions | true |
|  | collision.action | teleport |
|  | ignore-accidents | false |
|  | collision.stoptime | 1 |
|  | step-length | 0.5 |
| GAN hyperparameter | generator_learning_rate | 0.0004 |
|  | encoder_learning_rate | 0.0004 |
|  | discriminator_learning_rate | 0.003 |
|  | optimizer | AdamW |
|  | batch_size | 128 |
|  | epochs | 500 |
|  | loss function | BCE,MSE,CrossEntropy |
|  | $\lambda$ | 1 |
|  | $\beta$ | 1 |
|  | $u \operatorname{dim}$ | 4 |
| TSC RL agent training hyperparameter | discount $(\gamma)$ | 0.99 |
|  | learning rate | 0.0003 |
|  | action dim | 10 |
|  | target critic $(\tau)$ | 0.001 |
|  | buffer capacity | 12000 |
|  | epochs | 800 |
|  | batch_size | 128 |
|  | learning_rate | 0.001 |
|  | target update time | 4 |
|  | hidden size | 64 |
|  | loss function | MSE |
|  | optimizer | Adam |
|  | $w_{1}, w_{2}$ | 0.5,0.5 |
|  | trainGap | 50 |


In both cases, the SUMO simulation environment assumes accurate vehicle detection, consistent deceleration rates (modifiable as needed), and permitted left turns within the timing plan.

## D More Discussion

(1) Why are compositional Q-values necessary if CFLight-R already performs well? CFLight-Q enhances interpretability by optimizing Q-values with CF scenarios, while CFLight-R relies on reward shaping.
(2) Do there have theoretical analysis of CFLight-Loss? The efficacy of CFLight-Loss is grounded in the convergence of the Q-learning algorithm to the optimal action-value function $Q^{*}(s, a)$, as discussed in the Bellman-based formulation. The distributional distance between the action taken in the real world and the counterfactual safe alternative is captured by:

$$
C F_{l}=D_{K L}\left(A_{A C}\left(\pi_{H}(s)\right) \| A_{C F}\left(s, a_{c f} ; \theta\right)\right),
$$

where $A_{A C}\left(\pi_{H}(s)\right)$ denotes the advantage distribution associated with real-world unsafe actions (e.g., collisions), and $A_{C F}\left(s, a_{c f} ; \theta\right)=$ $Q\left(s, a_{c f} ; \theta\right)-V(s)$ represents the counterfactual advantage distribution.

Since $Q(s, a ; \theta)$ is obtained through temporal difference updates based on the Bellman equation, its convergence to $Q^{*}(s, a)$ is guaranteed under standard Q-learning conditions:

(1) The state and action spaces are discrete and finite, as the traffic state is quantized into threshold-based bins.
(2) All relevant $(s, a)$ pairs, including those arising from real and counterfactual evaluations, are sufficiently sampled.
(3) The learning rate $\alpha$ decays appropriately, and the discount factor $\gamma$ remains within (0, 1).

Therefore, as the underlying $Q(s, a ; \theta)$ converges to $Q^{*}(s, a)$, the CF advantage $A_{C F}$ becomes a reliable estimate of potential safety under alternative actions. The KL divergence $D_{K L}(\cdot \| \cdot)$ between $A_{A C}$ and $A_{C F}$ thus quantifies the safety gap and is grounded in convergent Q-values.
(3) Since training uses a simulation, could CF trajectories be generated by querying the traffic simulator directly, avoiding SCM learning? While it is indeed possible to generate CF trajectories directly by querying the traffic simulator during training, our use of the SCM serves a different purpose. The SCM is designed to approximate the dynamics of the real world, enabling CF inference under real-world constraints where direct access to a simulator is not feasible. In other words, the SCM allows us to predict how the system would have evolved under alternative actions in the real world, beyond the simulation environment.


[^0]:    ${ }^{1}$ https://github.com/AdvancedAI-ComplexSystem/SmartCity/tree/main/CFLight

