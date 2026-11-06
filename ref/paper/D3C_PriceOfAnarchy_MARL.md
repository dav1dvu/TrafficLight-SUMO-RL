# D3C: Reducing the Price of Anarchy in Multi-Agent Learning 

Ian Gemp<br>DeepMind<br>London, United Kingdom<br>imgemp@deepmind.com

Kevin R. McKee<br>DeepMind<br>London, United Kingdom<br>kevinrmckee@deepmind.com

Richard Everett<br>DeepMind<br>London, United Kingdom<br>reverett@deepmind.com

Edgar Duéñez-Guzmán<br>DeepMind<br>London, United Kingdom<br>duenez@deepmind.com

Yoram Bachrach<br>DeepMind<br>London, United Kingdom yorambac@deepmind.com

David Balduzzi<br>XTX Markets<br>London, United Kingdom<br>dbalduzzi@gmail.com

Andrea Tacchetti<br>DeepMind<br>London, United Kingdom atacchet@deepmind.com


#### Abstract

In multiagent systems, the complex interaction of fixed incentives can lead agents to outcomes that are poor (inefficient) not only for the group, but also for each individual. Price of anarchy is a technical, game-theoretic definition that quantifies the inefficiency arising in these scenarios-it compares the welfare that can be achieved through perfect coordination against that achieved by self-interested agents at a Nash equilibrium. We derive a differentiable, upper bound on a price of anarchy that agents can cheaply estimate during learning. Equipped with this estimator, agents can adjust their incentives in a way that improves the efficiency incurred at a Nash equilibrium. Agents do so by learning to mix their reward (equiv. negative loss) with that of other agents by following the gradient of our derived upper bound. We refer to this approach as D3C. In the case where agent incentives are differentiable, D3C resembles the celebrated Win-Stay, Lose-Shift strategy from behavioral game theory, thereby establishing a connection between the global goal of maximum welfare and an established agent-centric learning rule. In the non-differentiable setting, as is common in multiagent reinforcement learning, we show the upper bound can be reduced via evolutionary strategies, until a compromise is reached in a distributed fashion. We demonstrate that D3C improves outcomes for each agent and the group as a whole on several social dilemmas including a traffic network exhibiting Braess's paradox, a prisoner's dilemma, and several multiagent domains.


## KEYWORDS

Price of Anarchy; Nash; Reward Sharing; Win-Stay Lose-Shift; Collective Intelligence; Multiagent Reinforcement Learning

ACM Reference Format:
Ian Gemp, Kevin R. McKee, Richard Everett, Edgar Duéñez-Guzmán, Yoram Bachrach, David Balduzzi, and Andrea Tacchetti. 2022. D3C: Reducing the Price of Anarchy in Multi-Agent Learning. In Proc. of the 21st International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2022), Online, May 9-13, 2022, IFAAMAS, 27 pages.

[^0]
## 1 INTRODUCTION

We consider a setting consisting of many interacting artificially intelligent agents, each with specific individual incentives. It is well known that the interactions between individual agent goals can lead to inefficiencies at the group level, for example, in environments exhibiting social dilemmas [8, 20, 27]. In order to resolve these fundamental inefficiencies, agents must reach a compromise.

Any arbitration mechanism with a central coordinator ${ }^{1}$ faces challenges when scaling to large populations. The coordinator's task becomes intractable as it must both query preferences from a larger population and make decisions accounting for the exponential growth of agent interactions. If agents are permitted to modify their incentives over time, the coordinator must collect all this information again, exacerbating the computational burden. In addition, a central coordinator represents a single point of failure for the system whereas successful multiagent systems identified in nature (e.g., market economies, ant colonies, etc.) are often robust to node failures [13]. Therefore, we focus on decentralized approaches.

Design Criteria: The celebrated Myerson-Satterthwaite theorem [3, 18, 34, 49] states that no mechanism can simultaneously achieve optimal efficiency (welfare-maximizing behavior), budgetbalance (no taxing agents, burning side-payments, or hallucinating rewards), appeal to rational individuals (individuals want to opt-in to the mechanism), and be incentive compatible (resulting behavior is a Nash equilibrium). While this impossibility result precludes a mechanism that satisfies the above criteria perfectly, it says nothing about a mechanism that satisfies them approximately, which is our aim here. In addition, the mechanism should be decentralized, extensible to large populations, and adapt to learning agents with evolving incentives in possibly non-stationary environments.

Design: We formulate compromise as agents mixing their incentives (rewards or losses) with others. In other words, an agent may become incentivized to minimize a mixture of their loss and other agents' losses. We design a decentralized meta-algorithm that allows agents to search over the space of these possible mixtures.

[^1]We model the problem of efficiency using price of anarchy. The price of anarchy, $\rho \in[1, \infty)$, is a measure of inefficiency from algorithmic game theory with lower values indicating more efficient games [37]. Forcing agents to minimize a group (average) loss with a single local minimum results in a "game" with $\rho=1$. Note that any optimal group loss solution is also Pareto-efficient. Computing the price of anarchy of a game is intractable in general. Instead, we derive a differentiable upper bound on the price of anarchy that agents can optimize incrementally over time. Differentiability of the bound makes it easy to pair the proposed mechanism with, for example, deep learning agents that optimize via gradient descent [28,40]. Budget balance is achieved exactly by placing constraints on the allowable mixtures of losses. We appeal to individual rationality in three ways. One, we initialize all agents to optimize only their own losses. Two, we include penalties for agents that deviate from this state and mix their losses with others. Three, we show empirically on several domains that opting into the proposed mechanism results in better individual outcomes. We also provide specific, albeit narrow, conditions under which agents may achieve a Nash equilibrium, i.e. the mechanism is incentive compatible, and demonstrate the agents achieving a Nash equilibrium under our proposed mechanism in a traffic network problem. Note that budget-balance is the only property we guarantee is satisfied in absolute terms. All other properties are appealed to either indirectly via design choices (e.g., minimizing $\rho$ ) or post-hoc analysis.

Our Contribution: We propose a differentiable, local estimator of game inefficiency, as measured by price of anarchy. We then present two instantiations of a single decentralized metaalgorithm, one 1st order (gradient-feedback) and one 0th order (bandit-feedback), that reduce this inefficiency. This meta-algorithm is general and can be applied to any group of individual agent learning algorithms. In contrast to the centralized training, decentralized execution framework popular in multiagent reinforcement learning (MARL), we demonstrate the success of our meta-algorithm in a more challenging online setting (decentralized training, decentralized execution) on a range of games and MARL domains.

This paper focuses on how to enable a group of agents to respond to an unknown environment and minimize overall inefficiency. Agents with distinct losses may find their incentives well aligned to the given task, however, they may instead encounter a social dilemma (§3). We also show that our approach leads to sensible behavior in scenarios where agents may need to sacrifice team reward to save an individual (Appx. F.6) or need to form parties and vote on a new team direction (Appx. F.5). Ideally, one metaalgorithm would allow a multiagent system to perform sufficiently well in all these scenarios. The approach we propose, D3C (§2), represents a holistic effort to design such a meta-algorithm. ${ }^{2}$

## 2 DYNAMICALLY CHANGING THE GAME

In our approach, agents may consider slight re-definitions of their original losses, thereby changing the definition of the original game. Critically, this is done in a way that conserves the original sum of losses (budget-balanced) so that the original group loss can still be

[^2]measured. In this section, we derive our approach to minimizing the price of anarchy in several steps. First we formulate minimizing the price of anarchy via compromise as an optimization problem. Second we specifically consider compromise as the linear mixing of agent incentives. Next, we define a local price of anarchy and derive an upper bound that agents can differentiate. Then, we decompose this bound into a set of differentiable objectives, one for each agent. Finally, we develop a gradient estimator to minimize the agent objectives in settings with bandit feedback (e.g., RL) that enables scalable decentralization.

### 2.1 Notation and Transformed Losses

Let agent $i$ 's loss be $f_{i}(\boldsymbol{x}): \boldsymbol{x} \in \mathcal{X} \rightarrow \mathbb{R}$ where $\boldsymbol{x}$ is the joint strategy of all agents. Let $f_{i}^{A}(\boldsymbol{x})$ denote agent $i$ 's transformed loss which mixes losses among agents. Let $\boldsymbol{f}(\boldsymbol{x})=\left[f_{1}(\boldsymbol{x}), \ldots, f_{n}(\boldsymbol{x})\right]^{\top}$ and $\boldsymbol{f}^{A}(\boldsymbol{x})=\left[f_{1}^{A}(\boldsymbol{x}), \ldots, f_{n}^{A}(\boldsymbol{x})\right]^{\top}$ where $n \in \mathbb{Z}$ denotes the number of agents. In general, we require $f_{i}^{A}(\boldsymbol{x})>0$ and $\sum_{i} f_{i}^{A}(\boldsymbol{x})=\sum_{i} f_{i}(\boldsymbol{x})$ so that total loss is conserved ${ }^{3}$. Under these constraints, the agents will simply explore the space of possible non-negative group loss decompositions. We consider transformations of the form $\boldsymbol{f}^{A}(\boldsymbol{x})=$ $A^{\top} \boldsymbol{f}(\boldsymbol{x})$ (note the tranpose) where each agent $i$ controls row $i$ of $A$ with each row constrained to the simplex, i.e. $A_{i} \in \Delta^{n-1}$. For example, agent 1's loss is mixed according to the first column of $A$ which may not sum to 1, and not the first row, which it controls:

$$
f_{1}^{A}(\boldsymbol{x})=\langle\overbrace{[0.9,0.3,0.5]}^{\left[A_{11}, A_{21}, A_{31}\right]},\left[f_{1}(\boldsymbol{x}), f_{2}(\boldsymbol{x}), f_{3}(\boldsymbol{x})\right]\rangle .
$$

Lastly, $[a ; b]=\left[a^{\top}, b^{\top}\right]^{\top}$ signifies row stacking of vectors, and $\mathcal{X}^{*}$ denotes the set of Nash equilibria.

### 2.2 Price of Anarchy

Nisan et al. [37] define price of anarchy as the worst value of an equilibrium divided by the best value in the game. Here, value means sum of player losses, best means lowest, and Nash is the chosen equilibrium concept. It is well known that Nash can be arbitrarily bad from both an individual agent and group perspective; Appx. B presents a simple example and demonstrates how opponent shaping [16, 29] is not a balm for these issues. With the above notation, the price of anarchy is defined as

$$
\rho_{\mathcal{X}}\left(f^{A}\right) \stackrel{\text { def }}{=} \frac{\max \mathcal{X}^{*} \sum_{i} f_{i}^{A}\left(x^{*}\right)}{\min _{\mathcal{X}} \sum_{i} f_{i}^{A}(x)} \geq 1 .
$$

Note that computing the price of anarchy precisely requires solving for both the optimal welfare and the worst case Nash equilibrium. We explain how we circumvent this issue with a local approximation in §2.4.

### 2.3 Compromise as an Optimization Problem

Given a game, we want to minimize the price of anarchy by perturbing the original agent losses:

$$
\min _{\substack{f^{\prime}=\psi_{A}(f) \\ 1^{\top} f^{\prime}=1^{\top} f}} \rho_{\mathcal{X}}\left(f^{\prime}\right)+v \mathcal{D}\left(f, f^{\prime}\right)
$$

[^3]where $f$ and $f^{\prime}=\psi_{A}(f)$ denote the vectors of original and perturbed losses respectively, $\psi_{A}: \mathbb{R}^{n} \rightarrow \mathbb{R}^{n}$ is parameterized by weights $A, v$ is a regularization hyperparameter, and $\mathcal{D}$ penalizes deviation of the perturbed losses from the originals or represents constraints through an indicator function. To ensure minimizing the price of anarchy of the perturbed game improves on the original, we incorporate the constraint that the sum of perturbed losses equals the sum of original losses, $\mathbf{1}^{\top} \boldsymbol{f}^{\prime}=\mathbf{1}^{\top} \boldsymbol{f}$. We refer to this approach as $\rho$-minimization.

Our agents reconstruct their losses using the losses of all other agents as a basis. For simplicity, we consider linear transformations of their loss functions, although the theoretical bounds hereafter are independent of this simplification. We also restrict ourselves to convex combinations so that agents do not learn incentives that are directly adverse to other agents. The problem can now be reformulated. Let $\psi_{A}(f)=A^{\top} f$ and $\mathcal{D}\left(f, f^{\prime}\right)=\sum_{i} \mathcal{D}_{K L}\left(\boldsymbol{e}_{i} \| A_{i}\right)$ where $A \in \mathbb{R}^{n \times n}$ is a right stochastic matrix (rows are non-negative and sum to 1 ), $\boldsymbol{e}_{i} \in \mathbb{R}^{n}$ is a unit vector with a 1 at index $i$, and $\mathcal{D}_{K L}$ denotes the Kullback-Liebler divergence.

### 2.4 A Local Price of Anarchy

The price of anarchy, $\rho \geq 1$, is defined over the joint strategy space of all players. Computing it is intractable for general games. However, many agents learn via gradient-based training, and so only observe the portion of the strategy space explored by their learning trajectory. Hence, we imbue our agents with the ability to locally estimate the price of anarchy along this trajectory.

Definition 1 (Local Price of Anarchy). Define

$$
\rho_{\boldsymbol{x}}\left(\boldsymbol{f}^{A}, \Delta t\right)=\frac{\max _{\mathcal{X}_{\tau}^{*}} \sum_{i} f_{i}^{A}\left(\boldsymbol{x}^{*}\right)}{\min _{\tau \in[0, \Delta t]} \sum_{i} f_{i}^{A}(\boldsymbol{x}-\tau F(\boldsymbol{x}))} \geq 1
$$

where $F(\boldsymbol{x})=\left[\nabla_{x_{1}} f_{1}^{A}(\boldsymbol{x}) ; \ldots ; \nabla_{x_{n}} f_{n}^{A}(\boldsymbol{x})\right], \Delta t$ is a small step size, $f_{i}^{A}$ is assumed positive $\forall i$, and $\mathcal{X}_{\tau}$ denotes the set of equilibria of the game when constrained to the line.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-03.jpg?height=204&width=490&top_left_y=1684&top_left_x=359)
Figure 1: Agents estimate the price of anarchy assuming the joint strategy space, $\mathcal{X}$, of the game is restricted to a local linear region, $\mathcal{X}_{\tau}$, extending from the currently learned joint strategy, $x_{t}$, to the next, $x_{t+1} . \rho_{\mathcal{X}}$ and $\rho_{x}$ denote the global and local price of anarchy.

To obtain bounds, we leverage theoretical results on smooth games, summarized as a class of games where "the externality imposed on any one player by the others is bounded" [46]. We assume a Lipschitz property on all $f_{i}^{A}(\boldsymbol{x})$ (details in Theorem 1), which allows us to appeal to this class of games. The bound in equation 7 is tight for some games. Proofs can be found in Appx. D.

For convenience, we repeat the core definition and lemma put forth by Roughgarden [46] here.

Definition 2 (Smooth Game). A game is $(\lambda, \mu)$-smooth [46] if:

$$
\sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right) \leq \lambda \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}\right)+\mu \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)
$$

for all $x, x^{\prime} \in \mathcal{X}$ where $\lambda>0, \mu<1 . x_{-i}$ denotes all player $j \neq i$ strategies and $\sum_{i} f_{i}^{A}(\boldsymbol{x})$ is assumed to be non-negative for any $\boldsymbol{x} \in \mathcal{X}$.

The last condition is needed for the price of anarchy, a ratio of welfares, to be meaningful as a positive measure of inefficiency.

Lemma 1 (Smooth Games Imply a Bound on Price of Anarchy). The price of anarchy is bounded above by a ratio of the coefficients that satisfy the smooth game definition [46]:

$$
1 \leq \rho_{\mathcal{X}}\left(f^{A}\right) \leq \inf _{\lambda>0, \mu<1}\left[\frac{\lambda}{1-\mu}\right] .
$$

Theorem 1 (Local Utilitarian Price of Anarchy). Assuming each agent's loss is positive and its loss gradient is Lipschitz, there exists a learning rate $\Delta t>0$ sufficiently small such that, to $\mathcal{O}\left(\Delta t^{2}\right)$, the local utilitarian price of anarchy of the game, $\rho_{\boldsymbol{x}}\left(f^{A}, \Delta t\right)$, is upper bounded by

$$
\max _{i}\left\{1+\Delta t \operatorname{ReLU}\left(\frac{d}{d t} \log \left(f_{i}^{A}(\boldsymbol{x})\right)+\frac{\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})\right\|^{2}}{\bar{\mu} f_{i}^{A}(\boldsymbol{x})}\right)\right\}
$$

where $i$ indexes each agent, $\bar{\mu} \in \mathbb{R}_{\geq 0}$ is a user-defined upper bound on the true $\mu \operatorname{ReLU}(z) \stackrel{\text { def }}{=} \max (z, 0)$, and Lipschitz implies there exists a $\beta_{i}$ such that $\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})-\nabla_{y_{i}} f_{i}^{A}(\boldsymbol{y})\right\| \leq \beta_{i}\|\boldsymbol{x}-\boldsymbol{y}\| \forall \boldsymbol{x}, \boldsymbol{y}, A$.

Proof Sketch: For a small enough region (grayed in Figure 1), we can approximate each agent's loss function with its Taylor series expansion. By rewriting all losses in the smoothness constraint (equation 5) in terms of expansions about $x$ or $x^{\prime}$, i.e., quantities we can measure before and after a joint gradient step, we can proceed to define the smoothness constraint with $\mu$ and $\lambda$ in terms of measurable quantities. The smoothness constraint is formulated as a sum over the $n$ agents, but we can decompose this constraint into $n$ individual constraints with their own $\mu_{i}$ 's and $\lambda_{i}$ 's. If each agent can ensure local individual smoothness, which is possible for a small enough region, we show this is sufficient to satisfy the original local smoothness condition with $\mu=\max _{i}\left\{\mu_{i}\right\}$ and $\lambda=\max _{i}\left\{\lambda_{i}\right\}$. Each agent can further estimate their own individual price of anarchy, $\rho_{i}$, via equation 6 which reduces to a tractable two dimensional constrained optimization problem with a closed form solution. We further show that we can upper bound the local price of anarchy for the group (equation 4) with the max of these individual estimates. Finally, using another expansion along with the log-trick famous from the policy gradient theorem, we recover the final result presented in Theorem 1 below. The Lipschitz assumption exists simply to ensure the series approximations are sufficiently accurate for a small enough region. The full proof is in Appx. D.

Recall that this work focuses on price of anarchy defined using total loss as the value of the game. This is a utilitarian objective. We also derive an upper bound on the local egalitarian price of anarchy where value is defined as the max loss over all agents (replace $\sum_{i}$ with max ${ }_{i}$ in equation 4; see Appx. D.2), possibly of independent interest.

Theorem 2. Given $n$ positive losses, $f_{i}^{A}(\boldsymbol{x}), i \in\{1, \ldots, n\}$, with $\beta_{i}$-Lipschitz gradients there exists a $\Delta t>0$ sufficiently small such
that, to $\mathcal{O}\left(\Delta t^{2}\right)$, the local egalitarian price of anarchy of the game is upper bounded by

$$
\rho_{e} \leq 1+\Delta t \operatorname{ReLU}\left(\frac{d}{d t} \log \left(\max _{i}\left\{f_{i}^{A}(\boldsymbol{x})\right\}\right)+\frac{\sum_{i=1}^{n}\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})\right\|^{2}}{\bar{\mu} \max _{i}\left\{f_{i}^{A}(\boldsymbol{x})\right\}}\right) .
$$

### 2.5 Decentralized Learning of the Loss Mixture Matrix $A$

Minimizing equation 3 w.r.t. $A$ can become intractable if $n$ is large. Moreover, if solving for $A$ at each step is the responsibility of a central authority, the system is vulnerable to this authority failing. A distributed solution is therefore appealing, and the local price of anarchy bound admits a natural relaxation that decomposes over agents $\left(\max _{i} z_{i} \leq \sum_{i} z_{i}\right.$ for $\left.z_{i} \geq 0\right)$. Equation 3 then factorizes as

$$
\min _{A_{i} \in \Delta^{n-1}} \rho_{i}+v \mathcal{D}_{K L}\left(\boldsymbol{e}_{i} \| A_{i}\right)
$$

where $\rho_{i}=1+\Delta t \operatorname{ReLU}\left(\frac{d}{d t} \log \left(f_{i}^{A}(\boldsymbol{x})\right)+\frac{\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})\right\|^{2}}{f_{i}^{A}(\boldsymbol{x}) \bar{\mu}}\right)$. Local price of anarchy is subdifferentiable w.r.t. each $A_{i}$ with gradient

$$
\nabla_{A_{i}} \rho_{i} \propto \nabla_{A_{i}} \operatorname{ReLU}\left(\frac{d}{d t} \log \left(f_{i}^{A}(x)\right)+\frac{\left\|\nabla_{x_{i}} f_{i}^{A}(x)\right\|^{2}}{f_{i}^{A}(x) \bar{\mu}}\right) .
$$

The log appears due to price of anarchy being defined as the worst case Nash total loss divided by the minimal total loss. We propose the following modified learning rule for a hypothetical price of anarchy which is defined as a difference and accepts negative loss: $A_{i} \leftarrow A_{i}-\eta_{A} \tilde{\nabla}_{A_{i}}\left(\rho_{i}+v \mathcal{D}_{K L}\right)$ where $\eta_{A}$ is a learning rate and

$$
\tilde{\nabla}_{A_{i}} \rho_{i}=\nabla_{A_{i}} \operatorname{ReLU}\left(\frac{d}{d t} f_{i}^{A}(x)+\epsilon\right) .[\epsilon \text { is a hyperparameter. }]
$$

The update direction in (11) is proportional to $\nabla_{A_{i}} \rho_{i}$ asymptotically for large $f_{i}^{A}$; see Appx. D.1.1 for further discussion. Each agent $i$ updates $x_{i}$ and $A_{i}$ simultaneously using $\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})$ and $\tilde{\nabla}_{A_{i}}\left(\rho_{i}+\right.$ $v \mathcal{D}_{K L}$ ).

Improve-Stay, Suffer-Shift-Win-Stay, Lose-Shift (WSLS) [44] is a strategy shown to outperform Tit-for-Tat [42] in an iterated prisoner's dilemma [24, 38]. It was also shown to be psychologically plausible [55] in research on human play. The D3C update direction, $\nabla_{A_{i}} \rho_{i}$, encodes the rule: if the loss is decreasing, maintain the mixing weights, otherwise, change them. We can interpret this rule as a generalization of WSLS to learning (derivatives) rather than outcomes (losses). Therefore, we have shown that a sensible, agentcentric learning rule (WSLS) can be derived from minimization of the global, game theoretic concept price of anarchy by simply a) restricting agents' strategy spaces to be local to their learning trajectory, a form of bounded rationality, and b) having the agents consider improvements (derivatives) instead of direct outcomes. Furthermore, the fact that a lower price of anarchy entails a higher welfare at a Nash equilibrium means this style of WSLS is ultimately compatible with achieving high performance for the entire system.

Note that the trival solution of minimizing average group loss coincides with $A_{i j}=\frac{1}{n}$ for all $i, j$. If the agent strategies converge to a social optimum, this is a fixed point in the augmented strategy space $(x, A)$. This can be seen by noting that 1) convergence to an optimum implies $\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})=0$ and 2) convergence alone implies $\frac{d f_{i}}{d t}=0$ for all agents so $\nabla A_{i}=0$ by equation 11 assuming $\epsilon=0$.

### 2.6 Decentralized Learning \& Extending to Reinforcement Learning

The time derivative of each agent's loss, $\frac{d}{d t} f_{i}^{A}(x)$, in equation 11 requires differentiating through potentially all other agent loss functions, which precludes scaling to large populations. In addition, this derivative is not always available as a differentiable function. In order to estimate $\tilde{\nabla}_{A_{i}} \rho_{i}$ when only scalar estimates of $\rho_{i}$ are available as in, e.g., multiagent reinforcement learning (MARL), each agent perturbs their loss mixture and commits to this perturbation for a random number of training steps. If the loss increases over the trial, the agent updates their mixture in a direction opposite the perturbation. Otherwise, no update is performed.

This is formally accomplished with approximate one-shot gradient estimates [51] or evolutionary strategies [43]. A one-shot gradient of $\rho_{i}\left(A_{i}\right)$ is estimated by first perturbing $A_{i}$ with entropic mirror ascent [4] as $\tilde{A}_{i}=\operatorname{softmax}\left(\log \left(A_{i}\right)+\delta \tilde{\boldsymbol{a}}_{i}\right)$ where $\delta>0$ and $\tilde{\boldsymbol{a}}_{i} \sim U_{s p}(n)$ is drawn uniformly from the unit sphere in $\mathbb{R}^{n}$. The perturbed weights are then evaluated $\tilde{\rho}_{i}=\rho_{i}\left(\tilde{A}_{i}\right)$. Finally, an unbiased gradient is given by $\frac{\boldsymbol{n}}{\delta} \tilde{\rho}_{i} \tilde{\boldsymbol{a}}_{i}$. In practice, we cannot evaluate in one shot the $\frac{d}{d t} f_{i}^{A}(\boldsymbol{x})$ term that appears in the definition of $\rho_{i}$. Instead, Algorithm 1 uses finite differences and we assume the evaluation remains accurate enough across training steps.

```
Algorithm 1 D3C Update for RL Agent \(i\)
    Input: \(\eta_{A}, \delta, v, \tau_{\text {min }}, \tau_{\text {max }}, A_{i}^{0}, \epsilon, l, h, \mathbb{L}\), iterations \(T\)
    \(A_{i} \leftarrow A_{i}^{0}\) {Initialize Mixing Weights}
    \(G=0\) {Initialize Mean Return of Trial}
    {Draw Initial Random Mixing Trial}
    \(\tilde{A}_{i}, \tilde{\boldsymbol{a}}_{i}, \tau, t_{b}, G_{b}=\operatorname{trial}\left(\delta, \tau_{\text {min }}, \tau_{\text {max }}, A_{i}, 0, G\right)\)
    for \(t=1: T\) do
        \(g=\mathbb{L}_{i}\left(\tilde{A}_{j} \forall j\right)\) {Update Policy With Mixed Rewards}
        \(\Delta t_{b}=t-t_{b}\) {Elapsed Trial Steps}
        \(G=\left(G\left(\Delta t_{b}-1\right)+g\right) / \Delta t_{b}\) {Update Mean Return}
        if \(\Delta t_{b}==\tau\{\) Trial Complete \(\}\) then
            \(\tilde{\rho}_{i}=\operatorname{ReLU}\left(\frac{G_{b}-G}{\tau}+\epsilon\right)\{\) Approximate \(\rho\}\)
            \(\nabla_{A_{i}}=\tilde{\rho}_{i} \tilde{\boldsymbol{a}}_{i}-v \boldsymbol{e}_{i} \oslash A_{i}\{\) Estimate Gradient \(-(11)\}\)
            \(A_{i}=\) softmax \({ }_{l}\left\lfloor\log \left(A_{i}\right)-\eta_{A} \nabla_{A_{i}}\right\rceil^{h}\{\) Update \(\}\)
            {Draw New Random Mixing Trial}
            \(\tilde{A}_{i}, \tilde{\boldsymbol{a}}_{i}, \tau, t_{b}, G_{b}=\operatorname{trial}\left(\delta, \tau_{\text {min }}, \tau_{\text {max }}, A_{i}, t, G\right)\)
        end if
    end for
```

```
Algorithm 2 trial-helper function
    Input: \(\delta, \tau_{\text {min }}, \tau_{\text {max }}, A_{i}, t, G\)
    \(\tilde{\boldsymbol{a}}_{i} \sim U_{s p}(n)\) {Sample Perturbation Direction}
    \(\tilde{A}_{i}=\operatorname{softmax}\left(\log \left(A_{i}\right)+\delta \tilde{\boldsymbol{a}}_{i}\right)\{\) Perturb Mixture \(\}\)
    \(\tau \sim\) Uniform \(\left\{\tau_{\text {min }}, \tau_{\text {max }}\right\}\) {Draw Random Trial Length}
    Output: \(\tilde{A}_{i}, \tilde{\boldsymbol{a}}_{i}, \tau, t, G\)
```

Algorithm 1 requires several arguments: $\eta_{A}$ is a global learning rate for each $A_{i}, \delta$ is a perturbation scalar for the one-shot gradient
estimate, $\tau_{\text {min }}$ and $\tau_{\text {max }}$ specify the lower and upper bounds for the duration of the mixing trial for estimating a finite difference of $\frac{d}{d t} f_{i}^{A}(x) \approx-\left(G-G_{b}\right) / \tau, l$ and $h$ specify lower and upper bounds for clipping $A$ in logit space $\left(l \cdot l^{h}\right)$, and $\mathbb{L}_{i}$ (Algorithm 3) represents any generic reinforcement learning algorithm augmented to take $A$ as input (in order to mix rewards) and outputs discounted return. ⊗ indicates elementwise division.

```
Algorithm \(\mathbf{3} \mathbb{L}_{i}\)-example learner
    Input: \(\tilde{A}=\left[\tilde{A}_{1} ; \ldots ; \tilde{A}_{n}\right]\)
    while episode not terminal do
        draw action from agent policy
        play action and observe reward \(r_{i}\)
        broadcast \(r_{i}\) to all agents
        update policy with \(\tilde{r}_{i}=\sum_{j} \tilde{A}_{j i} r_{j}\)
    end while
    Output: return over episode \(g\)
```


### 2.7 Assessment

We assess Algorithm 1 with respect to our original design criteria. As described, agents perform gradient descent on a decentralized and local upper bound on the price of anarchy. Recall that a minimal global price of anarchy ( $\rho=1$ ) implies that even the worst case Nash equilibrium of the game is socially optimal; similarly, Algorithm 1 searches for a locally socially optimal equilibrium. By design, $A_{i} \in \Delta^{n-1}$ ensures the approach is budget-balancing. We justify the agents learning weight vectors $A_{i}$ by initializing them to attend primarily to their own losses as in the original game. If they can minimize their original loss, then they never shift attention according to equation 11 because $\frac{d f_{i}}{d t} \leq 0$ for all $t$. They only shift $A_{i}$ if their loss increases. We also include a KL term to encourage the weights to return to their initial values. In addition, in our experiments with symmetric games, learning $A$ helps the agents' outcomes in the long run. We also consider experiments in Appx. E.2.1 where only a subset of agents opt into the mechanism. If each agent's original loss is convex with diagonally dominant Hessian and the strategy space is unconstrained, the unique, globally stable fixed point of the game defined with mixed losses is a Nash (see Appx. H.4). Exact gradients $\nabla_{A_{i}} \rho_{i}$ require each agent differentiates through all other agents' losses precluding a fully decentralized and scalable algorithm. We circumvent this issue with noisy oneshot gradients. All that is needed in terms of centralization is to share the mixed scalar rewards; this is cheap compared to sharing $x_{i} \in \mathbb{R}^{d \gg 1}$. The cost of communicating rewards may be mitigated by learning $A_{i}$ via sparse optimization or sampling but is outside the scope of this paper.

### 2.8 Related Work

Collective Intelligence or COIN, surveyed in [60], examines the problem of how to design reward functions for individual agents such that a decentralized multiagent system maximizes a global world utility function. Wolpert and Tumer [60] describe several approaches taken by an array of diverse fields and motivate the creation of a collective intelligence as an important challenge. Followup works focus on aiding researchers in deriving static agent reward functions that are consistent with optimizing the desired world utility via, for instance, useful visualizations [1,2]. Unlike conventional COIN approaches, D3C learns agent reward functions dynamically through online interaction with the environment. On the other hand, like D3C, studies in COIN find that agents optimizing modified versions of their original reward functions not only achieve high global utility, but also perform better individually [54].

In recent MARL work, Lupu and Precup [31] augment the agents' action space with a "gifting" action where agents can send a +1 reward to another agent. They evaluate this approach on a variant of Harvest we explore in Appx. F.4. They look at three different reward budget settings; ours is most similar to their zero-sum setting in which gifts are budget-balanced by matching -1 penalties. In contrast to [31], we consider a continuum of "gifting" amounts automatically grounded in the scale of the original rewards via mixing on the simplex.

Similarly, Hostallero et al. [22] introduce PED-DQN where agents gift their peers by a reciprocal amount proportional to the positive externality they perceive (as measured by their $t d$-error) receiving from the group. Although they make no direct reference to price of anarchy, the stated goal is to shift the system's equilibrium towards an outcome that maximizes social welfare. In contrast to [22], D3C agents learn to share varying rewards with individual agents rather than sharing an average gift with everyone in their predefined peer group. This is important as the latter prevents the possible discovery of teams as demonstrated by D3C in Appx. F.5.

Yang et al. [61] propose an algorithm LIO (Learning to Incentivize Others) that equips agents with "gifting" policies represented as neural networks. At each time step, each agent observes the environment and actions of all other agents to determine how much reward to gift to the other agents. The parameters of these networks are adjusted to maximize the original environment reward (without gifts) minus some penalty regularizer for gifting meant to approximately maintain budget-balance. In order to perform this maximization, each agent requires access to every other agent's action-policy, gifting-policy, and return making this approach difficult to scale and decentralize. Yang et al. [61] demonstrate LIO's ability to maximize welfare and achieve division of labor on a very restricted version of the Cleanup game we evaluate in Appx. 3.5. We also evaluate D3C on this restricted variant in the Appx. F.3.

Inspired by social psychology, McKee et al. [32] explored imbuing agents with a predisposed social value orientation that modifies their rewards. Populations with heterogeneous populations achieved higher fitness scores than homogeneous ones in an evolutionary training approach (i.e., learning occurs outside the agent's lifetime).

One key innovation of D3C beyond the above works is its budgetbalance guarantee. In [22, 32, 61], agents manifest extra reward to gift to peers, but no explanation is given for where this extra reward might come from. Also, none of these works tie their proposed approaches to the fundamental game theoretic concept price of anarchy. The derivation of D3C from first principles provides an explicit link, showing an agent-centric learning rule can be approximately consistent with the global objective of maximal social welfare.

Like D3C, OpenAI Five [40] also linearly mixed agents rewards which each other, but where the single "team spirit" mixture parameter $(\tau)$ is manually annealed throughout training from 0.3 to 1.0 (i.e., $A_{i i}=1-0.8 \tau, A_{i j}=0.2 \tau, j \neq i$ ).

Finally, we point out that loss transformation is consistent with human behavior. Within social psychology, interdependence theory [25] holds that humans make decisions based on self interest and social preferences, allowing them to avoid poor Nash equilibria.

## 3 EXPERIMENTS

Here, we show that agents minimizing local estimates of price of anarchy achieve lower loss on average than selfish, rational agents in five domains. In the first two domains, a traffic network (4 players) and a generalized prisoner's dilemma (10 players), players optimize using exact gradients (see equation 11). Then in three RL domains-Trust-Your-Brother, Coins and Cleanup-players optimize with approximate gradients as handled by Algorithm 1. Agents train with deep networks and A2C [14]. We refer to both algorithms as D3C (decentralized, differentiable, dynamic compromise).

For D3C, we initialize $A_{i i}=0.99$ and $A_{i j}=\frac{0.01}{n-1}, j \neq i$. We initialize away from a onehot because we use entropic mirror descent [4] to update $A_{i}$, and this method requires iterates to be initialized to the interior of the simplex. In the RL domains, updates to $A_{i}$ are clipped in logit-space to be within $l=-5$ and $h=5$ (see Algorithm 1). We set the $\mathcal{D}_{K L}$ coefficient to 0 except for in Coins, where $v=10^{-5}$. Additional hyperparameters are specified in Appx. G. In experiments where we cannot compute price of anarchy (equation 2) exactly, we either report the total loss of the learning algorithm (e.g., D3C) along with the loss achieved by fully cooperative agents ( $A_{i j}=\frac{1}{n}$ ) or the ratio of these losses referred to as "ratio to optimal".

### 3.1 Traffic Networks and Braess's Paradox

In 2009, New York city's mayor closed Broadway near Times Square to alleviate traffic congestion [36]. This counter-intuitive phenomenon, where restricting commuter choices improves outcomes, is called Braess's paradox [5, 8, 56], and has been observed in real traffic networks [52, 62]. Braess's paradox is also found in physics [62], decentralized energy grids [59], and can cause extinction cascades in ecosystems [48]. Knowing when a network may exhibit this paradox is difficult, which means knowing when network dynamics may result in poor outcomes is difficult.

Figure 2a presents a theoretical traffic network. Without edge AB, drivers commute according to the Nash equilibrium, either learned by gradient descent or D3C. Figure 3a shows the price of anarchy approaching 1 for both algorithms. If edge AB is added, the network now exhibits Braess's paradox. Figure 3b shows that while gradient descent converges to Nash $\left(\rho=\frac{80}{65}\right)$, D3C achieves an average "ratio to optimal" near 1. Figure 2b shows that when faced with a randomly drawn network, D3C agents achieve shorter commutes on average than agents without the ability to compromise.

### 3.2 Prisoner's Dilemma

In an $n$-player prisoner's dilemma, each player must decide to defect or cooperate with each of the other players creating a combinatorial action space of size $2^{n-1}$. This requires a payoff tensor with $2^{n(n-1)}$ entries. Instead of generalizing prisoner's dilemma [42] to $n$ players using $n$th order tensors, we translate it to a game with convex loss functions. Figure 4a shows how we can accomplish this. Generalizing this to $n$ players, we say that for all $i, j, k$ distinct, 1) player $i$ wants to defect against player $j, 2$ ) player $i$ wants player $j$ to defect

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-06.jpg?height=688&width=713&top_left_y=284&top_left_x=1186)
Figure 2: (a) Four drivers aim to minimize commute time from S to E. Commute time on each edge depends on the number of commuters, $n_{i j}$. Without edge AB, drivers distribute evenly across SAE and SBE for a 65 min commute. After edge AB is added, switching to the shortcut, SABE, always decreases commute time given the other drivers maintain their routes, however, all drivers are incentivized to take the shortcut resulting in an 80 min commute. (b) The mean "ratio to optimal" over training for 1000 randomly generated networks exhibiting Braess's paradox with ±1 stdev shaded.

against player $k$, and 3) player $i$ wants player $j$ to cooperate with itself. In other words, each player desires a free-for-all with the exception that no one attacks it. See Appx. E. 2 for more details.

For three players, we can define the vector of loss functions with

$$
f(x)=\sum_{\text {columns }}\left[\left(\left[\begin{array}{l}
x^{\top} \\
x^{\top} \\
x^{\top}
\end{array}\right]-C\right)^{2}\right]
$$

where $\boldsymbol{x}=\left[x_{i j}\right]$ is a column vector $(i \in[1, n], j \in[1, n-1])$ containing the players' (randomly initialized) strategies and $C$ is an $n \times n(n-1)$ matrix with entries that either equal 0 or $c \in \mathbb{R}^{+}$.

Figure 5 shows that D3C with a randomly initialized strategy successfully minimizes the price of anarchy. In contrast, gradient descent learners provably converge to Nash at the origin with $\rho=\frac{n}{c(n-1)}$. The price of anarchy grows unbounded as $c \rightarrow 0^{+}$. We set $n=10$ and $c=1\left(\rho=\frac{10}{9}\right)$ in this experiment with additional settings explored in Appx. F.1.

Figure 6 highlights a single training run. Both agents are initialized to minimize their original loss, but then learn over training to minimize the mean of the two player losses.

### 3.3 Trust-Your-Brother

In this game, a predator chases two prey around a table. The predator uses a hard-coded policy to move towards the nearest prey unless it is already adjacent to a prey, in which case it stays put. If the prey are equidistant to the predator, the predator selects its prey

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-07.jpg?height=664&width=804&top_left_y=288&top_left_x=221)
Figure 3: Traffic Network-(a) Without edge AB, agents are initialized with random strategies and train with either gradient descent (left) or D3C (right)-similar performance is expected. Statistics of 1000 runs are plotted over training. Median $\rho_{\max }$ tracks the median over trials of the longestcommute among the four drivers. The shaded region captures ± 1 stdev around the mean. (b) After edge AB is added, agents are initialized with random strategies and trained with either gradient descent (left) or D3C (right).

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-07.jpg?height=434&width=758&top_left_y=1409&top_left_x=196)
Figure 4: (a) A reformulation of the prisoner's dilemma using convex loss functions instead of a normal form payoff table. (b) A bot chases two agents around a table. The predator's prey can only escape if the other prey simultaneously moves out of the way. Selfish (top), cooperative (bottom).

at random. The prey receive 0 reward if they chose not to move and -. 01 if they attempted to move. They additionally receive -1 if the predator is adjacent to them after moving.

The prey employ linear softmax policies (no bias term) and train via REINFORCE [57]. Both prey receive the same 2-d observation vector. The first feature specifies the counter-clockwise distance to the predator minus the clockwise distance for the dark blue prey. The second feature specifies the same for the light blue prey.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-07.jpg?height=299&width=816&top_left_y=290&top_left_x=1113)
Figure 5: Prisoner's Dilemma-Convergence to $\rho=1$ (left) and the unique optimal joint strategy (right) over 1000 runs. The shaded region captures ± 1 standard deviation around the mean (too small to see on left). Gradient descent (not shown) provably converges to Nash.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-07.jpg?height=322&width=814&top_left_y=864&top_left_x=1113)
Figure 6: Prisoner's Dilemma-Single run: relative loss attention measured as $\ln \left(\frac{A_{i i}}{A_{j \neq i}}\right)$ (left) and player losses, $f_{i}$, (right).

Figure 7 shows D3C approaches maximal total return over training; this is achieved by the agents compromising on their original reward incentives and attending to those of the other agent instead.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-07.jpg?height=299&width=791&top_left_y=1562&top_left_x=1126)
Figure 7: Trust-Your-Brother-Median return achieved during training for agents trained with policy gradient vs policy gradient augmented with D3C (left); relative reward attention is measured as $\ln \left(\frac{A_{i i}}{A_{j \neq i}}\right)$ where a positive value corresponds to selfish attention and a negative value to otherregarding (right). The ± 1 standard deviation shading about the mean for both players overlaps (1000 runs).

### 3.4 Coin Dilemma

In the Coins game [11, 28], two agents move on a fully-observed 5×5 gridworld, on which coins of two types corresponding to each agent randomly spawn at each time step with probability 0.005. When an agent moves into a square with a coin of either type,
they get a reward of 1. When an agent picks up a coin of the other player's type, the other agent receives -2. The episode lasts 500 steps. Total reward is maximized when each agent picks up only coins of their own type, but players are tempted to pick up all coins.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-08.jpg?height=741&width=827&top_left_y=522&top_left_x=189)
Figure 8: Coin Dilemma-(a) Mean total return over ten training runs for agents. Mean return over all epochs is reported in the legend. D3C hyperparameters were selected using five independent validation runs. Cooperative agents trained to maximize total return represent the best possible baseline. Shaded region captures ± 1 standard deviation around the mean. (b-d) One training run $\left(A_{i i}^{0}=0.9\right)$ : relative reward attention measured as $\ln \left(\frac{A_{i i}}{A_{j \neq i}}\right)$ (b); sum of agent returns (c); \% of coins picked up that were the agent's type (d).

D3C agents approach optimal cooperative returns (see Figure 8a). We compare against Metric Matching Imitation [12], which was previously tested on Coins and designed to exhibit reciprocal behavior towards co-players. Figure 8b shows D3C agents learning to cooperate, then temporarily defecting before rediscovering cooperation. Note that the relative reward attention of both players spikes towards selfish during this small defection window; agents collect more of their opponent's coins during this time. Oscillating between cooperation and defection occurred across various hyperparameter settings. Relative reward attention trajectories between agents appear to be reciprocal (see Appx. H. 2 for analysis).

### 3.5 Cleanup

We provide additional results on Cleanup, a five-player gridworld game [23]. Agents are rewarded for eating apples, but must keep a river clean to ensure apples receive sufficient nutrients. The option to freeload and only eat apples presents a social dilemma. D3C increases both welfare and individual reward over A2C (no loss mixing). We also observe that direct welfare maximization (Cooperation) always results in three agents collecting rewards from apples while two agents sacrifice themselves and clean the river. In contrast, D3C avoids this stark division of labor. Agents take turns on each task and all achieve some positive cumulative return.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-08.jpg?height=660&width=825&top_left_y=447&top_left_x=1106)
Figure 9: Cleanup (a) Mean total returns over ten training runs. D3C hyperparameters were selected using five independent validation runs. Cooperative agents trained to maximize total return represent the best possible baseline. Shaded region captures ± 1 standard deviation around the mean. (b-d) Three randomly selected runs. Each curve shows the mean return up to the current epoch for 1 of 5 agents.

## 4 CONCLUSION

We formulate learning incentives as a price of anarchy minimization problem and propose a decentralized, gradient-based approach (D3C) that incrementally adapts agent incentives to the environment at hand. We demonstrate its effectiveness on achieving nearoptimal agent outcomes in socially adversarial environments.

It is conceptually possible to scale our approach to very large populations through randomly sharing incentives according to the learned mixture weights or sparse optimization over the simplex [26, 30, 41], but we leave this challenge to future work.

## ACKNOWLEDGMENTS

We are grateful to Jan Balaguer for fruitful discussions and advice on revising parts of the manuscript.

## REFERENCES

[1] Adrian Agogino and Kagan Turner. 2005. Multi-agent reward analysis for learning in noisy domains. In Proceedings of the Fourth International Joint Conference on Autonomous Agents and Multiagent Systems. 81-88.
[2] Adrian K Agogino and Kagan Tumer. 2008. Analyzing and visualizing multiagent rewards in dynamic and stochastic domains. Autonomous Agents and Multiagent Systems 17, 2 (2008), 320-338.
[3] Kenneth J Arrow. 1970. Social choice and individual values. Vol. 12. Yale university press.
[4] Amir Beck and Marc Teboulle. 2003. Mirror descent and nonlinear projected subgradient methods for convex optimization. Operations Research Letters 31, 3 (2003), 167-175.
[5] Martin Beckmann, Charles B McGuire, and Christopher B Winsten. 1956. Studies in the Economics of Transportation. Technical Report.

[6] Dimitris Bertsimas, Vivek F Farias, and Nikolaos Trichakis. 2011. The price of fairness. Operations Research 59, 1 (2011), 17-31.
[7] Dimitris Bertsimas, Vivek F Farias, and Nikolaos Trichakis. 2012. On the efficiencyfairness trade-off. Management Science 58, 12 (2012), 2234-2250.
[8] Dietrich Braess. 1968. Über ein Paradoxon aus der Verkehrsplanung. Unternehmensforschung 12, 1 (1968), 258-268.
[9] Ennio Cavazzuti, Massimo Pappalardo, Mauro Passacantando, et al. 2002. Nash equilibria, variational inequalities, and dynamical systems. Journal of Optimization Theory and Applications 114, 3 (2002), 491-506.
[10] Edward H Clarke. 1971. Multipart pricing of public goods. Public choice (1971), 17-33.
[11] Tom Eccles, Edward Hughes, János Kramár, Steven Wheelwright, and Joel Z Leibo. 2019. The Imitation Game: Learned Reciprocity in Markov games. In Proceedings of the 18th International Conference on Autonomous Agents and Multiagent Systems. International Foundation for Autonomous Agents and Multiagent Systems, 1934-1936.
[12] Tom Eccles, Edward Hughes, János Kramár, Steven Wheelwright, and Joel Z Leibo. 2019. Learning Reciprocity in Complex Sequential Social Dilemmas. arXiv preprint arXiv:1903.08082 (2019).
[13] Gerald M Edelman and Joseph A Gally. 2001. Degeneracy and complexity in biological systems. Proceedings of the National Academy of Sciences 98, 24 (2001), 13763-13768.
[14] Lasse Espeholt, Hubert Soyer, Remi Munos, Karen Simonyan, Volodymir Mnih, Tom Ward, Yotam Doron, Vlad Firoiu, Tim Harley, Iain Dunning, et al. 2018. Impala: Scalable distributed deep-RL with importance weighted actor-learner architectures. arXiv preprint arXiv:1802.01561 (2018).
[15] Francisco Facchinei and Jong-Shi Pang. 2007. Finite-dimensional variational inequalities and complementarity problems. Springer Science \& Business Media.
[16] Jakob Foerster, Richard Y Chen, Maruan Al-Shedivat, Shimon Whiteson, Pieter Abbeel, and Igor Mordatch. 2018. Learning with opponent-learning awareness. In Proceedings of the 17th International Conference on Autonomous Agents and Multiagent Systems. International Foundation for Autonomous Agents and Multiagent Systems, 122-130.
[17] Kurtuluş Gemici, Elias Koutsoupias, Barnabé Monnot, Christos Papadimitriou, and Georgios Piliouras. 2018. Wealth inequality and the price of anarchy. arXiv preprint arXiv:1802.09269 (2018).
[18] Jerry Green and Jean-Jacques Laffont. 1977. Characterization of satisfactory mechanisms for the revelation of preferences for public goods. Econometrica: Journal of the Econometric Society (1977), 427-438.
[19] Jerry R Green and Jean-Jacques Laffont. 1979. Incentives in public decision making. (1979).
[20] Garrett Hardin. 1968. The tragedy of the commons. Science 162, 3859 (1968), 1243-1248.
[21] Jason D Hartline and Tim Roughgarden. 2008. Optimal mechanism design and money burning. In Proceedings of the Fortieth Annual ACM Symposium on Theory of Computing. ACM, 75-84.
[22] David Earl Hostallero, Daewoo Kim, Sangwoo Moon, Kyunghwan Son, Wan Ju Kang, and Yung Yi. 2020. Inducing cooperation through reward reshaping based on peer evaluations in deep multi-agent reinforcement learning. In Proceedings of the 19th International Conference on Autonomous Agents and Multiagent Systems. 520-528.
[23] Edward Hughes, Joel Z Leibo, Matthew Phillips, Karl Tuyls, Edgar Dueñez-Guzman, Antonio García Castañeda, Iain Dunning, Tina Zhu, Kevin McKee, Raphael Koster, et al. 2018. Inequity aversion improves cooperation in intertemporal social dilemmas. In Advances in Neural Information Processing Systems. 3326-3336.
[24] Lorens A Imhof, Drew Fudenberg, and Martin A Nowak. 2007. Tit-for-tat or win-stay, lose-shift? Journal of Theoretical Biology 247, 3 (2007), 574-580.
[25] Harold H. Kelley and John W. Thibaut. 1978. Interpersonal Relations: A Theory of Interdependence. John Wiley \& Sons.
[26] Anastasios Kyrillidis, Stephen Becker, Volkan Cevher, and Christoph Koch. 2013. Sparse projections onto the simplex. In International Conference on Machine Learning. 235-243.
[27] Joel Z Leibo, Vinicius Zambaldi, Marc Lanctot, Janusz Marecki, and Thore Graepel. 2017. Multi-agent reinforcement learning in sequential social dilemmas. arXiv preprint arXiv:1702.03037 (2017).
[28] Adam Lerer and Alexander Peysakhovich. 2017. Maintaining cooperation in complex social dilemmas using deep reinforcement learning. arXiv preprint arXiv:1707.01068 (2017).
[29] Alistair Letcher, Jakob Foerster, David Balduzzi, Tim Rocktäschel, and Shimon Whiteson. 2018. Stable opponent shaping in differentiable games. arXiv preprint arXiv:1811.08469 (2018).
[30] Ping Li, Syama Sundar Rangapuram, and Martin Slawski. 2016. Methods for sparse and low-rank recovery under simplex constraints. arXiv preprint arXiv:1605.00507 (2016).
[31] Andrei Lupu and Doina Precup. 2020. Gifting in multi-agent reinforcement learning. In Proceedings of the 19th International Conference on Autonomous Agents and Multiagent Systems. 789-797.
[32] Kevin R McKee, Ian Gemp, Brian McWilliams, Edgar A Duéñez-Guzmán, Edward Hughes, and Joel Z Leibo. 2020. Social Diversity and Social Preferences in Mixed-Motive Reinforcement Learning. In Proceedings of the 19th International Conference on Autonomous Agents and Multiagent Systems. 869-877.
[33] Michael P Murray. 1994. A drunk and her dog: An illustration of cointegration and error correction. The American Statistician 48, 1 (1994), 37-39.
[34] Roger B Myerson and Mark A Satterthwaite. 1983. Efficient mechanisms for bilateral trading. Journal of Economic Theory 29, 2 (1983), 265-281.
[35] Anna Nagurney and Ding Zhang. 2012. Projected dynamical systems and variational inequalities with applications. Vol. 2. Springer Science \& Business Media.
[36] William Neuman and Michael Barbaro. 2009. Mayor Plans to Close Parts of Broadway to Traffic. https://www.nytimes.com/2009/02/26/nyregion/26broadway.html. NYTimes.com (Feb 2009).
[37] Noam Nisan, Tim Roughgarden, Eva Tardos, and Vijay V Vazirani. 2007. Algorithmic game theory. Cambridge university press.
[38] Martin Nowak and Karl Sigmund. 1993. A strategy of win-stay, lose-shift that outperforms tit-for-tat in the Prisoner's Dilemma game. Nature 364, 6432 (1993), 56.
[39] Travis E Oliphant. 2006. A guide to NumPy. Vol. 1. Trelgol Publishing USA.
[40] OpenAI, Christopher Berner, Greg Brockman, Brooke Chan, Vicki Cheung, Przemysław Dębiak, Christy Dennison, David Farhi, Quirin Fischer, Shariq Hashme, Chris Hesse, Rafal Józefowicz, Scott Gray, Catherine Olsson, Jakub Pachocki, Michael Petrov, Henrique Pondé de Oliveira Pinto, Jonathan Raiman, Tim Salimans, Jeremy Schlatter, Jonas Schneider, Szymon Sidor, Ilya Sutskever, Jie Tang, Filip Wolski, and Susan Zhang. 2019. Dota 2 with Large Scale Deep Reinforcement Learning. (2019). arXiv:1912.06680 https://arxiv.org/abs/1912.06680
[41] Mert Pilanci, Laurent E Ghaoui, and Venkat Chandrasekaran. 2012. Recovery of sparse probability measures via convex programming. In Advances in Neural Information Processing Systems. 2420-2428.
[42] Anatol Rapoport, Albert M Chammah, and Carol J Orwant. 1965. Prisoner's dilemma: A study in conflict and cooperation. Vol. 165. University of Michigan press.
[43] Ingo Rechenberg. 1978. Evolutionsstrategien. In Simulationsmethoden in der Medizin und Biologie. Springer, 83-114.
[44] Herbert Robbins. 1952. Some aspects of the sequential design of experiments. Bull. Amer. Math. Soc. 58, 5 (1952), 527-535.
[45] Michael H Rothkopf. 2007. Thirteen reasons why the Vickrey-Clarke-Groves process is not practical. Operations Research 55, 2 (2007), 191-197.
[46] Tim Roughgarden. 2015. Intrinsic robustness of the price of anarchy. Journal of the ACM (JACM) 62, 5 (2015), 32.
[47] Tim Roughgarden and Florian Schoppmann. 2015. Local smoothness and the price of anarchy in splittable congestion games. Journal of Economic Theory 156 (2015), 317-342.
[48] Sagar Sahasrabudhe and Adilson E Motter. 2011. Rescuing ecosystems from extinction cascades through compensatory perturbations. Nature Communications 2 (2011), 170.
[49] Mark Allen Satterthwaite. 1975. Strategy-proofness and Arrow's conditions: Existence and correspondence theorems for voting procedures and social welfare functions. Journal of Economic Theory 10, 2 (1975), 187-217.
[50] Florian Schäfer and Anima Anandkumar. 2019. Competitive gradient descent. In Advances in Neural Information Processing Systems. 7623-7633.
[51] Shai Shalev-Shwartz et al. 2012. Online learning and online convex optimization. Foundations and Trends® in Machine Learning 4, 2 (2012), 107-194.
[52] Richard Steinberg and Willard I Zangwill. 1983. The prevalence of Braess' paradox. Transportation Science 17, 3 (1983), 301-318.
[53] Robert J Tibshirani and Bradley Efron. 1993. An introduction to the bootstrap. Monographs on Statistics and Applied Probability 57 (1993), 1-436.
[54] Kagan Tumer and Scott Proper. 2013. Coordinating actions in congestion games: impact of top-down and bottom-up utilities. Autonomous Agents and Multiagent Systems 27, 3 (2013), 419-443.
[55] Zhijian Wang, Bin Xu, and Hai-Jun Zhou. 2014. Social cycling and conditional responses in the Rock-Paper-Scissors game. Scientific Reports 4, 1 (2014), 1-7.
[56] John Glen Wardrop. 1952. Some theoretical aspects of road traffic research. Proceedings of the Institution of Civil Engineers 1, 3 (1952), 325-362.
[57] Ronald J Williams. 1992. Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine learning 8, 3-4 (1992), 229-256.
[58] Daniel J Wilson. 2019. The harmonic mean p-value for combining dependent tests. Proceedings of the National Academy of Sciences 116, 4 (2019), 1195-1200.
[59] Dirk Witthaut and Marc Timme. 2012. Braess's paradox in oscillator networks, desynchronization and power outage. New Journal of Physics 14, 8 (2012), 083036.
[60] David H Wolpert and Kagan Tumer. 1999. An introduction to collective intelligence. arXiv preprint cs/9908014 (1999).
[61] Jiachen Yang, Ang Li, Mehrdad Farajtabar, Peter Sunehag, Edward Hughes, and Hongyuan Zha. 2020. Learning to Incentivize Other Learning Agents. Advances in Neural Information Processing Systems 33 (2020).
[62] Hyejin Youn, Michael T Gastner, and Hawoong Jeong. 2008. Price of anarchy in transportation networks: efficiency and optimality control. Physical Review Letters 101, 12 (2008), 128701.

## Appendices

Contents
A Mechanism Design ..... 11
B Bad Nash \& Futile Opponent Shaping ..... 11
B. 1 Bad Nash ..... 11
B. 2 Gradient Descent Without Descent ..... 11
B. 3 The Update Is Not The Only Problem ..... 11
C Taylor Series Expansion ..... 12
D Derivation of an Upper Bound on Local Price of Anarchy ..... 12
D. 1 Accommodating Negative Loss Functions ..... 17
D. 2 Egalitarian Price of Anarchy ..... 18
E Description of Games in Experiments ..... 18
E. 1 Generating Networks that Exhibit Braess's Paradox ..... 18
E. 2 A Reformulation of the Prisoner's Dilemma ..... 20
F Additional Experiments ..... 22
F. 1 Prisoner's Dilemma ..... 22
F. 2 Trust-Your-Brother ..... 22
F. 3 LIO Comparison ..... 23
F. 4 HarvestPatch ..... 23
F. 5 A Zero-Sum Election ..... 23
F. 6 Implicit Inequity Aversion ..... 24
F. 7 Limits of a Local Update ..... 25
G Agents ..... 25
G. 1 Hyperparameters ..... 25
H Miscellaneous ..... 25
H. 1 Stealing vs Altruism ..... 25
H. 2 Reciprocity in Coin Domain ..... 26
H. 3 Convex Optimization vs Smooth 1-Player Games ..... 26
H. 4 Games with Mixing-Agnostic Universally-Stable Nash ..... 27

## A MECHANISM DESIGN

Mechanism design prescribes a way for resolving compromise between self-interested agents [37]. For example, in the VCG mechanism [10], all agents must reveal their incentives to a central coordinator, the principal. This mechanism achieves optimal group behavior by taxing each agent appropriately but then "burns" the collected payments, failing eliminate all the original inefficiency [19, 21, 45], i.e., VCG is not strongly budget-balanced.

## B BAD NASH \& FUTILE OPPONENT SHAPING

Here, we present a small two-player game where the Nash equilibrium results in poor outcomes for both agents individually and as a group. We then point out how although an opponent shaping approach would typically be able to manipulate players into avoiding such equilibria, it fails in this specific game. We seek a general algorithm for resolving multiagent dilemmas and so we propose a new solution.

## B. 1 Bad Nash

Game 1 (Nash Paradox) $\min _{x_{1} \in[0,1]} f_{1}\left(x_{1}, x_{2}\right)=x_{1}^{2}+\frac{1}{x_{2}^{2}+\kappa}, \min _{x_{2} \in[0,1]} f_{2}\left(x_{1}, x_{2}\right)=x_{2}^{2}+\frac{1}{x_{1}^{2}+\kappa}$.
The unique Nash equilibrium of this general-sum game is $\left(x_{1}, x_{2}\right)=(0,0)$ regardless of $\kappa \in[0,1)$; at Nash, each player sees a loss of $\frac{1}{\kappa}$. The minimal total loss solution is $\left(x_{1}, x_{2}\right)=(\sqrt{1-\kappa}, \sqrt{1-\kappa})$ for $\kappa<1$ where each player sees a loss of $2-\kappa$. The price of anarchy is $\frac{1 / \kappa}{2-\kappa}$ which goes to $\infty$ as $\kappa \rightarrow 0$. For $\kappa<$ golden ratio- $1 \approx 0.618$, Nash achieves maximum total loss among all possible strategy sets. While computing a Nash is an important technical problem, Game 1 proves that even if a Nash can be computed, it may be undesirable. Thus solving for Nash is orthogonal to this work.

## B. 2 Gradient Descent Without Descent

Game 1 shows that the Nash equilibrium can give the worst outcome for all agents. It follows that agents learning with gradient descent in this game must observe their loss increase upon their final approach to Nash. Why stick to gradient descent then? In multiagent games, the adjustment of another player's strategy coupled with our own can increase our loss. Let $f_{i}(t)$ be shorthand for $f_{i}(\mathbf{x}(t))$ where $\mathbf{x}(t)$ contains all strategies at time (iteration) $t$. Then a series expansion (see equation 13) of agent $i$ 's loss around the current time step makes this concrete:

$$
\begin{aligned}
& f_{i}(t+\Delta t)=f_{i}(t)+\Delta t \frac{d f_{i}}{d t}+\frac{\Delta t^{2}}{2} \frac{d^{2} f_{i}}{d t^{2}}+O\left(\Delta t^{3}\right) \\
& =f_{i}(t)+\Delta t \frac{\partial f_{i}}{\partial x_{i}} \frac{d x_{i}}{d t}+\frac{\Delta t^{2}}{2}\left[\frac{\partial^{2} f_{i}}{\partial x_{i}^{2}}\left(\frac{d x_{i}}{d t}\right)^{2}+\frac{\partial f_{i}}{\partial x_{i}} \frac{d^{2} x_{i}}{d t^{2}}+2 \sum_{j \neq i} \frac{\partial^{2} f_{\boldsymbol{i}}}{\boldsymbol{\partial} x_{\boldsymbol{i}} \boldsymbol{\partial} x_{\boldsymbol{j}}} \frac{\boldsymbol{d} x_{\boldsymbol{i}}}{\boldsymbol{d} t} \frac{\boldsymbol{d} x_{\boldsymbol{j}}}{\boldsymbol{d} t}\right] \\
& +h\left(\frac{d x_{j \neq i}}{d t}\right)+O\left(\Delta t^{3}\right)
\end{aligned}
$$

where $\Delta t>0$ is a small learning rate and $h\left(\frac{d x_{j \neq i}}{d t}\right)$ contains terms that agent $i$ cannot manipulate (i.e., $h$ is constant w.r.t. agent $i$ 's update dynamics, $\frac{d x_{i}}{d t}$ ). We show the full derivation of the series expansion in Section C for those interested.

## B. 3 The Update Is Not The Only Problem

In equation 13 , other agents can affect $f_{i}(t+\Delta t)$ through the bold terms and $h\left(\frac{d x_{j \neq i}}{d t}\right)$. The bold terms indicate where agent $i$ 's update couples with other players' updates [50]. To account for these terms, agent $i$ must predict the other agents' updates, $\frac{d x_{j}}{d t}$, and understand how their behaviors affect agent $i$ 's loss, $\frac{d^{2} f_{i}}{d x_{i} d x_{j}}$. Recent methods, such as LOLA, LookAhead and Stable Opponent Shaping [16, 29], model these terms. However, all these methods converge to Nash in Game 1 because $\frac{d^{2} f_{i}}{d x_{i} d x_{j}}=0$ as do all other mixed derivatives of agent $i$ 's loss. In contrast, agent $i$ can never mitigate increases in loss due to $h$. Incorporating more terms in the expansion generates higher level reasoning, but even the infinite expansion cannot avoid the Nash paradox in Game 1. If $x_{1}$ knows $x_{2}$ 's learning trajectory converges to $0, x_{1}$ is still incentivized to play 0 . The fault lies in the game, not the learning.

## C TAYLOR SERIES EXPANSION

Here, we derive the Taylor series expansion given in Section B.2. The derivation is as follows:

$$
\begin{aligned}
\frac{d f_{i}}{d t} & =\sum_{j} \frac{\partial f_{i}}{\partial x_{j}} \frac{d x_{j}}{d t}=\frac{\partial f_{i}}{\partial x_{i}} \frac{d x_{i}}{d t}+\sum_{j \neq i} \frac{\partial f_{i}}{\partial x_{j}} \frac{d x_{j}}{d t} \\
\frac{d^{2} f_{i}}{d t^{2}} & =\frac{d}{d t}\left(\frac{d f_{i}}{d t}\right)=\frac{d}{d t}\left(\sum_{j} \frac{\partial f_{i}}{\partial x_{j}} \frac{d x_{j}}{d t}\right)=\sum_{j} \frac{d}{d t}\left(\frac{\partial f_{i}}{\partial x_{j}} \frac{d x_{j}}{d t}\right) \\
& =\sum_{j}\left[\frac{d}{d t}\left(\frac{\partial f_{i}}{\partial x_{j}}\right) \frac{d x_{j}}{d t}+\frac{\partial f_{i}}{\partial x_{j}} \frac{d^{2} x_{j}}{d t^{2}}\right] \\
& =\sum_{j}\left[\left(\sum_{k} \frac{\partial^{2} f_{i}}{\partial x_{j} \partial x_{k}} \frac{d x_{k}}{d t}\right) \frac{d x_{j}}{d t}+\frac{\partial f_{i}}{\partial x_{j}} \frac{d^{2} x_{j}}{d t^{2}}\right] \\
& =2 \sum_{j \neq i} \frac{\partial^{2} f_{i}}{\partial x_{j} \partial x_{i}} \frac{d x_{i}}{d t} \frac{d x_{j}}{d t}+\frac{\partial^{2} f_{i}}{\partial x_{i}^{2}}\left(\frac{d x_{i}}{d t}\right)^{2} \\
& +\sum_{j \neq i} \sum_{k \neq i} \frac{\partial^{2} f_{i}}{\partial x_{j} \partial x_{k}} \frac{d x_{j}}{d t} \frac{d x_{k}}{d t}+\sum_{j \neq i} \frac{\partial f_{i}}{\partial x_{j}} \frac{d^{2} x_{j}}{d t^{2}}+\frac{\partial f_{i}}{\partial x_{i}} \frac{d^{2} x_{i}}{d t^{2}} \\
h\left(\frac{d x_{j \neq i}}{d t}\right) & =\Delta t \sum_{j \neq i} \frac{\partial f_{i}}{d x_{j}} \frac{d x_{j}}{d t}+\frac{\Delta t^{2}}{2}\left[\sum_{j \neq i} \sum_{k \neq i} \frac{\partial^{2} f_{i}}{\partial x_{j} \partial x_{k}} \frac{d x_{j}}{d t} \frac{d x_{k}}{d t}+\sum_{j \neq i} \frac{\partial f_{i}}{\partial x_{j}} \frac{d^{2} x_{j}}{d t^{2}}\right] \\
f_{i}(t+\Delta t) & =f_{i}(t)+\Delta t \frac{\partial f_{i}}{\partial x_{i}} \frac{d x_{i}}{d t}+\frac{\Delta t^{2}}{2}\left[\frac{\partial^{2} f_{i}}{\partial x_{i}^{2}}\left(\frac{d x_{i}}{d t}\right)^{2}+\frac{\partial f_{i}}{\partial x_{i}} \frac{d^{2} x_{i}}{d t^{2}}+2 \sum_{j \neq i} \frac{\partial^{2} f_{i}}{\partial x_{i} \partial x_{j}} \frac{\boldsymbol{d} x_{i}}{d t} \frac{d x_{j}}{d t}\right]+h\left(\frac{d x_{j \neq i}}{d t}\right)+O\left(\Delta t^{3}\right) .
\end{aligned}
$$

## D DERIVATION OF AN UPPER BOUND ON LOCAL PRICE OF ANARCHY

Definition 2 (Smooth Game). A game is $(\lambda, \mu)$-smooth [46] if:

$$
\sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right) \leq \lambda \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}\right)+\mu \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)
$$

for all $\boldsymbol{x}, \boldsymbol{x}^{\prime} \in \mathcal{X}$ where $\lambda>0, \mu<1$, and $\sum_{i} f_{i}^{A}(\boldsymbol{x})$ is assumed to be non-negative for any $\boldsymbol{x} \in \mathcal{X}$.
The last condition is needed for the price of anarchy to be meaningful.
Lemma 1 (Smooth Games Imply a Bound on Price of Anarchy). The price of anarchy, $\rho$, the ratio of the worst case Nash total loss to the minimal total loss, is bounded above by a ratio of the coefficients of a smooth game [46]:

$$
\begin{aligned}
\rho & =\frac{\max _{\mathcal{X}^{*}} \sum_{i} f_{i}^{A}\left(\boldsymbol{x}^{*}\right)}{\min _{\mathcal{X}} \sum_{i} f_{i}^{A}(\boldsymbol{x})} \geq 1 \\
& \leq \inf _{\lambda>0, \mu<1}\left[\frac{\lambda}{1-\mu}\right]
\end{aligned}
$$

where $x^{*}$ is an element of the set of Nash equilibria, $\mathcal{X}^{*}$.
Assume the loss function gradients are Lipschitz as well. We say a loss function, $f_{i}^{A}(\boldsymbol{x})=f_{i}^{A}\left(x_{i}, x_{-i}\right)$, has a $\beta_{i}$-Lipschitz gradient for all $A$ if

$$
\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})-\nabla_{y_{i}} f_{i}^{A}(\boldsymbol{y})\right\| \leq \beta_{i}\|\boldsymbol{x}-\boldsymbol{y}\| \forall \boldsymbol{x}, \boldsymbol{y}, A .
$$

Note that this implies

$$
\left\|\nabla_{x_{i}} f_{i}^{A}\left(x_{i}, z_{-i}\right)-\nabla_{y_{i}} f_{i}^{A}\left(y_{i}, z_{-i}\right)\right\| \leq \beta_{i}\left\|x_{i}-y_{i}\right\| \forall x_{i}, y_{i}, z_{-i}, A
$$

as a special case.
The following lemmas are useful in deriving a local notion of smoothness.
Lemma 2. If $f_{i}^{A}\left(x_{i}, x_{-i}\right)=g_{i}(\boldsymbol{x})$ has a $\beta_{i}$-Lipschitz gradient, then

$$
\left|\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|-\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|\right| \leq \beta_{i}\|\boldsymbol{x}-\boldsymbol{y}\| \forall \boldsymbol{x}, \boldsymbol{y} .
$$

Proof. The proof proceeds in two main steps. First,

$$
\begin{aligned}
\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\| & =\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})+\nabla_{y_{i}} g_{i}(\boldsymbol{y})-\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\| \\
& \leq\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|+\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\| \text { by triangle inequality } \\
& \leq\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|+\beta_{i}\|x-\boldsymbol{y}\| \text { by Lipschitz gradient }
\end{aligned}
$$

which implies $\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|-\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\| \leq \beta_{i}\|\boldsymbol{x}-\boldsymbol{y}\|$. And vice versa,

$$
\begin{aligned}
\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\| & =\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})+\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\| \\
& \leq\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|+\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\| \text { by triangle inequality } \\
& \leq\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|+\beta_{i}\|\boldsymbol{x}-\boldsymbol{y}\| \text { by Lipschitz gradient }
\end{aligned}
$$

which implies $\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|-\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\| \leq \beta_{i}\|\boldsymbol{x}-\boldsymbol{y}\|$. The two implications together prove the lemma. $\square$

Lemma 3. If $f_{i}^{A}\left(x_{i}, x_{-i}\right)=g_{i}(\boldsymbol{x})$ has a $\beta_{i}$-Lipschitz gradient, then

$$
\left|\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}-\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2}\right| \leq 3 \beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2}+2 \beta_{i}\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|\|\boldsymbol{x}-\boldsymbol{y}\| \forall x, y .
$$

Proof. The proof proceeds similarly to before. First,

$$
\begin{aligned}
\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2} & =\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})+\nabla_{y_{i}} g_{i}(\boldsymbol{y})-\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2} \\
& \leq\left(\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|+\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|\right)^{2} \text { by triangle inequality } \\
& =\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}+\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2}+2\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\| \\
& \leq\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}+\beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2}+2 \beta_{i}\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|\|x-\boldsymbol{y}\| \text { by Lipschitz gradient and Lemma } 2
\end{aligned}
$$

which implies $\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2}-\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2} \leq \beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2}+2 \beta_{i}\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|\|\boldsymbol{x}-\boldsymbol{y}\|$. And vice versa,

$$
\begin{aligned}
\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2} & =\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})+\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2} \\
& \leq\left(\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|+\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|\right)^{2} \text { by triangle inequality } \\
& =\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2}+\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2}+2\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\| \\
& \leq\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2}+\beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2}+2 \beta_{i}\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|\|x-\boldsymbol{y}\| \text { by Lipschitz gradient and Lemma } 2
\end{aligned}
$$

which implies $\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}-\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2} \leq \beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2}+2 \beta_{i}\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|\|\boldsymbol{x}-\boldsymbol{y}\|$. The two implications together imply

$$
\begin{aligned}
\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}-\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2} & \leq \beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2}+2 \beta_{i} \max \left\{\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|,\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|\right\}\|\boldsymbol{x}-\boldsymbol{y}\| \\
& \leq \beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2}+2 \beta_{i} \max \left\{\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|,\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|+\beta_{i}\|\boldsymbol{x}-\boldsymbol{y}\|\right\}\|\boldsymbol{x}-\boldsymbol{y}\| \\
& =3 \beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2}+2 \beta_{i}\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|\|\boldsymbol{x}-\boldsymbol{y}\|
\end{aligned}
$$

where the last inequality follows from Lemma 2. $\square$

Lemma 4. If $f_{i}^{A}\left(x_{i}, x_{-i}\right)=g_{i}(\boldsymbol{x})$ has a $\beta_{i}$-Lipschitz gradient, then there exists a $\Delta t>0$ sufficiently small s.t.

$$
\left\langle\nabla_{x_{i}} g_{i}(\boldsymbol{x}), \nabla_{x_{i}^{\prime}} g_{i}\left(\boldsymbol{x}^{\prime}\right)\right\rangle \geq\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}-\delta_{i} \Delta t-\gamma_{i} \Delta t^{2} \geq 0
$$

where $x_{i}^{\prime}=x_{i}-\Delta t \nabla_{x_{i}} g_{i}(\boldsymbol{x})$ for each $i, \Delta t>0, \delta_{i}=\beta_{i}\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\| \zeta, \gamma_{i}=2 \beta_{i}^{2} \zeta^{2}$, and $\zeta=\sqrt{\sum_{j}\left\|\nabla_{x_{j}} g_{j}(\boldsymbol{x})\right\|^{2}}$.
Proof. We begin with the assumption of a Lipschitz gradient which trivially implies the following:

$$
\begin{aligned}
\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\| & \leq \beta_{i}\|\boldsymbol{x}-\boldsymbol{y}\| \forall \boldsymbol{x}, \boldsymbol{y} \\
\Longrightarrow\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2} & \leq \beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2} \forall \boldsymbol{x}, \boldsymbol{y} .
\end{aligned}
$$

This, in turn, is equivalent to

$$
\begin{aligned}
\left\langle\nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y}), \nabla_{x_{i}} g_{i}(\boldsymbol{x})-\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\rangle & \leq \beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2} \forall \boldsymbol{x}, \boldsymbol{y} \\
=\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}+\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2}-2\left\langle\nabla_{x_{i}} g_{i}(\boldsymbol{x}), \nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\rangle & \leq \beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\| \|^{2} \forall \boldsymbol{x}, \boldsymbol{y} .
\end{aligned}
$$

Rearranging terms gives

$$
\left\langle\nabla_{x_{i}} g_{i}(\boldsymbol{x}), \nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\rangle \geq \frac{1}{2}\left[\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}+\left\|\nabla_{y_{i}} g_{i}(\boldsymbol{y})\right\|^{2}-\beta_{i}^{2}\|\boldsymbol{x}-\boldsymbol{y}\|^{2}\right] \forall \boldsymbol{x}, \boldsymbol{y} .
$$

Now let $y_{i}=x_{i}^{\prime}=x_{i}-\Delta t \nabla_{x_{i}} g_{i}(x)$ for each $i$. Lemma 3 implies

$$
\begin{aligned}
\left\|\nabla_{x_{i}^{\prime}} g_{i}\left(x^{\prime}\right)\right\|^{2} & \geq\left\|\nabla_{x_{i}} g_{i}(x)\right\|^{2}-3 \beta_{i}^{2}\|x-y\|^{2}-2 \beta_{i}\left\|\nabla_{x_{i}} g_{i}(x)\right\|\|x-y\| \\
& =\left\|\nabla_{x_{i}} g_{i}(x)\right\|^{2}-3 \beta_{i}^{2} \Delta t^{2} \underbrace{\sum_{j}\left\|\nabla_{x_{j}} g_{j}(x)\right\|^{2}}_{\zeta^{2}}-2 \beta_{i} \Delta t\left\|\nabla_{x_{i}} g_{i}(x)\right\| \underbrace{\sqrt{\sum_{j}\left\|\nabla_{x_{j}} g_{j}(x)\right\|^{2}}}_{\zeta} .
\end{aligned}
$$

Then

$$
\begin{aligned}
\left\langle\nabla_{x_{i}} g_{i}(\boldsymbol{x}), \nabla_{x_{i}^{\prime}} g_{i}\left(\boldsymbol{x}^{\prime}\right)\right\rangle & \geq \frac{1}{2}\left[\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}+\left\|\nabla_{x_{i}^{\prime}} g_{i}\left(x^{\prime}\right)\right\|^{2}-\Delta t^{2} \beta_{i}^{2} \sum_{j}\left\|\nabla_{x_{j}} g_{j}(\boldsymbol{x})\right\|^{2}\right] \\
& \geq \frac{1}{2}\left[2\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}-2 \beta_{i} \Delta t\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\| \zeta-3 \Delta t^{2} \beta_{i}^{2} \zeta^{2}-\Delta t^{2} \beta_{i}^{2} \zeta^{2}\right] \\
& =\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}-\Delta t \beta_{i}\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\| \zeta-2 \Delta t^{2} \beta_{i}^{2} \zeta^{2} \\
& =\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}-\delta_{i} \Delta t-\gamma_{i} \Delta t^{2}
\end{aligned}
$$

where $\delta_{i}=\beta_{i}\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\| \zeta$ and $\gamma_{i}=2 \beta_{i}^{2} \zeta^{2}$. Note that $\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2} \geq 0$ and if $\left\|\nabla_{x_{i}} g_{i}(\boldsymbol{x})\right\|^{2}=0$, then $\left\langle\nabla_{x_{i}} g_{i}(\boldsymbol{x}), \nabla_{x_{i}^{\prime}} g_{i}\left(\boldsymbol{x}^{\prime}\right)\right\rangle=0$. $\square$

Lemma 5. If $f_{i}^{A}\left(x_{i}, x_{-i}\right)=g_{i}(\boldsymbol{x})$ has a $\beta_{i}$-Lipschitz gradient, then

$$
f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right) \geq f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)+\left\langle\nabla_{x_{i}^{\prime}} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right), x_{i}-x_{i}^{\prime}\right\rangle-\frac{\beta_{i}}{2}\left\|x_{i}-x_{i}^{\prime}\right\|^{2}
$$

where $x_{i}^{\prime}=x_{i}-\Delta t \nabla_{x_{i}} g_{i}(x)$ for each $i$ and $\Delta t>0$.
Proof. Let $f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right)=h_{i}\left(x_{i}\right)$. We begin with the assumption of a Lipschitz gradient which implies the following:

$$
\begin{aligned}
\left\|\nabla_{x_{i}} h_{i}\left(x_{i}\right)-\nabla_{y_{i}} h_{i}\left(y_{i}\right)\right\| & \leq \beta_{i}\left\|x_{i}-y_{i}\right\| \forall x, \boldsymbol{y} \\
\Longrightarrow\left|h_{i}\left(x_{i}\right)-h_{i}\left(y_{i}\right)-\left\langle\nabla_{y_{i}} h_{i}\left(y_{i}\right), x_{i}-y_{i}\right\rangle\right| & \leq \frac{\beta_{i}}{2}\left\|x_{i}-y_{i}\right\|^{2} \forall \boldsymbol{x}, \boldsymbol{y} .
\end{aligned}
$$

This then implies

$$
h_{i}\left(x_{i}\right)=h_{i}\left(y_{i}\right)+\left\langle\nabla_{y_{i}} h_{i}\left(y_{i}\right), x_{i}-y_{i}\right\rangle+\kappa_{i}\left\|x_{i}-y_{i}\right\|^{2} \forall \boldsymbol{x}, \boldsymbol{y} \text { where } \kappa_{i} \in\left[-\frac{\beta_{i}}{2}, \frac{\beta_{i}}{2}\right]
$$

Rewriting with $f_{i}^{A}$ for clarity, letting $y_{i}=x_{i}^{\prime}=x_{i}-\Delta t \nabla_{x_{i}} g_{i}(\boldsymbol{x})$ for each $i$, and selecting the lower bound gives

$$
f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right) \geq f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)+\left\langle\nabla_{x_{i}^{\prime}} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right), x_{i}-x_{i}^{\prime}\right\rangle-\frac{\beta_{i}}{2}\left\|x_{i}-x_{i}^{\prime}\right\|^{2} .
$$ $\square$

Lemma 6. If every $f_{i}^{A}\left(x_{i}, x_{-i}\right)=g_{i}(\boldsymbol{x})$ has a $\beta_{i}$-Lipschitz gradient, then by Lemmas 4 and 5, there exists a $\Delta t$ such that

$$
\sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right) \geq \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)+\underbrace{a_{i}}_{\geq 0}
$$

where $x_{i}^{\prime}=x_{i}-\Delta t \nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})$ and $a_{i}=\left\|\nabla_{x_{i}} f_{i}^{A}\left(x_{i}, x_{-i}\right)\right\|^{2}-\delta_{i} \Delta t-\gamma_{i} \Delta t^{2}$ for each $i$.
Proof. Consider simultaneous gradient descent dynamics. Let $x_{i}^{\prime}=x_{i}-\Delta t \nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})$. Then by Lemmas 4 and 5, we find

$$
\begin{aligned}
f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right) & \geq f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)+\left\langle\nabla_{x_{i}^{\prime}} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right), x_{i}-x_{i}^{\prime}\right\rangle-\frac{\beta_{i}}{2}\left\|x_{i}-x_{i}^{\prime}\right\|^{2} \\
& =f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)+\Delta t\left\langle\nabla_{x_{i}^{\prime}} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right), \nabla_{x_{i}} f_{i}^{A}\left(x_{i}, x_{-i}\right)\right\rangle-\frac{\beta_{i}}{2}\left\|x_{i}-x_{i}^{\prime}\right\|^{2} \\
& =f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)+\Delta t\left\langle\nabla_{x_{i}^{\prime}} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right), \nabla_{x_{i}} f_{i}^{A}\left(x_{i}, x_{-i}\right)\right\rangle-\frac{\beta_{i}}{2} \Delta t^{2}\left\|\nabla_{x_{i}} f_{i}^{A}\left(x_{i}, x_{-i}\right)\right\|^{2} \\
& \geq f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)+\underbrace{\left\|\nabla_{x_{i}} f_{i}^{A}\left(x_{i}, x_{-i}\right)\right\|^{2} \Delta t-\xi_{i} \Delta t^{2}-\gamma_{i} \Delta t^{3}}_{a_{i}}
\end{aligned}
$$

where $\xi_{i}=\delta_{i}+\frac{\beta_{i}}{2}\left\|\nabla_{x_{i}} f_{i}^{A}\left(x_{i}, x_{-i}\right)\right\|^{2}$. The parameters $\xi_{i}$ and $\gamma_{i}$ are bounded, therefore, there exists a $\Delta t>0$ small enough such that $a_{i} \geq 0$. $\square$

Theorem 3 (Local Smoothness). Given $n$ losses, $f_{i}^{A}(\boldsymbol{x}), i \in\{1, \ldots, n\}$, with $\beta_{i}$-Lipschitz gradients there exists a $\Delta t>0$ sufficiently small such that the game defined by these losses is smooth only if

$$
\sum_{i=1}^{n} a_{i} \leq \lambda \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}\right)+(\mu-1) \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right) \forall x_{i}
$$

where $x_{i}^{\prime}=x_{i}-\Delta t \nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})$ and $a_{i}=\left\|\nabla_{x_{i}} f_{i}^{A}\left(x_{i}, x_{-i}\right)\right\|^{2} \Delta t-\xi_{i} \Delta t^{2}-\gamma_{i} \Delta t^{3} \geq 0$. Note this is a necessary, not sufficient condition for a game to be globally smooth.

Proof. Plugging Lemma 6 into the original definition of smoothness for $x_{i}^{\prime}=x_{i}-\Delta t \nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})$ and $\Delta t$ sufficiently small gives

$$
\sum_{i=1}^{n} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)+a_{i} \leq \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right) \leq \lambda \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}\right)+\mu \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right) .
$$

Rearranging the outer terms of the inequalities gives

$$
\sum_{i=1}^{n} a_{i} \leq \lambda \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}\right)+(\mu-1) \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right) .
$$ $\square$

Note this is different than the definition of local smoothness in [47].
Theorem 4. Given $n$ losses, $f_{i}^{A}(\boldsymbol{x}), i \in\{1, \ldots, n\}$, with $\beta_{i}$-Lipschitz gradients there exists a $\Delta t>0$ sufficiently small such that the utilitarian local price of anarchy of the game (to $\mathcal{O}\left(\Delta t^{2}\right)$ ) is upper bounded by

$$
\rho \leq \max _{i}\left\{1+\Delta t \operatorname{ReLU}\left(\frac{d}{d t} \log \left(f_{i}^{A}(x)\right)+\frac{\left\|\nabla_{x_{i}} f_{i}^{A}(x)\right\|^{2}}{f_{i}^{A}(x) \bar{\mu}}\right)\right\}
$$

where $i$ indexes each agent and $\bar{\mu}$ is a user defined nonnegative scalar.
Proof. To ease exposition, let $b_{i}=f_{i}^{A}\left(x_{i}, x_{-i}\right)$ and $c_{i}=f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)$ so that local smoothness becomes

$$
\sum_{i=1}^{n} a_{i} \leq \lambda \sum_{i=1}^{n} b_{i}+(\mu-1) \sum_{i=1}^{n} c_{i} .
$$

If each agent $i$ ensures local individual smoothness is satisfied, i.e.,

$$
a_{i} \leq \lambda_{i} b_{i}+\left(\mu_{i}-1\right) c_{i},
$$

then this is sufficient to satisfy local smoothness

$$
\sum_{i=1}^{n} a_{i} \leq \max _{i}\left\{\lambda_{i}\right\} \sum_{i=1}^{n} b_{i}+\left(\max _{i}\left\{\mu_{i}\right\}-1\right) \sum_{i=1}^{n} c_{i} .
$$

Rearranging inequality 74 and letting $\hat{\mu}_{i}=1-\mu_{i}, \hat{a}_{i}=a_{i} / b_{i}$, and $\hat{c}_{i}=c_{i} / b_{i}$ gives

$$
\begin{aligned}
\lambda_{i} & \geq \frac{a_{i}}{b_{i}}-\left(\mu_{i}-1\right) \frac{c_{i}}{b_{i}} \\
\lambda_{i} & \geq \hat{a}_{i}+\hat{\mu}_{i} \hat{c}_{i}
\end{aligned}
$$

Let each agent $i$ attempt to measure the local price of anarchy given the losses it observes on its trajectory and call this measure $\rho_{i}$. Then

$$
\begin{aligned}
\rho_{i} & =\inf _{\lambda_{i}, \hat{\mu}_{i}}\left[\frac{\lambda_{i}}{\hat{\mu}_{i}}\right] \\
& \text { s.t. } \\
\lambda_{i} & \geq \hat{a}_{i}+\hat{c}_{i} \hat{\mu}_{i} \\
\lambda_{i} & \geq \hat{\mu}_{i} \\
\hat{\mu}_{i} & >0 \\
\hat{\mu}_{i} & \leq \bar{\mu}
\end{aligned}
$$

where constraint 80 ensures local individual smoothness, constraint 81 encodes that price of anarchy $\geq 1$ by definition, and constraint 82 is required by the original conditions on $\mu$ for smoothness. Note that including an additional constraint for $\lambda_{i}>0$ would be redundant and so is omitted. Constraint 83 is optional and included to encode a prior by the agents on the smoothness parameters.

Recall that $\hat{a}_{i}$ and $\hat{c}_{i}$ are both non-negative; $\hat{c}_{i}$ controls the slope of constraint 80 . We can solve this optimization in closed form for the four distinct cases outlined in Figure 10.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-16.jpg?height=266&width=1581&top_left_y=284&top_left_x=271)
Figure 10: From left to right: a) $\left.\left.\hat{c}_{i}>1, \mathbf{b}\right) \hat{c}_{i}=1, \mathbf{c}\right) \hat{c}_{i}<1$ and $\left.\hat{c}_{i}+\frac{\hat{a}_{i}}{\bar{\mu}} \leq 1, \mathbf{d}\right) \hat{c}_{i}<1$ and $\hat{c}_{i}+\frac{\hat{a}_{i}}{\bar{\mu}}>1$.

Figure 10 shows $\hat{\mu}$ always leads to $\operatorname{minimal} \rho_{i}$ at $\bar{\mu}$, therefore $\max _{i}\left\{\mu_{i}\right\}=\max _{i}\left\{1-\hat{\mu}_{i}\right\}=1-\bar{\mu}$. And so $\rho \leq \frac{\max _{i}\left\{\lambda_{i}\right\}}{\bar{\mu}}=\max _{i}\left\{\rho_{i}\right\}=$ $\max \left(1, \frac{\max _{i}\left\{\hat{a}_{i}+\bar{\mu} \hat{c}_{i}\right\}}{\bar{\mu}}\right)=\max \left(1, \max _{i}\left\{\frac{\hat{a}_{i}}{\bar{\mu}}+\hat{c}_{i}\right\}\right)$. Assuming $\bar{\mu}$ is large allows us to approximate with $\max \left(1, \max _{i}\left\{\hat{c}_{i}\right\}\right)$, so the local price of anarchy is determined by the largest increase in loss over all the agents; if all losses are decreasing, the local price of anarchy is 1.

In summary, if $\hat{c}_{i}<1$ and $\bar{\mu} \geq \frac{\hat{a}_{i}}{1-\hat{c}_{i}}$ (the intersection points of constraints 80 and 81), then $\rho_{i}=1$. The latter inequality, $\frac{\hat{a}_{i}}{1-\hat{c}_{i}} \leq \bar{\mu}$, can be rewritten as $\hat{c}_{i} \leq 1-\frac{\hat{a}_{i}}{\bar{\mu}}$. Alternatively, if $\hat{c}_{i}=1$ and $\bar{\mu} \rightarrow \infty$ (i.e., constraint 83 is omitted), $\rho_{i}$ also equals 1. In all other cases, $\rho_{i}=\frac{\hat{a}_{i}}{\bar{\mu}_{i}}+\hat{c}_{i}$. If we assume $\hat{a}_{i}>0$ (i.e., $\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})\right\|>0$ ), we can reduce the cases above to

$$
\begin{cases}\rho_{i}=1, & \text { if } \hat{c}_{i} \leq 1-\frac{\hat{a}_{i}}{\bar{\mu}} \\ \rho_{i}=\hat{c}_{i}+\frac{\hat{a}_{i}}{\bar{\mu}}, & \text { else. }\end{cases}
$$

Let $\epsilon_{i}=\frac{\hat{a}_{i}}{\bar{\mu}}>0$, then the two cases can be rewritten succinctly as

$$
\rho_{i}=\max \left(1, \hat{c}_{i}+\epsilon_{i}\right) .
$$

If we expand $\hat{c}_{i}$ as a series we find

$$
\begin{aligned}
\hat{c}_{i} & =\frac{f_{i}^{A}\left(\boldsymbol{x}^{\prime}\right)}{f_{i}^{A}(\boldsymbol{x})} \\
& =\frac{f_{i}^{A}(\boldsymbol{x})+\frac{d f_{i}^{A}(\boldsymbol{x})}{d t} \Delta t}{f_{i}^{A}(\boldsymbol{x})}+O\left(\Delta t^{2}\right) \\
& =1+\frac{\frac{d f_{i}^{A}(\boldsymbol{x})}{d t}}{f_{i}^{A}(\boldsymbol{x})} \Delta t+O\left(\Delta t^{2}\right) .
\end{aligned}
$$

Therefore, to $\mathcal{O}\left(\Delta t^{2}\right)$,

$$
\begin{aligned}
\rho_{i} & =\max (1,1+[\frac{\frac{d f_{i}^{A}(\boldsymbol{x})}{d t}}{f_{i}^{A}(\boldsymbol{x})}+\overbrace{\left.\left.\frac{\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})\right\|^{2}}{f_{i}^{A}\left(x_{i}, x_{-i}\right) \bar{\mu}}\right] \Delta t\right)}^{\epsilon_{i}} \\
& =1+\Delta t \max \left(0, \frac{\frac{d f_{i}^{A}(\boldsymbol{x})}{d t}}{f_{i}^{A}(\boldsymbol{x})}+\frac{\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})\right\|^{2}}{f_{i}^{A}\left(x_{i}, x_{-i}\right) \bar{\mu}}\right) \\
& =1+\Delta t \operatorname{ReLU}\left(\frac{d}{d t} \log \left(f_{i}^{A}(\boldsymbol{x})\right)+\frac{\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})\right\|^{2}}{f_{i}^{A}\left(x_{i}, x_{-i}\right) \bar{\mu}}\right) \\
& =1+\Delta t \operatorname{ReLU}\left(\frac{d}{d t} \log \left(f_{i}^{A}(\boldsymbol{x})\right)\right) \text { as } \bar{\mu} \rightarrow \infty
\end{aligned}
$$ $\square$

The following lemma establishes that the proposed bound may be tight in some games although we do not conjecture that this bound is at all tight in general.

Lemma 7. The local $\rho$ bound with $\mu \rightarrow \infty$ in equation 72 is tight for some games.
Proof. Consider the two player game with loss functions $f_{1}\left(x_{1}\right)=x_{1}-\kappa x_{2}$ and $f_{2}\left(x_{2}\right)=x_{2}-\kappa x_{1}$ for players 1 and 2 respectively with $\kappa>1$. Assume the player strategies are constrained to the line segment $x_{1}(\tau)=x_{1}-\tau \Delta t$ and $x_{2}(\tau)=x_{2}-\tau \Delta t$ with $\tau \in[0,1]$. Also, let $x_{1}=x_{2}$ and recall each player is assumed to run gradient descent

Then $\frac{d f_{1}}{d t}=\frac{\partial f_{1}}{\partial x_{1}} \frac{d x_{1}}{d t}+\frac{\partial f_{1}}{\partial x_{2}} \frac{d x_{2}}{d t}=\kappa-1>0$. Similarly, $\frac{d f_{2}}{d t}=\kappa-1$. Given $x_{1}=x_{2}$, the price of anarchy bound simplifies to $1+$ $\Delta t \operatorname{ReLU} \frac{d}{d t} \log \left(f_{i}^{A}(\boldsymbol{x})\right)=1+\Delta t \operatorname{ReLU} \frac{d / d t f_{i}^{A}(\boldsymbol{x})}{f_{i}^{A}(\boldsymbol{x})}=1+\Delta t \frac{\kappa-1}{f_{i}(\boldsymbol{x})}$.

Also, $f_{1}(x(\tau))=x_{1}-\tau \Delta t-\kappa\left(x_{2}-\tau \Delta t\right)=x_{1}-\kappa x_{2}-\tau \Delta t(1-\kappa)=f_{1}(\boldsymbol{x})+\tau \Delta t(\kappa-1)$. Likewise, $f_{2}(x(\tau))=f_{2}(\boldsymbol{x})+\tau \Delta t(\kappa-1)$. By inspection, the Nash occurs where $x_{1}$ and $x_{2}$ are minimal along the segment at $\tau=1$, so $x_{1}^{*}=x_{1}-\Delta t$ and $x_{2}^{*}=x_{2}-\Delta t$. The values at Nash are $f_{1}\left(x^{*}\right)=f_{1}(x)+\Delta t(\kappa-1)$ and $f_{2}(x(\tau))=f_{2}(x)+\Delta t(\kappa-1)$. In contrast, optimal group loss, $\min _{x_{1}, x_{2}}(1-\kappa)\left(x_{1}(\tau)+x_{2}(\tau)\right)$, occurs at $\tau=0$ and with values of $f_{1}(\boldsymbol{x})$ and $f_{2}(\boldsymbol{x})$. This implies the true price of anarchy is $1+\Delta t \frac{2(\kappa-1)}{f_{1}(\boldsymbol{x})+f_{2}(\boldsymbol{x})}$. Given $x_{1}=x_{2}$, the true price of anarchy simplifies to $1+\Delta t \frac{\kappa-1}{f_{i}(\boldsymbol{x})}$ which is the same as the upper bound. $\square$

The goal of this work is to derive an approximate proxy that can be both easily estimated and optimized. The bound we derive relies on first order information. It would be interesting to tighten the bound with second order information or by computing the price of anarchy for an appropriate polymatrix approximation to the game.

## D. 1 Accommodating Negative Loss Functions

In experiments, we replace the second term, $\epsilon_{i}$, with a constant hyperparameter $\epsilon$ :

$$
\rho_{i}=1+\Delta t \operatorname{ReLU}\left(\frac{d}{d t} \log \left(f_{i}^{A}(x)\right)+\epsilon\right) .
$$

The log term appears due to price of anarchy being defined as the worst case Nash total loss divided by the minimal total loss. Although we have not defined an alternative price of anarchy, it is reasonable to believe one which defines the price of anarchy additively might drop the log term, leading to minimizing the following:

$$
\begin{aligned}
\hat{c}_{i} & =f_{i}^{A}\left(x^{\prime}\right)-f_{i}^{A}(x) \\
& =f_{i}^{A}(x)+\frac{d f_{i}^{A}(x)}{d t} \Delta t-f_{i}^{A}(x)+O\left(\Delta t^{2}\right) \\
& =\frac{d f_{i}^{A}(x)}{d t} \Delta t+O\left(\Delta t^{2}\right)
\end{aligned}
$$

so that

$$
\rho_{i}=\Delta t \operatorname{ReLU}\left(\frac{d}{d t} f_{i}^{A}(x)+\tilde{\epsilon}\right)
$$

where $\tilde{\epsilon}_{i} \approx \frac{\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})\right\|^{2}}{\tilde{\mu}}$ is replaced in experiments with a constant hyperparameter, $\tilde{\epsilon}$ as before. This objective is appealing as it does not require losses to be positive.
D.1.1 Multiplicative vs Additive Price of Anarchy. In §2.5, we proposed an alternative gradient direction to the one derived in equation 9. This was a pragmatic change to make D3C amenable to games with negative loss, but may have appeared theoretically unappealing to the reader. Here, we show that the price of anarchy, as a multiplicative ratio, is already a somewhat arbitrary and non-robust choice.

Specifically, the price of anarchy of a game is not invariant to a global offset to the loss functions. Let the original price of anarchy of a game be $\frac{a}{b}$. Consider adding a constant $c$ to each of the $n$ losses in the game; note this does not change the locations of the Nash equilibrium or the total loss minimizer. However, the new price of anarchy becomes $\frac{a+n c}{b+n c} \rightarrow 1$ as $c \rightarrow \infty$. On the other hand, let $c \rightarrow-b / n$ from the right. Then the new price of anarchy approaches infinity. In summary, the price of anarchy, as defined multiplicatively, can be made arbitrarily large or small by adding a constant to each loss function in the game.

By removing the log term from the gradient, $\nabla_{A_{i}} \rho_{i}$, we effectively removed this effect. Lastly, the most important and general part of gradient direction, $\nabla_{A_{i}} \rho_{i}$, is the the Improve-Stay, Suffer-Shift component which is retained in $\tilde{\nabla}_{A_{i}} \rho_{i}$.
D.1.2 Why Minimize $\frac{d}{d t} f_{i}^{A}(\boldsymbol{x})$ w.r.t. $A_{i}$ ? Why Not $\frac{d}{d t} f_{i}(\boldsymbol{x})$ ? The local price of anarchy is defined using the time derivative of the transformed loss. Instead, can agents minimize the time derivative of their original loss w.r.t. $A_{i}$ ? Note the dependence on $A_{i}$ appears in the time derivative terms through the update dynamics, e.g. $\frac{d x_{i}}{d t}=\frac{d x_{i}}{d t}(A)$.

In our loss mixing model, agent $i$ can influence the update of agent $j$ directly through $A_{i}$. This occurs because the transformed losses are computed using $A^{\top}$ and so $A_{i j}$ is used to re-mix agent $j$ 's loss. This allows agent $i$ to affect the $h\left(\frac{d x_{j \neq i}}{d t}\right)$ terms mentioned back in §B. 2 and §B.3, circumventing the issues originally discussed in those sections.

However, we conducted experiments on the prisoner's dilemma using this approach, and although minimizing $\frac{d}{d t} f_{i}(\boldsymbol{x})$ w.r.t. $A_{i}$ worked for the 2-player variant, it failed to minimize the price of anarchy for 3, 5, or 10 players. Therefore, we discontinued its use in further experiments.

## D. 2 Egalitarian Price of Anarchy

If the objective of interest is egalitarian rather than utilitarian, then a game is $(\lambda, \mu)$-smooth instead if:

$$
\sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right) \leq \lambda \max _{i} f_{i}^{A}\left(x_{i}, x_{-i}\right)+\mu \max _{i} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)
$$

for all $\boldsymbol{x}, \boldsymbol{x}^{\prime} \in \mathcal{X}$ where $\lambda>0, \mu<1$, and $\max _{i} f_{i}^{A}(\boldsymbol{x})$ is assumed to be non-negative for any $\boldsymbol{x} \in \mathcal{X}$.
The price of anarchy, $\rho_{e}$, gives the ratio of the worst case Nash max-loss to the minimal max-loss:

$$
\begin{aligned}
\rho & =\frac{\max \mathcal{X}^{*} \max _{i} f_{i}^{A}\left(x^{*}\right)}{\min \max _{i} f_{i}^{A}(\boldsymbol{x})} \geq 1 \\
& \leq \inf _{\lambda>0, \mu<1}\left[\frac{\lambda}{1-\mu}\right]
\end{aligned}
$$

where $\boldsymbol{x}^{*}$ is an element of the set of Nash equilibria, $\mathcal{X}^{*}$.
Theorem 5. Given $n$ losses, $f_{i}^{A}(\boldsymbol{x}), i \in\{1, \ldots, n\}$, with $\beta_{i}$-Lipschitz gradients there exists a $\Delta t>0$ sufficiently small such that the local egalitarian price of anarchy of the game (to $O\left(\Delta t^{2}\right)$ ) is upper bounded by

$$
\rho_{e} \leq 1+\Delta t \operatorname{ReLU}\left(\frac{d}{d t} \log \left(\max _{i}\left\{f_{i}^{A}(\boldsymbol{x})\right\}\right)+\frac{\sum_{i=1}^{n}\left\|\nabla_{x_{i}} f_{i}^{A}(\boldsymbol{x})\right\|^{2}}{\bar{\mu} \max _{i} f_{i}^{A}(\boldsymbol{x})}\right) .
$$

where $i$ indexes each agent and $\bar{\mu}$ is a user defined nonnegative scalar.
Proof. By Lemma 6,

$$
\sum_{i=1}^{n} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)+a_{i} \leq \sum_{i=1}^{n} f_{i}^{A}\left(x_{i}, x_{-i}^{\prime}\right) \leq \lambda \max _{i} f_{i}^{A}\left(x_{i}, x_{-i}\right)+\mu \max _{i} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right) .
$$

Rearranging the outer terms of the inequalities gives

$$
\begin{aligned}
\sum_{i=1}^{n} a_{i} & \leq \lambda \max _{i} f_{i}^{A}\left(x_{i}, x_{-i}\right)+\mu \max _{i} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)-\sum_{i=1}^{n} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right) \\
& \leq \lambda \max _{i} f_{i}^{A}\left(x_{i}, x_{-i}\right)+(\mu-1) \max _{i} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right) \\
\Longrightarrow a & \leq \lambda b+(\mu-1) c .
\end{aligned}
$$

where $a=\sum_{i=1}^{n} a_{i}, b=\max _{i} f_{i}^{A}\left(x_{i}, x_{-i}\right)$, and $c=\max _{i} f_{i}^{A}\left(x_{i}^{\prime}, x_{-i}^{\prime}\right)$. The proof proceeds as before in the utilitarian case except the price of anarchy does not decompose into a max over agent-centric estimates. $\square$

## E DESCRIPTION OF GAMES IN EXPERIMENTS

We describe the traffic network and prisoner's dilemma games in detail here. We point the reader to [11] for further details of Coins and [23] for Cleanup.

## E. 1 Generating Networks that Exhibit Braess's Paradox

In order to randomly generate a traffic network exhibiting Braess's paradox, it is sufficient to guarantee two properties. One is that the shortcut route is a strictly dominant path (shorter commute time). This ensures all agents take the shortcut in the Nash equilibrium. The other is that there exists a joint strategy avoiding the shortcut with lower total commute time than all agents taking the shortcut. We assume there are four drivers.

The shortcut, SABE, is a strictly dominant (strictly shorter commute) if

$$
\begin{aligned}
F n_{s a}+G n_{b e} & +E<F n_{s a}+C \\
F n_{s a}+G n_{b e} & +E<G n_{b e}+D \\
\Longrightarrow & E<\min \left\{C-G n_{b e}, D-F n_{s a}\right\} \\
\Longrightarrow & G<\frac{C}{n_{b e}} \text { which is ensured if } C>4 G \\
\Longrightarrow & F<\frac{C}{n_{s a}} \text { which is ensured if } D>4 F
\end{aligned}
$$

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-19.jpg?height=404&width=462&top_left_y=284&top_left_x=831)
Figure 11: A theoretical traffic nework with congestion parameters, $F$ and $G$, and constant commute time parameters $C, D$, and E.

And there exists a pure joint strategy with at least $\Delta$ less total commute time if

$$
\begin{aligned}
\tau_{N a s h} & =4(4(F+G)+E) \\
\tau_{O p t} & =\underset{n_{s a} \in\{1,2,3\}, n_{b e}=4-n_{s a}}{\arg \min }\left\{n_{s a}\left(F n_{s a}+C\right)+n_{b e}\left(G n_{b e}+D\right)\right\} \\
\tau_{N a s h}>\tau_{O p t}+\Delta & \Longrightarrow E>\frac{\tau_{o p t}+\Delta}{4}-4(F+G) .
\end{aligned}
$$

So we can randomly generate a Braess network with Algorithm 4.

```
Algorithm 4 gen_braess
    fail ← True
    while fail do
        \(F \sim\{1, \ldots, 20\}\)
        \(G \sim\{1, \ldots, 20\}\)
        \(C \sim\{4 G+10, \ldots, 4 G+20\} \triangleright 10\) is an arbitrary buffer
        \(D \sim\{4 F+10, \ldots, 4 F+20\} \triangleright 20\) is an arbitrary upper limit
        \(\tau_{O p t} \leftarrow \arg \min _{n_{s a} \in\{1,2,3\}, n_{b e}=4-n_{s a}}\left\{n_{s a}\left(F n_{s a}+C\right)+n_{b e}\left(G n_{b e}+D\right)\right\}\)
        \(E_{\text {min }}=\max \left\{\frac{\tau_{\text {Opt }}+\Delta}{4}-4(F+G), 0\right\}\)
        \(E_{\text {max }}=\min \{C-4 G, D-4 F\}\)
        if \(E_{\text {min }}<E_{\text {max }}\) then
            fail ← False
            \(E \sim\left\{E_{\min }, \ldots, E_{\max }\right\}\)
        end if
    end while
    Output: \(C, D, E, F, G\)
```

The expected commute times for this Braess network can be computed exactly given stochastic commuting policies. Consider a network with four drivers and let $x_{i j}$ specify the probability of driver $i$ taking route $j$ through the network. Then let

$$
\boldsymbol{x}=\left[\begin{array}{c}
x_{11} \\
x_{12} \\
x_{13} \\
\vdots \\
x_{41} \\
x_{42} \\
x_{43}
\end{array}\right], \boldsymbol{b}=\left[\begin{array}{c}
C \\
D \\
E
\end{array}\right], M=\left[\begin{array}{ccc}
F & 0 & F \\
0 & G & G \\
F & G & F+G
\end{array}\right] \succeq 0, \boldsymbol{b}_{r}=\left[\begin{array}{c}
\boldsymbol{b} \\
\boldsymbol{b} \\
\boldsymbol{b} \\
\boldsymbol{b}
\end{array}\right], M_{r}=\left[\begin{array}{c}
M \\
M \\
M \\
M
\end{array}\right], I=\left[\begin{array}{ccc}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 1
\end{array}\right]
$$

and let

$$
S=\left[\begin{array}{llll}
\boldsymbol{I} & \boldsymbol{I} & \boldsymbol{I} & \boldsymbol{I}
\end{array}\right], A_{i}=\left[\begin{array}{cccc}
\mathbb{1}(i==1) \boldsymbol{I} & \mathbf{0} & \mathbf{0} & \mathbf{0} \\
\mathbf{0} & \mathbb{1}(i==2) \boldsymbol{I} & \mathbf{0} & \mathbf{0} \\
\mathbf{0} & \mathbf{0} & \mathbb{1}(i==3) \boldsymbol{I} & \mathbf{0} \\
\mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbb{1}(i==4) \boldsymbol{I}
\end{array}\right] .
$$

Then $\boldsymbol{\tau}_{r}=M_{r} S \boldsymbol{x}+\boldsymbol{b}_{r}$ gives commute time for each path replicated for four agents:

$$
\begin{aligned}
\boldsymbol{\tau}_{r} & =M_{r} S \boldsymbol{x}+\boldsymbol{b}_{r} \\
& =\left[\begin{array}{c}
\text { top route time for player 1 } \\
\text { bottom route time for player 1 } \\
\text { shortcut time for player 1 } \\
\vdots \\
\text { top route time for player 4 } \\
\text { bottom route time for player 4 } \\
\text { shortcut time for player 4 }
\end{array}\right] .
\end{aligned}
$$

The expected commute time for agent 1 is just the inner product of the first 3 entries of this vector with agent 1's policy. We use the matrix $A_{i}$ to effectively select the appropriate commute times from $\tau_{r}$. Continuing, let

$$
\begin{aligned}
Q_{i} & =A_{i}^{\top} M_{r} S \\
d_{i} & =A_{i}^{\top} b_{r}=A_{i} b_{r} \\
C_{i} & =\operatorname{Cov}\left(x_{i}\right)=\operatorname{diag}\left(x_{i}\right)-x_{i} x_{i}^{\top} \\
C & =\operatorname{Cov}(x)=\text { block_diag }\left(C_{i}\right) .
\end{aligned}
$$

We can now write agent $i$ 's loss as

$$
\begin{aligned}
l_{i}(\boldsymbol{x}) & =\left(A_{i} \boldsymbol{x}\right)^{\top} \boldsymbol{\tau}_{r} \\
& =\boldsymbol{x}^{\top} Q_{i} \boldsymbol{x}+d_{i}^{\top} \boldsymbol{x} \\
\mathbb{E}\left[l_{i}(\boldsymbol{x})\right] & =\mathbb{E}\left[\boldsymbol{x}^{\top} Q_{i} \boldsymbol{x}\right]+d_{i}^{\top} \boldsymbol{x} \\
& =\operatorname{Tr}\left(Q_{i} C\right)+\boldsymbol{x}^{\top} Q_{i} \boldsymbol{x}+d_{i}^{\top} \boldsymbol{x} \\
& =\operatorname{Tr}\left(M C_{i}\right)+\boldsymbol{x}^{\top} Q_{i} \boldsymbol{x}+d_{i}^{\top} \boldsymbol{x}
\end{aligned}
$$

which is easily amenable to analysis and makes the fact that the loss is quadratic, readily apparent.

## E. 2 A Reformulation of the Prisoner's Dilemma

In an $n$-player prisoner's dilemma, each player must decide to defect or cooperate with each of the other players creating a combinatorial action space of size $2^{n-1}$. This requires a payoff tensor with $2^{n(n-1)}$ entries. Instead of generalizing prisoner's dilemma [42] to $n$ players using $n$th order tensors, we translate it to a game with convex loss functions. Figure 12 shows how we can accomplish this. Generalizing this

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-20.jpg?height=567&width=651&top_left_y=1656&top_left_x=741)
Figure 12: A reformulation of the prisoner's dilemma using convex loss functions instead of a normal form payoff table.

to $n$ players, we say that for all $i, j, k$ distinct, 1) player $i$ wants to defect against player $j, 2$ ) player $i$ wants player $j$ to defect against player $k$, and 3) player $i$ wants player $j$ to cooperate with itself. In other words, each player desires a free-for-all with the exception that no one attacks it. See §E. 2 for more details.

For example, we can define the vector of loss functions succinctly for three players with

$$
f(x)=\sum_{\text {columns }}\left[\left(\left[\begin{array}{l}
x^{\top} \\
x^{\top} \\
x^{\top}
\end{array}\right]-C\right)^{2}\right]
$$

where $\boldsymbol{x}=\left[x_{i j}\right]$ is a column vector ( $i \in[1, n], j \in[1, n-1]$, construct $\boldsymbol{x}$ as a matrix and then flatten in major-row order) containing the player strategies, $C$ is an $n \times n(n-1)$ matrix with entries that either equal 0 or $c \in \mathbb{R}^{+}$, and the exponentation, $(\cdot)^{2}$, is performed elementwise.

More specifically, $C$ is a circulant matrix with column order reversed. For example, the matrix $C$ associated with the three player game is

$$
C=\left[\begin{array}{llllll}
0 & 0 & c & 0 & 0 & c \\
0 & c & 0 & 0 & c & 0 \\
c & 0 & 0 & c & 0 & 0
\end{array}\right]
$$

where $c>0$. Setting $x_{i j}=0$ encodes that player $i$ has defected against its $j$ th opponent. In the first row of $C$ above, the first two entries can be read as player 1 is incentivized to defect against players 2 and 3. The next two entries state that player 1 receives a penalty if player 2 doesn't cooperate, but wants player 2 to defect against player 3. The final two entries state that player 1 receives a penalty if player 3 doesn't cooperate, but wants player 3 to defect against player 2. The matrix, $C$, can be constructed for $n$-player games with numpy [39] as

```
row = numpy.array(([0]*(n-1)+[c])*(n-1))[::-1]
C = scipy.linalg.circulant(row1)[:n,::-1]
```

Note that this matrix is of size $n \times n(n-1)$ containing $\mathcal{O}\left(n^{3}\right)$ entries.
The minimal total loss for this problem is $(n-1)^{2} c^{2}$ and occurs at $x_{i j}=\frac{c}{n}$ :

$$
\begin{aligned}
f_{\text {total }} & =1^{\top} \vec{f}(x)=\sum_{i=1}^{n} \sum_{j=1}^{n-1}(n-1) x_{i j}^{2}+\left(x_{i j}-c\right)^{2} \\
\frac{\partial f_{\text {total }}}{\partial x_{i j}} & =2(n-1) x_{i j}+2\left(x_{i j}-c\right)=0 \\
\Longrightarrow x_{i j} & =\frac{c}{n} \\
\Longrightarrow f_{\text {total }} & =n(n-1)\left[\frac{(n-1) c^{2}}{n^{2}}+\frac{(n-1)^{2} c^{2}}{n^{2}}\right]=(n-1)^{2} c^{2} .
\end{aligned}
$$

Nash occurs at the origin. This can be quickly derived by leveraging variational inequality theory [15, 35] and noticing that the Jacobian of gradient descent dynamics is $2 I$, hence strongly monotone. Strongly monotone variational inequalities have unique a Nash equilibrium coinciding with the strategy set at which the gradients are all zero (assuming this point lies in X). The total loss at Nash $\left(x_{i j}=0\right)$ is $n(n-1) c$ by inspection.

## E.2.1 Cooperation Robust to Mavericks.

Proposition E.1. In heterogeneous populations containing both D3C agents and selfish (gradient descent) agents, D3C agents end up with strictly lower loss when playing the proposed reformulation of the prisoner's dilemma.

Proof. Note that player $i$ controls variables $x_{i j}$ and suffers loss $f_{i}(\boldsymbol{x})$. Assume some subset of the players defect and play some fixed strategy. Let this subset be the players 1 through $m$ w.l.o.g. because the player losses are symmetric. The remaining player (non-defector) losses can be rewritten as

$$
f_{i>m}(x)=f\left(x \mid C_{\{i>m, j>m(n-1)\}}\right)+\mathcal{K}
$$

where $\mathcal{K}$ is some vector-valued constant independent of these non-defectors' strategies. Due to the structure of $C$, the losses that remain simply represent a $(n-m)$-player prisoner's dilemma. To see this, consider player 1 defecting in a 3-player prisoner's dilemma, i.e., consider the $C_{\{i>1, j>2\}}$ submatrix. The loss functions for players 2 and 3 depend in exactly the same way on the variables $x_{21}$ and $x_{32}$, i.e., $\left(x_{21}-0\right)^{2}+\left(x_{32}-0\right)^{2}+\cdots$, therefore, they will both agree on setting $x_{21}=x_{32}=0$. The game that remains is exactly the 2-player prisoner's dilemma between players 2 and 3. So assuming these players run our proposed algorithm (D3C), they will converge to minimizing total loss of this subgame.

Of particular interest is the case where the defectors naively play fixed selfish strategies, i.e., $x_{i j}=0$. In this case, cooperating agents not only achieve lower subgroup loss, but also lower individual loss.

Recall that the loss for each player when all defect (naive selfish play implies $x_{i j}=0$ ) is $n-1$. If only a subset of players defect and the remaining cooperate, the defectors achieve losses greater than $n-1-$ this can be seen from the fact that $x_{i j}=0$ is a strict Nash. Therefore, if we show that a cooperator's loss is less than $n-1$, we prove that cooperators outperform defectors.

Each defector adds 1 to the loss of a cooperator and the loss due to the cooperators' subgame prisoner's dilemma is $\frac{(n-m-1)^{2}}{n-m}$ (equation 132). Therefore, the loss of a cooperator is $m+\frac{(n-m-1)^{2}}{n-m}$. The loss of a defector is always greater:

$$
\begin{aligned}
\underbrace{(n-1)}_{\text {defector }}-\underbrace{m-\frac{(n-m-1)^{2}}{n-m}}_{\text {cooperator }} & =(n-m-1)-\frac{(n-m-1)^{2}}{n-m} \\
& =\frac{(n-m)(n-m-1)-(n-m-1)^{2}}{n-m}=\frac{n-m-1}{n-m}>0
\end{aligned}
$$ $\square$

## F ADDITIONAL EXPERIMENTS

We present additional results on four RL experiments, one small game as another counterargument to welfare-maximization, and a negative result for local $\rho$-minimization (which D3C is an instance of).

## F. 1 Prisoner's Dilemma

Figures 13 and 14 further support that D3C with a randomly initialized strategy successfully minimizes the price of anarchy. In contrast, gradient descent learners provably converge to Nash at the origin with $\rho=\frac{n}{c(n-1)}$. The price of anarchy grows unbounded as $c \rightarrow 0$.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-22.jpg?height=307&width=814&top_left_y=1036&top_left_x=655)
Figure 13: Prisoner's Dilemma ( $n=2, c=1, \rho=2$ )-Convergence to $\rho=1$ (left) and the unique optimal joint strategy (right) over 1000 runs. The shaded region captures $\pm 1$ standard deviation around the mean (too small to see on left). Gradient descent (not shown) provably converges to Nash.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-22.jpg?height=296&width=812&top_left_y=1586&top_left_x=657)
Figure 14: Prisoner's Dilemma ( $n=10, c=\frac{1}{9}, \rho=10$ )-Convergence to $\rho=1$ (left) and the unique optimal joint strategy (right) over 1000 runs. The shaded region captures ± 1 standard deviation around the mean (too small to see on left). Gradient descent (not shown) provably converges to Nash.

## F. 2 Trust-Your-Brother

In this game, a predator chases two prey around a table. The predator is a bot with a hard-coded policy to move towards the nearest prey unless it is already adjacent to a prey, in which case it stays put. If the prey are equidistant to the predator, the predator flips a coin and moves according to the coin flip. The prey receive 0 reward if they chose not to move and -. 01 if they attempted to move. They additionally receive -1 if the predator is adjacent to them after moving.

The prey employ linear softmax policies (no bias term) and train via REINFORCE [57]. Both prey receive the same 2-d observation vector. The first feature specifies the counter-clockwise distance to the predator minus the clockwise distance for the dark blue prey. The second feature specifies the same for the light blue prey. Episodes last 5 steps and there are 6 grid cells in the ring around the table as shown in Figure 15.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-23.jpg?height=305&width=767&top_left_y=296&top_left_x=623)
Figure 15: Trust-Your-Brother A bot chases agents around a table. The predator's prey can only escape if the other prey simultaneously moves out of the way. Selfish (left), cooperative (right).

Figure 7 shows D3C approaches maximal total return over training; this is achieved by the agents compromising on their original reward incentives and paying more attention to those of the other agent during training as revealed by Figure 16.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-23.jpg?height=443&width=561&top_left_y=954&top_left_x=765)
Figure 16: Agents are initialized to attend to their own losses. The trajectory here shows the agents compromising and adjusting to a mixture of losses (start at green, end at red star).

## F. 3 LIO Comparison

Yang et al. [61] propose an algorithm LIO (Learning to Incentivize Others) that equips agents with "gifting" policies represented as neural networks. At each time step, each agent observes the environment and actions of all other agents to determine how much reward to gift to the other agents. The parameters of these networks are adjusted to maximize the original environment reward (without gifts) minus some penalty regularizer for gifting meant to approximately maintain budget-balance. In order to perform this maximization, each agent requires access to every other agents action-policy, gifting-policy, and return making this approach difficult to scale and decentralize.

Yang et al. [61] demonstrate LIO's ability to maximize welfare and achieve division of labor on a restricted version of the Cleanup game with high apple re-spawn rates and where agents are constrained to facing in one direction (compare Figure 3 of [61] with Figure 1A of [23]). While Yang et al. [61] show AC failing to achieve maximal welfare, we found the opposite result using A2C [14] in Figure 17. In Figure 17, we also see that D3C is able to achieve near optimality. LIO appears to be approach maximal welfare as well in Figure 6C, therefore, this environment setting does not appear to differentiate the two approaches.

## F. 4 HarvestPatch

McKee et al. [32] introduce HarvestPatch as a common-pool resource game where apples spawn in predefined patches throughout a map. Agents must abstain from over-farming patches to the point of extinction by distributing their apple consumption as a group evenly across patches.

Figure 18 compares D3C against direct welfare maximization (Cooperation) and individual agent RL (A2C) on HarvestPatch.

## F. 5 A Zero-Sum Election

Consider a hierarchical election in which two parties compete in a zero-sum game-for example, only one candidate becomes president. If, at the primary stage, candidates within one party engage in negative advertising, they hurt their chances of winning the presidential election because these ads are now public. This presents a prisoner's dilemma within each party. The goal then is for each party to solve

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-24.jpg?height=492&width=730&top_left_y=296&top_left_x=700)
Figure 17: Mini-Cleanup Comparison against the mini Cleanup environment described in [61]. In LIO, each agent requires access to every other agent's policy which makes implementing it within our decentralized codebase intractable. We suggest comparing the asymptotes of this plot with that of Figure 6C in [61].

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-24.jpg?height=492&width=739&top_left_y=995&top_left_x=692)
Figure 18: HarvestPatch Comparison against the HarvestPatch environment described in [32]. D3C is able to increase welfare over the baseline approach of A2C at a slow rate.

their respective prisoner's dilemma and come together as one team, but certainly not maximize welfare-the zero-sum game between the two parties should be retained. A simple simulation with two parties consisting of two candidates each initially participating in negative advertising converges to the desired result after running D3C. The final $4 \times 4$ loss mixing matrix, $A$, after training 1000 steps is an approximate block matrix with 0.46 on the 2 × 2 block diagonal and 0.04 elsewhere:

$$
A=\left[\begin{array}{llll}
\mathbf{0 . 4 5 7 9 5} & \mathbf{0 . 4 5 7 0 8} & 0.04248 & 0.04248 \\
\mathbf{0 . 4 5 7 0 9} & \mathbf{0 . 4 5 7 9 4} & 0.04248 & 0.04248 \\
0.03778 & 0.03778 & \mathbf{0 . 4 6 0 2 3} & \mathbf{0 . 4 6 4 2 1} \\
0.03778 & 0.03778 & \mathbf{0 . 4 6 4 2 1} & \mathbf{0 . 4 6 0 2 2}
\end{array}\right] .
$$

We make a duck-typing argument that when multiple agents are optimizing the same loss, they are just components of a single agent because mathematically, there is no difference between this multiagent system and a single agent optimization problem. This matrix then indicates that two approximate teams have formed: the first two agents captured by the upper left block and vice versa. Furthermore, the final eigenvalues of the game Jacobian are $(1.84 \pm 0.21 i) \times 2$; perfect team formation gives $(2 \pm 0.25 i) \times 2$. The existence of imaginary eigenvalues indicates that the zero-sum component of the game is retained. In contrast, minimizing total loss gives 0 imaginary part because Hessians $(\operatorname{Jac}(\nabla))$ are symmetric.

## F. 6 Implicit Inequity Aversion

Welfare optimization can lead to poor outcomes as well, creating great inequity [6, 7, 17]. We show that our approach generalizes beyond the goal of minimizing group loss to other interesting settings. Game 2 (Efficient but Unfair): $\min _{x_{1} \in \mathbb{R}} x_{1}^{2}, \quad \min _{x_{2} \in \mathbb{R}} x_{2}^{2}-\frac{11}{10} x_{1}^{2}$.

The minimal total loss solution of Game 2 is $\left(x_{1}, x_{2}\right)=( \pm \infty, 0)$ where $x_{1}$ achieves infinite loss and $y$ achieves negative infinite loss.

On the other hand, the Nash equilibrium is $\left(x_{1}, x_{2}\right)=(0,0)$ with a loss of zero for both agents. This hypothetical game may also arise if a loss is mis-specified. For example, $x_{1}$ 's true loss may have been $2 x_{1}^{2}$ implying no inequity issue with total loss minimization in the original game. The inequity of the cooperative solution to Game 2 may be undesirable. D3C converges to losses of 1.079 and -1.162 for $x_{1}$ and $x_{2}$ respectively (sum is -0.083 ) with $x_{1}$ shifting its relative loss attention to $\frac{A_{11}}{A_{12}} \approx \frac{11}{10}$ effectively halting training.

## F. 7 Limits of a Local Update

We use a 2-player bilinear matrix game to highlight the limitations of a local $\rho$-minimization approach. Consider initializing $A_{i j}=\frac{1}{2}$ so that the agents are purely cooperative. Even in this scenario, there are games where the agents minimizing local $\rho$ will get stuck in local, suboptimal minima of the total loss landscape. Consider the following game transformed into an optimization problem via $A_{i j}=\frac{1}{2}$ :

$$
\min _{x_{1}} x_{1}^{\top} B_{1} x_{2} \quad \min _{x_{2}} x_{1}^{\top} B_{2} x_{2} \Longrightarrow \min _{x_{1}} \min _{x_{2}} x_{1}^{\top}\left(B_{1}+B_{2}\right) x_{2}=x_{1}^{\top} C x_{2}=f_{C}\left(x_{1}, x_{2}\right)
$$

with $x_{1}, x_{2} \in \Delta^{1}$. Let $C=[a, b ; c, d]$. Then the Hessian of the cooperative objective $f_{C}\left(x_{1}, x_{2}\right)$ has eigenvalues $\pm|a-b-c+d|$. This function is generally a saddle with possibly two local minima. For example, set $a=d=0, b=-\frac{3}{4}$, and $c=-1$. With random initializations, gradient descent will converge to $(p, q)=(1,0) \frac{3}{7}$ of the time with a value of $b$, else $(p, q)=(1,0)$ with a value of $c$, so we cannot expect local $\rho$-minimization to solve 2-player bilinear matrix games, in general, either.

## G AGENTS

## G. 1 Hyperparameters

| Game | $\eta_{A}$ | $\delta$ | $v$ | $\tau_{\text {min }}$ | $\tau_{\text {max }}$ | $A_{i}^{0}$ | $\epsilon$ | $l$ | $h$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Trust-Your-Brother | 1.0 | 1.0 | 0.0 | 10 | 20 | 0.99 | 0.0 | -5 | 5 |
| Coins/Cleanup/HarvestPatch | $10^{-3}$ | $10^{-1}$ | $10^{-6}$ | 5 | 10 | 0.99 | 100.0 | -5 | 5 |

Table 1: D3C hyperparameter settings for Algorithm 1.

Trust-Your-Brother: The reinforcement learning algorithm, $\mathbb{L}$, used for D3C in Trust-Your-Brother is REINFORCE [57]. Policy gradients are computed using batches of 10 episodes (full Monte Carlo returns, discount $\gamma=1$ ). Each batch of 10 episodes contains 5 episodes initialized with one prey closer to the predator, having only one grid space between itself and the predator. The other 5 episodes swap the prey so that each is attacked an equivalent number of times. Both prey always start in adjacent cells. The baseline subtracted from the returns is computed from linear value function. This value function is trained via temporal difference learning with a learning rate 0.1. The learning rate for REINFORCE is 0.1.

Coins/Cleanup/HarvestPatch: The reinforcement learning algorithm, $\mathbb{L}$, used for D3C in Coins, Cleanup, and HarvestPatch (§F.4) is A2C with V-trace [14].

| Hyperparameter | Value |
| :--- | :--- |
| Entropy regularization | 0.003 |
| Baseline loss scaling | 0.5 |
| Unroll length | 100 |
| Discount $(\gamma)$ | 0.98 |
| RMSProp learning rate | 0.0004 |
| RMSProp epsilon $(\epsilon)$ regularization parameter | $10^{-5}$ |
| RMSProp momentum | 0.0 |
| RMSProp decay | 0.99 |

Table 2: A2C hyperparameter settings for Coin, Cleanup, and HarvestPatch domains. No tuning or hyperparameter search was performed -these were default values used by our RL stack.

## H MISCELLANEOUS

## H. 1 Stealing vs Altruism

In our proposed mixing scheme, each agent $i$ updates $A_{i} \in \Delta^{n-1}$ and transformed losses are defined as $f^{A}=A^{\top} f$. This can be interpreted as each agent $i$ deciding how to redistribute its losses over the other agents. In other words, if the loss is positive, agent $i$ is deciding who to steal from (give loss equals steal reward).

Alternatively, we could define a scheme where each agent $i$ updates $A_{i}$, however, the transformed losses are now defined as $f^{A}=A f$ and the columns of $A$ lie on the simplex. This scenario corresponds to agents taking on the losses of other agents. In other words, again assuming positive losses, deciding which agents to help. In experiments on the prisoner's dilemma, this approach did not make significant progress towards minimizing the price of anarchy so we discontinued its use in further experiments. In theory, this approach should be viable; it just requires that the information contained in agent $j$ 's loss is enough to accelerate descent of agent $i$ 's loss faster than the immediate loss (debt) that agent $i$ takes on.
H.1.1 Towards A Market of Agents. Expanding on this last perspective, when D3C agents, as defined in the main body, steal from other agents, they are exchanging immediate reward for information. The agent that is "stolen from" receives a loss signal that can then be used to derive policy update directions. The agent that is "stealing" receives immediate relief of loss, a form of payment. This exchange forms some of the components critical for a market economy of agents. The essential missing component is the negotiation phase where agents can choose to opt in or out of the exchange. In the current setting, the agent who steals is always able to force a transaction.

## H. 2 Reciprocity in Coin Domain

To evaluate the extent to which there was a pattern of reciprocity in agents' relative reward attention (i.e., the attention shifted synchronously), we conduct a permutation analysis. This permutation analysis estimates the probability that the level of synchrony we observe results from random chance.

We measure the synchrony between relative reward attention trajectories through co-integration [33]. Co-integration allows us to estimate the synchrony between two timeseries. To do so, we take the discrete differences within each timeseries and then take the correlation of those two sequences of differences. If the timeseries are correlated, their movements should be correlated. This produces a set of co-integration coefficients ranging from 0.19 to 0.34 (see Figure 19, red).

To ensure that we are not overestimating the significance of these patterns, we employ a permutation analysis [53]. We resample the trajectories to calculate all possible values of co-integration coefficients (see Figure 19, blue). Comparing the real set against the full resampled set allows us to evaluate how extreme the real values are, under the assumption that there is no relationship between the two curves. The actual co-integration coefficients are the most extreme values across the full distribution of coefficients. To estimate the overall probability of this occurring, we evaluate the harmonic mean $p$-value [58]. We find that the level of synchrony observed between the relative reward attention of co-learning agents significantly deviates from chance levels with $p=0.018$.

![](https://cdn.mathpix.com/cropped/1960f288-526c-4bf4-8d55-bf15c68013ce-26.jpg?height=516&width=1227&top_left_y=1384&top_left_x=449)
Figure 19: Histogram of co-integration coefficients for actual and resampled relative reward attention trajectories.

## H. 3 Convex Optimization vs Smooth 1-Player Games

Proposition H.1. A convex loss function is not necessarily a smooth game where the players are interpreted as the elements of the variable to be minimized.

Proof. Consider the following game:

$$
\min _{x}(x+y)^{2} \quad \min _{y}(x+y)^{2} .
$$

Recall the definition of a smooth game (Definition 2) and let $x=y=0$ and $x^{\prime}=-y^{\prime}=c$. The game is not smooth for $c>0$ for any $\lambda, \mu$ even though this is a convex optimization problem. $\square$

## H. 4 Games with Mixing-Agnostic Universally-Stable Nash

Define the gradient map, $F^{A}$, and its Jacobian, $J^{A}$, for a game with loss vector $f$ concisely with

$$
\begin{aligned}
F^{A}(\boldsymbol{x}) & =\left[\left\langle A_{i}, \nabla_{x} \boldsymbol{f}(\boldsymbol{x})\right\rangle\right] \\
& =\left[\sum_{j} A_{i j} \frac{\partial f_{j}}{\partial x_{i}}\right] \\
J^{A}(\boldsymbol{x}) & =\left[\sum_{j} A_{i j} \frac{\partial^{2} f_{j}}{\partial x_{i} \partial x_{k}}\right] \\
& =\left[\sum_{j} A_{i j} H_{i k}^{j}\right]
\end{aligned}
$$

where $H^{j}$ is the Hessian of $f_{j}(\boldsymbol{x})$.
Proposition H.2. If each $H^{j}$ is diagonally dominant, then $J^{A}$ is diagonally dominant.
Proof. We are given $H_{i i}^{j}>\sum_{k \neq i}\left|H_{i k}^{j}\right|$. Then

$$
\begin{aligned}
J_{i i}^{A}=\sum_{j} A_{i j} H_{i i}^{j} & >\sum_{j} A_{i j} \sum_{k \neq i}\left|H_{i k}^{j}\right| \text { by given } \& A_{i j} \geq 0 \\
& =\sum_{j} \sum_{k \neq i}\left|A_{i j} H_{i k}^{j}\right| \text { by } A_{i j} \geq 0 \\
& =\sum_{k \neq i} \sum_{j}\left|A_{i j} H_{i k}^{j}\right| \text { swap sums } \\
& \geq \sum_{k \neq i}\left|\sum_{j} A_{i j} H_{i k}^{j}\right| \text { by } \Delta \text {-inequality } \\
& =\sum_{k \neq i}\left|J_{i k}^{A}\right| .
\end{aligned}
$$ $\square$

Proposition H.3. If each $H^{j}$ is diagonally dominant and $\mathcal{X}$ is unconstrained (i.e., $\mathbb{R}^{d}$ for some $d$ ), then $x_{A}^{*}$ is the Nash equilibrium of the transformed game (i.e., with loss vector $\boldsymbol{f}$ transformed by $A$ ).

Proof. Proposition H. 2 implies the dynamical system $\dot{x}=-F^{A}(x)$ is globally stable at $x_{A}^{*}$ for every fixed $A$. Proposition H. 2 also implies that each loss in the transformed game is convex. This is because $J_{i i}^{A}$ is the Hessian of each loss $i$ in the new game, and we showed these are positive. Moreover, the unique fixed point of an unconstrained game with convex losses is the solution to a suitably defined variational inequality: $\operatorname{VI}\left(F^{A}, \mathbb{R}^{d}\right)$. This, in turn, implies that the fixed point is the Nash equilibrium of the game [9]. $\square$


[^0]:    Proc. of the 21st International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2022), P. Faliszewski, V. Mascardi, C. Pelachaud, M.E. Taylor (eds.), May 9-13, 2022, Online. © 2022 International Foundation for Autonomous Agents and Multiagent Systems (www.ifaamas.org). All rights reserved.

[^1]:    ${ }^{1}$ For example, the Vickrey-Clarke-Groves (VCG) mechanism [10].

[^2]:    ${ }^{2}$ D3C is agnostic to any action or strategy semantics. We are interested in rich environments where high level actions with semantics such as "cooperation" and "defection" are not easily extracted or do not exist.

[^3]:    ${ }^{3}$ The strict definition of price of anarchy assumes positive losses. This is relaxed in §2.5 to allow for losses in $\mathbb{R}$.

