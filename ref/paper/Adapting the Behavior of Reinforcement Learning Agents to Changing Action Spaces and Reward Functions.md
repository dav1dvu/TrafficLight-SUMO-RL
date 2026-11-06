# Adapting the Behavior of Reinforcement Learning Agents to Changing Action Spaces and Reward Functions 

Raul de la Rosa<br>Universidad de los Andes<br>Bogotá, Colombia<br>c.delarosap@uniandes.edu.co

Ivana Dusparic<br>Trinity College Dublin<br>Dublin, Ireland<br>ivana.dusparic@tcd.ie

Nicolas Cardozo<br>Universidad de los Andes<br>Bogotá, Colombia<br>n.cardozo@uniandes.edu.co


#### Abstract

Reinforcement Learning (RL) agents often struggle in real-world applications where environmental conditions are non-stationary, particularly when reward functions shift or the available action space expands. This paper introduces morphin, a self-adaptive Q-learning framework that enables on-the-fly adaptation without full retraining. By integrating concept drift detection with dynamic adjustments to learning and exploration hyperparameters, morphin adapts agents to changes in both the reward function and on-the-fly expansions of the agent's action space, while preserving prior policy knowledge to prevent catastrophic forgetting. We validate our approach using a Gridworld benchmark and a traffic signal control simulation. The results demonstrate that morphin achieves superior convergence speed and continuous adaptation compared to a standard Q-learning baseline, improving learning efficiency by up to 1.7x.


Index Terms-Reinforcement Learning, Continual Reinforcement Learning, Q-learning, Concept Drift Detection, Adaptive Systems, Traffic Signal Control

## I. Introduction

Traditional Reinforcement Learning (RL) algorithms assume stationary Markov Decision Processs (MDPs), where transition probabilities and reward functions remain constant [1]. However, real-world environments often exhibit non-stationary characteristics like evolving reward dynamics and changing action spaces [2], limiting the effectiveness of standard approaches.

This paper introduces morphin, a self-adaptive Q-learning algorithm that addresses two key challenges in non-stationary environments: (1) adapting to changing reward functions (goals), and (2) incorporating new actions into the agent's behavior. Our approach integrates concept drift detection using the Page-Hinkley test (PH-test)[3] with dynamic adjustment of learning $(\alpha)$ and exploration $(\varepsilon)$ rates, enabling agents to explore for enough time in order to preserve prior knowledge [4] while adapting to environmental changes.
morphin operates through two main mechanisms: environment monitoring for drift detection, and adaptive learning that dynamically adjusts parameters based on temporal difference errors. When concept drift is detected, the agent increases exploration until the agents stabilize over the new configuration while maintaining its Q-table structure, allowing rapid adaptation without catastrophic forgetting. For new actions, the agent extends its Q-table dimensions and applies targeted exploration to integrate new capabilities.

We validate our approach on Gridworld benchmarks with shifting goals and expanding action spaces, and demonstrate practical applicability in traffic signal control scenarios. Results show superior convergence speed and adaptation efficiency compared to standard Q-learning baselines, positioning morphin as a suitable approach for self-adaptive systems operating in dynamic environments.

## II. Background

A. Reinforcement Learning in Non-Stationary Environments

RL agents learn optimal policies by interacting with environments formulated as MDPs $\mathcal{M}=\langle\mathcal{S}, \mathcal{A}, P, R, \gamma\rangle$, where $\mathcal{S}$ and $\mathcal{A}$ are the state and action spaces, $P$ represents transition probabilities, $R$ is the reward function, and $\gamma$ is the discount factor [1].

Real-world environments often violate stationarity assumptions, leading to non-stationary MDPs represented as temporal sequences:

$$
\left\{\mathcal{M}_{t}\right\}_{t=1}^{\infty} \quad \text { with } \quad \mathcal{M}_{t}=\left\langle\mathcal{S}, \mathcal{A}_{t}, P_{t}, R_{t}, \gamma\right\rangle
$$

where changes in $R_{t}$ and $\mathcal{A}_{t}$ constitute concept drifts, which refer to shifts in the environment's underlying dynamics. This implies that the agent's previously learned policy and Q-values may become suboptimal for maximizing future rewards. Qlearning updates action values using the Bellman equation:
![](https://cdn.mathpix.com/cropped/3643e99f-488d-48c1-bf86-a1affaf55860-1.jpg?height=208&width=860&top_left_y=1986&top_left_x=1091)

While effective in stationary settings, standard Q-learning struggles when $R_{t}$ or $\mathcal{A}_{t}$ change over time. Our work addresses this limitation through adaptive mechanisms that detect and respond to environmental changes in the form of modifications to the reward distribution function and action space expansions. We focus on rewards and action spaces, as changes in the state space has been addressed in the literature [5].

## B. Motivating Example

We motivate our work using a $9 \times 9$ Gridworld benchmark, where agents navigate from the center of the board to a goal state (i.e., a state with reward +100) while avoiding negative rewards (states with reward -1). The environment presents two adaptation challenges:

- Goal Relocation: The target switches between corners, from the top-left corner to the bottom right-corner. This requiring agents to adapt to new reward distributions without losing previously learned knowledge, as the goal changes multiple times. In each change, the agent should take less time in learning the behavior to reach the goal, than the required time to learn from scratch.
- Action Space Expansion: New actions (e.g., jumping over obstacles) are introduced, requiring agents to integrate new capabilities into existing policies to further optimize the policy with the new actions.

## III. RL Agents with Adaptive Behavior

This section introduces morphin, a self-adaptive Qlearning framework that enables agents to dynamically adapt to non-stationary environments, specifically to changes in reward functions (goals) and on-the-fly expansions of the action space. morphin integrates two core components, detailed in Algorithm 1: proactive environment monitoring using a concept drift detector, and an adaptive learning process that modulates exploration and learning rates to incorporate new knowledge while preserving prior experience. The implementation is publicly available. ${ }^{1}$ This approach aligns with the principles of Continual Reinforcement Learning (CRL) [6] and Self-Adaptive Systems (SAS) [7] by enabling agents to autonomously modify their learning strategy at runtime, ensuring resilience in non-stationary contexts.

## A. Environment Monitoring and Adaptation

To adapt, an agent must first recognize environmental changes. morphin achieves this by monitoring the stream of cumulative episode rewards ( $R_{e p}$ ) with the PH-test [3, 8, 9]. A drift is flagged if the cumulative difference between $R_{e p}$ and its running mean exceeds a threshold $H$. The test's sensitivity is controlled by $H$ and a second hyperparameter, $\delta$, which were selected empirically based on the reward scale of each environment. As shown in Algorithm 1 (lines 2128), a detected drift triggers an immediate adaptive response: the exploration decay counter $e$ is reset to zero, forcing the exploration rate $\varepsilon^{*}$ to its maximum value. This compels the agent to re-explore the environment and learn the new dynamics, as visualized in Fig. 1a.

Once a drift is detected, morphin employs a two-points strategy. The first part is the mandatory re-exploration described above. The second is a dynamic adjustment of the learning rate $\alpha^{*}$ to control the speed of knowledge acquisition. This dual mechanism is a cornerstone of morphin, designed to preserve prior knowledge and prevent catastrophic

[^0]```
Algorithm 1 morphin: Adaptive Q-Learning with Concept
Drift Detection
    Initialize parameters:
        Base learning rate \(\alpha\), max learning rate \(\alpha_{\text {max }}\), discount
    factor \(\gamma\)
        TD-error sensitivity \(k\), exploration decay parameters
    \(\varepsilon_{\text {min }}\), decay_rate
        Page-Hinkley parameters: sensitivity \(\delta\), threshold \(H\)
    Initialize Q-table \(Q(s, a) \leftarrow 0\) for all \(s \in S, a \in A\)
    Initialize drift detector PH_Test \((\delta, H)\)
    Initialize exploration decay counter \(e \leftarrow 0\)
    for episode = 1 to N do
        Reset state \(s_{t} \leftarrow s_{\text {initial }}\)
        Reset cumulative episode reward \(R_{e p} \leftarrow 0\)
        while \(s_{t}\) is not terminal do
            \(\varepsilon_{t} \leftarrow \varepsilon_{\text {min }}+\left(1-\varepsilon_{\text {min }}\right) \cdot \exp (\)-decay_rate \(\cdot e)\)
            \(a_{t} \leftarrow\) choose_action \(\left(s_{t}, \varepsilon_{t}\right) \quad \triangleright \varepsilon\)-greedy selection
            Execute \(a_{t}\), observe \(r_{t+1}\) and \(s_{t+1}\)
            \(R_{e p} \leftarrow R_{e p}+r_{t+1}\)
            - Adaptively update Q-value with eq. (1) & (2)
            \(Q\left(s_{t}, a_{t}\right) \leftarrow Q\left(s_{t}, a_{t}\right)+\alpha^{*} \cdot T D_{\text {error }}\)
            \(s_{t} \leftarrow s_{t+1}\)
        end while
            ▷ Detect Concept Drift at the end of the episode
        if \(P\) H_Test.update \(\left(R_{e p}\right)\) is True then
                - Drift detected: reset exploration schedule
            \(e \leftarrow 0\)
            PH_Test.reset()
        else
            - Stable environment: continue exploration decay
            \(e \leftarrow e+1\)
        end if
end for
```


forgetting. Unlike approaches that retrain from scratch, morphin never resets the Q-table; existing Q-values serve as an informed starting point for learning the new policy. This reuse of knowledge enables faster adaptation, as evidenced by the shorter re-learning periods showed in Fig. 1a

The learning rate adaptation is driven by the Temporal Difference (TD) error, which quantifies the discrepancy between the predicted and actual outcomes of an action:

$$
T D_{\text {error }}=r_{t+1}+\gamma \cdot \max _{a} Q\left(s_{t+1}, a\right)-Q\left(s_{t}, a_{t}\right)
$$

A concept drift leads to large TD-errors, signaling a mismatch between the agent's knowledge and the new reality. morphin harnesses this signal to compute a dynamic learning rate $\alpha^{*}$ :

$$
\alpha^{*}=\alpha+\left(\alpha_{\max }-\alpha\right) \cdot \frac{1}{1+e^{-\left(\left|T D_{\text {error }}\right|-k\right)}}
$$

Here, the hyperparameter $k$ controls the sensitivity of $\alpha^{*}$ to the TD-error and was empirically tuned. High TD-errors yield a large $\alpha^{*}$, accelerating learning. As the policy stabilizes, TD-errors diminish and $\alpha^{*}$ decays towards its base value $\alpha$, ensuring convergence.

This framework also handles an expanding action space. When a new action $a_{\text {new }}$ becomes available, the Q-table (a matrix of size $|A| \times|S|$ ) is dynamically augmented by adding a new row for $a_{\text {new }}$, initialized to zero. This event, detected as a drift, triggers the same unified response: $\varepsilon^{*}$ is reset to explore the new action's utility, and $\alpha^{*}$ adapts to integrate it into the policy.

The effectiveness of morphin becomes evident when contrasted with a standard Q-learning agent (Fig. 1b). The baseline agent's static exploration schedule prevents adaptation to new goals, causing a sustained drop in performance. In sharp contrast, morphin (Fig. 1a) explicitly detects changes and coordinates exploration $\left(\varepsilon^{*}\right)$ with learning speed $\left(\alpha^{*}\right)$ to rapidly converge to a new optimal policy after each drift.

## IV. Validation

We evaluate morphin in two scenarios: a canonical Gridworld benchmark for a clear proof-of-concept, and a more real application over traffic-signal control simulation to validate its adaptability in a scenario representative of real-world selfadaptive systems.

## A. Evaluation Scenarios

Gridworld: In a $9 \times 9$ grid, we run two experiments for 1,000 independent trials each. First, in a 1,500-episode run, the highreward goal state is swapped between opposite corners every 300 episodes. Second, in a 400-episode run, a new "jump" action is introduced at episode 300, requiring the agent to find a more optimal path.

Traffic-Signal Control: We model a two-lane intersection using a custom extended Gym environment [10], a well known application for SAS [11]. The state $s_{t}=\left(c_{1}, c_{2}\right)$ is the number of queued vehicles per lane. Actions are signal phases with different service capacities. The reward function penalizes both congestion (queues exceeding a threshold) and inefficiency (allocating green time to empty lanes). Concept drift is induced by changing vehicle arrival rates ( $\lambda_{1}, \lambda_{2}$ ) at predefined episodes. Upon drift detection, the action space is expanded with more aggressive signal phases to manage heavier traffic.

## B. Experimental Setting

Experiments were run using Python 3.12 and Gym 0.26.2. We compare morphin against a Standard Q-learning (Baseline) agent with a fixed learning rate ( $\alpha=0.1$ ) and a single, non-resetting exponential exploration decay. morphin uses the PH-test to trigger exploration resets $(\varepsilon \rightarrow 1)$ and a dynamic learning rate $\alpha^{*}$ modulated by the TD-error. Hyperparameters for both scenarios (e.g., $k=5, \delta=0.5, H=300$ ) were determined empirically to suit the reward scale of each environment.

## C. Evaluation Results

Gridworld: morphin demonstrates superior adaptation and knowledge retention. As illustrated in Fig. 2a, after 1,500 episodes, morphin (left) successfully retains high Q-values for both current and previously learned goals, effectively reducing catastrophic forgetting effects. In contrast, the baseline agent (right) overwrites past knowledge and only remembers the most recent goal. This enhanced adaptability translates to significant efficiency gains, as shown in TABLE I mor-PHIN improves overall learning efficiency by a factor of 1.7x (measured in total steps) and successfully converges after each induced drift. The baseline agent, however, fails to converge after the first 300-episode interval. Furthermore, Fig. 2b shows that when the action space is expanded, morphin effectively incorporates the new "jump" action to discover a more optimal policy, whereas the baseline agent struggles to update its established policy and remains suboptimal.

Traffic-Signal Control: In this scenario, morphin again shows robust adaptation (Fig. 3). When congestion increases at episode 3,000, the PH-test detects the drift, triggering adaptation and enabling a rapid performance recovery. The baseline agent suffers a prolonged degradation. However, the results also highlight a limitation: a second drift at episode 8,000 (lowered traffic) is not detected because the new reward distribution is a subset of previously seen values and does not exceed the PH-test's sensitivity threshold. While both agents performance improves in the easier environment, this failure underscores the challenge of parameterizing drift detectors. Despite this, the case study confirms morphin's ability to react to detected non-stationarity and seamlessly incorporate new actions to manage changing conditions.

TABLE I: Average convergence time (in episodes after drift) and total steps over 1,500 episodes in Gridworld (1,000 runs). Dashes (-) indicate failure to converge within the 300-episode interval. An independent t-test confirms the difference in total steps is statistically significant $(p<0.05)$.
| Agent | 1st Drift | 2nd Drift | 3rd Drift | Total Steps |
| :--- | :--- | :--- | :--- | :--- |
| Q-Learning | $256.40 \pm 4.35 \%$ | - | - | $40,683.74 \pm 1.33 \%$ |
| MORPHIN | $135.81 \pm 9.31 \%$ | $175.17 \pm 5.80 \%$ | $167.81 \pm 3.13 \%$ | $23,292.07 \pm 6.33 \%$ |


## V. Related Work

Learning in non-stationary environments is a significant challenge in RL, revolving around the exploration-exploitation trade-off [1]. Our work builds on established research lines addressing this issue, comprehensively surveyed by Padakandla [12].

## A. Adapting to Environmental Changes

A common strategy in non-stationary environments is adapting learning hyperparameters. Several works adjust the exploration rate, $\varepsilon$, often using a change-point detector to trigger the adaptation. Both Mignon et al. [8] and Hartland et al. [3] used the PH-test to detect drifts and adapt exploration, a combination our work adopts. Other model-free approaches include Repeated Update Q-learning (RUQL), which addresses policybias by repeating updates for less-chosen actions [13], contrasting our method's adaptation of the learning rate $\alpha^{*}$ based on TD-error magnitude. Proactive methods like RestartQ-UCB periodically reset memory on a fixed schedule [14],

![](https://cdn.mathpix.com/cropped/3643e99f-488d-48c1-bf86-a1affaf55860-4.jpg?height=437&width=1801&top_left_y=170&top_left_x=161)
Fig. 1: Internal dynamics of morphin versus a standard Q-learning agent, illustrating their contrasting responses to concept drift (red dashed lines) in the Gridworld scenario, the y-axis for the scatter points represents the Q-value of the chosen stateaction pair for that step, while their color indicates whether the action was exploratory (yellow) or exploitative (blue). (a) morphin's adaptive response: Upon detecting a drift, the PH-test triggers a reset of the exploration rate $\varepsilon^{*}$ (purple), forcing re-exploration. The resulting high TD-errors cause the dynamic learning rate $\alpha^{*}$ (green) to increase, accelerating the integration of new knowledge and enabling rapid policy recovery. (b) Standard Q-learning's static behavior: The baseline agent uses a single, exponentially decaying exploration schedule $(\varepsilon)$ and a fixed $\alpha$ value. After the initial convergence, the low exploration rate prevents it from adapting to subsequent drifts, causing the agent to remain committed to an obsolete policy and resulting in a sustained performance collapse.

![](https://cdn.mathpix.com/cropped/3643e99f-488d-48c1-bf86-a1affaf55860-4.jpg?height=541&width=1790&top_left_y=1036&top_left_x=167)
Fig. 2: Comparison of Q-value heatmaps demonstrating morphin's superior adaptation over standard Q-learning in two nonstationary scenarios. (a) In a goal-switching environment, morphin (left) preserves high Q-values for both initial and subsequent goals, showcasing effective knowledge retention and preventing catastrophic forgetting, unlike the baseline agent (right). (b) When the action space is expanded, morphin (left) successfully integrates a new "jump" action (indicated by double arrows) to discover a more optimal policy, while the baseline (right) fails to adapt, remaining committed to a suboptimal policy.

whereas morphin is reactive, using an online PH-test to trigger adaptation only when performance changes significantly. Context-based methods like Context Q-learning [15] maintain separate Q-tables for each environmental context, isolating knowledge at the cost of increased memory. morphin follows a more lightweight philosophy, maintaining a single Q-table and adapting in-place by dynamically scaling the learning rate to integrate new experiences.

## B. Continual Learning and Self-Adaptive Systems

The aforementioned methods align with the principles of CRL [2], where the goal is for agents to "never stop learning" [6]. Recent studies show that many CL methods struggle when a state-action pair yields different rewards after an environmental shift [16]. morphin addresses this directly: by not resetting its Q-table and forcing re-exploration, an outdated Q-value generates a large TD-error when encountering a new reward, which in turn drives a high learning rate to rapidly overwrite the obsolete knowledge. RL is also a potent tool for building self-adaptive systems [11], with applications in IoT security [17] and network monitoring [9]. Our traffic-control scenario is a canonical example of this paradigm.

## C. Positioning of Our Contribution

The main contribution of this paper is not a single algorithmic component, but rather the synthesis and integration of several established techniques into a unified, model-free framework for tabular Q-learning. morphin combines proactive environment monitoring via the PH-test with reactive adaptation of both the exploration rate $\left(\varepsilon^{*}\right)$ and the learning

![](https://cdn.mathpix.com/cropped/3643e99f-488d-48c1-bf86-a1affaf55860-5.jpg?height=571&width=1244&top_left_y=180&top_left_x=172)
Fig. 3: Learning performance in the traffic scenario. After the first drift (episode 3,000), morphin detects the change (green line) and rapidly recovers. Traditional Q-learning suffers prolonged degradation. The second drift (episode 8,000) is not detected by the PH-tests because the new reward distribution is a subset of previously seen values and does not exceed the sensitivity threshold.

rate $\left(\alpha^{*}\right)$. This coordinated strategy is specifically designed to enable an agent to adapt to two distinct types of nonstationarity simultaneously: changes in the reward function (shifting goals) and on-the-fly expansions of the action space. By preserving and building upon a single Q-table, our approach provides a lightweight solution aimed at preventing catastrophic forgetting and ensuring continual adaptation in dynamic environments, without the need for full retraining or maintaining multiple explicit context models.

## VI. Conclusion and Future Work

This paper introduced morphin, a self-adaptive framework for tabular Q-learning agents operating in non-stationary environments. We specifically addressed the challenge of agents adapting to simultaneous changes in their goals (reward functions) and their available capabilities (action-space expansions). Our approach integrates concept drift detection using the PH-test with dynamic adjustments to the exploration $(\varepsilon)$ and learning $(\alpha)$ rates. Experimental results in both a Gridworld benchmark and a traffic control simulation demonstrate that this coordinated strategy enables agents to adapt more effectively than a standard Q-learning baseline, achieving a performance increase of up to 1.7× in learning efficiency while successfully reducing catastrophic forgetting effects.

Through this synthesis of established techniques into a unified framework, morphin demonstrates how a lightweight, model-free agent can achieve robust continual learning. By preserving and adapting a single Q-table, it effectively enables knowledge reuse when faced with contradictory environmental changes, a key challenge highlighted by Bagus et al. [16], without requiring full retraining or multiple context models. Our work thus presents a practical and resource-efficient method for developing self-adaptive systems capable of realtime learning in dynamic environments.

This work represents an initial validation, and several avenues for future work are evident. The limitations observed in our experiments, such as the failure of the PH-test to detect certain drifts and the need for empirical tuning of hyperparameters, point to clear directions for improvement. Future work should therefore focus on:

1) Generalization and Scalability: Extending the core principles of morphin from tabular methods to deep RL architectures to handle high-dimensional state spaces. This would also involve investigating the use of memorybased plasticity to enhance knowledge transfer across tasks.
2) Robustness and Empirical Analysis: Conducting a rigorous sensitivity analysis of the introduced hyperparameters, particularly the TD-error sensitivity $(k)$ and $H$ threshold for the PH-test, to better understand their impact on performance. Furthermore, we plan to explore more robust drift detection methods to overcome the limitations of the PH-test observed in our traffic scenario, where drifts that result in subsets of known reward distributions can be missed. We also intend to extend the evaluation to include scenarios with action removal and other types of reward function changes, such as those examined by Mignon et al. [8].
3) Advanced Application Domains: Applying the framework to more complex distributed multi-agent systems (e.g., bigger street network configuration). Finally, we plan to deploy morphin on resource-constrained edge devices for real-world applications in Internet of Things (IoT) and robotics.

## References

[1] Richard S. Sutton and Andrew G. Barto, Reinforcement Learning, An Introduction, Second Edition. MIT Press, 2018, p. 550, isbn: 9780262039246.
[2] K. Khetarpal, M. Riemer, I. Rish, and D. Precup, "Towards continual reinforcement learning: A review and perspectives," J. Artif. Intell. Res., vol. 75, pp. 1401-1476, 2020. [Online]. Available: https://api. semanticscholar.org/CorpusID:229679944
[3] C. Hartland, N. Baskiotis, S. Gelly, M. Sebag, and O. Teytaud, "Change point detection and meta-bandits for online learning in dynamic environments," Apr. 2011.

[4] B. Norman and J. Clune, "First-explore, then exploit: Meta-learning to solve hard exploration-exploitation trade-offs," in Advances in Neural Information Processing Systems, A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, Eds., vol. 37, Curran Associates, Inc., 2024, pp. 27490-27 528. [Online]. Available: https : / / proceedings . neurips . cc / paper _ files / paper / 2024 / file / 30754e5f4cd69d64b5527cdd87d3cf62 - Paper -Conference.pdf
[5] M. Guériau, N. Cardozo, and I. Dusparic, "Constructivist approach to state space adaptation in reinforcement learning," Jun. 2019. doi: 10.1109/SASO.2019. 00016
[6] D. Abel, A. Barreto, B. V. Roy, D. Precup, H. van Hasselt, and S. Singh, "A definition of continual reinforcement learning," in Thirty-seventh Conference on Neural Information Processing Systems, 2023. [Online]. Available: https://openreview. net / forum ? id = ZZS9WEWYbD
[7] T. Wong, M. Wagner, and C. Treude, "Self-adaptive systems: A systematic literature review across categories and domains," Information and Software Technology, vol. 148, p. 106 934, 2022, ISSN: 0950-5849. doi: https: //doi.org/10.1016/j.infsof. 2022.106934 [Online]. Available: https://www.sciencedirect.com/science/ article/pii/S0950584922000854
[8] A. Mignon and R. L. A. Rocha, "An adaptive implementation of $\varepsilon$-greedy in reinforcement learning," Procedia Computer Science, vol. 109, pp. 1146-1151, Dec. 2017. DOI: 10.1016/j.procs.2017.05.431
[9] S. Wassermann, T. Cuvelier, P. Mulinka, and P. Casas, "Adaptive and reinforcement learning approaches for online network monitoring and analysis," IEEE Transactions on Network and Service Management, vol. PP, pp. 1-1, Nov. 2020. doi: 10.1109/TNSM.2020.3037486
[10] M. Towers et al., Gymnasium: A standard interface for reinforcement learning environments, 2024. arXiv: 2407.17032 [cs. LG]. [Online]. Available: https:// arxiv.org/abs/2407.17032
[11] E. Henrichs, V. Lesch, M. Straesser, S. Kounev, and C. Krupitzer, "A literature review on optimization techniques for adaptation planning in adaptive systems: State of the art and research directions," Information and Software Technology, vol. 149, p. 106940, 2022, ISSN: 0950-5849. DOI: https://doi . org / 10.1016 / j . infsof . 2022 . 106940 [Online]. Available: https : / / www . sciencedirect . com / science / article / pii / S0950584922000891
[12] S. Padakandla, "A survey of reinforcement learning algorithms for dynamically varying environments," ACM Computing Surveys, vol. 54, no. 6, 1-25, Jul. 2021, issn: 1557-7341. doi: 10.1145/3459991 [Online]. Available: http://dx.doi.org/10.1145/3459991
[13] S. Abdallah and M. Kaisers, "Addressing environment non-stationarity by repeating q-learning updates," vol. 17, Apr. 2016.
[14] W. Mao, K. Zhang, R. Zhu, D. Simchi-Levi, and T. Basar, "Near-optimal model-free reinforcement learning in non-stationary episodic mdps," in Proceedings of the 38th International Conference on Machine Learning, M. Meila and T. Zhang, Eds., ser. Proceedings of Machine Learning Research, vol. 139, PMLR, 2021, pp. 7447-7458. [Online]. Available: https://proceedings. mlr.press/v139/mao21b.html
[15] S. Padakandla, P. K. J., and S. Bhatnagar, "Reinforcement learning algorithm for non-stationary environments," Applied Intelligence, vol. 50, no. 11, 3590-3606, Jun. 2020, issn: 1573-7497. doi: 10.1007/ s10489-020-01758-5 [Online]. Available: http://dx.doi. org/10.1007/s10489-020-01758-5
[16] B. Bagus and A. Gepperth, "A study of continual learning methods for q-learning," in International Joint Conference on Neural Networks (IJCNN), IEEE, Jul. 2022, 1-9. doi: 10.1109/ijcnn55064.2022.9892384 [Online]. Available: http ://dx . doi . org / 10.1109 / IJCNN55064.2022.9892384
[17] A. Kumar and D. Singh, "Adaptive epsilon greedy reinforcement learning method in securing iot devices in edge computing," Discover Internet of Things, vol. 4, Nov. 2024. doi: 10.1007/s43926-024-00080-7

[^0]:    ${ }^{1}$ Available at: https://anonymous.4open.science/r/morphin_rl

