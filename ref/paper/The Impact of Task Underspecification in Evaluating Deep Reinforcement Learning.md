# The Impact of Task Underspecification in Evaluating Deep Reinforcement Learning 

Vindula Jayawardana<br>MIT<br>vindula@mit.edu

Catherine Tang<br>MIT<br>cattang@mit.edu

Sirui Li<br>MIT<br>siruil@mit.edu

Dajiang Suo<br>MIT<br>djsuo@mit.edu

Cathy Wu<br>MIT<br>cathywu@mit.edu


#### Abstract

Evaluations of Deep Reinforcement Learning (DRL) methods are an integral part of scientific progress of the field. Beyond designing DRL methods for general intelligence, designing task-specific methods is becoming increasingly prominent for real-world applications. In these settings, the standard evaluation practice involves using a few instances of Markov Decision Processes (MDPs) to represent the task. However, many tasks induce a large family of MDPs owing to variations in the underlying environment, particularly in real-world contexts. For example, in traffic signal control, variations may stem from intersection geometries and traffic flow levels. The select MDP instances may thus inadvertently cause overfitting, lacking the statistical power to draw conclusions about the method's true performance across the family. In this article, we augment DRL evaluations to consider parameterized families of MDPs. We show that in comparison to evaluating DRL methods on select MDP instances, evaluating the MDP family often yields a substantially different relative ranking of methods, casting doubt on what methods should be considered state-of-the-art. We validate this phenomenon in standard control benchmarks and the real-world application of traffic signal control. At the same time, we show that accurately evaluating on an MDP family is nontrivial. Overall, this work identifies new challenges for empirical rigor in reinforcement learning, especially as the outcomes of DRL trickle into downstream decision-making.


## 1 Introduction

Deep reinforcement learning research has progressed rapidly in recent years, achieving super-human level performance in many applications. At the core of DRL research lies the need to engage in rigorous experimental design for conducting evaluations. The lack of rigorous experimental design could lead to profound implications. Researchers may inadvertently mislead themselves and draw incorrect conclusions about DRL including what factors contribute to the success of a method [17, 22], what factors make the results of a method reproducible [21], or whether a method successfully solves one task [45] or multiple tasks [1, 26]. As evidenced by these findings, strong empirical rigor is crucial for research progress as it allows the research community to confidently assess the current state of the field.

The real world induces many complexities for control tasks, and one major complexity is the existence of multiple instances of the same task. Consider the case of a traffic signal control task where the goal is to design a signal control strategy for an intersection. To reliably claim a DRL method solves the traffic signal control problem, one needs to show that the proposed method sufficiently works
for a considerable majority of the signalized intersection instances [34]. We see this requirement of evaluating on a family of instances as an emerging requirement in general, not just limited to traffic signal control, specifically as DRL trickles into real-world applications. We refer to such evaluations as assessing the algorithmic generalization of DRL methods within a task.

However, many studies that evaluate algorithmic generalization of DRL methods within a task ignore this requirement. In traffic signal control, the use of a few select intersection instances is popular for evaluations [4, 43, 3, 24, 44]. Similar discrepancies can also be seen in other application areas such as in autonomous driving [42, 25], healthcare [46], and in chemistry [48]. Such practices may fail to guard against evaluation overfitting [45], in which the DRL method under evaluation records misleadingly high performance by overspecializing to the evaluation instance. As DRL trickles into real-world implementations and critical use cases, not having such practices can have serious implications, ranging from the opportunity cost of employing lower quality methods to hurting confidence in the field.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-02.jpg?height=327&width=1375&top_left_y=795&top_left_x=374)
Figure 1: An illustrative example of a). a default point MDP vs b). a family of point MDPs specified using some environment parameters $\phi$ for evaluations of traffic signal control.

To formalize, consider the traffic signal control task, which is typically represented as a single MDP (Figure 1a). At the same time, the task is underspecified and could easily be represented by a family of MDPs (Figure 1b), each specified using some environment parameters $\phi$ such as the number of lanes, turn configurations, and traffic inflow levels. Standard evaluation practice for assessing algorithmic generalization of DRL methods within the task of traffic signal control is to train and evaluate DRL methods on a point MDP (or a subset of MDPs) chosen from an implicit family of MDPs (e.g., selecting a specific $\phi$ ). We refer to such evaluation approaches as point MDP-based evaluations ${ }^{1}$. Unfortunately, such point MDPs often appear to be selected arbitrarily or in a way that inadvertently simplifies the task. It is well known that the performance of a DRL method is sensitive to the underlying MDP [36, 21, 2]. In this work, we hypothesize that the coupling of an arbitrary selection of point MDPs for evaluation and the general sensitivity of DRL methods can result in a substantial error in the true performance of DRL methods over the implicit MDP family of a task. This, in turn, harms empirical rigor in DRL. We refer this phenomenon as the task underspecification problem in DRL evaluations.

In this work, we take a deep dive into this matter. Our main contribution is identifying an emerging problem motivated by the real-world application of RL: when a point MDP is used in evaluating DRL methods within a task, the point MDP does not exhibit adequate statistical power to draw conclusions about the corresponding MDP family. We demonstrate that this phenomenon exists not only in real-world applications such as traffic signal control but also in standard control benchmarks, which indicates that it may be prevalent across the field. Our methodology consists of augmenting DRL evaluations with appropriately parameterized families of MDPs. We show that in comparison to applying DRL methods to the point MDP, evaluating the MDP family often yields a substantially different relative ranking of methods, which could lead researchers to draw incorrect conclusions about the performance of some methods over others. We demonstrate this phenomenon experimentally in a case study of traffic signal control. We show that DRL methods which were originally reported as outperforming traditional traffic signal control methods, significantly underperform when a family of MDPs is used for evaluation, causing a substantial change in the ranking of methods.

Unlike standard DRL benchmark suites, in which the suite designer has full control over how many MDP instances are included in the suite [27, 39], in real-world applications, the domain dictates how

[^0]many point MDPs are in a task. Whereas benchmark suites often have dozens of MDP instances, we estimate that a task can easily have hundreds or thousands of point MDPs. This thus illuminates new computational and reporting obstacles for evaluating DRL methods within a task. We provide some initial studies on the statistical power of evaluating DRL methods by sampling from the MDP family and use of performance profiles for reporting and conclude that it is a nontrivial problem owing to the sensitivity of today's DRL methods.

Important distinctions: To put our contributions into the context of standard DRL practices, in this work we neither address the evaluations of algorithmic generalization across task families (standard DRL evaluations using task suites) nor evaluations of policy generalization within a task family (as addressed in multi-task, robust RL). Second, we focus on problems where a separate individual DRL model can be trained for each MDP (i.e., to achieve overall better performance). Another parallel line is in which a single agent is designed to perform well on all MDPs of the family (e.g., multi-task learning in robotics). However, in the scope of this work, we do not consider such problems.

In the following sections, unless otherwise stated, by evaluation, we mean evaluations in DRL when evaluating algorithmic generalization of DRL methods within a task.

## 2 Shortcomings of Point MDP-based Evaluations

We illustrate the shortcomings of point MDP-based evaluation by considering an experiment derived from popular DRL benchmarks. We use three popular control tasks (Pendulum, Quad [23], and Swimmer) as example underspecified tasks. For each task, we augment the nominal task to induce a family of MDPs. A summary of the tasks is given in Table 1 along with their augmentations. For each task family, we then specify five point MDPs. More details of the tasks and their corresponding modifications are given in the Appendix B. 1 We consider three popular DRL algorithms (PPO [38], TRPO [37] and TD3 [19]) for evaluation on the tasks. We have verified that each modified point MDP is not under-actuated and that given actuator limits, all are solvable.

Table 1: Control task and the MDP families.
| Task | Task description | MDP family |
| :--- | :--- | :--- |
| Quad | - 2D quadcopter in an obstacle course.<br>- Goal: maneuver a 2D quadcopter through an obstacle course using its vertical acceleration as the control action.<br> | - MDPs with varying obstacle course lengths (upper obstacle length and lower obstacle length). |
| Pendulum | - A pendulum that can swing.<br>- Goal: swing the pendulum upright.<br> | - MDPs with varying masses and lengths of the pendulum. |
| Swimmer | - MuJoCo 3-link swimming robot in a viscous fluid.<br>- Goal: make the robot swim forward as fast as possible by actuating the two joints.<br> | - MDPs with varying capsule sizes for the segments comprising the robot swimmer. |


Observation 1: Reporting evaluations based on point MDPs can be misleading.
Previous works commonly use three criteria for selecting a point MDPs for evaluations. 1) random MDP: a random MDP is used to model a somewhat arbitrary selection of an MDPs from the family (e.g., a random selection of a signalized intersection for training a traffic signal control agent [4]) 2) generic MDP: an MDP that represents the key characteristics of the MDPs in the family (e.g., the use of a generic cancer progression model for training a chemotherapy designing agent [46]) and 3) simplified MDP: an MDP that simplifies the modeling (e.g., zero-error instrument modeling when training an agent for chemical reaction optimization [48]).

In Figure 2, we report the evaluations of the DRL methods on each point MDP described in Table 1 for the three control tasks. That is, each method is trained and evaluated on each individual point MDP. Given an MDP family, all child MDPs are considered possible random MDPs. For each task, ★ denotes the generic MDP, and † represents the simplified MDP. The simplified MDP is chosen as the "easiest" MDP, i.e., simplifies the transition dynamics. The generic MDP is the parametric mean MDP of the other four MDPs in the family.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-04.jpg?height=490&width=1351&top_left_y=247&top_left_x=385)
Figure 2: Performance comparison of point MDP-based evaluations of the three control tasks. The x-axis represents the five point MDPs. For Quad, performance is a normalized score of the distance the quadcopter traveled before crashing or reaching the goal with respect to the total distance required to travel (higher the better). For the pendulum, it is the time to swing the pendulum upright (lower the better), and for the swimmer, it is the time to reach the goal (lower the better).

We observe a few interesting phenomena (1) the same method yield significant differences in performance under different point MDPs for all three tasks, (2) simplified MDPs generally achieve better performance than other point MDPs in the family, and (3) comparing DRL methods based on point MDPs can provide conflicting conclusions (e.g., conflicting relative performance benefits) based on which point MDP is used for evaluations. For example, for Quad, point MDP $(0,6)$ indicates both PPO and TRPO are equally well-performing. However, under point MDP (0.5,3), we see that PPO outperforms TRPO with approximately 0.75 point difference. These observations highlight the variability of point MDP-based evaluations and the uncertainties involved. Such evaluations could mislead the community to incorrectly conclude that one method is better than another and thereby hinder the scientific progress of the field.

Observation 2: DRL training can be sensitive to the selected point MDP properties. It is generally known that DRL training is sensitive to the underlying MDP. Therefore, selecting a point MDP from a family can demonstrate a training impact that does not generalize to other MDPs in the family. Subsequently, the performance of the DRL method could be overestimated or underestimated.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-04.jpg?height=443&width=1356&top_left_y=1605&top_left_x=385)
Figure 3: Training progress of each task for different point MDPs. For Quad, performance is a normalized score that indicates the distance the quadcopter traveled before crashing or reaching the goal with respect to the total distance required to travel (higher the better). In the pendulum, the training performance is measured as the time to swing the pendulum upright (lower the better). For the swimmer, the training performance is measured as the time to reach the goal (lower the better).

We demonstrate this phenomenon using our three control tasks in Figure 3 when using the PPO algorithm for training ${ }^{2}$. First, in Quad (Figure 3a), reaching the goal means achieving a normalized

[^1]score of 1. However, only under a few of the point MDPs, the agent reaches the goal during training. Specifically, 2 out of 5 settings converge to a local minimum (crashing on the same obstacle as training progress). Similarly, in Figure 3b for the pendulum, under one of the MDPs the agent does not achieve the goal (stuck at the 200 steps mark) while under the other four, the agent achieves the goal. Finally, we see similar behavior in Swimmer task in Figure 3c where under one point MDP the agent fails to achieve the goal (stuck at the 5000 steps) during training and succeeds under others. Further examples of training complications under other DRL algorithms are given in Appendix B.3.

We hypothesize one of the root causes of this phenomenon is the complexity differences in point MDPs. For example, in Quad, making the obstacle-free course narrower requires the DRL agent to explore some specific actions different from what it would otherwise need to explore when the course is wider. This effectively makes the training process harder for point MDPs with narrower paths. Another potential cause is MDP designers' over-fitting MDP design to point MDPs. For example, in the pendulum, the default reward function penalizes higher torque values while encouraging reaching the goal with a weighted composite reward. MDP designers may over-fit the weighting values to a selected point MDP which does not generalize to the entire family. This can result in point MDPs with higher pendulum mass failing if the weight on the torque limits is higher.

## 3 Notation and Formalism

Given a sequential decision-making task $T$ and a reinforcement learning method $R$ to be evaluated, we consider the setting where there are $M$ possible point MDPs in the family of MDPs. In general, despite the illustrative examples in the previous section, $M$ can be quite large. Let $N$ denote a computational budget in terms of the number of models that can be trained ${ }^{3}$. We assume that $M \gg N$; that is, we cannot evaluate the given RL method on all MDPs in the family.

As we demonstrated in Section 2, the performance of a DRL method $R$ can significantly depend on the choice of the point MDP. As suggested by previous work [1], it is therefore warranted to model the performance of $R$ as a real-valued random variable $X_{R}$. This means a normalized performance score $s_{R, i}$ for a given $R$ and a point MDP $i$ is a realization of the random variable $X_{R}$. We normalize point MDP performance scores by linearly rescaling scores based on a given baseline. For example, scores in Atari games are typically normalized with respect to an average human [32, 1].

Given a family of MDPs, a point MDP $i$ may be more important or common than another point MDP $j$. This is a common requirement in the real world where practitioners have predefined performance requirements, such as the performance of a signalized intersection in an urban area may be more important than a signalized intersection in a sub urban area in traffic signal control [11]. This importance score $p_{T, i}$ of a point MDP $i$ on task $T$ can be considered as a realization of a realvalued random variable $Y_{T}$. This means depending on the importance scores of each point MDP, a distribution can be generated for the MDP family. For $\tau \in \mathbb{R}^{n}$ where $\tau$ represents the point MDP context, we therefore define the point MDP distribution as $F(\tau)=P\left(Y_{T}\right)$.

Assumption: For a given task $T$, we assume $p_{T, i}$ is given for each MDP $i$.
Definition 1 The overall performance of a $D R L$ method $R$ on task $T$ is defined as $E_{R}^{T}=\mathbb{E}\left[X_{R}\right]=$ $\sum_{i=1}^{|U|} s_{R, i} p_{T, i}$ where $U$ is the set of point MDPs.

However, obtaining $E_{R}^{T}$ is not always possible because of the budget constraint $M \gg N$. Therefore, a potential solution is to select a subset $V$ of point MDPs from the MDP family to perform an evaluation. Accordingly, the estimated performance of the method $R$ on task $T$ is $\hat{E}_{R}^{T}=\sum_{i=1}^{|V|} s_{R, i} p_{T, i}$. Clearly, if not careful, selecting different subsets can greatly affect the accuracy of the evaluations.

An intuitive approach to selecting a subset of point MDPs is to assess the contribution $c_{i}$ of each point MDP $i$ to overall evaluation. Contribution depends both on the importance score, which is given, and performance score, which incurs a computational cost to evaluate, and can be defined as $c_{i}=s_{R, i} p_{T, i}$. Thus, we seek to find the set of point MDPs that has the highest contributions to the overall evaluation. Given that we wish to estimate the contribution of individual point MDPs without

[^2]assessing the overall performance $E_{R}^{T}$, this poses a chicken-and-egg problem. In the subsequent sections, we propose approximation techniques that one can employ to identify a subset $V$ based on the approximated contributions.

## 4 Case Study: Traffic Signal Control

To validate the shortcomings of point MDP-based evaluations, we consider an established benchmark that exhibits a large implicit family of MDPs describing a single task and wherein there could be significant real-world implications. In particular, we consider the evaluations of DRL methods on the traffic signal control task, leveraging the RESCO benchmark [4]. We use six algorithms from RESCO in our case study, namely: IDQN, IPPO [3], MPLight [10], MPLight*, Fine-tuned Fixed time and Max pressure [41]. Further details can be found in Appendix C. 1

Naturally, traffic signal control should be considered on multiple intersection geometries and vehicle flow levels, hence a family of MDPs. We base our importance score $p_{T, i}$ of each intersection on the frequency of occurrence within a geographic region and the performance score $s_{R, i}$ as the normalized per vehicle average delay. Scores are normalized based on an untuned yet sufficiently performant fixed time controller baseline. The importance scores and the intersections used to build the point MDP distribution of the intersections are taken from Salt Lake City in Utah. We use 164 unique intersections and refer the reader to Appendix C. 2 for more details on building this distribution.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-06.jpg?height=892&width=1326&top_left_y=1083&top_left_x=391)
Figure 4: Performance vs the number of point MDPs that demonstrate the performance for all traffic signal control methods in RESCO. 164 unique point MDPs were considered for each method.

In Figure 4, we report the performance of each of six methods on 164 unique point MDPs and the reported performance as per [4] ${ }^{4}$ First, we observe significant variations in the performance based on the point MDP used for evaluations. Specifically, all DRL methods demonstrate a significant variation while non-DRL methods demonstrate comparatively low yet considerable variations. Second, we observe that the reported performances in related literature can be significantly biased. As an example, IDQN, IPPO and MPLight performances are clearly overestimated. To quantitatively analyze the potential shortcomings, we denote the performance of each method over the entire MDP family in Figure 5.

[^3]![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-07.jpg?height=410&width=544&top_left_y=254&top_left_x=376)
Figure 5: Overall performance (lower the better) outperform an untuned fixed time controller). It is thus clear that point MDP-based evaluations can be misleading and may pose performance benefits that do not generalize to the MDP family. ${ }^{5}$

## 5 Further Evidence on Shortcomings of Point MDP-based Evaluations

To further validate the shortcomings of point MDP-based evaluations and the impact, we look at three popular DRL control tasks: cartpole (discrete actions), pendulum (continuous actions), and half-cheetah (continuous actions). For each task, we devise a family of MDPs as described in Table 5 in Appendix D. 1. Our MDP families consist of 576, 180, and 120 point MDPs for cartpole, pendulum, and half cheetah, respectively. Due to space limitations, we provide an in-depth analysis of performance variations in Appendix D. 2 and only provide a summary of the analysis in this section. In Figure 6, we show the significant discrepancies in overall performance and the reported performances. The reported performance of each task is measured by training and evaluating DRL methods on commonly used single point-MDP given in common benchmark suites.

We see significant result changes when evaluated on the point MDP family. For example, in cartpole (Figure 6a), all reported performances achieve the best score of 1.0 while we see a significantly different overall performance. Although under reported performance, all four DRL methods for cartpole are ranked as equally well-performing, we see an interesting rank change as some methods underperform when considering their overall performance. Similar insights can be seen in Pendulum (Figure 6b) and in half cheetah (Figure 6c).

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-07.jpg?height=382&width=1356&top_left_y=1598&top_left_x=385)
Figure 6: Discrepancies between reported vs. overall performance of popular DRL methods in cartpole, pendulum and half cheetah when evaluated for algorithmic generalization within the task.

## 6 Reliable Evaluations Within a Task

In Section 2, 4 and 5, we demonstrate the shortcomings of point MDP-based evaluations. In this section, we discuss the challenges that arise as a result of conducting MDP family-based evaluations. We present three main challenges and an initial set of recommendations to the research community as summarized in Table 2.

[^4]Table 2: Summary of challenges and initial recommendations
| Challenge | Our recommendation |
| :--- | :--- |
| Lack of benchmarks | - Create benchmarks that depict MDP families.<br>- Publish datasets of MDP families of control tasks including point-MDP distributions.<br>- Incentivize publication of such datasets and control task at leading conferences.<br> |
| Large families of MDPs with limited computational budgets | - Adopt performance approximations using clustering and random sampling under a computational budget.<br>- Standardize the evaluations by making the selected pointMDPs public.<br> |
| Lack of emphasize on all point-MDP performances | - Use performance profiles to show a detailed view of how overall performance changes with point MDPs |


### 6.1 Create data sets of MDP families to benchmark RL methods in evaluations

The use of benchmark datasets for evaluations is well-established in supervised learning. From computer vision [12] and biological data [29] to natural language processing [35], standard datasets are being used for evaluations of deep learning methods. In DRL, the practice is different. In assessing algorithmic generalization of DRL methods within a task, instead of published datasets, researchers use standardized benchmark suites like RESCO for traffic signal control [4], and Vinitsky et al. [42] for mixed autonomy traffic.

However, we recognize that current state-of-the-art benchmarks alone are not sufficient to standardize the evaluations in DRL. The main limitation is that they only provide select point MDPs and do not consider the family of possible MDPs. As many real-world applications inherently demonstrate a family of MDPs, the current DRL standardization of evaluations may steer the research community in a vacuum, while realistically useful DRL methods may get rejected or not even developed.

Therefore, our first recommendation is to create DRL benchmark suites which inherently demonstrate a requirement to incorporate a family of MDPs. However, which MDPs to include in a given family is task-dependent, and the expertise of domain experts may be needed. Second, we also encourage the research community to actively create MDP families for existing control tasks (e.g., different signalized intersections as traffic signal control MDP family) and publish them publically. Finally, we also encourage main artificial intelligence conferences with datasets and benchmark tracks like NeurIPS to encourage the community to publish such datasets and tasks and to include necessary check-ins in the paper submission checklists.

### 6.2 Evaluate DRL methods on a family of MDPs instead of point MDPs

In Section 2, 4 and 5, we demonstrated the shortcomings of point MDP-based evaluations. Therefore, our next recommendation is to encourage researchers to use families of MDPs instead of point MDPs in DRL evaluations. However, evaluating performance over an entire family of MDPs can often be computationally expensive to carry out in practice due to the large cardinality of the family. A solution is to conduct performance approximations. While more sophisticated methods like active learning approaches are possible, we resort to effective yet straightforward techniques to bolster the adoptability of the techniques within a wider community.

We present three techniques: (1) M1: random sampling with replacements from the point MDP distribution, (2) M2: random sampling without replacements, and (3) M3: clustering point MDPs using k-means and assigning probability mass of all point MDPs that belong to same cluster to its centroid. More details of each method and more analysis can be found in Appendix E. 1

In Figure 7, we denote the approximate evaluations of IDQN, IPPO and Fixed time methods in traffic signal control in comparison to the ground-truth performance while varying the budget size. In general, k-means clustering-based approximation produces better estimates than the other two techniques with smaller standard deviations. Specifically, if the budget size is half the total MDP family size, k -means clustering demonstrates reasonably accurate performance estimates. Also,

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-09.jpg?height=373&width=1360&top_left_y=247&top_left_x=382)
Figure 7: Approximated performance evaluations over a family of MDPs in traffic signal control with varying budget limits. Closer to the overall performance the better.

publishing the selection of point MDPs as data sets can enable reproducibility and standardization of the evaluations of the tasks. A sensitivity analysis of the proposed techniques to the underlying point MDP distribution is also given in Appendix E.2.

Remarks. We acknowledge that there are other factors to consider for a computational budget, including hyperparameter tuning [26] and training using multiple random seeds within each point MDP [1]. Here, we focus on the computational budget allotted for the task underspecification issue.

### 6.3 Use performance profile of the MDP family instead of point MDP performance

Inspired by the idea of performance profiling for DRL evaluations [1] and in optimization software [13], our final recommendation is to report the performance of a DRL method over a family of MDPs as a performance profile. Although the overall performance of a DRL method over a family of MDPs can yield more reliable evaluations than evaluating on a point MDP, it may encapsulate further insights into the method's performance. By representing the performance of a method as a performance profile, a more detailed visualization of the performance over the point MDPs can be illustrated.

In Figure 8, we present an example performance profile for k-means clustering-based performance approximation with a budget size of 80 models in the traffic signal control task.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-09.jpg?height=462&width=776&top_left_y=1561&top_left_x=378)
Figure 8: Performance profile of k -means clustering based performance approximation with budget size of 80 models in traffic signal control task.

A performance profile illustrates what point MDPs are most probable in the distribution and how each of the point MDP contributes to the final estimate of the performance. It enables direct comparison of methods. In particular, if the cumulative performance curve of method A is strictly below method B, method A is said to stochastically dominate method B (lower the score the better) [1]. Furthermore, point MDPs in which a method seemingly under-
performs is easily visible, giving a clear overview of where the limitations and strengths are originating from.

## 7 Related Work

Deep reinforcement learning algorithms have notoriously high variance, resulting in reliability and reproducibility issues when applying them to real-world applications [1, 26, 9, 8]. Designing sound methodologies for conducting performance evaluations is, therefore, critical. To our knowledge, Falkenauer [18] first identified overfitting a design to a selected problem instance as a cause for concern. Whiteson et al. [45] later used the same motivation to argue similar overfitting can happen,
particularly in reinforcement learning. We look at the algorithmic generalization of DRL methods within a task, which poses different requirements and properties compared to previous works.

The use of a family of problem instances is not new. It has been used in combinatorial auctions [30] and in reinforcement learning [7, 28]. Recently, MDP families have been used to achieve better generalization in DRL. Benjamins et al. [6] argue that generalization in DRL is held back by factors stemming in part from a lack of problem formalization. Benchmarks suites such as CARL [5] are proposed to use MDP families to study generalization. Eimer et al. [16] further show that such DRL problems demonstrate challenges that the DRL community has not looked at carefully.

The family of MDPs has been formally modeled in multiple ways in the literature. The most recent and general method is to model the problem as a Contextual Markov Decision Processes (cMDP) [6] where all MDPs in the family share the same MDP configuration except for the transition function and the reward function. In Hidden Parameter MDPs [14], only the transition function changes but keep the reward function fixed over the family of MDPs. Epistemic POMDPs introduced by Ghosh et al. [20] are a special case of a cMDP where the context is assumed to be unobservable. They show that there is implicit partial observability under generalization to unseen test conditions from a limited number of training conditions. This phenomenon translates even a fully observed MDP into POMDP. In comparison to these formulations, we do not restrict what components of an MDP can or should change in evaluations. We let that be defined by the domain of the task.

## 8 Conclusion and Future Work

In this work, we identify an important yet overlooked issue of task underspecification in DRL evaluations-the reliance of reporting outcomes on select point MDPs. We experimentally demonstrate that evaluating the MDP family often yields a substantially different relative ranking of methods compared to evaluating on select MDPs. Moreover, evaluating on a family of MDPs is not trivial and is faced with multiple challenges. One exciting avenue for future work is to explore if similar shortcomings occur when evaluating the algorithmic generalization of DRL methods across tasks. Furthermore, our recommendations for the related challenges when conducting reliable evaluations with a family of MDPs are only a starting point for more focused research. Future research can shed light on these directions, including designing efficient yet effective methods that can produce good approximate performance estimates. Overall, we intend for our findings to raise awareness of task underspecification that impacts the empirical rigor of DRL and aim to help move the needle toward a more disciplined science overall.

## 9 Broader Impact

Although there is not a single definition of responsible machine learning, the Institute for Ethical AI \& Machine Learning has developed a series of eight principles to guide the responsible development of machine learning systems. Practical accuracy is one of the principles, which emphasizes that accuracy and cost metric functions are aligned to the domain-specific applications. This article contributes to bolstering the practical accuracy of RL, when employed for a complex downstream decision (e.g. whether to adopt an RL method for a societal system), by highlighting some limitations of current standard RL research practices and proposing to explicitly consider a family of MDPs that constitutes the complex decision. On the other hand, even with more empirically rigorous ML practices, there are still subjective aspects of the task distribution (analogous to the family of MDPs in RL), so it remains important to not over-index on RL-based evaluations.

## 10 Acknowledgments

This work was supported by the MIT Amazon Science Hub, the US DOT's Federal Highway Administration and Utah Department of Transportation under project number F-ST99(783), the MIT-IBM Watson AI Lab, a gift from Mathworks, and the National Science Foundation (NSF) under grant number 2149548. The authors acknowledge MIT SuperCloud and the Lincoln Laboratory Supercomputing Center for providing computational resources supporting the research results in this paper. The authors are also grateful for insightful discussions with Jiaqi Zhang and the constructive suggestions from the anonymous reviewers.

## References

[1] Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C Courville, and Marc Bellemare. Deep reinforcement learning at the edge of the statistical precipice. Advances in Neural Information Processing Systems, 34, 2021.
[2] Marcin Andrychowicz, Anton Raichuk, Piotr Stańczyk, Manu Orsini, Sertan Girgin, Raphael Marinier, Léonard Hussenot, Matthieu Geist, Olivier Pietquin, Marcin Michalski, et al. What matters in on-policy reinforcement learning? a large-scale empirical study. arXiv preprint arXiv:2006.05990, 2020.
[3] James Ault, Josiah P. Hanna, and Guni Sharon. Learning an interpretable traffic signal control policy. In Proceedings of the 19th International Conference on Autonomous Agents and MultiAgent Systems, AAMAS '20, page 88-96, Richland, SC, 2020. International Foundation for Autonomous Agents and Multiagent Systems.
[4] James Ault and Guni Sharon. Reinforcement learning benchmarks for traffic signal control. In Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2021.
[5] Carolin Benjamins, Theresa Eimer, Frederik Schubert, André Biedenkapp, Bodo Rosenhahn, Frank Hutter, and Marius Lindauer. Carl: A benchmark for contextual and adaptive reinforcement learning. In NeurIPS 2021 Workshop on Ecological Theory of Reinforcement Learning, December 2021.
[6] Caroline Benjamins, Theresa Eimer, Frederik Schubert, Aditya Mohan, Andr'e Biedenkapp, Bodo Rosenhahn, Frank Hutter, and Marius Thomas Lindauer. Contextualize me - the case for context in reinforcement learning. ArXiv, abs/2202.04500, 2022.
[7] Shalabh Bhatnagar, Mohammad Ghavamzadeh, Mark Lee, and Richard S Sutton. Incremental natural actor-critic algorithms. Advances in neural information processing systems, 20, 2007.
[8] Johan Bjorck, Carla P Gomes, and Kilian Q Weinberger. Is high variance unavoidable in rl? a case study in continuous control. International Conference on Learning Representations, 2022.
[9] Stephanie CY Chan, Samuel Fishman, John Canny, Anoop Korattikara, and Sergio Guadarrama. Measuring the reliability of reinforcement learning algorithms. International Conference on Learning Representations, 2020.
[10] Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, and Zhenhui Li. Toward a thousand lights: Decentralized deep reinforcement learning for largescale traffic signal control. Proceedings of the AAAI Conference on Artificial Intelligence, 34(04):3414-3421, Apr. 2020.
[11] Janusz Chodur, Krzysztof Ostrowski, and Marian Tracz. Variability of capacity and traffic performance at urban and rural signalised intersections. Transportation Research Procedia, 15:87-99, 2016. International Symposium on Enhancing Highway Performance (ISEHP), June 14-16, 2016, Berlin.
[12] Patrick Dendorfer, Hamid Rezatofighi, Anton Milan, Javen Shi, Daniel Cremers, Ian Reid, Stefan Roth, Konrad Schindler, and Laura Leal-Taixé. Mot20: A benchmark for multi object tracking in crowded scenes. arXiv preprint arXiv:2003.09003, 2020.
[13] Elizabeth D. Dolan and Jorge J. Moré. Benchmarking optimization software with performance profiles. Mathematical Programming, 91:201-213, 2002.
[14] Finale Doshi-Velez and George Dimitri Konidaris. Hidden parameter markov decision processes: A semiparametric regression approach for discovering latent task parametrizations. IJCAI : proceedings of the conference, 2016:1432-1440, 2016.
[15] Utah DOT. Udot data portal, 2022.
[16] Theresa Eimer, Carolin Benjamins, and Marius Lindauer. Hyperparameters in contextual rl are highly situational. In NeurIPS 2021 Workshop on Ecological Theory of Reinforcement Learning, 2021.

[17] Logan Engstrom, Andrew Ilyas, Shibani Santurkar, Dimitris Tsipras, Firdaus Janoos, Larry Rudolph, and Aleksander Madry. Implementation matters in deep policy gradients: A case study on ppo and trpo. International Conference on Learning Representations, 2020.
[18] Emanuel Falkenauer. On method overfitting. Journal of Heuristics, 4(3):281-287, 1998.
[19] Scott Fujimoto, Herke Hoof, and David Meger. Addressing function approximation error in actor-critic methods. In International conference on machine learning, pages 1587-1596. PMLR, 2018.
[20] Dibya Ghosh, Jad Rahme, Aviral Kumar, Amy Zhang, Ryan P. Adams, and Sergey Levine. Why generalization in rl is difficult: Epistemic pomdps and implicit partial observability. In Neural Information Processing Systems, 2021.
[21] Peter Henderson, Riashat Islam, Philip Bachman, Joelle Pineau, Doina Precup, and David Meger. Deep reinforcement learning that matters. In Proceedings of the AAAI conference on artificial intelligence, volume 32, 2018.
[22] Andrew Ilyas, Logan Engstrom, Shibani Santurkar, Dimitris Tsipras, Firdaus Janoos, Larry Rudolph, and Aleksander Madry. A closer look at deep policy gradients. International Conference on Learning Representations, 2020.
[23] Jeevana Priya Inala, Osbert Bastani, Zenna Tavares, and Armando Solar-Lezama. Synthesizing programmatic policies that inductively generalize. In International Conference on Learning Representations, 2020.
[24] Vindula Jayawardana, Anna Landler, and Cathy Wu. Mixed autonomous supervision in traffic signal control. In 2021 IEEE International Intelligent Transportation Systems Conference (ITSC), pages 1767-1773, 2021.
[25] Vindula Jayawardana and Cathy Wu. Learning eco-driving strategies at signalized intersections. European Control Conference (ECC), 2022.
[26] Scott Jordan, Yash Chandak, Daniel Cohen, Mengxue Zhang, and Philip Thomas. Evaluating the performance of reinforcement learning algorithms. In International Conference on Machine Learning, pages 4962-4973. PMLR, 2020.
[27] Lukasz Kaiser, Mohammad Babaeizadeh, Piotr Milos, Blazej Osinski, Roy H. Campbell, K. Czechowski, D. Erhan, Chelsea Finn, Piotr Kozakowski, Sergey Levine, Ryan Sepassi, G. Tucker, and Henryk Michalewski. Model-based reinforcement learning for atari. International Conference on Learning Representations, 2020.
[28] Shivaram Kalyanakrishnan and Peter Stone. An empirical analysis of value function-based and policy search reinforcement learning. In Proceedings of The 8th International Conference on Autonomous Agents and Multiagent Systems-Volume 2, pages 749-756, 2009.
[29] Michael K. K. Leung, Andrew Delong, Babak Alipanahi, and Brendan J. Frey. Machine learning in genomic medicine: A review of computational problems and data sets. Proceedings of the IEEE, 104(1):176-197, 2016.
[30] Kevin Leyton-Brown, Mark Pearson, and Yoav Shoham. Towards a universal test suite for combinatorial auction algorithms. In Proceedings of the 2nd ACM conference on Electronic commerce, pages 66-76, 2000.
[31] Open Street Map. Open street map, 2022.
[32] Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Andrei A Rusu, Joel Veness, Marc G Bellemare, Alex Graves, Martin Riedmiller, Andreas K Fidjeland, Georg Ostrovski, et al. Human-level control through deep reinforcement learning. Nature, 518(7540):529-533, 2015.
[33] Utah Department of Transportation. Automated traffic signal performance measures component details. 2020.

[34] Afshin Oroojlooy, Mohammadreza Nazari, Davood Hajinezhad, and Jorge Silva. Attendlight: Universal attention-based reinforcement learning model for traffic signal control. In Proceedings of the 34th International Conference on Neural Information Processing Systems, NIPS'20, Red Hook, NY, USA, 2020. Curran Associates Inc.
[35] Yifan Peng, Shankai Yan, and Zhiyong Lu. Transfer learning in biomedical natural language processing: an evaluation of bert and elmo on ten benchmarking datasets. Proceedings of the 18th BioNLP Workshop and Shared Task, 2019.
[36] Daniele Reda, Tianxin Tao, and Michiel van de Panne. Learning to locomote: Understanding how environment design matters for deep reinforcement learning. In Motion, Interaction and Games, pages 1-10. 2020.
[37] John Schulman, Sergey Levine, P. Abbeel, Michael I. Jordan, and Philipp Moritz. Trust region policy optimization. ArXiv, abs/1502.05477, 2015.
[38] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. ArXiv, abs/1707.06347, 2017.
[39] Yuval Tassa, Yotam Doron, Alistair Muldal, Tom Erez, Yazhe Li, Diego de Las Casas, David Budden, Abbas Abdolmaleki, Josh Merel, Andrew Lefrancq, Timothy P. Lillicrap, and Martin A. Riedmiller. Deepmind control suite. ArXiv, abs/1801.00690, 2018.
[40] UDOT. Aadt unrounded, 2019.
[41] Pravin Varaiya. Max pressure control of a network of signalized intersections. Transportation Research Part C: Emerging Technologies, 36:177-195, 2013.
[42] Eugene Vinitsky, Aboudy Kreidieh, Luc Le Flem, Nishant Kheterpal, Kathy Jang, Cathy Wu, Fangyu Wu, Richard Liaw, Eric Liang, and Alexandre M Bayen. Benchmarks for reinforcement learning in mixed-autonomy traffic. In Conference on robot learning, pages 399-409. PMLR, 2018.
[43] Hua Wei, Nan Xu, Huichu Zhang, Guanjie Zheng, Xinshi Zang, Chacha Chen, Weinan Zhang, Yanmin Zhu, Kai Xu, and Zhenhui Li. CoLight. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management. ACM, nov 2019.
[44] Hua Wei, Guanjie Zheng, Huaxiu Yao, and Zhenhui Li. Intellilight: A reinforcement learning approach for intelligent traffic light control. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining, pages 2496-2505. ACM, 2018.
[45] Shimon Whiteson, Brian Tanner, Matthew E. Taylor, and Peter Stone. Protecting against evaluation overfitting in empirical reinforcement learning. In 2011 IEEE Symposium on Adaptive Dynamic Programming and Reinforcement Learning (ADPRL), pages 120-127, 2011.
[46] Yufan Zhao, Michael R. Kosorok, and Donglin Zeng. Reinforcement learning design for cancer clinical trials. Statistics in Medicine, 28, 2009.
[47] Guanjie Zheng, Yuanhao Xiong, Xinshi Zang, J. Feng, Hua Wei, Huichu Zhang, Yong Li, Kai Xu, and Zhenhui Jessie Li. Learning phase competition for traffic signal control. Proceedings of the 28th ACM International Conference on Information and Knowledge Management, 2019.
[48] Zhenpeng Zhou, Xiaocheng Li, and Richard N. Zare. Optimizing chemical reactions with deep reinforcement learning. ACS Central Science, 3:1337-1344, 2017.

## Checklist

1. For all author...
(a) Do the main claims made in the abstract and introduction accurately reflect the paper's contributions and scope? [Yes]
(b) Did you describe the limitations of your work? [Yes] See Section 8.
(c) Did you discuss any potential negative societal impacts of your work? [Yes]
(d) Have you read the ethics review guidelines and ensured that your paper conforms to them? [Yes]
2. If you are including theoretical results...
(a) Did you state the full set of assumptions of all theoretical results? [N/A]
(b) Did you include complete proofs of all theoretical results? [N/A]
3. If you ran experiments...
(a) Did you include the code, data, and instructions needed to reproduce the main experimental results (either in the supplemental material or as a URL)? [Yes] See Table 3 and Section C in Appendix.
(b) Did you specify all the training details (e.g., data splits, hyperparameters, how they were chosen)? [Yes] Provided the details in the respective sections where they are discussed.
(c) Did you report error bars (e.g., with respect to the random seed after running experiments multiple times)? [Yes]
(d) Did you include the total amount of compute and the type of resources used (e.g., type of GPUs, internal cluster, or cloud provider)? [N/A]
4. If you are using existing assets (e.g., code, data, models) or curating/releasing new assets...
(a) If your work uses existing assets, did you cite the creators? [Yes]
(b) Did you mention the license of the assets? [Yes] Attribution-NonCommercial-ShareAlike 2.0 Generic (CC BY-NC-SA 2.0)
(c) Did you include any new assets either in the supplemental material or as a URL? [N/A]
(d) Did you discuss whether and how consent was obtained from people whose data you're using/curating? [N/A]
(e) Did you discuss whether the data you are using/curating contains personally identifiable information or offensive content? [N/A]
5. If you used crowdsourcing or conducted research with human subjects...
(a) Did you include the full text of instructions given to participants and screenshots, if applicable? [N/A]
(b) Did you describe any potential participant risks, with links to Institutional Review Board (IRB) approvals, if applicable? [N/A]
(c) Did you include the estimated hourly wage paid to participants and the total amount spent on participant compensation? [N/A]

## Appendix

## A Introduction

## A. 1 Task underspecification in common benchmark DRL tasks

In Table A.1, we present some of the commonly used DRL benchmark tasks for evaluations and some ways they may be underspecified. We note that the ways in which a task is underspecified may depend on the application context, and thus the table is meant to be illustrative rather than exhaustive.

| Task | Underspecification |
| :--- | :--- |
| Cartpole | - Cart mass, pole mass, pole length, and gravity. |
| Mountain car | - Heights of the mountains, the trigonometric curves defining the mountains, and gravity. |
| Lunar lander | - Landing polygon size, lander leg heights, widths, and gravity changes. |
| Acrobot | - Masses and lengths of the two links connected linearly to form a acrobot chain. |
| Pendulum | - Mass and length of the pendulum. |
| Swimmer | - Capsule sizes for the segments comprising the robot. |
| Walker2D | - Capsule sizes for the segments comprising the robot. |
| Breakout | - Paddle length and friction of the paddle surface. |
| Pong | - Paddle lengths. |

## B Shortcomings of Point MDP-based Performance Evaluations

## B. 1 Example task configurations

Table 3 provides the MDP configurations that was used in Section 2 for elaborating on the potential shortcomings of point MDP-based evaluations. For each task, ★ denotes the generic MDP, and † represents the simplified MDP. The simplified MDP is usually designed to be what is supposed to be the easiest MDP or the one that simplifies the transition dynamics. The generic MDP is the parametric mean MDP of four other MDPs of the family. We verified that all the MDPs provided in Table 3 can be solved under the enforced actuator limits and that none of the settings are under-actuated.

Table 3: Control task and the MDP families. For each task, ★ denotes the generic MDP and † represents the simplified MDP.

| Task | Task description | MDP family |
| :--- | :--- | :--- |
| Quad | - Goal: maneuver a 2D quadcopter through an obstacle course using its vertical acceleration as the control action.<br>- MDP family: MDPs with varying the obstacle course lengths (upper obstacle length $u$ and lower obstacle length $l$ )<br> | - $(\mathrm{u}=0.0, \mathrm{l}=6.0)^{\dagger}$<br>- $(\mathrm{u}=0.5, \mathrm{l}=3.0)$<br>- $(\mathrm{u}=0.625, \mathrm{l}=4.0)^{\star}$<br>- $(\mathrm{u}=1.0, \mathrm{l}=2.0)$<br>- $(\mathrm{u}=1.0, \mathrm{l}=5.0)$<br> |
| Pendulum | - Goal: swing up the pendulum.<br>- MDP family: MDPs with varying masses $(m)$ and lengths ( $l$ ) of the pendulum<br> | - $(\mathrm{m}=1.0, \mathrm{l}=1.0)^{\dagger}$<br>- $(\mathrm{m}=1.5, \mathrm{l}=4.0)$<br>- $(\mathrm{m}=1.875, \mathrm{l}=5.25)^{\star}$<br>- $(\mathrm{m}=2.0, \mathrm{l}=6.0)$<br>- $(\mathrm{m}=3.0, \mathrm{l}=10.0)$<br> |
| Swimmer | - MuJoCo 3-link swimming robot in a viscous fluid.<br>- Goal: make the robot swim forward as fast as possible by actuating the two joints.<br>- MDP family: MDPs with varying capsule sizes for the segments comprising the robot swimmer ( $a, b$ and $c$ )<br> | -MDP $1=(a=0.10, b=0.10$, c=0.10)<br>-MDP $2=(a=0.15, b=0.15$, c=0.15)<br>-MDP $3=(a=0.10, b=0.15$, $\mathrm{c}=0.10$ )<br>-MDP $4=(a=0.05, b=0.05$, $\mathrm{c}=0.05)^{\dagger}$<br>-MDP $5=(\mathrm{a}=0.10, \mathrm{~b}=0.1125$, $\mathrm{c}=0.10)^{\star}$<br> |

## B. 2 Visual illustrations of MDP families

In Figures 9, 10 and 11, we visually demonstrate the family of MDPs described in Table 3.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-16.jpg?height=326&width=1319&top_left_y=1339&top_left_x=391)
Figure 9: Visual illustration of family of point MDPs used in the Swimmer task

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-16.jpg?height=204&width=1355&top_left_y=1765&top_left_x=387)
Figure 10: Visual illustration of family of point MDPs used in the Quad task

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-16.jpg?height=330&width=1262&top_left_y=2091&top_left_x=437)
Figure 11: Visual illustration of family of point MDPs used in the Pendulum task

## B. 3 Further examples on illustrating DRL training can be sensitive to the selected point MDP properties.

Figure 12 illustrates another example set of training curves for illustrating observation 2 of Section 2. Here we use TRPO for training Quad and Swimmer, whereas TD3 was used for Pendulum. In summary, clearly, there are variations in the training depending on the choice of point MDP for all three control tasks as pointed out in Section 2

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-17.jpg?height=455&width=1367&top_left_y=548&top_left_x=376)
Figure 12: Training progress of each task for different point MDPs. For Quad, performance is a normalized score that indicates the distance the quadcopter traveled before crashing or reaching the goal with respect to the total distance required to travel (higher the better). In the pendulum, the training progress is measured as the time to swing the pendulum up (lower the better). Finally, for the swimmer, the training progress is measured as the time to reach the goal (lower the better). TRPO was used in training Quad and Swimmer, whereas TD3 was used for the Pendulum.

## C Case Study: Traffic Signal Control

## C. 1 RESCO traffic signal control benchmark

RESCO provides a standardized implementation of state-of-the-art DRL algorithms for traffic signal control that have become popular in recent years. It also provides non-RL baseline methods from the traffic engineering community.

We use six algorithms from RESCO in our case study, namely: (1) IDQN: a deep Q-learning approach, (2) IPPO [3]: same as IDQN with a modified output layer, (3) MPLight [10]: scalable FRAP model [47] approach using the pressure concept, (4) MPLight*: MPLight implementation with the addition of sensing information, (5) Fixed time: a fine tuned non-RL pre-defined controller where phases are enabled for a fixed duration following a fixed cycle, (6) Max pressure [41]: a non-RL controller where phase selection is based on the maximal joint pressure.

## C. 2 Intersection distribution

In this work, we use Salt Lake City intersection data for building the distribution due to its welldocumented and advanced traffic network system. Our data for building the intersection distribution comes from a combination of open data sources. For most of the street network data which includes street geometry and layout, we use OpenStreetMaps (OSM) [31]. As for the traffic signal and demand data, we utilize data from the UDOT Open Data Portal [15] and the Automated Traffic Signal Performance Measures (ATSPM) [33].

The first part of the data used consists of road networks obtained from OSM. We use the OSMnx Python package to manipulate the OSM data. We perform a data pre-processing that involves using mean substitution for NaN values (for example, the mean speed of 25 mph was used as a default) and the removal of motorways and motor links which are beyond the scope of this analysis. Next, we join the OSM data with UDOT Data Portal 2019 traffic demand data [40] by intersecting the two datasets based on the edge locations. This is a manual step done within ArcGIS Pro, which involves buffering the data to account for slight positional differences in the location of edges from the two datasets as well as calculating bearings to correct for any improperly intersected edges. The UDOT

| Feature | Units | Mean | Standard Dev |
| :--- | :--- | :--- | :--- |
| Lane Count | - | 3.8 | 1.37 |
| Speed | mph | 32.6 | 5.40 |
| Length of Lanes | meters | 260.8 | 193 |
| Vehicle inflow | vehicles/hour | 73.5 | 774 |
| Left Turns Count | - | 0.229 | 0.496 |
| Right Turns Count | - | 0.100 | 0.298 |

Table 4: Overview of the features that describe the intersection point MDP distribution

provides traffic demand data in terms of average annual daily traffic, a measure of the traffic volume of an entire year averaged over 365 days. We utilized this dataset to define the vehicle inflow rates (i.e., vehicles per hour) at the intersections. With that, we finally use six features to describe an intersection: number of lanes, maximum allowed speed, lane length, traffic inflow, number of left turning lanes, and number of right turning lanes. In Table 4, we summarize the mean and standard deviation of the selected six features.

Next, we filter this network to take a subset of intersections (and their adjacent streets) that correspond geospatially to signalized intersections in Salt Lake City from the Automated Traffic Signal Performance Measures. Finally, we build the full distribution of intersections based on this dataset. In our analysis, we use 345 intersections.

## D Shortcomings of Point MDP-based Evaluations in Common DRL Tasks

In this section, we provide an in-detail view of the shortcomings of point MDP-based evaluations by taking three popular control tasks as examples: cartpole (discrete actions), pendulum (continuous actions), and half cheetah (continuous actions). For each task, we devise a family of MDPs as described in Table 5 using CARL benchmark suite [5]. Our MDP families consist of 576, 180, and 120 point MDPs for cartpole, pendulum, and half cheetah, respectively.

## D. 1 MDP family configurations

Table 5: Popular DRL control tasks and the context features defining the MDP families
| Task | Task description | Context features |
| :--- | :--- | :--- |
| Cartpole | - Goal: balance a pole attached to an un- actuated joint of a cart by applying forces in the left and right direction on the cart. | - pole length (0.05, 0.5, 3, 5)<br>- mass of the cart (0.1, 1, 6, 10)<br>- mass of the pole (0.01, 0.1, 0.5, 1)<br>- force magnifier (1, 50, 100)<br>- gravity (0.1, 9.8, 19.6)<br> |
| Pendulum | - Goal: apply torque on the free end of the pendulum to swing it into an upright position. | - mass of the pendulum (0.4, 1, 1.5, 2, 3, 4)<br>- length of the pendulum (0.5, 1, 2, 4, 7, 10)<br>- gravity (2, 5, 10, 12, 15)<br> |
| Half-cheetah | - A 2-dimensional robot consisting of 9 links and 8 joints connecting them (including two paws).<br>- Goal: apply a torque on the joints to make the cheetah run forward as fast as possible.<br> | -gravity (-2, -5, -9.8, -12, -15)<br>- torso mass (0.5, 2, 5, 9.457, 12, 15)<br>- friction (0.1, 0.3, 0.6, 1.0)<br> |


In creating the MDP families, we generate point MDPs by generating all combinations of context features as specified in Table 5.

## D. 2 Analysis of performance scores

In Figures 13, 14 and 15, we illustrate performance score variations in cartpole, pendulum and half-cheetah tasks in addition to what we illustrated in Section 5. The reported performance of each task is measured by training and evaluating DRL methods on commonly used single point-MDP given in the benchmark suites (OpenAI gym for cartpole and pendulum and Brax for half cheetah). For measuring overall performance, we use uniform point MDP distribution (each point MDP is equally important).
Figure 13 provided details insights into the performance of DRL methods in the cartpole task. As can be seen, all four DRL methods report a performance of 1.0, indicating optimally solving the cartpole task. However, when evaluated on the family, we see significant discrepancies. First, not all methods are equally well performing as reported. Specifically, methods like ARS and DQN underperform significantly compared to methods like PPO or TRPO. Second, all methods struggle to solve nearly 17\% of point MDPs, while PPO and TRPO have the highest success in optimally solving point MDPs (61\% and 56\%, respectively). This calls for a significant method ranking change. Although reported results would rank all methods as equally well-performing, our analysis indicates that the ranking of methods is PPO, TRPO, DQN, and then ARS.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-19.jpg?height=631&width=1324&top_left_y=1115&top_left_x=391)
Figure 13: Performance vs. the number of point MDPs that demonstrate the performance using four popular DRL algorithms in Cartpole. 576 unique point MDPs were considered for each method. For better visibility, we limit the height of the y-axis to five point MDPs. If there are more than five point MDPs for a given performance score, we indicate the total number on the corresponding vertical plot line.

Similar insights can be seen in Figure 14 for the pendulum task. The performance of TRPO and SAC are clearly overestimated under reported performances. Also, there is a significant variation in performance under all four DRL methods. Although one would tend to pick TRPO as the best-performing method under reported performance, our analysis shows that SAC is, in fact, the highest-performing method. (Section 5 Figure 6b). This again calls for a ranking change.

Figure 15 shows similar results for half cheetah task. However, we see slightly less variation in performances across MDPs. We believe if more contextual features are used for describing point-MDPs, we would see more variations, just as seen in other tasks. In terms of ranking of DRL methods, although in this case, the first and second performing methods (SAC and TRPO) stay the same, third and fourth places are swapped. According to the reported performances, PPO outperforms TD3, but we show that TD3 is in fact better than PPO when overall performance is used for ranking. Additionally, although TRPO's rank stays the same, we see its performance has degraded

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-20.jpg?height=636&width=1326&top_left_y=267&top_left_x=391)
Figure 14: Performance vs. the number of point MDPs that demonstrate the performance using four popular DRL algorithms in the Pendulum. 180 unique point MDPs were considered for each method.

by a significant margin. These phenomena again highlight the shortcomings of point MDP-based evaluations when used in evaluating algorithmic generalization within a task.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-20.jpg?height=622&width=1326&top_left_y=1251&top_left_x=391)
Figure 15: Performance vs. the number of point MDPs that demonstrate the performance using four popular DRL algorithms in Half Cheetah. 120 unique point MDPs were considered for each method.

## E Reliable Evaluations Within a Task

## E. 1 Evaluate DRL methods on a family of MDPs instead of point MDPs

Further details on the approximation algorithms used for performance approximations are presented below.

M1: random sampling with replacements: Under this method, we sample point MDPs from the distribution randomly with replacements. We sample exactly the same number of point MDPs as the maximum budget. One can decide to sample $N / n$ point MDPs where $N$ is the budget, and $n$ is the number of parallel runs used for the evaluation of each point MDP. In this work we set $n=1$.

After sampling and evaluations on each point MDP, the overall performance is defined as $\sum_{i \in X} s_{R, i}$ where $X$ denotes the index set of point MDPs that were sampled.
M2: random sampling without replacements: This method is similar to M1 except that we do not perform replacements. The overall performance is defined as $\sum_{i \in X} q_{\hat{T}, i} s_{R, i}$ where $q_{\hat{T}, i}=\frac{q_{T, i}}{\sum_{i \in X} q_{T, i}}$ and $q_{T, i}$ is the probability of point MDP $i$ according to the distribution. $X$ denotes the index set of point MDPs that were sampled.

M3: clustering point MDPs using k-means: In this method, we cluster the point MDPs with k-means clustering giving each point MDP an equal weight. Next, we assign the sum of probabilities of all point MDPs that belong to the same cluster to its centroid. However, a point MDP that is represented by a centroid may not actually exist in the problem domain. Therefore, we match each centroid to the nearest actual point MDP from the family and conduct evaluations. The overall performance is then defined as $\sum_{i \in X} q_{T, i}^{*} s_{R, i}$ where $q_{T, i}^{*}$ is the total probability assigned to each point MDP selected to represent a cluster centroid. $X$ denotes the index set of point MDPs that were selected based on centroids.

In Figure 16, we show the approximate evaluations of MPLight, MPLight* and Max Pressure methods in traffic signal control in comparison to the ground-truth performance while varying the budget size. Other related plots are given in Figure 7.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-21.jpg?height=889&width=1127&top_left_y=1016&top_left_x=498)
Figure 16: Evaluations over a family of MDPs in traffic signal control with varying budget limits and sampling techniques. Closer to the overall performance the better.

Figure 17. Figure 18 and Figure 19 demonstrate the results of performance approximations in pendulum, cartpole, and half cheetah tasks, respectively. In all three control tasks, we see that the random sampling with replacements method has a high variance overall (M1). In comparison, the random sampling without replacements method (M2) and k-means clustering-based method (M3) produce more accurate performance approximations. Unlike in the traffic signal control case study, where the random sampling without replacements method had high variation and significant inaccuracies in approximated performance, here in the three control tasks, we see it demonstrates better performance approximations. K-means clustering-based method consistently produces good approximated performances. We note that even though the random sampling without replacements method produces on average good approximated performances, k-mean based clustering method has comparatively low variance and therefore is preferred for most of the cases (except for a few cases where it seems to have a slightly high error in approximations). Therefore, in general, we
recommend using the k-means-based clustering method as it consistently gives us better performance approximations.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-22.jpg?height=891&width=1127&top_left_y=398&top_left_x=498)
Figure 17: Evaluations over a family of MDPs in pendulum task with varying budget limits and sampling techniques. Closer to the overall performance the better.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-22.jpg?height=853&width=1127&top_left_y=1502&top_left_x=498)
Figure 18: Evaluations over a family of MDPs in cartpole task with varying budget limits and sampling techniques. Closer to the overall performance the better.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-23.jpg?height=873&width=1131&top_left_y=249&top_left_x=495)
Figure 19: Evaluations over a family of MDPs in half cheetah task with varying budget limits and sampling techniques. Closer to the overall performance the better.

## E. 2 Further experiments on approximation algorithms

In this section, we perform a sensitivity analysis of the proposed approximation algorithms in Section 6.2. Since the overall evaluations are subject to task failures, we investigate the sensitivity of the approximate evaluation methods to the prevalence of "failure" point MDPs. In particular, we look at the approximation accuracy as we change the underlying point MDP distribution for the same set of point MDPs used in the traffic signal control case study. We define a failure as any MDP with an average per-vehicle waiting time greater than the 20s. We conduct three sets of experiments. First, we look at the case where the failure MDPs are given low probabilities (compared to the rest of the point MDPs) in the point MDP distribution. Second, we look at the case where the failure MDPs are given high probabilities. Finally, to consider a fairly different distribution, we consider the case where the prevalence of each point MDP is uniformly random.

As a reminder, our notation for the three performance approximation techniques as introduced in Section 6.2 are (1) M1: random sampling with replacements from the point MDP distribution, (2) M2: random sampling without replacements, and (3) M3: clustering point MDPs using k-means and assigning probability mass of all point MDPs that belong to same cluster to its centroid. Here, $k$ defines the number of point MDPs used for approximate evaluations. Further details of each method can be found in Appendix E.1.

## E.2.1 Case 1: Failure point MDPs get low probabilities.

Figure 20 denotes the performance approximations for each of the three methods with varying budget sizes when the failure point MDPs get low probabilities. It is clear from the figure that the k-means-based clustering approach performs the best in this case, specifically when the budget size is greater than half the size of total point MDPs. Random sampling with replacements has an acceptable mean performance but with a high variance. Finally, random sampling without replacements often overestimates the performance unless the budget size is closer to the total point MDPs count (note: lower the normalize score the better).

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-24.jpg?height=740&width=1360&top_left_y=247&top_left_x=382)
Figure 20: Evaluations over a family of MDPs in traffic signal control with varying budget limits and sampling techniques when the failure point MDPs are assigned low probabilities than other point MDPs. Closer to the overall performance the better.

## E.2.2 Case 2: Failure MDPs get high probabilities.

As the second case, we look at the case where failure MDPs get high probabilities than the rest of the point MDPs in Figure 21. While k-means-based clustering may underestimate the performance if the budget size is small, it still is the best method when the budget size is greater than half the total MDP count. Random sampling with the replacement method seems to work quite well in this case. Specifically, when the budget size is small, it performs better than random sampling without the replacement method, which always seems to underestimate the performance (note: lower the normalize score the better).

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-24.jpg?height=740&width=1357&top_left_y=1591&top_left_x=385)
Figure 21: Evaluations over a family of MDPs in traffic signal control with varying budget limits and sampling techniques when the failure point MDPs are assigned a high probabilities than other point MDPs. Closer to the overall performance the better.

## E.2.3 Case 3: Point MDP prevalence is uniformly random.

In Figure 22, we denote the performance estimates when the prevalence of each point MDP is uniformly random. Here we observe an interesting result. The random sampling without replacements method performs quite well under this setting, yielding low variance. As in the other cases, the k-means-based clustering method performs well when the budget size is greater than half the total point MDP count. The random sampling with replacements method performs as usual but has a high variance.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-25.jpg?height=740&width=1360&top_left_y=575&top_left_x=382)
Figure 22: Evaluations over a family of MDPs in traffic signal control with varying budget limits and sampling techniques when the support of the point MDP distribution is a discrete normal distribution. Closer to the overall performance the better.

Overall, we see that the k-means-based clustering method (M3) performs consistently across three cases when the budget size is at least half the total MDP count. Random sampling with replacements (M1) method in expectation provides a reasonable performance estimate but may have a high variance. Random sampling without replacements method (M2) only performs well when all point MDPs are given a fair chance of getting any probability. It is clear that failure MDPs have an overall impact on which method suits best for a given use case. However, there is not enough information to know which point MDPs are failure MDPs as a prior because it poses a chicken-and-egg problem, as we pointed out in Section 3 Therefore, in general, the k-means clustering-based method (M3) is recommended. However, k-means clustering can be inefficient when the point MDP distribution has a higher number of dimensions (since k-means is not robust to high dimensional data). If that is the case, we recommend using random sampling with replacements (M1). However, domain experts may have insights into which point MDPs are more susceptible to failure (e.g., in traffic signal control, intersections with short approaching lanes and high vehicle inflows can be challenging). If such domain knowledge can be incorporated into the process and thereby can be confident that point MDP distribution does not contain many failure point MDPs, the experiment designers may utilize the random sampling without replacements (M2) method since it performs better under such setting.

## F Impact of Point MDP Distribution on Evaluations

The choice of point MDP distribution can have a significant impact on the overall performance of an algorithm and, subsequently, on the ranking of a set of algorithms evaluated on the same task. Point MDP distribution essentially acts as a calibration distribution for evaluations according to some pre-defined criteria. For example, traffic engineers in New York may use a different point MDP distribution in comparison to what Salt Lake City engineers would use in traffic signal control benchmarking as they have different requirements. To demonstrate the impact of the point MDP distribution on overall evaluations, we perform a family of MDP-based performance evaluations
using multiple point MDP distributions on cartpole and pendulum tasks in CARL benchmark suite [5]. For cartpole, we create a family of MDPs that contain 576 point MDPs, and for the pendulum, we create a family of MDPs with 180 point MDPs. For illustration purposes, we randomly generate five point MDP distributions $D_{1} \ldots D_{5}$ and plot the overall performance of each algorithm under each distribution in Figure 23

From Figure 23, it is clear that under both tasks, depending on the choice of underlying point-MDP distribution, the ranking of methods can significantly change. For example, in cartpole, under $D 1$ distribution, PPO performs the best among the other methods, but under $D 5$ distribution, PPO performs the worst, and TRPO performs way better than PPO. Similar results can be seen in the Pendulum task as well. In conclusion, it is evident that the choice of the point MDP distribution plays a major role in point MDP family-based evaluations and that it should be carefully set to fit the pre-defined requirements.

![](https://cdn.mathpix.com/cropped/31e9e44e-aea8-47b4-8f15-a0406e729067-26.jpg?height=441&width=907&top_left_y=767&top_left_x=606)
Figure 23: Evaluations of cartpole and pendulum over a family of MDPs under different point-MDP distributions. $D_{1} \ldots D_{5}$ denotes the five random distributions and scores on the plots are normalized performance scores.

## G Do Point MDP-based Evaluations Affect Standard DRL Evaluations Across Tasks?

In this work, our primary focus is identifying and pointing out shortcomings of point MDPs-based evaluations when DRL methods are evaluated for algorithmic generalization within a task. However, we hypothesize such shortcomings due to point MDPs are not just isolated to this case but also can happen when DRL methods are evaluated for algorithmic generalization across tasks. The standard practice of evaluating general DRL methods is to consider a suite of tasks (one point MDP from each task) and evaluate the methods on all of them to report the robust performance of the method. In this section, we conduct experiments to provide insights that suggest that, even in this case, the choice of point MDPs can have an overall impact on how one would rank DRL methods based on this evaluation protocol. Therefore, we call for future work to further analyze this phenomenon.

We used pendulum, half cheetah, and mountain car continuous control as a suite of tasks. We use the same point MDP families described in Table 5 for pendulum and half cheetah and generate the MDP family for mountain car by varying max speed, goal position, and power. We use four DRL methods: PPO, TRPO, SAC, and TD3. To mimic the standard evaluation procedure of evaluating DRL methods on one point MDP selected from each task, we generate all combinations of one point MDP from each task. Then we calculate the overall performance score for each DRL method evaluated on each point MDP combination. In Table 6, we report the percentage of the times each DRL algorithm obtained each rank.

In Table 6, we see some interesting results. Despite what would otherwise conclude based on default point MDPs currently used in benchmark suits for the pendulum, half cheetah, and mountain car, we observe that the choice of the point MDP from each task matters a lot. In fact, different choices can lead to completely different ranking orders. We show that depending on which point MDP is used from each task, PPO is ranked first for $19 \%$ times, TRPO for $26 \%$, SAC for $43 \%$, and TD3 for $12 \%$. For comparison, algorithms are ranked SAC, TRPO, PPO, and TD3 when trained on the default point MDPs. These findings provide insightful evidence that considering point MDP families may even

| Method | Rank 1 | Rank 2 | Rank 3 | Rank 4 |
| :--- | :--- | :--- | :--- | :--- |
| PPO | 18.75\% | 29.54\% | 27.74\% | 23.97\% |
| TRPO | 26.23\% | 24.99\% | 30.45\% | 18.33\% |
| SAC | 42.56\% | 29.09\% | 18.50\% | 9.85\% |
| TD3 | 12.46\% | 16.38\% | 23.31\% | 47.85\% |
| Reported | SAC | TRPO | PPO | TD3 |

Table 6: Percentage of the times each DRL algorithm obtained each rank

benefit the evaluation practices for DRL across tasks because doing so may inform better selection of "default" point MDPs. We, therefore, call for future work in this direction to further analyze the phenomena in detail.


[^0]:    ${ }^{1}$ We note that point MDP-based evaluations are not just limited to MDPs but applicable to all variants of MDP like partially observable MDPs. We use point MDP as a general terminology to refer to all such cases.

[^1]:    ${ }^{2}$ Under some point MDPs, not all parallel runs succeed. For point MDPs where some runs succeed, we only plot the runs that succeed. For point MDPs where all runs fail, we plot them as it is. We fix the number of total training steps to 5M for swimmer and 2M for quad and pendulum. Curves are truncated for better visibility.

[^2]:    ${ }^{3}$ Most cloud service providers charge users based on the time they use the services. Therefore, approximating the average number of models that can be trained given a pricing budget can be done with rough estimates of how long it takes to train one model on a single point MDP.

[^3]:    ${ }^{4}$ Reported performances are based on re-evaluations of the methods on Ingolstadt single intersection.

[^4]:    ${ }^{5}$ Results reported in this work should not be illustrated as evidence against using DRL for traffic signal control and should only be used as evidence of shortcomings in point MDP-based evaluations. Further studies are encouraged to study the benefits of DRL for traffic signal control without the point MDP-based assumptions.

