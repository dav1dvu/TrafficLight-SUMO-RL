# Quantifying Distribution Shift in Traffic Signal Control with Histogram-Based GEH Distance 

Federico Taschin* ${ }^{\dagger}$ Ozan Tonguz ${ }^{\dagger \ddagger}$<br>*KTH Royal Institute of Technology<br>${ }^{\dagger}$ Virtual Traffic Lights<br>${ }^{\ddagger}$ Carnegie Mellon University


#### Abstract

Traffic signal control algorithms are vulnerable to distribution shift, where performance degrades under traffic conditions that differ from those seen during design or training. This paper introduces a principled approach to quantify distribution shift by representing traffic scenarios as demand histograms and comparing them with a GEH-based distance function. The method is policy-independent, interpretable, and leverages a widely used traffic engineering statistic. We validate the approach on 20 simulated scenarios using both a NEMA actuated controller and a reinforcement learning controller (FRAP++). Results show that larger scenario distances consistently correspond to increased travel time and reduced throughput, with particularly strong explanatory power for learning-based control. Overall, this method can predict performance degradation under distribution shift better than previously published techniques. These findings highlight the utility of the proposed framework for benchmarking, training regime design, and monitoring in adaptive traffic signal control.


## I. Introduction

Traffic signal control is a cornerstone of urban mobility, with direct implications for congestion, safety, and sustainability. Modern approaches range from rule-based methods such as fixed-time and actuated control to adaptive systems and reinforcement learning (RL). Despite their differences, all these systems share a critical vulnerability: their performance can degrade when faced with traffic conditions that differ substantially from those observed during design, calibration, or training. This phenomenon, known in the machine learning literature as distribution shift, has only recently been recognized as a key challenge in traffic signal control.

In practice, distribution shift manifests itself when a traffic intersection experiences traffic demand patterns not well represented in the data used to configure the controller. Examples include changes in commuter behavior, seasonal variations, or non-recurrent events such as accidents or roadworks. While the effects of such changes are well documented-ranging from increased delay to severe congestion-there is currently no established methodology for quantifying how different two traffic scenarios are. Without such a measure, researchers and practitioners lack a systematic way to anticipate performance degradation, compare the robustness of control algorithms, or design training regimes that cover the relevant spectrum of conditions.

This paper addresses that gap by introducing a simple but effective representation of traffic scenarios and a distance measure to quantify scenario-to-scenario differences. The core idea is to represent each intersection's traffic demand as a set of histograms over volumes on the intersection traffic movements. This representation captures the distribution of flows through the traffic intersection in a form that is both interpretable and comparable across scenarios.

Our main contributions are the following:

- A method to characterize traffic scenarios by constructing histograms of vehicular demand over time for each traffic movement in a single-intersection setting.
- An extension of the GEH measure -widely used in traffic engineering- to histogram-based representations that allows it to be used for quantifying the difference between two traffic scenarios with high precision.
- An empirical validation of the proposed method using both a NEMA-style actuated controller and an RL-based controller, demonstrating that the proposed distance measure positively correlates performance degradation of the traffic control algorithm with distribution shift.
- An empirical comparison of our method with other methods in the literature, demonstrating the superiority of this approach in the single-intersection case for both NEMAstyle and RL controllers.

Our method works better than previously published techniques and immediately enables computing regression coefficients that allow predicting performance degradation when a traffic scenario changes. While previous methods only considered hourly volumes, our method can use fine-grained traffic flow data with minute-level precision, allowing to recognize shortlived events (such as short traffic spikes) that would otherwise be neglected by other methods.

By providing improved methods to measure distribution shift, this work represents an important step toward predictive tools that can inform both the design and the deployment of traffic signal control systems. Beyond immediate applications in benchmarking and algorithm evaluation, the proposed metrics facilitate adaptive training regimes, scenario selection, and long-term monitoring of deployed systems under evolving traffic conditions.

## II. Related Work

Distribution shift is a long-standing challenge in traffic signal control. Studies have already recognized that deviations from assumed traffic conditions can severely degrade the performance of fixed-time signal plans [1], [2]. This phenomenon,
commonly referred to as ageing, arises when traffic patterns change over time and render preconfigured timings suboptimal [3], [4]. Short-term disturbances such as incidents or surges in demand further complicate operations. Actuated controllers provide limited adaptability by responding to detector inputs, but their performance deteriorates when actual conditions diverge from the calibration data [5]. Adaptive systems such as SCOOT [6] and SCATS [7] mitigate ageing by continuous retuning, yet they remain insufficiently responsive to nonrecurrent events [8] and can underperform in oversaturated conditions [9].

Measuring differences between traffic scenarios has therefore been of interest in transportation engineering. The GEH statistic [10] is widely used in model validation thanks to its scale-insensitive properties and accepted thresholds. Alternative measures include absolute flow differences across movements [11] and robustness testing of signal timings in microscopic simulation [3]. Other approaches generate perturbed scenarios indirectly, for example by modifying origin-destination matrices [12], synthetically altering volumes [13], or sampling from empirical data [14]. While these studies provide insight into controller robustness, they do not provide a formal and interpretable scenario-to-scenario distance.

In reinforcement learning for traffic signal control, generalization across traffic conditions has recently gained attention and traction. Metalight [15] extends the FRAP architecture with meta-training to adapt more quickly to unseen scenarios, but does not provide a numerical measure of scenario difference. Generalight [16] leverages generative modeling using the Wasserstein GAN framework [17] to synthesize diverse scenarios, indirectly introducing a similarity notion via the Wasserstein distance. However, because it operates at the level of entire traffic routes, two scenarios that are functionally similar at the intersection (e.g., producing the same turning flows) may nonetheless be assigned large distances, leading to counterintuitive results.

To the best of our knowledge, the only explicit attempt to quantify distribution shift in traffic scenarios are [18] and [19] which use Kullback-Leibler divergence [20] and Kolmogorov-Smirnov distance to measure the difference in traffic flows. However, these methods consider only the hourly vehicle volumes, neglecting the demand variations that can occur within the observed time period.

In summary, while distribution shift is widely acknowledged in both traffic engineering and RL-based traffic signal control, there is no robust, established, and interpretable metric for reliably quantifying the difference between traffic scenarios. This paper addresses this gap by introducing a histogram-based representation of demand combined with a GEH distance function, providing a practical and domain-relevant measure of distribution shift.

## III. Methodology

## A. Traffic Scenario

We begin by providing a definition of a traffic scenario and how it can be represented in a way that allows numerical comparison with other traffic scenarios.

![](https://cdn.mathpix.com/cropped/769063fc-d2be-4b2f-9fcf-de9eacdc5add-2.jpg?height=612&width=464&top_left_y=258&top_left_x=1495)
Fig. 1: Representation of an approach of a traffic intersection. The approach has three allowed traffic movements, that vehicles choose depending on their intended turn direction. To each movement, we assign an histogram that represents the vehicle demand over time.

A traffic scenario is characterized by the road network topology together with the traffic demand traversing it. In this work, we constrain ourselves to a fixed topology of a single intersection, therefore, we will not consider the topology in the remainder of this paper.

Let $M$ denote the set of allowed traffic movements of the traffic intersection (see Figure 1 for an example). For a given scenario $S$, the traffic demand can be summarized by the empirical distribution of vehicles observed over $M$. Intuitively, two scenarios may share the same total vehicle volume but differ significantly in how those vehicles are distributed across traffic movements (for example, predominantly straight versus predominantly turning movements). It is precisely these differences in distribution that often drive the effectiveness-or failure-of a traffic signal control strategy.

To capture this formally, we represent a scenario $S$ as a collection of histograms $\left\{h_{m}\right\}_{m \in M}$, where each histogram $h_{m}$ counts the number of vehicles assigned to traffic movement $m$ over the time period into consideration.

Figure 1 shows three traffic movements of an intersection approach. To each movement, we assign an histogram that represents the vehicle demand over time for that movement.

Given two scenarios $S_{1}$ and $S_{2}$, the problem of measuring distribution shift reduces to computing a distance function $d\left(S_{1}, S_{2}\right)$ between their corresponding sets of histograms.

## B. Histogram Construction

Let the simulation horizon be $[0, T]$, we partition it into $K$ non-overlapping intervals of equal duration $\Delta=\frac{T}{K}$. For each traffic movement $m$ we define a histogram

$$
h_{m}=\left(h_{m}(1), h_{m}(2), \ldots, h_{m}(K)\right)
$$

where $h_{m}(k)$ is the number of vehicles that reach the intersection for traffic movement $m$ in the time-interval $k$.

1) Scenario representation: A scenario $S$ is represented by the set of histograms representations, one for each traffic movement.

$$
\mathcal{H}(S)=\left\{h_{m}: m \in M\right\},
$$

Comparing two scenarios $S_{1}, S_{2}$ thus reduces to comparing their corresponding histogram sets.

## C. GEH Distance Function

We define a function for computing the distance between two histograms $h_{m}^{A}$ and $h_{m}^{B}$ associated with the same traffic movement $m$ and scenarios $A$ and $B$. The function is based on the GEH statistic, which is widely used in traffic engineering to compare vehicular flows.

Given two vehicle flows $A$ and $B$, expressed in vehicles per hour, the GEH statistic is computed as

$$
\operatorname{GEH}(A, B)=\sqrt{\frac{2(A-B)^{2}}{A+B}}
$$

The GEH statistic is often used thanks to its property of being scale-insensitive for the typical range of traffic flows, as it provides a consistent acceptance threshold across both highand low-volume links, unlike percentage error measures that over-penalize small flows. In practice, an acceptance threshold GEH < 5 is used [21].

Our histogram distance measure $d$ between two histograms $h_{m}^{A}$ and $h_{m}^{B}$ (for the same traffic movement $m$ and scenarios $A$ and $B$ ) is therefore defined as:

$$
d\left(h_{m}^{A}, h_{m}^{B}\right)=\sum_{k=1}^{K} \mathbb{1}\left(\sqrt{\frac{\left(h_{m}^{A}(k)-h_{m}^{B}(k)\right)^{2}}{h_{m}^{A}(k)+h_{m}^{B}(k)}}>5\right) .
$$

where $\mathbb{1}(\cdot)$ is the indicator function.
More informally, our functions compares the histograms bucket-by-bucket, computes the GEH distance between the two values for the same bucket, and counts how many have a GEH distance higher than 5 (the standard acceptance threshold in traffic engineering).

## IV. Experimental Setup

We evaluate the proposed distance measures in a controlled simulation study using the simulation tool, Simulation of Urban MObility (SUMO). SUMO is a microscopic traffic simulator that allows to simulate traffic flows and signal control policies with high precision (sub-second simulation steps) and to record key metrics such as throughput and travel time.

The objective of our experimental setup is to determine whether our histogram-based scenario distances correlates with changes in controller performance. In other words, we want to observe whether the change in performance that a controller trained/calibrated for a particular scenario $S$ experiences when evaluated in a scenario $S^{\prime} \neq S$ is correlated to the measured distance between $S$ and $S^{\prime}$, according to our method.

Experiments are conducted in SUMO on a single fourleg intersection with realistic lane configurations and turning movements. Figure 2 shows the simulated intersection along with its traffic movements. Vehicles follow fixed routes determined by scenario demand distributions.

![](https://cdn.mathpix.com/cropped/769063fc-d2be-4b2f-9fcf-de9eacdc5add-3.jpg?height=823&width=881&top_left_y=189&top_left_x=1079)
Fig. 2: The simulated intersection with its traffic movements, as viewed in the netedit tool of the SUMO software. Note that while SUMO represents each lane-to-lane collection as a separate movement, we group together all movements by their incoming and outgoing aproach. This means that in, this case, each approach has the three traffic movements shown in Figure 1

## A. Scenario Generation

We generate a set of 20 distinct traffic scenarios by varying the distribution of vehicles across traffic movements while keeping the overall demand level at 4000 vehicles. To generate a traffic scenario, we generate a set of 4000 random departure times in the range [0, 3600] (seconds). Then, we randomly assign a traffic movement to each. We therefore generate a route file, required by SUMO, containing a specification of the vehicles that will be simulated, each with its departure time and traffic movement. This results in scenarios that range from balanced to highly skewed demand conditions.

## B. Controllers

Two controllers are used to evaluate performance across the generated scenarios:

- NEMA-style actuated controller, configured in free mode to reflect standard practice in an isolated intersection (no coordination with other intersections is active).
- Reinforcement Learning controller, using the FRAP++ [22] algorithm.

This combination allows us to investigate both rule-based and learning-based control strategies.

## C. Performance Metrics

We measure controller performance using two metrics:

- Average travel time of vehicles from when they are generated by the simulator to when they manage to cross the stopbar at the intersection.
- Throughput, defined as the number of vehicles crossing the stopbar during the simulation horizon.

## D. Evaluation Procedure

For each scenario $S$ in the set of 20 scenarios, we train or calibrate a controller (NEMA or FRAP) specifically on $S$. We then evaluate the resulting controller in all 20 scenarios, including $S$ itself. Repeating this procedure for every scenario produces $20 \times 20=400$ evaluations per controller type.

During each evaluation, we record the performance metrics defined in the previous subsection (average travel time and throughput). Finally, we analyze the correlation between scenario-to-scenario distances and the corresponding degradation in controller performance across scenarios.

## V. Results

We evaluate the predictive power of the proposed distance function by analyzing its relationship with performance degradation across scenarios. Figures 3 and 4 show the scatter plots of average travel time against scenario distance for FRAP++ and NEMA controllers, respectively, and the corresponding linear regression fitted to the data-points with its 95\% confidence interval. In both cases, larger distances correspond to higher travel times, indicating that the metric captures meaningful shifts in scenario difficulty.

To assess robustness across all training scenarios, Figure 5 reports the $R^{2}$ and $p$-values of linear regressions fitted for each controller. Here, the $R^{2}$ coefficient measures how much of the variation in travel time can be explained by the distance metric: higher values indicate a stronger linear relationship. The $p$ value tests whether this relationship is statistically significant, with $p<0.05$ indicating that the correlation is unlikely to be due to random chance. The majority of regressions are statistically significant $(p<0.05)$, with FRAP++ generally achieving stronger correlations than NEMA. This suggests that the GEH distance with threshold is a reliable predictor of performance degradation, particularly for learning-based controllers. For comparison, Figure6 shows the same statistics for the approach of [18], which is based on KL distance computed on hourly vehicle volumes -while our histogram-based approach looks at multiple time intervals of 5 minutes each. It is clear how, while in our approach most data points stay on the left of the 0.05 p -value line and have an high $R^{2}$ coefficient, in the KL-based approach most data points lie on the right side of the 0.05 pvalue line and $R^{2}$ coefficients are much lower. This indicates that our proposed approach is substantially more effective in predicting performance degradation under distribution shift.

Figure 7 aggregates results across all 20 scenarios, plotting both average travel time and throughput against the GEH distance. We observe a clear positive trend between distance and travel time as well as a negative trend with throughput. These results confirm that the proposed metric not only captures the distribution shift but also predicts its impact on key performance indicators.

## VI. Discussion

The results demonstrate that our approach can be successfully used to measure the distribution shift in traffic scenarios. In particular, we observe that higher scenario distances, as measured by our GEH-based distance, consistently correspond to higher levels of performance degradation, both in terms of increased travel time and reduced throughput. This confirms that the metric captures the kinds of demand change that most affect the effectiveness of traffic signal controllers.

An important property of the GEH-based distance is its interpretability. Because GEH is already widely used in transportation engineering, practitioners can relate distance values to familiar thresholds. The use of a cutoff value ( $G E H<5$ ) further simplifies interpretation: the metric effectively counts how many time histogram intervals differ "substantially" between two scenarios. This representation provides a bridge between domain knowledge in traffic engineering and the needs of algorithmic evaluation.

The results also suggest differences between controllers. FRAP++, the learning-based controller, shows stronger correlations between distance and performance degradation compared to NEMA. This may be explained by the fact that rulebased controllers are tuned to broad traffic patterns, making them somewhat robust to distribution shifts, whereas datadriven controllers are optimized for a specific training distribution and degrade more sharply when conditions change.

Despite its advantages, the GEH distance with threshold has limitations. By reducing the differences to a count of "mismatched" bins, the measure discards information about the magnitude of deviations once the threshold is exceeded. Moreover, despite a visible correlation trend, results do not show perfect correlations, with some scenarios exhibiting a lower degree of alignment between distance values and observed performance degradation. This suggests that while the proposed metric captures the main effect of distribution shift, additional factors remain unaccounted for.

Our approach is straightforward to implement if one has access to traffic counts for each traffic movement at signalized intersections, which are often collected by sensors such as cameras, radars, or induction loops. Therefore, our method can be immediately implemented in traffic management systems that have such sensors, and could be used to detect when traffic flows are deviating from the norm, indicating that the data used to train or fine-tuned the control system might have become outdated.

In general, the findings of our study show that our method can serve as a practical tool for quantifying distribution shift in traffic control research. Furthermore, the approach can support systematic scenario design and benchmarking of algorithms under controlled shifts, ensuring that new controllers are tested under diverse and representative conditions. In operational settings, such metrics could guide the selection of training scenarios, enable adaptive retraining of reinforcement learning controllers, and provide monitoring tools to detect when deployed systems encounter traffic demand that deviates from historical patterns. More broadly, the method contributes to building robust and explainable evaluation pipelines, helping

![](https://cdn.mathpix.com/cropped/769063fc-d2be-4b2f-9fcf-de9eacdc5add-5.jpg?height=814&width=1680&top_left_y=247&top_left_x=269)
Fig. 3: Travel time as a function of GEH distance for the 20 FRAP++ models

![](https://cdn.mathpix.com/cropped/769063fc-d2be-4b2f-9fcf-de9eacdc5add-5.jpg?height=814&width=1680&top_left_y=1250&top_left_x=269)
Fig. 4: Travel time as a function of GEH distance for the 20 NEMA models

bridge the gap between research prototypes and field-ready traffic management solutions.

## VII. Conclusions

This paper introduces a framework for quantifying the distribution shift in traffic signal control based on histograms at the traffic movement level and a GEH-based distance function with thresholding. The approach provides a policy- independent representation of traffic demand and a domainspecific measure of dissimilarity between scenarios. Experimental results on a set of 20 simulated scenarios show that larger distances consistently correspond to degraded controller performance, capturing increases in travel time and decreases in throughput. The method proves particularly effective in explaining the sensitivity of learning-based controllers such as FRAP++, while also providing meaningful insights for rulebased controllers like NEMA.

![](https://cdn.mathpix.com/cropped/769063fc-d2be-4b2f-9fcf-de9eacdc5add-6.jpg?height=653&width=1708&top_left_y=260&top_left_x=174)
Fig. 5: $R^{2}$ against P value for regressions of Figure 3 and Figure 4 for GEH distance

![](https://cdn.mathpix.com/cropped/769063fc-d2be-4b2f-9fcf-de9eacdc5add-6.jpg?height=660&width=1723&top_left_y=1076&top_left_x=161)
Fig. 6: $R^{2}$ against P value for regressions for the approach of [18] based on KL Distance

Beyond its empirical performance, the proposed approach offers interpretability and practical relevance. Histograms align with how traffic engineers reason about movements through an intersection, while the GEH statistic is already established in transportation engineering as a standard validation tool. Their combination produces a metric that is intuitive, reproducible, and easily communicated to both researchers and practitioners.

The broader implications are significant. By enabling more robust evaluation of traffic control algorithms under diverse conditions, this work supports the development of controllers that are more reliable, sustainable, and fair. Improved robustness can translate into reduced congestion, fuel use, and emissions, benefiting both urban mobility and environmental sustainability. In addition, transparent and reproducible evaluation metrics contribute to more trustworthy research practices, helping to prevent bias in the way algorithms are benchmarked and compared.

While the results are promising, several possible directions remain for future work. These include extending the approach to multi-intersection networks, refining the thresholding mechanism to capture both the extent and the magnitude of deviations, and validating the method with real-world traffic data. Such developments would further strengthen the role of distribution-shift metrics in bridging the gap between algorithmic innovation and field-ready traffic management systems.

![](https://cdn.mathpix.com/cropped/769063fc-d2be-4b2f-9fcf-de9eacdc5add-7.jpg?height=683&width=1699&top_left_y=230&top_left_x=172)
Fig. 7: Averaged travel time and throughput versus GEH distance

## References

[1] D. S. Berry, Field Measurement of Delay at Signalized Intersections. Berkeley, CA, USA: Institute of Transportation and Traffic Engineering, Univ. of California, 1956.
[2] M. Papageorgiou, C. Diakaki, V. Dinopoulou, A. Kotsialos, and Y. Wang, "Review of road traffic control strategies," Proc. IEEE, vol. 91, no. 12, pp. 2043-2067, 2003. doi: 10.1109/JPROC.2003.819610.
[3] A. Stevanovic and P. T. Martin, "Assessing the Ageing of Pretimed Traffic Signal Control Using Synchro and SimTraffic," in Proc. 2006 TRB Annual Meeting, 2006.
[4] S. S. S. M. Qadri, M. A. Gökçe, and E. Öner, "State-of-art review of traffic signal control methods: challenges and opportunities," Eur. Transp. Res. Rev., vol. 12, no. 55, 2020. doi: 10.1186/s12544-020-00439-1.
[5] S. G. Shelby, Design and Evaluation of Real-Time Adaptive Traffic Signal Control Algorithms. Ph.D. dissertation, Univ. of Arizona, 2001.
[6] R. D. Bretherton, "Scoot Urban Traffic Control System-Philosophy and Evaluation," IFAC Proc. Vol., vol. 23, no. 2, pp. 237-239, 1990. doi: 10.1016/S1474-6670(17)52676-2.
[7] A. G. Sim and K. W. Dobinson, "Sydney Coordinated Adaptive Traffic (SCAT) System Philosophy and Benefits," IEEE Trans. Veh. Technol., vol. VT-2, no. 2, pp. 130-137, May 1980.
[8] W. C. Taylor and A. S. Abdel-Rahim, Incident Management Under SCAT Adaptive Control System. Dept. Civil and Environmental Engineering, Michigan State Univ., East Lansing, MI, USA, Tech. Rep. EECS-ITS LAB-FT98-084, Apr. 1998.
[9] A. Stevanovic, N. Dobrota, and N. Mitrovic, Benefits of Adaptive Traffic Control Deployments - A Review of Evaluation Studies. Transportation Research Board, Washington, DC, USA, NCHRP 20-07 Task 414, 2019.
[10] O. Feldman, "The GEH Measure and Quality of the Highway Assignment Models," in Proc. European Transport Conf., 2012, pp. 1-18.
[11] M. C. Bell and R. D. Bretherton, "Ageing of Fixed-Time Traffic Signal Plans," in Proc. 2nd Int. Conf. Road Traffic Control, London, U.K., 1986, pp. 77-80.
[12] U. Dutta, D. McAvoy, J. Lynch, and L. Vandeputte, "Evaluation of the SCATS Control System," in Proc. TRB Annual Meeting, 2008.
[13] B. Park, N. Rouphail, and J. Sacks, "Assessment of Stochastic Signal Optimization Method Using Microsimulation," Transp. Res. Rec., vol. 1748, pp. 40-45, 2001. doi: 10.3141/1748-05.
[14] M. Ostojic, A. Z. Stevanovic, D. Jolovic, and H. S. Mahmassani, "Assessment of the Robustness of Signal Timing Plans in an Arterial Corridor Through Seasonal Variation of Traffic Flows," Transp. Res. Rec., vol. 2619, pp. 85-94, 2017.
[15] X. Zang, H. Yao, G. Zheng, N. Xu, K. Xu, and Z. Li, "MetaLight: Value-based Meta-reinforcement Learning for Traffic Signal Control," in Proc. AAAI Conf. Artif. Intell., 2020.
[16] H. Zhang, C. Liu, W. Zhang, G. Zheng, and Y. Yu, "GeneraLight: Improving Environment Generalization of Traffic Signal Control via Meta Reinforcement Learning," in Proc. 29th ACM Int. Conf. Information \& Knowledge Management (CIKM '20), 2020, pp. 1783-1792. doi: 10.1145/3340531.3411859.
[17] M. Arjovsky, S. Chintala, and L. Bottou, "Wasserstein GAN," arXiv:1701.07875, 2017.
[18] O. K. Tonguz and F. Taschin, "On the Measurement of Distribution Shift in Machine Learning Systems," IEEE Intell. Syst., vol. 40, no. 2, pp. 45-54, Mar. 2025. doi: 10.1109/MIS.2024.3524798.
[19] O. K. Tonguz and F. Taschin, "Using Kolmogorov-Smirnov Distance for Measuring Distribution Shift in Machine Learning," arXiv:2510.15996, 2025.
[20] J. M. Joyce, "Kullback-Leibler Divergence," in International Encyclopedia of Statistical Science, M. Lovric, Ed. Berlin, Heidelberg: Springer, 2011, pp. 720-722. doi: 10.1007/978-3-642-04898-2_327.
[21] Federal Highway Administration (FHWA), Traffic Analysis Toolbox Volume III: Guidelines for Applying Traffic Microsimulation Modeling Software, Section 5.6 - Calibration Criteria. 2004. [Online]. Available: https://ops.fhwa.dot.gov/trafficanalysistools/tat_vol3/sect5.htm\#5.6.
[22] G. Zheng, Y. Xiong, X. Zang, J. Feng, H. Wei, H. Zhang, Y. Li, K. Xu, and Z. Li, "Learning Phase Competition for Traffic Signal Control," in Proc. 28th ACM Int. Conf. Information and Knowledge Management (CIKM '19), Beijing, China, 2019, pp. 1963-1972. doi: 10.1145/3357384.3357900.

