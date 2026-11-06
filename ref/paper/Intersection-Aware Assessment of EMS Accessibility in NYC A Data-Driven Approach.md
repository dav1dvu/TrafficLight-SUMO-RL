# Intersection-Aware Assessment of EMS Accessibility in NYC: A Data-Driven Approach 

Haoran Su ${ }^{1}$ and Joseph Y.J. Chow ${ }^{1}$<br>${ }^{1}$ C2SMARTER Center, Department of Civil and Urban Engineering, New York University Tandon School of Engineering

December 6, 2024


#### Abstract

Emergency response times are critical in densely populated urban environments like New York City (NYC), where traffic congestion significantly impedes emergency vehicle (EMV) mobility. This study introduces an intersection-aware emergency medical service (EMS) accessibility model to evaluate and improve EMV travel times across NYC. Integrating intersection density metrics, road network characteristics, and demographic data, the model identifies vulnerable regions with inadequate EMS coverage. The analysis reveals that densely interconnected areas, such as parts of Staten Island, Queens, and Manhattan, experience significant accessibility deficits due to intersection delays and sparse medical infrastructure. To address these challenges, this study explores the adoption of EMVLight, a multi-agent reinforcement learning framework, which demonstrates the potential to reduce intersection delays by 50\%, increasing EMS accessibility to 95\% of NYC residents within the critical benchmark of 4 minutes. Results indicate that advanced traffic signal control (TSC) systems can alleviate congestioninduced delays while improving equity in emergency response. The findings provide actionable insights for urban planning and policy interventions to enhance EMS accessibility and ensure timely care for underserved populations.


Keywords: Emergency Service Accessibility, Traffic Signal Control

## 1 Introduction

Emergency response times in urban areas, particularly in densely populated metropolitan regions such as New York City (NYC), are profoundly influenced by traffic congestion. Research has established that reducing the travel time of emergency vehicles (EMVs)-a critical component of overall emergency response time (ERT)-can significantly improve outcomes for urgent incidents, including emergency medical services (EMS) [1, 2], fires [3, 4], and police activities [5]. However, as New York City continues to undergo rapid urbanization, the growing congestion on its roadways has exacerbated this challenge. Recent reports indicate that the city's emergency response time for life-threatening situations has increased by 29\% over the past decade, reflecting a concerning trend of slower responses in high-priority cases [6]. According to the Mayor's Management Report, response times in New York City have risen by 82 seconds-16.1\% higher than the 8 minute and 28 second average in fiscal year 2019-surpassing even the elevated times seen during the onset of the COVID-19 pandemic in fiscal 2020, despite a 52\% increase in civilian fire deaths in fiscal 2023 [7].

Various approaches have been introduced to mitigate delays in EMV travel time, such as traffic signal preemption and route optimization. However, these methods are typically implemented in isolation and fail to address the dynamic and evolving nature of urban traffic congestion. For instance, signal preemption strategies prioritize EMVs by altering traffic signals, but often at the cost of significant disruption to non-EMV traffic. These inefficiencies propagate through the network, creating broader delays and unintended consequences for overall traffic management. Moreover, these traditional methods are static and lack the adaptability needed to respond to real-time fluctuations in traffic conditions and congestion patterns. As a result, their long-term effectiveness is limited, particularly in a complex urban environment like New York City, where traffic patterns are unpredictable and can change rapidly. Addressing these challenges necessitates more integrated and adaptive systems that holistically coordinate traffic management, minimizing disruption to non-EMV traffic while ensuring swift emergency response.

A recent study on emergency response accessibility in NYC identified significant disparities in service coverage, particularly in underserved areas such as Staten Island and parts of Queens [8]. These regions, referred to as "emergency service deserts," experience prolonged response times due to inadequate proximity to fire stations and EMS. The study further highlights a correlation between population density and emergency service accessibility, with less dense areas facing longer delays. While these findings emphasize the need for innovative traffic management solutions to enhance emergency response across all boroughs, the proposed accessibility model in [8] has been shown to underestimate EMV travel times within the city. An improved EMS accessibility model is therefore essential to accurately identify and address vulnerable areas in NYC.

Building upon these findings, this study aims to develop an EMS accessibility model that incorporates the potential adoption of large-scale traffic signal control (TSC) systems to facilitate EMV passage in congested networks. Using this EMS accessibility model, we can simulate travel times from the nearest medical facility to any location in the city, enabling the identification of vulnerable regions in terms of EMS coverage. Additionally, this model allows for the evaluation of how a TSC scheme, such as EMVLight [9], could support these vulnerable areas. By integrating advanced modeling capabilities with insights from the accessibility study, this study is able to demonstrate the potential to significantly enhance emergency response times in NYC's most vulnerable and congested regions.

This study makes the following contributions:

1. It integrates the New York City road network, intersection data, and population distribution into a unified analytical framework.
2. It proposes an EMS accessibility model that accounts for the impact of intersection density along emergency routes.
3. It identifies vulnerable regions using the proposed model, investigates the EMS accessibility and illustrates the potential improvements in accessibility achievable through the incorporation of EMVLight.

The structure of this study is as follows. Section 2 reviews existing literature on traffic signal controls for EMVs, Intersection delay and EMS accessibility. The datasets employed in this study are introduced in Section 3, which also presents the proposed intersection-aware EMS accessibility model. Section 4 details the travel time analysis and the vulnerable regions based on the proposed method. Demographic evaluations are conducted on the result in Section 5 and an adoption of EMVLight is carried out in Subsec. 5.3, highlighting the areas of New York City that stand to benefit the most. Finally, conclusions are summarized in Section 6.

## 2 Related Works

This section reviews key literature supporting our study. Subsection 2.3 examines advancements in traffic signal control (TSC) for EMVs, Subsection 2.2 focuses on intersection delays as a critical factor in EMV travel times and Subsection 2.1 explores EMS accessibility and its disparities. Together, these insights provide the foundation for our proposed methodology.

### 2.1 EMS accessibility

The accessibility of EMS is a critical component of public health and safety, particularly in urban areas where rapid response times are essential for saving lives. Studies have developed a variety of methodologies to evaluate and improve EMS accessibility. Novak and Sullivan [10] proposed a link-focused approach for assessing access to emergency services, emphasizing the importance of connectivity within urban road networks. Similarly, Xia et al. [11] utilized big GPS data to measure spatiotemporal accessibility, highlighting the dynamic nature of EMS access influenced by traffic and temporal factors.

Geographic Information Systems (GIS) have played a pivotal role in analyzing and addressing spatial disparities in EMS accessibility. Tansley et al. [12] employed GIS to assess spatial access to EMS in low- and middle-income countries, revealing significant geographic inequities. Hashtarkhani et al. [13] introduced an age-integrated GIS-based methodology to evaluate EMS accessibility, demonstrating the potential to tailor EMS services to different demographic groups. In Dhaka, Bangladesh, Ahmed et al. [14] examined the impact of traffic variability on EMS access, highlighting the challenges posed by urban congestion in providing equitable emergency healthcare.

Several studies have addressed the influence of environmental and infrastructural factors on EMS accessibility. Green et al. [15] explored city-scale accessibility during flood events, underscoring the importance of resilient infrastructure to maintain EMS operations during natural disasters. Similarly, Yin et al. [16] evaluated the cascading impacts of sea-level rise and coastal flooding on EMS access in Lower Manhattan, New York City, revealing vulnerabilities in emergency response under climate-induced hazards. Albano et al. [17] developed a GIS-based model to estimate the operability of emergency response structures during floods, providing critical insights for urban planning in disaster-prone areas.

Addressing urban-rural disparities has also been a key focus in EMS accessibility research. Luo et al. [18] examined strategies for locating EMS facilities to reduce urban-rural inequalities, while Carr et al. [19] highlighted access challenges in rural areas within the United States. Holguin et al. [20] proposed urban planning methodologies aimed at generating equity in EMS access, emphasizing the need for targeted interventions in underserved regions. The spatiotemporal aspect of EMS accessibility has been further explored in studies like those by Hu et al. [21], who analyzed the impact of traffic on spatial accessibility variations in inner-city Shanghai. Shi et al. [22] conducted a spatial accessibility assessment of urban tourist attractions in Shanghai, demonstrating the need for comprehensive urban planning to address emergency response challenges in highdensity areas.

Chung et al. [8] present a geospatial analysis of emergency service accessibility in New York City, identifying significant disparities in coverage, particularly in Staten Island and parts of Queens. The study introduces an accessibility index that combines spatial proximity, road network connectivity, and response time data to highlight regions with low emergency service availability. Additionally, the authors examine the impact of traffic congestion on EMS response times, emphasizing challenges in densely populated areas.

In summary, EMS accessibility is influenced by a combination of spatial, temporal, and demographic factors. The integration of advanced GIS techniques, real-time traffic data, and tailored urban planning approaches is critical for addressing disparities and ensuring equitable access to emergency services across diverse geographic and socio-economic contexts.

### 2.2 Intersections delay

The influence of intersection density and topology on travel time has been a subject of extensive research. Higher intersection densities often lead to increased delays due to frequent stops and interruptions in traffic flow. Ewing and Cervero's meta-analysis [23] established that although higher intersection densities are associated with reduced vehicle miles traveled (VMT), they often result in longer travel times due to frequent interruptions. Al-Dabbagh et al. [24] further emphasize the role of intersection topology, demonstrating how intersection design impacts traffic congestion in urban cities. The Highway Capacity Manual (HCM) [25] offers methodologies for assessing urban street performance, highlighting the influence of signalized intersections on travel time.

Specific studies have also examined how intersections affect travel times across different transportation modes. Feng et al. [26] quantified the joint impact of stop locations, signalized intersections, and traffic conditions on bus travel times, highlighting the compounded delays experienced by public transport. Strauss and Miranda-Moreno [27] explored cyclist travel patterns, demonstrating how delays at intersections significantly influence travel times in the Montreal network. Furthermore, Park et al. [28] utilized Bluetooth-based data to measure intersection performance, illustrating how advanced data collection methods can provide detailed insights into intersectionrelated delays. Ivanov et al. [29] also highlight the importance of intersection geometry and control mechanisms in mitigating delays in high-density areas. These findings collectively underscore the critical role of intersection design and performance in influencing travel time and highlight the need for targeted urban planning interventions.

When it comes to EMV travel time, reducing delays at intersections is particularly critical, as every second lost can directly impact emergency outcomes. Therefore, the ability to dynamically manage and optimize intersection performance is essential for ensuring timely emergency response, forming the focus of this study.

### 2.3 TSC for EMVs

The optimization of TSC for EMS is paramount in reducing response times and enhancing public safety. Traditional TSC methods, such as signal preemption, temporarily adjust traffic signals to grant EMVs priority passage through intersections [30]. While effective in facilitating EMV
movement, these approaches often disrupt the flow of non-EMV traffic, leading to broader network inefficiencies [31]. Advancements in intelligent transportation systems (ITS) have introduced more adaptive and dynamic TSC strategies. Bhate et al. [32] proposed an IoT-based intelligent traffic signal system that leverages real-time data to prioritize EMVs, demonstrating significant reductions in response times. Similarly, Noori et al. [33] developed a connected vehicle-based TSC strategy, utilizing vehicle-to-infrastructure communication to enhance EMV preemption efficiency. Predictive control models have also been explored to anticipate EMV arrivals and adjust signal timings accordingly. Qin and Khan [34] investigated control strategies for traffic signal timing transitions during EMV preemption, highlighting methods to minimize disruptions to regular traffic flow. Additionally, Shanmughasundaram et al. [35] introduced a Li-Fi-based automatic traffic signal control system, offering a novel approach to EMV prioritization through high-speed data transmission.

The integration of multi-agent reinforcement learning (MARL) frameworks has further advanced TSC for EMVs. Su et al. [9] presented EMVLight, a decentralized MARL framework that optimizes both EMV routing and traffic signal coordination, effectively reducing response times while maintaining overall traffic efficiency. This approach underscores the potential of machine learning techniques in addressing the complexities of urban traffic management.

Comprehensive reviews by Bin Wan Hussin et al. [36] and Yu et al. [37] provide extensive analyses of existing TSC techniques for EMVs, encompassing traditional methods and emerging technologies. These reviews offer valuable insights into the evolution of TSC strategies and underscore the necessity for continued innovation in this domain.

## 3 Methodology

In this section, we introduce the datasets used for this study in Subsec. 3.1 and the EMS accessibility model in Subsec. 3.2.

### 3.1 Datasets

In this subsection, we introduce the datasets used for the proposed methodology.

### 3.1.1 Emergency medical services sites

The locations of emergency service sites are sourced from the Homeland Infrastructure Foundation-Level Data (HIFLD) Open Data repository. Given that this study concentrates on optimizing the transit of ambulances and other Emergency Medical Services (EMS) vehicles, we specifically extract the precise locations of hospitals [38] and EMS stations [39] to ensure targeted analysis and effective modeling of emergency response routes. Note that the EMS stations dataset also includes certain fire stations, as these facilities provide EMS services as well. The numbers of sites by each borough is provided in Tab. I and their locations are represented in Fig. 1.

| Borough | EMS Stations | Hospitals | Total |
| :--- | :--- | :--- | :--- |
| Bronx | 19 | 12 | 31 |
| Brooklyn | 76 | 15 | 91 |
| Manhattan | 28 | 23 | 51 |
| Queens | 15 | 10 | 25 |
| Staten Island | 23 | 6 | 29 |
| Total NYC | 161 | 66 | 227 |

Table I: Number of EMS Stations and Hospitals by boroughs in NYC

### 3.1.2 Road network

OpenStreetMap (OSM) is employed to visualize the streets and intersections of New York City. The road network is represented as a symmetric multigraph, capturing the intricate connections and pathways characteristic of the urban transportation infrastructure. To ensure precision and clarity in the representation, the NYC Street Centerline (CSCL) dataset [40] is utilized. An overview of the network is illustrated in Fig. 2. This representation serves as the foundation for analyzing the accessibility of EMS site locations, with travel times along the network serving as a key metric

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-05.jpg?height=1061&width=1487&top_left_y=190&top_left_x=289)
Figure 1: EMS Stations (Blue) and Hospitals (Red) in NYC.

for reachability and service efficiency. By employing this approach, the study offers a realistic depiction of urban mobility and its implications for emergency response performance.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-05.jpg?height=1010&width=1482&top_left_y=1511&top_left_x=293)
Figure 2: All NYC streets following NYC Street Centerline.

### 3.1.3 Signalized intersections

Currently, there is no publicly available open-source dataset that comprehensively identifies all signalized intersections in New York City. However, we have transformed the NYC Street Centerline (CSCL) shapefile to generate an approximate map of signalized intersection locations. Following pre-processing of the CSCL data, we filtered the dataset to include only road types classified as streets or highways and restricted traffic directions to multi-way configurations. Intersection points were derived by extracting line endpoints from the filtered road geometries. To address precision errors and reduce overlap caused by minor positional discrepancies, the coordinates of these endpoints were rounded. Duplicate intersection points were subsequently removed, resulting in a refined and clean dataset of potential signalized intersection locations. Refer to Fig. 3 for an illustrative visualization of the signalized intersection map in New York City, where blue lines represent streets or highways as part of the network in Subsec. 3.2.1 and orange dots represent traffic lights.

Given that each signalized intersection can function as an agent within a large-scale TSC system such as EMVLight, we regard this map as a realistic near-future representation of the network for facilitating EMV passage in NYC. ${ }^{1}$

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-06.jpg?height=966&width=1489&top_left_y=916&top_left_x=288)
Figure 3: Signalized intersections layout in Brooklyn and Queens

### 3.1.4 NYC census data

Census data plays a pivotal role in conducting analyses of accessibility and vulnerability. While Chung [8] employs a five-year average for such assessments, this study utilizes 2023 population data at the census tract level provided by the U.S. Census Bureau [41], thereby enhancing temporal precision. The spatial configurations of census tracts are sourced from the U.S. Census Bureau's dataset [42], with a representative example for Staten Island illustrated in Fig. 4. The demographic data are DP05 from American Community Survey (ACS) Demographic and Housing Estimate [43] 2022 5-year estimate data profiles. In subsequent sections of this study, we will undertake a detailed examination of the spatial distribution of various demographic characteristics across New York City. This analysis aims to provide deeper insights into issues surrounding EMS accessibility. To provide an overview of the census data, a population density map illustrating the spatial distribution of the population is presented in Fig. 5.

[^0]![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-07.jpg?height=1147&width=1487&top_left_y=190&top_left_x=289)
Figure 4: Census tracts in Staten Island. Each polygon represents a census tract.

### 3.2 Intersection-aware EMS Accessibility Model

Accessibility is commonly defined as the ease of reaching desired destinations, with measures classified into infrastructure-based, location-based, person-based, and utility-based categories [44]. Among these, location-based measures, particularly travel time within a predefined threshold, are widely used for their simplicity and relevance to EMS planning. Travel time thresholds, such as the NFPA 1710 standard of $\tau=4$ minutes [45], serve as benchmarks for evaluating whether populations can access critical EMS facilities.

This study adopts a travel time-based measure of accessibility, incorporating intersection density to account for delays in densely connected urban areas. Building on the methodology proposed by Chung et al. [8], the following subsections outline the model's graph representation, travel time assignment, and population weighting framework, providing a refined evaluation of EMS accessibility in NYC.

### 3.2.1 Graph representation

The road network is represented as a graph $G=(V, E)$, where $V$ is the set of nodes, each corresponding to either a road intersection or endpoint, and $E$ denotes the set of edges, each representing a distinct road segment connecting two nodes. Attributes associated with each edge, such as road length and speed limit, facilitate the initial computation of travel time across the network under idealized conditions.

### 3.2.2 Travel time assignment

To capture the influence of urban intersection density on travel times, an intersection density metric $I(v)$ is defined for each node $v \in V$. This metric is calculated as the number of intersections within a fixed radius $r$ around the node, normalized by the area of the radius, such that:

$$
I(v)=\frac{\text { Number of intersections within radius } r}{\pi r^{2}} .
$$

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-08.jpg?height=1446&width=1494&top_left_y=195&top_left_x=286)
Figure 5: Population distribution of NYC census tracts.

A higher $I(v)$ value implies a denser concentration of intersections, which is expected to contribute to travel delays, particularly affecting emergency response times in congested urban zones. Based on Leadership in Energy and Environmental Design (LEED) [46], we adopt $r=800 \mathrm{~m}$ for intersection density evaluations.

To compute travel times in the road network, we follow the graph representation introduced in Subsec. 3.2.1. Each edge $e \in E$ is assigned a baseline travel time $T(e)$, calculated as the edge, i.e., road segment, length divided by the speed limit. The default speed limit on most New York City streets is 25 mph, implemented under the Vision Zero initiative [47] to enhance traffic safety. On highways and parkways, the limit is generally higher, ranging from 50 mph to 55 mph depending on signage. The baseline travel time matrix $T$ is then defined as:

$$
T_{i j}=\text { Shortest path travel time from node } v_{i} \text { to node } v_{j},
$$

where $T_{i j}$ represents the cumulative travel time across all edges along the shortest path between nodes $v_{i}$ and $v_{j}$, under traffic-free conditions (no delays).

To account for delays caused by intersection density, we adjust the travel time for each edge $e$ using a node-based intersection delay design. The delay for an edge $e$ connecting nodes $v_{m}$ and $v_{n}$ is modeled as:

$$
D_{\text {intersection }}(e)=\alpha \cdot \frac{I\left(v_{m}\right)+I\left(v_{n}\right)}{2},
$$

where $I\left(v_{m}\right)$ and $I\left(v_{n}\right)$ are the intersection densities of the nodes at the two ends of the edge $e$, and $\alpha$ is a calibration factor reflecting the impact of intersection density on delays, in units of [minutes - square meters per intersection]. This design ensures that travel times accurately capture the
influence of densely connected nodes at the start and end of each road segment, aligning with the principle that congestion delays are more pronounced in highly interconnected regions.

The adjusted travel time for each edge is then given by:

$$
T^{\prime}(e)=T(e)+D_{\text {intersection }}(e),
$$

and the corresponding adjusted travel time matrix $T^{\prime}$ is:

$$
T_{i j}^{\prime}=\text { Shortest path travel time from node } v_{i} \text { to node } v_{j} \text { incorporating intersection delays. }
$$

A node $v_{i}$ is considered accessible to/from an EMS site (EMS station or hospital) $s_{j}$ if:

$$
T_{i j}^{\prime} \leq \tau,
$$

where $\tau$ is a benchmark travel time, typically set as 4 minutes, aligned with the National Fire Protection Association standards [45].

By integrating both road characteristics and node-based intersection delays, this framework offers a more realistic evaluation of travel times, enabling the identification of vulnerable regions where response times exceed the benchmark $\tau$. While the model operates under the assumption that the EMV can travel unimpeded between nodes-an idealization that does not fully align with real-world conditions-it effectively captures the concept of accessibility and accounts for intersection delays along the route, providing valuable insights regarding EMS accessibility.

### 3.2.3 Population assignment

To accurately gauge the number of residents affected by EMS accessibility, population assignment is also incorporated extending the idea proposed by [8]. Each node $v \in V$ is assigned a population density by intersecting census tracts with node-based Voronoi polygons[48]. Census tracts provide demographic data, including the population count $P(c)$ and livable area $L(c)$.

For simplicity, the livable area of each census tract in our study is considered synonymous with its total area, which can be acquired directly from [41]. The effective population density $\rho^{*}(c)$ is defined as:

$$
\rho^{*}(c)=\frac{P(c)}{L(c)} .
$$

See Table II for total area, population and population density by each borough.

| Borough | $L(c)\left[\mathbf{m i}^{2}\right]$ | $P(c)[\mathbf{M}]$ | $\rho^{*}(c)$ [k ppl/mi ${ }^{2}$ ] |
| :--- | :--- | :--- | :--- |
| Bronx | 42.2 | 1.42 | 33.65 |
| Brooklyn | 69.4 | 2.57 | 37.04 |
| Manhattan | 22.7 | 1.63 | 71.81 |
| Queens | 108.7 | 2.27 | 20.88 |
| Staten Island | 57.5 | 0.47 | 8.17 |
| Total NYC | 300.5 | 8.36 | 27.82 |

Table II: Total area, population and population density for boroughs and NYC.

The Voronoi region $R(v)$ associated with node $v$ defines the area influenced by that node within the road network. The population assigned to each node $v, P(v)$, is then computed by proportionally weighting the overlap of $R(v)$ with each census tract $c \in C$, as follows:

$$
P(v)=\sum_{c \in C}\left(|R(v) \cap c| \cdot \rho^{*}(c)\right),
$$

where $|R(v) \cap c|$ represents the area of overlap between the Voronoi region $R(v)$ and census tract $c$. This assignment ensures that each node in the network has a population weighting, allowing for the assessment of accessibility impacts across densely and sparsely populated areas.

By integrating both intersection-adjusted travel times and population density metrics, the modified EMS model provides a more granular perspective on emergency accessibility in urban environments, particularly highlighting regions where dense intersections may exacerbate response delays.

### 3.2.4 Vulnerability determination

Vulnerability to insufficient EMS coverage is assessed by comparing the shortest adjusted travel time $T_{i, \text { EMS }}^{\prime}$ from each node $v_{i}$ to the nearest EMS facility against a benchmark threshold $\tau$, following National Fire Protection Association (NFPA) guidelines[45]. Nodes with $T_{i, \text { EMS }}^{\prime}>\tau$ are deemed inaccessible.

Regions are classified as "vulnerable" if they contain clusters of inaccessible nodes. To quantify the impact, population weights are assigned to each inaccessible node, allowing for an aggregate measure of residents underserved by EMS. This population-weighted vulnerability assessment highlights priority areas for potential TSC enhancement.

## 4 Results

In this section, we present travel times using the proposed EMS accessibility model outlined in Subsec 4.1. We then compare the simulated EMV travel time with the ground-truth travel time in Subsec. 4.2. Vulnerable regions with respect to EMS accessibility are identified in Subsec. 4.3.

### 4.1 Travel Time

Table III summarizes the travel time statistics for EMS stations, hospitals, and a combined category considering EMS stations and hospitals as one type of facility providing comprehensive medical services based on the simulation of the proposed EMS accessibility model. The statistics are presented across different $\alpha$ values, where $\alpha$ is the intersection delay factor introduced in Subsec. 3.2, which represents the additional delay induced by intersection density. $\alpha$ is expressed in unit of seconds $\cdot$ square meters for better readability.

Travel times are reported in minutes and include key percentiles (25\%, 50\%, 75\%, 97.5\%, and 100\%) alongside the average travel time for each category. The 97.5\% percentile represents the practically longest travel time while excluding a small number of extreme outliers in the complete simulated travel time distribution.

Travel time to EMS stations are typically shorter due to the higher density and wider distribution of EMS stations compared to hospitals. Hospitals, although fewer in number, extend the range of travel times because of their greater average distance in urban areas. Consequently, the overall travel time to the nearest emergency medical facility is slightly shorter than that to the nearest EMS station, as the inclusion of hospitals increases the number of accessible options.

| Category | $\boldsymbol{\alpha}\left(\mathrm{s} \cdot \mathrm{m}^{2}\right)$ | 25\% | 50\% | 75\% | 97.5\% | 100\% | Average |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| EMS Stations | 0 | 2.15 | 3.10 | 4.18 | 6.60 | 7.95 | 4.80 |
|  | 5 | 2.28 | 3.23 | 4.35 | 6.85 | 8.12 | 4.97 |
|  | 10 | 2.50 | 3.48 | 4.72 | 7.28 | 8.42 | 5.19 |
|  | 15 | 2.95 | 3.98 | 5.12 | 7.98 | 8.93 | 5.68 |
| Hospital | 0 | 3.45 | 5.03 | 6.82 | 9.35 | 10.90 | 6.70 |
|  | 5 | 3.68 | 5.11 | 6.93 | 9.46 | 11.15 | 6.95 |
|  | 10 | 3.85 | 5.29 | 7.12 | 9.71 | 11.41 | 7.22 |
|  | 15 | 4.10 | 5.81 | 7.60 | 10.32 | 11.92 | 7.50 |
| Overall | 0 | 2.07 | 2.98 | 3.92 | 6.03 | 7.22 | 3.92 |
|  | 5 | 2.18 | 3.13 | 4.08 | 6.12 | 7.34 | 4.09 |
|  | 10 | 2.35 | 3.42 | 4.47 | 6.48 | 7.52 | 4.19 |
|  | 15 | 2.73 | 3.86 | 4.99 | 7.28 | 8.38 | 4.41 |

Table III: Summary of travel time [mins] for EMS stations, hospitals, and combined (Overall) given different $\alpha$ values.

Figures 6 and 7 illustrate the travel time distributions for EMS stations and hospital, respectively, under different $\alpha$ values. Each figure consists of subplots representing travel time distributions for $\alpha=0,5,10$, and $15 \mathrm{~s} \cdot \mathrm{~m}^{2}$. The distributions show an increasing pattern in travel times as $\alpha$ grows, reflecting the impact of intersection-induced delays.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-11.jpg?height=871&width=1422&top_left_y=289&top_left_x=330)
Figure 6: Travel time distributions for EMS stations across different $\alpha$ values.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-11.jpg?height=871&width=1434&top_left_y=1431&top_left_x=318)
Figure 7: Travel time distributions for Hospital across different $\alpha$ values.

### 4.2 Calibration of $\boldsymbol{\alpha}$

To validate the correctness of the proposed model's predicted travel time, which accounts for delays due to intersections, we summarize the EMV travel times recorded in the 911 NYC End-to-End dataset [49]. These travel times are derived from the time difference between agency dispatch and agency arrival and span the period from the week of November 18, 2023, to October 21, 2024. For reference, Fig. 8 illustrates the trend of EMV travel time over the past decade, revealing

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-12.jpg?height=932&width=1428&top_left_y=222&top_left_x=318)
Figure 8: EMV travel time trend based on 911 NYC End-to-End.

|  | $T_{\text {actual }}$ (minutes) | $T_{\text {actual }} / T_{\text {simulated }}$ |
| :--- | :--- | :--- |
| 25\% | 6.39 | 2.34 |
| 50\% | 7.62 | 1.92 |
| 75\% | 9.40 | 1.89 |
| 97.5\% | 12.34 | 1.69 |
| 100\% | 14.86 | 1.77 |
| Average | 7.96 | 1.80 |

Table IV: Statistics for actual travel time ( $T_{\text {actual }}$ ) based on 911 End-to-End reports. The ratio $T_{\text {actual }} / T_{\text {simulated }}$ compares actual travel time to simulated travel time for overall medical service when $\alpha=15 \mathrm{~s} \cdot \mathrm{~m}^{2}$.

a continuous increase in EMV travel time for NYPD-reported medical emergencies throughout the study period. Notably, EMV travel time for both life-threatening and non-life-threatening emergencies experienced an abrupt decline during the outbreak of Covid-19 in the city due to shelter-in-place, followed by a gradual rise in the post-Covid-19 period.

If we calculate the statistics of the actual EMV travel time $T_{\text {actual }}$ for all medical incidents and compare it with the simulated travel time $T_{\text {simulated }}$ when $\alpha=15 \mathrm{~s} \cdot \mathrm{~m}^{2}$, as shown in Table IV, we observe that the simulated travel times in Table III tend to underestimate the actual travel times. This observation aligns with the findings of [8], as both studies assume that EMVs always travel at the speed limit between intersections. Furthermore, we note that for shorter trips, the ratio $T_{\text {actual }} / T_{\text {simulated }}$ tends to be larger compared to longer trips. This can be attributed to intersection delay factors, which play a proportionally greater role in shorter trips, whereas the simulation-to-reality gap narrows for longer trips due to the influence of extended road segments.

While it may be tempting to scale the intersection delay factor $\alpha$ by the average underestimation ratio $\left(1.8 \times 15=27 \mathrm{~s} \cdot \mathrm{~m}^{2}\right)$, this approach oversimplifies the underlying dynamics of EMV travel times. Firstly, attributing the majority of travel time to intersection delay overlooks the fact that urban travel times are influenced by numerous interacting factors, such as traffic congestion, vehicle acceleration and deceleration, driver behavior, and road geometry [50]. These factors are not uniformly distributed across all trips and vary based on location, time of day, and road conditions. Assigning a higher $\alpha$ uniformly would disproportionately amplify the role of intersections and fail
to capture these complexities. For instance, segments with fewer intersections but heavy congestion would still exhibit significant delays, which a simple scaling approach cannot account for.

Secondly, the model assumes that intersection delay is additive rather than multiplicative, meaning the travel time for a road segment is modeled as the sum of its free-flow travel time and an intersection delay component. Scaling $\alpha$ directly would imply a shift in this underlying assumption, potentially leading to inconsistent results. Increasing $\alpha$ would exaggerate delays at intersections without considering the diminishing marginal impact of additional intersections, especially in areas where traffic congestion or coordinated signals mitigate delay. This would likely result in unrealistic travel time predictions in regions with high intersection densities but well-managed traffic flow.

Finally, experiments conducted on the Synthetic Grid ${ }_{5 \times 5}$ map in Section 5.3 demonstrate that $\alpha=15 \mathrm{~s} \cdot \mathrm{~m}^{2}$ aligns closely with observed delays in scenarios lacking pre-emption. This consistency underscores that $\alpha=15 \mathrm{~s} \cdot \mathrm{~m}^{2}$ provides a reasonable baseline for evaluating EMS accessibility without overestimating intersection effects. While the model underestimates absolute travel times due to idealized assumptions, $\alpha=15 \mathrm{~s} \cdot \mathrm{~m}^{2}$ strikes a balance, effectively capturing relative differences in EMS accessibility and identifying vulnerable regions.

### 4.3 Vulnerable regions

Based on the simulated travel time in Subsec. 4.1 for the overall EMS accessibility with $\alpha=15 \mathrm{~s} \cdot \mathrm{~m}^{2}$, we here highlight the EMS accessibility vulnerable regions in NYC, see Fig. 9.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-13.jpg?height=1039&width=1455&top_left_y=1073&top_left_x=308)
Figure 9: EMS travel time heatmap, with heated regions highlighting the vulnerable regions.

We identified four regions within New York City that are particularly vulnerable in terms of EMS accessibility, all exhibiting average EMS travel times exceeding the benchmark of $\tau=$ 4 minutes. First, the southern and western parts of Staten Island are characterized by sparse population distribution and a suburban layout with a limited number of medical facilities. This geographic configuration leads to prolonged response times and reduced accessibility for residents. Second, the outer ring of Queens faces a dual challenge of low medical facility density and relatively high intersection density. These geographically expansive areas experience significant gaps in EMS coverage, particularly within densely populated residential neighborhoods. Third, the Upper West Side of Manhattan, a densely populated residential neighborhood, is marked by a dense network of intersections and frequent traffic congestion. These conditions pose substantial barriers to efficient EMS response, further highlighting the region's accessibility challenges. Fourth, large areas of the Bronx, which lack sufficient medical facilities, also suffer from inadequate service coverage.

Additionally, minor vulnerable regions with average EMS travel times around $\tau=4$ minutes are recognized, such as the Rockaway Peninsula. This area, being geographically distant from the city center, faces notable challenges in accessing general medical services.

## 5 Discussion

In this section, we first conduct a sensitivity study on the value of $\tau$ in Subsec. 5.1. We examine accessibility' with respect to demographic factors in Subsec. 5.2, and then further investigate EMVLight's potential to facilitate these EMS accessibility vulnerable area in Subsec. 5.3.

### 5.1 Feasibility of $\tau$

Even though $\tau=4$ minutes is suggested by NFPA 1710 standards [45] and widely adopted, its feasibility in NYC remains uncertain. Using the population assignment framework proposed in Subsubsec. 3.2.3, we evaluate the percentage of the population covered by EMS accessibility as a function of benchmark travel time $\tau$. Fig. 10 illustrates the accessibility of emergency services (EMS stations, hospitals, and combined) as a function of $\tau$. The results indicate a rapid increase in population coverage for smaller $\tau$, followed by a plateau as $\tau$ increases. At $\tau=4$ minutes, EMS stations cover approximately 80\% of the population, aligning with NFPA 1710 standards, while hospital coverage remains lower, at around 50\%.

This disparity underscores the critical role of EMS stations in ensuring rapid response and highlights the need for infrastructure improvements to enhance hospital accessibility. Beyond $\tau=4$ minutes, additional gains in coverage diminish, making $\tau=4$ minutes a practical benchmark for EMS station accessibility. When EMS stations and hospitals are considered jointly, 83\% of the population can be reached within 4 minutes. However, hospitals, with greater capacity to handle critical emergencies, remain indispensable for specific medical situations. The current allocation of hospitals suggests that a benchmark travel time of $\tau=5.5$ minutes is more realistic for hospital accessibility in NYC, which exceeds the NFPA 1710 requirement of 4 minutes. This finding highlights the urgent need for additional hospital locations to ensure equitable and timely access to critical medical care.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-14.jpg?height=768&width=1051&top_left_y=1531&top_left_x=507)
Figure 10: Population covered by EMS accessibility as a function of $\tau$.

### 5.2 Demographic analysis

To explore correlations and extend vulnerability analysis to socio-economic dimensions, we compare the identified vulnerable regions with demographic distributions, such as age and median income, derived from the U.S. Census [41]. Figures are available in Appendix A.

### 5.2.1 Age

The demographic distribution of NYC reveals significant variations in age structure across census tracts. Fig. 14 highlights that the 65+ population is concentrated in Staten Island and southern Brooklyn, where several census tracts have over 1,700 elderly residents. In contrast, the Bronx and parts of northern Manhattan have notably lower concentrations, with many tracts reporting fewer than 338 individuals aged 65+. Fig. 15, depicting median age, complements this observation, showing that Staten Island and southern Brooklyn exhibit the highest median ages (above 50 years), indicative of older populations. Conversely, the Bronx and northern Brooklyn demonstrate significantly younger median ages, often below 30 years. This spatial dichotomy underscores that demographic aging in Staten Island and southern Brooklyn renders these areas more medically vulnerable, as they are likely to demand greater age-specific medical services.

Overlaying the identified EMS-vulnerable regions with demographic data, particularly the distribution of the population aged 65 and over, reveals several critical insights. The Upper West Side of Manhattan stands out with a notably high concentration of elderly residents, a demographic that is especially reliant on timely emergency medical services. This significant proportion of older adults, combined with the area's existing EMS accessibility challenges, amplifies the region's vulnerability. Similarly, the peripheral areas of Queens exhibit comparable risks, where limited medical infrastructure coincides with a growing elderly population. Staten Island further highlights this intersection of demographic and geographic challenges, particularly in its southern and western census tracts, which feature a high ratio of residents aged 65 and older. As Staten Island is broadly considered an EMS accessibility desert, the substantial presence of seniors in these areas exacerbates the already critical gaps in emergency medical response. These findings underscore the urgent need for targeted interventions to improve EMS accessibility in regions with a high concentration of vulnerable elderly populations.

### 5.2.2 Median Income

We present maps highlighting pronounced socioeconomic disparities across NYC, with Fig. 16 depicting the median income per census tract and Fig. 17 illustrating the poverty population ratio per census tract. High-income areas, primarily located in Manhattan (e.g., Upper East Side, Midtown), exhibit median incomes exceeding \$99,680, which align with low poverty ratios (below 10.8\%). Conversely, the Bronx stands out as the most economically vulnerable borough, characterized by median incomes below \$34,450 and poverty rates exceeding 34.1\%, followed by economically distressed neighborhoods in Brooklyn, such as East New York and Brownsville. This inverse correlation between income and poverty highlights the potential larger medical needs in these underserved areas, particularly in the Bronx and select Brooklyn neighborhoods.

Overlaying the identified EMS-vulnerable regions with median income distribution data reveals critical socioeconomic disparities impacting EMS accessibility. Notably, the peripheral areas of Queens exhibit higher poverty rates compared to surrounding neighborhoods, intensifying the challenges posed by limited medical infrastructure and relatively high intersection densities. In Staten Island, particularly the southern and western regions, residents experience relatively low income levels, compounding the area's designation as an EMS desert and further hindering timely emergency responses. Conversely, while the Bronx registers the lowest median household income among New York City's boroughs, the majority of its areas are not classified as EMS-vulnerable.

### 5.3 Improvement with EMVLight

EMVLight [9] is a state-of-the-art large-scale multi-agent reinforcement learning (MARL) framework designed to optimize real-time TSC for facilitating the efficient passage of EMVs in congested road networks. By dynamically assigning the roles of pre-emption agents to signalized intersections as EMVs traverse the network, EMVLight enables real-time shortest path navigation and coordinated signal control, ensuring seamless EMV mobility through highly congested environments.

Experimental evaluations on synthetic maps (e.g., Synthetic $\operatorname{Grid}_{5 \times 5}$ ) and real-world maps (e.g., Manhattan, 16 × 3; Hangzhou, 4 × 4) demonstrated that EMVLight can reduce EMV travel time $\left(T_{\text {EMV }}\right)$ by 60\% to 80\%, depending on whether the network is emergency-capacitated, compared to benchmarks without pre-emption. These results highlight the framework's ability to substantially enhance EMV traversal efficiency across varying network configurations and densities.

To assess EMVLight's ability to reduce $T_{\text {EMV }}$ within the perspective of the EMS accessibility model proposed in Subsec. 3.2, we can study the amount of time the EMV takes passing through intersections against the benchmark to estimate the potential intersection delay reduction.

Let us revisit the Synthetic $\operatorname{Grid}_{5 \times 5}$ map, shown in Fig. 11, where intersections are interconnected through bi-directional links, each consisting of two lanes. For this experiment, we assume that all links have zero emergency capacity. The traffic configuration selected for this study involves northbound and southbound flows transitioning to eastbound and westbound directions, with a non-peak flow of 200 vehicles per lane per hour and a peak flow of 240 vehicles per lane per hour. The origin (O) and destination (D) of the EMV are explicitly labeled on the map to highlight the designated travel route. The traffic flow for this synthetic map spans a duration of 1200 seconds, during which varying congestion levels are simulated. To ensure the network is sufficiently congested, the EMV is dispatched at $t=600 \mathrm{~s}$, a point when traffic conditions have reached compactness.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-16.jpg?height=738&width=1250&top_left_y=724&top_left_x=409)
Figure 11: Synthetic $\operatorname{Grid}_{5 \times 5}$ and the inner 9 intersections are observed for intersection delay.

We record the time taken by the EMV as it traverses any of the inner nine intersections, with the measurement boundaries defined as 25 meters from the center of each intersection in the incoming direction to 25 meters in the outgoing direction. This precise delineation ensures consistency in capturing the traversal times across intersections. The benchmarks for comparison are 1.Walabi [51], which is a rule-based control scheme aiming Green Wave for EMVs in SUMO environment, and 2. no pre-emption for EMVs.

After running the simulations 120 times for each scenario, we aggregate and present the time required for the EMV to traverse the observed intersections in Fig. 12. The results clearly demonstrate that EMVLight reduces intersection delays by approximately 30\% compared to the Walabi and achieves a time savings of over 50\% relative to no pre-emption scenarios.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-16.jpg?height=345&width=1302&top_left_y=2083&top_left_x=384)
Figure 12: Amount of time to pass intersections for EMVs.

The results indicate that incorporating EMVLight across the entire city effectively reduces the intersection delay factor, $\alpha$, by half. By adopting $\alpha=7.5 \mathrm{~s} \cdot \mathrm{~m}^{2}$, the updated population coverage function, shown in Fig. 13, reveals significant improvements in EMS accessibility. Approximately 70\% of the population gains access to hospitals, and 95\% of NYC residents can be served within
$\tau=4$ minutes. These results highlight the transformative potential of EMVLight in enhancing emergency service coverage across the city.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-17.jpg?height=765&width=1051&top_left_y=356&top_left_x=507)
Figure 13: Population coverage function against $\tau$ with $\alpha=7.5 \mathrm{~s} \cdot \mathrm{~m}^{2}$

## 6 Conclusion

This study presents an intersection-aware EMS accessibility model to comprehensively evaluate medical emergency service coverage in NYC. By incorporating road network characteristics, intersection delays, and demographic data, the model identifies critical EMS-vulnerable regions, including Staten Island, the peripheral regions of Queens, and parts of Manhattan. These findings emphasize the challenges faced by underserved areas, particularly those with limited medical infrastructure, high intersection densities, or significant demographic vulnerabilities. The analysis further demonstrates the capability of EMVLight to significantly improve EMS performance by halving intersection delays, increasing hospital accessibility to 70\%, and ensuring 95\% of NYC residents are served within the benchmark travel time of $\tau=4$ minutes.

Despite its contributions, the study is subject to certain limitations. The absence of realtime traffic condition data in the travel time assignment likely underestimates congestion-induced delays, and the assumption of free-flow travel between intersections simplifies the complexity of urban traffic dynamics. These constraints highlight the need for future work to incorporate dynamic traffic data and congestion modeling to refine the accessibility framework. Additionally, the static nature of the EMS station locations in the model does not account for adaptive dispatch strategies, which could further enhance emergency response capabilities in underserved regions.

Nonetheless, this study provides a robust foundation for understanding EMS accessibility and exploring the role of advanced TSC systems like EMVLight in improving emergency vehicle navigation. The intersection-aware framework and the integration of demographic and network data offer valuable insights into the spatial and temporal disparities in EMS access. Future studies should focus on validating the model using real-world traffic data, exploring the scalability of TSC systems across larger urban networks, and assessing the cost-effectiveness of implementing such systems. By addressing these aspects, the findings of this study can inform policy decisions and urban planning strategies aimed at reducing response times and ensuring equitable access to emergency medical services in cities like NYC and beyond.

## References

[1] Blackwell, Thomas H and Kaufman, Jay S, "Response time effectiveness: comparison of response time and survival in an urban emergency medical services system", Academic Emergency Medicine, Vol. 9No. 4, pp. 288-295. 2002.
[2] Schuster, Hannah, Polleres, Axel, and Wachs, Johannes, "Stress-testing road networks and access to medical care", Transportation Research Part A: Policy and Practice, Vol. 181, pp. 104017. 2024.
[3] Jaldell, Henrik, "How important is the time factor? Saving lives using fire and rescue services", Fire technology, Vol. 53No. 2, pp. 695-708. 2017.
[4] Challands, Neil, "The relationships between fire service response time and fire outcomes", Fire technology, Vol. 46No. 3, pp. 665-676. 2010.
[5] Vidal, Jordi Blanes i and Kirchmaier, Tom, "The effect of police response time on crime clearance rates", The Review of Economic Studies, Vol. 85No. 2, pp. 855-891. 2018.
[6] Merrill, Leila. "Don't get sick or injured: Report finds NYC response times hit record high", Accessed: 2024-10-09. 2024. available at: https://www.ems1.com/response-times/dont-get-sick-or-injured-report-finds-nyc-response-times-hit-record-high
[7] Crane, Emily. "NYC response times to fires, medical emergencies soaring", Accessed: 2024-10-09. 2023. available at: https://nypost.com/2023/09/16/nyc-response-times-to-fires-medical-emergencies-soaring/
[8] Chung, Sukhwan et al., "Access to Emergency Services: A New York City Case Study", Transportation Research Interdisciplinary Perspectives, Vol. 25, pp. 101111. 2024.
[9] Su, Haoran et al., "EMVLight: A multi-agent reinforcement learning framework for an emergency vehicle decentralized routing and traffic signal control system", Transportation Research Part C: Emerging Technologies, Vol. 146, pp. 103955. 2023.
[10] Novak, David C and Sullivan, James L, "A link-focused methodology for evaluating accessibility to emergency services", Decision Support Systems, Vol. 57, pp. 309-319. 2014.
[11] Xia, Tianqi et al., "Measuring spatio-temporal accessibility to emergency medical services through big GPS data", Health \& place, Vol. 56, pp. 53-62. 2019.
[12] Tansley, Gavin et al., "Spatial access to emergency services in low-and middle-income countries: a GIS-based analysis", PloS one, Vol. 10No. 11, pp. e0141113. 2015.
[13] Hashtarkhani, Soheil et al., "An age-integrated approach to improve measurement of potential spatial accessibility to emergency medical services for urban areas", The International journal of health planning and management, Vol. 35No. 3, pp. 788-798. 2020.
[14] Ahmed, Shakil et al., "Impact of traffic variability on geographic accessibility to 24/7 emergency healthcare for the urban poor: a GIS study in Dhaka, Bangladesh", PloS one, Vol. 14No. 9, pp. e0222488. 2019.
[15] Green, Daniel et al., "City-scale accessibility of emergency responders operating during flood events", Natural Hazards and Earth System Sciences, Vol. 17No. 1, pp. 1-16. 2017.
[16] Yin, Jie et al., "Evaluating the cascading impacts of sea level rise and coastal flooding on emergency response spatial accessibility in Lower Manhattan, New York City", Journal of Hydrology, Vol. 555, pp. 648-658. 2017.
[17] Albano, Raffaele et al., "A GIS-based model to estimate flood consequences and the degree of accessibility and operability of strategic emergency response structures in urban areas", Natural Hazards and Earth System Sciences, Vol. 14No. 11, pp. 2847-2865. 2014.
[18] Luo, Weicong et al., "Locating emergency medical services to reduce urban-rural inequalities", Socio-Economic Planning Sciences, Vol. 84, pp. 101416. 2022.
[19] Carr, Brendan G et al., "Access to emergency care in the United States", Annals of emergency medicine, Vol. 54No. 2, pp. 261-269. 2009.
[20] Holguin, Juan, Escobar, Diego, and Moncada, Carlos, "Access to emergency medical services: an urban planning methodology for the generation of equity", Global Journal of Health Science, Vol. 10No. 6, pp. 181. 2018.
[21] Hu, Wenyan et al., "Impact of traffic on the spatiotemporal variations of spatial accessibility of emergency medical services in inner-city Shanghai", Environment and Planning B: Urban Analytics and City Science, Vol. 47No. 5, pp. 841-854. 2020.

[22] Shi, Yong et al., "A spatial accessibility assessment of urban tourist attractions emergency response in Shanghai", International Journal of Disaster Risk Reduction, Vol. 74, pp. 102919. 2022.
[23] Ewing, Reid and Cervero, Robert, "Travel and the Built Environment: A Meta-Analysis", Journal of the American Planning Association, Vol. 76No. 3, pp. 265-294. 2010.
[24] Al-Dabbagh, Marwan Salim Mahmood, Al-Sherbaz, Ali, and Turner, Scott. "The impact of road intersection topology on traffic congestion in urban cities", Intelligent Systems and Applications: Proceedings of the 2018 Intelligent Systems Conference (IntelliSys) Volume 1. Springer. 2019, pp. 1196-1207.
[25] Transportation Research Board. Highway Capacity Manual, National Research Council, Washington, D.C., 2010.
[26] Feng, Wei, Figliozzi, Miguel, and Bertini, Robert L, "Quantifying the joint impacts of stop locations, signalized intersections, and traffic conditions on bus travel time", Public Transport, Vol. 7, pp. 391-408. 2015.
[27] Strauss, Jillian and Miranda-Moreno, Luis F, "Speed, travel time and delay for intersections and road segments in the Montreal network using cyclist Smartphone GPS data", Transportation research part D: transport and environment, Vol. 57, pp. 155-171. 2017.
[28] Park, SeJoon et al., "Measuring intersection performance from bluetooth-based data utilized for travel time data collection", Journal of Transportation Engineering, Vol. 142No. 5, pp. 04016014. 2016.
[29] Ivanov, Vladimir, Silyanov, Vitaly, and Kramarev, Grigory, "Assessing the Traffic Capacity of Urban Road Intersections", Frontiers in Built Environment, Vol. 8, pp. 968846. 2022.
[30] Obeck, Carl J. Traffic signal control for emergency vehicles, US Patent 5,014,052. 1991.
[31] Hashim, NMZ et al., "Traffic light control system for emergency vehicles using radio frequency", Traffic, Vol. 3No. 7, pp. 43-52. 2013.
[32] Bhate, Shubhankar Vishwas et al., "IoT based intelligent traffic signal system for emergency vehicles", 2018 Second international conference on inventive communication and computational technologies (ICICCT). IEEE. 2018, pp. 788-793.
[33] Noori, Hamed, Fu, Liping, and Shiravi, Sajad. "A connected vehicle based traffic signal control strategy for emergency vehicle preemption", Transportation research board 95th annual meeting. Vol. 1. 2016.
[34] Qin, Xiaolin and Khan, Ata M, "Control strategies of traffic signal timing transition for emergency vehicle preemption", Transportation research part C: emerging technologies, Vol. 25, pp. 1-17. 2012.
[35] Shanmughasundaram, R, Vadanan, S Prasanna, and Dharmarajan, Vivek. "Li-Fi based automatic traffic signal control for emergency vehicles", 2018 Second International Conference on Advances in Electronics, Computers and Communications (ICAECC). IEEE. 2018, pp. 1-5.
[36] Wan Hussin, Wan Mohd Hafiz bin, Rosli, Marshima Mohd, and Nordin, Rosmawati, "Review of traffic control techniques for emergency vehicles", Indonesian Journal of Electrical Engineering and Computer Science, Vol. 13No. 3, pp. 1243-1251. 2019.
[37] Yu, Weiqi et al., "State-of-the-art review on traffic control strategies for emergency vehicles", IEEE Access, Vol. 10, pp. 109729-109742. 2022.
[38] Homeland Infrastructure Foundation-Level Data (HIFLD). "Hospitals and Emergency Medical Services Locations", Accessed: 2024-11-11. 2024. available at: https://hifld-geoplatform. hub.arcgis.com/maps/9e318142490c4884bf74932af437c6c2/about.
[39] Homeland Infrastructure Foundation-Level Data (HIFLD). "EMS Stations Locations", Accessed: 2024-11-11. 2024. available at: https://hifld-geoplatform.hub.arcgis.com/ datasets/b0aaa5d6f376467884cab24f7139a2bf_51/explore?location=0.064937\%2C-3.003800\%2C1.62.
[40] New York City Office of Technology and Innovation. NYC Street Centerline (CSCL), Accessed: 2024-11-16. 2014. available at: https://data.cityofnewyork.us/City-Government/ NYC-Street-Centerline-CSCL-/exjm-f27b.
[41] Bureau, USC, "Census. gov", Retrieved April, Vol. 25, pp. 2023. 2023.

[42] U.S. Census Bureau. 2023 Census Tracts Shapefiles, Accessed: 2024-11-11. 2023. available at: https://www.census.gov/cgi-bin/geo/shapefiles/index.php?year=2023 \& layergroup=Census+Tracts.
[43] U.S. Census Bureau. ACS 5-Year Estimates Data Profiles: Selected Social Characteristics in the United States, 2021, Accessed: 2024-11-11. 2021. available at: https://data.census. gov/table/ACSDP5Y2021.DP05.
[44] Geurs, Karst T and Wee, Bert van, "Accessibility evaluation of land-use and transport strategies: Review and research directions", Journal of Transport Geography, Vol. 12No. 2, pp. 127-140. 2004.
[45] National Fire Protection Association (NFPA). NFPA 1710: Standard for the Organization and Deployment of Fire Suppression Operations, Emergency Medical Operations, and Special Operations to the Public by Career Fire Departments, https://www.nfpa.org/codes-andstandards/all-codes-and-standards/list-of-codes-and-standards/detail?code=1710. Accessed: 2024-11-13. 2020.
[46] User, LEED. Intersection Density as a Proxy for Community Connectivity, Accessed: 2024-11-23. 2023. available at: https://leeduser.buildinggreen.com/content/insersection-density-proxy-community-connectivity
[47] New York City Department of Transportation. Vision Zero: Speed Limit Reduction, Accessed: 2024-11-27. 2014. available at: https://www.nyc.gov/html/dot/html/pr2014/pr14-083.shtml.
[48] Burrough, Peter A, McDonnell, Rachael, and Lloyd, C, "8.11 nearest neighbours: Thiessen (dirichlet/voroni) polygons", Principles of Geographical Information Systems, pp. pp-160. 2015.
[49] NYC Open Data. 911 End-to-End Data, Accessed: 2024-11-25. 2024. available at: https : //data.cityofnewyork.us/Public-Safety/911-End-to-End-Data/t7p9-n9dy/data
[50] Zhang, Xiaodong and Kuwahara, Masao, "Modeling vehicle delays at intersections in urban traffic networks", Transportation Research Part C: Emerging Technologies, Vol. 15No. 6, pp. 359-371. 2007.
[51] Bieker-Walz, Laura, Flötteröd, Yun-Pang, and Sohr, Alexander. "Modelling of Emergency Vehicles Route Choice with Use of Trajectory Data", 2019 6th International Conference on Models and Technologies for Intelligent Transportation Systems (MT-ITS). IEEE. 2019, pp. 1-8.

## A Appendix

In this section, we list the detailed population distribution maps from 2023 US Census [41]. See below.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-21.jpg?height=1573&width=1487&top_left_y=635&top_left_x=289)
Figure 14: Population of $65+$ years old distribution of NYC census tracts

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-22.jpg?height=1378&width=1489&top_left_y=736&top_left_x=289)
Figure 15: Median age distribution of NYC census tracts.

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-23.jpg?height=1393&width=1491&top_left_y=729&top_left_x=289)
Figure 16: Median income distribution of NYC census tracts

![](https://cdn.mathpix.com/cropped/13c27124-b16a-4493-b28b-0e681c57f768-24.jpg?height=1232&width=1489&top_left_y=808&top_left_x=289)
Figure 17: Poverty percentage distribution of NYC census tracts


[^0]:    ${ }^{1}$ This intersections map is available at: https://zenodo.org/records/14280428

