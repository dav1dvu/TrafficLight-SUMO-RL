# CityFlow: A Multi-Agent Reinforcement Learning Environment for Large Scale City Traffic Scenario 

Huichu Zhang<br>zhc@apex.sjtu.edu.cn<br>Shanghai Jiao Tong University<br>Shanghai, China

Siyuan Feng<br>hzfengsy@sjtu.edu.cn<br>Shanghai Jiao Tong University<br>Shanghai, China

Chang Liu<br>only-changer@sjtu.edu.cn<br>Shanghai Jiao Tong University<br>Shanghai, China

Yaoyao Ding<br>yyding@sjtu.edu.cn<br>Shanghai Jiao Tong University

Yichen Zhu<br>zyc_IEEE@sjtu.edu.cn<br>Shanghai Jiao Tong University

Zihan Zhou<br>footoredo@sjtu.edu.cn<br>Shanghai Jiao Tong University

Weinan Zhang*<br>wnzhang@sjtu.edu.cn<br>Shanghai Jiao Tong University

Yong Yu<br>yyu@apex.sjtu.edu.cn<br>Shanghai Jiao Tong University

Haiming Jin<br>jinhaiming@sjtu.edu.cn<br>Shanghai Jiao Tong University

Zhenhui Li ${ }^{\dagger}$<br>jessieli@ist.psu.edu<br>Pennsylvania State University<br>State College, Pennsylvania, USA


#### Abstract

CCS CONCEPTS - Computing methodologies → Multi-agent systems; Simulation environments; • Applied computing → Transportation.


KEYWORDS
Reinforcement Learning Platform; Microscopic Traffic Simulation; Mobility

ACM Reference Format:
Huichu Zhang, Siyuan Feng, Chang Liu, Yaoyao Ding, Yichen Zhu, Zihan Zhou, Weinan Zhang, Yong Yu, Haiming Jin, and Zhenhui Li. 2019. CityFlow: A Multi-Agent Reinforcement Learning Environment for Large Scale City Traffic Scenario. In Proceedings of the 2019 World Wide Web Conference (WWW '19), May 13-17, 2019, San Francisco, CA, USA. ACM, New York, NY, USA, 5 pages. https://doi.org/10.1145/3308558.3314139

[^0]This paper is published under the Creative Commons Attribution 4.0 International (CC-BY 4.0) license. Authors reserve their rights to disseminate the work on their personal and corporate Web sites with the appropriate attribution.
WWW '19, May 13-17, 2019, San Francisco, CA, USA
© 2019 IW3C2 (International World Wide Web Conference Committee), published under Creative Commons CC-BY 4.0 License.
ACM ISBN 978-1-4503-6674-8/19/05.
https://doi.org/10.1145/3308558.3314139

1 INTRODUCTION
Traffic signal control problem, one of the biggest urban problems, is drawing increasing attention in recent years [5, 9, 10]. Recent advances are enabled by large-scale real-time traffic data collected from various sources such as vehicle tracking device, location-based mobile services, and road surveillance cameras through advanced sensing technology and web infrastructure. Traffic signal control is interesting but complex because of the dynamics of traffic flow and the difficulties to coordinate thousands of traffic signals. Reinforcement learning becomes one of the promising approaches to optimize traffic signal plans, as shown in several recent studies [5, 9, 10]. At the same time, traffic signal control is also one of the major real-world application scenarios for reinforcement learning [6].

To successfully deploy reinforcement learning technique for traffic signal control, the traffic simulator becomes the most important factor. Because the learning method relies on a large set of data
samples. These data samples can hardly be collected from the real world directly. Aside from the consequence of bad decisions, a city simply cannot generate enough data samples for learning. If we treat each minute as a data sample, a city can only generate 1,440 (24 hours by 60 minutes) data samples in a day. Such a small size of sample is not enough to train a deep reinforcement learning model to be powerful enough to make good decisions. Thus, it becomes crucial to have a simulator that is fast enough to generate a large set of data samples.

The most popular public traffic simulator SUMO [7] (Simulation of Urban Mobility) has been frequently used in many recent studies. SUMO, however, is not scalable to the size of the road network and the size of traffic flow. For example, it can only perform around three simulation steps per second on a $30 \times 30$ grid with tens of thousands of vehicles, the situation is even worse if we use the python interface to get information about the system to support reinforcement learning. A city, however, is often at the size of a thousand intersections (e.g. there are $30 \times 40$ intersections of major roads in Hangzhou, China) and hundreds of thousands vehicles, which is beyond the current simulation capacity of SUMO.

To enable the reinforcement learning for intelligent transportation, we create a traffic simulator CityFlow ${ }^{1}$, which can be scaled to support the city-wide traffic simulation. One of the major improvements over SUMO is that CityFlow enables multithreading computing. To the best of our knowledge, this is the first open-source simulator that can support city-wide traffic simulator. CityFlow is flexible to define road network, vehicle models, and traffic signal plans. It is more than twenty times faster than SUMO. We have also provided friendly interface for reinforcement learning testbed. We plan to demonstrate these functions at the demo session.

Finally, our scalable traffic simulator CityFlow will open many new possibilities besides traffic signal control scenario. First, it could support various large-scale transportation research studies, such as vehicle routing through mobile app, traffic jam prevention. Second, similar to OpenAI Gym ${ }^{2}$ which provides a set of benchmark environments for reinforcement learning, CityFlow could serve as a benchmark reinforcement learning environment for transportation studies. Besides traffic signal control, reinforcement learning has been used in transportation studies such as taxi dispatching [12] and mixed autonomy systems [11]. But all the existing studies either use SUMO or over-simplified traffic simulator. Third, we plan to better calibrate the simulation parameters by learning from realworld observations. This will make the simulator not only generate data samples fast but also generate "real" data samples.

## 2 BRIEF DESCRIPTION

### 2.1 System Design

CityFlow is a microscopic traffic simulator which simulates the behavior of each vehicle at each time step, providing highest level of detail in the evolution of traffic. However, microscopic traffic simulators are subject to slow simulation speed [13]. Unlike SUMO, CityFlow uses multithreading to accelerate the simulation. Data structure and simulation algorithm are also optimized to further speedup of the process.

[^1]2.1.1 Road Network. Road network is the basic data structure in CityFlow. Road represents a directional road from one intersection to another intersection with road-specific properties. A road may contain multiple lanes. Each lane holds a Linked List of vehicles. Linked List supports fast insertion and searching of leading vehicles. Segments are small fragments of a lane. We design segments in order to efficiently find all vehicles within a certain range of the lane. This structure is crucial for fast lane change operation. Intersection is where roads intersects. An intersection contains several roadlinks. Each roadlink connects two roads of the intersection and can be controlled by traffic signals. A roadlink contains several lanelinks. Each lanelink represents a specific path from one lane of incoming road to one lane of outgoing road. Cross represents the cross point between two lanelinks. This structure is crucial for fast intersection logic.
2.1.2 Car Following Model. The car-following model is the core component CityFlow. It computes the desired speed of each vehicle at next step using information like traffic signal, leading vehicles, etc. and ensures that no collisions occur in the system. Currently, the car following model used in CityFlow is a modification of the model proposed by Stephen Krauß [4]. The key idea is that: the vehicle will drive as fast as possible subject to perfect safety regularization (e.g. being able to stop even if leading vehicle stops using maximum deceleration). Unlike SUMO [7], we use ballistic position update rule instead of Euler position update. Ballistic update yields more realistic dynamics for car-following models based on continuous dynamics especially for larger time-steps (e.g. 1 second) [8].

Basically, vehicles are subject to several speed constraints, maximum speed which meets all these constraints will be chosen. Currently, following constraints are considered:

- vehicle and driver's maximum acceleration
- road speed limit
- collision free following speed
- headway time following speed
- intersection related speed

Due to page limit, we only present the detail of collision free speed computation. It takes $v_{F}$ current speed of following vehicle, $v_{L}$ current speed of leading vehicle, $d_{F}$ maximum deceleration of following vehicle, $d_{L}$ maximum deceleration of leading vehicle, gap current gap between two vehicles, interval the length of each time step as parameters and compute the no-collision-speed $s$ by solving a quadratic equation using equation 1.

$$
\begin{aligned}
& c=\frac{v_{F} \cdot \text { interval }}{2}-\frac{v_{L}^{2}}{2 \cdot d_{L}}-\text { gap } \\
& a=\frac{1}{2 \cdot d_{F}} \\
& b=\frac{\text { interval }}{2} \\
& s=\frac{-b+\sqrt{b^{2}-4 \cdot a \cdot c}}{2 \cdot a}
\end{aligned}
$$

Intersection related speed is handled by intersection logic and is illustrated in the next section.
2.1.3 Intersection Logic. The behavior of vehicles in intersection is complex and it requires careful design to efficiently mimic real
world behavior [1,3]. Basically, vehicles in intersection should obey following two rules:

- fully stop at red signal, stop if possible at yellow signal
- yield to vehicles with higher priority (e.g. turning vehicles should yield straight-moving vehicles)

To avoid collisions at intersection, it is non-trivial to check if there are vehicles on the opposite lane. The simplest method is to use brute force search to find all vehicles within a certain range and check if they will collide within a certain time period. But this method is very time consuming. Instead, we precompute all the cross points between lanelinks in intersection. When a vehicle approaches the intersection, it will notify all cross points in the intersection about its arrival. The cross points is responsible for deciding which vehicle could pass and which vehicle should yield. The time complexity of our algorithm is $\mathcal{O}$ ( $N_{\text {crosspoints }}$ ). Due to page limit, we omit the detail of our algorithm.
2.1.4 Lane Change Model. Lane change model addresses two questions for a vehicle: when and how to change lane. Vehicles may change lanes when there are more free space on adjacent lanes or a lane change is required to follow its route. Notice that it is slow to traverse all vehicles in adjacent lanes. Instead, by maintaining the vehicle information in segments which are small fragments of each lane, we only need to search for related vehicles in adjacent segments in constant time (up to three segments for each lane), which largely reduce time complexity.

When a vehicle decides to change lane, it needs to find a way to notify other vehicles. Here we use a similar mechanism in SUMO. When a vehicle changes lane, the simulation engine will put a copy of it to its destination lane, called shadow vehicle. A shadow vehicle has the same function as a normal vehicle, and it can become the leader of other vehicles in the car following model. The vehicle and its shadow moves consistently, which is guaranteed by the simulation engine in the way that their speed constraints will be applied to each other. After the lane change finishes, the simulation engine will just remove the original vehicle and let its shadow vehicle replace it.

### 2.2 Python Interface

In order to support multi-agent reinforcement learning, we provide a python interface via pybind11 [2]. User can perform simulation step by step and get various kinds of information about current state, e.g. number of vehicles on lane, speed of vehicles. Besides, we provide interface to control the elements in simulator at each time step. Currently, users can control traffic signals and add vehicles on-the-fly. We plan to support more types of controlling functions such as vehicle behavior control and road property control in the future. Below is a sample usage of python interface.

Listing 1: usage of python interface

```
import engine
eng = engine.Engine(config_file)
phase = [...] # the traffic signal phase of
    each time step
for step in range(3600):
    eng.set_tl_phase("intersection_1_1",
        phase[step])
```

```
eng.next_step()
eng.get_current_time()
eng.get_lane_vehicle_count()
eng.get_lane_waiting_vehicle_count()
eng.get_lane_vehicles()
eng.get_vehicle_speed()
# do something
```


### 2.3 Frontend

We provide a web-based Graphic User Interface. User can check the replay output by the simulator. In order to support viewing large-scale simulation, we use WebGL-based library PixifS ${ }^{3}$ for fast rendering of vehicles and traffic signals. Figure 1 shows some screenshots of the GUI under several scenarios.

## 3 PERFORMANCE

### 3.1 Efficiency

We compare the performance between SUMO and CityFlow under different scenarios. The experiment runs on Intel(R) Xeon(R) CPU E5-2686 v4 @ 2.30GHz. As Figure 2 shows, CityFlow outperforms SUMO in all scenarios from small traffic to large traffic with single thread. The speedup is even more significant with more threads. We achieve about 25 times speedup on large scale $30 \times 30$ road networks with tens of thousands of vehicles using 8 threads, which is 72 steps of simulation per second. Besides, CityFlow shows better efficiency when retrieving information of the simulation via python interface. This is mainly because SUMO uses socket for interaction while CityFlow uses pybind11 for seamless C++ and python integration.

### 3.2 Effectiveness

We evaluate the effectiveness of CityFlow by comparing to SUMO because SUMO is already a widely-used traffic simulator and its effectiveness is acceptable by domain experts. We compare the average duration of vehicles (time for a vehicle to enter and leave the road network) under different traffic volume settings. As Table 1 shows, the difference is within reasonable range.

Table 1: Duration of vehicles under different traffic volume
| Vehicles/Hour | 100 | 200 | 300 | 400 | 500 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SUMO | 40.76 | 41.57 | 42.75 | 44.08 | 45.93 |
| CityFlow | 40.79 | 41.58 | 42.62 | 43.84 | 45.45 |
| Difference | 0.07\% | 0.04\% | 0.30\% | 0.54\% | 1.06\% |


## 4 DEMO DETAIL

We plan to demonstrate CityFlow in different traffic scenarios and show its capability to serve as reinforcement learning testbed.

The demo consists of following parts:

- Simulating traffic in various scenarios, from synthetic grid scenarios to real world scenarios, and from small road networks with dozens of vehicles to large scale networks with tens of thousands of vehicles.
[^2]![](https://cdn.mathpix.com/cropped/2d1c93e5-2d1e-4b2a-8415-9dc3c0941739-4.jpg?height=1162&width=1573&top_left_y=299&top_left_x=275)
Figure 1: Screenshot of CityFlow in different scenario

![](https://cdn.mathpix.com/cropped/2d1c93e5-2d1e-4b2a-8415-9dc3c0941739-4.jpg?height=458&width=831&top_left_y=1592&top_left_x=185)
Figure 2: Speedup of CityFlow compared to SUMO

- Show the effectiveness the car-following model, intersection logic and lane change behavior of the simulator.
- Show a complete reinforcement learning training episode of optimizing traffic signal plan. Participants can observe gradual improvement of traffic condition during the training.
- Demo participants can control cycle length, green ratio of traffic signal and change the volume of traffic and see instant feedback of how the traffic condition would change.

We have published a video on Youtube ${ }^{4}$, which demonstrate the expected effect. The project is under active development and we are likely to add other features (e.g. more map options, vehicle controls) and demonstrate more functions at the conference.

No special hardware is required since we are demonstrating a software project (learning platform). We will bring our laptop. It would be great if a monitor is provided.

## 5 SUMMARY

We propose CityFlow, an efficient, multi-agent reinforcement learning environment for large scale city traffic scenario. Researchers can use it as a testbed for traffic signal control problem and conduct research on urban mobility. We will demonstrate the usage and some results of RL-controlled traffic signal plan. Also, we are actively developing the project and plan to support more RL scenarios like dynamic vehicle routing, policy of reversible lane or limited lane as well as open source the project in the near future.

[^3]
## REFERENCES

[1] Martin Fellendorf and Peter Vortisch. 2010. Microscopic traffic flow simulator VISSIM. In Fundamentals of traffic simulation. Springer, 63-93.
[2] Wenzel Jakob, Jason Rhinelander, and Dean Moldovan. 2017. pybind11 - Seamless operability between C++11 and Python. https://github.com/pybind/pybind11.
[3] Daniel Krajzewicz and Jakob Erdmann. 2013. Road intersection model in SUMO. In 1st SUMO User Conference-SUMO, Vol. 21. 212-220.
[4] Stefan Krauß. 1998. Microscopic modeling of traffic flow: Investigation of collision free vehicle dynamics. Ph.D. Dissertation. Universitat zu Koln.
[5] Li Li, Yisheng Lv, and Fei-Yue Wang. 2016. Traffic signal timing via deep reinforcement learning. IEEE/CAA Journal of Automatica Sinica 3, 3 (2016), 247-254.
[6] Yuxi Li. 2017. Deep reinforcement learning: An overview. arXiv preprint arXiv:1701.07274 (2017).
[7] Pablo Alvarez Lopez, Michael Behrisch, Laura Bieker-Walz, Jakob Erdmann, YunPang Flötteröd, Robert Hilbrich, Leonhard Lücken, Johannes Rummel, Peter Wagner, and Evamarie Wießner. 2018. Microscopic Traffic Simulation using SUMO, In The 21st IEEE International Conference on Intelligent Transportation Systems. IEEE Intelligent Transportation Systems Conference (ITSC). https://elib. dlr.de/124092/
[8] Martin Treiber and Venkatesan Kanagaraj. 2015. Comparing numerical integration schemes for time-continuous car-following models. Physica A: Statistical Mechanics and its Applications 419 (2015), 183-195.
[9] Elise Van der Pol and Frans A Oliehoek. 2016. Coordinated deep reinforcement learners for traffic light control. Proceedings of Learning, Inference and Control of Multi-Agent Systems (at NIPS 2016) (2016).
[10] Hua Wei, Guanjie Zheng, Huaxiu Yao, and Zhenhui Li. 2018. IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control. In ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining (KDD). 2496-2505.
[11] Cathy Wu, Aboudy Kreidieh, Eugene Vinitsky, and Alexandre M Bayen. 2017. Emergent Behaviors in Mixed-Autonomy Traffic. In Conference on Robot Learning. 398-407.
[12] Zhe Xu, Zhixin Li, Qingwen Guan, Dingshui Zhang, Qiang Li, Junxiao Nan, Chunyang Liu, Wei Bian, and Jieping Ye. 2018. Large-Scale Order Dispatch in On-Demand Ride-Hailing Platforms: A Learning and Planning Approach. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining. ACM, 905-913.
[13] Derek Yin and Tony Qiu. 2011. Comparison of macroscopic and microscopic simulation models in modern roundabout analysis. Transportation Research Record: Journal of the Transportation Research Board 2265 (2011), 244-252.

[^0]:    *Corresponding author
    ${ }^{\dagger}$ Corresponding author

[^1]:    ${ }^{1}$ https://github.com/cityflow-project/CityFlow/
    ${ }^{2}$ https://gym.openai.com/

[^2]:    ${ }^{3}$ https://github.com/pixijs/pixi.js

[^3]:    ${ }^{4}$ https://youtu.be/qeE4hRmWONM

