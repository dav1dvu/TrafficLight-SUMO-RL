# Deep reinforcement learning-based longitudinal control strategy for automated vehicles at signalised intersections 

Pankaj Kumar ${ }^{\mathrm{a}, *}$, Aditya Mishra ${ }^{\mathrm{a}}$, Pranamesh Chakraborty ${ }^{\mathrm{a}}$, Subrahmanya Swamy Peruru ${ }^{\mathrm{b}}$<br>${ }^{a}$ Department of Civil Engineering, Indian Institute of Technology Kanpur, Kanpur-208016, U.P., India<br>${ }^{b}$ Department of Electrical Engineering Indian Institute of Technology Kanpur, Kanpur-208016, U.P., India


#### Abstract

Developing an autonomous vehicle control strategy for signalised intersections (SI) is one of the challenging tasks due to its inherently complex decision-making process. This study proposes a Deep Reinforcement Learning (DRL) based longitudinal vehicle control strategy at SI. A comprehensive reward function has been formulated with a particular focus on (i) distance headway-based efficiency reward, (ii) decision-making criteria during amber light, and (iii) asymmetric acceleration/ deceleration response, along with the traditional safety and comfort criteria. This reward function has been incorporated with two popular DRL algorithms, Deep Deterministic Policy Gradient (DDPG) and Soft-Actor Critic (SAC), which can handle the continuous action space of acceleration/deceleration. The proposed models have been trained on the combination of real-world leader vehicle (LV) trajectories and simulated trajectories generated using the Ornstein-Uhlenbeck (OU) process. The overall performance of the proposed models has been tested using Cumulative Distribution Function (CDF) plots and compared with the real-world trajectory data. The results show that the RL models successfully maintain lower distance headway (i.e., higher efficiency) and jerk compared to humandriven vehicles without compromising safety. Further, to assess the robustness of the proposed models, we evaluated the model performance on diverse safety-critical scenarios, in terms of car-following and traffic signal compliance. Both DDPG and SAC models successfully handled the critical scenarios, while the DDPG model showed smoother action profiles compared to the SAC model. Overall, the results confirm that DRL-based longitudinal vehicle control strategy at SI can help to improve traffic safety, efficiency, and comfort.


Keywords: Reinforcement Learning, signalised intersection, longitudinal vehicle control, distance headway

## 1. Introduction

Autonomous driving technology holds significant promise for enhancing road safety by minimising the crash risk (Gao et al., 2021). This can be primarily attributed to the uniform decision-making criteria in autonomous vehicles (AVs), unlike human behaviour, which has inherent stochasticity. Further, improved sensor technologies used in AVs for accurate sensing of the surrounding environment can reduce human perception errors. Traditionally, AV design has been based on developing decision-making criteria using sensor data information, where the backend models are primarily trained on human-driven vehicle data. However, studies have shown that human driving can be suboptimal (Hart et al., 2024). For example, while manoeuvring through a traffic intersection, human drivers primarily pay attention to safety (i.e., avoiding collisions) and urgency to reach the destination. While balancing these two criteria, human drivers often fail to consider other potential improvement regions, such as fuel efficiency. Therefore, training AV models using only human driving data limits their efficiency to the human performance level.
Reinforcement learning (RL) provides an alternate approach to model AV movement using a reward function-based strategy. In this approach, the model is trained with the objective of maximising rewards, instead of active supervision by human driving data. Therefore, it is evident that designing the reward function is one of the fundamental tasks

[^0]while creating an RL-based AV model. Several past studies have focused on developing Deep Reinforcement Learning (DRL) based vehicle movement models. This includes studies related to typical car-following (CF) behaviour in highways, lane-changing models, merging in on-ramps and diverging in off-ramps, unsignalised intersection manoeuvring, and roundabouts. A detailed, comprehensive review of DRL-based studies for vehicle manoeuvring is available in He et al. (2017); Zhou et al. (2019); Zhu et al. (2020); Guo et al. (2021); Okhrin et al. (2022); Yang et al. (2024); Hart et al. (2024). Although a significant number of studies have focused on various aspects of developing robust DRL models for car-following in highway scenarios, there has been limited attention on the development of DRL models for manoeuvring through signalised traffic intersections. This study attempts to fill the existing gaps in DRL-based research on longitudinal movement of an AV at signalised intersections (SI).
A typical through movement at a signalised traffic intersection consists of two major components: (a) traffic signal compliance and (b) safely following a leader vehicle (LV), if present. The objective here is to control the longitudinal movement of the ego vehicle (also known as an agent in terms of RL and as a Follower Vehicle (FV) in terms of CF behaviour). For through movement at a signalised traffic intersection, the agent's motion can be safely assumed to be controlled by its acceleration or deceleration, which is also known as the actions of the agent. When an LV is present, the agent's behaviour is similar to typical CF behaviour. Several past studies have focused on developing DRL-based CF behaviour. Here, one of the primary objectives of the ego vehicle is to balance between safety (avoiding collision with the LV) and efficiency (increasing the number of vehicles flowing freely on a unit length of the road). Typically, DRL-based CF models have incorporated the efficiency aspect by designing a reward function that encourages the ego vehicle to maintain a specific time-headway gap, obtained from real-world data (Zhu et al., 2020). However, the time headway value increases rapidly as the vehicle speed approaches zero, a common phenomenon at SI. This can be handled by designing the reward based on "desired distance headway", which has been used in traditional CF models (Treiber et al., 2000). Here, the desired distance headway is defined as a function of ego-vehicle speed, thereby allowing it to handle stop-and-go traffic too.
In addition to safely following the LV, the other objective of the ego-vehicle at SI is to comply with the traffic signal rules. While existing DRL-based studies at SI have extensively addressed this by designing a reward function for red and green lights (Li et al., 2020; Wegener et al., 2021; Yang et al., 2024), very few studies have extended it to incorporate amber light conditions too (Guo et al., 2021). However, it is imperative that developing decision-making criteria during the amber light is of utmost importance due to the inherent dilemma of whether to stop or go during the amber light. Therefore, it is critical that DRL-based studies handle ego-vehicle movement for amber light conditions, along with regular red and green lights.
Finally, existing DRL-based CF studies have not incorporated the asymmetric response behaviour while developing the reward function. In traditional CF literature, it has been well documented that the response of the ego vehicle to the stimuli is asymmetric (Treiber et al., 2000). This means that the response of drivers (in terms of the absolute value of acceleration and deceleration) is different for an increase in distance headway (DH) compared to a decrease in DH. This is primarily because the decrease in DH can lead to safety hazards, thereby requiring immediate attention of FV, unlike an increase in DH. Since human beings are the ultimate occupants of AVs, it is important that AVs are designed in a way that incorporates these kinds of typical CF behaviour.
Therefore, this study proposes a DRL-based vehicle movement model development with the following major contributions: (1) Developing a distance headway-based reward that can handle the stop-and-go behaviour of traffic movement at SI. (2) Developing a reward function for traffic light compliance, particularly focusing on decision-making criteria during the amber light. (3) Incorporating the asymmetric response of the ego-vehicle to stimuli, a critical aspect of human CF behaviour, through an appropriate reward function. (4) Evaluating the proposed DRL model on both real-world and simulated safety-critical scenarios, which can help to demonstrate the robustness and efficiency of the proposed model.
The structure of this paper is organised as follows. In Section 2, we review the existing studies and recent advancements related to deep learning and RL algorithms. Section 3 outlines the proposed framework, detailing the formulation of the state space, action set, and reward function used in our approach. Section 4 describes the specific DRL algorithm implemented in this paper. Section 5 provides the data used in this study, including the real-world and simulated trajectory datasets utilised for training and evaluation. Section 6 includes training results and a comprehensive analysis of the performance of the proposed method across different driving scenarios, using both real-world and simulated data. Finally, Section 7 summarises the findings and contributions of the paper and discusses potential directions for future research.

## 2. Related Works

This section provides a comprehensive review of existing literature on developing models for longitudinal driving of AV from the perspective of supervised deep learning and DRL-based studies. In recent years, the field of deep learning has grown tremendously, relying on supervised Deep Neural Networks (DNN) to process complex driving tasks from input data collected from human driving. Several researchers have applied such supervised imitation learning techniques for modelling longitudinal driving. For instance, Chong et al. (2011); Khodayari et al. (2012) used DNNs to predict the FV acceleration for given input as relative speed, intended speed, and gap. Additionally, recurrent neural networks (RNNs) have been utilised to capture temporal dependencies in longitudinal driving (Zhou et al., 2017; Wang et al., 2017). These supervised machine learning approaches have been shown to achieve smooth, adaptive acceleration and deceleration in longitudinal driving, however, this approach has certain limitations. These techniques typically require a large amount of high-quality naturalistic or simulated data to train the models effectively. Poor generalisation capabilities and network susceptibility to bias in decision-making, particularly when the datasets are small and limited driving scenarios that were not present in the training data. Additionally, these models primarily aim to emulate the human driver's output (acceleration/deceleration and spacing) by adjusting parameters to optimise acceleration and spacing, ensuring that the predicted actions align closely with those in the calibration dataset. To overcome these issues, deep reinforcement learning (DRL) has gained significant attention in the research community in recent years for modelling the ego vehicle action as an RL agent. Several studies have explored the potential of DRL in various aspects of automated driving. DRL models have been used to develop and train car-following models for highways and urban roads, including signalised and unsignalised intersections. For highways, existing studies aim to learn longitudinal control of ego vehicles by optimising acceleration and deceleration strategies in response to LVs. They formulate the reward function by incorporating key driving parameters, which include safety, efficiency, and comfort (Zhou et al., 2019; Zhu et al., 2020; Bai et al., 2022; Okhrin et al., 2022; Hart et al., 2024). Specifically, Time-To-Collision (TTC) has been used as a safety metric, while time headway and jerk have been considered as indicators of driving efficiency and comfort, respectively. Zhou et al. (2019) used a log-normal-based probability distribution curve to formulate the time headway-based efficiency reward function, where the distribution parameters were extracted from the study data. However, this approach has two limitations. First, although time headway-based rewards can work for highway conditions, they cannot be extrapolated to stop-and-go conditions, typically observed in urban roads. This is primarily because the time headway value increases rapidly when the vehicle speed approaches zero, thereby creating difficulties in comparing the time headway obtained from the DRL model with the desired time headway obtained based on study data. Further, the desired time headway is kept constant for all speed conditions and calculated directly from the study data, limiting its adaptability for diverse highway speed conditions. Since carfollowing is an integral part to consider for developing an RL agent in the SI, it is of utmost importance to develop the efficiency reward function to handle the stop-and-go traffic of SI too. Along with car-following behaviour, modelling a DRL agent's longitudinal movement in SI requires developing the reward function for traffic signal compliance. Limited studies have focused on developing DRL models for SIs. Most of such studies have focused on developing eco-driving strategies (i.e., improving fuel efficiency) to manoeuvre the traffic intersection. Wegener et al. (2021) and Li et al. (2022) developed DRL models for SI using the Twin Delayed Deep Deterministic Policy Gradient (TD3) model. Similarly, Bai et al. (2022) proposed a hybrid RL framework for learning the movement of connected and autonomous vehicles in SI. However, these TD3-based models used sparse reward functions for violating traffic signals and collision only, ignoring headway-based efficiency rewards. Further, all these studies used acceleration values obtained from car-following models (e.g. Intelligent Driver Model or Krauss car following model) directly as the desired action values, thereby limiting the RL model to learn the optimum action based on a trial-and-error strategy. On the other hand, Yang et al. (2024) proposed a DRL model for vehicle manoeuvre in SI, specifically developing a reward function for traffic signal compliance. However, their reward function considered green and amber signals equivalently, thereby ignoring the critical decision-making process involved with vehicle movement during the amber light. On the other hand, Guo et al. (2021) handled vehicle movement during amber light by comparing the ego vehicle speed with the desired speed obtained from the Krauss CF model (Guo et al., 2021). Overall, there is a need to develop RL models taking into consideration both efficiency and traffic signal compliance, with particular focus on the decision-making process during the amber light. Along with these limitations in DRL models for SI, as discussed above, there are also some other critical issues that have not been addressed in the literature. The majority of the existing studies have assumed that acceleration and
deceleration ranges are symmetric. The commonly used ranges for deceleration and acceleration are $-3 \mathrm{~m} / \mathrm{s}^{2}$ to $3 \mathrm{~m} / \mathrm{s}^{2}$ (Zhou et al., 2017; Zhu et al., 2020; Bai et al., 2022) and $-4 \mathrm{~m} / \mathrm{s}^{2}$ to $4 \mathrm{~m} / \mathrm{s}^{2}$ (Wu et al., 2019; Yang et al., 2024). We found only one study that explicitly considered asymmetric acceleration range $-5 \mathrm{~m} / \mathrm{s}^{2}$ to $2 \mathrm{~m} / \mathrm{s}^{2}$ (Hart et al., 2024). However, in real-world driving, acceleration and deceleration ranges are expected to be asymmetric in nature. For instance, the comfortable acceleration rate falls within the range of $0 \mathrm{~m} / \mathrm{s}^{2}$ to $2 \mathrm{~m} / \mathrm{s}^{2}$, while comfortable deceleration is around $-4 \mathrm{~m} / \mathrm{s}^{2}$ (Treiber et al., 2000). In a real driving scenario, drivers decelerate more aggressively to avoid collisions than they accelerate when the LV moves farther away. This imbalance is crucial for modelling realistic carfollowing behaviour, particularly in urban traffic (stop-and-go traffic) conditions. Furthermore, none of the existing studies take into account the asymmetric acceleration and deceleration capabilities by developing a suitable reward function that can help the RL agent to learn this behaviour.
Finally, while training the DRL models, the majority of the studies have used either real-world datasets such as NGSIM (U.D. of Transportation, 2009), HighD (Krajewski et al., 2018), pNEUMA (Barmpounakis \& Geroliminis, 2020) or synthetic driving simulation and driving cycle data (Wu et al., 2019; Qu et al., 2020; Guo et al., 2021; Wegener et al., 2021). Only a few studies have explored the integration of both real-world and simulated data for training the RL model (Li \& Okhrin, 2023; Hart et al., 2024) and none of them are focused on SI. The key limitation of the real-world dataset is the lack of safety-critical scenarios where maximum deceleration may be necessary. Therefore, relying solely on real-world data may lead to RL models that can perform poorly in risky situations. Along with training, the existing RL-based studies on SI have often overlooked testing the developed model for different safety-critical situations, such as the sudden harsh braking of LV or ego vehicle movement towards the end of green or amber phases. It is extremely important that the proposed models be tested for diverse safety-critical scenarios to ensure robustness of the models. These situations are critical in real-world driving, particularly for stop-and-go traffic at SI, which can significantly impact traffic safety and collision risk.
Overall, the proposed DRL model in this study attempts to fill in the existing research gaps by considering efficiency and traffic signal compliance simultaneously, along with asymmetric acceleration/deceleration response behaviour and finally training and testing the models on both real-world and simulated data to ensure the robustness of the model. In the next section, we discuss the details of the reward function of the proposed DRL model.

## 3. Proposed framework

This section presents the proposed RL-based vehicle control framework designed for navigating a signalised traffic intersection. The methodology is structured into three key components. Section 3.1 explains the representations of states, actions, and state update details. Section 3.2 discusses the reward function formulation, which serves as the guiding criterion for optimising the agent's learning process. Finally, Section 3.3 describes the implementation of action masking for collision avoidance.

### 3.1. States and action representation

The primary objective of this study is to control the agent (ego vehicle) during through movement while manoeuvring at SI, shown as the yellow vehicle in Fig. 1. When another vehicle is present in front of the ego vehicle, the ego vehicle is referred to as the follower vehicle (FV), while the vehicle ahead is termed as the leader vehicle (LV) (shown as blue vehicle in Fig. 1). The ego vehicle chooses action depending on the set of influencing factors, including the behaviour, presence of the LV, and the state of the traffic signal. These influencing factors are referred to as the state space, providing the agent with the necessary observations to make optimal driving decisions. Fig. 1 shows a pictorial representation of the state variables used in our proposed RL framework. The ego vehicle (FV) and the LV are represented as vehicle $n$ and $(n-1)$ respectively. The state variables used to represent the influence of the traffic signal are (1) Distance of ego vehicle from the stop line $\left(d_{t l}^{(t)}\right)$ and (2) Traffic light status (i.e., red/yellow/green) represented as TL. Additionally, when a LV is present, the state variables used to represent the influence of the LV are (1) Spacing between the LV and the FV denoted as $S_{n-1, n}^{(t)}$, (2) Speed of ego vehicle $v_{n}^{(t)}$, (3) relative velocity $\Delta v_{n-1, n}^{(t)}$ which represent the difference between the speed of LV and FV $\left(v_{n-1}^{(t)}-v_{n}^{(t)}\right)$. Overall, Eq. (1) represents the state vector at time step $t$. Based on these states at each time step ( $t$ ), the RL agent selects an action to optimise performance. The action space is continuous and consists of one-dimensional longitudinal acceleration/deceleration of the ego vehicle.

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-05.jpg?height=487&width=1467&top_left_y=377&top_left_x=297)
Fig. 1: Overview of state representation used in proposed RL framework

This action is defined by the range of possible accelerations $a^{(t)} \in\left[-a_{\text {min }}, a_{\text {max }}\right]$. where $a_{\text {min }}$ and $a_{\text {max }}$ represents the maximum allowable deceleration and acceleration limits respectively.
The selection of state and action variables in this study is inspired by previous RL studies, particularly in the context of car-following scenarios (Mnih et al., 2015; Zhou et al., 2019; Zhu et al., 2020; Hart et al., 2024) and traffic signal control (Guo et al., 2021; Yang et al., 2024).

$$
s^{(t)}=\left(v_{n}^{(t)}, \Delta v_{n-1, n}^{(t)}, S_{n-1, n}^{(t)}, d_{t l}^{(t)}, T L^{(t)}\right)
$$

State update
The state vector $s^{(t)}$ needs to be updated for each timestep based on the action taken by the agent and the information of LV. In this study, we have considered the agent, i.e. ego vehicle as a point mass. Consequently, its state is updated using point mass kinematics. At each time step $t$, the vehicle's speed and position are updated for the next time step using Eq. (2). This kinematic model has been widely used in vehicle-following (Treiber \& Kanagaraj, 2015) and RL studies (Mnih et al., 2015) due to its effectiveness in simulating realistic driving while maintaining computational efficiency.

$$
\begin{aligned}
v_{n}^{(t+1)} & =v_{n}^{(t)}+a_{n}^{(t)} \times \Delta T \\
\Delta v_{n-1, n}^{(t+1)} & =v_{n-1}^{(t+1)}-v_{n}^{(t+1)} \\
S_{n-1, n}^{(t+1)} & =S_{n-1, n}^{(t)}+\Delta v_{n-1, n}^{(t)} \times \Delta T \\
d_{t l}^{(t+1)} & =d_{t l}^{(t)}+v_{n}^{(t+1)} \times \Delta T+0.5 \times a_{n}^{(t+1)} \times(\Delta T)^{2} \\
T L^{(t+1)} & =\text { Traffic signal phasing }
\end{aligned}
$$

Where, $v_{n}^{(t)}$ and $v_{n}^{(t+1)}$ denote the ego vehicle's speed at time steps $t$ and $t+1$ respectively, while, $\Delta T$ is the interval between two consecutive simulation time steps, set as 0.04 sec in this study. The leader vehicle's speed $\left(v_{n-1}^{(t+1)}\right)$ is obtained directly from the data (real-world or simulated trajectory) at each time step. The details of the real world and simulated trajectory data is discussed later in Section 5. This ensures that the ego vehicle's response is based on LV trajectories. The initial state of the ego vehicle is directly taken from the real-world or simulated trajectory data to ensure that the ego vehicle starts from a realistic scenario. This prevents arbitrary or unrealistic initial conditions that might not reflect real driving behaviour. The environment simulates subsequent states of the ego vehicle, which is responsible for updating the vehicle's next states using the relations given in Eq. (2). The environment takes the current state as input, chooses an appropriate action (acceleration, deceleration), and then updates the state accordingly using the kinematic equations.

### 3.2. Rewards function formulation

The formulation of the reward function is the most important element of the RL-based vehicle control model, as it directly influences the agent's learning processes. It motivates the agent to take appropriate action for the given states
while discouraging undesirable actions. In the context of longitudinal vehicle control at SI, the vehicle response can be divided into two primary components: compliance with traffic signals and regular car-following behaviour. Traffic compliance involves obeying the traffic signal and speed limit rules. Along with this, the ego-vehicle also follows typical car-following behaviour when LV is present in front of the ego-vehicle. On the other hand, car-following behaviour represents how the FV (same as the ego vehicle) adjusts the movement based on the LV behaviour (Pipes, 1953; Gaizs, 1961; Treiber et al., 2000). Car-following involves three key driving objectives: safety, efficiency, and comfort. In the next section, we discuss the reward function design related to different objectives that the ego-vehicle tries to balance for compliance with traffic signal rules and following the LV.

## Compliance with traffic light regulations

The main objective of this reward function is to encourage the vehicle to make appropriate decisions (stop or go) during the amber phase while strictly enforcing stopping behaviour at a red light. The function must penalise unsafe or abrupt action, such as (a) trying to stop at the traffic light signal, which would be impossible even with maximum deceleration, or (b) attempting to cross when stopping is the safer choice.

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-06.jpg?height=729&width=1453&top_left_y=1017&top_left_x=315)
Fig. 2: Illustration of vehicle behaviour and penalty conditions when approaching to traffic light

Fig. 2 illustrates the key variables associated with the traffic signal compliance reward function, specifically the amber and red signal phases. Fig. 2 is divided into two parts: (a) amber light situation and (b) red light situation. Please note that no separate reward is required for green conditions because the ego vehicle is expected to continue with the same speed during green light conditions unless a leader vehicle is present. If LV is present, then it will lead to car-following-based rewards, which we will discuss in the next reward section.
In Fig. 2, the ego vehicle is represented using the yellow vehicle icon, and the blue line shows the stop line where the vehicle needs to stop during red light conditions. $D$ is the distance between the stop line and the end of the signal influence area (shown as a dotted line), representing the zone where the ego vehicle needs to take action based on the state of the traffic signal. $d_{t l}^{(t)}$ represents the distance of the ego vehicle from the stop line at time $t$, while $S S D^{(t)}$ denotes the stopping sight distance of the vehicle at time $t$. The ego vehicle needs to make a decision whether to stop or go based on the minimum distance required for the vehicle to come to a stop, denoted using $d_{t l}^{(t)}$, as shown in Eq. (2).

$$
S S D^{(t)}=v_{n}^{(t)} T_{r}+\frac{v_{n}^{(t)(2)}}{2 a_{\text {comf }}}
$$

where $v_{n}^{(t)}$ is the current speed, $T_{r}$ represent the reaction time, and $a_{\text {comf }}$ is the comfortable deceleration. The variable $X_{n}^{(t)}$ represents the difference between $d_{t l}^{(t)}$ and $S S D^{(t)}$ and determines whether the ego vehicle can safely stop or not during an amber light depending upon its sign, which can be positive or negative. When the traffic light turns to amber, the agent will first decide whether it can cross the intersection or needs to stop based on the value of $X_{n}^{(t)}$. When $X_{n}^{(t)} \leq 0$, the vehicle cannot stop before the stop line even when applying maximum comfortable deceleration. In this case, if the agent decelerates, it will incur a penalty as defined in Eq. (4). On the other hand, when $X_{n}^{(t)}>0$, it indicates that $d_{t l}^{(t)}$ is greater than $S S D$, meaning the vehicle has enough room to stop safely. Therefore, in this scenario, we place a standing virtual vehicle of zero length at the stop line, which can be removed when the traffic signal turns green. This allows us to model the deceleration behaviour of an ego vehicle similar to a stalled LV instead of separately creating a reward function specific to stop at a traffic light. In traditional CF literature and RL-based signal rewards (Gao et al., 2021), a similar assumption of simulating a red light by a standing virtual vehicle has been used (Treiber \& Kesting, 2013).
The amber light decision-making process has been expanded upon in the red light scenario. When the traffic light turns red, a stalled virtual vehicle of zero length is placed at the signal stop line, which will be removed when the signal light turns green. The reward to handle the interaction between the stalled LV and the ego-vehicle (also popularly called the follower vehicle (FV) in car-following literature) will be discussed later during the efficiency rewards formulation. The overall reward function to handle the traffic signal compliance for the ego-vehicle is given by Eq. (4). Please note that $f_{E f f}$ is the reward for efficiency which be discussed later.

$$
f_{\text {Signal }}^{(t)}= \begin{cases}\left(\frac{d_{t l}^{(t)}}{S S D^{(t)}}\right)^{2}-1 & \mathrm{TL}^{(t)}=\text { amber }, X \leq 0, a<0, L V_{p o s}>\text { Stopping line } \\ f_{E f f}^{(t)} & \mathrm{TL}^{(t)}=\text { amber }, X>0, \text { Place virtual vehicle of zero speed at stopping line } \\ f_{E f f}^{(t)} & \mathrm{TL}^{(t)}=\text { red }, \text { Place virtual vehicle of zero speed at stopping line }\end{cases}
$$

The denominator in Eq. (4), $S S D$, has been used to normalise the reward range so that the different rewards can be combined easily using appropriate weights. To encourage greater sensitivity to smaller instantaneous $d_{t l}^{(t)}$ values, which are more desirable, an exponent of 2 is applied.

Ensuring safety
One of the primary requirements of the ego vehicle during through movement at a traffic intersection is to maintain safety, i.e., not collide with the leader vehicle, irrespective of the actions of the LV. The TTC index has been widely used in traffic safety-related studies to evaluate rear-end collision risk (Li et al. (2020)). TTC is defined as the time taken by the following ego vehicle to collide with the LV if neither of them changes their current driving state (i.e., speed or lane). It has also been widely used to model safety criteria for following vehicles in past RL-based carfollowing models (Zhou et al., 2019; Zhu et al., 2020; Li et al., 2020; Guo et al., 2021; Yang et al., 2024). A smaller TTC value indicates higher collision risk, i.e., TTC and collision risk are inversely related. To mitigate this risk, the ego vehicle adjusts the acceleration or deceleration accordingly. Mathematically, TTC is computed using the following relation:

$$
T T C^{(t)}=-\frac{S_{n-1, n}^{(t)}}{\Delta v_{n-1, n}^{(t)}}
$$

Please note, throughout this study, the agent (FV) has been taken as a point mass, and hence, the length of the vehicle is not considered. However, the methodology can be easily extended to include the vehicle length for computation whenever necessary. $S_{n-1, n}^{(t)}$ denotes the distance between LV and FV while, $\Delta v_{n-1, n}^{(t)}$ represents relative speed shown in Fig. 1. When the relative speed is negative (i.e., the FV moves at a lower speed than the LV), then there is no chance of rear-end collision. Therefore, the situation of concern arises when the relative speed or TTC is positive. Vogel (2003) has reported that the TTC threshold can vary from 1.5 sec to 5 sec . In this study, 4 sec has been considered as the TTC threshold similar to Yang et al. (2024). Accordingly, the ego vehicle is penalised when the TTC is less than the TTC threshold. The corresponding reward function is given by Eq. (6). This reward function has also been used in previous RL-based CF models for evaluating TTC-based safety criteria (Zhou et al., 2019; Zhu et al., 2020; Yang et al., 2024).

$$
f_{\mathrm{TTC}}^{(t)}= \begin{cases}\left(\frac{T T C^{(t)}}{T T C_{\mathrm{treshold}}}\right)^{2}-1 & \text { if } 0 \leq T T C^{(t)}<T T C_{\mathrm{threshold}} \\ 0 & \text { otherwise }\end{cases}
$$

As it can be seen from Eq. (5), when $T T C^{(t)}$ is less than $T T C_{\text {threshold }}, f_{T T C}^{(t)}$ will be negative, resulting in the reduction of the overall reward. The lesser the TTC value, the more negative the reward will be. If TTC approaches zero, the $f_{T T C}^{(t)}$ will be the maximum penalty value, -1, therefore heavily penalising the near-crash situations.
Despite using the penalty function to avoid low TTC, the RL model's action can still lead to a collision, particularly at the initial stages of model training. Since the collision is the worst scenario for any vehicle and must be avoided at any cost, therefore, a significantly large penalty should be given whenever a collision occurs. This can help the RL model to understand how critical it is to avoid a collision. Accordingly, a penalty term of -50 has been used in the event of a collision. It can be noted that the range of the rewards/penalties for all other criteria used in this study ranges between +1 and -1. Accordingly, the value of -50 is chosen for collision. To justify the importance of collision avoidance, the reward is shown in Eq. (7). Previous RL models have also chosen similar large penalty values for collision scenarios. The value 50 was chosen in this study after iterating with different weight values for different rewards. Additionally, the episode is terminated when a collision occurs.

$$
f_{\mathrm{Col}}^{(t)}= \begin{cases}-50 & \text { if collision occurs } \\ 0 & \text { otherwise }\end{cases}
$$

## Distance headway

The TTC reward penalises low TTC values, encouraging the vehicle to keep a larger headway. This can lead to a situation where the FV (i.e., the agent) maintains a very large headway with the LV, which reduces the number of vehicles in the unit length of the road, therefore impacting the efficient usage of road space. Therefore, a balance needs to be maintained between safety and efficiency conditions.
Traffic movement efficiency can be increased by reducing the gap between individual vehicles, thereby incorporating more vehicle movement per unit of time or distance. The gap between the LV and the FV can be defined using two different terms: time headway and distance headway (DH) (also referred to as space headway). Time headway is defined as the time difference between the LV and the FV when they cross a specific point, while DH is defined as the distance between the LV and the FV at any given point. These two terms are the basic microscopic variables of traffic flow theory. Previous RL studies have used time headway-based reward function for handling traffic movement efficiency both on highways (Zhou et al., 2019; Zhu et al., 2020; Okhrin et al., 2022; Hart et al., 2024), and in urban conditions (Guo et al., 2021; Yang et al., 2024). However, as highlighted in Section 2, time headway is not suitable in urban scenarios where stop-and-go movement is observed. Therefore, in this study, we have proposed a distance headway-based reward for efficiency.
Although autonomous vehicles can be modelled to maintain a DH that is "just" adequate enough to avoid collision (thereby increasing traffic efficiency). However, it can lead to situations where the headway is too close for the human passengers to feel comfortable. It has been well documented in traditional CF literature that human drivers prefer to maintain a "safe" DH, which is directly proportional to their speed (Treiber et al., 2000; Pipes, 1953). While modelling RL-based autonomous vehicles, it is important to maintain this safe DH since humans will be the final users of the AV. Treiber et al. (Treiber et al., 2000) incorporated this by introducing the concept of desired minimum gap $S^{*}$ defined as shown in Eq. (8).

$$
S^{*(t)}=S_{0}+v_{n}^{(t)} T
$$

where, $S_{0}$ is the bumper-to-bumper distance in standing traffic, $T$ is the safe time headway, and $v_{n}^{(t)}$ denotes the vehicle's current velocity. Eq. (8) implies that the desired minimum gap is directly proportional to the follower vehicle's speed. Using the concept of the desired minimum gap $S^{*}$, we have formulated our reward function as the probability density function (pdf) of a log-normal distribution as shown in Fig. 3, with the mode, i.e., the peak of the distribution occurring at $S^{*}$. This is similar to the reward function used by Zhu et al. (Zhu et al., 2020), where pdf with time headway was used, and the parameters of the distribution were determined from the study data itself. In our study, we used the parameters required for defining the peak $S^{*}$ (i.e., $s_{0}$ and $T$ ) from the study (Treiber et al., 2000)
by using Eq. (8). We did not use the calibration parameters from our study data since the real-world dataset used in this study, which will be explained in Section 5, is not a significantly large dataset to empirically determine the best parameter values. In future, a larger real-world dataset can be used to determine the best parameters empirically. The pdf of the log-normal distribution used for the reward function is shown in Eq. (9). It can be noted that selecting a lognormal distribution, which is a right-skewed distribution, as a reward function helps in producing a behaviour where a steeper decrement of reward values occurs at the left of the peak (lower gap than $S^{*}$ ) compared to the right side (higher gap than $S^{*}$ ). Studies have shown that humans are more hesitant to keep a lower gap with the LV than their "safe gap" since this leads to safety-critical issues (Treiber et al., 2000). Also, $S^{*}$ is defined as the desired minimum gap and hence, conditions where $S<S^{*}$ should ideally be avoided. The right-skewness of the log-normal reward function helps us to make our RL model understand that keeping a lower gap than $S^{*}$ is worse compared to keeping a higher gap than $S^{*}$.
However, the reward function $f_{\text {Eff }}^{(t)}$ suffers from one drawback. The peak value of the pdf is dependent on $S^{*}$, which in turn is dependent on the current speed of $\mathrm{FV}\left(v_{n}^{(t)}\right)$. Therefore, the maximum reward that the FV can obtain even while maintaining the desired distance headway varies for different $v_{n}^{(t)}$ as shown in Fig. 4. To handle this issue and to keep the range of reward values of efficiency similar to that of safety, traffic signal, etc., we have normalized the $f_{\text {Eff }}^{(t)}$, as shown in Eq. (10). This allows the RL model to get maximum efficiency reward, +1 , for keeping the distance headway equal to $S^{*}$, irrespective of the value of $v_{n}^{(t)}$.

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-09.jpg?height=466&width=1604&top_left_y=1160&top_left_x=233)
Fig. 3: Probability density function (pdf) of a log-normal distribution

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-09.jpg?height=471&width=1601&top_left_y=1791&top_left_x=235)
Fig. 4: Reward function for distance headway using a lognormal distribution

The probability density function of the log-normal distribution is as follows:

$$
f_{\mathrm{LN}\left(S^{(t)} \mid \mu, \sigma\right)}^{(t)}=\frac{1}{S^{(t)} \sigma \sqrt{2 \mu}} \exp \left(-\frac{\left(\ln \left(S^{(t)}\right)-\mu^{2}\right.}{2 \sigma^{2}}\right) ; S^{(t)}>0
$$

with $\mu=\ln \left(S^{*(t)}\right)+\sigma^{2}, \sigma=1$. Our final DH reward function is given as follows:

$$
f_{E f f}^{(t)}=\frac{f_{\mathrm{LN}\left(S^{(t)} \mid \mu, \sigma\right)}}{f_{\mathrm{LN}\left(S^{*(t)} \mid \mu, \sigma\right)}} ; f_{\mathrm{LN}\left(S^{*(t)} \mid \mu, \sigma\right)}>0
$$

where $\mu$ and $\sigma$ denote the mean and standard deviation of the log-normal distribution. $S$ is the DH. $f_{\mathrm{LN}\left(S^{*(t)} \mid \mu, \sigma\right)}$ is employed to normalise the absolute value of each reward component to the interval $[0,1]$. The $f_{\mathrm{LN}\left(S^{*(t)} \mid \mu, \sigma\right)}$ is calculated by substituting $S=S^{*}$ in Eq. (9).

## Driving comfort

Ensuring passenger comfort while the vehicle is in motion is a key consideration, particularly in scenarios involving stop-and-go traffic typically observed at SI. Jerk and acceleration are widely recognised indicators of ride comfort and are commonly used to assess how smoothly a vehicle operates. De Winkel et al. (2023) has identified a strong linear correlation between jerk and perceived ride quality. This is likely because higher jerk values tend to occur over shorter durations, meaning that abrupt changes in motion thereby minimise discomfort for passengers. This study also showed that higher fluctuations of acceleration and higher values of jerk are the factors that should be reduced to make driving smoother and more pleasant. Based on these, both acceleration and jerk have been added to the formulation of the reward function for comfort driving. Similar to the study used by Yang et al. (2024), we have used a reward function that considers both jerk and acceleration. However, existing RL-based CF studies have used the maximum absolute value of deceleration, the same as that of maximum acceleration. For example, the range of acceleration values used in Zhou et al. (2019); Yang et al. (2024) was [-4,4], whereas in Zhu et al. (2020) the range was [-3, +3], respectively. On the other hand, one important property of CF behaviour is the asymmetric response to the stimuli (Treiber et al., 2000). This means that the driver's response (in terms of absolute value of acceleration and deceleration) to DH decrements is larger compared to increments in DH. This is primarily because the decrease in DH leads to safety hazards where drivers need to immediately respond to such changes, unlike an increase in DH. To incorporate this typical CF behaviour, we used the range of acceleration to be [-4, +2], and the corresponding reward function (in terms of penalty) for large acceleration values is given by Eq. (11) and shown in Fig. 5(a). It can be easily seen that a larger penalty is given for accelerating the ego vehicle compared to deceleration, thereby encouraging the vehicle to have smoother acceleration profiles and avoiding unnecessary large acceleration (and deceleration values). Along with $f_{\text {Acc }}^{(t)}$, the $f_{\text {Jerk }}^{(t)}$ handles the comfort of the passenger by imposing a penalty on high jerk values of a jerk, shown in Fig. 5(b). This equation is similar to the jerk reward used in other RL-based CF studies (Yang et al., 2024). As it can be seen from Eq. (11) and Eq. (12), both $f_{\text {Acc }}^{(t)}$ and $f_{\text {Jerk }}^{(t)}$ lies between [-1, 0].

$$
\begin{gathered}
f_{\mathrm{Acc}}^{(t)}=- \begin{cases}\left(\frac{\text { action }}{a_{\min }}\right)^{1 / 2} & \text { if action } \leq 0 \\
\left(\frac{\text { action }}{a_{\max }}\right)^{1 / 2} & \text { otherwise }\end{cases} \\
f_{\text {Jerk }}^{(t)}=-\left[\frac{\left|j^{(t)}\right|}{\frac{a_{\max }-a_{\min }}{\Delta T}}\right]^{\frac{1}{4}} \\
f_{\text {Comfort }}=f_{\text {Acc }}^{(t)}+f_{\text {Jerk }}^{(t)}
\end{gathered}
$$

Here $j, a_{\text {min }}, a_{\text {max }}$ and $\Delta T$ denote the jerk, specified maximum deceleration limit $\left(-4 m / s^{2}\right)$, acceleration limit $\left(2 m / s^{2}\right)$ and time step respectively. In Eq. (13), $\frac{a_{\text {max }}-a_{\text {min }}}{\Delta T}$ is used to normalise the absolute value of each reward component.

## Maintaining desired speed

Along with compliance with traffic rules, the ego vehicle (i.e., agent) also needs to maintain the speed limit. Therefore, a penalty is imposed when the ego vehicle crosses the predefined speed limit. The reward function for maintaining the desired speed is given by Eq. (14). As shown in Eq. (14), the penalty increases as the difference between the vehicle's speed and the speed limit becomes larger. This discourages excessive speeding by imposing a stricter penalty for higher deviations, ensuring that the ego vehicle adheres to speed regulations and maintains safe driving behaviour. The denominator in Eq. (14) is used to normalise the absolute value of the reward term.

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-11.jpg?height=496&width=1464&top_left_y=379&top_left_x=306)
Fig. 5: Visualisation of reward function for (a) action and (b) jerk in comfortable driving

$$
f_{\text {Speed }}^{(t)}= \begin{cases}-\left(\frac{v_{n}^{(t)}-v_{\text {limit }}}{v_{\text {limit }}}\right)^{2} & \text { if } v_{n}^{(t)}>v_{\text {limit }} \\ 0 & \text { otherwise }\end{cases}
$$

The overall reward function at every simulation time step is formulated as the weighted aggregate of all defined reward components. These components include safety, efficiency, comfort, and compliance with traffic signals and speed limits. The mathematical form of the reward function is expressed as follows:

$$
R^{(t)}= \begin{cases}w_{1} f_{\text {Signal }}^{(t)}+w_{2} f_{\text {TTC }}^{(t)}+w_{3} f_{\text {Eff }}^{(t)}+w_{4} f_{\text {Acc }}^{(t)}+w_{5} f_{\text {Jerk }}^{(t)}+w_{6} f_{\text {Speed }}^{(t)} & \text { if } S>0 \\ w_{7} f_{\text {Col }}^{(t)} & \text { otherwise. }\end{cases}
$$

Where $w_{1}, w_{2}, w_{3}, w_{4}, w_{5}, w_{6}$, and $w_{7}$ are the coefficients of each reward function that determine the relative importance of each reward component. Table 1 lists the chosen value of these coefficients.

### 3.3. Collision avoidance strategy

The TTC reward is designed to penalise scenarios where TTC values are low, indicating potential danger. Even after converging the training process with TTC-based rewards, the agent may still take actions that result in unsafe conditions or collisions. In the context of autonomous vehicles, it is extremely important to avoid such critical or hazardous situations. To address this issue, this study includes the utilisation of a kinematic-based collision avoidance strategy similar to (Zhou et al., 2019; Zhu et al., 2020; Guo et al., 2021; Yang et al., 2024). This approach comprises calculating a minimum safe distance $\left(d_{\text {safe }}\right)$ using Eq. (16), which is the sum of the distance travelled by the FV (i.e., agent) during the driver's reaction time $T_{r}$ and braking distance required for the FV to stop under maximum deceleration. Then we check whether the agent action will lead to a distance less than $d_{\text {safe }}^{(t)}$. If the projected distance falls below the required safe distance $\left(d_{\text {safe }}^{(t)}\right)$, a predefined safe deceleration $a_{\text {min }}$ is applied irrespective of the action given by the agent, to prevent potential collision. The safe distance $d_{\text {safe }}^{(t)}$ is the minimum spacing needed to avoid a collision when the leading vehicle suddenly applies emergency braking while the following vehicle decelerates at its maximum capacity. This distance is calculated as the sum of the reaction and braking distance, as formulated in Eq. (16).

$$
\begin{gathered}
d_{\text {safe }}^{(t)}=v_{n}^{(t)} T_{r}+\frac{v_{n}^{2(t)}-v_{n-1}^{2(t)}}{2 a_{\text {min }}} \\
a^{(t)}= \begin{cases}a_{\text {min }} & \text { if } S_{n, n-1}^{(t)}<d_{\text {safe }}^{(t)} \\
\text { model's output } & \text { otherwise. }\end{cases}
\end{gathered}
$$

Here, $T_{r}$ is the reaction time of FV, and $a_{\text {min }}, a_{\text {max }}$ denote maximum deceleration and acceleration. The chosen value of $T_{r}, a_{\text {min }}$, and $a_{\text {max }}$ are provided in Table 1. Next, we discuss the details of the RL framework used in this study to train the model based on the reward functions formulated and described above.

Table 1: Hyperparameters utilised for configuring the input states and defining the reward function.
| Symbol | Description | Value |
| :--- | :--- | :--- |
| $a_{\text {max }}$ | Maximum acceleration | $2 \mathrm{~m} / \mathrm{s}^{2}$ |
| $a_{\text {min }}$ | Maximum deceleration | $-4 \mathrm{~m} / \mathrm{s}^{2}$ |
| $a_{\text {comf }}$ | Comfortable deceleration | $-2 \mathrm{~m} / \mathrm{s}^{2}$ |
| $v_{\text {des }}$ | Desired speed | 15 m/s |
| $v_{\text {limit }}$ | Speed limit | 15 m/s |
| $S_{0}$ | Bumper-to-bumper distance in standing traffic | 2 m |
| $T$ | Safe time headway | 1.5 s |
| $T_{r}$ | Reaction time of ego vehicle | 1.5 s |
| $\Delta t$ | Time interval between two consecutive simulation | 0.04 s |
| $w_{1}$ | Weight factor for maintaining the traffic signal | 1 |
| $w_{2}$ | Weight factor for maintaining the safety | 1.5 |
| $w_{3}$ | Weight factor for maintaining the desired gap | 1.5 |
| $w_{4}$ | Weight factor for maintaining the acceleration | 0.3 |
| $w_{5}$ | Weight factor for maintaining the jerk | 2 |
| $w_{6}$ | Weight factor for maintaining the desired speed | 2 |
| $w_{7}$ | Weight factor for maintaining the collision | 50 |


## 4. Reinforcement learning algorithm

RL is a framework for decision-making where the agent interacts with the environment to learn policy through trial and error to maximise cumulative rewards over time (Bellman, 1957). The agent follows a policy (maps states to actions) that determines action based on a given state and continuously refines it iteratively using value-based, policy-based, or hybrid approaches. Popular value-based RL algorithms include Q-learning (Watkins \& Dayan, 1992), Deep Q-Network (DQN) (Mnih, 2013), State-Action-Reward-State-Action (SARSA) (Rummery \& Niranjan, 1994), and temporal difference (TD) (Sutton \& Barto, 2018), which estimate the value function to derive the optimal policy. These methods work well for situations with distinct action spaces since they leverage prior experiences to improve decision-making. However, the downside of this approach is that it struggles with high-dimensional and continuous action spaces due to value function approximation. On the other hand, policy-based methods such as REINFORCE (Williams, 1992) and Proximal Policy Optimisation (PPO) (Schulman et al., 2017) directly optimise the policy by updating parameters based on performance. These methods are well-suited for continuous action spaces but can be sensitive to hyperparameter tuning and may exhibit high variance in policy updates. To address the limitations of both value-based and policy-based methods, researchers have combined these approaches. Among the most commonly used RL algorithms for continuous control tasks are Deep Deterministic Policy Gradient (DDPG) (Lillicrap et al., 2015) and Soft-Actor-Critic (SAC) (Haarnoja et al., 2018). In this paper, we have used DDPG and SAC algorithms to control vehicle movement at SI, the details of which are discussed in the following section.

### 4.1. Deep Deterministic Policy Gradient (DDPG)

DDPG (Lillicrap et al., 2015) is an off-policy, model-free, and Actor-critic algorithm that combines the concepts of DQN (Mnih et al., 2015) and Deterministic Policy Gradient (DPG). The DQN is a value-based method that combines Q-learning with neural networks with target and evaluation models for function approximation. The DQN model has shown the potential to deal with high-dimensional observation spaces. It outputs an action for which we obtain the maximum possible Q-value. When dealing with large state spaces, constructing and following the Q-table would not be feasible. This is when neural networks come in handy. As input, the neural network receives the state and action pair $\left(s^{(t)}, a^{(t)}\right)$, and provides the Q-value $Q\left(s^{(t)}, a^{(t)}\right)$ as output. The convergence and stability problems frequently arise when applying RL to address complicated problems because of the correlation between successive states. DQN has the potential to provide a solution to these challenges. On the other hand, the DQN algorithm is only capable of producing discrete actions and, therefore, is not appropriate for continuous actions, such as vehicle movement control
problems.
The DPG builds on Policy Gradient (PG) (Williams, 1992) and the Actor-Critic framework (Konda \& Tsitsiklis, 1999) to improve continuous action space. PG directly optimises the policy by maximising expected cumulative rewards. The actor-critic approach combines policy-based (actor) and value-based (critic) learning, where the actor selects actions, and the critic evaluates them using the value function. The actor then modifies its policy based on the critic's feedback, improving action selection over time. Both DPG and actor-critic consist of two key components: a critic that updates the value function, while the actor adjusts the policy accordingly. Our current study adopted the DDPG learning algorithm with the proposed reward function, discussed in Section 3.2. The details of the hyperparameters of the DDPG model used in this study are mentioned in Table 2.

```
Algorithm 1 Deep Deterministic Policy Gradient (DDPG) Algorithm
    Initialize critic network \(Q_{\theta}\left(s^{(t)}, a^{(t)}\right)\) and actor-network \(\pi_{\phi}\left(s^{(t)}\right)\) with parameters \(\theta\) and \(\phi\)
    Initialize target networks \(Q_{\bar{\theta}}\) and \(\pi_{\bar{\phi}}\) with weights \(\bar{\theta} \leftarrow \theta, \bar{\phi} \leftarrow \phi\)
    Initialize empty replay buffer \(R\)
    for each episode from 1 to \(N\) do
        Reset exploration noise \(\epsilon\)
        Initialize state \(\left(s_{0}^{(t)}\right)=\left(v_{n}^{(t)}, \Delta v_{n-1, n}^{(t)}, S_{n-1, n}^{(t)}, d_{t l}^{(t)}, T L^{(t)}\right)\)
        for each timestamp \(t=1\) to \(T\) do
            Select action: \(a^{(t)}=\pi_{\phi}\left(a^{(t)} \mid s^{(t)}\right)+\epsilon^{(t)}\)
            Execute action \(a^{(t)}\), observed reward \(r^{(t)}\), and next state \(s^{(t+1)}\)
            Store transition tuple \(\left(s^{(t)}, a^{(t)}, r^{(t)}, s^{(t+1)}\right)\) in \(R\)
            Sample batch from \(R\)
            Compute target value: \(y^{(t)}=r^{(t)}+\gamma Q_{\bar{\theta}}\left(s^{(t+1)}, \pi_{\bar{\phi}}\left(s^{(t+1)}\right)\right)\)
            Update critic via MSE loss: \(L=\frac{1}{N} \sum_{i}\left(y_{i}^{(t)}-Q_{\theta}\left(s_{i}^{(t)}, a_{i}^{(t)}\right)\right)^{2}\)
            Update actor using policy gradient: \(\left.\left.\nabla_{\phi} J \approx \frac{1}{N} \sum_{i=1}^{N} \nabla_{a} Q_{\theta}\left(s^{(t)}, a^{(t)}\right)\right|_{s=s_{i}^{(t)}, a=\pi_{\phi}\left(s_{i}^{(t)}\right)} \nabla_{\phi} \pi_{\phi}\left(s^{(t)}\right)\right|_{s=s_{i}^{(t)}}\)
            Soft-update target networks:
            \(\bar{\phi} \leftarrow \tau \phi+(1-\tau) \bar{\phi}\)
            \(\bar{\theta} \leftarrow \tau \theta+(1-\tau) \bar{\theta}\)
        end for
    end for
```

Table 2: Hyperparameters utilised in the DDPG algorithm

| Symbol | Description | Value |
| :--- | :--- | :--- |
| $L R_{A}$ | Actor learning rate (ADAM optimiser) | 0.001 |
| $L R_{C}$ | Critic learning rate (ADAM optimiser) | 0.0015 |
| $\gamma$ | Discount factor for future reward calculation | 0.99 |
| $\operatorname{var}_{a}$ | Initial variance of actions for exploration | 3 |
| $\lambda$ | Rate of variance reduction for exploration | 0.0005 |
| B | Mini-batch size | 256 |
| $\tau$ | Soft update rate for target networks | 0.001 |
| $R$ | Capacity of the replay memory buffer | 150000 |
| $N_{l}$ | No. of layers in actor and critic networks | 3 |
| $N_{h l}$ | No. of neurons in the hidden layers of actor and critic networks | 30 |

### 4.2. Soft-Actor-Critic (SAC)

SAC is an off-policy RL algorithm that combines policy optimisation with entropy regularisation to enhance exploration (Haarnoja et al., 2018). It optimised both expected long-term rewards and policy entropy, promoting a balance
between exploration and exploitation. The optimal policy $\pi^{*}$ is derived by resolving:

$$
\pi^{*}=\arg \max _{\pi} \sum_{t} \mathbb{E}_{\left(s^{(t)}, a^{(t)}\right) \sim \rho_{\pi}}\left[r^{(t)}+\alpha H\left(\pi\left(\cdot \mid s^{(t)}\right)\right)\right]
$$

were $\rho_{\pi}$ denotes the state-action distribution, $r^{(t)}$ is the reward, and $H$ represents the entropy. The entropy term computes as $H\left(\pi\left(\cdot \mid s^{(t)}\right)\right)=\log \left(\pi_{\phi}\left(a^{(t)} \mid s^{(t)}\right)\right)$. The temperature parameter $\alpha$ adjusts the entropy weight. A higher $\alpha$ encourages broader exploration by increasing entropy, leading to more diverse actions, while a lower $\alpha$ results in more deterministic behaviour, balancing exploration and exploitation. To improve stability and reduce overestimation, the method employs two soft Q-functions, denoted as $Q_{\theta}$, for evaluating the policy. Each parameter $\theta$ is updated separately by minimising the soft Bellman residual using stochastic gradient descent, as expressed in Eq. (19).

$$
\begin{aligned}
\hat{Q}\left(s^{(t)}, a^{(t)}\right) & =r^{(t)}+\gamma \mathbb{E}_{s^{(t+1)} \sim \rho_{\pi_{s}}}\left[V_{\bar{\theta}}\left(s^{(t+1)}\right)\right] \\
V\left(s^{(t)}\right) & =\mathbb{E}_{a^{(t)} \sim \pi}\left[Q\left(s^{(t)}, a^{(t)}\right)-\alpha \log \pi\left(a^{(t)} \mid s^{(t)}\right)\right] \\
J_{Q}(\theta) & =\mathbb{E}_{\left(s^{(t)}, a^{(t)}\right) \sim R}\left[\frac{1}{2}\left(Q_{\theta}\left(s^{(t)}, a^{(t)}\right)-\hat{Q}\left(s^{(t)}, a^{(t)}\right)\right)^{2}\right]
\end{aligned}
$$

were, $R$ denotes the replay buffer, $V_{\theta}$ is the estimated value function, and $\gamma$ is the discount factor. SAC reduces the risk of overoptimistic value estimates by taking the minimum of the two Q-value estimates $Q_{\theta}\left(s^{(t)}, a^{(t)}\right)$, promoting greater stability and reliability in policy learning (Haarnoja et al., 2018). The policy improvement is achieved by updating the policy parameters through minimising the expected Kullback-Leibler (KL) divergence while leveraging the reparameterization trick to facilitate efficient optimisation. This enables more efficient gradient computation, and the associated objective function is given in Eq. (20).

$$
J_{\pi}(\phi)=\mathbb{E}_{s^{(t)} \sim R}\left[\mathbb{E}_{a^{(t)} \sim \pi_{\phi}}\left[\alpha \log \pi_{\phi}\left(a^{(t)} \mid s^{(t)}\right)-Q_{\theta}\left(s^{(t)}, a^{(t)}\right)\right]\right]
$$

Choosing an appropriate value of $\alpha$ is very difficult as the desired level of entropy may vary throughout learning and between tasks. To address this issue, SAC introduced an automatic temperature-tuning mechanism that helps maintain a balance between exploration and exploitation by minimising a predefined objective function. The temperature parameter optimisation process is described in Eq. (21).

$$
J(\alpha)=\mathbb{E}_{a^{(t)} \sim \pi_{t}}\left[-\alpha \log \left(\pi_{\phi}\left(a^{(t)} \mid s^{(t)}\right)\right)-\alpha \bar{H}\right]
$$

The overall SAC training procedure is outlined in algorithm 2. It starts with the initialisation of the policy network parameters $\phi$, two soft Q -function approximators $Q_{1}$ and $Q_{2}$, their corresponding target networks $\bar{Q}_{1}$ and $\bar{Q}_{2}$, entropy temperature parameter $\alpha$, and empty replay buffer $R$. Each training episode is initialised with an initial state derived from training data. At each step, an action $\left(a^{(t)}\right)$ is selected based on the policy $\pi_{\phi}\left(a^{(t)} \mid s^{(t)}\right)$, followed by computing the reward $\left(r^{(t)}\right)$ and the next state $\left(s^{(t+1)}\right)$. The resulting transition tuple $\left(s^{(t)}, a^{(t)}, r^{(t)}, s^{(t+1)}\right)$ is stored in the replay buffer. The algorithm then updates the Q-function, the policy, and temperature parameters using mini-batches sampled from the replay buffer and optimises them via stochastic gradient descent. The episode terminates when the vehicle's trajectory ends or a collision occurs. In this study, we also adopted the SAC learning algorithm with the reward function introduced in Section 3.2. The specific hyperparameter settings used for the SAC model are provided in Table 3.

## 5. Data setup

RL model training is based on the rewards received from different actions and therefore does not require human driving data as labels, unlike supervised learning. However, for vehicle manoeuvre learning, we need LV information. In previous RL-based vehicle movement learning studies, the LV trajectories have been obtained from the real-world (Zhou et al., 2019; Zhu et al., 2020; Shi et al., 2022; Yang et al., 2024), simulation (Guo et al., 2021; Qu et al., 2020; Wegener et al., 2021), or both (Li \& Okhrin, 2023; Hart et al., 2024). In our current study, we have utilised a combination of real-world pNEUMA dataset (Barmpounakis \& Geroliminis, 2020) and simulated vehicle trajectories

```
Algorithm 2 Soft Actor-Critic (SAC) Algorithm
    Initialize parameters for Q-functions \(\left(\theta_{1}, \theta_{2}\right)\), policy \((\phi)\), and temperature \((\alpha)\)
    Initialize target network weights: \(\bar{\theta}_{1} \leftarrow \theta_{1}, \bar{\theta}_{2} \leftarrow \theta_{2}\)
    Initialize empty replay buffer \(R\)
    for each episode from 1 to \(N\) do
        for each timestamp \(t=1\) to \(T\) do
            Reset exploration noise \(\epsilon\)
            Initialize state \(\left(s_{0}^{(t)}\right)=\left(v_{n}^{(t)}, \Delta v_{n-1, n}^{(t)}, S_{n-1, n}^{(t)}, d_{t l}^{(t)}, T L^{(t)}\right)\)
            for each timestamp \(t=1\) to \(T\) do
                Select action: \(a^{(t)}=\pi_{\phi}\left(a^{(t)} \mid s^{(t)}\right)+\epsilon^{(t)}\)
                Execute action \(\left(a^{(t)}\right)\), observed reward \(\left(r^{(t)}\right)\), and next state \(\left(s^{(t+1)}\right)\)
                Store transition tuple \(\left(s^{(t)}, a^{(t)}, r^{(t)}, s^{(t+1)}\right)\) in \(R\)
                Sample batch from \(R\)
                Update critic network:
                For each critic \(i \in\{1,2\} \theta_{i} \leftarrow \theta_{i}-\lambda_{Q} \hat{\nabla}_{\theta_{i}} J_{Q}\left(\theta_{i}\right)\)
                where \(\lambda_{Q}\) is the learning rate and \(J_{Q}(\theta)\) is the critic loss
                Update actor network: \(\phi \leftarrow \phi-\lambda_{\pi} \hat{\nabla}_{\phi} J_{\pi}(\phi)\)
                Adjust temperature parameter: \(\alpha \leftarrow \alpha-\lambda_{\alpha} \hat{\nabla}_{\alpha} J(\alpha)\)
                Update target network:
                For each critic target \(i \in\{1,2\} \bar{\theta}_{i} \leftarrow \tau \theta_{i}+(1-\tau) \bar{\theta}_{i}\)
            end for
        end for
    end for
```

using the Ornstein-Uhlenbeck (OU) process (Ornstein, 1930). The pNEUMA dataset consists of high-resolution (25 Hz) trajectory data collected via a swarm of drones over a congested area in central Athens, Greece. Data was recorded for four weekdays, covering an area of around $1.3 k m^{2}$. For this study, we have utilised the dataset collected during the morning peak hours on November 1, 2018, at a T-intersection of Panepistimiou and Ippokratos street. Panepistimiou street is a one-way, three-lane road that experiences significant traffic congestion, particularly during peak hours. The distance from the stop line to the end of the signal influence area is approximately $200 m$, as illustrated in Fig. 6. Although the pNEUMA dataset does not include the signal information, such as cycle length and phase timings. Zhou et al. (2021) successfully extracted this information using a density-based non-parametric clustering algorithm (DBSCAN) to infer the signal timing based on the observed vehicle trajectories. Zhou et al. (2021) found that the traffic signal at the T-intersection operated with a cycle length of 90 secs and a phasing sequence of [16, 19, 45] secs. This means the green phase begins at 0 secs and ends at 16 secs, followed by a 3 secs yellow phase from 16 to 19 secs. The red phase starts at 19 secs and continues until 45 secs, after which the cycle repeats.
A total of 158 pairs of car-following trajectories were extracted from the pNEUMA dataset, along with corresponding traffic light phase information. This pNEUMA dataset and inferred signal information have also been used in the previous study Yang et al. (2024). Additional LV trajectories were generated using the Ornstein-Uhlenbeck (OU) process (Ornstein, 1930), which is discussed in the next section. These simulated LV trajectories help to provide RL models with a large number of diverse trajectories, which can help in robust model training.

Ornstein-Uhlenbeck (OU) process for leader vehicle trajectory
The OU process is a continuous-time stochastic process that describes how a system, such as vehicle speed, gradually returns to its normal state after random changes. Mathematically, it can be expressed as:

$$
d v^{(t)}=\theta\left(\mu-v^{(t)}\right) d t+\sigma d w^{(t)}
$$

where $d v^{(t)}$ denotes stochastic change in speed at time $t$ and $\mu$ represents long term mean speed. $\theta$ denotes the rate at which the deviation of vehicle speed from the long-term average value $(\mu)$ over time. A higher rate of deviation makes the speed stabilise faster, while a lower rate provides slower adjustments. $\sigma$ represents the volatility, which controls

Table 3: Hyperparameters utilised in the SAC algorithm
| Symbol | Description | Value |
| :--- | :--- | :--- |
| $L R_{A}$ | Actor learning rate (ADAM optimiser) | 0.001 |
| $L R_{C}$ | Critic learning rate (ADAM optimiser) | 0.002 |
| $\gamma$ | Discount factor for future reward calculation | 0.99 |
| $\operatorname{var}_{a}$ | Initial variance of actions for exploration | 3 |
| $\lambda$ | Rate of variance reduction for exploration | 0.0005 |
| B | Mini-batch size used for training | 512 |
| $\tau$ | Soft update rate for target networks | 0.001 |
| $R$ | Capacity of the replay memory buffer | 300000 |
| $N_{l}$ | Number of layers in actor and critic networks | 5 |
| $N_{h l}$ | Number of neurons in the hidden layers of the actor and critic networks | 128 |
| $\alpha$ | Initial temperature | -2 |
| $T_{\alpha}$ | Temperature learning rate (ADAM optimiser) | 0.001 |
| $H$ | Target entropy | -2 |


![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-16.jpg?height=578&width=1549&top_left_y=1112&top_left_x=258)
Fig. 6: Geographical representation of the study site for the proposed RL framework

the speed variation and $d w^{(t)}$ represents the Wiener process. All these parameters play an important role in generating accurate and dynamic vehicle trajectories. All parameters of the stochastic process are defined to approximate the kinematics of LV while ensuring realistic acceleration and deceleration behaviour. The acceleration/deceleration range of the LV is set to be $-2 \mathrm{~m} / \mathrm{s}^{2}$ to $2 \mathrm{~m} / \mathrm{s}^{2}$, which corresponds to a comfortable acceleration/deceleration $\left(a_{\text {comf }}\right)$ (Treiber et al., 2000). The parameters $\mu$ and $\theta$ depend on the speed limit of the road, which is $15 m / s$ (i.e., $54 k m / h$ ). The long-term mean speed is estimated as $\mu=v_{\text {des }} / 2=7.5 \mathrm{~m} / \mathrm{s}$, while mean reversion rate is calculated as $\theta=$ $a_{\text {comf }} / v_{\text {des }}=0.133 s^{-1}$. The volatility parameter ( $\sigma$ ), which determines the influence of random change in speed, is given by $\sigma=\sqrt{v_{\text {des }} a_{\text {comf }} / 2}$.
To obtain a numerical solution, Eq.(22) is discretised using the Euler-Maruyama method described in Okhrin et al. (2022). This approach allows for changing the continuous-time OU process into its discrete-time form. The discretised version of the process is given by:

$$
v_{n-1}^{(t+1)}=v_{n-1}^{(t)}+\theta\left\{\mu-v_{n-1}^{(t)}\right\} \Delta T+\sigma \Delta W
$$

with $\Delta W \sim N(0, \Delta T)$.
Fig. 7 illustrates a sample of LV trajectories over a 100-secs duration, generated using parametrised OU processes. These LV trajectories exhibit a range of speed variations, including the intervals (e.g. 50 secs to 60 secs) when the speed reaches close to the desired value; on the other hand, the speed approaches zero between 90 secs to 95 secs.

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-17.jpg?height=466&width=1626&top_left_y=384&top_left_x=219)
Fig. 7: Sample of LV trajectories generated using a parametrised Ornstein-Uhlenbeck process for RL training

Such high variability in speed produces unpredictable LV behaviour, reflecting real-world driving conditions, where vehicles frequently accelerate and decelerate due to road and traffic constraints. Such fluctuations also lead to a diverse set of safety-critical events, including sudden stops and rapid accelerations. This results in enhancing the robustness of the RL agent when encountering unseen scenarios.

## 6. Results and discussion

This section includes the training process of the RL agent to manoeuvre through the SI. The agent has been trained to take optimal acceleration/deceleration actions while maintaining safety, efficiency, and adherence to traffic regulations. After the training process is completed, the model has been compared with the real-world data for overall performance analysis using Empirical Cumulative Distribution Function (ECDF) plots. Further, individual sample trajectories are extracted and compared to show how the proposed model performs in different critical scenarios.

### 6.1. Training

A combination of real-world (pNEUMA) and simulated LV trajectories (OU process) has been used to train the RL agent for vehicle movement at SI. The training dataset consists of 95 trajectories (60 \%) of the entire dataset from the pNEUMA dataset along with 200 simulated trajectories generated using the OU process (Ornstein, 1930). The remaining $63(40 \%)$ of the dataset's real-world trajectories have been used for testing purposes. Throughout the training phase, the RL agent randomly selects a leader vehicle trajectory from the training dataset in every episode. The hyperparameters are manually tuned to optimise the performance across multiple trials. Although various automated techniques are available to optimise the hyperparameters (Espeholt et al., 2018; Jomaa et al., 2019; Talaat \& Gamel, 2023), manual tuning has been chosen for greater controllability and interoperability. Due to the stochastic nature of the reward function and environment, getting a truly optimal configuration is quite challenging. Therefore, expert judgment plays a crucial role in selecting hyperparameters. Previous RL-based CF studies have also performed manual tuning of hyperparameters (Zhou et al., 2019; Zhu et al., 2020; Qu et al., 2020; Guo et al., 2021; Shi et al., 2023; Yang et al., 2024). However, in future, automated hyperparameter tuning can also be explored. The hyperparameters for the DDPG and SAC algorithms are listed in Table 2 and Table 3.
Fig. 8 shows the training performance of the two algorithms, DDPG and SAC with the proposed reward function. The y-axis shows the normalised rolling average reward, calculated with min-max normalisation on a sliding window of 100 steps, while the x-axis shows the training episode. As illustrated in Fig. 8, the DDPG model shows a noticeable increase in the rolling score during the first 400 episodes and then stabilises. On the other hand, in the SAC model, the rolling score declined sharply between 200 to 300 episodes, followed by a sharp increase to 600 episodes and then stabilised. The maximum rolling achieved by the SAC model while training is slightly higher than DDPG model. The SAC model exhibits lesser fluctuation than DDPG after stabilisation around 800 episodes. We stopped the training procedure after the 1200 episodes when the training process stabilised. The trained model has been used to generate the test results, which will be discussed in the next section.

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-18.jpg?height=825&width=1115&top_left_y=395&top_left_x=475)
Fig. 8: Normalised rolling rewards of the DDPG and SAC models during training

### 6.2. Test results

Our primary objective is to test the trained model based on the defined criteria, which includes safety, efficiency, comfort, compliance with traffic signals, and desired speed across various driving scenarios. To comprehensively assess the robustness of the model, we focus on two distinct test scenarios. First, we compare the model's overall performance with real trajectory data by analysing the ECDF of TTC, DH, and jerk. These metrics provide valuable insights into the overall safety, efficiency, and comfort of the driving behaviour exhibited by the trained model. Secondly, we evaluate the individual trajectory-wise performance by checking a few sample trajectories of the RL model under different critical conditions. Details of the test data setup and results obtained are discussed next.

### 6.2.1. Overall trajectory performance results

The objective here is to compare the overall performance of the trained RL agent trajectories with the real-world FV test trajectories. The LV trajectories in both cases were extracted from the pNEUMA test dataset, comprising real data trajectories. This comparison has been done using ECDF plots, similar to Zhou et al. (2019); Zhu et al. (2020). The comparison has been done on the basis of three metrics: (i) Safety based on TTC, (ii) Efficiency based on DH, and (iii) Comfort based on jerk. Each of these metric comparisons are discussed next. Also, no collisions were recorded by the RL agent for all real data LV trajectories.

## Safety

Safety is evaluated based on TTC while following LV as defined in Eq. (6). Fig. 9(a) shows the comparison of the cumulative distribution of the TTC values from the DDPG model, SAC model, and human FV trajectories data, denoted as real data. For better interpretability, TTC values have been considered within the range of 0 to 50 secs. Ideally, the CDF obtained from the models should be shifted to the right compared to real data, which would mean that the trained agents are able to keep a larger TTC, ensuring more safety. Fig. 9(a) illustrates that the CDF of both the DDPG and SAC models is closely aligned with real data and shifts further right for TTC greater than 16 secs. Overall, it can be stated that both the DDPG and SAC models are able to maintain a similar TTC as human driver vehicles.

## Efficiency

The efficiency reward encourages the agent to keep the DH close to the desired DH, given by Eq. (10). Fig. 9(b) shows the comparison of the ECDF of the DH obtained from the DDPG model, SAC model, and human FV trajectories. It can be observed that the ECDF of both DDPG and SAC models shifted towards the left side compared to the real FV trajectories, indicating that the models maintain a lower DH than that typically maintained by human drivers. However, it can be noted that the DDPG and SAC models are able to keep headway close to the corresponding desired headway, shown using the dashed line in Fig. 9(b). Therefore, it can be concluded that both models, DDPG and SAC, keep TTC close to real-world trajectories while maintaining lower DH values, demonstrating an effective balance between safety and efficiency.

## Comfort

The final overall performance measure considered in this section is driving comfort, which is measured in terms of a jerk, given in Eq. (12) during manoeuvring at the intersection. Fig. 9(c) shows the comparison of the cumulative distribution of the jerk obtained from the DDPG model, SAC model, and human FV trajectories. It can be seen that the ECDF of both the DDPG and SAC models maintains a jerk value close to zero, indicating comfortable driving compared to the real FV trajectories. Although the jerk data extracted from real-world trajectories indicate that human driving leads to higher jerks, however, it can be noted that the jerk values are obtained from the vehicle coordinate values extracted from the drone data. Since the position data inherently contains some noise. Therefore, noise in the vehicle position data extraction can lead to higher values of jerk (third derivative of x-position). In the real world, the actual jerk might have been lower than the jerk values recorded in the data. Nonetheless, the trained DDPG and SAC models were able to maintain significantly lower values of jerk, thereby indicating a comfortable ride. The average jerk for both DDPG and SAC models was ( $0.63 \mathrm{~m} / \mathrm{s}^{3}$ ) followed by SAC ( $3.25 \mathrm{~m} / \mathrm{s}^{3}$ ). Additionally, we also calculated the percentage of the time the jerk value was lower than the comfortable jerk of $1.5 ~ m / s^{3}$ (Treiber et al., 2000). The DDPG model has ( $9.52 \%$ ) followed by SAC ( $30.16 \%$ ) and real driver ( $31.75 \%$ ). Therefore, it can be concluded that the DDPG model performed best in terms of all three parameters: safety, efficiency, and comfort.

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-19.jpg?height=461&width=1620&top_left_y=1485&top_left_x=224)
Fig. 9: Empirical CDFs of: (a) TTC (b) space, and (c) jerk for RL agents based on leader trajectory

### 6.2.2. Sample trajectory performance results

While ECDF plots provide an overall comparison of the proposed RL models, it is also important to test individual trajectories and check how the models perform on an individual scale. The evaluation includes three key aspects: (i) Comparison with each real-world LV trajectory approaching the intersection during different phases of a traffic signal, (ii) Testing the models in critical simulated car-following scenarios, and (iii) Assessing compliance with traffic signals. Each of these comparisons and tests is discussed in detail in the following subsections.

## Real trajectory performance

To provide more insight into the behaviour of the trained RL models while approaching traffic intersections, as shown in Fig. 10. Fig. 10(a) (first column) shows the scenario where the LV and the FV (agent) approaches the intersection
during the middle of the green phase, Fig. 10(b) (2nd column) represents the situation where the agent arrives at the start of the green phase while the LV was stationary at the stop line during red light, and finally, Fig. 10(c) (3rd column) depicts the scenario where the agent approaches the intersection toward the end of the green phase or during the amber phase. For each scenario, we provide the plots for acceleration, speed, longitudinal position, and DH variation with respect to time. The black, blue, and gray solid lines denote the LV, trained DDPG FV, and trained SAC FV, respectively. The red dotted lines denote the response of the human-driven FV, denoted as Real FV. For the DH plots (last row of Fig. 10), we also show the variation of the desired DH defined in Eq. (8) using a blue dotted line for trained DDPG FV and a gray dotted line for trained SAC FV. It can be seen from Fig. 10 that the RL agents consistently adapt their speed profile based on the LV trajectories and follow signal rules to ensure compliance with traffic signals. Fig. 10(a) shows that when the LV decelerates, the RL agent also decelerates (but with a smoother deceleration profile), followed by reaching a speed close to that of the LV. This shows that the RL agent is capable of demonstrating regular car-following behaviour. A few other interesting observations can also be made from Fig. 10. The trained RL agent (FV) tries to maintain zero relative speed in all three cases when the situation permits (except for large acceleration/deceleration by LV). This phenomenon, known as "local stability", where the FV stabilises at a safe DH and zero relative speed after initial perturbation of the LV actions, is one of the important car-behaviour characteristics. Although the RL model was not explicitly trained to follow this behaviour in terms of the rewards function, however, the agent learned this behaviour through training. It can be further noted that in Fig. 10(a) when the LV decelerates at around 885 secs and then accelerates, the RL agent also follows the same behaviour, but comes back to the previous safe DH of around 20 m, unlike the Real FV (human-driven) maintains a higher DH (around 40 secs) despite the same speed of LV (~ 10 secs) before and after the perturbation. Therefore, although the RL agent maintains a lower DH than the real FV. However, the DH is close to the safe DH provided to the agent. This finding strengthens our proposed approach, which does not imitate human driving behaviour through data-driven deep learning, but rather leverages RL to optimise vehicle control based on a carefully designed reward function. Overall, this highlights that the RL model can successfully maintain traffic signal rules, follow realistic car-following behaviour with smoother acceleration and deceleration profiles, and maintain stable, safe DH with the LV.

## Performance under critical driving situations

Testing the RL agent using with real-world trajectory dataset allows us to compare the model performance with human drivers. However, the limited sample size of the real-world trajectories makes it difficult to test the model for critical scenarios such as sudden deceleration. Since one of the major motivations in building autonomous vehicles is to handle all kinds of critical scenarios. Therefore, we created such a scenario that can test the robustness of the RL model against safety-critical events. We simulated the LV trajectory, as shown by the black solid line in the acceleration and speed plots in Fig. 11. The initial speed of the LV was kept at $11 \mathrm{~m} / \mathrm{s}$, followed by a constant deceleration of $0.5 \mathrm{~m} / \mathrm{s}^{2}$ from 18 secs to 25 secs and acceleration of $1 \mathrm{~m} / \mathrm{s}^{2}$ between 50 secs to 55 secs. Further, to assess the agent's response to sudden deceleration, we introduced a sharp deceleration of $-6 \mathrm{~m} / \mathrm{s}^{2}$ and $-5 \mathrm{~m} / \mathrm{s}^{2}$ at $t=62$ secs and $t=98$ secs respectively, resulting in the vehicle becoming stationary at both instants. It can be noted that the deceleration rate of LV was kept greater than the maximum allowed deceleration of $\mathrm{FV}\left(-4 \mathrm{~m} / \mathrm{s}^{2}\right)$. This was done to intentionally check whether the FV can successfully avoid collision even in this extreme situation.
Both DDPG and SAC models successfully handled the sudden deceleration by applying smooth braking within the acceleration bound of $a_{\text {min }}=-4 \mathrm{~m} / \mathrm{s}^{2}$ ensuring a minimum DH of approximately $s_{0}=2 m$ from the leader vehicle within the time interval of [0,200 secs]. As expected, the maximum acceleration and deceleration of FV were bounded to $+2 \mathrm{~m} / \mathrm{s}^{2}$ and $-4 \mathrm{~m} / \mathrm{s}^{2}$ respectively, which ensures the asymmetric behaviour of the agent towards acceleration and deceleration events of the LV, incorporated through the acceleration reward function $\left(f_{\text {Acc }}^{(t)}\right)$ give in Eq. (11). As illustrated in the zoomed-in view of the acceleration plot at the top of Fig. 11, both RL models exhibit smooth and slightly delayed deceleration and acceleration responses, which contribute to a comfortable driving experience, even when the leader vehicle applies hard braking. However, the SAC model shows minor fluctuations in action values while approaching the leader vehicle during sudden braking events, as illustrated in Fig. 11 (zoomed-in view). In contrast, the DDPG model maintains a more stable and smooth acceleration-deceleration profile. Furthermore, the SAC model tends to maintain a slightly larger minimum following distance $\left(s_{0}=2 m\right)$ compared to the DDPG model, which could contribute to a more conservative and cautious driving behaviour.

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-21.jpg?height=1211&width=1610&top_left_y=375&top_left_x=238)
Fig. 10: Response to real LV trajectory approaching the intersection during: (a) middle of green, (b) start of green, (c) towards the end of green and amber

## Traffic signal scenarios

Along with the simulated scenario for safety-critical events, we also tested the RL model performance for traffic signal compliance under various simulated scenarios using OU process (Ornstein, 1930) as described in Section 5. These scenarios include different combinations of start time, initial speed, and acceleration of the FV. Here, start time refers to the time when the FV enters the intersection boundary i.e., 350 m where 0 secs refers to the start of the green signal. To recall, the signal phase timing used in this study is green signal 0-16 secs, amber 16-19 secs, and red 19-46 secs. The start time of FV for simulation was varied from 0 to 45 secs, with different increments to ensure a robust evaluation of the model's response to the amber light. Initially, the start time increased in increments of 5 secs for up to 15 secs [i.e., 0, 5, and 15 secs], followed by finer increments of 1 secs from 15 to 20 secs to capture how the FV behaves while approaching the amber light. After 20 secs, the increments reverted back to 5 secs to maintain a broad range of test conditions. The initial speed of FV was taken from $0 m / s$ to $14 m / s$ with increments of $2 m / s$, ensuring a diverse set of speeds. Additionally, the starting acceleration was randomly selected between 0 to $1 \mathrm{~m} / \mathrm{s}^{2}$ to introduce variability in vehicle dynamics and assess the model's adaptability under different conditions. In all these scenarios, the LV position started after the signal stop line to ensure that the FV (RL agent) makes driving decisions based on the traffic light only and does not get influenced by the LV position. The trajectory of the LV was generated using the OU process. In total, 128 simulated scenarios were created using various combinations of start time, initial speed and acceleration.
In all these simulated scenarios, both DDPG and SAC-trained models successfully complied with the traffic signal

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-22.jpg?height=1135&width=1626&top_left_y=393&top_left_x=222)
Fig. 11: Response of RL models in extreme driving scenarios with simulated LV trajectories

rules and didn't violate any red signal. Fig. 12 shows three representative trajectories to examine how models respond in different situations. These scenarios demonstrate how RL agents make decisions when approaching intersections under varying signal conditions. Fig. 12(a) represents the situation when FV approaches intersections during the amber light phase and chooses to cross the signal before turns red. This highlights the agent's ability to evaluate whether it can safely pass through the intersection while adhering to traffic regulations. On the other hand, Fig. 12(b) illustrates the situation when FV approaches the intersection during amber light and decides to stop instead of proceeding through the intersection. This scenario evaluates the agent's ability to anticipate the transition from amber to red and make a safe stopping decision. Although the FV decided to accelerate for a very brief period, indicated by the sharp increase in acceleration, it realises that it is not possible to cross the intersection with the amber light and hence decelerates smoothly to come to a stop. Once stopped, the vehicle remains stationary throughout the entire red-light phase, ensuring compliance with traffic rules. It can be noted that the DDPG model exhibited a smoother acceleration/deceleration profile compared to the SAC model.
Finally, Fig. 12(c) represents another scenario where the agent approaches the intersection while the traffic light is red. The agent correctly identifies the red light and stops, ensuring compliance with traffic rules and avoiding potential violations. The acceleration plot indicates a significant acceleration during the initial phase of the red light and then deceleration, suggesting that the vehicle appropriately responds to the red traffic signal. The speed remains at zero throughout the red light phase. Once the signal turns green, both models accelerate with maximum possible acceleration, demonstrating a prompt response to the change in traffic conditions. It can be noted that the maximum acceleration in this study has been taken as $+2 m / s^{2}$, which is the comfortable acceleration rate used in previous studies. Therefore, it can be concluded that both the DDPG and SAC models complied with all traffic signal scenarios, showing the robustness of the models, and the DDPG model showed smoother action profiles compared to the SAC
model. This aligns with the results shown in the Section where the DDPG model performed better compared to the SAC model.

![](https://cdn.mathpix.com/cropped/d1c910d3-df66-4fd6-97a0-71a6d76244e7-23.jpg?height=1179&width=1606&top_left_y=493&top_left_x=238)
Fig. 12: Performance evaluation of RL agents at the traffic signals during: (a) amber (crossing during amber), (b) amber (stopping during amber), (c) red light (stopping during red)

## 7. Conclusion

This study presents an RL-based longitudinal vehicle control strategy at signalised intersections. A comprehensive reward function has been proposed, taking into consideration (i) safety (TTC), (ii) efficiency (distance headway), (iii) traffic signal compliance (with particular emphasis on decision making during amber light), (iv) speed compliance, (v) assymetric acceleration/deceleration response, and (vi) comfort (jerk). Two widely used RL algorithms, DDPG and SAC, have been utilised to develop an adaptive and robust vehicle control strategy using the proposed reward function. The training scenario has been built by integrating real-world naturalistic driving data from the pNEUMA dataset with simulated leader vehicle trajectories based on the OU process. The randomness of the OU process allows the simulation of critical driving events that are typically under-represented within real-world datasets, thereby strengthening the robustness of RL agents.
We have tested it under different unseen situations, including both real-world and simulated trajectories of the leader vehicle, to assess the robustness and generalisation of the proposed model. The model performance has been measured using important metrics such as compliance with traffic signals, stability of acceleration and deceleration, safety in response to sudden breaks, efficiency to enhance traffic flow, and ensuring a comfortable driving experience. The results show that the RL-based vehicle control system effectively maintains a safe following distance, responds well to
traffic signals, and provides smooth acceleration and deceleration. Although both DDPG and SAC models successfully handled these test scenarios, the trained DDPG showed slightly better results than the SAC model in terms of a smoother acceleration profile (resulting in lower jerk) for all real-world and safety-critical scenarios. The results confirm that RL-based vehicle control strategy with careful selection of the reward function and incorporating both real-world and simulated data can help the model succeed in learning desired driving behaviour and also maintain robustness under extreme circumstances.
This work can be extended in the future by considering fuel efficiency in the reward function to develop eco-driving strategies while manoeuvring traffic intersections. Further, this study used a limited set of real-world trajectories for training and testing purposes. To handle this, we used simulated trajectories to create a larger and diverse dataset. However, in future, the study dataset can be expanded with large-scale real-world trajectories with diverse locations and driving behaviour. This can help to assess the model's performance and compare it with real-world data. Finally, the trained RL models can be applied in real-world settings, even if it is at a limited scale, to analyse the transferability and adaptability in realistic traffic conditions.

## CRediT authorship contribution statement

Pankaj Kumar: Conceptualisation, Formal analysis, Methodology, Investigation, Writing. Aditya Mishra: Formal analysis, Methodology, Investigation, Writing. Pranamesh Chakraborty: Conceptualisation, Methodology, Investigation, Supervision, Writing. Subrahmanya Swamy Peruru: Conceptualisation, Methodology, Investigation, Supervision, Writing.

## Declaration of competing interest

The authors confirm that they have no financial or personal conflicts of interest that could have influenced the findings of this study.

## References

Bai, Z., Hao, P., Shangguan, W., Cai, B., \& Barth, M. J. (2022). Hybrid reinforcement learning-based eco-driving strategy for connected and automated vehicles at signalized intersections. IEEE Transactions on Intelligent Transportation Systems, 23, 15850-15863.
Barmpounakis, E., \& Geroliminis, N. (2020). On the new era of urban traffic monitoring with massive drone data: The pneuma large-scale field experiment. Transportation Research Part C: Emerging Technologies, 111, 50-71.
Bellman, R. (1957). A markovian decision process. Journal of mathematics and mechanics, (pp. 679-684).
Chong, L., Abbas, M. M., \& Medina, A. (2011). Simulation of driver behavior with agent-based back-propagation neural network. Transportation Research Record, 2249, 44-51.
De Winkel, K. N., Irmak, T., Happee, R., \& Shyrokau, B. (2023). Standards for passenger comfort in automated vehicles: Acceleration and jerk. Applied Ergonomics, 106, 103881.
Espeholt, L., Soyer, H., Munos, R., Simonyan, K., Mnih, V., Ward, T., Doron, Y., Firoiu, V., Harley, T., Dunning, I. et al. (2018). Impala: Scalable distributed deep-rl with importance weighted actor-learner architectures. In International Conference on Machine Learning (pp. 1407-1416). PMLR.
Gaizs, D. (1961). Nonlinear follow the leader model of traffic flow. Operations Research, 9, 545-567.
Gao, C., Wang, G., Shi, W., Wang, Z., \& Chen, Y. (2021). Autonomous driving security: State of the art and challenges. IEEE Internet of Things Journal, 9, 7572-7595.
Guo, Q., Angah, O., Liu, Z., \& Ban, X. J. (2021). Hybrid deep reinforcement learning based eco-driving for low-level connected and automated vehicles along signalized corridors. Transportation Research Part C: Emerging Technologies, 124, 102980.
Haarnoja, T., Zhou, A., Hartikainen, K., Tucker, G., Ha, S., Tan, J., Kumar, V., Zhu, H., Gupta, A., Abbeel, P. et al. (2018). Soft actor-critic algorithms and applications. arXiv preprint arXiv:1812.05905, .
Hart, F., Okhrin, O., \& Treiber, M. (2024). Towards robust car-following based on deep reinforcement learning. Transportation Research Part C: Emerging Technologies, 159, 104486.
He, Y., Zhao, N., \& Yin, H. (2017). Integrated networking, caching, and computing for connected vehicles: A deep reinforcement learning approach. IEEE Transactions on Vehicular Technology, 67, 44-55.
Jomaa, H. S., Grabocka, J., \& Schmidt-Thieme, L. (2019). Hyperparameter optimization by reinforcement learning. arXiv preprint arXiv:1906.11527, .
Khodayari, A., Ghaffari, A., Kazemi, R., \& Braunstingl, R. (2012). A modified car-following model based on a neural network model of the human driver effects. IEEE Transactions on Systems, Man, and Cybernetics-Part A: Systems and Humans, 42, 1440-1449.
Konda, V., \& Tsitsiklis, J. (1999). Actor-critic algorithms. Advances in Neural Information Processing Systems, 12.

Krajewski, R., Bock, J., Kloeker, L., \& Eckstein, L. (2018). The highd dataset: A drone dataset of naturalistic vehicle trajectories on german highways for validation of highly automated driving systems. In 2018 21st international conference on intelligent transportation systems (ITSC) (pp. 2118-2125). IEEE.
Li, D., \& Okhrin, O. (2023). Modified ddpg car-following model with a real-world human driving experience with carla simulator. Transportation Research Part C: Emerging Technologies, 147, 103987.
Li, J., Wu, X., Xu, M., \& Liu, Y. (2022). Deep reinforcement learning and reward shaping based eco-driving control for automated hevs among signalized intersections. Energy, 251, 123924.
Li, Y., Wu, D., Lee, J., Yang, M., \& Shi, Y. (2020). Analysis of the transition condition of rear-end collisions using time-to-collision index and vehicle trajectory data. Accident Analysis \& Prevention, 144, 105676.
Lillicrap, T. P., Hunt, J. J., Pritzel, A., Heess, N., Erez, T., Tassa, Y., Silver, D., \& Wierstra, D. (2015). Continuous control with deep reinforcement learning. arXiv preprint arXiv:1509.02971, .
Mnih, V. (2013). Playing atari with deep reinforcement learning. arXiv preprint arXiv:1312.5602, .
Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G. et al. (2015). Human-level control through deep reinforcement learning. nature, 518, 529-533.
Okhrin, O., Rockinger, M., \& Schmid, M. (2022). Simulating the cox-ingersoll-ross and heston processes: matching the first four moments. Journal of Computational Finance, 26.
Ornstein, L. S. (1930). On the theory of the brownian motion. Physical Review, 36, 823-841.
Pipes, L. A. (1953). An operational analysis of traffic dynamics. Journal of Applied Physics, 24, 274-281.
Qu, X., Yu, Y., Zhou, M., Lin, C.-T., \& Wang, X. (2020). Jointly dampening traffic oscillations and improving energy consumption with electric, connected and automated vehicles: A reinforcement learning based approach. Applied Energy, 257, 114030.
Rummery, G. A., \& Niranjan, M. (1994). On-line Q-learning using connectionist systems volume 37. University of Cambridge, Department of Engineering Cambridge, UK.
Schulman, J., Wolski, F., Dhariwal, P., Radford, A., \& Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, .
Shi, H., Zhou, Y., Wang, X., Fu, S., Gong, S., \& Ran, B. (2022). A deep reinforcement learning-based distributed connected automated vehicle control under communication failure. Computer-Aided Civil and Infrastructure Engineering, 37, 2033-2051.
Shi, H., Zhou, Y., Wu, K., Chen, S., Ran, B., \& Nie, Q. (2023). Physics-informed deep reinforcement learning-based integrated two-dimensional car-following control strategy for connected automated vehicles. Knowledge-Based Systems, 269, 110485.
Sutton, R. S., \& Barto, A. G. (2018). Reinforcement learning: An introduction. MIT press.
Talaat, F. M., \& Gamel, S. A. (2023). R1 based hyper-parameters optimization algorithm (roa) for convolutional neural network. Journal of Ambient Intelligence and Humanized Computing, 14, 13349-13359.
Treiber, M., Hennecke, A., \& Helbing, D. (2000). Congested traffic states in empirical observations and microscopic simulations. Physical review E, 62, 1805.
Treiber, M., \& Kanagaraj, V. (2015). Comparing numerical integration schemes for time-continuous car-following models. Physica A: Statistical Mechanics and its Applications, 419, 183-195.
Treiber, M., \& Kesting, A. (2013). Traffic flow dynamics volume 1. Springer.
U.D. of Transportation (2009). NGSIM - next generation simulation, . Accessed: 2025-05-12.
Vogel, K. (2003). A comparison of headway and time to collision as safety indicators. Accident Analysis \& Prevention, 35, 427-433.
Wang, X., Jiang, R., Li, L., Lin, Y., Zheng, X., \& Wang, F.-Y. (2017). Capturing car-following behaviors by deep learning. IEEE Transactions on Intelligent Transportation Systems, 19, 910-920.
Watkins, C. J., \& Dayan, P. (1992). Q-learning. Machine learning, 8, 279-292.
Wegener, M., Koch, L., Eisenbarth, M., \& Andert, J. (2021). Automated eco-driving in urban scenarios using deep reinforcement learning. Transportation Research Part C: Emerging Technologies, 126, 102967.
Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine learning, 8, 229-256.
Wu, Y., Tan, H., Peng, J., \& Ran, B. (2019). A deep reinforcement learning based car following model for electric vehicle. Smart City Application, 2, 1-8.
Yang, Z., Zheng, Z., Kim, J., \& Rakha, H. (2024). Eco-driving strategies using reinforcement learning for mixed traffic in the vicinity of signalized intersections. Transportation Research Part C: Emerging Technologies, 165, 104683.
Zhou, M., Qu, X., \& Li, X. (2017). A recurrent neural network based microscopic car following model to predict traffic oscillation. Transportation Research Part C: Emerging Technologies, 84, 245-264.
Zhou, M., Yu, Y., \& Qu, X. (2019). Development of an efficient driving strategy for connected and automated vehicles at signalized intersections: A reinforcement learning approach. IEEE Transactions on Intelligent Transportation Systems, 21, 433-443.
Zhou, Q., Mohammadi, R., Zhao, W., Zhang, K., Zhang, L., Wang, Y., Roncoli, C., \& Hu, S. (2021). Queue profile identification at signalized intersections with high-resolution data from drones. In 2021 7th International Conference on Models and Technologies for Intelligent Transportation Systems (MT-ITS) (pp. 1-6). IEEE.
Zhu, M., Wang, Y., Pu, Z., Hu, J., Wang, X., \& Ke, R. (2020). Safe, efficient, and comfortable velocity control based on reinforcement learning for autonomous driving. Transportation Research Part C: Emerging Technologies, 117, 102662.


[^0]:    *Corresponding author
    pranames@iitk.ac.in

