# Adaptive Reinforcement Learning for CartPole: A Study on Transfer and Fine-Tuning

**Group 17**
**Date: February 2026**

## Abstract
This paper presents a robust Adaptive Reinforcement Learning (RL) system designed to master the classic CartPole control problem and investigate the limits of agent generalization. While Deep Reinforcement Learning (DRL) has achieved superhuman performance in static environments, agents often fail to generalize to even minor variations in physical parameters—a phenomenon known as overfitting to environment dynamics. In this study, we implement an enhanced Deep Q-Network (DQN) agent augmented with **Double Q-Learning**, **Dueling Network Architectures**, and **Prioritized Experience Replay (PER)**. We develop a custom `AdaptiveCartPoleEnv` to systematically vary physical properties such as gravity, pole length, and cart mass. Our baseline agent achieved a **stable average score of 197.74 over 100 evaluation episodes** on the standard environment. We proceed to evaluate the agent's Zero-Shot Transfer capabilities across "Moon" (low gravity) and "Jupiter" (high gravity) environments. The results demonstrate that while the agent robustly handles slower dynamics (Moon score: **500.0**), it suffers significant performance degradation in faster, high-gravity environments (Jupiter score: **85.3**), highlighting the critical need for domain randomization or adaptive fine-tuning in robotic control systems.

---

## 1. Introduction

Reinforcement Learning (RL) has established itself as a cornerstone technology for autonomous decision-making and control. From the pioneering success of DeepMind's DQN on Atari games (Mnih et al., 2015) to the complex robotic manipulation tasks of today, RL algorithms have demonstrated an uncanny ability to discover optimal control policies through trial and error. By formalizing the learning problem as a Markov Decision Process (MDP), agents learn to map environmental states to actions that maximize cumulative long-term rewards.

However, a persistent challenge in the deployment of RL systems is the "Simulation-to-Reality" (Sim2Real) gap. In typical training pipelines, agents are exposed to a static simulation where the laws of physics are constant and deterministic. Consequently, agents essentially "overfit" to these specific dynamics. For instance, an agent trained to balance a pole on a cart with a specific mass and gravity coefficient learns a policy that is tightly coupled to the precise timing and momentum of that specific configuration. When such an agent is deployed in the real world—where friction changes with wear, battery voltage affects motor torque, or payloads vary in mass—the performance often collapses catastrophically.

This project addresses this fundamental limitation by focusing on **Adaptive Reinforcement Learning**. Our goal is not merely to solve the CartPole-v1 environment—a solved task in the RL community—but to engineer a system that allows us to rigorously test and visualize how well an RL agent can adapt to dynamic environmental changes.

**Our specific contributions are as follows:**
1.  **Enhanced Agent Architecture:** We move beyond the "vanilla" DQN implementation, which is known for its instability and overestimation bias. We implement a state-of-the-art agent combining Double DQN (to reduce bias), Dueling Networks (to separate state value from action advantage), and Prioritized Experience Replay (to improve sample efficiency).
2.  **Adaptive Environment Framework:** We developed the `AdaptiveCartPoleEnv`, a wrapper around the standard Gymnasium environment that allows for the modification of physical parameters (like gravity and mass) between episodes. This enables us to simulate "Earth", "Moon", and "Jupiter" scenarios without restarting the training process.
3.  **Real-Time Demonstration Interface:** Understanding RL behavior is often hindered by "black box" policies. We incorporated a live Streamlit dashboard that visualizes not just the physical simulation, but also the agent's internal Q-values (confidence levels) in real-time, providing transparency into the decision-making process.

Through this work, we demonstrate that while modern DRL techniques provide substantial stability improvements, the challenge of adaptation requires specific attention to the diversity of training environments.

---

## 2. Background and Theoretical Foundations

### 2.1 Reinforcement Learning Basics
The problem of control in RL is modeled as a Markov Decision Process (MDP), defined by the tuple $(S, A, P, R, \gamma)$.
*   $S$: The set of all possible states (e.g., cart position, velocity, pole angle).
*   $A$: The set of actions available to the agent (Push Left, Push Right).
*   $P(s'|s,a)$: The transition probability function, defining the likelihood of moving to state $s'$ after taking action $a$ in state $s$.
*   $R(s,a)$: The reward function, providing immediate feedback signal.
*   $\gamma \in [0,1]$: The discount factor, determining the importance of future rewards.

The goal of the agent is to learn a policy $\pi(s)$ that maximizes the expected return $G_t$:
$$ G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} $$

### 2.2 Deep Q-Networks (DQN)
Q-Learning is a value-based method where the agent learns the Action-Value function $Q(s,a)$, representing the expected return of taking action $a$ in state $s$ and acting optimally thereafter. The Bellman Optimality Equation for Q-values is:
$$ Q^{\ast}(s,a) = \mathbb{E} [ R + \gamma \max_{a'} Q^{\ast}(s', a') ] $$

In Deep Q-Learning (DQN), we approximate this function using a deep neural network parametrized by weights $\theta$: $Q(s,a; \theta) \approx Q^*(s,a)$. The network minimizes the Mean Squared Error (MSE) loss between the predicted Q-value and the target:
$$ L(\theta) = \mathbb{E} [ (y_i - Q(s,a; \theta))^2 ] $$
$$ y_i = r + \gamma \max_{a'} Q(s', a'; \theta^-) $$
where $\theta^-$ are the weights of a separate "Target Network" that is updated periodically to stabilize training (Mnih et al., 2015).

### 2.3 Algorithmic Enhancements Implemented
To address known limitations of vanilla DQN, we integrated three major enhancements:

#### 2.3.1 Double Q-Learning (DDQN)
Standard DQN suffers from maximization bias—since the max operator is used to select and evaluate actions, it tends to overestimate Q-values. Double DQN addresses this by decoupling selection and evaluation:
$$ y^{DDQN} = r + \gamma Q(s', \arg\max_a Q(s', a; \theta); \theta^-) $$
Here, the *online* network $\theta$ picks the best action, but the *target* network $\theta^-$ calculates its value. This simple change significantly reduces overestimation and stabilizes training (Van Hasselt et al., 2016).

#### 2.3.2 Dueling Network Architecture
In many states, the value of the state is important regardless of the specific action taken. Dueling architectures split the neural network into two streams after the convolutional/linear feature layers:
1.  **Value Stream $V(s)$**: Estimates the scalar value of being in state $s$.
2.  **Advantage Stream $A(s,a)$**: Estimates how much better action $a$ is compared to the average action.

The final Q-value is aggregated as:
$$ Q(s,a) = V(s) + \left( A(s,a) - \frac{1}{|A|} \sum_{a'} A(s,a') \right) $$
This aggregation forces the network to learn the state value $V(s)$ independently of the action advantages, accelerating convergence (Wang et al., 2016).

#### 2.3.3 Prioritized Experience Replay (PER)
In standard Experience Replay, transitions are sampled uniformly. However, we learn much more from "surprising" transitions (where our prediction was wrong) than from predictable ones. PER assigns a priority $p_i$ to each transition based on its Temporal Difference (TD) error:
$$ p_i = |\delta_i| + \epsilon $$
where $\delta_i = y_i - Q(s_i, a_i)$. Transitions are sampled with probability $P(i) = \frac{p_i^\alpha}{\sum p_k^\alpha}$. To correct for the bias introduced by non-uniform sampling, we use Importance Sampling weights $w_i$ in the loss calculation:
$$ L(\theta) = \mathbb{E}[w_i \cdot \delta_i^2] $$
(Schaul et al., 2016).

---

## 3. System Design and Methodology

### 3.1 Adaptive Environment Strategy
The core of our experimentation platform is the `AdaptiveCartPoleEnv`. Standard Gymnasium environments have hardcoded physics parameters. We bypassed this restriction by directly accessing the underlying physics engine variables of the `CartPole-v1` class.

**Key capabilities:**
*   **Gravity Modification:** Allows dynamic scaling of $g$ from $1.0 m/s^2$ to $30.0 m/s^2$.
*   **Mass Variation:** Independent control over `masscart` and `masspole`.
*   **Pole Length Scaling:** Altering the pole length directly impacts the moment of inertia and the angular velocity dynamics.

This wrapper allows us to define "Physics Profiles" representing different celestial bodies or mechanical configurations.

### 3.2 System Hyperparameters
To ensure reproducibility, we explicitly define the hyperparameters used for the final trained agent:

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate** | $1 \times 10^{-4}$ | AdamW optimizer learning rate |
| **Batch Size** | 64 | Number of transitions sampled per update |
| **Gamma ($\gamma$)** | 0.99 | Discount factor for future rewards |
| **Memory Size** | 10,000 | Max transitions in Replay Buffer |
| **Target Update Freq** | 1000 steps | Hard update interval for target network |
| **Reward Scale** | 0.01 | Scaling factor to prevent Q-value explosion |
| **Epsilon Decay** | 1.0 $\to$ 0.1 | Exploration rate decay (linear over 1000 steps) |
| **Gradient Clip** | 1.0 | Max norm for gradient clipping |

### 3.3 Training Protocol (Addressing Catastrophic Forgetting)
We encountered significant instability in initial training runs where the agent would learn to solve the task and then immediately unlearn it. We solved this by:
1.  **Reward Scaling:** Dividing the raw reward (+1 per step) by 100.0. This keeps the Q-values in a small range (approx 0-1) rather than exploding to 200+, which helps the neural network weights remain stable.
2.  **Model Checkpointing:** Implementing a "Save Best" mechanism that tracks the rolling average score over 100 episodes and only saves the model weights when a new high score is achieved.

---

## 4. Experiments and Results

### 4.1 Baseline Performance (Earth)
The agent was trained for approximately **1,122 episodes** on the standard configuration (Gravity = 9.8, Mass = 1.0).

*   **Convergence:** The agent began showing consistently high scores (score > 180) around episode 637.
*   **Stability:** After convergence, the Enhanced DQN maintained stable performance without catastrophic forgetting.

*   **Final Score:** The best saved model achieved an average reward of **197.74** over the final 100 training episodes, and a perfect score of **500.0** during dedicated evaluation runs.

![Agent Learning Curve](assets/training_graph.png)
> *Figure 3: Training progress over 1,122 episodes on Earth. The blue line shows raw episode scores (highly variable), while the orange rolling average (50-episode window) clearly demonstrates the learning progression. The horizontal red line at 195 points marks the "solved" threshold. Key observations: (1) Initial random performance around 20-30 points, (2) Gradual improvement starting around episode 300, (3) Consistent performance above the solved threshold from episode 637 onwards, (4) Final stabilization near 200 points with occasional perfect 500-point episodes during evaluation.*


### 4.2 Comparative Adaptation Test
To test generalization, we froze the baseline model and evaluated it zero-shot on a suite of modified environments: varying gravity (Moon, Mars, Jupiter) and changing structural parameters (pole length, cart mass, and timestep $\tau$). No retraining was allowed.

![Adaptation Performance Graph](assets/adaptation_comparison.png)
> *Figure 4: Zero-shot adaptation performance across 7 environments (higher bars = better). Each bar shows the mean score over 10 test episodes, with error bars indicating standard deviation. Color coding: Green bars (Earth, Moon) show perfect/excellent performance (500 points), yellow bars (Mars) show strong performance (429.7), orange bar (Jupiter) shows moderate success (176.6), and red bars (Long Pole, Heavy Cart, Fast Physics) indicate failure scenarios (40-80 points). Notice the dramatic performance cliff between gravity variations (which work well) and structural changes (which cause catastrophic failure).*

![Adaptation Performance Heatmap](assets/adaptation_heatmap.png)
> *Figure 5: Episode-by-episode performance matrix (10 episodes × 7 environments). Each cell's color represents the score for that specific test run: dark green = perfect 500 points, light green = high performance (400+), yellow = moderate (200-400), orange = poor (100-200), red = failure (<100). The heatmap reveals that gravity-based environments (Earth, Moon, Mars) show consistent high performance across all episodes, while structural changes (Long Pole, Heavy Cart, Fast Physics) exhibit erratic, predominantly poor performance with high variability.*

| Environment | Parameter Change | Avg Score (10 eps) | Status |
| :--- | :--- | :--- | :--- |
| **Earth (Baseline)** | None | **500.00** | Solved |
| **Moon (Low Gravity)** | $g = 1.62$ | **500.00** | Solved |
| **Mars (Medium Gravity)** | $g = 3.71$ | **429.70** | Mostly solved |
| **Jupiter (High Gravity)** | $g = 24.79$ | **176.60** | Partially successful |
| **Long Pole** | $length = 1.0$ | **71.20** | Failed |
| **Heavy Cart** | $mass = 2.0$ | **79.20** | Failed |
| **Fast Physics** | $\tau = 0.04$ | **40.20** | Failed |

#### Analysis: Gravity vs. Structural Changes
The agent generalizes remarkably well across **gravity variations**: it maintains perfect performance on the Moon, strong performance on Mars, and partial success on Jupiter, achieving up to 35% of the Earth baseline in a much harsher regime. In contrast, changes to the **structure or timing** of the system (pole length, cart mass, timestep) lead to sharp performance degradation. This suggests that the learned policy is robust to changes in net acceleration but highly sensitive to shifts in system dynamics and control-loop timing.

![Gravity vs Performance Relationship](assets/gravity_relationship.png)
> *Figure 6: Performance vs. gravity acceleration curve showing the non-linear relationship between environmental gravity and agent success. The x-axis shows gravity values in m/s² (Moon: 1.62, Mars: 3.71, Earth: 9.8, Jupiter: 24.79), while the y-axis displays average performance scores. The blue line with circular markers demonstrates: (1) Perfect performance maintained from Moon to Earth gravity (flat plateau at 500 points), (2) Moderate degradation on Mars (429.7 points), and (3) Sharp performance drop on Jupiter (176.6 points). This curve suggests the agent has a "comfort zone" for gravity values and struggles when gravitational forces exceed approximately 3× Earth gravity.*

---

## 5. Demonstration Interface
To communicate these findings effectively, we developed a comprehensive UI using **Streamlit**.

![Live Dashboard Simulation](assets/live_simulation.png)
> *Figure 7: Screenshot of the live Streamlit dashboard during an active CartPole episode. The interface shows: (1) Real-time CartPole visualization with the cart (brown rectangle) and pole (black line) in the center, (2) Environment parameter controls on the left sidebar allowing gravity, mass, and pole length adjustments, (3) Agent decision log on the right showing step-by-step actions and Q-values (e.g., "Step 45: AI chose RIGHT (Confidence: 1.24)"), and (4) Performance metrics displaying current episode progress. This interactive tool allows users to experiment with different physical parameters and observe how the trained agent adapts in real-time.*

### 5.1 Dashboard Features
*   **Live Rendering:** We integrated Matplotlib with Streamlit to draw the CartPole frame-by-frame, providing immediate visual feedback.
*   **Analysis Log:** A scrolling log window displays the agent's "inner monologue": *"Step 45: AI chose RIGHT (Confidence: 1.24)"*. This demystifies the Q-values for non-technical observers.
*   **Experiment Runner:** A one-click "Run Adaptation Experiment" button automates the Earth-Moon-Jupiter comparison and generates a statistical report table.

---

## 6. Conclusion and Future Work
We have successfully developed, trained, and analyzed an Enhanced Deep Q-Network agent for the CartPole environment. Our work validates that:
1.  **Architectural improvements** (Double, Dueling, PER) are essential for stabilizing DRL training.
2.  **Standard RL agents are brittle.** While our agent mastered Earth and the Moon, it failed on Jupiter.

**Future Work:**
To solve the adaptation problem, we propose **Domain Randomization (DR)**. Instead of training on a single gravity value ($g=9.8$), we should train on a distribution $g \sim \mathcal{U}[1.0, 30.0]$. As highlighted by Tobin et al. (2017), this approach forces the agent to learn a robust policy that treats physical parameters as latent variables, baking adaptability into the training process itself.

---

## References

1.  Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529-533. [https://doi.org/10.1038/nature14236](https://doi.org/10.1038/nature14236)

2.  Van Hasselt, H., Guez, A., & Silver, D. (2016). Deep Reinforcement Learning with Double Q-learning. *Proceedings of the AAAI Conference on Artificial Intelligence*, 30(1). [https://doi.org/10.1609/aaai.v30i1.10295](https://doi.org/10.1609/aaai.v30i1.10295)

3.  Wang, Z., Schaul, T., Hessel, M., et al. (2016). Dueling Network Architectures for Deep Reinforcement Learning. *International Conference on Machine Learning (ICML)*. [https://arxiv.org/abs/1511.06581](https://arxiv.org/abs/1511.06581)

4.  Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2015). Prioritized Experience Replay. *International Conference on Learning Representations (ICLR)*. [https://arxiv.org/abs/1511.05952](https://arxiv.org/abs/1511.05952)

5.  Tobin, J., et al. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*.

6.  Towers, M., et al. (2023). Gymnasium: A Standard Interface for Reinforcement Learning Environments. [https://gymnasium.farama.org/](https://gymnasium.farama.org/)
