import sys
import os
import numpy as np
import gymnasium as gym

# Ensure src is in path
sys.path.append(os.path.abspath("."))

from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv

def test_random_agent(episodes=10):
    env = AdaptiveCartPoleEnv()
    scores = []
    print(f"\n--- Testing Random Agent ({episodes} episodes) ---")
    for i in range(episodes):
        state, _ = env.reset()
        score = 0
        done = False
        truncated = False
        while not (done or truncated):
            action = env.action_space.sample()
            state, reward, done, truncated, _ = env.step(action)
            score += reward
        scores.append(score)
    avg = np.mean(scores)
    print(f"Average Random Score: {avg}")
    return avg

def test_heuristic_agent(episodes=10):
    """
    Simple Bang-Bang Controller:
    Push left if pole leans left, else right.
    State: [cart_pos, cart_vel, pole_angle, pole_angular_vel]
    pole_angle < 0 means leaning left.
    """
    env = AdaptiveCartPoleEnv()
    scores = []
    print(f"\n--- Testing Heuristic (Bang-Bang) Agent ({episodes} episodes) ---")
    for i in range(episodes):
        state, _ = env.reset()
        score = 0
        done = False
        truncated = False
        while not (done or truncated):
            # state[2] is pole angle
            action = 0 if state[2] < 0 else 1
            state, reward, done, truncated, _ = env.step(action)
            score += reward
        scores.append(score)
    avg = np.mean(scores)
    print(f"Average Heuristic Score: {avg}")
    return avg

if __name__ == "__main__":
    rs = test_random_agent()
    hs = test_heuristic_agent()
    
    if hs > 100:
        print("\n✓ Environment and interaction loop are sound.")
    else:
        print("\n✗ Heuristic failed. Problem with environment or state values.")
