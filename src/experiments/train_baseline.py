import yaml
# import gym # Removed incorrect import
import numpy as np
import torch
import os
from collections import deque
import matplotlib.pyplot as plt

# Fix for gym environment registration if needed
import gymnasium as gym

from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv
from src.agents.enhanced_dqn_agent import EnhancedDQNAgent

import argparse

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, help="Path to model checkpoint to resume from")
    args = parser.parse_args()

    # Load config
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Create directories
    os.makedirs("data/models", exist_ok=True)
    os.makedirs("data/results", exist_ok=True)

    # Initialize environment and agent
    env = AdaptiveCartPoleEnv()
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    agent = EnhancedDQNAgent(state_size, action_size, config['agent'], seed=0)

    if args.resume:
        if os.path.exists(args.resume):
            agent.load(args.resume)
            print(f"Resuming from checkpoint: {args.resume}")
        else:
            print(f"Warning: Checkpoint {args.resume} not found. Starting from scratch.")

    # Training Loop
    n_episodes = config['training']['episodes']
    max_t = config['training']['max_steps']
    target_score = config['training']['target_score']
    warmup_steps = config['training'].get('warmup_steps', 500)
    
    scores = []
    scores_window = deque(maxlen=100)
    best_avg_score = -np.inf
    
    epsilon = config['agent']['epsilon']
    epsilon_decay = config['agent']['epsilon_decay']
    epsilon_min = config['agent']['epsilon_min']

    total_steps = 0
    print(f"Starting training (Warmup: {warmup_steps} steps)...")
    for i_episode in range(1, n_episodes + 1):
        state, _ = env.reset()
        score = 0
        for t in range(max_t):
            # Act
            if total_steps < warmup_steps:
                action = env.action_space.sample()
            else:
                action = agent.act(state, epsilon)
            
            # Step
            next_state, reward, done, truncated, _ = env.step(action)
            
            # Only learn after warmup
            if total_steps >= warmup_steps:
                agent.step(state, action, reward, next_state, done)
                epsilon = max(epsilon_min, epsilon * epsilon_decay)
            else:
                agent.memory.add(state, action, reward, next_state, done)

            state = next_state
            score += reward
            total_steps += 1
            if done or truncated:
                break 
        
        scores_window.append(score)
        scores.append(score)
        
        avg_score = np.mean(scores_window)
        
        # Save Best Model Logic
        if i_episode >= 100 and avg_score > best_avg_score:
            best_avg_score = avg_score
            agent.save("data/models/baseline_model_best.pth")
            print(f"\rEpisode {i_episode}\tNew Best Avg Score: {best_avg_score:.2f} (Saving...)", end="")
        
        if i_episode % config['training']['log_freq'] == 0:
            print(f'\nEpisode {i_episode}\tAvg Score: {avg_score:.2f}\tEps: {epsilon:.3f}\tSteps: {total_steps}')
            
        if avg_score >= target_score:
            print(f'\nEnvironment solved in {i_episode} episodes!\tAverage Score: {avg_score:.2f}')
            agent.save("data/models/baseline_model.pth")
            break

    # Save final model if not solved (collapsed or ended)
    agent.save("data/models/baseline_model_final.pth")
    
    # Save scores
    np.save("data/results/training_scores.npy", np.array(scores))
    print("\nTraining completed. Best average score achieved:", best_avg_score)

if __name__ == "__main__":
    train()
