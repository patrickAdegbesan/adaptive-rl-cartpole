import sys
import os
import torch
import numpy as np
import gymnasium as gym
import yaml

# Ensure src is in path
sys.path.append(os.path.abspath("."))

from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv
from src.agents.enhanced_dqn_agent import EnhancedDQNAgent

def inspect_learning_loop():
    print("\n--- Inspecting Learning Loop ---")
    
    # 1. Config
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    env = AdaptiveCartPoleEnv()
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = EnhancedDQNAgent(state_size, action_size, config['agent'], seed=42)
    
    # 2. Inspect State Ranges
    print("\nInspecting State Values (Random Actions):")
    state, _ = env.reset()
    states_collected = []
    for _ in range(100):
        states_collected.append(state)
        action = env.action_space.sample()
        state, reward, done, truncated, _ = env.step(action)
        if done or truncated:
            state, _ = env.reset()
    
    states_collected = np.array(states_collected)
    print(f"State Min: {states_collected.min(axis=0)}")
    print(f"State Max: {states_collected.max(axis=0)}")
    print(f"State Mean: {states_collected.mean(axis=0)}")
    print(f"State Std: {states_collected.std(axis=0)}")
    
    # 3. Fill Buffer and Inspect Sampling
    print("\nFilling Buffer...")
    state, _ = env.reset()
    for _ in range(200):
        action = agent.act(state, eps=1.0)
        next_state, reward, done, truncated, _ = env.step(action)
        agent.memory.add(state, action, reward, next_state, done)
        state = next_state
        if done or truncated:
            state, _ = env.reset()
            
    print(f"Buffer Size: {len(agent.memory)}")
    
    # 4. Inspect Training Step
    print("\nInspecting Training Step (Loss & Targets):")
    if agent.use_per:
        experiences = agent.memory.sample(agent.per_beta)
    else:
        experiences = agent.memory.sample()
        
    states, actions, rewards, next_states, dones = experiences[:5] # Common to both
    
    # Step into learn logic manually
    with torch.no_grad():
        # Get max predicted Q values (for next states) from target model
        if agent.use_double_dqn:
            local_argmax_actions = agent.qnetwork_local(next_states).argmax(dim=1).unsqueeze(1)
            Q_targets_next = agent.qnetwork_target(next_states).gather(1, local_argmax_actions)
        else:
            Q_targets_next = agent.qnetwork_target(next_states).max(1)[0].unsqueeze(1)
            
        Q_targets = rewards + (config['agent']['gamma'] * Q_targets_next * (1 - dones))
        Q_expected = agent.qnetwork_local(states).gather(1, actions)
        
    print(f"Avg Q_expected: {Q_expected.mean().item():.4f}")
    print(f"Avg Q_targets: {Q_targets.mean().item():.4f}")
    print(f"TD Target Range: [{Q_targets.min().item():.4f}, {Q_targets.max().item():.4f}]")
    
    # 5. Check Gradients
    print("\nChecking Gradients...")
    agent.qnetwork_local.zero_grad()
    if agent.use_per:
        states, actions, rewards, next_states, dones, indexes, weights = agent.memory.sample(agent.per_beta)
    else:
        states, actions, rewards, next_states, dones = agent.memory.sample()
        weights = torch.ones_like(rewards)
        
    # Full learn call
    agent.learn(experiences, config['agent']['gamma'])
    
    # Check if weights updated
    grad_norm = 0
    for p in agent.qnetwork_local.parameters():
        if p.grad is not None:
            grad_norm += p.grad.data.norm(2).item()
    print(f"Gradient Norm: {grad_norm:.6f}")

if __name__ == "__main__":
    inspect_learning_loop()
