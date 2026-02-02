import sys
import torch
import numpy as np
import os

# Ensure src is in path
sys.path.append(os.path.abspath("."))

from src.agents.enhanced_dqn_agent import EnhancedDQNAgent
from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv

def debug_pipeline():
    print("Testing agent initialization...")
    env = AdaptiveCartPoleEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    config = {
        'use_double_dqn': True,
        'use_dueling': True,
        'use_per': True,
        'batch_size': 32,
        'buffer_size': 1000,
        'learning_rate': 1e-3,
        'gamma': 0.99,
        'update_target_every': 1,
        'per_alpha': 0.6,
        'fc1_units': 64,
        'fc2_units': 64
    }
    
    agent = EnhancedDQNAgent(state_size=state_dim, action_size=action_dim, config=config, seed=42)
    print("✓ Agent created.")

    # 2. Test a single step
    print("\nTesting a single training step...")
    state, _ = env.reset()
    # In my API, act returns an action
    action = agent.act(state, eps=0.5) 
    next_state, reward, done, truncated, _ = env.step(action)

    # Store experience (step function handles adding to memory in my API)
    agent.step(state, action, reward, next_state, done)
    
    print(f"✓ Stored experience: s[{state.shape}], a[{action}], r[{reward}]")
    print(f"✓ Buffer size: {len(agent.memory)}")

    # 3. Try to train from the buffer
    print("\nFilling replay buffer...")
    state, _ = env.reset()
    for i in range(50):  # Fill buffer
        action = agent.act(state, eps=1.0)
        next_state, reward, done, truncated, _ = env.step(action)
        agent.step(state, action, reward, next_state, done)
        state = next_state
        if done or truncated:
            state, _ = env.reset()

    print(f"Buffer filled. Size: {len(agent.memory)}")
    print("Attempting to trigger learning...")
    
    # Trigger a learn step explicitly or via step
    # agent.step calls learn if enough samples and update time matched
    # Let's call learn manually to verify it doesn't crash
    if agent.use_per:
        experiences = agent.memory.sample(agent.per_beta)
    else:
        experiences = agent.memory.sample()
    
    try:
        agent.learn(experiences, config['gamma'])
        print("✓ Training step successful (no crash in backward pass).")
    except Exception as e:
        print(f"✗ Training step failed: {e}")
        import traceback
        traceback.print_exc()

    # 4. Check model save/load
    print("\nTesting model save/load...")
    test_save_path = 'data/models/test_model.pth'
    os.makedirs('data/models', exist_ok=True)
    agent.save(test_save_path)
    
    agent2 = EnhancedDQNAgent(state_size=state_dim, action_size=action_dim, config=config, seed=42)
    try:
        agent2.load(test_save_path)
        print("✓ Model save/load cycle completed.")
    except Exception as e:
        print(f"✗ Model load failed: {e}")

    print("\nDebug complete.")

if __name__ == "__main__":
    debug_pipeline()
