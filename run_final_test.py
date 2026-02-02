import sys
import os
import torch
import numpy as np

sys.path.append(os.path.abspath("."))

from src.agents.enhanced_dqn_agent import EnhancedDQNAgent
from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv
import yaml

def validate_fixes():
    print("=" * 60)
    print("VALIDATION: Testing Stability Fixes")
    print("=" * 60)
    
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    env = AdaptiveCartPoleEnv()
    agent = EnhancedDQNAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
        config=config['agent'],
        seed=42
    )

    print("\nTesting 10 episodes with FIXED agent...")
    print("-" * 60)
    
    for ep in range(10):
        state, _ = env.reset()
        total_reward = 0
        done = False
        truncated = False
        steps = 0
        
        while not (done or truncated) and steps < 500:
            action = agent.act(state, eps=0.5)  # Some exploration
            next_state, reward, done, truncated, _ = env.step(action)
            
            # Agent stores SCALED rewards internally
            agent.step(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
        
        print(f"Episode {ep+1}: Reward = {total_reward:.1f}")
        
        # Train and check stability every 2 episodes
        if ep % 2 == 0 and len(agent.memory) > agent.batch_size:
            # Get a few training updates
            losses = []
            for _ in range(5):
                experiences = agent.memory.sample(agent.per_beta) if agent.use_per else agent.memory.sample()
                # Manually call learn to get loss (normally happens in step)
                if agent.use_per:
                    states, actions, rewards, next_states, dones, indexes, weights = experiences
                else:
                    states, actions, rewards, next_states, dones = experiences
                    weights = torch.ones_like(rewards)
                
                # Compute Q-values
                Q_expected = agent.qnetwork_local(states).gather(1, actions)
                
                if agent.use_double_dqn:
                    local_argmax_actions = agent.qnetwork_local(next_states).detach().argmax(dim=1).unsqueeze(1)
                    Q_targets_next = agent.qnetwork_target(next_states).detach().gather(1, local_argmax_actions)
                else:
                    Q_targets_next = agent.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(1)
                    
                Q_targets = rewards + (agent.gamma * Q_targets_next * (1 - dones))
                
                import torch.nn.functional as F
                loss = (weights * F.smooth_l1_loss(Q_expected, Q_targets, reduction='none')).mean()
                losses.append(loss.item())
            
            avg_loss = np.mean(losses)
            print(f"  → Training Loss (avg of 5 batches): {avg_loss:.6f}")
            
            # Check Q-values are small
            with torch.no_grad():
                test_state = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                q_vals = agent.qnetwork_local(test_state)
                print(f"  → Q-value check: [{q_vals[0, 0].item():.3f}, {q_vals[0, 1].item():.3f}]")
                
                # Validate Q-values are in reasonable range
                if abs(q_vals.max().item()) > 10:
                    print("  ⚠️  WARNING: Q-values are large! May still explode.")
                elif abs(q_vals.max().item()) < 0.001:
                    print("  ⚠️  WARNING: Q-values are too small. Network may not be learning.")
                else:
                    print("  ✅ Q-values are in a healthy range.")

    print("\n" + "=" * 60)
    print("VALIDATION COMPLETE")
    print("=" * 60)
    print("\n✅ If loss is small (0.001 to 0.1) and Q-values are reasonable (-5 to +5),")
    print("   the fixes are working. Proceed to full training.")
    print("❌ If loss is NaN or Q-values are huge (>50), further investigation needed.")

if __name__ == "__main__":
    validate_fixes()
