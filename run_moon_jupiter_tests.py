import numpy as np
import torch
from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv
from src.agents.enhanced_dqn_agent import EnhancedDQNAgent
import yaml

def test_environment(env, agent, gravity, name, num_episodes=10):
    """Test agent in specific gravity environment"""
    scores = []
    
    env.change_parameters(gravity=gravity)
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        steps = 0
        
        while not done and steps < 500:
            action = agent.act(state, eps=0.0)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            state = next_state
            steps += 1
        
        scores.append(total_reward)
        print(f"{name} - Episode {episode + 1}: {total_reward:.1f}")
    
    avg_score = np.mean(scores)
    print(f"\n{name} Average: {avg_score:.2f}\n")
    return avg_score, scores

def main():
    # Load config
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Initialize environment and agent
    env = AdaptiveCartPoleEnv()
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    agent = EnhancedDQNAgent(state_size, action_size, config['agent'], seed=0)
    
    # Load best model
    model_path = "data/models/baseline_model_best.pth"
    agent.load(model_path)
    print(f"Loaded model from: {model_path}\n")
    
    print("="*70)
    print("MOON AND JUPITER ADAPTATION TEST")
    print("Testing zero-shot transfer to different gravity environments")
    print("="*70)
    print()
    
    # Test Earth (baseline)
    earth_score, earth_scores = test_environment(env, agent, 9.8, "Earth (Default)", 10)
    
    # Test Moon (low gravity)
    moon_score, moon_scores = test_environment(env, agent, 1.62, "Moon (Low Gravity)", 10)
    
    # Test Jupiter (high gravity)  
    jupiter_score, jupiter_scores = test_environment(env, agent, 24.79, "Jupiter (High Gravity)", 10)
    
    print("="*70)
    print("FINAL RESULTS:")
    print("="*70)
    print(f"Earth (g=9.8 m/s²):     {earth_score:.2f} (baseline)")
    print(f"Moon (g=1.62 m/s²):     {moon_score:.2f} ({moon_score/earth_score*100:.1f}% of baseline)")
    print(f"Jupiter (g=24.79 m/s²): {jupiter_score:.2f} ({jupiter_score/earth_score*100:.1f}% of baseline)")
    print("="*70)
    
    # Analysis
    print("\nANALYSIS:")
    if moon_score > 450:
        print(f"✅ Moon: EXCELLENT - Agent handles low gravity very well!")
    elif moon_score > earth_score:
        print(f"✅ Moon: GOOD - Agent performs better in low gravity")
    else:
        print(f"⚠️  Moon: Performance degraded despite easier physics")
    
    if jupiter_score > 150:
        print(f"✅ Jupiter: GOOD - Agent adapts reasonably to high gravity")
    elif jupiter_score > 50:
        print(f"⚠️  Jupiter: POOR - Significant performance degradation")
    else:
        print(f"❌ Jupiter: FAILED - Catastrophic performance collapse")
    
    # Save results
    import json
    results = {
        "Earth": {
            "gravity": 9.8,
            "avg_score": float(earth_score),
            "scores": [float(s) for s in earth_scores]
        },
        "Moon": {
            "gravity": 1.62,
            "avg_score": float(moon_score),
            "scores": [float(s) for s in moon_scores]
        },
        "Jupiter": {
            "gravity": 24.79,
            "avg_score": float(jupiter_score),
            "scores": [float(s) for s in jupiter_scores]
        }
    }
    
    output_file = "data/results/moon_jupiter_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_file}")
    print("\nYou can now update the paper with these REAL results!")

if __name__ == "__main__":
    main()
