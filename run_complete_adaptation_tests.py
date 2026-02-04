"""
Complete Adaptation Test Suite
Runs all adaptation scenarios and generates comprehensive results
"""
import numpy as np
import torch
from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv
from src.agents.enhanced_dqn_agent import EnhancedDQNAgent
import yaml
import json
import os

def test_scenario(env, agent, params, name, num_episodes=10):
    """Test agent in a specific environment configuration"""
    scores = []
    
    # Apply parameters
    env.change_parameters(**params)
    
    print(f"\nTesting: {name}")
    print(f"Parameters: {params}")
    print("-" * 60)
    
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
        print(f"  Episode {episode + 1:2d}: {total_reward:6.1f} (steps: {steps})")
    
    avg_score = np.mean(scores)
    std_score = np.std(scores)
    success_rate = sum(1 for s in scores if s >= 195) / len(scores)
    
    print(f"\n  Average: {avg_score:.2f} ± {std_score:.2f}")
    print(f"  Success Rate: {success_rate*100:.1f}% (>= 195 points)")
    
    return {
        'variation': name,
        'params': params,
        'zero_shot_score': float(avg_score),
        'zero_shot_std': float(std_score),
        'zero_shot_success_rate': float(success_rate),
        'individual_scores': [float(s) for s in scores]
    }

def main():
    print("=" * 70)
    print("COMPREHENSIVE ADAPTATION TEST SUITE")
    print("Zero-Shot Transfer to Modified Environments")
    print("=" * 70)
    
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
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the baseline model first using: python src/experiments/train_baseline.py")
        return
    
    agent.load(model_path)
    print(f"\n✓ Loaded trained model from: {model_path}")
    
    # Test baseline first
    print("\n" + "=" * 70)
    print("BASELINE PERFORMANCE (Earth - Default Configuration)")
    print("=" * 70)
    baseline_result = test_scenario(env, agent, {}, "Earth (Baseline)", 10)
    
    # Define test scenarios
    scenarios = [
        {
            'name': 'Moon (Low Gravity)',
            'params': {'gravity': 1.62},
            'description': 'Low gravity environment (1/6th of Earth)'
        },
        {
            'name': 'Jupiter (High Gravity)',
            'params': {'gravity': 24.79},
            'description': 'High gravity environment (2.5x Earth)'
        },
        {
            'name': 'Mars (Medium Gravity)',
            'params': {'gravity': 3.71},
            'description': 'Medium-low gravity (38% of Earth)'
        },
        {
            'name': 'Long Pole',
            'params': {'length': 1.0},
            'description': 'Doubled pole length (affects momentum)'
        },
        {
            'name': 'Heavy Cart',
            'params': {'masscart': 2.0},
            'description': 'Doubled cart mass (affects acceleration)'
        },
        {
            'name': 'Fast Physics',
            'params': {'tau': 0.04},
            'description': 'Doubled timestep (control loop latency)'
        }
    ]
    
    # Run all scenarios
    print("\n" + "=" * 70)
    print("ADAPTATION TESTS")
    print("=" * 70)
    
    results = []
    for scenario in scenarios:
        result = test_scenario(env, agent, scenario['params'], scenario['name'], 10)
        result['description'] = scenario['description']
        results.append(result)
    
    # Save results
    output_file = 'data/results/adaptation_results_complete.json'
    with open(output_file, 'w') as f:
        json.dump({
            'baseline': baseline_result,
            'adaptations': results,
            'metadata': {
                'model_path': model_path,
                'test_episodes_per_scenario': 10,
                'max_steps_per_episode': 500
            }
        }, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY OF RESULTS")
    print("=" * 70)
    
    print(f"\n{'Environment':<25} {'Avg Score':>12} {'Success %':>12} {'vs Baseline':>12}")
    print("-" * 70)
    
    baseline_score = baseline_result['zero_shot_score']
    print(f"{'Earth (Baseline)':<25} {baseline_score:>12.2f} {baseline_result['zero_shot_success_rate']*100:>11.1f}% {'-':>12}")
    
    for result in results:
        score = result['zero_shot_score']
        success = result['zero_shot_success_rate'] * 100
        vs_baseline = (score / baseline_score * 100) if baseline_score > 0 else 0
        print(f"{result['variation']:<25} {score:>12.2f} {success:>11.1f}% {vs_baseline:>11.1f}%")
    
    print("\n" + "=" * 70)
    print(f"✓ Complete results saved to: {output_file}")
    print("✓ Run 'python scripts/plot_adaptation.py' to visualize")
    print("=" * 70)

if __name__ == "__main__":
    main()
