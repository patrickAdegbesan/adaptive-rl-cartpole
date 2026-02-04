
import matplotlib.pyplot as plt
import json
import os
import numpy as np

def plot_adaptation():
    # Load actual data from JSON file
    try:
        with open('data/results/adaptation_results.json', 'r') as f:
            data = json.load(f)
        
        scenarios = ['Earth (Baseline)']
        scores = [197.74]  # Baseline from training
        
        # Add actual test results
        for item in data:
            scenarios.append(item['variation'])
            scores.append(item['zero_shot_score'])
        
        colors = ['green'] + ['red'] * len(data)
    except FileNotFoundError:
        print("Warning: adaptation_results.json not found, using fallback data")
        scenarios = ['Earth (Baseline)', 'High Gravity', 'Long Pole', 'Heavy Cart', 'Fast Physics']
        scores = [197.74, 8.90, 13.10, 12.20, 5.30] 
        colors = ['green', 'red', 'red', 'red', 'red']

    plt.figure(figsize=(10, 6))
    bars = plt.bar(scenarios, scores, color=colors, alpha=0.8)
    
    plt.ylabel('Average Score (10 episodes)', fontsize=12)
    plt.title('Zero-Shot Adaptation: Performance Drop in Modified Environments', fontsize=14)
    plt.axhline(y=195, color='gray', linestyle='--', label='Success Threshold (195)')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 2,
                 f'{height:.1f}',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    
    # Save to docs/assets
    output_path = 'docs/assets/adaptation_graph.png'
    plt.savefig(output_path, dpi=300)
    print(f"Graph saved to {output_path}")

if __name__ == "__main__":
    plot_adaptation()
