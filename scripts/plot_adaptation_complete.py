"""
Generate comprehensive adaptation visualizations from real test data
"""
import matplotlib.pyplot as plt
import json
import numpy as np
import os

def plot_adaptation_comparison():
    """Create bar chart comparing all adaptation scenarios"""
    
    # Load complete results
    with open('data/results/adaptation_results_complete.json', 'r') as f:
        data = json.load(f)
    
    baseline = data['baseline']
    adaptations = data['adaptations']
    
    # Prepare data
    scenarios = ['Earth\n(Baseline)']
    scores = [baseline['zero_shot_score']]
    errors = [baseline['zero_shot_std']]
    colors = ['#2ecc71']  # Green for baseline
    
    for item in adaptations:
        name = item['variation'].replace(' ', '\n')
        scenarios.append(name)
        scores.append(item['zero_shot_score'])
        errors.append(item['zero_shot_std'])
        
        # Color based on performance
        if item['zero_shot_score'] >= 400:
            colors.append('#2ecc71')  # Green - excellent
        elif item['zero_shot_score'] >= 195:
            colors.append('#f39c12')  # Orange - passing
        elif item['zero_shot_score'] >= 100:
            colors.append('#e67e22')  # Dark orange - struggling
        else:
            colors.append('#e74c3c')  # Red - failing
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(scenarios))
    bars = ax.bar(x, scores, yerr=errors, color=colors, alpha=0.8, 
                   capsize=5, edgecolor='black', linewidth=1.5)
    
    # Customize
    ax.set_ylabel('Average Score (10 episodes)', fontsize=14, fontweight='bold')
    ax.set_title('Zero-Shot Adaptation: Agent Performance Across Environments', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=10)
    ax.axhline(y=500, color='gray', linestyle=':', alpha=0.5, label='Maximum (500)')
    ax.axhline(y=195, color='blue', linestyle='--', linewidth=2, label='Solved Threshold (195)')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 550)
    
    # Add value labels on bars
    for i, (bar, score, std) in enumerate(zip(bars, scores, errors)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std + 10,
                f'{score:.1f}±{std:.1f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Save
    output_path = 'docs/assets/adaptation_comparison.png'
    os.makedirs('docs/assets', exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    
    return fig

def plot_adaptation_heatmap():
    """Create performance heatmap showing success patterns"""
    
    with open('data/results/adaptation_results_complete.json', 'r') as f:
        data = json.load(f)
    
    baseline = data['baseline']
    adaptations = data['adaptations']
    
    # Prepare episode-by-episode data
    all_scenarios = [baseline] + adaptations
    scenario_names = ['Earth'] + [a['variation'] for a in adaptations]
    
    # Create matrix of scores
    scores_matrix = []
    for scenario in all_scenarios:
        scores_matrix.append(scenario['individual_scores'])
    
    scores_matrix = np.array(scores_matrix)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    
    im = ax.imshow(scores_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=500)
    
    # Set ticks
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(len(scenario_names)))
    ax.set_xticklabels([f'Ep {i+1}' for i in range(10)])
    ax.set_yticklabels(scenario_names)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Episode Score', rotation=270, labelpad=20, fontsize=12)
    
    # Add text annotations
    for i in range(len(scenario_names)):
        for j in range(10):
            text = ax.text(j, i, f'{scores_matrix[i, j]:.0f}',
                          ha="center", va="center", color="black", fontsize=8)
    
    ax.set_title('Episode-by-Episode Performance Across Environments', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Episode Number', fontsize=12)
    ax.set_ylabel('Environment', fontsize=12)
    
    plt.tight_layout()
    
    output_path = 'docs/assets/adaptation_heatmap.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    
    return fig

def plot_gravity_relationship():
    """Plot performance vs gravity to show relationship"""
    
    with open('data/results/adaptation_results_complete.json', 'r') as f:
        data = json.load(f)
    
    # Extract gravity-based tests
    gravity_tests = [
        (9.8, data['baseline']['zero_shot_score'], data['baseline']['zero_shot_std'], 'Earth'),
    ]
    
    for item in data['adaptations']:
        if 'gravity' in item['params']:
            gravity_tests.append((
                item['params']['gravity'],
                item['zero_shot_score'],
                item['zero_shot_std'],
                item['variation']
            ))
    
    # Sort by gravity
    gravity_tests.sort(key=lambda x: x[0])
    
    gravities = [g[0] for g in gravity_tests]
    scores = [g[1] for g in gravity_tests]
    stds = [g[2] for g in gravity_tests]
    names = [g[3] for g in gravity_tests]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.errorbar(gravities, scores, yerr=stds, fmt='o-', markersize=10, 
                linewidth=2, capsize=5, color='#3498db')
    
    # Add labels for each point
    for g, s, name in zip(gravities, scores, names):
        ax.annotate(name, (g, s), textcoords="offset points", 
                   xytext=(0,10), ha='center', fontsize=9, fontweight='bold')
    
    ax.axhline(y=195, color='green', linestyle='--', label='Solved Threshold')
    ax.axvline(x=9.8, color='gray', linestyle=':', alpha=0.5, label='Earth Gravity')
    
    ax.set_xlabel('Gravity (m/s²)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Score', fontsize=12, fontweight='bold')
    ax.set_title('Agent Performance vs Gravitational Acceleration', 
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    
    output_path = 'docs/assets/gravity_relationship.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    
    return fig

def main():
    print("="*70)
    print("GENERATING ADAPTATION VISUALIZATIONS")
    print("="*70)
    print()
    
    # Generate all plots
    plot_adaptation_comparison()
    plot_adaptation_heatmap()
    plot_gravity_relationship()
    
    print()
    print("="*70)
    print("✓ All adaptation graphs generated successfully!")
    print("  Location: docs/assets/")
    print("="*70)

if __name__ == "__main__":
    main()
