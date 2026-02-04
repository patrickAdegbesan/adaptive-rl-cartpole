
import numpy as np
import matplotlib.pyplot as plt

def plot_training_curve():
    # Load scores
    try:
        scores = np.load('data/results/training_scores.npy')
    except FileNotFoundError:
        print("Error: training_scores.npy not found.")
        return

    # Calculate rolling average (window 50)
    window_size = 50
    rolling_avg = []
    for i in range(len(scores)):
        start = max(0, i - window_size)
        rolling_avg.append(np.mean(scores[start:i+1]))

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(scores, color='lightblue', alpha=0.3, label='Episode Score')
    plt.plot(rolling_avg, color='darkblue', linewidth=2, label=f'Rolling Avg ({window_size})')
    
    plt.title('Agent Learning Curve (Earth Training)', fontsize=14)
    plt.xlabel('Episodes', fontsize=12)
    plt.ylabel('Total Reward', fontsize=12)
    plt.axhline(y=195, color='green', linestyle='--', label='Solved Threshold (195)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save
    plt.savefig('docs/assets/training_graph.png', dpi=100)
    print("Graph saved to docs/assets/training_graph.png")

if __name__ == "__main__":
    plot_training_curve()
