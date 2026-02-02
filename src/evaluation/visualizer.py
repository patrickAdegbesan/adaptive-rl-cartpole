import matplotlib.pyplot as plt
import numpy as np
import json
import os

class Visualizer:
    def __init__(self, results_dir="data/results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)

    def plot_learning_curve(self, scores_file="training_scores.npy", save_name="learning_curve.png"):
        try:
            scores = np.load(os.path.join(self.results_dir, scores_file))
            plt.figure(figsize=(10, 6))
            plt.plot(np.arange(len(scores)), scores)
            plt.ylabel('Score')
            plt.xlabel('Episode')
            plt.title('Training Learning Curve')
            plt.grid(True)
            plt.savefig(os.path.join(self.results_dir, save_name))
            plt.close()
            print(f"Saved learning curve to {save_name}")
        except FileNotFoundError:
            print(f"Could not find {scores_file} to plot.")

    def plot_adaptation_comparison(self, results_file="adaptation_results.json", save_name="adaptation_comparison.png"):
        try:
            with open(os.path.join(self.results_dir, results_file), 'r') as f:
                data = json.load(f)
            
            scenarios = [d['variation'] for d in data]
            ft_recovery = [d['fine_tune_recovery_episodes'] for d in data]
            sc_recovery = [d['scratch_recovery_episodes'] for d in data]
            
            x = np.arange(len(scenarios))
            width = 0.35
            
            plt.figure(figsize=(12, 6))
            plt.bar(x - width/2, ft_recovery, width, label='Fine-tuning')
            plt.bar(x + width/2, sc_recovery, width, label='Scratch')
            
            plt.ylabel('Episodes to Recover')
            plt.title('Adaptation Speed: Fine-tuning vs Scratch')
            plt.xticks(x, scenarios)
            plt.legend()
            
            plt.savefig(os.path.join(self.results_dir, save_name))
            plt.close()
            print(f"Saved adaptation comparison to {save_name}")
            
        except FileNotFoundError:
            print(f"Could not find {results_file} to plot.")

if __name__ == "__main__":
    vis = Visualizer()
    vis.plot_learning_curve()
    vis.plot_adaptation_comparison()
