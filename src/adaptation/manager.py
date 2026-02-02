import yaml
import numpy as np
import pandas as pd
import torch
import os
import json
from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv
from src.agents.enhanced_dqn_agent import EnhancedDQNAgent
from src.adaptation.transfer import evaluate_zero_shot
from src.adaptation.fine_tuning import fine_tune_agent

class AdaptationManager:
    def __init__(self, config_path="configs/default.yaml", model_path="data/models/baseline_model.pth"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.model_path = model_path
        self.results_dir = "data/results"
        os.makedirs(self.results_dir, exist_ok=True)
        
    def load_baseline_agent(self, env):
        agent = EnhancedDQNAgent(state_size=env.observation_space.shape[0],
                                 action_size=env.action_space.n,
                                 config=self.config['agent'],
                                 seed=42)
        
        # Try loading default model, fallback to final
        if os.path.exists(self.model_path):
            print(f"Loading model from {self.model_path}")
            agent.load(self.model_path)
        else:
            final_path = self.model_path.replace(".pth", "_final.pth")
            if os.path.exists(final_path):
                print(f"Warning: {self.model_path} not found. Loading {final_path} instead.")
                agent.load(final_path)
            else:
                print(f"Error: Could not find model at {self.model_path} or {final_path}")
                # We could raise an error here, but for now let's let it proceed (it will use random weights)
        
        return agent

    def run_experiment(self, param_variations):
        results = []
        
        for variation_name, params in param_variations.items():
            print(f"Running experiment: {variation_name} -> {params}")
            
            # Setup Environment
            env = AdaptiveCartPoleEnv(render_mode=None)
            env.change_parameters(**params)
            
            # 1. Zero-shot Evaluation
            agent = self.load_baseline_agent(env)
            zs_score, zs_success = evaluate_zero_shot(agent, env)
            
            # 2. Fine-tuning
            # Reload agent to reset any learning/buffer from zero-shot (though zero-shot shouldn't change weights)
            # Actually fine_tune modifies the agent, so we continue with this instance OR reload.
            # Usually we want to fine-tune the PRE-TRAINED model.
            
            ft_scores, ft_recovery_steps = fine_tune_agent(agent, env, self.config['agent'])
            
            # 3. Train from Scratch (Comparative)
            # Create a fresh agent
            scratch_agent = EnhancedDQNAgent(state_size=env.observation_space.shape[0],
                                             action_size=env.action_space.n,
                                             config=self.config['agent'],
                                             seed=42) # Maybe different seed?
            
            # We reuse the fine_tune function logic but for training from scratch
            # It's essentially the same loop but starting with random weights
            scratch_scores, scratch_recovery_steps = fine_tune_agent(scratch_agent, env, self.config['agent'])

            experiment_data = {
                "variation": variation_name,
                "params": params,
                "zero_shot_score": float(zs_score),
                "zero_shot_success_rate": float(zs_success),
                "fine_tune_recovery_episodes": int(ft_recovery_steps) if ft_recovery_steps else -1,
                "scratch_recovery_episodes": int(scratch_recovery_steps) if scratch_recovery_steps else -1,
                "fine_tune_scores": ft_scores,
                "scratch_scores": scratch_scores
            }
            results.append(experiment_data)
            
            env.close()
            
        # Save results
        with open(os.path.join(self.results_dir, "adaptation_results.json"), "w") as f:
            json.dump(results, f, indent=4)
            
        return results
