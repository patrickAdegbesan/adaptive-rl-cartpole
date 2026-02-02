import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import torch
import yaml
import os
from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv
from src.agents.enhanced_dqn_agent import EnhancedDQNAgent

def record_demo():
    # Load config
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Setup environment with video recording
    video_folder = "docs/videos"
    os.makedirs(video_folder, exist_ok=True)
    
    # We use a render_mode that allows recording
    env = AdaptiveCartPoleEnv(render_mode="rgb_array")
    env = RecordVideo(env, video_folder=video_folder, episode_trigger=lambda x: True, name_prefix="adaptation_demo")

    agent = EnhancedDQNAgent(state_size=env.observation_space.shape[0],
                             action_size=env.action_space.n,
                             config=config['agent'],
                             seed=42)
    
    # Load trained model
    model_path = "data/models/baseline_model.pth"
    if os.path.exists(model_path):
        agent.load(model_path)
    elif os.path.exists("data/models/baseline_model_final.pth"):
        print("Loading baseline_model_final.pth")
        agent.load("data/models/baseline_model_final.pth")
    else:
        print("Warning: Trained model not found. Using random agent.")

    print("Recording demo...")
    
    # Episode 1: Normal Parameters
    print("Phase 1: Normal Parameters")
    state, _ = env.reset()
    done = False
    truncated = False
    while not (done or truncated):
        action = agent.act(state, eps=0.0)
        state, reward, done, truncated, _ = env.step(action)
    
    # Episode 2: High Gravity (Show adaptation failure or success)
    print("Phase 2: High Gravity (20.0)")
    env.change_parameters(gravity=20.0)
    state, _ = env.reset()
    done = False
    truncated = False
    while not (done or truncated):
        action = agent.act(state, eps=0.0)
        state, reward, done, truncated, _ = env.step(action)
        
    env.close()
    print(f"Demo recorded in {video_folder}")

if __name__ == "__main__":
    record_demo()
