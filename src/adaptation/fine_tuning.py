import numpy as np
from collections import deque

def fine_tune_agent(agent, env, config, target_score=195.0, max_episodes=500):
    """
    Fine-tunes the agent on the new environment.
    Retains the current weights but continues training, potentially with lower LR.
    """
    # Optional: Lower learning rate for fine-tuning
    for param_group in agent.optimizer.param_groups:
        param_group['lr'] = config.get('fine_tune_lr', 1e-4)

    scores = []
    scores_window = deque(maxlen=100)
    steps_to_recover = 0
    recovered = False
    
    for i_episode in range(1, max_episodes + 1):
        state, _ = env.reset()
        score = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            # Use a lower epsilon for fine-tuning or rely on noisy networks/existing policy
            eps = max(config.get('epsilon_min', 0.01), 
                      config.get('epsilon', 0.1) * (config.get('epsilon_decay', 0.995) ** i_episode))
            
            action = agent.act(state, eps)
            next_state, reward, done, truncated, _ = env.step(action)
            agent.step(state, action, reward, next_state, done)
            state = next_state
            score += reward
            
        scores_window.append(score)
        scores.append(score)
        
        avg_score = np.mean(scores_window)
        # print(f'\rFine-tuning Episode {i_episode}\tAverage Score: {avg_score:.2f}', end="")
        
        if avg_score >= target_score and not recovered:
            recovered = True
            steps_to_recover = i_episode
            # break # Optionally stop early if recovered
            
    return scores, steps_to_recover
