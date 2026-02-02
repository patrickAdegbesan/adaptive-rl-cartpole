import numpy as np

def evaluate_zero_shot(agent, env, episodes=10):
    """
    Evaluates the agent on the given environment without updating weights.
    Returns average reward and success rate.
    """
    scores = []
    successes = 0
    
    for _ in range(episodes):
        state, _ = env.reset()
        score = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = agent.act(state, eps=0.0) # Greedy policy
            next_state, reward, done, truncated, _ = env.step(action)
            state = next_state
            score += reward
            
        scores.append(score)
        if score >= 195.0: # Success threshold for CartPole
            successes += 1
            
    return np.mean(scores), successes / episodes
