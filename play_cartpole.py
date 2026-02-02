import gymnasium as gym
import torch
import torch.nn as nn

# Create environment with rendering ON
env = gym.make("CartPole-v1", render_mode="human")

state_size = env.observation_space.shape[0]
action_size = env.action_space.n

# Same neural network structure used during training
class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 24),
            nn.ReLU(),
            nn.Linear(24, 24),
            nn.ReLU(),
            nn.Linear(24, action_size)
        )

    def forward(self, x):
        return self.net(x)

# Load trained model
model = DQN()
model.load_state_dict(torch.load("cartpole_model.pth", map_location=torch.device('cpu')))
model.eval()

# Play games
for episode in range(5):
    state, _ = env.reset()
    done = False
    truncated = False
    total_reward = 0

    while not done and not truncated:
        state_tensor = torch.FloatTensor(state).unsqueeze(0)  # add batch dimension

        with torch.no_grad():
            action = torch.argmax(model(state_tensor)).item()

        state, reward, done, truncated, _ = env.step(action)
        total_reward += reward

    print(f"Episode {episode+1} Score: {total_reward}")

env.close()
