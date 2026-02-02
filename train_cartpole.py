import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque

env = gym.make("CartPole-v1")

state_size = env.observation_space.shape[0]
action_size = env.action_space.n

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

model = DQN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

memory = deque(maxlen=2000)

gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
batch_size = 64
episodes = 300

def choose_action(state):
    if random.random() < epsilon:
        return random.randrange(action_size)
    state = torch.FloatTensor(state)
    with torch.no_grad():
        return torch.argmax(model(state)).item()

def train_from_memory():
    if len(memory) < batch_size:
        return
    batch = random.sample(memory, batch_size)

    for state, action, reward, next_state, done in batch:
        target = reward
        if not done:
            target += gamma * torch.max(model(torch.FloatTensor(next_state))).item()

        output = model(torch.FloatTensor(state))
        target_f = output.clone().detach()
        target_f[action] = target

        loss = criterion(output, target_f)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

#  TRAINING LOOP
for episode in range(episodes):
    state, _ = env.reset()
    total_reward = 0

    while True:
        action = choose_action(state)
        next_state, reward, done, truncated, _ = env.step(action)

        memory.append((state, action, reward, next_state, done))
        state = next_state
        total_reward += reward

        if done or truncated:
            break

    train_from_memory()

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

    print(f"Episode {episode+1}, Score: {total_reward}")

torch.save(model.state_dict(), "cartpole_model.pth")
print("Training finished and model saved!")
env.close()
