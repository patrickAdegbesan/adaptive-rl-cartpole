import numpy as np
import random
import torch
import torch.optim as optim
import torch.nn.functional as F
import os

from src.agents.networks import QNetwork
from src.agents.memory import ReplayBuffer, PrioritizedReplayBuffer

class WelfordNormalizer:
    """Running state normalization using Welford's algorithm."""
    def __init__(self, size):
        self.n = 0
        self.mean = np.zeros(size)
        self.m2 = np.zeros(size)
        self.std = np.ones(size)

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2
        if self.n > 1:
            self.std = np.sqrt(self.m2 / (self.n - 1)) + 1e-8

    def normalize(self, x):
        return (x - self.mean) / self.std

class EnhancedDQNAgent:
    """Interacts with and learns from the environment."""

    def __init__(self, state_size, action_size, config, seed):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)
        self.config = config
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # Configurable Hidden Units
        fc1_units = config.get('fc1_units', 128)
        fc2_units = config.get('fc2_units', 128)
        
        # Q-Network
        self.use_double_dqn = config.get('use_double_dqn', True)
        self.use_dueling = config.get('use_dueling', True)
        
        self.qnetwork_local = QNetwork(state_size, action_size, seed, 
                                       fc1_units=fc1_units, fc2_units=fc2_units, 
                                       dueling=self.use_dueling).to(self.device)
        self.qnetwork_target = QNetwork(state_size, action_size, seed, 
                                        fc1_units=fc1_units, fc2_units=fc2_units, 
                                        dueling=self.use_dueling).to(self.device)
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=config.get('learning_rate', 3e-4))

        # Normalization
        self.should_normalize = config.get('normalize_state', True)
        self.normalizer = WelfordNormalizer(state_size)

        # Replay memory
        self.use_per = config.get('use_per', True)
        self.batch_size = config.get('batch_size', 128)
        buffer_size = config.get('buffer_size', int(1e5))
        
        if self.use_per:
            self.memory = PrioritizedReplayBuffer(action_size, buffer_size, self.batch_size, seed, self.device, 
                                                  alpha=config.get('per_alpha', 0.6))
        else:
            self.memory = ReplayBuffer(action_size, buffer_size, self.batch_size, seed, self.device)

        # Learning counters
        self.t_step = 0
        self.learn_every = config.get('learn_every', 4) # Decoupled frequency
        self.soft_update_tau = config.get('soft_update_tau', 1e-3)
        self.target_update_freq = config.get('target_update_freq', None) # Hard update if set
        self.learn_step_count = 0
        
        self.gamma = config.get('gamma', 0.99)
        
        # PER Beta parameters
        self.per_beta = config.get('per_beta_start', 0.4)
        self.per_beta_frames = config.get('per_beta_frames', 20000)
        self.per_beta_inc = (1.0 - self.per_beta) / self.per_beta_frames
        self.frame_count = 0

    def step(self, state, action, reward, next_state, done):
        # CRITICAL FIX: Scale reward to prevent Q-value explosion
        scaled_reward = reward / 100.0  # +1 becomes +0.01
        
        # Update normalizer
        if self.should_normalize:
            self.normalizer.update(state)
            state = self.normalizer.normalize(state)
            next_state = self.normalizer.normalize(next_state)

        # Save experience with SCALED reward
        self.memory.add(state, action, scaled_reward, next_state, done)
        
        self.frame_count += 1
        if self.use_per:
            self.per_beta = min(1.0, self.per_beta + self.per_beta_inc)

        # Learn every learn_every time steps.
        self.t_step = (self.t_step + 1) % self.learn_every
        if self.t_step == 0:
            if len(self.memory) > self.batch_size:
                experiences = self.memory.sample(self.per_beta) if self.use_per else self.memory.sample()
                self.learn(experiences, self.gamma)
                self.learn_step_count += 1
                
                # CRITICAL FIX: Use HARD updates every 1000 steps instead of soft updates
                if self.learn_step_count % 1000 == 0:
                    self.hard_update(self.qnetwork_local, self.qnetwork_target)
                    print(f"Step {self.learn_step_count}: Target network HARD updated.")

    def hard_update(self, local_model, target_model):
        """Hard update model parameters: target = local."""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(local_param.data)

    def soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)

    def act(self, state, eps=0.):
        if self.should_normalize:
            state = self.normalizer.normalize(state)
            
        state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        self.qnetwork_local.train()

        if random.random() > eps:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))

    def get_q_values(self, state):
        """Returns the Q-values for the given state for visualization."""
        if self.should_normalize:
            state = self.normalizer.normalize(state)
        state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        self.qnetwork_local.train()
        return action_values.cpu().data.numpy()[0]

    def learn(self, experiences, gamma):
        if self.use_per:
            states, actions, rewards, next_states, dones, indexes, weights = experiences
        else:
            states, actions, rewards, next_states, dones = experiences
            weights = torch.ones_like(rewards)

        # Double DQN / Vanilla DQN
        if self.use_double_dqn:
            local_argmax_actions = self.qnetwork_local(next_states).detach().argmax(dim=1).unsqueeze(1)
            Q_targets_next = self.qnetwork_target(next_states).detach().gather(1, local_argmax_actions)
        else:
            Q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(1)
            
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))
        Q_expected = self.qnetwork_local(states).gather(1, actions)
        
        # Huber Loss for stability with PER weights
        loss = (weights * F.smooth_l1_loss(Q_expected, Q_targets, reduction='none')).mean()
        
        if self.use_per:
            td_errors = torch.abs(Q_expected - Q_targets).detach().cpu().numpy()
            for idx, error in zip(indexes, td_errors):
                self.memory.update(idx, error.item() + 1e-5)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.qnetwork_local.parameters(), 1.0)
        self.optimizer.step()

        self.soft_update(self.qnetwork_local, self.qnetwork_target, self.soft_update_tau)                     

    def soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)

    def save(self, filename):
        # Save state normalizer with the model
        checkpoint = {
            'model_state': self.qnetwork_local.state_dict(),
            'normalizer_mean': self.normalizer.mean,
            'normalizer_m2': self.normalizer.m2,
            'normalizer_n': self.normalizer.n
        }
        torch.save(checkpoint, filename)

    def load(self, filename):
        checkpoint = torch.load(filename, map_location=self.device, weights_only=False)
        self.qnetwork_local.load_state_dict(checkpoint['model_state'])
        self.qnetwork_target.load_state_dict(checkpoint['model_state'])
        if 'normalizer_mean' in checkpoint:
            self.normalizer.mean = checkpoint['normalizer_mean']
            self.normalizer.m2 = checkpoint['normalizer_m2']
            self.normalizer.n = checkpoint['normalizer_n']
            if self.normalizer.n > 1:
                self.normalizer.std = np.sqrt(self.normalizer.m2 / (self.normalizer.n - 1)) + 1e-8
