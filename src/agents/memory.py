import random
import numpy as np
import torch
from collections import deque

class ReplayBuffer:
    """Fixed-size buffer to store experience tuples."""

    def __init__(self, action_size, buffer_size, batch_size, seed, device):
        """Initialize a ReplayBuffer object.

        Params
        ======
            action_size (int): dimension of each action
            buffer_size (int): maximum size of buffer
            batch_size (int): size of each training batch
            seed (int): random seed
            device (torch.device): device to use for tensors
        """
        self.action_size = action_size
        self.memory = deque(maxlen=buffer_size)  
        self.batch_size = batch_size
        self.experience = None # typically named tuple or just tuple
        self.seed = random.seed(seed)
        self.device = device

    def add(self, state, action, reward, next_state, done):
        """Add a new experience to memory."""
        e = (state, action, reward, next_state, done)
        self.memory.append(e)

    def sample(self):
        """Randomly sample a batch of experiences from memory."""
        experiences = random.sample(self.memory, k=self.batch_size)

        states = torch.from_numpy(np.vstack([e[0] for e in experiences])).float().to(self.device)
        actions = torch.from_numpy(np.vstack([e[1] for e in experiences])).long().to(self.device)
        rewards = torch.from_numpy(np.vstack([e[2] for e in experiences])).float().to(self.device)
        next_states = torch.from_numpy(np.vstack([e[3] for e in experiences])).float().to(self.device)
        dones = torch.from_numpy(np.vstack([e[4] for e in experiences]).astype(np.uint8)).float().to(self.device)

        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        """Return the current size of internal memory."""
        return len(self.memory)

class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay buffer.
    Simplified implementation using SumTree is ideal, but for now we can use a
    rank-based or proportional approach. Here we implement a proportional variant
    using a sum-tree helper would be best, but to keep it self-contained without
    complex data structures, we will implement a basic array-based version which
    might be slower but correct for smaller buffers, OR implement a SumTree.

    Given the project constraints and typically CartPole is small, we can adhere 
    to a simplified SumTree implementation.
    """
    def __init__(self, action_size, buffer_size, batch_size, seed, device, alpha=0.6):
        self.action_size = action_size
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.alpha = alpha
        self.device = device
        self.seed = random.seed(seed)
        
        self.tree_capacity = 1
        while self.tree_capacity < buffer_size:
            self.tree_capacity *= 2
        
        self.sum_tree = np.zeros(2 * self.tree_capacity)
        self.min_tree = np.zeros(2 * self.tree_capacity) + float('inf')
        self.data = np.zeros(buffer_size, dtype=object)
        self.next_idx = 0
        self.size = 0
        
        self.max_priority = 1.0

    def add(self, state, action, reward, next_state, done):
        idx = self.next_idx
        self.data[idx] = (state, action, reward, next_state, done)
        self.update(idx, self.max_priority)
        
        self.next_idx = (idx + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def update(self, idx, priority):
        priority = priority ** self.alpha
        tree_idx = idx + self.tree_capacity
        
        self.sum_tree[tree_idx] = priority
        self.min_tree[tree_idx] = priority
        
        while tree_idx > 1:
            tree_idx //= 2
            self.sum_tree[tree_idx] = self.sum_tree[2 * tree_idx] + self.sum_tree[2 * tree_idx + 1]
            self.min_tree[tree_idx] = min(self.min_tree[2 * tree_idx], self.min_tree[2 * tree_idx + 1])

    def sample(self, beta=0.4):
        indexes = []
        priorities = []
        experiences = []
        
        segment = self.sum_tree[1] / self.batch_size
        
        for i in range(self.batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            
            idx = self._retrieve(0, s)
            data_idx = idx - self.tree_capacity
            
            experiences.append(self.data[data_idx])
            priorities.append(self.sum_tree[idx])
            indexes.append(data_idx)
            
        sampling_probabilities = np.array(priorities) / self.sum_tree[1]
        is_weights = np.power(self.buffer_size * sampling_probabilities, -beta)
        is_weights /= is_weights.max()
        
        states = torch.from_numpy(np.vstack([e[0] for e in experiences])).float().to(self.device)
        actions = torch.from_numpy(np.vstack([e[1] for e in experiences])).long().to(self.device)
        rewards = torch.from_numpy(np.vstack([e[2] for e in experiences])).float().to(self.device)
        next_states = torch.from_numpy(np.vstack([e[3] for e in experiences])).float().to(self.device)
        dones = torch.from_numpy(np.vstack([e[4] for e in experiences]).astype(np.uint8)).float().to(self.device)
        
        is_weights = torch.from_numpy(is_weights).float().to(self.device)
        
        return (states, actions, rewards, next_states, dones, indexes, is_weights)

    def _retrieve(self, idx, s):
        left = 2 * idx
        right = left + 1
        
        if left >= len(self.sum_tree):
            return idx
        
        if s <= self.sum_tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.sum_tree[left])

    def __len__(self):
        return self.size
