import torch
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    """Actor (Policy) Model."""

    def __init__(self, state_size, action_size, seed, fc1_units=64, fc2_units=64, dueling=False):
        super(QNetwork, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.dueling = dueling
        
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        
        if self.dueling:
            # Value stream
            self.v_fc = nn.Linear(fc2_units, 64)
            self.v_out = nn.Linear(64, 1)
            
            # Advantage stream
            self.a_fc = nn.Linear(fc2_units, 64)
            self.a_out = nn.Linear(64, action_size)
        else:
            self.fc3 = nn.Linear(fc2_units, action_size)
            
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.01)

    def forward(self, state):
        """Build a network that maps state -> action values."""
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        
        if self.dueling:
            v = F.relu(self.v_fc(x))
            v = self.v_out(v)
            
            a = F.relu(self.a_fc(x))
            a = self.a_out(a)
            
            # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
            # Using dim=1 for mean over actions
            return v + (a - a.mean(dim=1, keepdim=True))
        else:
            return self.fc3(x)
