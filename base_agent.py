"""
base_agent.py
=============
Everything DQN and DDQN have in common lives here:
  - QNetwork (architecture)
  - ReplayBuffer
  - epsilon-greedy action selection
  - the training step (sampling a batch, computing loss, optimizing)
  - target-network soft update

BaseAgent does NOT implement _compute_td_target() itself — that single
method is left abstract and is the ONLY thing dqn_agent.py and
ddqn_agent.py override. This makes it structurally impossible for the
two agents to accidentally differ in anything else (network size,
optimizer, buffer, hyperparameters, seeding, etc.), which is what the
assignment requires:

    "The only difference between the DQN and DDQN implementations
     should be the computation of the target Q-value."
"""

import random
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])


class QNetwork(nn.Module):
    def __init__(self, state_dim=8, action_dim=4, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity, seed=None):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        batch = self.rng.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)


class BaseAgent:
    """Shared logic for DQN and DDQN. Subclasses must implement
    `_compute_td_target(next_states, rewards, dones)` — that is the ONLY
    method that differs between the two algorithms."""

    def __init__(self, state_dim=8, action_dim=4, seed=0,
                 lr=5e-4, gamma=0.99, buffer_size=100_000, batch_size=64,
                 eps_start=1.0, eps_end=0.01, eps_decay=0.995,
                 target_update_every=4, tau=1e-3, device=None):
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.target_update_every = target_update_every
        self.tau = tau
        self.t_step = 0

        self.device = device or torch.device("cpu")
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        self.qnet_online = QNetwork(state_dim, action_dim).to(self.device)
        self.qnet_target = QNetwork(state_dim, action_dim).to(self.device)
        self.qnet_target.load_state_dict(self.qnet_online.state_dict())
        self.optimizer = optim.Adam(self.qnet_online.parameters(), lr=lr)

        self.memory = ReplayBuffer(buffer_size, seed=seed)

    # ------------------------------------------------------------------
    # Abstract method — THE ONLY point of divergence between DQN and DDQN.
    # ------------------------------------------------------------------
    def _compute_td_target(self, next_states, rewards, dones):
        raise NotImplementedError("Subclasses (DQN/DDQN) must implement this.")

    # ------------------------------------------------------------------
    # Everything below is identical for both algorithms.
    # ------------------------------------------------------------------
    def act(self, state, eval_mode=False):
        eps = 0.0 if eval_mode else self.eps
        if random.random() < eps:
            return random.randint(0, self.action_dim - 1)
        state_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.qnet_online(state_t)
        return int(torch.argmax(q_values, dim=1).item())

    def step(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)
        self.t_step += 1
        if len(self.memory) >= self.batch_size and self.t_step % self.target_update_every == 0:
            batch = self.memory.sample(self.batch_size)
            self._learn(batch)

    def _learn(self, batch):
        states = torch.tensor(np.array(batch.state), dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch.action, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor(batch.reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(np.array(batch.next_state), dtype=torch.float32, device=self.device)
        dones = torch.tensor(batch.done, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_expected = self.qnet_online(states).gather(1, actions)

        with torch.no_grad():
            q_target = self._compute_td_target(next_states, rewards, dones)

        loss = nn.functional.mse_loss(q_expected, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.qnet_online.parameters(), 10.0)
        self.optimizer.step()

        self._soft_update()

    def _soft_update(self):
        for target_param, online_param in zip(self.qnet_target.parameters(), self.qnet_online.parameters()):
            target_param.data.copy_(self.tau * online_param.data + (1.0 - self.tau) * target_param.data)

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps_decay * self.eps)

    def predicted_q_on_states(self, states):
        """Average max-Q over a fixed validation set of states (for plotting)."""
        states_t = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            q_values = self.qnet_online(states_t)
        return q_values.max(dim=1)[0].mean().item()
