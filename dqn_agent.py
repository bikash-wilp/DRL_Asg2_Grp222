"""
dqn_agent.py
============
Standard DQN. Inherits everything (network, replay buffer, epsilon-greedy,
optimizer, hyperparameters) from BaseAgent and overrides ONLY the TD-target
computation:

    y = r + gamma * max_a' Q_target(s', a')      (0 if the episode is done)

Both the action-selection (argmax) and the value-evaluation for the next
state are done by the SAME network: the target network. This is the
source of DQN's known overestimation bias — the max operator over noisy
Q-estimates is itself upward-biased.
"""

from base_agent import BaseAgent


class DQNAgent(BaseAgent):
    def _compute_td_target(self, next_states, rewards, dones):
        q_next = self.qnet_target(next_states).max(dim=1, keepdim=True)[0]
        return rewards + self.gamma * q_next * (1.0 - dones)
