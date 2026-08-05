"""
ddqn_agent.py
=============
Double DQN. Inherits everything (network, replay buffer, epsilon-greedy,
optimizer, hyperparameters) from BaseAgent — identical to DQNAgent in every
respect except this one overridden method.

TD target:
    y = r + gamma * Q_target(s', argmax_a' Q_online(s', a'))   (0 if done)

The next action is SELECTED using the online network (argmax), but
EVALUATED using the target network. Decoupling selection from evaluation
removes the systematic upward bias that plain DQN's single max operator
introduces, which is the theoretical reason DDQN tends to produce more
accurate (usually lower / less inflated) Q-value estimates than DQN.
"""

from base_agent import BaseAgent


class DDQNAgent(BaseAgent):
    def _compute_td_target(self, next_states, rewards, dones):
        next_actions = self.qnet_online(next_states).argmax(dim=1, keepdim=True)
        q_next = self.qnet_target(next_states).gather(1, next_actions)
        return rewards + self.gamma * q_next * (1.0 - dones)
