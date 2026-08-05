"""
train.py
========
Trains DQN and DDQN agents on both the original and modified (faulty)
LunarLander-v3 environments, using identical seed, architecture, optimizer,
hyperparameters, and training duration across all four runs.

Logged per episode, per run:
  - episode reward
  - average predicted max-Q on a FIXED validation set of states
  - whether the episode ended in a successful landing (for moving-avg rate)
  - number of thruster activations (agent-selected actions in {1,2,3})

Results are pickled to results/<run_name>.pkl
"""

import os
import pickle
import time
import numpy as np
import torch

from custom_env import make_env
from dqn_agent import DQNAgent
from ddqn_agent import DDQNAgent

os.makedirs("results", exist_ok=True)

SEED = 0
N_EPISODES = 350          # scaled down for CPU-only sandbox training time;
                           # increase to 1500-2000 for publication-quality curves
MAX_STEPS = 1000
VAL_SET_SIZE = 500

HYPERPARAMS = dict(
    lr=5e-4, gamma=0.99, buffer_size=100_000, batch_size=64,
    eps_start=1.0, eps_end=0.01, eps_decay=0.995,
    target_update_every=4, tau=1e-3,
)


def build_validation_set(env_modified, size=VAL_SET_SIZE, seed=123):
    """Collect a fixed set of states from a random policy, held constant
    across all four training runs, used only to compute avg predicted Q."""
    env = make_env(modified=env_modified, seed=seed)
    rng = np.random.default_rng(seed)
    states = []
    obs, _ = env.reset(seed=seed)
    while len(states) < size:
        states.append(obs)
        a = rng.integers(0, 4)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            obs, _ = env.reset()
    return states


def is_safe_landing(obs, terminated, truncated):
    if not terminated or truncated:
        return False
    return bool(obs[6] == 1 and obs[7] == 1 and abs(obs[2]) < 0.10
                and abs(obs[3]) < 0.10 and abs(obs[4]) < 0.10)


def train_one(run_name, modified_env, double_dqn, n_episodes=N_EPISODES, seed=SEED):
    print(f"\n=== Training {run_name} (modified_env={modified_env}, double={double_dqn}) ===")
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = make_env(modified=modified_env, seed=seed)
    val_states = build_validation_set(env_modified=modified_env, seed=123)

    # DQNAgent and DDQNAgent are both thin subclasses of BaseAgent (base_agent.py)
    # that share the identical network, replay buffer, optimizer, and
    # hyperparameters — they differ ONLY in how the TD target is computed.
    AgentClass = DDQNAgent if double_dqn else DQNAgent
    agent = AgentClass(state_dim=8, action_dim=4, seed=seed, **HYPERPARAMS)

    episode_rewards = []
    avg_q_values = []
    landing_flags = []
    thruster_counts = []

    t0 = time.time()
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        ep_reward = 0.0
        thruster_count = 0
        landed = False
        for t in range(MAX_STEPS):
            action = agent.act(obs)
            if action != 0:
                thruster_count += 1
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.step(obs, action, reward, next_obs, done)
            obs = next_obs
            ep_reward += reward
            if terminated:
                landed = is_safe_landing(obs, terminated, truncated)
            if done:
                break
        agent.decay_epsilon()

        episode_rewards.append(ep_reward)
        avg_q_values.append(agent.predicted_q_on_states(val_states))
        landing_flags.append(1 if landed else 0)
        thruster_counts.append(thruster_count)

        if (ep + 1) % 50 == 0:
            recent_r = np.mean(episode_rewards[-50:])
            recent_land = np.mean(landing_flags[-100:]) if len(landing_flags) >= 1 else 0
            elapsed = time.time() - t0
            print(f"  [{run_name}] ep {ep+1}/{n_episodes}  "
                  f"avgR(last50)={recent_r:.1f}  landRate(last100)={recent_land:.2f}  "
                  f"eps={agent.eps:.3f}  elapsed={elapsed:.0f}s")

    landing_rate_ma = [np.mean(landing_flags[max(0, i - 99):i + 1]) for i in range(len(landing_flags))]

    result = dict(
        run_name=run_name,
        modified_env=modified_env,
        double_dqn=double_dqn,
        episode_rewards=episode_rewards,
        avg_q_values=avg_q_values,
        landing_flags=landing_flags,
        landing_rate_ma=landing_rate_ma,
        thruster_counts=thruster_counts,
    )
    with open(f"results/{run_name}.pkl", "wb") as f:
        pickle.dump(result, f)
    print(f"  Saved results/{run_name}.pkl  (total time {time.time()-t0:.0f}s)")
    return result


if __name__ == "__main__":
    import sys
    runs = [
        ("DQN_original", False, False),
        ("DDQN_original", False, True),
        ("DQN_modified", True, False),
        ("DDQN_modified", True, True),
    ]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for run_name, mod, dbl in runs:
        if only and only != run_name:
            continue
        train_one(run_name, mod, dbl)
