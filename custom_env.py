"""
custom_env.py
=============
FaultyLunarLander: a gym.Wrapper around LunarLander-v3 that simulates
intermittent thruster (actuator) failure and applies a modified reward
function, exactly as specified in the assignment.

Wrapper contract (per call to step(action)):
    1. Store the agent's original action `a`.
    2. If a in {1,2,3}: with probability 0.15 replace it with 0 (misfire).
       If a == 0: always execute 0.
    3. Execute a_exec in the base LunarLander-v3 environment.
    4. Reward returned to the agent:
           R = R_base - 0.3 * 1(a != 0) + B
       where B = 50 iff a safe landing occurred (see conditions below),
       else B = 0. The fuel penalty is based on the *selected* action a,
       not the *executed* action a_exec.
    5. info dict is passed straight through from the base env (no leakage
       of failure/replacement information).
"""

import gymnasium as gym
import numpy as np


class FaultyLunarLander(gym.Wrapper):
    """LunarLander-v3 wrapped with stochastic actuator failure + custom reward."""

    FAILURE_PROB = 0.15
    FUEL_PENALTY = 0.3
    LANDING_BONUS = 50.0
    VEL_THRESH = 0.10
    ANGLE_THRESH = 0.10

    def __init__(self, env: gym.Env, failure_prob: float = 0.15, seed: int = None):
        super().__init__(env)
        self.failure_prob = failure_prob
        self._rng = np.random.default_rng(seed)

        # Bookkeeping for verification/statistics (not exposed via info dict,
        # purely for external inspection / experiment logging).
        self.stats = {
            "thruster_attempts": 0,
            "thruster_misfires": 0,
            "landings_awarded": 0,
        }

    def seed_rng(self, seed: int):
        self._rng = np.random.default_rng(seed)

    def step(self, action):
        # ---- Step 1: store the agent's original action ----
        a = int(action)

        # ---- Step 2: simulate intermittent engine failure ----
        if a == 0:
            a_exec = 0
        else:
            self.stats["thruster_attempts"] += 1
            r = self._rng.uniform(0.0, 1.0)
            if r < self.failure_prob:
                a_exec = 0
                self.stats["thruster_misfires"] += 1
            else:
                a_exec = a

        # ---- Step 3: execute a_exec on the base environment ----
        observation, r_base, terminated, truncated, info = self.env.step(a_exec)

        # ---- Step 5 (evaluated here to compute B for Step 4) ----
        safe_landing = self._is_safe_landing(observation, terminated, truncated)
        B = self.LANDING_BONUS if safe_landing else 0.0
        if safe_landing:
            self.stats["landings_awarded"] += 1

        # ---- Step 4: compute modified reward ----
        fuel_penalty = self.FUEL_PENALTY if a != 0 else 0.0
        reward = r_base - fuel_penalty + B

        # ---- Step 6: return outputs (info untouched, no leakage) ----
        return observation, reward, terminated, truncated, info

    def _is_safe_landing(self, observation, terminated, truncated):
        if not terminated or truncated:
            return False
        left_leg = observation[6] == 1
        right_leg = observation[7] == 1
        vx_ok = abs(observation[2]) < self.VEL_THRESH
        vy_ok = abs(observation[3]) < self.VEL_THRESH
        angle_ok = abs(observation[4]) < self.ANGLE_THRESH
        return bool(left_leg and right_leg and vx_ok and vy_ok and angle_ok)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


def make_env(modified: bool, seed: int = None, render_mode: str = None):
    """Factory: returns either the original or the fault-injected env."""
    base = gym.make("LunarLander-v3", render_mode=render_mode)
    if seed is not None:
        base.reset(seed=seed)
    if modified:
        return FaultyLunarLander(base, failure_prob=0.15, seed=seed)
    return base
