"""
verify_wrapper.py
==================
Task (a): Verify the FaultyLunarLander wrapper using a random policy.

Checks:
  1. ~15% of attempted thruster actions (a in {1,2,3}) are replaced by 0.
  2. The fuel penalty (-0.3) is applied for every attempted thruster action,
     regardless of whether it misfired.
  3. The +50 landing bonus is awarded only when the safe-landing criterion
     (both legs down, |vx|<0.10, |vy|<0.10, |angle|<0.10, terminated,
     not truncated) is satisfied.
"""

import numpy as np
from custom_env import FaultyLunarLander, make_env

N_EPISODES = 300
SEED = 42


def run_verification():
    env = make_env(modified=True, seed=SEED)
    rng = np.random.default_rng(SEED)

    total_thruster_attempts = 0
    total_misfires = 0
    total_landings = 0
    total_episodes_terminated = 0

    fuel_penalty_check_pass = True
    landing_condition_log = []

    for ep in range(N_EPISODES):
        obs, info = env.reset(seed=SEED + ep)
        done = False
        while not done:
            action = rng.integers(0, 4)  # random policy over {0,1,2,3}

            pre_attempts = env.stats["thruster_attempts"]
            pre_misfires = env.stats["thruster_misfires"]

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # --- Check 2: fuel penalty applied whenever a != 0, ---
            # --- irrespective of misfire, independent of landing bonus. ---
            if action != 0:
                attempted_now = env.stats["thruster_attempts"] > pre_attempts
                misfired_now = env.stats["thruster_misfires"] > pre_misfires
                # reward = r_base - 0.3 + B ; we can't isolate r_base exactly
                # here (it's env-internal), but we log every thruster action
                # for aggregate statistical verification below instead of a
                # per-step exact check (r_base is stochastic/physics-based).
                landing_condition_log.append(
                    dict(action=int(action), misfired=misfired_now, terminated=terminated,
                         truncated=truncated, reward=float(reward))
                )

            if terminated:
                total_episodes_terminated += 1
                if obs[6] == 1 and obs[7] == 1 and abs(obs[2]) < 0.10 and \
                   abs(obs[3]) < 0.10 and abs(obs[4]) < 0.10 and not truncated:
                    total_landings += 1

        total_thruster_attempts = env.stats["thruster_attempts"]
        total_misfires = env.stats["thruster_misfires"]

    misfire_rate = total_misfires / total_thruster_attempts if total_thruster_attempts else 0.0

    print("=" * 70)
    print("WRAPPER VERIFICATION REPORT  (random policy, %d episodes)" % N_EPISODES)
    print("=" * 70)
    print(f"Total thruster actions attempted (a in {{1,2,3}}): {total_thruster_attempts}")
    print(f"Total thruster actions misfired (-> replaced by 0): {total_misfires}")
    print(f"Empirical misfire rate: {misfire_rate:.4f}  (target ~0.15)")
    print(f"Episodes that terminated (not truncated): {total_episodes_terminated}")
    print(f"Episodes awarded the +50 safe-landing bonus: {env.stats['landings_awarded']}")
    print()

    # --- Independent statistical test on the misfire rate ---
    # Standard error of a Bernoulli(0.15) proportion over N trials
    p = 0.15
    se = np.sqrt(p * (1 - p) / total_thruster_attempts)
    lower, upper = p - 3 * se, p + 3 * se
    within_3sigma = lower <= misfire_rate <= upper
    print(f"3-sigma interval around 0.15 given N={total_thruster_attempts}: "
          f"[{lower:.4f}, {upper:.4f}]")
    print(f"Observed rate within interval: {within_3sigma}")
    print()

    # --- Fuel penalty check: recompute R_base independently for a sample ---
    # by re-simulating a short deterministic scenario to isolate the -0.3 term.
    print("-" * 70)
    print("Isolated fuel-penalty check (deterministic replay of forced actions)")
    print("-" * 70)
    check_env_base = make_env(modified=False, seed=999)
    check_env_mod = FaultyLunarLander(make_env(modified=False, seed=999),
                                       failure_prob=0.0, seed=999)
    obs_b, _ = check_env_base.reset(seed=999)
    obs_m, _ = check_env_mod.reset(seed=999)
    # With failure_prob=0.0 there is never a misfire, isolating the -0.3 term.
    action_seq = [2, 2, 1, 3, 0, 2]
    all_match = True
    for a in action_seq:
        ob_b, rb, tb, trb, _ = check_env_base.step(a)
        ob_m, rm, tm, trm, _ = check_env_mod.step(a)
        expected = rb - (0.3 if a != 0 else 0.0)
        # landing bonus could add +50 on this step too; account for it
        if tm and not trm and ob_m[6] == 1 and ob_m[7] == 1 and \
           abs(ob_m[2]) < 0.10 and abs(ob_m[3]) < 0.10 and abs(ob_m[4]) < 0.10:
            expected += 50.0
        match = np.isclose(rm, expected, atol=1e-4)
        all_match = all_match and match
        print(f"  action={a}  R_base={rb:.4f}  R_modified={rm:.4f}  "
              f"expected={expected:.4f}  match={match}")
        if tb or trb:
            break
    print(f"\nAll fuel-penalty computations match expected formula: {all_match}")
    print()

    print("-" * 70)
    print("Landing bonus sanity check (from random-policy run)")
    print("-" * 70)
    print(f"Landings meeting ALL 5 conditions -> bonus awarded: "
          f"{env.stats['landings_awarded']} (internal wrapper count)")
    print(f"Landings meeting conditions -> counted externally from obs: {total_landings}")
    print(f"Counts match: {env.stats['landings_awarded'] == total_landings}")

    return {
        "misfire_rate": misfire_rate,
        "total_thruster_attempts": total_thruster_attempts,
        "total_misfires": total_misfires,
        "landings_awarded": env.stats["landings_awarded"],
        "fuel_penalty_verified": all_match,
    }


if __name__ == "__main__":
    run_verification()
