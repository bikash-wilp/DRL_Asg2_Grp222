"""
evaluate.py
===========
Task (d): loads the four trained-agent result pickles and produces the
four required comparison plots:
  1. Episode reward vs training episode
  2. Average predicted Q-value (on fixed validation set) vs training episode
  3. Successful landing rate (100-episode moving average) vs training episode
  4. Average thruster activations per episode vs training episode
"""

import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = ["DQN_original", "DDQN_original", "DQN_modified", "DDQN_modified"]
COLORS = {
    "DQN_original": "tab:blue",
    "DDQN_original": "tab:orange",
    "DQN_modified": "tab:green",
    "DDQN_modified": "tab:red",
}


def moving_avg(x, w=25):
    x = np.array(x, dtype=float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def load_all():
    data = {}
    for run in RUNS:
        with open(f"results/{run}.pkl", "rb") as f:
            data[run] = pickle.load(f)
    return data


def plot_metric(data, key, ylabel, title, fname, smooth=True, w=25):
    plt.figure(figsize=(8, 5))
    for run in RUNS:
        y = data[run][key]
        if smooth:
            y_plot = moving_avg(y, w)
            x_plot = np.arange(len(y_plot)) + w - 1
        else:
            y_plot = y
            x_plot = np.arange(len(y_plot))
        plt.plot(x_plot, y_plot, label=run, color=COLORS[run])
    plt.xlabel("Training Episode")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/{fname}", dpi=150)
    plt.close()
    print(f"Saved results/{fname}")


def main():
    data = load_all()

    plot_metric(data, "episode_rewards", "Episode Reward (smoothed, w=25)",
                "Episode Reward vs Training Episode", "plot1_episode_reward.png")

    plot_metric(data, "avg_q_values", "Average Predicted Max-Q (fixed validation set)",
                "Average Predicted Q-value vs Training Episode", "plot2_avg_qvalue.png",
                smooth=False)

    plot_metric(data, "landing_rate_ma", "Successful Landing Rate (100-ep moving avg)",
                "Successful Landing Rate vs Training Episode", "plot3_landing_rate.png",
                smooth=False)

    plot_metric(data, "thruster_counts", "Avg Thruster Activations / Episode (smoothed, w=25)",
                "Thruster Activations vs Training Episode", "plot4_thruster_activations.png")

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY (final 50-episode averages)")
    print("=" * 70)
    print(f"{'Run':<18}{'AvgReward':>12}{'AvgQ':>10}{'LandRate':>10}{'ThrusterAct':>13}")
    for run in RUNS:
        d = data[run]
        avg_r = np.mean(d["episode_rewards"][-50:])
        avg_q = np.mean(d["avg_q_values"][-50:])
        land_r = d["landing_rate_ma"][-1]
        thr = np.mean(d["thruster_counts"][-50:])
        print(f"{run:<18}{avg_r:>12.1f}{avg_q:>10.1f}{land_r:>10.2f}{thr:>13.1f}")


if __name__ == "__main__":
    main()
