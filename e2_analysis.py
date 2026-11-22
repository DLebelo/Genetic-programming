"""Reads e2_results.npz and compares MAP-Elites with single-target search
   For each encoding, bar (0.99 and 0.999) and seed, prints the grid cost: the evaluations 
   needed until all 10 digits reach the bar."""
import numpy as np
import matplotlib.pyplot as plt

BATCH = 100
SEEDS = [0, 1, 2, 3, 4]
BARS = (0.99, 0.999)
data = np.load("e2_results.npz")

def cost(curve, bar):
    # evals until the curve first reaches the bar (curve[k] = score after 100 + 100*k evals)
    hits = np.flatnonzero(curve >= bar)
    return None if len(hits) == 0 else BATCH + BATCH * int(hits[0]) # None means bar confidence was never reached

for enc in ("direct", "cppn"):
    for bar in BARS:
        map_wins = 0
        for seed in SEEDS:
            map_hist = data[f"map_{enc}_{seed}"] # shape (300, 10)
            single_hist = data[f"single_{enc}_{seed}"] # shape (10, 30)
            map_costs = [cost(map_hist[:, d], bar) for d in range(10)]
            single_costs = [cost(single_hist[d], bar) for d in range(10)]
            map_grid = None if None in map_costs else max(map_costs) # shelves share evals
            single_grid = None if None in single_costs else sum(single_costs) # digits run one after another
            print(enc, bar, "seed", seed, "| MAP-Elites:", map_grid, "| single-target:", single_grid)
            
            if map_grid is not None and (single_grid is None or map_grid < single_grid):
                map_wins += 1
        print(f"{enc} bar {bar}: MAP-Elites faster in {map_wins}/{len(SEEDS)} seeds\n")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, enc in zip(axes, ("direct", "cppn")):
    map_mean = np.mean([data[f"map_{enc}_{s}"].mean(axis=1) for s in SEEDS], axis=0)
    single_mean = np.mean([data[f"single_{enc}_{s}"].mean(axis=0) for s in SEEDS], axis=0)
    ax.plot(BATCH + BATCH * np.arange(len(map_mean)), map_mean, label="MAP-Elites")
    ax.plot(10 * (BATCH + BATCH * np.arange(len(single_mean))), single_mean, marker="o", label="single-target")
    ax.set_title(enc)
    ax.set_xlabel("total evaluations (all 10 digits)")
    ax.set_ylabel("mean best confidence")
    ax.legend()

plt.tight_layout()
plt.savefig("e2_curves.png")
