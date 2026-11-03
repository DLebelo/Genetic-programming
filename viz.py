import numpy as np
import matplotlib.pyplot as plt
from classifier import load_net
from map_elites import run
from genome import to_image

params = load_net("models/net_seed1.npz")
rng = np.random.default_rng(0)
genomes, scores, history = run(params, rng, n_steps=1000, batch_size=100)
fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))

for k, ax in enumerate(axes.flat): # .flat walks the 2x5 array as 10 axes
    ax.imshow(to_image(genomes[k]), cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{k}: {scores[k]:.1%}")
    ax.axis("off")

fig.tight_layout()
fig.savefig("fooling_grid.png", dpi=100)
print("Saved")