# Experiment 3: do the fooling images found against judge A also fool a second judge B
import numpy as np
from e2 import ENCODINGS, MAP_STEPS, BATCH, SEEDS
from map_elites import run, score
from classifier import load_net

A = load_net("models/net_seed1.npz") # First Judge
B = load_net("models/net_seed2.npz") # New Judge
e2 = np.load("e2_results.npz") # E2 histories 
digits = np.arange(10)
results = {}

for name, (init, mutate, render) in ENCODINGS.items():
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        genomes, scores, _ = run(A, init, mutate, render, rng, MAP_STEPS, BATCH, snapshot_every=1000) 
        assert np.allclose(scores, e2[f"map_{name}_{seed}"][-1])
        results[f"images_{name}_{seed}"] = np.stack([render(g) for g in genomes])
        results[f"probs_B_{name}_{seed}"] = score(B, render, genomes)

    rng = np.random.default_rng(123)
    noise = [init(rng) for _ in range(1000)]
    results[f"noise_B_{name}"] = np.bincount(score(B, render, noise).argmax(axis=1), minlength=10)

np.savez("e3_results.npz", **results)

for name in ENCODINGS:
    probs = np.stack([results[f"probs_B_{name}_{s}"] for s in SEEDS])
    hit = probs.argmax(axis=2) == digits
    own = probs[:, digits, digits]
    print(name)
    print("seeds where B agrees, per digit:", hit.sum(axis=0), "total", hit.sum(), "/ 50")
    print("mean B confidence in d:", own.mean(axis=0).round(2))
    print("B's base rate on random images:", results[f"noise_B_{name}"] / 1000)