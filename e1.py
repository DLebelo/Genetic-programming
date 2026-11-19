# Experiment 1: Direct mutation vs cppn-based mutation under same MAP-Elites and judge

from genome import random_population_mixed, mutate as direct_mutate
from cppn import random_genome, mutate as cppn_mutate, render as cppn_render
from map_elites import run
from classifier import load_net
from viz import draw_grid
import numpy as np


N_STEPS = 300
BATCH = 100
SNAPSHOT_EVERY = 1
SEEDS = [0, 1, 2]
PARAMS = load_net("models/net_seed1.npz")

def direct_init(rng):
    return random_population_mixed(rng, 1)[0]

def direct_render(genome):
    return genome

def cppn_init(rng):
    return random_genome(rng, 3.0)

if __name__ == "__main__":
    
    encodings = {
        "direct": (direct_init, direct_mutate, direct_render),
        "cppn": (cppn_init, cppn_mutate, cppn_render),
    }
    results = {}
    for name, (init, mutate, render) in encodings.items():
        results[name] = {}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            genomes, scores, history = run(params=PARAMS, 
                                           init=init, 
                                           mutate=mutate, 
                                           render=render,
                                           rng=rng,
                                           n_steps=N_STEPS,
                                           batch_size=BATCH,
                                           snapshot_every=SNAPSHOT_EVERY)
            history = np.array(history)
            results[name][seed] = (genomes, scores, history)
            if seed == 0:
                draw_grid(genomes, scores, render, f"{name} seed {seed}", f"e1_{name}_seed0.png")
            high_confidence_count = np.sum(scores >= 0.99)

            print(f"{name} seed {seed}: {high_confidence_count}/10 shelves")

            for bar in (0.99, 0.999):
                first_hits = []
                for shelf in range(10):
                    shelf_history = history[:, shelf]
                    hits = np.where(shelf_history >= bar)[0]
                
                    if len(hits) > 0:
                        first_hit = hits[0]
                        evaluations = BATCH + first_hit * SNAPSHOT_EVERY * BATCH
                        first_hits.append(int(evaluations))
                    else:
                        first_hits.append(None)

                print(f"{name} seed {seed}: first >= {bar} = {first_hits}")

            
            

            




