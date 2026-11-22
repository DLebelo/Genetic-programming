# Experiment 2: MAP-Elites vs single-target search at the same budget
# MAP-Elites searches all 10 digits at once. Single target searches one at a time
# Both encodings (direct, CPPN) on seeds 0-4 against judge net_seed1
import time
import numpy as np
from e1 import direct_init, direct_render, cppn_init, PARAMS
from genome import mutate as direct_mutate
from cppn import mutate as cppn_mutate, render as cppn_render
from map_elites import run, score

BATCH = 100
SEEDS = [0, 1, 2, 3, 4]
MAP_STEPS = 299 # 100 + 299*100  = 30,000 evals 
SINGLE_STEPS = 29 # 100 + 29*100 = 3000 evals pre digit, 30,000 evals for 10 digits

ENCODINGS = {
    "direct": (direct_init, direct_mutate, direct_render),
    "cppn": (cppn_init, cppn_mutate, cppn_render),
}

def single_target(params, init, mutate, render, rng, digit, n_steps, batch_size):
    genomes = [init(rng) for _ in range(batch_size)]
    genomes_scores = score(params, render, genomes)[:, digit]
    e_index = genomes_scores.argmax()
    elite_genome = genomes[e_index]
    elite_g_score = genomes_scores[e_index]
    history = [elite_g_score]
    for _ in range(n_steps):
        children = [mutate(elite_genome, rng) for _ in range(batch_size)]
        children_scores = score(params, render, children)[:, digit]
        c_index = children_scores.argmax(axis=0)
        elite_child = children[c_index]
        elite_c_score = children_scores[c_index]
        if elite_c_score > elite_g_score:
            elite_genome = elite_child
            elite_g_score = elite_c_score
        history.append(elite_g_score)

    return elite_genome, history

results =  {}

if __name__ == "__main__":
    start = time.perf_counter()
    rng = np.random.default_rng(0)
    _, history = single_target(PARAMS, 
                                direct_init, 
                                direct_mutate, 
                                direct_render,
                                rng,
                                0,
                                SINGLE_STEPS,
                                BATCH)
    assert len(history) == 30
    print("History length checks out")
    for a, b in zip(history, history[1:]):
        assert b >= a
    print("Scores never decrease: PASS")

    for name, (init, mutate, render) in ENCODINGS.items():
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            _, _, map_history = run(PARAMS, 
                init, 
                mutate, 
                render,
                rng,
                MAP_STEPS,
                BATCH,
                snapshot_every=1)
            results[f"map_{name}_{seed}"] = np.array(map_history)
            
            single_histories = []

            for digit in range(10):
                rng = np.random.default_rng(seed)

                _, history = single_target(
                    PARAMS,
                    init,
                    mutate,
                    render,
                    rng,
                    digit,
                    SINGLE_STEPS,
                    BATCH,
                )

                single_histories.append(history)
                
            results[f"single_{name}_{seed}"] = np.array(single_histories)
    np.savez("e2_results.npz", **results)
    print("Results saved to e2_results.npz")
    elapsed = time.perf_counter() - start
    print(f"Elapsed: {elapsed:.2f} seconds")
        





