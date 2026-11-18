from genome import to_image, to_judge_input, mutate as direct_mutate, random_population_mixed
from classifier import predict_proba, load_net
import numpy as np

def new_archive():
    genomes = [None] * 10
    scores = np.full((10,), -np.inf)
    return genomes, scores

def place(genomes, scores, children, child_scores):
    i = child_scores.argmax(axis=0)
    best = child_scores[i, np.arange(10)]
    win = best > scores
    for digit in range(10):
        if win[digit]:
            genomes[digit] = children[i[digit]]
            scores[digit] = best[digit]
        
    return win

def pick_parents(rng, genomes, scores, n):
    filled = np.flatnonzero(scores > -np.inf)
    selected = rng.choice(filled, size=n)

    return [genomes[i] for i in selected]

def score(params, render, children):
    rendered_children = np.stack([render(c) for c in children])
    normalized_children = to_judge_input(rendered_children)
    results = predict_proba(params, normalized_children)

    return results

def run(params, init ,mutate, render, rng, n_steps, batch_size, snapshot_every=1000):
    genomes, scores = new_archive()
    children = [init(rng) for _ in range(batch_size)]
    child_scores = score(params, render, children)
    place(genomes, scores, children, child_scores)

    history  = [scores.copy()]
    for step in range(n_steps):
        before = scores.copy()
        parents = pick_parents(rng, genomes, scores, batch_size)
        children = [mutate(parent, rng) for parent in parents]
        child_scores = score(params, render, children)
        place(genomes, scores, children, child_scores)

        if (step + 1) % snapshot_every == 0:
            history.append(scores.copy())

    return genomes, scores, history

def direct_init(rng):
    return random_population_mixed(rng, 1)[0]

def direct_render(genome):
    return genome

if __name__ == "__main__":
    params = load_net("models/net_seed1.npz")
    rng = np.random.default_rng(0)

    genomes, scores, history = run(params=params, 
                                   init=direct_init, 
                                   mutate=direct_mutate, 
                                   render=direct_render, 
                                   rng=rng, 
                                   n_steps=1000, 
                                   batch_size=100)
    
    for before, after in zip(history, history[1:]):
        assert (after >= before).all()
    print("Scores never decrease: PASS")

    rescored = score(params, direct_render, genomes)
    actual_scores = rescored[np.arange(10), np.arange(10)]
    assert np.allclose(scores, actual_scores)
    print("Scores match respective genomes: PASS")

