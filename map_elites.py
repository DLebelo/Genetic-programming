from genome import to_image, to_judge_input, mutate, random_population_mixed
from classifier import predict_proba, load_net
import numpy as np

def new_archive():
    genomes = np.zeros(shape=(10, 784), dtype=int)
    scores = np.full((10,), -np.inf)
    return genomes, scores

def place(genomes, scores, children, child_scores):
    i = child_scores.argmax(axis=0)
    best = child_scores[i, np.arange(10)]
    win = best > scores
    genomes[win] = children[i[win]]
    scores[win] = best[win]
    
    return win

def pick_parents(rng, genomes, scores, n):
    filled = np.flatnonzero(scores > -np.inf)
    selected = rng.choice(filled, size=n)

    return genomes[selected]

def score(params, children):
    normalized_children = to_judge_input(children)
    results = predict_proba(params, normalized_children)

    return results

def run(params, rng, n_steps, batch_size, snapshot_every=1000):
    genomes, scores = new_archive()
    children = random_population_mixed(rng, n=batch_size)
    child_scores = score(params, children)
    place(genomes, scores, children, child_scores)

    history  = [scores.copy()]
    for step in range(n_steps):
        before = scores.copy()
        parents = pick_parents(rng, genomes, scores, batch_size)
        children = np.stack([mutate(parent, rng) for parent in parents])
        child_scores = score(params, children)
        place(genomes, scores, children, child_scores)

        if (step + 1) % snapshot_every == 0:
            history.append(scores.copy())

    return genomes, scores, history


if __name__ == "__main__":
    params = load_net("models/net_seed1.npz")
    rng = np.random.default_rng(0)

    genomes, scores, history = run(params=params, rng=rng, n_steps=1000, batch_size=100)
    for before, after in zip(history, history[1:]):
        assert (after >= before).all()
    print("Scores never decrease: PASS")

    rescored = score(params, genomes)
    actual_scores = rescored[np.arange(10), np.arange(10)]
    assert np.allclose(scores, actual_scores)
    print("Scores match respective genomes: PASS")

