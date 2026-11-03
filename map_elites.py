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

def run(params, rng, n_steps, batch_size):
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

        assert (scores >= before).all()

        if (step + 1) % 1000 == 0:
            history.append(scores.copy())

    return genomes, scores, history