import numpy as np
import matplotlib.pyplot as plt

def random_genome(rng):
    return rng.integers(0, 256, size=784)

def random_population(rng, n):
    return rng.integers(0, 256, size=(n, 784))

def random_population_mixed(rng, n):
    # n genomes each with its own ink density
    ink = rng.random((n, 1)) # One density per genome in [0, 1)
    keep = rng.random((n, 784)) < ink # True = this pixel keeps its value
    return rng.integers(0, 256, size=(n, 784)) * keep

def to_image(genome):
    return genome.reshape(28, 28)

def to_judge_input(genome):
    return genome / 255

# mutate will go here
def mutate(genome, rng, rate=0.1, strength=40):
    # Which genes change?
    mask = rng.random(genome.size) < rate

    # How much should the selected genes change?
    steps = rng.normal(0, strength, size=genome.size)

    # Apply mutation 
    child = genome + mask * steps
    child = np.clip(child, 0, 255)
    child = np.rint(child).astype(int)

    return child




if __name__ == "__main__":
    g1 = random_genome(np.random.default_rng(42))
    g2 = random_genome(np.random.default_rng(42))
    assert np.array_equal(g1, g2)

    p = random_population(np.random.default_rng(42), 2)
    g = random_genome(np.random.default_rng(42))
    assert np.array_equal(p[0], g)

    rng = np.random.default_rng(42)
    p = random_population(rng, 2)
    g = random_genome(rng)
    assert not np.array_equal(p[0], g)
    assert np.array_equal(g, random_population(np.random.default_rng(42), 3)[2])

    assert to_image(g).shape == (28, 28)
    assert to_judge_input(g).max() <= 1.0 and to_judge_input(g).min() >= 0.0

    black = to_judge_input(np.zeros(784, dtype=int))
    white = to_judge_input(np.full(784, 255))

    assert black.min() == 0.0 and black.max() == 0.0
    assert white.min() == 1.0 and white.max() == 1.0
    print("Genome tests pass")

    a = random_population_mixed(np.random.default_rng(42), 200)
    b = random_population_mixed(np.random.default_rng(42), 200)
    
    assert np.array_equal(a, b) # same seed, same population
    assert a.shape == (200, 784) and a.min() >= 0 and a.max() <= 255
    
    ink_per_genome = (a > 0).mean(axis=1) # fraction of non-zero pixels
    assert ink_per_genome.max() - ink_per_genome.min() > 0.5 # densities really differ
    print("Mixed population tests pass")

    parent = np.array([10, 200, 50, 255, 0, 128, 90, 30])
    p_alias = parent.copy()
    rng1 = np.random.default_rng(0)
    rng2 = np.random.default_rng(0)

    child1 = mutate(genome=parent, 
                 rng=rng1, 
                 rate=0.3, 
                 strength=40)
    child2 = mutate(genome=parent, 
                 rng=rng2, 
                 rate=0.3, 
                 strength=40)
    assert np.array_equal(child1, child2)

    child = mutate(genome=parent, 
                     rng=rng1, 
                     rate=0.0, 
                     strength=40)
    assert np.array_equal(parent, child) and child is not parent
    assert np.array_equal(parent, p_alias)
    
    child = mutate(genome=parent, 
                         rng=rng1, 
                         rate=1.0, 
                         strength=1000)
    assert child.min() >= 0 and child.max() <= 255
    assert not np.array_equal(child, parent)

    print("All mutation tests pass")

    parent = random_genome(rng=np.random.default_rng(0))
    child1 = mutate(genome=parent, 
                             rng=rng1, 
                             rate=0.01, 
                             strength=40)
    child2 = mutate(genome=parent, 
                             rng=rng1, 
                             rate=0.1, 
                             strength=40)
    child3 = mutate(genome=parent, 
                             rng=rng1, 
                             rate=0.5, 
                             strength=40)
    genomes = [parent, child1, child2, child3]
    titles = ["parent", "rate 0.01", "rate 0.1", "rate 0.5"]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3)) # 1 row, 4 plots

    for ax, genome, title in zip(axes, genomes, titles):
        ax.imshow(to_image(genome), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    plt.savefig("genome_test.png")
    plt.close(fig)
