import numpy as np
import matplotlib.pyplot as plt

def random_genome(rng):
    return rng.integers(0, 256, size=784)

def random_population(rng, n):
    return rng.integers(0, 256, size=(n, 784))

def to_image(genome):
    return genome.reshape(28, 28)

def to_judge_input(genome):
    return genome / 255

# mutate will go here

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

    fig, axis = plt.subplots(1, 2)
    axis[0].imshow(to_image(g), cmap="gray", vmin=0, vmax=255)
    axis[0].set_title("Fixed scale")

    axis[1].imshow(to_image(g), cmap="gray")
    axis[1].set_title("Automatic scale")
    plt.show()