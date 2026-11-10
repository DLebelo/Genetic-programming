from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
@dataclass(frozen=True)
class Genome:
    nodes: tuple[tuple[int, str], ...]
    connections: tuple[tuple[int, int, float], ...]

xs = np.linspace(-1, 1, 28)
ys = np.linspace(-1, 1, 28)
X, Y = np.meshgrid(xs, ys)
X = X.ravel()
Y = Y.ravel()


ACTIVATIONS = {
    "sine": (
        np.sin,
        lambda v: (v + 1) / 2,
    ),
    "sigmoid": (
        lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500))), # np.clip is to account for overflow
        lambda v: v,
    ),
    "gaussian": (
        lambda z: np.exp(-z**2),
        lambda v: v,
    ),
    "linear": (
        lambda z: z,
        lambda v: np.clip((v + 1) / 2, 0, 1),
    ),
}

def render(genome):
    values = {0: X, 1: Y}

    for node_id, activation in genome.nodes:
        z = np.zeros_like(X)

        for src, dst, weight in genome.connections:
            if dst == node_id:
                z += weight * values[src]

        fn, _ = ACTIVATIONS[activation]
        values[node_id] = fn(z)

    output_activation = genome.nodes[-1][1]
    _, to01 = ACTIVATIONS[output_activation]

    return np.rint(to01(values[2]) * 255).astype(int)

def random_genome(rng, sigma):
    activation = rng.choice(list(ACTIVATIONS))
    w1, w2 = rng.normal(0, sigma, size=2)
    nodes = ((2, str(activation)),)
    connections = ((0, 2, float(w1)), (1, 2, float(w2)))
    return Genome(nodes=nodes, connections=connections)

if __name__ == "__main__":
    # The greater the number, the better the patterns. 
    # But crank it too much and sigmoid and linear will collapse into hard black/white edges
    sigma = 3.0 
    n_rows = 5
    n_cols = 10
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 7.5))
    for row in range(n_rows):
        for col in range(n_cols):
            g = random_genome(rng, sigma)
            img = render(g)
            ax = axes[row, col]
            ax.imshow(img.reshape(28, 28), cmap="gray", vmin=0, vmax=255)
            ax.set_title(g.nodes[-1][1], fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig("cppn_grid.png", dpi=100)
    print("Saved cppn_grid.png")

    a = random_genome(np.random.default_rng(5), 3.0)
    b = random_genome(np.random.default_rng(5), 3.0)
    assert a == b
    assert np.array_equal(render(a), render(b))
    print("Determinism: PASS")