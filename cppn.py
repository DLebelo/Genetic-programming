from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
@dataclass(frozen=True)
class Genome:
    activation: str
    x_weight: float 
    y_weight: float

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
        lambda z: 1 / (1 + np.exp(-z)),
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
    z = genome.x_weight * X + genome.y_weight * Y
    fn, to01 = ACTIVATIONS[genome.activation]
    values = to01(fn(z))
    return np.rint(values * 255).astype(int)

def random_genome(rng, sigma):
    activation = rng.choice(list(ACTIVATIONS))
    w1, w2 = rng.normal(0, sigma, size=2)
    return Genome(str(activation), float(w1), float(w2))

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
            ax.set_title(g.activation, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig("cppn_grid.png", dpi=100)
    print("Saved cppn_grid.png")

    a = random_genome(np.random.default_rng(5), 3.0)
    b = random_genome(np.random.default_rng(5), 3.0)
    assert a == b
    assert np.array_equal(render(a), render(b))
    print("Determinism: PASS")