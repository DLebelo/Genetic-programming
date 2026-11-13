from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

@dataclass(frozen=True)
class Genome:
    nodes: tuple[tuple[int, str], ...]
    connections: tuple[tuple[int, int, float], ...]

X_IN, Y_IN, OUT = 0, 1, 2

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

def perturb_weights(genome, rng, strength=0.5):
    steps = rng.normal(0, strength, size=len(genome.connections))
    new_connections = tuple((s, d, w + float(st)) for (s, d, w), st in zip(genome.connections, steps))
    return Genome(nodes=genome.nodes, connections=new_connections)

def order_of(nodes):
        return [X_IN, Y_IN] + [nid for nid, _ in nodes]
 
def add_connection(genome, rng, sigma=3.0):
    order = order_of(genome.nodes)
    taken = {(s, d) for s, d, _ in genome.connections}
    for _ in range(10):
        j = int(rng.integers(2, len(order))) # destination
        i = int(rng.integers(j)) # source
        if (order[i], order[j]) not in taken:
            w = float(rng.normal(0, sigma))
            new_connections = genome.connections + ((order[i], order[j], w),)
            return Genome(nodes=genome.nodes, connections=new_connections)
        
    return Genome(nodes=genome.nodes, connections=genome.connections)

def add_node(genome, rng):
    k = int(rng.integers(len(genome.connections)))
    src, dst, w  = genome.connections[k]
    new_id = max(nid for nid, _ in genome.nodes) + 1
    activation = str(rng.choice(list(ACTIVATIONS)))
    pos = [nid for nid, _ in genome.nodes].index(dst)
    new_nodes = genome.nodes[:pos] + ((new_id, activation),) + genome.nodes[pos:]
    new_conns = genome.connections[:k] + genome.connections[k + 1:] + ((src, new_id, 1.0), (new_id, dst, w))
    return Genome(nodes=new_nodes, 
                  connections=new_conns)

def change_activation(genome, rng):
    index = rng.integers(len(genome.nodes))
    _, old_activation = genome.nodes[index]
    other_activations = [key for key in ACTIVATIONS if key != old_activation]
    selected_activation = str(rng.choice(other_activations))
    new_nodes = tuple(
        (n_id, selected_activation if i == index else activation)
        for i, (n_id, activation) in enumerate(genome.nodes)
    )
    return Genome(nodes=new_nodes, 
                  connections=genome.connections)

def check_valid(genome):
    """The feedforward invariant. Raises AssertionError with the reason if broken."""
    order = order_of(genome.nodes)
    pos = {nid: i for i, nid in enumerate(order)}
    assert len(pos) == len(order), "duplicate node id"
    assert order[-1] == OUT, "output node must be last"
    assert len({(s, d) for s, d, _ in genome.connections}) == len(genome.connections), "duplicate connection" 

    for s, d, _ in genome.connections:
        assert s in pos and d in pos, f"connection {s} -> {d} names a missing node"
        assert pos[d] >= 2, f"connection {s} -> {d} feeds an input"
        assert pos[s] < pos[d], f"connection {s} -> {d} goes backwards"

MUTATORS = [perturb_weights, add_connection, add_node, change_activation]
PROBS = [0.5, 0.15, 0.15, 0.2]

def mutate(genome, rng):
    f = MUTATORS[rng.choice(len(MUTATORS), p=PROBS)]
    return f(genome, rng)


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

    rng = np.random.default_rng(1)
    g = random_genome(rng, 3.0)
    for _ in range(10000):
        g = mutate(g, rng) # Mutated child
        check_valid(g)
    print("Feedforward: PASS")

    p = random_genome(rng, 3.0)
    assert mutate(p, np.random.default_rng(7)) == mutate(p, np.random.default_rng(7))
    print("Mutation determinism: PASS")

    # Morph strip: One genome with 11 mutations
    STRIP_PROBS = [0.4, 0.25, 0.25, 0.1]
    rng = np.random.default_rng(106)
    g = random_genome(rng, 3.0)
    frames, labels = [render(g)], ["start"]
    for _ in range(11):
        f = MUTATORS[rng.choice(len(MUTATORS), p=STRIP_PROBS)]
        g = f(g, rng)
        frames.append(render(g))
        labels.append(f.__name__)
    
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.6))
    for ax, img, label in zip(axes.flat, frames, labels):
        ax.imshow(img.reshape(28, 28), cmap="gray", vmin=0, vmax=255)
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("cppn_morph.png", dpi=100)
    print("Saved cppn_morph.png")
