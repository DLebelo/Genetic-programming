from dataclasses import dataclass
import numpy as np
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

