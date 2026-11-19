import matplotlib.pyplot as plt
from genome import to_image

def draw_grid(genome, scores, render, title, path):
    fig, axes = plt.subplots(2, 5, figsize=(10, 5.5))
    for k, ax in enumerate(axes.flat):
        ax.imshow(to_image(render(genome[k])), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{k}: {scores[k]:.1%}")
        ax.axis("off")

    fig.suptitle(title, fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
