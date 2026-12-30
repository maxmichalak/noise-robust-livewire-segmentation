"""Illustrate the Gaussian model with two example steps from the demo."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from scipy.stats import norm

from src.livewire import weights


def main():
    ink, blue, rust = "#162e44", "#006e86", "#b7471c"
    fig = Figure(figsize=(12, 4), facecolor="#f6f9fa")
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [0.86, 1, 1]})
    fig.subplots_adjust(left=.035, right=.97, top=.78, bottom=.22, wspace=.28)
    grid = axes[0]
    grid.set_title("One candidate step", color=ink, weight="bold", fontsize=15, pad=18)
    grid.set(xlim=(0, 6), ylim=(0, 7), aspect="equal")
    grid.axis("off")
    for row in range(7):
        for col in range(6):
            fill = "#a3dce2" if row > 3 else "#f5c2a8" if row < 3 else "#dfe6eb"
            grid.add_patch(Rectangle((col, row), 1, 1, facecolor=fill, edgecolor="#f6f9fa"))
    for y, label, color in [(5.5, "A", blue), (1.5, "B", rust)]:
        grid.text(-.5, y, label, color=color, va="center", ha="center", weight="bold", size=14)
    grid.plot([2.5, 3.5], [3.5, 3.5], "o-", color=ink, lw=3, ms=9)
    grid.text(.5, -.19, "18 pixels per side", ha="center", color=ink,
              fontsize=12, transform=grid.transAxes)
    sigma, mean_a = .30, .35
    mu = np.linspace(0, 1, 501)
    for ax, mean_b, title in zip(axes[1:], [.40, .75], ["Similar regions", "Across a boundary"]):
        image = np.zeros((7, 6))
        image[:3] = mean_a
        image[4:] = mean_b
        cost = weights(image, sigma=sigma)[1][3, 2]
        ax.set_title(title, color=ink, weight="bold", fontsize=15, pad=18)
        ax.set_facecolor(fig.get_facecolor())
        for m, color, label in [(mean_a, blue, "A"), (mean_b, rust, "B")]:
            p = norm.pdf(mu, loc=m, scale=sigma / np.sqrt(18))
            ax.fill_between(mu, p, color=color, alpha=.12)
            ax.plot(mu, p, color=color, lw=2.5, label=f"{label}  {m:.2f}")
        ax.set(xlim=(0, 1), ylim=(0, 7.8), yticks=[], xticks=[0, .25, .5, .75, 1])
        ax.tick_params(colors=ink, labelsize=10, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.legend(loc="upper center", ncol=2, frameon=False, handlelength=1, fontsize=11)
        ax.set_xlabel("Possible mean intensity", fontsize=11, color=ink)
        ax.text(.5, -.50, f"Step cost  {cost:.3f}", ha="center", color=ink, weight="bold",
                fontsize=14, transform=ax.transAxes)
    fig.subplots_adjust(bottom=.31)
    out = Path("results/neighborhoods.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    main()
