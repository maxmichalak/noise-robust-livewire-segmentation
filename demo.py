"""Run from the repository root with python demo.py."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from examples.synthetic import ANCHORS, SPARSE, sample, scores
from src.livewire import segment, weights


def pick_points(image):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 9))
    ax.imshow(image, cmap="gray")
    ax.set_title("Click around the boundary   /   Right click to undo   /   Enter to finish")
    clicks = plt.ginput(n=-1, timeout=0)
    plt.close(fig)
    return [(round(y), round(x)) for x, y in clicks]


def render(reference, image, anchors, mask, path, output, model):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.8, 5.9), facecolor="#101d2c")
    panels = fig.subplots(1, 3)
    fig.subplots_adjust(left=.025, right=.975, top=.87, bottom=.08, wspace=.06)
    dice, jaccard = scores(reference, mask)
    low, high = (10, 38) if model == "poisson" else (0, 1)
    panels[0].imshow(image, cmap="gray", vmin=low, vmax=high)
    panels[1].imshow(image, cmap="gray", vmin=low, vmax=high)
    panels[1].imshow(np.where(path[..., None], [0.1, 1, .84, 1], [0, 0, 0, 0]))
    y, x = np.asarray(anchors).T
    panels[1].scatter(x, y, s=48, c="#ffca58", edgecolors="#101d2c", linewidth=1.3)
    comparison = np.zeros((*mask.shape, 3), dtype=np.uint8)
    comparison[reference & mask] = (65, 220, 193)
    comparison[reference ^ mask] = (255, 142, 102)
    panels[2].imshow(comparison)
    titles = ["Noisy input", f"Livewire  /  {len(anchors)} anchors", "Mask vs. reference"]
    labels = [model.capitalize() + " noise", "Yellow points  /  Mint path",
              f"Dice {dice:.3f}    Jaccard {jaccard:.3f}"]
    for ax, title, label in zip(panels, titles, labels):
        ax.set_axis_off()
        ax.set_title(title, fontsize=15, color="white", weight="bold", pad=12)
        ax.text(.5, -.055, label, ha="center", color="#c2d5e6", fontsize=11,
                transform=ax.transAxes)
    fig.savefig(output / "comparison.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["gaussian", "poisson", "variable"], default="gaussian")
    parser.add_argument("--sigma", type=float, default=0.3, help="Gaussian noise scale")
    parser.add_argument("--seed", type=int, default=42)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sparse", action="store_true", help="Use five anchors")
    group.add_argument("--interactive", action="store_true", help="Pick your own anchors")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Use a non-negative seed")
    if not np.isfinite(args.sigma) or args.sigma <= 0:
        parser.error("Use a positive finite sigma")
    reference, image = sample(args.model, args.seed, args.sigma)
    anchors = pick_points(image) if args.interactive else (SPARSE if args.sparse else ANCHORS)
    try:
        mask, path = segment(*weights(image, args.model, args.sigma), anchors)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(args.output / "mask.png")
    render(reference, image, anchors, mask, path, args.output, args.model)
    dice, jaccard = scores(reference, mask)
    print(f"{args.model}  Dice {dice:.4f}  Jaccard {jaccard:.4f}  -> {args.output}")


if __name__ == "__main__":
    main()
