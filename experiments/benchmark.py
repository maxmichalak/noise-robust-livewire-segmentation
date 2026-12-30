"""Compare two landmark sets on paired noise realizations."""

import csv
from pathlib import Path

import numpy as np

from examples.synthetic import ANCHORS, SPARSE, sample, scores
from src.livewire import segment, weights


def main():
    directory = Path("results")
    directory.mkdir(exist_ok=True)
    with (directory / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "sigma", "seed", "anchors", "dice", "jaccard"])
        for model, sigma in [("gaussian", 0.3), ("gaussian", 1.0), ("poisson", None), ("variable", 0.3)]:
            runs = {5: [], 12: []}
            for seed in range(10):
                truth, noisy = sample(model, seed, sigma)
                costs = weights(noisy, model, sigma)
                for points in (SPARSE, ANCHORS):
                    mask, _ = segment(*costs, points)
                    dice, jaccard = scores(truth, mask)
                    runs[len(points)].append((dice, jaccard))
                    writer.writerow([model, sigma, seed, len(points), f"{dice:.6f}", f"{jaccard:.6f}"])
            for count, values in runs.items():
                print(model, sigma, count, np.mean(values, axis=0).round(4))


if __name__ == "__main__":
    main()
