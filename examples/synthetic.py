"""Synthetic S image and ordered landmarks."""

from pathlib import Path

import numpy as np
from PIL import Image

ANCHORS = [(33, 185), (10, 115), (94, 24), (252, 160), (286, 97), (261, 24),
           (294, 19), (319, 110), (236, 202), (79, 64), (42, 118), (64, 181)]
SPARSE = [ANCHORS[i] for i in (0, 3, 6, 8, 9)]


def sample(model, seed=42, sigma=0.3):
    with Image.open(Path(__file__).with_name("s.png")) as source:
        clean = np.asarray(source.convert("L"), dtype=float) / 255
    rng = np.random.default_rng(seed)
    if model == "poisson":
        noisy = rng.poisson(16 + 16 * clean)
    else:
        scale = sigma if model == "gaussian" else sigma * (0.5 + clean)
        noisy = clean + rng.normal(0, scale, clean.shape)
    return clean > 0.5, noisy


def scores(reference, mask):
    common = np.count_nonzero(reference & mask)
    return (2 * common / (reference.sum() + mask.sum()),
            common / np.count_nonzero(reference | mask))
