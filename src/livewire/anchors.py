"""Curvature-based sampling of a supplied, ordered outline."""

import numpy as np
from scipy.ndimage import convolve1d


def select_anchors(contour, threshold=47, step=5):
    """Select anchors from an N x 2 array of (row, column) pixels.

    The outline is cyclic. Supply the first point only once. The
    score uses a fallback of 10 and is not geometric curvature in physical units.
    """
    points = np.asarray(contour)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 5
            or points.dtype.kind not in "iu"):
        raise ValueError("Provide at least five integer coordinate pairs")
    if not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer")

    coords = points.astype(float)
    first = np.roll(coords, -1, axis=0) - coords
    second = np.roll(first, -1, axis=0) - first
    numerator = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    denominator = second.sum(axis=1) ** 3
    score = np.full(len(points), 10.0)
    valid = denominator > 1e-9
    score[valid] = np.abs(numerator[valid]) / np.sqrt(denominator[valid])
    smoothed = convolve1d(score, [0.5, 1, 2, 1, 0.5], mode="wrap")

    selected = []
    for index in np.flatnonzero(smoothed >= threshold):
        if selected and index - selected[-1] < step:
            continue
        if selected and len(points) - index + selected[0] < step:
            break
        selected.append(index)
    return points[selected]
